"""TED API v3 client + bounded historical pull (eForms era: 2023-11 .. 2025-11).

Why this window: TED's search API only exposes structured fields (durations, end dates, bids, winners) for eForms
notices (mandatory from late 2023). Contracts awarded 2023-11..2025-11 are exactly the ones whose end dates fall
inside the starter set's Dec 2025 - Nov 2026 window, which is the proof the expiry rule (R1) needs.

  python -m src.ted_client pull     -> data/ted_hist.parquet (cached per page in data/ted_cache/)

Field names were taken from the API's own list of supported fields (data/ted_cache/supported_fields.txt).
"""
import hashlib
import json
import os
import sys
import time

import duckdb
import httpx
import pandas as pd

from .load import ROOT, DB

URL = "https://api.ted.europa.eu/v3/notices/search"
CACHE = os.path.join(ROOT, "data", "ted_cache")
OUT = os.path.join(ROOT, "data", "ted_hist.parquet")
FIELDS = [
    "publication-number", "publication-date", "notice-type", "buyer-identifier", "buyer-country", "buyer-name",
    "classification-cpv", "title-proc", "title-lot", "procedure-identifier", "place-of-performance",
    "duration-period-value-lot", "duration-period-unit-lot", "contract-duration-start-date-lot",
    "contract-duration-end-date-lot", "renewal-maximum-lot", "received-submissions-type-val",
    "received-submissions-type-code", "winner-name", "contract-conclusion-date",
]
DATE_FROM, DATE_TO = "20231101", "20251201"  # TED history in the starter set begins Dec 2025
N_BUYERS = 300
BATCH = 10
PAGE = 250
SLEEP = 2.5


def search(query: str, page: int = 1, limit: int = PAGE, fields=FIELDS) -> dict:
    body = {"query": query, "fields": fields, "limit": limit, "page": page}
    key = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(6):
        try:
            r = httpx.post(URL, json=body, timeout=120)
        except httpx.HTTPError:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            d = r.json()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
            time.sleep(SLEEP)
            return d
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        raise RuntimeError(f"TED {r.status_code}: {r.text[:300]}")
    raise RuntimeError("TED: too many retries")


def search_all(query: str):
    first = search(query, 1)
    total = first.get("totalNoticeCount", 0)
    yield from first.get("notices", [])
    pages = (total + PAGE - 1) // PAGE
    for p in range(2, pages + 1):
        yield from search(query, p).get("notices", [])


def target_buyers(con, n=N_BUYERS):
    """Top-n buyers by competition events whose key is a real id seen on TED notices."""
    return con.execute(f"""
        WITH ids AS (SELECT buyer_key, mode(buyer_id) raw_id FROM notices
                     WHERE source='ted' AND buyer_id IS NOT NULL AND buyer_key LIKE '%|id:%' GROUP BY 1)
        SELECT e.buyer_key, ids.raw_id, count(*) n FROM events e JOIN ids USING (buyer_key)
        WHERE e.notice_type='competition' GROUP BY 1,2 ORDER BY 3 DESC LIMIT {n}
    """).fetchall()


def _first(v):
    if isinstance(v, list):
        return v[0] if v else None
    return v


def _text(v):
    """multilingual dict {'fin': '...'} or {'fin': ['...']} -> one string (prefer eng? no: original language first)."""
    if not v:
        return None
    if isinstance(v, dict):
        for lang, t in v.items():
            t = _first(t)
            if t:
                return t
    return _first(v)


def _days(value, unit):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    u = (unit or "").upper()
    return int(v * {"DAY": 1, "WEEK": 7, "MONTH": 30.44, "YEAR": 365.25}.get(u, 0)) or None


def flatten(n: dict) -> dict:
    ends = sorted(str(x)[:10] for x in (n.get("contract-duration-end-date-lot") or []))
    starts = sorted(str(x)[:10] for x in (n.get("contract-duration-start-date-lot") or []))
    vals, units = n.get("duration-period-value-lot") or [], n.get("duration-period-unit-lot") or []
    durs = [d for d in (_days(v, u) for v, u in zip(vals, units)) if d]
    bids = [int(float(v)) for v, c in zip(n.get("received-submissions-type-val") or [], n.get("received-submissions-type-code") or [])
            if c == "tenders" and str(v).replace(".", "").isdigit()]
    ren = [int(float(x)) for x in (n.get("renewal-maximum-lot") or []) if str(x).replace(".", "").isdigit()]
    conc = sorted(str(x)[:10] for x in (n.get("contract-conclusion-date") or []))
    winners = n.get("winner-name")
    winners = sorted({w for ws in winners.values() for w in (ws if isinstance(ws, list) else [ws])}) if isinstance(winners, dict) else []
    pub = n["publication-number"]
    return dict(
        publication_number=pub, published=str(n.get("publication-date", ""))[:10], ted_type=n.get("notice-type"),
        buyer_ids=n.get("buyer-identifier") or [], country3=_first(n.get("buyer-country")),
        buyer_name=_text(n.get("buyer-name")), cpv=sorted(set(n.get("classification-cpv") or [])),
        title=_text(n.get("title-proc")) or _text(n.get("title-lot")), procedure_id=n.get("procedure-identifier"),
        nuts=sorted({x for x in (n.get("place-of-performance") or []) if len(str(x)) >= 3}),
        contract_start=starts[0] if starts else None, contract_end=ends[-1] if ends else None,
        duration_days=max(durs) if durs else None, renewal_max=max(ren) if ren else None,
        tenders_received=min(bids) if bids else None, conclusion_date=conc[0] if conc else None,
        winners=winners, url=f"https://ted.europa.eu/en/notice/-/detail/{pub}",
    )


def pull():
    os.makedirs(CACHE, exist_ok=True)
    con = duckdb.connect(DB, read_only=True)
    buyers = target_buyers(con)
    con.close()
    print("buyers:", len(buyers))
    rows, t0 = {}, time.time()
    for i in range(0, len(buyers), BATCH):
        batch = buyers[i:i + BATCH]
        ids = " ".join(f'"{b[1]}"' for b in batch)
        q = f"buyer-identifier IN ({ids}) AND publication-date>={DATE_FROM} AND publication-date<{DATE_TO}"
        n0 = len(rows)
        for n in search_all(q):
            rows[n["publication-number"]] = flatten(n)
        print(f"batch {i // BATCH + 1}: +{len(rows) - n0} (total {len(rows)}, {time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows.values())
    df.to_parquet(OUT, index=False)
    print(df.ted_type.value_counts().head(15))
    print("saved", OUT, len(df))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"pull": pull}[sys.argv[1]]()
