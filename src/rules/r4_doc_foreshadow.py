"""R4 · Tender documents that foreshadow *other* purchases.

  python -m src.rules.r4_doc_foreshadow scan   -> data/r4_hits.parquet (regex hits with snippet, page, dates, object)

Every hit keeps: the exact matched span, a +-200 char snippet, the page number (from '--- page N ---' markers),
years/dates found near it, and the "object" keyword (-> CPV division) found within 150 chars. The regex hit is
always the reason; nothing is inferred by a model.
"""
import bisect
import datetime as dt
import os
import re
import sys

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import yaml

from . import Rule, sid
from .. import backtest
from ..load import ROOT, DOCUMENTS

LEX = os.path.join(os.path.dirname(__file__), "lexicon.yaml")
HITS = os.path.join(ROOT, "data", "r4_hits.parquet")
PAGE_RE = re.compile(r"--- page (\d+) ---")
YEAR_RE = re.compile(r"\b(202[6-9]|203[0-5])\b")
DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](20[2-3]\d)\b|\b(20[2-3]\d)-(\d{2})-(\d{2})\b")
CTX, OBJ_CTX = 200, 150
MAX_HITS_PER_DOC = 20


def load_lexicon():
    d = yaml.safe_load(open(LEX, encoding="utf-8"))
    cats = {k: re.compile("|".join(f"(?:{p})" for p in v), re.I) for k, v in d["categories"].items()}
    objs = {k: re.compile("|".join(f"(?:{p})" for p in v), re.I) for k, v in d["objects"].items()}
    return cats, objs


def _dates(s):
    out = []
    for m in DATE_RE.finditer(s):
        try:
            if m.group(3):
                out.append(dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
            else:
                out.append(dt.date(int(m.group(4)), int(m.group(5)), int(m.group(6))))
        except ValueError:
            pass
    return out


_LEX = None


def _scan_batch(records):
    """Worker: records = list of (document_id, tender_id, notice_ref, filename, text) -> hit rows."""
    global _LEX
    if _LEX is None:
        _LEX = load_lexicon()
    cats, objs = _LEX
    rows = []
    for doc_id, tid, nref, fname, t in records:
        if not isinstance(t, str) or len(t) < 50:
            continue
        pages = [(m.start(), int(m.group(1))) for m in PAGE_RE.finditer(t)]
        ppos = [p[0] for p in pages]
        seen, k = set(), 0
        for cat, rx in cats.items():
            for m in rx.finditer(t):
                s0, s1 = max(0, m.start() - CTX), min(len(t), m.end() + CTX)
                octx = t[max(0, m.start() - OBJ_CTX):m.end() + OBJ_CTX]
                found = [(c, om.group(0)) for c, orx in objs.items() for om in [orx.search(octx)] if om]
                key = (cat, m.group(0).lower(), tuple(sorted(c for c, _ in found)))
                if key in seen:
                    continue
                seen.add(key)
                i = bisect.bisect_right(ppos, m.start()) - 1
                near = t[s0:s1]
                rows.append(dict(
                    document_id=doc_id, tender_id=str(tid), notice_ref=nref, filename=fname, category=cat,
                    span=m.group(0), snippet=re.sub(r"\s+", " ", near).strip(), page=pages[i][1] if i >= 0 else None,
                    years=sorted({int(y) for y in YEAR_RE.findall(near)}),
                    dates=sorted({d.isoformat() for d in _dates(near)}),
                    object_cpv2=[c for c, _ in found], object_terms=[w for _, w in found],
                ))
                k += 1
                if k >= MAX_HITS_PER_DOC:
                    break
            if k >= MAX_HITS_PER_DOC:
                break
    return len(records), rows


def _batches(size=100):
    pf = pq.ParquetFile(DOCUMENTS)
    for b in pf.iter_batches(batch_size=size, columns=["document_id", "tender_id", "notice_ref", "filename", "text"]):
        d = b.to_pydict()
        yield list(zip(d["document_id"], d["tender_id"], d["notice_ref"], d["filename"], d["text"]))


def scan(workers=None):
    import multiprocessing as mp
    import time
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    rows, n_docs, t0 = [], 0, time.time()
    with mp.Pool(workers) as pool:
        for n, r in pool.imap_unordered(_scan_batch, _batches(), chunksize=1):
            n_docs += n
            rows += r
            if n_docs % 5000 < 100:
                print(f"docs {n_docs}, hits {len(rows)}, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(HITS, index=False)
    print("docs scanned", n_docs, "hits", len(df), f"{time.time() - t0:.0f}s")
    print(df.category.value_counts())
    return df


class R4DocForeshadow(Rule):
    name = "R4"
    title = "Tender documents announce another purchase"
    trigger = ("a tender document of buyer B contains a lexicon phrase (procured separately / next phase / current "
               "contract expires / not included in this contract / project plan) with an object keyword within 150 "
               "characters (furniture, AV, lab equipment, cleaning ...), mapped to a CPV division.")
    prediction = ("B publishes a competition in that CPV division within 365 days of the document's notice "
                  "(or, if the snippet gives a date, within [date - 365 d, date + 60 d]).")
    baseline_kind = "buyer-cpv"
    DAYS = 365

    def signals(self, con):
        h = pd.read_parquet(HITS)
        llm_path = os.path.join(ROOT, "data", "r4_llm.parquet")
        self.mode = "regex only"
        if os.path.exists(llm_path):
            # regex hit + LLM says "announces a different future purchase" + its quote is verbatim in the snippet
            lab = pd.read_parquet(llm_path)
            h = h.merge(lab, on="snippet", how="inner")
            h = h[(h.llm_announces_other_purchase == True) & (h.llm_quote_verified == True)].copy()
            h["object_cpv2"] = [[c] if c and c != "none" else list(o) for c, o in zip(h.llm_cpv_division, h.object_cpv2)]
            self.mode = "regex + LLM classification"
        else:
            for c in ("llm_what", "llm_when", "llm_quote", "llm_category"):
                h[c] = None
        h = h[h.object_cpv2.map(len) > 0].copy()
        con.register("h_df", h[["document_id", "notice_ref", "tender_id"]].drop_duplicates())
        meta = con.execute("""
            SELECT DISTINCT h.notice_ref, e.event_id, e.buyer_key, e.buyer_name, e.country, e.pub_date, e.url, e.title,
                   e.notice_type
            FROM h_df h JOIN event_notices m ON m.notice_ref = h.notice_ref JOIN events e USING (event_id)
        """).df()
        con.unregister("h_df")
        h = h.merge(meta, on="notice_ref")
        h = h.explode("object_cpv2")
        rows = []
        for (ev_id, cpv2), g in h.groupby(["event_id", "object_cpv2"]):
            r = g.iloc[0]
            d = pd.Timestamp(r.pub_date).date()
            dates = sorted({x for ds in g.dates for x in ds if x > d.isoformat()})
            exp = g[g.category == "EXPIRY_MENTION"]
            if len(exp) and dates:
                end = dt.date.fromisoformat(dates[0])
                w0, w1 = end - dt.timedelta(days=365), end + dt.timedelta(days=60)
            else:
                w0, w1 = d + dt.timedelta(days=1), d + dt.timedelta(days=self.DAYS)
            best = g.sort_values("category").iloc[0]
            terms = sorted({t for ts, cs in zip(g.object_terms, g.object_cpv2) for t in ts})
            rows.append(dict(
                signal_id=sid(self.name, ev_id, cpv2), rule=self.name, event_id=ev_id, buyer_key=r.buyer_key,
                buyer_name=r.buyer_name, country=r.country, signal_date=d, signal_url=r.url, signal_title=r.title,
                window_start=w0, window_end=w1, predicted_cpv2=cpv2,
                categories=sorted(set(g.category)), n_hits=len(g),
                evidence=f'{best.filename} p.{best.page}: "...{best.snippet}..." [{best.category}: "{best.span}"]',
                document_id=best.document_id, filename=best.filename, page=best.page, span=best.span,
                snippet=best.snippet, object_terms=terms, what=best.llm_what, when=best.llm_when,
                llm_quote=best.llm_quote, llm_category=best.llm_category, mode=self.mode,
            ))
        return pd.DataFrame(rows)


def evaluate(con, sig: pd.DataFrame) -> pd.DataFrame:
    """R4-specific hit: competition of the same buyer in the predicted CPV division, different procedure, inside the
    observed window. strong = its title also contains an object keyword of that division."""
    _, objs = load_lexicon()
    E = backtest.data_end(con)
    cov = backtest.cover_starts(con)
    comp = con.execute("""
        SELECT e.event_id, e.buyer_key, e.pub_date, e.title, e.description, e.url, e.tender_ids, list(DISTINCT c.cpv2) cpv2s
        FROM events e JOIN event_cpv c USING (event_id) WHERE e.notice_type = 'competition' GROUP BY ALL
    """).df()
    comp["pub_date"] = pd.to_datetime(comp.pub_date).dt.date
    src_tids = dict(con.execute("SELECT event_id, tender_ids FROM events").fetchall())
    by_buyer = {k: g for k, g in comp.groupby("buyer_key")}
    out = []
    for r in sig.itertuples(index=False):
        cs = cov.get(r.buyer_key, backtest.STARTER_COVER_START)
        o0 = max(r.window_start, cs, r.signal_date + dt.timedelta(days=1))
        o1 = min(r.window_end, E)
        L = (o1 - o0).days + 1
        nominal = (r.window_end - r.window_start).days + 1
        evaluable = L >= backtest.MIN_OBS_DAYS and L >= backtest.MIN_OBS_SHARE * nominal
        g = by_buyer.get(r.buyer_key)
        res = dict(cover_start=cs, obs_start=o0, obs_end=o1, obs_days=max(L, 0), evaluable=evaluable, hit=False,
                   hit_any=False, lead_days=None, tender_event_id=None, tender_date=None, tender_url=None,
                   tender_title=None, match_reasons=None, match_tier=None, timing_baseline=None, timing_baseline_any=None)
        if g is not None:
            own = set(src_tids.get(r.event_id) or [])
            g = g[g.cpv2s.map(lambda xs: r.predicted_cpv2 in list(xs)) & g.tender_ids.map(lambda t: not (set(t) & own))]
            rx = objs.get(r.predicted_cpv2)  # divisions without an object lexicon can only give weak hits
            g = g.assign(strong=pd.Series([bool(rx and rx.search(f"{a or ''} {b or ''}"))
                                           for a, b in zip(g.title, g.description)], index=g.index, dtype=bool))
            inwin = g[(g.pub_date >= o0) & (g.pub_date <= o1)].sort_values("pub_date")
            st = inwin.loc[inwin.strong.astype(bool)]
            res["hit"], res["hit_any"] = len(st) > 0, len(inwin) > 0
            best = st.iloc[0] if len(st) else (inwin.iloc[0] if len(inwin) else None)
            if best is not None:
                res.update(lead_days=(best.pub_date - r.signal_date).days, tender_event_id=best.event_id,
                           tender_date=best.pub_date, tender_url=best.url, tender_title=best.title,
                           match_reasons=f"same buyer; CPV division {r.predicted_cpv2}"
                                         + ("; object keyword in tender text" if best.strong else ""),
                           match_tier="strong" if best.strong else "weak")
            if evaluable:
                # buyer-cpv baseline: share of all length-L windows in the buyer's covered period containing such a tender
                res["timing_baseline"] = backtest._timing_fraction(list(g.loc[g.strong.astype(bool)].pub_date), cs, E, L)
                res["timing_baseline_any"] = backtest._timing_fraction(list(g.pub_date), cs, E, L)
        elif evaluable:
            res["timing_baseline"] = res["timing_baseline_any"] = 0.0
        out.append(res)
    return pd.concat([sig.reset_index(drop=True), pd.DataFrame(out)], axis=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"scan": scan}[sys.argv[1]]()
