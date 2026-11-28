"""Live radar: the nightly job the Maritime agent runs.

  python -m src.live nightly [YYYY-MM-DD]   # default: yesterday (UTC)

1. Fetch every TED notice published on that day (TED search API, no key).
2. New award notices with a stated contract end -> R1 predictions (same window and contestable points as the backtest).
3. New calls (competitions) -> compared with every open prediction using the same matcher (src/match.py).
   A strong-tier match inside the predicted window is written to the ledger as a HIT with lead_days.
4. Everything is appended to the hash-chained ledger (src/ledger.py), which the agent then commits to GitHub.
"""
import datetime as dt
import json
import os
import sys

from . import ledger, match
from .ted_client import search_all, flatten
from .textnorm import sim_text, clean_title
from .load import norm_name
from .rules.r1_expiry import ONE_OFF_CPV2

COMP_TYPES = {"cn-standard", "cn-social", "cn-desg", "pin-cfc-standard", "pin-cfc-social", "subco"}
AWARD_TYPES = {"can-standard", "can-social", "can-desg", "can-tran"}
C3_TO_C2 = {"AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE",
            "FIN": "FI", "FRA": "FR", "DEU": "DE", "GRC": "EL", "HUN": "HU", "IRL": "IE", "ITA": "IT", "LVA": "LV",
            "LTU": "LT", "LUX": "LU", "MLT": "MT", "NLD": "NL", "POL": "PL", "PRT": "PT", "ROU": "RO", "SVK": "SK",
            "SVN": "SI", "ESP": "ES", "SWE": "SE", "NOR": "NO", "ISL": "IS", "CHE": "CH", "GBR": "GB", "LIE": "LI"}
R1_BEFORE, R1_AFTER = 365, 60


def norm_id(x: str) -> str:
    return str(x).upper().replace(" ", "")


def fetch_day(day: dt.date):
    d = day.strftime("%Y%m%d")
    return [flatten(n) for n in search_all(f"publication-date={d}")]


def r1_predictions(notices, day):
    out = []
    for n in notices:
        if n["ted_type"] not in AWARD_TYPES:
            continue
        end = n["contract_end"]
        if not end and n["duration_days"]:
            start = n["conclusion_date"] or n["contract_start"] or n["published"]
            end = (dt.date.fromisoformat(start[:10]) + dt.timedelta(days=int(n["duration_days"]))).isoformat()
        if not end:
            continue
        # same refinement as the backtested R1: no renewal options, not a purely one-off works/design purchase
        if (n.get("renewal_max") or 0) > 0:
            continue
        c2 = {str(c)[:2] for c in n["cpv"]}
        if c2 and c2 <= ONE_OFF_CPV2:
            continue
        e = dt.date.fromisoformat(end[:10])
        pub = dt.date.fromisoformat(n["published"][:10])
        if not (pub + dt.timedelta(days=30) < e < pub + dt.timedelta(days=3650)):
            continue
        pts, why = 0, []
        b = n["tenders_received"]
        if b == 1:
            pts += 2; why.append("single bid +2")
        if b is not None and b <= 2:
            pts += 1; why.append(f"{b} bid(s) <= 2 +1")
        out.append(dict(
            signal_id=f"R1-live-{n['publication_number']}", rule="R1", source="live TED feed",
            buyer_ids=[norm_id(i) for i in n["buyer_ids"]], buyer_name=n["buyer_name"],
            country=C3_TO_C2.get(n["country3"], n["country3"]), cpv8=n["cpv"], title=clean_title(n["title"]),
            sim_title=sim_text(n["title"]), signal_date=pub.isoformat(), signal_url=n["url"],
            window_start=(e - dt.timedelta(days=R1_BEFORE)).isoformat(),
            window_end=(e + dt.timedelta(days=R1_AFTER)).isoformat(),
            evidence=f"Award published {pub}: contract to {', '.join(n['winners']) or 'n/a'} ends {e}; bids: {b}",
            incumbent=", ".join(n["winners"]) or None, contract_end=e.isoformat(),
            contestable_points=pts, contestable_why="; ".join(why) or "no contestability flags",
        ))
    return out


def check_hits(notices, open_preds):
    hits = []
    comps = [n for n in notices if n["ted_type"] in COMP_TYPES]
    for n in comps:
        n["_ids"] = {norm_id(i) for i in n["buyer_ids"]}
        n["_name"] = norm_name(n["buyer_name"])
        n["_sim"] = sim_text(n["title"])
        n["_cpv2"] = {str(c)[:2] for c in n["cpv"]}
    for p in open_preds:
        b = p["body"]
        ids = set(b.get("buyer_ids") or [])
        for n in comps:
            same_buyer = bool(ids & n["_ids"]) if ids else (b.get("buyer_name_norm") and b["buyer_name_norm"] == n["_name"])
            if not same_buyer:
                continue
            pub = n["published"][:10]
            if not (b["window_start"] <= pub <= b["window_end"]) or pub <= b["signal_date"]:
                continue
            if b["rule"] in ("R4", "MINED"):  # predicted by CPV division, not by title
                ok = b.get("predicted_cpv2") in n["_cpv2"]
                score, reasons, ts = None, [f"same buyer; CPV division {b.get('predicted_cpv2')}"], 100
            else:
                ts = match.title_sim(b["sim_title"], n["_sim"])
                ok, score, reasons = match.points(True, match.cpv_level(b["cpv8"], n["cpv"]), ts, False)
            if ok and ts >= match.STRONG_TITLE:
                hits.append(dict(signal_id=b["signal_id"], prediction_seq=p["seq"], prediction_hash=p["hash"],
                                 prediction_created_at=p["created_at"], tender_url=n["url"], tender_title=n["title"],
                                 tender_published=pub,
                                 lead_days_from_prediction=(dt.date.fromisoformat(pub) -
                                                            dt.date.fromisoformat(p["created_at"][:10])).days,
                                 lead_days_from_signal=(dt.date.fromisoformat(pub) -
                                                        dt.date.fromisoformat(b["signal_date"])).days,
                                 score=score, reasons="; ".join(reasons),
                                 # live = the tender appeared AFTER the prediction was in the ledger (real proof);
                                 # retro = the signal predates the tender but our ledger entry does not
                                 live=pub > p["created_at"][:10]))
                break
    return hits


def nightly(day: dt.date | None = None):
    day = day or (dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1))
    notices = fetch_day(day)
    open_preds = ledger.open_predictions()
    hits = check_hits(notices, open_preds)
    new_hits = ledger.append("hit", hits)
    preds = r1_predictions(notices, day)
    new_preds = ledger.append("prediction", preds)
    ok, n = ledger.verify()
    summary = dict(day=day.isoformat(), notices=len(notices), new_predictions=len(new_preds), new_hits=len(new_hits),
                   new_live_hits=sum(1 for h in new_hits if h["body"].get("live")),
                   open_predictions=len(open_preds) + len(new_preds) - len(new_hits), ledger_records=n, chain_ok=ok)
    return summary, new_preds, new_hits


def digest(summary, new_preds, new_hits, top=3) -> str:
    lines = [f"Tender Radar · {summary['day']}: {summary['notices']} TED notices read, "
             f"{summary['new_predictions']} new predictions, {summary['new_hits']} predictions came true. "
             f"Ledger: {summary['ledger_records']} records, chain ok={summary['chain_ok']}."]
    live_hits = [r["body"] for r in new_hits if r["body"].get("live")]
    lines.append(f"Live hits (tender appeared after our ledger entry): {len(live_hits)}.")
    for h in live_hits[:top]:
        lines.append(f"HIT: {h['tender_title'][:90]} ({h['tender_published']}), predicted {h['lead_days_from_prediction']} "
                     f"days earlier in the ledger. {h['tender_url']}")
    best = sorted((r["body"] for r in new_preds), key=lambda b: -b["contestable_points"])[:top]
    for b in best:
        lines.append(f"NEW: {b['buyer_name']} · {b['title'][:70]} - expect re-tender {b['window_start']}..{b['window_end']} "
                     f"(R1, contestable {b['contestable_points']}/6: {b['contestable_why']}). {b['signal_url']}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "nightly":
        d = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else None
        s, p, h = nightly(d)
        print(json.dumps(s))
        print(digest(s, p, h))
