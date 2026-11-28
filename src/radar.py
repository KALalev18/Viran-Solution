"""Phase 6: forward radar. What tenders do the rules predict for Dec 2026 - Dec 2027?

Sources (each prediction keeps its rule, evidence and links):
  R1 refined   awards whose re-tender window [end-365, end+60] overlaps the horizon and that have no matching tender yet
  R2           recent cancellations whose 180-day relaunch window is still open
  R3           modifications whose window is still open
  R4           LLM-confirmed document announcements whose window is still open
  MINED        miner rules that held up on the hold-out (test lift >= 1.5), applied to the buyer's latest events
Converging = the same buyer + CPV division predicted by >= 2 different rules (independent evidence, high confidence).

  python -m src.radar   -> outputs/radar_all.csv, outputs/radar_upcoming.csv (top 25), ledger seed
"""
import datetime as dt
import os
import sys

import duckdb
import pandas as pd

from . import backtest, ledger
from .cpv import name as cpv_name
from .load import DB, ROOT, norm_name
from .textnorm import sim_text

H0, H1 = dt.date(2026, 12, 1), dt.date(2027, 12, 31)
BT = os.path.join(ROOT, "outputs", "backtest")


def _open(df, E):
    df = df.copy()
    for c in ("window_start", "window_end", "signal_date"):
        df[c] = pd.to_datetime(df[c]).dt.date
    df = df[(df.window_end >= max(E, H0)) & (df.window_start <= H1)]
    return df[(df.hit != True) & (df.hit_any != True)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = duckdb.connect(DB, read_only=True)
    E = backtest.data_end(con)
    cp = con.execute("SELECT event_id, list(DISTINCT cpv8) cpv8, list(DISTINCT cpv2) cpv2s FROM event_cpv GROUP BY 1").df()
    ev = con.execute("SELECT event_id, sim_title, title, buyer_name, nuts_codes FROM events").df()
    rows = []
    summ = pd.read_csv(os.path.join(ROOT, "outputs", "rules_summary.csv")).set_index("rule")
    for rule in ["R1", "R2", "R3", "R4"]:
        p = os.path.join(BT, f"{rule}.csv")
        if not os.path.exists(p):
            continue
        d = _open(pd.read_csv(p), E)
        d = d.merge(cp, on="event_id", how="left")
        for r in d.itertuples(index=False):
            cpv2s = [r.predicted_cpv2] if rule == "R4" else (list(r.cpv2s) if isinstance(r.cpv2s, (list, tuple)) or hasattr(r.cpv2s, "__len__") and not isinstance(r.cpv2s, str) else [])
            for c2 in cpv2s[:2]:
                rows.append(dict(
                    rule=rule, signal_id=r.signal_id, event_id=r.event_id, buyer_key=r.buyer_key,
                    buyer_name=r.buyer_name, country=r.country, predicted_cpv2=str(c2).zfill(2),
                    window_start=r.window_start, window_end=r.window_end, signal_date=r.signal_date,
                    evidence=r.evidence, evidence_url=r.signal_url,
                    contestable_points=getattr(r, "contestable_points", None),
                    contestable_why=getattr(r, "contestable_why", None), incumbent=getattr(r, "incumbent", None),
                    price_weight=getattr(r, "price_weight", None),
                    rule_hit_rate=summ.loc[rule, "hit_rate"] if rule in summ.index else None,
                    rule_lift=summ.loc[rule, "lift"] if rule in summ.index else None))
    # mined rules on each buyer's recent events
    mp = os.path.join(ROOT, "outputs", "mined_rules.csv")
    if os.path.exists(mp):
        mr = pd.read_csv(mp, dtype={"x": str, "y": str})
        mr = mr[mr.held_up_on_test == True]
        if len(mr):
            recent = con.execute(f"""
                SELECT e.event_id, e.buyer_key, e.buyer_name, e.country, e.notice_type typ, e.pub_date, e.url, e.title,
                       c.cpv2 x
                FROM events e JOIN (SELECT DISTINCT event_id, cpv2 FROM event_cpv) c USING (event_id)
                WHERE e.pub_date >= DATE '{E}' - INTERVAL 120 DAY""").df()
            j = recent.merge(mr, on=["typ", "x"])
            for r in j.itertuples(index=False):
                lo, hi = (int(v) for v in r.bucket.split("-"))
                d0 = pd.Timestamp(r.pub_date).date()
                w0, w1 = d0 + dt.timedelta(days=lo), d0 + dt.timedelta(days=hi)
                if w1 < max(E, H0) or w0 > H1:
                    continue
                rows.append(dict(rule="MINED", signal_id=f"MINED-{r.event_id}-{r.y}-{r.bucket}", event_id=r.event_id,
                                 buyer_key=r.buyer_key, buyer_name=r.buyer_name, country=r.country,
                                 predicted_cpv2=r.y, window_start=w0, window_end=w1, signal_date=d0,
                                 evidence=f"{r.title} ({r.typ}, {d0}) + mined rule: {r.rule_text}",
                                 evidence_url=r.url, rule_hit_rate=r.confidence, rule_lift=r.lift))
    df = pd.DataFrame(rows)
    if df.empty:
        print("no open predictions")
        return
    conv = df.groupby(["buyer_key", "predicted_cpv2"]).rule.agg(lambda s: sorted(set(s)))
    df["rules_for_buyer_cpv"] = [conv[(b, c)] for b, c in zip(df.buyer_key, df.predicted_cpv2)]
    df["converging"] = df.rules_for_buyer_cpv.map(len) >= 2
    df["need"] = df.predicted_cpv2.map(cpv_name)
    df = df.merge(ev[["event_id", "title", "sim_title"]], on="event_id", how="left").merge(cp[["event_id", "cpv8"]], on="event_id", how="left")
    prio = {"R2": 0, "R4": 1, "R1": 2, "R3": 3, "MINED": 4}
    df["_p"] = df.rule.map(prio)
    df = df.sort_values(["converging", "_p", "contestable_points", "window_start"], ascending=[False, True, False, True])
    df.drop(columns=["_p"]).to_csv(os.path.join(ROOT, "outputs", "radar_all.csv"), index=False)
    # top 25: one row per buyer+need, prefer converging
    top = df.drop_duplicates(["buyer_key", "predicted_cpv2"]).head(25)
    cols = ["buyer_name", "country", "need", "window_start", "window_end", "rule", "rules_for_buyer_cpv", "converging",
            "contestable_points", "contestable_why", "incumbent", "price_weight", "evidence", "evidence_url"]
    top[cols].to_csv(os.path.join(ROOT, "outputs", "radar_upcoming.csv"), index=False)
    print(df.rule.value_counts().to_dict(), "converging buyer-needs:", int(df.drop_duplicates(["buyer_key", "predicted_cpv2"]).converging.sum()))
    print(top[cols[:9]].to_string())
    # seed the ledger with every open prediction (deduplicated by signal_id)
    bodies = []
    for r in df.drop_duplicates("signal_id").itertuples(index=False):
        bid = r.buyer_key.split("|id:")[1] if "|id:" in r.buyer_key else None
        bodies.append(dict(
            signal_id=r.signal_id, rule=r.rule, source="backtest radar", buyer_name=r.buyer_name,
            buyer_ids=[bid] if bid else [], buyer_name_norm=norm_name(r.buyer_name), country=r.country,
            cpv8=list(r.cpv8) if r.cpv8 is not None and not isinstance(r.cpv8, float) else [],
            predicted_cpv2=r.predicted_cpv2, title=r.title, sim_title=r.sim_title or sim_text(r.title),
            signal_date=str(r.signal_date), signal_url=r.evidence_url, window_start=str(r.window_start),
            window_end=str(r.window_end), evidence=r.evidence, converging=bool(r.converging),
            contestable_points=None if pd.isna(r.contestable_points) else int(r.contestable_points),
            contestable_why=r.contestable_why if isinstance(r.contestable_why, str) else None))
    new = ledger.append("prediction", bodies)
    ok, n = ledger.verify()
    print(f"ledger: +{len(new)} predictions, {n} records, chain ok={ok}")


if __name__ == "__main__":
    main()
