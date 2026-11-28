"""Precursor Miner: finds new rules of the form
   "after a buyer publishes <event type> in CPV division X, it publishes a competition in division Y
    within <lag bucket> days, in c% of cases vs b% background (lift c/b, n buyers)".

Everything is a count table, no model:
  A events   = award / competition / cancellation / modification / prior_info events of a buyer, with each CPV division X
               they carry, inside the buyer's data coverage.
  outcome    = a competition of the same buyer in division Y (a different procedure) with lag in the bucket.
  exposed    = the whole bucket lies before the data end (otherwise we can't tell yet).
  confidence = hits / exposed A events.
  baseline   = the SAME buyer's background rate: share of the buyer's month-starts m (within coverage) where a Y
               competition appears in [m + lo, m + hi]. Averaged over the exposed A events. This is stricter than a
               country baseline because big, busy buyers have high background rates.
  lift       = confidence / baseline; support = distinct buyers with >= 1 hit.
  Kept       : support >= 5 buyers and lift >= 2, ranked by lift x support.
Hold-out: rules are selected on TRAIN (outcomes observed before 2025-06-01), then re-scored on TEST (A events from
2025-06-01 on). No leakage: train never sees anything published after the split.

  python -m src.miner   -> outputs/mined_rules.csv, outputs/mined_rules.md
"""
import datetime as dt
import os
import sys

import duckdb
import numpy as np
import pandas as pd

from . import backtest
from .cpv import name as cpv_name
from .load import DB, ROOT

BUCKETS = [(1, 90), (91, 180), (181, 365), (366, 730)]
SPLIT = dt.date(2025, 6, 1)
MIN_SUPPORT, MIN_LIFT = 5, 2.0
TYPES = ("award", "competition", "cancellation", "modification", "prior_info")
TYPE_LABEL = {"award": "awards", "competition": "tenders", "cancellation": "cancels", "modification": "modifies",
              "prior_info": "publishes a PIN / market consultation for"}


def build_tables(con):
    E = backtest.data_end(con)
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE cov AS
      SELECT buyer_key, CASE WHEN bool_or(from_ted_hist) THEN DATE '{backtest.HIST_COVER_START}'
                             ELSE DATE '{backtest.STARTER_COVER_START}' END cs
      FROM notices WHERE buyer_key IS NOT NULL GROUP BY 1;
    CREATE OR REPLACE TEMP TABLE ec AS SELECT DISTINCT event_id, cpv2 FROM event_cpv;
    CREATE OR REPLACE TEMP TABLE A AS
      SELECT e.event_id, e.buyer_key, e.country, e.notice_type typ, e.pub_date d, e.tender_ids, ec.cpv2 x
      FROM events e JOIN ec USING (event_id) JOIN cov USING (buyer_key)
      WHERE e.pub_date >= cov.cs AND e.notice_type IN {TYPES};
    CREATE OR REPLACE TEMP TABLE C AS
      SELECT e.event_id, e.buyer_key, e.pub_date d, e.tender_ids, ec.cpv2 y
      FROM events e JOIN ec USING (event_id) WHERE e.notice_type = 'competition';
    CREATE OR REPLACE TEMP TABLE P AS
      SELECT A.event_id, A.buyer_key, A.country, A.typ, A.d, A.x, C.y,
             bool_or(C.d - A.d BETWEEN 1 AND 90) b0, bool_or(C.d - A.d BETWEEN 91 AND 180) b1,
             bool_or(C.d - A.d BETWEEN 181 AND 365) b2, bool_or(C.d - A.d BETWEEN 366 AND 730) b3,
             min(C.event_id) ex_tender
      FROM A JOIN C ON C.buyer_key = A.buyer_key AND C.d > A.d AND C.d <= A.d + 730
                    AND NOT list_has_any(A.tender_ids, C.tender_ids)
      GROUP BY ALL;
    """)
    # buyer background: month-start anchors
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE M AS
      SELECT c.buyer_key, CAST(m AS DATE) m
      FROM cov c, generate_series(CAST(date_trunc('month', c.cs) AS TIMESTAMP), TIMESTAMP '{E}', INTERVAL 1 MONTH) g(m)
      WHERE c.buyer_key IN (SELECT DISTINCT buyer_key FROM A);
    CREATE OR REPLACE TEMP TABLE MH AS
      SELECT M.buyer_key, M.m, C.y,
             bool_or(C.d - M.m BETWEEN 1 AND 90) b0, bool_or(C.d - M.m BETWEEN 91 AND 180) b1,
             bool_or(C.d - M.m BETWEEN 181 AND 365) b2, bool_or(C.d - M.m BETWEEN 366 AND 730) b3
      FROM M JOIN C ON C.buyer_key = M.buyer_key AND C.d > M.m AND C.d <= M.m + 730
      GROUP BY ALL;
    """)
    return E


def score(con, E, period: str):
    """Return one row per (typ, x, y, bucket) for period in {'full','train','test'}."""
    out = []
    for k, (lo, hi) in enumerate(BUCKETS):
        if period == "train":
            a_cond, m_cond = f"d + {hi} < DATE '{SPLIT}'", f"m + {hi} < DATE '{SPLIT}'"
        elif period == "test":
            a_cond, m_cond = f"d >= DATE '{SPLIT}' AND d + {hi} <= DATE '{E}'", f"m >= DATE '{SPLIT}' AND m + {hi} <= DATE '{E}'"
        else:
            a_cond, m_cond = f"d + {hi} <= DATE '{E}'", f"m + {hi} <= DATE '{E}'"
        df = con.execute(f"""
        WITH ae AS (SELECT * FROM A WHERE {a_cond}),
        expo AS (SELECT typ, x, count(*) n_exposed, count(DISTINCT buyer_key) n_buyers_exposed FROM ae GROUP BY 1, 2),
        hits AS (SELECT P.typ, P.x, P.y, count(*) hits, count(DISTINCT P.buyer_key) support,
                        min(P.event_id) ex_event, min(P.ex_tender) ex_tender
                 FROM P JOIN ae USING (event_id, x) WHERE P.b{k} GROUP BY 1, 2, 3),
        bm AS (SELECT buyer_key, count(*) n_m FROM M WHERE {m_cond} GROUP BY 1),
        bh AS (SELECT buyer_key, y, count(*) h_m FROM MH WHERE b{k} AND {m_cond} GROUP BY 1, 2),
        brate AS (SELECT bm.buyer_key, bh.y, bh.h_m::DOUBLE / bm.n_m rate FROM bm JOIN bh USING (buyer_key)),
        base AS (SELECT ae.typ, ae.x, h.y, sum(coalesce(br.rate, 0)) sum_rate
                 FROM ae JOIN hits h ON h.typ = ae.typ AND h.x = ae.x
                 LEFT JOIN brate br ON br.buyer_key = ae.buyer_key AND br.y = h.y GROUP BY 1, 2, 3)
        SELECT h.*, expo.n_exposed, expo.n_buyers_exposed, base.sum_rate / expo.n_exposed AS baseline
        FROM hits h JOIN expo USING (typ, x) JOIN base USING (typ, x, y)
        """).df()
        df["bucket"] = f"{lo}-{hi}"
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df["confidence"] = df.hits / df.n_exposed
    df["lift"] = df.confidence / df.baseline.replace(0, np.nan)
    return df


def sentence(r):
    same = " (the same division again)" if r.x == r.y else ""
    return (f"After a buyer {TYPE_LABEL[r.typ]} **{cpv_name(r.x)}**, it tenders **{cpv_name(r.y)}**{same} within "
            f"**{r.bucket} days** in {r.confidence:.0%} of cases vs {r.baseline:.0%} background "
            f"(lift {r.lift:.1f}, {int(r.support)} buyers)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = duckdb.connect(DB, read_only=True)
    E = build_tables(con)
    full, train, test = score(con, E, "full"), score(con, E, "train"), score(con, E, "test")
    key = ["typ", "x", "y", "bucket"]
    sel = train[(train.support >= MIN_SUPPORT) & (train.lift >= MIN_LIFT)][key + ["confidence", "baseline", "lift", "support"]]
    sel = sel.rename(columns={c: f"train_{c}" for c in ["confidence", "baseline", "lift", "support"]})
    t = test[key + ["confidence", "baseline", "lift", "support", "n_exposed"]].rename(
        columns={c: f"test_{c}" for c in ["confidence", "baseline", "lift", "support", "n_exposed"]})
    f = full[(full.support >= MIN_SUPPORT) & (full.lift >= MIN_LIFT)].copy()
    f = f.merge(sel, on=key, how="left").merge(t, on=key, how="left")
    f["selected_on_train"] = f.train_lift.notna()
    f["held_up_on_test"] = f.selected_on_train & (f.test_lift >= 1.5)
    f["rank_score"] = f.lift * f.support
    f = f.sort_values("rank_score", ascending=False)
    f["rule_text"] = [sentence(r) for r in f.itertuples(index=False)]
    ex = dict(con.execute("SELECT event_id, url FROM events").fetchall())
    f["example_signal_url"] = f.ex_event.map(ex)
    f["example_tender_url"] = f.ex_tender.map(ex)
    cols = ["rule_text", "typ", "x", "y", "bucket", "confidence", "baseline", "lift", "support", "hits", "n_exposed",
            "train_lift", "test_lift", "test_confidence", "test_baseline", "test_support", "test_n_exposed",
            "selected_on_train", "held_up_on_test", "example_signal_url", "example_tender_url"]
    f[cols].to_csv(os.path.join(ROOT, "outputs", "mined_rules.csv"), index=False)
    # hold-out summary over rules selected on train
    s = sel.merge(t, on=key, how="left")
    ev = s[s.test_n_exposed.fillna(0) >= 20]
    summary = dict(selected_on_train=len(sel), evaluable_on_test=len(ev),
                   held_lift_ge_1_5=int((ev.test_lift >= 1.5).sum()), held_lift_ge_2=int((ev.test_lift >= 2).sum()),
                   median_train_lift=float(ev.train_lift.median()) if len(ev) else None,
                   median_test_lift=float(ev.test_lift.median()) if len(ev) else None)
    # does the miner rediscover Viran's example (new building -> fit-out)?
    viran = full[(full.x == "45") & (full.y.isin(["39", "38", "32", "48", "30", "31", "50", "90"]))
                 & (full.typ.isin(["award", "competition"]))].sort_values("lift", ascending=False)
    lines = ["# Mined precursor rules\n", "Generated by `python -m src.miner`. Plain-language rules; every number is a count "
             "ratio (see the docstring in `src/miner.py`).\n",
             f"Thresholds: support >= {MIN_SUPPORT} distinct buyers, lift >= {MIN_LIFT} over the buyer's own background.\n",
             "## Temporal hold-out\n",
             f"Rules selected on outcomes before {SPLIT}: {summary['selected_on_train']}. Evaluable after the split "
             f"(>= 20 exposed events): {summary['evaluable_on_test']}. Kept lift >= 1.5 on test: "
             f"{summary['held_lift_ge_1_5']}; lift >= 2: {summary['held_lift_ge_2']}. Median lift train "
             f"{summary['median_train_lift']}, test {summary['median_test_lift']}.\n",
             "## Top 25 (full data)\n"]
    for r in f.head(25).itertuples(index=False):
        ho = (f" · hold-out lift {r.test_lift:.1f}" if r.test_lift == r.test_lift and r.test_lift is not None else "")
        lines.append(f"- {r.rule_text}{ho}")
    lines += ["\n## Viran's example: after construction (45), does fit-out follow?\n"]
    for r in viran.head(12).itertuples(index=False):
        lines.append(f"- {sentence(r)}")
    with open(os.path.join(ROOT, "outputs", "mined_rules.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(summary)


if __name__ == "__main__":
    main()
