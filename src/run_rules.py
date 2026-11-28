"""Run every rule, backtest it, write outputs/rules_summary.csv and outputs/backtest/<rule>.csv.

  python -m src.run_rules
"""
import os
import sys

import duckdb
import pandas as pd

from .load import DB, ROOT
from . import backtest
from .rules.r1_expiry import R1Expiry, R1Raw
from .rules.r2_cancel_relaunch import R2CancelRelaunch
from .rules.r3_extension import R3Extension
from .rules.r5_pin import R5Pin
from .rules import r4_doc_foreshadow as r4

OUT = os.path.join(ROOT, "outputs")
BT = os.path.join(OUT, "backtest")
RULES = [R1Expiry(), R1Raw(), R2CancelRelaunch(), R3Extension(), R5Pin()]


def run(con, rules=RULES, with_r4=True):
    os.makedirs(BT, exist_ok=True)
    rows, evaluated = [], {}
    for rule in rules:
        sig = rule.signals(con)
        ev = backtest.evaluate(con, sig, same_tender_ok=rule.same_tender_ok)
        ctl = rule.control(con)
        ctl_ev = backtest.evaluate(con, ctl, same_tender_ok=rule.same_tender_ok) if ctl is not None else None
        s = backtest.summarize(rule.name, ev, ctl_ev, rule.baseline_kind)
        s["title"] = rule.title
        rows.append(s)
        evaluated[rule.name] = ev
        ev.to_csv(os.path.join(BT, f"{rule.name}.csv"), index=False, encoding="utf-8")
        if ctl_ev is not None:
            ctl_ev.to_csv(os.path.join(BT, f"{rule.name}_control.csv"), index=False, encoding="utf-8")
        print(f"{rule.name}: {s}", flush=True)
    if with_r4 and os.path.exists(r4.HITS):
        rule = r4.R4DocForeshadow()
        ev = r4.evaluate(con, rule.signals(con))
        s = backtest.summarize(rule.name, ev, None, rule.baseline_kind)
        s["title"] = rule.title
        rows.insert(4, s)
        evaluated[rule.name] = ev
        ev.to_csv(os.path.join(BT, "R4.csv"), index=False, encoding="utf-8")
        print(f"R4: {s}", flush=True)
    summ = pd.DataFrame(rows)
    cols = ["rule", "title", "n_signals", "n_evaluable", "hits", "hit_rate", "median_lead_days", "p25", "p75",
            "baseline_kind", "baseline_rate", "lift", "timing_baseline", "hit_rate_incl_weak", "baseline_incl_weak",
            "n_control", "n_buyers_hit", "n_evaluable_holdout", "hit_rate_holdout", "lift_holdout"]
    summ[[c for c in cols if c in summ.columns]].to_csv(os.path.join(OUT, "rules_summary.csv"), index=False)
    return summ, evaluated


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    con = duckdb.connect(DB)
    summ, _ = run(con)
    print(summ)
