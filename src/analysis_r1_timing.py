"""When do re-tenders happen relative to contract end? Exposure-corrected hazard.

For every award with a known end date, and every 60-day bin of offset (tender date - contract end):
  exposed = the bin lies inside the observable period (after the award, within coverage, before data end)
  event   = a strong-tier same-need competition of the same buyer was published inside the bin
hazard(bin) = events / exposed. Same thing by time since award, for comparison.
If expiry drives re-tendering, the hazard should peak just before contract end, independent of contract length.

  python -m src.analysis_r1_timing  -> outputs/r1_timing.csv, outputs/r1_timing_by_length.csv
"""
import datetime as dt
import os
import sys

import duckdb
import numpy as np
import pandas as pd

from . import backtest, match
from .load import DB, ROOT
from .rules.r1_expiry import R1Expiry

BIN = 60
OFF_RANGE = (-720, 240)
SINCE_RANGE = (0, 960)


def compute(con):
    sig = R1Expiry().signals(con)
    E = backtest.data_end(con)
    cov = backtest.cover_starts(con)
    con.register("sig_tmp", sig[["signal_id", "event_id", "buyer_key", "signal_date"]])
    pr = match.pairs(con, "SELECT event_id, buyer_key, signal_date, signal_id FROM sig_tmp", min_gap=1, max_gap=1500)
    con.unregister("sig_tmp")
    pr = pr[pr.tier == "strong"]
    pr["r_date"] = pd.to_datetime(pr.r_date).dt.date
    tend = {k: list(g.r_date) for k, g in pr.groupby("signal_id")}
    rows = []
    for r in sig.itertuples(index=False):
        cs = cov.get(r.buyer_key, backtest.STARTER_COVER_START)
        o0, o1 = max(cs, r.signal_date + dt.timedelta(days=1)), E
        dates = tend.get(r.signal_id, [])
        length = (r.end_date - r.signal_date).days
        for kind, anchor, (lo, hi) in (("offset_to_end", r.end_date, OFF_RANGE), ("since_award", r.signal_date, SINCE_RANGE)):
            for b in range(lo, hi, BIN):
                b0, b1 = anchor + dt.timedelta(days=b), anchor + dt.timedelta(days=b + BIN - 1)
                if b0 < o0 or b1 > o1:
                    continue
                if kind == "since_award" and b0 > r.end_date - dt.timedelta(days=365):
                    continue  # only count time before the re-tender window (pure background)
                ev = any(b0 <= d <= b1 for d in dates)
                rows.append((kind, b, length, ev))
    df = pd.DataFrame(rows, columns=["kind", "bin_start", "contract_days", "event"])
    return df


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = duckdb.connect(DB, read_only=True)
    df = compute(con)
    hz = df.groupby(["kind", "bin_start"]).event.agg(exposed="size", events="sum").reset_index()
    hz["hazard"] = hz.events / hz.exposed
    hz.to_csv(os.path.join(ROOT, "outputs", "r1_timing.csv"), index=False)
    df["length"] = pd.cut(df.contract_days, [0, 365, 730, 1100, 4000], labels=["<=1y", "1-2y", "2-3y", ">3y"])
    bl = df[df.kind == "offset_to_end"].groupby(["length", "bin_start"], observed=True).event.agg(
        exposed="size", events="sum").reset_index()
    bl["hazard"] = bl.events / bl.exposed
    bl.to_csv(os.path.join(ROOT, "outputs", "r1_timing_by_length.csv"), index=False)
    pd.set_option("display.width", 200)
    print(hz.to_string())
    print(bl.pivot(index="bin_start", columns="length", values="hazard").round(3).to_string())
    print(bl.pivot(index="bin_start", columns="length", values="exposed").to_string())


if __name__ == "__main__":
    main()
