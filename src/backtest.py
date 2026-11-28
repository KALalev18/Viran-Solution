"""Shared evaluation for every precursor rule.

A rule emits signals: (signal_id, rule, event_id, buyer_key, country, signal_date, signal_url,
window_start, window_end, evidence, ...extras). For each signal:

1. Coverage clipping. We can only see tenders where the data is complete enough:
   cover_start = 2023-11-01 for buyers included in the TED history pull, else 2025-12-01 (start of TED in the
   starter set); data_end = last publication date in the data.
   Observed window = [max(window_start, cover_start, signal_date + 1), min(window_end, data_end)].
   A signal is *evaluable* if the observed window is >= 30 days and >= 50% of the predicted window.
2. Hit = a competition of the same buyer that the matcher calls the same need, published inside the observed
   window. Headline uses strong-tier matches (hand-checked precision 95%); `hit_any` adds weak-tier matches.
   lead_days = tender publication - signal date (how much warning the signal gave).
3. Baselines (no rule should be trusted without one):
   * timing baseline: same buyer, same need, same window length, but placed at a random position in the
     observable period after the signal. If the rule knew nothing about *when*, its hit rate would equal this.
     Computed exactly (fraction of window positions that contain a matching tender), not by simulation.
   * control baseline (rule-specific, optional): the same window applied to comparable events *without* the
     trigger (e.g. successful awards instead of cancellations). Tests whether the trigger matters.
   lift = hit_rate / baseline_rate.
"""
import datetime as dt

import duckdb
import numpy as np
import pandas as pd

from . import match

HIST_COVER_START = dt.date(2023, 11, 1)
STARTER_COVER_START = dt.date(2025, 12, 1)
MIN_OBS_DAYS = 30
MIN_OBS_SHARE = 0.5
MAX_LOOKAHEAD = 1500
HOLDOUT = dt.date(2025, 1, 1)  # rule refinements were explored on earlier signals; report signals from here on separately


def data_end(con) -> dt.date:
    return con.execute("SELECT max(pub_date) FROM events").fetchone()[0]


def cover_starts(con) -> dict:
    rows = con.execute("SELECT DISTINCT buyer_key FROM notices WHERE from_ted_hist").fetchall()
    return {r[0]: HIST_COVER_START for r in rows}


def _to_date(x):
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, pd.Timestamp):
        return x.date()
    return x


def _timing_fraction(dates, p0: dt.date, p1: dt.date, L: int) -> float:
    """Share of length-L windows inside [p0, p1] that contain at least one of `dates`."""
    span = (p1 - p0).days + 1
    ds = sorted({d for d in dates if p0 <= d <= p1})
    if span <= 0:
        return np.nan
    if span <= L:
        return 1.0 if ds else 0.0
    last_start = p1 - dt.timedelta(days=L - 1)
    n_pos = (last_start - p0).days + 1
    covered, cur_lo, cur_hi = 0, None, None
    for d in ds:
        lo = max(p0, d - dt.timedelta(days=L - 1))
        hi = min(d, last_start)
        if lo > hi:
            continue
        if cur_hi is not None and lo <= cur_hi + dt.timedelta(days=1):
            cur_hi = max(cur_hi, hi)
        else:
            if cur_hi is not None:
                covered += (cur_hi - cur_lo).days + 1
            cur_lo, cur_hi = lo, hi
    if cur_hi is not None:
        covered += (cur_hi - cur_lo).days + 1
    return covered / n_pos


def evaluate(con: duckdb.DuckDBPyConnection, sig: pd.DataFrame, same_tender_ok: bool = False) -> pd.DataFrame:
    """Add coverage, hit and baseline columns to a signals frame."""
    if sig.empty:
        return sig
    sig = sig.copy()
    for c in ("signal_date", "window_start", "window_end"):
        sig[c] = sig[c].map(_to_date)
    E = data_end(con)
    cov = cover_starts(con)
    con.register("sig_tmp", sig[["signal_id", "event_id", "buyer_key", "signal_date"]])
    pr = match.pairs(con, "SELECT event_id, buyer_key, signal_date, signal_id FROM sig_tmp",
                     min_gap=1, max_gap=MAX_LOOKAHEAD, same_tender_ok=same_tender_ok)
    con.unregister("sig_tmp")
    by_sig = {k: g.sort_values("r_date") for k, g in pr.groupby("signal_id")} if len(pr) else {}

    out = []
    for r in sig.itertuples(index=False):
        cs = cov.get(r.buyer_key, STARTER_COVER_START)
        o0 = max(r.window_start, cs, r.signal_date + dt.timedelta(days=1))
        o1 = min(r.window_end, E)
        nominal = (r.window_end - r.window_start).days + 1
        L = (o1 - o0).days + 1
        evaluable = L >= MIN_OBS_DAYS and L >= MIN_OBS_SHARE * nominal
        g = by_sig.get(r.signal_id)
        res = dict(cover_start=cs, obs_start=o0, obs_end=o1, obs_days=max(L, 0), evaluable=evaluable,
                   hit=False, hit_any=False, lead_days=None, tender_event_id=None, tender_date=None,
                   tender_url=None, tender_title=None, match_score=None, match_reasons=None, match_tier=None,
                   timing_baseline=np.nan, timing_baseline_any=np.nan)
        if g is not None:
            g = g.assign(r_date=g.r_date.map(_to_date))
            inwin = g[(g.r_date >= o0) & (g.r_date <= o1)]
            strong = inwin[inwin.tier == "strong"]
            res["hit"] = len(strong) > 0
            res["hit_any"] = len(inwin) > 0
            best = strong.iloc[0] if len(strong) else (inwin.iloc[0] if len(inwin) else None)
            if best is not None:
                res.update(lead_days=(best.r_date - r.signal_date).days, tender_event_id=best.r_event_id,
                           tender_date=best.r_date, tender_url=best.r_url, tender_title=best.r_title,
                           match_score=best.score, match_reasons=best.reasons, match_tier=best.tier)
        if evaluable:
            p0, p1 = max(r.signal_date + dt.timedelta(days=1), cs), E
            sd = [] if g is None else list(g[g.tier == "strong"].r_date)
            ad = [] if g is None else list(g.r_date)
            res["timing_baseline"] = _timing_fraction(sd, p0, p1, L)
            res["timing_baseline_any"] = _timing_fraction(ad, p0, p1, L)
        out.append(res)
    return pd.concat([sig.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def summarize(rule: str, ev: pd.DataFrame, control: pd.DataFrame | None = None, baseline_kind: str = "timing") -> dict:
    e = ev[ev.evaluable] if len(ev) else ev
    hits = e[e.hit] if len(e) else e
    lead = hits.lead_days.astype(float) if len(hits) else pd.Series(dtype=float)
    hr = len(hits) / len(e) if len(e) else np.nan
    hra = e.hit_any.mean() if len(e) else np.nan
    if baseline_kind == "control" and control is not None and len(control):
        ce = control[control.evaluable]
        base = ce.hit.mean() if len(ce) else np.nan
        base_any = ce.hit_any.mean() if len(ce) else np.nan
        n_ctrl = len(ce)
    else:
        base = e.timing_baseline.mean() if len(e) else np.nan
        base_any = e.timing_baseline_any.mean() if len(e) else np.nan
        n_ctrl = None
    def _rate(d, col="hit"):
        return d[col].mean() if len(d) else np.nan
    eh = e[pd.to_datetime(e.signal_date).dt.date >= HOLDOUT] if len(e) else e
    hr_h = _rate(eh)
    if baseline_kind == "control" and control is not None and len(control):
        ch = ce[pd.to_datetime(ce.signal_date).dt.date >= HOLDOUT]
        base_h = _rate(ch)
    else:
        base_h = eh.timing_baseline.mean() if len(eh) else np.nan
    return dict(
        hit_rate_holdout=round(hr_h, 3) if hr_h == hr_h else None,
        lift_holdout=round(hr_h / base_h, 2) if base_h and base_h == base_h and hr_h == hr_h else None,
        n_evaluable_holdout=len(eh),
        rule=rule, n_signals=len(ev), n_evaluable=len(e), hits=len(hits), hit_rate=round(hr, 3) if hr == hr else None,
        median_lead_days=float(lead.median()) if len(lead) else None,
        p25=float(lead.quantile(.25)) if len(lead) else None, p75=float(lead.quantile(.75)) if len(lead) else None,
        baseline_kind=baseline_kind, baseline_rate=round(base, 3) if base == base else None,
        lift=round(hr / base, 2) if base and base == base and hr == hr else None,
        timing_baseline=round(e.timing_baseline.mean(), 3) if len(e) else None,
        hit_rate_incl_weak=round(hra, 3) if hra == hra else None,
        baseline_incl_weak=round(base_any, 3) if base_any == base_any else None,
        n_control=n_ctrl,
        n_buyers_hit=hits.buyer_key.nunique() if len(hits) else 0,
    )
