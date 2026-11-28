"""Precursor rules. Each rule is a plain class with name, title, explain() and signals(con) -> DataFrame.

Signal columns: signal_id, rule, event_id, buyer_key, buyer_name, country, signal_date, signal_url, signal_title,
window_start, window_end, evidence, plus rule-specific extras.
"""
import datetime as dt
import hashlib

import pandas as pd


def safe_date(x):
    """Any date-like -> datetime.date, or None when missing or implausible (source typos like year 12024)."""
    if x is None or (isinstance(x, float) and x != x) or x is pd.NaT:
        return None
    try:
        d = x if isinstance(x, dt.date) and not isinstance(x, dt.datetime) else pd.Timestamp(x).date()
    except (ValueError, TypeError, OverflowError, NotImplementedError, pd.errors.OutOfBoundsDatetime):
        return None
    return d if 2000 <= d.year <= 2060 else None


def safe_dates(series):
    return series.astype(object).map(safe_date)


def sid(rule: str, *parts) -> str:
    return f"{rule}-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8]


class Rule:
    name = "R?"
    title = ""
    trigger = ""
    prediction = ""
    baseline_kind = "timing"
    same_tender_ok = False

    def explain(self) -> str:
        return f"**{self.name} · {self.title}**\n- Trigger: {self.trigger}\n- Prediction: {self.prediction}"

    def signals(self, con):
        raise NotImplementedError

    def control(self, con):
        """Optional control signals for a control baseline."""
        return None
