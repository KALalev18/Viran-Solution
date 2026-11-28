"""R1 · Contract expiry -> re-tender."""
import datetime as dt
import re

import pandas as pd

from . import Rule, sid, safe_dates

AWARD_INFO_SQL = """
WITH en AS (SELECT * FROM event_notices),
ev AS (SELECT * FROM events WHERE notice_type = 'award'),
nd AS (SELECT notice_ref, min(awarded_at) awarded_at FROM awards GROUP BY 1),
ln AS (SELECT en.event_id,
              max(coalesce(l.contract_end, l.contract_start + CAST(l.contract_duration_days AS INT),
                           nd.awarded_at + CAST(l.contract_duration_days AS INT))) AS end_lot,
              max(l.contract_duration_days) AS dur
       FROM lots l JOIN en USING (notice_ref) LEFT JOIN nd USING (notice_ref)
       WHERE l.notice_type = 'award' GROUP BY 1),
tf AS (SELECT en.event_id, max(t.duration_end) dend, max(t.renewal_max) renewals, max(t.price_weight) price_weight,
              bool_or(t.framework) framework
       FROM ted t JOIN en USING (notice_ref) GROUP BY 1),
ab AS (SELECT en.event_id, min(a.tenders_received) bids, mode(a.company) FILTER (WHERE a.company <> '') incumbent,
              min(a.awarded_at) awarded_at
       FROM awards a JOIN en USING (notice_ref) GROUP BY 1),
cd AS (SELECT CAST(tender_id AS VARCHAR) tid, max(contract_duration_days) cdur, max(contract_end) cend
       FROM lots WHERE notice_type = 'competition' GROUP BY 1),
cp AS (SELECT event_id, list(DISTINCT cpv2) cpv2s FROM event_cpv GROUP BY 1),
cn AS (SELECT e.event_id, max(cd.cdur) cdur, max(cd.cend) cend
       FROM (SELECT event_id, unnest(tender_ids) tid FROM ev) e JOIN cd USING (tid) GROUP BY 1)
SELECT ev.event_id, ev.buyer_key, ev.buyer_name, ev.country, ev.pub_date, ev.url, ev.title, ev.value,
       coalesce(ln.end_lot, tf.dend, cn.cend,
                coalesce(ab.awarded_at, ev.pub_date) + CAST(cn.cdur AS INT),
                CASE WHEN ln.dur IS NOT NULL THEN ev.pub_date + CAST(ln.dur AS INT) END) AS end_date,
       CASE WHEN ln.end_lot IS NOT NULL THEN 'award notice: lot end date / start + duration'
            WHEN tf.dend IS NOT NULL THEN 'award notice: TED duration end'
            WHEN cn.cend IS NOT NULL THEN 'call notice of the same procedure: end date'
            WHEN cn.cdur IS NOT NULL THEN 'award date + duration stated in the call notice'
            WHEN ln.dur IS NOT NULL THEN 'award publication + duration (approx.)' END AS end_source,
       ln.dur AS duration_days, tf.renewals, tf.price_weight, tf.framework, ab.bids, ab.incumbent, ab.awarded_at, cp.cpv2s
FROM ev LEFT JOIN ln USING (event_id) LEFT JOIN tf USING (event_id) LEFT JOIN ab USING (event_id) LEFT JOIN cn USING (event_id) LEFT JOIN cp USING (event_id)
"""


def norm_company(s):
    if not isinstance(s, str):
        return None
    s = s.lower()
    s = re.sub(r"\b(oy|oyj|ab|as|asa|a/s|gmbh|ag|sa|s\.a\.|srl|bv|nv|ltd|limited|sp\. z o\.o\.|spa|aps)\b", " ", s)
    s = re.sub(r"[^\w]+", " ", s)
    return s.strip() or None


def award_info(con) -> pd.DataFrame:
    df = con.execute(AWARD_INFO_SQL).df()
    for c in ("bids", "renewals", "duration_days", "price_weight", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in ("pub_date", "end_date", "awarded_at"):
        df[c] = safe_dates(df[c])
    return df


def contestable_points(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit points table. Never an opaque score."""
    df = df.copy()
    df["inc_norm"] = df.incumbent.map(norm_company)
    wins = df.dropna(subset=["inc_norm"]).groupby(["buyer_key", "inc_norm"]).event_id.nunique()
    df["incumbent_wins_at_buyer"] = [wins.get((b, i), 0) if i else 0 for b, i in zip(df.buyer_key, df.inc_norm)]
    v = df[(df.value > 0) & (df.value < 1e9)]
    p75 = v.groupby("country").value.quantile(0.75)
    df["country_p75"] = df.country.map(p75)
    pts, why = [], []
    for r in df.itertuples(index=False):
        p, w = 0, []
        if r.bids == 1:
            p += 2; w.append("single bid +2")
        if pd.notna(r.bids) and r.bids <= 2:
            p += 1; w.append(f"{int(r.bids)} bid(s) <= 2 +1")
        if pd.notna(r.price_weight) and r.price_weight >= 70:
            p += 1; w.append(f"price weight {r.price_weight:.0f}% +1")
        if r.incumbent_wins_at_buyer >= 2:
            p += 1; w.append(f"incumbent won {r.incumbent_wins_at_buyer} contracts here +1")
        if pd.notna(r.value) and pd.notna(r.country_p75) and r.country_p75 < r.value < 1e9:
            p += 1; w.append("value above country P75 +1")
        pts.append(p); why.append("; ".join(w) or "no contestability flags")
    df["contestable_points"] = pts
    df["contestable_why"] = why
    return df


ONE_OFF_CPV2 = {"45", "71", "44", "39", "43", "42"}  # works, design, materials, furniture, machinery: bought per project


def segment_filter(df: pd.DataFrame) -> pd.Series:
    """True = keep. Two explicit exclusions (found in 2023-24 signals, confirmed on 2025+ signals):
    1. renewal options > 0: the stated end is only the base period; options push the real re-tender later.
    2. purely one-off project CPV divisions (works, design, furniture ...): a finished building is not re-tendered."""
    opts = df.renewals.fillna(0) > 0
    one_off = df.cpv2s.map(lambda xs: xs is not None and len(xs) > 0 and set(xs) <= ONE_OFF_CPV2)
    return ~opts & ~one_off


class R1Expiry(Rule):
    name = "R1"
    title = "Contract expiry -> re-tender (recurring needs, no renewal options)"
    refined = True
    trigger = ("an award notice states when the contract ends (lot end date, or start/award date + duration), the "
               "contract has no renewal options and is not a one-off works/design/furniture purchase. "
               "Signal date = the award notice's publication date, i.e. when the end date became public.")
    prediction = "the same buyer publishes a competition for the same need within [end - 365 d, end + 60 d]."
    BEFORE, AFTER = 365, 60
    baseline_kind = "control"

    def control(self, con):
        """Control: awards with a known end date that is NOT due in the window. Same window length (425 d) starting the
        day after the award, kept only if the contract's own re-tender window starts after it. Any same-need tender in
        this window happens without an expiring contract, so it measures the background rate of repeat purchases."""
        df = award_info(con)
        df = df[df.end_date.notna()]
        if self.refined:
            df = df[segment_filter(df)]
        L = self.BEFORE + self.AFTER
        rows = []
        for r in df.itertuples(index=False):
            w0, w1 = r.pub_date + dt.timedelta(days=1), r.pub_date + dt.timedelta(days=L)
            if r.end_date - dt.timedelta(days=self.BEFORE) <= w1:
                continue
            rows.append(dict(signal_id=sid("R1ctl", r.event_id), rule="R1-control", event_id=r.event_id,
                             buyer_key=r.buyer_key, buyer_name=r.buyer_name, country=r.country, signal_date=r.pub_date,
                             signal_url=r.url, signal_title=r.title, window_start=w0, window_end=w1,
                             evidence=f"control: contract ends {r.end_date}, not due in window"))
        return pd.DataFrame(rows)

    def signals(self, con):
        df = contestable_points(award_info(con))
        df = df[df.end_date.notna()]
        if self.refined:
            df = df[segment_filter(df)]
        df = df[(df.end_date > df.pub_date + dt.timedelta(days=30)) & (df.end_date < df.pub_date + dt.timedelta(days=3650))]
        rows = []
        for r in df.itertuples(index=False):
            ren = f"; up to {int(r.renewals)} renewal(s) possible" if pd.notna(r.renewals) and r.renewals > 0 else ""
            rows.append(dict(
                signal_id=sid(self.name, r.event_id), rule=self.name, event_id=r.event_id, buyer_key=r.buyer_key,
                buyer_name=r.buyer_name, country=r.country, signal_date=r.pub_date, signal_url=r.url, signal_title=r.title,
                window_start=r.end_date - dt.timedelta(days=self.BEFORE), window_end=r.end_date + dt.timedelta(days=self.AFTER),
                evidence=f"Award published {r.pub_date}: contract to {r.incumbent or 'n/a'} ends {r.end_date} "
                         f"({r.end_source}); bids received: {int(r.bids) if pd.notna(r.bids) else 'n/a'}{ren}",
                end_date=r.end_date, end_source=r.end_source, incumbent=r.incumbent,
                bids=r.bids, price_weight=r.price_weight, renewals=r.renewals, framework=r.framework, value=r.value,
                contestable_points=r.contestable_points, contestable_why=r.contestable_why,
            ))
        return pd.DataFrame(rows)


class R1Raw(R1Expiry):
    """The brief's original R1 (any award with an end date), kept to show what the refinement buys."""
    name = "R1-raw"
    title = "Contract expiry -> re-tender (all awards, brief's version)"
    refined = False
