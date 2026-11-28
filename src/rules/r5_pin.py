"""R5 · PIN -> call. Baseline only: Viran already tracks PINs; our rules must beat this on warning time."""
import datetime as dt
import re

import pandas as pd

from . import Rule, sid

# direct-award / ex-ante transparency announcements are filed under prior_info but announce no competition
DIRECT_AWARD = re.compile(r"intensjon|intention|ex.ante|veat|suorahankin|jälki-ilmoitus|direktupphandl|"
                          r"vergabe ohne|sans publicité|aggiudicazione diretta|adjudicación directa|"
                          r"zamówienie z wolnej ręki|direct award", re.I)
VEAT_SUBTYPES = {"25", "26", "27", "28"}


class R5Pin(Rule):
    name = "R5"
    title = "PIN / market consultation -> call (baseline)"
    trigger = "a prior information notice or market consultation (direct-award announcements excluded)."
    prediction = "the same buyer publishes the call for the same need within 365 days."
    same_tender_ok = True  # a PIN and its call usually share the procedure id
    DAYS = 365

    def signals(self, con):
        df = con.execute("""
            SELECT e.event_id, e.buyer_key, e.buyer_name, e.country, e.pub_date, e.url, e.title,
                   list(DISTINCT json_extract_string(n.ted_fields, '$.notice_subtype')) subtypes,
                   list(DISTINCT json_extract_string(n.raw, '$.ted_type')) ted_types
            FROM events e JOIN event_notices m USING (event_id) JOIN notices n USING (notice_ref)
            WHERE e.notice_type = 'prior_info' GROUP BY ALL
        """).df()
        rows = []
        for r in df.itertuples(index=False):
            st = {s for s in (r.subtypes if r.subtypes is not None else []) if s}
            tt = {s for s in (r.ted_types if r.ted_types is not None else []) if s}
            if st & VEAT_SUBTYPES or "veat" in tt or DIRECT_AWARD.search(r.title or ""):
                continue
            d = pd.Timestamp(r.pub_date).date()
            rows.append(dict(
                signal_id=sid(self.name, r.event_id), rule=self.name, event_id=r.event_id, buyer_key=r.buyer_key,
                buyer_name=r.buyer_name, country=r.country, signal_date=d, signal_url=r.url, signal_title=r.title,
                window_start=d + dt.timedelta(days=1), window_end=d + dt.timedelta(days=self.DAYS),
                evidence=f"PIN / consultation published {d}: '{r.title}'",
            ))
        return pd.DataFrame(rows)
