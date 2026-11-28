"""R3 · Extension / modification -> incumbent being stretched -> re-tender soon."""
import datetime as dt
import re

import pandas as pd

from . import Rule, sid, safe_date

CORRIGENDUM = re.compile(r"corrigend|oikaisu|korjaus|rättelse|berichtig|rectif|correc|errat|retting|korrigering", re.I)


class R3Extension(Rule):
    name = "R3"
    title = "Contract extension -> re-tender"
    trigger = ("a modification notice that states a (new) contract end date. Corrigenda are dropped by keyword "
               "(corrigendum / oikaisu / rättelse / Berichtigung / rectificatif ...), since some national 'modification' "
               "notices are really corrections.")
    prediction = "the same buyer re-tenders the same need between the modification and the new end date + 90 days."
    AFTER = 90

    def signals(self, con):
        df = con.execute("""
            WITH en AS (SELECT * FROM event_notices),
            le AS (SELECT en.event_id,
                          max(coalesce(l.contract_end, l.contract_start + CAST(l.contract_duration_days AS INT))) lend
                   FROM lots l JOIN en USING (notice_ref) WHERE l.notice_type = 'modification' GROUP BY 1),
            te AS (SELECT en.event_id, max(t.duration_end) tend FROM ted t JOIN en USING (notice_ref) GROUP BY 1)
            SELECT e.event_id, e.buyer_key, e.buyer_name, e.country, e.pub_date, e.url, e.title,
                   coalesce(le.lend, te.tend) new_end, e.description
            FROM events e LEFT JOIN le USING (event_id) LEFT JOIN te USING (event_id)
            WHERE e.notice_type = 'modification'
        """).df()
        n_all = len(df)
        df = df[~df.title.fillna("").str.contains(CORRIGENDUM)]
        n_corr = n_all - len(df)
        df = df[df.new_end.notna()]
        rows = []
        for r in df.itertuples(index=False):
            d = pd.Timestamp(r.pub_date).date()
            end = safe_date(r.new_end)
            if end is None:
                continue
            if end <= d + dt.timedelta(days=30) or end > d + dt.timedelta(days=3650):
                continue
            rows.append(dict(
                signal_id=sid(self.name, r.event_id), rule=self.name, event_id=r.event_id, buyer_key=r.buyer_key,
                buyer_name=r.buyer_name, country=r.country, signal_date=d, signal_url=r.url, signal_title=r.title,
                window_start=d + dt.timedelta(days=1), window_end=end + dt.timedelta(days=self.AFTER),
                evidence=f"Modification published {d}: contract now runs to {end}", new_end=end,
            ))
        out = pd.DataFrame(rows)
        out.attrs["dropped"] = dict(modifications=n_all, corrigenda_dropped=n_corr, with_end_date=len(df))
        return out
