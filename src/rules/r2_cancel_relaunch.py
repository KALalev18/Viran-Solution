"""R2 · Cancellation -> relaunch."""
import datetime as dt
import json
import re

import pandas as pd

from . import Rule, sid

# TED eForms non-award-justification codes -> plain reason
TED_REASON = {"no-rece": "no bids", "all-rej": "all bids rejected / non-compliant", "chan-need": "change of need",
              "ins-fund": "over budget / insufficient funds", "tch-pr-error": "technical or procedural error",
              "rev-buyer": "review / complaint", "other": None}
# multilingual keyword fallbacks (checked against title + description + raw text); order = priority
REASON_PATTERNS = [
    ("no bids", r"no (tenders|bids|offers)|ei (saatu|tullut) (yhtään )?tarjouksi|ingen (tilbud|anbud)|inga anbud|"
                r"keine angebote|kein angebot|infructueu|aucune offre|sin ofertas|desiert|nessuna offerta|deserta|"
                r"geen inschrijving|brak ofert|nenhuma proposta"),
    ("over budget / insufficient funds", r"over budget|exceed(ed|s)? the budget|ylitti|määrärah|overst(e|i)g|budget|"
                r"haushaltsmittel|insuffisan|presupuest|eccede|stanowisk.*budżet|przekracza"),
    ("all bids rejected / non-compliant", r"all (tenders|bids) (were )?rejected|non-?compliant|tarjoukset hylättiin|"
                r"forkast|ogiltig|ungültig|irrégulièr|inadmissib|non conform"),
    ("change of need", r"change of need|needs? (have|has) changed|tarve (on )?muuttun|behov(et)? (er|har) endr|"
                r"bedarf.*entfallen|besoin.*modifi|cambio de necesidad"),
    ("spec / documents unclear", r"not described as clearly|unclear|epäselv|uklar|otydlig|unklar|ambigu|"
                r"error in the (documents|tender)|virhe|feil i|fel i|fehler"),
]


def extract_reason(raw: str, text: str):
    """Return (reason, source) where source says which field the reason came from."""
    try:
        d = json.loads(raw) if raw else {}
    except Exception:
        d = {}
    codes = d.get("non-award-justification") if isinstance(d, dict) else None
    if isinstance(codes, list):
        for c in codes:
            if TED_REASON.get(c):
                return TED_REASON[c], f"TED non-award-justification={c}"
    blob = " ".join([text or "", raw or ""]).lower()
    for reason, pat in REASON_PATTERNS:
        m = re.search(pat, blob)
        if m:
            return reason, f'keyword "{m.group(0)}"'
    if isinstance(codes, list) and "other" in codes:
        return "other (stated)", "TED non-award-justification=other"
    return "unknown", None


class R2CancelRelaunch(Rule):
    name = "R2"
    title = "Cancellation -> relaunch"
    trigger = "a cancellation / discontinued-procedure notice."
    prediction = "the same buyer publishes a competition for the same need within 180 days."
    baseline_kind = "control"
    same_tender_ok = True  # national portals often relaunch under the same procedure id
    DAYS = 180

    def signals(self, con):
        df = con.execute("""
            SELECT e.event_id, e.buyer_key, e.buyer_name, e.country, e.pub_date, e.url, e.title, e.description,
                   string_agg(n.raw, ' ') raw
            FROM events e JOIN event_notices m USING (event_id) JOIN notices n USING (notice_ref)
            WHERE e.notice_type = 'cancellation' GROUP BY ALL
        """).df()
        rows = []
        for r in df.itertuples(index=False):
            # TED raw is one JSON per notice; use the first parseable one for codes
            reason, src = "unknown", None
            for part in (r.raw or "").split("} {"):
                p = part if part.startswith("{") else "{" + part
                p = p if p.endswith("}") else p + "}"
                reason, src = extract_reason(p, f"{r.title} {r.description or ''}")
                if reason != "unknown":
                    break
            d = pd.Timestamp(r.pub_date).date()
            rows.append(dict(
                signal_id=sid(self.name, r.event_id), rule=self.name, event_id=r.event_id, buyer_key=r.buyer_key,
                buyer_name=r.buyer_name, country=r.country, signal_date=d, signal_url=r.url, signal_title=r.title,
                window_start=d + dt.timedelta(days=1), window_end=d + dt.timedelta(days=self.DAYS),
                evidence=f"Cancelled {d}: '{r.title}'. Reason: {reason}" + (f" ({src})" if src else ""),
                cancel_reason=reason, reason_source=src,
            ))
        return pd.DataFrame(rows)

    def control(self, con):
        """Control: successful awards. After an award, how often does the same need get tendered within 180 d?"""
        df = con.execute("""SELECT event_id, buyer_key, buyer_name, country, pub_date, url, title FROM events
                            WHERE notice_type = 'award'""").df()
        rows = []
        for r in df.itertuples(index=False):
            d = pd.Timestamp(r.pub_date).date()
            rows.append(dict(signal_id=sid("R2ctl", r.event_id), rule="R2-control", event_id=r.event_id,
                             buyer_key=r.buyer_key, buyer_name=r.buyer_name, country=r.country, signal_date=d,
                             signal_url=r.url, signal_title=r.title, window_start=d + dt.timedelta(days=1),
                             window_end=d + dt.timedelta(days=self.DAYS), evidence="control: successful award"))
        return pd.DataFrame(rows)
