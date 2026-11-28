"""The "same purchase again?" matcher. Explicit points, no ML.

is_same_need(a, b) -> (bool, score, reasons)            -- rule v2 (tuned once, see outputs/matcher_validation.md)
  required : same buyer_key
  required : title similarity >= 60 (rapidfuzz token_set_ratio on cleaned titles, years/numbers removed)
  CPV      : +3 same cpv5 | +2 same cpv3 | +1 same cpv2   (best level over all code pairs)
  title    : +3 sim >= 90 | +2 sim >= 75 | +1 sim >= 60
  NUTS     : +1 a shared NUTS code at level 2 or deeper (>= 4 chars; country-only codes don't count)
  match if score >= THRESHOLD (5)
  tier     : 'strong' if title sim >= 90, else 'weak' (weak matches are mostly "same buyer, sibling purchase")

Rule v1 (from the brief: title +2 >=70 / +1 >=50, threshold 4, no title gate) gave 10/30 = 33% precision on a
hand-checked sample: "same CPV5 + same region" fired for any two purchases of the same hospital. Every true match
had title sim >= 60, hence the gate.

Batch version `pairs()` computes exactly the same points for many candidate pairs at once:
it pre-filters in SQL on (same buyer, >=1 shared cpv2) - lossless, because without CPV points the
maximum is 3+1 = 4 < THRESHOLD - then scores titles in Python with the same function.
"""
from dataclasses import dataclass

import duckdb
import pandas as pd
from rapidfuzz import fuzz

RULE_VERSION = "v2"
THRESHOLD = 5
CPV_POINTS = {5: 3, 3: 2, 2: 1}
TITLE_GATE = 60
TITLE_POINTS = [(90, 3), (75, 2), (60, 1)]
STRONG_TITLE = 90  # tier: 'strong' = match with title sim >= 90 (hand-check: near-perfect), else 'weak'


def _set(x) -> set:
    """None / list / numpy array -> set of str."""
    if x is None:
        return set()
    try:
        return {str(v) for v in x if v is not None}
    except TypeError:
        return set()


def cpv_level(a_codes, b_codes) -> int:
    """Deepest shared CPV prefix level among (5, 3, 2); 0 if none."""
    a, b = _set(a_codes), _set(b_codes)
    for lvl in (5, 3, 2):
        if {x[:lvl] for x in a} & {x[:lvl] for x in b}:
            return lvl
    return 0


def nuts_overlap(a_nuts, b_nuts) -> bool:
    a = {x for x in _set(a_nuts) if len(x) >= 4}
    b = {x for x in _set(b_nuts) if len(x) >= 4}
    return any(x.startswith(y) or y.startswith(x) for x in a for y in b)


def points(same_buyer: bool, lvl: int, title_sim: float, nuts: bool):
    reasons, s = [], 0
    if not same_buyer:
        return False, 0, ["different buyer"]
    reasons.append("same buyer")
    if lvl:
        s += CPV_POINTS[lvl]
        reasons.append(f"CPV{lvl} match +{CPV_POINTS[lvl]}")
    for cut, pts in TITLE_POINTS:
        if title_sim >= cut:
            s += pts
            reasons.append(f"title sim {title_sim:.0f} +{pts}")
            break
    else:
        reasons.append(f"title sim {title_sim:.0f} < {TITLE_GATE} (gate fails)")
    if nuts:
        s += 1
        reasons.append("NUTS overlap +1")
    return (s >= THRESHOLD and title_sim >= TITLE_GATE), s, reasons


def title_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(fuzz.token_set_ratio(a, b))


@dataclass
class Ev:
    buyer_key: str
    cpv8: list
    sim_title: str
    nuts_codes: list


def is_same_need(a: Ev, b: Ev):
    return points(a.buyer_key == b.buyer_key, cpv_level(a.cpv8, b.cpv8),
                  title_sim(a.sim_title, b.sim_title), nuts_overlap(a.nuts_codes, b.nuts_codes))


def pairs(con: duckdb.DuckDBPyConnection, left_sql: str, right_types=("competition",),
          min_gap: int = 1, max_gap: int = 730, keep_below: bool = False,
          same_tender_ok: bool = False) -> pd.DataFrame:
    """Score every (left event, later right event) pair of the same buyer.

    left_sql: SQL returning at least (event_id, buyer_key, signal_date). Extra columns are carried.
    right side: events of `right_types` published signal_date+min_gap .. signal_date+max_gap,
    not sharing a tender_id with the left event (a new procedure, not the same one) unless same_tender_ok
    (PIN -> its own call, cancellation -> relaunch under the same id).
    """
    types = ",".join(f"'{t}'" for t in right_types)
    df = con.execute(f"""
    WITH L AS ({left_sql}),
    lc AS (SELECT event_id, list(DISTINCT cpv8) cpv8 FROM event_cpv GROUP BY 1),
    R AS (SELECT e.*, lc.cpv8 FROM events e JOIN lc USING (event_id) WHERE e.notice_type IN ({types})),
    LL AS (SELECT L.*, le.tender_ids l_tids, le.sim_title l_sim, le.nuts_codes l_nuts, lc.cpv8 l_cpv
           FROM L JOIN events le USING (event_id) JOIN lc USING (event_id))
    SELECT LL.*, R.event_id r_event_id, R.pub_date r_date, R.title r_title, R.sim_title r_sim, R.url r_url,
           R.nuts_codes r_nuts, R.cpv8 r_cpv, R.value r_value, R.country r_country,
           datediff('day', LL.signal_date, R.pub_date) lead_days
    FROM LL JOIN R ON R.buyer_key = LL.buyer_key
      AND R.pub_date BETWEEN LL.signal_date + INTERVAL {min_gap} DAY AND LL.signal_date + INTERVAL {max_gap} DAY
      AND R.event_id <> LL.event_id
      AND ({'TRUE' if same_tender_ok else 'NOT list_has_any(R.tender_ids, LL.l_tids)'})
      AND list_has_any(list_transform(R.cpv8, lambda x: left(x,2)), list_transform(LL.l_cpv, lambda x: left(x,2)))
    """).df()
    if df.empty:
        return df
    out = []
    for r in df.itertuples(index=False):
        lvl = cpv_level(r.l_cpv, r.r_cpv)
        ts = title_sim(r.l_sim, r.r_sim)
        nu = nuts_overlap(r.l_nuts, r.r_nuts)
        ok, s, reasons = points(True, lvl, ts, nu)
        tier = ("strong" if ts >= STRONG_TITLE else "weak") if ok else None
        out.append((ok, s, lvl, ts, nu, "; ".join(reasons), tier))
    df[["match", "score", "cpv_level", "title_sim", "nuts", "reasons", "tier"]] = pd.DataFrame(out, index=df.index)
    return df if keep_below else df[df.match].reset_index(drop=True)
