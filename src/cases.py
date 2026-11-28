"""Phase 5: case cards. Cleanest backtest hits per rule (+ honest misses) -> outputs/cases/<rule>/<id>.md

Selection is mechanical: evaluable, strong-tier hit, highest matcher score, then longest lead, at most 2 per country,
one Finnish case first if there is one. Misses: evaluable signals with no tender, most contestable first.
  python -m src.cases
"""
import os
import shutil
import sys

import pandas as pd

from .load import ROOT

BT = os.path.join(ROOT, "outputs", "backtest")
OUT = os.path.join(ROOT, "outputs", "cases")
N_HITS, N_MISSES, PER_COUNTRY = 7, 3, 2

MISS_GUESS = {
    "R1": "Most likely the contract was extended (options or a modification not visible here), or the re-tender was "
          "published only on a national portal outside this sample, or folded into a larger joint procurement.",
    "R2": "The buyer may have dropped or re-scoped the need, bought it via a framework call-off (no public notice), "
          "or relaunched after the 180-day window.",
    "R3": "The extension may have been a bridge to a joint/central purchase, or the re-tender falls after the data end.",
    "R4": "The announced purchase may be below the publication threshold, bought via a framework call-off, or still "
          "to come (documents only exist from June 2026).",
    "R5": "The PIN may have been exploratory (market consultation without a call), or the call came later than 365 days.",
}
RULE_TITLE = {"R1": "Contract expiry -> re-tender", "R2": "Cancellation -> relaunch", "R3": "Extension -> re-tender",
              "R4": "Document announces another purchase", "R5": "PIN -> call (baseline)"}


def _d(x):
    return str(x)[:10] if isinstance(x, str) or pd.notna(x) else "n/a"


def pick(df):
    h = df[(df.evaluable == True) & (df.hit == True)].copy()
    if "match_score" in h:
        h["_s"] = h.match_score.fillna(0)
    else:
        h["_s"] = 0
    h = h.sort_values(["_s", "lead_days"], ascending=[False, False])
    chosen, per = [], {}
    fi = h[h.country == "FI"].head(1)
    for _, r in pd.concat([fi, h]).iterrows():
        if r.signal_id in {c.signal_id for c in chosen}:
            continue
        if per.get(r.country, 0) >= PER_COUNTRY:
            continue
        chosen.append(r)
        per[r.country] = per.get(r.country, 0) + 1
        if len(chosen) >= N_HITS:
            break
    m = df[(df.evaluable == True) & (df.hit == False) & (df.hit_any == False)].copy()
    if "contestable_points" in m:
        m = m.sort_values("contestable_points", ascending=False)
    misses = [r for _, r in m.drop_duplicates("country").head(N_MISSES).iterrows()]
    return chosen, misses


def card(rule, cid, r, miss=False):
    lines = [f"### Case {cid} · {r.buyer_name} ({r.country}) · {'MISS' if miss else RULE_TITLE[rule]}\n",
             "| | Date | Notice | Link |", "|---|---|---|---|",
             f"| Signal public | {_d(r.signal_date)} | {str(r.signal_title)[:110]} | {r.signal_url} |"]
    if not miss:
        lines.append(f"| Tender published | {_d(r.tender_date)} | {str(r.tender_title)[:110]} | {r.tender_url} |")
    lines.append("")
    lines.append(f"**Prediction:** competition for the same need between {_d(r.window_start)} and {_d(r.window_end)} "
                 f"(observable part: {_d(r.obs_start)} to {_d(r.obs_end)}).  ")
    lines.append(f"**Evidence:** {r.evidence}  ")
    if not miss:
        lines.append(f"**Lead time:** {int(r.lead_days)} days between the signal becoming public and the tender.  ")
        if rule.startswith("R1") and pd.notna(r.get("end_date")):
            off = (pd.Timestamp(r.tender_date) - pd.Timestamp(r.end_date)).days
            lines.append(f"**Timing vs contract end ({_d(r.end_date)}):** tender appeared {abs(off)} days "
                         f"{'before' if off < 0 else 'after'} the end date.  ")
        lines.append(f"**Rule fired because:** {r.match_reasons} (matcher tier: {r.match_tier}).  ")
    else:
        lines.append(f"**What happened:** no matching competition was published in the observable window.  ")
        lines.append(f"**Likely reason (hypothesis):** {MISS_GUESS.get(rule[:2], '')}  ")
    if rule.startswith("R1") and "contestable_points" in r:
        lines.append(f"**Contestable points:** {r.contestable_why} -> {int(r.contestable_points)}/6.  ")
    if rule == "R2" and "cancel_reason" in r:
        lines.append(f"**Cancellation reason:** {r.cancel_reason}" + (f" ({r.reason_source})" if isinstance(r.reason_source, str) else "") + "  ")
    if rule == "R4":
        lines.append(f"**Document:** {r.filename}, page {r.page}. LLM label (regex hit is the reason): "
                     f"what = {r.get('what')}, when = {r.get('when') or 'not stated'}, quote = \"{r.get('llm_quote')}\"  ")
    lines.append(f"**What a supplier could have done:** see `outputs/playbook.md`, row {rule[:2]}.\n")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    index = ["# Case cards\n", "Generated by `python -m src.cases` from `outputs/backtest/*.csv`. Hits are the cleanest "
             "strong-tier backtest hits (highest matcher score, max 2 per country); misses are evaluable signals where "
             "no tender came.\n"]
    for rule in ["R1", "R2", "R3", "R4", "R5"]:
        path = os.path.join(BT, f"{rule}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        hits, misses = pick(df)
        os.makedirs(os.path.join(OUT, rule), exist_ok=True)
        index.append(f"\n## {rule} · {RULE_TITLE[rule]}\n")
        for i, r in enumerate(hits, 1):
            cid = f"{rule}-{i:02d}"
            open(os.path.join(OUT, rule, f"{cid}.md"), "w", encoding="utf-8").write(card(rule, cid, r))
            index.append(f"- [{cid}]({rule}/{cid}.md) {r.buyer_name} ({r.country}): signal {_d(r.signal_date)} -> "
                         f"tender {_d(r.tender_date)}, lead {int(r.lead_days)} d")
        for i, r in enumerate(misses, 1):
            cid = f"{rule}-M{i}"
            open(os.path.join(OUT, rule, f"{cid}.md"), "w", encoding="utf-8").write(card(rule, cid, r, miss=True))
            index.append(f"- [{cid}]({rule}/{cid}.md) MISS: {r.buyer_name} ({r.country}), signal {_d(r.signal_date)}")
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(index) + "\n")
    print("\n".join(index))


if __name__ == "__main__":
    main()
