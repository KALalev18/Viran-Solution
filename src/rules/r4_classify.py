"""R4 optional step: an LLM classifies regex-caught snippets (never anything the regex didn't catch).

  python -m src.rules.r4_classify      -> data/r4_llm.parquet

For each regex hit the model answers: does this snippet announce a *different, future* purchase by the buyer
(not just a stage of this same contract)? If yes: what, which CPV division, when. It must return an exact quote
from the snippet; if the quote is not a verbatim substring the answer is discarded. The regex hit stays the reason.
"""
import concurrent.futures as cf
import os
import sys

import pandas as pd

from .. import llm
from ..load import ROOT
from .r4_doc_foreshadow import HITS

OUT = os.path.join(ROOT, "data", "r4_llm.parquet")
CPV_DIVISIONS = {
    "03": "agriculture, food raw", "09": "fuel, energy", "15": "food, beverages", "18": "clothing", "22": "printed matter",
    "30": "IT hardware, office machines", "31": "electrical equipment", "32": "AV, telecom, radio equipment",
    "33": "medical equipment, pharma", "34": "vehicles, transport equipment", "35": "security, defence equipment",
    "37": "musical, sport, toys", "38": "lab, measuring, optical equipment", "39": "furniture, furnishings, appliances",
    "42": "industrial machinery", "43": "mining, construction machinery", "44": "construction materials",
    "45": "construction works", "48": "software", "50": "repair and maintenance", "51": "installation services",
    "55": "catering, hotel", "60": "transport services", "63": "logistics, travel", "64": "postal, telecom services",
    "65": "utilities", "66": "financial, insurance", "70": "real estate", "71": "architecture, engineering, design",
    "72": "IT services", "73": "R&D", "75": "administration", "77": "agricultural, forestry, gardening services",
    "79": "business services, consulting, security services", "80": "education, training",
    "85": "health, social services", "90": "cleaning, waste, environmental", "92": "recreation, culture",
    "98": "other community services",
}
CATS = ["SEPARATE_PROCUREMENT", "FUTURE_PHASE", "EXPIRY_MENTION", "EXCLUDED_SCOPE", "PROJECT_PLAN", "NONE"]
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["announces_other_purchase", "category", "what", "cpv_division", "when", "quote"],
    "properties": {
        "announces_other_purchase": {"type": "boolean"},
        "category": {"type": "string", "enum": CATS},
        "what": {"type": "string"},
        "cpv_division": {"type": "string", "enum": sorted(CPV_DIVISIONS) + ["none"]},
        "when": {"type": "string"},
        "quote": {"type": "string"},
    },
}
SYSTEM = (
    "You label short snippets from public tender documents (any EU language). A keyword search already flagged "
    "each snippet. Decide ONLY from the snippet text whether it says that the buyer will buy something ELSE, "
    "in a separate future procurement or a later phase that is NOT part of the contract being tendered here "
    "(e.g. 'furniture will be procured separately', 'phase 2 will be tendered later', 'the current cleaning "
    "contract expires on 31.3.2027', 'AV equipment is not included in this contract'). "
    "Answer false for: stages/steps of THIS procedure (e.g. 'stage 2: tender submission', two-stage procedures), "
    "phases of THIS contract's own work, options inside this contract, legal boilerplate, tables of contents. "
    "what = the item that will be purchased separately, in short English ('' if none). "
    "cpv_division = the 2-digit CPV division of that item, from this list: "
    + "; ".join(f"{k} {v}" for k, v in CPV_DIVISIONS.items())
    + " ('none' if not applicable). when = any date, year or period the snippet gives for it ('' if none). "
    "quote = the shortest EXACT substring of the snippet that supports your answer, copied character for character."
)


def classify_one(snippet: str):
    out = llm.chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": snippet}], SCHEMA)
    out["quote_verified"] = bool(out.get("quote")) and out["quote"] in snippet
    return out


def main(workers=8):
    h = pd.read_parquet(HITS)
    snippets = sorted(set(h.snippet))
    est = llm.guard(len(snippets), in_tokens=900, out_tokens=120)
    print(f"{len(snippets)} unique snippets, estimated ${est:.2f}, budget left ${llm.budget_remaining():.2f}", flush=True)
    res = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(classify_one, s): s for s in snippets}
        for i, f in enumerate(cf.as_completed(futs)):
            try:
                res[futs[f]] = f.result()
            except Exception as e:
                res[futs[f]] = {"error": str(e)}
            if i % 200 == 0:
                print(i, f"spent ${llm._cost_state()['total_usd']:.3f}", flush=True)
    rows = [{"snippet": s, **{f"llm_{k}": v for k, v in r.items()}} for s, r in res.items()]
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    ok = df[df.get("llm_announces_other_purchase", False) == True]
    print("classified", len(df), "| announces other purchase:", len(ok),
          "| quote verified:", int(ok.llm_quote_verified.sum()) if len(ok) else 0)
    print(ok.llm_cpv_division.value_counts().head(15).to_dict() if len(ok) else {})
    print("total spent", llm._cost_state())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
