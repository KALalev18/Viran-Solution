"""Regenerate everything in outputs/ from the raw data.  python -m src.run_all

Network steps (cached on disk, skipped if their outputs exist): TED history pull, R4 LLM classification.
"""
import os
import sys

import duckdb

from . import load, events, checkpoint1, validate_matcher, run_rules, miner, cases, radar, check_links, analysis_r1_timing
from .ted_client import OUT as TED_HIST, pull as ted_pull
from .rules import r4_doc_foreshadow, r4_classify


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.path.exists(TED_HIST):
        con = load.build(); events.build(con); con.close()   # buyer list for the TED pull
        ted_pull()
    con = load.build()
    print(events.build(con))
    con.close()
    checkpoint1.main()
    validate_matcher.report()
    if not os.path.exists(r4_doc_foreshadow.HITS):
        r4_doc_foreshadow.scan()
    if not os.path.exists(r4_classify.OUT) and os.environ.get("OPENROUTER_API_KEY"):
        r4_classify.main()
    con = duckdb.connect(load.DB)
    run_rules.run(con)
    con.close()
    analysis_r1_timing.main()
    miner.main()
    cases.main()
    radar.main()
    check_links.main()


if __name__ == "__main__":
    main()
