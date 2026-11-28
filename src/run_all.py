"""Regenerate everything in outputs/ from the raw parquet files.  python -m src.run_all"""
import sys

import duckdb

from . import load, events, checkpoint1, validate_matcher


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = load.build()
    print(events.build(con))
    con.close()
    checkpoint1.main()
    validate_matcher.report()


if __name__ == "__main__":
    main()
