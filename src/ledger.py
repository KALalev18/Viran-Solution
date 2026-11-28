"""Append-only, hash-chained prediction ledger: ledger/predictions.jsonl

Each line is one JSON record: {"seq", "kind": "prediction"|"hit", "created_at", "body", "prev_hash", "hash"}.
hash = sha256(prev_hash + canonical JSON of {seq, kind, created_at, body}). Changing or deleting any earlier line
breaks every later hash, and the file is committed to a public git repo nightly, so a prediction provably existed
before the tender it predicts.

  python -m src.ledger verify
"""
import datetime as dt
import hashlib
import json
import os
import sys

from .load import ROOT

LEDGER = os.path.join(ROOT, "ledger", "predictions.jsonl")
GENESIS = "0" * 64


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def read(path=LEDGER):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def verify(path=LEDGER):
    prev = GENESIS
    recs = read(path)
    for i, r in enumerate(recs):
        core = {k: r[k] for k in ("seq", "kind", "created_at", "body")}
        h = hashlib.sha256((prev + _canon(core)).encode()).hexdigest()
        if r["prev_hash"] != prev or r["hash"] != h or r["seq"] != i:
            return False, i
        prev = h
    return True, len(recs)


def append(kind: str, bodies: list, path=LEDGER, now=None):
    """Append records; predictions already in the ledger (same signal_id) are skipped. Returns appended records."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = read(path)
    ok, _ = verify(path)
    if not ok:
        raise RuntimeError("ledger hash chain broken; refusing to append")
    seen = {(r["kind"], r["body"].get("signal_id")) for r in recs}
    prev = recs[-1]["hash"] if recs else GENESIS
    seq = len(recs)
    ts = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")
    new = []
    with open(path, "a", encoding="utf-8") as f:
        for b in bodies:
            if (kind, b.get("signal_id")) in seen:
                continue
            core = {"seq": seq, "kind": kind, "created_at": ts, "body": b}
            h = hashlib.sha256((prev + _canon(core)).encode()).hexdigest()
            rec = {**core, "prev_hash": prev, "hash": h}
            f.write(_canon(rec) + "\n")
            new.append(rec)
            seen.add((kind, b.get("signal_id")))
            prev, seq = h, seq + 1
    return new


def open_predictions(path=LEDGER):
    """Predictions not yet matched by a hit record."""
    recs = read(path)
    hit_ids = {r["body"]["signal_id"] for r in recs if r["kind"] == "hit"}
    return [r for r in recs if r["kind"] == "prediction" and r["body"]["signal_id"] not in hit_ids]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "verify":
        ok, n = verify()
        recs = read()
        hits = [r["body"] for r in recs if r["kind"] == "hit"]
        live = [h for h in hits if h.get("live", h.get("lead_days_from_prediction", 0) > 0)]
        print(f"chain ok={ok} records={n} predictions={sum(r['kind'] == 'prediction' for r in recs)} "
              f"hits={len(hits)} live_hits={len(live)} (tender published after the prediction entered the ledger)")
