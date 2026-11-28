"""Tender Radar agent for Maritime (custom container contract: GET /health, POST /chat, GET /schedules on $PORT).

State lives on the persistent disk:
  /data/repo      a clone of this GitHub repo; the ledger is committed + pushed from here every night
Env (set with `maritime env set`): GITHUB_TOKEN, GITHUB_REPO (owner/name), TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (optional)

Messages:
  "nightly" (cron)      fetch yesterday's TED notices, update ledger, push, send digest
  "status"              ledger counts
  "what's coming for CPV 39 in FI"   open predictions filtered by CPV division / country
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import traceback

import httpx
from fastapi import FastAPI, Request

DATA = os.environ.get("RADAR_DATA", "/data")
REPO_DIR = os.path.join(DATA, "repo")
LOG = os.path.join(DATA, "agent.log")
app = FastAPI()
_lock = threading.Lock()
_last = {"status": "idle"}


def log(msg):
    line = f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    os.makedirs(DATA, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def git(*args, cwd=REPO_DIR):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])}: {r.stderr[-400:]}")
    return r.stdout


def ensure_repo():
    tok, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPO")
    if not (tok and repo):
        raise RuntimeError("GITHUB_TOKEN / GITHUB_REPO not set")
    url = f"https://x-access-token:{tok}@github.com/{repo}.git"
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        subprocess.run(["git", "clone", "--depth", "50", url, REPO_DIR], check=True, capture_output=True, timeout=600)
    git("remote", "set-url", "origin", url)
    git("config", "user.name", "tender-radar-agent")
    git("config", "user.email", "tender-radar-agent@users.noreply.github.com")
    git("pull", "--rebase", "origin", "main")
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)


def telegram(text):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return False
    r = httpx.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                   json={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True}, timeout=30)
    return r.status_code == 200


def run_nightly(day=None):
    if not _lock.acquire(blocking=False):
        return
    try:
        _last.update(status="running", started=dt.datetime.now(dt.timezone.utc).isoformat())
        ensure_repo()
        from src import live  # imported from the repo clone so the ledger path is /data/repo/ledger
        s, p, h = live.nightly(day)
        text = live.digest(s, p, h)
        git("add", "ledger/predictions.jsonl")
        if git("status", "--porcelain").strip():
            git("commit", "-m", f"ledger: {s['day']} +{s['new_predictions']} predictions, +{s['new_hits']} hits")
            git("push", "origin", "HEAD:main")
            s["commit"] = git("rev-parse", "HEAD").strip()
        s["telegram"] = telegram(text)
        _last.update(status="done", summary=s, digest=text)
        log(f"nightly done {json.dumps(s)}")
    except Exception as e:
        _last.update(status="error", error=str(e))
        log("nightly error " + traceback.format_exc()[-1500:])
    finally:
        _lock.release()


def answer_query(msg):
    ensure_repo()
    from src import ledger
    preds = [r["body"] for r in ledger.open_predictions()]
    m = re.search(r"cpv\s*(\d{2})", msg, re.I)
    c = re.search(r"\b(in|for)\s+([A-Z]{2})\b", msg)
    if m:
        preds = [b for b in preds if any(str(x).startswith(m.group(1)) for x in b.get("cpv8") or [])]
    if c:
        preds = [b for b in preds if b.get("country") == c.group(2)]
    preds.sort(key=lambda b: (b["window_start"], -b.get("contestable_points", 0)))
    if not preds:
        return "No open predictions match."
    lines = [f"{len(preds)} open predictions. First {min(8, len(preds))}:"]
    for b in preds[:8]:
        lines.append(f"- {b['buyer_name']}: {b['title'][:70]} | window {b['window_start']}..{b['window_end']} | "
                     f"{b['rule']} | contestable {b.get('contestable_points', '?')} | {b['signal_url']}")
    return "\n".join(lines)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/schedules")
def schedules():
    # scheduling is done by the Maritime cron trigger (maritime triggers create ... --prompt "nightly")
    return []


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    msg = (body.get("message") or "").strip()
    low = msg.lower()
    if low.startswith("nightly"):
        day = None
        m = re.search(r"(\d{4}-\d{2}-\d{2})", msg)
        if m:
            day = dt.date.fromisoformat(m.group(1))
        threading.Thread(target=run_nightly, args=(day,), daemon=True).start()
        return {"response": "Nightly run started (TED fetch -> rules -> ledger -> git push -> digest)."}
    if low.startswith("status"):
        return {"response": json.dumps(_last, default=str)[:3500]}
    try:
        return {"response": answer_query(msg)}
    except Exception as e:
        return {"response": f"error: {e}"}
