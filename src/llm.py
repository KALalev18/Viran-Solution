"""Small LLM wrapper: PROVIDER=openrouter|anthropic, disk cache, retries, JSON-schema output, cost counter, budget guard.

The LLM is only ever used to *classify* text that a regex already flagged; it never decides anything on its own.
Cost: OpenRouter's returned usage.cost when present, else tokens x price from GET /api/v1/models.
Running total in outputs/llm_cost.json. A batch whose estimate exceeds the remaining budget (LLM_BUDGET_USD) refuses.
"""
import hashlib
import json
import os
import threading
import time

import httpx

from .load import ROOT

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

CACHE = os.path.join(ROOT, "data", "llm_cache")
COST_FILE = os.path.join(ROOT, "outputs", "llm_cost.json")
MODELS_FILE = os.path.join(ROOT, "data", "openrouter_models.json")
BULK_MODEL = os.environ.get("LLM_BULK_MODEL", "anthropic/claude-haiku-5.5")
STRONG_MODEL = os.environ.get("LLM_STRONG_MODEL", "anthropic/claude-sonnet-5.5")


_LOCK = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _cost_state():
    if os.path.exists(COST_FILE):
        return json.load(open(COST_FILE, encoding="utf-8"))
    return {"total_usd": 0.0, "calls": 0, "cached_calls": 0, "by_model": {}}


def _save_cost(st):
    os.makedirs(os.path.dirname(COST_FILE), exist_ok=True)
    json.dump(st, open(COST_FILE, "w", encoding="utf-8"), indent=2)


def budget_remaining():
    return float(os.environ.get("LLM_BUDGET_USD", "0") or 0) - _cost_state()["total_usd"]


def _prices(model):
    if not os.path.exists(MODELS_FILE):
        d = httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]
        json.dump(d, open(MODELS_FILE, "w"))
    for m in json.load(open(MODELS_FILE)):
        if m["id"] == model:
            p = m["pricing"]
            return float(p["prompt"]), float(p["completion"])
    raise KeyError(f"model {model} not in OpenRouter /models list")


def estimate(n_calls, in_tokens, out_tokens, model=BULK_MODEL):
    pi, po = _prices(model)
    return n_calls * (in_tokens * pi + out_tokens * po)


def guard(n_calls, in_tokens, out_tokens, model=BULK_MODEL):
    est = estimate(n_calls, in_tokens, out_tokens, model)
    rem = budget_remaining()
    if est > rem:
        raise BudgetExceeded(f"batch estimate ${est:.2f} > remaining budget ${rem:.2f}")
    return est


def chat_json(messages, schema: dict, model=BULK_MODEL, seed=0, max_tokens=400, temperature=0):
    """Return parsed JSON that follows `schema` (JSON Schema). Cached by (model, messages, schema, seed)."""
    key = hashlib.sha256(json.dumps([model, messages, schema, seed], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        with _LOCK:
            st = _cost_state()
            st["cached_calls"] += 1
            _save_cost(st)
        return json.load(open(path, encoding="utf-8"))["parsed"]
    provider = os.environ.get("PROVIDER", "openrouter")
    for attempt in range(5):
        try:
            if provider == "openrouter":
                r = httpx.post("https://openrouter.ai/api/v1/chat/completions", timeout=120, headers={
                    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, json={
                    "model": model, "messages": messages, "temperature": temperature, "seed": seed,
                    "max_tokens": max_tokens, "usage": {"include": True},
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "out", "strict": True, "schema": schema}}})
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt * 2)
                    continue
                r.raise_for_status()
                d = r.json()
                text = d["choices"][0]["message"]["content"]
                usage = d.get("usage") or {}
                cost = usage.get("cost")
                if cost is None:
                    pi, po = _prices(model)
                    cost = usage.get("prompt_tokens", 0) * pi + usage.get("completion_tokens", 0) * po
            else:  # anthropic
                r = httpx.post("https://api.anthropic.com/v1/messages", timeout=120, headers={
                    "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}, json={
                    "model": model.split("/")[-1], "max_tokens": max_tokens, "temperature": temperature,
                    "system": "Reply with JSON only, matching this schema: " + json.dumps(schema),
                    "messages": [m for m in messages if m["role"] != "system"]})
                r.raise_for_status()
                d = r.json()
                text = d["content"][0]["text"]
                usage = d.get("usage", {})
                cost = 0.0
            text = text.strip().removeprefix("```json").removesuffix("```").strip()
            parsed = json.loads(text)
            break
        except (httpx.HTTPError, json.JSONDecodeError, KeyError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt * 2)
    json.dump({"parsed": parsed, "usage": usage, "cost": cost, "model": model}, open(path, "w", encoding="utf-8"),
              ensure_ascii=False)
    with _LOCK:
        st = _cost_state()
        st["total_usd"] = round(st["total_usd"] + float(cost or 0), 6)
        st["calls"] += 1
        bm = st["by_model"].setdefault(model, {"calls": 0, "usd": 0.0})
        bm["calls"] += 1
        bm["usd"] = round(bm["usd"] + float(cost or 0), 6)
        _save_cost(st)
    return parsed
