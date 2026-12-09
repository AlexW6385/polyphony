"""What the two-tier listen gate and prompt caching save, measured on real models.

Runs the eval scenarios (polyphony/evals/scenarios) under three configurations
and reads every model call from the `llm_calls` table:

- design:        cheap listen model + prompt caching          (how Polyphony runs)
- no-cache:      cheap listen model, caching off              (what caching saves)
- strong-listen: the speak model also does every listen       (what the cheap gate saves)

Reported per configuration: model calls, how many listens escalated to a full
reply, input tokens, the share of input tokens read from cache, listen latency
p50/p95, and cost if prices are given (benchmarks/prices.yaml, $ per million
tokens; left empty the cost column is skipped).

Needs real API keys (from .env or the settings page). Spends real money: each
configuration runs every scenario `--repeat` times.

    python scripts/bench.py cost --repeat 3
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from .. import llm
from ..config import get_settings
from ..db import LLMCall
from ..evals.runner import load_scenarios
from ..harness import isolated, open_run, play

PRICES = Path(__file__).resolve().parent / "prices.yaml"
RESULTS = Path.cwd() / "benchmarks" / "results"
CONFIGS = ["design", "no-cache", "strong-listen"]


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def _cost(rows: list[LLMCall], prices: dict[str, dict[str, float]]) -> float | None:
    total = 0.0
    for r in rows:
        p = prices.get(r.model)
        if not p or p.get("input") is None:
            return None
        cached = r.cached_input_tokens or 0
        fresh = (r.input_tokens or 0) - cached
        total += (fresh * p["input"] + cached * p.get("cached_input", p["input"])
                  + (r.output_tokens or 0) * p["output"]) / 1e6
    return total


async def run_config(name: str, scenarios: dict[str, Any], repeat: int) -> list[LLMCall]:
    base = get_settings()
    overrides: dict[str, Any] = {}
    if name == "strong-listen":
        overrides = {"listen_provider": base.speak_provider, "listen_model": base.speak_model,
                     "listen_base_url": base.speak_base_url, "listen_api_key": base.speak_api_key}
    llm.set_prompt_cache(name != "no-cache")
    rows: list[LLMCall] = []
    try:
        for sc_name, sc in scenarios.items():
            for i in range(repeat):
                settings = isolated(base, f"cost_{name.replace('-', '_')}", **overrides)
                run = await open_run(settings)
                try:
                    budget = sc.get("budget") or {}
                    await play(run, sc["seed"], idle=budget.get("idle_s", 30),
                               timeout=budget.get("timeout_s", 600),
                               max_thoughts=budget.get("max_thoughts"), gap=sc.get("gap_s", 0))
                    async with run.stream.sessions() as s:
                        rows += list((await s.scalars(select(LLMCall))).all())
                finally:
                    await run.close()
    finally:
        llm.set_prompt_cache(True)
    return rows


def summarize(name: str, rows: list[LLMCall], prices: dict) -> dict[str, Any]:
    listens = [r for r in rows if r.purpose == "listen"]
    speaks = [r for r in rows if r.purpose == "speak"]
    inp = sum(r.input_tokens or 0 for r in rows)
    cached = sum(r.cached_input_tokens or 0 for r in rows)
    lat = [r.latency_ms for r in listens if r.ok]
    return {
        "config": name, "calls": len(rows), "listens": len(listens), "speaks": len(speaks),
        "escalation_rate": round(len(speaks) / len(listens), 3) if listens else None,
        "input_tokens": inp, "cached_input_tokens": cached,
        "cache_share": round(cached / inp, 3) if inp else None,
        "output_tokens": sum(r.output_tokens or 0 for r in rows),
        "listen_p50_ms": _pct(lat, 0.5), "listen_p95_ms": _pct(lat, 0.95),
        "cost_usd": _cost(rows, prices),
    }


async def run(repeat: int = 1, only: list[str] | None = None,
              configs: list[str] | None = None) -> list[dict[str, Any]]:
    prices = (yaml.safe_load(PRICES.read_text()) or {}) if PRICES.exists() else {}
    scenarios = load_scenarios(only)
    out = []
    for name in configs or CONFIGS:
        t0 = time.monotonic()
        rows = await run_config(name, scenarios, repeat)
        s = summarize(name, rows, prices)
        s["seconds"] = round(time.monotonic() - t0, 1)
        out.append(s)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"cost-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"created_at": datetime.now().astimezone().isoformat(),
                                "repeat": repeat, "scenarios": list(scenarios),
                                "results": out}, indent=2))
    return out


def table(results: list[dict[str, Any]]) -> str:
    cols = ["config", "calls", "listens", "speaks", "escalation_rate", "input_tokens",
            "cache_share", "listen_p50_ms", "listen_p95_ms", "cost_usd"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(f"{v:.4f}" if isinstance(v, float) and c == "cost_usd" else
                         ("—" if v is None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    if len(results) > 1:
        base = results[0]
        for r in results[1:]:
            if base.get("cost_usd") and r.get("cost_usd"):
                lines.append(f"\n{r['config']} costs {r['cost_usd'] / base['cost_usd']:.2f}x "
                             f"the design configuration")
    return "\n".join(lines)
