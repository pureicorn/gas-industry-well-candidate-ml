"""Offline audit and cost model. This module never calls an inference endpoint."""

import json
import math
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from gtm_context.collector import collect, demo_db
from gtm_context.evaluate import read_cases
from .run import LOCAL, RATES as OVH, cost, totals, validate
from .loopback import RATES

PRICES = OVH | RATES

BASE = Path(__file__).parent
INPUT = BASE / "data"
PILOT = 600 // 12
OPEN = "ministral-3:3b"
NAMES = {
    OPEN: "Ministral 3B",
    "ministral-3:8b": "Ministral 8B",
    "gpt-oss-20b": "GPT-OSS 20B",
    "gpt-oss-120b": "GPT-OSS 120B",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 3.2",
}
API_FIXED = 0.0  # No minimum or subscription in the selected PAYG scenario.


def quantile(values, p):
    values = sorted(x for x in values if x is not None)
    if not values:
        return None
    h = (len(values) - 1) * p
    a, b = math.floor(h), math.ceil(h)
    return values[a] + (values[b] - values[a]) * (h - a)


def distribution(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return len(values), *(quantile(values, p) for p in (0.50, 0.90, 0.95))


def load_logs(directory=INPUT, *, preliminary=False):
    """Require complete main data. Only the interrupted OVH pilot can be a prefix."""
    cases = {case["id"]: case for case in read_cases()}
    data = {}
    with closing(demo_db()) as db:
        for model in (OVH if preliminary else RATES):
            filename = directory / (model.replace(":", "-") + ".jsonl")
            rows = [json.loads(line) for line in filename.read_text("utf-8").splitlines()]
            expected = list(cases)[:len(rows)] if preliminary else list(cases)
            if not rows or [r["case"] for r in rows] != expected:
                raise ValueError(f"{model}: missing, reordered or duplicate cases")
            previous = None
            for r in rows:
                when = datetime.fromisoformat(r["utc"])
                if when.utcoffset() is None or (previous and previous > when):
                    raise ValueError(f"Bad chronology: {model} {r['case']}")
                previous = when
                case = cases[r["case"]]
                context = collect(db, case["well_id"], case["as_of"], case["interval"])
                calls = r["calls"]
                if len(calls) > 2 or any(
                    c["wait_before_s"] != (62 if i else 0) or c["seconds"] < 0
                    or (i and calls[i-1]["http"] not in {429, 502, 503, 504})
                    for i, c in enumerate(calls)
                ):
                    raise ValueError(f"Bad retry trace: {model} {r['case']}")
                duration = sum(c["seconds"] + c["wait_before_s"] for c in calls)
                if (r["model"] != model or r["route"] != context["status"]
                        or r["lookup_s"] < 0 or bool(calls) != (r["route"] not in LOCAL)
                        or r["seconds"] + 0.00001 < duration + r["lookup_s"]):
                    raise ValueError(f"Trace mismatch: {model} {r['case']}")
                finish = calls[-1]["finish"] if calls else "local"
                status = (calls and calls[-1]["error"]) or validate(
                    context, case["status"], r["answer"], finish)
                derived = {**totals(r, PRICES), "result": status}
                if any(r[k] != v for k, v in derived.items()):
                    raise ValueError(f"Declared totals or result mismatch: {model} {r['case']}")
            data[model] = rows
    return data


def cache_blocks(model, call):
    """What-if only. Mistral reuses prefixes by 64-token blocks, OVH has no discount."""
    if model not in RATES or call["cached"] is None:
        return 0
    return call["cached"] // 64 * 64


def estimate(model, call):
    """USD using the scenario cache hits. Preserve the raw full-price list_usd."""
    gross = cost(model, call["input"], call["output"], call["cached"] or 0, PRICES)
    if gross is None:
        return None
    discount = cache_blocks(model, call) * Decimal(PRICES[model][0]) * Decimal("0.90")
    return gross - discount / 1_000_000


def projected(row):
    amounts = [estimate(row["model"], c) for c in row["calls"]]
    return None if None in amounts else format(sum(amounts, Decimal(0)), "f")


def summarize(rows):
    by_api = [r for r in rows if r["calls"]]
    attempts = [c for r in rows for c in r["calls"]]
    solved = sum(r["result"] == "ok" for r in rows)
    # Sum known attempts, even if another attempt in that run lacks telemetry.
    model = rows[0]["model"]
    charges = [estimate(model, c) for c in attempts]
    gross = [cost(model, c["input"], c["output"], c["cached"] or 0, PRICES) for c in attempts]
    known = sum((x for x in charges if x is not None), Decimal(0))
    unit = float(known / solved) if solved else None
    return {
        "runs": len(rows), "solved": solved, "model_runs": len(by_api),
        "model_ok": sum(r["result"] == "ok" for r in by_api),
        "calls": len(attempts), "retries": len(attempts) - len(by_api),
        "errors": Counter(r["result"] for r in rows if r["result"] != "ok"),
        "unknown": charges.count(None),
        "missing_cache": sum(c["cached"] is None for c in attempts),
        "cache": sum(c["cached"] or 0 for c in attempts),
        "scenario_cache": sum(cache_blocks(model, c) for c in attempts),
        "gross": sum((x for x in gross if x is not None), Decimal(0)),
        "inputs": sum(c["input"] or 0 for c in attempts),
        "outputs": sum(c["output"] or 0 for c in attempts),
        "actual": sum(Decimal(r["charged_usd"]) for r in rows),
        "spend": known, "unit": unit,
        "monthly": None if unit is None else API_FIXED + PILOT * unit,
        "full_unit": None if unit is None else API_FIXED / PILOT + unit,
    }


@dataclass(frozen=True)
class Hardware:
    price: float = 815.0
    months: int = 36
    placement: float = 5.0
    maintenance: float = 15.0
    kwh: float = 0.1341
    idle_kw: float = 0.007
    busy_kw: float = 0.085
    cooling: float = 1.15
    days: int = 22
    shift: float = 8.0
    availability: float = 0.85
    peak: float = 2.0
    speed_factor: float = 0.80
    external_per_solution: float = 0.0


def server(rows, hw=Hardware()):
    """Single worker, serial inference. Convert ALL work to seconds per solved task."""
    solved = sum(r["result"] == "ok" for r in rows)
    calls = [c for r in rows for c in r["calls"]]
    if not solved or not any(c["output"] for c in calls):
        raise ValueError("No empirical output lengths or no solved requests for local model")
    max_in = max(c["input"] or 0 for c in calls)
    max_out = max(c["output"] or 0 for c in calls)
    measured_s = sum(r["seconds"] for r in rows)
    # Timed on a CPU-only HTTP API. This includes all calls, failures and local paths.
    batch_s = measured_s / hw.speed_factor
    hours = hw.days * hw.shift
    base_electricity = hours * hw.idle_kw * hw.cooling * hw.kwh
    fixed = hw.price / hw.months + hw.placement + hw.maintenance + base_electricity
    seconds = batch_s / solved
    usable = hours * 3600 * hw.availability / hw.peak
    capacity = math.floor(usable / seconds)
    slope = (hw.external_per_solution
             + (hw.busy_kw - hw.idle_kw) * hw.cooling * hw.kwh * seconds / 3600)
    return {
        "seconds": seconds, "batch_s": batch_s, "capacity": capacity,
        "usable": usable, "hours": hours, "fixed": fixed, "slope": slope,
        "idle_usd": base_electricity, "measured_s": measured_s,
        "peak_input": max_in, "peak_output": max_out,
        "peak_total": max((c["input"] or 0) + (c["output"] or 0) for c in calls),
    }


def crossover(unit, local):
    """Equality in the unconstrained model and the first strictly cheaper integer."""
    if unit is None or unit <= local["slope"]:
        return None, None
    x = (local["fixed"] - API_FIXED) / (unit - local["slope"])
    first = math.floor(x) + 1
    return x, first if first <= local["capacity"] else None


def local_bill(n, local):
    if not 0 <= n <= local["capacity"]:
        raise ValueError("Beyond the capacity of one workstation")
    return local["fixed"] + local["slope"] * n
