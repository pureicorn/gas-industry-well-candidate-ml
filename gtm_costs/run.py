"""One user request = context collection, possible API call(s), final validation.

Only the bundled synthetic SQLite DB is supported. No credential is read.
"""
import argparse
import json
import re
import time
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from gtm_context.collector import collect, demo_db
from gtm_context.evaluate import read_cases

URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions"
# OVHcloud Worldwide, USD per million, excluding VAT. No cache discount listed.
RATES = {
    "gpt-oss-20b": ("0.05", "0.18"),
    "gpt-oss-120b": ("0.09", "0.47"),
    "Mistral-Small-3.2-24B-Instruct-2506": ("0.10", "0.31"),
}
SETTINGS = {"temperature": 0, "max_tokens": 1024, "stream": False}
SPACING = 32
TIMEOUT = 60
LOCAL = {
    "not_found": "Нет доступной карточки. Проверьте номер, интервал и дату.",
    "invalid_request": "Укажите один номер скважины, интервал и дату в формате ГГГГ-ММ-ДД.",
    "no_explanation": "Запросите актуальное объяснение модели для этой версии карточки.",
    "ambiguous": "Уточните интервал из списка: ",
}
SYSTEM = """Ты готовишь короткую записку геологу на русском языке по одной карточке ГТМ.
Начни с точного номера скважины well_id и интервала. Напиши только 1–3 предложения.
При ready назови оценку модели и объясни направление влияния двух факторов top_shap.
Цитируй значения из records и укажи их точные id в квадратных скобках, например [03c].
Оценка отражает отбор кандидата, а не успех ремонта. Решение оставь геологу.
При clarify задай вопрос со знаком «?» для уточнения всех issues. Укажи все id
спорных записей в отдельных квадратных скобках. Если поле отсутствует, назови его.
Никогда не выбирай между спорными значениями. Не добавляй сведений вне карточки."""


def cost(model, inputs, outputs, cached=0, rates=RATES):
    """List price in USD. The prompt counter already includes cached tokens."""
    if inputs is None or outputs is None:
        return None
    if not (0 <= cached <= inputs and outputs >= 0):
        raise ValueError("Invalid token counts")
    pin, pout = map(Decimal, rates[model])
    return ((inputs - cached) * pin + cached * pin + outputs * pout) / 1_000_000


def validate(ctx, expected_status, text, finish):
    """Operational criteria specified before inference. No LLM-as-judge."""
    status = ctx["status"]
    if status != expected_status:
        return "wrong_route"
    if status in LOCAL:
        return "ok" if text and text.startswith(LOCAL[status]) else "no_notice"
    if finish != "stop" or len(text.strip()) < 30:
        return "unfinished"
    if ctx["target"]["well_id"] not in text or not re.search("[а-яё]{3}", text.lower()):
        return "missing_well_or_russian"
    cited = set(re.findall(r"\[([0-9]{2}[a-z])\]", text))
    facts = {r["id"]: r["field"] for r in ctx["records"]}
    if not cited <= facts.keys():
        return "unknown_reference"
    if status == "clarify":
        if "?" not in text or cited != facts.keys():
            return "missing_question_or_reference"
    elif status == "ready":
        if not set(ctx["assessment"]["top_shap"]) <= {facts[k] for k in cited}:
            return "missing_factor_reference"
    else:
        return "unknown_status"
    return "ok"


def query(model, ctx):
    payload = {
        "model": model, **SETTINGS,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    request = Request(URL, json.dumps(payload, ensure_ascii=False).encode(),
                      {"Content-Type": "application/json", "User-Agent": "gtm-pilot/1.0"})
    call = {"http": None, "input": None, "output": None, "cached": None,
            "finish": None, "served_model": None, "error": None}
    text = ""
    t0 = time.perf_counter()
    try:
        with urlopen(request, timeout=TIMEOUT) as response:
            call["http"] = response.status
            data = json.load(response)
        call["served_model"] = data.get("model")
        usage = data.get("usage") or {}
        call["input"] = usage.get("prompt_tokens")
        call["output"] = usage.get("completion_tokens")
        call["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        choice = data["choices"][0]
        call["finish"] = choice.get("finish_reason")
        text = (choice["message"].get("content") or "").strip()
    except HTTPError as exc:
        call.update(http=exc.code, error=f"http_{exc.code}")
        exc.close()
    except (TimeoutError, URLError, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        call["error"] = type(exc).__name__
    call["seconds"] = round(time.perf_counter() - t0, 6)
    return call, text


def run_one(db, model, case, *, request=query, sleep=time.sleep):
    t0 = time.perf_counter()
    stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    ctx = collect(db, case["well_id"], case["as_of"], case["interval"])
    lookup = round(time.perf_counter() - t0, 6)
    status, calls = ctx["status"], []
    if status in LOCAL:
        text = LOCAL[status] + ", ".join(ctx.get("options", []))
        finish = "local"
    else:
        for i in range(2):
            delay = 62 if i else 0
            if delay:
                sleep(delay)
            call, text = request(model, ctx)
            call["wait_before_s"] = delay
            calls.append(call)
            if call["http"] not in {429, 502, 503, 504}:
                break
        finish = calls[-1]["finish"]
    reason = (calls and calls[-1]["error"]) or validate(ctx, case["status"], text, finish)
    elapsed = round(time.perf_counter() - t0, 6)
    return {"case": case["id"], "model": model, "utc": stamp, "route": status,
            "seconds": elapsed, "lookup_s": lookup, "calls": calls,
            "result": reason, "answer": text}


def totals(row, rates=RATES):
    """Report unknown usage as null, never silently drop an unmetered attempt."""
    calls = row["calls"]
    def count(name):
        return sum(c[name] for c in calls) if all(c[name] is not None for c in calls) else None
    inputs, outputs = count("input"), count("output")
    total = inputs + outputs if None not in (inputs, outputs) else None
    charge = cost(row["model"], inputs, outputs, sum(c["cached"] or 0 for c in calls), rates)
    return {"n_calls": len(calls), "input": inputs, "output": outputs, "total": total,
            "list_usd": None if charge is None else format(charge, "f"), "charged_usd": "0"}


def main():
    parser = argparse.ArgumentParser(description="One anonymous OVHcloud run per synthetic case")
    parser.add_argument("--model", choices=RATES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    with closing(demo_db()) as db, opts.output.open("x", encoding="utf-8") as file:
        next_start = 0
        for case in read_cases():
            # Space distinct user arrivals. All in-request waiting is timed in run_one.
            time.sleep(max(0, next_start - time.monotonic()))
            row = run_one(db, opts.model, case)
            if row["calls"]:
                next_start = time.monotonic() + SPACING
            row.update(totals(row))
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            file.write(line + "\n")
            file.flush()
            print("GTM_RUN " + line, flush=True)


if __name__ == "__main__":
    main()
