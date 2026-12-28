"""Generate the tables and flat journal from the recorded API responses."""

import argparse
import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path

from .economics import (API_FIXED, BASE, INPUT, NAMES, OPEN, PILOT, PRICES, Hardware,
                        cache_blocks, crossover, distribution, estimate, load_logs,
                        local_bill, projected, server, summarize)
from .run import cost


def number(x, places=2):
    if x is None:
        return "н/д"
    return f"{x:,.{places}f}".replace(",", " ").replace(".", ",")


def integers(x):
    return number(x, 0)


def summary_csv(data):
    stream = StringIO()
    fields = ("model", "case", "utc", "route", "result", "seconds", "lookup_s",
              "n_calls", "input", "output", "total", "list_usd", "charged_usd", "scenario_usd")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for rows in data.values():
        writer.writerows(dict(r, scenario_usd=projected(r)) for r in rows)
    return stream.getvalue()


def calls_csv(data):
    """One line per API attempt, including rejected output and retries."""
    stream = StringIO()
    fields = ("model", "case", "attempt", "http", "served_model", "wait_before_s",
              "seconds", "finish", "error", "input", "cached", "output", "list_usd",
              "scenario_cached", "scenario_usd")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for model, rows in data.items():
        for r in rows:
            for i, c in enumerate(r["calls"], 1):
                amount = cost(model, c["input"], c["output"], c["cached"] or 0, PRICES)
                net = estimate(model, c)
                writer.writerow(dict(c, model=model, case=r["case"], attempt=i,
                                     scenario_cached=cache_blocks(model, c),
                                     scenario_usd=None if net is None else format(net, "f"),
                                     list_usd=None if amount is None else format(amount, "f")))
    return stream.getvalue()


def api_tables(data, stats):
    lines = [
        "# Замер и расчёт затрат",
        "",
        "**Одна задача** — обработать запрос геолога до черновика или корректной "
        "служебной подсказки. В знаменателе только решённые задачи, в числителе также "
        "расходы на неудачи. Расчёт в USD без НДС по опубликованным ставкам Mistral AI. Время и токены получены через локальный HTTP API Ollama.",
        "",
        "[Запуски](runs.csv) · [Попытки](calls.csv) · [Тексты](data/) · "
        "[Критерии успеха](loopback-protocol.md) · [Методика](README.md) · [Опыт с OVHcloud](ovh/README.md)",
        "",
        "## Объём и деньги",
        "",
        "| Модель | Решено / запусков | С моделью, решено / запусков | Вызовы | Повторы | "
        "Вход | Выход | Списано, USD | Прогноз со скидкой, USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, s in stats.items():
        lines.append(
            f"| {NAMES[m]} | {s['solved']} / {s['runs']} | {s['model_ok']} / {s['model_runs']} "
            f"| {s['calls']} | {s['retries']} | {integers(s['inputs'])} | {integers(s['outputs'])} "
            f"| {number(s['actual'])} | {number(s['spend'], 8)} |")
    lines += [
        "",
        f"### Бюджет на {PILOT} решённых задач в месяц",
        "",
        "| Модель | Переменные на решение, USD | Фиксированные за месяц, USD | "
        "Бюджет за месяц, USD | Полные на решение, USD |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, s in stats.items():
        lines.append(f"| {NAMES[m]} | {number(s['unit'], 8)} | {number(API_FIXED)} | "
                     f"{number(s['monthly'], 6)} | {number(s['full_unit'], 8)} |")
    lines += [
        "",
        "В бесплатном эксперименте платёж равен нулю. Прогноз описывает подключение "
        "платного API при неизменном составе запросов. Если нет решений, удельная стоимость "
        "и бюджет на заданное число решений не определены.",
        "",
        "### Чувствительность к кэшу", "",
        "Основной прогноз допускает повторное использование полных блоков по 64 токена "
        "в пределах зафиксированного локального кэша. Внешний провайдер может дать другую "
        "долю попаданий. Рядом приведён бюджет без скидок при тех же длинах.", "",
        "| Модель | Локальный кэш, токены | Блоки для прогноза, токены | Набор без скидки, USD | Месяц без скидки, USD |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, s in stats.items():
        gross_month = API_FIXED + PILOT * float(s["gross"]) / s["solved"] if s["solved"] else None
        lines.append(f"| {NAMES[m]} | {integers(s['cache'])} | {integers(s['scenario_cache'])} | "
                     f"{number(s['gross'],8)} | {number(gross_month,6)} |")
    lines += [
        "", "### Пример из журнала",
        "",
    ]
    for m, rows in data.items():
        eligible = [r for r in rows if r["calls"] and r["list_usd"] is not None]
        example = next((r for r in eligible if any(cache_blocks(m, c) for c in r["calls"])),
                       eligible[0] if eligible else None)
        if not example:
            continue
        pin, pout = PRICES[m]
        cached = sum(cache_blocks(m, c) for c in example["calls"])
        lines.append(f"- **{NAMES[m]}, {example['case']}**. "
                     f"(({example['input']} − {cached}) × {pin} + {cached} × 0.1 × {pin} + "
                     f"{example['output']} × {pout}) / 1 000 000 "
                     f"= {projected(example)} USD. Вызовов — {example['n_calls']}, "
                     f"весь запуск занял {number(example['seconds'], 4)} с.")
    lines += ["", "## Время и токены", "",
              "Линейная интерполяция по позиции (n − 1) × p при нумерации с нуля. "
              "Время включает SQLite, API, ожидание повтора и проверку текста. "
              "В сумму токенов сначала входят все попытки одного запроса. Для квантиля "
              "«всего» складываем вход и выход каждого запуска, затем сортируем суммы. "
              "Для локальных ответов токены равны нулю. Если счётчик отсутствует, "
              "строку пропускаем только для соответствующей метрики.", ""]
    for m, rows in data.items():
        lines += [f"### {NAMES[m]}", "",
                  "| Показатель за запуск | n | p50 | p90 | p95 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in [("seconds", "Время, с"), ("input", "Вход, токены"),
                           ("output", "Выход, токены"), ("total", "Всего, токены"),
                           ("lookup_s", "В том числе сборка контекста, с")]:
            n, *values = distribution(rows, key)
            decimals = {"seconds": 4, "lookup_s": 6}.get(key, 2)
            cells = " | ".join(number(v, decimals) for v in values)
            lines.append(f"| {label} | {n} | {cells} |")
        n, *values = distribution([r for r in rows if r["calls"]], "seconds")
        lines += [f"| Время только запусков с LLM, с | {n} | "
                  + " | ".join(number(v, 4) for v in values) + " |", ""]
    lines += [
        "При n = 34 оценка p95 опирается на 32-е и 33-е значения по возрастанию "
        "(вес 0,65 и 0,35). В хвосте всего один-два запроса. "
        "Для 23 запусков с моделью p95 лежит между 21-м и 22-м значениями. "
        "Единичный сбой или повтор заметно меняет результат. Для SLA нужны повторные "
        "замеры в разное время и при конкурентных запросах.",
        "",
        "## Ошибки и полнота данных", "",
        "| Модель | Не решено | Попытки без входа или выхода | "
        "Попытки без отдельного счётчика кэша | Явно отмечено кэшированных токенов |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, s in stats.items():
        lines.append(f"| {NAMES[m]} | {s['runs'] - s['solved']} | {s['unknown']} | "
                     f"{s['missing_cache']} | {s['cache']} |")
    lines += ["", "Отсутствие детализации кэша не означает нулевой кэш. "
              "При неизвестном кэше используем полную ставку входа.", ""]
    if any(s["unknown"] for s in stats.values()):
        lines += ["**Есть пропуски в usage.** Для этих моделей сумма по тарифу и оценка бюджета "
                  "учитывают только измеренные вызовы. Это нижняя граница. Счётчики успешной "
                  "попытки не теряются, даже если у другой попытки того же запуска нет usage.", ""]
    problems = []
    for m, rows in data.items():
        for r in rows:
            if r["result"] == "ok" and len(r["calls"]) < 2 and r["total"] is not None:
                continue
            codes = " → ".join(str(c["http"] or c["error"]) for c in r["calls"])
            problems.append(f"| {NAMES[m]} | {r['case']} | {codes} | {r['result']} | "
                            f"{projected(r) or 'н/д'} |")
    if problems:
        lines += ["| Модель | ID | Попытки | Исход | Тариф, USD |",
                  "| --- | --- | --- | --- | ---: |", *problems]
    else:
        lines.append("Сбоев, повторов и отклонённых ответов не было.")
    return lines


def server_tables(data, stats, local):
    hw = Hardware()
    s = stats[OPEN]
    cap = local["capacity"]
    lines = [
        "", "## Собственная станция с Ministral 3B", "",
        "![Месячный бюджет по числу решённых задач](budget.svg)", "",
        "Расчёт для одного мини-ПК без дискретной видеокарты. Используем измеренные длительности из журнала Ministral 3B. "
        "Профиль прихода, конфигурация и источники приведены в [описании расчёта](README.md).",
        "",
        "| Статья | Расчёт | Значение |",
        "| --- | --- | ---: |",
        f"| Амортизация | {number(hw.price)} / {hw.months} | {number(hw.price/hw.months)} USD/мес. |",
        f"| Размещение и обслуживание | {hw.placement:g} + {hw.maintenance:g} | "
        f"{number(hw.placement + hw.maintenance)} USD/мес. |",
        f"| Электричество в простое | {hw.idle_kw} × {local['hours']:g} × {hw.cooling} × {hw.kwh} | "
        f"{number(local['idle_usd'])} USD/мес. |",
        f"| Все постоянные затраты F | Сумма трёх строк | {number(local['fixed'], 5)} USD/мес. |",
        f"| Наибольший контекст одного вызова | Максимум входа, выхода и их суммы по отдельности | "
        f"{local['peak_input']} / {local['peak_output']} / {local['peak_total']} токенов |",
        f"| Измерено на наборе | Запусков — {s['runs']}, вызовов — {s['calls']}, "
        f"повторов — {s['retries']} | {number(local['measured_s'], 5)} с |",
        f"| Попытки на решение | Все вызовы / решённые задачи | "
        f"{s['calls']} / {s['solved']} = {number(s['calls']/s['solved'], 4)} |",
        f"| Оценка для мини-ПК | {number(local['measured_s'], 5)} / {number(hw.speed_factor)} "
        f"| {number(local['batch_s'], 5)} с |",
        f"| Работа на решение t | Время на весь набор / {s['solved']} | {number(local['seconds'], 5)} с |",
        f"| Переменные v | ({hw.busy_kw} − {hw.idle_kw}) × {hw.cooling} × {hw.kwh} × t / 3600 | "
        f"{number(local['slope'], 9)} USD/решение |",
        f"| Доступно с резервом | {hw.days} × {hw.shift:g} × 3600 × {hw.availability} / {hw.peak:g} | "
        f"{integers(local['usable'])} с/мес. |",
        f"| Мощность C | Целая часть от доступного времени / t | **{integers(cap)} решений/мес.** |",
        f"| Месяц пилота | F + {PILOT} × v | **{number(local_bill(PILOT, local), 5)} USD** |",
        f"| Одно решение в пилоте | Бюджет / {PILOT} | {number(local_bill(PILOT, local) / PILOT, 6)} USD |",
        "",
        "Время учитывает все обращения, включая неудачи. На своём сервере принимаем "
        "80% измеренной производительности CPU исполнителя GitHub при тех же длинах. "
        "Это допущение для планирования. Сравнение при другой скорости приведено ниже.",
        "",
        "### Границы выгодности", "",
        "Сравниваем F + v × N с ценой API за N решений. При нулевой абонентской плате "
        "равенство достигается в F / (цена API за решение − v), если знаменатель положителен. "
        "Точка за пределом C приведена только как математический ориентир.",
        "",
        "| Сценарий | При N = C, USD/мес. | Равенство, решений/мес. | Станция дешевле при N |",
        "| --- | ---: | ---: | --- |",
        f"| Своя станция | {number(local_bill(cap, local))} | — | — |",
    ]
    for m, s in stats.items():
        x, start = crossover(s["unit"], local)
        bill = None if s["unit"] is None else s["unit"] * cap + API_FIXED
        equals = "н/д" if bill is None else "нет" if x is None else number(x, 1)
        if x and x > cap:
            equals += " (выше C)"
        interval = f"{integers(start)}–{integers(cap)}" if start else "нет в пределах C"
        lines.append(f"| API {NAMES[m]} | {number(bill)} | {equals} | {interval} |")
    alternatives = [
        ("Базовый расчёт", hw),
        ("Покупка на 25% дешевле", replace(hw, price=hw.price * 0.75)),
        ("Вдвое быстрее измеренного", replace(hw, speed_factor=2)),
        ("Оба изменения", replace(hw, price=hw.price * 0.75, speed_factor=2)),
    ]
    best = min((m for m in stats if stats[m]["unit"] is not None),
               key=lambda m: stats[m]["unit"])
    lines += [
        "", "### Чувствительность к цене и скорости", "",
        f"В каждой строке проверяем расходы у нового предела C. Самый дешёвый API по "
        f"наблюдаемой стоимости решения — {NAMES[best]}. Если даже на пределе API "
        "дешевле, то и при меньшей нагрузке станция не окупается.", "",
        "| Сценарий | Мощность, решений/мес. | Станция, USD при C | "
        "3B по API, USD при C | 8B по API, USD при C |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, assumptions in alternatives:
        alt = server(data[OPEN], assumptions)
        n = alt["capacity"]
        lines.append(f"| {label} | {integers(n)} | {number(local_bill(n, alt))} | "
                     f"{number(API_FIXED + stats[OPEN]['unit'] * n)} | "
                     f"{number(API_FIXED + stats['ministral-3:8b']['unit'] * n)} |")
    threshold = local_bill(cap, local) / cap
    lines += ["", f"Чтобы сравняться со станцией на её пределе, полная цена API должна "
              f"достичь {number(threshold, 8)} USD за решение при постоянной части 0 USD. "
              "Допускаем, что при росте потока у провайдера есть подходящая квота. "
              "Лимиты реального договора нужно проверить до масштабирования.", "",
              "Все промежуточные расчёты выполнены до округления. "
              "За пределами C затраты одной станции не экстраполируются.", ""]
    return lines


def build(data):
    stats = {m: summarize(rows) for m, rows in data.items()}
    local = server(data[OPEN])
    lines = api_tables(data, stats) + server_tables(data, stats, local)
    return {"RESULTS.md": "\n".join(lines), "runs.csv": summary_csv(data),
            "calls.csv": calls_csv(data)}, stats, local


def main():
    parser = argparse.ArgumentParser(description="Recompute GTM costs offline")
    parser.add_argument("--logs", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=BASE)
    parser.add_argument("--check", action="store_true", help="Compare Markdown and CSV without writing")
    parser.add_argument("--plot", action="store_true", help="Rebuild budget.svg using Matplotlib")
    args = parser.parse_args()
    outputs, stats, local = build(load_logs(args.logs))
    if not args.check:
        args.out.mkdir(exist_ok=True, parents=True)
    for name, text in outputs.items():
        path = args.out / name
        if args.check:
            if path.read_text("utf-8") != text:
                raise SystemExit(f"Out of date: {path}")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    if args.plot:
        from .plot import draw
        draw(stats, local, args.out / "budget.svg")
    for model, s in stats.items():
        print(model, f"{s['solved']}/{s['runs']}", "USD/month", number(s["monthly"], 6))
    print("Local capacity:", local["capacity"], "USD/month", number(local_bill(PILOT, local), 5))


if __name__ == "__main__":
    main()
