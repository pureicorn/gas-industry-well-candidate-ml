"""Separately audit all complete rows from the interrupted OVHcloud test."""
import argparse
from .economics import BASE, NAMES, OVH, distribution, load_logs, summarize
from .report import number, summary_csv, calls_csv

ROOT = BASE / "ovh"


def build():
    data = load_logs(ROOT, preliminary=True)
    stats = {m: summarize(rows) for m, rows in data.items()}
    lines = [
        "# Дополнительный опыт с облачным API OVHcloud", "",
        "[Основное сравнение](../README.md) · [Прямой запуск на GitHub](https://github.com/pureicorn/gas-industry-well-candidate-ml/actions/runs/52156473723) · [Запуски](runs.csv) · [Попытки](calls.csv)", "",
        "На 27.12.2026 каждому из трёх исполнителей передали одинаковые [34 запроса](../../gtm_context/data/cases.csv). "
        "Первые вызовы T01 получили HTTP 200. Все последующие зафиксированные сетевые попытки получили HTTP 429. "
        "На 30-й минуте GitHub Actions прервал задания по тайм-ауту. В файлах JSONL остались только полностью записанные строки, включая ошибки. "
        "Запросы без завершённой строки считаем пропусками. Причина срабатывания лимита на стороне сервиса не установлена.", "",
        "Запросы к `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions` были анонимными, без ключей. "
        "Для [лимита 2 запроса в минуту на IP и модель](https://docs.ovhcloud.com/en/guides/public-cloud/ai-machine-learning/ai-endpoints-getting-started) "
        "после сетевого запроса выдерживали 32 с до следующего клиента. Один повтор через 62 с входил во время пользователя. "
        "Сетевой тайм-аут равен 60 с. Запрос содержал общую инструкцию, JSON контекста и параметры "
        "`temperature=0`, `max_tokens=1024`, `stream=false`. [Протокол до прогона](../protocol.md) · [Код на момент замера](https://github.com/pureicorn/gas-industry-well-candidate-ml/blob/31eb6a9a2d929ae63c272678717647df8566a599/gtm_costs/run.py).", "",
        "## Полнота данных", "",
        "| Модель | Строк из 34 | Нет строки | Последний ID | Решено всего | Решено с LLM / запусков с LLM | Вызовы | Повторы | 429 без usage |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, rows in data.items():
        s = stats[m]
        lines.append(f"| {NAMES[m]} | {len(rows)} | {34-len(rows)} | {rows[-1]['case']} | "
                     f"{s['solved']} | {s['model_ok']} / {s['model_runs']} | {s['calls']} | "
                     f"{s['retries']} | {s['unknown']} |")
    lines += [
        "", "Все модели имеют общий префикс T01–B06 из 26 запросов. Из них 7 обслужены локально. "
        "У двух моделей дополнительно записан B07 с ошибкой. У GPT-OSS 20B ответ T01 достиг ограничения в 1024 токена "
        "без готового текста, поэтому этот запрос не решён. У остальных двух моделей T01 прошёл проверку. "
        "Измеренных облачных ответов недостаточно для выбора провайдера.", "",
        "## Токены и расходы", "",
        "Фактические списания за эксперимент составили 0 USD. По [ценам OVHcloud Worldwide](https://www.ovhcloud.com/en/public-cloud/prices/) "
        "от 27.12.2026 считаем известную часть в USD без НДС. Ставки даны за миллион токенов. "
        "Для T01 на 20B из 610 входных токенов 64 были кэшированы. Отдельная скидка не опубликована. "
        "Расчёт для этого неудачного ответа даёт ((610 − 64) × 0,05 + 64 × 0,05 + 1024 × 0,18) / 1 000 000 = 0,00021482 USD. "
        "Для остальных двух T01 отдельного счётчика кэша нет.", "",
        "| Точный ID | Вход / выход, ставка | Известный вход / выход, токены | По прайсу, USD ≥ | На решение, USD ≥ | 50 решений, USD ≥ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, s in stats.items():
        pin, pout = OVH[m]
        lines.append(f"| `{m}` | {pin} / {pout} | {s['inputs']} / {s['outputs']} | "
                     f"{number(s['spend'], 8)} | {number(s['unit'], 8)} | {number(s['monthly'], 8)} |")
    lines += [
        "", "Эти величины — нижние оценки только для записанных запусков при нулевой фиксированной плате. "
        "Для HTTP 429 токены неизвестны. Пропущенные после отмены запуски не входят в знаменатель. "
        "Цена на одно решение здесь определяется в основном локальными подсказками. "
        "Переносить эту структуру отказов на обычный платный доступ нельзя. Поэтому в график и итоговый выбор включены только два полных прогона.", "",
        "## Квантили по всем записанным запускам", "",
        "Метод линейный, индекс (n − 1) × p. Длительность охватывает все попытки. Вход и выход сначала суммируются "
        "по вызовам запуска. При отсутствии счётчика результат для этой метрики исключён, у локальных подсказок расход равен нулю. "
        "Для токенов известны всего восемь значений на модель, из них семь нулей. p95 в таком наборе нестабилен. "
        "Для времени он главным образом отражает 62-секундную паузу до повтора.", "",
        "| Модель | Метрика | n | p50 | p90 | p95 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for m, rows in data.items():
        for field, label in [("seconds", "Время, с"), ("input", "Вход"), ("output", "Выход"), ("total", "Всего")]:
            n, *q = distribution(rows, field)
            values = " | ".join(number(x, 4 if field == "seconds" else 2) for x in q)
            lines.append(f"| {NAMES[m]} | {label} | {n} | {values} |")
    lines += [
        "", "Модели доступны по лицензии [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). "
        "Веса [GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b), "
        "[GPT-OSS 120B](https://huggingface.co/openai/gpt-oss-120b) и "
        "[Mistral Small 3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506).", "",
        "Для проверки всех сохранённых измерений выполните `python -m gtm_costs.preflight --check` из корня проекта. "
        "Без флага программа пересобирает этот отчёт и две таблицы CSV. Обращений к сети нет.", "",
    ]
    return {"README.md": "\n".join(lines), "runs.csv": summary_csv(data), "calls.csv": calls_csv(data)}


def main():
    parser = argparse.ArgumentParser(description="Review the interrupted OVHcloud runs offline")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, body in build().items():
        if args.check:
            if (ROOT / name).read_text("utf-8") != body:
                raise SystemExit(f"Out of date: {name}")
        else:
            (ROOT / name).write_text(body, encoding="utf-8", newline="\n")
    print("OVHcloud tables OK")


if __name__ == "__main__":
    main()
