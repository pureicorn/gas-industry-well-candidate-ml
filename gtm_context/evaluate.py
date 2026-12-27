"""Reproduce the exact-match experiment on the bundled reference cases."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .collector import collect, demo_db

ROOT = Path(__file__).parent
REPORT = ROOT / "RESULTS.md"


def read_cases():
    with (ROOT / "data/cases.csv").open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Набор пуст или номера примеров повторяются")
    return cases


def reference(db, case):
    """Expand manually assigned primary keys. Do not select by date or reuse collect()."""
    cur = db.cursor()
    cur.row_factory = sqlite3.Row

    def one(sql, *args):
        row = cur.execute(sql, args).fetchone()
        if row is None:
            raise ValueError(f"{case['id']}: проверьте эталонные ключи {args}")
        return dict(row)

    status = case["status"]
    gold = {"status": status}
    if case["options"]:
        gold["options"] = case["options"].split()
    sid = case["snapshot_id"]
    if sid:
        card = one("SELECT id, well_id, zone AS interval, snapshot_on FROM snapshots WHERE id=?", sid)
        gold["target"] = {**card, "as_of": case["as_of"]}
    if case["issues"]:
        gold["issues"] = case["issues"].split()
    if status in {"ready", "clarify"}:
        gold["records"] = [
            one("SELECT id, field, value, unit, measured_on, source FROM facts "
                "WHERE snapshot_id=? AND id=?", sid, key)
            for key in case["record_ids"].split()
        ]
    if case["assessment_id"]:
        model = one("SELECT id, available_on, probability, top_shap FROM assessments "
                    "WHERE snapshot_id=? AND id=?", sid, case["assessment_id"])
        model["top_shap"] = json.loads(model["top_shap"])
        gold["assessment"] = model
    return gold


def without_publication_dates(db):
    """Control experiment on an isolated copy. Leave assessment dates intact."""
    control = sqlite3.connect(":memory:")
    db.backup(control)
    control.execute("UPDATE snapshots SET available_on=snapshot_on")
    control.commit()
    control.execute("PRAGMA query_only=ON")
    return control


def measure():
    rows = []
    with closing(demo_db()) as db, closing(without_publication_dates(db)) as control:
        for case in read_cases():
            args = case["well_id"], case["as_of"], case["interval"]
            expected = reference(db, case)
            actual = collect(db, *args)
            baseline = collect(control, *args)
            rows.append((case, expected, actual, baseline))
    return rows


def metric(rows, index):
    hits = sum(row[1] == row[index] for row in rows)
    return f"{hits}/{len(rows)} ({100 * hits / len(rows):.1f} %)".replace(".", ",")


def label(context):
    parts = [context["status"]]
    if "target" in context:
        parts.append(context["target"]["id"])
    if "assessment" in context:
        parts.append(context["assessment"]["id"])
    if "records" in context:
        parts.append(f"{len(context['records'])} зап.")
    parts.extend(context.get("options", []))
    if "issues" in context:
        parts.append(", ".join(dict.fromkeys(i.split(":")[0] for i in context["issues"])))
    return " · ".join(parts)


def render(rows):
    lines = [
        "# Результаты проверки контекста ГТМ",
        "",
        f"**Полное совпадение контекста — {metric(rows, 2)}.** "
        f"Если считать сводки доступными в день замера, результат составит {metric(rows, 3)}.",
        "",
        "Учитываются все поля ответа, включая значения, единицы, источники, порядок записей, "
        "причины остановки и состав объяснения. Ниже показаны краткие обозначения. "
        "Точные ключи приведены в [эталонах](data/cases.csv).",
        "",
        "| Группа | С датами поступления | Без дат поступления сводок |",
        "| --- | ---: | ---: |",
    ]
    for group in dict.fromkeys(row[0]["group"] for row in rows):
        selected = [r for r in rows if r[0]["group"] == group]
        lines.append(f"| {group} | {metric(selected, 2)} | {metric(selected, 3)} |")
    lines += [
        "",
        "## Проверка каждого запроса",
        "",
        "S — версия карточки, M — сохранённое объяснение. В последнем столбце "
        "«да» означает, что весь ответ совпал с эталоном.",
        "",
        "| ID | Сценарий | Эталон | Получено | Совпало |",
        "| --- | --- | --- | --- | :---: |",
    ]
    for case, gold, actual, _ in rows:
        result = "да" if actual == gold else "**нет**"
        lines.append(f"| {case['id']} | {case['scenario']} | {label(gold)} | {label(actual)} | {result} |")
    lines += [
        "",
        "## Ошибки при подмене даты поступления датой замера",
        "",
        "Изменена только копия таблицы версий. Даты готовности объяснений сохранены.",
        "",
        "| ID | Запрос | Эталон | Получено в контрольном опыте |",
        "| --- | --- | --- | --- |",
    ]
    for case, gold, _, baseline in rows:
        if baseline != gold:
            query = f"{case['well_id']} / {case['interval'] or '—'} / {case['as_of']}"
            lines.append(f"| {case['id']} | {query} | {label(gold)} | {label(baseline)} |")
    lines += ["", "[Методика, разбор ошибок и воспроизведение](README.md)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Сравнить полученный контекст с эталонами")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Обновить RESULTS.md")
    mode.add_argument("--check", action="store_true", help="Сверить результат с RESULTS.md")
    args = parser.parse_args()
    rows = measure()
    report = render(rows)
    print("Точное совпадение:", metric(rows, 2))
    print("Контроль без дат поступления:", metric(rows, 3))
    if args.write:
        REPORT.write_text(report, encoding="utf-8")
    elif not args.check:
        print(report)
    errors = [(case["id"], gold, actual) for case, gold, actual, _ in rows if actual != gold]
    if errors:
        print(json.dumps(errors, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    if args.check and REPORT.read_text(encoding="utf-8") != report:
        raise SystemExit("Отчёт не совпал с новым замером")


if __name__ == "__main__":
    main()
