"""Command-line example of a structured request from a well card."""

import argparse
import json
from contextlib import closing

from .collector import collect, demo_db


def main():
    parser = argparse.ArgumentParser(description="Собрать контекст для карточки ГТМ")
    parser.add_argument("--well", required=True, help="Номер скважины, например КВ-128")
    parser.add_argument("--interval", help="Интервал, например А")
    parser.add_argument("--as-of", required=True, help="Дата отбора в формате ГГГГ-ММ-ДД")
    args = parser.parse_args()
    with closing(demo_db()) as db:
        result = collect(db, args.well, args.as_of, args.interval)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
