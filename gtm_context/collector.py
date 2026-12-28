"""Read a dated well card from SQLite without ranking wells or calling an LLM."""

import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path

UNITS = {
    "reservoir_pressure_mpa": "МПа",
    "water_cut_percent": "%",
    "gas_rate_th_m3_day": "тыс. м³/сут",
    "temperature_c": "°C",
    "previous_repairs": "шт.",
    "complications": None,
    "previous_gtm": None,
}
PILOT_SITE = "Север"


def demo_db():
    """Load the bundled, synthetic export into a fresh read-only in-memory DB."""
    db = sqlite3.connect(":memory:")
    script = Path(__file__).parent / "data" / "demo.sql"
    db.executescript(script.read_text(encoding="utf-8"))
    db.execute("PRAGMA query_only = ON")
    return db


def _year_ago(day):
    try:
        return day.replace(year=day.year - 1)
    except ValueError:  # 29 February
        return date(day.year - 1, 2, 28)


def _valid_value(field, value):
    if UNITS[field] is None:
        return isinstance(value, str) and bool(value.strip())
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        return False
    if field == "water_cut_percent":
        return 0 <= value <= 100
    if field == "previous_repairs":
        return isinstance(value, int) and value >= 0
    return field == "temperature_c" or value >= 0


def _issues(field, rows, oldest):
    if not rows:
        return ["missing"]
    problems = []
    if any(row["measured_on"] < oldest for row in rows):
        problems.append("stale")
    if any(row["unit"] != UNITS[field] for row in rows):
        problems.append("unit")
    if not all(_valid_value(field, row["value"]) for row in rows):
        problems.append("invalid_value")
    if len({(row["unit"], row["value"]) for row in rows}) > 1:
        problems.append("conflict")
    return problems


def _explanation(row):
    if row is None:
        return None
    try:
        shap = json.loads(row["top_shap"])
    except (TypeError, ValueError):
        return None
    if not isinstance(shap, dict) or not shap:
        return None
    for field, value in shap.items():
        if field not in UNITS or type(value) not in (int, float) or not math.isfinite(value):
            return None
    return {**row, "top_shap": shap}


def collect(db, well_id, as_of, interval=None, *, site=PILOT_SITE):
    """Build one JSON-compatible context. The caller supplies the authorized site."""
    if not isinstance(well_id, str) or not isinstance(as_of, str):
        return {"status": "invalid_request"}
    match = re.fullmatch(r"(?:КВ|KV)-([0-9]+)", well_id.strip().upper())
    if not match or (interval is not None and not isinstance(interval, str)):
        return {"status": "invalid_request"}
    well_id = "КВ-" + match[1]
    zone = (interval or "").strip().upper()
    zone = {"A": "А", "B": "Б"}.get(zone, zone) or None
    if zone is not None and not re.fullmatch("[А-ЯЁ]", zone):
        return {"status": "invalid_request"}
    try:
        day = date.fromisoformat(as_of)
    except ValueError:
        return {"status": "invalid_request"}
    if day.isoformat() != as_of:
        return {"status": "invalid_request"}

    cur = db.cursor()
    cur.row_factory = sqlite3.Row
    # First restrict the visible catalog. Even the list of intervals is dated.
    cards = cur.execute(
        """
        WITH visible AS (
            SELECT id, well_id, zone AS interval, snapshot_on,
                   ROW_NUMBER() OVER (
                       PARTITION BY zone ORDER BY snapshot_on DESC, available_on DESC
                   ) AS recency
            FROM snapshots
            WHERE site = :site AND well_id = :well AND (:zone IS NULL OR zone = :zone)
              AND snapshot_on <= :cutoff AND available_on <= :cutoff
        )
        SELECT id, well_id, interval, snapshot_on FROM visible
        WHERE recency = 1 ORDER BY interval
        """,
        {"site": site, "well": well_id, "zone": zone, "cutoff": as_of},
    ).fetchall()
    if not cards:
        return {"status": "not_found"}
    if len(cards) > 1:
        return {"status": "ambiguous", "options": [r["interval"] for r in cards]}

    card = dict(cards[0])
    target = {**card, "as_of": as_of}
    by_field = defaultdict(list)
    for row in cur.execute(
        """
        SELECT id, field, value, unit, measured_on, source
        FROM facts WHERE snapshot_id = ? AND measured_on <= ? ORDER BY id
        """,
        (card["id"], card["snapshot_on"]),
    ):
        if row["field"] in UNITS:
            by_field[row["field"]].append(dict(row))

    issues, evidence, problem_rows = [], [], []
    oldest = _year_ago(day).isoformat()
    for field in UNITS:
        rows = by_field[field]
        problems = _issues(field, rows, oldest)
        if problems:
            issues.extend(f"{reason}:{field}" for reason in problems)
            problem_rows.extend(rows)
        evidence.extend(rows)

    if issues:
        # Only the material for a clarification request, never a partial ranking.
        return {"status": "clarify", "target": target, "issues": issues, "records": problem_rows}

    model = cur.execute(
        """
        SELECT id, available_on, probability, top_shap FROM assessments
        WHERE snapshot_id = ? AND available_on <= ?
        """,
        (card["id"], as_of),
    ).fetchone()
    assessment = _explanation(model)
    if assessment is None:
        return {"status": "no_explanation", "target": target}

    return {"status": "ready", "target": target, "records": evidence, "assessment": assessment}
