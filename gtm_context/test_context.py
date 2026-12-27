"""Run with python -m unittest -v gtm_context.test_context or pytest."""

import json
import sqlite3
import unittest
from contextlib import closing

from .collector import collect, demo_db
from .evaluate import REPORT, measure, render


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.db = demo_db()
        self.addCleanup(self.db.close)

    def test_is_and_log_conflict_even_if_score_exists(self):
        result = collect(self.db, "КВ-128", "2026-02-22", "А")
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(result["issues"], ["conflict:previous_repairs"])
        self.assertEqual(
            [(r["source"], r["value"]) for r in result["records"]],
            [("ИС", 0), ("Журнал ремонтов", 2)],
        )
        self.assertNotIn("assessment", result)

    def test_publication_timeline(self):
        timeline = {
            "2026-02-21": ("S01", "ready"),
            "2026-02-22": ("S02", "clarify"),
            "2026-02-24": ("S02", "clarify"),
            "2026-02-25": ("S03", "no_explanation"),
            "2026-02-26": ("S03", "ready"),
        }
        for day, expected in timeline.items():
            with self.subTest(day=day):
                out = collect(self.db, "КВ-128", day)
                self.assertEqual((out["target"]["id"], out["status"]), expected)
                self.assertEqual("assessment" in out, out["status"] == "ready")

    def test_scope_and_non_feature_note(self):
        out = collect(self.db, " kv-128 ", "2026-03-10", " a ")
        self.assertEqual(out["target"]["id"], "S03")
        self.assertEqual(out["assessment"]["probability"], 0.71)
        self.assertEqual(len(out["records"]), 7)
        self.assertNotIn("03x", json.dumps(out))
        self.assertEqual(collect(self.db, "КВ-902", "2026-03-10"), {"status": "not_found"})

    def test_ambiguity_returns_only_visible_options(self):
        self.assertEqual(
            collect(self.db, "КВ-128", "2026-03-03"),
            {"status": "ambiguous", "options": ["А", "Б"]},
        )

    def test_no_carry_forward_from_older_snapshot(self):
        out = collect(self.db, "КВ-130", "2026-03-10")
        self.assertEqual(out["issues"], ["missing:temperature_c"])
        self.assertEqual(out["records"], [])
        self.assertNotIn("assessment", out)

    def test_changed_facts_change_the_selection(self):
        # Alter a copy to check behavior beyond the fixed set of case IDs.
        with closing(sqlite3.connect(":memory:")) as copy:
            self.db.backup(copy)
            copy.execute("UPDATE facts SET value=1 WHERE id='03e'")
            out = collect(copy, "КВ-128", "2026-03-10", "А")
            repairs = [r["value"] for r in out["records"] if r["field"] == "previous_repairs"]
            self.assertEqual(repairs, [1])
            copy.execute("UPDATE facts SET unit='бар' WHERE id='03a'")
            out = collect(copy, "КВ-128", "2026-03-10", "А")
            self.assertEqual(out["issues"], ["unit:reservoir_pressure_mpa"])
            self.assertNotIn("assessment", out)

    def test_malformed_explanation_cannot_enter_context(self):
        with closing(sqlite3.connect(":memory:")) as copy:
            self.db.backup(copy)
            for value in ('{}', 'not json', '{"note":0}', '{"temperature_c":false}'):
                with self.subTest(value=value):
                    copy.execute("UPDATE assessments SET top_shap=? WHERE id='M03'", (value,))
                    out = collect(copy, "КВ-128", "2026-02-27")
                    self.assertEqual(out["status"], "no_explanation")
                    self.assertNotIn("assessment", out)

    def test_read_only(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.db.execute("UPDATE facts SET value=1 WHERE id='03e'")


class EvaluationTests(unittest.TestCase):
    def test_reference_cases_and_report(self):
        rows = measure()
        for case, gold, actual, _ in rows:
            with self.subTest(case=case["id"]):
                self.assertEqual(actual, gold)
        self.assertEqual(render(rows), REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
