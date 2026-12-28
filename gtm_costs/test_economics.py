"""Offline regression and accounting checks for the GTM benchmark."""
import csv
import statistics
import unittest
from decimal import Decimal
from unittest.mock import Mock
from xml.etree import ElementTree

from gtm_context.collector import collect, demo_db
from gtm_context.evaluate import read_cases
from . import preflight
from .economics import (BASE, OPEN, cache_blocks, crossover, distribution, estimate,
                        load_logs, local_bill, quantile, server, summarize)
from .report import build
from .run import cost, run_one, totals, validate

OVH_MODEL = "gpt-oss-20b"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.db = demo_db()
        self.addCleanup(self.db.close)
        self.cases = {case["id"]: case for case in read_cases()}

    def test_conflict_requires_both_references_and_question(self):
        ctx = collect(self.db, "КВ-128", "2026-02-22", "А")
        text = "КВ-128, интервал А. Сколько ремонтов было, 0 [02e] или 2 [02h]?"
        self.assertEqual(validate(ctx, "clarify", text, "stop"), "ok")
        for bad in (text[:-1], text.replace("[02e]", ""), text + " [99q]"):
            self.assertNotEqual(validate(ctx, "clarify", bad, "stop"), "ok")
        self.assertNotEqual(validate(ctx, "clarify", text, "length"), "ok")

    def test_two_factors_and_expected_route(self):
        ctx = collect(self.db, "КВ-128", "2026-03-10", "А")
        text = "КВ-128, интервал А. Дебит [03c] повышает оценку, ремонты [03e] снижают."
        self.assertEqual(validate(ctx, "ready", text, "stop"), "ok")
        self.assertEqual(validate(ctx, "ready", text.replace("03e", "03a"), "stop"),
                         "missing_factor_reference")
        self.assertEqual(validate(ctx, "clarify", text, "stop"), "wrong_route")

    def test_ambiguous_never_calls_model(self):
        request = Mock(side_effect=AssertionError)
        row = run_one(self.db, OVH_MODEL, self.cases["B02"], request=request)
        request.assert_not_called()
        self.assertEqual(row["result"], "ok")
        self.assertIn("А, Б", row["answer"])
        self.assertEqual(totals(row)["total"], 0)

    def test_partial_usage_on_retry_is_not_free(self):
        fail = dict(http=429, error="http_429", input=None, output=None, cached=None, finish=None)
        ok = dict(http=200, error=None, input=100, output=50, cached=40, finish="stop")
        text = "КВ-128, интервал А. Сколько ремонтов было, 0 [02e] или 2 [02h]?"
        request = Mock(side_effect=[(fail, ""), (ok, text)])
        pause = Mock()
        row = run_one(self.db, OVH_MODEL, self.cases["D01"], request=request, sleep=pause)
        pause.assert_called_once_with(62)
        row.update(totals(row))
        self.assertEqual((row["n_calls"], row["total"], row["result"]), (2, None, "ok"))
        self.assertIsNone(row["list_usd"])
        self.assertEqual(summarize([row])["unknown"], 1)
        self.assertEqual(summarize([row])["spend"], Decimal("0.000014"))


class AccountingTests(unittest.TestCase):
    def test_cached_is_part_of_prompt(self):
        self.assertEqual(cost(OVH_MODEL, 100, 50, 80), Decimal("0.000014"))
        with self.assertRaises(ValueError):
            cost(OVH_MODEL, 100, 50, 101)

    def test_only_complete_cache_blocks_are_discounted(self):
        call = dict(input=130, cached=127, output=30)
        self.assertEqual(cache_blocks(OPEN, call), 64)
        self.assertEqual(estimate(OPEN, call), Decimal("0.00001024"))
        self.assertEqual(estimate(OPEN, dict(call, cached=None)), Decimal("0.000016"))
        self.assertIsNone(estimate(OPEN, dict(call, input=None)))

    def test_paid_failed_attempts_and_no_solutions(self):
        call = {"input": 100, "output": 50, "cached": 0}
        failed = {"model": OVH_MODEL, "calls": [call, call], "result": "unfinished"}
        failed.update(totals(failed))
        self.assertEqual(failed["total"], 300)
        stats = summarize([failed])
        self.assertIsNone(stats["unit"])
        self.assertIsNone(stats["monthly"])
        self.assertEqual(stats["spend"], Decimal("0.000028"))
        solved = dict(failed, calls=[call], result="ok")
        solved.update(totals(solved))
        self.assertAlmostEqual(summarize([failed, solved])["unit"], 0.000042)

    def test_interpolation_and_joint_total(self):
        self.assertAlmostEqual(quantile(range(1, 35), .95), 32.35)
        self.assertIsNone(quantile([None], .95))
        values = [dict(input=i, output=100-i, total=100) for i in (0, 100)]
        self.assertEqual(distribution(values, "total")[-1], 100)
        self.assertEqual(distribution(values, "input")[-1] +
                         distribution(values, "output")[-1], 190)
        self.assertEqual(distribution(values + [{"input": None}], "input")[0], 2)

    def test_capacity_and_strict_savings(self):
        local = {"capacity": 10, "fixed": 8, "slope": 1}
        self.assertEqual(crossover(1, local), (None, None))
        self.assertEqual(crossover(2, local), (8, 9))
        self.assertEqual(crossover(1.5, local), (16, None))
        with self.assertRaises(ValueError):
            local_bill(11, local)

    def test_partial_ovh_is_kept_separate(self):
        audit = load_logs(preflight.ROOT, preliminary=True)
        self.assertEqual([len(x) for x in audit.values()], [26, 27, 27])
        self.assertEqual(sum(summarize(x)["unknown"] for x in audit.values()), 112)
        for name, body in preflight.build().items():
            self.assertEqual((preflight.ROOT / name).read_text("utf-8"), body)

    def test_published_run_recalculates(self):
        data = load_logs()
        outputs, stats, local = build(data)
        self.assertEqual(sum(m["runs"] for m in stats.values()), 68)
        self.assertTrue(all(m["model_runs"] == 23 for m in stats.values()))
        self.assertEqual(local, server(data[OPEN]))
        self.assertLessEqual(local["capacity"] * local["seconds"], local["usable"])
        self.assertGreater((local["capacity"] + 1) * local["seconds"], local["usable"])
        for name, body in outputs.items():
            self.assertEqual((BASE / name).read_text("utf-8"), body)
        ElementTree.parse(BASE / "budget.svg")

    def test_independent_prices_and_percentiles(self):
        with (BASE / "calls.csv").open(encoding="utf-8") as file:
            calls = list(csv.DictReader(file))
        self.assertEqual(len(calls), 46)
        for model, runs in load_logs().items():
            price = Decimal("0.10" if model == OPEN else "0.15")
            total = Decimal(0)
            for c in (c for c in calls if c["model"] == model):
                cached = (int(c["cached"] or 0) // 64) * 64
                full = int(c["input"]) + int(c["output"])
                amount = (full - Decimal("0.9") * cached) * price / 1_000_000
                self.assertEqual(Decimal(c["scenario_usd"]), amount)
                total += amount
            self.assertEqual(total, summarize(runs)["spend"])
            for field in ("seconds", "input", "output", "total"):
                ref = statistics.quantiles([r[field] for r in runs], n=100, method="inclusive")
                for i, value in zip([49, 89, 94], distribution(runs, field)[1:]):
                    self.assertAlmostEqual(value, ref[i])


if __name__ == "__main__":
    unittest.main()
