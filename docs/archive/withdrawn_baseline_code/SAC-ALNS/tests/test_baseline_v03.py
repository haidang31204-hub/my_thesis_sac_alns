from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from alns.vrp.solution import Policy, Route, Solution, evaluate, load_instance
from alns.ALNS import Config, step
from alns.vrp.runner import run
from alns.vrp.destroyopt import DESTROY, destroy
from alns.vrp.repairopt import REPAIR, repair
from alns.vrp.initial import initial_solution

DATA = Path(__file__).resolve().parents[2]/"Data"/"synthetic_v03"


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.i = load_instance(DATA/"four_orders.json")
        self.p = Policy()
        self.s = Solution((Route(0, (1, 2)), Route(1, (3, 4))))

    def test_fixture_timetable(self):
        e = evaluate(self.i, self.s, self.p)
        self.assertTrue(e.valid)
        self.assertEqual((e.distance, e.vehicles, e.overtime, e.objective), (8, 2, 0, 208))
        self.assertEqual([t["load_cbm"] for t in e.timelines], [9, 9])
        self.assertEqual([t["return"] for t in e.timelines], [580, 580])
        self.assertEqual([s["service_start"] for s in e.timelines[0]["stops"]], [495, 530])

    def test_duplicate_missing_and_invalid_order(self):
        for route in ((1, 1), (1,), (0, 1), (1, 99)):
            self.assertFalse(evaluate(self.i, Solution((Route(0, route), Route(1, (3, 4)))), self.p).valid)

    def test_partial_pool_accounting(self):
        partial = Solution((Route(0, (1,)), Route(1, (3, 4))))
        self.assertFalse(evaluate(self.i, partial, self.p).valid)
        e = evaluate(self.i, partial, self.p, pool=(2,))
        self.assertTrue(e.valid)
        self.assertIsNone(e.objective)
        self.assertFalse(evaluate(self.i, partial, self.p, pool=(2, 2)).valid)

    def test_capacity_fleet_and_one_trip(self):
        self.assertFalse(evaluate(self.i, Solution((Route(0, (1,)), Route(1, (2, 3, 4)))), self.p).valid)
        self.assertFalse(evaluate(self.i, Solution((Route(0, (1, 2)), Route(0, (3, 4)))), self.p).valid)
        self.assertFalse(evaluate(self.i, Solution((Route(0, (1, 2)), Route(2, (3, 4)))), self.p).valid)

    def test_waiting_and_hard_window(self):
        orders = (replace(self.i.orders[0], earliest=510),)+self.i.orders[1:]
        i = replace(self.i, orders=orders)
        e = evaluate(i, self.s, self.p)
        self.assertTrue(e.valid)
        self.assertEqual(e.timelines[0]["stops"][0]["waiting"], 15)
        i = replace(self.i, orders=(replace(self.i.orders[0], latest=494),)+self.i.orders[1:])
        self.assertFalse(evaluate(i, self.s, self.p).valid)

    def test_overtime_and_optional_hard_cap(self):
        self.assertFalse(evaluate(self.i, self.s, replace(self.p, hard_minutes=99)).valid)
        e = evaluate(self.i, self.s, replace(self.p, soft_minutes=80, hard_minutes=99, hard_cap_enabled=False))
        self.assertTrue(e.valid)
        self.assertEqual(e.overtime, 40)
        self.assertEqual(e.objective, 212)

    def test_destroy_exact_count_and_no_mutation(self):
        for name in DESTROY:
            for count in (1, 2, 4):
                partial, pool = destroy(self.i, self.s, name, count, random.Random(3))
                self.assertEqual(len(pool), count)
                self.assertTrue(evaluate(self.i, partial, self.p, pool=pool).valid)
        self.assertEqual(self.s.routes[0].orders, (1, 2))

    def test_repair_success_and_failure_without_unlimited_fleet(self):
        for name in REPAIR:
            partial, pool = destroy(self.i, self.s, "random", 2, random.Random(0))
            repaired = repair(self.i, partial, pool, name, self.p, random.Random(1))
            self.assertIsNotNone(repaired)
            self.assertTrue(evaluate(self.i, repaired, self.p).valid)
        impossible = replace(self.i, vehicles=self.i.vehicles[:1])
        self.assertIsNone(repair(impossible, Solution(()), (1, 2, 3, 4), "greedy", self.p, random.Random(1)))
        with self.assertRaisesRegex(ValueError, "INITIAL_CONSTRUCTION_FAILED"):
            initial_solution(impossible, self.p, random.Random(1), attempts=2)

    def test_failed_repair_skips_sa_cools_once(self):
        cfg = Config(repair_attempts=3)
        with patch("alns.ALNS.repair", return_value=None) as mocked:
            current, best, temp, record = step(self.i, self.s, self.s, 20,
                                             ("random", "greedy", 1), self.p, cfg, random.Random(0))
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual((current, best), (self.s, self.s))
        self.assertAlmostEqual(temp, 19.8)
        self.assertTrue(record["failed"])
        self.assertFalse(record["sa_called"])
        self.assertEqual(record["reward"], -1)
        self.assertIsNone(record["candidate_improvement"])

    def test_invalid_candidate_never_enters_sa(self):
        bad = Solution((Route(0, (1, 1)),))
        with patch("alns.ALNS.repair", return_value=bad):
            _, _, _, record = step(self.i, self.s, self.s, 20, ("random", "greedy", 1), self.p, Config(), random.Random(0))
        self.assertTrue(record["failed"])
        self.assertFalse(record["sa_called"])

    def test_controlled_sa_and_old_best_bonus(self):
        worse = Solution((Route(0, (1, 3)), Route(1, (2, 4))))
        self.assertEqual(evaluate(self.i, worse, self.p).objective, 212)
        for uniform, accepted in ((0.0, True), (0.999, False)):
            rng = random.Random(1)
            with patch("alns.ALNS.repair", return_value=worse), patch.object(rng, "random", return_value=uniform):
                current, best, _, record = step(self.i, self.s, self.s, 1, ("random", "greedy", 1), self.p, Config(), rng)
            self.assertEqual(record["accepted"], accepted)
            self.assertEqual(record["reward"], -4 if accepted else 0)
            self.assertEqual(current, worse if accepted else self.s)
            self.assertEqual(best, self.s)
        with patch("alns.ALNS.repair", return_value=self.s):
            _, best, _, record = step(self.i, worse, worse, 1, ("random", "greedy", 1), self.p, Config(), random.Random(0))
        self.assertEqual(best, self.s)
        self.assertTrue(record["new_best"])
        self.assertEqual(record["reward"], 5)

    def test_seed_reproducibility_and_iteration_invariants(self):
        i = load_instance(DATA/"sample18_101.json")
        a, b = [run(i, cfg=Config(iterations=40), seed=7) for _ in range(2)]
        a.pop("runtime_seconds")
        b.pop("runtime_seconds")
        self.assertEqual(a, b)
        self.assertEqual(len(a["iterations"]), 40)
        previous_best = a["initial"]["objective"]
        for record in a["iterations"]:
            after = Solution(tuple(Route(r["vehicle"], tuple(r["orders"])) for r in record["current_after"]["routes"]))
            self.assertTrue(evaluate(i, after, self.p).valid)
            self.assertLessEqual(record["best_objective"], previous_best)
            previous_best = record["best_objective"]
            self.assertAlmostEqual(record["temperature_after"], max(0.001, record["temperature_before"]*0.99))

    def test_loader_rejects_invalid_records(self):
        original = json.loads((DATA/"four_orders.json").read_text())
        for mutation in ("duplicate", "demand", "window", "matrix", "nonfinite", "isolated"):
            raw = json.loads(json.dumps(original))
            if mutation == "duplicate": raw["orders"][1]["order_id"] = raw["orders"][0]["order_id"]
            if mutation == "demand": raw["orders"][0]["demand_cbm"] = -1
            if mutation == "window": raw["orders"][0]["latest"] = 400
            if mutation == "matrix": raw["distance_matrix"].pop()
            if mutation == "nonfinite": raw["travel_time_matrix"][0][1] = float("nan")
            if mutation == "isolated": raw["orders"][0]["latest"] = 480
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"invalid.json"
                path.write_text(json.dumps(raw))
                with self.assertRaises(ValueError): load_instance(path)

    def test_split_manifest_is_disjoint(self):
        manifest = json.loads((DATA/"splits.json").read_text())
        files = [x["file"] for x in manifest["instances"]]
        self.assertEqual(len(files), len(set(files)))
        self.assertEqual({x["split"] for x in manifest["instances"]}, {"train", "validation", "test"})


if __name__ == "__main__":
    unittest.main()
