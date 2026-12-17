import json
from pathlib import Path
import tempfile
import unittest

from clover_offload.models.offload import Config, DraftPredictor, Timeline, metrics
from clover_offload.replay.replay import passes, simulate


def model(**kwargs):
    # 10,000 bytes / 1 GB/s equals 10 us.
    return Config(expert_bytes=10000, bandwidth_gbps=1, setup_us=0, **kwargs)


class TransferTests(unittest.TestCase):
    def test_transfer_units(self):
        self.assertEqual(
            Config(expert_bytes=1000000, bandwidth_gbps=20, setup_us=3).transfer_us, 53
        )
        with self.assertRaises(ValueError):
            Config(bandwidth_gbps=0)

    def test_timely_and_late(self):
        link = Timeline(model(draft_us=15, verify_us=0))
        link.step("draft", 0, {9}, 1, [1, 2])
        link.step("verify", 0, {1, 2}, 0, [])
        s = link.finish()
        self.assertEqual((s["timely"], s["late"], s["unused"]), (1, 1, 0))
        self.assertEqual(s["stall_us"], 15)
        m = metrics(s, 2, link.config)
        self.assertEqual(m["bytes_per_token"], 15000)
        self.assertEqual(m["modeled_ms_per_token"], 0.015)
        self.assertEqual(m["overlap_ms_per_token"], 0.0075)

    def test_wrong_prefetch_blocks_demand(self):
        link = Timeline(model(draft_us=3, verify_us=1))
        link.step("draft", 0, {1}, 0, [8, 9])
        link.step("draft", 1, {5}, 1, [])
        link.step("verify", 0, {1}, 0, [])
        s = link.finish()
        self.assertEqual(s["stall_us"], 27)
        self.assertEqual(s["unused"], 2)
        self.assertEqual(metrics(s, 1, link.config)["wasted_bytes"], 20000)

    def test_drain_unused(self):
        link = Timeline(model(draft_us=3, verify_us=2))
        link.step("draft", 0, {0}, 0, [1])
        link.step("verify", 0, {0}, 0, [])
        s = link.finish()
        self.assertEqual(s["stall_us"], 5)
        self.assertEqual(s["unused"], 1)

    def test_no_overlap_with_zero_compute(self):
        config = model(draft_us=0, verify_us=0)
        link = Timeline(config)
        link.step("draft", 0, {0}, 1, [1])
        link.step("verify", 0, {1, 2}, 1, [])
        s = link.finish()
        self.assertEqual(s["stall_us"], 30)
        self.assertEqual(metrics(s, 1, config)["overlap_ms_per_token"], 0)


class Policies(unittest.TestCase):
    def test_conditioning_and_reservations(self):
        predictor = DraftPredictor()
        for _ in range(8):
            predictor.fit([1, 1, 2], [1, 4])
            predictor.fit([3, 3, 2], [3, 5])
        self.assertEqual(predictor.rank([1, 1, 2], {}, 2, 1), ([1], [4]))
        self.assertEqual(predictor.rank([3, 3, 2], {}, 2, 1), ([3], [5]))
        kept, loads = predictor.rank([1, 1, 2], {4: None}, 2, 1)
        self.assertIn(4, kept)
        self.assertNotIn(4, loads)
        self.assertLessEqual(len(kept) + len(loads), 2)

    def rows(self, verify, budget=1):
        events = [
            (0, 0, "draft", 0, [1, 2]),
            (0, 0, "verify", 0, [1, 4]),
            (1, 0, "draft", 0, [1, 2]),
            (1, 0, "verify", 0, verify),
        ]
        rows, _ = simulate(events, [2], 1, {0: 42, 1: 1}, model(draft_us=15, prefetch=budget))
        return {r["policy"]: r for r in rows}

    def test_future_independence(self):
        yes, no = self.rows([1, 4])["prefetch"], self.rows([1, 8])["prefetch"]
        self.assertEqual(yes["prefetches"], no["prefetches"])
        self.assertEqual((yes["timely"], no["unused"]), (1, 1))
        self.assertEqual(no["emitted"], 1)
        self.assertEqual(no["bytes_per_token"], 40000)

    def test_budget_zero_equals_retention(self):
        rows = self.rows([1, 4], 0)
        self.assertEqual(rows["retain"] | {"policy": "prefetch"}, rows["prefetch"])

    def test_window_budget(self):
        events = [
            (0, 0, "draft", 0, [1]),
            (0, 0, "verify", 0, [1, 4, 5]),
            (1, 0, "draft", 0, [1]),
            (1, 0, "verify", 0, [1, 4, 5]),
        ]
        for window, count in [(0, 0), (9, 0), (10, 1), (19, 1), (20, 2)]:
            rows, _ = simulate(events, [3], 1, {1: 1}, model(draft_us=window))
            bounded = next(r for r in rows if r["policy"] == "bounded")
            self.assertEqual(bounded["prefetches"], count)
            self.assertEqual(bounded["late"], 0)
            self.assertEqual(bounded["stall_ms_per_token"], (3 - count) * 0.01)

    def test_equal_initial_residency(self):
        events = [(0, 0, "ar", 0, [1, 2, 1]), (1, 0, "ar", 0, [1])]
        warm, _ = simulate(events, [1], 1, {1: 1}, warm_start=True)
        self.assertEqual([row["misses"] for row in warm], [0, 0, 0])
        cold, _ = simulate(events, [1], 1, {1: 1})
        self.assertEqual(sum(row["misses"] for row in cold), 2)

    def test_keeps_likely_id_over_recent_id(self):
        events = [
            (0, 0, "draft", 0, [1, 2]),
            (0, 0, "verify", 0, [1]),
            (1, 0, "draft", 0, [1, 2]),
            (1, 0, "verify", 0, [1]),
        ]
        rows, _ = simulate(events, [1], 1, {0: 1, 1: 1})
        misses = {r["policy"]: r["verify_misses"] for r in rows}
        self.assertEqual(misses["retain"], 0)
        self.assertEqual(misses["lru"], 1)

    def test_traffic_conservation(self):
        for r in self.rows([1, 4]).values():
            self.assertEqual(r["prefetches"], r["unused"] + r["timely"] + r["late"])
            self.assertEqual(r["misses"] + r["prefetches"], r["bytes_per_token"] / 10000)
            self.assertAlmostEqual(
                r["stall_ms_per_token"] + r["overlap_ms_per_token"], r["bytes_per_token"] / 1e6
            )


class ReplayPassesTests(unittest.TestCase):
    @staticmethod
    def _write_routes(directory, *, replay_layer0_rows=2, replay_layer1_rows=2, verify_layer1_rows=4):
        path = Path(directory) / "routes.jsonl"
        experts = [0, 1, 2, 3, 4, 5, 6, 7]
        records = [
            {"request": 0, "round": 0},
            [0, [experts] * 4],
            [1, [experts] * 4],
            [0, [experts] * 4],
            [1, [experts] * verify_layer1_rows],
            [0, [experts] * replay_layer0_rows],
            [1, [experts] * replay_layer1_rows],
        ]
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return path

    def test_replay_accepts_pruned_final_layer_and_full_rows(self):
        requests = [{"dataset_index": 0}]
        measured = {0: {"width": 4, "accepted_lengths": [1], "rollback": False, "tokens": [0, 1]}}
        with tempfile.TemporaryDirectory() as tmp:
            for final_rows in (2, 1):
                path = self._write_routes(tmp, replay_layer1_rows=final_rows)
                events = list(passes(path, requests, measured, layers=2))
                self.assertEqual(len(events), 6)
                self.assertEqual(len(events[-1][4]), 8 * final_rows)

    def test_replay_rejects_pruned_non_final_layer_or_wrong_phase(self):
        requests = [{"dataset_index": 0}]
        measured = {0: {"width": 4, "accepted_lengths": [1], "rollback": False, "tokens": [0, 1]}}
        with tempfile.TemporaryDirectory() as tmp:
            bad_replay = self._write_routes(tmp, replay_layer0_rows=1, replay_layer1_rows=1)
            with self.assertRaisesRegex(ValueError, "incomplete replay at 0/0/0"):
                list(passes(bad_replay, requests, measured, layers=2))
            bad_verify = self._write_routes(tmp, verify_layer1_rows=1, replay_layer1_rows=1)
            with self.assertRaisesRegex(ValueError, "incomplete verify at 0/0/1"):
                list(passes(bad_verify, requests, measured, layers=2))
