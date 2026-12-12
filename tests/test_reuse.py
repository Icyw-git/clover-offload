import json
from pathlib import Path
import random
import tempfile
import unittest

from clover_offload.models import allocation
from clover_offload.replay import demo
from clover_offload.replay import reuse
from clover_offload.runtime import stage


class Reuse(unittest.TestCase):
    def test_target_uses_slots_and_no_later_tiles(self):
        trace = {3: [(0, "draft", list(range(8))), (0, "verify", list(range(8, 24)))]}
        cfg = dict(layer=3, slots=8, ranking=allocation.ranking(trace[3]), budget=2)
        new = stage.first_tile_config(cfg, trace)
        self.assertEqual(cfg["ranking"]["0"], list(range(8, 24)))
        self.assertEqual(new["ranking"]["0"], list(range(8, 16)))
        self.assertEqual(new["slots"], cfg["slots"])
        cfg["slots"] = 16
        self.assertEqual(stage.first_tile_config(cfg, trace), cfg)

    def test_pinned_tile_and_resident_exclusion(self):
        draft = list(range(10))
        cache = dict.fromkeys(range(1, 10))
        table = {"default": [0, 1, 100, 101]}
        self.assertEqual(reuse.issue(cache, draft, draft[-8:], table, 9, 2, 0), 1)
        self.assertEqual(list(cache), [*range(2, 10), 100])
        self.assertEqual(reuse.issue(cache, draft, list(cache), table, 9, 2, 1), 0)

    def test_first_late_and_unused(self):
        row = list(range(8))
        events = [
            (0, "draft", row),
            (0, "verify", [*range(1, 9), *range(4, 12)]),
        ]
        # Ten slots. The first tile needs 8, the second may reuse 9.
        arms = {"demand": None, "early": {"default": [8, 9]}, "wrong": {"default": [25, 26]}}
        stats = reuse.play(events, 10, 2, arms)
        self.assertEqual(stats["early"]["first"], 1)
        self.assertEqual(stats["early"]["used"], 2)
        self.assertEqual(stats["wrong"]["issued"], 2)
        self.assertEqual(stats["wrong"]["used"], 0)
        self.assertEqual(stats["wrong"]["verify"], stats["demand"]["verify"])
        self.assertEqual(stats["early"]["tiled"], 16)

    def test_prior_wave_does_not_count_toward_first_tile(self):
        row = list(range(8))
        events = [
            (0, "draft", row),
            (0, "verify", row),
            (1, "draft", row),
            (1, "verify", list(range(1, 9))),
        ]
        stats = reuse.play(events, 10, 1, {"demand": None, "guess": {"default": [8]}})
        self.assertEqual(stats["guess"]["used"], 1)
        self.assertEqual(stats["guess"]["first"], 0)
        self.assertEqual(stats["guess"]["issued"], 1)

    def test_induced_miss_includes_evicted_hit(self):
        events = [
            (0, "draft", list(range(8))),
            (0, "verify", list(range(1, 9))),
            (1, "draft", list(range(1, 9))),
            (1, "verify", list(range(8))),
        ]
        table = {"default": [], "1": [10]}
        counts = reuse.play(events, 9, 1, {"demand": None, "target": table})["target"]
        self.assertEqual((counts["issued"], counts["induced"], counts["avoided"]), (1, 1, 0))

    def test_demand_parity_and_conservation(self):
        rng = random.Random(17)
        events = [
            (rnd, phase, demo.route(rng, 0, 1, phase, 8)[1])
            for rnd in range(10)
            for phase in ("draft", "verify", "replay")
        ]
        events = [(i, p, sum(rows, [])) for i, p, rows in events]
        trace = [(0, p, ids) for _, p, ids in events]
        for slots in (8, 9, 16, 40, 256):
            arms = {"demand": None, "guess": {"default": list(range(80))}}
            stats = reuse.play(events, slots, 3, arms)
            demand = allocation.demand_loads(trace, slots)
            self.assertEqual(reuse.metrics(stats["demand"], 1, 1)["demand"], demand)
            row = reuse.metrics(stats["guess"], 1, 1)
            self.assertEqual(row["demand"], demand - row["avoided"] + row["induced"])
            self.assertEqual(row["transfers"], row["demand"] + row["issued"])
            self.assertEqual(row["issued"], row["first_used"] + row["later_used"] + row["unused"])

    def test_matched_causal_routes(self):
        ar = list(demo.paired_rounds(19, 1, 0, 4))
        for i, sweep in enumerate(demo.paired_rounds(19, 1, 8, 4)):
            for il in range(40):
                causal = [ar[i * 4 + j][il][1][0] for j in range(4)]
                self.assertEqual(sweep[40 + il][1][:4], causal)
                self.assertEqual(sweep[80 + il][1], causal)

    def test_crossover_under_fixed_verifier_traffic(self):
        row = reuse.traffic_ratios(10, 15, 8, decompose=True)
        self.assertEqual(row["draft_break_even"], 3 / 8)
        self.assertEqual(row["verify_replay_vs_ar"], 0.7)
        self.assertLess(reuse.traffic_ratios(10, 20, 8, decompose=True)["draft_break_even"], 0)

    def test_trace_inputs_and_reject_unmatched_generation(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        demo.create(root / "input", count=3, kept=4)
        args = (8, [0, 6], [8, 16], 2, 1, 1024)
        rows = reuse.study(root / "input", root / "good", *args)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["tokens"] == 32 for r in rows))
        path = root / "input/synthetic-0/results.jsonl"
        lines = path.read_text().splitlines()
        d = json.loads(lines[-1])
        d["tokens"][2] = 199
        lines[-1] = json.dumps(d)
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "outputs differ"):
            reuse.study(root / "input", root / "bad", *args)
        self.assertFalse((root / "bad").exists())
        rows = reuse.study(root / "input", root / "solo", *args, block_only=True)
        self.assertTrue(all(r["traffic_vs_ar"] is None for r in rows))
