from pathlib import Path
import tempfile
import unittest

from clover_offload.models import allocation
from clover_offload.replay import demo
from clover_offload.replay import draft_replay as replay
from clover_offload.studies import draft_study
from clover_offload.replay.reuse import read_trace


class DraftReplay(unittest.TestCase):
    def test_subset_and_rank(self):
        ids = [*range(8), *range(10, 18)]
        self.assertEqual(replay.select(ids, 2), [0, 1, 10, 11])
        self.assertEqual(replay.select(ids, 2, {7, 3, 4, 14}), [3, 4, 10, 14])
        self.assertEqual(replay.select(ids, 8, {3}), ids)
        self.assertEqual(replay.select(ids, 1, {7}), [7, 10])

    def test_top_k_tiling(self):
        self.assertEqual(
            list(allocation.tiles(list(range(12)), 8, 3)), [tuple(range(6)), tuple(range(6, 12))]
        )

    def test_protection_never_overwrites_pinned_expert(self):
        cache = dict.fromkeys(range(8))
        self.assertEqual(replay.access(cache, [8, 0], 2, 8, {1, 2}), 1)
        self.assertEqual(list(cache), [1, 2, 4, 5, 6, 7, 8, 0])
        self.assertEqual(replay.access(cache, [9, 10], 2, 8, set(cache)), 2)
        self.assertEqual(list(cache), [4, 5, 6, 7, 8, 0, 9, 10])

    def test_no_current_verify_lookahead(self):
        row = list(range(8))
        events = [("draft", row), ("verify", row), ("draft", list(range(5, 13)))]
        for hits in (True, False):
            a = replay.play([*events, ("verify", row)], 8, 4, hits, True)
            b = replay.play([*events, ("verify", list(range(12, 20)))], 8, 4, hits, True)
            self.assertEqual(a["draft"], b["draft"])
            self.assertNotEqual(a["verify"], b["verify"])

    def test_reuse_parity_and_cold_start(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "trace"
        demo.create(root, count=3, kept=4)
        _, tokens, _, streams = read_trace(root, 8, 1)
        self.assertEqual(tokens, 32)
        totals = replay.replay(streams, 1, [8, 16, 32], [4, 8])
        for width, events in read_trace(root, 8, 1)[3]:
            layers = [[] for _ in range(40)]
            for idx, _, phase, il, ids in events:
                if idx >= 1:
                    layers[il].append((idx, phase, ids))
            for n in (8, 16, 32):
                self.assertEqual(
                    totals[n, width, False, False].total(),
                    sum(allocation.demand_loads(rows, n) for rows in layers),
                )

    def test_report_rejects_top_k_mismatch(self):
        with self.assertRaisesRegex(ValueError, "draft K"):
            draft_study.check_record({"draft_k": 8}, 4)
