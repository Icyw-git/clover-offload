from itertools import product
import random
import unittest

from clover_offload.models import allocation as a


def event(index, *starts):
    return index, "draft", [i for start in starts for i in range(start, start + 8)]


class Allocation(unittest.TestCase):
    def test_tile_and_request_boundaries(self):
        rows = [event(0, 0, 1, 0), event(0, 0), event(1, 0)]
        self.assertEqual(a.demand_loads(rows, 8), 18)
        self.assertEqual(a.demand_loads(rows, 9), 17)

    def test_pins_before_miss(self):
        # Expert 0 would be evicted first by an unpinned streaming LRU.
        rows = [event(0, 0), (0, "verify", [8, 0, 1, 2, 3, 4, 5, 6])]
        self.assertEqual(a.demand_loads(rows, 8), 9)

    def test_heterogeneous_cost(self):
        sizes = {0: 2, 4: 3}
        with self.assertRaisesRegex(ValueError, "at least 40"):
            a.allocate({}, sizes, 39)
        self.assertEqual(a.uniform(sizes, 40), {0: 8, 4: 8})
        self.assertEqual(a.uniform(sizes, 2000), {0: 256, 4: 256})
        self.assertEqual(a.selected_layers(["4", "0"]), [0, 4])
        self.assertEqual(len(a.selected_layers(["all"])), 40)
        for invalid in [["1", "1"], ["-1"], ["40"]]:
            with self.assertRaises(ValueError):
                a.selected_layers(invalid)

    def test_locality_can_beat_uniform(self):
        trace = {0: [event(0, 0, 8)] * 5, 1: [event(0, 0)] * 5}
        plan = a.allocate(trace, {0: 1, 1: 1}, 24)
        self.assertEqual(plan.uniform, {0: 12, 1: 12})
        self.assertEqual(plan.tuned, {0: 16, 1: 8})
        self.assertEqual(sum(r["tuned_calibration_bytes"] for r in plan.rows()), 24)

    def test_ties_preserve_uniform(self):
        trace = {i: [event(0, 0)] for i in range(3)}
        plan = a.allocate(trace, {0: 1, 1: 2, 2: 1}, 55)
        self.assertEqual(plan.uniform, plan.tuned)

    def test_dp_matches_exhaustive_search(self):
        rng = random.Random(23)
        for _ in range(40):
            sizes = {i: rng.randint(1, 6) for i in range(4)}
            limit = 8 * sum(sizes.values()) + rng.randrange(120)
            base = a.uniform(sizes, limit)
            costs = {i: {n: rng.randrange(40) for n in (8, 12, 16)} for i in sizes}
            got = a.optimize(costs, sizes, limit, base)

            def used(plan):
                return sum(n * sizes[i] for i, n in enumerate(plan))

            def score(plan):
                return (
                    sum(costs[i][n] for i, n in enumerate(plan)),
                    sum(abs(n - base[i]) for i, n in enumerate(plan)),
                )

            best = min(score(p) for p in product(*costs.values()) if used(p) <= limit)
            self.assertLessEqual(used(got.values()), limit)
            self.assertEqual(score(got.values()), best)
