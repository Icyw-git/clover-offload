import unittest
from clover_offload.studies.width_study import Audit, fit, summary, verified_rounds


def candidate(width, core, access):
    return dict(
        width=width,
        continuation=0.95,
        core_us=core,
        access_bytes=access,
        gpu_miss=0.5,
        host_miss=0.5,
        copy_us_per_byte=0.01,
        read_us_per_byte=0.01,
    )


def sample(**overrides):
    row = dict(
        width=16,
        accepted=15,
        access_bytes=4000,
        device_bytes=4000,
        file_bytes=4000,
        elapsed_us=40190,
        wait_us=40040,
        read_us=40000,
    )
    return row | overrides


class Study(unittest.TestCase):
    def setUp(self):
        self.policy = Audit([candidate(4, 100, 1000), candidate(16, 150, 4000)])

    def test_calibration_counts_stalls_once(self):
        row = fit(
            16,
            [
                sample(),
                sample(
                    accepted=0, device_bytes=0, file_bytes=0, elapsed_us=150, wait_us=0, read_us=0
                ),
            ],
        )
        self.assertEqual(row["core_us"], 150)
        self.assertEqual(row["gpu_miss"], 0.5)
        self.assertEqual(row["host_miss"], 1)
        self.assertEqual(row["copy_us_per_byte"], 0.01)
        self.assertEqual(row["read_us_per_byte"], 10)
        self.assertAlmostEqual(row["continuation"], 16 / 18)

    def test_width_contracts_after_slow_reads(self):
        self.assertEqual(self.policy.choose(64), 16)
        self.policy.observe(sample())
        self.assertEqual(self.policy.choose(64), 4)

    def test_tail_and_rejection(self):
        self.assertEqual(self.policy.choose(1), 4)
        for _ in range(8):
            self.policy.observe(
                sample(accepted=0, device_bytes=0, file_bytes=0, wait_us=0, read_us=0)
            )
        self.assertEqual(self.policy.choose(64), 4)
        self.assertEqual(self.policy.rates.recent["read_us_per_byte"], (0, 0))

    def test_actual_change_and_partial_last_block(self):
        steps = [sample(), sample(width=4, accepted=3)]
        layers = {
            0: dict(
                weight_bytes=8000,
                file_bytes=8000,
                slot_wait_us=80080,
                read_us=80000,
                distinct=80,
                bytes_per_expert=100,
            )
        }
        # The final round emits only its first token before the request hits its limit.
        record = dict(
            width=16,
            stage_rounds=steps,
            accepted_lengths=[15, 3],
            rounds=2,
            drafted=18,
            tokens=list(range(18)),
        )
        rows = verified_rounds(record, layers, 18, self.policy.profile)
        self.assertEqual([r["remaining"] for r in rows], [17, 1])
        record["tokens"] = list(range(17))
        with self.assertRaisesRegex(ValueError, "Emitted token"):
            verified_rounds(record, layers, 18, self.policy.profile)

    def test_missing_signal(self):
        with self.assertRaisesRegex(ValueError, "traffic"):
            fit(16, [sample(file_bytes=0, read_us=0)])

    def test_best_fixed_and_switches(self):
        comparisons = [
            dict(base=f"fixed-{w}", valid=True, speedup=s) for w, s in [(4, 1.3), (8, 0.9)]
        ]
        decisions = [
            dict(group="adaptive", rep=0, index=i, width=w) for i, w in [(0, 4), (0, 8), (1, 4)]
        ]
        row = summary(comparisons, decisions)
        self.assertEqual(
            (row["best_fixed"], row["speedup_vs_best"], row["width_changes"]), ("fixed-8", 0.9, 1)
        )
        comparisons[0]["valid"] = False
        self.assertIsNone(summary(comparisons, decisions)["speedup_vs_best"])
