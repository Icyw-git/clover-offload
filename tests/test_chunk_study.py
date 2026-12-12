import tempfile
from pathlib import Path
import unittest

from clover_offload.replay import chunk_replay
from clover_offload.studies import chunk_study
from clover_offload.studies import report


def candidate(chunk, core, access):
    return dict(
        chunk=chunk,
        core_us=core,
        access_bytes=access,
        gpu_miss=0,
        host_miss=0,
        copy_us_per_byte=0,
        read_us_per_byte=0,
    )


def hit(n):
    return dict(
        accepted=n,
        access_bytes=1000,
        device_bytes=0,
        file_bytes=0,
        elapsed_us=10,
        wait_us=0,
        read_us=0,
    )


def miss(n):
    return dict(
        accepted=n,
        access_bytes=1000,
        device_bytes=1000,
        file_bytes=1000,
        elapsed_us=5010,
        wait_us=5000,
        read_us=4000,
    )


class ChunkStudy(unittest.TestCase):
    def setUp(self):
        self.profile = dict(
            width=2,
            prior=[0.5, 0.5],
            candidates=[candidate(0, [10, 10], [1000, 1000]), candidate(1, [5, 18], [100, 1000])],
        )

    def test_prefix_history_and_request_reset(self):
        policy = chunk_study.Policy(self.profile)
        self.assertEqual(policy.choose(), 0)
        policy.observe(hit(0))
        self.assertEqual(policy.choose(), 1)
        policy.observe(hit(1))
        self.assertEqual(policy.choose(), 0)
        policy.observe(hit(0))
        self.assertEqual(chunk_study.Policy(self.profile).choose(), 0)

    def test_slow_reads_change_same_acceptance(self):
        fast = chunk_study.Policy(self.profile)
        slow = chunk_study.Policy(self.profile)
        fast.observe(hit(1))
        slow.observe(miss(1))
        self.assertEqual((fast.choose(), slow.choose()), (0, 1))

    def test_no_current_round_lookahead(self):
        record = dict(verification=dict(chunk=-1))
        # At round zero the current acceptance must not already affect the choice.
        chunk_study.audit(
            record, [dict(hit(0), chunk=0), dict(hit(1), chunk=1)], None, self.profile
        )
        with self.assertRaisesRegex(ValueError, "round 0"):
            chunk_study.audit(record, [dict(hit(0), chunk=1)], None, self.profile)
        with self.assertRaisesRegex(ValueError, "round 1"):
            chunk_study.audit(
                record, [dict(hit(0), chunk=0), dict(hit(1), chunk=0)], None, self.profile
            )

    def test_smoothing_missing_stops_and_no_double_charge(self):
        samples = {0: [miss(0), hit(1)], 1: [miss(0), hit(1)]}
        profile = chunk_study.fit(4, samples)
        self.assertEqual(profile["prior"], [0.5, 0.5, 0, 0])
        self.assertEqual(profile["candidates"][1]["core_us"], [10] * 4)
        policy = chunk_study.Policy(profile)
        self.assertEqual(policy.scores(), {0: 2510, 1: 2510})
        self.assertEqual(policy.choose(), 0)
        samples[1].reverse()
        with self.assertRaisesRegex(ValueError, "Acceptance changed"):
            chunk_study.fit(4, samples)

    def test_variable_chunks_rebuild_phase_counts(self):
        record = dict(
            prompt_tokens=6,
            committed_prefix=13,
            tokens=list(range(8)),
            accepted_lengths=[1, 0, 3],
            width=4,
            stage_rounds=[dict(width=4, chunk=c) for c in (2, 0, 1)],
            verification=dict(chunk=-1, calls=6, rows=10, replay_rows=1, trimmed_rows=0),
        )
        self.assertEqual(report.decode_phases(record), dict(draft=3, verify=6, replay=1, ar=0))
        record["stage_rounds"][0]["chunk"] = 0
        with self.assertRaisesRegex(ValueError, "verification counters"):
            report.decode_phases(record)

    def test_prompt_only_and_incomplete_log(self):
        chunk_study.audit({"verification": {"chunk": 0}}, [], None, self.profile)
        with self.assertRaisesRegex(ValueError, "decisions"):
            report.decode_phases(dict(width=4, accepted_lengths=[2], verification=dict(chunk=-1)))

    def test_separate_seeds_and_hashed_replay(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            chunk_replay.run(root, [4], [4], [0], [1])
        result = chunk_replay.run(
            root,
            [4],
            [7],
            [0],
            [1],
            model=chunk_replay.Model(width=4, chunks=(0, 1, 2), expert_bytes=128),
        )
        self.assertEqual([r["order"] for r in result], ["shuffled", "clustered"])
        for r in result:
            self.assertLessEqual(r["modeled_vs_best"], r["modeled_vs_calibrated"])
            self.assertLessEqual(r["modeled_vs_best"], r["modeled_vs_full"])
