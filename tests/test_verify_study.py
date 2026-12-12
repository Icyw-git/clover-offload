"""Use deterministic logits/workload fixtures, never synthetic speed claims."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from clover_offload.runtime import bench
from clover_offload.studies import report
from clover_offload.studies import verify_study
from test_bench import fake_runner


class VerificationAccounting(unittest.TestCase):
    def test_every_legal_boundary(self):
        for width in range(2, 33):
            for chunk in range(1, width):
                for stop in range(width):
                    calls = 0
                    for start in range(0, width, chunk):
                        calls += 1
                        end = min(start + chunk, width)
                        if stop < end:
                            break
                    for rollback in (False, True):
                        work, replays = report.verification_work([stop], [width], chunk, rollback)
                        self.assertEqual(work["calls"], calls)
                        self.assertEqual(work["rows"], end)
                        excess = end - stop - 1
                        self.assertEqual(work["trimmed_rows"], excess if rollback else 0)
                        self.assertEqual(replays, int(excess > 0 and not rollback))
                        self.assertEqual(work["replay_rows"], (stop + 1) * replays)

    def test_kv_and_stage_counts_with_ar_tail(self):
        row = dict(
            width=8,
            accepted_lengths=[3, 4],
            prompt_tokens=10,
            tokens=list(range(12)),
            committed_prefix=21,
            verification=dict(chunk=4, calls=3, rows=12, replay_rows=5, trimmed_rows=0),
        )
        self.assertEqual(report.decode_phases(row), dict(draft=2, verify=3, replay=1, ar=2))
        row["verification"]["calls"] = 2
        with self.assertRaisesRegex(ValueError, "verification counters"):
            report.decode_phases(row)

    def test_boundary_avoids_replay(self):
        work, count = report.verification_work([3], [16], 4, False)
        self.assertEqual((work["rows"], count), (4, 0))
        work, count = report.verification_work([3], [16], 0, False)
        self.assertEqual((work["rows"], work["replay_rows"], count), (16, 4, 1))

    def test_nondivisible_tail_and_changing_widths(self):
        work, count = report.verification_work([7, 0, 2], [8, 4, 3], 3, True)
        self.assertEqual(work, dict(chunk=3, calls=5, rows=14, replay_rows=0, trimmed_rows=2))
        self.assertEqual(count, 0)

    def test_rotation_and_deduplication(self):
        runs = list(verify_study.schedule([0, 4, 8], [1, 4, 4], 1))
        self.assertEqual(
            [(r["width"], r["verify_chunk"]) for r in runs],
            [(4, 0), (4, 1), (8, 0), (8, 1), (8, 4), (0, 0)],
        )


def run_fixture(command, env, **kwargs):
    result = fake_runner(command, env, **kwargs)
    path = Path(env["SPEC_SELF_RESULTS"])
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    chunk = int(env["CLOVER_VERIFY_CHUNK"])
    for row in rows:
        # fake_runner has exactly one accepted proposal or two AR steps.
        width = row["width"]
        evaluated = (chunk or width) if chunk != 1 else 2
        excess = max(0, evaluated - 2)
        row["committed_prefix"] = row["prompt_tokens"] + 2
        row["verification"] = dict(
            chunk=chunk,
            calls=2 if chunk == 1 else int(width > 0),
            rows=evaluated,
            replay_rows=2 if excess and not row["rollback"] else 0,
            trimmed_rows=excess if row["rollback"] else 0,
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return result


class VerificationStudy(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "results"
        self.requests = self.root / "input.json"
        self.requests.write_text(json.dumps([dict(tokens=[1, 2, 3], request=dict(max_tokens=16))]))
        self.enterContext(patch.object(bench, "metadata", return_value={}))
        self.enterContext(patch.object(subprocess, "run", side_effect=run_fixture))

    def launch(self, *opts):
        args = [
            "bench",
            "run",
            "--requests",
            str(self.requests),
            "--runner",
            sys.executable,
            "--out",
            str(self.out),
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--widths",
            "8",
            "--verify-chunks",
            "1",
            "2",
            "4",
            *opts,
        ]
        with patch.object(sys, "argv", args), patch.dict(
            os.environ, CLOVER_KV="prefetch", CLOVER_VERIFY_CHUNK="7"
        ):
            bench.main()

    def summary(self):
        with (self.out / "verify_summary.csv").open() as f:
            return list(csv.DictReader(f))

    def test_cpu_pairs_exclude_warmup(self):
        self.launch()
        rows = self.summary()
        self.assertEqual([r["decoded"] for r in rows], ["2"] * 5)
        self.assertEqual(float(rows[2]["calls_per_round"]), 2)
        self.assertEqual(float(rows[3]["skipped_fraction"]), 0.75)
        self.assertEqual(float(rows[1]["verify_and_replay_rows_per_token"]), 5)
        settings = json.loads((self.out / "00-verify-8-2" / "command.json").read_text())
        self.assertEqual(settings["env"]["CLOVER_VERIFY_CHUNK"], "2")
        self.assertEqual(settings["argv"][settings["argv"].index("-ngl") + 1], "0")
        with patch.object(sys, "argv", ["bench", "report", str(self.out)]):
            bench.main()

    def test_rollback(self):
        self.launch("--rollback", "1")
        self.assertEqual(float(self.summary()[1]["verify_and_replay_rows_per_token"]), 4)

    def test_different_outputs_suppress_ratios(self):
        self.launch()
        path = self.out / "00-verify-8-2" / "results.jsonl"
        data = [json.loads(s) for s in path.read_text().splitlines()]
        data[-1]["tokens"][1] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
        with self.assertRaises(SystemExit):
            verify_study.summarize(self.out)
        broken = self.summary()[3]
        self.assertEqual(
            (broken["valid"], broken["speedup_vs_full"], broken["speedup_vs_ar"]), ("False", "", "")
        )

    def test_incomplete_matrix(self):
        self.launch()
        path = self.out / "manifest.json"
        meta = json.loads(path.read_text())
        meta["runs"].pop()
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_study.summarize(self.out)

    def test_conflicting_modes(self):
        with self.assertRaisesRegex(ValueError, "separate run"):
            self.launch("--kv")
