"""Exercise the CPU KV benchmark end to end with deterministic runner records."""

import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from clover_offload.runtime import bench
from clover_offload.studies import kv_study
from test_bench import fake_runner


def kv_runner(command, env, **kwargs):
    mode = env["CLOVER_KV"]
    status = fake_runner(command, env, **kwargs)
    path = Path(env["SPEC_SELF_RESULTS"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        width = row["width"]
        # Two AR steps or one speculative round accepting one proposal.
        replay = width > 2 and not row["rollback"]
        windows = 0 if mode == "off" else 2 + int(replay)
        commits = 0 if mode == "off" else (1 if width else 2)
        row["committed_prefix"] = row["prompt_tokens"] + 2
        row["kv"] = dict(
            mode=mode,
            windows=windows,
            checks=windows + commits,
            eligible_bytes=windows * 1024,
            hinted_bytes=windows * 1024 if mode == "prefetch" else 0,
        )
        if row["dataset_index"] >= 0:
            elapsed = {"off": 1.0, "check": 1.5, "prefetch": 0.5}[mode]
            row["times"] = [1, 1 + elapsed / 2, 1 + elapsed]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return status


class KvStudy(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "out"
        self.requests = self.root / "in.json"
        self.requests.write_text(json.dumps([dict(tokens=[1, 2, 3], request=dict(max_tokens=8))]))
        self.enterContext(patch.object(bench, "metadata", return_value={}))
        self.enterContext(patch.object(subprocess, "run", side_effect=kv_runner))

    def run_study(self, *opts):
        argv = [
            "bench",
            "run",
            "--kv",
            "--runner",
            sys.executable,
            "--requests",
            str(self.requests),
            "--out",
            str(self.out),
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--widths",
            "2",
            "8",
            *opts,
        ]
        with patch.object(sys, "argv", argv):
            bench.main()

    def test_latency_and_cpu_placement(self):
        self.run_study()
        with (self.out / "kv_summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual([r["width"] for r in summary], ["0", "2", "8"])
        for r in summary:
            self.assertEqual(int(r["decoded"]), 2)
            self.assertEqual(float(r["speedup_vs_off"]), 2.0)
            self.assertEqual(float(r["speedup_vs_check"]), 3.0)
        self.assertEqual(float(summary[-1]["hinted_bytes_per_token"]), 1536)
        cmd = json.loads((self.out / "00-kv-8-prefetch" / "command.json").read_text())
        argv = cmd["argv"]
        self.assertEqual(argv[argv.index("-ngl") + 1], "0")
        self.assertIn("--no-kv-offload", argv)
        self.assertEqual(argv[argv.index("--flash-attn") + 1], "on")
        self.assertEqual(cmd["env"]["CLOVER_KV"], "prefetch")
        with patch.object(sys, "argv", ["bench", "report", str(self.out)]):
            bench.main()

    def test_rollback_excludes_replay(self):
        self.run_study("--rollback", "1")
        with (self.out / "kv_pairs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["windows"] for r in rows], ["2", "2", "2"])

    def test_output_divergence_and_probe_failures(self):
        self.run_study()
        path = self.out / "00-kv-8-prefetch" / "results.jsonl"
        original = path.read_text().splitlines()
        for field, value, error in [
            ("tokens", [7, 8, 12], "tokens mismatch"),
            ("hinted_bytes", 0, "hints"),
            ("eligible_bytes", 999999, "byte budget"),
            ("checks", 7, "phase coverage"),
            ("committed_prefix", 9, "KV prefix"),
        ]:
            with self.subTest(field=field):
                row = json.loads(original[-1])
                target = row if field in row else row["kv"]
                target[field] = value
                path.write_text(original[0] + "\n" + json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, error):
                    kv_study.summarize(self.out)

    def test_compare_like_ranges(self):
        self.run_study()
        path = self.out / "00-kv-8-check" / "results.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[-1]["kv"]["eligible_bytes"] -= 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "Different KV ranges"):
            kv_study.summarize(self.out)

    def test_rotation(self):
        first = [next(kv_study.schedule([8], rep))["kv_mode"] for rep in range(3)]
        self.assertEqual(first, list(kv_study.MODES))

    def test_trace_and_kv_are_separate(self):
        with self.assertRaisesRegex(ValueError, "separate run"):
            self.run_study("--trace")
