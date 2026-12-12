import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from clover_offload.runtime import bench
from clover_offload.runtime import deploy
from clover_offload.runtime import instrument
from clover_offload.models import widths
from clover_offload.models.offload import Config
from test_bench import fake_runner


def adaptive_runner(command, env, **kwargs):
    status = fake_runner(command, env, **kwargs)
    if "CLOVER_WIDTH_PROFILE" in env:
        path = Path(env["SPEC_SELF_RESULTS"])
        data = [json.loads(line) for line in path.read_text().splitlines()]
        for d in data:
            d["round_widths"] = [4]
            d["drafted"] = 3
        path.write_text("".join(json.dumps(d) + "\n" for d in data))
    return status


class Adaptive(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = self.base / "input.json"
        self.inputs.write_text(
            json.dumps(
                [dict(task="math", tokens=[i, 2], request={"max_tokens": 8}) for i in range(4)]
            )
        )

    def bench(self, inputs, target, *options, runner=adaptive_runner):
        argv = [
            "bench",
            "run",
            "--requests",
            str(inputs),
            "--out",
            str(target),
            "--widths",
            "4",
            "8",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--runner",
            sys.executable,
            *options,
        ]
        with patch.object(sys, "argv", argv), patch.object(
            bench, "metadata", return_value={"model_sha256": "fake"}
        ), patch.object(subprocess, "run", side_effect=runner):
            bench.main()

    def test_targeted_trace(self):
        traces = self.base / "routes"
        self.bench(self.inputs, traces, "--trace", "--cpu-trace-only")
        runs = json.loads((traces / "manifest.json").read_text())["runs"]
        self.assertEqual([r["name"] for r in runs], ["cpu-4", "cpu-8"])
        plan = io.StringIO()
        with patch.object(sys, "argv", ["deploy", "plan", "--stage-trace", "8"]), redirect_stdout(
            plan
        ):
            deploy.main()
        self.assertIn("--cpu-trace-only", plan.getvalue())
        self.assertNotIn("--adaptive", plan.getvalue())
        self.assertNotIn("clover_offload.models.widths", plan.getvalue())

    def test_profile_to_heldout_report(self):
        traces = self.base / "routes"
        self.bench(self.inputs, traces, "--trace")
        profiles = self.base / "profiles"
        widths.build(traces, profiles, 16, Config(), calibration=2)
        profile = json.loads((profiles / "profile.json").read_text())
        self.assertEqual(profile["widths"], [4, 8])
        self.assertEqual(profile["profiles"]["gpu"]["4"]["continuation"], 0.5)
        test = self.base / "heldout.json"
        deploy.heldout(self.inputs, test, 2)
        out = self.base / "timing"
        self.bench(test, out, "--adaptive", str(profiles))
        deploy.verify_heldout(traces, out, 2)
        with (out / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["width"] for r in rows], ["4"] * 4)
        with (out / "adaptive.csv").open() as f:
            self.assertTrue(all(r["valid"] == "True" for r in csv.DictReader(f)))
        with self.assertRaisesRegex(ValueError, "adaptive round log"):
            self.bench(test, self.base / "wrong", "--adaptive", str(profiles), runner=fake_runner)

    def test_reject_trace_drift(self):
        traces, timing = self.base / "trace", self.base / "timing"
        self.bench(self.inputs, traces, "--trace")
        test = self.base / "eval.json"
        deploy.heldout(self.inputs, test, 2)
        self.bench(test, timing)
        path = traces / "00-gpu-4" / "results.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[2]["accepted_lengths"] = [2]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "divergence"):
            deploy.verify_heldout(traces, timing, 2)

    def test_explicit_split(self):
        rows = json.loads(self.inputs.read_text())
        rows[3]["tokens"] = rows[0]["tokens"]
        self.inputs.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "calibration prompt"):
            deploy.heldout(self.inputs, self.base / "eval.json", 2)

    def test_calibration_never_learns_from_holdout(self):
        traces = self.base / "routes"
        self.bench(self.inputs, traces, "--trace")
        a, b = self.base / "a", self.base / "b"
        widths.build(traces, a, 32, Config(), calibration=2)
        path = traces / "00-gpu-4" / "routes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            if isinstance(r, dict):
                idx = r["request"]
            elif idx >= 2:
                r[1] = [list(range(100, 108)) for _ in r[1]]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        widths.build(traces, b, 32, Config(), calibration=2)
        self.assertEqual((a / "profile.json").read_bytes(), (b / "profile.json").read_bytes())

    def test_censored_acceptance(self):
        p = widths.profile(
            [(0, 0, "draft", 0, [1, 2]), (0, 0, "verify", 0, [2, 3])], [3], 4, 2, Config()
        )
        self.assertEqual(p["hit_rate"], 0.25)
        self.assertEqual(p["continuation"], 0.8)

    def test_patch(self):
        source = """const int width = opt.width;
const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);
drafted += width - 1;
{ "accepted_lengths",    accepted_lengths },
"""
        code = instrument.adaptive(source)
        self.assertIn("policy.choose", code)
        self.assertIn("drafted += step_opt.width - 1;", code)
        self.assertIn('"round_widths"', code)
        with self.assertRaises(ValueError):
            instrument.adaptive(code)

    def test_plan_has_no_side_effects(self):
        argv = [
            "deploy",
            "plan",
            "--out",
            str(self.base / "out"),
            "--build",
            str(self.base / "build"),
        ]
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run") as calls:
            deploy.main()
            calls.assert_not_called()
        self.assertFalse((self.base / "out").exists())
        self.assertFalse((self.base / "build").exists())
