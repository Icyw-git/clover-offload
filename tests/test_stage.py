from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
import stage
import stage_patch
from test_bench import fake_runner


def runner(command, env, **kwargs):
    status = fake_runner(command, env, **kwargs)
    if "CLOVER_STAGE_CONFIG" in env:
        cfg = stage.read(Path(env["CLOVER_STAGE_CONFIG"]))
        path = Path(env["SPEC_SELF_RESULTS"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for d in rows:
            issued = int(cfg["budget"] > 0)
            d["stage"] = dict(
                calls=3 if d["width"] else 2,
                tiles=3 if d["width"] else 2,
                distinct=24,
                demand=10 - issued,
                issued=issued,
                prefetch_ready=issued,
                prefetch_pending=0,
                prefetch_unused=0,
                slot_wait_us=10,
                drain_us=2,
                weight_bytes=1000,
                bytes_per_expert=100,
                weight_cache_bytes=100 * cfg["slots"],
            )
        path.write_text("".join(json.dumps(d) + "\n" for d in rows))
    return status


class Stage(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.routes = self.root / "routes"
        self.out = self.root / "experiment"
        self.checkout = self.root / "checkout"
        binary = self.checkout / "build/bin/llama-speculative-self"
        binary.parent.mkdir(parents=True)
        binary.touch()
        inputs = self.root / "input.json"
        stage.write(
            inputs, [dict(task="code", tokens=[1, i], request={"max_tokens": 16}) for i in range(4)]
        )
        self.enterContext(
            patch.object(bench, "metadata", return_value=dict(model_sha256="m", commit="r"))
        )
        self.enterContext(patch.object(subprocess, "run", side_effect=runner))
        with patch.object(
            sys,
            "argv",
            [
                "bench",
                "run",
                "--runner",
                str(binary),
                "--out",
                str(self.routes),
                "--requests",
                str(inputs),
                "--trace",
                "--widths",
                "4",
                "--repeats",
                "1",
            ],
        ):
            bench.main()

    def launch(self, *extra):
        argv = [
            "stage",
            "run",
            "--routes",
            str(self.routes),
            "--checkout",
            str(self.checkout),
            "--out",
            str(self.out),
            "--width",
            "4",
            "--calibration",
            "2",
            "--smoke",
            *extra,
        ]
        with patch.object(sys, "argv", argv):
            stage.main()

    def change(self, mode, alter):
        path = self.out / f"00-{mode}/results.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        alter(rows[-1])
        path.write_text("".join(json.dumps(d) + "\n" for d in rows))

    def test_three_arms(self):
        self.launch()
        self.assertEqual(stage.read(self.out / "prefetch.json")["ranking"]["0"], [8])
        with (self.out / "stage_summary.csv").open() as f:
            rows = {r["group"]: r for r in csv.DictReader(f)}
        self.assertEqual(float(rows["prefetch"]["issued"]), 2)
        self.assertEqual(float(rows["prefetch"]["timely_fraction"]), 1.0)
        self.assertEqual(float(rows["prefetch"]["bytes_per_token"]), 500)
        self.assertEqual(float(rows["demand"]["issued"]), 0)
        self.assertEqual(rows["cpu"]["bytes_per_token"], "")

    def test_matched_token_baseline(self):
        self.launch("--with-ar")
        cmd = stage.read(self.out / "00-ar/command.json")["env"]
        self.assertEqual(cmd["SPEC_SELF_WIDTH"], "0")
        self.assertEqual(Path(cmd["CLOVER_STAGE_CONFIG"]), (self.out / "demand.json").resolve())
        with (self.out / "stage_comparison.csv").open() as f:
            pair = list(csv.DictReader(f))[-1]
        self.assertEqual((pair["base"], pair["candidate"]), ("ar", "demand"))
        self.assertEqual(float(pair["speedup"]), 4.0)
        self.assertEqual(float(pair["weight_byte_ratio"]), 1.0)
        self.change("ar", lambda d: d.update(tokens=[7, 8, 4]))
        with self.assertRaises(SystemExit):
            stage.summarize(self.out)

    def test_missing_hook(self):
        self.launch()
        self.change("demand", lambda d: d.pop("stage"))
        with self.assertRaisesRegex(ValueError, "coverage"):
            stage.summarize(self.out)

    def test_no_prefetch(self):
        self.launch()
        path = self.out / "00-prefetch/results.jsonl"
        path.write_bytes((self.out / "00-demand/results.jsonl").read_bytes())
        with self.assertRaises(SystemExit):
            stage.summarize(self.out)
        with (self.out / "stage_comparison.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f))[1]["speedup"], "")

    def test_weight_accounting(self):
        self.launch()
        self.change("demand", lambda d: d["stage"].update(weight_bytes=5000))
        with self.assertRaisesRegex(ValueError, "transferred"):
            stage.summarize(self.out)

    def test_prefetch_accounting(self):
        self.launch()
        self.change("prefetch", lambda d: d["stage"].update(prefetch_pending=1))
        with self.assertRaisesRegex(ValueError, "prefetch outcomes"):
            stage.summarize(self.out)

    def test_cpu_drift_does_not_hide_paired_result(self):
        self.launch()
        self.change("cpu", lambda d: d.update(tokens=[0, 1, 2]))
        with self.assertRaises(SystemExit):
            stage.summarize(self.out)
        with (self.out / "stage_comparison.csv").open() as f:
            cpu, pair = csv.DictReader(f)
        self.assertEqual(cpu["speedup"], "")
        self.assertEqual(pair["valid"], "True")

    def test_no_test_leakage(self):
        path = self.routes / "00-cpu-4/routes.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if isinstance(row, dict):
                test = row["request"] >= 5
            elif test:
                row[1] = [list(range(88, 96)) for _ in row[1]]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        ranking, heldout, _ = stage.calibrate(self.routes, 4, 0, 2)
        self.assertEqual(ranking["0"], [8])
        self.assertEqual([r["dataset_index"] for r in heldout], [2, 3])


class Patch(unittest.TestCase):
    def test_dispatch(self):
        call = "    ggml_compute_forward_mul_mat_id(params, tensor);"
        source = stage_patch.patch_cpu(call)
        self.assertIn("!clover_stage(params->ith, tensor)", source)
        self.assertIn(call, source)
        for invalid in ("", call + "\n" + call, source):
            with self.assertRaises(ValueError):
                stage_patch.patch_cpu(invalid)

    def test_runner(self):
        source = """common_params params;
params.warmup                    = false;
std::ofstream results;
llama_memory_clear(llama_get_memory(ctx), true);
if (common_self_decode(ctx, { pending }, pos)) {}
const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);
{ "accepted_lengths",    accepted_lengths },
"""
        code = stage_patch.patch_runner(source)
        self.assertEqual(code.count("begin_round"), 2)
        self.assertIn("finish_request()", code)
        self.assertIn("params.no_op_offload = true;", code)
        self.assertIn("params.no_extra_bufts = true;", code)
        self.assertIn("--clover-check", code)
        with self.assertRaises(ValueError):
            stage_patch.patch_runner(code)
