import csv
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from clover_offload.runtime import bench
from clover_offload.replay import replay
from clover_offload.studies import report
from clover_offload.runtime.instrument import instrument


def fake_runner(command, env, **kwargs):
    """Fixture only. No model, GPU, tokenizer or clock is used."""
    w = int(env["SPEC_SELF_WIDTH"])
    cpu = "--cpu-moe" in command
    inputs = json.loads(Path(env["SPEC_SELF_REQUESTS"]).read_text())
    routes = []
    with Path(env["SPEC_SELF_RESULTS"]).open("w") as f:
        for ordinal, req in enumerate(inputs):
            step = (0.125 if w else 0.5) if cpu else (0.125 if w else 0.25)
            # Slow warmup must never leak into throughput.
            if req["dataset_index"] < 0:
                step = 60
            tokens = [7, 8, 9]
            if os.getenv("MISMATCH") and w and cpu and req["dataset_index"] == 0:
                tokens[1] = 3
            d = dict(
                dataset_index=req["dataset_index"],
                prompt_tokens=len(req["tokens"]),
                tokens=tokens,
                times=[1, 1 + 2 * step, 1 + 2 * step] if w else [1, 1 + step, 1 + 2 * step],
                elapsed_s=1 + 2 * step,
                rounds=int(bool(w)),
                accepted_lengths=[1] if w else [],
                exact_greedy=True,
                verify_experts=8,
                width=w,
                rollback=bool(int(env["SPEC_SELF_ROLLBACK"])),
                drafted=max(w - 1, 0),
                accepted=int(bool(w)),
                draft_s=0,
                verify_s=0,
                commit_s=0,
                eos=True,
            )
            if "CLOVER_DRAFT_K" in env:
                k = int(env["CLOVER_DRAFT_K"])
                if k == 2:
                    # Same two outputs, now produced by two rounds with zero accepted proposals.
                    d.update(rounds=2, drafted=2 * (w - 1), accepted=0, accepted_lengths=[0, 0])
                work, _ = report.verification_work(
                    d["accepted_lengths"], [w] * d["rounds"], 0, False
                )
                d.update(draft_k=k, committed_prefix=d["prompt_tokens"] + 2, verification=work)
            print(json.dumps(d), file=f)
            if "CLOVER_TRACE" in env:
                for rnd in range(1 if w else 2):
                    routes.append(dict(request=ordinal, round=rnd))
                    phases = [w, w] + ([] if d["rollback"] else [2]) if w else [1]
                    for n, size in enumerate(phases):
                        routes.extend(
                            [layer, [list(range(n, n + 8))] * size] for layer in range(40)
                        )
    if "CLOVER_TRACE" in env:
        Path(env["CLOVER_TRACE"]).write_text("".join(json.dumps(row) + "\n" for row in routes))
    return subprocess.CompletedProcess(command, 0)


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.input = self.root / "input.json"
        self.input.write_text(
            json.dumps(
                [
                    dict(task=task, tokens=[1, 2], request={"max_tokens": 16})
                    for task in ["code", "math", "chat"]
                ]
            )
        )

    def launch(self, *extra):
        argv = [
            "bench",
            "run",
            "--requests",
            str(self.input),
            "--out",
            str(self.out),
            "--runner",
            sys.executable,
            "--repeats",
            "2",
            "--warmup",
            "1",
            *extra,
        ]
        with patch.object(sys, "argv", argv), patch.object(
            bench, "metadata", return_value={}
        ), patch.object(subprocess, "run", side_effect=fake_runner):
            bench.main()

    def read(self, name):
        with (self.out / name).open() as f:
            return list(csv.DictReader(f))

    def test_matrix_and_warmup(self):
        self.launch()
        comparison = self.read("comparison.csv")
        self.assertEqual(len(comparison), 4)
        self.assertTrue(all(float(r["relative_gain"]) == 2 for r in comparison))
        self.assertEqual(len(self.read("requests.csv")), 24)
        self.assertEqual(self.read("summary.csv")[0]["requests"], "6")
        self.assertEqual(
            json.loads((self.out / "manifest.json").read_text())["runs"][4]["name"], "gpu-16"
        )

    def test_cpu_ar_pair(self):
        self.launch("--trace", "--cpu-trace-only", "--trace-ar", "--widths", "8")
        meta = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(meta["widths"], [0, 8])
        self.assertEqual([r["name"] for r in meta["runs"]], ["cpu-0", "cpu-8", "cpu-8", "cpu-0"])

    def test_divergent_outputs(self):
        with patch.dict(os.environ, MISMATCH="1"), self.assertRaises(SystemExit):
            self.launch()
        bad = [r for r in self.read("comparison.csv") if r["valid"] == "False"]
        self.assertEqual({r["task"] for r in bad}, {"ALL", "code"})
        self.assertTrue(all(not r["relative_gain"] for r in bad))

    def test_incomplete_results(self):
        self.launch()
        (self.out / "00-cpu-16" / "results.jsonl").write_text("")
        with self.assertRaises(ValueError):
            report.summarize(self.out)

    def test_trace_replay(self):
        self.launch("--trace", "--widths", "4")
        replay.replay(self.out, 1, [8])
        rows = self.read("cache.csv")
        b = next(r for r in rows if r["group"] == "gpu-4" and r["policy"] == "lru")
        self.assertEqual(float(b["draft_verify_coverage"]), 7 / 8)
        self.assertEqual(int(b["replay_misses"]), 80)
        verify = [r for r in self.read("layers.csv") if r["phase"] == "verify"]
        self.assertEqual(len(verify), 160)
        self.assertTrue(all(float(r["mean_unique"]) == 8 for r in verify))
        with self.assertRaises(ValueError):
            report.summarize(self.out)

    def test_rollback_has_no_replay(self):
        self.launch("--trace", "--rollback", "1")
        replay.replay(self.out, 1, [64])
        self.assertTrue(all(r["replay_misses"] == "0" for r in self.read("cache.csv")))

    def test_incomplete_trace(self):
        self.launch("--trace", "--widths", "4")
        (self.out / "00-gpu-0" / "routes.jsonl").write_text('{"request":0,"round":0}\n')
        with self.assertRaisesRegex(ValueError, "incomplete ar"):
            replay.replay(self.out, 1, [64])

    def test_context_fallback(self):
        with self.assertRaises(ValueError):
            self.launch("--ctx", "20")

    def test_no_hardware_dry_run(self):
        self.launch("--dry-run")
        self.assertTrue((self.out / "requests.json").exists())
        self.assertFalse((self.out / "comparison.csv").exists())

    def test_cpu_draft_k_allows_different_acceptance(self):
        self.launch("--widths", "8", "--draft-k", "2", "4", "2")
        rows = self.read("draft_summary.csv")
        self.assertEqual([r["draft_k"] for r in rows], ["0", "8", "4", "2"])
        self.assertEqual([r["decoded"] for r in rows], ["12"] * 4)
        self.assertEqual(float(rows[-1]["acceptance"]), 0.0)
        self.assertEqual(float(rows[1]["acceptance"]), 1 / 7)
        self.assertTrue(all(r["valid"] == "True" for r in rows))
        command = json.loads((self.out / "00-draft-2/command.json").read_text())
        argv = command["argv"]
        self.assertEqual(argv[argv.index("-ngl") + 1], "0")
        self.assertEqual(command["env"]["CLOVER_DRAFT_K"], "2")
        self.assertEqual(command["env"]["SPEC_SELF_VERIFY_EXPERTS"], "0")
        with patch.object(sys, "argv", ["bench", "report", str(self.out)]):
            bench.main()

    def test_draft_k_is_opt_in(self):
        with patch.dict(os.environ, CLOVER_DRAFT_K="2"):
            self.launch()
        path = self.out / "00-gpu-16/results.jsonl"
        self.assertNotIn("draft_k", json.loads(path.read_text().splitlines()[0]))

    def test_draft_k_requires_isolated_width(self):
        for flags in (["--widths", "4", "8"], ["--trace"], ["--verify-chunks", "1"]):
            with self.assertRaisesRegex(ValueError, "Draft K"):
                self.launch("--draft-k", "4", *flags)

    def test_draft_k_output_drift(self):
        with patch.dict(os.environ, MISMATCH="1"), self.assertRaises(SystemExit):
            self.launch("--draft-k", "2")
        self.assertTrue(all(r["speedup_vs_ar"] == "" for r in self.read("draft_summary.csv")))


class Logic(unittest.TestCase):
    def test_first_diff(self):
        self.assertEqual(report.first_diff([1], [1, 2]), 1)
        self.assertEqual(report.first_diff([1, 2], [1, 4]), 1)
        self.assertIsNone(report.first_diff([1], [1]))

    def test_per_pass_unique(self):
        cache = {}
        self.assertEqual(replay.update(cache, [1, 1, 2, 3], 2, "frequency", set()), 3)
        self.assertEqual(set(cache), {1, 3})
        self.assertEqual(replay.update(cache, [1, 2, 1], 2, "frequency", set()), 1)

    def test_instrumentation(self):
        source = """#include "speculative-self.h"
params.warmup = false;
llama_memory_clear(llama_get_memory(ctx), true);
bool done = emit(pending);
if (common_self_decode(ctx, { pending }, pos)) {}
done = emit(pending);
const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);
"""
        patched = instrument(source)
        self.assertEqual(patched.count("routes.begin();"), 2)
        self.assertEqual(patched.count("routes.end();"), 2)
        self.assertIn("bool done = emit(pending);", patched)
        padded = source.replace("warmup = false", "warmup                    = false")
        self.assertIn("routes.install(params);", instrument(padded))
        with self.assertRaises(ValueError):
            instrument("unknown runner")
