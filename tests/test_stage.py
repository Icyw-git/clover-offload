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

from clover_offload.runtime import bench
from clover_offload.runtime import stage
from clover_offload.runtime import stage_patch
from test_bench import fake_runner


def runner(command, env, **kwargs):
    status = fake_runner(command, env, **kwargs)
    if "CLOVER_STAGE_CONFIG" in env:
        cfg = stage.read(Path(env["CLOVER_STAGE_CONFIG"]))
        path = Path(env["SPEC_SELF_RESULTS"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for d in rows:
            d["committed_prefix"] = d["prompt_tokens"] + 2
            issued = int(cfg["budget"] > 0)
            stat = dict(
                phases=(
                    dict(draft=1, verify=1, replay=1, ar=0)
                    if d["width"]
                    else dict(draft=0, verify=0, replay=0, ar=2)
                ),
                calls=3 if d["width"] else 2,
                tiles=3 if d["width"] else 2,
                distinct=24,
                demand=10 - issued,
                issued=issued,
                prefetch_ready=issued,
                prefetch_pending=0,
                prefetch_first_ready=issued,
                prefetch_first_pending=0,
                prefetch_unused=0,
                slot_wait_us=100,
                drain_us=2,
                weight_bytes=1000,
                bytes_per_expert=100,
            )
            if "draft_k" in d:
                k, w, rounds = d["draft_k"], d["width"], d["rounds"]
                work = d["verification"]
                ar = 0 if w else 2
                stat.update(
                    phases=dict(draft=rounds, verify=rounds, replay=rounds, ar=ar),
                    calls=3 * rounds + ar,
                    tiles=3 * rounds + ar,
                    draft_routes=k * w * rounds,
                    target_routes=8 * (work["rows"] + work["replay_rows"] + ar),
                    phase_loads=(
                        dict(draft=4, verify=5, replay=1, ar=0)
                        if w
                        else dict(draft=0, verify=0, replay=0, ar=10)
                    ),
                )
            if "layers" in cfg:
                d["stage"] = {}
                for row in cfg["layers"]:
                    size = row["bytes_per_expert"]
                    d["stage"][str(row["layer"])] = dict(
                        stat,
                        bytes_per_expert=size,
                        weight_cache_bytes=size * row["slots"],
                        weight_bytes=size * 10,
                    )
                    if "file" in cfg:
                        hits = 3 if cfg["dram_bytes"] >= size else 0
                        reads = 10 - hits
                        d["stage"][str(row["layer"])].update(
                            file_bytes=reads * size,
                            file_reads=reads,
                            file_experts=reads,
                            dram_hits=hits,
                            read_us=50,
                        )
                if cfg.get("measure_rounds"):
                    chosen = 4 if "width_profile" in cfg else d["width"]
                    total = sum(layer["bytes_per_expert"] for layer in cfg["layers"])
                    d["drafted"] = chosen - 1
                    chunk = 2 if "chunk_profile" in cfg else int(env.get("CLOVER_VERIFY_CHUNK", 0))
                    if "chunk_profile" in cfg or "CLOVER_VERIFY_CHUNK" in env:
                        # One accepted proposal. With chunk=2 no replay is necessary.
                        replay = int(chunk == 0)
                        passes = 2 if chunk == 1 else 1
                        d["verification"] = dict(
                            chunk=-1 if "chunk_profile" in cfg else chunk,
                            calls=passes,
                            rows=chosen if replay else 2,
                            replay_rows=2 * replay,
                            trimmed_rows=0,
                        )
                        for layer in d["stage"].values():
                            layer["phases"].update(verify=passes, replay=replay)
                            layer["calls"] = layer["tiles"] = 1 + passes + replay
                    d["stage_rounds"] = [
                        dict(
                            width=chosen,
                            chunk=chunk,
                            elapsed_us=1000 * chosen - (500 if chunk == 2 else 0),
                            access_bytes=24 * total,
                            device_bytes=10 * total,
                            file_bytes=sum(layer["file_bytes"] for layer in d["stage"].values()),
                            wait_us=100 * len(cfg["layers"]),
                            read_us=50 * len(cfg["layers"]),
                        )
                    ]
            else:
                d["stage"] = dict(stat, weight_cache_bytes=100 * cfg["slots"])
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

    def test_prefetch_pair_uses_identical_resources(self):
        self.multi("--dram-mib", "1", "--compare-prefetch")
        full = stage.read(self.out / "prefetch.json")
        first = stage.read(self.out / "first-tile.json")
        # All positions of this mock route are identical, so even the rankings match.
        self.assertEqual(first, full)
        with (self.out / "stage_comparison.csv").open() as f:
            pairs = {(r["base"], r["candidate"]) for r in csv.DictReader(f)}
        self.assertIn(("prefetch", "first-tile"), pairs)
        self.assertIn(("demand", "first-tile"), pairs)
        with (self.out / "stage_summary.csv").open() as f:
            rows = {r["group"]: r for r in csv.DictReader(f)}
        self.assertEqual(float(rows["first-tile"]["first_ready_fraction"]), 1.0)
        self.assertEqual(float(rows["prefetch"]["first_use_fraction"]), 1.0)
        self.assertEqual(rows["demand"]["first_use_fraction"], "")

    def test_first_tile_counters_are_subsets(self):
        self.launch("--compare-prefetch")
        self.change("first-tile", lambda d: d["stage"].update(prefetch_first_pending=1))
        with self.assertRaisesRegex(ValueError, "first-tile"):
            stage.summarize(self.out)

    def multi(self, *args):
        layout = json.dumps(
            {
                "0": {"bytes_per_expert": 32768, "offset": 4096},
                "6": {"bytes_per_expert": 65536, "offset": 9000000},
            }
        )
        with patch.object(subprocess, "check_output", return_value=layout):
            self.launch("--layers", "6", "0", "--cache-mib", "2", "--with-ar", *args)

    def test_draft_k_mixed_strides(self):
        self.multi("--draft-k", "2", "4", "--dram-mib", "1", "--budget", "0")
        meta = stage.read(self.out / "manifest.json")
        self.assertEqual({r["policy"] for r in meta["runs"]}, {"demand"})
        self.assertEqual(stage.read(self.out / "demand.json")["budget"], 0)
        for run in meta["runs"]:
            cmd = stage.read(self.out / run["folder"] / "command.json")
            self.assertEqual(cmd["argv"][cmd["argv"].index("-ngl") + 1], "99")
            self.assertEqual(int(cmd["env"]["CLOVER_DRAFT_K"]), run["draft_k"])
        with (self.out / "draft_summary.csv").open() as f:
            rows = {int(r["draft_k"]): r for r in csv.DictReader(f)}
        self.assertEqual(set(rows), {0, 2, 4, 8})
        stride = 32768 + 65536
        self.assertEqual(float(rows[2]["weight_bytes_per_token"]), 5 * stride)
        self.assertEqual(float(rows[2]["draft_bytes_per_token"]), 2 * stride)
        self.assertEqual(float(rows[0]["ar_bytes_per_token"]), 5 * stride)
        self.assertEqual(float(rows[8]["file_bytes_per_token"]), 3.5 * stride)
        self.assertEqual(float(rows[2]["acceptance"]), 0)
        self.assertEqual(rows[2]["valid"], "True")

    def test_draft_k_reject_wrong_routed_shape(self):
        self.launch("--draft-k", "4")
        self.change("draft-4", lambda row: row["stage"].update(target_routes=12))
        with self.assertRaisesRegex(ValueError, "Routed tensor"):
            stage.summarize(self.out)

    def test_draft_k_reject_inconsistent_loads(self):
        self.launch("--draft-k", "4")
        self.change("draft-4", lambda row: row["stage"]["phase_loads"].update(verify=0))
        with self.assertRaisesRegex(ValueError, "per-phase"):
            stage.summarize(self.out)

    def test_adaptive_on_identical_placements(self):
        self.multi("--dram-mib", "1", "--compare-widths", "4", "8", "16", "32")
        fixed = stage.read(self.out / "fixed.json")
        adaptive = stage.read(self.out / "adaptive.json")
        self.assertEqual([c["width"] for c in adaptive.pop("width_profile")], [4, 8, 16, 32])
        self.assertEqual(fixed, adaptive)
        self.assertEqual(fixed["budget"], 0)
        for folder, expected in ((self.out / "calibration", {0, 1}), (self.out, {2, 3})):
            ids = {r["dataset_index"] for r in stage.read(folder / "requests.json")}
            self.assertEqual({i for i in ids if i >= 0}, expected)
        with (self.out / "width_decisions.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 10)
        self.assertEqual({r["width"] for r in records if r["group"] == "adaptive"}, {"4"})
        with (self.out / "stage_comparison.csv").open() as f:
            pairs = list(csv.DictReader(f))
        self.assertEqual(len(pairs), 5)
        self.assertTrue(all(r["candidate"] == "adaptive" for r in pairs))
        self.change("adaptive", lambda d: d.update(tokens=[7, 8, 0]))
        with self.assertRaises(SystemExit):
            stage.summarize(self.out)

    def test_staged_verifier_candidates(self):
        self.multi("--dram-mib", "1", "--compare-chunks", "1", "2")
        meta = stage.read(self.out / "manifest.json")
        self.assertEqual(meta["calibrated_chunk"], 2)
        self.assertEqual(meta["chunk_profile"]["prior"], [0, 1, 0, 0])
        self.assertEqual(
            {r["name"] for r in meta["runs"]}, {"ar", "fixed-0", "fixed-1", "fixed-2", "adaptive"}
        )
        fixed = stage.read(self.out / "fixed.json")
        dynamic = stage.read(self.out / "adaptive.json")
        self.assertEqual(dynamic.pop("chunk_profile"), meta["chunk_profile"])
        self.assertEqual(dynamic, fixed)
        for run in meta["runs"]:
            cmd = stage.read(self.out / run["folder"] / "command.json")
            self.assertEqual(cmd["argv"][cmd["argv"].index("-ngl") + 1], "99")
            self.assertIn("--cpu-moe", cmd["argv"])
        with (self.out / "chunk_summary.csv").open() as f:
            summary = next(csv.DictReader(f))
        self.assertEqual(summary["calibrated_fixed"], "fixed-2")
        self.assertEqual(summary["adaptive_rounds"], "2")
        self.assertEqual(summary["chunk_changes"], "0")
        self.change("fixed-1", lambda row: row["stage_rounds"][0].update(chunk=2))
        with self.assertRaisesRegex(ValueError, "verifier decision"):
            stage.summarize(self.out)

    def test_staged_chunk_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "smaller than"):
            self.multi("--dram-mib", "1", "--compare-chunks", "4")
        with self.assertRaisesRegex(ValueError, "Chunk study"):
            self.launch("--compare-chunks", "1")

    def test_reject_wrong_decision(self):
        self.multi("--dram-mib", "1", "--compare-widths", "4", "8")

        def alter(d):
            d["stage_rounds"][0]["width"] = 8
            d["drafted"] = 7

        self.change("adaptive", alter)
        with self.assertRaisesRegex(ValueError, "Unexpected decision"):
            stage.summarize(self.out)

    def test_round_counters_are_cross_checked(self):
        self.multi("--dram-mib", "1", "--compare-widths", "4", "8")
        self.change("fixed-4", lambda d: d["stage_rounds"][0].update(file_bytes=1))
        with self.assertRaisesRegex(ValueError, "totals differ"):
            stage.summarize(self.out)

    def test_multi_budget_and_pairs(self):
        self.multi()
        meta = stage.read(self.out / "manifest.json")
        self.assertEqual([r["layer"] for r in meta["allocation"]], [0, 6])
        for policy in ("uniform", "tuned"):
            used = sum(r[policy + "_cache_bytes"] for r in meta["allocation"])
            self.assertLessEqual(used, 2**21)
        with (self.out / "stage_layers.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2 * 2 * 4)
        with (self.out / "stage_comparison.csv").open() as f:
            self.assertIn(
                ("uniform", "demand"), [(r["base"], r["candidate"]) for r in csv.DictReader(f)]
            )
        with (self.out / "stage_summary.csv").open() as f:
            totals = {r["group"]: r for r in csv.DictReader(f)}
        self.assertEqual(float(totals["demand"]["weight_bytes"]), 2 * 10 * (32768 + 65536))
        self.assertEqual(float(totals["prefetch"]["issued"]), 4)
        self.assertEqual(float(totals["ar"]["calls"]), 8)

    def test_file_tiers(self):
        self.multi("--dram-mib", "1", "--read-kib", "256")
        cfg = stage.read(self.out / "demand.json")
        self.assertEqual(cfg["dram_bytes"], 2**20)
        control = stage.read(self.out / "mapped.json")
        self.assertNotIn("file", control)
        self.assertEqual(cfg["layers"], control["layers"])
        self.assertEqual(cfg["layers"][1]["offset"], 9000000)
        with (self.out / "stage_summary.csv").open() as f:
            rows = {r["group"]: r for r in csv.DictReader(f)}
        self.assertEqual(float(rows["ar"]["dram_hit_rate"]), 0.3)
        self.assertEqual(float(rows["demand"]["file_bytes"]), 2 * 7 * (32768 + 65536))
        self.change("demand", lambda d: d["stage"]["0"].update(file_reads=0))
        with self.assertRaisesRegex(ValueError, "accounting"):
            stage.summarize(self.out)

    def test_mapped_traffic_mismatch(self):
        self.multi("--dram-mib", "1")
        self.change("mapped", lambda d: d["stage"]["0"].update(demand=11, weight_bytes=11 * 32768))
        with self.assertRaises(SystemExit):
            stage.summarize(self.out)
        with (self.out / "stage_comparison.csv").open() as f:
            pair = next(r for r in csv.DictReader(f) if r["base"] == "mapped")
        self.assertEqual(pair["load_mismatches"], "1")
        self.assertEqual(pair["speedup"], "")

    def test_zero_host_cache(self):
        self.multi("--dram-mib", "0", "--read-kib", "0")
        self.change("prefetch", lambda d: d["stage"]["6"].update(file_reads=9))
        with self.assertRaisesRegex(ValueError, "accounting"):
            stage.summarize(self.out)

    def test_multi_coverage(self):
        self.multi()
        self.change("uniform", lambda d: d["stage"].pop("6"))
        with self.assertRaisesRegex(ValueError, "layer coverage"):
            stage.summarize(self.out)

    def test_multi_stride_mismatch(self):
        self.multi()

        def modify(d):
            row = d["stage"]["6"]
            for key in ("bytes_per_expert", "weight_cache_bytes", "weight_bytes"):
                row[key] *= 2

        self.change("prefetch", modify)
        with self.assertRaisesRegex(ValueError, "stride"):
            stage.summarize(self.out)

    def test_multi_limit(self):
        self.multi()
        meta = stage.read(self.out / "manifest.json")
        meta["cache_bytes"] = 1
        stage.write(self.out / "manifest.json", meta)
        with self.assertRaisesRegex(ValueError, "Global"):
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


class Phases(unittest.TestCase):
    def setUp(self):
        self.record = dict(
            prompt_tokens=10, accepted_lengths=[1], width=4, tokens=[1, 2, 3], committed_prefix=12
        )
        self.data = dict(
            calls=3,
            tiles=3,
            phases=dict(draft=1, verify=1, replay=1, ar=0),
            issued=0,
            prefetch_ready=0,
            prefetch_pending=0,
            prefetch_unused=0,
            demand=8,
            weight_bytes=800,
            bytes_per_expert=100,
            weight_cache_bytes=800,
        )

    def validate(self):
        return stage.validate(self.record, "demand", 8, self.data)

    def test_same_total_wrong_phase(self):
        self.data["phases"].update(draft=2, verify=0)
        with self.assertRaisesRegex(ValueError, "phase mismatch"):
            self.validate()

    def test_trim_then_ar_tail(self):
        self.record.update(rollback=True, tokens=[1, 2, 3, 4], committed_prefix=13)
        self.data["phases"].update(ar=1, replay=0)
        self.validate()

    def test_full_acceptance_at_output_limit(self):
        self.record.update(accepted_lengths=[3], committed_prefix=14)
        self.data.update(calls=2, tiles=2)
        self.data["phases"]["replay"] = 0
        self.validate()
        self.record["committed_prefix"] = 12
        with self.assertRaisesRegex(ValueError, "KV prefix"):
            self.validate()

    def test_invalid_accept_count(self):
        self.record["accepted_lengths"] = [4]
        with self.assertRaisesRegex(ValueError, "accepted prefix"):
            self.validate()

    def test_v7_log(self):
        self.record.pop("committed_prefix")
        self.data.pop("phases")
        self.validate()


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
bool done = emit(pending);
if (common_self_decode(ctx, { pending }, pos)) {}
done = emit(pending);
const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);
drafted += width - 1;
{ "accepted_lengths",    accepted_lengths },
"""
        code = stage_patch.patch_runner(source)
        self.assertEqual(code.count("begin_round"), 2)
        self.assertIn("finish_request()", code)
        self.assertIn("step_opt, &penalties", code)
        self.assertIn("drafted += step_opt.width", code)
        self.assertIn("end_step(step_opt.width, n)", code)
        self.assertIn("params.no_op_offload = true;", code)
        self.assertIn("params.no_extra_bufts = true;", code)
        self.assertIn("--clover-check", code)
        self.assertIn("--clover-layout", code)
        with self.assertRaises(ValueError):
            stage_patch.patch_runner(code)
