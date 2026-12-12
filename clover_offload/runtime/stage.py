"""Paired multi-layer GGML experiment using a v3 trace for calibration."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from clover_offload.models import allocation
from clover_offload.runtime import bench
from clover_offload.studies import chunk_study
from clover_offload.studies import draft_study
from clover_offload.studies import report
from clover_offload.runtime import stage_patch
from clover_offload.studies import width_study


PREFETCH_GROUPS = ("prefetch", "first-tile")
FIRST_COUNTERS = ("prefetch_first_ready", "prefetch_first_pending")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _runner_binary(root):
    plain = root / "build/bin/llama-speculative-self"
    if os.name == "nt":
        exe = plain.with_suffix(".exe")
        if exe.exists() or not plain.exists():
            return exe
    return plain


def build(args):
    def call(*cmd):
        cmd = list(map(str, cmd))
        print("+", shlex.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)

    root = args.checkout.resolve()
    if not args.plan and root.exists():
        raise FileExistsError("Choose a fresh --checkout to protect local edits")
    if args.prepare_only:
        print("Exporting changed files and patch from", args.source, "to", root)
        if not args.plan:
            stage_patch.preview(args.source.resolve(), root, args.cpu_control)
        return
    call("git", "clone", "--no-hardlinks", args.source.resolve(), root)
    if not args.plan:
        stage_patch.audit(root, args.cpu_control)
        stage_patch.install(root, args.cpu_control)
    cmake_args = [
        "cmake",
        "-S",
        root,
        "-B",
        root / "build",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=OFF" if args.cpu_control else "-DGGML_CUDA=ON",
        "-DLLAMA_BUILD_UI=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_BACKEND_DL=OFF",
        "-DGGML_CPU_REPACK=OFF",
    ]
    if os.name == "nt":
        if not os.environ.get("CMAKE_GENERATOR") and shutil.which("ninja"):
            cmake_args[1:1] = ["-G", "Ninja"]
        if args.cpu_control and shutil.which("g++"):
            cmake_args.append("-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00")
    call(*cmake_args)
    call(
        "cmake",
        "--build",
        root / "build",
        "--parallel",
        args.jobs,
        "--target",
        "llama-speculative-self",
    )
    binary = _runner_binary(root)
    call(binary, "--clover-control-check")
    if not args.cpu_control:
        call(binary, "--clover-check")


def calibrate(root, width, layer, count):
    trace, _, test, meta = allocation.observations(root, width, [layer], count)
    return allocation.ranking(trace[layer]), test, meta


def multi_configs(args, trace):
    raw = subprocess.check_output([str(args.runner), "--clover-layout", str(args.model)], text=True)
    layout = json.loads(raw)
    if any(str(il) not in layout for il in trace):
        raise ValueError("Selected down projection missing from GGUF layout")
    if any(not isinstance(layout[str(il)], dict) for il in trace):
        raise ValueError("Rebuild the v6 runner to export GGUF offsets")
    sizes = {il: layout[str(il)]["bytes_per_expert"] for il in trace}
    plan = allocation.allocate(trace, sizes, args.cache_mib * 2**20)
    if not args.demand_only and args.budget > min(plan.tuned.values()):
        raise ValueError("Prefetch budget exceeds the smallest tuned layer cache")
    ranking = (
        {} if args.demand_only else {il: allocation.ranking(events) for il, events in trace.items()}
    )
    configs = {}
    policies = (
        {"demand": plan.tuned}
        if args.demand_only
        else {"uniform": plan.uniform, "demand": plan.tuned, "prefetch": plan.tuned}
    )
    for name, slots in policies.items():
        rows = [
            dict(
                layer=il,
                slots=n,
                bytes_per_expert=sizes[il],
                offset=layout[str(il)]["offset"],
                ranking=ranking[il] if name == "prefetch" else {},
            )
            for il, n in slots.items()
        ]
        configs[name] = dict(
            layers=rows, cache_bytes=plan.limit, budget=args.budget if name == "prefetch" else 0
        )
        if args.dram_mib is not None:
            configs[name].update(
                file=str(args.model.resolve()),
                dram_bytes=args.dram_mib * 2**20,
                read_bytes=args.read_kib * 1024,
            )
    if args.dram_mib is not None and not args.demand_only:
        # Same CUDA path and slots as demand, with the original GGML weight buffer.
        configs["mapped"] = dict(
            layers=configs["demand"]["layers"], cache_bytes=plan.limit, budget=0
        )
    return configs, plan


def first_tile_config(prefetch, trace):
    """Keep the existing projection, slot plan, copy budget and storage path."""

    def target(row):
        table = allocation.ranking(trace[row["layer"]], first_tile_slots=row["slots"])
        return dict(row, ranking=table)

    if "layers" in prefetch:
        return dict(prefetch, layers=[target(row) for row in prefetch["layers"]])
    return target(prefetch)


def warmup(rows, count):
    return [dict(rows[i % len(rows)], dataset_index=-i - 1) for i in range(count)]


def calibrate_policy(args, meta, demand, train):
    """Use the real staged runner, identical slot allocation and disjoint requests."""
    root = args.out / "calibration"
    root.mkdir()
    requests = warmup(train, args.warmup) + train
    write(root / "requests.json", requests)
    fixed = dict(demand, measure_rounds=True)
    path = args.out / "fixed.json"
    write(path, fixed)
    calibration = argparse.Namespace(**vars(args))
    calibration.out = root
    limits = {r["dataset_index"]: r["request"]["max_tokens"] for r in train}
    observations = {}
    reference = None
    for value in args.study:
        w = args.width if args.compare_chunks else value
        chunk = value if args.compare_chunks else None
        run = dict(name=f"fixed-{value}", width=w, folder=f"fixed-{value}")
        bench.execute(
            calibration, root / run["folder"], w, True, stage_config=path, verify_chunk=chunk
        )
        tokens, samples = [], []
        for rec in report.results(root, run, requests, 0):
            layers = layer_results(meta, rec, run["name"])
            steps = width_study.verified_rounds(rec, layers, limits[rec["dataset_index"]])
            if args.compare_chunks:
                chunk_study.audit(rec, steps, chunk)
            samples.extend(steps)
            tokens.append((rec["tokens"], rec["accepted_lengths"] if args.compare_chunks else None))
        if reference is not None and tokens != reference:
            raise ValueError(f"Calibration generation changed in {run['name']}")
        reference = tokens
        observations[value] = samples
    if args.compare_chunks:
        meta["calibrated_chunk"] = chunk_study.best_fixed(observations)
        profile = chunk_study.fit(args.width, observations)
        meta["chunk_profile"] = profile
        write(root / "chunk_profile.json", profile)
        return {"fixed": fixed, "adaptive": dict(fixed, chunk_profile=profile)}
    profile = [width_study.fit(w, samples) for w, samples in observations.items()]
    meta["width_profile"] = profile
    report.write_csv(root / "width_profile.csv", profile)
    return {"fixed": fixed, "adaptive": dict(fixed, width_profile=profile)}


def launch(args):
    if args.compare_widths is not None:
        args.compare_widths = sorted(set(args.compare_widths))
        if not args.layers or args.dram_mib is None or len(args.compare_widths) < 2:
            raise ValueError("Width study needs --layers, --dram-mib and two or more widths")

    if args.compare_chunks is not None:
        args.compare_chunks = sorted({0, *args.compare_chunks})
        if not args.layers or args.dram_mib is None or max(args.compare_chunks) >= args.width:
            raise ValueError(
                "Chunk study needs --layers, --dram-mib and chunks smaller than --width"
            )
    args.study = args.compare_widths or args.compare_chunks
    args.demand_only = bool(args.study or args.draft_k)
    if args.dram_mib is not None and (not args.layers or args.dram_mib < 0 or args.read_kib < 0):
        raise ValueError("File staging requires --layers and nonnegative DRAM and read limits")
    if args.layers:
        layers = allocation.selected_layers(args.layers)
        if not args.cache_mib or args.cache_mib <= 0 or (not args.demand_only and args.budget < 1):
            raise ValueError("Use positive --cache-mib and positive --budget per layer")
        if args.slots is not None:
            raise ValueError("--layers uses --cache-mib instead of --slots")
    else:
        if args.cache_mib is not None:
            raise ValueError("Select --layers for a global cache budget")
        args.layer = 0 if args.layer is None else args.layer
        args.slots = 64 if args.slots is None else args.slots
        if not (
            0 <= args.layer < 40
            and 8 <= args.slots <= 256
            and (args.demand_only or 0 < args.budget <= args.slots)
        ):
            raise ValueError(
                "Use a Clover layer 0..39, 8..256 slots and a positive budget <= slots"
            )
        layers = [args.layer]
    if args.repeats < 1 or args.warmup < 0 or args.calibration < 1:
        raise ValueError("Invalid repetition, warmup or calibration count")
    args.runner = _runner_binary(args.checkout).resolve(strict=True)
    args.trace = False
    args.rollback = 0
    args.requests = args.routes / "requests.json"
    events, _, test, trace = allocation.observations(
        args.routes, args.width, layers, args.calibration
    )
    meta = bench.metadata(args, args.runner)
    if trace["model_sha256"] != meta["model_sha256"] or trace["commit"] != meta["commit"]:
        raise ValueError("Use the same GGUF and dllm.cpp commit as the trace")
    train = []
    if args.study:
        train = [r for r in read(args.requests) if 0 <= r["dataset_index"] < args.calibration]
    if args.smoke:
        test = test[:3]
        for r in train + test:
            r["request"]["max_tokens"] = min(32, r["request"]["max_tokens"])
    maximum = max(args.compare_widths or [args.width])
    for r in train + test:
        if len(r["tokens"]) + r["request"]["max_tokens"] + maximum - 2 > args.ctx:
            raise ValueError("Increase --ctx to avoid AR fallback near the context boundary")
    warm = warmup(test, args.warmup)
    if args.layers:
        configs, plan = multi_configs(args, events)
        meta["cache_bytes"] = plan.limit
        meta["allocation"] = list(plan.rows())
        if args.dram_mib is not None:
            meta.update(dram_bytes=args.dram_mib * 2**20, read_bytes=args.read_kib * 1024)
    elif args.draft_k:
        configs = {"demand": dict(layer=args.layer, slots=args.slots, budget=0)}
    else:
        ranking = allocation.ranking(events[args.layer])
        configs = {
            name: dict(layer=args.layer, slots=args.slots, budget=budget, ranking=ranking)
            for name, budget in (("demand", 0), ("prefetch", args.budget))
        }
    if args.compare_prefetch:
        configs["first-tile"] = first_tile_config(configs["prefetch"], events)
    args.out.mkdir(parents=True)
    write(args.out / "requests.json", warm + test)
    if args.layers:
        report.write_csv(args.out / "allocation.csv", meta["allocation"])
    fixed_chunks = {}
    if args.study:
        configs = calibrate_policy(args, meta, configs["demand"], train)
        groups = {
            f"fixed-{v}": (args.width if args.compare_chunks else v, "fixed") for v in args.study
        }
        if args.compare_chunks:
            fixed_chunks = {f"fixed-{v}": v for v in args.study}
        groups["adaptive"] = (maximum, "adaptive")
    elif args.draft_k:
        groups = {}  # draft_study schedules its own paired AR and full-width controls.
    else:
        groups = {"cpu": (args.width, None), **{name: (args.width, name) for name in configs}}
    for name, config in configs.items():
        write(args.out / f"{name}.json", config)
    if args.with_ar and not args.draft_k:
        groups["ar"] = (0, "demand")
        if args.study:
            write(args.out / "demand.json", dict(configs["fixed"], measure_rounds=False))
    names = list(groups)
    runs = []
    repeats = 1 if args.smoke else args.repeats
    for rep in range(repeats):
        if args.draft_k:
            runs.extend(draft_study.schedule(args.width, args.draft_k, rep, staged=True))
            continue
        shift = rep % len(names)
        for name in names[shift:] + names[:shift]:
            width, policy = groups[name]
            runs.append(
                dict(
                    rep=rep,
                    name=name,
                    width=width,
                    policy=policy,
                    folder=f"{rep:02}-{name}",
                    verify_chunk=fixed_chunks.get(name),
                )
            )
    meta.update(
        runs=runs,
        layer=args.layer,
        slots=args.slots,
        budget=0 if args.demand_only else args.budget,
        calibration=args.calibration,
        trace_source=str(args.routes.resolve()),
    )
    if args.draft_k:
        meta.update(draft_k=args.draft_k, repeats=repeats, draft_width=args.width)
    write(args.out / "manifest.json", meta)
    for run in runs:
        policy = run["policy"]
        cfg = args.out / (policy + ".json") if policy else None
        bench.execute(
            args,
            args.out / run["folder"],
            run["width"],
            True,
            stage_config=cfg,
            verify_chunk=run.get("verify_chunk"),
            draft_k=run.get("draft_k"),
        )
    summarize(args.out)


def validate(record, name, slots, data):
    if name == "cpu":
        if data is not None:
            raise ValueError("Unexpected staging in CPU baseline")
        return {}
    phases = report.decode_phases(record, adaptive=name == "adaptive")
    expected = sum(phases.values())
    if "committed_prefix" in record:
        if expected and data and data.get("phases") != phases:
            raise ValueError(f"{name}: decode phase mismatch, expected {phases}")
    if not expected and data is None:
        return {}
    if not data or data["calls"] != expected or data["tiles"] < expected:
        raise ValueError(
            f"{name}: down projection coverage mismatch, expected {expected}. Check CPU placement and repacking."
        )
    if name not in PREFETCH_GROUPS and data["issued"]:
        raise ValueError("Unexpected prefetch in demand-only group")
    outcomes = [data[f"prefetch_{k}"] for k in ("ready", "pending", "unused")]
    if min(outcomes) < 0 or sum(outcomes) != data["issued"]:
        raise ValueError("Inconsistent prefetch outcomes")
    if name == "first-tile" or any(k in data for k in FIRST_COUNTERS):
        for key, total in zip(FIRST_COUNTERS, outcomes):
            if not 0 <= data.get(key, -1) <= total:
                raise ValueError("Inconsistent first-tile prefetch outcomes")
    size = data["bytes_per_expert"]
    if (
        size <= 0
        or size * slots != data["weight_cache_bytes"]
        or data["weight_bytes"] != size * (data["demand"] + data["issued"])
    ):
        raise ValueError("Inconsistent cache size or transferred weight bytes")
    return data


FILE_METRICS = ("dram_hits", "file_experts", "file_reads", "file_bytes", "read_us")


def check_storage(meta, row):
    if not all(k in row for k in FILE_METRICS):
        raise ValueError("Missing file cache counters")
    size = row["bytes_per_expert"]
    hits, loads, reads = row["dram_hits"], row["file_experts"], row["file_reads"]
    per_read = max(1, meta["read_bytes"] // size)
    if (
        min(row[k] for k in FILE_METRICS) < 0
        or hits + loads != row["issued"] + row["demand"]
        or (size > meta["dram_bytes"] and hits)
        or not reads <= loads <= reads * per_read
        or row["file_bytes"] != size * loads
    ):
        raise ValueError("Inconsistent file cache accounting")


def layer_results(meta, record, name):
    data = record.get("stage")
    if name == "cpu" or "allocation" not in meta:
        return {meta["layer"]: validate(record, name, meta["slots"], data)}
    plan = meta["allocation"]
    if not data and len(record["tokens"]) == 1 and not record["accepted_lengths"]:
        return {}
    if not data or set(data) != {str(r["layer"]) for r in plan}:
        raise ValueError(f"{name}: incomplete layer coverage")
    rows = {}
    for cfg in plan:
        il = cfg["layer"]
        slots = cfg["uniform_slots" if name == "uniform" else "tuned_slots"]
        row = validate(record, name, slots, data[str(il)])
        if row["bytes_per_expert"] != cfg["bytes_per_expert"]:
            raise ValueError(f"Layer {il}: mismatched expert stride")
        if "dram_bytes" in meta and name != "mapped":
            check_storage(meta, row)
        elif "file_bytes" in row:
            raise ValueError("Unexpected file reads in a memory-only arm")
        rows[il] = row
    if sum(r["weight_cache_bytes"] for r in rows.values()) > meta["cache_bytes"]:
        raise ValueError("Global expert cache budget exceeded")
    return rows


def summarize(root):
    meta = read(root / "manifest.json")
    if meta.get("draft_k"):
        return draft_study.summarize(root, layer_results)
    requests = read(root / "requests.json")
    raw, details, by_layer = {}, [], []
    profile = meta.get("width_profile")
    chunks = meta.get("chunk_profile")
    study = "chunk" if chunks else "width" if profile else None
    limits = {r["dataset_index"]: r["request"]["max_tokens"] for r in requests} if study else {}
    decisions = []
    load_counts = {}
    file_metrics = FILE_METRICS if "dram_bytes" in meta else ()
    first_metrics = FIRST_COUNTERS if any(r["name"] == "first-tile" for r in meta["runs"]) else ()
    totals = defaultdict(lambda: defaultdict(float))
    for run in meta["runs"]:
        name = run["name"]
        for d in report.results(root, run, requests, 0):
            stats = layer_results(meta, d, name)
            idx = d["dataset_index"]
            key = run["rep"], idx
            raw[name, key] = (d["tokens"], d["accepted_lengths"])
            if study and name != "ar":
                steps = width_study.verified_rounds(
                    d, stats, limits[idx], profile if name == "adaptive" else None
                )
                if chunks:
                    chunk_study.audit(
                        d, steps, run["verify_chunk"], chunks if name == "adaptive" else None
                    )
                for rnd, step in enumerate(steps):
                    decisions.append(dict(group=name, rep=run["rep"], index=idx, round=rnd, **step))
            if name in ("mapped", "demand"):
                load_counts[name, key] = {il: stat["demand"] for il, stat in stats.items() if stat}
            decoded = len(d["tokens"]) - 1
            elapsed = d["times"][-1] - d["times"][0]
            row = dict(group=name, rep=run["rep"], index=idx, decoded=decoded, decode_s=elapsed)
            for il, stat in stats.items():
                if stat:
                    metrics = dict.fromkeys(file_metrics)
                    metrics.update(stat)
                    by_layer.append(
                        dict(group=name, rep=run["rep"], index=idx, layer=il, **metrics)
                    )
            for col in (
                "calls",
                "tiles",
                "distinct",
                "demand",
                "issued",
                "prefetch_ready",
                "prefetch_pending",
                "prefetch_unused",
                "weight_bytes",
                "slot_wait_us",
                "drain_us",
                *first_metrics,
                *file_metrics,
            ):
                row[col] = sum(stat.get(col, 0) for stat in stats.values())
                totals[name][col] += row[col]
            totals[name]["tokens"] += decoded
            totals[name]["seconds"] += elapsed
            details.append(row)
    write_rows = []
    for name, counts in totals.items():
        write_rows.append(
            dict(
                group=name,
                **counts,
                tok_s=report.ratio(counts["tokens"], counts["seconds"]),
                timely_fraction=report.ratio(counts["prefetch_ready"], counts["issued"]),
                bytes_per_token=(
                    report.ratio(counts["weight_bytes"], counts["tokens"])
                    if name != "cpu"
                    else None
                ),
            )
        )
        if first_metrics:
            write_rows[-1].update(
                first_ready_fraction=report.ratio(counts["prefetch_first_ready"], counts["issued"]),
                first_use_fraction=report.ratio(
                    counts["prefetch_first_ready"] + counts["prefetch_first_pending"],
                    counts["issued"],
                ),
            )
        if file_metrics:
            write_rows[-1].update(
                dram_hit_rate=report.ratio(
                    counts["dram_hits"], counts["file_experts"] + counts["dram_hits"]
                ),
                file_bytes_per_token=(
                    report.ratio(counts["file_bytes"], counts["tokens"])
                    if name not in ("cpu", "mapped")
                    else None
                ),
            )
    report.write_csv(root / "stage_requests.csv", details)
    report.write_csv(root / "stage_summary.csv", write_rows)
    if by_layer:
        report.write_csv(root / "stage_layers.csv", by_layer)
    comparisons = []
    keys = [key for name, key in raw if name == "cpu"]
    pairs = [("cpu", "demand"), ("demand", "prefetch")]
    if "first-tile" in totals:
        pairs.extend([("demand", "first-tile"), ("prefetch", "first-tile")])
    if "uniform" in totals:
        pairs.append(("uniform", "demand"))
    if "mapped" in totals:
        pairs.append(("mapped", "demand"))
    if "ar" in totals:
        pairs.append(("ar", "demand"))
    if study:
        keys = [key for name, key in raw if name == "adaptive"]
        pairs = [(name, "adaptive") for name in totals if name != "adaptive"]
        if decisions:
            report.write_csv(root / f"{study}_decisions.csv", decisions)
    for base, candidate in pairs:
        # AR has no accepted-length sequence. Only compare its emitted tokens.
        fields = 1 if profile or base == "ar" else 2
        mismatch = [k for k in keys if raw[base, k][:fields] != raw[candidate, k][:fields]]
        a, b = totals[base], totals[candidate]
        load_mismatches = (
            sum(load_counts[base, k] != load_counts[candidate, k] for k in keys)
            if base == "mapped"
            else 0
        )
        valid = bool(
            not mismatch
            and not load_mismatches
            and a["seconds"]
            and b["seconds"]
            and b["calls"]
            and (candidate not in PREFETCH_GROUPS or b["issued"])
            and (base not in PREFETCH_GROUPS or a["issued"])
        )
        comparisons.append(
            dict(
                base=base,
                candidate=candidate,
                valid=valid,
                mismatches=len(mismatch),
                load_mismatches=load_mismatches,
                first_difference=mismatch[0] if mismatch else None,
                speedup=a["seconds"] / b["seconds"] if valid else None,
                weight_byte_ratio=(
                    report.ratio(b["weight_bytes"], a["weight_bytes"]) if valid else None
                ),
            )
        )
    report.write_csv(root / "stage_comparison.csv", comparisons)
    if study:
        summary = width_study.summary(comparisons, decisions, study)
        if chunks:
            ref = f"fixed-{meta['calibrated_chunk']}"
            ratio = next(row["speedup"] for row in comparisons if row["base"] == ref)
            summary.update(calibrated_fixed=ref, speedup_vs_calibrated=ratio)
        report.write_csv(root / f"{study}_summary.csv", [summary])
    print((root / "stage_comparison.csv").read_text(encoding="utf-8"))
    if not all(r["valid"] for r in comparisons):
        raise SystemExit(
            "Unmatched generation or inactive strategy. Inspect stage_summary.csv and runner logs."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser(
        "audit", help="Check all patch locations on the upstream Git commit without compiling"
    )
    a.add_argument("--source", type=Path, default=Path("build-clover/trace"))
    a.set_defaults(func=lambda args: stage_patch.audit(args.source))
    b = sub.add_parser("build")
    b.add_argument("--source", type=Path, default=Path("build-clover/trace"))
    b.add_argument("--checkout", type=Path, default=Path("build-clover/stage"))
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--plan", action="store_true")
    b.add_argument(
        "--cpu-control",
        action="store_true",
        help="Only patch the block lifecycle and build with GGML_CUDA=OFF",
    )
    b.add_argument(
        "--prepare-only",
        action="store_true",
        help="Export just the modified files and a patch without CMake or CUDA",
    )
    b.set_defaults(func=build)
    r = sub.add_parser("run")
    r.add_argument("--routes", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--checkout", type=Path, default=Path("build-clover/stage"))
    r.add_argument("--model", type=Path, default=Path("models/Clover-35B-A3B-Preview-Q4_0.gguf"))
    group = r.add_mutually_exclusive_group()
    group.add_argument("--layer", type=int)
    group.add_argument("--layers", nargs="+", help="Layer indices or all")
    r.add_argument("--cache-mib", type=int, help="Global expert payload budget for --layers")
    r.add_argument(
        "--dram-mib", type=int, help="Read from GGUF with a global DRAM cache. Zero bypasses DRAM."
    )
    r.add_argument(
        "--read-kib",
        type=int,
        default=4096,
        help="Max contiguous read, rounded down to whole experts. Zero disables merging.",
    )
    r.add_argument("--slots", type=int)
    r.add_argument("--budget", type=int, default=2)
    r.add_argument("--width", type=int, choices=range(2, 33), metavar="W", default=8)
    policies = r.add_mutually_exclusive_group()
    draft_study.add_option(policies)
    policies.add_argument(
        "--compare-prefetch",
        action="store_true",
        help="Compare draft predictions targeting full verification and its first tile",
    )
    policies.add_argument(
        "--compare-chunks",
        type=int,
        nargs="+",
        choices=range(1, 32),
        metavar="C",
        help="Calibrate verifier chunks at fixed draft width. Includes full verification.",
    )
    policies.add_argument(
        "--compare-widths",
        type=int,
        nargs="+",
        choices=range(2, 33),
        metavar="W",
        help="Calibrate and time fixed and adaptive widths on demand-only staged weights",
    )
    r.add_argument("--calibration", type=int, default=6)
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--ctx", type=int, default=4096)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--with-ar", action="store_true", help="Add matched per-token demand staging")
    r.set_defaults(func=launch)
    s = sub.add_parser("report")
    s.add_argument("root", type=Path)
    s.set_defaults(func=lambda a: summarize(a.root))
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
