"""Paired multi-layer GGML experiment using a v3 trace for calibration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import subprocess

import allocation
import bench
import report
import stage_patch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def build(args):
    def call(*cmd):
        cmd = list(map(str, cmd))
        print("+", shlex.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)

    root = args.checkout.resolve()
    if not args.plan and root.exists():
        raise FileExistsError("Choose a fresh --checkout to protect local edits")
    call("git", "clone", "--no-hardlinks", args.source.resolve(), root)
    if not args.plan:
        stage_patch.install(root)
    call(
        "cmake",
        "-S",
        root,
        "-B",
        root / "build",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DLLAMA_BUILD_UI=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_BACKEND_DL=OFF",
        "-DGGML_CPU_REPACK=OFF",
    )
    call(
        "cmake",
        "--build",
        root / "build",
        "--parallel",
        args.jobs,
        "--target",
        "llama-speculative-self",
    )
    call(root / "build/bin/llama-speculative-self", "--clover-check")


def calibrate(root, width, layer, count):
    trace, _, test, meta = allocation.observations(root, width, [layer], count)
    return allocation.ranking(trace[layer]), test, meta


def multi_configs(args, trace):
    raw = subprocess.check_output([str(args.runner), "--clover-layout", str(args.model)], text=True)
    layout = json.loads(raw)
    if any(str(il) not in layout for il in trace):
        raise ValueError("Selected down projection missing from GGUF layout")
    sizes = {il: layout[str(il)] for il in trace}
    plan = allocation.allocate(trace, sizes, args.cache_mib * 2**20)
    if args.budget > min(plan.tuned.values()):
        raise ValueError("Prefetch budget exceeds the smallest tuned layer cache")
    ranking = {il: allocation.ranking(events) for il, events in trace.items()}
    configs = {}
    for name, slots in [
        ("uniform", plan.uniform),
        ("demand", plan.tuned),
        ("prefetch", plan.tuned),
    ]:
        rows = [
            dict(
                layer=il,
                slots=n,
                bytes_per_expert=sizes[il],
                ranking=ranking[il] if name == "prefetch" else {},
            )
            for il, n in slots.items()
        ]
        configs[name] = dict(
            layers=rows, cache_bytes=plan.limit, budget=args.budget if name == "prefetch" else 0
        )
    return configs, plan


def launch(args):
    if args.layers:
        layers = allocation.selected_layers(args.layers)
        if not args.cache_mib or args.cache_mib <= 0 or args.budget < 1:
            raise ValueError("Use positive --cache-mib and positive --budget per layer")
        if args.slots is not None:
            raise ValueError("--layers uses --cache-mib instead of --slots")
    else:
        if args.cache_mib is not None:
            raise ValueError("Select --layers for a global cache budget")
        args.layer = 0 if args.layer is None else args.layer
        args.slots = 64 if args.slots is None else args.slots
        if not (0 <= args.layer < 40 and 8 <= args.slots <= 256 and 0 < args.budget <= args.slots):
            raise ValueError(
                "Use a Clover layer 0..39, 8..256 slots and a positive budget <= slots"
            )
        layers = [args.layer]
    if args.repeats < 1 or args.warmup < 0 or args.calibration < 1:
        raise ValueError("Invalid repetition, warmup or calibration count")
    args.runner = (args.checkout / "build/bin/llama-speculative-self").resolve(strict=True)
    args.trace = False
    args.rollback = 0
    args.requests = args.routes / "requests.json"
    events, _, test, trace = allocation.observations(
        args.routes, args.width, layers, args.calibration
    )
    meta = bench.metadata(args, args.runner)
    if trace["model_sha256"] != meta["model_sha256"] or trace["commit"] != meta["commit"]:
        raise ValueError("Use the same GGUF and dllm.cpp commit as the trace")
    if args.smoke:
        test = test[:3]
        for r in test:
            r["request"]["max_tokens"] = min(32, r["request"]["max_tokens"])
    for r in test:
        if len(r["tokens"]) + r["request"]["max_tokens"] + args.width - 2 > args.ctx:
            raise ValueError("Increase --ctx to avoid AR fallback near the context boundary")
    warm = [dict(test[i % len(test)], dataset_index=-i - 1) for i in range(args.warmup)]
    if args.layers:
        configs, plan = multi_configs(args, events)
        meta["cache_bytes"] = plan.limit
        meta["allocation"] = list(plan.rows())
    else:
        ranking = allocation.ranking(events[args.layer])
        configs = {
            name: dict(layer=args.layer, slots=args.slots, budget=budget, ranking=ranking)
            for name, budget in (("demand", 0), ("prefetch", args.budget))
        }
    args.out.mkdir(parents=True)
    write(args.out / "requests.json", warm + test)
    if args.layers:
        report.write_csv(args.out / "allocation.csv", meta["allocation"])
    for name, config in configs.items():
        write(args.out / f"{name}.json", config)
    names = ["cpu", *configs]
    if args.with_ar:
        names.append("ar")
    runs = []
    for rep in range(1 if args.smoke else args.repeats):
        shift = rep % len(names)
        for name in names[shift:] + names[:shift]:
            width = 0 if name == "ar" else args.width
            runs.append(dict(rep=rep, name=name, width=width, folder=f"{rep:02}-{name}"))
    meta.update(
        runs=runs,
        layer=args.layer,
        slots=args.slots,
        budget=args.budget,
        calibration=args.calibration,
        trace_source=str(args.routes.resolve()),
    )
    write(args.out / "manifest.json", meta)
    for run in runs:
        policy = "demand" if run["name"] == "ar" else run["name"]
        cfg = None if policy == "cpu" else args.out / (policy + ".json")
        bench.execute(args, args.out / run["folder"], run["width"], True, stage_config=cfg)
    summarize(args.out)


def validate(record, name, slots, data):
    if name == "cpu":
        if data is not None:
            raise ValueError("Unexpected staging in CPU baseline")
        return {}
    lengths = record["accepted_lengths"]
    if name == "ar":
        expected = len(record["tokens"]) - 1
    else:
        expected = 2 * len(lengths) + sum(n + 1 < record["width"] for n in lengths)
    if not expected and data is None:
        return {}
    if not data or data["calls"] != expected or data["tiles"] < expected:
        raise ValueError(
            f"{name}: down projection coverage mismatch, expected {expected}. Check CPU placement and repacking."
        )
    if name != "prefetch" and data["issued"]:
        raise ValueError("Unexpected prefetch in demand-only group")
    outcomes = [data[f"prefetch_{k}"] for k in ("ready", "pending", "unused")]
    if min(outcomes) < 0 or sum(outcomes) != data["issued"]:
        raise ValueError("Inconsistent prefetch outcomes")
    size = data["bytes_per_expert"]
    if (
        size <= 0
        or size * slots != data["weight_cache_bytes"]
        or data["weight_bytes"] != size * (data["demand"] + data["issued"])
    ):
        raise ValueError("Inconsistent cache size or transferred weight bytes")
    return data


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
        rows[il] = row
    if sum(r["weight_cache_bytes"] for r in rows.values()) > meta["cache_bytes"]:
        raise ValueError("Global expert cache budget exceeded")
    return rows


def summarize(root):
    meta = read(root / "manifest.json")
    requests = read(root / "requests.json")
    raw, details, by_layer = {}, [], []
    totals = defaultdict(lambda: defaultdict(float))
    for run in meta["runs"]:
        name = run["name"]
        for d in report.results(root, run, requests, 0):
            stats = layer_results(meta, d, name)
            idx = d["dataset_index"]
            key = run["rep"], idx
            raw[name, key] = (d["tokens"], d["accepted_lengths"])
            decoded = len(d["tokens"]) - 1
            elapsed = d["times"][-1] - d["times"][0]
            row = dict(group=name, rep=run["rep"], index=idx, decoded=decoded, decode_s=elapsed)
            for il, stat in stats.items():
                if stat:
                    by_layer.append(dict(group=name, rep=run["rep"], index=idx, layer=il, **stat))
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
    report.write_csv(root / "stage_requests.csv", details)
    report.write_csv(root / "stage_summary.csv", write_rows)
    if by_layer:
        report.write_csv(root / "stage_layers.csv", by_layer)
    comparisons = []
    keys = [key for name, key in raw if name == "cpu"]
    pairs = [("cpu", "demand"), ("demand", "prefetch")]
    if "uniform" in totals:
        pairs.append(("uniform", "demand"))
    if "ar" in totals:
        pairs.append(("ar", "demand"))
    for base, candidate in pairs:
        # AR has no accepted-length sequence. Only compare its emitted tokens.
        fields = 1 if base == "ar" else 2
        mismatch = [k for k in keys if raw[base, k][:fields] != raw[candidate, k][:fields]]
        a, b = totals[base], totals[candidate]
        valid = bool(
            not mismatch
            and a["seconds"]
            and b["seconds"]
            and b["calls"]
            and (candidate != "prefetch" or b["issued"])
        )
        comparisons.append(
            dict(
                base=base,
                candidate=candidate,
                valid=valid,
                mismatches=len(mismatch),
                first_difference=mismatch[0] if mismatch else None,
                speedup=a["seconds"] / b["seconds"] if valid else None,
                weight_byte_ratio=(
                    report.ratio(b["weight_bytes"], a["weight_bytes"]) if valid else None
                ),
            )
        )
    report.write_csv(root / "stage_comparison.csv", comparisons)
    print((root / "stage_comparison.csv").read_text(encoding="utf-8"))
    if not all(r["valid"] for r in comparisons):
        raise SystemExit(
            "Unmatched generation or inactive strategy. Inspect stage_summary.csv and runner logs."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", type=Path, default=Path("build-clover/trace"))
    b.add_argument("--checkout", type=Path, default=Path("build-clover/stage"))
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--plan", action="store_true")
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
    r.add_argument("--slots", type=int)
    r.add_argument("--budget", type=int, default=2)
    r.add_argument("--width", type=int, default=8)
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
