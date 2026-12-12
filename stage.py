"""Paired single-layer GGML experiment using a v3 trace for calibration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import subprocess

import bench
from offload import DraftPredictor
import replay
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
    meta = read(root / "manifest.json")
    if not meta["trace"] or meta.get("synthetic") or meta["rollback"]:
        raise ValueError("Need a real rollback=0 trace from deploy.py")
    requests = read(root / "requests.json")
    run = next(
        (r for r in meta["runs"] if r["cpu"] and r["width"] == width and r["rep"] == 0), None
    )
    if not run:
        raise ValueError(f"Missing CPU MoE calibration trace at width {width}")
    measured = {
        d["dataset_index"]: d for d in report.results(root, run, requests, 0, include_warmup=True)
    }
    model = DraftPredictor()
    draft = None
    for index, _, phase, il, ids in replay.passes(
        root / run["folder"] / "routes.jsonl", requests, measured
    ):
        if index >= count:
            break
        if il != layer:
            continue
        if phase == "draft":
            draft = ids
        elif phase == "verify":
            model.fit(draft, ids)
    if not model.pairs:
        raise ValueError("No matched draft and verify observations in calibration split")
    heldout = [r for r in requests if r["dataset_index"] >= count]
    training = {tuple(r["tokens"]) for r in requests if 0 <= r["dataset_index"] < count}
    if not heldout or any(tuple(r["tokens"]) in training for r in heldout):
        raise ValueError("Need non-overlapping calibration and held-out requests")
    return model.ranking_table(), heldout, meta


def launch(args):
    if not (0 <= args.layer < 40 and 8 <= args.slots <= 256 and 0 < args.budget <= args.slots):
        raise ValueError("Use a Clover layer 0..39, 8..256 slots and a positive budget <= slots")
    if args.repeats < 1 or args.warmup < 0 or args.calibration < 1:
        raise ValueError("Invalid repetition, warmup or calibration count")
    args.runner = (args.checkout / "build/bin/llama-speculative-self").resolve(strict=True)
    args.trace = False
    args.rollback = 0
    args.requests = args.routes / "requests.json"
    ranking, test, trace = calibrate(args.routes, args.width, args.layer, args.calibration)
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
    args.out.mkdir(parents=True)
    write(args.out / "requests.json", warm + test)
    for name, budget in (("demand", 0), ("prefetch", args.budget)):
        write(
            args.out / f"{name}.json",
            dict(layer=args.layer, slots=args.slots, budget=budget, ranking=ranking),
        )
    names = ["cpu", "demand", "prefetch"]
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


def validate(record, name, slots):
    data = record.get("stage")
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
    if name in ("demand", "ar") and data["issued"]:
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


def summarize(root):
    meta = read(root / "manifest.json")
    requests = read(root / "requests.json")
    raw, details = {}, []
    totals = defaultdict(lambda: defaultdict(float))
    for run in meta["runs"]:
        name = run["name"]
        for d in report.results(root, run, requests, 0):
            stat = validate(d, name, meta["slots"])
            idx = d["dataset_index"]
            key = run["rep"], idx
            raw[name, key] = (d["tokens"], d["accepted_lengths"])
            decoded = len(d["tokens"]) - 1
            elapsed = d["times"][-1] - d["times"][0]
            row = dict(group=name, rep=run["rep"], index=idx, decoded=decoded, decode_s=elapsed)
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
                row[col] = stat.get(col, 0)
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
    comparisons = []
    keys = [key for name, key in raw if name == "cpu"]
    pairs = [("cpu", "demand"), ("demand", "prefetch")]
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
    r.add_argument("--layer", type=int, default=0)
    r.add_argument("--slots", type=int, default=64)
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
