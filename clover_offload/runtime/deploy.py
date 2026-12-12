"""Build and run the Linux single-GPU experiment. 'plan' is offline and read-only."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from clover_offload.paths import REPO_ROOT
from clover_offload.studies import report

BASE = REPO_ROOT
MODEL = "Clover-35B-A3B-Preview-Q4_0.gguf"
REPO = "https://github.com/DiffuSpace/dllm.cpp.git"


def heldout(source, dest, calibration):
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not 0 < calibration < len(rows):
        raise ValueError("Need at least one calibration request and one held-out request")
    train = {tuple(r["tokens"]) for r in rows[:calibration]}
    if any(tuple(r["tokens"]) in train for r in rows[calibration:]):
        raise ValueError("A calibration prompt appears in the held-out set")
    dest.write_text(json.dumps(rows[calibration:]), encoding="utf-8")


def verify_heldout(traces, timing, calibration):
    """Reject divergent routes before interpreting costs alongside measured results."""

    def load(root):
        meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
        return {
            run["name"]: list(report.results(root, run, requests, meta["rollback"]))
            for run in meta["runs"]
            if run["rep"] == 0 and not run.get("profile")
        }

    traced, timed = load(traces), load(timing)
    for group, rows in timed.items():
        for i, (a, b) in enumerate(zip(traced[group][calibration:], rows, strict=True)):
            if a["tokens"] != b["tokens"] or a["accepted_lengths"] != b["accepted_lengths"]:
                raise ValueError(f"Trace/timing divergence at {group}, held-out request {i}")
    print("Held-out tokens and accepted lengths agree across trace and timing builds")


def launch(args):
    plan = args.stage == "plan"
    build = args.build.resolve()
    out = args.out.resolve()
    python = sys.executable
    model = args.model.resolve()
    widths = [args.stage_trace] if args.stage_trace else sorted(set(args.widths))
    if args.trace_ar and not args.stage_trace:
        raise ValueError("--trace-ar requires --stage-trace")
    if not args.stage_trace and len(widths) < 2:
        raise ValueError("Provide two or more candidate widths")

    def call(*command, save=None):
        argv = list(map(str, command))
        print("+", shlex.join(argv), flush=True)
        if plan:
            return
        if save:
            with save.open("w", encoding="utf-8") as f:
                subprocess.run(argv, cwd=BASE, check=True, stdout=f)
        else:
            subprocess.run(argv, cwd=BASE, check=True)

    if args.stage in ("plan", "native", "build", "all"):
        if not plan:
            build.mkdir(parents=True, exist_ok=True)
        call(python, "-m", "unittest", "discover", "-s", "tests")
        call(
            "c++",
            "-std=c++17",
            "-pthread",
            "-O2",
            "-Wall",
            "-Wextra",
            "native/runtime_test.cpp",
            "-o",
            build / "runtime_test",
        )
        call(build / "runtime_test")
        if args.stage == "native":
            return
        call("nvidia-smi", "-L")
        call(
            "nvcc",
            "-std=c++17",
            "-Xcompiler",
            "-pthread",
            "native/cuda_check.cu",
            "-o",
            build / "cuda_check",
        )
        call(build / "cuda_check", args.expert_bytes, save=build / "copy.json")

        # Leave the user's existing checkout untouched. Both new trees use the same commit.
        source = args.source.resolve() if args.source else REPO
        targets = ("trace",) if args.stage_trace else ("adaptive", "trace")
        commit = None
        for name in targets:
            path = build / name
            if not path.exists():
                call("git", "clone", source if name == targets[0] else build / targets[0], path)
                if name == targets[0] and args.revision:
                    call("git", "-C", path, "checkout", "--detach", args.revision)
                call(
                    python,
                    "-m",
                    "clover_offload.runtime.instrument",
                    path,
                    *(["--adaptive"] if name == "adaptive" else []),
                )
            if not plan:
                example = path / "examples/speculative-self/speculative-self.cpp"
                header = "width_policy.h" if name == "adaptive" else "route_trace.h"
                if header not in example.read_text(encoding="utf-8"):
                    raise ValueError(f"Use a fresh --build directory for {name}")
                revision = subprocess.check_output(
                    ["git", "-C", path, "rev-parse", "HEAD"], text=True
                ).strip()
                if commit is None:
                    commit = revision
                elif revision != commit:
                    raise ValueError("Trace and adaptive builds must use the same commit")
            call(
                "cmake",
                "-S",
                path,
                "-B",
                path / "build",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DLLAMA_BUILD_UI=OFF",
                "-DGGML_CUDA=ON",
            )
            call(
                "cmake",
                "--build",
                path / "build",
                "--parallel",
                args.jobs,
                "--target",
                "llama-speculative-self",
            )
        if args.stage == "build":
            return

    if not plan:
        if out.exists():
            raise FileExistsError(f"Choose a fresh --out directory: {out}")
        copy = json.loads((build / "copy.json").read_text(encoding="utf-8"))
        if copy["expert_bytes"] != args.expert_bytes:
            raise ValueError("Rerun build with this expert size to measure transfer bandwidth")
        bandwidth = copy["effective_gbps"]
    else:
        bandwidth = "<measured-GB/s>"
    if args.fetch and not model.is_file():
        if model.name != MODEL:
            raise ValueError("--fetch only supports the default Clover Q4_0 filename")
        call(
            "hf",
            "download",
            "Diffuspace/Clover-35B-A3B-Preview-GGUF",
            MODEL,
            "--local-dir",
            model.parent,
        )
    if not plan:
        if not model.is_file():
            raise FileNotFoundError(f"{model}: supply --model or explicitly enable --fetch")
        out.mkdir(parents=True)
        (out / "copy.json").write_text(json.dumps(copy), encoding="utf-8")
    inputs = args.requests.resolve() if args.requests else out / "inputs.json"
    if not args.requests:
        call(
            python,
            "-m",
            "clover_offload.runtime.bench",
            "prepare",
            "--tokenizer",
            args.tokenizer,
            "--max-tokens",
            args.max_tokens,
            "--output",
            inputs,
        )
    test = out / "heldout.json"
    if not plan:
        if args.smoke:
            rows = json.loads(inputs.read_text(encoding="utf-8"))[: args.calibration + 3]
            for row in rows:
                row["request"]["max_tokens"] = min(32, row["request"]["max_tokens"])
            inputs = out / "smoke.json"
            inputs.write_text(json.dumps(rows), encoding="utf-8")
        heldout(inputs, test, args.calibration)
    traces, profiles = out / "routes", out / "profiles"
    common = ["--model", model, "--threads", args.threads, "--ctx", args.ctx, "--widths", *widths]
    prefix = [python, "-m", "clover_offload.runtime.bench", "run", *common]
    call(
        *prefix,
        "--runner",
        build / "trace/build/bin/llama-speculative-self",
        "--trace",
        *(["--cpu-trace-only"] if args.stage_trace else []),
        *(["--trace-ar"] if args.trace_ar else []),
        "--warmup",
        0,
        "--repeats",
        1,
        "--requests",
        inputs,
        "--out",
        traces,
    )
    if args.stage_trace:
        return
    # Effective copy bandwidth includes call overhead. Avoid adding the setup time twice.
    costs = [
        "--expert-bytes",
        args.expert_bytes,
        "--bandwidth-gbps",
        bandwidth,
        "--setup-us",
        0,
        "--calibration",
        args.calibration,
    ]
    call(
        python,
        "-m",
        "clover_offload.models.widths",
        traces,
        *costs,
        "--out",
        profiles,
        "--capacity",
        args.capacity,
    )
    call(build / "runtime_test", profiles / "gpu.tsv")
    call(
        python,
        "-m",
        "clover_offload.replay.replay",
        traces,
        *costs,
        "--warm-start",
        "--capacity",
        *sorted({32, 64, 128, args.capacity}),
    )
    call(
        *prefix,
        "--runner",
        build / "adaptive/build/bin/llama-speculative-self",
        "--requests",
        test,
        "--adaptive",
        profiles,
        "--repeats",
        1 if args.smoke else args.repeats,
        "--out",
        out / "timing",
    )
    if not plan:
        verify_heldout(traces, out / "timing", args.calibration)
    if not args.no_plots:
        call(python, "-m", "clover_offload.replay.charts", traces)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "native", "build", "run", "all"])
    p.add_argument("--build", type=Path, default=Path("build-clover"))
    p.add_argument("--out", type=Path, default=Path("runs/gpu"))
    p.add_argument("--model", type=Path, default=Path("models") / MODEL)
    p.add_argument("--fetch", action="store_true", help="Allow downloading missing Q4_0 weights")
    p.add_argument("--requests", type=Path, help="Use pre-tokenized local requests")
    p.add_argument("--tokenizer", default="Diffuspace/Clover-35B-A3B-Preview")
    p.add_argument("--source", type=Path, help="Local dllm.cpp Git checkout to clone")
    p.add_argument("--revision", help="Upstream commit or tag for a new build tree")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--calibration", type=int, default=6)
    p.add_argument("--expert-bytes", type=int, default=786432)
    p.add_argument("--capacity", type=int, default=64)
    p.add_argument(
        "--stage-trace",
        type=int,
        choices=range(2, 33),
        metavar="W",
        help="Only build/collect CPU MoE routes at width W for stage.py",
    )
    p.add_argument(
        "--widths", type=int, nargs="+", choices=range(2, 33), metavar="W", default=[4, 8, 16]
    )
    p.add_argument("--trace-ar", action="store_true", help="Pair --stage-trace with AR routes")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Three held-out inputs, at most 32 tokens, one timing pass",
    )
    launch(p.parse_args())


if __name__ == "__main__":
    main()
