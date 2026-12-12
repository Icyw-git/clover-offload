"""Run paired Clover benchmarks using dllm.cpp's llama-speculative-self."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from clover_offload.paths import PROMPTS_PATH
from clover_offload.studies import report
from clover_offload.studies import draft_study
from clover_offload.studies import kv_study
from clover_offload.studies import verify_study


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = []
    for line in args.prompts.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=False,
        )
        rows.append(
            {
                "dataset_index": len(rows),
                "task": item["task"],
                "tokens": tokens,
                "request": {"max_tokens": args.max_tokens},
            }
        )
    args.output.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} requests -> {args.output}")


def groups(widths):
    return [
        (f"{place}-{width}", width, place == "cpu") for place in ("gpu", "cpu") for width in widths
    ]


def capture(*command, cwd=None):
    if shutil.which(command[0]):
        r = subprocess.run(command, cwd=cwd, capture_output=True, text=True, errors="replace")
        return r.stdout.strip() if r.returncode == 0 else r.stderr.strip()


def metadata(args, runner):
    with args.model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "cli": sys.argv,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runner": str(runner),
        "commit": capture("git", "rev-parse", "HEAD", cwd=runner.parent),
        "changes": capture("git", "status", "--short", cwd=runner.parent),
        "gpu": capture("nvidia-smi", "-q"),
        "cpu": capture("lscpu"),
        "model_sha256": digest,
        "input_sha256": hashlib.sha256(args.requests.read_bytes()).hexdigest(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }


def execute(
    args,
    directory,
    width,
    cpu,
    profile=None,
    stage_config=None,
    kv_mode=None,
    verify_chunk=None,
    draft_k=None,
):
    directory.mkdir()
    cpu_control = stage_config is None and (verify_chunk is not None or draft_k is not None)
    command = [
        str(args.runner.resolve()),
        "-m",
        str(args.model.resolve()),
        "-ngl",
        "0" if kv_mode or cpu_control else "99",
        "-c",
        str(args.ctx),
        "-t",
        str(args.threads),
        "--temp",
        "0",
        "--spec-self-think-end-bias",
        "0",
        "--spec-self-length-bias",
        "0",
    ]
    if cpu:
        command.append("--cpu-moe")
    settings = {
        "SPEC_SELF_WIDTH": str(width),
        "SPEC_SELF_VERIFY_EXPERTS": "0",
        "SPEC_SELF_ACCEPTANCE": "greedy",
        "SPEC_SELF_ROLLBACK": str(args.rollback if width else 0),
        "SPEC_SELF_REQUESTS": str((args.out / "requests.json").resolve()),
        "SPEC_SELF_RESULTS": str((directory / "results.jsonl").resolve()),
    }
    if verify_chunk is not None:
        settings["CLOVER_VERIFY_CHUNK"] = str(verify_chunk)
    if draft_k is not None:
        settings["CLOVER_DRAFT_K"] = str(draft_k)
    if kv_mode:
        command += ["--flash-attn", "on", "--no-kv-offload"]
        settings["CLOVER_KV"] = kv_mode
    if args.trace:
        settings["CLOVER_TRACE"] = str((directory / "routes.jsonl").resolve())
    if stage_config is not None:
        settings["CLOVER_STAGE_CONFIG"] = str(stage_config.resolve())
    if profile:
        settings["CLOVER_WIDTH_PROFILE"] = str((args.out / profile).resolve())
        settings["CLOVER_TRANSFER_US"] = str(args.transfer_us)
    (directory / "command.json").write_text(
        json.dumps({"argv": command, "env": settings}, indent=2), encoding="utf-8"
    )
    env = os.environ.copy()
    for key in (
        "CLOVER_DRAFT_K",
        "CLOVER_VERIFY_CHUNK",
        "CLOVER_KV",
        "CLOVER_TRACE",
        "CLOVER_WIDTH_PROFILE",
        "CLOVER_TRANSFER_US",
        "CLOVER_STAGE_CONFIG",
    ):
        env.pop(key, None)
    print(directory, flush=True)
    with (directory / "runner.log").open("w") as log:
        subprocess.run(
            command, env=env | settings, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    if args.trace and not (directory / "routes.jsonl").exists():
        raise RuntimeError("Missing routes.jsonl. Build the instrumented runner first.")


def run(args):
    rows = json.loads(args.requests.read_text(encoding="utf-8"))
    widths = list(dict.fromkeys([0, *args.widths]))
    if not rows or args.repeats < 1 or args.warmup < 0:
        raise ValueError("Need requests, positive repeats and nonnegative warmup")
    for i, row in enumerate(rows):
        row["dataset_index"] = i
        limit = row["request"]["max_tokens"]
        if (
            limit < 2
            or not row["tokens"]
            or len(row["tokens"]) + limit + max(widths) - 2 > args.ctx
        ):
            raise ValueError(
                f"Request {i}: check output budget and context including draft headroom"
            )
    warm = [dict(rows[i % len(rows)], dataset_index=-i - 1) for i in range(args.warmup)]
    if args.kv and (args.trace or args.adaptive or args.cpu_trace_only):
        raise ValueError("Use a separate run for the host KV experiment")
    if args.verify_chunks:
        if args.trace or args.adaptive or args.cpu_trace_only or args.kv:
            raise ValueError("Use a separate run for segmented verification")
        if max(args.verify_chunks) >= max(widths):
            raise ValueError("Each verification chunk must split at least one draft width")
    matrix = groups(widths)
    if args.draft_k:
        if (
            len(widths) != 2
            or args.trace
            or args.adaptive
            or args.kv
            or args.verify_chunks
            or args.rollback
        ):
            raise ValueError("Draft K needs one fixed width, greedy replay and a separate CPU run")
    if args.trace_ar and not args.cpu_trace_only:
        raise ValueError("--trace-ar requires --cpu-trace-only")
    if args.cpu_trace_only:
        if not args.trace:
            raise ValueError("--cpu-trace-only requires --trace")
        if not args.trace_ar:
            widths = widths[1:]
        matrix = [(f"cpu-{w}", w, True) for w in widths]
    if args.adaptive:
        if args.trace or args.rollback:
            raise ValueError("Adaptive runs require a timing build with rollback=0")
        matrix += [("gpu-auto", max(widths), False), ("cpu-auto", max(widths), True)]
    runs = []
    for rep in range(args.repeats):
        if args.draft_k:
            runs.extend(draft_study.schedule(widths[1], args.draft_k, rep))
            continue
        if args.verify_chunks:
            runs.extend(verify_study.schedule(widths, args.verify_chunks, rep))
            continue
        if args.kv:
            runs.extend(kv_study.schedule(widths, rep))
            continue
        shift = rep % len(matrix)
        for name, width, cpu in matrix[shift:] + matrix[:shift]:
            runs.append(dict(name=name, width=width, cpu=cpu, rep=rep, folder=f"{rep:02}-{name}"))
    manifest = dict(kv=args.kv, widths=widths, runs=runs, trace=args.trace, rollback=args.rollback)
    if args.draft_k:
        manifest.update(draft_k=args.draft_k, repeats=args.repeats, draft_width=widths[1])
    if args.verify_chunks:
        manifest.update(verify_chunks=args.verify_chunks, repeats=args.repeats)
    if not args.dry_run:
        runner = args.runner.resolve(strict=True)
        manifest.update(metadata(args, runner))
    args.out.mkdir(parents=True)
    if args.adaptive:
        params = json.loads((args.adaptive / "profile.json").read_text(encoding="utf-8"))
        if sorted(widths[1:]) != params["widths"]:
            raise ValueError("Use the same width candidates as the calibration run")
        if not args.dry_run and params["model_sha256"] != manifest["model_sha256"]:
            raise ValueError("Calibration model differs from benchmark")
        args.transfer_us = params["transfer_us"]
        manifest["adaptive"] = params
        for place in ("cpu", "gpu"):
            shutil.copyfile(args.adaptive / f"{place}.tsv", args.out / f"{place}.tsv")
        for run in runs:
            if run["name"].endswith("-auto"):
                run["profile"] = ("cpu" if run["cpu"] else "gpu") + ".tsv"
    (args.out / "requests.json").write_text(json.dumps(warm + rows), encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.dry_run:
        print(
            f"Prepared {len(runs)} runs, {len(warm)} warmups + {len(rows)} measured requests each"
        )
        return
    for entry in runs:
        execute(
            args,
            args.out / entry["folder"],
            entry["width"],
            entry["cpu"],
            entry.get("profile"),
            kv_mode=entry.get("kv_mode"),
            verify_chunk=entry.get("verify_chunk"),
            draft_k=entry.get("draft_k"),
        )
    if args.draft_k:
        draft_study.summarize(args.out)
    elif args.verify_chunks:
        verify_study.summarize(args.out)
    elif args.kv:
        kv_study.summarize(args.out)
    elif args.trace:
        print("Trace collection only. Use replay.py for analysis.")
    else:
        report.summarize(args.out)


def rerun_report(args):
    manifest = json.loads((args.directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("draft_k"):
        draft_study.summarize(args.directory)
    elif manifest.get("verify_chunks"):
        verify_study.summarize(args.directory)
    elif manifest.get("kv"):
        kv_study.summarize(args.directory)
    else:
        report.summarize(args.directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("prepare", help="Convert user prompts to fixed chat token IDs")
    p.add_argument("--tokenizer", default="Diffuspace/Clover-35B-A3B-Preview")
    p.add_argument("--prompts", type=Path, default=PROMPTS_PATH)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--output", type=Path, default=Path("requests.json"))
    p.set_defaults(func=prepare)
    p = sub.add_parser("run", help="Run GPU and CPU-MoE matched pairs")
    p.add_argument("--requests", type=Path, default=Path("requests.json"))
    p.add_argument("--runner", type=Path, default=Path("dllm.cpp/build/bin/llama-speculative-self"))
    p.add_argument("--model", type=Path, default=Path("models/Clover-35B-A3B-Preview-Q4_0.gguf"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--widths", type=int, nargs="+", choices=range(2, 33), metavar="W", default=[16])
    p.add_argument("--rollback", type=int, choices=[0, 1], default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--adaptive",
        type=Path,
        help="Add adaptive groups using a calibrated profile and adaptive runner",
    )
    p.add_argument(
        "--kv", action="store_true", help="Compare CPU KV off, metadata checks and prefetch"
    )
    p.add_argument(
        "--verify-chunks",
        type=int,
        nargs="+",
        choices=range(1, 32),
        metavar="C",
        help="CPU: compare segmented verification with full verification and AR",
    )
    p.add_argument("--trace", action="store_true", help="Collect expert routes, exclude timings")
    draft_study.add_option(p)
    p.add_argument("--trace-ar", action="store_true", help="Include AR in the CPU MoE trace")
    p.add_argument(
        "--cpu-trace-only", action="store_true", help="Collect CPU MoE block routes only"
    )
    p.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("directory", type=Path)
    p.set_defaults(func=rerun_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
