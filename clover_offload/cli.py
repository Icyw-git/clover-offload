"""Unified command-line entrypoint for clover_offload."""

import runpy
import sys

COMMANDS = {
    "deploy": ("clover_offload.runtime.deploy", "Orchestrate Linux single-GPU build & run"),
    "stage": ("clover_offload.runtime.stage", "Build, audit, run, and report staged GGML experiments"),
    "bench": ("clover_offload.runtime.bench", "Prepare requests and run CPU/GPU benchmark pairs"),
    "instrument": ("clover_offload.runtime.instrument", "Install routing/width hooks into dllm.cpp checkout"),
    "allocation": ("clover_offload.models.allocation", "Plan per-layer expert caches from demand replay"),
    "widths": ("clover_offload.models.widths", "Build fixed per-width cost priors from calibration traces"),
    "verify-study": ("clover_offload.studies.verify_study", "Run/report CPU segmented causal verification study"),
    "demo": ("clover_offload.replay.demo", "Generate deterministic synthetic top-8 route fixtures"),
    "replay": ("clover_offload.replay.replay", "Replay routed experts with PCIe cost model"),
    "reuse": ("clover_offload.replay.reuse", "Pair AR & block traces and simulate tiled reuse/prefetch"),
    "reuse-demo": ("clover_offload.replay.reuse_demo", "Run controlled synthetic AR/block traffic sweep"),
    "io-replay": ("clover_offload.replay.io_replay", "Replay synthetic routes against buffered file + DRAM cache"),
    "verify-io": ("clover_offload.replay.verify_io", "Replay verification schedules against real files"),
    "chunk-replay": ("clover_offload.replay.chunk_replay", "Stress-test online chunk policy on hashed payloads"),
    "draft-replay": ("clover_offload.replay.draft_replay", "Run v13 counterfactual reduced-K draft traffic replay"),
    "charts": ("clover_offload.replay.charts", "Render PNG charts from replay outputs"),
    "plot-allocation": ("clover_offload.replay.plot_allocation", "Combine independent synthetic runs into plots"),
}


def _usage():
    lines = [
        "usage: python -m clover_offload <command> [args...]",
        "",
        "available commands:",
    ]
    for name, (_, desc) in COMMANDS.items():
        lines.append(f"  {name:<16} {desc}")
    lines.append("")
    lines.append("Run `python -m clover_offload <command> --help` for command options.")
    return "\n".join(lines)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    cmd, rest = args[0], args[1:]
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}\n\n{_usage()}", file=sys.stderr)
        return 2
    module_name, _ = COMMANDS[cmd]
    sys.argv = [f"clover-offload {cmd}", *rest]
    runpy.run_module(module_name, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
