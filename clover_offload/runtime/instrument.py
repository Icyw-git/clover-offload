"""Install the optional routing hook into a clean dllm.cpp source checkout."""

from pathlib import Path
import argparse
import re
import shutil

from clover_offload.paths import NATIVE_DIR


def instrument(source):
    edits = [
        (
            '#include "speculative-self.h"',
            '#include "route_trace.h"\nstatic route_trace routes;\n',
            "",
        ),
        ("params.warmup = false;", "", "\n    routes.install(params);"),
        ("llama_memory_clear(llama_get_memory(ctx), true);", "routes.next_request();\n    ", ""),
        ("if (common_self_decode(ctx, { pending },", "routes.begin();\n            ", ""),
        ("done = emit(pending);", "routes.end();\n            ", ""),
        (
            "const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);",
            "routes.begin();\n        ",
            "\n        routes.end();",
        ),
    ]
    lines = source.splitlines(keepends=True)
    for anchor, before, after in edits:
        pattern = re.compile(r"[ \t]+".join(re.escape(part) for part in anchor.split()))
        matches = [i for i, line in enumerate(lines) if pattern.match(line.lstrip())]
        if len(matches) != 1:
            raise ValueError(f"Unexpected runner revision, missing or ambiguous anchor: {anchor}")
        i = matches[0]
        lines[i] = pattern.sub(lambda m: before + m.group() + after, lines[i], count=1)
    return "".join(lines)


def adaptive(source):
    """Patch a standalone runner, leaving the clean benchmark and trace builds alone."""
    setup = """const char *profile = std::getenv("CLOVER_WIDTH_PROFILE");
    const char *transfer = std::getenv("CLOVER_TRANSFER_US");
    if (profile && (!opt.width || opt.rollback || !transfer)) {
        throw std::runtime_error("adaptive widths require transfer cost, nonzero width and rollback=0");
    }
    std::vector<int> round_widths;
    clover::WidthPolicy policy(
        profile ? clover::read_profile(profile) : std::vector<clover::WidthCost>{},
        profile ? std::stod(transfer) : 0);
    const int width = opt.width;"""
    step = """auto step_opt = opt;
        if (profile) {
            step_opt.width = policy.choose(opt.width, limit - int(generated.size()));
        }
        round_widths.push_back(step_opt.width);
        const auto round = common_self_spec_step(ctx, pos, pending, step_opt, &penalties);"""
    edits = {
        "const int width = opt.width;": setup,
        "const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties);": step,
        "drafted += width - 1;": "drafted += step_opt.width - 1;\n        policy.observe(step_opt.width, n);",
        '"accepted_lengths", accepted_lengths': '"round_widths", round_widths },\n        { "accepted_lengths", accepted_lengths',
    }
    for anchor, replacement in edits.items():
        pattern = r"\s+".join(re.escape(part) for part in anchor.split())
        source, count = re.subn(pattern, lambda _: replacement, source)
        if count != 1:
            raise ValueError(f"Unexpected runner revision at {anchor}")
    return '#include "width_policy.h"\n' + source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    base = args.checkout / "examples" / "speculative-self"
    cpp = base / "speculative-self.cpp"
    src = NATIVE_DIR / ("width_policy.h" if args.adaptive else "route_trace.h")
    header = base / src.name
    source = cpp.read_text(encoding="utf-8")
    if (
        header.exists()
        or 'include "route_trace.h"' in source
        or 'include "width_policy.h"' in source
    ):
        raise SystemExit("Use a clean checkout for instrumentation")
    patched = adaptive(source) if args.adaptive else instrument(source)
    shutil.copyfile(src, header)
    cpp.write_text(patched, encoding="utf-8")
    print(f"Instrumented {cpp}. Rebuild llama-speculative-self.")


if __name__ == "__main__":
    main()
