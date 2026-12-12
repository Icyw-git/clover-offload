"""Install the optional routing hook into a clean dllm.cpp source checkout."""

from pathlib import Path
import argparse
import shutil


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
        matches = [i for i, line in enumerate(lines) if line.lstrip().startswith(anchor)]
        if len(matches) != 1:
            raise ValueError(f"Unexpected runner revision, missing or ambiguous anchor: {anchor}")
        i = matches[0]
        lines[i] = lines[i].replace(anchor, before + anchor + after)
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    base = parser.parse_args().checkout / "examples" / "speculative-self"
    cpp = base / "speculative-self.cpp"
    header = base / "route_trace.h"
    source = cpp.read_text(encoding="utf-8")
    if header.exists() or 'include "route_trace.h"' in source:
        raise SystemExit("Use a clean checkout for instrumentation")
    patched = instrument(source)
    shutil.copyfile(Path(__file__).with_name("route_trace.h"), header)
    cpp.write_text(patched, encoding="utf-8")
    print(f"Instrumented {cpp}. Rebuild llama-speculative-self.")


if __name__ == "__main__":
    main()
