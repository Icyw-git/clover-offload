"""Generate a standalone C++17 static check of each synthetic decision."""

import argparse
import csv
from itertools import groupby
import json
from pathlib import Path


def literal(value):
    if isinstance(value, list):
        return "{" + ", ".join(map(literal, value)) + "}"
    return str(value)


def generate(root):
    profiles = json.loads((root / "synthetic_profiles.json").read_text(encoding="utf-8"))
    with (root / "synthetic_decisions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    yield '#include "chunk_policy.h"'
    for number, item in enumerate(profiles):
        profile = item["profile"]
        yield f"namespace case_{number} {{"
        yield f'constexpr double prior[] = {literal(profile["prior"])};'
        yield "constexpr clover::ChunkCost candidates[] = {"
        for c in profile["candidates"]:
            fields = (
                "chunk",
                "gpu_miss",
                "host_miss",
                "copy_us_per_byte",
                "read_us_per_byte",
                "core_us",
                "access_bytes",
            )
            yield literal([c[key] for key in fields]) + ","
        yield "};"
        matching = [
            r
            for r in rows
            if int(r["dram_kib"]) == item["dram_kib"] and float(r["read_gbps"]) == item["read_gbps"]
        ]
        if not matching:
            raise ValueError("No decisions for profile")
        for (order, seed), request in groupby(matching, key=lambda r: (r["order"], r["seed"])):
            yield "static_assert([] {"
            yield "    clover::ChunkFeedback state;"
            for i, row in enumerate(request):
                if i != int(row["round"]):
                    raise ValueError("Unexpected round order")
                yield f'    if (state.choose({profile["width"]}, prior, candidates) != {row["chunk"]}) return false;'
                traffic = ", ".join(
                    row[k]
                    for k in ("access_bytes", "device_bytes", "file_bytes", "wait_us", "read_us")
                )
                yield f'    state.observe({row["accepted"]}, {{{traffic}}});'
            yield f'    return true; }}(), "{order} seed {seed}");'
        yield "}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text("\n".join(generate(args.root)) + "\n", encoding="utf-8")
