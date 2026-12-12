"""Controlled paired AR and block traces for an offline traffic sweep."""

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path
import tempfile

from clover_offload.replay import demo
from clover_offload.studies.report import ratio, write_csv
from clover_offload.replay.reuse import study, traffic_ratios


def run(out, seeds=(19, 20, 21)):
    out.mkdir(parents=True)
    rows = []
    for kept in (2, 4, 8):
        for seed in seeds:
            with tempfile.TemporaryDirectory(dir=out) as folder:
                root = Path(folder)
                demo.create(root / "trace", seed, kept=kept)
                summary = study(
                    root / "trace",
                    root / "results",
                    width=8,
                    layers=list(range(40)),
                    capacities=[8, 12, 16, 32, 64],
                    budget=2,
                    calibration=6,
                    expert_bytes=786432,
                )
                rows.extend(dict(seed=seed, kept=kept, **row) for row in summary)

    def key(row):
        return row["kept"], row["slots"], row["width"], row["policy"]

    ar = Counter()
    for row in rows:
        if row["width"] == 0:
            ar[row["kept"], row["slots"]] += row["transfers"]
    merged = []
    for (kept, slots, width, policy), group in groupby(sorted(rows, key=key), key=key):
        samples = list(group)

        def total(field):
            return sum(s[field] for s in samples)

        merged.append(
            dict(
                synthetic=True,
                kept=kept,
                slots=slots,
                width=width,
                policy=policy,
                tokens=total("tokens"),
                transfers=total("transfers"),
                **traffic_ratios(
                    ar[kept, slots],
                    total("transfers"),
                    total("draft_loads"),
                    decompose=width > 0 and policy == "demand",
                ),
                routes_per_tiled=ratio(total("verify_routes"), total("verify_tiled")),
                issued=total("issued"),
                first_used=total("first_used"),
                first_use_fraction=ratio(total("first_used"), total("issued")),
                unused=total("unused"),
                avoided=total("avoided"),
                induced=total("induced"),
                extra_transfers=total("issued") - total("avoided") + total("induced"),
            )
        )
    write_csv(out / "synthetic_runs.csv", rows)
    write_csv(out / "synthetic_summary.csv", merged)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.out)
