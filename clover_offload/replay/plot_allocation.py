"""Combine independent synthetic runs, retaining all points and regressions."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clover_offload.studies.report import write_csv


def combine(roots, out):
    series = {}
    rows = []
    profile = None
    for root in roots:
        with (root / "summary.csv").open(encoding="utf-8") as f:
            trial = list(csv.DictReader(f))
        seed = int(trial[0]["seed"])
        spec = [(r["width"], r["calibration"], r["cache_mib"]) for r in trial]
        if profile is None:
            profile = spec
        if spec != profile or seed in series or any(r["synthetic"] != "True" for r in trial):
            raise ValueError("Use matching synthetic sweeps with independent seeds")
        series[seed] = [100 * float(r["saved_fraction"]) for r in trial]
        rows.extend(trial)

    out.mkdir(parents=True)
    write_csv(out / "seeds.csv", rows)
    budgets = [int(s[2]) for s in profile]
    summary = [
        dict(
            cache_mib=mib,
            seeds=len(series),
            mean_saved_pct=mean(group),
            min_saved_pct=min(group),
            max_saved_pct=max(group),
            regressions=sum(v < 0 for v in group),
        )
        for mib, group in zip(budgets, zip(*series.values()), strict=True)
    ]
    write_csv(out / "budget_summary.csv", summary)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.2, top=0.77)
    navy, teal = "#17364b", "#087f79"
    fig.text(
        0.06, 0.90, "Expert weight traffic by cache budget", weight="bold", fontsize=17, color=navy
    )
    fig.text(
        0.06,
        0.83,
        f"Synthetic replay   /   block width {profile[0][0]}   /   {len(series)} seeds   /   held-out requests",
        color="#526875",
        fontsize=11,
    )
    ax.axhline(0, color=navy, lw=0.9)
    x = range(len(budgets))
    for i, values in enumerate(series.values()):
        shift = (i - (len(series) - 1) / 2) * 0.06
        ax.scatter(
            [j + shift for j in x],
            values,
            s=24,
            color=teal,
            alpha=0.7,
            label="Individual seed" if i == 0 else None,
        )
    ax.scatter(
        x,
        [r["mean_saved_pct"] for r in summary],
        marker="_",
        s=590,
        linewidth=2.5,
        color=navy,
        label="Mean",
        zorder=3,
    )
    ax.set_xticks(x, budgets)
    ax.set_xlabel("Expert weight budget (MiB)", labelpad=8)
    ax.set_ylabel("Bytes saved vs. uniform slots (%)")
    ax.grid(axis="y", color="#e0e7e9")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=navy, pad=6)
    ax.legend(frameon=False, loc="upper right")
    fig.text(
        0.06,
        0.028,
        "Values below zero indicate extra transfers. GPU execution time was not measured.",
        fontsize=9,
        color="#526875",
    )
    fig.savefig(out / "allocation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    combine(args.roots, args.out)
