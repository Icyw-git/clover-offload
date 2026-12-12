"""Render one self-contained PNG per replay group. Only this command needs matplotlib."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

PHASES = {"ar": "#2159a5", "draft": "#007b73", "verify": "#be501b", "replay": "#8360ad"}
COLORS = {
    "static": "#86779c",
    "lru": "#617184",
    "frequency": "#2568bb",
    "retain": "#087c71",
    "prefetch": "#c75318",
    "bounded": "#b82d64",
}


def grouped(path):
    out = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["group"], row["rep"]].append(row)
    return out


def panel(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12, color="#173249")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e7ee", lw=0.8)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#43566b")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.set_ylim(bottom=0)


def render(path, key, layers, cache, label):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.2), dpi=125)
    try:
        fig.subplots_adjust(
            left=0.078, right=0.968, top=0.795, bottom=0.105, wspace=0.225, hspace=0.62
        )
        fig.text(
            0.06,
            0.92,
            f"Clover   /   {key[0]}   /   run {int(key[1])+1}",
            fontsize=20,
            weight="bold",
            color="#163349",
        )
        fig.text(0.06, 0.874, label, fontsize=11, color="#9a431a")
        width = any(r["phase"] == "verify" for r in layers)
        for phase, color in PHASES.items():
            rows = sorted((r for r in layers if r["phase"] == phase), key=lambda r: int(r["layer"]))
            if not rows:
                continue
            x = [int(r["layer"]) for r in rows]
            axs[0, 0].plot(
                x, [float(r["mean_unique"]) for r in rows], color=color, lw=2, label=phase
            )
            if phase == "verify":
                axs[0, 1].bar(x, [float(r["draft_verify_coverage"]) for r in rows], color="#087c71")
            if not width:
                axs[0, 1].bar(x, [float(r["routes_per_expert"]) for r in rows], color=color)
        panel(axs[0, 0], "Distinct experts per forward", "Layer")
        axs[0, 0].legend(frameon=False, ncol=4, fontsize=9, loc="upper left")
        axs[0, 0].set_ylim(top=axs[0, 0].get_ylim()[1] * 1.22)
        panel(
            axs[0, 1],
            "Verifier experts also used in draft" if width else "Routes per expert",
            "Layer",
        )
        if width:
            axs[0, 1].set_ylim(0, 1)
            axs[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
        for ax, metric, title in [
            (axs[1, 0], "misses_per_token", "Demand loads per output token"),
            (axs[1, 1], "stall_ms_per_token", "Modeled PCIe wait per token (ms)"),
        ]:
            for policy, color in COLORS.items():
                rows = sorted(
                    (r for r in cache if r["policy"] == policy),
                    key=lambda r: int(r["capacity_per_layer"]),
                )
                if rows:
                    caps = [int(r["capacity_per_layer"]) for r in rows]
                    style = "s--" if policy == "bounded" else "o-"
                    ax.plot(
                        caps,
                        [float(r[metric]) for r in rows],
                        style,
                        lw=2,
                        color=color,
                        label=policy,
                        markersize=5,
                    )
            panel(ax, title, "Cached experts per layer")
            ax.set_xticks(sorted({int(r["capacity_per_layer"]) for r in cache}))
        handles, names = axs[1, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", frameon=False, ncol=len(names), fontsize=10)
        fig.savefig(path)
    finally:
        plt.close(fig)


def plot(root):
    layers = grouped(root / "layers.csv")
    cache = grouped(root / "cache.csv")
    config = json.loads((root / "simulation.json").read_text(encoding="utf-8"))
    origin = "SYNTHETIC ROUTES" if config["synthetic"] else "ROUTE REPLAY"
    initial = "warm start" if config["warm_start"] else "dynamic caches cold"
    label = (
        f"{origin}    /    {initial}    /    {config['bandwidth_gbps']:g} GB/s"
        f"    /    {config['expert_bytes']:,} bytes per expert    /    no GPU timing"
    )
    for key, rows in layers.items():
        path = root / f"{key[0]}-{key[1]}.png"
        render(path, key, rows, cache[key], label)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
