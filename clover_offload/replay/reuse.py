"""Pair AR and block traces. Count tiled down-projection traffic, without a clock."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

from clover_offload.models import allocation
from clover_offload.models.offload import DraftPredictor
from clover_offload.replay.replay import passes
from clover_offload.studies.report import decode_phases, ratio, results, write_csv


def issue(cache, draft, pinned, table, slots, budget, rnd):
    """Match Projection::run after the final draft tile. The tile's leases are live."""
    anchor = str(DraftPredictor.anchor(draft))
    ranking = table.get(anchor, table["default"])
    limit = min(budget, slots - len(pinned))
    excluded = set(draft) | cache.keys()
    issued = 0
    for expert in ranking:
        if issued == limit:
            break
        if expert in excluded:
            continue
        # All hits and misses of the pinned tile were moved to the MRU end.
        if len(cache) == slots:
            cache.pop(next(iter(cache)))
        cache[expert] = rnd
        issued += 1
    return issued


def play(events, slots, budget, tables):
    """One request and layer. Copies are assumed complete before the next access."""
    stats = {name: Counter() for name in tables}
    caches = {name: {} for name in tables}
    draft = set()
    for rnd, phase, ids in events:
        if phase == "draft":
            draft = set(ids)
        if phase == "verify":
            unique = set(ids)
            for counts in stats.values():
                counts["refs"] += len(ids)
                counts["unique"] += len(unique)
                counts["shared"] += len(unique & draft)
        for i, tile in enumerate(allocation.tiles(ids, slots)):
            baseline = set(tile) - caches["demand"].keys()
            for name, cache in caches.items():
                counts = stats[name]
                missing = set(tile) - cache.keys()
                counts["avoided"] += len(baseline - missing)
                counts["induced"] += len(missing - baseline)
                counts[phase] += len(missing)
                if phase == "verify":
                    counts["tiled"] += len(tile)
                # Values tag unclaimed predictions by issue round. A demand, even
                # in a later round, consumes the tag exactly once.
                for expert in tile:
                    issued = cache.pop(expert, None)
                    if issued is not None:
                        counts["used"] += 1
                        if phase == "verify" and i == 0 and issued == rnd:
                            counts["first"] += 1
                while len(cache) + len(tile) > slots:
                    cache.pop(next(iter(cache)))
                cache.update(dict.fromkeys(tile))
        if phase == "draft":
            for name, table in tables.items():
                if table is not None:
                    stats[name]["issued"] += issue(
                        caches[name], ids, tile, table, slots, budget, rnd
                    )
    return stats


def metrics(counts, tokens, expert_bytes):
    demand = sum(counts[p] for p in ("ar", "draft", "verify", "replay"))
    transfers = demand + counts["issued"]
    return dict(
        ar_loads=counts["ar"],
        draft_loads=counts["draft"],
        verify_loads=counts["verify"],
        replay_loads=counts["replay"],
        verify_routes=counts["refs"],
        verify_unique=counts["unique"],
        verify_tiled=counts["tiled"],
        routes_per_unique=ratio(counts["refs"], counts["unique"]),
        routes_per_tiled=ratio(counts["refs"], counts["tiled"]),
        draft_coverage=ratio(counts["shared"], counts["unique"]),
        issued=counts["issued"],
        first_used=counts["first"],
        first_use_fraction=ratio(counts["first"], counts["issued"]),
        later_used=counts["used"] - counts["first"],
        unused=counts["issued"] - counts["used"],
        avoided=counts["avoided"],
        induced=counts["induced"],
        demand=demand,
        transfers=transfers,
        bytes_per_token=transfers * expert_bytes / tokens,
    )


def traffic_ratios(ar_loads, transfers, draft_loads, *, decompose):
    """Hold the observed verifier traffic fixed for the draft break-even estimate."""
    target = transfers - draft_loads
    return dict(
        traffic_vs_ar=ratio(transfers, ar_loads),
        verify_replay_vs_ar=ratio(target, ar_loads) if decompose else None,
        draft_break_even=(
            ratio(ar_loads - target, draft_loads) if decompose and ar_loads else None
        ),
    )


def records(root, meta, requests, width):
    runs = [
        r
        for r in meta["runs"]
        if r["rep"] == 0 and r["width"] == width and (meta.get("synthetic") or r["cpu"])
    ]
    if len(runs) != 1:
        raise ValueError(f"Need one CPU MoE trace at width {width}, repetition 0")
    run = runs[0]
    rows = results(root, run, requests, 0, include_warmup=True)
    measured = {d["dataset_index"]: d for d in rows}
    for d in measured.values():
        phases = decode_phases(d)
        lengths = d["accepted_lengths"]
        if lengths and sum(lengths[:-1]) + len(lengths) - 1 >= len(d["tokens"]) - 1:
            raise ValueError("Speculative rounds after the output limit")
        if width and (phases["ar"] or phases["verify"] != phases["draft"]):
            raise ValueError("Use full-width traces without an AR tail")
    return measured, passes(root / run["folder"] / "routes.jsonl", requests, measured)


def replay_layers(streams, layers, capacities, budget, calibration):
    train = {il: [] for il in layers}
    tables, totals = {}, {}
    for w, events in streams:
        for idx, group in groupby(events, key=lambda item: item[0]):
            if idx < calibration:
                for _, _, phase, il, ids in group:
                    if w and il in train and phase != "replay":
                        train[il].append((idx, phase, ids))
                continue
            # Materialize one request, never the entire evaluation trace.
            request = {il: [] for il in layers}
            for _, rnd, phase, il, ids in group:
                if il in request:
                    request[il].append((rnd, phase, ids))
            for il, rows in request.items():
                if w and il not in tables:
                    full = allocation.ranking(train[il])
                    tables[il] = {
                        n: {
                            "demand": None,
                            "prefetch": full,
                            "first-tile": allocation.ranking(train[il], first_tile_slots=n),
                        }
                        for n in capacities
                    }
                    train[il].clear()
                for n in capacities:
                    arms = tables[il][n] if w else {"demand": None}
                    for name, counts in play(rows, n, budget, arms).items():
                        totals.setdefault((n, w, name, il), Counter()).update(counts)
    return totals


def read_trace(root, width, calibration, block_only=False):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    if not meta["trace"] or meta["rollback"] or width < 2:
        raise ValueError("Expected a block trace with rollback=0")
    active = [r for r in requests if r["dataset_index"] >= 0]
    if [r["dataset_index"] for r in active] != list(range(len(active))):
        raise ValueError("Expected consecutive request indices")
    if not 0 < calibration < len(active):
        raise ValueError("Need calibration and held-out requests")
    prompts = {tuple(r["tokens"]) for r in active[:calibration]}
    if not meta.get("synthetic") and any(
        tuple(r["tokens"]) in prompts for r in active[calibration:]
    ):
        raise ValueError("Calibration and evaluation prompts overlap")

    block, routes = records(root, meta, requests, width)
    tokens = sum(len(block[i]["tokens"]) - 1 for i in range(calibration, len(active)))
    if tokens == 0:
        raise ValueError("No held-out decode tokens")
    streams = [(width, routes)]
    if not block_only:
        ar, ar_routes = records(root, meta, requests, 0)
        for i in range(calibration, len(active)):
            if ar[i]["tokens"] != block[i]["tokens"]:
                raise ValueError(f"AR and block outputs differ at request {i}")
        streams.append((0, ar_routes))

    return meta, tokens, len(active) - calibration, streams


def study(
    root, out, width, layers, capacities, budget, calibration, expert_bytes, block_only=False
):
    if not (8 <= min(capacities) <= max(capacities) <= 256 and 0 < budget <= min(capacities)):
        raise ValueError("Use 8..256 slots and a positive budget fitting every capacity")
    if expert_bytes < 1:
        raise ValueError("Use a positive expert stride")
    meta, tokens, evaluation, streams = read_trace(root, width, calibration, block_only)
    capacities = sorted(set(capacities))
    totals = replay_layers(streams, layers, capacities, budget, calibration)
    by_layer, summary, merged = [], [], {}
    for (n, w, name, il), counts in sorted(totals.items()):
        row = dict(slots=n, width=w, policy=name, layer=il, tokens=tokens)
        by_layer.append(dict(row, **metrics(counts, tokens, expert_bytes)))
        merged.setdefault((n, w, name), Counter()).update(counts)
    for (n, w, name), counts in merged.items():
        stats = metrics(counts, tokens, expert_bytes)
        ar = merged.get((n, 0, "demand"))
        summary.append(
            dict(
                slots=n,
                width=w,
                policy=name,
                tokens=tokens,
                **stats,
                **traffic_ratios(
                    ar["ar"] if ar else None,
                    stats["transfers"],
                    stats["draft_loads"],
                    decompose=w > 0 and name == "demand",
                ),
            )
        )

    out.mkdir(parents=True)
    params = dict(
        synthetic=bool(meta.get("synthetic")),
        seed=meta.get("seed"),
        kept=meta.get("kept"),
        model_sha256=meta.get("model_sha256"),
        commit=meta.get("commit"),
        width=width,
        layers=layers,
        capacities=capacities,
        budget=budget,
        calibration=calibration,
        evaluation=evaluation,
        expert_bytes=expert_bytes,
        paired_ar=not block_only,
        timing=False,
    )
    (out / "manifest.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_csv(out / "layers.csv", by_layer)
    write_csv(out / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--layers", nargs="+", default=["all"])
    p.add_argument("--slots", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--budget", type=int, default=2)
    p.add_argument("--calibration", type=int, default=6)
    p.add_argument("--expert-bytes", type=int, default=786432)
    p.add_argument("--block-only", action="store_true", help="Analyze older traces without AR")
    args = p.parse_args()
    study(
        args.root,
        args.out,
        args.width,
        allocation.selected_layers(args.layers),
        args.slots,
        args.budget,
        args.calibration,
        args.expert_bytes,
        args.block_only,
    )
