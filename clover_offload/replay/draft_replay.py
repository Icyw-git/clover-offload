"""Counterfactual traffic on fixed top-8 traces. No logits or acceptance prediction."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import random
import tempfile

from clover_offload.models import allocation
from clover_offload.replay import demo
from clover_offload.studies.report import write_csv
from clover_offload.replay.reuse import read_trace


def select(ids, k, resident=None):
    """Choose a subset per token using only the cache snapshot at draft entry."""
    if k == 8:
        return ids
    selected = []
    for start in range(0, len(ids), 8):
        row = ids[start : start + 8]
        if resident is not None:
            # Prefer hits, retaining original rank order within the selected subset.
            ranked = sorted(range(8), key=lambda j: row[j] not in resident)
            selected.extend(row[j] for j in sorted(ranked[:k]))
        else:
            selected.extend(row[:k])
    return selected


def access(cache, ids, k, slots, protected):
    loads = 0
    for tile in allocation.tiles(ids, slots, k):
        before = len(cache)
        for e in tile:
            cache.pop(e, None)
        loads += len(tile) - (before - len(cache))
        while len(cache) + len(tile) > slots:
            victim = next(iter(cache))
            if victim in protected:
                victim = next((e for e in cache if e not in protected), victim)
            del cache[victim]
        cache.update(dict.fromkeys(tile))
    return loads


def play(rows, slots, k, prefer_hits=False, protect=False):
    """Cold start for one layer and request. All verify and replay rows remain top-8."""
    cache = {}
    last_verify = set()
    counts = Counter()
    for phase, ids in rows:
        if phase == "draft":
            chosen = select(ids, k, cache if prefer_hits else None)
            counts["draft"] += access(cache, chosen, k, slots, last_verify)
        else:
            counts[phase] += access(cache, ids, 8, slots, ())
            if phase == "verify" and protect:
                last_verify = set(ids)
    return counts


def replay(streams, calibration, slots, candidates, shuffle=None):
    totals = defaultdict(Counter)
    for width, events in streams:
        for idx, group in groupby(events, key=lambda item: item[0]):
            if idx < calibration:
                continue
            layers = defaultdict(list)
            for _, _, phase, il, ids in group:
                if phase == "draft" and shuffle is not None:
                    # The fixture puts shared experts first. Randomize rank once for all arms.
                    ids = [
                        e for i in range(0, len(ids), 8) for e in shuffle.sample(ids[i : i + 8], 8)
                    ]
                layers[il].append((phase, ids))
            for rows in layers.values():
                for n in slots:
                    if not width:
                        totals[n, 0, False, False].update(play(rows, n, 8))
                        continue
                    for k in candidates:
                        for hits in [False] if k == 8 else [False, True]:
                            for protect in (False, True):
                                totals[n, k, hits, protect].update(play(rows, n, k, hits, protect))
    return totals


def summarize(totals, tokens):
    for (slots, k, hits, protect), counts in sorted(totals.items()):
        ar = totals[slots, 0, False, False]["ar"]
        full = totals[slots, 8, False, False].total()
        yield dict(
            slots=slots,
            draft_k=k,
            prefer_hits=hits,
            protect_verify=protect,
            tokens=tokens,
            draft_loads=counts["draft"],
            verify_loads=counts["verify"],
            replay_loads=counts["replay"],
            ar_loads=counts["ar"],
            transfers=counts.total(),
            transfers_per_token=counts.total() / tokens,
            traffic_vs_ar=counts.total() / ar,
            traffic_vs_full=counts.total() / full,
        )


def run(root, out, width, slots, candidates, calibration):
    if min(slots) < 8 or max(slots) > 256:
        raise ValueError("Each layer needs 8..256 slots")
    slots = sorted(set(slots))
    candidates = sorted({8, *candidates})
    out.mkdir(parents=True)
    params = dict(
        width=width,
        slots=slots,
        draft_k=candidates,
        calibration=calibration,
        fixed_routes=True,
        fixed_acceptance=True,
    )
    records = []
    if root:
        meta, tokens, _, streams = read_trace(root, width, calibration)
        params.update(
            synthetic=bool(meta.get("synthetic")),
            commit=meta.get("commit"),
            model_sha256=meta.get("model_sha256"),
            source=str(root.resolve()),
        )
        records.extend(summarize(replay(streams, calibration, slots, candidates), tokens))
    else:
        if width != 8 or calibration != 6:
            raise ValueError("The paired fixture uses width 8 and six calibration requests")
        seeds = [19, 20, 21]
        params.update(synthetic=True, seeds=seeds, shuffled_draft=True)
        for kept in (2, 4, 8):
            combined = defaultdict(Counter)
            tokens = 0
            for seed in seeds:
                with tempfile.TemporaryDirectory(dir=out) as folder:
                    trace = Path(folder) / "trace"
                    demo.create(trace, seed, kept=kept)
                    _, decoded, _, streams = read_trace(trace, width, calibration)
                    rows = replay(streams, calibration, slots, candidates, random.Random(seed))
                    tokens += decoded
                    for key, counts in rows.items():
                        combined[key].update(counts)
            records.extend(dict(kept=kept, **r) for r in summarize(combined, tokens))

    (out / "manifest.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_csv(out / "draft_traffic.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--routes", type=Path, help="Paired top-8 block and AR trace directory")
    group.add_argument("--demo", action="store_true", help="Use synthetic paired routes")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slots", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--calibration", type=int, default=6)
    p.add_argument("--draft-k", type=int, nargs="+", choices=range(1, 8), default=[2, 4, 6])
    args = p.parse_args()
    run(args.routes, args.out, args.width, args.slots, args.draft_k, args.calibration)
