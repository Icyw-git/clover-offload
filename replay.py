"""Replay routed expert IDs in execution order. No time or bandwidth assumptions."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from report import ratio, results, write_csv


def passes(path, requests, measured, layers=40):
    """Decode complete forward sweeps. Fail on missing layers rather than guessing stages."""
    with path.open(encoding="utf-8") as f:
        lines = iter(map(json.loads, f))
        for ordinal, req in enumerate(requests):
            idx = req["dataset_index"]
            d = measured[idx]
            width = d["width"]
            lengths = d["accepted_lengths"] if width else [0] * (len(d["tokens"]) - 1)
            for rnd, accepted in enumerate(lengths):
                if next(lines, None) != {"request": ordinal, "round": rnd}:
                    raise ValueError(f"{path}: expected request {ordinal}, round {rnd}")
                phases = [("draft", width), ("verify", width)] if width else [("ar", 1)]
                if width and not d["rollback"] and accepted + 1 < width:
                    phases.append(("replay", accepted + 1))
                for phase, count in phases:
                    for layer in range(layers):
                        record = next(lines, None)
                        if (
                            not isinstance(record, list)
                            or record[0] != layer
                            or len(record[1]) != count
                        ):
                            raise ValueError(
                                f"{path}: incomplete {phase} at {ordinal}/{rnd}/{layer}"
                            )
                        ids = [e for row in record[1] for e in row]
                        if len(ids) != count * 8 or any(e < 0 or e >= 256 for e in ids):
                            raise ValueError(f"{path}: expected Clover top-8 routing")
                        if idx >= 0:
                            yield idx, rnd, phase, layer, ids
        if next(lines, None) is not None:
            raise ValueError(f"{path}: unexpected extra routes")


def update(cache, ids, capacity, policy, hot):
    # A fused layer consumes each distinct expert once. Eviction happens after this access.
    unique = set(ids)
    if policy == "static":
        return len(unique - hot)
    missing = unique - cache.keys()
    if policy == "frequency":
        # Prefer experts used by more positions in this pass. Ties follow last use.
        counts = Counter(ids)
        last = {e: i for i, e in enumerate(ids)}
        order = sorted(unique, key=lambda e: (counts[e], last[e]))
    else:
        order = ids
    for e in order:
        cache.pop(e, None)
        cache[e] = None
    while len(cache) > capacity:
        del cache[next(iter(cache))]
    return len(missing)


def simulate(events, capacities, calibration, emitted):
    """Hold out calibration requests. Start dynamic caches cold for each test request."""
    policies = ("static", "lru", "frequency")
    frequencies = defaultdict(Counter)
    stats = defaultdict(Counter)
    layers = defaultdict(Counter)
    test_tokens = 0
    hot = {}
    for idx, request in groupby(events, key=lambda event: event[0]):
        if idx < calibration:
            for _, _, _, layer, ids in request:
                frequencies[layer].update(ids)
            continue
        test_tokens += emitted[idx]
        caches = defaultdict(dict)
        if not hot:
            hot = {
                (layer, cap): {e for e, _ in freq.most_common(cap)}
                for layer, freq in frequencies.items()
                for cap in capacities
            }
        drafts = {}
        for _, _, phase, layer, ids in request:
            unique = set(ids)
            layer_stats = layers[layer, phase]
            layer_stats["passes"] += 1
            layer_stats["unique"] += len(unique)
            layer_stats["routes"] += len(ids)
            if phase == "draft":
                drafts[layer] = unique
            if phase == "verify":
                layer_stats["overlap"] += len(unique & drafts[layer])
            for cap in capacities:
                for policy in policies:
                    row = stats[cap, policy]
                    cache = caches[cap, policy, layer]
                    misses = update(cache, ids, cap, policy, hot.get((layer, cap), frozenset()))
                    row["accesses"] += len(unique)
                    row["misses"] += misses
                    row[phase] += misses
    if not test_tokens:
        raise ValueError("Need emitted decode tokens after calibration")
    coverage = ratio(
        sum(s["overlap"] for s in layers.values()),
        sum(s["unique"] for (_, phase), s in layers.items() if phase == "verify"),
    )
    by_layer = [
        dict(
            layer=layer,
            phase=phase,
            passes=s["passes"],
            mean_unique=s["unique"] / s["passes"],
            routes_per_expert=s["routes"] / s["unique"],
            draft_verify_coverage=s["overlap"] / s["unique"] if phase == "verify" else None,
        )
        for (layer, phase), s in sorted(layers.items())
    ]
    cache_rows = [
        dict(
            capacity_per_layer=cap,
            policy=policy,
            emitted=test_tokens,
            accesses=r["accesses"],
            misses=r["misses"],
            misses_per_token=r["misses"] / test_tokens,
            ar_misses=r["ar"],
            draft_misses=r["draft"],
            verify_misses=r["verify"],
            replay_misses=r["replay"],
            draft_verify_coverage=coverage,
        )
        for (cap, policy), r in sorted(stats.items())
    ]
    return cache_rows, by_layer


def replay(root, calibration, capacities):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not meta["trace"] or calibration < 1 or any(c < 1 or c > 256 for c in capacities):
        raise ValueError("Need a trace, positive calibration count and capacities from 1 to 256")
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    rows, layers = [], []
    for run in meta["runs"]:
        folder = root / run["folder"]
        measured = {
            d["dataset_index"]: d
            for d in results(root, run, requests, meta["rollback"], include_warmup=True)
        }
        events = passes(folder / "routes.jsonl", requests, measured)
        emitted = {i: len(d["tokens"]) - 1 for i, d in measured.items()}
        cache_rows, layer_rows = simulate(
            events, list(dict.fromkeys(capacities)), calibration, emitted
        )
        keys = dict(group=run["name"], rep=run["rep"])
        rows.extend(keys | row for row in cache_rows)
        layers.extend(keys | row for row in layer_rows)
    write_csv(root / "cache.csv", rows)
    write_csv(root / "layers.csv", layers)
    print(root / "cache.csv", root / "layers.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--calibration", type=int, default=6)
    parser.add_argument("--capacity", type=int, nargs="+", default=[64, 128, 192])
    args = parser.parse_args()
    replay(args.root, args.calibration, args.capacity)
