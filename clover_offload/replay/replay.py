"""Replay routed experts with calibrated cache policies and an explicit PCIe model."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from clover_offload.models.offload import Config, DraftPredictor, Timeline, metrics
from clover_offload.studies.report import ratio, results, write_csv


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
                        # dllm.cpp prunes non-output rows on the final layer of replay when only the boundary token needs logits.
                        allowed_rows = (
                            (count, 1) if phase == "replay" and layer == layers - 1 else (count,)
                        )
                        if (
                            not isinstance(record, list)
                            or len(record) != 2
                            or record[0] != layer
                            or len(record[1]) not in allowed_rows
                        ):
                            raise ValueError(
                                f"{path}: incomplete {phase} at {ordinal}/{rnd}/{layer}"
                            )
                        ids = [e for row in record[1] for e in row]
                        if any(len(row) != 8 for row in record[1]) or any(
                            e < 0 or e >= 256 for e in ids
                        ):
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


class Policy:
    """Private per-layer cache slots, one serialized H2D engine shared by all layers."""

    def __init__(self, name, capacity, config, hot, predictors, warm_start):
        self.name = name
        self.capacity = capacity
        self.hot = hot
        self.predictors = predictors
        self.caches = defaultdict(dict)
        if warm_start and name != "static":
            for layer, ordered_ids in hot.items():
                self.caches[layer] = dict.fromkeys(reversed(ordered_ids))
        self.link = Timeline(config)
        self.budget = config.prefetch if name == "prefetch" else 0
        if name == "bounded":
            # At most one draft layer's compute window. With this policy the link
            # always drains before the next layer can submit another transfer.
            self.budget = min(config.prefetch, int(config.draft_us / config.transfer_us))

    def access(self, phase, layer, ids, unique):
        cache = self.caches[layer]
        loads = []
        if phase == "draft" and self.name in ("retain", "prefetch", "bounded"):
            misses = len(unique - cache.keys())
            kept, loads = self.predictors[layer].rank(ids, cache, self.capacity, self.budget)
            # Reserve slots immediately, including copies still in flight.
            self.caches[layer] = dict.fromkeys(kept + loads)
        else:
            misses = update(cache, ids, self.capacity, self.name, self.hot.get(layer, frozenset()))
        self.link.stats[phase] += misses
        self.link.stats["accesses"] += len(unique)
        self.link.step(phase, layer, unique, misses, loads)


def calibrate(request, frequencies, predictors):
    drafts = {}
    for _, _, phase, layer, ids in request:
        frequencies[layer].update(ids)
        if phase == "draft":
            drafts[layer] = ids
        elif phase == "verify":
            predictors[layer].fit(drafts.pop(layer), ids)


def simulate(events, capacities, calibration, emitted, config=Config(), warm_start=False):
    frequencies = defaultdict(Counter)
    predictors = defaultdict(DraftPredictor)
    stats = defaultdict(Counter)
    layers = defaultdict(Counter)
    test_tokens = 0
    hot = {}
    for idx, request in groupby(events, key=lambda event: event[0]):
        if idx < calibration:
            calibrate(request, frequencies, predictors)
            continue
        test_tokens += emitted[idx]
        if not hot:
            for cap in capacities:
                hot[cap] = {
                    layer: dict(freq.most_common(cap)).keys() for layer, freq in frequencies.items()
                }
        names = ["static", "lru", "frequency"]
        if predictors:
            names.extend(["retain", "prefetch", "bounded"])
        policies = [
            Policy(name, cap, config, hot[cap], predictors, warm_start)
            for name in names
            for cap in capacities
        ]
        drafts = {}
        for _, _, phase, layer, ids in request:
            unique = set(ids)
            layer_stats = layers[layer, phase]
            layer_stats["passes"] += 1
            layer_stats["unique"] += len(unique)
            layer_stats["routes"] += len(ids)
            if phase == "draft":
                drafts[layer] = unique
            elif phase == "verify":
                layer_stats["overlap"] += len(unique & drafts.pop(layer))
            for policy in policies:
                policy.access(phase, layer, ids, unique)
        for policy in policies:
            stats[policy.capacity, policy.name].update(policy.link.finish())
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
            misses=r["demand"],
            misses_per_token=r["demand"] / test_tokens,
            ar_misses=r["ar"],
            draft_misses=r["draft"],
            verify_misses=r["verify"],
            replay_misses=r["replay"],
            draft_verify_coverage=coverage,
            **metrics(r, test_tokens, config),
        )
        for (cap, policy), r in sorted(stats.items())
    ]
    return cache_rows, by_layer


def replay(root, calibration, capacities, config=Config(), output=None, warm_start=False):
    output = output or root
    output.mkdir(parents=True, exist_ok=True)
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
            events, list(dict.fromkeys(capacities)), calibration, emitted, config, warm_start
        )
        keys = dict(group=run["name"], rep=run["rep"])
        rows.extend(keys | row for row in cache_rows)
        layers.extend(keys | row for row in layer_rows)
    write_csv(output / "cache.csv", rows)
    write_csv(output / "layers.csv", layers)
    params = dict(
        **vars(config),
        capacity=capacities,
        calibration=calibration,
        warm_start=warm_start,
        synthetic=meta.get("synthetic", False),
        source=str(root.resolve()),
    )
    (output / "simulation.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(output / "cache.csv", output / "layers.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--calibration", type=int, default=6)
    parser.add_argument("--capacity", type=int, nargs="+", default=[64, 128, 192])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--warm-start", action="store_true", help="Seed dynamic caches with static hot experts"
    )
    for key, default in vars(Config()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    config = Config(**{k: getattr(args, k) for k in vars(Config())})
    replay(args.root, args.calibration, args.capacity, config, args.output, args.warm_start)
