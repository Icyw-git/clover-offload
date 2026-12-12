"""Plan per-layer expert weight caches from demand-only route replay."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from clover_offload.models.offload import DraftPredictor
from clover_offload.replay import replay
from clover_offload.studies import report


def selected_layers(values):
    ids = list(range(40)) if values == ["all"] else list(map(int, values))
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(range(40)):
        raise ValueError("Select unique Clover layers 0..39 or all")
    return sorted(ids)


def observations(root, width, layers, count, *, synthetic=False):
    """Keep held-out routes separate and load them only for synthetic replay."""
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not meta["trace"] or bool(meta.get("synthetic")) != synthetic or meta["rollback"]:
        raise ValueError("Expected matching trace source with rollback=0")
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    run = next(
        (
            r
            for r in meta["runs"]
            if (synthetic or r["cpu"]) and r["width"] == width and r["rep"] == 0
        ),
        None,
    )
    if not run or width <= 0:
        raise ValueError(f"Missing block calibration trace at width {width}")
    measured = {
        d["dataset_index"]: d for d in report.results(root, run, requests, 0, include_warmup=True)
    }
    heldout = [r for r in requests if r["dataset_index"] >= count]
    training = [r for r in requests if 0 <= r["dataset_index"] < count]
    if not heldout or count < 1 or len(training) != count:
        raise ValueError("Need calibration and held-out requests")
    prompts = {tuple(r["tokens"]) for r in training}
    if not synthetic and any(tuple(r["tokens"]) in prompts for r in heldout):
        raise ValueError("Need non-overlapping calibration and held-out requests")
    trace = {il: [] for il in layers}
    test = {il: [] for il in layers}
    for idx, _, phase, il, ids in replay.passes(
        root / run["folder"] / "routes.jsonl", requests, measured
    ):
        if idx >= count and not synthetic:
            break
        if il in trace:
            split = trace if idx < count else test
            split[il].append((idx, phase, ids))
    return trace, test, heldout, meta


def ranking(events, *, first_tile_slots=None):
    """Learn from draft/verify pairs. Optionally target the first GGML tile only."""
    model = DraftPredictor()
    for _, phase, ids in events:
        if phase == "draft":
            draft = ids
        elif phase == "verify":
            if first_tile_slots is not None:
                ids = next(tiles(ids, first_tile_slots))
            model.fit(draft, ids)
    if not model.pairs:
        raise ValueError("No matched draft and verify observations in calibration split")
    return model.ranking_table()


def tiles(ids, slots, k=8):
    """Yield first-use-ordered expert IDs for each maximal whole-token tile."""
    batch = {}
    for i in range(0, len(ids), k):
        token = ids[i : i + k]
        if len(batch) + len(set(token).difference(batch)) > slots:
            yield tuple(batch)
            batch.clear()
        batch.update(dict.fromkeys(token))
    if batch:
        yield tuple(batch)


def demand_loads(events, slots):
    """Mirror batch_tokens and RoutedBatch. Distinct IDs touch LRU in first-use order."""
    if slots < 8:
        raise ValueError("Need room for a whole top-8 token")
    cache = {}
    previous = None
    loads = 0
    for idx, _, ids in events:
        if idx != previous:
            cache.clear()
            previous = idx
        for batch in tiles(ids, slots):
            # Remove all hits before eviction, so no missing ID can evict a pinned hit.
            before = len(cache)
            for e in batch:
                cache.pop(e, None)
            loads += len(batch) - (before - len(cache))
            while len(cache) + len(batch) > slots:
                cache.pop(next(iter(cache)))
            cache.update(dict.fromkeys(batch))
    return loads


def uniform(sizes, limit):
    # Water fill in slots. Resolve partial rounds in layer order, skipping unaffordable slots.
    slots = {il: 8 for il in sizes}
    left = limit - 8 * sum(sizes.values())
    if left < 0:
        raise ValueError(f"Need at least {8 * sum(sizes.values())} bytes for top-8")
    for _ in range(8, 256):
        if left < min(sizes.values()):
            break
        for il, size in sizes.items():
            if size <= left:
                slots[il] += 1
                left -= size
    return slots


def optimize(costs, sizes, limit, baseline):
    """Multiple-choice knapsack. Prune plans dominated in both bytes and objective."""
    states = {0: (0, 0, ())}
    for il, curve in costs.items():
        candidates = {}
        for used, (traffic, deviation, plan) in states.items():
            for n, transferred in curve.items():
                new = used + n * sizes[il]
                if new > limit:
                    continue
                choice = (traffic + transferred, deviation + abs(n - baseline[il]), plan + (n,))
                if new not in candidates or choice < candidates[new]:
                    candidates[new] = choice
        states = {}
        best = None
        for used, value in sorted(candidates.items()):
            if best is None or value[:2] < best:
                states[used] = value
                best = value[:2]
    return dict(zip(costs, min(states.values())[2], strict=True))


@dataclass
class Plan:
    sizes: dict
    limit: int
    uniform: dict
    tuned: dict
    costs: dict

    def rows(self):
        for il, size in self.sizes.items():
            u, t = self.uniform[il], self.tuned[il]
            yield dict(
                layer=il,
                bytes_per_expert=size,
                uniform_slots=u,
                tuned_slots=t,
                uniform_cache_bytes=u * size,
                tuned_cache_bytes=t * size,
                uniform_calibration_bytes=self.costs[il][u],
                tuned_calibration_bytes=self.costs[il][t],
            )


def allocate(trace, sizes, limit, *, curves=None):
    if not sizes or any(n <= 0 for n in sizes.values()):
        raise ValueError("Missing or invalid expert stride")
    base = uniform(sizes, limit)
    spare = limit - 8 * sum(sizes.values())
    if curves is None:
        curves = {il: {} for il in sizes}
    costs = {}
    for il, size in sizes.items():
        upper = min(256, 8 + spare // size)
        grid = sorted(set(range(8, upper + 1, 8)) | {base[il], upper})
        for n in grid:
            if n not in curves[il]:
                curves[il][n] = demand_loads(trace[il], n) * size
        costs[il] = {n: curves[il][n] for n in grid}
    return Plan(sizes, limit, base, optimize(costs, sizes, limit, base), costs)


def sweep(trace, test, sizes, budgets):
    # Reuse calibration curves within one trace. Never fit on held-out routes.
    curves = {il: {} for il in sizes}
    for mib in budgets:
        plan = allocate(trace, sizes, mib * 2**20, curves=curves)
        rows = list(plan.rows())
        result = dict(cache_mib=mib)
        for name, slots in [("uniform", plan.uniform), ("tuned", plan.tuned)]:
            for row in rows:
                il = row["layer"]
                row[name + "_heldout_bytes"] = demand_loads(test[il], slots[il]) * sizes[il]
            for field in ("cache_bytes", "calibration_bytes", "heldout_bytes"):
                key = name + "_" + field
                result[key] = sum(r[key] for r in rows)
        saved = result["uniform_heldout_bytes"] - result["tuned_heldout_bytes"]
        result["saved_fraction"] = report.ratio(saved, result["uniform_heldout_bytes"])
        yield result, rows


def demo(args):
    layers = selected_layers(args.layers)
    trace, test, _, meta = observations(
        args.routes, args.width, layers, args.calibration, synthetic=True
    )
    sizes = dict.fromkeys(layers, args.expert_bytes)
    summaries, details = [], []
    for result, rows in sweep(trace, test, sizes, args.cache_mib):
        summaries.append(
            dict(
                synthetic=True,
                seed=meta["seed"],
                width=args.width,
                calibration=args.calibration,
                **result,
            )
        )
        details.extend(dict(cache_mib=result["cache_mib"], **r) for r in rows)
    args.out.mkdir(parents=True)
    report.write_csv(args.out / "allocation.csv", details)
    report.write_csv(args.out / "summary.csv", summaries)
    print((args.out / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CPU-only allocation experiment on demo.py fixtures"
    )
    parser.add_argument("routes", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", nargs="+", default=["all"])
    parser.add_argument(
        "--cache-mib", type=int, nargs="+", default=[240, 480, 720, 960, 1440, 1920, 2880, 3840]
    )
    parser.add_argument("--expert-bytes", type=int, default=786432)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--calibration", type=int, default=6)
    demo(parser.parse_args())
