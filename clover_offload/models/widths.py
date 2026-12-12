"""Build fixed per-width cost priors from a separate calibration set."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from clover_offload.models.offload import Config
from clover_offload.replay.replay import passes, update
from clover_offload.studies.report import results


def profile(events, lengths, width, capacity, cfg):
    """Closed-loop decoding learns acceptance later. Only calibration IDs enter this LRU."""
    seen = Counter()
    caches = defaultdict(dict)
    prev = None
    for idx, _, phase, layer, ids in events:
        if idx != prev:
            caches.clear()
            prev = idx
        seen["accesses"] += len(set(ids))
        seen["misses"] += update(caches[layer], ids, capacity, "lru", ())
        seen["compute"] += getattr(cfg, phase + "_us")
    rounds = len(lengths)
    if not rounds or not seen["accesses"] or not seen["compute"]:
        raise ValueError(
            "Calibration requires nonempty speculative rounds and positive compute cost"
        )
    success = sum(lengths)
    rejected = sum(n < width - 1 for n in lengths)
    return dict(
        width=width,
        compute_us=seen["compute"] / rounds,
        accesses=seen["accesses"] / rounds,
        hit_rate=1 - seen["misses"] / seen["accesses"],
        hidden_us=0.0,
        continuation=(success + 1) / (success + rejected + 2),
    )


def build(root, output, capacity, cfg, calibration=None):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    if not meta["trace"] or meta["rollback"] or not 1 <= capacity <= 256:
        raise ValueError("Use fixed-width rollback=0 traces and 1..256 slots per layer")
    count = sum(r["dataset_index"] >= 0 for r in requests)
    limit = count if calibration is None else calibration
    if not 0 < limit <= count:
        raise ValueError("Calibration size outside available requests")
    costs = {"cpu": {}, "gpu": {}}
    reference = None
    for run in meta["runs"]:
        if run["rep"] != 0:
            continue
        measured = {
            r["dataset_index"]: r for r in results(root, run, requests, 0, include_warmup=True)
        }
        tokens = {i: d["tokens"] for i, d in measured.items() if 0 <= i < limit}
        if reference is not None and reference != tokens:
            raise ValueError(f"Calibration token mismatch in {run['name']}")
        reference = tokens
        w = run["width"]
        if not w:
            continue
        stream = passes(root / run["folder"] / "routes.jsonl", requests, measured)
        events = (event for event in stream if event[0] < limit)
        lengths = [n for i, d in measured.items() if 0 <= i < limit for n in d["accepted_lengths"]]
        place = "cpu" if run["cpu"] else "gpu"
        costs[place][w] = profile(events, lengths, w, capacity, cfg)
    widths = sorted(costs["gpu"])
    if len(widths) < 2 or widths != sorted(costs["cpu"]):
        raise ValueError("Need matched CPU and GPU calibration runs at two or more widths")
    output.mkdir(parents=True)
    for placement, by_width in costs.items():
        lines = ["\t".join(str(v) for v in by_width[w].values()) for w in widths]
        (output / f"{placement}.tsv").write_text("\n".join(lines) + "\n", encoding="ascii")
    params = dict(
        model_sha256=meta["model_sha256"],
        widths=widths,
        capacity=capacity,
        calibration=limit,
        transfer_us=cfg.transfer_us,
        config=vars(cfg),
        profiles=costs,
    )
    (output / "profile.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(output / "profile.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capacity", type=int, default=64)
    p.add_argument("--calibration", type=int)
    p.add_argument("--bandwidth-gbps", type=float, default=24)
    p.add_argument("--expert-bytes", type=int, default=786432)
    p.add_argument("--setup-us", type=float, default=2)
    args = p.parse_args()
    build(
        args.root,
        args.out,
        args.capacity,
        Config(
            expert_bytes=args.expert_bytes,
            bandwidth_gbps=args.bandwidth_gbps,
            setup_us=args.setup_us,
        ),
        args.calibration,
    )
