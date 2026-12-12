"""Replay identical synthetic routes through real buffered file reads and a CPU device-cache model."""

import argparse
from contextlib import contextmanager
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from hashlib import blake2b
import json
from pathlib import Path
import random
from statistics import mean, median
import tempfile
from time import perf_counter

from clover_offload.models.allocation import tiles
from clover_offload.replay.demo import route
from clover_offload.studies.report import write_csv
from clover_offload.models.storage import HostCache, Tensor


def digest(data):
    return blake2b(data, digest_size=16).digest()


def fixture(path, layers, size, seed):
    rng = random.Random(seed)
    layout, expected = {}, {}
    with path.open("xb") as f:
        for layer in layers:
            layout[layer] = Tensor(f.tell(), size)
            for e in range(256):
                payload = rng.randbytes(size)
                expected[layer, e] = digest(payload)
                f.write(payload)
    return layout, expected


def workload(seed, layers, rounds, width):
    rng = random.Random(seed)
    for step in range(rounds):
        for phase in ("draft", "verify"):
            for layer in layers:
                _, rows = route(rng, layer, step % 3, phase, width)
                yield layer, [e for row in rows for e in row]


def replay_step(events, width, *, device, worker, host, slots, expected):
    """Replay forward sweeps without evicting application caches between rounds."""
    copies = batches = accesses = 0
    previous = asdict(host.stats)
    for il, ids in events:
        cache = device[il]
        for start in range(0, len(ids), width * 8):
            block = ids[start : start + width * 8]
            for batch in tiles(block, slots):
                batches += 1
                accesses += len(batch)
                missing = [e for e in batch if e not in cache]
                if missing:
                    future = worker.submit(host.fetch, il, missing)
                    copies += len(missing)
                # Pins are removed from the victim set while the worker reads misses.
                pinned = {e: cache.pop(e) for e in batch if e in cache}
                while len(cache) + len(batch) > slots:
                    cache.pop(next(iter(cache)))
                if missing:
                    pinned.update(future.result())
                for e in batch:
                    cache[e] = pinned[e]
                    if expected is not None and digest(cache[e]) != expected[il, e]:
                        raise ValueError(f"Wrong payload at layer {il}, expert {e}")
    counts = asdict(host.stats)
    for name in ("dram_hits", "file_experts", "file_reads", "file_bytes"):
        counts[name] -= previous[name]
    if copies != counts["file_experts"] + counts["dram_hits"]:
        raise ValueError("Device and host counters disagree")
    return dict(batches=batches, device_loads=copies, accesses=accesses, **counts)


@contextmanager
def open_replay(path, layout, slots, dram, read_limit, expected=None):
    device = {il: {} for il in layout}
    with path.open("rb", buffering=0) as source, ThreadPoolExecutor(max_workers=1) as worker:
        host = HostCache(source, layout, dram, read_limit)
        worker.submit(lambda: None).result()
        yield partial(
            replay_step, device=device, worker=worker, host=host, slots=slots, expected=expected
        )


def replay(path, layout, events, width, slots, dram, read_limit, expected=None):
    with open_replay(path, layout, slots, dram, read_limit, expected) as step:
        begin = perf_counter()
        stats = step(events, width)
        stats["seconds"] = perf_counter() - begin
    stats.pop("accesses")
    return stats


def run(args):
    if not (
        8 <= args.slots <= 256
        and args.dram_mib >= 0
        and args.read_kib >= 0
        and min(args.rounds, args.repeats, args.width, args.expert_kib) > 0
    ):
        raise ValueError("Invalid cache or workload parameters")
    layers = [0, 12]
    size = args.expert_kib * 1024
    dram = args.dram_mib * 2**20
    limit = args.read_kib * 1024
    events = list(workload(args.seed, layers, args.rounds, args.width))
    groups = [
        ("token", 1, dram, size),
        ("block", args.width, dram, size),
        ("merged", args.width, dram, limit),
        ("no_dram", args.width, 0, limit),
    ]
    args.out.mkdir(parents=True)
    records, summary = [], []
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        path = Path(folder) / "experts.bin"
        layout, expected = fixture(path, layers, size, args.seed)
        # Verify every tile before timing. Rotated runs start with cold application caches.
        checked = {
            name: replay(path, layout, events, w, args.slots, d, r, expected)
            for name, w, d, r in groups
        }
        for rep in range(args.repeats):
            shift = rep % len(groups)
            for name, w, d, r in groups[shift:] + groups[:shift]:
                row = replay(path, layout, events, w, args.slots, d, r)
                if any(v != checked[name][k] for k, v in row.items() if k != "seconds"):
                    raise ValueError("Replay counters changed during timing")
                records.append(dict(group=name, rep=rep, **row))
        if any(
            checked["block"][key] != checked["merged"][key]
            for key in ("file_bytes", "device_loads", "dram_hits", "file_experts")
        ):
            raise ValueError("Coalescing changed cache semantics")
        for name, _, _, _ in groups:
            values = [r["seconds"] for r in records if r["group"] == name]
            stats = checked[name]
            del stats["seconds"]
            summary.append(dict(group=name, **stats, median_ms=1000 * median(values)))
    config = dict(
        vars(args),
        out=str(args.out),
        layers=layers,
        synthetic=True,
        os_page_cache=True,
        device="CPU reference",
        verified=True,
    )
    (args.out / "manifest.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_csv(args.out / "runs.csv", records)
    write_csv(args.out / "summary.csv", summary)
    print((args.out / "summary.csv").read_text(encoding="utf-8"))


def summarize(root, seeds):
    """Average the per-seed medians, keeping each raw run alongside the result."""
    groups = {}
    for seed in seeds:
        with (root / str(seed) / "summary.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                groups.setdefault(row["group"], []).append(row)
    rows = []
    for name, trials in groups.items():

        def average(field):
            return mean(float(t[field]) for t in trials)

        rows.append(
            dict(
                group=name,
                seeds=len(trials),
                device_loads=average("device_loads"),
                file_reads=average("file_reads"),
                file_mib=average("file_bytes") / 2**20,
                mean_median_ms=average("median_ms"),
            )
        )
    write_csv(root / "io_summary.csv", rows)
    print((root / "io_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, nargs="+", default=[19])
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--expert-kib", type=int, default=64)
    p.add_argument("--dram-mib", type=int, default=6)
    p.add_argument("--read-kib", type=int, default=1024)
    args = p.parse_args()
    if len(args.seed) == 1:
        args.seed = args.seed[0]
        run(args)
    else:
        args.out.mkdir(parents=True)
        for seed in args.seed:
            trial = argparse.Namespace(**vars(args))
            trial.seed, trial.out = seed, args.out / str(seed)
            run(trial)
        summarize(args.out, args.seed)
