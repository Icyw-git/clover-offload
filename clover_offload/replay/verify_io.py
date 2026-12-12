"""Replay verification schedules against real files and synthetic expert routes."""

import argparse
from pathlib import Path
import random
import tempfile

from clover_offload.replay.demo import route
from clover_offload.replay.io_replay import fixture, replay
from clover_offload.studies.report import verification_work, write_csv
from clover_offload.studies.verify_study import arms


LAYERS = (0, 12)


def workload(seed, width):
    """One sequence per seed. Exercise each possible stop once in shuffled order."""
    rng = random.Random(seed)
    stops = list(range(width))
    rng.shuffle(stops)
    for i, stop in enumerate(stops):

        def sweep(phase):
            return [(layer, route(rng, layer, i % 3, phase, width)[1]) for layer in LAYERS]

        yield stop, sweep("draft"), sweep("verify")


def events(rounds, width, chunk, rollback):
    """The entire layer stack runs before the next verifier chunk begins."""
    step = chunk or width
    for n, draft, verify in rounds:
        work, _ = verification_work([n], [width], chunk, rollback)
        for layer, rows in draft:
            yield layer, flatten(rows)
        for first in range(0, work["rows"], step):
            for layer, rows in verify:
                yield layer, flatten(rows[first : first + step])
        if work["replay_rows"]:
            # Hold routing fixed: causal replay consumes the same prefix.
            for layer, rows in verify:
                yield layer, flatten(rows[: work["replay_rows"]])


def flatten(rows):
    return [expert for token in rows for expert in token]


def run(out, width, chunks, slots, expert_kib, dram_kib, seeds):
    if not 8 <= slots <= 256 or min(dram_kib) < 0 or expert_kib < 1:
        raise ValueError("Invalid cache or expert size")
    records = []
    size = expert_kib * 1024
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        path = Path(folder) / "weights.bin"
        layout, hashes = fixture(path, LAYERS, size, 19)
        for seed in seeds:
            rounds = list(workload(seed, width))
            kept = sum(n + 1 for n, _, _ in rounds)
            for rollback in (False, True):
                for _, chunk in arms([width], chunks):
                    schedule = list(events(rounds, width, chunk, rollback))
                    rows = sum(len(ids) // 8 for _, ids in schedule) // len(LAYERS)
                    for dram in dram_kib:
                        stats = replay(
                            path, layout, schedule, width, slots, dram * 1024, 16 * size, hashes
                        )
                        # Hash checking and OS page cache make these timings unsuitable for comparison.
                        stats.pop("seconds")
                        records.append(
                            dict(
                                seed=seed,
                                width=width,
                                chunk=chunk,
                                rollback=rollback,
                                layers=len(LAYERS),
                                slots_per_layer=slots,
                                expert_kib=expert_kib,
                                dram_kib=dram,
                                committed_inputs=kept,
                                rows_per_layer=rows,
                                **stats
                            )
                        )
    write_csv(out / "synthetic_io.csv", records)
    summary = []
    for rollback in (False, True):
        for dram in dram_kib:
            for _, chunk in arms([width], chunks):
                group = [
                    r
                    for r in records
                    if (r["rollback"], r["dram_kib"], r["chunk"]) == (rollback, dram, chunk)
                ]

                def total(key):
                    return sum(r[key] for r in group)

                summary.append(
                    dict(
                        width=width,
                        rollback=rollback,
                        dram_kib=dram,
                        chunk=chunk,
                        seeds=len(group),
                        inputs=total("committed_inputs"),
                        rows_per_layer=total("rows_per_layer"),
                        batches=total("batches"),
                        device_loads=total("device_loads"),
                        file_reads=total("file_reads"),
                        file_bytes=total("file_bytes"),
                        file_bytes_per_input=total("file_bytes") / total("committed_inputs"),
                    )
                )
    write_csv(out / "synthetic_io_summary.csv", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, choices=range(2, 33), default=16)
    p.add_argument("--chunks", type=int, nargs="+", choices=range(1, 32), default=[1, 2, 4, 8])
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--expert-kib", type=int, default=4)
    p.add_argument("--dram-kib", type=int, nargs="+", default=[0, 256, 1024])
    p.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    args = p.parse_args()
    run(**vars(args))
