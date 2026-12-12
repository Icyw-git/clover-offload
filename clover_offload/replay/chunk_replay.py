"""Stress-test the online chunk policy with hashed file payloads and modeled time."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile

from clover_offload.studies.chunk_study import Policy, best_fixed, fit
from clover_offload.replay.io_replay import fixture, open_replay
from clover_offload.studies.report import verification_work, write_csv
from clover_offload.replay.verify_io import LAYERS, events, workload


@dataclass(frozen=True)
class Model:
    width: int = 16
    chunks: tuple = (0, 1, 2, 4, 8)
    slots: int = 16
    expert_bytes: int = 4096
    call_us: float = 25
    row_us: float = 2
    tile_us: float = 1
    copy_gbps: float = 12

    def sample(self, accepted, chunk, traffic, read_gbps):
        work, replays = verification_work([accepted], [self.width], chunk, False)
        calls = 1 + work["calls"] + replays
        rows = self.width + work["rows"] + work["replay_rows"]
        core = calls * self.call_us + rows * self.row_us + traffic["batches"] * self.tile_us
        read = traffic["file_bytes"] / (1000 * read_gbps)
        device = traffic["device_loads"] * self.expert_bytes
        wait = read + device / (1000 * self.copy_gbps)
        return dict(
            chunk=chunk,
            accepted=accepted,
            elapsed_us=core + wait,
            wait_us=wait,
            read_us=read,
            access_bytes=traffic["accesses"] * self.expert_bytes,
            device_bytes=device,
            file_bytes=traffic["file_bytes"],
            file_reads=traffic["file_reads"],
            calls=calls,
        )


def play(model, files, rounds, dram_kib, read_gbps, chunk=None, profile=None):
    path, layout, hashes = files
    policy = Policy(profile) if profile else None
    samples = []
    with open_replay(
        path, layout, model.slots, dram_kib * 1024, 16 * model.expert_bytes, hashes
    ) as step:
        for current in rounds:
            # No current-round route or acceptance data is supplied to choose().
            chosen = policy.choose() if policy else chunk
            accesses = events([current], model.width, chosen, False)
            sample = model.sample(current[0], chosen, step(accesses, model.width), read_gbps)
            samples.append(sample)
            if policy:
                policy.observe(sample)
    return samples


def summarize(rows):
    def total(key):
        return sum(row[key] for row in rows)

    return dict(
        inputs=total("accepted") + len(rows),
        calls=total("calls"),
        device_bytes=total("device_bytes"),
        file_bytes=total("file_bytes"),
        file_reads=total("file_reads"),
        modeled_us=total("elapsed_us"),
        changes=sum(a["chunk"] != b["chunk"] for a, b in zip(rows, rows[1:])),
    )


def run(out, train_seeds, test_seeds, dram_kib, read_gbps, model=Model()):
    if set(train_seeds) & set(test_seeds):
        raise ValueError("Use disjoint calibration and evaluation seeds")
    if min(read_gbps) <= 0 or min(dram_kib) < 0:
        raise ValueError("Use positive bandwidth and nonnegative cache size")
    out.mkdir(parents=True)
    manifest = dict(
        model=asdict(model),
        synthetic=True,
        rollback=False,
        layers=LAYERS,
        train_seeds=train_seeds,
        test_seeds=test_seeds,
        dram_kib=dram_kib,
        read_gbps=read_gbps,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    decisions, records, summary, profiles = [], [], [], []
    with tempfile.TemporaryDirectory(dir=out) as folder:
        path = Path(folder) / "weights.bin"
        files = (path, *fixture(path, LAYERS, model.expert_bytes, 19))
        for dram in dram_kib:
            for bandwidth in read_gbps:
                samples = {chunk: [] for chunk in model.chunks}
                for seed in train_seeds:
                    rounds = list(workload(seed, model.width))
                    for chunk in model.chunks:
                        samples[chunk].extend(
                            play(model, files, rounds, dram, bandwidth, chunk=chunk)
                        )
                calibrated = best_fixed(samples)
                profile = fit(model.width, samples)
                profiles.append(dict(dram_kib=dram, read_gbps=bandwidth, profile=profile))
                for order in ("shuffled", "clustered"):
                    condition = dict(dram_kib=dram, read_gbps=bandwidth, order=order)
                    times = {chunk: 0.0 for chunk in (*model.chunks, "adaptive")}
                    for seed in test_seeds:
                        rounds = list(workload(seed, model.width))
                        if order == "clustered":
                            rounds.sort(key=lambda r: r[0])
                        for arm in times:
                            adaptive = arm == "adaptive"
                            rows = play(
                                model,
                                files,
                                rounds,
                                dram,
                                bandwidth,
                                chunk=arm,
                                profile=profile if adaptive else None,
                            )
                            if adaptive:
                                decisions.extend(
                                    dict(**condition, seed=seed, round=i, **row)
                                    for i, row in enumerate(rows)
                                )
                            result = summarize(rows)
                            records.append(dict(**condition, seed=seed, arm=arm, **result))
                            times[arm] += result["modeled_us"]
                    best = min(model.chunks, key=times.get)
                    summary.append(
                        dict(
                            **condition,
                            calibrated_fixed=calibrated,
                            best_fixed=best,
                            modeled_vs_calibrated=times[calibrated] / times["adaptive"],
                            modeled_vs_full=times[0] / times["adaptive"],
                            modeled_vs_best=times[best] / times["adaptive"]
                        )
                    )
    (out / "synthetic_profiles.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    write_csv(out / "synthetic_decisions.csv", decisions)
    write_csv(out / "synthetic_runs.csv", records)
    write_csv(out / "synthetic_summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[19, 20, 21])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[31, 32, 33])
    parser.add_argument("--dram-kib", type=int, nargs="+", default=[0, 256, 1024])
    parser.add_argument("--read-gbps", type=float, nargs="+", default=[1, 8])
    run(**vars(parser.parse_args()))
