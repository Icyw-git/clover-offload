"""Reproduce the full synthetic link sweep outside the quick unit suite."""

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clover_offload.replay import demo
from clover_offload.models.offload import Config
from clover_offload.replay.replay import replay
from clover_offload.studies.report import write_csv


def sweep(root):
    demo.create(root)
    combined = []
    for bandwidth in (8, 16, 24, 32):
        for warm in (False, True):
            cfg = Config(bandwidth_gbps=bandwidth)
            target = root / f"{bandwidth}-{'warm' if warm else 'cold'}"
            replay(root, 6, [8, 16, 32, 64, 128], cfg, target, warm)
            with (target / "cache.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 45
            for r in rows:
                sent = int(r["prefetches"])
                assert sent == sum(int(r[k]) for k in ("late", "timely", "unused"))
                service = float(r["bytes_per_token"]) * cfg.transfer_us / (1000 * cfg.expert_bytes)
                accounted = float(r["stall_ms_per_token"]) + float(r["overlap_ms_per_token"])
                assert abs(accounted - service) < 1e-6
                if r["policy"] == "bounded" and cfg.transfer_us > cfg.draft_us:
                    assert sent == 0
                combined.append(dict(bandwidth_gbps=bandwidth, warm_start=warm, **r))
    write_csv(root / "sweep.csv", combined)
    print(len(combined), "synthetic records checked")


if __name__ == "__main__":
    sweep(Path(sys.argv[1]))
