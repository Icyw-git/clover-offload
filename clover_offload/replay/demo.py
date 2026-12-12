"""Create deterministic top-8 fixtures for CPU integration testing. No measured times."""

import argparse
import json
from pathlib import Path
import random

from clover_offload.replay.replay import replay


def route(rng, layer, topic, phase, positions):
    # Deliberately shared IDs plus topic-specific and unpredictable routes.
    offset = (layer * 17) % 256
    topic_base = 8 * topic
    rows = []
    for _ in range(positions):
        ids = [topic_base, 1 + topic_base, 30]
        if phase == "draft":
            ids.extend([2 + topic_base, 3 + topic_base])
        else:
            ids.append(4 + topic_base)
            ids.append(2 + topic_base if rng.random() > layer / 50 else 5 + topic_base)
        ids.extend(rng.sample(range(32, 56 + 4 * layer), 3))
        rows.append([(offset + e) % 256 for e in ids])
    return [layer, rows]


def paired_rounds(seed, request, width, kept):
    """AR, the accepted verify prefix and its replay share the same causal rows."""
    causal = random.Random(seed * 1000 + request)
    extra = random.Random(seed * 1000 + request + 500)
    rows = [
        [route(causal, il, (request + pos // 8) % 3, "ar", 1)[1][0] for pos in range(16)]
        for il in range(40)
    ]
    if not width:
        for pos in range(16):
            yield [[il, [tokens[pos]]] for il, tokens in enumerate(rows)]
        return
    for pos in range(0, 16, kept):
        topic = (request + pos // 8) % 3
        draft = [route(extra, il, topic, "draft", width) for il in range(40)]
        verify, replay_rows = [], []
        for il, tokens in enumerate(rows):
            prefix = tokens[pos : pos + kept]
            suffix = route(extra, il, topic, "verify", width - kept)[1]
            verify.append([il, prefix + suffix])
            if kept < width:
                replay_rows.append([il, prefix])
        yield draft + verify + replay_rows


def create(root, seed=19, count=9, *, kept=None):
    if kept is not None and kept not in (1, 2, 4, 8):
        raise ValueError("Choose a divisor of 8 for the committed inputs per round")
    root.mkdir(parents=True)
    runs = []
    requests = [dict(dataset_index=i, tokens=[1], task="synthetic") for i in range(count)]
    (root / "requests.json").write_text(json.dumps(requests), encoding="utf-8")
    for width in (0, 8):
        rng = random.Random(seed)
        name = f"synthetic-{width}"
        runs.append(dict(name=name, width=width, folder=name, rep=0))
        folder = root / name
        folder.mkdir()
        with (folder / "routes.jsonl").open("w") as trace, (folder / "results.jsonl").open(
            "w"
        ) as out:
            for i in range(count):
                lengths = [3, 7, 3] if width else []
                if kept and width:
                    lengths = [kept - 1] * (16 // kept)
                # Dummy monotone indices only for the wire format. Timing reports reject traces.
                result = dict(
                    dataset_index=i,
                    prompt_tokens=1,
                    width=width,
                    verify_experts=8,
                    exact_greedy=True,
                    rollback=False,
                    tokens=list(range(17)),
                    times=list(range(17)),
                    accepted_lengths=lengths,
                )
                print(json.dumps(result), file=out)
                if kept:
                    for rnd, sweep in enumerate(paired_rounds(seed, i, width, kept)):
                        print(json.dumps(dict(request=i, round=rnd)), file=trace)
                        for row in sweep:
                            print(json.dumps(row), file=trace)
                    continue
                for rnd, n in enumerate(lengths if width else [0] * 16):
                    print(json.dumps(dict(request=i, round=rnd)), file=trace)
                    phases = [("draft", width), ("verify", width)] if width else [("ar", 1)]
                    if n + 1 < width:
                        phases.append(("replay", n + 1))
                    for phase, size in phases:
                        for layer in range(40):
                            row = route(rng, layer, (i + rnd) % 3, phase, size)
                            print(json.dumps(row), file=trace)
    meta = dict(trace=True, synthetic=True, seed=seed, runs=runs, rollback=0)
    if kept:
        meta["kept"] = kept
    (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    create(args.root, seed=args.seed)
    replay(args.root, 6, [8, 16, 32, 64, 128], warm_start=True)
