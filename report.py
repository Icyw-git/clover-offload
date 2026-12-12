"""Validate paired runner outputs before comparing decode throughput."""

import csv
from collections import defaultdict
from itertools import pairwise
import json
from math import ceil, isfinite
from statistics import mean


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1] if values else None


def ratio(a, b):
    return a / b if a is not None and b else None


def results(root, run, requests, rollback, include_warmup=False):
    path = root / run["folder"] / "results.jsonl"
    with path.open(encoding="utf-8") as f:
        for req, line in zip(requests, f, strict=True):
            d = json.loads(line)
            if (
                d["dataset_index"] != req["dataset_index"]
                or d["width"] != run["width"]
                or not d["exact_greedy"]
                or d["verify_experts"] != 8
                or d["rollback"] != bool(rollback and run["width"])
                or d["prompt_tokens"] != len(req["tokens"])
            ):
                raise ValueError(f"{path}: unexpected request order or decode configuration")
            t = d["times"]
            if (
                not t
                or len(t) != len(d["tokens"])
                or not all(map(isfinite, t))
                or t[0] < 0
                or any(y < x for x, y in pairwise(t))
                or (len(t) > 1 and t[-1] == t[0])
            ):
                raise ValueError(f"{path}: invalid token timestamps")
            if include_warmup or d["dataset_index"] >= 0:
                yield d


def verification_work(lengths, widths, chunk, rollback, *, choices=None):
    """Reconstruct rows from accepted proposals, independently of runner counters."""
    if choices is None:
        if not 0 <= chunk <= 32:
            raise ValueError("Invalid verification chunk")
        choices = [chunk] * len(lengths)
    calls = rows = replay_rows = trimmed_rows = replays = 0
    for n, width, selected in zip(lengths, widths, choices, strict=True):
        if not 0 <= selected <= 32:
            raise ValueError("Invalid verification chunk")
        if not 0 <= n < width:
            raise ValueError("Invalid accepted prefix")
        step = selected or width
        keep = n + 1  # include the input pending token
        passes = (keep + step - 1) // step
        evaluated = min(width, passes * step)
        calls += passes
        rows += evaluated
        if keep < evaluated:
            if rollback:
                trimmed_rows += evaluated - keep
            else:
                replays += 1
                replay_rows += keep
    return (
        dict(
            chunk=chunk, calls=calls, rows=rows, replay_rows=replay_rows, trimmed_rows=trimmed_rows
        ),
        replays,
    )


def decode_phases(record, adaptive=False):
    lengths = record["accepted_lengths"]
    widths = (
        [s["width"] for s in record.get("stage_rounds") or []]
        if adaptive
        else [record["width"]] * len(lengths)
    )
    stats = record.get("verification")
    chunk = stats["chunk"] if stats is not None else 0
    choices = None
    if chunk == -1:
        steps = record.get("stage_rounds")
        if steps is None or any("chunk" not in s for s in steps):
            raise ValueError("Missing adaptive verifier decisions")
        choices = [s["chunk"] for s in steps]
    expected, replays = verification_work(
        lengths, widths, chunk, record.get("rollback", False), choices=choices
    )
    if stats is not None and stats != expected:
        raise ValueError("Inconsistent verification counters")
    # A final speculative step may commit more inputs than the output limit allows.
    # A short context tail instead falls back to individual AR steps.
    committed = sum(lengths) + len(lengths)
    ar = max(0, len(record["tokens"]) - 1 - committed)
    phases = dict(
        draft=len(lengths),
        verify=expected["calls"],
        replay=replays,
        ar=ar,
    )
    if "committed_prefix" in record:
        if record["committed_prefix"] != record["prompt_tokens"] + committed + ar:
            raise ValueError("Inconsistent committed KV prefix")
    return phases


def aggregate(rows, gaps):
    count = sum(r["decoded"] for r in rows)
    elapsed = sum(r["decode_s"] for r in rows)
    return dict(
        requests=len(rows),
        mismatches=sum(r["first_diff"] is not None for r in rows),
        decoded=count,
        tok_s=ratio(count, elapsed),
        tpot_ms=ratio(1000 * elapsed, count),
        ttft_ms=mean(r["ttft_ms"] for r in rows),
        e2e_ms=mean(r["e2e_ms"] for r in rows),
        gap_p95_ms=p95(gaps),
        positive_gap_p95_ms=p95([x for x in gaps if x > 0]),
        acceptance=ratio(sum(r["accepted"] for r in rows), sum(r["drafted"] for r in rows)),
        tokens_per_round=ratio(count, sum(r["rounds"] for r in rows)),
    )


def summarize(root):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if meta["trace"]:
        raise ValueError("Trace callbacks synchronize GPU work. Use a separate timing run.")
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    by_id = {r["dataset_index"]: r for r in requests}
    # One reference across repetitions catches instability as well as cross-placement drift.
    runs = meta["runs"]
    reference = {
        d["dataset_index"]: d["tokens"] for d in results(root, runs[0], requests, meta["rollback"])
    }
    details, buckets, gaps = [], defaultdict(list), defaultdict(list)
    decisions = []
    for run in runs:
        for d in results(root, run, requests, meta["rollback"]):
            idx, times = d["dataset_index"], d["times"]
            task = by_id[idx]["task"]
            if run.get("profile"):
                widths = d.get("round_widths")
                if (
                    widths is None
                    or len(widths) != d["rounds"]
                    or (not widths and len(d["tokens"]) > 1)
                    or sum(w - 1 for w in widths) != d["drafted"]
                ):
                    raise ValueError(
                        "Missing or invalid adaptive round log. Check the runner build."
                    )
                for rnd, (width, accepted) in enumerate(
                    zip(widths, d["accepted_lengths"], strict=True)
                ):
                    if width not in meta["widths"][1:] or not 0 <= accepted < width:
                        raise ValueError("Invalid width or accepted length")
                    decisions.append(
                        dict(
                            group=run["name"],
                            rep=run["rep"],
                            task=task,
                            index=idx,
                            round=rnd,
                            width=width,
                            accepted=accepted,
                        )
                    )
            row = dict(
                group=run["name"],
                rep=run["rep"],
                task=task,
                index=idx,
                first_diff=first_diff(reference[idx], d["tokens"]),
                decoded=len(times) - 1,
                decode_s=times[-1] - times[0],
                ttft_ms=1000 * times[0],
                e2e_ms=1000 * d["elapsed_s"],
                **{
                    k: d[k]
                    for k in (
                        "prompt_tokens",
                        "rounds",
                        "accepted",
                        "drafted",
                        "draft_s",
                        "verify_s",
                        "commit_s",
                        "eos",
                    )
                },
            )
            details.append(row)
            for label in {task, "ALL"}:
                key = (label, run["name"])
                buckets[key].append(row)
                gaps[key].extend(1000 * (b - a) for a, b in pairwise(times))
    summary = {k: aggregate(v, gaps[k]) for k, v in sorted(buckets.items())}
    write_csv(root / "requests.csv", details)
    write_csv(root / "summary.csv", [dict(task=t, group=g, **s) for (t, g), s in summary.items()])
    comparisons = []
    for task in sorted({key[0] for key in summary}):
        for w in meta["widths"][1:]:
            a, b, c, d = [
                summary[task, name] for name in ("gpu-0", f"gpu-{w}", "cpu-0", f"cpu-{w}")
            ]
            valid = all(not s["mismatches"] and s["tok_s"] for s in (a, b, c, d))
            gpu = b["tok_s"] / a["tok_s"] if valid else None
            cpu = d["tok_s"] / c["tok_s"] if valid else None
            comparisons.append(
                dict(
                    task=task,
                    width=w,
                    valid=valid,
                    gpu_speedup=gpu,
                    cpu_moe_speedup=cpu,
                    relative_gain=ratio(cpu, gpu),
                )
            )
    write_csv(root / "comparison.csv", comparisons)
    if decisions:
        write_csv(root / "decisions.csv", decisions)
    if "adaptive" in meta:
        adaptive = []
        for task in sorted({k[0] for k in summary}):
            for place in ("gpu", "cpu"):
                current = summary[task, f"{place}-auto"]
                fixed = {w: summary[task, f"{place}-{w}"] for w in meta["widths"][1:]}
                valid = all(
                    s["tok_s"] and not s["mismatches"]
                    for s in [current, *fixed.values(), summary[task, f"{place}-0"]]
                )
                best = max(fixed, key=lambda w: fixed[w]["tok_s"]) if valid else None
                adaptive.append(
                    dict(
                        task=task,
                        placement=place,
                        valid=valid,
                        best_fixed_width=best,
                        ratio_to_best=current["tok_s"] / fixed[best]["tok_s"] if valid else None,
                    )
                )
        write_csv(root / "adaptive.csv", adaptive)
        print((root / "adaptive.csv").read_text(encoding="utf-8"), end="")
        if any(not r["valid"] for r in adaptive):
            raise SystemExit("Adaptive comparison failed. Inspect requests.csv.")
    print((root / "comparison.csv").read_text(encoding="utf-8"), end="")
    if any(not c["valid"] for c in comparisons):
        raise SystemExit("Missing comparable timings or token mismatch. Inspect requests.csv.")
