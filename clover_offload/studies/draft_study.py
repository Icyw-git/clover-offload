"""Matched greedy AR, full draft and reduced draft runs on the same runner."""

from collections import defaultdict
import json

from clover_offload.studies import report


def add_option(parser):
    parser.add_argument(
        "--draft-k",
        nargs="+",
        type=int,
        choices=range(1, 8),
        metavar="K",
        help="Compare draft top-k values (1..7) with top-8 draft and AR. Verify at top-8.",
    )


def schedule(width, candidates, rep, staged=False):
    keys = [0, 8, *sorted(set(candidates), reverse=True)]
    offset = rep % len(keys)
    for k in keys[offset:] + keys[:offset]:
        name = f"draft-{k}" if k else "ar"
        yield dict(
            name=name,
            width=width if k else 0,
            draft_k=k,
            cpu=True,
            policy="demand" if staged else None,
            rep=rep,
            folder=f"{rep:02}-{name}",
        )


def check_record(row, k):
    if row.get("draft_k") != k or "committed_prefix" not in row or row["verification"]["chunk"]:
        raise ValueError("Missing or unexpected draft K or verifier mode. Use the v13 runner")
    phases = report.decode_phases(row)
    stops = row["accepted_lengths"]
    if (
        row["rounds"] != len(stops)
        or row["accepted"] != sum(stops)
        or row["drafted"] != len(stops) * (row["width"] - 1)
        or (k and phases["ar"])
    ):
        raise ValueError("Unexpected draft counters or AR fallback")
    # The last block can be clipped by EOS or the output limit.
    if stops and sum(stops[:-1]) + len(stops) - 1 >= len(row["tokens"]) - 1:
        raise ValueError("Speculative rounds after the output limit")
    return phases


def traffic(row, phases, layers):
    """Check actual routed tensor sizes and sum heterogeneous layer strides."""
    work = row["verification"]
    draft_routes = row["draft_k"] * row["width"] * phases["draft"]
    target_routes = 8 * (work["rows"] + work["replay_rows"] + phases["ar"])
    result = {f"{p}_bytes": 0 for p in phases}
    for layer in layers.values():
        if not layer:
            continue
        if layer["draft_routes"] != draft_routes or layer["target_routes"] != target_routes:
            raise ValueError("Routed tensor counts disagree with top-k and phase lengths")
        loads = layer["phase_loads"]
        if (
            loads.keys() != phases.keys()
            or sum(loads.values()) != layer["demand"]
            or any(n < 0 or (n and not phases[p]) for p, n in loads.items())
        ):
            raise ValueError("Invalid per-phase demand loads")
        for phase, count in loads.items():
            result[f"{phase}_bytes"] += count * layer["bytes_per_expert"]
    result["weight_bytes"] = sum(result.values())
    result["wait_us"] = sum(s["slot_wait_us"] for s in layers.values() if s)
    result["file_bytes"] = sum(s.get("file_bytes", 0) for s in layers.values())
    return result


def summarize(root, layer_results=None):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    width, candidates = meta["draft_width"], meta["draft_k"]
    staged = layer_results is not None
    if staged != ("trace_source" in meta):
        raise ValueError("Use stage.py report for staged runs and bench.py report for CPU runs")
    expected = [
        run for rep in range(meta["repeats"]) for run in schedule(width, candidates, rep, staged)
    ]
    if meta["runs"] != expected:
        raise ValueError("Incomplete or inconsistent draft K schedule")

    pairs = defaultdict(dict)
    for run in expected:
        k = run["draft_k"]
        for row in report.results(root, run, requests, 0):
            phases = check_record(row, k)
            measured = {}
            if staged:
                layers = layer_results(meta, row, run["name"])
                measured = traffic(row, phases, layers)
            data = dict(
                decoded=len(row["tokens"]) - 1,
                rounds=row["rounds"],
                accepted=row["accepted"],
                drafted=row["drafted"],
                decode_s=row["times"][-1] - row["times"][0],
                draft_s=row["draft_s"],
                verify_s=row["verify_s"],
                commit_s=row["commit_s"],
                **measured,
            )
            pairs[run["rep"], row["dataset_index"]][k] = row["tokens"], data

    details, summary = [], []
    for k in (0, 8, *sorted(set(candidates), reverse=True)):
        rows = []
        for (rep, idx), group in sorted(pairs.items()):
            tokens, data = group[k]
            reference = pairs[0, idx][0][0]
            # Only sequence equality is required. Different drafts change round boundaries.
            difference = report.first_diff(reference, tokens)
            rows.append(
                dict(
                    rep=rep,
                    index=idx,
                    draft_k=k,
                    width=width if k else 0,
                    first_difference=difference,
                    **data,
                    ar_s=group[0][1]["decode_s"],
                    full_s=group[8][1]["decode_s"],
                    valid=difference is None
                    and group[0][0] == reference
                    and group[8][0] == reference,
                )
            )
        details.extend(rows)

        def total(field):
            return sum(r[field] for r in rows)

        decoded, seconds, rounds = total("decoded"), total("decode_s"), total("rounds")
        if not decoded or not seconds or (k and not rounds):
            raise ValueError("No measured work in draft K study")
        valid = all(r["valid"] for r in rows)
        result = dict(
            draft_k=k,
            width=width if k else 0,
            valid=valid,
            decoded=decoded,
            rounds=rounds,
            acceptance=report.ratio(total("accepted"), total("drafted")),
            decoded_per_round=report.ratio(decoded, rounds),
            tok_s=decoded / seconds,
            speedup_vs_ar=total("ar_s") / seconds if valid else None,
            speedup_vs_full=total("full_s") / seconds if valid else None,
            draft_s=total("draft_s"),
            verify_s=total("verify_s"),
            commit_s=total("commit_s"),
        )
        if staged:
            for phase in ("draft", "verify", "replay", "ar", "weight"):
                result[f"{phase}_bytes_per_token"] = total(f"{phase}_bytes") / decoded
            result["wait_us_per_token"] = total("wait_us") / decoded
            if "dram_bytes" in meta:
                result["file_bytes_per_token"] = total("file_bytes") / decoded
        summary.append(result)

    report.write_csv(root / "draft_pairs.csv", details)
    report.write_csv(root / "draft_summary.csv", summary)
    if not all(r["valid"] for r in summary):
        raise SystemExit("Output drift against greedy AR. Inspect draft_pairs.csv.")
    print(root / "draft_summary.csv")
