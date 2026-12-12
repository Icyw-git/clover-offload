"""CPU experiment for early termination of causal verification."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from clover_offload.studies import report


def arms(widths, chunks):
    for width in widths:
        yield width, 0
        for chunk in sorted(set(chunks)):
            if chunk < width:
                yield width, chunk


def schedule(widths, chunks, rep):
    matrix = list(arms(widths, chunks))
    shift = rep % len(matrix)
    for width, chunk in matrix[shift:] + matrix[:shift]:
        name = f"verify-{width}-{chunk}"
        yield dict(
            name=name,
            width=width,
            verify_chunk=chunk,
            cpu=False,
            rep=rep,
            folder=f"{rep:02}-{name}",
        )


def read_pairs(root, meta, requests):
    expected = set(arms(meta["widths"], meta["verify_chunks"]))
    pairs = defaultdict(dict)
    seen = set()
    for run in meta["runs"]:
        width, chunk = arm = run["width"], run["verify_chunk"]
        key = run["rep"], arm
        if key in seen:
            raise ValueError("Duplicate verification arm")
        seen.add(key)
        for row in report.results(root, run, requests, meta["rollback"], include_warmup=True):
            stats = row.get("verification")
            if stats is None or stats["chunk"] != chunk or "committed_prefix" not in row:
                raise ValueError(
                    "Verification telemetry missing or wrong chunk, use the v10 runner"
                )
            report.decode_phases(row)
            if row["rounds"] != len(row["accepted_lengths"]) or row["drafted"] != row["rounds"] * (
                width - 1
            ):
                raise ValueError("Inconsistent draft counters")
            if row["dataset_index"] >= 0:
                pairs[run["rep"], row["dataset_index"]][arm] = row
    if seen != {(rep, a) for rep in range(meta["repeats"]) for a in expected}:
        raise ValueError("Incomplete verification comparison")
    return pairs


def summarize(root):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    pairs = read_pairs(root, meta, requests)
    details, summary = [], []
    for width, chunk in arms(meta["widths"], meta["verify_chunks"]):
        rows = []
        for (rep, idx), group in sorted(pairs.items()):
            ar, full, row = group[0, 0], group[width, 0], group[width, chunk]
            stats = row["verification"]
            matched = all(
                full[field] == row[field]
                for field in ("tokens", "accepted_lengths", "committed_prefix")
            )
            rows.append(
                dict(
                    width=width,
                    chunk=chunk,
                    rep=rep,
                    request=idx,
                    decoded=len(row["tokens"]) - 1,
                    decode_s=elapsed(row),
                    full_s=elapsed(full),
                    ar_s=elapsed(ar),
                    same_as_full=matched,
                    same_as_ar=ar["tokens"] == row["tokens"],
                    rounds=row["rounds"],
                    calls=stats["calls"],
                    verified_rows=stats["rows"],
                    skipped_rows=width * row["rounds"] - stats["rows"],
                    replay_rows=stats["replay_rows"],
                    trimmed_rows=stats["trimmed_rows"],
                )
            )
        details.extend(rows)

        def total(field):
            return sum(r[field] for r in rows)

        seconds = total("decode_s")
        if not seconds or (width and not total("rounds")):
            raise ValueError(f"No measured verification work at width {width}")
        same_full = all(r["same_as_full"] for r in rows)
        same_ar = all(r["same_as_ar"] for r in rows)
        summary.append(
            dict(
                width=width,
                chunk=chunk,
                decoded=total("decoded"),
                tok_s=total("decoded") / seconds,
                valid=same_full,
                same_as_ar=same_ar,
                speedup_vs_full=total("full_s") / seconds if width and same_full else None,
                speedup_vs_ar=total("ar_s") / seconds if same_ar and same_full else None,
                calls_per_round=report.ratio(total("calls"), total("rounds")),
                skipped_fraction=report.ratio(total("skipped_rows"), width * total("rounds")),
                verify_and_replay_rows_per_token=(total("verified_rows") + total("replay_rows"))
                / total("decoded"),
            )
        )
    report.write_csv(root / "verify_pairs.csv", details)
    report.write_csv(root / "verify_summary.csv", summary)
    if not all(r["valid"] for r in summary):
        raise SystemExit(
            "Segmented verification diverged from the full pass. See verify_pairs.csv."
        )
    print(root / "verify_summary.csv")


def elapsed(row):
    return row["times"][-1] - row["times"][0]


def cost_table(width, chunks, rollback):
    """Exact operation counts per possible first rejection. No timing model."""
    for n in range(width):
        for _, chunk in arms([width], chunks):
            work, _ = report.verification_work([n], [width], chunk, rollback)
            yield dict(
                width=width,
                accepted=n,
                keep=n + 1,
                **work,
                skipped_rows=width - work["rows"],
                verify_and_replay_rows=work["rows"] + work["replay_rows"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enumerate verifier work without a model")
    parser.add_argument("--width", type=int, choices=range(2, 33), default=16)
    parser.add_argument("--chunks", type=int, nargs="+", choices=range(1, 32), default=[1, 2, 4, 8])
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report.write_csv(args.out, list(cost_table(args.width, args.chunks, args.rollback)))
