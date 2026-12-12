"""Paired CPU KV experiment. Compare hinting against both checks alone and off."""

from collections import defaultdict
import json

from clover_offload.studies import report


MODES = ("off", "check", "prefetch")
WINDOW_BYTES = 32 * 1024


def schedule(widths, rep):
    # Keep all three arms adjacent and rotate which one runs first.
    for i, width in enumerate(widths):
        offset = (rep + i) % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            name = f"kv-{width}-{mode}"
            yield dict(
                name=name, width=width, cpu=False, kv_mode=mode, rep=rep, folder=f"{rep:02}-{name}"
            )


def validate(row, mode):
    if "kv" not in row or "committed_prefix" not in row:
        raise ValueError("KV telemetry missing, use the v9 runner")
    phases = report.decode_phases(row)
    probes = row["kv"]
    windows = sum(phases.values()) if mode != "off" else 0
    commits = phases["ar"] + phases["draft"] if mode != "off" else 0
    if (
        probes["mode"] != mode
        or probes["windows"] != windows
        or probes["checks"] != windows + commits
    ):
        raise ValueError("KV mode or phase coverage mismatch")
    eligible = probes["eligible_bytes"]
    if not windows <= eligible <= windows * WINDOW_BYTES:
        raise ValueError("KV window outside byte budget")
    if probes["hinted_bytes"] != (eligible if mode == "prefetch" else 0):
        raise ValueError("KV hints do not match selected mode")
    return eligible


def summarize(root):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = json.loads((root / "requests.json").read_text(encoding="utf-8"))
    paired = defaultdict(dict)
    for run in meta["runs"]:
        mode = run["kv_mode"]
        for row in report.results(root, run, requests, meta["rollback"], include_warmup=True):
            validate(row, mode)
            key = run["width"], run["rep"], row["dataset_index"]
            if mode in paired[key]:
                raise ValueError(f"Duplicate KV arm for {key}")
            paired[key][mode] = row

    details = []
    for (width, rep, idx), group in sorted(paired.items()):
        if group.keys() != set(MODES):
            raise ValueError("Incomplete KV comparison")
        base = group["off"]
        for field in ("tokens", "accepted_lengths", "committed_prefix"):
            if any(row[field] != base[field] for row in group.values()):
                raise ValueError(f"KV {field} mismatch at width={width}, rep={rep}, request={idx}")
        kv = group["prefetch"]["kv"]
        if kv["eligible_bytes"] != group["check"]["kv"]["eligible_bytes"]:
            raise ValueError("Different KV ranges in paired arms")
        if idx < 0:
            continue
        times = {mode + "_s": row["times"][-1] - row["times"][0] for mode, row in group.items()}
        details.append(
            dict(
                width=width,
                rep=rep,
                request=idx,
                decoded=len(base["tokens"]) - 1,
                windows=kv["windows"],
                hinted_bytes=kv["hinted_bytes"],
                **times,
            )
        )

    summary = []
    for width in meta["widths"]:
        rows = [r for r in details if r["width"] == width]
        elapsed = {mode: sum(r[mode + "_s"] for r in rows) for mode in MODES}
        decoded = sum(r["decoded"] for r in rows)
        if not decoded or not sum(r["hinted_bytes"] for r in rows):
            raise ValueError(f"No measured KV work at width {width}")
        rates = {mode + "_tok_s": decoded / elapsed[mode] for mode in MODES}
        summary.append(
            dict(
                width=width,
                decoded=decoded,
                **rates,
                speedup_vs_off=elapsed["off"] / elapsed["prefetch"],
                speedup_vs_check=elapsed["check"] / elapsed["prefetch"],
                hinted_bytes_per_token=sum(r["hinted_bytes"] for r in rows) / decoded,
            )
        )
    report.write_csv(root / "kv_pairs.csv", details)
    report.write_csv(root / "kv_summary.csv", summary)
    print(root / "kv_summary.csv")
