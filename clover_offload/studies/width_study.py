"""Fit and audit demand-only block policies from dllm.cpp round measurements."""

from math import isclose, isfinite


def summary(comparisons, decisions, field="width"):
    """The fastest fixed arm has the smallest fixed-time / adaptive-time ratio."""
    fixed = [r for r in comparisons if r["base"].startswith("fixed-")]
    best = (
        min(fixed, key=lambda r: r["speedup"]) if fixed and all(r["valid"] for r in fixed) else {}
    )
    changes = rounds = 0
    previous = {}
    for row in decisions:
        if row["group"] != "adaptive":
            continue
        key = row["rep"], row["index"]
        chosen = row[field]
        changes += int(key in previous and previous[key] != chosen)
        previous[key] = chosen
        rounds += 1
    return dict(
        best_fixed=best.get("base"),
        speedup_vs_best=best.get("speedup"),
        adaptive_rounds=rounds,
        **{f"{field}_changes": changes},
    )


def fit(width, samples):
    """Estimate costs from the calibration split, counting file reads inside slot waits once."""
    if not samples:
        raise ValueError(f"No calibration rounds for width {width}")

    def total(field):
        return sum(s[field] for s in samples)

    accepted = total("accepted")
    rejected = sum(s["accepted"] < width - 1 for s in samples)
    access = total("access_bytes")
    device = total("device_bytes")
    file_bytes = total("file_bytes")
    if not (access and device and file_bytes):
        raise ValueError("Calibration needs actual device and file traffic")
    return dict(
        width=width,
        continuation=(accepted + 1) / (accepted + rejected + 2),
        core_us=(total("elapsed_us") - total("wait_us")) / len(samples),
        access_bytes=access / len(samples),
        gpu_miss=device / access,
        host_miss=file_bytes / device,
        copy_us_per_byte=(total("wait_us") - total("read_us")) / device,
        read_us_per_byte=total("read_us") / file_bytes,
    )


class TransferRates:
    def __init__(self):
        self.recent = {}

    def per_byte(self, c):
        def rate(k):
            value, weight = self.recent.get(k, (0, 0))
            return (4 * c[k] + value) / (4 + weight)

        return rate("gpu_miss") * (
            rate("copy_us_per_byte") + rate("host_miss") * rate("read_us_per_byte")
        )

    def observe(self, s):
        device, file_bytes = s["device_bytes"], s["file_bytes"]
        for k, n, d in (
            ("gpu_miss", device, s["access_bytes"]),
            ("host_miss", file_bytes, device),
            ("copy_us_per_byte", s["wait_us"] - s["read_us"], device),
            ("read_us_per_byte", s["read_us"], file_bytes),
        ):
            value, weight = self.recent.get(k, (0, 0))
            self.recent[k] = (0.8 * value + (n / d if d else 0), 0.8 * weight + int(d > 0))


class Audit:
    """Recompute decisions offline from past observations only. Never drives the runner."""

    def __init__(self, profile):
        self.profile = profile
        self.successes = self.trials = 0
        self.rates = TransferRates()

    def estimate(self, c, remaining):
        p = (8 * c["continuation"] + self.successes) / (8 + self.trials)
        tokens = 1.0
        for _ in range(1, min(c["width"], remaining)):
            tokens = 1 + p * tokens
        return (c["core_us"] + c["access_bytes"] * self.rates.per_byte(c)) / tokens

    def choose(self, remaining):
        return min((self.estimate(c, remaining), c["width"]) for c in self.profile)[1]

    def observe(self, s):
        accepted = s["accepted"]
        self.successes = 0.8 * self.successes + accepted
        self.trials = 0.8 * self.trials + accepted + int(accepted < s["width"] - 1)
        self.rates.observe(s)


def verified_rounds(record, layers, limit, profile=None):
    """Check the log against emitted work and independent per-layer counters."""
    steps = record.get("stage_rounds")
    lengths = record["accepted_lengths"]
    if (
        steps is None
        or len(steps) != len(lengths)
        or len(steps) != record["rounds"]
        or sum(s["width"] - 1 for s in steps) != record["drafted"]
    ):
        raise ValueError("Missing or inconsistent round log. Rebuild the v7 runner.")
    audit = Audit(profile) if profile else None
    remaining = limit - 1
    rows = []
    for step, n in zip(steps, lengths, strict=True):
        w = step["width"]
        expected = audit.choose(remaining) if audit else record["width"]
        if w != expected or not 0 <= n < w or remaining < 1:
            raise ValueError(
                f"Unexpected decision at round {len(rows)}: got {w}, expected {expected}"
            )
        if not (
            0 <= step["file_bytes"] <= step["device_bytes"] <= step["access_bytes"]
            and 0 <= step["read_us"] <= step["wait_us"] <= step["elapsed_us"]
            and isfinite(step["elapsed_us"])
            and step["elapsed_us"] > 0
        ):
            raise ValueError("Invalid per-round offload counters")
        row = dict(step, accepted=n, remaining=remaining)
        rows.append(row)
        if audit:
            audit.observe(row)
        remaining -= 1 + n
    emitted = len(record["tokens"]) - 1
    total = sum(n + 1 for n in lengths)
    if (not steps and emitted) or (steps and not total - lengths[-1] - 1 < emitted <= total):
        raise ValueError("Emitted token count disagrees with speculative rounds")
    for key, layer_key in (
        ("device_bytes", "weight_bytes"),
        ("file_bytes", "file_bytes"),
        ("wait_us", "slot_wait_us"),
        ("read_us", "read_us"),
    ):
        if not isclose(
            sum(s[key] for s in rows), sum(r[layer_key] for r in layers.values()), abs_tol=1e-6
        ):
            raise ValueError(f"Round and layer totals differ for {key}")
    if sum(s["access_bytes"] for s in rows) != sum(
        r["distinct"] * r["bytes_per_expert"] for r in layers.values()
    ):
        raise ValueError("Round access count disagrees with layer totals")
    return rows
