"""Calibrate and independently audit the fixed-width staged verification policy."""

from collections import Counter

from clover_offload.studies.width_study import TransferRates


def best_fixed(samples):
    """Select the fixed reference *before* opening any evaluation requests."""
    return min(samples, key=lambda chunk: (sum(s["elapsed_us"] for s in samples[chunk]), chunk))


def fit(width, samples):
    """Match all candidates by round and shrink sparse buckets towards that arm's mean."""
    stops = [row["accepted"] for row in samples[0]]
    if not stops:
        raise ValueError("Need at least one calibration round")
    counts = Counter(stops)
    candidates = []
    for chunk, rows in sorted(samples.items()):
        if [row["accepted"] for row in rows] != stops:
            raise ValueError("Acceptance changed during verifier calibration")
        core = [0.0] * width
        access = [0.0] * width
        device = file_bytes = wait = read = 0
        for row in rows:
            n = row["accepted"]
            core[n] += row["elapsed_us"] - row["wait_us"]
            access[n] += row["access_bytes"]
            device += row["device_bytes"]
            file_bytes += row["file_bytes"]
            wait += row["wait_us"]
            read += row["read_us"]

        def shrink(values):
            mean = sum(values) / len(rows)
            return [(v + mean) / (counts[n] + 1) for n, v in enumerate(values)]

        if not (device and file_bytes):
            raise ValueError("Verifier calibration requires both device and file traffic")
        candidates.append(
            dict(
                chunk=chunk,
                core_us=shrink(core),
                access_bytes=shrink(access),
                gpu_miss=device / sum(access),
                host_miss=file_bytes / device,
                copy_us_per_byte=(wait - read) / device,
                read_us_per_byte=read / file_bytes,
            )
        )
    return dict(
        width=width, prior=[counts[n] / len(stops) for n in range(width)], candidates=candidates
    )


class Policy:
    """Choose before observing. Instantiate once per request."""

    def __init__(self, profile):
        self.profile = profile
        self.recent = [0.0] * profile["width"]
        self.rates = TransferRates()

    def scores(self):
        weights = [2 * p + h for p, h in zip(self.profile["prior"], self.recent, strict=True)]
        result = {}
        for candidate in self.profile["candidates"]:
            transfer = self.rates.per_byte(candidate)
            cost = sum(
                weight * (core + access * transfer)
                for weight, core, access in zip(
                    weights, candidate["core_us"], candidate["access_bytes"], strict=True
                )
            )
            result[candidate["chunk"]] = cost / sum(weights)
        return result

    def choose(self):
        scores = self.scores()
        return min(scores, key=lambda c: (scores[c], c))

    def observe(self, row):
        self.recent = [0.8 * h for h in self.recent]
        self.recent[row["accepted"]] += 1
        self.rates.observe(row)


def audit(record, steps, chunk, profile=None):
    stats = record.get("verification")
    # A prompt that immediately emits EOS never enters the adaptive selector.
    mode = (-1 if steps else 0) if profile else chunk
    if stats is None or stats["chunk"] != mode:
        raise ValueError("Missing or incorrect verification mode. Use the v11 runner.")
    policy = Policy(profile) if profile else None
    for i, row in enumerate(steps):
        expected = policy.choose() if policy else chunk
        if row.get("chunk") != expected:
            raise ValueError(f"Unexpected verifier decision at round {i}, expected {expected}")
        if policy:
            policy.observe(row)
