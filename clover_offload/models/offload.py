"""Causal draft-based expert selection and a single-copy-engine cost model."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite

from clover_offload.studies.report import ratio


class DraftPredictor:
    """One layer. Learn only from complete draft/verify pairs in the calibration set."""

    def __init__(self):
        self.pairs = 0
        self.seen = Counter()
        self.reused = Counter()
        self.verifies = Counter()
        self.anchor_count = Counter()
        self.by_anchor = defaultdict(Counter)

    @staticmethod
    def anchor(ids):
        # Most frequent draft expert, first occurrence breaks ties.
        return Counter(ids).most_common(1)[0][0]

    def fit(self, draft, verify):
        anchor = self.anchor(draft)
        d, v = set(draft), set(verify)
        self.pairs += 1
        self.seen.update(d)
        self.reused.update(d & v)
        self.verifies.update(v)
        self.anchor_count[anchor] += 1
        self.by_anchor[anchor].update(v - d)

    def novel_score(self, anchor, e):
        # Shrink sparse anchor estimates toward the layer's absent-in-draft prior.
        prior = (self.verifies[e] - self.reused[e]) / max(1, self.pairs - self.seen[e])
        return (self.by_anchor.get(anchor, {}).get(e, 0) + 2 * prior) / (
            self.anchor_count[anchor] + 2
        )

    def ranking_table(self):
        def ordered(anchor):
            candidates = [e for e in self.verifies if self.novel_score(anchor, e) > 0]
            return sorted(candidates, key=lambda e: (-self.novel_score(anchor, e), e))

        return {"default": ordered(None), **{str(a): ordered(a) for a in self.anchor_count}}

    def rank(self, ids, resident, capacity, budget):
        """Return least-to-most valuable retained IDs and prioritized transfer IDs."""
        d = set(ids)
        # Preserve last-use order for ties, including IDs touched in this draft.
        last = {e: i for i, e in enumerate([*resident, *ids])}
        anchor = self.anchor(ids)

        def score(e):
            if e in d:
                return (self.reused[e] + 1) / (self.seen[e] + 2)
            return self.novel_score(anchor, e)

        ranked = sorted(last, key=lambda e: (score(e), last[e]))[-capacity:]
        if not budget:
            return ranked, []
        candidates = [e for e in self.verifies if e not in last and score(e) > 0]
        candidates.sort(key=lambda e: (-score(e), e))
        loads = []
        for e in candidates[: min(budget, capacity)]:
            if len(ranked) + len(loads) == capacity:
                if score(e) <= score(ranked[0]):
                    break
                ranked.pop(0)
            loads.append(e)
        return ranked, loads


@dataclass(frozen=True)
class Config:
    # Illustrative constants. Calibrate on the deployment machine before interpretation.
    expert_bytes: int = 786432
    bandwidth_gbps: float = 24.0
    setup_us: float = 2.0
    ar_us: float = 20.0
    draft_us: float = 45.0
    verify_us: float = 55.0
    replay_us: float = 25.0
    prefetch: int = 4

    def __post_init__(self):
        values = vars(self).values()
        if (
            not all(isfinite(v) and v >= 0 for v in values)
            or not self.bandwidth_gbps
            or not self.expert_bytes
        ):
            raise ValueError("Use positive bytes/bandwidth and nonnegative time and budget")

    @property
    def transfer_us(self):
        return self.setup_us + self.expert_bytes / (1000 * self.bandwidth_gbps)


class Timeline:
    """One FIFO H2D engine per simulated request. Times are microseconds."""

    def __init__(self, config):
        self.config = config
        self.now = 0.0
        self.busy_until = 0.0
        self.pending = {}
        self.stats = Counter()

    def step(self, phase, layer, required, misses, loads):
        arrival = self.now
        if phase == "verify":
            for expert, ready in self.pending.pop(layer, {}).items():
                if expert not in required:
                    self.stats["unused"] += 1
                elif ready <= arrival:
                    self.stats["timely"] += 1
                else:
                    self.stats["late"] += 1
                    self.now = max(self.now, ready)
        if misses:
            self.busy_until = max(self.busy_until, self.now) + misses * self.config.transfer_us
            self.now = self.busy_until
        self.stats["stall_us"] += self.now - arrival
        self.stats["demand"] += misses
        # Start submitting once draft routing and its required loads are available.
        # Subsequent demand copies queue behind previously submitted prefetches.
        if loads:
            ready = {}
            for expert in loads:
                self.busy_until = max(self.busy_until, self.now) + self.config.transfer_us
                ready[expert] = self.busy_until
            self.pending[layer] = ready
            self.stats["prefetched"] += len(loads)
        compute = getattr(self.config, phase + "_us")
        self.stats["compute_us"] += compute
        self.now += compute

    def finish(self):
        if self.pending:
            raise ValueError("Unpaired draft prefetch")
        self.stats["stall_us"] += max(0, self.busy_until - self.now)
        return self.stats


def metrics(s, tokens, config):
    transfers = s["demand"] + s["prefetched"]
    service = transfers * config.transfer_us
    return dict(
        prefetches=s["prefetched"],
        timely=s["timely"],
        late=s["late"],
        unused=s["unused"],
        timely_fraction=ratio(s["timely"], s["prefetched"]),
        bytes_per_token=transfers * config.expert_bytes / tokens,
        wasted_bytes=s["unused"] * config.expert_bytes,
        stall_ms_per_token=s["stall_us"] / (1000 * tokens),
        overlap_ms_per_token=max(0, service - s["stall_us"]) / (1000 * tokens),
        modeled_ms_per_token=(s["compute_us"] + s["stall_us"]) / (1000 * tokens),
    )
