"""Buffered, byte-bounded host cache for the CPU reference implementation."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import groupby


@dataclass(frozen=True)
class Tensor:
    offset: int
    bytes_per_expert: int


@dataclass
class Traffic:
    dram_hits: int = 0
    file_experts: int = 0
    file_reads: int = 0
    file_bytes: int = 0
    host_peak: int = 0


def spans(missing, max_count):
    """Group only adjacent IDs, never filling holes with unrequested experts."""
    for _, group in groupby(enumerate(sorted(missing)), lambda pair: pair[1] - pair[0]):
        ids = [e for _, e in group]
        for i in range(0, len(ids), max_count):
            yield ids[i : i + max_count]


class HostCache:
    """One IO worker owns the file cursor and global LRU. Batches contain unique IDs."""

    def __init__(self, file, layout, dram_bytes, read_bytes):
        if dram_bytes < 0 or read_bytes < 0:
            raise ValueError("Invalid DRAM or read limit")
        self.file = file
        self.layout = layout
        self.capacity = dram_bytes
        self.read_bytes = read_bytes
        self.entries = OrderedDict()
        self.used = 0
        self.stats = Traffic()
        # A fixed scratch area keeps copy costs comparable across read granularities.
        largest = max(t.bytes_per_expert for t in layout.values())
        self.scratch = memoryview(bytearray(max(largest, min(256 * largest, read_bytes))))

    def _retain(self, key, data):
        if len(data) > self.capacity:
            return
        while self.used + len(data) > self.capacity:
            _, victim = self.entries.popitem(last=False)
            self.used -= len(victim)
        self.entries[key] = data
        self.used += len(data)
        self.stats.host_peak = max(self.used, self.stats.host_peak)

    def fetch(self, layer, ids):
        tensor = self.layout[layer]
        size = tensor.bytes_per_expert
        hits, missing = {}, []
        for e in ids:
            key = layer, e
            if key in self.entries:
                hits[e] = self.entries[key]
                self.entries.move_to_end(key)
                self.stats.dram_hits += 1
            else:
                missing.append(e)
        for group in spans(missing, max(1, self.read_bytes // size)):
            self.file.seek(tensor.offset + group[0] * size)
            n = size * len(group)
            data = self.scratch[:n]
            if self.file.readinto(data) != n:
                raise EOFError(f"Short read at layer {layer}, expert {group[0]}")
            self.stats.file_reads += 1
            self.stats.file_bytes += n
            self.stats.file_experts += len(group)
            for i, e in enumerate(group):
                chunk = bytes(data[i * size : (i + 1) * size])
                self._retain((layer, e), chunk)
                hits[e] = chunk
        return hits
