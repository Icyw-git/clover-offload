import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from clover_offload.models.allocation import demand_loads
from clover_offload.replay.io_replay import fixture, replay, workload
from clover_offload.models.storage import HostCache, Tensor, spans


class FileCacheTest(unittest.TestCase):
    def test_contiguous_only(self):
        self.assertEqual(list(spans([5, 2, 3, 6, 1, 8], 2)), [[1, 2], [3], [5, 6], [8]])

    def test_layers_and_variable_sizes(self):
        file = io.BytesIO(b"skipAAABBBCCC112233")
        cache = HostCache(file, {0: Tensor(4, 3), 6: Tensor(13, 2)}, 7, 9)
        self.assertEqual(cache.fetch(0, [1, 0]), {0: b"AAA", 1: b"BBB"})
        self.assertEqual(cache.fetch(6, [0, 1]), {0: b"11", 1: b"22"})
        self.assertEqual(cache.used, 7)
        self.assertEqual(cache.fetch(0, [1]), {1: b"BBB"})
        self.assertEqual(cache.stats.dram_hits, 1)
        self.assertEqual(cache.stats.file_reads, 2)
        self.assertEqual(cache.stats.file_bytes, 10)
        self.assertEqual(cache.stats.host_peak, 7)

    def test_no_implicit_overread(self):
        cache = HostCache(io.BytesIO(b"abcdefghij"), {0: Tensor(0, 2)}, 0, 5)
        self.assertEqual(cache.fetch(0, [4, 0, 2, 1]), {0: b"ab", 1: b"cd", 2: b"ef", 4: b"ij"})
        self.assertEqual(cache.stats.file_reads, 3)
        self.assertEqual(cache.stats.file_bytes, 8)
        self.assertEqual(cache.used, 0)

    def test_hit_protected_before_read(self):
        cache = HostCache(io.BytesIO(b"abcd"), {0: Tensor(0, 1)}, 2, 2)
        previous = cache.fetch(0, [0, 1])
        self.assertEqual(cache.fetch(0, [2, 3, 0]), {2: b"c", 3: b"d", 0: b"a"})
        self.assertEqual(previous, {0: b"a", 1: b"b"})
        self.assertEqual(cache.stats.dram_hits, 1)

    def test_short_read(self):
        cache = HostCache(io.BytesIO(b"ABC"), {0: Tensor(0, 2)}, 8, 8)
        with self.assertRaises(EOFError):
            cache.fetch(0, [0, 1])
        self.assertFalse(cache.entries)


class FileReplayTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "experts.bin"
        self.layers = [0, 12]
        self.layout, self.expected = fixture(self.path, self.layers, 64, 19)
        self.events = list(workload(23, self.layers, 4, 8))

    def run_case(self, width, slots, dram, limit):
        return replay(self.path, self.layout, self.events, width, slots, dram, limit, self.expected)

    def test_replay_matches_planner(self):
        for cap in (8, 13, 24, 64):
            count = 0
            for il in self.layers:
                trace = [(0, "draft", ids) for k, ids in self.events if k == il]
                count += demand_loads(trace, cap)
            result = self.run_case(8, cap, 320, 512)
            self.assertEqual(result["device_loads"], count)
            self.assertLessEqual(result["host_peak"], 320)
            self.assertEqual(result["file_bytes"], 64 * (count - result["dram_hits"]))

    def test_merge_preserves_payloads_and_volume(self):
        base = self.run_case(8, 32, 6144, 0)
        grouped = self.run_case(8, 32, 6144, 1024)
        self.assertLess(grouped["file_reads"], base["file_reads"])
        for k in ("dram_hits", "device_loads", "file_bytes"):
            self.assertEqual(grouped[k], base[k])

    def test_disabled_dram(self):
        result = self.run_case(1, 8, 0, 0)
        self.assertEqual(result["file_reads"], result["device_loads"])
        self.assertEqual(result["host_peak"], 0)

    def test_corruption_and_async_short_read(self):
        self.events = [(0, list(range(8)))]
        with self.path.open("r+b") as f:
            f.write(b"x" * 64)
        with self.assertRaisesRegex(ValueError, "Wrong payload"):
            self.run_case(8, 8, 512, 512)
        self.path.write_bytes(b"x")
        with self.assertRaises(EOFError):
            self.run_case(8, 8, 512, 512)
