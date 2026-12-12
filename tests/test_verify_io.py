import tempfile
import unittest
from pathlib import Path

from clover_offload.models.allocation import demand_loads
from clover_offload.replay import verify_io


class VerificationReplay(unittest.TestCase):
    def test_forward_order_and_suffix(self):
        block = [(layer, [[i] * 8 for i in range(8)]) for layer in verify_io.LAYERS]
        for stop, rollback, lengths in [
            (1, False, [8, 4, 2]),
            (3, False, [8, 4]),
            (4, True, [8, 4, 4]),
        ]:
            schedule = list(verify_io.events([(stop, block, block)], 8, 4, rollback))
            self.assertEqual(
                [(layer, len(ids) // 8) for layer, ids in schedule],
                [(layer, n) for n in lengths for layer in verify_io.LAYERS],
            )
            if stop == 4:
                self.assertEqual(schedule[-1][1][::8], [4, 5, 6, 7])

    def test_device_loads_match_independent_cache_model(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "io"
        rows = verify_io.run(root, 5, [1, 3], 8, 1, [0, 256], [11])
        self.assertEqual(len(rows), 12)
        for row in rows:
            events = list(
                verify_io.events(verify_io.workload(11, 5), 5, row["chunk"], row["rollback"])
            )
            expected = sum(
                demand_loads(((0, "", ids) for il, ids in events if il == layer), 8)
                for layer in verify_io.LAYERS
            )
            self.assertEqual(row["inputs"], 15)
            self.assertEqual(row["device_loads"], expected)
            self.assertLessEqual(row["file_bytes"], expected * 1024)
            if row["dram_kib"] == 0:
                self.assertEqual(row["file_bytes"], expected * 1024)
            if row["chunk"] == 1:
                self.assertEqual(row["rows_per_layer"], 40)
