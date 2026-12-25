# Basic memory checks. Run: python3 -m unittest discover tests
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grmh import GRMH, PartitionedMemory
from grmh.vectors import vector_for_name


class TestMemory(unittest.TestCase):
    def test_remember_and_recall(self):
        model = GRMH(dim=1024, partitions=10, max_per_partition=20)
        pairs = [(f"key{i}", f"value{i}") for i in range(30)]
        for k, v in pairs:
            model.remember(k, v)

        correct = sum(1 for k, v in pairs if model.recall(k)[0] == v)
        # Not demanding 100%, partitions can get crowded by routing.
        self.assertGreaterEqual(correct, 25)

    def test_overflow_is_reported(self):
        mem = PartitionedMemory(dim=256, partitions=1, max_per_partition=2)
        results = [
            mem.store(vector_for_name(f"k{i}", 256),
                      vector_for_name(f"v{i}", 256))
            for i in range(4)
        ]
        self.assertEqual(results, [True, True, False, False])
        self.assertEqual(mem.stats()["overflow"], 2)

    def test_same_name_same_vector(self):
        a = vector_for_name("hello", 128)
        b = vector_for_name("hello", 128)
        self.assertTrue((a == b).all())


if __name__ == "__main__":
    unittest.main()
