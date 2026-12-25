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


class TestNoisyKeySearch(unittest.TestCase):
    # The top-5 search exists because noisy keys often route to
    # the wrong partition. These tests pin that behaviour down
    # so a future refactor cannot quietly remove the fix.

    def _filled(self, search):
        import numpy as np

        from grmh.memory import PartitionedMemory
        from grmh.vectors import random_vector

        rng = np.random.default_rng(7)
        keys = [random_vector(512, rng) for _ in range(200)]
        values = [random_vector(512, rng) for _ in range(200)]
        mem = PartitionedMemory(dim=512, partitions=20,
                                max_per_partition=30, seed=7,
                                search_partitions=search)
        for k, v in zip(keys, values):
            mem.store(k, v)
        return mem, keys, {i: values[i] for i in range(200)}, rng

    def test_top5_beats_top1_on_noisy_keys(self):
        scores = {}
        for search in (1, 5):
            mem, keys, candidates, rng = self._filled(search)
            correct = 0
            for i, key in enumerate(keys):
                query = key.copy()
                flips = rng.random(512) < 0.1
                query[flips] *= -1
                if mem.recall(query, candidates)[0] == i:
                    correct += 1
            scores[search] = correct
        self.assertGreater(scores[5], scores[1] + 20)

    def test_route_top_order_and_length(self):
        mem, keys, _, _ = self._filled(5)
        top = mem.route_top(keys[0])
        self.assertEqual(len(top), 5)
        self.assertEqual(top[0], mem.route(keys[0]))
        # Routing scores tie a lot (whole numbers), route_top
        # must break ties the same way route() does, for every
        # key, not just the first one we happened to check.
        for key in keys:
            self.assertEqual(mem.route_top(key, k=1)[0], mem.route(key))
        # Asking for more than exists just returns all of them.
        self.assertEqual(len(mem.route_top(keys[0], k=999)), 20)

    def test_bad_search_partitions_rejected(self):
        from grmh.memory import PartitionedMemory

        with self.assertRaises(ValueError):
            PartitionedMemory(search_partitions=0)
