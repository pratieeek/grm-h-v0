# Edge cases found in the code review on 2026-12-25.
# Most of these used to crash with a confusing message, or worse,
# quietly return a wrong answer. They should fail clearly now.
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grmh import GRMH, PartitionedMemory
from grmh.vectors import nearest


class TestEdgeCases(unittest.TestCase):
    def test_nearest_no_candidates(self):
        with self.assertRaises(ValueError):
            nearest(np.ones(4), {})

    def test_nearest_zero_query(self):
        # Used to return ('a', nan) instead of complaining.
        with self.assertRaises(ValueError):
            nearest(np.zeros(4), {"a": np.ones(4)})

    def test_nearest_after_swapping_values(self):
        # The cache bug: same dict, same size, values swapped.
        # It used to keep answering with the old vectors.
        cands = {"a": np.ones(4), "b": -np.ones(4)}
        self.assertEqual(nearest(np.ones(4), cands)[0], "a")
        cands["a"] = -np.ones(4)
        cands["b"] = np.ones(4)
        self.assertEqual(nearest(np.ones(4), cands)[0], "b")

    def test_zero_partitions_rejected(self):
        with self.assertRaises(ValueError):
            PartitionedMemory(dim=8, partitions=0)

    def test_context_dim_bigger_than_dim_rejected(self):
        with self.assertRaises(ValueError):
            GRMH(dim=64, context_dim=128)

    def test_predict_next_no_candidates(self):
        model = GRMH(dim=64, context_dim=16)
        with self.assertRaises(ValueError):
            model.predict_next("a", candidates={})


if __name__ == "__main__":
    unittest.main()
