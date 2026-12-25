# Adaptive partition search tests (v0.2 Step 1).
# Run: .venv/bin/python -m unittest discover -s tests -v
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grmh.memory import PartitionedMemory
from grmh.vectors import random_vector


def filled(adaptive=False, search=5, seed=7, n=200, dim=512, partitions=20):
    # Same setup as the noisy-key tests in test_memory.py, so the
    # numbers here are comparable with the top-1/top-5 behaviour.
    rng = np.random.default_rng(seed)
    keys = [random_vector(dim, rng) for _ in range(n)]
    values = [random_vector(dim, rng) for _ in range(n)]
    mem = PartitionedMemory(dim=dim, partitions=partitions,
                            max_per_partition=30, seed=seed,
                            search_partitions=search, adaptive=adaptive)
    for k, v in zip(keys, values):
        mem.store(k, v)
    return mem, keys, {i: values[i] for i in range(n)}, rng


def noisy_correct(mem, keys, candidates, rng, dim=512):
    correct = 0
    searched = []
    for i, key in enumerate(keys):
        query = key.copy()
        query[rng.random(dim) < 0.1] *= -1
        if mem.recall(query, candidates)[0] == i:
            correct += 1
        searched.append(mem.last_search_stats["searched_partitions"])
    return correct, searched


class TestAdaptiveSearch(unittest.TestCase):
    def test_adaptive_beats_top1_and_top5_on_noisy_keys(self):
        # The whole point: true partition often ranks below 5
        # under noise, adaptive keeps expanding until it finds it.
        scores = {}
        for label, kwargs in [("top1", dict(search=1)),
                              ("top5", dict(search=5)),
                              ("adaptive", dict(adaptive=True))]:
            mem, keys, candidates, rng = filled(**kwargs)
            scores[label], _ = noisy_correct(mem, keys, candidates, rng)
        self.assertGreater(scores["adaptive"], scores["top5"])
        self.assertGreater(scores["adaptive"], scores["top1"] + 20)

    def test_exact_recall_unchanged(self):
        # No regression on easy keys: adaptive must match top-5.
        results = {}
        for label, kwargs in [("top5", dict(search=5)),
                              ("adaptive", dict(adaptive=True))]:
            mem, keys, candidates, _ = filled(**kwargs)
            results[label] = sum(
                1 for i, k in enumerate(keys)
                if mem.recall(k, candidates)[0] == i)
        self.assertEqual(results["adaptive"], results["top5"])

    def test_easy_exact_query_stops_after_first_round(self):
        mem, keys, candidates, _ = filled(adaptive=True)
        mem.recall(keys[0], candidates)
        self.assertEqual(
            mem.last_search_stats["searched_partitions"], 1)
        self.assertEqual(mem.last_search_stats["rounds"], 1)

    def test_impossible_query_terminates_at_max(self):
        # A key that was never stored: search must end, at the
        # cap, not loop forever expanding.
        mem, keys, candidates, rng = filled(adaptive=True)
        stranger = random_vector(512, rng)
        mem.recall(stranger, candidates)
        self.assertLessEqual(
            mem.last_search_stats["searched_partitions"], 20)

    def test_searched_count_matches_round_widths(self):
        # Reported cost must be a real round width (1/3/5/10/20
        # here), never a made-up or double-counted number.
        mem, keys, candidates, rng = filled(adaptive=True)
        _, searched = noisy_correct(mem, keys, candidates, rng)
        self.assertTrue(set(searched) <= {1, 3, 5, 10, 20})
        # Noisy keys really do expand past round 1 sometimes.
        self.assertTrue(any(s > 1 for s in searched))

    def test_bad_adaptive_settings_rejected(self):
        with self.assertRaises(ValueError):
            PartitionedMemory(adaptive=True, adaptive_threshold=2.0)
        with self.assertRaises(ValueError):
            PartitionedMemory(adaptive=True,
                              adaptive_max_partitions=0)


if __name__ == "__main__":
    unittest.main()
