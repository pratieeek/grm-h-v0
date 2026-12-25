import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grmh import GRMH


class TestContext(unittest.TestCase):
    def test_learns_simple_sequence(self):
        model = GRMH(dim=512, context_dim=128)
        # Teach it a -> b -> c a few times, then ask what follows a.
        for _ in range(20):
            model.learn_sequence(["a", "b", "c"])
        name, _score = model.predict_next("a")
        self.assertEqual(name, "b")

    def test_refine_steps_zero_still_works(self):
        # Ablation switch: refine_steps=0 should not break recall.
        model = GRMH(dim=1024, partitions=5, refine_steps=0)
        model.remember("paris", "france")
        model.remember("delhi", "india")
        self.assertEqual(model.recall("paris")[0], "france")


if __name__ == "__main__":
    unittest.main()
