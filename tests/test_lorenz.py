# Lorenz sanity tests. If the generator is wrong, every number
# after it is meaningless, so check the basics first.
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from lorenz_test import stability, trajectory  # noqa: E402


class TestLorenz(unittest.TestCase):
    def test_deterministic(self):
        self.assertTrue(np.allclose(trajectory([1, 1, 1], 100),
                                    trajectory([1, 1, 1], 100)))

    def test_finite_and_bounded(self):
        traj = trajectory([1, 1, 1], 5000)
        self.assertTrue(np.isfinite(traj).all())
        self.assertLess(np.abs(traj).max(), 60)

    def test_tiny_perturbation_grows(self):
        sep = stability()
        self.assertLess(sep[0], 1e-4)
        self.assertGreater(sep[-1], 0.1)


if __name__ == "__main__":
    unittest.main()
