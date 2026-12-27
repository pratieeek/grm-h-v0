# Tests for the v0.5 holdout machinery.
#
# The three things that must be true or the experiment means
# nothing: physics overrides actually change the dynamics,
# mirroring is an exact symmetry of the env, and evaluation
# never changes agent weights (no retraining on B).

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grmh.cartpole import CartPole, GRMHCartPole, evaluate  # noqa: E402


class TestHoldout(unittest.TestCase):
    def test_defaults_unchanged(self):
        env = CartPole()
        self.assertEqual(env.gravity, 9.8)
        self.assertEqual(env.mass_pole, 0.1)
        self.assertEqual(env.half_length, 0.5)
        self.assertEqual(env.force_mag, 10.0)
        self.assertEqual(env.init_range, 0.05)

    def test_physics_override_changes_dynamics(self):
        state = np.array([0.1, -0.2, 0.05, 0.3])
        a, b = CartPole(), CartPole(gravity=15.0, mass_pole=0.2,
                                    half_length=0.75, force_mag=8.0)
        a.state, b.state = state.copy(), state.copy()
        next_a, _, _ = a.step(1)
        next_b, _, _ = b.step(1)
        self.assertFalse(np.allclose(next_a, next_b))

    def test_override_does_not_leak_to_class(self):
        CartPole(gravity=15.0)
        self.assertEqual(CartPole.gravity, 9.8)
        self.assertEqual(CartPole().gravity, 9.8)

    def test_mirror_is_exact_symmetry(self):
        for kw in ({}, {"gravity": 15.0, "mass_pole": 0.2,
                        "half_length": 0.75, "force_mag": 8.0}):
            e1, e2 = CartPole(**kw), CartPole(**kw)
            s = np.array([0.1, -0.2, 0.05, 0.3])
            e1.state, e2.state = s.copy(), -s.copy()
            n1, _, d1 = e1.step(1)
            n2, _, d2 = e2.step(0)
            np.testing.assert_allclose(n1, -n2, atol=1e-12)
            self.assertEqual(d1, d2)

    def test_wide_starts_stay_in_range(self):
        env = CartPole(init_range=0.25)
        for seed in range(50):
            s = env.reset(seed=seed)
            self.assertTrue(np.all(np.abs(s) <= 0.25))

    def test_bad_init_range_rejected(self):
        for bad in (0, -0.1, 2.0):
            with self.assertRaises(ValueError):
                CartPole(init_range=bad)

    def test_evaluation_does_not_change_weights(self):
        agent = GRMHCartPole(seed=0, proj_scale=1.0, double_q=True)
        before = agent.W.copy()
        evaluate(agent, episodes=3)
        evaluate(agent, episodes=3, mirror=True)
        evaluate(agent, episodes=3,
                 env_kwargs={"gravity": 15.0, "init_range": 0.25})
        np.testing.assert_array_equal(before, agent.W)

    def test_mirror_eval_runs_and_scores(self):
        agent = GRMHCartPole(seed=0, proj_scale=1.0, double_q=True)
        mean, std, scores = evaluate(agent, episodes=5, mirror=True)
        self.assertEqual(len(scores), 5)
        self.assertTrue(0 < mean <= 500)


if __name__ == "__main__":
    unittest.main()
