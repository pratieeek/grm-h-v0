# Tests for the CartPole env and agents (v0.4).
# Run: python3 -m unittest tests.test_cartpole

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grmh.cartpole import (AGENTS, CartPole, GRMHCartPole,
                           PartitionedReplay, evaluate, normalise, train)


class TestEnv(unittest.TestCase):
    def test_reset_is_small_and_seeded(self):
        a = CartPole().reset(seed=3)
        b = CartPole().reset(seed=3)
        self.assertTrue(np.allclose(a, b))
        self.assertTrue(np.all(np.abs(a) <= 0.05))

    def test_step_moves_and_rewards(self):
        env = CartPole()
        env.reset(seed=0)
        state, reward, done = env.step(1)
        self.assertEqual(reward, 1.0)
        self.assertEqual(state.shape, (4,))
        self.assertFalse(done)

    def test_bad_action_rejected(self):
        env = CartPole()
        env.reset(seed=0)
        with self.assertRaises(ValueError):
            env.step(2)

    def test_step_before_reset_rejected(self):
        with self.assertRaises(ValueError):
            CartPole().step(0)

    def test_falling_pole_ends_episode(self):
        env = CartPole()
        env.reset(seed=0)
        env.state = np.array([0.0, 0.0, 0.5, 0.0])  # way past 12 deg
        _, _, done = env.step(0)
        self.assertTrue(done)

    def test_determinism(self):
        def rollout():
            env = CartPole()
            s = env.reset(seed=9)
            out = []
            for i in range(30):
                s, r, d = env.step(i % 2)
                out.append(s.copy())
                if d:
                    break
            return np.array(out)
        self.assertTrue(np.allclose(rollout(), rollout()))


class TestAgents(unittest.TestCase):
    def test_all_agents_give_two_q_values(self):
        state = np.array([0.1, 0.0, 0.05, 0.0])
        for name, cls in AGENTS.items():
            agent = cls(seed=0)
            q = agent.q_values(agent.feature(state, None))
            self.assertEqual(q.shape, (2,), name)
            self.assertTrue(np.all(np.isfinite(q)), name)

    def test_normalise_rejects_junk(self):
        for junk in ([1, 2], [np.nan, 0, 0, 0], "nope", None):
            with self.assertRaises(ValueError):
                normalise(junk)

    def test_partitioned_replay_samples_evenly(self):
        replay = PartitionedReplay()
        rng = np.random.default_rng(0)
        # Fill only two partitions, sample should still work.
        for i in range(20):
            replay.add(i, np.array([1.0, 0, 1.0, 0]))
            replay.add(100 + i, np.array([-1.0, 0, -1.0, 0]))
        batch = replay.sample(32, rng)
        self.assertEqual(len(batch), 32)

    def test_short_training_run_learns_something(self):
        # Tiny budget, just checking the loop runs end to end and
        # the agent is not worse than random (~22) by a lot.
        agent, log = train("grmh", seed=0, max_steps=10000)
        mean, _, _ = evaluate(agent, episodes=5)
        self.assertGreater(mean, 15)
        self.assertGreater(log["total_steps"], 0)

    def test_double_q_learn_runs_and_stays_finite(self):
        agent = GRMHCartPole(seed=0, double_q=True)
        rng = np.random.default_rng(0)
        batch = [(agent.feature(rng.normal(0, 0.1, 4), None),
                  int(rng.integers(0, 2)), 1.0,
                  agent.feature(rng.normal(0, 0.1, 4), None), 0.0)
                 for _ in range(32)]
        agent.learn(batch)
        self.assertTrue(np.all(np.isfinite(agent.W)))

    def test_lr_decay_reaches_final_fraction(self):
        agent, _ = train("grmh", seed=0, max_steps=6000,
                         agent_kwargs={"double_q": True},
                         lr_final_frac=0.1)
        self.assertAlmostEqual(agent.lr, agent.lr0 * 0.1, places=6)


if __name__ == "__main__":
    unittest.main()
