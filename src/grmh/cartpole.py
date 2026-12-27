# CartPole and the four agents I compare on it (v0.4).
#
# I wrote the physics myself from the classic equations instead of
# pulling in gym: one less dependency, and the constants below are
# the standard ones, so scores are comparable to published CartPole
# numbers. State is (x, x_dot, theta, theta_dot). Action 0 pushes
# left, action 1 pushes right. Reward is +1 per step survived,
# episode caps at 500, so 500 is a perfect score.
#
# Agents, all trained with the same budget (see docs/v0.4):
#   linear  - Q-learning on the raw state. The floor.
#   dqn     - small MLP Q-network with a target network.
#   grmh    - HDC hypervector encoding + context trace of the
#             previous state + partitioned replay, linear Q head.
#   adelic  - grmh, plus p-adic gating over hypervector blocks
#             (my isolated take on the GRM-I gating idea).
#
# Everything is numpy. No torch, no gym.

import math
from collections import deque

import numpy as np


# ---------------------------------------------------------------- env

class CartPole:
    # Standard constants, same as the classic problem.
    gravity = 9.8
    mass_cart = 1.0
    mass_pole = 0.1
    half_length = 0.5          # half the pole length
    force_mag = 10.0
    dt = 0.02
    x_limit = 2.4
    theta_limit = 12 * math.pi / 180   # 12 degrees in radians
    max_steps = 500

    def __init__(self, seed=0, gravity=None, mass_pole=None,
                 half_length=None, force_mag=None, init_range=0.05):
        # v0.5: physics constants can be overridden per instance
        # so the holdout test can change the dynamics without
        # touching the class defaults everyone else relies on.
        self.rng = np.random.default_rng(seed)
        self.state = None
        self.steps = 0
        if gravity is not None:
            self.gravity = gravity
        if mass_pole is not None:
            self.mass_pole = mass_pole
        if half_length is not None:
            self.half_length = half_length
        if force_mag is not None:
            self.force_mag = force_mag
        if not (0 < init_range <= 1.0):
            raise ValueError(f"init_range must be in (0, 1], got {init_range!r}")
        self.init_range = init_range

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # Small random start, uniform in [-init_range, init_range]
        # per component. Default 0.05 is the classic setup; the
        # holdout test widens it to probe unseen start states.
        self.state = self.rng.uniform(-self.init_range,
                                      self.init_range, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        if action not in (0, 1):
            raise ValueError(f"action must be 0 or 1, got {action!r}")
        if self.state is None:
            raise ValueError("call reset() before step()")

        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        total_mass = self.mass_cart + self.mass_pole
        polemass_length = self.mass_pole * self.half_length

        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Equations of motion for the cart-pole system.
        temp = (force + polemass_length * theta_dot ** 2 * sin_t) / total_mass
        theta_acc = (self.gravity * sin_t - cos_t * temp) / (
            self.half_length * (4.0 / 3.0 - self.mass_pole * cos_t ** 2 / total_mass)
        )
        x_acc = temp - polemass_length * theta_acc * cos_t / total_mass

        # Euler integration, same as the classic implementation.
        x = x + self.dt * x_dot
        x_dot = x_dot + self.dt * x_acc
        theta = theta + self.dt * theta_dot
        theta_dot = theta_dot + self.dt * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=float)
        self.steps += 1
        done = (
            x < -self.x_limit or x > self.x_limit
            or theta < -self.theta_limit or theta > self.theta_limit
            or self.steps >= self.max_steps
        )
        return self.state.copy(), 1.0, bool(done)


def normalise(state):
    # Rough scales so every component lands near [-1, 1] in normal
    # play. Velocities can exceed that, so clip to keep one wild
    # value from dominating the encoding.
    s = np.asarray(state, dtype=float)
    if s.shape != (4,) or not np.all(np.isfinite(s)):
        raise ValueError(f"state must be 4 finite numbers, got {state!r}")
    scale = np.array([2.4, 3.0, 0.2095, 3.0])
    return np.clip(s / scale, -2.0, 2.0)


# ------------------------------------------------------------- replay

class Replay:
    """Plain uniform replay buffer."""

    def __init__(self, capacity=10000):
        self.buf = deque(maxlen=capacity)

    def add(self, item):
        self.buf.append(item)

    def sample(self, batch, rng):
        idx = rng.integers(0, len(self.buf), size=batch)
        return [self.buf[i] for i in idx]

    def __len__(self):
        return len(self.buf)


class PartitionedReplay:
    """Replay split into partitions by a coarse state key.

    Idea from the v0.1 partitioned memory: rare states (pole
    falling fast, cart near the edge) get drowned out in a uniform
    buffer because most transitions look alike. Sampling evenly
    across partitions keeps those rare-but-important transitions
    in every batch.
    """

    def __init__(self, capacity=10000, partitions=8):
        self.parts = [deque(maxlen=capacity // partitions)
                      for _ in range(partitions)]

    @staticmethod
    def key(state):
        # Signs of x, theta, theta_dot -> 8 buckets. Crude on
        # purpose; it only has to separate "falling left fast"
        # from "balanced in the middle".
        x, _, theta, theta_dot = state
        return (int(x > 0) << 2) | (int(theta > 0) << 1) | int(theta_dot > 0)

    def add(self, item, state):
        self.parts[self.key(state)].append(item)

    def sample(self, batch, rng):
        nonempty = [p for p in self.parts if len(p) > 0]
        out = []
        for i in range(batch):
            part = nonempty[i % len(nonempty)]
            out.append(part[rng.integers(0, len(part))])
        return out

    def __len__(self):
        return sum(len(p) for p in self.parts)


# ------------------------------------------------------------- agents
# Common shape: feature(state, prev_state) -> vector the Q head
# reads; q_values(feature); learn(batch) does one TD update.
# The training loop stores features in replay, so context is
# frozen into the transition exactly as the agent saw it.

class LinearQ:
    name = "linear"

    def __init__(self, seed=0, lr=0.0005):
        self.lr = lr
        self.W = np.zeros((5, 2))
        self.W_target = self.W.copy()
        self.updates = 0

    @property
    def n_params(self):
        return self.W.size

    def feature(self, state, prev_state=None):
        return np.append(normalise(state), 1.0)

    def q_values(self, feat):
        return feat @ self.W

    def learn(self, batch, gamma=0.99):
        feats = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_feats = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=float)

        q = feats @ self.W
        q_next = next_feats @ self.W_target
        target = rewards + gamma * (1 - dones) * q_next.max(axis=1)
        # Semi-gradient TD on the taken action only.
        err = target - q[np.arange(len(batch)), actions]
        grad = feats * err[:, None]
        for a in (0, 1):
            mask = actions == a
            if mask.any():
                self.W[:, a] += self.lr * grad[mask].mean(axis=0)
        self._maybe_sync()

    def _maybe_sync(self):
        self.updates += 1
        if self.updates % 100 == 0:
            self.W_target = self.W.copy()


class DQN:
    name = "dqn"

    def __init__(self, seed=0, lr=0.001, hidden=128):
        rng = np.random.default_rng(seed)
        self.lr = lr
        # He init for the ReLU layers, small output layer.
        self.W1 = rng.normal(0, math.sqrt(2 / 4), (4, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, 0.01, (hidden, 2))
        self.b3 = np.zeros(2)
        self._sync_target()
        self.updates = 0

    @property
    def n_params(self):
        return sum(w.size for w in
                   (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3))

    def feature(self, state, prev_state=None):
        return normalise(state)

    def _forward(self, X, target=False):
        if target:
            W1, b1, W2, b2, W3, b3 = (self.tW1, self.tb1, self.tW2,
                                      self.tb2, self.tW3, self.tb3)
        else:
            W1, b1, W2, b2, W3, b3 = (self.W1, self.b1, self.W2,
                                      self.b2, self.W3, self.b3)
        h1 = np.maximum(0, X @ W1 + b1)
        h2 = np.maximum(0, h1 @ W2 + b2)
        return h2 @ W3 + b3, (X, h1, h2)

    def q_values(self, feat):
        q, _ = self._forward(feat[None, :])
        return q[0]

    def learn(self, batch, gamma=0.99):
        X = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        X_next = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=float)
        n = len(batch)

        q_next, _ = self._forward(X_next, target=True)
        target = rewards + gamma * (1 - dones) * q_next.max(axis=1)

        q, (x_in, h1, h2) = self._forward(X)
        err = q[np.arange(n), actions] - target
        # Huber-ish clip keeps early wild TD errors from wrecking
        # the net; plain squared loss was unstable in my first try.
        err = np.clip(err, -10, 10)
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = 2 * err / n

        dW3 = h2.T @ dq
        db3 = dq.sum(axis=0)
        dh2 = (dq @ self.W3.T) * (h2 > 0)
        dW2 = h1.T @ dh2
        db2 = dh2.sum(axis=0)
        dh1 = (dh2 @ self.W2.T) * (h1 > 0)
        dW1 = x_in.T @ dh1
        db1 = dh1.sum(axis=0)

        for w, g in ((self.W1, dW1), (self.b1, db1), (self.W2, dW2),
                     (self.b2, db2), (self.W3, dW3), (self.b3, db3)):
            w -= self.lr * g

        self.updates += 1
        if self.updates % 100 == 0:
            self._sync_target()

    def _sync_target(self):
        self.tW1, self.tb1 = self.W1.copy(), self.b1.copy()
        self.tW2, self.tb2 = self.W2.copy(), self.b2.copy()
        self.tW3, self.tb3 = self.W3.copy(), self.b3.copy()


class GRMHCartPole:
    """GRM-H features with a linear Q head.

    State -> bipolar hypervector via a fixed random projection
    (the representation map), plus a decaying context trace:
    feature = [hv(state) | 0.25 * hv(prev_state)]. The Q head is
    linear on that, trained by the same TD rule as everyone else.
    """

    name = "grmh"

    def __init__(self, seed=0, lr=0.005, dim=256, context_weight=0.25,
                 double_q=False, weight_decay=0.0, proj_scale=1.5):
        rng = np.random.default_rng(seed + 1000)
        self.lr = lr
        self.lr0 = lr
        # Double-Q: pick the next action with the online head,
        # value it with the target head. Plain max-over-target
        # overestimates Q, and one bad overestimate can lock a
        # seed into a useless policy (seed 4 scored 9 in v0.4).
        self.double_q = double_q
        self.dim = dim
        self.context_weight = context_weight
        # Fixed random projection; scale picked so a typical state
        # flips a good fraction of bits vs a nearby state.
        self.weight_decay = weight_decay
        self.proj = rng.normal(0, proj_scale, (dim, 4))
        # Head reads [current hv | context hv], so 2*dim inputs.
        self.W = np.zeros((2 * dim, 2))
        self.W_target = self.W.copy()
        self.updates = 0

    @property
    def n_params(self):
        # Trainable params only; the projection is fixed. I report
        # both numbers in the results so this is not hiding size.
        return self.W.size

    @property
    def n_fixed(self):
        return self.proj.size

    def hypervector(self, state):
        # Soft bipolar hypervector: tanh instead of sign. Hard sign
        # threw away how far the state was from each projection
        # boundary and training collapsed on most seeds (184 mean);
        # tanh keeps values in [-1, 1] like a bipolar vector but
        # preserves that margin information.
        return np.tanh(self.proj @ normalise(state))

    def feature(self, state, prev_state=None):
        # Context goes in its own block, NOT added into the current
        # hypervector. My first version added them and it hurt a
        # lot: the same state with a different previous state gave
        # a different Q, so TD targets kept moving. As a separate
        # block the head can use context when it helps and ignore
        # it when the task is Markov, like CartPole.
        hv = self.hypervector(state)
        if prev_state is not None:
            ctx = self.context_weight * self.hypervector(prev_state)
        else:
            ctx = np.zeros(self.dim)
        # Scale down so the linear head sees O(1) inputs; without
        # this the TD updates are ~16x too big and it diverges.
        return np.concatenate([hv, ctx]) / math.sqrt(self.dim)

    def q_values(self, feat):
        return feat @ self.W

    def learn(self, batch, gamma=0.99):
        feats = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_feats = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=float)

        q = feats @ self.W
        q_next = next_feats @ self.W_target
        if self.double_q:
            best = (next_feats @ self.W).argmax(axis=1)
            next_value = q_next[np.arange(len(batch)), best]
        else:
            next_value = q_next.max(axis=1)
        target = rewards + gamma * (1 - dones) * next_value
        err = np.clip(target - q[np.arange(len(batch)), actions], -10, 10)
        grad = feats * err[:, None]
        for a in (0, 1):
            mask = actions == a
            if mask.any():
                self.W[:, a] += self.lr * grad[mask].mean(axis=0)
        if self.weight_decay:
            # Pull the head back toward zero so one early TD
            # blow-up cannot saturate Q for every state.
            self.W *= (1.0 - self.lr * self.weight_decay)
        self.updates += 1
        if self.updates % 100 == 0:
            self.W_target = self.W.copy()


class AdelicGRMH(GRMHCartPole):
    """GRM-H + adelic gating, the GRM-I idea as one isolated change.

    The hypervector is split into 4 blocks. A gate for each block
    comes from p-adic digits (primes 2, 3, 5, 7) of an integer
    signature of the quantised state, softmaxed over the blocks.
    Blocks are scaled by 4*gate so the average scale stays 1 and
    the Q head sees the same overall magnitude as plain GRM-H.
    """

    name = "adelic"
    primes = (2, 3, 5, 7)

    def feature(self, state, prev_state=None):
        feat = super().feature(state, prev_state)
        gate = self._gate(state)
        blocks = feat.reshape(4, len(feat) // 4)
        return (blocks * (4 * gate)[:, None]).ravel()

    def _gate(self, state):
        # Quantise each normalised component to an integer in
        # [0, 40] and pack into one signature integer.
        q = np.round((normalise(state) + 2) * 10).astype(int)
        sig = int(q[0] + 41 * q[1] + 41 ** 2 * q[2] + 41 ** 3 * q[3])
        # One p-adic digit per prime, scaled to [0, 1].
        scores = np.array([
            (sig % 2) / 1,
            ((sig // 2) % 3) / 2,
            ((sig // 6) % 5) / 4,
            ((sig // 30) % 7) / 6,
        ], dtype=float)
        # Softmax with a mild temperature: gates should tilt the
        # representation, not switch blocks fully off.
        e = np.exp(0.5 * (scores - scores.max()))
        return e / e.sum()


AGENTS = {
    "linear": LinearQ,
    "dqn": DQN,
    "grmh": GRMHCartPole,
    "adelic": AdelicGRMH,
}


# ------------------------------------------------------------ training

def evaluate(agent, episodes=20, seed_start=10000,
             obs_noise=0.0, action_noise=0.0, env_kwargs=None,
             mirror=False):
    """Greedy evaluation on held-out seeds. No learning.

    env_kwargs changes the physics (holdout splits); mirror=True
    shows the agent the sign-flipped state and flips its action
    back. The dynamics are exactly symmetric under that flip, so
    a score drop under mirror means an asymmetric, memorised
    policy rather than a harder task.
    """
    scores = []
    for ep in range(episodes):
        env = CartPole(**(env_kwargs or {}))
        state = env.reset(seed=seed_start + ep)
        rng = np.random.default_rng(seed_start + 5000 + ep)
        prev, total, done = None, 0, False
        while not done:
            seen = state
            if obs_noise > 0:
                # Noise on what the agent sees, in normalised
                # units; the env still steps on the true state.
                seen = state + rng.normal(0, obs_noise, 4) * \
                    np.array([2.4, 3.0, 0.2095, 3.0])
            shown = -seen if mirror else seen
            shown_prev = -prev if (mirror and prev is not None) else prev
            feat = agent.feature(shown, shown_prev)
            action = int(np.argmax(agent.q_values(feat)))
            if mirror:
                action = 1 - action
            if action_noise > 0 and rng.random() < action_noise:
                action = 1 - action
            prev = seen
            state, reward, done = env.step(action)
            total += reward
        scores.append(total)
    return float(np.mean(scores)), float(np.std(scores)), scores


def train(agent_name, seed=0, episodes=100000, batch_size=64,
          gamma=0.99, warmup=500, max_steps=50000,
          agent_kwargs=None, lr_final_frac=None, env_kwargs=None,
          partitioned_replay=None):
    """Train one agent with the shared budget. Returns (agent, log).

    Same episodes / batch / epsilon schedule / gamma for every
    agent. GRM-H variants get partitioned replay (part of their
    design); linear and DQN get uniform replay.
    """
    rng = np.random.default_rng(seed)
    agent = AGENTS[agent_name](seed=seed, **(agent_kwargs or {}))
    lr0 = agent.lr
    # partitioned_replay=None keeps the v0.4 default (GRM-H
    # variants partitioned, baselines uniform); the holdout
    # ablation forces uniform replay for GRM-H explicitly.
    if partitioned_replay is None:
        partitioned = agent_name in ("grmh", "adelic")
    else:
        partitioned = partitioned_replay
    replay = PartitionedReplay() if partitioned else Replay()
    env = CartPole(seed=seed, **(env_kwargs or {}))

    train_scores, eval_curve = [], []
    total_steps = 0
    next_eval = 5000
    for ep in range(episodes):
        if total_steps >= max_steps:
            break
        # Epsilon decays 1.0 -> 0.05 over the first 60% of the
        # step budget. Budget is env steps, not episodes: a good
        # agent's episodes are 50x longer, so an episode budget
        # would quietly give it 50x the compute.
        frac = min(1.0, total_steps / (0.6 * max_steps))
        epsilon = 1.0 + frac * (0.05 - 1.0)
        if lr_final_frac is not None:
            # Linear lr decay to lr_final_frac * lr0 by the end of
            # the budget. Late training should refine a good
            # policy, not blow it up with full-size updates.
            p = min(1.0, total_steps / max_steps)
            agent.lr = lr0 * (1.0 + p * (lr_final_frac - 1.0))

        state = env.reset(seed=int(rng.integers(0, 10 ** 6)))
        prev, done, score = None, False, 0
        while not done:
            feat = agent.feature(state, prev)
            if rng.random() < epsilon:
                action = int(rng.integers(0, 2))
            else:
                action = int(np.argmax(agent.q_values(feat)))
            next_state, reward, done = env.step(action)
            next_feat = agent.feature(next_state, state)
            item = (feat, action, reward, next_feat, float(done))
            if partitioned:
                replay.add(item, state)
            else:
                replay.add(item)
            total_steps += 1
            if len(replay) >= warmup:
                agent.learn(replay.sample(batch_size, rng), gamma=gamma)
            prev, state = state, next_state
            score += reward
        train_scores.append(score)

        if total_steps >= next_eval:
            mean, _, _ = evaluate(agent, episodes=10, seed_start=20000)
            eval_curve.append((total_steps, mean))
            next_eval += 5000

    if lr_final_frac is not None:
        agent.lr = lr0 * lr_final_frac
    log = {
        "agent": agent_name,
        "seed": seed,
        "train_scores": train_scores,
        "eval_curve": eval_curve,
        "total_steps": total_steps,
        "n_params": agent.n_params,
        "n_fixed": getattr(agent, "n_fixed", 0),
    }
    return agent, log
