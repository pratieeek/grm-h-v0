# GRM-H v0.4 planning — CartPole RL baseline

Author: Prateek Rai
Status: released as part of v0.5.

## Why CartPole first

Boss direction is RL first, then generalise towards VLA / the Kaggle
Generalist Gaming Agent. Before any game agent, I need one clean RL
number I trust. CartPole is the smallest honest test: balance a pole
on a cart, move left or right, episode ends when the pole falls past
12 degrees or the cart leaves the track. Max score 500.

If GRM-H cannot learn this, it will not learn a game. If it can,
the next step is a harder env (Acrobot / MountainCar, then a gym
game with pixels).

## Questions I want answered

1. Can GRM-H context + memory learn control at all, vs a plain
   linear Q-learner and a small DQN?
2. Does the adelic gating idea from GRM-I help, hurt, or do nothing
   when everything else is held fixed? (ablation, not a claim)
3. How badly does each agent break under observation noise and
   action noise? Kaggle games will not be clean.

## Fairness rules (matched compute)

- Same env, same physics constants as the classic CartPole
  (gravity 9.8, cart mass 1.0, pole mass 0.1, half-length 0.5,
  force 10, dt 0.02, limits x=2.4, theta=12 deg, cap 500 steps).
  I implement the equations myself so there is no gym dependency
  and every run is reproducible from numpy alone.
- Same training budget for every agent: same 50,000 env steps (not episodes: a good agent's episodes are far longer),
  same replay size, same batch size, one gradient/TD update per
  env step, same epsilon schedule, same gamma.
- 5 seeds per agent. Report mean +/- std, not the best seed.
- Evaluation is greedy (epsilon 0) on separate eval seeds the
  agent never trained on.
- Parameter counts are reported, not hidden. DQN has more
  parameters than linear; that is part of the comparison.
- Learning rates are the one thing tuned per agent, because a
  single lr that suits a 10-parameter linear model will blow up a
  256-dim random-feature model. Tuned values are written down.

## Agents

1. **Linear Q** — raw normalised state (4 numbers) + bias,
   Q-learning with replay. The floor.
2. **DQN** — small MLP 4-64-64-2, replay, target network.
   The standard baseline everyone compares against.
3. **GRM-H** — state encoded as a bipolar HDC hypervector
   (random projection, sign), plus a decaying context trace of
   the previous hypervector, linear Q head on top. Replay is
   partitioned by state prototype so rare states are not drowned
   out by common ones (the partitioned-memory idea from v0.1).
4. **GRM-H + adelic gating** — same as 3, but the hypervector is
   split into 4 blocks and each block is scaled by a gate computed
   from p-adic digits (primes 2, 3, 5) of a quantised state
   signature, softmax over experts. This is my take on the GRM-I
   gating, isolated as one change.

## Noise variants

After clean training, evaluate the trained agents (no retraining)
under:
- observation noise: Gaussian noise on the state the agent sees
  (the env still steps on the true state), sigma 0.05 and 0.1
  on normalised state.
- action noise: with probability 0.1 / 0.2 the opposite action
  is executed.

This measures robustness, not adaptation. Say so in the report.

## What "good" looks like

- Solved = mean greedy eval >= 475/500 (the usual CartPole bar).
- I will report whatever happens, including if linear wins.
  CartPole is easy and mostly Markov, so context may not help
  here. That would be a finding, not a failure: it tells me
  context needs a partially-observed task to matter (next step:
  occluded / flickering CartPole).

## Files

- `src/grmh/cartpole.py` — env + agents
- `experiments/cartpole_test.py` — 5-seed run, writes results
- `tests/test_cartpole.py` — physics + agent sanity tests
- `output/v0.4/` — charts, results table, terminal output
