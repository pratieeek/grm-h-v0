# v0.5 planning — holdout generalisation test

Author: Prateek Rai
Status: released in v0.5. Written before the experiment code.

## Why

Every GRM-H number so far (memory recall, Lorenz, CartPole v0.4)
trains and tests on the same task distribution. That cannot tell
generalisation apart from memorisation. The team hit exactly this
on 26 Dec: a model that could play one level and not the next,
unseen one. This version asks the same question of my own agents,
in a form I can measure honestly: train on physics A, freeze the
weights, test on physics B the agent has never seen. No
retraining, no fine-tuning, no peeking at B during training.

## Design

Train distribution A (the only thing any agent ever trains on):
standard CartPole — gravity 9.8, pole mass 0.1, half-length 0.5,
force 10, start states uniform in [-0.05, 0.05].

Holdout distributions B (evaluation only, greedy, 20 episodes
each, held-out start seeds):

| Split | Change vs A | What it tests |
|---|---|---|
| A (control) | none | did it learn the train task at all |
| B1 mild physics | gravity 12.0, pole mass 0.15, half-length 0.6, force 9 | small dynamics shift |
| B2 hard physics | gravity 15.0, pole mass 0.2, half-length 0.75, force 8 | large dynamics shift |
| B3 wide starts | start states uniform in [-0.25, 0.25] | unseen region of state space |
| B4 mirror | state mirrored (x, x_dot, theta, theta_dot sign-flipped) and action flipped back | symmetry the true dynamics obey; a memorised asymmetric policy breaks here |

B4 note: CartPole dynamics are exactly symmetric under mirroring,
so a policy that learned the *task* should score the same
mirrored; a policy that memorised one-sided trajectories should
not. This is the cheapest memorisation check I have.

Also reported: generalisation gap = A score − B score, and
retention = B / A, per agent. Raw B scores alone flatter agents
that were simply better on A.

## Agents (matched budget: 50k env steps, batch 64, same epsilon
schedule, gamma 0.99, 5 seeds 0–4)

- linear — Linear Q on raw state (floor)
- dqn — MLP 128 DQN (strong baseline; batch 64 hurt it in v0.4,
  that caveat carries over and is stated in the report)
- grmh — stabilised v0.4 config: proj_scale 1.0, double-Q,
  lr decay to 10% (490 ± 16 on A in v0.4)
- grmh_no_context — ablation: context_weight 0
- grmh_uniform — ablation: uniform replay instead of partitioned

Ablations answer whether the GRM-H pieces (context trace,
partitioned replay) help or hurt transfer, not just A score.

## Pass / fail, decided before running

- Generalisation is *supported* for an agent if B1 retention
  ≥ 0.7 and B4 mirror score is within 15% of A.
- It is *not* supported if B1 retention < 0.5 or the mirror
  check collapses, whatever the A score is.
- GRM-H beats baselines on transfer only if its B1/B2 means are
  above both linear and DQN. A win on A alone does not count.

## Honest limits (stated up front)

- CartPole physics shifts are a proxy for "unseen level", not a
  game. Same observation/action space, same reward.
- 5 seeds is small; std bars will be wide. No significance claim.
- DQN here is a small numpy MLP at batch 64, not a tuned DQN.
- Zero-shot only. Few-shot adaptation to B is a different
  question, parked for later.

## Deliverables

- `experiments/holdout_test.py` — one command reproduces all
- `results/holdout_results.json` / `.md`, chart in `results/charts/`
- `tests/test_holdout.py` — physics params, mirror symmetry,
  no-retraining guarantee (weights unchanged by evaluation)
- `docs/v0.5/02-report.md`, `03-errors-tackled-and-solved.md`
- README version-comparison table gains a v0.5 column (local)

## Addendum (after smoke run, before full run)

The 1-seed / 5k-step smoke run hit the 500 ceiling on B1 and B2
for GRM-H, and a hand-tuned PD controller also scores 500 on
B1/B2 and even on much more extreme physics. A good CartPole
policy is apparently a robust PD-like controller, so physics
shifts alone barely discriminate. Two exploratory splits were
added before the full run: B5 extreme physics (gravity 25,
pole mass 0.5, half-length 1.25, force 5) and B6 hard physics
plus wide starts combined. The pre-registered pass/fail
criteria above are unchanged and still use B1 + B4. Reversed
force was considered and rejected: flipping action semantics
is a new task, not generalisation.
