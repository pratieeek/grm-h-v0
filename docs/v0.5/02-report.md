# v0.5 report — holdout generalisation test

Author: Prateek Rai
Status: released in v0.5. Planning and pass/fail criteria
were written before the run (`01-planning.md`).

## Question

Train on standard CartPole (A), freeze the weights, test
zero-shot on unseen physics / start states (B). Does the agent
generalise, or did it memorise A? This is the same failure the
team saw on 26 Dec — one level solved, the next unseen level
not — measured on my own agents.

## Setup

50,000 env steps, batch 64, seeds 0–4, greedy eval, 20 episodes
per split. Training distribution is A only for every agent.
Evaluation never updates weights (verified by snapshot test).
Splits: B1 mild physics (gravity 12, pole mass 0.15,
half-length 0.6, force 9), B2 hard physics (15 / 0.2 / 0.75 /
8), B3 wide starts ([-0.25, 0.25] vs train [-0.05, 0.05]),
B4 mirrored state/action, B5 extreme physics (25 / 0.5 / 1.25
/ 5), B6 hard physics + wide starts. B5/B6 were added after a
smoke run hit the ceiling on B1/B2; see errors doc. A
hand-tuned PD controller scores 500 on A/B1/B2/B5 and 450 on
B3/B6, so every split is solvable — failures are policy
failures, not impossible tasks.

## Results (mean ± std over 5 seeds, max 500)

| Agent | A train | B1 mild | B2 hard | B3 wide | B4 mirror | B5 extreme | B6 hard+wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Q | 165 ± 178 | 153 ± 168 | 127 ± 131 | 127 ± 124 | 167 ± 180 | 80 ± 60 | 81 ± 59 |
| DQN (MLP 128) | 210 ± 155 | 189 ± 159 | 141 ± 150 | 177 ± 138 | 229 ± 163 | 27 ± 11 | 143 ± 155 |
| **GRM-H (stabilised)** | **490 ± 16** | **471 ± 35** | **447 ± 51** | **329 ± 38** | **490 ± 16** | **302 ± 72** | 232 ± 52 |
| GRM-H no-context | 406 ± 154 | 402 ± 124 | 427 ± 63 | 284 ± 116 | 406 ± 154 | 340 ± 92 | **240 ± 62** |
| GRM-H uniform replay | 494 ± 5 | 446 ± 10 | 393 ± 9 | 282 ± 22 | 494 ± 5 | 213 ± 19 | 163 ± 17 |

Per-seed GRM-H: A 491/459/500/500/500, B1 428/429/498/500/500,
B3 281/286/347/352/378, B6 139/221/247/257/296. Full tables in
`results/holdout_results.md`, chart in
`results/charts/holdout.png`.

## Verdict against the pre-registered criteria

- **Supported for mild shift.** GRM-H B1 retention is
  471/490 = 0.96 (criterion ≥ 0.7) and B4 mirror equals A
  exactly. GRM-H also beats both baselines on B1 and B2 means
  by a wide margin, which was the transfer-win criterion.
- **Not supported for large shift.** Retention falls to 0.67
  on wide starts (B3), 0.62 on extreme physics (B5), and 0.47
  on hard+wide combined (B6). Unseen regions of state space
  hurt more than changed physics constants.
- **Mirror check caveat.** GRM-H passes B4 by construction,
  not by learning: the hypervector is an odd function of the
  state (tanh of a linear map) and the Q head has no bias, so
  Q(-s) = -Q(s) exactly. That is a real architectural symmetry
  advantage, but it is not evidence of learned generalisation
  and I am not counting it as such.

## What the ablations say

- **Partitioned replay helps transfer, not train score.**
  Uniform replay is slightly better and steadier on A
  (494 ± 5 vs 490 ± 16) but worse on every B split
  (B1 446 vs 471, B5 213 vs 302, B6 163 vs 232). Judged on A
  alone I would have deleted the partitioner; judged on
  holdout it is doing real work.
- **Context trace does not clearly help here.** No-context
  has a collapsing seed on A (103, dragging its mean to 406)
  yet higher B2/B5/B6 means than full GRM-H. CartPole is
  Markov, so context has little to add; whether it helps on a
  task with hidden state is still untested.
- **DQN collapses on extreme physics** (B5 27 ± 11, every
  seed) while GRM-H keeps 302 ± 72. Caveat from v0.4 stands:
  this DQN is a small numpy MLP at batch 64, not a tuned DQN,
  and only 1/5 DQN seeds solved A.

## Honest limits

- CartPole physics shifts are a proxy for an unseen level:
  same observation/action space, same reward, smooth dynamics.
  This does not prove transfer to a new game.
- 5 seeds, wide std bars on baselines. No significance claim.
- Retention ratios flatter weak agents (linear retains 0.93 of
  a bad A score). Absolute B scores are the honest comparison.
- Zero-shot only. Adaptation speed on B (few-shot) is the
  natural next experiment, along with training on a *range* of
  physics (domain randomisation) and testing outside the range.
- Per-seed scores in the saved results were recovered from the
  run log (rounded to integers) after a runtime restart
  interrupted the last seed, which was then re-run exactly.
  Re-running the command below reproduces full precision.

## Reproduce

```bash
cd separate-work/v0.5-holdout
python3 experiments/holdout_test.py          # full run, ~25 min
python3 experiments/holdout_test.py --quick  # 1 seed, 5k steps
python3 -m unittest discover tests           # 64 tests
```
