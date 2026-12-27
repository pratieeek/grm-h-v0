# GRM-H v0.4 report — CartPole RL baseline

Author: Prateek Rai
Status: released in v0.5.

## Headline

GRM-H context+memory learned CartPole control and had the best
mean score of the four agents under a matched 50,000-step budget:
**391 ± 192 / 500**, solving 3 of 5 seeds (500, 500, 452, 495, 9).
One seed collapsed completely. That collapse, not the mean, is
the main thing to fix next.

| Agent | Clean | Obs .05 | Obs .10 | Act .10 | Act .20 | Params |
|---|---|---|---|---|---|---|
| Linear Q | 165 ± 178 | 129 ± 118 | 123 ± 109 | 142 ± 139 | 109 ± 90 | 10 |
| DQN (MLP 128) | 210 ± 155 | 164 ± 156 | 79 ± 44 | 132 ± 110 | 63 ± 44 | 17,410 |
| GRM-H context+memory | **391 ± 192** | **358 ± 176** | **310 ± 153** | **321 ± 156** | **182 ± 87** | 1,024 |
| GRM-H + adelic gating | 309 ± 231 | 255 ± 195 | 224 ± 173 | 244 ± 181 | 151 ± 108 | 1,024 |

Budget: 50,000 env steps/agent, batch 64, gamma 0.99, same
epsilon schedule, 5 seeds, greedy eval on 20 held-out episodes.
Noise evals are on trained agents, no retraining. Learning rates
tuned per agent (linear 0.0005, DQN 0.001, GRM-H/adelic 0.005).

## What I actually learned

1. **Soft hypervectors matter.** Hard sign() encoding collapsed
   on most seeds (first full run: GRM-H mean 184, kept in
   output/v0.4/pilot-sign-batch32-results.md). tanh soft-bipolar
   encoding + batch 64 took it to 391.
2. **Adelic gating did not help here** (309 vs 391, and it lost
   an extra seed: 500, 500, 492, 45, 9). The p-adic signature is
   discontinuous between nearby states. It may suit discrete
   game states better than continuous control; unproven either
   way from one env.
3. **Context as a separate block works; context added into the
   hypervector does not.** [hv | 0.25*hv_prev] lets the head
   ignore context on a Markov task. CartPole does not need
   context, so this run does not prove context helps — it proves
   it no longer hurts. Occluded/flickering CartPole is the test
   where context should earn its place.
4. **Every agent is seed-brittle at this budget**, including DQN
   (88 to 500) and linear (9 to 495). Means without per-seed
   scores would be misleading, so both are reported.
5. **Noise robustness:** GRM-H degraded most gracefully under
   observation noise (391 -> 310 at sigma 0.10) and action noise
   (391 -> 182 at 20% flipped actions). Part of that is simply
   starting from a higher clean score.

## Limitations, plainly

- One env, and an easy, fully-observed, Markov one. No vision,
  no partial observability, no generalisation claim.
- DQN here is my small numpy implementation, not a tuned
  library DQN; at batch 32 it scored 419 mean (first run), so
  batch 64 hurt it. The comparison is "same budget, same batch",
  not "best possible DQN".
- GRM-H seed 4 collapsed to 9 and I do not yet know why.
  Double-Q targets / lr decay are the next stabilisation tries.
- Parameter counts: GRM-H head is 1,024 trainable + 1,024 fixed
  projection values; DQN 17,410 trainable.

## Next step

1. Stabilise the collapsing seed (double-Q, lr decay), rerun.
2. Occluded/flickering CartPole to test context properly.
3. Acrobot + MountainCar, then a pixel env for the Kaggle
   Generalist Gaming Agent direction.

## Stabilisation follow-up (2026-12-26)

Ablation, same protocol (50k steps, batch 64, seeds 0-4):
`experiments/cartpole_stabilise.py`, chart
`output/v0.4/cartpole_stabilise.png`, raw
`results/cartpole_stabilise.json`.

| Variant | Clean | Worst seed | Solved /5 | Obs .10 | Act .20 |
|---|---|---|---|---|---|
| v0.4 base | 391 ± 192 | 9 | 3 | 310 | 182 |
| + double-Q | 391 ± 192 | 9 | 3 | 310 | 182 |
| + lr decay (0.005 -> 0.0005) | 398 ± 195 | 9 | 4 | 296 | 167 |
| + double-Q + lr decay | 398 ± 195 | 9 | 4 | 296 | 167 |

Per-seed: base/double 500, 500, 452, 495, 9;
decay/both 500, 500, 481, 500, 9.

Honest reading:
- Base reproduced exactly, so the comparison is clean.
- Double-Q changed nothing measurable here (online and target
  heads agree on the argmax almost always at this scale).
  Keep it anyway: it is the correct target and costs nothing,
  but do not claim it fixed anything.
- Lr decay is a real improvement: seed 2 went 452 -> 481 and
  seed 3 495 -> 500, so 4/5 seeds now solve. Trade-off: noise
  scores dipped slightly (obs .10 310 -> 296), within seed noise.
- Seed 4 still collapses to 9 in every variant, and its eval
  curve is flat at 8.4 from the first checkpoint (5k steps):
  it never starts learning, it does not diverge late. Half and
  double lr, no context, and dim 512 all fail the same way on
  seed 4 (diagnostics in results/cartpole_seed4_diagnostic.json).
  So the collapse is early and representation/exploration
  driven, not late-training instability. Next tries: weight
  decay on the Q head, softer projection scale, higher epsilon
  floor / slower epsilon decay, larger warmup.

### Update: the actual fix was projection scale

Seed-4 diagnostics: weight decay (1e-3, 1e-2) still 9;
proj_scale 0.7 -> 23; **proj_scale 1.0 (from 1.5) -> 500**.
Softer tanh saturation: at scale 1.5 too many hypervector
components sit at +-1, so nearby states look identical and
the head cannot separate actions on some seeds.

Full retest, double-Q + lr decay + proj_scale 1.0, same
protocol: **490 ± 16, per-seed 491, 459, 500, 500, 500**,
4/5 solved and no collapse (worst seed 459). Obs .10 mean
404, action .20 mean 158. Raw: results/cartpole_proj10.json.
This is now the recommended GRM-H CartPole configuration;
v0.4 headline numbers above stay as originally reported.
