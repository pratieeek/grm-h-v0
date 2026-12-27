# Errors tackled and solved — v0.4 CartPole

Author: Prateek Rai

Things that actually went wrong while building this, and the fix.
Kept because the failures taught me more than the final numbers.

1. **Episode budget was unfair.** First version trained every agent
   for 250 episodes. A good agent's episodes are ~500 steps, a bad
   one's ~10, so the good agent silently got ~50x more compute.
   Fix: budget is 50,000 env steps for everyone.

2. **Context added into the hypervector hurt badly.** First GRM-H
   feature was hv(state) + 0.5*hv(prev). Same state, different
   previous state -> different Q -> TD targets kept moving.
   Score plateaued ~270. Fix: context in its own block,
   [hv(state) | 0.25*hv(prev)], so the head can ignore it on a
   Markov task. With lr 0.005 this solves (500) by ~30k steps
   on the pilot seed.

3. **Learning rate mattered more than architecture.** GRM-H at
   lr 0.05 plateaued, lr 0.02 with context diverged-ish, lr 0.005
   solved cleanly. DQN at hidden 64 / lr 0.0005 never learned;
   hidden 128 / lr 0.001 solved. Linear Q collapsed to ~9 at
   lr 0.001-0.01 and only reached ~115 at lr 0.0005. Lesson:
   report the tuned lr per agent, never hide it.

4. **Bigger hypervector was worse.** dim 512 collapsed (~19)
   where dim 256 solved, same lr. More random features with a
   linear TD head is not automatically better.

5. **Thermometer/level encoding was worse than random projection
   sign encoding** in my pilot (~124 vs ~290 at the same budget),
   so I kept the projection. One seed only — noted, not a law.

6. **Adelic gating as first written destroyed learning**
   (~20-40). The p-adic signature jumps discontinuously between
   nearby states, so the gated representation is not smooth.
   Softening the softmax temperature (2.0 -> 0.5) was my fix
   attempt; final numbers are in the report either way.

7. **Seed brittleness was the main finding of the first full run.**
   Hard-sign hypervectors + batch 32: GRM-H clean scores were
   500, 28, 357, 9, 28 (mean 184). DQN also failed one seed (94).
   Two changes fixed most of it: soft bipolar hypervectors
   (tanh instead of sign, keeps margin information) and batch 64
   for every agent. GRM-H pilot seeds then read 500, 500, 452,
   495, 9 — one seed still collapses, reported as-is.
   First-run numbers are kept in
   output/v0.4/pilot-sign-batch32-results.md.

8. **Double-Q + lr decay did not fix the collapsing seed.**
   Ablation (2026-12-26): double-Q identical to base
   (391, seeds 500/500/452/495/9); lr decay improved the mean
   to 398 and solved 4/5 seeds, but seed 4 stayed at 9 with a
   flat 8.4 eval curve from 5k steps. Half/double lr, no
   context and dim 512 also fail on seed 4. Lesson: check
   *when* a seed collapses before picking the stabiliser —
   this one never starts, so late-training fixes cannot help.
   Also: lr decay was first set per-episode, so it never quite
   reached its final value; the new test caught that.

9. **Projection scale was saturating the hypervectors.**
   proj_scale 1.5 -> tanh outputs pinned at +-1, nearby states
   indistinguishable, seed 4 never learned. Scale 1.0 fixed
   seed 4 (9 -> 500) and the full 5-seed retest read
   490 ± 16 with no collapse. Scale 0.7 was too soft (23 on
   seed 4). Representation scale is a real hyperparameter,
   not a detail — sweep it per env.
