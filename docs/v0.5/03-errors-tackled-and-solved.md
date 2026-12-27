# v0.5 errors tackled and solved

Author: Prateek Rai

1. **B1/B2 hit the ceiling in the smoke run.** A 1-seed, 5k-step
   run scored 500 on both mild and hard physics, and a
   hand-tuned PD controller scored 500 even on far more extreme
   physics. A good CartPole policy is a robust PD-like
   controller, so physics shifts alone barely discriminate.
   Fix: added B5 (extreme physics) and B6 (hard physics + wide
   starts) before the full run, documented as exploratory in
   the planning addendum; pre-registered criteria unchanged.
   Wide starts (B3) turned out to be the discriminative axis.

2. **Mirror check passes by construction.** GRM-H B4 scores
   were identical to A on every seed. Cause: tanh hypervector
   is odd in the state and the Q head has no bias, so
   Q(-s) = -Q(s) exactly. This is an architectural symmetry,
   not learned generalisation. Reported as a caveat in the
   report instead of claimed as a win. Linear/DQN, which have
   biases, do not get this for free.

3. **No-context seed 4 is bizarre.** A = 103 but B2 = 404 and
   B5 = 440 — the policy is bad at the train physics and good
   at harder physics. Kept in the results as-is; it inflates
   the no-context B means and is why the ablation conclusion
   is stated cautiously.

4. **Runtime restart interrupted the run.** 24/25 jobs had
   printed to the log; the last job (uniform replay, seed 4)
   was re-run on its own (500 / 446 / 396 / 305 / 500 / 205 /
   160) and the summary was assembled from the log. Per-seed
   values are therefore rounded to integers in the saved
   results. The experiment script itself writes full-precision
   JSON when run end to end.

5. **Uniform replay looked better on A.** 494 ± 5 vs 490 ± 16
   would normally argue for deleting partitioned replay. It
   was worse on every holdout split, so it stays. Lesson
   recorded: judge components on holdout, not train score.
