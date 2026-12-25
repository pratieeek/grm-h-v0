# GRM-H v0.2 — Task list (step by step)

Author: Prateek Rai

Do these in order. Tick a box only when its outputs are saved
and the result is written down. One task at a time.

## Step 0 — Planning (M1)

- [x] Planning document (01-planning.md)
- [x] Architecture document (02-architecture.md)
- [x] Task list (this file)
- [x] Errors log started with real v0.1 issues (04-...)
- [x] Testing plan (05-testing-plan.md)
- [x] Report template (06-report.md)
- [ ] Read all docs once myself, fix anything unclear

## Step 1 — Adaptive partition search (M2, goal G1)

- [x] Write expected result before coding (2026-12-25, before
      any adaptive code): noisy recall at n=1000 above 0.729
      (top-5), ideally above 0.90 because validation routing
      ranks put the true partition in top-20 ~96% of the time;
      average partitions searched well below searching
      everything (expect roughly 5-10 at n=1000 noisy, ~1 for
      exact keys); exact recall unchanged at
      1.000 / 1.000 / 0.9998. If recall rises only by searching
      nearly everything, that is a failed result, not a win.
- [x] Add adaptive search option to memory.py, keeping
      fixed top-k behaviour available for comparison
- [x] Pick the "good enough match" threshold on a validation
      split, not on test numbers; write down how
- [x] Unit tests: adaptive finds items top-1 misses;
      exact recall unchanged; search stops early on easy keys
- [x] Run memory experiment: n = 100 / 500 / 1000, exact and
      10% noisy, 5 seeds, same seeds as v0.1
- [x] Report recall + average partitions searched + std
- [x] Update charts, save outputs, log any errors hit
- [x] Write result into report, good or bad

- Result (2026-12-25): adaptive noisy recall
  1.000 / 0.998 / 0.992 at n=100/500/1000 (top-5 was
  0.964 / 0.807 / 0.729), avg partitions searched
  2.32 / 5.04 / 7.61 noisy and ~1 exact. Expectation met.
  Local branch only, nothing pushed.

## Step 2 — Harder Pong (M3, goal G2)

- [ ] Write expected result before coding
- [ ] Add bounce-while-hidden to the Pong experiment
- [ ] Add bounce-aware analytic baseline (strong, honest)
- [ ] Players: stateless / linear / bounce-aware / context
- [ ] Hidden steps 3 / 6 / 10, 5 seeds, bounce count logged
- [ ] Charts + outputs saved, errors logged
- [ ] Write result into report — including if context loses

## Step 3 — Sequence task (M4, goal G3)

- [ ] Design synthetic sequences where context decides answer
- [ ] Baselines: stateless, n-gram
- [ ] GRM-H context on vs context off (the on/off gap matters)
- [ ] 5 seeds, accuracy + std, charts + outputs saved
- [ ] Write result into report

## Step 4 — Ablations (M5, goal G4)

- [ ] Bundle-only memory (already have v0.1 numbers, rerun
      with same seeds for one clean table)
- [ ] Top-1 vs top-5 vs adaptive search, same table
- [ ] No-context (context state zeroed / disabled)
- [ ] No-refinement (`refine_steps=0` vs default)
- [ ] One ablation table + chart in the report

## Step 5 — Report and release (M6, goal G5)

- [ ] Fill 06-report.md completely, limitations included
- [ ] Final charts regenerated from final numbers only
- [ ] Terminal output screenshot + tables saved in output/
- [ ] README updated with v0.2 numbers (only measured ones)
- [ ] Release notes drafted
- [ ] Push / release ONLY when I approve it
- [ ] Day-by-day public update post drafted (my approval first)

## Parking lot (not v0.2)

- p-adic routing, GRU-gated core, uLSTM/CMM variants
- 2D Pong with spin/noise (after bounce version)
- Error-correcting cleanup codes for noisy keys
- Bigger n (10k items) once adaptive search is proven
