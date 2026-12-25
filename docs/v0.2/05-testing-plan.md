# GRM-H v0.2 — Testing plan

Author: Prateek Rai

A result counts only when it is tested, seeded, and saved.
This plan says how each v0.2 piece gets checked before I
call it done.

## General rules

- Same seeds as v0.1 wherever numbers are compared.
- 5 seeds minimum, mean + std reported. No cherry-picking.
- Tests run with warnings as errors, so silent nan/overflow
  warnings cannot sneak through.
- Every experiment writes machine-readable results
  (CSV/JSON) plus a human table (Markdown) plus charts.
- Outputs saved in `output/` every step, not only at the end.
- If a number improves, the cost next to it must be reported
  too (partitions searched, refine steps, runtime).

## Unit tests

Run: `.venv/bin/python -m unittest discover -s tests -v`

Coverage before Step 1 (14 tests), now 20: memory store/recall, context,
edge cases from the v0.1 bug log (stale cache, empty/zero
inputs, bad dims, tie-breaking).

New tests to add in v0.2:

Adaptive search: DONE 2026-12-25, tests/test_adaptive_search.py
(6 tests, suite 20/20, warnings as errors)
- [x] Finds items top-1/top-5 miss under noise (beats both)
- [x] Exact-key recall identical to v0.1 (no regression)
- [x] Easy exact query stops after the first search round
- [x] Impossible query terminates at the cap
- [x] Reported partitions-searched count matches round widths

Harder Pong:
- [ ] Bounce logic: ball reflects at walls, position stays
      inside the field for all steps
- [ ] Bounce-aware baseline is exact on noiseless bounce cases
- [ ] Invalid hidden/player values still fail early

Sequence task:
- [ ] Generator produces the cue/pattern structure intended
- [ ] Stateless baseline cannot solve cue-dependent cases
      (sanity check that the task needs context)
- [ ] Context-off GRM-H matches stateless behaviour closely

## Experiment tests (benchmarks)

Memory (Step 1):
- n = 100 / 500 / 1000, dim 1024, ~10 items/partition
- Settings: bundle, top-1, top-5, adaptive
- Noise: 0% and 10% key bits flipped
- Report: recall mean/std, stored_min, overflow_max,
  average partitions searched (adaptive)
- Pass bar: adaptive noisy recall at n=1000 > 0.729 with
  average search clearly below full search; exact recall
  not below v0.1

Harder Pong (Step 2):
- Hidden steps 3 / 6 / 10, bounces while hidden
- Players: stateless, linear, bounce-aware, context
- Report: hit rate mean/std, average bounces while hidden
- Pass bar: none promised. The honest table is the result,
  win or lose. Claim only what the table shows.

Sequence (Step 3):
- Cue-dependent synthetic sequences, 5 seeds
- Players: stateless, n-gram, GRM-H context on, context off
- Report: accuracy mean/std
- Pass bar: context-on clearly above context-off and
  stateless; if not, report that plainly

Ablations (Step 4):
- One table: full model vs each component removed
- Same seeds/settings as the main runs

## Regression checks before any release

- [ ] Full test suite passes, count written in report
- [ ] `experiments/run_all.py` exits 0 from project root
- [ ] `experiments/make_charts.py` regenerates all charts
- [ ] Chart numbers match result tables (spot-check by eye)
- [ ] README numbers match measured results exactly
- [ ] No hard-coded numbers in charts or report that the
      current run did not produce
- [ ] Fresh-clone check: new venv, install requirements,
      run tests + experiments without my local state

## What "verified" means in this project

1. A test or experiment output exists.
2. It was run after the final code change, not before.
3. The output file is saved where the report points to it.

"It worked earlier" is not verified.
