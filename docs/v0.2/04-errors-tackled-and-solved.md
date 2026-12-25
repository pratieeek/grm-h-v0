# Errors tackled and solved — log

Author: Prateek Rai

Every real error goes here: what I saw, what caused it, how I
solved it, and how I verified the fix. This log is part of
the professional report — hiding bugs helps nobody, and the
next person (probably future me) will hit the same walls.

Template for new entries:

```
## YYYY-MM-DD — Short title
- Symptom: exact error / wrong number I saw
- Cause: what was actually wrong
- Fix: what I changed
- Verified: test or number that proves it
- Lesson: one line to remember
```

---

## v0.1 issues (real, from building the baseline)

## 2026-12-25 — Noisy recall collapsed, routing was the failure
- Symptom: With 10% of key bits flipped, recall was
  0.588 / 0.437 / 0.392 at n = 100 / 500 / 1000, even though
  exact recall was ~1.0.
- Cause: Diagnosis showed the true partition ranked first in
  routing only 58% / 44% / 39% of the time — matching the
  recall numbers almost exactly. The memory content was fine;
  we were looking in the wrong partition. Unbinding was not
  the problem.
- Fix: Recall searches the top 5 partitions by prototype
  score (`search_partitions=5`); `search_partitions=1`
  restores old behaviour for ablation.
- Verified: Same keys/seeds, noisy recall became
  0.964 / 0.807 / 0.729. Exact recall unchanged.
  Cost ~5x cleanup work, reported openly.
- Lesson: Diagnose before fixing. The obvious suspect
  (unbinding noise) was innocent.

## 2026-12-25 — Tie-breaking silently dropped exact recall
- Symptom: While adding top-k routing, exact recall dropped
  even though nothing about storage changed.
- Cause: Routing scores are whole numbers and tie often.
  `route_top` broke ties differently from `route()`, so the
  partition chosen at recall was not always the one chosen
  at store time.
- Fix: Stable sort so ties break the same way everywhere.
- Verified: Exact recall back to 1.000 / 1.000 / 0.9998;
  a test now pins this behaviour.
- Lesson: Deterministic tie-breaking is part of correctness,
  not a style choice.

## 2026-12-25 — nearest() cache returned stale answers
- Symptom: `vectors.nearest()` could return a wrong/stale
  result when called again with a same-sized candidate dict
  whose values had been swapped.
- Cause: Cache key checked dict identity + size, not the
  actual names/arrays inside.
- Fix: Cache now checks names and array identity; comment in
  code explains the bug so it does not come back.
- Verified: New edge-case test covers the swapped-values case.
- Lesson: A cache that is almost right is worse than no cache.

## 2026-12-25 — Cryptic crashes on edge inputs
- Symptom: Empty candidates crashed unclearly; zero query
  returned `('a', nan)`; `PartitionedMemory(partitions=0)`,
  `GRMH(context_dim > dim)`, and `predict_next(candidates={})`
  (silently returned `(None, -2.0)`) all misbehaved.
- Cause: Missing input validation — bad inputs travelled deep
  into the code before failing, or never failed at all.
- Fix: Fail early with clear `ValueError`s; zero candidates
  score 0 instead of nan; shape/dim validation added in
  memory, context, representation, bind/cosine.
  `RepresentationMap.add()` copies arrays so caller mutation
  cannot corrupt the codebook. `refine()` accepts plain lists.
- Verified: 6 new edge-case tests; suite went 5 → 11 → 14
  tests, all passing, warnings treated as errors.
- Lesson: Silent wrong answers are the worst bug type in
  research code. Crash loudly instead.

## 2026-12-25 — Overflow was happening but not recorded
- Symptom: Memory experiment results did not show whether
  items had overflowed their partitions.
- Cause: Experiment simply was not recording it.
- Fix: Results now include `stored_min` / `overflow_max`.
- Verified: Honest finding surfaced — at n=1000, 1 item
  overflowed (stored_min 999). Now visible in every table.
- Lesson: "No silent item loss" only counts if the report
  actually shows the loss column.

## 2026-12-25 — Pong crashed when hidden steps too large
- Symptom: Crash reaching for `seen[-2]` when `hidden` was
  larger than the visible history; unknown player names
  failed late and unclearly.
- Cause: No validation of experiment parameters.
- Fix: Validate `hidden` and player name up front.
- Verified: Experiments re-run clean, numbers unchanged.
- Lesson: Validate experiment knobs too, not just model code.

## 2026-12-25 — run_all.py only worked from one folder
- Symptom: Running the experiment script from a different
  working directory failed on imports/paths.
- Cause: Paths assumed one specific launch folder.
- Fix: Paths resolved relative to the project, not the cwd.
- Verified: Runs from project root and elsewhere, exit 0.
- Lesson: If it only runs on my machine from one folder,
  nobody else can reproduce it.

## 2026-12-25 — Charts had hard-coded axis values
- Symptom: Chart script hard-coded `[100, 500, 1000]` and
  `[3, 6, 10]`; changing the experiment would silently
  produce wrong/misleading charts. Missing results also
  produced charts instead of stopping.
- Cause: Quick chart code written against one run's shape.
- Fix: Axes derived from the data; missing/empty results
  stop with a clear message.
- Verified: Charts regenerated in workspace and on laptop,
  numbers match result tables.
- Lesson: A wrong chart is worse than no chart — it looks
  like evidence.

## 2026-12-25 — ModuleNotFoundError: numpy in VS Code
- Symptom: Running code on my laptop gave
  `ModuleNotFoundError: No module named 'numpy'`, red errors
  in the editor.
- Cause: System Python had no numpy; project had no venv yet,
  and VS Code was pointing at the wrong interpreter.
- Fix: Created `.venv` in the project, installed requirements
  (numpy, later matplotlib), set VS Code interpreter to
  `.venv/bin/python`, documented venv steps in README.
- Verified: Tests 14/14 and experiments pass on laptop venv.
- Lesson: Always run with `.venv/bin/python` (note the dot —
  `venv/bin/python` does not exist).

## 2026-12-25 — ImportError running __init__.py directly
- Symptom: `ImportError: attempted relative import with no
  known parent package` when running
  `src/grmh/__init__.py` as a script.
- Cause: `__init__.py` is a package file, not a program.
  Relative imports only work when imported as a package.
- Fix: Nothing to fix in code. Run the real entry points:
  `.venv/bin/python experiments/run_all.py` for outputs,
  `.venv/bin/python experiments/make_charts.py` for graphs,
  `.venv/bin/python -m unittest discover -s tests -v` for tests.
- Verified: All three commands run clean.
- Lesson: Know which file is the entry point before debugging
  the wrong file.

---

## v0.2 entries (add as they happen)

## 2026-12-25 — Adaptive round widths were 1/3/6/12, not 1/3/5/10
- Symptom: New test `test_searched_count_matches_round_widths`
  failed; searched counts were not in {1, 3, 5, 10, 20}.
- Cause: Width generator doubled after 3 (1, 3, 6, 12, ...),
  so adaptive could skip the old fixed top-5 width entirely.
- Fix: Widths are now 1, 3, 5, then doubling (10, 20, 40...).
  Including 5 means adaptive is never narrower than the v0.1
  fixed search once it expands that far.
- Verified: Suite 20/20 passing, warnings as errors.
- Lesson: Write the cost-accounting test before trusting the
  cost numbers; it caught a real design drift immediately.

## 2026-12-25 — Threshold could have been tuned on test seeds
- Symptom: Risk, not a crash: picking the stop threshold from
  the same seeds used for reporting would inflate the result.
- Cause: Only one seed set was in use before Step 1.
- Fix: Threshold 0.15 picked on validation seeds 100-104
  (correct-match p1 0.151-0.169 under noise vs wrong-partition
  best p99 0.123-0.144); benchmark seeds 0-4 untouched by the
  choice. Script: experiments/threshold_validation.py.
- Verified: results/threshold_validation.md saved; benchmark
  then ran once with the frozen threshold.
- Lesson: Validation/test split applies even to one number.

