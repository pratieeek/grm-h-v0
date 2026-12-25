# GRM-H v0.3 — hardening pass

By Prateek Rai. 

Goal: make the code hard to break in any condition, without
changing any experiment result. "Unbreakable" here means a
specific, testable thing, not magic:

1. Bad input raises a clear `ValueError` at the door.
2. A rejected call never poisons stored state.
3. No output is ever NaN or inf.
4. No input can hang the machine or allocate gigabytes.

## What fuzzing found (before)

A 76-case probe of junk inputs (NaN, inf, strings, floats for
ints, bools, huge sizes, wrong shapes, `None`) against every
public entry point found three kinds of failure, worst first:

- **Silent wrong answers.** A NaN key stored "successfully" and
  poisoned its partition. `nearest()` returned `('a', nan)`.
  One NaN observation poisoned the context state forever.
  `partition=-1` quietly read the last partition.
  `learn_sequence("abc")` learned character transitions.
  `trajectory(start, -5)` returned just the start point.
  Lorenz with a zero scale hid inf/nan behind `sign()`.
- **Confusing crashes.** `TypeError`, `IndexError`,
  `AttributeError`, `AxisError` leaking out of numpy instead of
  a message saying which argument was wrong.
- **Resource exhaustion.** `dim=10**9` tried to allocate
  gigabytes; `refine(steps=10**7)` just hung. Both had to be
  killed from outside.

There was no unsafe code to remove: no `eval`/`exec`/`pickle`/
shell calls anywhere in `src/` or `experiments/`.

## What changed

Shared validation helpers in `src/grmh/vectors.py`
(`check_int`, `check_float`, `check_name`, `as_finite_vector`,
`check_candidates`), used by every module:

- Ints must be real ints (bool rejected), floats must be
  finite and in range, token names must be non-empty strings.
- Vectors must be 1-D, right dim, finite, bounded magnitude.
  Cosine/nearest scale by the biggest entry first, so huge
  values cannot overflow the norm into a NaN score.
- Size caps far above experiment scale, far below hang scale:
  dim 65536, context dim 2048 (its matrix is dim x dim),
  partitions 10000, `dim * partitions` 64M, refine steps 1000,
  candidates 100000, Lorenz steps 1M, `dt` in (0, 0.1].
- Store/observe/learn build the new state first and only
  commit it if it stayed finite, so a rejected call leaves
  the old state untouched.
- `RepresentationMap.get()` hands out a copy, so callers cannot
  mutate the codebook in place (which also fooled the
  `nearest()` cache).
- Lorenz: state/dt/steps/ridge/hdc_encode all validated,
  singular ridge raises a clear error, `sign(0)` maps to +1
  so encodings are truly bipolar.

One performance trap: validating all 1000 candidates on every
recall made the memory experiment minutes slower. The
`nearest()` cache now skips re-validation only when the dict,
names and array identities are exactly what was validated
before; a swapped value forces full validation again. In-place
mutation of a codebook array remains a documented
don't-do-that, and even then the cached matrix is finite, so
the answer stays sane instead of NaN.

## Verified

- Test suite: **44/44 pass** (23 existing + 21 new in
  `tests/test_hardening.py`, including a fixed-seed fuzz test:
  300 rounds of junk at 12 entry points, only `ValueError` or
  a finite sane result may come out), warnings as errors.
- The original 76-case probe now produces only `ValueError`
  or a correct finite result.
- Results unchanged: memory settings at n=100 (all four
  settings, both noise levels) and a full Lorenz seed produce
  byte-identical numbers before/after hardening. One adaptive
  n=1000 run: 0.99 recall both ways, 10.6s before vs 11.1s
  after, so no meaningful slowdown. (The full experiment suite
  is inherently long, which is why equivalence was checked on
  representative slices instead of re-running everything.)
- Chart and terminal output saved in `output/v0.3/`.

## Honest limits

- This is input hardening for a research codebase, not a
  security boundary against someone who can already run code
  on the machine. Public attributes (e.g. `mem.bundles`) can
  still be mutated by a caller who insists; reads validate
  finiteness, so that fails loud instead of returning NaN.
- Caps are chosen for this laptop and these experiments; a
  future bigger experiment may need them raised deliberately.
