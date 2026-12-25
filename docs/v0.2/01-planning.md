# GRM-H v0.2 — Planning document

Author: Prateek Rai
Date started: 2026-12-25
Status: planning (no v0.2 code written yet)

## 1. Why v0.2

v0.1 proved the clean baseline works: partitioned HDC memory
keeps exact recall near-perfect while a single bundle collapses.
But it also exposed two honest weak points:

1. Noisy keys still hurt. At n=1000, noisy recall is 0.729 —
   the true partition is outside the top-5 search about 27%
   of the time.
2. The temporal/context story is unproven. On occluded Pong,
   context tracking loses to simple linear extrapolation.
   1D motion is too easy; linear is nearly optimal there.

A competitor architecture needs a claim that survives a strong
baseline. v0.2 is about earning that claim, or honestly
finding out we do not have it yet.

## 2. Goals (in priority order)

G1. Adaptive partition search for noisy memory.
    Search more partitions only when the best match is weak,
    so recall goes up without paying 5-10x cost on every query.
    Target: noisy recall at n=1000 clearly above 0.729, with
    measured average partitions searched reported next to it.

G2. A harder temporal task where context should matter.
    Pong with bounces while the ball is hidden (and later 2D),
    where linear extrapolation genuinely fails. Only on such a
    task can GRM context prove anything.

G3. A sequence task. Predict next token where the right answer
    depends on context, not just the last token. Compare
    against stateless and simple n-gram baselines.

G4. Ablations. Bundle-only, no-context, no-refinement,
    top-1 vs top-5 vs adaptive. Each component must earn
    its place or get questioned.

G5. A professional report + graphs + release, same standard
    as v0.1, with limitations written openly.

## 3. Scope

In scope:
- Adaptive search in partitioned memory (memory.py)
- Harder Pong experiment (bounce while hidden)
- Sequence prediction experiment
- Ablation runs for all of the above
- Charts, output screenshots, report, v0.2 release notes

Out of scope for v0.2 (parked, on purpose):
- p-adic / adelic routing (variant B — must beat v0 first)
- GRU-gated core (variant A), uLSTM / CMM (variant C)
- Open-ended text generation claims
- Any push to the main repo without my approval
- Paper writing — evidence first, venue later

Parking things is not forgetting them. Each parked item needs
to beat the current core on a matched test before it enters.

## 4. How we work (step by step, like a real dev)

For every task in 03-tasks.md, the loop is:

1. Write what we expect to happen, before coding.
2. Code the smallest change that tests that expectation.
3. Run tests. If something breaks, log it in
   04-errors-tackled-and-solved.md with the actual error.
4. Run the experiment, save outputs + graphs.
5. Compare against v0.1 numbers with the same seeds.
6. Write the result in the report — good or bad.
7. Only then start the next task.

## 5. Milestones

| Milestone | Done when |
|---|---|
| M1 Planning docs | This folder complete and reviewed |
| M2 Adaptive search | Noisy recall beats top-5 at n=1000, cost measured |
| M3 Harder Pong | Bounce-while-hidden task runs, linear baseline included |
| M4 Sequence task | Context vs stateless vs n-gram numbers exist |
| M5 Ablations | Every component switched off once, effect recorded |
| M6 Report + release | Report filled, graphs saved, v0.2 release ready |

No fixed dates promised. Each milestone is done when its
numbers exist and are written down, not when a calendar says so.

## 6. Risks I already know about

- Adaptive search could just become "search everything" in
  disguise. That is why average partitions searched must be
  reported next to recall, every time.
- Harder Pong might still favour a smarter analytic baseline.
  If so, we report that and design a better task. Losing to
  a baseline is information, not failure.
- Scope creep. GRM-1/2/H, p-adic, uLSTM all in one version
  is how the original codebase became a mess. v0.2 stays small.
- Overclaiming. No "beats transformers" language anywhere.
  Claims match exactly what was measured.

## 7. Definition of done for v0.2

- All M1-M6 milestones checked off in 03-tasks.md
- Tests passing, count reported
- Results tables + charts saved in output/
- Errors log updated with real issues from v0.2 work
- Report (06-report.md) filled with honest limitations
- Release notes drafted; push only when I approve it
