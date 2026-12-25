# GRM-H v0.2 — planning docs

By Prateek Rai. Started 2026-12-25.

This folder is where v0.2 gets planned before any code is written.
The idea is simple: work like a real dev team, step by step.
Plan first, then code one piece, test it, write down what broke,
fix it, and only then move to the next piece.

Nothing in here is pushed anywhere until I say so. The v0.1 code
stays as the untouched starting point (dev branch + v0.1 release
in my own repo). v0.2 work happens separately and only merges
when the numbers actually improve.

## The documents

| Doc | What it is for |
|---|---|
| [01-planning.md](01-planning.md) | Why v0.2, goals, scope, what is in / out, milestones |
| [02-architecture.md](02-architecture.md) | How v0.2 is built, component by component |
| [03-tasks.md](03-tasks.md) | Step-by-step task list, in the order we will do them |
| [04-errors-tackled-and-solved.md](04-errors-tackled-and-solved.md) | Log of every error I hit and how I solved it |
| [05-testing-plan.md](05-testing-plan.md) | How each piece gets tested before it counts as done |
| [06-report.md](06-report.md) | Professional report template, filled in as we go |

## Rules we follow for v0.2

1. One change at a time. If two things change and the number
   moves, we do not know which one did it.
2. Every claim needs a baseline, multiple seeds, and variance.
3. Weak results get written down, not hidden.
4. No pushing to the main/boss repo without my approval.
5. Code comments in plain human words. If I cannot explain a
   line, the line is not ready.
6. Outputs (graphs, terminal screenshots, tables) get saved
   every step, not just at the end.

## Where v0.1 left us (the honest starting point)

- Exact-key memory recall: 1.000 / 1.000 / 0.9998 at
  n = 100 / 500 / 1000. Strong.
- Noisy-key recall (10% bits flipped): 0.964 / 0.807 / 0.729
  after top-5 partition search. Better, still drops with load.
- Occluded Pong: context 0.883 / 0.838 / 0.838 vs linear
  baseline 0.957 / 0.901 / 0.844. Context does NOT beat
  linear yet. No temporal advantage claim.
- Tests: 14/14 passing.

v0.2 exists to attack exactly those two weak points, properly.
