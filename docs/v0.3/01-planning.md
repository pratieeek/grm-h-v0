# GRM-H v0.3 — planning

Author: Prateek Rai. Started 2026-12-25. 

## Why v0.3
v0.1 proved partitioned memory, v0.2 Step 1 fixed noisy recall
(0.729 -> 0.992 at n=1000). Temporal/world-model claim is still
unproven: Pong context did not beat linear. Colleague tips:

1. 5 worktrees, architecture variants, leave-one-out (LOO) and
   accumulative, on RL gym benchmarks.
2. Decide vision encoder head (some gym envs are vision based).
3. Start with dynamical systems / stability, then chaos
   (Lorenz) to analyse predictive capability of HDC.
4. Generalise RL to harder tasks (manipulation), then LLM level.
5. Noise at action level and observation level, and interaction.

## Order (step by step, one change at a time)
- Step 1 (today): Lorenz + stability. Cheapest, no gym install,
  directly tests prediction on a chaotic system. Observation
  noise included (tip 5, observation half).
- Step 2: 5 variants LOO/accumulative on memory+Pong+Lorenz
  (full / no-memory-partition / no-context / no-refine /
  bundle-only). Worktrees only if variants need separate code;
  flags first, worktrees when code actually diverges.
- Step 3: RL gym (CartPole first, state-based). Vision encoder
  decision after state-based works; no vision head before that.
- Step 4: action noise + observation noise in gym.
- Step 5: harder RL (manipulation) — only if Step 3/4 show gain.
- LLM level: parked until RL evidence exists. No claim before.

## Step 1 expectation (written before coding)
Persistence will be decent at horizon 1, bad by horizon 20.
Linear ridge on raw state will be strong short horizon.
HDC random-projection features + ridge readout: I expect worse
than raw linear at horizon 1 (sign() throws away magnitude),
maybe closer at longer horizons where nonlinearity matters.
If HDC loses everywhere, write that down — that is a result.
Stability: tiny perturbation (1e-6) separation grows roughly
exponentially; that sets the honest prediction horizon limit.

## Rules
Human comments, tests before counting done, graphs+outputs saved,
weak results written, no push to any repo until I approve,
dev branch untouched, boss repo untouched, credit Prateek only.
