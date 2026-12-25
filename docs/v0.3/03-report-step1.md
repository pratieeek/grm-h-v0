# GRM-H v0.3 Step 1 report — Lorenz / dynamical stability

Author: Prateek Rai, 2026-12-25. 

## What I tested
Lorenz system (sigma 10, rho 28, beta 8/3, RK4 dt 0.01).
Predict state at horizon 1/5/10/20 steps. Methods: persistence,
linear ridge on raw state, HDC sign(random projection, dim 1024)
+ ridge readout (readout trained, encoding fixed — disclosed).
Observation noise 0 / 0.01 / 0.05 on test inputs. 5 seeds
(seeds vary HDC projection + noise; train/test trajectories
fixed — limitation, fix in Step 2 with varied trajectories).

## Results (normalised RMSE, lower better, no noise)
| horizon | persistence | linear | HDC |
|---|---|---|---|
| 1 | 0.077 | 0.063 | 0.250 |
| 5 | 0.378 | 0.314 | 0.282 |
| 10 | 0.717 | 0.587 | 0.364 |
| 20 | 1.200 | 0.870 | 0.447 |

With 0.05 observation noise HDC degrades (0.313/0.347/0.436/
0.545) but still beats linear from horizon 5 onward.

## Honest reading
Expectation mostly met: HDC loses badly at horizon 1
(sign() loses magnitude, as predicted), wins at horizon >=5
where nonlinearity matters. This is NOT yet proof GRM-H
context helps — this tests HDC features + trained readout,
not the Hebbian context/memory pipeline. Step 2 LOO variants
must separate those. Stability: 1e-6 nudge separation
1.8e-6 -> 0.32 at 15s -> 33.6 at 20s, so long-horizon
prediction has a hard chaos limit; RMSE ~0.45 at horizon 20
is partial prediction, not exact forecasting.

## Errors tackled
- pytest not installed in this env; tests written as unittest
  like the rest of the suite (23/23 pass).
- z coordinate scale would drown projection; normalised by
  train mean/std before encoding.

## Next
Step 2: 5 variants LOO/accumulative, varied trajectories,
then gym CartPole + vision-head decision.
