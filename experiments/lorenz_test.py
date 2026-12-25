# Lorenz chaos test, v0.3 Step 1.
#
# Why: Pong was too easy and context lost to linear. Lorenz is a
# real chaotic dynamical system, so prediction gets harder the
# further ahead we look. That is the honest test of whether HDC
# features help prediction at all.
#
# Methods:
#   persistence - guess future = current state (dumb baseline)
#   linear      - ridge regression on raw [x, y, z, 1]
#   hdc         - state -> sign(random projection) bipolar vector
#                 (dim 1024), ridge readout on those features.
#                 Note: ridge readout is trained, the HDC encoding
#                 itself is fixed. I am not hiding that.
#
# Also: stability check. Two trajectories starting 1e-6 apart,
# watch separation grow. That tells us the prediction limit.
# Observation noise is added to test inputs only (tip: noise).

import json
import os
import statistics

import numpy as np

# Hardening (v0.3): same rule as the library code. A NaN start,
# a negative step count or a zero scale used to produce silent
# NaN tables instead of an error, which is exactly how a wrong
# result ends up in a report. Validate at the door, cap sizes
# so a typo cannot run forever, and check the trajectory stays
# finite (RK4 with a huge dt blows up to inf very quickly).

MAX_STEPS = 1000000


def _check_state(state, name="state"):
    if isinstance(state, (str, bytes)) or state is None:
        raise ValueError(f"{name} must be [x, y, z] numbers, got {state!r}")
    try:
        arr = np.asarray(state, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be [x, y, z] numbers, got {state!r}") from None
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or inf")
    if np.abs(arr).max() > 1e6:
        raise ValueError(f"{name} is unreasonably large, Lorenz states "
                         "live roughly within +-60")
    return arr


def _check_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")
    return value

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT = 0.01


def lorenz_step(state, dt=DT):
    # One RK4 step. Plain and boring on purpose.
    state = _check_state(state)
    # dt<=0 or huge dt is never a real experiment here, and
    # huge dt makes RK4 explode to inf within a few steps.
    dt = _check_number(dt, "dt", minimum=1e-9, maximum=0.1)
    def deriv(s):
        x, y, z = s
        return np.array([SIGMA * (y - x),
                         x * (RHO - z) - y,
                         x * y - BETA * z])
    k1 = deriv(state)
    k2 = deriv(state + dt / 2 * k1)
    k3 = deriv(state + dt / 2 * k2)
    k4 = deriv(state + dt * k3)
    out = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    if not np.isfinite(out).all():
        raise ValueError("Lorenz step overflowed, check state/dt")
    return out


def trajectory(start, steps):
    # steps=-5 used to silently return just the start point.
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError(f"steps must be an integer, got {steps!r}")
    if not 0 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be in [0, {MAX_STEPS}], got {steps}")
    out = [_check_state(start, name="trajectory start")]
    for _ in range(int(steps)):
        out.append(lorenz_step(out[-1]))
    return np.array(out)


def ridge_fit(X, Y, lam=1e-3):
    # Closed form ridge. Small data, no need for anything fancy.
    # lam<0 can make the system indefinite and quietly return
    # nonsense weights, so it is rejected, not just discouraged.
    lam = _check_number(lam, "lam", minimum=0.0, maximum=1e12)
    try:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("X and Y must be numeric arrays") from None
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] \
            or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"bad ridge shapes X{X.shape} Y{Y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("X/Y contain NaN or inf")
    A = X.T @ X + lam * np.eye(X.shape[1])
    try:
        weights = np.linalg.solve(A, X.T @ Y)
    except np.linalg.LinAlgError:
        # Singular system (lam=0, collinear features). Say so
        # clearly instead of leaking a raw numpy traceback.
        raise ValueError("ridge system is singular, use lam > 0") from None
    if not np.isfinite(weights).all():
        raise ValueError("ridge weights overflowed to inf/nan")
    return weights


def hdc_encode(states, proj, centre, scale):
    # Normalise first, otherwise z (~25) drowns x/y in projection.
    try:
        states = np.asarray(states, dtype=float)
        proj = np.asarray(proj, dtype=float)
        centre = np.asarray(centre, dtype=float)
        scale = np.asarray(scale, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("hdc_encode inputs must be numeric") from None
    if states.ndim != 2 or states.shape[1] != 3 or states.shape[0] == 0:
        raise ValueError(f"states must be (n, 3), got {states.shape}")
    if proj.ndim != 2 or proj.shape[1] != 3 or proj.shape[0] == 0 \
            or proj.shape[0] > 65536:
        raise ValueError(f"proj must be (dim, 3), got {proj.shape}")
    if centre.shape != (3,) or scale.shape != (3,):
        raise ValueError("centre and scale must both have shape (3,)")
    if not all(np.isfinite(a).all()
               for a in (states, proj, centre, scale)):
        raise ValueError("hdc_encode input contains NaN or inf")
    if np.any(scale <= 0):
        # scale=0 used to divide by zero and sign() hid the
        # resulting inf/nan as plausible-looking +1s.
        raise ValueError("scale must be positive in every dimension")
    normed = (states - centre) / scale
    encoded = np.sign(normed @ proj.T)
    # sign(0)=0 is not bipolar; map the rare exact zero to +1
    # so downstream code can rely on entries being -1/+1.
    encoded[encoded == 0] = 1.0
    return encoded


def run_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) \
            or not 0 <= seed <= 2**32 - 1:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    rng = np.random.default_rng(int(seed))
    # Train and test from different starting points, burn-in first
    # so both are on the attractor, not still falling onto it.
    train = trajectory([1, 1, 1], 6000)[1000:]
    test = trajectory([-5, 5, 20], 4000)[1000:]
    centre, scale = train.mean(0), train.std(0)
    proj = rng.normal(size=(1024, 3)) / np.sqrt(3)

    rows = []
    for horizon in (1, 5, 10, 20):
        Xtr, Ytr = train[:-horizon], train[horizon:]
        Xte, Yte = test[:-horizon], test[horizon:]
        # Normalise targets too, RMSE then reads as "fraction of
        # typical variation", comparable across horizons.
        Ytr_n = (Ytr - centre) / scale
        lin_w = ridge_fit(np.hstack([Xtr, np.ones((len(Xtr), 1))]), Ytr_n)
        hdc_w = ridge_fit(hdc_encode(Xtr, proj, centre, scale), Ytr_n)
        for noise in (0.0, 0.01, 0.05):
            noisy = Xte + rng.normal(scale=noise, size=Xte.shape) * scale
            preds = {
                "persistence": (noisy - centre) / scale,
                "linear": np.hstack([noisy, np.ones((len(noisy), 1))]) @ lin_w,
                "hdc": hdc_encode(noisy, proj, centre, scale) @ hdc_w,
            }
            truth = (Yte - centre) / scale
            for name, pred in preds.items():
                rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
                rows.append({"seed": seed, "horizon": horizon,
                             "noise": noise, "method": name,
                             "rmse_norm": round(rmse, 4)})
    return rows


def stability():
    # Same start, one nudged by 1e-6 in x. Separation over time.
    a = trajectory([1, 1, 1], 3000)[1000:]
    b = trajectory([1 + 1e-6, 1, 1], 3000)[1000:]
    sep = np.linalg.norm(a - b, axis=1)
    return sep


def main():
    all_rows = []
    for seed in range(5):
        all_rows += run_seed(seed)
    # Average over seeds, keep std so we do not fool ourselves.
    summary = []
    keys = sorted({(r["horizon"], r["noise"], r["method"])
                   for r in all_rows})
    for horizon, noise, method in keys:
        vals = [r["rmse_norm"] for r in all_rows
                if (r["horizon"], r["noise"], r["method"])
                == (horizon, noise, method)]
        summary.append({"horizon": horizon, "noise": noise,
                        "method": method,
                        "rmse_mean": round(statistics.mean(vals), 4),
                        "rmse_std": round(statistics.pstdev(vals), 4),
                        "seeds": len(vals)})
        print(summary[-1])

    sep = stability()
    for t in (0, 500, 1000, 1500, 2000):
        print(f"stability t={t*DT:.0f}s separation={sep[t]:.3e}")

    base = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(base, "results", "lorenz_results.json"), "w") as f:
        json.dump({"summary": summary,
                   "stability_sep": [float(x) for x in sep[::50]]}, f, indent=2)
    with open(os.path.join(base, "results", "lorenz_results.md"), "w") as f:
        f.write("# Lorenz prediction (v0.3 Step 1)\n\n")
        f.write("Normalised RMSE, lower is better. 5 seeds.\n\n")
        f.write("| horizon | obs noise | method | RMSE | std |\n")
        f.write("|---|---|---|---|---|\n")
        for r in summary:
            f.write(f"| {r['horizon']} | {r['noise']} | {r['method']} "
                    f"| {r['rmse_mean']} | {r['rmse_std']} |\n")
    print("saved results/lorenz_results.{md,json}")
    return summary, sep


if __name__ == "__main__":
    main()
