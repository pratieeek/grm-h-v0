# CTM refinement, simple version.
#
# Instead of reading out the first guess directly, we take a few
# small internal steps: each step nudges the state towards the
# candidate it currently looks most like. The idea is that a noisy
# recall gets cleaned up gradually instead of in one jump.
#
# Honest note: this is a placeholder for the real CTM idea. It is
# here so the pipeline shape matches the frozen definition and so
# we can ablate it (steps=0 vs steps=3) in experiments.

import numpy as np

from .vectors import (as_finite_vector, check_candidates,
                      check_float, check_int, cosine)


def refine(state, candidates, steps=3, step_size=0.3):
    # steps is capped: steps=10**7 used to just hang. step_size
    # outside [0, 1] overshoots/oscillates instead of refining,
    # and NaN step_size produced a cryptic NoneType crash.
    steps = check_int(steps, "steps", minimum=0, maximum=1000)
    step_size = check_float(step_size, "step_size",
                            minimum=0.0, maximum=1.0)
    current = as_finite_vector(state, name="refine state").copy()
    clean = check_candidates(candidates, dim=current.size)
    if steps == 0:
        return current  # a copy, not an alias of the caller's array
    for _ in range(steps):
        # Find closest candidate right now.
        best_vec, best_score = None, -2.0
        for vec in clean.values():
            score = cosine(current, vec)
            if score > best_score:
                best_vec, best_score = vec, score
        # Move a bit towards it. Small steps, not a hard snap,
        # hard snap would just be nearest-neighbour readout.
        current = current + step_size * (best_vec - current)
        if not np.isfinite(current).all():
            raise ValueError("refine state overflowed to inf/nan")
    return current
