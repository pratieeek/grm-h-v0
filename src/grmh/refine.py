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

from .vectors import cosine


def refine(state, candidates, steps=3, step_size=0.3):
    if steps <= 0 or not candidates:
        return state

    # asarray first, so a plain list works too, not only ndarrays.
    current = np.asarray(state, dtype=float).copy()
    for _ in range(steps):
        # Find closest candidate right now.
        best_vec, best_score = None, -2.0
        for vec in candidates.values():
            score = cosine(current, vec)
            if score > best_score:
                best_vec, best_score = vec, score
        # Move a bit towards it. Small steps, not a hard snap,
        # hard snap would just be nearest-neighbour readout.
        current = current + step_size * (best_vec - current)
    return current
