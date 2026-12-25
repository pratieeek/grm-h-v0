# GRM context state.
#
# This is the "what usually comes next" part. Two pieces:
#   1. a context vector that slowly mixes in recent inputs
#   2. a relation matrix updated with a simple Hebbian rule
#      (when b follows a, strengthen a -> b)
#
# No backprop anywhere here, updates are local. That is deliberate,
# it is part of the architecture claim we are testing.

import numpy as np

from .vectors import (as_finite_vector, check_candidates,
                      check_float, check_int, cosine)


class GRMContext:
    def __init__(self, dim=256, decay=0.8, lr=0.1):
        # Context matrix is dim x dim, so cap dim harder here:
        # dim=100000 would ask for 80 GB before doing any work.
        self.dim = check_int(dim, "dim", minimum=1, maximum=2048)
        self.decay = check_float(decay, "decay", minimum=0.0, maximum=1.0)
        # lr=inf/nan used to poison the matrix on first update.
        self.lr = check_float(lr, "lr", minimum=-10.0, maximum=10.0)
        self.state = np.zeros(dim)
        self.matrix = np.zeros((dim, dim))
        self.steps = 0

    def _check(self, vec):
        # Finite check matters most here: one NaN observation
        # used to poison state/matrix for every future step.
        return as_finite_vector(vec, dim=self.dim, name="context vector")

    def observe(self, vec):
        # Context drifts towards recent inputs, older stuff fades.
        vec = self._check(vec)
        new_state = self.decay * self.state + (1 - self.decay) * vec
        if not np.isfinite(new_state).all():
            raise ValueError("context state overflowed, keeping old state")
        self.state = new_state
        self.steps += 1

    def learn_transition(self, current, nxt):
        # Hebbian: matrix += lr * outer(next, current)
        # Then current passed through the matrix should look a bit
        # more like next. Crude, but it is a starting point.
        current = self._check(current)
        nxt = self._check(nxt)
        new_matrix = self.matrix + self.lr * np.outer(nxt, current)
        if not np.isfinite(new_matrix).all():
            # Roll back instead of storing inf/nan forever.
            raise ValueError("context matrix overflowed, keeping old matrix")
        self.matrix = new_matrix
        self.observe(current)

    def predict_vector(self, current):
        # Combine both signals. Weights are hand picked for now,
        # TODO: sweep these once we have a proper sequence task.
        guess = self.matrix @ self._check(current) + 0.5 * self.state
        if not np.isfinite(guess).all():
            raise ValueError("context prediction overflowed to inf/nan")
        return guess

    def predict(self, current, candidates):
        # Used to return (None, -2.0) silently on empty/NaN
        # candidates, easy to miss. Validate the codebook.
        clean = check_candidates(candidates, dim=self.dim)
        guess = self.predict_vector(current)
        best_name, best_score = None, -2.0
        for name, vec in clean.items():
            score = cosine(guess, vec)
            if score > best_score:
                best_name, best_score = name, score
        return best_name, best_score
