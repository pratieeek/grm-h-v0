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

from .vectors import cosine


class GRMContext:
    def __init__(self, dim=256, decay=0.8, lr=0.1):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay should be between 0 and 1, got {decay}")
        self.dim = dim
        self.decay = decay
        self.lr = lr
        self.state = np.zeros(dim)
        self.matrix = np.zeros((dim, dim))
        self.steps = 0

    def _check(self, vec):
        if np.shape(vec) != (self.dim,):
            raise ValueError(f"expected vector of dim {self.dim}, "
                             f"got shape {np.shape(vec)}")
        return np.asarray(vec, dtype=float)

    def observe(self, vec):
        # Context drifts towards recent inputs, older stuff fades.
        vec = self._check(vec)
        self.state = self.decay * self.state + (1 - self.decay) * vec
        self.steps += 1

    def learn_transition(self, current, nxt):
        # Hebbian: matrix += lr * outer(next, current)
        # Then current passed through the matrix should look a bit
        # more like next. Crude, but it is a starting point.
        current = self._check(current)
        nxt = self._check(nxt)
        self.matrix += self.lr * np.outer(nxt, current)
        self.observe(current)

    def predict_vector(self, current):
        # Combine both signals. Weights are hand picked for now,
        # TODO: sweep these once we have a proper sequence task.
        return self.matrix @ self._check(current) + 0.5 * self.state

    def predict(self, current, candidates):
        if not candidates:
            # Used to return (None, -2.0) silently, easy to miss.
            raise ValueError("predict() needs at least one candidate")
        guess = self.predict_vector(current)
        best_name, best_score = None, -2.0
        for name, vec in candidates.items():
            score = cosine(guess, vec)
            if score > best_score:
                best_name, best_score = name, score
        return best_name, best_score
