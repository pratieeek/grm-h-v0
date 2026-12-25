# GRM-H v0.1, all pieces wired together.
#
# Pipeline (frozen definition v0):
#   representation map -> partitioned HDC memory -> GRM context
#   -> CTM refinement -> nearest neighbour readout
#
# Note on dimensions: memory uses the full dim, context uses a
# smaller dim because its matrix is dim x dim. We just take the
# first context_dim entries of a token vector for context work.
# Slightly hacky, works fine for now, revisit if it hurts results.

import numpy as np

from .context import GRMContext
from .memory import PartitionedMemory
from .refine import refine
from .representation import RepresentationMap
from .vectors import nearest


class GRMH:
    def __init__(self, dim=1024, partitions=10, max_per_partition=20,
                 context_dim=256, refine_steps=3, seed=0,
                 search_partitions=5, adaptive=False,
                 adaptive_threshold=0.15):
        if context_dim > dim:
            # Context vectors are slices of token vectors, so a
            # bigger context_dim just crashes later in the matrix.
            raise ValueError(f"context_dim ({context_dim}) cannot be "
                             f"bigger than dim ({dim})")
        if refine_steps < 0:
            raise ValueError(f"refine_steps cannot be negative, "
                             f"got {refine_steps}")
        self.dim = dim
        self.context_dim = context_dim
        self.refine_steps = refine_steps

        self.repr = RepresentationMap(dim=dim)
        self.memory = PartitionedMemory(
            dim=dim, partitions=partitions,
            max_per_partition=max_per_partition, seed=seed,
            search_partitions=search_partitions, adaptive=adaptive,
            adaptive_threshold=adaptive_threshold,
        )
        self.context = GRMContext(dim=context_dim)

    # --- memory side -------------------------------------------------

    def remember(self, key, value):
        # Returns False if the partition was full (overflow).
        return self.memory.store(self.repr.get(key), self.repr.get(value))

    def recall(self, key, candidates=None):
        if candidates is None:
            candidates = self.repr.vectors
        # Top-k partition search lives in memory now, so a
        # noisy key that routes wrong can still be found.
        approx = self.memory.recall_approx(self.repr.get(key), candidates)
        approx = refine(approx, candidates, steps=self.refine_steps)
        return nearest(approx, candidates)

    # --- sequence side -----------------------------------------------

    def _ctx_vec(self, token):
        return self.repr.get(token)[: self.context_dim]

    def learn_sequence(self, tokens):
        for current, nxt in zip(tokens, tokens[1:]):
            self.context.learn_transition(
                self._ctx_vec(current), self._ctx_vec(nxt)
            )

    def predict_next(self, token, candidates=None):
        if candidates is None:
            candidates = self.repr.vectors
        ctx_candidates = {
            name: np.asarray(vec, dtype=float)[: self.context_dim]
            for name, vec in candidates.items()
        }
        return self.context.predict(self._ctx_vec(token), ctx_candidates)
