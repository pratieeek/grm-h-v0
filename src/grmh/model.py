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
from .vectors import MAX_DIM, check_candidates, check_int, nearest


class GRMH:
    def __init__(self, dim=1024, partitions=10, max_per_partition=20,
                 context_dim=256, refine_steps=3, seed=0,
                 search_partitions=5, adaptive=False,
                 adaptive_threshold=0.15):
        dim = check_int(dim, "dim", minimum=1, maximum=MAX_DIM)
        context_dim = check_int(context_dim, "context_dim",
                                minimum=1, maximum=2048)
        if context_dim > dim:
            # Context vectors are slices of token vectors, so a
            # bigger context_dim just crashes later in the matrix.
            raise ValueError(f"context_dim ({context_dim}) cannot be "
                             f"bigger than dim ({dim})")
        # refine_steps=nan used to be accepted here and only
        # blow up at first recall; cap it like refine() does.
        refine_steps = check_int(refine_steps, "refine_steps",
                                 minimum=0, maximum=1000)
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
        # A list/other type used to crash deep inside refine
        # with AttributeError; validate at the door instead.
        candidates = check_candidates(candidates, dim=self.dim)
        # Top-k partition search lives in memory now, so a
        # noisy key that routes wrong can still be found.
        approx = self.memory.recall_approx(self.repr.get(key), candidates)
        approx = refine(approx, candidates, steps=self.refine_steps)
        return nearest(approx, candidates)

    # --- sequence side -----------------------------------------------

    def _ctx_vec(self, token):
        return self.repr.get(token)[: self.context_dim]

    def learn_sequence(self, tokens):
        # A plain string is iterable, so learn_sequence("abc")
        # used to silently learn a->b->c character transitions.
        if isinstance(tokens, (str, bytes)) or tokens is None:
            raise ValueError("tokens must be a list of token names, "
                             f"got {tokens!r}")
        try:
            tokens = list(tokens)
        except TypeError:
            raise ValueError("tokens must be a list of token names, "
                             f"got {tokens!r}") from None
        if len(tokens) > 1000000:
            raise ValueError("sequence is unreasonably long "
                             f"({len(tokens)} tokens)")
        for current, nxt in zip(tokens, tokens[1:]):
            self.context.learn_transition(
                self._ctx_vec(current), self._ctx_vec(nxt)
            )

    def predict_next(self, token, candidates=None):
        if candidates is None:
            candidates = self.repr.vectors
        candidates = check_candidates(candidates, dim=self.dim)
        ctx_candidates = {
            name: vec[: self.context_dim]
            for name, vec in candidates.items()
        }
        return self.context.predict(self._ctx_vec(token), ctx_candidates)
