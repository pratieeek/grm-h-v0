# Representation map: token/state name -> fixed vector.
#
# For v0.1 these vectors are just random bipolar vectors, generated
# deterministically from the name. Later we can plug in vectors built
# offline (that is allowed in the frozen definition, as long as we do
# not call a big model at runtime).

import numpy as np

from .vectors import vector_for_name


class RepresentationMap:
    def __init__(self, dim=1024):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        self.vectors = {}

    def get(self, name):
        # Create on first use and cache it after that.
        if name not in self.vectors:
            self.vectors[name] = vector_for_name(name, self.dim)
        return self.vectors[name]

    def add(self, name, vector):
        # For loading externally built vectors later.
        # Store a copy as an array, so a list works and later
        # changes to the caller's array don't change our codebook.
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (self.dim,):
            raise ValueError(f"expected dim {self.dim}, "
                             f"got shape {vector.shape}")
        self.vectors[name] = vector.copy()

    def vocab(self):
        return list(self.vectors.keys())
