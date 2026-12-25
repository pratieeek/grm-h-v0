# Representation map: token/state name -> fixed vector.
#
# For v0.1 these vectors are just random bipolar vectors, generated
# deterministically from the name. Later we can plug in vectors built
# offline (that is allowed in the frozen definition, as long as we do
# not call a big model at runtime).

import numpy as np

from .vectors import (MAX_DIM, as_finite_vector, check_int,
                      check_name, vector_for_name)


class RepresentationMap:
    def __init__(self, dim=1024):
        self.dim = check_int(dim, "dim", minimum=1, maximum=MAX_DIM)
        self.vectors = {}

    def get(self, name):
        # Create on first use and cache it after that.
        # Hand out a copy: returning the stored array let any
        # caller mutate the codebook in place (and fool the
        # nearest() cache) without anyone noticing.
        check_name(name)
        if name not in self.vectors:
            self.vectors[name] = vector_for_name(name, self.dim)
        return self.vectors[name].copy()

    def add(self, name, vector):
        # For loading externally built vectors later.
        # Store a copy as an array, so a list works and later
        # changes to the caller's array don't change our codebook.
        # NaN/inf vectors used to be stored happily here and
        # only exploded much later during recall.
        check_name(name)
        vector = as_finite_vector(vector, dim=self.dim,
                                  name=f"vector for {name!r}")
        self.vectors[name] = vector.copy()

    def vocab(self):
        return list(self.vectors.keys())
