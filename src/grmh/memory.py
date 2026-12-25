# Partitioned HDC memory.
#
# Idea from the frozen definition: don't throw every key/value pair
# into one big bundle, it gets noisy very fast (we saw that in the
# first sanity test). Split the store into partitions instead.
# A key is routed to one partition, and only that partition is
# searched on recall.
#
# Routing: each partition has a random prototype vector, the key goes
# to the partition whose prototype it is closest to. Simple, and it
# means a noisy key can sometimes land in the wrong partition --
# that is a real weakness we want to measure, not hide.

import numpy as np

from .vectors import bind, cosine, nearest, random_vector


class PartitionedMemory:
    def __init__(self, dim=1024, partitions=10, max_per_partition=20, seed=0):
        # Fail early with a clear message. partitions=0 used to
        # blow up later inside argmax, which told us nothing.
        if dim <= 0 or partitions <= 0 or max_per_partition <= 0:
            raise ValueError(
                "dim, partitions and max_per_partition must be positive, "
                f"got {dim}, {partitions}, {max_per_partition}"
            )
        self.dim = dim
        self.partitions = partitions
        self.max_per_partition = max_per_partition

        rng = np.random.default_rng(seed)
        self.prototypes = [random_vector(dim, rng) for _ in range(partitions)]
        self.bundles = [np.zeros(dim) for _ in range(partitions)]
        self.counts = [0] * partitions

        # Overflow is reported, never silently dropped (frozen rule).
        self.overflow = []

    def _check(self, vec):
        if np.shape(vec) != (self.dim,):
            raise ValueError(f"expected vector of dim {self.dim}, "
                             f"got shape {np.shape(vec)}")

    def route(self, key_vec):
        self._check(key_vec)
        scores = [cosine(key_vec, p) for p in self.prototypes]
        return int(np.argmax(scores))

    def store(self, key_vec, value_vec):
        self._check(value_vec)
        part = self.route(key_vec)
        if self.counts[part] >= self.max_per_partition:
            self.overflow.append(part)
            return False
        # Bundle = add the bound pair into the partition sum.
        # We keep the raw sum (not just the sign), recall works
        # better that way in our tests so far.
        self.bundles[part] += bind(key_vec, value_vec)
        self.counts[part] += 1
        return True

    def recall_vector(self, key_vec):
        # Unbind: bundle * key should give back something close to
        # the value, plus noise from everything else in the partition.
        part = self.route(key_vec)
        return bind(self.bundles[part], key_vec)

    def recall(self, key_vec, candidates):
        # candidates: dict name -> vector (the cleanup codebook).
        approx = self.recall_vector(key_vec)
        return nearest(approx, candidates)

    def stats(self):
        return {
            "partitions": self.partitions,
            "stored": sum(self.counts),
            "overflow": len(self.overflow),
            "max_per_partition": self.max_per_partition,
            "fullest_partition": max(self.counts) if self.counts else 0,
        }
