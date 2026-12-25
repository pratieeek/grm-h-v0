# Partitioned HDC memory.
#
# Idea from the frozen definition: don't throw every key/value pair
# into one big bundle, it gets noisy very fast (we saw that in the
# first sanity test). Split the store into partitions instead.
#
# Routing: each partition has a random prototype vector, a key is
# stored in the partition whose prototype it is closest to.
#
# Noisy keys were the weak point in v0.1. I checked why before
# changing anything: with 10% of key bits flipped, the true
# partition was the top routing choice only 58% / 44% / 39% of
# the time (n = 100 / 500 / 1000), which almost exactly matched
# the noisy recall numbers. So recall was mostly failing at
# routing, not at unbinding.
#
# Fix: on recall, search the top few partitions by prototype
# score instead of only the first one, and keep whichever
# partition gives the cleanest candidate match. The true
# partition is in the top 5 about 96% / 81% / 73% of the time,
# so this should recover most of the loss. It is not free --
# searching 5 partitions costs roughly 5x the cleanup work of
# searching 1 -- so the count is a setting, and search=1 gives
# back the old behaviour for ablation.

import numpy as np

from .vectors import bind, nearest, random_vector


class PartitionedMemory:
    def __init__(self, dim=1024, partitions=10, max_per_partition=20,
                 seed=0, search_partitions=5):
        # Fail early with a clear message. partitions=0 used to
        # blow up later inside argmax, which told us nothing.
        if dim <= 0 or partitions <= 0 or max_per_partition <= 0:
            raise ValueError(
                "dim, partitions and max_per_partition must be positive, "
                f"got {dim}, {partitions}, {max_per_partition}"
            )
        if search_partitions <= 0:
            raise ValueError("search_partitions must be positive, "
                             f"got {search_partitions}")
        self.dim = dim
        self.partitions = partitions
        self.max_per_partition = max_per_partition
        # Asking to search more partitions than exist is fine,
        # it just means "search all of them".
        self.search_partitions = min(search_partitions, partitions)

        rng = np.random.default_rng(seed)
        self.prototypes = [random_vector(dim, rng) for _ in range(partitions)]
        # Stacked copy so routing is one matrix multiply instead
        # of a python loop over every prototype on every recall.
        self._prototype_matrix = np.stack(self.prototypes)
        self.bundles = [np.zeros(dim) for _ in range(partitions)]
        self.counts = [0] * partitions

        # Overflow is reported, never silently dropped (frozen rule).
        self.overflow = []

    def _check(self, vec):
        if np.shape(vec) != (self.dim,):
            raise ValueError(f"expected vector of dim {self.dim}, "
                             f"got shape {np.shape(vec)}")

    def _route_scores(self, key_vec):
        # Cosine to every prototype. Prototypes are bipolar, so
        # their norm is sqrt(dim) and we can skip dividing each
        # one out properly -- ranking is what we need here.
        key = np.asarray(key_vec, dtype=float)
        return self._prototype_matrix @ key

    def route(self, key_vec):
        self._check(key_vec)
        return int(np.argmax(self._route_scores(key_vec)))

    def route_top(self, key_vec, k=None):
        # Partition indices, best routing score first.
        self._check(key_vec)
        if k is None:
            k = self.search_partitions
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        k = min(k, self.partitions)
        # kind="stable" matters here: routing scores are whole
        # numbers, so ties at the top are common. route() picks
        # the first tied partition (argmax), and route_top has
        # to agree with it or exact-key recall breaks for keys
        # that were stored under a tied score. I found this the
        # hard way -- exact recall dropped to 0.964 at n=1000.
        order = np.argsort(-self._route_scores(key_vec), kind="stable")
        return [int(p) for p in order[:k]]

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

    def recall_vector(self, key_vec, partition=None):
        # Unbind: bundle * key should give back something close to
        # the value, plus noise from everything else in the partition.
        # Without a partition given this is the old top-1 behaviour.
        if partition is None:
            partition = self.route(key_vec)
        return bind(self.bundles[partition], key_vec)

    def recall_approx(self, key_vec, candidates):
        # Try each of the top partitions and keep the approx
        # vector whose best candidate match scores highest.
        # A wrong partition only produces noise, so its best
        # match is weak; the right one stands out clearly.
        best_approx, best_score = None, None
        for part in self.route_top(key_vec):
            if self.counts[part] == 0:
                continue  # empty partition, nothing to find there
            approx = self.recall_vector(key_vec, partition=part)
            _, score = nearest(approx, candidates)
            if best_score is None or score > best_score:
                best_approx, best_score = approx, score
        if best_approx is None:
            # Everything searched was empty. Fall back to the
            # top-1 bundle (all zeros) so nearest() raises its
            # clear zero-vector error instead of us returning None.
            best_approx = self.recall_vector(key_vec)
        return best_approx

    def recall(self, key_vec, candidates):
        # candidates: dict name -> vector (the cleanup codebook).
        approx = self.recall_approx(key_vec, candidates)
        return nearest(approx, candidates)

    def stats(self):
        return {
            "partitions": self.partitions,
            "search_partitions": self.search_partitions,
            "stored": sum(self.counts),
            "overflow": len(self.overflow),
            "max_per_partition": self.max_per_partition,
            "fullest_partition": max(self.counts) if self.counts else 0,
        }
