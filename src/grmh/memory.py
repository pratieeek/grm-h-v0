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
#
# v0.2 Step 1: fixed top-5 still misses when the true partition
# ranks below 5 (about 27% of noisy queries at n=1000), and it
# wastes work on easy exact keys. Adaptive search expands in
# rounds (1, 3, 5, 10, 20, ...) and stops as soon as the best
# candidate match looks clearly good. The stop threshold (0.15)
# was picked on validation seeds 100-104, NOT on the test seeds:
# there, correct matches scored p1 ~= 0.151-0.169 under noise
# while the best wrong-partition match scored p99 ~= 0.123-0.144,
# so 0.15 sits between the two. See
# experiments/threshold_validation.py. The cost is reported as
# partitions searched per recall, because recall without cost
# is only half the result.

import numpy as np

from .vectors import (MAX_DIM, as_finite_vector, bind, check_float,
                      check_int, nearest, random_vector)


class PartitionedMemory:
    def __init__(self, dim=1024, partitions=10, max_per_partition=20,
                 seed=0, search_partitions=5, adaptive=False,
                 adaptive_threshold=0.15, adaptive_max_partitions=None):
        # Fail early with a clear message. partitions=0 used to
        # blow up later inside argmax, which told us nothing.
        # Caps stop dim/partitions typos allocating gigabytes.
        dim = check_int(dim, "dim", minimum=1, maximum=MAX_DIM)
        partitions = check_int(partitions, "partitions",
                               minimum=1, maximum=10000)
        max_per_partition = check_int(max_per_partition,
                                      "max_per_partition",
                                      minimum=1, maximum=1000000)
        if dim * partitions > 64_000_000:
            raise ValueError("dim * partitions is too large "
                             f"({dim} x {partitions}), bundles would "
                             "not fit comfortably in memory")
        search_partitions = check_int(search_partitions,
                                      "search_partitions", minimum=1)
        # A threshold outside [-1, 1] can never (or always) be
        # reached by a cosine score, which would silently turn
        # adaptive search into search-everything or top-1.
        adaptive_threshold = check_float(adaptive_threshold,
                                         "adaptive_threshold",
                                         minimum=-1.0, maximum=1.0)
        if not isinstance(adaptive, bool):
            raise ValueError(f"adaptive must be True or False, got {adaptive!r}")
        if adaptive_max_partitions is not None:
            adaptive_max_partitions = check_int(
                adaptive_max_partitions, "adaptive_max_partitions",
                minimum=1)
        # Seed must be a plain non-negative int; a string seed
        # used to crash inside numpy with a confusing message.
        seed = check_int(seed, "seed", minimum=0, maximum=2**32 - 1)
        self.dim = dim
        self.partitions = partitions
        self.max_per_partition = max_per_partition
        # Asking to search more partitions than exist is fine,
        # it just means "search all of them".
        self.search_partitions = min(search_partitions, partitions)
        self.adaptive = adaptive
        self.adaptive_threshold = adaptive_threshold
        # None means "may expand to every partition". That is the
        # honest worst case and it always terminates.
        self.adaptive_max_partitions = (
            partitions if adaptive_max_partitions is None
            else min(adaptive_max_partitions, partitions))
        # Filled in by every recall so experiments can report cost.
        self.last_search_stats = {"searched_partitions": 0,
                                  "best_score": None, "rounds": 0}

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
        # Finite check is the important part: a NaN key used to
        # store "successfully" and poison its whole partition.
        return as_finite_vector(vec, dim=self.dim, name="memory vector")

    def _route_scores(self, key_vec):
        # Cosine to every prototype. Prototypes are bipolar, so
        # their norm is sqrt(dim) and we can skip dividing each
        # one out properly -- ranking is what we need here.
        scores = self._prototype_matrix @ self._check(key_vec)
        if not np.isfinite(scores).all():
            raise ValueError("routing scores overflowed to inf/nan")
        return scores

    def route(self, key_vec):
        self._check(key_vec)
        return int(np.argmax(self._route_scores(key_vec)))

    def route_top(self, key_vec, k=None):
        # Partition indices, best routing score first.
        self._check(key_vec)
        if k is None:
            k = self.search_partitions
        k = check_int(k, "k", minimum=1)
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
        key_vec = self._check(key_vec)
        value_vec = self._check(value_vec)
        part = self.route(key_vec)
        if self.counts[part] >= self.max_per_partition:
            self.overflow.append(part)
            return False
        # Bundle = add the bound pair into the partition sum.
        # We keep the raw sum (not just the sign), recall works
        # better that way in our tests so far. Build the new
        # bundle first and only commit it if it stayed finite,
        # so one huge value cannot poison the partition.
        new_bundle = self.bundles[part] + bind(key_vec, value_vec)
        if not np.isfinite(new_bundle).all():
            raise ValueError("bundle overflowed, pair not stored")
        self.bundles[part] = new_bundle
        self.counts[part] += 1
        return True

    def recall_vector(self, key_vec, partition=None):
        # Unbind: bundle * key should give back something close to
        # the value, plus noise from everything else in the partition.
        # Without a partition given this is the old top-1 behaviour.
        key_vec = self._check(key_vec)
        if partition is None:
            partition = self.route(key_vec)
        # partition=-1 used to silently read the last partition,
        # partition=99 crashed with a bare IndexError.
        partition = check_int(partition, "partition", minimum=0,
                              maximum=self.partitions - 1)
        bundle = as_finite_vector(self.bundles[partition], dim=self.dim,
                                  name="stored bundle")
        return bind(bundle, key_vec)

    def _adaptive_widths(self):
        # Cumulative round widths: start tiny, roughly double.
        # Easy keys stop after round 1; hard noisy keys keep
        # expanding instead of giving up at a fixed top-5.
        # 1, 3, 5 first (5 = the old fixed search, so adaptive
        # is never worse than top-5 by construction), then double.
        widths = [w for w in (1, 3, 5)
                  if w < self.adaptive_max_partitions]
        width = 10
        while width < self.adaptive_max_partitions:
            widths.append(width)
            width *= 2
        widths.append(self.adaptive_max_partitions)
        return widths

    def recall_approx_info(self, key_vec, candidates):
        # Same search as recall_approx, but also returns how much
        # work it did. Experiments need the cost, not just recall.
        if self.adaptive:
            order = self.route_top(
                key_vec, k=self.adaptive_max_partitions)
            widths = self._adaptive_widths()
        else:
            order = self.route_top(key_vec)
            widths = [len(order)]

        best_approx, best_score = None, None
        searched = 0
        rounds = 0
        for width in widths:
            rounds += 1
            # Only look at partitions this round adds, not all of
            # them again. Re-searching would double-count cost.
            for part in order[searched:width]:
                if self.counts[part] == 0:
                    continue  # empty, nothing to find there
                approx = self.recall_vector(key_vec, partition=part)
                _, score = nearest(approx, candidates)
                if best_score is None or score > best_score:
                    best_approx, best_score = approx, score
            searched = width
            # Clearly-good match: stop. A wrong partition only
            # produces noise (validation p99 ~0.14), so a score
            # at/above the threshold is very likely the real one.
            if best_score is not None \
                    and best_score >= self.adaptive_threshold:
                break
            if not self.adaptive:
                break

        if best_approx is None:
            # Everything searched was empty. Fall back to the
            # top-1 bundle (all zeros) so nearest() raises its
            # clear zero-vector error instead of us returning None.
            best_approx = self.recall_vector(key_vec)
        info = {"searched_partitions": searched,
                "best_score": best_score, "rounds": rounds}
        self.last_search_stats = info
        return best_approx, info

    def recall_approx(self, key_vec, candidates):
        approx, _ = self.recall_approx_info(key_vec, candidates)
        return approx

    def recall(self, key_vec, candidates):
        # candidates: dict name -> vector (the cleanup codebook).
        approx = self.recall_approx(key_vec, candidates)
        return nearest(approx, candidates)

    def stats(self):
        return {
            "partitions": self.partitions,
            "search_partitions": self.search_partitions,
            "adaptive": self.adaptive,
            "adaptive_threshold": self.adaptive_threshold,
            "adaptive_max_partitions": self.adaptive_max_partitions,
            "last_searched_partitions":
                self.last_search_stats["searched_partitions"],
            "stored": sum(self.counts),
            "overflow": len(self.overflow),
            "max_per_partition": self.max_per_partition,
            "fullest_partition": max(self.counts) if self.counts else 0,
        }
