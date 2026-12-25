# Hardening tests, v0.3.
#
# Fuzzing the v0.3 code found the dangerous failures were not
# crashes, they were silent wrong answers: NaN keys stored
# "successfully", nearest() returning ('a', nan), one NaN
# observation poisoning the context state forever, partition=-1
# quietly reading the last partition, dim=10**9 trying to
# allocate gigabytes.
#
# Rule these tests pin down: bad input raises a clear ValueError
# at the door, stored state is never poisoned by a rejected
# call, and no output is ever NaN/inf. The fuzz test at the
# bottom throws a fixed-seed mix of junk at every public entry
# point and checks nothing else escapes (no TypeError, no
# IndexError, no hang, no NaN result).
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "experiments"))

from grmh import GRMH, GRMContext, PartitionedMemory, RepresentationMap
from grmh.refine import refine
from grmh.vectors import bind, cosine, nearest, random_vector, vector_for_name
import lorenz_test as lorenz

NAN = float("nan")
INF = float("inf")


class TestConstructorsRejectJunk(unittest.TestCase):
    def test_bad_dims(self):
        for bad in (0, -1, 2.5, "8", True, None, NAN, INF, 10 ** 9):
            with self.assertRaises(ValueError, msg=f"dim={bad!r}"):
                PartitionedMemory(dim=bad)
            with self.assertRaises(ValueError, msg=f"dim={bad!r}"):
                RepresentationMap(dim=bad)

    def test_bad_memory_settings(self):
        for kwargs in ({"partitions": 0}, {"partitions": 2.5},
                       {"partitions": 10 ** 9},
                       {"max_per_partition": -1},
                       {"search_partitions": 0},
                       {"seed": "x"}, {"seed": -1},
                       {"adaptive": "yes"},
                       {"adaptive_threshold": NAN},
                       {"adaptive_threshold": 2.0},
                       {"adaptive_max_partitions": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                PartitionedMemory(dim=8, **kwargs)

    def test_bad_context_settings(self):
        for kwargs in ({"dim": 0}, {"dim": 10 ** 9},
                       {"decay": NAN}, {"decay": 1.5},
                       {"lr": INF}, {"lr": NAN}, {"lr": "x"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                GRMContext(**{"dim": 4, **kwargs})

    def test_bad_model_settings(self):
        for kwargs in ({"dim": 64.5}, {"context_dim": 0},
                       {"refine_steps": -1}, {"refine_steps": NAN},
                       {"refine_steps": 10 ** 9}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                GRMH(**{"dim": 64, "context_dim": 16, **kwargs})


class TestNoSilentPoisoning(unittest.TestCase):
    def test_nan_key_not_stored(self):
        mem = PartitionedMemory(dim=8, partitions=2)
        with self.assertRaises(ValueError):
            mem.store(np.full(8, NAN), np.ones(8))
        with self.assertRaises(ValueError):
            mem.store(np.ones(8), np.full(8, INF))
        self.assertEqual(mem.stats()["stored"], 0)
        self.assertTrue(all(np.isfinite(b).all() for b in mem.bundles))

    def test_nan_observation_does_not_poison_context(self):
        ctx = GRMContext(dim=4)
        ctx.observe(np.ones(4))
        before = ctx.state.copy()
        with self.assertRaises(ValueError):
            ctx.observe(np.full(4, NAN))
        self.assertTrue(np.array_equal(ctx.state, before))

    def test_huge_but_allowed_inputs_stay_finite(self):
        # Caps on lr/vector size make overflow unreachable in
        # practice; the rollback check in learn_transition is
        # defence in depth if those caps ever change.
        ctx = GRMContext(dim=4, lr=10.0)
        for _ in range(100):
            ctx.learn_transition(np.full(4, 1e12), np.full(4, 1e12))
        self.assertTrue(np.isfinite(ctx.matrix).all())
        self.assertTrue(np.isfinite(ctx.state).all())
        with self.assertRaises(ValueError):
            ctx.learn_transition(np.full(4, 1e308), np.ones(4))

    def test_codebook_cannot_be_mutated_from_outside(self):
        # get() hands out a copy, add() stores a copy.
        codebook = RepresentationMap(dim=8)
        vec = codebook.get("a")
        vec[:] = 0.0
        self.assertTrue(np.any(codebook.get("a")))
        external = np.ones(8)
        codebook.add("b", external)
        external[:] = 0.0
        self.assertTrue(np.any(codebook.get("b")))

    def test_nan_vector_not_added_to_codebook(self):
        codebook = RepresentationMap(dim=4)
        with self.assertRaises(ValueError):
            codebook.add("a", [NAN] * 4)
        self.assertNotIn("a", codebook.vectors)


class TestVectorHelpers(unittest.TestCase):
    def test_cosine_never_nan(self):
        self.assertAlmostEqual(cosine([1e12, 1e12], [1e12, 0]), 2 ** -0.5)
        for bad in ([NAN, 1], [INF, 1], [], [[1, 2]], "ab", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                cosine(bad, [1, 1])

    def test_bind_lists_and_rejects_junk(self):
        self.assertTrue(np.array_equal(bind([1, -1], [1, 1]), [1, -1]))
        for bad in ([NAN], "ab", None, 1):
            with self.assertRaises(ValueError, msg=repr(bad)):
                bind(bad, [1])

    def test_nearest_rejects_nan_anywhere(self):
        with self.assertRaises(ValueError):
            nearest([NAN, 1], {"a": np.ones(2)})
        with self.assertRaises(ValueError):
            nearest(np.ones(2), {"a": np.array([NAN, 1])})
        with self.assertRaises(ValueError):
            nearest(np.ones(2), [np.ones(2)])  # not a dict
        with self.assertRaises(ValueError):
            nearest(np.ones((2, 2)), {"a": np.ones(2)})

    def test_random_vector_and_names(self):
        with self.assertRaises(ValueError):
            random_vector(4, None)
        for bad_name in ("", None, 123, ["a"], "x" * 20000):
            with self.assertRaises(ValueError, msg=repr(bad_name)[:40]):
                vector_for_name(bad_name, 8)


class TestMemoryAndRefineEdges(unittest.TestCase):
    def test_partition_index_checked(self):
        mem = PartitionedMemory(dim=8, partitions=2)
        for bad in (-1, 2, 99, "0", 1.5, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                mem.recall_vector(np.ones(8), partition=bad)

    def test_route_top_k_checked(self):
        mem = PartitionedMemory(dim=8, partitions=2)
        for bad in (0, -1, 1.5, "2", NAN, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                mem.route_top(np.ones(8), k=bad)

    def test_refine_caps_and_validation(self):
        cands = {"a": np.ones(2), "b": -np.ones(2)}
        with self.assertRaises(ValueError):
            refine(np.ones(2), cands, steps=10 ** 7)
        with self.assertRaises(ValueError):
            refine(np.ones(2), cands, step_size=NAN)
        with self.assertRaises(ValueError):
            refine([NAN, 1], cands)
        with self.assertRaises(ValueError):
            refine(np.ones(2), {})
        out = refine(np.ones(2), cands, steps=0)
        out[:] = 0  # must be a copy, not caller's array
        self.assertTrue(np.isfinite(refine(np.ones(2), cands)).all())

    def test_model_input_types(self):
        model = GRMH(dim=64, context_dim=16)
        with self.assertRaises(ValueError):
            model.learn_sequence("abc")  # not character transitions
        with self.assertRaises(ValueError):
            model.learn_sequence(None)
        with self.assertRaises(ValueError):
            model.recall("a", candidates=[1, 2])
        with self.assertRaises(ValueError):
            model.remember(["a"], "b")
        model.learn_sequence([])       # empty is fine, no-op
        model.learn_sequence(["only"])  # single token, no pair


class TestLorenzHardening(unittest.TestCase):
    def test_bad_states_and_dt(self):
        for bad in ([NAN, 1, 1], [1, 1], "abc", None, [1e9, 1, 1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                lorenz.lorenz_step(bad)
        for bad_dt in (0, -0.01, NAN, INF, 5.0, "x"):
            with self.assertRaises(ValueError, msg=repr(bad_dt)):
                lorenz.lorenz_step([1, 1, 1], dt=bad_dt)

    def test_trajectory_steps_checked(self):
        for bad in (-5, 2.5, "10", None, 10 ** 9):
            with self.assertRaises(ValueError, msg=repr(bad)):
                lorenz.trajectory([1, 1, 1], bad)
        self.assertEqual(lorenz.trajectory([1, 1, 1], 0).shape, (1, 3))

    def test_ridge_and_encode_checked(self):
        with self.assertRaises(ValueError):
            lorenz.ridge_fit(np.ones((3, 2)), np.ones((3, 1)), lam=-1)
        with self.assertRaises(ValueError):
            lorenz.ridge_fit(np.empty((0, 2)), np.empty((0, 1)))
        with self.assertRaises(ValueError):
            lorenz.ridge_fit(np.full((3, 2), NAN), np.ones((3, 1)))
        with self.assertRaises(ValueError):  # zero scale hid inf/nan
            lorenz.hdc_encode(np.ones((2, 3)), np.ones((4, 3)),
                              np.zeros(3), np.zeros(3))
        encoded = lorenz.hdc_encode(np.zeros((2, 3)), np.ones((4, 3)),
                                    np.zeros(3), np.ones(3))
        self.assertTrue(set(np.unique(encoded)) <= {-1.0, 1.0})


class TestFuzzNothingElseEscapes(unittest.TestCase):
    # Fixed seed: same junk every run, failures reproduce.
    def test_fuzz_public_entry_points(self):
        rng = np.random.default_rng(20261225)
        junk_scalars = [None, NAN, INF, -INF, 0, -1, 2.5, "8", True,
                        [], {}, 10 ** 9, -10 ** 9]
        junk_vectors = [None, "abcdefgh", [], [NAN] * 8, [INF] * 8,
                        np.zeros(8), np.ones(7), np.ones((8, 1)),
                        [None] * 8, ["a"] * 8, np.full(8, 1e308)]
        junk_candidates = [None, {}, [], {"a": np.full(8, NAN)},
                           {"a": np.ones(7)}, {"a": 1},
                           {"a": np.ones(8), "b": np.full(8, INF)}]

        def check(fn, label):
            # Only two acceptable outcomes: a clear ValueError,
            # or a finite/sane result. Anything else is a bug.
            try:
                result = fn()
            except ValueError:
                return
            except Exception as exc:  # noqa: BLE001 - that is the point
                self.fail(f"{label} raised {type(exc).__name__}: {exc}")
            if isinstance(result, tuple) and len(result) == 2:
                self.assertTrue(np.isfinite(result[1]),
                                f"{label} returned {result}")
            if isinstance(result, np.ndarray):
                self.assertTrue(np.isfinite(result).all(),
                                f"{label} returned non-finite array")

        mem = PartitionedMemory(dim=8, partitions=4, adaptive=True)
        ctx = GRMContext(dim=8)
        model = GRMH(dim=64, context_dim=16)
        for _ in range(300):
            pick = lambda pool: pool[rng.integers(len(pool))]  # noqa: E731
            check(lambda: PartitionedMemory(dim=pick(junk_scalars),
                                            partitions=pick(junk_scalars)),
                  "PartitionedMemory")
            check(lambda: mem.store(pick(junk_vectors),
                                    pick(junk_vectors)), "store")
            check(lambda: mem.recall(pick(junk_vectors),
                                     pick(junk_candidates)), "recall")
            check(lambda: mem.route_top(np.ones(8),
                                        k=pick(junk_scalars)), "route_top")
            check(lambda: ctx.observe(pick(junk_vectors)), "observe")
            check(lambda: ctx.predict(np.ones(8),
                                      pick(junk_candidates)), "predict")
            check(lambda: cosine(pick(junk_vectors),
                                 pick(junk_vectors)), "cosine")
            check(lambda: nearest(pick(junk_vectors),
                                  pick(junk_candidates)), "nearest")
            check(lambda: refine(pick(junk_vectors),
                                 pick(junk_candidates),
                                 steps=pick(junk_scalars)), "refine")
            check(lambda: model.learn_sequence(pick(junk_scalars)),
                  "learn_sequence")
            check(lambda: lorenz.trajectory(pick(junk_vectors),
                                            pick(junk_scalars)),
                  "trajectory")
            check(lambda: lorenz.lorenz_step(pick(junk_vectors),
                                             dt=pick(junk_scalars)),
                  "lorenz_step")
        # After all that junk, the objects still work normally.
        self.assertTrue(mem.store(np.ones(8), -np.ones(8)))
        ctx.observe(np.ones(8))
        model.learn_sequence(["a", "b", "c"])
        self.assertTrue(np.isfinite(ctx.state).all())


if __name__ == "__main__":
    unittest.main()
