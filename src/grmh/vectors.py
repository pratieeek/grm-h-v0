# Small vector helpers. Everything here is bipolar (+1 / -1) vectors,
# that is the usual HDC setup and it keeps the maths simple.

import hashlib

import numpy as np

_matrix_cache = {}

# Hardening note (v0.3): fuzzing showed the dangerous failure is
# not a crash, it is NaN/inf quietly flowing through and coming
# back as a plausible wrong answer (nearest() returning
# ('a', nan), one NaN observation poisoning context forever).
# Rule now: bad input raises a clear ValueError at the door,
# nothing non-finite gets stored, and sizes are capped so a
# stray dim=10**9 cannot allocate gigabytes and hang the laptop.
from collections.abc import Mapping

MAX_DIM = 65536
MAX_CANDIDATES = 100000
MAX_ABS_VALUE = 1e12


def check_int(value, name, minimum=1, maximum=None):
    # bool is a subclass of int, so True would sneak in as dim=1.
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")
    return value


def check_float(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")
    return value


def check_name(name):
    # Token names are strings; None/a list/a huge blob is a bug.
    if not isinstance(name, str) or not name:
        raise ValueError(f"token name must be a non-empty string, got {name!r}")
    if len(name) > 10000:
        raise ValueError(f"token name is unreasonably long ({len(name)})")
    return name


def as_finite_vector(vec, dim=None, name="vector"):
    # Turn whatever the caller passed into a clean 1-D float
    # array, or raise saying which argument was wrong.
    if isinstance(vec, (str, bytes)) or vec is None:
        raise ValueError(f"{name} must be a 1-D sequence of numbers, got {vec!r}")
    try:
        arr = np.asarray(vec, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D sequence of numbers, got {vec!r}") from None
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector, got shape {arr.shape}")
    if dim is not None and arr.shape != (dim,):
        raise ValueError(f"{name} must have dim {dim}, got shape {arr.shape}")
    if arr.size > MAX_DIM:
        raise ValueError(f"{name} dim {arr.size} is over the {MAX_DIM} safety cap")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or inf, refusing it before "
                         "it poisons stored state")
    if np.abs(arr).max() > MAX_ABS_VALUE:
        raise ValueError(f"{name} values are unreasonably large (over {MAX_ABS_VALUE:g})")
    return arr


def check_candidates(candidates, dim=None):
    # Validate the whole codebook once, return clean arrays, so
    # callers never iterate over half-checked data.
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError("candidates must be a non-empty dict of name -> vector")
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"too many candidates ({len(candidates)}), cap {MAX_CANDIDATES}")
    clean = {}
    for cand_name, vec in candidates.items():
        arr = as_finite_vector(vec, dim=dim, name=f"candidate {cand_name!r}")
        if dim is None:
            dim = arr.size
        clean[cand_name] = arr
    return clean



def _check_dim(dim):
    return check_int(dim, "dim", minimum=1, maximum=MAX_DIM)


def random_vector(dim, rng):
    # rng is passed in so experiments can control the seed.
    dim = _check_dim(dim)
    if rng is None or not callable(getattr(rng, "choice", None)):
        raise ValueError("rng must be a numpy random Generator")
    return rng.choice(np.array([-1.0, 1.0]), size=dim)


def vector_for_name(name, dim):
    # Same name -> same vector, every run. We need that for tokens,
    # otherwise a "key" would change between store and recall.
    # hashlib is just used to get a stable seed from the string.
    # md5 here is only a stable string hash, not security.
    check_name(name)
    dim = _check_dim(dim)
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return random_vector(dim, rng)


def bind(a, b):
    # Binding two vectors. With bipolar vectors this is just multiply,
    # and bind(bind(a, b), a) gives b back (roughly, once bundled).
    # Lists work too; bind([1], [2]) used to crash confusingly.
    a = as_finite_vector(a, name="bind left input")
    b = as_finite_vector(b, dim=a.size, name="bind right input")
    out = a * b
    if not np.isfinite(out).all():
        raise ValueError("bind result overflowed to inf")
    return out


def cosine(a, b):
    a = as_finite_vector(a, name="cosine left input")
    b = as_finite_vector(b, dim=a.size, name="cosine right input")
    # Scale by biggest entry first: near 1e308 the plain norm
    # overflows to inf and the score comes back NaN even though
    # the angle is perfectly well defined.
    a_max, b_max = np.abs(a).max(), np.abs(b).max()
    a_s = a / a_max if a_max > 0 else a
    b_s = b / b_max if b_max > 0 else b
    denom = np.linalg.norm(a_s) * np.linalg.norm(b_s)
    if denom == 0:
        return 0.0
    score = float(np.dot(a_s, b_s) / denom)
    return max(-1.0, min(1.0, score))  # clamp float overshoot


def nearest(query, candidates):
    # candidates is a dict of name -> vector. Returns (name, score).
    # Stacked into one matrix multiply, a python loop over 1000
    # candidates per recall was painfully slow in the experiment.
    query = as_finite_vector(query, name="nearest query")
    if not np.any(query):
        # A zero query has no direction, every score would be nan
        # and argmax would quietly pick something arbitrary.
        raise ValueError("nearest() query is a zero vector")
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError("candidates must be a non-empty dict of "
                         "name -> vector")
    names = tuple(candidates.keys())
    # Cache the stacked matrix, rebuilding it on every recall was
    # most of the experiment runtime.
    #
    # Careful here: the first version only checked "same dict, same
    # size", so swapping a value in the dict served stale results.
    # Now we also check the names and that each name still points
    # at the same array object. Mutating an array in place would
    # still fool this, so don't do that to a codebook in use.
    # Keep a reference to the dict itself too, otherwise python
    # can reuse its id for a different dict.
    ids = tuple(id(candidates[name]) for name in names)
    cache_hit = (
        _matrix_cache.get("candidates") is candidates
        and _matrix_cache.get("names") == names
        and _matrix_cache.get("ids") == ids
        and _matrix_cache["matrix"].shape[1] == query.size
    )
    if cache_hit:
        # Same dict, same names, same array objects as when the
        # matrix was validated and built, so re-validating all
        # 1000 candidates on every recall would only burn time
        # (it made the memory experiment minutes slower). A
        # swapped value changes its id and forces the full
        # validation below; in-place mutation remains the one
        # documented don't-do-that, and even then the cached
        # matrix is finite, so the answer stays sane, not NaN.
        matrix = _matrix_cache["matrix"]
        norms = _matrix_cache["norms"]
    else:
        clean = check_candidates(candidates, dim=query.size)
        matrix = np.stack([clean[name] for name in names])
        # Scale rows by biggest entry, same overflow reason as
        # cosine(). Zero rows stay zero.
        row_max = np.abs(matrix).max(axis=1)
        matrix = np.divide(matrix, row_max[:, None],
                           out=np.zeros_like(matrix),
                           where=row_max[:, None] > 0)
        norms = np.linalg.norm(matrix, axis=1)
        _matrix_cache.update(candidates=candidates, names=names, ids=ids,
                             matrix=matrix, norms=norms)

    query_scaled = query / np.abs(query).max()
    scores = matrix @ query_scaled
    # Zero candidates get score 0, same as cosine() above, instead
    # of nan from dividing by their zero norm.
    scores = np.divide(scores, norms * np.linalg.norm(query_scaled),
                       out=np.zeros_like(scores, dtype=float),
                       where=norms > 0)
    if not np.isfinite(scores).all():
        # Unreachable after validation; fail loud, never NaN out.
        raise ValueError("nearest() produced a non-finite score")
    best = int(np.argmax(scores))
    return names[best], float(max(-1.0, min(1.0, scores[best])))
