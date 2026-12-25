# Small vector helpers. Everything here is bipolar (+1 / -1) vectors,
# that is the usual HDC setup and it keeps the maths simple.

import hashlib

import numpy as np

_matrix_cache = {}


def _check_dim(dim):
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")


def random_vector(dim, rng):
    # rng is passed in so experiments can control the seed.
    _check_dim(dim)
    return rng.choice(np.array([-1.0, 1.0]), size=dim)


def vector_for_name(name, dim):
    # Same name -> same vector, every run. We need that for tokens,
    # otherwise a "key" would change between store and recall.
    # hashlib is just used to get a stable seed from the string.
    _check_dim(dim)
    seed = int(hashlib.md5(str(name).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return random_vector(dim, rng)


def bind(a, b):
    # Binding two vectors. With bipolar vectors this is just multiply,
    # and bind(bind(a, b), a) gives b back (roughly, once bundled).
    if np.shape(a) != np.shape(b):
        raise ValueError(f"bind shape mismatch: {np.shape(a)} vs {np.shape(b)}")
    return a * b


def cosine(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError(f"cosine shape mismatch: {np.shape(a)} vs {np.shape(b)}")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def nearest(query, candidates):
    # candidates is a dict of name -> vector. Returns (name, score).
    # Stacked into one matrix multiply, a python loop over 1000
    # candidates per recall was painfully slow in the experiment.
    if not candidates:
        raise ValueError("nearest() needs at least one candidate")

    query = np.asarray(query, dtype=float)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        # A zero query has no direction, every score would be nan
        # and argmax would quietly pick something arbitrary.
        raise ValueError("nearest() query is a zero vector")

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
    )
    if cache_hit:
        matrix = _matrix_cache["matrix"]
        norms = _matrix_cache["norms"]
    else:
        matrix = np.stack([np.asarray(candidates[name], dtype=float)
                           for name in names])
        norms = np.linalg.norm(matrix, axis=1)
        _matrix_cache.update(candidates=candidates, names=names, ids=ids,
                             matrix=matrix, norms=norms)

    if matrix.shape[1] != query.shape[0]:
        raise ValueError(
            f"candidate dim {matrix.shape[1]} != query dim {query.shape[0]}"
        )
    scores = matrix @ query
    # Zero candidates get score 0, same as cosine() above, instead
    # of nan from dividing by their zero norm.
    scores = np.divide(scores, norms * query_norm,
                       out=np.zeros_like(scores, dtype=float),
                       where=norms > 0)
    best = int(np.argmax(scores))
    return names[best], float(scores[best])
