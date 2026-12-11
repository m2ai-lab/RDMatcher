"""Exact compiled kernels for canonical neighbor prefixes.

Every kernel returns, for each query row, the first ``m`` controls in the canonical order used
by the certified expansion: ascending ``(float32 cost, control position)``. Each metric's cost
arithmetic is written once, in a tile function that computes one query's costs to a tile of
controls; every kernel (full scans, candidate lists, pair costs, dense matrices) calls it, so
all backends return identical costs:

* ``_euclidean_tile`` (Euclidean, and Mahalanobis after whitening): squared differences in four
  float64 accumulators over blocks of four features, ``s = a0 + a1 + a2 + a3``, then the
  remaining features, ``sqrt``, cast to float32. This matches SciPy cKDTree's distance
  arithmetic (checked by the conformance tests), but exactness never relies on it: the k-d tree
  only proposes candidates.
* ``_cosine_tile``: a sequential float64 dot product of unit vectors, ``min(2, max(0, 1 - s))``.
* ``_gower_tile``: float32 accumulation of ``abs(q - x) * w`` over the numeric features with
  nonzero weight, then ``(q != x) * w`` over the categorical features (``_numeric_term``,
  ``_categorical_term``), divided by the float32 total of the weights. With missing values (NaN
  numeric, ``MISSING_CODE`` categorical) only features observed in both rows count, in the
  numerator and in a per-pair float32 total; a pair with no such feature costs 1.

Tiles read controls **feature-major** (``XT[f, j]``, one row per feature): for one query the
tile runs the arithmetic for all of its controls at once, one feature at a time; each control
keeps its own accumulators, updated by the same operations in the same order as a one-control
loop, so the loop over controls vectorizes without changing a bit (no fast-math flags are used,
so nothing is reassociated or contracted). Full scans pass consecutive slices of feature-major
controls, and all queries of a call share each tile while it is in cache; candidate lists and
pair costs gather their controls' rows from a row-major copy into a feature-major tile.

Selection keeps a bounded max-heap per query on the lexicographic key and never sorts a scanned
row. Controls are always admitted in increasing position (a candidate list must be sorted),
which makes admission a single cost comparison (``_admits``).

Early abandonment is exact. Partial sums of non-negative terms never exceed the final rounded
sum (rounded addition of a non-negative term is monotone), and ``sqrt``, the float32 cast and
division by a positive constant are monotone; a Gower pair's weight total never exceeds the
total over all features. A tile is abandoned for a query only when a lower bound on the
canonical cost of every control in it is strictly greater than the heap's largest cost, so none
of them could be admitted.
"""
import numpy as np
from numba import njit

MISSING_CODE = -9   # encoded missing categorical value
_INF32 = np.float32(np.inf)
_TILE = 256         # controls per tile
_CHECK = 16         # features between abandonment checks


# Bounded selection of the m smallest (cost, position) keys.

@njit(cache=True, inline='always')
def _key_greater(c1, p1, c2, p2):
    return c1 > c2 or (c1 == c2 and p1 > p2)


@njit(cache=True)
def _sift_up(hc, hp, i):
    while i > 0:
        parent = (i - 1) >> 1
        if not _key_greater(hc[i], hp[i], hc[parent], hp[parent]):
            break
        hc[i], hc[parent] = hc[parent], hc[i]
        hp[i], hp[parent] = hp[parent], hp[i]
        i = parent


@njit(cache=True)
def _sift_down(hc, hp, size):
    i = 0
    while True:
        largest = i
        for child in (2 * i + 1, 2 * i + 2):
            if child < size and _key_greater(hc[child], hp[child], hc[largest], hp[largest]):
                largest = child
        if largest == i:
            break
        hc[i], hc[largest] = hc[largest], hc[i]
        hp[i], hp[largest] = hp[largest], hp[i]
        i = largest


@njit(cache=True, inline='always')
def _admits(hc, size, cost):
    """Whether a control enters a max-heap of capacity ``len(hc)`` holding ``size`` keys.

    Every kernel visits controls in increasing position, so a key with a cost equal to the
    heap's top is larger than it (later position) and never enters: one float comparison
    decides. This test is kept apart from ``_admit`` so the hot loop inlines only it.
    """
    return size < len(hc) or cost < hc[0]


@njit(cache=True)
def _admit(hc, hp, size, cost, pos):
    """Insert an admitted key (see ``_admits``); return the new size."""
    if size < len(hc):
        hc[size] = cost
        hp[size] = pos
        _sift_up(hc, hp, size)
        return size + 1
    hc[0] = cost
    hp[0] = pos
    _sift_down(hc, hp, size)
    return size


@njit(cache=True)
def _admit_tile(costs, positions, count, hc, hp, size):
    """Offer ``costs[:count]`` of the controls ``positions[:count]`` (increasing) to one heap."""
    for j in range(count):
        if _admits(hc, size, costs[j]):
            size = _admit(hc, hp, size, costs[j], positions[j])
    return size


@njit(cache=True)
def _emit_sorted(hc, hp, size, out_c, out_p, row):
    """Write heap entries in ascending key order into row ``row`` (pads with inf/-1)."""
    order = np.argsort(hp[:size])            # position order first ...
    c = hc[:size][order]
    p = hp[:size][order]
    order2 = np.argsort(c, kind='mergesort')  # ... then a stable cost sort
    for j in range(size):
        out_c[row, j] = c[order2[j]]
        out_p[row, j] = p[order2[j]]
    for j in range(size, out_c.shape[1]):
        out_c[row, j] = np.inf
        out_p[row, j] = -1


@njit(cache=True)
def _heaps(n_queries, n_controls, m):
    """One heap per query for the ``min(m, n_controls)`` smallest keys, and their sizes."""
    m = max(0, min(m, n_controls))
    return (np.empty((n_queries, m), dtype=np.float32), np.empty((n_queries, m), dtype=np.int32),
            np.zeros(n_queries, dtype=np.int64))


@njit(cache=True)
def _emit_all(hc, hp, sizes):
    """Every query's heap as rows in ascending key order."""
    out_c = np.empty(hc.shape, dtype=np.float32)
    out_p = np.empty(hp.shape, dtype=np.int32)
    for r in range(len(sizes)):
        _emit_sorted(hc[r], hp[r], sizes[r], out_c, out_p, r)
    return out_c, out_p


@njit(cache=True, inline='always')
def _squared_bound(limit):
    """A float64 B such that s > B implies float32(sqrt(s)) > limit (for s >= 0).

    Let w1 be the next float32 above ``limit``. float32(x) >= w1 > limit whenever x >= w1, and
    sqrt(s) >= w1 whenever s >= w1**2. B = w1**2 * (1 + 2**-50) absorbs the rounding of the
    square and of sqrt (each at most half an ulp).
    """
    if not np.isfinite(limit):
        return np.inf
    w1 = np.float64(np.nextafter(limit, _INF32))
    return w1 * w1 * (1.0 + 2.0 ** -50)


# Gathering controls into a feature-major tile.

@njit(cache=True)
def _gather_rows(X, positions, count, out):
    """``out[:, :count]`` = the rows ``positions[:count]`` of row-major ``X``, feature-major."""
    for j in range(count):
        x = X[positions[j]]
        for f in range(X.shape[1]):
            out[f, j] = x[f]


# The canonical arithmetic: one query against one tile of controls.
# Each fills ``costs[:count]`` for controls ``first .. first + count - 1`` of ``XT`` and returns
# True, or returns False (``costs`` not filled) when the tile is abandoned.

@njit(cache=True)
def _euclidean_tile(q, XT, first, count, acc, costs, bound):
    p = len(q)
    last = first + count
    a0, a1, a2, a3, s = acc[0, :count], acc[1, :count], acc[2, :count], acc[3, :count], acc[4, :count]
    a0[:] = 0.0
    a1[:] = 0.0
    a2[:] = 0.0
    a3[:] = 0.0
    blocks = p // 4
    for b in range(blocks):
        i = 4 * b
        q0, q1, q2, q3 = q[i], q[i + 1], q[i + 2], q[i + 3]
        x0, x1, x2, x3 = XT[i, first:last], XT[i + 1, first:last], XT[i + 2, first:last], XT[i + 3, first:last]
        for j in range(count):
            d0 = q0 - x0[j]
            d1 = q1 - x1[j]
            d2 = q2 - x2[j]
            d3 = q3 - x3[j]
            a0[j] += d0 * d0
            a1[j] += d1 * d1
            a2[j] += d2 * d2
            a3[j] += d3 * d3
        if bound < np.inf and (i + 4) % _CHECK == 0:
            alive = False
            for j in range(count):
                if a0[j] + a1[j] + a2[j] + a3[j] <= bound:
                    alive = True
                    break
            if not alive:
                return False
    for j in range(count):
        s[j] = a0[j] + a1[j] + a2[j] + a3[j]
    for i in range(4 * blocks, p):
        qi = q[i]
        xi = XT[i, first:last]
        for j in range(count):
            d = qi - xi[j]
            s[j] += d * d
    for j in range(count):
        costs[j] = np.float32(np.sqrt(s[j]))
    return True


@njit(cache=True)
def _cosine_tile(q, XT, first, count, acc, costs):
    last = first + count
    s = acc[0, :count]
    s[:] = 0.0
    for f in range(len(q)):
        qf = q[f]
        xf = XT[f, first:last]
        for j in range(count):
            s[j] += qf * xf[j]
    for j in range(count):
        costs[j] = np.float32(min(2.0, max(0.0, 1.0 - s[j])))
    return True


@njit(cache=True, inline='always')
def _numeric_term(q, x, w):
    return np.float32(np.abs(np.float32(q - x)) * w)


@njit(cache=True, inline='always')
def _categorical_term(q, x, w):
    return w if q != x else np.float32(np.float32(0.0) * w)


@njit(cache=True)
def _gower_tile_complete(qn, qc, XnT, XcT, wn, wc, denom, first, count, numer, costs, limit):
    last = first + count
    s = numer[:count]
    s[:] = np.float32(0.0)
    for f in range(len(qn)):
        qf = qn[f]
        w = wn[f]
        xf = XnT[f, first:last]
        for j in range(count):
            s[j] = np.float32(s[j] + _numeric_term(qf, xf[j], w))
        if limit < _INF32 and (f + 1) % _CHECK == 0:
            alive = False
            for j in range(count):
                if np.float32(s[j] / denom) <= limit:
                    alive = True
                    break
            if not alive:
                return False
    for f in range(len(qc)):
        qf = qc[f]
        w = wc[f]
        xf = XcT[f, first:last]
        for j in range(count):
            s[j] = np.float32(s[j] + _categorical_term(qf, xf[j], w))
    for j in range(count):
        costs[j] = np.float32(s[j] / denom)
    return True


@njit(cache=True)
def _gower_tile_observed(qn, qc, XnT, XcT, wn, wc, denom, first, count, numer, total, costs, limit):
    last = first + count
    s = numer[:count]
    t = total[:count]
    s[:] = np.float32(0.0)
    t[:] = np.float32(0.0)
    for f in range(len(qn)):
        qf = qn[f]
        w = wn[f]
        xf = XnT[f, first:last]
        if not np.isnan(qf):
            for j in range(count):
                if not np.isnan(xf[j]):
                    s[j] = np.float32(s[j] + _numeric_term(qf, xf[j], w))
                    t[j] = np.float32(t[j] + w)
        if limit < _INF32 and denom > 0 and (f + 1) % _CHECK == 0:
            alive = False
            for j in range(count):
                if np.float32(s[j] / denom) <= limit:
                    alive = True
                    break
            if not alive:
                return False
    for f in range(len(qc)):
        qf = qc[f]
        w = wc[f]
        xf = XcT[f, first:last]
        if qf != MISSING_CODE:
            for j in range(count):
                if xf[j] != MISSING_CODE:
                    s[j] = np.float32(s[j] + _categorical_term(qf, xf[j], w))
                    t[j] = np.float32(t[j] + w)
    for j in range(count):
        costs[j] = np.float32(1.0) if t[j] == 0 else np.float32(s[j] / t[j])
    return True


@njit(cache=True)
def _gower_tile(qn, qc, XnT, XcT, wn, wc, denom, first, count, numer, total, costs, limit, masked):
    """Gower costs. ``masked``: each pair's weight total is accumulated in ``total`` over the
    features observed in both rows (needed with missing values, or when ``denom`` is 0);
    otherwise every pair's total is ``denom`` (> 0). The two bodies add the same terms in the
    same order; the complete one skips the per-pair bookkeeping for speed."""
    if masked:
        return _gower_tile_observed(qn, qc, XnT, XcT, wn, wc, denom, first, count, numer, total, costs, limit)
    return _gower_tile_complete(qn, qc, XnT, XcT, wn, wc, denom, first, count, numer, costs, limit)


# Full scans (controls feature-major).

@njit(cache=True, nogil=True)
def euclidean_topm(Q, XT, m, abandon):
    """Canonical top-m by Euclidean cost; ``XT`` is (features, controls)."""
    n = XT.shape[1]
    hc, hp, sizes = _heaps(len(Q), n, m)
    width = hc.shape[1]
    if width:
        positions = np.arange(n).astype(np.int32)
        acc = np.empty((5, _TILE))
        costs = np.empty(_TILE, dtype=np.float32)
        bounds = np.full(len(Q), np.inf)
        for first in range(0, n, _TILE):
            count = min(_TILE, n - first)
            for r in range(len(Q)):
                if _euclidean_tile(Q[r], XT, first, count, acc, costs, bounds[r]):
                    sizes[r] = _admit_tile(costs, positions[first:], count, hc[r], hp[r], sizes[r])
                    if abandon and sizes[r] == width:
                        bounds[r] = _squared_bound(hc[r, 0])
    return _emit_all(hc, hp, sizes)


@njit(cache=True, nogil=True)
def cosine_topm(Q, XT, m):
    """Canonical top-m by cosine cost (unit vectors, unpadded); ``XT`` is (features, controls)."""
    n = XT.shape[1]
    hc, hp, sizes = _heaps(len(Q), n, m)
    if hc.shape[1]:
        positions = np.arange(n).astype(np.int32)
        acc = np.empty((1, _TILE))
        costs = np.empty(_TILE, dtype=np.float32)
        for first in range(0, n, _TILE):
            count = min(_TILE, n - first)
            for r in range(len(Q)):
                _cosine_tile(Q[r], XT, first, count, acc, costs)
                sizes[r] = _admit_tile(costs, positions[first:], count, hc[r], hp[r], sizes[r])
    return _emit_all(hc, hp, sizes)


@njit(cache=True, nogil=True)
def gower_topm(Qn, Qc, XnT, XcT, wn, wc, denom, m, abandon, masked):
    """Canonical top-m over every control by Gower cost.

    Qn: range-normalized numeric query features (float32) restricted to nonzero-weight features;
    Qc: encoded categoricals (int64) restricted likewise; XnT/XcT: the controls' numeric and
    categorical blocks feature-major, (features, controls), in control-position order; wn/wc:
    float32 weights; denom: float32 weight total.
    """
    n = XnT.shape[1]
    hc, hp, sizes = _heaps(len(Qn), n, m)
    width = hc.shape[1]
    if width:
        positions = np.arange(n).astype(np.int32)
        numer = np.empty(_TILE, dtype=np.float32)
        total = np.empty(_TILE, dtype=np.float32)
        costs = np.empty(_TILE, dtype=np.float32)
        limits = np.full(len(Qn), _INF32)
        for first in range(0, n, _TILE):
            count = min(_TILE, n - first)
            for r in range(len(Qn)):
                if _gower_tile(Qn[r], Qc[r], XnT, XcT, wn, wc, denom, first, count,
                               numer, total, costs, limits[r], masked):
                    sizes[r] = _admit_tile(costs, positions[first:], count, hc[r], hp[r], sizes[r])
                    if abandon and sizes[r] == width:
                        limits[r] = hc[r, 0]
    return _emit_all(hc, hp, sizes)


# Candidate lists, pair costs and dense matrices.

@njit(cache=True, nogil=True)
def gower_candidates_topm(Qn, Qc, Xn, Xc, wn, wc, denom, ptr, cand, m, masked):
    """Canonical top-m per query r among the controls ``cand[ptr[r]:ptr[r + 1]]`` (strictly
    increasing positions), by ``_gower_tile`` on tiles gathered from the row-major control
    blocks ``Xn`` (n, numeric) and ``Xc`` (n, categorical)."""
    hc, hp, sizes = _heaps(len(Qn), len(Xn), m)
    width = hc.shape[1]
    if width:
        tile_n = np.empty((Xn.shape[1], _TILE), dtype=np.float32)
        tile_c = np.empty((Xc.shape[1], _TILE), dtype=np.int64)
        numer = np.empty(_TILE, dtype=np.float32)
        total = np.empty(_TILE, dtype=np.float32)
        costs = np.empty(_TILE, dtype=np.float32)
        for r in range(len(Qn)):
            limit = _INF32
            for start in range(ptr[r], ptr[r + 1], _TILE):
                count = min(_TILE, ptr[r + 1] - start)
                positions = cand[start:]
                _gather_rows(Xn, positions, count, tile_n)
                _gather_rows(Xc, positions, count, tile_c)
                if _gower_tile(Qn[r], Qc[r], tile_n, tile_c, wn, wc, denom, 0, count,
                               numer, total, costs, limit, masked):
                    sizes[r] = _admit_tile(costs, positions, count, hc[r], hp[r], sizes[r])
                    if sizes[r] == width:
                        limit = hc[r, 0]
    return _emit_all(hc, hp, sizes)


@njit(cache=True, nogil=True)
def gower_costs(Qn, Qc, XnT, XcT, wn, wc, denom, masked):
    """Dense (queries, controls) float32 Gower costs."""
    n = XnT.shape[1]
    out = np.empty((len(Qn), n), dtype=np.float32)
    numer = np.empty(_TILE, dtype=np.float32)
    total = np.empty(_TILE, dtype=np.float32)
    for first in range(0, n, _TILE):
        count = min(_TILE, n - first)
        for r in range(len(Qn)):
            _gower_tile(Qn[r], Qc[r], XnT, XcT, wn, wc, denom, first, count,
                        numer, total, out[r, first:], _INF32, masked)
    return out


@njit(cache=True, nogil=True)
def euclidean_costs(Q, X, indices):
    """Euclidean cost of ``Q[r]`` and the row-major control ``X[indices[r, t]]`` for each (r, t)."""
    costs = np.empty(indices.shape, dtype=np.float32)
    tile = np.empty((X.shape[1], _TILE))
    acc = np.empty((5, _TILE))
    for r in range(indices.shape[0]):
        for start in range(0, indices.shape[1], _TILE):
            count = min(_TILE, indices.shape[1] - start)
            _gather_rows(X, indices[r, start:], count, tile)
            _euclidean_tile(Q[r], tile, 0, count, acc, costs[r, start:], np.inf)
    return costs


@njit(cache=True, nogil=True)
def cosine_costs(Q, X, indices):
    """Cosine cost of unit vectors ``Q[r]`` and the row-major control ``X[indices[r, t]]``."""
    costs = np.empty(indices.shape, dtype=np.float32)
    tile = np.empty((X.shape[1], _TILE))
    acc = np.empty((1, _TILE))
    for r in range(indices.shape[0]):
        for start in range(0, indices.shape[1], _TILE):
            count = min(_TILE, indices.shape[1] - start)
            _gather_rows(X, indices[r, start:], count, tile)
            _cosine_tile(Q[r], tile, 0, count, acc, costs[r, start:])
    return costs
