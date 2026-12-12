"""Exact canonical Gower prefixes.

Both indexes answer the same request, the first ``k`` controls in ascending ``(float32 cost,
control position)`` order, with the Gower arithmetic of ``_scan_backend._gower_tile``:

* ``GowerScanIndex``: one compiled scan over every control (``_scan_backend.gower_topm``).
  Serves any data, including missing values.
* ``GowerPatternTreeIndex``: one L1 k-d tree per categorical pattern supplies a candidate set
  that provably contains the canonical prefix, then the same arithmetic ranks the candidates.
  Patterns are visited in increasing categorical lower bound and skipped once that bound
  exceeds an upper bound on the k-th cost. Requires complete controls; query rows with a
  missing value are scanned.

``GowerKNN`` builds one of them at fit (``build_gower_index``); the choice follows
``NeighborSearchOptions.gower_index`` and affects speed only. Requests restricted to a subset
of controls (``among``) are answered by the candidate kernel in either index.
"""
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from ._scan_backend import MISSING_CODE, gower_candidates_topm, gower_costs, gower_topm
from ._tree_probe import tree_difficulty


def unique_rows(codes):
    """``np.unique(codes, axis=0, return_inverse=True, return_counts=True)`` for a 2-D integer
    array, by one lexicographic sort of the columns instead of a sort of row records."""
    if codes.shape[0] == 0 or codes.shape[1] == 0:
        return np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    order = np.lexsort(codes.T[::-1])
    ordered = codes[order]
    starts = np.r_[True, (ordered[1:] != ordered[:-1]).any(axis=1)]
    inverse = np.empty(len(codes), dtype=np.intp)
    inverse[order] = np.cumsum(starts) - 1
    first = np.flatnonzero(starts)
    return ordered[first], inverse, np.diff(np.r_[first, len(codes)])


def _float32_total(weights):
    """Sum in float32, in feature order (numeric, then categorical), as the kernels' totals."""
    total = np.float32(0.0)
    for weight in weights:
        total = np.float32(total + weight)
    return total


@dataclass(frozen=True)
class GowerArrays:
    """Gower inputs restricted to the features with nonzero weight.

    Controls are stored feature-major, (features, n), in control-position order, for full scans:
    numeric features range-normalized float32 with NaN where missing, categorical features int64
    codes with ``MISSING_CODE`` where missing. Candidate lists read the row-major copy
    ``rows``, made on first use.
    """

    numeric: np.ndarray               # (pn, n) float32
    categorical: np.ndarray           # (pc, n) int64
    numeric_weights: np.ndarray       # (pn,) float32
    categorical_weights: np.ndarray   # (pc,) float32
    denominator: np.float32           # float32 total of the retained weights
    numeric_columns: np.ndarray       # retained positions within the numeric block
    categorical_columns: np.ndarray   # retained positions within the categorical block
    complete: bool                    # no control has a missing retained value

    @classmethod
    def from_rows(cls, numeric, categorical, numeric_weights, categorical_weights):
        """Arrays for row-major numeric (n, all numeric) and categorical (n, all categorical)
        blocks with per-feature weights; features with zero weight are dropped."""
        w_num = np.asarray(numeric_weights, dtype=np.float32)
        w_cat = np.asarray(categorical_weights, dtype=np.float32)
        num_cols, cat_cols = np.flatnonzero(w_num != 0), np.flatnonzero(w_cat != 0)
        arrays = cls(numeric=np.zeros((0, 0), np.float32), categorical=np.zeros((0, 0), np.int64),
                     numeric_weights=np.ascontiguousarray(w_num[num_cols]),
                     categorical_weights=np.ascontiguousarray(w_cat[cat_cols]),
                     denominator=_float32_total(np.concatenate((w_num[num_cols], w_cat[cat_cols]))),
                     numeric_columns=num_cols, categorical_columns=cat_cols, complete=True)
        return arrays.with_controls(numeric, categorical)

    def with_controls(self, numeric, categorical):
        """These weights with other controls, given as full row-major blocks."""
        numeric, categorical = self.queries(numeric, categorical)
        return replace(self, numeric=np.ascontiguousarray(numeric.T),
                       categorical=np.ascontiguousarray(categorical.T),
                       complete=not (np.isnan(numeric).any() or (categorical == MISSING_CODE).any()))

    def queries(self, numeric, categorical):
        """Restrict row-major numeric and categorical query blocks to the retained features."""
        return (np.ascontiguousarray(np.asarray(numeric)[:, self.numeric_columns], dtype=np.float32),
                np.ascontiguousarray(np.asarray(categorical)[:, self.categorical_columns], dtype=np.int64))

    @property
    def n_controls(self):
        return self.numeric.shape[1]

    @staticmethod
    def missing_rows(numeric, categorical):
        """Query rows with a missing retained value."""
        return np.isnan(numeric).any(axis=1) | (categorical == MISSING_CODE).any(axis=1)

    def masked(self, numeric, categorical):
        """Whether the kernels must total each pair's observed weights for these queries:
        with missing values, or with no weighted feature (every cost is then 1)."""
        return (not self.complete or not self.denominator > 0
                or bool(self.missing_rows(numeric, categorical).any()))

    @cached_property
    def rows(self):
        """Row-major (numeric, categorical) control blocks for candidate lists."""
        return np.ascontiguousarray(self.numeric.T), np.ascontiguousarray(self.categorical.T)

    def weighted_numeric(self):
        """Weighted numeric features (float64, row-major): the space of the per-pattern trees."""
        return self.numeric.T.astype(np.float64) * self.numeric_weights.astype(np.float64)

    def weights(self):
        return self.numeric_weights, self.categorical_weights, self.denominator

    def kernel_inputs(self):
        return (self.numeric, self.categorical, *self.weights())

    def costs(self, numeric, categorical):
        """Dense (queries, controls) costs for restricted query blocks."""
        return gower_costs(numeric, categorical, *self.kernel_inputs(), self.masked(numeric, categorical))


def distinct_positions(positions):
    """Sorted distinct control positions. Eligible sets usually arrive sorted and distinct
    already; one linear check avoids sorting them again for every query."""
    positions = np.asarray(positions, dtype=np.int32)
    if positions.size > 1 and not np.all(positions[1:] > positions[:-1]):
        positions = np.unique(positions)
    return positions


class _GowerIndex:
    """Shared scan, subset ranking and reservoir settings of the exact Gower indexes."""

    method = None
    difficulty = None

    def __init__(self, arrays: GowerArrays, options):
        self.arrays = arrays
        self._abandon = options.scan_early_abandon
        # A call costs about the same at any depth up to a scan's worth, so one call computes
        # ``scan_depth`` entries per row and the reservoir releases them on request.
        self.reservoir_depth = options.scan_depth
        self.reservoir_block_rows = options.scan_block_rows
        self.stats = dict(rows=0, scanned_rows=0, candidates=0)

    def scan(self, numeric, categorical, k):
        self.stats['scanned_rows'] += len(numeric)
        return gower_topm(numeric, categorical, *self.arrays.kernel_inputs(), k, self._abandon,
                          self.arrays.masked(numeric, categorical))

    def rank(self, numeric, categorical, pointer, candidates, k):
        """Canonical top-k per row among ``candidates[pointer[r]:pointer[r + 1]]`` (increasing)."""
        self.stats['candidates'] += int(len(candidates))
        return gower_candidates_topm(numeric, categorical, *self.arrays.rows, *self.arrays.weights(),
                                     pointer, candidates, k, self.arrays.masked(numeric, categorical))

    def among(self, numeric, categorical, positions, k):
        """Canonical top-k of each row among the control ``positions``."""
        positions = distinct_positions(positions)
        pointer = np.arange(len(numeric) + 1, dtype=np.int64) * len(positions)
        self.stats['rows'] += len(numeric)
        return self.rank(numeric, categorical, pointer, np.tile(positions, len(numeric)), k)


class GowerScanIndex(_GowerIndex):
    """Canonical prefixes from one exact compiled scan over the controls per call."""

    method = 'gower_scan'

    def topm(self, numeric, categorical, k):
        self.stats['rows'] += len(numeric)
        return self.scan(numeric, categorical, k)


class GowerPatternTreeIndex(_GowerIndex):
    """Canonical prefixes from one weighted-L1 k-d tree per categorical pattern (complete
    controls).

    **Within a pattern.** Within pattern g the float32 numerator of every control differs from
    the exact real value R = D + Cat_g (D the weighted L1 numeric distance, computed by the tree
    in float64 from the same float32 inputs; Cat_g the categorical mismatch weight of g) by at
    most gamma*S, gamma = (p + 8) * 2**-24, S = sum_f w_f (|q_f| + max|x_f|) + sum w_cat,
    including the final division. If c is the k-th smallest canonical cost in g, every control
    with cost <= c has D <= D_k + 2*gamma*S, where D_k is the tree's k-th smallest D. A ball of
    that radius therefore contains every control that can enter the canonical prefix; the
    candidates are then ranked with the canonical arithmetic.

    **Across patterns.** A control's canonical cost is at least ``lower_g``: the float32
    categorical sum alone, accumulated in the canonical order and divided by the denominator
    (the numeric terms are non-negative and rounded addition and division are monotone). Each
    visited pattern contributes upper bounds (D + Cat_g + 2*gamma*S) / denominator, inflated by
    2**-20, on the costs of its k nearest controls; the k-th smallest of those over the visited
    patterns, U, bounds the k-th canonical cost c_k from above. Patterns are visited in
    increasing ``lower_g`` and skipped once ``lower_g > U``: none of their controls can cost
    <= c_k. In a visited pattern only controls with D <= U * denominator - Cat_g + gamma*S can
    cost <= c_k, so the ball radius is the smaller of that and the within-pattern radius.

    The bounds assume both rows are complete; a query row with a missing value is scanned.
    """

    method = 'gower_pattern_tree'

    def __init__(self, arrays: GowerArrays, options):
        if not arrays.complete:
            raise ValueError('the pattern tree requires complete controls')
        super().__init__(arrays, options)
        self.stats.update(pattern_visits=0, patterns_skipped=0)

    @cached_property
    def _patterns(self):
        """Per categorical pattern: positions, L1 tree, sum of per-feature max |scaled x|, and the
        pattern signatures (G, pc)."""
        a = self.arrays
        if a.categorical.shape[0]:
            signatures, labels, _ = unique_rows(a.categorical.T)
        else:
            signatures, labels = np.zeros((1, 0), np.int64), np.zeros(a.n_controls, dtype=np.intp)
        scaled = a.weighted_numeric()
        order = np.argsort(labels, kind='stable')
        bounds = np.searchsorted(labels[order], np.arange(len(signatures) + 1))
        patterns = []
        for label in range(len(signatures) if a.n_controls else 0):
            positions = order[bounds[label]:bounds[label + 1]].astype(np.int32)
            patterns.append((positions, cKDTree(scaled[positions], leafsize=32),
                             float(np.abs(scaled[positions]).max(axis=0).sum()) if scaled.shape[1] else 0.0))
        return patterns, signatures

    def _categorical_bounds(self, categorical, signatures):
        """(rows, G) float32 lower bounds ``lower_g`` and float64 exact mismatch weights Cat_g."""
        a = self.arrays
        lower = np.zeros((len(categorical), len(signatures)), dtype=np.float32)
        exact = np.zeros(lower.shape, dtype=np.float64)
        for feature, weight in enumerate(a.categorical_weights):
            mismatch = categorical[:, feature, None] != signatures[None, :, feature]
            lower = (lower + np.where(mismatch, weight, np.float32(0) * weight)).astype(np.float32)
            exact += mismatch * float(weight)
        return (lower / a.denominator).astype(np.float32), exact

    def _candidates(self, numeric, categorical, k):
        """Per-row candidate positions (strictly increasing) and their CSR row pointer."""
        a = self.arrays
        patterns, signatures = self._patterns
        n_rows = len(numeric)
        scaled = numeric.astype(np.float64) * a.numeric_weights.astype(np.float64)
        gamma = (a.numeric.shape[0] + a.categorical.shape[0] + 8) * 2.0 ** -24
        denominator = float(a.denominator)
        base = np.abs(scaled).sum(axis=1) + float(a.categorical_weights.astype(np.float64).sum())
        lower, mismatch = self._categorical_bounds(categorical, signatures)
        visit = np.argsort(lower, axis=1, kind='stable')
        best = np.full((n_rows, k), np.inf)           # k smallest cost upper bounds per row
        live = np.ones(n_rows, dtype=bool)
        parts = [[] for _ in range(n_rows)]
        everyone = np.arange(n_rows)
        for step in range(len(patterns)):
            label = visit[:, step]
            live &= lower[everyone, label] <= best[:, k - 1]
            if not live.any():
                self.stats['patterns_skipped'] += int(n_rows * (len(patterns) - step))
                break
            self.stats['patterns_skipped'] += int(n_rows - live.sum())
            for g in np.unique(label[live]):
                rows = np.flatnonzero(live & (label == g))
                positions, tree, max_abs = patterns[g]
                self.stats['pattern_visits'] += len(rows)
                category = mismatch[rows, g]
                slack = 2.0 * gamma * (base[rows] + max_abs)
                depth = min(k, len(positions))
                nearest = tree.query(scaled[rows], k=depth, p=1)[0].reshape(len(rows), depth)
                upper = (nearest + (category + slack)[:, None]) / denominator * (1.0 + 2.0 ** -20)
                best[rows] = np.sort(np.concatenate((best[rows], upper), axis=1), axis=1)[:, :k]
                if depth == len(positions):
                    for row in rows:
                        parts[row].append(positions)
                    continue
                reach = np.maximum(0.0, best[rows, k - 1] * denominator - category)
                radius = np.minimum(nearest[:, -1], reach) + slack + 1e-12 * (base[rows] + max_abs)
                inside = tree.query_ball_point(scaled[rows], radius, p=1)
                for row, local in zip(rows, inside):
                    parts[row].append(positions[np.asarray(local, dtype=np.intp)])
        candidates = [np.sort(np.concatenate(part)) if part else np.zeros(0, np.int32) for part in parts]
        pointer = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum([len(c) for c in candidates], out=pointer[1:])
        flat = np.concatenate(candidates).astype(np.int32) if candidates else np.zeros(0, np.int32)
        return pointer, flat

    def topm(self, numeric, categorical, k):
        self.stats['rows'] += len(numeric)
        costs = np.full((len(numeric), k), np.inf, dtype=np.float32)
        ids = np.full((len(numeric), k), -1, dtype=np.int32)
        if k == 0 or len(numeric) == 0:
            return costs, ids
        missing = self.arrays.missing_rows(numeric, categorical)
        for rows, answer in ((~missing, self._answer), (missing, self.scan)):
            if rows.any():
                costs[rows], ids[rows] = answer(numeric[rows], categorical[rows], k)
        return costs, ids

    def _answer(self, numeric, categorical, k):
        return self.rank(numeric, categorical, *self._candidates(numeric, categorical, k), k)


_INDEXES = {'scan': GowerScanIndex, 'tree': GowerPatternTreeIndex}


def build_gower_index(arrays: GowerArrays, options):
    """The exact index ``options`` selects for the fitted controls ``arrays``."""
    measured = []

    def difficulty():
        measured.append(tree_difficulty(arrays.weighted_numeric(), metric='manhattan'))
        return measured[-1]

    def pattern_size():
        return arrays.n_controls / max(1, len(unique_rows(arrays.categorical.T)[0]))
    kind = options.gower_index(arrays.numeric.shape[0], complete=arrays.complete,
                               has_categorical=arrays.categorical.shape[0] > 0,
                               pattern_size=pattern_size, difficulty=difficulty)
    built = _INDEXES[kind](arrays, options)
    built.difficulty = measured[-1] if measured else None
    return built
