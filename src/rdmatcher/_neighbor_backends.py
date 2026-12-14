"""Neighbor backend adapters for shared prefix loading."""
import inspect
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from ._precomputed import _ordered_prefix
from ._tree_probe import tree_difficulty
from ._scan_backend import cosine_costs, cosine_topm, euclidean_costs, euclidean_topm
from .options import NeighborSearchOptions

# Factor by which the shared cache deepens a row served by an exact canonical index. Canonical
# prefixes need no tie widening, so a deep step costs one request.
CANONICAL_GROWTH = 8
# Eligible prefixes are filtered from a row's unfiltered prefix while it stays shorter than
# this fraction of the row's eligible set; beyond it the eligible set is scanned instead.
ELIGIBLE_SCAN_FRACTION = 0.5


@dataclass(frozen=True)
class PrefixContract:
    """What a neighbor model promises about the prefixes it returns, and how to load them.

    canonical
        Prefixes are ordered by (float32 cost, control position) and include every boundary tie
        resolution the caller needs; when False the caller widens boundary ties itself.
    growth
        Factor by which the shared cache grows a row's requested depth.
    reservoir_depth
        When set, one backend call computes this many entries per row (for indexes whose call
        costs about the same at any depth up to this, such as a scan, which evaluates every
        control anyway); entries beyond the requested width are held back and released only when
        requested, so the expansion sees exactly the prefixes it asked for.
    reservoir_block_rows
        With a reservoir, the number of rows one backend call computes: rows not yet computed are
        added, in row order, to a first fill so that a scan reads the controls once per block of
        rows. A row's canonical prefix does not depend on when it is computed.
    n_controls
        Size of the control pool.
    method
        Name of the retrieval method that answers (reported in the retrieval diagnostics).
    difficulty
        Tree difficulty measured when ``auto`` chose the method, else None (diagnostics only).
    row_independent
        Each query row's prefix is computed independently of the other rows in a call, without
        the model's own parallelism, so the caller may split a call across its workers.
    """

    canonical: bool
    growth: int
    n_controls: int
    method: Optional[str] = None
    difficulty: Optional[float] = None
    reservoir_depth: Optional[int] = None
    reservoir_block_rows: int = 1
    row_independent: bool = False


@runtime_checkable
class PrefixProvider(Protocol):
    def prefix_contract(self) -> PrefixContract: ...


class PrefixReservoir:
    """Per-row canonical prefixes computed once at a generous depth and released on request.

    A first fill (rows never computed, at the base depth) also computes the next rows not yet
    computed, in row order, up to ``block_rows`` rows per backend call; the expansion requests
    every row once, in row order, before it deepens any.
    """

    def __init__(self, fetch, depth, n_controls, cap=None, n_rows=0, block_rows=1):
        self._fetch = fetch
        self._depth = int(depth)
        self._n = int(n_controls)
        self._cap = cap
        self._n_rows = int(n_rows)
        self._block_rows = int(block_rows)
        self._next_row = 0
        self._rows = {}
        self.computed_rows = 0
        self.reused_rows = 0

    def _depth_for(self, count, have):
        depth = max(count, self._depth, 2 * have)
        if self._cap is not None:
            depth = max(count, min(depth, self._cap))
        return min(depth, self._n)

    def _prefetch(self, need):
        """``need`` plus rows not yet computed, in row order, up to ``block_rows`` rows."""
        extra, wanted = [], set(need)
        while len(need) + len(extra) < self._block_rows and self._next_row < self._n_rows:
            row = self._next_row
            self._next_row += 1
            if row not in self._rows and row not in wanted:
                extra.append(row)
        return need + extra

    def prefixes(self, rows, count):
        """Return (costs, positions) of exactly width ``count`` for each row (``count`` <= n_controls)."""
        rows = [int(r) for r in rows]
        need = [r for r in rows if len(self._rows.get(r, ((), ()))[1]) < count]
        if need:
            have = max((len(self._rows[r][1]) for r in need if r in self._rows), default=0)
            depth = self._depth_for(count, have)
            fetched = self._prefetch(need) if depth == self._depth_for(1, 0) else need
            costs, ids = self._fetch(np.asarray(fetched), depth)
            costs, ids = np.asarray(costs), np.asarray(ids)
            for local, r in enumerate(fetched):
                self._rows[r] = (costs[local], ids[local])
            self.computed_rows += len(fetched)
        self.reused_rows += len(rows) - len(need)
        costs = np.stack([self._rows[r][0][:count] for r in rows])
        ids = np.stack([self._rows[r][1][:count] for r in rows])
        return costs, ids


def _neighbor_order(distances, indices):
    """Stable (float32 cost, int32 control) order by one integer argsort.

    The high word maps IEEE float bits to numeric order, with one key for both signed zeros and
    one for all NaNs, as lexsort orders them; the low word orders signed control ids. Float64
    precomputed costs are ordered separately.
    """
    bits = distances.view(np.uint32)
    costs = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
    costs[distances == 0] = np.uint32(0x80000000)
    costs[np.isnan(distances)] = np.uint32(0xffffffff)
    keys = ((costs.astype(np.uint64) << 32)
            | (indices.view(np.uint32) ^ np.uint32(0x80000000)))
    return np.argsort(keys, axis=1, kind='stable')


@njit(cache=True)
def _order_ties(costs, indices):
    """Canonicalize equal-cost runs and identify rows that need reordering."""
    unordered = np.zeros(len(costs), dtype=np.bool_)
    for row in range(len(costs)):
        start = 0
        while start < costs.shape[1]:
            cost = costs[row, start]
            if np.isnan(cost) or (start and cost < costs[row, start - 1]):
                unordered[row] = True
                break
            end = start + 1
            while end < costs.shape[1] and costs[row, end] == cost:
                if cost == 0 and np.signbit(cost) != np.signbit(costs[row, end]):
                    unordered[row] = True
                    break
                end += 1
            if unordered[row]:
                break
            if end - start > 1:
                indices[row, start:end].sort()
            start = end
    return unordered


def order_prefix(costs, indices):
    """Sort owned float32/int32 arrays in place by cost and control position."""
    if costs.shape[1] > 1:
        unordered = _order_ties(costs, indices)
        if unordered.any():
            rows = costs[unordered]
            controls = indices[unordered]
            order = _neighbor_order(rows, controls)
            costs[unordered] = np.take_along_axis(rows, order, axis=1)
            indices[unordered] = np.take_along_axis(controls, order, axis=1)
    return costs, indices


class _KDTreeSearch:
    """Canonical prefixes from a k-d tree, widened across float32 rounding ties at the boundary.

    The tree only proposes candidates; their costs come from the canonical kernels
    (``euclidean_costs``, ``cosine_costs``), so prefixes do not depend on the tree's own
    arithmetic. A row is widened by a ball query whenever the tree's next distance does not
    clear the k-th canonical cost by a margin that covers any accurate evaluation of the
    distance: relative ``(p + 8) * 2**-48`` (a sum of p squares and a square root in float64
    errs by at most (p + 2) * 2**-53 relative) plus ``2**-480`` absolute (subnormal squares
    flushed to zero). Cosine uses its own bound on the dot product (``_error``).
    """

    method = 'kd_tree'
    reservoir_depth = None
    reservoir_block_rows = 1

    def __init__(self, reference, cosine, options):
        self._cosine = cosine
        self._dimensions = reference.shape[1]
        self._padded = False
        if cosine:
            # Dot-product order is Euclidean order when controls have equal norm. Lift controls
            # that normalize to a short vector (zero rows) onto the unit sphere with one extra
            # axis, along which query coordinates are zero.
            norms = np.einsum('ij,ij->i', reference, reference)
            self._error = 16 * (self._dimensions + 2) * np.finfo(np.float64).eps
            self._padded = bool(np.any(norms < 1 - self._error / 4))
            if self._padded:
                reference = np.column_stack((reference, np.sqrt(np.maximum(0, 1 - norms))))
        self._index = cKDTree(reference, leafsize=48)
        self._relative = (self._dimensions + 8) * 2.0 ** -48
        self.n_controls = self._index.n

    def query(self, queries, k, workers=1):
        if self._padded:
            queries = np.column_stack((queries, np.zeros(len(queries))))
        fetch = min(k + 1, self.n_controls)
        distances, ids = self._index.query(queries, k=fetch, workers=workers)
        distances = distances.reshape(len(queries), fetch)
        ids = ids.reshape(len(queries), fetch)
        candidates = ids[:, :k]
        costs = self._costs(queries, candidates)

        if fetch > k:
            # A control the tree ranks after k has canonical cost <= cutoff only if its value
            # before the float32 cast is at most ``upper``; ``lower`` bounds that value below for
            # every such control, and the ball of ``radius`` contains every control that reaches it.
            cutoff = costs.max(axis=1)
            upper = np.nextafter(cutoff, np.float32(np.inf), dtype=np.float32).astype(np.float64)
            if self._cosine:
                norm = np.einsum('ij,ij->i', queries, queries)
                offset = (1.0 - norm) / 2.0
                lower = distances[:, k] ** 2 / 2.0 + offset - self._error
                radius = np.sqrt(np.maximum(0, 2.0 * (upper - offset + self._error)))
            else:
                lower = distances[:, k] * (1.0 - 3.0 * self._relative) - 2.0 ** -480
                radius = upper * (1.0 + 4.0 * self._relative) + 2.0 ** -480

            # Float32 rounding can give neighbors on either side of the tree's k-th rank the
            # same cost. Collect the whole boundary tie before taking the lowest control
            # positions, so prefixes of different depths are nested.
            for row in np.flatnonzero(lower <= upper):
                point = queries[row:row + 1]
                if self._cosine and not np.any(point):
                    candidates[row] = np.arange(k)
                    costs[row] = 1.0
                    continue
                tied = np.asarray(self._index.query_ball_point(point[0], float(radius[row])),
                                  dtype=np.intp)
                values = self._costs(point, tied[None, :])[0]
                order = _ordered_prefix(values, tied, k)
                candidates[row] = tied[order]
                costs[row] = values[order]

        return order_prefix(costs, candidates.astype(np.int32))

    def _costs(self, queries, indices):
        """Canonical costs of the candidate controls ``indices`` (one row per query)."""
        kernel = cosine_costs if self._cosine else euclidean_costs
        data = self._index.data[:, :self._dimensions]
        return kernel(np.ascontiguousarray(queries[:, :self._dimensions]), data, indices)


class _ExactScanSearch:
    """Canonical prefixes from one exact compiled scan per query row (no index)."""

    method = 'exact_scan'

    def __init__(self, reference, cosine, options):
        self._columns = np.ascontiguousarray(np.asarray(reference, dtype=np.float64).T)  # feature-major
        self._cosine = cosine
        self._abandon = options.scan_early_abandon
        self.reservoir_depth = options.scan_depth
        self.reservoir_block_rows = options.scan_block_rows
        self.n_controls = self._columns.shape[1]

    def query(self, queries, k, workers=1):
        queries = np.ascontiguousarray(queries, dtype=np.float64)
        if self._cosine:
            return cosine_topm(queries, self._columns, k)
        return euclidean_topm(queries, self._columns, k, self._abandon)


_SEARCHES = {'tree': _KDTreeSearch, 'scan': _ExactScanSearch}


class IndexedNeighbors:
    """Exact canonical prefixes for metrics with a Euclidean ordering: Euclidean, cosine (ordered
    as Euclidean distance on unit vectors) and Mahalanobis (after whitening).

    ``NeighborSearchOptions.euclidean_index`` picks the search, a k-d tree or an exact scan; both
    return identical prefixes.
    """

    def __init__(self, controls, metric, neighbor_search=None):
        options = neighbor_search if neighbor_search is not None else NeighborSearchOptions.from_environment()
        self.metric = metric
        self._cosine = metric == 'cosine'
        reference = self._normalize(controls) if self._cosine else np.asarray(controls, dtype=np.float64)
        self.difficulty = None

        def difficulty():
            self.difficulty = tree_difficulty(reference)
            return self.difficulty
        self._search = _SEARCHES[options.euclidean_index(difficulty)](reference, self._cosine, options)
        self.n_controls = self._search.n_controls

    @property
    def neighbor_method(self):
        return self._search.method

    @staticmethod
    def _normalize(values):
        return normalize(np.asarray(values, dtype=np.float64), copy=True)

    def prepare_queries(self, queries):
        return self._normalize(queries) if self._cosine else np.asarray(queries)

    def query(self, queries, k, return_distance=True, *, workers=1):
        """Canonical (costs, positions) of depth ``k`` for prepared queries."""
        return self._search.query(queries, min(int(k), self.n_controls), workers)

    def kneighbors(self, queries, n_neighbors, *, workers=1):
        return self.query(self.prepare_queries(queries), n_neighbors, workers=workers)

    def prefix_contract(self):
        return PrefixContract(canonical=True, growth=CANONICAL_GROWTH, n_controls=self.n_controls,
                              method=self.neighbor_method, difficulty=self.difficulty,
                              reservoir_depth=self._search.reservoir_depth,
                              reservoir_block_rows=self._search.reservoir_block_rows, row_independent=True)


class PrefixQuery:
    """Query indexed prefixes or a complete scan result for the shared cache."""

    def __init__(self, matcher, batch_size, cap=None, map_tasks=map, workers=1):
        self.matcher = matcher
        self.model = matcher.nbrs_model
        backend = getattr(self.model, '_nn_model', None)
        if backend is None:
            backend = self.model
        self.scan = (
            getattr(backend, '_fit_method', None) == 'brute'
            or getattr(self.model, 'neighbor_backend', None) == 'cdist'
        )
        # Per-case eligibility (the propensity caliper): an indexed backend filters each row's
        # own prefix; a scanning backend scans the eligible set itself.
        self.eligible = getattr(matcher, 'ps_eligible_sets', None)
        self.scan_eligible = self.eligible is not None and self.scan
        self.cap = cap
        # Query a plain NearestNeighbors model's fitted tree directly. Subclasses that
        # transform their inputs keep their own kneighbors.
        self.tree = (getattr(self.model, '_tree', None)
                     if type(self.model) is NearestNeighbors else None)
        self.queries = matcher.X_exposed
        if isinstance(self.model, IndexedNeighbors):
            self.tree = self.model
            self.queries = self.model.prepare_queries(self.queries)
        if isinstance(self.model, PrefixProvider):
            contract = self.model.prefix_contract()
        else:   # no declared contract (sklearn, cosine brute force): caller widens ties, doubling
            contract = PrefixContract(canonical=False, growth=2, n_controls=len(matcher.X_control),
                                      method=getattr(backend, '_fit_method', None))
        self.contract = contract
        self.exact_prefix = not self.scan and contract.canonical
        self.prefix_growth = contract.growth
        self._reservoir = (PrefixReservoir(self._fetch, contract.reservoir_depth, contract.n_controls, cap,
                                           n_rows=len(self.queries), block_rows=contract.reservoir_block_rows)
                           if contract.reservoir_depth is not None and not self.scan else None)
        self.map_tasks, self.workers = map_tasks, workers
        # A fitted sklearn tree answers rows independently too.
        self.row_independent = contract.row_independent or self.tree is not None
        self.stats = dict(
            backend_calls=0, backend_row_queries=0, backend_fetched_entries=0,
            reused_prefix_rows=0, stored_pool_entries=0,
            prefix_source='stored_cap' if self.scan else 'native_prefix',
            tree_difficulty=contract.difficulty,
            neighbor_algorithm=('eligible_subset' if self.scan_eligible else
                                f'{contract.method}+eligible_filter' if self.eligible is not None
                                else contract.method),
        )
        if self.eligible is not None:
            self.filter_depth = np.zeros(len(self.queries), dtype=np.int64)
            self.stats.update(eligible_filtered_rows=0, eligible_scanned_rows=0,
                              eligible_unfiltered_entries=0)
        parameters = inspect.signature(self.model.kneighbors).parameters
        self.options = {}
        if 'batch_size' in parameters:
            self.options['batch_size'] = batch_size
        if 'n_jobs' in parameters:
            self.options['n_jobs'] = matcher.n_jobs

    def query(self, rows, count):
        if self.eligible is not None and not self.scan_eligible:
            return self._eligible_query(np.asarray(rows), int(count))
        if not self.scan:
            return self._native_query(rows, count)
        if self.cap is None:
            raise ValueError('A candidate cap is required for stored prefixes')
        # A scan evaluates every control anyway: return the full capped result once and let
        # LazyNeighbors own it, with no second pool.
        return self._native_query(rows, self.cap)

    def _native_query(self, rows, count):
        if self.scan_eligible:
            return self._subset_query(rows, count)
        if self._reservoir is not None and count < self.contract.n_controls:
            return self._reservoir_query(np.asarray(rows), int(count))
        return self._fetch(rows, count)

    def _eligible_query(self, rows, count):
        """Each row's first ``count`` eligible controls in its own neighbor order.

        A row's eligible prefix is its unfiltered prefix with ineligible controls removed, so it
        is read from an unfiltered prefix deep enough to hold ``count`` eligible controls (or all
        of them). A canonical prefix is exact as cut; otherwise the unfiltered prefix must end
        at a strictly larger cost, so that no eligible control tied with the last one is beyond
        it. A row whose unfiltered prefix would exceed ``ELIGIBLE_SCAN_FRACTION`` of its
        eligible set is answered by scanning the eligible set instead.
        """
        distances = np.full((len(rows), count), np.inf, dtype=np.float32)
        indices = np.full((len(rows), count), -1, dtype=np.int32)
        sizes = self.eligible.sizes[rows]
        wanted = np.minimum(count, sizes)
        n = self.contract.n_controls
        canonical = self.contract.canonical
        depths = np.minimum(n, np.maximum(self.filter_depth[rows], 2 * wanted))
        open_ = np.flatnonzero(wanted > 0)
        scanned = []
        while len(open_):
            still = []
            for depth in np.unique(depths[open_]):
                group = open_[depths[open_] == depth]
                depth = int(depth)
                costs, ids = self._native_query(rows[group], depth)
                costs, ids = np.array(costs, dtype=np.float32), np.array(ids, dtype=np.int32)
                if not canonical:
                    costs, ids = order_prefix(costs, ids)
                self.stats['eligible_unfiltered_entries'] += int(costs.size)
                for position, local in enumerate(group):
                    row = int(rows[local])
                    valid = ids[position] >= 0
                    keep = np.flatnonzero(self._contains(row, ids[position], valid))
                    need = int(wanted[local])
                    complete = len(keep) >= need and (
                        canonical or depth >= n or costs[position, -1] > costs[position, keep[need - 1]])
                    if complete or len(keep) == sizes[local] or depth >= n:
                        take = keep[:need]
                        distances[local, :len(take)] = costs[position, take]
                        indices[local, :len(take)] = ids[position, take]
                        self.filter_depth[row] = depth
                        self.stats['eligible_filtered_rows'] += 1
                        continue
                    deeper = min(n, 4 * depth)
                    if deeper > ELIGIBLE_SCAN_FRACTION * sizes[local]:
                        scanned.append(local)
                    else:
                        depths[local] = deeper
                        still.append(local)
            open_ = np.asarray(still, dtype=np.int64)
        if scanned:
            scanned = np.asarray(scanned)
            d, i = self._subset_query(rows[scanned], count)
            distances[scanned], indices[scanned] = d, i
            self.stats['eligible_scanned_rows'] += len(scanned)
        return distances, indices

    def _contains(self, row, ids, valid):
        found = np.zeros(len(ids), dtype=bool)
        found[valid] = self.eligible.contains(row, ids[valid])
        return found

    def _subset_query(self, rows, count):
        """Scan each row's eligible set for its first ``count`` controls."""
        owner = self.matcher
        distances = np.full((len(rows), count), np.inf, dtype=np.float32)
        indices = np.full((len(rows), count), -1, dtype=np.int32)
        for local, row in enumerate(rows):
            eligible = owner.ps_eligible_sets[row]
            k = min(count, len(eligible))
            if not k:
                continue
            self.stats['backend_calls'] += 1
            self.stats['backend_row_queries'] += 1
            self.stats['backend_fetched_entries'] += k
            query = (
                owner.X_exposed.iloc[row:row + 1]
                if hasattr(owner.X_exposed, 'iloc') else owner.X_exposed[row:row + 1]
            )
            if hasattr(self.model, 'kneighbors_subset_positions'):
                d, ids = self.model.kneighbors_subset_positions(query, eligible, k=k)
            else:
                reference = (
                    owner.X_control.iloc[eligible]
                    if hasattr(owner.X_control, 'iloc') else owner.X_control[eligible]
                )
                d, local_ids = self.model.kneighbors_subset(query, reference, k=k, **self.options)
                ids = eligible[local_ids]
            k = d.shape[1]
            distances[local, :k] = d[0]
            indices[local, :k] = ids[0]
        return (distances, indices)

    def _reservoir_query(self, rows, count):
        """Exactly the requested canonical prefixes, served from the reservoir. A tie group that
        straddles the candidate cap is cut canonically, at the lowest control positions."""
        costs, ids = self._reservoir.prefixes(rows, count)
        self.stats['scan_rows'] = self._reservoir.computed_rows
        self.stats['reservoir_reused_rows'] = self._reservoir.reused_rows
        return costs, ids

    def _fetch(self, rows, count):
        self.stats['backend_calls'] += 1
        self.stats['backend_row_queries'] += len(rows)
        self.stats['backend_fetched_entries'] += len(rows) * count
        if not self.row_independent or self.workers == 1 or len(rows) == 1:
            return self._answer(rows, count)
        blocks = np.array_split(np.asarray(rows), min(self.workers, len(rows)))
        parts = list(self.map_tasks(lambda block: self._answer(block, count), blocks))
        return tuple(np.concatenate(values, axis=0) for values in zip(*parts))

    def _answer(self, rows, count):
        query = self.queries.iloc[rows] if hasattr(self.queries, 'iloc') else self.queries[rows]
        if self.tree is not None:
            return self.tree.query(np.asarray(query), k=count, return_distance=True)
        return self.model.kneighbors(query, n_neighbors=count, **self.options)
