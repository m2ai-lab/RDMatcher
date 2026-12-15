"""Demand-loaded, distance-ordered neighbors for candidate reduction."""
from time import perf_counter

import numpy as np
from numba import njit
from numba.typed import List


@njit(cache=True)
def _empty_rows(count, empty):
    rows = List()
    for _ in range(count):
        rows.append(empty)
    return rows


@njit(cache=True)
def _row(rows, row):
    return rows[row]


@njit(cache=True)
def _replace_rows(buffer, rows, values):
    delta = 0
    for offset, row in enumerate(rows):
        value = values[offset].copy()
        delta += value.nbytes - buffer[row].nbytes
        buffer[row] = value
    return delta


@njit(cache=True)
def _matches_prefix(buffer, rows, values):
    for offset, row in enumerate(rows):
        old = buffer[row]
        if len(old) > values.shape[1]:
            return False
        for rank in range(len(old)):
            if old[rank] != values[offset, rank]:
                return False
    return True


_PAIR_TABLE_MIN = 8
_HOLDER_MIN = 4
_POOL_MIN = 1 << 16
# A case with more competitors than one per this many cases also gets a bit-set of its
# saturated competitors, at most twice the size of its competitor table.
_BITSET_DENSITY = 128


@njit(cache=True)
def _mix(value):
    mixed = np.uint64(value) * np.uint64(0x9E3779B97F4A7C15)
    return mixed ^ (mixed >> np.uint64(31))


@njit(cache=True)
def _reserve(pool, top, need):
    """The pool, or a larger copy of it if `need` entries from `top` do not fit."""
    if top + need > len(pool):
        grown = np.empty(max(2 * len(pool), top + need), dtype=pool.dtype)
        grown[:top] = pool[:top]
        return grown
    return pool


@njit(cache=True)
def _slot(pool, start, size, other, shift):
    """Probe a case's competitor table: the entry for `other`, or the empty slot for it."""
    mask = size - 1
    slot = np.int64(_mix(other) & np.uint64(mask))
    while True:
        entry = np.int64(pool[start + slot])
        if entry == -1 or (entry >> shift) == other:
            return start + slot
        slot = (slot + 1) & mask


@njit(cache=True)
def _room(case, extra, pool, tables, state, shift):
    """Grow a case's table, at most half full, so that `extra` more competitors fit;
    returns the pair pool, grown if needed. tables[3 * case + j]: start, size, used."""
    need = 2 * (tables[3 * case + 2] + extra)
    if need <= tables[3 * case + 1]:
        return pool
    size = max(_PAIR_TABLE_MIN, 2 * tables[3 * case + 1])
    while size < need:
        size *= 2
    top = state[9]
    pool = _reserve(pool, top, size)
    pool[top:top + size] = -1
    old = tables[3 * case]
    for offset in range(tables[3 * case + 1]):
        entry = np.int64(pool[old + offset])
        if entry != -1:
            pool[_slot(pool, top, size, entry >> shift, shift)] = entry
    tables[3 * case] = top
    tables[3 * case + 1] = size
    state[9] = top + size
    return pool


@njit(cache=True)
def _mark(case, other, flags, bit_start):
    start = bit_start[case]
    if start >= 0:
        flags[start + (other >> 6)] |= np.int64(1) << (other & 63)


@njit(cache=True)
def _promote(case, pool, tables, flags, bit_start, state, shift, ratio, words, limit):
    """Give a case with more than `limit` competitors a bit-set of its saturated pairs;
    returns the bit pool, grown if needed."""
    if bit_start[case] >= 0 or tables[3 * case + 2] <= limit:
        return flags
    top = state[11]
    flags = _reserve(flags, top, words)
    flags[top:top + words] = 0
    bit_start[case] = top
    state[11] = top + words
    low_bits = (np.int64(1) << shift) - 1
    start = tables[3 * case]
    for offset in range(tables[3 * case + 1]):
        entry = np.int64(pool[start + offset])
        if entry != -1 and (entry & low_bits) >= ratio:
            _mark(case, entry >> shift, flags, bit_start)
    return flags


@njit(cache=True)
def _add_holder(control, row, pool, holder_meta, state):
    """Append a holder to a control's list; returns the holder pool, grown if needed.
    holder_meta[3 * control + j]: start, count, size of the control's holder list."""
    count = holder_meta[3 * control + 1]
    if count == holder_meta[3 * control + 2]:
        size = max(_HOLDER_MIN, 2 * count)
        top = state[10]
        pool = _reserve(pool, top, size)
        start = holder_meta[3 * control]
        pool[top:top + count] = pool[start:start + count]
        holder_meta[3 * control] = top
        holder_meta[3 * control + 2] = size
        state[10] = top + size
    pool[holder_meta[3 * control] + count] = row
    holder_meta[3 * control + 1] = count + 1
    return pool


@njit(cache=True)
def _certified(row, terminal, horizons, safe, edges, competitors, ratio, cap, competition):
    """Conditions (a)-(d): exhausted list, cap, k private controls, competition bound."""
    return (terminal[row] or horizons[row] >= cap or safe[row] >= ratio
            or (competition and edges[row] - competitors[row] >= ratio))


@njit(cache=True)
def _requeue(row, queue, pending, state):
    queue[state[1]] = row
    state[1] = (state[1] + 1) % len(queue)
    pending[row] = True
    state[2] += 1


@njit(cache=True)
def _advance(indices, distances, loaded, horizons, usage, owners, safe, edges, competitors,
             holders, holder_meta, pairs, tables, bits, bit_start, words, limit, shift, queue,
             pending, waiting, state, ratio, cap, threshold, retrieval_limit, terminal,
             competition):
    """Algorithm 1: take a case from the queue, stop it if certified, else append controls
    and return it to the queue; a case whose certificate a new edge breaks is requeued.

    Each case keeps its own competitor table (other case -> shared controls, saturating at
    ``ratio``) and each control a contiguous list of its holders, so an append reads the
    holders in order and probes only the appending case's table; the other case's table is
    touched only when a pair's count changes. A case with many competitors also keeps a
    bit-set of its saturated pairs, which an append tests before probing the table. A visit
    appends as many controls as can be added before any condition could hold: one control
    raises the private count and the length minus the competition by at most one each. The
    retained graph is the same for every visiting order and batch size: other cases' growth
    can only make a case harder to certify, so every fair order reaches the same smallest
    certified graph. For the same reason a case whose next control is not loaded yet is set
    aside in ``waiting`` (it stays pending) while the others continue; the call returns -2 once
    only waiting cases remain, so they are loaded together, or -1 when every case is certified,
    with the holder, pair and bit pools, which grow during the call.
    state: head, tail, size, visits, appended, pairs, saturated skips, pair probes, requeues,
    pair top, holder top, bit top, waiting.
    """
    count = len(queue)
    low_bits = (np.int64(1) << shift) - 1
    while state[2]:
        row = queue[state[0]]
        if _certified(row, terminal, horizons, safe, edges, competitors, ratio, cap, competition):
            state[0] = (state[0] + 1) % count
            state[2] -= 1
            state[3] += 1
            pending[row] = False
            continue
        # Each control raises the private count and the length minus the competition by at
        # most one, so this many controls can be appended before any condition could hold.
        steps = min(ratio - safe[row], cap - horizons[row])
        if competition:
            steps = min(steps, ratio - (edges[row] - competitors[row]))
        steps = max(steps, 1)
        taken = 0
        while taken < steps:
            position = horizons[row]
            if position == loaded[row]:
                break
            control = indices[row][position]
            cost = distances[row][position]
            if control < 0 or not np.isfinite(cost) or cost > retrieval_limit:
                terminal[row] = True
                break
            if taken == 0:
                state[0] = (state[0] + 1) % count
                state[2] -= 1
                state[3] += 1
                pending[row] = False
            taken += 1
            horizons[row] = position + 1
            if cost > threshold:
                continue
            state[4] += 1
            edges[row] += 1
            degree = usage[control]
            prior = owners[control] if degree == 1 else -1
            if degree == 0:
                owners[control] = row
                safe[row] += 1
            elif degree == 1:
                safe[prior] -= 1
                owners[control] = -1
            usage[control] = degree + 1
            if competition:
                start = holder_meta[3 * control]
                pairs = _room(row, degree, pairs, tables, state, shift)
                state[7] += degree
                for offset in range(degree):
                    other = np.int64(holders[start + offset])
                    changed = False
                    mine_bits = bit_start[row]
                    if mine_bits >= 0 and (bits[mine_bits + (other >> 6)] >> (other & 63)) & 1:
                        state[6] += 1
                    else:
                        mine = _slot(pairs, tables[3 * row], tables[3 * row + 1], other, shift)
                        entry = np.int64(pairs[mine])
                        if entry == -1:
                            pairs[mine] = (other << shift) | 1
                            tables[3 * row + 2] += 1
                            pairs = _room(other, 1, pairs, tables, state, shift)
                            pairs[_slot(pairs, tables[3 * other], tables[3 * other + 1], row,
                                        shift)] = (np.int64(row) << shift) | 1
                            tables[3 * other + 2] += 1
                            state[5] += 1
                            changed = True
                            saturated = ratio == 1
                        elif (entry & low_bits) < ratio:
                            pairs[mine] = entry + 1
                            pairs[_slot(pairs, tables[3 * other], tables[3 * other + 1], row,
                                        shift)] += 1
                            changed = True
                            saturated = (entry & low_bits) + 1 == ratio
                        else:
                            saturated = False   # already marked, or the case has no bit-set
                        if changed:
                            competitors[row] += 1
                            competitors[other] += 1
                            if saturated:
                                _mark(row, other, bits, bit_start)
                                _mark(other, row, bits, bit_start)
                            bits = _promote(row, pairs, tables, bits, bit_start, state, shift,
                                            ratio, words, limit)
                            bits = _promote(other, pairs, tables, bits, bit_start, state, shift,
                                            ratio, words, limit)
                    if (changed or other == prior) and not pending[other] and not _certified(
                            other, terminal, horizons, safe, edges, competitors, ratio, cap,
                            competition):
                        _requeue(other, queue, pending, state)
                        state[8] += 1
                holders = _add_holder(control, row, holders, holder_meta, state)
            elif prior >= 0 and not pending[prior] and not _certified(
                    prior, terminal, horizons, safe, edges, competitors, ratio, cap, competition):
                _requeue(prior, queue, pending, state)
                state[8] += 1
        if taken == 0:
            if terminal[row]:
                continue  # certified by (a); removed on the next pass
            state[0] = (state[0] + 1) % count
            state[2] -= 1
            waiting[state[12]] = row
            state[12] += 1
            continue
        _requeue(row, queue, pending, state)
    return (-2 if state[12] else -1), holders, pairs, bits


def candidate_masks(indices, distances, usage, threshold, safe_matches, fuzzy_limit=None):
    """Classify an active prefix, stopping at its rth safe or first rejected edge."""
    # Compare in float64 so float32 costs are not tested against a threshold
    # rounded to float32.
    costs = distances.astype(np.float64, copy=False)
    eligible = (indices >= 0) & np.isfinite(costs) & (costs <= threshold)
    fuzzy = np.zeros(len(indices), dtype=bool)
    if fuzzy_limit is not None:
        fuzzy = ~eligible & (costs <= fuzzy_limit)
    rejected = np.flatnonzero(~(eligible | fuzzy))
    stop = int(rejected[0]) if len(rejected) else len(indices)
    safe = np.zeros(len(indices), dtype=bool)
    positions = np.flatnonzero(eligible[:stop])
    safe[positions] = usage[indices[positions]] == 1
    safe_positions = np.flatnonzero(safe)
    if len(safe_positions) and len(safe_positions) >= safe_matches:
        target = max(1, int(np.ceil(safe_matches)))
        stop = min(stop, int(safe_positions[target-1]) + 1)
    safe[stop:] = False
    eligible[stop:] = False
    fuzzy[stop:] = False
    return safe, eligible & ~safe, fuzzy


def candidate_values(indices, distances, mask):
    """Borrow a complete selected prefix; allocate only for a filtered subset."""
    if np.all(mask):
        return indices, distances
    return indices[mask], distances[mask]


class NeighborRows:
    """Variable-length rows with the indexing used by horizon expansion.

    Rows are read through compiled functions: indexing a typed list from Python compiles
    its accessors again in every process.
    """

    def __init__(self, count, dtype):
        self.dtype = np.dtype(dtype)
        self.count = count
        self.rows = _empty_rows(count, np.empty(0, dtype=dtype))
        self.nbytes = 0

    def matches_prefix(self, rows, values):
        return _matches_prefix(self.rows, np.asarray(rows), values)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return _row(self.rows, int(key))
        rows, columns = key
        rows = np.arange(self.count)[rows] if isinstance(rows, slice) else np.asarray(rows)
        rows = np.atleast_1d(rows)
        columns = np.broadcast_to(columns, rows.shape)
        return np.asarray([_row(self.rows, int(r))[int(c)] for r, c in zip(rows, columns)], dtype=self.dtype)

    def __setitem__(self, key, values):
        if isinstance(key, tuple):
            rows, prefix = key
            if not isinstance(prefix, slice) or prefix.start is not None or prefix.step is not None:
                raise IndexError('Neighbor rows support prefix assignment only')
        else:
            rows = key
        values = np.asarray(values, dtype=self.dtype)
        self.nbytes += _replace_rows(self.rows, np.atleast_1d(rows), values)

class LazyNeighbors:
    """Fetch ordered neighbor prefixes within the configured cap."""

    def __init__(self, matcher, cap, batch_size):
        self.matcher = matcher
        self.cap = cap
        self.batch_size = batch_size
        count = len(matcher.X_exposed)
        self.distances = NeighborRows(count, getattr(matcher, "distance_dtype", np.float32))
        self.indices = NeighborRows(count, np.int32)
        self.loaded = np.zeros(count, dtype=np.int32)
        self.stats = dict(
            mode='lazy', buffer_scheme='ragged', retrieval_calls=0,
            fetched_neighbor_entries=0, stored_neighbor_entries=0,
            max_loaded_neighbors=0, boundary_tie_full_cap_rows=0,
        )
        self.ensure(np.arange(count), np.ones(count, dtype=np.int32))

    def _retrieve(self, rows, count):
        raise NotImplementedError

    def _store(self, rows, distances, indices):
        start = perf_counter()
        if (not self.indices.matches_prefix(rows, indices)
                or not self.distances.matches_prefix(rows, distances)):
            raise CandidatePrefixChanged('Neighbor ordering changed during expansion')
        checked = perf_counter()
        self.stats['prefix_comparison_sec'] = self.stats.get('prefix_comparison_sec', 0.) + checked - start
        self.distances[rows] = distances
        self.indices[rows] = indices
        self.loaded[rows] = distances.shape[1]
        self.stats['prefix_copy_sec'] = self.stats.get('prefix_copy_sec', 0.) + perf_counter() - checked
        self.stats['prefix_copied_bytes'] = self.stats.get('prefix_copied_bytes', 0) + distances.nbytes + indices.nbytes

    def expand(self, ratio, threshold, *, fuzzy_limit=None, competition=False):
        """Activate ordered prefixes until every case satisfies a stopping condition.

        Cases are processed as in Algorithm 1: a case taken from the queue that is not certified
        gains controls and returns to the back of the queue. With ``competition`` the bound (d)
        is tracked exactly as edges are added; otherwise only (a)-(c) stop a case.
        """
        count = len(self.loaded)
        cap = self.cap
        controls = len(self.matcher.X_control)
        retrieval_limit = threshold if fuzzy_limit is None else max(threshold, fuzzy_limit)
        shift = max(1, int(ratio).bit_length())
        horizons = np.zeros(count, dtype=np.int32)
        terminal = np.zeros(count, dtype=np.bool_)
        usage = np.zeros(controls, dtype=np.int32)
        owners = np.full(controls, -1, dtype=np.int32)
        safe = np.zeros(count, dtype=np.int32)
        edges = np.zeros(count, dtype=np.int32)
        competitors = np.zeros(count, dtype=np.int32)
        pool = _POOL_MIN if competition else 0
        holders = np.empty(pool, dtype=np.int32)
        holder_meta = np.zeros(3 * controls if competition else 0, dtype=np.int64)
        # A table entry packs the other case and the shared count; 32 bits when they fit.
        entry_type = np.int32 if (count << shift) < np.iinfo(np.int32).max else np.int64
        pairs = np.full(pool, -1, dtype=entry_type)
        tables = np.zeros(3 * count if competition else 0, dtype=np.int64)
        bits = np.zeros(pool, dtype=np.int64)
        bit_start = np.full(count if competition else 0, -1, dtype=np.int64)
        words = (count + 63) // 64
        limit = max(_PAIR_TABLE_MIN, count // _BITSET_DENSITY)
        queue = np.arange(count, dtype=np.int32)
        pending = np.ones(count, dtype=np.bool_)
        waiting = np.empty(count, dtype=np.int32)
        # head, tail, size, visits, appended, pairs, saturated skips, pair probes, requeues,
        # pair top, holder top, bit top, waiting
        state = np.zeros(13, dtype=np.int64)
        state[2] = count
        threshold = np.float64(threshold)
        retrieval_limit = np.float64(retrieval_limit)
        rounds = 0
        while True:
            status, holders, pairs, bits = _advance(
                self.indices.rows, self.distances.rows, self.loaded, horizons, usage, owners,
                safe, edges, competitors, holders, holder_meta, pairs, tables, bits, bit_start,
                words, limit, shift, queue, pending, waiting, state, ratio, cap, threshold,
                retrieval_limit, terminal, competition)
            if status == -1:
                break
            # Only cases at the end of their loaded prefix remain: load them in one request
            # and return them to the queue.
            rows = waiting[:state[12]].copy()
            self.ensure(rows, horizons[rows] + 1)
            if np.any(self.loaded[rows] <= horizons[rows]):
                raise RuntimeError('Neighbor retrieval returned no further entries for a case')
            slots = (state[1] + np.arange(len(rows))) % count
            queue[slots] = rows
            state[1] = (state[1] + len(rows)) % count
            state[2] += len(rows)
            state[12] = 0
            rounds += 1

        certified_by_competition = (~terminal & (horizons < cap) & (safe < ratio)) if competition else (
            np.zeros(count, dtype=np.bool_))
        self.competition_certified = certified_by_competition
        self.exhausted_eligibility = terminal
        visits = int(state[3])
        self.stats.update(expansion_backend='compiled_case_queue',
                          case_visits=visits, activated_edges=int(state[4]),
                          exhausted_eligibility_rows=int(terminal.sum()),
                          competition_pairs=int(state[5]), competition_pair_probes=int(state[7]),
                          competition_saturated_skips=int(state[6]),
                          competition_bitset_rows=int((bit_start >= 0).sum()),
                          certificate_requeues=int(state[8]), loading_rounds=rounds,
                          competition_certified_rows=int(certified_by_competition.sum()))
        return horizons, usage, visits

    def ensure(self, rows, required):
        required = np.asarray(required)
        missing = self.loaded[rows] < required
        rows, required = (rows[missing], required[missing])
        if not len(rows):
            return
        exact_prefix = bool(getattr(self, "provider", None)
                            and getattr(self.provider, "exact_prefix", False))
        # The first fetch is exactly the requested prefix; refetches of rows that
        # exhausted their cache grow geometrically, rounded up to a power of two so that rows
        # loaded together share requests.
        growth = getattr(getattr(self, 'provider', None), 'prefix_growth', 2)
        targets = np.where(self.loaded[rows] == 0, required,
                           np.maximum(required, self.loaded[rows] * growth))
        refetch = self.loaded[rows] > 0
        targets[refetch] = 1 << np.ceil(np.log2(targets[refetch])).astype(np.int64)
        targets = np.minimum(self.cap, targets)
        for target in np.unique(targets):
            group = rows[targets == target]
            batch_size = self.batch_size
            for start in range(0, len(group), batch_size):
                batch = group[start:start + batch_size]
                fetch = int(target) if exact_prefix else min(self.cap, int(target) + 1)
                distances, indices = self._retrieve(batch, fetch)
                if exact_prefix or distances.shape[1] == self.cap:
                    self._store(batch, distances, indices)
                else:
                    # The extra column detects a prefix that ends inside a distance tie.
                    # Tied rows are refetched until the tie closes or the cap is reached.
                    boundary_tie = distances[:, int(target) - 1] == distances[:, int(target)]
                    self._store(
                        batch[~boundary_tie], distances[~boundary_tie, :target],
                        indices[~boundary_tie, :target],
                    )
                    tied = batch[boundary_tie]
                    if len(tied):
                        cutoff = distances[boundary_tie, int(target) - 1]
                        tie_fetch = fetch
                        while len(tied):
                            tie_fetch = min(self.cap, max(tie_fetch + 1, tie_fetch * 2))
                            tie_distances, tie_indices = self._retrieve(tied, tie_fetch)
                            if tie_fetch == self.cap:
                                self._store(tied, tie_distances, tie_indices)
                                self.stats['boundary_tie_full_cap_rows'] += len(tied)
                                break
                            complete = tie_distances[:, -1] > cutoff
                            self._store(tied[complete], tie_distances[complete, :target],
                                        tie_indices[complete, :target])
                            tied, cutoff = tied[~complete], cutoff[~complete]
        self.stats['max_loaded_neighbors'] = int(self.loaded.max(initial=0))
        self.stats['stored_neighbor_entries'] = int(self.loaded.sum())
        self.stats['prefix_buffer_bytes'] = self.distances.nbytes + self.indices.nbytes
