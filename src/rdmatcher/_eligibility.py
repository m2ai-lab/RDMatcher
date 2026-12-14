"""Per-case control eligibility (the propensity caliper) without materialized sets."""
from collections.abc import Sequence

import numpy as np


class EligibleRanges(Sequence):
    """Controls whose score lies within each case's caliper, kept as ranges of score rank.

    Control ``c`` is eligible for case ``i`` when ``abs(control_scores[c] - case_scores[i]) <=
    widths[i]``, computed in the scores' own type. Rounded subtraction and the absolute value
    are monotone on each side of the case score, so in score order the eligible controls form
    one contiguous range, found by binary search with that same expression. Indexing returns a
    case's eligible control positions in increasing order.
    """

    def __init__(self, control_scores, case_scores, widths):
        # Subtract in the scores' own common type, as the elementwise expression would.
        kind = np.result_type(np.asarray(control_scores), np.asarray(case_scores))
        scores = np.asarray(control_scores, dtype=kind)
        cases = np.asarray(case_scores, dtype=kind)
        widths = np.broadcast_to(np.asarray(widths, dtype=np.float64), cases.shape)
        self.order = np.argsort(scores, kind='stable')
        self.sorted = scores[self.order]
        self.rank = np.empty(len(scores), dtype=np.int64)
        self.rank[self.order] = np.arange(len(scores))
        self.low, self.high = self._bounds(cases, widths)

    def _bounds(self, cases, widths):
        """Binary search on each side of the case score: below it the test is false then
        true, from it on true then false."""
        values = self.sorted
        middle = np.searchsorted(values, cases, side='left')

        def first(begin, end, wanted):
            # First index in [begin, end) whose test equals ``wanted``; ``end`` if none.
            begin, end = begin.copy(), end.copy()
            while True:
                open_ = begin < end
                if not open_.any():
                    return begin
                mid = (begin + end) // 2
                rows = np.flatnonzero(open_)
                hit = (np.abs(values[mid[rows]] - cases[rows]) <= widths[rows]) == wanted
                end[rows[hit]] = mid[rows[hit]]
                begin[rows[~hit]] = mid[rows[~hit]] + 1

        low = first(np.zeros_like(middle), middle, True)
        high = first(middle, np.full_like(middle, len(values)), False)
        # No eligible control at or above the score: the range ends where the lower side does.
        high = np.where(high == middle, np.where(low < middle, middle, low), high)
        return low.astype(np.int64), np.maximum(high, low).astype(np.int64)

    def widen(self, rows, case_scores, widths):
        """Recompute the ranges of ``rows`` with new widths."""
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows):
            cases = np.asarray(case_scores, dtype=self.sorted.dtype)[rows]
            low, high = self._bounds(cases, np.broadcast_to(np.asarray(widths, dtype=np.float64), cases.shape))
            self.low[rows], self.high[rows] = low, high

    @property
    def sizes(self):
        return self.high - self.low

    def size(self, row):
        return int(self.high[row] - self.low[row])

    def contains(self, row, positions):
        """Whether each control position in ``positions`` is eligible for case ``row``."""
        rank = self.rank[np.asarray(positions, dtype=np.int64)]
        return (rank >= self.low[row]) & (rank < self.high[row])

    def __len__(self):
        return len(self.low)

    def __getitem__(self, row):
        if isinstance(row, slice):
            return [self[i] for i in range(*row.indices(len(self)))]
        return np.sort(self.order[self.low[row]:self.high[row]]).astype(np.int64)


class EligibleLists(Sequence):
    """The same interface over explicitly supplied eligible position arrays."""

    def __init__(self, sets):
        self.sets = [np.unique(np.asarray(s, dtype=np.int64)) for s in sets]
        self.sizes = np.fromiter((len(s) for s in self.sets), dtype=np.int64, count=len(self.sets))

    def size(self, row):
        return int(self.sizes[row])

    def contains(self, row, positions):
        eligible = self.sets[row]
        positions = np.asarray(positions, dtype=np.int64)
        if not len(eligible):
            return np.zeros(positions.shape, dtype=bool)
        found = np.minimum(np.searchsorted(eligible, positions), len(eligible) - 1)
        return eligible[found] == positions

    def __len__(self):
        return len(self.sets)

    def __getitem__(self, row):
        return self.sets[row]


def eligibility(sets):
    """Wrap supplied eligible sets in the range or list interface (None stays None)."""
    if sets is None or isinstance(sets, (EligibleRanges, EligibleLists)):
        return sets
    return EligibleLists(sets)
