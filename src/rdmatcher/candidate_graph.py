"""Sparse case-by-control candidate graph."""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class CandidateGraph:
    """Case-by-control candidate edges with distances and ID mappings.

    ``matrix`` is a SciPy CSR matrix whose entry ``[i, j]`` is the distance from
    ``case_ids[i]`` to ``control_ids[j]``. Missing entries are ineligible edges.
    """

    matrix: csr_matrix
    case_ids: np.ndarray
    control_ids: np.ndarray
    distance_metric: str
    threshold: float
    candidate_horizons: np.ndarray

    @property
    def shape(self):
        return self.matrix.shape

    @property
    def nnz(self):
        return self.matrix.nnz

    def for_scipy_sparse_matching(self) -> csr_matrix:
        """Return a copy with edge weights shifted by one for SciPy sparse matching.

        SciPy treats zero weights as absent edges, so the shift keeps zero-distance
        edges. For computed metrics it can erase floating-point distinctions between
        very small costs; for precomputed distances, a shift that would round any
        value raises ``ValueError``."""
        result = self.matrix.copy()
        if self.distance_metric == 'precomputed':
            from .matching import _exact_sparse_weight_shift
            shifted = _exact_sparse_weight_shift(result.data)
            if shifted is None:
                raise ValueError("Sparse weight shifting would round supplied distances; use the raw candidate matrix with a zero-aware assignment solver")
            result.data = shifted
        else:
            result.data = result.data + 1.0
        return result


def candidate_graph_from_prefilter(
    candidate_list,
    n_controls: int,
    case_ids,
    control_ids,
    distance_metric: str,
    threshold: float,
) -> CandidateGraph:
    """Build a CSR candidate graph from per-case prefilter candidate arrays."""
    horizons = np.empty(len(candidate_list), dtype=np.int32)
    counts = np.zeros(len(candidate_list), dtype=np.int64)
    for row, candidates in enumerate(candidate_list):
        horizons[row] = int(candidates.get("candidate_horizon", 0))
        for kind in ("safe", "competitive"):
            positions = candidates[kind + "_positions"]
            costs = candidates[kind + "_distances"]
            valid = (
                (positions >= 0)
                & (positions < n_controls)
                & np.isfinite(costs)
                & (costs <= threshold)
            )
            counts[row] += np.count_nonzero(valid)

    # Fill CSR arrays directly; per-edge Python objects would use far more memory
    # than the candidate arrays and the final matrix combined.
    indptr = np.empty(len(candidate_list) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    index_dtype = np.int64 if max(int(indptr[-1]), n_controls) > np.iinfo(np.int32).max else np.int32
    cols = np.empty(int(indptr[-1]), dtype=index_dtype)
    distances = np.empty(int(indptr[-1]), dtype=np.float64)
    for row, candidates in enumerate(candidate_list):
        offset = int(indptr[row])
        for kind in ("safe", "competitive"):
            positions = candidates[kind + "_positions"]
            costs = candidates[kind + "_distances"]
            valid = ((positions >= 0) & (positions < n_controls)
                     & np.isfinite(costs) & (costs <= threshold))
            end = offset + int(np.count_nonzero(valid))
            cols[offset:end] = positions[valid]
            distances[offset:end] = costs[valid]
            offset = end

    matrix = csr_matrix(
        (distances, cols, indptr),
        shape=(len(candidate_list), n_controls),
        dtype=np.float64,
    )
    # Sum duplicate edges and sort column indices, as the COO constructor does.
    matrix.sum_duplicates()
    matrix.sort_indices()
    return CandidateGraph(
        matrix=matrix,
        case_ids=np.asarray(case_ids).copy(),
        control_ids=np.asarray(control_ids).copy(),
        distance_metric=str(distance_metric),
        threshold=float(threshold),
        candidate_horizons=horizons,
    )
