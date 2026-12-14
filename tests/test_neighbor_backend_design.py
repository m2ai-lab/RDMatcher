"""Backend selection policy, lifecycle and edge cases of the exact neighbor backends.

Complements test_backend_conformance.py (prefix correctness) and test_neighbor_search_options.py
(option delivery): which backend answers under each setting, that every backend survives the
estimator lifecycle (clone, pickle, concurrent first use), degenerate sizes, and that the answering
method is reported in the retrieval diagnostics.
"""
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from rdmatcher import ExecutionOptions, MatchingOptions, NeighborSearchOptions, RDMatcher
from rdmatcher._neighbor_backends import IndexedNeighbors
from rdmatcher._scan_backend import (MISSING_CODE, cosine_topm, euclidean_topm, gower_candidates_topm,
                                     gower_costs, gower_topm)
from rdmatcher.distance import GowerKNN

EUCLIDEAN = {"tree": "kd_tree", "scan": "exact_scan"}
GOWER = {"scan": "gower_scan", "tree": "gower_pattern_tree"}


# Selection policy.
from rdmatcher._tree_probe import tree_difficulty


def _measured(value, calls):
    def difficulty():
        calls.append(value)
        return value
    return difficulty


@pytest.mark.parametrize("backend,difficulty,expected", [
    ("auto", 0.49, "tree"), ("auto", 0.5, "scan"), ("auto", 1.0, "scan"), ("auto", 0.0, "tree"),
    ("tree", 1.0, "tree"), ("scan", 0.0, "scan")])
def test_euclidean_index_policy(backend, difficulty, expected):
    calls = []
    assert NeighborSearchOptions(euclidean_backend=backend).euclidean_index(_measured(difficulty, calls)) == expected
    assert len(calls) == (backend == "auto")             # the probe runs only when auto decides


@pytest.mark.parametrize("backend,numeric,complete,categorical,size,difficulty,expected,probed", [
    ("auto", 5, True, True, 1e5, 0.14, "tree", 2), ("auto", 5, True, True, 1e5, 0.15, "scan", 2),
    ("auto", 40, True, True, 1e5, 0.02, "tree", 2),
    ("auto", 5, True, True, 64, 0.0, "tree", 2), ("auto", 5, True, True, 63.9, 0.0, "scan", 1),  # 2 * scan_depth
    ("auto", 5, True, False, 1e5, 0.0, "scan", 0),                                     # numeric-only: scan
    ("auto", 0, True, True, 1e5, 0.0, "scan", 0), ("auto", 5, False, True, 1e5, 0.0, "scan", 0),
    ("tree", 5, True, False, 1, 1.0, "tree", 0), ("tree", 0, True, True, 1e5, 0.0, "scan", 0),
    ("tree", 5, False, True, 1e5, 0.0, "scan", 0),                                     # incomplete controls
    ("scan", 5, True, True, 1e5, 0.0, "scan", 0)])
def test_gower_index_policy(backend, numeric, complete, categorical, size, difficulty, expected, probed):
    calls = []
    options = NeighborSearchOptions(gower_backend=backend)
    assert options.gower_index(numeric, complete=complete, has_categorical=categorical,
                               pattern_size=_measured(size, calls),
                               difficulty=_measured(difficulty, calls)) == expected
    assert len(calls) == probed                          # measured only as auto needs them


def test_tree_difficulty_separates_intrinsic_dimension():
    rng = np.random.default_rng(3)
    broad = rng.normal(size=(40000, 32))
    low_rank = rng.normal(size=(40000, 3)) @ rng.normal(size=(3, 32))
    clustered = rng.normal(size=(40, 32))[rng.integers(0, 40, 40000)] * 20 + rng.normal(size=(40000, 32))
    assert tree_difficulty(broad) > 0.9
    assert tree_difficulty(low_rank) < 0.1 and tree_difficulty(clustered) < 0.1
    assert tree_difficulty(broad) == tree_difficulty(broad.copy())     # deterministic
    assert tree_difficulty(low_rank, metric="manhattan") < 0.1


def test_tree_difficulty_edge_cases():
    assert tree_difficulty(np.zeros((0, 3))) == 1.0
    assert tree_difficulty(np.zeros((10, 0))) == 0.0
    assert tree_difficulty(np.full((5, 2), np.nan)) == 1.0
    X = np.random.default_rng(0).normal(size=(50, 2))
    X[::7] = np.nan
    assert 0 < tree_difficulty(X) <= 1
    assert 0 < tree_difficulty(X[:1]) <= 1


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_auto_reports_the_measured_difficulty(metric):
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20000, 3)) @ rng.normal(size=(3, 24))
    contract = IndexedNeighbors(X, metric, NeighborSearchOptions()).prefix_contract()
    assert contract.method == "kd_tree"                 # 24 columns, but rank 3: the tree
    assert 0 <= contract.difficulty < 0.5
    broad = IndexedNeighbors(rng.normal(size=(20000, 24)), metric, NeighborSearchOptions()).prefix_contract()
    assert broad.method == "exact_scan" and broad.difficulty >= 0.5
    forced = IndexedNeighbors(X, "euclidean", NeighborSearchOptions(euclidean_backend="scan"))
    assert forced.prefix_contract().difficulty is None


def _mixed_frame(n=400, seed=0, categorical_dtype=object):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    frame["c"] = pd.Series(rng.choice(["x", "y", "z"], n)).astype(categorical_dtype)
    return frame


@pytest.mark.parametrize("dtype", [object, "category"])
def test_auto_uses_fitted_categorical_columns(dtype):
    """Categoricals detected from the dtype (cat_features=None) define the patterns ``auto``
    measures: 3 patterns of ~6,700 controls, 2 easy numeric features -> the pattern tree."""
    model = GowerKNN(neighbor_search=NeighborSearchOptions()).fit(_mixed_frame(n=20000, categorical_dtype=dtype))
    assert len(model.cat_indices_) == 1
    assert model.neighbor_method == "gower_pattern_tree"
    many = _mixed_frame(n=20000, categorical_dtype=dtype)
    many["c"] = pd.Series(np.arange(20000) % 500).astype(str).astype(dtype)     # 40 per pattern
    assert GowerKNN(neighbor_search=NeighborSearchOptions()).fit(many).neighbor_method == "gower_scan"


def test_auto_numeric_only_and_incomplete_data():
    frame = _mixed_frame(n=20000)[["a", "b"]]
    model = GowerKNN(neighbor_search=NeighborSearchOptions()).fit(frame)
    assert model.neighbor_method == "gower_scan"        # numeric-only data: always the scan
    assert model.prefix_contract().difficulty is None   # nothing measured
    frame.iloc[3, 0] = np.nan
    assert GowerKNN(neighbor_search=NeighborSearchOptions(gower_backend="tree")).fit(frame).neighbor_method \
        == "gower_scan"


@pytest.mark.parametrize("backend", ["scan", "tree"])
def test_zero_weight_total_costs_one(backend):
    """No weighted feature: every pair costs 1 and prefixes follow control position."""
    frame = _mixed_frame()
    model = GowerKNN(weights=[0.0, 0.0, 0.0], cat_features=["c"],
                     neighbor_search=NeighborSearchOptions(gower_backend=backend)).fit(frame)
    costs, ids = model.kneighbors(frame.head(3), 10)
    assert np.all(costs == 1) and np.all(ids == np.arange(10))


@pytest.mark.parametrize("weights", [[1.0, -0.5, 1.0], [1.0, np.nan, 1.0], [np.inf, 1.0, 1.0]])
def test_gower_weights_must_be_finite_and_non_negative(weights):
    with pytest.raises(ValueError, match="finite and non-negative"):
        GowerKNN(weights=weights, cat_features=["c"]).fit(_mixed_frame())


# Degenerate sizes.
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("n_controls,k", [(1, 1), (1, 5), (7, 7), (7, 50)])
def test_requests_beyond_the_pool(metric, n_controls, k):
    rng = np.random.default_rng(n_controls + k)
    X, Q = rng.normal(size=(n_controls, 20)), rng.normal(size=(4, 20))
    answers = []
    for backend in ("tree", "scan"):
        model = IndexedNeighbors(X, metric, NeighborSearchOptions(euclidean_backend=backend))
        costs, ids = model.kneighbors(Q, k)
        assert costs.shape == ids.shape == (4, min(k, n_controls))
        answers.append((costs.view(np.uint32), ids))
    for got, want in zip(answers[0], answers[1]):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("backend", ["scan", "tree"])
def test_gower_requests_beyond_the_pool(backend):
    frame = _mixed_frame(n=6)[["a", "b"]]
    model = GowerKNN(neighbor_search=NeighborSearchOptions(gower_backend=backend)).fit(frame)
    costs, ids = model.kneighbors(frame, 6)
    assert sorted(ids[0].tolist()) == list(range(6))


def test_kernels_accept_zero_width():
    X = np.random.default_rng(0).normal(size=(10, 4))
    XT = np.ascontiguousarray(X.T)
    assert euclidean_topm(X[:2], XT, 0, True)[0].shape == (2, 0)
    assert cosine_topm(X[:2], XT, 0)[0].shape == (2, 0)
    numeric = X.astype(np.float32)
    categorical = np.zeros((10, 0), np.int64)
    weights = np.ones(4, np.float32)
    empty = np.zeros(0, np.float32)
    columns = (np.ascontiguousarray(numeric.T), np.ascontiguousarray(categorical.T), weights, empty, np.float32(4))
    rows = (numeric, categorical, weights, empty, np.float32(4))
    for masked in (False, True):
        assert gower_topm(numeric[:2], categorical[:2], *columns, 0, True, masked)[0].shape == (2, 0)
        pointer = np.array([0, 3, 5], np.int64)
        candidates = np.array([1, 4, 8, 0, 2], np.int32)
        assert gower_candidates_topm(numeric[:2], categorical[:2], *rows, pointer, candidates, 0,
                                     masked)[0].shape == (2, 0)


@pytest.mark.parametrize("backend", ["tree", "scan"])
def test_float32_controls_match_float64(backend):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 24)).astype(np.float32)
    Q = rng.normal(size=(6, 24))
    options = NeighborSearchOptions(euclidean_backend=backend)
    single = IndexedNeighbors(X, "euclidean", options).kneighbors(Q, 30)
    double = IndexedNeighbors(X.astype(np.float64), "euclidean", options).kneighbors(Q, 30)
    np.testing.assert_array_equal(single[1], double[1])
    np.testing.assert_array_equal(single[0].view(np.uint32), double[0].view(np.uint32))


# Estimator lifecycle.
@pytest.mark.parametrize("backend", ["scan", "tree"])
def test_gower_params_and_pickle_round_trip(backend):
    options = NeighborSearchOptions(gower_backend=backend)
    frame = _mixed_frame(n=800)
    model = GowerKNN(cat_features=["c"], neighbor_search=options)
    # sklearn.clone fails on GowerKNN (__init__ replaces a None logger)
    assert model.get_params()["neighbor_search"] is options
    model.fit(frame)
    queries = frame.sample(25, random_state=1)
    expected = model.kneighbors(queries, 40)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.neighbor_method == model.neighbor_method == GOWER[backend]
    for got, want in zip(restored.kneighbors(queries, 40), expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("backend", ["tree", "scan"])
def test_index_pickle_round_trip(metric, backend):
    rng = np.random.default_rng(4)
    X, Q = rng.normal(size=(600, 20)), rng.normal(size=(5, 20))
    model = IndexedNeighbors(X, metric, NeighborSearchOptions(euclidean_backend=backend))
    restored = pickle.loads(pickle.dumps(model))
    assert restored.prefix_contract() == model.prefix_contract()
    for got, want in zip(restored.kneighbors(Q, 25), model.kneighbors(Q, 25)):
        np.testing.assert_array_equal(got, want)


def test_pattern_tree_concurrent_first_use():
    """Trees are built lazily; concurrent first queries must all see complete, identical indexes."""
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(20_000, 4)), columns=list("abcd"))
    frame["c"] = rng.choice(["x", "y", "z", "w"], len(frame))
    options = NeighborSearchOptions(gower_backend="tree")
    reference = GowerKNN(cat_features=["c"], neighbor_search=options).fit(frame)
    queries = frame.head(40)
    expected = reference.kneighbors(queries, 30)
    shared = GowerKNN(cat_features=["c"], neighbor_search=options).fit(frame)
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda _: shared.kneighbors(queries, 30), range(32)))
    for costs, ids in results:
        np.testing.assert_array_equal(costs, expected[0])
        np.testing.assert_array_equal(ids, expected[1])


# Diagnostics.
def _cohort(p, seed=0, C=25, N=400):
    rng = np.random.default_rng(seed)
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(np.vstack([rng.normal(0.4, 1, (C, p)), rng.normal(0, 1, (N, p))]), columns=cols)
    df["pid"] = np.arange(len(df))
    df["z"] = np.r_[np.ones(C, int), np.zeros(N, int)]
    df["score"] = df[cols[0]] * 0.8 + rng.normal(0, 0.3, len(df))
    return df, cols


@pytest.mark.parametrize("metric,options,expected", [
    ("euclidean", NeighborSearchOptions(euclidean_backend="tree"), "kd_tree"),
    ("euclidean", NeighborSearchOptions(euclidean_backend="scan"), "exact_scan"),
    ("cosine", NeighborSearchOptions(euclidean_backend="scan"), "exact_scan"),
    ("mahalanobis", NeighborSearchOptions(euclidean_backend="scan"), "exact_scan"),
    ("gower", NeighborSearchOptions(gower_backend="scan"), "gower_scan"),
    ("gower", NeighborSearchOptions(gower_backend="tree"), "gower_pattern_tree"),
])
def test_diagnostics_report_the_answering_method(metric, options, expected):
    df, cols = _cohort(6)
    rdm = RDMatcher(df, "pid", "z", cols, [])
    rdm.match(float("inf"), ratio=2, distance_metric=metric,
              matching=MatchingOptions(prioritize_coverage=True),
              execution=ExecutionOptions(neighbor_search=options))
    assert rdm.assignment_diagnostics_["candidate_retrieval"]["neighbor_algorithm"] == expected


@pytest.mark.parametrize("metric", ["gower", "mahalanobis"])
@pytest.mark.parametrize("backend", ["tree", "scan"])
def test_ps_hybrid_is_answered_from_eligible_subsets(metric, backend):
    """PS-hybrid rows are filtered from the model's own prefixes (a scanning backend scans the
    eligible set); results do not depend on the backend option."""
    df, cols = _cohort(5, seed=7)
    results = []
    for options in (NeighborSearchOptions(euclidean_backend=backend, gower_backend=backend),
                    NeighborSearchOptions(euclidean_backend="tree", gower_backend="scan")):
        rdm = RDMatcher(df, "pid", "z", cols, [])
        rdm.fit_propensity_model(formula=" + ".join(cols))
        matched = rdm.match(float("inf"), ratio=1, distance_metric=metric,
                            matching=MatchingOptions(ps_hybrid=True, ps_caliper=0.5, prioritize_coverage=True),
                            execution=ExecutionOptions(neighbor_search=options))
        diagnostics = rdm.assignment_diagnostics_
        algorithm = diagnostics["candidate_retrieval"]["neighbor_algorithm"]
        assert algorithm == "eligible_subset" or algorithm.endswith("+eligible_filter")
        results.append((diagnostics["total_matching_distance"],
                        tuple(matched.sort_values(["match_group", "z", "pid"])["pid"])))
    assert results[0] == results[1]


@pytest.mark.parametrize("metric", ["gower", "mahalanobis"])
@pytest.mark.parametrize("caliper", [0.05, 0.3, 2.0])
@pytest.mark.parametrize("ratio", [1, 3])
def test_filtered_eligible_prefixes_equal_eligible_scans(monkeypatch, metric, caliper, ratio):
    """Filtering a row's own prefix gives the same retained graph as scanning its eligible set."""
    from rdmatcher import _neighbor_backends
    df, cols = _cohort(5, seed=11)
    graphs = []
    for mode in ("filter", "scan"):
        if mode == "scan":
            monkeypatch.setattr(_neighbor_backends.PrefixQuery, "_eligible_query",
                                lambda self, rows, count: self._subset_query(rows, count))
        rdm = RDMatcher(df, "pid", "z", cols, [])
        rdm.fit_propensity_model(formula=" + ".join(cols))
        graph = rdm.return_graph(float("inf"), ratio=ratio, distance_metric=metric,
                                 matching=MatchingOptions(ps_hybrid=True, ps_caliper=caliper,
                                                          prioritize_coverage=True))
        matrix = graph.matrix.tocsr()
        matrix.sort_indices()
        graphs.append((matrix.indptr.tolist(), matrix.indices.tolist(), matrix.data.tolist()))
    assert graphs[0] == graphs[1]


# Tiled scans and block prefetch.
from scipy.spatial import cKDTree

from rdmatcher._neighbor_backends import PrefixReservoir
from rdmatcher._scan_backend import cosine_costs as _cosine_costs
from rdmatcher._scan_backend import _TILE


def _reference_prefix(costs, m):
    """Canonical (cost, position) prefixes of depth ``m`` from full per-control cost rows."""
    out_c, out_i = [], []
    for row in costs:
        order = np.lexsort((np.arange(len(row)), row))[:m]
        out_c.append(row[order])
        out_i.append(order)
    return np.asarray(out_c, np.float32), np.asarray(out_i, np.int32)


@pytest.mark.parametrize("n", [1, _TILE - 1, _TILE, _TILE + 1, 2 * _TILE + 3])
@pytest.mark.parametrize("p", [1, 3, 4, 17, 40])
@pytest.mark.parametrize("abandon", [True, False])
def test_tiled_euclidean_matches_kdtree_order(n, p, abandon):
    """Tile boundaries, feature tails and tile abandonment against cKDTree costs, lattice ties."""
    rng = np.random.default_rng(n * 100 + p)
    X = np.round(rng.normal(size=(n, p)) * 2) / 2
    Q = np.vstack([X[:2], np.round(rng.normal(size=(3, p)) * 2) / 2])
    tree = cKDTree(X)
    per_control = np.empty((len(Q), n), np.float32)
    for r, q in enumerate(Q):
        d, i = tree.query(q, k=n)
        per_control[r, np.atleast_1d(i)] = np.atleast_1d(d).astype(np.float32)
    expected = _reference_prefix(per_control, 9)
    got = euclidean_topm(Q, np.ascontiguousarray(X.T), 9, abandon)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


@pytest.mark.parametrize("n", [_TILE - 1, _TILE + 1, 2 * _TILE + 3])
@pytest.mark.parametrize("pn,pc", [(0, 2), (3, 0), (20, 2)])
@pytest.mark.parametrize("abandon", [True, False])
@pytest.mark.parametrize("missing", [False, True])
def test_tiled_gower_kernels_agree(n, pn, pc, abandon, missing):
    """The full scan, the candidate kernel (all controls as candidates, row-major) and the dense
    costs share one arithmetic; per-pair weight totals change nothing on complete data."""
    rng = np.random.default_rng(n + 10 * pn + pc)
    XnT = (np.round(rng.random((pn, n)) * 8) / 8).astype(np.float32)
    XcT = rng.integers(0, 2, (pc, n)).astype(np.int64)
    if missing:
        XnT[rng.random(XnT.shape) < 0.2] = np.nan
        XcT[rng.random(XcT.shape) < 0.2] = MISSING_CODE
    wn = (rng.random(pn) + 0.5).astype(np.float32)
    wc = (rng.random(pc) + 0.5).astype(np.float32)
    denom = np.float32(0)
    for w in np.concatenate((wn, wc)):
        denom = np.float32(denom + w)
    Qn, Qc = np.ascontiguousarray(XnT[:, :4].T), np.ascontiguousarray(XcT[:, :4].T)
    columns = (XnT, XcT, wn, wc, denom)
    rows = (np.ascontiguousarray(XnT.T), np.ascontiguousarray(XcT.T), wn, wc, denom)
    ptr = np.arange(5, dtype=np.int64) * n
    cand = np.tile(np.arange(n, dtype=np.int32), 4)
    dense = gower_costs(Qn, Qc, *columns, True)
    order = np.lexsort((np.tile(np.arange(n), (4, 1)), dense), axis=1)[:, :11]
    expected = (np.take_along_axis(dense, order, 1), order)
    answers = [gower_topm(Qn, Qc, *columns, 11, abandon, True),
               gower_candidates_topm(Qn, Qc, *rows, ptr, cand, 11, True)]
    if not missing:
        np.testing.assert_array_equal(gower_costs(Qn, Qc, *columns, False), dense)
        answers += [gower_topm(Qn, Qc, *columns, 11, abandon, False),
                    gower_candidates_topm(Qn, Qc, *rows, ptr, cand, 11, False)]
    for got in answers:
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])


class _RecordingFetch:
    def __init__(self, costs):
        self.costs = costs
        self.calls = []

    def __call__(self, rows, depth):
        self.calls.append((list(map(int, rows)), int(depth)))
        return _reference_prefix(self.costs[rows], depth)


@pytest.mark.parametrize("block_rows", [1, 3, 10, 256])
@pytest.mark.parametrize("cap", [None, 6])
def test_reservoir_prefetch_returns_the_same_prefixes(block_rows, cap):
    rng = np.random.default_rng(block_rows)
    costs = np.round(rng.random((23, 40)) * 6).astype(np.float32)   # many ties
    fetch = _RecordingFetch(costs)
    reservoir = PrefixReservoir(fetch, 4, 40, cap=cap, n_rows=23, block_rows=block_rows)
    requests = [(range(0, 10), 1), (range(10, 20), 2), (range(20, 23), 1), ([3, 7], 6), ([3], 9 if cap is None else 6),
                (range(0, 23), 3), ([22], 40 if cap is None else 6)]
    for rows, count in requests:
        rows = list(rows)
        got = reservoir.prefixes(rows, count)
        want = _reference_prefix(costs[rows], count)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
    first_fills = [rows for rows, depth in fetch.calls if depth == (4 if cap is None else 4)]
    assert all(len(rows) <= max(block_rows, 10) for rows in first_fills)
    assert sum(len(rows) for rows in first_fills) == 23              # every row filled once at base depth
    assert all(depth > 4 for rows, depth in fetch.calls[len(first_fills):])  # refills are never prefetched
    if block_rows >= 23:
        assert fetch.calls[0] == (list(range(23)), 4)


@pytest.mark.parametrize("metric,options", [
    ("euclidean", dict(euclidean_backend="scan")),
    ("cosine", dict(euclidean_backend="scan")),
    ("mahalanobis", dict(euclidean_backend="scan")),
    ("gower", dict(gower_backend="scan")),
    ("gower", dict(gower_backend="tree")),
])
@pytest.mark.parametrize("ratio", [1, 3])
def test_block_rows_never_change_the_match(metric, options, ratio):
    df, cols = _cohort(17, seed=ratio, C=60, N=700)
    outcomes, calls = [], []
    for block_rows in (1, 7, 256):
        rdm = RDMatcher(df, "pid", "z", cols, [])
        matched = rdm.match(float("inf"), ratio=ratio, distance_metric=metric,
                            matching=MatchingOptions(prioritize_coverage=True),
                            execution=ExecutionOptions(neighbor_search=NeighborSearchOptions(
                                scan_block_rows=block_rows, **options)))
        d = rdm.assignment_diagnostics_
        outcomes.append((d["total_matching_distance"], d["candidate_edge_count"],
                         tuple(matched.sort_values(["match_group", "z", "pid"])["pid"])))
        calls.append(d["candidate_retrieval"]["backend_calls"])
    assert outcomes[0] == outcomes[1] == outcomes[2]
    assert calls[2] < calls[0]


def test_block_rows_option_is_validated_and_read_from_environment():
    with pytest.raises(ValueError):
        NeighborSearchOptions(scan_block_rows=0)
    assert NeighborSearchOptions.from_environment({"RDM_SCAN_BLOCK_ROWS": "9"}).scan_block_rows == 9


# Categorical pattern signatures.
from rdmatcher._gower_exact import unique_rows as _unique_rows


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_unique_rows_matches_numpy(dtype):
    rng = np.random.default_rng(11)
    for trial in range(200):
        n, p = int(rng.integers(0, 400)), int(rng.integers(0, 4))
        codes = rng.integers(-9, int(rng.integers(1, 5)), (n, p)).astype(dtype)
        want = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
        got = _unique_rows(codes)
        for w, g in zip(want, got):
            assert w.dtype == g.dtype and w.shape == g.shape
            np.testing.assert_array_equal(w, g)


# Tree arithmetic independence.
class _NoisyTree:
    """A cKDTree whose returned distances carry relative errors up to ``eps`` (another library's
    summation order, fused multiply-add, ...); candidate order follows the noisy distances."""

    def __init__(self, tree, eps, seed):
        self._tree, self._eps, self._rng = tree, eps, np.random.default_rng(seed)
        self.data, self.n = tree.data, tree.n

    def query(self, queries, k, workers=1):
        d, i = self._tree.query(queries, k=k + 3, workers=workers)
        d = d * (1 + self._eps * self._rng.uniform(-1, 1, d.shape))
        order = np.argsort(d, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(d, order, 1), np.take_along_axis(i, order, 1)

    def query_ball_point(self, point, r):
        return self._tree.query_ball_point(point, r * (1 - self._eps))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("p", [3, 8, 17])
def test_tree_prefixes_do_not_depend_on_tree_arithmetic(metric, p):
    rng = np.random.default_rng(p)
    X = np.round(rng.normal(size=(3000, p)), 1)            # exact and near ties
    X[1000:1100] = X[0]                                     # duplicated controls
    # Controls at distances within 2**-50 (relative) of a float32 rounding midpoint from Q[5:10]:
    # any error of the tree's distance beyond that flips their float32 cost.
    midpoint = 1.0 + 2.0 ** -24
    X[2000:2081] = 0.0
    X[2000:2081, 0] = midpoint * (1 + np.arange(-40, 41) * 2.0 ** -50)
    Q = np.round(rng.normal(size=(40, p)), 1)
    Q[:5] = X[:5]                                           # zero-distance queries
    Q[5:10] = 0.0
    Q[5:10, 1] = np.arange(5) * 1e-9                        # near-midpoint queries
    options = NeighborSearchOptions(euclidean_backend="tree")
    reference = IndexedNeighbors(X, metric, NeighborSearchOptions(euclidean_backend="scan"))
    for seed in range(3):
        model = IndexedNeighbors(X, metric, options)
        model._search._index = _NoisyTree(model._search._index, 1e-13, seed)
        for k in (1, 7, 64):
            got = model.kneighbors(Q, k)
            want = reference.kneighbors(Q, k)
            np.testing.assert_array_equal(got[1], want[1])
            np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))


# Gower pattern pruning.
def _gower_pair(frame, weights):
    models = {}
    for backend in ("tree", "scan"):
        listed = None if weights is None else [weights[c] for c in frame.columns]
        models[backend] = GowerKNN(weights=listed, cat_features=[c for c in frame if c.startswith("c")],
                                   neighbor_search=NeighborSearchOptions(gower_backend=backend)).fit(frame)
    assert models["tree"].neighbor_method == "gower_pattern_tree"
    return models["tree"], models["scan"]


@pytest.mark.parametrize("case", ["many_patterns", "boundary_ties", "tiny_categorical", "zero_categorical",
                                  "duplicates", "small_patterns"])
def test_pattern_pruning_matches_scan(case):
    rng = np.random.default_rng(abs(hash(case)) % 2**32)
    n, levels = 4000, 4
    frame = pd.DataFrame({"x0": rng.integers(0, 4, n).astype(float), "x1": rng.integers(0, 4, n).astype(float),
                          "x2": rng.normal(size=n)})
    for j in range(3):
        frame[f"c{j}"] = rng.integers(0, levels, n).astype(str)
    weights = None
    if case == "boundary_ties":
        frame["x2"] = rng.integers(0, 4, n).astype(float)      # integer grid: numeric steps of 1/3
        weights = {"x0": 1.0, "x1": 1.0, "x2": 1.0, "c0": 1 / 3, "c1": 2 / 3, "c2": 1.0}
    elif case == "tiny_categorical":
        weights = {"x0": 1.0, "x1": 1.0, "x2": 1.0, "c0": 1e-7, "c1": 1e-6, "c2": 1e-5}
    elif case == "zero_categorical":
        weights = {"x0": 1.0, "x1": 1.0, "x2": 1.0, "c0": 0.0, "c1": 1.0, "c2": 0.0}
    elif case == "duplicates":
        frame.iloc[2000:] = frame.iloc[:2000].to_numpy()
    elif case == "small_patterns":
        frame["c0"] = np.where(rng.random(n) < 0.98, "a", rng.integers(0, 40, n).astype(str))
    tree, scan = _gower_pair(frame, weights)
    queries = pd.concat([frame.sample(60, random_state=1), frame.head(5)])
    for k in (1, 5, 50, n + 3):
        got, want = tree.kneighbors(queries, k), scan.kneighbors(queries, k)
        np.testing.assert_array_equal(got[1], want[1])
        np.testing.assert_array_equal(got[0].view(np.uint32), want[0].view(np.uint32))
    assert tree.index_.stats["patterns_skipped"] > 0 or case in ("zero_categorical",)


def test_subset_query_accepts_unsorted_and_repeated_positions():
    from rdmatcher.distance import GowerKNN
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({'x': rng.normal(size=300), 'y': rng.normal(size=300),
                          'g': rng.choice(list('ab'), 300)})
    model = GowerKNN(cat_features=['g']).fit(frame)
    subset = np.sort(rng.choice(300, size=80, replace=False))
    shuffled = np.concatenate([rng.permutation(subset), subset[:10]])
    expected = model.kneighbors_subset_positions(frame.iloc[:4], subset, k=12)
    observed = model.kneighbors_subset_positions(frame.iloc[:4], shuffled, k=12)
    np.testing.assert_array_equal(expected[0], observed[0])
    np.testing.assert_array_equal(expected[1], observed[1])
