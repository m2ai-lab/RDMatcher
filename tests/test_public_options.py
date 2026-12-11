import inspect

import numpy as np
import pandas as pd
import pytest

from rdmatcher import RDMatcher, ExecutionOptions, MatchRequest, MatchingOptions


def model():
    population = pd.DataFrame({
        'record': ['a', 'b', 'c', 'd', 'e'],
        'treated': [1, 1, 0, 0, 0],
        'x': [0., 3., .1, 2.9, 8.],
    })
    return RDMatcher(population, 'record', 'treated', ['x'], [])


def test_public_matching_contract():
    signature = inspect.signature(RDMatcher.match)
    assert list(signature.parameters) == [
        'self', 'threshold', 'ratio', 'n_neighbors', 'distance_metric',
        'allocation', 'matching', 'execution', 'request',
    ]
    assert signature.parameters['allocation'].default == 'optimal'
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    result = model().match(np.inf, ratio=1, distance_metric='euclidean')
    assert isinstance(result, pd.DataFrame)
    assert result.loc[result.treated == 1, 'n_matches'].tolist() == [1, 1]
    legacy = model().rare_matching(np.inf, n_neighbors=1, distance_metric='euclidean')
    assert legacy.equals(result)


def test_request_and_precomputed_constructor():
    request = MatchRequest(
        threshold=np.inf, ratio=1, distance_metric='euclidean',
        matching=MatchingOptions(), execution=ExecutionOptions(),
    )
    positional = model().match(request)
    keyword = model().match(request=request)
    assert positional.equals(keyword)
    graph = model().return_graph(request)
    assert graph.nnz == 2

    population = pd.DataFrame({'record': ['t', 'c'], 'treated': [1, 0]})
    precomputed = RDMatcher.from_distance_matrix(
        population, 'record', 'treated', np.array([[0.25]]),
        case_ids=['t'], control_ids=['c'],
    )
    matched = precomputed.match(np.inf)
    assert matched.loc[matched.treated.eq(0), 'match_distance'].iloc[0] == 0.25


@pytest.mark.parametrize('argument', [
    'candidate_retrieval', 'candidate_cache_max_gb', 'k_candidates',
    'global_optimal', 'competitive_match', 'return_matched_data', 'diagnostics',
])
def test_removed_arguments_raise(argument):
    with pytest.raises(TypeError, match='unexpected keyword'):
        model().rare_matching(np.inf, **{argument: True})


@pytest.mark.parametrize('factory,settings', [
    (ExecutionOptions, {'batch_size': 0}),
    (ExecutionOptions, {'n_jobs': 0}),
    (ExecutionOptions, {'solver': 'unknown'}),
    (MatchingOptions, {'method': 'unknown'}),
    (MatchingOptions, {'ps_caliper': -1.}),
    (MatchingOptions, {'gower_sd_weights': True, 'gower_weights': {'x': 1.}}),
])
def test_invalid_settings_raise(factory, settings):
    with pytest.raises(ValueError):
        factory(**settings)


@pytest.mark.parametrize('settings', [
    {'allocation': 'unknown'}, {'ratio': 0},
    {'ratio': 1.5}, {'threshold': -1.}, {'threshold': np.nan},
])
def test_invalid_matching_arguments_raise(settings):
    with pytest.raises(ValueError):
        model().match(**{'threshold': np.inf, **settings})


def test_ratio_and_legacy_n_neighbors_cannot_be_combined():
    with pytest.raises(TypeError, match='either ratio or legacy n_neighbors'):
        model().match(np.inf, ratio=2, n_neighbors=2)


def test_graph_and_assignment_share_restriction():
    graph_model = model()
    graph_model.return_graph(np.inf, distance_metric='euclidean')
    graph_diagnostics = graph_model.assignment_diagnostics_
    assignment_model = model()
    assignment_model.rare_matching(np.inf, distance_metric='euclidean')
    assignment_diagnostics = assignment_model.assignment_diagnostics_
    assert graph_diagnostics['initial_candidate_graph_sha256'] == assignment_diagnostics['initial_candidate_graph_sha256']


def test_retired_execution_options_are_accepted_and_ignored():
    retired = dict(streaming='off', stream_block_size=7, stream_threshold_gb=2.0,
                   memory_limit_gb=4.0, parallel_chunk_size=9)
    with pytest.warns(DeprecationWarning, match='ignores'):
        options = ExecutionOptions(n_jobs=2, **retired)
    assert options == ExecutionOptions(n_jobs=2)
    assert not any(hasattr(options, name) for name in retired)


def test_retired_gower_keywords_are_accepted_and_ignored():
    from rdmatcher.distance import GowerKNN
    frame = pd.DataFrame({'x': [0., 1., 2., 4.], 'g': ['a', 'b', 'a', 'b']})
    plain = GowerKNN(cat_features=['g']).fit(frame)
    with pytest.warns(DeprecationWarning, match='ignores'):
        legacy = GowerKNN(cat_features=['g'], n_jobs=1, streaming='off').fit(frame)
    with pytest.warns(DeprecationWarning, match='ignores'):
        costs = legacy.cdist(frame.iloc[:2], frame, batch_size=1, n_jobs=1)
    with pytest.warns(DeprecationWarning, match='ignores'):
        neighbors = legacy.kneighbors(frame.iloc[:2], n_neighbors=2, batch_size=8)
    np.testing.assert_array_equal(costs, plain.cdist(frame.iloc[:2], frame))
    np.testing.assert_array_equal(neighbors[1], plain.kneighbors(frame.iloc[:2], n_neighbors=2)[1])
    with pytest.raises(TypeError, match='unexpected keyword'):
        GowerKNN(not_an_option=1)
