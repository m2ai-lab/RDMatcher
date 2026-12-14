"""The assignment is solved per connected component of the retained candidate graph."""
try:   # In some environments OR-Tools aborts when loaded after pyarrow; load it first.
    from ortools.graph.python import min_cost_flow  # noqa: F401
    HAVE_ORTOOLS = True
except ImportError:
    HAVE_ORTOOLS = False
import math

import numpy as np
import pytest

from rdmatcher.matching import _component_groups, solve_by_components
from test_exact_kernel import close, full_reference, models, objective


def blocks(rng, cases, controls, groups):
    """Costs whose finite entries form ``groups`` disconnected blocks, plus isolated cases."""
    costs = np.full((cases, controls), np.inf, dtype=np.float32)
    case_group = rng.integers(0, groups, cases)
    control_group = rng.integers(0, groups, controls)
    same = case_group[:, None] == control_group[None, :]
    costs[same] = rng.integers(0, 6, same.sum())
    return costs


def test_component_groups_follow_shared_controls():
    groups = _component_groups([np.array([0, 1]), np.array([5]), np.array([1, 2]), np.array([7]), np.array([5])])
    assert sorted(sorted(g.tolist()) for g in groups) == [[0, 2], [1, 4], [3]]


def test_single_case_component_takes_cheapest_unique_controls():
    found = solve_by_components(lambda rows, diagnostics: pytest.fail('solver called'),
                                [(np.array([3, 1, 3, 2]), np.array([.5, .7, .1, np.inf]))],
                                [2], np.arange(10) * 10, np.inf, validated=False)
    assert found == {0: [30, 10]}


@pytest.mark.parametrize('solver', ['scipy_sparse', 'hungarian', 'mcf'])
@pytest.mark.parametrize('seed', range(6))
def test_component_solve_matches_full_assignment(solver, seed):
    if solver == 'mcf' and not HAVE_ORTOOLS:
        pytest.skip('OR-Tools is not installed')
    rng = np.random.default_rng(seed)
    cases, controls = int(rng.integers(6, 25)), int(rng.integers(8, 40))
    costs = blocks(rng, cases, controls, int(rng.integers(2, 6)))
    for ratio in (1, 2, 3):
        for coverage in (True, False):
            model = models(cases, controls, ratio, np.inf)[1]
            model.nbrs_model.costs = costs
            model.match(global_optimal=True, competitive_match=False, prioritize_coverage=coverage,
                        solver=solver, batch_size=4)
            found = objective(model, coverage)
            expected = full_reference(costs, ratio, np.inf, coverage)
            if solver == 'mcf':   # integer-scaled costs; these costs are integers
                assert found[:2] == expected[:2] and math.isclose(found[2], expected[2], abs_tol=1e-6)
            else:
                close(found, expected)
            assert model.assignment_diagnostics_['assignment_components'] >= 2


@pytest.mark.parametrize('solver', ['scipy_sparse', 'hungarian'])
def test_parallel_components_give_the_serial_optimum(solver):
    rng = np.random.default_rng(7)
    costs = blocks(rng, 60, 120, 12)
    results = []
    for jobs in (1, 3):
        model = models(60, 120, 2, np.inf)[1]
        model.nbrs_model.costs = costs
        model.n_jobs = jobs
        model.match(global_optimal=True, competitive_match=False, prioritize_coverage=True,
                    solver=solver, batch_size=8)
        results.append(objective(model, True))
        assert model.assignment_diagnostics_['component_workers'] == min(
            jobs, model.assignment_diagnostics_['solved_components'])
    close(results[1], results[0])
    close(results[0], full_reference(costs, 2, np.inf, True))
