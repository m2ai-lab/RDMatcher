"""Matching in a new process must not compile anything once the numba cache is warm.

Every compiled function is cached on disk. Work that numba cannot cache, such as indexing a
typed list from Python, is compiled again in every process and adds a fixed cost to every run.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

SCRIPT = textwrap.dedent('''
    import json
    import numpy as np
    import pandas as pd
    from numba.core import event
    from rdmatcher import RDMatcher, ExecutionOptions, MatchingOptions

    compiled = []

    class Listener(event.Listener):
        def on_start(self, ev):
            compiled.append(str(ev.data.get('dispatcher', ev.data)))

        def on_end(self, ev):
            pass

    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({'pid': np.arange(n), 'z': (rng.random(n) < 0.04).astype(int),
                       'a': rng.normal(size=n), 'b': rng.normal(size=n),
                       'g': rng.choice(list('xyz'), n), 'h': rng.choice(list('pq'), n)})
    gower = RDMatcher(df, 'pid', 'z', ['a', 'b'], ['g', 'h'])
    gower.fit_propensity_model(formula='a + b + g + h', random_state=404)
    onehot = RDMatcher(df, 'pid', 'z', ['a', 'b'], ['g', 'h'], onehot=True)
    onehot.fit_propensity_model(formula='a + b + g + h', random_state=404)
    caliper = MatchingOptions(prioritize_coverage=True, ps_hybrid=True, ps_caliper=0.2,
                              ps_caliper_strict=True)
    with event.install_listener('numba:compile', Listener()):
        for matcher, metric, options in (
                (gower, 'gower', MatchingOptions(prioritize_coverage=True)),
                (gower, 'gower', caliper),
                (onehot, 'mahalanobis', MatchingOptions(prioritize_coverage=True)),
                (onehot, 'euclidean', MatchingOptions(prioritize_coverage=True, method='propensity'))):
            for allocation in ('optimal', 'hybrid'):
                for ratio in (1, 3):
                    matcher.match(float('inf'), ratio=ratio, distance_metric=metric,
                                  allocation=allocation, matching=options,
                                  execution=ExecutionOptions(n_jobs=1))
    print(json.dumps(compiled))
''')


def _compilations(cache):
    src = Path(__file__).resolve().parents[1] / 'src'
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache),
               PYTHONPATH=os.pathsep.join([str(src), os.environ.get('PYTHONPATH', '')]))
    out = subprocess.run([sys.executable, '-c', SCRIPT], env=env, check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_warm_cache_process_compiles_nothing(tmp_path):
    _compilations(tmp_path)
    assert _compilations(tmp_path) == []
