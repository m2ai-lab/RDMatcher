"""Matching and execution settings."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Literal
import functools
import math
import warnings


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(sorted(choices))}")


def _nonnegative(name, value, positive=False):
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}")


def _integer(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class MatchingOptions:
    """Eligibility, distance weights and assignment priorities."""

    method: Literal['multi', 'propensity'] = 'multi'
    prioritize_coverage: bool = False
    gower_weights: Mapping[str, Any] | None = None
    propensity_col: str = 'propensity_logit'
    propensity_caliper: float | None = None
    ps_hybrid: bool = False
    ps_caliper: float = 0.2
    ps_caliper_strict: bool = True
    gower_sd_weights: bool = False
    gower_sd_reference: Literal['controls', 'pooled'] = 'controls'
    gower_sd_weights_mult: float = 1.96
    weight_numeric: float = 1.0
    weight_propensity: float = 1.0
    return_unmatched_cases: bool = True
    pca_filter: bool = False

    def __post_init__(self):
        _choice('method', self.method, {'multi', 'propensity'})
        _choice('gower_sd_reference', self.gower_sd_reference, {'controls', 'pooled'})
        for name in ('ps_caliper', 'weight_numeric', 'weight_propensity'):
            _nonnegative(name, getattr(self, name))
        _nonnegative('gower_sd_weights_mult', self.gower_sd_weights_mult, positive=True)
        if self.propensity_caliper is not None:
            _nonnegative('propensity_caliper', self.propensity_caliper)
        if not isinstance(self.propensity_col, str) or not self.propensity_col:
            raise ValueError('propensity_col must be a nonempty column name')
        if self.gower_weights is not None and not isinstance(self.gower_weights, Mapping):
            raise TypeError('gower_weights must map feature names to weights')
        if self.gower_sd_weights and self.gower_weights is not None:
            raise ValueError('Use explicit Gower weights or SD-calibrated weights, not both')


_ENVIRONMENT_PREFIX = 'RDM_'


@dataclass(frozen=True)
class NeighborSearchOptions:
    """How ordered candidate prefixes are retrieved. None of these settings changes the matched
    result: every backend returns the same canonical (cost, control position) prefixes.

    euclidean_backend
        Euclidean, cosine (ordered as Euclidean distance on unit vectors) and Mahalanobis (after
        whitening) retrieval. ``auto`` measures the controls with ``_tree_probe.tree_difficulty``
        and uses the exact compiled scan when the difficulty is at least ``scan_min_difficulty``,
        the k-d tree otherwise; ``tree`` and ``scan`` force one.
    scan_min_difficulty
        Tree difficulty (share of controls a k-d tree evaluates per query, 0..1) from which
        ``auto`` scans. The tree is faster below about 0.6 and up to 27x slower above it; the
        default leans toward the scan, whose worst case is milder.
    scan_depth
        Prefix depth computed per scanned row. Deeper entries are kept in a per-row reservoir and
        released only when the expansion requests them, so this affects speed, never the graph.
    scan_block_rows
        Rows computed per backend call by reservoir-backed retrieval (the exact scans and the exact
        Gower indexes): first-time rows are computed in blocks, so a scan reads the controls once
        per block rather than once per expansion batch. Speed and transient memory only.
    scan_early_abandon
        Stop accumulating a scanned distance once it exceeds the current k-th best (exact).
    gower_backend
        Gower retrieval. ``auto`` uses the exact per-pattern L1 tree for complete controls with
        categorical features whose patterns hold on average at least ``2 * scan_depth`` controls
        and whose weighted, range-scaled numeric features measure below
        ``gower_scan_min_difficulty`` in L1 (``tree_difficulty``); otherwise, and for numeric-only
        data, the exact scan. The tree gains by skipping whole categorical patterns; on
        numeric-only data the scan's early abandonment prunes nearly as well, and the tree can be
        up to ~2.5x slower on clustered data. ``scan`` and ``tree`` force one;
        the tree needs complete controls and a numeric feature, and scans otherwise.
    gower_scan_min_difficulty
        As ``scan_min_difficulty``, for the Gower per-pattern tree (calibrated separately: it
        answers through Python-level candidate lists and so loses to the scan earlier).
    gower_center
        Float32 resolution of numeric Gower columns. ``auto`` shifts a column by its fitted minimum
        (in float64, before the float32 cast) only when the float32 spacing at its largest magnitude
        exceeds ``2**-16`` of its range; ``always`` shifts every column; ``never`` disables shifting.
        Gower distance is translation invariant, so shifting changes rounding, not the metric.
    """

    euclidean_backend: Literal['auto', 'tree', 'scan'] = 'auto'
    scan_min_difficulty: float = 0.5
    scan_depth: int = 32
    scan_block_rows: int = 256
    scan_early_abandon: bool = True
    gower_backend: Literal['auto', 'scan', 'tree'] = 'auto'
    gower_scan_min_difficulty: float = 0.15
    gower_center: Literal['auto', 'always', 'never'] = 'auto'

    def __post_init__(self):
        _choice('euclidean_backend', self.euclidean_backend, {'auto', 'tree', 'scan'})
        _choice('gower_backend', self.gower_backend, {'auto', 'scan', 'tree'})
        _choice('gower_center', self.gower_center, {'auto', 'always', 'never'})
        for name in ('scan_depth', 'scan_block_rows'):
            _integer(name, getattr(self, name))
        for name in ('scan_min_difficulty', 'gower_scan_min_difficulty'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f'{name} must be a number')
            _nonnegative(name, value)
        if not isinstance(self.scan_early_abandon, bool):
            raise TypeError('scan_early_abandon must be a bool')

    def euclidean_index(self, difficulty):
        """``'tree'`` or ``'scan'`` for Euclidean-ordered retrieval. ``difficulty()`` measures the
        controls (``tree_difficulty``) and is called only under ``auto``."""
        if self.euclidean_backend != 'auto':
            return self.euclidean_backend
        return 'scan' if difficulty() >= self.scan_min_difficulty else 'tree'

    def gower_index(self, numeric_dimensions, complete, has_categorical, pattern_size, difficulty):
        """``'tree'`` or ``'scan'`` for Gower data.

        ``numeric_dimensions`` counts numeric features with nonzero weight; ``complete`` says no
        control has a missing value. The per-pattern tree needs both, so a ``tree`` request
        without them scans. ``pattern_size()`` (mean controls per categorical pattern) and
        ``difficulty()`` (of the numeric features) are called only as ``auto`` needs them.
        """
        if numeric_dimensions == 0 or not complete or self.gower_backend == 'scan':
            return 'scan'
        if self.gower_backend == 'tree':
            return 'tree'
        if (not has_categorical or pattern_size() < 2 * self.scan_depth
                or difficulty() >= self.gower_scan_min_difficulty):
            return 'scan'
        return 'tree'

    @classmethod
    def from_environment(cls, environ=None):
        """Defaults, overridden by ``RDM_<FIELD NAME>`` environment variables when present.

        The only place the package reads these variables; they let test harnesses select backends
        without code changes. Options passed explicitly to ``ExecutionOptions`` or ``Matcher``
        take precedence.
        """
        import dataclasses
        import os
        environ = os.environ if environ is None else environ
        values = {}
        for f in dataclasses.fields(cls):
            raw = environ.get(_ENVIRONMENT_PREFIX + f.name.upper())
            if raw is None:
                continue
            if f.type in (bool, 'bool'):
                lowered = raw.strip().lower()
                if lowered not in ('1', '0', 'true', 'false'):
                    raise ValueError(f'{_ENVIRONMENT_PREFIX + f.name.upper()} must be 1/0/true/false')
                values[f.name] = lowered in ('1', 'true')
            elif f.type in (int, 'int'):
                values[f.name] = int(raw)
            elif f.type in (float, 'float'):
                values[f.name] = float(raw)
            else:
                values[f.name] = raw.strip().lower()
        return cls(**values)


@dataclass(frozen=True)
class ExecutionOptions:
    """Resource limits and assignment solver selection."""

    n_jobs: int = 1
    batch_size: int = 10
    solver: Literal['scipy_sparse', 'hungarian', 'mcf'] = 'scipy_sparse'
    neighbor_search: NeighborSearchOptions = field(default_factory=NeighborSearchOptions.from_environment)

    def __post_init__(self):
        if not isinstance(self.neighbor_search, NeighborSearchOptions):
            raise TypeError('neighbor_search must be a NeighborSearchOptions instance')
        if self.n_jobs != -1:
            _integer('n_jobs', self.n_jobs)
        _integer('batch_size', self.batch_size)
        _choice('solver', self.solver, {'scipy_sparse', 'hungarian', 'mcf'})


# Keywords accepted for compatibility with older scripts and ignored.
RETIRED_EXECUTION_OPTIONS = frozenset({
    'streaming', 'stream_block_size', 'stream_threshold_gb', 'memory_limit_gb', 'parallel_chunk_size',
})
RETIRED_GOWER_OPTIONS = RETIRED_EXECUTION_OPTIONS | {'n_jobs'}
RETIRED_GOWER_QUERY_OPTIONS = frozenset({'batch_size', 'n_jobs', 'fast_sort', 'k_pad_mult'})


def ignore_retired(owner, retired, accepted):
    """Warn that the keywords in ``retired`` have no effect; reject any not in ``accepted``."""
    unknown = sorted(set(retired) - accepted)
    if unknown:
        raise TypeError(f"{owner} got an unexpected keyword argument {unknown[0]!r}")
    if retired:
        warnings.warn(f"{owner} ignores {', '.join(sorted(retired))}: they have no effect.",
                      DeprecationWarning, stacklevel=3)


def _ignore_retired(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        retired = {name: kwargs.pop(name) for name in RETIRED_EXECUTION_OPTIONS.intersection(kwargs)}
        ignore_retired('ExecutionOptions', retired, RETIRED_EXECUTION_OPTIONS)
        init(self, *args, **kwargs)
    return wrapper


ExecutionOptions.__init__ = _ignore_retired(ExecutionOptions.__init__)


@dataclass(frozen=True)
class MatchRequest:
    """Complete configuration for one graph-construction or matching call."""

    threshold: float
    ratio: int = 1
    distance_metric: str | None = None
    allocation: Literal['optimal', 'hybrid'] = 'optimal'
    matching: MatchingOptions = field(default_factory=MatchingOptions)
    execution: ExecutionOptions = field(default_factory=ExecutionOptions)

    def __post_init__(self):
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise TypeError('threshold must be a non-negative number')
        if math.isnan(self.threshold) or self.threshold < 0:
            raise ValueError('threshold must be non-negative')
        _integer('ratio', self.ratio)
        _choice('allocation', self.allocation, {'optimal', 'hybrid'})
        if self.distance_metric is not None and not isinstance(self.distance_metric, str):
            raise TypeError('distance_metric must be a string or None')
        if not isinstance(self.matching, MatchingOptions):
            raise TypeError('matching must be a MatchingOptions instance')
        if not isinstance(self.execution, ExecutionOptions):
            raise TypeError('execution must be an ExecutionOptions instance')
