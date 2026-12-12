"""Gower distance on mixed numeric and categorical data, with exact canonical neighbor search.

The Gower distance between rows q and x is the weighted mean, over the features observed in
both rows, of ``|q_f - x_f| / range_f`` for numeric features and ``[q_f != x_f]`` for
categorical features; it is 1 when no weighted feature is observed in both. ``GowerKNN``
encodes the fitted controls once (``GowerArrays``) and answers every request, nearest
neighbors, neighbors within a subset of controls, and dense distances, with the same compiled
float32 arithmetic (``_scan_backend._gower_tile``).
"""
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .options import (NeighborSearchOptions, RETIRED_GOWER_OPTIONS, RETIRED_GOWER_QUERY_OPTIONS,
                      ignore_retired)
from ._gower_exact import GowerArrays, build_gower_index, distinct_positions
from ._neighbor_backends import CANONICAL_GROWTH, PrefixContract
from ._scan_backend import MISSING_CODE


def _safe_slice(data, indices):
    """Columns ``indices`` of a DataFrame or 2-D array, as an array."""
    if isinstance(data, pd.DataFrame):
        return data.iloc[:, indices].values
    return data[:, indices]


class GowerKNN(BaseEstimator):

    def __init__(self, weights=None, cat_features=None, logger=None,
                 neighbor_search: Optional[NeighborSearchOptions] = None, **retired):
        """GowerKNN estimator using Gower distance for mixed data types.

        ``weights`` holds one finite, non-negative weight per feature in column order (default
        1). ``neighbor_search`` selects the retrieval index; by default it is
        ``NeighborSearchOptions.from_environment()``, resolved at ``fit``. The retired keywords
        ``n_jobs``, ``streaming``, ``stream_block_size``, ``stream_threshold_gb``,
        ``memory_limit_gb`` and ``parallel_chunk_size`` are accepted and ignored.
        """
        ignore_retired('GowerKNN', retired, RETIRED_GOWER_OPTIONS)
        self.neighbor_search = neighbor_search
        self.weights = weights
        self.cat_features = cat_features
        base = logger if logger is not None else logging.getLogger('rdmatcher')
        if logger is not None:
            self.logger = base.getChild('distance')
            self.logger.setLevel(logging.INFO)
        else:
            self.logger = logging.getLogger('none')
            self.logger.addHandler(logging.NullHandler())

    # Numeric conversion. Gower distances are computed in float32. Converting raw values to
    # float32 before range scaling loses every difference smaller than the float32 spacing at
    # the value's magnitude (8 at 1e8): such a column collapses to a few levels, distinct
    # patients tie, and the candidate graph fills to its cap. Gower distance is translation
    # invariant, so shifting a column by its fitted minimum (in float64) leaves the metric
    # unchanged. NeighborSearchOptions.gower_center selects the policy; with ``auto`` only
    # columns whose float32 spacing exceeds 2**-16 of their span are shifted, which no column
    # of ordinary clinical data does, so the values are converted directly.
    _CENTER_LOSS_THRESHOLD = 2.0 ** -16

    def _fit_num32(self, raw):
        policy = self.search_options_.gower_center
        self.num_offset_ = None
        self.num_centered_columns_ = 0
        if policy == 'never':
            return raw.astype(np.float32)
        r64 = np.asarray(raw, dtype=np.float64)
        if r64.ndim != 2 or r64.shape[1] == 0 or r64.shape[0] == 0:
            return raw.astype(np.float32)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)    # all-missing columns
            lo = np.nanmin(r64, axis=0)
            hi = np.nanmax(r64, axis=0)
        finite = np.isfinite(lo) & np.isfinite(hi)
        lo = np.where(finite, lo, 0.0)
        hi = np.where(finite, hi, 0.0)
        if policy == 'always':
            shift = finite
        else:
            span = hi - lo
            spacing = np.spacing(np.maximum(np.abs(lo), np.abs(hi)).astype(np.float32)).astype(np.float64)
            shift = finite & (span > 0) & (spacing > self._CENTER_LOSS_THRESHOLD * span)
        if not shift.any():
            return raw.astype(np.float32)
        self.num_offset_ = np.where(shift, lo, 0.0)
        self.num_centered_columns_ = int(shift.sum())
        return (r64 - self.num_offset_).astype(np.float32)

    def _num32(self, raw):
        """Float32 numeric values in the fitted frame (shifted by ``num_offset_`` when set)."""
        off = self.num_offset_
        if off is None:
            return np.asarray(raw).astype(np.float32)
        return (np.asarray(raw, dtype=np.float64) - off).astype(np.float32)

    # Fitting.

    def _split_columns(self, X):
        """Set the numeric and categorical column positions; return (numeric, categorical) raw blocks."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = np.array(X.columns.tolist())
            if self.cat_features is None:
                cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns
                num_cols = X.select_dtypes(include=['number']).columns
            elif np.array(self.cat_features).dtype == bool:
                cat_cols = X.columns[self.cat_features]
                num_cols = X.columns[~np.array(self.cat_features)]
            else:
                missing = [c for c in self.cat_features if c not in X.columns]
                if missing:
                    raise ValueError(f"cat_features contains columns not present in X: {missing}")
                cat_cols = pd.Index(self.cat_features)
                num_cols = X.columns.difference(cat_cols)
            self.cat_indices_ = [X.columns.get_loc(c) for c in cat_cols]
            self.num_indices_ = [X.columns.get_loc(c) for c in num_cols]
            self.logger.info(f"GowerKNN Fitted: {len(num_cols)} numeric, {len(cat_cols)} categorical. ({len(X)} samples)")
            return X[num_cols].values, X[cat_cols].values
        values = np.asarray(X)
        n_features = values.shape[1]
        self.feature_names_ = np.array([str(i) for i in range(n_features)])
        if self.cat_features is None:
            self.cat_indices_ = []
            self.num_indices_ = list(range(n_features))
        elif np.array(self.cat_features).dtype == bool:
            self.cat_indices_ = list(np.where(self.cat_features)[0])
            self.num_indices_ = list(np.where(~np.array(self.cat_features))[0])
        else:
            self.cat_indices_ = list(self.cat_features)
            self.num_indices_ = list(np.setdiff1d(np.arange(n_features), self.cat_indices_))
        return values[:, self.num_indices_], values[:, self.cat_indices_]

    def _fit_weights(self):
        n_features = len(self.num_indices_) + len(self.cat_indices_)
        if self.weights is None:
            w = np.ones(n_features, dtype=np.float32)
        else:
            if len(self.weights) != n_features:
                raise ValueError("Length of weights must match number of features.")
            w = np.array(self.weights, dtype=np.float32)
            if not np.all(np.isfinite(w)) or np.any(w < 0):
                raise ValueError("Gower weights must be finite and non-negative.")
        self.w_num_ = w[np.array(self.num_indices_, dtype=int)]
        self.w_cat_ = w[np.array(self.cat_indices_, dtype=int)]
        if len(self.num_indices_):
            self.logger.info(f"Feature Weights: Numerical: {dict(zip(self.feature_names_[self.num_indices_], self.w_num_))}")
        if len(self.cat_indices_):
            self.logger.info(f"Feature Weights: Categorical: {dict(zip(self.feature_names_[self.cat_indices_], self.w_cat_))}")

    def fit(self, X, y=None):
        """Fit the estimator to the controls ``X`` (DataFrame or 2-D array). Returns self."""
        self.search_options_ = (self.neighbor_search if self.neighbor_search is not None
                                else NeighborSearchOptions.from_environment())
        numeric_raw, categorical_raw = self._split_columns(X)
        self.n_samples_ = len(X)
        self._fit_weights()
        numeric = self._fit_num32(np.asarray(numeric_raw))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)    # all-missing columns
            ranges = np.nanmax(numeric, axis=0) - np.nanmin(numeric, axis=0)
        ranges[ranges == 0] = 1.0
        self.ranges_ = np.maximum(ranges.astype(np.float32), 1e-8)
        codes, self.cat_encoders_ = self._encode_categorical(np.asarray(categorical_raw))
        self.arrays_ = GowerArrays.from_rows(numeric / self.ranges_, codes, self.w_num_, self.w_cat_)
        self.index_ = build_gower_index(self.arrays_, self.search_options_)
        return self

    def _encode_categorical(self, X_cat):
        n_samples, n_feats = X_cat.shape
        X_encoded = np.full((n_samples, n_feats), MISSING_CODE, dtype=np.int32)
        encoders = []
        for col in range(n_feats):
            vals = X_cat[:, col]
            valid_mask = pd.notnull(vals)
            valid_vals = vals[valid_mask].astype(str)
            unique_vals, inverse = np.unique(valid_vals, return_inverse=True)
            encoder = {val: idx for idx, val in enumerate(unique_vals)}
            encoders.append(encoder)
            X_encoded[valid_mask, col] = inverse
        return X_encoded, encoders

    def _encode_query_categorical(self, Q_cat_raw):
        """Codes of the fitted encoders; a category not seen at fit is -1 (matches no control)."""
        n_queries, n_feats = Q_cat_raw.shape
        Q_encoded = np.full((n_queries, n_feats), MISSING_CODE, dtype=np.int32)
        for col in range(n_feats):
            vals = Q_cat_raw[:, col]
            valid_mask = pd.notnull(vals)
            valid_vals = vals[valid_mask].astype(str)
            encoder = self.cat_encoders_[col]
            codes = [encoder.get(v, -1) for v in valid_vals]
            Q_encoded[valid_mask, col] = codes
        return Q_encoded

    def _encode(self, rows):
        """Range-normalized numeric (NaN where missing) and encoded categorical blocks of ``rows``."""
        check_is_fitted(self, ["n_samples_"])
        if not isinstance(rows, pd.DataFrame):
            rows = np.asarray(rows)
            rows = rows.reshape(1, -1) if rows.ndim == 1 else rows
        numeric = self._num32(_safe_slice(rows, self.num_indices_)) / self.ranges_
        return numeric, self._encode_query_categorical(_safe_slice(rows, self.cat_indices_))

    # Retrieval.

    @property
    def neighbor_method(self):
        """Retrieval index that answers ``kneighbors``."""
        check_is_fitted(self, ["n_samples_"])
        return self.index_.method

    def prefix_contract(self):
        """Prefix contract for the shared candidate cache (``_neighbor_backends.PrefixContract``)."""
        check_is_fitted(self, ["n_samples_"])
        return PrefixContract(canonical=True, growth=CANONICAL_GROWTH, n_controls=self.n_samples_,
                              method=self.neighbor_method, difficulty=self.index_.difficulty,
                              reservoir_depth=self.index_.reservoir_depth,
                              reservoir_block_rows=self.index_.reservoir_block_rows,
                              row_independent=True)

    def _depth(self, k, available):
        if k is None:
            self.logger.warning("k not specified; defaulting to k=1.")
            k = 1
        return int(min(k, available))

    def kneighbors(self, query, k=None, return_distance=True, *, n_neighbors=None, **retired):
        """The ``k`` nearest controls of each query row in canonical (cost, control position)
        order: float32 distances and control positions (fitted row order)."""
        ignore_retired('GowerKNN.kneighbors', retired, RETIRED_GOWER_QUERY_OPTIONS)
        k = self._depth(k if k is not None else n_neighbors, self.n_samples_)
        numeric, categorical = self.arrays_.queries(*self._encode(query))
        dists, ids = self.index_.topm(numeric, categorical, k)
        return (dists, ids) if return_distance else ids

    def kneighbors_subset_positions(self, query, subset_positions, k=None, return_distance=True, *,
                                    n_neighbors=None):
        """As ``kneighbors``, among the controls at ``subset_positions`` only; returns control
        positions."""
        positions = np.asarray(subset_positions, dtype=np.int32)
        if positions.ndim != 1 or positions.size == 0:
            raise ValueError("subset_positions must contain at least one control position.")
        positions = distinct_positions(positions)
        k = self._depth(k if k is not None else n_neighbors, len(positions))
        numeric, categorical = self.arrays_.queries(*self._encode(query))
        dists, ids = self.index_.among(numeric, categorical, positions, k)
        return (dists, ids) if return_distance else ids

    def cdist(self, XA, XB=None, **retired):
        """Float32 Gower distances from the rows of ``XA`` to the rows of ``XB`` (default: the
        fitted controls, in fitted order)."""
        ignore_retired('GowerKNN.cdist', retired, RETIRED_GOWER_QUERY_OPTIONS)
        numeric, categorical = self.arrays_.queries(*self._encode(XA))
        controls = self.arrays_ if XB is None else self.arrays_.with_controls(*self._encode(XB))
        return controls.costs(numeric, categorical)
