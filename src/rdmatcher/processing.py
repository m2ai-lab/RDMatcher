import logging
import numpy as np
import pandas as pd
from typing import Literal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .logger import rdlogger

logger = logging.getLogger('rdmatcher.processing')

class BinningTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, bin_width=10):
        self.bin_width = bin_width

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
        else:
            self.feature_names_in_ = np.array([])
        return self

    def transform(self, X):
        X_array = X.values if hasattr(X, "values") else X
        return np.floor_divide(X_array - 1, self.bin_width) + 1

    def get_feature_names_out(self, features_in=None):
        if features_in is None:
            if self.feature_names_in_ is not None and len(self.feature_names_in_) > 0:
                features_in = self.feature_names_in_
            else:
                raise ValueError("No feature names provided.")
        return np.array([f"binned({name})" for name in features_in])



class LogTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
        else:
            self.feature_names_in_ = np.array([])
        return self

    def transform(self, X):
        X_array = X.values if hasattr(X, "values") else X
        return np.log1p(X_array)

    def get_feature_names_out(self, features_in=None):
        if features_in is None:
            if self.feature_names_in_ is not None and len(self.feature_names_in_) > 0:
                features_in = self.feature_names_in_
            else:
                raise ValueError("No feature names available for LogTransformer")
        return np.array([f"log({name})" for name in features_in])



class ScalerWithNames(StandardScaler):
    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns)
        else:
            self.feature_names_in_ = np.array([])
        return super().fit(X, y)

    def get_feature_names_out(self, features_in=None):
        if features_in is None:
            if self.feature_names_in_ is not None and len(self.feature_names_in_) > 0:
                return np.array(self.feature_names_in_)
            else:
                raise ValueError("No feature names to return from scaler.")
        return np.array(features_in)



def build_preprocessing_pipeline(
    features_numeric,
    features_categorical,
    bin_method: Literal["scaler", 'binned', 'binned_scaler', None],
    bin_width: int,
    features_log=None,
    features_bin=None,
    onehot: bool = False,
    onehot_scalar: bool = False,
    onehot_drop: Literal['first', 'if_binary', None] = 'first'
):
    """Build a ColumnTransformer (pandas output) for numeric and categorical features.

    Numeric features:

    - ``features_bin`` (subset of numeric) are handled by ``bin_method``: ``'binned'`` bins them
      into ordinal bins of ``bin_width``, ``'binned_scaler'`` bins then standardizes, ``'scaler'``
      only standardizes, and None passes them through.
    - ``features_log`` (not binned) get ``log1p`` followed by standardization.
    - Remaining numeric features are standardized, or passed through when ``bin_method`` is None.

    Categorical features are one-hot encoded if ``onehot``, one-hot encoded and standardized if
    only ``onehot_scalar``, and passed through otherwise. ``onehot_drop`` goes to ``OneHotEncoder``.
    """
    features_log = features_log or []
    features_bin = features_bin or []

    numeric_transformers = []

    if features_bin:
        if bin_method == 'binned':
            binned_pipeline = Pipeline([
                ("binning", BinningTransformer(bin_width=bin_width))
            ])
        elif bin_method == 'binned_scaler':
            binned_pipeline = Pipeline([
                ("binning", BinningTransformer(bin_width=bin_width)),
                ("scaler", ScalerWithNames())
            ])
        elif bin_method is None:
            binned_pipeline = "passthrough"
        else:
            binned_pipeline = Pipeline([("scaler", ScalerWithNames())])
        numeric_transformers.append(("binned", binned_pipeline, features_bin))

    numeric_log = [feat for feat in features_numeric if feat in features_log and feat not in features_bin]
    if numeric_log:
        log_pipeline = Pipeline([
            ("log", LogTransformer()),
            ("scaler", ScalerWithNames())
        ])
        numeric_transformers.append(("log_numeric", log_pipeline, numeric_log))

    remaining_numeric = [feat for feat in features_numeric if feat not in features_bin and feat not in features_log]
    if remaining_numeric:
        if bin_method is None:
            plain_pipeline = "passthrough"
        else:
            plain_pipeline = Pipeline([
                ("scaler", ScalerWithNames())
            ])
        numeric_transformers.append(("plain_numeric", plain_pipeline, remaining_numeric))

    if onehot:
        categorical_pipeline = Pipeline([
            ("onehot", OneHotEncoder(drop=onehot_drop, sparse_output=False))
        ])
    elif onehot_scalar:
        categorical_pipeline = Pipeline([
            ("onehot", OneHotEncoder(drop=onehot_drop, sparse_output=False)),
            ("scaler", ScalerWithNames())
        ])
    else:
        categorical_pipeline = "passthrough"

    preprocessor = ColumnTransformer(
        transformers = numeric_transformers + [("categorical", categorical_pipeline, features_categorical)],
        verbose_feature_names_out=False
    )

    preprocessor.set_output(transform="pandas")

    return preprocessor


def apply_preprocessing_pipeline(df_in, preprocessor, patient_id_col, exposure_status):
    """Fit ``preprocessor`` on ``df_in`` and return the transformed features.

    The preprocessor is always refitted. The result has the patient ID and exposure columns
    followed by the transformed columns, with a fresh RangeIndex.
    """

    preprocessor_fitted = preprocessor.fit(df_in)
    df_processed = preprocessor_fitted.transform(df_in)
    output_feature_names = preprocessor_fitted.get_feature_names_out(input_features=df_in.columns.tolist())
    df_out = pd.concat([
        df_in[[patient_id_col, exposure_status]].reset_index(drop=True),
        pd.DataFrame(df_processed, columns=output_feature_names).reset_index(drop=True)
    ], axis=1)

    return df_out


def build_propensity_preprocessor(features_numeric,
                                  features_categorical,
                                  features_log=None,
                                  features_bin=None,
                                  bin_method: Literal["scaler", 'binned', 'binned_scaler', None] = 'scaler',
                                  bin_width: int = 10,
                                  onehot_scalar: bool = False,
                                  onehot_drop: Literal['first', 'if_binary', None] = 'first'):
    """``build_preprocessing_pipeline`` with one-hot encoding always on, for the propensity model."""
    return build_preprocessing_pipeline(
        features_numeric=features_numeric,
        features_categorical=features_categorical,
        bin_method=bin_method,
        bin_width=bin_width,
        features_log=features_log,
        features_bin=features_bin,
        onehot=True,
        onehot_scalar=onehot_scalar,
        onehot_drop=onehot_drop
    )
