"""Train-only metadata preprocessing and trusted artifact persistence."""

import joblib
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from Source.DatasetSplits import _save_new_artifact


FEATURE_NAMES = ("ascension", "declination", "scale", "redshift")
_KEYS = {"imputer", "scaler", "feature_names", "sklearn_version"}


def _metadata_array(metadata):
    array = np.asarray(metadata)
    if array.ndim != 2 or array.shape[1] != len(FEATURE_NAMES) or not len(array):
        raise ValueError("Expected a non-empty metadata array with four columns")
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric metadata")
    with np.errstate(over="ignore"):
        array = array.astype(np.float32, copy=False)
    if np.isinf(array).any():
        raise ValueError("Metadata contains infinite values after float32 conversion")
    if np.isnan(array).all(axis=0).any():
        raise ValueError("Metadata contains an entirely missing column")
    return array


def _validate_preprocessing(preprocessing):
    if not isinstance(preprocessing, dict) or set(preprocessing) != _KEYS:
        raise ValueError("Invalid metadata preprocessing fields")
    if preprocessing["sklearn_version"] != sklearn.__version__:
        raise ValueError("Saved scikit-learn version does not match the current version")
    if preprocessing["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Saved metadata feature order does not match")
    imputer, scaler = preprocessing["imputer"], preprocessing["scaler"]
    if not isinstance(imputer, SimpleImputer) or imputer.strategy != "median":
        raise ValueError("Expected a median SimpleImputer")
    if not isinstance(scaler, StandardScaler):
        raise ValueError("Expected a StandardScaler")
    for estimator in (imputer, scaler):
        check_is_fitted(estimator)
        if estimator.n_features_in_ != len(FEATURE_NAMES):
            raise ValueError("Expected four fitted metadata features")
    return imputer, scaler


def fit_metadata_preprocessing(train_metadata):
    """Fit on train rows only and return the four fields of the joblib payload."""
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(_metadata_array(train_metadata))
    scaler = StandardScaler().fit(imputed)
    return {
        "imputer": imputer,
        "scaler": scaler,
        "feature_names": list(FEATURE_NAMES),
        "sklearn_version": sklearn.__version__,
    }


def transform_metadata(raw_metadata, preprocessing):
    """Apply fitted estimators and return finite float32 metadata in input row order."""
    imputer, scaler = _validate_preprocessing(preprocessing)
    raw = _metadata_array(raw_metadata)
    result = scaler.transform(imputer.transform(raw))
    if result.shape != raw.shape or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Expected finite float32 transformed metadata with four columns")
    return result


def load_metadata_preprocessing(path):
    """Load and validate a trusted joblib artifact without fitting estimators."""
    preprocessing = joblib.load(path)
    _validate_preprocessing(preprocessing)
    return preprocessing


def save_metadata_preprocessing(path, preprocessing):
    """Save the fitted four-field joblib payload without overwriting."""
    _validate_preprocessing(preprocessing)
    _save_new_artifact(path, lambda stream: joblib.dump(preprocessing, stream, compress=3))
