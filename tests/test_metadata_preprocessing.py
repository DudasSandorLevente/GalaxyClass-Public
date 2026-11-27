import joblib
import numpy as np
import pytest
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from Source.MetadataPreprocessing import (
    fit_metadata_preprocessing, load_metadata_preprocessing,
    save_metadata_preprocessing, transform_metadata,
)


@pytest.fixture
def train():
    return np.array([[4, 3, 2, .15], [3, np.nan, 9, .2], [0, 5, np.nan, .3]])


def test_matches_historical_train_only_pipeline(train, monkeypatch):
    validation = np.array([[70, 65, 20, .8], [60, np.nan, 40, .7]])
    test = np.array([[-6, 10, np.nan, .4], [-4, -6, -7, .5]])
    actual = fit_metadata_preprocessing(train)
    assert actual["feature_names"] == ["ascension", "declination", "scale", "redshift"]
    reference_imputer = SimpleImputer(strategy="median")
    imputed = reference_imputer.fit_transform(train.astype(np.float32))
    reference_scaler = StandardScaler().fit(imputed)
    np.testing.assert_array_equal(actual["imputer"].statistics_, [3, 4, 5.5, np.float32(.2)])
    np.testing.assert_array_equal(actual["scaler"].mean_, reference_scaler.mean_)
    before = joblib.hash(actual)
    for estimator in (SimpleImputer, StandardScaler):
        for name in ("fit", "fit_transform", "partial_fit"):
            if hasattr(estimator, name):
                monkeypatch.setattr(estimator, name, lambda *args, **kwargs: pytest.fail("Unexpected fit"))
    for raw in (train, validation, test):
        expected = reference_scaler.transform(reference_imputer.transform(raw.astype(np.float32)))
        result = transform_metadata(raw, actual)
        np.testing.assert_array_equal(result, expected, strict=True)
        assert result.dtype == np.float32 and np.isfinite(result).all()
    assert joblib.hash(actual) == before


@pytest.mark.parametrize("raw,message", [
    ([1, 2, 3, 4], "four columns"),
    ([[1, 2, 3]], "four columns"),
    (np.zeros((0, 4)), "non-empty"),
    ([["a", "b", "c", "d"]], "numeric"),
    ([[1, 2, 3, np.inf]], "infinite"),
    ([[1, 2, 3, 1e100]], "infinite"),
    ([[1, 2, 3, np.nan]], "missing column"),
])
def test_fit_and_transform_reject_invalid_metadata(train, raw, message):
    preprocessing = fit_metadata_preprocessing(train)
    with pytest.raises(ValueError, match=message):
        fit_metadata_preprocessing(raw)
    with pytest.raises(ValueError, match=message):
        transform_metadata(raw, preprocessing)


def test_joblib_round_trip_and_historical_payload(train, tmp_path, monkeypatch):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler().fit(imputer.fit_transform(train.astype(np.float32)))
    payload = dict(imputer=imputer, scaler=scaler, feature_names=["ascension", "declination", "scale", "redshift"],
                   sklearn_version=sklearn.__version__)
    path, legacy = tmp_path / "new.joblib", tmp_path / "legacy.joblib"
    joblib.dump(payload, legacy, compress=3)
    save_metadata_preprocessing(path, payload)
    monkeypatch.setattr(SimpleImputer, "fit", lambda *args: pytest.fail("Load called fit"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args: pytest.fail("Load called fit"))
    for candidate in (path, legacy):
        actual = load_metadata_preprocessing(candidate)
        assert actual.keys() == payload.keys()
        np.testing.assert_array_equal(transform_metadata(train, actual), transform_metadata(train, payload), strict=True)


@pytest.mark.parametrize("field,value,error,message", [
    ("imputer", None, ValueError, "fields"),
    ("imputer", StandardScaler(), ValueError, "SimpleImputer"),
    ("scaler", SimpleImputer(), ValueError, "StandardScaler"),
    ("scaler", StandardScaler(), NotFittedError, "not fitted"),
    ("feature_names", ["redshift", "scale", "declination", "ascension"], ValueError, "feature order"),
    ("sklearn_version", "0.0", ValueError, "version"),
    ("scaler", StandardScaler().fit([[0, 1, 2]]), ValueError, "four fitted"),
])
def test_rejects_invalid_joblib_payload(train, tmp_path, field, value, error, message):
    payload = fit_metadata_preprocessing(train)
    if value is None:
        del payload[field]
    else:
        payload[field] = value
    path = tmp_path / "bad.joblib"
    joblib.dump(payload, path)
    with pytest.raises(error, match=message):
        load_metadata_preprocessing(path)


@pytest.mark.parametrize("mode", ["exists", "race", "failed_write"])
def test_joblib_save_protects_target_and_cleans_up(train, tmp_path, monkeypatch, mode):
    path = tmp_path / "metadata.joblib"
    dump = joblib.dump
    if mode == "exists":
        path.write_bytes(b"existing")
    else:
        def intercepted(payload, stream, **kwargs):
            dump(payload, stream, **kwargs)
            if mode == "race":
                path.write_bytes(b"existing")
            else:
                raise RuntimeError("write failed")
        monkeypatch.setattr(joblib, "dump", intercepted)
    error = RuntimeError if mode == "failed_write" else FileExistsError
    with pytest.raises(error):
        save_metadata_preprocessing(path, fit_metadata_preprocessing(train))
    if mode == "failed_write":
        assert not list(tmp_path.iterdir())
    else:
        assert path.read_bytes() == b"existing" and list(tmp_path.iterdir()) == [path]
