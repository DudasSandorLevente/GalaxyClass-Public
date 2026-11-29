import hashlib
import json

import h5py
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from Source import QualityArtifacts
from Source.DataHandler import DataHandler
from Source.DatasetQuality import (
    ExclusionRecord, filter_quality_splits, prepare_quality_metadata, train_indices_sha256,
    validate_quality_metadata, validate_quality_splits,
)
from Source.DatasetSplits import save_dataset_splits
from Source.MetadataPreprocessing import FEATURE_NAMES, fit_metadata_preprocessing, save_metadata_preprocessing


@pytest.fixture
def quality():
    labels = np.arange(8, dtype=np.uint8)
    raw = np.arange(32, dtype=np.float32).reshape(8, 4)
    raw[2, 1] = np.nan
    raw[[0, 3, 4, 6, 7]] += 10000
    original = {}
    for split, ids in (("train", [2, 0, 5, 1]), ("val", [4, 3]), ("test", [7, 6])):
        original[f"{split}_indices"] = np.array(ids, dtype=np.int64)
        original[f"{split}_metadata"] = np.zeros((len(ids), 4), dtype=np.float32)
    records = (ExclusionRecord(0, "train", 1, 0, (5, 5, 5)),)
    intermediate = filter_quality_splits(original, labels, records)
    return intermediate, original, labels, records, raw


def test_train_only_fit(quality, monkeypatch):
    intermediate, _, _, _, raw = quality
    old = fit_metadata_preprocessing(raw[[2, 0, 5, 1]])
    old_stats = old["scaler"].mean_.copy()
    raw_before = raw.copy()
    intermediate_before = {key: value.copy() for key, value in intermediate.items()}
    actual_fit = []

    def observe(cls):
        original = cls.fit

        def fit(self, values, *args, **kwargs):
            actual_fit.append((cls, values.copy()))
            return original(self, values, *args, **kwargs)
        monkeypatch.setattr(cls, "fit", fit)

    observe(SimpleImputer)
    observe(StandardScaler)
    final, fitted = prepare_quality_metadata(*quality)
    train = raw[[2, 5, 1]]
    assert [item[0] for item in actual_fit] == [SimpleImputer, StandardScaler]
    np.testing.assert_array_equal(actual_fit[0][1], train)
    np.testing.assert_array_equal(actual_fit[1][1], fitted["imputer"].transform(train))
    np.testing.assert_array_equal(old["scaler"].mean_, old_stats)
    np.testing.assert_array_equal(raw, raw_before)
    for key, value in intermediate_before.items():
        np.testing.assert_array_equal(intermediate[key], value)
    assert fitted["feature_names"] == list(FEATURE_NAMES)
    for key in ("train", "val", "test"):
        metadata = final[f"{key}_metadata"]
        assert metadata.dtype == np.float32 and np.isfinite(metadata).all()
    validate_quality_metadata(final, *quality[1:], fitted,
                              fitted_train_sha256=train_indices_sha256(train_indices := final["train_indices"]))
    assert len(actual_fit) == 2
    assert train_indices_sha256(train_indices) != train_indices_sha256(train_indices[::-1])
    with pytest.raises(ValueError, match="metadata"):
        validate_quality_splits(final, *quality[1:4])


@pytest.mark.parametrize("case", [
    "value", "row_order", "columns", "dtype", "shape", "inf", "missing_fit",
    "wrong_fit", "unfitted", "train_hash", "index_order", "missing_index", "features", "fit_count",
])
def test_rejects_invalid_final_metadata(quality, case):
    final, fitted = prepare_quality_metadata(*quality)
    digest = train_indices_sha256(final["train_indices"])
    if case == "value":
        final["train_metadata"][0, 1] += 1
    elif case == "row_order":
        final["train_metadata"] = final["train_metadata"][::-1]
    elif case == "columns":
        final["val_metadata"] = final["val_metadata"][:, ::-1]
    elif case == "dtype":
        final["val_metadata"] = final["val_metadata"].astype(np.float64)
    elif case == "shape":
        final["val_metadata"] = final["val_metadata"][:, :3]
    elif case == "inf":
        final["test_metadata"][0, 0] = np.inf
    elif case == "missing_fit":
        fitted = None
    elif case == "wrong_fit":
        fitted = fit_metadata_preprocessing(quality[-1][[0, 1, 2]])
    elif case == "unfitted":
        fitted["scaler"] = StandardScaler()
    elif case == "train_hash":
        digest = "0" * 64
    elif case == "index_order":
        final["train_indices"] = final["train_indices"][::-1]
    elif case == "missing_index":
        final["test_indices"] = final["test_indices"][:-1]
        final["test_metadata"] = final["test_metadata"][:-1]
    elif case == "features":
        fitted["feature_names"] = fitted["feature_names"][::-1]
    else:
        fitted["scaler"].n_samples_seen_ = 4
    message = "Scaler fitted sample count" if case == "fit_count" else None
    with pytest.raises(ValueError, match=message):
        validate_quality_metadata(final, *quality[1:], fitted, fitted_train_sha256=digest)


@pytest.mark.parametrize("sample_count", [
    3, 3.0, np.int64(3), np.float64(3.0), np.array(3), np.array(3.0),
], ids=["int", "float", "numpy-int", "numpy-float", "0d-int", "0d-float"])
def test_sample_count_accepts_exact_numeric_scalar(quality, sample_count):
    # The validator treats zero-dimensional numeric arrays as scalar values.
    final, fitted = prepare_quality_metadata(*quality)
    fitted["scaler"].n_samples_seen_ = sample_count
    validate_quality_metadata(
        final, *quality[1:], fitted, fitted_train_sha256=train_indices_sha256(final["train_indices"]),
    )


@pytest.mark.parametrize("sample_count", [
    3.5, 3.0000001, np.nan, np.inf, -np.inf, True, False, np.bool_(True),
    4.0, 0, -3, "3", np.array([3]), np.array([3, 3]), np.array(3.5),
], ids=[
    "fractional", "near-three", "nan", "positive-inf", "negative-inf",
    "true", "false", "numpy-bool", "wrong-float", "zero", "negative",
    "text", "one-element-array", "multiple-elements", "0d-fractional",
])
def test_sample_count_rejects_invalid_values(quality, sample_count):
    final, fitted = prepare_quality_metadata(*quality)
    fitted["scaler"].n_samples_seen_ = sample_count
    digest = train_indices_sha256(final["train_indices"])
    with pytest.raises(ValueError, match="Scaler fitted sample count"):
        validate_quality_metadata(final, *quality[1:], fitted, fitted_train_sha256=digest)


@pytest.mark.parametrize("sample_count", [True, np.bool_(True), np.array(True)],
                         ids=["python-bool", "numpy-bool", "0d-bool"])
def test_sample_count_rejects_boolean_even_with_one_train_row(quality, sample_count):
    _, original, labels, records, raw = quality
    records += (ExclusionRecord(2, "train", 0, 2, (5, 5, 5)),
                ExclusionRecord(5, "train", 2, 5, (5, 5, 5)))
    intermediate = filter_quality_splits(original, labels, records)
    final, fitted = prepare_quality_metadata(intermediate, original, labels, records, raw)
    assert len(final["train_indices"]) == 1
    digest = train_indices_sha256(final["train_indices"])
    validate_quality_metadata(final, original, labels, records, raw, fitted, fitted_train_sha256=digest)
    fitted["scaler"].n_samples_seen_ = sample_count
    with pytest.raises(ValueError, match="Scaler fitted sample count"):
        validate_quality_metadata(final, original, labels, records, raw, fitted, fitted_train_sha256=digest)


@pytest.fixture
def source(tmp_path, quality):
    _, original, labels, records, raw = quality
    source = tmp_path / "Galaxy10_DECals.h5"
    with h5py.File(source, "w") as file:
        file["images"] = np.full((len(labels), 2, 3, 3), 5, dtype=np.uint8)
        file["ans"] = labels
        for column, name in enumerate(("ra", "dec", "pxscale", "redshift")):
            file[name] = raw[:, column]
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    split = canonical / "dataset_splits.npz"
    joblib = canonical / "metadata_preprocessing.joblib"
    save_dataset_splits(split, original, dataset_size=len(labels))
    save_metadata_preprocessing(joblib, fit_metadata_preprocessing(raw[original["train_indices"]]))
    refs = {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("hdf5", source), (split.name, split), (joblib.name, joblib))}
    with DataHandler(tmp_path) as handler:
        yield tmp_path / "derived", handler, canonical, records, refs


def save(source):
    directory, handler, canonical, records, refs = source
    return QualityArtifacts.save_quality_artifacts(
        directory, handler, canonical, records, canonical_sha256=refs, creator_revision="1" * 40,
    )


def load(source, **kwargs):
    directory, handler, canonical, _, refs = source
    return QualityArtifacts.load_quality_artifacts(
        directory, handler, canonical, canonical_sha256=refs, **kwargs,
    )


def test_round_trip_and_no_overwrite(source, quality, monkeypatch):
    manifest = save(source)
    directory = source[0]
    contents = {file.name: file.read_bytes() for file in directory.iterdir()}
    with pytest.raises(FileExistsError):
        save(source)
    assert contents == {file.name: file.read_bytes() for file in directory.iterdir()}
    for name, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256(contents[name]).hexdigest() == digest
    assert manifest["canonical_sha256"] == source[-1]
    expected, fitted = prepare_quality_metadata(*quality)
    monkeypatch.setattr(SimpleImputer, "fit", lambda *_: pytest.fail("load called fit"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *_: pytest.fail("load called fit"))
    digest = hashlib.sha256(contents["dataset_manifest.json"]).hexdigest()
    actual, preprocessing, loaded = load(source, manifest_sha256=digest)
    assert loaded == manifest
    assert preprocessing["feature_names"] == fitted["feature_names"]
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    with pytest.raises(ValueError, match="SHA-256"):
        load(source, manifest_sha256="0" * 64)


@pytest.mark.parametrize("name", ["dataset_splits.npz", "metadata_preprocessing.joblib", "dataset_manifest.json"])
def test_missing_artifact(source, name):
    save(source)
    (source[0] / name).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        load(source)


@pytest.mark.parametrize("name", ["dataset_splits.npz", "metadata_preprocessing.joblib"])
def test_corruption_detected_before_deserialization(source, name, monkeypatch):
    save(source)
    (source[0] / name).write_bytes(b"corrupt")
    monkeypatch.setattr(QualityArtifacts, "load_metadata_preprocessing", lambda *_: pytest.fail("joblib read"))
    with pytest.raises(ValueError, match=f"SHA-256 mismatch: {name}"):
        load(source)


@pytest.mark.parametrize("case", [
    "duplicate", "nan", "nonfinite", "extra", "missing", "version", "bool_version",
    "record", "count", "canonical", "train_hash", "strategy", "feature_order", "digest",
])
def test_invalid_manifest(source, case):
    manifest = save(source)
    file = source[0] / "dataset_manifest.json"
    if case == "extra":
        manifest["extra"] = 1
    elif case == "missing":
        del manifest["creator"]
    elif case == "version":
        manifest["schema_version"] = 2
    elif case == "bool_version":
        manifest["schema_version"] = True
    elif case == "record":
        manifest["exclusions"][0]["split_position"] = 0
    elif case == "count":
        manifest["retained_count"] += 1
    elif case == "canonical":
        manifest["canonical_sha256"]["hdf5"] = "0" * 64
    elif case == "train_hash":
        manifest["preprocessing"]["fitted_train_sha256"] = "0" * 64
    elif case == "strategy":
        manifest["preprocessing"]["strategy"] = "other"
    elif case == "feature_order":
        manifest["feature_names"].reverse()
    elif case == "digest":
        manifest["artifact_sha256"]["dataset_splits.npz"] = "invalid"
    content = json.dumps(manifest)
    if case in ("duplicate", "nan", "nonfinite"):
        token = {"duplicate": "1", "nan": "NaN", "nonfinite": "1e999"}[case]
        content = '{"schema_version":' + token + "," + content[1:]
    file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load(source)


@pytest.mark.parametrize("which", ["hdf5", "dataset_splits.npz", "metadata_preprocessing.joblib"])
def test_canonical_input_hash_is_independently_checked(source, which):
    source[-1][which] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        save(source)
    assert not source[0].exists()


@pytest.mark.parametrize("publication", ["save_dataset_splits", "save_metadata_preprocessing", "_save_new_artifact"])
def test_interrupted_publication_is_incomplete(source, monkeypatch, publication):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(QualityArtifacts, publication, interrupt)
    with pytest.raises(KeyboardInterrupt):
        save(source)
    assert not (source[0] / "dataset_manifest.json").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        load(source)
    with pytest.raises(FileExistsError):
        save(source)


def test_failed_atomic_manifest_write_cleans_temporary_file(source, monkeypatch):
    def fail(*args):
        raise OSError("injected manifest serialization failure")

    monkeypatch.setattr(QualityArtifacts, "_json_bytes", fail)
    with pytest.raises(OSError, match="injected"):
        save(source)
    assert {p.name for p in source[0].iterdir()} == {"dataset_splits.npz", "metadata_preprocessing.joblib"}
    with pytest.raises(ValueError, match="Incomplete"):
        load(source)
