"""Publish and read trusted local quality_v1 dataset artifact sets."""

from dataclasses import asdict
import hashlib
import importlib.metadata
from io import BytesIO
import json
from pathlib import Path
import re
import stat

import numpy as np

from Source.DatasetQuality import (
    QUALITY_RULE_VERSION, ExclusionRecord, filter_quality_splits, prepare_quality_metadata,
    train_indices_sha256, validate_exclusion_records, validate_quality_metadata,
)
from Source.DatasetSplits import _save_new_artifact, load_dataset_splits, save_dataset_splits
from Source.MetadataPreprocessing import (
    FEATURE_NAMES, load_metadata_preprocessing, save_metadata_preprocessing,
)


_NPZ = "dataset_splits.npz"
_JOBLIB = "metadata_preprocessing.joblib"
_MANIFEST = "dataset_manifest.json"
_REFERENCES = {"hdf5", _NPZ, _JOBLIB}
_ARTIFACTS = {_NPZ, _JOBLIB}
_SOURCE_NAMES = ("DataHandler.py", "DatasetSplits.py", "DatasetQuality.py",
                 "MetadataPreprocessing.py", "QualityArtifacts.py")
_SPLITS = {"train": "train", "validation": "val", "test": "test"}
_FIELDS = {"schema_version", "dataset_version", "quality_rule_version", "exclusions",
           "original_count", "retained_count", "original_split_counts", "retained_split_counts",
           "canonical_sha256", "artifact_sha256", "feature_names", "preprocessing",
           "libraries", "creator"}
_RECORD_FIELDS = {"global_index", "split", "split_position", "label", "rgb", "reason", "rule_version"}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _fields(value, expected):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Expected fields: {', '.join(sorted(expected))}")


def _digests(value, expected):
    _fields(value, expected)
    for digest in value.values():
        _digest(digest)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_number(token):
    raise ValueError(f"Unsupported JSON number: {token}")


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _plain_path(path, *, directory=False):
    info = path.lstat()
    matches_kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if (not matches_kind or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or (not directory and info.st_nlink != 1)):
        raise ValueError(f"Expected a plain filesystem entry: {path}")


def _read_bytes(path, expected=None):
    _plain_path(path)
    data = path.read_bytes()
    if expected is not None and _sha256(data) != _digest(expected):
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return data


def _canonical(handler, canonical_directory, references):
    _digests(references, _REFERENCES)
    if handler.get_source_sha256() != references["hdf5"]:
        raise ValueError("Canonical HDF5 SHA-256 mismatch")
    canonical_directory = Path(canonical_directory)
    split = _read_bytes(canonical_directory / _NPZ, references[_NPZ])
    _read_bytes(canonical_directory / _JOBLIB, references[_JOBLIB])
    original = load_dataset_splits(BytesIO(split), dataset_size=handler.size)
    return original, handler.get_labels(), handler.get_raw_metadata()


def _verify_records(handler, original, labels, records):
    return validate_exclusion_records(
        original, labels, records, read_image=lambda index: handler.selectByIndices([index])[0][0],
    )


def _record_dict(record):
    value = asdict(record)
    for key in ("global_index", "split_position", "label"):
        value[key] = int(value[key])
    value["rgb"] = [int(channel) for channel in record.rgb]
    return value


def _manifest_fields(original, intermediate, records, references):
    before = {name: len(original[f"{key}_indices"]) for name, key in _SPLITS.items()}
    after = {name: len(intermediate[f"{key}_indices"]) for name, key in _SPLITS.items()}
    return {
        "schema_version": 1,
        "dataset_version": "quality_v1",
        "quality_rule_version": QUALITY_RULE_VERSION,
        "exclusions": [_record_dict(record) for record in records],
        "original_count": sum(before.values()),
        "retained_count": sum(after.values()),
        "original_split_counts": before,
        "retained_split_counts": after,
        "canonical_sha256": dict(references),
        "feature_names": list(FEATURE_NAMES),
        "preprocessing": {
            "strategy": "retained-train-median-standard-scaler-v1",
            "fitted_train_sha256": train_indices_sha256(intermediate["train_indices"]),
            "fitted_sample_count": after["train"],
        },
        "libraries": {name: importlib.metadata.version(name)
                      for name in ("numpy", "scipy", "scikit-learn", "joblib", "h5py")},
    }


def _creator(revision):
    directory = Path(__file__).resolve().parent
    value = {"revision_reference": revision,
             "source_sha256": {name: _sha256((directory / name).read_bytes()) for name in _SOURCE_NAMES}}
    _validate_creator(value)
    return value


def _validate_creator(value):
    _fields(value, {"revision_reference", "source_sha256"})
    revision = value["revision_reference"]
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Expected a full Git revision reference")
    _digests(value["source_sha256"], set(_SOURCE_NAMES))


def _decode_records(value):
    if not isinstance(value, list):
        raise ValueError("Expected an exclusion list")
    records = []
    for record in value:
        _fields(record, _RECORD_FIELDS)
        if not isinstance(record["rgb"], list):
            raise ValueError("Expected an exclusion RGB list")
        records.append(ExclusionRecord(**{**record, "rgb": tuple(record["rgb"])}))
    return records


def _read_payloads(directory, manifest, original, labels, records, raw):
    hashes = manifest["artifact_sha256"]
    _digests(hashes, _ARTIFACTS)
    split_bytes = _read_bytes(directory / _NPZ, hashes[_NPZ])
    joblib_bytes = _read_bytes(directory / _JOBLIB, hashes[_JOBLIB])
    with np.load(BytesIO(split_bytes), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(original):
            raise ValueError("Expected exactly six unique quality NPZ arrays")
        final = dict(archive)
    preprocessing = load_metadata_preprocessing(BytesIO(joblib_bytes))
    validate_quality_metadata(
        final, original, labels, records, raw, preprocessing,
        fitted_train_sha256=manifest["preprocessing"]["fitted_train_sha256"],
    )
    return final, preprocessing


def save_quality_artifacts(directory, handler, canonical_directory, records, *,
                           canonical_sha256, creator_revision):
    """Fit from verified canonical inputs and publish to an exclusively new directory.

    The caller supplies the audited exclusions and a Git revision reference. Source
    bytes are hashed locally; the revision is recorded as a reference, without a
    claim that the working source matches that commit. Each file is published once.
    An interrupted set remains inspectable, and the manifest is published last.
    """
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Quality artifact destination already exists: {directory}")
    original, labels, raw = _canonical(handler, canonical_directory, canonical_sha256)
    records = _verify_records(handler, original, labels, records)
    intermediate = filter_quality_splits(original, labels, records)
    final, preprocessing = prepare_quality_metadata(intermediate, original, labels, records, raw)
    manifest = _manifest_fields(original, intermediate, records, canonical_sha256)
    manifest["creator"] = _creator(creator_revision)
    directory.mkdir()
    save_dataset_splits(directory / _NPZ, final)
    save_metadata_preprocessing(directory / _JOBLIB, preprocessing)
    manifest["artifact_sha256"] = {name: _sha256(_read_bytes(directory / name)) for name in _ARTIFACTS}
    _read_payloads(directory, manifest, original, labels, records, raw)
    handler.check_source_unchanged()
    _save_new_artifact(directory / _MANIFEST, lambda stream: stream.write(_json_bytes(manifest)))
    return manifest


def load_quality_artifacts(directory, handler, canonical_directory, *,
                           canonical_sha256, manifest_sha256=None):
    """Read a complete trusted local set against independently supplied canonical hashes.

    Supply a trusted manifest SHA-256 when available to authenticate the expected
    snapshot. Hashes stored beside joblib data do not make untrusted files safe.
    This loader verifies values and the declared population, without refitting.
    """
    directory = Path(directory)
    _plain_path(directory, directory=True)
    if {path.name for path in directory.iterdir()} != _ARTIFACTS | {_MANIFEST}:
        raise ValueError("Incomplete or unexpected quality artifact set")
    data = _read_bytes(directory / _MANIFEST, manifest_sha256)
    manifest = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys,
                          parse_constant=_invalid_number, parse_float=_invalid_number)
    _fields(manifest, _FIELDS)
    _validate_creator(manifest["creator"])
    _digests(manifest["artifact_sha256"], _ARTIFACTS)
    original, labels, raw = _canonical(handler, canonical_directory, canonical_sha256)
    records = _verify_records(handler, original, labels, _decode_records(manifest["exclusions"]))
    intermediate = filter_quality_splits(original, labels, records)
    expected = _manifest_fields(original, intermediate, records, canonical_sha256)
    for key, value in expected.items():
        if _json_bytes(manifest[key]) != _json_bytes(value):
            raise ValueError(f"Quality dataset manifest mismatch: {key}")
    final, preprocessing = _read_payloads(directory, manifest, original, labels, records, raw)
    handler.check_source_unchanged()
    return final, preprocessing, manifest
