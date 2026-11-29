"""In-memory RGB quality exclusions and ordered filtering of canonical splits."""

from dataclasses import dataclass
import hashlib
from numbers import Integral

import numpy as np

from Source.DatasetSplits import _validate_splits
from Source.MetadataPreprocessing import fit_metadata_preprocessing, transform_metadata


# Stable identifiers for future quality dataset manifests.
QUALITY_RULE_VERSION = "constant-rgb-v1"
EXCLUSION_REASON = "constant_rgb"
_SPLIT_KEYS = {"train": "train", "validation": "val", "test": "test"}


@dataclass(frozen=True)
class ExclusionRecord:
    """Original zero-based split location and evidence for a constant RGB image."""

    global_index: int
    split: str
    split_position: int
    label: int
    rgb: tuple[int, int, int]
    reason: str = EXCLUSION_REASON
    rule_version: str = QUALITY_RULE_VERSION


def constant_rgb_value(image):
    """Return the constant RGB tuple, or None for a spatially varying image.

    Accept only nonempty H×W×3 uint8 NumPy arrays, as used by the HDF5 source.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or not image.size or image.dtype != np.uint8):
        raise ValueError("Expected a nonempty H×W×3 uint8 RGB image")
    if np.all(image == image[0, 0]):
        return tuple(map(int, image[0, 0]))
    return None


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def validate_exclusion_records(original, labels, records, *, read_image=None):
    """Validate records against the complete original split and source labels.

    Return records ordered by train, validation, test and original split position.
    Pass a callable taking a global index to also verify the raw RGB evidence.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("Expected a one-dimensional array of nonnegative integer labels")
    _validate_splits(original, len(labels))
    seen = set()
    ordered = []
    for record in records:
        if not isinstance(record, ExclusionRecord):
            raise ValueError("Expected an ExclusionRecord")
        index = record.global_index
        if not _integer(index) or not 0 <= index < len(labels) or index in seen:
            raise ValueError(f"Invalid or duplicate exclusion index: {index}")
        if not isinstance(record.split, str) or record.split not in _SPLIT_KEYS:
            raise ValueError(f"Unknown exclusion split: {record.split}")
        indices = original[f"{_SPLIT_KEYS[record.split]}_indices"]
        position = record.split_position
        if not _integer(position) or not 0 <= position < len(indices) or indices[position] != index:
            raise ValueError(f"Exclusion position does not match index {index}")
        if not _integer(record.label) or record.label != labels[index]:
            raise ValueError(f"Exclusion label does not match index {index}")
        if not isinstance(record.reason, str) or record.reason != EXCLUSION_REASON:
            raise ValueError(f"Unknown exclusion reason for index {index}")
        if not isinstance(record.rule_version, str) or record.rule_version != QUALITY_RULE_VERSION:
            raise ValueError(f"Unknown exclusion rule version for index {index}")
        if (not isinstance(record.rgb, tuple) or len(record.rgb) != 3
                or not all(_integer(channel) and 0 <= channel <= 255 for channel in record.rgb)):
            raise ValueError(f"Invalid exclusion RGB value for index {index}")
        if read_image is not None and constant_rgb_value(read_image(index)) != record.rgb:
            raise ValueError(f"Exclusion RGB evidence does not match image {index}")
        seen.add(index)
        ordered.append(record)
    split_order = tuple(_SPLIT_KEYS)
    return tuple(sorted(ordered, key=lambda record: (split_order.index(record.split),
                                                    record.split_position)))


def filter_quality_splits(original, labels, records):
    """Return copies filtered in original order with the original preprocessing.

    Records must be verified against their images separately. Reject an empty split.
    The resulting metadata is intermediate and retains the original fit.
    """
    records = validate_exclusion_records(original, labels, records)
    excluded = [record.global_index for record in records]
    filtered = {}
    for split in _SPLIT_KEYS.values():
        indices = original[f"{split}_indices"]
        keep = ~np.isin(indices, excluded)
        if not np.any(keep):
            raise ValueError(f"Quality exclusions leave an empty {split} split")
        filtered[f"{split}_indices"] = indices[keep]
        filtered[f"{split}_metadata"] = original[f"{split}_metadata"][keep]
    return filtered


def validate_quality_splits(filtered, original, labels, records):
    """Verify exactly the documented removals, preserved order and old metadata.

    The validated full original split and exact filtered-slice comparison establish
    index bounds, disjointness and complete coverage by active plus excluded rows.
    """
    expected = validate_quality_split_structure(filtered, original, labels, records)
    for split in _SPLIT_KEYS.values():
        key = f"{split}_metadata"
        if not np.array_equal(filtered[key], expected[key]):
            raise ValueError(f"{key}: differs from the original after documented exclusions")


def validate_quality_split_structure(filtered, original, labels, records):
    """Validate the active indices and metadata layout and return the expected intermediate splits."""
    expected = filter_quality_splits(original, labels, records)
    _validate_splits(filtered, None)
    for split in _SPLIT_KEYS.values():
        key = f"{split}_indices"
        if not np.array_equal(filtered[key], expected[key]):
            raise ValueError(f"{key}: differs from the original after documented exclusions")
    return expected


def train_indices_sha256(indices):
    """Hash the 1-D shape as a little-endian int64 count, then ordered <i8 C-order data."""
    if not isinstance(indices, np.ndarray) or indices.ndim != 1 or indices.dtype != np.int64:
        raise ValueError("Expected one-dimensional int64 train indices")
    digest = hashlib.sha256(np.asarray(indices.shape, dtype="<i8").tobytes())
    digest.update(indices.astype("<i8", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _raw_metadata(raw_metadata, labels):
    raw = np.asarray(raw_metadata)
    if raw.shape != (len(labels), 4) or raw.dtype.kind not in "iuf":
        raise ValueError("Expected canonical numeric raw metadata with shape (dataset size, 4)")
    return raw


def prepare_quality_metadata(intermediate, original, labels, records, raw_metadata):
    """Fit on retained train rows and return final splits and fitted preprocessing."""
    validate_quality_splits(intermediate, original, labels, records)
    raw = _raw_metadata(raw_metadata, labels)
    preprocessing = fit_metadata_preprocessing(raw[intermediate["train_indices"]])
    final = {}
    for split in _SPLIT_KEYS.values():
        indices = intermediate[f"{split}_indices"]
        final[f"{split}_indices"] = indices.copy()
        final[f"{split}_metadata"] = transform_metadata(raw[indices], preprocessing)
    return final, preprocessing


def validate_quality_metadata(final, original, labels, records, raw_metadata, preprocessing,
                              *, fitted_train_sha256):
    """Verify final values against the saved fit and its declared ordered train population."""
    validate_quality_split_structure(final, original, labels, records)
    raw = _raw_metadata(raw_metadata, labels)
    train = final["train_indices"]
    if fitted_train_sha256 != train_indices_sha256(train):
        raise ValueError("Fitted train indices SHA-256 mismatch")
    for split in _SPLIT_KEYS.values():
        indices = final[f"{split}_indices"]
        if not np.array_equal(transform_metadata(raw[indices], preprocessing), final[f"{split}_metadata"]):
            raise ValueError(f"{split}: transformed metadata mismatch")
    # StandardScaler can store an integral sample count as a floating-point scalar.
    seen = np.asarray(preprocessing["scaler"].n_samples_seen_)
    if seen.ndim != 0 or seen.dtype.kind not in "iuf" or seen != len(train):
        raise ValueError("Scaler fitted sample count does not match the retained train split")
