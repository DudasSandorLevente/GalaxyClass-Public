"""In-memory RGB quality exclusions and ordered filtering of canonical splits."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from Source.DatasetSplits import _validate_splits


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
    expected = filter_quality_splits(original, labels, records)
    _validate_splits(filtered, None)
    for key, array in expected.items():
        if not np.array_equal(filtered[key], array):
            raise ValueError(f"{key}: differs from the original after documented exclusions")
