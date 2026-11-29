from dataclasses import replace

import cv2
import numpy as np
import pytest

from Source.DatasetQuality import (
    ExclusionRecord, constant_rgb_value, filter_quality_splits,
    validate_exclusion_records, validate_quality_splits,
)
from Source.DatasetSplits import save_dataset_splits


@pytest.mark.parametrize("rgb", [(32, 32, 32), (4, 17, 95), (0, 0, 0), (255, 255, 255)])
def test_constant_images(rgb):
    image = np.full((3, 4, 3), rgb, dtype=np.uint8)
    before = image.copy()
    assert constant_rgb_value(image) == constant_rgb_value(image) == rgb
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("pixel", [(33, 33, 33), (32, 32, 33), (33, 32, 32)])
def test_one_changed_pixel(pixel):
    image = np.full((3, 4, 3), 32, dtype=np.uint8)
    image[0, 1] = pixel
    assert constant_rgb_value(image) is None


def test_low_contrast_and_constant_grayscale_are_not_excluded():
    image = np.full((3, 4, 3), 32, dtype=np.uint8)
    image[:, :2] = (33, 33, 33)
    assert constant_rgb_value(image) is None
    image[:, :2] = (33, 32, 32)
    assert np.unique(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)).size == 1
    assert constant_rgb_value(image) is None


@pytest.mark.parametrize("image", [
    np.zeros((3, 4), dtype=np.uint8), np.zeros((3, 4, 4), dtype=np.uint8),
    np.zeros((0, 4, 3), dtype=np.uint8), np.zeros((3, 4, 3), dtype=np.float32),
])
def test_rejects_invalid_image(image):
    with pytest.raises(ValueError, match="uint8 RGB"):
        constant_rgb_value(image)


@pytest.fixture
def dataset():
    original = {}
    for split, indices in (("train", [5, 1, 8, 0]), ("val", [6, 2, 4]), ("test", [9, 7, 3])):
        original[f"{split}_indices"] = np.array(indices, dtype=np.int64)
        original[f"{split}_metadata"] = np.array(indices, dtype=np.float32)[:, None] + np.arange(4, dtype=np.float32)
    return original, np.arange(10, dtype=np.uint8)


def record(index, split, position):
    return ExclusionRecord(index, split, position, index, (32, 32, 32))


@pytest.mark.parametrize("changes,message", [
    ({"global_index": True}, "index"), ({"global_index": 10}, "index"),
    ({"split": "val"}, "split"), ({"split_position": 1}, "position"),
    ({"label": 3}, "label"), ({"label": 5.0}, "label"),
    ({"reason": "unknown"}, "reason"), ({"rule_version": "unknown"}, "version"),
    ({"rgb": (32, 32, 256)}, "RGB"), ({"rgb": (32, 32, True)}, "RGB"),
])
def test_rejects_invalid_record(dataset, changes, message):
    original, labels = dataset
    with pytest.raises(ValueError, match=message):
        validate_exclusion_records(original, labels, [replace(record(5, "train", 0), **changes)])


def test_record_order_and_source_evidence(dataset):
    original, labels = dataset
    items = [record(5, "train", 0), record(0, "train", 3), record(2, "validation", 1)]
    image = np.full((2, 2, 3), 32, dtype=np.uint8)
    assert validate_exclusion_records(original, labels, reversed(items), read_image=lambda _: image) == tuple(items)
    with pytest.raises(ValueError, match="duplicate"):
        validate_exclusion_records(original, labels, items + items[:1])
    for pixel in (33, 0):
        image[0, 0] = pixel
        with pytest.raises(ValueError, match="RGB evidence"):
            validate_exclusion_records(original, labels, items, read_image=lambda _: image)


@pytest.mark.parametrize("items", [
    [], [record(8, "train", 2)],
    [record(0, "train", 3), record(8, "train", 2), record(5, "train", 0)],
    [record(6, "validation", 0), record(3, "test", 2), record(1, "train", 1)],
])
def test_order_metadata_and_input_preservation(dataset, items):
    original, labels = dataset
    before = {key: value.copy() for key, value in original.items()}
    filtered = filter_quality_splits(original, labels, items)
    validate_quality_splits(filtered, original, labels, items)
    for split in ("train", "val", "test"):
        indices = original[f"{split}_indices"]
        keep = [i for i, index in enumerate(indices) if index not in {r.global_index for r in items}]
        for kind in ("indices", "metadata"):
            key = f"{split}_{kind}"
            np.testing.assert_array_equal(filtered[key], before[key][keep])
            np.testing.assert_array_equal(original[key], before[key])
            assert not np.shares_memory(filtered[key], original[key])


@pytest.mark.parametrize("case", [
    "missing", "duplicate", "excluded", "out_of_range", "wrong_dtype", "swap_split",
    "wrong_order", "wrong_shape", "wrong_metadata_dtype", "nonfinite", "wrong_metadata",
])
def test_invalid_filtered_split(dataset, case):
    original, labels = dataset
    records = [record(5, "train", 0)]
    filtered = filter_quality_splits(original, labels, records)
    indices, metadata = filtered["train_indices"], filtered["train_metadata"]
    if case == "missing":
        filtered["train_indices"], filtered["train_metadata"] = indices[1:], metadata[1:]
    elif case == "duplicate":
        indices[0] = indices[1]
    elif case == "excluded":
        indices[0] = 5
    elif case == "out_of_range":
        indices[0] = 10
    elif case == "wrong_dtype":
        filtered["train_indices"] = indices.astype(np.int32)
    elif case == "swap_split":
        indices[0], filtered["val_indices"][0] = filtered["val_indices"][0], indices[0]
    elif case == "wrong_order":
        filtered["train_indices"], filtered["train_metadata"] = indices[::-1], metadata[::-1]
    elif case == "wrong_shape":
        filtered["train_metadata"] = metadata[:, :3]
    elif case == "wrong_metadata_dtype":
        filtered["train_metadata"] = metadata.astype(np.float64)
    elif case == "nonfinite":
        metadata[0, 0] = np.inf
    else:
        metadata[0, 0] += 1
    with pytest.raises(ValueError):
        validate_quality_splits(filtered, original, labels, records)


def test_rejects_empty_split_and_retains_canonical_contract(dataset, tmp_path):
    original, labels = dataset
    items = [record(int(index), "train", pos) for pos, index in enumerate(original["train_indices"])]
    with pytest.raises(ValueError, match="empty train"):
        filter_quality_splits(original, labels, items)
    filtered = filter_quality_splits(original, labels, items[:1])
    with pytest.raises(ValueError, match="complete dataset"):
        save_dataset_splits(tmp_path / "filtered.npz", filtered, dataset_size=len(labels))
