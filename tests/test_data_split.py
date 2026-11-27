import numpy as np

from Source.DataHandler import split_dataset_indices


def test_train_and_test_indices_do_not_overlap():

    random_state = 42
    data_size = 100
    train_size = 70

    rng = np.random.default_rng(random_state)
    ids = rng.permutation(data_size)

    train_ids = ids[:train_size]
    test_ids = ids[train_size:]

    assert len(np.intersect1d(train_ids, test_ids)) == 0
    assert len(np.union1d(train_ids, test_ids)) == data_size

def test_split_dataset_indices_is_reproducible():

    train1, test1 = split_dataset_indices(
        data_size=100,
        train_size=70,
        random_state=42,
    )

    train2, test2 = split_dataset_indices(
        data_size=100,
        train_size=70,
        random_state=42,
    )

    assert len(train1) == 70
    assert len(test1) == 30

    np.testing.assert_array_equal(train1, train2)
    np.testing.assert_array_equal(test1, test2)

    assert len(np.intersect1d(train1, test1)) == 0
    np.testing.assert_array_equal(
        np.sort(np.concatenate([train1, test1])), np.arange(100)
    )

import pytest
from sklearn.model_selection import train_test_split

from Source.DatasetSplits import create_stratified_split_indices, load_dataset_splits, save_dataset_splits
import Source.DatasetSplits as splits_module


def test_three_way_split_matches_ordered_sklearn_reference():
    labels = np.repeat([0, 1, 2], [20, 30, 50])
    train, remaining = train_test_split(np.arange(100), test_size=.30, random_state=160, stratify=labels)
    val, test = train_test_split(remaining, test_size=.50, random_state=160, stratify=labels[remaining])
    actual = create_stratified_split_indices(labels)
    repeat = create_stratified_split_indices(labels)
    for indices, expected, again, size in zip(actual, (train, val, test), repeat, (70, 15, 15), strict=True):
        assert indices.dtype == np.int64
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(indices, again)
        assert indices.size == size
        np.testing.assert_allclose(np.bincount(labels[indices]) / size, [.2, .3, .5], atol=1 / size)
    np.testing.assert_array_equal(np.sort(np.concatenate(actual)), np.arange(100))


@pytest.mark.parametrize("labels", [[], [[0, 1]], [0, 0, 0, 1]])
def test_three_way_split_rejects_invalid_labels(labels):
    with pytest.raises(ValueError):
        create_stratified_split_indices(labels)


@pytest.fixture
def splits():
    result = {}
    for name, ids in (("train", [2, 0]), ("val", [1]), ("test", [3])):
        result[f"{name}_indices"] = np.array(ids, dtype=np.int64)
        result[f"{name}_metadata"] = np.repeat(np.array(ids, dtype=np.float32)[:, None], 4, axis=1)
    return result


def test_split_artifact_round_trip_and_legacy_format(splits, tmp_path):
    legacy, current = tmp_path / "legacy.npz", tmp_path / "new.npz"
    np.savez_compressed(legacy, **splits)
    save_dataset_splits(current, splits, dataset_size=4)
    for path in (legacy, current):
        loaded = load_dataset_splits(path, dataset_size=4)
        assert loaded.keys() == splits.keys()
        for key in splits:
            np.testing.assert_array_equal(loaded[key], splits[key], strict=True)


@pytest.mark.parametrize("key,value,size,message", [
    ("test_metadata", None, 4, "six"),
    ("train_indices", np.array([[2, 0]], dtype=np.int64), 4, "one-dimensional"),
    ("train_indices", np.array([2, 0], dtype=np.int32), 4, "int64"),
    ("train_indices", np.array([2, 2], dtype=np.int64), 4, "duplicate"),
    ("train_indices", np.array([2, -1], dtype=np.int64), None, "range"),
    ("train_indices", np.array([2, 4], dtype=np.int64), 4, "range"),
    ("train_indices", np.array([2, 1], dtype=np.int64), 4, "overlap"),
    ("train_metadata", np.zeros((2, 3), dtype=np.float32), 4, "metadata"),
    ("train_metadata", np.zeros((1, 4), dtype=np.float32), 4, "metadata"),
    ("train_metadata", np.zeros((2, 4), dtype=np.float64), 4, "metadata"),
    ("train_metadata", np.full((2, 4), np.nan, dtype=np.float32), 4, "finite"),
    ("train_indices", np.array([2, 0], dtype=np.int64), 5, "cover"),
])
def test_load_rejects_invalid_split(splits, tmp_path, key, value, size, message):
    if value is None:
        del splits[key]
    else:
        splits[key] = value
    path = tmp_path / "invalid.npz"
    np.savez_compressed(path, **splits)
    with pytest.raises(ValueError, match=message):
        load_dataset_splits(path, dataset_size=size)


@pytest.mark.parametrize("mode", ["exists", "race", "failed_write"])
def test_npz_save_protects_target_and_cleans_up(splits, tmp_path, monkeypatch, mode):
    path = tmp_path / "splits.npz"
    save = np.savez_compressed
    if mode == "exists":
        path.write_bytes(b"existing")
    else:
        def intercepted(stream, **arrays):
            save(stream, **arrays)
            if mode == "race":
                path.write_bytes(b"existing")
            else:
                raise RuntimeError("write failed")
        monkeypatch.setattr(splits_module.np, "savez_compressed", intercepted)
    error = RuntimeError if mode == "failed_write" else FileExistsError
    with pytest.raises(error):
        save_dataset_splits(path, splits, dataset_size=4)
    if mode == "failed_write":
        assert not list(tmp_path.iterdir())
    else:
        assert path.read_bytes() == b"existing" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("train_size", [-1, 0, 100, 101])
def test_split_dataset_indices_rejects_invalid_train_size(train_size):

    with pytest.raises(ValueError, match="train_size must be between 1 and data_size - 1",):
        split_dataset_indices(
            data_size=100,
            train_size=train_size,
            random_state=42,
        )

@pytest.mark.parametrize("data_size", [-10, 0, 1])
def test_split_dataset_indices_rejects_invalid_data_size(data_size):

    with pytest.raises(ValueError, match="data_size must be at least 2",):
        split_dataset_indices(
            data_size=data_size,
            train_size=1,
            random_state=42,
        )
