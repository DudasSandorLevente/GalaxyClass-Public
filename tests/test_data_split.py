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