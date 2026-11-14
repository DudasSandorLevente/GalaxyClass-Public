import numpy as np

from Source.DataHandler import DataHandler


def test_select_random_is_reproducible(monkeypatch):

    def fake_load_dataset(self, path):
        images = np.arange(10, dtype=np.uint8).reshape(10, 1, 1, 1)
        labels = np.arange(10, dtype=float)
        metadata = np.arange(10, dtype=float)
        return (images, labels, metadata, metadata, metadata, metadata)

    monkeypatch.setattr(
        DataHandler, "_DataHandler__loadDataSet", fake_load_dataset
    )

    first = DataHandler("unused", random_state=42)
    second = DataHandler("unused", random_state=42)

    first_selection = first.selectRandom(5)
    second_selection = second.selectRandom(5)

    for first_array, second_array in zip(first_selection, second_selection):
        np.testing.assert_array_equal(
            first_array, second_array
        )

def test_select_random_without_replacement(monkeypatch):

    def fake_load_dataset(self, path):
        images = np.arange(10, dtype=np.uint8).reshape(10, 1, 1, 1)
        labels = np.arange(10, dtype=float)
        metadata = np.arange(10, dtype=float)
        return (images, labels, metadata, metadata, metadata, metadata)

    monkeypatch.setattr(
        DataHandler, "_DataHandler__loadDataSet", fake_load_dataset
    )

    handler = DataHandler("unused", random_state=42)

    images, labels, *_ = handler.selectRandom(10)

    assert len(np.unique(labels)) == 10
    assert len(images) == 10

def test_select_random_by_ids_without_replacement(monkeypatch):

    def fake_load_dataset(self, path):
        images = np.arange(10, dtype=np.uint8).reshape(10, 1, 1, 1)
        labels = np.arange(10, dtype=float)
        metadata = np.arange(10, dtype=float)
        return (images, labels, metadata, metadata, metadata,  metadata)

    monkeypatch.setattr(
        DataHandler, "_DataHandler__loadDataSet", fake_load_dataset
    )

    handler = DataHandler("unused", random_state=42)

    ids = np.arange(10)[::-1]

    images, labels, *_ = handler.selectRandomByIds(
        bottom=2, top=8, length=6, ids=ids
    )

    assert len(images) == 6
    assert len(np.unique(labels)) == 6
    np.testing.assert_array_equal(
        np.sort(labels), np.sort(ids[2:8])
    )

def test_data_handler_exposes_dataset_size(monkeypatch):

    def fake_load_dataset(self, path):
        images = np.zeros((10, 2, 2, 3), dtype=np.uint8)
        labels = np.arange(10, dtype=float)
        metadata = np.arange(10, dtype=float)
        return (images, labels, metadata, metadata, metadata, metadata)

    monkeypatch.setattr(
        DataHandler, "_DataHandler__loadDataSet", fake_load_dataset
    )

    handler = DataHandler("unused", random_state=42)

    assert handler.size == 10