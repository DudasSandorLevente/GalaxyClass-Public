import numpy as np
import pytest

from source.DataHandler import DataHandler
from types import SimpleNamespace
import h5py


@pytest.fixture
def indexed_source(tmp_path):
    path = tmp_path / "Galaxy10_DECals.h5"
    with h5py.File(path, "w") as data:
        data["images"] = np.arange(48, dtype=np.uint8).reshape(4, 2, 2, 3)
        data["ans"] = np.array([7, 2, 5, 9], dtype=np.uint8)
        for offset, key in enumerate(("ra", "dec", "pxscale", "redshift")):
            data[key] = np.arange(4, dtype=np.float64) + offset * 10 + 0.123456789
    return path


def test_metadata_and_labels_are_independent_and_do_not_read_images(indexed_source, monkeypatch):
    with h5py.File(indexed_source, "r") as data:
        expected_labels = data["ans"][:]
        expected_metadata = np.column_stack([data[k][:] for k in ("ra", "dec", "pxscale", "redshift")]).astype(np.float32)
    read = h5py.Dataset.__getitem__
    def guarded(self, index):
        assert self.name != "/images"
        return read(self, index)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    with DataHandler(indexed_source.parent) as handler:
        labels, metadata = handler.get_labels(), handler.get_raw_metadata()
        np.testing.assert_array_equal(labels, expected_labels, strict=True)
        np.testing.assert_array_equal(metadata, expected_metadata, strict=True)
        labels[:] = 0
        metadata[:] = 0
        np.testing.assert_array_equal(handler.get_labels(), expected_labels, strict=True)
        np.testing.assert_array_equal(handler.get_raw_metadata(), expected_metadata, strict=True)


def test_select_by_indices_preserves_full_hdf5_pairing(indexed_source):
    indices = [3, 0, 3, 1]
    with DataHandler(indexed_source.parent) as handler, h5py.File(indexed_source, "r") as data:
        selected = handler.selectByIndices(indices)
        assert len(selected) == 6
        for actual, key in zip(selected, ("images", "ans", "ra", "dec", "pxscale", "redshift"), strict=True):
            expected = np.stack([data[key][index] for index in indices])
            np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("indices,error", [([[0]], ValueError), ([-1], IndexError), ([4], IndexError)])
def test_select_by_indices_rejects_wrong_shape_or_range(indexed_source, indices, error):
    with DataHandler(indexed_source.parent) as handler, pytest.raises(error):
        handler.selectByIndices(indices)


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

    first._h5_file = SimpleNamespace(id=SimpleNamespace(valid=True))
    second._h5_file = SimpleNamespace(id=SimpleNamespace(valid=True))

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
    handler._h5_file = SimpleNamespace(id=SimpleNamespace(valid=True))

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
    handler._h5_file = SimpleNamespace(id=SimpleNamespace(valid=True))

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

def test_data_handler_does_not_load_all_images_on_init(tmp_path, monkeypatch):

    import h5py
    from source.DataHandler import DataHandler

    dataset_path = tmp_path / "galaxy"
    dataset_path.mkdir()

    with h5py.File(dataset_path / "Galaxy10_DECals.h5", "w") as file:
        file.create_dataset("images", data=np.zeros((3, 4, 4, 3)))
        for name in ("ans", "ra", "dec", "pxscale", "redshift"):
            file.create_dataset(name, data=np.zeros(3))

    original_array = np.array

    def tracked_array(obj, *args, **kwargs):
        if isinstance(obj, h5py.Dataset) and obj.name == "/images":
            raise AssertionError("All images loaded during initialization")
        return original_array(obj, *args, **kwargs)

    monkeypatch.setattr(np, "array", tracked_array)

    handler = DataHandler(str(dataset_path))

    assert handler.size == 3

def test_data_handler_close_releases_hdf5_file(tmp_path):

    import h5py
    from source.DataHandler import DataHandler

    dataset_path = tmp_path / "galaxy"
    dataset_path.mkdir()

    with h5py.File(dataset_path / "Galaxy10_DECals.h5", "w") as file:
        file.create_dataset("images", data=np.zeros((3, 4, 4, 3)))
        for name in ("ans", "ra", "dec", "pxscale", "redshift"):
            file.create_dataset(name, data=np.zeros(3))

    handler = DataHandler(str(dataset_path))

    assert handler._h5_file.id.valid

    handler.close()

    assert not handler._h5_file.id.valid

def test_data_handler_context_manager_closes_file(tmp_path):

    import h5py
    from source.DataHandler import DataHandler

    dataset_path = tmp_path / "galaxy"
    dataset_path.mkdir()

    with h5py.File(dataset_path / "Galaxy10_DECals.h5", "w") as file:
        file.create_dataset("images", data=np.zeros((3, 4, 4, 3)))
        for name in ("ans", "ra", "dec", "pxscale", "redshift"):
            file.create_dataset(name, data=np.zeros(3))

    with DataHandler(str(dataset_path)) as handler:
        assert handler.size == 3
        assert handler._h5_file.id.valid

    assert not handler._h5_file.id.valid

def test_data_handler_context_manager_closes_file_on_exception(tmp_path):

    import h5py
    from source.DataHandler import DataHandler

    dataset_path = tmp_path / "galaxy"
    dataset_path.mkdir()

    with h5py.File(dataset_path / "Galaxy10_DECals.h5", "w") as file:
        file.create_dataset("images", data=np.zeros((3, 4, 4, 3)))
        for name in ("ans", "ra", "dec", "pxscale", "redshift"):
            file.create_dataset(name, data=np.zeros(3))

    with pytest.raises(RuntimeError, match="Processing failed"):
        with DataHandler(str(dataset_path)) as handler:
            assert handler._h5_file.id.valid
            raise RuntimeError("Processing failed")

    assert not handler._h5_file.id.valid

def test_data_handler_rejects_selection_after_close(tmp_path):

    import h5py
    from source.DataHandler import DataHandler

    dataset_path = tmp_path / "galaxy"
    dataset_path.mkdir()

    with h5py.File(dataset_path / "Galaxy10_DECals.h5", "w") as file:
        file.create_dataset("images", data=np.zeros((3, 4, 4, 3)))
        for name in ("ans", "ra", "dec", "pxscale", "redshift"):
            file.create_dataset(name, data=np.zeros(3))

    handler = DataHandler(str(dataset_path))
    handler.close()

    with pytest.raises(RuntimeError, match="DataHandler is closed"):
        handler.selectTests(np.array([0]))
