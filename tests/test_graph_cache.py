import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

import Source.DataHandler as data_module
import Source.GalaxyGraphBuilder as builder
from Source.BatchAwareSampler import BatchAwareSampler
from Source.CachedGalaxyDataset import CachedGalaxyDataset
from Source.DataHandler import DataHandler
from Source.GraphDataset import create_pyg_graph


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    path = directory / "Galaxy10_DECals.h5"
    with h5py.File(path, "w") as data:
        data["images"] = np.arange(48, dtype=np.uint8).reshape(4, 2, 2, 3)
        data["ans"] = np.arange(4, dtype=np.uint8)
        for name in ("ra", "dec", "pxscale", "redshift"):
            data[name] = np.arange(4, dtype=np.float64)
    return path


def build_graphs(images, labels, metadata, **params):
    assert set(params) == {"neuron_count", "blur", "bottom", "top", "window_half_size", "density_window"}
    weight = np.array([[0, 0], [1, 1]])
    connection = np.array([[0, 1], [1, 0]])
    return [
        create_pyg_graph(weight, connection, np.column_stack((weight, [image[0, 0, 0], 1])),
                         image.shape, row, label)
        for image, label, row in zip(images, labels, metadata, strict=True)
    ]


@pytest.fixture
def inputs():
    return np.array([2, 0, 1]), np.arange(12, dtype=np.float32).reshape(3, 4)


@pytest.fixture
def cache(source, inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "build_galaxy_dataset", build_graphs)
    directory = tmp_path / "cache"
    indices, metadata = inputs
    with DataHandler(source.parent) as handler:
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=2)
        fingerprint = builder.create_cache_fingerprint(
            indices, metadata, 2, {}, source_sha256=handler.get_source_sha256(),
        )
    return directory, fingerprint


def snapshot(directory):
    return {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in directory.iterdir()}


def forbid_load(monkeypatch):
    def unexpected_load(*args, **kwargs):
        pytest.fail("Batch was deserialized before configuration validation")
    monkeypatch.setattr(torch, "load", unexpected_load)


def test_source_sha256_reference_and_identical_copy(source, tmp_path):
    copied = tmp_path / "copy" / source.name
    copied.parent.mkdir()
    shutil.copyfile(source, copied)
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    for path in (source, copied):
        with DataHandler(path.parent) as handler:
            assert handler.get_source_sha256() == expected
            assert handler.selectByIndices([2, 0])[1].tolist() == [2, 0]


def test_one_source_hash_per_handler_across_batches_and_splits(source, inputs, tmp_path, monkeypatch):
    hashes = 0
    def tracked_hash():
        nonlocal hashes
        hashes += 1
        return hashlib.new("sha256")
    monkeypatch.setattr(data_module, "hashlib", SimpleNamespace(sha256=tracked_hash))
    monkeypatch.setattr(builder, "build_galaxy_dataset", build_graphs)
    indices, metadata = inputs
    with DataHandler(source.parent) as handler:
        assert hashes == 0
        for name, order in (("train", slice(None)), ("test", slice(-1, None))):
            builder.build_and_cache_dataset(handler, indices[order], metadata[order],
                                            tmp_path / name, batch_size=2)
        assert hashes == 1
    with DataHandler(source.parent) as handler:
        handler.get_source_sha256()
        assert hashes == 2


@pytest.mark.parametrize("field", ["images", "ans"])
def test_same_filename_changed_content_rejected(source, inputs, cache, monkeypatch, field):
    directory, fingerprint = cache
    before = snapshot(directory)
    original_id = hashlib.sha256(source.read_bytes()).hexdigest()
    with h5py.File(source, "r+") as data:
        key = (0, 0, 0, 0) if field == "images" else 0
        data[field][key] = int(data[field][key]) + 1
    forbid_load(monkeypatch)
    indices, metadata = inputs
    with DataHandler(source.parent) as handler:
        source_id = handler.get_source_sha256()
        assert source_id != original_id
        changed = builder.create_cache_fingerprint(indices, metadata, 2, {}, source_sha256=source_id)
        assert changed != fingerprint
        with pytest.raises(ValueError, match="Cache configuration mismatch"):
            builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=2)
    for load in (builder.load_cached_dataset, CachedGalaxyDataset):
        with pytest.raises(ValueError, match="Cache configuration mismatch"):
            load(directory, expected_fingerprint=changed)
    assert snapshot(directory) == before


def test_open_source_detects_changed_stat(source):
    with DataHandler(source.parent) as handler:
        handler.get_source_sha256()
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
        with pytest.raises(RuntimeError, match="changed or was replaced"):
            handler.get_source_sha256()


def test_open_source_rejects_replaced_directory_entry(source, tmp_path, monkeypatch):
    replacement = tmp_path / source.name
    shutil.copy2(source, replacement)
    replacement_stat = replacement.stat()
    with DataHandler(source.parent) as handler:
        handler.get_source_sha256()
        stat = Path.stat

        # Simulate a directory-entry swap even on Windows, where the open
        # stream normally prevents replacing the file itself.
        def replaced_stat(path, *args, **kwargs):
            if path == source:
                return replacement_stat
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", replaced_stat)
        with pytest.raises(RuntimeError, match="changed or was replaced"):
            handler.get_source_sha256()


def test_fingerprint_uses_effective_parameters_and_normalized_arrays(inputs):
    indices, metadata = inputs
    source_id = "a" * 64
    kwargs = {"source_sha256": source_id}
    expected = builder.create_cache_fingerprint(indices, metadata, 2, {}, **kwargs)
    explicit = dict(blur=5, bottom=50, density_window=4, top=255, window_half_size=4, neuron_count=80)
    assert expected == builder.create_cache_fingerprint(
        indices.astype("int32"), metadata.astype("float64"), 2, explicit, **kwargs,
    )
    assert expected == builder.create_cache_fingerprint(indices, metadata, 2, dict(reversed(list(explicit.items()))), **kwargs)
    with pytest.raises(TypeError, match="source_sha256"):
        builder.create_cache_fingerprint(indices, metadata, 2, {})
    for invalid in (None, "z" * 64, "a" * 63):
        with pytest.raises(ValueError, match="HDF5 SHA-256"):
            builder.create_cache_fingerprint(indices, metadata, 2, {}, source_sha256=invalid)


@pytest.mark.parametrize("change", ["split", "order", "metadata", "params", "batch_size"])
def test_build_rejects_configuration_changes(source, inputs, cache, monkeypatch, change):
    directory, _ = cache
    before = snapshot(directory)
    forbid_load(monkeypatch)
    indices, metadata = inputs
    params = {}
    size = 2
    if change == "split":
        indices = np.array([3, 0, 1])
    elif change == "order":
        indices = indices[::-1]
    elif change == "metadata":
        metadata = metadata + 1
    elif change == "params":
        params = {"neuron_count": 40}
    else:
        size = 3
    with DataHandler(source.parent) as handler, pytest.raises(ValueError, match="Cache configuration mismatch"):
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=size, **params)
    assert snapshot(directory) == before


def test_resume_skips_existing_batches_and_rebuilds_missing_only(source, inputs, cache, monkeypatch):
    directory, _ = cache
    before = snapshot(directory)
    indices, metadata = inputs
    with DataHandler(source.parent) as handler:
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=2, blur=5)
        assert snapshot(directory) == before
        (directory / "batch_00001.pt").unlink()
        selections = []
        select = handler.selectByIndices
        def track(indices):
            selections.append(indices.tolist())
            return select(indices)
        monkeypatch.setattr(handler, "selectByIndices", track)
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=2)
    after = snapshot(directory)
    assert selections == [[1]]
    assert after.keys() == before.keys()
    for name in ("config.json", "batch_00000.pt"):
        assert after[name] == before[name]


def test_full_lazy_short_batch_and_lru_agree(cache, inputs):
    directory, fingerprint = cache
    full = builder.load_cached_dataset(directory, expected_fingerprint=fingerprint)
    lazy = CachedGalaxyDataset(directory, expected_fingerprint=fingerprint)
    indices, metadata = inputs
    assert len(full) == len(lazy) == 3 and lazy.batch_count == 2
    sampler = BatchAwareSampler(lazy)
    assert sorted(sampler) == [0, 1, 2]
    assert lazy.cache_load_count == 0
    for position in (0, 1, 2, 0):
        actual, expected = lazy[position], full[position]
        for key in ("x", "edge_index", "metadata", "y"):
            assert torch.equal(actual[key], expected[key])
        assert actual.y.item() == indices[position]
        np.testing.assert_array_equal(actual.metadata.numpy(), metadata[position:position+1], strict=True)
    assert (lazy.cached_batch_ids, lazy.cache_load_count, lazy.cache_hit_count) == ((0,), 3, 1)


@pytest.mark.parametrize("field,value,message", [
    ("format_version", None, "Unsupported cache format"),
    ("format_version", 3, "Unsupported cache format"),
    ("format_version", 2.0, "Unsupported cache format"),
    ("source_sha256", None, "HDF5 SHA-256"),
    ("source_sha256", "bad", "HDF5 SHA-256"),
    ("fingerprint", None, "Cache fingerprint"),
    ("fingerprint", "b" * 64, "Cache configuration mismatch"),
    ("batch_size", True, "Invalid cache batch_size"),
    ("galaxy_count", -1, "Invalid cache galaxy_count"),
    ("graph_params", {}, "Invalid cache graph_params"),
    ("__json__", "{invalid", "Invalid cache JSON"),
])
def test_invalid_configs_rejected_before_deserialization(source, inputs, cache, monkeypatch, field, value, message):
    directory, fingerprint = cache
    path = directory / "config.json"
    config = json.loads(path.read_bytes())
    if field == "__json__":
        path.write_text(value, encoding="utf-8")
    else:
        if value is None:
            del config[field]
        else:
            config[field] = value
        path.write_text(json.dumps(config), encoding="utf-8")
    before = snapshot(directory)
    forbid_load(monkeypatch)
    for load in (builder.load_cached_dataset, CachedGalaxyDataset):
        with pytest.raises(ValueError, match=message):
            load(directory, expected_fingerprint=fingerprint)
    indices, metadata = inputs
    with DataHandler(source.parent) as handler, pytest.raises(ValueError, match=message):
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=2)
    assert snapshot(directory) == before


def test_load_requires_external_fingerprint_and_complete_files(cache, monkeypatch):
    directory, fingerprint = cache
    forbid_load(monkeypatch)
    for load in (builder.load_cached_dataset, CachedGalaxyDataset):
        with pytest.raises(TypeError, match="expected_fingerprint"):
            load(directory)
        with pytest.raises(ValueError, match="Expected fingerprint"):
            load(directory, expected_fingerprint="")
    (directory / "batch_00001.pt").unlink()
    for load in (builder.load_cached_dataset, CachedGalaxyDataset):
        with pytest.raises(FileNotFoundError, match="Missing cache batch"):
            load(directory, expected_fingerprint=fingerprint)
    (directory / "config.json").unlink()
    for load in (builder.load_cached_dataset, CachedGalaxyDataset):
        with pytest.raises(FileNotFoundError, match="config.json"):
            load(directory, expected_fingerprint=fingerprint)


def test_wrong_short_batch_size_is_rejected_when_loaded(cache):
    directory, fingerprint = cache
    torch.save([], directory / "batch_00001.pt")
    with pytest.raises(ValueError, match="expected a list of 1 graphs"):
        builder.load_cached_dataset(directory, expected_fingerprint=fingerprint)
    lazy = CachedGalaxyDataset(directory, expected_fingerprint=fingerprint)
    assert lazy.cache_load_count == 0
    lazy[0]
    with pytest.raises(ValueError, match="expected a list of 1 graphs"):
        lazy[2]
    assert lazy.cache_load_count == 1 and lazy.cached_batch_ids == (0,)


def test_two_batch_lru_and_cache_state_across_sampler_epochs(source, inputs, tmp_path, monkeypatch):
    directory = tmp_path / "three-batches"
    indices, metadata = inputs
    monkeypatch.setattr(builder, "build_galaxy_dataset", build_graphs)
    with DataHandler(source.parent) as handler:
        builder.build_and_cache_dataset(handler, indices, metadata, directory, batch_size=1)
        fingerprint = builder.create_cache_fingerprint(
            indices, metadata, 1, {}, source_sha256=handler.get_source_sha256(),
        )
    lazy = CachedGalaxyDataset(directory, max_cached_batches=2, expected_fingerprint=fingerprint)
    assert (lazy.cached_batch_ids, lazy.cache_load_count, lazy.cache_hit_count) == ((), 0, 0)
    accesses = (
        (0, (0,), 1, 0), (1, (0, 1), 2, 0),
        (0, (1, 0), 2, 1), (2, (0, 2), 3, 1),
    )
    for index, expected, loads, hits in accesses:
        assert lazy[index].y.item() == indices[index]
        assert (lazy.cached_batch_ids, lazy.cache_load_count, lazy.cache_hit_count) == (expected, loads, hits)

    sampler = BatchAwareSampler(lazy, seed=42)
    expected = [0, 2]
    loads, hits = 3, 1
    for epoch in range(5):
        sampler.set_epoch(epoch)
        for index in sampler:
            if index in expected:
                hits += 1
                expected.remove(index)
            else:
                loads += 1
                if len(expected) == 2:
                    expected.pop(0)
            expected.append(index)
            assert lazy[index].y.item() == indices[index]
        assert (lazy.cached_batch_ids, lazy.cache_load_count, lazy.cache_hit_count) == (tuple(expected), loads, hits)
