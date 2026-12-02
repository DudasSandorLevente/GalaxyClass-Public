import importlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scripts import graph_cache_integrity as integrity
from Source.BatchAwareSampler import BatchAwareSampler
from Source.CachedGalaxyDataset import CachedGalaxyDataset, CacheStats
from Source.TrainingData import make_training_dataset, open_training_data
from test_graph_cache_audit import complete
from test_training_batch_loader import KEY, flip, forbid, pin, spec_for
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


dataset_module = importlib.import_module("Source.CachedGalaxyDataset")
FIELDS = ("x", "edge_index", "y", "metadata")


@pytest.mark.parametrize("full", [False, True])
def test_authenticated_dataset_and_admin_drift(complete, monkeypatch, full):
    paths, _, _ = complete
    with open_training_data(spec_for(paths, full=full)) as context:
        # A same-fingerprint config on disk must not control indexing after preflight.
        integrity.atomic_json(paths.cache_dir / "train/config.json",
                              dict(context.split_config("train"), galaxy_count=1,
                                   graph_params=dict(context.split_config("train")["graph_params"])))
        monkeypatch.setattr(dataset_module, "load_batch", forbid)
        monkeypatch.setattr(dataset_module, "read_config", forbid)
        actual_load = torch.load
        reads = []

        def deserialize(stream, **kwargs):
            reads.append(stream)
            return actual_load(stream, **kwargs)

        monkeypatch.setattr(torch, "load", deserialize)
        train = make_training_dataset(context, "train")
        val = make_training_dataset(context, "validation")
        for split in ("test", "unknown", []):
            with pytest.raises(ValueError):
                make_training_dataset(context, split)
        assert (len(train), train.batch_size, train.batch_count) == (3, 2, 2)
        assert (len(val), val.batch_size, val.batch_count) == (1, 2, 1)
        assert not reads and train.cache_stats == CacheStats(0, 0, 0, 0)
        for index, label in [(np.int64(0), 0), (1, 7), (2, 3), (0, 0)]:
            assert train[index].y.item() == label
        assert val[0].y.item() == 4
        assert len(reads) == 4
        assert train.cached_batch_ids == (0,)
        assert train.cache_stats == CacheStats(1, 3, 3, 0)
        before = train.cache_stats
        for index, error in [(-1, IndexError), (3, IndexError), (True, TypeError),
                             (np.bool_(True), TypeError), (1.0, TypeError), ("1", TypeError)]:
            with pytest.raises(error):
                train[index]
        assert train.cache_stats == before
        assert len(reads) == 4
        order = list(BatchAwareSampler(train, seed=7))
        assert sorted(order) == [0, 1, 2]
        assert [train[i].y.item() for i in order] == [context.split_data("train").labels[i] for i in order]


def test_legacy_constructor_lazy_and_returns_cached_object(complete, monkeypatch):
    paths, ref, _ = complete
    actual_load = dataset_module.load_batch
    loads = []

    def load(directory, config, batch_id):
        loads.append(batch_id)
        return actual_load(directory, config, batch_id)

    monkeypatch.setattr(dataset_module, "load_batch", load)
    fp = ref["cache"]["splits"]["train"]["fingerprint"]
    dataset = CachedGalaxyDataset(paths.cache_dir / "train", 1, expected_fingerprint=fp)
    assert not loads and dataset.cache_stats == (0, 0, 0, 0)
    first = dataset[0]
    assert dataset[False] is first
    assert dataset[2].y.item() == 3
    assert dataset[0] is not first
    assert loads == [0, 1, 0]
    assert dataset.cache_hit_count == 1 and dataset.cache_load_count == 3
    assert dataset.cache_stats == (1, 3, 3, 0)


@pytest.mark.parametrize("capacity,error", [(0, ValueError), (-1, ValueError),
                                            (True, TypeError), (1.5, TypeError)])
def test_capacity(complete, capacity, error):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        with pytest.raises(error):
            make_training_dataset(context, "train", max_cached_batches=capacity)


@pytest.mark.parametrize("count,size", [(0, 2), (1, 0)])
def test_empty_or_invalid_legacy_config(tmp_path, count, size):
    from Source.GraphCache import GRAPH_PARAMETER_NAMES

    fp = "a" * 64
    integrity.atomic_json(tmp_path / "config.json", dict(
        format_version=2, source_sha256=fp, fingerprint=fp, batch_size=size,
        galaxy_count=count, graph_params=dict.fromkeys(GRAPH_PARAMETER_NAMES, 1),
    ))
    if not size:
        with pytest.raises(ValueError, match="batch_size"):
            CachedGalaxyDataset(tmp_path, expected_fingerprint=fp)
    else:
        dataset = CachedGalaxyDataset(tmp_path, expected_fingerprint=fp)
        assert len(dataset) == dataset.batch_count == 0
        with pytest.raises(IndexError):
            dataset[0]
        assert dataset.cache_stats == (0, 0, 0, 0)


@pytest.mark.parametrize("fault", ["shape", "short", "interrupt", "error"])
def test_callback_lru_two_failure_preserves_order(tmp_path, monkeypatch, fault):
    from Source.GraphCache import GRAPH_PARAMETER_NAMES

    fp = "a" * 64
    integrity.atomic_json(tmp_path / "config.json", dict(
        format_version=2, source_sha256=fp, fingerprint=fp, batch_size=2, galaxy_count=5,
        graph_params=dict.fromkeys(GRAPH_PARAMETER_NAMES, 1),
    ))
    for batch_id in range(3):
        (tmp_path / f"batch_{batch_id:05d}.pt").touch()
    attempts = []
    original = KeyboardInterrupt() if fault == "interrupt" else OSError("callback failure")

    def load(batch_id):
        attempts.append(batch_id)
        if batch_id == 2 and attempts.count(2) == 1:
            if fault == "shape":
                return (Data(),)
            if fault == "short":
                return []
            raise original
        return [Data(y=torch.tensor([i])) for i in range(batch_id * 2, min(5, batch_id * 2 + 2))]

    monkeypatch.setattr(dataset_module, "load_batch", forbid)
    dataset = CachedGalaxyDataset(tmp_path, 2, expected_fingerprint=fp, batch_loader=load)
    assert not attempts
    assert [dataset[i].y.item() for i in (0, 2, 1)] == [0, 2, 1]
    assert dataset.cached_batch_ids == (1, 0)
    expected_error = ValueError if fault in ("shape", "short") else type(original)
    with pytest.raises(expected_error) as caught:
        dataset[4]
    if fault in ("interrupt", "error"):
        assert caught.value is original
    assert dataset.cached_batch_ids == (1, 0)
    snapshot = dataset.cache_stats
    assert snapshot == (1, 3, 2, 1)
    with pytest.raises(AttributeError):
        snapshot.hits = 10
    assert dataset[4].y.item() == 4
    assert dataset.cached_batch_ids == (0, 2)
    assert dataset.cache_stats == (1, 4, 3, 1)
    assert attempts == [0, 1, 2, 2]


def test_training_deepcopy_preserves_graph_and_nested_payload(complete):
    paths, ref, ledger = complete
    path = paths.cache_dir / KEY
    graphs = torch.load(path, weights_only=False)
    graphs[0].extra = {"items": [{"tensor": graphs[0].x[:, :1], "labels": ["original"]}]}
    torch.save(graphs, path)
    ledger["batches"][KEY]["record"].update(sha256=integrity.sha256(path), size=path.stat().st_size)
    pin(paths, ref, ledger)
    with open_training_data(spec_for(paths)) as context:
        dataset = make_training_dataset(context, "train")
        first, second, sibling = dataset[0], dataset[0], dataset[1]
        source = dataset._batch_cache[0][0]
        assert len({id(first), id(second), id(source)}) == 3
        assert set(first.keys()) == set(source.keys())
        assert first.num_nodes == source.num_nodes
        for name in FIELDS:
            values = [g[name] for g in (first, second, source)]
            assert all(torch.equal(value, values[2]) and value.device.type == "cpu"
                       and value.dtype == values[2].dtype and value.shape == values[2].shape for value in values)
            assert len({v.untyped_storage().data_ptr() for v in values}) == 3
            values[0].fill_(9)
        nested = [g.extra["items"][0] for g in (first, second, source)]
        assert len({x["tensor"].untyped_storage().data_ptr() for x in nested}) == 3
        nested[0]["tensor"].fill_(8)
        nested[0]["labels"].append("changed")
        first.metadata = None
        later = dataset[0]
        assert later.extra["items"][0]["labels"] == nested[1]["labels"] == nested[2]["labels"] == ["original"]
        for field in FIELDS:
            assert torch.equal(second[field], source[field]) and torch.equal(later[field], source[field])
            assert torch.equal(dataset[1][field], sibling[field])


def test_copy_failure_remains_a_successful_batch_load(complete, monkeypatch):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        dataset = make_training_dataset(context, "train")

        def fail(graph):
            raise ValueError("injected copy error")

        with monkeypatch.context() as patch:
            patch.setattr(dataset_module, "deepcopy", fail)
            with pytest.raises(ValueError, match="copy error"):
                dataset[0]
        assert dataset.cached_batch_ids == (0,)
        assert dataset.cache_stats == (0, 1, 1, 0)
        assert dataset[0].y.item() == 0
        assert dataset.cache_stats == (1, 1, 1, 0)


@pytest.mark.parametrize("exit_error", [None, RuntimeError, KeyboardInterrupt])
def test_closed_context_rejects_hits_and_misses(complete, monkeypatch, exit_error):
    from contextlib import nullcontext

    paths, _, _ = complete
    expectation = pytest.raises(exit_error, match="close") if exit_error else nullcontext()
    with expectation:
        with open_training_data(spec_for(paths)) as context:
            dataset = make_training_dataset(context, "train")
            dataset[0]
            if exit_error:
                raise exit_error("close")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", forbid)
        for index in (0, 2):
            with pytest.raises(RuntimeError, match="closed"):
                dataset[index]
        with pytest.raises(RuntimeError, match="closed"):
            make_training_dataset(context, "train")
    assert len(dataset) == 3 and dataset.cached_batch_ids == (0,)
    assert dataset.cache_stats == (0, 1, 1, 0)
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass


@pytest.mark.parametrize("fault", ["size", "hash", "replacement", "content"])
def test_authenticated_miss_failure_keeps_prior_batch(complete, monkeypatch, fault):
    paths, ref, ledger = complete
    key = "train/batch_00001.pt"
    path = paths.cache_dir / key
    if fault == "content":
        graphs = torch.load(path, weights_only=False)
        graphs[0].y.fill_(9)
        torch.save(graphs, path)
        ledger["batches"][key]["record"].update(sha256=integrity.sha256(path), size=path.stat().st_size)
        pin(paths, ref, ledger)
    with open_training_data(spec_for(paths)) as context:
        dataset = make_training_dataset(context, "train")
        expected = dataset[0].y.item()
        original = path.read_bytes()
        if fault == "size":
            path.write_bytes(original + b"x")
        elif fault == "hash":
            path.write_bytes(flip(original))
        elif fault == "replacement":
            path.rename(path.with_suffix(".original"))
            path.write_bytes(original)
        message = {"size": "size mismatch", "hash": "SHA-256 mismatch", "replacement": "identity",
                   "content": "label"}[fault]
        with monkeypatch.context() as patch:
            if fault != "content":
                patch.setattr(torch, "load", forbid)
            with pytest.raises(ValueError, match=message):
                dataset[2]
            assert dataset.cached_batch_ids == (0,)
            assert dataset[0].y.item() == expected
        assert dataset.cache_stats == (1, 2, 1, 1)
        if fault in ("size", "hash"):
            path.write_bytes(original)
            assert dataset[2].y.item() == 3
            assert dataset.cache_stats == (1, 3, 2, 1)
