import json
import random

import numpy as np
import pytest
import torch

from scripts import graph_cache_audit as audit
from scripts import graph_cache_consumer as consumer
from scripts import graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator
from Source.BatchAwareSampler import BatchAwareSampler
from Source.CachedGalaxyDataset import CachedGalaxyDataset
from Source.GalaxyGNN import GalaxyGNN
from test_graph_cache_audit import complete, physical_snapshot, set_physical
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


def args_for(paths):
    return ["--root", str(paths.root), "--references", str(paths.references)]


def test_lazy_initialization_has_no_deserialization(complete, monkeypatch):
    paths, ref, _ = complete
    with validator.checked_inputs(paths, ref) as inputs:
        cfg = inputs["configs"]["train"]
        monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("unexpected deserialization"))
        dataset = CachedGalaxyDataset(paths.cache_dir / "train", expected_fingerprint=cfg["fingerprint"])
        assert len(dataset) == 3 and dataset.batch_count == 2
        assert consumer.cache_state(dataset) == [0, 0, []]
        result = consumer.probe_sampler(dataset, BatchAwareSampler(dataset, seed=42))
        assert result["epochs"] == [0, 1] and result["cache_unchanged"] is True
        assert consumer.cache_state(dataset) == [0, 0, []]


def test_positions_and_lru_one(complete):
    paths, ref, _ = complete
    assert consumer.sample_positions(12413, 25, "train", [{"split": "train", "first_batch": 0, "last_batch": 304}]) == [
        0, 24, 25, 6206, 7624, 7625, 12399, 12400, 12412
    ]
    assert consumer.sample_positions(2659, 25, "validation", []) == [0, 24, 25, 1329, 2649, 2650, 2658]
    assert consumer.sample_positions(2661, 25, "test", []) == [0, 24, 25, 1330, 2649, 2650, 2660]
    with validator.checked_inputs(paths, ref) as inputs:
        for split, cfg in inputs["configs"].items():
            dataset = CachedGalaxyDataset(paths.cache_dir / split, expected_fingerprint=cfg["fingerprint"])
            graph = consumer._reference_graphs(paths, inputs, split)
            positions = consumer.sample_positions(len(dataset), dataset.batch_size, split,
                                                   ref["historical"]["migrated_ranges"])
            assert positions == list(range(len(dataset)))
            result = consumer.probe_lazy(dataset, graph, positions)
            assert result["eviction"] == ("PASS" if split == "train" else "NOT_AVAILABLE")
            if split == "train":
                assert [(r["loads"], r["hits"], r["cached_batch_ids"]) for r in result["transitions"][:5]] == [
                    (1, 0, [0]), (1, 1, [0]), (1, 2, [0]), (2, 2, [1]), (3, 2, [0])
                ]


def test_lru_two(complete):
    paths, _, _ = complete
    path = paths.cache_dir / "train"
    config_path = path / "config.json"
    cfg = integrity.read_record(config_path)
    graphs = torch.load(path / "batch_00000.pt", weights_only=False)
    torch.save(graphs, path / "batch_00001.pt")
    torch.save(graphs[:1], path / "batch_00002.pt")
    cfg["galaxy_count"] = 5
    integrity.atomic_json(config_path, cfg)
    dataset = CachedGalaxyDataset(path, max_cached_batches=2, expected_fingerprint=cfg["fingerprint"])
    for position, state in zip([0, 2, 1, 4, 2],
                               [[1, 0, [0]], [2, 0, [0, 1]], [2, 1, [1, 0]], [3, 1, [0, 2]], [4, 1, [2, 1]]],
                               strict=True):
        consumer._same_graph(graphs[position % 2], dataset[position])
        assert consumer.cache_state(dataset) == state


def test_loader_batch_size_four_and_singleton_tail(complete):
    from torch_geometric.loader import DataLoader

    paths, _, _ = complete
    directory = paths.cache_dir / "train"
    cfg = integrity.read_record(directory / "config.json")
    graphs = torch.load(directory / "batch_00000.pt", weights_only=False)
    for batch_id in range(1, 5):
        torch.save(graphs[:1] if batch_id == 4 else graphs, directory / f"batch_{batch_id:05d}.pt")
    cfg["galaxy_count"] = 9
    integrity.atomic_json(directory / "config.json", cfg)
    dataset = CachedGalaxyDataset(directory, expected_fingerprint=cfg["fingerprint"])
    sampler = BatchAwareSampler(dataset, seed=42)
    loader = DataLoader(dataset, batch_size=4, sampler=sampler, shuffle=False, drop_last=False, num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    shapes = []
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = GalaxyGNN(**consumer.MODEL_CONFIG).cpu().eval()
        baseline = consumer._model_state(model)
        order = list(sampler)
        for offset, batch in enumerate(loader):
            positions = order[offset * 4:offset * 4 + 4]
            consumer.check_pyg_batch(batch, [graphs[position % 2] for position in positions])
            shapes.append(consumer.check_forward(model, baseline, batch))
    assert shapes == [[4, 10], [4, 10], [1, 10]]
    assert dataset.cache_load_count == 5


@pytest.mark.parametrize("kind", ["x", "y", "metadata"])
def test_corrupt_lazy_consumer(complete, monkeypatch, capsys, kind):
    paths, _, _ = complete
    get = CachedGalaxyDataset.__getitem__

    def incorrect(dataset, position):
        graph = get(dataset, position).clone()
        graph[kind].view(-1)[0] += 1
        return graph

    monkeypatch.setattr(CachedGalaxyDataset, "__getitem__", incorrect)
    assert validator.main(args_for(paths)) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["checks"]["consumer_integration"] == "FAIL"
    assert report["checks"]["quality_content"] == "PASS"
    assert report["full_cache_accepted"] is False
    error = report["errors"][0]
    assert error["stage"] == "consumer_integration"
    assert (error["split"], error["batch_id"], error["split_index"], error["hdf5_index"]) == ("train", 0, 0, 0)
    assert "Traceback" in captured.err
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass


@pytest.mark.parametrize(("order", "invariant"), [
    ([0, 1, 1], "sampler_duplicate"), ([0, 1], "sampler_coverage"),
    ([0, 1, 3], "sampler_index"), ([0, 2, 1], "sampler_batch_grouping"),
])
def test_bad_sampler_order(order, invariant):
    with pytest.raises(audit.AuditError, match=invariant):
        consumer._sampler_order(order, 3, 2)


def test_same_seed_and_explicit_epochs(complete):
    paths, ref, _ = complete
    with validator.checked_inputs(paths, ref) as inputs:
        cfg = inputs["configs"]["train"]
        dataset = CachedGalaxyDataset(paths.cache_dir / "train", expected_fingerprint=cfg["fingerprint"])
        first, second = BatchAwareSampler(dataset, seed=42), BatchAwareSampler(dataset, seed=42)
        for epoch in (0, 1, 0):
            first.set_epoch(epoch)
            second.set_epoch(epoch)
            assert first.epoch == second.epoch == epoch
            assert list(first) == list(second)
        assert consumer.cache_state(dataset) == [0, 0, []]


def test_pyg_full_partial_and_crossing_batches(complete):
    from torch_geometric.loader import DataLoader

    paths, ref, _ = complete
    with validator.checked_inputs(paths, ref) as inputs:
        for split, batch_size in (("train", 2), ("validation", 4), ("test", 4)):
            cfg = inputs["configs"][split]
            dataset = CachedGalaxyDataset(paths.cache_dir / split, expected_fingerprint=cfg["fingerprint"])
            reference = consumer._reference_graphs(paths, inputs, split)
            sampler = BatchAwareSampler(dataset, seed=42)
            order = list(sampler)
            loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
                                drop_last=False, num_workers=0, generator=torch.Generator().manual_seed(42))
            sizes = []
            for start, batch in enumerate(loader):
                positions = order[start * batch_size:(start + 1) * batch_size]
                consumer.check_pyg_batch(batch, [reference(position) for position in positions])
                sizes.append(batch.num_graphs)
            assert sizes == {"train": [2, 1], "validation": [1], "test": [2]}[split]
        cfg = inputs["configs"]["train"]
        dataset = CachedGalaxyDataset(paths.cache_dir / "train", expected_fingerprint=cfg["fingerprint"])
        sampler = BatchAwareSampler(dataset)
        loader = DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=0)
        batch = next(iter(loader))
        assert batch.num_graphs == 3 and dataset.cache_load_count == 2
        batch.ptr[1] += 1
        reference = consumer._reference_graphs(paths, inputs, "train")
        with pytest.raises(audit.AuditError, match="loader_ptr"):
            consumer.check_pyg_batch(batch, [reference(position) for position in sampler])


@pytest.mark.parametrize(("kind", "invariant"), [
    ("shape", "model_output"), ("nan", "model_finite"), ("parameter", "model_state"), ("buffer", "model_state"),
])
def test_model_failures(complete, monkeypatch, kind, invariant):
    from torch_geometric.loader import DataLoader

    paths, ref, _ = complete
    cfg = ref["cache"]["splits"]["validation"]
    dataset = CachedGalaxyDataset(paths.cache_dir / "validation", expected_fingerprint=cfg["fingerprint"])
    batch = next(iter(DataLoader(dataset, batch_size=4, num_workers=0)))
    model = GalaxyGNN(**consumer.MODEL_CONFIG).cpu().eval()
    model.register_buffer("test_buffer", torch.zeros(1))
    baseline = consumer._model_state(model)
    original = model.forward

    def broken(graph, metadata):
        output = original(graph, metadata)
        if kind == "shape":
            return output[:, :9]
        if kind == "nan":
            output[0, 0] = float("nan")
        if kind == "parameter":
            next(model.parameters()).view(-1)[0] += 1
        if kind == "buffer":
            model.test_buffer[0] += 1
        return output

    monkeypatch.setattr(model, "forward", broken)
    with pytest.raises(audit.AuditError, match=invariant):
        consumer.check_forward(model, baseline, batch)


def test_all_levels_and_rng(complete, capsys):
    paths, ref, ledger = complete
    set_physical(paths, physical_snapshot(paths, ref, ledger))
    quality_before = audit.inventory(paths.cache_dir)
    history_before = audit.inventory(paths.historical_cache_dir)
    rng = torch.random.get_rng_state()
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    threads = torch.get_num_threads()
    args = [*args_for(paths), "--historical-cache-dir", str(paths.historical_cache_dir),
            "--physical-inventory", str(paths.physical_inventory),
            "--physical-inventory-sha256", paths.physical_inventory_sha256]
    assert validator.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["exit_code"] == 0 and report["full_cache_accepted"] is True and report["result"] == "PASS"
    assert set(report["checks"].values()) == {"PASS"}
    assert report["timings_seconds"]["consumer"] > 0 and report["memory_bytes"]["sampled_max"] > 0
    for split, size in (("train", 3), ("validation", 1), ("test", 2)):
        detail = report["splits"][split]["consumer"]
        assert detail["loader"]["graphs"] == size
        assert detail["model"]["shapes"] == [[size, 10]]
        assert detail["model"]["state_unchanged"] and detail["model"]["rng_unchanged"]
    assert torch.equal(rng, torch.random.get_rng_state())
    assert python_rng == random.getstate()
    after = np.random.get_state()
    assert numpy_rng[0] == after[0] and np.array_equal(numpy_rng[1], after[1]) and numpy_rng[2:] == after[2:]
    assert threads == torch.get_num_threads()
    assert audit.inventory(paths.cache_dir) == quality_before
    assert audit.inventory(paths.historical_cache_dir) == history_before
    assert not list(paths.root.glob(".graph-audit-*"))
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"), integrity.reader_lock(
        paths.historical_cache_dir / "_runs/writer.lock"
    ):
        pass


@pytest.mark.parametrize("mode", ["missing", "incomplete", "mutated", "failing_and_mutated"])
def test_cli_blocks_missing_consumer_or_cache_change(complete, monkeypatch, capsys, mode):
    paths, _, _ = complete
    if mode == "missing":
        original_audit = audit.audit_cache

        def skip(paths, inputs, report, sample_rss, **_kwargs):
            return original_audit(paths, inputs, report, sample_rss)

        monkeypatch.setattr(audit, "audit_cache", skip)
    elif mode == "incomplete":
        monkeypatch.setattr(consumer, "probe_consumers", lambda *_: ({"train": {}}, 0.1))
    else:
        original_run = consumer.probe_consumers

        def change(*args):
            result = original_run(*args)
            (paths.cache_dir / "train/config.json").write_text("{}")
            if mode == "failing_and_mutated":
                raise RuntimeError("consumer failure")
            return result

        monkeypatch.setattr(consumer, "probe_consumers", change)
    assert validator.main(args_for(paths)) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["result"] == "FAIL" and report["full_cache_accepted"] is False
    if mode == "mutated":
        assert report["errors"][0]["invariant"] == "quality_unchanged"
    elif mode == "failing_and_mutated":
        assert report["errors"][0]["exception_type"] == "RuntimeError"
        assert report["errors"][0]["message"] == "consumer failure"
        assert "Final preservation check also failed" in captured.err
    else:
        assert report["errors"][0]["invariant"] == "consumer_splits"
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass
