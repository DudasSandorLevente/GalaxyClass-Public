from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from scripts import graph_cache_integrity as integrity
from Source.CachedGalaxyDataset import CacheStats
from Source.TrainingData import open_training_data
from Source.TrainingLoaders import TrainingLoaderConfig, make_training_loaders
from test_graph_cache_audit import complete
from test_training_batch_loader import flip, forbid, spec_for
from test_validate_graph_cache import migration_project, reference, synthetic_inputs
from test_training_engine_observer import assert_rng, rng_snapshot


def test_restore_generator_states_validates_both_before_mutation(complete):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        loaders = make_training_loaders(context)
        original = {split: loaders.generator_state(split) for split in ("train", "validation")}
        train = torch.Generator(device="cpu").manual_seed(7).get_state()
        validation = torch.Generator(device="cpu").manual_seed(13).get_state()
        rng = rng_snapshot()
        with pytest.raises(ValueError):
            loaders.restore_generator_states(train=train, validation=validation[:-1])
        assert all(torch.equal(loaders.generator_state(split), state) for split, state in original.items())
        with loaders.validation_epoch():
            with pytest.raises(RuntimeError, match="active loader pass"):
                loaders.restore_generator_states(train=train, validation=validation)
        loaders.restore_generator_states(train=train, validation=validation)
        assert torch.equal(loaders.generator_state("train"), train)
        assert torch.equal(loaders.generator_state("validation"), validation)
        assert not torch.equal(train, validation)
        train.zero_()
        validation.zero_()
        assert torch.count_nonzero(loaders.generator_state("train")) > 0
        assert torch.count_nonzero(loaders.generator_state("validation")) > 0
        assert_rng(rng)
    with pytest.raises(RuntimeError):
        loaders.restore_generator_states(**original)


@pytest.mark.parametrize("kwargs,error", [
    ({"train_batch_size": 0}, ValueError), ({"validation_batch_size": -1}, ValueError),
    ({"train_lru_capacity": False}, TypeError), ({"validation_lru_capacity": 1.5}, TypeError),
    ({"validation_lru_capacity": 0}, ValueError), ({"sampler_seed": -1}, ValueError),
    ({"sampler_seed": 2**64}, ValueError), ({"generator_seed": 2**64 - 1}, ValueError),
    ({"generator_seed": True}, TypeError), ({"train_batch_size": 4.0}, TypeError),
    ({"num_workers": 1}, TypeError), ({"drop_last": True}, TypeError),
])
def test_invalid_config(kwargs, error):
    with pytest.raises(error):
        TrainingLoaderConfig(**kwargs)


@pytest.mark.parametrize("epoch,error", [(-1, ValueError), (False, TypeError),
                                         (0.0, TypeError), (2**64, ValueError)])
def test_invalid_epoch(complete, epoch, error):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        loaders = make_training_loaders(context)
        with pytest.raises(error):
            loaders.train_epoch(epoch)


def test_lazy_construction_uses_only_train_and_validation(complete, monkeypatch):
    import Source.TrainingLoaders as module

    paths, _, _ = complete
    calls = []
    factory = module.make_training_dataset

    def dataset(context, split, **kwargs):
        calls.append(split)
        assert split in ("train", "validation")
        return factory(context, split, **kwargs)

    with open_training_data(spec_for(paths)) as context:
        monkeypatch.setattr(torch, "load", forbid)
        monkeypatch.setattr(module, "make_training_dataset", dataset)
        config = TrainingLoaderConfig()
        with pytest.raises(FrozenInstanceError):
            config.train_batch_size = 8
        with pytest.raises(TypeError):
            make_training_loaders(context, {})
        assert not calls
        loaders = make_training_loaders(context, config)
        assert calls == ["train", "validation"]
        assert loaders._datasets["train"] is not loaders._datasets["validation"]
        assert loaders._generators["train"] is not loaders._generators["validation"]
        assert not torch.equal(loaders.generator_state("train"), loaders.generator_state("validation"))
        for loader in loaders._loaders.values():
            assert isinstance(loader, DataLoader)
            assert (loader.batch_size, loader.num_workers, loader.drop_last, loader.pin_memory) == (4, 0, False, False)
        assert loaders.cache_stats("train") == loaders.cache_stats("validation") == (0, 0, 0, 0)
        for getter in (loaders.cache_stats, loaders.generator_state):
            with pytest.raises(KeyError):
                getter("test")


@pytest.mark.parametrize("batch_size,expected_sizes", [(1, [1, 1, 1]), (2, [2, 1]), (4, [3])])
def test_pyg_collation_identity_and_offsets(complete, monkeypatch, batch_size, expected_sizes):
    paths, _, _ = complete
    open_path = Path.open

    def guarded(path, *args, **kwargs):
        assert not (path.parent.name == "test" and path.suffix == ".pt")
        return open_path(path, *args, **kwargs)

    with open_training_data(spec_for(paths)) as context:
        monkeypatch.setattr(Path, "open", guarded)
        loaders = make_training_loaders(context, TrainingLoaderConfig(train_batch_size=batch_size))
        sizes, positions = [], []
        data = context.split_data("train")
        with loaders.train_epoch(0) as run:
            for delivery in run:
                graphs = delivery.graphs
                assert isinstance(graphs, Batch)
                size = len(delivery.samples)
                sizes.append(size)
                order = [s.position for s in delivery.samples]
                positions.extend(order)
                assert [s.global_index for s in delivery.samples] == data.indices[order].tolist()
                assert all(s.split == "train" for s in delivery.samples)
                assert graphs.num_graphs == size
                assert (graphs.x.dtype, graphs.x.shape) == (torch.float32, (2 * size, 3))
                assert (graphs.edge_index.dtype, graphs.edge_index.shape) == (torch.long, (2, 2 * size))
                assert (graphs.batch.dtype, graphs.batch.shape) == (torch.long, (2 * size,))
                assert (graphs.metadata.dtype, graphs.metadata.shape) == (torch.float32, (size, 4))
                assert (graphs.y.dtype, graphs.y.shape) == (torch.long, (size,))
                assert graphs.y.tolist() == data.labels[order].tolist()
                assert np.array_equal(graphs.metadata.numpy(), data.metadata[order])
                assert graphs.batch.tolist() == [i for i in range(size) for _ in range(2)]
                assert set(map(tuple, graphs.edge_index.T.tolist())) == {
                    edge for j in range(size) for edge in ((2*j, 2*j+1), (2*j+1, 2*j))
                }
                graphs.y.fill_(99)
                assert run.coverage.delivered_samples > run.coverage.accepted_samples
                run.accept(delivery)
            assert run.finish().complete
        assert sizes == expected_sizes and sorted(positions) == [0, 1, 2]
        for batch in loaders._datasets["train"]._batch_cache.values():
            for graph in batch:
                assert set(graph.keys()) == {"x", "edge_index", "y", "metadata", "extra", "label_text"}
                assert graph.y.item() != 99
        with loaders.validation_epoch() as validation:
            item = next(validation)
            assert item.graphs.y.tolist() == [4]
            assert [(s.position, s.global_index, s.split) for s in item.samples] == [(0, 4, "validation")]
            validation.accept(item)
            assert list(validation) == []
            assert validation.finish().complete


def consume(manager):
    positions = []
    with manager as run:
        for item in run:
            positions.extend(sample.position for sample in item.samples)
            run.accept(item)
        assert run.finish().complete
    return positions, run.cache_activity


def test_sampling_rng_and_cold_warm_telemetry(complete):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        py, numpy, torch_cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
        loaders = make_training_loaders(context, TrainingLoaderConfig(train_lru_capacity=2))
        val_before = loaders.generator_state("validation")
        first, cold = consume(loaders.train_epoch(0))
        again, warm = consume(loaders.train_epoch(0))
        assert first == again
        assert cold.counts == CacheStats(1, 2, 2, 0) and cold.hit_rate == 1/3
        assert warm.counts == CacheStats(3, 0, 0, 0) and warm.hit_rate == 1.0
        assert torch.equal(val_before, loaders.generator_state("validation"))
        assert loaders.cache_stats("validation") == (0, 0, 0, 0)
        epoch_orders = [consume(loaders.train_epoch(i))[0] for i in range(1, 5)]
        assert any(order != first for order in epoch_orders)
        for order in [first, *epoch_orders]:
            assert abs(order.index(0) - order.index(1)) == 1
        seed_orders = [consume(make_training_loaders(
            context, TrainingLoaderConfig(sampler_seed=seed)).train_epoch(0))[0] for seed in range(3)]
        assert len({tuple(order) for order in seed_orders}) > 1
        train_state = loaders.generator_state("train")
        sampler_epoch = loaders._train_sampler.epoch
        assert consume(loaders.validation_epoch())[0] == consume(loaders.validation_epoch())[0] == [0]
        assert torch.equal(train_state, loaders.generator_state("train"))
        assert loaders._train_sampler.epoch == sampler_epoch
        loaders.generator_state("train").zero_()
        assert torch.equal(train_state, loaders.generator_state("train"))
        assert random.getstate() == py and torch.equal(torch.get_rng_state(), torch_cpu)
        after = np.random.get_state()
        assert numpy[0] == after[0] and np.array_equal(numpy[1], after[1]) and numpy[2:] == after[2:]


def test_acceptance_tokens_and_explicit_incomplete_finish(complete):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        loaders = make_training_loaders(context, TrainingLoaderConfig(train_batch_size=1))
        with loaders.train_epoch(0) as run, loaders.validation_epoch() as other:
            with pytest.raises(RuntimeError, match="already active"):
                with loaders.train_epoch(0):
                    pytest.fail()
            first = next(run)
            for token in (replace(first), next(other)):
                with pytest.raises(ValueError, match="pending delivery"):
                    run.accept(token)
            run.accept(first)
            with pytest.raises(ValueError, match="pending delivery"):
                run.accept(first)
            skipped = next(run)
            last = next(run)
            with pytest.raises(ValueError, match="pending delivery"):
                run.accept(skipped)
            run.accept(last)
            assert list(run) == []
            assert (run.coverage.delivered_samples, run.coverage.accepted_samples) == (3, 2)
            with pytest.raises(ValueError, match="1 missing"):
                run.finish()
            assert not run.coverage.complete and run.coverage.unique_samples == 2
            with pytest.raises(RuntimeError, match="closed"):
                run.accept(last)
        with loaders.train_epoch(0) as early:
            assert early.cache_activity.hit_rate == 0.0
            early.accept(next(early))
            with pytest.raises(ValueError, match="exhausted=False"):
                early.finish()
        assert consume(loaders.train_epoch(0))[0]


@pytest.mark.parametrize("fault", ["split", "range", "global", "duplicate", "count", "previous"])
def test_invalid_observed_identities_rejected_atomically(complete, fault):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        loaders = make_training_loaders(context, TrainingLoaderConfig(train_batch_size=2))
        with loaders.train_epoch(0) as run:
            if fault == "previous":
                previous = next(run)
                run.accept(previous)
                token = next(run)
                samples = previous.samples[:1]
                message = "Duplicate"
            else:
                token = next(run)
                first, second = token.samples
                samples, message = {
                    "split": ((first, replace(second, split="test")), "split"),
                    "range": ((first, replace(second, position=99)), "position"),
                    "global": ((first, replace(second, global_index=99)), "global index"),
                    "duplicate": ((first, first), "Duplicate"),
                    "count": ((first,), "identity count"),
                }[fault]
            # Fault injection at the delivered envelope, after real PyG collation.
            object.__setattr__(token, "samples", samples)
            before = run.coverage
            with pytest.raises(ValueError, match=message):
                run.accept(token)
            assert run.coverage == before


@pytest.mark.parametrize("exit_error", [None, RuntimeError, KeyboardInterrupt])
def test_live_iterator_stops_after_context_exit(complete, monkeypatch, exit_error):
    paths, _, _ = complete
    manager = None
    with pytest.raises(exit_error, match="end") if exit_error else nullcontext():
        with open_training_data(spec_for(paths)) as context:
            loaders = make_training_loaders(context)
            manager = loaders.train_epoch(0)
            run = manager.__enter__()
            next(run)
            if exit_error:
                raise exit_error("end")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbid)
            for use in (lambda: iter(run), lambda: next(run), lambda: make_training_loaders(context)):
                with pytest.raises(RuntimeError, match="closed"):
                    use()
            with pytest.raises(RuntimeError, match="closed"):
                with loaders.validation_epoch():
                    pytest.fail()
    finally:
        manager.__exit__(None, None, None)
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass


def test_integrity_failure_preserves_cache_and_reports_miss(complete):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        loaders = make_training_loaders(context, TrainingLoaderConfig(train_batch_size=1))
        with loaders.train_epoch(0) as run:
            first = next(run)
            run.accept(first)
            other_batch = 1 - first.samples[0].position // 2
            path = paths.cache_dir / "train" / f"batch_{other_batch:05d}.pt"
            path.write_bytes(flip(path.read_bytes()))
            with pytest.raises(ValueError, match="SHA-256 mismatch") as caught:
                for item in run:
                    run.accept(item)
            assert caught.value.graph_diagnostics["stage"] == "batch_snapshot"
            assert run.cache_activity.counts.failed_loads == 1
            assert loaders._datasets["train"].cached_batch_ids == (1 - other_batch,)
            assert not run.coverage.complete
            with pytest.raises(RuntimeError, match="closed"):
                run.finish()
