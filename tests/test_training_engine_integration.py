import copy
from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
import random

import numpy as np
import pytest
import torch

from scripts import graph_cache_integrity as integrity
from Source import TrainingEngine as engine
from Source import TrainingLoaders as loaders_module
from Source.CachedGalaxyDataset import CachedGalaxyDataset, CacheStats
from Source.GalaxyGNN import GalaxyGNN
from Source.GraphDiagnostics import read_failure_context
from Source.TrainingData import AuthenticatedBatchLoader, open_training_data
from Source.TrainingLoaders import EpochPass, TrainingLoaderConfig, make_training_loaders
from test_graph_cache_audit import complete
from test_training_batch_loader import flip, spec_for
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


@contextmanager
def seeded_cpu():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(59706)
            np.random.seed(59706)
            torch.random.default_generator.manual_seed(59706)
            torch.set_num_threads(1)
            yield
        finally:
            torch.set_num_threads(threads)
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def model_and_optimizer():
    model = GalaxyGNN(node_features=3, metadata_features=4, hidden_channels=64, num_classes=10)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 6954
    return model, engine.make_adam(model, engine.AdamConfig(lr=0.01))


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def model_state(model):
    return {
        "parameters": {name: p.detach().clone() for name, p in model.named_parameters()},
        "buffers": {name: b.detach().clone() for name, b in model.named_buffers()},
        "gradients": {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
    }


def inventory(root):
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, integrity.sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in (".git", "writer.lock")
    }


def observe_data_path(monkeypatch, paths):
    events = {name: [] for name in ("dataset", "loader", "snapshot", "deserialize", "accept", "finish")}
    dataset_factory = loaders_module.make_training_dataset
    data_loader = loaders_module.DataLoader
    read_snapshot = integrity.read_snapshot
    validate_batch = integrity.validate_batch
    torch_load = torch.load
    accept, finish = EpochPass.accept, EpochPass.finish
    reading = []

    def make_dataset(context, split, **kwargs):
        assert split in ("train", "validation")
        dataset = dataset_factory(context, split, **kwargs)
        assert isinstance(dataset, CachedGalaxyDataset)
        assert dataset._batch_loader.func.__self__.__class__ is AuthenticatedBatchLoader
        events["dataset"].append(split)
        return dataset

    def make_loader(dataset, **kwargs):
        events["loader"].append(dataset.dataset.cache_dir.name)
        assert events["loader"][-1] in ("train", "validation")
        return data_loader(dataset, **kwargs)

    def read(path, *args, **kwargs):
        if path.suffix == ".pt":
            key = path.relative_to(paths.cache_dir).as_posix()
            assert key.split("/")[0] in ("train", "validation")
            assert kwargs["bounded"]
            events["snapshot"].append(key)
        return read_snapshot(path, *args, **kwargs)

    def validate(directory, config, batch_id, *args, **kwargs):
        assert directory.name in ("train", "validation")
        reading.append(f"{directory.name}/batch_{batch_id:05d}.pt")
        try:
            return validate_batch(directory, config, batch_id, *args, **kwargs)
        finally:
            reading.pop()

    def deserialize(stream, **kwargs):
        assert reading and hasattr(stream, "getbuffer")
        events["deserialize"].append(reading[-1])
        return torch_load(stream, **kwargs)

    def accepted(current, delivery):
        accept(current, delivery)
        events["accept"].append(delivery.samples)

    def finished(current):
        assert current._exhausted
        coverage = finish(current)
        events["finish"].append((current._split, coverage))
        return coverage

    for owner, name, replacement in (
        (loaders_module, "make_training_dataset", make_dataset),
        (loaders_module, "DataLoader", make_loader),
        (integrity, "read_snapshot", read), (integrity, "validate_batch", validate),
        (torch, "load", deserialize), (EpochPass, "accept", accepted), (EpochPass, "finish", finished),
    ):
        monkeypatch.setattr(owner, name, replacement)
    return events


def verify_split(result, data, batches, storage_size, last_storage, reads, spec):
    samples = [sample for batch in batches for sample in batch]
    order = [sample.position for sample in samples]
    size = len(data.labels)
    assert sorted(order) == list(range(size))
    assert all(sample.split == result.split and sample.global_index == data.indices[sample.position]
               for sample in samples)
    assert result.coverage == (size, size, size, size, len(batches), 0, True)
    assert sum(map(sum, result.metrics.confusion_matrix)) == size
    assert sum(item.support for item in result.metrics.per_class) == size
    ce = result.loss.cross_entropy
    assert ce.denominator == size and math.isfinite(ce.numerator) and ce.numerator >= 0
    if spec.class_weights is None:
        assert result.loss.weighted_objective is None
    else:
        weighted = result.loss.weighted_objective
        assert math.isfinite(weighted.numerator) and weighted.numerator >= 0
        assert weighted.denominator == sum(spec.class_weights[label] for label in data.labels)

    expected_reads = []
    for position in order:
        storage = position // storage_size
        if storage != last_storage:
            expected_reads.append(f"{result.split}/batch_{storage:05d}.pt")
        last_storage = storage
    assert reads == expected_reads
    misses = len(expected_reads)
    assert result.cache_activity.counts == CacheStats(size - misses, misses, misses, 0)
    return order, last_storage


def summarize(result, epoch, start, end):
    return dict(
        epoch=epoch, split=result.split, samples=result.accepted_samples, batches=result.accepted_batches,
        global_step=[start, end], ce=result.loss.cross_entropy.value,
        weighted=None if result.loss.weighted_objective is None else result.loss.weighted_objective.value,
        loss_totals=asdict(result.loss), coverage=result.coverage._asdict(),
        accuracy=result.metrics.accuracy.value, macro_f1=result.metrics.macro_f1.value,
        balanced_accuracy=result.metrics.balanced_accuracy.value,
        cache=dict(zip(CacheStats._fields, result.cache_activity.counts, strict=True)),
        hit_rate=result.cache_activity.hit_rate,
    )


def integrated_run(paths, monkeypatch, weighted):
    with seeded_cpu(), monkeypatch.context() as patch:
        events = observe_data_path(patch, paths)
        spec = spec_for(paths, full=False)
        model, optimizer = model_and_optimizer()
        initial = model_state(model)
        device = torch.device("cpu")
        rows, numerical, orders = [], [], []
        step_checks = []
        prepare, validate = engine.prepare_gradients, engine.validate_optimizer_step
        norm_checks = []

        def observe_gradients(model, optimizer, *, max_grad_norm=None):
            before = prepare(model, optimizer, max_grad_norm=max_grad_norm)
            squared = [p.grad.double().square().sum().item() for p in model.parameters()]
            after = math.sqrt(math.fsum(squared))
            norm_checks.append((before, after))
            return before

        def observe_step(model, optimizer):
            validate(model, optimizer)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            assert all(set(state) == {"step", "exp_avg", "exp_avg_sq"}
                       and all(torch.isfinite(value).all() for value in state.values())
                       for state in optimizer.state.values())
            step_checks.append(len(optimizer.state))

        patch.setattr(engine, "prepare_gradients", observe_gradients)
        patch.setattr(engine, "validate_optimizer_step", observe_step)
        forward_modes = []

        def record_forward(module, args):
            assert module.training == torch.is_grad_enabled()
            forward_modes.append((module.training, args[0].num_graphs))

        with model.register_forward_pre_hook(record_forward), open_training_data(spec) as context:
            assert context.active and context.summary["mode"] == "inventory_only"
            assert context.summary["checks"]["batch_hash"] == "NOT_REQUESTED"
            loaders = make_training_loaders(
                context, TrainingLoaderConfig(train_batch_size=2, validation_batch_size=2,
                                              sampler_seed=42, generator_seed=90))
            assert events["dataset"] == events["loader"] == ["train", "validation"]
            assert set(loaders._datasets) == set(loaders._loaders) == {"train", "validation"}
            train, validation = (context.split_data(split) for split in ("train", "validation"))
            # Add-one inverse frequencies keep classes absent from synthetic train finite.
            weights = tuple((1 / (np.bincount(train.labels, minlength=10) + 1)).tolist())
            loss_spec = engine.LossSpec(weights if weighted else None)
            limit = 0.05 if weighted else None
            step = 5
            last_storage = {"train": None, "validation": None}
            for epoch in range(2):
                start, batch_start, read_start = step, len(events["accept"]), len(events["snapshot"])
                result = engine.train_epoch(model, loaders, optimizer, loss_spec, device, epoch, step,
                                            max_grad_norm=limit)
                assert model.training
                step = result.next_global_step
                assert (result.initial_global_step, result.optimizer_steps, step) == (start, 2, start + 2)
                assert all(len(optimizer.state[p]) == 3 and optimizer.state[p]["step"].item() == step - 5
                           for p in model.parameters())
                norms = [before for before, _ in norm_checks[-2:]]
                assert all(math.isfinite(norm) and norm > 0 for norm in norms)
                assert (result.grad_norm_last, result.grad_norm_mean, result.grad_norm_max) == (
                    norms[-1], math.fsum(norms) / 2, max(norms))
                for before, after in norm_checks[-2:]:
                    assert after == pytest.approx(before if limit is None else min(before, limit))
                    if limit is not None:
                        assert before > limit
                order, last_storage["train"] = verify_split(
                    result.train, train, events["accept"][batch_start:], context.summary["batch_size"],
                    last_storage["train"], events["snapshot"][read_start:], loss_spec)
                assert result.train.cache_activity.final == loaders.cache_stats("train")
                orders.append(order)
                rows.append(dict(summarize(result.train, epoch, start, step),
                                 grad_norm=[result.grad_norm_last, result.grad_norm_mean, result.grad_norm_max],
                                 per_batch_norm_before_after=norm_checks[-2:]))
                before_validation = model_state(model)
                before_optimizer = copy.deepcopy(optimizer.state_dict())
                grad_ids = [id(p.grad) for p in model.parameters()]
                batch_start, read_start = len(events["accept"]), len(events["snapshot"])
                evaluated = engine.evaluate_split(model, loaders, loss_spec, device)
                assert not model.training
                exact(model_state(model), before_validation)
                exact(optimizer.state_dict(), before_optimizer)
                assert [id(p.grad) for p in model.parameters()] == grad_ids
                order, last_storage["validation"] = verify_split(
                    evaluated, validation, events["accept"][batch_start:], context.summary["batch_size"],
                    last_storage["validation"], events["snapshot"][read_start:], loss_spec)
                assert evaluated.cache_activity.final == loaders.cache_stats("validation")
                orders.append(order)
                rows.append(summarize(evaluated, epoch, step, step))
                # Exclude cache telemetry from the numerical reproducibility comparison.
                numerical.append((replace(result, train=replace(result.train, cache_activity=None)),
                                  replace(evaluated, cache_activity=None)))
            assert events["snapshot"] == events["deserialize"]
            assert [split for split, _ in events["finish"]] == ["train", "validation"] * 2
            assert all(coverage.complete for _, coverage in events["finish"])
            assert forward_modes == [(True, 2), (True, 1), (False, 1)] * 2
            assert len(step_checks) == 4 and all(count == len(list(model.parameters())) for count in step_checks)
        assert not context.active
        with integrity.writer_lock(paths.cache_dir / "_runs/writer.lock"):
            pass
        changes = [p.detach() - initial["parameters"][name] for name, p in model.named_parameters()]
        changed = sum((delta != 0).count_nonzero().item() for delta in changes)
        maximum = max(delta.abs().max().item() for delta in changes)
        assert changed > 0 and math.isfinite(maximum) and maximum > 0
        summary = dict(weighted=weighted, weights=weights if weighted else None, max_grad_norm=limit, rows=rows,
                       changed_weights=changed, max_abs_weight_change=maximum, order=orders,
                       deserialized=events["deserialize"], fixture_storage_batch_size=context.summary["batch_size"])
        return summary, numerical, model_state(model), copy.deepcopy(optimizer.state_dict())


@pytest.mark.parametrize("weighted", [False, True])
def test_authenticated_galaxygnn_train_validation_and_reproducibility(complete, monkeypatch, weighted):
    paths, _, ledger = complete
    before = inventory(paths.root)
    counts = {split: [row["record"]["graph_count"] for key, row in ledger["batches"].items()
                      if key.startswith(f"{split}/")] for split in ("train", "validation", "test")}
    assert counts == {"train": [2, 1], "validation": [1], "test": [2]}
    summary, numerical, model, adam = integrated_run(paths, monkeypatch, weighted)
    assert inventory(paths.root) == before
    repeated, repeated_numerical, repeated_model, repeated_adam = integrated_run(paths, monkeypatch, weighted)
    assert summary["order"] == repeated["order"]
    assert numerical == repeated_numerical
    exact(model, repeated_model)
    exact(adam, repeated_adam)
    assert inventory(paths.root) == before
    print("INTEGRATION_RESULT " + json.dumps(dict(summary, storage_graph_counts=counts,
                                                  exact_reproduction=True, verified_input_files=len(before)),
                                             sort_keys=True))


@pytest.mark.parametrize("fault", ["authentication", "nonfinite_logits", "validation_interrupt"])
def test_real_data_path_aborts_and_releases_writer_lock(complete, monkeypatch, fault):
    paths, _, _ = complete
    lock_path = paths.cache_dir / "_runs/writer.lock"
    with seeded_cpu():
        events = observe_data_path(monkeypatch, paths)
        model, optimizer = model_and_optimizer()
        initial = model_state(model)
        loss_spec, device = engine.LossSpec(), torch.device("cpu")
        interrupt = KeyboardInterrupt("injected validation interruption")
        forwarded = []
        changed_file = None
        with open_training_data(spec_for(paths, full=False)) as context:
            loaders = make_training_loaders(context, TrainingLoaderConfig(train_batch_size=1))
            real_forward = model.forward

            def forward(graphs, metadata):
                forwarded.append(model.training)
                logits = real_forward(graphs, metadata)
                if fault == "nonfinite_logits" and len(forwarded) == 2:
                    return logits * float("nan")
                if fault == "validation_interrupt" and not model.training:
                    raise interrupt
                return logits

            def corrupt_uncached_batch(*args, **kwargs):
                nonlocal changed_file
                if changed_file is None:
                    assert len(events["deserialize"]) == 1
                    first = events["deserialize"][0]
                    other = ({"train/batch_00000.pt", "train/batch_00001.pt"} - {first}).pop()
                    changed_file = paths.cache_dir / other
                    changed_file.write_bytes(flip(changed_file.read_bytes()))

            monkeypatch.setattr(model, "forward", forward)
            if fault == "authentication":
                with optimizer.register_step_post_hook(corrupt_uncached_batch):
                    with pytest.raises(ValueError, match="SHA-256 mismatch") as caught:
                        engine.train_epoch(model, loaders, optimizer, loss_spec, device, 0, 0)
                bad_key = changed_file.relative_to(paths.cache_dir).as_posix()
                assert read_failure_context(caught.value)["batch_path"] == bad_key
                assert events["snapshot"][-1] == bad_key and bad_key not in events["deserialize"]
                assert sum(len(batch) for batch in events["accept"]) == len(forwarded) in (1, 2)
                assert loaders.cache_stats("train").failed_loads == 1
                assert not events["finish"]
            elif fault == "nonfinite_logits":
                with pytest.raises(ValueError, match="Logits must be finite"):
                    engine.train_epoch(model, loaders, optimizer, loss_spec, device, 0, 0)
                assert len(events["accept"]) == 1 and forwarded == [True, True]
                assert not events["finish"]
            else:
                trained = engine.train_epoch(model, loaders, optimizer, loss_spec, device, 0, 0)
                assert trained.next_global_step == 3
                with pytest.raises(KeyboardInterrupt) as caught:
                    engine.evaluate_split(model, loaders, loss_spec, device)
                assert caught.value is interrupt and forwarded == [True, True, True, False]
                assert [split for split, _ in events["finish"]] == ["train"]
                assert all(sample.split == "train" for batch in events["accept"] for sample in batch)
            assert not loaders._active_splits and context.active
            assert any(not torch.equal(p, initial["parameters"][name]) for name, p in model.named_parameters())
            assert all(state["step"].item() == len(events["accept"]) for state in optimizer.state.values())
            with pytest.raises(RuntimeError, match="writer lock unavailable"):
                with integrity.writer_lock(lock_path):
                    pytest.fail("The active context must still hold the read lock")
        assert not context.active
        with integrity.writer_lock(lock_path):
            pass
        print("INTEGRATION_FAILURE " + json.dumps(dict(fault=fault, accepted=len(events["accept"]),
                                                       forwards=len(forwarded), writer_lock_reacquired=True)))
