import copy
import csv
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
from PIL import Image
import psutil
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Data

from scripts import build_graph_cache as build
from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from source import TrainingEngine as engine
from source import TrainingMetrics as metrics
from source import TrainingRun as monitoring
from source.DataHandler import DataHandler
from source.DatasetQuality import ExclusionRecord
from source.DatasetSplits import save_dataset_splits
from source.GalaxyGraphBuilder import create_cache_fingerprint
from source.GraphCache import FORMAT_VERSION
from source.MetadataPreprocessing import fit_metadata_preprocessing, save_metadata_preprocessing, transform_metadata
from source.QualityArtifacts import load_quality_artifacts, save_quality_artifacts
from source.TrainingData import TrainingDataSpec, open_training_data
from source.TrainingLoaders import TrainingLoaderConfig, make_training_loaders
from test_training_engine_integration import exact, inventory, model_and_optimizer, model_state, observe_data_path
from test_training_engine_integration import seeded_cpu, verify_split
from test_training_engine_observer import assert_rng, rng_snapshot
from test_validate_graph_cache import reference


@pytest.fixture
def monitoring_inputs(tmp_path, reference, request):
    """Expand the authenticated fixture to get unequal train-derived target weights."""
    root = tmp_path / "input"
    source = root / "Galaxy/Galaxy10_DECals.h5"
    source.parent.mkdir(parents=True)
    labels = np.array([0, 0, 0, 1, 1, 0, 0, 1, 1, 2, 3], dtype=np.int64)
    variant = getattr(request, "param", False)
    if variant:
        labels = np.append(labels, [4, 5, 6])
    if variant == "evaluation_process":
        # The retained validation labels lie outside the train support. This
        # deliberately separates model selection from the last training epoch.
        labels[[6, 7]] = 9
    test_stop = len(labels)
    train_indices = np.arange(6)
    if variant == "weighted_evaluation":
        labels[9] = 0
        labels = np.append(labels, np.arange(2, 10))
        train_indices = np.concatenate((train_indices, np.arange(test_stop, len(labels))))
    population_size = len(labels)
    raw = np.arange(population_size * 4, dtype=np.float32).reshape(population_size, 4)
    images = np.random.default_rng(42).integers(60, 256, (population_size, 48, 48, 3), dtype=np.uint8)
    images[[5, 8]] = 32
    with h5py.File(source, "w") as file:
        file["images"], file["ans"] = images, labels
        for column, field in enumerate(("ra", "dec", "pxscale", "redshift")):
            file[field] = raw[:, column]

    canonical = root / "Cache/splits"
    canonical.mkdir(parents=True)
    groups = {"train": train_indices, "val": np.arange(6, 9), "test": np.arange(9, test_stop)}
    preprocessing = fit_metadata_preprocessing(raw[groups["train"]])
    original = {}
    for split, indices in groups.items():
        original[split + "_indices"] = indices
        original[split + "_metadata"] = transform_metadata(raw[indices], preprocessing)
    save_dataset_splits(canonical / "dataset_splits.npz", original, dataset_size=len(labels))
    save_metadata_preprocessing(canonical / "metadata_preprocessing.joblib", preprocessing)
    artifacts = {path.name: integrity.sha256(path) for path in canonical.iterdir()}
    source_sha = integrity.sha256(source)
    canonical_hashes = {"hdf5": source_sha, **artifacts}
    quality = canonical / "quality_v1"
    with DataHandler(source.parent) as handler:
        save_quality_artifacts(
            quality, handler, canonical, [ExclusionRecord(5, "train", 5, 0, (32, 32, 32)),
                                          ExclusionRecord(8, "validation", 2, 1, (32, 32, 32))],
            canonical_sha256=canonical_hashes, creator_revision=migration.APPROVED_BUILDER_REVISION)
        active, _, quality_manifest = load_quality_artifacts(
            quality, handler, canonical, canonical_sha256=canonical_hashes,
            manifest_sha256=integrity.sha256(quality / "dataset_manifest.json"))

    cache_ref = reference["cache"]
    params, storage_size = cache_ref["graph_params"], 2
    configs, historical_configs = {}, {}
    for split, prefix in build.SPLITS.items():
        for arrays, destination in ((active, configs), (original, historical_configs)):
            indices, rows = arrays[prefix + "_indices"], arrays[prefix + "_metadata"]
            fingerprint = create_cache_fingerprint(indices, rows, storage_size, params, source_sha256=source_sha)
            destination[split] = dict(format_version=FORMAT_VERSION, source_sha256=source_sha, batch_size=storage_size,
                                      graph_params=params, galaxy_count=len(indices), fingerprint=fingerprint)
        size = len(active[prefix + "_indices"])
        cache_ref["splits"][split] = dict(graphs=size, batches=(size + 1) // 2, fingerprint=configs[split]["fingerprint"])

    # This fixture has generated quality batches only. The validator uses the
    # historical provenance declaration, with an empty migration allocation.
    commit = reference["historical"]["commit"]
    settings = build.Settings(root, artifacts, source_sha,
                              {split: cfg["galaxy_count"] for split, cfg in historical_configs.items()},
                              graph_params=params, batch_size=storage_size)
    repo_source = Path(__file__).resolve().parents[1] / "scripts/build_graph_cache.py"
    history = build.provenance(settings, historical_configs, (commit, {"scripts/build_graph_cache.py":
                                                                      integrity.sha256(repo_source)}))
    writer = dict(history, git_commit=cache_ref["origins"]["generated"]["commit"], splits=configs)
    del writer["diagnostics"]
    history_dir = root / "historical-test-provenance"
    history_dir.mkdir()
    history_manifest = history_dir / "manifest.json"
    history_ledger = history_dir / "batches.json"
    integrity.atomic_json(history_manifest, history)
    integrity.atomic_json(history_ledger, dict(schema_version=1, manifest_sha256=integrity.sha256(history_manifest),
                                              batches={}))
    quality_digest = integrity.sha256(quality / "dataset_manifest.json")
    digests = migration.References(integrity.sha256(history_manifest), integrity.sha256(history_ledger), quality_digest)
    reference["reference_id"] = "synthetic-59807"
    reference["historical"].update(manifest_sha256=digests.historical_manifest,
                                   ledger_sha256=digests.historical_ledger, migrated_ranges=[])
    reference["quality"]["excluded_indices"] = [5, 8]
    reference["canonical"].update(graphs=population_size, hdf5_size_bytes=source.stat().st_size, hdf5_sha256=source_sha,
                                  split_sha256=artifacts["dataset_splits.npz"],
                                  preprocessing_sha256=artifacts["metadata_preprocessing.joblib"])
    reference["quality_artifacts"].update(manifest_sha256=quality_digest,
                                          split_sha256=integrity.sha256(quality / "dataset_splits.npz"),
                                          preprocessing_sha256=integrity.sha256(quality / "metadata_preprocessing.joblib"))
    graph_count = population_size - 2
    batch_count = sum(split["batches"] for split in cache_ref["splits"].values())
    cache_ref.update(graphs=graph_count, batches=batch_count, batch_size=2)
    cache_ref["origins"]["generated"].update(graphs=graph_count, batches=batch_count)
    cache_ref["origins"]["migrated"].update(graphs=0, batches=0)
    target = root / "Cache/graphs_v2_quality_v1"
    runs = target / "_runs"
    runs.mkdir(parents=True)
    (runs / "writer.lock").touch()
    population = dict(canonical_size=population_size, active_size=graph_count, excluded_indices=[5, 8],
                      split_sizes={split: cfg["galaxy_count"] for split, cfg in configs.items()})
    integrity.atomic_json(runs / "manifest.json",
                          migration.quality_manifest(configs, population, quality_manifest, history, digests, writer))
    manifest_sha = cache_ref["manifest_sha256"] = integrity.sha256(runs / "manifest.json")
    run_id = cache_ref["origins"]["generated"]["run_id"]
    integrity.atomic_json(runs / f"run-{run_id}.json", dict(schema_version=1, manifest_sha256=manifest_sha,
                                                          run_id=run_id, writer=writer, kind="generated"))
    entries = {}
    for split, prefix in build.SPLITS.items():
        folder = target / split
        folder.mkdir()
        config = configs[split]
        integrity.atomic_json(folder / "config.json", config)
        indices, rows = active[prefix + "_indices"], active[prefix + "_metadata"]
        for offset in range(0, len(indices), storage_size):
            batch_id = offset // storage_size
            graphs = [Data(x=torch.tensor([[0.0, 0.25, 0.0], [0.5, 1.0, 0.5]]),
                           edge_index=torch.tensor([[0, 1], [1, 0]]),
                           y=torch.tensor([labels[index]]), metadata=torch.tensor(row[None, :]))
                      for index, row in zip(indices[offset:offset + 2], rows[offset:offset + 2], strict=True)]
            torch.save(graphs, folder / f"batch_{batch_id:05d}.pt")
            record = integrity.batch_record(target, split, batch_id, config, indices, labels, rows)
            entries[record["path"]] = dict(record=record, origin={"kind": "generated", "run_id": run_id})
    integrity.atomic_json(runs / "batches.json", dict(schema_version=migration.QUALITY_LEDGER_VERSION,
                                                    manifest_sha256=manifest_sha, batches=entries))
    cache_ref["ledger_sha256"] = integrity.sha256(runs / "batches.json")
    references = root / "synthetic.json"
    integrity.atomic_json(references, reference)
    spec = TrainingDataSpec(root, references, integrity.sha256(references), full_batch_hash=False)
    paths = SimpleNamespace(cache_dir=target)
    before = inventory(root)
    yield spec, paths
    assert inventory(root) == before
    with integrity.writer_lock(runs / "writer.lock"):
        pass
    print("MONITORING_RESULT " + json.dumps(dict(kind="fixture", files_preserved=len(before), lock_reacquired=True,
                                               canonical_rows=population_size, graphs=graph_count, storage_batches=batch_count,
                                               labels={
                                                   name: labels[active[prefix + "_indices"]].tolist()
                                                   for name, prefix in build.SPLITS.items()
                                               })))


def loaders_for(context):
    return make_training_loaders(context, TrainingLoaderConfig(train_batch_size=2, validation_batch_size=2,
                                                              sampler_seed=42, generator_seed=90))


def loss_for(context, weighted):
    train = context.split_data("train")
    assert train.labels.tolist() == [0, 0, 0, 1, 1]
    assert context.split_data("validation").labels.tolist() == [0, 1]
    # Inverse counts with add-one smoothing, using only train labels.
    # Store the engine's float32 weight representation explicitly.
    weights = tuple((1 / (np.bincount(train.labels, minlength=10) + 1)).astype(np.float32).tolist())
    return engine.LossSpec(weights if weighted else None)


def measure_epoch(monitor, model, loaders, optimizer, loss_spec, epoch, step, *, train_events=None):
    cpu = torch.device("cpu")
    with monitor.measure_epoch(epoch) as measured:
        with monitor.begin_split("train", expected_samples=5, expected_batches=3) as active:
            def observe(event):
                active.observe(event)
                if train_events is not None:
                    train_events.append(event)

            trained = engine.train_epoch(model, loaders, optimizer, loss_spec, cpu, epoch, step,
                                         max_grad_norm=0.1, observer=observe)
            active.finish(trained.train)
        before_validation = model_state(model), copy.deepcopy(optimizer.state_dict())
        with monitor.begin_split("validation", expected_samples=2, expected_batches=1) as active:
            evaluated = engine.evaluate_split(model, loaders, loss_spec, cpu, observer=active.observe)
            active.finish(evaluated)
        exact((model_state(model), optimizer.state_dict()), before_validation)
    return trained, evaluated, measured.runtime


def plain_epoch(model, loaders, optimizer, loss_spec, epoch, step):
    """Measure the control outside the engine without registering an observer."""
    def sample(elapsed):
        return metrics.MemorySample(elapsed, psutil.Process().memory_info().rss, psutil.virtual_memory().available)

    def runtime(start, count, initial):
        final = sample(perf_counter() - start)
        elapsed = perf_counter() - start
        return metrics.SplitRuntime(elapsed, count / elapsed, (initial, final),
                                    max(initial.rss_bytes, final.rss_bytes))

    cpu = torch.device("cpu")
    total_at, total_first = perf_counter(), sample(0)
    train_at, train_first = perf_counter(), sample(0)
    trained = engine.train_epoch(model, loaders, optimizer, loss_spec, cpu, epoch, step, max_grad_norm=0.1)
    train = runtime(train_at, 5, train_first)
    validation_at, validation_first = perf_counter(), sample(0)
    evaluated = engine.evaluate_split(model, loaders, loss_spec, cpu)
    validation = runtime(validation_at, 2, validation_first)
    return trained, evaluated, metrics.EpochRuntime(train, validation, runtime(total_at, 7, total_first))


def make_event(trained, evaluated, runtime, attempt):
    record = metrics.build_epoch_metrics(trained, evaluated, run_id="monitoring-test", attempt_id=attempt,
                                         runtime=runtime)
    data = metrics.encode_epoch_metrics(record)
    assert metrics.encode_epoch_metrics(metrics.decode_epoch_metrics(data)) == data
    digest = hashlib.sha256(data).hexdigest()
    return metrics.AcceptedEpochEvent(record, digest, f"synthetic-epoch-{record.epoch}")


def exports(root, events):
    files = root / "epochs.jsonl", root / "epochs.csv"
    metrics.rebuild_metrics_exports(events, jsonl_path=files[0], csv_path=files[1])
    output = tuple(path.read_bytes() for path in files)
    metrics.rebuild_metrics_exports(iter(events), jsonl_path=files[0], csv_path=files[1])
    assert output == tuple(path.read_bytes() for path in files)
    assert [metrics.decode_epoch_metrics(line) for line in output[0].splitlines()] == [event.record for event in events]
    reader = csv.DictReader(output[1].decode("utf-8").splitlines())
    assert tuple(reader.fieldnames) == metrics.CSV_COLUMNS
    for row, event in zip(reader, events, strict=True):
        record = event.record
        assert [int(row[key]) for key in ("epoch", "initial_global_step", "next_global_step")] == [
            record.epoch, record.initial_global_step, record.next_global_step]
        assert row["attempt_id"] == record.attempt_id and row["run_id"] == record.run_id
        for split in (record.train, record.validation):
            for name in ("accuracy", "macro_f1", "balanced_accuracy"):
                assert float(row[f"{split.split}_{name}"]) == getattr(split.metrics, name).value
            assert float(row[f"{split.split}_cross_entropy"]) == split.loss.cross_entropy.value
            weighted = split.loss.weighted_objective
            assert row[f"{split.split}_weighted_objective"] == ("" if weighted is None else str(weighted.value))
    return output


def assert_live_events(root, attempt, events, provisional):
    acc = EventAccumulator(str(root / "attempts" / attempt / "tensorboard")).Reload()
    scalar_tags = set(acc.Tags()["scalars"])
    steps = [event.global_step for event in provisional]
    assert [point.step for point in acc.Scalars("step/train/loss")] == steps
    assert [point.value for point in acc.Scalars("step/train/loss")] == pytest.approx(
        [event.objective for event in provisional])
    assert [point.value for point in acc.Scalars("step/train/cross_entropy")] == pytest.approx(
        [event.cross_entropy for event in provisional])
    assert [point.value for point in acc.Scalars("step/train/gradient_norm")] == pytest.approx(
        [event.grad_norm_pre_clip for event in provisional])
    assert all(event.grad_norm_pre_clip > 0.1 for event in provisional)
    assert [point.value for point in acc.Scalars("step/optimizer/lr/group_0")] == pytest.approx([0.01] * len(steps))
    for name in ("samples_per_second", "eta_seconds", "rss_sampled_bytes", "available_ram_bytes"):
        assert [point.step for point in acc.Scalars(f"step/runtime/{name}")] == steps
    assert all(point.value > 0 for point in acc.Scalars("step/runtime/samples_per_second"))
    assert all(point.value > 0 for point in acc.Scalars("step/runtime/rss_sampled_bytes"))
    assert [point.value for point in acc.Scalars("step/runtime/eta_seconds")][2::3] == [0] * len(events)
    assert bool("step/train/weighted_objective" in scalar_tags) == (provisional[0].weighted_objective is not None)
    for name in ("train", "validation"):
        prefix = f"epoch/{name}"
        splits = [getattr(event.record, name) for event in events]
        epochs = [event.record.epoch for event in events]
        for tag, values in (
            ("loss/cross_entropy", [split.loss.cross_entropy.value for split in splits]),
            ("metrics/accuracy", [split.metrics.accuracy.value for split in splits]),
            ("metrics/macro_f1", [split.metrics.macro_f1.value for split in splits]),
            ("metrics/balanced_accuracy", [split.metrics.balanced_accuracy.value for split in splits]),
        ):
            points = acc.Scalars(f"{prefix}/{tag}")
            assert [point.step for point in points] == epochs
            assert [point.value for point in points] == pytest.approx(values)
        assert f"{prefix}/metrics/recall/class_9" not in scalar_tags
        weighted = splits[0].loss.weighted_objective is not None
        assert (f"{prefix}/loss/weighted_objective" in scalar_tags) == weighted
        if weighted:
            assert [point.value for point in acc.Scalars(f"{prefix}/loss/weighted_objective")] == pytest.approx(
                [split.loss.weighted_objective.value for split in splits])
        images = acc.Images(f"{prefix}/metrics/confusion_matrix")
        assert [item.step for item in images] == epochs
        for item in images:
            with Image.open(BytesIO(item.encoded_image_string)) as decoded:
                decoded.load()
                assert decoded.format == "PNG" and decoded.size == (600, 500)
    return sorted(scalar_tags)

def assert_runtime(runtime, count):
    assert runtime.elapsed_seconds > 0
    assert runtime.samples_per_second == count / runtime.elapsed_seconds
    assert runtime.memory_samples and runtime.memory_samples[0].elapsed_seconds == 0
    timestamps = [sample.elapsed_seconds for sample in runtime.memory_samples]
    assert timestamps == sorted(timestamps) and timestamps[-1] <= runtime.elapsed_seconds
    assert all(sample.rss_bytes > 0 and sample.available_ram_bytes > 0 for sample in runtime.memory_samples)
    assert runtime.sampled_max_rss_bytes == max(sample.rss_bytes for sample in runtime.memory_samples)


def assert_loss(result, labels, ce, loss_spec):
    assert result.loss.cross_entropy.numerator == pytest.approx(sum(ce))
    assert result.loss.cross_entropy.denominator == len(labels)
    if loss_spec.class_weights is None:
        assert result.loss.weighted_objective is None
        return
    weights = torch.tensor(loss_spec.class_weights, dtype=torch.float32)[labels].tolist()
    assert len(set(weights)) == 2
    assert result.loss.weighted_objective.denominator == sum(weights)
    assert result.loss.weighted_objective.numerator == pytest.approx(
        sum(w * value for w, value in zip(weights, ce, strict=True)))
    assert result.loss.weighted_objective.value != pytest.approx(result.loss.cross_entropy.value)


def compared_run(spec, paths, root, monkeypatch, mode, weighted, *, epochs=2):
    run_id = "monitoring-test"
    attempt = "comparison"
    with seeded_cpu(), monkeypatch.context() as patch:
        observed = observe_data_path(patch, paths)
        with open_training_data(spec) as context:
            assert context.summary["mode"] == "inventory_only"
            model, optimizer = model_and_optimizer()
            initial = model_state(model), copy.deepcopy(optimizer.state_dict())
            loaders = loaders_for(context)
            spec_loss = loss_for(context, weighted)
            data = {split: context.split_data(split) for split in ("train", "validation")}
            history, events, provisional = [], [], []
            last_storage = {"train": None, "validation": None}
            samples = []

            def collect(module, args, logits):
                graphs = args[0]
                with torch.no_grad():
                    ce = F.cross_entropy(logits.detach(), graphs.y, reduction="none")
                samples.extend(zip(graphs.y.tolist(), ce.tolist(), strict=True))

            def epochs_run(monitor):
                step = 7
                for epoch in range(epochs):
                    sample_at, accepted_at, reads_at = len(samples), len(observed["accept"]), len(observed["snapshot"])
                    if monitor is None:
                        train, validation, runtime = plain_epoch(model, loaders, optimizer, spec_loss, epoch, step)
                    else:
                        train, validation, runtime = measure_epoch(monitor, model, loaders, optimizer,
                                                                  spec_loss, epoch, step, train_events=provisional)
                    assert (train.initial_global_step, train.next_global_step, train.optimizer_steps) == (step, step + 3, 3)
                    step = train.next_global_step
                    accepted_batches = observed["accept"][accepted_at:]
                    reads = observed["snapshot"][reads_at:]
                    rows = samples[sample_at:]
                    orders = []
                    for split, result, batches, selected in (
                        ("train", train.train, accepted_batches[:3], rows[:5]),
                        ("validation", validation, accepted_batches[3:], rows[5:]),
                    ):
                        split_reads = [key for key in reads if key.startswith(split + "/")]
                        order, last_storage[split] = verify_split(
                            result, data[split], batches, 2, last_storage[split], split_reads, spec_loss)
                        orders.append(order)
                        labels, ce = zip(*selected, strict=True)
                        assert list(labels) == data[split].labels[order].tolist()
                        assert_loss(result, list(labels), ce, spec_loss)
                        assert_runtime(getattr(runtime, split), len(labels))
                    assert_runtime(runtime.total, 7)
                    assert runtime.total.elapsed_seconds >= (runtime.train.elapsed_seconds
                                                             + runtime.validation.elapsed_seconds)
                    event = make_event(train, validation, runtime, attempt)
                    if monitor is not None:
                        monitor.publish_accepted_epoch(event)
                    events.append(event)
                    history.append((train, validation, orders, model_state(model), copy.deepcopy(optimizer.state_dict())))

            rng_before = rng_snapshot()
            with model.register_forward_hook(collect):
                if mode is None:
                    epochs_run(None)
                else:
                    with monitoring.open_run_monitor(root, run_id=run_id, attempt_id=attempt,
                                                     config=monitoring.MonitorConfig(mode, batch_every=2)) as monitor:
                        epochs_run(monitor)
                        if mode is monitoring.TensorBoardMode.OPTIONAL:
                            assert monitor.state.status == "degraded"
                        else:
                            assert monitor.state.status == ("disabled" if mode is monitoring.TensorBoardMode.DISABLED else "active")
                    assert monitor.state.status == "closed"
            assert_rng(rng_before)
            assert observed["dataset"] == observed["loader"] == ["train", "validation"]
            assert observed["snapshot"] == observed["deserialize"]
            assert [name for name, coverage in observed["finish"] if coverage.complete] == ["train", "validation"] * epochs
            assert len(samples) == 7 * epochs
            assert all(state["step"].item() == 3 * epochs for state in optimizer.state.values())
        assert not context.active
        with integrity.writer_lock(paths.cache_dir / "_runs/writer.lock"):
            pass
        output = exports(root, events)
        tag_list = []
        if mode is monitoring.TensorBoardMode.REQUIRED:
            assert [event.global_step for event in provisional] == list(range(8, 8 + epochs * 3))
            assert [event.batch_samples for event in provisional] == [2, 2, 1] * epochs
            tag_list = assert_live_events(root, attempt, events, provisional)
        elif mode is monitoring.TensorBoardMode.DISABLED:
            assert not (root / "attempts" / attempt / "tensorboard").exists()
        return initial, history, events, tag_list, hashlib.sha256(output[0]).hexdigest()


def same_science(left, right):
    exact(left[0], right[0])
    for (train, validation, order, model, adam), (other_train, other_validation, other_order, other_model, other_adam) in zip(
        left[1], right[1], strict=True,
    ):
        assert (train, validation, order) == (other_train, other_validation, other_order)
        exact(model, other_model)
        exact(adam, other_adam)


@pytest.mark.parametrize("weighted", [False, True])
def test_three_monitoring_modes_equal(monitoring_inputs, tmp_path, monkeypatch, weighted):
    spec, paths = monitoring_inputs
    inputs_before = inventory(spec.root)
    rng_before = rng_snapshot()
    results = {}
    for mode in (None, monitoring.TensorBoardMode.DISABLED, monitoring.TensorBoardMode.REQUIRED):
        name = "observer-free" if mode is None else mode.value
        root = tmp_path / name
        root.mkdir()
        results[name] = compared_run(spec, paths, root, monkeypatch, mode, weighted)
        assert_rng(rng_before)
        assert inventory(spec.root) == inputs_before
    for name in ("disabled", "required"):
        same_science(results["observer-free"], results[name])
    initial, history, events, tags, export_sha = results["required"]
    current = history[-1][3]
    assert any(not torch.equal(p, initial[0]["parameters"][name]) for name, p in current["parameters"].items())
    print("MONITORING_RESULT " + json.dumps(dict(
        kind="comparison", weighted=weighted, exact_science=True, rng_preserved=True,
        global_steps=[7, 10, 13], optimizer_steps=6, train_batches=[2, 2, 1],
        no_test_deserialization=True, scalar_tags=tags, export_sha256=export_sha,
        mode_epoch_seconds={name: [event.record.runtime.total.elapsed_seconds for event in result[2]]
                            for name, result in results.items()},
        epochs=[dict(epoch=event.record.epoch, digest=event.record_sha256,
                     train_ce=event.record.train.loss.cross_entropy.value,
                     validation_ce=event.record.validation.loss.cross_entropy.value,
                     train_weighted=None if not weighted else event.record.train.loss.weighted_objective.value,
                     validation_weighted=None if not weighted else event.record.validation.loss.weighted_objective.value,
                     train_accuracy=event.record.train.metrics.accuracy.value,
                     validation_accuracy=event.record.validation.metrics.accuracy.value,
                     runtime=asdict(event.record.runtime)) for event in events])))


def open_attempt(root, *, mode=monitoring.TensorBoardMode.REQUIRED, attempt="first"):
    return monitoring.open_run_monitor(root, run_id="monitoring-test", attempt_id=attempt,
                                       config=monitoring.MonitorConfig(mode=mode, batch_every=2))


def test_two_attempts_one_logical_export(monitoring_inputs, tmp_path, monkeypatch):
    spec, paths = monitoring_inputs
    root = tmp_path / "attempts-run"
    root.mkdir()
    with seeded_cpu(), monkeypatch.context() as patch:
        observed = observe_data_path(patch, paths)
        with open_training_data(spec) as context:
            model, optimizer = model_and_optimizer()
            loaders, loss_spec = loaders_for(context), loss_for(context, False)
            events = []
            prior = None
            for epoch, attempt in enumerate(("first", "second")):
                batch_events = []
                with open_attempt(root, attempt=attempt) as monitor:
                    trained, evaluated, runtime = measure_epoch(monitor, model, loaders, optimizer, loss_spec,
                                                               epoch, 7 + epoch * 3, train_events=batch_events)
                    event = make_event(trained, evaluated, runtime, attempt)
                    events.append(event)
                    monitor.publish_accepted_epoch(event)
                assert_live_events(root, attempt, [event], batch_events)
                assert (root / "attempts" / attempt / "console.log").is_file()
                if prior is None:
                    prior = inventory(root / "attempts/first")
            assert prior == inventory(root / "attempts/first")
            assert observed["snapshot"] == observed["deserialize"]
    exports(root, events)
    assert [event.record.epoch for event in events] == [0, 1]
    assert [event.record.next_global_step for event in events] == [10, 13]
    print("MONITORING_RESULT " + json.dumps(dict(kind="attempts", attempts=["first", "second"],
                                               epoch_indices=[0, 1], earlier_attempt_unchanged=True, export_rows=2)))


def fail_scalar(monkeypatch, predicate, error):
    write = SummaryWriter.add_scalar

    def write_or_fail(self, tag, value, global_step=None, **options):
        if predicate(tag, global_step):
            raise error
        return write(self, tag, value, global_step=global_step, **options)

    monkeypatch.setattr(SummaryWriter, "add_scalar", write_or_fail)


def test_optional_batch_failure_matches_control(monitoring_inputs, tmp_path, monkeypatch, capsys):
    spec, paths = monitoring_inputs
    base, degraded = tmp_path / "control", tmp_path / "optional"
    base.mkdir()
    degraded.mkdir()
    wanted = OSError("synthetic optional writer failure")
    fail_scalar(monkeypatch, lambda tag, step: tag == "step/train/loss" and step == 8, wanted)
    baseline = compared_run(spec, paths, base, monkeypatch, None, False, epochs=1)
    result = compared_run(spec, paths, degraded, monkeypatch, monitoring.TensorBoardMode.OPTIONAL, False, epochs=1)
    same_science(baseline, result)
    text = (degraded / "attempts/comparison/console.log").read_text(encoding="utf-8")
    assert text.count(str(wanted)) == 1 and "split=validation batches=1/1" in text
    assert "split=train batches=3/3" in text and str(wanted) in capsys.readouterr().err
    print("MONITORING_RESULT " + json.dumps(dict(kind="optional", degraded=True, exact_science=True,
                                               export_rows=1, progress_continued=True)))


def test_required_batch_failure_after_real_step(monitoring_inputs, tmp_path, monkeypatch):
    spec, paths = monitoring_inputs
    root = tmp_path / "required"
    root.mkdir()
    wanted = OSError("synthetic required batch failure")
    fail_scalar(monkeypatch, lambda tag, step: tag == "step/train/loss" and step == 8, wanted)
    with seeded_cpu(), monkeypatch.context() as patch:
        observed = observe_data_path(patch, paths)
        with pytest.raises(OSError) as caught:
            with open_training_data(spec) as context:
                model, optimizer = model_and_optimizer()
                before = model_state(model)["parameters"]
                loaders = loaders_for(context)
                with open_attempt(root) as monitor:
                    measure_epoch(monitor, model, loaders, optimizer, loss_for(context, False), 0, 7)
        assert caught.value is wanted and monitor.state.status == "closed" and not context.active
        assert len(observed["accept"]) == 1 and not observed["finish"]
        assert all(state["step"].item() == 1 for state in optimizer.state.values())
        assert any(not torch.equal(param, before[name]) for name, param in model.named_parameters())
        assert not list(root.glob("epochs.*"))
        assert all(key.startswith("train/") for key in observed["deserialize"])
    print("MONITORING_RESULT " + json.dumps(dict(kind="required_batch", optimizer_steps_preserved=1,
                                               accepted_epochs=0, original_exception=True)))


def test_interrupted_epoch_preserves_prior_exports_and_provisional_points(monitoring_inputs, tmp_path, monkeypatch):
    spec, paths = monitoring_inputs
    root = tmp_path / "interrupted"
    root.mkdir()
    with seeded_cpu(), monkeypatch.context() as patch:
        observed = observe_data_path(patch, paths)
        with pytest.raises(KeyboardInterrupt, match="synthetic interrupt"):
            with open_training_data(spec) as context:
                model, optimizer = model_and_optimizer()
                loaders, loss_spec = loaders_for(context), loss_for(context, False)
                with open_attempt(root) as monitor:
                    trained, evaluated, runtime = measure_epoch(monitor, model, loaders, optimizer, loss_spec, 0, 7)
                    event = make_event(trained, evaluated, runtime, "first")
                    monitor.publish_accepted_epoch(event)
                    earlier = exports(root, [event])
                    with monitor.measure_epoch(1) as interrupted:
                        with monitor.begin_split("train", expected_samples=5, expected_batches=3) as active:
                            def interrupt(event):
                                active.observe(event)
                                raise KeyboardInterrupt("synthetic interrupt after accepted train batch")

                            engine.train_epoch(model, loaders, optimizer, loss_spec, torch.device("cpu"),
                                               1, 10, max_grad_norm=0.1, observer=interrupt)
        assert not context.active and monitor.state.status == "closed"
        assert [split for split, _ in observed["finish"]] == ["train", "validation"]
        assert all(state["step"].item() == 4 for state in optimizer.state.values())
        with pytest.raises(RuntimeError, match="requires"):
            _ = interrupted.runtime
        with pytest.raises(RuntimeError, match="requires"):
            _ = active.runtime
        assert earlier == tuple((root / name).read_bytes() for name in ("epochs.jsonl", "epochs.csv"))
        with integrity.writer_lock(paths.cache_dir / "_runs/writer.lock"):
            pass
    acc = EventAccumulator(str(root / "attempts/first/tensorboard")).Reload()
    assert [point.step for point in acc.Scalars("step/train/loss")] == [8, 9, 10, 11]
    assert [point.step for point in acc.Scalars("epoch/train/loss/objective")] == [0]
    print("MONITORING_RESULT " + json.dumps(dict(kind="interrupted", accepted_epochs=1,
                                               provisional_steps=[8, 9, 10, 11], previous_exports_preserved=True)))


def test_required_publication_failure_preserves_accepted_record(monitoring_inputs, tmp_path, monkeypatch):
    spec, paths = monitoring_inputs
    root = tmp_path / "publication"
    root.mkdir()
    wanted = OSError("synthetic accepted epoch publication failure")
    fail_scalar(monkeypatch, lambda tag, step: tag == "epoch/train/loss/cross_entropy", wanted)
    with seeded_cpu(), monkeypatch.context() as patch:
        observed = observe_data_path(patch, paths)
        with pytest.raises(OSError) as caught:
            with open_training_data(spec) as context:
                model, optimizer = model_and_optimizer()
                with open_attempt(root) as monitor:
                    trained, evaluated, runtime = measure_epoch(monitor, model, loaders_for(context),
                                                               optimizer, loss_for(context, False), 0, 7)
                    event = make_event(trained, evaluated, runtime, "first")
                    payload = metrics.encode_epoch_metrics(event.record)
                    monitor.publish_accepted_epoch(event)
        assert caught.value is wanted and not context.active and monitor.state.status == "closed"
        assert [split for split, _ in observed["finish"]] == ["train", "validation"]
        assert metrics.encode_epoch_metrics(event.record) == payload
        assert hashlib.sha256(payload).hexdigest() == event.record_sha256
    assert exports(root, [event])[0] == payload + b"\n"
    acc = EventAccumulator(str(root / "attempts/first/tensorboard")).Reload()
    assert [point.step for point in acc.Scalars("step/train/loss")] == [8, 9, 10]
    assert [point.step for point in acc.Scalars("epoch/train/loss/objective")] == [0]
    assert "epoch/train/loss/cross_entropy" not in acc.Tags()["scalars"]
    print("MONITORING_RESULT " + json.dumps(dict(kind="publication_boundary", accepted_record_preserved=True,
                                               export_rows=1, tensorboard_partial=True)))
