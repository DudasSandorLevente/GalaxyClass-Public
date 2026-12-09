import hashlib
from contextlib import contextmanager
from dataclasses import asdict, replace
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from scripts import graph_cache_integrity as integrity
from source import EvaluationEngine as engine
from source.EvaluationData import TestPass as HeldOutPass
from source.EvaluationData import make_evaluation_dataset, open_test_pass
from source.EvaluationModel import open_evaluation
from source.GalaxyGNN import GalaxyGNN
from source.TrainingCheckpoint import _exact, capture_rng_state
from source.TrainingEngine import BatchLoss, BatchLossStats, evaluate_split
from source.TrainingRunStore import lock_run, read_run
from test_evaluation_model import (
    check_locks, inventory, monitoring_inputs, open_run, publish, reference, scenario, training_checkout,
)


REAL_FORWARD = GalaxyGNN.forward


def distinct_state(initial, epoch):
    state = {name: torch.zeros_like(value) for name, value in initial.items()}
    if epoch == 0:
        state["classifier.0.weight"][0, 64] = 1.0
        state["classifier.0.bias"][0] = 3.0
        state["classifier.2.weight"][2, 0] = 0.6
        state["classifier.2.bias"][3] = 2.2
    else:
        state["classifier.2.bias"][9] = 3.0
    return state


def independent(logits, labels):
    """Float64 NumPy log-sum-exp, and integer counts without project aggregators."""
    values = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    maxima = values.max(axis=1)
    ce = maxima + np.log(np.exp(values - maxima[:, None]).sum(axis=1)) - values[np.arange(len(labels)), labels]
    predictions = values.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    diagonal, support, predicted = matrix.diagonal(), matrix.sum(1), matrix.sum(0)

    def ratio(num, den):
        return [float(num / den) if den else 0.0, bool(den)]

    classes = [dict(precision=ratio(tp, pred), recall=ratio(tp, count),
                    f1=ratio(2 * tp, count + pred), support=int(count))
               for tp, count, pred in zip(diagonal, support, predicted, strict=True)]
    return dict(ce=ce.tolist(), mean=float(ce.mean()), predictions=predictions.tolist(), matrix=matrix.tolist(),
                per_class=classes, accuracy=float(diagonal.sum() / len(labels)),
                macro_f1=sum(row["f1"][0] for row in classes) / 10,
                balanced_accuracy=sum(row["recall"][0] for row in classes if row["support"]) / sum(support > 0))


def assert_classification(metrics, reference):
    assert [list(row) for row in metrics.confusion_matrix] == reference["matrix"]
    for field in ("accuracy", "macro_f1", "balanced_accuracy"):
        metric = getattr(metrics, field)
        assert metric.valid
        assert math.isclose(metric.value, reference[field], abs_tol=1e-14)
    for actual, expected in zip(metrics.per_class, reference["per_class"], strict=True):
        assert actual.support == expected["support"]
        for field in ("precision", "recall", "f1"):
            value = getattr(actual, field)
            assert value.valid == expected[field][1]
            assert math.isclose(value.value, expected[field][0], abs_tol=1e-14)


def run_science(runs, run_id, digest):
    """Executed in the real isolated evaluator checkout and one-thread process."""
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mkldnn.enabled = True
    torch.backends.mkldnn.deterministic = True
    repo = Path.cwd()
    rng = capture_rng_state()
    run_root = Path(runs) / run_id
    definition = read_run(Path(runs), run_id, repo_root=repo)
    data_root = Path(definition.config.data.root)
    before, data_before = inventory(run_root), inventory(data_root)
    first = None
    for size in (3, 1, 99, 3):
        with open_evaluation(Path(runs), run_id, repo_root=repo, reference_sha256=digest) as ctx:
            data = ctx.data.test_data()
            cache = ctx.data.summary["cache_dir"]
            model_before = {key: value.clone() for key, value in ctx.model.state_dict().items()}
            reads, opens, deserializations, forwarded, logits, losses, predicted = [], [], [], [], [], [], []
            read, open_path, load, compute = integrity.read_snapshot, Path.open, torch.load, engine.compute_batch_loss
            graphs_by_hash = {integrity.sha256(path): path.relative_to(cache).as_posix()
                              for path in (cache / "test").glob("batch_*.pt")}

            def read_snapshot(path, *args, **kwargs):
                if path.suffix == ".pt" and path.is_relative_to(cache):
                    assert path.parent.name == "test" and kwargs["bounded"] and kwargs["expected_identity"]
                    reads.append(path.relative_to(cache).as_posix())
                return read(path, *args, **kwargs)

            def open_spy(path, *args, **kwargs):
                if path.suffix == ".pt" and path.is_relative_to(cache):
                    assert path.parent.name == "test"
                    opens.append(path.relative_to(cache).as_posix())
                return open_path(path, *args, **kwargs)

            def load_spy(stream, **kwargs):
                assert isinstance(stream, BytesIO)
                assert kwargs == {"map_location": "cpu", "weights_only": False}
                deserializations.append(graphs_by_hash[hashlib.sha256(stream.getvalue()).hexdigest()])
                return load(stream, **kwargs)

            def forward(model, graphs, metadata):
                assert not model.training and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
                forwarded.extend(graphs.y.tolist())
                return REAL_FORWARD(model, graphs, metadata)

            def loss_spy(batch_logits, labels, spec):
                assert spec.class_weights is None
                value = compute(batch_logits, labels, spec)
                logits.extend(batch_logits.tolist())
                losses.extend(value.stats.cross_entropies)
                predicted.extend(batch_logits.argmax(1).tolist())
                return value

            with (patch.object(Path, "open", open_spy), patch.object(integrity, "read_snapshot", read_snapshot),
                  patch.object(torch, "load", load_spy), patch.object(GalaxyGNN, "forward", forward),
                  patch.object(engine, "compute_batch_loss", loss_spy)):
                result = engine.evaluate_test(ctx, batch_size=size)

            assert ctx.run.best_epoch == 0 and ctx.run.head.generation == 2
            assert ctx.run.best_checkpoint != ctx.run.head.last_checkpoint
            best_payload = load(run_root / ctx.run.best_checkpoint.path, weights_only=True, map_location="cpu")
            last_payload = load(run_root / ctx.run.head.last_checkpoint.path, weights_only=True, map_location="cpu")
            assert _exact(model_before, best_payload["model_state"])
            assert not _exact(best_payload["model_state"], last_payload["model_state"])
            assert _exact(dict(ctx.model.state_dict()), model_before)
            assert all(p.grad is None for p in ctx.model.parameters()) and not ctx.model.training
            assert _exact(capture_rng_state(), rng)
            assert reads == opens == deserializations == [f"test/batch_{i:05d}.pt" for i in range(3)]
            assert forwarded == data.labels.tolist() == [0, 3, 4, 5, 6]
            assert result.cache_activity.counts == (2, 3, 3, 0)
            assert result.cache_activity.hit_rate == 0.4
            batches = (5 + size - 1) // size
            expected_digest = hashlib.sha256(b"".join(
                n.to_bytes(8, "little", signed=True)
                for n in (5, *(value for pair in enumerate(data.indices.tolist()) for value in pair))
            )).hexdigest()
            assert result.coverage == (5, 5, 5, batches, batches, expected_digest)
            reference = independent(logits, forwarded)
            # Float32 torch CE versus float64 NumPy log-sum-exp on the same logits.
            np.testing.assert_allclose(losses, reference["ce"], rtol=0, atol=6e-7)
            assert predicted == reference["predictions"]
            assert math.isclose(result.loss.cross_entropy.value, reference["mean"], abs_tol=6e-7, rel_tol=0)
            assert result.loss.cross_entropy.denominator == 5 and result.loss.weighted_objective is None
            assert_classification(result.metrics, reference)
            # Read the saved training weights from the resolved configuration, never from test fitting.
            config_bytes = (run_root / "config.json").read_bytes()
            from source.TrainingConfig import decode_resolved_run_config
            weights = decode_resolved_run_config(config_bytes).loss_origin.loss_spec.class_weights
            assert weights is not None
            weighted = float(np.average(reference["ce"], weights=[weights[label] for label in forwarded]))
            assert abs(weighted - reference["mean"]) > 1e-3
            if size == 3:
                incorrect = (np.mean(reference["ce"][:3]) + np.mean(reference["ce"][3:])) / 2
                assert abs(incorrect - reference["mean"]) > 1e-3
                science = result.loss, result.metrics, result.coverage, result.model_state_sha256
                if first is None:
                    first = science
                else:
                    assert science == first

            with torch.random.fork_rng(devices=[]), torch.no_grad():
                last_model = GalaxyGNN().eval()
                last_model.load_state_dict(last_payload["model_state"], strict=True)
                dataset = make_evaluation_dataset(ctx.data)
                graphs = Batch.from_data_list([dataset[index] for index in range(len(dataset))])
                last_reference = independent(last_model(graphs, graphs.metadata).tolist(), forwarded)
            assert last_reference["predictions"] != predicted
            assert abs(last_reference["mean"] - reference["mean"]) > 0.01
            assert result.elapsed_seconds > 0 and result.samples_per_second == 5 / result.elapsed_seconds
            print("EVALUATION_SCIENCE " + json.dumps(dict(
                result=asdict(result), reference=reference, observed_ce=losses,
                last_reference=last_reference, hypothetical_weighted_mean=weighted,
                training_weights=weights, payload_opens=opens, snapshots=reads, deserializations=deserializations,
                forwarded_labels=forwarded, preserved_run_files=len(before),
                preserved_data_files=len(data_before), rng_preserved=True)))
        assert before == inventory(run_root)
        assert data_before == inventory(data_root)
        with lock_run(Path(runs), run_id, repo_root=repo):
            with integrity.writer_lock(cache / "_runs/writer.lock"):
                pass
    with open_evaluation(Path(runs), run_id, repo_root=repo, reference_sha256=digest) as ctx:
        torch.set_num_threads(2)
        try:
            with pytest.raises(ValueError, match="numeric profile"):
                engine.evaluate_test(ctx, batch_size=3)
            assert torch.get_num_threads() == 2
        finally:
            torch.set_num_threads(1)
    print("EVALUATION_REPEATED " + json.dumps(dict(exact=True, both_locks_reacquired=True, configurations=[3, 1, 99, 3])))


@pytest.mark.parametrize("monitoring_inputs,scenario", [("weighted_evaluation", "balanced")], indirect=True)
def test_real_best_weighted_run_against_independent_reference(scenario, training_checkout):
    root, _ = training_checkout
    states = publish(scenario, repo=root, model_state=distinct_state)
    assert not _exact(*states)
    call = ("import sys; sys.path.append(sys.argv.pop(1)); "
            "from test_evaluation_engine import run_science; run_science(*sys.argv[1:])")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-B", "-c", call, str(Path(__file__).parent),
                             str(scenario.runs), scenario.cfg.run_id, scenario.spec.reference_sha256],
                            cwd=root, env=environment, capture_output=True, text=True, timeout=160)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("EVALUATION_SCIENCE ") == 4
    print(result.stdout.strip())


@pytest.fixture
def ready(scenario, monkeypatch):
    publish(scenario)
    monkeypatch.setattr(engine, "collect_runtime_provenance", lambda: scenario.cfg.environment)
    monkeypatch.setattr(GalaxyGNN, "forward", REAL_FORWARD)
    return scenario


@pytest.mark.parametrize(("batch_size", "capacity"), [(True, 1), (0, 1), (1.0, 1), (1, False), (1, -1), (1, 1.5)])
def test_invalid_loader_fields_fail_before_consumption(ready, monkeypatch, batch_size, capacity):
    monkeypatch.setattr(engine, "open_test_pass", lambda *a, **k: pytest.fail("unexpected test pass"))
    with open_run(ready) as ctx:
        with pytest.raises(RuntimeError, match="reopened"):
            engine.evaluate_test(replace(ctx), batch_size=1)
        with pytest.raises((TypeError, ValueError)):
            engine.evaluate_test(ctx, batch_size=batch_size, max_cached_batches=capacity)
    with pytest.raises(RuntimeError, match="closed"):
        engine.evaluate_test(ctx, batch_size=1)
    with pytest.raises(TypeError, match="verified EvaluationContext"):
        engine.evaluate_test(object(), batch_size=1)


@pytest.mark.parametrize("fault", ["shape", "dtype", "id", "labels", "label_order", "nan", "inf", "cross_edge",
                                   "duplicate", "order", "incomplete"])
def test_invalid_delivery_is_rejected(ready, monkeypatch, fault):
    original_next = HeldOutPass.__next__
    accepted = []
    forward_calls = []

    def next_batch(current):
        delivered = original_next(current)
        graphs = delivered.graphs
        if fault == "shape":
            graphs.x = graphs.x[:, :2]
        elif fault == "dtype":
            graphs.x = graphs.x.double()
        elif fault == "id":
            graphs.batch[0] = 99
        elif fault == "labels":
            graphs.y[0] = -1
        elif fault == "label_order":
            graphs.y[0] = 0
        elif fault == "nan":
            graphs.x[0, 0] = float("nan")
        elif fault == "inf":
            graphs.metadata[0, 0] = float("inf")
        elif fault == "cross_edge":
            graphs.edge_index[1, 0] = graphs.ptr[1]
        elif fault == "duplicate":
            object.__setattr__(delivered, "samples", (delivered.samples[0],) * 2)
        elif fault == "order":
            object.__setattr__(delivered, "samples", delivered.samples[::-1])
        else:
            raise StopIteration
        return delivered

    monkeypatch.setattr(HeldOutPass, "__next__", next_batch)
    monkeypatch.setattr(HeldOutPass, "accept", lambda *args: accepted.append(True))
    monkeypatch.setattr(GalaxyGNN, "forward", lambda *args: forward_calls.append(True))
    with pytest.raises(ValueError):
        with open_run(ready) as ctx:
            engine.evaluate_test(ctx, batch_size=2)
    assert accepted == forward_calls == []
    check_locks(ready)


@pytest.mark.parametrize("fault", ["nan", "inf", "shape", "dtype", "loss", "forward", "aggregate", "interrupt", "rng"])
def test_forward_faults_and_primary_exception(ready, monkeypatch, fault):
    original_accept = HeldOutPass.accept
    accepted = []

    def track_accept(current, batch):
        original_accept(current, batch)
        accepted.append(batch)

    def forward(model, graphs, metadata):
        if fault in {"interrupt", "rng"}:
            random.random()
            np.random.random()
            torch.rand(1)
        if fault == "forward":
            raise RuntimeError("original forward error")
        if fault == "interrupt":
            raise KeyboardInterrupt("original interruption")
        logits = REAL_FORWARD(model, graphs, metadata)
        if fault in {"nan", "inf"}:
            logits[0, 0] = float(fault)
        if fault == "shape":
            return logits[:, :9]
        if fault == "dtype":
            return logits.double()
        return logits

    def aggregate(*args):
        raise RuntimeError("aggregation error")

    monkeypatch.setattr(HeldOutPass, "accept", track_accept)
    monkeypatch.setattr(GalaxyGNN, "forward", forward)
    if fault == "loss":
        monkeypatch.setattr(engine, "compute_batch_loss", lambda *a: BatchLoss(
            torch.tensor(float("nan")), BatchLossStats((1.0, 1.0), None)))
    if fault == "aggregate":
        monkeypatch.setattr(engine.LossAggregator, "update", aggregate)
    if fault == "interrupt":
        @contextmanager
        def error_on_exit(*args, **kwargs):
            with open_test_pass(*args, **kwargs) as current:
                try:
                    yield current
                finally:
                    raise RuntimeError("cleanup error")
        monkeypatch.setattr(engine, "open_test_pass", error_on_exit)
    expected = {"interrupt": KeyboardInterrupt, "forward": RuntimeError, "aggregate": RuntimeError}.get(fault, ValueError)
    rng = capture_rng_state()
    with pytest.raises(expected) as caught:
        with open_run(ready) as ctx:
            try:
                engine.evaluate_test(ctx, batch_size=2)
            except expected:
                with pytest.raises(RuntimeError, match="reopened"):
                    engine.evaluate_test(ctx, batch_size=2)
                raise
    if fault == "interrupt":
        assert str(caught.value) == "original interruption"
        assert any("cleanup error" in note for note in caught.value.__notes__)
    assert len(accepted) == int(fault in {"aggregate", "rng"})
    assert _exact(capture_rng_state(), rng)
    check_locks(ready)


@pytest.mark.parametrize("fault", ["weights_before", "weights_during", "buffer", "mode", "gradient",
                                   "numeric", "run", "data_identity", "admin", "batch", "inventory"])
def test_invalid_model_or_provenance_cannot_return_result(ready, monkeypatch, fault):
    forward_calls = []
    modified = None
    originals = None

    def forward(model, graphs, metadata):
        forward_calls.append(True)
        logits = REAL_FORWARD(model, graphs, metadata)
        if fault == "weights_during":
            next(model.parameters()).add_(1)
        elif fault == "buffer":
            model.register_buffer("unexpected", torch.tensor(1.0))
        elif fault == "mode":
            model.train()
        elif fault == "gradient":
            parameter = next(model.parameters())
            parameter.grad = torch.zeros_like(parameter)
        return logits

    monkeypatch.setattr(GalaxyGNN, "forward", forward)
    try:
        with pytest.raises(ValueError):
            with open_run(ready) as ctx:
                if fault == "weights_before":
                    with torch.no_grad():
                        next(ctx.model.parameters()).add_(1)
                elif fault == "numeric":
                    monkeypatch.setattr(engine, "collect_runtime_provenance", lambda: replace(
                        ready.cfg.environment, numeric=replace(ready.cfg.environment.numeric, intraop_threads=2)))
                elif fault == "run":
                    modified = ready.root / "state/HEAD.json"
                elif fault == "data_identity":
                    ctx.data._identity = replace(ctx.data.data_identity, reference_id="unexpected")
                elif fault == "admin":
                    modified = Path(ready.spec.references)
                elif fault == "batch":
                    modified = ready.cache / "test/batch_00000.pt"
                elif fault == "inventory":
                    modified = ready.cache / "train/batch_00000.pt"
                if modified is not None:
                    originals = modified.read_bytes()
                    modified.write_bytes(bytes([originals[0] ^ 1]) + originals[1:])
                engine.evaluate_test(ctx, batch_size=2)
    finally:
        if modified is not None and originals is not None:
            modified.write_bytes(originals)
    if fault in {"weights_before", "numeric", "batch", "data_identity"}:
        assert forward_calls == []
    else:
        assert forward_calls
    check_locks(ready)


def test_validation_public_api_remains_validation_only(ready, monkeypatch):
    with open_run(ready) as ctx:
        monkeypatch.setattr(engine, "open_test_pass", lambda *a, **k: pytest.fail("trainer entered test pass"))
        with pytest.raises(TypeError, match="split"):
            evaluate_split(ctx.model, ctx.data, engine.LossSpec(), torch.device("cpu"), split="test")
