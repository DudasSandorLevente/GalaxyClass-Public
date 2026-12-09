from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from source import TrainingEngine as engine
from source.CachedGalaxyDataset import CacheStats
from source.TrainingLoaders import EpochPass
from test_training_engine_train import SyntheticLoader, observe


class ValidationLoader:
    def __init__(self, sizes=(2, 1), *, missing=0, failures=None):
        self.batches = SyntheticLoader(sizes).batches
        self.indices = tuple(range(20, 20 + sum(sizes) + missing))
        self.cache_stats = CacheStats(2, 3, 3, 0)
        self.events = []
        self.failures = failures or {}
        self.open = False

    def event(self, name):
        assert not torch.is_grad_enabled()
        self.events.append(name)
        if name in self.failures:
            raise self.failures[name]

    def __getattr__(self, name):
        if name == "train_epoch" or "test" in name:
            pytest.fail(f"Unexpected access to {name}")
        raise AttributeError(name)

    @contextmanager
    def validation_epoch(self):
        self.event("open")
        loader = self

        def batches():
            for graphs, positions, indices in self.batches:
                self.event("next")
                hits, misses, loads, failed = self.cache_stats
                self.cache_stats = CacheStats(hits + 1, misses + 1, loads + 1, failed)
                yield graphs, positions, indices
            self.event("exhausted")

        class ObservedPass(EpochPass):
            def accept(self, delivered):
                loader.event("accept")
                super().accept(delivered)

            def finish(self):
                loader.event("finish")
                return super().finish()

        self.current = ObservedPass(SimpleNamespace(_require_active=lambda: None),
                                    "validation", self, self.indices, batches())
        self.open = True
        try:
            yield self.current
        finally:
            self.current._close()
            self.open = False
            self.event("close")


class ValidationModel(nn.Module):
    def __init__(self, loader):
        super().__init__()
        self.loader = loader
        self.weight = nn.Parameter(torch.arange(40, dtype=torch.float32).reshape(4, 10) / 100)
        self.register_buffer("offset", torch.tensor(0.125))
        self.register_buffer("scratch", torch.tensor(2), persistent=False)

    def forward(self, graphs, metadata):
        assert not self.training and not torch.is_grad_enabled()
        assert graphs.metadata is metadata
        self.loader.event("forward")
        logits = self.logits(metadata)
        assert not logits.requires_grad and logits.grad_fn is None
        return logits

    def logits(self, metadata):
        return metadata @ self.weight + self.offset + self.scratch


def evaluate(model, loader, weights=None):
    return engine.evaluate_split(model, loader, engine.LossSpec(weights), torch.device("cpu"))


@pytest.mark.parametrize(("weights", "grad_enabled"), [(None, True), (tuple(range(1, 11)), False)])
def test_validation_matches_reference_and_preserves_state(monkeypatch, weights, grad_enabled):
    loader = ValidationLoader()
    model = ValidationModel(loader)
    model.weight.grad = torch.full_like(model.weight, 0.25)
    original_grad = model.weight.grad
    before_grad = original_grad.clone()
    before = {name: tensor.detach().clone()
              for name, tensor in (*model.named_parameters(), *model.named_buffers())}
    assert "scratch" not in model.state_dict()

    with torch.no_grad():
        labels = torch.cat([graphs.y for graphs, _, _ in loader.batches])
        logits = model.logits(torch.cat([graphs.metadata for graphs, _, _ in loader.batches]))
        ce = F.cross_entropy(logits, labels, reduction="none")
        matrix = torch.zeros(10, 10, dtype=torch.long)
        for label, prediction in zip(labels.tolist(), logits.argmax(dim=1).tolist(), strict=True):
            matrix[label, prediction] += 1
        if weights is not None:
            weight_tensor = torch.tensor(weights, dtype=torch.float32)
            weighted_reference = F.cross_entropy(logits, labels, weight=weight_tensor)
            weight_total = weight_tensor[labels].sum().item()

    for owner, attr, event in [
        (engine, "_check_delivered_batch", "check"), (engine, "compute_batch_loss", "loss"),
        (engine.LossAggregator, "update", "aggregate-loss"),
        (engine.ClassificationAggregator, "update_predictions", "aggregate-metrics"),
    ]:
        observe(monkeypatch, owner, attr, loader, event)
    with torch.set_grad_enabled(grad_enabled):
        result = evaluate(model, loader, weights)
        assert torch.is_grad_enabled() is grad_enabled

    batch_events = ["next", "check", "forward", "loss", "accept", "aggregate-loss", "aggregate-metrics"]
    assert loader.events == ["open"] + 2 * batch_events + ["exhausted", "finish", "close"]
    assert not loader.open and not model.training
    assert result.split == "validation" and result.coverage == (3, 3, 3, 3, 2, 0, True)
    assert (result.accepted_samples, result.accepted_batches) == (3, 2)
    assert result.cache_activity.counts == CacheStats(2, 2, 2, 0)
    assert result.cache_activity.hit_rate == 0.5
    assert result.loss.cross_entropy.numerator == pytest.approx(ce.double().sum().item())
    assert result.loss.cross_entropy.denominator == 3
    assert result.loss.cross_entropy.value == pytest.approx(ce.mean().item())
    if weights is None:
        assert result.loss.weighted_objective is None
    else:
        weighted = result.loss.weighted_objective
        assert weighted.denominator == weight_total
        assert weighted.numerator == pytest.approx(weighted_reference.item() * weight_total)
        assert weighted.value == pytest.approx(weighted_reference.item())

    metrics = result.metrics
    assert metrics.confusion_matrix == tuple(map(tuple, matrix.tolist()))
    tp = matrix.diagonal().double()
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    assert metrics.accuracy.value == pytest.approx((tp.sum() / matrix.sum()).item())
    assert metrics.accuracy.valid
    assert metrics.macro_f1.value == pytest.approx(torch.nan_to_num(2 * tp / (support + predicted)).mean().item())
    assert metrics.macro_f1.valid
    assert metrics.balanced_accuracy.value == pytest.approx((tp[support > 0] / support[support > 0]).mean().item())
    assert metrics.balanced_accuracy.valid
    for i, item in enumerate(metrics.per_class):
        assert item.support == support[i]
        for metric, numerator, denominator in (
            (item.precision, tp[i], predicted[i]),
            (item.recall, tp[i], support[i]),
            (item.f1, 2 * tp[i], predicted[i] + support[i]),
        ):
            assert metric.valid == bool(denominator)
            assert metric.value == (numerator.item() / denominator.item() if denominator else 0)

    loader.cache_stats = result.cache_activity.initial
    assert evaluate(model, loader, weights) == result
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        assert torch.equal(tensor, before[name])
    assert model.weight.grad is original_grad and torch.equal(model.weight.grad, before_grad)
    assert not model.training
    with pytest.raises(FrozenInstanceError):
        result.split = "train"
    with pytest.raises(TypeError):
        result.metrics.confusion_matrix[0][0] = 4


@pytest.mark.parametrize(("problem", "match"), [
    ("device", "CPU"), ("loss_spec", "LossSpec"),
    ("dtype", "parameter weight must be CPU float32"), ("parameter", "parameter weight must be dense and finite"),
    ("buffer", "buffer offset must be finite"), ("nonpersistent", "buffer scratch must be finite"),
])
def test_invalid_configuration_prevents_pass(problem, match):
    loader = ValidationLoader()
    model = ValidationModel(loader)
    device, spec = torch.device("cpu"), engine.LossSpec()
    if problem == "device":
        device = torch.device("meta")
    elif problem == "loss_spec":
        spec = object()
    elif problem == "dtype":
        model.double()
    elif problem == "parameter":
        with torch.no_grad():
            model.weight.fill_(float("nan"))
    elif problem == "buffer":
        model.offset.fill_(float("inf"))
    else:
        model.scratch = torch.tensor(float("nan"))
    with pytest.raises((ValueError, TypeError), match=match):
        engine.evaluate_split(model, loader, spec, device)
    assert not loader.events and not loader.open


@pytest.mark.parametrize(("field", "value", "match"), [
    ("x", torch.ones(4, 2), "x shape"),
    ("metadata", torch.ones(2, 4, dtype=torch.long), "metadata must"),
    ("metadata", torch.full((2, 4), float("inf")), "metadata must be finite"),
    ("y", torch.tensor([0, 10]), "y must be in"),
    ("batch", torch.tensor([0, 0, 2, 2]), "Invalid graph ID"),
])
def test_invalid_batch_closes_without_forward(field, value, match):
    loader = ValidationLoader()
    model = ValidationModel(loader)
    setattr(loader.batches[0][0], field, value)
    with pytest.raises(ValueError, match=match):
        evaluate(model, loader)
    assert loader.events == ["open", "next", "close"]
    assert not loader.open and not loader.current.coverage.complete


@pytest.mark.parametrize(("problem", "match"), [
    ("shape", "Logits must have shape"), ("dtype", "Logits must be a CPU float32 tensor"),
    ("device", "Logits must be a CPU float32 tensor"), ("nan", "Logits must be finite"),
    ("loss", "Cross entropy must be finite"),
])
def test_invalid_logits_or_loss_close_without_accept(monkeypatch, problem, match):
    loader = ValidationLoader()
    model = ValidationModel(loader)
    forward = model.forward

    def invalid_forward(graphs, metadata):
        logits = forward(graphs, metadata)
        if problem == "shape":
            return logits[:, :9]
        if problem == "dtype":
            return logits.double()
        if problem == "device":
            return logits.to("meta")
        if problem == "nan":
            return logits * float("nan")
        maximum = torch.finfo(torch.float32).max
        logits.fill_(-maximum)
        logits[:, 9] = maximum
        return logits

    monkeypatch.setattr(model, "forward", invalid_forward)
    with pytest.raises(ValueError, match=match):
        evaluate(model, loader)
    assert loader.events == ["open", "next", "forward", "close"]
    assert not loader.open and loader.current.coverage.accepted_samples == 0


@pytest.mark.parametrize(("mutation", "match"), [
    ("weight", "parameter weight changed"), ("offset", "buffer offset changed"),
    ("scratch", "buffer scratch changed"), ("shape", "buffer scratch changed"),
    ("dtype", "buffer scratch changed"), ("device", "buffer scratch changed"),
    ("name", "names changed"),
])
def test_forward_mutation_prevents_result(monkeypatch, mutation, match):
    loader = ValidationLoader()
    model = ValidationModel(loader)
    forward = model.forward

    def mutating_forward(graphs, metadata):
        logits = forward(graphs, metadata)
        if mutation in ("weight", "offset", "scratch"):
            getattr(model, mutation).add_(1)
        elif mutation == "shape":
            model.scratch = model.scratch.reshape(1)
        elif mutation == "dtype":
            model.scratch = model.scratch.to(torch.int32)
        elif mutation == "device":
            if graphs.num_graphs == 1:
                model.scratch = model.scratch.to("meta")
        else:
            model.register_buffer("added", torch.zeros(1))
        return logits

    monkeypatch.setattr(model, "forward", mutating_forward)
    with pytest.raises(ValueError, match=match):
        evaluate(model, loader)
    assert loader.events[-3:] == ["exhausted", "finish", "close"]
    assert not loader.open
    if mutation == "scratch":
        assert model.scratch.item() == 4


@pytest.mark.parametrize("phase", ["next", "forward", "accept", "finish"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_primary_failure_survives_cleanup_and_restores_grad_state(phase, error_type):
    original = error_type(phase)
    loader = ValidationLoader(failures={phase: original, "close": RuntimeError("cleanup failed")})
    model = ValidationModel(loader)
    with torch.enable_grad(), pytest.raises(error_type) as caught:
        try:
            evaluate(model, loader)
        finally:
            assert torch.is_grad_enabled()
    assert caught.value is original
    assert any("cleanup failed" in note for note in original.__notes__)
    assert loader.events[-2:] == [phase, "close"]
    assert loader.events.count("next") == (2 if phase == "finish" else 1)
    assert not loader.open and not loader.current.coverage.complete
    assert loader.current.coverage.accepted_batches == (2 if phase == "finish" else 0)


@pytest.mark.parametrize(("sizes", "missing", "match"), [
    ((), 0, "empty validation epoch"), ((2,), 1, "Incomplete validation pass"),
])
def test_empty_or_incomplete_validation(sizes, missing, match):
    loader = ValidationLoader(sizes, missing=missing)
    model = ValidationModel(loader)
    with pytest.raises(ValueError, match=match):
        evaluate(model, loader)
    assert not loader.open
    assert loader.events[-3:] == ["exhausted", "finish", "close"]


def test_inconsistent_validation_counts_are_rejected(monkeypatch):
    finish = EpochPass.finish
    monkeypatch.setattr(EpochPass, "finish", lambda current: finish(current)._replace(accepted_samples=2))
    loader = ValidationLoader()
    with pytest.raises(ValueError, match="Inconsistent validation epoch coverage"):
        evaluate(ValidationModel(loader), loader)
    assert not loader.open
