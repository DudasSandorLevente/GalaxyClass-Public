import copy
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from source import TrainingEngine as engine
from source.CachedGalaxyDataset import CacheStats
from source.TrainingLoaders import EpochPass


class SyntheticLoader:
    """Expose the real EpochPass over in-memory PyG batches."""

    def __init__(self, sizes=(2, 1), *, missing=0, failures=None):
        self.events = []
        self.failures = failures or {}
        self.open = False
        self.batches = []
        offset = 0
        for size in sizes:
            positions = torch.arange(offset, offset + size)
            graphs = Batch.from_data_list([
                Data(x=torch.ones(2, 3), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     metadata=torch.tensor([[1.0, i / 2, -0.5, 0.25]]),
                     y=torch.tensor([i % 2]))
                for i in positions.tolist()
            ])
            self.batches.append((graphs, positions, positions + 20))
            offset += size
        self.indices = tuple(range(20, 20 + offset + missing))
        self.cache_stats = CacheStats(4, 2, 2, 0)

    def event(self, name):
        self.events.append(name)
        if name in self.failures:
            raise self.failures[name]

    @contextmanager
    def train_epoch(self, epoch):
        self.event(("open", epoch))
        self.open = True

        def batches():
            for batch in self.batches:
                self.event("next")
                hits, misses, loads, failed = self.cache_stats
                self.cache_stats = CacheStats(hits + 1, misses + 1, loads + 1, failed)
                yield batch
            self.event("exhausted")

        loader = self

        class ObservedPass(EpochPass):
            def accept(self, delivered):
                loader.event("accept")
                super().accept(delivered)

            def finish(self):
                loader.event("finish")
                return super().finish()

        self.current = ObservedPass(SimpleNamespace(_require_active=lambda: None),
                                    "train", self, self.indices, batches())
        try:
            yield self.current
        finally:
            self.current._close()
            self.open = False
            self.event("close")


class Classifier(nn.Module):
    def __init__(self, loader):
        super().__init__()
        self.loader = loader
        self.weight = nn.Parameter(torch.arange(40, dtype=torch.float32).reshape(4, 10) / 100)

    def forward(self, graphs, metadata):
        assert self.training and graphs.metadata is metadata
        self.loader.event("forward")
        logits = metadata @ self.weight
        logits.register_hook(lambda _: self.loader.event("backward"))
        return logits


def setup(loader):
    model = Classifier(loader)
    model.eval()
    return model, engine.make_adam(model, engine.AdamConfig(lr=0.01))


def run(loader, model, optimizer, **overrides):
    options = dict(loss_spec=engine.LossSpec(), device=torch.device("cpu"), epoch=3, global_step=7)
    return engine.train_epoch(model, loader, optimizer, **(options | overrides))


def observe(monkeypatch, owner, attribute, loader, event):
    original = getattr(owner, attribute)

    def observed(*args, **kwargs):
        loader.event(event)
        if event == "zero":
            assert kwargs == {"set_to_none": True}
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, attribute, observed)


@pytest.mark.parametrize(("weights", "limit"), [(None, None), (tuple(range(1, 11)), 0.2)])
def test_train_epoch_matches_manual_adam(monkeypatch, weights, limit):
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    initial = model.weight.detach().clone()
    reference = nn.Parameter(initial.clone())
    reference_optimizer = torch.optim.Adam([reference], lr=0.01)
    weight_tensor = None if weights is None else torch.tensor(weights, dtype=torch.float32)
    matrix = [[0] * 10 for _ in range(10)]
    norms, losses, weighted, counts = [], [], [], []
    for graphs, _, _ in loader.batches:
        reference_optimizer.zero_grad(set_to_none=True)
        logits = graphs.metadata @ reference
        labels = graphs.y
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        losses.extend(per_sample.detach().tolist())
        if weights is not None:
            counts.extend(weight_tensor[labels].tolist())
            weighted.extend((per_sample.detach() * weight_tensor[labels]).tolist())
        for label, prediction in zip(labels.tolist(), logits.argmax(dim=1).tolist(), strict=True):
            matrix[label][prediction] += 1
        F.cross_entropy(logits, labels, weight=weight_tensor).backward()
        norms.append(reference.grad.double().norm().item())
        if limit is not None:
            nn.utils.clip_grad_norm_([reference], limit)
        reference_optimizer.step()

    for owner, attr, event in [
        (optimizer, "zero_grad", "zero"), (engine, "compute_batch_loss", "loss"),
        (engine, "prepare_gradients", "gradients"), (optimizer, "step", "step"),
        (engine, "validate_optimizer_step", "post-step"), (engine.LossAggregator, "update", "aggregate-loss"),
        (engine.ClassificationAggregator, "update_predictions", "aggregate-metrics"),
    ]:
        observe(monkeypatch, owner, attr, loader, event)
    result = run(loader, model, optimizer, loss_spec=engine.LossSpec(weights), max_grad_norm=limit)
    batch_events = ["next", "zero", "forward", "loss", "backward", "gradients", "step",
                    "post-step", "accept", "aggregate-loss", "aggregate-metrics"]
    assert loader.events == [("open", 3)] + 2 * batch_events + ["exhausted", "finish", "close"]
    assert not loader.open and model.training
    assert (result.epoch, result.initial_global_step, result.next_global_step, result.optimizer_steps) == (3, 7, 9, 2)
    assert (result.grad_norm_last, result.grad_norm_mean, result.grad_norm_max) == pytest.approx(
        (norms[-1], math.fsum(norms) / 2, max(norms)), rel=1e-5
    )
    if limit is not None:
        assert all(norm > limit for norm in norms)
    split = result.train
    assert split.split == "train" and split.coverage == (3, 3, 3, 3, 2, 0, True)
    assert (split.accepted_samples, split.accepted_batches) == (3, 2)
    assert split.cache_activity.counts == CacheStats(2, 2, 2, 0)
    assert split.cache_activity.hit_rate == 0.5
    assert split.loss.cross_entropy.numerator == pytest.approx(sum(losses))
    assert split.loss.cross_entropy.denominator == 3
    if weights is None:
        assert split.loss.weighted_objective is None
    else:
        assert split.loss.weighted_objective.numerator == pytest.approx(sum(weighted))
        assert split.loss.weighted_objective.denominator == sum(counts)
    assert split.metrics.confusion_matrix == tuple(tuple(row) for row in matrix)
    assert split.metrics.accuracy.value == sum(matrix[i][i] for i in range(10)) / 3

    assert not torch.equal(model.weight, initial)
    assert model.weight[0, 0].item() == pytest.approx(reference[0, 0].item(), abs=1e-7)
    torch.testing.assert_close(model.weight, reference, rtol=1e-5, atol=1e-7)
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(optimizer.state[model.weight][key], reference_optimizer.state[reference][key],
                                   rtol=2e-5, atol=1e-7)
    assert optimizer.state[model.weight]["step"].item() == 2

    snapshot = copy.deepcopy(result)
    with pytest.raises(FrozenInstanceError):
        result.epoch = 9
    with pytest.raises(FrozenInstanceError):
        split.metrics.confusion_matrix = ()
    with torch.no_grad():
        model.weight.zero_()
        optimizer.state[model.weight]["exp_avg"].zero_()
        loader.batches[0][0].y.fill_(9)
    loader.cache_stats = CacheStats(0, 0, 0, 0)
    assert result == snapshot


@pytest.mark.parametrize(("options", "error", "match"), [
    ({"epoch": -1}, ValueError, "epoch"), ({"epoch": True}, TypeError, "epoch"),
    ({"epoch": 1.0}, TypeError, "epoch"), ({"global_step": False}, TypeError, "global_step"),
    ({"global_step": -1}, ValueError, "global_step"), ({"global_step": "8"}, TypeError, "global_step"),
    ({"device": torch.device("meta")}, ValueError, "CPU"), ({"device": "cpu"}, ValueError, "CPU"),
    ({"max_grad_norm": float("nan")}, ValueError, "max_grad_norm"),
    ({"max_grad_norm": True}, ValueError, "max_grad_norm"),
    ({"max_grad_norm": 0}, ValueError, "max_grad_norm"),
    ({"loss_spec": object()}, TypeError, "LossSpec"),
])
def test_bad_configuration_does_not_open_pass(options, error, match):
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    with pytest.raises(error, match=match):
        run(loader, model, optimizer, **options)
    assert loader.events == [] and not model.training and not optimizer.state


@pytest.mark.parametrize("problem", ["foreign", "lr", "float32"])
def test_bad_model_or_optimizer_does_not_open_pass(problem):
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    if problem == "foreign":
        optimizer.param_groups[0]["params"].append(nn.Parameter(torch.ones(1)))
    elif problem == "lr":
        optimizer.param_groups[0]["lr"] = float("nan")
    else:
        model.double()
    with pytest.raises(ValueError, match=problem):
        run(loader, model, optimizer)
    assert loader.events == [] and not optimizer.state


@pytest.mark.parametrize(("field", "value", "match"), [
    ("x", torch.ones(4, 2), "x shape"),
    ("x", torch.ones(4, 3, dtype=torch.float64), "x must"),
    ("x", torch.full((4, 3), float("inf")), "x must be finite"),
    ("x", torch.zeros(4, 3, device="meta"), "x must"),
    ("x", torch.zeros(0, 3), "positive node"),
    ("metadata", torch.ones(2, 3), "metadata shape"),
    ("metadata", torch.full((2, 4), float("nan")), "metadata must be finite"),
    ("metadata", torch.ones(2, 4, dtype=torch.long), "metadata must"),
    ("edge_index", torch.zeros(3, 2, dtype=torch.long), "edge_index shape"),
    ("edge_index", torch.zeros(2, 1), "edge_index must"),
    ("edge_index", torch.tensor([[0], [4]]), "Invalid node index"),
    ("edge_index", torch.tensor([[0], [2]]), "connects different graphs"),
    ("batch", torch.tensor([0, 0, 2, 2]), "Invalid graph ID"),
    ("batch", torch.tensor([0, 0, 0, 0]), "must own"),
    ("batch", torch.zeros(4), "batch must"),
    ("batch", torch.zeros(3, dtype=torch.long), "batch shape"),
    ("y", torch.tensor([0, 10]), "y must be in"),
    ("y", torch.tensor([0]), "y shape"),
    ("y", torch.zeros(2), "y must"),
    ("_num_graphs", 1, "match the delivered sample count"),
    ("_num_graphs", 0, "Graph count must be positive"),
])
def test_bad_batch_is_rejected_before_forward(field, value, match):
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    setattr(loader.batches[0][0], field, value)
    initial = model.weight.detach().clone()
    with pytest.raises(ValueError, match=match):
        run(loader, model, optimizer)
    assert loader.events == [("open", 3), "next", "close"]
    assert not loader.open and not optimizer.state
    assert loader.current.coverage.accepted_samples == 0
    assert torch.equal(model.weight, initial)


@pytest.mark.parametrize(("mode", "match"), [
    ("shape", "Logits must have shape"), ("nan", "Logits must be finite"),
    ("loss", "Cross entropy must be finite"), ("missing_grad", "missing gradient"),
    ("nan_grad", "non-finite gradient"), ("post_step", "After optimizer step"),
])
def test_invalid_numerical_phase_aborts_without_accept(monkeypatch, mode, match):
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    forward = model.forward
    step = optimizer.step

    def broken_forward(graphs, metadata):
        logits = forward(graphs, metadata)
        if mode == "shape":
            return logits[:, :-1]
        if mode == "nan":
            return logits * float("nan")
        if mode == "loss":
            maximum = torch.finfo(torch.float32).max
            logits = torch.full_like(logits, -maximum)
            logits[:, 9] = maximum
            return logits
        if mode == "missing_grad":
            return logits.detach().requires_grad_()
        if mode == "nan_grad":
            logits.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        return logits

    def corrupting_step():
        step()
        optimizer.state[model.weight]["exp_avg"].fill_(float("inf"))

    monkeypatch.setattr(model, "forward", broken_forward)
    if mode == "post_step":
        monkeypatch.setattr(optimizer, "step", corrupting_step)
    with pytest.raises(ValueError, match=match):
        run(loader, model, optimizer)
    assert loader.events.count("next") == 1
    assert loader.events[-1] == "close" and not loader.open
    assert "accept" not in loader.events and "finish" not in loader.events
    assert not loader.current.coverage.complete
    assert bool(optimizer.state) == (mode == "post_step")


@pytest.mark.parametrize("phase", ["next", "forward", "backward", "step", "post-step", "accept", "finish"])
def test_interruption_aborts_and_preserves_original_exception(monkeypatch, phase):
    interrupt = KeyboardInterrupt(phase)
    loader = SyntheticLoader(failures={phase: interrupt})
    model, optimizer = setup(loader)
    observe(monkeypatch, optimizer, "step", loader, "step")
    observe(monkeypatch, engine, "validate_optimizer_step", loader, "post-step")
    with pytest.raises(KeyboardInterrupt) as caught:
        run(loader, model, optimizer)
    assert caught.value is interrupt and loader.events[-2:] == [phase, "close"]
    assert not loader.open and not loader.current.coverage.complete
    assert loader.events.count("next") == (2 if phase == "finish" else 1)
    assert loader.current.coverage.accepted_batches == (2 if phase == "finish" else 0)


@pytest.mark.parametrize("phase", ["step", "accept", "finish"])
def test_failure_after_weight_mutation_does_not_roll_back(monkeypatch, phase):
    failure = RuntimeError(phase)
    loader = SyntheticLoader(failures={phase: failure, "close": RuntimeError("cleanup")})
    model, optimizer = setup(loader)
    initial = model.weight.detach().clone()
    step = optimizer.step

    def observed_step():
        step()
        loader.event("step")

    monkeypatch.setattr(optimizer, "step", observed_step)
    with pytest.raises(RuntimeError) as caught:
        run(loader, model, optimizer)
    assert caught.value is failure
    assert any("cleanup" in note for note in failure.__notes__)
    assert not torch.equal(initial, model.weight)
    assert loader.events[-2:] == [phase, "close"]
    assert not loader.open and not loader.current.coverage.complete


@pytest.mark.parametrize(("sizes", "missing", "match"), [
    ((), 0, "empty train epoch"), ((2,), 1, "Incomplete train pass"),
])
def test_empty_or_incomplete_epoch(sizes, missing, match):
    loader = SyntheticLoader(sizes, missing=missing)
    model, optimizer = setup(loader)
    with pytest.raises(ValueError, match=match):
        run(loader, model, optimizer)
    assert loader.events[-3:] == ["exhausted", "finish", "close"]
    assert not loader.open


def test_inconsistent_finish_counts_are_rejected(monkeypatch):
    finish = EpochPass.finish
    monkeypatch.setattr(EpochPass, "finish", lambda current: finish(current)._replace(accepted_batches=1))
    loader = SyntheticLoader()
    model, optimizer = setup(loader)
    with pytest.raises(ValueError, match="Inconsistent train epoch coverage"):
        run(loader, model, optimizer)
    assert not loader.open


def test_predictions_use_forward_values_even_when_logits_alias_weights():
    loader = SyntheticLoader((1,))
    model = nn.Module()
    model.register_parameter("logits", nn.Parameter(torch.tensor([[0.0, 0.1] + [-1.0] * 8])))
    model.forward = lambda graphs, metadata: model.logits
    optimizer = engine.make_adam(model, engine.AdamConfig(lr=0.5))
    result = run(loader, model, optimizer)
    assert model.logits.argmax(dim=1).item() == 0
    assert result.train.metrics.confusion_matrix[0][1] == 1
