import copy
from dataclasses import FrozenInstanceError, fields
import random

import numpy as np
import pytest
import torch

from source import TrainingEngine as engine
from test_training_engine_train import SyntheticLoader, run, setup
from test_training_engine_validation import ValidationLoader, ValidationModel


def sized(loader, split):
    loader._loaders = {split: loader.batches}
    return loader


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state(), torch.get_num_threads()


def assert_rng(before):
    python, numpy, torch_cpu, threads = rng_snapshot()
    assert python == before[0] and torch.equal(torch_cpu, before[2]) and threads == before[3]
    assert numpy[0] == before[1][0] and numpy[2:] == before[1][2:]
    np.testing.assert_array_equal(numpy[1], before[1][1])


@pytest.mark.parametrize("weighted", [False, True])
def test_train_observer_exact_and_no_effect(monkeypatch, weighted):
    config = engine.LossSpec(tuple(range(1, 11)) if weighted else None)
    reference = sized(SyntheticLoader(), "train")
    instrumented = sized(SyntheticLoader(), "train")
    model_a, opt_a = setup(reference)
    model_b, opt_b = setup(instrumented)
    torch.testing.assert_close(model_a.state_dict(), model_b.state_dict(), rtol=0, atol=0)
    expected_events = []
    actual_events = []
    ordering = [[], []]
    for index, (model, optimizer) in enumerate(((model_a, opt_a), (model_b, opt_b))):
        optimizer.param_groups[0]["lr"] = 0.02
        model.register_forward_pre_hook(lambda module, args, index=index: ordering[index].append(args[0].y.tolist()))

    before = rng_snapshot()
    baseline = run(reference, model_a, opt_a, loss_spec=config, max_grad_norm=0.1)
    assert_rng(before)
    original_prepare = engine.prepare_gradients

    def prepare(*args, **kwargs):
        norm = original_prepare(*args, **kwargs)
        expected_events.append(norm)
        return norm

    monkeypatch.setattr(engine, "prepare_gradients", prepare)

    def observer(event):
        assert instrumented.events[-1] == "accept"
        assert opt_b.state[model_b.weight]["step"].item() == event.batch_index
        actual_events.append(event)

    result = run(instrumented, model_b, opt_b, loss_spec=config, max_grad_norm=0.1, observer=observer)
    assert result == baseline and ordering[0] == ordering[1]
    assert_rng(before)
    torch.testing.assert_close(model_a.state_dict(), model_b.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(model_a.weight.grad, model_b.weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(opt_a.state_dict(), opt_b.state_dict(), rtol=0, atol=0)
    assert [event.batch_samples for event in actual_events] == [2, 1]
    assert [event.global_step for event in actual_events] == [8, 9]
    assert [event.grad_norm_pre_clip for event in actual_events] == expected_events
    assert all(norm > 0.1 for norm in expected_events)
    for i, event in enumerate(actual_events, 1):
        assert (event.split, event.epoch, event.batch_index, event.expected_batches) == ("train", 3, i, 2)
        assert event.learning_rates == (0.02,)
        assert (event.coverage.accepted_samples, event.coverage.expected_samples) == ((2, 3)[i - 1], 3)
        assert event.coverage.accepted_batches == i
        assert all(not isinstance(getattr(event, field.name), torch.Tensor) for field in fields(event))
        with pytest.raises(FrozenInstanceError):
            event.batch_index = 9
        if weighted:
            assert event.weighted_objective == event.objective
        else:
            assert event.weighted_objective is None
            assert event.cross_entropy == pytest.approx(event.objective)
    assert sum(event.cross_entropy * event.batch_samples for event in actual_events) == pytest.approx(
        result.train.loss.cross_entropy.numerator
    )


def test_optimizer_group_rates_capture_pre_step_values():
    loader = sized(SyntheticLoader((1, 1)), "train")
    model, _ = setup(loader)
    model.register_parameter("extra", torch.nn.Parameter(torch.zeros(10)))
    original = model.forward
    model.forward = lambda graphs, metadata: original(graphs, metadata) + model.extra
    optimizer = torch.optim.Adam([
        {"params": [model.weight], "lr": 0.02}, {"params": [model.extra], "lr": 0.003},
    ])
    observer = []

    def change_after_step(optimizer, *args):
        optimizer.param_groups[0]["lr"] = 0.01

    with optimizer.register_step_post_hook(change_after_step):
        run(loader, model, optimizer, observer=observer.append)
    assert [event.learning_rates for event in observer] == [(0.02, 0.003), (0.01, 0.003)]


def test_validation_observer_no_optimizer_or_epoch():
    loader = sized(ValidationLoader(), "validation")
    model = ValidationModel(loader)
    initial = copy.deepcopy(model.state_dict())
    events = []
    result = engine.evaluate_split(model, loader, engine.LossSpec(), torch.device("cpu"), observer=events.append)
    assert result.accepted_batches == 2 and result.accepted_samples == 3
    assert [(event.batch_index, event.batch_samples) for event in events] == [(1, 2), (2, 1)]
    assert all((event.split, event.epoch, event.global_step, event.grad_norm_pre_clip,
                event.learning_rates) == ("validation", None, None, None, ()) for event in events)
    torch.testing.assert_close(initial, model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("phase", ["accept", "forward", "step"])
def test_failed_batch_never_observed(phase):
    failure = RuntimeError(phase)
    loader = sized(SyntheticLoader(failures={phase: failure}), "train")
    model, optimizer = setup(loader)
    if phase == "step":
        optimizer.register_step_pre_hook(lambda *_: loader.event("step"))
    events = []
    with pytest.raises(RuntimeError) as caught:
        run(loader, model, optimizer, observer=events.append)
    assert caught.value is failure
    assert not events and loader.events.count("next") == 1 and not loader.open


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_observer_failure_propagates_after_step_and_accept(error_type):
    failure = error_type("observer")
    loader = sized(SyntheticLoader(), "train")
    model, optimizer = setup(loader)

    def observer(event):
        assert event.global_step == 8
        raise failure

    with pytest.raises(error_type) as caught:
        run(loader, model, optimizer, observer=observer)
    assert caught.value is failure and not loader.open
    assert loader.current.coverage.accepted_batches == 1
    assert optimizer.state[model.weight]["step"].item() == 1
    assert loader.events.count("next") == 1


def test_noncallable_observer_fails_before_batch():
    loader = sized(SyntheticLoader(), "train")
    model, optimizer = setup(loader)
    with pytest.raises(TypeError, match="callable"):
        run(loader, model, optimizer, observer=True)
    assert not loader.events and not optimizer.state
