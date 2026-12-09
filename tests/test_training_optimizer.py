import copy
from dataclasses import FrozenInstanceError
from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch import nn

from source.TrainingEngine import (
    AdamConfig,
    compute_batch_loss,
    make_adam,
    prepare_gradients,
    validate_optimizer_parameters,
    validate_optimizer_step,
)


def model_and_optimizer():
    model = nn.ParameterDict({
        "first": nn.Parameter(torch.zeros(1)),
        "second": nn.Parameter(torch.zeros(1)),
    })
    return model, make_adam(model, AdamConfig(lr=0.01))


def test_adam_configuration_and_frozen_parameters():
    model, _ = model_and_optimizer()
    model.second.requires_grad_(False)
    config = AdamConfig(lr=0.02, eps=1e-7, weight_decay=0.1, betas=(0, 0.95))
    with pytest.raises(FrozenInstanceError):
        config.lr = 1.0
    with pytest.raises(TypeError):
        AdamConfig()
    optimizer = make_adam(model, config)
    assert isinstance(optimizer, torch.optim.Adam)
    group = optimizer.param_groups[0]
    assert len(group["params"]) == 1 and group["params"][0] is model.first
    assert {key: group[key] for key in ("lr", "eps", "weight_decay", "betas")} == vars(config)
    validate_optimizer_parameters(model, optimizer)
    model.first.requires_grad_(False)
    with pytest.raises(ValueError, match="at least one trainable"):
        make_adam(model, config)


@pytest.mark.parametrize("value", [True, "1", None, float("nan"), float("inf"), -0.1])
@pytest.mark.parametrize("field", ["lr", "eps", "weight_decay"])
def test_invalid_adam_scalar(field, value):
    with pytest.raises(ValueError, match=field):
        AdamConfig(**({"lr": 0.01} | {field: value}))


@pytest.mark.parametrize("field", ["lr", "eps"])
def test_zero_positive_adam_scalar(field):
    with pytest.raises(ValueError, match=field):
        AdamConfig(**({"lr": 0.01} | {field: 0}))


@pytest.mark.parametrize("betas", [
    (), (0.9,), (0.1, 0.2, 0.3), [0.9, 0.99], (True, 0.9), (0.9, "0.99"),
    (1, 0.9), (0.9, -0.1), (float("nan"), 0.9), (0.9, float("inf")),
])
def test_invalid_adam_betas(betas):
    with pytest.raises(ValueError, match="betas"):
        AdamConfig(lr=0.01, betas=betas)


@pytest.mark.parametrize("problem", ["missing", "foreign", "duplicate", "frozen"])
def test_optimizer_parameter_membership(problem):
    model, optimizer = model_and_optimizer()
    params = optimizer.param_groups[0]["params"]
    if problem == "missing":
        params.pop()
    elif problem == "foreign":
        params.append(nn.Parameter(model.first.detach().clone()))
    elif problem == "duplicate":
        params.append(model.first)
    else:
        model.second.requires_grad_(False)
    with pytest.raises(ValueError, match=problem):
        validate_optimizer_parameters(model, optimizer)


@pytest.mark.parametrize(("tensor", "message"), [
    (torch.zeros(1, dtype=torch.float64), "CPU float32"),
    (torch.zeros(1, device="meta"), "CPU float32"),
    (torch.tensor([float("nan")]), "finite"),
    (torch.tensor([float("inf")]), "finite"),
])
def test_invalid_initial_parameter(tensor, message):
    model, _ = model_and_optimizer()
    model.second = nn.Parameter(tensor, requires_grad=False)
    with pytest.raises(ValueError, match=f"Adam initialization: parameter second.*{message}"):
        make_adam(model, AdamConfig(lr=0.01))


@pytest.mark.parametrize(("maximum", "expected"), [(None, 1), (6, 1), (5, 1), (2.5, 0.5)])
def test_global_gradient_norm_and_clipping(maximum, expected):
    model, optimizer = model_and_optimizer()
    (3 * model.first - 4 * model.second).sum().backward()
    versions = [parameter.grad._version for parameter in model.parameters()]
    assert prepare_gradients(model, optimizer, max_grad_norm=maximum) == 5
    assert model.first.grad.item() == 3 * expected
    assert model.second.grad.item() == -4 * expected
    assert prepare_gradients(model, optimizer) == 5 * expected
    if expected == 1:
        assert [parameter.grad._version for parameter in model.parameters()] == versions


def test_large_float32_gradients_use_float64_accumulation():
    model, optimizer = model_and_optimizer()
    model.first.grad = torch.tensor([3e38])
    model.second.grad = torch.tensor([-3e38])
    reference = 2 ** 0.5 * model.first.grad.item()
    assert prepare_gradients(model, optimizer, max_grad_norm=1) == pytest.approx(reference)
    assert prepare_gradients(model, optimizer) == pytest.approx(1)


@pytest.mark.parametrize("maximum", [True, "1", 0, -1, float("nan"), float("inf")])
def test_invalid_clipping_limit(maximum):
    model, optimizer = model_and_optimizer()
    with pytest.raises(ValueError, match="max_grad_norm"):
        prepare_gradients(model, optimizer, max_grad_norm=maximum)


def test_zero_gradient_and_unchanged_successful_step():
    model, optimizer = model_and_optimizer()
    (0 * (model.first + model.second)).sum().backward()
    assert prepare_gradients(model, optimizer, max_grad_norm=1) == 0
    optimizer.step()
    validate_optimizer_step(model, optimizer)
    assert all(parameter.item() == 0 for parameter in model.parameters())
    assert all(state["step"].item() == 1 for state in optimizer.state.values())


@pytest.mark.parametrize(("gradient", "message"), [
    (None, "missing gradient"),
    (torch.tensor([float("nan")]), "non-finite gradient"),
    (torch.tensor([float("inf")]), "non-finite gradient"),
    (torch.ones(1).to_sparse(), "unsupported gradient layout"),
])
def test_invalid_gradient(gradient, message):
    model, optimizer = model_and_optimizer()
    model.first.grad = gradient
    with pytest.raises(ValueError, match=f"After backward: {message} for first"):
        prepare_gradients(model, optimizer)


@pytest.mark.parametrize("gradient", [
    torch.zeros(2), torch.zeros(1, dtype=torch.float64), torch.zeros(1, device="meta"),
])
def test_gradient_metadata_guard(gradient):
    model, optimizer = model_and_optimizer()
    # Tensor.grad rejects native assignments with these inconsistent attributes.
    with patch.object(nn.Parameter, "grad", new_callable=PropertyMock, return_value=gradient):
        with pytest.raises(ValueError, match="After backward: gradient .* mismatch for first"):
            prepare_gradients(model, optimizer)


def test_synthetic_weight_updates_match_pytorch_adam():
    model = nn.Linear(2, 10)
    with torch.no_grad():
        model.weight.copy_(torch.arange(20).reshape(10, 2) / 100)
        model.bias.zero_()
    reference = copy.deepcopy(model)
    config = AdamConfig(lr=0.01, eps=1e-7, weight_decay=0.02, betas=(0.8, 0.95))
    optimizer = make_adam(model, config)
    reference_optimizer = torch.optim.Adam(reference.parameters(), **vars(config))
    inputs = torch.tensor([[1.0, -2.0], [0.5, 1.5], [-2.0, 0.5]])
    labels = torch.tensor([0, 5, 9])

    for step in range(1, 4):
        before = model.weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        compute_batch_loss(model(inputs), labels).objective.backward()
        nn.functional.cross_entropy(reference(inputs), labels).backward()
        assert prepare_gradients(model, optimizer) > 0
        optimizer.step()
        validate_optimizer_step(model, optimizer)
        reference_optimizer.step()
        assert not torch.equal(model.weight, before)
        if step == 1:
            assert model.weight[0, 0].item() == pytest.approx(0.01, abs=1e-7)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
            state = optimizer.state[actual]
            assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
            assert state["step"].item() == step
            for key, value in state.items():
                assert torch.isfinite(value).all()
                torch.testing.assert_close(value, reference_optimizer.state[expected][key])


@pytest.fixture
def stepped_optimizer():
    model, optimizer = model_and_optimizer()
    (model.first + model.second).sum().backward()
    prepare_gradients(model, optimizer)
    optimizer.step()
    validate_optimizer_step(model, optimizer)
    return model, optimizer


def test_nonfinite_post_step_parameter_is_not_rolled_back(stepped_optimizer):
    model, optimizer = stepped_optimizer
    with torch.no_grad():
        model.first.fill_(float("inf"))
    with pytest.raises(ValueError, match="After optimizer step: parameter first.*finite"):
        validate_optimizer_step(model, optimizer)
    assert torch.isinf(model.first).all()


@pytest.mark.parametrize("key", ["step", "exp_avg", "exp_avg_sq"])
def test_nonfinite_post_step_adam_state(stepped_optimizer, key):
    model, optimizer = stepped_optimizer
    optimizer.state[model.first][key].fill_(float("nan"))
    with pytest.raises(ValueError, match=rf"After optimizer step: non-finite state at first\.{key}"):
        validate_optimizer_step(model, optimizer)


@pytest.mark.parametrize(("value", "path"), [
    (float("inf"), r"metadata$"),
    ({"items": [(torch.tensor(float("nan")),)]}, r"metadata\.items\[0\]\[0\]"),
])
def test_nonfinite_post_step_extra_state(stepped_optimizer, value, path):
    model, optimizer = stepped_optimizer
    optimizer.state[model.first]["metadata"] = value
    with pytest.raises(ValueError, match=path):
        validate_optimizer_step(model, optimizer)


@pytest.mark.parametrize(("field", "value"), [
    ("lr", float("inf")), ("eps", 0), ("weight_decay", -1), ("betas", (0.9, True)),
])
def test_invalid_post_step_group(stepped_optimizer, field, value):
    model, optimizer = stepped_optimizer
    optimizer.param_groups[0][field] = value
    with pytest.raises(ValueError, match=f"After optimizer step: group 0:.*{field}"):
        validate_optimizer_step(model, optimizer)


def test_step_exception_propagates_with_partial_mutation(monkeypatch):
    model, optimizer = model_and_optimizer()
    model.first.sum().add(model.second.sum()).backward()
    original_error = RuntimeError("injected step failure")

    def failing_step():
        with torch.no_grad():
            model.first.fill_(1)
        raise original_error

    monkeypatch.setattr(optimizer, "step", failing_step)
    with pytest.raises(RuntimeError) as caught:
        prepare_gradients(model, optimizer)
        optimizer.step()
        validate_optimizer_step(model, optimizer)
    assert caught.value is original_error
    assert model.first.item() == 1
