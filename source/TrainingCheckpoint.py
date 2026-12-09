"""Verified CPU checkpoint snapshots and explicit, last-step RNG restoration."""

from dataclasses import dataclass, fields
from functools import lru_cache
import hashlib
from io import BytesIO
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.optim import Adam

from scripts.graph_cache_integrity import read_snapshot
from scripts.validate_graph_cache import plain_path
from source.GalaxyGNN import GalaxyGNN
from source.TrainingConfig import (
    DataIdentity, RunConfig, RuntimeProvenance, _digest, _identifier, _path, _verified_data, _wire,
    check_resume_compatibility, encode_run_manifest, make_training_data_spec,
)
from source.TrainingDecisions import DecisionState, decision_from_primitives, decision_to_primitives
from source.TrainingEngine import make_adam, validate_optimizer_parameters
from source.TrainingLoaders import TrainingLoaders, _validated_generator_state


MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
_BINDINGS = {
    "schema_version", "run_id", "resolved_config_sha256", "manifest_sha256",
    "data_identity", "numeric_provenance", "sampler_seed",
}
_FIELDS = _BINDINGS | {
    "attempt_id", "checkpoint_id", "completed_epoch", "next_epoch", "global_step",
    "model_state", "model_training", "optimizer_state", "optimizer_parameter_names",
    "scheduler_state", "decision", "rng", "loader_generators",
}


@dataclass(frozen=True)
class RestoredCheckpoint:
    completed_epoch: int | None
    next_epoch: int
    global_step: int
    decision: DecisionState
    rng: dict


def _keys(value, expected, label):
    if type(value) is not dict or set(value) != expected:
        raise ValueError(f"Invalid {label} fields")


def _int(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid {label}")
    return value


def _finite_float(value, label):
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"Invalid {label}")


def capture_rng_state() -> dict:
    """Snapshot Python, NumPy MT19937 and Torch CPU RNG without consuming them."""
    algorithm, words, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, words.tolist(), position, has_gaussian, gaussian),
        "torch_cpu": torch.random.get_rng_state(),
    }


def _validate_rng(state):
    _keys(state, {"python", "numpy", "torch_cpu"}, "RNG")
    python, numpy = state["python"], state["numpy"]
    if type(python) is not tuple or len(python) != 3:
        raise ValueError("Invalid Python RNG record")
    version, inner, gaussian = python
    _int(version, 3, 3, "Python RNG version")
    if type(inner) is not tuple or len(inner) != 625:
        raise ValueError("Invalid Python MT19937 length")
    for word in inner[:-1]:
        _int(word, 0, 2**32 - 1, "Python MT19937 word")
    if not any(inner[:-1]):
        raise ValueError("Degenerate Python MT19937 state")
    _int(inner[-1], 0, 624, "Python MT19937 position")
    if gaussian is not None:
        _finite_float(gaussian, "Python Gaussian cache")
    random.Random(0).setstate(python)

    if type(numpy) is not tuple or len(numpy) != 5:
        raise ValueError("Invalid NumPy RNG record")
    algorithm, words, position, has_gaussian, gaussian = numpy
    if type(algorithm) is not str or algorithm != "MT19937" or type(words) is not list or len(words) != 624:
        raise ValueError("Invalid NumPy MT19937 key")
    for word in words:
        _int(word, 0, 2**32 - 1, "NumPy MT19937 word")
    if not any(words):
        raise ValueError("Degenerate NumPy MT19937 state")
    _int(position, 0, 624, "NumPy MT19937 position")
    _int(has_gaussian, 0, 1, "NumPy Gaussian flag")
    _finite_float(gaussian, "NumPy Gaussian cache")
    numpy_state = algorithm, np.asarray(words, dtype=np.uint32), position, has_gaussian, gaussian
    np.random.RandomState(0).set_state(numpy_state)
    return python, numpy_state, _validated_generator_state(state["torch_cpu"])


def restore_rng_state(state: dict) -> None:
    """Restore global RNG only after the caller has completed all setup."""
    python, numpy, torch_cpu = _validate_rng(state)
    random.setstate(python)
    np.random.set_state(numpy)
    torch.random.set_rng_state(torch_cpu)


def _snapshot(value):
    if type(value) is torch.Tensor:
        return value.detach().clone()
    if type(value) is dict:
        return {key: _snapshot(item) for key, item in value.items()}
    if type(value) is list:
        return [_snapshot(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item) for item in value)
    return value


def _exact(value, expected):
    if type(value) is not type(expected):
        return False
    if type(expected) is dict:
        return (value.keys() == expected.keys()
                and all(_exact(key, other) and _exact(value[key], expected[other])
                        for key, other in zip(sorted(value), sorted(expected), strict=True)))
    if type(expected) in (tuple, list):
        return len(value) == len(expected) and all(_exact(a, b) for a, b in zip(value, expected, strict=True))
    if type(expected) is torch.Tensor:
        return value.dtype == expected.dtype and value.device == expected.device and torch.equal(value, expected)
    return value == expected


def _bindings(config, manifest):
    check_resume_compatibility(config, manifest, config, manifest)
    return {
        "schema_version": 1,
        "run_id": config.run_id,
        "resolved_config_sha256": manifest.resolved_config_sha256,
        "manifest_sha256": hashlib.sha256(encode_run_manifest(manifest)).hexdigest(),
        "data_identity": _wire(config.data_identity, DataIdentity, "data_identity", decode=False),
        "numeric_provenance": _wire(config.environment, RuntimeProvenance, "environment", decode=False)["numeric"],
        "sampler_seed": config.training.loaders.sampler_seed,
    }


def _tensor(value, shape, dtype, label):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != dtype
            or value.layout != torch.strided or value.shape != shape or value.requires_grad
            or not value.is_contiguous() or value.is_conj() or value.is_neg()
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f"Invalid checkpoint tensor: {label}")


def _topology(model):
    return (
        tuple((name, type(module)) for name, module in model.named_modules()),
        tuple((conv.aggr, conv.flow, conv.node_dim, conv.improved, conv.cached, conv.add_self_loops,
               conv.normalize) for conv in (model.conv1, model.conv2)),
        model.classifier[1].inplace,
    )


@lru_cache(maxsize=1)
def _model_schema():
    with torch.device("meta"):
        expected = GalaxyGNN()
    return {name: (value.shape, torch.float32) for name, value in expected.state_dict().items()}, _topology(expected)


def _model_contract(model):
    if type(model) is not GalaxyGNN:
        raise ValueError("Expected the v1 GalaxyGNN")
    schema, topology = _model_schema()
    if (tuple((name, type(module)) for name, module in model.named_modules()) != topology[0]
            or _topology(model) != topology
            or sum(p.numel() for p in model.parameters() if p.requires_grad) != 6954):
        raise ValueError("Unexpected GalaxyGNN architecture")
    _model_state(dict(model.state_dict()), schema)
    return schema


def _model_state(state, schema):
    _keys(state, set(schema), "model state")
    for name, (shape, dtype) in schema.items():
        _tensor(state[name], shape, dtype, name)


def _optimizer_names(model, optimizer):
    if type(optimizer) is not Adam:
        raise ValueError("Expected CPU Adam")
    names = {id(parameter): name for name, parameter in validate_optimizer_parameters(model, optimizer)}
    return [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]


def _adam_state(state, groups, names, model_schema, step):
    _keys(state, {"state", "param_groups"}, "Adam state")
    if not _exact(state["param_groups"], groups):
        raise ValueError("Adam groups disagree with v1 parameter order or settings")
    indices = [index for group in groups for index in group["params"]]
    slots = state["state"]
    _keys(slots, set(indices) if step else set(), "Adam parameter slots")
    if any(type(index) is not int for index in slots):
        raise ValueError("Invalid Adam parameter index")
    if not step:
        return
    for index, name in zip(indices, (name for group in names for name in group), strict=True):
        slot = slots[index]
        _keys(slot, {"step", "exp_avg", "exp_avg_sq"}, "Adam slot")
        _tensor(slot["step"], torch.Size(), torch.float32, "Adam step")
        if slot["step"].item() != step:
            raise ValueError("Adam step disagrees with global step")
        shape, dtype = model_schema[name]
        _tensor(slot["exp_avg"], shape, dtype, "Adam first moment")
        _tensor(slot["exp_avg_sq"], shape, dtype, "Adam second moment")
        if bool((slot["exp_avg_sq"] < 0).any()):
            raise ValueError("Adam second moment must be nonnegative")


def _validate(payload, config, manifest, model, optimizer):
    _keys(payload, _FIELDS, "checkpoint")
    bindings = _bindings(config, manifest)
    for key in _BINDINGS:
        if not _exact(payload[key], bindings[key]):
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    _identifier(payload["attempt_id"], "attempt_id")
    _identifier(payload["checkpoint_id"], "checkpoint_id")
    if payload["scheduler_state"] is not None or type(payload["model_training"]) is not bool:
        raise ValueError("Invalid scheduler state or model training mode")
    completed = payload["completed_epoch"]
    limit = config.training.epoch_limit
    if completed is not None:
        _int(completed, 0, limit - 1, "completed_epoch")
    next_epoch = 0 if completed is None else completed + 1
    if _int(payload["next_epoch"], 0, limit, "next_epoch") != next_epoch:
        raise ValueError("Inconsistent next_epoch")
    batch_size = config.training.loaders.train_batch_size
    batches = (config.data_identity.train.graphs + batch_size - 1) // batch_size
    step = _int(payload["global_step"], 0, 2**24, "global_step")
    if step != next_epoch * batches:
        raise ValueError("Global step disagrees with complete train epochs")
    decision = decision_from_primitives(payload["decision"])
    if (decision.completed_epoch != completed or decision.epoch_limit != limit
            or decision.policy != config.training.early_stopping):
        raise ValueError("Decision state disagrees with checkpoint position or config")

    model_schema = _model_contract(model)
    _model_state(payload["model_state"], model_schema)
    expected_adam = make_adam(model, config.training.adam)
    names = _optimizer_names(model, expected_adam)
    groups = expected_adam.state_dict()["param_groups"]
    if (not _exact(payload["optimizer_parameter_names"], names)
            or not _exact(_optimizer_names(model, optimizer), names)
            or not _exact(optimizer.state_dict()["param_groups"], groups)):
        raise ValueError("Incompatible Adam parameter identity, order or hyperparameters")
    _adam_state(payload["optimizer_state"], groups, names, model_schema, step)
    _validate_rng(payload["rng"])
    states = payload["loader_generators"]
    _keys(states, {"train", "validation"}, "loader generators")
    for state in states.values():
        _validated_generator_state(state)
    return decision


def _loader_identity(loaders, config, next_epoch):
    if type(loaders) is not TrainingLoaders or loaders._config != config.training.loaders:
        raise ValueError("Loader configuration disagrees with checkpoint")
    loaders._require_checkpoint_boundary(next_epoch)
    identity = config.data_identity
    declared = RunConfig(**{field.name: getattr(config, field.name) for field in fields(RunConfig)})
    spec = make_training_data_spec(declared, reference_sha256=identity.reference_sha256)
    if _verified_data(spec, config.data, loaders._context) != identity:
        raise ValueError("Loader data identity disagrees with checkpoint")


def capture_checkpoint(*, config, manifest, model, optimizer, loaders, decision: DecisionState,
                       global_step: int, attempt_id: str, checkpoint_id: str) -> dict:
    """Capture a quiescent boundary. The caller must attest successful engine results."""
    encoded_decision = decision_to_primitives(decision)
    next_epoch = 0 if decision.completed_epoch is None else decision.completed_epoch + 1
    _loader_identity(loaders, config, next_epoch)
    if any(module.training is not model.training for module in model.modules()):
        raise ValueError("Model uses mixed training modes")
    payload = {
        **_bindings(config, manifest),
        "attempt_id": attempt_id, "checkpoint_id": checkpoint_id,
        "completed_epoch": decision.completed_epoch, "next_epoch": next_epoch, "global_step": global_step,
        "model_state": dict(model.state_dict()), "model_training": model.training,
        "optimizer_state": optimizer.state_dict(), "optimizer_parameter_names": _optimizer_names(model, optimizer),
        "scheduler_state": None, "decision": encoded_decision, "rng": capture_rng_state(),
        "loader_generators": {split: loaders.generator_state(split) for split in ("train", "validation")},
    }
    _validate(payload, config, manifest, model, optimizer)
    return _snapshot(payload)


def encode_checkpoint(payload: dict, *, config, manifest, model, optimizer) -> bytes:
    """Validate and serialize to memory, without publishing a file."""
    _validate(payload, config, manifest, model, optimizer)
    with BytesIO() as stream:
        torch.save(_snapshot(payload), stream)
        if stream.tell() > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint exceeds 16 MiB")
        return stream.getvalue()


def load_verified_checkpoint(path: Path, *, expected_size: int, expected_sha256: str,
                             config, manifest, model, optimizer) -> dict:
    """Authenticate and safely deserialize exactly one bounded file snapshot."""
    _int(expected_size, 1, MAX_CHECKPOINT_BYTES, "checkpoint size")
    _digest(expected_sha256, "checkpoint")
    path = _path(str(path))
    plain_path(path.parent, path, "file")
    raw, _ = read_snapshot(path, expected_sha256, expected_size=expected_size, bounded=True)
    payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    _validate(payload, config, manifest, model, optimizer)
    return payload


def restore_checkpoint(payload: dict, *, config, manifest, model, optimizer, loaders) -> RestoredCheckpoint:
    """Apply to fresh targets. After any restore failure discard all targets."""
    decision = _validate(payload, config, manifest, model, optimizer)
    _loader_identity(loaders, config, 0)
    if optimizer.state or any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Restore requires a fresh model and Adam optimizer")
    snapshot = _snapshot(payload)
    model.load_state_dict(snapshot["model_state"], strict=True)
    model.train(snapshot["model_training"])
    optimizer.load_state_dict(snapshot["optimizer_state"])
    if (not _exact(dict(model.state_dict()), payload["model_state"])
            or not _exact(optimizer.state_dict(), payload["optimizer_state"])
            or not _exact(_optimizer_names(model, optimizer), payload["optimizer_parameter_names"])):
        raise ValueError("Restored model or optimizer differs from checkpoint")
    loaders.restore_generator_states(**snapshot["loader_generators"])
    if any(not torch.equal(loaders.generator_state(split), state)
           for split, state in payload["loader_generators"].items()):
        raise ValueError("Restored loader generator differs from checkpoint")
    loaders._checkpoint_epochs = dict.fromkeys(("train", "validation"), snapshot["next_epoch"])
    return RestoredCheckpoint(snapshot["completed_epoch"], snapshot["next_epoch"], snapshot["global_step"],
                              decision, snapshot["rng"])
