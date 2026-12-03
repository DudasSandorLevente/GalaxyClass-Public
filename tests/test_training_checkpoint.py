from copy import deepcopy
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
import pickle
import random
import subprocess

import numpy as np
import pytest
import torch

from Source import TrainingCheckpoint as checkpoint, TrainingConfig as config, TrainingEngine as engine
from Source.GalaxyGNN import GalaxyGNN
from Source.TrainingData import open_training_data
from Source.TrainingDecisions import initial_decision, update_decision
from Source.TrainingLoaders import EpochPass, make_training_loaders
from test_training_config import clean_git, make_config, monitoring_inputs, reference
from test_training_engine_integration import inventory, seeded_cpu
from test_training_engine_observer import assert_rng, rng_snapshot


class UnsupportedCheckpointObject:
    pass


def assert_exact(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for left, right in zip(actual, expected, strict=True):
            assert_exact(left, right)
    else:
        assert actual == expected


@pytest.fixture
def setup(monitoring_inputs, clean_git, tmp_path):
    spec, _ = monitoring_inputs
    with seeded_cpu(), open_training_data(spec) as context:
        proposal = make_config(tmp_path, spec)
        training = replace(proposal.training, epoch_limit=4,
                           early_stopping=config.EarlyStoppingConfig(True, 10, "0.025"))
        cfg = config.resolve_run_config(replace(proposal, training=training), context,
                                        reference_sha256=spec.reference_sha256)
        manifest = config.build_run_manifest(cfg, repo_root=clean_git[0])
        yield cfg, manifest, context, spec


def targets(setup):
    cfg, manifest, context, _ = setup
    model = GalaxyGNN()
    return {
        "config": cfg, "manifest": manifest, "model": model,
        "optimizer": engine.make_adam(model, cfg.training.adam),
        "loaders": make_training_loaders(context, cfg.training.loaders),
    }


def codecs(runtime):
    return {key: value for key, value in runtime.items() if key != "loaders"}


def initial(runtime):
    training = runtime["config"].training
    return initial_decision(training.early_stopping, epoch_limit=training.epoch_limit)


def capture(runtime, decision, step):
    return checkpoint.capture_checkpoint(**runtime, decision=decision, global_step=step,
                                         attempt_id="attempt-1", checkpoint_id=f"checkpoint-{step}")


def epoch(runtime, decision, step):
    training = runtime["config"].training
    idx = 0 if decision.completed_epoch is None else decision.completed_epoch + 1
    model, loaders = runtime["model"], runtime["loaders"]
    loss = runtime["config"].loss_origin.loss_spec
    device = torch.device("cpu")
    trained = engine.train_epoch(model, loaders, runtime["optimizer"], loss, device, idx, step)
    validation = engine.evaluate_split(model, loaders, loss, device)
    decision = update_decision(decision, validation, training.early_stopping,
                               epoch=idx, epoch_limit=training.epoch_limit).state
    return decision, trained.next_global_step, trained.train, validation


def save(path, raw):
    path.write_bytes(raw)
    return {"expected_size": len(raw), "expected_sha256": hashlib.sha256(raw).hexdigest()}


def raw_save(path, payload):
    stream = BytesIO()
    torch.save(payload, stream)
    return save(path, stream.getvalue())


def test_bootstrap_weights_only_roundtrip(setup, tmp_path, monkeypatch):
    runtime = targets(setup)
    random.gauss(0, 1)
    np.random.normal()
    before = rng_snapshot()
    decision = initial(runtime)
    payload = capture(runtime, decision, 0)
    assert payload["rng"]["python"][2] is not None
    assert payload["rng"]["numpy"][3] == 1
    raw = checkpoint.encode_checkpoint(payload, **codecs(runtime))
    path = tmp_path / "bootstrap.pt"
    expected = save(path, raw)
    original_load = torch.load
    calls = []

    def load(stream, **kwargs):
        calls.append(kwargs)
        assert isinstance(stream, BytesIO) and stream.getvalue() == raw
        return original_load(stream, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", load)
        loaded = checkpoint.load_verified_checkpoint(path, **expected, **codecs(runtime))
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert_exact(loaded, payload)
    assert payload["optimizer_state"]["state"] == {}
    assert payload["decision"]["best"] is None
    assert_rng(before)
    fresh = targets(setup)
    before_restore = rng_snapshot()
    restored = checkpoint.restore_checkpoint(loaded, **fresh)
    assert_rng(before_restore)
    assert restored.decision == decision and restored.next_epoch == restored.global_step == 0
    checkpoint.restore_rng_state(restored.rng)
    assert_rng(before)
    print("CHECKPOINT_EVIDENCE " + json.dumps({"kind": "bootstrap", "bytes": len(raw), "safe_load": True,
                                                "sha256": expected["expected_sha256"]}))


def test_four_epoch_continuation_exact(setup, tmp_path, monkeypatch):
    _, _, _, spec = setup
    before_files = inventory(spec.root)
    initial_rng = checkpoint.capture_rng_state()
    accepted = []
    accept = EpochPass.accept

    def observed(current, delivered):
        accept(current, delivered)
        accepted.append(tuple((sample.split, sample.position, sample.global_index) for sample in delivered.samples))

    monkeypatch.setattr(EpochPass, "accept", observed)

    def advance(runtime, decision, step):
        accepted.clear()
        decision, step, train, val = epoch(runtime, decision, step)
        next_draws = random.gauss(0, 1), np.random.normal(), torch.rand(3)
        snapshot = capture(runtime, decision, step)
        science = [(result.coverage, result.loss, result.metrics) for result in (train, val)]
        return decision, step, snapshot, (tuple(accepted), science, next_draws)

    continual = targets(setup)
    decision, step = initial(continual), 0
    expected = []
    for _ in range(4):
        decision, step, snapshot, trace = advance(continual, decision, step)
        expected.append((snapshot, trace))

    checkpoint.restore_rng_state(initial_rng)
    interrupted = targets(setup)
    decision, step = initial(interrupted), 0
    for idx in range(2):
        decision, step, snapshot, trace = advance(interrupted, decision, step)
        assert_exact((snapshot, trace), expected[idx])

    middle = deepcopy(snapshot)
    old_model = interrupted["model"]
    with torch.no_grad():
        next(old_model.parameters()).add_(1)
        next(iter(interrupted["optimizer"].state.values()))["exp_avg"].zero_()
    assert_exact(snapshot, middle)
    raw = checkpoint.encode_checkpoint(snapshot, **codecs(interrupted))
    assert any(torch.count_nonzero(slot["exp_avg"]) for slot in snapshot["optimizer_state"]["state"].values())
    path = tmp_path / "trained.pt"
    binding = save(path, raw)
    fresh = targets(setup)
    on_disk = checkpoint.load_verified_checkpoint(path, **binding, **codecs(fresh))
    assert_exact(on_disk, middle)
    before_restore = rng_snapshot()
    restored = checkpoint.restore_checkpoint(on_disk, **fresh)
    assert_rng(before_restore)
    with torch.no_grad():
        parameter = next(fresh["model"].parameters())
        original = parameter.clone()
        parameter.zero_()
        assert_exact(on_disk, middle)
        parameter.copy_(original)
    checkpoint.restore_rng_state(restored.rng)
    decision, step = restored.decision, restored.global_step
    for idx in range(2, 4):
        decision, step, snapshot, trace = advance(fresh, decision, step)
        assert_exact((snapshot, trace), expected[idx])
    assert_exact(on_disk, middle)
    assert decision.stop_reason.value == "epoch_limit"
    assert inventory(spec.root) == before_files
    print("CHECKPOINT_EVIDENCE " + json.dumps({
        "kind": "trained", "bytes": len(raw), "sha256": binding["expected_sha256"],
        "safe_load": True, "epochs": 4, "restored_epochs": [2, 3], "steps": step,
        "best_epoch": decision.best.epoch, "bad_epochs": decision.early_stopping.bad_epochs,
        "preserved_files": len(before_files), "cpu_threads": torch.get_num_threads(),
        "preserved_inventory": before_files,
    }))


@pytest.mark.parametrize("edit", [
    lambda p: p.pop("schema_version"),
    lambda p: p.update(schema_version=True),
    lambda p: p.update(schema_version=2),
    lambda p: p.update(extra=1),
    lambda p: p.update(run_id="wrong"),
    lambda p: p.update(attempt_id="../unsafe"),
    lambda p: p.update(checkpoint_id="CON"),
    lambda p: p.update(resolved_config_sha256="0" * 64),
    lambda p: p.update(manifest_sha256="0" * 64),
    lambda p: p["data_identity"].update(reference_id="wrong"),
    lambda p: p.update(numeric_provenance={}),
    lambda p: p.update(completed_epoch=-1),
    lambda p: p.update(next_epoch=1),
    lambda p: p.update(global_step=1),
    lambda p: p["decision"].update(epoch_limit=3),
    lambda p: p["decision"]["policy"].update(min_delta="0.03"),
    lambda p: p.update(scheduler_state={}),
    lambda p: p.update(model_training=1),
    lambda p: p["model_state"].pop(next(iter(p["model_state"]))),
    lambda p: p["model_state"].update({"conv1.bias": torch.zeros(4)}),
    lambda p: p["model_state"].update({"conv1.bias": torch.zeros(64, dtype=torch.float64)}),
    lambda p: p["model_state"].update({"conv1.bias": torch.zeros(64, device="meta")}),
    lambda p: p["model_state"].update({"conv1.bias": torch.full((64,), float("nan"))}),
    lambda p: p["optimizer_parameter_names"][0].reverse(),
    lambda p: p["optimizer_state"]["param_groups"][0].update(lr=0.5),
    lambda p: p["optimizer_state"]["state"].update({123: {}}),
    lambda p: p["loader_generators"].update(validation=torch.zeros(1, dtype=torch.uint8)),
])
def test_rejects_bad_safe_loaded_schema(setup, tmp_path, edit):
    runtime = targets(setup)
    payload = capture(runtime, initial(runtime), 0)
    edit(payload)
    path = tmp_path / "invalid.pt"
    binding = raw_save(path, payload)
    before = rng_snapshot()
    with pytest.raises(ValueError):
        checkpoint.load_verified_checkpoint(path, **binding, **codecs(runtime))
    assert_rng(before)


@pytest.mark.parametrize("edit", [
    lambda state: state.pop(0),
    lambda state: state[0].update(step=torch.tensor(0.5)),
    lambda state: state[0]["exp_avg"].fill_(float("inf")),
    lambda state: state[0]["exp_avg_sq"].fill_(-1),
])
def test_rejects_bad_trained_adam(setup, tmp_path, edit):
    runtime = targets(setup)
    decision, step, _, _ = epoch(runtime, initial(runtime), 0)
    payload = capture(runtime, decision, step)
    edit(payload["optimizer_state"]["state"])
    path = tmp_path / "adam.pt"
    with pytest.raises(ValueError):
        checkpoint.load_verified_checkpoint(path, **raw_save(path, payload), **codecs(runtime))


def test_rejects_incomplete_active_and_unmatched_loader_boundaries(setup):
    runtime = targets(setup)
    decision = initial(runtime)
    with runtime["loaders"].train_epoch(0) as active:
        next(active)
        with pytest.raises(RuntimeError, match="active loader pass"):
            capture(runtime, decision, 0)
    with pytest.raises(ValueError, match="complete epoch boundary"):
        capture(runtime, decision, 0)


@pytest.mark.parametrize("kind", ["size", "hash", "limit", "hardlink", "different-handle"])
def test_file_guards_before_torch_load(setup, tmp_path, monkeypatch, kind):
    runtime = targets(setup)
    path = tmp_path / "raw.pt"
    binding = save(path, b"synthetic checkpoint bytes")
    if kind == "size":
        binding["expected_size"] -= 1
    elif kind == "hash":
        binding["expected_sha256"] = "0" * 64
    elif kind == "limit":
        binding["expected_size"] = checkpoint.MAX_CHECKPOINT_BYTES + 1
    elif kind == "hardlink":
        os.link(path, tmp_path / "alias.pt")
    else:
        other = tmp_path / "other.pt"
        other.write_bytes(path.read_bytes())
        real_open = type(path).open

        def wrong_handle(target, *args, **kwargs):
            return real_open(other if target == path else target, *args, **kwargs)

        monkeypatch.setattr(type(path), "open", wrong_handle)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Deserialized unauthenticated bytes"))
    with pytest.raises(ValueError):
        checkpoint.load_verified_checkpoint(path, **binding, **codecs(runtime))


def test_weights_only_refuses_unsupported_object_without_fallback(setup, tmp_path, monkeypatch):
    runtime = targets(setup)
    path = tmp_path / "unsafe.pt"
    binding = raw_save(path, {"unsupported": UnsupportedCheckpointObject()})
    load = torch.load
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", wrapped)
    with pytest.raises(pickle.UnpicklingError):
        checkpoint.load_verified_checkpoint(path, **binding, **codecs(runtime))
    assert calls == [{"map_location": "cpu", "weights_only": True}]


@pytest.mark.skipif(os.name != "nt", reason="Windows junction")
def test_junction_ancestor_rejected_before_torch_load(setup, tmp_path, monkeypatch):
    runtime = targets(setup)
    genuine = tmp_path / "genuine"
    genuine.mkdir()
    binding = save(genuine / "run.pt", b"checkpoint")
    alias = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(genuine)],
                   capture_output=True, check=True)
    try:
        monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Deserialized reparse alias"))
        with pytest.raises(ValueError):
            checkpoint.load_verified_checkpoint(alias / "run.pt", **binding, **codecs(runtime))
    finally:
        alias.rmdir()


@pytest.mark.parametrize("bad", [
    lambda s: s.update(python=(2, s["python"][1], None)),
    lambda s: s.update(python=(3, s["python"][1][:-1] + (625,), None)),
    lambda s: s["numpy"][1].__setitem__(0, 2**32),
    lambda s: s.update(numpy=("PCG64", *s["numpy"][1:])),
    lambda s: s.update(numpy=(*s["numpy"][:3], True, 0.0)),
    lambda s: s.update(numpy=(*s["numpy"][:4], float("nan"))),
    lambda s: s.update(torch_cpu=torch.zeros(1, dtype=torch.uint8)),
])
def test_invalid_rng_is_rejected_without_global_mutation(bad):
    snapshot = rng_snapshot()
    state = checkpoint.capture_rng_state()
    bad(state)
    with pytest.raises(ValueError):
        checkpoint.restore_rng_state(state)
    assert_rng(snapshot)
