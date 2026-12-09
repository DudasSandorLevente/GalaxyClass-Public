from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os

import pytest
import torch

from source import TrainingCommit as commit, TrainingConfig as config
from source import TrainingEngine as engine, TrainingResume as resume, TrainingRun as monitor, TrainingTrainer as trainer
from source.GalaxyGNN import GalaxyGNN
from source.TrainingData import AuthenticatedBatchLoader, open_training_data
from source.TrainingMetrics import encode_epoch_metrics
from source.TrainingRunStore import lock_run, read_status
from test_training_config import clean_git, monitoring_inputs, reference
from test_training_resume import immutable, inventory, paths, preserve, run_root, spec_run


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows writer lock")


def proposal_for(scenario, *, limit=2, early=False, mode=monitor.TensorBoardMode.DISABLED):
    proposal = scenario[0]
    return replace(
        proposal, training=replace(proposal.training, epoch_limit=limit,
                                   early_stopping=config.EarlyStoppingConfig(True, 1, "1") if early
                                   else config.EarlyStoppingConfig(False, None, None)),
        monitoring=replace(proposal.monitoring, mode=mode, batch_every=1, console_progress=False))


def run(scenario, proposal, *, resumed=False, **kwargs):
    method = trainer.resume_training if resumed else trainer.start_training
    return method(proposal, repo_root=scenario[-1], reference_sha256=scenario[3].reference_sha256, **kwargs)


def audit(scenario):
    with lock_run(*paths(scenario), repo_root=scenario[-1]) as writer:
        model = GalaxyGNN()
        optimizer = engine.make_adam(model, writer.definition.config.training.adam)
        return commit.validate_commit_chain(writer, model=model, optimizer=optimizer)


def status(scenario):
    return read_status(*paths(scenario), repo_root=scenario[-1])


@pytest.mark.parametrize("early", [False, True])
def test_real_start_bootstrap_coverage_exports_and_tensorboard(spec_run, monkeypatch, early):
    mode = monitor.TensorBoardMode.DISABLED if early else monitor.TensorBoardMode.REQUIRED
    proposal = proposal_for(spec_run, early=early, limit=4 if early else 2, mode=mode)
    before = inventory(spec_run[3].root)
    original_batch = AuthenticatedBatchLoader.load
    original_forward = GalaxyGNN.forward
    original_open = trainer.open_training_data
    consumed, forwards, contexts = [], [], []

    @contextmanager
    def checked_open(spec):
        if contexts:
            from source.TrainingRunStore import RunLockBusy
            with pytest.raises(RunLockBusy):
                with lock_run(*paths(spec_run), repo_root=spec_run[-1]):
                    pytest.fail("Writer not held at second data opening")
        with original_open(spec) as data:
            contexts.append(data)
            if len(contexts) == 2:
                assert not contexts[0].active
            yield data

    def batch(loader, split, *args):
        assert split in ("train", "validation")
        if not consumed:
            head = commit.read_committed_head(*paths(spec_run), repo_root=spec_run[-1])
            assert head.generation == 0 and head.completed_epoch is None
        consumed.append(split)
        return original_batch(loader, split, *args)

    def forward(model, *args):
        forwards.append(model.training)
        return original_forward(model, *args)

    monkeypatch.setattr(AuthenticatedBatchLoader, "load", batch)
    monkeypatch.setattr(GalaxyGNN, "forward", forward)
    monkeypatch.setattr(trainer, "open_training_data", checked_open)
    result = run(spec_run, proposal)
    assert len(contexts) == 2 and not contexts[-1].active
    assert result.stop_reason.value == ("early_stopping" if early else "epoch_limit")
    assert status(spec_run).state == "COMPLETED"
    accepted = audit(spec_run)
    assert accepted.head == result.head and accepted.head.generation == 2
    assert accepted.head.best_checkpoint in {record.checkpoint for record in accepted.commits}
    assert accepted.commits[0].metrics is None
    assert [event.record.epoch for event in accepted.events] == [0, 1]
    for index, event in enumerate(accepted.events):
        assert event.record.initial_global_step == index * 3
        assert event.record.next_global_step == (index + 1) * 3
        assert event.record.train.coverage.complete and event.record.validation.coverage.complete
        assert (event.record.train.coverage.accepted_samples,
                event.record.validation.coverage.accepted_samples) == (5, 2)
    assert set(consumed) == {"train", "validation"}
    assert forwards == [True, True, True, False] * 2
    root = result.run_dir
    assert (root / "metrics/epochs.jsonl").read_bytes() == b"".join(
        encode_epoch_metrics(event.record) + b"\n" for event in accepted.events)
    assert len((root / "metrics/epochs.csv").read_bytes().splitlines()) == 3
    events_checked = False
    if not early:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        writer = EventAccumulator(str(root / "attempts" / result.attempt_id / "tensorboard")).Reload()
        assert [point.step for point in writer.Scalars("epoch/validation/metrics/macro_f1")] == [0, 1]
        assert [point.step for point in writer.Images("epoch/validation/metrics/confusion_matrix")] == [0, 1]
        assert [point.step for point in writer.Scalars("step/optimizer/lr/group_0")] == list(range(1, 7))
        events_checked = True
    assert inventory(spec_run[3].root) == before
    print("TRAINER_START " + json.dumps({
        "generation": result.head.generation, "global_step": result.head.global_step,
        "reason": result.stop_reason.value, "tensorboard": events_checked, "data_files": len(before),
        "deserialized_splits": sorted(set(consumed)), "forward_calls": len(forwards),
        "exports": {name: hashlib.sha256((root / "metrics" / name).read_bytes()).hexdigest()
                    for name in ("epochs.jsonl", "epochs.csv")},
    }))


def interrupt_after_one(scenario, proposal, monkeypatch):
    original = trainer.train_epoch

    def interrupt(model, loaders, optimizer, loss, device, epoch, step, **kwargs):
        if epoch == 1:
            raise KeyboardInterrupt("injected interrupt before next train iterator")
        return original(model, loaders, optimizer, loss, device, epoch, step, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "train_epoch", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(scenario, proposal)
    assert status(scenario).state == "INTERRUPTED"


def test_resume_same_loop_new_attempt_and_rng_last(spec_run, monkeypatch):
    proposal = proposal_for(spec_run)
    interrupt_after_one(spec_run, proposal, monkeypatch)
    old_attempt = status(spec_run).attempt_id
    before = {name: value for name, value in immutable(spec_run).items() if name != "state/HEAD.json"}
    old_head = audit(spec_run).head
    markers = []
    real_restore, orig_train, open_monitor = trainer.restore_resume_rng, trainer.train_epoch, trainer.open_run_monitor
    measure_epoch = monitor.RunMonitor.measure_epoch

    @contextmanager
    def opened(*args, **kwargs):
        with open_monitor(*args, **kwargs) as live:
            markers.append("monitor")
            yield live

    def restore(run):
        markers.append("rng")
        return real_restore(run)

    def measure(self, epoch):
        markers.append("runtime")
        return measure_epoch(self, epoch)

    def train(model, loaders, optimizer, loss, device, epoch, step, **kwargs):
        markers.append("train")
        assert (epoch, step) == (1, 3)
        return orig_train(model, loaders, optimizer, loss, device, epoch, step, **kwargs)

    monkeypatch.setattr(trainer, "open_run_monitor", opened)
    monkeypatch.setattr(trainer, "restore_resume_rng", restore)
    monkeypatch.setattr(trainer, "train_epoch", train)
    monkeypatch.setattr(monitor.RunMonitor, "measure_epoch", measure)
    with pytest.raises(ValueError, match="epoch_limit"):
        run(spec_run, replace(proposal, training=replace(proposal.training, epoch_limit=3)), resumed=True)
    result = run(spec_run, proposal, resumed=True)
    assert markers == ["monitor", "rng", "runtime", "train"]
    assert result.attempt_id != old_attempt and status(spec_run).state == "COMPLETED"
    accepted = audit(spec_run)
    assert accepted.commits[-1].previous_commit == old_head.commit
    assert [event.record.epoch for event in accepted.events] == [0, 1]
    assert len(accepted.commits) == 3
    preserve(before, immutable(spec_run))
    with pytest.raises(ValueError, match="Terminal authoritative HEAD"):
        run(spec_run, proposal, resumed=True)
    print("TRAINER_RESUME " + json.dumps({"initial_generation": old_head.generation,
                                           "generation": result.head.generation, "global_step": result.head.global_step,
                                           "order": markers, "old_attempt_preserved": True}))


@pytest.mark.parametrize("phase,expected_generation", [
    ("bootstrap", None), ("train", 0), ("validation", 0), ("pre-commit", 0),
    ("post-commit", 1), ("export", 1), ("required", 1), ("optional", 1), ("monitor-close", 1),
])
def test_failures_preserve_actual_head(spec_run, monkeypatch, phase, expected_generation, capsys):
    mode = {"required": monitor.TensorBoardMode.REQUIRED, "optional": monitor.TensorBoardMode.OPTIONAL}.get(
        phase, monitor.TensorBoardMode.DISABLED)
    proposal = proposal_for(spec_run, limit=1, mode=mode)
    before = inventory(spec_run[3].root)
    error = OSError(f"failure at {phase}")

    def fail(*args, **kwargs):
        raise error

    if phase in {"bootstrap", "train", "validation", "pre-commit", "export"}:
        operation = {"bootstrap": "publish_initial_commit", "train": "train_epoch",
                     "validation": "evaluate_split", "pre-commit": "publish_epoch_commit",
                     "export": "rebuild_metrics_exports"}[phase]
        monkeypatch.setattr(trainer, operation, fail)
    elif phase == "post-commit":
        original = trainer.publish_epoch_commit

        def accepted_then_fail(*args, **kwargs):
            original(*args, **kwargs)
            raise error
        monkeypatch.setattr(trainer, "publish_epoch_commit", accepted_then_fail)
    elif phase == "monitor-close":
        original = monitor.RunMonitor.close

        def close_then_fail(self):
            original(self)
            raise error
        monkeypatch.setattr(monitor.RunMonitor, "close", close_then_fail)
    else:
        monkeypatch.setattr(monitor, "_publish_record", fail)

    if phase == "optional":
        run(spec_run, proposal)
        assert status(spec_run).state == "COMPLETED"
        assert "TensorBoard publication failed" in capsys.readouterr().err
    else:
        with pytest.raises(OSError) as raised:
            run(spec_run, proposal)
        assert raised.value is error and status(spec_run).state == "FAILED"
        if expected_generation == 1:
            assert any("terminal epoch is accepted" in note for note in error.__notes__)
    actual = audit(spec_run)
    assert (None if actual.head is None else actual.head.generation) == expected_generation
    assert inventory(spec_run[3].root) == before
    with open_training_data(spec_run[3]):
        pass
    print("TRAINER_FAILURE " + json.dumps({"phase": phase, "head_generation": expected_generation,
                                            "status": status(spec_run).state, "preserved": True}))


def test_resume_data_cleanup_failure_prevents_completed(spec_run, monkeypatch):
    proposal = proposal_for(spec_run)
    interrupt_after_one(spec_run, proposal, monkeypatch)
    original = resume.open_training_data
    failure = OSError("cache context teardown failure")

    @contextmanager
    def close_then_fail(*args, **kwargs):
        with original(*args, **kwargs) as data:
            yield data
        raise failure

    monkeypatch.setattr(resume, "open_training_data", close_then_fail)
    with pytest.raises(OSError) as raised:
        run(spec_run, proposal, resumed=True)
    assert raised.value is failure
    assert any("terminal epoch is accepted" in note for note in failure.__notes__)
    assert status(spec_run).state == "FAILED"
    assert audit(spec_run).head.generation == 2
