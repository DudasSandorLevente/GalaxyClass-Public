"""Run GalaxyGNN training using the authenticated data and commit APIs."""

from dataclasses import dataclass
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
import torch

from Source.GalaxyGNN import GalaxyGNN
from Source.TrainingCheckpoint import capture_checkpoint
from Source.TrainingCommit import (
    CommittedHead, publish_epoch_commit, publish_initial_commit, read_committed_head, validate_commit_chain,
)
from Source.TrainingConfig import (
    RunConfig, build_run_manifest, check_resume_compatibility, encode_run_config, make_training_data_spec,
    resolve_run_config,
)
from Source.TrainingData import open_training_data
from Source.TrainingDecisions import StopReason, initial_decision, update_decision
from Source.TrainingEngine import evaluate_split, make_adam, train_epoch
from Source.TrainingLoaders import make_training_loaders
from Source.TrainingMetrics import build_epoch_metrics, rebuild_metrics_exports
from Source.TrainingResume import open_resumed_run, restore_resume_rng
from Source.TrainingRun import TensorBoardMode, open_run_monitor
from Source.TrainingRunStore import create_run


@dataclass(frozen=True)
class TrainingOutcome:
    run_dir: Path
    attempt_id: str
    head: CommittedHead
    stop_reason: StopReason


def apply_training_numerics(config: RunConfig) -> None:
    """Apply process-wide CPU settings before constructing training resources."""
    encode_run_config(config)
    options = config.reproducibility.numeric
    if torch.get_num_interop_threads() != options.interop_threads:
        try:
            torch.set_num_interop_threads(options.interop_threads)
        except RuntimeError as error:
            raise RuntimeError("Cannot apply config.reproducibility.numeric.interop_threads; "
                               "start a fresh process before Torch inter-op work") from error
    torch.set_num_threads(options.intraop_threads)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(options.deterministic_algorithms,
                                       warn_only=options.deterministic_warn_only)
    torch.set_float32_matmul_precision(options.float32_matmul_precision)
    torch.backends.mkldnn.enabled = options.mkldnn_enabled
    torch.backends.mkldnn.deterministic = options.mkldnn_deterministic


def _initialize_model(config):
    seed = config.reproducibility
    random.seed(seed.python_seed)
    np.random.seed(seed.numpy_seed)
    torch.random.default_generator.manual_seed(seed.torch_seed)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed.model_seed)
        return GalaxyGNN()


def _announce(root, attempt_id, monitoring, monitor):
    event_dir = root / "attempts" / attempt_id / "tensorboard"
    print(f"Run directory: {root}", flush=True)
    if monitoring.mode is TensorBoardMode.DISABLED:
        print("TensorBoard: disabled", flush=True)
    else:
        print(f"TensorBoard logdir: {event_dir} ({monitor.state.status})", flush=True)


def _capture(writer, attempt_id, model, optimizer, loaders, decision, step):
    definition = writer.definition
    return capture_checkpoint(
        config=definition.config, manifest=definition.manifest, model=model, optimizer=optimizer,
        loaders=loaders, decision=decision, global_step=step, attempt_id=attempt_id,
        checkpoint_id=f"checkpoint-{uuid4().hex}")


def _epoch_loop(writer, attempt_id, model, optimizer, loaders, monitor, decision, *,
                repo_root, next_epoch, step, accepted, before_first_train=None):
    cfg = writer.definition.config
    root = writer.definition.layout.root
    training = cfg.training
    data = cfg.data_identity
    train_samples, val_samples = data.train.graphs, data.validation.graphs
    train_size, val_size = training.loaders.train_batch_size, training.loaders.validation_batch_size
    train_batches = (train_samples + train_size - 1) // train_size
    val_batches = (val_samples + val_size - 1) // val_size
    loss = cfg.loss_origin.loss_spec
    cpu = torch.device("cpu")
    events = list(accepted)
    if before_first_train is not None:
        before_first_train()
    for epoch in range(next_epoch, training.epoch_limit):
        with monitor.measure_epoch(epoch) as measurement:
            with monitor.begin_split("train", expected_samples=train_samples,
                                     expected_batches=train_batches) as split:
                train = train_epoch(model, loaders, optimizer, loss, cpu, epoch, step,
                                    max_grad_norm=training.max_grad_norm, observer=split.observe)
                split.finish(train.train)
            with monitor.begin_split("validation", expected_samples=val_samples,
                                     expected_batches=val_batches) as split:
                validation = evaluate_split(model, loaders, loss, cpu, observer=split.observe)
                split.finish(validation)
        record = build_epoch_metrics(train, validation, run_id=cfg.run_id, attempt_id=attempt_id,
                                     runtime=measurement.runtime)
        decision = update_decision(decision, validation, training.early_stopping,
                                   epoch=epoch, epoch_limit=training.epoch_limit).state
        step = train.next_global_step
        payload = _capture(writer, attempt_id, model, optimizer, loaders, decision, step)
        event = publish_epoch_commit(writer, payload, record, model=model, optimizer=optimizer)
        events.append(event)
        rebuild_metrics_exports(events, jsonl_path=root / "metrics/epochs.jsonl",
                                csv_path=root / "metrics/epochs.csv")
        monitor.publish_accepted_epoch(event)
        if decision.stop_reason is not None:
            head = read_committed_head(root.parent, cfg.run_id, repo_root=repo_root)
            if head is None or head.completed_epoch != epoch or head.global_step != step:
                raise RuntimeError("Terminal epoch disagrees with the published HEAD")
            return TrainingOutcome(root, attempt_id, head, decision.stop_reason)
    raise RuntimeError("Training exited without an accepted terminal epoch")


def _note_authoritative_state(error, writer, model, optimizer):
    if model is None or optimizer is None:
        return
    try:
        audit = validate_commit_chain(writer, model=model, optimizer=optimizer)
        if audit.head is None:
            error.add_note("Authoritative training state: no bootstrap HEAD.")
        else:
            head = audit.head
            terminal = audit.commits[-1].stop_reason
            error.add_note(f"Authoritative HEAD generation={head.generation}, completed_epoch={head.completed_epoch}, "
                           f"global_step={head.global_step}, stop_reason={terminal}.")
            if terminal is not None:
                error.add_note("The terminal epoch is accepted; administrative completion failed.")
    except BaseException as audit_error:
        error.add_note(f"Could not verify the authoritative commit chain after failure: {audit_error!r}")


def _finish_start_failure(error, writer):
    try:
        if isinstance(error, KeyboardInterrupt):
            writer.finish("INTERRUPTED")
        else:
            diagnostic = f"{type(error).__name__}: {error}"[:2048].encode("utf-8", "replace").decode("utf-8")
            writer.finish("FAILED", error=diagnostic)
    except BaseException as cleanup:
        error.add_note(f"Could not close the active attempt: {cleanup!r}")


def start_training(config: RunConfig, *, repo_root: Path, reference_sha256: str) -> TrainingOutcome:
    """Resolve data, initialize a new run, then train through its terminal commit."""
    spec = make_training_data_spec(config, reference_sha256=reference_sha256)
    apply_training_numerics(config)
    with open_training_data(spec) as data:
        resolved = resolve_run_config(config, data, reference_sha256=reference_sha256)
        manifest = build_run_manifest(resolved, repo_root=repo_root)

    with create_run(resolved, manifest, repo_root=repo_root) as writer:
        root = writer.definition.layout.root
        attempt = f"attempt-{uuid4().hex}"
        model = optimizer = None
        active = False
        primary = None
        try:
            with open_training_data(spec) as data:
                try:
                    current = resolve_run_config(config, data, reference_sha256=reference_sha256)
                    check_resume_compatibility(resolved, manifest, current,
                                               build_run_manifest(current, repo_root=repo_root))
                    writer.start(attempt)
                    active = True
                    model = _initialize_model(resolved)
                    optimizer = make_adam(model, resolved.training.adam)
                    loaders = make_training_loaders(data, resolved.training.loaders)
                    decision = initial_decision(resolved.training.early_stopping,
                                                epoch_limit=resolved.training.epoch_limit)
                    with open_run_monitor(root, run_id=config.run_id, attempt_id=attempt,
                                          config=resolved.monitoring) as monitor:
                        _announce(root, attempt, resolved.monitoring, monitor)
                        payload = _capture(writer, attempt, model, optimizer, loaders, decision, 0)
                        publish_initial_commit(writer, payload, model=model, optimizer=optimizer)
                        outcome = _epoch_loop(writer, attempt, model, optimizer, loaders, monitor, decision,
                                              repo_root=repo_root, next_epoch=0, step=0, accepted=())
                except BaseException as error:
                    primary = error
                    raise
            writer.finish("COMPLETED")
            return outcome
        except BaseException as error:
            if primary is not None and primary is not error:
                primary.add_note(f"Training data cleanup failed: {error!r}")
            failure = primary if primary is not None else error
            _note_authoritative_state(failure, writer, model, optimizer)
            if active:
                _finish_start_failure(failure, writer)
            if failure is not error:
                raise failure from None
            raise


def resume_training(config: RunConfig, *, repo_root: Path, reference_sha256: str,
                    allow_failed: bool = False, monitoring_overrides=None) -> TrainingOutcome:
    """Continue the one authorized run from its verified last checkpoint."""
    apply_training_numerics(config)
    with open_resumed_run(Path(config.output.runs_root), config.run_id, repo_root=repo_root,
                          proposal=config, reference_sha256=reference_sha256, allow_failed=allow_failed,
                          monitoring_overrides=monitoring_overrides) as run:
        writer, model, optimizer = run.writer, run.model, run.optimizer
        root = writer.definition.layout.root
        try:
            with open_run_monitor(root, run_id=config.run_id, attempt_id=run.attempt_id,
                                  config=run.monitoring) as monitor:
                _announce(root, run.attempt_id, run.monitoring, monitor)
                outcome = _epoch_loop(writer, run.attempt_id, model, optimizer, run.loaders, monitor,
                                      run.decision, repo_root=repo_root, next_epoch=run.next_epoch,
                                      step=run.global_step, accepted=run.audit.events,
                                      before_first_train=lambda: restore_resume_rng(run))
            run.request_completion()
        except BaseException as error:
            _note_authoritative_state(error, writer, model, optimizer)
            raise
    return outcome
