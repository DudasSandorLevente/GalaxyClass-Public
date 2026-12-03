"""Explicit, lock-scoped recovery from the verified last training checkpoint."""

from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
import re
from uuid import uuid4

import torch

from scripts.graph_cache_integrity import entry_type
from Source.GalaxyGNN import GalaxyGNN
from Source.TrainingCheckpoint import load_verified_checkpoint, restore_checkpoint, restore_rng_state
from Source.TrainingCommit import CommittedHead, read_committed_head, validate_commit_chain, _read_head
from Source.TrainingConfig import (
    RunConfig, RuntimeProvenance, _differences, _digest, _encode, _identifier, _wire,
    build_run_manifest, check_resume_compatibility, collect_runtime_provenance, encode_run_config,
    make_training_data_spec, resolve_attempt_monitoring, resolve_run_config,
)
from Source.TrainingData import open_training_data
from Source.TrainingEngine import make_adam
from Source.TrainingLoaders import make_training_loaders
from Source.TrainingMetrics import rebuild_metrics_exports
from Source.TrainingRunStore import (
    ResumeEvidence, RunDiagnosis, RunLockBusy, _check_path, _check_resume_evidence, _publish,
    _read_resume_evidence, _read_status, _resume_evidence_name, diagnose_run, lock_run,
)


class ResumeBlocked(ValueError):
    """The current run does not qualify for recovery."""


@dataclass(frozen=True)
class ResumeInspection:
    lifecycle: RunDiagnosis
    head: CommittedHead | None
    detail: str | None = None


def inspect_resume(runs_root: Path, run_id: str, *, repo_root: Path) -> ResumeInspection:
    """Return diagnostic snapshots. The lifecycle and HEAD may race another writer."""
    diagnosis = diagnose_run(runs_root, run_id, repo_root=repo_root)
    if diagnosis.status is None:
        return ResumeInspection(diagnosis, None, diagnosis.detail)
    try:
        return ResumeInspection(diagnosis, read_committed_head(runs_root, run_id, repo_root=repo_root))
    except (OSError, ValueError) as error:
        return ResumeInspection(diagnosis, None, str(error))


class ResumedRun:
    """Live resources owned by open_resumed_run."""

    def __init__(self, writer, data, model, optimizer, loaders, restored, audit, attempt_id, monitoring, evidence):
        self._writer = writer
        self._data = data
        self._model = model
        self._optimizer = optimizer
        self._loaders = loaders
        self._restored = restored
        self._rng_restored = False
        self._completion_requested = False
        self.audit = audit
        self.attempt_id = attempt_id
        self.monitoring = monitoring
        self.evidence = evidence

    def _require_active(self):
        self._writer._lease.check()
        self._data._require_active()

    @property
    def writer(self):
        self._require_active()
        return self._writer

    @property
    def model(self):
        self._require_active()
        return self._model

    @property
    def optimizer(self):
        self._require_active()
        return self._optimizer

    @property
    def loaders(self):
        self._require_active()
        return self._loaders

    @property
    def next_epoch(self):
        return self.audit.head.next_epoch

    @property
    def global_step(self):
        return self.audit.head.global_step

    @property
    def decision(self):
        return self._restored.decision

    def request_completion(self) -> None:
        """Publish COMPLETED on successful context exit after releasing the data lease."""
        self._require_active()
        self._writer._require_running_attempt(self.attempt_id)
        tip = self._writer._commit_tip
        if (tip is None or tip.decision.stop_reason is None
                or _read_head(self._writer.definition.layout.root) != tip.head):
            raise ResumeBlocked("Completion requires the accepted terminal HEAD")
        self._completion_requested = True


def restore_resume_rng(run: ResumedRun) -> None:
    """Restore once, after monitor setup and immediately before the train iterator."""
    run._require_active()
    run._writer._require_running_attempt(run.attempt_id)
    if run._rng_restored:
        raise RuntimeError("Resume RNG was already restored")
    if _read_head(run._writer.definition.layout.root) != run.audit.head:
        raise ResumeBlocked("HEAD changed before the final RNG restore")
    run._loaders._require_checkpoint_boundary(run.next_epoch)
    restore_rng_state(run._restored.rng)
    run._rng_restored = True


def _check_numeric_bootstrap(saved):
    observed = collect_runtime_provenance()
    left = _wire(saved.environment, RuntimeProvenance, "environment", decode=False)
    right = _wire(observed, RuntimeProvenance, "environment", decode=False)
    changes = _differences(left, right, "environment")
    if changes:
        raise ResumeBlocked("Runtime provenance differs: " + ", ".join(changes))


def _check_policy(prior, audit, allow_failed):
    if prior.state == "CREATED":
        if audit.head is not None:
            raise ResumeBlocked("CREATED status is inconsistent with an accepted HEAD")
        raise ResumeBlocked("CREATED run has no accepted bootstrap HEAD")
    if audit.head is None:
        raise ResumeBlocked("No accepted bootstrap HEAD")
    reason = audit.commits[-1].stop_reason
    if reason is not None:
        qualifier = "consistent lifecycle" if prior.state == "COMPLETED" else f"lifecycle is {prior.state}"
        raise ResumeBlocked(f"Terminal authoritative HEAD ({reason}); {qualifier}")
    if prior.state == "COMPLETED":
        raise ResumeBlocked("COMPLETED run cannot resume")
    if prior.state == "FAILED" and not allow_failed:
        raise ResumeBlocked("FAILED resume requires explicit allow_failed=True")


_TEMP_NAME = re.compile(
    r"(?:\.(?:[a-f0-9]{32}\.(?:pt|json)|HEAD\.json|status\.json|resume-[A-Za-z0-9_-]+\.json)\."
    r"|\.metrics-)[a-z0-9_]{8}\.tmp"
)


def _known_temp(path):
    return _TEMP_NAME.fullmatch(path.name) is not None


def _check_artifacts(root, audit):
    if audit.suspicious_paths or any(not _known_temp(Path(name)) for name in audit.temporary_paths):
        raise ResumeBlocked("Suspicious run objects: " + ", ".join(
            (*audit.suspicious_paths, *(name for name in audit.temporary_paths if not _known_temp(Path(name))))))
    expected_root = {"config.json", "manifest.json", "state", "attempts", "commits", "checkpoints", "records", "metrics"}
    if {path.name for path in root.iterdir()} != expected_root:
        raise ResumeBlocked("Unexpected run root entries")
    for path in (root / "metrics").iterdir():
        if ((path.name not in {"epochs.jsonl", "epochs.csv"} and not _known_temp(path))
                or entry_type(path) != "file"):
            raise ResumeBlocked(f"Unexpected metrics entry: {path.name}")
    attempts = set()
    for path in (root / "attempts").iterdir():
        _identifier(path.name, "historical attempt")
        _check_path(path, "directory")
        attempts.add(path.name.casefold())
        for item in path.iterdir():
            if item.name == "tensorboard":
                _check_path(item, "directory")
                for event in item.iterdir():
                    if not event.name.startswith("events.out.tfevents."):
                        raise ResumeBlocked(f"Unexpected TensorBoard artifact: {event.name}")
                    _check_path(event, "file")
            elif item.name in {"console.log", "provenance.json"}:
                _check_path(item, "file")
            else:
                raise ResumeBlocked(f"Unexpected attempt artifact: {item.name}")
    references = [record.previous_commit for record in audit.commits[1:]] + [audit.head.commit]
    for path in (root / "state").glob("resume-*.json"):
        evidence = _read_resume_evidence(path, root.name)
        if (evidence.head_generation >= len(references)
                or references[evidence.head_generation].sha256 != evidence.head_commit_sha256):
            raise ResumeBlocked(f"Resume evidence is outside the authoritative chain: {path.name}")
        attempts.add(evidence.attempt_id.casefold())
        attempts.add(evidence.previous_status.attempt_id.casefold())
    return attempts


def _barrier(phase):
    """Internal fault-injection seam."""


def _finish_after_error(writer, error):
    if writer._owned_attempt is None:
        return
    try:
        status = _read_status(writer.definition.layout)
        if status.state == "RUNNING" and status.attempt_id == writer._owned_attempt:
            if isinstance(error, KeyboardInterrupt):
                writer.finish("INTERRUPTED")
            else:
                diagnostic = f"{type(error).__name__}: {error}"[:2048].encode("utf-8", "replace").decode("utf-8")
                writer.finish("FAILED", error=diagnostic)
    except BaseException as cleanup:
        error.add_note(f"Resume lifecycle cleanup failed: {cleanup!r}")


@contextmanager
def open_resumed_run(runs_root: Path, run_id: str, *, repo_root: Path, proposal: RunConfig,
                     reference_sha256: str, allow_failed: bool = False, monitoring_overrides=None):
    """Explicitly recover and hold both leases until the caller leaves the context.

    Apply the declared Torch numerical options in process bootstrap, before
    opening this context or constructing any model. The context verifies them.
    """
    if type(allow_failed) is not bool:
        raise ValueError("allow_failed must be a bool")
    _digest(reference_sha256, "external training reference")
    encode_run_config(proposal)
    primary = None
    try:
        with lock_run(runs_root, run_id, repo_root=repo_root) as writer:
            completion_requested = False
            try:
                definition = writer._checked_definition()
                prior = _read_status(definition.layout)
                cfg = definition.config
                if reference_sha256 != cfg.data_identity.reference_sha256:
                    raise ResumeBlocked("External reference differs at data_identity.reference_sha256")
                declared = RunConfig(**{field.name: getattr(cfg, field.name) for field in fields(RunConfig)})
                changes = _differences(_wire(declared, RunConfig, "config", decode=False),
                                       _wire(proposal, RunConfig, "config", decode=False), "config")
                if changes:
                    raise ResumeBlocked("Resume proposal differs: " + ", ".join(changes))
                _check_numeric_bootstrap(cfg)
                with torch.random.fork_rng(devices=[]):
                    model = GalaxyGNN()
                optimizer = make_adam(model, cfg.training.adam)
                audit = validate_commit_chain(writer, model=model, optimizer=optimizer)
                _barrier("A")
                _check_policy(prior, audit, allow_failed)
                root = definition.layout.root
                used = _check_artifacts(root, audit)
                used.update(record.attempt_id.casefold() for record in audit.commits)
                used.add(prior.attempt_id.casefold())
                attempt_id = f"attempt-{uuid4().hex}"
                if attempt_id.casefold() in used:
                    raise ResumeBlocked("Resume attempt ID collides with existing history")
                monitor = resolve_attempt_monitoring(cfg, attempt_id=attempt_id, overrides=monitoring_overrides)
                spec = make_training_data_spec(proposal, reference_sha256=reference_sha256)
                with open_training_data(spec) as data:
                    try:
                        observed = resolve_run_config(proposal, data, reference_sha256=reference_sha256)
                        manifest = build_run_manifest(observed, repo_root=repo_root)
                        check_resume_compatibility(cfg, definition.manifest, observed, manifest)
                        _barrier("B")
                        loaders = make_training_loaders(data, cfg.training.loaders)
                        head = audit.head
                        last = head.last_checkpoint
                        payload = load_verified_checkpoint(
                            root / last.path, expected_size=last.size_bytes, expected_sha256=last.sha256,
                            config=cfg, manifest=definition.manifest, model=model, optimizer=optimizer)
                        _barrier("C")
                        restored = restore_checkpoint(payload, config=cfg, manifest=definition.manifest,
                                                      model=model, optimizer=optimizer, loaders=loaders)
                        if (restored.completed_epoch, restored.next_epoch, restored.global_step) != (
                                head.completed_epoch, head.next_epoch, head.global_step):
                            raise ResumeBlocked("Restored position disagrees with HEAD")
                        _barrier("D")
                        _barrier("E")
                        rebuild_metrics_exports(audit.events, jsonl_path=root / "metrics/epochs.jsonl",
                                                csv_path=root / "metrics/epochs.csv")
                        evidence = ResumeEvidence(1, run_id, attempt_id, prior, head.generation, head.commit.sha256)
                        evidence_path = root / "state" / _resume_evidence_name(attempt_id)
                        _publish(writer._lease, evidence_path,
                                 _encode(evidence, ResumeEvidence, _check_resume_evidence), initial=True)
                        _barrier("F")

                        def before_install():
                            if _read_head(root) != head or _read_status(definition.layout) != prior:
                                raise ResumeBlocked("Authoritative position or status changed before activation")
                            _barrier("G")

                        writer._activate_resume(evidence, allow_failed=allow_failed, before_install=before_install)
                        _barrier("H")
                        run = ResumedRun(writer, data, model, optimizer, loaders, restored, audit,
                                         attempt_id, monitor, evidence_path)
                        yield run
                        completion_requested = run._completion_requested
                    except BaseException as error:
                        primary = error
                        _finish_after_error(writer, error)
                        raise
                if _read_status(definition.layout).state == "RUNNING":
                    writer.finish("COMPLETED" if completion_requested else "INTERRUPTED")
            except BaseException as error:
                if primary is not None and error is not primary:
                    primary.add_note(f"Training data cleanup failed: {error!r}")
                    raise primary from None
                if primary is None:
                    if completion_requested:
                        error.add_note("The terminal epoch is accepted; administrative completion failed.")
                    _finish_after_error(writer, error)
                primary = error
                raise
    except RunLockBusy as error:
        if primary is error:
            raise
        raise ResumeBlocked("ACTIVE_RUNNING: writer lock is occupied") from error
    except BaseException as error:
        if primary is not None and error is not primary:
            primary.add_note(f"Run writer cleanup failed: {error!r}")
            raise primary from None
        raise
