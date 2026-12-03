"""Publish and audit immutable training objects through a single HEAD pointer."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from uuid import uuid4

from scripts.graph_cache_integrity import entry_type, read_snapshot
from Source.TrainingCheckpoint import MAX_CHECKPOINT_BYTES, encode_checkpoint, load_verified_checkpoint
from Source.TrainingConfig import _decode, _digest, _encode, _identifier
from Source.TrainingDecisions import DecisionState, decision_from_primitives, update_decision
from Source.TrainingEngine import SplitResult
from Source.TrainingLoaders import CacheActivity
from Source.TrainingMetrics import AcceptedEpochEvent, decode_epoch_metrics, encode_epoch_metrics
from Source.TrainingRunStore import TrainingRunStore, _check_path, _publish, _read_resume_evidence, read_run


# Fixed v1 records contain only short IDs and references. The metrics allowance
# also covers per-epoch runtime telemetry. Checkpoints retain their own bound.
MAX_HEAD_BYTES = 8 * 1024
MAX_COMMIT_BYTES = 16 * 1024
MAX_METRICS_BYTES = 1024 * 1024
_OBJECTS = {
    "checkpoints": (".pt", MAX_CHECKPOINT_BYTES),
    "records": (".json", MAX_METRICS_BYTES),
    "commits": (".json", MAX_COMMIT_BYTES),
}


@dataclass(frozen=True)
class FileReference:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class CommitRecord:
    schema_version: int
    run_id: str
    attempt_id: str
    commit_id: str
    checkpoint_id: str
    generation: int
    resolved_config_sha256: str
    manifest_sha256: str
    completed_epoch: int | None
    next_epoch: int
    global_step: int
    checkpoint: FileReference
    metrics: FileReference | None
    best_checkpoint: FileReference | None
    best_epoch: int | None
    previous_commit: FileReference | None
    stop_reason: str | None


@dataclass(frozen=True)
class CommittedHead:
    schema_version: int
    run_id: str
    generation: int
    commit: FileReference
    completed_epoch: int | None
    next_epoch: int
    global_step: int
    last_checkpoint: FileReference
    best_checkpoint: FileReference | None
    best_epoch: int | None


@dataclass(frozen=True)
class CommitAudit:
    head: CommittedHead | None
    commits: tuple[CommitRecord, ...]
    events: tuple[AcceptedEpochEvent, ...]
    accepted_paths: tuple[str, ...]
    orphan_checkpoints: tuple[str, ...]
    orphan_metrics: tuple[str, ...]
    orphan_commits: tuple[str, ...]
    temporary_paths: tuple[str, ...]
    suspicious_paths: tuple[str, ...]


@dataclass(frozen=True)
class _Tip:
    head: CommittedHead
    decision: DecisionState


def _object_path(folder, commit_id):
    if re.fullmatch(r"[a-f0-9]{32}", commit_id) is None:
        raise ValueError("Invalid commit ID")
    return f"{folder}/{commit_id}{_OBJECTS[folder][0]}"


def _check_reference(ref, folder, commit_id=None):
    suffix, limit = _OBJECTS[folder]
    match = re.fullmatch(rf"{folder}/([a-f0-9]{{32}}){re.escape(suffix)}", ref.path)
    if match is None or (commit_id is not None and match[1] != commit_id):
        raise ValueError(f"Invalid {folder} reference path")
    if not 0 < ref.size_bytes <= limit:
        raise ValueError(f"Invalid {folder} reference size")
    _digest(ref.sha256, folder)
    return match[1]


def _position(value):
    if value.schema_version != 1 or value.generation < 0 or value.global_step < 0:
        raise ValueError("Invalid version, generation or global step")
    _identifier(value.run_id, "run_id")
    generation = value.generation
    if (value.next_epoch != generation or value.completed_epoch != (generation - 1 if generation else None)
            or (value.global_step == 0) != (generation == 0)):
        raise ValueError("Inconsistent commit position")
    if generation:
        if value.best_epoch is None or not 0 <= value.best_epoch < generation or value.best_checkpoint is None:
            raise ValueError("Invalid best checkpoint position")
        _check_reference(value.best_checkpoint, "checkpoints")
    elif value.best_epoch is not None or value.best_checkpoint is not None:
        raise ValueError("Bootstrap cannot have a best checkpoint")


def _check_commit(record):
    _position(record)
    _identifier(record.attempt_id, "attempt_id")
    _identifier(record.checkpoint_id, "checkpoint_id")
    _digest(record.resolved_config_sha256, "resolved config")
    _digest(record.manifest_sha256, "run manifest")
    _check_reference(record.checkpoint, "checkpoints", record.commit_id)
    if record.generation:
        if record.metrics is None or record.previous_commit is None:
            raise ValueError("Epoch commit requires metrics and previous commit")
        _check_reference(record.metrics, "records", record.commit_id)
        _check_reference(record.previous_commit, "commits")
        if record.stop_reason not in (None, "early_stopping", "epoch_limit"):
            raise ValueError("Invalid scientific stop reason")
    elif any(value is not None for value in (record.metrics, record.previous_commit, record.stop_reason)):
        raise ValueError("Bootstrap cannot have metrics, ancestry or a stop reason")


def _check_head(head):
    _position(head)
    commit_id = _check_reference(head.commit, "commits")
    _check_reference(head.last_checkpoint, "checkpoints", commit_id)


def _canonical(raw, record_type, validator):
    record = _decode(raw, record_type, validator)
    if _encode(record, record_type, validator) != raw:
        raise ValueError("Noncanonical commit JSON")
    return record


def _head_path(root):
    return root / "state" / "HEAD.json"


def _file_id(path):
    stat = path.lstat()
    if not stat.st_ino:
        raise ValueError(f"Missing file identity: {path}")
    return stat.st_dev, stat.st_ino


def _read_head(root):
    path = _head_path(root)
    kind = entry_type(path)
    _check_path(path, "file" if kind is not None else None)
    if kind is None:
        return None
    size = path.stat().st_size
    if not 0 < size <= MAX_HEAD_BYTES:
        raise ValueError("Invalid HEAD size")
    raw, _ = read_snapshot(path, expected_size=size, bounded=True)
    return _canonical(raw, CommittedHead, _check_head)


def read_committed_head(runs_root: Path, run_id: str, *, repo_root: Path) -> CommittedHead | None:
    """Read the pointer as a diagnostic snapshot. Audit the chain under a writer lock."""
    definition = read_run(runs_root, run_id, repo_root=repo_root)
    head = _read_head(definition.layout.root)
    if head is not None and head.run_id != definition.config.run_id:
        raise ValueError("HEAD belongs to a different run")
    return head


def _checked_writer(writer):
    if type(writer) is not TrainingRunStore:
        raise ValueError("An active TrainingRunStore writer is required")
    return writer._checked_definition()


def _reference(path, payload):
    return FileReference(path, len(payload), hashlib.sha256(payload).hexdigest())


def _read_object(root, ref, *, identities=None):
    path = _check_path(root / ref.path, "file")
    identity = _file_id(path)
    if identities is not None:
        if identity in identities:
            raise ValueError(f"Repeated physical object: {ref.path}")
        identities.add(identity)
    raw, _ = read_snapshot(path, ref.sha256, expected_size=ref.size_bytes, bounded=True,
                           expected_identity=identity)
    return raw


def _head_for(record, ref):
    return CommittedHead(1, record.run_id, record.generation, ref, record.completed_epoch,
                         record.next_epoch, record.global_step, record.checkpoint,
                         record.best_checkpoint, record.best_epoch)


def _settings(definition, model, optimizer):
    return dict(config=definition.config, manifest=definition.manifest, model=model, optimizer=optimizer)


def _load_checkpoint(root, ref, settings, identities=None):
    path = _check_path(root / ref.path, "file")
    identity = _file_id(path)
    if identities is not None:
        if identity in identities:
            raise ValueError(f"Repeated physical object: {ref.path}")
        identities.add(identity)
    payload = load_verified_checkpoint(path, expected_size=ref.size_bytes, expected_sha256=ref.sha256, **settings)
    if _file_id(path) != identity:
        raise ValueError("Checkpoint file identity changed")
    return payload


def _advance(config, previous, decision, metrics, attempt_id, step):
    if previous is None:
        if decision.completed_epoch is not None or metrics is not None or step != 0:
            raise ValueError("Expected bootstrap checkpoint")
        return False
    head = previous.head
    if metrics is None or (metrics.run_id, metrics.attempt_id, metrics.epoch, metrics.initial_global_step,
                           metrics.next_global_step) != (config.run_id, attempt_id, head.next_epoch,
                                                         head.global_step, step):
        raise ValueError("Epoch metrics disagree with the candidate checkpoint or previous HEAD")
    for split, population, size in (
        (metrics.train, config.data_identity.train, config.training.loaders.train_batch_size),
        (metrics.validation, config.data_identity.validation, config.training.loaders.validation_batch_size),
    ):
        if (split.coverage.accepted_samples != population.graphs
                or split.coverage.accepted_batches != (population.graphs + size - 1) // size):
            raise ValueError("Metrics coverage disagrees with the resolved run")
    val = metrics.validation
    validation = SplitResult(val.split, val.coverage, CacheActivity(val.cache_activity.initial,
                                                                   val.cache_activity.final),
                             val.loss, val.metrics)
    expected = update_decision(previous.decision, validation, config.training.early_stopping,
                               epoch=metrics.epoch, epoch_limit=config.training.epoch_limit)
    if expected.state != decision:
        raise ValueError("Checkpoint decision does not follow the accepted validation history")
    return expected.new_best


def _record(definition, commit_id, cp, payload, decision, metrics, metric_ref, previous):
    new_best = _advance(definition.config, previous, decision, metrics, payload["attempt_id"], payload["global_step"])
    head = None if previous is None else previous.head
    best = cp if new_best else (None if head is None else head.best_checkpoint)
    return CommitRecord(
        1, definition.config.run_id, payload["attempt_id"], commit_id, payload["checkpoint_id"],
        payload["next_epoch"], payload["resolved_config_sha256"], payload["manifest_sha256"],
        payload["completed_epoch"], payload["next_epoch"], payload["global_step"], cp, metric_ref,
        best, None if decision.best is None else decision.best.epoch, None if head is None else head.commit,
        None if decision.stop_reason is None else decision.stop_reason.value,
    )


def _audit_chain(definition, head, settings):
    if head is None:
        return (), (), set(), None
    root = definition.layout.root
    if head.run_id != definition.config.run_id or head.generation > definition.config.training.epoch_limit:
        raise ValueError("HEAD lies outside the run or epoch limit")
    ref = head.commit
    backward, names, identities = [], set(), set()
    for generation in range(head.generation, -1, -1):
        commit_id = _check_reference(ref, "commits")
        if ref.path in names:
            raise ValueError("Repeated commit ID or cycle")
        names.add(ref.path)
        raw = _read_object(root, ref, identities=identities)
        record = _canonical(raw, CommitRecord, _check_commit)
        if record.commit_id != commit_id or record.generation != generation:
            raise ValueError("Commit identity or generation disagrees with ancestry")
        backward.append((ref, record))
        ref = record.previous_commit
    if _head_for(backward[0][1], backward[0][0]) != head:
        raise ValueError("HEAD disagrees with its commit")
    events, tip = [], None
    for ref, record in reversed(backward):
        payload = _load_checkpoint(root, record.checkpoint, settings, identities)
        names.add(record.checkpoint.path)
        decision = decision_from_primitives(payload["decision"])
        metrics = None
        if record.metrics is not None:
            raw = _read_object(root, record.metrics, identities=identities)
            metrics = decode_epoch_metrics(raw)
            if encode_epoch_metrics(metrics) != raw:
                raise ValueError("Noncanonical epoch metrics")
            names.add(record.metrics.path)
        expected = _record(definition, record.commit_id, record.checkpoint, payload, decision,
                           metrics, record.metrics, tip)
        if expected != record:
            raise ValueError("Commit does not match checkpoint, metrics, ancestry or best selection")
        tip = _Tip(_head_for(record, ref), decision)
        if metrics is not None:
            events.append(AcceptedEpochEvent(metrics, record.metrics.sha256, record.commit_id))
        del payload
    return tuple(record for _, record in reversed(backward)), tuple(events), names, tip


def _inventory(root, accepted):
    orphans = {folder: [] for folder in _OBJECTS}
    temporary, suspicious = [], []
    for folder in (*_OBJECTS, "state"):
        directory = _check_path(root / folder, "directory")
        for path in sorted(directory.iterdir()):
            name = f"{folder}/{path.name}"
            if name in accepted or name in {"state/writer.lock", "state/status.json", "state/HEAD.json"}:
                continue
            try:
                kind = entry_type(path)
                if kind == "file" and folder == "state" and path.name.startswith("resume-") and path.suffix == ".json":
                    _read_resume_evidence(path, root.name)
                    continue
            except ValueError:
                kind = None
            if kind == "file" and path.name.startswith(".") and path.suffix == ".tmp":
                temporary.append(name)
            elif (kind == "file" and folder in _OBJECTS
                  and re.fullmatch(r"[a-f0-9]{32}" + re.escape(_OBJECTS[folder][0]), path.name)):
                orphans[folder].append(name)
            else:
                suspicious.append(name)
    return (*(tuple(orphans[folder]) for folder in _OBJECTS), tuple(temporary), tuple(suspicious))


def validate_commit_chain(writer: TrainingRunStore, *, model, optimizer) -> CommitAudit:
    """Revalidate all accepted files under the held lock, without restoring state."""
    definition = _checked_writer(writer)
    root = definition.layout.root
    head = _read_head(root)
    commits, events, accepted, tip = _audit_chain(definition, head, _settings(definition, model, optimizer))
    writer._lease.check()
    if _read_head(root) != head:
        raise ValueError("HEAD changed during audit")
    writer._commit_tip = tip
    return CommitAudit(head, commits, events, tuple(sorted(accepted)), *_inventory(root, accepted))


def read_accepted_epoch_events(writer: TrainingRunStore, *, model, optimizer) -> tuple[AcceptedEpochEvent, ...]:
    return validate_commit_chain(writer, model=model, optimizer=optimizer).events


def _barrier(phase, stream=None):
    """Internal fault-injection seam at actual filesystem boundaries."""


def _publish_commit(writer, payload, metrics, *, model, optimizer, initial):
    definition = _checked_writer(writer)
    settings = _settings(definition, model, optimizer)
    root = definition.layout.root
    attempt = payload.get("attempt_id") if type(payload) is dict else None
    writer._require_running_attempt(attempt)
    head = _read_head(root)
    if (head is None) != initial:
        raise ValueError("Bootstrap requires absent HEAD; epochs require accepted bootstrap")
    # Cached only for this writer lease and exact HEAD. A new lease or a
    # changed HEAD (including an ambiguous post-replace failure) reaudits.
    previous = writer._commit_tip
    if head is not None and (previous is None or previous.head != head):
        if validate_commit_chain(writer, model=model, optimizer=optimizer).head != head:
            raise ValueError("HEAD changed before publication")
        previous = writer._commit_tip
    raw = encode_checkpoint(payload, **settings)
    metric_bytes = None if metrics is None else encode_epoch_metrics(metrics)
    commit_id = uuid4().hex
    cp = _reference(_object_path("checkpoints", commit_id), raw)
    metric_ref = None if metric_bytes is None else _reference(_object_path("records", commit_id), metric_bytes)
    if metric_ref is not None:
        _check_reference(metric_ref, "records")
        metrics = decode_epoch_metrics(metric_bytes)
    decision = decision_from_primitives(payload["decision"])
    record = _record(definition, commit_id, cp, payload, decision, metrics, metric_ref, previous)
    commit_bytes = _encode(record, CommitRecord, _check_commit)
    ref = _reference(_object_path("commits", commit_id), commit_bytes)
    proposed = _head_for(record, ref)
    head_bytes = _encode(proposed, CommittedHead, _check_head)

    def verify_checkpoint(temporary):
        _barrier("B")
        load_verified_checkpoint(temporary, expected_size=cp.size_bytes, expected_sha256=cp.sha256, **settings)

    lease = writer._lease
    _publish(lease, root / cp.path, raw, initial=True, verify=verify_checkpoint,
             on_temp_open=lambda stream: _barrier("A", stream))
    _barrier("C")
    if metric_ref is not None:
        _publish(lease, root / metric_ref.path, metric_bytes, initial=True)
        _barrier("D")
    _publish(lease, root / ref.path, commit_bytes, initial=True)
    _barrier("E")
    identities = set()
    for item in (cp, metric_ref, ref):
        if item is not None:
            _read_object(root, item, identities=identities)

    def compare_head():
        writer._require_running_attempt(attempt)
        if _read_head(root) != head:
            raise ValueError("HEAD changed before atomic installation")
        _barrier("G")

    _publish(lease, _head_path(root), head_bytes, initial=initial, verify=lambda _: _barrier("F"),
             before_install=compare_head, after_install=lambda: _barrier("H"))
    if _read_head(root) != proposed:
        raise ValueError("Published HEAD does not match proposed commit")
    _barrier("I")
    writer._commit_tip = _Tip(proposed, decision)
    return proposed if initial else AcceptedEpochEvent(metrics, metric_ref.sha256, commit_id)


def publish_initial_commit(writer: TrainingRunStore, checkpoint: dict, *, model, optimizer) -> CommittedHead:
    return _publish_commit(writer, checkpoint, None, model=model, optimizer=optimizer, initial=True)


def publish_epoch_commit(writer: TrainingRunStore, checkpoint: dict, metrics, *, model, optimizer) -> AcceptedEpochEvent:
    return _publish_commit(writer, checkpoint, metrics, model=model, optimizer=optimizer, initial=False)
