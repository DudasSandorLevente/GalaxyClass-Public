"""Windows run administration for cooperating writers on the checked filesystem."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import errno
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from typing import Iterator

from scripts.graph_cache_integrity import _check_reader_handle, entry_type, read_snapshot
from scripts.validate_graph_cache import plain_path
from scripts import project_paths
from source.TrainingConfig import (
    ResolvedRunConfig, RunManifest, _decode, _digest, _encode, _identifier, _path,
    decode_resolved_run_config, decode_run_manifest,
    encode_resolved_run_config, encode_run_manifest,
)


_DIRECTORIES = ("state", "commits", "checkpoints", "records", "metrics", "attempts")
_TERMINAL = frozenset(("COMPLETED", "INTERRUPTED", "FAILED"))


class RunLockBusy(RuntimeError):
    """Another writer owns the OS lock."""


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @property
    def writer_lock(self) -> Path:
        return self.root / "state" / "writer.lock"

    @property
    def status(self) -> Path:
        return self.root / "state" / "status.json"


@dataclass(frozen=True)
class RunDefinition:
    layout: RunLayout
    config: ResolvedRunConfig
    manifest: RunManifest


@dataclass(frozen=True)
class RunStatus:
    schema_version: int
    run_id: str
    state: str
    attempt_id: str | None
    pid: int | None
    created_at: str
    updated_at: str
    error: str | None


@dataclass(frozen=True)
class RunDiagnosis:
    classification: str
    status: RunStatus | None
    detail: str | None = None


@dataclass(frozen=True)
class ResumeEvidence:
    schema_version: int
    run_id: str
    attempt_id: str
    previous_status: RunStatus
    head_generation: int
    head_commit_sha256: str


def _resume_evidence_name(attempt_id):
    _identifier(attempt_id, "attempt_id")
    return f"resume-{attempt_id}.json"


def _check_resume_evidence(evidence):
    _identifier(evidence.run_id, "run_id")
    _identifier(evidence.attempt_id, "attempt_id")
    _check_status(evidence.previous_status)
    _digest(evidence.head_commit_sha256, "resume HEAD commit")
    prior = evidence.previous_status
    if (evidence.schema_version != 1 or evidence.head_generation < 0
            or prior.run_id != evidence.run_id or prior.state not in {"RUNNING", "INTERRUPTED", "FAILED"}
            or prior.attempt_id.casefold() == evidence.attempt_id.casefold()):
        raise ValueError("Invalid resume evidence")


def _read_resume_evidence(path, run_id):
    _check_path(path, "file")
    size = path.stat().st_size
    if not 0 < size <= 16 * 1024:
        raise ValueError("Invalid resume evidence size")
    raw, _ = read_snapshot(path, expected_size=size, bounded=True)
    evidence = _decode(raw, ResumeEvidence, _check_resume_evidence)
    if (evidence.run_id != run_id or path.name != _resume_evidence_name(evidence.attempt_id)
            or _encode(evidence, ResumeEvidence, _check_resume_evidence) != raw):
        raise ValueError("Resume evidence identity or canonical bytes disagree")
    return evidence


def _check_path(path, kind):
    return plain_path(path.parent, path, kind)


def _output_root(runs_root, repo_root, config=None):
    root = _path(str(runs_root))
    repo = _check_path(_path(str(repo_root)), "directory")
    protected = [repo / name for name in
                 (project_paths.GALAXY, project_paths.CACHE, "references",
                  "source", "scripts", "tests", "docs", ".git")]
    containers = [repo]
    if config is not None:
        data = config.data_identity.locations
        data_root = _path(data.root)
        containers.append(data_root)
        protected.extend((data_root / project_paths.GALAXY, data_root / project_paths.CACHE,
                          _path(data.cache_dir), _path(data.quality_dir), _path(data.references)))
    for container in containers:
        if container.is_relative_to(root) or container.resolve().is_relative_to(root):
            raise ValueError(f"Run output overlaps protected container: {container}")
    for path in protected:
        for location in (path, path.resolve()):
            if location.is_relative_to(root) or root.is_relative_to(location):
                raise ValueError(f"Run output overlaps protected path: {path}")
    return root


def _layout(runs_root, run_id, repo_root):
    _identifier(run_id, "run_id")
    root = _output_root(runs_root, repo_root)
    path = _check_path(root / run_id, "directory")
    if path.resolve(strict=True).name != run_id:
        raise ValueError(f"Aliased run ID: {run_id}")
    return RunLayout(path)


def _read_bytes(path):
    _check_path(path, "file")
    return read_snapshot(path)[0]


def _bind(config, manifest, config_bytes):
    if (manifest.run_id != config.run_id or manifest.data_identity != config.data_identity
            or manifest.environment != config.environment
            or manifest.resolved_config_sha256 != hashlib.sha256(config_bytes).hexdigest()):
        raise ValueError("Manifest does not bind the resolved configuration")


def _read_definition(layout, repo_root):
    for name in _DIRECTORIES:
        _check_path(layout.root / name, "directory")
    _check_path(layout.writer_lock, "file")
    config_bytes = _read_bytes(layout.root / "config.json")
    manifest_bytes = _read_bytes(layout.root / "manifest.json")
    config = decode_resolved_run_config(config_bytes)
    manifest = decode_run_manifest(manifest_bytes)
    if (config_bytes != encode_resolved_run_config(config)
            or manifest_bytes != encode_run_manifest(manifest)):
        raise ValueError("Run definition is not canonical")
    _bind(config, manifest, config_bytes)
    if (config.run_id != layout.root.name
            or _output_root(config.output.runs_root, repo_root, config) != layout.root.parent):
        raise ValueError("Run definition does not match the layout")
    return RunDefinition(layout, config, manifest)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _check_status(status):
    _identifier(status.run_id, "run_id")
    if status.schema_version != 1 or status.state not in _TERMINAL | {"CREATED", "RUNNING"}:
        raise ValueError("Invalid run status version or state")
    for field in (status.created_at, status.updated_at):
        stamp = datetime.fromisoformat(field)
        if stamp.tzinfo != timezone.utc or stamp.isoformat(timespec="microseconds") != field:
            raise ValueError("Invalid run status timestamp")
    if status.updated_at < status.created_at:
        raise ValueError("Run status predates creation")
    if status.state == "CREATED":
        if status.attempt_id is not None or status.pid is not None or status.updated_at != status.created_at:
            raise ValueError("Invalid CREATED attempt, PID or timestamp")
    else:
        _identifier(status.attempt_id, "attempt_id")
        if status.pid is None or status.pid <= 0:
            raise ValueError("Invalid run writer PID")
    if status.error is not None and (status.state != "FAILED" or not status.error.strip()
                                     or len(status.error) > 2048):
        raise ValueError("Invalid run error diagnostic")


def _status_bytes(status):
    return _encode(status, RunStatus, _check_status)


def _read_status(layout):
    payload = _read_bytes(layout.status)
    status = _decode(payload, RunStatus, _check_status)
    if status.run_id != layout.root.name or _status_bytes(status) != payload:
        raise ValueError("Status is noncanonical or has a different run ID")
    return status


def read_run(runs_root: Path, run_id: str, *, repo_root: Path) -> RunDefinition:
    """Read the immutable configuration and manifest of an initialized run."""
    layout = _layout(runs_root, run_id, repo_root)
    _read_status(layout)
    return _read_definition(layout, repo_root)


def read_status(runs_root: Path, run_id: str, *, repo_root: Path) -> RunStatus:
    """Read a diagnostic snapshot without acquiring writer authority."""
    return _read_status(_layout(runs_root, run_id, repo_root))


def _cleanup(action, original):
    try:
        action()
    except BaseException as error:
        if original is None:
            raise
        original.add_note(f"Run store cleanup failed: {error!r}")


@contextmanager
def _writer(layout, *, create=False):
    import msvcrt

    path = _check_path(layout.writer_lock, None if create else "file")
    stream = path.open("x+b" if create else "r+b", buffering=0)
    try:
        identity = _check_reader_handle(path, stream)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RunLockBusy(f"Run writer lock is busy: {path}") from error
            raise
        lease = _WriterLease(layout, stream, identity)
        try:
            lease.check()
            yield lease
        finally:
            lease.active = False

            def unlock():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)

            _cleanup(unlock, sys.exception())
    finally:
        _cleanup(stream.close, sys.exception())


class _WriterLease:
    def __init__(self, layout, stream, identity):
        self.layout = layout
        self.stream = stream
        self.identity = identity
        self.active = True

    def check(self):
        if not self.active:
            raise RuntimeError("Run writer context is closed")
        path = _check_path(self.layout.writer_lock, "file")
        if _check_reader_handle(path, self.stream) != self.identity:
            raise ValueError(f"Run writer lock changed: {path}")


def _publish(lease, path, payload, *, initial, verify=None, before_install=None,
             after_install=None, on_temp_open=None):
    lease.check()
    _check_path(path, None if initial else "file")
    temporary = None
    try:
        stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                             suffix=".tmp", delete=False)
        temporary = Path(stream.name)
        try:
            if on_temp_open is not None:
                on_temp_open(stream)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            _cleanup(stream.close, sys.exception())
        if _read_bytes(temporary) != payload:
            raise ValueError(f"Run publication verification failed: {temporary}")
        if verify is not None:
            verify(temporary)
        lease.check()
        _check_path(path, None if initial else "file")
        if before_install is not None:
            before_install()
        if initial:
            # Windows rename fails if the destination appeared after validation.
            temporary.rename(path)
        else:
            os.replace(temporary, path)
        temporary = None
        if after_install is not None:
            after_install()
        if _read_bytes(path) != payload:
            raise ValueError(f"Published run file differs: {path}")
    finally:
        if temporary is not None:
            _cleanup(lambda: temporary.unlink(missing_ok=True), sys.exception())


class TrainingRunStore:
    """A writer session issued by create_run or lock_run."""

    def __init__(self, definition, lease, repo_root):
        self._definition = definition
        self._lease = lease
        self._owned_attempt = None
        self._repo_root = repo_root
        self._commit_tip = None

    @property
    def definition(self) -> RunDefinition:
        return self._definition

    def _checked_definition(self):
        self._lease.check()
        current = _read_definition(self.definition.layout, self._repo_root)
        if current != self.definition:
            raise ValueError("Run definition changed during writer context")
        return current

    def _require_running_attempt(self, attempt_id):
        self._lease.check()
        current = _read_status(self.definition.layout)
        if (current.state != "RUNNING" or current.attempt_id != attempt_id
                or self._owned_attempt != attempt_id or current.pid != os.getpid()):
            raise ValueError("Expected the active writer's RUNNING attempt")

    def _activate_resume(self, evidence, *, allow_failed, before_install):
        self._lease.check()
        layout = self.definition.layout
        prior = _read_status(layout)
        tip = self._commit_tip
        if (self._owned_attempt is not None or prior != evidence.previous_status
                or prior.state not in {"INTERRUPTED", "FAILED", "RUNNING"}
                or (prior.state == "FAILED" and allow_failed is not True)
                or tip is None or tip.decision.stop_reason is not None
                or (tip.head.generation, tip.head.commit.sha256) != (evidence.head_generation,
                                                                    evidence.head_commit_sha256)):
            raise ValueError("Resume activation requires the verified nonterminal chain and prior status")
        path = layout.status.parent / _resume_evidence_name(evidence.attempt_id)
        if _read_resume_evidence(path, prior.run_id) != evidence:
            raise ValueError("Resume evidence changed before activation")
        _check_path(layout.root / "attempts" / evidence.attempt_id, None)
        status = replace(prior, state="RUNNING", attempt_id=evidence.attempt_id, pid=os.getpid(),
                         updated_at=max(prior.updated_at, _now()), error=None)
        try:
            _publish(self._lease, layout.status, _status_bytes(status), initial=False,
                     before_install=before_install)
        except BaseException as error:
            try:
                if _read_status(layout) == status:
                    self._owned_attempt = evidence.attempt_id
            except BaseException as diagnosis:
                error.add_note(f"Could not determine whether resume status was installed: {diagnosis!r}")
            raise
        self._owned_attempt = evidence.attempt_id

    def start(self, attempt_id: str) -> RunStatus:
        self._lease.check()
        _identifier(attempt_id, "attempt_id")
        layout = self.definition.layout
        current = _read_status(layout)
        if current.state != "CREATED":
            raise ValueError("Only CREATED may transition to RUNNING")
        _check_path(layout.root / "attempts" / attempt_id, None)
        status = replace(current, state="RUNNING", attempt_id=attempt_id, pid=os.getpid(),
                         updated_at=max(current.updated_at, _now()))
        _publish(self._lease, layout.status, _status_bytes(status), initial=False)
        self._owned_attempt = attempt_id
        return status

    def finish(self, state: str, *, error: str | None = None) -> RunStatus:
        self._lease.check()
        layout = self.definition.layout
        current = _read_status(layout)
        if (type(state) is not str or state not in _TERMINAL or current.state != "RUNNING"
                or current.attempt_id != self._owned_attempt or current.pid != os.getpid()):
            raise ValueError("Expected an owned RUNNING attempt and a terminal state")
        status = replace(current, state=state, error=error, updated_at=max(current.updated_at, _now()))
        _publish(self._lease, layout.status, _status_bytes(status), initial=False)
        return status


@contextmanager
def create_run(config: ResolvedRunConfig, manifest: RunManifest, *,
               repo_root: Path) -> Iterator[TrainingRunStore]:
    """Initialize a fresh run and keep its writer lock through the caller's context."""
    config_bytes = encode_resolved_run_config(config)
    manifest_bytes = encode_run_manifest(manifest)
    _bind(config, manifest, config_bytes)
    if os.name != "nt":
        raise OSError("Training run writers require Windows")
    root = _output_root(config.output.runs_root, repo_root, config)
    if entry_type(root) is None:
        _check_path(root, None)
        root.mkdir(exist_ok=True)
    _check_path(root, "directory")
    run_dir = root / config.run_id
    run_dir.mkdir()
    layout = RunLayout(_check_path(run_dir, "directory"))
    (run_dir / "state").mkdir()
    with _writer(layout, create=True) as lease:
        for name in _DIRECTORIES[1:]:
            lease.check()
            (run_dir / name).mkdir()
        _publish(lease, run_dir / "config.json", config_bytes, initial=True)
        _publish(lease, run_dir / "manifest.json", manifest_bytes, initial=True)
        definition = _read_definition(layout, repo_root)
        now = _now()
        created = RunStatus(1, config.run_id, "CREATED", None, None, now, now, None)
        _publish(lease, layout.status, _status_bytes(created), initial=True)
        yield TrainingRunStore(definition, lease, repo_root)


@contextmanager
def lock_run(runs_root: Path, run_id: str, *, repo_root: Path) -> Iterator[TrainingRunStore]:
    """Acquire an initialized run's existing writer lock without recovery."""
    layout = _layout(runs_root, run_id, repo_root)
    # CREATED is the publication boundary. Never acquire a partially initialized run.
    _check_path(layout.status, "file")
    with _writer(layout) as lease:
        definition = _read_definition(layout, repo_root)
        _read_status(layout)
        yield TrainingRunStore(definition, lease, repo_root)


def diagnose_run(runs_root: Path, run_id: str, *, repo_root: Path) -> RunDiagnosis:
    """Classify a snapshot using OS lock acquisition, without granting resume authority."""
    try:
        try:
            with lock_run(runs_root, run_id, repo_root=repo_root) as store:
                status = _read_status(store.definition.layout)
                classification = "STALE_RUNNING" if status.state == "RUNNING" else status.state
                return RunDiagnosis(classification, status)
        except RunLockBusy:
            layout = _layout(runs_root, run_id, repo_root)
            _read_definition(layout, repo_root)
            status = _read_status(layout)
            classification = "ACTIVE_RUNNING" if status.state == "RUNNING" else status.state
            return RunDiagnosis(classification, status)
    except (OSError, ValueError, UnicodeError) as error:
        return RunDiagnosis("INVALID_OR_INCOMPLETE", None, str(error))
