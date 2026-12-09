"""Publish a verified evaluation report at one Windows no-replace commit point."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile

from scripts import project_paths
from scripts.graph_cache_integrity import entry_type, read_snapshot
from scripts.validate_graph_cache import plain_path
from Source.EvaluationModel import EvaluationContext
from Source.EvaluationReport import (
    EvaluationReport, _context_identity, decode_evaluation_report, encode_evaluation_report,
)
from Source.TrainingConfig import _path
from Source.TrainingMetrics import _identifier
from Source.TrainingRun import _with_cleanup
from Source.TrainingRunStore import _output_root


@dataclass(frozen=True)
class PublishedEvaluationReport:
    path: Path
    size_bytes: int
    sha256: str


def _probe(path, kind):
    present = entry_type(path) is not None
    plain_path(path.parent, path, kind if present else None)
    return present


def _directory(path):
    if not _probe(path, "directory"):
        try:
            path.mkdir()
        except FileExistsError:
            pass
    return _entry_id(path, "directory")


def _entry_id(path, kind):
    stat = plain_path(path.parent, path, kind).lstat()
    return _stat_id(stat)


def _stat_id(stat):
    if not stat.st_ino:
        raise ValueError("Missing physical publication identity")
    return stat.st_dev, stat.st_ino


def _output_path(output_root, runs_root, repo_root, run_id, evaluation_id, *, data=None):
    """Check a prospective output path without writing or following aliases."""
    _identifier(run_id, "run ID")
    _identifier(evaluation_id, "evaluation ID")
    output = _output_root(output_root, repo_root)
    protected = [runs_root, repo_root / project_paths.RUNS, repo_root / ".venv", repo_root / ".agents",
                 repo_root / ".codex", repo_root / ".aws", repo_root / "Save"]
    if data is not None:
        protected.extend(_path(name) for name in (data.root, data.references, data.cache_dir, data.quality_dir))
    for root in protected:
        for location in (root, root.resolve()):
            if output.is_relative_to(location) or location.is_relative_to(output):
                raise ValueError(f"Evaluation output overlaps protected path: {location}")
    directory = output / run_id
    target = directory / (evaluation_id + ".json")
    if _probe(output, "directory") and _probe(directory, "directory"):
        if directory.resolve(strict=True).name != run_id:
            raise ValueError("Aliased evaluation run directory")
        if _probe(target, "file"):
            raise FileExistsError(f"Evaluation report already exists: {target}")
    return target


def _read_report(path, expected_id, size, digest):
    plain_path(path.parent, path, "file")
    payload, _ = read_snapshot(path, digest, expected_size=size, bounded=True, expected_identity=expected_id)
    return decode_evaluation_report(payload)


def _write_report(stream, payload):
    if stream.write(payload) != len(payload):
        raise OSError("Incomplete evaluation report write")
    stream.flush()
    os.fsync(stream.fileno())


def _install_report(temporary, target):
    # Windows refuses to replace an existing destination, including a racing one.
    temporary.rename(target)


def _publication_state(temporary, target, file_id, attempted, committed):
    if committed:
        return "PUBLISHED"
    if not attempted:
        return "NOT_PUBLISHED"
    try:
        if _probe(target, "file") and _entry_id(target, "file") == file_id:
            return "PUBLISHED"
        if _probe(temporary, "file") and _entry_id(temporary, "file") == file_id:
            return "NOT_PUBLISHED"
    except (Exception, KeyboardInterrupt):
        pass
    return "UNKNOWN"


def _remove_owned_temp(path, file_id, parent_id):
    if (_entry_id(path.parent, "directory") == parent_id
            and _probe(path, "file") and _entry_id(path, "file") == file_id):
        path.unlink()


def publish_evaluation_report(context: EvaluationContext, report: EvaluationReport, *,
                              output_root: Path) -> PublishedEvaluationReport:
    """Commit a complete bound report while the evaluator holds both leases."""
    if os.name != "nt":
        raise RuntimeError("Evaluation publication requires Windows no-replace rename")
    payload = encode_evaluation_report(report)
    actual = _context_identity(context, report.run.external_reference)
    if (report.run_id != context.run.run_id or actual != (report.run, report.model, report.data, report.provenance)):
        raise ValueError("Report identity differs from the active evaluation context")
    target = _output_path(output_root, context.runs_root, context.repo_root, report.run_id,
                          report.evaluation_id, data=report.data.identity.locations)
    digest = hashlib.sha256(payload).hexdigest()
    publication = PublishedEvaluationReport(target, len(payload), digest)
    temporary = file_id = parent_id = None
    attempted = committed = False
    try:
        output_id = _directory(target.parent.parent)
        parent_id = _directory(target.parent)
        if target.parent.resolve(strict=True).name != report.run_id:
            raise ValueError("Aliased evaluation run directory")
        stream = tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                             suffix=".tmp", delete=False)
        try:
            temporary = Path(stream.name)
            file_id = _stat_id(os.fstat(stream.fileno()))
            _write_report(stream, payload)
        except BaseException as error:
            _with_cleanup(error, stream.close, "Evaluation temp close also failed")
            raise
        else:
            stream.close()
        if _read_report(temporary, file_id, len(payload), digest) != report:
            raise ValueError("Temporary evaluation report differs after canonical readback")

        context.verify_model()
        context.verify_run()
        context.data.verify_inputs()
        if (_entry_id(target.parent.parent, "directory") != output_id
                or _entry_id(target.parent, "directory") != parent_id
                or _entry_id(temporary, "file") != file_id):
            raise ValueError("Evaluation output identity changed before publication")
        attempted = True
        _install_report(temporary, target)
        committed = True
        if (_entry_id(target.parent, "directory") != parent_id
                or _read_report(target, file_id, len(payload), digest) != report):
            raise ValueError("Published evaluation report differs after canonical readback")
        return publication
    except BaseException as error:
        state = _publication_state(temporary, target, file_id, attempted, committed)
        error.add_note(f"Evaluation publication state: {state}; report: {target}")
        if temporary is not None and file_id is not None and not committed:
            _with_cleanup(error, lambda: _remove_owned_temp(temporary, file_id, parent_id),
                          "Evaluation temp cleanup also failed")
        raise
