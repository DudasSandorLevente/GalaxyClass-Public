"""Application pipeline for a single verified evaluation and immutable report."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from Source.EvaluationCompatibility import EVALUATOR_NUMERIC_PROFILE
from Source.EvaluationEngine import evaluate_test
from Source.EvaluationModel import EvaluationRunReference, open_evaluation
from Source.EvaluationReport import build_evaluation_report
from Source.EvaluationReportStore import PublishedEvaluationReport, _output_path, publish_evaluation_report
from Source.TrainingConfig import _digest, _path, collect_runtime_provenance
from Source.TrainingLoaders import _integer
from Source.TrainingMetrics import _identifier


@dataclass(frozen=True)
class EvaluationOutcome:
    evaluation_id: str
    run_id: str
    best_epoch: int
    accepted_samples: int
    publication: PublishedEvaluationReport


def run_evaluation(runs_root: Path, run_id: str, *, repo_root: Path, output_root: Path,
                   reference_sha256: str, expected_run: EvaluationRunReference, batch_size: int = 4,
                   max_cached_batches: int = 1, evaluation_id: str | None = None) -> EvaluationOutcome:
    """Evaluate and publish under both locks. The caller configures process numerics."""
    _identifier(run_id, "run ID")
    _digest(reference_sha256, "independent data reference")
    if type(expected_run) is not EvaluationRunReference:
        raise TypeError("Expected independent run references")
    _integer("batch_size", batch_size, 1, 2**63 - 1)
    _integer("max_cached_batches", max_cached_batches, 1, 2**63 - 1)
    evaluation_id = uuid4().hex if evaluation_id is None else evaluation_id
    runs_root, repo_root = _path(str(runs_root)), _path(str(repo_root))
    _output_path(output_root, runs_root, repo_root, run_id, evaluation_id)
    if collect_runtime_provenance().numeric != EVALUATOR_NUMERIC_PROFILE:
        raise ValueError("Unsupported evaluator numeric profile")

    publication = None
    primary = None
    started = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    try:
        with open_evaluation(runs_root, run_id, repo_root=repo_root, reference_sha256=reference_sha256,
                             expected_run=expected_run) as context:
            try:
                _output_path(output_root, context.runs_root, context.repo_root, run_id, evaluation_id,
                             data=context.run.data_identity.locations)
                result = evaluate_test(context, batch_size=batch_size, max_cached_batches=max_cached_batches)
                completed = datetime.now(timezone.utc).isoformat(timespec="microseconds")
                report = build_evaluation_report(context, result, evaluation_id=evaluation_id, started_at=started,
                                                 completed_at=completed, expected_run=expected_run)
                publication = publish_evaluation_report(context, report, output_root=output_root)
                outcome = EvaluationOutcome(evaluation_id, run_id, report.model.best_epoch,
                                            report.coverage.accepted_samples, publication)
            except BaseException as error:
                primary = error
                raise
    except BaseException as error:
        if publication is not None:
            error.add_note(f"Evaluation publication state: PUBLISHED; report: {publication.path}")
        if primary is not None and error is not primary:
            primary.add_note(f"Evaluation context cleanup also failed: {error!r}")
            if publication is not None:
                primary.add_note(f"Evaluation publication state: PUBLISHED; report: {publication.path}")
            raise primary from None
        raise
    return outcome
