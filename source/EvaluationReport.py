"""Canonical v1 scientific report for a completed held-out test evaluation."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib

from source.CachedGalaxyDataset import CacheStats
from source.EvaluationCompatibility import (
    EVALUATOR_POLICY_ID, EVALUATOR_POLICY_VERSION, relevant_sources,
    EvaluationCompatibility, _check_runtime_compatibility, _check_source_compatibility,
)
from source.EvaluationData import TestCoverage
from source.EvaluationEngine import EvaluationResult
from source.EvaluationModel import EvaluationContext, EvaluationRunReference
from source.TrainingCommit import CommittedHead, FileReference, _check_head, _check_reference
from source.TrainingConfig import (
    DataIdentity, SourceFile, _check_identity, _check_runtime, _check_source, _decode, _digest, _encode,
)
from source.TrainingEngine import ClassificationMetrics
from source.TrainingLoaders import _integer
from source.TrainingMetrics import _check_classification, _close, _identifier


# Two full source/runtime inventories plus fixed-size scientific fields.
MAX_EVALUATION_REPORT_BYTES = 1024 * 1024
_MEASUREMENT = "test_traversal_through_final_integrity_checks"


@dataclass(frozen=True)
class ReportRun:
    resolved_config_sha256: str
    manifest_sha256: str
    head_sha256: str
    head_commit_id: str
    head: CommittedHead
    stop_reason: str
    external_reference: EvaluationRunReference


@dataclass(frozen=True)
class ReportModel:
    best_epoch: int
    best_checkpoint_id: str
    best_checkpoint: FileReference
    best_commit_id: str
    best_commit: FileReference
    last_checkpoint_id: str
    last_checkpoint: FileReference
    state_sha256: str


@dataclass(frozen=True)
class ReportData:
    identity: DataIdentity
    test_fingerprint: str
    evaluator_verification: str


@dataclass(frozen=True)
class ReportProvenance:
    compatibility: EvaluationCompatibility
    relevant_sources: tuple[SourceFile, ...]


@dataclass(frozen=True)
class ReportConfig:
    batch_size: int
    max_cached_batches: int


@dataclass(frozen=True)
class ReportLoss:
    numerator: float
    denominator: float
    mean: float


@dataclass(frozen=True)
class ReportCacheActivity:
    counts: CacheStats
    hit_ratio: float


@dataclass(frozen=True)
class ReportRuntime:
    measurement: str
    elapsed_seconds: float
    samples_per_second: float


@dataclass(frozen=True)
class ReportIntegrity:
    external_reference_verified: bool
    compatibility_verified: bool
    evaluation_verified: bool


@dataclass(frozen=True)
class EvaluationReport:
    schema_version: int
    evaluation_id: str
    run_id: str
    split: str
    started_at: str
    completed_at: str
    run: ReportRun
    model: ReportModel
    data: ReportData
    provenance: ReportProvenance
    evaluation_config: ReportConfig
    coverage: TestCoverage
    loss: ReportLoss
    metrics: ClassificationMetrics
    cache_activity: ReportCacheActivity
    runtime: ReportRuntime
    integrity: ReportIntegrity


def _utc_stamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo != timezone.utc or stamp.isoformat(timespec="microseconds") != value:
        raise ValueError("Expected canonical UTC evaluation timestamp")
    return stamp


def _check_run(report):
    run, model, head = report.run, report.model, report.run.head
    _check_head(head)
    for digest, name in ((run.resolved_config_sha256, "resolved config"), (run.manifest_sha256, "manifest"),
                         (run.head_sha256, "HEAD"), (model.state_sha256, "model state")):
        _digest(digest, name)
    _check_reference(head.commit, "commits", run.head_commit_id)
    _identifier(model.best_checkpoint_id, "best checkpoint ID")
    _identifier(model.last_checkpoint_id, "last checkpoint ID")
    _check_reference(model.best_commit, "commits", model.best_commit_id)
    _check_reference(model.best_checkpoint, "checkpoints", model.best_commit_id)
    _check_reference(model.last_checkpoint, "checkpoints", run.head_commit_id)
    same_epoch = model.best_epoch == head.completed_epoch
    if (head.run_id != report.run_id or head.generation == 0
            or run.stop_reason not in ("early_stopping", "epoch_limit")
            or model.best_epoch != head.best_epoch or model.best_checkpoint != head.best_checkpoint
            or model.last_checkpoint != head.last_checkpoint
            or same_epoch != (model.best_commit == head.commit)
            or same_epoch != (model.best_checkpoint == model.last_checkpoint)
            or same_epoch != (model.best_checkpoint_id == model.last_checkpoint_id)):
        raise ValueError("Inconsistent report run or best/last checkpoint binding")
    if hashlib.sha256(_encode(head, CommittedHead, _check_head)).hexdigest() != run.head_sha256:
        raise ValueError("Report HEAD snapshot digest mismatch")
    if run.external_reference != EvaluationRunReference(run.manifest_sha256, run.head_sha256,
                                                       model.best_checkpoint.sha256):
        raise ValueError("Report external run reference mismatch")


def _relevant_sources(compatibility, identity):
    paths = relevant_sources(identity)
    return tuple(file for file in compatibility.evaluator_source.files if file.path in paths)


def _check_provenance(provenance, identity):
    compatibility = provenance.compatibility
    if (compatibility.policy_id, compatibility.policy_version) != (EVALUATOR_POLICY_ID, EVALUATOR_POLICY_VERSION):
        raise ValueError("Unsupported report compatibility policy")
    _check_source(compatibility.training_source)
    _check_source(compatibility.evaluator_source)
    _check_source_compatibility(compatibility.training_source, compatibility.evaluator_source, identity)
    if provenance.relevant_sources != _relevant_sources(compatibility, identity):
        raise ValueError("Report relevant source inventory mismatch")
    training, evaluator = compatibility.training_runtime, compatibility.evaluator_runtime
    _check_runtime(training)
    _check_runtime(evaluator)
    if evaluator.numeric != compatibility.evaluator_numeric:
        raise ValueError("Inconsistent report evaluator numeric profile")
    # The runner has already checked the installed environment against the pinned
    # inventory. The portable decoder checks consistency of the recorded profiles.
    _check_runtime_compatibility(training, evaluator, evaluator.packages)


def _check_results(report):
    config, coverage = report.evaluation_config, report.coverage
    _integer("batch_size", config.batch_size, 1, 2**63 - 1)
    _integer("max_cached_batches", config.max_cached_batches, 1, 2**63 - 1)
    _digest(coverage.order_sha256, "test order")
    samples = report.data.identity.test.graphs
    expected_batches = (samples + config.batch_size - 1) // config.batch_size
    if coverage[:5] != (samples, samples, samples, expected_batches, expected_batches):
        raise ValueError("Incomplete report coverage")
    loss = report.loss
    if loss.denominator != samples or loss.numerator < 0 or not _close(loss.mean, loss.numerator / samples):
        raise ValueError("Inconsistent unweighted report loss")
    _check_classification(report.metrics, samples)
    counts, ratio = report.cache_activity.counts, report.cache_activity.hit_ratio
    if (min(counts) < 0 or counts.failed_loads != 0 or counts.misses != counts.successful_loads
            or counts.hits + counts.misses != samples
            or not report.data.identity.test.batches <= counts.successful_loads <= samples
            or not _close(ratio, counts.hits / samples)):
        raise ValueError("Inconsistent report cache counters")
    runtime = report.runtime
    if (runtime.measurement != _MEASUREMENT or runtime.elapsed_seconds <= 0
            or not _close(runtime.samples_per_second, samples / runtime.elapsed_seconds)):
        raise ValueError("Inconsistent report runtime or throughput")


def _check_report(report):
    if report.schema_version != 1 or report.split != "test":
        raise ValueError("Unsupported evaluation report version or split")
    _identifier(report.evaluation_id, "evaluation ID")
    _identifier(report.run_id, "run ID")
    if _utc_stamp(report.completed_at) < _utc_stamp(report.started_at):
        raise ValueError("Evaluation completion predates start")
    if report.integrity != ReportIntegrity(True, True, True):
        raise ValueError("Evaluation report requires verified integrity")
    _check_run(report)
    _check_identity(report.data.identity)
    if (report.data.evaluator_verification != "inventory_and_consumed_batch_hashes"
            or report.data.test_fingerprint != report.data.identity.test.fingerprint):
        raise ValueError("Inconsistent report test data identity")
    _check_provenance(report.provenance, report.data.identity)
    _check_results(report)


def encode_evaluation_report(report: EvaluationReport) -> bytes:
    payload = _encode(report, EvaluationReport, _check_report)
    if len(payload) > MAX_EVALUATION_REPORT_BYTES:
        raise ValueError("Evaluation report exceeds the v1 byte limit")
    return payload


def decode_evaluation_report(payload: bytes) -> EvaluationReport:
    if type(payload) is not bytes:
        raise TypeError("Expected evaluation report bytes")
    if not 0 < len(payload) <= MAX_EVALUATION_REPORT_BYTES:
        raise ValueError("Invalid evaluation report size")
    report = _decode(payload, EvaluationReport, _check_report)
    if encode_evaluation_report(report) != payload:
        raise ValueError("Noncanonical evaluation report")
    return report


def _context_identity(context, expected_run):
    if type(context) is not EvaluationContext:
        raise TypeError("Expected a verified EvaluationContext")
    if type(expected_run) is not EvaluationRunReference:
        raise TypeError("Expected independent run references")
    context._require_usable()
    identity = context.run
    accepted = EvaluationRunReference(identity.manifest_sha256, identity.head_sha256, identity.best_checkpoint.sha256)
    if expected_run != accepted:
        raise ValueError("Independent run reference differs from verified evaluation context")
    data = identity.data_identity
    observed = replace(data, preflight_mode="inventory_only",
                       locations=replace(data.locations, full_batch_hash=False))
    if context.data.data_identity != observed:
        raise ValueError("Evaluation data differs from verified run identity")
    return (
        ReportRun(identity.resolved_config_sha256, identity.manifest_sha256, identity.head_sha256,
                  identity.head_commit_id, identity.head, identity.stop_reason, expected_run),
        ReportModel(identity.best_epoch, identity.best_checkpoint_id, identity.best_checkpoint,
                    identity.best_commit_id, identity.best_commit, identity.last_checkpoint_id,
                    identity.head.last_checkpoint, context.model_state_sha256),
        ReportData(data, data.test.fingerprint, "inventory_and_consumed_batch_hashes"),
        ReportProvenance(context.compatibility, _relevant_sources(context.compatibility, data)),
    )


def build_evaluation_report(context: EvaluationContext, result: EvaluationResult, *,
                            evaluation_id: str, started_at: str, completed_at: str,
                            expected_run: EvaluationRunReference) -> EvaluationReport:
    run, model, data, provenance = _context_identity(context, expected_run)
    if (type(result) is not EvaluationResult or result.integrity_verified is not True or result.split != "test"
            or result.run != context.run or result.model_state_sha256 != model.state_sha256
            or result.test_fingerprint != data.test_fingerprint or result.compatibility != context.compatibility
            or result.loss.weighted_objective is not None):
        raise ValueError("Result does not belong to the verified held-out evaluation context")
    total = result.loss.cross_entropy
    if total.denominator <= 0:
        raise ValueError("Invalid test loss denominator")
    report = EvaluationReport(
        1, evaluation_id, context.run.run_id, "test", started_at, completed_at,
        run, model, data, provenance, ReportConfig(result.batch_size, result.max_cached_batches),
        result.coverage, ReportLoss(total.numerator, total.denominator, total.value), result.metrics,
        ReportCacheActivity(result.cache_activity.counts, result.cache_activity.hit_rate),
        ReportRuntime(_MEASUREMENT, result.elapsed_seconds, result.samples_per_second),
        ReportIntegrity(True, True, True),
    )
    _check_report(report)
    return report
