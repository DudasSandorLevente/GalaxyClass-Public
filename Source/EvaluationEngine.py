"""Independent scientific evaluation of the verified held-out test split."""

from dataclasses import dataclass, replace
import math
from time import perf_counter
from typing import Literal

import torch

from Source.EvaluationCompatibility import (
    EVALUATOR_NUMERIC_PROFILE, EVALUATOR_POLICY_ID, EVALUATOR_POLICY_VERSION, EvaluationCompatibility,
)
from Source.EvaluationData import TestCoverage, open_test_pass
from Source.EvaluationModel import EvaluationContext, EvaluationRunIdentity
from Source.TrainingCheckpoint import _exact, capture_rng_state, restore_rng_state
from Source.TrainingConfig import collect_runtime_provenance
from Source.TrainingEngine import (
    ClassificationAggregator, ClassificationMetrics, LossAggregator, LossResult, LossSpec,
    _check_delivered_batch, compute_batch_loss,
)
from Source.TrainingLoaders import CacheActivity, _integer
from Source.TrainingRun import _with_cleanup


@dataclass(frozen=True)
class EvaluationResult:
    split: Literal["test"]
    run: EvaluationRunIdentity
    model_state_sha256: str
    test_fingerprint: str
    coverage: TestCoverage
    loss: LossResult
    metrics: ClassificationMetrics
    cache_activity: CacheActivity
    batch_size: int
    max_cached_batches: int
    elapsed_seconds: float
    samples_per_second: float
    compatibility: EvaluationCompatibility
    integrity_verified: Literal[True]


def _check_numeric(context):
    compatibility = context.compatibility
    if (compatibility.policy_id != EVALUATOR_POLICY_ID
            or compatibility.policy_version != EVALUATOR_POLICY_VERSION
            or compatibility.evaluator_numeric != EVALUATOR_NUMERIC_PROFILE
            or collect_runtime_provenance() != compatibility.evaluator_runtime
            or torch.is_autocast_enabled("cpu")):
        raise ValueError("Evaluator runtime or numeric profile changed")


def _check_data_identity(context):
    expected = context.run.data_identity
    inventory_only = replace(expected, preflight_mode="inventory_only",
                             locations=replace(expected.locations, full_batch_hash=False))
    if context.data.data_identity != inventory_only:
        raise ValueError("Evaluator data identity differs from the accepted run")


def _validate_test_batch(delivered, data, start):
    _check_delivered_batch(delivered)
    stop = start + len(delivered.samples)
    identities = tuple((sample.split, sample.position, sample.global_index) for sample in delivered.samples)
    expected = tuple(("test", position, int(data.indices[position]))
                     for position in range(start, min(stop, len(data.indices))))
    if identities != expected:
        raise ValueError("Unexpected test sample identity or order")
    graphs = delivered.graphs
    if bool((graphs.batch[1:] < graphs.batch[:-1]).any()):
        raise ValueError("Graph batch IDs must be in delivered sample order")
    labels = torch.as_tensor(data.labels[start:stop], dtype=torch.long, device="cpu")
    metadata = torch.from_numpy(data.metadata[start:stop])
    if not torch.equal(graphs.y, labels) or not torch.equal(graphs.metadata, metadata):
        raise ValueError("Test labels or metadata differ from authenticated sample order")
    return labels


def _consume(context, current, spec):
    data = context.data.test_data()
    loss = LossAggregator(spec)
    classification = ClassificationAggregator()
    accepted = 0

    for delivered in current:
        context._require_usable()
        labels = _validate_test_batch(delivered, data, accepted)
        graphs = delivered.graphs
        logits = context.model(graphs, graphs.metadata)
        batch_loss = compute_batch_loss(logits, labels, spec)
        stats = batch_loss.stats
        if (stats.target_weights is not None or len(stats.cross_entropies) != len(delivered.samples)
                or not math.isfinite(batch_loss.objective.item())
                or any(not math.isfinite(value) or value < 0 for value in stats.cross_entropies)):
            raise ValueError("Invalid unweighted test batch loss")
        predictions = logits.detach().argmax(dim=1)
        current.accept(delivered)
        loss.update(stats)
        classification.update_predictions(predictions, labels)
        accepted += len(delivered.samples)

    coverage = current.finish()
    loss_result = loss.result()
    metrics = classification.result()
    cache = current.cache_activity
    if (not (accepted == coverage.expected_samples == coverage.delivered_samples
             == coverage.accepted_samples == loss_result.cross_entropy.denominator
             == sum(map(sum, metrics.confusion_matrix)) == sum(item.support for item in metrics.per_class))
            or coverage.accepted_batches != coverage.expected_batches
            or loss_result.weighted_objective is not None
            or cache.counts.failed_loads != 0):
        raise ValueError("Test coverage, loss, classification or cache activity is inconsistent")
    return coverage, loss_result, metrics, cache


def _evaluate_pass(context, batch_size, max_cached_batches):
    primary = None
    try:
        with open_test_pass(context.data, batch_size=batch_size, max_cached_batches=max_cached_batches) as current:
            try:
                return _consume(context, current, LossSpec())
            except BaseException as error:
                primary = error
                raise
    except BaseException as cleanup:
        if primary is not None and cleanup is not primary:
            primary.add_note(f"Test pass cleanup also failed: {cleanup!r}")
            raise primary from None
        raise


def _restore_rng_if_changed(snapshot):
    if not _exact(capture_rng_state(), snapshot):
        restore_rng_state(snapshot)


@torch.no_grad()
def evaluate_test(context: EvaluationContext, *, batch_size: int,
                  max_cached_batches: int = 1) -> EvaluationResult:
    """Evaluate once under the supplied active leases, including final integrity checks."""
    if type(context) is not EvaluationContext:
        raise TypeError("Expected a verified EvaluationContext")
    context._require_usable()
    _integer("batch_size", batch_size, 1, 2**63 - 1)
    _integer("max_cached_batches", max_cached_batches, 1, 2**63 - 1)
    rng = capture_rng_state()
    try:
        _check_numeric(context)
        context.verify_model()
        _check_data_identity(context)
        started = perf_counter()
        coverage, loss, metrics, cache = _evaluate_pass(context, batch_size, max_cached_batches)
        context.verify_model()
        _check_numeric(context)
        _check_data_identity(context)
        context.verify_run()
        context.data.verify_inputs()
        if not _exact(capture_rng_state(), rng):
            raise ValueError("Evaluation changed the global RNG state")
        # This interval includes traversal, aggregation and final integrity checks.
        elapsed = perf_counter() - started
        return EvaluationResult("test", context.run, context.model_state_sha256,
                                context.data.data_identity.test.fingerprint, coverage, loss, metrics, cache,
                                batch_size, max_cached_batches, elapsed, coverage.accepted_samples / elapsed,
                                context.compatibility, True)
    except BaseException as error:
        context._invalidate()
        _with_cleanup(error, lambda: _restore_rng_if_changed(rng), "Evaluation RNG restoration also failed")
        raise
