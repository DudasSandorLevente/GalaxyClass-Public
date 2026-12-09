"""Deterministic model selection and scientific stopping for complete epochs."""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
import math
import re

from source.TrainingConfig import EarlyStoppingConfig
from source.TrainingEngine import SplitResult
from source.TrainingMetrics import CacheMetrics, SplitMetrics, _check_split, _close, _convert


class StopReason(StrEnum):
    EPOCH_LIMIT = "epoch_limit"
    EARLY_STOPPING = "early_stopping"


@dataclass(frozen=True)
class BestModelState:
    epoch: int
    macro_f1: Fraction
    cross_entropy: float


@dataclass(frozen=True)
class EarlyStoppingState:
    anchor: Fraction | None
    bad_epochs: int


@dataclass(frozen=True)
class DecisionState:
    completed_epoch: int | None
    best: BestModelState | None
    early_stopping: EarlyStoppingState
    stop_reason: StopReason | None
    policy: EarlyStoppingConfig
    epoch_limit: int


@dataclass(frozen=True)
class DecisionResult:
    state: DecisionState
    macro_f1: Fraction
    new_best: bool


def _check_settings(policy, epoch_limit):
    _convert(policy, EarlyStoppingConfig, "policy", decode=False)
    if type(epoch_limit) is not int or epoch_limit <= 0:
        raise ValueError("Expected a positive integer epoch limit")
    if policy.enabled:
        if (policy.patience is None or policy.patience <= 0 or policy.min_delta is None
                or re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?", policy.min_delta) is None):
            raise ValueError("Expected positive patience and canonical decimal min_delta")
    elif policy.patience is not None or policy.min_delta is not None:
        raise ValueError("Disabled early stopping requires null patience and min_delta")


def _stop_reason(epoch, bad_epochs, policy, epoch_limit):
    if policy.enabled and bad_epochs >= policy.patience:
        return StopReason.EARLY_STOPPING
    if epoch == epoch_limit - 1:
        return StopReason.EPOCH_LIMIT
    return None


def _is_score(score):
    return type(score) is Fraction and 0 <= score <= 1


def _check_state(state):
    if type(state) is not DecisionState or type(state.early_stopping) is not EarlyStoppingState:
        raise ValueError("Expected immutable decision and early stopping states")
    _check_settings(state.policy, state.epoch_limit)
    epoch, best, early = state.completed_epoch, state.best, state.early_stopping
    if type(early.bad_epochs) is not int or early.bad_epochs < 0:
        raise ValueError("Invalid bad epoch count")
    if epoch is None:
        if best is not None or early.anchor is not None or early.bad_epochs or state.stop_reason is not None:
            raise ValueError("Invalid initial decision state")
        return
    if type(epoch) is not int or not 0 <= epoch < state.epoch_limit:
        raise ValueError("Invalid completed epoch")
    if (type(best) is not BestModelState or type(best.epoch) is not int or not 0 <= best.epoch <= epoch
            or not _is_score(best.macro_f1) or type(best.cross_entropy) is not float
            or not math.isfinite(best.cross_entropy) or best.cross_entropy < 0):
        raise ValueError("Invalid best model state")
    policy = state.policy
    if policy.enabled:
        if (not _is_score(early.anchor) or early.anchor > best.macro_f1
                or best.macro_f1 - early.anchor > policy.exact_min_delta
                or early.bad_epochs > min(epoch, policy.patience)
                or best.epoch < epoch - early.bad_epochs
                or (best.epoch == epoch - early.bad_epochs and early.anchor != best.macro_f1)):
            raise ValueError("Invalid early stopping anchor or counter")
    elif early.anchor is not None or early.bad_epochs:
        raise ValueError("Disabled early stopping state must be empty")
    if state.stop_reason is not _stop_reason(epoch, early.bad_epochs, policy, state.epoch_limit):
        raise ValueError("Inconsistent decision stop reason")


def initial_decision(policy: EarlyStoppingConfig, *, epoch_limit: int) -> DecisionState:
    """Create the explicit state before epoch zero."""
    _check_settings(policy, epoch_limit)
    return DecisionState(None, None, EarlyStoppingState(None, 0), None, policy, epoch_limit)


def _validation_score(validation):
    # Apply the existing scalar, coverage, loss, classification and cache contracts.
    _convert(validation, SplitResult, "validation", decode=False)
    activity = validation.cache_activity
    _check_split(SplitMetrics(validation.split, validation.coverage,
                              CacheMetrics(activity.initial, activity.final, activity.counts, activity.hit_rate),
                              validation.loss, validation.metrics), "validation")
    matrix = validation.metrics.confusion_matrix
    scores = []
    for index, (row, column) in enumerate(zip(matrix, zip(*matrix), strict=True)):
        denominator = sum(row) + sum(column)
        scores.append(Fraction(2 * row[index], denominator) if denominator else Fraction(0))
    exact = sum(scores) / len(matrix)
    if not _close(validation.metrics.macro_f1.value, float(exact)):
        raise ValueError("Validation macro F1 disagrees with exact confusion matrix score")
    return exact


def update_decision(previous: DecisionState, validation: SplitResult, policy: EarlyStoppingConfig,
                    *, epoch: int, epoch_limit: int) -> DecisionResult:
    """Evaluate an epoch; the caller owns the acceptance and publication boundary."""
    _check_state(previous)
    _check_settings(policy, epoch_limit)
    if policy != previous.policy or epoch_limit != previous.epoch_limit:
        raise ValueError("Decision settings changed")
    if previous.stop_reason is not None:
        raise ValueError("Decision state is terminal")
    expected = 0 if previous.completed_epoch is None else previous.completed_epoch + 1
    if type(epoch) is not int or epoch != expected or epoch >= epoch_limit:
        raise ValueError(f"Expected contiguous epoch {expected} within the epoch limit")

    score = _validation_score(validation)
    ce = validation.loss.cross_entropy.value
    best = previous.best
    new_best = best is None or (score, -ce) > (best.macro_f1, -best.cross_entropy)
    if new_best:
        best = BestModelState(epoch, score, ce)

    early = previous.early_stopping
    if policy.enabled:
        if early.anchor is None or score - early.anchor > policy.exact_min_delta:
            early = EarlyStoppingState(score, 0)
        else:
            early = EarlyStoppingState(early.anchor, early.bad_epochs + 1)
    reason = _stop_reason(epoch, early.bad_epochs, policy, epoch_limit)
    return DecisionResult(DecisionState(epoch, best, early, reason, policy, epoch_limit), score, new_best)


@dataclass(frozen=True)
class _FractionRecord:
    numerator: int
    denominator: int

    @classmethod
    def from_fraction(cls, score):
        return cls(score.numerator, score.denominator)

    def to_fraction(self):
        if self.denominator <= 0 or math.gcd(self.numerator, self.denominator) != 1:
            raise ValueError("Expected a canonical reduced fraction with positive denominator")
        return Fraction(self.numerator, self.denominator)


@dataclass(frozen=True)
class _BestRecord:
    epoch: int
    macro_f1: _FractionRecord
    cross_entropy: float


@dataclass(frozen=True)
class _EarlyRecord:
    anchor: _FractionRecord | None
    bad_epochs: int


@dataclass(frozen=True)
class _DecisionRecord:
    schema_version: int
    completed_epoch: int | None
    best: _BestRecord | None
    early_stopping: _EarlyRecord
    stop_reason: str | None
    policy: EarlyStoppingConfig
    epoch_limit: int


def decision_to_primitives(state: DecisionState) -> dict:
    """Return a versioned tree of primitive checkpoint values."""
    _check_state(state)
    best, early = state.best, state.early_stopping
    record = _DecisionRecord(
        1, state.completed_epoch,
        None if best is None else _BestRecord(best.epoch, _FractionRecord.from_fraction(best.macro_f1),
                                              best.cross_entropy),
        _EarlyRecord(None if early.anchor is None else _FractionRecord.from_fraction(early.anchor),
                     early.bad_epochs),
        None if state.stop_reason is None else state.stop_reason.value, state.policy, state.epoch_limit,
    )
    return _convert(record, _DecisionRecord, "decision", decode=False)


def decision_from_primitives(payload: dict) -> DecisionState:
    """Validate and restore a decision state without checkpoint I/O."""
    record = _convert(payload, _DecisionRecord, "decision", decode=True)
    if record.schema_version != 1:
        raise ValueError("Unsupported decision state schema version")
    best, early = record.best, record.early_stopping
    if best is not None and type(payload["best"]["cross_entropy"]) is not float:
        raise ValueError("Decision cross entropy must be a float")
    state = DecisionState(
        record.completed_epoch,
        None if best is None else BestModelState(best.epoch, best.macro_f1.to_fraction(), best.cross_entropy),
        EarlyStoppingState(None if early.anchor is None else early.anchor.to_fraction(), early.bad_epochs),
        None if record.stop_reason is None else StopReason(record.stop_reason), record.policy, record.epoch_limit,
    )
    _check_state(state)
    return state
