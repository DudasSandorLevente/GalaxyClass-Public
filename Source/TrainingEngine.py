"""Numerical components for CPU GalaxyGNN classification."""

from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy


_CLASSES = 10


def _finite_real(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class LossSpec:
    """Validate weight representation. Train provenance is the caller's responsibility."""

    class_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        weights = self.class_weights
        if weights is None:
            return
        if not isinstance(weights, tuple):
            raise TypeError("class_weights must be a tuple or None")
        if len(weights) != _CLASSES or not all(_finite_real(w) and w > 0 for w in weights):
            raise ValueError("Expected ten positive finite class weights")
        converted = torch.tensor(weights, dtype=torch.float32, device="cpu")
        if not bool((torch.isfinite(converted) & (converted > 0)).all()):
            raise ValueError("Class weights must stay positive and finite in float32")


@dataclass(frozen=True)
class BatchLossStats:
    cross_entropies: tuple[float, ...]
    target_weights: tuple[float, ...] | None


@dataclass(frozen=True)
class BatchLoss:
    objective: Tensor
    stats: BatchLossStats


def _class_ids(values, name):
    if not isinstance(values, Tensor) or values.device.type != "cpu" or values.dtype != torch.long:
        raise ValueError(f"{name} must be a CPU long tensor")
    if values.ndim != 1 or not values.numel():
        raise ValueError(f"{name} must have nonempty shape (B,)")
    if not bool(((values >= 0) & (values < _CLASSES)).all()):
        raise ValueError(f"{name} must be in [0, 9]")


def _classification_inputs(logits, labels):
    _class_ids(labels, "labels")
    if not isinstance(logits, Tensor) or logits.device.type != "cpu" or logits.dtype != torch.float32:
        raise ValueError("Logits must be a CPU float32 tensor")
    if logits.shape != (labels.numel(), _CLASSES):
        raise ValueError("Logits must have shape (B, 10)")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Logits must be finite")


def compute_batch_loss(logits: Tensor, labels: Tensor, spec: LossSpec = LossSpec()) -> BatchLoss:
    """Compute a differentiable batch objective and independent ordered statistics."""
    if not isinstance(spec, LossSpec):
        raise TypeError("Expected a LossSpec")
    _classification_inputs(logits, labels)
    ce = cross_entropy(logits, labels, reduction="none")
    if not bool(torch.isfinite(ce).all()):
        raise ValueError("Cross entropy must be finite")
    targets = None
    if spec.class_weights is None:
        objective = ce.double().mean()
    else:
        weights = torch.tensor(spec.class_weights, device="cpu", dtype=torch.float32)
        targets = weights[labels].double()
        objective = (ce.double() * targets).sum() / targets.sum()
    if not bool(torch.isfinite(objective)):
        raise ValueError("Batch objective must be finite")
    return BatchLoss(objective, BatchLossStats(tuple(ce.detach().tolist()),
                                              None if targets is None else tuple(targets.tolist())))


@dataclass(frozen=True)
class LossTotal:
    numerator: float
    denominator: float

    @property
    def value(self) -> float:
        return self.numerator / self.denominator


@dataclass(frozen=True)
class LossResult:
    cross_entropy: LossTotal
    weighted_objective: LossTotal | None


class LossAggregator:
    """Accumulate detached statistics in sample order after batch acceptance."""

    def __init__(self, spec: LossSpec = LossSpec()):
        if not isinstance(spec, LossSpec):
            raise TypeError("Expected a LossSpec")
        self._weighted = spec.class_weights is not None
        self._total = self._weighted_sum = self._weight_total = 0.0
        self._count = 0

    def update(self, stats: BatchLossStats) -> None:
        if not isinstance(stats, BatchLossStats):
            raise TypeError("Expected BatchLossStats")
        losses, weights = stats.cross_entropies, stats.target_weights
        if not isinstance(losses, tuple) or not losses or not all(_finite_real(v) and v >= 0 for v in losses):
            raise ValueError("Expected nonempty finite nonnegative cross entropies")
        if self._weighted != (weights is not None):
            raise ValueError("Batch weighting does not match the loss aggregator")
        if weights is not None and (not isinstance(weights, tuple) or len(weights) != len(losses)
                                    or not all(_finite_real(w) and w > 0 for w in weights)):
            raise ValueError("Expected one positive finite weight per sample")
        total, weighted_sum, weight_total = self._total, self._weighted_sum, self._weight_total
        for value in losses:
            total += float(value)
        if weights is not None:
            for value, weight in zip(losses, weights, strict=True):
                weighted_sum += float(value) * float(weight)
                weight_total += float(weight)
        if not all(map(math.isfinite, (total, weighted_sum, weight_total))):
            raise ValueError("Aggregated loss must be finite")
        self._total, self._weighted_sum, self._weight_total = total, weighted_sum, weight_total
        self._count += len(losses)

    def result(self) -> LossResult:
        if not self._count:
            raise ValueError("Cannot summarize an empty loss aggregation")
        return LossResult(LossTotal(self._total, float(self._count)),
                          LossTotal(self._weighted_sum, self._weight_total) if self._weighted else None)


@dataclass(frozen=True)
class MetricValue:
    value: float
    valid: bool


@dataclass(frozen=True)
class ClassMetrics:
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    support: int


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion_matrix: tuple[tuple[int, ...], ...]
    accuracy: MetricValue
    per_class: tuple[ClassMetrics, ...]
    macro_f1: MetricValue
    balanced_accuracy: MetricValue


def _ratio(numerator, denominator):
    return MetricValue(numerator / denominator if denominator else 0.0, bool(denominator))


class ClassificationAggregator:
    """Accumulate classification counts for accepted samples."""

    def __init__(self):
        self._counts = (0,) * (_CLASSES * _CLASSES)

    def update(self, logits: Tensor, labels: Tensor) -> None:
        _classification_inputs(logits, labels)
        self.update_predictions(logits.detach().argmax(dim=1), labels)

    def update_predictions(self, predictions: Tensor, labels: Tensor) -> None:
        _class_ids(labels, "labels")
        _class_ids(predictions, "predictions")
        if predictions.shape != labels.shape:
            raise ValueError("Predictions and labels must have the same shape")
        counts = torch.bincount(labels * _CLASSES + predictions, minlength=len(self._counts)).tolist()
        self._counts = tuple(a + b for a, b in zip(self._counts, counts, strict=True))

    def result(self) -> ClassificationMetrics:
        total = sum(self._counts)
        if not total:
            raise ValueError("Cannot summarize an empty classification aggregation")
        matrix = tuple(self._counts[i:i + _CLASSES] for i in range(0, len(self._counts), _CLASSES))
        per_class = []
        correct = 0
        for i, (row, column) in enumerate(zip(matrix, zip(*matrix), strict=True)):
            true_positive = row[i]
            support, predicted = sum(row), sum(column)
            correct += true_positive
            per_class.append(ClassMetrics(_ratio(true_positive, predicted), _ratio(true_positive, support),
                                          _ratio(2 * true_positive, support + predicted), support))
        recalls = [item.recall.value for item in per_class if item.support]
        return ClassificationMetrics(matrix, _ratio(correct, total), tuple(per_class),
                                     _ratio(math.fsum(item.f1.value for item in per_class), _CLASSES),
                                     _ratio(math.fsum(recalls), len(recalls)))
