from dataclasses import FrozenInstanceError
import gc
import math
import weakref

import pytest
import torch
import torch.nn.functional as F

from Source.TrainingEngine import (
    BatchLossStats, ClassificationAggregator, LossAggregator, LossSpec, compute_batch_loss,
)


WEIGHTS = (1.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def oracle_inputs():
    labels = torch.tensor([0, 1, 2])
    probabilities = torch.empty(3, 10)
    for i, p in enumerate((0.5, 0.25, 0.125)):
        probabilities[i].fill_((1 - p) / 9)
        probabilities[i, i] = p
    return probabilities.log(), labels


@pytest.mark.parametrize("sizes", [(2, 1), (1, 2), (3,), (1, 1, 1)])
@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_loss_epoch_against_manual_reference(sizes, weights):
    logits, labels = oracle_inputs()
    spec = LossSpec(weights)
    agg = LossAggregator(spec)
    start = 0
    simple = 0.0
    for size in sizes:
        end = start + size
        batch = compute_batch_loss(logits[start:end], labels[start:end], spec)
        assert batch.stats.cross_entropies == pytest.approx(
            [n * math.log(2) for n in range(start + 1, end + 1)], abs=5e-7)
        reference = F.cross_entropy(logits[start:end], labels[start:end],
                                    weight=None if weights is None else torch.tensor(weights))
        assert batch.objective.item() == pytest.approx(reference.item(), abs=5e-7)
        simple += batch.objective.item() / len(sizes)
        agg.update(batch.stats)
        start = end
    result = agg.result()
    assert result.cross_entropy.numerator == pytest.approx(6 * math.log(2), abs=1.5e-6)
    assert result.cross_entropy.denominator == 3
    assert result.cross_entropy.value == pytest.approx(2 * math.log(2), abs=5e-7)
    if weights:
        assert result.weighted_objective.numerator == pytest.approx(17 * math.log(2), abs=3.5e-6)
        assert result.weighted_objective.denominator == 7
        objective = result.weighted_objective.value
        assert objective == pytest.approx(17 * math.log(2) / 7, abs=5e-7)
    else:
        assert result.weighted_objective is None
        objective = result.cross_entropy.value
    if sizes == (2, 1):
        assert abs(objective - simple) > 0.01


@pytest.mark.parametrize("weights", [None, WEIGHTS, (3e38,) * 10])
def test_objective_gradient_and_large_finite_logits(weights):
    logits = torch.full((2, 10), -1e20)
    logits[:, 0] = 1e20
    logits.requires_grad_()
    labels = torch.tensor([0, 1])
    result = compute_batch_loss(logits, labels, LossSpec(weights))
    assert result.objective.requires_grad and torch.isfinite(result.objective)
    result.objective.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("weights", [
    (), (1.0,) * 9, (1.0,) * 11, [1.0] * 10, True,
    *((value,) + (1.0,) * 9 for value in (True, "1", math.nan, math.inf, 0.0, -0.5, 1e40, 1e-50)),
])
def test_invalid_class_weights(weights):
    with pytest.raises((ValueError, TypeError)):
        LossSpec(weights)


def test_loss_spec_and_statistics_are_immutable_and_detached():
    spec = LossSpec(WEIGHTS)
    with pytest.raises(FrozenInstanceError):
        spec.class_weights = None
    logits = torch.zeros(1, 10, requires_grad=True)
    weak = weakref.ref(logits)
    result = compute_batch_loss(logits, torch.tensor([2]), spec)
    stats = result.stats
    assert type(stats.cross_entropies[0]) is float and type(stats.target_weights[0]) is float
    agg = LossAggregator(spec)
    agg.update(stats)
    del logits, result
    gc.collect()
    assert weak() is None
    assert agg.result().weighted_objective.value == pytest.approx(math.log(10))


def test_empty_and_atomic_invalid_loss_updates():
    agg = LossAggregator(LossSpec(WEIGHTS))
    with pytest.raises(ValueError, match="empty"):
        agg.result()
    agg.update(BatchLossStats((1.0,), (2.0,)))
    before = agg.result()
    for bad in (BatchLossStats((), ()), BatchLossStats((1.0, math.nan), (1.0, 2.0)),
                BatchLossStats((1.0, 2.0), (1.0, 0.0)), BatchLossStats((1.0,), None),
                BatchLossStats((1.0, 2.0), (1.0,)), BatchLossStats((1.0, 1e308), (1.0, 1e308))):
        with pytest.raises(ValueError):
            agg.update(bad)
        assert agg.result() == before
    agg.update(BatchLossStats((3.0,), (4.0,)))
    assert before.cross_entropy.value == 1.0
    assert agg.result().weighted_objective.numerator == 14.0


def test_loss_rejects_nonfinite_ce_from_finite_logits():
    logits = torch.full((1, 10), -torch.finfo(torch.float32).max)
    logits[0, 0] = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="Cross entropy must be finite"):
        compute_batch_loss(logits, torch.tensor([1]))


@pytest.mark.parametrize("case", ["empty", "classes", "rank", "dtype", "device", "label_device",
                                 "label_dtype", "label_shape", "label_range", "label_count", "nan", "inf"])
def test_invalid_classification_inputs(case):
    logits, labels = torch.zeros(1, 10), torch.zeros(1, dtype=torch.long)
    if case == "empty":
        logits, labels = logits[:0], labels[:0]
    elif case == "classes":
        logits = logits[:, :9]
    elif case == "rank":
        logits = logits.unsqueeze(0)
    elif case == "dtype":
        logits = logits.double()
    elif case == "device":
        logits = logits.to("meta")
    elif case == "label_device":
        labels = labels.to("meta")
    elif case == "label_dtype":
        labels = labels.int()
    elif case == "label_shape":
        labels = labels.unsqueeze(0)
    elif case == "label_range":
        labels[0] = 10
    elif case == "label_count":
        labels = labels.repeat(2)
    else:
        logits[0, 0] = math.nan if case == "nan" else math.inf
    with pytest.raises(ValueError):
        compute_batch_loss(logits, labels)
    agg = ClassificationAggregator()
    agg.update_predictions(torch.tensor([0]), torch.tensor([0]))
    before = agg.result()
    with pytest.raises(ValueError):
        agg.update(logits, labels)
    assert agg.result() == before


@pytest.mark.parametrize("sizes", [(5,), (2, 2, 1), (1, 1, 1, 1, 1)])
def test_hand_calculated_classification_metrics(sizes):
    labels = torch.tensor([0, 0, 1, 1, 2])
    preds = torch.tensor([0, 1, 1, 3, 1])
    logits = torch.zeros(5, 10).scatter_(1, preds[:, None], 1)
    agg = ClassificationAggregator()
    for scores, target in zip(logits.split(sizes), labels.split(sizes), strict=True):
        agg.update(scores, target)
    result = agg.result()
    matrix = [[0] * 10 for _ in range(10)]
    for a, b in zip(labels.tolist(), preds.tolist(), strict=True):
        matrix[a][b] += 1
    assert result.confusion_matrix == tuple(map(tuple, matrix))
    assert result.accuracy.value == pytest.approx(2 / 5)
    assert result.macro_f1.value == pytest.approx(8 / 75)
    assert result.balanced_accuracy.value == pytest.approx(1 / 3)
    zero, one, two, three, missing, *_ = result.per_class
    assert (zero.support, zero.precision.value, zero.recall.value) == (2, 1, 0.5)
    assert zero.f1.value == pytest.approx(2 / 3)
    assert one.precision.value == pytest.approx(1 / 3)
    assert one.f1.value == pytest.approx(2 / 5)
    assert two.support == 1 and not two.precision.valid and two.recall.valid and two.f1.valid
    assert three.support == 0 and three.precision.valid and not three.recall.valid and three.f1.valid
    assert all(not x.valid and x.value == 0 for x in (missing.precision, missing.recall, missing.f1))


@pytest.mark.parametrize("perfect", [True, False])
def test_perfect_and_entirely_wrong_classification(perfect):
    labels = torch.arange(10)
    agg = ClassificationAggregator()
    agg.update_predictions(labels if perfect else (labels + 1) % 10, labels)
    result = agg.result()
    for metric in (result.accuracy, result.balanced_accuracy, result.macro_f1):
        assert metric.valid and metric.value == int(perfect)


def test_argmax_tie_empty_aggregation_and_result_independence():
    agg = ClassificationAggregator()
    with pytest.raises(ValueError, match="empty"):
        agg.result()
    agg.update(torch.zeros(1, 10), torch.tensor([7]))
    first = agg.result()
    assert first.confusion_matrix[7][0] == 1
    with pytest.raises(TypeError):
        first.confusion_matrix[7][0] = 9
    for bad in (torch.tensor([-1]), torch.tensor([10]), torch.tensor([0.0]), torch.tensor([0, 0])):
        with pytest.raises(ValueError):
            agg.update_predictions(bad, torch.tensor([7]))
        assert agg.result() == first
    agg.update_predictions(torch.tensor([7]), torch.tensor([7]))
    assert first.confusion_matrix[7][7] == 0 and agg.result().confusion_matrix[7][7] == 1
