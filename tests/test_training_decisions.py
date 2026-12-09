from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import json
import math

import pytest
import torch

from source.CachedGalaxyDataset import CacheStats
from source.TrainingConfig import EarlyStoppingConfig
from source.TrainingDecisions import (
    EarlyStoppingState, StopReason, decision_from_primitives, decision_to_primitives, initial_decision,
    update_decision,
)
from source.TrainingEngine import ClassificationAggregator, LossResult, LossTotal, SplitResult
from source.TrainingLoaders import CacheActivity, Coverage
from test_training_engine_observer import assert_rng, rng_snapshot


DISABLED = EarlyStoppingConfig(False, None, None)


def validation(pairs, *, ce=1.0, weighted=None):
    labels, predictions = zip(*pairs, strict=True)
    samples = len(labels)
    metrics = ClassificationAggregator()
    metrics.update_predictions(torch.tensor(predictions), torch.tensor(labels))
    return SplitResult(
        "validation", Coverage(samples, samples, samples, samples, 1, 0, True),
        CacheActivity(CacheStats(0, 0, 0, 0), CacheStats(samples, 0, 0, 0)),
        LossResult(LossTotal(ce * samples, samples),
                   None if weighted is None else LossTotal(weighted, 1.0)),
        metrics.result(),
    )


def correct_classes(count, **kwargs):
    return validation([(index, index) for index in range(count)], **kwargs)


def advance(state, result):
    epoch = 0 if state.completed_epoch is None else state.completed_epoch + 1
    return update_decision(state, result, state.policy, epoch=epoch, epoch_limit=state.epoch_limit)


@pytest.mark.parametrize("pairs,expected", [
    ([(i, i) for i in range(10)], Fraction(1)),
    ([(i, (i + 1) % 10) for i in range(10)], Fraction(0)),
    ([(0, 0)] * 2 + [(0, 1)] + [(1, 1)] * 3 + [(2, 1)], Fraction(31, 200)),
    ([(0, 0)] * 3 + [(0, 9)], Fraction(3, 35)),
    ([(0, 0)] * 43 + [(1, 1)], Fraction(1, 5)),
])
def test_exact_macro_f1_against_independent_reference(pairs, expected):
    # Derive binary TP/FP/FN independently from the original observations.
    scores = []
    for label in range(10):
        tp = sum(actual == predicted == label for actual, predicted in pairs)
        fp = sum(actual != label and predicted == label for actual, predicted in pairs)
        fn = sum(actual == label and predicted != label for actual, predicted in pairs)
        scores.append(Fraction(2 * tp, 2 * tp + fp + fn) if tp or fp or fn else Fraction(0))
    assert sum(scores) / 10 == expected
    result = advance(initial_decision(DISABLED, epoch_limit=2), validation(pairs))
    assert result.macro_f1 == result.state.best.macro_f1 == expected
    assert result.new_best
    print(f"EXACT_REFERENCE samples={len(pairs)} expected={expected} actual={result.macro_f1}")


def test_distinct_exact_scores_with_identical_display():
    pairs = [(0, 0)] * 1000 + [(0, 1)]
    previous = advance(initial_decision(DISABLED, epoch_limit=2), validation(pairs, ce=0.25))
    current = advance(previous.state, validation(pairs + [(0, 0)], ce=4.0))
    assert f"{float(previous.macro_f1):.4f}" == f"{float(current.macro_f1):.4f}"
    assert current.macro_f1 > previous.macro_f1
    assert current.new_best and current.state.best.epoch == 1
    assert current.state.stop_reason is StopReason.EPOCH_LIMIT


@pytest.mark.parametrize("count,ce,new_best", [
    (2, 10.0, False),
    (1, 0.125, False),
    (3, 10.0, True),
])
def test_f1_precedes_cross_entropy(count, ce, new_best):
    first = advance(initial_decision(DISABLED, epoch_limit=3), correct_classes(2, ce=1.0))
    candidate = advance(first.state, correct_classes(count, ce=ce))
    assert candidate.new_best is new_best


@pytest.mark.parametrize("ce,is_best", [
    (math.nextafter(1.0, 0.0), True),
    (1.0, False),
    (math.nextafter(1.0, math.inf), False),
])
def test_exact_tie_uses_unrounded_unweighted_ce(ce, is_best):
    first = advance(initial_decision(DISABLED, epoch_limit=3), validation([(0, 0)], weighted=0.1))
    candidate = advance(first.state, validation([(9, 9)], ce=ce, weighted=100.0))
    assert candidate.macro_f1 == first.macro_f1
    assert candidate.new_best is is_best
    assert candidate.state.best.epoch == int(is_best)
    assert candidate.state.best.cross_entropy == (ce if is_best else 1.0)


def test_cumulative_improvement_and_independent_patience():
    policy = EarlyStoppingConfig(True, 4, "0.2")
    state = initial_decision(policy, epoch_limit=9)
    observations = [
        (1, 1.0, Fraction(1, 10), 0, True),
        (2, 9.0, Fraction(1, 10), 1, True),
        (3, 9.0, Fraction(1, 10), 2, True),
        (3, 1.0, Fraction(1, 10), 3, True),
        (4, 9.0, Fraction(2, 5), 0, True),
        (3, 0.5, Fraction(2, 5), 1, False),
        (4, 9.0, Fraction(2, 5), 2, False),
    ]
    for count, ce, anchor, bad, new_best in observations:
        result = advance(state, correct_classes(count, ce=ce))
        assert result.state.early_stopping == EarlyStoppingState(anchor, bad)
        assert result.new_best is new_best and result.state.stop_reason is None
        state = result.state


@pytest.mark.parametrize("patience,limit,reason", [
    (1, 5, StopReason.EARLY_STOPPING),
    (2, 3, StopReason.EARLY_STOPPING),
    (3, 2, StopReason.EPOCH_LIMIT),
])
def test_stop_boundary_and_precedence(patience, limit, reason):
    state = initial_decision(EarlyStoppingConfig(True, patience, "0"), epoch_limit=limit)
    last_epoch = min(patience, limit - 1)
    for epoch in range(last_epoch + 1):
        result = advance(state, correct_classes(1, ce=10.0 - epoch))
        assert result.new_best
        assert result.state.early_stopping.bad_epochs == epoch
        assert result.state.stop_reason is (reason if epoch == last_epoch else None)
        state = result.state
    with pytest.raises(ValueError, match="terminal"):
        advance(state, correct_classes(2))


def test_zero_min_delta_positive_improvement_and_disabled_single_epoch():
    initial = initial_decision(EarlyStoppingConfig(True, 1, "0"), epoch_limit=3)
    state = advance(initial, correct_classes(1)).state
    result = advance(state, correct_classes(2))
    assert result.state.early_stopping == EarlyStoppingState(Fraction(1, 5), 0)
    assert result.state.stop_reason is None
    only = advance(initial_decision(DISABLED, epoch_limit=1), correct_classes(1))
    assert only.new_best and only.state.stop_reason is StopReason.EPOCH_LIMIT
    assert only.state.early_stopping == EarlyStoppingState(None, 0)


@pytest.mark.parametrize("change", [
    lambda v: replace(v, split="train"),
    lambda v: replace(v, split="test"),
    lambda v: replace(v, coverage=v.coverage._replace(complete=False)),
    lambda v: replace(v, coverage=Coverage(0, 0, 0, 0, 0, 0, True)),
    lambda v: replace(v, coverage=v.coverage._replace(accepted_samples=True)),
    lambda v: replace(v, coverage=v.coverage._replace(unique_samples=0)),
    lambda v: replace(v, loss=LossResult(LossTotal(float("nan"), 1.0), None)),
    lambda v: replace(v, loss=LossResult(LossTotal(float("inf"), 1.0), None)),
    lambda v: replace(v, loss=LossResult(LossTotal(-1.0, 1.0), None)),
    lambda v: replace(v, loss=LossResult(LossTotal(1.0, 2.0), None)),
    lambda v: replace(v, metrics=replace(v.metrics, confusion_matrix=((1,),))),
    lambda v: replace(v, metrics=replace(v.metrics, confusion_matrix=((-1,) + (0,) * 9,)
                                       + v.metrics.confusion_matrix[1:])),
    lambda v: replace(v, metrics=replace(v.metrics, confusion_matrix=((True,) + (0,) * 9,)
                                       + v.metrics.confusion_matrix[1:])),
    lambda v: replace(v, metrics=replace(v.metrics, macro_f1=replace(v.metrics.macro_f1, value=0.2))),
    lambda v: replace(v, metrics=replace(v.metrics, per_class=(replace(v.metrics.per_class[0], support=0),)
                                       + v.metrics.per_class[1:])),
])
def test_invalid_validation_rejected(change):
    previous = initial_decision(DISABLED, epoch_limit=2)
    before = decision_to_primitives(previous)
    with pytest.raises(ValueError):
        advance(previous, change(correct_classes(1)))
    assert decision_to_primitives(previous) == before


@pytest.mark.parametrize("epoch", [False, -1, 0, 2, 1.0])
def test_repeated_skipped_or_invalid_epoch(epoch):
    first = advance(initial_decision(DISABLED, epoch_limit=3), correct_classes(1))
    with pytest.raises(ValueError, match="contiguous"):
        update_decision(first.state, correct_classes(1), DISABLED, epoch=epoch, epoch_limit=3)


@pytest.mark.parametrize("policy,limit", [
    (DISABLED, True), (DISABLED, 0), (DISABLED, 1.5),
    (EarlyStoppingConfig(False, 1, "0"), 2),
    (EarlyStoppingConfig(True, True, "0"), 2),
    (EarlyStoppingConfig(True, 0, "0"), 2),
    (EarlyStoppingConfig(True, 1, "0.10"), 2),
    (EarlyStoppingConfig(True, 1, "1e-2"), 2),
])
def test_invalid_settings(policy, limit):
    with pytest.raises(ValueError):
        initial_decision(policy, epoch_limit=limit)


def test_initialization_and_settings_drift():
    initial = initial_decision(DISABLED, epoch_limit=3)
    candidate = correct_classes(1)
    with pytest.raises(ValueError, match="contiguous"):
        update_decision(initial, candidate, DISABLED, epoch=1, epoch_limit=3)
    with pytest.raises(ValueError, match="settings changed"):
        update_decision(initial, candidate, DISABLED, epoch=0, epoch_limit=2)
    with pytest.raises(ValueError, match="settings changed"):
        update_decision(initial, candidate, EarlyStoppingConfig(True, 1, "0"), epoch=0, epoch_limit=3)
    with pytest.raises(ValueError, match="Invalid initial"):
        advance(replace(initial, early_stopping=EarlyStoppingState(Fraction(0), 0)), candidate)


@pytest.mark.parametrize("edit", [
    lambda p: p.update(extra=1),
    lambda p: p.pop("completed_epoch"),
    lambda p: p.update(schema_version=True),
    lambda p: p.update(schema_version=2),
    lambda p: p.update(completed_epoch=-1),
    lambda p: p.update(stop_reason="INTERRUPTED"),
    lambda p: p.update(stop_reason="early_stopping"),
    lambda p: p["best"].update(epoch=1),
    lambda p: p["best"].update(epoch=False),
    lambda p: p["best"].update(cross_entropy=float("nan")),
    lambda p: p["best"].update(cross_entropy=float("inf")),
    lambda p: p["best"].update(cross_entropy=1),
    lambda p: p["best"]["macro_f1"].update(numerator=11),
    lambda p: p["best"]["macro_f1"].update(numerator=2, denominator=20),
    lambda p: p["best"]["macro_f1"].update(denominator=0),
    lambda p: p["best"]["macro_f1"].update(denominator=-10),
    lambda p: p["best"]["macro_f1"].update(denominator=10.0),
    lambda p: p["early_stopping"].update(bad_epochs=-1),
    lambda p: p["early_stopping"].update(bad_epochs=True),
    lambda p: p["early_stopping"].update(anchor={"numerator": 2, "denominator": 3}),
])
def test_invalid_primitive_state(edit):
    initial = initial_decision(EarlyStoppingConfig(True, 2, "0.1"), epoch_limit=3)
    payload = decision_to_primitives(advance(initial, correct_classes(1)).state)
    edit(payload)
    with pytest.raises(ValueError):
        decision_from_primitives(payload)


def test_checkpoint_primitive_roundtrip_immutability_and_rng():
    initial = initial_decision(EarlyStoppingConfig(True, 3, "0.15"), epoch_limit=8)
    epochs = [correct_classes(count) for count in (1, 2, 3, 4, 4, 4)]
    snapshot = rng_snapshot()
    assert decision_from_primitives(decision_to_primitives(initial)) == initial
    uninterrupted = []
    state = initial
    for item in epochs:
        decision = advance(state, item)
        uninterrupted.append(decision)
        state = decision.state

    middle = uninterrupted[1].state
    with pytest.raises(FrozenInstanceError):
        middle.best.epoch = 3
    with pytest.raises(FrozenInstanceError):
        middle.policy.patience = 9
    with pytest.raises(FrozenInstanceError):
        middle.early_stopping.bad_epochs = 9
    primitive = decision_to_primitives(middle)
    assert primitive["best"]["macro_f1"] == {"numerator": 1, "denominator": 5}
    restored = decision_from_primitives(json.loads(json.dumps(primitive)))
    assert restored == middle
    primitive["best"]["macro_f1"]["numerator"] = 0
    assert restored.best.macro_f1 == Fraction(1, 5)
    for item, expected in zip(epochs[2:], uninterrupted[2:], strict=True):
        actual = advance(restored, item)
        assert actual == expected
        restored = actual.state
    assert restored.stop_reason is StopReason.EARLY_STOPPING
    assert decision_from_primitives(decision_to_primitives(restored)) == restored
    assert_rng(snapshot)
    print("DECISION_RESTORE_EVIDENCE " + json.dumps({
        "compared_epochs": [item.state.completed_epoch for item in uninterrupted[2:]],
        "exact_scores": [str(item.macro_f1) for item in uninterrupted],
        "new_best": [item.new_best for item in uninterrupted],
        "bad_epochs": [item.state.early_stopping.bad_epochs for item in uninterrupted],
        "stop_reason": restored.stop_reason.value, "rng_preserved": ["python", "numpy", "torch_cpu"],
    }, sort_keys=True))
