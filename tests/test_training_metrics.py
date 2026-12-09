import csv
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from source import TrainingMetrics as metrics
from source.CachedGalaxyDataset import CacheStats
from source.TrainingEngine import (
    BatchLossStats, ClassificationAggregator, EpochResult, LossAggregator, LossSpec, SplitResult,
)
from source.TrainingLoaders import CacheActivity, Coverage


def engine_split(split, weighted):
    labels = [0, 0, 1, 2] if split == "train" else [0, 2, 2]
    predictions = [0, 1, 1, 0] if split == "train" else [2, 2, 2]
    size = len(labels)
    weights = (1.0, 2.0, 4.0) + (1.0,) * 7
    loss = LossAggregator(LossSpec(weights if weighted else None))
    loss.update(BatchLossStats(tuple(float(i + 1) for i in range(size)),
                               tuple(weights[i] for i in labels) if weighted else None))
    classes = ClassificationAggregator()
    classes.update_predictions(torch.tensor(predictions), torch.tensor(labels))
    start = CacheStats(1, 2, 2, 0)
    end = CacheStats(size, 3, 3, 0)
    coverage = Coverage(size, size, size, size, 2 if split == "train" else 1, 0, True)
    return SplitResult(split, coverage, CacheActivity(start, end), loss.result(), classes.result())


def record_for(weighted=False, epoch=0, step=7, attempt="attempt-0", run="run-test"):
    train = EpochResult(epoch, step, step + 2, 2, engine_split("train", weighted), 2.0, 2.5, 3.0)
    validation = engine_split("validation", weighted)
    samples = (metrics.MemorySample(0.0, 60, 200), metrics.MemorySample(1.0, 75, 190))
    runtime = metrics.EpochRuntime(metrics.SplitRuntime(2.0, 2.0, samples, 75),
                                   metrics.SplitRuntime(1.0, 3.0, (), None),
                                   metrics.SplitRuntime(3.5, 2.0, samples, 75))
    return metrics.build_epoch_metrics(train, validation, run_id=run, attempt_id=attempt, runtime=runtime)


def accepted(record, commit_id=None):
    return metrics.AcceptedEpochEvent(record, hashlib.sha256(metrics.encode_epoch_metrics(record)).hexdigest(),
                                      commit_id or f"synthetic-{record.epoch}")


@pytest.mark.parametrize("weighted", [False, True])
def test_construct_real_records_and_round_trip(weighted):
    record = record_for(weighted)
    assert record.train.loss.cross_entropy.value == 2.5
    assert record.validation.loss.cross_entropy.value == 2.0
    if weighted:
        assert record.train.loss.weighted_objective.denominator == 8
        assert record.train.loss.weighted_objective.numerator == 25
        assert record.validation.loss.weighted_objective.denominator == 9
        assert record.validation.loss.weighted_objective.numerator == 21
    else:
        assert record.train.loss.weighted_objective is record.validation.loss.weighted_objective is None
    data = metrics.encode_epoch_metrics(record)
    assert not data.endswith(b"\n") and b": " not in data and not data.startswith(b"\xef\xbb\xbf")
    decoded = metrics.decode_epoch_metrics(data)
    assert decoded == record and metrics.encode_epoch_metrics(decoded) == data
    assert decoded.train.metrics.confusion_matrix[0][1] == 1
    assert decoded.train.metrics.confusion_matrix[1][0] == 0
    assert decoded.train.metrics.per_class[9].recall.valid is False
    assert decoded.train.metrics.per_class[9].recall.value == 0
    assert decoded.train.cache_activity.counts == CacheStats(3, 1, 1, 0)
    assert decoded.train.cache_activity.hit_ratio == 0.75
    with pytest.raises(FrozenInstanceError):
        decoded.runtime.train.memory_samples[0].rss_bytes = 12
    with pytest.raises(TypeError):
        decoded.train.metrics.confusion_matrix[0][1] = 0


@pytest.mark.parametrize("editing", [
    lambda data: b"\xff" + data,
    lambda data: b"\xef\xbb\xbf" + data,
    lambda data: data + b"{}",
    lambda data: data.replace(b'"schema_version":1', b'"schema_version":1,"schema_version":1'),
    lambda data: data.replace(b'"missing_samples":0', b'"missing_samples":0,"missing_samples":0'),
    lambda data: data.replace(b'"mean":2.5', b'"mean":NaN'),
    lambda data: data.replace(b'"mean":2.5', b'"mean":Infinity'),
    lambda data: data.replace(b'"mean":2.5', b'"mean":-Infinity'),
    lambda data: data.replace(b'"mean":2.5', b'"mean":1e999'),
])
def test_rejects_malformed_payload(editing):
    with pytest.raises(ValueError):
        metrics.decode_epoch_metrics(editing(metrics.encode_epoch_metrics(record_for())))


@pytest.mark.parametrize(("path", "value"), [
    (("schema_version",), 2), (("schema_version",), True), (("schema_version",), 1.0),
    (("run_id",), "CON"), (("run_id",), "a/../b"), (("run_id",), "C:\\work"),
    (("attempt_id",), ".."), (("attempt_id",), "LPT9"), (("attempt_id",), "COM\u00b9"),
    (("attempt_id",), "AUX.txt"), (("attempt_id",), "x "), (("attempt_id",), "x."),
    (("attempt_id",), "a:b"), (("attempt_id",), "x" * 65), (("attempt_id",), ""),
    (("epoch",), -1), (("epoch",), False), (("initial_global_step",), -1),
    (("next_global_step",), 6), (("next_global_step",), 30), (("optimizer_steps",), 3),
    (("train", "split"), "validation"), (("validation", "split"), "test"),
    (("train", "coverage", "complete"), 1), (("train", "coverage", "complete"), False),
    (("train", "coverage", "accepted_batches"), 9), (("train", "coverage", "accepted_samples"), 0),
    (("train", "coverage", "expected_samples"), 5), (("train", "coverage", "unique_samples"), 3),
    (("train", "coverage", "missing_samples"), 1), (("train", "coverage", "delivered_samples"), 5),
    (("train", "loss", "cross_entropy", "numerator"), -1),
    (("train", "loss", "cross_entropy", "numerator"), True),
    (("train", "loss", "cross_entropy", "denominator"), 0),
    (("train", "loss", "cross_entropy", "denominator"), 3),
    (("train", "loss", "cross_entropy"), None),
    (("train", "loss", "weighted_objective"), {"numerator": 2, "denominator": 1}),
    (("train", "metrics", "confusion_matrix"), [[0] * 10] * 9),
    (("train", "metrics", "confusion_matrix", 0), [2] * 9),
    (("train", "metrics", "confusion_matrix", 0, 0), -1),
    (("train", "metrics", "confusion_matrix", 0, 0), 2),
    (("train", "metrics", "confusion_matrix", 0, 0), True),
    (("train", "metrics", "per_class"), []),
    (("train", "metrics", "per_class", 0, "support"), 3),
    (("train", "metrics", "per_class", 9, "recall", "valid"), True),
    (("train", "metrics", "per_class", 9, "precision", "value"), 0.1),
    (("train", "metrics", "per_class", 0, "f1", "value"), 0.4),
    (("train", "metrics", "accuracy", "value"), 0.75),
    (("train", "metrics", "macro_f1", "value"), 0.8),
    (("train", "metrics", "balanced_accuracy", "value"), 0.8),
    (("train", "cache_activity", "initial", "hits"), 9),
    (("train", "cache_activity", "initial", "failed_loads"), 1),
    (("train", "cache_activity", "final", "hits"), -1),
    (("train", "cache_activity", "counts", "hits"), 2),
    (("train", "cache_activity", "counts", "successful_loads"), 0),
    (("train", "cache_activity", "hit_ratio"), 0.3),
    (("grad_norm", "last"), 3.0000000000001), (("grad_norm", "mean"), 3.1),
    (("grad_norm", "max"), -1.0), (("grad_norm", "last"), None),
    (("runtime", "train", "elapsed_seconds"), -1),
    (("runtime", "train", "samples_per_second"), 9.0),
    (("runtime", "train", "memory_samples", 0, "elapsed_seconds"), 1.1),
    (("runtime", "train", "memory_samples", 1, "elapsed_seconds"), 2.1),
    (("runtime", "train", "memory_samples", 0, "available_ram_bytes"), -1),
    (("runtime", "train", "sampled_max_rss_bytes"), 74),
    (("runtime", "validation", "sampled_max_rss_bytes"), 0),
    (("runtime", "total", "elapsed_seconds"), 2.5),
])
def test_invalid_fields(path, value):
    data = json.loads(metrics.encode_epoch_metrics(record_for()))
    section = data
    for part in path[:-1]:
        section = section[part]
    section[path[-1]] = value
    with pytest.raises(ValueError):
        metrics.decode_epoch_metrics(json.dumps(data).encode())


@pytest.mark.parametrize("missing", [False, True])
def test_exact_nested_keys(missing):
    data = json.loads(metrics.encode_epoch_metrics(record_for()))
    loss = data["train"]["loss"]["cross_entropy"]
    if missing:
        loss.pop("numerator")
    else:
        loss["value"] = 2.5
    with pytest.raises(ValueError, match="fields"):
        metrics.decode_epoch_metrics(json.dumps(data).encode())


def test_encoder_rejects_noncanonical_types_and_applies_semantic_checks():
    record = record_for()
    with pytest.raises(ValueError, match="global step"):
        metrics.encode_epoch_metrics(replace(record, optimizer_steps=4))
    with pytest.raises(ValueError, match="finite"):
        metrics.encode_epoch_metrics(replace(record, grad_norm=metrics.GradientNorm(float("inf"), 0.0, 1.0)))
    runtime = replace(record.runtime.train, memory_samples=list(record.runtime.train.memory_samples))
    with pytest.raises(ValueError, match="tuple"):
        metrics.encode_epoch_metrics(replace(record, runtime=replace(record.runtime, train=runtime)))


def test_missing_optional_telemetry_and_zero_elapsed():
    record = record_for()
    runtime = metrics.EpochRuntime(*(metrics.SplitRuntime(0.0, None, (), None) for _ in range(3)))
    record = replace(record, runtime=runtime)
    assert metrics.decode_epoch_metrics(metrics.encode_epoch_metrics(record)) == record


@pytest.mark.parametrize(("digest", "commit_id"), [
    ("0" * 64, "synthetic"), ("A" * 64, "synthetic"), ("0" * 63, "synthetic"),
    ("0" * 64, ""), ("0" * 64, "../bad"),
])
def test_bad_event(digest, commit_id):
    with pytest.raises(ValueError):
        metrics.AcceptedEpochEvent(record_for(), digest, commit_id)


def export(events, directory):
    metrics.rebuild_metrics_exports(events, jsonl_path=directory / "epochs.jsonl", csv_path=directory / "epochs.csv")
    return ((directory / "epochs.jsonl").read_bytes(), (directory / "epochs.csv").read_bytes())


def test_export_fixed_header_multi_attempt_and_determinism(tmp_path):
    a = accepted(record_for())
    b = accepted(record_for(weighted=True, epoch=1, step=9, attempt="resumed"))
    result = export([a, a, b, b], tmp_path)
    assert export(iter([a, b]), tmp_path) == result
    assert result[0] == b"".join(metrics.encode_epoch_metrics(event.record) + b"\n" for event in (a, b))
    csv_text = result[1].decode("utf-8")
    assert "\r" not in csv_text and csv_text.endswith("\n")
    expected = ["run_id", "attempt_id", "epoch", "initial_global_step", "next_global_step", "optimizer_steps"]
    split_fields = ("cross_entropy weighted_objective accuracy macro_f1 balanced_accuracy elapsed_seconds "
                    "samples_per_second cache_hits cache_misses cache_successful_loads cache_failed_loads "
                    "cache_hit_ratio accepted_samples accepted_batches sampled_max_rss_bytes").split()
    for split in ("train", "validation"):
        expected.extend(f"{split}_{name}" for name in split_fields)
        for label in range(10):
            expected.extend((f"{split}_recall_class_{label}", f"{split}_recall_class_{label}_valid"))
    expected.extend(("grad_norm_last", "grad_norm_mean", "grad_norm_max", "epoch_elapsed_seconds",
                     "epoch_samples_per_second", "epoch_sampled_max_rss_bytes"))
    reader = csv.DictReader(csv_text.splitlines())
    assert reader.fieldnames == expected and tuple(expected) == metrics.CSV_COLUMNS
    first, second = list(reader)
    assert first["train_weighted_objective"] == first["validation_sampled_max_rss_bytes"] == ""
    assert first["train_recall_class_9_valid"] == "0" and first["train_cache_hits"] == "3"
    assert second["attempt_id"] == "resumed" and float(second["train_weighted_objective"]) == 25 / 8
    assert first["epoch_sampled_max_rss_bytes"] == "75"
    assert metrics.decode_epoch_metrics(result[0].splitlines()[1]) == b.record


@pytest.mark.parametrize("problem", ["gap", "backward", "different_record", "different_commit", "global_step", "mixed", "start"])
def test_bad_sequence_preserves_exports(tmp_path, problem):
    a = accepted(record_for())
    b = accepted(record_for(epoch=1, step=9))
    before = export([a, b], tmp_path)
    bad = {
        "gap": [a, accepted(record_for(epoch=2, step=9))],
        "backward": [a, b, a], "different_record": [a, accepted(record_for(weighted=True))],
        "different_commit": [a, accepted(a.record, "different")],
        "global_step": [a, accepted(record_for(epoch=1, step=10))],
        "mixed": [a, accepted(record_for(epoch=1, step=9, run="other"))],
        "start": [b],
    }[problem]
    with pytest.raises(ValueError):
        export(bad, tmp_path)
    assert [(tmp_path / name).read_bytes() for name in ("epochs.jsonl", "epochs.csv")] == list(before)
    assert len(list(tmp_path.iterdir())) == 2


def test_empty_chain(tmp_path):
    jsonl, csv_bytes = export([], tmp_path)
    assert jsonl == b"" and csv_bytes == (",".join(metrics.CSV_COLUMNS) + "\n").encode()


@pytest.mark.parametrize("phase", ["prepare", "first", "second", "interrupt"])
def test_publication_failures_and_rebuild(tmp_path, monkeypatch, phase):
    old_events = [accepted(record_for())]
    new_events = [accepted(record_for(weighted=True))]
    old = export(old_events, tmp_path)
    target_paths = (tmp_path / "epochs.jsonl", tmp_path / "epochs.csv")
    error = KeyboardInterrupt("interrupt") if phase == "interrupt" else OSError("injected")
    fsync, atomic_replace = os.fsync, os.replace
    calls = []

    def sync(fd):
        calls.append("sync")
        if phase in ("prepare", "interrupt") and calls.count("sync") == 2:
            raise error
        return fsync(fd)

    def publish(source, target):
        calls.append("publish")
        if calls.count("publish") == {"first": 1, "second": 2}.get(phase):
            raise error
        return atomic_replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(metrics.os, "fsync", sync)
        patch.setattr(metrics.os, "replace", publish)
        with pytest.raises(type(error)) as caught:
            export(new_events, tmp_path)
    assert caught.value is error
    after = tuple(path.read_bytes() for path in target_paths)
    if phase == "second":
        assert after[0] == metrics.encode_epoch_metrics(new_events[0].record) + b"\n"
        assert after[1] == old[1]
    else:
        assert after == old
    assert set(tmp_path.iterdir()) == set(target_paths)
    rebuilt = export(new_events, tmp_path)
    assert rebuilt != old and rebuilt == export(new_events, tmp_path)


def test_cleanup_failure_preserves_primary_error(tmp_path, monkeypatch):
    primary = KeyboardInterrupt("primary")
    unlink = Path.unlink

    def fail_fsync(_):
        raise primary

    def fail_cleanup(path, **kwargs):
        if path.name.startswith(".metrics-"):
            raise OSError("secondary")
        unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(metrics.os, "fsync", fail_fsync)
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(KeyboardInterrupt) as caught:
            export([], tmp_path)
    assert caught.value is primary and "secondary" in primary.__notes__[0]


def test_stream_close_failure_preserves_write_error(tmp_path, monkeypatch):
    create = metrics.NamedTemporaryFile
    primary = OSError("write failed")

    def create_failing_stream(**kwargs):
        stream = create(**kwargs)

        def write(_):
            raise primary

        def close():
            stream.close()
            raise OSError("close failed")

        from types import SimpleNamespace
        return SimpleNamespace(name=stream.name, write=write, close=close)

    monkeypatch.setattr(metrics, "NamedTemporaryFile", create_failing_stream)
    with pytest.raises(OSError) as caught:
        export([], tmp_path)
    assert caught.value is primary and "close failed" in primary.__notes__[0]
    assert not list(tmp_path.iterdir())


def test_unsafe_export_destinations(tmp_path):
    normal = tmp_path / "out.jsonl"
    normal.write_bytes(b"original")
    hardlink = tmp_path / "hardlink.csv"
    os.link(normal, hardlink)
    with pytest.raises(ValueError, match="filesystem entry"):
        metrics.rebuild_metrics_exports([], jsonl_path=normal, csv_path=hardlink)
    hardlink.unlink()
    for unsafe in (normal, tmp_path, tmp_path / "missing" / "out.csv",
                   tmp_path / ".." / "out.csv", tmp_path / "unsafe."):
        with pytest.raises(ValueError):
            metrics.rebuild_metrics_exports([], jsonl_path=normal, csv_path=unsafe)
    assert normal.read_bytes() == b"original"
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("as_parent", [False, True])
def test_reparse_destination_rejected(tmp_path, monkeypatch, as_parent):
    # Simulate the Windows attribute without requiring symlink privileges.
    link = tmp_path / "linked"
    if as_parent:
        link.mkdir()
    else:
        link.touch()
    original = Path.lstat

    def lstat(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        if path == link:
            from types import SimpleNamespace
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400, st_nlink=info.st_nlink)
        return info

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="linked path"):
        metrics.rebuild_metrics_exports([], jsonl_path=tmp_path / "out.jsonl",
                                        csv_path=link / "out.csv" if as_parent else link)


def test_no_rng_consumption(tmp_path):
    record = record_for()
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    event = accepted(metrics.decode_epoch_metrics(metrics.encode_epoch_metrics(record)))
    export([event], tmp_path)
    assert random.getstate() == py_rng and torch.equal(torch.random.get_rng_state(), torch_rng)
    after = np.random.get_state()
    assert after[0] == np_rng[0] and after[2:] == np_rng[2:]
    np.testing.assert_array_equal(after[1], np_rng[1])
