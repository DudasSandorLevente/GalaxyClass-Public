"""Version 1 training metrics and rebuildable accepted-epoch exports.

JSON uses sorted keys, compact separators, UTF-8 without BOM and no final LF.
JSONL adds one LF per record. CSV uses CSV_COLUMNS and LF, with empty nulls.
IDs use 1-64 ASCII letters, digits, underscores or hyphens, starting alphanumeric.
Float comparisons allow relative error 1e-12, without an absolute tolerance
except for monotonic timing boundaries (1 ns). RSS maxima are sampled values.
"""

from collections.abc import Iterable
import csv
from dataclasses import dataclass, fields, is_dataclass
from functools import cache
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from scripts.graph_cache_integrity import entry_type, invalid_constant, unique_keys
from Source.CachedGalaxyDataset import CacheStats
from Source.TrainingEngine import ClassificationMetrics, EpochResult, LossResult, SplitResult
from Source.TrainingLoaders import CacheActivity, Coverage


@dataclass(frozen=True)
class MemorySample:
    elapsed_seconds: float
    rss_bytes: int
    available_ram_bytes: int


@dataclass(frozen=True)
class SplitRuntime:
    elapsed_seconds: float
    samples_per_second: float | None
    memory_samples: tuple[MemorySample, ...]
    sampled_max_rss_bytes: int | None


@dataclass(frozen=True)
class EpochRuntime:
    train: SplitRuntime
    validation: SplitRuntime
    total: SplitRuntime


@dataclass(frozen=True)
class GradientNorm:
    last: float
    mean: float
    max: float


@dataclass(frozen=True)
class CacheMetrics:
    initial: CacheStats
    final: CacheStats
    counts: CacheStats
    hit_ratio: float


@dataclass(frozen=True)
class SplitMetrics:
    split: str
    coverage: Coverage
    cache_activity: CacheMetrics
    loss: LossResult
    metrics: ClassificationMetrics


@dataclass(frozen=True)
class EpochMetrics:
    schema_version: int
    run_id: str
    attempt_id: str
    epoch: int
    initial_global_step: int
    next_global_step: int
    optimizer_steps: int
    train: SplitMetrics
    validation: SplitMetrics
    grad_norm: GradientNorm
    runtime: EpochRuntime


@dataclass(frozen=True)
class AcceptedEpochEvent:
    """An explicitly accepted event. The caller authenticates the commit chain."""

    record: EpochMetrics
    record_sha256: str
    commit_id: str

    def __post_init__(self):
        _event_bytes(self)


def _identifier(value, label):
    if (type(value) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is None
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", value, re.IGNORECASE)):
        raise ValueError(f"Unsafe {label}")


def build_epoch_metrics(
    train: EpochResult,
    validation: SplitResult,
    *,
    run_id: str,
    attempt_id: str,
    runtime: EpochRuntime,
) -> EpochMetrics:
    """Build and validate a v1 record without accepting or publishing an epoch."""
    if type(train) is not EpochResult or type(validation) is not SplitResult:
        raise ValueError("Expected engine EpochResult and validation SplitResult")

    def snapshot(split):
        activity = split.cache_activity
        return SplitMetrics(split.split, split.coverage,
                            CacheMetrics(activity.initial, activity.final, activity.counts, activity.hit_rate),
                            split.loss, split.metrics)

    record = EpochMetrics(
        1, run_id, attempt_id, train.epoch, train.initial_global_step, train.next_global_step,
        train.optimizer_steps, snapshot(train.train), snapshot(validation),
        GradientNorm(train.grad_norm_last, train.grad_norm_mean, train.grad_norm_max), runtime,
    )
    encode_epoch_metrics(record)
    return record


@cache
def _record_fields(record_type):
    hints = get_type_hints(record_type)
    names = (field.name for field in fields(record_type)) if is_dataclass(record_type) else record_type._fields
    return {name: hints[name] for name in names}


def _convert(value, expected, path, *, decode):
    """Use the declared v1 record shape for both strict JSON directions."""
    origin = get_origin(expected)
    if origin is UnionType:
        if value is None:
            return None
        return _convert(value, get_args(expected)[0], path, decode=decode)
    if origin is tuple:
        if type(value) is not (list if decode else tuple):
            raise ValueError(f"{path}: expected {'array' if decode else 'tuple'}")
        item_type = get_args(expected)[0]
        items = [_convert(item, item_type, f"{path}[{i}]", decode=decode) for i, item in enumerate(value)]
        return tuple(items) if decode else items
    if expected in (str, bool, int):
        if type(value) is not expected:
            raise ValueError(f"{path}: expected {expected.__name__}")
        return value
    if expected is float:
        if type(value) not in (int, float):
            raise ValueError(f"{path}: expected a finite number")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"{path}: expected a finite number") from error
        if not math.isfinite(number):
            raise ValueError(f"{path}: expected a finite number")
        return number

    schema = _record_fields(expected)
    if decode:
        if type(value) is not dict or value.keys() != schema.keys():
            raise ValueError(f"{path}: fields must be exactly {', '.join(schema)}")
        return expected(**{key: _convert(value[key], hint, f"{path}.{key}", decode=True)
                           for key, hint in schema.items()})
    if type(value) is not expected:
        raise ValueError(f"{path}: expected {expected.__name__}")
    return {key: _convert(getattr(value, key), hint, f"{path}.{key}", decode=False)
            for key, hint in schema.items()}


def _close(value, expected):
    return math.isclose(value, expected, rel_tol=1e-12)


def _check_metric(metric, numerator, denominator):
    expected = numerator / denominator if denominator else 0.0
    if metric.valid is not bool(denominator) or not 0 <= metric.value <= 1 or not _close(metric.value, expected):
        raise ValueError("Classification metric or validity disagrees with confusion matrix")
    return expected


def _check_classification(metrics, samples):
    matrix = metrics.confusion_matrix
    if len(matrix) != 10 or any(len(row) != 10 or min(row) < 0 for row in matrix):
        raise ValueError("Expected a nonnegative 10x10 confusion matrix")
    if sum(map(sum, matrix)) != samples or len(metrics.per_class) != 10:
        raise ValueError("Confusion matrix sample count or class count is inconsistent")
    f1_scores, recalls = [], []
    for index, (row, column, item) in enumerate(zip(matrix, zip(*matrix), metrics.per_class, strict=True)):
        support, predicted, tp = sum(row), sum(column), row[index]
        if item.support != support:
            raise ValueError("Class support disagrees with confusion matrix")
        _check_metric(item.precision, tp, predicted)
        recall = _check_metric(item.recall, tp, support)
        f1_scores.append(_check_metric(item.f1, 2 * tp, support + predicted))
        if support:
            recalls.append(recall)
    _check_metric(metrics.accuracy, sum(matrix[i][i] for i in range(10)), samples)
    _check_metric(metrics.macro_f1, math.fsum(f1_scores), 10)
    _check_metric(metrics.balanced_accuracy, math.fsum(recalls), len(recalls))


def _check_split(result, split):
    coverage = result.coverage
    samples = coverage.accepted_samples
    if result.split != split or coverage != Coverage(samples, samples, samples, samples,
                                                      coverage.accepted_batches, 0, True):
        raise ValueError(f"Invalid {split} identity or incomplete coverage")
    if not 0 < coverage.accepted_batches <= samples:
        raise ValueError(f"Invalid {split} accepted batch count")
    loss = result.loss
    for total in (loss.cross_entropy, loss.weighted_objective):
        if total is not None and (total.numerator < 0 or total.denominator <= 0 or not math.isfinite(total.value)):
            raise ValueError(f"Invalid {split} loss totals")
    if loss.cross_entropy.denominator != samples:
        raise ValueError(f"Invalid {split} cross entropy denominator")
    _check_classification(result.metrics, samples)
    activity = result.cache_activity
    expected = CacheActivity(activity.initial, activity.final)
    for counts in (activity.initial, activity.final, activity.counts):
        if min(counts) < 0 or counts.misses != counts.successful_loads + counts.failed_loads:
            raise ValueError(f"Invalid {split} cache counters")
    if (activity.counts != expected.counts or activity.counts.failed_loads != 0
            or activity.counts.hits + activity.counts.misses != samples
            or not 0 <= activity.hit_ratio <= 1 or not _close(activity.hit_ratio, expected.hit_rate)):
        raise ValueError(f"Invalid {split} cache activity")


def _check_runtime(runtime, samples):
    elapsed = runtime.elapsed_seconds
    if elapsed < 0:
        raise ValueError("Negative runtime")
    rate = runtime.samples_per_second
    if rate is not None and (elapsed == 0 or rate < 0 or not _close(rate, samples / elapsed)):
        raise ValueError("Invalid runtime throughput")
    previous = 0.0
    for sample in runtime.memory_samples:
        if (not previous <= sample.elapsed_seconds or sample.elapsed_seconds > elapsed + 1e-9
                or min(sample.rss_bytes, sample.available_ram_bytes) < 0):
            raise ValueError("Invalid runtime memory sample")
        previous = sample.elapsed_seconds
    if runtime.sampled_max_rss_bytes != max((sample.rss_bytes for sample in runtime.memory_samples), default=None):
        raise ValueError("Invalid sampled maximum RSS")


def _validate(record):
    if record.schema_version != 1:
        raise ValueError("Unsupported epoch metrics schema version")
    _identifier(record.run_id, "run_id")
    _identifier(record.attempt_id, "attempt_id")
    if (min(record.epoch, record.initial_global_step, record.next_global_step) < 0
            or record.next_global_step - record.initial_global_step != record.optimizer_steps
            or record.optimizer_steps != record.train.coverage.accepted_batches):
        raise ValueError("Invalid epoch or global step counters")
    _check_split(record.train, "train")
    _check_split(record.validation, "validation")
    if ((record.train.loss.weighted_objective is None) != (record.validation.loss.weighted_objective is None)):
        raise ValueError("Train and validation weighting modes disagree")
    norm = record.grad_norm
    if min(norm.last, norm.mean, norm.max) < 0 or norm.last > norm.max or (
        norm.mean > norm.max and not _close(norm.mean, norm.max)
    ):
        raise ValueError("Invalid pre-clipping gradient norms")
    runtime = record.runtime
    train, validation = (split.coverage.accepted_samples for split in (record.train, record.validation))
    _check_runtime(runtime.train, train)
    _check_runtime(runtime.validation, validation)
    _check_runtime(runtime.total, train + validation)
    if runtime.total.elapsed_seconds + 1e-9 < runtime.train.elapsed_seconds + runtime.validation.elapsed_seconds:
        raise ValueError("Total epoch runtime is shorter than its splits")


def encode_epoch_metrics(record: EpochMetrics) -> bytes:
    """Return one canonical JSON document, without a trailing newline."""
    data = _convert(record, EpochMetrics, "epoch_metrics", decode=False)
    _validate(_convert(data, EpochMetrics, "epoch_metrics", decode=True))
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def decode_epoch_metrics(payload: bytes) -> EpochMetrics:
    """Parse strict v1 JSON. JSON numbers for float fields normalize to floats."""
    if type(payload) is not bytes:
        raise ValueError("Expected UTF-8 JSON bytes")
    data = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    record = _convert(data, EpochMetrics, "epoch_metrics", decode=True)
    _validate(record)
    return record


def _event_bytes(event):
    _identifier(event.commit_id, "commit_id")
    digest = event.record_sha256
    if type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid record SHA-256")
    payload = encode_epoch_metrics(event.record)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Record SHA-256 mismatch")
    return payload


_EPOCH_COLUMNS = ("run_id", "attempt_id", "epoch", "initial_global_step", "next_global_step", "optimizer_steps")
_SPLIT_COLUMNS = (
    "cross_entropy", "weighted_objective", "accuracy", "macro_f1", "balanced_accuracy",
    "elapsed_seconds", "samples_per_second", "cache_hits", "cache_misses",
    "cache_successful_loads", "cache_failed_loads", "cache_hit_ratio",
    "accepted_samples", "accepted_batches", "sampled_max_rss_bytes",
) + tuple(f"recall_class_{label}{suffix}" for label in range(10) for suffix in ("", "_valid"))
CSV_COLUMNS = (
    _EPOCH_COLUMNS
    + tuple(f"{split}_{column}" for split in ("train", "validation") for column in _SPLIT_COLUMNS)
    + ("grad_norm_last", "grad_norm_mean", "grad_norm_max", "epoch_elapsed_seconds",
       "epoch_samples_per_second", "epoch_sampled_max_rss_bytes")
)


def _csv_row(record):
    yield from (getattr(record, name) for name in _EPOCH_COLUMNS)
    for split, runtime in ((record.train, record.runtime.train), (record.validation, record.runtime.validation)):
        loss, metrics, activity, coverage = split.loss, split.metrics, split.cache_activity, split.coverage
        yield loss.cross_entropy.value
        yield None if loss.weighted_objective is None else loss.weighted_objective.value
        yield from (metrics.accuracy.value, metrics.macro_f1.value, metrics.balanced_accuracy.value,
                    runtime.elapsed_seconds, runtime.samples_per_second)
        yield from activity.counts
        yield from (activity.hit_ratio, coverage.accepted_samples, coverage.accepted_batches,
                    runtime.sampled_max_rss_bytes)
        for item in metrics.per_class:
            yield item.recall.value
            yield int(item.recall.valid)
    norm, total = record.grad_norm, record.runtime.total
    yield from (norm.last, norm.mean, norm.max, total.elapsed_seconds,
                total.samples_per_second, total.sampled_max_rss_bytes)


def _export_contents(events):
    jsonl = []
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    previous = None
    for event in events:
        if type(event) is not AcceptedEpochEvent:
            raise ValueError("Expected AcceptedEpochEvent")
        payload = _event_bytes(event)
        record = event.record
        if previous is None:
            if record.epoch != 0:
                raise ValueError("Accepted epoch chain must begin at epoch 0")
        else:
            last_event, last_payload = previous
            last = last_event.record
            if record.run_id != last.run_id:
                raise ValueError("Mixed run IDs in accepted epoch chain")
            if record.epoch == last.epoch:
                if payload == last_payload and event == last_event:
                    continue
                raise ValueError("Conflicting accepted events for one epoch")
            if record.epoch != last.epoch + 1 or record.initial_global_step != last.next_global_step:
                raise ValueError("Discontinuous epoch or global step sequence")
        previous = event, payload
        jsonl.append(payload + b"\n")
        writer.writerow(_csv_row(record))
    return b"".join(jsonl), output.getvalue().encode("utf-8")


def _check_destination(path):
    if not isinstance(path, Path):
        raise TypeError("Export path must be a Path")
    if (not path.name or path.anchor.startswith(("\\\\?\\", "\\\\.\\"))
            or (path.anchor and not path.is_absolute())
            or any(part == ".." or part.endswith((".", " ")) or ":" in part
                   or getattr(os.path, "isreserved", lambda _: False)(part)
                   for part in path.parts if part != path.anchor)):
        raise ValueError(f"Unsafe export path: {path}")
    path = Path.cwd() / path
    for parent in reversed(path.parents):
        if entry_type(parent) != "directory":
            raise ValueError(f"Missing or invalid export parent: {parent}")
    kind = entry_type(path)
    if kind not in (None, "file"):
        raise ValueError(f"Invalid export target: {path}")
    existing = path if kind == "file" else path.parent
    if os.path.normcase(str(existing.resolve(strict=True))) != os.path.normcase(str(existing)):
        raise ValueError(f"Aliased export path: {path}")
    return path


def rebuild_metrics_exports(
    events: Iterable[AcceptedEpochEvent],
    *,
    jsonl_path: Path,
    csv_path: Path,
) -> None:
    """Rebuild both views from epoch zero, with adjacent identical retries allowed.

    Each replacement is atomic on its own. Run ownership is the caller's
    responsibility. Rebuild both views again after a partial publication.
    """
    jsonl, csv_bytes = _export_contents(events)
    paths = (_check_destination(jsonl_path), _check_destination(csv_path))
    if paths[0] == paths[1] or (
        paths[0].exists() and paths[1].exists() and paths[0].samefile(paths[1])
    ):
        raise ValueError("JSONL and CSV export targets must be distinct")
    temporaries = []
    try:
        for path, data in zip(paths, (jsonl, csv_bytes), strict=True):
            stream = NamedTemporaryFile(dir=path.parent, prefix=".metrics-", suffix=".tmp", delete=False)
            try:
                temporaries.append(Path(stream.name))
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            finally:
                primary = sys.exception()
                try:
                    stream.close()
                except BaseException as error:
                    if primary is None:
                        raise
                    primary.add_note(f"Export stream close also failed: {error!r}")
        for path in paths:
            _check_destination(path)
        for temporary, path in zip(temporaries, paths, strict=True):
            os.replace(temporary, path)
    finally:
        primary = sys.exception()
        cleanup_error = None
        for temporary in temporaries:
            try:
                temporary.unlink(missing_ok=True)
            except BaseException as error:
                if primary is not None:
                    primary.add_note(f"Export cleanup also failed: {error!r}")
                elif cleanup_error is None:
                    cleanup_error = error
        if cleanup_error is not None:
            raise cleanup_error
