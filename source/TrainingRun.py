"""Attempt-scoped training telemetry and projection of accepted epochs.

Tags use the epoch index and the epoch/train, epoch/validation, and
epoch/runtime namespaces. An async writer failure can leave partial events.
The caller supplies accepted records from its authoritative commit mechanism.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import ContextManager, Literal, TextIO

from scripts.graph_cache_integrity import entry_type
from source.TrainingEngine import BatchTelemetry, SplitResult
from source.TrainingMetrics import (
    AcceptedEpochEvent, EpochRuntime, MemorySample, SplitRuntime, _event_bytes, _identifier,
)
from source.TrainingLoaders import Coverage


class TensorBoardMode(StrEnum):
    DISABLED = "disabled"
    OPTIONAL = "optional"
    REQUIRED = "required"


@dataclass(frozen=True)
class MonitorConfig:
    """Writer settings. Defaults are starting values pending benchmarking."""

    mode: TensorBoardMode = TensorBoardMode.OPTIONAL
    max_queue: int = 10
    flush_secs: int = 30
    batch_every: int = 25
    progress_seconds: float = 5.0
    memory_seconds: float = 5.0
    console_progress: bool = True

    def __post_init__(self):
        if type(self.mode) is not TensorBoardMode:
            raise ValueError("Expected a TensorBoardMode")
        for name in ("max_queue", "flush_secs", "batch_every"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("progress_seconds", "memory_seconds"):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if type(self.console_progress) is not bool:
            raise ValueError("console_progress must be a bool")


@dataclass(frozen=True)
class MonitorState:
    status: Literal["active", "disabled", "degraded", "closed"]
    writer_error: str | None = None


def _finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _memory_bytes():
    import psutil

    return psutil.Process().memory_info().rss, psutil.virtual_memory().available


def _speed(samples, elapsed):
    rate = samples / elapsed if samples and elapsed > 0 else None
    return rate if _finite(rate) and rate > 0 else None


def _runtime(elapsed, samples, memory):
    return SplitRuntime(elapsed, _speed(samples, elapsed), tuple(memory),
                        max((sample.rss_bytes for sample in memory), default=None))


def _display(value):
    return "-" if value is None else f"{value:.2f}"


def _check_run_directory(path):
    if not isinstance(path, Path):
        raise TypeError("run_dir must be a Path")
    if (path.anchor.startswith(("\\\\?\\", "\\\\.\\"))
            or (path.anchor and not path.is_absolute())
            or any(part == ".." or part.endswith((".", " ")) or ":" in part
                   or getattr(os.path, "isreserved", lambda _: False)(part)
                   for part in path.parts if part != path.anchor)):
        raise ValueError(f"Unsafe run path: {path}")
    path = Path.cwd() / path
    for directory in (*reversed(path.parents), path):
        if entry_type(directory) != "directory":
            raise ValueError(f"Missing or invalid run directory: {directory}")
    if os.path.normcase(str(path.resolve(strict=True))) != os.path.normcase(str(path)):
        raise ValueError(f"Aliased run directory: {path}")
    return path


def _new_attempt(run_dir, attempt_id):
    run_dir = _check_run_directory(run_dir)
    attempts = run_dir / "attempts"
    attempts.mkdir(exist_ok=True)
    _check_run_directory(attempts)
    attempt = attempts / attempt_id
    attempt.mkdir()
    return _check_run_directory(attempt)


def _with_cleanup(primary, operation, label, *, prefer_interrupt=False):
    try:
        operation()
    except BaseException as error:
        if primary is None:
            return error
        if prefer_interrupt and isinstance(primary, Exception) and not isinstance(error, Exception):
            error.add_note(f"Earlier failure during cleanup: {primary!r}")
            return error
        if error is not primary:
            primary.add_note(f"{label}: {error!r}")
    return primary


def _open_writer(event_dir, config):
    from torch.utils.tensorboard import SummaryWriter

    # Keep a reference during initialization so a partially opened writer can close.
    writer = SummaryWriter.__new__(SummaryWriter)
    try:
        writer.__init__(log_dir=str(event_dir), max_queue=config.max_queue, flush_secs=config.flush_secs)
    except BaseException as primary:
        if getattr(writer, "all_writers", None) is not None:
            _with_cleanup(primary, writer.close, "TensorBoard initialization cleanup also failed")
        elif (file_writer := getattr(writer, "file_writer", None)) is not None:
            _with_cleanup(primary, file_writer.close, "Partial TensorBoard file writer cleanup also failed")
        raise
    return writer


def _publish_matrix(writer, tag, matrix, epoch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6, 5), dpi=100)
    try:
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.imshow(matrix, origin="upper", interpolation="nearest", cmap="Blues")
        labels = range(10)
        axis.set(xlabel="Predicted label", ylabel="True label", xticks=labels, yticks=labels)
        for true_label, row in enumerate(matrix):
            for predicted_label, count in enumerate(row):
                axis.text(predicted_label, true_label, str(count), ha="center", va="center")
        figure.tight_layout()
        # This unmanaged Agg figure has no pyplot registration.
        writer.add_figure(tag, figure, global_step=epoch, close=False)
    finally:
        primary = sys.exception()
        error = _with_cleanup(primary, figure.clear, "Confusion figure cleanup also failed")
        if primary is None and error is not None:
            raise error


def _publish_record(writer, record):
    """Emit the stable epoch tags with unscaled metrics and cache deltas."""
    def scalar(tag, value):
        if value is not None:
            writer.add_scalar(tag, value, global_step=record.epoch)

    for split, runtime in ((record.train, record.runtime.train), (record.validation, record.runtime.validation)):
        prefix = f"epoch/{split.split}"
        loss, metrics, coverage = split.loss, split.metrics, split.coverage
        ce = loss.cross_entropy.value
        weighted = None if loss.weighted_objective is None else loss.weighted_objective.value
        for tag, value in (
            ("loss/objective", ce if weighted is None else weighted),
            ("loss/cross_entropy", ce), ("loss/weighted_objective", weighted),
            ("metrics/accuracy", metrics.accuracy.value), ("metrics/macro_f1", metrics.macro_f1.value),
            ("metrics/balanced_accuracy", metrics.balanced_accuracy.value),
            ("runtime/seconds", runtime.elapsed_seconds), ("runtime/samples_per_second", runtime.samples_per_second),
            ("cache/hit_ratio", split.cache_activity.hit_ratio),
            ("coverage/samples", coverage.accepted_samples), ("coverage/batches", coverage.accepted_batches),
        ):
            scalar(f"{prefix}/{tag}", value)
        for name, count in split.cache_activity.counts._asdict().items():
            scalar(f"{prefix}/cache/{name}", count)
        for index, item in enumerate(metrics.per_class):
            if item.recall.valid:
                scalar(f"{prefix}/metrics/recall/class_{index}", item.recall.value)
        _publish_matrix(writer, f"{prefix}/metrics/confusion_matrix", metrics.confusion_matrix, record.epoch)
    for name in ("last", "mean", "max"):
        scalar(f"epoch/train/grad_norm/{name}", getattr(record.grad_norm, name))
    scalar("epoch/runtime/seconds", record.runtime.total.elapsed_seconds)
    scalar("epoch/runtime/sampled_max_rss_bytes", record.runtime.total.sampled_max_rss_bytes)


class SplitMonitor:
    """Observe one split and confirm its final engine result before context exit."""

    def __init__(self, owner, epoch, split, expected_samples, expected_batches, started):
        self._owner = owner
        self._epoch = epoch
        self._split = split
        self._expected_samples = expected_samples
        self._expected_batches = expected_batches
        self._started = started
        self._last = None
        self._memory = []
        self._memory_at = self._progress_at = None
        self._finished = False
        self._closed = False
        self._runtime = None

    @property
    def runtime(self) -> SplitRuntime:
        if self._runtime is None:
            raise RuntimeError("Split runtime requires successful split completion")
        return self._runtime

    def _sample(self, now):
        if now == self._memory_at:
            return
        self._memory_at = now
        sample = self._owner._sample_memory(now - self._started)
        if sample is not None:
            self._memory.append(sample)

    def _check_active(self):
        if self._closed or self._finished or self._owner.state.status == "closed":
            raise RuntimeError("Split monitor is closed or finished")

    def _check_event(self, event):
        if type(event) is not BatchTelemetry or event.split != self._split:
            raise ValueError("Unexpected batch telemetry split")
        if (type(event.batch_samples) is not int or type(event.coverage) is not Coverage
                or any(type(count) is not int for count in event.coverage[:-1])):
            raise ValueError("Invalid batch telemetry sample count or coverage")
        previous = self._last
        batch = previous.batch_index + 1 if previous else 1
        samples = (previous.coverage.accepted_samples if previous else 0) + event.batch_samples
        coverage = event.coverage
        if (type(event.batch_index) is not int
                or type(event.expected_batches) is not int or event.expected_batches != self._expected_batches
                or event.batch_index != batch or event.batch_samples <= 0 or batch > self._expected_batches
                or not samples <= self._expected_samples
                or (batch == self._expected_batches) != (samples == self._expected_samples)
                or coverage.expected_samples != self._expected_samples or coverage.accepted_batches != batch
                or not samples == coverage.accepted_samples == coverage.delivered_samples == coverage.unique_samples
                or coverage.missing_samples != self._expected_samples - samples or coverage.complete is not False):
            raise ValueError("Inconsistent batch telemetry counters")
        values = (event.objective, event.cross_entropy)
        if event.weighted_objective is not None:
            values += (event.weighted_objective,)
        expected_loss = values[-1]
        if (not all(_finite(value) and value >= 0 for value in values)
                or not math.isclose(event.objective, expected_loss, rel_tol=1e-12)):
            raise ValueError("Invalid batch telemetry loss")
        if self._split == "train":
            if (type(event.epoch) is not int or event.epoch != self._epoch
                    or type(event.global_step) is not int or event.global_step < batch
                    or (previous and event.global_step != previous.global_step + 1)
                    or not _finite(event.grad_norm_pre_clip) or event.grad_norm_pre_clip < 0
                    or type(event.learning_rates) is not tuple or not event.learning_rates
                    or not all(_finite(lr) and lr > 0 for lr in event.learning_rates)
                    or (previous and len(event.learning_rates) != len(previous.learning_rates))):
                raise ValueError("Invalid train step telemetry")
        elif (event.epoch is not None or event.global_step is not None or event.grad_norm_pre_clip is not None
              or event.learning_rates != ()):
            raise ValueError("Validation telemetry must omit optimizer data")

    def observe(self, event: BatchTelemetry) -> None:
        """Receive one provisional notification after engine batch acceptance."""
        self._check_active()
        self._check_event(event)
        now = self._owner._now()
        self._last = event
        config = self._owner._config
        first = event.batch_index == 1
        last = event.batch_index == self._expected_batches
        elapsed = now - self._started
        count = event.coverage.accepted_samples
        rate = _speed(count, elapsed)
        eta = None if rate is None else (self._expected_samples - count) / rate
        if last or now - self._memory_at >= config.memory_seconds:
            self._sample(now)
        memory = self._memory[-1] if self._memory and not self._owner._memory_unavailable else None
        if config.console_progress and (
            first or last or now - self._progress_at >= config.progress_seconds
        ):
            step_values = "" if event.global_step is None else (
                f" grad={event.grad_norm_pre_clip:.6g} lr="
                + ",".join(f"{value:.6g}" for value in event.learning_rates)
            )
            rss = "-" if memory is None else str(memory.rss_bytes)
            ram = "-" if memory is None else str(memory.available_ram_bytes)
            self._owner._progress(
                f"epoch={self._epoch} split={self._split} batches={event.batch_index}/{self._expected_batches} "
                f"samples={count}/{self._expected_samples} ({100 * count / self._expected_samples:.1f}%) "
                f"elapsed={elapsed:.2f}s rate={_display(rate)} samples/s loss={event.objective:.6g}"
                f"{step_values} rss_bytes={rss} available_ram_bytes={ram} eta={_display(eta)}s"
            )
            self._progress_at = now
        if event.global_step is not None and (first or last or event.batch_index % config.batch_every == 0):
            self._owner._publish_step(event, rate, eta, memory)

    def finish(self, result: SplitResult) -> None:
        """Confirm the engine's completed result. Runtime is available after exit."""
        self._check_active()
        if (type(result) is not SplitResult or result.split != self._split or not result.coverage.complete
                or self._last is None or self._last.batch_index != self._expected_batches
                or result.coverage != self._last.coverage._replace(complete=True)):
            raise ValueError("Split result does not match complete observed coverage")
        self._finished = True


class EpochMeasurement:
    """Caller-owned measurement window around both engine split calls."""

    def __init__(self, epoch, started):
        self._epoch = epoch
        self._started = started
        self._splits = []
        self._runtime = None
        self._failed = False

    @property
    def runtime(self) -> EpochRuntime:
        if self._runtime is None:
            raise RuntimeError("Epoch runtime requires two successfully completed splits")
        return self._runtime


class RunMonitor:
    """Attempt-scoped monitor. Create it using open_run_monitor."""

    def __init__(self, run_id: str, attempt_id: str, config: MonitorConfig, log: TextIO):
        self._run_id = run_id
        self._attempt_id = attempt_id
        self._config = config
        self._log = log
        self._writer = None
        self._last_event = None
        self._state = MonitorState("disabled")
        self._measurement = None
        self._split_monitor = None
        self._clock_at = None
        self._memory_unavailable = False

    @property
    def state(self) -> MonitorState:
        """Immutable status and the first writer error, if any."""
        return self._state

    def _now(self):
        value = perf_counter()
        if not _finite(value) or (self._clock_at is not None and value < self._clock_at):
            raise ValueError("Invalid monotonic telemetry clock")
        self._clock_at = value
        return value

    def _progress(self, text):
        print(text, flush=True)
        print(text, file=self._log, flush=True)

    def _sample_memory(self, elapsed):
        if self._memory_unavailable:
            return None
        try:
            rss, available = _memory_bytes()
            if any(type(value) is not int or value < 0 for value in (rss, available)):
                raise ValueError("Invalid memory counters")
        except Exception as error:
            self._memory_unavailable = True
            text = f"Memory telemetry unavailable for {self._attempt_id}: {error!r}"
            print(text, file=sys.stderr, flush=True)
            print(text, file=self._log, flush=True)
            return None
        return MemorySample(elapsed, rss, available)

    @contextmanager
    def measure_epoch(self, epoch: int) -> Iterator[EpochMeasurement]:
        """Measure the outer epoch window, including time between the splits."""
        if self.state.status == "closed" or self._measurement is not None:
            raise RuntimeError("Monitor is closed or already measuring an epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative epoch index")
        measurement = EpochMeasurement(epoch, self._now())
        self._measurement = measurement
        try:
            memory = []
            if (sample := self._sample_memory(0.0)) is not None:
                memory.append(sample)
            yield measurement
            if self.state.status == "closed" or measurement._failed or len(measurement._splits) != 2:
                raise RuntimeError("Epoch measurement requires completed train and validation splits")
            train, validation = measurement._splits
            for split in (train, validation):
                offset = split._started - measurement._started
                memory.extend(MemorySample(offset + sample.elapsed_seconds, sample.rss_bytes,
                                           sample.available_ram_bytes) for sample in split.runtime.memory_samples)
            if (sample := self._sample_memory(self._now() - measurement._started)) is not None:
                memory.append(sample)
            total = _runtime(self._now() - measurement._started,
                             train._expected_samples + validation._expected_samples, memory)
            measurement._runtime = EpochRuntime(train.runtime, validation.runtime, total)
        finally:
            self._measurement = None

    @contextmanager
    def begin_split(
        self, split: Literal["train", "validation"], *, expected_samples: int, expected_batches: int,
    ) -> Iterator[SplitMonitor]:
        """Measure one split from before data iteration through final sampling."""
        measurement = self._measurement
        if (self.state.status == "closed" or measurement is None or measurement._failed
                or self._split_monitor is not None):
            raise RuntimeError("A live epoch and no other active split are required")
        index = len(measurement._splits)
        if index >= 2 or split != ("train", "validation")[index]:
            raise ValueError("Expected train followed by validation")
        if (type(expected_samples) is not int or type(expected_batches) is not int
                or not 0 < expected_batches <= expected_samples):
            raise ValueError("Invalid expected samples or batches")
        started = self._now()
        active = SplitMonitor(self, measurement._epoch, split, expected_samples, expected_batches, started)
        self._split_monitor = active
        try:
            active._sample(started)
            yield active
            if not active._finished or self.state.status == "closed":
                raise RuntimeError("Split measurement requires a completed engine result")
            active._sample(self._now())
            active._runtime = _runtime(self._now() - started, expected_samples, active._memory)
            measurement._splits.append(active)
        except BaseException:
            measurement._failed = True
            raise
        finally:
            active._closed = True
            self._split_monitor = None

    def _publish_step(self, event, rate, eta, memory):
        if self._writer is None:
            return
        scalars = (
            ("step/train/loss", event.objective),
            ("step/train/cross_entropy", event.cross_entropy),
            ("step/train/weighted_objective", event.weighted_objective),
            ("step/train/gradient_norm", event.grad_norm_pre_clip),
            ("step/runtime/samples_per_second", rate),
            ("step/runtime/eta_seconds", eta),
            ("step/runtime/rss_sampled_bytes", None if memory is None else memory.rss_bytes),
            ("step/runtime/available_ram_bytes", None if memory is None else memory.available_ram_bytes),
        )
        try:
            for tag, value in scalars:
                if value is not None:
                    self._writer.add_scalar(tag, value, global_step=event.global_step)
            for index, value in enumerate(event.learning_rates):
                self._writer.add_scalar(f"step/optimizer/lr/group_{index}", value, global_step=event.global_step)
        except BaseException as error:
            self._writer_failure("batch publication", error)

    def _start(self, event_dir):
        if self._config.mode is TensorBoardMode.DISABLED:
            return
        try:
            self._writer = _open_writer(event_dir, self._config)
        except Exception as error:
            if self._config.mode is TensorBoardMode.REQUIRED:
                self._report_error("initialization", error, "closed")
                raise
            self._report_error("initialization", error, "degraded")
        else:
            self._state = MonitorState("active")

    def _report_error(self, operation, error, status):
        first = self._state.writer_error
        text = f"TensorBoard {operation} failed ({self._run_id}/{self._attempt_id}): {error!r}"
        if notes := getattr(error, "__notes__", ()):
            text = "\n".join((text, *notes))
        self._state = MonitorState(status, first or text)
        if first is None:
            _with_cleanup(error, lambda: print(text, file=sys.stderr, flush=True), "Console diagnostic also failed")
            _with_cleanup(error, lambda: print(text, file=self._log, flush=True), "Attempt diagnostic also failed")

    def _detach_writer(self, primary=None, *, flush=False):
        writer, self._writer = self._writer, None
        if writer is not None:
            prefer_interrupt = self._config.mode is TensorBoardMode.OPTIONAL
            if flush:
                primary = _with_cleanup(primary, writer.flush, "TensorBoard final flush also failed")
            primary = _with_cleanup(primary, writer.close, "TensorBoard writer close also failed",
                                    prefer_interrupt=prefer_interrupt)
        return primary

    def _writer_failure(self, operation, error):
        optional = self._config.mode is TensorBoardMode.OPTIONAL and isinstance(error, Exception)
        failure = self._detach_writer(error)
        if optional and failure is error:
            self._report_error(operation, error, "degraded")
            return
        self._report_error(operation, failure, self.state.status)
        _with_cleanup(failure, self.close, "Monitor close also failed")
        raise failure

    def publish_accepted_epoch(self, event: AcceptedEpochEvent) -> None:
        """Validate one event and flush its derived TensorBoard points."""
        if self.state.status == "closed":
            raise RuntimeError("Run monitor is closed")
        if type(event) is not AcceptedEpochEvent:
            raise ValueError("Expected AcceptedEpochEvent")
        _event_bytes(event)
        record = event.record
        if (record.run_id, record.attempt_id) != (self._run_id, self._attempt_id):
            raise ValueError("Accepted epoch run or attempt does not match monitor")
        if self._last_event is not None:
            previous = self._last_event.record
            if record.epoch == previous.epoch:
                if event == self._last_event:
                    return
                raise ValueError("Conflicting accepted events for one epoch")
            if record.epoch != previous.epoch + 1 or record.initial_global_step != previous.next_global_step:
                raise ValueError("Discontinuous epoch or global step sequence")
        if self._writer is not None:
            try:
                _publish_record(self._writer, record)
            except BaseException as error:
                self._writer_failure("publication", error)
            else:
                self.flush()
        self._last_event = event

    def flush(self) -> None:
        """Flush a live writer. Disabled, degraded and closed monitors are safe no-ops."""
        if self._writer is not None:
            try:
                self._writer.flush()
            except BaseException as error:
                self._writer_failure("flush", error)

    def close(self) -> None:
        """Flush and close at most once, retaining the first writer failure."""
        if self.state.status == "closed" and self._log.closed:
            return
        primary = self._detach_writer(flush=True)
        if primary is not None:
            self._report_error("close", primary, "closed")
        else:
            self._state = MonitorState("closed", self.state.writer_error)
        log_error = _with_cleanup(None, self._log.close, "Attempt log close also failed")
        if primary is not None and log_error is not None:
            primary.add_note(f"Attempt log close also failed: {log_error!r}")
        if primary is not None and (not isinstance(primary, Exception)
                                    or self._config.mode is TensorBoardMode.REQUIRED):
            raise primary
        if log_error is not None:
            raise log_error


@contextmanager
def _monitor_context(run_dir, run_id, attempt_id, config):
    if type(config) is not MonitorConfig:
        raise ValueError("Expected MonitorConfig")
    _identifier(run_id, "run_id")
    _identifier(attempt_id, "attempt_id")
    attempt = _new_attempt(run_dir, attempt_id)
    log = (attempt / "console.log").open("x", encoding="utf-8")
    monitor = RunMonitor(run_id, attempt_id, config, log)
    try:
        monitor._start(attempt / "tensorboard")
        yield monitor
    finally:
        primary = sys.exception()
        error = _with_cleanup(primary, monitor.close, "Monitor cleanup also failed")
        if primary is None and error is not None:
            raise error


def open_run_monitor(
    run_dir: Path,
    *,
    run_id: str,
    attempt_id: str,
    config: MonitorConfig,
) -> ContextManager[RunMonitor]:
    """Open a new attempt under an existing, plain run directory."""
    return _monitor_context(run_dir, run_id, attempt_id, config)
