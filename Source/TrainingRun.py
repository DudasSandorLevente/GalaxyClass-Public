"""TensorBoard projection of explicitly accepted training epochs.

Tags use the epoch index and the epoch/train, epoch/validation, and
epoch/runtime namespaces. An async writer failure can leave partial events.
The caller supplies accepted records from its authoritative commit mechanism.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
import os
from pathlib import Path
import sys
from typing import ContextManager, Literal, TextIO

from scripts.graph_cache_integrity import entry_type
from Source.TrainingMetrics import AcceptedEpochEvent, _event_bytes, _identifier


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

    def __post_init__(self):
        if type(self.mode) is not TensorBoardMode:
            raise ValueError("Expected a TensorBoardMode")
        for name in ("max_queue", "flush_secs"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class MonitorState:
    status: Literal["active", "disabled", "degraded", "closed"]
    writer_error: str | None = None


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

    @property
    def state(self) -> MonitorState:
        """Immutable status and the first writer error, if any."""
        return self._state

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
