from dataclasses import FrozenInstanceError, replace
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import weakref

import numpy as np
from PIL import Image
import pytest

from source import TrainingRun as run
from source.TrainingMetrics import encode_epoch_metrics
from test_training_metrics import accepted, record_for


def open_monitor(tmp_path, mode=run.TensorBoardMode.OPTIONAL, attempt="attempt-0", **kwargs):
    return run.open_run_monitor(tmp_path, run_id="run-test", attempt_id=attempt,
                                config=run.MonitorConfig(mode, **kwargs))


def test_config_defaults_and_immutability():
    config = run.MonitorConfig()
    assert (config.mode, config.max_queue, config.flush_secs) == (run.TensorBoardMode.OPTIONAL, 10, 30)
    with pytest.raises(FrozenInstanceError):
        config.max_queue = 1


@pytest.mark.parametrize("options", [
    {"mode": "optional"}, {"mode": None}, {"max_queue": True}, {"max_queue": 0},
    {"max_queue": 1.5}, {"flush_secs": False}, {"flush_secs": -1}, {"flush_secs": "30"},
])
def test_bad_configuration(options):
    with pytest.raises(ValueError):
        run.MonitorConfig(**options)


def test_disabled_and_closed(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("disabled monitor opened a writer")

    monkeypatch.setattr(run, "_open_writer", forbidden)
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED) as monitor:
        state = monitor.state
        assert state.status == "disabled"
        with pytest.raises(FrozenInstanceError):
            state.status = "active"
        monitor.publish_accepted_epoch(accepted(record_for()))
        monitor.flush()
        assert monitor._log.closed is False
    monitor.flush()
    monitor.close()
    assert monitor.state.status == "closed" and monitor._log.closed
    assert (tmp_path / "attempts/attempt-0/console.log").is_file()
    assert not (tmp_path / "attempts/attempt-0/tensorboard").exists()
    with pytest.raises(RuntimeError, match="closed"):
        monitor.publish_accepted_epoch(accepted(record_for()))


def test_bad_paths_leave_existing_attempt_alone(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        with open_monitor(tmp_path / "missing"):
            pytest.fail("unexpected monitor")
    with pytest.raises(ValueError, match="Unsafe"):
        with open_monitor(tmp_path / ".."):
            pytest.fail("unexpected monitor")
    with pytest.raises(ValueError, match="attempt_id"):
        with open_monitor(tmp_path, attempt="CON"):
            pytest.fail("unexpected monitor")
    with pytest.raises(ValueError, match="run_id"):
        with run.open_run_monitor(tmp_path, run_id="../run", attempt_id="attempt-0", config=run.MonitorConfig()):
            pytest.fail("unexpected monitor")
    assert not list(tmp_path.iterdir())
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED):
        pass
    log = tmp_path / "attempts/attempt-0/console.log"
    log.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with open_monitor(tmp_path):
            pytest.fail("reused existing attempt")
    assert log.read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize("component", ["run", "attempts"])
def test_reparse_redirect_rejected(tmp_path, monkeypatch, component):
    from types import SimpleNamespace
    blocked = tmp_path if component == "run" else tmp_path / "attempts"
    blocked.mkdir(exist_ok=True)
    lstat = Path.lstat

    def fake_lstat(path, *args, **kwargs):
        result = lstat(path, *args, **kwargs)
        if path == blocked:
            return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=0x400, st_nlink=result.st_nlink)
        return result

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(ValueError, match="linked path"):
        with open_monitor(tmp_path):
            pytest.fail("followed a reparse point")
    assert not list(blocked.iterdir())


def expected_scalar_tags(weighted):
    fields = {
        "loss/objective", "loss/cross_entropy", "metrics/accuracy", "metrics/macro_f1",
        "metrics/balanced_accuracy", "runtime/seconds", "runtime/samples_per_second",
        "cache/hits", "cache/misses", "cache/successful_loads", "cache/failed_loads", "cache/hit_ratio",
        "coverage/samples", "coverage/batches",
    }
    if weighted:
        fields.add("loss/weighted_objective")
    train = fields | {"metrics/recall/class_0", "metrics/recall/class_1", "metrics/recall/class_2"}
    validation = fields | {"metrics/recall/class_0", "metrics/recall/class_2"}
    validation.remove("runtime/samples_per_second")
    return ({f"epoch/train/{name}" for name in train}
            | {f"epoch/validation/{name}" for name in validation}
            | {"epoch/train/grad_norm/last", "epoch/train/grad_norm/mean", "epoch/train/grad_norm/max",
               "epoch/runtime/seconds", "epoch/runtime/sampled_max_rss_bytes"})


@pytest.mark.parametrize(("mode", "weighted", "start"), [
    (run.TensorBoardMode.OPTIONAL, False, 0), (run.TensorBoardMode.REQUIRED, True, 4),
])
def test_real_events_and_asymmetric_figures(tmp_path, monkeypatch, mode, weighted, start):
    import gc
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    original = SummaryWriter.add_figure
    observed = []

    def add_figure(writer, tag, figure, global_step, close):
        assert isinstance(figure.canvas, FigureCanvasAgg)
        axis, = figure.axes
        assert axis.get_xlabel() == "Predicted label" and axis.get_ylabel() == "True label"
        assert list(axis.get_xticks()) == list(axis.get_yticks()) == list(range(10))
        matrix = axis.images[0].get_array()
        labels = {text.get_position(): text.get_text() for text in axis.texts}
        assert len(labels) == 100
        assert all(labels[col, row] == str(matrix[row, col]) for row in range(10) for col in range(10))
        if "/train/" in tag:
            assert matrix[0, 1] == 1 and matrix[1, 0] == 0
        else:
            assert matrix[0, 2] == 1 and matrix[2, 0] == 0
        observed.append(weakref.ref(figure))
        return original(writer, tag, figure, global_step=global_step, close=close)

    monkeypatch.setattr(SummaryWriter, "add_figure", add_figure)
    configs = {key: matplotlib.rcParams[key] for key in ("figure.dpi", "image.cmap", "font.size")}
    backend = matplotlib.get_backend(auto_select=False)
    first = record_for(weighted=weighted, epoch=start)
    first = replace(first, runtime=replace(first.runtime, validation=replace(first.runtime.validation,
                                                                             samples_per_second=None)))
    next_epoch = replace(first, epoch=start + 1, initial_global_step=9, next_global_step=11)
    first_bytes = encode_epoch_metrics(first)
    event = accepted(first)
    with open_monitor(tmp_path, mode, max_queue=3, flush_secs=9) as monitor:
        assert monitor.state.status == "active"
        assert (monitor._writer.max_queue, monitor._writer.flush_secs) == (3, 9)
        monitor.publish_accepted_epoch(event)
        monitor.publish_accepted_epoch(event)
        monitor.publish_accepted_epoch(accepted(next_epoch))
        monitor.flush()
    assert monitor.state.status == "closed" and monitor.state.writer_error is None
    assert {key: matplotlib.rcParams[key] for key in configs} == configs
    assert matplotlib.get_backend(auto_select=False) == backend
    assert encode_epoch_metrics(first) == first_bytes and event == accepted(first)
    gc.collect()
    assert len(observed) == 4 and all(ref() is None for ref in observed)

    event_dir = tmp_path / "attempts/attempt-0/tensorboard"
    files = list(event_dir.glob("events.out.tfevents.*"))
    assert len(files) == 1
    acc = EventAccumulator(str(event_dir)).Reload()
    assert set(acc.Tags()["scalars"]) == expected_scalar_tags(weighted)
    assert set(acc.Tags()["images"]) == {f"epoch/{split}/metrics/confusion_matrix"
                                        for split in ("train", "validation")}
    for tag in acc.Tags()["scalars"]:
        assert [point.step for point in acc.Scalars(tag)] == [start, start + 1]
    expected = {
        "epoch/train/loss/cross_entropy": 2.5,
        "epoch/train/loss/objective": 25 / 8 if weighted else 2.5,
        "epoch/validation/loss/objective": 21 / 9 if weighted else 2.0,
        "epoch/train/metrics/accuracy": 0.5,
        "epoch/train/metrics/macro_f1": first.train.metrics.macro_f1.value,
        "epoch/train/metrics/balanced_accuracy": first.train.metrics.balanced_accuracy.value,
        "epoch/train/metrics/recall/class_2": 0.0, "epoch/train/cache/hits": 3,
        "epoch/train/cache/misses": 1, "epoch/train/cache/successful_loads": 1,
        "epoch/train/cache/failed_loads": 0, "epoch/train/cache/hit_ratio": 0.75,
        "epoch/train/runtime/samples_per_second": 2, "epoch/train/coverage/samples": 4,
        "epoch/train/coverage/batches": 2, "epoch/train/grad_norm/last": 2.0,
        "epoch/train/grad_norm/mean": 2.5, "epoch/train/grad_norm/max": 3.0,
        "epoch/runtime/seconds": 3.5, "epoch/runtime/sampled_max_rss_bytes": 75,
    }
    for tag, value in expected.items():
        assert [point.value for point in acc.Scalars(tag)] == pytest.approx([value, value])
    for tag in acc.Tags()["images"]:
        assert [item.step for item in acc.Images(tag)] == [start, start + 1]
        for item in acc.Images(tag):
            assert (item.width, item.height) == (600, 500)
            with Image.open(BytesIO(item.encoded_image_string)) as decoded:
                decoded.load()
                assert decoded.format == "PNG" and decoded.size == (600, 500)
                assert np.asarray(decoded.convert("RGB")).std() > 0
    file_bytes = files[0].read_bytes()
    with open_monitor(tmp_path, mode, attempt="resume") as resumed:
        resumed.publish_accepted_epoch(accepted(replace(first, attempt_id="resume", epoch=start + 2)))
    assert files[0].read_bytes() == file_bytes
    assert list((tmp_path / "attempts/resume/tensorboard").glob("events.out.tfevents.*"))


class WriterDouble:
    def __init__(self, failures=None):
        self.failures = failures or {}
        self.calls = []
        self.figure_refs = []

    def _invoke(self, operation):
        self.calls.append(operation)
        if operation in self.failures:
            raise self.failures[operation]

    def add_scalar(self, tag, value, **kwargs):
        self._invoke("scalar")

    def add_figure(self, tag, figure, **kwargs):
        self.figure_refs.append(weakref.ref(figure))
        self._invoke("figure")

    def flush(self):
        self._invoke("flush")

    def close(self):
        self._invoke("close")


@pytest.mark.parametrize("mode", [run.TensorBoardMode.OPTIONAL, run.TensorBoardMode.REQUIRED])
@pytest.mark.parametrize("phase", ["init", "scalar", "figure", "flush", "close"])
def test_writer_failures_and_cleanup(tmp_path, monkeypatch, capsys, mode, phase):
    import gc
    import logging

    error = OSError("injected " + phase)
    writer = WriterDouble({phase: error})
    opens = []
    handlers = logging.root.handlers[:]
    level = logging.root.level

    def open_writer(*args):
        opens.append(args)
        if phase == "init":
            raise error
        return writer

    monkeypatch.setattr(run, "_open_writer", open_writer)

    def exercise():
        with open_monitor(tmp_path, mode) as monitor:
            monitor.publish_accepted_epoch(accepted(record_for()))
            if mode is run.TensorBoardMode.OPTIONAL and phase not in ("close",):
                assert monitor.state.status == "degraded"
                before = writer.calls[:]
                monitor.publish_accepted_epoch(accepted(record_for(epoch=1, step=9)))
                assert writer.calls == before
            if phase == "figure":
                assert "scalar" in writer.calls
        assert monitor.state.status == "closed" and monitor._log.closed
        assert monitor.state.writer_error is not None
        monitor.close()

    if mode is run.TensorBoardMode.REQUIRED:
        with pytest.raises(OSError) as caught:
            exercise()
        assert caught.value is error
        if phase == "figure":
            # The propagated traceback can retain the writer call's argument.
            assert all(ref() is None or not ref().axes for ref in writer.figure_refs)
        del caught
    else:
        exercise()
    assert len(opens) == 1
    assert writer.calls.count("close") == (0 if phase == "init" else 1)
    error.__traceback__ = None
    gc.collect()
    assert all(ref() is None for ref in writer.figure_refs)
    text = (tmp_path / "attempts/attempt-0/console.log").read_text(encoding="utf-8")
    assert text.count("injected " + phase) == 1
    assert capsys.readouterr().err.count("injected " + phase) == 1
    assert logging.root.handlers == handlers and logging.root.level == level


def test_missing_memory_and_measured_zero(tmp_path, monkeypatch):
    record = record_for()
    runtime = replace(record.runtime.total, memory_samples=(), sampled_max_rss_bytes=None)
    record = replace(record, runtime=replace(record.runtime, total=runtime))
    writer = WriterDouble()
    scalars = {}
    writer.add_scalar = lambda tag, value, **kw: scalars.update({tag: value})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    with open_monitor(tmp_path) as monitor:
        monitor.publish_accepted_epoch(accepted(record))
    assert "epoch/runtime/sampled_max_rss_bytes" not in scalars
    assert scalars["epoch/train/cache/failed_loads"] == 0


def test_control_exception_during_optional_cleanup_propagates(tmp_path, monkeypatch):
    interrupted = KeyboardInterrupt("cleanup interrupted")
    writer = WriterDouble({"scalar": OSError("first"), "close": interrupted})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    with pytest.raises(KeyboardInterrupt) as caught:
        with open_monitor(tmp_path) as monitor:
            monitor.publish_accepted_epoch(accepted(record_for()))
    assert caught.value is interrupted
    assert monitor.state.status == "closed" and monitor._log.closed


def test_partial_writer_initialization_closes_retained_writer(tmp_path, monkeypatch):
    import torch.utils.tensorboard

    error = OSError("partial construction")
    retained = WriterDouble()

    class PartialWriter:
        def __init__(self, **options):
            self.all_writers = None
            self.file_writer = retained
            raise error

    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", PartialWriter)
    with pytest.raises(OSError) as caught:
        with open_monitor(tmp_path, run.TensorBoardMode.REQUIRED):
            pytest.fail("unexpected monitor")
    assert caught.value is error and retained.calls == ["close"]


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("phase", ["scalar", "flush", "close"])
def test_control_exceptions_are_never_optional(tmp_path, monkeypatch, kind, phase):
    failure = kind("injected control flow")
    writer = WriterDouble({phase: failure})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    with pytest.raises(kind) as caught:
        with open_monitor(tmp_path) as monitor:
            monitor.publish_accepted_epoch(accepted(record_for()))
    assert caught.value is failure
    assert monitor.state.status == "closed" and monitor._log.closed


def test_cleanup_failure_keeps_training_exception(tmp_path, monkeypatch):
    original = RuntimeError("training primary")
    writer = WriterDouble({"flush": OSError("flush"), "close": OSError("close")})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    with pytest.raises(RuntimeError) as caught:
        with open_monitor(tmp_path, run.TensorBoardMode.REQUIRED) as monitor:
            raise original
    assert caught.value is original and any("cleanup" in note for note in original.__notes__)
    assert writer.calls == ["flush", "close"] and monitor._log.closed


@pytest.mark.parametrize("problem", ["wrong_type", "hash", "run", "attempt", "semantic",
                                    "conflicting_commit", "conflicting_record", "gap", "step", "backwards"])
def test_invalid_events_remain_errors_in_optional_mode(tmp_path, monkeypatch, problem):
    writer = WriterDouble()
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    first = accepted(record_for(epoch=3))
    record = record_for(epoch=4, step=9)
    event = {
        "wrong_type": object(), "hash": accepted(record), "run": accepted(replace(record, run_id="other")),
        "attempt": accepted(replace(record, attempt_id="other")), "semantic": accepted(record),
        "conflicting_commit": accepted(first.record, "another"), "conflicting_record": accepted(record_for(True, epoch=3)),
        "gap": accepted(replace(record, epoch=5)), "step": accepted(record_for(epoch=4, step=10)),
        "backwards": accepted(record_for(epoch=2)),
    }[problem]
    if problem == "hash":
        object.__setattr__(event, "record_sha256", "0" * 64)
    elif problem == "semantic":
        object.__setattr__(event, "record", replace(event.record, optimizer_steps=99))
    with open_monitor(tmp_path) as monitor:
        monitor.publish_accepted_epoch(first)
        before = writer.calls[:]
        with pytest.raises(ValueError):
            monitor.publish_accepted_epoch(event)
        assert monitor.state.status == "active" and writer.calls == before
        monitor.publish_accepted_epoch(accepted(record))


def test_rng_and_lazy_import_in_fresh_process(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = r"""
import random
from pathlib import Path
import sys
import numpy as np
import torch

def snapshot():
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()

def check(state):
    py, numpy, cpu = snapshot()
    assert py == state[0] and torch.equal(cpu, state[2])
    assert numpy[0] == state[1][0] and numpy[2:] == state[1][2:]
    np.testing.assert_array_equal(numpy[1], state[1][1])

assert 'tensorboard' not in sys.modules and 'matplotlib.pyplot' not in sys.modules
state = snapshot()
from source import TrainingRun as run
check(state)
assert 'tensorboard' not in sys.modules and 'matplotlib.pyplot' not in sys.modules
from test_training_metrics import accepted, record_for
event = accepted(record_for())
root = Path(sys.argv[1])
state = snapshot()
with run.open_run_monitor(root, run_id='run-test', attempt_id='off',
                          config=run.MonitorConfig(run.TensorBoardMode.DISABLED)) as monitor:
    check(state)
assert 'tensorboard' not in sys.modules and 'matplotlib.pyplot' not in sys.modules
with run.open_run_monitor(root, run_id='run-test', attempt_id='attempt-0',
                          config=run.MonitorConfig()) as monitor:
    check(state)
    monitor.publish_accepted_epoch(event)
    check(state)
    monitor.flush()
    check(state)
check(state)

def broken():
    raise OSError('synthetic optional flush failure')

with run.open_run_monitor(root, run_id='run-test', attempt_id='failure',
                          config=run.MonitorConfig()) as monitor:
    monitor._writer.flush = broken
    monitor.flush()
    assert monitor.state.status == 'degraded'
    check(state)
check(state)
print('RNG preserved across first monitor import, first lazy writer import, and monitor operations')
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (repo, repo / "tests"))))
    process = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout + process.stderr
    assert "RNG preserved across first monitor import" in process.stdout
