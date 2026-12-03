from dataclasses import replace

import pytest
import torch

from Source import TrainingEngine as engine
from Source import TrainingRun as run
from Source.TrainingLoaders import Coverage
from Source.TrainingMetrics import build_epoch_metrics
from test_training_engine_observer import assert_rng, rng_snapshot, sized
from test_training_engine_train import SyntheticLoader, setup
from test_training_engine_validation import ValidationLoader, ValidationModel
from test_training_metrics import accepted, engine_split, record_for
from test_training_run_tensorboard import WriterDouble, open_monitor


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(run, "perf_counter", clock)
    return clock


def batch(index, *, expected=4, split="train", epoch=0, step=7, weighted=False):
    return engine.BatchTelemetry(
        split, epoch if split == "train" else None, step + index if split == "train" else None,
        index, 1, expected, Coverage(expected, index, index, index, index, expected - index, False),
        2.5 if weighted else 2.0, 2.0, 2.5 if weighted else None, 3.0 if split == "train" else None,
        (0.02, 0.005) if split == "train" else (),
    )


def final_result(event):
    return replace(engine_split(event.split, event.weighted_objective is not None),
                   coverage=event.coverage._replace(complete=True))


@pytest.mark.parametrize("kwargs", [
    {"batch_every": 0}, {"batch_every": True}, {"batch_every": 1.5},
    {"progress_seconds": -1}, {"progress_seconds": float("inf")}, {"progress_seconds": False},
    {"memory_seconds": 0}, {"memory_seconds": float("nan")}, {"console_progress": 1},
])
def test_config_invalid_telemetry(kwargs):
    with pytest.raises(ValueError):
        run.MonitorConfig(**kwargs)


def test_deterministic_cadence_runtime_and_real_provisional_events(tmp_path, monkeypatch, capsys, clock):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    memory_reads = []

    def memory():
        memory_reads.append(clock.now)
        return int(clock.now * 10), 0

    monkeypatch.setattr(run, "_memory_bytes", memory)
    state = rng_snapshot()
    with open_monitor(tmp_path, batch_every=2) as monitor:
        with monitor.measure_epoch(0) as measured:
            with monitor.begin_split("train", expected_samples=5, expected_batches=5) as split:
                for index, timestamp in enumerate((0.0, 1.0, 6.0, 7.0, 9.0), 1):
                    clock.now = timestamp
                    event = batch(index, expected=5, weighted=True)
                    split.observe(event)
                clock.now = 10.0
                split.finish(final_result(event))
                with pytest.raises(RuntimeError, match="successful"):
                    _ = split.runtime
            assert split.runtime.elapsed_seconds == 10.0
            assert split.runtime.samples_per_second == 0.5
            assert [sample.elapsed_seconds for sample in split.runtime.memory_samples] == [0, 6, 9, 10]
            assert split.runtime.sampled_max_rss_bytes == 100
            clock.now = 12.0
            with monitor.begin_split("validation", expected_samples=1, expected_batches=1) as validation:
                clock.now = 13.0
                event = batch(1, expected=1, split="validation")
                validation.observe(event)
                validation.finish(final_result(event))
            clock.now = 15.0
        assert measured.runtime.train == split.runtime and measured.runtime.validation == validation.runtime
        assert measured.runtime.total.elapsed_seconds == 15
        assert measured.runtime.total.samples_per_second == 6 / 15
        assert measured.runtime.total.sampled_max_rss_bytes == 150
        assert memory_reads == [0, 0, 6, 9, 10, 12, 13, 15]
        assert_rng(state)
        monitor.publish_accepted_epoch(accepted(record_for(epoch=0)))
    assert_rng(state)
    console = capsys.readouterr().out
    assert "batches=1/5 samples=1/5 (20.0%) elapsed=0.00s rate=-" in console
    assert "batches=3/5 samples=3/5 (60.0%) elapsed=6.00s rate=0.50" in console
    assert "eta=4.00s" in console
    assert "batches=5/5 samples=5/5 (100.0%)" in console
    assert "epoch=0 split=validation batches=1/1" in console
    assert (tmp_path / "attempts/attempt-0/console.log").read_text(encoding="utf-8") == console
    acc = EventAccumulator(str(tmp_path / "attempts/attempt-0/tensorboard")).Reload()
    provisional = {tag for tag in acc.Tags()["scalars"] if tag.startswith("step/")}
    assert provisional == {
        "step/train/loss", "step/train/cross_entropy", "step/train/weighted_objective", "step/train/gradient_norm",
        "step/optimizer/lr/group_0", "step/optimizer/lr/group_1", "step/runtime/samples_per_second",
        "step/runtime/eta_seconds", "step/runtime/rss_sampled_bytes", "step/runtime/available_ram_bytes",
    }
    for tag in provisional - {"step/runtime/samples_per_second", "step/runtime/eta_seconds"}:
        assert [point.step for point in acc.Scalars(tag)] == [8, 9, 11, 12]
    assert [point.step for point in acc.Scalars("step/runtime/eta_seconds")] == [9, 11, 12]
    assert [point.value for point in acc.Scalars("step/runtime/eta_seconds")] == pytest.approx([1.5, 1.75, 0])
    assert [point.value for point in acc.Scalars("step/runtime/rss_sampled_bytes")] == [0, 0, 60, 90]
    for tag, value in (("step/train/loss", 2.5), ("step/train/cross_entropy", 2.0),
                       ("step/train/gradient_norm", 3.0), ("step/optimizer/lr/group_0", 0.02),
                       ("step/optimizer/lr/group_1", 0.005), ("step/runtime/available_ram_bytes", 0)):
        assert [point.value for point in acc.Scalars(tag)] == pytest.approx([value] * 4)
    assert [point.step for point in acc.Scalars("epoch/train/loss/objective")] == [0]
    assert not list(tmp_path.rglob("*.jsonl")) and not list(tmp_path.rglob("*.csv"))


def test_measured_engine_results_form_valid_epoch_record(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(run, "_memory_bytes", lambda: (10, 20))
    # These doubles count one cache hit and one miss per delivered batch.
    train_source = sized(SyntheticLoader((2, 2)), "train")
    validation_source = sized(ValidationLoader((2, 2)), "validation")
    model, optimizer = setup(train_source)
    validation_model = ValidationModel(validation_source)
    device, loss = torch.device("cpu"), engine.LossSpec()
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED, console_progress=False) as monitor:
        with monitor.measure_epoch(0) as measured:
            with monitor.begin_split("train", expected_samples=4, expected_batches=2) as split:
                trained = engine.train_epoch(model, train_source, optimizer, loss, device, 0, 0, observer=split.observe)
                clock.now = 2.0
                split.finish(trained.train)
            clock.now = 3.0
            with monitor.begin_split("validation", expected_samples=4, expected_batches=2) as split:
                validated = engine.evaluate_split(validation_model, validation_source, loss, device, observer=split.observe)
                clock.now = 4.0
                split.finish(validated)
            clock.now = 5.0
        record = build_epoch_metrics(trained, validated, run_id="run-test", attempt_id="attempt-0",
                                     runtime=measured.runtime)
        assert record.runtime.total.samples_per_second == 1.6
        assert record.runtime.train.elapsed_seconds == 2 and record.runtime.validation.elapsed_seconds == 1
        assert record.runtime.total.elapsed_seconds == 5
    assert (tmp_path / "attempts/attempt-0/console.log").stat().st_size == 0


@pytest.mark.parametrize("problem", ["duplicate", "backwards", "gap", "samples", "batches", "expected",
                                     "split", "epoch", "step", "clock", "wrong_result"])
def test_split_validation_fails_and_leaves_no_runtime(tmp_path, clock, monkeypatch, problem):
    monkeypatch.setattr(run, "_memory_bytes", lambda: (10, 20))
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED, console_progress=False) as monitor:
        with pytest.raises(ValueError):
            with monitor.measure_epoch(0) as measured:
                with monitor.begin_split("train", expected_samples=4, expected_batches=4) as split:
                    clock.now = 1.0
                    split.observe(batch(1))
                    if problem == "backwards":
                        split.observe(batch(2))
                    event = batch(2)
                    if problem in ("duplicate", "backwards"):
                        event = batch(1)
                    elif problem == "gap":
                        event = batch(3)
                    elif problem == "samples":
                        event = replace(event, batch_samples=2)
                    elif problem == "batches":
                        event = replace(event, expected_batches=2)
                    elif problem == "expected":
                        event = replace(event, coverage=event.coverage._replace(expected_samples=6))
                    elif problem == "split":
                        event = replace(event, split="validation")
                    elif problem == "epoch":
                        event = replace(event, epoch=None)
                    elif problem == "step":
                        event = replace(event, global_step=55)
                    elif problem == "clock":
                        clock.now = 0
                    elif problem == "wrong_result":
                        split.finish(final_result(event))
                    split.observe(event)
        with pytest.raises(RuntimeError):
            _ = split.runtime
        with pytest.raises(RuntimeError):
            _ = measured.runtime
        with pytest.raises(RuntimeError, match="closed"):
            split.observe(batch(2))


def test_incomplete_nested_and_missing_scope(tmp_path, monkeypatch, clock):
    monkeypatch.setattr(run, "_memory_bytes", lambda: (0, 0))
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED, console_progress=False) as monitor:
        with pytest.raises(RuntimeError, match="live epoch"):
            with monitor.begin_split("train", expected_samples=1, expected_batches=1):
                pass
        with pytest.raises(RuntimeError, match="completed engine result"):
            with monitor.measure_epoch(0) as measurement:
                with pytest.raises(RuntimeError, match="already"):
                    with monitor.measure_epoch(1):
                        pass
                with pytest.raises(ValueError, match="train followed"):
                    with monitor.begin_split("validation", expected_samples=1, expected_batches=1):
                        pass
                with monitor.begin_split("train", expected_samples=2, expected_batches=2) as split:
                    with pytest.raises(RuntimeError, match="other active"):
                        with monitor.begin_split("train", expected_samples=1, expected_batches=1):
                            pass
                    split.observe(batch(1, expected=2))
        with pytest.raises(RuntimeError):
            _ = measurement.runtime


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_memory_interrupt_propagates(tmp_path, clock, monkeypatch, error_type):
    error = error_type("memory interrupt")

    def fail():
        raise error

    monkeypatch.setattr(run, "_memory_bytes", fail)
    with pytest.raises(error_type) as caught:
        with open_monitor(tmp_path, run.TensorBoardMode.DISABLED) as monitor:
            with monitor.measure_epoch(0):
                pass
    assert caught.value is error and monitor.state.status == "closed"


def test_optional_batch_writer_and_memory_failure_are_independent(tmp_path, monkeypatch, clock, capsys):
    writer = WriterDouble({"scalar": OSError("writer unavailable")})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    probes = []

    def fail():
        probes.append(1)
        raise OSError("memory unavailable")

    monkeypatch.setattr(run, "_memory_bytes", fail)
    with open_monitor(tmp_path, batch_every=1) as monitor:
        with monitor.measure_epoch(0) as measured:
            for name in ("train", "validation"):
                with monitor.begin_split(name, expected_batches=2, expected_samples=2) as split:
                    for index in (1, 2):
                        clock.now += 1
                        event = batch(index, split=name, expected=2)
                        split.observe(event)
                    split.finish(final_result(event))
        assert measured.runtime.total.memory_samples == ()
        assert measured.runtime.total.sampled_max_rss_bytes is None
        assert monitor.state.status == "degraded"
    captured = capsys.readouterr()
    assert captured.err.count("memory unavailable") == captured.err.count("writer unavailable") == 1
    assert "split=train batches=2/2" in captured.out and "split=validation batches=2/2" in captured.out
    assert "rss_bytes=-" in captured.out and probes == [1]
    assert writer.calls == ["scalar", "close"]


def test_required_batch_failure_keeps_original_and_cleans_up(tmp_path, monkeypatch, clock):
    error = OSError("writer primary")
    writer = WriterDouble({"scalar": error, "close": OSError("cleanup secondary")})
    monkeypatch.setattr(run, "_open_writer", lambda *args: writer)
    with pytest.raises(OSError) as caught:
        with open_monitor(tmp_path, run.TensorBoardMode.REQUIRED) as monitor:
            with monitor.measure_epoch(0):
                with monitor.begin_split("train", expected_samples=2, expected_batches=2) as split:
                    split.observe(batch(1, expected=2))
    assert caught.value is error and writer.calls == ["scalar", "close"]
    assert "cleanup secondary" in error.__notes__[0]
    assert monitor.state.status == "closed" and monitor._log.closed
    with pytest.raises(RuntimeError):
        _ = split.runtime


def test_interrupted_real_events_and_psutil(tmp_path):
    import psutil
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    assert run._memory_bytes()[0] > 0 and psutil.virtual_memory().available > 0
    with pytest.raises(KeyboardInterrupt):
        with open_monitor(tmp_path, console_progress=False) as monitor:
            with monitor.measure_epoch(0):
                with monitor.begin_split("train", expected_samples=3, expected_batches=3) as split:
                    split.observe(batch(1, expected=3))
                    raise KeyboardInterrupt
    directory = tmp_path / "attempts/attempt-0/tensorboard"
    before = {path: path.read_bytes() for path in directory.iterdir()}
    acc = EventAccumulator(str(directory)).Reload()
    tags = acc.Tags()["scalars"]
    assert tags and all(tag.startswith("step/") for tag in tags)
    assert "step/train/weighted_objective" not in tags
    assert acc.Scalars("step/runtime/rss_sampled_bytes")[0].value > 0
    assert [value.step for value in acc.Scalars("step/train/loss")] == [8]
    with open_monitor(tmp_path, run.TensorBoardMode.DISABLED, attempt="another"):
        pass
    assert before == {path: path.read_bytes() for path in directory.iterdir()}
    assert not list(tmp_path.rglob("*.jsonl")) and not list(tmp_path.rglob("*.csv"))
