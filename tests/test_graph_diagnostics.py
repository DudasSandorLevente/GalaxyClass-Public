import re
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import h5py
import numpy as np
import pytest

from source import GalaxyGraphBuilder as builder
from source.DatasetSplits import save_dataset_splits
from source.MetadataPreprocessing import (
    fit_metadata_preprocessing, save_metadata_preprocessing, transform_metadata,
)
from source.NeuralGas import NeuralGasEpoch
from scripts import build_graph_cache as cli
from scripts.graph_cache_integrity import sha256, writer_lock
from test_robust_sampling import assert_same_graphs


@pytest.mark.parametrize("target,stage", [
    ("preparedImages", "image_preprocessing"), ("sampling", "point_sampling"),
    ("invalid_points", "point_sampling"), ("runEpoch", "neural_gas"),
    ("remove_isolated_nodes", "remove_isolated_nodes"),
    ("calculateDensity", "local_density"), ("create_pyg_graph", "pyg_conversion"),
])
def test_galaxy_stages_keep_original_exception(monkeypatch, target, stage):
    original_error = RuntimeError("original low-level error")

    def fail(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(builder, "_sample_graph_points", lambda *_: (
        np.zeros((20, 20), dtype=np.uint8), np.array([[4., 4.], [10., 10.]]),
    ))
    if target in ("preparedImages", "runEpoch", "calculateDensity"):
        monkeypatch.setattr(NeuralGasEpoch, target, fail)
    elif target == "sampling":
        monkeypatch.setattr(builder, "_sample_graph_points", fail)
    elif target == "invalid_points":
        monkeypatch.undo()
        monkeypatch.setattr(NeuralGasEpoch, "collectData", lambda *_: np.zeros((2, 3)))
    else:
        monkeypatch.setattr(builder, target, fail)
    with pytest.raises(ValueError if target == "invalid_points" else RuntimeError) as caught:
        builder.build_galaxy_graph(np.zeros((20, 20, 3), dtype=np.uint8), np.zeros(4), 7,
                                   neuron_count=2)
    assert caught.value.graph_diagnostics == {"stage": stage, "label": 7}
    if target != "invalid_points":
        assert caught.value is original_error
        assert traceback.extract_tb(caught.value.__traceback__)[-1].name == "fail"
        assert str(caught.value) == "original low-level error"


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(9)])
def test_interrupt_and_system_exit_are_not_annotated(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(NeuralGasEpoch, "preparedImages", fail)
    with pytest.raises(type(error)) as caught:
        builder.build_galaxy_graph(np.zeros((20, 20, 3), dtype=np.uint8), np.zeros(4), 0)
    assert caught.value is error
    assert not hasattr(error, "graph_diagnostics")


def test_d4_baseline_preserves_graphtensors_and_rng(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    # Builder with bounded retries, before diagnostic exception handling.
    code = subprocess.check_output(
        ["git", "cat-file", "blob", "56402c4952367ad465bdd9e2c359daa8f21760f1"], cwd=root,
    )
    namespace = {"__name__": "d4_baseline"}
    code = re.sub(rb"(?m)^(from|import) Source(?=[. ])", rb"\1 source", code)
    exec(compile(code, "D3 GalaxyGraphBuilder.py", "exec"), namespace)
    gray = np.zeros((40, 40), dtype=np.uint8)
    gray[6:18, 6:19] = 210
    gray[22:35, 23:35] = 240
    images = [np.repeat(im[..., None], 3, axis=2) for im in (gray, gray.T)]
    assert_same_graphs(monkeypatch, namespace["build_galaxy_graph"], images, [0, 1],
                       np.zeros((2, 4), dtype=np.float32), {"neuron_count": 8})


def test_log_failure_cannot_replace_processing_exception(tmp_path, monkeypatch):
    settings = cli.Settings(tmp_path)
    settings.runs.mkdir(parents=True)
    original = ValueError("original processing error")

    def fail(*args, **kwargs):
        raise OSError("logging failure")

    monkeypatch.setattr(cli.logging.Logger, "error", fail)
    with pytest.raises(ValueError) as caught:
        with cli.run_log(settings):
            raise original
    assert caught.value is original


@pytest.fixture
def diagnostic_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for area in ("source", "scripts"):
        shutil.copytree(root / area, tmp_path / area, ignore=shutil.ignore_patterns("__pycache__"))
    galaxy = tmp_path / "galaxy"
    galaxy.mkdir()
    assets = tmp_path / "cache" / "splits"
    assets.mkdir(parents=True)
    raw = np.arange(36, dtype=np.float32).reshape(9, 4)
    with h5py.File(galaxy / "Galaxy10_DECals.h5", "w") as file:
        file["images"] = np.full((9, 20, 20, 3), 50, dtype=np.uint8)
        file["ans"] = np.arange(9)
        for column, name in enumerate(("ra", "dec", "pxscale", "redshift")):
            file[name] = raw[:, column]
    indices = {"train": [7, 1, 5, 0, 6], "val": [4, 3], "test": [8, 2]}
    preprocessing = fit_metadata_preprocessing(raw[indices["train"]])
    splits = {}
    for split, values in indices.items():
        splits[f"{split}_indices"] = np.array(values, dtype=np.int64)
        splits[f"{split}_metadata"] = transform_metadata(raw[values], preprocessing)
    save_dataset_splits(assets / "dataset_splits.npz", splits, dataset_size=9)
    save_metadata_preprocessing(assets / "metadata_preprocessing.joblib", preprocessing)

    # Real provenance checks in a disposable Git repository, as in the existing CLI tests.
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("add", "--", "source", "scripts")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.git/no-hooks", "commit", "-m", "Fixture")
    return tmp_path


_CHILD = r"""
import builtins
from functools import wraps
from pathlib import Path
import sys
import numpy as np
import torch
from torch_geometric.data import Data
from source import GalaxyGraphBuilder as builder
from source.DataHandler import DataHandler
from source.NeuralGas import NeuralGasEpoch
from scripts import build_graph_cache as cli, graph_cache_integrity as integrity

case = sys.argv[1]
root = Path.cwd()
assets = root / "cache/splits"
settings = cli.Settings(root, {p.name: integrity.sha256(p) for p in assets.iterdir()},
                        integrity.sha256(root / "galaxy/Galaxy10_DECals.h5"),
                        dict(train=5, validation=2, test=2),
                        {**cli.GRAPH_PARAMS, "neuron_count": 8}, 2, 0, 0)
cli.Settings = lambda _: settings
original_graph = builder.build_galaxy_graph
original_collect = NeuralGasEpoch.collectData
original_save = torch.save
original_replace = Path.replace
original_validation = integrity.batch_record
original_ledger = integrity.atomic_json
original_load = DataHandler.selectByIndices
original_provenance = cli.provenance
original_note = cli.note_batch_state
original_resources = cli.resources
diagnostic_calls = []

@wraps(original_graph)
def graph(image, metadata, label, **kwargs):
    if label == 0 and case == "galaxy":
        try:
            NeuralGasEpoch.collectData = lambda *_: np.empty((0, 2))
            return original_graph(image, metadata, label, **kwargs)
        finally:
            NeuralGasEpoch.collectData = original_collect
    if label == 0 and case == "chain":
        try:
            raise OSError("inner fault")
        except OSError as cause:
            raise RuntimeError("outer fault") from cause
    return Data(x=torch.ones((2, 3)), edge_index=torch.tensor([[0, 1], [1, 0]]),
                y=torch.tensor([int(label)]), metadata=torch.tensor(metadata[None, :]))

def serialize(graphs, path, *args, **kwargs):
    if Path(path).name == "batch_00001.tmp":
        if case == "serialize":
            raise OSError("serialize fault")
        if case == "interrupt":
            raise KeyboardInterrupt
    return original_save(graphs, path, *args, **kwargs)

def replace(path, target):
    if case == "publish" and Path(target).name == "batch_00001.pt":
        raise OSError("publication fault")
    return original_replace(path, target)

def validate(cache, split, batch_id, *args, **kwargs):
    if case == "validate" and batch_id == 1:
        raise ValueError("validation fault")
    return original_validation(cache, split, batch_id, *args, **kwargs)

def ledger(path, data):
    if path.name == "batches.json" and "train/batch_00001.pt" in data["batches"]:
        if case == "ledger":
            raise OSError("ledger fault")
        if case == "after_ledger":
            original_ledger(path, data)
            raise OSError("fault after ledger replacement")
        if case == "corrupt_after_ledger":
            original_ledger(path, data)
            batch_path = settings.cache / "train/batch_00001.pt"
            content = batch_path.read_bytes()
            batch_path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
            raise OSError("fault after same-size batch corruption")
    return original_ledger(path, data)

def load(handler, indices):
    if case == "load" and indices.tolist() == [5, 0]:
        raise OSError("HDF5 read fault")
    return original_load(handler, indices)

def console(message, *args, **kwargs):
    if case == "progress" and str(message).startswith("train: verified train/batch_00001.pt;"):
        raise OSError("progress fault")
    return builtins.print(message, *args, **kwargs)

def provenance(*args):
    if case == "bad_context":
        error = RuntimeError("processing fault with malformed diagnostics")
        error.graph_diagnostics = None
        raise error
    return original_provenance(*args)

def observe_diagnostics(*args):
    diagnostic_calls.append(1)
    return original_note(*args)

def resources(*args):
    if case == "before_batch_none" and (settings.cache / "train/batch_00000.pt").is_file():
        error = RuntimeError("before_batch callback original failure")
        error.graph_diagnostics = None
        raise error
    return original_resources(*args)

builder.build_galaxy_graph = graph
DataHandler.selectByIndices = load
torch.save = serialize
Path.replace = replace
integrity.batch_record = validate
integrity.atomic_json = ledger
cli.print = console
cli.provenance = provenance
cli.note_batch_state = observe_diagnostics
cli.resources = resources
if case == "lock":
    with integrity.writer_lock(settings.runs / "writer.lock"):
        raise SystemExit(cli.main(["build"]))
if case == "preflight":
    (assets / "dataset_splits.npz").write_bytes(b"wrong input")
    raise SystemExit(cli.main(["preflight"]))
result = cli.main(["build"])
if case == "ok":
    assert not diagnostic_calls
raise SystemExit(result)
"""


@pytest.mark.parametrize("case,stage,state", [
    ("ok", None, None), ("galaxy", "point_sampling", "not_published"),
    ("chain", "batch_assembly", "not_published"), ("serialize", "batch_serialization", "not_published"),
    ("load", "hdf5_batch_load", "not_published"),
    ("publish", "batch_publication", "not_published"),
    ("validate", "published_batch_validation", "published_not_ledgered"),
    ("ledger", "ledger_update", "published_not_ledgered"),
    ("after_ledger", "ledger_update", "published_and_ledgered"),
    ("corrupt_after_ledger", "ledger_update", "unknown"),
    ("progress", "progress_callback", "published_and_ledgered"),
    ("interrupt", None, None), ("preflight", "canonical_artifact_check", None),
    ("lock", "build_setup", None),
    ("bad_context", None, None),
    ("before_batch_none", "resource_check", "not_published"),
])
@pytest.mark.skipif(sys.platform != "win32", reason="CLI uses the Windows writer lock")
def test_cli_subprocess_diagnostics(diagnostic_checkout, case, stage, state):
    root = diagnostic_checkout
    runs = root / "cache/graphs_v2/_runs"
    if case == "lock":
        runs.mkdir(parents=True)
    result = subprocess.run([sys.executable, "-B", "-c", _CHILD, case],
                            cwd=root, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=90)
    console = result.stdout + result.stderr
    assert result.returncode == {"ok": 0, "interrupt": 130}.get(case, 1), console
    logs = list(runs.glob("run-*.log"))
    if case in ("lock", "preflight"):
        assert not logs and not (runs / "manifest.json").exists() and not (runs / "batches.json").exists()
        log = None
    else:
        assert len(logs) == 1
        log = logs[0].read_text(encoding="utf-8")
        if case != "bad_context":
            assert (runs.parent / "train/batch_00000.pt").is_file()
            manifest = json.loads((runs / "manifest.json").read_bytes())
            assert "source/GraphDiagnostics.py" in manifest["source_files"]
            ledger = json.loads((runs / "batches.json").read_bytes())["batches"]
            assert sha256(runs.parent / "train/batch_00000.pt") == ledger["train/batch_00000.pt"]["sha256"]
        else:
            assert not (runs / "manifest.json").exists() and not (runs / "batches.json").exists()
        assert not list(runs.parent.rglob("*.tmp"))
        with writer_lock(runs / "writer.lock"):
            pass
    if stage is not None:
        for output in (console, log) if log is not None else (console,):
            assert f'"stage": "{stage}"' in output, output
            # Both explicit chaining and the lock's wrapped OSError have two framesets.
            expected_tracebacks = 2 if case in ("chain", "lock") else 1
            assert output.count("Traceback (most recent call last):") == expected_tracebacks, output
            if state is not None:
                assert f'"batch_state": "{state}"' in output
                for token in ('"split": "train"', '"batch_index": 1', '"expected_batch_size": 2',
                              "batch_00001.pt"):
                    assert token in output
                if case not in ("galaxy", "chain"):
                    assert all(f'"{key}"' not in output for key in ("label", "hdf5_index", "batch_position"))
        if state is not None:
            assert (runs.parent / "train/batch_00001.pt").exists() == (state != "not_published")
            assert ("train/batch_00001.pt" in ledger) == (
                state == "published_and_ledgered" or case == "corrupt_after_ledger"
            )
    if case == "galaxy":
        for output in (console, log):
            for token in ('"split_position": 3', '"batch_position": 1', '"hdf5_index": 0', '"label": 0',
                          '"sample_counts": [0, 0, 0]', '"sampling_attempts": 3',
                          "InsufficientPointSampleError", "point counts: [0, 0, 0]", "in _sample_graph_points"):
                assert token in output, output
        print("GALAXY CONSOLE\n" + result.stderr + "GALAXY LOG\n" + log[log.index("Build failed"):])
    elif case == "chain":
        assert "OSError: inner fault" in console and "RuntimeError: outer fault" in console
        assert "direct cause" in console and "direct cause" in log
    elif case == "validate":
        print("PUBLISHED VALIDATION FAILURE\n" + result.stderr)
        assert '"label"' not in console and '"hdf5_index"' not in console
    elif case == "interrupt":
        assert "Interrupted: 2/9 verified graphs" in console
        assert "Graph diagnostics:" not in console and "Traceback" not in console
        assert set(ledger) == {"train/batch_00000.pt"}
    elif case == "ok":
        assert "Build complete: verified 9/9 graphs, 5/5 batches" in console
        assert "Graph diagnostics:" not in console and "Traceback" not in console
        assert result.stderr == "" or "FutureWarning" in result.stderr
    elif case == "bad_context":
        for output in (console, log):
            assert output.count("Traceback (most recent call last):") == 1
            assert "in provenance" in output
            assert "RuntimeError: processing fault with malformed diagnostics" in output
            assert "TypeError" not in output
    elif case == "corrupt_after_ledger":
        batch = runs.parent / "train/batch_00001.pt"
        record = ledger["train/batch_00001.pt"]
        assert batch.stat().st_size == record["size"] and sha256(batch) != record["sha256"]
    elif case == "before_batch_none":
        for output in (console, log):
            assert "RuntimeError: before_batch callback original failure" in output
            assert "in resources" in output and "in build_and_cache_dataset" in output
            assert "AttributeError" not in output and "TypeError" not in output
        excerpt = "\n".join(line for line in result.stderr.splitlines()
                            if line.startswith(("RuntimeError:", "Graph diagnostics:")))
        print("BEFORE_BATCH CONSOLE\n" + excerpt)
        excerpt = "\n".join(line for line in log.splitlines()
                            if line.startswith(("RuntimeError:", "Graph diagnostics:")) or line.endswith("Build failed"))
        print("BEFORE_BATCH LOG\n" + excerpt)


def test_unknown_disk_state_does_not_hide_original_error(tmp_path, monkeypatch):
    settings = cli.Settings(tmp_path)
    original = RuntimeError("actual failure")
    original.graph_diagnostics = {"batch_path": str(settings.cache / "train/batch_00000.pt")}

    def fail(*args):
        raise OSError("cannot inspect ledger")

    monkeypatch.setattr(cli, "read_admin", fail)
    cli.note_batch_state(original, settings)
    assert original.graph_diagnostics["batch_state"] == "unknown"
    assert str(original) == "actual failure"


@pytest.mark.parametrize("case,expected", [
    ("absent", "not_published"), ("unrecorded", "published_not_ledgered"),
    ("match", "published_and_ledgered"), ("size", "unknown"), ("hash", "unknown"),
    ("missing", "unknown"), ("bad_size", "unknown"), ("missing_size", "unknown"),
    ("bad_hash", "unknown"), ("missing_hash", "unknown"), ("bad_id", "unknown"),
    ("bad_path", "unknown"), ("read_error", "unknown"), ("changed", "unknown"),
    ("disappeared", "unknown"),
])
def test_batch_state_integrity(tmp_path, monkeypatch, case, expected):
    settings = cli.Settings(tmp_path)
    path = settings.cache / "train/batch_00000.pt"
    path.parent.mkdir(parents=True)
    payload = b"original"
    if case not in ("absent", "missing"):
        path.write_bytes({"size": b"x", "hash": b"modified"}.get(case, payload))
    key = "train/batch_00000.pt"
    record = {"split": "train", "batch_id": 0, "path": key, "size": len(payload),
              "sha256": cli.hashlib.sha256(payload).hexdigest()}
    changes = {"bad_size": ("size", True), "bad_hash": ("sha256", "invalid"),
               "bad_id": ("batch_id", 1), "bad_path": ("path", "test/batch_00000.pt")}
    if case in changes:
        field, value = changes[case]
        record[field] = value
    if case in ("missing_size", "missing_hash"):
        del record[{"missing_size": "size", "missing_hash": "sha256"}[case]]
    records = {} if case in ("absent", "unrecorded") else {key: record}
    monkeypatch.setattr(cli, "read_admin", lambda _: (None, {"batches": records}))
    real_digest = cli.hashlib.file_digest
    calls = []

    def digest(stream, algorithm):
        calls.append(algorithm)
        if case == "read_error":
            raise OSError("injected read error")
        result = real_digest(stream, algorithm)
        if case == "changed":
            from os import utime
            info = path.stat()
            utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 2_000_000_000))
        return result

    monkeypatch.setattr(cli.hashlib, "file_digest", digest)
    if case == "disappeared":
        def lose_file(_):
            path.unlink()
            return None, {"batches": records}
        monkeypatch.setattr(cli, "read_admin", lose_file)
    error = RuntimeError("processing error")
    error.graph_diagnostics = {"batch_path": str(path), "split": "train", "batch_index": 0}
    cli.note_batch_state(error, settings)
    assert error.graph_diagnostics["batch_state"] == expected
    assert calls == (["sha256"] if case in ("match", "hash", "read_error", "changed") else [])


@pytest.mark.parametrize("case", ["absent", "none", "scalar", "text", "malformed",
                                  "incomplete", "lookup_error", "note_error"])
def test_bad_diagnostics_preserve_exception_chain(tmp_path, monkeypatch, case):
    settings = cli.Settings(tmp_path)

    class ProcessingError(ValueError):
        def __getattribute__(self, name):
            if name == "graph_diagnostics" and case == "lookup_error":
                raise RuntimeError("unreadable context")
            return super().__getattribute__(name)

        def add_note(self, note):
            if case == "note_error":
                raise RuntimeError("cannot attach note")
            super().add_note(note)

    error = ProcessingError("original processing failure")
    contexts = {"none": None, "scalar": 3, "text": "batch_path", "malformed": {"batch_path": []},
                "incomplete": {"split": "train"},
                "note_error": {"batch_path": str(settings.cache / "train/batch_00000.pt")}}
    if case in contexts:
        error.graph_diagnostics = contexts[case]
    monkeypatch.setattr(cli, "read_admin", lambda _: (None, None))
    cause = OSError("original cause")

    def origin():
        raise error from cause

    def observe():
        try:
            origin()
        except Exception as caught:
            cli.note_batch_state(caught, settings)
            raise

    with pytest.raises(ProcessingError, match="original processing failure") as caught:
        observe()
    assert caught.value is error and caught.value.__cause__ is cause
    assert traceback.extract_tb(error.__traceback__)[-1].name == "origin"
    assert not getattr(error, "__notes__", ())


@pytest.mark.parametrize("case", ["absent", "none", "scalar", "text", "bad_fields",
                                  "valid", "lookup_error", "note_error"])
def test_before_batch_preserves_original_failure(tmp_path, case):
    class Handler:
        def get_source_sha256(self):
            return "a" * 64

        def check_source_unchanged(self):
            pass

    class CallbackError(ValueError):
        def __getattribute__(self, name):
            if name == "graph_diagnostics" and case == "lookup_error":
                raise RuntimeError("context accessor failed")
            return super().__getattribute__(name)

        def add_note(self, note):
            if case == "note_error":
                raise OSError("note writer failed")
            super().add_note(note)

    error = CallbackError("original callback failure")
    contexts = {"none": None, "scalar": 7, "text": "bad",
                "bad_fields": {"batch_position": [], "batch_path": [1]},
                "valid": {"stage": "resource_check"}}
    if case in contexts:
        error.graph_diagnostics = contexts[case]

    def callback(*args):
        try:
            raise OSError("original cause")
        except OSError as cause:
            raise error from cause

    try:
        with pytest.raises(CallbackError, match="original callback failure") as caught:
            builder.build_and_cache_dataset(
                Handler(), np.array([9]), np.zeros((1, 4)), tmp_path,
                before_batch=callback, split_name="train",
            )
        assert caught.value is error
        assert traceback.extract_tb(error.__traceback__)[-1].name == "callback"
        assert isinstance(error.__cause__, OSError) and str(error.__cause__) == "original cause"
        assert traceback.extract_tb(error.__cause__.__traceback__)[-1].name == "callback"
        if case not in ("lookup_error", "note_error"):
            fields = error.graph_diagnostics
            assert fields["batch_index"] == 0 and fields["split"] == "train"
            assert fields["batch_path"] == str(tmp_path / "batch_00000.pt")
            assert fields["stage"] == ("resource_check" if case == "valid" else "before_batch")
            assert not {"hdf5_index", "batch_position", "split_position", "label"} & fields.keys()
    finally:
        assert not (tmp_path / "batch_00000.pt").exists()


@pytest.mark.parametrize("boundary,stage", [
    ("galaxy", "batch_assembly"), ("assembly", "batch_assembly"),
    ("serialize", "batch_serialization"), ("before_publish", "before_publish"),
    ("publish", "batch_publication"), ("progress", "progress_callback"),
])
def test_builder_boundaries_preserve_error_with_bad_context(tmp_path, monkeypatch, boundary, stage):
    class Handler:
        def get_source_sha256(self):
            return "a" * 64

        def check_source_unchanged(self):
            pass

        def selectByIndices(self, indices):
            return [None], [7]

    error = RuntimeError("original boundary failure")
    error.graph_diagnostics = None

    def fail(*args, **kwargs):
        raise error

    hooks = {}
    monkeypatch.setattr(builder, "build_galaxy_graph", fail if boundary == "galaxy" else lambda **_: 1)
    if boundary == "assembly":
        monkeypatch.setattr(builder, "build_galaxy_dataset", fail)
    if boundary == "serialize":
        monkeypatch.setattr(builder.torch, "save", fail)
    if boundary == "before_publish":
        hooks["before_publish"] = fail
    if boundary == "publish":
        replace = Path.replace
        monkeypatch.setattr(Path, "replace", lambda path, dst: fail() if dst.suffix == ".pt" else replace(path, dst))
    if boundary == "progress":
        hooks["progress_callback"] = fail

    with pytest.raises(RuntimeError, match="original boundary failure") as caught:
        builder.build_and_cache_dataset(Handler(), np.array([9]), np.zeros((1, 4)), tmp_path,
                                        split_name="train", **hooks)
    assert caught.value is error
    assert traceback.extract_tb(error.__traceback__)[-1].name == "fail"
    assert error.graph_diagnostics["stage"] == stage
    assert error.graph_diagnostics.get("hdf5_index") == (9 if boundary == "galaxy" else None)
    assert error.graph_diagnostics.get("label") == (7 if boundary == "galaxy" else None)
    assert (tmp_path / "batch_00000.pt").exists() == (boundary == "progress")
    assert not list(tmp_path.glob("*.tmp"))


def test_traceback_output_failure_keeps_original_for_fallback(monkeypatch):
    original = ValueError("original CLI failure")
    calls = []

    def fail(*args):
        raise original

    def traceback_output(error, *, file):
        calls.append((error, file))
        if len(calls) == 1:
            raise OSError("stderr unavailable")

    monkeypatch.setattr(cli, "execute", fail)
    monkeypatch.setattr(cli.traceback, "print_exception", traceback_output)
    monkeypatch.setattr(sys, "stderr", object())
    assert cli.main(["status"]) == 1
    assert calls == [(original, sys.stderr), (original, sys.__stderr__)]
