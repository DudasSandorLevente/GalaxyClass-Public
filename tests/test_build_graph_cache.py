import json
from dataclasses import replace
import sys

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scripts import build_graph_cache as cli
from scripts import graph_cache_integrity as integrity
from source import GalaxyGraphBuilder as builder
from source.DataHandler import DataHandler
from source.DatasetSplits import save_dataset_splits
from source.MetadataPreprocessing import (
    fit_metadata_preprocessing, save_metadata_preprocessing, transform_metadata,
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    galaxy = tmp_path / "Galaxy"
    galaxy.mkdir()
    artifacts = tmp_path / "Cache" / "splits"
    artifacts.mkdir(parents=True)
    source = galaxy / "Galaxy10_DECals.h5"
    images = np.random.default_rng(160).integers(90, 256, (7, 48, 48, 3), dtype=np.uint8)
    raw = np.arange(28, dtype=np.float32).reshape(7, 4)
    with h5py.File(source, "w") as data:
        data["images"], data["ans"] = images, np.arange(7)
        for col, field in enumerate(("ra", "dec", "pxscale", "redshift")):
            data[field] = raw[:, col]
    train = [2, 0, 1]
    pre = fit_metadata_preprocessing(raw[train])
    splits = {}
    for name, indices in (("train", train), ("val", [4, 3]), ("test", [6, 5])):
        splits[name + "_indices"] = np.array(indices, dtype=np.int64)
        splits[name + "_metadata"] = transform_metadata(raw[indices], pre)
    save_dataset_splits(artifacts / "dataset_splits.npz", splits, dataset_size=7)
    save_metadata_preprocessing(artifacts / "metadata_preprocessing.joblib", pre)
    cfg = cli.Settings(tmp_path, {p.name: integrity.sha256(p) for p in artifacts.iterdir()},
                       integrity.sha256(source), dict(train=3, validation=2, test=2),
                       {**cli.GRAPH_PARAMS, "neuron_count": 8, "window_half_size": 2},
                       2, 0, 0)
    real = builder.build_galaxy_graph

    def fake(image, metadata, label, neuron_count=80, blur=5, bottom=50, top=255,
             window_half_size=4, density_window=4):
        return Data(x=torch.ones((2, 3), dtype=torch.float32), y=torch.tensor([int(label)]),
                    metadata=torch.tensor(metadata[None, :]),
                    edge_index=torch.tensor([[0, 1], [1, 0]]))

    monkeypatch.setattr(builder, "build_galaxy_graph", fake)

    monkeypatch.setattr(cli, "capture_sources", lambda settings: ("a" * 40, {"source/example.py": "b" * 64}))
    monkeypatch.setattr(cli, "check_sources", lambda *args: None)
    return cfg, real


def test_cli_help_and_usage(monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("help must not run an operation")

    monkeypatch.setattr(cli, "execute", forbidden)
    for argv, code in [(["--help"], 0), (["build", "--split", "val"], 2),
                       (["preflight", "--resume"], 2), ([], 2)]:
        with pytest.raises(SystemExit) as error:
            cli.main(argv)
        assert error.value.code == code
    assert "130" in capsys.readouterr().out


def test_cli_exit_codes(monkeypatch):
    for exception, expected in ((ValueError("bad cache"), 1), (KeyboardInterrupt(), 130)):
        def fail(*args):
            raise exception

        monkeypatch.setattr(cli, "execute", fail)
        assert cli.main(["status"]) == expected


def test_provenance_hashes_working_source_and_rejects_dirty_entries(tmp_path):
    import subprocess

    source = tmp_path / "source"
    source.mkdir()
    script = source / "Example.py"
    script.write_bytes(b"VALUE = 1\n")
    (tmp_path / ".gitattributes").write_text("*.py text eol=crlf\n")

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init")
    git("add", "--", ".gitattributes", "source/Example.py")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.git/no-hooks", "commit", "-m", "Fixture")
    script.write_bytes(b"VALUE = 1\r\n")
    settings = cli.Settings(tmp_path)
    snapshot = cli.capture_sources(settings)
    assert snapshot[1] == {"source/Example.py": integrity.sha256(script)}
    (source / "Extra.py").touch()
    with pytest.raises(ValueError, match="untracked"):
        cli.capture_sources(settings)
    (source / "Extra.py").unlink()
    git("update-index", "--assume-unchanged", "source/Example.py")
    script.write_text("VALUE = 2")
    with pytest.raises(ValueError, match="source changes"):
        cli.capture_sources(settings)
    with pytest.raises(ValueError, match="changed during execution"):
        cli.check_sources(settings, snapshot, check_imports=False)


def test_status_and_preflight_are_read_only(project, capsys):
    cfg, _ = project
    cli.execute(cfg, "status")
    assert "not started" in capsys.readouterr().out
    cli.execute(cfg, "preflight")
    assert "Preflight OK" in capsys.readouterr().out
    assert not cfg.cache.exists()


@pytest.mark.parametrize("failure", ["artifact", "source", "count", "metadata", "resource"])
def test_preflight_rejects_bad_inputs(project, failure):
    cfg, _ = project
    if failure == "artifact":
        cfg = replace(cfg, artifact_hashes={**cfg.artifact_hashes, "dataset_splits.npz": "0" * 64})
    if failure == "source":
        cfg = replace(cfg, source_hash="0" * 64)
    if failure == "count":
        cfg = replace(cfg, counts={**cfg.counts, "train": 4})
    if failure == "metadata":
        path = cfg.root / "Cache/splits/dataset_splits.npz"
        with np.load(path, allow_pickle=False) as saved:
            arrays = dict(saved)
        arrays["train_metadata"][0, 0] += 1
        np.savez(path, **arrays)
        cfg = replace(cfg, artifact_hashes={**cfg.artifact_hashes, path.name: integrity.sha256(path)})
    if failure == "resource":
        cfg = replace(cfg, min_ram=10**30)
    with pytest.raises((ValueError, RuntimeError)):
        cli.execute(cfg, "preflight")
    assert not cfg.cache.exists()


def test_build_and_idempotent_resume(project, capsys):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    ledger_path = cfg.runs / "batches.json"
    ledger = json.loads(ledger_path.read_bytes())
    assert ledger["manifest_sha256"] == integrity.sha256(cfg.runs / "manifest.json")
    assert ledger["batches"]["train/batch_00000.pt"]["indices"] == [2, 0]
    assert ledger["batches"]["train/batch_00001.pt"]["graph_count"] == 1
    manifest = (cfg.runs / "manifest.json").read_bytes()
    ledger_bytes = ledger_path.read_bytes()
    with pytest.raises(ValueError, match="explicit --resume"):
        cli.execute(cfg, "build", "train")
    cli.execute(cfg, "build", "train", True)
    assert (cfg.runs / "manifest.json").read_bytes() == manifest
    assert ledger_path.read_bytes() == ledger_bytes
    assert "0 new" in capsys.readouterr().out
    cli.execute(cfg, "build", "all", True)
    assert len(json.loads(ledger_path.read_bytes())["batches"]) == 4
    assert any("Build complete" in p.read_text(encoding="utf-8") for p in cfg.runs.glob("run-*.log"))


@pytest.mark.parametrize("failure", ["digest", "missing_batch", "missing_entry", "unknown", "tmp",
                                     "bad_config", "missing_manifest", "bad_manifest", "bad_ledger"])
def test_resume_rejects_inconsistent_cache(project, failure):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    split = cfg.cache / "train"
    batch = split / "batch_00000.pt"
    ledger = cfg.runs / "batches.json"
    manifest = cfg.runs / "manifest.json"
    if failure == "digest":
        batch.write_bytes(b"bad")
    elif failure == "missing_batch":
        batch.unlink()
    elif failure == "missing_entry":
        record = json.loads(ledger.read_bytes())
        del record["batches"]["train/batch_00000.pt"]
        integrity.atomic_json(ledger, record)
    elif failure in ("unknown", "tmp"):
        (split / ("batch_99999.pt" if failure == "unknown" else "batch_00002.tmp")).touch()
    elif failure == "bad_config":
        (split / "config.json").write_text("{}")
    elif failure == "missing_manifest":
        manifest.unlink()
    elif failure == "bad_manifest":
        manifest.write_text("{")
    elif failure == "bad_ledger":
        ledger.write_text("{")
    with pytest.raises(ValueError):
        cli.execute(cfg, "build", "all", True)
    assert not (cfg.cache / "validation").exists()


def test_resume_compares_provenance_except_commit(project, monkeypatch):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    initial = cli.provenance
    monkeypatch.setattr(cli, "provenance", lambda *a: {**initial(*a), "git_commit": "c" * 40})
    cli.execute(cfg, "build", "train", True)
    for key in ("source_files", "dependencies"):
        monkeypatch.setattr(cli, "provenance", lambda *a: {**initial(*a), key: {}})
        with pytest.raises(ValueError, match="provenance"):
            cli.execute(cfg, "build", "train", True)


def test_interruption_and_resume_single_handler(project, monkeypatch, capsys):
    cfg, _ = project
    original = cli.resources
    original_init = DataHandler.__init__
    opened, checks = [], []

    def track(handler, *args):
        original_init(handler, *args)
        opened.append(handler)

    def interrupt(settings):
        checks.append(1)
        if len(checks) == 3:
            raise KeyboardInterrupt
        return original(settings)

    monkeypatch.setattr(DataHandler, "__init__", track)
    monkeypatch.setattr(cli, "resources", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.execute(cfg, "build", "train")
    assert len(opened) == 1 and not opened[0]._h5_file.id.valid
    assert "1/2 verified batches" in capsys.readouterr().out
    monkeypatch.setattr(cli, "resources", original)
    cli.execute(cfg, "build", "train", True)
    assert len(opened) == 2 and not opened[1]._h5_file.id.valid


def test_ledger_failure_after_batch_publication(project, monkeypatch):
    cfg, _ = project
    original = integrity.atomic_json

    def fail(path, value):
        if path.name == "batches.json" and value["batches"]:
            raise OSError("ledger write failed")
        original(path, value)

    monkeypatch.setattr(integrity, "atomic_json", fail)
    with pytest.raises(OSError, match="ledger write failed"):
        cli.execute(cfg, "build", "train")
    assert (cfg.cache / "train/batch_00000.pt").is_file()
    assert not (cfg.cache / "train/batch_00001.pt").exists()
    with pytest.raises(ValueError, match="Manual recovery"):
        cli.execute(cfg, "build", "train", True)


def test_single_full_source_hash_across_all_splits(project, monkeypatch):
    cfg, _ = project
    original = DataHandler.get_source_sha256
    calls = []

    def track(handler):
        if handler._source_sha256 is None:
            calls.append(handler)
        return original(handler)

    monkeypatch.setattr(DataHandler, "get_source_sha256", track)
    cli.execute(cfg, "build")
    assert len(calls) == 1 and not calls[0]._h5_file.id.valid


def test_hash_matched_batch_still_requires_valid_content(project):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    directory = cfg.cache / "train"
    batch = directory / "batch_00000.pt"
    graphs = torch.load(batch, weights_only=False)
    graphs[0].y[0] = 99
    torch.save(graphs, batch)
    ledger_path = cfg.runs / "batches.json"
    ledger = json.loads(ledger_path.read_bytes())
    record = ledger["batches"]["train/batch_00000.pt"]
    record.update(sha256=integrity.sha256(batch), size=batch.stat().st_size)
    integrity.atomic_json(ledger_path, ledger)
    with pytest.raises(ValueError, match="label mismatch"):
        cli.execute(cfg, "build", "train", True)


def test_real_v2_pipeline(project, monkeypatch):
    cfg, original = project
    monkeypatch.setattr(builder, "build_galaxy_graph", original)
    cli.execute(cfg, "build", "test")
    assert (cfg.cache / "test/batch_00000.pt").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows byte-range lock")
def test_lock_releases_after_exception(tmp_path):
    path = tmp_path / "writer.lock"
    with pytest.raises(KeyboardInterrupt), integrity.writer_lock(path):
        with pytest.raises(RuntimeError, match="lock unavailable"), integrity.writer_lock(path):
            pytest.fail("second writer acquired lock")
        raise KeyboardInterrupt
    assert path.exists()
    with integrity.writer_lock(path):
        assert path.exists()

def test_batch_snapshot_and_digest_before_deserialization(project, monkeypatch):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    path = cfg.cache / "train/batch_00000.pt"
    contents = path.read_bytes()
    original = torch.load
    observed = []

    def track(stream, **kwargs):
        observed.append(stream.getvalue())
        return original(stream, **kwargs)

    monkeypatch.setattr(torch, "load", track)
    cli.execute(cfg, "preflight", "train")
    assert observed[0] == contents
    observed.clear()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="record mismatch"):
        cli.execute(cfg, "preflight", "train")
    assert not observed


@pytest.mark.parametrize("raw", ['{"a":{"x":1,"x":2}}', '{"a":NaN}', '{"a":Infinity}',
                                 '{"a":-Infinity}', '{"a":1e999}'])
def test_strict_record_json(tmp_path, raw):
    path = tmp_path / "record.json"
    path.write_text(raw)
    with pytest.raises(ValueError, match="Invalid JSON"):
        integrity.read_record(path)


@pytest.mark.parametrize("field,value", [("batch_id", True), ("batch_id", 0.0),
    ("batch_id", 99), ("size", True), ("size", 10.0), ("indices", [True, 0]),
    ("indices", [0, 2]), ("path", "../train/batch_00000.pt")])
def test_invalid_ledger_fields(project, field, value):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    path = cfg.runs / "batches.json"
    ledger = json.loads(path.read_bytes())
    ledger["batches"]["train/batch_00000.pt"][field] = value
    integrity.atomic_json(path, ledger)
    with pytest.raises(ValueError, match="ledger|index slice"):
        cli.execute(cfg, "build", "validation", True)
    assert not (cfg.cache / "validation").exists()


def test_status_admin_diagnostics_without_batch_io(project, monkeypatch, capsys):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    capsys.readouterr()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("status deserialized"))
    sha256 = integrity.sha256

    def hash_admin(path):
        assert path.suffix != ".pt"
        return sha256(path)

    monkeypatch.setattr(integrity, "sha256", hash_admin)
    cli.status(cfg, "train")
    assert "contents unchecked" in capsys.readouterr().out
    (cfg.cache / "train/batch_00001.pt").unlink()
    cli.status(cfg, "train")
    assert "presence mismatch" in capsys.readouterr().out
    (cfg.runs / "batches.json.orphan.tmp").touch()
    cli.status(cfg, "train")
    assert "Unexpected run entry" in capsys.readouterr().out


def test_interrupt_after_ledger_replacement(project, monkeypatch, capsys):
    cfg, _ = project
    publish = integrity.atomic_json

    def interrupt(path, record):
        publish(path, record)
        if path.name == "batches.json" and record["batches"]:
            raise KeyboardInterrupt

    monkeypatch.setattr(integrity, "atomic_json", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.execute(cfg, "build", "train")
    output = capsys.readouterr().out
    assert "2/3 verified graphs (0 prior, 2 new)" in output
    assert "last newly verified batch=train/batch_00000.pt" in output
    batch = cfg.cache / "train/batch_00000.pt"
    contents = batch.read_bytes()
    monkeypatch.setattr(integrity, "atomic_json", publish)
    cli.execute(cfg, "build", "train", True)
    assert batch.read_bytes() == contents


def test_separate_validation_resume(project):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    ledger_path = cfg.runs / "batches.json"
    prior = json.loads(ledger_path.read_bytes())["batches"]
    cli.execute(cfg, "build", "validation", True)
    after = json.loads(ledger_path.read_bytes())["batches"]
    assert after.keys() - prior.keys() == {"validation/batch_00000.pt"}
    assert all(after[k] == v for k, v in prior.items())


def test_import_and_help_in_fresh_process(tmp_path):
    from pathlib import Path
    import os
    import subprocess

    root = Path(cli.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}
    child = subprocess.run([sys.executable, "-B", "-c",
                            "import sys; import scripts.build_graph_cache; "
                            "assert not any(m in sys.modules for m in ('torch', 'h5py', 'cv2'))"],
                           cwd=tmp_path, env=env, capture_output=True, check=True)
    assert not child.stdout
    help_run = subprocess.run([sys.executable, "-B", "-m", "scripts.build_graph_cache", "--help"],
                              cwd=tmp_path, env=env, capture_output=True, check=True)
    assert b"130" in help_run.stdout and not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["metadata", "shape", "dtype", "nan", "range",
                                  "loop", "missing_reverse", "duplicate"])
def test_batch_graph_invariants(project, case):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    directory = cfg.cache / "train"
    path = directory / "batch_00000.pt"
    config = json.loads((directory / "config.json").read_bytes())
    graphs = torch.load(path, weights_only=False)
    metadata = np.concatenate([g.metadata.numpy() for g in graphs])
    labels = [g.y.item() for g in graphs]
    graph = graphs[0]
    if case == "metadata":
        graph.metadata[0, 0] += 1
    elif case == "shape":
        graph.x = graph.x[:, :2]
    elif case == "dtype":
        graph.x = graph.x.double()
    elif case == "nan":
        graph.x[0, 2] = torch.nan
    else:
        graph.edge_index = torch.tensor({
            "range": [[0, 2], [2, 0]], "loop": [[0, 1, 0], [1, 0, 0]],
            "missing_reverse": [[0], [1]], "duplicate": [[0, 1, 0], [1, 0, 1]],
        }[case])
    torch.save(graphs, path)
    with pytest.raises(ValueError):
        integrity.validate_batch(directory, config, 0, labels, metadata)


@pytest.mark.parametrize("after_first", [False, True])
def test_disk_threshold(project, monkeypatch, after_first):
    import shutil

    cfg, _ = project
    cfg = replace(cfg, min_disk=10)
    usage = iter([100, 100, 0] if after_first else [0])
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(100, 0, next(usage)))
    with pytest.raises(RuntimeError, match="Insufficient resources"):
        cli.execute(cfg, "build" if after_first else "preflight", "train")
    assert (cfg.cache / "train/batch_00000.pt").is_file() == after_first
    assert not (cfg.cache / "train/batch_00001.pt").exists()


@pytest.mark.parametrize("exc", [None, ValueError("failure"), KeyboardInterrupt()])
def test_run_log_closes_handler(tmp_path, monkeypatch, exc):
    cfg = cli.Settings(tmp_path)
    cfg.runs.mkdir(parents=True)
    original = cli.logging.FileHandler
    handlers = []

    def track(*args, **kwargs):
        handler = original(*args, **kwargs)
        handlers.append(handler)
        return handler

    monkeypatch.setattr(cli.logging, "FileHandler", track)
    if exc is None:
        with cli.run_log(cfg) as report:
            report("success")
    else:
        with pytest.raises(type(exc)), cli.run_log(cfg) as report:
            report("failure")
            raise exc
    assert handlers[0].stream is None


def test_builder_hook_order_and_error_stops_next_batch(project):
    cfg, _ = project
    with cli.checked_inputs(cfg) as (handler, arrays, configs):
        ids, metadata = arrays["train"]
        events = []
        target = cfg.root / "standalone"

        def before(batch_id, size, path):
            assert not path.exists()
            events.append(("before", batch_id, size))

        def progress(batch_id, size, state, path):
            assert path.is_file()
            events.append((state, batch_id, size))
            if state == "saved":
                raise ValueError("stop callback")

        with pytest.raises(ValueError, match="stop callback"):
            builder.build_and_cache_dataset(handler, ids, metadata, target, 2,
                before_batch=before, progress_callback=progress, **configs["train"]["graph_params"])
        assert events == [("before", 0, 2), ("saved", 0, 2)]
        assert not (target / "batch_00001.pt").exists()
        builder.build_and_cache_dataset(handler, ids, metadata, target, 2,
                                        **configs["train"]["graph_params"])
        assert (target / "batch_00001.pt").is_file()


def test_resume_rate_and_eta_exclude_prior_work(project, monkeypatch, capsys):
    cfg, _ = project
    cli.execute(cfg, "build", "train")
    capsys.readouterr()
    ticks = iter([0.0, 1.0, 3.0, 5.0, 6.0])
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(ticks))
    cli.execute(cfg, "build", "all", True)
    output = capsys.readouterr().out
    assert "existing/new batches 2/1; elapsed 2.0s, 1.00 new graphs/s, ETA pending" in output
    assert "existing/new batches 2/2; elapsed 4.0s, 1.00 new graphs/s, ETA 0.0s" in output


def test_source_change_during_build_prevents_publication(project, monkeypatch):
    cfg, _ = project
    original = builder.build_galaxy_dataset
    clean = True

    def build(*args, **kwargs):
        nonlocal clean
        graphs = original(*args, **kwargs)
        clean = False
        return graphs

    def guard(*args):
        if not clean:
            raise ValueError("Generation source files changed during execution")

    monkeypatch.setattr(builder, "build_galaxy_dataset", build)
    monkeypatch.setattr(cli, "check_sources", guard)
    with pytest.raises(ValueError, match="changed during execution"):
        cli.execute(cfg, "build", "train")
    assert not list((cfg.cache / "train").glob("batch_*"))
    assert not json.loads((cfg.runs / "batches.json").read_bytes())["batches"]
