import hashlib
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scripts import build_graph_cache as cli
from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from scripts import migrate_graph_cache as command
from scripts.graph_cache_integrity import validate_quality_records, validate_records
from scripts.graph_cache_migration import _trusted_json
from source.DataHandler import DataHandler
from source.DatasetQuality import ExclusionRecord
from source.DatasetSplits import save_dataset_splits
from source.MetadataPreprocessing import (
    fit_metadata_preprocessing, save_metadata_preprocessing, transform_metadata,
)
from source.QualityArtifacts import save_quality_artifacts


@pytest.fixture
def migration_project(tmp_path, migration_git_template):
    repository = Path(__file__).resolve().parents[1]
    for name in (*migration.UNCHANGED_ALGORITHM_FILES, "Source/GalaxyGraphBuilder.py"):
        target = tmp_path / "source" / Path(name).name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(repository / "source" / Path(name).name, target)
    template, hashes = migration_git_template
    shutil.copytree(template, tmp_path / ".git")
    galaxy = tmp_path / "galaxy"
    galaxy.mkdir()
    source = galaxy / "Galaxy10_DECals.h5"
    raw = np.arange(32, dtype=np.float32).reshape(8, 4)
    images = np.random.default_rng(160).integers(90, 256, (8, 48, 48, 3), dtype=np.uint8)
    images[2] = 32
    images[1] = 32
    with h5py.File(source, "w") as file:
        file["images"], file["ans"] = images, np.arange(8)
        for column, field in enumerate(("ra", "dec", "pxscale", "redshift")):
            file[field] = raw[:, column]
    canonical = tmp_path / "cache/splits"
    canonical.mkdir(parents=True)
    pre = fit_metadata_preprocessing(raw[[0, 7, 2, 3]])
    splits = {}
    for name, indices in (("train", [0, 7, 2, 3]), ("val", [1, 4]), ("test", [6, 5])):
        splits[name + "_indices"] = np.array(indices, dtype=np.int64)
        splits[name + "_metadata"] = transform_metadata(raw[indices], pre)
    save_dataset_splits(canonical / "dataset_splits.npz", splits, dataset_size=8)
    save_metadata_preprocessing(canonical / "metadata_preprocessing.joblib", pre)
    settings = cli.Settings(tmp_path, {path.name: integrity.sha256(path) for path in canonical.iterdir()},
                            integrity.sha256(source), {"train": 4, "validation": 2, "test": 2},
                            min_ram=0, min_disk=0, batch_size=2)
    quality = canonical / "quality_v1"
    with DataHandler(galaxy) as handler:
        save_quality_artifacts(
            quality, handler, canonical, [ExclusionRecord(2, "train", 2, 2, (32, 32, 32)),
                                          ExclusionRecord(1, "validation", 0, 1, (32, 32, 32))],
            canonical_sha256={"hdf5": settings.source_hash, **settings.artifact_hashes},
            creator_revision=migration.APPROVED_BUILDER_REVISION,
        )
    with cli.checked_inputs(settings) as (handler, arrays, configs):
        revision = migration.HISTORICAL_REVISION
        manifest = cli.provenance(settings, configs, (revision, hashes))
        directory = settings.cache / "train"
        directory.mkdir(parents=True)
        integrity.atomic_json(directory / "config.json", configs["train"])
        indices, metadata = arrays["train"]
        graphs = [
            Data(x=torch.tensor([[0.0, 0.25, 1.0], [0.5, 1.0, 2.0]]),
                 edge_index=torch.tensor([[0, 1], [1, 0]]), y=torch.tensor([int(index)]),
                 metadata=torch.from_numpy(row.copy()).unsqueeze(0), label_text="fixture",
                 extra=torch.tensor([int(index), -1], dtype=torch.int64))
            for index, row in zip(indices[:2], metadata[:2], strict=True)
        ]
        torch.save(graphs, directory / "batch_00000.pt")
        record = integrity.batch_record(settings.cache, "train", 0, configs["train"],
                                        indices, handler.get_labels(), metadata)
    settings.runs.mkdir()
    manifest_path, ledger_path = settings.runs / "manifest.json", settings.runs / "batches.json"
    integrity.atomic_json(manifest_path, manifest)
    manifest_hash = integrity.sha256(manifest_path)
    integrity.atomic_json(ledger_path, {"schema_version": 1, "manifest_sha256": manifest_hash,
                                       "batches": {record["path"]: record}})
    refs = migration.References(manifest_hash, integrity.sha256(ledger_path),
                                integrity.sha256(quality / "dataset_manifest.json"))
    return settings, quality, refs


def _target(settings):
    return command.Target(settings.root / "cache/graphs_v2_quality_v1", 0, 0)


def test_migration_fixture_owns_historical_git_objects(migration_project, migration_git_template):
    settings, _, _ = migration_project
    template, _ = migration_git_template
    git_dir = settings.root / ".git"
    assert git_dir.is_dir() and not git_dir.is_symlink()
    assert not (git_dir / "objects/info/alternates").exists()
    assert not (git_dir / "objects/info/http-alternates").exists()
    assert migration._git(settings.root, "rev-parse", "--show-toplevel").strip().decode() == settings.root.as_posix()
    assert not migration._git(settings.root, "remote")
    assert migration._git(settings.root, "rev-list", "--count", "HEAD").strip() == b"2"
    assert migration._git(settings.root, "rev-parse", "HEAD^").decode().strip() == migration.HISTORICAL_REVISION
    for revision in (migration.HISTORICAL_REVISION, migration.APPROVED_BUILDER_REVISION):
        args = ("ls-tree", "-rz", revision)
        assert migration._git(settings.root, *args) == migration._git(template.parent, *args)
    migration._git(settings.root, "update-ref", "refs/heads/isolation-probe", migration.HISTORICAL_REVISION)
    assert not migration._git(template.parent, "for-each-ref", "refs/heads/isolation-probe")


def test_preflight_and_batch_round_trip(migration_project):
    settings, quality, refs = migration_project
    target = _target(settings)
    with migration.checked_migration(settings, target, quality, refs) as result:
        handler, original, configs, active, target_configs, manifest, _, records = result
        assert handler.size == manifest["original_count"] == 8
        assert manifest["retained_count"] == 6
        assert active["train"][0].tolist() == [0, 7, 3]
        assert configs["train"]["fingerprint"] != target_configs["train"]["fingerprint"]
        record = records["train/batch_00000.pt"]
        directory = settings.cache / "train"
        labels = handler.get_labels()[record["indices"]]
        old_rows, new_rows = original["train"][1][:2], active["train"][1][:2]
        assert not np.array_equal(old_rows, new_rows)
        data = migration.prepare_migrated_batch(directory, record, configs["train"],
                                                target_configs["train"], labels, old_rows, new_rows)
        graphs = torch.load(BytesIO(data), weights_only=False, map_location="cpu")
        old = torch.load(directory / "batch_00000.pt", weights_only=False, map_location="cpu")
        migration._verify_preserved_fields(old, graphs)
        for graph, row in zip(graphs, new_rows, strict=True):
            assert graph.metadata.dtype == torch.float32
            assert torch.equal(graph.metadata, torch.from_numpy(row.copy()).unsqueeze(0))
        assert integrity.sha256(directory / "batch_00000.pt") == record["sha256"]
    assert not target.cache.exists()


@pytest.mark.parametrize(("field", "message"), [
    ("historical_manifest", "manifest.json"),
    ("historical_ledger", "batches.json"),
    ("quality_manifest", "dataset_manifest.json"),
    ("hdf5", "HDF5 SHA-256 mismatch"),
    ("overlap", "overlaps a protected directory"),
    ("batch_hash", "batch_00000.pt"),
    ("artifact_hash", "dataset_splits.npz"),
    ("historical_revision", "outside the approved compatibility rule"),
])
def test_preflight_rejects_mismatched_inputs(migration_project, field, message):
    settings, quality, refs = migration_project
    target = _target(settings)
    if field == "hdf5":
        with (settings.root / "galaxy/Galaxy10_DECals.h5").open("ab") as file:
            file.write(b"changed")
    elif field == "overlap":
        target = replace(target, cache=settings.cache)
    elif field == "batch_hash":
        (settings.cache / "train/batch_00000.pt").write_bytes(b"changed")
    elif field == "artifact_hash":
        (quality / "dataset_splits.npz").write_bytes(b"changed")
    elif field == "historical_revision":
        path = settings.runs / "manifest.json"
        manifest = integrity.read_record(path)
        manifest["git_commit"] = "f" * 40
        integrity.atomic_json(path, manifest)
        refs = replace(refs, historical_manifest=integrity.sha256(path))
    else:
        refs = replace(refs, **{field: "f" * 64})
    with pytest.raises(ValueError, match=message):
        with migration.checked_migration(settings, target, quality, refs):
            pytest.fail("Invalid preflight unexpectedly yielded")
    assert not _target(settings).cache.exists()


@pytest.mark.parametrize(("case", "message"), [
    ("hash", "SHA-256 mismatch"), ("size", "size mismatch"),
    ("geometry", "degenerate spatial coordinates"), ("label", "label mismatch"),
    ("metadata", "metadata mismatch"), ("edges", "invalid undirected"),
    ("extra", "cannot safely compare field"), ("serialization", "preserved field changed"),
])
def test_batch_rejects_corruption(migration_project, monkeypatch, case, message):
    settings, quality, refs = migration_project
    with migration.checked_migration(settings, _target(settings), quality, refs) as result:
        handler, original, configs, active, target_configs, _, _, records = result
        record = records["train/batch_00000.pt"].copy()
        directory = settings.cache / "train"
        path = directory / "batch_00000.pt"
        labels = handler.get_labels()[record["indices"]]
        old_rows, new_rows = original["train"][1][:2], active["train"][1][:2]
        graphs = torch.load(path, weights_only=False, map_location="cpu")
        if case in {"hash", "size"}:
            def forbid_load(*args, **kwargs):
                pytest.fail("Deserialization occurred before integrity checks")
            monkeypatch.setattr(torch, "load", forbid_load)
            if case == "hash":
                record["sha256"] = "f" * 64
            else:
                record["size"] += 1
        elif case == "serialization":
            real_save = torch.save

            def change(graphs, buffer):
                graphs[0].extra[0] += 1
                real_save(graphs, buffer)

            monkeypatch.setattr(torch, "save", change)
        else:
            graph = graphs[0]
            if case == "geometry":
                graph.x[1, :2] = graph.x[0, :2]
            elif case == "label":
                graph.y[0] += 1
            elif case == "metadata":
                graph.metadata[0, 0] += 1
            elif case == "edges":
                graph.edge_index[1, 0] = 0
            else:
                graph.extra = {"unknown": 42}
            torch.save(graphs, path)
            record.update(size=path.stat().st_size, sha256=integrity.sha256(path))
        with pytest.raises(ValueError, match=message):
            migration.prepare_migrated_batch(directory, record, configs["train"],
                                             target_configs["train"], labels, old_rows, new_rows)


@pytest.fixture
def quality_command(migration_project, monkeypatch):
    settings, quality, refs = migration_project
    target = _target(settings)
    repository = Path(__file__).resolve().parents[1]
    real = cli.Settings(repository)
    hashes = cli.source_hashes(real)
    snapshot = migration.APPROVED_BUILDER_REVISION, hashes
    # Existing revision and working sources are verified separately by the preflight.
    monkeypatch.setattr(cli, "capture_sources", lambda _: snapshot)
    monkeypatch.setattr(cli, "check_sources", lambda _, saved: (
        cli.source_hashes(real) == saved[1] or pytest.fail("Working sources changed")))
    return settings, target, quality, refs


def test_migrate_build_resume_round_trip(quality_command):
    settings, target, _, _ = quality_command
    reports = []
    command._migrate(*quality_command, "preflight", False, reports.append)
    assert not target.cache.exists()
    command._migrate(*quality_command, "migrate", False, reports.append)
    batch = target.cache / "train/batch_00000.pt"
    signature, digest = integrity.file_signature(batch.stat()), integrity.sha256(batch)
    command._migrate(*quality_command, "build", True, reports.append)
    command._migrate(*quality_command, "build", True, reports.append)
    assert (integrity.file_signature(batch.stat()), integrity.sha256(batch)) == (signature, digest)
    records = integrity.read_record(target.runs / "batches.json")["batches"]
    assert records["train/batch_00000.pt"]["origin"]["kind"] == "migrated"
    assert records["train/batch_00000.pt"]["record"]["indices"] == [0, 7]
    assert records["test/batch_00000.pt"]["origin"]["kind"] == "generated"

    assert 6 in records["test/batch_00000.pt"]["record"]["indices"]


@pytest.mark.parametrize(("boundary", "resumable"), [
    ("before_publish", True), ("after_publish", False), ("after_ledger", True),
])
def test_migrate_interruptions(quality_command, monkeypatch, boundary, resumable):
    _, target, _, _ = quality_command
    publish, atomic_json = command._publish_new, integrity.atomic_json

    def interrupted_publish(path, data):
        if path.suffix == ".pt" and boundary == "before_publish":
            raise KeyboardInterrupt
        publish(path, data)
        if path.suffix == ".pt" and boundary == "after_publish":
            raise KeyboardInterrupt

    def interrupted_ledger(path, value):
        atomic_json(path, value)
        if boundary == "after_ledger":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(command, "_publish_new", interrupted_publish)
        patch.setattr(integrity, "atomic_json", interrupted_ledger)
        with pytest.raises(KeyboardInterrupt):
            command._migrate(*quality_command, "migrate", False, print)
    _assert_unlocked(target)
    batch = target.cache / "train/batch_00000.pt"
    ledger = integrity.read_record(target.runs / "batches.json")["batches"]
    assert batch.exists() == (boundary != "before_publish")
    assert bool(ledger) == (boundary == "after_ledger")
    before = _inventory(target.cache)
    if resumable:
        command._migrate(*quality_command, "migrate", True, print)
        if boundary == "after_ledger":
            key = batch.relative_to(target.cache)
            assert _inventory(target.cache)[key] == before[key]
    else:
        with pytest.raises(ValueError, match="presence mismatch"):
            command._migrate(*quality_command, "migrate", True, print)
        assert _inventory(target.cache) == before
    _assert_unlocked(target)


def test_quality_writer_lock_excludes_other_process(quality_command):
    _, target, _, _ = quality_command
    target.runs.mkdir(parents=True)
    path = target.runs / "writer.lock"
    code = ("from pathlib import Path; import sys\n"
            "from scripts.graph_cache_integrity import writer_lock\n"
            "with writer_lock(Path(sys.argv[1])): print('acquired')\n")
    args = [sys.executable, "-B", "-c", code, str(path)]
    with integrity.writer_lock(path):
        blocked = subprocess.run(args, capture_output=True, text=True, timeout=20)
    acquired = subprocess.run(args, capture_output=True, text=True, timeout=20)
    assert blocked.returncode != 0 and "Cache writer lock unavailable" in blocked.stderr
    assert acquired.returncode == 0 and "acquired" in acquired.stdout


def _cli_args(fixture, *action):
    settings, _, _, refs = fixture
    return [*action, "--root", str(settings.root),
            "--split-counts", "4", "2", "2", "--batch-size", "2",
            "--hdf5-sha256", settings.source_hash,
            "--split-sha256", settings.artifact_hashes["dataset_splits.npz"],
            "--preprocessing-sha256", settings.artifact_hashes["metadata_preprocessing.joblib"],
            "--historical-manifest-sha256", refs.historical_manifest,
            "--historical-ledger-sha256", refs.historical_ledger,
            "--quality-manifest-sha256", refs.quality_manifest]


def _inventory(root, *, include_lock=True):
    return {path.relative_to(root): (integrity.file_signature(path.stat()), integrity.sha256(path))
            for path in root.rglob("*")
            if path.is_file() and (include_lock or path.name != "writer.lock")}


def _assert_unlocked(target):
    assert not list(target.cache.rglob("*.tmp"))
    with integrity.writer_lock(target.runs / "writer.lock"):
        pass


def test_interrupt_between_migrated_batches(quality_command, monkeypatch, capsys):
    settings, target, quality, refs = quality_command
    with cli.checked_inputs(settings) as (handler, arrays, configs):
        indices, rows = arrays["test"]
        directory = settings.cache / "test"
        directory.mkdir()
        integrity.atomic_json(directory / "config.json", configs["test"])
        template = torch.load(settings.cache / "train/batch_00000.pt", weights_only=False)
        for graph, index, row in zip(template, indices, rows, strict=True):
            graph.y = torch.tensor([int(index)])
            graph.metadata = torch.from_numpy(row.copy()).unsqueeze(0)
        torch.save(template, directory / "batch_00000.pt")
        record = integrity.batch_record(settings.cache, "test", 0, configs["test"],
                                        indices, handler.get_labels(), rows)
    ledger_path = settings.runs / "batches.json"
    ledger = integrity.read_record(ledger_path)
    ledger["batches"][record["path"]] = record
    integrity.atomic_json(ledger_path, ledger)
    fixture = settings, target, quality, replace(refs, historical_ledger=integrity.sha256(ledger_path))
    source = _inventory(settings.cache)

    # Progress runs after publication and the ledger update.
    with monkeypatch.context() as patch:
        def interrupt_progress(message, *, file=None):
            if file is None and message.startswith("migrated:"):
                raise KeyboardInterrupt
            print(message, file=file)
        patch.setattr(command, "print", interrupt_progress, raising=False)
        assert command.main(_cli_args(fixture, "migrate", "--execute")) == 130
    assert "verified progress is recorded in the batch ledger" in capsys.readouterr().err
    first = integrity.read_record(target.runs / "batches.json")["batches"]
    assert len(first) == 1
    path = target.cache / next(iter(first))
    signature = integrity.file_signature(path.stat()), integrity.sha256(path)
    assert len(list(target.cache.glob("*/batch_*.pt"))) == 1
    _assert_unlocked(target)
    command._migrate(*fixture, "migrate", True, print)
    assert signature == (integrity.file_signature(path.stat()), integrity.sha256(path))
    assert len(integrity.read_record(target.runs / "batches.json")["batches"]) == 2
    command._migrate(*fixture, "status", False, print)
    assert source == _inventory(settings.cache)


def test_interrupt_between_manifest_and_ledger(quality_command, monkeypatch):
    _, target, _, _ = quality_command
    publish = command._json_new

    def interrupt(path, value):
        if path.name == "batches.json":
            raise KeyboardInterrupt
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(command, "_json_new", interrupt)
        with pytest.raises(KeyboardInterrupt):
            command._migrate(*quality_command, "migrate", False, print)
    assert (target.runs / "manifest.json").is_file()
    assert not (target.runs / "batches.json").exists()
    assert not list(target.cache.glob("*/batch_*.pt"))
    before = _inventory(target.cache)
    _assert_unlocked(target)
    for action in ("status", "migrate", "build"):
        with pytest.raises(ValueError, match="Incomplete quality administration"):
            command._migrate(*quality_command, action, action != "status", print)
        assert _inventory(target.cache) == before
        _assert_unlocked(target)


def test_interrupt_during_real_graph_generation(quality_command, monkeypatch, capsys):
    from source import GalaxyGraphBuilder as builder

    _, target, _, _ = quality_command
    command._migrate(*quality_command, "migrate", False, print)
    build_graph = builder.build_galaxy_graph
    # Preserve the callable signature used to derive the cache fingerprint.
    from functools import wraps
    calls = 0

    @wraps(build_graph)
    def interrupt(*args, **kwargs):
        nonlocal calls
        graph = build_graph(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return graph

    with monkeypatch.context() as patch:
        patch.setattr(builder, "build_galaxy_graph", interrupt)
        assert command.main(_cli_args(quality_command, "build", "--execute", "--resume")) == 130
    assert "verified progress is recorded in the batch ledger" in capsys.readouterr().err
    assert calls == 2
    records = integrity.read_record(target.runs / "batches.json")["batches"]
    assert {key: value["origin"]["kind"] for key, value in records.items()} == {
        "train/batch_00000.pt": "migrated", "train/batch_00001.pt": "generated"}
    assert not (target.cache / "validation/batch_00000.pt").exists()
    before = {key: value for key, value in _inventory(target.cache).items() if key.suffix == ".pt"}
    _assert_unlocked(target)
    command._migrate(*quality_command, "build", True, print)
    assert before.items() <= _inventory(target.cache).items()
    command._migrate(*quality_command, "status", False, print)
    assert len(integrity.read_record(target.runs / "batches.json")["batches"]) == 4


def test_interrupted_migration_can_handoff_to_build(quality_command, monkeypatch):
    _, target, _, _ = quality_command

    def interrupt(message, *, file=None):
        if file is None and message.startswith("migrated:"):
            raise KeyboardInterrupt
        print(message, file=file)

    with monkeypatch.context() as patch:
        patch.setattr(command, "print", interrupt, raising=False)
        assert command.main(_cli_args(quality_command, "migrate", "--execute")) == 130
    batch = target.cache / "train/batch_00000.pt"
    before = integrity.file_signature(batch.stat()), integrity.sha256(batch)
    _assert_unlocked(target)
    command._migrate(*quality_command, "build", True, print)
    assert before == (integrity.file_signature(batch.stat()), integrity.sha256(batch))
    command._migrate(*quality_command, "status", False, print)
    assert len(integrity.read_record(target.runs / "batches.json")["batches"]) == 4


@pytest.mark.parametrize(("hook", "stage"), [
    ("verified_bytes", "migration_source_validation"),
    ("deepcopy", "migration_metadata_replacement"),
    ("save", "migration_metadata_replacement"),
])
def test_migration_failure_preserves_traceback_and_resumes(quality_command, monkeypatch, capsys, hook, stage):
    settings, target, _, _ = quality_command
    source = _inventory(settings.cache)
    owner = torch if hook == "save" else migration
    real = getattr(owner, hook)
    preflight_batch_seen = False

    def fail(*args, **kwargs):
        nonlocal preflight_batch_seen
        if hook == "verified_bytes":
            if args[0].suffix != ".pt":
                return real(*args, **kwargs)
            if not preflight_batch_seen:
                preflight_batch_seen = True
                return real(*args, **kwargs)
        try:
            raise OSError("underlying synthetic error")
        except OSError as cause:
            raise RuntimeError("injected migration failure") from cause

    with monkeypatch.context() as patch:
        patch.setattr(owner, hook, fail)
        assert command.main(_cli_args(quality_command, "migrate", "--execute")) == 1
    stderr = capsys.readouterr().err
    for value in (stage, "Traceback (most recent call last)", "in fail",
                  "OSError: underlying synthetic error", "RuntimeError: injected migration failure",
                  "direct cause"):
        assert value in stderr
    assert not list(target.cache.glob("*/batch_*.pt"))
    assert not integrity.read_record(target.runs / "batches.json")["batches"]
    _assert_unlocked(target)
    command._migrate(*quality_command, "migrate", True, print)
    assert source == _inventory(settings.cache)


def test_migrate_and_build_contend_for_same_writer_lock(quality_command):
    _, target, _, _ = quality_command
    attempts = []

    def contend(_message):
        before = _inventory(target.cache, include_lock=False)
        with pytest.raises(RuntimeError, match="Cache writer lock unavailable"):
            command._migrate(*quality_command, "build", True, print)
        assert _inventory(target.cache, include_lock=False) == before
        attempts.append(True)

    command._migrate(*quality_command, "migrate", False, contend)
    assert attempts == [True]
    _assert_unlocked(target)
    command._migrate(*quality_command, "build", True, print)


def test_isolated_git_cli_migration_build_and_resume(migration_project):
    settings, quality, refs = migration_project
    root = settings.root
    repository = Path(__file__).resolve().parents[1]
    target = _target(settings)

    def git(*args, cwd=root):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()

    git("reset", "--mixed", migration.APPROVED_BUILDER_REVISION)
    # Clear the historical spelling before staging the active source tree on Windows.
    git("rm", "-r", "--cached", "--", "Source")
    for name in ("source", "scripts"):
        for source in (repository / name).glob("*.py"):
            destination = root / name / source.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, destination)
            assert integrity.sha256(destination) == integrity.sha256(source)
    git("config", "core.autocrlf", "false")
    git("add", "--", "source", "scripts")
    git("-c", "user.name=Isolation fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "core.hooksPath=.git", "commit", "-qm", "Snapshot the D5 test sources")
    revision = git("rev-parse", "HEAD")
    args = [
        "--historical-manifest-sha256", refs.historical_manifest,
        "--historical-ledger-sha256", refs.historical_ledger,
        "--quality-manifest-sha256", refs.quality_manifest,
        "--hdf5-sha256", settings.source_hash,
        "--split-sha256", settings.artifact_hashes["dataset_splits.npz"],
        "--preprocessing-sha256", settings.artifact_hashes["metadata_preprocessing.joblib"],
        "--split-counts", "4", "2", "2", "--batch-size", "2",
    ]

    # Limit the synthetic revision bindings to this isolated CLI process.
    launch = (
        "import sys; from scripts import graph_cache_migration as m; "
        "m.HISTORICAL_REVISION, m.APPROVED_BUILDER_REVISION = sys.argv[1:3]; "
        "del sys.argv[1:3]; "
        "from scripts.migrate_graph_cache import main; sys.exit(main())"
    )

    def run(*action, expected=0):
        result = subprocess.run([sys.executable, "-B", "-c", launch, migration.HISTORICAL_REVISION,
                                 migration.APPROVED_BUILDER_REVISION, *action, *args],
                                cwd=root, capture_output=True, text=True, timeout=90)
        assert result.returncode == expected, result.stdout + result.stderr
        if target.runs.exists():
            with integrity.writer_lock(target.runs / "writer.lock"):
                pass
        return result.stdout

    assert "0 verified target batches" in run("status")
    assert "0 verified target batches" in run("preflight")
    run("migrate", expected=2)
    assert not target.cache.exists()
    assert "migrated: train/batch_00000.pt" in run("migrate", "--execute")
    assert "1 verified target batches" in run("status")
    assert "migrated:" not in run("migrate", "--execute", "--resume")
    assert "generated:" in run("build", "--execute", "--resume")
    assert "4 verified target batches" in run("status")
    paths = sorted(target.cache.glob("*/batch_*.pt"))
    assert len(paths) == 4
    before = {path: (integrity.file_signature(path.stat()), integrity.sha256(path)) for path in paths}
    assert "generated:" not in run("build", "--execute", "--resume")
    assert before == {path: (integrity.file_signature(path.stat()), integrity.sha256(path)) for path in paths}
    manifest_path = target.runs / "manifest.json"
    manifest = integrity.read_record(manifest_path)
    assert manifest["writer"]["git_commit"] == revision
    assert manifest["writer"]["source_files"] == cli.source_hashes(cli.Settings(root))
    ledger = integrity.read_record(target.runs / "batches.json")
    assert ledger["manifest_sha256"] == integrity.sha256(manifest_path)
    records = ledger["batches"]
    assert records["train/batch_00000.pt"]["record"]["indices"] == [0, 7]
    assert records["train/batch_00000.pt"]["origin"]["kind"] == "migrated"
    assert records["test/batch_00000.pt"]["record"]["indices"] == [6, 5]
    assert records["test/batch_00000.pt"]["origin"]["kind"] == "generated"

    from torch_geometric.loader import DataLoader
    from source.BatchAwareSampler import BatchAwareSampler
    from source.CachedGalaxyDataset import CachedGalaxyDataset
    from source.GalaxyGNN import GalaxyGNN
    from source.GalaxyGraphBuilder import load_cached_dataset

    with migration.checked_migration(settings, target, quality, refs) as checked:
        _, _, _, active, configs, _, _, historical = checked
        assert records["train/batch_00000.pt"]["origin"]["source"] == historical["train/batch_00000.pt"]
        assert manifest["splits"] == configs
        for split, (indices, rows) in active.items():
            directory = target.cache / split
            fingerprint = configs[split]["fingerprint"]
            eager = load_cached_dataset(directory, expected_fingerprint=fingerprint)
            lazy = CachedGalaxyDataset(directory, expected_fingerprint=fingerprint)
            sampler = BatchAwareSampler(lazy)
            assert sorted(sampler) == list(range(len(indices)))
            assert [int(graph.y.item()) for graph in eager] == indices.tolist()
            for offset, (graph, row) in enumerate(zip(eager, rows, strict=True)):
                migration._verify_preserved_fields([graph], [lazy[offset]])
                assert np.array_equal(graph.metadata.numpy(), row[None, :])
            for batch in DataLoader(lazy, batch_size=2, sampler=sampler):
                with torch.no_grad():
                    result = GalaxyGNN().eval()(batch, batch.metadata)
                assert result.shape == (batch.num_graphs, 10) and torch.isfinite(result).all()


@pytest.fixture
def quality_ledger():
    arrays = {
        "train": (np.array([0, 5], dtype=np.int64), None),
        "validation": (np.array([1], dtype=np.int64), None),
        "test": (np.array([6], dtype=np.int64), None),
    }
    sizes = {name: len(data[0]) for name, data in arrays.items()}
    configs = {name: {"batch_size": 2, "galaxy_count": size, "fingerprint": "0" * 64}
               for name, size in sizes.items()}
    population = {"canonical_size": 7, "active_size": 4, "split_sizes": sizes,
                  "excluded_indices": [2, 3, 4]}
    records = {}
    for name, (indices, _) in arrays.items():
        path = f"{name}/batch_00000.pt"
        records[path] = {"split": name, "batch_id": 0, "path": path, "size": 1,
                         "sha256": "1" * 64, "graph_count": len(indices),
                         "indices": indices.tolist(), "fingerprint": "0" * 64}
    return records, configs, arrays, 7, [2, 3, 4], population


def test_quality_ledger_uses_canonical_range(quality_ledger):
    validate_quality_records(*quality_ledger)
    with pytest.raises(ValueError, match="Invalid ledger entry"):
        validate_records(*quality_ledger[:3])


@pytest.mark.parametrize("corruption", [None, "schema", "run", "source", "version", "manifest", "relabel"])
def test_migration_ledger_distinguishes_origins(quality_ledger, corruption):
    records, configs, arrays, size, excluded, population = quality_ledger
    key = "train/batch_00000.pt"
    historical = {key: {**records[key], "fingerprint": "2" * 64}}
    origin = {"kind": "migrated", "run_id": "migration", "source": historical[key].copy(),
              "migration_version": migration.MIGRATION_VERSION,
              "compatibility_version": migration.COMPATIBILITY_VERSION}
    batches = {path: {"record": record, "origin": {"kind": "generated", "run_id": "build"}}
               for path, record in records.items()}
    batches[key]["origin"] = origin
    digest = "3" * 64
    ledger = {"schema_version": 2, "manifest_sha256": digest, "batches": batches}
    if corruption == "schema":
        ledger["schema_version"] = 1
    elif corruption == "run":
        origin["run_id"] = "build"
    elif corruption == "source":
        origin["source"]["sha256"] = "4" * 64
    elif corruption == "version":
        origin["compatibility_version"] = "unknown"
    elif corruption == "manifest":
        ledger["manifest_sha256"] = "5" * 64
    elif corruption == "relabel":
        batches[key]["origin"] = {"kind": "generated", "run_id": "build"}

    def validate():
        migration.validate_migration_ledger(
            ledger, digest, population, configs, arrays, size, excluded,
            historical, {"migration": "migrated", "build": "generated"},
        )

    if corruption is None:
        validate()
    else:
        with pytest.raises(ValueError):
            validate()


@pytest.mark.parametrize("indices", [
    [-1, 5], [0, 7], [0, 8], [False, 5], [0.0, 5], [2, 5], [1, 5], [5, 0], [0, 0],
])
def test_quality_ledger_rejects_invalid_indices(quality_ledger, indices):
    quality_ledger[0]["train/batch_00000.pt"]["indices"] = indices
    with pytest.raises(ValueError):
        validate_quality_records(*quality_ledger)


@pytest.mark.parametrize(("field", "value"), [
    ("canonical_size", 6), ("active_size", 3), ("split_sizes", {}),
    ("excluded_indices", [0, 3, 4]), ("unknown", 1),
])
def test_quality_ledger_rejects_manifest_population_mismatch(quality_ledger, field, value):
    quality_ledger[-1][field] = value
    with pytest.raises(ValueError, match="differs from verified inputs"):
        validate_quality_records(*quality_ledger)


@pytest.mark.parametrize("data", [b'{"a":1,"a":2}', b'{"a":1e1000}', b'{"a":NaN}', b'[]'])
def test_trusted_json_rejects_invalid_records_with_matching_digest(tmp_path, data):
    path = tmp_path / "record.json"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        _trusted_json(path, hashlib.sha256(data).hexdigest())


def test_trusted_json_requires_external_digest(tmp_path):
    path = tmp_path / "record.json"
    data = b'{"schema_version": 1}'
    path.write_bytes(data)
    assert _trusted_json(path, hashlib.sha256(data).hexdigest()) == {"schema_version": 1}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _trusted_json(path, "0" * 64)
