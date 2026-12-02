import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from dataclasses import replace

import h5py
import joblib
import pytest
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from scripts import graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator
from Source.DataHandler import DataHandler
from Source.TrainingData import TrainingDataSpec, open_training_data
from test_graph_cache_audit import complete, write_ledger
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


def _forbidden(*args, **kwargs):
    pytest.fail("unexpected parse, deserialization, fit, or batch read")


@pytest.fixture
def training(complete, monkeypatch):
    paths, ref, ledger = complete
    shutil.rmtree(paths.historical_cache_dir)
    monkeypatch.setattr(torch, "load", _forbidden)
    monkeypatch.setattr(SimpleImputer, "fit", _forbidden)
    monkeypatch.setattr(StandardScaler, "fit", _forbidden)
    spec = TrainingDataSpec(paths.root, paths.references, integrity.sha256(paths.references))
    return spec, paths, ref, ledger


def _repin(spec, ref):
    integrity.atomic_json(spec.references, ref)
    return replace(spec, reference_sha256=integrity.sha256(spec.references))


def _reject(spec, message):
    with pytest.raises(ValueError, match=message):
        with open_training_data(spec):
            pytest.fail("unexpected authenticated context")


def test_reference_digest_required(tmp_path):
    with pytest.raises(TypeError):
        TrainingDataSpec(tmp_path, tmp_path / "ref.json")


@pytest.mark.parametrize("digest", [None, "", "a" * 63, "g" * 64, "A" * 64, 42])
def test_reference_digest_format(tmp_path, digest):
    with pytest.raises(ValueError, match="reference SHA-256"):
        TrainingDataSpec(tmp_path, tmp_path / "ref.json", digest)


def test_reference_mismatch_before_parse_or_inputs(training, monkeypatch):
    spec, _, _, _ = training
    monkeypatch.setattr(integrity, "decode_json_snapshot", _forbidden)
    monkeypatch.setattr(validator, "_cache_documents", _forbidden)
    monkeypatch.setattr(joblib, "load", _forbidden)
    _reject(replace(spec, reference_sha256="0" * 64), "Input SHA-256 mismatch")


@pytest.mark.parametrize("case", ["unknown", "duplicate", "version", "missing"])
def test_closed_reference_schema(training, case, monkeypatch):
    spec, _, ref, _ = training
    monkeypatch.setattr(validator, "_cache_documents", _forbidden)
    if case == "duplicate":
        spec.references.write_text('{"schema_version":1,' + json.dumps(ref)[1:], encoding="utf-8")
        spec = replace(spec, reference_sha256=integrity.sha256(spec.references))
    else:
        if case == "unknown":
            ref["extra"] = 1
        elif case == "version":
            ref["schema_version"] = 2
        else:
            del ref["canonical"]
        spec = _repin(spec, ref)
    _reject(spec, "Expected reference fields|Duplicate JSON key|schema_version")


def test_inventory_only_context(training, monkeypatch):
    spec, paths, ref, ledger = training
    original_open = Path.open
    handler = []
    original_hash = DataHandler.get_source_sha256
    full_hashes = []

    def open_path(path, *args, **kwargs):
        if path.suffix == ".pt":
            _forbidden()
        return original_open(path, *args, **kwargs)

    def source_hash(self):
        if self._source_sha256 is None:
            full_hashes.append(self)
        handler.append(self)
        return original_hash(self)

    monkeypatch.setattr(Path, "open", open_path)
    monkeypatch.setattr(DataHandler, "get_source_sha256", source_hash)
    lock = paths.cache_dir / "_runs/writer.lock"
    original_state = integrity.file_signature(lock.stat()), lock.read_bytes()
    with open_training_data(spec) as context:
        assert context.active
        assert context.summary["reference_id"] == ref["reference_id"]
        assert context.summary["reference_sha256"] == spec.reference_sha256
        assert context.summary["cache_dir"] == paths.cache_dir
        assert context.summary["mode"] == "inventory_only"
        assert context.summary["checks"]["batch_hash"] == "NOT_REQUESTED"
        assert context.summary["splits"]["test"]["batches"] == 1
        assert set(context.batch_records) == set(ledger["batches"])
        data = context.split_data("train")
        assert data.labels.tolist() == data.indices.tolist() == [0, 7, 3]
        assert context.split_data("validation").metadata.shape == (1, 4)
        data.indices[:] = -1
        data.labels[:] = 0
        data.metadata[:] = -123
        again = context.split_data("train")
        assert again.indices.tolist() == again.labels.tolist() == [0, 7, 3]
        assert (again.metadata != -123).all()
        with pytest.raises(TypeError):
            context.batch_records["train/batch_00000.pt"]["record"]["indices"][0] = 77
        with pytest.raises(TypeError):
            context.split_config("train")["graph_params"]["neuron_count"] = 77
        with pytest.raises(TypeError):
            context.summary["checks"]["batch_hash"] = "PASS"
        with pytest.raises(KeyError):
            context.split_data("test")
        with pytest.raises(RuntimeError, match="lock unavailable"):
            with integrity.reader_lock(lock):
                pytest.fail("lock released before context exit")
    assert len(full_hashes) == 1 and all(item is full_hashes[0] for item in handler)
    assert not full_hashes[0]._h5_file.id.valid
    assert full_hashes[0]._source_stream.closed
    assert not context.active
    for read in (lambda: context.split_data("train"), lambda: context.split_config("train"),
                 lambda: context.batch_records):
        with pytest.raises(RuntimeError, match="closed"):
            read()
    with integrity.reader_lock(lock):
        pass
    assert (integrity.file_signature(lock.stat()), lock.read_bytes()) == original_state


def test_full_hash_and_same_size_corruption(training):
    spec, paths, _, _ = training
    full = replace(spec, full_batch_hash=True)
    with open_training_data(full) as context:
        assert context.summary["mode"] == "full_batch_hash"
        assert context.summary["checks"]["batch_hash"] == "PASS"
    batch = next((paths.cache_dir / "test").glob("*.pt"))
    content = batch.read_bytes()
    batch.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    with open_training_data(spec) as context:
        assert context.summary["checks"]["batch_hash"] == "NOT_REQUESTED"
    _reject(full, "batch_inventory")


@pytest.mark.parametrize(("key", "filename", "message"), [
    ("canonical", "dataset_splits.npz", "dataset_splits.npz"),
    ("canonical", "metadata_preprocessing.joblib", "metadata_preprocessing.joblib"),
    ("quality", "dataset_splits.npz", "dataset_splits.npz"),
    ("quality", "metadata_preprocessing.joblib", "metadata_preprocessing.joblib"),
    ("quality", "dataset_manifest.json", "dataset_manifest.json"),
    ("admin", "manifest.json", "manifest.json"),
    ("admin", "batches.json", "batches.json"),
])
def test_untrusted_artifacts_rejected_before_joblib(training, monkeypatch, key, filename, message):
    spec, paths, _, _ = training
    directory = {"canonical": paths.root / "Cache/splits", "quality": paths.quality_dir,
                 "admin": paths.cache_dir / "_runs"}[key]
    with (directory / filename).open("ab") as stream:
        stream.write(b"altered")
    monkeypatch.setattr(joblib, "load", _forbidden)
    _reject(spec, message)


@pytest.mark.parametrize("case", ["missing", "hash", "class"])
def test_source_contract(training, case):
    spec, paths, ref, _ = training
    source = paths.root / "Galaxy/Galaxy10_DECals.h5"
    if case == "missing":
        source.unlink()
        _reject(spec, "Unexpected path type")
    elif case == "hash":
        ref["canonical"]["hdf5_sha256"] = "0" * 64
        _reject(_repin(spec, ref), "HDF5 SHA-256")
    else:
        # Preserve the exclusion labels and update the authenticated HDF5 links.
        with h5py.File(source, "r+") as data:
            data["ans"][0] = 10
        digest = integrity.sha256(source)
        ref["canonical"].update(hdf5_sha256=digest, hdf5_size_bytes=source.stat().st_size)
        quality = paths.quality_dir / "dataset_manifest.json"
        manifest = json.loads(quality.read_bytes())
        manifest["canonical_sha256"]["hdf5"] = digest
        integrity.atomic_json(quality, manifest)
        ref["quality_artifacts"]["manifest_sha256"] = integrity.sha256(quality)
        # Fingerprints depend on the HDF5 digest, even for an unchanged split.
        from Source.GalaxyGraphBuilder import create_cache_fingerprint
        import numpy as np

        with np.load(paths.quality_dir / "dataset_splits.npz", allow_pickle=False) as data:
            for name, key in validator.SPLITS.items():
                ref["cache"]["splits"][name]["fingerprint"] = create_cache_fingerprint(
                    data[key + "_indices"], data[key + "_metadata"], 2,
                    ref["cache"]["graph_params"], source_sha256=digest,
                )
        _reject(_repin(spec, ref), "class labels")


@pytest.mark.parametrize("case", ["exclusion", "split", "metadata"])
def test_authenticated_quality_semantics(training, case):
    import numpy as np

    spec, paths, ref, _ = training
    quality = paths.quality_dir / "dataset_manifest.json"
    manifest = json.loads(quality.read_bytes())
    if case == "exclusion":
        manifest["exclusions"][0]["label"] = 9
    else:
        split = paths.quality_dir / "dataset_splits.npz"
        with np.load(split, allow_pickle=False) as data:
            arrays = dict(data)
        if case == "split":
            arrays["train_indices"][0] = arrays["train_indices"][1]
        else:
            arrays["train_metadata"][0, 0] += 5
        np.savez_compressed(split, **arrays)
        digest = integrity.sha256(split)
        manifest["artifact_sha256"]["dataset_splits.npz"] = digest
        ref["quality_artifacts"]["split_sha256"] = digest
    integrity.atomic_json(quality, manifest)
    ref["quality_artifacts"]["manifest_sha256"] = integrity.sha256(quality)
    _reject(_repin(spec, ref), "Exclusion label|duplicate indices|split|metadata")


@pytest.mark.parametrize("case", ["ledger", "fingerprint", "config", "provenance"])
def test_authenticated_cache_semantics(training, case):
    spec, paths, ref, ledger = training
    key = "train/batch_00000.pt"
    if case == "ledger":
        ledger["batches"][key]["record"]["indices"][0] = 4
        write_ledger(paths, ref, ledger)
    elif case == "fingerprint":
        ref["cache"]["splits"]["validation"]["fingerprint"] = "0" * 64
    elif case == "config":
        config = paths.cache_dir / "validation/config.json"
        data = json.loads(config.read_bytes())
        data["batch_size"] = 7
        integrity.atomic_json(config, data)
    else:
        ledger["batches"][key]["origin"]["run_id"] = "a" * 32
        write_ledger(paths, ref, ledger)
    _reject(_repin(spec, ref), "canonical index slice|fingerprint mismatch|validation.config|quality run")


@pytest.mark.parametrize("case", ["missing", "extra", "size", "orphan", "temporary", "hardlink"])
def test_inventory_rejects_bad_entries(training, case):
    spec, paths, _, _ = training
    path = paths.cache_dir / "train/batch_00000.pt"
    if case == "missing":
        path.unlink()
    elif case == "size":
        with path.open("ab") as stream:
            stream.write(b"extra")
    elif case == "hardlink":
        os.link(path, paths.root / "alias.pt")
    else:
        name = {"extra": "batch_00002.pt", "orphan": "orphan", "temporary": "partial.tmp"}[case]
        path.with_name(name).touch()
    _reject(spec, "cache_file_set|batch_inventory|Unexpected filesystem entry")


def test_junction(training):
    spec, paths, _, _ = training
    link = paths.cache_dir / "alias"
    result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(paths.quality_dir)],
                            capture_output=True)
    assert result.returncode == 0, result.stderr
    try:
        _reject(spec, "Unexpected linked path")
    finally:
        link.rmdir()


def test_symlink_reparse_point(training):
    spec, paths, _, _ = training
    link = paths.cache_dir / "alias.pt"
    try:
        link.symlink_to(paths.cache_dir / "train/batch_00000.pt")
    except OSError as error:
        if error.winerror == 1314:
            pytest.skip("Windows symlink creation requires privilege (WinError 1314)")
        raise
    _reject(spec, "Unexpected linked path")


def test_path_alias_and_overlap(training):
    spec, paths, _, _ = training
    _reject(replace(spec, cache_dir=paths.cache_dir / ".." / paths.cache_dir.name), "Unsafe path")
    _reject(replace(spec, cache_dir=paths.quality_dir), "Overlapping artifact directories")
    _reject(replace(spec, cache_dir=paths.root / "Cache/splits"), "Overlapping artifact directories")


def test_lock_conflict_stops_preflight(training, monkeypatch):
    spec, paths, _, _ = training
    lock = paths.cache_dir / "_runs/writer.lock"
    monkeypatch.setattr(DataHandler, "__init__", _forbidden)
    monkeypatch.setattr(validator, "load_references", _forbidden)
    with integrity.reader_lock(lock):
        with pytest.raises(RuntimeError, match="lock unavailable"):
            with open_training_data(spec):
                pytest.fail()


def test_missing_lock_is_not_created(training, monkeypatch):
    spec, paths, _, _ = training
    lock = paths.cache_dir / "_runs/writer.lock"
    lock.unlink()
    monkeypatch.setattr(DataHandler, "__init__", _forbidden)
    _reject(spec, "Unexpected path type")
    assert not lock.exists()


def test_interrupted_hdf5_initialization_releases_handles(training, monkeypatch):
    spec, paths, _, _ = training
    handles = []

    def interrupt(self):
        handles.append((self._h5_file, self._source_stream))
        raise KeyboardInterrupt

    monkeypatch.setattr(DataHandler, "check_source_unchanged", interrupt)
    with pytest.raises(KeyboardInterrupt):
        with open_training_data(spec):
            pytest.fail()
    assert len(handles) == 1
    h5_file, stream = handles[0]
    assert not h5_file.id.valid and stream.closed
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("phase", ["preflight", "borrowed"])
def test_error_closes_handles_and_releases_lock(training, monkeypatch, error_type, phase):
    from scripts import graph_cache_audit as audit

    spec, paths, _, _ = training
    original_init = DataHandler.__init__
    handlers = []

    def record_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        handlers.append(self)

    def interrupt(*args, **kwargs):
        raise error_type("injected")

    monkeypatch.setattr(DataHandler, "__init__", record_init)
    if phase == "preflight":
        monkeypatch.setattr(audit, "inventory", interrupt)
    context = None
    with pytest.raises(error_type, match="injected"):
        with open_training_data(spec) as context:
            assert phase == "borrowed"
            interrupt()
    assert handlers and all(not handler._h5_file.id.valid and handler._source_stream.closed
                            for handler in handlers)
    if context is not None:
        assert not context.active
    with integrity.reader_lock(paths.cache_dir / "_runs/writer.lock"):
        pass
