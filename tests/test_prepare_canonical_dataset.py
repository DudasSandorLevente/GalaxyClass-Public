"""Canonical CLI checks use only pinned synthetic files under pytest's temporary root."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from scripts import prepare_canonical_dataset as cli
from source.DataHandler import DataHandler
from source.DatasetSplits import create_stratified_split_indices, load_dataset_splits
from source.MetadataPreprocessing import fit_metadata_preprocessing, load_metadata_preprocessing, transform_metadata
from source.QualityArtifacts import load_quality_artifacts, save_quality_artifacts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(root):
    path = root / cli._SOURCE
    return cli._Identity(path.stat().st_size, digest(path), (70, 15, 15), (4, 4, 3))


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / cli._SOURCE
    path.parent.mkdir()
    labels = np.tile(np.arange(10), 10)
    train, val, test = create_stratified_split_indices(labels)
    raw = np.arange(400, dtype=np.float32).reshape(100, 4)
    raw[val] += 10000
    raw[test] -= 20000
    raw[train[0], 1] = np.nan
    with h5py.File(path, "w") as data:
        data["ans"] = labels
        data["images"] = np.zeros((100, 4, 4, 3), dtype=np.uint8)
        for column, name in enumerate(("ra", "dec", "pxscale", "redshift")):
            data[name] = raw[:, column]
    return tmp_path


def run(root, *args, synthetic=False, hook=""):
    command = [sys.executable, "-B"]
    repo = str(Path(__file__).resolve().parents[1])
    if synthetic:
        identity = pin(root)
        code = f"""
import sys, os
sys.path.insert(0, {repo!r})
from scripts import prepare_canonical_dataset as cli
from scripts.prepare_canonical_dataset import _Identity
{hook}
sys.exit(cli._main(sys.argv[1:], {identity!r}))
"""
        command.extend(["-c", code])
    else:
        command.extend(["-m", "scripts.prepare_canonical_dataset"])
    return subprocess.run([*command, *args], cwd=root, env=dict(os.environ, PYTHONPATH=repo),
                          capture_output=True, timeout=90)


def test_native_cli(dataset):
    assert cli._V1.size == 2735267419
    assert cli._V1.sha256 == "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"
    assert cli._V1.image_shape == (256, 256, 3)
    result = run(dataset, "--help")
    assert result.returncode == 0 and b"--execute" in result.stdout and cli._V1.sha256.encode() in result.stdout
    for args in ([], ["--exec"], ["--execute", "--sha256", pin(dataset).sha256]):
        assert run(dataset, *args).returncode == 2
    rejected = run(dataset, "--execute")
    assert rejected.returncode == 1 and b"HDF5 size" in rejected.stderr
    assert not (dataset / "cache").exists()


def test_full_synthetic_population_and_repeatability(tmp_path, monkeypatch):
    from source import MetadataPreprocessing as metadata

    n = 17736
    labels = np.arange(n) % 10
    raw = np.arange(n * 4, dtype=np.float32).reshape(n, 4)
    train, val, test = create_stratified_split_indices(labels)
    assert (len(train), len(val), len(test)) == cli._V1.counts == (12415, 2660, 2661)
    fits = []
    fit = metadata.fit_metadata_preprocessing

    def observe(values):
        np.testing.assert_array_equal(values, raw[train])
        fits.append(len(values))
        return fit(values)

    monkeypatch.setattr(metadata, "fit_metadata_preprocessing", observe)
    outputs = []
    for folder in ("first", "second"):
        root = tmp_path / folder
        path = root / cli._SOURCE
        path.parent.mkdir(parents=True)
        with h5py.File(path, "w") as data:
            data["ans"] = labels
            data.create_dataset("images", (n, 4, 4, 3), dtype="uint8")
            for column, name in enumerate(("ra", "dec", "pxscale", "redshift")):
                data[name] = raw[:, column]
        result = cli._prepare(root, replace(pin(root), counts=cli._V1.counts))
        assert result["dataset"] == "synthetic"
        outputs.append(load_dataset_splits(root / cli._OUTPUT / cli._NPZ, dataset_size=n))
    assert fits == [12415, 12415]
    for key in outputs[0]:
        np.testing.assert_array_equal(outputs[0][key], outputs[1][key])


@pytest.mark.parametrize("existing", [True, False])
def test_success_and_downstream(dataset, existing):
    target = dataset / cli._OUTPUT
    if existing:
        target.mkdir(parents=True)
        (target / "keep").write_bytes(b"untouched")
    identity = pin(dataset)
    result = run(dataset, "--execute", synthetic=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["result"] == "PASS" and report["dataset"] == "synthetic"
    assert report["counts"] == {"train": 70, "validation": 15, "test": 15}
    assert report["source"] == dict(path=cli._SOURCE.as_posix(), size_bytes=identity.size, sha256=identity.sha256)
    assert pin(dataset) == identity
    assert set(report["artifacts"]) == set(cli._NAMES)
    for name in cli._NAMES:
        assert report["artifacts"][name] == dict(path=(cli._OUTPUT / name).as_posix(), sha256=digest(target / name))
    if existing:
        assert (target / "keep").read_bytes() == b"untouched"
    actual = load_dataset_splits(target / cli._NPZ, dataset_size=100)
    prep = load_metadata_preprocessing(target / cli._JOB)
    with DataHandler(dataset / "galaxy") as handler:
        raw = handler.get_raw_metadata()
        partitions = create_stratified_split_indices(handler.get_labels(), random_state=160)
        reference = fit_metadata_preprocessing(raw[partitions[0]])
        np.testing.assert_array_equal(prep["imputer"].statistics_, reference["imputer"].statistics_)
        np.testing.assert_array_equal(prep["scaler"].mean_, reference["scaler"].mean_)
        np.testing.assert_array_equal(prep["scaler"].scale_, reference["scaler"].scale_)
        for key, ids in zip(("train", "val", "test"), partitions, strict=True):
            np.testing.assert_array_equal(actual[key + "_indices"], ids)
            np.testing.assert_array_equal(actual[key + "_metadata"], transform_metadata(raw[ids], reference))
        joined = np.concatenate([actual[k + "_indices"] for k in ("train", "val", "test")])
        np.testing.assert_array_equal(np.sort(joined), np.arange(100))
        pins = {"hdf5": identity.sha256, **{n: digest(target / n) for n in cli._NAMES}}
        quality = dataset / "consumer"
        save_quality_artifacts(quality, handler, target, [], canonical_sha256=pins, creator_revision="a" * 40)
        restored, _, _ = load_quality_artifacts(quality, handler, target, canonical_sha256=pins,
                                                manifest_sha256=digest(quality / "dataset_manifest.json"))
        for key in actual:
            np.testing.assert_array_equal(actual[key], restored[key])


def test_missing(tmp_path):
    failed = run(tmp_path, "--execute")
    assert failed.returncode == 1 and b"failed" in failed.stderr and not failed.stdout
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("bad", ["size", "hash", "structure", "external", "labels", "metadata", "counts"])
def test_invalid_input(dataset, bad):
    path = dataset / cli._SOURCE
    with h5py.File(path, "r+") as data:
        if bad == "structure":
            del data["images"]
        if bad == "external":
            del data["ra"]
            data["ra"] = h5py.ExternalLink("unknown.h5", "/ra")
        if bad == "labels":
            data["ans"][0] = 10
        if bad == "metadata":
            data["dec"][1] = np.inf
    expected = pin(dataset)
    wrong = {"size": dict(size=1), "hash": dict(sha256="0" * 64), "counts": dict(counts=(69, 16, 15))}
    with pytest.raises(ValueError):
        cli._prepare(dataset, replace(expected, **wrong.get(bad, {})))
    assert not (dataset / cli._OUTPUT).exists() and pin(dataset) == expected


@pytest.mark.parametrize("names", [(cli._NPZ,), (cli._JOB,), cli._NAMES])
def test_no_overwrite(dataset, names):
    target = dataset / cli._OUTPUT
    target.mkdir(parents=True)
    for name in names:
        (target / name).write_bytes(b"protected")
    with pytest.raises(FileExistsError):
        cli._prepare(dataset, pin(dataset))
    assert {p.name: p.read_bytes() for p in target.iterdir()} == dict.fromkeys(names, b"protected")


@pytest.mark.parametrize("location", ["cache", "cache/splits", "cache/canonical.lock", "cache/splits/dataset_splits.npz"])
def test_conflict(dataset, location):
    path = dataset / location
    path.parent.mkdir(parents=True, exist_ok=True)
    if location.endswith(".lock"):
        path.mkdir()
    else:
        path.write_bytes(b"protected")
    with pytest.raises((OSError, ValueError)):
        cli._prepare(dataset, pin(dataset))
    assert path.is_dir() if location.endswith(".lock") else path.read_bytes() == b"protected"
    assert not (dataset / cli._OUTPUT / cli._JOB).exists()


def test_parallel_writer(dataset):
    cache = dataset / "cache"
    cache.mkdir()
    with cli.integrity.writer_lock(cache / "canonical.lock"):
        other = run(dataset, "--execute", synthetic=True)
        assert other.returncode == 1 and b"lock unavailable" in other.stderr
        assert not (dataset / cli._OUTPUT).exists()
    assert cli._prepare(dataset, pin(dataset))["result"] == "PASS"


def test_hardlinked_input_rejected(dataset):
    expected = pin(dataset)
    alias = dataset / "alias"
    alias.hardlink_to(dataset / cli._SOURCE)
    with pytest.raises(ValueError, match="filesystem entry"):
        cli._prepare(dataset, expected)
    assert digest(alias) == expected.sha256 and not (dataset / "cache").exists()


@pytest.mark.parametrize("after", [False, True])
def test_kill_at_new_directory_rename(dataset, after):
    hook = f"""
rename = cli.Path.rename
def stop(self, dest):
    if dest.name == 'splits':
        if {after}:
            rename(self, dest)
        os._exit(73)
    return rename(self, dest)
cli.Path.rename = stop
"""
    target = dataset / cli._OUTPUT
    result = run(dataset, "--execute", synthetic=True, hook=hook)
    assert result.returncode == 73 and not result.stdout
    if after:
        assert set(p.name for p in target.iterdir()) == set(cli._NAMES)
        load_dataset_splits(target / cli._NPZ, dataset_size=100)
        load_metadata_preprocessing(target / cli._JOB)
        with pytest.raises(FileExistsError):
            cli._prepare(dataset, pin(dataset))
    else:
        assert not target.exists()
        assert cli._prepare(dataset, pin(dataset))["result"] == "PASS"


@pytest.mark.parametrize("action,code", [("raise OSError('injected')", 1), ("raise KeyboardInterrupt", 130),
                                         ("os._exit(73)", 73)])
def test_stop_between_publications(dataset, action, code):
    target = dataset / cli._OUTPUT
    target.mkdir(parents=True)
    (target / "keep").write_bytes(b"protected")
    hook = f"""
rename = cli.Path.rename
def stop(self, dest):
    if self.name == cli._NPZ and dest.parent.name == 'splits':
        {action}
    return rename(self, dest)
cli.Path.rename = stop
"""
    before = pin(dataset)
    result = run(dataset, "--execute", synthetic=True, hook=hook)
    assert result.returncode == code and not result.stdout, result.stderr
    assert (target / cli._JOB).is_file() and not (target / cli._NPZ).exists()
    assert (target / "keep").read_bytes() == b"protected" and pin(dataset) == before
    with pytest.raises(FileExistsError):
        cli._prepare(dataset, before)


@pytest.mark.parametrize("what", ["stage", "input", "destination"])
def test_change_before_publish(dataset, monkeypatch, what):
    stage = cli._stage
    target = dataset / cli._OUTPUT

    def change(directory, handler, expected):
        hashes = stage(directory, handler, expected)
        if what == "stage":
            (directory / cli._JOB).write_bytes(b"tampered")
        elif what == "input":
            monkeypatch.setattr(handler, "get_source_sha256", lambda: "0" * 64)
        else:
            target.mkdir()
            (target / cli._NPZ).write_bytes(b"other writer")
        return hashes

    monkeypatch.setattr(cli, "_stage", change)
    with pytest.raises((ValueError, FileExistsError)):
        cli._prepare(dataset, pin(dataset))
    assert not (target / cli._JOB).exists()
    if what == "destination":
        assert (target / cli._NPZ).read_bytes() == b"other writer"


@pytest.mark.parametrize("location", ["cache", "cache/splits", "galaxy"])
def test_windows_junction(dataset, location):
    import _winapi

    path = dataset / location
    path.parent.mkdir(parents=True, exist_ok=True)
    protected = dataset / "protected"
    expected = pin(dataset)
    if path.exists():
        path.rename(protected)
    else:
        protected.mkdir()
    (protected / "keep").write_bytes(b"untouched")
    _winapi.CreateJunction(str(protected), str(path))
    try:
        with pytest.raises(ValueError, match="linked path"):
            cli._prepare(dataset, expected)
        assert (protected / "keep").read_bytes() == b"untouched"
        assert not (protected / cli._JOB).exists() and not (protected / "canonical.lock").exists()
    finally:
        path.rmdir()
