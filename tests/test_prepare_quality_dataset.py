"""Isolated A1 -> quality_v1 -> public writer tests. No production data."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest

from scripts import prepare_canonical_dataset as a1, prepare_quality_dataset as cli
from scripts.graph_cache_integrity import reader_lock, sha256, writer_lock
from source import DatasetQuality as quality
from source.DataHandler import DataHandler
from source.DatasetSplits import create_stratified_split_indices, load_dataset_splits
from source.MetadataPreprocessing import fit_metadata_preprocessing, save_metadata_preprocessing
from source.QualityArtifacts import load_quality_artifacts
from test_public_quality_graph_cache import git, prepare_project, writer


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("oracle")
    labels = np.tile(np.arange(10), 8)
    partitions = create_stratified_split_indices(labels)
    exclusions = []
    for split, position in (("train", 1), ("train", 9), ("validation", 0), ("test", 4)):
        index = int(partitions[list(cli._SPLITS).index(split)][position])
        exclusions.append(quality.ExclusionRecord(index, split, position, int(labels[index]), (32, 32, 32)))
    prepare_project(root, labels, partitions, exclusions, batch_size=10)
    path = root / a1._SOURCE
    identity = a1._Identity(path.stat().st_size, sha256(path), (56, 12, 12), (48, 48, 3))
    expected = tuple((r.global_index, r.split, r.split_position, r.label) for r in exclusions)
    return root, cli._Expectation(identity, expected, (54, 11, 11))


@pytest.fixture
def case(reference, tmp_path):
    original, expected = reference
    root = tmp_path / "repo"
    shutil.copytree(original, root, ignore=shutil.ignore_patterns("cache"))
    a1._prepare(root, expected.source)
    (root / "cache/keep").write_bytes(b"untouched")
    return root, expected


def inventory(root):
    paths = [root / a1._SOURCE, root / "cache/keep", root / "cache/canonical.lock",
             *(root / a1._OUTPUT / name for name in a1._NAMES)]
    return [(p.stat().st_ino, sha256(p)) for p in paths]


def run(root, *args, expected=None, hook=""):
    if expected is None:
        command = ["-m", "scripts.prepare_quality_dataset"]
    else:
        code = f"""
import os, sys
from scripts import prepare_quality_dataset as cli
from scripts.prepare_quality_dataset import _Expectation
from scripts.prepare_canonical_dataset import _Identity
{hook}
sys.exit(cli._main(sys.argv[1:], {expected!r}))
"""
        command = ["-c", code]
    return subprocess.run([sys.executable, "-B", *command, *args], cwd=root,
                          capture_output=True, timeout=120)


def test_native_cli(case):
    root, expected = case
    before = inventory(root)
    result = run(root, "--help")
    assert result.returncode == 0 and b"constant-rgb-v1" in result.stdout
    for args in ([], ["--exec"], ["--execute", "--force"], ["--execute", "--sha256", expected.source.sha256]):
        assert run(root, *args).returncode == 2
    result = run(root, "--execute")
    assert result.returncode == 1 and b"HDF5 size" in result.stderr and not result.stdout
    assert inventory(root) == before and not (root / cli._OUTPUT).exists()


def test_end_to_end_and_writer(case, reference):
    root, expected = case
    original, _ = reference
    before = inventory(root)
    result = run(root, "--execute", expected=expected)
    assert result.returncode == 0, result.stderr
    assert b"Audited 80/80" in result.stderr
    summary = json.loads(result.stdout)
    assert summary["result"] == "PASS" and summary["dataset"] == "synthetic"
    assert summary["audited_images"] == summary["original_count"] == 80
    assert summary["retained_count"] == 76 and summary["rule"] == "constant-rgb-v1"
    assert summary["creator_revision"] == git(root, "rev-parse", "HEAD")
    assert summary["source"]["sha256"] == expected.source.sha256
    assert summary["original_split_counts"] == dict(train=56, validation=12, test=12)
    assert summary["retained_split_counts"] == dict(train=54, validation=11, test=11)
    assert set(summary["artifacts"]) == {*a1._NAMES, cli._MANIFEST}
    for name, info in summary["artifacts"].items():
        assert info["path"] == (cli._OUTPUT / name).as_posix()
        assert info["sha256"] == sha256(root / info["path"]) == sha256(original / info["path"])
    with DataHandler(root / "galaxy") as handler:
        final, _, manifest = load_quality_artifacts(
            root / cli._OUTPUT, handler, root / a1._OUTPUT, canonical_sha256=summary["canonical_sha256"],
            manifest_sha256=summary["artifacts"][cli._MANIFEST]["sha256"])
    assert manifest["exclusions"] == summary["exclusions"]
    assert all(r["rgb"] == [32, 32, 32] for r in summary["exclusions"])
    assert manifest["creator"]["revision_reference"] == summary["creator_revision"]
    splits = load_dataset_splits(root / a1._OUTPUT / a1._NPZ, dataset_size=80)
    for split, key in cli._SPLITS.items():
        positions = [pos for _, part, pos, _ in expected.exclusions if split == part]
        np.testing.assert_array_equal(final[key + "_indices"], np.delete(splits[key + "_indices"], positions))
    assert inventory(root) == before and not list((root / "cache").glob(".quality-*"))
    shutil.copyfile(original / "cache/plan.json", root / "cache/plan.json")
    assert "verified 10 batches" in writer(root)
    assert inventory(root) == before


def test_scan_and_fit(case, monkeypatch):
    root, expected = case
    seen, fits = [], []
    original = quality.constant_rgb_value
    with DataHandler(root / "galaxy") as handler:
        raw = handler.get_raw_metadata()
        train, _, _ = create_stratified_split_indices(handler.get_labels())

    def observe(image):
        seen.append(image.copy())
        return original(image)

    def fit(values):
        fits.append(values.copy())
        return fit_metadata_preprocessing(values)

    monkeypatch.setattr(quality, "constant_rgb_value", observe)
    monkeypatch.setattr(quality, "fit_metadata_preprocessing", fit)
    result = cli._prepare(root, expected)
    with h5py.File(root / a1._SOURCE, "r") as data:
        np.testing.assert_array_equal(seen[:80], data["images"][:])
    assert len(fits) == 1
    np.testing.assert_array_equal(fits[0], raw[np.delete(train, [1, 9])])
    assert [(r["global_index"], r["split"], r["split_position"], r["label"])
            for r in result["exclusions"]] == list(expected.exclusions)


@pytest.mark.parametrize("bad", ["missing-hdf5", "size", "sha256", "schema", "lock", "pair", "split", "job",
                                  "corrupt-job", "corrupt-split", "wrong-fit", "wrong-order", "audit", "counts"])
def test_reject_inputs(case, bad):
    root, expected = case
    source = root / a1._SOURCE
    split = root / a1._OUTPUT / a1._NPZ
    job = root / a1._OUTPUT / a1._JOB
    if bad == "missing-hdf5":
        source.unlink()
    elif bad == "size":
        expected = replace(expected, source=replace(expected.source, size=1))
    elif bad == "sha256":
        expected = replace(expected, source=replace(expected.source, sha256="0" * 64))
    elif bad == "schema":
        with h5py.File(source, "r+") as data:
            del data["ans"]
        expected = replace(expected, source=replace(expected.source, size=source.stat().st_size, sha256=sha256(source)))
    elif bad == "lock":
        (root / "cache/canonical.lock").unlink()
    elif bad in ("pair", "split", "job"):
        for path in {"pair": (split, job), "split": (split,), "job": (job,)}[bad]:
            path.unlink()
    elif bad == "corrupt-job":
        job.write_bytes(b"not joblib")
    elif bad == "corrupt-split":
        split.write_bytes(b"not npz")
    elif bad == "wrong-fit":
        with DataHandler(root / "galaxy") as handler:
            leaked = fit_metadata_preprocessing(handler.get_raw_metadata())
        job.unlink()
        save_metadata_preprocessing(job, leaked)
    elif bad == "wrong-order":
        values = load_dataset_splits(split)
        for key in ("val_indices", "val_metadata"):
            values[key] = values[key][::-1]
        np.savez_compressed(split, **values)
    elif bad == "audit":
        expected = replace(expected, exclusions=expected.exclusions[1:])
    elif bad == "counts":
        expected = replace(expected, retained=(55, 10, 11))
    protected = {p: sha256(p) for p in (source, split, job, root / "cache/keep") if p.exists()}
    with pytest.raises((ValueError, FileNotFoundError)):
        cli._prepare(root, expected)
    assert not (root / cli._OUTPUT).exists()
    assert all(sha256(p) == digest for p, digest in protected.items())


@pytest.mark.parametrize("partial", [False, True])
def test_existing_destination(case, partial):
    root, expected = case
    target = root / cli._OUTPUT
    if partial:
        target.mkdir()
        (target / a1._NPZ).write_bytes(b"unfinished")
    else:
        cli._prepare(root, expected)
    before = {p: sha256(p) for p in target.iterdir()}
    with pytest.raises(FileExistsError):
        cli._prepare(root, expected)
    assert before == {p: sha256(p) for p in target.iterdir()}


@pytest.mark.parametrize("actor", ["canonical", "quality"])
def test_lock_conflict(case, actor):
    root, expected = case
    before = inventory(root)
    lock = root / "cache/canonical.lock"
    with (writer_lock if actor == "canonical" else reader_lock)(lock):
        result = run(root, "--execute", expected=expected)
        assert result.returncode == 1 and b"lock unavailable" in result.stderr and not result.stdout
        assert not (root / cli._OUTPUT).exists()
    assert inventory(root) == before
    assert cli._prepare(root, expected)["result"] == "PASS"


@pytest.mark.parametrize("change", ["source", "canonical", "replacement", "revision", "stage", "late", "destination"])
def test_changed_during_run(case, monkeypatch, change):
    root, expected = case
    path = root / a1._OUTPUT / a1._NPZ
    target = root / cli._OUTPUT
    audit = cli._audit
    save = cli.artifacts.save_quality_artifacts
    changed = []

    def mutate(*args):
        records = audit(*args)
        if change == "source":
            with (root / a1._SOURCE).open("ab") as stream:
                stream.write(b"changed")
        elif change == "canonical":
            blob = path.read_bytes()
            path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        elif change == "replacement":
            path.rename(path.with_suffix(".old"))
            shutil.copyfile(path.with_suffix(".old"), path)
        elif change == "revision":
            git(root, "commit", "--allow-empty", "-qm", "Different revision")
        changed.append(True)
        return records

    def alter_stage(directory, *args, **kwargs):
        manifest = save(directory, *args, **kwargs)
        if change == "stage":
            (directory / cli._MANIFEST).write_bytes(b"changed")
        if change == "destination":
            target.mkdir()
            (target / "keep").write_bytes(b"foreign")
        return manifest

    def rehash(file):
        digest = sha256(file)
        if change == "late" and file == root / a1._SOURCE:
            for staged in (root / "cache").glob(".quality-*/quality_v1"):
                (staged / a1._NPZ).write_bytes(b"changed")
        return digest

    monkeypatch.setattr(cli.integrity, "sha256", rehash)
    monkeypatch.setattr(cli, "_audit", mutate)
    monkeypatch.setattr(cli.artifacts, "save_quality_artifacts", alter_stage)
    with pytest.raises((RuntimeError, ValueError, FileExistsError)):
        cli._prepare(root, expected)
    assert changed
    if change == "destination":
        assert list(target.iterdir()) == [target / "keep"] and (target / "keep").read_bytes() == b"foreign"
    else:
        assert not target.exists()
    with writer_lock(root / "cache/canonical.lock"):
        pass


@pytest.mark.parametrize("where", ["source", "split", "lock"])
def test_hardlink(case, where):
    root, expected = case
    path = root / {"source": a1._SOURCE, "split": a1._OUTPUT / a1._NPZ, "lock": "cache/canonical.lock"}[where]
    before = inventory(root)
    (root / "alias").hardlink_to(path)
    with pytest.raises(ValueError, match="filesystem entry"):
        cli._prepare(root, expected)
    assert inventory(root) == before and not (root / cli._OUTPUT).exists()


@pytest.mark.parametrize("location", [a1._OUTPUT, cli._OUTPUT])
def test_junction(case, location):
    import _winapi

    root, expected = case
    path = root / location
    foreign = root / "foreign"
    if path.exists():
        path.rename(foreign)
    else:
        foreign.mkdir()
    (foreign / "keep").write_bytes(b"keep")
    _winapi.CreateJunction(str(foreign), str(path))
    try:
        with pytest.raises(ValueError, match="linked path"):
            cli._prepare(root, expected)
        assert (foreign / "keep").read_bytes() == b"keep"
        assert not (foreign / "quality_v1").exists() and not (foreign / cli._MANIFEST).exists()
    finally:
        path.rmdir()


def test_linked_canonical_input(case):
    root, expected = case
    path = root / a1._OUTPUT / a1._JOB
    real = path.with_suffix(".original")
    path.rename(real)
    before = sha256(real)
    try:
        path.symlink_to(real)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation requires privilege (WinError 1314)")
        raise
    with pytest.raises(ValueError, match="linked path"):
        cli._prepare(root, expected)
    assert sha256(real) == before and not (root / cli._OUTPUT).exists()


@pytest.mark.parametrize("action,code,after", [
    ("raise OSError('injected')", 1, False), ("raise KeyboardInterrupt", 130, False),
    ("os._exit(73)", 73, False), ("os._exit(73)", 73, True),
])
def test_publication_interruption(case, action, code, after):
    root, expected = case
    before = inventory(root)
    hook = f"""
rename = cli.Path.rename
def stop(self, dest):
    if dest.name == 'quality_v1':
        if {after}:
            rename(self, dest)
        {action}
    return rename(self, dest)
cli.Path.rename = stop
"""
    result = run(root, "--execute", expected=expected, hook=hook)
    assert result.returncode == code and not result.stdout, result.stderr
    assert before == inventory(root)
    target = root / cli._OUTPUT
    if after:
        pins = {name: sha256(root / a1._OUTPUT / name) for name in a1._NAMES}
        pins["hdf5"] = expected.source.sha256
        with DataHandler(root / "galaxy") as handler:
            _, _, manifest = load_quality_artifacts(target, handler, root / a1._OUTPUT, canonical_sha256=pins,
                                                    manifest_sha256=sha256(target / cli._MANIFEST))
        assert manifest["retained_count"] == 76
        with pytest.raises(FileExistsError):
            cli._prepare(root, expected)
    else:
        assert not target.exists()
        assert cli._prepare(root, expected)["result"] == "PASS"


def test_hard_exit_with_partial_staging(case):
    root, expected = case
    before = inventory(root)
    hook = """
from source import QualityArtifacts
def stop(*args, **kwargs):
    os._exit(74)
QualityArtifacts.save_metadata_preprocessing = stop
"""
    result = run(root, "--execute", expected=expected, hook=hook)
    assert result.returncode == 74 and not result.stdout
    assert inventory(root) == before and not (root / cli._OUTPUT).exists()
    partial, = (root / "cache").glob(".quality-*/quality_v1")
    assert {p.name for p in partial.iterdir()} == {a1._NPZ}
    assert cli._prepare(root, expected)["result"] == "PASS"
    assert (partial / a1._NPZ).is_file()
