"""Synthetic-only public quality writer, crash recovery and independent reader controls."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest

from scripts import build_graph_cache as build
from scripts import graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator
from source.DataHandler import DataHandler
from source.DatasetQuality import ExclusionRecord
from source.DatasetSplits import save_dataset_splits
from source.GalaxyGraphBuilder import create_cache_fingerprint
from source.MetadataPreprocessing import fit_metadata_preprocessing, save_metadata_preprocessing, transform_metadata
from source.QualityArtifacts import load_quality_artifacts, save_quality_artifacts
from source.TrainingData import TrainingDataSpec, open_training_data, make_training_dataset


CACHE = validator.PUBLIC_CACHE
RUNS = CACHE / "_runs"
LEDGER = RUNS / "batches.json"
MANIFEST = RUNS / "manifest.json"
FIRST = CACHE / "train/batch_00000.pt"


def git(root, *args):
    return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.git/no-hooks",
                                    *args], cwd=root).decode().strip()


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("public")
    return prepare_project(root, np.arange(8), ([0, 7, 2, 3], [1, 4], [6, 5]), [
        ExclusionRecord(2, "train", 2, 2, (32, 32, 32)),
        ExclusionRecord(1, "validation", 0, 1, (32, 32, 32))], batch_size=2)


def prepare_project(root, labels, partitions, exclusions, *, batch_size):
    repo = Path(__file__).resolve().parents[1]
    for folder in ("scripts", "source"):
        (root / folder).mkdir()
        for path in (repo / folder).glob("*.py"):
            shutil.copyfile(path, root / folder / path.name)
    shutil.copyfile(repo / ".gitignore", root / ".gitignore")
    requirements = [path.name for path in repo.glob("requirements*.txt")]
    for name in requirements:
        shutil.copyfile(repo / name, root / name)
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")
    git(root, "add", "source", "scripts", ".gitignore", *requirements)
    git(root, "commit", "-qm", "Synthetic public checkout")
    head = git(root, "rev-parse", "HEAD")
    assert git(root, "rev-list", "--count", "HEAD") == "1"
    assert not git(root, "remote") and not (root / ".git/objects/info/alternates").exists()
    source = root / "galaxy/Galaxy10_DECals.h5"
    source.parent.mkdir()
    count = len(labels)
    raw = np.arange(count * 4, dtype=np.float32).reshape(count, 4)
    images = np.random.default_rng(160).integers(90, 256, (count, 48, 48, 3), dtype=np.uint8)
    excluded = [record.global_index for record in exclusions]
    images[excluded] = 32
    with h5py.File(source, "w") as file:
        file["images"], file["ans"] = images, labels
        for column, field in enumerate(("ra", "dec", "pxscale", "redshift")):
            file[field] = raw[:, column]
    canonical = root / "cache/splits"
    canonical.mkdir(parents=True)
    quality = canonical / "quality_v1"
    pre = fit_metadata_preprocessing(raw[partitions[0]])
    splits = {}
    for name, ids in zip(("train", "val", "test"), partitions, strict=True):
        splits[name + "_indices"] = np.array(ids, dtype=np.int64)
        splits[name + "_metadata"] = transform_metadata(raw[ids], pre)
    save_dataset_splits(canonical / "dataset_splits.npz", splits, dataset_size=count)
    save_metadata_preprocessing(canonical / "metadata_preprocessing.joblib", pre)
    digest = integrity.sha256(source)
    pins = dict(hdf5=digest, **{p.name: integrity.sha256(p) for p in canonical.iterdir()})
    with DataHandler(source.parent) as handler:
        save_quality_artifacts(quality, handler, canonical, exclusions, canonical_sha256=pins,
                               creator_revision=head)
        quality_digest = integrity.sha256(quality / "dataset_manifest.json")
        final, _, _ = load_quality_artifacts(quality, handler, canonical, canonical_sha256=pins,
                                             manifest_sha256=quality_digest)
    params = dict(build.GRAPH_PARAMS, neuron_count=8)
    expected = {}
    for split, prefix in build.SPLITS.items():
        ids, rows = final[prefix + "_indices"], final[prefix + "_metadata"]
        expected[split] = dict(graphs=len(ids), batches=(len(ids) + batch_size - 1) // batch_size,
                               fingerprint=create_cache_fingerprint(ids, rows, batch_size, params, source_sha256=digest))
    plan = dict(schema_version=2, profile=validator.PUBLIC_PROFILE, git_commit=head, reference_id="synthetic",
                quality=dict(dataset_version="quality_v1", rule_version="constant-rgb-v1", excluded_indices=excluded),
                canonical=dict(graphs=count, hdf5_size_bytes=source.stat().st_size, hdf5_sha256=digest,
                               split_sha256=pins["dataset_splits.npz"], preprocessing_sha256=pins["metadata_preprocessing.joblib"]),
                quality_artifacts=dict(manifest_sha256=quality_digest,
                                       split_sha256=integrity.sha256(quality / "dataset_splits.npz"),
                                       preprocessing_sha256=integrity.sha256(quality / "metadata_preprocessing.joblib")),
                cache=dict(graphs=count - len(excluded), batches=sum(v["batches"] for v in expected.values()),
                           batch_size=batch_size, graph_params=params, splits=expected))
    integrity.atomic_json(root / "cache/plan.json", plan)
    return root


def cli(root, *args, expected=0):
    result = subprocess.run([sys.executable, "-B", *args], cwd=root, capture_output=True, timeout=180)
    output = (result.stdout + result.stderr).decode(errors="replace")
    assert result.returncode == expected, output
    return output


def writer(root, pin=None, *, command=("-m", "scripts.build_quality_graph_cache"), expected=0):
    plan = root / "cache/plan.json"
    return cli(root, *command, "--plan", str(plan), "--plan-sha256", integrity.sha256(plan),
               "--execute", *(("--resume", pin) if pin else ()), expected=expected)


def approve_synthetic(root, output):
    # Independent test-side file scan, expected order and externally observed run IDs.
    plan = integrity.read_record(root / "cache/plan.json")
    ledger = integrity.read_record(root / LEDGER)
    assert ledger["pending"] is None
    assert integrity.sha256(root / LEDGER) == re.findall(r"^ledger-sha256=(\w+)", output, re.M)[-1]
    actual = sorted((root / CACHE).glob("*/*.pt"))
    assert len(actual) == len(ledger["batches"]) == 4
    indices = {"train": [], "validation": [], "test": []}
    for path in actual:
        entry = ledger["batches"][path.relative_to(root / CACHE).as_posix()]
        assert entry["origin"]["kind"] == "generated"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["record"]["sha256"]
        assert path.stat().st_size == entry["record"]["size"]
        indices[path.parent.name].extend(entry["record"]["indices"])
    assert indices == {"train": [0, 7, 3], "validation": [4], "test": [6, 5]}
    manifest = integrity.read_record(root / MANIFEST)
    assert manifest["plan"] == plan and manifest["clean"] is True
    assert manifest["writer"]["git_commit"] == git(root, "rev-parse", "HEAD")
    assert manifest["writer"]["source_files"] == build.source_hashes(build.Settings(root))
    assert "historical" not in manifest
    plan["cache"].update(manifest_sha256=integrity.sha256(root / MANIFEST),
                         ledger_sha256=integrity.sha256(root / LEDGER),
                         run_ids=sorted(set(re.findall(r"run=([a-f0-9]{32})", output))))
    integrity.atomic_json(root / "cache/reference.json", plan)


@pytest.fixture(scope="module")
def built(project, tmp_path_factory):
    root = shutil.copytree(project, tmp_path_factory.mktemp("built") / "repo")
    approve_synthetic(root, writer(root))
    return root


def spec(root):
    ref = root / "cache/reference.json"
    return TrainingDataSpec(root, ref, integrity.sha256(ref), cache_dir=CACHE, full_batch_hash=True)


def test_public_cli_and_training_access(built):
    data = spec(built)
    args = ("-m", "scripts.validate_graph_cache", "--references", str(data.references), "--cache-dir", str(CACHE))
    assert "independent reference" in cli(built, *args, expected=1)
    report = json.loads(cli(built, *args, "--reference-sha256", data.reference_sha256))
    assert report["full_cache_accepted"] and report["checks"]["consumer_integration"] == "PASS"
    assert report["checks"]["historical_comparison"] == "NOT_REQUESTED"
    assert report["provenance"]["profile"] == validator.PUBLIC_PROFILE
    assert "train_migrated" not in report["splits"]
    assert report["splits"]["total"]["graphs"] == 6
    assert report["splits"]["total"]["batches"] == 4
    with open_training_data(data) as context:
        for split, labels in (("train", [0, 7, 3]), ("validation", [4])):
            dataset = make_training_dataset(context, split)
            assert [dataset[i].y.item() for i in range(len(dataset))] == labels
            dataset[0].x.zero_()
            assert dataset[0].x.any()
        with pytest.raises(ValueError):
            make_training_dataset(context, "test")


# Stop the child without unwinding context managers, immediately around real publications.
_CRASH = """
import os, sys
from scripts import build_quality_graph_cache as writer
stage = sys.argv.pop(1)
publish = writer.generation._publish_new
def interrupt(path, data):
    second = path.as_posix().endswith('train/batch_00001.pt')
    if second and stage == 'before':
        os._exit(73)
    publish(path, data)
    if (second and stage == 'after') or (path.name == 'manifest.json' and stage == 'manifest'):
        os._exit(73)
writer.generation._publish_new = interrupt
writer.main()
"""


@pytest.mark.parametrize("stage", ["manifest", "before", "after"])
def test_crash_and_explicit_recovery(project, tmp_path, stage):
    root = shutil.copytree(project, tmp_path / "repo")
    stopped = writer(root, command=("-c", _CRASH, stage), expected=73)
    pin = re.findall(r"^ledger-sha256=(\w+)", stopped, re.M)[-1]
    state = integrity.read_verified_json(root / LEDGER, pin)
    assert (state["pending"] is None) == (stage == "manifest")
    assert len(state["batches"]) == (0 if stage == "manifest" else 1)
    assert (root / CACHE / "train/batch_00001.pt").exists() == (stage == "after")
    preserved = {path: (integrity.file_signature(path.stat()), integrity.sha256(path))
                 for path in (root / CACHE).glob("*/*.pt")}
    assert "explicit --resume" in writer(root, expected=1)
    if stage == "after":
        damaged = shutil.copytree(root, tmp_path / "damaged")
        pending = damaged / CACHE / "train/batch_00001.pt"
        original = pending.read_bytes()
        pending.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        assert "SHA-256 mismatch" in writer(damaged, pin, expected=1)
        assert integrity.sha256(damaged / LEDGER) == pin
    output = writer(root, pin)
    assert preserved == {path: (integrity.file_signature(path.stat()), integrity.sha256(path)) for path in preserved}
    approve_synthetic(root, stopped + output)
    with open_training_data(spec(root)) as context:
        assert len(context.batch_records) == 4


@pytest.fixture
def isolated(built, tmp_path):
    return shutil.copytree(built, tmp_path / "repo")


@pytest.mark.parametrize("change", ["manifest", "ledger", "payload", "missing", "config", "reference",
                                     "origin", "index", "writer", "profile", "unknown", "mixed", "runs"])
def test_reject_tampering(isolated, change):
    root = isolated
    data = spec(root)
    ref = integrity.read_record(data.references)
    if change in ("manifest", "ledger", "payload", "reference"):
        path = {"manifest": root / MANIFEST, "ledger": root / LEDGER,
                "payload": root / FIRST, "reference": data.references}[change]
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "missing":
        (root / FIRST).rename(root / "cache/moved.pt")
    elif change == "config":
        integrity.atomic_json(root / CACHE / "train/config.json", {})
    else:
        # Even with a separately pinned test reference, reject invalid internal semantics.
        if change in ("origin", "index", "writer"):
            ledger = integrity.read_record(root / LEDGER)
            entry = ledger["batches"]["train/batch_00000.pt"]
            if change == "origin":
                entry["origin"]["kind"] = "migrated"
            elif change == "index":
                entry["record"]["indices"].reverse()
            else:
                manifest = integrity.read_record(root / MANIFEST)
                manifest["writer"]["source_files"]["source/GraphCache.py"] = "0" * 64
                integrity.atomic_json(root / MANIFEST, manifest)
                ledger["manifest_sha256"] = ref["cache"]["manifest_sha256"] = integrity.sha256(root / MANIFEST)
            integrity.atomic_json(root / LEDGER, ledger)
            ref["cache"]["ledger_sha256"] = integrity.sha256(root / LEDGER)
        elif change == "profile":
            ref["profile"] = "unknown"
        elif change == "unknown":
            ref["schema_version"] = 42
        elif change == "mixed":
            ref["historical"] = {}
        else:
            ref["cache"]["run_ids"] = ["0" * 32]
        integrity.atomic_json(data.references, ref)
        data = spec(root)
    with pytest.raises(ValueError):
        with open_training_data(data):
            pytest.fail("accepted tampered inputs")


def test_no_self_authentication(isolated):
    data = spec(isolated)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validator.load_references(data.references, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="independent reference"):
        validator.load_references(data.references)
    for path in (isolated / LEDGER, isolated / MANIFEST, isolated / "cache/plan.json"):
        with pytest.raises(ValueError):
            validator.load_references(path, expected_sha256=integrity.sha256(path))
    paths = validator.resolve_paths(validator.parse_arguments([
        "--root", str(isolated), "--cache-dir", str(CACHE), "--references", str(data.references)]))
    with pytest.raises(ValueError, match="independent reference"):
        with validator.checked_inputs(paths, integrity.read_record(data.references)):
            pytest.fail()
    with open_training_data(data) as context:
        dataset = make_training_dataset(context, "train")
        path = isolated / FIRST
        path.write_bytes(path.read_bytes() + b"!")
        with pytest.raises(ValueError):
            dataset[0]


@pytest.mark.parametrize("change", ["head", "dirty", "artifact", "config", "pin", "batch", "manifest"])
def test_resume_binding(isolated, change):
    root = isolated
    pin = integrity.read_record(spec(root).references)["cache"]["ledger_sha256"]
    if change == "head":
        git(root, "commit", "--allow-empty", "-qm", "Different HEAD")
    elif change == "dirty":
        path = root / "scripts/build_graph_cache.py"
        path.write_bytes(path.read_bytes() + b"\n# changed\n")
    elif change == "artifact":
        path = root / "cache/splits/quality_v1/dataset_splits.npz"
        path.write_bytes(path.read_bytes() + b"!")
    elif change == "config":
        integrity.atomic_json(root / CACHE / "validation/config.json", {})
    elif change == "pin":
        pin = "f" * 64
    elif change == "batch":
        (root / FIRST).write_bytes(b"corrupted")
    else:
        integrity.atomic_json(root / MANIFEST, {})
    before = integrity.sha256(root / LEDGER)
    result = writer(root, pin, expected=1)
    assert {"head": "HEAD differs", "dirty": "Dirty writer", "artifact": "SHA-256",
            "config": "Configuration changed", "pin": "untrusted SHA-256",
            "batch": "size mismatch", "manifest": "manifest changed"}[change] in result
    assert integrity.sha256(root / LEDGER) == before


def test_conflicting_process_locks(built):
    data = spec(built)
    pin = integrity.read_record(data.references)["cache"]["ledger_sha256"]
    with open_training_data(data):
        assert "writer lock unavailable" in writer(built, pin, expected=1)
    with integrity.writer_lock(built / RUNS / "writer.lock"):
        result = cli(built, "-m", "scripts.validate_graph_cache", "--cache-dir", str(CACHE),
                     "--references", str(data.references), "--reference-sha256", data.reference_sha256, expected=1)
        assert "reader lock unavailable" in result


def test_public_reference_cannot_be_embedded_or_request_history(isolated):
    data = spec(isolated)
    embedded = isolated / CACHE / "reference.json"
    shutil.copyfile(data.references, embedded)
    bad = TrainingDataSpec(isolated, embedded, data.reference_sha256, cache_dir=CACHE)
    with pytest.raises(ValueError, match="embedded reference"):
        with open_training_data(bad):
            pytest.fail()
    legacy = Path(__file__).resolve().parents[1] / "references/quality_v1.production.json"
    with pytest.raises(ValueError, match="Legacy reference"):
        with open_training_data(TrainingDataSpec(isolated, legacy, integrity.sha256(legacy), cache_dir=CACHE)):
            pytest.fail()


def test_graph_invariants_even_with_new_byte_pins(isolated):
    import torch

    data = spec(isolated)
    path = isolated / FIRST
    graphs = torch.load(path, weights_only=False)
    graphs[0].x[0, 2] = 2.0
    torch.save(graphs, path)
    ledger = integrity.read_record(isolated / LEDGER)
    ledger["batches"]["train/batch_00000.pt"]["record"].update(
        size=path.stat().st_size, sha256=integrity.sha256(path))
    integrity.atomic_json(isolated / LEDGER, ledger)
    ref = integrity.read_record(data.references)
    ref["cache"]["ledger_sha256"] = integrity.sha256(isolated / LEDGER)
    integrity.atomic_json(data.references, ref)
    with open_training_data(spec(isolated)) as context:
        with pytest.raises(ValueError, match="density_range"):
            make_training_dataset(context, "train")[0]


def test_writer_plan_pin_and_isolation(project, tmp_path):
    root = shutil.copytree(project, tmp_path / "repo")
    args = ("-m", "scripts.build_quality_graph_cache", "--plan", "cache/plan.json", "--execute")
    assert "SHA-256 mismatch" in cli(root, *args, "--plan-sha256", "0" * 64, expected=1)
    assert not (root / CACHE).exists()
    (root / CACHE).mkdir()
    sentinel = root / CACHE / "unrelated"
    sentinel.write_bytes(b"untouched")
    assert "Nonempty" in writer(root, expected=1)
    assert sentinel.read_bytes() == b"untouched" and not (root / RUNS).exists()
