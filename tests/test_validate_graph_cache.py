import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from scripts import validate_graph_cache as validator
from test_migrate_graph_cache import migration_project


REFERENCE = Path(__file__).resolve().parents[1] / "references/quality_v1.production.json"


@pytest.fixture
def reference():
    return validator.load_references(REFERENCE)[0]


def test_production_reference(reference):
    assert reference["cache"]["graphs"] == 17733
    assert reference["cache"]["batches"] == 711
    assert reference["quality"]["excluded_indices"] == [12659, 11492, 15422]
    assert validator.load_references(REFERENCE)[1] == hashlib.sha256(REFERENCE.read_bytes()).hexdigest()


@pytest.mark.parametrize(("keys", "value"), [
    (("schema_version",), True), (("schema_version",), 2),
    (("quality", "excluded_indices"), [1, 1]),
    (("quality", "excluded_indices"), [17736]),
    (("canonical", "graphs"), 17737),
    (("cache", "batches"), 712),
    (("cache", "ledger_sha256"), "F" * 64),
    (("cache", "origins", "generated", "commit"), "bad"),
    (("cache", "origins", "migrated", "run_id"), "a" * 31),
    (("cache", "splits", "validation", "batches"), 106),
    (("cache", "graph_params", "blur"), 4),
    (("cache", "graph_params", "top"), 50),
])
def test_bad_reference(reference, keys, value):
    current = reference
    for key in keys[:-1]:
        current = current[key]
    current[keys[-1]] = value
    with pytest.raises(ValueError):
        validator.validate_references(reference)


def test_extra_and_missing_fields(reference):
    with pytest.raises(ValueError, match="Expected reference fields"):
        validator.validate_references({**reference, "extra": 1})
    del reference["cache"]["origins"]
    with pytest.raises(ValueError, match="Expected reference fields"):
        validator.validate_references(reference)


@pytest.mark.parametrize("data", [b'{"x":{"x":1,"x":2}}', b'{"x":NaN}', b'{"x":1e999}',
                                  b'{"x":', b'{"x":"\xff"}'])
def test_strict_json(tmp_path, data):
    path = tmp_path / "input.json"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Invalid UTF-8 JSON") as error:
        integrity.read_verified_json(path, hashlib.sha256(data).hexdigest())
    assert error.value.__cause__ is not None


def test_verified_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "data.json"
    data = b'{"expected":1}'
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError, match="size mismatch"):
        integrity.read_verified_json(path, digest, expected_size=1)
    decode = integrity.decode_json_snapshot

    def replace_before_decode(snapshot, name):
        path.write_bytes(b'{"changed":2}')
        return decode(snapshot, name)

    monkeypatch.setattr(integrity, "decode_json_snapshot", replace_before_decode)
    assert integrity.read_verified_json(path, digest, expected_size=len(data)) == {"expected": 1}


def test_migration_ranges_cover_partial_batch(reference):
    migrated = reference["cache"]["origins"]["migrated"]
    generated = reference["cache"]["origins"]["generated"]
    span = reference["historical"]["migrated_ranges"][0]
    span.update(first_batch=496, last_batch=496)
    migrated.update(graphs=13, batches=1)
    generated.update(graphs=17720, batches=710)
    validator.validate_references(reference)
    span["last_batch"] = 497
    with pytest.raises(ValueError, match="last_batch"):
        validator.validate_references(reference)
    span["last_batch"] = 496
    reference["historical"]["migrated_ranges"].append(dict(span))
    with pytest.raises(ValueError, match="overlap"):
        validator.validate_references(reference)


@pytest.mark.parametrize("argv", [[], ["--physical-inventory", "x"], ["--split", "train"],
                                  ["--physical-inventory", "x", "--physical-inventory-sha256", "bad"]])
def test_cli_argument_errors(argv):
    args = ["--references", "ref.json", *argv] if argv else []
    with pytest.raises(SystemExit) as error:
        validator.parse_arguments(args)
    assert error.value.code == 2


def test_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    (root / "reference.json").touch()
    cache = root / "cache/graphs_v2_quality_v1"
    cache.mkdir(parents=True)
    (root / "cache/splits/quality_v1").mkdir(parents=True)
    args = ["--root", "project", "--references", str(root / "reference.json")]
    report = root / "report.json"
    paths = validator.resolve_paths(validator.parse_arguments([*args, "--report-file", "report.json"]))
    assert paths.root == root and paths.cache_dir == cache and paths.report_file == report
    assert not report.exists()
    for path in ("cache/splits/out.json", "cache/graphs_v2_quality_v1/out.json", "reference.json",
                 "absent/out.json", "cache/../report.json"):
        with pytest.raises(ValueError):
            validator.resolve_paths(validator.parse_arguments([*args, "--report-file", path]))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction")
def test_linked_inputs(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    target = real / "target"
    target.touch()
    hardlink = real / "hardlink"
    os.link(target, hardlink)
    with pytest.raises(ValueError):
        validator.plain_path(tmp_path, target, "file")
    hardlink.unlink()
    junction = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(real)],
                   check=True, capture_output=True)
    try:
        with pytest.raises(ValueError, match="linked"):
            validator.plain_path(tmp_path, junction / "target", "file")
        with pytest.raises(ValueError, match="linked"):
            validator.plain_path(tmp_path, junction / "report.json", None)
    finally:
        junction.rmdir()


def test_symlink(tmp_path):
    real = tmp_path / "real"
    real.touch()
    link = tmp_path / "link"
    try:
        link.symlink_to(real)
    except OSError as error:
        pytest.skip(str(error))
    with pytest.raises(ValueError, match="linked"):
        validator.plain_path(tmp_path, link, "file")
    link.unlink()


def _writer(path):
    code = (
        "import sys; from pathlib import Path; "
        "from scripts.graph_cache_integrity import writer_lock\n"
        "with writer_lock(Path(sys.argv[1])): print('acquired', flush=True); input()\n"
    )
    return subprocess.Popen([sys.executable, "-B", "-c", code, str(path)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows byte-range protocol")
def test_reader_and_writer_processes(tmp_path):
    first, second = tmp_path / "a.lock", tmp_path / "b.lock"
    with pytest.raises(ValueError, match="Unexpected path"):
        with validator.cache_reader_locks([first]):
            pytest.fail()
    assert not first.exists()
    first.touch()
    second.touch()
    original = first.stat()
    with integrity.reader_lock(first):
        with _writer(first) as process:
            _, error = process.communicate(timeout=10)
            assert process.returncode != 0 and "writer lock unavailable" in error
    with _writer(second) as process:
        try:
            assert process.stdout.readline().strip() == "acquired"
            with pytest.raises(RuntimeError, match="reader lock unavailable"):
                with validator.cache_reader_locks([second, first]):
                    pytest.fail()
            with integrity.reader_lock(first):
                pass
        finally:
            process.communicate("\n", timeout=10)
    with pytest.raises(KeyboardInterrupt):
        with validator.cache_reader_locks([first, second]):
            raise KeyboardInterrupt
    with pytest.raises(ValueError, match="audit error"):
        with validator.cache_reader_locks([first, second]):
            raise ValueError("audit error")
    with pytest.raises(ValueError, match="duplicate cache locks"):
        with validator.cache_reader_locks([first, first]):
            pytest.fail()
    with _writer(first) as process:
        output, error = process.communicate("\n", timeout=10)
        assert process.returncode == 0, error
        assert output.strip() == "acquired"
    current = first.stat()
    assert (current.st_ino, current.st_size, current.st_mtime_ns) == (
        original.st_ino, original.st_size, original.st_mtime_ns)
    assert first.read_bytes() == b""


@pytest.fixture
def synthetic_inputs(migration_project, reference):
    from source.DataHandler import DataHandler
    from source.GalaxyGraphBuilder import create_cache_fingerprint
    from source.QualityArtifacts import load_quality_artifacts

    settings, quality, old = migration_project
    canonical = settings.root / "cache/splits"
    target = settings.root / "cache/graphs_v2_quality_v1/_runs"
    target.mkdir(parents=True)
    settings.runs.joinpath("writer.lock").touch()
    target.joinpath("writer.lock").touch()
    for name in ("manifest.json", "batches.json"):
        target.joinpath(name).write_text('{"writer_commit":"fixture"}', encoding="utf-8")
    args = validator.parse_arguments([
        "--root", str(settings.root), "--references", str(REFERENCE),
        "--historical-cache-dir", str(settings.cache),
    ])
    paths = validator.resolve_paths(args)
    canonical_ref = {"hdf5": settings.source_hash, **settings.artifact_hashes}
    with DataHandler(settings.root / "galaxy") as handler:
        arrays, _, _ = load_quality_artifacts(quality, handler, canonical, canonical_sha256=canonical_ref,
                                               manifest_sha256=old.quality_manifest)
    reference["canonical"].update(
        graphs=8, hdf5_size_bytes=(settings.root / "galaxy/Galaxy10_DECals.h5").stat().st_size,
        hdf5_sha256=settings.source_hash, split_sha256=settings.artifact_hashes["dataset_splits.npz"],
        preprocessing_sha256=settings.artifact_hashes["metadata_preprocessing.joblib"],
    )
    reference["quality"]["excluded_indices"] = [2, 1]
    reference["quality_artifacts"].update(
        manifest_sha256=old.quality_manifest, split_sha256=integrity.sha256(quality / "dataset_splits.npz"),
        preprocessing_sha256=integrity.sha256(quality / "metadata_preprocessing.joblib"),
    )
    cache = reference["cache"]
    cache.update(graphs=6, batches=4, batch_size=2, manifest_sha256=integrity.sha256(target / "manifest.json"),
                 ledger_sha256=integrity.sha256(target / "batches.json"))
    for name, prefix in validator.SPLITS.items():
        indices, metadata = arrays[prefix + "_indices"], arrays[prefix + "_metadata"]
        cache["splits"][name].update(
            graphs=len(indices), batches=(len(indices) + 1) // 2, fingerprint=create_cache_fingerprint(
                indices, metadata, 2, cache["graph_params"], source_sha256=settings.source_hash),
        )
    cache["origins"]["migrated"].update(graphs=2, batches=1)
    cache["origins"]["generated"].update(graphs=4, batches=3)
    reference["historical"].update(
        commit=migration.HISTORICAL_REVISION,
        manifest_sha256=old.historical_manifest, ledger_sha256=old.historical_ledger,
    )
    reference["historical"]["migrated_ranges"][0]["last_batch"] = 0
    return paths, reference


def test_authenticated_inputs_and_cli(synthetic_inputs, monkeypatch, capsys):
    paths, reference = synthetic_inputs
    validator.validate_references(reference)
    with validator.checked_inputs(paths, reference) as inputs:
        assert inputs["active"]["train"][0].tolist() == [0, 7, 3]
        assert inputs["cache"]["manifest"]["writer_commit"] == "fixture"
        assert inputs["configs"]["test"]["fingerprint"] == reference["cache"]["splits"]["test"]["fingerprint"]
    reference["cache"]["splits"]["test"]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint mismatch: test"):
        with validator.checked_inputs(paths, reference):
            pytest.fail()
    monkeypatch.setattr(validator, "load_references", lambda path: (reference, "digest"))
    report = paths.root / "report.json"
    reference["cache"]["splits"]["test"]["fingerprint"] = inputs["configs"]["test"]["fingerprint"]
    assert validator.main(["--root", str(paths.root), "--references", str(REFERENCE),
                           "--report-file", str(report)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["full_cache_accepted"] is False
    assert result["exit_code"] == 1
    assert json.loads(report.read_bytes()) == result


@pytest.mark.parametrize(("section", "key", "message"), [
    ("canonical", "preprocessing_sha256", "metadata_preprocessing.joblib"),
    ("quality_artifacts", "split_sha256", "differs|differ"),
    ("quality_artifacts", "manifest_sha256", "dataset_manifest.json"),
    ("cache", "manifest_sha256", "manifest.json"),
    ("cache", "ledger_sha256", "batches.json"),
    ("historical", "ledger_sha256", "batches.json"),
])
def test_hash_rejection_before_deserialization(synthetic_inputs, monkeypatch, section, key, message):
    import joblib

    paths, reference = synthetic_inputs
    reference[section][key] = "0" * 64
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match=message):
        with validator.checked_inputs(paths, reference):
            pytest.fail()


@pytest.mark.parametrize("filename", ["dataset_splits.npz", "metadata_preprocessing.joblib"])
def test_quality_payload_tampering(synthetic_inputs, monkeypatch, filename):
    import joblib

    paths, reference = synthetic_inputs
    with (paths.quality_dir / filename).open("ab") as stream:
        stream.write(b"altered")
    monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match=filename):
        with validator.checked_inputs(paths, reference):
            pytest.fail()
