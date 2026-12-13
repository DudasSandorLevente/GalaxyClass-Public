"""Synthetic checkout only. Exercise the real public writer against an externally pinned plan."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import prepare_public_quality_plan as cli
from scripts import graph_cache_integrity as integrity, validate_graph_cache as validator
from test_prepare_quality_dataset import case, reference, inventory
from test_public_quality_graph_cache import git, cli as command, CACHE, LEDGER, MANIFEST


OUTPUT = Path("cache/plan.json")
ARGS = ["--execute", "--output", str(OUTPUT), "--reference-id", "synthetic"]
ACTIVE = cli.quality._OUTPUT
META = ACTIVE / cli.quality._MANIFEST


@pytest.fixture
def ready(case, monkeypatch):
    root, expected = case
    cli.quality._prepare(root, expected)
    monkeypatch.chdir(root)
    return root, expected


def protected(root):
    return inventory(root), {p.name: (p.stat().st_ino, integrity.sha256(p)) for p in (root / ACTIVE).iterdir()}


def run(root, expected, *args, hook=""):
    code = f"""
import os, sys
from scripts import prepare_public_quality_plan as cli
from scripts.prepare_quality_dataset import _Expectation
from scripts.prepare_canonical_dataset import _Identity
{hook}
sys.exit(cli._main(sys.argv[1:], {expected!r}))
"""
    return subprocess.run([sys.executable, "-B", "-c", code, *ARGS, *args], cwd=root,
                          capture_output=True, timeout=180)


def test_writer(ready, reference):
    root, expected = ready
    before = protected(root)
    created = git(root, "rev-parse", "HEAD")
    git(root, "commit", "--allow-empty", "-qm", "Later checkout")
    result = run(root, expected, "--neuron-count", "8", "--batch-size", "10")
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["human_approval_required"] is True and summary["result"] == "PASS"
    assert summary["creator_revision"] == created != summary["git_commit"]
    assert summary["git_commit"] == git(root, "rev-parse", "HEAD")
    assert summary["plan"]["size_bytes"] == OUTPUT.stat().st_size
    assert summary["plan"]["path"] == OUTPUT.as_posix()
    assert not CACHE.exists() and not list(Path("cache").glob(".plan-*"))
    payload = OUTPUT.read_bytes()
    pin = integrity.sha256(OUTPUT)
    assert summary["plan"]["sha256"] == pin
    plan = integrity.read_verified_json(OUTPUT, pin)
    validator.validate_references(plan, plan=True)
    oracle = integrity.read_record(reference[0] / OUTPUT)
    assert plan == dict(oracle, git_commit=summary["git_commit"])
    assert plan["cache"]["batches"] == 10 and plan["cache"]["graphs"] == 76

    def writer(digest, code):
        return command(root, "-m", "scripts.build_quality_graph_cache", "--plan", str(OUTPUT),
                       "--plan-sha256", digest, "--execute", expected=code)

    assert "SHA-256" in writer("0" * 64, 1)
    OUTPUT.write_bytes(payload + b" ")
    assert "SHA-256" in writer(pin, 1)
    assert not CACHE.exists()
    OUTPUT.write_bytes(payload)
    assert "verified 10 batches" in writer(pin, 0)
    manifest, ledger = map(integrity.read_record, (MANIFEST, LEDGER))
    assert manifest["plan"] == plan and ledger["manifest_sha256"] == integrity.sha256(MANIFEST)
    assert ledger["pending"] is None and len(ledger["batches"]) == 10
    for part, values in plan["cache"]["splits"].items():
        records = [v["record"] for k, v in ledger["batches"].items() if k.startswith(part + "/")]
        assert len(records) == values["batches"]
        assert sum(r["graph_count"] for r in records) == values["graphs"]
        assert all(r["fingerprint"] == values["fingerprint"] for r in records)
    assert protected(root) == before


def test_defaults_and_repeatability(ready, capsys):
    root, expected = ready
    before = protected(root)
    assert cli._main(ARGS, expected) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["cache"]["graph_params"] == cli.build.GRAPH_PARAMS
    assert summary["cache"]["batch_size"] == 25
    assert summary["cache"]["batches"] == 5
    assert cli._main([*ARGS, "--output", "cache/plan-second.json"], expected) == 0
    assert OUTPUT.read_bytes() == Path("cache/plan-second.json").read_bytes()
    assert cli._main(ARGS, expected) == 1
    assert OUTPUT.read_bytes() == Path("cache/plan-second.json").read_bytes()
    assert before == protected(root) and not CACHE.exists()


def test_cli(ready):
    root, _ = ready
    before = protected(root)
    native = ("-m", "scripts.prepare_public_quality_plan")
    assert "--reference-id" in command(root, *native, "--help")
    for args in (ARGS[1:], [*ARGS, "--force"], [*ARGS, "--batch-size", "abc"]):
        assert "usage:" in command(root, *native, *args, expected=2)
    assert "HDF5 size" in command(root, *native, *ARGS, expected=1)
    assert protected(root) == before and not OUTPUT.exists()


@pytest.mark.parametrize("flag,value", [
    ("--reference-id", " "), ("--batch-size", "0"), ("--blur", "2"), ("--bottom", "-1"),
    ("--top", "50"), ("--neuron-count", "1"), ("--window-half-size", "0"), ("--density-window", "-1"),
])
def test_config(ready, flag, value):
    root, expected = ready
    before = protected(root)
    assert cli._main([*ARGS, flag, value], expected) == 1
    assert not OUTPUT.exists() and protected(root) == before


@pytest.mark.parametrize("path", [CACHE / "plan.json", cli.canonical._SOURCE, META, "cache/splits/plan.json",
                                  "references/quality_v1.production.json", "scripts/public_quality.py",
                                  "cache/../plan.json", "cache/plan.json:stream", "cache/plan.json."])
def test_path_policy(path):
    with pytest.raises(ValueError):
        cli._destination(Path.cwd(), Path(path))


@pytest.mark.parametrize("damage", ["missing", "hdf5", "canonical", "quality", "manifest", "hash", "job",
                                    "canonical-job", "population", "exclusion", "creator", "hardlink"])
def test_untrusted(ready, damage, monkeypatch):
    import joblib

    root, expected = ready
    source = cli.canonical._SOURCE
    job = ACTIVE / cli.canonical._JOB
    manifest = integrity.read_record(META)
    if damage == "missing":
        source.unlink()
    elif damage == "hdf5":
        source.write_bytes(bytes(source.stat().st_size))
    elif damage == "canonical":
        (ACTIVE.parent / cli.canonical._NPZ).unlink()
    elif damage == "quality":
        job.unlink()
    elif damage == "manifest":
        META.write_bytes(b"{")
    elif damage == "hardlink":
        Path("cache/alias").hardlink_to(job)
    else:
        if damage == "hash":
            manifest["artifact_sha256"][cli.canonical._NPZ] = "0" * 64
        elif damage in ("job", "canonical-job"):
            if damage == "canonical-job":
                job = ACTIVE.parent / job.name
            job.write_bytes(b"unknown joblib")
            key = "canonical_sha256" if damage == "canonical-job" else "artifact_sha256"
            manifest[key][job.name] = integrity.sha256(job)
        elif damage == "population":
            manifest["retained_count"] += 1
        elif damage == "exclusion":
            manifest["exclusions"][0]["label"] += 1
        elif damage == "creator":
            manifest["creator"]["source_sha256"]["DataHandler.py"] = "0" * 64
        META.write_bytes(cli.artifacts._json_bytes(manifest))

    load = joblib.load

    def safe(stream, *args, **kwargs):
        if stream.getvalue() == b"unknown joblib":
            pytest.fail("Untrusted joblib reached the loader")
        return load(stream, *args, **kwargs)

    monkeypatch.setattr(joblib, "load", safe)
    paths = [source, *ACTIVE.parent.glob("*.*"), *ACTIVE.iterdir()]
    before = {p: p.read_bytes() for p in paths if p.is_file()}
    assert cli._main(ARGS, expected) == 1
    assert not OUTPUT.exists() and all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize("change", ["head", "source", "canonical", "quality", "hdf5", "replace", "race"])
def test_change(ready, change, monkeypatch):
    root, expected = ready
    publish = cli._publish
    reached = []

    def modify(*args):
        reached.append(True)
        if change == "head":
            git(root, "commit", "--allow-empty", "-qm", "Concurrent commit")
        elif change == "source":
            Path("scripts/public_quality.py").write_bytes(b"# changed")
        elif change == "replace":
            META.rename(META.with_suffix(".old"))
            META.write_bytes(META.with_suffix(".old").read_bytes())
        elif change == "race":
            OUTPUT.write_bytes(b"foreign")
        else:
            path = {"canonical": ACTIVE.parent / cli.canonical._JOB, "quality": META,
                    "hdf5": cli.canonical._SOURCE}[change]
            with path.open("ab") as stream:
                stream.write(b"changed")
        return publish(*args)

    monkeypatch.setattr(cli, "_publish", modify)
    assert cli._main(ARGS, expected) == 1 and reached
    if change == "race":
        assert OUTPUT.read_bytes() == b"foreign"
    else:
        assert not OUTPUT.exists()


@pytest.mark.parametrize("lock", [integrity.reader_lock, integrity.writer_lock])
def test_active_writer(ready, lock):
    root, expected = ready
    before = protected(root)
    with lock(root / "cache/canonical.lock"):
        result = run(root, expected)
        assert result.returncode == 1 and b"lock unavailable" in result.stderr and not result.stdout
    assert before == protected(root) and not OUTPUT.exists()


@pytest.mark.parametrize("action,code,after", [
    ("raise OSError('injected')", 1, False), ("raise KeyboardInterrupt", 130, False),
    ("os._exit(73)", 73, False), ("os._exit(74)", 74, True),
])
def test_interrupted(ready, action, code, after):
    root, expected = ready
    before = protected(root)
    result = run(root, expected, hook=f"""
rename = cli.Path.rename
def stop(self, target):
    if self.name == "pending.tmp":
        if {after}:
            rename(self, target)
        {action}
    return rename(self, target)
cli.Path.rename = stop
""")
    assert result.returncode == code and not result.stdout, result.stderr
    assert protected(root) == before
    if after:
        validator.validate_references(integrity.read_record(OUTPUT), plan=True)
        assert cli._main(ARGS, expected) == 1
    else:
        assert not OUTPUT.exists()
        assert cli._main(ARGS, expected) == 0


@pytest.mark.parametrize("kind", ["junction", "symlink", "hardlink"])
def test_output_links(ready, kind):
    import _winapi

    root, expected = ready
    before = protected(root)
    if kind == "junction":
        _winapi.CreateJunction(str(root / ACTIVE), str(root / OUTPUT))
    elif kind == "hardlink":
        OUTPUT.hardlink_to(META)
    else:
        try:
            OUTPUT.symlink_to(root / META)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Windows symlink privilege unavailable (WinError 1314)")
            raise
    try:
        assert cli._main(ARGS, expected) == 1
        assert protected(root) == before
    finally:
        if kind == "junction":
            OUTPUT.rmdir()
