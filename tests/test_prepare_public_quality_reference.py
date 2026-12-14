"""Synthetic approvals only, with separate receipts from the plan and the writer."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import prepare_public_quality_reference as cli, graph_cache_integrity as integrity
from source.TrainingData import TrainingDataSpec, open_training_data
from test_prepare_quality_dataset import reference
from test_prepare_public_quality_plan import run as prepare_plan
from test_public_quality_graph_cache import git, cli as command, CACHE, LEDGER, MANIFEST, FIRST


PLAN = Path("cache/plan.json")
OUTPUT = Path("cache/reference-candidate.json")
ACTIVE = cli.quality._OUTPUT
META = ACTIVE / cli.quality._MANIFEST
LOCK = CACHE / "_runs/writer.lock"
KEY = FIRST.relative_to(CACHE).as_posix()


@pytest.fixture(scope="module")
def published(reference, tmp_path_factory):
    original, expected = reference
    root = tmp_path_factory.mktemp("writer")
    shutil.copytree(original, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("cache"))
    cli.canonical._prepare(root, expected.source)
    cli.quality._prepare(root, expected)
    git(root, "commit", "--allow-empty", "-qm", "Writer revision")
    result = prepare_plan(root, expected, "--neuron-count", "8", "--batch-size", "10")
    assert result.returncode == 0, result.stderr
    plan_pin = json.loads(result.stdout)["plan"]["sha256"]
    assert plan_pin == integrity.sha256(root / PLAN)
    log = command(root, "-m", "scripts.build_quality_graph_cache", "--plan", str(PLAN),
                  "--plan-sha256", plan_pin, "--execute")
    ledger_pin, = re.findall(r"^verified 10 batches; ledger-sha256=([0-9a-f]{64})\s*$", log, re.M)
    runs = sorted(set(re.findall(r"^generated .* run=(\w+)", log, re.M)))
    args = ["--execute", "--plan", str(PLAN), "--plan-sha256", plan_pin,
            "--ledger-sha256", ledger_pin, "--output", str(OUTPUT)]
    return root, expected, args, runs


@pytest.fixture
def case(published, tmp_path, monkeypatch):
    original, expected, args, runs = published
    root = shutil.copytree(original, tmp_path / "r")
    monkeypatch.chdir(root)
    return root, expected, args.copy(), runs


def run(case, hook=""):
    root, expected, args, _ = case
    code = f"""
import os, sys
from scripts import prepare_public_quality_reference as cli
from scripts.prepare_quality_dataset import _Expectation
from scripts.prepare_canonical_dataset import _Identity
{hook}
sys.exit(cli._main(sys.argv[1:], {expected!r}))
"""
    return subprocess.run([sys.executable, "-B", "-c", code, *args], cwd=root,
                          capture_output=True, timeout=180)


def protected():
    return {p: (p.stat().st_ino, integrity.sha256(p)) for area in ("cache", "galaxy")
            for p in Path(area).rglob("*") if p.is_file() and p != OUTPUT and not p.name.startswith(".candidate-")}


def test_downstream(case):
    root, expected, args, runs = case
    git(root, "commit", "--allow-empty", "-qm", "Independent review revision")
    before = protected()
    result = run(case)
    assert result.returncode == 0, result.stderr
    assert b"Verified 10/10" in result.stderr
    summary = json.loads(result.stdout)
    assert summary["result"] == "PASS" and summary["human_approval_required"] is True
    assert summary["ledger_sha256_verified"] and summary["ledger_sha256"] == args[6]
    assert summary["plan"]["sha256"] == args[4]
    assert summary["audit_commit"] == git(root, "rev-parse", "HEAD")
    assert len({summary[k] for k in ("creator_revision", "git_commit", "audit_commit")}) == 3
    pin = summary["candidate"]["sha256"]
    assert summary["candidate"]["size_bytes"] == OUTPUT.stat().st_size
    candidate = integrity.read_verified_json(OUTPUT, pin)
    cli.validator.validate_references(candidate)
    assert candidate["cache"]["run_ids"] == runs
    assert candidate["cache"]["ledger_sha256"] == integrity.sha256(LEDGER) == args[6]
    assert candidate["cache"]["manifest_sha256"] == integrity.sha256(MANIFEST)
    assert candidate["git_commit"] == integrity.read_record(PLAN)["git_commit"]
    assert "human_approval_required" not in candidate
    assert protected() == before

    # Synthetic approval after inspecting the candidate and the independent receipts.
    validate = ("-m", "scripts.validate_graph_cache", "--cache-dir", str(CACHE),
                "--references", str(OUTPUT), "--reference-sha256")
    report = json.loads(command(root, *validate, pin))
    assert report["full_cache_accepted"] and report["splits"]["total"]["graphs"] == 76
    assert report["splits"]["total"]["batches"] == 10
    assert report["splits"]["test"]["consumer"]["model"]["forward"] == "EVALUATOR_ONLY"
    spec = TrainingDataSpec(root, root / OUTPUT, pin, cache_dir=CACHE, full_batch_hash=True)
    with open_training_data(spec):
        pass
    assert protected() == before
    command(root, *validate, "0" * 64, expected=1)
    OUTPUT.write_bytes(OUTPUT.read_bytes() + b" ")
    command(root, *validate, pin, expected=1)
    with pytest.raises(ValueError):
        with open_training_data(spec):
            pytest.fail("Modified reference accepted")


def reject(case, monkeypatch):
    _, expected, args, _ = case
    before = protected()

    def forbidden(*args, **kwargs):
        pytest.fail("Unverified batch reached torch.load")

    monkeypatch.setattr(torch, "load", forbidden)
    assert cli._main(args, expected) == 1
    assert not OUTPUT.exists() and protected() == before


def test_cli(case):
    root, _, args, _ = case
    native = ("-m", "scripts.prepare_public_quality_reference")
    assert "--ledger-sha256" in command(root, *native, "--help")
    assert "Wrong source identity" in command(root, *native, *args, expected=1)
    for position in (0, 1, 3, 5, 7):
        with pytest.raises(SystemExit) as exc:
            cli.main(args[:position] + args[position + (2 if position else 1):])
        assert exc.value.code == 2
    for extra in ("--force", "--approve", "--skip-hash"):
        with pytest.raises(SystemExit) as exc:
            cli.main([*args, extra])
        assert exc.value.code == 2
    assert not OUTPUT.exists()


@pytest.mark.parametrize("damage", ["plan-pin", "ledger-pin", "syntax", "plan", "ledger", "manifest",
                                    "batch", "both", "last", "schema", "profile", "revision", "fingerprint"])
def test_authentication(case, monkeypatch, damage):
    _, _, args, _ = case
    if damage in ("plan-pin", "ledger-pin", "syntax"):
        args[4 if damage == "plan-pin" else 6] = "bad" if damage == "syntax" else "0" * 64
    elif damage in ("plan", "ledger", "manifest"):
        path = {"plan": PLAN, "ledger": LEDGER, "manifest": MANIFEST}[damage]
        path.write_bytes(path.read_bytes() + b" ")
    elif damage in ("batch", "both", "last"):
        path = FIRST if damage != "last" else sorted((CACHE / "test").glob("*.pt"))[-1]
        path.write_bytes(b"!" * path.stat().st_size)
        if damage == "both":
            ledger = integrity.read_record(LEDGER)
            ledger["batches"][KEY]["record"]["sha256"] = integrity.sha256(path)
            integrity.atomic_json(LEDGER, ledger)  # keep the original external receipt
    else:
        plan = integrity.read_record(PLAN)
        if damage == "schema":
            plan["schema_version"] = 3
        elif damage == "profile":
            plan["profile"] = "legacy"
        elif damage == "revision":
            plan["git_commit"] = "f" * 40
        else:
            plan["cache"]["splits"]["test"]["fingerprint"] = "a" * 64
        integrity.atomic_json(PLAN, plan)
        args[4] = integrity.sha256(PLAN)
    reject(case, monkeypatch)


@pytest.mark.parametrize("path", [cli.canonical._SOURCE, ACTIVE.parent / cli.canonical._NPZ,
                                  ACTIVE.parent / cli.canonical._JOB, ACTIVE / cli.canonical._NPZ,
                                  ACTIVE / cli.canonical._JOB, META, MANIFEST, LEDGER, FIRST])
@pytest.mark.parametrize("missing", [True, False])
def test_incomplete(case, monkeypatch, path, missing):
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"unsupported")
    reject(case, monkeypatch)


@pytest.mark.parametrize("fault", ["pending", "absent", "orphan", "duplicate", "size", "graph-count",
                                   "run", "origin", "hash", "fingerprint", "index", "excluded", "split",
                                   "missing-index", "manifest", "writer", "profile", "duplicate-json"])
def test_inconsistent_records(case, monkeypatch, fault):
    # Synthetic re-pinning ONLY to isolate checks beyond the cryptographic boundary.
    ledger = integrity.read_record(LEDGER)
    entries = ledger["batches"]
    entry = entries[KEY]
    record = entry["record"]
    if fault == "pending":
        ledger["pending"] = entry
    elif fault == "absent":
        del entries[KEY]
    elif fault == "orphan":
        shutil.copyfile(FIRST, FIRST.with_name("batch_99999.pt"))
    elif fault == "duplicate":
        entries["train/batch_00001.pt"]["record"]["batch_id"] = 0
    elif fault == "size":
        record["size"] += 1
    elif fault == "graph-count":
        record["graph_count"] -= 1
    elif fault == "run":
        entry["origin"]["run_id"] = "bad"
    elif fault == "origin":
        entry["origin"]["kind"] = "migrated"
    elif fault == "hash":
        del record["sha256"]
    elif fault == "fingerprint":
        record["fingerprint"] = "f" * 64
    elif fault == "index":
        record["indices"][0] = record["indices"][1]
    elif fault == "excluded":
        record["indices"][0] = integrity.read_record(PLAN)["quality"]["excluded_indices"][0]
    elif fault == "split":
        record["indices"][0] = entries["test/batch_00000.pt"]["record"]["indices"][0]
    elif fault == "missing-index":
        record["indices"].pop()
    elif fault == "manifest":
        ledger["manifest_sha256"] = "0" * 64
    elif fault == "writer":
        manifest = integrity.read_record(MANIFEST)
        manifest["writer"]["git_commit"] = "0" * 40
        integrity.atomic_json(MANIFEST, manifest)
        ledger["manifest_sha256"] = integrity.sha256(MANIFEST)
    elif fault == "profile":
        ledger["profile"] = "unknown"
    integrity.atomic_json(LEDGER, ledger)
    if fault == "duplicate-json":
        LEDGER.write_bytes(b'{"pending":null,' + LEDGER.read_bytes()[1:])
    case[2][6] = integrity.sha256(LEDGER)
    reject(case, monkeypatch)


@pytest.mark.parametrize("fault", ["label", "metadata", "edges", "nodes", "dtype", "shape", "count"])
def test_scientific_validation(case, fault, capsys):
    # Simulate a trusted but defective generator using only our own fixture objects.
    _, expected, args, _ = case
    ledger = integrity.read_verified_json(LEDGER, args[6])
    record = ledger["batches"][KEY]["record"]
    from io import BytesIO
    data, _ = integrity.read_snapshot(FIRST, record["sha256"], expected_size=record["size"], bounded=True)
    graphs = torch.load(BytesIO(data), weights_only=False, map_location="cpu")
    graph = graphs[0]
    if fault == "label":
        graph.y += 1
    elif fault == "metadata":
        graph.metadata += 1
    elif fault == "edges":
        graph.edge_index[0, 0] = len(graph.x)
    elif fault == "nodes":
        graph.x[0, 0] = float("nan")
    elif fault == "dtype":
        graph.x = graph.x.double()
    elif fault == "shape":
        graph.x = graph.x[:, :2]
    else:
        graphs.pop()
    torch.save(graphs, FIRST)
    record.update(size=FIRST.stat().st_size, sha256=integrity.sha256(FIRST))
    integrity.atomic_json(LEDGER, ledger)
    args[6] = integrity.sha256(LEDGER)
    before = protected()
    assert cli._main(args, expected) == 1
    assert "Hashing 10 batches" in capsys.readouterr().err
    assert not OUTPUT.exists() and protected() == before


def test_replacement_after_snapshot(case, monkeypatch):
    _, expected, args, _ = case
    original = FIRST.read_bytes()
    load = torch.load
    calls = []

    def observe(stream, *a, **kw):
        if not calls:
            FIRST.rename(FIRST.with_suffix(".old"))
            FIRST.write_bytes(b"foreign")
            assert stream.getvalue() == original and kw["weights_only"] is False
        calls.append(True)
        return load(stream, *a, **kw)

    monkeypatch.setattr(torch, "load", observe)
    assert cli._main(args, expected) == 1 and calls and not OUTPUT.exists()
    assert FIRST.read_bytes() == b"foreign"


@pytest.mark.parametrize("change", [LEDGER, MANIFEST, FIRST, PLAN, META, Path("scripts/public_quality.py"),
                                    "head", "destination", "stage"])
def test_final_guard(case, change, monkeypatch):
    root, expected, args, _ = case
    publish = cli._publish
    reached = []

    def alter(target, candidate, guard):
        def changed():
            reached.append(True)
            if change == "head":
                git(root, "commit", "--allow-empty", "-qm", "Concurrent commit")
            elif change == "destination":
                OUTPUT.write_bytes(b"existing")
            elif change == "stage":
                next(Path("cache").glob(".candidate-*")).write_bytes(b"changed")
            else:
                change.write_bytes(change.read_bytes() + b" ")
            guard()
        return publish(target, candidate, changed)

    monkeypatch.setattr(cli, "_publish", alter)
    assert cli._main(args, expected) == 1 and reached
    if change == "destination":
        assert OUTPUT.read_bytes() == b"existing"
    else:
        assert not OUTPUT.exists()


@pytest.mark.parametrize("path", [LOCK, Path("cache/canonical.lock")])
def test_lock_conflict(case, path):
    before = protected()
    with integrity.writer_lock(path):
        result = run(case)
    assert result.returncode == 1 and b"lock unavailable" in result.stderr
    assert not OUTPUT.exists() and protected() == before


@pytest.mark.parametrize("path", [PLAN, FIRST, META, cli.canonical._SOURCE, "references/quality_v1.production.json",
                                  "scripts/public_quality.py", "cache/../reference-candidate.json",
                                  "cache/reference-candidate.json:stream"])
def test_protected_paths(path):
    with pytest.raises(ValueError):
        cli._destination(Path.cwd(), Path(path))


@pytest.mark.parametrize("kind", ["junction", "symlink", "hardlink", "existing"])
def test_links(case, kind):
    import _winapi

    root, expected, args, _ = case
    before = protected()
    if kind == "junction":
        _winapi.CreateJunction(str(root / CACHE), str(root / OUTPUT))
    elif kind == "symlink":
        try:
            OUTPUT.symlink_to(root / META)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Windows symlink privilege unavailable (WinError 1314)")
            raise
    elif kind == "hardlink":
        OUTPUT.hardlink_to(FIRST)
    else:
        OUTPUT.write_bytes(b"existing")
    try:
        assert cli._main(args, expected) == 1
        if kind == "existing":
            assert OUTPUT.read_bytes() == b"existing"
    finally:
        if kind == "junction":
            OUTPUT.rmdir()
    assert protected() == before


@pytest.mark.parametrize("action,code,after", [
    ("raise OSError('injected')", 1, False), ("raise KeyboardInterrupt", 130, False),
    ("os._exit(73)", 73, False), ("os._exit(74)", 74, True),
])
def test_interrupted(case, action, code, after):
    _, expected, args, _ = case
    before = protected()
    result = run(case, hook=f"""
rename = cli.Path.rename
def stop(self, target):
    if self.name.startswith(".candidate-"):
        if {after}:
            rename(self, target)
        {action}
    return rename(self, target)
cli.Path.rename = stop
""")
    assert result.returncode == code and not result.stdout, result.stderr
    assert protected() == before
    if after:
        cli.validator.validate_references(integrity.read_record(OUTPUT))
        assert cli._main(args, expected) == 1
    else:
        assert not OUTPUT.exists()
        assert cli._main(args, expected) == 0
