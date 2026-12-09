import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import graph_cache_audit as audit
from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from scripts import graph_cache_report as reporting
from scripts import validate_graph_cache as validator
from test_validate_graph_cache import synthetic_inputs, reference, migration_project


@pytest.fixture
def complete(synthetic_inputs):
    paths, ref = synthetic_inputs
    target = paths.cache_dir
    ref_path = paths.root / "synthetic.json"
    with validator.checked_inputs(paths, ref) as inputs:
        active, configs = inputs["active"], inputs["configs"]
        history, source_ledger = inputs["historical"]["manifest"], inputs["historical"]["ledger"]["batches"]
        ref["historical"]["migrated_ranges"][0]["source_fingerprint"] = history["splits"]["train"]["fingerprint"]
        writer = dict(history, git_commit=ref["cache"]["origins"]["generated"]["commit"], splits=configs)
        writer["source_files"] = {"source/" + name.removeprefix("Source/") if name.startswith("Source/")
                                  else name: digest for name, digest in writer["source_files"].items()}
        del writer["diagnostics"]
        population = dict(canonical_size=8, active_size=6, excluded_indices=[2, 1],
                          split_sizes={name: len(indices) for name, (indices, _) in active.items()})
        references = migration.References(ref["historical"]["manifest_sha256"],
                                          ref["historical"]["ledger_sha256"],
                                          ref["quality_artifacts"]["manifest_sha256"])
        manifest = migration.quality_manifest(configs, population, inputs["quality_manifest"], history,
                                              references, writer)
        manifest_path = target / "_runs/manifest.json"
        integrity.atomic_json(manifest_path, manifest)
        digest = integrity.sha256(manifest_path)
        ref["cache"]["manifest_sha256"] = digest
        for kind, origin in ref["cache"]["origins"].items():
            run_id = origin["run_id"]
            integrity.atomic_json(target / f"_runs/run-{run_id}.json",
                                  dict(schema_version=1, manifest_sha256=digest, run_id=run_id,
                                       writer=writer, kind=kind))
        source_key = "train/batch_00000.pt"
        source = torch.load(paths.historical_cache_dir / source_key, weights_only=False)
        records = {}
        for split, (indices, rows) in active.items():
            directory = target / split
            directory.mkdir()
            integrity.atomic_json(directory / "config.json", configs[split])
            for start in range(0, len(indices), 2):
                batch_id = start // 2
                key = f"{split}/batch_{batch_id:05d}.pt"
                graphs = []
                for offset, index in enumerate(indices[start:start + 2]):
                    graph = source[offset].clone()
                    graph.y = torch.tensor([index])
                    # The source fixture uses density outside the real converter contract.
                    graph.x[:, 2] = torch.tensor([0.0, 0.5])
                    graph.metadata = torch.tensor(rows[start + offset][None, :])
                    graphs.append(graph)
                if key == source_key:
                    for graph in source:
                        graph.x[:, 2] = torch.tensor([0.0, 0.5])
                torch.save(graphs, target / key)
                record = integrity.batch_record(target, split, batch_id, configs[split], indices,
                                                inputs["labels"], rows)
                kind = "migrated" if key == source_key else "generated"
                records[key] = {"record": record, "origin": dict(kind=kind, run_id=ref["cache"]["origins"][kind]["run_id"])}
        torch.save(source, paths.historical_cache_dir / source_key)
        previous = source_ledger[source_key]
        source_path = paths.historical_cache_dir / source_key
        previous.update(sha256=integrity.sha256(source_path), size=source_path.stat().st_size)
        records[source_key]["origin"].update(source=previous, migration_version=migration.MIGRATION_VERSION,
                                             compatibility_version=migration.COMPATIBILITY_VERSION)
        historical_ledger = paths.historical_cache_dir / "_runs/batches.json"
        integrity.atomic_json(historical_ledger, dict(schema_version=1, batches=source_ledger,
                                                     manifest_sha256=ref["historical"]["manifest_sha256"]))
        ref["historical"]["ledger_sha256"] = integrity.sha256(historical_ledger)
        manifest["historical"]["ledger_sha256"] = ref["historical"]["ledger_sha256"]
        integrity.atomic_json(manifest_path, manifest)
        digest = integrity.sha256(manifest_path)
        ref["cache"]["manifest_sha256"] = digest
        for kind, origin in ref["cache"]["origins"].items():
            run_id = origin["run_id"]
            integrity.atomic_json(target / f"_runs/run-{run_id}.json",
                                  dict(schema_version=1, manifest_sha256=digest, run_id=run_id,
                                       writer=writer, kind=kind))
        ledger = dict(schema_version=migration.QUALITY_LEDGER_VERSION, manifest_sha256=digest, batches=records)
    write_ledger(paths, ref, ledger)
    integrity.atomic_json(ref_path, ref)
    paths.references = ref_path
    return paths, ref, ledger


def write_ledger(paths, ref, ledger):
    path = paths.cache_dir / "_runs/batches.json"
    integrity.atomic_json(path, ledger)
    ref["cache"]["ledger_sha256"] = integrity.sha256(path)


def run_audit(paths, ref, **kwargs):
    report = reporting.new_report(paths)
    with validator.checked_inputs(paths, ref) as inputs:
        audit.audit_cache(paths, inputs, report, lambda: None, **kwargs)
    return report


def physical_snapshot(paths, ref, ledger):
    records = {}
    for key, entry in ledger["batches"].items():
        if entry["origin"]["kind"] == "migrated":
            stat = (paths.cache_dir / key).stat()
            records[key] = dict(file_id=stat.st_ino, mtime_ns=stat.st_mtime_ns, size_bytes=stat.st_size,
                                sha256=entry["record"]["sha256"])
    return dict(head=ref["cache"]["origins"]["migrated"]["commit"], scope=str(paths.cache_dir), batches=records)


def set_physical(paths, value):
    paths.physical_inventory = paths.root / "physical.json"
    integrity.atomic_json(paths.physical_inventory, value)
    paths.physical_inventory_sha256 = integrity.sha256(paths.physical_inventory)


def test_full_checks_and_statistics(complete):
    paths, ref, ledger = complete
    set_physical(paths, physical_snapshot(paths, ref, ledger))
    report = run_audit(paths, ref)
    assert list(report["checks"].values()) == ["PASS", "PASS", "PASS", "BLOCKED"]
    assert report["splits"]["total"]["batches"] == 4
    assert report["splits"]["total"]["graphs"] == 6
    assert report["splits"]["train"]["graphs"] == 3
    assert report["splits"]["train_migrated"]["graphs"] == 2
    assert report["splits"]["train_generated"]["graphs"] == 1
    assert report["splits"]["total"]["nodes"] == dict(min=2, max=2, mean=2, median=2, std=0, p10=2, p90=2, p95=2)
    assert report["splits"]["total"]["density"] == dict(min=0, max=.5, mean=.25, std=.25, zero_count=6, node_count=12)
    assert report["splits"]["total"]["graph_mean_degree"]["mean"] == 1
    assert report["splits"]["total"]["batch_bytes"] == sum(x["record"]["size"] for x in ledger["batches"].values())
    assert report["inventory"] == sorted(report["inventory"], key=lambda item: item["path"])
    assert report["splits"]["total"]["classes"] == dict(zip("0123456789", [1, 0, 0, 1, 1, 1, 1, 1, 0, 0]))
    assert json.loads(reporting.encode_report(report)) == report


def test_full_checks_accept_authenticated_e4_inventory(complete):
    paths, ref, ledger = complete
    snapshot = physical_snapshot(paths, ref, ledger)
    snapshot["e3_inventory_sha256"] = "0123456789abcdef" * 4
    set_physical(paths, snapshot)
    assert integrity.read_verified_json(paths.physical_inventory, paths.physical_inventory_sha256) == snapshot

    report = run_audit(paths, ref)

    assert report["checks"]["physical_continuity"] == "PASS"


@pytest.fixture
def e4_inventory(complete):
    paths, ref, ledger = complete
    snapshot = physical_snapshot(paths, ref, ledger)
    snapshot["e3_inventory_sha256"] = "0123456789abcdef" * 4
    return snapshot


@pytest.mark.parametrize("removed_field", [
    pytest.param(None, id="N01-extra-fifth"),
    pytest.param("e3_inventory_sha256", id="N02-unknown-fourth"),
    pytest.param("head", id="N03-missing-head"),
    pytest.param("scope", id="N04-missing-scope"),
    pytest.param("batches", id="N05-missing-batches"),
])
def test_e4_field_set(complete, e4_inventory, removed_field):
    paths, ref, _ = complete
    if removed_field is not None:
        del e4_inventory[removed_field]
    if removed_field in (None, "e3_inventory_sha256"):
        e4_inventory["unexpected"] = True
    set_physical(paths, e4_inventory)
    with pytest.raises(ValueError) as caught:
        run_audit(paths, ref)
    assert str(caught.value) == "Invalid physical inventory schema"


@pytest.mark.parametrize("digest", [
    pytest.param(None, id="N06-null"),
    pytest.param(True, id="N07-bool"),
    pytest.param(1, id="N08-int"),
    pytest.param(1.5, id="N08-float"),
    pytest.param([], id="N09-list"),
    pytest.param({}, id="N10-object"),
    pytest.param("", id="N11-empty"),
    pytest.param("a" * 63, id="N12-short"),
    pytest.param("a" * 65, id="N13-long"),
    pytest.param("a" * 63 + "g", id="N14-nonhex"),
    pytest.param("A" * 64, id="N15-uppercase"),
    pytest.param(" " + "a" * 63, id="N16-leading-space"),
    pytest.param("a" * 63 + " ", id="N16-trailing-space"),
    pytest.param("a" * 64 + "\n", id="N17-trailing-newline"),
])
def test_e4_e3_digest_format(complete, e4_inventory, digest):
    paths, ref, _ = complete
    e4_inventory["e3_inventory_sha256"] = digest
    set_physical(paths, e4_inventory)
    with pytest.raises(ValueError) as caught:
        run_audit(paths, ref)
    assert str(caught.value) == "Invalid hexadecimal reference: e3_inventory_sha256"


@pytest.mark.parametrize("duplicate_key", [
    pytest.param("e3_inventory_sha256", id="N18-e3-digest"),
    pytest.param("train/batch_00000.pt", id="N24-batch"),
])
def test_e4_duplicate_json_key(complete, e4_inventory, duplicate_key):
    paths, ref, _ = complete
    set_physical(paths, e4_inventory)
    key = json.dumps(duplicate_key).encode("ascii") + b":"
    original = paths.physical_inventory.read_bytes()
    assert original.count(key) == 1
    paths.physical_inventory.write_bytes(original.replace(key, key + b" null, " + key))
    paths.physical_inventory_sha256 = integrity.sha256(paths.physical_inventory)
    with pytest.raises(ValueError, match=f"Duplicate JSON key: {duplicate_key}") as caught:
        run_audit(paths, ref)
    report = reporting.new_report(paths)
    reporting.record_error(report, caught.value, "audit")
    assert report["errors"][0]["stage"] == "physical_continuity"


@pytest.mark.parametrize(("field", "value"), [
    pytest.param("head", "0" * 40, id="N20-head"),
    pytest.param("scope", None, id="N21-scope"),
])
def test_e4_head_and_scope(complete, e4_inventory, field, value):
    paths, ref, _ = complete
    e4_inventory[field] = value
    set_physical(paths, e4_inventory)
    if field == "scope":
        with pytest.raises(ValueError) as caught:
            run_audit(paths, ref)
        assert str(caught.value) == "Invalid physical inventory schema"
    else:
        with pytest.raises(audit.AuditError) as caught:
            run_audit(paths, ref)
        assert caught.value.invariant == "physical_inventory_commit"


@pytest.mark.parametrize("with_e3", [False, True], ids=["three-fields", "e4"])
@pytest.mark.parametrize("change", [
    pytest.param("missing-batch", id="N22-missing-batch"),
    pytest.param("extra-batch", id="N23-extra-batch"),
    pytest.param("sha256", id="N25-sha256"),
    pytest.param("size_bytes", id="N26-size"),
    pytest.param("file_id", id="N27-file-id"),
    pytest.param("mtime_ns", id="N28-mtime"),
    pytest.param("missing-field", id="N29-missing-field"),
    pytest.param("unknown-field", id="N29-unknown-field"),
])
def test_physical_inventory_record_integrity(complete, e4_inventory, with_e3, change):
    paths, ref, _ = complete
    if not with_e3:
        del e4_inventory["e3_inventory_sha256"]
    batches = e4_inventory["batches"]
    key = "train/batch_00000.pt"
    record = batches[key]
    if change == "missing-batch":
        del batches[key]
    elif change == "extra-batch":
        batches["train/batch_99999.pt"] = record.copy()
    elif change == "sha256":
        record[change] = "0" * 64
    elif change == "missing-field":
        del record["file_id"]
    elif change == "unknown-field":
        record["unexpected"] = True
    else:
        record[change] += 1
    set_physical(paths, e4_inventory)
    with pytest.raises(audit.AuditError) as caught:
        run_audit(paths, ref)
    assert caught.value.invariant == "physical_inventory"


@pytest.mark.parametrize(("case", "diagnostic", "invariant"), [
    pytest.param("extra", "Invalid physical inventory schema", None, id="N01-extra"),
    pytest.param("format", "Invalid hexadecimal reference: e3_inventory_sha256", None, id="N14-format"),
    pytest.param("external-hash", "Input SHA-256 mismatch", None, id="N19-external-hash"),
    pytest.param("record", "physical_inventory:", "physical_inventory", id="N27-record"),
])
def test_cli_e4_failure_and_retry(complete, e4_inventory, case, diagnostic, invariant):
    paths, _, _ = complete
    caches = (paths.cache_dir, paths.historical_cache_dir)
    before = [audit.inventory(cache) for cache in caches]
    set_physical(paths, e4_inventory)
    valid_bytes = paths.physical_inventory.read_bytes()
    valid_digest = paths.physical_inventory_sha256
    if case == "extra":
        e4_inventory["unexpected"] = True
    elif case == "format":
        e4_inventory["e3_inventory_sha256"] = "a" * 63 + "g"
    elif case == "record":
        e4_inventory["batches"]["train/batch_00000.pt"]["file_id"] += 1
    set_physical(paths, e4_inventory)
    invalid_digest = "0" * 64 if case == "external-hash" else paths.physical_inventory_sha256
    args = [sys.executable, "-B", "-m", "scripts.validate_graph_cache", "--root", str(paths.root),
            "--references", str(paths.references), "--historical-cache-dir", str(paths.historical_cache_dir),
            "--physical-inventory", str(paths.physical_inventory)]
    failure_target = paths.root / "physical-failure.json"
    failed = subprocess.run([*args, "--physical-inventory-sha256", invalid_digest, "--report-file", str(failure_target)],
                            capture_output=True, timeout=60)
    report = json.loads(failed.stdout)
    assert (failed.returncode, report["exit_code"], report["result"], report["full_cache_accepted"]) == (
        1, 1, "FAIL", False)
    assert report == json.loads(failure_target.read_bytes())
    assert report["checks"]["physical_continuity"] == "FAIL"
    error, = report["errors"]
    assert error["stage"] == "physical_continuity" and error["invariant"] == invariant
    assert error["exception_type"] == ("AuditError" if invariant else "ValueError")
    assert error["message"].startswith(diagnostic) and diagnostic.encode("ascii") in failed.stderr
    assert [audit.inventory(cache) for cache in caches] == before

    paths.physical_inventory.write_bytes(valid_bytes)
    target = paths.root / "physical-pass.json"
    retry = subprocess.run([*args, "--physical-inventory-sha256", valid_digest, "--report-file", str(target)],
                           capture_output=True, timeout=60)
    report = json.loads(retry.stdout)
    assert (retry.returncode, report["exit_code"], report["result"], report["full_cache_accepted"]) == (
        0, 0, "PASS", True), retry.stderr
    assert report == json.loads(target.read_bytes())
    assert report["checks"] == dict.fromkeys(
        ("quality_content", "historical_comparison", "physical_continuity", "consumer_integration"), "PASS")
    assert report["errors"] == []
    assert [audit.inventory(cache) for cache in caches] == before


def test_restored_cache_without_history(complete):
    paths, ref, _ = complete
    original = paths.cache_dir
    paths.cache_dir = shutil.copytree(original, paths.root / "restored")
    paths.historical_cache_dir = None
    assert (original / "train/batch_00000.pt").stat().st_ino != (
        paths.cache_dir / "train/batch_00000.pt").stat().st_ino
    report = run_audit(paths, ref)
    assert report["checks"]["quality_content"] == "PASS"
    assert report["checks"]["historical_comparison"] == "NOT_REQUESTED"


@pytest.mark.parametrize("kind", ["missing", "extra", "orphan", "temp", "admin", "ledger", "duplicate",
                                 "index", "origin", "run", "size", "hash", "history_missing", "history_field",
                                 "file_id", "mtime_ns", "changed"])
def test_cache_failures(complete, monkeypatch, kind):
    paths, ref, ledger = complete
    batch = "train/batch_00000.pt"
    root = paths.cache_dir
    record = ledger["batches"][batch]["record"]
    kwargs = {}
    if kind == "missing":
        (root / batch).unlink()
    elif kind in ("extra", "orphan", "temp", "admin"):
        name = {"extra": "train/batch_99999.pt", "orphan": "orphan.pt", "temp": "train/batch_00000.pt.tmp",
                "admin": "_runs/unexpected.json"}[kind]
        (root / name).touch()
    elif kind == "ledger":
        del ledger["batches"][batch]
        write_ledger(paths, ref, ledger)
    elif kind == "duplicate":
        path = root / "_runs/batches.json"
        data = path.read_text()
        path.write_text(data.replace('"batches": {', '"batches": {}, "batches": {', 1))
        ref["cache"]["ledger_sha256"] = integrity.sha256(path)
    elif kind in ("index", "origin", "run", "size", "hash"):
        if kind == "index":
            record["indices"].reverse()
        if kind == "origin":
            ledger["batches"][batch]["origin"]["kind"] = "generated"
        if kind == "run":
            ledger["batches"][batch]["origin"]["run_id"] = "0" * 32
        if kind == "size":
            record["size"] += 1
        if kind == "hash":
            record["sha256"] = "0" * 64
        write_ledger(paths, ref, ledger)
    elif kind == "history_missing":
        (paths.historical_cache_dir / batch).unlink()
    elif kind == "history_field":
        history = paths.historical_cache_dir / batch
        graphs = torch.load(history, weights_only=False)
        graphs[0].extra[0] = 77
        torch.save(graphs, history)
        previous = ledger["batches"][batch]["origin"]["source"]
        previous.update(sha256=integrity.sha256(history), size=history.stat().st_size)
        old_ledger = paths.historical_cache_dir / "_runs/batches.json"
        integrity.atomic_json(old_ledger, dict(schema_version=1, manifest_sha256=ref["historical"]["manifest_sha256"],
                                              batches={batch: previous}))
        ref["historical"]["ledger_sha256"] = integrity.sha256(old_ledger)
        manifest_file = root / "_runs/manifest.json"
        manifest = integrity.read_record(manifest_file)
        manifest["historical"]["ledger_sha256"] = ref["historical"]["ledger_sha256"]
        integrity.atomic_json(manifest_file, manifest)
        digest = integrity.sha256(manifest_file)
        ledger["manifest_sha256"] = ref["cache"]["manifest_sha256"] = digest
        for path in (root / "_runs").glob("run-*.json"):
            run = integrity.read_record(path)
            run["manifest_sha256"] = digest
            integrity.atomic_json(path, run)
        write_ledger(paths, ref, ledger)
    elif kind in ("file_id", "mtime_ns"):
        physical = physical_snapshot(paths, ref, ledger)
        physical["batches"][batch][kind] += 1
        set_physical(paths, physical)
    elif kind == "changed":
        kwargs["before_final_check"] = lambda inputs: (paths.cache_dir / "train/config.json").write_text("{}")
    if kind not in ("history_field", "changed"):
        monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("unexpected deserialization"))
    pattern = {"history_field": "preserved field changed", "changed": "quality_unchanged",
               "file_id": "physical_inventory", "mtime_ns": "physical_inventory",
               "size": "batch_inventory", "hash": "batch_inventory"}.get(kind, ".")
    with pytest.raises(ValueError, match=pattern):
        run_audit(paths, ref, **kwargs)


@pytest.mark.parametrize(("kind", "invariant"), [
    ("label", "label"), ("metadata", "metadata"), ("dtype", "node_features"), ("shape", "node_features"),
    ("nan", "node_finite"), ("coord", "coordinate_range"), ("density", "density_range"),
    ("degenerate", "spatial_degeneracy"), ("index", "edge_bounds"), ("loop", "self_loop"),
    ("duplicate", "duplicate_edges"), ("asymmetry", "reverse_edges"), ("isolated", "isolated_nodes"),
])
def test_bad_graph(complete, kind, invariant):
    paths, ref, ledger = complete
    key = "test/batch_00000.pt"
    path = paths.cache_dir / key
    graphs = torch.load(path, weights_only=False)
    graph = graphs[0]
    if kind == "label":
        graph.y[0] = 9
    elif kind == "metadata":
        graph.metadata[0, 0] += 1
    elif kind == "dtype":
        graph.x = graph.x.double()
    elif kind == "shape":
        graph.x = graph.x[:, :2]
    elif kind == "nan":
        graph.x[0, 0] = float("nan")
    elif kind == "coord":
        graph.x[0, 0] = 1.01
    elif kind == "density":
        graph.x[0, 2] = -0.01
    elif kind == "degenerate":
        graph.x[1, :2] = graph.x[0, :2]
    elif kind == "index":
        graph.edge_index[0, 0] = 2
    elif kind == "loop":
        graph.edge_index[:, 0] = 0
    elif kind == "duplicate":
        graph.edge_index[:, 1] = graph.edge_index[:, 0]
    elif kind == "asymmetry":
        graph.edge_index = graph.edge_index[:, :1]
    elif kind == "isolated":
        graph.x = torch.cat((graph.x, graph.x[:1]))
    torch.save(graphs, path)
    ledger["batches"][key]["record"].update(sha256=integrity.sha256(path), size=path.stat().st_size)
    write_ledger(paths, ref, ledger)
    with pytest.raises(audit.AuditError) as error:
        run_audit(paths, ref)
    report = reporting.new_report(paths)
    reporting.record_error(report, error.value, "audit")
    entry = report["errors"][0]
    assert (entry["invariant"], entry["split"], entry["batch_id"], entry["batch_offset"]) == (invariant, "test", 0, 0)
    assert entry["split_index"] == 0 and entry["hdf5_index"] == 6


def test_cli_stdout_and_report(complete):
    paths, ref, _ = complete
    script = Path(validator.__file__)
    args = [sys.executable, "-B", str(script), "--root", str(paths.root), "--references", str(paths.references)]
    inventory = audit.inventory(paths.cache_dir)
    result = subprocess.run(args, capture_output=True, text=True, timeout=40)
    report = json.loads(result.stdout)
    assert report["checks"]["quality_content"] == "PASS", result.stderr
    assert result.returncode == report["exit_code"] == 0
    assert report["full_cache_accepted"] is True
    assert report["checks"]["consumer_integration"] == "PASS"
    assert not list(paths.root.glob(".graph-audit-*"))
    target = paths.root / "published.json"
    result = subprocess.run([*args, "--report-file", str(target)], capture_output=True, text=True, timeout=40)
    assert json.loads(result.stdout) == json.loads(target.read_bytes())
    original = target.read_bytes()
    result = subprocess.run([*args, "--report-file", str(target)], capture_output=True, text=True, timeout=40)
    assert result.returncode == 1 and json.loads(result.stdout)["result"] == "FAIL"
    assert target.read_bytes() == original
    assert audit.inventory(paths.cache_dir) == inventory


def test_report_publication_race(complete):
    paths, _, _ = complete
    paths.report_file = paths.root / "report.json"

    def concurrent_creator(_paths):
        paths.report_file.write_bytes(b"other process")

    with pytest.raises(FileExistsError):
        reporting.publish_report(paths, reporting.new_report(paths), concurrent_creator)
    assert paths.report_file.read_bytes() == b"other process"
    assert not list(paths.root.glob(".graph-audit-*"))


def test_cli_publication_failure(complete, monkeypatch, capsys):
    paths, _, _ = complete
    monkeypatch.setattr(reporting, "publish_report", lambda *_: (_ for _ in ()).throw(OSError("disk failure")))
    code = validator.main(["--root", str(paths.root), "--references", str(paths.references),
                           "--report-file", "never.json"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code == report["exit_code"] == 1
    assert report["result"] == "FAIL" and report["errors"][0]["stage"] == "report_publication"
    assert report["full_cache_accepted"] is False
    assert "OSError: disk failure" in captured.err


@pytest.mark.parametrize(("flag", "check"), [
    ("--historical-cache-dir", "historical_comparison"), ("--physical-inventory", "physical_continuity"),
])
def test_missing_requested_input(complete, capsys, flag, check):
    paths, _, _ = complete
    args = ["--root", str(paths.root), "--references", str(paths.references), flag, "missing"]
    if flag == "--physical-inventory":
        args += ["--physical-inventory-sha256", "0" * 64]
    assert validator.main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["checks"][check] == "NOT_AVAILABLE"
    assert result["checks"]["quality_content"] == "BLOCKED"
    assert result["full_cache_accepted"] is False


def test_invalid_arguments_still_emit_json(capsys):
    assert validator.main([]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["exit_code"] == 2
    assert "--references" in captured.err


def test_report_cleanup_on_interrupt(complete):
    paths, _, _ = complete
    paths.report_file = paths.root / "report.json"

    def interrupt(_paths):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        reporting.publish_report(paths, reporting.new_report(paths), interrupt)
    assert not paths.report_file.exists()
    assert not list(paths.root.glob(".graph-audit-*"))


def test_nonfinite_diagnostic_values():
    report = reporting.new_report(None)
    reporting.record_error(report, audit.AuditError("example", 1, [float("nan"), float("inf")]), "audit")
    assert json.loads(reporting.encode_report(report))["errors"][0]["actual"] == ["nan", "inf"]


def test_statistics_pooling_and_linear_percentiles():
    import numpy as np

    stats = audit.Statistics()
    stats.add(2, 2, 0, np.zeros((2, 2)), np.zeros(2))
    stats.add(4, 8, 1, np.ones((4, 2)), np.ones(4))
    summary = stats.summary()
    assert summary["nodes"] == dict(min=2, max=4, mean=3, median=3, std=1, p10=2.2, p90=3.8, p95=3.9)
    assert summary["directed_edges"]["p90"] == pytest.approx(7.4)
    assert summary["graph_mean_degree"]["mean"] == 1.5
    assert summary["density"]["mean"] == pytest.approx(2 / 3)
    assert summary["density"]["std"] == pytest.approx(np.sqrt(2) / 3)
