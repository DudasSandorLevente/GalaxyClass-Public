"""Public generated-only cache through the native trainer, restart and evaluator."""
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from scripts import graph_cache_integrity as integrity
from source.EvaluationData import EvaluationDataSpec, open_evaluation_data
from source.DatasetQuality import ExclusionRecord
from source.DatasetSplits import create_stratified_split_indices
from source.EvaluationCompatibility import EVALUATOR_NUMERIC_PROFILE
from source.EvaluationModel import _model_digest
from source.EvaluationReport import decode_evaluation_report, encode_evaluation_report
from source.EvaluationReportStore import _output_path
from source.GalaxyGNN import GalaxyGNN
from source.TrainingData import AuthenticatedBatchLoader, TrainingDataSpec, open_training_data
from test_public_quality_graph_cache import CACHE, LEDGER, MANIFEST, cli, git, prepare_project
from test_training_checkpoint import assert_exact
from test_training_cli_process_integration import _ProcessSuite, _inventory, _read_science, _traces


# A separate reader process verifies independently retained plan and publication receipts
# against the actual files and canonical sample slices before issuing a test-only reference.
_VERIFY = """
from pathlib import Path
import sys
from types import SimpleNamespace
from scripts import graph_cache_audit as audit, graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator
from scripts import build_graph_cache as build
root = Path.cwd()
cache = root / validator.PUBLIC_CACHE
runs = cache / '_runs'
plan = integrity.read_verified_json(root / 'cache/plan.json', sys.argv[1])
validator.validate_references(plan, plan=True)
paths = SimpleNamespace(root=root, quality_dir=root / 'cache/splits/quality_v1')
with integrity.reader_lock(runs / 'writer.lock') as lock, validator.checked_dataset(paths, plan) as checked:
    files = audit.inventory(cache, lock)
    ledger = integrity.read_verified_json(runs / 'batches.json', sys.argv[2])
    manifest = integrity.read_verified_json(runs / 'manifest.json', ledger['manifest_sha256'])
    assert manifest['plan'] == plan and manifest['clean'] is True
    assert manifest['writer']['source_files'] == build.source_hashes(build.Settings(root))
    assert manifest['writer']['git_commit'] == plan['git_commit']
    assert ledger['pending'] is None
    configs = checked['configs']
    keys = audit._batch_keys(configs)
    assert keys == set(ledger['batches'])
    audit._check_file_set(files, keys, configs)
    for split, cfg in configs.items():
        audit._read_config(cache, files, split, cfg)
        ids, rows = checked['active'][split]
        for i in range(plan['cache']['splits'][split]['batches']):
            key = f'{split}/batch_{i:05d}.pt'
            entry = ledger['batches'][key]
            assert entry['origin'] == dict(kind='generated', run_id=sys.argv[3])
            record = entry['record']
            section = slice(i*cfg['batch_size'], (i+1)*cfg['batch_size'])
            assert record['indices'] == ids[section].tolist()
            assert record['batch_id'] == i and record['fingerprint'] == cfg['fingerprint']
            assert (record['size'],record['sha256']) == (files[key][0][2],files[key][1])
            audit._verified_batch(cache, key, record, cfg, checked['labels'][ids[section]], rows[section],
                lambda _, graph, label, row: audit._graph_values(graph,label,row,cfg['graph_params']['neuron_count']))
    assert files == audit.inventory(cache, lock)
    plan['cache'].update(manifest_sha256=files['_runs/manifest.json'][1], ledger_sha256=sys.argv[2],
                         run_ids=[sys.argv[3]])
    ref = root / 'cache/synthetic.json'
    assert not ref.exists()
    integrity.atomic_json(ref, plan)
    print('approved', integrity.sha256(ref))
"""


def _build(root):
    labels = np.tile(np.arange(10), 8)
    train, val, test = create_stratified_split_indices(labels)
    excluded = int(train[0])
    prepare_project(root, labels, (train, val, test),
                    [ExclusionRecord(excluded, "train", 0, int(labels[excluded]), (32, 32, 32))], batch_size=10)
    expected = {"train": train[1:], "validation": val, "test": test}
    assert [len(ids) for ids in expected.values()] == [55, 12, 12]
    assert all(len(set(labels[ids])) == 10 for ids in expected.values())
    plan = root / "cache/plan.json"
    pin = integrity.sha256(plan)
    log = cli(root, "-m", "scripts.build_quality_graph_cache", "--plan", str(plan), "--plan-sha256", pin, "--execute")
    ledger = re.findall(r"^ledger-sha256=(\w+)", log, re.M)[-1]
    run, = set(re.findall(r"^generated .* run=(\w+)", log, re.M))
    receipt = cli(root, "-c", _VERIFY, pin, ledger, run)
    digest, = re.findall(r"^approved ([a-f0-9]{64})", receipt, re.M)
    spec = TrainingDataSpec(root, root / "cache/synthetic.json", digest, cache_dir=CACHE)
    report = json.loads(cli(root, "-m", "scripts.validate_graph_cache", "--cache-dir", str(CACHE),
                            "--references", str(spec.references), "--reference-sha256", digest))
    assert report["full_cache_accepted"] and report["splits"]["total"]["graphs"] == 79
    assert report["splits"]["test"]["consumer"]["model"] == dict(forward="EVALUATOR_ONLY", rng_unchanged=True)
    with open_training_data(spec) as data:
        with pytest.raises(ValueError, match="train or validation"):
            AuthenticatedBatchLoader(data).load("test", 0)
    return spec, expected


def _best(event):
    validation = event.record.validation
    matrix = validation.metrics.confusion_matrix
    # A class absent from both targets and predictions contributes zero to the ten-class mean.
    f1 = sum(Fraction(2 * row[i], denominator)
             for i, (row, col) in enumerate(zip(matrix, zip(*matrix), strict=True))
             if (denominator := sum(row) + sum(col))) / 10
    return f1, -validation.loss.cross_entropy.value


def _evaluate(root, run, output, digest, best, *, error=None):
    command = [sys.executable, "-B", "-m", "scripts.evaluate_galaxy_gnn", "evaluate",
               "--runs-root", str(run.parent), "--run-id", run.name, "--output-root", str(output),
               "--reference-sha256", digest, "--manifest-sha256", integrity.sha256(run / "manifest.json"),
               "--head-sha256", integrity.sha256(run / "state/HEAD.json"), "--best-checkpoint-sha256", best]
    result = subprocess.run(command, cwd=root, capture_output=True, timeout=180)
    if error:
        assert result.returncode == 1 and error in result.stderr.decode(errors="replace"), result.stderr
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_public_training_evaluation(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2d")
    root = base / "repo"
    root.mkdir()
    data, expected = _build(root)
    before = _inventory(root / CACHE)
    suite = _ProcessSuite(base, data, base, checkout=root)
    policy = suite.base.training
    loaders = replace(policy.loaders, train_batch_size=27, validation_batch_size=12)
    suite.base = replace(suite.base, training=replace(policy, loaders=loaders, epoch_limit=3, loss_policy="balanced"),
                         reproducibility=replace(suite.base.reproducibility, numeric=EVALUATOR_NUMERIC_PROFILE))
    control, restart = suite.case("continuous"), suite.case("restart")
    runs, output = base / "runs", base / "reports"
    run = runs / restart.name
    trace = suite.process(control, "trace", "start")
    uninterrupted = suite.audit(control)
    barrier, early, _ = suite.kill(restart, "restart")
    assert barrier["head"]["generation"] == 2 and barrier["head"]["global_step"] == 6
    pin = data.reference_sha256
    _evaluate(root, run, output, pin, "0" * 64, error="requires COMPLETED")
    args = ("-m", "scripts.train_galaxy_gnn", "resume", "--config", str(restart / "config.json"), "--reference-sha256")
    assert "reference_sha256" in cli(root, *args, "0" * 64, expected=1)
    other = base / "other"
    other.mkdir()
    for folder in ("scripts", "source"):
        shutil.copytree(root / folder, other / folder)
    requirements = [path.name for path in root.glob("requirements*.txt")]
    for name in requirements:
        shutil.copyfile(root / name, other / name)
    git(other, "init", "-q")
    git(other, "config", "core.autocrlf", "false")
    git(other, "add", "source", "scripts", *requirements)
    git(other, "commit", "-qm", "Different trainer revision")
    assert "source.git_head" in cli(other, *args, pin, expected=1)
    assert integrity.read_record(run / "state/HEAD.json") == barrier["head"]
    late = suite.process(restart, "trace", "resume")
    resumed = suite.audit(restart)
    assert resumed["status"]["state"] == uninterrupted["status"]["state"] == "COMPLETED"
    actual = _read_science(run, resumed, suite.source_head)
    baseline = _read_science(runs / control.name, uninterrupted, suite.source_head)
    assert replace(actual[0], run_id=control.name) == baseline[0]
    assert_exact(actual[1:3], baseline[1:3])
    assert [s["global_step"] for s in actual[1]] == [0, 3, 6, 9]
    batches = _traces(early, range(2)) + _traces(late, [2])
    assert batches == _traces(trace, range(3))
    for epoch in range(3):
        for split in ("train", "validation"):
            observed = [sample for batch in batches if (batch["epoch"], batch["split"]) == (epoch, split)
                        for sample in batch["samples"]]
            assert sorted(observed) == [[i, int(index)] for i, index in enumerate(expected[split])]
    identity = actual[0].data_identity
    assert (identity.reference_sha256, identity.cache_manifest_sha256, identity.cache_ledger_sha256) == (
        pin, integrity.sha256(root / MANIFEST), integrity.sha256(root / LEDGER))
    spec = EvaluationDataSpec(root, data.references, pin, cache_dir=CACHE)
    for field in ("cache_manifest_sha256", "cache_ledger_sha256"):
        # All three split fingerprints still match the approved data.
        different = replace(identity, **{field: "0" * 64})
        with pytest.raises(ValueError, match="identity mismatch: " + field):
            with open_evaluation_data(spec, expected_identity=different):
                pytest.fail("accepted a different cache")
    best_epoch = max(range(3), key=lambda i: _best(actual[3][i]))
    checkpoint = resumed["audit"]["commits"][best_epoch + 1]["checkpoint"]
    best = integrity.sha256(run / checkpoint["path"])
    assert best == resumed["audit"]["head"]["best_checkpoint"]["sha256"]
    _evaluate(root, run, output, pin, "0" * 64, error="best_checkpoint_sha256")
    _evaluate(root, run, output, "0" * 64, best, error="data reference differs")
    summary = _evaluate(root, run, output, pin, best)
    path = Path(summary["report_path"])
    raw, _ = integrity.read_snapshot(path, summary["report_sha256"], expected_size=summary["report_size_bytes"])
    report = decode_evaluation_report(raw)
    assert encode_evaluation_report(report) == raw and report.data.identity == identity
    assert report.model.best_epoch == best_epoch and report.model.best_checkpoint.sha256 == best
    model = GalaxyGNN().eval()
    model.load_state_dict(actual[1][best_epoch + 1]["model_state"])
    assert _model_digest(model) == report.model.state_sha256
    assert {"scripts/public_quality.py", "scripts/build_quality_graph_cache.py"} <= {
        file.path for file in report.provenance.relevant_sources}
    test = expected["test"]
    order = struct.pack("<q", len(test)) + b"".join(struct.pack("<qq", i, index) for i, index in enumerate(test))
    assert report.coverage[:5] == (12, 12, 12, 3, 3)
    assert report.coverage.order_sha256 == hashlib.sha256(order).hexdigest()
    assert [sum(row) for row in report.metrics.confusion_matrix] == np.bincount(test % 10).tolist()
    with pytest.raises(FileExistsError):
        _output_path(output, runs, root, run.name, report.evaluation_id, data=identity.locations)
    assert path.read_bytes() == raw and _inventory(root / CACHE) == before
    damaged = run / checkpoint["path"]
    payload = damaged.read_bytes()
    damaged.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    _evaluate(root, run, output, pin, best, error="SHA-256 mismatch")
    assert path.read_bytes() == raw
    print("Public evaluation", best_epoch, report.metrics.accuracy.value, report.metrics.macro_f1.value)
