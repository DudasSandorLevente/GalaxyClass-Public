"""Synthetic-only public CLI chain with separate approval receipts and a trainer restart."""

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from scripts import graph_cache_integrity as integrity
from source import TrainingConfig as config
from source.DatasetSplits import load_dataset_splits
from source.EvaluationReport import decode_evaluation_report, encode_evaluation_report
from source.GalaxyGNN import GalaxyGNN
from test_prepare_quality_dataset import reference
from test_public_quality_graph_cache import CACHE, LEDGER, MANIFEST, git
from test_public_training_evaluation import _best
from test_training_cli_process_integration import _ProcessSuite, _inventory, _read_science


# Same deterministic boundary as the trainer tests, before the next iterator opens.
_INTERRUPT = """
import sys
from scripts import train_galaxy_gnn
from source import TrainingTrainer as trainer
original = trainer.train_epoch
def stop(model, loaders, optimizer, loss, device, epoch, step, **kw):
    if epoch == 1:
        raise KeyboardInterrupt("synthetic interrupt after first committed epoch")
    return original(model, loaders, optimizer, loss, device, epoch, step, **kw)
trainer.train_epoch = stop
sys.exit(train_galaxy_gnn.main())
"""


def test_public_cli_workflow(reference, tmp_path_factory, monkeypatch):
    oracle, expectation = reference
    base = tmp_path_factory.mktemp("flow")
    root = shutil.copytree(oracle, base / "repo", ignore=shutil.ignore_patterns("cache"))
    # Keep read-only Git status probes from refreshing the copied checkout's index.
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")
    plan = Path("cache/plan.json")
    candidate = Path("cache/reference-candidate.json")
    quality = Path("cache/splits/quality_v1")
    head = git(root, "rev-parse", "HEAD")

    def invoke(label, module, *args, identity=None, interrupt=False, code=0):
        entry = ["-m", "scripts." + module]
        if identity is not None:
            entry = ["-c", f"""
import sys
from scripts import {module} as cli
from scripts.prepare_canonical_dataset import _Identity
from scripts.prepare_quality_dataset import _Expectation
sys.exit(cli._main(sys.argv[1:], {identity!r}))
"""]
        if interrupt:
            entry = ["-c", _INTERRUPT]
        argv = [sys.executable, "-B", *entry, *map(str, args)]
        start = time.monotonic()
        result = subprocess.run(argv, cwd=root, capture_output=True, timeout=180)
        seconds = time.monotonic() - start
        (base / (label + ".stdout")).write_bytes(result.stdout)
        (base / (label + ".stderr")).write_bytes(result.stderr)
        with (base / "commands.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(dict(label=label, argv=argv, cwd=str(root), seconds=seconds,
                                  exit_code=result.returncode)), file=log)
        assert result.returncode == code, result.stderr.decode(errors="replace")
        return result.stdout.decode()

    def retain(name, digest):
        path = base / (name + ".sha256")
        path.write_text(digest, encoding="ascii")
        return path.read_text(encoding="ascii")

    canonical = json.loads(invoke("canonical", "prepare_canonical_dataset", "--execute",
                                  identity=expectation.source))
    filtered = json.loads(invoke("quality", "prepare_quality_dataset", "--execute", identity=expectation))
    assert canonical["result"] == filtered["result"] == "PASS"
    assert filtered["audited_images"] == 80 and filtered["retained_count"] == 76
    assert tuple((r["global_index"], r["split"], r["split_position"], r["label"])
                 for r in filtered["exclusions"]) == expectation.exclusions
    for summary in (canonical, filtered):
        for item in summary["artifacts"].values():
            assert integrity.sha256(root / item["path"]) == item["sha256"] == integrity.sha256(oracle / item["path"])

    proposal = json.loads(invoke("plan", "prepare_public_quality_plan", "--execute", "--output", plan,
                                 "--reference-id", "synthetic", "--batch-size", 10, "--neuron-count", 8,
                                 identity=expectation))
    assert proposal["result"] == "PASS" and proposal["human_approval_required"]
    assert integrity.read_verified_json(root / plan, proposal["plan"]["sha256"]) == integrity.read_record(oracle / plan)
    assert proposal["git_commit"] == head
    plan_pin = retain("plan", proposal["plan"]["sha256"])
    output = invoke("writer", "build_quality_graph_cache", "--execute", "--plan", plan, "--plan-sha256", plan_pin)
    final, = re.findall(r"^verified 10 batches; ledger-sha256=([0-9a-f]{64})\s*$", output, re.M)
    ledger_pin = retain("ledger", final)
    summary = json.loads(invoke("candidate", "prepare_public_quality_reference", "--execute", "--plan", plan,
                                "--plan-sha256", plan_pin, "--ledger-sha256", ledger_pin, "--output", candidate,
                                identity=expectation))
    assert summary["result"] == "PASS" and summary["human_approval_required"] and summary["ledger_sha256_verified"]
    ref = integrity.read_verified_json(root / candidate, summary["candidate"]["sha256"])
    assert ref["cache"]["ledger_sha256"] == ledger_pin == integrity.sha256(root / LEDGER)
    assert ref["cache"]["manifest_sha256"] == integrity.sha256(root / MANIFEST)
    assert ref["cache"]["run_ids"] == sorted(set(re.findall(r"^generated .* run=(\w+)", output, re.M)))
    pin = retain("reference", summary["candidate"]["sha256"])
    validated = json.loads(invoke("validate", "validate_graph_cache", "--cache-dir", CACHE, "--quality-dir", quality,
                                  "--references", candidate, "--reference-sha256", pin))
    assert validated["result"] == "PASS" and validated["full_cache_accepted"]
    assert validated["splits"]["total"]["graphs"] == 76 and validated["splits"]["total"]["batches"] == 10

    template = config.load_run_config(Path(__file__).resolve().parents[1] / "configs/training.public.example.json")
    data = replace(template.data, root=str(root), references=str(root / candidate), cache_dir=str(root / CACHE),
                   quality_dir=str(root / quality))
    spec = config.make_training_data_spec(replace(template, data=data), reference_sha256=pin)
    suite = _ProcessSuite(base, spec, base, checkout=root)
    # Three optimizer steps per epoch for the existing verified checkpoint reader.
    loaders = replace(template.training.loaders, train_batch_size=18)
    suite.base = replace(template, data=data, output=config.OutputConfig(str(base / "runs")),
                         training=replace(template.training, epoch_limit=2, loaders=loaders))
    case = suite.case("public")
    path = case / "config.json"
    assert config.load_run_config(path) == replace(suite.base, run_id=case.name)
    assert sum(p.numel() for p in GalaxyGNN().parameters() if p.requires_grad) == template.model.trainable_parameters
    run = base / "runs" / case.name
    args = "--config", path, "--reference-sha256", pin
    status = "train_galaxy_gnn", "status", "--runs-root", run.parent, "--run-id", run.name
    invoke("start", "train_galaxy_gnn", "start", *args, interrupt=True, code=130)
    early = json.loads(invoke("interrupted", *status))
    assert early["lifecycle"]["status"]["state"] == "INTERRUPTED" and early["head"]["global_step"] == 3
    invoke("resume", "train_galaxy_gnn", "resume", *args)
    completed = json.loads(invoke("completed", *status))
    assert completed["lifecycle"]["status"]["state"] == "COMPLETED"
    proof = suite.audit(case)
    resolved, states, records, events = _read_science(run, proof, head)
    assert resolved.data_identity.reference_sha256 == pin
    assert [s["global_step"] for s in states] == [0, 3, 6]
    for record in records:
        assert record["steps"] == 3
        assert [record[k][0].accepted_samples for k in ("train", "validation")] == [54, 11]
    for event in events:
        directory = run / "attempts" / event.record.attempt_id / "tensorboard"
        log = EventAccumulator(str(directory)).Reload()
        assert [v.step for v in log.Scalars("epoch/validation/metrics/macro_f1")] == [event.record.epoch]
    best_epoch = max(range(2), key=lambda i: _best(events[i]))
    checkpoint = proof["audit"]["commits"][best_epoch + 1]["checkpoint"]
    best = retain("best", integrity.sha256(run / checkpoint["path"]))
    assert best == completed["head"]["best_checkpoint"]["sha256"]
    before = _inventory(run)
    output_root = base / "reports"
    result = json.loads(invoke("evaluate", "evaluate_galaxy_gnn", "evaluate", "--runs-root", run.parent,
                               "--run-id", run.name, "--output-root", output_root, "--reference-sha256", pin,
                               "--manifest-sha256", retain("manifest", integrity.sha256(run / "manifest.json")),
                               "--head-sha256", retain("head", integrity.sha256(run / "state/HEAD.json")),
                               "--best-checkpoint-sha256", best))
    report_path = Path(result["report_path"])
    assert report_path.parent == output_root / run.name
    raw, _ = integrity.read_snapshot(report_path, result["report_sha256"], expected_size=result["report_size_bytes"])
    report = decode_evaluation_report(raw)
    assert encode_evaluation_report(report) == raw and report.data.identity == resolved.data_identity
    assert report.model.best_epoch == best_epoch and report.model.best_checkpoint.sha256 == best
    test = load_dataset_splits(root / quality / "dataset_splits.npz")["test_indices"]
    order = struct.pack("<q", len(test)) + b"".join(struct.pack("<qq", i, index) for i, index in enumerate(test))
    assert report.coverage[:3] == (11, 11, 11) and report.coverage.order_sha256 == hashlib.sha256(order).hexdigest()
    assert [sum(row) for row in report.metrics.confusion_matrix] == np.bincount(test % 10, minlength=10).tolist()
    assert all(math.isfinite(m.value) for m in (report.metrics.accuracy, report.metrics.macro_f1))
    assert _inventory(run) == before and not git(root, "status", "--porcelain")
    suite.check_data()
