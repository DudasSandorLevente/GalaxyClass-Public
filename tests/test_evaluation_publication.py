from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import evaluate_galaxy_gnn as cli
from scripts import graph_cache_integrity as integrity
from source import EvaluationEngine as engine
from source import EvaluationReportStore as report_store
from source import EvaluationRunner as runner
from source.EvaluationData import EvaluationDataContext
from source.EvaluationModel import EvaluationContext, EvaluationRunReference
from source.EvaluationReport import (
    MAX_EVALUATION_REPORT_BYTES, build_evaluation_report, decode_evaluation_report, encode_evaluation_report,
)
from source.GalaxyGNN import GalaxyGNN
from source.TrainingRunStore import lock_run
from test_evaluation_engine import REAL_FORWARD, distinct_state
from test_evaluation_model import (
    REPO, check_locks, git, git_commit, inventory, monitoring_inputs, open_run, publish,
    reference, reference_for, scenario, training_checkout,
)


START = "2026-12-04T10:00:00.000000+00:00"
END = "2026-12-04T10:00:01.000000+00:00"


@pytest.fixture
def ready(scenario, monkeypatch):
    publish(scenario, model_state=distinct_state)
    monkeypatch.setattr(GalaxyGNN, "forward", REAL_FORWARD)
    monkeypatch.setattr(engine, "collect_runtime_provenance", lambda: scenario.cfg.environment)
    monkeypatch.setattr(runner, "collect_runtime_provenance", lambda: scenario.cfg.environment)
    return scenario


@pytest.fixture
def evaluated(ready):
    expected = reference_for(ready)
    with open_run(ready, expected_run=expected) as context:
        result = engine.evaluate_test(context, batch_size=1)
        report = build_evaluation_report(context, result, evaluation_id="fixed-id", started_at=START,
                                         completed_at=END, expected_run=expected)
        yield context, result, report


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def test_report_round_trip_and_identity(evaluated, ready):
    ctx, result, report = evaluated
    raw = encode_evaluation_report(report)
    parsed = decode_evaluation_report(raw)
    assert parsed == report
    assert raw == encode_evaluation_report(parsed) == canonical(json.loads(raw))
    assert report.run.external_reference == reference_for(ready)
    assert report.model.best_checkpoint != report.model.last_checkpoint
    assert report.metrics == result.metrics and report.loss.mean == result.loss.cross_entropy.value
    with pytest.raises(FrozenInstanceError):
        report.model.best_epoch = 99
    with pytest.raises(ValueError, match="does not belong"):
        build_evaluation_report(ctx, replace(result, model_state_sha256="0" * 64), evaluation_id="fixed-id",
                                started_at=START, completed_at=END, expected_run=report.run.external_reference)
    with pytest.raises(ValueError, match="Independent run reference"):
        build_evaluation_report(ctx, result, evaluation_id="fixed-id", started_at=START, completed_at=END,
                                expected_run=replace(report.run.external_reference, head_sha256="0" * 64))


@pytest.mark.parametrize(("path", "replacement"), [
    (("schema_version",), 2), (("schema_version",), True), (("split",), "train"),
    (("evaluation_id",), "../escape"), (("run_id",), "CON"), (("completed_at",), START.replace("10:", "09:", 1)),
    (("run", "resolved_config_sha256"), "F" * 64), (("run", "head_sha256"), "0" * 64),
    (("run", "head", "generation"), 9), (("run", "stop_reason"), "interrupted"),
    (("model", "best_checkpoint", "path"), "checkpoints/../last.pt"), (("model", "best_epoch"), 1),
    (("model", "last_checkpoint", "path"), "checkpoints/" + "f" * 32 + ".pt"),
    (("run", "external_reference", "best_checkpoint_sha256"), "0" * 64),
    (("coverage", "accepted_samples"), 1), (("coverage", "accepted_batches"), 1),
    (("coverage", "order_sha256"), "garbage"), (("evaluation_config", "batch_size"), 0),
    (("loss", "denominator"), 1.0), (("loss", "mean"), 1.0), (("loss", "numerator"), -2.0),
    (("metrics", "confusion_matrix", 0, 0), True), (("metrics", "confusion_matrix", 0), [0]),
    (("metrics", "per_class", 2, "support"), 7), (("metrics", "macro_f1", "value"), 0.9),
    (("metrics", "per_class", 0, "recall", "valid"), True),
    (("cache_activity", "counts", "failed_loads"), 1), (("cache_activity", "hit_ratio"), 1.5),
    (("runtime", "elapsed_seconds"), -1.0), (("runtime", "samples_per_second"), 0.0),
    (("data", "evaluator_verification"), "full_batch_hash"),
    (("provenance", "compatibility", "policy_version"), 2),
    (("provenance", "relevant_sources"), []),
    (("provenance", "compatibility", "evaluator_numeric", "intraop_threads"), 2),
    (("integrity", "evaluation_verified"), False),
])
def test_semantically_invalid_json(evaluated, path, replacement):
    raw = json.loads(encode_evaluation_report(evaluated[2]))
    location = raw
    for part in path[:-1]:
        location = location[part]
    location[path[-1]] = replacement
    with pytest.raises((ValueError, TypeError)):
        decode_evaluation_report(canonical(raw))


def test_strict_wire_rejects_bad_json(evaluated):
    raw = encode_evaluation_report(evaluated[2])
    dictionary = json.loads(raw)
    missing = dictionary.copy()
    del missing["model"]
    malformed = (
        raw + b"\n", b"\xef\xbb\xbf" + raw, b"{", b'{"a":"\xff"}', b"[]",
        b'{"schema_version":1,' + raw[1:], b'{"metrics":null,' + raw[1:],
        raw.replace(b'"schema_version":1', b'"schema_version":NaN'),
        raw.replace(b'"schema_version":1', b'"schema_version":Infinity'),
        raw.replace(b'"schema_version":1', b'"schema_version":1e999'),
        canonical(missing), canonical(dictionary | {"unknown": "value"}),
        b" " * (MAX_EVALUATION_REPORT_BYTES + 1),
    )
    for payload in malformed:
        with pytest.raises((ValueError, UnicodeError)):
            decode_evaluation_report(payload)
    with pytest.raises(ValueError, match="byte limit"):
        encode_evaluation_report(replace(
            evaluated[2], provenance=replace(
                evaluated[2].provenance, compatibility=replace(
                    evaluated[2].provenance.compatibility,
                    training_runtime=replace(evaluated[2].provenance.compatibility.training_runtime,
                                             cpu_model="x" * MAX_EVALUATION_REPORT_BYTES),
                    evaluator_runtime=replace(evaluated[2].provenance.compatibility.evaluator_runtime,
                                              cpu_model="x" * MAX_EVALUATION_REPORT_BYTES)))))


def test_published_report_and_collision(evaluated, tmp_path):
    ctx, _, report = evaluated
    output = tmp_path / "results"
    published = report_store.publish_evaluation_report(ctx, report, output_root=output)
    raw = published.path.read_bytes()
    assert published.path == output / report.run_id / "fixed-id.json"
    assert (published.size_bytes, published.sha256) == (len(raw), hashlib.sha256(raw).hexdigest())
    assert decode_evaluation_report(raw) == report
    with pytest.raises(FileExistsError):
        report_store.publish_evaluation_report(ctx, report, output_root=output)
    assert published.path.read_bytes() == raw
    with pytest.raises(ValueError, match="identity differs"):
        report_store.publish_evaluation_report(ctx, replace(report, model=replace(report.model, state_sha256="0" * 64)),
                                               output_root=tmp_path / "other")


@pytest.mark.parametrize("fault", ["write", "flush", "fsync", "temp_readback", "model", "run", "data",
                                   "before_rename", "race", "after_rename", "after_readback",
                                   "interrupt_before", "interrupt_after"])
def test_publication_commit_point(evaluated, tmp_path, monkeypatch, fault):
    context, _, report = evaluated
    root = tmp_path / "reports"
    directory = root / report.run_id
    directory.mkdir(parents=True)
    (directory / "previous.json").write_bytes(b"saved report")
    (directory / "unowned.tmp").write_bytes(b"unowned temporary")
    target = directory / "fixed-id.json"
    raw = encode_evaluation_report(report)
    install, read, write = report_store._install_report, report_store._read_report, report_store._write_report

    def fail(*args, **kwargs):
        raise OSError(fault)

    def verify(path, *args):
        if (fault == "temp_readback" and path.suffix == ".tmp"
                or fault == "after_readback" and path.suffix == ".json"):
            raise OSError(fault)
        return read(path, *args)

    def rename(temporary, destination):
        if fault == "race":
            destination.write_bytes(b"racing writer")
        if fault in {"before_rename", "interrupt_before"}:
            raise (KeyboardInterrupt if fault.startswith("interrupt") else OSError)(fault)
        install(temporary, destination)
        if fault in {"after_rename", "interrupt_after"}:
            raise (KeyboardInterrupt if fault.startswith("interrupt") else OSError)(fault)

    class FailingFlush:
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            return self.stream.write(data)

        def flush(self):
            raise OSError("flush")

    monkeypatch.setattr(report_store, "_read_report", verify)
    monkeypatch.setattr(report_store, "_install_report", rename)
    if fault == "write":
        monkeypatch.setattr(report_store, "_write_report", fail)
    elif fault == "flush":
        monkeypatch.setattr(report_store, "_write_report", lambda stream, data: write(FailingFlush(stream), data))
    elif fault == "fsync":
        monkeypatch.setattr(report_store.os, "fsync", fail)
    elif fault in {"model", "run"}:
        monkeypatch.setattr(EvaluationContext, f"verify_{fault}", fail)
    elif fault == "data":
        monkeypatch.setattr(EvaluationDataContext, "verify_inputs", fail)
    exception = KeyboardInterrupt if fault.startswith("interrupt") else OSError
    with pytest.raises(exception) as caught:
        report_store.publish_evaluation_report(context, report, output_root=root)
    committed = fault in {"after_rename", "after_readback", "interrupt_after"}
    assert any(f"state: {'PUBLISHED' if committed else 'NOT_PUBLISHED'}" in note
               for note in caught.value.__notes__)
    if committed:
        assert target.read_bytes() == raw
        assert decode_evaluation_report(target.read_bytes()) == report
    elif fault == "race":
        assert target.read_bytes() == b"racing writer"
    else:
        assert not target.exists()
    assert (directory / "previous.json").read_bytes() == b"saved report"
    assert (directory / "unowned.tmp").read_bytes() == b"unowned temporary"
    assert list(directory.glob(".fixed-id.json.*.tmp")) == []
    print("REPORT_FAULT " + json.dumps(dict(fault=fault, committed=committed, prior_preserved=True,
                                            target_exists=target.exists(), exception=type(caught.value).__name__)))


@pytest.mark.parametrize("problem", ["protected", "venv", "runs", "data", "traversal", "file_root", "junction",
                                      "hardlink", "symlink"])
def test_unsafe_output(evaluated, tmp_path, problem):
    ctx, _, report = evaluated
    root = tmp_path / "results"
    junction = False
    if problem == "protected":
        root = REPO / "source/results"
    elif problem == "venv":
        root = REPO / ".venv/results"
    elif problem == "runs":
        root = ctx.runs_root / "results"
    elif problem == "data":
        root = Path(report.data.identity.locations.root) / "results"
    elif problem == "traversal":
        root = tmp_path / ".." / "results"
    elif problem == "file_root":
        root.write_bytes(b"untouched")
    else:
        original = tmp_path / "original"
        original.mkdir()
        if problem == "junction":
            subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(root), str(original)],
                           check=True, capture_output=True)
            junction = True
        else:
            directory = root / report.run_id
            directory.mkdir(parents=True)
            source = original / "existing.json"
            source.write_bytes(b"untouched")
            target = directory / "fixed-id.json"
            if problem == "hardlink":
                os.link(source, target)
            else:
                try:
                    target.symlink_to(source)
                except OSError as error:
                    if error.winerror == 1314:
                        pytest.skip("Windows symlink creation requires privilege (WinError 1314)")
                    raise
    try:
        diagnostics = {
            "venv": ("Evaluation output overlaps protected path", REPO / ".venv"),
            "junction": ("Unexpected linked path", root),
        }
        if problem in {"hardlink", "symlink"}:
            diagnostics[problem] = ("Unexpected filesystem entry" if problem == "hardlink"
                                    else "Unexpected linked path", target)
        with pytest.raises((ValueError, FileExistsError)) as caught:
            report_store.publish_evaluation_report(ctx, report, output_root=root)
        if diagnostic := diagnostics.get(problem):
            message, path = diagnostic
            assert isinstance(caught.value, ValueError)
            assert str(caught.value) == f"{message}: {path}"
            print(f"OUTPUT_REJECTION {problem} {type(caught.value).__name__}: {caught.value}")
        if problem in {"hardlink", "symlink"}:
            assert source.read_bytes() == b"untouched"
        if problem == "junction":
            assert list(original.iterdir()) == []
    finally:
        if junction:
            root.rmdir()


def _run(s, tmp_path, **options):
    defaults = dict(repo_root=REPO, output_root=tmp_path / "results", reference_sha256=s.spec.reference_sha256,
                    expected_run=reference_for(s), evaluation_id="application")
    return runner.run_evaluation(s.runs, s.cfg.run_id, **(defaults | options))


@pytest.mark.parametrize("fault", ["run_lock", "cache_lock", "reference", "external", "numeric", "provenance", "engine",
                                   "missing", "no_external"])
def test_runner_rejects_without_output(ready, tmp_path, monkeypatch, fault):
    s = ready
    before, data = inventory(s.root), inventory(s.spec.root)

    def fail(*args, **kwargs):
        raise RuntimeError("engine error")

    with pytest.raises((TypeError, ValueError, RuntimeError, FileNotFoundError)):
        if fault == "run_lock":
            with lock_run(s.runs, s.cfg.run_id, repo_root=REPO):
                _run(s, tmp_path)
        elif fault == "cache_lock":
            with integrity.writer_lock(s.cache / "_runs/writer.lock"):
                _run(s, tmp_path)
        elif fault == "reference":
            _run(s, tmp_path, reference_sha256="0" * 64)
        elif fault == "external":
            _run(s, tmp_path, expected_run=replace(reference_for(s), manifest_sha256="0" * 64))
        elif fault == "no_external":
            _run(s, tmp_path, expected_run=None)
        elif fault == "missing":
            runner.run_evaluation(s.runs, "missing", repo_root=REPO, output_root=tmp_path / "results",
                                  reference_sha256=s.spec.reference_sha256, expected_run=reference_for(s))
        else:
            if fault == "numeric":
                monkeypatch.setattr(runner, "collect_runtime_provenance", lambda: replace(
                    s.cfg.environment, numeric=replace(s.cfg.environment.numeric, intraop_threads=2)))
            elif fault == "provenance":
                from source import EvaluationCompatibility as compatibility
                source = s.manifest.source
                monkeypatch.setattr(compatibility, "collect_source_provenance",
                                    lambda _: replace(source, files=source.files[1:]))
            else:
                monkeypatch.setattr(runner, "evaluate_test", fail)
            _run(s, tmp_path)
    assert not (tmp_path / "results").exists()
    assert before == inventory(s.root) and data == inventory(s.spec.root)
    check_locks(s)


def test_runner_lifecycle_and_publication_followup(scenario, tmp_path, monkeypatch):
    publish(scenario, status="FAILED")
    monkeypatch.setattr(runner, "collect_runtime_provenance", lambda: scenario.cfg.environment)
    with pytest.raises(ValueError, match="FAILED"):
        _run(scenario, tmp_path)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("exception", [RuntimeError, KeyboardInterrupt])
def test_context_failure_after_publication_keeps_report(ready, tmp_path, monkeypatch, exception):
    real = runner.open_evaluation

    @contextmanager
    def close_fails(*args, **kwargs):
        with real(*args, **kwargs) as context:
            yield context
        raise exception("late context closure failure")

    monkeypatch.setattr(runner, "open_evaluation", close_fails)
    with pytest.raises(exception, match="late context") as caught:
        _run(ready, tmp_path)
    assert any("state: PUBLISHED" in note for note in caught.value.__notes__)
    assert decode_evaluation_report((tmp_path / "results" / ready.cfg.run_id / "application.json").read_bytes())
    check_locks(ready)


def cli_args(s, target):
    expected = reference_for(s)
    return ["evaluate", "--runs-root", str(s.runs), "--output-root", str(target), "--run-id", s.cfg.run_id,
            "--reference-sha256", s.spec.reference_sha256, "--manifest-sha256", expected.manifest_sha256,
            "--head-sha256", expected.head_sha256, "--best-checkpoint-sha256", expected.best_checkpoint_sha256]


@pytest.mark.parametrize("extra", [
    [], ["--batch-size", "0"], ["--max-cached-batches", "1.5"],
    ["--reference-sha256", "F" * 64], ["--run-id", "../unsafe"], ["--split", "validation"],
])
def test_cli_argument_errors_before_import_or_output(ready, tmp_path, monkeypatch, capsys, extra):
    monkeypatch.setattr(cli, "bootstrap_evaluation_numerics", lambda: pytest.fail("bootstrap reached with bad arguments"))
    args = cli_args(ready, tmp_path / "results") + extra if extra else ["evaluate"]
    with pytest.raises(SystemExit) as caught:
        cli.main(args)
    out = capsys.readouterr()
    assert caught.value.code == 2 and not out.out and "error" in out.err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize(("fault", "expected"), [("run", 1), ("publication", 1), ("interrupt", 130)])
def test_cli_failures_emit_no_success(ready, monkeypatch, tmp_path, capsys, fault, expected):
    monkeypatch.setattr(cli, "bootstrap_evaluation_numerics", lambda: None)
    if fault == "run":
        args = cli_args(ready, tmp_path / "results") + ["--manifest-sha256", "0" * 64]
    else:
        args = cli_args(ready, tmp_path / "results")
        def stop(*args, **kwargs):
            raise (KeyboardInterrupt if fault == "interrupt" else OSError)("injected publication failure")
        monkeypatch.setattr(report_store, "_install_report", stop)
    assert cli.main(args) == expected
    out = capsys.readouterr()
    assert not out.out and "NOT_PUBLISHED" in out.err
    assert not list((tmp_path / "results").rglob("*.json"))
    check_locks(ready)


def test_bootstrap_refuses_incompatible_interop_without_setting_other_options(monkeypatch):
    import torch

    def fail(value):
        raise RuntimeError("already configured")

    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 2)
    monkeypatch.setattr(torch, "set_num_interop_threads", fail)
    monkeypatch.setattr(torch, "set_num_threads", lambda value: pytest.fail("unexpected global mutation"))
    with pytest.raises(RuntimeError, match="inter-op"):
        cli.bootstrap_evaluation_numerics()


def test_standalone_help_in_fresh_process(tmp_path):
    result = subprocess.run([sys.executable, "-B", str(REPO / "scripts/evaluate_galaxy_gnn.py"), "evaluate", "--help"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=40)
    assert result.returncode == 0 and not result.stderr
    assert all(flag in result.stdout for flag in ("--reference-sha256", "--manifest-sha256",
                                                  "--head-sha256", "--best-checkpoint-sha256"))
    assert not list(tmp_path.iterdir())


APPLICATION_FILES = ("source/EvaluationReport.py", "source/EvaluationReportStore.py",
                     "source/EvaluationRunner.py", "scripts/evaluate_galaxy_gnn.py")


def install_evaluator_application(clone):
    for path in APPLICATION_FILES:
        shutil.copyfile(REPO / path, clone / path)
    git(clone, "add", "--", *APPLICATION_FILES)
    if git(clone, "diff", "--cached", "--name-only", "--", *APPLICATION_FILES):
        git_commit(clone, "Add synthetic evaluator application")


@pytest.mark.parametrize("already_present", [True, False], ids=["already-present", "missing"])
def test_install_evaluator_application(training_checkout, tmp_path, already_present):
    original, _ = training_checkout
    clone = tmp_path / "application-checkout"
    git(tmp_path, "clone", "--quiet", "--no-hardlinks", "--config", "core.autocrlf=false", str(original), str(clone))
    missing = APPLICATION_FILES[-1]
    if not already_present:
        git(clone, "rm", "--", missing)
        git_commit(clone, "Omit evaluator CLI from synthetic baseline")
    before = git(clone, "rev-parse", "HEAD")
    install_evaluator_application(clone)
    assert not git(clone, "status", "--porcelain")
    assert all((clone / path).read_bytes() == (REPO / path).read_bytes() for path in APPLICATION_FILES)
    if already_present:
        assert git(clone, "rev-parse", "HEAD") == before
    else:
        assert git(clone, "rev-parse", "HEAD^") == before
        assert git(clone, "diff", "--name-status", before, "HEAD") == f"A\t{missing}"


@pytest.mark.parametrize("monitoring_inputs,scenario", [("weighted_evaluation", "balanced")], indirect=True)
def test_fresh_cli_full_pipeline(scenario, training_checkout, tmp_path):
    s = scenario
    original, training = training_checkout
    clone = tmp_path / "application-checkout"
    git(tmp_path, "clone", "--quiet", "--no-hardlinks", "--config", "core.autocrlf=false", str(original), str(clone))
    install_evaluator_application(clone)
    publish(s, repo=clone, model_state=distinct_state)
    before, data = inventory(s.root), inventory(s.spec.root)
    output = tmp_path / "published"
    previous = output / s.cfg.run_id / "previous.json"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous evaluation")
    script = r"""
import json
import os
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import runpy
import sys
import torch
from scripts import graph_cache_integrity as integrity
from source import EvaluationReportStore as store
from source.EvaluationEngine import evaluate_test
from source.EvaluationModel import open_evaluation, EvaluationRunReference
from source.GalaxyGNN import GalaxyGNN
from source.TrainingConfig import collect_runtime_provenance
from source.TrainingRunStore import lock_run, RunLockBusy

arguments = sys.argv[1:]
values = dict(zip(arguments[1::2], arguments[2::2], strict=True))
root = Path.cwd()
runs = Path(values["--runs-root"])
run_id = values["--run-id"]
cache = Path(os.environ["EVALUATION_FIXTURE_CACHE"])
opened, snapshots, loads, forward = [], [], [], []
monitor = True
original_open, original_read, original_load = Path.open, integrity.read_snapshot, torch.load
original_forward, install = GalaxyGNN.forward, store._install_report

def guarded_open(path, *args, **kwargs):
    if monitor and path.suffix == ".pt" and path.is_relative_to(cache):
        assert path.parent.name == "test"
        opened.append(path.name)
    return original_open(path, *args, **kwargs)

def guarded_read(path, *args, **kwargs):
    if monitor and path.suffix == ".pt" and path.is_relative_to(cache):
        assert path.parent.name == "test" and kwargs["bounded"] and kwargs["expected_identity"]
        snapshots.append(path.name)
    return original_read(path, *args, **kwargs)

def guarded_load(stream, **kwargs):
    if monitor and kwargs.get("weights_only") is False:
        assert len(loads) < len(snapshots)
        loads.append(snapshots[-1])
    return original_load(stream, **kwargs)

def guarded_forward(model, graphs, metadata):
    assert not torch.is_grad_enabled()
    if monitor:
        forward.extend(graphs.y.tolist())
    return original_forward(model, graphs, metadata)

def prohibited(*args, **kwargs):
    raise AssertionError("Training operation invoked")

def commit(temporary, destination):
    try:
        with lock_run(runs, run_id, repo_root=root):
            raise AssertionError("Run lease released before atomic publication")
    except RunLockBusy:
        pass
    try:
        with integrity.writer_lock(cache / "_runs/writer.lock"):
            raise AssertionError("Cache lock released before atomic publication")
    except RuntimeError as error:
        assert "writer lock unavailable" in str(error)
    install(temporary, destination)
    print("COMMIT_LOCKS_ACTIVE", file=sys.stderr)

Path.open = guarded_open
integrity.read_snapshot = guarded_read
torch.load = guarded_load
GalaxyGNN.forward = guarded_forward
torch.optim.Adam.step = torch.Tensor.backward = torch.autograd.backward = prohibited
store._install_report = commit
sys.argv = ["scripts/evaluate_galaxy_gnn.py", *arguments]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as result:
    if result.code:
        raise

assert opened == snapshots == loads == [f"batch_{i:05d}.pt" for i in range(3)]
assert forward == [0, 3, 4, 5, 6]
monitor = False
reference = EvaluationRunReference(*(values[f"--{field}-sha256"] for field in ("manifest", "head", "best-checkpoint")))
profile = collect_runtime_provenance().numeric
with redirect_stdout(sys.stderr), open_evaluation(
    runs, run_id, repo_root=root, reference_sha256=values["--reference-sha256"], expected_run=reference
) as context:
    result = evaluate_test(context, batch_size=4)
    print("DIRECT_ENGINE " + json.dumps(dict(loss=asdict(result.loss.cross_entropy), metrics=asdict(result.metrics),
                                             coverage=list(result.coverage), state_sha256=result.model_state_sha256,
                                             numeric=asdict(profile), opened=opened, snapshots=snapshots,
                                             deserialized=loads, forwarded_labels=forward)), file=sys.stderr)
"""
    environment = dict(os.environ, EVALUATION_FIXTURE_CACHE=str(s.cache))
    environment.pop("PYTHONPATH", None)
    process = subprocess.run([sys.executable, "-B", "-c", script, *cli_args(s, output)], cwd=clone,
                             env=environment, capture_output=True, text=True, timeout=160)
    assert process.returncode == 0, process.stdout + process.stderr
    stdout = json.loads(process.stdout)
    assert set(stdout) == {"result", "evaluation_id", "run_id", "best_epoch", "report_path", "report_sha256",
                           "report_size_bytes", "accepted_samples"}
    assert stdout["result"] == "PASS" and stdout["best_epoch"] == 0 and stdout["accepted_samples"] == 5
    assert "COMMIT_LOCKS_ACTIVE" in process.stderr
    path = Path(stdout["report_path"])
    raw = path.read_bytes()
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (stdout["report_size_bytes"], stdout["report_sha256"])
    report = decode_evaluation_report(raw)
    assert raw == encode_evaluation_report(report)
    assert report.model.best_checkpoint != report.model.last_checkpoint
    direct = next(json.loads(line.removeprefix("DIRECT_ENGINE ")) for line in process.stderr.splitlines()
                  if line.startswith("DIRECT_ENGINE "))
    doc = json.loads(raw)
    assert doc["metrics"] == direct["metrics"] and list(report.coverage) == direct["coverage"]
    assert doc["loss"] == direct["loss"] | {"mean": report.loss.mean}
    assert doc["model"]["state_sha256"] == direct["state_sha256"]
    assert doc["provenance"]["compatibility"]["evaluator_numeric"] == direct["numeric"]
    assert report.provenance.compatibility.training_source == training
    assert report.provenance.compatibility.evaluator_source.git_head == git(clone, "rev-parse", "HEAD")
    assert doc["run"]["external_reference"]["best_checkpoint_sha256"] == report.model.best_checkpoint.sha256
    assert before == inventory(s.root) and data == inventory(s.spec.root)
    assert previous.read_bytes() == b"previous evaluation"
    check_locks(s)
    print("CLI_EVIDENCE " + json.dumps(dict(stdout=stdout, stderr=process.stderr, canonical_roundtrip=True,
                                           run_files=len(before), data_files=len(data), prior_report_preserved=True,
                                           both_locks_reacquired=True)))
