from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading

import pytest
import torch

from Source import TrainingCheckpoint as checkpoint, TrainingCommit as commit, TrainingConfig as config
from Source import TrainingMetrics as metrics, TrainingResume as resume
from Source.TrainingData import open_training_data
from Source.TrainingLoaders import EpochPass
from Source.TrainingRunStore import lock_run, read_status
from test_training_checkpoint import assert_exact, capture, initial, targets
from test_training_commit import epoch, make_run, model_args
from test_training_config import clean_git, make_config, monitoring_inputs, reference
from test_training_engine_integration import seeded_cpu


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows writer lock")


@pytest.fixture
def spec_run(monitoring_inputs, clean_git, tmp_path):
    spec, _ = monitoring_inputs
    with seeded_cpu():
        proposal = make_config(tmp_path, spec)
        proposal = replace(proposal, training=replace(proposal.training, epoch_limit=4,
                           early_stopping=config.EarlyStoppingConfig(False, None, None)))
        with open_training_data(spec) as data:
            cfg = config.resolve_run_config(proposal, data, reference_sha256=spec.reference_sha256)
        repo = clean_git[0]
        yield proposal, cfg, config.build_run_manifest(cfg, repo_root=repo), spec, repo


def paths(scenario):
    proposal, _, _, _, _ = scenario
    return Path(proposal.output.runs_root), proposal.run_id


def open_resume(scenario, **overrides):
    proposal, _, _, spec, repo = scenario
    args = {"repo_root": repo, "proposal": proposal, "reference_sha256": spec.reference_sha256, **overrides}
    return resume.open_resumed_run(*paths(scenario), **args)


def status(scenario):
    return read_status(*paths(scenario), repo_root=scenario[-1])


def run_root(scenario):
    root, run_id = paths(scenario)
    return root / run_id


def inventory(root):
    return {path.relative_to(root).as_posix():
            [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(),
             path.stat().st_dev, path.stat().st_ino]
            for path in sorted(root.rglob("*")) if path.is_file() and path.name != "writer.lock"}


def immutable(scenario):
    return {path: value for path, value in inventory(run_root(scenario)).items()
            if path not in {"state/status.json", "metrics/epochs.csv", "metrics/epochs.jsonl"}}


def preserve(before, after):
    assert all(after.get(name) == value for name, value in before.items())


def seed_run(scenario, *, epochs=0, end="INTERRUPTED", bootstrap=True, observe=None):
    _, cfg, manifest, spec, repo = scenario
    with make_run({"config": cfg, "manifest": manifest}, repo) as writer, open_training_data(spec) as data:
        runtime = targets((cfg, manifest, data, spec))
        writer.start("attempt-1")
        previous = writer.definition.layout.root / "attempts/attempt-1"
        previous.mkdir()
        (previous / "console.log").write_text("historical attempt\n", encoding="utf-8")
        state = initial(runtime)
        current_step = 0
        if bootstrap:
            commit.publish_initial_commit(writer, capture(runtime, state, current_step), **model_args(runtime))
        for index in range(epochs):
            payload, record, state = epoch(runtime, state, current_step)
            current_step = payload["global_step"]
            commit.publish_epoch_commit(writer, payload, record, **model_args(runtime))
            if observe is not None:
                observe(payload, record, state)
        if end == "FAILED":
            writer.finish(end, error="preserve the previous failure")
        elif end is not None:
            writer.finish(end)


@pytest.mark.parametrize("old,extra", [("INTERRUPTED", {}), (None, {}), ("FAILED", {"allow_failed": True})])
def test_permissions_exports_orphans_and_attempt_history(spec_run, old, extra):
    seed_run(spec_run, epochs=1, end=old)
    root = run_root(spec_run)
    old_status = status(spec_run)
    orphan = root / "records" / ("a" * 32 + ".json")
    accepted, = (root / "records").glob("*.json")
    orphan.write_bytes(accepted.read_bytes())
    (root / "state/.HEAD.json.abcd1234.tmp").write_bytes(b"partial")
    (root / "metrics/epochs.csv").write_bytes(b"stale CSV")
    (root / "metrics/epochs.jsonl").write_bytes(b"broken JSONL")
    before, data = immutable(spec_run), inventory(spec_run[3].root)
    expected_class = old if old is not None else "STALE_RUNNING"
    assert resume.inspect_resume(*paths(spec_run), repo_root=spec_run[-1]).lifecycle.classification == expected_class
    assert status(spec_run) == old_status
    with open_resume(spec_run, monitoring_overrides={"console_progress": True}, **extra) as active:
        assert active.monitoring.console_progress
        assert (active.next_epoch, active.global_step) == (1, 3)
        assert active.evidence.is_file()
        assert json.loads(active.evidence.read_bytes())["previous_status"]["error"] == old_status.error
        assert active.attempt_id != old_status.attempt_id
        assert not (root / "attempts" / active.attempt_id).exists()
        assert len(active.audit.events) == 1
        assert orphan.relative_to(root).as_posix() in active.audit.orphan_metrics
        expected = metrics.encode_epoch_metrics(active.audit.events[0].record)
        assert (root / "metrics/epochs.jsonl").read_bytes() == expected + b"\n"
        assert (root / "metrics/epochs.csv").read_bytes() != b"stale CSV"
        preserve(before, immutable(spec_run))
        resume.restore_resume_rng(active)
        with pytest.raises(RuntimeError, match="already"):
            resume.restore_resume_rng(active)
    with pytest.raises(RuntimeError, match="closed"):
        resume.restore_resume_rng(active)
    with pytest.raises(RuntimeError, match="closed"):
        _ = active.loaders
    assert status(spec_run).state == "INTERRUPTED"
    assert inventory(spec_run[3].root) == data
    print("RESUME_PERMISSION " + json.dumps({"from": expected_class, "next_epoch": 1, "preserved": True,
                                                "old_status": old_status.state, "export_rebuilt": True}))


@pytest.mark.parametrize("case", ["missing", "completed", "failed", "terminal-stale", "terminal-interrupted",
                                 "head", "commit", "last", "best", "unknown", "linked", "collision",
                                 "proposal", "source", "dirty", "reference", "numeric", "override"])
def test_blocked_preserves_authoritative_files(spec_run, monkeypatch, case):
    proposal, _, _, spec, repo = spec_run
    completed = case in {"terminal-stale", "terminal-interrupted"}
    end = {"completed": "COMPLETED", "failed": "FAILED", "terminal-stale": None}.get(case, "INTERRUPTED")
    epoch_count = 4 if completed else int(case in {"last", "best"})
    seed_run(spec_run, epochs=epoch_count, end=end, bootstrap=case != "missing")
    root = run_root(spec_run)
    options = {}
    if case == "head":
        (root / "state/HEAD.json").write_bytes(b"damaged")
    elif case == "commit":
        next((root / "commits").iterdir()).write_bytes(b"damaged")
    elif case in {"last", "best"}:
        head = json.loads((root / "state/HEAD.json").read_bytes())
        (root / head[f"{case}_checkpoint"]["path"]).write_bytes(b"damaged")
    elif case == "unknown":
        (root / "checkpoints/questionable.pt").write_bytes(b"stray")
    elif case == "linked":
        existing, = (root / "checkpoints").iterdir()
        os.link(existing, root / "checkpoints" / ("b" * 32 + ".pt"))
    elif case == "collision":
        (root / "attempts" / ("attempt-" + "a" * 32)).mkdir()
        monkeypatch.setattr(resume, "uuid4", lambda: type("ID", (), {"hex": "a" * 32})())
    elif case == "proposal":
        options["proposal"] = replace(proposal, training=replace(proposal.training, epoch_limit=3))
    elif case == "source":
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.invalid", "commit", "--allow-empty", "-m", "drift"],
                       capture_output=True, check=True)
    elif case == "dirty":
        (repo / "untracked.txt").write_text("dirty", encoding="utf-8")
    elif case == "reference":
        options["reference_sha256"] = "0" * 64
    elif case == "numeric":
        torch.set_num_threads(2)
    elif case == "override":
        options["monitoring_overrides"] = {"lr": 0.1}
    before, original = immutable(spec_run), status(spec_run)
    with pytest.raises(ValueError) as raised:
        with open_resume(spec_run, **options):
            pytest.fail("Unsafe resume succeeded")
    if case in {"proposal", "source", "numeric", "reference"}:
        expected = {"proposal": "config.training.epoch_limit", "source": "source.git_head",
                    "numeric": "environment.numeric.intraop_threads", "reference": "data_identity.reference_sha256"}
        assert expected[case] in str(raised.value)
    assert immutable(spec_run) == before and status(spec_run) == original
    with lock_run(*paths(spec_run), repo_root=repo), open_training_data(spec):
        pass
    print("RESUME_REJECTION " + json.dumps({"case": case, "error": str(raised.value), "preserved": True}))


def test_active_writer_blocks_resume(spec_run):
    seed_run(spec_run, end=None)
    with lock_run(*paths(spec_run), repo_root=spec_run[-1]):
        assert resume.inspect_resume(*paths(spec_run), repo_root=spec_run[-1]).lifecycle.classification == "ACTIVE_RUNNING"
        with pytest.raises(resume.ResumeBlocked, match="ACTIVE_RUNNING"):
            with open_resume(spec_run):
                pytest.fail("Busy writer admitted")


def test_authoritative_last_differs_from_best_and_exports_are_reproducible(spec_run):
    _, cfg, manifest, spec, repo = spec_run
    with make_run({"config": cfg, "manifest": manifest}, repo) as writer, open_training_data(spec) as data:
        runtime = targets((cfg, manifest, data, spec))
        writer.start("attempt-1")
        state = initial(runtime)
        commit.publish_initial_commit(writer, capture(runtime, state, 0), **model_args(runtime))
        first, record, state = epoch(runtime, state, 0, ce=1)
        commit.publish_epoch_commit(writer, first, record, **model_args(runtime))
        last, record, state = epoch(runtime, state, first["global_step"], ce=2,
                                    fixed_validation=record.validation)
        commit.publish_epoch_commit(writer, last, record, **model_args(runtime))
        writer.finish("INTERRUPTED")
    root = run_root(spec_run)
    with open_resume(spec_run) as live:
        assert live.audit.head.best_epoch == 0 and live.next_epoch == 2
        assert live.audit.head.best_checkpoint != live.audit.head.last_checkpoint
        assert_exact(dict(live.model.state_dict()), last["model_state"])
        assert_exact(live.optimizer.state_dict(), last["optimizer_state"])
        assert any(not torch.equal(last["model_state"][name], first["model_state"][name])
                   for name in last["model_state"])
        exports = tuple((root / "metrics" / name).read_bytes() for name in ("epochs.jsonl", "epochs.csv"))
    (root / "metrics/epochs.csv").write_bytes(b"partial output")
    with open_resume(spec_run):
        assert tuple((root / "metrics" / name).read_bytes() for name in ("epochs.jsonl", "epochs.csv")) == exports
    print("RESUME_EXPORT " + json.dumps({"best": 0, "last": 1, "epochs": 2,
                                          "hashes": [hashlib.sha256(raw).hexdigest() for raw in exports]}))


def test_cache_lock_failure_releases_writer_and_checks_lock_order(spec_run, monkeypatch):
    seed_run(spec_run)
    before, prior = immutable(spec_run), status(spec_run)
    opened = resume.open_training_data
    reached = []

    def checked(spec):
        with pytest.raises(resume.RunLockBusy):
            with lock_run(*paths(spec_run), repo_root=spec_run[-1]):
                pytest.fail("Acquired the writer recursively")
        reached.append(True)
        return opened(spec)

    monkeypatch.setattr(resume, "open_training_data", checked)
    with open_training_data(spec_run[3]):
        with pytest.raises((OSError, ValueError, RuntimeError)):
            with open_resume(spec_run):
                pytest.fail("Acquired the already held cache lock")
        with lock_run(*paths(spec_run), repo_root=spec_run[-1]):
            pass
    assert reached == [True]
    assert immutable(spec_run) == before and status(spec_run) == prior


def test_changed_authenticated_reference_blocks_resume(spec_run):
    seed_run(spec_run)
    reference_path = Path(spec_run[3].references)
    original_reference = reference_path.read_bytes()
    before, prior = immutable(spec_run), status(spec_run)
    try:
        reference_path.write_bytes(original_reference + b"\n")
        with pytest.raises(ValueError, match="SHA-256"):
            with open_resume(spec_run):
                pytest.fail("Untrusted reference accepted")
    finally:
        reference_path.write_bytes(original_reference)
    assert immutable(spec_run) == before and status(spec_run) == prior


@pytest.mark.parametrize("phase", list("ABCDEFGH"))
@pytest.mark.parametrize("kind", [OSError, KeyboardInterrupt])
def test_resume_fault_matrix(spec_run, monkeypatch, phase, kind):
    seed_run(spec_run)
    root = run_root(spec_run)
    prior, before, data = status(spec_run), immutable(spec_run), inventory(spec_run[3].root)
    failure = kind(f"fault {phase}")

    def barrier(point):
        if point == phase:
            raise failure

    with monkeypatch.context() as patch:
        if phase == "C":
            # The actual model load succeeds, then Adam load fails before loader restore.
            patch.setattr(torch.optim.Adam, "load_state_dict", lambda *_: (_ for _ in ()).throw(failure))
        elif phase == "E":
            # Let JSONL replace succeed, then fail CSV installation.
            replace_file = os.replace
            def replace_export(source, destination):
                if Path(destination).name == "epochs.csv":
                    raise failure
                replace_file(source, destination)
            patch.setattr(os, "replace", replace_export)
        else:
            patch.setattr(resume, "_barrier", barrier)
        with pytest.raises(kind) as raised:
            with open_resume(spec_run):
                pytest.fail("Fault swallowed")
        assert raised.value is failure
    preserve(before, immutable(spec_run))
    assert inventory(spec_run[3].root) == data
    with lock_run(*paths(spec_run), repo_root=spec_run[-1]), open_training_data(spec_run[3]):
        pass
    evidence = list((root / "state").glob("resume-*.json"))
    assert len(evidence) == int(phase in "FGH")
    new = status(spec_run)
    if phase == "H":
        assert new.attempt_id != prior.attempt_id
        assert new.state == ("FAILED" if kind is OSError else "INTERRUPTED")
    else:
        assert new == prior
    with open_resume(spec_run, allow_failed=True) as restored:
        assert restored.next_epoch == 0
    preserve(before, immutable(spec_run))
    print("RESUME_FAULT " + json.dumps({"phase": phase, "exception": kind.__name__, "status": new.state,
                                           "immutable": before, "data": data, "locks": True, "retry": True}))


def test_four_epoch_deterministic_resume(spec_run, tmp_path, monkeypatch):
    proposal, cfg, manifest, spec, repo = spec_run
    output = config.OutputConfig(str(tmp_path / "continuous"))
    cfg_a = replace(cfg, output=output)
    control = (replace(proposal, output=output), cfg_a, config.build_run_manifest(cfg_a, repo_root=repo), spec, repo)
    initial_rng = checkpoint.capture_rng_state()
    before_data = inventory(spec.root)
    accepted = []
    accept = EpochPass.accept

    def observe(current, batch):
        accept(current, batch)
        accepted.append(tuple((item.split, item.position, item.global_index) for item in batch.samples))

    monkeypatch.setattr(EpochPass, "accept", observe)
    continuous = []

    def represented(payload, record, decision):
        science = [(split.coverage, split.loss, split.metrics) for split in (record.train, record.validation)]
        state = {key: payload[key] for key in ("model_state", "optimizer_state", "global_step", "decision",
                                               "rng", "loader_generators")}
        result = (tuple(accepted), science, state, decision)
        accepted.clear()
        return result

    seed_run(control, epochs=4, end="COMPLETED", observe=lambda *args: continuous.append(represented(*args)))
    checkpoint.restore_rng_state(initial_rng)
    interrupted = []
    seed_run(spec_run, epochs=2, observe=lambda *args: interrupted.append(represented(*args)))
    for actual, expected in zip(interrupted, continuous[:2], strict=True):
        assert_exact(actual, expected)

    before = immutable(spec_run)
    with open_resume(spec_run) as live:
        preserve(before, immutable(spec_run))
        assert live.audit.head.generation == 2 and live.next_epoch == 2 and live.global_step == 6
        runtime = {"config": cfg, "manifest": manifest, "model": live.model,
                   "optimizer": live.optimizer, "loaders": live.loaders}
        decision, step = live.decision, live.global_step
        resume.restore_resume_rng(live)
        for expected in continuous[2:]:
            payload, record, decision = epoch(runtime, decision, step, attempt=live.attempt_id)
            step = payload["global_step"]
            commit.publish_epoch_commit(live.writer, payload, record, **model_args(runtime))
            assert_exact(represented(payload, record, decision), expected)
        final = commit.validate_commit_chain(live.writer, **model_args(runtime))
        assert final.head.generation == 4 and final.head.global_step == 12
        assert len(final.events) == 4 and final.head.best_epoch == continuous[-1][-1].best.epoch
        live.writer.finish("COMPLETED")
    preservable = {name: binding for name, binding in before.items() if name != "state/HEAD.json"}
    preserve(preservable, immutable(spec_run))
    assert inventory(spec.root) == before_data
    print("RESUME_DETERMINISM " + json.dumps({"epochs": 4, "restored_epochs": [2, 3], "steps": 12,
                                               "best_epoch": final.head.best_epoch, "data": before_data,
                                               "exact": True, "threads": torch.get_num_threads()}))


_CHILD = r"""
import json
import os
from pathlib import Path
import sys
import torch

from Source.TrainingConfig import decode_run_config
from Source import TrainingResume as resume

proposal_path, reference, repo, phase = sys.argv[1:]
proposal = decode_run_config(Path(proposal_path).read_bytes())
torch.set_num_threads(proposal.reproducibility.numeric.intraop_threads)

def barrier(point):
    if point == phase:
        print(json.dumps({"pid": os.getpid(), "phase": point}), flush=True)
        input()

resume._barrier = barrier
with resume.open_resumed_run(Path(proposal.output.runs_root), proposal.run_id, repo_root=Path(repo),
                             proposal=proposal, reference_sha256=reference) as live:
    if phase == "audit":
        print(json.dumps({"pid": os.getpid(), "attempt": live.attempt_id,
                          "previous": json.loads(live.evidence.read_bytes())["previous_status"],
                          "generation": live.audit.head.generation, "next_epoch": live.next_epoch,
                          "global_step": live.global_step}), flush=True)
"""


@pytest.mark.parametrize("phase", ["stale", "G", "H"])
def test_windows_subprocess_resume_and_hard_kill(spec_run, tmp_path, phase):
    seed_run(spec_run, end=None if phase == "stale" else "INTERRUPTED")
    proposal, _, _, spec, repo = spec_run
    prior = status(spec_run)
    before, data = immutable(spec_run), inventory(spec.root)
    proposal_path = tmp_path / "proposal.json"
    proposal_path.write_bytes(config.encode_run_config(proposal))
    command = [sys.executable, "-B", "-c", _CHILD, str(proposal_path), spec.reference_sha256, str(repo)]
    killed = None
    if phase != "stale":
        with subprocess.Popen([*command, phase], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as child:
            lines = queue.Queue()
            threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True).start()
            try:
                line = lines.get(timeout=90)
                assert line, child.stderr.read()
                barrier = json.loads(line)
                assert barrier["phase"] == phase
                os.kill(barrier["pid"], signal.SIGTERM)
                _, stderr = child.communicate(timeout=30)
                assert child.returncode == signal.SIGTERM, stderr
                killed = {"python_pid": barrier["pid"], "launcher_pid": child.pid, "exit": child.returncode}
            finally:
                if child.poll() is None:
                    child.communicate(input="release\n", timeout=30)
    stopped = status(spec_run)
    if phase == "H":
        assert stopped.state == "RUNNING" and stopped.pid == killed["python_pid"]
    else:
        assert stopped == prior
    preserve(before, immutable(spec_run))
    audit = subprocess.run([*command, "audit"], capture_output=True, text=True, timeout=90)
    assert audit.returncode == 0, audit.stderr
    observed = json.loads(audit.stdout)
    assert observed["generation"] == observed["next_epoch"] == observed["global_step"] == 0
    assert observed["previous"]["attempt_id"] == stopped.attempt_id
    assert observed["previous"]["state"] == stopped.state
    assert observed["attempt"] != stopped.attempt_id
    if killed is not None:
        assert observed["pid"] != killed["python_pid"]
    after = immutable(spec_run)
    preserve(before, after)
    assert inventory(spec.root) == data
    print("RESUME_PROCESS " + json.dumps({"phase": phase, "killed": killed, "audit": observed,
                                              "audit_exit": audit.returncode, "before": before,
                                              "after": after, "data": data, "locks": True}))
