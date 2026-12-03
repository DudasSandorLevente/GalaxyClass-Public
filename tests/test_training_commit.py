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
from Source import TrainingEngine as engine, TrainingMetrics as metrics
from Source.TrainingDecisions import update_decision
from Source.TrainingRunStore import create_run, lock_run
from test_training_checkpoint import capture, codecs, initial, setup, targets
from test_training_config import clean_git, monitoring_inputs, reference
from test_training_engine_integration import inventory
from test_training_engine_observer import assert_rng, rng_snapshot


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows writer lock")


def model_args(runtime):
    return {key: runtime[key] for key in ("model", "optimizer")}


def make_run(runtime, repo):
    return create_run(runtime["config"], runtime["manifest"], repo_root=repo)


def epoch(runtime, state, step, *, fixed_validation=None, ce=None, attempt="attempt-1"):
    cfg = runtime["config"]
    model, optimizer, loaders = runtime["model"], runtime["optimizer"], runtime["loaders"]
    idx = 0 if state.completed_epoch is None else state.completed_epoch + 1
    loss, cpu = cfg.loss_origin.loss_spec, torch.device("cpu")
    trained = engine.train_epoch(model, loaders, optimizer, loss, cpu, idx, step)
    validation = engine.evaluate_split(model, loaders, loss, cpu)
    if fixed_validation is not None:
        validation = replace(validation, metrics=fixed_validation.metrics)
    if ce is not None:
        validation = replace(validation, loss=replace(
            validation.loss, cross_entropy=engine.LossTotal(ce * validation.accepted_samples,
                                                           validation.accepted_samples)))
    decision = update_decision(state, validation, cfg.training.early_stopping, epoch=idx,
                               epoch_limit=cfg.training.epoch_limit).state
    no_time = metrics.SplitRuntime(0, None, (), None)
    record = metrics.build_epoch_metrics(trained, validation, run_id=cfg.run_id, attempt_id=attempt,
                                         runtime=metrics.EpochRuntime(no_time, no_time, no_time))
    payload = capture(runtime, decision, trained.next_global_step)
    payload["attempt_id"] = attempt
    return payload, record, decision


def run_files(root):
    return {key: value for key, value in inventory(root).items() if key != "state/status.json"}


def assert_preserved(before, after, *, head_changes=False):
    for path, state in before.items():
        if not (path == "state/HEAD.json" and head_changes):
            assert after[path] == state


@pytest.mark.parametrize("reason,limit,patience", [("epoch_limit", 3, 10), ("early_stopping", 4, 2)])
def test_chain_best_multiple_attempts_and_exports(setup, clean_git, tmp_path, reason, limit, patience):
    cfg, manifest, context, spec = setup
    policy = config.EarlyStoppingConfig(True, patience, "0")
    cfg = replace(cfg, training=replace(cfg.training, early_stopping=policy, epoch_limit=limit))
    manifest = replace(manifest, resolved_config_sha256=config.resolved_config_sha256(cfg))
    runtime = targets((cfg, manifest, context, spec))
    params = model_args(runtime)
    repo = clean_git[0]
    with make_run(runtime, repo) as writer:
        writer.start("attempt-1")
        root = writer.definition.layout.root
        state = initial(runtime)
        first = commit.publish_initial_commit(writer, capture(runtime, state, 0), **params)
        assert first.generation == 0 and first.best_checkpoint is None
        assert commit.validate_commit_chain(writer, **params).events == ()
        payload, record, state = epoch(runtime, state, 0, ce=2)
        first_event = commit.publish_epoch_commit(writer, payload, record, **params)
        initial_val = record.validation
        writer.finish("INTERRUPTED")

    # Controlled second-attempt fixture. Recovery/ownership remains outside this API.
    from Source import TrainingRunStore as store
    with lock_run(root.parent, root.name, repo_root=repo) as writer:
        status = store._read_status(writer.definition.layout)
        updated = replace(status, state="RUNNING", attempt_id="attempt-2", pid=os.getpid())
        store._publish(writer._lease, writer.definition.layout.status, store._status_bytes(updated), initial=False)
        writer._owned_attempt = "attempt-2"
        # Freeze the scientific validation matrix to force an exact F1 tie.
        payload, record, state = epoch(runtime, state, payload["global_step"],
                                        ce=1, fixed_validation=initial_val, attempt="attempt-2")
        rng = rng_snapshot()
        second = commit.publish_epoch_commit(writer, payload, record, **params)
        assert_rng(rng)
        second_head = commit.read_committed_head(root.parent, root.name, repo_root=repo)
        assert second_head.best_checkpoint == second_head.last_checkpoint
        payload, record, state = epoch(runtime, state, payload["global_step"], ce=2,
                                        fixed_validation=initial_val, attempt="attempt-2")
        third = commit.publish_epoch_commit(writer, payload, record, **params)
        orphan = root / "records" / ("a" * 32 + ".json")
        orphan.write_bytes(metrics.encode_epoch_metrics(record))
        audit = commit.validate_commit_chain(writer, **params)
        assert audit.events == (first_event, second, third)
        assert audit.head.best_checkpoint == second_head.best_checkpoint
        assert audit.head.best_epoch == 1 and audit.commits[-1].stop_reason == reason
        assert audit.orphan_metrics == (orphan.relative_to(root).as_posix(),)
        assert [event.record.attempt_id for event in audit.events] == ["attempt-1", "attempt-2", "attempt-2"]
        for event in audit.events:
            path = root / "records" / (event.commit_id + ".json")
            assert path.read_bytes() == metrics.encode_epoch_metrics(event.record)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == event.record_sha256
        with pytest.raises(ValueError):
            commit.publish_epoch_commit(writer, payload, record, **params)
        events = commit.read_accepted_epoch_events(writer, **params)
        jsonl, csv = root / "metrics/epochs.jsonl", root / "metrics/epochs.csv"
        metrics.rebuild_metrics_exports(events, jsonl_path=jsonl, csv_path=csv)
        control_jsonl, control_csv = tmp_path / "control.jsonl", tmp_path / "control.csv"
        metrics.rebuild_metrics_exports((first_event, second, third),
                                        jsonl_path=control_jsonl, csv_path=control_csv)
        assert jsonl.read_bytes() == control_jsonl.read_bytes()
        assert csv.read_bytes() == control_csv.read_bytes()
        assert len(jsonl.read_bytes().splitlines()) == 3
        print("COMMIT_EXPORT " + json.dumps({"reason": reason, "epochs": len(events),
                                             "jsonl": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
                                             "csv": hashlib.sha256(csv.read_bytes()).hexdigest()}))


@pytest.mark.parametrize("phase", list("ABCDEFGHI"))
@pytest.mark.parametrize("exception", [OSError, KeyboardInterrupt])
def test_real_publication_fault_matrix(setup, clean_git, monkeypatch, phase, exception):
    runtime = targets(setup)
    params = model_args(runtime)
    data = inventory(setup[3].root)
    with make_run(runtime, clean_git[0]) as writer:
        writer.start("attempt-1")
        state = initial(runtime)
        commit.publish_initial_commit(writer, capture(runtime, state, 0), **params)
        payload, record, _ = epoch(runtime, state, 0)
        root = writer.definition.layout.root
        before = run_files(root)
        failure = exception(f"injected {phase}")

        def barrier(point, stream=None):
            if point == phase:
                if stream is not None:
                    stream.write(b"partial payload")
                    stream.flush()
                raise failure

        with monkeypatch.context() as patch:
            patch.setattr(commit, "_barrier", barrier)
            with pytest.raises(exception) as raised:
                commit.publish_epoch_commit(writer, payload, record, **params)
            assert raised.value is failure
        after = run_files(root)
        changed = phase in "HI"
        assert_preserved(before, after, head_changes=changed)
        assert (after["state/HEAD.json"] != before["state/HEAD.json"]) is changed
        audit = commit.validate_commit_chain(writer, **params)
        assert audit.head.generation == int(changed)
        assert len(audit.events) == int(changed)
        assert not audit.temporary_paths
        if not changed:
            assert len(audit.orphan_checkpoints) == int(phase in "CDEFG")
            assert len(audit.orphan_metrics) == int(phase in "DEFG")
            assert len(audit.orphan_commits) == int(phase in "EFG")
        assert inventory(setup[3].root) == data
    with lock_run(root.parent, root.name, repo_root=clean_git[0]) as reopened:
        assert commit.validate_commit_chain(reopened, **params) == audit
    print("COMMIT_FAULT " + json.dumps({
        "phase": phase, "exception": exception.__name__, "generation": audit.head.generation,
        "previous_head": before["state/HEAD.json"], "current_head": after["state/HEAD.json"],
        "orphans": [audit.orphan_checkpoints, audit.orphan_metrics, audit.orphan_commits],
        "preserved": True, "lock_reacquired": True,
    }))


def test_checkpoint_temp_safe_load_failure_and_retrial(setup, clean_git, monkeypatch):
    runtime = targets(setup)
    params = model_args(runtime)
    with make_run(runtime, clean_git[0]) as writer:
        root = writer.definition.layout.root
        writer.start("attempt-1")
        payload = capture(runtime, initial(runtime), 0)
        def corrupt(phase, _stream=None):
            if phase == "B":
                temp, = (root / "checkpoints").glob("*.tmp")
                raw = temp.read_bytes()
                temp.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with monkeypatch.context() as patch:
            patch.setattr(commit, "_barrier", corrupt)
            with pytest.raises(ValueError, match="SHA-256"):
                commit.publish_initial_commit(writer, payload, **params)
        assert commit.validate_commit_chain(writer, **params).head is None
        assert not list((root / "checkpoints").iterdir())
        commit.publish_initial_commit(writer, payload, **params)
        with pytest.raises(ValueError, match="absent HEAD"):
            commit.publish_initial_commit(writer, payload, **params)


@pytest.mark.parametrize("kind", ["head-schema", "head-duplicate", "head-too-large", "head-mismatch",
                                 "missing-commit", "commit-digest", "checkpoint-size", "checkpoint-digest",
                                 "metrics-size", "metrics-digest", "generation", "cycle", "orphan-best",
                                 "manifest", "hardlink"])
def test_chain_audit_rejects_tampering(setup, clean_git, kind):
    runtime = targets(setup)
    params = model_args(runtime)
    with make_run(runtime, clean_git[0]) as writer:
        root = writer.definition.layout.root
        writer.start("attempt-1")
        state = initial(runtime)
        commit.publish_initial_commit(writer, capture(runtime, state, 0), **params)
        payload, record, _ = epoch(runtime, state, 0)
        commit.publish_epoch_commit(writer, payload, record, **params)
        head_path = root / "state/HEAD.json"
        head = json.loads(head_path.read_bytes())
        current_path = root / head["commit"]["path"]
        current = json.loads(current_path.read_bytes())

        def raw_json(path, value):
            raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
            path.write_bytes(raw)
            return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                    "size_bytes": len(raw)}

        if kind == "head-schema":
            head["schema_version"] = True
        elif kind == "head-duplicate":
            head_path.write_bytes(head_path.read_bytes().replace(b'"schema_version":1',
                                                                 b'"schema_version":1,"schema_version":1'))
        elif kind == "head-too-large":
            head_path.write_bytes(b" " * (commit.MAX_HEAD_BYTES + 1))
        elif kind == "head-mismatch":
            head["global_step"] += 1
        elif kind == "missing-commit":
            (root / current["previous_commit"]["path"]).rename(root / "commits/missing.fixture")
        elif kind == "commit-digest":
            head["commit"]["sha256"] = "0" * 64
        elif kind == "cycle":
            current["previous_commit"] = head["commit"]
        elif kind == "orphan-best":
            orphan = root / "checkpoints" / ("a" * 32 + ".pt")
            orphan.write_bytes((root / current["checkpoint"]["path"]).read_bytes())
            current["best_checkpoint"] = {**current["checkpoint"], "path": orphan.relative_to(root).as_posix()}
            head["best_checkpoint"] = current["best_checkpoint"]
        elif kind == "manifest":
            current["manifest_sha256"] = "0" * 64
        elif kind == "hardlink":
            os.link(current_path, root / "commits/alias.fixture")
        elif kind == "generation":
            current.update(generation=2, completed_epoch=1, next_epoch=2)
        else:
            object_name, detail = kind.split("-")
            key = "sha256" if detail == "digest" else "size_bytes"
            current[object_name][key] = "0" * 64 if key == "sha256" else current[object_name][key] + 1
        if kind in {"cycle", "orphan-best", "manifest", "generation", "checkpoint-size",
                    "checkpoint-digest", "metrics-size", "metrics-digest"}:
            head["commit"] = raw_json(current_path, current)
        if kind not in {"head-duplicate", "head-too-large"}:
            raw_json(head_path, head)
        with pytest.raises((ValueError, FileNotFoundError)):
            commit.validate_commit_chain(writer, **params)


def test_writer_ownership_and_no_overwrite(setup, clean_git, monkeypatch):
    runtime = targets(setup)
    params = model_args(runtime)
    payload = capture(runtime, initial(runtime), 0)
    with pytest.raises(ValueError, match="active TrainingRunStore"):
        commit.publish_initial_commit(None, payload, **params)
    with make_run(runtime, clean_git[0]) as writer:
        with pytest.raises(ValueError, match="RUNNING attempt"):
            commit.publish_initial_commit(writer, payload, **params)
        writer.start("attempt-1")
        with pytest.raises(ValueError, match="RUNNING attempt"):
            commit.publish_initial_commit(writer, {**payload, "attempt_id": "foreign"}, **params)
        root = writer.definition.layout.root
        collision = root / "checkpoints" / ("a" * 32 + ".pt")
        collision.write_bytes(b"preserve")
        monkeypatch.setattr(commit, "uuid4", lambda: type("ID", (), {"hex": "a" * 32})())
        with pytest.raises((ValueError, FileExistsError)):
            commit.publish_initial_commit(writer, payload, **params)
        assert collision.read_bytes() == b"preserve"
        assert commit.validate_commit_chain(writer, **params).head is None
    with pytest.raises(RuntimeError, match="closed"):
        commit.publish_initial_commit(writer, payload, **params)


@pytest.mark.parametrize("kind", ["run", "attempt", "epoch", "step", "identity", "decision"])
def test_candidate_semantics_before_any_publication(setup, clean_git, kind):
    runtime = targets(setup)
    params = model_args(runtime)
    with make_run(runtime, clean_git[0]) as writer:
        writer.start("attempt-1")
        state = initial(runtime)
        commit.publish_initial_commit(writer, capture(runtime, state, 0), **params)
        payload, record, decision = epoch(runtime, state, 0)
        if kind == "run":
            record = replace(record, run_id="different-run")
        elif kind == "attempt":
            record = replace(record, attempt_id="different-attempt")
        elif kind == "epoch":
            record = replace(record, epoch=1)
        elif kind == "step":
            record = replace(record, initial_global_step=1, next_global_step=record.next_global_step + 1)
        elif kind == "identity":
            payload["data_identity"]["reference_id"] = "different-data"
        else:
            # A structurally valid but scientifically wrong checkpoint decision.
            payload["decision"]["best"]["cross_entropy"] = decision.best.cross_entropy + 1.0
        root = writer.definition.layout.root
        before = run_files(root)
        with pytest.raises(ValueError):
            commit.publish_epoch_commit(writer, payload, record, **params)
        assert run_files(root) == before


def test_windows_junction_object_directory_rejected(setup, clean_git, tmp_path):
    runtime = targets(setup)
    params = model_args(runtime)
    with make_run(runtime, clean_git[0]) as writer:
        writer.start("attempt-1")
        commit.publish_initial_commit(writer, capture(runtime, initial(runtime), 0), **params)
        directory = writer.definition.layout.root / "checkpoints"
        original = tmp_path / "genuine"
        directory.rename(original)
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(directory), str(original)],
                       capture_output=True, check=True)
        try:
            with pytest.raises(ValueError, match="linked path"):
                commit.validate_commit_chain(writer, **params)
        finally:
            directory.rmdir()
            original.rename(directory)


def test_replace_succeeds_then_raises_and_next_append_reaudits(setup, clean_git, monkeypatch):
    runtime = targets(setup)
    params = model_args(runtime)
    replace_file = os.replace
    with make_run(runtime, clean_git[0]) as writer:
        writer.start("attempt-1")
        state = initial(runtime)
        commit.publish_initial_commit(writer, capture(runtime, state, 0), **params)
        payload, record, state = epoch(runtime, state, 0)
        failure = OSError("replacement completed but caller got an error")

        def replace_then_raise(source, destination):
            replace_file(source, destination)
            if destination.name == "HEAD.json":
                raise failure

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", replace_then_raise)
            with pytest.raises(OSError) as raised:
                commit.publish_epoch_commit(writer, payload, record, **params)
            assert raised.value is failure
        assert writer._commit_tip.head.generation == 0
        payload, record, state = epoch(runtime, state, payload["global_step"])
        commit.publish_epoch_commit(writer, payload, record, **params)
        audit = commit.validate_commit_chain(writer, **params)
        assert audit.head.generation == 2 and len(audit.events) == 2
        assert not audit.orphan_checkpoints and not audit.temporary_paths


_CHILD = r"""
import hashlib
import json
import os
from pathlib import Path
import sys
from dataclasses import asdict

from Source import TrainingCheckpoint as checkpoint, TrainingCommit as commit
from Source import TrainingConfig as config, TrainingEngine as engine, TrainingMetrics as metrics
from Source.GalaxyGNN import GalaxyGNN
from Source.TrainingRunStore import create_run, lock_run

folder, repo = map(Path, sys.argv[1:3])
mode, phase = sys.argv[3:]
cfg = config.decode_resolved_run_config((folder / "config.json").read_bytes())
manifest = config.decode_run_manifest((folder / "manifest.json").read_bytes())
model = GalaxyGNN()
optimizer = engine.make_adam(model, cfg.training.adam)
params = {"model": model, "optimizer": optimizer}
root = Path(cfg.output.runs_root) / cfg.run_id

def inventory():
    return {path.relative_to(root).as_posix(): [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
            for path in root.rglob("*") if path.is_file() and path.name not in ("writer.lock", "status.json")}

def load(name):
    path = folder / name
    raw = path.read_bytes()
    return checkpoint.load_verified_checkpoint(
        path, expected_size=len(raw), expected_sha256=hashlib.sha256(raw).hexdigest(),
        config=cfg, manifest=manifest, **params)

if mode == "audit":
    with lock_run(root.parent, root.name, repo_root=repo) as writer:
        audit = commit.validate_commit_chain(writer, **params)
        print(json.dumps({"pid": os.getpid(), "audit": asdict(audit), "inventory": inventory()}), flush=True)
else:
    boot = load("bootstrap.pt")
    candidate = None if mode == "bootstrap" else load("epoch.pt")
    record = None if candidate is None else metrics.decode_epoch_metrics((folder / "epoch.json").read_bytes())
    with create_run(cfg, manifest, repo_root=repo) as writer:
        writer.start("attempt-1")
        if candidate is not None:
            commit.publish_initial_commit(writer, boot, **params)
        before = inventory()

        def barrier(point, stream=None):
            if point == phase:
                print(json.dumps({"pid": os.getpid(), "phase": point, "before": before,
                                  "at_barrier": inventory()}), flush=True)
                input()
        commit._barrier = barrier
        if candidate is None:
            commit.publish_initial_commit(writer, boot, **params)
        else:
            commit.publish_epoch_commit(writer, candidate, record, **params)
"""


@pytest.mark.parametrize("mode,phase", [
    ("bootstrap", "C"), ("epoch", "C"), ("epoch", "D"), ("epoch", "E"), ("epoch", "G"), ("epoch", "H"),
])
def test_windows_hard_kill_and_independent_audit(setup, clean_git, tmp_path, mode, phase):
    cfg, manifest, _, spec = setup
    runtime = targets(setup)
    state = initial(runtime)
    bootstrap = capture(runtime, state, 0)
    source = tmp_path / "subprocess-input"
    source.mkdir()
    (source / "config.json").write_bytes(config.encode_resolved_run_config(cfg))
    (source / "manifest.json").write_bytes(config.encode_run_manifest(manifest))
    (source / "bootstrap.pt").write_bytes(checkpoint.encode_checkpoint(bootstrap, **codecs(runtime)))
    if mode == "epoch":
        payload, record, _ = epoch(runtime, state, 0)
        (source / "epoch.pt").write_bytes(checkpoint.encode_checkpoint(payload, **codecs(runtime)))
        (source / "epoch.json").write_bytes(metrics.encode_epoch_metrics(record))
    data = inventory(spec.root)
    command = [sys.executable, "-B", "-c", _CHILD, str(source), str(clean_git[0])]
    with subprocess.Popen([*command, mode, phase], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as child:
        messages = queue.Queue()
        threading.Thread(target=lambda: messages.put(child.stdout.readline()), daemon=True).start()
        try:
            line = messages.get(timeout=90)
            assert line, child.stderr.read()
            barrier = json.loads(line)
            assert barrier["phase"] == phase and barrier["pid"] > 0
            os.kill(barrier["pid"], signal.SIGTERM)
            _, stderr = child.communicate(timeout=30)
            assert child.returncode == signal.SIGTERM, stderr
        finally:
            if child.poll() is None:
                child.communicate(input="release\n", timeout=30)
    independent = subprocess.run([*command, "audit", phase], capture_output=True, text=True, timeout=90)
    assert independent.returncode == 0, independent.stderr
    proof = json.loads(independent.stdout)
    assert proof["pid"] != barrier["pid"]
    before, after = barrier["before"], proof["inventory"]
    assert after == barrier["at_barrier"]
    changed = phase == "H"
    assert_preserved(before, after, head_changes=changed)
    audit = proof["audit"]
    if mode == "bootstrap":
        assert audit["head"] is None and not audit["events"]
    else:
        assert audit["head"]["generation"] == int(changed)
        assert len(audit["events"]) == int(changed)
        assert (after["state/HEAD.json"] != before["state/HEAD.json"]) is changed
    assert len(audit["orphan_checkpoints"]) == int(not changed)
    assert len(audit["orphan_metrics"]) == int(phase in "DEG")
    assert len(audit["orphan_commits"]) == int(phase in "EG")
    assert len(audit["temporary_paths"]) == int(phase == "G")
    assert inventory(spec.root) == data
    print("COMMIT_HARD_KILL " + json.dumps({
        "mode": mode, "phase": phase, "python_pid": barrier["pid"], "launcher_pid": child.pid,
        "exit_code": child.returncode, "audit_pid": proof["pid"], "audit_exit": independent.returncode,
        "before": before, "after": after, "head": audit["head"], "accepted_paths": audit["accepted_paths"],
        "orphans": [audit["orphan_checkpoints"], audit["orphan_metrics"], audit["orphan_commits"]],
        "temporary": audit["temporary_paths"], "data_inventory": data,
    }))
