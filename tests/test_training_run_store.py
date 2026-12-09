import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
from dataclasses import replace

import pytest

from source import TrainingConfig as config
from source import TrainingRunStore as store
from test_training_config import clean_git, monitoring_inputs, reference, resolved


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows writer lock")


@pytest.fixture
def run(resolved, clean_git):
    repo, _ = clean_git
    proposal = replace(resolved, output=config.OutputConfig(str(repo / "Runs")))
    manifest = config.build_run_manifest(proposal, repo_root=repo)
    return proposal, manifest, repo


def create(run):
    return store.create_run(run[0], run[1], repo_root=run[2])


def arguments(run):
    return Path(run[0].output.runs_root), run[0].run_id, {"repo_root": run[2]}


def invoke(function, run):
    root, run_id, kwargs = arguments(run)
    return function(root, run_id, **kwargs)


def inventory(layout):
    result = {}
    for path in (layout.root / "config.json", layout.root / "manifest.json", layout.status):
        payload = path.read_bytes()
        result[path.relative_to(layout.root).as_posix()] = [len(payload), hashlib.sha256(payload).hexdigest()]
    return result


def test_canonical_creation_and_no_overwrite(run):
    with create(run) as writer:
        layout = writer.definition.layout
        assert invoke(store.read_run, run) == writer.definition
        assert invoke(store.read_status, run).state == "CREATED"
        assert (layout.root / "config.json").read_bytes() == config.encode_resolved_run_config(run[0])
        assert (layout.root / "manifest.json").read_bytes() == config.encode_run_manifest(run[1])
        assert {path.name for path in layout.root.iterdir()} == {
            "config.json", "manifest.json", "state", "commits", "checkpoints", "records", "metrics", "attempts"
        }
        assert {path.name for path in layout.status.parent.iterdir()} == {"status.json", "writer.lock"}
        for name in ("commits", "checkpoints", "records", "metrics", "attempts"):
            assert not list((layout.root / name).iterdir())
        with pytest.raises(store.RunLockBusy):
            with invoke(store.lock_run, run):
                pytest.fail("Reentrant writer")
        before = inventory(layout)
    with pytest.raises(FileExistsError):
        with create(run):
            pytest.fail("Run overwritten")
    assert inventory(layout) == before


@pytest.mark.parametrize("field,value", [("run_id", "other-run"), ("resolved_config_sha256", "0" * 64)])
def test_manifest_binding(run, field, value):
    with pytest.raises(ValueError, match="does not bind"):
        with create((run[0], replace(run[1], **{field: value}), run[2])):
            pytest.fail("Unbound manifest")
    assert not arguments(run)[0].exists()


@pytest.mark.parametrize("name", ["../elsewhere", "AUX", "COM1", "run:ads", "run.", "run ", "a/b"])
def test_unsafe_run_and_attempt_ids(run, name):
    with pytest.raises(ValueError):
        with create((replace(run[0], run_id=name), run[1], run[2])):
            pytest.fail("Unsafe run")
    with create(run) as writer:
        with pytest.raises(ValueError, match="Unsafe attempt_id"):
            writer.start(name)


@pytest.mark.parametrize("name", ["source/runs", "cAcHe/runs", "Galaxy", "docs", ".git", "tests", "scripts"])
def test_repository_overlap(run, name):
    proposal = replace(run[0], output=config.OutputConfig(str(run[2] / name)))
    manifest = replace(run[1], resolved_config_sha256=config.resolved_config_sha256(proposal))
    with pytest.raises(ValueError, match="overlaps protected"):
        with store.create_run(proposal, manifest, repo_root=run[2]):
            pytest.fail("Protected output")


@pytest.mark.parametrize("field", ["root", "cache_dir", "quality_dir", "references", "cache_sibling"])
def test_data_overlap(run, field):
    data = run[0].data_identity.locations
    destination = str(Path(data.root) / "Cache/other") if field == "cache_sibling" else getattr(data, field)
    proposal = replace(run[0], output=config.OutputConfig(destination))
    manifest = run[1]
    if field in ("root", "cache_sibling"):
        manifest = replace(manifest, resolved_config_sha256=config.resolved_config_sha256(proposal))
    with pytest.raises(ValueError, match="overlaps protected"):
        with store.create_run(proposal, manifest, repo_root=run[2]):
            pytest.fail("Protected output")


def test_partial_initialization_is_retained_and_unusable(run, monkeypatch):
    publish = store._publish

    def fail(lease, path, payload, *, initial):
        if path.name == "manifest.json":
            with pytest.raises(ValueError):
                with invoke(store.lock_run, run):
                    pytest.fail("Partial initialization acquired")
            raise OSError("manifest injection")
        publish(lease, path, payload, initial=initial)

    monkeypatch.setattr(store, "_publish", fail)
    with pytest.raises(OSError, match="manifest injection"):
        with create(run):
            pytest.fail("Partial initialization accepted")
    root, run_id, _ = arguments(run)
    partial = root / run_id
    assert (partial / "state/writer.lock").is_file()
    assert not (partial / "state/status.json").exists()
    assert (partial / "config.json").read_bytes() == config.encode_resolved_run_config(run[0])
    assert invoke(store.diagnose_run, run).classification == "INVALID_OR_INCOMPLETE"
    with pytest.raises(FileExistsError):
        with create(run):
            pytest.fail("Partial run reused")


def test_case_alias(run):
    with create(run):
        pass
    root, run_id, kwargs = arguments(run)
    with pytest.raises(ValueError, match="Aliased run ID"):
        store.read_status(root, run_id.upper(), **kwargs)


def test_junction_in_ancestor_chain(run, tmp_path):
    with create(run):
        pass
    target, run_id, kwargs = arguments(run)
    alias = tmp_path / "junction"
    result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(alias), str(target.parent)],
                            capture_output=True, text=True, check=True)
    assert result.returncode == 0
    try:
        with pytest.raises(ValueError):
            store.read_status(alias / target.name, run_id, **kwargs)
    finally:
        alias.rmdir()


def test_symlink_run_is_rejected(run, tmp_path):
    with create(run) as writer:
        path = writer.definition.layout.root
    alias = path.parent / "alias"
    try:
        alias.symlink_to(path, target_is_directory=True)
    except OSError as error:
        if error.winerror == 1314:
            pytest.skip("WinError 1314: symbolic-link privilege unavailable")
        raise
    with pytest.raises(ValueError):
        store.read_status(path.parent, alias.name, repo_root=run[2])


@pytest.mark.parametrize("target", ["state/writer.lock", "state/status.json", "config.json", "manifest.json"])
def test_hardlinked_admin_file(run, tmp_path, target):
    with create(run) as writer:
        path = writer.definition.layout.root / target
    os.link(path, tmp_path / "hardlink")
    with pytest.raises(ValueError):
        with invoke(store.lock_run, run):
            pytest.fail("Hardlinked admin file accepted")


@pytest.mark.parametrize("directory", [False, True])
def test_missing_or_wrong_type_lock_not_recreated(run, directory):
    with create(run) as writer:
        lock = writer.definition.layout.writer_lock
    lock.unlink()
    if directory:
        lock.mkdir()
    with pytest.raises(ValueError):
        with invoke(store.lock_run, run):
            pytest.fail("Invalid lock accepted")
    assert lock.exists() == directory


def test_real_handle_mismatch(run, tmp_path, monkeypatch):
    with create(run):
        pass
    foreign = tmp_path / "foreign.lock"
    foreign.touch()
    original = Path.open

    def wrong_handle(path, *args, **kwargs):
        return original(foreign if path.name == "writer.lock" else path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", wrong_handle)
    with pytest.raises(ValueError, match="handle differ"):
        with invoke(store.lock_run, run):
            pytest.fail("Foreign handle used")


@pytest.mark.parametrize("terminal", ["COMPLETED", "INTERRUPTED", "FAILED"])
def test_lifecycle_and_diagnosis(run, terminal):
    with create(run) as writer:
        with pytest.raises(ValueError):
            writer.finish(terminal)
        running = writer.start("attempt-1")
        assert running.attempt_id == "attempt-1" and running.pid == os.getpid()
        assert invoke(store.diagnose_run, run).classification == "ACTIVE_RUNNING"
        with pytest.raises(ValueError):
            writer.start("attempt-2")
        with pytest.raises(ValueError):
            writer.finish("CREATED")
        with pytest.raises(ValueError):
            writer.finish("COMPLETED", error="illegal")
        ended = writer.finish(terminal, error="synthetic failure" if terminal == "FAILED" else None)
        with pytest.raises(ValueError):
            writer.finish(terminal)
    with pytest.raises(RuntimeError, match="closed"):
        writer.start("attempt-2")
    with pytest.raises(RuntimeError, match="closed"):
        writer.finish(terminal)
    assert invoke(store.read_status, run) == ended
    assert invoke(store.diagnose_run, run).classification == terminal
    with invoke(store.lock_run, run) as later:
        with pytest.raises(ValueError):
            later.start("attempt-2")
    assert not list((writer.definition.layout.root / "attempts").iterdir())


@pytest.mark.parametrize("exception", [RuntimeError, KeyboardInterrupt])
def test_exception_releases_lock(run, exception):
    with pytest.raises(exception):
        with create(run):
            raise exception("injected")
    with invoke(store.lock_run, run) as writer:
        assert writer.definition.layout.writer_lock.exists()


@pytest.mark.parametrize("invalid", [
    b'{"state":"CREATED","state":"RUNNING"}',
    b'{"state":NaN}',
    b"{}",
])
def test_strict_status_json(run, invalid):
    with create(run) as writer:
        path = writer.definition.layout.status
    path.write_bytes(invalid)
    assert invoke(store.diagnose_run, run).classification == "INVALID_OR_INCOMPLETE"
    with pytest.raises(ValueError):
        invoke(store.read_status, run)


@pytest.mark.parametrize("fault", ["write", "verify", "replace-before", "replace-after", "cleanup"])
def test_status_publication_failure(run, monkeypatch, fault):
    error = OSError(f"{fault} injection")
    with create(run) as writer:
        layout = writer.definition.layout
        before = inventory(layout)
        read = store._read_bytes
        replace_file = os.replace
        unlink = Path.unlink

        def verify(path):
            if path.suffix == ".tmp":
                raise error
            return read(path)

        def fail_fsync(_fd):
            raise error

        def swap(source, destination):
            if fault == "replace-after":
                replace_file(source, destination)
            raise error

        def fail_unlink(path, *args, **kwargs):
            if path.suffix == ".tmp":
                raise OSError("secondary cleanup injection")
            return unlink(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            if fault == "write":
                patch.setattr(os, "fsync", fail_fsync)
            elif fault == "verify":
                patch.setattr(store, "_read_bytes", verify)
            else:
                patch.setattr(os, "replace", swap)
            if fault == "cleanup":
                patch.setattr(Path, "unlink", fail_unlink)
            with pytest.raises(OSError) as raised:
                writer.start("attempt-1")
            assert raised.value is error
        after = inventory(layout)
        status = invoke(store.read_status, run)
        if fault == "replace-after":
            assert status.state == "RUNNING"
            assert after["state/status.json"] != before.pop("state/status.json")
            assert all(after[key] == value for key, value in before.items())
        else:
            assert status.state == "CREATED"
            assert after == before
        leftovers = list(layout.status.parent.glob("*.tmp"))
        if fault == "cleanup":
            assert "secondary cleanup injection" in error.__notes__[0]
            assert len(leftovers) == 1
        else:
            assert not leftovers
        assert not (layout.status.parent / "current.json").exists()


_CHILD = """
import json
import os
from pathlib import Path
import sys
from source.TrainingRunStore import diagnose_run, lock_run, RunLockBusy

mode, root, run_id, repo = sys.argv[1:]
args = Path(root), run_id
kwargs = {"repo_root": Path(repo)}
if mode == "contender":
    input()
    for phase in ("before", "after"):
        diagnosis = diagnose_run(*args, **kwargs)
        try:
            with lock_run(*args, **kwargs):
                result = "acquired"
        except RunLockBusy:
            result = "busy"
        print(json.dumps({"pid": os.getpid(), "lock": result, "diagnosis": diagnosis.classification}), flush=True)
        if phase == "before":
            input()
else:
    with lock_run(*args, **kwargs) as writer:
        if mode == "hold-running":
            writer.start("child-attempt")
        print(json.dumps({"pid": os.getpid(), "lock": "acquired"}), flush=True)
        input()
"""


def child_command(run, mode):
    root, run_id, kwargs = arguments(run)
    return [sys.executable, "-B", "-c", _CHILD, mode, str(root), run_id, str(kwargs["repo_root"])]


def start_child(run, mode):
    return subprocess.Popen(child_command(run, mode), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def barrier(process):
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
    return json.loads(lines.get(timeout=60))


@pytest.mark.parametrize("terminate", [False, True], ids=["normal", "terminate"])
def test_independent_windows_processes(run, terminate):
    with create(run) as writer:
        layout = writer.definition.layout
    before = inventory(layout)
    mode = "hold-running" if terminate else "hold-created"
    with start_child(run, mode) as holder, start_child(run, "contender") as contender:
        try:
            ready = barrier(holder)
            assert ready["lock"] == "acquired" and ready["pid"] > 0
            held = inventory(layout)
            contender.stdin.write("probe\n")
            contender.stdin.flush()
            blocked = barrier(contender)
            assert blocked["lock"] == "busy"
            assert blocked["pid"] > 0 and blocked["pid"] != ready["pid"]
            assert blocked["diagnosis"] == ("ACTIVE_RUNNING" if terminate else "CREATED")
            if terminate:
                assert invoke(store.read_status, run).pid == ready["pid"]
                # The Windows venv launcher can have a different PID from Python.
                os.kill(ready["pid"], signal.SIGTERM)
                holder.communicate(timeout=30)
                assert holder.returncode != 0
            else:
                _, stderr = holder.communicate(input="release\n", timeout=30)
                assert holder.returncode == 0, stderr
            stdout, stderr = contender.communicate(input="retry\n", timeout=30)
            assert contender.returncode == 0, stderr
            acquired = json.loads(stdout)
        finally:
            for process in (holder, contender):
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=30)
    assert acquired["lock"] == "acquired"
    assert acquired["pid"] == blocked["pid"]
    assert acquired["diagnosis"] == ("STALE_RUNNING" if terminate else "CREATED")
    if terminate:
        with invoke(store.lock_run, run) as later:
            with pytest.raises(ValueError, match="owned RUNNING"):
                later.finish("FAILED")
    assert inventory(layout) == held
    for name in ("config.json", "manifest.json"):
        assert held[name] == before[name]
    print("RUN_STORE_EVIDENCE " + json.dumps({
        "mode": mode, "holder": ready, "holder_exit": holder.returncode, "contender": blocked,
        "holder_launcher_pid": holder.pid, "contender_launcher_pid": contender.pid,
        "contender_exit": contender.returncode, "reacquired": acquired,
        "before": before, "while_held": held, "after": inventory(layout),
    }, sort_keys=True))
