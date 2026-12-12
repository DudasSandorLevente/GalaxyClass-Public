"""Windows application restart evidence, with hooks confined to test processes."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from source import TrainingCheckpoint as checkpoint, TrainingConfig as config
from source import TrainingEngine as engine, TrainingMetrics as metrics
from source.GalaxyGNN import GalaxyGNN
from source.TrainingRun import TensorBoardMode
from test_training_checkpoint import assert_exact
from test_training_config import make_config, monitoring_inputs, reference


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows console and writer lock")

_REPO = Path(__file__).resolve().parents[1]


# The file is generated outside the clean checkout. run_path executes the real
# script, including its __main__ branch and exit-code handling.
_HARNESS = r"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

repo, case, mode, action, point = sys.argv[1:]
repo, case = Path(repo), Path(case)
sys.path.insert(0, str(repo))
os.chdir(repo)

from scripts.graph_cache_integrity import reader_lock
from source import TrainingCommit as commit, TrainingConfig as config, TrainingEngine as engine
from source import TrainingLoaders as loaders, TrainingRun as monitor, TrainingTrainer as trainer
from source.GalaxyGNN import GalaxyGNN
from source.TrainingData import AuthenticatedBatchLoader, open_training_data
from source.TrainingRunStore import RunLockBusy, lock_run, read_status

cfg_path = case / "config.json"
cfg = config.load_run_config(cfg_path)
digest = (case / "reference-sha256.txt").read_text(encoding="ascii").strip()
spec = config.make_training_data_spec(cfg, reference_sha256=digest)
args = Path(cfg.output.runs_root), cfg.run_id
root = args[0] / args[1]

def emit(label, payload):
    print(label + " " + json.dumps(payload, sort_keys=True), flush=True)

def snapshot():
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "writer.lock":
            stat = path.stat()
            result[path.relative_to(root).as_posix()] = [
                stat.st_size, hashlib.sha256(path.read_bytes()).hexdigest(), stat.st_dev, stat.st_ino]
    return result

emit("PROCESS", {"pid": os.getpid(), "interpreter": sys.executable, "mode": mode, "action": action})

if mode in ("audit", "busy"):
    if mode == "busy":
        try:
            with lock_run(*args, repo_root=repo):
                raise AssertionError("Active run writer lock was free")
        except RunLockBusy:
            pass
        try:
            with reader_lock(Path(spec.cache_dir) / "_runs/writer.lock"):
                raise AssertionError("Active quality cache lock was free")
        except RuntimeError as error:
            assert isinstance(error.__cause__, OSError)
        emit("LOCKS", {"writer": "busy", "cache": "busy"})
    else:
        trainer.apply_training_numerics(cfg)
        with lock_run(*args, repo_root=repo) as writer, open_training_data(spec):
            mdl = GalaxyGNN()
            opt = engine.make_adam(mdl, cfg.training.adam)
            audit = commit.validate_commit_chain(writer, model=mdl, optimizer=opt)
            emit("AUDIT", {"locks": ["writer", "quality-cache"], "audit": asdict(audit),
                           "status": asdict(read_status(*args, repo_root=repo)), "files": snapshot()})
    sys.exit(0)

epoch = None
split = None
fired = False

def barrier(name, detail=None):
    global fired
    if point != name or fired:
        return
    fired = True
    head = commit.read_committed_head(*args, repo_root=repo)
    proof = {"pid": os.getpid(), "point": name, "epoch": epoch, "detail": detail,
             "head": asdict(head), "status": asdict(read_status(*args, repo_root=repo)),
             "files": snapshot()}
    temporary = case / "barrier.tmp"
    temporary.write_text(json.dumps(proof), encoding="utf-8")
    temporary.replace(case / "barrier.json")
    emit("BARRIER", {key: value for key, value in proof.items() if key != "files"})
    if mode == "manual":
        print(f"READY FOR CTRL+C [{point}] Python PID={os.getpid()}. Press physical Ctrl+C now.", flush=True)
    while True:
        time.sleep(0.1)

train = trainer.train_epoch
evaluate = trainer.evaluate_split
accept = loaders.EpochPass.accept
observe = monitor.SplitMonitor.observe
load = AuthenticatedBatchLoader.load
make_dataset = loaders.make_training_dataset
make_loader = loaders.DataLoader
forward = GalaxyGNN.forward
loop = trainer._epoch_loop
publish_event = monitor.RunMonitor.publish_accepted_epoch

def train_observed(model, loader, optimizer, loss, device, index, step, **kwargs):
    global epoch, split
    epoch, split = index, "train"
    if index == 0:
        barrier("A", {"initial_global_step": step, "before_train_iterator": True})
    if index == 2:
        barrier("restart", {"initial_global_step": step, "before_train_iterator": True})
    return train(model, loader, optimizer, loss, device, index, step, **kwargs)

def evaluate_observed(*args, **kwargs):
    global split
    split = "validation"
    return evaluate(*args, **kwargs)

def accept_observed(current, batch):
    accept(current, batch)
    assert split == current._split in ("train", "validation")
    emit("BATCH", {"epoch": epoch, "split": split,
                   "samples": [[item.position, item.global_index] for item in batch.samples]})

def telemetry(current, event):
    observe(current, event)
    if epoch == 0 and event.batch_index == 1:
        name = "B" if event.split == "train" else "C"
        barrier(name, {"split": event.split, "optimizer_step": event.global_step,
                       "accepted_batches": event.coverage.accepted_batches,
                       "complete": event.coverage.complete})

def guarded_load(self, name, batch_id):
    assert name == split in ("train", "validation")
    emit("DESERIALIZE", {"split": name, "batch_id": batch_id, "epoch": epoch})
    return load(self, name, batch_id)

def guarded_dataset(context, name, **kwargs):
    assert name in ("train", "validation")
    emit("DATASET", {"split": name})
    return make_dataset(context, name, **kwargs)

def guarded_loader(dataset, **kwargs):
    name = dataset.dataset.cache_dir.name
    assert name in ("train", "validation")
    emit("LOADER", {"split": name})
    return make_loader(dataset, **kwargs)

def guarded_forward(model, *args):
    assert split in ("train", "validation") and model.training is (split == "train")
    assert sum(parameter.numel() for parameter in model.parameters()) == 6954
    emit("FORWARD", {"split": split, "epoch": epoch})
    return forward(model, *args)

def publication(phase, stream=None):
    if epoch == 0 and phase in ("G", "H"):
        barrier("D" if phase == "G" else "E", {"transaction_boundary": phase})

def loop_observed(*args, **kwargs):
    result = loop(*args, **kwargs)
    barrier("F", {"stop_reason": result.stop_reason.value, "before_completed": True})
    return result

def event_observed(self, event):
    publish_event(self, event)
    if event.record.epoch == 0:
        barrier("C3", {"accepted_epoch": 0, "before_next_epoch": True})

trainer.train_epoch = train_observed
trainer.evaluate_split = evaluate_observed
loaders.EpochPass.accept = accept_observed
monitor.SplitMonitor.observe = telemetry
AuthenticatedBatchLoader.load = guarded_load
loaders.make_training_dataset = guarded_dataset
loaders.DataLoader = guarded_loader
GalaxyGNN.forward = guarded_forward
commit._barrier = publication
trainer._epoch_loop = loop_observed
monitor.RunMonitor.publish_accepted_epoch = event_observed

script = repo / "scripts/train_galaxy_gnn.py"
sys.argv = [str(script), action, "--config", str(cfg_path), "--reference-sha256", digest]
runpy.run_path(str(script), run_name="__main__")
"""


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _events(path, marker):
    prefix = marker + " "
    return [json.loads(line[len(prefix):]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith(prefix)]


def _inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "writer.lock":
            stat = path.stat()
            result[path.relative_to(root).as_posix()] = [
                stat.st_size, hashlib.sha256(path.read_bytes()).hexdigest(), stat.st_dev, stat.st_ino]
    return result


def _preserved(before, after, *, fixed_head):
    mutable = {"state/status.json", "metrics/epochs.jsonl", "metrics/epochs.csv"}
    if not fixed_head:
        mutable.add("state/HEAD.json")
    assert all(after.get(name) == binding for name, binding in before.items() if name not in mutable)


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=60).strip()


def _check_checkout(repo, source_head):
    assert _git(repo, "rev-parse", "HEAD") == source_head
    assert _git(repo, "status", "--porcelain", "--untracked-files=all") == ""
    assert _git(repo, "diff", "--cached", "--name-only") == ""


def _clone_pinned(source, checkout):
    source_head = _git(source, "rev-parse", "--verify", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", source_head)
    assert _git(source, "cat-file", "-t", source_head) == "commit"
    subprocess.run(["git", "clone", "--no-local", "--no-checkout", "--quiet", str(source), str(checkout)],
                   capture_output=True, check=True, timeout=120)
    _git(checkout, "checkout", "--detach", source_head)
    _check_checkout(checkout, source_head)
    return source_head


class _ProcessSuite:
    def __init__(self, evidence, data, tmp_path, *, checkout=None):
        self.evidence = evidence
        self.data = data
        self.data_before = _inventory(data.root)
        _json(evidence / "synthetic-inventory-before.json", self.data_before)
        if checkout is None:
            self.repo = evidence / "checkout"
            self.source_head = _clone_pinned(_REPO, self.repo)
        else:
            self.repo = checkout
            self.source_head = _git(checkout, "rev-parse", "HEAD")
            _check_checkout(checkout, self.source_head)
        _json(evidence / "source-checkout.json",
              {"source_head": self.source_head, "checkout_head": _git(self.repo, "rev-parse", "HEAD")})
        self.harness = evidence / "training_cli_harness.py"
        self.harness.write_text(_HARNESS, encoding="utf-8")
        base = make_config(tmp_path, data)
        numeric = replace(base.reproducibility.numeric, intraop_threads=1, interop_threads=1,
                          deterministic_algorithms=True, deterministic_warn_only=False,
                          float32_matmul_precision="highest", mkldnn_enabled=True, mkldnn_deterministic=True)
        self.base = replace(base, output=config.OutputConfig(str(evidence / "runs")),
                            reproducibility=replace(base.reproducibility, numeric=numeric),
                            training=replace(base.training, epoch_limit=4,
                                             early_stopping=config.EarlyStoppingConfig(False, None, None)),
                            monitoring=replace(base.monitoring, mode=TensorBoardMode.REQUIRED, batch_every=1))
        self._counter = 0

    def case(self, name):
        path = self.evidence / name
        path.mkdir()
        cfg = replace(self.base, run_id=name)
        assert replace(cfg, run_id=self.base.run_id) == self.base
        (path / "config.json").write_bytes(config.encode_run_config(cfg))
        (path / "reference-sha256.txt").write_text(self.data.reference_sha256 + "\n", encoding="ascii")
        return path

    def command(self, case, mode, action, point="-"):
        prefix = [sys.executable, "-B"]
        if mode == "direct":
            script = str(self.repo / "scripts/train_galaxy_gnn.py")
            if action == "status":
                return [*prefix, script, action, "--runs-root", self.base.output.runs_root, "--run-id", case.name]
            return [*prefix, script, action, "--config", str(case / "config.json"),
                    "--reference-sha256", self.data.reference_sha256]
        return [*prefix, str(self.harness), str(self.repo), str(case), mode, action, point]

    def _logs(self, case, action, command):
        self._counter += 1
        stem = case / f"{self._counter:02d}-{action}"
        _json(stem.with_suffix(".command.json"), {"argv": command, "cwd": str(self.repo)})
        return stem.with_suffix(".stdout.log"), stem.with_suffix(".stderr.log"), stem.with_suffix(".result.json")

    def process(self, case, mode, action, *, expected=0):
        command = self.command(case, mode, action)
        stdout, stderr, metadata = self._logs(case, action, command)
        started = time.monotonic()
        with stdout.open("wb") as out, stderr.open("wb") as err:
            result = subprocess.run(command, cwd=self.repo, stdout=out, stderr=err, timeout=150,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        processes = _events(stdout, "PROCESS")
        status_path = Path(self.base.output.runs_root) / case.name / "state/status.json"
        pid = processes[0]["pid"] if processes else None
        if mode == "direct" and action == "start" and status_path.exists():
            pid = json.loads(status_path.read_bytes())["pid"]
        _json(metadata, {"pid": pid, "exit_code": result.returncode, "seconds": time.monotonic() - started})
        assert result.returncode == expected, stderr.read_text(encoding="utf-8")
        return stdout

    def kill(self, case, point, *, lock_probe=False):
        command = self.command(case, "hard", "start", point)
        stdout, stderr, metadata = self._logs(case, "hard-kill", command)
        started = time.monotonic()
        with stdout.open("wb") as out, stderr.open("wb") as err:
            with subprocess.Popen(command, cwd=self.repo, stdout=out, stderr=err,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as proc:
                try:
                    marker = case / "barrier.json"
                    while not marker.is_file():
                        if proc.poll() is not None or time.monotonic() - started > 120:
                            pytest.fail(f"Barrier {point} not reached. See {stderr}")
                        time.sleep(0.05)
                    barrier = json.loads(marker.read_bytes())
                    assert barrier["point"] == point and barrier["pid"] > 0
                    if lock_probe:
                        self.process(case, "busy", "status")
                        diagnosis = self.process(case, "direct", "status")
                        assert json.loads(diagnosis.read_bytes())["lifecycle"]["classification"] == "ACTIVE_RUNNING"
                        rejection = self.process(case, "direct", "resume", expected=1)
                        assert "ACTIVE_RUNNING" in rejection.with_name(
                            rejection.name.replace(".stdout.", ".stderr.")).read_text(encoding="utf-8")
                        assert proc.poll() is None
                    os.kill(barrier["pid"], signal.SIGTERM)
                    assert proc.wait(timeout=30) == 15
                finally:
                    if proc.poll() is None:
                        processes = _events(stdout, "PROCESS")
                        if processes:
                            os.kill(processes[0]["pid"], signal.SIGTERM)
                        else:
                            proc.kill()
                        proc.wait(timeout=30)
        _json(metadata, {"launcher_pid": proc.pid, "python_pid": barrier["pid"], "exit_code": proc.returncode,
                         "method": "Windows TerminateProcess via os.kill(SIGTERM)", "seconds": time.monotonic() - started})
        return barrier, stdout, proc.pid

    def audit(self, case):
        stdout = self.process(case, "audit", "audit")
        proof, = _events(stdout, "AUDIT")
        proof["pid"] = _events(stdout, "PROCESS")[0]["pid"]
        root = Path(self.base.output.runs_root) / case.name
        manifest = config.decode_run_manifest((root / "manifest.json").read_bytes())
        assert manifest.source.git_head == self.source_head and manifest.source.clean
        return proof

    def check_data(self):
        assert _inventory(self.data.root) == self.data_before
        _check_checkout(self.repo, self.source_head)


def _read_science(root, proof, source_head):
    audit = proof["audit"]
    cfg = config.decode_resolved_run_config((root / "config.json").read_bytes())
    manifest = config.decode_run_manifest((root / "manifest.json").read_bytes())
    assert manifest.source.git_head == source_head and manifest.source.clean
    model = GalaxyGNN()
    optimizer = engine.make_adam(model, cfg.training.adam)
    states, records, events = [], [], []
    for generation, record in enumerate(audit["commits"]):
        assert record["generation"] == generation
        binding = record["checkpoint"]
        loaded = checkpoint.load_verified_checkpoint(
            root / binding["path"], expected_size=binding["size_bytes"], expected_sha256=binding["sha256"],
            config=cfg, manifest=manifest, model=model, optimizer=optimizer)
        states.append({key: loaded[key] for key in ("completed_epoch", "next_epoch", "global_step", "model_state",
                                                   "model_training", "optimizer_state", "optimizer_parameter_names",
                                                   "decision", "rng", "loader_generators", "sampler_seed")})
        if generation:
            metric_ref = record["metrics"]
            payload = (root / metric_ref["path"]).read_bytes()
            measured = metrics.decode_epoch_metrics(payload)
            assert measured.epoch == generation - 1
            assert (measured.initial_global_step, measured.next_global_step) == (3 * (generation - 1), 3 * generation)
            events.append(metrics.AcceptedEpochEvent(measured, metric_ref["sha256"], record["commit_id"]))
            records.append({
                "epoch": measured.epoch, "steps": measured.optimizer_steps,
                "initial": measured.initial_global_step, "next": measured.next_global_step,
                "gradient_norm": measured.grad_norm,
                "train": (measured.train.coverage, measured.train.loss, measured.train.metrics),
                "validation": (measured.validation.coverage, measured.validation.loss, measured.validation.metrics),
            })
        else:
            assert record["metrics"] is None and record["previous_commit"] is None
    return cfg, states, records, events


def _traces(log, accepted):
    batches = [item for item in _events(log, "BATCH") if item["epoch"] in accepted]
    forwards = [item for item in _events(log, "FORWARD") if item["epoch"] in accepted]
    for marker in ("DATASET", "LOADER", "DESERIALIZE", "BATCH", "FORWARD"):
        assert all(item["split"] in ("train", "validation") for item in _events(log, marker))
    assert [(item["epoch"], item["split"]) for item in batches] == [
        (item["epoch"], item["split"]) for item in forwards]
    for epoch in accepted:
        assert [item["split"] for item in batches if item["epoch"] == epoch] == ["train"] * 3 + ["validation"]
        assert any(len(item["samples"]) == 1 for item in batches if item["epoch"] == epoch)
    return batches


def _check_views(case, root, events):
    assert len(events) == 4
    expected_jsonl, expected_csv = case / "rebuilt.jsonl", case / "rebuilt.csv"
    metrics.rebuild_metrics_exports(events, jsonl_path=expected_jsonl, csv_path=expected_csv)
    exports = {}
    for actual, expected in ((root / "metrics/epochs.jsonl", expected_jsonl),
                             (root / "metrics/epochs.csv", expected_csv)):
        data = actual.read_bytes()
        assert data == expected.read_bytes()
        exports[actual.name] = hashlib.sha256(data).hexdigest()
    by_attempt = {}
    for event in events:
        by_attempt.setdefault(event.record.attempt_id, []).append(event.record)
    observed = {}
    for attempt in (root / "attempts").iterdir():
        event_dir = attempt / "tensorboard"
        assert event_dir.is_dir() and (attempt / "console.log").is_file()
        accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0, "images": 0}).Reload()
        planned = by_attempt.get(attempt.name, [])
        steps = [record.epoch for record in planned]
        for tag in ("epoch/train/loss/cross_entropy", "epoch/validation/metrics/macro_f1",
                    "epoch/train/grad_norm/mean"):
            actual_steps = [event.step for event in accumulator.Scalars(tag)] if tag in accumulator.Tags()["scalars"] else []
            if tag == "epoch/train/loss/cross_entropy":
                # An accepted HEAD may predate its monitor event if the writer dies at H.
                assert actual_steps == steps[:len(actual_steps)]
                observed[attempt.name] = {"accepted_steps": actual_steps}
            else:
                # A nonempty event was published completely when this prefix is present.
                assert actual_steps == observed[attempt.name]["accepted_steps"]
        tag = "epoch/validation/metrics/confusion_matrix"
        image_steps = [event.step for event in accumulator.Images(tag)] if tag in accumulator.Tags()["images"] else []
        assert image_steps == observed[attempt.name]["accepted_steps"]
        lr_tag = "step/optimizer/lr/group_0"
        provisional = [event.step for event in accumulator.Scalars(lr_tag)] if lr_tag in accumulator.Tags()["scalars"] else []
        observed[attempt.name]["provisional_steps"] = provisional
        observed[attempt.name]["confusion_images"] = image_steps
        for record in planned[:len(image_steps)]:
            assert set(range(record.initial_global_step + 1, record.next_global_step + 1)) <= set(provisional)
    _json(case / "views.json", {"exports": exports, "tensorboard": observed})
    return observed


def _write_manual_cases(suite):
    plan = {}
    for name, point in (("C1", "B"), ("C2", "C"), ("C3", "C3")):
        case = suite.case(name)
        plan[name] = {"argv": suite.command(case, "manual", "start", point), "point": point}
    _json(suite.evidence / "physical-plan.json", plan)
    script = r"""
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('C1','C2','C3')]
    [string] $Phase
)
$ErrorActionPreference = 'Stop'
$plan = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'physical-plan.json') | ConvertFrom-Json
$casePath = Join-Path $PSScriptRoot $Phase
$exitPath = Join-Path $casePath 'physical-exit.json'
$transcriptPath = Join-Path $casePath 'physical-console.txt'
if ((Test-Path -LiteralPath $exitPath) -or (Test-Path -LiteralPath (Join-Path $casePath 'barrier.json'))) {
    throw "This physical attempt already has evidence: $casePath"
}
$launchArgs = @($plan.$Phase.argv)
$arguments = @($launchArgs[1..($launchArgs.Count-1)])
$PSNativeCommandUseErrorActionPreference = $false
Start-Transcript -LiteralPath $transcriptPath -NoClobber | Out-Null
try {
    & $launchArgs[0] @arguments
    $physicalExit = $LASTEXITCODE
    @{phase=$Phase; exit_code=$physicalExit; recorded_at=(Get-Date).ToString('o')} |
        ConvertTo-Json | Out-File -LiteralPath $exitPath -NoClobber -Encoding utf8
    Write-Host "PHYSICAL RESULT $Phase LASTEXITCODE=$physicalExit"
} finally {
    Stop-Transcript | Out-Null
}
"""
    (suite.evidence / "Invoke-PhysicalCtrlC.ps1").write_text(script.lstrip(), encoding="utf-8")


def test_windows_trainer_cli_process_integration(monitoring_inputs, tmp_path):
    spec, _ = monitoring_inputs
    configured = os.environ.get("GALAXY_59909_EVIDENCE")
    evidence = Path(configured) if configured else Path(sys.prefix) / f"evidence-59909-{uuid4().hex}"
    evidence.mkdir(exist_ok=True)
    suite = _ProcessSuite(evidence, spec, tmp_path)
    runs = Path(suite.base.output.runs_root)
    direct = suite.case("continuous-direct")
    control = suite.case("continuous-observed")
    suite.process(direct, "direct", "start")
    direct_proof = suite.audit(direct)
    trace = suite.process(control, "trace", "start")
    control_proof = suite.audit(control)
    assert control_proof["status"]["state"] == direct_proof["status"]["state"] == "COMPLETED"
    science = _read_science(runs / control.name, control_proof, suite.source_head)
    direct_science = _read_science(runs / direct.name, direct_proof, suite.source_head)
    assert replace(direct_science[0], run_id=control.name) == science[0]
    assert_exact(direct_science[1:3], science[1:3])
    expected_samples = _traces(trace, range(4))
    assert all(len(steps["accepted_steps"]) == 4 for steps in
               _check_views(control, runs / control.name, science[3]).values())
    _check_views(direct, runs / direct.name, direct_science[3])
    _json(evidence / "source-environment.json", {
        "commit": suite.source_head, "manifest": json.loads((runs / direct.name / "manifest.json").read_bytes()),
        "control_config": json.loads((control / "config.json").read_bytes()),
        "observed_samples": expected_samples,
    })

    matrix = {}
    for point, generation in (("restart", 2), ("A", 0), ("B", 0), ("C", 0),
                              ("D", 0), ("E", 1), ("F", 4)):
        case = suite.case("restart" if point == "restart" else f"hard-{point}")
        barrier, earlier_trace, launcher = suite.kill(case, point, lock_probe=point == "B")
        observed = suite.audit(case)
        assert observed["pid"] != barrier["pid"]
        assert observed["status"] == barrier["status"] and observed["status"]["state"] == "RUNNING"
        head = observed["audit"]["head"]
        assert head == barrier["head"] and head["generation"] == generation
        assert len(observed["audit"]["events"]) == generation
        _preserved({name: value for name, value in barrier["files"].items() if not name.startswith("attempts/")},
                   observed["files"], fixed_head=True)
        suite.check_data()
        result = {"launcher_pid": launcher, "python_pid": barrier["pid"], "exit_code": 15,
                  "audit_pid": observed["pid"], "observed": observed}
        if point == "D":
            assert len(observed["audit"]["orphan_checkpoints"]) == 1
            assert len(observed["audit"]["orphan_metrics"]) == 1
            assert len(observed["audit"]["orphan_commits"]) == 1
            assert len(observed["audit"]["temporary_paths"]) == 1
        if point == "restart":
            status_log = suite.process(case, "direct", "status")
            diagnostic = json.loads(status_log.read_bytes())
            assert diagnostic["lifecycle"]["classification"] == "STALE_RUNNING"
            assert diagnostic["head"] == head
        if point == "F":
            suite.process(case, "direct", "resume", expected=1)
            rejected = suite.audit(case)
            assert rejected["files"] == observed["files"]
            assert rejected["status"] == observed["status"]
            result.update(resume_exit=1, terminal=True)
        else:
            later_trace = suite.process(case, "trace", "resume")
            finished = suite.audit(case)
            resumed_pid = _events(later_trace, "PROCESS")[0]["pid"]
            assert resumed_pid != barrier["pid"]
            assert finished["status"]["state"] == "COMPLETED" and finished["audit"]["head"]["global_step"] == 12
            assert finished["audit"]["head"]["generation"] == 4
            assert finished["audit"]["commits"][generation] == observed["audit"]["commits"][generation]
            _preserved(observed["files"], finished["files"], fixed_head=False)
            resumed = _read_science(runs / case.name, finished, suite.source_head)
            assert replace(resumed[0], run_id=control.name) == science[0]
            assert_exact(resumed[1:3], science[1:3])
            actual_samples = _traces(earlier_trace, range(generation)) + _traces(later_trace, range(generation, 4))
            assert actual_samples == expected_samples
            views = _check_views(case, runs / case.name, resumed[3])
            new_attempt = finished["status"]["attempt_id"]
            assert views[new_attempt]["accepted_steps"] == list(range(generation, 4))
            if point == "E":
                assert views[observed["status"]["attempt_id"]]["accepted_steps"] == []
            if point == "restart":
                assert views[observed["status"]["attempt_id"]]["accepted_steps"] == [0, 1]
            result.update(resume_exit=0, resume_pid=resumed_pid, after=finished, exact=True, samples=actual_samples)
        matrix[point] = result
        _json(evidence / f"result-{point}.json", result)
        print(f"APPLICATION_PROBE {point} generation={generation} pid={barrier['pid']} "
              f"audit={observed['pid']} resume_exit={result['resume_exit']}", flush=True)

    suite.check_data()
    _json(evidence / "synthetic-inventory-after.json", _inventory(spec.root))
    _json(evidence / "summary.json", {point: {name: result[name] for name in
          ("launcher_pid", "python_pid", "exit_code", "audit_pid", "resume_exit")} for point, result in matrix.items()})
    _write_manual_cases(suite)
    print(f"PHYSICAL_CASES_PREPARED {evidence}", flush=True)
