import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import shutil
import signal
import subprocess
import struct
import sys
import time

import pytest

from source import TrainingConfig as config
from source.EvaluationCompatibility import EVALUATOR_NUMERIC_PROFILE
from source.EvaluationModel import EvaluationRunReference
from source.EvaluationReport import decode_evaluation_report, encode_evaluation_report
from evaluation_process_worker import inventory, record, science
from test_training_cli_process_integration import _check_checkout, _clone_pinned
from test_training_config import make_config
from test_training_monitoring_integration import monitoring_inputs
from test_validate_graph_cache import reference


REPO = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("evaluation_process_worker.py")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Processes:
    def __init__(self, base, repo, plan):
        self.base, self.repo, self.plan = base, repo, plan

    def case(self, name):
        case = self.base / name
        case.mkdir()
        return case

    def command(self, case, mode, point):
        if mode == "direct":
            plan = load(self.plan)
            refs = load(Path(plan["refs"]))
            output = case / "output" if point == "-" else Path(point)
            return [sys.executable, "-B", str(self.repo / "scripts/evaluate_galaxy_gnn.py"), "evaluate",
                    "--runs-root", plan["runs"], "--run-id", plan["run_id"], "--output-root", str(output),
                    "--batch-size", "3", "--reference-sha256", plan["data_sha"],
                    "--manifest-sha256", refs["manifest_sha256"], "--head-sha256", refs["head_sha256"],
                    "--best-checkpoint-sha256", refs["best_checkpoint_sha256"]]
        return [sys.executable, "-B", str(WORKER), str(self.plan), str(case), mode, point]

    @contextmanager
    def launch(self, case, mode, point="-"):
        argv = self.command(case, mode, point)
        record(case / "command.json", dict(argv=argv, cwd=str(self.repo)))
        environment = dict(os.environ, PYTHONIOENCODING="utf-8")
        environment.pop("PYTHONPATH", None)
        start = time.monotonic()
        with (case / "stdout.log").open("xb") as out, (case / "stderr.log").open("xb") as err:
            with subprocess.Popen(argv, cwd=self.repo, stdout=out, stderr=err, env=environment) as process:
                try:
                    yield process
                finally:
                    marker = case / "process.json"
                    pid = load(marker)["pid"] if marker.is_file() else None
                    if process.poll() is None:
                        if pid is not None:
                            os.kill(pid, signal.SIGTERM)
                        else:
                            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                           capture_output=True, timeout=20)
                        process.wait(timeout=30)
                    record(case / "exit.json", dict(launcher_pid=process.pid, pid=pid,
                                                   exit_code=process.returncode, elapsed=time.monotonic() - start))

    def barrier(self, process, case, point):
        deadline = time.monotonic() + 120
        marker = case / "barrier.json"
        while not marker.is_file():
            assert process.poll() is None and time.monotonic() < deadline, f"Barrier {point}: {case / 'stderr.log'}"
            time.sleep(0.05)
        value = load(marker)
        assert value["point"] == point and value["pid"] == load(case / "process.json")["pid"]
        return value

    def run(self, case, mode, point="-", expect=0):
        with self.launch(case, mode, point) as process:
            assert process.wait(timeout=120) == expect, (case / "stderr.log").read_text(encoding="utf-8")
        return load(case / "exit.json")

    def probe(self, name, run, cache):
        case = self.case(name)
        self.run(case, "probe")
        assert load(case / "locks.json") == dict(run=run, cache=cache)

    def verify_report(self, case, *, output=None):
        summary = load(case / "stdout.log")
        assert summary["result"] == "PASS"
        path = Path(summary["report_path"])
        assert path.is_relative_to(case / "output" if output is None else output)
        raw = path.read_bytes()
        assert len(raw) == summary["report_size_bytes"] and sha(path) == summary["report_sha256"]
        result = decode_evaluation_report(raw)
        assert encode_evaluation_report(result) == raw
        assert result.model.best_checkpoint != result.model.last_checkpoint
        assert result.coverage[:5] == (5, 5, 5, 2, 2)
        assert result.run.external_reference == EvaluationRunReference(**load(Path(load(self.plan)["refs"])))
        return path, result


@pytest.mark.skipif(sys.platform != "win32", reason="Windows evaluator process and byte-range locks")
@pytest.mark.parametrize("monitoring_inputs", ["evaluation_process"], indirect=True)
def test_windows_evaluator_process_integration(monitoring_inputs, tmp_path):
    spec, _ = monitoring_inputs
    base = Path(os.environ["GALAXY_60007_EVIDENCE"]) if "GALAXY_60007_EVIDENCE" in os.environ else tmp_path / "process"
    base.mkdir(exist_ok=True)
    workspace = base / "manual"
    workspace.mkdir()
    repo = workspace / "checkout"
    head = _clone_pinned(REPO, repo)
    data = workspace / "input"
    original = inventory(spec.root)
    shutil.copytree(spec.root, data)
    copied = inventory(data)
    assert {k: v[:2] for k, v in original.items()} == {k: v[:2] for k, v in copied.items()}
    assert all(original[k][2:] != copied[k][2:] for k in copied)
    spec = replace(spec, root=data, references=data / spec.references.relative_to(spec.root))
    proposal = make_config(workspace, spec)
    proposal = replace(proposal, training=replace(proposal.training, epoch_limit=2,
                       early_stopping=config.EarlyStoppingConfig(False, None, None)),
                       reproducibility=replace(proposal.reproducibility, numeric=EVALUATOR_NUMERIC_PROFILE))
    config_path = workspace / "config.json"
    config_path.write_bytes(config.encode_run_config(proposal))
    baseline = workspace / "inventory.json"
    references = workspace / "run-reference.json"
    plan_path = workspace / "plan.json"
    run_root = Path(proposal.output.runs_root) / proposal.run_id
    plan = dict(repo=str(repo), head=head, data=str(data), cache=proposal.data.cache_dir,
                data_sha=spec.reference_sha256, runs=proposal.output.runs_root, run_id=proposal.run_id,
                refs=str(references), inventory=str(baseline), config=str(config_path))
    record(plan_path, plan)
    record(base / "checkout.json", dict(source_head=head, checkout_head=head, clean=True, staged=False))
    record(base / "fixture-copy.json", dict(source=original, copy=copied, separate=True))
    suite = Processes(base, repo, plan_path)

    trainer = suite.case("trainer")
    suite.run(trainer, "train")
    assert inventory(data) == copied
    trace = load(trainer / "trace.jsonl")
    assert trace["opens"] == trace["snapshots"] == trace["deserializations"]
    assert {name.split("/")[0] for name in trace["opens"]} == {"train", "validation"}
    assert {name for name, _ in trace["forward"]} == {"train", "validation"}
    assert len(trace["accepted"]) == 2 * (5 + 2)
    audit = suite.case("trainer-audit")
    suite.run(audit, "run-audit")
    proof = load(audit / "run-audit.json")
    record(references, proof["references"])
    for suffix in ("jsonl", "csv"):
        assert (run_root / f"metrics/epochs.{suffix}").stat().st_size > 0
    record(baseline, dict(run=inventory(run_root), data=inventory(data), run_reference=sha(references)))

    first = suite.case("smoke")
    suite.run(first, "evaluate")
    baseline_path, first_report = suite.verify_report(first)
    plan["baseline"] = str(baseline_path)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    initial_report_sha = sha(baseline_path)
    trace = load(first / "trace.jsonl")
    assert trace["opens"] == trace["snapshots"] == trace["deserializations"] == [
        f"test/batch_{index:05d}.pt" for index in range(3)]
    assert [label for split, labels in trace["forward"] for label in labels if split == "test"] == [2, 3, 4, 5, 6]
    assert trace["accepted"] == [["test", pos, index] for pos, index in enumerate(range(9, 14))]
    digest_input = struct.pack("<q", 5) + b"".join(struct.pack("<qq", pos, index)
                    for pos, index in enumerate(range(9, 14)))
    assert first_report.coverage.order_sha256 == hashlib.sha256(digest_input).hexdigest()
    assert first_report.provenance.compatibility.evaluator_source.git_head == head
    assert first_report.provenance.compatibility.training_source.git_head == head
    assert first_report.provenance.compatibility.evaluator_numeric == EVALUATOR_NUMERIC_PROFILE
    for provenance in (first_report.provenance.compatibility.evaluator_source,
                       first_report.provenance.compatibility.training_source):
        assert all(sha(repo / file.path) == file.sha256 for file in provenance.files)

    direct = suite.case("direct")
    suite.run(direct, "direct")
    second_path, second_report = suite.verify_report(direct)
    assert science(baseline_path.read_bytes()) == science(second_path.read_bytes())
    assert first_report.evaluation_id != second_report.evaluation_id
    record(base / "reproducibility.json", dict(first=str(baseline_path), second=str(second_path),
                                               exact=True, science=science(baseline_path.read_bytes())))
    control = suite.case("science-control")
    suite.run(control, "control")
    direct_result = load(control / "control.json")
    wire = load(baseline_path)
    assert direct_result["metrics"] == wire["metrics"]
    assert direct_result["loss"] == {key: wire["loss"][key] for key in ("numerator", "denominator")}
    assert direct_result["coverage"] == list(first_report.coverage)
    assert direct_result["model"] == first_report.model.state_sha256

    c13 = suite.case("C1-C3")
    with suite.launch(c13, "evaluate", "before") as holder:
        suite.barrier(holder, c13, "before")
        suite.probe("C3-held", "busy", "busy")
        blocked = suite.case("C1-contender")
        suite.run(blocked, "evaluate", expect=1)
        assert "RunLockBusy" in (blocked / "stderr.log").read_text(encoding="utf-8")
        assert not list((blocked / "output").rglob("*.json"))
        (c13 / "release").touch()
        assert holder.wait(timeout=60) == 0
    suite.verify_report(c13)
    suite.probe("C3-released", "free", "free")
    c2 = suite.case("C2-cache-holder")
    with suite.launch(c2, "cache", "cache") as holder:
        suite.barrier(holder, c2, "cache")
        blocked = suite.case("C2-contender")
        suite.run(blocked, "evaluate", expect=1)
        assert "Cache reader lock unavailable" in (blocked / "stderr.log").read_text(encoding="utf-8")
        assert not list((blocked / "output").rglob("*.json"))
        suite.probe("C2-run-released", "free", "busy")
        (c2 / "release").touch()
        assert holder.wait(timeout=60) == 0

    import _winapi

    killed = []
    for name, point in (("D1", "inference"), ("D2", "fsync"), ("D3", "before"), ("D4", "after")):
        case = suite.case(name)
        with suite.launch(case, "evaluate", point) as process:
            marker = suite.barrier(process, case, point)
            handle = _winapi.OpenProcess(0x00100000 | 0x1000, False, marker["pid"])
            try:
                os.kill(marker["pid"], signal.SIGTERM)
                assert _winapi.WaitForSingleObject(handle, 30_000) == 0
                actual_exit = _winapi.GetExitCodeProcess(handle)
                assert actual_exit != 0 and process.wait(timeout=30) != 0
            finally:
                _winapi.CloseHandle(handle)
        assert not (case / "stdout.log").read_bytes()
        audited = case / "independent-audit"
        audited.mkdir()
        suite.run(audited, "result-audit", "published" if name == "D4" else "absent")
        killed.append(dict(case=name, barrier=marker, process=load(case / "exit.json"),
                           actual_python_exit=actual_exit, exit_method="GetExitCodeProcess",
                           audit=load(audited / "audit.json")))
    record(base / "hard-kill.json", killed)

    for name in ("D2", "D4"):
        case = base / name
        prior = inventory(case / "output")
        rerun = suite.case(name + "-rerun")
        suite.run(rerun, "direct", str(case / "output"))
        new, _ = suite.verify_report(rerun, output=case / "output")
        assert science(new.read_bytes()) == science(baseline_path.read_bytes())
        after = inventory(case / "output")
        assert after.pop(new.relative_to(case / "output").as_posix())
        assert after == prior
        record(rerun / "preservation.json", dict(original=prior, preserved=True, exact_science=True))
    assert sha(baseline_path) == initial_report_sha
    assert inventory(data) == copied and load(baseline)["run"] == json.loads(json.dumps(inventory(run_root)))
    suite.probe("final-locks", "free", "free")
    _check_checkout(repo, head)
    print("60007 A-D PASS", base)
