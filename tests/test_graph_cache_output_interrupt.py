"""Regression coverage for validator output interruption boundaries."""

import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import graph_cache_audit as audit
from scripts import graph_cache_report as reporting
from scripts import validate_graph_cache as validator
from test_graph_cache_audit import complete
from test_graph_cache_consumer import args_for
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


def test_windows_interrupt_after_report_publication(complete):
    paths, _, _ = complete
    target = paths.root / "published.json"
    before = audit.inventory(paths.cache_dir)
    child = """
import hashlib, sys
from pathlib import Path
from scripts import graph_cache_report as reporting
from scripts import validate_graph_cache as validator

target = Path(sys.argv[-1])
original = reporting.encode_report
injected = False

def interrupt_once(report):
    global injected
    if not injected and target.is_file():
        injected = True
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        raise KeyboardInterrupt(f"published report SHA-256={digest}")
    return original(report)

reporting.encode_report = interrupt_once
raise SystemExit(validator.main(sys.argv[1:]))
"""
    process = subprocess.run([sys.executable, "-B", "-c", child, *args_for(paths),
                              "--report-file", str(target)], capture_output=True, text=True, timeout=60)
    published = target.read_bytes()
    assert json.loads(published)["result"] == "PASS"
    assert hashlib.sha256(published).hexdigest() in process.stderr
    assert (process.returncode, bool(process.stdout)) == (130, True), process.stderr
    blocked = json.loads(process.stdout)
    assert blocked["result"] == "BLOCKED" and blocked["exit_code"] == 130
    assert blocked["full_cache_accepted"] is False
    assert blocked["checks"] == json.loads(published)["checks"]
    assert blocked["errors"][-1]["exception_type"] == "KeyboardInterrupt"
    assert blocked["errors"][-1]["context"]["report_publication"] == "PUBLISHED"
    retry = subprocess.run([sys.executable, "-B", str(Path(validator.__file__)), *args_for(paths)],
                           capture_output=True, text=True, timeout=60)
    assert retry.returncode == 0 and json.loads(retry.stdout)["result"] == "PASS", retry.stderr
    assert target.read_bytes() == published
    assert audit.inventory(paths.cache_dir) == before
    assert not list(paths.root.glob(".graph-audit-*"))


def test_windows_interrupt_before_finalizer_handoff(complete):
    paths, _, _ = complete
    target = paths.root / "handoff.json"
    before = audit.inventory(paths.cache_dir), audit.inventory(paths.historical_cache_dir)
    child = """
import inspect, sys, _thread
from scripts import validate_graph_cache as validator

run = getattr(validator, "_run_cli", validator.main)
lines, first = inspect.getsourcelines(run)
boundary = first + next(i for i, line in enumerate(lines)
                        if line.lstrip().startswith("return _finalize_report(") and "paths" in line)

def interrupt_once(frame, event, arg):
    if frame.f_code is run.__code__:
        if event == "line" and frame.f_lineno == boundary:
            sys.settrace(None)
            _thread.interrupt_main()
        return interrupt_once
    return None

sys.settrace(interrupt_once)
raise SystemExit(validator.main(sys.argv[1:]))
"""
    args = [*args_for(paths), "--historical-cache-dir", str(paths.historical_cache_dir),
            "--report-file", str(target)]
    process = subprocess.run([sys.executable, "-B", "-c", child, *args],
                             capture_output=True, text=True, timeout=60)
    assert not target.exists()
    assert (process.returncode, bool(process.stdout)) == (130, True), process.stderr
    report = json.loads(process.stdout)
    assert (report["exit_code"], report["result"], report["full_cache_accepted"]) == (130, "BLOCKED", False)
    assert report["checks"] == {"quality_content": "PASS", "historical_comparison": "PASS",
                                "physical_continuity": "NOT_REQUESTED", "consumer_integration": "PASS"}
    assert report["errors"][-1]["context"] == {"report_publication": "NOT_ATTEMPTED", "stdout_write_started": False}
    assert "KeyboardInterrupt" in process.stderr
    retry = subprocess.run([sys.executable, "-B", str(Path(validator.__file__)), *args],
                           capture_output=True, text=True, timeout=60)
    assert retry.returncode == 0 and json.loads(retry.stdout) == json.loads(target.read_bytes()), retry.stderr
    assert (audit.inventory(paths.cache_dir), audit.inventory(paths.historical_cache_dir)) == before
    assert not list(paths.root.glob(".graph-audit-*"))


@pytest.mark.parametrize(("phase", "stage", "publication", "started"), [
    ("before_publication", "report_finalization", "NOT_ATTEMPTED", False),
    ("during_publication", "report_publication", "UNCONFIRMED", False),
    ("without_report", "stdout_serialization", "NOT_REQUESTED", False),
    ("serialization", "stdout_serialization", "PUBLISHED", False),
    ("before_write", "stdout_write", "PUBLISHED", False),
    ("during_write", "stdout_write", "PUBLISHED", True),
    ("flush", "stdout_flush", "PUBLISHED", True),
    ("complete", "stdout_complete", "PUBLISHED", True),
])
def test_output_boundary(tmp_path, monkeypatch, capsys, phase, stage, publication, started):
    report = reporting.new_report(None)
    report.update(result="PASS", full_cache_accepted=True, exit_code=0)
    report["checks"]["quality_content"] = "PASS"
    target = tmp_path / "report.json"
    paths = None if phase == "without_report" else SimpleNamespace(report_file=target)
    published_hash = None
    triggered = False

    def interrupt():
        nonlocal triggered, published_hash
        if not triggered:
            triggered = True
            if target.is_file():
                published_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            raise KeyboardInterrupt("single boundary interrupt")

    class Output(io.StringIO):
        writes = 0

        def __getattribute__(self, name):
            if phase == "before_write" and name == "write":
                interrupt()
            return super().__getattribute__(name)

        def write(self, payload):
            self.writes += 1
            if phase == "during_write":
                super().write(payload[:10])
                interrupt()
            return super().write(payload)

        def flush(self):
            if phase == "flush":
                interrupt()
            super().flush()

    output = Output()
    monkeypatch.setattr(validator, "resolve_paths", lambda _: interrupt() if phase == "during_publication" else None)
    if phase == "before_publication":
        monkeypatch.setattr(validator, "perf_counter", interrupt)
    if phase == "without_report":
        encode = reporting.encode_report

        def encode_once(value):
            interrupt()
            return encode(value)

        monkeypatch.setattr(reporting, "encode_report", encode_once)
    if phase == "serialization":
        iterencode = json.JSONEncoder.iterencode

        def interrupt_json(encoder, value, _one_shot=False):
            chunks = iterencode(encoder, value, _one_shot=False)
            yield next(chunks)
            if target.is_file():
                interrupt()
            yield from chunks

        monkeypatch.setattr(json.JSONEncoder, "iterencode", interrupt_json)
    prior_trace = sys.gettrace()
    if phase == "complete":
        lines, first = inspect.getsourcelines(validator._finalize_report)
        returning = first + next(i for i, line in enumerate(lines) if 'return report["exit_code"]' in line)

        def interrupt_before_return(frame, event, _arg):
            if frame.f_code is validator._finalize_report.__code__:
                if event == "line" and frame.f_lineno == returning:
                    interrupt()
                return interrupt_before_return
            return None

        sys.settrace(interrupt_before_return)

    def finalize_only(state, _argv):
        state.report = report
        state.publication = "NOT_ATTEMPTED" if paths is not None else "NOT_REQUESTED"
        return validator._finalize_report(state, paths, timing_start=0)

    monkeypatch.setattr(validator, "_run_cli", finalize_only)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", output)
            code = validator.main([])
    finally:
        if phase == "complete":
            sys.settrace(prior_trace)

    assert triggered and code == 130 and output.writes == 1
    assert f"Interrupted during {stage}" in capsys.readouterr().err
    diagnostic = report["errors"][-1]
    assert diagnostic["stage"] == stage
    assert diagnostic["context"] == {"report_publication": publication, "stdout_write_started": started}
    assert report["checks"]["quality_content"] == "PASS"
    assert report["result"] == "BLOCKED" and not report["full_cache_accepted"]
    if phase == "during_write":
        assert output.getvalue() == '{"checks":'
    else:
        assert json.loads(output.getvalue())["result"] == ("PASS" if started else "BLOCKED")
    if publication == "PUBLISHED":
        contents = target.read_bytes()
        assert json.loads(contents)["result"] == "PASS"
        assert hashlib.sha256(contents).hexdigest() == published_hash
    else:
        assert not target.exists()
    assert not list(tmp_path.iterdir() if publication != "PUBLISHED" else tmp_path.glob(".graph-audit-*"))


@pytest.mark.parametrize(("phase", "stage", "publication", "started"), [
    ("parsed", "arguments", "NOT_ATTEMPTED", False),
    ("initialized", "report_initialization", "NOT_ATTEMPTED", False),
    ("before_audit", "audit", "NOT_ATTEMPTED", False),
    ("after_stream", "audit", "NOT_ATTEMPTED", False),
    ("after_consumer", "audit", "NOT_ATTEMPTED", False),
    ("context_exit", "input_finalization", "NOT_ATTEMPTED", False),
    ("locks_released", "input_finalization", "NOT_ATTEMPTED", False),
    ("audit_accepted", "audit_complete", "NOT_ATTEMPTED", False),
    ("finalizer_entry", "audit_complete", "NOT_ATTEMPTED", False),
    ("publication_uncertain", "report_publication", "UNCONFIRMED", False),
    ("finalizer_return", "stdout_complete", "PUBLISHED", True),
    ("main_return", "stdout_complete", "PUBLISHED", True),
    ("process_exit", "stdout_complete", "PUBLISHED", True),
])
def test_lifecycle_handoffs(complete, monkeypatch, capsys, phase, stage, publication, started):
    from scripts import graph_cache_consumer as consumer

    paths, _, _ = complete
    target = paths.root / "handoff.json"
    before = audit.inventory(paths.cache_dir), audit.inventory(paths.historical_cache_dir)
    args = [*args_for(paths), "--historical-cache-dir", str(paths.historical_cache_dir),
            "--report-file", str(target)]
    locations = {
        "parsed": (validator._run_cli, "state.publication = "),
        "initialized": (validator._run_cli, "paths = None"),
        "context_exit": (validator.checked_dataset.__wrapped__, "handler.check_source_unchanged()", True),
        "locks_released": (validator._run_cli, 'state.stage = "audit_complete"'),
        "audit_accepted": (validator._run_cli, "return _finalize_report(state, paths"),
        "main_return": (validator.main, "return code"),
        "process_exit": (validator.main, "raise SystemExit(code)"),
    }
    calls = {
        "before_audit": audit.audit_cache.__code__, "after_stream": consumer.probe_consumers.__code__,
        "after_consumer": audit.audit_cache.__code__,
        "finalizer_entry": validator._finalize_report.__code__,
    }
    code = calls.get(phase)
    event = "call"
    line = None
    if phase in locations:
        function, prefix, *last = locations[phase]
        lines, first = inspect.getsourcelines(function)
        matches = [i for i, text in enumerate(lines) if text.lstrip().startswith(prefix)]
        code, event, line = function.__code__, "line", first + matches[-1 if last else 0]
    if phase == "after_consumer":
        code = next(item for item in audit.audit_cache.__code__.co_consts
                    if getattr(item, "co_name", None) == "finish_audit")
    if phase == "finalizer_return":
        code, event = validator._finalize_report.__code__, "return"

    triggered = False

    def interrupt():
        nonlocal triggered
        triggered = True
        raise KeyboardInterrupt(f"lifecycle boundary {phase}")

    if phase == "publication_uncertain":
        publish = reporting.publish_report

        def finish_and_interrupt(*args):
            publish(*args)
            interrupt()

        monkeypatch.setattr(reporting, "publish_report", finish_and_interrupt)

    def trace(frame, observed, _arg):
        if frame.f_code is code:
            if not triggered and observed == event and (line is None or frame.f_lineno == line):
                interrupt()
            return trace
        return None

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        if phase == "process_exit":
            with pytest.raises(SystemExit) as result:
                validator.main(args, _exit_process=True)
            exit_code = result.value.code
        else:
            exit_code = validator.main(args)
    finally:
        sys.settrace(previous)

    output = capsys.readouterr()
    assert triggered and exit_code == 130
    stdout = json.loads(output.out)
    assert f"Interrupted during {stage} (report publication: {publication})" in output.err
    if started:
        assert stdout == json.loads(target.read_bytes())
        assert stdout["result"] == "PASS"
    else:
        assert (stdout["result"], stdout["exit_code"], stdout["full_cache_accepted"]) == ("BLOCKED", 130, False)
        assert stdout["errors"][-1]["context"] == {"report_publication": publication, "stdout_write_started": False}
        if phase == "publication_uncertain":
            assert json.loads(target.read_bytes())["result"] == "PASS"
        else:
            assert not target.exists()
        if phase in ("context_exit", "locks_released", "audit_accepted", "finalizer_entry", "publication_uncertain"):
            assert stdout["checks"]["quality_content"] == stdout["checks"]["consumer_integration"] == "PASS"
    assert (audit.inventory(paths.cache_dir), audit.inventory(paths.historical_cache_dir)) == before
