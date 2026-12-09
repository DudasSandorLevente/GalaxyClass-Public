"""Structured validation diagnostics and exclusive publication."""
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
import traceback

from source.GraphDiagnostics import read_failure_context
from scripts.graph_cache_integrity import entry_type


def new_report(args):
    historical = args is not None and args.historical_cache_dir is not None
    physical = args is not None and args.physical_inventory is not None
    requested = {"quality_content": True, "historical_comparison": historical,
                 "physical_continuity": physical, "consumer_integration": True}
    return {
        "schema_version": 1, "validator": {"python": platform.python_version(),
                                           "platform": platform.platform(), "git_head": None},
        "references": None, "scope": "full", "requested_checks": requested,
        "checks": {key: "BLOCKED" if value else "NOT_REQUESTED" for key, value in requested.items()},
        "result": "BLOCKED", "full_cache_accepted": False, "exit_code": 1,
        "splits": {}, "provenance": {}, "inventory": [], "timings_seconds": {},
        "memory_bytes": {"method": "process RSS sampled at input, audit batch and consumer batch boundaries",
                         "sampled_max": None, "consumer_sampled_max": None},
        "warnings": [],
        "limitations": [
            "The DataLoader and CPU forward checks sample at most two batches per split. "
            "Finite logits exercise compatibility, not predictive quality.",
            "Cooperative locks do not prevent non-cooperating modifications.",
            "Stat and hash comparisons cannot exclude unobserved, reverted changes.",
            "Ordered ledger indices, labels and metadata support the HDF5 association. "
            "Stored graphs do not independently establish image origin or historical RNG state.",
            "Statistics use population standard deviation and linear percentiles. Graph distributions "
            "weight each graph equally; density weights each node equally. Mean degree per graph is E/N "
            "with E counting directed edges.",
        ],
        "errors": [],
    }


def git_head(root):
    try:
        process = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return process.stdout.strip()


def record_error(report, error, default_stage):
    context = read_failure_context(error)
    stage = context.get("stage", default_stage)
    report["errors"].append({
        "stage": stage, "split": context.get("split"), "batch_id": context.get("batch_index"),
        "batch_offset": context.get("batch_position"), "split_index": context.get("split_position"),
        "hdf5_index": context.get("hdf5_index"), "invariant": getattr(error, "invariant", None),
        "expected": _diagnostic_value(getattr(error, "expected", None)),
        "actual": _diagnostic_value(getattr(error, "actual", None)),
        "exception_type": type(error).__name__, "message": str(error), "context": context,
        "cause": ({"exception_type": type(error.__cause__).__name__, "message": str(error.__cause__)}
                  if error.__cause__ is not None else None),
        "traceback": "".join(traceback.format_exception(error)),
    })


def _diagnostic_value(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else str(value)
    if type(value) in (tuple, list):
        return [_diagnostic_value(item) for item in value]
    if type(value) is dict:
        return {str(key): _diagnostic_value(item) for key, item in value.items()}
    return repr(value)


def encode_report(report):
    return json.dumps(report, ensure_ascii=True, allow_nan=False, sort_keys=True) + "\n"


def _parent_identity(parent):
    info = parent.lstat()
    return info.st_dev, info.st_ino


def publish_report(paths, report, recheck):
    """Flush in the destination directory and publish without replacing a target."""
    target = paths.report_file
    parent = target.parent
    if entry_type(parent) != "directory":
        raise ValueError(f"Invalid report parent: {parent}")
    identity = _parent_identity(parent)
    with NamedTemporaryFile(dir=parent, prefix=".graph-audit-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encode_report(report).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            recheck(paths)
            if _parent_identity(parent) != identity:
                raise ValueError(f"Report parent changed during publication: {parent}")
            if os.name == "nt":
                temporary.rename(target)
            else:
                target.hardlink_to(temporary)
        finally:
            stream.close()
            if entry_type(parent) == "directory" and _parent_identity(parent) == identity:
                temporary.unlink(missing_ok=True)
