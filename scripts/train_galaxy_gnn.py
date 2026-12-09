"""Start, resume, or inspect a CPU GalaxyGNN training run."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import traceback


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(value):
    if re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise argparse.ArgumentTypeError("expected 64 lowercase hexadecimal SHA-256 digits")
    return value


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_float(value):
    number = float(value)
    if number <= 0 or not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("start", "resume"):
        command = actions.add_parser(action, allow_abbrev=False)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--reference-sha256", type=_sha256, required=True)
        if action == "resume":
            command.add_argument("--allow-failed", action="store_true")
            command.add_argument("--tensorboard-mode", dest="mode", choices=("disabled", "optional", "required"))
            for name in ("max-queue", "flush-secs", "batch-every"):
                command.add_argument(f"--{name}", type=_positive_int)
            for name in ("progress-seconds", "memory-seconds"):
                command.add_argument(f"--{name}", type=_positive_float)
            command.add_argument("--console-progress", action=argparse.BooleanOptionalAction, default=None)
    status = actions.add_parser("status", allow_abbrev=False)
    status.add_argument("--runs-root", type=Path, required=True)
    status.add_argument("--run-id", required=True)
    return parser


def main(argv=None):
    try:
        args = _parser().parse_args(argv)
        if args.action == "status":
            from source.TrainingResume import inspect_resume

            inspection = inspect_resume(args.runs_root.absolute(), args.run_id, repo_root=_REPO_ROOT)
            print(json.dumps(asdict(inspection), ensure_ascii=False, sort_keys=True))
            return 0 if inspection.detail is None else 1

        from source.TrainingConfig import load_run_config
        from source.TrainingTrainer import resume_training, start_training

        config = load_run_config(args.config.absolute())
        common = {"repo_root": _REPO_ROOT, "reference_sha256": args.reference_sha256}
        if args.action == "start":
            result = start_training(config, **common)
        else:
            overrides = {name: getattr(args, name) for name in (
                "mode", "max_queue", "flush_secs", "batch_every", "progress_seconds",
                "memory_seconds", "console_progress") if getattr(args, name) is not None}
            result = resume_training(config, allow_failed=args.allow_failed, monitoring_overrides=overrides, **common)
        print(f"COMPLETED: stop_reason={result.stop_reason.value}, "
              f"epoch={result.head.completed_epoch}, global_step={result.head.global_step}", flush=True)
        return 0
    except KeyboardInterrupt as error:
        traceback.print_exception(error)
        return 130
    except Exception as error:
        traceback.print_exception(error)
        return 1


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
