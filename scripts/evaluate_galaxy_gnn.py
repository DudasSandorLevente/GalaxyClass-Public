"""Evaluate the verified held-out test split and publish a single immutable report."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sys
import traceback


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _digest(value):
    if re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise argparse.ArgumentTypeError("expected 64 lowercase hexadecimal SHA-256 digits")
    return value


def _identifier(value):
    if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is None
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", value, re.IGNORECASE)):
        raise argparse.ArgumentTypeError("expected a safe run ID")
    return value


def _positive_int(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if not 1 <= number <= 2**63 - 1:
        raise argparse.ArgumentTypeError("expected a positive signed 64-bit integer")
    return number


def _parser():
    from scripts import project_paths

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    command = parser.add_subparsers(dest="action", required=True).add_parser("evaluate", allow_abbrev=False)
    command.add_argument("--run-id", type=_identifier, required=True)
    for name in ("reference", "manifest", "head", "best-checkpoint"):
        command.add_argument(f"--{name}-sha256", type=_digest, required=True)
    command.add_argument("--runs-root", type=Path, default=project_paths.RUNS)
    command.add_argument("--output-root", type=Path, default=Path("Evaluations"))
    command.add_argument("--batch-size", type=_positive_int, default=4)
    command.add_argument("--max-cached-batches", type=_positive_int, default=1)
    return parser


def bootstrap_evaluation_numerics() -> None:
    """Configure the approved CPU profile before creating evaluation resources."""
    import torch

    from source.EvaluationCompatibility import EVALUATOR_NUMERIC_PROFILE

    profile = EVALUATOR_NUMERIC_PROFILE
    if torch.get_num_interop_threads() != profile.interop_threads:
        try:
            torch.set_num_interop_threads(profile.interop_threads)
        except RuntimeError as error:
            raise RuntimeError("Cannot initialize evaluator inter-op threads in this process") from error
    torch.set_num_threads(profile.intraop_threads)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(profile.deterministic_algorithms, warn_only=profile.deterministic_warn_only)
    torch.set_float32_matmul_precision(profile.float32_matmul_precision)
    torch.backends.mkldnn.enabled = profile.mkldnn_enabled
    torch.backends.mkldnn.deterministic = profile.mkldnn_deterministic


def main(argv=None):
    outcome = None
    try:
        args = _parser().parse_args(argv)
        with redirect_stdout(sys.stderr):
            bootstrap_evaluation_numerics()
            from source.EvaluationModel import EvaluationRunReference
            from source.EvaluationRunner import run_evaluation

            outcome = run_evaluation(
                args.runs_root.absolute(), args.run_id, repo_root=_REPO_ROOT, output_root=args.output_root.absolute(),
                reference_sha256=args.reference_sha256,
                expected_run=EvaluationRunReference(args.manifest_sha256, args.head_sha256, args.best_checkpoint_sha256),
                batch_size=args.batch_size, max_cached_batches=args.max_cached_batches,
            )
        report = outcome.publication
        print(json.dumps(dict(result="PASS", evaluation_id=outcome.evaluation_id, run_id=outcome.run_id,
                              best_epoch=outcome.best_epoch, report_path=str(report.path),
                              report_size_bytes=report.size_bytes, report_sha256=report.sha256,
                              accepted_samples=outcome.accepted_samples), sort_keys=True), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if outcome is not None:
            error.add_note(f"Evaluation publication state: PUBLISHED; report: {outcome.publication.path}")
        elif not any("Evaluation publication state:" in note for note in getattr(error, "__notes__", ())):
            error.add_note("Evaluation publication state: NOT_PUBLISHED")
        traceback.print_exception(error)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
