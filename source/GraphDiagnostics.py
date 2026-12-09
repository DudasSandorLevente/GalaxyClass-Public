"""Failure-only context for graph generation without replacing the exception."""

from contextlib import contextmanager
import json


_INTEGER_FIELDS = {"label", "batch_position", "batch_index", "split_position", "hdf5_index",
                   "expected_batch_size", "minimum_distinct_coordinates", "sampling_attempts"}
_TEXT_FIELDS = {"stage", "split", "batch_path", "action", "requested_split", "run_id",
                "batch_state", "temp_cleanup_error", "log_close_error"}


def read_failure_context(error):
    """Read recognized, well-typed fields without trusting arbitrary exception attributes."""
    try:
        raw = getattr(error, "graph_diagnostics", None)
        if type(raw) is dict:
            return {key: value for key, value in raw.items() if type(key) is str and (
                (key in _INTEGER_FIELDS and type(value) is int and value >= 0)
                or (key in _TEXT_FIELDS and type(value) is str and value)
                or (key == "sample_counts" and type(value) is list
                    and all(type(count) is int and count >= 0 for count in value))
            )}
    except Exception:
        pass
    return {}


def add_failure_context(error, **fields):
    """Attach small JSON diagnostic fields and retain the original type and traceback."""
    try:
        fields = {key: value for key, value in fields.items() if value is not None}
        context = read_failure_context(error)
        new = {key: value for key, value in fields.items() if key not in context}
        if new:
            error.add_note("Graph diagnostics: " + json.dumps(new, sort_keys=True))
            error.graph_diagnostics = {**context, **new}
    except Exception:
        # Diagnostics must never replace the original processing error.
        pass


@contextmanager
def failure_context(stage, **fields):
    """Annotate ordinary failures at a stable stage, leaving interrupts alone."""
    try:
        yield
    except Exception as error:
        add_failure_context(error, stage=stage, **fields)
        raise
