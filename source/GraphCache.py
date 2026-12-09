"""Validation shared by the V2 graph cache builder and readers."""

import json
import re

import torch


FORMAT_VERSION = 2
GRAPH_PARAMETER_NAMES = {"neuron_count", "blur", "bottom", "top", "window_half_size", "density_window"}


def validate_sha256(value, field):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{field} must be a 64-digit SHA-256 hex string")
    return value.lower()


def read_config(directory, expected_fingerprint):
    expected_fingerprint = validate_sha256(expected_fingerprint, "Expected fingerprint")
    path = directory / "config.json"
    try:
        with path.open(encoding="utf-8") as stream:
            config = json.load(stream)
    except ValueError as error:
        raise ValueError(f"Invalid cache JSON: {path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Cache configuration must be an object: {path}")
    version = config.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported cache format version {version!r}; use a new V2 cache directory")
    config["source_sha256"] = validate_sha256(config.get("source_sha256"), "HDF5 SHA-256")
    config["fingerprint"] = validate_sha256(config.get("fingerprint"), "Cache fingerprint")
    for field, minimum in (("batch_size", 1), ("galaxy_count", 0)):
        value = config.get(field)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid cache {field}: {value!r}")
    params = config.get("graph_params")
    if (not isinstance(params, dict) or params.keys() != GRAPH_PARAMETER_NAMES
            or not all(type(v) is int for v in params.values())):
        raise ValueError("Invalid cache graph_params")
    if config["fingerprint"] != expected_fingerprint:
        raise ValueError("Cache configuration mismatch! Use a different cache directory.")
    return config


def batch_path(directory, batch_id):
    return directory / f"batch_{batch_id:05d}.pt"


def require_complete_batches(directory, config):
    count = (config["galaxy_count"] + config["batch_size"] - 1) // config["batch_size"]
    for batch_id in range(count):
        path = batch_path(directory, batch_id)
        if not path.is_file():
            raise FileNotFoundError(f"Missing cache batch: {path}")
    return count


def load_batch(directory, config, batch_id, *, stream=None):
    """Load one trusted local batch and validate its size."""
    path = batch_path(directory, batch_id)
    expected = min(config["batch_size"], config["galaxy_count"] - batch_id * config["batch_size"])
    graphs = torch.load(path if stream is None else stream, weights_only=False, map_location="cpu")
    if not isinstance(graphs, list) or len(graphs) != expected:
        raise ValueError(f"Invalid batch size or contents in {path}: expected a list of {expected} graphs")
    return graphs
