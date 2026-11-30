import cv2
import numpy as np
import torch
import hashlib
import json
import sys
from contextlib import suppress
from inspect import signature

from pathlib import Path
from Source.NeuralGas import NeuralGasEpoch
from Source.FeatureExtraction import create_neural_gas_params
from Source.GraphProcessing import remove_isolated_nodes
from Source.GraphDataset import create_pyg_graph
from Source.GraphDiagnostics import add_failure_context, failure_context
from Source.GraphCache import (
    FORMAT_VERSION, batch_path, load_batch, read_config,
    require_complete_batches, validate_sha256,
)


# Fixed policy, covered by production source provenance rather than a caller option.
_POINT_SAMPLE_ATTEMPTS = 3


class InsufficientPointSampleError(ValueError):
    """No nondegenerate point sample was drawn within the attempt budget."""


def _sample_graph_points(neural_gas, window):
    """Require two distinct coordinates before training; graph validity is checked later."""
    counts = []
    for _ in range(_POINT_SAMPLE_ATTEMPTS):
        selection = neural_gas.selectData(window=window)
        collection = neural_gas.collectData(selection)
        if (not isinstance(collection, np.ndarray) or collection.ndim != 2
                or collection.shape[1] != 2 or collection.dtype.kind not in "iuf"
                or not np.isfinite(collection).all()):
            raise ValueError("Expected a finite numeric point sample of shape (N, 2)")
        if len(collection) >= 2 and np.any(collection[1:] != collection[0]):
            return selection, collection
        counts.append(len(collection))
    error = InsufficientPointSampleError(
        f"Expected at least two distinct point coordinates after {len(counts)} attempts; "
        f"point counts: {counts}"
    )
    add_failure_context(error, minimum_distinct_coordinates=2, sampling_attempts=len(counts),
                        sample_counts=counts)
    raise error


def build_galaxy_graph(
    image,  metadata, label, neuron_count=80, blur=5, bottom=50, top=255, 
    window_half_size=4, density_window=4
):

    """Build a PyG graph from a galaxy image and its metadata."""

    stage = "image_preprocessing"
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        neural_gas = NeuralGasEpoch(gray)
        neural_gas.preparedImages(blur=blur, bottom=bottom, top=top)

        stage = "point_sampling"
        selection, collection = _sample_graph_points(neural_gas, window_half_size)

        stage = "neural_gas"
        params = create_neural_gas_params(neuron_count=neuron_count)
        weight, connection = neural_gas.runEpoch(params=params, collection=collection, PlotFlag=False)

        stage = "remove_isolated_nodes"
        clean_weight, clean_connection = remove_isolated_nodes(weight, connection)
        if len(clean_weight) == 0:
            raise ValueError("Neural Gas produced no connected neurons")

        stage = "local_density"
        density = neural_gas.calculateDensity(selection=selection, weight=clean_weight, window=density_window)

        stage = "pyg_conversion"
        return create_pyg_graph(
            weight=clean_weight, connection=clean_connection,
            weight_density=density, image_shape=gray.shape,
            metadata=metadata, label=label
        )
    except Exception as error:
        # Include a label where it is a known scalar, even for standalone callers.
        with suppress(Exception):
            label_id = int(label) if isinstance(label, (int, np.integer)) else None
            add_failure_context(error, stage=stage, label=label_id)
        raise


def build_galaxy_dataset(
    images, labels, metadata, **graph_params
):

    """Build PyG graphs using preprocessed metadata."""

    if len(images) != len(labels) or len(images) != len(metadata):
        raise ValueError("Images, labels and metadata must have equal lengths")

    dataset = []

    for position, (image, label, galaxy_metadata) in enumerate(zip(images, labels, metadata)):
        try:
            graph = build_galaxy_graph(
                image=image, metadata=galaxy_metadata,
                label=label, **graph_params
            )
            dataset.append(graph)
        except Exception as error:
            with suppress(Exception):
                error._galaxy_builder_position = position
                label_id = int(label) if isinstance(label, (int, np.integer)) else None
                add_failure_context(error, stage="batch_assembly", batch_position=position, label=label_id)
            raise

    return dataset

def iterate_batches(indices, batch_size):

    """Yield consecutive batches of dataset indices."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    for start in range(0, len(indices), batch_size):
        end = start + batch_size
        yield indices[start:end]

def _effective_graph_params(graph_params):
    defaults = {
        name: parameter.default
        for name, parameter in signature(build_galaxy_graph).parameters.items()
        if parameter.default is not parameter.empty
    }
    unknown = graph_params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown graph parameters: {sorted(unknown)}")
    effective = {**defaults, **graph_params}
    for name, value in effective.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"Graph parameter {name} must be an integer")
    return {name: int(value) for name, value in effective.items()}


def _positive_batch_size(batch_size):
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    return int(batch_size)


def build_and_cache_dataset(
    data_handler, indices, metadata, cache_dir, batch_size=100, *,
    progress_callback=None, before_batch=None, before_publish=None, split_name=None, **graph_params
):
    """Build V2 batches. before_batch(id, size, path) runs before new work.

    progress_callback(id, size, status, path) observes existing or saved files.
    A saved event denotes publication, before any caller-side validation.
    before_publish(id, size, path) runs after serialization, before publication.
    split_name optionally names the ordered input split in error diagnostics.
    """
    batch_size = _positive_batch_size(batch_size)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    metadata = np.ascontiguousarray(metadata, dtype=np.float32)
    if indices.ndim != 1 or metadata.shape != (len(indices), 4):
        raise ValueError("Expected one-dimensional indices and metadata of shape (len(indices), 4)")

    graph_params = _effective_graph_params(graph_params)
    source_sha256 = validate_sha256(data_handler.get_source_sha256(), "HDF5 SHA-256")
    fingerprint = create_cache_fingerprint(
        indices, metadata, batch_size, graph_params, source_sha256=source_sha256,
    )
    config = {
        "format_version": FORMAT_VERSION,
        "source_sha256": source_sha256,
        "fingerprint": fingerprint,
        "batch_size": batch_size,
        "graph_params": graph_params,
        "galaxy_count": len(indices),
    }

    cache_dir = Path(cache_dir)
    config_path = cache_dir / "config.json"
    if config_path.exists():
        if read_config(cache_dir, fingerprint) != config:
            raise ValueError("Cache configuration mismatch! Use a different cache directory.")
        print("Cache configuration verified.")
    else:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise ValueError("Cache directory is not empty and has no config.json. Use a new cache directory.")
        data_handler.check_source_unchanged()
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp_config_path = cache_dir / "config.tmp"
        with temp_config_path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=4)
        temp_config_path.replace(config_path)
        print("Cache configuration created.")

    batches = zip(iterate_batches(indices, batch_size), iterate_batches(metadata, batch_size), strict=True)
    for batch_id, (batch_indices, batch_metadata) in enumerate(batches):
        path = batch_path(cache_dir, batch_id)
        stage = "batch_source_check"
        try:
            data_handler.check_source_unchanged()
            if path.is_file():
                print(f"Skipping existing: {path}")
                stage = "progress_callback"
                if progress_callback is not None:
                    progress_callback(batch_id, len(batch_indices), "existing", path)
                continue

            stage = "before_batch"
            if before_batch is not None:
                before_batch(batch_id, len(batch_indices), path)
            print(f"Processing batch {batch_id}: {len(batch_indices)} galaxies")
            stage = "hdf5_batch_load"
            images, labels, *_ = data_handler.selectByIndices(batch_indices)
            stage = "batch_assembly"
            graphs = build_galaxy_dataset(images, labels, batch_metadata, **graph_params)
            stage = "batch_source_check"
            data_handler.check_source_unchanged()
            temp_path = path.with_suffix(".tmp")
            try:
                stage = "batch_serialization"
                torch.save(graphs, temp_path)
                stage = "before_publish"
                data_handler.check_source_unchanged()
                if before_publish is not None:
                    before_publish(batch_id, len(batch_indices), path)
                stage = "batch_publication"
                temp_path.replace(path)
            finally:
                original_error = sys.exception()
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    if original_error is None:
                        stage = "batch_temp_cleanup"
                        raise
                    with suppress(Exception):
                        add_failure_context(original_error, temp_cleanup_error=str(cleanup_error))
            stage = "progress_callback"
            print(f"Saved: {path}")
            if progress_callback is not None:
                progress_callback(batch_id, len(batch_indices), "saved", path)
        except Exception as error:
            with suppress(Exception):
                galaxy = {}
                if stage == "batch_assembly":
                    position = getattr(error, "_galaxy_builder_position", None)
                    if type(position) is int and 0 <= position < len(batch_indices):
                        galaxy = {"split_position": batch_id * batch_size + position,
                                  "hdf5_index": int(batch_indices[position])}
                add_failure_context(error, stage=stage, split=split_name, batch_index=batch_id,
                                    expected_batch_size=len(batch_indices), batch_path=str(path), **galaxy)
            raise
    with failure_context("final_source_check", split=split_name):
        data_handler.check_source_unchanged()


def load_cached_dataset(cache_dir, *, expected_fingerprint):
    """Load a complete trusted V2 cache matching the caller's fingerprint."""
    directory = Path(cache_dir)
    config = read_config(directory, expected_fingerprint)
    batch_count = require_complete_batches(directory, config)
    dataset = []
    for batch_id in range(batch_count):
        dataset.extend(load_batch(directory, config, batch_id))
    return dataset


def create_cache_fingerprint(indices, metadata, batch_size, graph_params, *, source_sha256):
    """Identify a V2 cache from the source and effective graph inputs."""
    indices = np.ascontiguousarray(indices, dtype="<i8")
    metadata = np.ascontiguousarray(metadata, dtype="<f4")
    config = {
        "format_version": FORMAT_VERSION,
        "source_sha256": validate_sha256(source_sha256, "HDF5 SHA-256"),
        "batch_size": _positive_batch_size(batch_size),
        "graph_params": _effective_graph_params(graph_params),
    }
    hasher = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    for array in (indices, metadata):
        hasher.update(str(array.shape).encode("utf-8"))
        hasher.update(array.tobytes())
    return hasher.hexdigest()
