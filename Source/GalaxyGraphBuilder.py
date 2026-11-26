import cv2
import numpy as np
import torch
import hashlib
import json

from pathlib import Path
from Source.NeuralGas import NeuralGasEpoch
from Source.FeatureExtraction import create_neural_gas_params
from Source.GraphProcessing import remove_isolated_nodes
from Source.GraphDataset import create_pyg_graph


def build_galaxy_graph(
    image,  metadata, label, neuron_count=80, blur=5, bottom=50, top=255, 
    window_half_size=4, density_window=4
):

    """Build a PyG graph from a galaxy image and its metadata."""

    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # 2. Image preprocessing
    neural_gas = NeuralGasEpoch(gray)
    neural_gas.preparedImages(blur=blur, bottom=bottom, top=top)

    # 3. Point selection
    selection = neural_gas.selectData(window=window_half_size)
    collection = neural_gas.collectData(selection)

    # 4. Neural Gas training
    params = create_neural_gas_params(neuron_count=neuron_count)
    weight, connection = neural_gas.runEpoch(params=params, collection=collection, PlotFlag=False)

    # 5. Remove isolated nodes
    clean_weight, clean_connection = remove_isolated_nodes(weight, connection)

    if len(clean_weight) == 0:
        raise ValueError("Neural Gas produced no connected neurons")

    # 6. Calculate node density
    density = neural_gas.calculateDensity(selection=selection, weight=clean_weight, window=density_window)

    # 7. Convert to PyG
    graph = create_pyg_graph(
        weight=clean_weight, connection=clean_connection,
        weight_density=density, image_shape=gray.shape,
        metadata=metadata, label=label
    )

    return graph

def build_galaxy_dataset(
    images, labels, metadata, **graph_params
):

    """Build PyG graphs using preprocessed metadata."""

    if len(images) != len(labels) or len(images) != len(metadata):
        raise ValueError("Images, labels and metadata must have equal lengths")

    dataset = []

    for image, label, galaxy_metadata in zip(
        images, labels,  metadata
    ):
        graph = build_galaxy_graph(
            image=image, metadata=galaxy_metadata,
            label=label, **graph_params
        )

        dataset.append(graph)

    return dataset

def iterate_batches(indices, batch_size):

    """Yield consecutive batches of dataset indices."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    for start in range(0, len(indices), batch_size):
        end = start + batch_size
        yield indices[start:end]

def build_and_cache_dataset(
    data_handler, indices, metadata,
    cache_dir, batch_size=100, **graph_params
):

    """Generate and cache galaxy graphs in batches."""

    indices = np.asarray(indices)
    metadata = np.asarray(metadata)

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(indices) != len(metadata):
        raise ValueError("Indices and metadata must have equal lengths")

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache-konfiguráció ujjlenyomata
    fingerprint = create_cache_fingerprint(
        indices=indices, metadata=metadata, 
        batch_size=batch_size, graph_params=graph_params
    )

    config_path = cache_dir / "config.json"

    if config_path.exists():
        # Meglévő konfiguráció ellenőrzése
        with config_path.open("r", encoding="utf-8") as f:
            saved_config = json.load(f)
        if saved_config.get("fingerprint") != fingerprint:
            raise ValueError(
                "Cache configuration mismatch! "
                "Use a different cache directory."
            )
        print("Cache configuration verified.")

    else:
        # Korábbi, konfiguráció nélküli cache-t nem fogadunk el
        if any(cache_dir.iterdir()):
            raise ValueError(
                "Cache directory is not empty and has no config.json. "
                "Use a new cache directory."
            )
        # Új konfiguráció mentése
        config = {
            "fingerprint": fingerprint,
            "batch_size": int(batch_size),
            "graph_params": graph_params,
            "galaxy_count": len(indices),
        }
        temp_config_path = cache_dir / "config.tmp"
        with temp_config_path.open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        temp_config_path.replace(config_path)
        print("Cache configuration created.")

    for batch_id, start in enumerate(range(0, len(indices), batch_size)):

        end = start + batch_size
        batch_indices = indices[start:end]
        batch_metadata = metadata[start:end]
        cache_path = cache_dir / f"batch_{batch_id:05d}.pt"

        # A már elkészült batch kihagyása
        if cache_path.exists():
            print(f"Skipping existing: {cache_path}")
            continue

        print(
            f"Processing batch {batch_id}: "
            f"{len(batch_indices)} galaxies"
        )

        (
            images,
            labels,
            ascension,
            declination,
            scale,
            redshift,
        ) = data_handler.selectByIndices(batch_indices)

        graphs = build_galaxy_dataset(
            images=images,
            labels=labels,
            metadata=batch_metadata,
            **graph_params,
        )

        # Mentés ideiglenes fájlba
        temp_path = cache_path.with_suffix(".tmp")

        torch.save(graphs, temp_path)

        # Csak teljes mentés után válik kész batch-é
        temp_path.replace(cache_path)

        print(f"Saved: {cache_path}")

def load_cached_dataset(cache_dir):

    """Load all cached PyG graphs in batch order."""

    cache_dir = Path(cache_dir)

    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    config_path = cache_dir / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"Cache configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    galaxy_count = config["galaxy_count"]
    batch_size = config["batch_size"]

    expected_batches = (
        galaxy_count + batch_size - 1
    ) // batch_size

    dataset = []

    for batch_id in range(expected_batches):

        cache_path = cache_dir / f"batch_{batch_id:05d}.pt"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing cache batch: {cache_path}")

        # Kizárólag saját, megbízható cache-fájlokat töltünk be
        graphs = torch.load(
            cache_path, weights_only=False,  map_location="cpu"
        )

        expected_size = min(batch_size, galaxy_count - batch_id * batch_size)

        if len(graphs) != expected_size:
            raise ValueError(
                f"Invalid batch size in {cache_path}: "
                f"expected {expected_size}, got {len(graphs)}"
            )

        dataset.extend(graphs)

    if len(dataset) != galaxy_count:
        raise ValueError("Loaded dataset size does not match cache configuration")

    return dataset

def create_cache_fingerprint(
    indices, metadata, batch_size, graph_params
):

    """Create a deterministic fingerprint for graph cache inputs."""

    indices = np.ascontiguousarray(indices, dtype=np.int64)
    metadata = np.ascontiguousarray(metadata, dtype=np.float32)

    config = {
        "batch_size": int(batch_size), "graph_params": graph_params, "cache_version": 1
    }

    config_json = json.dumps(config, sort_keys=True)

    hasher = hashlib.sha256()

    hasher.update(config_json.encode("utf-8"))
    hasher.update(str(indices.shape).encode("utf-8"))
    hasher.update(indices.tobytes())
    hasher.update(str(metadata.shape).encode("utf-8"))
    hasher.update(metadata.tobytes())

    return hasher.hexdigest()