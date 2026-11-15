import numpy as np
import cv2
import csv
import os
import tempfile
from pathlib import Path

from Source.NeuralGas import NeuralGasEpoch

def feature_vector_length(neuron_count):

    """Calculate the length of a Neural Gas feature vector."""
    return 5 + 3 * neuron_count + neuron_count * (neuron_count - 1) // 2

def build_feature_vector(
    label, ascension, declination, scale, 
    redshift, weight_density, connection_strength,
):

    """Build a flattened Neural Gas feature vector."""
    neuron_count = len(weight_density)

    if neuron_count == 0:
        raise ValueError("weight_density must contain at least one neuron")
    if np.shape(weight_density) != (neuron_count, 3):
        raise ValueError(
            f"weight_density must have shape ({neuron_count}, 3)"
        )
    if not np.all(np.isfinite(weight_density)):
        raise ValueError(
            "weight_density must contain only finite values"
        )
    if np.shape(connection_strength) != (neuron_count, neuron_count):
        raise ValueError(
            f"connection_strength must have shape "
            f"({neuron_count}, {neuron_count})"
        )
    if not np.all(np.isfinite(connection_strength)):
        raise ValueError(
            "connection_strength must contain only finite values"
        )

    result = np.zeros(
        feature_vector_length(neuron_count),
        dtype=float,
    )

    # Galaxy metadata
    result[0] = label / 10.0
    result[1] = ascension / 360.0
    result[2] = (declination + 90.0) / 180.0
    result[3] = scale
    result[4] = redshift

    # Neuron coordinates and densities
    result[5:5 + 3 * neuron_count] = np.asarray(
        weight_density
    ).reshape(-1)

    # Upper triangle of the connection matrix
    upper_indices = np.triu_indices(neuron_count, k=1)

    result[5 + 3 * neuron_count:] = (
        connection_strength[upper_indices]
    )

    return result

def extract_galaxy_features(
    image, label, ascension, declination,
    scale, redshift, params, window_half_size
):

    """Extract Neural Gas features from a galaxy image."""

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    neural_gas_epoch = NeuralGasEpoch(gray_image)
    neural_gas_epoch.preparedImages(5, 50, 255)
    selection = neural_gas_epoch.selectData(2)
    collection = neural_gas_epoch.collectData(selection)

    weight, connection = neural_gas_epoch.runEpoch(
        params, collection, PlotFlag=False
    )

    connection_strength = neural_gas_epoch.calculateStrength(
        selection, weight, connection,  window_half_size
    )

    weight_density = neural_gas_epoch.calculateDensity(
        selection, weight, window_half_size
    )

    return build_feature_vector(
        label=label,
        ascension=ascension,
        declination=declination,
        scale=scale,
        redshift=redshift,
        weight_density=weight_density,
        connection_strength=connection_strength,
    )

def save_feature_vectors(feature_vectors, path):

    """Save feature vectors atomically, preserving existing data on error."""
    path = Path(path)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.writer(file)
            writer.writerows(feature_vectors)

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

def create_neural_gas_params(neuron_count=80):

    """Create default Neural Gas training parameters."""

    if not isinstance(neuron_count, (int, np.integer)) or isinstance(neuron_count, (bool, np.bool_)):
        raise TypeError("neuron_count must be an integer")
    if neuron_count < 2:
        raise ValueError("neuron_count must be at least 2")

    return {
        "N": neuron_count,
        "MaxIt": 10,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 10,
        "lambda_final": 1,
        "T_initial": 1,
        "T_final": 8,
    }

