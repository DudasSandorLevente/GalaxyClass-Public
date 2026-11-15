import numpy as np
import pytest

from Source.FeatureExtraction import (
    feature_vector_length,
    build_feature_vector,
    extract_galaxy_features,
    create_neural_gas_params
)

@pytest.mark.parametrize(
    "neuron_count, expected",
    [(2, 12), (3, 17),  (10, 80), (80, 3405)]
)
def test_feature_vector_length(neuron_count, expected):
    assert feature_vector_length(neuron_count) == expected

def test_build_feature_vector():

    weight_density = np.array([
        [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
    ])

    connection_strength = np.array([
        [0.0, 0.8], [0.8, 0.0]
    ])

    result = build_feature_vector(
        label=2,
        ascension=180.0,
        declination=0.0,
        scale=0.25,
        redshift=0.05,
        weight_density=weight_density,
        connection_strength=connection_strength,
    )

    expected = np.array([
        0.2, 0.5, 0.5, 0.25, 0.05,
        0.1, 0.2, 0.3,
        0.4, 0.5, 0.6,
        0.8,
    ])

    np.testing.assert_allclose(result, expected)
    assert result.shape == (12,)

def test_extract_galaxy_features(monkeypatch):

    from Source import FeatureExtraction

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    weight_density = np.array([
        [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
    ])
    connection_strength = np.array([
        [0.0, 0.8], [0.8, 0.0]
    ])

    class FakeNeuralGasEpoch:

        def __init__(self, gray_image):
            assert gray_image.shape == (4, 4)

        def preparedImages(self, blur, bottom, top):
            return None, None

        def selectData(self, window):
            return np.zeros((4, 4))

        def collectData(self, selection):
            return np.array([[0.0, 0.0], [1.0, 1.0]])

        def runEpoch(self, params, collection, PlotFlag=False):
            return np.zeros((2, 2)), np.zeros((2, 2))

        def calculateStrength(self, selection, weight, connection, window):
            return connection_strength

        def calculateDensity(self, selection, weight, window):
            return weight_density

    monkeypatch.setattr(
        FeatureExtraction, "NeuralGasEpoch", FakeNeuralGasEpoch, raising=False
    )

    result = extract_galaxy_features(
        image=image,
        label=2,
        ascension=180.0,
        declination=0.0,
        scale=0.25,
        redshift=0.05,
        params={"N": 2},
        window_half_size=4,
    )

    expected = np.array([
        0.2, 0.5, 0.5, 0.25, 0.05,
        0.1, 0.2, 0.3,
        0.4, 0.5, 0.6,
        0.8,
    ])

    np.testing.assert_allclose(result, expected)

def test_build_feature_vector_rejects_invalid_connection_shape():

    weight_density = np.array([
        [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
    ])
    connection_strength = np.zeros((3, 3))

    with pytest.raises(ValueError, match="connection_strength must have shape"):
        build_feature_vector(
            label=2,
            ascension=180.0,
            declination=0.0,
            scale=0.25,
            redshift=0.05,
            weight_density=weight_density,
            connection_strength=connection_strength,
        )

def test_build_feature_vector_rejects_invalid_density_shape():

    weight_density = np.array([
        [0.1, 0.2], [0.3, 0.4]
    ])
    connection_strength = np.zeros((2, 2))

    with pytest.raises(ValueError, match="weight_density must have shape"):
        build_feature_vector(
            label=2,
            ascension=180.0,
            declination=0.0,
            scale=0.25,
            redshift=0.05,
            weight_density=weight_density,
            connection_strength=connection_strength,
        )

def test_build_feature_vector_rejects_zero_neurons():

    weight_density = np.empty((0, 3))
    connection_strength = np.empty((0, 0))

    with pytest.raises(ValueError, match="at least one neuron"):
        build_feature_vector(
            label=2,
            ascension=180.0,
            declination=0.0,
            scale=0.25,
            redshift=0.05,
            weight_density=weight_density,
            connection_strength=connection_strength,
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_build_feature_vector_rejects_non_finite_density(invalid_value):

    weight_density = np.array([
        [0.1, invalid_value, 0.3], [0.4, 0.5, 0.6]
    ])
    connection_strength = np.zeros((2, 2))

    with pytest.raises(ValueError, match="weight_density must contain only finite values"):
        build_feature_vector(
            label=2,
            ascension=180.0,
            declination=0.0,
            scale=0.25,
            redshift=0.05,
            weight_density=weight_density,
            connection_strength=connection_strength,
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_build_feature_vector_rejects_non_finite_connections(invalid_value):

    weight_density = np.array([
        [0.1, 0.2, 0.3],  [0.4, 0.5, 0.6]
    ])

    connection_strength = np.array([
        [0.0, invalid_value], [invalid_value, 0.0]
    ])

    with pytest.raises( ValueError, match="connection_strength must contain only finite values",):
        build_feature_vector(
            label=2,
            ascension=180.0,
            declination=0.0,
            scale=0.25,
            redshift=0.05,
            weight_density=weight_density,
            connection_strength=connection_strength,
        )

def test_create_neural_gas_params():

    params = create_neural_gas_params(neuron_count=80)

    assert params == {
        "N": 80,
        "MaxIt": 10,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 10,
        "lambda_final": 1,
        "T_initial": 1,
        "T_final": 8,
    }

@pytest.mark.parametrize("neuron_count", [2, 10, 40, 120])
def test_create_neural_gas_params_supports_different_neuron_counts(neuron_count):

    params = create_neural_gas_params(neuron_count=neuron_count)

    assert params["N"] == neuron_count
    assert params["MaxIt"] == 10
    assert params["epsilon_initial"] == 0.5
    assert params["epsilon_final"] == 0.1

@pytest.mark.parametrize("neuron_count", [-1, 0, 1])
def test_create_neural_gas_params_rejects_invalid_neuron_count(neuron_count):

    with pytest.raises(ValueError, match="neuron_count must be at least 2"):
        create_neural_gas_params(neuron_count=neuron_count)

@pytest.mark.parametrize("neuron_count", [2.5, 10.0, 80.5])
def test_create_neural_gas_params_rejects_float_neuron_count(neuron_count):

    with pytest.raises(TypeError,match="neuron_count must be an integer"):
        create_neural_gas_params(neuron_count=neuron_count)