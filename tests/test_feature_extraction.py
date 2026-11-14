import numpy as np
import pytest

from Source.FeatureExtraction import (
    feature_vector_length,
    build_feature_vector,
    extract_galaxy_features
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