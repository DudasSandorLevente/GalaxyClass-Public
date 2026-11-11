import numpy as np
import pytest

from Source.NeuralGas import NeuralGas

@pytest.fixture
def ng_params():
    return {
        "N": 10,
        "MaxIt": 2,
        "tmax": 100,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 5,
        "lambda_final": 1,
        "T_initial": 1,
        "T_final": 8,
    }

def test_connection_matrix_is_symmetric(ng_params):
    rng = np.random.default_rng(42)
    points = rng.uniform(0, 255, size=(20, 2))

    model = NeuralGas(ng_params)
    _, connections = model.fit(points, PlotFlag=False)

    np.testing.assert_array_equal(connections, connections.T)

def test_neuron_coordinates_are_valid(ng_params):
    
    rng = np.random.default_rng(42)
    points = rng.uniform(0, 255, size=(20, 2))

    model = NeuralGas(ng_params)
    weights, _ = model.fit(points, PlotFlag=False)

    assert weights.shape == (10, 2)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0)
    assert np.all(weights <= 255)

def test_neurons_have_no_self_connections(ng_params):
    
    rng = np.random.default_rng(42)
    points = rng.uniform(0, 255, size=(20, 2))

    model = NeuralGas(ng_params)
    _, connections = model.fit(points, PlotFlag=False)

    assert np.all(np.diag(connections) == 0)
