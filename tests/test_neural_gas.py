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

@pytest.fixture
def sample_points():
    rng = np.random.default_rng(42)
    return rng.uniform(0, 255, size=(20, 2))

def test_connection_matrix_is_symmetric(ng_params, sample_points):

    model = NeuralGas(ng_params, random_state=42)
    _, connections = model.fit(sample_points, PlotFlag=False)

    np.testing.assert_array_equal(connections, connections.T)

def test_neuron_coordinates_are_valid(ng_params, sample_points):
    
    model = NeuralGas(ng_params, random_state=42)
    weights, _ = model.fit(sample_points, PlotFlag=False)

    assert weights.shape == (10, 2)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0)
    assert np.all(weights <= 255)

def test_neurons_have_no_self_connections(ng_params, sample_points):
    
    model = NeuralGas(ng_params, random_state=42)
    _, connections = model.fit(sample_points, PlotFlag=False)

    assert np.all(np.diag(connections) == 0)

def test_neural_gas_is_reproducible(ng_params, sample_points):

    model1 = NeuralGas(ng_params, random_state=42)
    weights1, connections1 = model1.fit(
        sample_points.copy(), PlotFlag=False
    )

    model2 = NeuralGas(ng_params, random_state=42)
    weights2, connections2 = model2.fit(
        sample_points.copy(), PlotFlag=False
    )

    np.testing.assert_array_equal(weights1, weights2)
    np.testing.assert_array_equal(connections1, connections2)

def test_tmax_parameter_is_not_required(ng_params, sample_points):
    
    params = ng_params.copy()
    params.pop("tmax")

    model = NeuralGas(params, random_state=42)
    weights, connections = model.fit(sample_points, PlotFlag=False)

    assert weights.shape == (params["N"], 2)
    assert connections.shape == (params["N"], params["N"])

def test_new_connection_starts_at_age_zero():

    connection = np.zeros((3, 3), dtype=int)
    age = np.zeros((3, 3), dtype=int)

    NeuralGas._update_connections(
        connection=connection,
        age=age,
        best=0,
        second=1,
        max_age=5,
    )

    assert connection[0, 1] == 1
    assert connection[1, 0] == 1

    assert age[0, 1] == 0
    assert age[1, 0] == 0

def test_old_connections_are_removed():

    connection = np.zeros((3, 3), dtype=int)
    age = np.zeros((3, 3), dtype=int)

    # Existing connection between neurons 0 and 2
    connection[0, 2] = 1
    connection[2, 0] = 1

    age[0, 2] = 5
    age[2, 0] = 5

    NeuralGas._update_connections(
        connection=connection,
        age=age,
        best=0,
        second=1,
        max_age=5,
    )

    # Old connection must be removed
    assert connection[0, 2] == 0
    assert connection[2, 0] == 0

    # New connection must remain
    assert connection[0, 1] == 1
    assert connection[1, 0] == 1

def test_neuron_weights_stay_within_input_range(ng_params):

    rng = np.random.default_rng(42)
    points = rng.uniform(50, 100, size=(20, 2))

    model = NeuralGas(ng_params, random_state=42)
    weights, _ = model.fit(points, PlotFlag=False)

    assert np.all(weights >= 0)
    assert np.all(weights <= 255)

def test_neural_gas_supports_three_dimensions(ng_params):

    rng = np.random.default_rng(42)
    points = rng.uniform(0, 255, size=(20, 3))

    model = NeuralGas(ng_params, random_state=42)
    weights, connections = model.fit(points, PlotFlag=False)

    assert weights.shape == (ng_params["N"], 3)
    assert np.all(np.isfinite(weights))
    assert connections.shape == (ng_params["N"], ng_params["N"])

def test_tmax_parameter_is_not_required(ng_params, sample_points):

    params = ng_params.copy()
    params.pop("tmax")

    model = NeuralGas(params, random_state=42)
    weights, connections = model.fit(sample_points, PlotFlag=False)

    assert weights.shape == (params["N"], 2)
    assert connections.shape == (params["N"], params["N"])

@pytest.mark.parametrize("invalid_n", [0, 1, -1, 2.5, True])
def test_invalid_neuron_count_raises_value_error(ng_params, invalid_n):

    params = ng_params.copy()
    params["N"] = invalid_n

    with pytest.raises(ValueError, match="N must be an integer"):
        NeuralGas(params, random_state=42)

@pytest.mark.parametrize("parameter", ["epsilon_initial","epsilon_final",])
@pytest.mark.parametrize("invalid_value", [-0.1, 0, 1.5, float("nan"), float("inf"), True, "invalid"])
def test_invalid_learning_rate_raises_value_error(ng_params, parameter, invalid_value):

    params = ng_params.copy()
    params[parameter] = invalid_value

    with pytest.raises(ValueError, match="must be between"):
        NeuralGas(params, random_state=42)

@pytest.mark.parametrize("parameter", ["lambda_initial","lambda_final"])
@pytest.mark.parametrize("invalid_value", [-1, 0, -0.5, float("nan"), float("inf"), True, "invalid"])
def test_invalid_lambda_raises_value_error(ng_params, parameter, invalid_value):

    params = ng_params.copy()
    params[parameter] = invalid_value

    with pytest.raises(ValueError, match="must be a positive finite number"):
        NeuralGas(params, random_state=42)

@pytest.mark.parametrize("parameter", ["T_initial","T_final"])
@pytest.mark.parametrize("invalid_value", [-1, 0, -0.5, float("nan"), float("inf"), True, "invalid"])
def test_invalid_connection_age_raises_value_error(ng_params, parameter, invalid_value):

    params = ng_params.copy()
    params[parameter] = invalid_value

    with pytest.raises(ValueError, match="must be a positive finite number"):
        NeuralGas(params, random_state=42)

@pytest.mark.parametrize("invalid_value", [-1, 0, 2.5, True, "invalid",  None])
def test_invalid_max_iterations_raises_value_error(ng_params, invalid_value):
    
    params = ng_params.copy()
    params["MaxIt"] = invalid_value

    with pytest.raises(ValueError, match="MaxIt must be a positive integer"):
        NeuralGas(params, random_state=42)

def test_fit_does_not_modify_input(ng_params, sample_points):
    
    original_points = sample_points.copy()

    model = NeuralGas(ng_params, random_state=42)
    model.fit(sample_points, PlotFlag=False)

    np.testing.assert_array_equal(sample_points, original_points)
