import numpy as np
import pytest

from Source.NeuralGas import NeuralGas, NeuralGasEpoch
from unittest.mock import patch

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

def test_plot_data_uses_row_column_coordinates():

    data = np.array([[10.0, 20.0], [30.0, 40.0]])

    with patch("matplotlib.pyplot.scatter") as mock_scatter:
        NeuralGas._NeuralGas__plotData(data)

    args, _ = mock_scatter.call_args

    np.testing.assert_array_equal(args[0], [20.0, 40.0])
    np.testing.assert_array_equal(args[1], [245.0, 225.0])

def test_plot_data_uses_row_column_coordinates():

    data = np.array([[10.0, 20.0], [30.0, 40.0]])

    with patch("matplotlib.pyplot.scatter") as mock_scatter:
        NeuralGas.__new__(NeuralGas)._NeuralGas__plotData(data)

    args, _ = mock_scatter.call_args

    np.testing.assert_array_equal(args[0], [20.0, 40.0])
    np.testing.assert_array_equal(args[1], [245.0, 225.0])

def test_plot_data_with_custom_image_height():

    data = np.array([[10.0, 20.0], [300.0, 40.0]])

    with patch("matplotlib.pyplot.scatter") as mock_scatter:
        NeuralGas.__new__(NeuralGas)._NeuralGas__plotData(
            data,
            image_height=512,
        )

    args, _ = mock_scatter.call_args

    np.testing.assert_array_equal(args[0], [20.0, 40.0])
    np.testing.assert_array_equal(args[1], [501.0, 211.0])

def test_plot_graph_with_custom_image_height():

    weight = np.array([[10.0, 20.0], [300.0, 40.0]])
    strength = np.array([[0.0, 1.0], [1.0, 0.0]])
    neural_gas = NeuralGas.__new__(NeuralGas)

    with (
        patch("matplotlib.pyplot.plot") as mock_plot,
        patch("matplotlib.pyplot.scatter") as mock_scatter,
    ):
        neural_gas._NeuralGas__plotGraph(
            weight, strength, image_height=512,
        )

    # A két neuront összekötő él
    plot_args, _ = mock_plot.call_args
    np.testing.assert_array_equal(plot_args[0], [20.0, 40.0])
    np.testing.assert_array_equal(plot_args[1], [501.0, 211.0])

    # A neuronok pozíciói
    scatter_args, _ = mock_scatter.call_args
    np.testing.assert_array_equal(scatter_args[0], [20.0, 40.0])
    np.testing.assert_array_equal(scatter_args[1], [501.0, 211.0])

    mock_plot.assert_called_once()
    mock_scatter.assert_called_once()

def test_show_result_passes_image_height():

    neural_gas = NeuralGas.__new__(NeuralGas)

    data = np.array([[10.0, 20.0]])
    weight = np.array([[30.0, 40.0]])
    strength = np.array([[0.0]])

    with (
        patch.object(neural_gas, "_NeuralGas__figurePlot"),
        patch.object(neural_gas, "_NeuralGas__plotData") as mock_plot_data,
        patch.object(neural_gas, "_NeuralGas__plotGraph") as mock_plot_graph,
        patch.object(neural_gas, "_NeuralGas__showFigure"),
    ):
        neural_gas.showResult(
            data,
            weight,
            strength,
            image_height=512,
        )

    mock_plot_data.assert_called_once_with(
        data,
        image_height=512,
    )

    mock_plot_graph.assert_called_once_with(
        weight,
        strength,
        image_height=512,
    )

def test_show_result_passes_image_dimensions():

    neural_gas = NeuralGas.__new__(NeuralGas)

    data = np.array([[10.0, 20.0]])
    weight = np.array([[30.0, 40.0]])
    strength = np.array([[0.0]])

    with (
        patch.object(neural_gas, "_NeuralGas__figurePlot"),
        patch.object(neural_gas, "_NeuralGas__plotData"),
        patch.object(neural_gas, "_NeuralGas__plotGraph"),
        patch.object(
            neural_gas,  "_NeuralGas__showFigure",
        ) as mock_show_figure,
    ):
        neural_gas.showResult(
            data, weight, strength,
            image_height=512, image_width=768,
        )

    mock_show_figure.assert_called_once_with(
        image_height=512, image_width=768,
    )

def test_show_figure_uses_image_dimensions():

    neural_gas = NeuralGas.__new__(NeuralGas)

    with (
        patch("matplotlib.pyplot.gca") as mock_gca,
        patch("matplotlib.pyplot.legend"),
        patch("matplotlib.pyplot.xlim") as mock_xlim,
        patch("matplotlib.pyplot.ylim") as mock_ylim,
        patch("matplotlib.pyplot.title"),
        patch("matplotlib.pyplot.xlabel"),
        patch("matplotlib.pyplot.ylabel"),
        patch("matplotlib.pyplot.axis"),
        patch("matplotlib.pyplot.grid"),
        patch("matplotlib.pyplot.show"),
    ):
        neural_gas._NeuralGas__showFigure(
            image_height=512, image_width=768,
        )

    mock_xlim.assert_called_once_with(0, 767)
    mock_ylim.assert_called_once_with(0, 511)
    mock_gca.return_value.set_aspect.assert_called_once_with(
        'equal', adjustable='box'
    )

def test_calculate_window_sum_includes_last_pixel():

    selection = np.zeros((256, 256), dtype=np.uint8)
    selection[255, 255] = 255

    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    result = neural_gas._NeuralGasEpoch__calculateWindowSum(
        selection, item=np.array([255.0, 255.0]), window=1
    )

    assert result == pytest.approx(1.0 / 9.0)

def test_calculate_window_sum_with_rectangular_image():

    selection = np.zeros((128, 320), dtype=np.uint8)
    selection[127, 319] = 255

    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas._NeuralGasEpoch__calculateWindowSum(
        selection, item=np.array([127.0, 319.0]), window=1
    )

    assert result == pytest.approx(1.0 / 9.0)

def test_calculate_window_sum_at_image_corner():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas._NeuralGasEpoch__calculateWindowSum(
        selection,  item=np.array([0.0, 0.0]), window=1
    )

    assert result == pytest.approx(4.0 / 9.0)

def test_calculate_density_with_rectangular_image():

    selection = np.full((128, 320), 255, dtype=np.uint8)
    weight = np.array([
        [0.0, 0.0], [127.0, 319.0], [63.5, 159.5]
    ])

    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )
    expected_coordinates = np.array([
        [0.0, 0.0], [1.0, 1.0], [0.5, 0.5]
    ])
    np.testing.assert_allclose(
        result[:, :2], expected_coordinates
    )

    assert result.shape == (3, 3)

@pytest.mark.parametrize("shape", [(1, 10), (10, 1), (1, 1)])
def test_calculate_density_rejects_single_pixel_dimensions(shape):

    selection = np.full(shape, 255, dtype=np.uint8)
    weight = np.array([[0.0, 0.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="image dimensions"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

def test_calculate_density_rejects_non_array_selection():

    selection = [[255, 255], [255, 255]]
    weight = np.array([[0.0, 0.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection must be a NumPy array"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("shape", [(10,), (2, 3, 4)])
def test_calculate_density_rejects_non_2d_selection(shape):

    selection = np.full(shape, 255, dtype=np.uint8)
    weight = np.array([[0.0, 0.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection must be a 2D array"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("dtype", [np.str_, object])
def test_calculate_density_rejects_non_numeric_selection(dtype):

    selection = np.full((5, 5), "invalid", dtype=dtype)
    weight = np.array([[2.0, 2.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection must have a real numeric dtype"):
        neural_gas.calculateDensity(
            selection,  weight, window=1
        )

@pytest.mark.parametrize("invalid_value", [np.nan,  np.inf,  -np.inf])
def test_calculate_density_rejects_non_finite_selection(invalid_value):

    selection = np.full((5, 5), 255.0)
    selection[2, 2] = invalid_value

    weight = np.array([[2.0, 2.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection must contain only finite values"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

def test_calculate_density_rejects_non_array_weight():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = [[2.0, 2.0]]
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight must be a NumPy array"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 3), (2, 2, 2)])
def test_calculate_density_rejects_invalid_weight_shape(shape):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.zeros(shape, dtype=float)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight must have shape"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("dtype", [np.str_, object])
def test_calculate_density_rejects_non_numeric_weight(dtype):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.full((2, 2), "invalid", dtype=dtype)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight must have a real numeric dtype"):
        neural_gas.calculateDensity(
            selection, weight,  window=1
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_calculate_density_rejects_non_finite_weight(invalid_value):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [2.0, 2.0]])
    weight[0, 0] = invalid_value
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight must contain only finite values"):
        neural_gas.calculateDensity(
            selection, weight,  window=1
        )

@pytest.mark.parametrize("coordinates", [[-1.0, 2.0], [5.0, 2.0], [2.0, -1.0], [2.0, 5.0]])
def test_calculate_density_handles_out_of_bounds_weight(coordinates):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([coordinates])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))

@pytest.mark.parametrize("window", [1.5, "2", None, True])
def test_calculate_density_rejects_invalid_window_type(window):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="window must be a positive integer"):
        neural_gas.calculateDensity(
            selection, weight, window=window
        )

@pytest.mark.parametrize("window", [0, -1, -5])
def test_calculate_density_rejects_non_positive_window(window):

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="window must be a positive integer"):
        neural_gas.calculateDensity(
            selection, weight, window=window
        )

def test_calculate_density_handles_empty_weight():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.empty((0, 2), dtype=float)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    assert result.shape == (0, 3)
    assert result.dtype == float
    assert result.size == 0

def test_calculate_density_with_single_neuron():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[2.0, 3.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    assert result.shape == (1, 3)

    np.testing.assert_allclose(
        result[0], [0.5, 0.75, 1.0]
    )

def test_calculate_density_with_multiple_neurons():

    selection = np.zeros((5, 5), dtype=np.uint8)
    selection[1, 1] = 255
    weight = np.array([[1.0, 1.0], [3.0, 3.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight,  window=1
    )

    np.testing.assert_allclose(
        result,[[0.25, 0.25, 1.0 / 9.0], [0.75, 0.75, 0.0]]
    )

def test_calculate_density_with_empty_selection():

    selection = np.zeros((5, 5), dtype=np.uint8)
    weight = np.array([[1.0, 1.0],[2.0, 3.0], [4.0, 4.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result,[[0.25, 0.25, 0.0], [0.50, 0.75, 0.0], [1.00, 1.00, 0.0]]
    )

def test_calculate_density_with_full_selection():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [0.0, 0.0], [4.0, 4.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result, [[0.5, 0.5, 1.0], [0.0, 0.0, 4.0 / 9.0], [1.0, 1.0, 4.0 / 9.0]]
    )

@pytest.mark.parametrize("window, expected_density", [(1, 1.0 / 9.0), (2, 1.0 / 25.0), (3, 1.0 / 49.0)])
def test_calculate_density_with_different_window_sizes(window, expected_density):

    selection = np.zeros((9, 9), dtype=np.uint8)
    selection[4, 4] = 255
    weight = np.array([[4.0, 4.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=window
    )

    np.testing.assert_allclose(
        result[0], [0.5, 0.5, expected_density]
    )

def test_calculate_density_preserves_row_column_order():

    selection = np.zeros((6, 10), dtype=np.uint8)
    selection[2, 7] = 255
    weight = np.array([[2.0, 7.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result[0], [2.0 / 5.0, 7.0 / 9.0, 1.0 / 9.0]
    )

def test_calculate_density_rounds_fractional_coordinates():

    selection = np.zeros((7, 7), dtype=np.uint8)
    selection[2, 4] = 255
    weight = np.array([[2.4, 3.6]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result[0], [2.4 / 6.0, 3.6 / 6.0, 1.0 / 9.0]
    )

def test_calculate_density_rounds_half_coordinates_to_even():

    selection = np.zeros((9, 9), dtype=np.uint8)
    selection[2, 4] = 255
    weight = np.array([[2.5, 3.5]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    result = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result[0], [2.5 / 8.0, 3.5 / 8.0, 1.0 / 9.0]
    )

def test_calculate_strength_with_single_connection():

    selection = np.zeros((7, 7), dtype=np.uint8)

    selection[1, 1] = 255
    selection[1, 2] = 255
    selection[5, 5] = 255

    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result, [[0.0, 1.0 / 9.0], [1.0 / 9.0, 0.0]]
    )

def test_calculate_strength_without_connections():

    selection = np.full((7, 7), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0],  [3.0, 3.0], [5.0, 5.0]])
    connection = np.zeros((3, 3), dtype=int)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result,np.zeros((3, 3))
    )

def test_calculate_strength_with_multiple_connections():

    selection = np.zeros((9, 9), dtype=np.uint8)

    # Első neuron: 3 kijelölt pixel
    selection[1, 1] = 255
    selection[1, 2] = 255
    selection[2, 1] = 255

    # Második neuron: 2 kijelölt pixel
    selection[4, 4] = 255
    selection[4, 5] = 255

    # Harmadik neuron: 1 kijelölt pixel
    selection[7, 7] = 255

    weight = np.array([[1.0, 1.0], [4.0, 4.0], [7.0, 7.0]])
    connection = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result, [[0.0, 2.0 / 9.0, 1.0 / 9.0], [2.0 / 9.0, 0.0, 1.0 / 9.0], [1.0 / 9.0, 1.0 / 9.0, 0.0]]
    )

def test_calculate_strength_with_missing_connection():

    selection = np.zeros((9, 9), dtype=np.uint8)

    selection[1, 1] = 255
    selection[4, 4] = 255
    selection[7, 7] = 255

    weight = np.array([[1.0, 1.0], [4.0, 4.0], [7.0, 7.0]])

    # Csak a 0–1 és az 1–2 kapcsolat létezik.
    connection = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result, [[0.0, 1.0 / 9.0, 0.0], [1.0 / 9.0, 0.0, 1.0 / 9.0], [0.0, 1.0 / 9.0, 0.0]]
    )

def test_calculate_strength_with_different_connection_values():

    selection = np.zeros((7, 7), dtype=np.uint8)

    selection[1, 1] = 255
    selection[5, 5] = 255

    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    for connection_value in [1, 2, 5, 10]:
        connection = np.array([[0, connection_value], [connection_value, 0]])
        result = neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )
        np.testing.assert_allclose(
            result,  [[0.0, 1.0 / 9.0], [1.0 / 9.0, 0.0]]
        )

@pytest.mark.parametrize("connection_value", [-1, -2, -10])
def test_calculate_strength_with_negative_connection_values(connection_value):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, connection_value], [connection_value, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection,  window=1
    )

    np.testing.assert_allclose(
        result, np.zeros((2, 2))
    )

def test_calculate_strength_with_asymmetric_connections():

    selection = np.zeros((7, 7), dtype=np.uint8)
    selection[1, 1] = 255
    selection[5, 5] = 255

    weight = np.array([[1.0, 1.0], [5.0, 5.0]])

    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    connection = np.array([[0, 1], [0, 0]])

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result, [[0.0, 1.0 / 9.0], [1.0 / 9.0, 0.0]]
    )

def test_calculate_strength_with_lower_triangle_connection():

    selection = np.zeros((7, 7), dtype=np.uint8)
    selection[1, 1] = 255
    selection[5, 5] = 255

    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    connection = np.array([[0, 0], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        result, np.zeros((2, 2))
    )

def test_calculate_strength_with_empty_weights():

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.empty((0, 2), dtype=float)
    connection = np.empty((0, 0), dtype=int)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection,  weight, connection, window=1
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (0, 0)
    assert result.dtype == float

@pytest.mark.parametrize("connection", [np.zeros((2, 3)), np.zeros((3, 2)), np.zeros((3, 3)), np.zeros((1, 1))])
def test_calculate_strength_rejects_invalid_connection_shape(connection):

    selection = np.zeros((7, 7), dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="connection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("connection", [None, [], [[0, 1], [1, 0]], "invalid"])
def test_calculate_strength_rejects_non_array_connection(connection):

    selection = np.zeros((7, 7), dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="connection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("connection", [
    np.array([["0", "1"], ["1", "0"]]),
    np.array([[None, None], [None, None]], dtype=object),
    np.array([[0j, 1j], [1j, 0j]]),
    np.array([[False, True], [True, False]])
])
def test_calculate_strength_rejects_non_numeric_connection(connection):

    selection = np.zeros((7, 7), dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="connection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_calculate_strength_rejects_non_finite_connection(invalid_value):

    selection = np.zeros((7, 7), dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [5.0, 5.0]])
    connection = np.array([[0.0, invalid_value], [invalid_value, 0.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="connection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("window", [0, -1, 1.5, True, False, None, "2"])
def test_calculate_strength_rejects_invalid_window(window):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="window"):
        neural_gas.calculateStrength(
            selection,  weight, connection, window=window
        )

@pytest.mark.parametrize("selection", [None, [], [[0, 255], [255, 0]], "invalid"])
def test_calculate_strength_rejects_non_array_selection(selection):

    weight = np.array([[1.0, 1.0], [3.0, 3.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("selection", [np.array([0, 255, 0]), np.zeros((3, 3, 3), dtype=np.uint8)])
def test_calculate_strength_rejects_invalid_selection_dimensions(selection):

    weight = np.array([[1.0, 1.0], [2.0, 2.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("selection", [
    np.full((7, 7), "x", dtype=str),
    np.full((7, 7), 1 + 2j, dtype=complex),
    np.full((7, 7), None, dtype=object)
])
def test_calculate_strength_rejects_non_numeric_selection(selection):

    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_calculate_strength_rejects_non_finite_selection(invalid_value):

    selection = np.full((7, 7), 255.0)
    selection[3, 3] = invalid_value
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (1, 5), (5, 1), (1, 1)])
def test_calculate_strength_rejects_too_small_selection(shape):

    selection = np.zeros(shape, dtype=np.uint8)
    weight = np.array([[0.0, 0.0], [0.0, 0.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="image dimensions"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("weight", [None, [], [[1.0, 1.0], [3.0, 3.0]], "invalid"])
def test_calculate_strength_rejects_non_array_weight(weight):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight"):
        neural_gas.calculateStrength(
            selection, weight, connection,  window=1
        )

@pytest.mark.parametrize("weight", [
    np.array([1.0, 2.0]),
    np.zeros((2, 3)),
    np.zeros((2, 1)),
    np.zeros((2, 2, 2))
])
def test_calculate_strength_rejects_invalid_weight_shape(weight):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    connection = np.zeros((len(weight), len(weight)), dtype=int)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("weight", [
    np.array([["1", "2"], ["3", "4"]]),
    np.array([[1 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]]),
    np.array([[None, None], [None, None]], dtype=object)
])
def test_calculate_strength_rejects_non_numeric_weight(weight):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    connection = np.zeros((2, 2), dtype=int)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf,  -np.inf])
def test_calculate_strength_rejects_non_finite_weight(invalid_value):

    selection = np.full((7, 7), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [4.0, invalid_value]])
    connection = np.zeros((2, 2), dtype=int)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="weight"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

def test_calculate_strength_returns_float_array():

    selection = np.full((7, 7), 255, dtype=np.uint8)
    weight = np.array([[2, 2], [4, 4]], dtype=np.int32)
    connection = np.array([[0, 1], [1, 0]], dtype=np.int32)
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.floating)
    assert result.shape == (2, 2)
    assert np.all(np.isfinite(result))

def test_calculate_strength_returns_symmetric_matrix():

    selection = np.full((9, 9), 255, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]])
    connection = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_array_equal(result, result.T)

    assert result[0, 1] > 0
    assert result[1, 2] > 0
    assert result[0, 2] == 0

def test_calculate_strength_does_not_modify_inputs():

    selection = np.full((7, 7), 255, dtype=np.uint8)
    selection[0, 0] = 0
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1],  [1, 0]])
    selection_before = selection.copy()
    weight_before = weight.copy()
    connection_before = connection.copy()
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_array_equal(
        selection, selection_before
    )
    np.testing.assert_array_equal(
        weight, weight_before
    )
    np.testing.assert_array_equal(
        connection, connection_before
    )

def test_calculate_strength_values_are_between_zero_and_one():

    selection = np.zeros((9, 9), dtype=np.uint8)

    selection[1:4, 1:4] = 255
    selection[5:8, 5:8] = 128

    weight = np.array([[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]])
    connection = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    result = neural_gas.calculateStrength(
        selection, weight, connection, window=1
    )

    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0)

@pytest.mark.parametrize("invalid_value", [-1, -0.5, -255])
def test_calculate_strength_rejects_negative_selection(invalid_value,):

    selection = np.full((7, 7), 255.0)
    selection[3, 3] = invalid_value

    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("invalid_value", [256, 255.5, 1000])
def test_calculate_strength_rejects_selection_above_255(invalid_value):

    selection = np.full((7, 7), 255.0)
    selection[3, 3] = invalid_value
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateStrength(
            selection, weight, connection, window=1
        )

@pytest.mark.parametrize("invalid_value", [-1, -0.5, -255])
def test_calculate_density_rejects_negative_selection(invalid_value):

    selection = np.full((7, 7), 255.0)
    selection[3, 3] = invalid_value
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("invalid_value", [256, 255.5, 1000])
def test_calculate_density_rejects_selection_above_255(invalid_value):

    selection = np.full((7, 7), 255.0)
    selection[3, 3] = invalid_value
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)

    with pytest.raises(ValueError, match="selection"):
        neural_gas.calculateDensity(
            selection, weight, window=1
        )

@pytest.mark.parametrize("pixel_value", [0, 255])
def test_density_and_strength_accept_selection_boundaries(pixel_value):

    selection = np.full((7, 7), pixel_value, dtype=np.uint8)
    weight = np.array([[2.0, 2.0], [4.0, 4.0]])
    connection = np.array([[0, 1], [1, 0]])
    neural_gas = NeuralGasEpoch.__new__(NeuralGasEpoch)
    density = neural_gas.calculateDensity(
        selection, weight, window=1
    )

    strength = neural_gas.calculateStrength(
        selection,  weight, connection, window=1
    )

    assert np.all(np.isfinite(density))
    assert np.all(np.isfinite(strength))

    np.testing.assert_allclose(
        density[:, 2], pixel_value / 255.0
    )

    np.testing.assert_allclose(
        strength[0, 1], pixel_value / 255.0
    )

def test_calculate_strength_matches_legacy_method():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(gray_image=np.zeros((5, 5), dtype=np.uint8))
    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [3.0, 3.0]])
    connection = np.array([[0, 1], [1, 0]])

    expected = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    actual = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_array_equal(actual, expected)

def test_calculate_strength_computes_density_once_per_neuron(monkeypatch):

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )
    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    connection = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    calls = []
    original = epoch._NeuralGasEpoch__calculateWindowSum

    def counting_window_sum(selection, item, window):
        calls.append(tuple(item))
        return original(selection, item, window)

    monkeypatch.setattr(
        epoch, "_NeuralGasEpoch__calculateWindowSum", counting_window_sum,
    )

    epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    assert len(calls) == len(weight)

def test_calculate_strength_skips_density_for_unconnected_neurons(monkeypatch):

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )
    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    # The third neuron has no active connections.
    connection = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    calls = []

    original = epoch._NeuralGasEpoch__calculateWindowSum

    def counting_window_sum(selection, item, window):
        calls.append(tuple(item))
        return original(selection, item, window)

    monkeypatch.setattr(
        epoch, "_NeuralGasEpoch__calculateWindowSum", counting_window_sum,
    )

    epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    assert len(calls) == 2
    assert (3.0, 3.0) not in calls

def test_calculate_strength_no_connections_skips_density(monkeypatch):

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )
    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])

    connection = np.zeros((3, 3), dtype=int)

    def unexpected_window_sum(selection, item, window):
        raise AssertionError(
            "Density must not be calculated without active connections"
        )

    monkeypatch.setattr(
        epoch, "_NeuralGasEpoch__calculateWindowSum", unexpected_window_sum,
    )

    result = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_array_equal(
        result, np.zeros((3, 3), dtype=float),
    )

    assert result.dtype == float

def test_calculate_strength_with_zero_neurons():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.empty((0, 2), dtype=float)
    connection = np.empty((0, 0), dtype=int)

    result = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    assert result.shape == (0, 0)
    assert result.dtype == float
    assert result.size == 0

def test_calculate_density_with_zero_neurons():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.empty((0, 2), dtype=float)

    result = epoch.calculateDensity(
        selection, weight, window=1
    )

    assert result.shape == (0, 3)
    assert result.dtype == float
    assert result.size == 0

def test_calculate_density_does_not_modify_inputs():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.array([[1.0, 1.0], [3.0, 3.0]])
    selection_before = selection.copy()
    weight_before = weight.copy()

    epoch.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_array_equal(selection, selection_before)
    np.testing.assert_array_equal(weight, weight_before)

def test_calculate_density_normalizes_rectangular_image_coordinates():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 9), dtype=np.uint8)
    )

    selection = np.full((5, 9), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 4.0], [4.0, 8.0]
    ])

    result = epoch.calculateDensity(
        selection, weight, window=1
    )

    expected_coordinates = np.array([
        [0.0, 0.0], [0.5, 0.5], [1.0, 1.0]
    ])

    np.testing.assert_allclose(
        result[:, :2], expected_coordinates
    )

    assert result.shape == (3, 3)

def test_calculate_density_values_on_rectangular_image():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 9), dtype=np.uint8)
    )

    selection = np.full((5, 9), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 4.0], [4.0, 8.0]
    ])

    result = epoch.calculateDensity(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result[:, 2], [4 / 9, 1.0, 4 / 9]
    )

def test_calculate_strength_uses_minimum_density():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 9), dtype=np.uint8)
    )

    selection = np.full((5, 9), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0],  # Corner: density = 4/9
        [2.0, 4.0],  # Center: density = 1
    ])

    connection = np.array([
        [0, 1], [1, 0]
    ])

    result = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    expected = np.array([
        [0.0, 4 / 9], [4 / 9, 0.0]
    ])

    np.testing.assert_allclose(result, expected)

def test_calculate_strength_zero_when_one_density_is_zero():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((7, 7), dtype=np.uint8)
    )

    selection = np.zeros((7, 7), dtype=np.uint8)
    selection[1, 1] = 255

    weight = np.array([
        [1.0, 1.0], [5.0, 5.0]
    ])

    connection = np.array([
        [0, 1], [1, 0]
    ])

    result = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    expected = np.zeros((2, 2), dtype=float)

    np.testing.assert_array_equal(result, expected)

def test_calculate_strength_self_connection_uses_own_density():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 2.0]
    ])

    connection = np.array([
        [1, 0], [0, 1]
    ])

    result = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    expected = np.array([
        [4 / 9, 0.0], [0.0, 1.0]
    ])

    np.testing.assert_allclose(result, expected)

def test_density_and_strength_use_consistent_local_density():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 2.0]
    ])

    connection = np.array([
        [1, 0], [0, 1]
    ])

    density = epoch.calculateDensity(
        selection, weight, window=1
    )

    strength = epoch.calculateStrength(
        selection, weight, connection, window=1
    )

    np.testing.assert_allclose(
        np.diag(strength), density[:, 2]
    )

def test_calculate_local_densities_returns_expected_values():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 2.0], [4.0, 4.0]
    ])

    result = epoch._calculate_local_densities(
        selection, weight, window=1
    )

    np.testing.assert_allclose(
        result, [4 / 9, 1.0, 4 / 9]
    )

    assert result.shape == (3,)
    assert result.dtype == float

def test_calculate_local_densities_with_zero_neurons():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)
    weight = np.empty((0, 2), dtype=float)

    result = epoch._calculate_local_densities(
        selection, weight, window=1
    )

    assert result.shape == (0,)
    assert result.dtype == float
    assert result.size == 0

def test_calculate_local_densities_does_not_modify_inputs():

    import numpy as np
    from Source.NeuralGas import NeuralGasEpoch

    epoch = NeuralGasEpoch(
        gray_image=np.zeros((5, 5), dtype=np.uint8)
    )

    selection = np.full((5, 5), 255, dtype=np.uint8)

    weight = np.array([
        [0.0, 0.0], [2.0, 2.0], [4.0, 4.0]
    ])

    selection_before = selection.copy()
    weight_before = weight.copy()

    epoch._calculate_local_densities(
        selection, weight, window=1
    )

    np.testing.assert_array_equal(selection, selection_before)
    np.testing.assert_array_equal(weight, weight_before)

import pytest
import numpy as np
from Source.NeuralGas import NeuralGas


@pytest.mark.parametrize("data", [np.array([1.0, 2.0]), np.zeros((2, 2, 2))])
def test_fit_rejects_non_2d_data(data):

    params = {
        "N": 2,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    with pytest.raises(ValueError, match="data must be a 2D array"):
        gas.fit(data, PlotFlag=False)

def test_fit_rejects_empty_data():
    import numpy as np
    import pytest
    from Source.NeuralGas import NeuralGas

    params = {
        "N": 2,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.empty((0, 2), dtype=float)

    with pytest.raises(ValueError, match="data must contain at least one point"):
        gas.fit(data, PlotFlag=False)

def test_fit_rejects_zero_feature_dimensions():

    import numpy as np
    import pytest
    from Source.NeuralGas import NeuralGas

    params = {
        "N": 2,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.empty((3, 0), dtype=float)

    with pytest.raises(ValueError, match="data must contain at least one feature"):
        gas.fit(data, PlotFlag=False)

def test_fit_rejects_non_numeric_data():

    import numpy as np
    import pytest
    from Source.NeuralGas import NeuralGas

    params = {
        "N": 2,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        ["a", "b"], ["c", "d"]
    ])

    with pytest.raises(ValueError, match="data must have a real numeric dtype"):
        gas.fit(data, PlotFlag=False)

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_fit_rejects_non_finite_data(invalid_value):

    params = {
        "N": 2,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [1.0, 2.0], [3.0, invalid_value]
    ])

    with pytest.raises(ValueError, match="data must contain only finite values"):
        gas.fit(data, PlotFlag=False)

def test_fit_initializes_weights_within_data_bounds():

    params = {
        "N": 3,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [10.0, 20.0], [10.0, 20.0]
    ])

    weight, _ = gas.fit(data, PlotFlag=False)

    np.testing.assert_allclose(
        weight,np.full((3, 2), [10.0, 20.0])
    )

def test_fit_initial_weights_respect_each_dimension():

    params = {
        "N": 3,
        "MaxIt": 1,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [10.0, 100.0], [20.0, 300.0]
    ])

    weight, _ = gas.fit(data, PlotFlag=False)

    assert np.all(weight[:, 0] >= 10.0)
    assert np.all(weight[:, 0] <= 20.0)

    assert np.all(weight[:, 1] >= 100.0)
    assert np.all(weight[:, 1] <= 300.0)

def test_fit_is_reproducible_with_same_random_state():

    params = {
        "N": 3,
        "MaxIt": 2,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    data = np.array([
        [10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]
    ])

    gas1 = NeuralGas(params, random_state=42)
    gas2 = NeuralGas(params, random_state=42)

    weight1, connection1 = gas1.fit(data, PlotFlag=False)
    weight2, connection2 = gas2.fit(data, PlotFlag=False)

    np.testing.assert_array_equal(weight1, weight2)
    np.testing.assert_array_equal(connection1, connection2)

def test_fit_returns_symmetric_connection_matrix():

    params = {
        "N": 4,
        "MaxIt": 3,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]
    ])

    _, connection = gas.fit(data, PlotFlag=False)

    assert connection.shape == (4, 4)
    np.testing.assert_array_equal(connection, connection.T)
    assert np.all(np.diag(connection) == 0)

def test_update_connections_removes_expired_links():

    connection = np.zeros((3, 3), dtype=int)
    age = np.zeros((3, 3), dtype=int)

    # Meglévő kapcsolat a 0. és 2. neuron között.
    connection[0, 2] = 1
    connection[2, 0] = 1

    # A kapcsolat a következő öregedéskor lejár.
    age[0, 2] = 2
    age[2, 0] = 2

    NeuralGas._update_connections(
        connection, age, best=0, second=1, max_age=2
    )

    # A régi kapcsolat megszűnik.
    assert connection[0, 2] == 0
    assert connection[2, 0] == 0

    # Az új kapcsolat létrejön.
    assert connection[0, 1] == 1
    assert connection[1, 0] == 1

    # Az új kapcsolat életkora nulla.
    assert age[0, 1] == 0
    assert age[1, 0] == 0

def test_update_connections_preserves_links_at_max_age():

    connection = np.zeros((3, 3), dtype=int)
    age = np.zeros((3, 3), dtype=int)

    # Meglévő kapcsolat a 0. és 2. neuron között.
    connection[0, 2] = 1
    connection[2, 0] = 1

    # Egy öregedési lépés után pontosan eléri a határt.
    age[0, 2] = 1
    age[2, 0] = 1

    NeuralGas._update_connections(
        connection, age, best=0, second=1, max_age=2
    )

    # A régi kapcsolat még megmarad.
    assert connection[0, 2] == 1
    assert connection[2, 0] == 1

    # Az életkor pontosan a maximális érték.
    assert age[0, 2] == 2
    assert age[2, 0] == 2

    # Az új kapcsolat is létrejön.
    assert connection[0, 1] == 1
    assert connection[1, 0] == 1

def test_fit_does_not_modify_input_data():

    params = {
        "N": 3,
        "MaxIt": 2,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 2.0,
        "T_final": 1.0,
    }

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]
    ])

    original_data = data.copy()

    gas.fit(data, PlotFlag=False)

    np.testing.assert_array_equal(data, original_data)

def test_schedule_parameter_reaches_exact_endpoints():

    from Source.NeuralGas import NeuralGas

    assert NeuralGas._schedule_parameter(
        initial=0.5, final=0.1, step=0, total_steps=10
    ) == pytest.approx(0.5)

    assert NeuralGas._schedule_parameter(
        initial=0.5, final=0.1, step=9, total_steps=10
    ) == pytest.approx(0.1)

def test_fit_uses_schedule_for_all_parameters(monkeypatch):

    params = {
        "N": 2,
        "MaxIt": 2,
        "epsilon_initial": 0.5,
        "epsilon_final": 0.1,
        "lambda_initial": 2.0,
        "lambda_final": 0.5,
        "T_initial": 3.0,
        "T_final": 1.0,
    }

    calls = []
    original = NeuralGas._schedule_parameter

    def recording_schedule(initial, final, step, total_steps):
        calls.append((initial, final, step, total_steps))
        return original(initial, final, step, total_steps)

    monkeypatch.setattr(
        NeuralGas, "_schedule_parameter", staticmethod(recording_schedule),
    )

    gas = NeuralGas(params, random_state=42)

    data = np.array([
        [10.0, 20.0], [30.0, 40.0]
    ])

    gas.fit(data, PlotFlag=False)

    assert calls == [
        (initial, final, step, 4)
        for step in range(4)
        for initial, final in [
            (0.5, 0.1), (2.0, 0.5), (3.0, 1.0)
        ]
    ]

