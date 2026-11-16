import numpy as np
import pytest

from Source.GraphProcessing import remove_isolated_nodes


def test_remove_isolated_nodes():

    weight = np.array([
        [10.0, 20.0], [15.0, 25.0], [30.0, 40.0], [50.0, 60.0]
    ])

    connection = np.array([
        [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0],  [0, 0, 0, 0]
    ])

    clean_weight, clean_connection = remove_isolated_nodes(
        weight, connection
    )

    expected_weight = weight[:2]
    expected_connection = connection[:2, :2]

    np.testing.assert_array_equal(
        clean_weight, expected_weight
    )

    np.testing.assert_array_equal(
        clean_connection, expected_connection
    )

def test_remove_isolated_nodes_when_all_isolated():
    weight = np.array([
        [10.0, 20.0],
        [30.0, 40.0],
    ])

    connection = np.zeros((2, 2))

    clean_weight, clean_connection = remove_isolated_nodes(
        weight, connection
    )

    assert clean_weight.shape == (0, 2)
    assert clean_connection.shape == (0, 0)


def test_remove_isolated_nodes_when_all_connected():

    weight = np.array([
        [10.0, 20.0], [30.0, 40.0]
    ])

    connection = np.array([
        [0, 1], [1, 0]
    ])

    clean_weight, clean_connection = remove_isolated_nodes(
        weight, connection
    )

    np.testing.assert_array_equal(clean_weight, weight)
    np.testing.assert_array_equal(clean_connection, connection)

@pytest.mark.parametrize("weight, connection",
    [
        # A neuronkoordináták nem (N, 2) alakúak
        (np.array([10.0, 20.0]),  np.zeros((1, 1))),
        # A kapcsolati mátrix nem négyzetes
        (np.zeros((3, 2)), np.zeros((3, 2))),
        # A neuronok és a kapcsolati mátrix mérete eltér
        (np.zeros((3, 2)), np.zeros((2, 2)))
    ]
)
def test_remove_isolated_nodes_rejects_invalid_shapes(weight, connection):

    with pytest.raises(ValueError):
        remove_isolated_nodes(weight, connection)

@pytest.mark.parametrize(
    "weight, connection",
    [
        # NaN neuronkoordináta
        (np.array([[np.nan, 10.0], [20.0, 30.0]]), np.array([[0, 1], [1, 0]])),
        # Végtelen neuronkoordináta
        (np.array([[np.inf, 10.0], [20.0, 30.0]]), np.array([[0, 1], [1, 0]])),
        # NaN kapcsolati érték
        (np.zeros((2, 2)), np.array([[0, np.nan], [1, 0]]) ),
        # Végtelen kapcsolati érték
        (np.zeros((2, 2)), np.array([[0, np.inf], [1, 0]])),
        # Nem numerikus neuronkoordináták
        (np.array([["a", "b"], ["c", "d"]]), np.zeros((2, 2))),
        # Nem numerikus kapcsolati mátrix
        (np.zeros((2, 2)), np.array([["a", "b"], ["c", "d"]]),)
    ]
)
def test_remove_isolated_nodes_rejects_invalid_values(weight, connection):

    with pytest.raises(ValueError):
        remove_isolated_nodes(weight, connection)