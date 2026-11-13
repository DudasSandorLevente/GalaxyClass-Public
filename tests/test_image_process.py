import numpy as np
import pytest

from Source.ImageProcess import ImageProcess


def test_select_data_is_reproducible():

    image = np.full((32, 32), 128, dtype=np.uint8)

    processor1 = ImageProcess(image.copy(), random_state=42)
    processor2 = ImageProcess(image.copy(), random_state=42)

    selection1 = processor1.selectData(image.copy(), window=4)
    selection2 = processor2.selectData(image.copy(), window=4)

    np.testing.assert_array_equal(selection1, selection2)

def test_collect_data_is_reproducible():

    image = np.full((32, 32), 128, dtype=np.uint8)

    processor1 = ImageProcess(image.copy(), random_state=42)
    processor2 = ImageProcess(image.copy(), random_state=42)

    selection = np.zeros((32, 32), dtype=np.uint8)
    selection[10, 10] = 255
    selection[15, 15] = 255
    selection[20, 20] = 255

    collection1 = processor1.collectData(selection)
    collection2 = processor2.collectData(selection)

    np.testing.assert_array_equal(collection1, collection2)

def test_collect_data_handles_partial_pixel_values():

    image = np.zeros((32, 32), dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    selection = np.zeros((32, 32), dtype=np.uint8)
    selection[10, 10] = 128
    selection[15, 15] = 128
    selection[20, 20] = 128

    collection = processor.collectData(selection)

    assert collection.shape == (3, 2)

def test_select_data_matches_reference_implementation():

    image = np.arange(64, dtype=np.uint8).reshape(8, 8) * 4
    window = 1
    seed = 42

    processor = ImageProcess(image.copy(), random_state=seed)
    actual = processor.selectData(image.copy(), window)

    rng = np.random.default_rng(seed)
    expected = np.zeros(image.shape, dtype=np.uint8)

    height, width = image.shape

    for i in range(window, height - window):
        for j in range(window, width - window):
            neighborhood = image[
                i - window:i + window + 1, j - window:j + window + 1
            ]

            median = np.median(neighborhood) / 255.0
            probability = median ** 3 * 0.3

            if rng.random() < probability:
                expected[i, j] = 255

    np.testing.assert_array_equal(actual, expected)

@pytest.mark.parametrize("window", [0, -1, 1.5, True, 4])
def test_select_data_rejects_invalid_window(window):

    image = np.full((8, 8), 128, dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.selectData(image, window=window)

@pytest.mark.parametrize( "invalid_shape", [(8,), (8, 8, 3), (6, 8), (8, 6)])
def test_select_data_rejects_invalid_clahed_shape(invalid_shape):

    image = np.full((8, 8), 128, dtype=np.uint8)
    clahed = np.full(invalid_shape, 128, dtype=np.uint8)

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.selectData(clahed, window=1)

@pytest.mark.parametrize("invalid_dtype", [np.int16, np.float32, np.float64, np.bool_])
def test_select_data_rejects_invalid_clahed_dtype(invalid_dtype):

    image = np.full((8, 8), 128, dtype=np.uint8)
    clahed = np.full((8, 8), 128, dtype=invalid_dtype)

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.selectData(clahed, window=1)

@pytest.mark.parametrize("window", [1, 2, 4])
def test_select_data_keeps_border_pixels_zero(window):

    image = np.full((16, 16), 255, dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    result = processor.selectData(image, window=window)

    assert np.all(result[:window, :] == 0)
    assert np.all(result[-window:, :] == 0)
    assert np.all(result[:, :window] == 0)
    assert np.all(result[:, -window:] == 0)

@pytest.mark.parametrize("window", [1, 2, 4])
def test_select_data_returns_empty_selection_for_black_image(window):

    image = np.zeros((16, 16), dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    result = processor.selectData(image, window=window)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result) == 0

@pytest.mark.parametrize("window", [1, 2, 4])
def test_select_data_white_image_matches_expected_probability(window):

    image = np.full((16, 16), 255, dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    result = processor.selectData(image, window=window)

    rng = np.random.default_rng(42)
    inner_shape = (
        image.shape[0] - 2 * window, image.shape[1] - 2 * window
    )

    expected = (rng.random(inner_shape) < 0.3).astype(np.uint8) * 255

    assert np.array_equal(
        result[window:-window, window:-window], expected
    )

@pytest.mark.parametrize("intensity", [64, 128, 192])
def test_select_data_matches_probability_for_gray_image(intensity):

    image = np.full((32, 32), intensity, dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    window = 2
    result = processor.selectData(image, window=window)

    probability = 0.3 * (intensity / 255.0) ** 3

    rng = np.random.default_rng(42)
    inner_shape = (28, 28)

    expected = (
        rng.random(inner_shape) < probability
    ).astype(np.uint8) * 255

    assert np.array_equal(
        result[window:-window, window:-window], expected
    )

@pytest.mark.parametrize("window", [1, 2, 4])
def test_select_data_matches_reference_on_random_image(window):

    rng = np.random.default_rng(123)

    image = rng.integers(
        0, 256, size=(32, 32), dtype=np.uint8
    )

    processor = ImageProcess(image, random_state=42)
    result = processor.selectData(image, window=window)

    expected = np.zeros_like(image)
    selection_rng = np.random.default_rng(42)

    for i in range(window, image.shape[0] - window):
        for j in range(window, image.shape[1] - window):
            neighborhood = image[
                i - window:i + window + 1, j - window:j + window + 1,
            ]

            median = np.median(neighborhood / 255.0)
            probability = 0.3 * median ** 3

            if selection_rng.random() < probability:
                expected[i, j] = 255

    assert np.array_equal(result, expected)

def test_collect_data_handles_empty_selection():

    image = np.zeros((16, 16), dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    selection = np.zeros_like(image)

    result = processor.collectData(selection)

    assert isinstance(result, np.ndarray)
    assert result.shape == (0, 2)
    assert result.dtype == np.float64
    assert result.size == 0

def test_collect_data_offsets_are_within_expected_range():

    image = np.zeros((16, 16), dtype=np.uint8)
    processor = ImageProcess(image, random_state=42)

    selection = np.zeros_like(image)
    selection[3, 5] = 255
    selection[7, 9] = 255
    selection[12, 4] = 255

    result = processor.collectData(selection)

    original_coordinates = np.argwhere(selection > 0)
    offsets = result - original_coordinates

    assert result.shape == (3, 2)
    assert np.all(offsets >= -1.0)
    assert np.all(offsets < 1.0)

@pytest.mark.parametrize("invalid_shape", [(16,), (16, 16, 3), (8, 16), (16, 8)])
def test_collect_data_rejects_invalid_selection_shape(invalid_shape):
    image = np.zeros((16, 16), dtype=np.uint8)
    selection = np.zeros(invalid_shape, dtype=np.uint8)

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.collectData(selection)

@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
def test_collect_data_accepts_numeric_dtypes(dtype):

    image = np.zeros((8, 8), dtype=np.uint8)
    selection = np.zeros((8, 8), dtype=dtype)

    selection[2, 3] = 1
    selection[5, 6] = 128

    processor = ImageProcess(image, random_state=42)
    result = processor.collectData(selection)

    assert result.shape == (2, 2)
    assert result.dtype == np.float64

@pytest.mark.parametrize("dtype",  [str, object])
def test_collect_data_rejects_non_numeric_dtypes(dtype):

    image = np.zeros((8, 8), dtype=np.uint8)
    selection = np.full((8, 8), "invalid", dtype=dtype)

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.collectData(selection)

@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_collect_data_rejects_complex_dtypes(dtype):

    image = np.zeros((8, 8), dtype=np.uint8)
    selection = np.ones((8, 8), dtype=dtype)

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.collectData(selection)

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_collect_data_rejects_non_finite_values(invalid_value):

    image = np.zeros((8, 8), dtype=np.uint8)
    selection = np.zeros((8, 8), dtype=np.float64)

    selection[3, 4] = invalid_value

    processor = ImageProcess(image, random_state=42)

    with pytest.raises(ValueError):
        processor.collectData(selection)

def test_collect_data_preserves_row_column_order():

    image = np.zeros((16, 16), dtype=np.uint8)
    selection = np.zeros_like(image)

    selection[3, 12] = 255
    selection[10, 4] = 255

    processor = ImageProcess(image, random_state=42)
    result = processor.collectData(selection)

    original_coordinates = np.array([[3, 12], [10, 4]])

    assert result.shape == (2, 2)

    # A véletlen eltolás mindkét tengelyen [-1, 1).
    assert np.all(np.abs(result - original_coordinates) <= 1)
