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