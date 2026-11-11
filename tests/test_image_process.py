import numpy as np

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