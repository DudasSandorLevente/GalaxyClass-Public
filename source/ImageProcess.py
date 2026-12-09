import numpy as np
import cv2
import matplotlib.pyplot as plt

from scipy.ndimage import median_filter

class ImageProcess:
     
    def __init__(self, image, random_state=None):
        self.__image = image
        self._rng = np.random.default_rng(random_state)
    
    def __prepare(self, image, bottom, top):
        size_x, size_y = image.shape
        clipped1 = np.where(image < bottom, 0, image)
        clipped2 = np.where(clipped1 > top, 255, clipped1)
        final = np.zeros(image.shape, dtype=float)
        for i in range(size_x):
            for j in range(size_y):
                v =  np.float64(clipped2[i][j])
                if v>=bottom and v<=top:
                    final[i][j] = 255.0*(v-bottom)/(top-bottom)
        return final.astype(np.uint8)
    
    def selectData(self, clahed, window):

        if (
            isinstance(window, (bool, np.bool_))
            or not isinstance(window, (int, np.integer))
            or window < 1
        ):
            raise ValueError("window must be a positive integer")

        height, width = self.__image.shape

        if 2 * window >= min(height, width):
            raise ValueError("window is too large for the image")

        result = np.zeros(self.__image.shape, dtype=np.uint8)
        window_size = 2 * window + 1

        if not isinstance(clahed, np.ndarray):
            raise ValueError("clahed must be a NumPy array")

        if clahed.shape != self.__image.shape:
            raise ValueError("clahed shape must match the image shape")

        if clahed.dtype != np.uint8:
            raise ValueError("clahed must have uint8 dtype")

        medians = median_filter(clahed, size=window_size)[
            window:-window, window:-window
        ] / 255.0
        probabilities = medians ** 3 * 0.3

        random_values = self._rng.random(probabilities.shape)

        result[
            window:result.shape[0] - window,
            window:result.shape[1] - window
        ] = (random_values < probabilities).astype(np.uint8) * 255

        return result

    def __calculateWindowSum(self, selection, px, py, window):
        wSize = float(2*window)
        itemX = int(round(px))
        itemY = int(round(py))
        dataWindow = selection[
            max(itemX - window, 0) : min(itemX + window + 1, 255), 
            max(itemY - window, 0) : min(itemY + window + 1, 255) 
        ]
        return  np.sum(dataWindow/255.0, dtype=float)/(wSize*wSize)

    def collectData(self, selection):

        """
        Convert selected pixels into jittered coordinates.
        Coordinates are returned in (row, column) order.
        Each coordinate receives a random offset in [-1, 1).
        """

        if not isinstance(selection, np.ndarray):
            raise ValueError("selection must be a NumPy array")

        if selection.shape != self.__image.shape:
            raise ValueError("selection shape must match the image shape")

        if not np.issubdtype(selection.dtype, np.integer) and not np.issubdtype(
            selection.dtype, np.floating
        ):
            raise ValueError("selection must have a real numeric dtype")

        if not np.all(np.isfinite(selection)):
            raise ValueError("selection must contain only finite values")

        coordinates = np.argwhere(selection > 0)
        collection = coordinates.astype(float)

        offsets = self._rng.uniform(-1, 1, size=collection.shape)
        collection += offsets

        return collection

    def plotSlice(self, image, line):
        plt.figure(figsize=(20, 4))
        plt.bar(np.arange(0, 256, 1), image[line], label='Line', color='skyblue')
        plt.xlabel('X values')
        plt.ylabel('Y values')
        plt.title('Line Plot of Values')
        plt.legend()
        plt.show()
    
    def __initImage(self, blur, bottom, top):
        normalized = cv2.normalize(self.__image, None, 0, 255, cv2.NORM_MINMAX)
        gaussian = cv2.GaussianBlur(normalized, (blur, blur), blur)
        initial = self.__prepare(gaussian, bottom, top)
        return initial
    
    def prepareImage(self, blur, bottom, top):

        # Init image
        inited = self.__initImage(blur, bottom, top)

        # Gaussian blur a képen
        blurred = cv2.GaussianBlur(inited, (9, 9), 10.0)

        # Unsharp masking: eredeti kép és az elmosott verzió összehasonlítása
        sharpened = cv2.addWeighted(inited, 1.5, blurred, -0.5, 0)

        # Strukturális elem létrehozása
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

        # Top-hat transzformáció: kiemeli a fényes részeket
        top_hat = cv2.morphologyEx(sharpened, cv2.MORPH_TOPHAT, kernel)

        # Black-hat transzformáció: kiemeli a sötét részeket
        black_hat = cv2.morphologyEx(sharpened, cv2.MORPH_BLACKHAT, kernel)

        # Végső kiemelés
        enhanced = cv2.add(sharpened, top_hat)
        enhanced = cv2.subtract(enhanced, black_hat)

        # CLAHE objektum létrehozása
        clahed = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # CLAHE alkalmazása a képre
        clahed = clahed.apply(enhanced)

        return inited, clahed




