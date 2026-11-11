import numpy as np
import cv2
import matplotlib.pyplot as plt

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
        copy = np.zeros(self.__image.shape, dtype=float)
        shape = copy.shape
        size_x, size_y = shape
        for i in range(window, size_x-window):
            for j in range(window, size_y-window):
                w = clahed[i-window:i+window+1, j-window:j+window+1]
                v = np.median(w/255.0)
                r = self._rng.random()
                if r < v*v*v*0.3:
                    copy[i][j] = 255
        return copy.astype(np.uint8)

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
        idx = 0
        norm = selection / 255
        length = np.count_nonzero(norm)
        print("data length: ", length)
        collection = np.zeros((length, 2), dtype=float)
        size_x, size_y = norm.shape
        for i in range(size_x):
            for j in range(size_y):
                v = norm[i][j]
                if v > 0:
                    collection[idx][0] = i + self._rng.uniform(-1, 1)
                    collection[idx][1] = j + self._rng.uniform(-1, 1)
                    idx += 1
        print("collection shape: ", collection.shape)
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




