
import numpy as np
import h5py as h5

class DataHandler:

    def __init__(self, path):
        self.__images, self.__labels, self.__ascension, self.__declination, self.__scale, self.__redshift  = self.__loadDataSet(path)
        self.__size = self.__labels.shape[0]

    def __select(self, idx):
        length = idx.shape[0]
        images = np.zeros((length, 256, 256, 3), dtype=np.uint8)
        labels = np.zeros((length), dtype=float)
        ascension = np.zeros((length), dtype=float)
        declination = np.zeros((length), dtype=float)
        scale = np.zeros((length), dtype=float)
        redshift = np.zeros((length), dtype=float)
        print("idx:", idx)
        for i, r in enumerate(idx):
            images[i]      = self.__images[r]
            labels[i]      = self.__labels[r]
            ascension[i]   = self.__ascension[r]
            declination[i] = self.__declination[r]
            scale[i]       = self.__scale[r]
            redshift[i]    = self.__redshift[r]

            #rint("lbl[", r, "]: ", labels[i])
        return images, labels, ascension, declination, scale, redshift

    def selectRandomByIds(self, bottom, top, length, ids):
        ranIdx = np.random.randint(bottom, top, size=length)
        return self.__select(ids[ranIdx])

    def selectRandom(self, length):
        ranIdx = np.random.randint(0, self.__size, size=length)
        return self.__select(ranIdx)
    
    def selectTests(self, testIdx):
        return self.__select(testIdx)

    def __loadDataSet(self, path):

        file_path = path + '/Galaxy10_DECals.h5'
        print("Loading:", file_path)

        with h5.File(file_path, 'r') as f:

            print("List of top-level structures:", list(f.keys()))
            
            images      = np.array(f['images'])
            labels      = np.array(f['ans'])

            ascension   = np.array(f['ra'])
            declination = np.array(f['dec'])
            scale       = np.array(f['pxscale'])
            redshift    = np.array(f['redshift'])

            print("Images shape:", images.shape)
            print("Labels shape:", labels.shape)
            
            return images, labels, ascension, declination, scale, redshift  
