
import numpy as np
import h5py as h5

def split_dataset_indices(data_size, train_size, random_state=None):

    """Split dataset indices into reproducible train and test sets."""

    if data_size < 2:
        raise ValueError("data_size must be at least 2")
    if not 1 <= train_size < data_size:
        raise ValueError(
            "train_size must be between 1 and data_size - 1"
        )

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(data_size)

    train_indices = indices[:train_size]
    test_indices = indices[train_size:]

    return train_indices, test_indices

class DataHandler:

    def __init__(self, path, random_state=None):

        self._rng = np.random.default_rng(random_state)
        self.__images, self.__labels, self.__ascension, self.__declination, self.__scale, self.__redshift = self.__loadDataSet(path)
        self.__size = self.__labels.shape[0]

    @property
    def size(self):
        """Return the number of samples in the dataset."""
        return self.__size

    def __select(self, idx):

        length = idx.shape[0]
        images = np.empty(
            (length, *self.__images.shape[1:]), dtype=self.__images.dtype,
        )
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
        ranIdx = self._rng.choice(
            np.arange(bottom, top), size=length, replace=False
        )
        return self.__select(ids[ranIdx])

    def selectRandom(self, length):
        ranIdx = self._rng.choice(
            self.__size, size=length, replace=False
        )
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
