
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

        if not self._h5_file.id.valid:
            raise RuntimeError("DataHandler is closed")

        images = np.empty(
            (len(idx), *self.__images.shape[1:]), dtype=self.__images.dtype,
        )

        for i, r in enumerate(idx):
            images[i] = self.__images[r]

        labels = self.__labels[idx]
        ascension = self.__ascension[idx]
        declination = self.__declination[idx]
        scale = self.__scale[idx]
        redshift = self.__redshift[idx]

        return images, labels, ascension, declination, scale, redshift

    def close(self):
        """Close the underlying HDF5 file."""
        self._h5_file.close()

    def __enter__(self):
        """Return the DataHandler instance."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the HDF5 file when leaving the context."""
        self.close()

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

    def selectByIndices(self, indices):

        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("Indices must be a 1D array")
        if np.any(indices < 0) or np.any(indices >= self.__size):
            raise IndexError("Galaxy index out of range")

        return self.__select(indices)
    
    def selectTests(self, testIdx):
        return self.__select(testIdx)

    def __loadDataSet(self, path):

        file_path = path + '/Galaxy10_DECals.h5'
        self._h5_file = h5.File(file_path, 'r')

        try:
            f = self._h5_file

            images = f['images']
            labels = np.array(f['ans'])
            ascension = np.array(f['ra'])
            declination = np.array(f['dec'])
            scale = np.array(f['pxscale'])
            redshift = np.array(f['redshift'])

            return images, labels, ascension, declination, scale, redshift

        except Exception:
            self._h5_file.close()
            raise
