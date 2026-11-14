import matplotlib.pyplot as plt
import numpy as np
import math
from Source.ImageProcess import ImageProcess

from IPython.display import clear_output
import time

class NeuralGasEpoch:

    def __init__(self, gray_image):
        self.__neural_gas = None
        self.__gray = gray_image
        self.__process = ImageProcess(gray_image)
        
    def preparedImages(self, blur, bottom, top):
        self.__inited, self.__clahed = self.__process.prepareImage(blur, bottom, top)
        return self.__inited, self.__clahed

    def showLine(self, line):
        self.__process.plotSlice(self.__gray, line)
        self.__process.plotSlice(self.__inited, line)
        self.__process.plotSlice(self.__clahed, line)

    def selectData(self, window):
        return self.__process.selectData(self.__clahed, window)
    
    def collectData(self, selection):
        return self.__process.collectData(selection)
    
    def runEpoch(self, params, collection, PlotFlag=False):
        self.__neural_gas = NeuralGas(params)
        return self.__neural_gas.fit(collection, PlotFlag)
    
    def showCollection(self, collection):
        self.__neural_gas.showData(collection)

    def showConnection(self, weight, connection):
        self.__neural_gas.showGraph(weight, connection)
    
    def showResult(self, collection, weight, connection):
        self.__neural_gas.showResult(collection, weight, connection)

    def __calculateWindowSum(self, selection, item, window):

        """
        Calculate the normalized selection density around a pixel.
        Coordinates use (row, column) order.
        The window is clipped to the image boundaries, but normalization
        uses the full (2 * window + 1) squared area, effectively treating
        out-of-bounds pixels as zero.
        """

        wSize = float(2*window)
        itemX = int(round(item[0]))
        itemY = int(round(item[1]))
        dataWindow = selection[
            max(itemX - window, 0) : min(itemX + window + 1, selection.shape[0]),
            max(itemY - window, 0) : min(itemY + window + 1, selection.shape[1]),
        ]
        wSize += 1

        return  np.sum(dataWindow/255.0, dtype=float)/(wSize*wSize)

    def _calculate_local_densities(self, selection, weight, window):

        """Calculate local density for each neuron."""
        return np.array(
            [
                self.__calculateWindowSum(selection, item, window)
                for item in weight
            ],
            dtype=float
        )

    @staticmethod
    def _validate_selection(selection):

        if not isinstance(selection, np.ndarray):
            raise ValueError("selection must be a NumPy array")
        if selection.ndim != 2:
            raise ValueError("selection must be a 2D array")
        if not (
            np.issubdtype(selection.dtype, np.integer)
            or np.issubdtype(selection.dtype, np.floating)
        ):
            raise ValueError("selection must have a real numeric dtype")
        if not np.all(np.isfinite(selection)):
            raise ValueError("selection must contain only finite values")
        if np.any(selection < 0):
            raise ValueError("selection must contain non-negative values")
        if np.any(selection > 255):
            raise ValueError("selection values must not exceed 255")
        if selection.shape[0] < 2 or selection.shape[1] < 2:
            raise ValueError("image dimensions must be at least 2x2")

    @staticmethod
    def _validate_weight(weight):

        if not isinstance(weight, np.ndarray):
            raise ValueError("weight must be a NumPy array")
        if weight.ndim != 2 or weight.shape[1] != 2:
            raise ValueError("weight must have shape (N, 2)")
        if not (
            np.issubdtype(weight.dtype, np.integer)
            or np.issubdtype(weight.dtype, np.floating)
        ):
            raise ValueError("weight must have a real numeric dtype")
        if not np.all(np.isfinite(weight)):
            raise ValueError("weight must contain only finite values")

    @staticmethod
    def _validate_window(window):
        if (
            isinstance(window, (bool, np.bool_))
            or not isinstance(window, (int, np.integer))
            or window <= 0
        ):
            raise ValueError("window must be a positive integer")

    @staticmethod
    def _validate_connection(connection, weight):
        if not isinstance(connection, np.ndarray):
            raise ValueError("connection must be a NumPy array")

        if not (
            np.issubdtype(connection.dtype, np.integer)
            or np.issubdtype(connection.dtype, np.floating)
        ):
            raise ValueError("connection must have a real numeric dtype")

        if not np.all(np.isfinite(connection)):
            raise ValueError("connection must contain only finite values")

        if connection.shape != (len(weight), len(weight)):
            raise ValueError(
                "connection must have shape (N, N), "
                "where N is the number of neurons"
            )

    def calculateDensity(self, selection, weight, window):

        # window validation
        self._validate_window(window)

        # selection validation
        self._validate_selection(selection)

        # weight validation
        self._validate_weight(weight)

        n = len(weight)
        weight_density = np.zeros((n, 3), dtype=float)

        # Normalize row and column coordinates.
        image_size = np.array(selection.shape, dtype=float) - 1
        weight_density[:, :2] = weight / image_size

        # Calculate local densities.
        weight_density[:, 2] = self._calculate_local_densities(
            selection, weight, window
        )

        return weight_density

    def calculateStrength(self, selection, weight, connection, window):

        # window validation
        self._validate_window(window)

        # selection validation
        self._validate_selection(selection)

        # weight validation
        self._validate_weight(weight)

        # connection validation
        self._validate_connection(connection, weight)

        shape = connection.shape
        connection_strength = np.zeros(shape, dtype=float)

        # Cache neuron densities: compute each only when needed.
        density = {}

        size_i, size_j = connection.shape

        for i in range(size_i):
            for j in range(i, size_j):
                if connection[i][j] > 0:
                    if i not in density:
                        density[i] = self.__calculateWindowSum(selection, weight[i], window)

                    if j not in density:
                        density[j] = self.__calculateWindowSum(selection, weight[j], window)

                    connection_strength[i][j] = min(density[i], density[j])
                    connection_strength[j][i] = connection_strength[i][j]

        return connection_strength
    
class NeuralGas:

    def __init__(self, params, random_state=None):

        self.__N = params['N']
        if not isinstance(self.__N, (int, np.integer)) or isinstance(self.__N, (bool, np.bool_)) or self.__N < 2:
            raise ValueError("N must be an integer greater than or equal to 2")
        
        self.__MaxIt = params['MaxIt']
        if (
            isinstance(self.__MaxIt, (bool, np.bool_))
            or not isinstance(self.__MaxIt, (int, np.integer))
            or self.__MaxIt < 1
        ):
            raise ValueError("MaxIt must be a positive integer")
        
        self.__epsilon_initial = params['epsilon_initial']
        self.__epsilon_final = params['epsilon_final']
        for name, value in (
            ("epsilon_initial", self.__epsilon_initial),
            ("epsilon_final", self.__epsilon_final),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or not 0 < value <= 1
            ):
                raise ValueError(f"{name} must be between 0 (exclusive) and 1 (inclusive)")
        
        self.__lambda_initial = params['lambda_initial']
        self.__lambda_final = params['lambda_final']
        for name, value in (
            ("lambda_initial", self.__lambda_initial),
            ("lambda_final", self.__lambda_final),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
    
        self.__T_initial = params['T_initial']
        self.__T_final = params['T_final']
        for name, value in (
            ("T_initial", self.__T_initial),
            ("T_final", self.__T_final),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
    
        self._rng = np.random.default_rng(random_state)

    @staticmethod
    def _schedule_parameter(initial, final, step, total_steps):
        """Exponentially interpolate between initial and final values."""
        if total_steps == 1:
            return float(final)

        progress = step / (total_steps - 1)

        return initial * (final / initial) ** progress

    def __distance(self, x, w):
        return np.linalg.norm(x - w, axis=1)

    @staticmethod
    def _update_connections(connection, age, best, second, max_age):

        # Age existing connections
        age[best, :] += 1
        age[:, best] += 1

        # Create or refresh the connection
        connection[best, second] = 1
        connection[second, best] = 1
        age[best, second] = 0
        age[second, best] = 0

        # Remove expired connections
        old_links = age[best, :] > max_age
        connection[best, old_links] = 0
        connection[old_links, best] = 0

        # Self-connections are not allowed
        connection[best, best] = 0
        age[best, best] = 0
    
    def fit(self, data, PlotFlag):

        # data validation
        if not isinstance(data, np.ndarray) or data.ndim != 2:
            raise ValueError("data must be a 2D array")

        # Load and preprocess data
        points, dimensions = data.shape  # Number of data points and dimensions
        tmax = self.__MaxIt * points

        # points, dimensions validation
        if points == 0:
            raise ValueError("data must contain at least one point")
        if dimensions == 0:
            raise ValueError("data must contain at least one feature")
        if not (
            np.issubdtype(data.dtype, np.integer)
            or np.issubdtype(data.dtype, np.floating)
        ):
            raise ValueError("data must have a real numeric dtype")
        if not np.all(np.isfinite(data)):
            raise ValueError("data must contain only finite values")

        data = data.copy()
        self._rng.shuffle(data)         # Randomly shuffle the input data

        # Initialize weights (neurons)
        data_min = np.min(data, axis=0)
        data_max = np.max(data, axis=0)
        weight = self._rng.uniform(
            low=data_min, high=data_max, size=(self.__N, dimensions)
        )
        initial_weight = np.copy(weight)

        # Initialize connection matrix and age matrix
        shape = (self.__N, self.__N)
        connection = np.zeros(shape, dtype=int)  # Connectivity matrix
        age = np.zeros(shape, dtype=int)         # Age matrix

        # Time step counter
        tt = 0
        # Main loop for training
        for it in range(self.__MaxIt):
            for l in range(points):

                # Select input vector
                x = data[l, :]

                # Competition and Ranking
                d = self.__distance(x, weight)  # Compute distances
                SortOrder = np.argsort(d)       # Get indices of neurons sorted by distance

                # Calculate parameters
                eps = self._schedule_parameter(
                    self.__epsilon_initial, self.__epsilon_final, tt, tmax
                )
                lam = self._schedule_parameter(
                    self.__lambda_initial, self.__lambda_final, tt, tmax
                )
                T = self._schedule_parameter(
                    self.__T_initial, self.__T_final, tt, tmax
                )

                # Adaptation
                for ki in range(self.__N):
                    i = SortOrder[ki]
                    weight[i, :] += eps * np.exp(-ki / lam) * (x - weight[i, :])

                # Update time step
                tt += 1

                # Update graph connections
                best = SortOrder[0]
                second = SortOrder[1]
                self._update_connections(connection, age, best, second, T)

                if PlotFlag:
                    self.__plotData(data)
                    self.__plotGraph(weight, connection, StrengthFlag=False)
                    self.__showFigure()
                    time.sleep(0.0001)
                    clear_output(wait=True) 

        return weight, connection
    
    def __plotData(self, data, image_height=256):
        plt.scatter(
            data[:, 1], (image_height - 1) - data[:, 0],
            color='blue', label='Input Data', alpha=0.3, s=10
        )
      
    def __plotGraph(self, weight, strength, StrengthFlag=True, image_height=256):

        N = weight.shape[0]
        for i in range(N):
            for j in range(i + 1, N):
                s = strength[i][j]

                if s > 0:
                    lWidth = 0.5
                    if StrengthFlag:
                        lWidth = max(0.5, 10 * min(s, strength[j][i]))

                    plt.plot(
                        [weight[i, 1], weight[j, 1]],
                        [
                            (image_height - 1) - weight[i, 0],
                            (image_height - 1) - weight[j, 0]
                        ],
                        'r',
                        linewidth=lWidth,
                    )

        plt.scatter(
            weight[:, 1],
            (image_height - 1) - weight[:, 0],
            color='red',
            label='Neuron Weights',
            s=8,
        )

    def __figurePlot(self):
        plt.figure(figsize=(10, 10))

    def showData(self, data, image_height=256, image_width=256):
        self.__figurePlot()
        self.__plotData(data, image_height=image_height)
        self.__showFigure(image_height=image_height, image_width=image_width)

    def showGraph(self, weight, strength, image_height=256, image_width=256):
        self.__figurePlot()
        self.__plotGraph(weight, strength, image_height=image_height)
        self.__showFigure(image_height=image_height, image_width=image_width)

    def showResult(self, data, weight, strength, image_height=256, image_width=256):
        self.__figurePlot()
        self.__plotData(data, image_height=image_height)
        self.__plotGraph(weight, strength, image_height=image_height)
        self.__showFigure(image_height=image_height, image_width=image_width)

    def __showFigure(self, image_height=256, image_width=256):
        plt.gca().set_aspect('equal', adjustable='box')
        plt.legend()
        plt.xlim(0, image_width - 1)
        plt.ylim(0, image_height - 1)
        plt.title('Neural Gas Algorithm')
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.axis('equal')
        plt.grid()
        plt.show()

    