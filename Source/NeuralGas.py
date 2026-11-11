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
        wSize = float(2*window)
        itemX = int(round(item[0]))
        itemY = int(round(item[1]))
        dataWindow = selection[
            max(itemX - window, 0) : min(itemX + window + 1, 255), 
            max(itemY - window, 0) : min(itemY + window + 1, 255) 
        ]
        wSize += 1
        return  np.sum(dataWindow/255.0, dtype=float)/(wSize*wSize)

    def calculateDensity(self, selection, weight, window):
        n = len(weight)
        weight_density = np.zeros((n, 3), dtype=float)
        for i in range(n):
            weight_density[i][0] = float(weight[i][0]) / 255.0
            weight_density[i][1] = float(weight[i][1]) / 255.0
            weight_density[i][2] = self.__calculateWindowSum(selection, weight[i], window)
        return weight_density
 
            
    def calculateStrengt(self, selection, weight, connection, window):
        shape = connection.shape
        connection_strength = np.zeros(shape, dtype=float)
        size_i, size_j = connection.shape
        for i in range(size_i):
            for j in range(i, size_j):
                v = connection[i][j]
                if v > 0:
                    iSum = self.__calculateWindowSum(selection, weight[i], window)
                    jSum = self.__calculateWindowSum(selection, weight[j], window)
                    connection_strength[i][j] = min(iSum, jSum)
                    connection_strength[j][i] = connection_strength[i][j]
        return connection_strength
    


class NeuralGas:

    def __init__(self, params, random_state=None):
        self.__N = params['N']
        self.__MaxIt = params['MaxIt']
        self.__tmax = params['tmax']
        self.__epsilon_initial = params['epsilon_initial']
        self.__epsilon_final = params['epsilon_final']
        self.__lambda_initial = params['lambda_initial']
        self.__lambda_final = params['lambda_final']
        self.__T_initial = params['T_initial']
        self.__T_final = params['T_final']
        self._rng = np.random.default_rng(random_state)

    def __distance(self, x, w):
        return np.linalg.norm(x - w, axis=1)
    
    def fit(self, data, PlotFlag):

        # Load and preprocess data
        points, dimensions = data.shape  # Number of data points and dimensions

        data = data.copy()
        self._rng.shuffle(data)         # Randomly shuffle the input data

        # Initialize weights (neurons)
        weight = self._rng.uniform(0, 255, (self.__N, dimensions))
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
                eps = self.__epsilon_initial * (self.__epsilon_final / self.__epsilon_initial) ** (tt / self.__tmax)
                lam = self.__lambda_initial * (self.__lambda_final / self.__lambda_initial) ** (tt / self.__tmax)
                T = self.__T_initial * (self.__T_final / self.__T_initial) ** (tt / self.__tmax)

                # Adaptation
                for ki in range(self.__N):
                    i = SortOrder[ki]
                    weight[i, :] += eps * np.exp(-ki / lam) * (x - weight[i, :])
                    if weight[i][0] < 0.0 or weight[i][0] > 255.0: 
                        weight[i][0] = self._rng.uniform(0.0, 255.0)
                    if weight[i][1] < 0.0 or weight[i][1] > 255.0: 
                        weight[i][1] = self._rng.uniform(0.0, 255.0)

                # Update time step
                tt += 1

                # Creating Links
                best = SortOrder[0]                # Best matching neuron
                second = SortOrder[1]                # Second best matching neuron

                connection[best, second] = 1     # Create link
                connection[second, best] = 1     # Create link
                age[best, second] = 0                   # Reset age for the link
                age[second, best] = 0                   # Reset age for the link

                # Aging
                age[best, :] += 1                  # Increase age for all links from neuron i
                age[:, best] += 1                  # Increase age for all links to neuron i

                # Remove Old Links
                OldLinks = age[best, :] > T        # Identify links older than threshold T
                connection[best, OldLinks] = 0     # Remove old links
                connection[OldLinks, best] = 0     # Remove old links

                if PlotFlag:
                    self.__plotData(data)
                    self.__plotGraph(weight, connection, StrengthFlag=False)
                    self.__showFigure()
                    time.sleep(0.0001)
                    clear_output(wait=True) 

        return weight, connection
    
    def __plotData(self, data):
        plt.scatter(data[:, 1], 255-data[:, 0], color='blue', label='Input Data', alpha=0.3, s=10)
      
    def __plotGraph(self, weight, strength, StrengthFlag=True):
        N = weight.shape[0]
        for i in range(N):
            for j in range(i + 1, N):
                s = strength[i][j]
                if s > 0:
                    lWidth = 0.5
                    if StrengthFlag: lWidth = max(0.5, 10*min(s, strength[j][i]))
                    plt.plot([weight[i, 1], weight[j, 1]], [255-weight[i, 0], 255-weight[j, 0]], 'r', linewidth=lWidth)
        plt.scatter(weight[:, 1], 255-weight[:, 0], color='red', label='Neuron Weights', s=8)

    def __figurePlot(self):
        plt.figure(figsize=(10, 10))

    def showData(self, data):
        self.__figurePlot()
        self.__plotData(data)
        self.__showFigure()

    def showGraph(self, weight, strength):
        self.__figurePlot()
        self.__plotGraph(weight, strength)
        self.__showFigure()

    def showResult(self, data, weight, strength):
        self.__figurePlot()
        self.__plotData(data)
        self.__plotGraph(weight, strength)
        self.__showFigure()

    def __showFigure(self):
        plt.gca().set_aspect('equal', adjustable='box')
        plt.legend()
        plt.xlim(0, 255)
        plt.ylim(0, 255)
        plt.xlim(left=0)
        plt.ylim(bottom=0)
        plt.title('Neural Gas Algorithm')
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.axis('equal')
        plt.grid()
        plt.legend()
        plt.show()

    