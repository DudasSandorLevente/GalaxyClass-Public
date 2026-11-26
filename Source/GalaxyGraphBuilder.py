import cv2
import numpy as np
from Source.NeuralGas import NeuralGasEpoch
from Source.FeatureExtraction import create_neural_gas_params
from Source.GraphProcessing import remove_isolated_nodes
from Source.GraphDataset import create_pyg_graph


def build_galaxy_graph(
    image,  metadata, label, neuron_count=80, blur=5, bottom=50, top=255, 
    window_half_size=4, density_window=4
):

    """Build a PyG graph from a galaxy image and its metadata."""

    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # 2. Image preprocessing
    neural_gas = NeuralGasEpoch(gray)
    neural_gas.preparedImages(blur=blur, bottom=bottom, top=top)

    # 3. Point selection
    selection = neural_gas.selectData(window=window_half_size)
    collection = neural_gas.collectData(selection)

    # 4. Neural Gas training
    params = create_neural_gas_params(neuron_count=neuron_count)
    weight, connection = neural_gas.runEpoch(params=params, collection=collection, PlotFlag=False)

    # 5. Remove isolated nodes
    clean_weight, clean_connection = remove_isolated_nodes(weight, connection)

    if len(clean_weight) == 0:
        raise ValueError("Neural Gas produced no connected neurons")

    # 6. Calculate node density
    density = neural_gas.calculateDensity(selection=selection, weight=clean_weight, window=density_window)

    # 7. Convert to PyG
    graph = create_pyg_graph(
        weight=clean_weight, connection=clean_connection,
        weight_density=density, image_shape=gray.shape,
        metadata=metadata, label=label
    )

    return graph

def build_galaxy_dataset(
    images, labels, metadata, **graph_params
):

    """Build PyG graphs using preprocessed metadata."""

    if len(images) != len(labels) or len(images) != len(metadata):
        raise ValueError("Images, labels and metadata must have equal lengths")

    dataset = []

    for image, label, galaxy_metadata in zip(
        images, labels,  metadata
    ):
        graph = build_galaxy_graph(
            image=image, metadata=galaxy_metadata,
            label=label, **graph_params
        )

        dataset.append(graph)

    return dataset
