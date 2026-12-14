# GalaxyClass

[English](README.md) | [Magyar](README.hu.md) | **[Installation and usage guide](docs/INSTALLATION_AND_USAGE.md)**

Galaxy morphology classification using Neural Gas and Graph Neural Networks

## 1. Overview

GalaxyClass is a research-oriented Python project for galaxy morphology classification using Neural Gas-based graph representations and graph neural networks, with an emphasis on reproducibility, data integrity, and reliable model training and evaluation.

Instead of processing galaxy images exclusively as regular pixel grids, GalaxyClass transforms them into graph representations. These graphs capture spatial relationships between selected image regions and provide a structured input for a graph neural network.

The model combines graph-derived features with astronomical metadata to classify galaxies into ten morphological categories.

The project implements a complete machine learning pipeline, covering dataset preparation, image processing, graph generation, authenticated graph caching, model training, checkpoint management, and held-out evaluation.

GalaxyClass explores an alternative to conventional image-based classification approaches while providing a controlled and reproducible environment for further experimentation.

GalaxyClass was developed using a structured, human-directed, AI-assisted software engineering methodology, combining human decision-making with OpenAI ChatGPT and Codex under explicit verification and acceptance requirements.

## 2. Key Features

### Graph-based image representation

- Image-to-graph transformation using the Neural Gas algorithm.
- Density-informed point sampling.
- Spatial graph construction from galaxy images.
- Node features representing normalized spatial coordinates and local image density.
- Variable-sized graph representations.

### Machine learning

- Graph neural network implemented using PyTorch and PyTorch Geometric.
- Graph convolutional layers and global mean pooling.
- Integration of graph embeddings with astronomical metadata.
- Classification into ten galaxy morphology categories.
- Optional class-balanced training.
- Gradient clipping and early stopping.
- Model selection based on validation macro-F1.

### Data preparation

- Galaxy10 DECaLS dataset support.
- Reproducible stratified dataset splitting.
- Explicit image quality filtering.
- Metadata imputation and standardization fitted exclusively on training data.
- Independent training, validation, and test datasets.

### Reliability and reproducibility

- Authenticated graph caches with SHA-256 integrity verification.
- Explicit data and source code provenance.
- Immutable training configurations and run manifests.
- Interruption-aware graph generation.
- Checkpoint-based training recovery.
- Explicit resume with compatibility verification.
- Independent held-out model evaluation.
- TensorBoard monitoring and structured metric exports.
- Extensive automated regression and integration testing.

### AI-assisted software engineering

- Human-directed development and decision-making.
- Structured collaboration with OpenAI ChatGPT and Codex.
- Explicit implementation scope and acceptance criteria.
- Evidence-based verification and acceptance.
- Risk-based testing and integrity checks.
- Traceable development and controlled Git operations.

## 3. Dataset

GalaxyClass uses the Galaxy10 DECaLS dataset, which contains 17,736 galaxy images with ten morphological classifications.

The images originate from the DESI Legacy Imaging Surveys, while the morphological classifications are derived from Galaxy Zoo.

Each image has a resolution of 256 × 256 pixels and contains three color channels.

### Galaxy morphology classes

| Class | Morphology |
| --- | --- |
| 0 | Disturbed galaxies |
| 1 | Merging galaxies |
| 2 | Round smooth galaxies |
| 3 | In-between round smooth galaxies |
| 4 | Cigar-shaped smooth galaxies |
| 5 | Barred spiral galaxies |
| 6 | Unbarred tight spiral galaxies |
| 7 | Unbarred loose spiral galaxies |
| 8 | Edge-on galaxies without bulge |
| 9 | Edge-on galaxies with bulge |

### Astronomical metadata

In addition to image-derived graph features, the model uses four metadata features:

- Right ascension.
- Declination.
- Pixel scale.
- Redshift.

Missing metadata values are handled using median imputation, followed by standardization. Both preprocessing operations are fitted exclusively on the training dataset.

### Data quality

The dataset preparation pipeline includes an explicit image quality rule that excludes images with constant RGB values.

Applying this rule to the original Galaxy10 DECaLS dataset excluded three images, resulting in 17,733 usable samples.

The original dataset is preserved without modification.

### Dataset distribution

| Dataset | Samples |
| --- | --- |
| Training | 12,413 |
| Validation | 2,659 |
| Test | 2,661 |
| Total | 17,733 |

The dataset is class-imbalanced, making macro-F1 and balanced accuracy particularly important evaluation metrics.

### Dataset availability

Galaxy10 DECaLS is not distributed with this repository and must be obtained separately.

- Dataset: [Galaxy10 DECaLS on Zenodo](https://zenodo.org/records/10845026)
- Documentation: [astroNN – Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html)
- DOI: [10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026)
- Dataset license: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The dataset and dataset-derived artifacts are not automatically covered by the GalaxyClass MIT license.

## 4. Processing Pipeline

The GalaxyClass processing pipeline transforms raw astronomical images and metadata into graph-based inputs suitable for machine learning.

```mermaid
flowchart TD
    A["Galaxy10 DECaLS<br/>Images and metadata"]
    B["Dataset preparation<br/>Stratified splits and quality filtering"]
    C["Image preprocessing"]
    D["Density-informed point sampling"]
    E["Neural Gas"]
    F["Graph construction<br/>Node features and edges"]
    G["Authenticated graph cache"]
    H["Graph convolutional network"]
    I["Global mean pooling"]
    J["Metadata preprocessing<br/>Training-only fitting"]
    K["Graph embedding and metadata fusion"]
    L["Classification<br/>10 morphology classes"]
    M["Training and validation"]
    N["Best checkpoint selection"]
    O["Independent held-out evaluation"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    B --> J
    I --> K
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
```

### Reproducible processing pipeline

Follow a deterministic synthetic RGB spiral through grayscale conversion, Gaussian blur and CLAHE contrast enhancement. The current public `quality_v1` parameters yield 368 sampled points in this run. Neural Gas fits 80 neurons to those points. None are isolated, so cleanup retains all 80 nodes and 91 undirected edges.

[![Eight panels showing a synthetic spiral, image processing, sampled points, Neural Gas, a graph overlay and the final graph colored by density](docs/images/galaxy-pipeline.png)](docs/images/galaxy-pipeline.png)

*The final panel shows the graph alone. Its three node features are normalized x and y coordinates and local sampling density. PyG stores both directions of each edge, giving 182 entries. The separate metadata input is omitted.*

### Real-world galaxy example

This historical GalaxyClass example uses image index 9834 from [Galaxy10 DECaLS v1](https://zenodo.org/records/10845026). Its 3 × 3 Gaussian kernel differs from the current 5 × 5 kernel. The figure is not a verified output of today’s `quality_v1` profile.

[![Four stages of image processing above two galaxy overlays showing five isolated neurons marked with red crosses and the cleaned graph](docs/images/galaxy-real-example.png)](docs/images/galaxy-real-example.png)

*Neural Gas fitted 80 neurons to 816 sampled points. Removing 5 isolated neurons left 75 nodes and 102 undirected edges. Edge color shows a historical diagnostic. The current GNN receives no connection-strength feature.*

Adapted from [Galaxy10 DECaLS v1, W. Henry Leung & Jo Bovy (2024)](https://doi.org/10.5281/zenodo.10845026), image index 9834, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Imaging credit [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/). Classifications by Galaxy Zoo volunteers. GalaxyClass converted the image to grayscale, filtered it, enhanced contrast, sampled points, overlaid Neural Gas graphs and assembled the panels. The repository’s MIT code license does not apply to this figure.

Both figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Synthetic figure by Sandor Levente Dudas / GalaxyClass, 2026. The [MIT License](LICENSE) covers the source code, including the renderer and tests.

The inputs and settings differ. These examples illustrate processing steps and support neither a controlled algorithm comparison nor a claim about model accuracy. See [figure sources, parameters and reproduction instructions](docs/images/README.md).

### Image-to-graph transformation

The image processing pipeline identifies spatially informative points within each galaxy image.

Neural Gas is used to adapt a set of representative points to the sampled image distribution. These points are subsequently used to construct a graph describing spatial relationships within the image.

Each graph contains node features, edges, a morphology label, and the associated preprocessed astronomical metadata.

The graph representation is intended to provide a compact description of selected spatial structures without requiring the classifier to operate directly on the entire image pixel grid.

### Graph caching

Graph generation is performed separately from model training.

The generated graphs are stored in batches within an authenticated graph cache. This allows repeated training experiments to reuse previously generated graph representations without repeating the complete image-to-graph transformation.

Cache manifests, batch ledgers, fingerprints, and cryptographic hashes are used to verify data identity and integrity.

## 5. Model Architecture

The classification model, GalaxyGNN, combines graph convolutional processing with astronomical metadata.

The model consists of two graph convolutional layers, global mean pooling, metadata fusion, and a fully connected classification head.

```mermaid
flowchart TD
    A["Graph input<br/>3 features per node"]
    B["GCNConv<br/>3 to 64"]
    C["ReLU"]
    D["GCNConv<br/>64 to 64"]
    E["ReLU"]
    F["Global mean pooling<br/>64-dimensional embedding"]
    G["Astronomical metadata<br/>4 features"]
    H["Concatenation<br/>68 features"]
    I["Linear layer<br/>68 to 32"]
    J["ReLU"]
    K["Linear layer<br/>32 to 10"]
    L["Classification logits<br/>10 classes"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> H
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
```

### Architecture summary

| Component | Configuration |
| --- | --- |
| Node input features | 3 |
| First graph convolution | 3 → 64 |
| Second graph convolution | 64 → 64 |
| Graph pooling | Global mean pooling |
| Graph embedding | 64 features |
| Astronomical metadata | 4 features |
| Combined representation | 68 features |
| Classification hidden layer | 32 features |
| Output classes | 10 |
| Trainable parameters | 6,954 |

The model produces raw classification logits.

Training uses cross-entropy loss and the Adam optimizer. Optional class weighting compensates for class imbalance using weights calculated exclusively from the training dataset.

Validation macro-F1 is used as the primary model selection criterion, with unweighted validation loss serving as a secondary criterion.

## 6. Experimental Results

The following results represent the historical GalaxyClass experimental baseline established before the standalone public graph generation pipeline was introduced.

The baseline was trained using the quality-filtered Galaxy10 DECaLS dataset and a graph cache containing both migrated and newly generated graph representations.

### Training configuration

| Parameter | Value |
| --- | --- |
| Random seed | 42 |
| Training device | CPU |
| Maximum epochs | 100 |
| Completed epochs | 100 |
| Training batch size | 16 |
| Validation batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0 |
| Class weighting | Balanced |
| Gradient clipping | 1.0 |
| Early stopping patience | 20 epochs |
| Early stopping minimum improvement | 0.001 |
| Learning rate scheduler | None |
| Best epoch | 95 (zero-based index: 94) |

### Validation and held-out test performance

| Metric | Validation | Held-out test |
| --- | --- | --- |
| Samples | 2,659 | 2,661 |
| Accuracy | 39.56% | 39.20% |
| Macro-F1 | 39.32% | 38.40% |
| Balanced accuracy | 40.93% | 39.42% |
| Unweighted cross-entropy loss | 1.66162 | 1.64748 |

The held-out test evaluation was performed using the best checkpoint selected exclusively on the validation dataset.

### Comparison with simple baselines

| Method | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Majority-class prediction | 14.92% | 2.60% |
| Uniform random prediction — theoretical expectation | 10.00% | 9.56%\* |
| GalaxyClass historical baseline | 39.20% | 38.40% |

\* The uniform random macro-F1 value is calculated from the expected confusion matrix rather than measured from a sampled prediction run.

### Per-class test performance

| Class | Morphology | F1 score |
| --- | --- | --- |
| 0 | Disturbed | 21.05% |
| 1 | Merging | 44.60% |
| 2 | Round smooth | 41.60% |
| 3 | In-between round smooth | 43.17% |
| 4 | Cigar-shaped smooth | 31.50% |
| 5 | Barred spiral | 32.91% |
| 6 | Unbarred tight spiral | 27.84% |
| 7 | Unbarred loose spiral | 26.63% |
| 8 | Edge-on without bulge | 63.01% |
| 9 | Edge-on with bulge | 51.74% |

The historical model outperformed the simple classification baselines. However, its performance varies substantially between morphology classes, leaving considerable room for improvement.

These results establish a reference point for future research rather than a claim of state-of-the-art classification performance.

The experiments were conducted using a single dataset split and random seed. Statistical significance and generalization to independent astronomical surveys have not been established.

The historical results must not be interpreted as measured performance of the standalone public graph generation pipeline. That pipeline has been validated through synthetic end-to-end integration tests, but its full experimental performance on Galaxy10 DECaLS has not yet been measured.

## 7. Reproducibility and Data Integrity

GalaxyClass treats reproducibility and data integrity as explicit system requirements.

The project includes mechanisms designed to detect unintended changes in datasets, generated graphs, source code, training configurations, and saved model states.

### Data provenance

The data preparation and graph generation pipeline records information about:

- Source dataset identity.
- Dataset splits and preprocessing artifacts.
- Image quality filtering.
- Graph generation parameters.
- Source code revisions and file hashes.
- Relevant execution environment.
- Graph cache manifests and batch ledgers.

### Authenticated graph caches

Graph batches are associated with cryptographic hashes and explicit index coverage information.

The cache validation and loading mechanisms verify the expected data identity, batch integrity, graph structure, and consistency with the corresponding reference.

The public graph generation profile, `quality-v1-generated-v1`, supports independent generation of all graph representations without requiring historical graph caches or private Git objects.

Reference approval is separated from graph generation. Expected reference hashes must be obtained and preserved through a trusted mechanism.

Cryptographic integrity verification establishes consistency with approved artifacts; it does not independently establish scientific correctness.

### Training provenance

Training runs preserve:

- Immutable training configurations.
- Dataset and cache identity.
- Source code provenance.
- Numerical environment information.
- Model and optimizer states.
- Random number generator states.
- Data loader state.
- Epoch-level metrics.
- Checkpoint and commit history.

### Interruption and recovery

Graph generation and model training support explicit recovery procedures.

Previously accepted artifacts are verified before processing resumes. Incompatible configurations, modified source code, invalid checkpoints, or inconsistent data identities are rejected.

Recovery does not silently fall back to an earlier checkpoint.

### Independent evaluation

The test dataset is reserved for independent model evaluation.

Model training and validation do not perform predictive evaluation on the test dataset.

The evaluator verifies the completed training run, its checkpoint history, the selected best checkpoint, and the corresponding data identity before performing held-out inference.

Evaluation reports are stored separately from training artifacts.

## 8. Technology Stack

GalaxyClass is implemented in Python and uses established scientific computing and machine learning libraries.

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| NumPy | Numerical operations and array processing |
| SciPy | Scientific computing |
| OpenCV | Image processing |
| h5py | HDF5 dataset access |
| scikit-learn | Dataset splitting and metadata preprocessing |
| PyTorch | Neural network training |
| PyTorch Geometric | Graph neural networks and graph data processing |
| Matplotlib | Visualization and experimental analysis |
| TensorBoard | Training monitoring |
| joblib | Preprocessing artifact serialization |
| pytest | Automated testing |
| psutil | Resource monitoring |

The project also includes Jupyter notebooks for interactive exploration, development, and visualization.

The validated reference environment uses:

- Python 3.13.7.
- PyTorch 2.15.0, CPU-only build.
- PyTorch Geometric 2.8.1.
- Windows on an AMD64 architecture.

A complete dependency version snapshot is provided for the validated environment.

## 9. Getting Started

GalaxyClass is intended to be used from a local Python development environment.

The recommended starting point is a complete Git checkout of the repository.

A complete Git history is required for certain historical regression tests. Shallow clones and source-only archives may not contain the Git objects required by these tests.

### General setup workflow

1. Obtain a complete checkout of the repository.
2. Create an isolated Python virtual environment.
3. Install the required dependencies using the provided dependency files.
4. Obtain the Galaxy10 DECaLS dataset separately.
5. Prepare the canonical dataset splits and metadata preprocessing artifacts.
6. Generate the quality-filtered dataset artifacts.
7. Generate and validate the public graph cache.
8. Prepare an approved training configuration.
9. Train the model.
10. Evaluate the selected checkpoint independently.

The public graph cache generation process does not require access to the original private development repository or its historical graph caches.

### Dependency files

- [requirements.txt](requirements.txt) — project dependencies.
- [requirements-win-amd64-py313-cpu.freeze.txt](requirements-win-amd64-py313-cpu.freeze.txt) — validated Windows AMD64 CPU environment snapshot.

### Documentation

Additional technical information is available in the [docs/](docs/) directory.

The project uses explicit configuration files, reference hashes, and validated data artifacts. These requirements should be followed rather than bypassed when preparing a new training or evaluation run.

## 10. Repository Structure

The main components of the repository are organized as follows:

```text
GalaxyClass/
├── source/
├── scripts/
├── tests/
├── references/
├── docs/
├── requirements.txt
├── requirements-win-amd64-py313-cpu.freeze.txt
├── AGENTS.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── README.md
└── README.hu.md
```

| Component | Description |
| --- | --- |
| [source/](source/) | Core image processing, graph generation, model, training, and evaluation implementation |
| [scripts/](scripts/) | Command-line tools for data preparation, graph cache management, training, and evaluation |
| [tests/](tests/) | Unit, regression, integrity, interruption, and integration tests |
| [references/](references/) | Reference artifacts used by validation mechanisms |
| [docs/](docs/) | Technical documentation and project development information |
| [AGENTS.md](AGENTS.md) | Development workflow and repository-specific engineering instructions |
| [LICENSE](LICENSE) | GalaxyClass MIT license |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Third-party licensing, attribution, and scientific references |

The dataset, generated graph caches, local Python environments, and training artifacts are maintained separately from the tracked source code.

## 11. Testing and Validation

GalaxyClass includes an extensive automated test suite covering both scientific and software engineering requirements.

The tests cover:

- Image processing and graph construction.
- Neural Gas-related regression behavior.
- Dataset preparation and metadata preprocessing.
- Graph cache generation and validation.
- Data integrity and provenance verification.
- Graph loading and data delivery.
- Training and metric calculation.
- Checkpoint integrity.
- Interruption and recovery.
- Model selection and early stopping.
- Independent evaluation.
- Invalid and manipulated artifact rejection.

### Full regression results

Section 6 of the [usage guide](docs/INSTALLATION_AND_USAGE.md) reports the latest full regression (60705-R1B, 2286 passed, 9 skipped) separately from the independent installation trial (60706).

The table below preserves the results of an earlier full regression.

| Result | Count |
| --- | --- |
| Collected tests | 2,069 |
| Passed | 2,063 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 6 |

The six skipped tests require Windows symbolic link creation privileges that were unavailable in the validated environment.

These skipped tests are not considered successfully executed.

### End-to-end integration

The standalone public pipeline has been tested using an isolated synthetic dataset containing all ten morphology classes.

The integration test covered the complete workflow from dataset preparation and graph generation to model training, interruption, explicit resume, and independent evaluation.

Continuous and interrupted-resumed training runs produced identical verified scientific states, including model parameters, optimizer states, random number generator states, sample ordering, and training metrics.

The synthetic integration tests establish functional behavior and reproducibility under the tested conditions. They are not intended to measure galaxy classification performance.

## 12. Development Methodology and AI-Assisted Engineering

GalaxyClass was developed using a structured, human-directed, AI-assisted software engineering methodology.

The development process combines human decision-making with the complementary capabilities of OpenAI ChatGPT and Codex.

### Roles and responsibilities

- **Project owner:** defines project objectives, scientific requirements, architectural decisions, development priorities, and acceptance criteria. Retains final decision-making authority and responsibility for the project.
- **ChatGPT:** supports architectural planning, technical analysis, task specification, evaluation of implementation reports, and documentation development.
- **OpenAI Codex:** performs scoped implementation tasks, automated testing, debugging, technical verification, and local Git operations within the development environment.

### Controlled development workflow

Development is organized into explicitly defined work packages with clear objectives, constraints, acceptance criteria, and stopping conditions.

A typical development cycle includes:

1. Definition and approval of the development task.
2. Preparation of a structured implementation specification.
3. Implementation within the approved scope.
4. Targeted automated testing and verification.
5. Review of changes and integrity checks.
6. Local Git commit and structured implementation report.
7. Evaluation of the results and approval of subsequent work.

The depth of verification depends on the nature and risk of the task. Routine development uses targeted testing, major milestones require full regression and integration testing, and critical data operations require additional integrity checks and recovery safeguards.

Repository-specific engineering instructions are maintained in [AGENTS.md](AGENTS.md).

### Verification and accountability

AI-generated code and technical recommendations are not accepted solely on the basis of AI-generated assertions.

Acceptance is supported by automated tests, reproducible execution results, Git diffs, integrity checks, cryptographic hashes, and documented verification evidence, as appropriate to the task.

Scientific decisions, changes to critical requirements, destructive operations, and publication decisions remain subject to explicit human approval.

The use of AI-assisted development does not replace scientific validation, empirical evaluation, or human responsibility.

This methodology aims to combine the productivity benefits of AI-assisted software engineering with disciplined development practices, traceability, reproducibility, and controlled decision-making.

## 13. Limitations and Future Work

GalaxyClass is a research-oriented project and an experimental classification baseline.

### Current limitations

- The historical classification performance leaves substantial room for improvement.
- The reported scientific results are based on a single dataset split and random seed.
- The dataset contains significant class imbalance.
- Generalization to independent astronomical surveys has not been established.
- The standalone public graph generation pipeline has not yet been evaluated on the complete production dataset.
- Exact equivalence between historical migrated graphs and newly generated public graphs has not been established.
- The validated reference environment is Windows AMD64 with CPU-only PyTorch.
- Full Linux compatibility and GPU-based execution have not been independently validated.
- Certain symbolic link security tests require additional operating system privileges.

### Potential research directions

Future experiments may investigate:

- Alternative graph representations and node features.
- Different graph neural network architectures.
- Improved handling of class imbalance.
- Graph generation parameter optimization.
- Additional image and astronomical metadata features.
- Multi-seed experiments and more extensive statistical evaluation.
- Comparisons with conventional image-based classification methods.
- Evaluation on independent astronomical datasets.

These are potential research directions rather than claims of implemented functionality or commitments to a specific development schedule.

The existing held-out test results should remain a fixed historical reference. Future model development informed by these results would require an appropriate independent evaluation protocol.

## 14. References and Acknowledgments

GalaxyClass builds upon publicly available astronomical datasets, scientific methods, and open-source software.

### Dataset and astronomical surveys

- Leung, W. H., & Bovy, J. (2024). Galaxy10 DECaLS (v1). Zenodo. [https://doi.org/10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026)
- Dey, A., et al. (2019). Overview of the DESI Legacy Imaging Surveys. [arXiv:1804.08657](https://arxiv.org/abs/1804.08657)
- [Galaxy Zoo](https://www.galaxyzoo.org/)
- [Galaxy Zoo data releases](https://data.galaxyzoo.org/index.html)
- [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/)

Galaxy10 DECaLS images originate from the DESI Legacy Imaging Surveys.

Required image credit:

[Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/)

Users publishing images or scientific results based on the dataset should follow the applicable dataset attribution requirements and the official Legacy Surveys acknowledgment guidelines.

### Scientific methods

- Martinetz, T., & Schulten, K. (1991). A Neural-Gas Network Learns Topologies. [Publication](https://www.tcbg.illinois.edu/Publications/Papers/PDF/MART91B/MART91B.pdf)
- Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- Fey, M., & Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428)
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

Additional licensing information, dataset attribution requirements, and scientific references are provided in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 15. License

The GalaxyClass original source code is released under the MIT License.

Copyright (c) 2026 Sandor Levente Dudas

See the [LICENSE](LICENSE) file for the complete license text.

Third-party datasets, software libraries, and other external materials remain subject to their respective licenses and attribution requirements.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for additional information.

## 16. Author

Sandor Levente Dudas

GalaxyClass was developed as a research-oriented software project exploring the application of Neural Gas-based graph representations and graph neural networks to astronomical image classification.

The project combines scientific experimentation with software engineering practices focused on reproducibility, data integrity, and reliable machine learning workflows.
