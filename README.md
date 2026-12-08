# MKMLN: environment setup and training guide

This release contains feature-extraction notebooks, shared graph utilities, an upstream
pretraining package, and a downstream few-shot evaluation package. Each training package
keeps its experiment settings in a separate `config.py`.

All commands below run from the directory containing `upstream/`, `downstream/`,
`utils/`, and `layer/` (the current `github` directory).

## 1. Library versions

The following versions were read from the environment used for the code checks.
Use these pins as the reference environment for reproduction. They are **tested or
installed reference versions**, not a claim that every newer version is compatible.
A minimum-version compatibility matrix has not been established.

### Training and feature-extraction dependencies

| Package / component | Reference version | Used by |
| --- | --- | --- |
| Python | **3.9.20**, 64-bit | All code |
| `torch` | **2.5.0** | Models, optimization, checkpoints, and sampling |
| `torch-geometric` | **2.6.1** | Graph containers, GCN layers, loaders, and graph utilities |
| `torch-scatter` | **2.1.2+pt25cu121** | Prototype aggregation using `scatter_mean` |
| `torch-sparse` | **0.6.18+pt25cu121** | Required by the `NeighborSampler` used in this project |
| `numpy` | **1.26.3** | Features, data preparation, episode splits, and statistics |
| `pandas` | **2.2.3** | Raw-data readers and CSV reports |
| `scikit-learn` | **1.5.2** | `StandardScaler`, Macro-F1, and balanced accuracy |
| `scipy` | **1.13.1** | Signal-feature statistics in `MultidomainFeatureExtraction.py` |
| `PyWavelets` | **1.6.0** | Wavelet packet energy; imported as `pywt` |
| `tqdm` | **4.67.1** | Preprocessing progress indicators |
| PyTorch CUDA runtime | **12.1** in the reference environment | Optional GPU execution |

The `+pt25cu121` suffix identifies extensions compiled for PyTorch 2.5 and CUDA 12.1.
Use the matching `+pt25cpu` builds for CPU-only PyTorch. Match the extension wheels to
**the CUDA version reported by `torch.version.cuda`**, rather than selecting them solely
from the system CUDA toolkit version. See the official
[PyG installation instructions](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html).

### Notebook tools

These tools are needed when running the three preprocessing notebooks, rather than
when launching `python -m upstream.run` or `python -m downstream.run` directly.

| Package | Reference version | Purpose |
| --- | --- | --- |
| `jupyterlab` | **4.3.4** | Notebook interface used in the reference environment |
| `notebook` | **7.3.2** | Alternative notebook interface; not required alongside JupyterLab |
| `ipykernel` | **6.29.5** | Python notebook kernel |
| `nbformat` | **5.10.4** | Notebook format support |
| `nbclient` | **0.10.2** | Programmatic notebook execution |
| `nbconvert` | **7.16.6** | Notebook execution/export tooling |

The tables cover third-party packages directly needed by the supplied files and the
notebook tooling. Their transitive dependencies are installed by pip. Modules such as
`pathlib`, `json`, `pickle`, `hashlib`, and `dataclasses` belong to Python's standard
library. HUST `.xls` inputs are read as tab-separated text, so these readers do not
require `openpyxl` or `xlrd`.

## 2. Install the environment

Create an isolated environment:

```bash
conda create -n mkmln python=3.9.20 pip=24.2 -y
conda activate mkmln
```

Install the common numerical and preprocessing packages:

```bash
python -m pip install numpy==1.26.3 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 PyWavelets==1.6.0 tqdm==4.67.1
```

Choose **one** PyTorch installation branch below. These commands use the official
[PyTorch 2.5.0 installation instructions](https://pytorch.org/get-started/previous-versions/)
and matching PyG wheel indexes. They target Windows/Linux x86-64.

## 3. Files and responsibilities

| Files | Responsibility |
| --- | --- |
| `process_hust.ipynb` | HUST signal preprocessing and feature export |
| `process_gear.ipynb` | SEU bearing and gear preprocessing and feature export |
| `process_qp.ipynb` | QP signal preprocessing and feature export |
| `MultidomainFeatureExtraction.py` | 32 time-domain, frequency-domain, and wavelet features per channel |
| `WaveletPacketEnergy.py` | Wavelet packet energy features |
| `upstream/config.py` | All upstream defaults, override loading, and configuration validation |
| `upstream/data.py`, `upstream/geometry.py` | Feature projections, sampled neighborhoods/paths, metrics, and prototypes |
| `upstream/models.py`, `upstream/training.py` | MKMLN model and three-stage pretraining |
| `upstream/runtime.py`, `upstream/checkpoints.py`, `upstream/run.py` | Runtime setup, checkpoint handling, and upstream entry point |
| `downstream/config.py`, `downstream/context.py` | Downstream defaults and explicit experiment context |
| `downstream/data.py`, `downstream/models.py`, `downstream/checkpoints.py` | Target graphs, frozen backbone, adapter, and source weight loading |
| `downstream/episodes.py`, `downstream/training.py` | Episode partitions, adaptation, and best-epoch selection |
| `downstream/evaluation.py`, `downstream/reports.py` | Query metrics, predictions, and statistical reports |
| `downstream/io.py`, `downstream/experiment.py`, `downstream/run.py` | Atomic IO, experiment orchestration, and downstream entry point |
| `layer/encoder.py`, `layer/aug_graph.py` | Shared graph encoder and graph-augmentation helpers |
| `utils/process.py`, `utils/sampler.py`, `utils/storage.py` | Shared feature transforms, neighborhood/path sampling, and storage |
| `utils/graph.py` | Feature-based kNN graph construction with `knn_edge_index` |
| `__init__.py` files | Python package initialization |

## 4. Prepare the data

### 4.1 Raw signals to feature files

Skip this step if the required graph archive is already available. Otherwise, place the
raw datasets in `HUST/`, `SEU/`, and `QP/` under the working directory, or update the paths
in each notebook's first configuration cell. The preprocessing notebooks use
`ROOT = Path('.')`; they do not automatically apply the training packages' parent-directory
fallback.

Run:

```bash
jupyter lab
```

Select the `Python (mkmln)` kernel and run all cells in each preprocessing notebook.
The **current notebook defaults** are:

| Notebook | Sampling frequency | Nonoverlapping window length | Channels, 1-based | Classes | Exported feature shape |
| --- | ---: | ---: | --- | ---: | --- |
| `process_hust.ipynb` | 25,600 Hz | 1,024 | 3-5: X, Y, Z | 4 | `[N, 3, 32]` |
| `process_gear.ipynb` | 5,120 Hz | 2,048 | 2-4 | 5 per subset | `[N, 3, 32]` |
| `process_qp.ipynb` | 5,120 Hz | 1,024 | 5-8 | 6 | `[N, 4, 32]` |

### 4.2 Create the graph dictionary and save it
Use `knn_edge_index` from [`utils/graph.py`](utils/graph.py) to construct the edges.
The training input is a **Python dictionary**, saved as `all_dat_dict.pkl`. Each key
is a domain name and each value is a PyG `Data` object containing that domain's
features, labels, and graph edges. If these graph objects already exist, collect them
into this dictionary and save it with `pickle.dump`.

When starting from the NPZ files produced in Step 4.1, first flatten the features and
create `edge_index`, then add each graph to the dictionary.

| Preprocessing outputs | Graph dictionary keys | Flattened feature width |
| --- | --- | ---: |
| `processed_hust/HUST_{60,70,75,80}Hz.npz` | `hust60`, `hust70`, `hust75`, `hust80` | 96 |
| `processed_seu/SEU_bearing_{20_0,30_2}.npz` | `bearing20`, `bearing30` | 96 |
| `processed_seu/SEU_gear_{20_0,30_2}.npz` | `gear20`, `gear30` | 96 |
| `processed_qp/QP_{880,880-1,880-2,880-3}.npz` | `QP880`, `QP8801`, `QP8802`, `QP8803` | 128 |

## 5. Train the upstream source models

Configuration is in [`upstream/config.py`](upstream/config.py).
Full evaluation uses **four independently trained source models**. Exclude the entire
target group during pretraining, using the following settings:

| Target group | `data.heldout_domains` | Source domains | `output.checkpoint_dir` |
| --- | --- | ---: | --- |
| `gear` | `["gear20", "gear30"]` | 10 | `checkpoints_center_diff_loss_gear` |
| `bear` | `["bearing20", "bearing30"]` | 10 | `checkpoints_center_diff_loss_bear` |
| `hust` | `["hust60", "hust70", "hust75", "hust80"]` | 8 | `checkpoints_center_diff_loss_hust` |
| `qp` | `["QP880", "QP8801", "QP8802", "QP8803"]` | 8 | `checkpoints_center_diff_loss_qp` |

```bash
python -m upstream.run
```

## 6. Run downstream few-shot evaluation

Configuration is in [`downstream/config.py`](downstream/config.py).

```bash
python -m downstream.run
```

## 7. QP Dataset

The QP dataset used in this study is publicly available. For a detailed description and data download, please refer to the [QP Dataset repository](https://github.com/Tan-Qiyu/Mechanical_Fault_Diagnosis_Dataset/tree/main/%E9%BD%BF%E8%BD%AE%E7%AE%B1%E6%95%85%E9%9A%9C%E6%95%B0%E6%8D%AE_%E5%8D%83%E9%B9%8F%E5%85%AC%E5%8F%B8).
