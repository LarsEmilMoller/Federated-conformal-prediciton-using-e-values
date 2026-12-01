# Federated conformal prediction using e-values

This repository contains the code for our P9 project on federated conformal prediction using e-values.

## Repository structure

- `Comparing-FCP-and-FCeP/`: Comparison of Federated Conformal Prediction (FCP) and Federated Conformal e-Prediction (FCeP) on CIFAR-10, including a single-client comparison.
- `Federated-CP-with-DP/`: Experiments on federated conformal prediction with differential privacy. See the documentation in that directory for its implementation and execution instructions.

## Comparing FCP and FCeP

### Requirements

Install the Python dependencies for the classification experiments:

```bash
pip install torch torchvision numpy tdigest
```

The scripts automatically select CUDA, Apple MPS or CPU, depending on availability. CIFAR data are downloaded automatically into `data/` inside the experiment directory.

### Scripts

| File | Description |
| --- | --- |
| `load_data.py` | Loads CIFAR-10 and CIFAR-100 with training and evaluation transformations. |
| `model.py` | Defines the CNN architecture for CIFAR-10 and CIFAR-100. |
| `prepare_data_federated.py` | Creates the five-client non-IID CIFAR-10 partition. |
| `prepare_data_single_client.py` | Creates the single-client training, validation and calibration splits. |
| `train_fedavg.py` | Trains the global CNN using federated averaging (FedAvg). |
| `train_single_client.py` | Trains the single-client CNN and saves the checkpoint with the highest validation accuracy. |
| `FCP_alpha_sweep.py` | Evaluates FCP using T-Digest sketches to estimate the distributed quantile. |
| `FCeP_alpha_sweep.py` | Evaluates FCeP using aggregated local calibration score sums. |
| `FCP_vs_FCeP_single_client.py` | Compares FCP and FCeP for a single client using an exact conformal quantile for FCP. |

### Experimental setup

The experiments use CIFAR-10 and the LAC nonconformity score, `S(x, y) = 1 - p_y(x)`, where `p_y(x)` is the predicted class probability. Although the data loader and CNN also support CIFAR-100, the training and experiment scripts are configured for CIFAR-10.

| Setting | Federated | Single client |
| --- | ---: | ---: |
| Number of clients | 5 | 1 |
| Total training examples | 40,000 | 40,000 |
| Validation examples | — | 5,000 |
| Total calibration examples | 10,000 | 5,000 |
| Test examples | 10,000 | 10,000 |
| Training duration | 50 rounds, 2 local epochs per round | 50 epochs |
| Split seed | 42 | 42 |

In the federated setting, each client is assigned two distinct CIFAR-10 classes and receives 8,000 training and 2,000 calibration examples. The single-client setting uses a random partition of the original training dataset. Both settings use the official CIFAR-10 test set. Random augmentation is applied only during training.

Both methods are evaluated at significance levels `0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95`, reporting empirical coverage and mean prediction set size. Test CNN inference is performed once per experiment, with the outputs reused across significance levels.

### Running the experiments

From the repository root, enter the classification experiment directory:

```bash
cd Comparing-FCP-and-FCeP
```

#### Federated experiments

```bash
python train_fedavg.py
python FCP_alpha_sweep.py
python FCeP_alpha_sweep.py
```

The training script saves `results/fedavg_cifar10.pt`. Both evaluation scripts load this checkpoint and print their results to the console.

#### Single-client experiment

```bash
python train_single_client.py
```

The training script saves `results/cnn_single_client_cifar10.pt`.

**Checkpoint filename:** The current `FCP_vs_FCeP_single_client.py` expects `results/cnn_single_client_v3.pt`. Before evaluating a newly trained model, update its `MODEL_PATH` and the corresponding checkpoint error message to use `cnn_single_client_cifar10.pt` (or use an existing compatible checkpoint under the expected filename).

```bash
python FCP_vs_FCeP_single_client.py
```

The comparison prints results to the console and saves them to `results/single_client_fcp_fcep_alpha_sweep.csv`.

### Notes

- Training can be skipped if the corresponding compatible model checkpoint already exists.
- The data preparation scripts are called by the training scripts; running them separately is optional and useful for sanity checks. The single-client evaluation reproduces the same seed-42 split internally.
- The federated experiments simulate the clients and server in a single Python process.
- Seeds are set for reproducibility, but identical numerical results across hardware and software environments are not guaranteed.
- The federated FCP quantile is approximate because it is estimated using T-Digest; the single-client FCP quantile is exact.
