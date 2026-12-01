# Federated Conformal Prediction with Differential Privacy

Empirical evaluation and comparison of FedCP²-QQ and FCeP-LDP on the Bike and Bio datasets.

## Scripts

| Script | Description |
| --- | --- |
| `prepare_scores_DP.py` | Prepares dataset splits, fits ridge regression models and computes calibration and test scores. |
| `FedCP2_QQ.py` | Implements FedCP-QQ and FedCP²-QQ. |
| `experiment_FedCP2_QQ.py` | Evaluates FedCP²-QQ and the non-private FedCP-QQ baseline using coverage boxplots and computes and caches the theoretical coverage matrix. |
| `FCeP_LDP.py` | Implements FCeP-LDP. |
| `experiment_FCeP_LDP.py` | Evaluates FCeP-LDP using a delta sweep and optional boxplots of empirical coverage and finite prediction set size. |
| `experiment_comparison_DP.py` | Compares FedCP²-QQ and FCeP-LDP across epsilon, client-count and calibration-size sweeps, including non-private FCeP as a coverage baseline for the epsilon sweep. |

The comparison and delta sweeps report mean empirical coverage, mean finite prediction set size and the proportion of trivial prediction sets.

## Running the experiments

Run `prepare_scores_DP.py` first, followed by the desired `experiment_*.py` script. Experimental parameters are specified in Section 1 of each experiment script.

The `cached_data_DP/` directory stores prepared scores, score bounds and coverage matrices for reuse across experiments.
