#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 14:11:25 2026

@author: livboethrysoe
"""
"""
Empirical comparison of the algorithms FedCP²-QQ and FCeP-LDP
on the Bike and Bio datasets.

Coverage, mean finite prediction set size and proportion of trivial
prediction sets are compared in three sweeps:
    1. All metrics as a function of the privacy parameter epsilon
       for a fixed number of clients K, including non-private FCeP
       as a coverage baseline.
    2. All metrics as a function of the number of clients K,
       keeping the number of calibration observations per client fixed.
    3. All metrics as a function of the calibration observations
       per client n, keeping the number of clients fixed.

Both algorithms use the same calibration scores, client allocations,
test scores and training-based score bounds.
"""

import numpy as np
import matplotlib.pyplot as plt

from FedCP2_QQ import select_gamma, fedcp2_qq
from FCeP_LDP import fcep_dp_calibration, fcep_dp_e_values, acceptance
from experiment_FedCP2_QQ import (
    load_scores,
    distribute_scores,
    load_coverage_matrix,
)


# -------------------------------------------------------------------------
# 1. Experimental settings
# -------------------------------------------------------------------------
DATASET = 'both'           # 'bio', 'bike' or 'both'
ALPHA = 0.4
N_PER_CLIENT = 100         # Number of calibration scores per client
B = 100                    # Number of bins in FedCP²-QQ
SPLITS = 20
SEED = 42

# Privacy parameters.
EPSILONS = (8.0,)

# 30 logarithmically spaced values between 0.1 and 20.
EPSILON_GRID = np.geomspace(0.1, 20, 30)
DELTA = 1e-9


# Federated settings for the sweeps.
K_FIXED = 5

# Keep the number of calibration observations per client fixed and
# choose feasible client counts separately for each dataset.
CLIENT_COUNTS_BY_DATASET = {
    'bike': (2, 5, 10, 20, 30, 40),
    'bio': (2, 5, 10, 20, 30, 40, 50),
}

# Calibration observations per client for experiment 3.
N_PER_CLIENT_GRID = (10, 20, 30, 50, 75, 100)

# Select which experiments to run.
EXPERIMENTS = ('epsilon', 'clients', 'calibration')

METHODS = ('FedCP²-QQ', 'FCeP-LDP')
METRICS = ('coverage', 'size')


# -------------------------------------------------------------------------
# 2. Prepare dataset splits
# -------------------------------------------------------------------------
def prepare_splits(data, K, n=None):
    """
    Allocate a fixed number of calibration scores per client.
    """
    if n is None:
        n = N_PER_CLIENT
    splits = []

    for split in range(SPLITS):
        allocation_rng = np.random.default_rng(SEED + 100_000 + split)

        local_scores = distribute_scores(
            data['cal_scores'][split], K, n, allocation_rng
        )

        test_scores = data['test_scores'][split]
        S_max = float(data['S_max'][split])

        splits.append((local_scores, test_scores, S_max))

    return splits


# -------------------------------------------------------------------------
# 3. Compute empirical coverage
# -------------------------------------------------------------------------
def fcep_prediction_set_size(calibration, S_max):
    """Length of the interval for clipped absolute-residual scores.

    Return infinity if the maximum clipped score is accepted.
    Otherwise locate the acceptance boundary by bisection.
    Assumes the acceptance region in score space is an initial interval.
    """
    def accepted(score):
        e = fcep_dp_e_values(np.asarray([score], dtype=float), calibration)
        return bool(np.asarray(acceptance(e, ALPHA)).item())

    if accepted(S_max):
        return np.inf
    if not accepted(0.0):
        return 0.0

    lo, hi = 0.0, S_max
    for _ in range(50):
        mid = (lo + hi) / 2
        if accepted(mid):
            lo = mid
        else:
            hi = mid
    return 2 * ((lo + hi) / 2)


def evaluate_both_algorithms(splits, eps, matrix):
    """
    Compute coverage and prediction set size for both algorithms.
    Return one value per dataset split for each metric and algorithm.
    Infeasible FedCP²-QQ configurations are represented by NaN.
    """
    try:
        qq_config = select_gamma(matrix, ALPHA, eps, B)
    except ValueError as exc:
        print(f'K={matrix.shape[0]}, epsilon={eps:g}: {exc}')
        qq_config = None

    coverage_results = {method: [] for method in METHODS}
    size_results = {method: [] for method in METHODS}

    for split, (local_scores, test_scores, S_max) in enumerate(splits):

        # FedCP²-QQ: compute the private global quantile if feasible.
        if qq_config is not None:
            bin_edges = np.linspace(0, S_max, B + 1)
            qq_rng = np.random.default_rng(SEED + 300_000 + split)

            private_quantile = fedcp2_qq(
                local_scores, eps, bin_edges, qq_config, qq_rng
            )
            qq_coverage = np.mean(test_scores <= private_quantile)
            qq_size = np.inf if private_quantile >= S_max else 2 * max(0.0, private_quantile)
        else:
            qq_coverage = np.nan
            qq_size = np.nan

        coverage_results['FedCP²-QQ'].append(float(qq_coverage))
        size_results['FedCP²-QQ'].append(float(qq_size))

        # FCeP-LDP: calibrate once and evaluate all test scores.
        fcep_rng = np.random.default_rng(SEED + 200_000 + split)

        fcep_calibration = fcep_dp_calibration(
            local_scores, S_max, eps, DELTA, fcep_rng
        )

        private_e_values = fcep_dp_e_values(
            test_scores, fcep_calibration
        )

        fcep_coverage = np.mean(acceptance(private_e_values, ALPHA))
        coverage_results['FCeP-LDP'].append(float(fcep_coverage))
        size_results['FCeP-LDP'].append(
            fcep_prediction_set_size(fcep_calibration, S_max)
        )

    return {
        'coverage': {method: np.asarray(v) for method, v in coverage_results.items()},
        'size': {method: np.asarray(v) for method, v in size_results.items()}
    }


# -------------------------------------------------------------------------
# 4. Experiment 1: Epsilon sweep
# -------------------------------------------------------------------------
def empty_results():
    return {metric: {method: [] for method in METHODS} for metric in METRICS}


def append_results(results, evaluation):
    for metric in METRICS:
        for method in METHODS:
            results[metric][method].append(evaluation[metric][method])


def as_arrays(results):
    return {metric: {method: np.asarray(v) for method, v in values.items()}
            for metric, values in results.items()}


def fcep_coverage(local_scores, test_scores, alpha):
    """Empirical FCeP coverage using the non-private e-value formula."""
    K = len(local_scores)
    N = sum(len(scores) for scores in local_scores)
    S_G = sum(np.sum(scores) for scores in local_scores)

    # Formula from the supplied FCeP pseudocode (with K - 1, not S_max).
    A = S_G + test_scores + (K - 1)
    e_values = (N + K) * test_scores / A
    return float(np.mean(acceptance(e_values, alpha)))


def epsilon_sweep(data):
    splits = prepare_splits(data, K_FIXED)
    matrix = load_coverage_matrix(K_FIXED, N_PER_CLIENT)
    results = empty_results()
    for eps in EPSILON_GRID:
        append_results(results, evaluate_both_algorithms(splits, eps, matrix))
    results = as_arrays(results)

    # Non-private FCeP is independent of epsilon: compute once per split.
    results['coverage']['FCeP'] = np.asarray([
        fcep_coverage(local_scores, test_scores, ALPHA)
        for local_scores, test_scores, _ in splits
    ])

    feasible = ~np.isnan(results['coverage']['FedCP²-QQ']).all(axis=1)
    print(f'Feasible configurations: {np.sum(feasible)}/{len(EPSILON_GRID)}')
    print(f'Infeasible configurations: {np.sum(~feasible)}/{len(EPSILON_GRID)}')
    if np.any(feasible):
        print(f'Smallest feasible epsilon: {np.min(EPSILON_GRID[feasible]):.4f}')
    return results


# -------------------------------------------------------------------------
# 5. Experiment 2: Number of clients sweep
# -------------------------------------------------------------------------
def client_sweep(data, dataset):
    results = {eps: empty_results() for eps in EPSILONS}
    for K in CLIENT_COUNTS_BY_DATASET[dataset]:
        n = N_PER_CLIENT
        splits = prepare_splits(data, K, n)
        print(f'K={K}, calibration points per client={n}')
        matrix = load_coverage_matrix(K, n)
        for eps in EPSILONS:
            append_results(results[eps], evaluate_both_algorithms(splits, eps, matrix))
    return {eps: as_arrays(v) for eps, v in results.items()}


# -------------------------------------------------------------------------
# 6. Experiment 3: Calibration points per client sweep
# -------------------------------------------------------------------------
def calibration_sweep(data):
    results = {eps: empty_results() for eps in EPSILONS}
    for n in N_PER_CLIENT_GRID:
        print(f'K={K_FIXED}, calibration points per client={n}')
        splits = prepare_splits(data, K_FIXED, n)
        matrix = load_coverage_matrix(K_FIXED, n)
        for eps in EPSILONS:
            append_results(results[eps], evaluate_both_algorithms(splits, eps, matrix))
    return {eps: as_arrays(v) for eps, v in results.items()}


# -------------------------------------------------------------------------
# 7. Plotting
# -------------------------------------------------------------------------
def finite_mean(values):
    """Mean over finite splits only; NaN when no finite split exists."""
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    return np.divide(np.where(finite, values, 0.0).sum(axis=1), counts,
                     out=np.full(len(values), np.nan), where=counts > 0)


def trivial_proportion(values):
    """Fraction of defined splits with infinite size; NaN if undefined."""
    defined = ~np.isnan(values)
    counts = defined.sum(axis=1)
    return np.divide(np.isposinf(values).sum(axis=1), counts,
                     out=np.full(len(values), np.nan), where=counts > 0)


def plot_sweep(results, experiment, eps=None):
    for metric in (*METRICS, 'trivial'):
        fig, axes = plt.subplots(1, len(results),
                                 figsize=(7.5 * len(results), 4.5))
        for ax, (dataset, values) in zip(np.atleast_1d(axes), results.items()):
            if experiment == 'epsilon':
                x = EPSILON_GRID
                xlabel = 'Privacy parameter ε'
                settings = f'K={K_FIXED}, n={N_PER_CLIENT}'
                ax.set_xscale('log')
                ax.set_xlim(0.09, 22)
                ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
                ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '5', '10', '20'])
            elif experiment == 'clients':
                x = CLIENT_COUNTS_BY_DATASET[dataset]
                xlabel = 'Number of clients (K)'
                settings = f'ε={eps:g}, n={N_PER_CLIENT}'
                values = values[eps]
                ax.set_xticks(x)
            else:
                x = N_PER_CLIENT_GRID
                xlabel = 'Calibration data points per client (n)'
                settings = f'ε={eps:g}, K={K_FIXED}'
                values = values[eps]
                ax.set_xticks(x)
            for method in METHODS:
                observations = values['size' if metric == 'trivial' else metric][method]
                if metric == 'coverage':
                    means = np.mean(observations, axis=1)
                elif metric == 'size':
                    means = finite_mean(observations)
                else:
                    means = trivial_proportion(observations)
                ax.plot(x, means, marker='o', label=method)
                if metric == 'size':
                    # Report split counts for interpreting the finite mean.
                    for parameter, row in zip(x, observations):
                        print(f'{dataset}, {experiment}={parameter:g}, {settings}, '
                              f'{method}: finite={np.isfinite(row).sum()}/{len(row)}, '
                              f'infinite={np.isinf(row).sum()}, undefined={np.isnan(row).sum()}')
            if metric == 'coverage':
                if experiment == 'epsilon':
                    ax.axhline(
                        np.mean(values['coverage']['FCeP']),
                        linestyle='--', color='green', label='FCeP'
                    )
                ax.axhline(1 - ALPHA, linestyle='--', color='black', label='Nominal')
                ax.set_ylabel('Mean empirical coverage')
                ax.set_ylim(0.55, 1.05)
            elif metric == 'size':
                ax.set_ylabel('Mean finite prediction set size')
                ax.set_ylim(bottom=0)
            else:
                ax.set_ylabel('Proportion of trivial prediction sets')
                ax.set_ylim(-0.02, 1.02)
                ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_xlabel(xlabel)
            ax.set_title(dataset.capitalize(), fontsize=14, fontweight='bold')
            ax.grid(alpha=0.25)
            ax.legend()
        fig.tight_layout()
        plt.show()


def plot_epsilon_sweep(results):
    plot_sweep(results, 'epsilon')


def plot_client_sweep(results):
    for eps in EPSILONS:
        plot_sweep(results, 'clients', eps)


def plot_calibration_points_sweep(results):
    for eps in EPSILONS:
        plot_sweep(results, 'calibration', eps)


# -------------------------------------------------------------------------
# 8. Run the experiments
# -------------------------------------------------------------------------
def main():
    from contextlib import redirect_stdout
    import io

    datasets = ('bio', 'bike') if DATASET == 'both' else (DATASET,)
    data = {dataset: load_scores(dataset) for dataset in datasets}
    results = {}

    # Experiment 1: Epsilon sweep
    if 'epsilon' in EXPERIMENTS:

        with redirect_stdout(io.StringIO()):
            results['epsilon'] = {
                dataset: epsilon_sweep(data[dataset])
                for dataset in datasets
            }

            plot_epsilon_sweep(results['epsilon'])

    # Experiment 2: Number of clients sweep
    if 'clients' in EXPERIMENTS:

        with redirect_stdout(io.StringIO()):
            results['clients'] = {
                dataset: client_sweep(data[dataset], dataset)
                for dataset in datasets
            }

            plot_client_sweep(results['clients'])

    # Experiment 3: Calibration points per client sweep
    if 'calibration' in EXPERIMENTS:

        with redirect_stdout(io.StringIO()):
            results['calibration'] = {
                dataset: calibration_sweep(data[dataset])
                for dataset in datasets
            }

            plot_calibration_points_sweep(results['calibration'])

    # Global condition check (always executed)
    print('\nGLOBAL CONDITION CHECK')

    for dataset in datasets:

        print(f'\nDataset: {dataset.capitalize()}')

        splits = prepare_splits(
            data[dataset], K_FIXED, N_PER_CLIENT
        )

        for eps in EPSILON_GRID:

            n_holds = 0

            for split, (local_scores, test_scores, S_max) in enumerate(splits):

                rng = np.random.default_rng(SEED + 200_000 + split)

                calibration = fcep_dp_calibration(
                    local_scores, S_max, eps, DELTA, rng
                )

                n_holds += int(calibration['global_condition_holds'])

            print(
                f'ε={eps:.4f}: Global condition satisfied '
                f'in {n_holds}/{SPLITS} splits'
            )

    return results

if __name__ == '__main__':
    results = main()

