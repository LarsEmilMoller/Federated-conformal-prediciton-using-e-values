#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 09:29:51 2026

@author: livboethrysoe
"""

"""
Empirical evaluation of the FCeP-LDP algorithm on the Bike and Bio datasets.

Investigate sensitivity to delta in terms of empirical coverage,
mean finite prediction set size and proportion of trivial prediction sets.
Visualize coverage and finite prediction set sizes across random
splits using box plots at selected privacy levels.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from FCeP_LDP import fcep_dp_calibration, fcep_dp_e_values, acceptance


# -------------------------------------------------------------------------
# 1. Experimental settings
# -------------------------------------------------------------------------
DATASET = 'both'            # 'bio', 'bike' or 'both'
ALPHA = 0.40
K = 5
N_LOCAL = 100               # Calibration points per client
SPLITS = 20
SEED = 42

# Privacy parameters.
EPSILONS = (10.0, 5.0, 2.5, 1.0)
DELTA_GRID = np.logspace(-1, -12, 12)
DELTA = 1e-12

# Select which experiments to run.
EXPERIMENTS = ('delta')  # or  ('delta', 'boxplots')

CACHE_DIR = Path(__file__).resolve().parent / 'cached_data_DP'


# -------------------------------------------------------------------------
# 2. Load and distribute the calibration scores
# -------------------------------------------------------------------------
def load_scores(dataset):
    """
    Load the cached calibration and test scores and score bounds.
    """
    path = CACHE_DIR / f'{dataset}_scores.npz'

    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def distribute_scores(cal_scores, K, n, rng):
    """
    Randomly select K*n calibration scores without replacement
    and allocate them to K clients with n scores per client.

    Return a (K, n) array, where each row contains the local
    calibration scores of one client.
    """
    scores = rng.choice(cal_scores, size=K * n, replace=False)

    return scores.reshape(K, n)


def prepare_splits(dataset):
    """
    Return a list of tuples (local_scores, test_scores, S_max),
    one for each dataset split.

    The splits are independent of epsilon and delta and are
    therefore reused across all privacy parameter settings.
    """
    data = load_scores(dataset)
    splits = []

    for split in range(SPLITS):
        allocation_rng = np.random.default_rng(
            SEED + 100_000 + split
        )

        local_scores = distribute_scores(
            data['cal_scores'][split],
            K,
            N_LOCAL,
            allocation_rng
        )

        test_scores = data['test_scores'][split]

        # Retrieve the training-based score bound.
        S_max = float(data['S_max'][split])

        splits.append((local_scores, test_scores, S_max))

    return splits


# -------------------------------------------------------------------------
# 3. Compute prediction set size
# -------------------------------------------------------------------------
def fcep_prediction_set_size(calibration, S_max):
    """
    Compute the length of the prediction interval for clipped
    absolute residual scores.

    Use bisection to determine the acceptance threshold q.
    The prediction interval has length 2*q.

    Return infinity if the prediction set is trivial.
    """
    def accepted(score):
        e_value = fcep_dp_e_values(
            np.asarray([score], dtype=float),
            calibration
        )

        return bool(
            np.asarray(acceptance(e_value, ALPHA)).item()
        )

    # If the largest possible score is accepted, the prediction
    # set is the entire label space.
    if accepted(S_max):
        return np.inf

    # Empty prediction set.
    if not accepted(0.0):
        return 0.0

    # Find the acceptance threshold by bisection.
    lo, hi = 0.0, S_max

    for _ in range(50):
        mid = (lo + hi) / 2

        if accepted(mid):
            lo = mid
        else:
            hi = mid

    q = (lo + hi) / 2

    return 2 * q


def mean_finite_size(sizes):
    """
    Compute the mean prediction set size over finite
    prediction sets only.

    Return NaN if no finite prediction sets are obtained.
    """
    sizes = np.asarray(sizes)
    finite_sizes = sizes[np.isfinite(sizes)]

    if finite_sizes.size == 0:
        return np.nan

    return float(np.mean(finite_sizes))


# -------------------------------------------------------------------------
# 4. Compute empirical coverage and prediction set size
# -------------------------------------------------------------------------
def empirical_results(splits, eps, delta):
    """
    Compute empirical coverage and prediction set size of
    FCeP-LDP for given epsilon and delta.

    For each dataset split, perform calibration once and use
    the resulting calibration for both metrics.

    Return one coverage value and one prediction set size
    per split.
    """
    coverages = []
    sizes = []

    for split, (local_scores, test_scores, S_max) in enumerate(splits):

        # Use the same split-specific seed across parameter settings
        # to reduce Monte Carlo variation.
        rng = np.random.default_rng(SEED + 200_000 + split)

        calibration = fcep_dp_calibration(
            local_scores, S_max, eps, delta, rng
        )

        # Empirical coverage.
        e_values = fcep_dp_e_values(
            test_scores, calibration
        )

        coverage = np.mean(
            acceptance(e_values, ALPHA)
        )

        # Prediction set size.
        size = fcep_prediction_set_size(
            calibration, S_max
        )

        coverages.append(float(coverage))
        sizes.append(float(size))

    return {
        'coverage': np.asarray(coverages),
        'size': np.asarray(sizes)
    }


# -------------------------------------------------------------------------
# 5. Experiment 1: Delta sweep
# -------------------------------------------------------------------------
def delta_sweep(splits):
    """
    Evaluate empirical coverage and prediction set size across
    delta for selected epsilons.

    Rows correspond to delta values and columns correspond
    to dataset splits.
    """
    results = {}

    for eps in EPSILONS:

        coverages = []
        sizes = []

        for delta in DELTA_GRID:

            evaluation = empirical_results(
                splits, eps, delta
            )

            coverages.append(evaluation['coverage'])
            sizes.append(evaluation['size'])

            n_trivial = np.sum(
                np.isposinf(evaluation['size'])
            )

            print(
                f'epsilon={eps:g}, delta={delta:g}: '
                f'trivial prediction sets={n_trivial}/{SPLITS}'
            )

        results[eps] = {
            'coverage': np.asarray(coverages),
            'size': np.asarray(sizes)
        }

    return results


# -------------------------------------------------------------------------
# 6. Experiment 2: Box plot results
# -------------------------------------------------------------------------
def boxplot_results(splits):
    """
    Collect per-split coverage and prediction set sizes
    at the selected privacy levels.
    """
    return {
        f'ε = {eps:g}': empirical_results(
            splits, eps, DELTA
        )
        for eps in EPSILONS
    }


# -------------------------------------------------------------------------
# 7. Plotting
# -------------------------------------------------------------------------
def plot_delta_sweep(results):
    """
    Plot mean empirical coverage, mean finite prediction set size
    and proportion of trivial prediction sets as functions of delta.
    """
    for metric in ('coverage', 'size', 'trivial'):

        fig, axes = plt.subplots(
            1,
            len(results),
            figsize=(7.5 * len(results), 4.5)
        )

        axes = np.atleast_1d(axes)

        for ax, (dataset, values) in zip(
            axes, results.items()
        ):

            for eps, metrics in values.items():

                if metric == 'coverage':

                    means = np.mean(
                        metrics['coverage'], axis=1
                    )

                elif metric == 'size':

                    means = np.asarray([
                        mean_finite_size(sizes)
                        for sizes in metrics['size']
                    ])

                else:

                    means = np.mean(
                        np.isposinf(metrics['size']), axis=1
                    )

                ax.plot(
                    DELTA_GRID,
                    means,
                    marker='o',
                    label=f'ε = {eps:g}'
                )
            if metric == 'coverage':
            
                ax.axhline(
                    1 - ALPHA,
                    linestyle='--',
                    color='black',
                    label='Nominal'
                )
            
                ax.set_ylabel('Mean empirical coverage')
                ax.set_ylim(0.55, 1.05)
            
            elif metric == 'size':
            
                ax.set_ylabel('Mean finite prediction set size')
            
                if dataset == 'bio':
                    ax.set_ylim(20, 25)
            
                elif dataset == 'bike':
                    ax.set_ylim(500, 650)

            else:

                ax.set_ylabel('Proportion of trivial prediction sets')
                ax.set_ylim(-0.02, 1.02)
                ax.set_yticks(np.linspace(0, 1, 6))

            ax.set_xscale('log')
            ax.set_xlabel('Privacy parameter δ')

            ax.set_title(
                dataset.capitalize(),
                fontsize=14,
                fontweight='bold'
            )

            ax.grid(alpha=0.25)
            ax.legend()

        fig.tight_layout()
        plt.show()


def plot_boxplots(results):
    """
    Plot empirical coverage and finite prediction set sizes
    across random splits at selected privacy levels.

    Infinite prediction set sizes are excluded.
    """
    for metric in ('coverage', 'size'):

        fig, axes = plt.subplots(
            1,
            len(results),
            figsize=(7.5 * len(results), 4.5)
        )

        axes = np.atleast_1d(axes)

        rng = np.random.default_rng(SEED + 9_999)

        colors = [
            '#b3cde3',
            '#decbe4',
            '#fed9a6',
            '#ccebc5'
        ]

        for ax, (dataset, values) in zip(
            axes, results.items()
        ):

            labels = list(values)
            positions = np.arange(len(labels), 0, -1)

            for i, (position, metrics) in enumerate(
                zip(positions, values.values())
            ):

                observations = metrics[metric]

                # Exclude infinite and undefined values.
                observations = observations[
                    np.isfinite(observations)
                ]

                # No box is plotted if all prediction sets
                # are trivial.
                if observations.size == 0:
                    continue

                boxes = ax.boxplot(
                    [observations],
                    positions=[position],
                    vert=False,
                    patch_artist=True,
                    widths=0.4,
                    whis=(0, 100),
                    showfliers=False
                )

                boxes['boxes'][0].set_facecolor(
                    colors[i % len(colors)]
                )

                # Individual observations.
                ax.scatter(
                    observations,
                    position + rng.normal(
                        0, 0.04, len(observations)
                    ),
                    s=15,
                    alpha=0.55,
                    color='#555555'
                )

                # Mean, indicated by a white circle.
                ax.scatter(
                    np.mean(observations),
                    position,
                    s=58,
                    facecolor='white',
                    edgecolor='black',
                    zorder=4
                )

            if metric == 'coverage':

                ax.axvline(
                    1 - ALPHA,
                    linestyle='--',
                    color='black'
                )

                ax.set_xlabel('Coverage')

                min_coverage = min(
                    np.min(v['coverage'])
                    for v in values.values()
                )

                ax.set_xlim(
                    max(
                        0,
                        min(
                            1 - ALPHA - 0.06,
                            min_coverage - 0.02
                        )
                    ),
                    1.005
                )

            else:

                ax.set_xlabel(
                    'Finite prediction set size'
                )

                ax.set_xlim(left=0)

            ax.set_yticks(positions, labels)
            ax.set_ylim(0.5, len(labels) + 0.5)

            ax.set_title(
                dataset.capitalize(),
                fontsize=14,
                fontweight='bold'
            )

            ax.grid(axis='x', alpha=0.25)

        fig.tight_layout()
        plt.show()


# -------------------------------------------------------------------------
# 8. Run the experiments
# -------------------------------------------------------------------------
def main():

    datasets = (
        ('bio', 'bike')
        if DATASET == 'both'
        else (DATASET,)
    )

    prepared = {
        dataset: prepare_splits(dataset)
        for dataset in datasets
    }

    results = {}

    # ---------------------------------------------------------------------
    # Experiment 1: Delta sweep
    # ---------------------------------------------------------------------
    if 'delta' in EXPERIMENTS:

        print('Experiment 1: Delta sweep')

        results['delta'] = {}

        for dataset, splits in prepared.items():

            print(f'\nDataset: {dataset}')

            results['delta'][dataset] = delta_sweep(
                splits
            )

        plot_delta_sweep(results['delta'])

    # ---------------------------------------------------------------------
    # Experiment 2: Box plots
    # ---------------------------------------------------------------------
    if 'boxplots' in EXPERIMENTS:

        print(f'\nExperiment 2: Box plots (delta={DELTA:g})')

        results['boxplots'] = {
            dataset: boxplot_results(splits)
            for dataset, splits in prepared.items()
        }

        plot_boxplots(results['boxplots'])

        # Print summary statistics.
        for dataset, values in results['boxplots'].items():

            for label, metrics in values.items():

                coverages = metrics['coverage']
                sizes = metrics['size']

                finite_sizes = sizes[np.isfinite(sizes)]

                print(f'\n{dataset.capitalize()} — {label}')

                print(
                    f'Mean empirical coverage: '
                    f'{np.mean(coverages):.4f} ± '
                    f'{np.std(coverages):.4f}'
                )

                if finite_sizes.size > 0:

                    print(
                        f'Mean finite prediction set size: '
                        f'{np.mean(finite_sizes):.4f} ± '
                        f'{np.std(finite_sizes):.4f}'
                    )

                else:

                    print('No finite prediction sets')

                print(
                    f'Finite prediction sets: '
                    f'{finite_sizes.size}/{len(sizes)}'
                )

                print(
                    f'Trivial prediction sets: '
                    f'{np.sum(np.isposinf(sizes))}/{len(sizes)}'
                )

                print(
                    f'Proportion of trivial prediction sets: '
                    f'{np.mean(np.isposinf(sizes)):.2%}'
                )

    return results


if __name__ == '__main__':
    results = main()