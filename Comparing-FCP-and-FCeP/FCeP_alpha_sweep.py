#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 14:08:31 2026

@author: livboethrysoe
"""



from pathlib import Path
import csv

import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from load_data import (
    load_cifar10,
    load_cifar10_calibration,
)
from prepare_data_federated import create_client_splits
from model import create_model


# ==================================================
# Configuration
# ==================================================

DATASET_NAME = "CIFAR10"

ALPHAS = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
]


BATCH_SIZE = 128
SEED = 42

SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    SCRIPT_DIR
    / "results"
    / "cnn_fedavg_cifar10_lr_decay.pt"
)


# ==================================================
# Device
# ==================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# ==================================================
# Load trained global model
# ==================================================

def load_model():
    """Load the global model previously trained using FedAvg."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run train_fedavg.py first."
        )

    model = create_model(DATASET_NAME)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ==================================================
# Compute global calibration statistics
# ==================================================

def compute_global_statistics(
    model,
    client_data,
):
    """
    Compute the sum of all calibration LAC scores and
    the total number of calibration examples.

        S(x, y) = 1 - p_y(x)

        S_G = sum_k sum_i S(X_i^k, Y_i^k)
        N   = sum_k n_k

    Each client contributes its local score sum and
    calibration sample count to the server.
    """

    S_G = 0.0
    N = 0

    model.eval()

    with torch.no_grad():

        for client_id, data in client_data.items():

            calibration_dataset = data["calibration"]

            loader = DataLoader(
                calibration_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
            )

            client_score_sum = 0.0
            client_N = 0

            for images, labels in loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                logits = model(images)

                probabilities = torch.softmax(
                    logits,
                    dim=1,
                )

                true_probabilities = probabilities.gather(
                    dim=1,
                    index=labels.unsqueeze(1),
                ).squeeze(1)

                scores = 1.0 - true_probabilities

                client_score_sum += scores.sum().item()
                client_N += labels.size(0)

            S_G += client_score_sum
            N += client_N

            print(
                f"Client {client_id}: "
                f"n_k = {client_N}, "
                f"local score sum = {client_score_sum:.4f}"
            )

    if N <= 0:
        raise ValueError(
            "The total calibration size must be positive."
        )

    return S_G, N


# ==================================================
# Compute test e-values
# ==================================================

def compute_test_e_values(
    model,
    test_dataset,
    S_G,
    N,
    K,
):
    """
    Compute candidate-label federated e-values for all
    test examples.

        E_y^fed =
            S(X_test, y) /
            ((S_G + S(X_test, y) + (K - 1)) / (N + K))

    Returns:
        test_e_values: tensor of shape [n_test, num_classes]
        test_labels: tensor of shape [n_test]

    The same test e-values can be reused for every alpha.
    """

    if N <= 0:
        raise ValueError(
            "N must be positive."
        )

    if K <= 0:
        raise ValueError(
            "K must be positive."
        )

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    all_e_values = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            # LAC score for every possible class.
            scores = 1.0 - probabilities

            denominator = (
                S_G
                + scores
                + (K - 1)
            ) / (N + K)

            e_values = scores / denominator

            all_e_values.append(
                e_values.cpu()
            )

            all_labels.append(
                labels.cpu()
            )

    if not all_e_values:
        raise ValueError(
            "The test dataset is empty."
        )

    test_e_values = torch.cat(
        all_e_values,
        dim=0,
    )

    test_labels = torch.cat(
        all_labels,
        dim=0,
    )

    return test_e_values, test_labels


# ==================================================
# Evaluate prediction sets
# ==================================================

def evaluate_alpha(
    test_e_values,
    test_labels,
    alpha,
):
    """
    Evaluate FCeP prediction sets:

        C_N^alpha(x) = {y : E_y^fed < 1 / alpha}

    Returns empirical coverage and average set size.
    """

    if not 0 < alpha < 1:
        raise ValueError(
            "alpha must be strictly between 0 and 1."
        )

    threshold = 1.0 / alpha

    included_classes = (
        test_e_values < threshold
    )

    covered = included_classes.gather(
        dim=1,
        index=test_labels.unsqueeze(1),
    ).squeeze(1)

    set_sizes = included_classes.sum(
        dim=1
    )

    coverage = covered.float().mean().item()

    average_set_size = set_sizes.float().mean().item()

    return coverage, average_set_size


# ==================================================
# Plotting and result storage
# ==================================================

def save_and_plot_results(results, K):
    """Save this sweep and plot it, comparing both methods when available."""
    results_dir = SCRIPT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "fcep_federated_alpha_sweep.csv"
    with csv_path.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=[
            "alpha", "coverage", "mean_set_size", "K"
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to:\n{csv_path}")

    # Always plot the current method. If the other sweep has already
    # been run, also produce the combined comparison figure.
    methods = {"FCeP": results}
    other_path = results_dir / "fcp_federated_alpha_sweep.csv"
    if other_path.exists():
        with other_path.open(newline="") as csvfile:
            other_results = [
                {"alpha": float(row["alpha"]),
                 "coverage": float(row["coverage"]),
                 "mean_set_size": float(row["mean_set_size"]),
                 "K": int(row["K"])}
                for row in csv.DictReader(csvfile)
            ]
        if (sorted(row["alpha"] for row in other_results)
                == sorted(row["alpha"] for row in results)
                and all(row["K"] == K for row in other_results)):
            methods["FCP"] = other_results
        else:
            print("Other sweep has different alpha values or K; rerun it to compare.")

    plot_results({"FCeP": results}, K,
                 results_dir / "fcep_federated_alpha_sweep.pdf")
    if len(methods) == 2:
        plot_results(methods, K,
                     results_dir / "federated_fcp_fcep_alpha_sweep.pdf")
    else:
        print("Run the other sweep to generate the combined comparison figure.")
    plt.show()


def plot_results(methods, K, figure_path):
    fig, (ax_coverage, ax_size) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    # Use the same colours, markers and axes as the centralized sweep.
    styles = {"FCP": ("o-", "tab:blue"), "FCeP": ("s-", "tab:orange")}
    for method in ("FCP", "FCeP"):
        if method not in methods:
            continue
        ordered = sorted(methods[method], key=lambda row: row["alpha"])
        alphas = [row["alpha"] for row in ordered]
        marker, color = styles[method]
        ax_coverage.plot(
            alphas, [row["coverage"] for row in ordered],
            marker, color=color, label=method
        )
        ax_size.plot(
            alphas, [row["mean_set_size"] for row in ordered],
            marker, color=color, label=method
        )

    ax_coverage.plot(
        [0, 1], [1, 0], "k--", label=r"Nominal coverage $1-\alpha$"
    )
    ax_coverage.set_ylabel("Empirical coverage")
    ax_coverage.set_ylim(0, 1.02)
    ax_coverage.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax_coverage.legend()

    ax_size.set_ylabel("Mean prediction set size")
    ax_size.set_ylim(0, 10.2)
    ax_size.set_yticks(range(0, 11, 2))
    ax_size.legend()

    for ax in (ax_coverage, ax_size):
        ax.set_xlabel(r"Significance level $\alpha$")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        ax.grid(True, alpha=0.25)

    fig.suptitle(rf"Federated setting ($K={K}$)")
    fig.savefig(figure_path, bbox_inches="tight")
    print(f"Figure saved to:\n{figure_path}")


# ==================================================
# Main
# ==================================================

if __name__ == "__main__":
    torch.manual_seed(SEED)

    print("\nLoading trained FedAvg model...")
    model = load_model()

    print("\nLoading CIFAR-10 datasets...")

    train_dataset, test_dataset = load_cifar10()

    calibration_dataset = load_cifar10_calibration()

    print("\nCreating client splits...")

    client_data = create_client_splits(
        train_dataset,
        calibration_dataset,
    )

    K = len(client_data)

    print("Number of clients:", K)

    print("\nComputing global calibration statistics...")
    print("=" * 60)

    S_G, N = compute_global_statistics(
        model,
        client_data,
    )

    print("\nTotal calibration examples:", N)
    print("Global calibration score sum S_G:", round(S_G, 6))

    print("\nComputing test e-values...")
    test_e_values, test_labels = compute_test_e_values(
        model=model,
        test_dataset=test_dataset,
        S_G=S_G,
        N=N,
        K=K,
    )

    print("Number of test examples:", len(test_labels))

    print("\nFederated Conformal e-Prediction (FCeP)")
    print("=" * 65)
    print(
        f"{'alpha':>7} | "
        f"{'Threshold':>10} | "
        f"{'Coverage':>10} | "
        f"{'Avg set size':>13}"
    )
    print("-" * 65)

    results = []

    for alpha in ALPHAS:

        coverage, average_size = evaluate_alpha(
            test_e_values=test_e_values,
            test_labels=test_labels,
            alpha=alpha,
        )

        results.append({
            "alpha": alpha,
            "coverage": coverage,
            "mean_set_size": average_size,
            "K": K,
        })

        print(
            f"{alpha:>7.2f} | "
            f"{1.0 / alpha:>10.3f} | "
            f"{100 * coverage:>9.2f}% | "
            f"{average_size:>13.3f}"
        )

    print("=" * 65)
    print("FCeP evaluation complete.")

    save_and_plot_results(results, K)