#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 13:47:38 2026

@author: livboethrysoe
"""


from pathlib import Path
import csv

import matplotlib.pyplot as plt
import math
import random

import torch
from torch.utils.data import DataLoader
from tdigest import TDigest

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
# Compute client calibration scores
# ==================================================

def compute_lac_scores(model, dataset):
    """
    Compute LAC calibration scores:

        S(x, y) = 1 - p_y(x)

    The returned scores remain local to the client until
    they are compressed into its T-Digest sketch.
    """

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    scores = []

    model.eval()

    with torch.no_grad():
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

            batch_scores = 1.0 - true_probabilities

            scores.extend(
                batch_scores.cpu().numpy().tolist()
            )

    return scores


# ==================================================
# Client-side T-Digest sketch
# ==================================================

def create_client_sketch(scores):
    """
    Compress a client's calibration scores into a T-Digest.

    Only the resulting sketch needs to be communicated
    to the central server, not the individual scores.
    """

    digest = TDigest()
    digest.batch_update(scores)

    return digest


# ==================================================
# Server-side sketch aggregation
# ==================================================

def merge_client_sketches(client_sketches):
    """
    Merge client T-Digest summaries into one global sketch.

    Each centroid is represented by its mean (m) and
    count (c). Its count is used as the centroid weight
    when updating the global digest.
    """

    global_digest = TDigest()

    for client_digest in client_sketches:
        centroids = client_digest.centroids_to_list()

        for centroid in centroids:
            mean = float(centroid["m"])
            count = float(centroid["c"])

            global_digest.update(mean, count)

    return global_digest


# ==================================================
# Paper's adjusted distributed quantile
# ==================================================

def compute_fcp_quantile(
    global_digest,
    alpha,
    total_calibration_size,
    number_of_clients,
):
    """
    Estimate the FCP quantile using the rank specified
    in Algorithm 1 of Lu et al. (2023).

        N = sum_k n_k

        r = ceil((1 - alpha) * (N + K))

        q_hat_alpha = DistributedQuantile(
            sketches, r / N
        )

    T-Digest estimates this quantile from the merged sketch.
    """

    N = total_calibration_size
    K = number_of_clients

    if N <= 0:
        raise ValueError(
            "The total calibration size must be positive."
        )

    if K <= 0:
        raise ValueError(
            "The number of clients must be positive."
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "alpha must be strictly between 0 and 1."
        )

    rank = math.ceil(
        (1.0 - alpha) * (N + K)
    )

    # The paper expresses the requested quantile level
    # as the adjusted rank divided by N.
    quantile_level = rank / N

    # A quantile level above 1 is outside the usual
    # percentile range. In this case, use an infinite
    # threshold rather than silently clipping the rank.
    if quantile_level > 1.0:
        return float("inf")

    q_alpha = global_digest.percentile(
        100.0 * quantile_level
    )

    return float(q_alpha)


# ==================================================
# Prediction sets and evaluation
# ==================================================

def compute_test_scores(model, test_dataset):
    """Compute LAC scores for every test image and candidate class."""

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    all_scores = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            scores = 1.0 - probabilities

            all_scores.append(scores.cpu())
            all_labels.append(labels.cpu())

    if not all_scores:
        raise ValueError("The test dataset is empty.")

    test_scores = torch.cat(all_scores, dim=0)
    test_labels = torch.cat(all_labels, dim=0)

    return test_scores, test_labels


def evaluate_alpha(test_scores, test_labels, q_alpha):
    """
    Evaluate prediction sets using precomputed test scores:

        C_alpha(x) = {y : 1 - p_y(x) <= q_alpha}

    Returns empirical coverage and average set size.
    """

    included_classes = test_scores <= q_alpha

    covered = included_classes.gather(
        dim=1,
        index=test_labels.unsqueeze(1),
    )

    set_sizes = included_classes.sum(dim=1)
    total_count = test_labels.size(0)

    coverage = covered.sum().item() / total_count
    average_set_size = set_sizes.sum().item() / total_count

    return coverage, average_set_size


# ==================================================
# Plotting and result storage
# ==================================================

def save_and_plot_results(results, K):
    """Save this sweep and plot it, comparing both methods when available."""
    results_dir = SCRIPT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "fcp_federated_alpha_sweep.csv"
    with csv_path.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=[
            "alpha", "coverage", "mean_set_size", "K"
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to:\n{csv_path}")

    # Always plot the current method. If the other sweep has already
    # been run, also produce the combined comparison figure.
    methods = {"FCP": results}
    other_path = results_dir / "fcep_federated_alpha_sweep.csv"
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
            methods["FCeP"] = other_results
        else:
            print("Other sweep has different alpha values or K; rerun it to compare.")

    plot_results({"FCP": results}, K,
                 results_dir / "fcp_federated_alpha_sweep.pdf")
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
    random.seed(SEED)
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

    # Each client computes its own calibration scores
    # and creates a local T-Digest sketch.
    client_sketches = []
    total_calibration_size = 0

    print("\nClient-side calibration and sketching")
    print("=" * 60)

    for client_id, data in client_data.items():

        calibration_subset = data["calibration"]

        scores = compute_lac_scores(
            model,
            calibration_subset,
        )

        client_digest = create_client_sketch(
            scores
        )

        client_sketches.append(client_digest)

        n_k = len(scores)
        total_calibration_size += n_k

        print(
            f"Client {client_id}: "
            f"{n_k} calibration examples, "
            f"{len(client_digest)} centroids"
        )

        # In a real federated deployment, the client
        # would send its sketch to the server here.
        # This script simulates the clients and server
        # within one Python process.

    N = total_calibration_size

    print("\nTotal calibration examples:", N)
    print("Number of client sketches:", len(client_sketches))

    # Server merges the sketches instead of receiving
    # all individual calibration scores.
    print("\nMerging client sketches at the server...")

    global_digest = merge_client_sketches(
        client_sketches
    )

    print(
        "Centroids in merged sketch:",
        len(global_digest),
    )

    # Compute test scores once and reuse them for every alpha.
    print("\nComputing test scores...")
    test_scores, test_labels = compute_test_scores(model, test_dataset)

    # Evaluate the paper's adjusted quantile for each alpha.
    print("\nFederated Conformal Prediction: T-Digest")
    print("=" * 76)
    print(
        f"{'alpha':>7} | "
        f"{'q_alpha':>10} | "
        f"{'Coverage':>10} | "
        f"{'Avg set size':>13}"
    )
    print("-" * 76)

    results = []

    for alpha in ALPHAS:

        q_alpha = compute_fcp_quantile(
            global_digest=global_digest,
            alpha=alpha,
            total_calibration_size=N,
            number_of_clients=K,
        )

        coverage, average_size = evaluate_alpha(
            test_scores,
            test_labels,
            q_alpha,
        )

        results.append({
            "alpha": alpha,
            "coverage": coverage,
            "mean_set_size": average_size,
            "K": K,
        })

        print(
            f"{alpha:>7.2f} | "
            f"{q_alpha:>10.4f} | "
            f"{100 * coverage:>9.2f}% | "
            f"{average_size:>13.3f}"
        )

    print("=" * 76)
    print("FCP evaluation complete.")

    save_and_plot_results(results, K)


