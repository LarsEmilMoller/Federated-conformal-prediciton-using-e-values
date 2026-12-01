#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 08:56:45 2026

@author: livboethrysoe
"""

"""
Implementation of the FCeP-LDP algorithm for locally differentially private
federated conformal prediction using e-values.
"""

import numpy as np


# -------------------------------------------------------------------------
# 1. Truncated Laplace mechanism
# -------------------------------------------------------------------------
def truncation_bound(S_max, eps, delta):
    """Compute the truncation bound T."""
    return (S_max / eps) * np.log(
        1 + (np.exp(eps) - 1) / (2 * delta)
    )


def truncated_laplace(scale, T, rng):
    """Sample centered Laplace noise truncated to [-T, T]."""
    while True:
        Z = rng.laplace(0, scale)
        if abs(Z) <= T:
            return float(Z)


# -------------------------------------------------------------------------
# 2. Client-side computations
# -------------------------------------------------------------------------
def client_message(local_scores, S_max, eps, T, rng):
    """Compute a client's privatized score sum and calibration size."""
    local_scores = np.asarray(local_scores, dtype=float)
    n_k = len(local_scores)

    if not np.all((local_scores >= 0) & (local_scores <= S_max)):
        raise ValueError('Calibration scores must belong to [0, S_max]')

    S_k = np.sum(local_scores)
    Z_k = truncated_laplace(S_max / eps, T, rng)
    S_hat_k = S_k + Z_k

    return float(S_hat_k), n_k


# -------------------------------------------------------------------------
# 3. Server-side aggregation
# -------------------------------------------------------------------------
def aggregate_messages(messages):
    """Aggregate privatized client sums and calibration sizes."""
    N = sum(n_k for S_hat_k, n_k in messages)
    S_hat_G = sum(S_hat_k for S_hat_k, n_k in messages)

    return N, S_hat_G


# -------------------------------------------------------------------------
# 4. FCeP-LDP calibration
# -------------------------------------------------------------------------
def fcep_dp_calibration(local_scores, S_max, eps, delta, rng):
    """Perform FCeP-LDP calibration and check the global condition."""
    if S_max <= 0 or eps <= 0 or not 0 < delta < 0.5:
        raise ValueError('Require S_max > 0, eps > 0 and 0 < delta < 0.5')

    K = len(local_scores)
    T = truncation_bound(S_max, eps, delta)

    messages = [
        client_message(local_scores[k], S_max, eps, T, rng)
        for k in range(K)
    ]

    N, S_hat_G = aggregate_messages(messages)

    # The condition is global: it does not depend on candidate label y.
    global_condition_holds = 3 * K * T < S_hat_G + (K - 1) * S_max

    return {
        'K': K,
        'N': N,
        'S_hat_G': S_hat_G,
        'S_max': S_max,
        'eps': eps,
        'T': T,
        'global_condition_holds': bool(global_condition_holds)
    }


# -------------------------------------------------------------------------
# 5. Privatized federated e-values
# -------------------------------------------------------------------------
def fcep_dp_e_values(test_scores, calibration):
    """Compute e-values, or zero placeholders for the full-set fallback."""
    test_scores = np.asarray(test_scores, dtype=float)

    if not calibration['global_condition_holds']:
        # Convention for existing experiments: all labels must be accepted.
        # These zeros are placeholders, not calculated e-values.
        return np.zeros_like(test_scores, dtype=float)

    K = calibration['K']
    N = calibration['N']
    S_hat_G = calibration['S_hat_G']
    S_max = calibration['S_max']
    eps = calibration['eps']
    T = calibration['T']

    if not np.all((test_scores >= 0) & (test_scores <= S_max)):
        raise ValueError('Test scores must belong to [0, S_max]')

    A = S_hat_G + test_scores + (K - 1) * S_max

    # The global condition and nonnegative scores ensure both denominators > 0.
    correction = 1 + (4 * K * S_max**2) / (eps**2 * (A - K * T)**2)
    e_values = ((N + K) * test_scores / A) / correction

    return e_values


# -------------------------------------------------------------------------
# 6. Construct prediction set
# -------------------------------------------------------------------------
def acceptance(e_values, alpha):
    """Return which candidate labels satisfy the e-value criterion."""
    return e_values < 1 / alpha


def prediction_set(candidate_labels, test_scores, calibration, alpha):
    """Construct the prediction set, including the full-set fallback."""
    if not calibration['global_condition_holds']:
        return np.asarray(candidate_labels)

    e_values = fcep_dp_e_values(test_scores, calibration)
    return np.asarray(candidate_labels)[acceptance(e_values, alpha)]
