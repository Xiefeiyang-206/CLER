"""
Pseudocode (illustrative, not runnable) — Stage 3:
Temperature calibration and Bayesian evidence fusion.

Reference: Section "Temperature Calibration and Bayesian Evidence Fusion".
"""

import numpy as np

def temperature_scale(P_raw_k, T_k):
    # P_k = softmax( log(P_k^raw) / T_k )
    # T_k is chosen by grid search on training folds.
    return softmax(np.log(P_raw_k) / T_k)

def bayesian_fusion(P_calibrated, weights, covariance_penalty=False, lam=0.0):
    # P_calibrated: list of N calibrated per-branch distributions (N=3 in the paper)
    # weights:       fusion weights w_k optimized on the validation set
    #                (in practice the MLP branch weight -> 0 on 4/5 folds, so the
    #                 deployed pipeline fuses the CNN and GBDT branches)
    N = len(P_calibrated)
    C = P_calibrated[0].shape[0]

    P_ens = np.zeros(C)
    for c in range(C):
        # log-domain weighted geometric mean:
        # P(c) = exp( sum_k w_k * ln P_k(c) )
        s = sum(weights[k] * np.log(P_calibrated[k][c]) for k in range(N))

        # Optional covariance-aware penalty (task-tailored incremental change):
        # subtract lam * Cov(P_1(c), P_2(c)); lam >= 0 tuned on validation fold.
        # Cov here is the sample covariance between the two active branches'
        # calibrated class probabilities within the validation fold.
        if covariance_penalty:
            s -= lam * sample_covariance(P_calibrated[0][c], P_calibrated[1][c])

        P_ens[c] = np.exp(s)

    P_ens /= P_ens.sum()                                 # normalize to a distribution
    y = int(np.argmax(P_ens))                            # final predicted class
    return P_ens, y
