"""
Pseudocode (illustrative, not runnable) — Stage 4:
Sparse sampling and K-frame window temporal aggregation.

Reference: Section "Sparse Sampling and Temporal Window Aggregation".
"""

import numpy as np

def sparse_sample(frames, interval_seconds):
    # Inference is NOT run on every frame. Keyframes are extracted at a fixed
    # second-level interval and fed into the detection-fusion pipeline, which
    # greatly reduces inference load.
    return frames[::interval_seconds]

def window_decision(P_window, gamma=1.0):
    # P_window: list of K per-sample fused distributions P_i(c)
    # K = 9 (selected by the window-size sensitivity experiment)
    K = len(P_window)
    C = P_window[0].shape[0]
    s = np.zeros(C)

    # Equal-weight baseline (gamma = 1):
    #   y_w = argmax_c sum_{t in W} ln P_t(c)     (geometric mean of probabilities)
    # Time-decay variant (gamma in (0,1]) — recent samples get larger weights:
    #   s_c = sum_{i=1}^K gamma^(K-i) * ln P_i(c);  y_w = argmax_c s_c
    # gamma = 1 degenerates to the equal-weight baseline. gamma is tuned on the
    # validation fold.
    for i in range(K):
        weight = gamma ** (K - 1 - i)                    # i=K-1 (most recent) -> 1
        s += weight * np.log(P_window[i])

    y_w = int(np.argmax(s))
    return y_w
