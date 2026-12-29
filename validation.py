import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from joblib import Parallel, delayed

# ============================================================
# Optimized Helper Functions
# ============================================================

def build_lagged_matrix_fast(x, L):
    """Vectorized lagged matrix construction using sliding windows."""
    x_padded = np.concatenate([np.zeros(L-1), x])
    from numpy.lib.stride_tricks import sliding_window_view
    X = sliding_window_view(x_padded, L)[:, ::-1]
    return np.ascontiguousarray(X)

def explained_variance(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot

def predict_output(X, h_hist):
    return np.sum(X * h_hist, axis=1)

def rts_smoother(h_filt, P_filt, Q):
    T, L = h_filt.shape
    h_smooth = h_filt.copy()
    P_smooth = P_filt.copy()
    for n in range(T - 2, -1, -1):
        P_pred = P_filt[n] + Q
        G = P_filt[n] @ np.linalg.inv(P_pred)
        h_smooth[n] += G @ (h_smooth[n + 1] - h_filt[n])
        P_smooth[n] += G @ (P_smooth[n + 1] - P_pred) @ G.T
    return h_smooth, P_smooth

# ============================================================
# Memory-Efficient Kalman Filter
# ============================================================

def kalman_filter_optimized(X, y, Q, R, update_step=1, store_history=False):
    """
    Optimized to avoid storing P_history during permutations.
    """
    T, L = X.shape
    h = np.zeros(L)
    P = np.eye(L)
    I = np.eye(L)

    h_hist = np.zeros((T, L))
    P_hist = np.zeros((T, L, L)) if store_history else None

    for n in range(T):
        P = P + Q
        if n % update_step == 0:
            x_n = X[n]
            Px = P @ x_n
            S = x_n @ Px + R
            K = Px / S
            innovation = y[n] - x_n @ h
            h = h + K * innovation

            # Joseph stabilized update
            IKx = I - np.outer(K, x_n)
            P = IKx @ P @ IKx.T + R * np.outer(K, K)

        h_hist[n] = h
        if store_history:
            P_hist[n] = P
    return h_hist, P_hist

# ============================================================
# Main estimate_p Function (Parallelized)
# ============================================================

def estimate_p_fast(x, y, update_step, L, Q, R, n_perm=50, use_smoother=True):
    X_obs = build_lagged_matrix_fast(x, L)

    # 1. Observed Statistic (Needs smoother)
    h_filt, P_filt = kalman_filter_optimized(X_obs, y, Q, R, update_step, store_history=use_smoother)
    h_est = rts_smoother(h_filt, P_filt, Q)[0] if use_smoother else h_filt
    y_hat_obs = predict_output(X_obs, h_est)
    T_obs = explained_variance(y, y_hat_obs)

    # 2. Permutation Worker
    def run_perm():
        x_p = np.roll(x, np.random.randint(1000, len(x)-1000))
        Xp = build_lagged_matrix_fast(x_p, L)
        # Skip smoother for permutations to save RAM and 2x time
        hp, _ = kalman_filter_optimized(Xp, y, Q, R, update_step, store_history=False)
        return explained_variance(y, predict_output(Xp, hp))

    print(f"Running {n_perm} permutations on {os.cpu_count()} cores...")
    T_perm = Parallel(n_jobs=-1)(delayed(run_perm)() for _ in range(n_perm))

    p_val = (1 + np.sum(np.array(T_perm) >= T_obs)) / (1 + n_perm)
    return p_val, T_obs
