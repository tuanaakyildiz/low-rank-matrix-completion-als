from __future__ import annotations

from typing import Tuple
import numpy as np
from scipy.sparse.linalg import svds


def predict_global_mean(
    R_train: np.ndarray,
    train_mask: np.ndarray,
) -> np.ndarray:
    """
    Baseline 1: Predicts the global average rating mu of observed training entries
    for every entry in the matrix.
    """
    mask_bool = np.asarray(train_mask, dtype=bool)
    mu = float(np.mean(R_train[mask_bool], dtype=np.float64))
    return np.full(R_train.shape, mu, dtype=np.float32)


def predict_additive_bias(
    R_train: np.ndarray,
    train_mask: np.ndarray,
    gamma: float = 5.0,
) -> np.ndarray:
    """
    Baseline 2: Damped Additive User & Item Bias model:
        R_hat_{u, i} = mu + b_u + b_i

    User biases b_u are estimated first with ridge damping gamma, followed by
    item biases b_i on the user-adjusted residuals (standard sequential estimation):
        b_u = sum_{i in Omega_u} (R_{u,i} - mu) / (|Omega_u| + gamma)
        b_i = sum_{u in Omega_i} (R_{u,i} - mu - b_u) / (|Omega_i| + gamma)
    """
    mask_bool = np.asarray(train_mask, dtype=bool)
    m, n = R_train.shape

    R64 = R_train.astype(np.float64)
    mu = float(np.mean(R64[mask_bool]))

    # User bias b_u
    user_counts = mask_bool.sum(axis=1).astype(np.float64)
    user_resid = np.where(mask_bool, R64 - mu, 0.0)
    b_u = user_resid.sum(axis=1) / (user_counts + gamma)

    # Item bias b_i computed on residual after removing mu + b_u
    item_counts = mask_bool.sum(axis=0).astype(np.float64)
    item_resid = np.where(mask_bool, R64 - mu - b_u[:, None], 0.0)
    b_i = item_resid.sum(axis=0) / (item_counts + gamma)

    R_pred = mu + b_u[:, None] + b_i[None, :]
    return R_pred.astype(np.float32)


def predict_svd(
    R_train: np.ndarray,
    train_mask: np.ndarray,
    k: int = 5,
    gamma: float = 5.0,
) -> np.ndarray:
    """
    Baseline 3: Bias-Imputed Truncated SVD.
    1. Imputes missing entries (~train_mask) using Baseline 2 (Damped Additive Biases),
       keeping observed entries at their true training values.
    2. Computes a deterministic rank-k Truncated SVD of the imputed matrix.
    """
    mask_bool = np.asarray(train_mask, dtype=bool)
    m, n = R_train.shape
    min_dim = min(m, n)

    if k < 1 or k > min_dim:
        raise ValueError(f"k must be between 1 and min(m, n)={min_dim}, got {k}.")

    # Impute missing entries with damped additive bias predictions
    R_bias = predict_additive_bias(R_train, mask_bool, gamma=gamma)
    R_imputed = np.where(mask_bool, R_train, R_bias).astype(np.float64)

    # svds requires 1 <= k < min(m, n); fall back to full SVD only if k == min(m, n)
    if k < min_dim:
        # Deterministic starting vector v0 ensures 100% reproducible ARPACK convergence
        v0 = np.ones(min_dim, dtype=np.float64)
        U, s, Vt = svds(R_imputed, k=k, v0=v0)
    else:
        U, s, Vt = np.linalg.svd(R_imputed, full_matrices=False)
        U, s, Vt = U[:, :k], s[:k], Vt[:k, :]

    R_pred = (U * s) @ Vt
    return R_pred.astype(np.float32)


if __name__ == "__main__":
    from pathlib import Path
    from src.synthetic_data import generate_synthetic_data
    from src.goodreads_data import load_goodreads_data
    from src.metrics import evaluate_predictions, profile_call

    print("=== Baselines Verification: Synthetic (200x200, r*=5, p=0.90) ===")
    M_true, R_tr, tr_m, te_m = generate_synthetic_data(
        m=200, n=200, true_rank=5, missingness_ratio=0.90, noise_std=0.10, seed=42
    )
    for name, fn, kwargs in [
        ("Global Mean", predict_global_mean, {}),
        ("Additive Bias (g=5)", predict_additive_bias, {"gamma": 5.0}),
        ("Bias-Imputed SVD (k=5)", predict_svd, {"k": 5, "gamma": 5.0}),
    ]:
        R_hat, elapsed = profile_call(fn, R_tr, tr_m, **kwargs)
        sc = evaluate_predictions(R_tr, M_true, R_hat, tr_m, te_m)
        print(
            f"  {name:<24} | Time: {elapsed:.4f}s | "
            f"Train RMSE: {sc['train_rmse']:.4f} | Test RMSE: {sc['test_rmse']:.4f} | Test MAE: {sc['test_mae']:.4f}"
        )

    csv_path = Path("data/ratings.csv")
    if csv_path.exists():
        print("\n=== Baselines Verification: Goodreads-10k (1000x1996, clipped [1,5]) ===")
        R_tr_g, R_te_g, tr_mg, te_mg = load_goodreads_data(csv_path)
        for name, fn, kwargs in [
            ("Global Mean", predict_global_mean, {}),
            ("Additive Bias (g=5)", predict_additive_bias, {"gamma": 5.0}),
            ("Bias-Imputed SVD (k=5)", predict_svd, {"k": 5, "gamma": 5.0}),
            ("Bias-Imputed SVD (k=10)", predict_svd, {"k": 10, "gamma": 5.0}),
        ]:
            R_hat, elapsed = profile_call(fn, R_tr_g, tr_mg, **kwargs)
            sc = evaluate_predictions(
                R_tr_g, R_te_g, R_hat, tr_mg, te_mg, clip_range=(1.0, 5.0)
            )
            print(
                f"  {name:<24} | Time: {elapsed:.4f}s | "
                f"Train RMSE: {sc['train_rmse']:.4f} | Test RMSE: {sc['test_rmse']:.4f} | Test MAE: {sc['test_mae']:.4f}"
            )