from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple
import numpy as np
from src.metrics import masked_rmse


def fit_als(
    R_train: np.ndarray,
    train_mask: np.ndarray,
    k: int = 5,
    lambda_reg: float = 0.1,
    max_iter: int = 20,
    tol: float = 1e-4,
    seed: int = 42,
    center: bool = False,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], float, Dict[str, Any]]:
    """
    Fits a rank-k Low-Rank Matrix Completion model via Alternating Least Squares (ALS)
    with Tikhonov (L2) regularization.

    Objective minimized over observed training entries Omega_train:
        L(U, V) = sum_{(u,i) in Omega_train} (R_{u,i} - u_u^T v_i)^2
                  + lambda * (||U||_F^2 + ||V||_F^2)

    Args:
        R_train: Observed training matrix of shape (m, n) in float32.
        train_mask: Boolean mask of shape (m, n) where True indicates observed entries.
        k: Target latent rank (number of latent factors).
        lambda_reg: Tikhonov regularization strength (lambda >= 0).
        max_iter: Maximum number of alternating U and V sweeps.
        tol: Early-stopping threshold on consecutive training RMSE changes.
        seed: Random seed for initializing latent factor matrices U and V.
        center: If True, subtracts the training global mean before fitting and adds it
                back to predictions (prevents shrinkage toward 0 on positive scales).
        verbose: If True, prints training RMSE and regularized objective each iteration.

    Returns:
        R_pred: Reconstructed full matrix of shape (m, n) in float32.
        U: Learned user factor matrix of shape (m, k) in float32.
        V: Learned item factor matrix of shape (n, k) in float32.
        loss_history: List of training RMSE values across completed iterations.
        elapsed_time: Total wall-clock solver runtime in seconds (excluding post-hoc
                      condition number audit so timing reflects pure ALS cost).
        diagnostics: Dictionary containing objective_history, monotonicity flag,
                     singularity fallback count, rank-deficient subproblem counts,
                     Gram matrix condition number statistics, and factor norms.
    """
    start_time = time.perf_counter()

    m, n = R_train.shape
    mask_bool = np.asarray(train_mask, dtype=bool)
    rng = np.random.default_rng(seed)

    # Optional mean-centering (default False to match uncentered formulation)
    if center:
        global_mean = float(np.mean(R_train[mask_bool], dtype=np.float64))
        R_work = np.where(mask_bool, R_train - np.float32(global_mean), np.float32(0.0)).astype(
            np.float32
        )
    else:
        global_mean = 0.0
        R_work = R_train.astype(np.float32, copy=False)

    # 1. Initialize U (m x k) and V (n x k) with small Gaussian values in float32
    scale = np.float32(1.0 / np.sqrt(k))
    U = rng.normal(loc=0.0, scale=scale, size=(m, k)).astype(np.float32)
    V = rng.normal(loc=0.0, scale=scale, size=(n, k)).astype(np.float32)

    # 2. Precompute Tikhonov regularization matrix: lambda * I_k
    reg_eye = np.float32(lambda_reg) * np.eye(k, dtype=np.float32)

    # Pre-extract observed indices per user and per item once before iterating
    user_obs_items = [np.flatnonzero(mask_bool[u, :]) for u in range(m)]
    user_obs_ratings = [R_work[u, idx].astype(np.float32) for u, idx in enumerate(user_obs_items)]

    item_obs_users = [np.flatnonzero(mask_bool[:, i]) for i in range(n)]
    item_obs_ratings = [R_work[idx, i].astype(np.float32) for i, idx in enumerate(item_obs_users)]

    # Count mathematically rank-deficient subproblems (0 < |Omega| < k)
    rank_deficient_users = sum(1 for idx in user_obs_items if 0 < idx.size < k)
    rank_deficient_items = sum(1 for idx in item_obs_users if 0 < idx.size < k)

    loss_history: List[float] = []
    objective_history: List[float] = []
    singularity_fallbacks = 0
    prev_rmse = float("inf")
    converged = False

    # 3. Alternating Optimization Loop
    for iteration in range(1, max_iter + 1):
        # --- Step A: Update Users U (Fix Item Matrix V) ---
        for u in range(m):
            idx = user_obs_items[u]
            if idx.size == 0:
                U[u, :] = 0.0
                continue
            V_omega = V[idx, :]                        # Shape: (|Omega_u|, k)
            r_u = user_obs_ratings[u]                  # Shape: (|Omega_u|,)

            A_u = (V_omega.T @ V_omega) + reg_eye      # Shape: (k, k)
            b_u = V_omega.T @ r_u                      # Shape: (k,)
            try:
                U[u, :] = np.linalg.solve(A_u, b_u)
            except np.linalg.LinAlgError:
                # Fallback to minimum-norm pseudoinverse if lambda=0 causes exact singularity
                singularity_fallbacks += 1
                U[u, :] = np.linalg.lstsq(A_u, b_u, rcond=None)[0]

        # --- Step B: Update Items V (Fix User Matrix U) ---
        for i in range(n):
            idx = item_obs_users[i]
            if idx.size == 0:
                V[i, :] = 0.0
                continue
            U_omega = U[idx, :]                        # Shape: (|Omega_i|, k)
            r_i = item_obs_ratings[i]                  # Shape: (|Omega_i|,)

            A_i = (U_omega.T @ U_omega) + reg_eye      # Shape: (k, k)
            b_i = U_omega.T @ r_i                      # Shape: (k,)
            try:
                V[i, :] = np.linalg.solve(A_i, b_i)
            except np.linalg.LinAlgError:
                singularity_fallbacks += 1
                V[i, :] = np.linalg.lstsq(A_i, b_i, rcond=None)[0]

        # --- Step C: Compute Training RMSE, Full Regularized Objective, & Early Stopping ---
        R_uv = (U @ V.T).astype(np.float32)
        R_current = R_uv + np.float32(global_mean) if center else R_uv

        current_rmse = masked_rmse(R_train, R_current, mask_bool)
        loss_history.append(current_rmse)

        # Accumulate full regularized objective L(U, V) in float64 to avoid drift
        residuals = R_work[mask_bool].astype(np.float64) - R_uv[mask_bool].astype(np.float64)
        sse = float(np.sum(residuals * residuals))
        reg_term = float(lambda_reg) * (
            float(np.sum(U.astype(np.float64) ** 2))
            + float(np.sum(V.astype(np.float64) ** 2))
        )
        current_obj = sse + reg_term
        objective_history.append(current_obj)

        if verbose:
            print(
                f"Iter {iteration:02d}/{max_iter:02d} | "
                f"Train RMSE: {current_rmse:.6f} | "
                f"Obj L(U,V): {current_obj:.4f}"
            )

        if abs(prev_rmse - current_rmse) < tol:
            converged = True
            if verbose:
                print(f"Early stopping triggered at iteration {iteration} (delta < {tol}).")
            break
        prev_rmse = current_rmse

    R_pred = (U @ V.T).astype(np.float32)
    if center:
        R_pred = (R_pred + np.float32(global_mean)).astype(np.float32)
    elapsed_time = time.perf_counter() - start_time

    # 4. Post-hoc Numerical Conditioning Audit (excluded from solver runtime)
    cond_numbers: List[float] = []
    ill_conditioned_count = 0
    reg_eye_64 = float(lambda_reg) * np.eye(k, dtype=np.float64)

    for idx in user_obs_items:
        if idx.size == 0:
            continue
        V_omega_64 = V[idx, :].astype(np.float64)
        A_u_64 = (V_omega_64.T @ V_omega_64) + reg_eye_64
        c = float(np.linalg.cond(A_u_64))
        cond_numbers.append(c)
        if not np.isfinite(c) or c > 1e6:
            ill_conditioned_count += 1

    for idx in item_obs_users:
        if idx.size == 0:
            continue
        U_omega_64 = U[idx, :].astype(np.float64)
        A_i_64 = (U_omega_64.T @ U_omega_64) + reg_eye_64
        c = float(np.linalg.cond(A_i_64))
        cond_numbers.append(c)
        if not np.isfinite(c) or c > 1e6:
            ill_conditioned_count += 1

    cond_arr = np.asarray(cond_numbers, dtype=np.float64)
    cond_median = float(np.median(cond_arr)) if cond_arr.size > 0 else float("nan")
    cond_max = float(np.max(cond_arr)) if cond_arr.size > 0 else float("nan")

    # Verify monotonic descent of L(U, V) allowing tiny float32 rounding tolerance
    is_monotonic = all(
        objective_history[t] <= objective_history[t - 1] * (1.0 + 1e-5) + 1e-6
        for t in range(1, len(objective_history))
    )

    diagnostics: Dict[str, Any] = {
        "objective_history": objective_history,
        "is_monotonic": is_monotonic,
        "singularity_fallbacks": singularity_fallbacks,
        "rank_deficient_users": rank_deficient_users,
        "rank_deficient_items": rank_deficient_items,
        "total_subproblems": len(cond_numbers),
        "ill_conditioned_count": ill_conditioned_count,
        "cond_median": cond_median,
        "cond_max": cond_max,
        "factor_norm_U": float(np.linalg.norm(U.astype(np.float64), ord="fro")),
        "factor_norm_V": float(np.linalg.norm(V.astype(np.float64), ord="fro")),
        "n_iters": len(loss_history),
        "converged": converged,
        "global_mean_offset": global_mean,
    }

    return R_pred, U, V, loss_history, elapsed_time, diagnostics


if __name__ == "__main__":
    from src.synthetic_data import generate_synthetic_data
    from src.metrics import evaluate_predictions

    print("=== Test 1: Well-posed Regularized Recovery (p=0.70, k=5, lambda=0.1) ===")
    M_true, R_tr, tr_mask, te_mask = generate_synthetic_data(
        m=200, n=200, true_rank=5, missingness_ratio=0.70, noise_std=0.10, seed=42
    )
    R_pred, U, V, history, runtime, diag = fit_als(
        R_tr, tr_mask, k=5, lambda_reg=0.1, max_iter=25, tol=1e-4, seed=42, verbose=True
    )
    scores = evaluate_predictions(R_tr, M_true, R_pred, tr_mask, te_mask)
    print(
        f"[Test 1 OK] Iters: {diag['n_iters']} | Time: {runtime:.3f}s | "
        f"Train RMSE: {scores['train_rmse']:.4f} | Test RMSE (vs M_true): {scores['test_rmse']:.4f}"
    )
    print(
        f"            Monotonic L(U,V): {diag['is_monotonic']} | "
        f"Rank-Deficient (U/I): {diag['rank_deficient_users']}/{diag['rank_deficient_items']} | "
        f"Singularity Fallbacks: {diag['singularity_fallbacks']} | "
        f"Ill-Cond (>1e6): {diag['ill_conditioned_count']}/{diag['total_subproblems']} | "
        f"Median cond: {diag['cond_median']:.2f} | Max cond: {diag['cond_max']:.2f}\n"
    )

    print("=== Test 2: Unregularized Sparse Failure Check (p=0.95, k=10, lambda=0.0) ===")
    M_true2, R_tr2, tr_mask2, te_mask2 = generate_synthetic_data(
        m=200, n=200, true_rank=5, missingness_ratio=0.95, noise_std=0.10, seed=42
    )
    R_pred2, U2, V2, history2, runtime2, diag2 = fit_als(
        R_tr2, tr_mask2, k=10, lambda_reg=0.0, max_iter=15, tol=1e-4, seed=42, verbose=False
    )
    scores2 = evaluate_predictions(R_tr2, M_true2, R_pred2, tr_mask2, te_mask2)
    print(
        f"[Test 2 OK] Iters: {diag2['n_iters']} | Time: {runtime2:.3f}s | "
        f"Train RMSE: {scores2['train_rmse']:.4f} | Test RMSE (vs M_true): {scores2['test_rmse']:.4f}"
    )
    print(
        f"            Rank-Deficient (U/I): {diag2['rank_deficient_users']}/{diag2['rank_deficient_items']} | "
        f"Singularity Fallbacks: {diag2['singularity_fallbacks']} | "
        f"Ill-Cond (>1e6): {diag2['ill_conditioned_count']}/{diag2['total_subproblems']} | "
        f"Median cond: {diag2['cond_median']:.2e} | Max cond: {diag2['cond_max']:.2e}"
    )