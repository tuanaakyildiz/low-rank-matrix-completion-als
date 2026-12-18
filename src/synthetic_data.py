from __future__ import annotations
from typing import Tuple
import numpy as np
from src.split_utils import stratified_split_from_observations


def generate_synthetic_data(
    m: int = 200,
    n: int = 200,
    true_rank: int = 5,
    missingness_ratio: float = 0.90,
    noise_std: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a synthetic low-rank matrix M_true = A @ B.T in float32.
    Returns: (M_true, R_train, train_mask, test_mask)
    """
    if not (0.0 <= missingness_ratio < 1.0):
        raise ValueError("missingness_ratio must be in [0.0, 1.0).")
    if true_rank < 1 or true_rank > min(m, n):
        raise ValueError(f"true_rank must be between 1 and min(m, n)={min(m, n)}.")

    rng = np.random.default_rng(seed)

    A = rng.normal(loc=0.0, scale=1.0, size=(m, true_rank)).astype(np.float32)
    B = rng.normal(loc=0.0, scale=1.0, size=(n, true_rank)).astype(np.float32)

    M_true = (A @ B.T).astype(np.float32)
    if noise_std > 0.0:
        noise = rng.normal(loc=0.0, scale=noise_std, size=(m, n)).astype(np.float32)
        R_noisy = M_true + noise
    else:
        R_noisy = M_true.copy()

    obs_prob = 1.0 - missingness_ratio
    obs_mask = rng.random((m, n)) < obs_prob

    for u in range(m):
        if np.sum(obs_mask[u]) < 2:
            obs_mask[u, rng.choice(n, size=min(2, n), replace=False)] = True
    for i in range(n):
        if np.sum(obs_mask[:, i]) < 2:
            obs_mask[rng.choice(m, size=min(2, m), replace=False), i] = True

    if test_ratio > 0.0:
        train_mask, test_mask = stratified_split_from_observations(
            obs_mask, test_ratio=test_ratio, rng=rng
        )
    else:
        train_mask = obs_mask
        test_mask = ~obs_mask

    R_train = np.where(train_mask, R_noisy, 0.0).astype(np.float32)
    return M_true, R_train, train_mask, test_mask


if __name__ == "__main__":
    M_true, R_train, tr_mask, te_mask = generate_synthetic_data()
    print(
        f"[synthetic_data.py OK] Shape: {M_true.shape} | Rank: {np.linalg.matrix_rank(M_true)} | "
        f"Train entries: {tr_mask.sum()} | Test entries: {te_mask.sum()}"
    )