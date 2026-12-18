from __future__ import annotations
from typing import Tuple
import numpy as np


def stratified_split_from_observations(
    obs_mask: np.ndarray,
    test_ratio: float = 0.20,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Splits a boolean observation mask into disjoint train_mask and test_mask
    by holding out `test_ratio` of observed entries per row (user), while
    guaranteeing no active row or column is left with 0 training entries.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    m, n = obs_mask.shape
    train_mask = np.zeros((m, n), dtype=bool)
    test_mask = np.zeros((m, n), dtype=bool)

    # 1. Row-wise (user-stratified) split
    for u in range(m):
        observed_items = np.flatnonzero(obs_mask[u])
        n_obs = len(observed_items)

        if n_obs == 0:
            continue
        if n_obs == 1:
            train_mask[u, observed_items[0]] = True
            continue

        n_test = int(np.floor(n_obs * test_ratio))
        if n_obs >= 5 and n_test == 0 and test_ratio > 0.0:
            n_test = 1
        n_test = min(n_test, n_obs - 1)

        shuffled = rng.permutation(observed_items)
        test_idx = shuffled[:n_test]
        train_idx = shuffled[n_test:]

        test_mask[u, test_idx] = True
        train_mask[u, train_idx] = True

    # 2. Column-wise (item) orphan rescue
    for i in range(n):
        if not np.any(train_mask[:, i]) and np.any(test_mask[:, i]):
            test_users = np.flatnonzero(test_mask[:, i])
            chosen_u = int(rng.choice(test_users))
            train_mask[chosen_u, i] = True
            test_mask[chosen_u, i] = False

    return train_mask, test_mask