from __future__ import annotations
from pathlib import Path
from typing import Tuple, Union
import numpy as np
import pandas as pd
from src.split_utils import stratified_split_from_observations


def load_goodreads_data(
    csv_path: Union[str, Path] = "data/ratings.csv",
    max_users: int = 1000,
    max_items: int = 2000,
    test_ratio: float = 0.20,
    user_col: str = "user_id",
    item_col: str = "book_id",
    rating_col: str = "rating",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads Goodreads ratings CSV, filters to top active users and books,
    pivots into a float32 grid, and performs a user-stratified train/test split.
    Returns: (R_train, R_test, train_mask, test_mask)
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Goodreads CSV not found at {csv_path.resolve()}. "
            "Place ratings.csv inside the data/ folder."
        )

    df = pd.read_csv(
        csv_path,
        usecols=[user_col, item_col, rating_col],
        dtype={user_col: np.int32, item_col: np.int32, rating_col: np.float32},
    )

    top_items = df[item_col].value_counts().nlargest(max_items).index
    df_filtered = df[df[item_col].isin(top_items)]

    top_users = df_filtered[user_col].value_counts().nlargest(max_users).index
    df_core = df_filtered[df_filtered[user_col].isin(top_users)]

    if df_core.empty:
        raise ValueError("Filtered DataFrame is empty. Verify CSV column names.")

    pivot_df = df_core.pivot_table(
        index=user_col,
        columns=item_col,
        values=rating_col,
        aggfunc="mean",
        fill_value=0.0,
    )

    R_full = pivot_df.to_numpy(dtype=np.float32, copy=True)
    obs_mask = R_full > 0.0

    rng = np.random.default_rng(seed)
    train_mask, test_mask = stratified_split_from_observations(
        obs_mask, test_ratio=test_ratio, rng=rng
    )

    R_train = np.where(train_mask, R_full, 0.0).astype(np.float32)
    R_test = np.where(test_mask, R_full, 0.0).astype(np.float32)

    return R_train, R_test, train_mask, test_mask


if __name__ == "__main__":
    default_csv = Path("data/ratings.csv")
    if default_csv.exists():
        R_tr, R_te, tr_m, te_m = load_goodreads_data(default_csv)
        density = (tr_m.sum() + te_m.sum()) / R_tr.size * 100
        print(
            f"[goodreads_data.py OK] Matrix: {R_tr.shape} | Density: {density:.2f}% | "
            f"Train: {tr_m.sum()} | Test: {te_m.sum()}"
        )
    else:
        print(f"[goodreads_data.py] Ready. Place 'ratings.csv' in '{default_csv}' to test.")