from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np


def _validate_inputs(
    R_true: np.ndarray, R_pred: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """
    Validates matrix shapes and converts the mask to a boolean array.
    Raises ValueError if dimensions mismatch or if the mask contains zero active entries.
    """
    if R_true.shape != R_pred.shape or R_true.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: R_true {R_true.shape}, R_pred {R_pred.shape}, mask {mask.shape} "
            "must all have identical dimensions."
        )

    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        raise ValueError("Evaluation mask contains zero observed entries (all False).")

    return mask_bool


def masked_rmse(
    R_true: np.ndarray,
    R_pred: np.ndarray,
    mask: np.ndarray,
    clip_range: Optional[Tuple[float, float]] = None,
) -> float:
    """
    Computes Root Mean Squared Error (RMSE) strictly over entries where mask is True.

    Formula:
        RMSE = sqrt( (1 / |Omega|) * sum_{(u,i) in Omega} (R_true[u,i] - R_pred[u,i])^2 )

    Args:
        R_true: Ground-truth matrix of shape (m, n).
        R_pred: Predicted matrix of shape (m, n).
        mask: Boolean (or binary) mask of shape (m, n) indicating evaluation entries.
        clip_range: Optional (min_val, max_val) tuple to clip predictions before scoring
                    (e.g., (1.0, 5.0) for Goodreads ratings). Leave None for synthetic data.

    Returns:
        Scalar RMSE as a standard Python float.
    """
    mask_bool = _validate_inputs(R_true, R_pred, mask)

    y_true = R_true[mask_bool]
    y_pred = R_pred[mask_bool]

    if clip_range is not None:
        y_pred = np.clip(y_pred, clip_range[0], clip_range[1])

    # Accumulate in float64 to prevent precision loss on large matrices
    mse = np.mean(np.square(y_true - y_pred, dtype=np.float64), dtype=np.float64)
    return float(np.sqrt(mse))


def masked_mae(
    R_true: np.ndarray,
    R_pred: np.ndarray,
    mask: np.ndarray,
    clip_range: Optional[Tuple[float, float]] = None,
) -> float:
    """
    Computes Mean Absolute Error (MAE) strictly over entries where mask is True.

    Formula:
        MAE = (1 / |Omega|) * sum_{(u,i) in Omega} |R_true[u,i] - R_pred[u,i]|

    Args:
        R_true: Ground-truth matrix of shape (m, n).
        R_pred: Predicted matrix of shape (m, n).
        mask: Boolean (or binary) mask of shape (m, n) indicating evaluation entries.
        clip_range: Optional (min_val, max_val) tuple to clip predictions before scoring.

    Returns:
        Scalar MAE as a standard Python float.
    """
    mask_bool = _validate_inputs(R_true, R_pred, mask)

    y_true = R_true[mask_bool]
    y_pred = R_pred[mask_bool]

    if clip_range is not None:
        y_pred = np.clip(y_pred, clip_range[0], clip_range[1])

    mae = np.mean(np.abs(y_true - y_pred, dtype=np.float64), dtype=np.float64)
    return float(mae)


def evaluate_predictions(
    R_train: np.ndarray,
    R_test: np.ndarray,
    R_pred: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    clip_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """
    Convenience wrapper returning Train and Test RMSE & MAE in a single dictionary
    for easy logging into Pandas DataFrames during experiments.
    """
    return {
        "train_rmse": masked_rmse(R_train, R_pred, train_mask, clip_range=clip_range),
        "train_mae": masked_mae(R_train, R_pred, train_mask, clip_range=clip_range),
        "test_rmse": masked_rmse(R_test, R_pred, test_mask, clip_range=clip_range),
        "test_mae": masked_mae(R_test, R_pred, test_mask, clip_range=clip_range),
    }


class Timer:
    """
    High-resolution context manager for profiling code blocks using time.perf_counter().

    Usage:
        with Timer() as t:
            R_pred = predict_svd(R_train, train_mask, k=10)
        print(f"Elapsed: {t.elapsed:.4f}s")
    """

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.elapsed = time.perf_counter() - self.start_time


def profile_call(
    func: Callable[..., Any], *args: Any, **kwargs: Any
) -> Tuple[Any, float]:
    """
    Executes a callable and returns (result, elapsed_seconds).

    Usage:
        R_pred, elapsed = profile_call(predict_global_mean, R_train, train_mask)
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


if __name__ == "__main__":
    # Quick sanity check: run `python metrics.py` in terminal to verify
    R_true_demo = np.array(
        [[5.0, 3.0, np.nan], [4.0, 0.0, 2.0], [1.0, 5.0, 4.0]], dtype=np.float32
    )
    R_pred_demo = np.array(
        [[4.0, 3.0, 99.0], [2.0, 99.0, 3.0], [1.0, 4.0, 2.0]], dtype=np.float32
    )
    # Only evaluate on (0,0)->err=1, (1,0)->err=2, (1,2)->err=1, (2,1)->err=1
    # Squared errors: 1 + 4 + 1 + 1 = 7 -> MSE = 7/4 = 1.75 -> RMSE = sqrt(1.75) = 1.3228756
    # Absolute errors: 1 + 2 + 1 + 1 = 5 -> MAE = 5/4 = 1.25
    mask_demo = np.array(
        [[True, False, False], [True, False, True], [False, True, False]]
    )

    with Timer() as timer:
        rmse_val = masked_rmse(R_true_demo, R_pred_demo, mask_demo)
        mae_val = masked_mae(R_true_demo, R_pred_demo, mask_demo)

    assert np.isclose(rmse_val, np.sqrt(1.75)), f"Unexpected RMSE: {rmse_val}"
    assert np.isclose(mae_val, 1.25), f"Unexpected MAE: {mae_val}"
    print(
        f"[metrics.py OK] RMSE: {rmse_val:.6f} | MAE: {mae_val:.6f} | Time: {timer.elapsed * 1e3:.3f} ms"
    )