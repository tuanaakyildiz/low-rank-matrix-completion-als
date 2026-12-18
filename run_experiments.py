"""
Controlled multi-seed experiment suite for Low-Rank Matrix Completion (ALS).

Executes all four experiments reported in the BIL537 final report:
  - Experiment A: Latent rank sweep (k in {2, 5, 10, 20, 50}) on Synthetic (p=0.80) & Goodreads-10k
  - Experiment B: Sparsity breakdown (p in {0.70, 0.80, 0.85, 0.90, 0.92, 0.95}) vs. d_f = 1,975
  - Experiment C: Regularization & numerical stability (lambda in {0.0, 0.01, 0.1, 1.0, 10.0})
  - Experiment D: Monotonic convergence curves & full baseline comparison (raw vs. centered ALS)

Saves all raw/aggregated CSV tables and classic monochrome IEEE vector PDF (+ 300 DPI PNG)
figures inside results/.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so script runs cleanly in terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.als_solver import fit_als
from src.baselines import predict_additive_bias, predict_global_mean, predict_svd
from src.goodreads_data import load_goodreads_data
from src.metrics import evaluate_predictions, profile_call
from src.synthetic_data import generate_synthetic_data


# ---------------------------------------------------------------------------
# Global Experiment Configuration
# ---------------------------------------------------------------------------
SEEDS: List[int] = [42, 43, 44, 45, 46]
DATA_SEED: int = 42
RESULTS_DIR = Path("results")
GOODREADS_CSV = Path("data/ratings.csv")

# Classic monochrome IEEE Matplotlib styling
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#cccccc",
        "grid.alpha": 0.6,
        "grid.linestyle": "--",
        "lines.linewidth": 1.6,
        "lines.markersize": 5.5,
        "hatch.linewidth": 0.7,
    }
)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    """Saves both vector PDF (for Overleaf LaTeX) and 300-DPI PNG (for preview)."""
    pdf_path = RESULTS_DIR / f"{stem}.pdf"
    png_path = RESULTS_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {pdf_path} & {png_path}")


def _aggregate(df: pd.DataFrame, group_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
    """Computes mean and std across random seeds for clean reporting tables."""
    agg_dict = {col: ["mean", "std"] for col in metric_cols}
    summary = df.groupby(group_cols, as_index=False).agg(agg_dict)
    summary.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary.columns.to_flat_index()
    ]
    return summary


# ===========================================================================
# EXPERIMENT A: Latent Rank k Sweep
# ===========================================================================
def run_experiment_a(
    M_syn: np.ndarray,
    R_tr_syn: np.ndarray,
    tr_m_syn: np.ndarray,
    te_m_syn: np.ndarray,
    R_tr_gr: np.ndarray,
    R_te_gr: np.ndarray,
    tr_m_gr: np.ndarray,
    te_m_gr: np.ndarray,
) -> None:
    print("\n" + "=" * 76)
    print("EXPERIMENT A: Latent Rank Sweep (k in {2, 5, 10, 20, 50}, 5 seeds)")
    print("=" * 76)

    ranks = [2, 5, 10, 20, 50]

    # --- A1: Synthetic (m=200, n=200, r*=5, p=0.80, lambda=0.1) ---
    syn_rows: List[Dict] = []
    for k in ranks:
        for seed in SEEDS:
            R_pred, _, _, _, runtime, diag = fit_als(
                R_tr_syn, tr_m_syn, k=k, lambda_reg=0.1, max_iter=30, tol=1e-4, seed=seed
            )
            sc = evaluate_predictions(R_tr_syn, M_syn, R_pred, tr_m_syn, te_m_syn)
            syn_rows.append(
                {
                    "k": k,
                    "seed": seed,
                    "train_rmse": sc["train_rmse"],
                    "test_rmse": sc["test_rmse"],
                    "test_mae": sc["test_mae"],
                    "runtime_s": runtime,
                    "n_iters": diag["n_iters"],
                    "rank_deficient_total": diag["rank_deficient_users"] + diag["rank_deficient_items"],
                    "cond_median": diag["cond_median"],
                }
            )
    df_syn_raw = pd.DataFrame(syn_rows)
    df_syn = _aggregate(
        df_syn_raw,
        ["k"],
        ["train_rmse", "test_rmse", "test_mae", "runtime_s", "n_iters", "cond_median"],
    )
    df_syn_raw.to_csv(RESULTS_DIR / "expA_rank_synthetic_raw.csv", index=False)
    df_syn.to_csv(RESULTS_DIR / "expA_rank_synthetic.csv", index=False)

    print("\n[A1] Synthetic (200x200, r*=5, p=0.80, sigma=0.10, lambda=0.1):")
    for _, r in df_syn.iterrows():
        print(
            f"  k={int(r['k']):2d} | Train RMSE: {r['train_rmse_mean']:.4f} +/- {r['train_rmse_std']:.4f} | "
            f"Test RMSE: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"Time: {r['runtime_s_mean']:.3f}s | MedCond: {r['cond_median_mean']:.1f}"
        )

    # --- A2: Goodreads-10k (1000x1996, lambda=10.0, clipped [1,5]) ---
    gr_rows: List[Dict] = []
    for k in ranks:
        for seed in SEEDS:
            R_pred, _, _, _, runtime, diag = fit_als(
                R_tr_gr, tr_m_gr, k=k, lambda_reg=10.0, max_iter=20, tol=1e-4, seed=seed
            )
            sc = evaluate_predictions(
                R_tr_gr, R_te_gr, R_pred, tr_m_gr, te_m_gr, clip_range=(1.0, 5.0)
            )
            gr_rows.append(
                {
                    "k": k,
                    "seed": seed,
                    "train_rmse": sc["train_rmse"],
                    "test_rmse": sc["test_rmse"],
                    "test_mae": sc["test_mae"],
                    "runtime_s": runtime,
                    "n_iters": diag["n_iters"],
                    "rank_deficient_total": diag["rank_deficient_users"] + diag["rank_deficient_items"],
                    "cond_median": diag["cond_median"],
                }
            )
    df_gr_raw = pd.DataFrame(gr_rows)
    df_gr = _aggregate(
        df_gr_raw,
        ["k"],
        ["train_rmse", "test_rmse", "test_mae", "runtime_s", "n_iters", "cond_median"],
    )
    df_gr_raw.to_csv(RESULTS_DIR / "expA_rank_goodreads_raw.csv", index=False)
    df_gr.to_csv(RESULTS_DIR / "expA_rank_goodreads.csv", index=False)

    print("\n[A2] Goodreads-10k (1000x1996, lambda=10.0, clipped [1,5]):")
    for _, r in df_gr.iterrows():
        print(
            f"  k={int(r['k']):2d} | Train RMSE: {r['train_rmse_mean']:.4f} +/- {r['train_rmse_std']:.4f} | "
            f"Test RMSE: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"Time: {r['runtime_s_mean']:.3f}s | MedCond: {r['cond_median_mean']:.1f}"
        )

    # --- Plot Figure 1 (Monochrome IEEE): 3-panel Rank Sweep ---
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))

    # Panel 1: Synthetic Train vs Test RMSE
    ax = axes[0]
    ax.errorbar(
        df_syn["k"], df_syn["train_rmse_mean"], yerr=df_syn["train_rmse_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="Train RMSE (noisy)"
    )
    ax.errorbar(
        df_syn["k"], df_syn["test_rmse_mean"], yerr=df_syn["test_rmse_std"],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="Test RMSE (vs $M^*$)"
    )
    ax.axvline(5, color="#000000", linestyle=":", linewidth=1.2, label="True rank $r^*=5$")
    ax.set_title("(a) Synthetic ($r^*=5, p=0.80$)")
    ax.set_xlabel("Latent Rank $k$")
    ax.set_ylabel("Masked RMSE")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 2: Goodreads Train vs Test RMSE
    ax = axes[1]
    ax.errorbar(
        df_gr["k"], df_gr["train_rmse_mean"], yerr=df_gr["train_rmse_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="Train RMSE"
    )
    ax.errorbar(
        df_gr["k"], df_gr["test_rmse_mean"], yerr=df_gr["test_rmse_std"],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="Test RMSE"
    )
    ax.set_title(r"(b) Goodreads-10k ($\lambda=10.0$)")
    ax.set_xlabel("Latent Rank $k$")
    ax.set_ylabel("Masked RMSE (clipped [1,5])")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 3: Wall-clock Runtime Scaling vs k
    ax = axes[2]
    ax.errorbar(
        df_syn["k"], df_syn["runtime_s_mean"], yerr=df_syn["runtime_s_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="Synthetic (200×200)"
    )
    ax.errorbar(
        df_gr["k"], df_gr["runtime_s_mean"], yerr=df_gr["runtime_s_std"],
        linestyle="-", marker="^", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="Goodreads (1000×1996)"
    )
    ax.set_title(r"(c) Runtime Scaling $\mathcal{O}((m+n)k^3)$")
    ax.set_xlabel("Latent Rank $k$")
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    fig.tight_layout()
    _save_fig(fig, "fig1_rank_sweep")


# ===========================================================================
# EXPERIMENT B: Sparsity Breakdown vs. Degrees-of-Freedom Bound
# ===========================================================================
def run_experiment_b() -> None:
    print("\n" + "=" * 76)
    print("EXPERIMENT B: Sparsity Breakdown (p in {0.70, 0.80, 0.85, 0.90, 0.92, 0.95}, 5 seeds)")
    print("=" * 76)

    missing_ratios = [0.70, 0.80, 0.85, 0.90, 0.92, 0.95]
    m, n, r_star = 200, 200, 5
    d_f = r_star * (m + n - r_star)  # 1,975 degrees of freedom

    rows: List[Dict] = []
    for p in missing_ratios:
        M_true, R_tr, tr_m, te_m = generate_synthetic_data(
            m=m, n=n, true_rank=r_star, missingness_ratio=p, noise_std=0.10, seed=DATA_SEED
        )
        n_train = int(tr_m.sum())
        oversampling = n_train / d_f

        # Deterministic baselines at this sparsity
        R_gm = predict_global_mean(R_tr, tr_m)
        R_svd = predict_svd(R_tr, tr_m, k=r_star, gamma=5.0)
        gm_rmse = evaluate_predictions(R_tr, M_true, R_gm, tr_m, te_m)["test_rmse"]
        svd_rmse = evaluate_predictions(R_tr, M_true, R_svd, tr_m, te_m)["test_rmse"]

        for seed in SEEDS:
            R_pred, _, _, _, runtime, diag = fit_als(
                R_tr, tr_m, k=r_star, lambda_reg=0.1, max_iter=50, tol=1e-4, seed=seed
            )
            sc = evaluate_predictions(R_tr, M_true, R_pred, tr_m, te_m)
            rows.append(
                {
                    "missingness_p": p,
                    "seed": seed,
                    "n_train": n_train,
                    "oversampling_ratio": oversampling,
                    "als_train_rmse": sc["train_rmse"],
                    "als_test_rmse": sc["test_rmse"],
                    "als_test_mae": sc["test_mae"],
                    "global_mean_test_rmse": gm_rmse,
                    "svd_test_rmse": svd_rmse,
                    "rank_deficient_total": diag["rank_deficient_users"] + diag["rank_deficient_items"],
                    "cond_median": diag["cond_median"],
                    "runtime_s": runtime,
                }
            )

    df_raw = pd.DataFrame(rows)
    df_sum = _aggregate(
        df_raw,
        ["missingness_p", "n_train", "oversampling_ratio"],
        [
            "als_train_rmse",
            "als_test_rmse",
            "als_test_mae",
            "global_mean_test_rmse",
            "svd_test_rmse",
            "rank_deficient_total",
            "cond_median",
        ],
    )
    df_raw.to_csv(RESULTS_DIR / "expB_sparsity_raw.csv", index=False)
    df_sum.to_csv(RESULTS_DIR / "expB_sparsity.csv", index=False)

    print(f"\nTheoretical Degrees of Freedom d_f = r*(m+n-r*) = {d_f}")
    for _, r in df_sum.iterrows():
        print(
            f"  p={r['missingness_p']:.2f} | |Omega_tr|={int(r['n_train']):4d} ({r['oversampling_ratio']:.2f}x d_f) | "
            f"ALS Test: {r['als_test_rmse_mean']:.4f} +/- {r['als_test_rmse_std']:.4f} | "
            f"SVD Test: {r['svd_test_rmse_mean']:.4f} | "
            f"RankDef: {int(r['rank_deficient_total_mean']):3d}"
        )

    # --- Plot Figure 2 (Monochrome IEEE): Sparsity Breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))

    # Panel 1: Test RMSE vs Missingness Ratio p
    ax = axes[0]
    ax.errorbar(
        df_sum["missingness_p"] * 100,
        df_sum["als_test_rmse_mean"],
        yerr=df_sum["als_test_rmse_std"],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label=r"ALS ($k=5, \lambda=0.1$)"
    )
    ax.plot(
        df_sum["missingness_p"] * 100, df_sum["svd_test_rmse_mean"],
        linestyle="--", marker="^", color="#444444", markerfacecolor="white",
        markeredgecolor="#444444", markeredgewidth=1.2, label="Bias-Imputed SVD ($k=5$)"
    )
    ax.plot(
        df_sum["missingness_p"] * 100, df_sum["global_mean_test_rmse_mean"],
        linestyle=":", marker="o", color="#777777", markerfacecolor="white",
        markeredgecolor="#777777", markeredgewidth=1.1, label="Global Mean"
    )
    p_crit = (1.0 - d_f / (0.80 * m * n)) * 100
    ax.axvline(p_crit, color="#000000", linestyle="-.", linewidth=1.2, label=f"$|\\Omega_{{tr}}|=d_f$ ($p\\approx{p_crit:.1f}\\%$)")
    ax.set_title("(a) Recovery Error vs. Missingness Ratio")
    ax.set_xlabel("Missingness Ratio $p$ (%)")
    ax.set_ylabel("Test RMSE (vs. Clean $M^*$)")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 2: Test RMSE vs Oversampling Ratio |Omega_train| / d_f
    ax = axes[1]
    ax.errorbar(
        df_sum["oversampling_ratio"],
        df_sum["als_test_rmse_mean"],
        yerr=df_sum["als_test_rmse_std"],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="ALS Test RMSE"
    )
    ax.errorbar(
        df_sum["oversampling_ratio"],
        df_sum["als_train_rmse_mean"],
        yerr=df_sum["als_train_rmse_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="ALS Train RMSE"
    )
    ax.axvline(1.0, color="#000000", linestyle="-.", linewidth=1.2, label="Underdetermined Bound ($|\\Omega_{tr}|/d_f = 1$)")
    ax.invert_xaxis()
    ax.set_title("(b) Phase Transition Across $d_f = 1{,}975$ Bound")
    ax.set_xlabel("Oversampling Ratio $|\\Omega_{\\mathrm{train}}| / d_f$ (decreasing $\\rightarrow$)")
    ax.set_ylabel("Masked RMSE")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    fig.tight_layout()
    _save_fig(fig, "fig2_sparsity_breakdown")


# ===========================================================================
# EXPERIMENT C: Regularization lambda & Numerical Conditioning
# ===========================================================================
def run_experiment_c(
    M_syn_90: np.ndarray,
    R_tr_syn_90: np.ndarray,
    tr_m_syn_90: np.ndarray,
    te_m_syn_90: np.ndarray,
    R_tr_gr: np.ndarray,
    R_te_gr: np.ndarray,
    tr_m_gr: np.ndarray,
    te_m_gr: np.ndarray,
) -> None:
    print("\n" + "=" * 76)
    print("EXPERIMENT C: Regularization & Conditioning (lambda in {0, 0.01, 0.1, 1, 10})")
    print("=" * 76)

    lambdas = [0.0, 0.01, 0.1, 1.0, 10.0]

    # --- C1: Synthetic (p=0.90, k=10 overparameterized to expose empirical singularity) ---
    syn_rows: List[Dict] = []
    for lam in lambdas:
        for seed in SEEDS:
            R_pred, _, _, _, runtime, diag = fit_als(
                R_tr_syn_90, tr_m_syn_90, k=10, lambda_reg=lam, max_iter=25, tol=1e-4, seed=seed
            )
            sc = evaluate_predictions(R_tr_syn_90, M_syn_90, R_pred, tr_m_syn_90, te_m_syn_90)
            syn_rows.append(
                {
                    "lambda": lam,
                    "seed": seed,
                    "train_rmse": sc["train_rmse"],
                    "test_rmse": sc["test_rmse"],
                    "test_mae": sc["test_mae"],
                    "cond_median": diag["cond_median"],
                    "cond_max": diag["cond_max"],
                    "ill_conditioned_count": diag["ill_conditioned_count"],
                    "rank_deficient_total": diag["rank_deficient_users"] + diag["rank_deficient_items"],
                    "singularity_fallbacks": diag["singularity_fallbacks"],
                    "factor_norm_total": np.hypot(diag["factor_norm_U"], diag["factor_norm_V"]),
                    "runtime_s": runtime,
                }
            )
    df_syn_raw = pd.DataFrame(syn_rows)
    df_syn = _aggregate(
        df_syn_raw,
        ["lambda"],
        [
            "train_rmse",
            "test_rmse",
            "cond_median",
            "cond_max",
            "ill_conditioned_count",
            "rank_deficient_total",
            "singularity_fallbacks",
            "factor_norm_total",
        ],
    )
    df_syn_raw.to_csv(RESULTS_DIR / "expC_reg_synthetic_raw.csv", index=False)
    df_syn.to_csv(RESULTS_DIR / "expC_reg_synthetic.csv", index=False)

    print("\n[C1] Synthetic (p=0.90, r*=5, model rank k=10):")
    for _, r in df_syn.iterrows():
        print(
            f"  lam={r['lambda']:5.2f} | Train: {r['train_rmse_mean']:.4f} | "
            f"Test: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"MedCond: {r['cond_median_mean']:.2e} | IllCond: {r['ill_conditioned_count_mean']:.1f}/400 | "
            f"Fallbacks: {r['singularity_fallbacks_mean']:.1f} | ||U,V||_F: {r['factor_norm_total_mean']:.1f}"
        )

    # --- C2: Goodreads-10k (k=10, clipped [1,5]) ---
    gr_rows: List[Dict] = []
    for lam in lambdas:
        for seed in SEEDS:
            R_pred, _, _, _, runtime, diag = fit_als(
                R_tr_gr, tr_m_gr, k=10, lambda_reg=lam, max_iter=20, tol=1e-4, seed=seed
            )
            sc = evaluate_predictions(
                R_tr_gr, R_te_gr, R_pred, tr_m_gr, te_m_gr, clip_range=(1.0, 5.0)
            )
            gr_rows.append(
                {
                    "lambda": lam,
                    "seed": seed,
                    "train_rmse": sc["train_rmse"],
                    "test_rmse": sc["test_rmse"],
                    "test_mae": sc["test_mae"],
                    "cond_median": diag["cond_median"],
                    "cond_max": diag["cond_max"],
                    "ill_conditioned_count": diag["ill_conditioned_count"],
                    "rank_deficient_total": diag["rank_deficient_users"] + diag["rank_deficient_items"],
                    "singularity_fallbacks": diag["singularity_fallbacks"],
                    "factor_norm_total": np.hypot(diag["factor_norm_U"], diag["factor_norm_V"]),
                    "runtime_s": runtime,
                }
            )
    df_gr_raw = pd.DataFrame(gr_rows)
    df_gr = _aggregate(
        df_gr_raw,
        ["lambda"],
        [
            "train_rmse",
            "test_rmse",
            "cond_median",
            "cond_max",
            "ill_conditioned_count",
            "rank_deficient_total",
            "singularity_fallbacks",
            "factor_norm_total",
        ],
    )
    df_gr_raw.to_csv(RESULTS_DIR / "expC_reg_goodreads_raw.csv", index=False)
    df_gr.to_csv(RESULTS_DIR / "expC_reg_goodreads.csv", index=False)

    print("\n[C2] Goodreads-10k (1000x1996, model rank k=10, clipped [1,5]):")
    for _, r in df_gr.iterrows():
        print(
            f"  lam={r['lambda']:5.2f} | Train: {r['train_rmse_mean']:.4f} | "
            f"Test: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"MedCond: {r['cond_median_mean']:.2e} | IllCond: {r['ill_conditioned_count_mean']:.1f}/2996 | "
            f"Fallbacks: {r['singularity_fallbacks_mean']:.1f} | ||U,V||_F: {r['factor_norm_total_mean']:.1f}"
        )

    # --- Plot Figure 3 (Monochrome IEEE): Regularization Effect ---
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    x_pos = np.arange(len(lambdas))
    x_labels = [str(l) for l in lambdas]

    # Panel 1: Synthetic Test RMSE vs lambda (log y; clamp lower error bar positive)
    ax = axes[0]
    y_test = df_syn["test_rmse_mean"].to_numpy()
    y_test_err = df_syn["test_rmse_std"].to_numpy()
    lower_err = np.minimum(y_test_err, 0.85 * y_test)
    ax.errorbar(
        x_pos, y_test, yerr=[lower_err, y_test_err],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="Test RMSE (vs $M^*$)"
    )
    ax.errorbar(
        x_pos, df_syn["train_rmse_mean"], yerr=df_syn["train_rmse_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="Train RMSE"
    )
    ax.set_yscale("log")
    ax.set_xticks(x_pos, x_labels)
    ax.set_title("(a) Synthetic Error ($p=0.90, k=10$)")
    ax.set_xlabel(r"Regularization $\lambda$")
    ax.set_ylabel("Masked RMSE (log scale)")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 2: Goodreads Test RMSE vs lambda
    ax = axes[1]
    ax.errorbar(
        x_pos, df_gr["test_rmse_mean"], yerr=df_gr["test_rmse_std"],
        linestyle="-", marker="s", color="#000000", markerfacecolor="#000000",
        capsize=3, elinewidth=1.1, label="Test RMSE"
    )
    ax.errorbar(
        x_pos, df_gr["train_rmse_mean"], yerr=df_gr["train_rmse_std"],
        linestyle="--", marker="o", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, capsize=3, elinewidth=1.0,
        label="Train RMSE"
    )
    ax.set_xticks(x_pos, x_labels)
    ax.set_title("(b) Goodreads-10k Error ($k=10$)")
    ax.set_xlabel(r"Regularization $\lambda$")
    ax.set_ylabel("Masked RMSE (clipped [1,5])")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 3: Median Gram Condition Number kappa_2(A) (Log Scale)
    ax = axes[2]
    ax.plot(
        x_pos, df_syn["cond_median_mean"],
        linestyle="-", marker="o", color="#000000", markerfacecolor="#000000",
        label="Synthetic ($k=10$)"
    )
    ax.plot(
        x_pos, df_gr["cond_median_mean"],
        linestyle="--", marker="^", color="#555555", markerfacecolor="white",
        markeredgecolor="#555555", markeredgewidth=1.2, label="Goodreads ($k=10$)"
    )
    ax.set_yscale("log")
    ax.set_xticks(x_pos, x_labels)
    ax.set_title(r"(c) Median Condition Number $\kappa_2(A)$")
    ax.set_xlabel(r"Regularization $\lambda$")
    ax.set_ylabel(r"Median $\kappa_2(A)$ (log scale)")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    fig.tight_layout()
    _save_fig(fig, "fig3_regularization_stability")


# ===========================================================================
# EXPERIMENT D: Convergence Curves & Full Baseline Benchmark
# ===========================================================================
def run_experiment_d(
    M_syn: np.ndarray,
    R_tr_syn: np.ndarray,
    tr_m_syn: np.ndarray,
    te_m_syn: np.ndarray,
    R_tr_gr: np.ndarray,
    R_te_gr: np.ndarray,
    tr_m_gr: np.ndarray,
    te_m_gr: np.ndarray,
) -> None:
    print("\n" + "=" * 76)
    print("EXPERIMENT D: Convergence Curves & Baseline Comparison (5 seeds)")
    print("=" * 76)

    # --- D1: Convergence Curves on Goodreads-10k (k=10, 20 fixed iterations) ---
    conv_lambdas = [0.01, 0.1, 1.0, 10.0]
    conv_rows: List[Dict] = []
    conv_curves: Dict[float, Dict[str, List[float]]] = {}

    print("\n[D1] Goodreads-10k Convergence & Monotonicity Check (k=10, 20 iters, seed=42):")
    for lam in conv_lambdas:
        _, _, _, rmse_hist, runtime, diag = fit_als(
            R_tr_gr, tr_m_gr, k=10, lambda_reg=lam, max_iter=20, tol=0.0, seed=42
        )
        obj_hist = diag["objective_history"]
        conv_curves[lam] = {"rmse": rmse_hist, "obj": obj_hist}
        print(
            f"  lam={lam:5.2f} | Monotonic L(U,V): {str(diag['is_monotonic']):5s} | "
            f"RMSE: {rmse_hist[0]:.4f} -> {rmse_hist[-1]:.4f} | "
            f"Obj: {obj_hist[0]:.1f} -> {obj_hist[-1]:.1f} | Time: {runtime:.3f}s"
        )
        for it, (rm, ob) in enumerate(zip(rmse_hist, obj_hist), start=1):
            conv_rows.append({"lambda": lam, "iteration": it, "train_rmse": rm, "objective_L": ob})

    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "expD_convergence.csv", index=False)

    # --- D2: Full Benchmark Table — Synthetic (p=0.80, r*=5) ---
    syn_bench_rows: List[Dict] = []
    for name, fn, kwargs in [
        ("Global Mean", predict_global_mean, {}),
        ("Additive Bias (gamma=5)", predict_additive_bias, {"gamma": 5.0}),
        ("Bias-Imputed SVD (k=5)", predict_svd, {"k": 5, "gamma": 5.0}),
    ]:
        R_hat, elapsed = profile_call(fn, R_tr_syn, tr_m_syn, **kwargs)
        sc = evaluate_predictions(R_tr_syn, M_syn, R_hat, tr_m_syn, te_m_syn)
        syn_bench_rows.append(
            {
                "model": name,
                "train_rmse_mean": sc["train_rmse"],
                "train_rmse_std": 0.0,
                "test_rmse_mean": sc["test_rmse"],
                "test_rmse_std": 0.0,
                "test_mae_mean": sc["test_mae"],
                "test_mae_std": 0.0,
                "runtime_s_mean": elapsed,
            }
        )

    for label, center_flag in [
        ("ALS Raw (k=5, lam=0.1)", False),
        ("ALS Centered (k=5, lam=0.1)", True),
    ]:
        tr_r, te_r, te_m_list, times = [], [], [], []
        for seed in SEEDS:
            R_hat, _, _, _, elapsed, _ = fit_als(
                R_tr_syn, tr_m_syn, k=5, lambda_reg=0.1, max_iter=30, tol=1e-4,
                seed=seed, center=center_flag
            )
            sc = evaluate_predictions(R_tr_syn, M_syn, R_hat, tr_m_syn, te_m_syn)
            tr_r.append(sc["train_rmse"])
            te_r.append(sc["test_rmse"])
            te_m_list.append(sc["test_mae"])
            times.append(elapsed)
        syn_bench_rows.append(
            {
                "model": label,
                "train_rmse_mean": float(np.mean(tr_r)),
                "train_rmse_std": float(np.std(tr_r, ddof=1)),
                "test_rmse_mean": float(np.mean(te_r)),
                "test_rmse_std": float(np.std(te_r, ddof=1)),
                "test_mae_mean": float(np.mean(te_m_list)),
                "test_mae_std": float(np.std(te_m_list, ddof=1)),
                "runtime_s_mean": float(np.mean(times)),
            }
        )
    df_syn_bench = pd.DataFrame(syn_bench_rows)
    df_syn_bench.to_csv(RESULTS_DIR / "expD_baselines_synthetic.csv", index=False)

    print("\n[D2-Synthetic] Full Baseline Comparison (200x200, r*=5, p=0.80):")
    for _, r in df_syn_bench.iterrows():
        print(
            f"  {r['model']:<28} | Test RMSE: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"Test MAE: {r['test_mae_mean']:.4f} | Time: {r['runtime_s_mean']:.4f}s"
        )

    # --- D3: Full Benchmark Table — Goodreads-10k (clipped [1,5]) ---
    gr_bench_rows: List[Dict] = []
    for name, fn, kwargs in [
        ("Global Mean", predict_global_mean, {}),
        ("Additive Bias (gamma=5)", predict_additive_bias, {"gamma": 5.0}),
        ("Bias-Imputed SVD (k=5)", predict_svd, {"k": 5, "gamma": 5.0}),
        ("Bias-Imputed SVD (k=10)", predict_svd, {"k": 10, "gamma": 5.0}),
    ]:
        R_hat, elapsed = profile_call(fn, R_tr_gr, tr_m_gr, **kwargs)
        sc = evaluate_predictions(
            R_tr_gr, R_te_gr, R_hat, tr_m_gr, te_m_gr, clip_range=(1.0, 5.0)
        )
        gr_bench_rows.append(
            {
                "model": name,
                "train_rmse_mean": sc["train_rmse"],
                "train_rmse_std": 0.0,
                "test_rmse_mean": sc["test_rmse"],
                "test_rmse_std": 0.0,
                "test_mae_mean": sc["test_mae"],
                "test_mae_std": 0.0,
                "runtime_s_mean": elapsed,
            }
        )

    for label, k_val, lam_val, center_flag in [
        ("ALS Raw (k=5, lam=10)", 5, 10.0, False),
        ("ALS Raw (k=10, lam=10)", 10, 10.0, False),
        ("ALS Centered (k=5, lam=10)", 5, 10.0, True),
        ("ALS Centered (k=10, lam=10)", 10, 10.0, True),
    ]:
        tr_r, te_r, te_m_list, times = [], [], [], []
        for seed in SEEDS:
            R_hat, _, _, _, elapsed, _ = fit_als(
                R_tr_gr, tr_m_gr, k=k_val, lambda_reg=lam_val, max_iter=20, tol=1e-4,
                seed=seed, center=center_flag
            )
            sc = evaluate_predictions(
                R_tr_gr, R_te_gr, R_hat, tr_m_gr, te_m_gr, clip_range=(1.0, 5.0)
            )
            tr_r.append(sc["train_rmse"])
            te_r.append(sc["test_rmse"])
            te_m_list.append(sc["test_mae"])
            times.append(elapsed)
        gr_bench_rows.append(
            {
                "model": label,
                "train_rmse_mean": float(np.mean(tr_r)),
                "train_rmse_std": float(np.std(tr_r, ddof=1)),
                "test_rmse_mean": float(np.mean(te_r)),
                "test_rmse_std": float(np.std(te_r, ddof=1)),
                "test_mae_mean": float(np.mean(te_m_list)),
                "test_mae_std": float(np.std(te_m_list, ddof=1)),
                "runtime_s_mean": float(np.mean(times)),
            }
        )
    df_gr_bench = pd.DataFrame(gr_bench_rows)
    df_gr_bench.to_csv(RESULTS_DIR / "expD_baselines_goodreads.csv", index=False)

    print("\n[D3-Goodreads] Full Baseline Comparison (1000x1996, clipped [1,5]):")
    for _, r in df_gr_bench.iterrows():
        print(
            f"  {r['model']:<28} | Test RMSE: {r['test_rmse_mean']:.4f} +/- {r['test_rmse_std']:.4f} | "
            f"Test MAE: {r['test_mae_mean']:.4f} | Time: {r['runtime_s_mean']:.4f}s"
        )

    # --- Plot Figure 4 (Monochrome IEEE): Convergence + Hatched Bar Chart ---
    fig, axes = plt.subplots(
        1, 3, figsize=(11.4, 3.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.3]}
    )
    iters = np.arange(1, 21)

    # Distinct monochrome styles for the 4 lambda curves
    curve_styles = [
        {"color": "#777777", "ls": ":",  "marker": "o", "mfc": "white",   "mec": "#777777"},
        {"color": "#555555", "ls": "-.", "marker": "^", "mfc": "white",   "mec": "#555555"},
        {"color": "#333333", "ls": "--", "marker": "D", "mfc": "#333333", "mec": "#333333"},
        {"color": "#000000", "ls": "-",  "marker": "s", "mfc": "#000000", "mec": "#000000"},
    ]

    # Panel 1: Training RMSE vs Iteration
    ax = axes[0]
    for lam, st in zip(conv_lambdas, curve_styles):
        ax.plot(
            iters, conv_curves[lam]["rmse"],
            linestyle=st["ls"], marker=st["marker"], markersize=4.5, markevery=2,
            color=st["color"], markerfacecolor=st["mfc"], markeredgecolor=st["mec"],
            markeredgewidth=1.0, label=rf"$\lambda={lam}$"
        )
    ax.set_title("(a) Goodreads Train RMSE Convergence")
    ax.set_xlabel("ALS Iteration $t$")
    ax.set_ylabel("Training RMSE")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 2: Full Regularized Objective L(U,V) vs Iteration (Normalized to Iter 1 = 1.0)
    ax = axes[1]
    for lam, st in zip(conv_lambdas, curve_styles):
        obj = np.array(conv_curves[lam]["obj"], dtype=np.float64)
        ax.plot(
            iters, obj / obj[0],
            linestyle=st["ls"], marker=st["marker"], markersize=4.5, markevery=2,
            color=st["color"], markerfacecolor=st["mfc"], markeredgecolor=st["mec"],
            markeredgewidth=1.0, label=rf"$\lambda={lam}$"
        )
    ax.set_title(r"(b) Monotonic Descent of $\mathcal{L}(U^{(t)}, V^{(t)})$")
    ax.set_xlabel("ALS Iteration $t$")
    ax.set_ylabel(r"Relative Objective $\mathcal{L}^{(t)} / \mathcal{L}^{(1)}$")
    ax.legend(loc="best", frameon=True, edgecolor="#000000", facecolor="white")

    # Panel 3: Goodreads Test RMSE Comparison Bar Chart (Grayscale + Hatching)
    ax = axes[2]
    short_labels = [
        "Global Mean",
        "Add. Bias",
        "SVD (k=5)",
        "SVD (k=10)",
        "ALS Raw (k=5)",
        "ALS Raw (k=10)",
        "ALS Ctr (k=5)",
        "ALS Ctr (k=10)",
    ]
    bar_colors = [
        "#dcdcdc",  # Global Mean
        "#ffffff",  # Add. Bias
        "#c8c8c8",  # SVD k=5
        "#adadad",  # SVD k=10
        "#ffffff",  # ALS Raw k=5
        "#e0e0e0",  # ALS Raw k=10
        "#909090",  # ALS Ctr k=5
        "#686868",  # ALS Ctr k=10
    ]
    bar_hatches = ["", "///", "...", "...", "xxx", "xxx", "", ""]
    y_vals = df_gr_bench["test_rmse_mean"].to_numpy()
    y_errs = df_gr_bench["test_rmse_std"].to_numpy()
    x_idx = np.arange(len(short_labels))

    bars = ax.bar(
        x_idx, y_vals, yerr=y_errs, color=bar_colors,
        edgecolor="#000000", linewidth=0.8, capsize=2.5,
        error_kw={"ecolor": "#000000", "elinewidth": 1.0}
    )
    for bar, h in zip(bars, bar_hatches):
        if h:
            bar.set_hatch(h)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_labels, rotation=32, ha="right", fontsize=7.8)
    ax.set_ylim(max(0.0, y_vals.min() - 0.08), y_vals.max() + 0.06)
    ax.set_title("(c) Goodreads-10k Test RMSE Comparison")
    ax.set_ylabel("Test RMSE (clipped [1,5])")

    fig.tight_layout()
    _save_fig(fig, "fig4_convergence_and_baselines")


# ===========================================================================
# Main Entrypoint
# ===========================================================================
def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets (fixed data seed = 42)...")
    # p=0.80 (recoverable sparse regime) for Exp A1 & D2
    M_syn_80, R_tr_syn_80, tr_m_syn_80, te_m_syn_80 = generate_synthetic_data(
        m=200, n=200, true_rank=5, missingness_ratio=0.80, noise_std=0.10, seed=DATA_SEED
    )
    # p=0.90 (high-sparsity stress test) for Exp C1 regularization study
    M_syn_90, R_tr_syn_90, tr_m_syn_90, te_m_syn_90 = generate_synthetic_data(
        m=200, n=200, true_rank=5, missingness_ratio=0.90, noise_std=0.10, seed=DATA_SEED
    )
    R_tr_gr, R_te_gr, tr_m_gr, te_m_gr = load_goodreads_data(
        csv_path=GOODREADS_CSV, max_users=1000, max_items=2000, test_ratio=0.20, seed=DATA_SEED
    )
    print(
        f"  Synthetic (p=0.80): {M_syn_80.shape} | Train={tr_m_syn_80.sum()} | Test={te_m_syn_80.sum()}"
    )
    print(
        f"  Synthetic (p=0.90): {M_syn_90.shape} | Train={tr_m_syn_90.sum()} | Test={te_m_syn_90.sum()}"
    )
    print(
        f"  Goodreads-10k     : {R_tr_gr.shape} | Train={tr_m_gr.sum()} | Test={te_m_gr.sum()}"
    )

    run_experiment_a(M_syn_80, R_tr_syn_80, tr_m_syn_80, te_m_syn_80, R_tr_gr, R_te_gr, tr_m_gr, te_m_gr)
    run_experiment_b()
    run_experiment_c(M_syn_90, R_tr_syn_90, tr_m_syn_90, te_m_syn_90, R_tr_gr, R_te_gr, tr_m_gr, te_m_gr)
    run_experiment_d(M_syn_80, R_tr_syn_80, tr_m_syn_80, te_m_syn_80, R_tr_gr, R_te_gr, tr_m_gr, te_m_gr)

    total_time = time.perf_counter() - t0
    print("\n" + "=" * 76)
    print(f"ALL EXPERIMENTS COMPLETE in {total_time:.2f}s. Artifacts saved to '{RESULTS_DIR.resolve()}'.")
    print("=" * 76)


if __name__ == "__main__":
    main()