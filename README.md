# Low-Rank Matrix Completion for Recommendation Systems (ALS from Scratch)

This repository contains a modular, from-scratch NumPy implementation of Tikhonov-regularized Alternating Least Squares (ALS), three benchmark baselines, and the complete multi-seed experimental suite accompanying the final IEEE report.

---

## 1. Environment & Verified Versions

All experiments were executed locally on Windows (PowerShell) with the following verified package versions:

- **Python:** `3.14.3`
- **NumPy:** `2.5.5`
- **SciPy:** `1.18.1`
- **Pandas:** `3.1.1`
- **Matplotlib:** `3.11.2`
- **scikit-learn:** `1.9.1`

### Setup Instructions

From the project root directory (`low-rank-matrix-completion-als/`):

```powershell
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

On macOS / Linux, replace the activation line with `source .venv/bin/activate`.

---

## 2. Dataset Access & Preprocessing

### A. Synthetic Low-Rank Benchmark (`src/synthetic_data.py`)
Generated procedurally without external files:
- Ground-truth matrix $M^* = A B^\top \in \mathbb{R}^{200 \times 200}$ with true rank $r^* = 5$ ($d_f = r^*(m+n-r^*) = 1{,}975$), where $A \in \mathbb{R}^{200 \times 5}$ and $B \in \mathbb{R}^{200 \times 5}$ are drawn i.i.d. from $\mathcal{N}(0, 1)$.
- Additive Gaussian observation noise $E \sim \mathcal{N}(0, 0.10^2)$ is added to observed training entries, while test accuracy is evaluated against the clean ground truth $M^*$.
- Uniform random missingness mask at ratio $p$, followed by an 80/20 user-stratified train/test split with row/column orphan rescue (`src/split_utils.py`) guaranteeing $\ge 1$ training observation per active row and column.

### B. Goodreads-10k Empirical Dataset (`src/goodreads_data.py`)
- **Source:** Public Goodreads-10k dataset (`goodbooks-10k` / Kaggle `ratings.csv`, containing integer user–book ratings in $[1, 5]$ with columns `user_id`, `book_id`, `rating`).
- **Location:** Place `ratings.csv` inside the `data/` directory (`data/ratings.csv`). *(Included in the ESTUOYS submission archive; omitted from the public GitHub repository via `.gitignore`.)*
- **Preprocessing:**
  1. Select the top `2,000` most frequently rated books.
  2. Filter to the top `1,000` most active users among those books.
  3. Pivot into a `float32` user–item matrix (resulting shape `(1000, 1996)`, 4 unrated books dropped; density `4.90%`, with `78,676` training and `19,209` test ratings).
  4. Partition observed entries using the same 80/20 user-stratified split and orphan rescue (`seed=42`).
  5. Clip Goodreads predictions to the valid rating range `[1.0, 5.0]` during evaluation.

---

## 3. Repository Structure

```text
low-rank-matrix-completion-als/
├── data/
│   └── ratings.csv              # Goodreads-10k ratings CSV (place here when cloning from GitHub)
├── results/                     # Regenerated CSV summary/raw tables and monochrome PDF/PNG figures
├── src/
│   ├── __init__.py
│   ├── metrics.py               # Masked RMSE, masked MAE, evaluation wrapper, profiling
│   ├── split_utils.py           # User-stratified split with row & column orphan rescue
│   ├── synthetic_data.py        # Controlled rank-r* noisy synthetic matrix generator
│   ├── goodreads_data.py        # Goodreads-10k dense-core loader & splitter
│   ├── als_solver.py            # Regularized ALS solver + conditioning/monotonicity diagnostics
│   └── baselines.py             # Global Mean, Damped Additive Biases (gamma=5), Bias-Imputed SVD
├── run_experiments.py           # Master reproducible script regenerating all tables & figures
├── requirements.txt             # Minimum package requirements
└── README.md                    # This file
```

---

## 4. Random Seeds & Experimental Settings

- **Dataset split & generation seed:** `DATA_SEED = 42`
- **Multi-seed ALS initialization seeds:** `SEEDS = [42, 43, 44, 45, 46]` (5 seeds; reported as mean $\pm$ sample standard deviation).
- **Precision:** Factor and rating arrays stored in `np.float32`; masked RMSE/MAE, full objective $\mathcal{L}(U, V)$, and post-hoc Gram condition numbers $\kappa_2(A)$ accumulated in `np.float64`.
- **Early stopping:** Terminates when $\vert{}\mathrm{RMSE}_{\text{train}}^{(t-1)} - \mathrm{RMSE}_{\text{train}}^{(t)}\vert{} < 10^{-4}$ (disabled with `tol=0.0` in Experiment D1 to log all 20 iterations).
- **Controlled sweeps executed by `run_experiments.py`:**
  - **Experiment A (Latent Rank):** $k \in \{2, 5, 10, 20, 50\}$ on Synthetic ($p=0.80, \lambda=0.1, \text{max\_iter}=30$) and Goodreads-10k ($\lambda=10.0, \text{max\_iter}=20$).
  - **Experiment B (Sparsity Breakdown):** $p \in \{0.70, 0.80, 0.85, 0.90, 0.92, 0.95\}$ on Synthetic ($r^*=5, k=5, \lambda=0.1, \text{max\_iter}=50$) vs. $d_f = 1{,}975$.
  - **Experiment C (Regularization & Stability):** $\lambda \in \{0.0, 0.01, 0.1, 1.0, 10.0\}$ with $k=10$ on Synthetic ($p=0.90$) and Goodreads-10k.
  - **Experiment D (Convergence & Baselines):** 20-iteration convergence curves ($\lambda \in \{0.01, 0.1, 1.0, 10.0\}$, `seed=42`) plus comparison of Global Mean, Damped Additive Biases ($\gamma=5.0$), Bias-Imputed Truncated SVD, Raw ALS, and Mean-Centered ALS.

---

## 5. How to Run & Regenerate All Reported Tables and Figures

### Unit Verification of Individual Modules
Run from the project root using Python's `-m` flag:

```powershell
python -m src.metrics
python -m src.synthetic_data
python -m src.goodreads_data
python -m src.als_solver
python -m src.baselines
```

### Regenerate Every Reported Table and Figure
Run the master experiment script (~75 seconds on a standard CPU):

```powershell
python run_experiments.py
```

This command regenerates all artifacts inside `results/`:

| Reported Artifact | Generated Files in `results/` |
|---|---|
| Experiment A (Rank Sweep & Runtime) | `fig1_rank_sweep.pdf` (`.png`), `expA_rank_synthetic.csv`, `expA_rank_goodreads.csv` (+ `*_raw.csv`) |
| Experiment B (Sparsity Breakdown) | `fig2_sparsity_breakdown.pdf` (`.png`), `expB_sparsity.csv` (+ `_raw.csv`) |
| Experiment C (Regularization & Conditioning) | `fig3_regularization_stability.pdf` (`.png`), `expC_reg_synthetic.csv`, `expC_reg_goodreads.csv` (+ `*_raw.csv`) |
| Experiment D (Convergence & Baselines) | `fig4_convergence_and_baselines.pdf` (`.png`), `expD_convergence.csv`, `expD_baselines_synthetic.csv`, `expD_baselines_goodreads.csv` |