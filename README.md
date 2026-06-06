# Yield Curve Reconstruction with CIR Extensions

This repository reproduces the full U.S. Treasury yield curve from the observable 3‑month rate using Cox–Ingersoll–Ross (CIR) models and several deterministic extensions. The end-to-end workflow lives in the Colab-ready notebook `Yield_Curve_CIR_Extensions.ipynb`, which loads the data, calibrates the base model, layers on extensions, and reports diagnostics and performance metrics.

## Project Objectives

- Calibrate the single-factor CIR short-rate model to 3M yields.
- Extend the baseline with CIR++ constant and regime-conditioned deterministic shifts.
- Fit a two-factor CIR model (level + slope) and apply regime-dependent adjustments.
- Evaluate tenor-wise and overall R² scores on an out-of-sample test set, targeting ≥ 0.85.
- Provide exploratory data analysis (EDA), calibration diagnostics, and narrative answers to the project questions directly inside the notebook.

## Repository Layout

| Path | Description |
| --- | --- |
| `Yield_Curve_CIR_Extensions.ipynb` | Main notebook containing data preparation, model calibration, diagnostics, and reporting. |
| `train_data.csv` | Training zero-coupon yield curves (3M–30Y). |
| `test_data.csv` | Test-period yield curves for evaluation. |
| `test_data_3M.csv` | 3M short-rate series for the test period (used as observable input). |
| `figures/` | Auto-created folder holding EDA plots when the notebook runs locally. |

> **Note:** The notebook mirrors the helper logic from `cir_workflow.py`. On Colab, either upload the module alongside the notebook or paste the helper definitions into the notebook before running (the current branch still imports from the module).

## Getting Started

### 1. Environment

Create a virtual environment (recommended) and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # If you maintain a requirements file
# or install packages manually:
pip install numpy pandas matplotlib seaborn scikit-learn scipy
```

Jupyter/Colab-only dependencies used in the notebook:

- `ipykernel`
- `nbformat`

Install them if you plan to run locally:

```bash
pip install ipykernel nbformat
python -m ipykernel install --user --name yield-curve-venv
```

### 2. Data Placement

Ensure the three CSV files (`train_data.csv`, `test_data.csv`, `test_data_3M.csv`) live in the same directory as the notebook. In Colab, upload them via *Files → Upload* or mount Google Drive.

### 3. Running the Notebook

1. Launch Jupyter Lab/Notebook or open the notebook in Google Colab.
2. (Colab) Upload `cir_workflow.py` or paste the helper code into a cell before executing the workflow cells.
3. Run all cells from top to bottom. The EDA section produces correlation heatmaps, sample curve snapshots, and inversion statistics. Calibration diagnostics summarize parameter estimates and Feller ratios.
4. The evaluation section prints tenor-level metrics and overall R² scores for each model variant. The final cell reports the notebook-style (uniform-average) R² to match the benchmark notebook’s methodology.

## Methodology Highlights

- **CIR Calibration:** Maximum-likelihood estimation on the 3M rate with non-central chi-squared transition density.
- **Deterministic Shifts (CIR++):** Mean residual adjustments applied globally (constant shift) and conditional on short-rate regimes.
- **Two-Factor Extension:** Level and slope factors calibrated jointly using affine bond-pricing formulas, blending outputs via a calibrated weight.
- **Regime Detection:** Thresholds selected from quantiles of the training short rate to capture rate-cut and hiking regimes.
- **Diagnostics:** Per-tenor R², MAE, RMSE; Feller ratio monitoring; narrative answers to the project’s key questions embedded as markdown.

## Key Results

- **Best model:** Two-factor CIR with regime-conditioned deterministic shift.
- **Overall flattened R²:** ≈ 0.878 (test set).
- **Notebook-style uniform-average R²:** Reported in the final cell for direct comparison with external benchmarks (per-tenor R² > 0.95 for 6M–1Y, ~0.79 for 2Y).

The notebook retains alternative experiments (Kalman residual filter, spline corrections, etc.) as commentary or optional cells; only configurations meeting the ≥ 0.85 overall goal are highlighted in the final report.

## Reproducing Figures & Results on Colab

When running on Google Colab:

1. Upload the notebook and CSV files.
2. (Optional) Upload supporting plots folder; the notebook recreates it automatically if absent.
3. Execute the workflow cells sequentially; interactive widgets are not required.
4. Download or take note of the reported R² metrics for reporting.

## Future Work

Potential enhancements noted in the notebook:

- Introduce true jump-diffusion dynamics with Poisson jump components.
- Explore time-varying parameters κ(t), θ(t) with smoothing penalties.
- Incorporate Kalman filtering more robustly by tuning state-space hyperparameters.

Feel free to open an issue or start a new branch if you extend the pipeline. Contributions should maintain the single-notebook deliverable requirement and preserve the ≥ 0.85 out-of-sample R² target.
