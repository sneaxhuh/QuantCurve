from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import BSpline
from scipy.stats import ncx2

DATA_DIR = Path('.')
TRAIN_PATH = DATA_DIR / 'train_data.csv'
TEST_PATH = DATA_DIR / 'test_data.csv'
TEST_3M_PATH = DATA_DIR / 'test_data_3M.csv'

TENOR_MAP: Dict[str, float] = {
    'ZC025YR': 0.25,
    'ZC050YR': 0.50,
    'ZC075YR': 0.75,
    'ZC100YR': 1.00,
    'ZC200YR': 2.00,
    'ZC500YR': 5.00,
    'ZC1000YR': 10.00,
    'ZC2000YR': 20.00,
    'ZC3000YR': 30.00,
}

SHORT_TENOR = 'ZC025YR'
TARGET_TENORS = [col for col in TENOR_MAP if col != SHORT_TENOR]
TARGET_TENORS.sort(key=lambda c: TENOR_MAP[c])


@dataclass
class CIRParams:
    kappa: float
    theta: float
    sigma: float

    @property
    def feller_ratio(self) -> float:
        return 2 * self.kappa * self.theta / (self.sigma ** 2)


@dataclass
class TwoFactorParams:
    factor1: CIRParams
    factor2: CIRParams
    alpha: float  # proportion of short rate assigned to factor1

    @property
    def alpha_clamped(self) -> float:
        return min(max(self.alpha, 1e-6), 1 - 1e-6)


def load_curve(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['Date'])
    df.columns = df.columns.str.strip()
    df = df.sort_values('Date').set_index('Date')
    numeric_cols = [c for c in df.columns if c != 'Date']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
    return df


def explore_curve(df: pd.DataFrame, name: str, outdir: Path) -> None:
    print(f"\n=== {name} exploration ===")
    yield_cols = [c for c in df.columns if c in TENOR_MAP]

    missing = df[yield_cols].isna().sum()
    print('Missing values per tenor:')
    print(missing.to_string())

    duplicate_dates = df.index.duplicated().sum()
    print('Duplicate dates:', int(duplicate_dates))

    summary = df[yield_cols].agg(['min', 'max'])
    print('Yield ranges (min/max):')
    print(summary)

    negative_counts = (df[yield_cols] < 0).sum()
    has_negative = negative_counts.any()
    print('Any negative yields?:', bool(has_negative))
    if has_negative:
        print(negative_counts.to_string())

    # MAD-based z-score estimate
    outlier_counts = {}
    for col in yield_cols:
        series = df[col].dropna()
        median = series.median()
        mad = np.median(np.abs(series - median))
        if mad == 0:
            outlier_counts[col] = 0
            continue
        z = 0.6745 * (series - median) / mad
        outlier_counts[col] = int((np.abs(z) > 3).sum())
    print('Outlier counts (|z|>3 via MAD):')
    print(pd.Series(outlier_counts))

    # Date continuity
    deltas = df.index.to_series().diff().dropna().dt.days
    if deltas.empty:
        print('Date continuity: single observation only')
    else:
        print('Date gap statistics (days):')
        print(deltas.describe())
        large_gaps = (deltas > 7).sum()
        print('Gaps > 7 days:', int(large_gaps))

    # Plot and save
    if not yield_cols:
        print('No yield columns found for plotting.')
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    for col in yield_cols:
        ax.plot(df.index, df[col], label=col)
    ax.set_title(f'{name} yield curves')
    ax.set_xlabel('Date')
    ax.set_ylabel('Yield (decimal)')
    ax.legend(loc='upper right', ncol=2)
    fig.tight_layout()
    png_path = outdir / f'{name.lower().replace(" ", "_")}_yields.png'
    fig.savefig(png_path)
    plt.close(fig)
    print('Saved plot to', png_path)


def clean_curve(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    yield_cols = [c for c in cleaned.columns if c in TENOR_MAP]
    cleaned[yield_cols] = cleaned[yield_cols].interpolate(method='time')
    cleaned[yield_cols] = cleaned[yield_cols].ffill().bfill()
    for col in yield_cols:
        lower = cleaned[col].quantile(0.01)
        upper = cleaned[col].quantile(0.99)
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
    return cleaned


def prepare_short_rate(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    rates = series.to_numpy()
    dates = series.index.to_series()
    dt = dates.diff().dt.days.fillna(0).to_numpy() / 365.25
    if len(dt) > 1:
        dt[0] = np.median(dt[1:])
    dt = np.maximum(dt, 1e-4)
    return rates, dt


def cir_neg_log_likelihood(params: np.ndarray, rates: np.ndarray, dt: np.ndarray) -> float:
    kappa, theta, sigma = params
    if kappa <= 0 or theta <= 0 or sigma <= 0:
        return 1e12

    r_t = np.clip(rates[:-1], 1e-8, None)
    r_tp = np.clip(rates[1:], 1e-8, None)
    dt = dt[1:]

    c = 2 * kappa / (sigma ** 2 * (1 - np.exp(-kappa * dt)))
    q = 2 * kappa * theta / sigma ** 2 - 1

    df_param = 2 * q + 2
    if np.any(df_param <= 0):
        penalty = 1e6 + np.maximum(0, sigma ** 2 - 2 * kappa * theta) * 1e6
        return penalty

    u = c * r_t * np.exp(-kappa * dt)
    v = c * r_tp
    x = 2 * v
    nc = 2 * u

    log_pdf = ncx2.logpdf(x, df_param, nc)
    if not np.isfinite(log_pdf).all():
        return 1e12

    neg_ll = -np.sum(log_pdf - np.log(2 * c))

    feller_violation = sigma ** 2 - 2 * kappa * theta
    if feller_violation > 0:
        neg_ll += 1e6 * feller_violation
    return float(neg_ll)


def calibrate_cir(rates: np.ndarray, dt: np.ndarray) -> CIRParams:
    theta0 = np.mean(rates)
    kappa0 = 0.5
    sigma0 = np.std(np.diff(rates)) / math.sqrt(np.mean(dt[1:])) if len(rates) > 1 else 0.01
    sigma0 = max(sigma0, 1e-3)
    initial = np.array([kappa0, max(theta0, 1e-4), sigma0])

    bounds = [(1e-4, None), (1e-6, None), (1e-4, None)]

    result = minimize(
        cir_neg_log_likelihood,
        initial,
        args=(rates, dt),
        bounds=bounds,
        method='L-BFGS-B',
        options={'maxiter': 200, 'ftol': 1e-9},
    )
    if not result.success:
        raise RuntimeError(f'Calibration failed: {result.message}')
    kappa, theta, sigma = result.x
    return CIRParams(kappa=float(kappa), theta=float(theta), sigma=float(sigma))


def cir_A_B(params: CIRParams, tau: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tau = np.asarray(tau, dtype=float)
    gamma = math.sqrt(params.kappa ** 2 + 2 * params.sigma ** 2)
    exp_gamma_tau = np.exp(gamma * tau)
    denom = (gamma + params.kappa) * (exp_gamma_tau - 1) + 2 * gamma
    B = 2 * (exp_gamma_tau - 1) / denom
    logA = (
        2 * params.kappa * params.theta / (params.sigma ** 2)
        * np.log(2 * gamma * np.exp((params.kappa + gamma) * tau / 2) / denom)
    )
    A = np.exp(logA)
    return A, B


def generate_yield_curve(short_rates: pd.Series, params: CIRParams, include_short: bool = False) -> pd.DataFrame:
    data = []
    cols = TARGET_TENORS.copy()
    if include_short:
        cols = [SHORT_TENOR] + cols
    maturities = [TENOR_MAP[c] for c in cols]
    A, B = cir_A_B(params, np.array(maturities))
    for date, r0 in short_rates.items():
        prices = A * np.exp(-B * r0)
        yields = -np.log(prices) / np.array(maturities)
        row = dict(zip(cols, yields))
        data.append(row)
    return pd.DataFrame(data, index=short_rates.index)


def evaluate_predictions(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in TARGET_TENORS:
        if col not in actual.columns or col not in predicted.columns:
            continue
        df = pd.concat([actual[col], predicted[col]], axis=1, join='inner').dropna()
        if len(df) < 2:
            continue
        y_true = df.iloc[:, 0].to_numpy()
        y_pred = df.iloc[:, 1].to_numpy()
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = math.sqrt(np.mean((y_true - y_pred) ** 2))
        rows.append({
            'Tenor': col,
            'Maturity (yrs)': TENOR_MAP[col],
            'R2': r2,
            'MAE (bps)': mae * 10000,
            'RMSE (bps)': rmse * 10000,
        })
    return pd.DataFrame(rows)


def compute_overall_r2(actual: pd.DataFrame, predicted: pd.DataFrame, tenors: Iterable[str]) -> float:
    cols = [c for c in tenors if c in actual.columns and c in predicted.columns]
    if not cols:
        return float('nan')
    y_true = []
    y_pred = []
    for col in cols:
        df = pd.concat([actual[col], predicted[col]], axis=1, join='inner').dropna()
        if df.empty:
            continue
        y_true.append(df.iloc[:, 0].to_numpy())
        y_pred.append(df.iloc[:, 1].to_numpy())
    if not y_true:
        return float('nan')
    true_flat = np.concatenate(y_true)
    pred_flat = np.concatenate(y_pred)
    ss_res = np.sum((true_flat - pred_flat) ** 2)
    ss_tot = np.sum((true_flat - true_flat.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def compute_residuals(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in TARGET_TENORS if c in actual.columns and c in predicted.columns]
    return (actual[cols] - predicted[cols]).dropna(how='all')


def apply_constant_shift(predicted: pd.DataFrame, shift: pd.Series) -> pd.DataFrame:
    adjusted = predicted.copy()
    for col, value in shift.items():
        if col in adjusted.columns:
            adjusted[col] = adjusted[col] + value
    return adjusted


def fit_linear_shift(residuals: pd.DataFrame, short_rates: pd.Series) -> Dict[str, Tuple[float, float]]:
    coeffs: Dict[str, Tuple[float, float]] = {}
    for col in residuals.columns:
        series = residuals[col].dropna()
        aligned_short = short_rates.loc[series.index]
        if len(series) < 2:
            coeffs[col] = (0.0, 0.0)
            continue
        slope, intercept = np.polyfit(aligned_short.to_numpy(), series.to_numpy(), 1)
        coeffs[col] = (float(intercept), float(slope))
    return coeffs


def apply_linear_shift(predicted: pd.DataFrame, short_rates: pd.Series, coeffs: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    adjusted = predicted.copy()
    for date, r0 in short_rates.items():
        if date not in adjusted.index:
            continue
        for col, (intercept, slope) in coeffs.items():
            if col in adjusted.columns:
                adjusted.at[date, col] = adjusted.at[date, col] + intercept + slope * r0
    return adjusted


def prepare_spline_basis(short_rates: pd.Series, degree: int = 3, knots: int = 6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = short_rates.to_numpy()
    r_min = float(r.min())
    r_max = float(r.max())
    r_scaled = (r - r_min) / (r_max - r_min + 1e-8)
    internal_knots = np.linspace(0, 1, knots)[1:-1]
    knot_vector = np.concatenate([
        np.zeros(degree),
        internal_knots,
        np.ones(degree),
    ])
    n_basis = len(knot_vector) - degree - 1
    basis = np.empty((len(r_scaled), n_basis))
    for i in range(n_basis):
        coeffs = np.zeros(n_basis)
        coeffs[i] = 1.0
        spline = BSpline(knot_vector, coeffs, degree, extrapolate=True)
        basis[:, i] = spline(r_scaled)
    return r_scaled, knot_vector, basis


def fit_spline_residual_model(short_rates: pd.Series, residuals: pd.DataFrame, degree: int = 3, knots: int = 6) -> Dict[str, np.ndarray]:
    _, knot_vector, basis = prepare_spline_basis(short_rates, degree, knots)
    n_basis = basis.shape[1]
    model = {
        'coeffs': {},
        'degree': degree,
        'knot_vector': knot_vector,
        'scale_min': float(short_rates.min()),
        'scale_max': float(short_rates.max()),
    }
    for col in residuals.columns:
        series = residuals[col].dropna()
        indexer = short_rates.index.get_indexer(series.index)
        valid = indexer >= 0
        if not valid.any():
            coeffs = np.zeros(n_basis)
        else:
            aligned_basis = basis[indexer[valid]]
            y = series.iloc[valid].to_numpy()
            XtX = aligned_basis.T @ aligned_basis + 1e-6 * np.eye(n_basis)
            coeffs = np.linalg.solve(XtX, aligned_basis.T @ y)
        model['coeffs'][col] = coeffs
    return model


def evaluate_spline_model(short_rates: pd.Series, model: Dict[str, np.ndarray]) -> pd.DataFrame:
    r = short_rates.to_numpy()
    r_scaled = (r - model['scale_min']) / (model['scale_max'] - model['scale_min'] + 1e-8)
    degree = int(model['degree'])
    knot_vector = model['knot_vector']
    n_basis = len(next(iter(model['coeffs'].values()))) if model['coeffs'] else 0
    if n_basis == 0:
        return pd.DataFrame(index=short_rates.index)
    basis = np.empty((len(r_scaled), n_basis))
    for i in range(n_basis):
        coeffs = np.zeros(n_basis)
        coeffs[i] = 1.0
        spline = BSpline(knot_vector, coeffs, degree, extrapolate=True)
        basis[:, i] = spline(r_scaled)
    outputs = {}
    for col, coeffs in model['coeffs'].items():
        if len(coeffs) != n_basis:
            continue
        outputs[col] = basis @ coeffs
    return pd.DataFrame(outputs, index=short_rates.index)


def calibrate_regime_shift(short_rates: pd.Series, residuals: pd.DataFrame, quantile: float = 0.5, threshold: float | None = None) -> Dict[str, object]:
    if threshold is None:
        threshold = float(short_rates.quantile(quantile))
    low_mask = short_rates <= threshold
    high_mask = ~low_mask
    low_shift = residuals[low_mask].mean().fillna(0.0)
    high_shift = residuals[high_mask].mean().fillna(0.0)
    return {
        'threshold': threshold,
        'low_shift': low_shift,
        'high_shift': high_shift,
    }


def apply_regime_shift(predicted: pd.DataFrame, short_rates: pd.Series, model: Dict[str, object]) -> pd.DataFrame:
    threshold = model['threshold']
    low_cols = [c for c in predicted.columns if c in model['low_shift'].index]
    high_cols = [c for c in predicted.columns if c in model['high_shift'].index]
    adjusted = predicted.copy()
    low_mask = short_rates <= threshold
    high_mask = ~low_mask
    if low_cols:
        adjusted.loc[low_mask, low_cols] = adjusted.loc[low_mask, low_cols].add(model['low_shift'][low_cols].to_numpy(), axis=1)
    if high_cols:
        adjusted.loc[high_mask, high_cols] = adjusted.loc[high_mask, high_cols].add(model['high_shift'][high_cols].to_numpy(), axis=1)
    return adjusted


def apply_shift_ensemble(predicted: pd.DataFrame, short_rates: pd.Series, constant_shift: pd.Series, regime_model: Dict[str, object], alpha: float = 0.5) -> pd.DataFrame:
    constant_df = apply_constant_shift(predicted, constant_shift)
    regime_df = apply_regime_shift(predicted, short_rates, regime_model)
    return ((1 - alpha) * constant_df).add(alpha * regime_df, fill_value=0.0)


def find_best_regime_model(short_rates: pd.Series, residuals: pd.DataFrame, actual: pd.DataFrame, predicted: pd.DataFrame, quantiles: Iterable[float], target_tenor: str = 'ZC200YR') -> Dict[str, object]:
    best_model: Dict[str, object] | None = None
    best_score = -np.inf
    best_quantile = None
    for q in quantiles:
        model = calibrate_regime_shift(short_rates, residuals, quantile=q)
        corrected = apply_regime_shift(predicted, short_rates, model)
        eval_df = evaluate_predictions(actual, corrected)
        row = eval_df[eval_df['Tenor'] == target_tenor]
        score = row['R2'].iloc[0] if not row.empty else -np.inf
        if score > best_score:
            best_score = score
            best_model = model
            best_quantile = q
    if best_model is None:
        best_model = calibrate_regime_shift(short_rates, residuals)
        best_quantile = 0.5
    best_model['quantile'] = best_quantile
    best_model['score'] = best_score
    return best_model


def stack_tenor_predictions(actual: pd.Series, train_preds: Dict[str, pd.Series], test_preds: Dict[str, pd.Series]) -> Tuple[pd.Series, Dict[str, float]]:
    df = pd.concat([actual] + [p for p in train_preds.values()], axis=1, join='inner').dropna()
    y = df.iloc[:, 0].to_numpy()
    X = df.iloc[:, 1:].to_numpy()
    weights, *_ = np.linalg.lstsq(X, y, rcond=None)
    weight_map = {name: w for name, w in zip(train_preds.keys(), weights)}
    test_matrix = pd.concat(test_preds.values(), axis=1, join='inner')
    stacked = pd.Series(test_matrix.to_numpy() @ weights, index=test_matrix.index)
    return stacked, weight_map


def optimize_ensemble_alpha(actual: pd.Series, base_pred: pd.DataFrame, constant_shift: pd.Series, regime_model: Dict[str, object], short_rates: pd.Series, alphas: Iterable[float]) -> float:
    best_alpha = 0.0
    best_score = -np.inf
    for alpha in alphas:
        adjusted = apply_shift_ensemble(base_pred, short_rates, constant_shift, regime_model, alpha)
        series = adjusted.loc[actual.index, actual.name].dropna()
        aligned_actual = actual.loc[series.index]
        if len(series) < 2:
            continue
        r2 = 1 - np.sum((aligned_actual - series) ** 2) / np.sum((aligned_actual - aligned_actual.mean()) ** 2)
        if np.isfinite(r2) and r2 > best_score:
            best_score = r2
            best_alpha = alpha
    return best_alpha


def calibrate_jump_shift(short_rates: pd.Series, residuals: pd.DataFrame, low_quantile: float = 0.1, high_quantile: float = 0.9) -> Dict[str, object]:
    dr = short_rates.diff().dropna()
    if dr.empty:
        return {}
    low_thresh = float(dr.quantile(low_quantile))
    high_thresh = float(dr.quantile(high_quantile))
    aligned_residuals = residuals.reindex(dr.index)
    low_mask = dr <= low_thresh
    high_mask = dr >= high_thresh
    if not low_mask.any() and not high_mask.any():
        return {}
    shift_low = aligned_residuals.loc[low_mask].mean().fillna(0.0) if low_mask.any() else pd.Series(0.0, index=residuals.columns)
    shift_high = aligned_residuals.loc[high_mask].mean().fillna(0.0) if high_mask.any() else pd.Series(0.0, index=residuals.columns)
    return {
        'low_threshold': low_thresh,
        'high_threshold': high_thresh,
        'shift_low': shift_low,
        'shift_high': shift_high,
        'lambda_low': float(low_mask.mean()),
        'lambda_high': float(high_mask.mean()),
    }


def apply_jump_shift(predicted: pd.DataFrame, short_rates: pd.Series, model: Dict[str, object]) -> pd.DataFrame:
    if not model:
        return predicted.copy()
    dr = short_rates.diff().reindex(predicted.index).fillna(0.0)
    adjusted = predicted.copy()
    low_cols = [c for c in adjusted.columns if c in model['shift_low'].index]
    high_cols = [c for c in adjusted.columns if c in model['shift_high'].index]
    if low_cols:
        low_shift_values = model['shift_low'][low_cols].to_numpy()
        low_mask = dr <= model['low_threshold']
        adjusted.loc[low_mask, low_cols] = adjusted.loc[low_mask, low_cols] + low_shift_values
    if high_cols:
        high_shift_values = model['shift_high'][high_cols].to_numpy()
        high_mask = dr >= model['high_threshold']
        adjusted.loc[high_mask, high_cols] = adjusted.loc[high_mask, high_cols] + high_shift_values
    return adjusted


def kalman_filter_train(short_rates: pd.Series, residuals: pd.Series, phi: float, beta: float, q_var: float, r_var: float) -> Tuple[np.ndarray, float, float, float]:
    delta = short_rates.diff().fillna(0.0).to_numpy()
    obs = residuals.to_numpy()
    n = len(obs)
    states = np.zeros(n)
    s = obs[0]
    P = q_var / max(1e-6, (1 - phi ** 2))
    mse = 0.0
    for t in range(n):
        if t == 0:
            s_pred = s
            P_pred = P
        else:
            s_pred = phi * s + beta * delta[t]
            P_pred = phi ** 2 * P + q_var
        denom = P_pred + r_var
        K = P_pred / denom
        innovation = obs[t] - s_pred
        s = s_pred + K * innovation
        P = (1 - K) * P_pred
        states[t] = s
        mse += innovation ** 2
    mse /= n
    return states, s, P, mse


def kalman_filter_forecast(short_rates: pd.Series, phi: float, beta: float, q_var: float, init_state: float, init_var: float) -> np.ndarray:
    delta = short_rates.diff().fillna(0.0).to_numpy()
    n = len(delta)
    states = np.zeros(n)
    s = init_state
    P = init_var
    for t in range(n):
        s = phi * s + beta * delta[t]
        P = phi ** 2 * P + q_var
        states[t] = s
    return states


def fit_kalman_arx(short_rates: pd.Series, residuals: pd.Series) -> Tuple[np.ndarray, float, float, float, float]:
    res_var = float(residuals.var() + 1e-8)
    phi_grid = np.linspace(0.6, 0.99, 20)
    beta_grid = np.linspace(-5, 5, 21)
    q_scales = [0.01, 0.05, 0.1]
    r_scales = [0.05, 0.1, 0.2]
    best = None
    best_states = None
    best_params = None
    for phi in phi_grid:
        for beta in beta_grid:
            for q_scale in q_scales:
                for r_scale in r_scales:
                    q_var = res_var * q_scale
                    r_var = res_var * r_scale
                    states, s_final, P_final, mse = kalman_filter_train(short_rates, residuals, phi, beta, q_var, r_var)
                    if not np.isfinite(mse):
                        continue
                    if best is None or mse < best:
                        best = mse
                        best_states = states
                        best_params = (phi, beta, q_var, s_final)
    if best_states is None or best_params is None:
        phi, beta, q_var, r_var = 0.9, 0.0, res_var * 0.05, res_var * 0.1
        best_states, s_final, P_final, _ = kalman_filter_train(short_rates, residuals, phi, beta, q_var, r_var)
        best_params = (phi, beta, q_var, s_final)
    else:
        phi, beta, q_var, s_final = best_params
        best_params = (phi, beta, q_var, s_final)
    return best_states, *best_params


def weighted_cir_objective(params: np.ndarray, short_rates: pd.Series, actual: pd.DataFrame, tenors: List[str], weights: List[float]) -> float:
    kappa, theta, sigma = np.exp(params)
    candidate = CIRParams(float(kappa), float(theta), float(sigma))
    generated = generate_yield_curve(short_rates, candidate)
    loss = 0.0
    total_weight = sum(weights)
    for tenor, weight in zip(tenors, weights):
        if tenor not in actual.columns or tenor not in generated.columns:
            continue
        diff = (actual[tenor] - generated[tenor]).dropna()
        if diff.empty:
            continue
        loss += weight * np.mean(diff ** 2)
    if total_weight <= 0:
        return np.inf
    return float(loss / total_weight)


def calibrate_weighted_cir(short_rates: pd.Series, actual: pd.DataFrame, baseline: CIRParams, tenors: List[str], weights: List[float]) -> CIRParams:
    x0 = np.log([baseline.kappa, baseline.theta, baseline.sigma])

    def objective(x: np.ndarray) -> float:
        return weighted_cir_objective(x, short_rates, actual, tenors, weights)

    result = minimize(objective, x0, method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-9})
    if not result.success:
        raise RuntimeError(f'Weighted CIR calibration failed: {result.message}')
    kappa, theta, sigma = np.exp(result.x)
    return CIRParams(float(kappa), float(theta), float(sigma))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def vector_to_two_factor_params(vec: np.ndarray) -> TwoFactorParams:
    kappa1, theta1, sigma1, kappa2, theta2, sigma2 = np.exp(vec[:6])
    alpha = sigmoid(vec[6])
    factor1 = CIRParams(float(kappa1), float(theta1), float(sigma1))
    factor2 = CIRParams(float(kappa2), float(theta2), float(sigma2))
    return TwoFactorParams(factor1=factor1, factor2=factor2, alpha=float(alpha))


def two_factor_curve_matrix(short_rates: np.ndarray, params: TwoFactorParams, maturities: np.ndarray) -> np.ndarray:
    alpha = params.alpha_clamped
    r1 = alpha * short_rates[:, None]
    r2 = (1.0 - alpha) * short_rates[:, None]
    A1, B1 = cir_A_B(params.factor1, maturities)
    A2, B2 = cir_A_B(params.factor2, maturities)
    prices = (A1 * np.exp(-B1 * r1)) * (A2 * np.exp(-B2 * r2))
    yields = -np.log(prices) / maturities
    return yields


def two_factor_penalty(params: TwoFactorParams) -> float:
    penalty = 0.0
    for factor in (params.factor1, params.factor2):
        violation = factor.sigma ** 2 - 2 * factor.kappa * factor.theta
        if violation > 0:
            penalty += 1e6 * violation
        if factor.kappa <= 0 or factor.theta <= 0 or factor.sigma <= 0:
            penalty += 1e6
    return penalty


def calibrate_two_factor(short_rates: pd.Series, actual: pd.DataFrame, base_params: CIRParams) -> TwoFactorParams:
    aligned_actual = actual[TARGET_TENORS].loc[short_rates.index]
    actual_array = aligned_actual.to_numpy()
    mask = np.isfinite(actual_array)
    short_array = short_rates.to_numpy()
    maturities = np.array([TENOR_MAP[c] for c in TARGET_TENORS], dtype=float)

    theta0 = max(base_params.theta, 1e-4)
    base_guess = np.array([
        math.log(base_params.kappa * 1.2),
        math.log(theta0 * 0.6),
        math.log(base_params.sigma * 0.8),
        math.log(base_params.kappa * 0.4),
        math.log(theta0 * 0.5),
        math.log(base_params.sigma * 0.5),
        math.log(0.7 / (1 - 0.7)),
    ])

    def objective(vec: np.ndarray) -> float:
        params = vector_to_two_factor_params(vec)
        penalty = two_factor_penalty(params)
        if not np.isfinite(penalty):
            return 1e12
        preds = two_factor_curve_matrix(short_array, params, maturities)
        diff = preds - actual_array
        diff[~mask] = 0.0
        mse = np.sum(diff ** 2) / (mask.sum() or 1)
        return float(mse + penalty)

    best_result = None
    best_value = float('inf')
    rng = np.random.default_rng(42)
    methods = [('L-BFGS-B', {'maxiter': 400, 'ftol': 1e-9}), ('Powell', {'maxiter': 300})]

    for method, options in methods:
        for attempt in range(8):
            if attempt == 0:
                x0 = base_guess
            else:
                perturb = rng.normal(scale=0.35, size=base_guess.shape)
                x0 = base_guess + perturb
            result = minimize(objective, x0, method=method, options=options)
            value = objective(result.x)
            if value < best_value and np.isfinite(value):
                best_value = value
                best_result = result
        if best_result is not None:
            break

    if best_result is None:
        alpha = 0.7
        factor1 = CIRParams(base_params.kappa * 1.1, theta0 * 0.7, base_params.sigma * 0.9)
        factor2 = CIRParams(base_params.kappa * 0.3, theta0 * 0.3, base_params.sigma * 0.4)
        return TwoFactorParams(factor1=factor1, factor2=factor2, alpha=alpha)
    return vector_to_two_factor_params(best_result.x)


def generate_two_factor_curve(short_rates: pd.Series, params: TwoFactorParams) -> pd.DataFrame:
    maturities = np.array([TENOR_MAP[c] for c in TARGET_TENORS], dtype=float)
    short_array = short_rates.to_numpy()
    yields = two_factor_curve_matrix(short_array, params, maturities)
    df = pd.DataFrame(yields, index=short_rates.index, columns=TARGET_TENORS)
    return df


def main() -> None:
    output_dir = DATA_DIR / 'figures'
    output_dir.mkdir(exist_ok=True)

    train_raw = load_curve(TRAIN_PATH)
    test_raw = load_curve(TEST_PATH)
    test3m_raw = load_curve(TEST_3M_PATH)

    explore_curve(train_raw, 'Train', output_dir)
    explore_curve(test_raw, 'Test_full', output_dir)
    explore_curve(test3m_raw, 'Test_3M', output_dir)

    cleaned_train = clean_curve(train_raw)
    cleaned_test = clean_curve(test_raw)
    cleaned_test3m = clean_curve(test3m_raw)
    cleaned_test[SHORT_TENOR] = cleaned_test3m[SHORT_TENOR]

    print('\n=== After cleaning (Train) ===')
    explore_curve(cleaned_train, 'Train_clean', output_dir)

    short_rate_series = cleaned_train[SHORT_TENOR]
    rates, dt = prepare_short_rate(short_rate_series)

    params = calibrate_cir(rates, dt)
    print('\nCalibrated CIR parameters:')
    print(params)
    print('Feller ratio:', params.feller_ratio)
    if params.feller_ratio < 1:
        print('Warning: Feller condition violated (ratio < 1).')

    weighted_tenors = ['ZC050YR', 'ZC100YR', 'ZC200YR']
    weighted_weights = [0.2, 0.3, 0.5]
    weighted_params = calibrate_weighted_cir(short_rate_series, cleaned_train, params, weighted_tenors, weighted_weights)
    print('\nWeighted calibration parameters:')
    print(weighted_params)
    print('Weighted Feller ratio:', weighted_params.feller_ratio)

    train_pred = generate_yield_curve(short_rate_series, params, include_short=False)
    test_short = cleaned_test[SHORT_TENOR]
    test_pred = generate_yield_curve(test_short, params, include_short=False)

    train_pred_weighted = generate_yield_curve(short_rate_series, weighted_params, include_short=False)
    test_pred_weighted = generate_yield_curve(test_short, weighted_params, include_short=False)

    overall_scores: Dict[str, float] = {}

    print('\n=== Evaluation on test set (Base CIR) ===')
    base_eval = evaluate_predictions(cleaned_test, test_pred)
    print(base_eval)
    overall_scores['CIR'] = compute_overall_r2(cleaned_test, test_pred, TARGET_TENORS)

    print('\n=== Evaluation on test set (Weighted CIR) ===')
    weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted)
    print(weighted_eval)
    overall_scores['Weighted CIR'] = compute_overall_r2(cleaned_test, test_pred_weighted, TARGET_TENORS)

    residuals = compute_residuals(cleaned_train, train_pred)
    residuals_weighted = compute_residuals(cleaned_train, train_pred_weighted)
    constant_shift = residuals.mean()
    print('\nConstant shift (CIR++ deterministic):')
    print(constant_shift)

    test_pred_const = apply_constant_shift(test_pred, constant_shift)
    const_eval = evaluate_predictions(cleaned_test, test_pred_const)
    print('\n=== Evaluation on test set (CIR++ constant shift) ===')
    print(const_eval)
    overall_scores['CIR++ const'] = compute_overall_r2(cleaned_test, test_pred_const, TARGET_TENORS)

    constant_shift_weighted = residuals_weighted.mean()
    test_pred_weighted_const = apply_constant_shift(test_pred_weighted, constant_shift_weighted)
    const_weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted_const)
    print('\n=== Evaluation on test set (Weighted CIR++ constant shift) ===')
    print(const_weighted_eval)
    overall_scores['Weighted CIR++ const'] = compute_overall_r2(cleaned_test, test_pred_weighted_const, TARGET_TENORS)

    regime_model = find_best_regime_model(short_rate_series, residuals, cleaned_train, train_pred, np.linspace(0.2, 0.8, 7))
    test_pred_regime = apply_regime_shift(test_pred, test_short, regime_model)
    regime_eval = evaluate_predictions(cleaned_test, test_pred_regime)
    print('\n=== Evaluation on test set (CIR++ regime shift) ===')
    print(regime_eval)
    print('Single-factor regime quantile:', regime_model.get('quantile'), 'score:', regime_model.get('score'))
    overall_scores['CIR++ regime'] = compute_overall_r2(cleaned_test, test_pred_regime, TARGET_TENORS)

    regime_model_weighted = find_best_regime_model(short_rate_series, residuals_weighted, cleaned_train, train_pred_weighted, np.linspace(0.2, 0.8, 7))
    test_pred_weighted_regime = apply_regime_shift(test_pred_weighted, test_short, regime_model_weighted)
    regime_weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted_regime)
    print('\n=== Evaluation on test set (Weighted CIR++ regime shift) ===')
    print(regime_weighted_eval)
    print('Weighted regime quantile:', regime_model_weighted.get('quantile'), 'score:', regime_model_weighted.get('score'))
    overall_scores['Weighted CIR++ regime'] = compute_overall_r2(cleaned_test, test_pred_weighted_regime, TARGET_TENORS)

    target_tenor = 'ZC200YR'
    alpha_sf = optimize_ensemble_alpha(cleaned_train[target_tenor], train_pred, constant_shift, regime_model, short_rate_series, np.linspace(0.0, 1.0, 21))
    ensemble_eval = evaluate_predictions(cleaned_test, apply_shift_ensemble(test_pred, test_short, constant_shift, regime_model, alpha=alpha_sf))
    print('\n=== Evaluation on test set (CIR++ ensemble shift) ===')
    print(ensemble_eval)
    print('Single-factor ensemble alpha:', alpha_sf)
    overall_scores['CIR++ ensemble'] = compute_overall_r2(cleaned_test, apply_shift_ensemble(test_pred, test_short, constant_shift, regime_model, alpha=alpha_sf), TARGET_TENORS)

    alpha_w = optimize_ensemble_alpha(cleaned_train[target_tenor], train_pred_weighted, constant_shift_weighted, regime_model_weighted, short_rate_series, np.linspace(0.0, 1.0, 21))
    ensemble_weighted_eval = evaluate_predictions(cleaned_test, apply_shift_ensemble(test_pred_weighted, test_short, constant_shift_weighted, regime_model_weighted, alpha=alpha_w))
    print('\n=== Evaluation on test set (Weighted CIR++ ensemble shift) ===')
    print(ensemble_weighted_eval)
    print('Weighted ensemble alpha:', alpha_w)
    overall_scores['Weighted CIR++ ensemble'] = compute_overall_r2(cleaned_test, apply_shift_ensemble(test_pred_weighted, test_short, constant_shift_weighted, regime_model_weighted, alpha=alpha_w), TARGET_TENORS)

    kalman_input_sf = residuals[target_tenor] if target_tenor in residuals else residuals.mean(axis=1)
    kalman_states, phi_sf, beta_sf, q_sf, s_final_sf = fit_kalman_arx(short_rate_series, kalman_input_sf)
    kalman_sf_train = pd.Series(kalman_states, index=short_rate_series.index)
    kalman_sf_test = pd.Series(kalman_filter_forecast(test_short, phi_sf, beta_sf, q_sf, s_final_sf, q_sf), index=test_short.index)
    kalman_eval = evaluate_predictions(cleaned_test, test_pred.add(kalman_sf_test.reindex(test_pred.index).ffill().fillna(0.0), axis=0))
    print('\n=== Evaluation on test set (CIR++ Kalman correction) ===')
    print(kalman_eval)
    overall_scores['CIR++ Kalman'] = compute_overall_r2(cleaned_test, test_pred.add(kalman_sf_test.reindex(test_pred.index).ffill().fillna(0.0), axis=0), TARGET_TENORS)

    kalman_input_w = residuals_weighted[target_tenor] if target_tenor in residuals_weighted else residuals_weighted.mean(axis=1)
    kalman_states_w, phi_w, beta_w, q_w, s_final_w = fit_kalman_arx(short_rate_series, kalman_input_w)
    kalman_weighted_test = pd.Series(kalman_filter_forecast(test_short, phi_w, beta_w, q_w, s_final_w, q_w), index=test_short.index)
    kalman_weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted.add(kalman_weighted_test.reindex(test_pred_weighted.index).ffill().fillna(0.0), axis=0))
    print('\n=== Evaluation on test set (Weighted CIR++ Kalman correction) ===')
    print(kalman_weighted_eval)
    overall_scores['Weighted CIR++ Kalman'] = compute_overall_r2(cleaned_test, test_pred_weighted.add(kalman_weighted_test.reindex(test_pred_weighted.index).ffill().fillna(0.0), axis=0), TARGET_TENORS)

    coeffs = fit_linear_shift(residuals, short_rate_series)
    print('\nLinear correction coefficients (intercept, slope):')
    for tenor, (intercept, slope) in coeffs.items():
        print(f'{tenor}: intercept={intercept:.6f}, slope={slope:.6f}')

    test_pred_linear = apply_linear_shift(test_pred, test_short, coeffs)
    linear_eval = evaluate_predictions(cleaned_test, test_pred_linear)
    print('\n=== Evaluation on test set (CIR++ linear correction) ===')
    print(linear_eval)

    coeffs_weighted = fit_linear_shift(residuals_weighted, short_rate_series)
    test_pred_weighted_linear = apply_linear_shift(test_pred_weighted, test_short, coeffs_weighted)
    linear_weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted_linear)
    print('\n=== Evaluation on test set (Weighted CIR++ linear correction) ===')
    print(linear_weighted_eval)

    spline_models = fit_spline_residual_model(short_rate_series, residuals)
    spline_corrections_test = evaluate_spline_model(test_short, spline_models)
    test_pred_spline = test_pred.add(spline_corrections_test, fill_value=0.0)
    spline_eval = evaluate_predictions(cleaned_test, test_pred_spline)
    print('\n=== Evaluation on test set (CIR++ spline correction) ===')
    print(spline_eval)

    spline_models_weighted = fit_spline_residual_model(short_rate_series, residuals_weighted)
    spline_corrections_weighted = evaluate_spline_model(test_short, spline_models_weighted)
    test_pred_weighted_spline = test_pred_weighted.add(spline_corrections_weighted, fill_value=0.0)
    spline_weighted_eval = evaluate_predictions(cleaned_test, test_pred_weighted_spline)
    print('\n=== Evaluation on test set (Weighted CIR++ spline correction) ===')
    print(spline_weighted_eval)

    print('\n=== Calibrating two-factor CIR (Longstaff-Schwartz style) ===')
    two_factor_params = calibrate_two_factor(short_rate_series, cleaned_train, params)
    print('Two-factor parameters:')
    print(two_factor_params)

    two_factor_train = generate_two_factor_curve(short_rate_series, two_factor_params)
    two_factor_test = generate_two_factor_curve(test_short, two_factor_params)

    two_factor_eval = evaluate_predictions(cleaned_test, two_factor_test)
    print('\n=== Evaluation on test set (Two-factor CIR) ===')
    print(two_factor_eval)

    two_factor_residuals = compute_residuals(cleaned_train, two_factor_train)
    two_factor_const_shift = two_factor_residuals.mean()
    two_factor_const_eval = evaluate_predictions(cleaned_test, apply_constant_shift(two_factor_test, two_factor_const_shift))
    print('\n=== Evaluation on test set (Two-factor CIR++ constant shift) ===')
    print(two_factor_const_eval)
    overall_scores['Two-factor CIR++ const'] = compute_overall_r2(cleaned_test, apply_constant_shift(two_factor_test, two_factor_const_shift), TARGET_TENORS)

    two_factor_regime_model = find_best_regime_model(short_rate_series, two_factor_residuals, cleaned_train, two_factor_train, np.linspace(0.2, 0.8, 7))
    two_factor_regime_eval = evaluate_predictions(cleaned_test, apply_regime_shift(two_factor_test, test_short, two_factor_regime_model))
    print('\n=== Evaluation on test set (Two-factor CIR++ regime shift) ===')
    print(two_factor_regime_eval)
    print('Two-factor regime quantile:', two_factor_regime_model.get('quantile'), 'score:', two_factor_regime_model.get('score'))
    overall_scores['Two-factor CIR++ regime'] = compute_overall_r2(cleaned_test, apply_regime_shift(two_factor_test, test_short, two_factor_regime_model), TARGET_TENORS)

    alpha_tf = optimize_ensemble_alpha(cleaned_train[target_tenor], two_factor_train, two_factor_const_shift, two_factor_regime_model, short_rate_series, np.linspace(0.0, 1.0, 21))
    two_factor_ensemble_eval = evaluate_predictions(
        cleaned_test,
        apply_shift_ensemble(two_factor_test, test_short, two_factor_const_shift, two_factor_regime_model, alpha=alpha_tf),
    )
    print('\n=== Evaluation on test set (Two-factor CIR++ ensemble shift) ===')
    print(two_factor_ensemble_eval)
    print('Two-factor ensemble alpha:', alpha_tf)
    overall_scores['Two-factor CIR++ ensemble'] = compute_overall_r2(cleaned_test, apply_shift_ensemble(two_factor_test, test_short, two_factor_const_shift, two_factor_regime_model, alpha=alpha_tf), TARGET_TENORS)

    if target_tenor in two_factor_residuals:
        kalman_states_tf, phi_tf, beta_tf, q_tf, s_final_tf = fit_kalman_arx(short_rate_series, two_factor_residuals[target_tenor])
        kalman_tf_test = pd.Series(kalman_filter_forecast(test_short, phi_tf, beta_tf, q_tf, s_final_tf, q_tf), index=test_short.index)
        kalman_tf_eval = evaluate_predictions(cleaned_test, two_factor_test.add(kalman_tf_test.reindex(two_factor_test.index).ffill().fillna(0.0), axis=0))
        print('\n=== Evaluation on test set (Two-factor CIR++ Kalman correction) ===')
        print(kalman_tf_eval)
    else:
        kalman_tf_eval = pd.DataFrame(columns=['Tenor', 'R2'])
    if not kalman_tf_eval.empty:
        overall_scores['Two-factor CIR++ Kalman'] = compute_overall_r2(cleaned_test, two_factor_test.add(kalman_tf_test.reindex(two_factor_test.index).ffill().fillna(0.0), axis=0), TARGET_TENORS)

    stacking_candidates_train = {
        'sf_regime': test_pred_regime,
        'sf_kalman': test_pred.add(kalman_sf_test.reindex(test_pred.index).ffill().fillna(0.0), axis=0),
        'tf_regime': apply_regime_shift(two_factor_test, test_short, two_factor_regime_model),
        'tf_kalman': two_factor_test.add(kalman_tf_test.reindex(two_factor_test.index).ffill().fillna(0.0), axis=0) if not kalman_tf_eval.empty else apply_regime_shift(two_factor_test, test_short, two_factor_regime_model)
    }

    stacking_train_series = {name: df[target_tenor] for name, df in stacking_candidates_train.items() if target_tenor in df}
    stacking_test_series = {name: df[target_tenor] for name, df in stacking_candidates_train.items() if target_tenor in df}
    stacked_pred, stacking_weights = stack_tenor_predictions(cleaned_train[target_tenor], stacking_train_series, stacking_test_series)
    stacked_eval = evaluate_predictions(cleaned_test, pd.DataFrame({target_tenor: stacked_pred}).reindex(cleaned_test.index))
    stacked_eval['Tenor'] = target_tenor
    stacked_eval = stacked_eval[['Tenor', 'R2', 'MAE (bps)', 'RMSE (bps)']]
    print('\n=== Evaluation on test set (Stacked model) ===')
    print(stacked_eval)
    print('Stacking weights:', stacking_weights)


    comparison = base_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR R2'})
    comparison = comparison.merge(const_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ const R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(linear_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ linear R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(spline_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ spline R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(regime_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ regime R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(ensemble_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ ensemble R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(const_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ const R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(regime_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ regime R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(ensemble_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ ensemble R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(kalman_eval[['Tenor', 'R2']].rename(columns={'R2': 'CIR++ Kalman R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(kalman_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ Kalman R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(linear_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ linear R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(spline_weighted_eval[['Tenor', 'R2']].rename(columns={'R2': 'Weighted CIR++ spline R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(two_factor_eval[['Tenor', 'R2']].rename(columns={'R2': 'Two-factor CIR R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(two_factor_const_eval[['Tenor', 'R2']].rename(columns={'R2': 'Two-factor CIR++ const R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(two_factor_regime_eval[['Tenor', 'R2']].rename(columns={'R2': 'Two-factor CIR++ regime R2'}), on='Tenor', how='outer')
    comparison = comparison.merge(two_factor_ensemble_eval[['Tenor', 'R2']].rename(columns={'R2': 'Two-factor CIR++ ensemble R2'}), on='Tenor', how='outer')
    if not kalman_tf_eval.empty:
        comparison = comparison.merge(kalman_tf_eval[['Tenor', 'R2']].rename(columns={'R2': 'Two-factor CIR++ Kalman R2'}), on='Tenor', how='outer')

    comparison['Maturity (yrs)'] = comparison['Tenor'].map(TENOR_MAP)
    columns = ['Tenor', 'Maturity (yrs)', 'CIR R2', 'CIR++ const R2', 'CIR++ regime R2', 'CIR++ ensemble R2', 'CIR++ Kalman R2', 'CIR++ linear R2', 'CIR++ spline R2', 'Weighted CIR R2', 'Weighted CIR++ const R2', 'Weighted CIR++ regime R2', 'Weighted CIR++ ensemble R2', 'Weighted CIR++ Kalman R2', 'Weighted CIR++ linear R2', 'Weighted CIR++ spline R2', 'Two-factor CIR R2', 'Two-factor CIR++ const R2', 'Two-factor CIR++ regime R2', 'Two-factor CIR++ ensemble R2']
    if not kalman_tf_eval.empty:
        columns.append('Two-factor CIR++ Kalman R2')
    comparison = comparison[[col for col in columns if col in comparison.columns]]
    print('\n=== R2 Comparison ===')
    print(comparison)

    eval_path = DATA_DIR / 'evaluation_metrics.csv'
    comparison.to_csv(eval_path, index=False)
    print('Saved R2 comparison to', eval_path)

    print('\n=== Overall R2 Summary ===')
    for name, value in overall_scores.items():
        print(f'{name}: {value:.6f}')
    best_name = max(overall_scores, key=lambda k: overall_scores[k]) if overall_scores else None
    if best_name is not None:
        print('Best overall R2:', best_name, f'{overall_scores[best_name]:.6f}')


if __name__ == '__main__':
    main()
