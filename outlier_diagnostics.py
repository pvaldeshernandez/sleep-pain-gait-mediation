#!/usr/bin/env python3
"""
Outlier diagnostics for mediation models.

Supports all three analysis types:
  - twopart:  Sleep → Pain → Gait (two-part mediation)
  - standard: Pain → Cognition → Gait (standard OLS mediation)
  - serial:   Sleep → Pain → Cognition → Gait (serial mediation)

Produces four publication-quality figures and a text summary per model.

Usage:
  module load conda && conda activate spg
  python outlier_diagnostics.py --analysis twopart  --model 0
  python outlier_diagnostics.py --analysis standard --model 0
  python outlier_diagnostics.py --analysis serial   --model 0
  python outlier_diagnostics.py --analysis twopart  --model 0 --n-boot 100  # quick test
"""

import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths & imports from run_analyses.py
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_analyses import (
    load_and_prepare,
    COLUMN_CONFIG,
    logistic_coefs,
    standard_mediation,
    bca_ci,
    bca_pvalue,
)
from ie_core import design, fit_twopart, indirect_along, iqr_pair, ols_beta, scalar_stats
from ie_run import contrast_reference, pain_guard

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------
def resolve_model(analysis, model_index):
    """Resolve a model index into a config dict with variable names and labels.

    Returns dict with keys:
      analysis, model_index, var_cols (ordered list of column names),
      var_labels (ordered list of display labels), cov_cols,
      title_str, mediation_func, indirect_idx
    For serial: also m1_col, m2_col, etc.
    """
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]                       # default for non-cognition DV paths
    cov_cog_cols = [cfg['age'], cfg['sex'], cfg['education']] # used when DV is cognition (a-path / d-path)
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())

    if analysis == 'twopart':
        sleep_i = model_index // len(pain_vars)
        pain_j = model_index % len(pain_vars)
        x_label, x_col = sleep_vars[sleep_i]
        m_label, m_col = pain_vars[pain_j]
        return {
            'analysis': 'twopart',
            'model_index': model_index,
            'x_col': x_col, 'x_label': x_label,
            'm_col': m_col, 'm_label': m_label,
            'y_col': y_col, 'y_label': 'Gait Velocity (cm/s)',
            'cov_cols': cov_cols,                # all paths (no cognition involved → no education)
            'cov_cog_cols': None,
            'all_cov_cols': cov_cols,
            'var_cols': [x_col, m_col, y_col],
            'var_labels': [x_label, m_label, 'Gait Velocity (cm/s)'],
            'all_cols': sorted(set([x_col, m_col, y_col] + cov_cols)),
            'title_str': f'{x_label} \u2192 {m_label} \u2192 Gait Velocity',
            'pairs': [
                (x_col, m_col, f'a-path: {x_label} vs {m_label}'),
                (m_col, y_col, f'b-path: {m_label} vs Gait Velocity'),
                (x_col, y_col, f'Total: {x_label} vs Gait Velocity'),
            ],
            'bpath_cols': [x_col, m_col],  # predictors for Cook's D regression
            'bpath_title': f'Gait ~ {x_label} + {m_label} + Age + Sex',
        }

    elif analysis == 'standard':
        n_cog = len(cog_vars)
        pain_i = model_index // n_cog
        cog_j = model_index % n_cog
        x_label, x_col = pain_vars[pain_i]
        m_label, m_col = cog_vars[cog_j]
        return {
            'analysis': 'standard',
            'model_index': model_index,
            'x_col': x_col, 'x_label': x_label,
            'm_col': m_col, 'm_label': m_label,
            'y_col': y_col, 'y_label': 'Gait Velocity (cm/s)',
            'cov_cols': cov_cols,                # b-path: gait DV \u2192 age + sex
            'cov_cog_cols': cov_cog_cols,        # a-path: cognition DV \u2192 + education
            'all_cov_cols': sorted(set(cov_cols) | set(cov_cog_cols)),
            'var_cols': [x_col, m_col, y_col],
            'var_labels': [x_label, m_label, 'Gait Velocity (cm/s)'],
            'all_cols': sorted(set([x_col, m_col, y_col]) | set(cov_cols) | set(cov_cog_cols)),
            'title_str': f'{x_label} \u2192 {m_label} \u2192 Gait Velocity',
            'pairs': [
                (x_col, m_col, f'a-path: {x_label} vs {m_label}'),
                (m_col, y_col, f'b-path: {m_label} vs Gait Velocity'),
                (x_col, y_col, f'Total: {x_label} vs Gait Velocity'),
            ],
            'bpath_cols': [x_col, m_col],
            'bpath_title': f'Gait ~ {x_label} + {m_label} + Age + Sex',
        }

    elif analysis == 'serial':
        n_pain = len(pain_vars)
        n_cog = len(cog_vars)
        n_per_sleep = n_pain * n_cog
        sleep_i = model_index // n_per_sleep
        remainder = model_index % n_per_sleep
        pain_j = remainder // n_cog
        cog_k = remainder % n_cog
        x_label, x_col = sleep_vars[sleep_i]
        m1_label, m1_col = pain_vars[pain_j]
        m2_label, m2_col = cog_vars[cog_k]
        return {
            'analysis': 'serial',
            'model_index': model_index,
            'x_col': x_col, 'x_label': x_label,
            'm1_col': m1_col, 'm1_label': m1_label,
            'm2_col': m2_col, 'm2_label': m2_label,
            'y_col': y_col, 'y_label': 'Gait Velocity (cm/s)',
            'cov_cols': cov_cols,                # default for pain / gait DV paths
            'cov_cog_cols': cov_cog_cols,        # d-path (M2 = cognition DV) \u2192 + education
            'all_cov_cols': sorted(set(cov_cols) | set(cov_cog_cols)),
            'var_cols': [x_col, m1_col, m2_col, y_col],
            'var_labels': [x_label, m1_label, m2_label, 'Gait Velocity (cm/s)'],
            'all_cols': sorted(set([x_col, m1_col, m2_col, y_col]) | set(cov_cols) | set(cov_cog_cols)),
            'title_str': f'{x_label} \u2192 {m1_label} \u2192 {m2_label} \u2192 Gait Velocity',
            'pairs': [
                (x_col, m1_col, f'X\u2192M1: {x_label} vs {m1_label}'),
                (m1_col, m2_col, f'M1\u2192M2: {m1_label} vs {m2_label}'),
                (m2_col, y_col, f'M2\u2192Y: {m2_label} vs Gait Velocity'),
                (x_col, y_col, f'Total: {x_label} vs Gait Velocity'),
            ],
            'bpath_cols': [x_col, m1_col, m2_col],
            'bpath_title': f'Gait ~ {x_label} + {m1_label} + {m2_label} + Age + Sex',
        }


# ---------------------------------------------------------------------------
# OLS helper with diagnostics (hat matrix, Cook's D)
# ---------------------------------------------------------------------------
def ols_with_diagnostics(X, y):
    """Fit OLS and return betas, residuals, hat values, Cook's D."""
    n, k = X.shape
    betas = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ betas
    resid = y - y_hat
    sse = np.sum(resid ** 2)
    mse = sse / (n - k)

    XtX_inv = np.linalg.inv(X.T @ X)
    H = X @ XtX_inv @ X.T
    h = np.diag(H)

    cooks_d = (resid ** 2 / (k * mse)) * (h / (1 - h) ** 2)

    return betas, resid, h, cooks_d, mse


# ---------------------------------------------------------------------------
# GLM Cook's Distance for logistic regression
# ---------------------------------------------------------------------------
def logistic_cooks_distance(X, y_binary):
    """Compute Cook's D for a logistic regression (GLM with binomial family).

    Uses the fitted coefficients from logistic_coefs (scipy BFGS), then
    computes the weighted hat matrix and Pearson residuals to get Cook's D.

    D_i = (r_P_i^2 / p) * (h_i / (1 - h_i)^2)

    where r_P_i are Pearson residuals and h_i are diagonal elements of the
    IRLS-weighted hat matrix H = W^{1/2} X (X' W X)^{-1} X' W^{1/2}.

    Parameters:
        X: (n, k) design matrix with intercept column
        y_binary: (n,) binary outcome (0 or 1)

    Returns:
        cooks_d: (n,) array of Cook's distances
    """
    n, k = X.shape
    beta = logistic_coefs(X, y_binary)

    # Predicted probabilities
    z = X @ beta
    z = np.clip(z, -500, 500)
    mu = 1.0 / (1.0 + np.exp(-z))

    # Clamp mu away from 0/1 to avoid division by zero in weights
    mu = np.clip(mu, 1e-10, 1 - 1e-10)

    # IRLS working weights: w_i = mu_i * (1 - mu_i)
    w = mu * (1.0 - mu)

    # Weighted hat matrix: H = sqrt(W) X (X'WX)^{-1} X' sqrt(W)
    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]  # sqrt(W) @ X
    XtWX = Xw.T @ Xw          # = X' W X
    try:
        XtWX_inv = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        XtWX_inv = np.linalg.pinv(XtWX)
    H = Xw @ XtWX_inv @ Xw.T
    h = np.diag(H)

    # Pearson residuals: (y - mu) / sqrt(mu * (1 - mu))
    pearson_resid = (y_binary - mu) / np.sqrt(w)

    # Cook's D for GLM
    # D_i = (r_P_i^2 / p) * (h_i / (1 - h_i)^2)
    h_safe = np.clip(h, 0, 1 - 1e-10)
    cooks_d = (pearson_resid ** 2 / k) * (h_safe / (1 - h_safe) ** 2)

    return cooks_d


# ---------------------------------------------------------------------------
# Per-path Cook's D computation
# ---------------------------------------------------------------------------
def compute_all_path_cooks(sub, mcfg):
    """Compute Cook's D for every regression path in the mediation model.

    Returns an OrderedDict of:
        {path_label: {'cooks_d': array, 'n': int, 'full_indices': array,
                      'threshold': float, 'flagged': array, 'equation': str,
                      'type': str}}

    For subset paths (a-path OLS among M>0), full_indices maps subset rows
    back to the original dataframe row indices. For full-sample paths,
    full_indices is np.arange(N).
    """
    from collections import OrderedDict
    results = OrderedDict()
    n = len(sub)
    cov_cols = mcfg['cov_cols']
    ones = np.ones(n)

    if mcfg['analysis'] == 'twopart':
        x_col = mcfg['x_col']
        m_col = mcfg['m_col']
        y_col = mcfg['y_col']
        x_label = mcfg['x_label']
        m_label = mcfg['m_label']

        # a-path logistic: P(M>0) ~ X + Age + Sex (full N)
        m_binary = (sub[m_col].values > 0).astype(float)
        X_logit = np.column_stack([ones, sub[x_col].values, sub[cov_cols].values])
        cd = logistic_cooks_distance(X_logit, m_binary)
        threshold = 4.0 / n
        results['a-path (logistic)'] = {
            'cooks_d': cd, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold,
            'flagged': np.where(cd > threshold)[0],
            'equation': f'P({m_label}>0) ~ {x_label} + Age + Sex',
            'type': 'logistic',
        }

        # a-path OLS: M|M>0 ~ X + Age + Sex (subset)
        mask = sub[m_col].values > 0
        subset_idx = np.where(mask)[0]
        n_pos = len(subset_idx)
        if n_pos > 0:
            X_ols_sub = np.column_stack([
                np.ones(n_pos),
                sub[x_col].values[mask],
                sub[cov_cols].values[mask],
            ])
            y_sub = sub[m_col].values[mask]
            _, _, _, cd_sub, _ = ols_with_diagnostics(X_ols_sub, y_sub)
            threshold_sub = 4.0 / n_pos
            flagged_sub = np.where(cd_sub > threshold_sub)[0]
            results['a-path (OLS, M>0)'] = {
                'cooks_d': cd_sub, 'n': n_pos,
                'full_indices': subset_idx,
                'threshold': threshold_sub,
                'flagged': subset_idx[flagged_sub],  # mapped to full indices
                'equation': f'{m_label}|{m_label}>0 ~ {x_label} + Age + Sex',
                'type': 'ols',
            }

        # b-path OLS: Y ~ X + M + Age + Sex (full N)
        X_bpath = np.column_stack([
            ones, sub[x_col].values, sub[m_col].values, sub[cov_cols].values,
        ])
        _, _, _, cd_b, _ = ols_with_diagnostics(X_bpath, sub[y_col].values)
        threshold_b = 4.0 / n
        results['b-path (OLS)'] = {
            'cooks_d': cd_b, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold_b,
            'flagged': np.where(cd_b > threshold_b)[0],
            'equation': f'Gait ~ {x_label} + {m_label} + Age + Sex',
            'type': 'ols',
        }

    elif mcfg['analysis'] == 'serial':
        x_col = mcfg['x_col']
        m1_col = mcfg['m1_col']
        m2_col = mcfg['m2_col']
        y_col = mcfg['y_col']
        x_label = mcfg['x_label']
        m1_label = mcfg['m1_label']
        m2_label = mcfg['m2_label']

        # a-path logistic: P(M1>0) ~ X + Age + Sex (full N)
        m1_binary = (sub[m1_col].values > 0).astype(float)
        X_logit = np.column_stack([ones, sub[x_col].values, sub[cov_cols].values])
        cd = logistic_cooks_distance(X_logit, m1_binary)
        threshold = 4.0 / n
        results['a-path (logistic)'] = {
            'cooks_d': cd, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold,
            'flagged': np.where(cd > threshold)[0],
            'equation': f'P({m1_label}>0) ~ {x_label} + Age + Sex',
            'type': 'logistic',
        }

        # a-path OLS: M1|M1>0 ~ X + Age + Sex (subset)
        mask = sub[m1_col].values > 0
        subset_idx = np.where(mask)[0]
        n_pos = len(subset_idx)
        if n_pos > 0:
            X_ols_sub = np.column_stack([
                np.ones(n_pos),
                sub[x_col].values[mask],
                sub[cov_cols].values[mask],
            ])
            y_sub = sub[m1_col].values[mask]
            _, _, _, cd_sub, _ = ols_with_diagnostics(X_ols_sub, y_sub)
            threshold_sub = 4.0 / n_pos
            flagged_sub = np.where(cd_sub > threshold_sub)[0]
            results['a-path (OLS, M1>0)'] = {
                'cooks_d': cd_sub, 'n': n_pos,
                'full_indices': subset_idx,
                'threshold': threshold_sub,
                'flagged': subset_idx[flagged_sub],
                'equation': f'{m1_label}|{m1_label}>0 ~ {x_label} + Age + Sex',
                'type': 'ols',
            }

        # d-path OLS: M2 ~ X + M1 + Age + Sex + Education (full N)
        # Cognition is the DV here, so education enters as covariate.
        cov_cog_cols = mcfg['cov_cog_cols']
        X_dpath = np.column_stack([
            ones, sub[x_col].values, sub[m1_col].values, sub[cov_cog_cols].values,
        ])
        _, _, _, cd_d, _ = ols_with_diagnostics(X_dpath, sub[m2_col].values)
        threshold_d = 4.0 / n
        results['d-path (OLS)'] = {
            'cooks_d': cd_d, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold_d,
            'flagged': np.where(cd_d > threshold_d)[0],
            'equation': f'{m2_label} ~ {x_label} + {m1_label} + Age + Sex + Education',
            'type': 'ols',
        }

        # b-path OLS: Y ~ X + M1 + M2 + Age + Sex (full N)
        X_bpath = np.column_stack([
            ones, sub[x_col].values, sub[m1_col].values,
            sub[m2_col].values, sub[cov_cols].values,
        ])
        _, _, _, cd_b, _ = ols_with_diagnostics(X_bpath, sub[y_col].values)
        threshold_b = 4.0 / n
        results['b-path (OLS)'] = {
            'cooks_d': cd_b, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold_b,
            'flagged': np.where(cd_b > threshold_b)[0],
            'equation': f'Gait ~ {x_label} + {m1_label} + {m2_label} + Age + Sex',
            'type': 'ols',
        }

    elif mcfg['analysis'] == 'standard':
        x_col = mcfg['x_col']
        m_col = mcfg['m_col']
        y_col = mcfg['y_col']
        x_label = mcfg['x_label']
        m_label = mcfg['m_label']

        # a-path OLS: M ~ X + Age + Sex + Education (full N)
        # Cognition is the DV here, so education enters as covariate.
        cov_cog_cols = mcfg['cov_cog_cols']
        X_apath = np.column_stack([
            ones, sub[x_col].values, sub[cov_cog_cols].values,
        ])
        _, _, _, cd_a, _ = ols_with_diagnostics(X_apath, sub[m_col].values)
        threshold_a = 4.0 / n
        results['a-path (OLS)'] = {
            'cooks_d': cd_a, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold_a,
            'flagged': np.where(cd_a > threshold_a)[0],
            'equation': f'{m_label} ~ {x_label} + Age + Sex + Education',
            'type': 'ols',
        }

        # b-path OLS: Y ~ X + M + Age + Sex (full N)
        X_bpath = np.column_stack([
            ones, sub[x_col].values, sub[m_col].values, sub[cov_cols].values,
        ])
        _, _, _, cd_b, _ = ols_with_diagnostics(X_bpath, sub[y_col].values)
        threshold_b = 4.0 / n
        results['b-path (OLS)'] = {
            'cooks_d': cd_b, 'n': n, 'full_indices': np.arange(n),
            'threshold': threshold_b,
            'flagged': np.where(cd_b > threshold_b)[0],
            'equation': f'Gait ~ {x_label} + {m_label} + Age + Sex',
            'type': 'ols',
        }

    return results


def union_flagged_indices(path_cooks):
    """Return sorted array of unique flagged indices across all paths."""
    all_flagged = set()
    for info in path_cooks.values():
        all_flagged.update(info['flagged'].tolist())
    return np.array(sorted(all_flagged), dtype=int)


# ---------------------------------------------------------------------------
# Figure 1: Univariate distributions
# ---------------------------------------------------------------------------
def fig_univariate(sub, mcfg, fig_dir):
    """Histogram + 3SD lines for each analysis variable."""
    var_cols = mcfg['var_cols']
    var_labels = mcfg['var_labels']
    n_vars = len(var_cols)

    fig, axes = plt.subplots(1, n_vars, figsize=(4.5 * n_vars, 4.5))
    if n_vars == 1:
        axes = [axes]
    outlier_report = {}

    for ax, col, label in zip(axes, var_cols, var_labels):
        vals = sub[col].values
        mean = np.mean(vals)
        sd = np.std(vals, ddof=1)
        lo3 = mean - 3 * sd
        hi3 = mean + 3 * sd

        ax.hist(vals, bins=25, color='steelblue', alpha=0.6, edgecolor='white',
                density=False, zorder=2)
        ax.axvline(mean, color='black', ls='--', lw=1, label=f'Mean = {mean:.1f}')
        ax.axvline(lo3, color='firebrick', ls=':', lw=1.2,
                   label=f'Mean \u2212 3SD = {lo3:.1f}')
        ax.axvline(hi3, color='firebrick', ls=':', lw=1.2,
                   label=f'Mean + 3SD = {hi3:.1f}')

        outlier_mask = (vals < lo3) | (vals > hi3)
        outlier_idx = np.where(outlier_mask)[0]
        outlier_report[col] = outlier_idx
        if len(outlier_idx) > 0:
            ax.scatter(vals[outlier_idx],
                       np.zeros(len(outlier_idx)) + ax.get_ylim()[1] * 0.02,
                       color='red', marker='v', s=80, zorder=5,
                       label=f'3-SD outliers (n={len(outlier_idx)})')

        ax.set_xlabel(label, fontsize=14)
        ax.set_ylabel('Count', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=10, loc='upper right')
        ax.set_title(label, fontsize=15)

    # Reposition outlier markers after ylim is finalized
    for ax, col in zip(axes, var_cols):
        vals = sub[col].values
        mean = np.mean(vals)
        sd = np.std(vals, ddof=1)
        lo3 = mean - 3 * sd
        hi3 = mean + 3 * sd
        outlier_mask = (vals < lo3) | (vals > hi3)
        outlier_idx = np.where(outlier_mask)[0]
        if len(outlier_idx) > 0:
            ymax = ax.get_ylim()[1]
            for c in ax.collections:
                c.remove()
            ax.scatter(vals[outlier_idx],
                       np.full(len(outlier_idx), ymax * 0.95),
                       color='red', marker='v', s=80, zorder=5)

    fig.suptitle('Univariate Distributions with 3-SD Boundaries', fontsize=16, y=1.02)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_univariate.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")
    return outlier_report


# ---------------------------------------------------------------------------
# Figure 2: Bivariate scatter per regression path, colored by path Cook's D
# ---------------------------------------------------------------------------
def fig_bivariate(sub, mcfg, path_cooks, fig_dir):
    """Scatter plot per regression path: key predictor vs outcome,
    colored by that path's Cook's D with 4/N-flagged observations annotated."""

    # Define scatter axes per path: (x_col, y_col) for the key relationship
    scatter_specs = []
    if mcfg['analysis'] == 'twopart':
        # a-logistic: X vs M (binary shown as jittered 0/1)
        # a-OLS (M>0): X vs M among M>0
        # b-OLS: M vs Y
        scatter_specs = [
            ('a-path (logistic)', mcfg['x_col'], mcfg['m_col'],
             mcfg['x_label'], mcfg['m_label']),
            ('a-path (OLS, M>0)', mcfg['x_col'], mcfg['m_col'],
             mcfg['x_label'], f"{mcfg['m_label']} (M>0 only)"),
            ('b-path (OLS)', mcfg['m_col'], mcfg['y_col'],
             mcfg['m_label'], mcfg['y_label']),
        ]
    elif mcfg['analysis'] == 'serial':
        scatter_specs = [
            ('a-path (logistic)', mcfg['x_col'], mcfg['m1_col'],
             mcfg['x_label'], mcfg['m1_label']),
            ('a-path (OLS, M1>0)', mcfg['x_col'], mcfg['m1_col'],
             mcfg['x_label'], f"{mcfg['m1_label']} (M1>0 only)"),
            ('d-path (OLS)', mcfg['m1_col'], mcfg['m2_col'],
             mcfg['m1_label'], mcfg['m2_label']),
            ('b-path (OLS)', mcfg['m2_col'], mcfg['y_col'],
             mcfg['m2_label'], mcfg['y_label']),
        ]
    elif mcfg['analysis'] == 'standard':
        scatter_specs = [
            ('a-path (OLS)', mcfg['x_col'], mcfg['m_col'],
             mcfg['x_label'], mcfg['m_label']),
            ('b-path (OLS)', mcfg['m_col'], mcfg['y_col'],
             mcfg['m_label'], mcfg['y_label']),
        ]

    # Filter to paths that exist in path_cooks
    scatter_specs = [s for s in scatter_specs if s[0] in path_cooks]
    n_panels = len(scatter_specs)

    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    for ax, (path_label, xcol, ycol, xlabel, ylabel) in zip(axes, scatter_specs):
        info = path_cooks[path_label]
        full_idx = info['full_indices']
        cd = info['cooks_d']
        threshold = info['threshold']
        flagged = info['flagged']

        # Get data for this path's observations
        xv = sub[xcol].values[full_idx]
        yv = sub[ycol].values[full_idx]

        # For logistic path, jitter the binary outcome for visibility
        if info['type'] == 'logistic':
            yv_binary = (yv > 0).astype(float)
            jitter = np.random.RandomState(42).uniform(-0.08, 0.08, len(yv_binary))
            yv_plot = yv_binary + jitter
            ylabel_plot = f'P({ylabel}>0)'
        else:
            yv_plot = yv
            ylabel_plot = ylabel

        sc = ax.scatter(xv, yv_plot, c=cd, cmap='YlOrRd', s=30, alpha=0.8,
                        edgecolors='gray', linewidths=0.3, zorder=3)

        # Regression line — skip for logistic path (binary outcome)
        if info['type'] != 'logistic':
            slope, intercept, r_value, p_value, _ = stats.linregress(xv, yv_plot)
            xline = np.linspace(xv.min(), xv.max(), 100)
            yline = intercept + slope * xline
            ax.plot(xline, yline, 'k-', lw=1.5, alpha=0.7, zorder=2)

        # Annotate 4/N-flagged observations (using full-sample indices)
        for fi in flagged:
            # Find position in this path's subset
            pos = np.where(full_idx == fi)[0]
            if len(pos) > 0:
                pi = pos[0]
                ax.annotate(f'#{fi}', (xv[pi], yv_plot[pi]),
                            fontsize=7, color='firebrick', fontweight='bold',
                            xytext=(5, 5), textcoords='offset points')

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel_plot)
        n_obs = info['n']
        if info['type'] == 'logistic':
            ax.set_title(f"{path_label} (N={n_obs})", fontsize=10)
        else:
            ax.set_title(f"{path_label} (N={n_obs})\nr={r_value:.3f}, p={p_value:.3f}",
                         fontsize=10)
        plt.colorbar(sc, ax=ax, label="Cook's D", fraction=0.046, pad=0.04)

    fig.suptitle(f'Bivariate Relationships by Path: {mcfg["title_str"]}',
                 fontsize=13, y=1.03)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_bivariate.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Figure 3: Cook's D for every regression path (multi-panel)
# ---------------------------------------------------------------------------
def fig_cooks_distance(sub, mcfg, fig_dir):
    """Multi-panel Cook's D bar plot — one subplot per regression path.

    Returns (union_flagged, path_cooks_dict).
    """
    path_cooks = compute_all_path_cooks(sub, mcfg)
    n_paths = len(path_cooks)
    panel_height = 4.0
    fig, axes = plt.subplots(n_paths, 1,
                             figsize=(12, panel_height * n_paths),
                             squeeze=False)
    axes = axes.flatten()

    for ax, (path_label, info) in zip(axes, path_cooks.items()):
        cd = info['cooks_d']
        threshold = info['threshold']
        n_obs = info['n']

        sorted_idx = np.argsort(cd)[::-1]
        sorted_d = cd[sorted_idx]

        colors = ['firebrick' if sorted_d[i] > threshold else 'steelblue'
                  for i in range(len(sorted_d))]
        ax.bar(range(len(sorted_d)), sorted_d, color=colors, width=1.0,
               edgecolor='none', alpha=0.8)
        ax.axhline(threshold, color='firebrick', ls='--', lw=1.5,
                   label=f'4/N = {threshold:.4f}')

        # Annotate flagged observations
        above = [(i, sorted_d[i], sorted_idx[i])
                 for i in range(len(sorted_d)) if sorted_d[i] > threshold]
        for rank, (i, d_val, obs_idx) in enumerate(above):
            # For subset paths, show the full-sample index
            full_idx = info['full_indices'][obs_idx]
            y_offset = 8 + (rank % 2) * 10
            ax.annotate(f'#{full_idx}', (i, d_val),
                        fontsize=8, ha='center', va='bottom',
                        color='firebrick', fontweight='bold',
                        xytext=(0, y_offset), textcoords='offset points',
                        arrowprops=dict(arrowstyle='-', color='firebrick',
                                        lw=0.5, alpha=0.5))

        n_flagged = len(info['flagged'])
        ax.set_xlabel('Observation (sorted by Cook\'s D)')
        ax.set_ylabel('Cook\'s Distance')
        ax.set_title(
            f"{path_label}: {info['equation']}  (N={n_obs})\n"
            f"{n_flagged} obs above 4/N = {threshold:.4f}",
            fontsize=11)
        ax.legend(fontsize=9, loc='upper right')

    fig.suptitle(f"Cook's Distance Per Path: {mcfg['title_str']}", fontsize=14, y=1.01)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_cooks_distance.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")

    flagged_union = union_flagged_indices(path_cooks)
    return flagged_union, path_cooks


# ---------------------------------------------------------------------------
# Mediation wrappers for sensitivity analysis
# ---------------------------------------------------------------------------
def _compute_indirect(analysis, arrays, ctx=None):
    """Compute the target indirect effect for a given analysis type.

    Two-part and serial models use the canonical ie_core functions: the indirect effect is the change in
    gait (cm/s) for the sleep contrast ctx['pair'] (25th -> 75th percentile), with covariates at ctx['cov_point'].
    The standard (linear) model is a1*b1 per unit of the predictor.

    Parameters:
        analysis: str, one of 'twopart', 'standard', 'serial'
        arrays: dict with numpy arrays. Twopart uses (x, m, y, cov). Standard and
                serial use path-specific covariate arrays — see _extract_arrays.
        ctx: dict with 'pair' and 'cov_point' (two-part and serial only)

    Returns:
        float or None if the sample fails the pain guard (fewer than 10 with pain or 3 without)
    """
    if analysis == 'standard':
        res = standard_mediation(
            arrays['x'], arrays['m'], arrays['y'],
            arrays['cov_m'], arrays['cov_y'])
        return res[3]  # indirect

    m = arrays['m'] if analysis == 'twopart' else arrays['m1']
    if not pain_guard(m)(np.arange(len(m))):
        return None
    if analysis == 'twopart':
        x, y, C = arrays['x'], arrays['y'], arrays['cov']
        gam, a = fit_twopart(x, m, C)
        b = ols_beta(design(x, m, C), y)                       # intercept, c', b1, covs
        mult = b[2]
    else:
        x, m2, y = arrays['x'], arrays['m2'], arrays['y']
        gam, a = fit_twopart(x, m, arrays['cov_pain'])
        bm = ols_beta(design(x, m, arrays['cov_cog']), m2)     # intercept, a2, d21, covs
        by = ols_beta(design(x, m, m2, arrays['cov_y']), y)    # intercept, c', b1, b2, covs
        mult = bm[2] * by[3]                                   # serial path
    return indirect_along(gam, a, mult, ctx['cov_point'], 'contrast', ctx['pair'])


def _sensitivity_context(df, sub, mcfg):
    """Sleep contrast (from the measure's Analysis 1 sample) and covariate point, fixed for every refit."""
    if mcfg['analysis'] == 'standard':
        return None
    m_label = mcfg['m_label'] if mcfg['analysis'] == 'twopart' else mcfg['m1_label']
    pair, _ = iqr_pair(contrast_reference(df, mcfg['x_label'], COLUMN_CONFIG['pain_vars'][m_label]))
    return {'pair': pair, 'cov_point': sub[mcfg['cov_cols']].values.astype(float).mean(0)}


def _estimate_with_ci(analysis, arrays, ctx, n_boot):
    """Indirect effect with its bootstrap CI and p. Returns (estimate, lo, hi, p, n_failed) or None.

    BCa (jackknife acceleration) in every analysis, as in Tables 1-3. Standard uses the submitted
    bca_ci / bca_pvalue; two-part and serial use ie_core.scalar_stats (same limits, closed-form p).
    Resamples failing the pain guard are left out.
    """
    n = len(arrays['y'])
    est = _compute_indirect(analysis, arrays, ctx)
    if est is None:
        return None
    boot = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        val = _compute_indirect(analysis, _subset_arrays(arrays, idx), ctx)
        if val is not None:
            boot[i] = val
    n_failed = int(np.isnan(boot).sum())
    jack = np.zeros(n)
    for i in range(n):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        val = _compute_indirect(analysis, _subset_arrays(arrays, idx), ctx)
        jack[i] = np.nan if val is None else val
    if analysis == 'standard':
        lo, hi = bca_ci(boot, est, jack)
        return est, lo, hi, bca_pvalue(boot, est, jack), n_failed
    st = scalar_stats(boot, est=est, jack=jack[~np.isnan(jack)])
    return est, st['lo'], st['hi'], st['p'], n_failed


def _extract_arrays(sub, mcfg):
    """Extract numpy arrays from the dataframe based on analysis type.

    Path-specific covariates are extracted as separate arrays for standard
    and serial analyses (education is added only where cognition is the DV).
    """
    if mcfg['analysis'] == 'twopart':
        # No cognition anywhere → single covariate set (age + sex)
        return {
            'x': sub[mcfg['x_col']].values.astype(float),
            'm': sub[mcfg['m_col']].values.astype(float),
            'y': sub[mcfg['y_col']].values.astype(float),
            'cov': sub[mcfg['cov_cols']].values.astype(float),
        }
    elif mcfg['analysis'] == 'standard':
        return {
            'x': sub[mcfg['x_col']].values.astype(float),
            'm': sub[mcfg['m_col']].values.astype(float),
            'y': sub[mcfg['y_col']].values.astype(float),
            'cov_m': sub[mcfg['cov_cog_cols']].values.astype(float),  # a-path: cog DV → +education
            'cov_y': sub[mcfg['cov_cols']].values.astype(float),      # b-path: gait DV → no education
        }
    elif mcfg['analysis'] == 'serial':
        return {
            'x': sub[mcfg['x_col']].values.astype(float),
            'm1': sub[mcfg['m1_col']].values.astype(float),
            'm2': sub[mcfg['m2_col']].values.astype(float),
            'y': sub[mcfg['y_col']].values.astype(float),
            'cov_pain': sub[mcfg['cov_cols']].values.astype(float),     # logistic + OLS pain DV
            'cov_cog':  sub[mcfg['cov_cog_cols']].values.astype(float), # d-path: cog DV → +education
            'cov_y':    sub[mcfg['cov_cols']].values.astype(float),     # b-path: gait DV
        }


def _subset_arrays(arrays, idx):
    """Return a new arrays dict with only the given indices."""
    return {k: v[idx] for k, v in arrays.items()}


def _short_label(label):
    """Shorten a variable label: strip component prefix after colon."""
    return label.split(':')[0].strip() if ':' in label else label


def _drop_obs_label(mcfg, sub, drop_idx):
    """Build a single-line descriptive label for a dropped observation."""
    if mcfg['analysis'] == 'twopart':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m_val = sub[mcfg['m_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = _short_label(mcfg['x_label'])
        m_short = _short_label(mcfg['m_label'])
        return f'#{drop_idx} ({x_short}={x_val:.0f}, {m_short}={m_val:.0f}, Gait={y_val:.0f})'

    elif mcfg['analysis'] == 'standard':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m_val = sub[mcfg['m_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = _short_label(mcfg['x_label'])
        m_short = _short_label(mcfg['m_label'])
        return f'#{drop_idx} ({x_short}={x_val:.0f}, {m_short}={m_val:.0f}, Gait={y_val:.0f})'

    elif mcfg['analysis'] == 'serial':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m1_val = sub[mcfg['m1_col']].iloc[drop_idx]
        m2_val = sub[mcfg['m2_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = _short_label(mcfg['x_label'])
        m1_short = _short_label(mcfg['m1_label'])
        m2_short = _short_label(mcfg['m2_label'])
        return (f'#{drop_idx} ({x_short}={x_val:.0f}, {m1_short}={m1_val:.0f}, '
                f'{m2_short}={m2_val:.0f}, Gait={y_val:.0f})')


# ---------------------------------------------------------------------------
# Figure 4: Sensitivity — leave-one-out for each Cook's D outlier
# ---------------------------------------------------------------------------
def sensitivity_label(analysis, x_label, pair=None):
    """Axis label of the sensitivity forest plot: what the number is.

    pair: the two sleep values of the contrast (two-part and serial analyses); None for the simple analysis.
    """
    if analysis == 'standard':
        return f"Indirect association (cm/s per {_short_label(x_label)} point)"
    lo, hi = (int(v) for v in pair)
    which = 'Serial indirect association' if analysis == 'serial' else 'Indirect association'
    return f"{which} (cm/s, {_short_label(x_label)} {lo} \u2192 {hi})"


def compute_sensitivity(sub, mcfg, flagged_indices, n_boot=5000, ctx=None):
    """Indirect association (estimate, BCa CI, p) in the full sample and after removing each flagged
    observation. Compute only; plot_sensitivity draws the result."""
    seed = 42
    np.random.seed(seed)
    analysis = mcfg['analysis']

    arrays_full = _extract_arrays(sub, mcfg)
    n_full = len(sub)

    # --- Full-sample estimate with bootstrap CI ---
    print("  Computing full-sample mediation with bootstrap...")
    full = _estimate_with_ci(analysis, arrays_full, ctx, n_boot)
    if full is None:
        print("  ERROR: Full-sample model failed")
        return []
    indirect_full = full[0]

    results = [{
        'label': f'Full sample (N={n_full})',
        'indirect': full[0], 'ci_lo': full[1], 'ci_hi': full[2], 'p': full[3], 'n_failed': full[4],
        'idx': None,
    }]

    # --- Leave-one-out for each flagged outlier ---
    for drop_idx in sorted(flagged_indices):
        print(f"  Leave-one-out: dropping index {drop_idx}...")
        np.random.seed(seed)
        keep = np.concatenate([np.arange(0, drop_idx), np.arange(drop_idx + 1, n_full)])
        loo = _estimate_with_ci(analysis, _subset_arrays(arrays_full, keep), ctx, n_boot)
        if loo is None:
            print(f"    Skipped (model failed)")
            continue
        results.append({
            'label': _drop_obs_label(mcfg, sub, drop_idx),
            'indirect': loo[0], 'ci_lo': loo[1], 'ci_hi': loo[2], 'p': loo[3], 'n_failed': loo[4],
            'idx': drop_idx,
        })
    return results


def plot_sensitivity(results, effect_label, fig_dir):
    """Forest plot of the sensitivity results (full sample in black, leave-one-out in blue). Plot only."""
    indirect_full = results[0]['indirect']
    n_res = len(results)
    row_height = 0.65  # compact vertical spacing
    fig, ax = plt.subplots(figsize=(16, max(6, 2.0 + row_height * n_res)))
    y_positions = np.arange(n_res)[::-1]

    for i, res in enumerate(results):
        color = 'black' if res['idx'] is None else 'steelblue'
        lw = 3.0 if res['idx'] is None else 2.0
        ms = 8 if res['idx'] is None else 6
        y_pos = y_positions[i]

        ax.plot(res['indirect'], y_pos, 'o', color=color, markersize=ms, zorder=5)
        ax.hlines(y_pos, res['ci_lo'], res['ci_hi'], color=color, linewidth=lw, zorder=4)
        p_str = f"p={res['p']:.3f}" if res['p'] >= 0.001 else f"p<0.001"
        stat_text = f"  {res['indirect']:.3f} [{res['ci_lo']:.3f}, {res['ci_hi']:.3f}] {p_str}"
        ax.annotate(stat_text,
                    (res['ci_hi'], y_pos), fontsize=14, va='center',
                    xytext=(8, 0), textcoords='offset points')

    ax.axvline(0, color='gray', ls='--', lw=2.5, zorder=1)
    ax.axvline(indirect_full, color='black', ls=':', lw=1.2, alpha=0.5, zorder=1)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r['label'] for r in results], fontsize=14)
    ax.set_xlabel(effect_label, fontsize=16)
    ax.tick_params(axis='x', labelsize=14)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_sensitivity.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")
    return outpath


def fig_sensitivity(sub, mcfg, flagged_indices, fig_dir, n_boot=5000, ctx=None):
    """Computes the leave-one-out sensitivity results and draws the forest plot (shim over the two steps)."""
    results = compute_sensitivity(sub, mcfg, flagged_indices, n_boot=n_boot, ctx=ctx)
    if results:
        pair = None if ctx is None else ctx['pair']
        plot_sensitivity(results, sensitivity_label(mcfg['analysis'], mcfg['x_label'], pair), fig_dir)
    return results


def replot_sensitivity(fig_dir):
    """Redraws fig_sensitivity.png from the stats.json saved in fig_dir, without refitting anything."""
    with open(os.path.join(fig_dir, 'stats.json')) as f:
        st = json.load(f)
    eff = st.get('sensitivity_effect')
    label = sensitivity_label(st['analysis'], st['var_labels'][0], None if eff is None else eff['contrast'])
    return plot_sensitivity([st['sensitivity_full_sample']] + st['sensitivity_loo'], label, fig_dir)


# ---------------------------------------------------------------------------
# Machine-readable serialization of computed diagnostics
# ---------------------------------------------------------------------------
def _jsonable(x):
    """Convert numpy scalars/arrays to plain Python for json.dump."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def write_stats_json(sub, mcfg, outlier_3sd, flagged_indices, path_cooks,
                     sensitivity_results, fig_dir, n_boot, ctx=None):
    """Serialize every computed number the diagnostics report uses to stats.json.

    This is the machine-readable twin of print_summary(): it captures the same
    descriptives, 3-SD outliers, per-path Cook's D flagging, union, and
    leave-one-out sensitivity numbers, so downstream reporting (the
    Supplementary Materials generator) reads them from disk instead of
    hardcoding hand-copied values. Computation is unchanged; this only writes.
    """
    analysis = mcfg['analysis']

    # --- Descriptive statistics (same columns/labels as print_summary) ---
    desc_cols = mcfg['var_cols'] + mcfg['cov_cols']
    desc_labels = mcfg['var_labels'] + ['Age', 'Sex (% female)']
    descriptives = []
    for col, label in zip(desc_cols, desc_labels):
        vals = sub[col].values
        if col == 'demo_gender':
            descriptives.append({
                'variable': label, 'col': col,
                'pct_female': float((vals == 2).mean() * 100.0),
                'mean': None, 'sd': None, 'min': None, 'max': None,
            })
        else:
            descriptives.append({
                'variable': label, 'col': col,
                'pct_female': None,
                'mean': float(vals.mean()),
                'sd': float(vals.std(ddof=1)),
                'min': float(vals.min()),
                'max': float(vals.max()),
            })

    # --- 3-SD univariate outliers ---
    outliers_3sd = {}
    for col in mcfg['var_cols']:
        indices = list(outlier_3sd.get(col, []))
        vals = sub[col].values
        mean = float(np.mean(vals)); sd = float(np.std(vals, ddof=1))
        entries = []
        for idx in indices:
            entries.append({
                'idx': int(idx),
                'value': float(vals[idx]),
                'z': float((vals[idx] - mean) / sd) if sd else None,
            })
        outliers_3sd[col] = entries

    # --- Per-path Cook's D flagging ---
    paths = []
    for path_label, info in path_cooks.items():
        flagged_full = sorted(int(i) for i in info['flagged'])
        # Map each flagged full-sample index to its Cook's D on this path.
        cd = info['cooks_d']
        full_indices = list(info['full_indices'])
        pos_of_full = {int(fi): k for k, fi in enumerate(full_indices)}
        flagged_d = {}
        for fi in flagged_full:
            k = pos_of_full.get(fi)
            if k is not None:
                flagged_d[str(fi)] = float(cd[k])
        paths.append({
            'path_label': path_label,
            'equation': info['equation'],
            'n': int(info['n']),
            'threshold': float(info['threshold']),
            'n_flagged': len(flagged_full),
            'flagged_indices': flagged_full,
            'flagged_cooks_d': flagged_d,
        })

    # --- Union of flagged observations (with per-obs profile + paths hit) ---
    union_sorted = sorted(int(i) for i in flagged_indices)
    union_profiles = []
    for idx in union_sorted:
        row = sub.iloc[idx]
        paths_hit = []
        for pname, pinfo in path_cooks.items():
            if idx in pinfo['flagged']:
                paths_hit.append(pname.split('(')[0].strip())
        profile = {
            'idx': int(idx),
            'paths_hit': paths_hit,
            'age': float(row['demo_age']),
            'sex': 'F' if row['demo_gender'] == 2 else 'M',
        }
        # Every model variable value for this observation (drives the
        # Clinical Plausibility narrative without hand-copying).
        for col, label in zip(mcfg['var_cols'], mcfg['var_labels']):
            profile[col] = float(row[col])
        union_profiles.append(profile)

    # --- Sensitivity: full-sample estimate + each leave-one-out condition ---
    sensitivity = []
    for res in (sensitivity_results or []):
        sensitivity.append({
            'label': res['label'],
            'idx': (None if res['idx'] is None else int(res['idx'])),
            'is_full_sample': res['idx'] is None,
            'indirect': float(res['indirect']),
            'ci_lo': float(res['ci_lo']),
            'ci_hi': float(res['ci_hi']),
            'p': float(res['p']),
        })
    loo = [s for s in sensitivity if not s['is_full_sample']]
    full = next((s for s in sensitivity if s['is_full_sample']), None)
    if loo:
        ind_vals = [s['indirect'] for s in loo]
        p_vals = [s['p'] for s in loo]
        loo_summary = {
            'n_conditions': len(loo),
            'indirect_min': min(ind_vals),
            'indirect_max': max(ind_vals),
            'p_max': max(p_vals),
        }
    else:
        loo_summary = {'n_conditions': 0, 'indirect_min': None,
                       'indirect_max': None, 'p_max': None}

    out = {
        'analysis': analysis,
        'model_index': mcfg['model_index'],
        'title_str': mcfg['title_str'],
        'n': int(len(sub)),
        'n_boot': int(n_boot),
        'sensitivity_effect': (None if ctx is None else {
            'unit': 'cm/s for the sleep contrast', 'contrast': [float(v) for v in ctx['pair']],
            'cov_point': [float(v) for v in ctx['cov_point']], 'ci': 'BCa bootstrap'}),
        'covariates': list(mcfg['all_cov_cols']),
        'var_cols': list(mcfg['var_cols']),
        'var_labels': list(mcfg['var_labels']),
        'descriptives': descriptives,
        'outliers_3sd': outliers_3sd,
        'paths': paths,
        'n_union_flagged': len(union_sorted),
        'union_indices': union_sorted,
        'union_profiles': union_profiles,
        'sensitivity_full_sample': full,
        'sensitivity_loo': loo,
        'sensitivity_loo_summary': loo_summary,
    }

    outpath = os.path.join(fig_dir, 'stats.json')
    with open(outpath, 'w') as f:
        json.dump(_jsonable(out), f, indent=2)
    print(f"  Saved: {outpath}")
    return outpath


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------
def print_summary(sub, mcfg, outlier_3sd, flagged_indices, path_cooks, sensitivity_results):
    """Print a formatted text summary to stdout."""
    analysis = mcfg['analysis']
    print("\n" + "=" * 70)
    print("OUTLIER DIAGNOSTICS SUMMARY")
    print(f"Analysis: {analysis}")
    print(f"Model: {mcfg['title_str']}")
    print("=" * 70)

    # Descriptive stats
    desc_cols = mcfg['var_cols'] + mcfg['cov_cols']
    desc_labels = mcfg['var_labels'] + ['Age', 'Sex (% female)']
    print(f"\n  N = {len(sub)}")
    print(f"\n  {'Variable':<30} {'Mean':>8} {'SD':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for col, label in zip(desc_cols, desc_labels):
        vals = sub[col].values
        if col == 'demo_gender':
            pct_female = (vals == 2).mean() * 100
            print(f"  {label:<30} {pct_female:>7.1f}%")
        else:
            print(f"  {label:<30} {vals.mean():>8.2f} {vals.std(ddof=1):>8.2f} "
                  f"{vals.min():>8.1f} {vals.max():>8.1f}")

    # 3-SD outliers
    print(f"\n  3-SD Outliers:")
    for col in mcfg['var_cols']:
        indices = outlier_3sd.get(col, [])
        if len(indices) > 0:
            vals = sub[col].values
            mean = np.mean(vals)
            sd = np.std(vals, ddof=1)
            for idx in indices:
                z = (vals[idx] - mean) / sd
                print(f"    {col}: index {idx}, value = {vals[idx]:.1f}, z = {z:.2f}")
        else:
            print(f"    {col}: none")

    # Per-path Cook's D outliers
    print(f"\n  Cook's D Outliers (per path):")
    for path_label, info in path_cooks.items():
        n_flagged = len(info['flagged'])
        print(f"\n    {path_label}: {info['equation']}  (N={info['n']})")
        print(f"    Threshold: 4/N = {info['threshold']:.4f}")
        print(f"    Flagged: {n_flagged} observations")
        if n_flagged > 0:
            flagged_full = sorted(info['flagged'])
            print(f"    Indices (full-sample): {flagged_full}")

    # Union summary
    print(f"\n  Union of Flagged Observations ({len(flagged_indices)} total):")
    if len(flagged_indices) > 0:
        # Build path membership for each flagged obs
        header_cols = mcfg['var_cols']
        header_labels = [l[:10] for l in mcfg['var_labels']]
        hdr = f"  {'Index':<8} {'Paths':<30}"
        for lbl in header_labels:
            hdr += f" {lbl:>10}"
        hdr += f" {'Age':>6} {'Sex':>5}"
        print(hdr)
        print(f"  {'-'*8} {'-'*30}" + f" {'-'*10}" * len(header_labels) + f" {'-'*6} {'-'*5}")
        for idx in sorted(flagged_indices):
            row = sub.iloc[idx]
            sex_label = 'F' if row['demo_gender'] == 2 else 'M'
            # Which paths flagged this observation?
            paths_hit = []
            for pname, pinfo in path_cooks.items():
                if idx in pinfo['flagged']:
                    # Abbreviate path name
                    short = pname.split('(')[0].strip()
                    paths_hit.append(short)
            paths_str = ','.join(paths_hit)
            line = f"  {idx:<8} {paths_str:<30}"
            for col in header_cols:
                line += f" {row[col]:>10.1f}"
            line += f" {row['demo_age']:>6.0f} {sex_label:>5}"
            print(line)

    # Sensitivity results
    if sensitivity_results:
        print(f"\n  Sensitivity Analysis (n_boot={len(sensitivity_results)} conditions):")
        print(f"  {'Condition':<60} {'Indirect':>10} {'95% CI':>22} {'p':>8}")
        print(f"  {'-'*60} {'-'*10} {'-'*22} {'-'*8}")
        for res in sensitivity_results:
            ci_str = f"[{res['ci_lo']:.3f}, {res['ci_hi']:.3f}]"
            p_str = f"{res['p']:.4f}" if res['p'] >= 0.0001 else "<0.0001"
            print(f"  {res['label']:<60} {res['indirect']:>10.4f} {ci_str:>22} {p_str:>8}")

    print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Outlier diagnostics for mediation models.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Analyses:
  twopart   Two-part mediation: Sleep -> Pain -> Gait (models 0-7)
  standard  Standard mediation: Pain -> Cognition -> Gait (models 0-3)
  serial    Serial mediation: Sleep -> Pain -> Cognition -> Gait (models 0-31)

Examples:
  python outlier_diagnostics.py --analysis twopart  --model 0
  python outlier_diagnostics.py --analysis standard --model 0 --n-boot 100
""")
    parser.add_argument('--analysis', required=True,
                        choices=['twopart', 'standard', 'serial'],
                        help='Which analysis type')
    parser.add_argument('--model', required=True, type=int,
                        help='Model index (same mapping as run_analyses.py)')
    parser.add_argument('--data', default=None,
                        help='Path to input CSV (default: ../data/dataset.csv)')
    parser.add_argument('--n-boot', type=int, default=5000,
                        help='Number of bootstrap resamples for sensitivity (default: 5000)')

    parser.add_argument('--replot', action='store_true',
                        help='Only redraw fig_sensitivity.png from the saved stats.json (no data, no bootstrap)')

    parser.add_argument('--outdir', default=os.path.join(SCRIPT_DIR, 'figures'),
                        help='Parent folder of the output folder {analysis}_{model:03d}/ (default: figures/)')

    args = parser.parse_args()
    # Output directory: <outdir>/{analysis}_{model:03d}/
    fig_dir = os.path.join(args.outdir, f'{args.analysis}_{args.model:03d}')
    if args.replot:
        replot_sensitivity(fig_dir)
        return

    # Default data path
    data_path = args.data or os.path.join(os.path.dirname(SCRIPT_DIR), 'data', 'dataset.csv')

    os.makedirs(fig_dir, exist_ok=True)

    # Resolve model
    mcfg = resolve_model(args.analysis, args.model)
    print(f"Analysis: {args.analysis}, Model: {args.model}")
    print(f"  {mcfg['title_str']}")

    # Load data
    print(f"Loading data from: {data_path}")
    df = load_and_prepare(data_path)
    print(f"  Loaded {len(df)} rows")

    # Complete-case subset
    sub = df[mcfg['all_cols']].dropna().copy()
    sub.reset_index(drop=True, inplace=True)
    print(f"  Complete cases: N = {len(sub)}")

    # Figure 1: Univariate distributions
    print("\nFigure 1: Univariate distributions...")
    outlier_3sd = fig_univariate(sub, mcfg, fig_dir)

    # Figure 2 depends on path Cook's D, so compute that first
    # Figure 3: Cook's Distance (per-path, union flagging)
    print("\nFigure 3: Cook's Distance (all regression paths)...")
    flagged_indices, path_cooks = fig_cooks_distance(sub, mcfg, fig_dir)

    # Figure 2: Bivariate scatter plots per path
    print("\nFigure 2: Bivariate scatter plots (per path)...")
    fig_bivariate(sub, mcfg, path_cooks, fig_dir)

    # Figure 4: Sensitivity analysis
    print(f"\nFigure 4: Sensitivity analysis ({len(flagged_indices)} union-flagged outliers to test)...")
    ctx = _sensitivity_context(df, sub, mcfg)
    sensitivity_results = fig_sensitivity(sub, mcfg, flagged_indices, fig_dir, n_boot=args.n_boot, ctx=ctx)

    # Text summary
    print_summary(sub, mcfg, outlier_3sd, flagged_indices, path_cooks, sensitivity_results)

    # Machine-readable serialization (twin of the text summary) for reporting.
    print("\nWriting stats.json...")
    write_stats_json(sub, mcfg, outlier_3sd, flagged_indices, path_cooks,
                     sensitivity_results, fig_dir, args.n_boot, ctx=ctx)


if __name__ == '__main__':
    main()
