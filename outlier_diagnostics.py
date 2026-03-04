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
    twopart_mediation_no_mod,
    standard_mediation,
    serial_mediation,
    bca_ci,
    bca_pvalue,
)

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
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())

    if analysis == 'twopart':
        sleep_i = model_index // 3
        pain_j = model_index % 3
        x_label, x_col = sleep_vars[sleep_i]
        m_label, m_col = pain_vars[pain_j]
        return {
            'analysis': 'twopart',
            'model_index': model_index,
            'x_col': x_col, 'x_label': x_label,
            'm_col': m_col, 'm_label': m_label,
            'y_col': y_col, 'y_label': 'Gait Velocity (cm/s)',
            'cov_cols': cov_cols,
            'var_cols': [x_col, m_col, y_col],
            'var_labels': [x_label, m_label, 'Gait Velocity (cm/s)'],
            'all_cols': list(set([x_col, m_col, y_col] + cov_cols)),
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
        pain_i = model_index // 5
        cog_j = model_index % 5
        x_label, x_col = pain_vars[pain_i]
        m_label, m_col = cog_vars[cog_j]
        return {
            'analysis': 'standard',
            'model_index': model_index,
            'x_col': x_col, 'x_label': x_label,
            'm_col': m_col, 'm_label': m_label,
            'y_col': y_col, 'y_label': 'Gait Velocity (cm/s)',
            'cov_cols': cov_cols,
            'var_cols': [x_col, m_col, y_col],
            'var_labels': [x_label, m_label, 'Gait Velocity (cm/s)'],
            'all_cols': list(set([x_col, m_col, y_col] + cov_cols)),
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
            'cov_cols': cov_cols,
            'var_cols': [x_col, m1_col, m2_col, y_col],
            'var_labels': [x_label, m1_label, m2_label, 'Gait Velocity (cm/s)'],
            'all_cols': list(set([x_col, m1_col, m2_col, y_col] + cov_cols)),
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

        ax.set_xlabel(label)
        ax.set_ylabel('Count')
        ax.legend(fontsize=8, loc='upper right')
        ax.set_title(label)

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

    fig.suptitle('Univariate Distributions with 3-SD Boundaries', fontsize=14, y=1.02)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_univariate.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")
    return outlier_report


# ---------------------------------------------------------------------------
# Figure 2: Bivariate scatter + Cook's D coloring
# ---------------------------------------------------------------------------
def fig_bivariate(sub, mcfg, fig_dir):
    """Scatter plots for pairwise relationships, colored by Cook's D."""
    pairs = mcfg['pairs']
    n_pairs = len(pairs)

    if n_pairs <= 3:
        fig, axes = plt.subplots(1, n_pairs, figsize=(5 * n_pairs, 4.8))
    else:
        # 2x2 for serial (4 pairs)
        fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
        axes = axes.flatten()

    if n_pairs == 1:
        axes = [axes]

    for ax, (xcol, ycol, title) in zip(axes, pairs):
        xv = sub[xcol].values
        yv = sub[ycol].values
        n = len(xv)

        ones = np.ones(n)
        X = np.column_stack([ones, xv])
        _, _, _, cooks_d, _ = ols_with_diagnostics(X, yv)

        slope, intercept, r_value, p_value, _ = stats.linregress(xv, yv)
        xline = np.linspace(xv.min(), xv.max(), 100)
        yline = intercept + slope * xline

        sc = ax.scatter(xv, yv, c=cooks_d, cmap='YlOrRd', s=30, alpha=0.8,
                        edgecolors='gray', linewidths=0.3, zorder=3)
        ax.plot(xline, yline, 'k-', lw=1.5, alpha=0.7, zorder=2)

        top3 = np.argsort(cooks_d)[-3:]
        for idx in top3:
            ax.annotate(f'{idx}', (xv[idx], yv[idx]),
                        fontsize=8, color='firebrick', fontweight='bold',
                        xytext=(5, 5), textcoords='offset points')

        ax.set_xlabel(xcol.replace('_', ' ').title())
        ax.set_ylabel(ycol.replace('_', ' ').title())
        ax.set_title(f'{title}\nr={r_value:.3f}, p={p_value:.3f}', fontsize=11)
        plt.colorbar(sc, ax=ax, label="Cook's D", fraction=0.046, pad=0.04)

    fig.suptitle('Bivariate Relationships Colored by Cook\'s Distance', fontsize=14, y=1.03)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_bivariate.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Figure 3: Cook's D for the b-path regression
# ---------------------------------------------------------------------------
def fig_cooks_distance(sub, mcfg, fig_dir):
    """Cook's D bar plot for the full b-path regression."""
    n = len(sub)
    ones = np.ones(n)

    # Build design matrix: intercept + model predictors + covariates
    pred_arrays = [ones]
    for col in mcfg['bpath_cols']:
        pred_arrays.append(sub[col].values)
    for col in mcfg['cov_cols']:
        pred_arrays.append(sub[col].values)
    X = np.column_stack(pred_arrays)
    y = sub[mcfg['y_col']].values

    _, _, _, cooks_d, _ = ols_with_diagnostics(X, y)
    threshold = 4.0 / n

    sorted_idx = np.argsort(cooks_d)[::-1]
    sorted_d = cooks_d[sorted_idx]

    flagged_mask = cooks_d > threshold
    flagged_indices = np.where(flagged_mask)[0]

    fig, ax = plt.subplots(figsize=(12, 5))

    colors = ['firebrick' if sorted_d[i] > threshold else 'steelblue'
              for i in range(len(sorted_d))]
    ax.bar(range(len(sorted_d)), sorted_d, color=colors, width=1.0,
           edgecolor='none', alpha=0.8)
    ax.axhline(threshold, color='firebrick', ls='--', lw=1.5,
               label=f'4/N = {threshold:.4f}')

    above = [(i, sorted_d[i], sorted_idx[i]) for i in range(len(sorted_d)) if sorted_d[i] > threshold]
    for rank, (i, d_val, obs_idx) in enumerate(above):
        y_offset = 8 + (rank % 2) * 10
        ax.annotate(f'#{obs_idx}', (i, d_val),
                    fontsize=8, ha='center', va='bottom',
                    color='firebrick', fontweight='bold',
                    xytext=(0, y_offset), textcoords='offset points',
                    arrowprops=dict(arrowstyle='-', color='firebrick',
                                    lw=0.5, alpha=0.5))

    ax.set_xlabel('Observation (sorted by Cook\'s D)')
    ax.set_ylabel('Cook\'s Distance')
    ax.set_title(
        f"Cook's Distance: {mcfg['bpath_title']}\n"
        f'{len(flagged_indices)} observations above 4/N threshold',
        fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_cooks_distance.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")
    return flagged_indices, cooks_d, threshold


# ---------------------------------------------------------------------------
# Mediation wrappers for sensitivity analysis
# ---------------------------------------------------------------------------
def _compute_indirect(analysis, arrays):
    """Compute the target indirect effect for a given analysis type.

    Parameters:
        analysis: str, one of 'twopart', 'standard', 'serial'
        arrays: dict with numpy arrays (x, m, y, cov) or (x, m1, m2, y, cov)

    Returns:
        float or None if model fails
    """
    if analysis == 'twopart':
        res = twopart_mediation_no_mod(
            arrays['x'], arrays['m'], arrays['y'], arrays['cov'], arrays['cov'])
        if res is None:
            return None
        return res[7]  # indirect

    elif analysis == 'standard':
        res = standard_mediation(
            arrays['x'], arrays['m'], arrays['y'], arrays['cov'])
        return res[3]  # indirect

    elif analysis == 'serial':
        res = serial_mediation(
            arrays['x'], arrays['m1'], arrays['m2'], arrays['y'], arrays['cov'])
        if res is None:
            return None
        return res[11]  # ind2 (serial path)


def _extract_arrays(sub, mcfg):
    """Extract numpy arrays from the dataframe based on analysis type."""
    cov = sub[mcfg['cov_cols']].values.astype(float)
    if mcfg['analysis'] == 'serial':
        return {
            'x': sub[mcfg['x_col']].values.astype(float),
            'm1': sub[mcfg['m1_col']].values.astype(float),
            'm2': sub[mcfg['m2_col']].values.astype(float),
            'y': sub[mcfg['y_col']].values.astype(float),
            'cov': cov,
        }
    else:
        return {
            'x': sub[mcfg['x_col']].values.astype(float),
            'm': sub[mcfg['m_col']].values.astype(float),
            'y': sub[mcfg['y_col']].values.astype(float),
            'cov': cov,
        }


def _subset_arrays(arrays, idx):
    """Return a new arrays dict with only the given indices."""
    return {k: v[idx] for k, v in arrays.items()}


def _drop_obs_label(mcfg, sub, drop_idx):
    """Build a descriptive label for a dropped observation."""
    if mcfg['analysis'] == 'twopart':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m_val = sub[mcfg['m_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = mcfg['x_label'].split(':')[0].strip() if ':' in mcfg['x_label'] else mcfg['x_label']
        m_short = mcfg['m_label'].split(':')[0].strip() if ':' in mcfg['m_label'] else mcfg['m_label']
        return f'Drop #{drop_idx} ({x_short}={x_val:.0f}, {m_short}={m_val:.0f}, Gait={y_val:.0f})'

    elif mcfg['analysis'] == 'standard':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m_val = sub[mcfg['m_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = mcfg['x_label'].split(':')[0].strip() if ':' in mcfg['x_label'] else mcfg['x_label']
        m_short = mcfg['m_label'].split(':')[0].strip() if ':' in mcfg['m_label'] else mcfg['m_label']
        return f'Drop #{drop_idx} ({x_short}={x_val:.0f}, {m_short}={m_val:.0f}, Gait={y_val:.0f})'

    elif mcfg['analysis'] == 'serial':
        x_val = sub[mcfg['x_col']].iloc[drop_idx]
        m1_val = sub[mcfg['m1_col']].iloc[drop_idx]
        m2_val = sub[mcfg['m2_col']].iloc[drop_idx]
        y_val = sub[mcfg['y_col']].iloc[drop_idx]
        x_short = mcfg['x_label'].split(':')[0].strip() if ':' in mcfg['x_label'] else mcfg['x_label']
        return f'Drop #{drop_idx} ({x_short}={x_val:.0f}, M1={m1_val:.0f}, M2={m2_val:.0f}, Gait={y_val:.0f})'


# ---------------------------------------------------------------------------
# Figure 4: Sensitivity — leave-one-out for each Cook's D outlier
# ---------------------------------------------------------------------------
def fig_sensitivity(sub, mcfg, flagged_indices, fig_dir, n_boot=5000):
    """Forest plot: indirect effect with vs without each flagged outlier."""
    seed = 42
    np.random.seed(seed)
    analysis = mcfg['analysis']

    arrays_full = _extract_arrays(sub, mcfg)
    n_full = len(sub)

    # Indirect effect label depends on analysis type
    if analysis == 'twopart':
        effect_label = 'Indirect Effect (ab)'
        effect_name = 'Two-Part Mediation Indirect Effect'
    elif analysis == 'standard':
        effect_label = 'Indirect Effect (ab)'
        effect_name = 'Standard Mediation Indirect Effect'
    elif analysis == 'serial':
        effect_label = 'Serial Indirect Effect (ind2)'
        effect_name = 'Serial Mediation ind2 (X\u2192M1\u2192M2\u2192Y)'

    # --- Full-sample estimate with bootstrap CI ---
    print("  Computing full-sample mediation with bootstrap...")
    indirect_full = _compute_indirect(analysis, arrays_full)
    if indirect_full is None:
        print("  ERROR: Full-sample model failed")
        return []

    # Jackknife for full sample
    jack_full = np.zeros(n_full)
    for i in range(n_full):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n_full)])
        val = _compute_indirect(analysis, _subset_arrays(arrays_full, idx))
        jack_full[i] = val if val is not None else indirect_full

    # Bootstrap for full sample
    boot_full = np.zeros(n_boot)
    n_failed = 0
    for i in range(n_boot):
        idx = np.random.randint(0, n_full, size=n_full)
        val = _compute_indirect(analysis, _subset_arrays(arrays_full, idx))
        if val is not None:
            boot_full[i] = val
        else:
            boot_full[i] = 0.0
            n_failed += 1

    ci_full = bca_ci(boot_full, indirect_full, jack_full)
    p_full = bca_pvalue(boot_full, indirect_full, jack_full)

    results = [{
        'label': f'Full sample (N={n_full})',
        'indirect': indirect_full,
        'ci_lo': ci_full[0],
        'ci_hi': ci_full[1],
        'p': p_full,
        'idx': None,
    }]

    # --- Leave-one-out for each flagged outlier ---
    for drop_idx in sorted(flagged_indices):
        print(f"  Leave-one-out: dropping index {drop_idx}...")
        np.random.seed(seed)
        keep = np.concatenate([np.arange(0, drop_idx), np.arange(drop_idx + 1, n_full)])
        arrays_loo = _subset_arrays(arrays_full, keep)
        n_loo = len(keep)

        indirect_loo = _compute_indirect(analysis, arrays_loo)
        if indirect_loo is None:
            print(f"    Skipped (model failed)")
            continue

        # Jackknife
        jack_loo = np.zeros(n_loo)
        for i in range(n_loo):
            idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n_loo)])
            val = _compute_indirect(analysis, _subset_arrays(arrays_loo, idx))
            jack_loo[i] = val if val is not None else indirect_loo

        # Bootstrap
        boot_loo = np.zeros(n_boot)
        for i in range(n_boot):
            idx = np.random.randint(0, n_loo, size=n_loo)
            val = _compute_indirect(analysis, _subset_arrays(arrays_loo, idx))
            if val is not None:
                boot_loo[i] = val
            else:
                boot_loo[i] = 0.0

        ci_loo = bca_ci(boot_loo, indirect_loo, jack_loo)
        p_loo = bca_pvalue(boot_loo, indirect_loo, jack_loo)

        label = _drop_obs_label(mcfg, sub, drop_idx)
        results.append({
            'label': label,
            'indirect': indirect_loo,
            'ci_lo': ci_loo[0],
            'ci_hi': ci_loo[1],
            'p': p_loo,
            'idx': drop_idx,
        })

    # --- Plot ---
    n_res = len(results)
    fig, ax = plt.subplots(figsize=(9, max(4, 1.0 + 0.6 * n_res)))
    y_positions = np.arange(n_res)[::-1]

    for i, res in enumerate(results):
        color = 'black' if res['idx'] is None else 'steelblue'
        lw = 2.5 if res['idx'] is None else 1.5
        ms = 9 if res['idx'] is None else 7
        y_pos = y_positions[i]

        ax.plot(res['indirect'], y_pos, 'o', color=color, markersize=ms, zorder=5)
        ax.hlines(y_pos, res['ci_lo'], res['ci_hi'], color=color, linewidth=lw, zorder=4)
        p_str = f"p={res['p']:.3f}" if res['p'] >= 0.001 else f"p<0.001"
        ax.annotate(f"  ab={res['indirect']:.3f} [{res['ci_lo']:.3f}, {res['ci_hi']:.3f}] {p_str}",
                    (res['ci_hi'], y_pos), fontsize=8, va='center',
                    xytext=(5, 0), textcoords='offset points')

    ax.axvline(0, color='gray', ls='--', lw=0.8, zorder=1)
    ax.axvline(indirect_full, color='black', ls=':', lw=0.8, alpha=0.5, zorder=1)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r['label'] for r in results])
    ax.set_xlabel(effect_label)
    ax.set_title(
        f'Sensitivity Analysis: {effect_name}\n{mcfg["title_str"]}',
        fontsize=13)
    plt.tight_layout()
    outpath = os.path.join(fig_dir, 'fig_sensitivity.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")
    return results


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------
def print_summary(sub, mcfg, outlier_3sd, flagged_indices, cooks_d, threshold, sensitivity_results):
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

    # Cook's D outliers
    print(f"\n  Cook's D Outliers (threshold = 4/N = {threshold:.4f}):")
    print(f"  {len(flagged_indices)} observations flagged")
    if len(flagged_indices) > 0:
        header_cols = mcfg['var_cols']
        header_labels = [l[:10] for l in mcfg['var_labels']]
        hdr = f"  {'Index':<8} {'Cook D':>8}"
        for lbl in header_labels:
            hdr += f" {lbl:>10}"
        hdr += f" {'Age':>6} {'Sex':>5}"
        print(hdr)
        print(f"  {'-'*8} {'-'*8}" + f" {'-'*10}" * len(header_labels) + f" {'-'*6} {'-'*5}")
        for idx in sorted(flagged_indices):
            row = sub.iloc[idx]
            sex_label = 'F' if row['demo_gender'] == 2 else 'M'
            line = f"  {idx:<8} {cooks_d[idx]:>8.4f}"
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
  twopart   Two-part mediation: Sleep -> Pain -> Gait (models 0-23)
  standard  Standard mediation: Pain -> Cognition -> Gait (models 0-14)
  serial    Serial mediation: Sleep -> Pain -> Cognition -> Gait (models 0-119)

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

    args = parser.parse_args()

    # Default data path
    data_path = args.data or os.path.join(os.path.dirname(SCRIPT_DIR), 'data', 'dataset.csv')

    # Output directory: figures/{analysis}_{model:03d}/
    fig_dir = os.path.join(SCRIPT_DIR, 'figures', f'{args.analysis}_{args.model:03d}')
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

    # Figure 2: Bivariate scatter plots
    print("\nFigure 2: Bivariate scatter plots...")
    fig_bivariate(sub, mcfg, fig_dir)

    # Figure 3: Cook's Distance
    print("\nFigure 3: Cook's Distance (b-path regression)...")
    flagged_indices, cooks_d, threshold = fig_cooks_distance(sub, mcfg, fig_dir)

    # Figure 4: Sensitivity analysis
    print(f"\nFigure 4: Sensitivity analysis ({len(flagged_indices)} outliers to test)...")
    sensitivity_results = fig_sensitivity(sub, mcfg, flagged_indices, fig_dir, n_boot=args.n_boot)

    # Text summary
    print_summary(sub, mcfg, outlier_3sd, flagged_indices, cooks_d, threshold, sensitivity_results)


if __name__ == '__main__':
    main()
