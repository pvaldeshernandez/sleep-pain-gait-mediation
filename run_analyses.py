#!/usr/bin/env python3
"""
Behavioral mediation analyses for sleep, pain, cognition, and gait.

Reproduces all results from:
  Valdes-Hernandez et al. — Sleep → Pain → Gait mediation study (UPBEAT project)

Usage:
  python run_analyses.py --data data.csv                      # runs everything
  python run_analyses.py --data data.csv --analysis twopart   # one analysis
  python run_analyses.py --data data.csv --outdir results/    # custom output
  python run_analyses.py --data data.csv --n-boot 100         # quick test

Analyses:
  1. twopart       — Two-part mediation: Sleep → Pain → Gait (24 models)
  2. standard      — Standard mediation: Pain → Cognition → Gait (15 models)
  3. serial        — Serial mediation: Sleep → Pain → Cognition → Gait (120 models)
  4. cogmod_bpath  — Moderated mediation: cognition moderates Pain → Gait (168 models)
  5. cogmod_apath  — Moderated mediation: cognition moderates Sleep → Pain (120 models)
  6. sleep_cog_gait — Standard mediation: Sleep → Cognition → Gait (56 models)
  7. summary_table — Word document summarizing FDR-significant results

Statistical code is kept verbatim from the scripts that produced the paper's
results. Only hardcoded paths and SLURM patterns have been removed.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# CONFIGURATION — edit column names to match your dataset
# ============================================================

COLUMN_CONFIG = {
    'subject_id': 'subject_id',
    'gait_velocity': 'gait_velocity',
    'age': 'demo_age',
    'sex': 'demo_gender',
    'sleep_vars': {
        'PSQI Total': 'psqi_total',
        'C1: Sleep Quality': 'psqi_C1_sleep_quality',
        'C2: Sleep Latency': 'psqi_C2_sleep_latency',
        'C3: Sleep Duration': 'psqi_C3_sleep_duration',
        'C4: Sleep Efficiency': 'psqi_C4_sleep_efficiency',
        'C5: Sleep Disturbances': 'psqi_C5_sleep_disturbances',
        'C6: Sleep Medication': 'psqi_C6_sleep_medication',
        'C7: Daytime Dysfunction': 'psqi_C7_daytime_dysfunction',
    },
    'pain_vars': {
        'WOMAC Pain': 'womac_pain',
        'GCPS Intensity': 'gcps_intensity',
        'GCPS Disability': 'gcps_disability',
    },
    'cog_vars': {
        'Trail A': 'bp_trail_a',
        'Trail B': 'bp_trail_b',
        'Stroop Color-Word': 'bp_stroop_colorword_items',
        'Stroop Interference': 'stroop_interference',
        'Ruff Total Unique': 'ruff_total_unique',
    },
    'cog_raw_cols': ['bp_trail_a', 'bp_trail_b',
                     'bp_stroop_color_items', 'bp_stroop_colorword_items',
                     'bp_ruff_unique1', 'bp_ruff_unique2', 'bp_ruff_unique3',
                     'bp_ruff_unique4', 'bp_ruff_unique5'],
    'sentinel_values': [-88, -99],
}


# ============================================================
# DATA LOADING AND CLEANING
# ============================================================

def load_and_prepare(data_path):
    """Load CSV, derive cognitive composites, clean sentinel values."""
    df = pd.read_csv(data_path)

    # Derive Stroop Interference
    if 'bp_stroop_color_items' in df.columns and 'bp_stroop_colorword_items' in df.columns:
        df['stroop_interference'] = df['bp_stroop_color_items'] - df['bp_stroop_colorword_items']

    # Derive Ruff Total Unique
    ruff_cols = ['bp_ruff_unique1', 'bp_ruff_unique2', 'bp_ruff_unique3',
                 'bp_ruff_unique4', 'bp_ruff_unique5']
    if all(c in df.columns for c in ruff_cols):
        df['ruff_total_unique'] = df[ruff_cols].sum(axis=1, min_count=5)

    # Clean sentinel values across all analysis columns
    cfg = COLUMN_CONFIG
    all_cols = ([cfg['gait_velocity'], cfg['age'], cfg['sex']] +
                list(cfg['sleep_vars'].values()) +
                list(cfg['pain_vars'].values()) +
                list(cfg['cog_vars'].values()) +
                cfg['cog_raw_cols'])
    for col in all_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df.loc[df[col].isin(cfg['sentinel_values']), col] = np.nan

    return df


def compute_pca(df):
    """Compute cognition PC1 and PC2 from Trail A, Trail B, Stroop CW, Ruff."""
    from sklearn.preprocessing import StandardScaler
    from numpy.linalg import eigh

    pca_vars = ['bp_trail_a', 'bp_trail_b', 'bp_stroop_colorword_items', 'ruff_total_unique']
    if not all(c in df.columns for c in pca_vars):
        print("  WARNING: PCA variables not found in data, skipping PCA.")
        return df

    pca_raw = df[pca_vars].copy()
    for col in pca_vars:
        pca_raw[col] = pd.to_numeric(pca_raw[col], errors='coerce')
        pca_raw.loc[pca_raw[col].isin(COLUMN_CONFIG['sentinel_values']), col] = np.nan
    pca_sub = pca_raw.dropna()
    pca_idx = pca_sub.index

    # Flip Trail A, Trail B so higher = better
    pca_aligned = pca_sub.copy()
    pca_aligned['bp_trail_a'] = -pca_aligned['bp_trail_a']
    pca_aligned['bp_trail_b'] = -pca_aligned['bp_trail_b']

    scaler = StandardScaler()
    Zs = scaler.fit_transform(pca_aligned)
    corr = np.corrcoef(Zs, rowvar=False)
    eigenvalues, eigenvectors = eigh(corr)
    idx_sort = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx_sort]
    eigenvectors = eigenvectors[:, idx_sort]

    # PC1: general cognition (positive = better on all tests)
    pc1_loadings = eigenvectors[:, 0].copy()
    if np.mean(pc1_loadings[2:4]) < 0:
        pc1_loadings = -pc1_loadings
    pc1_scores = Zs @ pc1_loadings
    df['cog_pc1'] = np.nan
    df.loc[pca_idx, 'cog_pc1'] = pc1_scores

    # PC2: speed vs fluency (positive = better Ruff/Stroop, slower Trail A)
    pc2_loadings = eigenvectors[:, 1].copy()
    if pc2_loadings[3] < 0:
        pc2_loadings = -pc2_loadings
    pc2_scores = Zs @ pc2_loadings
    df['cog_pc2'] = np.nan
    df.loc[pca_idx, 'cog_pc2'] = pc2_scores

    print(f"  PCA: PC1={eigenvalues[0]/sum(eigenvalues)*100:.1f}%, "
          f"PC2={eigenvalues[1]/sum(eigenvalues)*100:.1f}%, N={len(pca_idx)}")
    return df


# ============================================================
# SHARED STATISTICAL FUNCTIONS
# ============================================================

def ols_beta(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def logistic_coefs(X, y_binary):
    def neg_ll(beta):
        z = X @ beta
        z = np.clip(z, -500, 500)
        ll = np.sum(y_binary * z - np.log(1 + np.exp(z)))
        return -ll
    k = X.shape[1]
    res = minimize(neg_ll, np.zeros(k), method='BFGS', options={'maxiter': 1000})
    return res.x


def bca_ci(boot_stats, original_stat, jackknife_stats, alpha=0.05):
    boot_stats = np.array(boot_stats)
    n_boot = len(boot_stats)
    prop_less = np.mean(boot_stats < original_stat)
    if prop_less == 0:
        prop_less = 1 / (2 * n_boot)
    elif prop_less == 1:
        prop_less = 1 - 1 / (2 * n_boot)
    z0 = stats.norm.ppf(prop_less)
    jack = np.array(jackknife_stats)
    jack_mean = np.mean(jack)
    diffs = jack_mean - jack
    a_hat = np.sum(diffs ** 3) / (6 * (np.sum(diffs ** 2)) ** 1.5) if np.sum(diffs ** 2) > 0 else 0
    z_alpha_lo = stats.norm.ppf(alpha / 2)
    z_alpha_hi = stats.norm.ppf(1 - alpha / 2)
    alpha1 = stats.norm.cdf(z0 + (z0 + z_alpha_lo) / (1 - a_hat * (z0 + z_alpha_lo)))
    alpha2 = stats.norm.cdf(z0 + (z0 + z_alpha_hi) / (1 - a_hat * (z0 + z_alpha_hi)))
    alpha1 = np.clip(alpha1, 0.5 / n_boot, 1 - 0.5 / n_boot)
    alpha2 = np.clip(alpha2, 0.5 / n_boot, 1 - 0.5 / n_boot)
    lo = np.percentile(boot_stats, alpha1 * 100)
    hi = np.percentile(boot_stats, alpha2 * 100)
    return lo, hi


def bca_pvalue(boot_stats, original_stat, jackknife_stats, n_alpha=1000000):
    boot_stats = np.array(boot_stats)
    n_boot = len(boot_stats)
    prop_less = np.mean(boot_stats < original_stat)
    if prop_less == 0:
        prop_less = 1 / (2 * n_boot)
    elif prop_less == 1:
        prop_less = 1 - 1 / (2 * n_boot)
    z0 = stats.norm.ppf(prop_less)
    jack = np.array(jackknife_stats)
    jack_mean = np.mean(jack)
    diffs = jack_mean - jack
    sum_sq = np.sum(diffs ** 2)
    a_hat = np.sum(diffs ** 3) / (6 * sum_sq ** 1.5) if sum_sq > 0 else 0
    sorted_boot = np.sort(boot_stats)
    alphas = np.linspace(1e-7, 1.0, n_alpha)
    z_lo = stats.norm.ppf(alphas / 2)
    z_hi = stats.norm.ppf(1 - alphas / 2)
    denom_lo = 1 - a_hat * (z0 + z_lo)
    denom_hi = 1 - a_hat * (z0 + z_hi)
    denom_lo = np.where(np.abs(denom_lo) < 1e-10, 1e-10 * np.sign(denom_lo + 1e-20), denom_lo)
    denom_hi = np.where(np.abs(denom_hi) < 1e-10, 1e-10 * np.sign(denom_hi + 1e-20), denom_hi)
    adj_lo = stats.norm.cdf(z0 + (z0 + z_lo) / denom_lo)
    adj_hi = stats.norm.cdf(z0 + (z0 + z_hi) / denom_hi)
    adj_lo = np.clip(adj_lo, 0.5 / n_boot, 1 - 0.5 / n_boot)
    adj_hi = np.clip(adj_hi, 0.5 / n_boot, 1 - 0.5 / n_boot)
    idx_lo = np.clip((adj_lo * n_boot).astype(int), 0, n_boot - 1)
    idx_hi = np.clip((adj_hi * n_boot).astype(int), 0, n_boot - 1)
    ci_lo_vals = sorted_boot[idx_lo]
    ci_hi_vals = sorted_boot[idx_hi]
    excludes_zero = (ci_lo_vals > 0) | (ci_hi_vals < 0)
    if not np.any(excludes_zero):
        return 1.0
    return alphas[excludes_zero][0]


def bh_fdr(pvals):
    n = len(pvals)
    idx = np.argsort(pvals)
    sorted_p = pvals[idx]
    bh = np.zeros(n)
    for i in range(n):
        bh[i] = sorted_p[i] * n / (i + 1)
    for i in range(n - 2, -1, -1):
        bh[i] = min(bh[i], bh[i + 1])
    bh = np.minimum(bh, 1.0)
    fdr = np.zeros(n)
    for i in range(n):
        fdr[idx[i]] = bh[i]
    return fdr


# ============================================================
# ANALYSIS 1: Two-Part Mediation — Sleep → Pain → Gait
# ============================================================

def twopart_mediation_no_mod(x, m, y, cov_m, cov_y):
    """No moderator version."""
    n = len(x)
    ones = np.ones(n)
    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos

    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic
    X_logit = np.column_stack([ones, x, cov_m])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]

    p_pain = m_binary.mean()

    # Part 2: linear among M>0
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov_m[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]

    e_m_pos = m[mask].mean()

    # b-path: Y ~ 1 + X + M + cov_y  (no Z moderator)
    Xb = np.column_stack([ones, x, m, cov_y])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]

    dEdX = g1 * e_m_pos + p_pain * a1
    indirect = dEdX * b1

    return g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect


def run_twopart_mediation(df, outdir, n_boot, seed):
    """Analysis 1: Two-part mediation Sleep → Pain → Gait (24 models)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 1: Two-Part Mediation — Sleep → Pain → Gait")
    print("=" * 70)

    np.random.seed(seed)
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    n_alpha = 1000000

    results = []
    for x_label, x_col_name in sleep_vars:
        for m_label, m_col_name in pain_vars:
            print(f'  {x_label} -> {m_label} ...', flush=True)
            cols = list(set([x_col_name, m_col_name, y_col] + cov_cols))
            sub = df[cols].dropna()
            n = len(sub)
            if n < 30:
                continue

            x = sub[x_col_name].values.astype(float)
            m = sub[m_col_name].values.astype(float)
            y = sub[y_col].values.astype(float)
            cov_m = sub[cov_cols].values.astype(float)
            cov_y = sub[cov_cols].values.astype(float)

            orig = twopart_mediation_no_mod(x, m, y, cov_m, cov_y)
            if orig is None:
                continue
            g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect = orig

            # Jackknife
            jack_ind = np.zeros(n)
            for i in range(n):
                idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                res_j = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
                if res_j is None:
                    jack_ind[i] = indirect
                else:
                    jack_ind[i] = res_j[7]

            # Bootstrap
            boot_ind = np.zeros(n_boot)
            n_failed = 0
            for i in range(n_boot):
                idx = np.random.randint(0, n, size=n)
                res_i = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
                if res_i is None:
                    boot_ind[i] = 0.0
                    n_failed += 1
                else:
                    boot_ind[i] = res_i[7]

            if n_failed > n_boot * 0.1:
                continue

            ci = bca_ci(boot_ind, indirect, jack_ind)
            p = bca_pvalue(boot_ind, indirect, jack_ind, n_alpha)

            results.append({
                'Sleep_X': x_label, 'Pain_M': m_label,
                'N': n, 'n_pain': int((m > 0).sum()), 'n_zero': int((m == 0).sum()),
                'g1': g1, 'a1': a1, 'b1': b1, 'c_prime': c_prime,
                'p_pain': p_pain, 'e_m_pos': e_m_pos, 'dEdX': dEdX,
                'indirect': indirect, 'ci_lo': ci[0], 'ci_hi': ci[1], 'p': p,
                'n_boot_failed': n_failed,
            })

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR: family = PSQI vs Components
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    rdf['FDR'] = np.nan
    for fam, grp in rdf.groupby('sleep_group'):
        fdr = bh_fdr(grp['p'].values)
        rdf.loc[grp.index, 'FDR'] = fdr

    outpath = os.path.join(outdir, 'twopart_mediation_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig = (rdf['p'] < 0.05).sum()
    n_fdr = (rdf['FDR'] < 0.05).sum()
    print(f"\n  Indirect: {n_sig}/{len(rdf)} uncorrected, {n_fdr}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 2: Standard Mediation — Pain → Cognition → Gait
# ============================================================

def standard_mediation(x, m, y, cov):
    n = len(x)
    ones = np.ones(n)
    Xa = np.column_stack([ones, x, cov])
    beta_a = ols_beta(Xa, m)
    a1 = beta_a[1]
    Xb = np.column_stack([ones, x, m, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]
    indirect = a1 * b1
    return a1, b1, c_prime, indirect


def _run_standard_mediation_model(x_col, m_col, y_col, cov_cols, df, n_boot, n_alpha):
    """Run a single standard mediation model with BCa bootstrap."""
    cols = list(set([x_col, m_col, y_col] + cov_cols))
    sub = df[cols].dropna()
    n = len(sub)
    if n < 30:
        return None

    x = sub[x_col].values.astype(float)
    m = sub[m_col].values.astype(float)
    y = sub[y_col].values.astype(float)
    cov = sub[cov_cols].values.astype(float)

    orig = standard_mediation(x, m, y, cov)
    a1, b1, c_prime, indirect = orig

    # Jackknife
    jack_ind = np.zeros(n)
    for i in range(n):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        res_j = standard_mediation(x[idx], m[idx], y[idx], cov[idx])
        jack_ind[i] = res_j[3]

    # Bootstrap
    boot_ind = np.zeros(n_boot)
    for i in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        res_i = standard_mediation(x[idx], m[idx], y[idx], cov[idx])
        boot_ind[i] = res_i[3]

    ci = bca_ci(boot_ind, indirect, jack_ind)
    p = bca_pvalue(boot_ind, indirect, jack_ind, n_alpha)

    return {
        'N': n, 'a1': a1, 'b1': b1, 'c_prime': c_prime,
        'indirect': indirect, 'ci_lo': ci[0], 'ci_hi': ci[1], 'p': p,
    }


def run_standard_mediation(df, outdir, n_boot, seed):
    """Analysis 2: Pain → Cognition → Gait (15 models)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 2: Standard Mediation — Pain → Cognition → Gait")
    print("=" * 70)

    np.random.seed(seed)
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())
    n_alpha = 1000000

    results = []
    for x_label, x_col_name in pain_vars:
        for m_label, m_col_name in cog_vars:
            print(f'  {x_label} -> {m_label} ...', flush=True)
            res = _run_standard_mediation_model(
                x_col_name, m_col_name, y_col, cov_cols, df, n_boot, n_alpha)
            if res:
                results.append({'Pain_X': x_label, 'Cog_M': m_label,
                                'cog_col': m_col_name, **res})

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    rdf['FDR'] = bh_fdr(rdf['p'].values)

    outpath = os.path.join(outdir, 'standard_mediation_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig = (rdf['p'] < 0.05).sum()
    n_fdr = (rdf['FDR'] < 0.05).sum()
    print(f"\n  Indirect: {n_sig}/{len(rdf)} uncorrected, {n_fdr}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 3: Serial Mediation — Sleep → Pain → Cognition → Gait
# ============================================================

def serial_mediation(x, m1, m2, y, cov):
    """
    Two-part for M1 (pain), standard OLS for M2 (cognition) and Y (gait).
    Returns all path coefficients and three indirect effects.
    """
    n = len(x)
    ones = np.ones(n)

    # --- Two-part a-path for M1 (pain) ---
    m1_binary = (m1 > 0).astype(float)
    n_pos = int(m1_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic P(M1>0) ~ X + cov
    X_logit = np.column_stack([ones, x, cov])
    gamma = logistic_coefs(X_logit, m1_binary)
    g1 = gamma[1]
    p_pain = m1_binary.mean()

    # Part 2: linear M1|M1>0 ~ X + cov
    mask = m1 > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m1[mask])
    a1 = beta_a[1]
    e_m1_pos = m1[mask].mean()

    # dEdX = effect of X on E(M1)
    dEdX = g1 * e_m1_pos + p_pain * a1

    # --- M2 path: M2 ~ X + M1 + cov ---
    Xm2 = np.column_stack([ones, x, m1, cov])
    beta_m2 = ols_beta(Xm2, m2)
    a2 = beta_m2[1]    # X -> M2 (direct, bypassing M1)
    d21 = beta_m2[2]   # M1 -> M2

    # --- b-path: Y ~ X + M1 + M2 + cov ---
    Xb = np.column_stack([ones, x, m1, m2, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]  # X -> Y (direct)
    b1 = beta_b[2]       # M1 -> Y
    b2 = beta_b[3]       # M2 -> Y

    # --- Indirect effects ---
    ind1 = dEdX * b1              # X -> M1 -> Y
    ind2 = dEdX * d21 * b2        # X -> M1 -> M2 -> Y (serial)
    ind3 = a2 * b2                # X -> M2 -> Y
    total_ind = ind1 + ind2 + ind3
    ind4 = d21 * b2               # M1 -> M2 -> Y (pain -> cog -> gait)
    ind5 = dEdX * d21             # X -> M1 -> M2 (sleep -> pain -> cog)

    return (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
            ind1, ind2, ind3, total_ind, ind4, ind5)


def run_serial_mediation(df, outdir, n_boot, seed):
    """Analysis 3: Sleep → Pain → Cognition → Gait (120 models)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 3: Serial Mediation — Sleep → Pain → Cognition → Gait")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())
    n_alpha = 1000000

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)
        for m1_label, m1_col_name in pain_vars:
            for m2_label, m2_col_name in cog_vars:
                print(f'  {x_label} -> {m1_label} -> {m2_label} ...', flush=True)
                cols = list(set([x_col_name, m1_col_name, m2_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)
                m1 = sub[m1_col_name].values.astype(float)
                m2 = sub[m2_col_name].values.astype(float)
                y = sub[y_col].values.astype(float)
                cov = sub[cov_cols].values.astype(float)

                orig = serial_mediation(x, m1, m2, y, cov)
                if orig is None:
                    continue
                (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
                 ind1, ind2, ind3, total_ind, ind4, ind5) = orig

                # Jackknife
                ind_keys = ['ind1', 'ind2', 'ind3', 'total', 'ind4', 'ind5']
                jack = {k: np.zeros(n) for k in ind_keys}
                for i in range(n):
                    idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                    res_j = serial_mediation(x[idx], m1[idx], m2[idx], y[idx], cov[idx])
                    if res_j is None:
                        jack['ind1'][i] = ind1
                        jack['ind2'][i] = ind2
                        jack['ind3'][i] = ind3
                        jack['total'][i] = total_ind
                        jack['ind4'][i] = ind4
                        jack['ind5'][i] = ind5
                    else:
                        jack['ind1'][i] = res_j[10]
                        jack['ind2'][i] = res_j[11]
                        jack['ind3'][i] = res_j[12]
                        jack['total'][i] = res_j[13]
                        jack['ind4'][i] = res_j[14]
                        jack['ind5'][i] = res_j[15]

                # Bootstrap
                boot = {k: np.zeros(n_boot) for k in ind_keys}
                n_failed = 0
                for i in range(n_boot):
                    idx = np.random.randint(0, n, size=n)
                    res_i = serial_mediation(x[idx], m1[idx], m2[idx], y[idx], cov[idx])
                    if res_i is None:
                        for k in boot:
                            boot[k][i] = 0.0
                        n_failed += 1
                    else:
                        boot['ind1'][i] = res_i[10]
                        boot['ind2'][i] = res_i[11]
                        boot['ind3'][i] = res_i[12]
                        boot['total'][i] = res_i[13]
                        boot['ind4'][i] = res_i[14]
                        boot['ind5'][i] = res_i[15]

                if n_failed > n_boot * 0.1:
                    continue

                orig_vals = {'ind1': ind1, 'ind2': ind2, 'ind3': ind3,
                             'total': total_ind, 'ind4': ind4, 'ind5': ind5}
                ci_results = {}
                p_results = {}
                for k in ind_keys:
                    ci_results[k] = bca_ci(boot[k], orig_vals[k], jack[k])
                    p_results[k] = bca_pvalue(boot[k], orig_vals[k], jack[k], n_alpha)

                results.append({
                    'Sleep_X': x_label, 'Pain_M1': m1_label, 'Cog_M2': m2_label,
                    'cog_col': m2_col_name,
                    'N': n, 'n_pain': int((m1 > 0).sum()), 'n_zero': int((m1 == 0).sum()),
                    'g1': g1, 'a1': a1, 'a2': a2, 'd21': d21, 'b1': b1, 'b2': b2, 'c_prime': c_prime,
                    'p_pain': p_pain, 'e_m1_pos': e_m1_pos, 'dEdX': dEdX,
                    'ind1': ind1, 'ind1_ci_lo': ci_results['ind1'][0], 'ind1_ci_hi': ci_results['ind1'][1], 'ind1_p': p_results['ind1'],
                    'ind2': ind2, 'ind2_ci_lo': ci_results['ind2'][0], 'ind2_ci_hi': ci_results['ind2'][1], 'ind2_p': p_results['ind2'],
                    'ind3': ind3, 'ind3_ci_lo': ci_results['ind3'][0], 'ind3_ci_hi': ci_results['ind3'][1], 'ind3_p': p_results['ind3'],
                    'total_ind': total_ind, 'total_ci_lo': ci_results['total'][0], 'total_ci_hi': ci_results['total'][1], 'total_p': p_results['total'],
                    'ind4': ind4, 'ind4_ci_lo': ci_results['ind4'][0], 'ind4_ci_hi': ci_results['ind4'][1], 'ind4_p': p_results['ind4'],
                    'ind5': ind5, 'ind5_ci_lo': ci_results['ind5'][0], 'ind5_ci_hi': ci_results['ind5'][1], 'ind5_p': p_results['ind5'],
                    'n_boot_failed': n_failed,
                })

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR for each indirect effect
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    for ind_key in ['ind1', 'ind2', 'ind3', 'total', 'ind4', 'ind5']:
        p_col = f'{ind_key}_p'
        fdr_col = f'{ind_key}_FDR'
        rdf[fdr_col] = np.nan
        for fam, grp in rdf.groupby('sleep_group'):
            fdr = bh_fdr(grp[p_col].values)
            rdf.loc[grp.index, fdr_col] = fdr

    outpath = os.path.join(outdir, 'serial_mediation_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig_ind2 = (rdf['ind2_p'] < 0.05).sum()
    n_fdr_ind2 = (rdf['ind2_FDR'] < 0.05).sum()
    print(f"\n  Serial indirect (ind2): {n_sig_ind2}/{len(rdf)} uncorrected, {n_fdr_ind2}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 4: Moderated Mediation — Cognition moderates path b
# ============================================================

def twopart_modmed(x, m, y, w, cov):
    """
    Two-part a-path + moderated b-path.
    Part 1: logistic P(M>0) ~ 1 + X + cov
    Part 2: M|M>0 ~ 1 + X + cov
    b-path: Y ~ 1 + X + M + W + M*W + cov
    """
    n = len(x)
    ones = np.ones(n)

    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic
    X_logit = np.column_stack([ones, x, cov])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]
    p_pain = m_binary.mean()

    # Part 2: linear among M>0
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]
    e_m_pos = m[mask].mean()

    # b-path: Y ~ 1 + X + M + W + M*W + cov
    mw = m * w
    Xb = np.column_stack([ones, x, m, w, mw, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]  # M
    b3 = beta_b[4]  # M*W

    dEdX = g1 * e_m_pos + p_pain * a1
    imm = dEdX * b3

    return g1, a1, b1, b3, c_prime, p_pain, e_m_pos, dEdX, imm


def run_cogmod_bpath(df, outdir, n_boot, seed):
    """Analysis 4: Cognition moderates Pain→Gait (168 models)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 4: Moderated Mediation — Cognition moderates path b")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    n_alpha = 1000000

    # Moderators include individual cog tests + PCs
    cog_moderators = list(cfg['cog_vars'].items()) + [
        ('Cognition PC1', 'cog_pc1'),
        ('Cognition PC2', 'cog_pc2'),
    ]

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)
        for w_label, w_col_name in cog_moderators:
            for m_label, m_col_name in pain_vars:
                print(f'  {x_label}: {w_label} × {m_label} ...', flush=True)
                cols = list(set([x_col_name, m_col_name, w_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)
                m = sub[m_col_name].values.astype(float)
                y = sub[y_col].values.astype(float)
                w_raw = sub[w_col_name].values.astype(float)
                cov = sub[cov_cols].values.astype(float)

                # Center W
                w = w_raw - w_raw.mean()
                w_sd = w.std(ddof=1)

                orig = twopart_modmed(x, m, y, w, cov)
                if orig is None:
                    continue
                g1, a1, b1, b3, c_prime, p_pain, e_m_pos, dEdX, imm = orig

                # Conditional indirect at W = -1SD, mean, +1SD
                w_levels = {'low (-1SD)': -w_sd, 'mean': 0.0, 'high (+1SD)': w_sd}
                cond_indirect = {}
                for wlab, wval in w_levels.items():
                    cond_indirect[wlab] = dEdX * (b1 + b3 * wval)

                # Jackknife
                jack_imm = np.zeros(n)
                jack_cind = {k: np.zeros(n) for k in w_levels}
                for i in range(n):
                    idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                    res_j = twopart_modmed(x[idx], m[idx], y[idx], w[idx], cov[idx])
                    if res_j is None:
                        jack_imm[i] = imm
                        for wlab in w_levels:
                            jack_cind[wlab][i] = cond_indirect[wlab]
                    else:
                        g1_j, a1_j, b1_j, b3_j, _, p_j, em_j, dEdX_j, imm_j = res_j
                        jack_imm[i] = imm_j
                        for wlab, wval in w_levels.items():
                            jack_cind[wlab][i] = dEdX_j * (b1_j + b3_j * wval)

                # Bootstrap
                boot_imm = np.zeros(n_boot)
                boot_cind = {k: np.zeros(n_boot) for k in w_levels}
                n_failed = 0
                for i in range(n_boot):
                    idx = np.random.randint(0, n, size=n)
                    res_i = twopart_modmed(x[idx], m[idx], y[idx], w[idx], cov[idx])
                    if res_i is None:
                        boot_imm[i] = 0.0
                        for wlab in w_levels:
                            boot_cind[wlab][i] = 0.0
                        n_failed += 1
                    else:
                        g1_i, a1_i, b1_i, b3_i, _, p_i, em_i, dEdX_i, imm_i = res_i
                        boot_imm[i] = imm_i
                        for wlab, wval in w_levels.items():
                            boot_cind[wlab][i] = dEdX_i * (b1_i + b3_i * wval)

                if n_failed > n_boot * 0.1:
                    continue

                imm_ci = bca_ci(boot_imm, imm, jack_imm)
                imm_p = bca_pvalue(boot_imm, imm, jack_imm, n_alpha)

                row = {
                    'Sleep_X': x_label, 'Pain_M': m_label, 'Cog_W': w_label,
                    'cog_col': w_col_name,
                    'N': n, 'n_pain': int((m > 0).sum()), 'n_zero': int((m == 0).sum()),
                    'g1': g1, 'a1': a1, 'b1': b1, 'b3': b3, 'c_prime': c_prime,
                    'p_pain': p_pain, 'e_m_pos': e_m_pos, 'dEdX': dEdX,
                    'IMM': imm, 'IMM_ci_lo': imm_ci[0], 'IMM_ci_hi': imm_ci[1], 'IMM_p': imm_p,
                    'n_boot_failed': n_failed,
                }
                for wlab in ['low (-1SD)', 'mean', 'high (+1SD)']:
                    ci = bca_ci(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab])
                    p = bca_pvalue(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab], n_alpha)
                    tag = wlab.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'p').replace('-', 'm')
                    row[f'indirect_{tag}'] = cond_indirect[wlab]
                    row[f'indirect_{tag}_ci_lo'] = ci[0]
                    row[f'indirect_{tag}_ci_hi'] = ci[1]
                    row[f'indirect_{tag}_p'] = p
                results.append(row)

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    rdf['IMM_FDR'] = np.nan
    for fam, grp in rdf.groupby('sleep_group'):
        fdr = bh_fdr(grp['IMM_p'].values)
        rdf.loc[grp.index, 'IMM_FDR'] = fdr

    outpath = os.path.join(outdir, 'cogmod_bpath_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig = (rdf['IMM_p'] < 0.05).sum()
    n_fdr = (rdf['IMM_FDR'] < 0.05).sum()
    print(f"\n  IMM: {n_sig}/{len(rdf)} uncorrected, {n_fdr}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 5: Moderated Mediation — Cognition moderates path a
# ============================================================

def twopart_modmed_apath(x, m, y, w, cov):
    """
    Two-part a-path with moderation + standard b-path.
    Part 1: logistic P(M>0) ~ 1 + X + W + X*W + cov
    Part 2: M|M>0 ~ 1 + X + W + X*W + cov
    b-path: Y ~ 1 + X + M + cov
    """
    n = len(x)
    ones = np.ones(n)
    xw = x * w

    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic with X*W interaction
    X_logit = np.column_stack([ones, x, w, xw, cov])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]   # X main
    g3 = gamma[3]   # X*W interaction
    p_pain = m_binary.mean()

    # Part 2: linear among M>0 with X*W interaction
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], w[mask], (x*w)[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]   # X main
    a3 = beta_a[3]   # X*W interaction
    e_m_pos = m[mask].mean()

    # b-path: Y ~ 1 + X + M + cov (no W)
    Xb = np.column_stack([ones, x, m, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]

    # dEdX at W=0 (centered)
    dEdX = g1 * e_m_pos + p_pain * a1

    # IMM = [g3*E(M|M>0) + P(M>0)*a3] * b1
    imm = (g3 * e_m_pos + p_pain * a3) * b1

    return g1, g3, a1, a3, b1, c_prime, p_pain, e_m_pos, dEdX, imm


def run_cogmod_apath(df, outdir, n_boot, seed):
    """Analysis 5: Cognition moderates Sleep→Pain (120 models)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 5: Moderated Mediation — Cognition moderates path a")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_moderators = list(cfg['cog_vars'].items())  # 5 individual tests only
    n_alpha = 1000000

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)
        for w_label, w_col_name in cog_moderators:
            for m_label, m_col_name in pain_vars:
                print(f'  {x_label}: {w_label} × {m_label} ...', flush=True)
                cols = list(set([x_col_name, m_col_name, w_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)
                m = sub[m_col_name].values.astype(float)
                y = sub[y_col].values.astype(float)
                w_raw = sub[w_col_name].values.astype(float)
                cov = sub[cov_cols].values.astype(float)

                # Center W
                w = w_raw - w_raw.mean()
                w_sd = w.std(ddof=1)

                orig = twopart_modmed_apath(x, m, y, w, cov)
                if orig is None:
                    continue
                g1, g3, a1, a3, b1, c_prime, p_pain, e_m_pos, dEdX, imm = orig

                # Conditional indirect at W = -1SD, mean, +1SD
                w_levels = {'low (-1SD)': -w_sd, 'mean': 0.0, 'high (+1SD)': w_sd}
                cond_indirect = {}
                for wlab, wval in w_levels.items():
                    dEdX_w = (g1 + g3 * wval) * e_m_pos + p_pain * (a1 + a3 * wval)
                    cond_indirect[wlab] = dEdX_w * b1

                # Jackknife
                jack_imm = np.zeros(n)
                jack_cind = {k: np.zeros(n) for k in w_levels}
                for i in range(n):
                    idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                    res_j = twopart_modmed_apath(x[idx], m[idx], y[idx], w[idx], cov[idx])
                    if res_j is None:
                        jack_imm[i] = imm
                        for wlab in w_levels:
                            jack_cind[wlab][i] = cond_indirect[wlab]
                    else:
                        g1_j, g3_j, a1_j, a3_j, b1_j, _, p_j, em_j, _, imm_j = res_j
                        jack_imm[i] = imm_j
                        for wlab, wval in w_levels.items():
                            dEdX_j = (g1_j + g3_j * wval) * em_j + p_j * (a1_j + a3_j * wval)
                            jack_cind[wlab][i] = dEdX_j * b1_j

                # Bootstrap
                boot_imm = np.zeros(n_boot)
                boot_cind = {k: np.zeros(n_boot) for k in w_levels}
                n_failed = 0
                for i in range(n_boot):
                    idx = np.random.randint(0, n, size=n)
                    res_i = twopart_modmed_apath(x[idx], m[idx], y[idx], w[idx], cov[idx])
                    if res_i is None:
                        boot_imm[i] = 0.0
                        for wlab in w_levels:
                            boot_cind[wlab][i] = 0.0
                        n_failed += 1
                    else:
                        g1_i, g3_i, a1_i, a3_i, b1_i, _, p_i, em_i, _, imm_i = res_i
                        boot_imm[i] = imm_i
                        for wlab, wval in w_levels.items():
                            dEdX_i = (g1_i + g3_i * wval) * em_i + p_i * (a1_i + a3_i * wval)
                            boot_cind[wlab][i] = dEdX_i * b1_i

                if n_failed > n_boot * 0.1:
                    continue

                imm_ci = bca_ci(boot_imm, imm, jack_imm)
                imm_p = bca_pvalue(boot_imm, imm, jack_imm, n_alpha)

                row = {
                    'Sleep_X': x_label, 'Pain_M': m_label, 'Cog_W': w_label,
                    'cog_col': w_col_name,
                    'N': n, 'n_pain': int((m > 0).sum()), 'n_zero': int((m == 0).sum()),
                    'g1': g1, 'g3': g3, 'a1': a1, 'a3': a3,
                    'b1': b1, 'c_prime': c_prime,
                    'p_pain': p_pain, 'e_m_pos': e_m_pos, 'dEdX': dEdX,
                    'IMM': imm, 'IMM_ci_lo': imm_ci[0], 'IMM_ci_hi': imm_ci[1], 'IMM_p': imm_p,
                    'n_boot_failed': n_failed,
                }
                for wlab in ['low (-1SD)', 'mean', 'high (+1SD)']:
                    ci = bca_ci(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab])
                    p = bca_pvalue(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab], n_alpha)
                    tag = wlab.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'p').replace('-', 'm')
                    row[f'indirect_{tag}'] = cond_indirect[wlab]
                    row[f'indirect_{tag}_ci_lo'] = ci[0]
                    row[f'indirect_{tag}_ci_hi'] = ci[1]
                    row[f'indirect_{tag}_p'] = p
                results.append(row)

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    rdf['IMM_FDR'] = np.nan
    for fam, grp in rdf.groupby('sleep_group'):
        fdr = bh_fdr(grp['IMM_p'].values)
        rdf.loc[grp.index, 'IMM_FDR'] = fdr

    outpath = os.path.join(outdir, 'cogmod_apath_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig = (rdf['IMM_p'] < 0.05).sum()
    n_fdr = (rdf['IMM_FDR'] < 0.05).sum()
    print(f"\n  IMM: {n_sig}/{len(rdf)} uncorrected, {n_fdr}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 6: Standard Mediation — Sleep → Cognition → Gait
# ============================================================

def run_sleep_cog_gait(df, outdir, n_boot, seed):
    """Analysis 6: Sleep → Cognition → Gait (56 models: 8 sleep × 7 mediators)."""
    print("\n" + "=" * 70)
    print("ANALYSIS 6: Standard Mediation — Sleep → Cognition → Gait")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    n_alpha = 1000000

    # All mediators: 5 individual + PC1 + PC2
    all_mediators = list(cfg['cog_vars'].items()) + [
        ('Cognition PC1', 'cog_pc1'),
        ('Cognition PC2', 'cog_pc2'),
    ]

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)
        for m_label, m_col_name in all_mediators:
            print(f'  {x_label} -> {m_label} ...', flush=True)
            res = _run_standard_mediation_model(
                x_col_name, m_col_name, y_col, cov_cols, df, n_boot, n_alpha)
            if res:
                results.append({'Sleep_X': x_label, 'Cog_M': m_label,
                                'cog_col': m_col_name, **res})

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR within sleep groups
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    rdf['FDR'] = np.nan
    for fam, grp in rdf.groupby('sleep_group'):
        fdr = bh_fdr(grp['p'].values)
        rdf.loc[grp.index, 'FDR'] = fdr

    outpath = os.path.join(outdir, 'sleep_cog_gait_results.csv')
    rdf.to_csv(outpath, index=False)

    n_sig = (rdf['p'] < 0.05).sum()
    n_fdr = (rdf['FDR'] < 0.05).sum()
    print(f"\n  Indirect: {n_sig}/{len(rdf)} uncorrected, {n_fdr}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 7: Summary Table (Word document)
# ============================================================

def run_summary_table(outdir):
    """Analysis 7: Generate Word table summarizing FDR-significant results."""
    print("\n" + "=" * 70)
    print("ANALYSIS 7: Summary Table (Word document)")
    print("=" * 70)

    try:
        import docx
        from docx.shared import Pt, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.oxml.ns import qn
    except ImportError:
        print("  ERROR: python-docx not installed. Install with: pip install python-docx")
        print("  Skipping Word table generation.")
        return

    # Scale info for interpretation
    x_info = {
        'PSQI Total':              (21,  2.1, '2-pt (10%)',  'worse'),
        'C1: Sleep Quality':       (3,   1.0, '1-pt (33%)',  'worse'),
        'C2: Sleep Latency':       (3,   1.0, '1-pt (33%)',  'worse'),
        'C3: Sleep Duration':      (3,   1.0, '1-pt (33%)',  'worse'),
        'C4: Sleep Efficiency':    (3,   1.0, '1-pt (33%)',  'worse'),
        'C5: Sleep Disturbances':  (3,   1.0, '1-pt (33%)',  'worse'),
        'C6: Sleep Medication':    (3,   1.0, '1-pt (33%)',  'worse'),
        'C7: Daytime Dysfunction': (3,   1.0, '1-pt (33%)',  'worse'),
        'WOMAC Pain':              (20,  2.0, '2-pt (10%)',  'more'),
        'GCPS Intensity':          (100, 10.0, '10-pt (10%)', 'more'),
        'GCPS Disability':         (100, 10.0, '10-pt (10%)', 'more'),
    }
    CLINICAL_THRESHOLD = 5.0

    def fmt_p(p):
        p = float(p)
        if p < 0.001:
            return "< .001"
        elif p < 0.01:
            return f".{int(round(p*1000)):03d}"
        else:
            return f"{p:.3f}".lstrip('0')

    def fmt_ci(lo, hi):
        return f"[{float(lo):.2f}, {float(hi):.2f}]"

    def fmt_eff(val):
        return f"{float(val):.2f}"

    def compute_vpct(indirect, c_prime):
        ind = abs(float(indirect))
        cp = abs(float(c_prime))
        denom = ind + cp
        if denom < 1e-10:
            return '\u2014'
        return f"{(ind / denom) * 100:.1f}%"

    def compute_vpct_serial(ind2, total_ind, c_prime):
        i2 = abs(float(ind2))
        ti = abs(float(total_ind))
        cp = abs(float(c_prime))
        denom = ti + cp
        if denom < 1e-10:
            return '\u2014'
        return f"{(i2 / denom) * 100:.1f}%"

    def make_interp_sleep(indirect, sleep_var):
        _, step, step_label, direction = x_info[sleep_var]
        eff = abs(float(indirect)) * step
        short = {
            'PSQI Total': 'PSQI',
            'C1: Sleep Quality': 'C1', 'C2: Sleep Latency': 'C2',
            'C3: Sleep Duration': 'C3', 'C4: Sleep Efficiency': 'C4',
            'C5: Sleep Disturbances': 'C5', 'C6: Sleep Medication': 'C6',
            'C7: Daytime Dysfunction': 'C7',
        }[sleep_var]
        return f"{step_label} {direction} {short} \u2192 {eff:.1f} cm/s slower gait"

    def make_interp_pain(indirect, pain_var):
        _, step, step_label, direction = x_info[pain_var]
        eff = abs(float(indirect)) * step
        short = {
            'WOMAC Pain': 'WOMAC',
            'GCPS Intensity': 'GCPS-I',
            'GCPS Disability': 'GCPS-D',
        }[pain_var]
        return f"{step_label} {direction} {short} \u2192 {eff:.1f} cm/s slower gait"

    def is_clinical(indirect, x_var):
        _, step, _, _ = x_info[x_var]
        eff = abs(float(indirect)) * step
        return 'Yes' if eff >= CLINICAL_THRESHOLD else 'No'

    def short_sleep(name):
        return {
            'C1: Sleep Quality': 'C1 Quality',
            'C2: Sleep Latency': 'C2 Latency',
            'C3: Sleep Duration': 'C3 Duration',
            'C4: Sleep Efficiency': 'C4 Efficiency',
            'C5: Sleep Disturbances': 'C5 Disturbances',
            'C6: Sleep Medication': 'C6 Medication',
            'C7: Daytime Dysfunction': 'C7 Dysfunction',
        }.get(name, name)

    # Read result CSVs
    import csv

    spg_path = os.path.join(outdir, 'twopart_mediation_results.csv')
    serial_path = os.path.join(outdir, 'serial_mediation_results.csv')
    pcg_path = os.path.join(outdir, 'standard_mediation_results.csv')

    rows_spg = []
    if os.path.exists(spg_path):
        with open(spg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05:
                    rows_spg.append(r)

    rows_serial = []
    if os.path.exists(serial_path):
        with open(serial_path) as f:
            for r in csv.DictReader(f):
                if float(r['ind2_FDR']) < 0.05:
                    rows_serial.append(r)

    rows_pcg = []
    if os.path.exists(pcg_path):
        with open(pcg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05:
                    rows_pcg.append(r)

    if not rows_spg and not rows_serial and not rows_pcg:
        print("  No FDR-significant results found. Skipping table.")
        return

    # Build Word document
    doc = docx.Document()

    for section in doc.sections:
        section.orientation = docx.enum.section.WD_ORIENT.LANDSCAPE
        new_width, new_height = section.page_height, section.page_width
        section.page_width = new_width
        section.page_height = new_height
        section.left_margin = Inches(0.5)
        section.right_margin = Inches(0.5)

    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(10)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(
        'Table. Significant Unstandardized Indirect Effects and Variance '
        'Explained (V%) After FDR Correction'
    )
    r.bold = True
    r.font.size = Pt(11)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(
        'All effects are unstandardized indirect effects (original measurement units) '
        'from BCa bootstrap (10,000 resamples). Pain paths used two-part models for '
        'zero-inflation. V% = percentage of total effect accounted for by the '
        'indirect path. Covariates: age and sex. FDR applied within each path family.'
    )
    r.font.size = Pt(9)
    r.italic = True

    headers = ['Path', 'Sleep', 'Pain', 'Cognition', 'N',
               'Indirect Effect', '95% CI', 'V%', 'p (FDR)',
               'Interpretation', 'MCID']

    n_rows = len(rows_spg) + len(rows_serial) + len(rows_pcg) + 3
    table = doc.add_table(rows=1 + n_rows, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.name = 'Calibri'
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shading = cell._tc.get_or_add_tcPr()
        shd = docx.oxml.shared.OxmlElement('w:shd')
        shd.set(qn('w:fill'), 'D9E2F3')
        shd.set(qn('w:val'), 'clear')
        shading.append(shd)

    row_idx = 1

    def add_section_header(table, row_idx, text, ncols):
        row = table.rows[row_idx]
        for i in range(1, ncols):
            row.cells[0].merge(row.cells[i])
        cell = row.cells[0]
        cell.text = ''
        p = cell.paragraphs[0]
        r = p.add_run(text)
        r.bold = True
        r.italic = True
        r.font.size = Pt(9)
        r.font.name = 'Calibri'
        shading = cell._tc.get_or_add_tcPr()
        shd = docx.oxml.shared.OxmlElement('w:shd')
        shd.set(qn('w:fill'), 'FFF2CC')
        shd.set(qn('w:val'), 'clear')
        shading.append(shd)
        return row_idx + 1

    def add_data_row(table, row_idx, values, font_size=9):
        row = table.rows[row_idx]
        for i, val in enumerate(values):
            cell = row.cells[i]
            cell.text = ''
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            r.font.name = 'Calibri'
            if i >= 4:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return row_idx + 1

    sleep_order = ['PSQI Total', 'C1 Quality', 'C2 Latency', 'C3 Duration',
                   'C4 Efficiency', 'C5 Disturbances', 'C6 Medication', 'C7 Dysfunction']
    pain_order = ['WOMAC Pain', 'GCPS Intensity', 'GCPS Disability']

    def _si(name):
        s = short_sleep(name)
        return sleep_order.index(s) if s in sleep_order else 99
    def _pi(name):
        return pain_order.index(name) if name in pain_order else 99

    # Section 1: Sleep → Pain → Gait
    row_idx = add_section_header(table, row_idx,
        f'Sleep \u2192 Pain \u2192 Gait ({len(rows_spg)} significant)', len(headers))
    rows_spg.sort(key=lambda r: (_si(r['Sleep_X']), _pi(r['Pain_M'])))
    for r in rows_spg:
        vals = [
            'Sleep \u2192 Pain \u2192 Gait',
            short_sleep(r['Sleep_X']), r['Pain_M'], '\u2014',
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            compute_vpct(r['indirect'], r['c_prime']),
            fmt_p(r['FDR']),
            make_interp_sleep(r['indirect'], r['Sleep_X']),
            is_clinical(r['indirect'], r['Sleep_X']),
        ]
        row_idx = add_data_row(table, row_idx, vals)

    # Section 2: Sleep → Pain → Cognition → Gait
    row_idx = add_section_header(table, row_idx,
        f'Sleep \u2192 Pain \u2192 Cognition \u2192 Gait ({len(rows_serial)} significant)', len(headers))
    rows_serial.sort(key=lambda r: (_si(r['Sleep_X']), _pi(r['Pain_M1'])))
    for r in rows_serial:
        vals = [
            'Sleep \u2192 Pain \u2192 Cog \u2192 Gait',
            short_sleep(r['Sleep_X']), r['Pain_M1'], r['Cog_M2'],
            r['N'], fmt_eff(r['ind2']), fmt_ci(r['ind2_ci_lo'], r['ind2_ci_hi']),
            compute_vpct_serial(r['ind2'], r['total_ind'], r['c_prime']),
            fmt_p(r['ind2_FDR']),
            make_interp_sleep(r['ind2'], r['Sleep_X']),
            is_clinical(r['ind2'], r['Sleep_X']),
        ]
        row_idx = add_data_row(table, row_idx, vals)

    # Section 3: Pain → Cognition → Gait
    row_idx = add_section_header(table, row_idx,
        f'Pain \u2192 Cognition \u2192 Gait ({len(rows_pcg)} significant)', len(headers))
    rows_pcg.sort(key=lambda r: _pi(r['Pain_X']))
    for r in rows_pcg:
        vals = [
            'Pain \u2192 Cog \u2192 Gait',
            '\u2014', r['Pain_X'], r['Cog_M'],
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            compute_vpct(r['indirect'], r['c_prime']),
            fmt_p(r['FDR']),
            make_interp_pain(r['indirect'], r['Pain_X']),
            is_clinical(r['indirect'], r['Pain_X']),
        ]
        row_idx = add_data_row(table, row_idx, vals)

    # Column widths
    col_widths = [Inches(1.3), Inches(0.9), Inches(0.9), Inches(0.65),
                  Inches(0.3), Inches(0.65), Inches(1.05), Inches(0.45), Inches(0.5),
                  Inches(2.5), Inches(0.4)]
    for i, width in enumerate(col_widths):
        for row in table.rows:
            row.cells[i].width = width

    # Compact row height
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)

    # Table note
    p = doc.add_paragraph()
    r = p.add_run(
        'Note. Indirect Effect = unstandardized indirect effect in original units '
        '(cm/s gait velocity per 1 unit of predictor). '
        'CI = 95% bias-corrected and accelerated bootstrap confidence interval. '
        'V% = variance explained, i.e., fraction of the total absolute effect '
        'accounted for by the indirect path (|indirect| / (|indirect| + |c\u2032|) \u00d7 100). '
        'Interpretation shows the expected gait difference for a meaningful shift '
        'in the predictor (10% of scale range; 1-pt = 33% for 0\u20133 PSQI components). '
        'MCID = meets minimal clinically important difference threshold '
        '(\u2265 5 cm/s; Perera et al., 2006). '
        'Pain paths modeled with two-part (logistic + OLS) approach for zero-inflation. '
        'FDR = false discovery rate correction applied within each path family. '
        'All cognitive mediators = Trail Making Test A (processing speed), '
        'except one GCPS Disability \u00d7 Stroop Color-Word combination. '
        'Covariates: age and sex in all models. N varies due to pairwise complete cases.'
    )
    r.font.size = Pt(8)
    r.italic = True

    outpath = os.path.join(outdir, 'summary_results_table.docx')
    doc.save(outpath)
    print(f"  Sleep \u2192 Pain \u2192 Gait: {len(rows_spg)} FDR-significant")
    print(f"  Sleep \u2192 Pain \u2192 Cog \u2192 Gait: {len(rows_serial)} FDR-significant")
    print(f"  Pain \u2192 Cog \u2192 Gait: {len(rows_pcg)} FDR-significant")
    print(f"  Saved: {outpath}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Behavioral mediation analyses for sleep, pain, cognition, and gait.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Analyses:
  twopart       Two-part mediation: Sleep -> Pain -> Gait (24 models)
  standard      Standard mediation: Pain -> Cognition -> Gait (15 models)
  serial        Serial mediation: Sleep -> Pain -> Cognition -> Gait (120 models)
  cogmod_bpath  Moderated mediation: cognition moderates Pain -> Gait (168 models)
  cogmod_apath  Moderated mediation: cognition moderates Sleep -> Pain (120 models)
  sleep_cog_gait  Standard mediation: Sleep -> Cognition -> Gait (56 models)
  summary_table   Word document summarizing FDR-significant results
  all             Run all analyses (default)
""")
    parser.add_argument('--data', required=True, help='Path to input CSV file')
    parser.add_argument('--analysis', default='all',
                        choices=['all', 'twopart', 'standard', 'serial',
                                 'cogmod_bpath', 'cogmod_apath', 'sleep_cog_gait',
                                 'summary_table'],
                        help='Which analysis to run (default: all)')
    parser.add_argument('--outdir', default='results', help='Output directory (default: results/)')
    parser.add_argument('--n-boot', type=int, default=10000,
                        help='Number of bootstrap resamples (default: 10000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Summary table doesn't need data loading
    if args.analysis == 'summary_table':
        run_summary_table(args.outdir)
        return

    print(f"Loading data from: {args.data}")
    df = load_and_prepare(args.data)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    # Compute PCA if needed
    needs_pca = args.analysis in ['all', 'cogmod_bpath', 'sleep_cog_gait']
    if needs_pca:
        df = compute_pca(df)

    analysis = args.analysis

    if analysis in ('all', 'twopart'):
        run_twopart_mediation(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'standard'):
        run_standard_mediation(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'serial'):
        run_serial_mediation(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'cogmod_bpath'):
        run_cogmod_bpath(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'cogmod_apath'):
        run_cogmod_apath(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'sleep_cog_gait'):
        run_sleep_cog_gait(df, args.outdir, args.n_boot, args.seed)

    if analysis == 'all':
        run_summary_table(args.outdir)

    print("\nDone.")


if __name__ == '__main__':
    main()
