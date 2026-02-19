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

Paper analyses (run by default):
  1. twopart       — Two-part mediation: Sleep → Pain → Gait (24 models)
  2. standard      — Standard mediation: Pain → Cognition → Gait (15 models)
  3. serial        — Serial mediation: Sleep → Pain → Cognition → Gait (120 models)
  4. summary_table — Word document summarizing FDR-significant results

Supplementary analyses (require --supplementary flag):
  5. cogmod_bpath  — Moderated mediation: cognition moderates Pain → Gait (168 models)
  6. cogmod_apath  — Moderated mediation: cognition moderates Sleep → Pain (120 models)
  7. sleep_cog_gait — Standard mediation: Sleep → Cognition → Gait (56 models)

Statistical code is kept verbatim from the scripts that produced the paper's
results. Only hardcoded paths and SLURM patterns have been removed.

Mediation framework overview:
  - Standard mediation (Baron & Kenny): X → M → Y, indirect = a*b
  - Two-part mediation (for zero-inflated pain mediators):
    Part 1 (logistic): models P(M > 0 | X)
    Part 2 (OLS, M > 0 only): models E(M | M > 0, X)
    Combined marginal effect: dE(M)/dX = g1*E(M|M>0) + P(M>0)*a1
    Indirect effect: dE(M)/dX * b1
  - Serial mediation: X → M1 → M2 → Y (two mediators in sequence)
  - Moderated mediation: interaction term tests whether the indirect effect
    varies by levels of a moderator W. Index of moderated mediation (IMM)
    quantifies the rate of change of the indirect effect per unit W.

All p-values use bias-corrected and accelerated (BCa) bootstrap confidence
intervals (Efron, 1987). FDR correction uses the Benjamini-Hochberg procedure.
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
# Keys on the left are internal names used by the script.
# Values on the right are the actual column names in your CSV.
# Sleep and pain variables are dictionaries: {display_label: column_name}.

COLUMN_CONFIG = {
    'subject_id': 'subject_id',
    'gait_velocity': 'gait_velocity',       # outcome (Y) — preferred gait speed in cm/s
    'age': 'demo_age',                       # covariate in all models
    'sex': 'demo_gender',                    # covariate in all models (0/1 coding)
    'sleep_vars': {                          # predictors (X) in mediation models
        'PSQI Total': 'psqi_total',                           # 0-21, global PSQI score
        'C1: Sleep Quality': 'psqi_C1_sleep_quality',         # 0-3 component scores
        'C2: Sleep Latency': 'psqi_C2_sleep_latency',
        'C3: Sleep Duration': 'psqi_C3_sleep_duration',
        'C4: Sleep Efficiency': 'psqi_C4_sleep_efficiency',
        'C5: Sleep Disturbances': 'psqi_C5_sleep_disturbances',
        'C6: Sleep Medication': 'psqi_C6_sleep_medication',
        'C7: Daytime Dysfunction': 'psqi_C7_daytime_dysfunction',
    },
    'pain_vars': {                           # mediators (M) — zero-inflated, use two-part models
        'WOMAC Pain': 'womac_pain',          # 0-20, many zeros in non-pain sample
        'GCPS Intensity': 'gcps_intensity',  # 0-100
        'GCPS Disability': 'gcps_disability',# 0-100
    },
    'cog_vars': {                            # cognitive mediators/moderators (M2 or W)
        'Trail A': 'bp_trail_a',             # seconds (lower = better processing speed)
        'Trail B': 'bp_trail_b',             # seconds (lower = better executive function)
        'Stroop Color-Word': 'bp_stroop_colorword_items',  # items (higher = better)
        'Stroop Interference': 'stroop_interference',      # derived: color - colorword
        'Ruff Total Unique': 'ruff_total_unique',          # derived: sum of 5 trials
    },
    'cog_raw_cols': ['bp_trail_a', 'bp_trail_b',           # raw columns needed to derive composites
                     'bp_stroop_color_items', 'bp_stroop_colorword_items',
                     'bp_ruff_unique1', 'bp_ruff_unique2', 'bp_ruff_unique3',
                     'bp_ruff_unique4', 'bp_ruff_unique5'],
    'sentinel_values': [-88, -99],           # coded as missing in original REDCap export
}


# ============================================================
# DATA LOADING AND CLEANING
# ============================================================

def load_and_prepare(data_path):
    """Load CSV, derive cognitive composites, clean sentinel values.

    Steps:
      1. Read CSV into DataFrame
      2. Derive two cognitive composite scores that aren't in the raw data:
         - Stroop Interference: measures inhibitory control (color minus color-word)
         - Ruff Total Unique: measures figural fluency (sum of 5 trial scores)
      3. Clean all analysis-relevant columns:
         - Force numeric type (coerces non-numeric strings to NaN)
         - Replace sentinel codes (-88 = not applicable, -99 = missing) with NaN
           These are REDCap export conventions for the UPBEAT dataset.

    Parameters:
        data_path: str, path to input CSV file with all variables pre-merged

    Returns:
        pd.DataFrame with derived columns added and sentinels replaced by NaN
    """
    df = pd.read_csv(data_path)

    # --- Derive Stroop Interference ---
    # Stroop Color = number of color names read (pure speed, no conflict)
    # Stroop Color-Word = number of ink colors named when word and ink conflict
    # Interference = Color - Color-Word; higher = MORE interference = WORSE inhibition
    # This measures how much the conflicting word slows down color naming
    if 'bp_stroop_color_items' in df.columns and 'bp_stroop_colorword_items' in df.columns:
        df['stroop_interference'] = df['bp_stroop_color_items'] - df['bp_stroop_colorword_items']

    # --- Derive Ruff 2&7 Total Unique Designs ---
    # The Ruff Figural Fluency Test has 5 one-minute trials where participants draw
    # unique designs connecting dots. Total unique designs across all 5 trials
    # measures non-verbal fluency/generativity. min_count=5 ensures we only compute
    # the sum when ALL 5 trials are present (otherwise NaN)
    ruff_cols = ['bp_ruff_unique1', 'bp_ruff_unique2', 'bp_ruff_unique3',
                 'bp_ruff_unique4', 'bp_ruff_unique5']
    if all(c in df.columns for c in ruff_cols):
        df['ruff_total_unique'] = df[ruff_cols].sum(axis=1, min_count=5)

    # --- Clean sentinel values across all analysis columns ---
    # Build the list of every column used in any analysis (outcome, covariates,
    # predictors, mediators, and raw cognitive columns needed for PCA)
    cfg = COLUMN_CONFIG
    all_cols = ([cfg['gait_velocity'], cfg['age'], cfg['sex']] +
                list(cfg['sleep_vars'].values()) +
                list(cfg['pain_vars'].values()) +
                list(cfg['cog_vars'].values()) +
                cfg['cog_raw_cols'])
    for col in all_cols:
        if col in df.columns:
            # Force numeric: any non-numeric entries (e.g., text notes) become NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Replace REDCap sentinel values with NaN so they're excluded from analyses
            df.loc[df[col].isin(cfg['sentinel_values']), col] = np.nan

    return df


def compute_pca(df):
    """Compute cognition PC1 and PC2 from Trail A, Trail B, Stroop CW, Ruff.

    Principal Component Analysis reduces 4 correlated cognitive tests into
    orthogonal composites. We use PCA on the correlation matrix (equivalent to
    PCA on z-scored data) so each test contributes equally regardless of its
    original scale.

    The 4 input tests:
      - Trail Making A: time in seconds (lower = faster processing speed)
      - Trail Making B: time in seconds (lower = better executive switching)
      - Stroop Color-Word: items completed (higher = better inhibitory control)
      - Ruff Total Unique: designs drawn (higher = better figural fluency)

    Trail A and B are sign-flipped before PCA so ALL tests point in the same
    direction (higher = better). This ensures PC1 captures general ability.

    Output:
      PC1 = general cognition (all 4 tests load in the same direction;
            higher PC1 = better performance on all tests). Explains ~61% variance.
      PC2 = speed vs fluency contrast (separates Trail A/B from Stroop/Ruff;
            higher PC2 = relatively better fluency but slower speed). ~18% variance.

    Only subjects with complete data on all 4 tests receive PC scores.
    Others get NaN (listwise deletion for PCA, pairwise in downstream models).
    """
    from sklearn.preprocessing import StandardScaler
    from numpy.linalg import eigh

    # These are the 4 tests that go into the PCA
    pca_vars = ['bp_trail_a', 'bp_trail_b', 'bp_stroop_colorword_items', 'ruff_total_unique']
    if not all(c in df.columns for c in pca_vars):
        print("  WARNING: PCA variables not found in data, skipping PCA.")
        return df

    # Extract and clean the 4 PCA input columns
    pca_raw = df[pca_vars].copy()
    for col in pca_vars:
        pca_raw[col] = pd.to_numeric(pca_raw[col], errors='coerce')
        pca_raw.loc[pca_raw[col].isin(COLUMN_CONFIG['sentinel_values']), col] = np.nan

    # Listwise deletion: keep only rows where ALL 4 tests are non-missing
    pca_sub = pca_raw.dropna()
    pca_idx = pca_sub.index  # save the index to map scores back to the full DataFrame

    # --- Sign-flip Trail A and B so higher = better on all tests ---
    # Originally Trail A/B are "time to complete" (lower = better), while
    # Stroop and Ruff are "items completed" (higher = better). Negating Trail
    # times aligns all tests so higher = better cognitive performance.
    pca_aligned = pca_sub.copy()
    pca_aligned['bp_trail_a'] = -pca_aligned['bp_trail_a']
    pca_aligned['bp_trail_b'] = -pca_aligned['bp_trail_b']

    # --- z-score each test (mean=0, sd=1) ---
    # StandardScaler subtracts the mean and divides by the standard deviation
    # for each column. After z-scoring, the correlation matrix equals the
    # covariance matrix of the standardized data.
    scaler = StandardScaler()
    Zs = scaler.fit_transform(pca_aligned)

    # --- Eigendecomposition of the 4×4 correlation matrix ---
    # Each eigenvector defines a principal component (a linear combination of
    # the 4 z-scored tests). The eigenvalue = variance explained by that PC.
    # eigh() is for symmetric matrices (correlation matrices are symmetric).
    corr = np.corrcoef(Zs, rowvar=False)
    eigenvalues, eigenvectors = eigh(corr)

    # eigh returns eigenvalues in ascending order; we want descending (largest first)
    idx_sort = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx_sort]
    eigenvectors = eigenvectors[:, idx_sort]

    # --- PC1: general cognition ---
    # The first eigenvector (column 0) captures the most variance.
    # We orient it so that Stroop CW (index 2) and Ruff (index 3) load positive,
    # meaning higher PC1 = better cognition across all tests.
    # (The sign of eigenvectors is arbitrary; this makes interpretation consistent.)
    pc1_loadings = eigenvectors[:, 0].copy()
    if np.mean(pc1_loadings[2:4]) < 0:  # if Stroop/Ruff load negative, flip
        pc1_loadings = -pc1_loadings

    # Project each subject's z-scored data onto PC1: score = Z @ loadings
    # This is a weighted sum of the 4 standardized tests
    pc1_scores = Zs @ pc1_loadings
    df['cog_pc1'] = np.nan
    df.loc[pca_idx, 'cog_pc1'] = pc1_scores  # assign only to subjects with complete data

    # --- PC2: speed vs fluency contrast ---
    # The second eigenvector captures the next most variance, orthogonal to PC1.
    # Orient so Ruff (index 3) loads positive. In our data this creates a contrast
    # where high PC2 = better Ruff/Stroop (fluency) but slower Trail A/B (speed).
    pc2_loadings = eigenvectors[:, 1].copy()
    if pc2_loadings[3] < 0:  # if Ruff loads negative, flip
        pc2_loadings = -pc2_loadings
    pc2_scores = Zs @ pc2_loadings
    df['cog_pc2'] = np.nan
    df.loc[pca_idx, 'cog_pc2'] = pc2_scores

    # Report variance explained by each component
    print(f"  PCA: PC1={eigenvalues[0]/sum(eigenvalues)*100:.1f}%, "
          f"PC2={eigenvalues[1]/sum(eigenvalues)*100:.1f}%, N={len(pca_idx)}")
    return df


# ============================================================
# SHARED STATISTICAL FUNCTIONS
# ============================================================

def ols_beta(X, y):
    """Ordinary least squares regression coefficients.

    Solves the normal equation: beta = (X'X)^{-1} X'y
    using numpy's least-squares solver (numerically stable via SVD decomposition).

    Parameters:
        X: (n, k) design matrix — first column should be ones (intercept),
           followed by predictor columns and covariate columns
        y: (n,) outcome vector

    Returns:
        (k,) array of regression coefficients. beta[0] = intercept,
        beta[1] = first predictor coefficient, etc.
    """
    return np.linalg.lstsq(X, y, rcond=None)[0]


def logistic_coefs(X, y_binary):
    """Maximum likelihood logistic regression via BFGS optimization.

    Fits the model: P(y=1 | X) = 1 / (1 + exp(-X @ beta))

    The log-likelihood being maximized is:
      LL = sum_i [ y_i * z_i - log(1 + exp(z_i)) ]
    where z_i = X_i @ beta is the linear predictor (log-odds) for observation i.

    We minimize the negative log-likelihood using scipy's BFGS quasi-Newton
    optimizer, starting from all-zeros (which corresponds to predicting the
    marginal prevalence for every observation).

    Clipping z to [-500, 500] prevents numerical overflow in exp(z) while
    preserving the correct gradient direction (exp(500) ≈ 2e217 is safely
    below float64 overflow).

    Parameters:
        X: (n, k) design matrix with intercept column
        y_binary: (n,) binary outcome vector (0 or 1)

    Returns:
        (k,) array of logistic regression coefficients (log-odds scale)
    """
    def neg_ll(beta):
        z = X @ beta                          # linear predictor: log-odds
        z = np.clip(z, -500, 500)             # prevent exp() overflow
        # Log-likelihood: y*z gives log-odds contribution for cases (y=1);
        # log(1+exp(z)) is the log-partition function (normalizing constant)
        ll = np.sum(y_binary * z - np.log(1 + np.exp(z)))
        return -ll                            # negate because we minimize

    k = X.shape[1]                            # number of predictors including intercept
    # Start from all-zero coefficients (predicts P=0.5 for all observations)
    res = minimize(neg_ll, np.zeros(k), method='BFGS', options={'maxiter': 1000})
    return res.x


def bca_ci(boot_stats, original_stat, jackknife_stats, alpha=0.05):
    """Bias-corrected and accelerated (BCa) bootstrap confidence interval.

    Standard percentile bootstrap CIs can be biased when the bootstrap
    distribution is shifted or skewed relative to the true sampling distribution.
    BCa corrects for two problems:

    1. BIAS (z0): If the bootstrap distribution is systematically shifted
       relative to the observed statistic, z0 captures how far off-center it is.
         z0 = Phi^{-1}( proportion of bootstrap estimates < observed )
       where Phi^{-1} is the standard normal quantile function.
       If z0 = 0, the bootstrap is perfectly centered (no bias correction needed).

    2. ACCELERATION (a_hat): If the standard error of the statistic varies with
       the parameter value (i.e., the distribution is skewed), a_hat captures
       this rate of change. Estimated from jackknife influence values:
         d_i = jackknife_mean - jackknife_i   (influence of observation i)
         a_hat = sum(d_i^3) / (6 * [sum(d_i^2)]^{3/2})
       If a_hat = 0, there's no skewness correction (reduces to bias-corrected CI).

    The adjusted percentile positions are:
      alpha1 = Phi( z0 + (z0 + z_{alpha/2}) / (1 - a_hat * (z0 + z_{alpha/2})) )
      alpha2 = Phi( z0 + (z0 + z_{1-alpha/2}) / (1 - a_hat * (z0 + z_{1-alpha/2})) )

    These alpha1 and alpha2 replace the naive alpha/2 and 1-alpha/2 percentiles.

    See: Efron, B. (1987). Better bootstrap confidence intervals. JASA, 82, 171-185.

    Parameters:
        boot_stats: (n_boot,) bootstrap distribution of the statistic
        original_stat: float, the observed (sample) statistic
        jackknife_stats: (n,) leave-one-out estimates of the statistic
        alpha: float, significance level (default 0.05 for 95% CI)

    Returns:
        (lo, hi) tuple: lower and upper bounds of the BCa confidence interval
    """
    boot_stats = np.array(boot_stats)
    n_boot = len(boot_stats)

    # --- Bias correction factor z0 ---
    # Count what fraction of bootstrap replicates fall below the observed value.
    # If the bootstrap is unbiased, about 50% should be below → z0 ≈ 0.
    # A low proportion means the bootstrap is shifted high → negative z0.
    prop_less = np.mean(boot_stats < original_stat)
    if prop_less == 0:
        prop_less = 1 / (2 * n_boot)       # avoid -inf from Phi^{-1}(0)
    elif prop_less == 1:
        prop_less = 1 - 1 / (2 * n_boot)   # avoid +inf from Phi^{-1}(1)
    z0 = stats.norm.ppf(prop_less)          # convert proportion to z-score

    # --- Acceleration factor a_hat from jackknife influence values ---
    # The jackknife estimates show how sensitive the statistic is to each observation.
    # d_i = (mean of all leave-one-out values) - (leave-out-i value)
    # Positive d_i means removing observation i DECREASES the statistic
    # (i.e., observation i pulls the statistic UP → it's influential).
    # The cube of d captures skewness in the influence distribution.
    jack = np.array(jackknife_stats)
    jack_mean = np.mean(jack)
    diffs = jack_mean - jack  # influence of each observation
    a_hat = np.sum(diffs ** 3) / (6 * (np.sum(diffs ** 2)) ** 1.5) if np.sum(diffs ** 2) > 0 else 0

    # --- Compute BCa-adjusted percentile positions ---
    # Instead of using the naive alpha/2 and 1-alpha/2 percentiles of the
    # bootstrap distribution, BCa shifts them based on z0 and a_hat.
    z_alpha_lo = stats.norm.ppf(alpha / 2)       # e.g., -1.96 for alpha=0.05
    z_alpha_hi = stats.norm.ppf(1 - alpha / 2)   # e.g., +1.96 for alpha=0.05
    # BCa formula maps the nominal percentiles to adjusted ones
    alpha1 = stats.norm.cdf(z0 + (z0 + z_alpha_lo) / (1 - a_hat * (z0 + z_alpha_lo)))
    alpha2 = stats.norm.cdf(z0 + (z0 + z_alpha_hi) / (1 - a_hat * (z0 + z_alpha_hi)))

    # Clip to valid range: can't go below 0th or above 100th percentile
    alpha1 = np.clip(alpha1, 0.5 / n_boot, 1 - 0.5 / n_boot)
    alpha2 = np.clip(alpha2, 0.5 / n_boot, 1 - 0.5 / n_boot)

    # Look up the CI bounds from the bootstrap distribution at adjusted percentiles
    lo = np.percentile(boot_stats, alpha1 * 100)
    hi = np.percentile(boot_stats, alpha2 * 100)
    return lo, hi


def bca_pvalue(boot_stats, original_stat, jackknife_stats, n_alpha=1000000):
    """BCa-based two-tailed p-value via CI inversion.

    Conceptually: the p-value is the smallest significance level (alpha) at
    which the BCa confidence interval would exclude zero. This is equivalent
    to asking "at what confidence level does zero fall exactly on the CI boundary?"

    Implementation: we evaluate BCa CI bounds across a dense grid of 1 million
    alpha levels from near-zero (1e-7) to 1.0. For each alpha, we check whether
    the resulting CI excludes zero (i.e., both bounds > 0 or both < 0).
    The smallest such alpha is the p-value.

    This is computationally vectorized: all 1 million alpha levels are evaluated
    in parallel using numpy arrays, making it fast despite the fine resolution.

    The resolution of 1e-6 (1/1,000,000) is sufficient for p-values reported
    to 3 decimal places and for FDR correction across hundreds of tests.

    Parameters:
        boot_stats: (n_boot,) bootstrap distribution of the statistic
        original_stat: float, the observed statistic (used for z0 computation)
        jackknife_stats: (n,) leave-one-out estimates (used for acceleration)
        n_alpha: int, grid resolution for alpha search (default 1,000,000)

    Returns:
        float: two-tailed BCa p-value (1.0 if CI always contains zero)
    """
    boot_stats = np.array(boot_stats)
    n_boot = len(boot_stats)

    # --- Bias correction z0 (same computation as in bca_ci) ---
    prop_less = np.mean(boot_stats < original_stat)
    if prop_less == 0:
        prop_less = 1 / (2 * n_boot)
    elif prop_less == 1:
        prop_less = 1 - 1 / (2 * n_boot)
    z0 = stats.norm.ppf(prop_less)

    # --- Acceleration a_hat (same computation as in bca_ci) ---
    jack = np.array(jackknife_stats)
    jack_mean = np.mean(jack)
    diffs = jack_mean - jack
    sum_sq = np.sum(diffs ** 2)
    a_hat = np.sum(diffs ** 3) / (6 * sum_sq ** 1.5) if sum_sq > 0 else 0

    # Pre-sort bootstrap values so we can look up percentiles by index
    sorted_boot = np.sort(boot_stats)

    # --- Vectorized BCa over 1M alpha levels ---
    # Create a grid of alpha values from near-zero to 1.0
    alphas = np.linspace(1e-7, 1.0, n_alpha)

    # For each alpha, compute the nominal z-quantiles for the two-tailed CI
    z_lo = stats.norm.ppf(alphas / 2)        # lower bound z-score (negative)
    z_hi = stats.norm.ppf(1 - alphas / 2)    # upper bound z-score (positive)

    # BCa adjustment: compute denominators (protect against division by zero)
    denom_lo = 1 - a_hat * (z0 + z_lo)
    denom_hi = 1 - a_hat * (z0 + z_hi)
    denom_lo = np.where(np.abs(denom_lo) < 1e-10, 1e-10 * np.sign(denom_lo + 1e-20), denom_lo)
    denom_hi = np.where(np.abs(denom_hi) < 1e-10, 1e-10 * np.sign(denom_hi + 1e-20), denom_hi)

    # Adjusted percentile positions (same BCa formula as in bca_ci)
    adj_lo = stats.norm.cdf(z0 + (z0 + z_lo) / denom_lo)
    adj_hi = stats.norm.cdf(z0 + (z0 + z_hi) / denom_hi)
    adj_lo = np.clip(adj_lo, 0.5 / n_boot, 1 - 0.5 / n_boot)
    adj_hi = np.clip(adj_hi, 0.5 / n_boot, 1 - 0.5 / n_boot)

    # Convert adjusted percentiles to indices into the sorted bootstrap array
    idx_lo = np.clip((adj_lo * n_boot).astype(int), 0, n_boot - 1)
    idx_hi = np.clip((adj_hi * n_boot).astype(int), 0, n_boot - 1)
    # Look up the actual CI bound values
    ci_lo_vals = sorted_boot[idx_lo]
    ci_hi_vals = sorted_boot[idx_hi]

    # CI excludes zero if BOTH bounds are on the same side of zero
    # (entirely positive: lo > 0, or entirely negative: hi < 0)
    excludes_zero = (ci_lo_vals > 0) | (ci_hi_vals < 0)
    if not np.any(excludes_zero):
        return 1.0  # zero is inside the CI at every alpha → not significant
    # Return the smallest alpha where CI excludes zero = the p-value
    return alphas[excludes_zero][0]


def bh_fdr(pvals):
    """Benjamini-Hochberg (BH) false discovery rate correction.

    Controls the expected proportion of false positives among all rejected
    hypotheses. Given m hypothesis tests:

    Algorithm (step-up procedure):
      1. Sort p-values: p(1) <= p(2) <= ... <= p(m)
      2. For each rank i, compute adjusted value: q(i) = p(i) * m / i
         This inflates each p-value by the ratio of total tests to its rank.
         The smallest p-value gets the largest inflation (m/1), while the
         largest gets minimal inflation (m/m = 1).
      3. Enforce monotonicity by stepping backward from the largest rank:
         q(i) = min(q(i), q(i+1))
         This ensures that if a less significant test passes FDR, all more
         significant tests also pass.
      4. Cap at 1.0 (adjusted p-values can't exceed 1)

    A test is declared significant at FDR level q if its adjusted p-value < q.

    Parameters:
        pvals: np.array of raw (unadjusted) p-values

    Returns:
        np.array of FDR-adjusted p-values in the ORIGINAL order (not sorted)
    """
    n = len(pvals)
    # Sort p-values from smallest to largest, keeping track of original positions
    idx = np.argsort(pvals)
    sorted_p = pvals[idx]

    # Step 2: compute raw BH adjusted values
    # For rank i (1-indexed): q(i) = p(i) * m / i
    # Example: if p=0.01 is ranked 2nd out of 24 tests, q = 0.01 * 24/2 = 0.12
    bh = np.zeros(n)
    for i in range(n):
        bh[i] = sorted_p[i] * n / (i + 1)  # i+1 because Python is 0-indexed

    # Step 3: enforce monotonicity (step backward from largest to smallest)
    # If the 10th-ranked test has q=0.08 but the 9th has q=0.09,
    # set the 9th to 0.08 (can't be harder to pass than a less significant test)
    for i in range(n - 2, -1, -1):
        bh[i] = min(bh[i], bh[i + 1])

    # Step 4: cap at 1.0 (p-values can't exceed 1)
    bh = np.minimum(bh, 1.0)

    # Map adjusted values back to original (unsorted) positions
    fdr = np.zeros(n)
    for i in range(n):
        fdr[idx[i]] = bh[i]
    return fdr


# ============================================================
# ANALYSIS 1: Two-Part Mediation — Sleep → Pain → Gait
# ============================================================
#
# Model for zero-inflated pain mediator (Valeri & VanderWeele, 2015):
#   Part 1 (logistic):  P(M > 0) = logit^-1(g0 + g1*X + g2*Age + g3*Sex)
#   Part 2 (OLS, M>0):  M | M>0 = a0 + a1*X + a2*Age + a3*Sex + e
#   b-path (OLS):       Y = b0 + c'*X + b1*M + b2*Age + b3*Sex + e
#
# Marginal effect of X on E(M):
#   dE(M)/dX = g1 * E(M|M>0) + P(M>0) * a1
#
# Mean (unconditional) indirect effect:
#   indirect = dE(M)/dX * b1
#
# 8 sleep predictors × 3 pain mediators = 24 models.
# FDR applied separately for PSQI Total (3 tests) vs Components (21 tests).

def twopart_mediation_no_mod(x, m, y, cov_m, cov_y):
    """Compute the two-part mediation indirect effect (no moderator).

    Returns (g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect) or None.
    """
    n = len(x)
    ones = np.ones(n)
    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos

    # Require enough observations in both groups for stable logistic regression
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic regression for P(M > 0 | X, covariates)
    # g1 = effect of X on log-odds of having pain
    X_logit = np.column_stack([ones, x, cov_m])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]

    # P(M > 0) = sample prevalence of pain
    p_pain = m_binary.mean()

    # Part 2: OLS among M > 0 subjects only
    # a1 = effect of X on pain severity given pain is present
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov_m[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]

    # E(M | M > 0) = mean pain severity among those with pain
    e_m_pos = m[mask].mean()

    # b-path: Y ~ X + M + covariates
    # b1 = effect of pain on gait (controlling for sleep and covariates)
    # c' = direct effect of sleep on gait (not through pain)
    Xb = np.column_stack([ones, x, m, cov_y])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]

    # Combined marginal effect: dE(M)/dX = g1*E(M|M>0) + P(M>0)*a1
    # This integrates the logistic (prevalence) and linear (severity) components
    dEdX = g1 * e_m_pos + p_pain * a1

    # Indirect effect = (effect of X on M) * (effect of M on Y)
    indirect = dEdX * b1

    return g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect


def run_twopart_mediation(df, outdir, n_boot, seed):
    """Analysis 1: Two-part mediation Sleep → Pain → Gait (24 models).

    Loops over 8 sleep predictors × 3 pain mediators = 24 models.
    For each model:
      1. Select pairwise complete cases (no missing on X, M, Y, or covariates)
      2. Compute the observed indirect effect using twopart_mediation_no_mod()
      3. Run N jackknife iterations (leave-one-out) for BCa acceleration
      4. Run n_boot bootstrap resamples for the CI distribution
      5. Compute BCa confidence interval and p-value

    FDR is applied in two separate families:
      - PSQI Total: 3 tests (1 global score × 3 pain vars) — protects against
        inflated alpha from testing the total against each pain measure
      - Components: 21 tests (7 components × 3 pain vars) — separate because
        components are not independent of the total score
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 1: Two-Part Mediation — Sleep → Pain → Gait")
    print("=" * 70)

    np.random.seed(seed)
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())  # list of (display_label, column_name) tuples
    pain_vars = list(cfg['pain_vars'].items())
    n_alpha = 1000000  # grid resolution for BCa p-value search (1M = precision ~1e-6)

    results = []
    for x_label, x_col_name in sleep_vars:
        for m_label, m_col_name in pain_vars:
            print(f'  {x_label} -> {m_label} ...', flush=True)

            # --- Pairwise complete cases ---
            # Keep only rows where ALL of this model's variables are non-missing.
            # set() avoids duplicates if a column appears in multiple roles.
            # N varies per model because different combinations of variables have
            # different missingness patterns.
            cols = list(set([x_col_name, m_col_name, y_col] + cov_cols))
            sub = df[cols].dropna()
            n = len(sub)
            if n < 30:  # minimum sample size for stable regression estimates
                continue

            # Extract numpy arrays from the complete-cases subset
            x = sub[x_col_name].values.astype(float)      # sleep predictor (X)
            m = sub[m_col_name].values.astype(float)       # pain mediator (M)
            y = sub[y_col].values.astype(float)            # gait outcome (Y)
            cov_m = sub[cov_cols].values.astype(float)     # covariates for a-path (age, sex)
            cov_y = sub[cov_cols].values.astype(float)     # covariates for b-path (same)

            # --- Step 1: Compute observed (full-sample) indirect effect ---
            orig = twopart_mediation_no_mod(x, m, y, cov_m, cov_y)
            if orig is None:
                continue  # too few pain>0 or pain=0 cases for logistic regression
            g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect = orig

            # --- Step 2: Jackknife (leave-one-out, N iterations) ---
            # Removing each observation one at a time and re-estimating the indirect
            # effect. These N jackknife values are used ONLY to compute the BCa
            # acceleration factor (a_hat), which corrects for skewness in the
            # bootstrap distribution. They are NOT used for inference directly.
            jack_ind = np.zeros(n)
            for i in range(n):
                # Create leave-one-out index (all observations except observation i)
                idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                res_j = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
                if res_j is None:
                    # If jackknife sample fails (e.g., removing the observation caused
                    # too few pain>0), fall back to the observed value. This avoids
                    # introducing zero bias into the acceleration estimate.
                    jack_ind[i] = indirect
                else:
                    jack_ind[i] = res_j[7]  # element 7 = indirect effect

            # --- Step 3: Bootstrap (n_boot resamples with replacement) ---
            # Resample the dataset with replacement, re-estimate the indirect effect
            # each time. This creates an empirical approximation to the sampling
            # distribution of the indirect effect, which is then used to construct
            # the BCa confidence interval.
            boot_ind = np.zeros(n_boot)
            n_failed = 0
            for i in range(n_boot):
                # Draw n observations with replacement (some rows appear multiple times)
                idx = np.random.randint(0, n, size=n)
                res_i = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
                if res_i is None:
                    # Failed resamples (e.g., bootstrap sample has all pain>0 or all pain=0)
                    # are assigned zero. This is conservative — it pulls the distribution
                    # toward zero, making significance harder to achieve.
                    boot_ind[i] = 0.0
                    n_failed += 1
                else:
                    boot_ind[i] = res_i[7]

            # If >10% of bootstrap samples failed, the model is too unstable
            # (likely too few observations in one pain group) — skip it
            if n_failed > n_boot * 0.1:
                continue

            # --- Step 4: BCa inference ---
            # Compute the 95% BCa confidence interval and two-tailed p-value
            # for the indirect effect. The indirect is significant if CI excludes 0.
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

    # --- FDR correction in two separate families ---
    # PSQI Total is a composite of the 7 components, so testing the total and
    # the components together would be redundant. We correct within families:
    #   Family 1: PSQI Total × 3 pain vars = 3 tests
    #   Family 2: 7 components × 3 pain vars = 21 tests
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
#
# Standard OLS mediation (no zero-inflation — cognition is continuous):
#   a-path: M ~ 1 + X + Age + Sex        → a1 = effect of X on M
#   b-path: Y ~ 1 + X + M + Age + Sex    → b1 = effect of M on Y, c' = direct effect
#   Indirect effect = a1 * b1
#
# 3 pain × 5 cognition = 15 models. FDR across all 15.

def standard_mediation(x, m, y, cov):
    """Standard OLS mediation: indirect = a1 * b1.

    a-path: M ~ 1 + X + covariates   (a1 = X coefficient)
    b-path: Y ~ 1 + X + M + covariates  (b1 = M coefficient, c' = X coefficient)
    """
    n = len(x)
    ones = np.ones(n)

    # a-path: effect of X on mediator M
    Xa = np.column_stack([ones, x, cov])
    beta_a = ols_beta(Xa, m)
    a1 = beta_a[1]

    # b-path: effect of M on Y, controlling for X
    Xb = np.column_stack([ones, x, m, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]  # direct effect of X on Y
    b1 = beta_b[2]       # effect of M on Y

    indirect = a1 * b1
    return a1, b1, c_prime, indirect


def _run_standard_mediation_model(x_col, m_col, y_col, cov_cols, df, n_boot, n_alpha):
    """Run a single standard OLS mediation model with BCa bootstrap inference.

    This is a reusable helper called by both Analysis 2 (Pain → Cog → Gait)
    and Analysis 6 (Sleep → Cog → Gait). The only difference is which variables
    serve as X and M.

    Steps:
      1. Select pairwise complete cases for this model's variables
      2. Compute the observed indirect effect: a1 * b1
      3. Jackknife (N leave-one-out iterations) for BCa acceleration factor
      4. Bootstrap (n_boot resamples) for the sampling distribution
      5. Compute BCa CI and p-value

    Parameters:
        x_col: str, column name for the predictor (X)
        m_col: str, column name for the mediator (M)
        y_col: str, column name for the outcome (Y)
        cov_cols: list of str, column names for covariates (age, sex)
        df: pd.DataFrame, the full dataset
        n_boot: int, number of bootstrap resamples
        n_alpha: int, grid resolution for BCa p-value

    Returns:
        dict with N, a1, b1, c_prime, indirect, ci_lo, ci_hi, p — or None if N < 30
    """
    # Pairwise complete cases: keep only rows with no missing values
    cols = list(set([x_col, m_col, y_col] + cov_cols))
    sub = df[cols].dropna()
    n = len(sub)
    if n < 30:
        return None

    x = sub[x_col].values.astype(float)
    m = sub[m_col].values.astype(float)
    y = sub[y_col].values.astype(float)
    cov = sub[cov_cols].values.astype(float)

    # Observed indirect effect from the full (complete-cases) sample
    orig = standard_mediation(x, m, y, cov)
    a1, b1, c_prime, indirect = orig

    # Jackknife: leave each observation out once, re-estimate indirect effect.
    # OLS models always converge so no failure handling is needed (unlike logistic).
    jack_ind = np.zeros(n)
    for i in range(n):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        res_j = standard_mediation(x[idx], m[idx], y[idx], cov[idx])
        jack_ind[i] = res_j[3]  # element 3 = indirect effect

    # Bootstrap: resample with replacement n_boot times.
    # OLS is numerically stable so no bootstrap failures expected.
    boot_ind = np.zeros(n_boot)
    for i in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        res_i = standard_mediation(x[idx], m[idx], y[idx], cov[idx])
        boot_ind[i] = res_i[3]

    # BCa inference on the indirect effect
    ci = bca_ci(boot_ind, indirect, jack_ind)
    p = bca_pvalue(boot_ind, indirect, jack_ind, n_alpha)

    return {
        'N': n, 'a1': a1, 'b1': b1, 'c_prime': c_prime,
        'indirect': indirect, 'ci_lo': ci[0], 'ci_hi': ci[1], 'p': p,
    }


def run_standard_mediation(df, outdir, n_boot, seed):
    """Analysis 2: Standard OLS mediation — Pain → Cognition → Gait (15 models).

    Tests whether pain affects gait velocity through cognitive impairment.
    Here pain is the predictor (X), cognition is the mediator (M), gait is Y.

    3 pain variables × 5 cognitive tests = 15 models.
    All models use standard OLS (no two-part) because cognition is continuous.

    FDR is applied as a single family across all 15 models because there
    is no hierarchy (unlike sleep where Total vs Components creates families).
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 2: Standard Mediation — Pain → Cognition → Gait")
    print("=" * 70)

    np.random.seed(seed)
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    pain_vars = list(cfg['pain_vars'].items())    # 3 pain predictors
    cog_vars = list(cfg['cog_vars'].items())      # 5 cognitive mediators
    n_alpha = 1000000

    results = []
    for x_label, x_col_name in pain_vars:
        for m_label, m_col_name in cog_vars:
            print(f'  {x_label} -> {m_label} ...', flush=True)
            # Delegate to the reusable standard mediation helper
            res = _run_standard_mediation_model(
                x_col_name, m_col_name, y_col, cov_cols, df, n_boot, n_alpha)
            if res:
                results.append({'Pain_X': x_label, 'Cog_M': m_label,
                                'cog_col': m_col_name, **res})

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # Single FDR family across all 15 models (no Total vs Components distinction)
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
#
# Two sequential mediators: Sleep (X) → Pain M1 → Cognition M2 → Gait (Y).
# Pain M1 uses two-part model (zero-inflated); Cognition M2 uses OLS.
#
# Model equations:
#   Two-part a-path for M1:
#     Part 1: P(M1>0) ~ X + cov            → g1
#     Part 2: M1|M1>0 ~ X + cov            → a1
#     dEdX = g1*E(M1|M1>0) + P(M1>0)*a1
#   M2 path: M2 ~ X + M1 + cov             → a2 (X→M2), d21 (M1→M2)
#   b-path:  Y  ~ X + M1 + M2 + cov        → b1 (M1→Y), b2 (M2→Y), c' (X→Y)
#
# Indirect effects:
#   ind1 = dEdX * b1                    (Sleep → Pain → Gait)
#   ind2 = dEdX * d21 * b2              (Sleep → Pain → Cognition → Gait, serial)
#   ind3 = a2 * b2                      (Sleep → Cognition → Gait, bypassing pain)
#   total = ind1 + ind2 + ind3
#   ind4 = d21 * b2                     (Pain → Cognition → Gait, X-free sub-path)
#   ind5 = dEdX * d21                   (Sleep → Pain → Cognition, Y-free sub-path)
#
# 8 sleep × 3 pain × 5 cog = 120 models.

def serial_mediation(x, m1, m2, y, cov):
    """Two-part for M1 (pain) + OLS for M2 (cognition) serial mediation.

    Returns (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
             ind1, ind2, ind3, total_ind, ind4, ind5) or None.
    """
    n = len(x)
    ones = np.ones(n)

    # --- Two-part a-path for M1 (pain) ---
    m1_binary = (m1 > 0).astype(float)
    n_pos = int(m1_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic P(M1>0) ~ X + cov → g1
    X_logit = np.column_stack([ones, x, cov])
    gamma = logistic_coefs(X_logit, m1_binary)
    g1 = gamma[1]
    p_pain = m1_binary.mean()

    # Part 2: OLS M1|M1>0 ~ X + cov → a1
    mask = m1 > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m1[mask])
    a1 = beta_a[1]
    e_m1_pos = m1[mask].mean()

    # Combined marginal effect of X on E(M1)
    dEdX = g1 * e_m1_pos + p_pain * a1

    # --- M2 path: M2 ~ X + M1 + cov ---
    # a2 = direct effect of X on M2 (bypassing M1)
    # d21 = effect of M1 on M2 (pain → cognition link)
    Xm2 = np.column_stack([ones, x, m1, cov])
    beta_m2 = ols_beta(Xm2, m2)
    a2 = beta_m2[1]    # X → M2
    d21 = beta_m2[2]   # M1 → M2

    # --- b-path: Y ~ X + M1 + M2 + cov ---
    Xb = np.column_stack([ones, x, m1, m2, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]  # X → Y direct
    b1 = beta_b[2]       # M1 → Y (pain → gait, controlling for cognition)
    b2 = beta_b[3]       # M2 → Y (cognition → gait, controlling for pain)

    # --- Indirect effects ---
    ind1 = dEdX * b1              # X → M1 → Y (sleep → pain → gait)
    ind2 = dEdX * d21 * b2        # X → M1 → M2 → Y (serial through both mediators)
    ind3 = a2 * b2                # X → M2 → Y (sleep → cognition → gait, bypassing pain)
    total_ind = ind1 + ind2 + ind3
    ind4 = d21 * b2               # M1 → M2 → Y (pain → cognition → gait sub-path)
    ind5 = dEdX * d21             # X → M1 → M2 (sleep → pain → cognition sub-path)

    return (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
            ind1, ind2, ind3, total_ind, ind4, ind5)


def run_serial_mediation(df, outdir, n_boot, seed):
    """Analysis 3: Serial mediation — Sleep → Pain → Cognition → Gait (120 models).

    Tests whether sleep disturbance affects gait through a sequential chain:
    first increasing pain, which then impairs cognition, which then slows gait.

    8 sleep × 3 pain × 5 cognition = 120 models.

    Each model produces 6 indirect effects (see serial_mediation() docstring).
    The key one is ind2 (the serial path through BOTH mediators), but we also
    test the simpler paths for comparison.

    Seed management: the original analysis ran each sleep variable as a separate
    SLURM job with seed = base_seed + sleep_index * 7. We replicate this so
    bootstrap samples and hence results match the original exactly.
    """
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
        # Reset seed for each sleep variable to match original SLURM worker seeds.
        # Worker 0 (PSQI Total) used seed+0, worker 1 (C1) used seed+7, etc.
        np.random.seed(seed + si * 7)

        for m1_label, m1_col_name in pain_vars:
            for m2_label, m2_col_name in cog_vars:
                print(f'  {x_label} -> {m1_label} -> {m2_label} ...', flush=True)

                # Pairwise complete cases across all 4 analysis variables + covariates
                cols = list(set([x_col_name, m1_col_name, m2_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)     # sleep (X)
                m1 = sub[m1_col_name].values.astype(float)    # pain (M1, zero-inflated)
                m2 = sub[m2_col_name].values.astype(float)    # cognition (M2, continuous)
                y = sub[y_col].values.astype(float)           # gait (Y)
                cov = sub[cov_cols].values.astype(float)

                # Compute all 6 observed indirect effects
                orig = serial_mediation(x, m1, m2, y, cov)
                if orig is None:
                    continue
                (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
                 ind1, ind2, ind3, total_ind, ind4, ind5) = orig

                # --- Jackknife all 6 indirect effects simultaneously ---
                # One pass through N leave-one-out samples gives jackknife values
                # for ALL effects, avoiding redundant computation.
                ind_keys = ['ind1', 'ind2', 'ind3', 'total', 'ind4', 'ind5']
                jack = {k: np.zeros(n) for k in ind_keys}
                for i in range(n):
                    idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
                    res_j = serial_mediation(x[idx], m1[idx], m2[idx], y[idx], cov[idx])
                    if res_j is None:
                        # Jackknife failure: use observed values as fallback
                        jack['ind1'][i] = ind1
                        jack['ind2'][i] = ind2
                        jack['ind3'][i] = ind3
                        jack['total'][i] = total_ind
                        jack['ind4'][i] = ind4
                        jack['ind5'][i] = ind5
                    else:
                        # Extract indirect effects from positions 10-15 of the tuple
                        jack['ind1'][i] = res_j[10]
                        jack['ind2'][i] = res_j[11]
                        jack['ind3'][i] = res_j[12]
                        jack['total'][i] = res_j[13]
                        jack['ind4'][i] = res_j[14]
                        jack['ind5'][i] = res_j[15]

                # --- Bootstrap all 6 indirect effects simultaneously ---
                boot = {k: np.zeros(n_boot) for k in ind_keys}
                n_failed = 0
                for i in range(n_boot):
                    idx = np.random.randint(0, n, size=n)
                    res_i = serial_mediation(x[idx], m1[idx], m2[idx], y[idx], cov[idx])
                    if res_i is None:
                        # Failed bootstrap: assign zero to all effects (conservative)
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

                # --- BCa inference for each of the 6 indirect effects ---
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

    # --- FDR correction ---
    # Applied separately for each of the 6 indirect effects, and within each
    # effect separately for PSQI Total vs Components families.
    # This means e.g. ind2 FDR for Components is based on 105 tests (7 sleep × 15 combos).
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

    # Report ind2 (serial) as the primary result of interest
    n_sig_ind2 = (rdf['ind2_p'] < 0.05).sum()
    n_fdr_ind2 = (rdf['ind2_FDR'] < 0.05).sum()
    print(f"\n  Serial indirect (ind2): {n_sig_ind2}/{len(rdf)} uncorrected, {n_fdr_ind2}/{len(rdf)} FDR")
    print(f"  Saved: {outpath}")


# ============================================================
# ANALYSIS 4: Moderated Mediation — Cognition moderates path b
# ============================================================
#
# Tests whether the indirect effect Sleep → Pain → Gait varies by cognition level.
# Cognition (W) moderates the b-path (Pain → Gait), not the a-path.
#
# Model:
#   Two-part a-path (same as Analysis 1 — no moderation here):
#     Part 1: P(M>0) ~ X + cov         → g1
#     Part 2: M|M>0 ~ X + cov          → a1
#     dEdX = g1*E(M|M>0) + P(M>0)*a1
#   b-path (moderated): Y ~ X + M + W + M*W + cov
#     b1 = M main effect, b3 = M*W interaction
#
# Conditional indirect at W = w:
#   indirect(w) = dEdX * (b1 + b3*w)
#
# Index of Moderated Mediation (IMM):
#   IMM = dEdX * b3
#   (rate of change of indirect effect per unit increase in W)
#
# 8 sleep × 7 cog (5 tests + PC1 + PC2) × 3 pain = 168 models.

def twopart_modmed(x, m, y, w, cov):
    """Two-part a-path + moderated b-path.

    b-path includes M*W interaction to test if the pain→gait effect
    depends on the level of cognitive functioning (W).

    Returns (g1, a1, b1, b3, c_prime, p_pain, e_m_pos, dEdX, imm) or None.
    """
    n = len(x)
    ones = np.ones(n)

    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic P(M>0) ~ X + cov (unmoderated)
    X_logit = np.column_stack([ones, x, cov])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]
    p_pain = m_binary.mean()

    # Part 2: OLS M|M>0 ~ X + cov (unmoderated)
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]
    e_m_pos = m[mask].mean()

    # b-path: Y ~ X + M + W + M*W + cov (moderated by W)
    # b1 = main effect of M at W=0 (mean, since W is centered)
    # b3 = M×W interaction (how much b1 changes per unit W)
    mw = m * w
    Xb = np.column_stack([ones, x, m, w, mw, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]  # M main effect
    b3 = beta_b[4]  # M*W interaction

    # Marginal effect of X on E(M) (unmoderated a-path)
    dEdX = g1 * e_m_pos + p_pain * a1

    # IMM = dEdX * b3 (how fast the indirect effect changes per unit W)
    imm = dEdX * b3

    return g1, a1, b1, b3, c_prime, p_pain, e_m_pos, dEdX, imm


def run_cogmod_bpath(df, outdir, n_boot, seed):
    """Analysis 4: Cognition moderates the Pain → Gait b-path (168 models).

    Tests whether cognitive functioning changes the strength of the pain-to-gait
    relationship. The a-path (sleep→pain) is unmoderated; only the b-path
    (pain→gait) includes a pain × cognition interaction term.

    8 sleep × 3 pain × 7 cognition moderators = 168 models.
    The 7 moderators = 5 individual tests + PC1 + PC2 (PCA composites).

    For each model, we test:
      - IMM (Index of Moderated Mediation): does the indirect effect change
        with cognition level? IMM = dEdX * b3. If IMM is significant, the
        mediation effect depends on how well the person thinks.
      - Conditional indirect effects at W = -1SD, mean, +1SD: what is the
        indirect effect for someone with low, average, or high cognition?
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 4: Moderated Mediation — Cognition moderates path b")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    n_alpha = 1000000

    # 7 cognitive moderators: 5 individual tests + 2 PCA composites
    cog_moderators = list(cfg['cog_vars'].items()) + [
        ('Cognition PC1', 'cog_pc1'),
        ('Cognition PC2', 'cog_pc2'),
    ]

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)  # match original SLURM worker seed offsets
        for w_label, w_col_name in cog_moderators:
            for m_label, m_col_name in pain_vars:
                print(f'  {x_label}: {w_label} x {m_label} ...', flush=True)

                # Pairwise complete cases (need X, M, W, Y, and covariates)
                cols = list(set([x_col_name, m_col_name, w_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)      # sleep predictor (X)
                m = sub[m_col_name].values.astype(float)       # pain mediator (M)
                y = sub[y_col].values.astype(float)            # gait outcome (Y)
                w_raw = sub[w_col_name].values.astype(float)   # cognition moderator (W)
                cov = sub[cov_cols].values.astype(float)

                # Mean-center W so that b1 (the M main effect) represents the
                # pain→gait effect at AVERAGE cognition, and b3 represents how
                # much the pain→gait effect changes per unit increase in W.
                w = w_raw - w_raw.mean()
                w_sd = w.std(ddof=1)  # SD used for conditional probing at ±1SD

                # Compute observed IMM and path coefficients
                orig = twopart_modmed(x, m, y, w, cov)
                if orig is None:
                    continue
                g1, a1, b1, b3, c_prime, p_pain, e_m_pos, dEdX, imm = orig

                # --- Conditional indirect effects at 3 representative W values ---
                # These show the indirect effect for someone at low (-1SD),
                # average (0 = centered mean), and high (+1SD) cognition.
                # indirect(w) = dEdX * (b1 + b3*w)
                w_levels = {'low (-1SD)': -w_sd, 'mean': 0.0, 'high (+1SD)': w_sd}
                cond_indirect = {}
                for wlab, wval in w_levels.items():
                    cond_indirect[wlab] = dEdX * (b1 + b3 * wval)

                # --- Jackknife for IMM and conditional indirect effects ---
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
                        # Recompute conditional indirect from jackknife coefficients
                        for wlab, wval in w_levels.items():
                            jack_cind[wlab][i] = dEdX_j * (b1_j + b3_j * wval)

                # --- Bootstrap for IMM and conditional indirect effects ---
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

                # --- BCa inference ---
                # Primary test: IMM — is the moderation significant?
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

                # Secondary: conditional indirect effects at low/mean/high cognition
                # These are informative even if IMM is non-significant — they show
                # the indirect effect size at different cognition levels.
                for wlab in ['low (-1SD)', 'mean', 'high (+1SD)']:
                    ci = bca_ci(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab])
                    p = bca_pvalue(boot_cind[wlab], cond_indirect[wlab], jack_cind[wlab], n_alpha)
                    # Create safe column name: "low_m1SD", "mean", "high_p1SD"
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

    # FDR on IMM p-values, separately within PSQI Total and Components families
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
#
# Tests whether cognition (W) moderates the Sleep → Pain a-path.
# The b-path is unmoderated.
#
# Model:
#   Part 1: P(M>0) ~ X + W + X*W + cov  → g1 (X main), g3 (X*W interaction)
#   Part 2: M|M>0 ~ X + W + X*W + cov   → a1 (X main), a3 (X*W interaction)
#   b-path: Y ~ X + M + cov              → b1 (M→Y), c' (X→Y direct)
#
# Conditional dEdX at W = w:
#   dEdX(w) = [g1 + g3*w]*E(M|M>0) + P(M>0)*[a1 + a3*w]
#
# Conditional indirect:
#   indirect(w) = dEdX(w) * b1
#
# IMM = [g3*E(M|M>0) + P(M>0)*a3] * b1
#
# 8 sleep × 5 cog (individual tests only, no PCs) × 3 pain = 120 models.

def twopart_modmed_apath(x, m, y, w, cov):
    """Two-part a-path with X*W moderation + unmoderated b-path.

    Returns (g1, g3, a1, a3, b1, c_prime, p_pain, e_m_pos, dEdX, imm) or None.
    """
    n = len(x)
    ones = np.ones(n)
    xw = x * w  # sleep × cognition interaction

    m_binary = (m > 0).astype(float)
    n_pos = int(m_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic P(M>0) ~ X + W + X*W + cov
    # g1 = X main effect on pain prevalence
    # g3 = X*W interaction (does cognition change how sleep affects pain prevalence?)
    X_logit = np.column_stack([ones, x, w, xw, cov])
    gamma = logistic_coefs(X_logit, m_binary)
    g1 = gamma[1]   # X main
    g3 = gamma[3]   # X*W interaction
    p_pain = m_binary.mean()

    # Part 2: OLS M|M>0 ~ X + W + X*W + cov
    # a1 = X main effect on pain severity (among those with pain)
    # a3 = X*W interaction on pain severity
    mask = m > 0
    X_lin = np.column_stack([ones[mask], x[mask], w[mask], (x*w)[mask], cov[mask]])
    beta_a = ols_beta(X_lin, m[mask])
    a1 = beta_a[1]   # X main
    a3 = beta_a[3]   # X*W interaction
    e_m_pos = m[mask].mean()

    # b-path: Y ~ X + M + cov (no W — moderation is only on the a-path)
    Xb = np.column_stack([ones, x, m, cov])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]
    b1 = beta_b[2]

    # dEdX at W=0 (mean, since W is centered)
    dEdX = g1 * e_m_pos + p_pain * a1

    # IMM = [g3*E(M|M>0) + P(M>0)*a3] * b1
    # Rate of change of the indirect effect per unit increase in W
    imm = (g3 * e_m_pos + p_pain * a3) * b1

    return g1, g3, a1, a3, b1, c_prime, p_pain, e_m_pos, dEdX, imm


def run_cogmod_apath(df, outdir, n_boot, seed):
    """Analysis 5: Cognition moderates the Sleep → Pain a-path (120 models).

    Tests whether cognitive functioning changes how strongly sleep disturbance
    translates into pain. The moderation is on the a-path (sleep→pain),
    while the b-path (pain→gait) is unmoderated.

    8 sleep × 5 cognitive moderators × 3 pain = 120 models.
    Only 5 individual tests (no PCA composites) are used as moderators here,
    unlike Analysis 4 which uses 7 (5 individual + 2 PCs).

    The IMM here = [g3*E(M|M>0) + P(M>0)*a3] * b1, which is the rate of
    change of the indirect effect per unit increase in cognition. A significant
    IMM would mean that people with better/worse cognition show a different
    sleep→pain→gait mediation strength.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 5: Moderated Mediation — Cognition moderates path a")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_moderators = list(cfg['cog_vars'].items())  # 5 individual tests only (no PCs)
    n_alpha = 1000000

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)  # match original SLURM worker seed offsets
        for w_label, w_col_name in cog_moderators:
            for m_label, m_col_name in pain_vars:
                print(f'  {x_label}: {w_label} x {m_label} ...', flush=True)

                # Pairwise complete cases
                cols = list(set([x_col_name, m_col_name, w_col_name, y_col] + cov_cols))
                sub = df[cols].dropna()
                n = len(sub)
                if n < 30:
                    continue

                x = sub[x_col_name].values.astype(float)      # sleep predictor (X)
                m = sub[m_col_name].values.astype(float)       # pain mediator (M)
                y = sub[y_col].values.astype(float)            # gait outcome (Y)
                w_raw = sub[w_col_name].values.astype(float)   # cognition moderator (W)
                cov = sub[cov_cols].values.astype(float)

                # Mean-center W so that main effects (g1, a1) are interpretable
                # as the effect at average cognition (W=0 after centering)
                w = w_raw - w_raw.mean()
                w_sd = w.std(ddof=1)  # for probing at ±1SD

                # Compute observed IMM and path coefficients
                orig = twopart_modmed_apath(x, m, y, w, cov)
                if orig is None:
                    continue
                g1, g3, a1, a3, b1, c_prime, p_pain, e_m_pos, dEdX, imm = orig

                # --- Conditional indirect effects at 3 representative W levels ---
                # Unlike Analysis 4 where moderation was on b-path, here the
                # a-path coefficients (both logistic g1+g3*w and OLS a1+a3*w)
                # change with W, so dEdX itself is a function of w:
                #   dEdX(w) = [g1 + g3*w] * E(M|M>0) + P(M>0) * [a1 + a3*w]
                #   indirect(w) = dEdX(w) * b1
                w_levels = {'low (-1SD)': -w_sd, 'mean': 0.0, 'high (+1SD)': w_sd}
                cond_indirect = {}
                for wlab, wval in w_levels.items():
                    dEdX_w = (g1 + g3 * wval) * e_m_pos + p_pain * (a1 + a3 * wval)
                    cond_indirect[wlab] = dEdX_w * b1

                # --- Jackknife for IMM and conditional indirect effects ---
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
                        # Recompute conditional indirect with jackknife coefficients
                        for wlab, wval in w_levels.items():
                            dEdX_j = (g1_j + g3_j * wval) * em_j + p_j * (a1_j + a3_j * wval)
                            jack_cind[wlab][i] = dEdX_j * b1_j

                # --- Bootstrap for IMM and conditional indirect effects ---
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

                # BCa inference for the IMM (primary test of moderation)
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

    # FDR on IMM p-values within PSQI vs Components families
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
#
# Tests whether cognition mediates the sleep → gait relationship
# (i.e., does sleep affect gait through cognitive decline, bypassing pain?).
#
# Standard OLS mediation (cognition is continuous):
#   a-path: M ~ X + Age + Sex       → a1 (sleep → cognition)
#   b-path: Y ~ X + M + Age + Sex   → b1 (cognition → gait)
#   indirect = a1 * b1
#
# 8 sleep × 7 mediators (5 individual + PC1 + PC2) = 56 models.

def run_sleep_cog_gait(df, outdir, n_boot, seed):
    """Analysis 6: Standard OLS mediation — Sleep → Cognition → Gait (56 models).

    Tests whether sleep disturbance affects gait through cognitive impairment,
    BYPASSING pain entirely. This is a direct sleep→cognition→gait pathway
    (unlike Analysis 3 which routes through pain first).

    8 sleep × 7 cognitive mediators = 56 models.
    The 7 mediators = 5 individual tests + PC1 (general cognition) + PC2
    (speed vs fluency contrast).

    Uses the same _run_standard_mediation_model() helper as Analysis 2,
    just with different X (sleep instead of pain) and M (cognition) variables.

    FDR is applied in two families (PSQI Total vs Components), same rationale
    as Analysis 1.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 6: Standard Mediation — Sleep → Cognition → Gait")
    print("=" * 70)

    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    n_alpha = 1000000

    # 7 cognitive mediators: 5 individual tests + 2 PCA composites
    all_mediators = list(cfg['cog_vars'].items()) + [
        ('Cognition PC1', 'cog_pc1'),
        ('Cognition PC2', 'cog_pc2'),
    ]

    results = []
    for si, (x_label, x_col_name) in enumerate(sleep_vars):
        np.random.seed(seed + si * 7)  # match original SLURM worker seed offsets
        for m_label, m_col_name in all_mediators:
            print(f'  {x_label} -> {m_label} ...', flush=True)
            # Reuse the standard mediation helper (same as Analysis 2)
            res = _run_standard_mediation_model(
                x_col_name, m_col_name, y_col, cov_cols, df, n_boot, n_alpha)
            if res:
                results.append({'Sleep_X': x_label, 'Cog_M': m_label,
                                'cog_col': m_col_name, **res})

    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        print("  No valid models.")
        return

    # FDR within PSQI Total (7 tests) vs Components (49 tests) families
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
#
# Reads the result CSVs from Analyses 1-3, extracts FDR-significant rows,
# and generates a formatted Word table with interpretation columns.

def run_summary_table(outdir):
    """Analysis 7: Generate a formatted Word table summarizing FDR-significant results.

    Reads the CSV outputs from Analyses 1-3, filters to FDR-significant rows,
    and creates a publication-ready Word document (.docx) with:
      - Section headers for each path type (Sleep→Pain→Gait, Serial, Pain→Cog→Gait)
      - For each significant model: indirect effect, 95% CI, V% (variance
        explained by indirect path), FDR-corrected p-value, plain-language
        interpretation, and whether the effect meets the clinical threshold
        (MCID >= 5 cm/s gait change)

    The table is formatted in landscape orientation with Calibri font,
    blue header row, and yellow section dividers.

    Only Analyses 1 (twopart), 2 (standard), and 3 (serial) are included
    in the summary because Analyses 4-6 yielded no FDR-significant results.
    """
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

    # --- Scale information for interpretable effect sizes ---
    # For each predictor variable: (max_value, meaningful_step, step_label, direction_word)
    # "meaningful_step" = a clinically/practically meaningful increment in the predictor.
    # For 0-21 and 0-100 scales: 10% of range. For 0-3 scales: 1 point (33%).
    # The "direction_word" describes what a higher score means (worse sleep, more pain).
    # These are used to convert raw indirect effects (per 1-unit predictor change)
    # into interpretable statements like "2-pt worse PSQI → X cm/s slower gait".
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
    # MCID = Minimal Clinically Important Difference for gait velocity
    # Perera et al. (2006) established 5 cm/s as a small meaningful change
    # in preferred gait speed in older adults.
    CLINICAL_THRESHOLD = 5.0  # cm/s

    # --- Formatting helpers for table cells ---

    def fmt_p(p):
        """Format p-value for APA-style table display.
        < .001 for very small; otherwise show 3 decimal places without leading zero."""
        p = float(p)
        if p < 0.001:
            return "< .001"
        elif p < 0.01:
            return f".{int(round(p*1000)):03d}"
        else:
            return f"{p:.3f}".lstrip('0')  # strip leading zero: 0.042 → .042

    def fmt_ci(lo, hi):
        """Format confidence interval as [lo, hi] with 2 decimal places."""
        return f"[{float(lo):.2f}, {float(hi):.2f}]"

    def fmt_eff(val):
        """Format effect size with 2 decimal places."""
        return f"{float(val):.2f}"

    def compute_vpct(indirect, c_prime):
        """Compute V% = percent of total effect explained by the indirect path.
        V% = |indirect| / (|indirect| + |c'|) × 100
        where c' is the direct effect (X→Y controlling for M).
        Uses absolute values because indirect and direct can have opposite signs."""
        ind = abs(float(indirect))
        cp = abs(float(c_prime))
        denom = ind + cp
        if denom < 1e-10:  # guard against division by zero
            return '\u2014'  # em dash
        return f"{(ind / denom) * 100:.1f}%"

    def compute_vpct_serial(ind2, total_ind, c_prime):
        """V% for the serial indirect effect specifically.
        V% = |ind2| / (|total_indirect| + |c'|) × 100
        where total_indirect = ind1 + ind2 + ind3 (all indirect paths combined)."""
        i2 = abs(float(ind2))
        ti = abs(float(total_ind))
        cp = abs(float(c_prime))
        denom = ti + cp
        if denom < 1e-10:
            return '\u2014'
        return f"{(i2 / denom) * 100:.1f}%"

    def make_interp_sleep(indirect, sleep_var):
        """Create plain-language interpretation for a sleep-based indirect effect.
        Example: '2-pt worse PSQI → 3.5 cm/s slower gait'
        Multiplies the per-unit indirect effect by the meaningful step size."""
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
        """Create plain-language interpretation for a pain-based indirect effect.
        Example: '2-pt more WOMAC → 1.2 cm/s slower gait'"""
        _, step, step_label, direction = x_info[pain_var]
        eff = abs(float(indirect)) * step
        short = {
            'WOMAC Pain': 'WOMAC',
            'GCPS Intensity': 'GCPS-I',
            'GCPS Disability': 'GCPS-D',
        }[pain_var]
        return f"{step_label} {direction} {short} \u2192 {eff:.1f} cm/s slower gait"

    def is_clinical(indirect, x_var):
        """Check if the gait change for a meaningful predictor shift meets MCID.
        Multiplies |indirect| by the meaningful step for that predictor.
        If the resulting gait change >= 5 cm/s, it's clinically meaningful."""
        _, step, _, _ = x_info[x_var]
        eff = abs(float(indirect)) * step
        return 'Yes' if eff >= CLINICAL_THRESHOLD else 'No'

    def short_sleep(name):
        """Abbreviate sleep variable names to fit in narrow table columns."""
        return {
            'C1: Sleep Quality': 'C1 Quality',
            'C2: Sleep Latency': 'C2 Latency',
            'C3: Sleep Duration': 'C3 Duration',
            'C4: Sleep Efficiency': 'C4 Efficiency',
            'C5: Sleep Disturbances': 'C5 Disturbances',
            'C6: Sleep Medication': 'C6 Medication',
            'C7: Daytime Dysfunction': 'C7 Dysfunction',
        }.get(name, name)

    # --- Read result CSVs from prior analyses and filter to FDR-significant ---
    # Each CSV was produced by Analyses 1-3. We read them as dicts so we can
    # access values by column name. Only rows passing FDR < 0.05 go into the table.
    import csv

    spg_path = os.path.join(outdir, 'twopart_mediation_results.csv')    # Analysis 1
    serial_path = os.path.join(outdir, 'serial_mediation_results.csv')   # Analysis 3
    pcg_path = os.path.join(outdir, 'standard_mediation_results.csv')    # Analysis 2

    # Analysis 1: Sleep → Pain → Gait (FDR on the indirect effect)
    rows_spg = []
    if os.path.exists(spg_path):
        with open(spg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05:
                    rows_spg.append(r)

    # Analysis 3: Serial (FDR on ind2, the serial path through both mediators)
    rows_serial = []
    if os.path.exists(serial_path):
        with open(serial_path) as f:
            for r in csv.DictReader(f):
                if float(r['ind2_FDR']) < 0.05:
                    rows_serial.append(r)

    # Analysis 2: Pain → Cognition → Gait (FDR on the indirect effect)
    rows_pcg = []
    if os.path.exists(pcg_path):
        with open(pcg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05:
                    rows_pcg.append(r)

    if not rows_spg and not rows_serial and not rows_pcg:
        print("  No FDR-significant results found. Skipping table.")
        return

    # --- Build Word document ---
    # Landscape orientation to fit all columns. Calibri 10pt is standard for tables.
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

    # Title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(
        'Table. Significant Unstandardized Indirect Effects and Variance '
        'Explained (V%) After FDR Correction'
    )
    r.bold = True
    r.font.size = Pt(11)

    # Subtitle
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

    n_rows = len(rows_spg) + len(rows_serial) + len(rows_pcg) + 3  # +3 section headers
    table = doc.add_table(rows=1 + n_rows, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Format header row with blue background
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
        """Add a yellow merged section header row."""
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
        """Add a data row; center-align numeric columns (index >= 4)."""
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

    # Sort order for consistent table layout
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

    # Section 2: Sleep → Pain → Cognition → Gait (serial)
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

    # Set column widths for readability
    col_widths = [Inches(1.3), Inches(0.9), Inches(0.9), Inches(0.65),
                  Inches(0.3), Inches(0.65), Inches(1.05), Inches(0.45), Inches(0.5),
                  Inches(2.5), Inches(0.4)]
    for i, width in enumerate(col_widths):
        for row in table.rows:
            row.cells[i].width = width

    # Compact row spacing
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)

    # Table note with definitions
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
    """Entry point: parse command-line arguments, load data, and dispatch to analyses."""
    parser = argparse.ArgumentParser(
        description='Behavioral mediation analyses for sleep, pain, cognition, and gait.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Paper analyses (run by default with --analysis all):
  twopart         Two-part mediation: Sleep -> Pain -> Gait (24 models)
  standard        Standard mediation: Pain -> Cognition -> Gait (15 models)
  serial          Serial mediation: Sleep -> Pain -> Cognition -> Gait (120 models)
  summary_table   Word document summarizing FDR-significant results

Supplementary analyses (require --supplementary flag):
  cogmod_bpath    Moderated mediation: cognition moderates Pain -> Gait (168 models)
  cogmod_apath    Moderated mediation: cognition moderates Sleep -> Pain (120 models)
  sleep_cog_gait  Standard mediation: Sleep -> Cognition -> Gait (56 models)
""")
    parser.add_argument('--data', required=True, help='Path to input CSV file')
    parser.add_argument('--analysis', default='all',
                        choices=['all', 'twopart', 'standard', 'serial',
                                 'cogmod_bpath', 'cogmod_apath', 'sleep_cog_gait',
                                 'summary_table'],
                        help='Which analysis to run (default: all)')
    parser.add_argument('--supplementary', action='store_true',
                        help='Include supplementary analyses (cogmod_bpath, cogmod_apath, '
                             'sleep_cog_gait). These require PCA and were not reported '
                             'in the paper.')
    parser.add_argument('--outdir', default='results', help='Output directory (default: results/)')
    parser.add_argument('--n-boot', type=int, default=10000,
                        help='Number of bootstrap resamples (default: 10000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    # Supplementary analyses (not reported in the paper — all yielded null results)
    supplementary_analyses = {'cogmod_bpath', 'cogmod_apath', 'sleep_cog_gait'}

    # If a specific supplementary analysis is requested without the flag, warn and enable
    if args.analysis in supplementary_analyses and not args.supplementary:
        print(f"NOTE: '{args.analysis}' is a supplementary analysis (not reported in the paper).")
        print("      Running it anyway. Use --supplementary with --analysis all to include all.")
        args.supplementary = True

    # Create output directory if it doesn't exist
    os.makedirs(args.outdir, exist_ok=True)

    # Summary table only reads existing CSV outputs — no data loading needed.
    # This allows re-generating the table without re-running analyses.
    if args.analysis == 'summary_table':
        run_summary_table(args.outdir)
        return

    # --- Load and prepare the data ---
    print(f"Loading data from: {args.data}")
    df = load_and_prepare(args.data)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    # PCA composites (cog_pc1, cog_pc2) are only needed for supplementary
    # analyses that use them as moderators (cogmod_bpath) or mediators
    # (sleep_cog_gait). The 3 paper analyses do not use PCA.
    needs_pca = (args.supplementary and args.analysis in ('all', 'cogmod_bpath', 'sleep_cog_gait'))
    if args.analysis in ('cogmod_bpath', 'sleep_cog_gait'):
        needs_pca = True  # always need PCA when specifically requesting these
    if needs_pca:
        df = compute_pca(df)

    # --- Dispatch to the requested analysis ---
    analysis = args.analysis

    # Paper analyses (Analyses 1-3): always run with --analysis all
    if analysis in ('all', 'twopart'):
        run_twopart_mediation(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'standard'):
        run_standard_mediation(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('all', 'serial'):
        run_serial_mediation(df, args.outdir, args.n_boot, args.seed)

    # Supplementary analyses (Analyses 4-6): only with --supplementary or when
    # explicitly requested via --analysis
    if analysis in ('cogmod_bpath',) or (analysis == 'all' and args.supplementary):
        run_cogmod_bpath(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('cogmod_apath',) or (analysis == 'all' and args.supplementary):
        run_cogmod_apath(df, args.outdir, args.n_boot, args.seed)

    if analysis in ('sleep_cog_gait',) or (analysis == 'all' and args.supplementary):
        run_sleep_cog_gait(df, args.outdir, args.n_boot, args.seed)

    # Summary table is last because it reads the CSVs produced by analyses 1-3
    if analysis in ('all', 'summary_table'):
        run_summary_table(args.outdir)

    print("\nDone.")


if __name__ == '__main__':
    main()
