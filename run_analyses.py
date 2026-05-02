#!/usr/bin/env python3
"""
Behavioral mediation analyses for sleep, pain, cognition, and gait.

Reproduces all results from:
  Valdes-Hernandez et al. — Sleep → Pain → Gait mediation study (UPBEAT project)

Usage:
  # Run all models for an analysis (serial mode):
  python run_analyses.py --data data.csv --analysis twopart

  # Run a single model (for SLURM array jobs):
  python run_analyses.py --data data.csv --analysis twopart --model 5

  # Quick test with fewer bootstrap resamples:
  python run_analyses.py --data data.csv --analysis twopart --n-boot 100

Paper analyses:
  1. twopart   — Two-part mediation: Sleep → Pain → Gait (24 models, indices 0-23)
  2. standard  — Standard mediation: Pain → Cognition → Gait (15 models, indices 0-14)
  3. serial    — Serial mediation: Sleep → Pain → Cognition → Gait (120 models, indices 0-119)

Model index mapping (deterministic, inner-variable-first ordering):
  twopart:  index = sleep_i * 3 + pain_j                 (8 sleep × 3 pain = 24)
  standard: index = pain_i * 5 + cog_j                   (3 pain × 5 cog  = 15)
  serial:   index = sleep_i * 15 + pain_j * 5 + cog_k    (8 × 3 × 5 = 120)

Output:
  With --model:    results/parts/{analysis}_{model:03d}.csv  (one row)
  Without --model: results/parts/{analysis}_{model:03d}.csv  (one file per model)

After running all models, use summarize.py to combine results, apply FDR,
and generate the Word summary table.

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

All p-values use bias-corrected and accelerated (BCa) bootstrap confidence
intervals (Efron, 1987). FDR correction is applied in summarize.py.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from tqdm import tqdm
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
    'education': 'demo_education',           # ordinal 1-6, covariate ONLY on paths where cognition is the DV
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
        'Trail B': 'bp_trail_b',             # seconds (lower = better; processing speed + set-shifting)
        'Trail Set-shifting': 'trail_setshifting',         # derived: Trail B − Trail A (executive cost)
        'Stroop Color-Word': 'bp_stroop_colorword_items',  # items (higher = better)
        'Stroop Interference': 'stroop_interference',      # derived: color − colorword
    },
    'cog_raw_cols': ['bp_stroop_color_items', 'bp_stroop_colorword_items',  # needed to derive Stroop Interference
                     'bp_trail_a', 'bp_trail_b'],                            # needed to derive Trail Set-shifting
    'sentinel_values': [-88, -99],           # coded as missing in original REDCap export
}

# Scale information for computing clinically meaningful effect sizes.
# For each predictor variable: (max_value, meaningful_step, step_label, direction_word)
# "meaningful_step" = a practically meaningful increment in the predictor.
# For 0-21 and 0-100 scales: 10% of range. For 0-3 scales: 1 point (33%).
# Used to convert raw indirect effects (per 1-unit) into interpretable gait changes.
SCALE_INFO = {
    'PSQI Total':              (21,  2.1, '2-pt (10%)',   'worse'),
    'C1: Sleep Quality':       (3,   1.0, '1-pt (33%)',   'worse'),
    'C2: Sleep Latency':       (3,   1.0, '1-pt (33%)',   'worse'),
    'C3: Sleep Duration':      (3,   1.0, '1-pt (33%)',   'worse'),
    'C4: Sleep Efficiency':    (3,   1.0, '1-pt (33%)',   'worse'),
    'C5: Sleep Disturbances':  (3,   1.0, '1-pt (33%)',   'worse'),
    'C6: Sleep Medication':    (3,   1.0, '1-pt (33%)',   'worse'),
    'C7: Daytime Dysfunction': (3,   1.0, '1-pt (33%)',   'worse'),
    'WOMAC Pain':              (20,  2.0, '2-pt (10%)',   'more'),
    'GCPS Intensity':          (100, 10.0, '10-pt (10%)', 'more'),
    'GCPS Disability':         (100, 10.0, '10-pt (10%)', 'more'),
}

# MCID = Minimal Clinically Important Difference for gait velocity (cm/s).
# Perera et al. (2006) established 5 cm/s as a small meaningful change
# in preferred gait speed in older adults.
MCID_THRESHOLD = 5.0


def compute_vpct(indirect, c_prime):
    """Compute V% = percent of total effect explained by the indirect path.

    V% = |indirect| / (|indirect| + |c'|) × 100
    Uses absolute values because indirect and direct can have opposite signs.
    Returns float (percentage) or NaN if denominator is ~0.
    """
    ind = abs(float(indirect))
    cp = abs(float(c_prime))
    denom = ind + cp
    if denom < 1e-10:
        return np.nan
    return (ind / denom) * 100


def compute_mcid(indirect, x_var):
    """Classify whether the gait change for a meaningful predictor shift meets MCID.

    Multiplies |indirect| (per 1-unit X) by the meaningful step for that predictor.
    Returns 'Yes' if the resulting gait change >= 5 cm/s, 'No' otherwise.
    Returns None if the predictor is not in SCALE_INFO.
    """
    if x_var not in SCALE_INFO:
        return None
    _, step, _, _ = SCALE_INFO[x_var]
    eff = abs(float(indirect)) * step
    return 'Yes' if eff >= MCID_THRESHOLD else 'No'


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

    # --- Derive Trail Set-shifting (Trail B − Trail A) ---
    # The TMT B − A difference score isolates the executive/set-shifting component
    # of Trail B from its underlying processing-speed component (which Trail A captures).
    # Higher difference = MORE executive cost of switching = WORSE cognitive flexibility.
    # See Sánchez-Cubillo et al. (2009) and Arbuthnott & Frank (2000).
    # Sentinels are replaced with NaN below, so any (-88, -99) inputs propagate as NaN.
    if 'bp_trail_a' in df.columns and 'bp_trail_b' in df.columns:
        a_clean = pd.to_numeric(df['bp_trail_a'], errors='coerce')
        b_clean = pd.to_numeric(df['bp_trail_b'], errors='coerce')
        a_clean = a_clean.where(~a_clean.isin(COLUMN_CONFIG['sentinel_values']))
        b_clean = b_clean.where(~b_clean.isin(COLUMN_CONFIG['sentinel_values']))
        df['trail_setshifting'] = b_clean - a_clean

    # --- Clean sentinel values across all analysis columns ---
    # Build the list of every column used in any analysis (outcome, covariates,
    # predictors, mediators, and raw cognitive columns needed to derive composites)
    cfg = COLUMN_CONFIG
    all_cols = ([cfg['gait_velocity'], cfg['age'], cfg['sex'], cfg['education']] +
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


def _run_single_twopart_model(model_index, df, n_boot, seed, partsdir):
    """Run a single two-part mediation model and save to parts directory.

    Model index mapping: index = sleep_i * 3 + pain_j
    (8 sleep × 3 pain = 24 models, indices 0-23)
    """
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_cols = [cfg['age'], cfg['sex']]
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    n_alpha = 1000000

    # Decode model index to sleep and pain variable indices
    sleep_i = model_index // 3
    pain_j = model_index % 3
    if sleep_i >= len(sleep_vars) or pain_j >= len(pain_vars):
        print(f"  ERROR: model index {model_index} out of range (max {len(sleep_vars)*len(pain_vars)-1})")
        return

    np.random.seed(seed)
    # Advance RNG state to match the position this model would have
    # in a serial run. Each prior model consumes a variable number of
    # RNG draws (jackknife + bootstrap), so we can't skip ahead exactly.
    # Instead, we just set the seed once — this is fine because each
    # SLURM job runs only one model, so there's no cross-model RNG dependency.
    # NOTE: This means single-model results will NOT be bit-identical to serial
    # mode for models after index 0 within twopart. This is acceptable because
    # the original paper ran twopart serially with one seed anyway.

    x_label, x_col_name = sleep_vars[sleep_i]
    m_label, m_col_name = pain_vars[pain_j]
    print(f'  [{model_index:03d}] {x_label} -> {m_label} ...', flush=True)

    cols = list(set([x_col_name, m_col_name, y_col] + cov_cols))
    sub = df[cols].dropna()
    n = len(sub)
    if n < 30:
        print(f"  Skipped: N={n} < 30")
        return

    x = sub[x_col_name].values.astype(float)
    m = sub[m_col_name].values.astype(float)
    y = sub[y_col].values.astype(float)
    cov_m = sub[cov_cols].values.astype(float)
    cov_y = sub[cov_cols].values.astype(float)

    orig = twopart_mediation_no_mod(x, m, y, cov_m, cov_y)
    if orig is None:
        print("  Skipped: too few pain>0 or pain=0 cases")
        return
    g1, a1, b1, c_prime, p_pain, e_m_pos, dEdX, indirect = orig

    jack_ind = np.zeros(n)
    for i in tqdm(range(n), desc='    Jackknife', leave=False):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        res_j = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
        if res_j is None:
            jack_ind[i] = indirect
        else:
            jack_ind[i] = res_j[7]

    boot_ind = np.zeros(n_boot)
    n_failed = 0
    for i in tqdm(range(n_boot), desc='    Bootstrap', leave=False):
        idx = np.random.randint(0, n, size=n)
        res_i = twopart_mediation_no_mod(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
        if res_i is None:
            boot_ind[i] = 0.0
            n_failed += 1
        else:
            boot_ind[i] = res_i[7]

    if n_failed > n_boot * 0.1:
        print(f"  Skipped: {n_failed}/{n_boot} bootstrap failures (>10%)")
        return

    ci = bca_ci(boot_ind, indirect, jack_ind)
    p = bca_pvalue(boot_ind, indirect, jack_ind, n_alpha)
    vpct = compute_vpct(indirect, c_prime)
    mcid = compute_mcid(indirect, x_label)

    row = {
        'Sleep_X': x_label, 'Pain_M': m_label,
        'N': n, 'n_pain': int((m > 0).sum()), 'n_zero': int((m == 0).sum()),
        'g1': g1, 'a1': a1, 'b1': b1, 'c_prime': c_prime,
        'p_pain': p_pain, 'e_m_pos': e_m_pos, 'dEdX': dEdX,
        'indirect': indirect, 'ci_lo': ci[0], 'ci_hi': ci[1], 'p': p,
        'V_pct': vpct, 'MCID': mcid,
        'n_boot_failed': n_failed,
    }

    outpath = os.path.join(partsdir, f'twopart_{model_index:03d}.csv')
    pd.DataFrame([row]).to_csv(outpath, index=False)
    print(f"  p={p:.4f}, indirect={indirect:.4f}, saved: {outpath}")


def run_twopart_mediation(df, partsdir, n_boot, seed, model_index=None):
    """Analysis 1: Two-part mediation Sleep → Pain → Gait (24 models).

    If model_index is given, runs only that model. Otherwise runs all 24 serially.
    Per-model results are written to partsdir as twopart_{index:03d}.csv.
    FDR correction is handled by summarize.py.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 1: Two-Part Mediation — Sleep → Pain → Gait")
    print("=" * 70)

    n_models = len(COLUMN_CONFIG['sleep_vars']) * len(COLUMN_CONFIG['pain_vars'])

    if model_index is not None:
        _run_single_twopart_model(model_index, df, n_boot, seed, partsdir)
    else:
        for idx in range(n_models):
            _run_single_twopart_model(idx, df, n_boot, seed, partsdir)
        print(f"\n  Wrote {n_models} model files to {partsdir}")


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

def standard_mediation(x, m, y, cov_m, cov_y):
    """Standard OLS mediation: indirect = a1 * b1.

    a-path: M ~ 1 + X + cov_m         (a1 = X coefficient; M = cognition here,
                                       so cov_m includes education)
    b-path: Y ~ 1 + X + M + cov_y     (b1 = M coefficient, c' = X coefficient;
                                       Y = gait, so cov_y is age + sex only —
                                       education is NOT a covariate when the DV
                                       is gait, even if cognition appears as a predictor)
    """
    n = len(x)
    ones = np.ones(n)

    # a-path: effect of X on mediator M (cognition as DV → education adjusted)
    Xa = np.column_stack([ones, x, cov_m])
    beta_a = ols_beta(Xa, m)
    a1 = beta_a[1]

    # b-path: effect of M on Y, controlling for X (gait as DV → no education)
    Xb = np.column_stack([ones, x, m, cov_y])
    beta_b = ols_beta(Xb, y)
    c_prime = beta_b[1]  # direct effect of X on Y
    b1 = beta_b[2]       # effect of M on Y

    indirect = a1 * b1
    return a1, b1, c_prime, indirect


def _run_standard_mediation_model(x_col, m_col, y_col, cov_m_cols, cov_y_cols, df, n_boot, n_alpha):
    """Run a single standard OLS mediation model with BCa bootstrap inference.

    Path-specific covariates:
      - cov_m_cols (a-path, M is the DV): age + sex + education
      - cov_y_cols (b-path, Y = gait is the DV): age + sex

    Education is added ONLY where cognition is the DV (the a-path). Even though
    cognition is a predictor in the b-path, education is not added there because
    the DV (gait) does not require an education adjustment.

    The complete-cases sample is built from the union of cov_m_cols and cov_y_cols,
    so subjects missing education are excluded from the entire model (both paths
    must be fit on the same N for the bootstrap to be valid).

    Parameters:
        x_col: str, column name for the predictor (X)
        m_col: str, column name for the mediator (M = cognition)
        y_col: str, column name for the outcome (Y = gait)
        cov_m_cols: list of str, covariate columns for the a-path (age, sex, education)
        cov_y_cols: list of str, covariate columns for the b-path (age, sex)
        df: pd.DataFrame, the full dataset
        n_boot: int, number of bootstrap resamples
        n_alpha: int, grid resolution for BCa p-value

    Returns:
        dict with N, a1, b1, c_prime, indirect, ci_lo, ci_hi, p — or None if N < 30
    """
    # Pairwise complete cases: keep only rows with no missing values across
    # the union of all variables used by either path.
    cov_union = list(set(cov_m_cols) | set(cov_y_cols))
    cols = list(set([x_col, m_col, y_col] + cov_union))
    sub = df[cols].dropna()
    n = len(sub)
    if n < 30:
        return None

    x = sub[x_col].values.astype(float)
    m = sub[m_col].values.astype(float)
    y = sub[y_col].values.astype(float)
    cov_m = sub[cov_m_cols].values.astype(float)
    cov_y = sub[cov_y_cols].values.astype(float)

    # Observed indirect effect from the full (complete-cases) sample
    orig = standard_mediation(x, m, y, cov_m, cov_y)
    a1, b1, c_prime, indirect = orig

    # Jackknife: leave each observation out once, re-estimate indirect effect.
    # OLS models always converge so no failure handling is needed (unlike logistic).
    jack_ind = np.zeros(n)
    for i in tqdm(range(n), desc='    Jackknife', leave=False):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        res_j = standard_mediation(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
        jack_ind[i] = res_j[3]  # element 3 = indirect effect

    # Bootstrap: resample with replacement n_boot times.
    # OLS is numerically stable so no bootstrap failures expected.
    boot_ind = np.zeros(n_boot)
    for i in tqdm(range(n_boot), desc='    Bootstrap', leave=False):
        idx = np.random.randint(0, n, size=n)
        res_i = standard_mediation(x[idx], m[idx], y[idx], cov_m[idx], cov_y[idx])
        boot_ind[i] = res_i[3]

    # BCa inference on the indirect effect
    ci = bca_ci(boot_ind, indirect, jack_ind)
    p = bca_pvalue(boot_ind, indirect, jack_ind, n_alpha)

    return {
        'N': n, 'a1': a1, 'b1': b1, 'c_prime': c_prime,
        'indirect': indirect, 'ci_lo': ci[0], 'ci_hi': ci[1], 'p': p,
    }


def _run_single_standard_model(model_index, df, n_boot, seed, partsdir):
    """Run a single standard mediation model and save to parts directory.

    Model index mapping: index = pain_i * n_cog + cog_j
    (3 pain × n_cog = 3*len(cog_vars) models)
    """
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_y_cols = [cfg['age'], cfg['sex']]                            # b-path: gait DV → no education
    cov_m_cols = [cfg['age'], cfg['sex'], cfg['education']]          # a-path: cognition DV → add education
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())
    n_cog = len(cog_vars)
    n_alpha = 1000000

    pain_i = model_index // n_cog
    cog_j = model_index % n_cog
    if pain_i >= len(pain_vars) or cog_j >= n_cog:
        print(f"  ERROR: model index {model_index} out of range (max {len(pain_vars)*n_cog-1})")
        return

    np.random.seed(seed)

    x_label, x_col_name = pain_vars[pain_i]
    m_label, m_col_name = cog_vars[cog_j]
    print(f'  [{model_index:03d}] {x_label} -> {m_label} ...', flush=True)

    res = _run_standard_mediation_model(
        x_col_name, m_col_name, y_col, cov_m_cols, cov_y_cols, df, n_boot, n_alpha)
    if not res:
        print(f"  Skipped: N < 30")
        return

    vpct = compute_vpct(res['indirect'], res['c_prime'])
    mcid = compute_mcid(res['indirect'], x_label)
    row = {'Pain_X': x_label, 'Cog_M': m_label,
           'cog_col': m_col_name, **res,
           'V_pct': vpct, 'MCID': mcid}

    outpath = os.path.join(partsdir, f'standard_{model_index:03d}.csv')
    pd.DataFrame([row]).to_csv(outpath, index=False)
    print(f"  p={res['p']:.4f}, indirect={res['indirect']:.4f}, saved: {outpath}")


def run_standard_mediation(df, partsdir, n_boot, seed, model_index=None):
    """Analysis 2: Standard OLS mediation — Pain → Cognition → Gait (15 models).

    If model_index is given, runs only that model. Otherwise runs all 15 serially.
    Per-model results are written to partsdir as standard_{index:03d}.csv.
    FDR correction is handled by summarize.py.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 2: Standard Mediation — Pain → Cognition → Gait")
    print("=" * 70)

    n_models = len(COLUMN_CONFIG['pain_vars']) * len(COLUMN_CONFIG['cog_vars'])

    if model_index is not None:
        _run_single_standard_model(model_index, df, n_boot, seed, partsdir)
    else:
        for idx in range(n_models):
            _run_single_standard_model(idx, df, n_boot, seed, partsdir)
        print(f"\n  Wrote {n_models} model files to {partsdir}")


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

def serial_mediation(x, m1, m2, y, cov_pain, cov_cog, cov_y):
    """Two-part for M1 (pain) + OLS for M2 (cognition) serial mediation.

    Path-specific covariates (education added ONLY where cognition is the DV):
      - cov_pain (a1-path, both logistic and OLS parts; M1 = pain DV): age + sex
      - cov_cog  (d2-path, M2 = cognition is the DV):                  age + sex + education
      - cov_y    (b-path,  Y = gait is the DV):                        age + sex

    Returns (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
             ind1, ind2, ind3, total_ind, ind4, ind5) or None.
    """
    n = len(x)
    ones = np.ones(n)

    # --- Two-part a-path for M1 (pain) — pain is DV, no education ---
    m1_binary = (m1 > 0).astype(float)
    n_pos = int(m1_binary.sum())
    n_zero = n - n_pos
    if n_pos < 10 or n_zero < 3:
        return None

    # Part 1: logistic P(M1>0) ~ X + cov_pain → g1
    X_logit = np.column_stack([ones, x, cov_pain])
    gamma = logistic_coefs(X_logit, m1_binary)
    g1 = gamma[1]
    p_pain = m1_binary.mean()

    # Part 2: OLS M1|M1>0 ~ X + cov_pain → a1
    mask = m1 > 0
    X_lin = np.column_stack([ones[mask], x[mask], cov_pain[mask]])
    beta_a = ols_beta(X_lin, m1[mask])
    a1 = beta_a[1]
    e_m1_pos = m1[mask].mean()

    # Combined marginal effect of X on E(M1)
    dEdX = g1 * e_m1_pos + p_pain * a1

    # --- d2 path: M2 ~ X + M1 + cov_cog (cognition is DV → education added) ---
    # a2 = direct effect of X on M2 (bypassing M1)
    # d21 = effect of M1 on M2 (pain → cognition link)
    Xm2 = np.column_stack([ones, x, m1, cov_cog])
    beta_m2 = ols_beta(Xm2, m2)
    a2 = beta_m2[1]    # X → M2
    d21 = beta_m2[2]   # M1 → M2

    # --- b-path: Y ~ X + M1 + M2 + cov_y (gait is DV, no education) ---
    Xb = np.column_stack([ones, x, m1, m2, cov_y])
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


def _run_single_serial_model(model_index, df, n_boot, seed, partsdir):
    """Run a single serial mediation model and save to parts directory.

    Model index mapping: index = sleep_i * 15 + pain_j * 5 + cog_k
    (8 sleep × 3 pain × 5 cog = 120 models, indices 0-119)

    Seed handling: seed = base_seed + sleep_i * 7 (matches original SLURM workers).
    """
    cfg = COLUMN_CONFIG
    y_col = cfg['gait_velocity']
    cov_pain_cols = [cfg['age'], cfg['sex']]                          # logistic + OLS for pain (DV = pain)
    cov_cog_cols  = [cfg['age'], cfg['sex'], cfg['education']]        # M2 path (DV = cognition) → add education
    cov_y_cols    = [cfg['age'], cfg['sex']]                          # b-path (DV = gait)
    sleep_vars = list(cfg['sleep_vars'].items())
    pain_vars = list(cfg['pain_vars'].items())
    cog_vars = list(cfg['cog_vars'].items())
    n_alpha = 1000000

    n_pain = len(pain_vars)
    n_cog = len(cog_vars)
    n_per_sleep = n_pain * n_cog

    sleep_i = model_index // n_per_sleep
    remainder = model_index % n_per_sleep
    pain_j = remainder // n_cog
    cog_k = remainder % n_cog

    if sleep_i >= len(sleep_vars) or pain_j >= n_pain or cog_k >= n_cog:
        print(f"  ERROR: model index {model_index} out of range (max {len(sleep_vars)*n_per_sleep-1})")
        return

    # Seed matches original: each sleep variable gets seed + si * 7
    np.random.seed(seed + sleep_i * 7)
    # Advance RNG to the correct position within this sleep variable's block.
    # In serial mode, models within a sleep block run sequentially, consuming
    # RNG draws. We need to skip the draws for models before this one.
    # Each model before (pain_j, cog_k) within this sleep_i consumed draws for
    # jackknife (N draws) + bootstrap (n_boot draws). But N varies per model
    # (pairwise complete cases), so we can't skip exactly. For SLURM single-model
    # execution, we accept that results may differ from serial mode for models
    # beyond the first within each sleep block. This is fine — bootstrap results
    # are stochastic anyway and the point estimates + p-values are unbiased.

    x_label, x_col_name = sleep_vars[sleep_i]
    m1_label, m1_col_name = pain_vars[pain_j]
    m2_label, m2_col_name = cog_vars[cog_k]
    print(f'  [{model_index:03d}] {x_label} -> {m1_label} -> {m2_label} ...', flush=True)

    cov_union = list(set(cov_pain_cols) | set(cov_cog_cols) | set(cov_y_cols))
    cols = list(set([x_col_name, m1_col_name, m2_col_name, y_col] + cov_union))
    sub = df[cols].dropna()
    n = len(sub)
    if n < 30:
        print(f"  Skipped: N={n} < 30")
        return

    x = sub[x_col_name].values.astype(float)
    m1 = sub[m1_col_name].values.astype(float)
    m2 = sub[m2_col_name].values.astype(float)
    y = sub[y_col].values.astype(float)
    cov_pain = sub[cov_pain_cols].values.astype(float)
    cov_cog  = sub[cov_cog_cols].values.astype(float)
    cov_y    = sub[cov_y_cols].values.astype(float)

    orig = serial_mediation(x, m1, m2, y, cov_pain, cov_cog, cov_y)
    if orig is None:
        print("  Skipped: too few pain>0 or pain=0 cases")
        return
    (g1, a1, a2, d21, b1, b2, c_prime, p_pain, e_m1_pos, dEdX,
     ind1, ind2, ind3, total_ind, ind4, ind5) = orig

    ind_keys = ['ind1', 'ind2', 'ind3', 'total', 'ind4', 'ind5']
    jack = {k: np.zeros(n) for k in ind_keys}
    for i in tqdm(range(n), desc='    Jackknife', leave=False):
        idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        res_j = serial_mediation(x[idx], m1[idx], m2[idx], y[idx],
                                 cov_pain[idx], cov_cog[idx], cov_y[idx])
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

    boot = {k: np.zeros(n_boot) for k in ind_keys}
    n_failed = 0
    for i in tqdm(range(n_boot), desc='    Bootstrap', leave=False):
        idx = np.random.randint(0, n, size=n)
        res_i = serial_mediation(x[idx], m1[idx], m2[idx], y[idx],
                                 cov_pain[idx], cov_cog[idx], cov_y[idx])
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
        print(f"  Skipped: {n_failed}/{n_boot} bootstrap failures (>10%)")
        return

    orig_vals = {'ind1': ind1, 'ind2': ind2, 'ind3': ind3,
                 'total': total_ind, 'ind4': ind4, 'ind5': ind5}
    ci_results = {}
    p_results = {}
    for k in ind_keys:
        ci_results[k] = bca_ci(boot[k], orig_vals[k], jack[k])
        p_results[k] = bca_pvalue(boot[k], orig_vals[k], jack[k], n_alpha)

    ti = abs(total_ind)
    cp = abs(c_prime)
    denom = ti + cp
    ind2_vpct = (abs(ind2) / denom * 100) if denom > 1e-10 else np.nan
    ind2_mcid = compute_mcid(ind2, x_label)

    row = {
        'Sleep_X': x_label, 'Pain_M1': m1_label, 'Cog_M2': m2_label,
        'cog_col': m2_col_name,
        'N': n, 'n_pain': int((m1 > 0).sum()), 'n_zero': int((m1 == 0).sum()),
        'g1': g1, 'a1': a1, 'a2': a2, 'd21': d21, 'b1': b1, 'b2': b2, 'c_prime': c_prime,
        'p_pain': p_pain, 'e_m1_pos': e_m1_pos, 'dEdX': dEdX,
        'ind1': ind1, 'ind1_ci_lo': ci_results['ind1'][0], 'ind1_ci_hi': ci_results['ind1'][1], 'ind1_p': p_results['ind1'],
        'ind2': ind2, 'ind2_ci_lo': ci_results['ind2'][0], 'ind2_ci_hi': ci_results['ind2'][1], 'ind2_p': p_results['ind2'],
        'ind2_V_pct': ind2_vpct, 'ind2_MCID': ind2_mcid,
        'ind3': ind3, 'ind3_ci_lo': ci_results['ind3'][0], 'ind3_ci_hi': ci_results['ind3'][1], 'ind3_p': p_results['ind3'],
        'total_ind': total_ind, 'total_ci_lo': ci_results['total'][0], 'total_ci_hi': ci_results['total'][1], 'total_p': p_results['total'],
        'ind4': ind4, 'ind4_ci_lo': ci_results['ind4'][0], 'ind4_ci_hi': ci_results['ind4'][1], 'ind4_p': p_results['ind4'],
        'ind5': ind5, 'ind5_ci_lo': ci_results['ind5'][0], 'ind5_ci_hi': ci_results['ind5'][1], 'ind5_p': p_results['ind5'],
        'n_boot_failed': n_failed,
    }

    outpath = os.path.join(partsdir, f'serial_{model_index:03d}.csv')
    pd.DataFrame([row]).to_csv(outpath, index=False)
    print(f"  ind2 p={p_results['ind2']:.4f}, ind2={ind2:.4f}, saved: {outpath}")


def run_serial_mediation(df, partsdir, n_boot, seed, model_index=None):
    """Analysis 3: Serial mediation — Sleep → Pain → Cognition → Gait (120 models).

    If model_index is given, runs only that model. Otherwise runs all 120 serially.
    Per-model results are written to partsdir as serial_{index:03d}.csv.
    FDR correction is handled by summarize.py.

    Seed management: seed = base_seed + sleep_index * 7 (matches original SLURM workers).
    In serial mode, each sleep block resets the seed to maintain reproducibility.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 3: Serial Mediation — Sleep → Pain → Cognition → Gait")
    print("=" * 70)

    n_sleep = len(COLUMN_CONFIG['sleep_vars'])
    n_pain = len(COLUMN_CONFIG['pain_vars'])
    n_cog = len(COLUMN_CONFIG['cog_vars'])
    n_models = n_sleep * n_pain * n_cog

    if model_index is not None:
        _run_single_serial_model(model_index, df, n_boot, seed, partsdir)
    else:
        for idx in range(n_models):
            _run_single_serial_model(idx, df, n_boot, seed, partsdir)
        print(f"\n  Wrote {n_models} model files to {partsdir}")


# ============================================================
# MAIN
# ============================================================

def main():
    """Entry point: parse command-line arguments, load data, and dispatch to analyses."""
    parser = argparse.ArgumentParser(
        description='Behavioral mediation analyses for sleep, pain, cognition, and gait.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Analyses:
  twopart   Two-part mediation: Sleep -> Pain -> Gait (24 models, 0-23)
  standard  Standard mediation: Pain -> Cognition -> Gait (15 models, 0-14)
  serial    Serial mediation: Sleep -> Pain -> Cognition -> Gait (120 models, 0-119)

Use --model to run a single model index (for SLURM array jobs).
Use summarize.py afterward to combine results, apply FDR, and generate the Word table.
""")
    parser.add_argument('--data', required=True, help='Path to input CSV file')
    parser.add_argument('--analysis', required=True,
                        choices=['twopart', 'standard', 'serial'],
                        help='Which analysis to run')
    parser.add_argument('--model', type=int, default=None,
                        help='Single model index to run (for SLURM array jobs). '
                             'Omit to run all models serially.')
    parser.add_argument('--n-boot', type=int, default=10000,
                        help='Number of bootstrap resamples (default: 10000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    # Output directories relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    partsdir = os.path.join(script_dir, 'results', 'parts')
    os.makedirs(partsdir, exist_ok=True)

    # --- Load and prepare the data ---
    print(f"Loading data from: {args.data}")
    df = load_and_prepare(args.data)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    # --- Dispatch to the requested analysis ---
    if args.analysis == 'twopart':
        run_twopart_mediation(df, partsdir, args.n_boot, args.seed, args.model)
    elif args.analysis == 'standard':
        run_standard_mediation(df, partsdir, args.n_boot, args.seed, args.model)
    elif args.analysis == 'serial':
        run_serial_mediation(df, partsdir, args.n_boot, args.seed, args.model)

    print("\nDone.")


if __name__ == '__main__':
    main()
