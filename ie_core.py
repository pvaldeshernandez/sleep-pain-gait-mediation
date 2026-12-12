"""Canonical pieces for the indirect-effect (IE) analyses of the J Pain revision.

Concepts
--------
Two-part mediator (pain, zero-inflated):
    P(x)  = P(pain > 0 | x, covariates)           logistic, everyone
    mu(x) = E(pain | pain > 0, x, covariates)      OLS, people with pain
    E(x)  = P(x) * mu(x)                           expected pain
    dE/dx = g1 * P(1 - P) * mu + a1 * P            (g1 = logit slope, a1 = OLS slope)
Indirect effect of sleep x through pain, with a downstream multiplier (b1 for x -> pain -> gait,
d21 * b2 for x -> pain -> cognition -> gait):
    curve    : mult * dE/dx at each x              (cm/s per sleep point, continuous scales)
    jumps    : mult * [E(k + 1) - E(k)]            (cm/s per 1-point step, 0-3 scales)
    contrast : mult * [E(x') - E(x)]               (cm/s for a shift x -> x')
Covariates are held at one point (the sample means) in every bootstrap resample.

Inference: case-resampling bootstrap with bias-corrected and accelerated (BCa) intervals (Efron 1987;
acceleration from the jackknife). For an effect evaluated at several sleep values, a pointwise BCa band,
a simultaneous band (the BCa band at a calibrated level, so that 1 - alpha of the draws lie inside it at
every value at once) and one global p (H0: the effect is 0 at every value). Without jackknife values the
same functions give percentile intervals (z0 = acc = 0).

Variance-based effect sizes: commonality analysis of the outcome's variance after the covariates are
partialled out (Mood 1969). With one mediator, the X-M common part is Fairchild et al.'s (2009) R2_med;
with two serial mediators, the X-M1-M2 third-order common part is our extension. Partial r2 per path.

Reuses ols_beta and logistic_coefs from run_analyses.py.
"""
import itertools
import numpy as np
from scipy.stats import norm
from run_analyses import ols_beta, logistic_coefs


# ------------------------------------------------------------------ display names (figures and tables)

SLEEP_NAME = {'PSQI Total': 'PSQI global score', 'C1: Sleep Quality': 'C1 Subjective sleep quality',
              'C2: Sleep Latency': 'C2 Sleep latency', 'C3: Sleep Duration': 'C3 Sleep duration',
              'C4: Sleep Efficiency': 'C4 Habitual sleep efficiency', 'C5: Sleep Disturbances': 'C5 Sleep disturbances',
              'C6: Sleep Medication': 'C6 Use of sleep medication', 'C7: Daytime Dysfunction': 'C7 Daytime dysfunction'}
COG_NAME = {'Trail A': 'TMT-A', 'Trail B': 'TMT-B', 'Stroop Color-Word': 'Stroop Color-Word',
            'Stroop Interference': 'Stroop Interference'}


# ------------------------------------------------------------------ regression building blocks

def design(*blocks):
    """Design matrix: an intercept column followed by each block (a vector or an (n, k) array, k may be 0)."""
    n = len(np.asarray(blocks[0])) if blocks else 0
    return np.column_stack([np.ones(n)] + [np.asarray(b, float).reshape(n, -1) for b in blocks])


def r2(X, y):
    """R^2 of the OLS fit of y on the design X (X includes the intercept column)."""
    res = y - X @ ols_beta(X, y)
    return 1.0 - res.var() / y.var()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ two-part mediator

def fit_twopart(x, m, covs):
    """Two-part model of a zero-inflated mediator m on predictor x and covariates.

    Returns gam (logit of P(m > 0): intercept, x, covs...) and a (OLS of m among m > 0: intercept, x, covs...).
    """
    pos = m > 0
    gam = logistic_coefs(design(x, covs), pos.astype(float))
    a = ols_beta(design(x[pos], covs[pos]), m[pos])
    return gam, a


def expected_mediator(gam, a, cov_point, x):
    """E(m | x, covariates = cov_point) = P * mu, and its derivative in x, at the values x."""
    cov_point = np.asarray(cov_point, float)
    x = np.asarray(x, float)
    P = sigmoid(gam[0] + cov_point @ gam[2:] + gam[1] * x)
    mu = a[0] + cov_point @ a[2:] + a[1] * x
    return dict(P=P, mu=mu, E=P * mu, dEdx=gam[1] * P * (1 - P) * mu + a[1] * P)


def indirect_along(gam, a, mult, cov_point, kind, at):
    """Indirect effect of x through the two-part mediator, times the downstream multiplier `mult`.

    kind='curve'   : mult * dE/dx at each value in `at`             (per unit of x)
    kind='jumps'   : mult * [E(at[k+1]) - E(at[k])], consecutive     (per step)
    kind='contrast': mult * [E(at[1]) - E(at[0])]                    (one number)
    """
    ev = expected_mediator(gam, a, cov_point, at)
    if kind == 'curve':
        return mult * ev['dEdx']
    if kind == 'jumps':
        return mult * np.diff(ev['E'])
    if kind == 'contrast':
        return float(mult * (ev['E'][1] - ev['E'][0]))
    raise ValueError(kind)


def parts_along(gam, a, mult, cov_point, kind, at):
    """Splits the indirect effect of `indirect_along` (same arguments) into two parts that add up to it exactly,
    because E = P * mu:

    occurrence: the change in the chance of a nonzero mediator, weighted by its level when nonzero
    severity  : the change in its level when nonzero, weighted by the chance of a nonzero mediator

    kind='curve'             : mult * g1 * P(1 - P) * mu   and   mult * a1 * P            (product rule, at each x)
    kind='jumps', 'contrast' : mult * dP * mean(mu)        and   mult * dmu * mean(P)     (means over the two ends
                               of each step; the cross terms cancel)
    Returns (occurrence, severity): arrays, or two numbers for 'contrast'.
    """
    ev = expected_mediator(gam, a, cov_point, at)
    P, mu = ev['P'], ev['mu']
    if kind == 'curve':
        return mult * gam[1] * P * (1 - P) * mu, mult * a[1] * P
    if kind in ('jumps', 'contrast'):
        occ = mult * np.diff(P) * (mu[:-1] + mu[1:]) / 2
        sev = mult * np.diff(mu) * (P[:-1] + P[1:]) / 2
        return (float(occ[0]), float(sev[0])) if kind == 'contrast' else (occ, sev)
    raise ValueError(kind)


def contrast_parts(gam, a, mult, cov_point, pair):
    """Occurrence and severity parts of the contrast indirect effect mult * [E(x') - E(x)] (see parts_along)."""
    return parts_along(gam, a, mult, cov_point, 'contrast', pair)


# ------------------------------------------------------------------ sleep values to evaluate at

def eval_points(x, kind, step=0.1):
    """Where to evaluate the effect: a fine grid over the observed range (curve) or the observed integer
    levels from min to max (jumps)."""
    lo, hi = float(np.min(x)), float(np.max(x))
    if kind == 'curve':
        return np.round(np.arange(lo, hi + 1e-9, step), 6)
    return np.arange(int(lo), int(hi) + 1).astype(float)


def iqr_pair(x):
    """Contrast from the 25th to the 75th percentile, rounded to scale points. If both round to the same
    point, the contrast is one point up from it (flagged)."""
    lo, hi = np.round(np.percentile(x, [25, 75]))
    widened = bool(hi == lo)
    if widened:
        hi = lo + 1
    return np.array([lo, hi]), widened


def level_counts(x):
    """Number of participants at each observed value."""
    v, c = np.unique(x, return_counts=True)
    return {float(k): int(n) for k, n in zip(v, c)}


# ------------------------------------------------------------------ bootstrap

def bootstrap(stat, n, B, rng, ok=None):
    """Case-resampling bootstrap of `stat(idx) -> dict of scalars/arrays`.

    Resamples rejected by the guard `ok(idx)` stay NaN and are counted as failed.
    Returns ({name: (B, ...) array}, n_failed).
    """
    template = stat(np.arange(n))
    draws = {k: np.full((B,) + np.shape(v), np.nan) for k, v in template.items()}
    failed = 0
    for i in range(B):
        idx = rng.integers(0, n, n)
        if ok is not None and not ok(idx):
            failed += 1
            continue
        for k, v in stat(idx).items():
            draws[k][i] = v
    return draws, failed


def jackknife(stat, n):
    """Leave-one-out values of `stat(idx) -> dict of scalars/arrays`. Returns {name: (n, ...) array}."""
    rows = [stat(np.delete(np.arange(n), i)) for i in range(n)]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def bca_constants(d, est, jack):
    """Bias correction z0 and acceleration acc of the BCa bootstrap (Efron 1987), per column.

    z0 = Phi^-1(share of draws below the estimate); acc = sum(u^3) / (6 * sum(u^2)^1.5) with
    u = jackknife mean - jackknife values. Same formulas as run_analyses.bca_ci (Analysis 3).
    """
    B = len(d)
    z0 = norm.ppf(np.clip((d < est).mean(0), 1 / (2 * B), 1 - 1 / (2 * B)))
    u = jack.mean(0) - jack
    ss = (u ** 2).sum(0)
    acc = np.where(ss > 0, (u ** 3).sum(0) / (6 * np.where(ss > 0, ss, 1.0) ** 1.5), 0.0)
    return z0, acc


def bca_position(level, z0, acc):
    """Nominal one-sided level -> position (0-1) in the sorted draws of the BCa limit at that level:
    Phi(z0 + (z0 + z_level) / (1 - acc * (z0 + z_level))). Past the pole of the formula it saturates."""
    z = z0 + norm.ppf(level)
    den = 1 - acc * z
    with np.errstate(divide='ignore', invalid='ignore'):
        pos = norm.cdf(z0 + z / den)
    return np.where(den > 0, pos, np.where(z > 0, 1.0, 0.0))


def bca_level(position, z0, acc):
    """Inverse of bca_position: the nominal one-sided level whose BCa limit sits at `position` in the
    sorted draws. w = Phi^-1(position) - z0; level = Phi(w / (1 + acc * w) - z0). Positions 0 and 1 map
    to levels 0 and 1."""
    position = np.asarray(position, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = norm.ppf(position) - z0
        den = 1 + acc * w
        lev = norm.cdf(w / den - z0)
    lev = np.where(den > 0, lev, np.where(w > 0, 1.0, 0.0))
    return np.where(position <= 0, 0.0, np.where(position >= 1, 1.0, lev))


def _limits(d, level, z0, acc):
    """BCa limit of each column at a nominal one-sided level (positions clipped as in run_analyses.bca_ci)."""
    B = len(d)
    pos = np.clip(bca_position(level, z0, acc), 0.5 / B, 1 - 0.5 / B) * np.ones(d.shape[1])
    return np.array([np.percentile(d[:, j], 100 * pos[j]) for j in range(d.shape[1])])


def bca_pointwise_p(d, z0, acc):
    """Two-sided BCa p per column: the smallest alpha at which the BCa interval excludes 0.
    With z0 = acc = 0 it is the percentile p of `pointwise_p`."""
    B = len(d)
    below = bca_level((d < 0).sum(0) / B, z0, acc)
    above = 1 - bca_level((B - (d > 0).sum(0)) / B, z0, acc)
    return np.minimum(1.0, 2 * np.minimum(below, above))


def pointwise_p(d):
    """Two-sided percentile-bootstrap p per column: twice the smaller share of draws on either side of 0."""
    return np.minimum(1.0, 2 * np.minimum((d > 0).sum(0), (d < 0).sum(0)) / len(d))


def band_stats(draws, alpha=0.05, est=None, jack=None, constants=None):
    """Pointwise and simultaneous bootstrap bands, pointwise p and one global p over the columns.

    draws: (B, J) bootstrap draws of an effect at J sleep values (or J jumps); rows with NaN are dropped.
    Intervals are BCa when the estimate `est` (J,) and its jackknife values `jack` (n, J) are given (or
    `constants` = (z0, acc) directly), percentile otherwise (z0 = acc = 0).
    Simultaneous band = pointwise band at a calibrated level alpha*, chosen so that 1 - alpha of the draws
    lie inside it at every column at once (calibrated sup-t idea; Montiel Olea & Plagborg-Moller 2019):
    each draw gets, per column, the two-sided level at which the pointwise interval would just reach it,
    m = its smallest level over the columns, and alpha* = the alpha quantile of m.
    Global p = smallest alpha at which the simultaneous band excludes 0 somewhere, i.e. the test of
    "the effect is 0 at every column". Bootstrap p values are floored at 1/B.
    """
    d = draws[~np.isnan(draws).any(axis=1)]
    B = len(d)
    rank = d.argsort(0).argsort(0) + 1                                # 1..B within each column
    if est is None and constants is None:
        ci, z0, acc = 'percentile', 0.0, 0.0
        p_point = pointwise_p(d)
        m = (2 * np.minimum(rank, B - rank + 1) / B).min(axis=1)      # how extreme each draw is, worst column
        a_star = float(np.quantile(m, alpha))
        lim = lambda level: np.percentile(d, 100 * level, axis=0)
    else:
        ci = 'BCa'
        z0, acc = constants if constants is not None else bca_constants(d, np.asarray(est), jack)
        p_point = bca_pointwise_p(d, z0, acc)
        m = (2 * np.minimum(bca_level(rank / B, z0, acc), 1 - bca_level((rank - 1) / B, z0, acc))).min(axis=1)
        a_star = float(np.quantile(m, alpha))
        lim = lambda level: _limits(d, level, z0, acc)
    return dict(lo=lim(alpha / 2), hi=lim(1 - alpha / 2), sim_lo=lim(a_star / 2), sim_hi=lim(1 - a_star / 2),
                p_point=np.maximum(p_point, 1.0 / B), p_global=max(float(np.mean(m <= p_point.min())), 1.0 / B),
                alpha_star=a_star, B=B, ci=ci, z0=z0, acc=acc)


def scalar_stats(draws, alpha=0.05, est=None, jack=None):
    """CI and two-sided p (floored at 1/B) for a one-number effect: BCa when the estimate and its
    jackknife values are given, percentile otherwise."""
    keep = ~np.isnan(draws)
    d = draws[keep]
    if est is None:
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return dict(lo=float(lo), hi=float(hi), p=max(float(pointwise_p(d[:, None])[0]), 1.0 / len(d)), B=len(d),
                    ci='percentile')
    d = d[:, None]
    z0, acc = bca_constants(d, float(est), np.asarray(jack, dtype=float)[:, None])
    return dict(lo=float(_limits(d, alpha / 2, z0, acc)[0]), hi=float(_limits(d, 1 - alpha / 2, z0, acc)[0]),
                p=max(float(bca_pointwise_p(d, z0, acc)[0]), 1.0 / len(d)), B=len(d), ci='BCa',
                z0=float(z0[0]), acc=float(acc[0]))


def summarize_draws(est, draws, alpha=0.05, jack=None):
    """Estimate plus scalar_stats (one number) or band_stats (an effect along sleep), per named effect.
    BCa intervals when the jackknife values `jack` ({name: (n, ...)}) are given, percentile otherwise."""
    out = {}
    for k, v in est.items():
        e, j = (None, None) if jack is None else (v, jack[k])
        if np.ndim(v) == 0:
            out[k] = dict(est=float(v), **scalar_stats(draws[k], alpha, e, j))
        else:
            out[k] = dict(est=np.asarray(v), **band_stats(draws[k], alpha, e, j))
    return out


# ------------------------------------------------------------------ variance-based effect sizes

def r2_beyond(y, preds, covs):
    """Share of y's variance, after partialling out covs, explained by the predictor vectors `preds` (FWL)."""
    r2c = r2(design(covs), y)
    if not preds:
        return 0.0
    return (r2(design(covs, *preds), y) - r2c) / (1 - r2c)


def commonality(y, preds, covs):
    """Commonality analysis (Mood 1969) of y's covariate-adjusted variance among named predictors.

    preds: {name: vector}. For every non-empty subset S of the names,
        C_S = (-1)^(|S|+1) * sum over T subset of S of (-1)^|T| * R2(all \\ T),
    the variance shared by exactly the predictors in S. |S| = 1 gives each predictor's unique part; with
    two predictors {X, M}, C_{X,M} = r2_MY - (R2_Y.XM - r2_XY), Fairchild et al.'s (2009) R2_med.
    Returns dict(R2=R2 of all predictors, r2_cov=R2 of the covariates alone, parts={'X+M': share, ...}).
    Shares are fractions of the covariate-adjusted variance; multiply by (1 - r2_cov) for total variance.
    """
    names = list(preds)
    R2 = {}
    for k in range(len(names) + 1):
        for sub in itertools.combinations(names, k):
            R2[frozenset(sub)] = r2_beyond(y, [preds[s] for s in sub], covs)
    full = frozenset(names)
    parts = {}
    for k in range(1, len(names) + 1):
        for S in itertools.combinations(names, k):
            tot = sum((-1) ** len(T) * R2[full - frozenset(T)]
                      for j in range(len(S) + 1) for T in itertools.combinations(S, j))
            parts['+'.join(S)] = (-1) ** (len(S) + 1) * tot
    return dict(R2=R2[full], r2_cov=r2(design(covs), y), parts=parts)


def partial_r2(y, preds, covs, term):
    """Partial r2 of predictor `term` in the OLS of y on all `preds` (dict of vectors) plus covs:
    (R2_full - R2_without) / (1 - R2_without)."""
    full = r2(design(covs, *preds.values()), y)
    red = r2(design(covs, *[v for k, v in preds.items() if k != term]), y)
    return (full - red) / (1 - red)
