"""Fit one model, bootstrap its indirect effects and save draws (npz) and a summary (json). One model per call.
Intervals are BCa (bootstrap draws plus jackknife) in every analysis; --ci percentile gives percentile intervals.

Analyses (model index order matches run_analyses.py):
  twopart   Analysis 1, sleep -> pain -> gait, two-part pain model          (8 models: sleep)
  serial    Analysis 2, sleep -> pain -> cognition -> gait                  (32 models: sleep x cognition)
  standard  Analysis 3, pain -> cognition -> gait, OLS, BCa as submitted   (4 models: cognition)

For sleep on a 0-21 scale the indirect effect is a curve along sleep (per point); on a 0-3 scale it is the
set of 1-point jumps. Every sleep model also gets an IQR contrast (25th -> 75th percentile, cm/s), with the percentiles taken in
the sleep measure's Analysis 1 sample so that the same x -> x' is used in every analysis.
Every model gets the variance-based effect sizes (commonality / R2_med, share of R2, partial r2 per path).
Plotting and FDR are separate steps (ie_summarize.py, ie_plot.py).

Sensitivity runs: --extra-covs adds covariates to every equation; --pain-var "LABEL=column" swaps the pain
measure (e.g. "GCPS Intensity=gcps_intensity"); --complete-on restricts the sample to participants with those
columns observed, without adding them to the model (the unadjusted estimate in the sample of an adjusted run).
All keep the IQR contrast of the main analysis.

Usage: python ie_run.py --data ../data/dataset.csv --analysis twopart --model 0 [--n-boot 10000] [--seed 42]
"""
import argparse
import json
import os
import time
import numpy as np
from run_analyses import (COLUMN_CONFIG, SCALE_INFO, load_and_prepare, _run_standard_mediation_model)
from ie_core import (design, fit_twopart, indirect_along, parts_along, contrast_parts, eval_points, iqr_pair, level_counts, bootstrap,
                     jackknife, summarize_draws, commonality, partial_r2, ols_beta)

ANALYSIS_CODE = {'twopart': 1, 'serial': 2, 'standard': 3}
CFG = COLUMN_CONFIG
COV = [CFG['age'], CFG['sex']]                       # gait and pain equations
COV_COG = [CFG['age'], CFG['sex'], CFG['education']]  # equations where cognition is the DV
MAIN_PAIN = dict(CFG['pain_vars'])                   # the paper's pain measure: source of the IQR contrast in every run


def model_labels(analysis, index):
    """(sleep, pain, cognition) labels for a model index; None where the role is absent."""
    sleep, pain, cog = list(CFG['sleep_vars']), list(CFG['pain_vars']), list(CFG['cog_vars'])
    if analysis == 'twopart':
        return sleep[index // len(pain)], pain[index % len(pain)], None
    if analysis == 'serial':
        per = len(pain) * len(cog)
        return sleep[index // per], pain[(index % per) // len(cog)], cog[index % len(cog)]
    if analysis == 'standard':
        return None, pain[index // len(cog)], cog[index % len(cog)]
    raise ValueError(analysis)


def complete_cases(df, cols):
    """Rows with no missing value in any of the columns (the run_analyses.py rule: one N per model)."""
    return df[list(dict.fromkeys(cols))].dropna()


def contrast_reference(df, sleep_label, pain_col):
    """Sleep values in the measure's Analysis 1 sample (age and sex only, pain column `pain_col`): the source
    of the IQR contrast x -> x', so every analysis and every sensitivity run uses the same contrast."""
    base = [CFG['age'], CFG['sex']]
    ref = complete_cases(df, [CFG['gait_velocity'], CFG['sleep_vars'][sleep_label], pain_col] + base)
    return ref[CFG['sleep_vars'][sleep_label]].values.astype(float)


def sleep_kind(label):
    """Curve for many-level scales (PSQI global, 0-21), 1-point jumps for 0-3 component scores."""
    return 'curve' if SCALE_INFO[label][0] > 3 else 'jumps'


def pain_guard(m):
    """Resample guard of the paper code: at least 10 people with pain and 3 without."""
    return lambda idx: (m[idx] > 0).sum() >= 10 and (m[idx] == 0).sum() >= 3


def run_twopart(sub, labels, B, rng, x_ref):
    xl, ml, _ = labels
    x = sub[CFG['sleep_vars'][xl]].values.astype(float)
    m = sub[CFG['pain_vars'][ml]].values.astype(float)
    y = sub[CFG['gait_velocity']].values.astype(float)
    C = sub[COV].values.astype(float)
    cpt, kind = C.mean(0), sleep_kind(xl)
    at, (pair, widened) = eval_points(x, kind), iqr_pair(x_ref)

    def stat(idx):
        gam, a = fit_twopart(x[idx], m[idx], C[idx])
        b = ols_beta(design(x[idx], m[idx], C[idx]), y[idx])            # intercept, c', b1, covs
        ie_c = indirect_along(gam, a, b[2], cpt, 'contrast', pair)
        occ, sev = contrast_parts(gam, a, b[2], cpt, pair)
        dir_c = b[1] * (pair[1] - pair[0])
        occ_at, sev_at = parts_along(gam, a, b[2], cpt, kind, at)        # the two parts of `ie` along sleep
        return dict(ie=indirect_along(gam, a, b[2], cpt, kind, at), ie_contrast=ie_c, direct_contrast=dir_c,
                    total_contrast=ie_c + dir_c, ie_occurrence_contrast=occ, ie_severity_contrast=sev,
                    occurrence_share=occ / ie_c, g1=gam[1], a1=a[1], b1=b[2], c_prime=b[1],
                    ie_occurrence=occ_at, ie_severity=sev_at)

    est = stat(np.arange(len(x)))
    draws, failed = bootstrap(stat, len(x), B, rng, pain_guard(m))
    jack = jackknife(stat, len(x))
    vs = dict(commonality=commonality(y, {'X': x, 'M': m}, C),
              partial_r2=dict(a=partial_r2(m, {'X': x}, C, 'X'),
                              b=partial_r2(y, {'X': x, 'M': m}, C, 'M'),
                              c_prime=partial_r2(y, {'X': x, 'M': m}, C, 'X')))
    meta = dict(kind=kind, at=at, contrast=pair, contrast_widened=widened, counts=level_counts(x),
                percentiles=np.percentile(x, [25, 50, 75]), percentiles_ref=np.percentile(x_ref, [25, 50, 75]),
                cov_point=cpt, n_pain=int((m > 0).sum()),
                n_zero=int((m == 0).sum()))
    return est, draws, jack, failed, vs, meta


def run_serial(sub, labels, B, rng, x_ref):
    xl, ml, cl = labels
    x = sub[CFG['sleep_vars'][xl]].values.astype(float)
    m1 = sub[CFG['pain_vars'][ml]].values.astype(float)
    m2 = sub[CFG['cog_vars'][cl]].values.astype(float)
    y = sub[CFG['gait_velocity']].values.astype(float)
    C, Cc = sub[COV].values.astype(float), sub[COV_COG].values.astype(float)
    cpt, kind = C.mean(0), sleep_kind(xl)
    at, (pair, widened) = eval_points(x, kind), iqr_pair(x_ref)
    dx = pair[1] - pair[0]

    def stat(idx):
        gam, a = fit_twopart(x[idx], m1[idx], C[idx])
        bm = ols_beta(design(x[idx], m1[idx], Cc[idx]), m2[idx])          # intercept, a2, d21, covs
        by = ols_beta(design(x[idx], m1[idx], m2[idx], C[idx]), y[idx])   # intercept, c', b1, b2, covs
        s_c = indirect_along(gam, a, bm[2] * by[3], cpt, 'contrast', pair)
        p_c = indirect_along(gam, a, by[2], cpt, 'contrast', pair)
        occ, sev = contrast_parts(gam, a, bm[2] * by[3], cpt, pair)
        occ_at, sev_at = parts_along(gam, a, bm[2] * by[3], cpt, kind, at)   # the two parts of `ie_serial` along sleep
        return dict(ie_serial_occurrence_contrast=occ, ie_serial_severity_contrast=sev,
                    ie_serial_occurrence=occ_at, ie_serial_severity=sev_at,
                    ie_serial=indirect_along(gam, a, bm[2] * by[3], cpt, kind, at),
                    ie_pain=indirect_along(gam, a, by[2], cpt, kind, at),
                    ie_cog=bm[1] * by[3],
                    ie_serial_contrast=s_c, ie_pain_contrast=p_c, ie_cog_contrast=bm[1] * by[3] * dx,
                    direct_contrast=by[1] * dx, total_contrast=s_c + p_c + bm[1] * by[3] * dx + by[1] * dx,
                    g1=gam[1], a1=a[1], a2=bm[1], d21=bm[2], b1=by[2], b2=by[3], c_prime=by[1])

    est = stat(np.arange(len(x)))
    draws, failed = bootstrap(stat, len(x), B, rng, pain_guard(m1))
    jack = jackknife(stat, len(x))
    P = {'X': x, 'M1': m1, 'M2': m2}
    vs = dict(commonality=commonality(y, P, C),
              partial_r2=dict(a1=partial_r2(m1, {'X': x}, C, 'X'),
                              a2=partial_r2(m2, {'X': x, 'M1': m1}, Cc, 'X'),
                              d21=partial_r2(m2, {'X': x, 'M1': m1}, Cc, 'M1'),
                              b1=partial_r2(y, P, C, 'M1'), b2=partial_r2(y, P, C, 'M2'),
                              c_prime=partial_r2(y, P, C, 'X')))
    meta = dict(kind=kind, at=at, contrast=pair, contrast_widened=widened, counts=level_counts(x),
                percentiles=np.percentile(x, [25, 50, 75]), percentiles_ref=np.percentile(x_ref, [25, 50, 75]),
                cov_point=cpt, n_pain=int((m1 > 0).sum()),
                n_zero=int((m1 == 0).sum()))
    return est, draws, jack, failed, vs, meta


def run_standard(df, sub, labels, B, seed):
    """Analysis 3 exactly as submitted (run_analyses.py, BCa, same seed), plus the variance-based sizes."""
    _, pl, cl = labels
    xc, mc, yc = CFG['pain_vars'][pl], CFG['cog_vars'][cl], CFG['gait_velocity']
    np.random.seed(seed)                                                  # as _run_single_standard_model
    res = _run_standard_mediation_model(xc, mc, yc, COV_COG, COV, df, B, 1000000)
    x, m, y = (sub[c].values.astype(float) for c in (xc, mc, yc))
    C, Cc = sub[COV].values.astype(float), sub[COV_COG].values.astype(float)
    vs = dict(commonality=commonality(y, {'X': x, 'M': m}, C),
              partial_r2=dict(a=partial_r2(m, {'X': x}, Cc, 'X'),
                              b=partial_r2(y, {'X': x, 'M': m}, C, 'M'),
                              c_prime=partial_r2(y, {'X': x, 'M': m}, C, 'X')))
    meta = dict(kind='constant', percentiles=np.percentile(x, [25, 50, 75]), contrast=iqr_pair(x)[0])
    return res, vs, meta


def to_json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--analysis', required=True, choices=list(ANALYSIS_CODE))
    ap.add_argument('--model', type=int, required=True)
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--outdir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'revision'))
    ap.add_argument('--ci', default='bca', choices=['bca', 'percentile'],
                    help='interval method for Analyses 1-2 (Analysis 3 is always BCa, as submitted)')
    ap.add_argument('--extra-covs', default='',
                    help='comma-separated columns added as covariates to every equation (sensitivity runs)')
    ap.add_argument('--pain-var', default='',
                    help='LABEL=column: use this pain measure in place of the configured one (sensitivity runs)')
    ap.add_argument('--complete-on', default='',
                    help='comma-separated columns that must also be observed, without entering the model: refits '
                         'a model in the sample of a sensitivity run (e.g. the mood-adjusted sample)')
    args = ap.parse_args()
    if args.pain_var:
        label, col = args.pain_var.split('=', 1)
        CFG['pain_vars'] = {label: col}
    extra = [c for c in args.extra_covs.split(',') if c]
    COV.extend(extra)
    COV_COG.extend(extra)
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    labels = model_labels(args.analysis, args.model)
    xl, pl, cl = labels
    cols = [CFG['gait_velocity']] + ([CFG['sleep_vars'][xl]] if xl else []) + [CFG['pain_vars'][pl]] + \
           ([CFG['cog_vars'][cl]] if cl else []) + (COV_COG if cl else COV)
    df = load_and_prepare(args.data, extra_cols=list(MAIN_PAIN.values()))
    need = [c for c in args.complete_on.split(',') if c]        # sample restriction only, not covariates
    for c in extra + need:
        df[c] = df[c].astype(float)
    sub = complete_cases(df, cols + need)[list(dict.fromkeys(cols))]
    stem = os.path.join(args.outdir, f'{args.analysis}_{args.model:03d}')
    out = dict(analysis=args.analysis, model=args.model, sleep=xl, pain=pl, cognition=cl, N=len(sub),
               data=os.path.abspath(args.data), seed=args.seed, n_boot=args.n_boot,
               ci='percentile' if args.ci == 'percentile' and args.analysis != 'standard' else 'BCa',
               covariates=dict(gait=COV, pain=COV, cognition=COV_COG))
    if need:
        out['complete_on'] = need
    print(f'[{args.analysis} {args.model:03d}] {xl} | {pl} | {cl}  N={len(sub)}', flush=True)

    if args.analysis == 'standard':
        res, vs, meta = run_standard(df, sub, labels, args.n_boot, args.seed)
        out.update(effects=dict(ie=dict(est=res['indirect'], lo=res['ci_lo'], hi=res['ci_hi'], p=res['p'],
                                        ci='BCa')),
                   coefs=dict(a1=res['a1'], b1=res['b1'], c_prime=res['c_prime']), n_failed=0, **vs, **meta)
    else:
        rng = np.random.default_rng([args.seed, ANALYSIS_CODE[args.analysis], args.model])
        fn = run_twopart if args.analysis == 'twopart' else run_serial
        # contrast reference: the sleep measure's Analysis 1 sample, so every analysis uses the same x -> x'
        x_ref = contrast_reference(df, xl, MAIN_PAIN.get(pl, next(iter(MAIN_PAIN.values()))))
        est, draws, jack, failed, vs, meta = fn(sub, labels, args.n_boot, rng, x_ref)
        summ = summarize_draws(est, draws, jack=None if args.ci == 'percentile' else jack)
        coef_names = [k for k in est if np.ndim(est[k]) == 0 and not k.startswith(('ie', 'direct', 'total', 'occurrence'))]
        out.update(effects={k: v for k, v in summ.items() if k not in coef_names},
                   coefs={k: summ[k] for k in coef_names}, n_failed=failed, **vs, **meta)
        np.savez_compressed(stem + '.npz', at=meta['at'], **{f'draws_{k}': v for k, v in draws.items()},
                            **{f'est_{k}': np.asarray(v) for k, v in est.items()},
                            **{f'jack_{k}': v for k, v in jack.items()})

    out['seconds'] = round(time.time() - t0, 1)
    with open(stem + '.json', 'w') as f:
        json.dump(out, f, default=to_json)
    for k, v in out['effects'].items():
        p = v.get('p', v.get('p_global'))
        e = v['est'] if np.ndim(v['est']) == 0 else f'curve/jumps ({len(v["est"])} values)'
        print(f'  {k:20s} est {e}  p {p:.4g}' + (f'  [{v["lo"]:.3f}, {v["hi"]:.3f}]' if np.ndim(v['lo']) == 0 else ''))
    print(f'  R2 parts: { {k: round(v, 4) for k, v in out["commonality"]["parts"].items()} }')
    print(f'  wrote {stem}.json  ({out["seconds"]} s, {out["n_failed"]} failed resamples)')


if __name__ == '__main__':
    main()
