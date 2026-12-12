#!/usr/bin/env python
"""Sensitivity of the indirect effects to an unmeasured confounder (Cinelli & Hazlett, 2020).

For each mediator -> outcome path coefficient that an indirect effect is a product of, this gives the
robustness value (RV): the share of residual variance that an unmeasured confounder U would have to explain
in BOTH variables of the path (given the model's other terms) to bring the coefficient, and therefore the
indirect effect, to zero. RV_alpha is the same for making the coefficient non-significant at alpha.
sqrt(RV) is the corresponding partial correlation of U with each variable.

Benchmarks: the same two partial R2 for each observed covariate, to compare U against.
Closed form (no resampling). Writes results/revision/table_confounding.csv and table_confounding_benchmarks.csv.

Usage: python ie_confound.py --data ../data/dataset_covariates.csv [--benchmarks bdi_nosleep,stai_t]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from run_analyses import COLUMN_CONFIG as CFG, load_and_prepare
from ie_core import partial_r2
from ie_run import COV, COV_COG, complete_cases, model_labels

N_MODELS = {'twopart': 8, 'serial': 32, 'standard': 4}


def robustness(pr2, df, alpha=0.05):
    """(RV, RV_alpha) from the partial R2 of the path term and the residual degrees of freedom."""
    f = np.sqrt(pr2 / (1 - pr2))
    rv = lambda v: 0.5 * (np.sqrt(v ** 4 + 4 * v ** 2) - v ** 2)
    fa = f - stats.t.ppf(1 - alpha / 2, df - 1) / np.sqrt(df - 1)
    return float(rv(f)), float(rv(fa)) if fa > 0 else 0.0


def path_row(sub, outcome, term, others, covs):
    """Robustness of the coefficient of `term` in outcome ~ term + others + covs."""
    y = sub[outcome].values.astype(float)
    preds = {c: sub[c].values.astype(float) for c in [term] + others}
    C = sub[covs].values.astype(float)
    pr2 = partial_r2(y, preds, C, term)
    df = len(sub) - len(preds) - len(covs) - 1
    rv, rva = robustness(pr2, df)
    return dict(N=len(sub), df=df, partial_r2=pr2, RV=rv, RV_alpha=rva, r_equiv=np.sqrt(rv))


def benchmark_rows(sub, outcome, term, others, covs):
    """Partial R2 of each covariate with the outcome and with the path term (what U is compared against)."""
    out = []
    for z in covs:
        rest = [c for c in covs if c != z]
        C = sub[rest].values.astype(float)
        r_out = partial_r2(sub[outcome].values.astype(float),
                           {c: sub[c].values.astype(float) for c in [z, term] + others}, C, z)
        r_term = partial_r2(sub[term].values.astype(float),
                            {c: sub[c].values.astype(float) for c in [z] + others}, C, z)
        out.append(dict(covariate=z, r2_with_outcome=r_out, r2_with_term=r_term))
    return out


def paths(analysis, labels):
    """(path name, outcome, term, other predictors, covariates) for the mediator -> outcome paths of a model."""
    xl, pl, cl = labels
    y, m = CFG['gait_velocity'], CFG['pain_vars'][pl]
    x = [CFG['sleep_vars'][xl]] if xl else []
    if analysis == 'twopart':
        return [('b1: pain -> gait', y, m, x, COV)]
    c = CFG['cog_vars'][cl]
    name = 'd21' if analysis == 'serial' else 'a1'
    return [(f'{name}: pain -> cognition', c, m, x, COV_COG), (('b2' if analysis == 'serial' else 'b1') + ': cognition -> gait', y, c, x + [m], COV)]


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--benchmarks', default='', help='extra covariates used only as benchmarks')
    ap.add_argument('--outdir', default=os.path.join(root, 'results', 'revision'))
    a = ap.parse_args()
    extra = [c for c in a.benchmarks.split(',') if c]
    df = load_and_prepare(a.data)
    rows, bench = [], []
    for analysis, n in N_MODELS.items():
        for i in range(n):
            labels = model_labels(analysis, i)
            for name, out, term, others, covs in paths(analysis, labels):
                # main model: the analysis covariates, on the analysis sample
                sub = complete_cases(df, [CFG['gait_velocity'], out, term] + others +
                                     (COV_COG if labels[2] else COV))
                key = dict(analysis=analysis, model=i, sleep=labels[0], cognition=labels[2], path=name)
                rows.append({**key, **path_row(sub, out, term, others, covs)})
                # benchmarks: the model's covariates plus the extra ones, on those complete cases
                sb = sub.join(df[extra]).dropna()
                for b in benchmark_rows(sb, out, term, others, covs + extra):
                    bench.append({**key, 'N': len(sb), **b})
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, 'table_confounding.csv'), index=False)
    pd.DataFrame(bench).to_csv(os.path.join(a.outdir, 'table_confounding_benchmarks.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
