"""Collect ie_run.py outputs, apply BH-FDR within each family of tests, and write one table CSV per analysis.

Families (one p per model each):
  twopart   global p of the indirect effect along sleep                    (8 tests)
  serial    global p of the serial effect, of the pain-only effect, and p of the cognition-only effect
            (32 tests each)
  standard  BCa p of the indirect effect, as submitted                     (4 tests)

Variance-based columns (Fairchild et al. 2009 and our serial extension), as % of gait variance after age and
sex are partialled out: R2_med (= commonality part shared by sleep and the mediator[s]), its share of the
model R2, and the partial r2 of each path. Reads results/revision/*.json only.

Also writes levels_<analysis>.csv for Analyses 1 and 2: every effect along sleep at each sleep level (the numbers
behind the figures and the values the Results quote at given scores), in long format. PSQI global score: the local
effect per point at each integer score, and its area between the two scores of the 25th-to-75th percentile
contrast; components: the effect of each 1-point step. With the pointwise and the simultaneous 95% limits.

Usage: python ie_summarize.py [--indir results/revision]
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
from run_analyses import bh_fdr

FAMILIES = {'twopart': [('ie', 'p_global')],
            'serial': [('ie_serial', 'p_global'), ('ie_pain', 'p_global'), ('ie_cog', 'p')],
            'standard': [('ie', 'p')]}


def load(indir, analysis):
    """All model summaries of one analysis, in model order."""
    files = sorted(glob.glob(os.path.join(indir, f'{analysis}_[0-9][0-9][0-9].json')))
    return [json.load(open(f)) for f in files]


def effect_cols(r, key, prefix):
    """Estimate, CI and p of one effect; for an effect along sleep, its global p and where its bands exclude 0."""
    e = r['effects'][key]
    if np.ndim(e['est']) == 0:
        return {f'{prefix}': e['est'], f'{prefix}_lo': e['lo'], f'{prefix}_hi': e['hi'], f'{prefix}_p': e['p']}
    sim = (np.array(e['sim_hi']) < 0) | (np.array(e['sim_lo']) > 0)
    pw = (np.array(e['hi']) < 0) | (np.array(e['lo']) > 0)
    return {f'{prefix}_p_global': e['p_global'], f'{prefix}_alpha_star': e['alpha_star'],
            f'{prefix}_share_sim_excl0': sim.mean(), f'{prefix}_share_pw_excl0': pw.mean()}


def variance_cols(r, common_key):
    """R2_med-type part (%), its share of the model R2 (%), and partial r2 per path."""
    c = r['commonality']
    out = {'R2_model_pct': 100 * c['R2'], 'R2_cov_pct': 100 * c['r2_cov']}
    for k, v in c['parts'].items():
        out[f'part_{k}_pct'] = 100 * v
    out['R2med_pct'] = 100 * c['parts'][common_key]
    out['R2med_of_R2_pct'] = 100 * c['parts'][common_key] / c['R2']
    out['R2med_total_var_pct'] = 100 * c['parts'][common_key] * (1 - c['r2_cov'])
    out.update({f'pr2_{k}': v for k, v in r['partial_r2'].items()})
    return out


def table(rs, analysis):
    rows = []
    for r in rs:
        row = dict(model=r['model'], sleep=r['sleep'], pain=r['pain'], cognition=r['cognition'], N=r['N'],
                   n_failed=r['n_failed'], kind=r['kind'])
        if analysis != 'standard':
            row.update(contrast_from=r['contrast'][0], contrast_to=r['contrast'][1],
                       contrast_widened=r['contrast_widened'])
        for key in r['effects']:
            row.update(effect_cols(r, key, key))
        for k, v in r['coefs'].items():
            row[k] = v['est'] if isinstance(v, dict) else v
        row.update(variance_cols(r, 'X+M1+M2' if analysis == 'serial' else 'X+M'))
        rows.append(row)
    t = pd.DataFrame(rows)
    for key, pk in FAMILIES[analysis]:
        col = f'{key}_{pk}' if pk == 'p_global' else f'{key}_p'
        t[f'{key}_FDR'] = bh_fdr(t[col].values.astype(float))
    return t


def area(x, y, lo, hi):
    """Area under the curve y(x) between lo and hi (trapezoids over the grid points inside the interval)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = (x >= lo - 1e-9) & (x <= hi + 1e-9)
    return float(((y[m][1:] + y[m][:-1]) / 2 * np.diff(x[m])).sum())


def levels(rs):
    """Long table of every effect along sleep at each sleep level, one row per model, effect and level.
    quantity 'per point': local effect at an integer score (PSQI global score); 'area': area under that curve
    between the two scores of the percentile contrast (no interval); 'step': effect of a 1-point step (components)."""
    rows = []
    for r in rs:
        if 'at' not in r:                      # Analysis 3 has no sleep scale
            continue
        at = np.asarray(r['at'], float)
        for key, e in r['effects'].items():
            if np.ndim(e['est']) == 0:
                continue
            base = dict(model=r['model'], sleep=r['sleep'], cognition=r['cognition'], effect=key)
            if r['kind'] == 'curve':
                picks = [(int(np.argmin(abs(at - s))), 'per point', f'{s:g}')
                         for s in np.arange(np.ceil(at.min()), np.floor(at.max()) + 1)]
                rows.append(dict(base, quantity='area', level='{:g}-{:g}'.format(*r['contrast']),
                                 est=area(at, e['est'], *r['contrast'])))
            else:
                picks = [(i, 'step', f'{at[i]:g}-{at[i] + 1:g}') for i in range(len(e['est']))]
            for i, quantity, level in picks:
                rows.append(dict(base, quantity=quantity, level=level, est=e['est'][i], lo=e['lo'][i], hi=e['hi'][i],
                                 sim_lo=e['sim_lo'][i], sim_hi=e['sim_hi'][i],
                                 sim_excludes_0=bool(e['sim_hi'][i] < 0 or e['sim_lo'][i] > 0)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--indir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'revision'))
    args = ap.parse_args()
    for analysis in FAMILIES:
        rs = load(args.indir, analysis)
        if not rs:
            print(f'{analysis}: no results yet')
            continue
        t = table(rs, analysis)
        path = os.path.join(args.indir, f'table_{analysis}.csv')
        t.to_csv(path, index=False)
        print(f'\n== {analysis}: {len(t)} models -> {path}')
        for key, _ in FAMILIES[analysis]:
            sig = (t[f'{key}_FDR'] < 0.05).sum()
            print(f'  {key}: {sig}/{len(t)} FDR < .05')
        along = levels(rs)
        if len(along):
            along.to_csv(os.path.join(args.indir, f'levels_{analysis}.csv'), index=False)
            print(f'  levels_{analysis}.csv: {len(along)} rows')


if __name__ == '__main__':
    main()
