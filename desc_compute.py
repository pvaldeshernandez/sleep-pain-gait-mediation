#!/usr/bin/env python
"""Participant characteristics table (descriptives) for the analysis sample.

Compute step only: reads the participant files, scores the instruments, and writes
`results/revision/table_descriptives_<gait>.csv` (one row per characteristic, one column per group).
`desc_docx.py` turns that CSV into a Word table.

Sample: participants with PSQI global, WOMAC pain, age, sex and gait velocity (the Analysis 1 rule).
`--gait combined` uses baseline gait with midpoint fallback (the analysis sample);
`--gait baseline` uses baseline gait only (used to check the scoring against an earlier draft).

Groups: all; any WOMAC pain (> 0) vs none; chronic pain (pain on most days, past 3 months) vs not.
"""
import argparse
import os

import numpy as np
import pandas as pd

from ie_core import SLEEP_NAME

SENTINELS = [-88, -99]
BASELINE_GAIT = 'baseline_gait_Total_Mean_Velocity (cm./sec.)'
CORE = ['psqi_total', 'womac_pain', 'demo_age', 'demo_gender']
PSQI_COL = {'PSQI Total': 'psqi_total', 'C1: Sleep Quality': 'psqi_C1_sleep_quality',
            'C2: Sleep Latency': 'psqi_C2_sleep_latency', 'C3: Sleep Duration': 'psqi_C3_sleep_duration',
            'C4: Sleep Efficiency': 'psqi_C4_sleep_efficiency', 'C5: Sleep Disturbances': 'psqi_C5_sleep_disturbances',
            'C6: Sleep Medication': 'psqi_C6_sleep_medication', 'C7: Daytime Dysfunction': 'psqi_C7_daytime_dysfunction'}
EDUCATION = [('0', 'Less than high school'), ('1', 'Some high school'), ('2-3', 'High school graduate'),
             ('5', "Associate's or technical degree"), ('6', "Bachelor's degree"), ('7-8-9', 'Doctoral or postgraduate')]
COMORBID = ['ros_highbp', 'ros_diabetes', 'ros_heartmedication', 'ros_bronchitis', 'ros_thyroidtrouble',
            'ros_anemia', 'ros_clotsinveins', 'ros_glaucomacataracts']
STAI_REVERSED = [1, 3, 6, 7, 10, 13, 14, 16, 19]   # STAI form Y-2 positively worded items
WOMAC_PAIN_ITEMS = ['womacq1p_walking', 'womacq2p_stairclimbing', 'womacq3p_nocturnal', 'womacq4p_rest',
                    'womacq5p_weightbearing']
NIGHT_ITEM = 'womacq3p_nocturnal'
GROUPS = ['All', 'Any WOMAC pain', 'No WOMAC pain', 'Chronic pain', 'No chronic pain']


# ------------------------------------------------------------------ scoring

def prorated_sum(items, max_missing):
    """Sum of item columns, prorated (mean × number of items) when at most `max_missing` items are missing."""
    k = items.shape[1]
    miss = items.isna().sum(axis=1)
    return (items.mean(axis=1) * k).where(miss <= max_missing)


def score_bdi(df, drop=()):
    """BDI-II total (0–63). Items 16 and 18 are stored as 1/1.5, 2/2.5, 3/3.5 for the a/b options; both score 1, 2, 3."""
    cols = [f'bdi_q{i}' for i in range(1, 22) if i not in drop]
    return prorated_sum(np.floor(df[cols].astype(float)), 2)


def score_stai_trait(df):
    """STAI trait (20–80). Items are stored 0–3; positively worded items are reversed."""
    cols = [c for c in df.columns if c.startswith('taiy') and c[4].isdigit()]
    items = df[cols].astype(float) + 1
    for c in cols:
        if int(''.join(ch for ch in c.split('_')[0] if ch.isdigit())) in STAI_REVERSED:
            items[c] = 5 - items[c]
    return prorated_sum(items, 2)


def score_bmi(df):
    """BMI (kg/m²) from height (cm) and weight (kg); heights under 120 cm are treated as entry errors."""
    h = df['gait_height'].astype(float).where(lambda v: v >= 120)
    return df['gait_weight'].astype(float) / (h / 100) ** 2


def chronic_pain(df):
    """1 = pain on most days in the past 3 months (the 'no pain' box is not checked); NaN unless the form is complete."""
    done = df['pain_history_complete'] == 2
    return (1 - df['ph_nopain___1'].astype(float)).where(done)


def baseline_long(long_path):
    """Baseline rows of the long export, one per participant, indexed by subject_id."""
    lo = pd.read_csv(long_path, low_memory=False)
    return lo[lo['study_event'] == 'Baseline'].replace(SENTINELS, np.nan).set_index('subject_id')


def baseline_scores(lo):
    """Scored baseline instruments, one row per participant (same index as `lo`)."""
    s = pd.DataFrame(index=lo.index)
    s['bmi'] = score_bmi(lo)
    s['bdi'] = score_bdi(lo)
    s['bdi_nosleep'] = score_bdi(lo, drop=(16,))
    s['bdi_14'] = (s['bdi'] >= 14).astype(float).where(s['bdi'].notna())
    s['stai_t'] = score_stai_trait(lo)
    ros = lo[COMORBID].astype(float)
    s['comorb'] = ros.sum(axis=1, min_count=len(COMORBID) - 1)   # one missing item allowed
    for c in ['ros_highbp', 'ros_diabetes', 'ros_arthritis']:
        s[c] = lo[c].astype(float)
    s['chronic'] = chronic_pain(lo)
    s['pd_score'] = lo['pd_score'].astype(float)
    s['psqi_5i'] = lo['psqi_5i'].astype(float)
    s['education'] = lo['demo_education'].astype(str).where(lo['demo_education'].notna())
    return s


def analysis_dataset(long_path, data_path):
    """The analysis dataset plus the scored baseline covariates, for every participant in it."""
    d = pd.read_csv(data_path)
    s = baseline_scores(baseline_long(long_path)).drop(columns='education')
    return d.merge(s, left_on='subject_id', right_index=True, how='left')


def build(long_path, merged_path, data_path, gait):
    """One row per participant in the sample, with every scored variable the table needs."""
    d = pd.read_csv(data_path).replace(SENTINELS, np.nan)
    m = pd.read_csv(merged_path, low_memory=False).replace(SENTINELS, np.nan)
    d = d.merge(m[['subject_id', BASELINE_GAIT, 'womac_stiffness', 'womac_function'] + WOMAC_PAIN_ITEMS],
                on='subject_id', how='left')
    d['gait'] = d['gait_velocity'] if gait == 'combined' else d[BASELINE_GAIT]
    d = d.dropna(subset=CORE + ['gait']).copy()
    d = d.merge(baseline_scores(baseline_long(long_path)), left_on='subject_id', right_index=True, how='left')
    d['female'] = (d['demo_gender'] == 2).astype(float)
    d['pain_any'] = (d['womac_pain'] > 0).astype(float)
    d['womac_nonight'] = d[[c for c in WOMAC_PAIN_ITEMS if c != NIGHT_ITEM]].sum(axis=1, min_count=4)
    d['psqi_gt5'] = (d['psqi_total'] > 5).astype(float)
    d['stroop_interf'] = d['bp_stroop_color_items'] - d['bp_stroop_colorword_items']
    return d


# ------------------------------------------------------------------ cells

def n_tag(v, n):
    k = int(v.notna().sum())
    return '' if k == n else f' [n={k}]'


def mean_sd(v, n, median=False):
    x = v.dropna()
    if len(x) == 0:
        return '—'
    s = f'{x.mean():.1f} ({x.std(ddof=1):.1f})'
    if median:
        q = x.quantile([.25, .5, .75])
        s += f'; {q[.5]:.1f} [{q[.25]:.1f}–{q[.75]:.1f}]'
    return s + n_tag(v, n)


def count_pct(v, n):
    x = v.dropna()
    if len(x) == 0:
        return '—'
    return f'{int(x.sum())} ({100 * x.mean():.1f}%)' + n_tag(v, n)


def groups(d):
    return {'All': d, 'Any WOMAC pain': d[d['pain_any'] == 1], 'No WOMAC pain': d[d['pain_any'] == 0],
            'Chronic pain': d[d['chronic'] == 1], 'No chronic pain': d[d['chronic'] == 0]}


def table(d):
    """The table as a DataFrame: `Characteristic`, `kind` (section, row or sub-row) and one column per group."""
    g = groups(d)
    rows = []

    def add(label, fn=None, kind='row'):
        rows.append({'Characteristic': label, 'kind': kind,
                     **{k: (fn(s) if fn else '') for k, s in g.items()}})

    def m(col, median=False):
        return lambda s: mean_sd(s[col], len(s), median)

    def c(col):
        return lambda s: count_pct(s[col], len(s))

    add('Demographics', kind='section')
    add('Age, years', m('demo_age'))
    add('Female', c('female'))
    add('Education')
    for code, name in EDUCATION:
        add(name, lambda s, code=code: count_pct((s['education'] == code).astype(float).where(s['education'].notna()),
                                                 int(s['education'].notna().sum())), kind='sub')
    add('BMI, kg/m²', m('bmi'))
    add('Health', kind='section')
    add('Comorbidity count (0–8, provisional)', m('comorb'))
    add('High blood pressure', c('ros_highbp'))
    add('Diabetes', c('ros_diabetes'))
    add('Self-reported arthritis', c('ros_arthritis'))
    add('Mood', kind='section')
    add('BDI-II (0–63)', m('bdi'))
    add('BDI-II ≥ 14', c('bdi_14'))
    add('STAI-T (20–80)', m('stai_t'))
    add('Pain', kind='section')
    add('Chronic pain (most days, past 3 months)', c('chronic'))
    add('Any WOMAC pain (> 0)', c('pain_any'))
    add('WOMAC pain (0–20)', m('womac_pain', True))
    add('WOMAC pain without night item (0–16)', m('womac_nonight', True))
    add('WOMAC stiffness (0–8)', m('womac_stiffness', True))
    add('WOMAC function (0–68)', m('womac_function', True))
    add('painDETECT score', m('pd_score'))
    add('Sleep (PSQI, past month)', kind='section')
    add('PSQI global (0–21)', m('psqi_total', True))
    add('PSQI global > 5', c('psqi_gt5'))
    for key, col in PSQI_COL.items():
        if key != 'PSQI Total':
            add(f'{SLEEP_NAME[key]} (0–3)', m(col))
    add('Item 5i, trouble sleeping because of pain (0–3)', m('psqi_5i'))
    add('Cognition', kind='section')
    add('Trail Making A, s', m('bp_trail_a'))
    add('Trail Making B, s', m('bp_trail_b'))
    add('Stroop Color-Word, items', m('bp_stroop_colorword_items'))
    add('Stroop interference, items', m('stroop_interf'))
    add('Gait', kind='section')
    add('Preferred gait velocity, cm/s', m('gait'))
    t = pd.DataFrame(rows)
    ns = {k: len(s) for k, s in g.items()}
    return t, ns


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    up = os.path.dirname(root)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(up, 'data', 'dataset.csv'))
    ap.add_argument('--merged', default=os.path.join(up, 'archive', 'merged_data',
                                                     'UPBEAT2024_DATA_with_baseline_gait_and_FS_2026-02-08.csv'))
    ap.add_argument('--long', default=os.path.join(up, 'archive', 'sourcedata',
                                                   'UPBEAT_data_long_raw_collapsed_2026-04-30.csv'))
    ap.add_argument('--gait', choices=['combined', 'baseline'], default='combined')
    ap.add_argument('--outdir', default=os.path.join(root, 'results', 'revision'))
    ap.add_argument('--dataset-out', help='also write the analysis dataset with the scored covariates to this CSV')
    a = ap.parse_args()
    if a.dataset_out:
        analysis_dataset(a.long, a.data).to_csv(a.dataset_out, index=False)
        print(a.dataset_out)
    d = build(a.long, a.merged, a.data, a.gait)
    t, ns = table(d)
    t = pd.concat([pd.DataFrame([{'Characteristic': 'n', 'kind': 'n', **ns}]), t], ignore_index=True)
    out = os.path.join(a.outdir, f'table_descriptives_{a.gait}.csv')
    t.to_csv(out, index=False)
    print(out, ns)


if __name__ == '__main__':
    main()
