#!/usr/bin/env python3
"""
Combine per-model result CSVs, apply FDR correction, and generate Word summary table.

Usage:
  python summarize.py                        # all analysis types, all pain measures
  python summarize.py --analysis twopart     # just one analysis type
  python summarize.py --pain womac           # WOMAC Pain only (FDR on 8/40/5 models)
  python summarize.py --pain gcps            # GCPS only (FDR on 16/80/10 models)

Reads from: results/parts/{analysis}_*.csv
Writes to:  results/{analysis}_mediation_results.csv
            documents/summary_results_table.docx

When --pain is specified, rows are filtered BEFORE FDR correction, outputs go to
results/{pain}/ and documents/{pain}/ subdirectories.

Must be run AFTER all models have completed (via SLURM array jobs or serial mode).
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

# Import shared functions from run_analyses.py (same directory)
from run_analyses import bh_fdr, SCALE_INFO, MCID_THRESHOLD, compute_vpct, compute_mcid

# Pain measure filter sets
PAIN_FILTERS = {
    'all':   ['WOMAC Pain', 'GCPS Intensity', 'GCPS Disability'],
    'womac': ['WOMAC Pain'],
    'gcps':  ['GCPS Intensity', 'GCPS Disability'],
}

# Column that holds the pain measure name, per analysis type
PAIN_COL = {
    'twopart': 'Pain_M',
    'serial':  'Pain_M1',
    'standard': 'Pain_X',
}


def filter_by_pain(rdf, analysis, pain_set):
    """Filter DataFrame to keep only rows matching the specified pain measures."""
    col = PAIN_COL[analysis]
    mask = rdf[col].isin(pain_set)
    filtered = rdf[mask].copy().reset_index(drop=True)
    n_before, n_after = len(rdf), len(filtered)
    print(f"  Pain filter ({', '.join(pain_set)}): {n_before} -> {n_after} rows")
    return filtered


def combine_parts(partsdir, analysis, resultsdir=None):
    """Glob and concatenate all per-model CSV files for an analysis type.

    Falls back to reading the existing combined CSV from resultsdir if no
    parts files are found (e.g. after --clean).

    Returns a DataFrame with all rows, or None if no files found.
    """
    pattern = os.path.join(partsdir, f'{analysis}_*.csv')
    files = sorted(glob.glob(pattern))
    if files:
        dfs = [pd.read_csv(f) for f in files]
        combined = pd.concat(dfs, ignore_index=True)
        print(f"  {analysis}: combined {len(files)} part files, {len(combined)} rows")
        return combined

    # Fallback: read existing combined CSV (useful for re-filtering with --pain)
    if resultsdir is not None:
        # Map analysis names to CSV filenames
        csv_names = {
            'twopart': 'twopart_mediation_results.csv',
            'standard': 'standard_mediation_results.csv',
            'serial': 'serial_mediation_results.csv',
        }
        combined_path = os.path.join(resultsdir, csv_names[analysis])
        if os.path.exists(combined_path):
            combined = pd.read_csv(combined_path)
            print(f"  {analysis}: read existing combined CSV ({len(combined)} rows)")
            return combined

    print(f"  No files found matching {pattern}")
    return None


def apply_fdr_twopart(rdf):
    """Apply FDR correction to twopart mediation results.

    Two families: PSQI Total (3 tests) vs Components (21 tests).
    """
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    rdf['FDR'] = np.nan
    for fam, grp in rdf.groupby('sleep_group'):
        fdr = bh_fdr(grp['p'].values)
        rdf.loc[grp.index, 'FDR'] = fdr
    return rdf


def apply_fdr_standard(rdf):
    """Apply FDR correction to standard mediation results.

    Single family across all 15 models.
    """
    rdf['FDR'] = bh_fdr(rdf['p'].values)
    return rdf


def apply_fdr_serial(rdf):
    """Apply FDR correction to serial mediation results.

    Six indirect effects, each corrected within PSQI Total vs Components families.
    """
    rdf['sleep_group'] = rdf['Sleep_X'].apply(lambda x: 'PSQI' if x == 'PSQI Total' else 'Components')
    for ind_key in ['ind1', 'ind2', 'ind3', 'total', 'ind4', 'ind5']:
        p_col = f'{ind_key}_p'
        fdr_col = f'{ind_key}_FDR'
        rdf[fdr_col] = np.nan
        for fam, grp in rdf.groupby('sleep_group'):
            fdr = bh_fdr(grp[p_col].values)
            rdf.loc[grp.index, fdr_col] = fdr
    return rdf


def report_twopart(rdf):
    """Print summary statistics for twopart results."""
    n_sig = (rdf['p'] < 0.05).sum()
    sig_mask = (rdf['FDR'] < 0.05) & (rdf['V_pct'] >= 10)
    n_reported = sig_mask.sum()
    n_mcid = ((sig_mask) & (rdf['MCID'] == 'Yes')).sum()
    print(f"  Indirect: {n_sig}/{len(rdf)} uncorrected, {n_reported}/{len(rdf)} FDR & V%>=10%")
    print(f"  Of those, {n_mcid}/{n_reported} exceed MCID (>= 5 cm/s)")


def report_standard(rdf):
    """Print summary statistics for standard results."""
    n_sig = (rdf['p'] < 0.05).sum()
    sig_mask = (rdf['FDR'] < 0.05) & (rdf['V_pct'] >= 10)
    n_reported = sig_mask.sum()
    n_mcid = ((sig_mask) & (rdf['MCID'] == 'Yes')).sum()
    print(f"  Indirect: {n_sig}/{len(rdf)} uncorrected, {n_reported}/{len(rdf)} FDR & V%>=10%")
    print(f"  Of those, {n_mcid}/{n_reported} exceed MCID (>= 5 cm/s)")


def report_serial(rdf):
    """Print summary statistics for serial results (ind2 = serial path)."""
    n_sig_ind2 = (rdf['ind2_p'] < 0.05).sum()
    sig_mask = (rdf['ind2_FDR'] < 0.05) & (rdf['ind2_V_pct'] >= 10)
    n_reported = sig_mask.sum()
    n_mcid = ((sig_mask) & (rdf['ind2_MCID'] == 'Yes')).sum()
    print(f"  Serial indirect (ind2): {n_sig_ind2}/{len(rdf)} uncorrected, {n_reported}/{len(rdf)} FDR & V%>=10%")
    print(f"  Of those, {n_mcid}/{n_reported} exceed MCID (>= 5 cm/s)")


def generate_summary_table(outdir, docdir, pain_filter='all'):
    """Generate three Word tables (one per analysis) summarizing FDR-significant
    results.

    Outputs:
      - Table 1a — Sleep -> Pain -> Gait
      - Table 1b — Sleep -> Pain -> Cognition -> Gait
      - Table 1c — Pain -> Cognition -> Gait

    Each table has its own header row, footnote, and (when --pain is specified)
    is saved as 'Table 1a.docx' / 'Table 1b.docx' / 'Table 1c.docx' in docdir.
    """
    print("\nGenerating Word summary tables...")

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

    x_info = SCALE_INFO

    # --- Formatting helpers ---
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

    def fmt_vpct(val):
        try:
            return f"{float(val):.1f}%"
        except (ValueError, TypeError):
            return '\u2014'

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

    # --- Read combined result CSVs and filter to FDR-significant ---
    spg_path = os.path.join(outdir, 'twopart_mediation_results.csv')
    serial_path = os.path.join(outdir, 'serial_mediation_results.csv')
    pcg_path = os.path.join(outdir, 'standard_mediation_results.csv')

    rows_spg = []
    if os.path.exists(spg_path):
        with open(spg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05 and float(r['V_pct']) >= 10:
                    rows_spg.append(r)

    rows_serial = []
    if os.path.exists(serial_path):
        with open(serial_path) as f:
            for r in csv.DictReader(f):
                if float(r['ind2_FDR']) < 0.05 and float(r['ind2_V_pct']) >= 10:
                    rows_serial.append(r)

    rows_pcg = []
    if os.path.exists(pcg_path):
        with open(pcg_path) as f:
            for r in csv.DictReader(f):
                if float(r['FDR']) < 0.05 and float(r['V_pct']) >= 10:
                    rows_pcg.append(r)

    if not rows_spg and not rows_serial and not rows_pcg:
        print("  No FDR-significant results found. Skipping table.")
        return

    # --- Per-table cell helpers (closures over docx imports) ---
    def add_data_row(table, row_idx, values, font_size=9):
        row = table.rows[row_idx]
        mcid_col = len(values) - 1
        shade_row = str(values[mcid_col]) == 'No'
        for i, val in enumerate(values):
            cell = row.cells[i]
            cell.text = ''
            p = cell.paragraphs[0]
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            r.font.name = 'Calibri'
            # First column = predictor label (left-aligned); rest centered
            if i >= 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if shade_row:
                shading = cell._tc.get_or_add_tcPr()
                shd = docx.oxml.shared.OxmlElement('w:shd')
                shd.set(qn('w:fill'), 'F4CCCC')
                shd.set(qn('w:val'), 'clear')
                shading.append(shd)
        return row_idx + 1

    sleep_order = ['PSQI Total', 'C1 Quality', 'C2 Latency', 'C3 Duration',
                   'C4 Efficiency', 'C5 Disturbances', 'C6 Medication', 'C7 Dysfunction']
    pain_order = ['WOMAC Pain', 'GCPS Intensity', 'GCPS Disability']

    def _si(name):
        s = short_sleep(name)
        return sleep_order.index(s) if s in sleep_order else 99
    def _pi(name):
        return pain_order.index(name) if name in pain_order else 99

    # Shared note text. The "rows shaded in red" sentence is added per-table
    # only when at least one MCID=No row appears in that table's data.
    NOTE_BASE_PRE = (
        'Note. Indirect Effect = unstandardized indirect effect in original units '
        '(cm/s gait velocity per 1 unit of predictor). '
        'CI = 95% bias-corrected and accelerated bootstrap confidence interval. '
        'V% = variance explained, i.e., fraction of the total absolute effect '
        'accounted for by the indirect path (|indirect| / (|indirect| + |c\u2032|) \u00d7 100). '
        'Interpretation shows the expected gait difference for a meaningful shift '
        'in the predictor (10% of scale range; 1-pt = 33% for 0\u20133 PSQI components). '
        'MCID = meets minimal clinically important difference threshold '
        '(\u2265 5 cm/s; Perera et al., 2006). '
    )
    SHADING_NOTE = 'Rows shaded in red indicate effects that did not reach the MCID. '
    TWOPART_NOTE = 'Pain paths modeled with two-part (logistic + OLS) approach for zero-inflation. '
    NOTE_BASE_POST = (
        'FDR = false discovery rate correction applied within each path family. '
        'Covariates: age and sex in all models; education added only on paths where '
        'cognition is the dependent variable. N varies due to pairwise complete cases.'
    )

    def build_note(data, has_twopart, extra_addendum=''):
        """Build the per-table footnote.

        Includes the "Rows shaded in red ..." sentence only if at least one row
        in `data` has MCID = 'No' (i.e., shading actually appears in the table).
        Includes the two-part-model sentence only if `has_twopart` is True
        (i.e., pain is a mediator in this analysis, not a predictor).
        """
        any_no = any(str(row[-1]) == 'No' for row in data)
        parts = [NOTE_BASE_PRE]
        if any_no:
            parts.append(SHADING_NOTE)
        if has_twopart:
            parts.append(TWOPART_NOTE)
        parts.append(NOTE_BASE_POST)
        if extra_addendum:
            parts.append(' ' + extra_addendum)
        return ''.join(parts)

    def make_doc():
        """Create a fresh landscape A4 document with Calibri 10pt body."""
        d = docx.Document()
        for section in d.sections:
            section.orientation = docx.enum.section.WD_ORIENT.LANDSCAPE
            new_width, new_height = section.page_height, section.page_width
            section.page_width = new_width
            section.page_height = new_height
            section.left_margin = Inches(0.5)
            section.right_margin = Inches(0.5)
        style = d.styles['Normal']
        style.font.name = 'Calibri'
        style.font.size = Pt(10)
        return d

    def write_table(d, title, headers, data_rows, col_widths, footnote):
        """Write title paragraph + headed table + footnote into doc d."""
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(11)

        table = d.add_table(rows=1 + len(data_rows), cols=len(headers))
        table.style = 'Table Grid'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Header row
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

        # Data rows
        row_idx = 1
        for vals in data_rows:
            row_idx = add_data_row(table, row_idx, vals)

        # Column widths
        for i, width in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = width

        # Tight cell padding
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)

        # Footnote
        p = d.add_paragraph()
        r = p.add_run(footnote)
        r.font.size = Pt(8)
        r.italic = True

    # When all rows in a table use the same pain measure (e.g., when --pain womac
    # filters to WOMAC only), the Pain column is redundant. Drop it and name the
    # pain measure in the title. Pain column is kept when >=2 distinct pain
    # measures appear in the table's significant rows.
    same_pain_spg    = bool(rows_spg)    and len(set(r['Pain_M']  for r in rows_spg))    == 1
    same_pain_serial = bool(rows_serial) and len(set(r['Pain_M1'] for r in rows_serial)) == 1
    same_pain_pcg    = bool(rows_pcg)    and len(set(r['Pain_X']  for r in rows_pcg))    == 1

    def _title(stem, n_sig, rows, pain_field):
        if rows and len(set(r[pain_field] for r in rows)) == 1:
            return f'{stem} ({rows[0][pain_field]}; {n_sig} significant)'
        return f'{stem} ({n_sig} significant)'

    # ---------------------------------------------------------------
    # Table 1 \u2014 Sleep -> Pain -> Gait
    # Columns: Sleep | [Pain] | N | Indirect | 95% CI | V% | p (FDR) | Interpretation | MCID
    # Pain column included only when multiple pain measures are present.
    # ---------------------------------------------------------------
    rows_spg.sort(key=lambda r: (_si(r['Sleep_X']), _pi(r['Pain_M'])))
    if same_pain_spg:
        headers_a = ['Sleep', 'N', 'Indirect Effect', '95% CI', 'V%',
                     'p (FDR)', 'Interpretation', 'MCID']
        data_a = [[
            short_sleep(r['Sleep_X']),
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            fmt_vpct(r['V_pct']),
            fmt_p(r['FDR']),
            make_interp_sleep(r['indirect'], r['Sleep_X']),
            r['MCID'],
        ] for r in rows_spg]
        col_widths_a = [Inches(1.1), Inches(0.4), Inches(0.85),
                        Inches(1.2), Inches(0.55), Inches(0.6), Inches(2.9),
                        Inches(0.5)]
    else:
        headers_a = ['Sleep', 'Pain', 'N', 'Indirect Effect', '95% CI', 'V%',
                     'p (FDR)', 'Interpretation', 'MCID']
        data_a = [[
            short_sleep(r['Sleep_X']), r['Pain_M'],
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            fmt_vpct(r['V_pct']),
            fmt_p(r['FDR']),
            make_interp_sleep(r['indirect'], r['Sleep_X']),
            r['MCID'],
        ] for r in rows_spg]
        col_widths_a = [Inches(1.1), Inches(1.0), Inches(0.4), Inches(0.85),
                        Inches(1.2), Inches(0.55), Inches(0.6), Inches(2.7),
                        Inches(0.5)]
    title_a = _title(
        'Table 1. Sleep \u2192 Pain \u2192 Gait \u2014 Significant Indirect Effects After FDR Correction',
        len(rows_spg), rows_spg, 'Pain_M')
    note_a = build_note(data_a, has_twopart=True)  # pain is mediator -> two-part used

    # ---------------------------------------------------------------
    # Table 2 \u2014 Sleep -> Pain -> Cognition -> Gait (serial ind2)
    # Columns: Sleep | [Pain] | Cognition | N | Indirect | 95% CI | V% | p (FDR) | Interpretation | MCID
    # Pain column included only when multiple pain measures are present.
    # ---------------------------------------------------------------
    rows_serial.sort(key=lambda r: (_si(r['Sleep_X']), _pi(r['Pain_M1'])))
    if same_pain_serial:
        headers_b = ['Sleep', 'Cognition', 'N', 'Indirect Effect', '95% CI',
                     'V%', 'p (FDR)', 'Interpretation', 'MCID']
        data_b = [[
            short_sleep(r['Sleep_X']), r['Cog_M2'],
            r['N'], fmt_eff(r['ind2']), fmt_ci(r['ind2_ci_lo'], r['ind2_ci_hi']),
            fmt_vpct(r['ind2_V_pct']),
            fmt_p(r['ind2_FDR']),
            make_interp_sleep(r['ind2'], r['Sleep_X']),
            r['ind2_MCID'],
        ] for r in rows_serial]
        col_widths_b = [Inches(1.1), Inches(0.9), Inches(0.4),
                        Inches(0.85), Inches(1.15), Inches(0.55), Inches(0.6),
                        Inches(2.5), Inches(0.5)]
    else:
        headers_b = ['Sleep', 'Pain', 'Cognition', 'N', 'Indirect Effect', '95% CI',
                     'V%', 'p (FDR)', 'Interpretation', 'MCID']
        data_b = [[
            short_sleep(r['Sleep_X']), r['Pain_M1'], r['Cog_M2'],
            r['N'], fmt_eff(r['ind2']), fmt_ci(r['ind2_ci_lo'], r['ind2_ci_hi']),
            fmt_vpct(r['ind2_V_pct']),
            fmt_p(r['ind2_FDR']),
            make_interp_sleep(r['ind2'], r['Sleep_X']),
            r['ind2_MCID'],
        ] for r in rows_serial]
        col_widths_b = [Inches(1.1), Inches(0.9), Inches(0.85), Inches(0.4),
                        Inches(0.85), Inches(1.15), Inches(0.55), Inches(0.6),
                        Inches(2.5), Inches(0.5)]
    title_b = _title(
        'Table 2. Sleep \u2192 Pain \u2192 Cognition \u2192 Gait \u2014 Significant Serial Indirect Effects After FDR Correction',
        len(rows_serial), rows_serial, 'Pain_M1')
    if pain_filter == 'womac':
        addendum_b = ('All cognitive mediators in this table = '
                      'Trail Making Test A (processing speed).')
    else:
        addendum_b = ''
    note_b = build_note(data_b, has_twopart=True, extra_addendum=addendum_b)

    # ---------------------------------------------------------------
    # Table 3 \u2014 Pain -> Cognition -> Gait
    # Columns: [Pain] | Cognition | N | Indirect | 95% CI | V% | p (FDR) | Interpretation | MCID
    # Pain column included only when multiple pain measures are present.
    # ---------------------------------------------------------------
    rows_pcg.sort(key=lambda r: _pi(r['Pain_X']))
    if same_pain_pcg:
        headers_c = ['Cognition', 'N', 'Indirect Effect', '95% CI', 'V%',
                     'p (FDR)', 'Interpretation', 'MCID']
        data_c = [[
            r['Cog_M'],
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            fmt_vpct(r['V_pct']),
            fmt_p(r['FDR']),
            make_interp_pain(r['indirect'], r['Pain_X']),
            r['MCID'],
        ] for r in rows_pcg]
        col_widths_c = [Inches(1.0), Inches(0.4), Inches(0.85),
                        Inches(1.2), Inches(0.55), Inches(0.6), Inches(2.9),
                        Inches(0.5)]
    else:
        headers_c = ['Pain', 'Cognition', 'N', 'Indirect Effect', '95% CI', 'V%',
                     'p (FDR)', 'Interpretation', 'MCID']
        data_c = [[
            r['Pain_X'], r['Cog_M'],
            r['N'], fmt_eff(r['indirect']), fmt_ci(r['ci_lo'], r['ci_hi']),
            fmt_vpct(r['V_pct']),
            fmt_p(r['FDR']),
            make_interp_pain(r['indirect'], r['Pain_X']),
            r['MCID'],
        ] for r in rows_pcg]
        col_widths_c = [Inches(1.0), Inches(1.0), Inches(0.4), Inches(0.85),
                        Inches(1.2), Inches(0.55), Inches(0.6), Inches(2.7),
                        Inches(0.5)]
    title_c = _title(
        'Table 3. Pain \u2192 Cognition \u2192 Gait \u2014 Significant Indirect Effects After FDR Correction',
        len(rows_pcg), rows_pcg, 'Pain_X')
    note_c = build_note(data_c, has_twopart=False)  # pain is predictor -> standard OLS only

        # ---------------------------------------------------------------
    # Save the three tables (only if they have data)
    # ---------------------------------------------------------------
    # When a pain filter is in effect, outputs already go to a pain-specific
    # subdirectory, so no filename suffix is needed.
    suffix = ''
    table_specs = [
        ('1', 'Sleep \u2192 Pain \u2192 Gait', rows_spg,
         title_a, headers_a, data_a, col_widths_a, note_a),
        ('2', 'Sleep \u2192 Pain \u2192 Cog \u2192 Gait', rows_serial,
         title_b, headers_b, data_b, col_widths_b, note_b),
        ('3', 'Pain \u2192 Cog \u2192 Gait', rows_pcg,
         title_c, headers_c, data_c, col_widths_c, note_c),
    ]

    for number, label, rows_in, title, headers, data, col_widths, note in table_specs:
        n_sig = len(rows_in)
        if n_sig == 0:
            print(f"  Table {number} ({label}): 0 FDR-significant \u2014 skipped")
            continue
        d = make_doc()
        write_table(d, title, headers, data, col_widths, note)
        outpath = os.path.join(docdir, f'Table {number}{suffix}.docx')
        d.save(outpath)
        print(f"  Table {number} ({label}): {n_sig} FDR-significant -> {outpath}")


def main():
    parser = argparse.ArgumentParser(
        description='Combine per-model results, apply FDR, and generate Word summary table.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Reads per-model CSVs from results/parts/, combines them, applies FDR correction,
saves combined CSVs to results/, and generates documents/summary_results_table.docx.
""")
    parser.add_argument('--analysis', default='all',
                        choices=['all', 'twopart', 'standard', 'serial'],
                        help='Which analysis to summarize (default: all)')
    parser.add_argument('--pain', default='all',
                        choices=['all', 'womac', 'gcps'],
                        help='Pain measures to include (default: all). '
                             'Filters rows BEFORE FDR correction.')
    parser.add_argument('--clean', action='store_true',
                        help='Remove SLURM debris (results/parts/ and logs/) after summarizing')

    args = parser.parse_args()

    pain_set = PAIN_FILTERS[args.pain]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    partsdir = os.path.join(script_dir, 'results', 'parts')

    # When --pain is specified, outputs go to a subdirectory
    if args.pain == 'all':
        outdir = os.path.join(script_dir, 'results')
        docdir = os.path.join(script_dir, 'documents')
    else:
        outdir = os.path.join(script_dir, 'results', args.pain)
        docdir = os.path.join(script_dir, 'documents', args.pain)

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(docdir, exist_ok=True)

    # Always look for combined CSVs in the main results dir (not pain subdir)
    main_resultsdir = os.path.join(script_dir, 'results')

    if args.pain != 'all':
        print(f"\n*** Pain filter: {args.pain} ({', '.join(pain_set)}) ***")
        print(f"*** Output: {outdir}/ and {docdir}/ ***")

    analyses = ['twopart', 'standard', 'serial'] if args.analysis == 'all' else [args.analysis]

    for analysis in analyses:
        print(f"\n{'='*70}")
        print(f"Summarizing: {analysis}")
        print(f"{'='*70}")

        rdf = combine_parts(partsdir, analysis, resultsdir=main_resultsdir)
        if rdf is None:
            continue

        # Filter by pain measure BEFORE FDR correction
        if args.pain != 'all':
            rdf = filter_by_pain(rdf, analysis, pain_set)
            if len(rdf) == 0:
                print(f"  No rows remaining after pain filter. Skipping.")
                continue

        if analysis == 'twopart':
            rdf = apply_fdr_twopart(rdf)
            report_twopart(rdf)
        elif analysis == 'standard':
            rdf = apply_fdr_standard(rdf)
            report_standard(rdf)
        elif analysis == 'serial':
            rdf = apply_fdr_serial(rdf)
            report_serial(rdf)

        outpath = os.path.join(outdir, f'{analysis}_mediation_results.csv')
        rdf.to_csv(outpath, index=False)
        print(f"  Saved: {outpath}")

    # Generate Word summary table from all available combined CSVs
    generate_summary_table(outdir, docdir, pain_filter=args.pain)

    # Clean SLURM debris if requested
    if args.clean:
        import shutil
        for dirname in ['results/parts', 'logs']:
            dirpath = os.path.join(script_dir, dirname)
            if os.path.isdir(dirpath):
                shutil.rmtree(dirpath)
                print(f"  Removed {dirpath}")

    print("\nDone.")


if __name__ == '__main__':
    main()
