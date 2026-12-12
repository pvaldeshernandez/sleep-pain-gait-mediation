"""Write the revision's Tables 1-3 into the Word tables as tracked changes. Reads results/revision/table_*.csv only.

In each table file the old title, table and note are marked deleted and the new ones inserted (author and date
below), so Word's "Accept All" leaves only the new table. The new tables list every model, with no MCID and no V%:
  Table 1  Analysis 1, sleep -> pain -> gait (8 models)
  Table 2  Analysis 2, sleep -> pain -> TMT-A -> gait (the 8 TMT-A models; all 32 go to the Supplement)
  Table 3  Analysis 3, pain -> cognition -> gait (4 models)
NOTE (2026-12-11): the revision's table files have since been edited in place (titles and notes reworded, notation,
the two parts of the indirect association and the share of the presence part added to Tables 1 and 2 by
documents/JPAIN revision/working/tracked_edits/tables_parts_2026-12-11.py and tables_share_2026-12-11.py, which
reuse table1_content and table2_content). The cell contents built here are current; the note strings below are the 2026-11-20 wording. Do
not rebuild the table files with this script without bringing the notes up to date first.
The document body is always rebuilt from the SUBMITTED file; every other part (e.g. settings.xml with Track
Changes on) comes from the revision copy. The script refuses to overwrite a revision table whose body no longer
matches the submitted one (edited by hand, or written by an earlier run) unless --force is given.

Usage: python ie_tables_docx.py --submission "../documents/JPAIN submission" --revision "../documents/JPAIN revision"
"""
import argparse
import os
import re
import shutil
import tempfile
import zipfile
from xml.sax.saxutils import escape
import pandas as pd
from ie_core import SLEEP_NAME, COG_NAME

AUTHOR, DATE = 'Valdes Hernandez,Pedro Antonio', '2026-11-20T00:00:00Z'
FONT, SZ = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>', 18          # table body: Calibri 9 pt
HEAD_FILL = 'D9E2F3'


class Ids:
    """Unique w:id values for the tracked-change marks of one document."""
    def __init__(self, start=9000):
        self.n = start

    def mark(self, kind):
        self.n += 1
        return f'<w:{kind} w:id="{self.n}" w:author="{AUTHOR}" w:date="{DATE}"/>'

    def wrap(self, kind, inner):
        self.n += 1
        return f'<w:{kind} w:id="{self.n}" w:author="{AUTHOR}" w:date="{DATE}">{inner}</w:{kind}>'


# ------------------------------------------------------------------ number formatting

def num(v, d=2):
    """Fixed decimals with a true minus sign (none on a value that rounds to zero)."""
    text = f'{v:.{d}f}'
    return text.lstrip('-') if float(text) == 0 else text.replace('-', '−')


def eff(est, lo, hi, sep=' '):
    """Estimate and interval. sep='\\n' puts the interval on a second line (a line break in the cell), so that a
    table with many effect columns fits the page."""
    return f'{num(est)}{sep}[{num(lo)}, {num(hi)}]'


def pval(p):
    """p with three decimals and a leading zero (every number below 1 keeps its 0)."""
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def r2s(v):
    return num(v, 3)


def shift(r):
    return f'{int(r.contrast_from)} → {int(r.contrast_to)}'


def r2med(r):
    return f'{num(r.R2med_pct, 1)} ({num(r.R2med_of_R2_pct, 1)})'


# ------------------------------------------------------------------ runs, cells, rows

def segments(text):
    """Split 'R²_{med}' style text into (piece, vertAlign) segments; _{...} marks a subscript."""
    out, pos = [], 0
    for m in re.finditer(r'_\{([^}]*)\}', text):
        if m.start() > pos:
            out.append((text[pos:m.start()], None))
        out.append((m.group(1), 'subscript'))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], None))
    return out


def runs(text, ids, bold=False, italic=False, sz=SZ, font=FONT):
    """Inserted runs for one piece of text (with subscripts; a newline becomes a line break)."""
    xml = ''
    for piece, va in segments(text):
        rpr = (font + ('<w:b/>' if bold else '') + ('<w:i/>' if italic else '') + f'<w:sz w:val="{sz}"/>'
               + (f'<w:vertAlign w:val="{va}"/>' if va else ''))
        for k, line in enumerate(piece.split('\n')):
            br = '<w:br/>' if k else ''
            xml += f'<w:r><w:rPr>{rpr}</w:rPr>{br}<w:t xml:space="preserve">{escape(line)}</w:t></w:r>'
    return ids.wrap('ins', xml)


def cell(text, width, ids, align='center', bold=False, fill=None):
    shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else ''
    jc = f'<w:jc w:val="{align}"/>' if align != 'left' else ''
    return (f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{width}"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="20" w:after="20"/>{jc}<w:rPr>{ids.mark("ins")}</w:rPr></w:pPr>'
            f'{runs(text, ids, bold=bold)}</w:p></w:tc>')


def new_table(header, widths, rows, bold_cells, ids):
    """Inserted table: header row (shaded, repeated on each page) + body rows; first column left-aligned."""
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    xml = ('<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:type="auto" w:w="0"/><w:jc w:val="center"/>'
           '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" '
           f'w:noVBand="1"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    xml += (f'<w:tr><w:trPr><w:tblHeader/>{ids.mark("ins")}</w:trPr>'
            + ''.join(cell(h, w, ids, bold=True, fill=HEAD_FILL) for h, w in zip(header, widths)) + '</w:tr>')
    for i, row in enumerate(rows):
        xml += (f'<w:tr><w:trPr><w:cantSplit/>{ids.mark("ins")}</w:trPr>'
                + ''.join(cell(t, w, ids, align='left' if j == 0 else 'center', bold=(i, j) in bold_cells)
                          for j, (t, w) in enumerate(zip(row, widths))) + '</w:tr>')
    return xml + '</w:tbl>'


# ------------------------------------------------------------------ deleting the submitted content

def delete_runs(xml, ids):
    """Mark every text run in a chunk of XML as deleted (w:t -> w:delText)."""
    def one(m):
        r = m.group(0)
        if '<w:t' not in r:
            return r
        r = re.sub(r'<w:t(?: [^>]*)?>', '<w:delText xml:space="preserve">', r).replace('</w:t>', '</w:delText>')
        return ids.wrap('del', r)
    return re.sub(r'<w:r>(?:(?!</w:r>).)*?</w:r>', one, xml, flags=re.S)


def delete_table(tbl, ids):
    """All rows of the submitted table marked deleted, with their text."""
    def row(m):
        r = m.group(0)
        if '<w:trPr>' in r:
            r = r.replace('</w:trPr>', ids.mark('del') + '</w:trPr>', 1)
        else:
            r = r.replace('<w:tr>', f'<w:tr><w:trPr>{ids.mark("del")}</w:trPr>', 1)
        return delete_runs(r, ids)
    return re.sub(r'<w:tr>.*?</w:tr>', row, tbl, flags=re.S)


def replace_paragraph_text(p, new_text, ids, **fmt):
    """Delete the paragraph's runs and append the new text as inserted runs (same paragraph)."""
    p = delete_runs(p, ids)
    return p.replace('</w:p>', runs(new_text, ids, **fmt) + '</w:p>')


def replace_note(p, note, ids, sz=16):
    """Like replace_paragraph_text for a table note: only the leading 'Note.' label is italic."""
    label, rest = note.split(' ', 1) if note.startswith('Note.') else ('', note)
    p = delete_runs(p, ids)
    new = (runs(label, ids, italic=True, sz=sz, font='') if label else '') + runs(' ' + rest, ids, sz=sz, font='')
    return p.replace('</w:p>', new + '</w:p>')


def revise_body(doc, title, table_xml, note, ids):
    """Submitted body = title paragraph, table, note paragraph, sectPr. Returns the tracked-change body."""
    m = re.search(r'(<w:body>)(<w:p>.*?</w:p>)(<w:tbl>.*?</w:tbl>)(<w:p>.*?</w:p>)(<w:sectPr.*)$', doc, re.S)
    if not m:
        raise ValueError('unexpected table document layout')
    head = doc[:m.start(1)]
    sep = f'<w:p><w:pPr><w:rPr>{ids.mark("ins")}</w:rPr></w:pPr></w:p>'      # keeps the two tables apart
    return (head + m.group(1)
            + replace_paragraph_text(m.group(2), title, ids, bold=True, sz=22, font='')
            + delete_table(m.group(3), ids) + sep + table_xml
            + replace_note(m.group(4), note, ids)
            + m.group(5))


# ------------------------------------------------------------------ the three tables

def ci_of(r, key):
    """Cell text of the effect `key` of a table row: estimate, and the 95% CI on a second line."""
    return eff(getattr(r, key), getattr(r, key + '_lo'), getattr(r, key + '_hi'), sep='\n')


def share(r, part, total):
    """The part `part` as a percentage of the effect `total` (both for the same shift); a dash when the
    confidence interval of the total includes zero, where a share has no meaning."""
    if getattr(r, total + '_lo') < 0 < getattr(r, total + '_hi'):
        return '—'
    return f'{100 * getattr(r, part) / getattr(r, total):.0f}'


def table1_content(t):
    """Header, column widths, rows and bold cells of Table 1: for the 25th-to-75th percentile shift, the indirect
    association, its two parts (presence of pain, pain severity; added 2026-12-11, as in Figure 2), the
    presence part as a percentage of the indirect association, and the direct association."""
    header = ['Sleep measure', 'N', 'Shift (P25 → P75)', 'Indirect association, cm/s [95% CI]', 'p (FDR)',
              'Part due to presence of pain, cm/s [95% CI]', 'Part due to pain severity, cm/s [95% CI]',
              'Presence part, % of total', 'Direct association, cm/s [95% CI]', 'R²_{med}, % (% of R²)',
              'Partial r²: a / b / c′']
    widths = [2300, 520, 950, 1500, 760, 1500, 1500, 750, 1500, 1250, 1650]
    rows, bold = [], set()
    for i, r in enumerate(t.itertuples()):
        rows.append([SLEEP_NAME[r.sleep], str(r.N), shift(r), ci_of(r, 'ie_contrast'), pval(r.ie_FDR),
                     ci_of(r, 'ie_occurrence_contrast'), ci_of(r, 'ie_severity_contrast'),
                     share(r, 'ie_occurrence_contrast', 'ie_contrast'), ci_of(r, 'direct_contrast'), r2med(r),
                     f'{r2s(r.pr2_a)} / {r2s(r.pr2_b)} / {r2s(r.pr2_c_prime)}'])
        if r.ie_FDR < 0.05:
            bold.add((i, 4))
    return header, widths, rows, bold


def table1(t, ids):
    header, widths, rows, bold = table1_content(t)
    title = 'Table 1. Indirect Associations of Sleep With Gait Velocity Through Pain (Sleep → Pain → Gait)'
    note = ('Note. All eight sleep measures are shown. Effects are unstandardized differences in gait velocity (cm/s) '
            'for a shift in the sleep measure from its 25th to its 75th percentile in the analytic sample (Shift), with '
            'age and sex held at their sample means; negative values indicate slower gait. Indirect effect = '
            'b_{1} × [E(M | x′) − E(M | x)], where E(M | x) = P(M > 0 | x) × E(M | M > 0, x) is the '
            'expected WOMAC pain from the two-part model (logistic for any pain, linear for pain severity among '
            'participants with pain) and b_{1} is the pain → gait coefficient; direct effect = c′ × '
            '(x′ − x). CI = 95% bias-corrected and accelerated (BCa) bootstrap confidence interval (10,000 resamples). p (FDR) = '
            'bootstrap p for the hypothesis that the indirect effect is zero at every observed level of the sleep '
            'measure (simultaneous band; see Figure 2), Benjamini–Hochberg corrected across the 8 models; bold, '
            'p (FDR) < .05. R²_{med} = percentage of the variance in gait velocity (after age and sex) shared by '
            'the sleep measure and pain (Fairchild et al., 2009); in parentheses, R²_{med} as a percentage of the '
            'variance explained by sleep and pain together. Partial r²: a = sleep → pain; b = pain → '
            'gait, controlling for sleep; c′ = sleep → gait, controlling for pain. R²_{med} and partial '
            'r² are from linear models. Covariates: age and sex. N varies due to complete cases per model. PSQI = '
            'Pittsburgh Sleep Quality Index; C1–C7 = PSQI components (0–3); WOMAC = Western Ontario and '
            'McMaster Universities Osteoarthritis Index.')
    return title, new_table(header, widths, rows, bold, ids), note


def table2_content(t):
    """Header, column widths, rows and bold cells of Table 2 (the 8 TMT-A models): for the 25th-to-75th percentile
    shift, the serial association, its two parts (added 2026-12-11, as in Figure 3) and the presence part as a
    percentage of the serial association, then the pain-only and the cognition-only associations."""
    t = t[t['cognition'] == 'Trail A']
    header = ['Sleep measure', 'N', 'Shift (P25 → P75)', 'Serial association, cm/s [95% CI]', 'p (FDR)',
              'Serial, part due to presence of pain, cm/s [95% CI]', 'Serial, part due to pain severity, cm/s [95% CI]',
              'Presence part, % of serial', 'Pain-only association, cm/s [95% CI]', 'p (FDR)',
              'Cognition-only association, cm/s [95% CI]', 'p (FDR)', 'R²_{med}, % (% of R²)',
              'Partial r²: a_{1} / d_{21} / b_{2}']
    widths = [1650, 420, 700, 1380, 580, 1380, 1380, 620, 1380, 580, 1380, 580, 880, 1400]
    rows, bold = [], set()
    for i, r in enumerate(t.itertuples()):
        rows.append([SLEEP_NAME[r.sleep], str(r.N), shift(r), ci_of(r, 'ie_serial_contrast'), pval(r.ie_serial_FDR),
                     ci_of(r, 'ie_serial_occurrence_contrast'), ci_of(r, 'ie_serial_severity_contrast'),
                     share(r, 'ie_serial_occurrence_contrast', 'ie_serial_contrast'),
                     ci_of(r, 'ie_pain_contrast'), pval(r.ie_pain_FDR),
                     ci_of(r, 'ie_cog_contrast'), pval(r.ie_cog_FDR),
                     r2med(r), f'{r2s(r.pr2_a1)} / {r2s(r.pr2_d21)} / {r2s(r.pr2_b2)}'])
        for j, p in ((4, r.ie_serial_FDR), (9, r.ie_pain_FDR), (11, r.ie_cog_FDR)):
            if p < 0.05:
                bold.add((i, j))
    return header, widths, rows, bold


def table2(t, ids):
    header, widths, rows, bold = table2_content(t)
    title = ('Table 2. Serial Indirect Associations of Sleep With Gait Velocity Through Pain and Processing Speed '
             '(Sleep → Pain → TMT-A → Gait)')
    note = ('Note. Rows are the eight sleep measures with Trail Making Test A (TMT-A, processing speed; seconds) as the '
            'cognitive mediator; results for TMT-B, Stroop Color-Word and Stroop Interference are reported in the '
            'Supplementary Material. Effects are unstandardized differences in gait velocity (cm/s) for a shift in the '
            'sleep measure from its 25th to its 75th percentile (Shift; same shifts as in Table 1), with age and sex held '
            'at their sample means; negative values indicate slower gait. Serial effect = d_{21} × b_{2} × '
            '[E(M_{1} | x′) − E(M_{1} | x)]; pain-only effect = b_{1} × [E(M_{1} | x′) − '
            'E(M_{1} | x)]; cognition-only effect = a_{2} × b_{2} × (x′ − x). E(M_{1} | x) is the '
            'expected WOMAC pain from the two-part model (Table 1); d_{21} = pain → TMT-A, a_{2} = sleep → '
            'TMT-A, b_{1} = pain → gait and b_{2} = TMT-A → gait coefficients. CI = 95% bias-corrected and accelerated (BCa) bootstrap '
            'confidence interval (10,000 resamples). p (FDR) = bootstrap p for the hypothesis that the effect is zero at '
            'every observed level of the sleep measure (simultaneous band, see Figure 3; for the cognition-only effect, '
            'which does not vary with the sleep level, the bootstrap p of the effect), Benjamini–Hochberg corrected '
            'across all 32 models (8 sleep measures × 4 cognitive measures), separately for each effect; bold, '
            'p (FDR) < .05. R²_{med} = percentage of the variance in gait velocity (after age and sex) shared by the '
            'sleep measure, pain and TMT-A together (third-order commonality; Mood, 1969), extending Fairchild et al. '
            '(2009) to the serial chain; in parentheses, its percentage of the variance explained by the three '
            'together; negative values indicate suppression. Partial r²: a_{1} = sleep → pain; d_{21} = pain '
            '→ TMT-A, controlling for sleep; b_{2} = TMT-A → gait, controlling for sleep and pain. R²_{med} '
            'and partial r² are from linear models. Covariates: age and sex; education was added in the equation '
            'in which cognition is the dependent variable. N varies due to complete cases per model.')
    return title, new_table(header, widths, rows, bold, ids), note


def table3(t, ids):
    header = ['Cognitive measure', 'N', 'Indirect effect, cm/s per WOMAC point [95% CI]', 'p (FDR)',
              'R²_{med}, % (% of R²)', 'Partial r²: a / b / c′']
    widths = [2600, 700, 3300, 1100, 2000, 2600]
    rows, bold = [], set()
    for i, r in enumerate(t.itertuples()):
        rows.append([COG_NAME[r.cognition], str(r.N), eff(r.ie, r.ie_lo, r.ie_hi), pval(r.ie_FDR), r2med(r),
                     f'{r2s(r.pr2_a)} / {r2s(r.pr2_b)} / {r2s(r.pr2_c_prime)}'])
        if r.ie_FDR < 0.05:
            bold.add((i, 3))
    title = ('Table 3. Indirect Associations of Pain With Gait Velocity Through Cognition '
             '(Pain → Cognition → Gait)')
    note = ('Note. All four cognitive measures are shown. Indirect effect = a × b per 1-point higher WOMAC pain '
            '(0–20), from ordinary least squares mediation; negative values indicate slower gait. CI = 95% '
            'bias-corrected and accelerated bootstrap confidence interval (10,000 resamples). p (FDR) = bootstrap p, '
            'Benjamini–Hochberg corrected across the 4 models; bold, p (FDR) < .05. R²_{med} = percentage of '
            'the variance in gait velocity (after age and sex) shared by pain and the cognitive measure (Fairchild et '
            'al., 2009); in parentheses, its percentage of the variance explained by pain and cognition together. '
            'Partial r²: a = pain → cognition; b = cognition → gait, controlling for pain; c′ = pain '
            '→ gait, controlling for cognition. Covariates: age and sex; education was added in the equation in '
            'which cognition is the dependent variable. Models did not adjust for sleep. N varies due to complete cases '
            'per model. TMT = Trail Making Test (seconds; higher = slower); Stroop scores are items completed.')
    return title, new_table(header, widths, rows, bold, ids), note


TABLES = {'Table 1.docx': ('twopart', table1), 'Table 2.docx': ('serial', table2), 'Table 3.docx': ('standard', table3)}


def write_docx(src_revision, body, out):
    """Copy the revision .docx entry by entry, replacing only word/document.xml."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.docx', dir=os.path.dirname(out)).name
    with zipfile.ZipFile(src_revision) as zin, zipfile.ZipFile(tmp, 'w') as zout:
        for item in zin.infolist():
            data = body.encode('utf-8') if item.filename == 'word/document.xml' else zin.read(item.filename)
            zout.writestr(item, data)
    shutil.move(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--submission', required=True)
    ap.add_argument('--revision', required=True)
    ap.add_argument('--results', default=os.path.join(root, 'results', 'revision'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--tables', default=','.join(TABLES), help='comma-separated file names to (re)write')
    args = ap.parse_args()
    for fname, (analysis, build) in TABLES.items():
        if fname not in args.tables.split(','):
            continue
        sub, rev = os.path.join(args.submission, fname), os.path.join(args.revision, fname)
        doc = zipfile.ZipFile(sub).read('word/document.xml').decode('utf-8')
        if zipfile.ZipFile(rev).read('word/document.xml').decode('utf-8') != doc and not args.force:
            print(f'{fname}: revision body differs from the submitted one; skipped (use --force to rebuild)')
            continue
        if b'trackRevisions' not in zipfile.ZipFile(rev).read('word/settings.xml'):
            print(f'{fname}: Track Changes is off in the revision copy; skipped')
            continue
        ids = Ids()
        title, tbl, note = build(pd.read_csv(os.path.join(args.results, f'table_{analysis}.csv')), ids)
        write_docx(rev, revise_body(doc, title, tbl, note, ids), rev)
        print(f'{fname}: written with tracked changes ({ids.n - 9000} marks)')


if __name__ == '__main__':
    main()
