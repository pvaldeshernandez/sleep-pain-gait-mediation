#!/usr/bin/env python
"""Writes the participant characteristics table to Word from the CSV made by `desc_compute.py`.

The layout comes from a template .docx (an earlier draft of the same table): each template row is matched
to a CSV row by its label and its cells are refilled. Template rows with no CSV row (variables whose source
export is not available) get the `--pending` text in every cell, so no number from the template survives.
"""
import argparse
import os

import pandas as pd
from docx import Document

from desc_compute import GROUPS

RENAME = {'Preferred gait velocity, baseline, cm/s': 'Preferred gait velocity, cm/s'}   # template label → CSV label
NOTE = ('Values are mean (SD), mean (SD); median [IQR], or n (%). [n=x] marks a cell with missing values. '
        'Sample: participants with PSQI global, WOMAC pain, age, sex and gait velocity. '
        'Any WOMAC pain = WOMAC pain > 0. Chronic pain = pain on most days in the past 3 months (pain history). '
        'Comorbidity count is provisional (review of systems: high blood pressure, diabetes, history of heart '
        'medication, bronchitis/emphysema, thyroid, anemia, venous clots, glaucoma/cataracts). '
        'BDI-II = Beck Depression Inventory-II; STAI-T = State-Trait Anxiety Inventory, trait scale; '
        'KL = Kellgren-Lawrence grade.')


def set_text(cell, text):
    """Replaces a cell's text, keeping the first run's formatting."""
    runs = [r for p in cell.paragraphs for r in p.runs]
    if not runs:
        cell.paragraphs[0].add_run(text)
        return
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)
    first = runs[0]
    for child in list(first._r):
        if not child.tag.endswith('}rPr'):
            first._r.remove(child)
    lines = text.split('\n')
    first.add_text(lines[0])
    for line in lines[1:]:
        first.add_break()
        first.add_text(line)


def fill(doc, t, pending):
    """Refills the template table; returns the labels left pending."""
    ns = t[t['kind'] == 'n'].iloc[0]
    rows = {r['Characteristic']: r for _, r in t.iterrows() if r['kind'] != 'n'}
    table = doc.tables[0]
    left, used = [], set()
    for i, row in enumerate(table.rows):
        cells = row.cells
        if i == 0:
            for c, g in zip(cells[1:], GROUPS):
                set_text(c, f'{g}\n(n = {int(ns[g])})')
            continue
        raw = cells[0].text
        label = RENAME.get(raw.strip(), raw.strip())
        if label in rows:
            used.add(label)
            if label != raw.strip():
                set_text(cells[0], raw.replace(raw.strip(), label))
            for c, g in zip(cells[1:], GROUPS):
                set_text(c, str(rows[label][g]))
        elif any(c.text.strip() for c in cells[1:]):
            left.append(label)
            for c in cells[1:]:
                set_text(c, pending)
    missing = sorted(set(rows) - used)
    if missing:
        raise SystemExit(f'CSV rows with no template row: {missing}')
    return left


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default=os.path.join(root, 'results', 'revision', 'table_descriptives_combined.csv'))
    ap.add_argument('--template', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pending', default='pending')
    a = ap.parse_args()
    t = pd.read_csv(a.csv).fillna('')
    doc = Document(a.template)
    left = fill(doc, t, a.pending)
    body = doc.element.body
    after = [p for p in doc.paragraphs if p._p.getprevious() is not None and p._p.getprevious().tag.endswith('}tbl')]
    if after:
        for r in after[0].runs[1:]:
            r._r.getparent().remove(r._r)
        after[0].runs[0].text = NOTE
    doc.save(a.out)
    print(a.out)
    print('pending rows:', left)


if __name__ == '__main__':
    main()
