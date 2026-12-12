"""Johnson-Neyman-style figures of the indirect effect along sleep. Reads results/revision/*.json only.

One figure per set of eight sleep models (PSQI global score + C1-C7):
  Analysis 1 (sleep -> pain -> gait), effect 'ie'                    -> ie_fig_twopart.{png,pdf}
  Analysis 2 (sleep -> pain -> cognition -> gait), effect 'ie_serial',
  one figure per cognitive measure                                  -> ie_fig_serial_<cognition>.{png,pdf}
Layout: PSQI global score as a wide panel (A, local effect per point, curve), then C1-C7 (B-H, effect of each
1-point step, drawn between the two levels it connects), one shared y axis for C1-C7, legends (one per panel
type) in the last
slot. Band (A) and bars (B-H): 95% simultaneous (the pointwise intervals in the JSON are not drawn: the global
test behind the FDR correction is the simultaneous one). One color rule in every panel: blue where the
simultaneous band or interval excludes 0 and the model's global test survives FDR; gray everywhere else (band
or interval includes 0, or model not significant after FDR). Strips under each panel: participants per sleep
level; diagonal stripes: sleep values nobody had. No titles: the caption carries the explanation.

The same two figures with the indirect association split into its two parts (due to the presence of pain, due
to pain severity), same layout, when the results hold the parts ('<effect>_occurrence', '<effect>_severity'):
both parts in every panel, each with its simultaneous band or interval (color and marker identify the part; a
hollow marker means that the interval includes 0), and their sum, the indirect association, as a black line (A)
or a black dash (B-H), solid where its own band excludes 0 and the model survives FDR, hollow (two fine edges,
same overall width) elsewhere
                                                                   -> <name>_parts.{png,pdf}
These are the paper's Figure 2 (Analysis 1) and Figure 3 (Analysis 2, Trail A), and Figures S9-S11 (other
cognitive measures); --export writes Figure 2.jpg and Figure 3.jpg from them (since 2026-12-11).

Also: a schematic Venn diagram that defines R2med, labeled with the value of the PSQI global score model of
Analysis 1 (for the response letter)                               -> venn_twopart_PSQI_Total.png

Usage: python ie_plot.py [--indir results/revision] [--outdir figures/revision]
"""
import argparse
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.transforms import Bbox, blended_transform_factory
from matplotlib.legend import Legend
from matplotlib.text import Text
import pandas as pd
from run_analyses import SCALE_INFO
from ie_core import SLEEP_NAME as AXIS_NAME

INK, INK2, GRID, BLUE, UNOBS, BAR = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#bdbcb5', '#c3c2b7'
GRAY = '#8f8e88'          # band/interval includes 0, or the model's global test does not survive FDR
HATCH = '////'            # diagonal stripes (color UNOBS) over sleep values nobody had
A_BAND, BAR_LW = 0.28, 2.6   # simultaneous band (A) opacity; simultaneous interval bar (B-H) width
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'hatch.linewidth': 0.5})


def runs(mask):
    """Runs of equal consecutive values in a boolean array, as (start, stop, value) with stop exclusive."""
    mask = np.asarray(mask, bool)
    cuts = np.r_[0, np.flatnonzero(np.diff(mask.astype(int))) + 1, len(mask)]
    return [(int(s), int(t), bool(mask[s])) for s, t in zip(cuts[:-1], cuts[1:])]


def excludes_zero(e):
    """Where the simultaneous band or interval of the effect `e` excludes 0 (one value per sleep value or step)."""
    return (np.array(e['sim_hi']) < 0) | (np.array(e['sim_lo']) > 0)


def counts_of(r):
    return {int(float(k)): v for k, v in r['counts'].items()}


def shade_unobserved(axes, counts, scale_max):
    """Diagonal stripes over every scale value that no participant had (adjacent values as one block)."""
    missing = np.array([lv not in counts for lv in range(scale_max + 1)])
    for s, t, miss in runs(missing):
        if miss:
            for ax in axes:
                ax.axvspan(s - 0.5, t - 0.5, fc='none', ec=UNOBS, hatch=HATCH, lw=0, zorder=0)


def count_strip(ax, counts, scale_max, xlabel, nmax):
    """Participants per sleep level, under the effect panel (shared height scale within a figure)."""
    ax.bar(list(counts), list(counts.values()), width=0.8 if scale_max > 3 else 0.45, color=BAR, lw=0)
    ax.set_xlim(-0.5, scale_max + 0.5); ax.set_ylim(0, nmax * 1.05)
    ax.set_yticks([0, nmax]); ax.tick_params(axis='y', labelsize=6.5, length=2)
    ax.set_ylabel('n', rotation=0, labelpad=6, va='center'); ax.spines['left'].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=8 if scale_max > 3 else 7.2)


def effect_axes(fig, cell, ratio=0.24):
    sub = GridSpecFromSubplotSpec(2, 1, cell, height_ratios=[1, ratio], hspace=0.16)
    a, h = fig.add_subplot(sub[0]), fig.add_subplot(sub[1], sharex=None)
    a.grid(axis='y', color=GRID, lw=0.6); a.set_axisbelow(True); a.axhline(0, color=INK, lw=0.8, zorder=1)
    plt.setp(a.get_xticklabels(), visible=False)
    return a, h


def frame(a, h, r, nmax, ylim):
    """Everything in a panel but the effect: stripes over unobserved sleep values, axis limits and ticks, and
    the strip of participants per sleep level."""
    smax, cnt = SCALE_INFO[r['sleep']][0], counts_of(r)
    ticks = range(0, smax + 1, 3 if smax > 3 else 1)
    shade_unobserved((a, h), cnt, smax)
    a.set_xlim(-0.5, smax + 0.5); a.set_xticks(ticks); a.set_ylim(*ylim)
    count_strip(h, cnt, smax, AXIS_NAME[r['sleep']], nmax)
    h.set_xticks(ticks)


def draw_curve(a, r, e, model_sig=True, color=None):
    """Local effect along a many-level scale: estimate and simultaneous band. Default color rule: blue over the
    sleep values where the band excludes 0 (and the model survives FDR, `model_sig`), gray over the rest.
    With `color`, the whole curve takes that color (one series among several)."""
    at = np.array(r['at'])
    est, lo, hi = (np.array(e[k]) for k in ('est', 'sim_lo', 'sim_hi'))
    for s, t, ex in runs(excludes_zero(e) & model_sig if color is None else np.ones(len(at), bool)):
        seg = slice(s, min(t + 1, len(at)))               # up to the first value of the next run: no gap
        col = color or (BLUE if ex else GRAY)
        a.fill_between(at[seg], lo[seg], hi[seg], color=col, alpha=A_BAND, lw=0)
        a.plot(at[seg], est[seg], color=col, lw=1.6, solid_capstyle='butt')


def draw_jumps(a, r, e, model_sig=True, color=None, dodge=0.0, marker='o'):
    """1-point jumps on a 0-3 scale: dot = estimate, bar = simultaneous interval. Default color rule: blue where
    the interval excludes 0 (and the model survives FDR, `model_sig`), gray otherwise. With `color`, every mark
    takes that color (one series among several, shifted sideways by `dodge`) and the marker is hollow where the
    interval includes 0."""
    lv = np.array(r['at'])
    for i, (xx, ex) in enumerate(zip(lv[:-1] + 0.5 + dodge, excludes_zero(e) & model_sig)):
        col = color or (BLUE if ex else GRAY)
        a.plot([xx, xx], [e['sim_lo'][i], e['sim_hi'][i]], color=col, lw=BAR_LW, alpha=0.75, solid_capstyle='butt')
        a.plot(xx, e['est'][i], marker, ms=5, mfc=col if ex or color is None else 'white', mec=col, mew=1.3, zorder=5)


LABEL_GAP, LETTER_GAP = 0.068, 0.14   # figure-width fractions left of the first column's axis


def label_and_letter(fig, ax, letter, label_x, letter_x):
    """Put the y-axis label (if label_x) and the panel letter at fixed figure x positions, so that labels and
    letters line up down the figure whatever the tick-label widths; the letter sits on the panel's top edge."""
    if label_x is not None:
        ax.yaxis.set_label_coords(label_x, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes))
    ax.text(letter_x, 1.0, letter, transform=blended_transform_factory(fig.transFigure, ax.transAxes),
            fontsize=11, fontweight='bold', va='bottom', ha='left')


def padded(lo, hi, pad=0.08):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo
    return lo - pad * span, hi + pad * span + 0.06 * span


def legend_groups(blue, unobserved):
    """Legend entries: [(title, handles, labels), ...]. The shapes (A: line and band; B-H: dot on a bar), then
    the color rule shared by all panels, then the stripes (only if some sleep value is `unobserved`). The shape
    handles are blue if anything in the figure is `blue`, else gray."""
    c = BLUE if blue else GRAY
    dot = lambda col: Line2D([], [], ls='', marker='o', ms=5, mfc=col, mec=col, mew=1.3)
    bar = lambda col: Line2D([], [], color=col, lw=BAR_LW, alpha=0.75)
    band = lambda col: Patch(color=col, alpha=A_BAND, lw=0)
    key = lambda col: (Line2D([], [], color=col, lw=1.6), dot(col))
    groups = [('Panel A', [Line2D([], [], color=c, lw=1.6), band(c)], ['estimate', '95% simultaneous band']),
              ('Panels B\u2013H', [dot(c), bar(c)], ['estimate', '95% simultaneous interval']),
              ('All panels', ([key(BLUE)] if blue else []) + [key(GRAY)],
               (['blue: band or interval excludes 0'] if blue else []) +
               ['gray: includes 0, or model not\nsignificant after FDR correction'])]
    if unobserved:
        groups[-1][1].append(Patch(fc='none', ec=UNOBS, hatch=HATCH * 2, lw=0))
        groups[-1][2].append('no participants at this sleep value')
    return groups


def draw_legends(fig, ax, groups, gap=0.035):
    """Stack one legend per group down the (empty) axes `ax`, each with its own title, then center the stack."""
    kw = dict(handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, loc='upper left', frameon=False,
              fontsize=6.5, title_fontsize=6.5, handlelength=2.6, labelspacing=0.3, borderaxespad=0, borderpad=0,
              alignment='left')
    legs, y = [], 1.0
    for title, hs, ls in groups:
        lg = ax.legend(hs, ls, title=title, bbox_to_anchor=(0, y), **kw)
        if title:
            lg.get_title().set_fontweight('bold')
        ax.add_artist(lg); legs.append((lg, y))
        fig.canvas.draw()
        y -= lg.get_window_extent().height / ax.get_window_extent().height + gap
    shift = (y + gap) / 2                              # leftover height, split above and below
    for lg, y0 in legs:
        lg.set_bbox_to_anchor((0, y0 - shift), transform=ax.transAxes)


def ink_bbox(fig, pad=0.1):
    """Bounding box (inches) of everything drawn in the figure: axes, non-empty visible texts and legends, plus
    `pad`. Used for saving in place of bbox_inches='tight', which left out the legends and the x label that
    extend past the last column, so the PNG and PDF came out cut on the right."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    keep = lambda a: a.get_visible() and (isinstance(a, Legend) or (isinstance(a, Text) and a.get_text().strip()))
    boxes = [a.get_window_extent(r) for a in fig.findobj(keep)] + [ax.get_window_extent(r) for ax in fig.axes if ax.axison]
    return Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(pad)


def layout(rs):
    """The eight-panel layout shared by the figures. Returns the figure, the panels as (effect axis, strip
    axis, model, strip height) with the PSQI global score first (wide panel A) and C1-C7 after it (B-H), and
    the empty axis for the legends (last slot)."""
    by = {r['sleep']: r for r in rs}
    total = by['PSQI Total']
    comps = [by[k] for k in AXIS_NAME if k != 'PSQI Total' and k in by]
    roundup = lambda v: int(np.ceil(v / 10.0) * 10)
    nmax_t = roundup(max(counts_of(total).values()))                  # own strip scale for the 0-21 panel
    nmax = roundup(max(max(counts_of(r).values()) for r in comps))    # shared by C1-C7
    fig = plt.figure(figsize=(7.2, 7.5), dpi=300)
    outer = GridSpec(3, 4, figure=fig, height_ratios=[1.15, 1, 1], hspace=0.42, wspace=0.34)
    panels = [effect_axes(fig, outer[0, :], ratio=0.2) + (total, nmax_t)]
    panels += [effect_axes(fig, outer[1 + i // 4, i % 4]) + (r, nmax) for i, r in enumerate(comps)]
    lg = fig.add_subplot(outer[2, 3]); lg.axis('off')
    return fig, panels, lg


def label_panels(fig, panels, name):
    """Panel letters and y labels (`name`, with the unit of each panel type); C1-C7 share the y axis, so only
    the first column shows its tick labels."""
    x0 = panels[0][0].get_position().x0           # left edge shared by A and the first column of B-H
    for i, (a, _, _, _) in enumerate(panels):
        if i == 0 or (i - 1) % 4 == 0:
            a.set_ylabel(f"{name}\n(cm/s per {'PSQI point' if i == 0 else '1-point step'})")
            label_and_letter(fig, a, 'ABCDEFGH'[i], x0 - LABEL_GAP, x0 - LETTER_GAP)
        else:
            plt.setp(a.get_yticklabels(), visible=False)
            label_and_letter(fig, a, 'ABCDEFGH'[i], None, a.get_position().x0 - 0.035)


def save(fig, out, export=None):
    """PNG and PDF at `out`; `export` also saves a 400-dpi JPEG at that path (submission file)."""
    box = ink_bbox(fig)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', bbox_inches=box, facecolor='white')
    if export:
        fig.savefig(export, dpi=400, bbox_inches=box, facecolor='white', pil_kwargs={'quality': 95})
        print('wrote', export)
    plt.close(fig)
    print('wrote', out + '.png')


def figure(rs, key, out, fdr=None, export=None):
    """Eight-panel figure for one effect key across the eight sleep models in `rs` (PSQI global first).

    fdr: {sleep label: FDR-adjusted global p}; models with p >= .05 are drawn in gray (None: all in blue).
    export: also save a 400-dpi JPEG at this path (submission file).
    """
    sig = lambda lab: fdr is None or fdr[lab] < 0.05     # the model's global test survives FDR
    fig, panels, lg = layout(rs)
    band = lambda ps: padded(min(min(r['effects'][key]['sim_lo']) for _, _, r, _ in ps),
                             max(max(r['effects'][key]['sim_hi']) for _, _, r, _ in ps))
    ylim_t, ylim_c = band(panels[:1]), band(panels[1:])               # C1-C7 share one y axis
    for i, (a, h, r, nmax) in enumerate(panels):
        frame(a, h, r, nmax, ylim_c if i else ylim_t)
        (draw_jumps if i else draw_curve)(a, r, r['effects'][key], sig(r['sleep']))
    label_panels(fig, panels, 'Indirect association with gait')
    draw_legends(fig, lg, legend_groups(
        blue=any(sig(r['sleep']) and excludes_zero(r['effects'][key]).any() for r in rs),
        unobserved=any(len(counts_of(r)) <= SCALE_INFO[r['sleep']][0] for r in rs)))
    save(fig, out, export)


PARTS = [('occurrence', 'presence of pain', '#2a78d6', 'o', -0.13),      # suffix of the effect key, name, color,
         ('severity', 'pain severity', '#eb6834', 's', 0.13)]            # marker, sideways shift in panels B-H
SUM_LW, SUM_EDGE = 2.2, 0.6      # the sum of the two parts: line width; width of each edge of the hollow line


def sum_style(solid):
    """Line properties of the sum of the two parts: a solid black line, or the same line hollowed out (its two
    fine edges only, same overall width, so that what lies under it shows through) where the sum is not
    distinguishable from 0. The edges are the line shifted up and down, which is exact for a flat line and
    close for the gentle slopes of these figures."""
    if solid:
        return dict(color=INK, lw=SUM_LW, solid_capstyle='butt')
    d = (SUM_LW - SUM_EDGE) / 2
    return dict(color=INK, lw=SUM_EDGE, solid_capstyle='butt',
                path_effects=[patheffects.Stroke(offset=(0, d)), patheffects.Stroke(offset=(0, -d))])


def part_keys(total):
    """Effect keys of the two parts of the effect `total` ('ie' -> 'ie_occurrence', 'ie_severity')."""
    return [f'{total}_{suffix}' for suffix, *_ in PARTS]


def has_parts(rs, total):
    return all(k in r['effects'] for r in rs for k in part_keys(total))


def parts_legend_groups(unobserved, solid_sum, hollow_sum):
    """Legend entries of figure_parts: the two parts (color and marker) with their bands, their sum and its
    rule (an entry for solid and one for hollow, each only if some sum is drawn that way), and the stripes."""
    part = lambda col, mk: (Line2D([], [], color=col, lw=1.6), Line2D([], [], ls='', marker=mk, ms=5, mfc=col, mec=col))
    total = lambda solid: Line2D([], [], **sum_style(solid))
    groups = [('Part of the indirect\nassociation due to', [part(c, m) for _, _, c, m, _ in PARTS],
               [n for _, n, _, _, _ in PARTS]),
              ('Each part', [tuple(Patch(color=c, alpha=A_BAND, lw=0) for _, _, c, _, _ in PARTS),
                             tuple(Line2D([], [], ls='', marker=m, ms=5, mfc='white', mec=c, mew=1.3)
                                   for _, _, c, m, _ in PARTS)],
               ['95% simultaneous band (A)\nor interval (B\u2013H)', 'hollow: interval includes 0']),
              ('Sum of the two parts\n(indirect association)',
               ([total(True)] if solid_sum else []) + ([total(False)] if hollow_sum else []),
               (['solid: its band or interval\nexcludes 0'] if solid_sum else []) +
               (['hollow: includes 0, or model not\nsignificant after FDR correction'] if hollow_sum else []))]
    if unobserved:
        groups.append(('', [Patch(fc='none', ec=UNOBS, hatch=HATCH * 2, lw=0)], ['no participants at this sleep value']))
    return groups


def draw_sum(a, r, e, model_sig=True, jumps=False, half=0.36):
    """The sum of the two parts (the indirect association `e`), without its band: a black line along a
    many-level scale, a black dash (half-width `half`) per 1-point step on a 0-3 scale. Solid where its
    simultaneous band or interval excludes 0 and the model survives FDR (`model_sig`), hollow elsewhere: the
    rule that `figure` shows with blue and gray. The line is drawn over the two parts; the dashes are wider than
    the pair of markers and drawn under them, so that both stay readable."""
    at, est, solid = np.array(r['at']), np.array(e['est']), excludes_zero(e) & model_sig
    if jumps:
        for xx, yy, ex in zip(at[:-1] + 0.5, est, solid):
            a.plot([xx - half, xx + half], [yy, yy], zorder=3, **sum_style(ex))
        return
    for s, t, ex in runs(solid):
        seg = slice(s, min(t + 1, len(at)))
        a.plot(at[seg], est[seg], zorder=4, **sum_style(ex))


def figure_parts(rs, out, total='ie', fdr=None, export=None):
    """Eight-panel figure of the two parts of the indirect association `total` along sleep (`PARTS`: due to the
    presence of pain and due to pain severity), each with its simultaneous band or interval, and their sum
    (the effect `total` itself) as a black line (A) or a black dash (B-H). Color and marker identify the part; a
    hollow marker means that the interval includes 0. The sum carries the significance rule of `figure`: solid
    where its own band or interval excludes 0 and the model survives FDR, hollow elsewhere.

    fdr: {sleep label: FDR-adjusted global p of `total`}; the sum is hollow in models with p >= .05 (None: none).
    export: also save a 400-dpi JPEG at this path (submission file).
    """
    sig = lambda lab: fdr is None or fdr[lab] < 0.05
    fig, panels, lg = layout(rs)
    keys = part_keys(total)
    band = lambda ps: padded(min(min(r['effects'][k]['sim_lo']) for _, _, r, _ in ps for k in keys),
                             max(max(r['effects'][k]['sim_hi']) for _, _, r, _ in ps for k in keys))
    ylim_t, ylim_c = band(panels[:1]), band(panels[1:])
    for i, (a, h, r, nmax) in enumerate(panels):
        frame(a, h, r, nmax, ylim_c if i else ylim_t)
        draw_sum(a, r, r['effects'][total], sig(r['sleep']), jumps=bool(i))
        for key, (_, _, col, mk, dodge) in zip(keys, PARTS):
            if i:
                draw_jumps(a, r, r['effects'][key], color=col, dodge=dodge, marker=mk)
            else:
                draw_curve(a, r, r['effects'][key], color=col)
    label_panels(fig, panels, 'Part of the indirect association')
    solid = [excludes_zero(r['effects'][total]) & sig(r['sleep']) for r in rs]
    draw_legends(fig, lg, parts_legend_groups(
        unobserved=any(len(counts_of(r)) <= SCALE_INFO[r['sleep']][0] for r in rs),
        solid_sum=any(b.any() for b in solid), hollow_sum=any(not b.all() for b in solid)))
    save(fig, out, export)


def venn_r2med(r, out, names=('Sleep', 'Pain', 'Gait velocity')):
    """Schematic Venn diagram that defines R2med (after Fairchild et al. 2009, Fig. 1): three circles for the
    predictor, the mediator and the outcome; the region shared by all three is shaded and labeled with the
    R2med of the model (r['commonality']['parts']['X+M']). Not to scale."""
    r2med = 100 * r['commonality']['parts']['X+M']
    rad = 1.0
    cen = {'x': (-0.62, 0.45), 'm': (0.62, 0.45), 'y': (0.0, -0.55)}
    g = np.linspace(-2.2, 2.2, 900)
    gx, gy = np.meshgrid(g, g)
    inside = np.ones_like(gx, bool)
    for cx, cy in cen.values():
        inside &= (gx - cx) ** 2 + (gy - cy) ** 2 <= rad ** 2
    fig, ax = plt.subplots(figsize=(3.0, 2.9), dpi=300)
    ax.contourf(gx, gy, inside.astype(float), levels=[0.5, 1.5], colors=[BLUE], alpha=0.55)
    for cx, cy in cen.values():
        ax.add_patch(plt.Circle((cx, cy), rad, fc='none', ec=INK2, lw=0.9))
    note = dict(fontsize=8, color=INK, ha='center', va='center')
    ax.text(-1.0, 0.95, names[0], **note)
    ax.text(1.0, 0.95, names[1], **note)
    ax.text(0.0, -1.1, names[2], **note)
    ax.annotate(f'R\u00b2med = {r2med:.1f}%', xy=(0.0, 0.05), xytext=(0.0, 1.85), fontweight='bold',
                arrowprops=dict(arrowstyle='-', color=INK, lw=0.7), **note)
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.65, 2.0); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(out + '.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', out + '.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--indir', default=os.path.join(root, 'results', 'revision'))
    ap.add_argument('--outdir', default=os.path.join(root, 'figures', 'revision'))
    ap.add_argument('--export', default=None, help='folder for the submission files Figure 2.jpg (Analysis 1) and '
                    'Figure 3.jpg (Analysis 2, Trail A): the two-part figures when the results hold the parts')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    load = lambda a: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.indir, f'{a}_[0-9][0-9][0-9].json')))]

    def fdr_of(analysis, col, cognition=None):
        """{sleep label: FDR-adjusted global p} from ie_summarize.py's table (optionally one cognitive measure)."""
        t = pd.read_csv(os.path.join(args.indir, f'table_{analysis}.csv'))
        if cognition is not None:
            t = t[t['cognition'] == cognition]
        return dict(zip(t['sleep'], t[col]))
    exp = lambda name: os.path.join(args.export, name) if args.export and name else None

    def draw(rs, key, stem, fdr, jpg):
        """The figure of one effect: the total with its band (`figure`) and, when the results hold its two
        parts, the two parts with their sum (`figure_parts`). The submission file `jpg` is the two-part one."""
        parts = has_parts(rs, key)
        figure(rs, key, os.path.join(args.outdir, stem), fdr, None if parts else exp(jpg))
        if parts:
            figure_parts(rs, os.path.join(args.outdir, stem + '_parts'), key, fdr, exp(jpg))

    rs = load('twopart')
    if len(rs) == 8:
        draw(rs, 'ie', 'ie_fig_twopart', fdr_of('twopart', 'ie_FDR'), 'Figure 2.jpg')
    for r in rs:
        if r['sleep'] == 'PSQI Total':
            venn_r2med(r, os.path.join(args.outdir, 'venn_twopart_PSQI_Total'))
    rs = load('serial')
    for cog in dict.fromkeys(r['cognition'] for r in rs):
        sub = [r for r in rs if r['cognition'] == cog]
        if len(sub) == 8:
            draw(sub, 'ie_serial', 'ie_fig_serial_' + cog.replace(' ', '_').replace('-', '_'),
                 fdr_of('serial', 'ie_serial_FDR', cog), 'Figure 3.jpg' if cog == 'Trail A' else None)

if __name__ == '__main__':
    main()
