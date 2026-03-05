#!/usr/bin/env python3
"""
Generate mediation path diagram figures for UPBEAT Sleep-Pain-Gait project.

Option A: Three vertically stacked panels (one per analysis)
Option B: One unified diagram with color-coded paths

No data required — purely schematic.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os
import shutil

# ── Constants ──────────────────────────────────────────────────────────────────

MEASURES = {
    "Sleep\nQuality": "PSQI Total\n+ 7 Components",
    "Pain": "WOMAC Pain,\nGCPS Int., GCPS Dis.",
    "Cognition": "Trail A/B, Stroop CW,\nStroop Int., Ruff Unique",
    "Gait": "Preferred gait\nvelocity (cm/s)",
}

COLOR_A1 = "#2166AC"   # blue  — Analysis 1
COLOR_A2 = "#B2182B"   # red   — Analysis 2
COLOR_A3 = "#1B7837"   # green — Analysis 3

# Box styling
BOX_FILL = "#F0F0F0"
BOX_EDGE = "#333333"
BOX_LW = 1.3
BOX_ROUND = 0.04

# Text
TITLE_FS = 13
MEAS_FS = 9
MEAS_COLOR = "#555555"
LABEL_FS = 12
PANEL_LABEL_FS = 15

# Arrow
ARROW_LW = 1.6
ARROW_MUT = 13


# ── Helpers ────────────────────────────────────────────────────────────────────

def draw_box(ax, cx, cy, label, box_w=2.2, box_h=0.85, show_measures=True):
    """Rounded rectangle with bold label; measures shown below box."""
    x0 = cx - box_w / 2
    y0 = cy - box_h / 2
    box = FancyBboxPatch(
        (x0, y0), box_w, box_h,
        boxstyle=f"round,pad={BOX_ROUND}",
        facecolor=BOX_FILL, edgecolor=BOX_EDGE, linewidth=BOX_LW,
        zorder=5,
    )
    ax.add_patch(box)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=TITLE_FS, fontweight="bold", zorder=6, linespacing=1.05)
    if show_measures:
        m = MEASURES.get(label, "")
        if m:
            ax.text(cx, y0 - 0.08, m, ha="center", va="top",
                    fontsize=MEAS_FS, color=MEAS_COLOR, fontstyle="italic",
                    zorder=7, linespacing=1.1,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.0))
    # "b_low" is below measure text — use as anchor for c' curves
    return {
        "r": (x0 + box_w, cy),
        "l": (x0, cy),
        "t": (cx, cy + box_h / 2),
        "b": (cx, cy - box_h / 2),
        "b_low": (cx, cy - box_h / 2 - 0.55),
    }


def straight(ax, p0, p1, label="", color="black", dy=0.0,
             label_above=True, lw=ARROW_LW, zorder=4):
    """Horizontal arrow with label."""
    s = (p0[0], p0[1] + dy)
    e = (p1[0], p1[1] + dy)
    ax.add_patch(FancyArrowPatch(
        s, e, arrowstyle="-|>", mutation_scale=ARROW_MUT,
        connectionstyle="arc3,rad=0",
        color=color, linewidth=lw, zorder=zorder,
    ))
    if label:
        mx = (s[0] + e[0]) / 2
        my = (s[1] + e[1]) / 2 + (0.16 if label_above else -0.20)
        ax.text(mx, my, label, ha="center", va="center",
                fontsize=LABEL_FS, fontstyle="italic", color=color,
                fontweight="medium", zorder=zorder + 1,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.9, pad=1.5))


def curved_below(ax, p0, p1, label="", color="black", depth=0.6,
                 linestyle="--", lw=ARROW_LW, label_x_frac=0.5,
                 label_dy=0.0, zorder=3):
    """
    Manual Bezier curve BELOW the boxes.
    Uses a quadratic Bezier so we control exactly how far down it goes.
    """
    sx, sy = p0
    ex, ey = p1
    # Control point: midpoint x, below by `depth`
    cx = sx + (ex - sx) * 0.5
    cy = min(sy, ey) - depth

    # Sample bezier
    t = np.linspace(0, 1, 80)
    bx = (1 - t) ** 2 * sx + 2 * (1 - t) * t * cx + t ** 2 * ex
    by = (1 - t) ** 2 * sy + 2 * (1 - t) * t * cy + t ** 2 * ey

    ax.plot(bx, by, color=color, linewidth=lw, linestyle=linestyle,
            zorder=zorder, solid_capstyle="round")

    # Arrowhead at end
    dx = bx[-1] - bx[-3]
    dxy = by[-1] - by[-3]
    ax.annotate("", xy=(ex, ey),
                xytext=(ex - dx * 3, ey - dxy * 3),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=ARROW_MUT),
                zorder=zorder)

    if label:
        # Place at curve apex
        lx = sx + (ex - sx) * label_x_frac
        lt = label_x_frac
        ly = ((1 - lt) ** 2 * sy + 2 * (1 - lt) * lt * cy
              + lt ** 2 * ey) + label_dy
        ax.text(lx, ly, label, ha="center", va="center",
                fontsize=LABEL_FS - 0.5, fontstyle="italic", color=color,
                fontweight="medium", zorder=zorder + 1,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.9, pad=1.5))


def curved_above(ax, p0, p1, label="", color="black", height=0.7,
                 linestyle="-", lw=ARROW_LW, label_x_frac=0.5,
                 label_dy=0.0, zorder=4):
    """Manual Bezier curve ABOVE the boxes."""
    sx, sy = p0
    ex, ey = p1
    cx = sx + (ex - sx) * 0.5
    cy = max(sy, ey) + height

    t = np.linspace(0, 1, 80)
    bx = (1 - t) ** 2 * sx + 2 * (1 - t) * t * cx + t ** 2 * ex
    by = (1 - t) ** 2 * sy + 2 * (1 - t) * t * cy + t ** 2 * ey

    ax.plot(bx, by, color=color, linewidth=lw, linestyle=linestyle,
            zorder=zorder, solid_capstyle="round")
    dx = bx[-1] - bx[-3]
    dxy = by[-1] - by[-3]
    ax.annotate("", xy=(ex, ey),
                xytext=(ex - dx * 3, ey - dxy * 3),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=ARROW_MUT),
                zorder=zorder)
    if label:
        lt = label_x_frac
        lx = sx + (ex - sx) * lt
        ly = ((1 - lt) ** 2 * sy + 2 * (1 - lt) * lt * cy
              + lt ** 2 * ey) + label_dy
        ax.text(lx, ly, label, ha="center", va="center",
                fontsize=LABEL_FS, fontstyle="italic", color=color,
                fontweight="medium", zorder=zorder + 1,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.9, pad=1.5))


# ── Option A: Three-panel figure ─────────────────────────────────────────────

def make_panel_figure(outpath):
    fig, axes = plt.subplots(3, 1, figsize=(10, 14.5))
    fig.subplots_adjust(hspace=0.08, top=0.98, bottom=0.01, left=0.02, right=0.98)

    BW = 2.3   # box width
    BH = 0.85  # box height
    CY = 1.0   # box center y (leave room below for c' arc)

    # ── Panel A: Sleep → Pain → Gait ──────────────────────────────────────
    ax = axes[0]
    ax.set_xlim(-0.8, 11.0)
    ax.set_ylim(-2.0, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(-0.5, 2.2, "A", fontsize=PANEL_LABEL_FS, fontweight="bold")
    ax.text(5.1, 2.2, "Analysis 1:  Sleep → Pain → Gait",
            ha="center", fontsize=12, fontstyle="italic")

    xs_a = [1.5, 5.1, 8.7]
    names_a = ["Sleep\nQuality", "Pain", "Gait"]
    pts = [draw_box(ax, x, CY, n, box_w=BW, box_h=BH) for x, n in zip(xs_a, names_a)]

    straight(ax, pts[0]["r"], pts[1]["l"], label="a")
    straight(ax, pts[1]["r"], pts[2]["l"], label="b")
    curved_below(ax, pts[0]["b_low"], pts[2]["b_low"],
                 label="c′", depth=0.7)

    # ── Panel B: Sleep → Pain → Cognition → Gait ─────────────────────────
    ax = axes[1]
    ax.set_xlim(-0.8, 11.0)
    ax.set_ylim(-2.0, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(-0.5, 2.2, "B", fontsize=PANEL_LABEL_FS, fontweight="bold")
    ax.text(5.1, 2.2, "Analysis 2:  Sleep → Pain → Cognition → Gait",
            ha="center", fontsize=12, fontstyle="italic")

    xs_b = [0.6, 3.6, 7.0, 10.0]
    names_b = ["Sleep\nQuality", "Pain", "Cognition", "Gait"]
    bws = [2.0, 2.0, 2.3, 2.0]
    pts = [draw_box(ax, x, CY, n, box_w=w, box_h=BH)
           for x, n, w in zip(xs_b, names_b, bws)]

    straight(ax, pts[0]["r"], pts[1]["l"], label=r"$a_1$")
    straight(ax, pts[1]["r"], pts[2]["l"], label=r"$d_{21}$")
    straight(ax, pts[2]["r"], pts[3]["l"], label=r"$b_2$")
    curved_below(ax, pts[0]["b_low"], pts[3]["b_low"],
                 label="c′", depth=0.7)

    # ── Panel C: Pain → Cognition → Gait ──────────────────────────────────
    ax = axes[2]
    ax.set_xlim(-0.8, 11.0)
    ax.set_ylim(-2.0, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(-0.5, 2.2, "C", fontsize=PANEL_LABEL_FS, fontweight="bold")
    ax.text(5.1, 2.2, "Analysis 3:  Pain → Cognition → Gait",
            ha="center", fontsize=12, fontstyle="italic")

    xs_c = [1.5, 5.1, 8.7]
    names_c = ["Pain", "Cognition", "Gait"]
    bws = [2.3, 2.5, 2.3]
    pts = [draw_box(ax, x, CY, n, box_w=w, box_h=BH)
           for x, n, w in zip(xs_c, names_c, bws)]

    straight(ax, pts[0]["r"], pts[1]["l"], label="a")
    straight(ax, pts[1]["r"], pts[2]["l"], label="b")
    curved_below(ax, pts[0]["b_low"], pts[2]["b_low"],
                 label="c′", depth=0.7)

    fig.savefig(outpath, dpi=300, bbox_inches="tight", pad_inches=0.1,
                facecolor="white")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── Option B: Unified diagram ─────────────────────────────────────────────────

def _arrow(ax, p0, p1, label="", color="black", linestyle="-",
           lw=ARROW_LW, label_frac=0.5, label_side="above",
           label_offset=0.18, zorder=4):
    """General straight arrow between any two points with label offset
    perpendicular to the arrow direction."""
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ARROW_MUT,
        connectionstyle="arc3,rad=0",
        color=color, linewidth=lw, linestyle=linestyle, zorder=zorder,
    ))
    if label:
        # Midpoint along the arrow at label_frac
        mx = p0[0] + (p1[0] - p0[0]) * label_frac
        my = p0[1] + (p1[1] - p0[1]) * label_frac
        # Perpendicular direction (rotate arrow direction 90 deg)
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = (dx**2 + dy**2) ** 0.5
        if length > 0:
            nx, ny = -dy / length, dx / length  # normal (left of direction)
        else:
            nx, ny = 0, 1
        sign = 1 if label_side == "above" else -1
        lx = mx + sign * nx * label_offset
        ly = my + sign * ny * label_offset
        ax.text(lx, ly, label, ha="center", va="center",
                fontsize=LABEL_FS, fontstyle="italic", color=color,
                fontweight="medium", zorder=zorder + 1,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.9, pad=1.5))


def make_unified_figure(outpath):
    """Diamond layout: Pain & Cognition above, Sleep & Gait below (closer).
    All arrows aim center-to-center; boxes occlude the inside segments."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-2.3, 3.7)
    ax.set_aspect("equal")
    ax.axis("off")

    BH = 0.95

    # ── Box positions (closer together) ───────────────────────────────────
    sleep_x, sleep_y = 1.5, 0.0
    gait_x, gait_y = 8.5, 0.0
    pain_x, pain_y = 3.0, 3.0
    cog_x, cog_y = 7.0, 3.0

    # Centers
    S = (sleep_x, sleep_y)
    P = (pain_x, pain_y)
    C = (cog_x, cog_y)
    G = (gait_x, gait_y)

    # Draw boxes (zorder=5 so they occlude arrows at zorder=4)
    sleep = draw_box(ax, *S, "Sleep\nQuality", box_w=2.2, box_h=BH)
    pain = draw_box(ax, *P, "Pain", box_w=2.0, box_h=BH)
    cog = draw_box(ax, *C, "Cognition", box_w=2.4, box_h=BH)
    gait = draw_box(ax, *G, "Gait", box_w=2.0, box_h=BH)

    # ── Parallel-offset helper ────────────────────────────────────────────
    def offset_pair(p0, p1, dist):
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = (dx**2 + dy**2) ** 0.5
        nx, ny = -dy / length, dx / length
        return (
            ((p0[0] + nx * dist, p0[1] + ny * dist),
             (p1[0] + nx * dist, p1[1] + ny * dist)),
            ((p0[0] - nx * dist, p0[1] - ny * dist),
             (p1[0] - nx * dist, p1[1] - ny * dist)),
        )

    off = 0.12

    # ── Sleep → Pain: Analysis 1 (blue) & Analysis 2 (red) ───────────────
    (a1_s, a1_e), (a2_s, a2_e) = offset_pair(S, P, off)
    _arrow(ax, a1_s, a1_e, label=r"$a_1$", color=COLOR_A1,
           label_side="above", label_offset=0.28)
    _arrow(ax, a2_s, a2_e, label=r"$a_2$", color=COLOR_A2,
           label_side="below", label_offset=0.28)

    # ── Pain → Cognition: Analysis 2 (red) & Analysis 3 (green) ──────────
    (g_s, g_e), (r_s, r_e) = offset_pair(P, C, off)
    _arrow(ax, g_s, g_e, label=r"$a_3$", color=COLOR_A3,
           label_side="above", label_offset=0.22)
    _arrow(ax, r_s, r_e, label=r"$d_2$", color=COLOR_A2,
           label_side="below", label_offset=0.25)

    # ── Cognition → Gait: Analysis 2 (red) & Analysis 3 (green) ──────────
    # Red (b₂) on the left side (toward center), green (b₃) on right
    (r_s, r_e), (g_s, g_e) = offset_pair(C, G, off)
    _arrow(ax, r_s, r_e, label=r"$b_2$", color=COLOR_A2,
           label_side="above", label_offset=0.28)
    _arrow(ax, g_s, g_e, label=r"$b_3$", color=COLOR_A3,
           label_side="below", label_offset=0.28)

    # ── Pain → Gait (Analysis 1 blue "b₁"): direct diagonal ─────────────
    _arrow(ax, P, G, label=r"$b_1$", color=COLOR_A1,
           label_side="below", label_offset=0.28, label_frac=0.5)

    # ── Sleep → Cognition (Analysis 2 red "a'₂"): direct diagonal
    _arrow(ax, S, C, label=r"$a'_2$", color=COLOR_A2,
           label_side="above", label_offset=0.28, label_frac=0.5)

    # ── Direct effects c' (dashed) ────────────────────────────────────────
    # c'₁ (blue, Sleep→Gait)
    curved_below(ax, S, G,
                 label="c′₁", color=COLOR_A1,
                 depth=0.8, label_x_frac=0.4)
    # c'₂ (red, Sleep→Gait)
    curved_below(ax, S, G,
                 label="c′₂", color=COLOR_A2,
                 depth=1.4, label_x_frac=0.6)
    # c'₃ (green, Pain→Gait): arc through the middle gap
    curved_below(ax, P, G,
                 label="c′₃", color=COLOR_A3,
                 depth=1.0, label_x_frac=0.45, label_dy=0.10)

    # ── Legend ─────────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(facecolor=COLOR_A1, edgecolor=COLOR_A1,
                       label="Analysis 1:  Sleep → Pain → Gait"),
        mpatches.Patch(facecolor=COLOR_A2, edgecolor=COLOR_A2,
                       label="Analysis 2:  Sleep → Pain → Cognition → Gait"),
        mpatches.Patch(facecolor=COLOR_A3, edgecolor=COLOR_A3,
                       label="Analysis 3:  Pain → Cognition → Gait"),
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=10,
              frameon=True, fancybox=True, framealpha=0.95,
              edgecolor="#CCCCCC")

    fig.savefig(outpath, dpi=300, bbox_inches="tight", pad_inches=0.1,
                facecolor="white")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(script_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    panel_path = os.path.join(fig_dir, "mediation_diagram_panels.png")
    unified_path = os.path.join(fig_dir, "mediation_diagram_unified.png")

    make_panel_figure(panel_path)
    make_unified_figure(unified_path)

    # Copy to diagnostics_output
    diag_dir = os.path.join(os.path.dirname(script_dir), "diagnostics_output")
    if os.path.isdir(diag_dir):
        for src in [panel_path, unified_path]:
            dst = os.path.join(diag_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            print(f"Copied → {dst}")
    else:
        print(f"Warning: {diag_dir} not found, skipping copy")


if __name__ == "__main__":
    main()
