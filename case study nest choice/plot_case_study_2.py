"""Full case-study-2 figure: ecological cartoon (top) + regime sweep (bottom).

  (a) Low moving cost: revisable, stay-switch decisions illustrated by two
      arrows from the origin via Site 1 to Site 2.
  (b) High moving cost: irreversible decision illustrated by one decisive
      arrow from the origin directly to Site 2.
  (c) Regime diagram: optimal algorithm class at each (c_m, Delta_q).
  (d) Information used: mean samples gathered by the winning algorithm
      before first commitment.

Top-row content is a stripped-down version of the schematic in
``case_study_nest_site_choice.py`` (only the ecological-cartoon panels;
the activity-bar panels have been dropped). Bottom-row content uses the
data loader from ``regime_nest_choice.py``.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from regime_nest_choice import (
    ALGO_ORDER,
    ALGO_TO_INT,
    load_sweep,
    make_grids,
)


# ---------------------------------------------------------------------------
# Style (matched to plot_gradient_regime.py)
# ---------------------------------------------------------------------------

EDGE_GRAY = "#404040"
NEUTRAL   = "#e6e6e6"
RED       = "#c54a4a"
NODE_R    = 0.022

# Algorithm colours: green = race, red = inhibition (matched to the
# gradient case study's collective-aggregation and collective-integration
# colours respectively).
RACE_COLOR  = "#1abc9c"
INHIB_COLOR = "#e74c3c"
IND_COLOR   = "#888888"  # only shown if individual ever wins (shouldn't)
COLOR = {
    "race":       RACE_COLOR,
    "inhibition": INHIB_COLOR,
    "individual": IND_COLOR,
}
ALGO_LABEL = {
    "race":       "Race Dynamic",
    "inhibition": "Inhibition",
    "individual": "Individual",
}

# Region overlay alpha (matches gradient plot).
REGION_ALPHA       = 0.75
BOUNDARY_COLOR     = "#404040"
BOUNDARY_ALPHA     = 0.75
BOUNDARY_LINEWIDTH = 1.2


def label_panel(ax, label):
    """Place a bold panel label above the axes, aligned to the left edge."""
    ax.set_title(label, loc="left", fontsize=20, fontweight="bold")


# ---------------------------------------------------------------------------
# Top-row helpers (ecological cartoon)
# ---------------------------------------------------------------------------

def _setup_region_ax(ax):
    # Panel fills its gridspec cell (no aspect="equal" constraint), so it
    # matches the size of the regime panels below. Border is the default
    # axis spines; background is the default white.
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(EDGE_GRAY)
        s.set_linewidth(1.0)
    ax.set_facecolor("white")


def _add_marker(ax, center, label, marker_size=80, text_offset=(0.08, 0)):
    # Use scatter (display-coord size) rather than patches.Circle (data-coord
    # size) so markers stay circular regardless of the axis aspect ratio.
    ax.scatter([center[0]], [center[1]], s=marker_size,
               facecolor="black", edgecolor="black", linewidths=1.0, zorder=6)
    if label:
        ax.text(center[0] + text_offset[0], center[1] + text_offset[1], label,
                ha="left", va="center", fontsize=12, color="black", zorder=7)


def _draw_arrow(ax, p, q, lw=3.6, arrow_scale=30, color=RED,
                alpha=0.92, stop_radius=NODE_R):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    v = q - p
    L = np.linalg.norm(v)
    if L == 0:
        return
    q_stop = q - (stop_radius * (v / L))
    ax.annotate("", xy=q_stop, xytext=p,
                arrowprops=dict(arrowstyle="-|>", lw=lw,
                                mutation_scale=arrow_scale,
                                color=color, alpha=alpha,
                                shrinkA=0, shrinkB=0),
                zorder=5)


def draw_nest_cost_panel(ax, mode="low", title=None):
    _setup_region_ax(ax)
    origin = np.array((0.50, 0.10))
    site1  = np.array((0.22, 0.57))
    site2  = np.array((0.68, 0.86))
    _add_marker(ax, origin, label="")
    _add_marker(ax, site1, "Site 1")
    _add_marker(ax, site2, "Site 2")
    if mode == "low":
        _draw_arrow(ax, origin, site1, lw=2, arrow_scale=32)
        _draw_arrow(ax, site1,  site2, lw=2, arrow_scale=32)
    else:
        _draw_arrow(ax, origin, site2, lw=8, arrow_scale=38)
    if title:
        # In-panel title (e.g., "Low Moving Cost"). Placed top-centre so
        # it doesn't clash with the bold panel letter at the top-left.
        ax.text(0.5, 0.96, title, transform=ax.transAxes,
                ha="center", va="top", fontsize=12, fontweight="bold")


# ---------------------------------------------------------------------------
# Bottom-row plotters (regime + n_samples)
# ---------------------------------------------------------------------------

def draw_regime_panel(ax, c_m_vals, dq_vals, winner_grid):
    cmap = ListedColormap([COLOR[a] for a in ALGO_ORDER])
    # pcolormesh with shading="nearest" + log axes -> standard-units
    # rendering of the c_m and Delta_q axes.
    ax.pcolormesh(
        c_m_vals, dq_vals, winner_grid,
        cmap=cmap,
        vmin=-0.5, vmax=len(ALGO_ORDER) - 0.5,
        shading="nearest",
        alpha=REGION_ALPHA,
        rasterized=True,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(c_m_vals[0], c_m_vals[-1])
    ax.set_ylim(dq_vals[0], dq_vals[-1])
    ax.set_xlabel(r"Relocation Cost, $c_m$", fontsize=12)
    ax.set_ylabel(r"Quality Difference, $\Delta q$", fontsize=12)
    present = sorted(set(winner_grid.flatten().tolist()))
    handles = [
        Patch(facecolor=COLOR[a], edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label=ALGO_LABEL[a])
        for a in ALGO_ORDER if ALGO_TO_INT[a] in present
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=10)
    ax.tick_params(labelsize=11, direction="out", length=3)


def draw_nsamples_panel(ax, c_m_vals, dq_vals, winner_grid, ns_grid,
                        n_scouts=2):
    """Deliberation-time panel: linear discrete bins, one per timestep.

    Converts the stored n_samples (= n_scouts * deliberation_time) to
    timesteps, then quantises into integer-width bins so each shade
    corresponds to a clear "this many timesteps of deliberation" reading.
    """
    # n_samples = n_scouts * deliberation_time, so timesteps = ns / n_scouts.
    delib_grid = ns_grid / float(n_scouts)
    delib_for_plot = np.where(delib_grid > 0, delib_grid, np.nan)

    # Linear boundaries [1, 2, 3, 4, 5, 6, 7, 8] -> 7 bins of 1 timestep.
    # Cells with deliberation > 8 are clipped into the top bin.
    boundaries = np.arange(1, 9)
    n_levels = len(boundaries) - 1
    delib_clipped = np.clip(delib_for_plot, boundaries[0], boundaries[-1])
    norm = BoundaryNorm(boundaries, ncolors=n_levels)
    # Constrained greyscale range so the lightest bin isn't pure white and
    # the darkest isn't pure black -- both ends stay clearly distinct.
    gray_cmap = ListedColormap(plt.cm.Greys(np.linspace(0.15, 0.85, n_levels)))

    im = ax.pcolormesh(
        c_m_vals, dq_vals, delib_clipped,
        cmap=gray_cmap, norm=norm,
        shading="nearest",
        rasterized=True,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(c_m_vals[0], c_m_vals[-1])
    ax.set_ylim(dq_vals[0], dq_vals[-1])
    ax.set_xlabel(r"Relocation Cost, $c_m$", fontsize=12)
    ax.set_ylabel(r"Quality Difference, $\Delta q$", fontsize=12)
    cax = ax.inset_axes([1.025, 0.0, 0.035, 1.0])
    cbar = plt.colorbar(im, cax=cax, ticks=boundaries)
    cbar.set_ticklabels([str(int(b)) for b in boundaries])
    cbar.set_label("First Move Deliberation Timesteps", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    ax.tick_params(labelsize=11, direction="out", length=3)


# ---------------------------------------------------------------------------
# Combined figure
# ---------------------------------------------------------------------------

def plot_case_study_2(
    csv_path: str = "nest_choice_sweep_overnight.csv",
    save_path: str = "images/case_study_2.pdf",
    show: bool = True,
):
    df = load_sweep(csv_path)
    c_m_vals, dq_vals, winner_grid, _, ns_grid = make_grids(df)

    fig = plt.figure(figsize=(12.0, 10.0), constrained_layout=True)
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        height_ratios=[1.0, 1.0],
    )

    # Top panels (ecological cartoon).
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    draw_nest_cost_panel(ax_a, mode="low",  title="Low Moving Cost")
    draw_nest_cost_panel(ax_b, mode="high", title="High Moving Cost")

    # Bottom panels (regime sweep).
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    draw_regime_panel(ax_c, c_m_vals, dq_vals, winner_grid)
    draw_nsamples_panel(ax_d, c_m_vals, dq_vals, winner_grid, ns_grid)

    # Panel labels.
    label_panel(ax_a, "a")
    label_panel(ax_b, "b")
    label_panel(ax_c, "c")
    label_panel(ax_d, "d")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        fig.savefig(save_path.replace(".pdf", ".png"),
                    dpi=600, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "nest_choice_sweep_overnight_waypoint.csv"
    plot_case_study_2(csv_path=csv)
