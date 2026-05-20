"""Case-study-1 robustness figure.

3x3 small-multiples grid of regime panels showing how the optimal-strategy
diagram shifts when we change:
  Row 1: Group size N (10, 30, 100)
  Row 2: Group radius r_c (3, 10, 30)
  Row 3: Aggregation cost ratio c_agg / c_int (0.25, 0.5, 0.75)

All data is read from gradient_sweep_summary.csv; no new simulations needed.
Middle column is the baseline used in the main figure.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from plot_gradient_regime import (
    AGG_COLOR,
    LABEL_TO_INT,
    POOL_COLOR,
    SOLO_COLOR,
    load_variance_table,
)


# ---------------------------------------------------------------------------
# Style (matched to plot_case_study_1.py)
# ---------------------------------------------------------------------------

REGION_ALPHA       = 0.75
BOUNDARY_COLOR     = "#404040"

# Baseline parameters from the main figure.
BASELINE_N            = 30
BASELINE_RC           = 10.0
BASELINE_RI           = 1.0
BASELINE_C_AGG_FACTOR = 0.5     # c_agg = c_int * factor
BASELINE_C_SAMPLE     = 0.1


# ---------------------------------------------------------------------------
# Regime grid (variant of plot_gradient_regime.regime_grid_from_variance_table
# that takes a tunable c_agg / c_int ratio)
# ---------------------------------------------------------------------------

def compute_regime_grid(variance_table, c_sample, cint_csample_ratios,
                        c_agg_factor=0.5, n_samples_options=None):
    lambdas = np.sort(variance_table["lam"].unique())
    if n_samples_options is None:
        n_samples_options = np.sort(variance_table["n_samples"].unique())
    cint_csample_ratios = np.asarray(cint_csample_ratios, dtype=float)
    n_samples_options = np.asarray(n_samples_options, dtype=int)

    var_lookup = {}
    for _, row in variance_table.iterrows():
        var_lookup[(float(row["lam"]), int(row["n_samples"]))] = (
            float(row["var_solo"]),
            float(row["var_agg"]),
            float(row["var_int"]),
        )

    n_lam = len(lambdas)
    n_cost = len(cint_csample_ratios)
    strategy_grid = np.zeros((n_lam, n_cost), dtype=int)

    for i, lam in enumerate(lambdas):
        for j, ratio in enumerate(cint_csample_ratios):
            c_int = ratio * c_sample
            c_agg = c_int * c_agg_factor
            best_U = -np.inf
            best_strategy = "solo"
            for n in n_samples_options:
                key = (float(lam), int(n))
                if key not in var_lookup:
                    continue
                vs, va, vi = var_lookup[key]
                u_solo = -vs - n * c_sample
                u_agg  = -va - n * c_sample - c_agg
                u_int  = -vi - n * c_sample - c_int
                for strategy, U in (("solo", u_solo),
                                    ("agg",  u_agg),
                                    ("int",  u_int)):
                    if U > best_U:
                        best_U = U
                        best_strategy = strategy
            strategy_grid[i, j] = LABEL_TO_INT[best_strategy]

    return lambdas, cint_csample_ratios, strategy_grid


def draw_panel(ax, lambdas, ratios, strategy_grid, title, is_baseline=False):
    cmap = ListedColormap([SOLO_COLOR, AGG_COLOR, POOL_COLOR])
    ax.pcolormesh(
        lambdas, ratios, strategy_grid.T,
        cmap=cmap, vmin=-0.5, vmax=2.5,
        shading="nearest", alpha=REGION_ALPHA,
        rasterized=True,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lambdas[0], lambdas[-1])
    ax.set_ylim(ratios[0], ratios[-1])
    ax.set_box_aspect(1.0)
    ax.tick_params(labelsize=9, direction="out", length=3)

    full_title = title + ("  (baseline)" if is_baseline else "")
    ax.set_title(full_title, fontsize=10,
                 fontweight=("bold" if is_baseline else "normal"))


# ---------------------------------------------------------------------------
# Figure orchestrator
# ---------------------------------------------------------------------------

def plot_robustness(summary_csv: str = "gradient_sweep_summary.csv",
                    save_path: str = "images/case_study_1_robustness.pdf",
                    show: bool = True):
    cint_csample_ratios = np.logspace(0, 2.0, 301)

    # 3 rows x 3 columns. Each cell defined by (title, override-dict).
    # Missing override keys fall back to baseline values.
    variations = [
        ("Group size  $N$", [
            ("$N = 10$",  {"N": 10}),
            ("$N = 30$",  {"N": 30}),
            ("$N = 100$", {"N": 100}),
        ]),
        ("Collective radius  $r_c$", [
            ("$r_c = 3$",  {"Rc": 3.0}),
            ("$r_c = 10$", {"Rc": 10.0}),
            ("$r_c = 30$", {"Rc": 30.0}),
        ]),
        ("Aggregation cost", [
            (r"$c_{\mathrm{agg}}/c_{\mathrm{int}} = 0.25$",
                {"c_agg_factor": 0.25}),
            (r"$c_{\mathrm{agg}}/c_{\mathrm{int}} = 0.5$",
                {"c_agg_factor": 0.5}),
            (r"$c_{\mathrm{agg}}/c_{\mathrm{int}} = 0.75$",
                {"c_agg_factor": 0.75}),
        ]),
    ]
    # Baseline = middle column of each row.
    baseline_titles = {row_label: cols[1][0]
                       for row_label, cols in variations}

    fig, axes = plt.subplots(3, 3, figsize=(11.0, 12.0),
                             constrained_layout=True)

    # Cache var_tables by (N, Rc, Ri) to avoid re-loading.
    var_table_cache = {}

    for row, (row_label, cols) in enumerate(variations):
        for col, (col_title, override) in enumerate(cols):
            ax = axes[row, col]
            N_use  = override.get("N", BASELINE_N)
            Rc_use = override.get("Rc", BASELINE_RC)
            Ri_use = override.get("Ri", BASELINE_RI)
            c_agg_factor = override.get("c_agg_factor", BASELINE_C_AGG_FACTOR)

            key = (N_use, Rc_use, Ri_use)
            if key not in var_table_cache:
                var_table_cache[key] = load_variance_table(
                    summary_csv=summary_csv,
                    N=N_use, Rc=Rc_use, Ri=Ri_use,
                )
            var_table = var_table_cache[key]

            lambdas, ratios, strategy_grid = compute_regime_grid(
                var_table,
                c_sample=BASELINE_C_SAMPLE,
                cint_csample_ratios=cint_csample_ratios,
                c_agg_factor=c_agg_factor,
            )

            is_baseline = (col_title == baseline_titles[row_label])
            draw_panel(ax, lambdas, ratios, strategy_grid,
                       col_title, is_baseline=is_baseline)

            # Axis labels only on outer edges.
            if col == 0:
                ax.set_ylabel(
                    r"$c_{\mathrm{int}}/c_{\mathrm{sample}}$",
                    fontsize=10,
                )
            else:
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel(r"$\lambda$", fontsize=10)
            else:
                ax.tick_params(labelbottom=False)

        # Row label outside the left edge.
        axes[row, 0].annotate(
            row_label,
            xy=(-0.32, 0.5), xycoords="axes fraction",
            ha="center", va="center", rotation=90,
            fontsize=12, fontweight="bold",
        )

    # Shared legend at the bottom.
    handles = [
        Patch(facecolor=SOLO_COLOR, edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Individual Sampling"),
        Patch(facecolor=AGG_COLOR,  edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Collective Aggregation"),
        Patch(facecolor=POOL_COLOR, edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Collective Integration"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=11, frameon=True)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        fig.savefig(save_path.replace(".pdf", ".png"),
                    dpi=300, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    plot_robustness()
