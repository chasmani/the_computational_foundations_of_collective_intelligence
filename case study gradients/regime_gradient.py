"""
Fast-prototyping plot script for the gradient case study regime figure.

Uses the pre-computed summary CSV (gradient_sweep_summary.csv) for quick
iteration — no field-panel generation, no raw-sweep streaming. Just the two
regime panels:

  Left:  Optimal strategy across (lambda, c_int/c_sample).
  Right: Optimal n_samples across the same axes, with strategy region
         boundaries overlaid as contour lines.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# ==================== Style ====================
# Colours match comparative_rra_schematic.py:
#   blue  -> individual / solo sampling
#   green -> collective aggregation
#   red   -> collective integration
SOLO_COLOR = "#3498db"
AGG_COLOR  = "#1abc9c"
POOL_COLOR = "#e74c3c"


LABEL_TO_INT = {"solo": 0, "agg": 1, "int": 2}


# ==================== Load summarised results ====================
def load_variance_table(summary_csv, N, Rc, Ri):
    """Load the (N, Rc, Ri) slice from the pre-computed summary CSV."""
    if not os.path.exists(summary_csv):
        raise FileNotFoundError(
            f"Summary CSV '{summary_csv}' not found. Generate it with "
            f"summarise_gradient_sweep.py from the raw sweep CSV."
        )
    df = pd.read_csv(summary_csv)
    slice_df = df[(df["N"] == N) & (df["Rc"] == Rc) & (df["Ri"] == Ri)].copy()
    if len(slice_df) == 0:
        raise ValueError(
            f"Summary CSV '{summary_csv}' has no rows for "
            f"(N={N}, Rc={Rc}, Ri={Ri}). Available: "
            f"N={sorted(df['N'].unique())}, "
            f"Rc={sorted(df['Rc'].unique())}, "
            f"Ri={sorted(df['Ri'].unique())}."
        )
    print(f"Loaded slice (N={N}, Rc={Rc}, Ri={Ri}) from '{summary_csv}' "
          f"({len(slice_df)} cells).")
    return slice_df


# ==================== Compute regime grids ====================
def regime_grid_from_variance_table(
    variance_table,
    c_sample=0.1,
    cint_csample_ratios=None,
    n_samples_options=None,
):
    """For each (lambda, c_int/c_sample) cell, find the (strategy, n_samples)
    pair that maximises utility = -var - n*c_sample - c_strategy.
    c_int = ratio * c_sample;  c_agg = c_int / 2.
    """
    lambdas = np.sort(variance_table["lam"].unique())
    if n_samples_options is None:
        n_samples_options = np.sort(variance_table["n_samples"].unique())
    if cint_csample_ratios is None:
        cint_csample_ratios = np.logspace(0, 2.0, 60)

    n_samples_options = np.asarray(n_samples_options, dtype=int)
    cint_csample_ratios = np.asarray(cint_csample_ratios, dtype=float)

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
    n_grid        = np.zeros((n_lam, n_cost), dtype=int)

    for i, lam in enumerate(lambdas):
        for j, ratio in enumerate(cint_csample_ratios):
            c_int = ratio * c_sample
            c_agg = c_int / 2.0
            best_U = -np.inf
            best_strategy = "solo"
            best_n = int(n_samples_options[0])
            for n in n_samples_options:
                n = int(n)
                key = (float(lam), n)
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
                        best_n = n
            strategy_grid[i, j] = LABEL_TO_INT[best_strategy]
            n_grid[i, j]        = best_n

    return lambdas, cint_csample_ratios, strategy_grid, n_grid


# ==================== Plotting ====================
def label_panel(ax, label):
    """Place a bold panel label above the axes, aligned to the left edge."""
    ax.set_title(label, loc="left", fontsize=20, fontweight="bold")


def make_regime_figure(
    summary_csv="gradient_sweep_summary.csv",
    Ri=1.0,
    Rc=10.0,
    N=30,
    c_sample=0.1,
    cint_csample_ratios=None,
    n_samples_options=None,
    region_alpha=0.75,
    boundary_color="#404040",
    boundary_alpha=0.75,
    boundary_linewidth=1.2,
):
    """Two-panel regime figure: strategy (left) and n_samples (right),
    with strategy region boundaries overlaid as contour lines on both panels.
    """
    if cint_csample_ratios is None:
        cint_csample_ratios = np.logspace(0, 2.0, 1001)

    var_table = load_variance_table(
        summary_csv=summary_csv, N=N, Rc=Rc, Ri=Ri,
    )
    lambdas, ratios, strategy_grid, n_grid = regime_grid_from_variance_table(
        var_table,
        c_sample=c_sample,
        cint_csample_ratios=cint_csample_ratios,
        n_samples_options=n_samples_options,
    )

    extent_lr = (
        np.log10(lambdas[0]), np.log10(lambdas[-1]),
        np.log10(ratios[0]),  np.log10(ratios[-1]),
    )

    fig, (ax_strat, ax_n) = plt.subplots(
        1, 2, figsize=(11, 4.5), constrained_layout=True,
    )

    # ---- Left panel: Optimal strategy ----
    cmap_strat = ListedColormap([SOLO_COLOR, AGG_COLOR, POOL_COLOR])
    ax_strat.imshow(
        strategy_grid.T,
        origin="lower", aspect="auto",
        extent=extent_lr, cmap=cmap_strat, vmin=-0.5, vmax=2.5,
        interpolation="nearest",
        alpha=region_alpha,
    )
    ax_strat.set_xlabel(r"Environmental Noise Scale, $\log_{10} \lambda$", fontsize=12)
    ax_strat.set_ylabel(r"Cost of Coordination, $\log_{10}(c_{\mathrm{int}} / c_{\mathrm{sample}})$", fontsize=12)
    handles = [
        Patch(facecolor=SOLO_COLOR, label="Individual Sampling", alpha=region_alpha),
        Patch(facecolor=AGG_COLOR,  label="Collective Aggregation", alpha=region_alpha),
        Patch(facecolor=POOL_COLOR, label="Collective Integration", alpha=region_alpha),
    ]
    ax_strat.legend(handles=handles, loc="upper right", frameon=True, fontsize=10)
    ax_strat.tick_params(labelsize=11, direction="out", length=3)

    # ---- Right panel: Optimal n_samples (discrete, monochrome) ----
    n_min = int(n_grid.min())
    n_max = int(n_grid.max())
    n_levels = n_max - n_min + 1
    boundaries = np.arange(n_min - 0.5, n_max + 1.5, 1.0)
    norm_n = BoundaryNorm(boundaries, n_levels)
    # Constrained greyscale range so the boundary contours (#404040) stay
    # visible across the colorbar — avoids both extremes (pure white / black).
    gray_colors = plt.cm.Greys(np.linspace(0.15, 0.75, n_levels))
    cmap_n = ListedColormap(gray_colors)
    im_n = ax_n.imshow(
        n_grid.T,
        origin="lower", aspect="auto",
        extent=extent_lr, cmap=cmap_n, norm=norm_n,
        interpolation="nearest",
    )
    ax_n.set_xlabel(r"Environmental Noise Scale, $\log_{10} \lambda$", fontsize=12)
    ax_n.set_ylabel(r"Cost of Coordination, $\log_{10}(c_{\mathrm{int}} / c_{\mathrm{sample}})$", fontsize=12)
    cbar = fig.colorbar(im_n, ax=ax_n, ticks=np.arange(n_min, n_max + 1))
    cbar.set_label(r"$n_{\mathrm{samples}}^*$", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    ax_n.tick_params(labelsize=11, direction="out", length=3)

    # ---- Strategy region boundaries overlaid on both panels ----
    # strategy_grid has integer values {0=solo, 1=agg, 2=int}. Contours at
    # half-integer levels [0.5, 1.5] trace the boundaries between regions.
    log_lam   = np.log10(lambdas)
    log_ratio = np.log10(ratios)
    LAM, RAT  = np.meshgrid(log_lam, log_ratio)  # shape (n_cost, n_lam)
    # strategy_grid is (n_lam, n_cost); transpose to match meshgrid layout.
    for ax in (ax_strat, ax_n):
        ax.contour(
            LAM, RAT, strategy_grid.T,
            levels=[0.5, 1.5],
            colors=boundary_color,
            alpha=boundary_alpha,
            linewidths=boundary_linewidth,
        )

    # ---- Panel labels ----
    label_panel(ax_strat, "a")
    label_panel(ax_n,     "b")

    return fig


# ==================== Run ====================
if __name__ == "__main__":
    fig = make_regime_figure(
        summary_csv="gradient_sweep_summary.csv",
        Ri=1.0,
        Rc=10.0,
        N=30,
        c_sample=0.1,
        cint_csample_ratios=np.logspace(0, 2.0, 1001),
    )
    os.makedirs("images", exist_ok=True)
    plt.savefig("images/gradient_regime.pdf", dpi=600)
    plt.show()
