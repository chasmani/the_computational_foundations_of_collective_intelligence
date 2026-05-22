"""Full case-study-1 figure: angular-error diagnostic (top) + regime sweep (bottom).

  (a) Mean angular error vs environmental noise scale lambda for the three
      strategies (individual, collective aggregation, collective integration)
      at n_samples = 1. Provides an intuitive read on each algorithm's
      intrinsic accuracy before any cost trade-offs are applied.
  (b) Regime diagram: optimal strategy at each (lambda, c_int / c_sample).
  (c) Information used: optimal n_samples for the winning strategy.

Formatted to match ``case_study_2/plot_case_study_2.py``. Regime panels
reuse the logic from ``regime_gradient.py``.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from regime_gradient import (
    AGG_COLOR,
    POOL_COLOR,
    SOLO_COLOR,
    load_variance_table,
    regime_grid_from_variance_table,
)
from simulate_gradient import SpatiotemporalField


def generate_field_frame(
    noise_std,
    scale_space,
    seed=0,
    grid_res=120,
    extent=(0, 20, 0, 20),
    true_g=(0.0, 1.0, 0.0),
    t=0.0,
    scale_time=2.0,
    detrend="affine",
):
    """Sample the Gaussian random field on a regular grid for thumbnails.

    Uses the single SpatiotemporalField from simulate_gradient. The figure
    calls this with detrend=None so the thumbnails show the same field the
    simulations use; detrend="affine" is available for a cleaner-looking map.
    """
    field = SpatiotemporalField(true_gradient=list(true_g),
                                noise_std=noise_std,
                                scale_space=scale_space,
                                scale_time=scale_time,
                                seed=seed,
                                detrend=detrend)
    x_vals = np.linspace(extent[0], extent[1], grid_res)
    y_vals = np.linspace(extent[2], extent[3], grid_res)
    xx, yy = np.meshgrid(x_vals, y_vals)
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    T_query = np.full((len(coords), 1), t)
    vals = field.sample(coords, T_query).reshape(grid_res, grid_res)
    return vals


# ---------------------------------------------------------------------------
# Style (matched to case_study_2/plot_case_study_2.py)
# ---------------------------------------------------------------------------

EDGE_GRAY          = "#404040"
REGION_ALPHA       = 0.75
BOUNDARY_COLOR     = "#404040"
BOUNDARY_ALPHA     = 0.75
BOUNDARY_LINEWIDTH = 1.2


def label_panel(ax, label):
    """Place a bold panel label above the axes, aligned to the left edge."""
    ax.set_title(label, loc="left", fontsize=20, fontweight="bold")


# ---------------------------------------------------------------------------
# Top-row panel: angular error vs lambda
# ---------------------------------------------------------------------------

def _load_error_curve_table(summary_csv, N, Rc, Ri, n_samples):
    """Per-lambda mean |angular error| and its standard error, per strategy.

    Reads the (N, Rc, Ri, n_samples) slice of the summary CSV and returns
    dict: strategy -> (lam_array, mae_array, se_array). The mae_* and se_*
    columns are produced by summarise_gradient_sweep.py.
    """
    df = pd.read_csv(summary_csv)
    missing = [c for c in ("mae_solo", "se_solo") if c not in df.columns]
    if missing:
        raise KeyError(
            f"Summary CSV '{summary_csv}' is missing columns {missing}. "
            f"Regenerate it with summarise_gradient_sweep.py."
        )
    sl = df[
        (df["N"] == N) & (df["Rc"] == Rc)
        & (df["Ri"] == Ri) & (df["n_samples"] == n_samples)
    ].sort_values("lam")
    if sl.empty:
        raise ValueError(
            f"Summary CSV '{summary_csv}' has no rows for "
            f"(N={N}, Rc={Rc}, Ri={Ri}, n_samples={n_samples})."
        )
    lams = sl["lam"].to_numpy()
    out = {}
    for prefix in ("solo", "agg", "int"):
        out[prefix] = (lams,
                       sl[f"mae_{prefix}"].to_numpy(),
                       sl[f"se_{prefix}"].to_numpy())
    return out


def draw_error_curve(ax, summary_csv, N, Rc, Ri, n_samples=4,
                     ci_z=1.96, smooth_window=15):
    """Mean |angular error| vs lambda for each strategy, with CI bands.

    Reads per-cell mean |angular error| (mae_*) and its standard error (se_*)
    straight from the summary CSV produced by summarise_gradient_sweep.py -- no pass
    over the raw per-trial sweep. A light rolling mean (in log-lambda order) is
    applied to the central curve to suppress per-cell MC jitter while leaving
    the band at its raw width.
    """
    agg = _load_error_curve_table(summary_csv, N=N, Rc=Rc, Ri=Ri,
                                  n_samples=n_samples)

    spec = (
        ("solo", SOLO_COLOR, "Individual Sampling"),
        ("agg",  AGG_COLOR,  "Collective Aggregation"),
        ("int",  POOL_COLOR, "Collective Integration"),
    )

    for prefix, color, label in spec:
        lams, mean, se = agg[prefix]
        # Light rolling smoothing on the central curve (in lam-sorted order).
        if smooth_window and smooth_window > 1:
            s = pd.Series(mean).rolling(
                window=smooth_window, center=True, min_periods=1,
            ).mean().to_numpy()
        else:
            s = mean
        lo = mean - ci_z * se
        hi = mean + ci_z * se
        ax.fill_between(lams, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.semilogx(lams, s, color=color, lw=2.2, label=label)

    # Reference scales: individual sampling radius (r_i) and colony radius (r_c).
    for x_ref, lab in ((Ri, fr"$r_i = {Ri:g}$"),
                       (Rc, fr"$r_c = {Rc:g}$")):
        ax.axvline(x_ref, color=EDGE_GRAY, linestyle=":", linewidth=1.2,
                   alpha=0.85, zorder=1)
        # Annotation near the top of the panel; transform mixes data-x with
        # axes-fraction-y so it tracks the line regardless of y-limits.
        trans = ax.get_xaxis_transform()
        ax.text(x_ref, 0.96, " " + lab, transform=trans,
                ha="left", va="top", fontsize=10, color=EDGE_GRAY)

    ax.set_xlabel(r"Environmental Noise Scale, $\lambda$", fontsize=12)
    ax.set_ylabel(r"Mean $|\mathrm{angular\ error}|$ (radians)", fontsize=12)
    ax.set_ylim(0, 1.6)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.tick_params(labelsize=11, direction="out", length=3)
    ax.grid(True, which="both", alpha=0.2)


# ---------------------------------------------------------------------------
# Bottom-row panels: regime + n_samples
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Field-strip panel (top row): pedagogical thumbnails at major-tick lambdas
# ---------------------------------------------------------------------------

def draw_field_thumbnail(ax, lam, noise_std=3.3333333, seed=0,
                         extent=(0.0, 10.0, 0.0, 10.0), grid_res=120,
                         contour_levels=7, scalebar_len=1.0,
                         scalebar_label=r"$r_i = 1$"):
    """Render one Gaussian-random-field thumbnail at correlation length lam.

    Uses a viridis colormap with a white contour overlay (alpha 0.28) for
    the topographic-map look.
    Adds a small white scale bar (default length r_i = 1) at the bottom
    of the panel so the spatial scale is unambiguous.
    """
    frame = generate_field_frame(
        noise_std=noise_std, scale_space=lam, seed=seed,
        extent=extent, grid_res=grid_res,
        scale_time=1e9,  # static field
        true_g=(0.0, 1.0, 0.0),
        # No affine detrend: keep the random linear component so the
        # thumbnails show what the swarm actually sees (matches the
        # simulator, which uses detrend=None).
        detrend=None,
    )
    ax.imshow(frame, origin="lower", extent=extent, cmap="viridis",
              interpolation="bilinear")
    ax.contour(frame, levels=contour_levels, colors="white", alpha=0.28,
               origin="lower", extent=extent, linewidths=1.0)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(EDGE_GRAY)
        s.set_linewidth(0.8)
    ax.set_title(rf"$\lambda = {lam:g}$", fontsize=10, pad=3)

    # Scale bar in bottom-left, ~0.6 units in from each edge.
    if scalebar_len:
        x0 = extent[0] + 0.6
        y0 = extent[2] + 0.6
        ax.plot([x0, x0 + scalebar_len], [y0, y0],
                color="white", lw=2.5, solid_capstyle="butt")
        ax.text(x0 + scalebar_len / 2.0, y0 + 0.35, scalebar_label,
                color="white", ha="center", va="bottom", fontsize=8)


def _heatmap_log_axes(ax, xlabel, ylabel):
    """Standard styling shared by regime + n_samples panels."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=11, direction="out", length=3)


def draw_regime_panel(ax, strategy_grid, lambdas, ratios):
    cmap_strat = ListedColormap([SOLO_COLOR, AGG_COLOR, POOL_COLOR])
    # pcolormesh with shading="nearest" places the colour cell at each
    # (x, y) data point; log axes then render exactly as native units.
    ax.pcolormesh(
        lambdas, ratios, strategy_grid.T,
        cmap=cmap_strat, vmin=-0.5, vmax=2.5,
        shading="nearest", alpha=REGION_ALPHA,
        rasterized=True,
    )
    _heatmap_log_axes(
        ax,
        xlabel=r"Environmental Noise Scale, $\lambda$",
        ylabel=r"Cost of Coordination, $c_{\mathrm{int}} / c_s$",
    )
    ax.set_xlim(lambdas[0], lambdas[-1])
    ax.set_ylim(ratios[0], ratios[-1])
    ax.set_box_aspect(1.0)

    handles = [
        Patch(facecolor=SOLO_COLOR, edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Individual Sampling"),
        Patch(facecolor=AGG_COLOR,  edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Collective Aggregation"),
        Patch(facecolor=POOL_COLOR, edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label="Collective Integration"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=10)


def draw_nsamples_panel(ax, n_grid, strategy_grid, lambdas, ratios):
    n_min = int(n_grid.min())
    n_max = int(n_grid.max())
    n_levels = n_max - n_min + 1
    boundaries = np.arange(n_min - 0.5, n_max + 1.5, 1.0)
    norm_n = BoundaryNorm(boundaries, n_levels)
    gray_colors = plt.cm.Greys(np.linspace(0.15, 0.75, n_levels))
    cmap_n = ListedColormap(gray_colors)

    im_n = ax.pcolormesh(
        lambdas, ratios, n_grid.T,
        cmap=cmap_n, norm=norm_n,
        shading="nearest",
        rasterized=True,
    )
    _heatmap_log_axes(
        ax,
        xlabel=r"Environmental Noise Scale, $\lambda$",
        ylabel=r"Cost of Coordination, $c_{\mathrm{int}} / c_s$",
    )
    ax.set_xlim(lambdas[0], lambdas[-1])
    ax.set_ylim(ratios[0], ratios[-1])
    ax.set_box_aspect(1.0)

    cax = ax.inset_axes([1.025, 0.0, 0.035, 1.0])
    cbar = plt.colorbar(im_n, cax=cax, ticks=np.arange(n_min, n_max + 1))
    cbar.set_label(r"$n_s^*$", fontsize=12)
    cbar.ax.tick_params(labelsize=11)

    # Strategy boundaries overlaid; contour works in native data coords on
    # log axes.
    LAM, RAT = np.meshgrid(lambdas, ratios)
    ax.contour(
        LAM, RAT, strategy_grid.T,
        levels=[0.5, 1.5],
        colors=BOUNDARY_COLOR,
        alpha=BOUNDARY_ALPHA,
        linewidths=BOUNDARY_LINEWIDTH,
    )


# ---------------------------------------------------------------------------
# Combined figure
# ---------------------------------------------------------------------------

def plot_gradient_main(
    summary_csv: str = "gradient_sweep_summary.csv",
    save_path: str = "images/case_study_1.pdf",
    Ri: float = 1.0,
    Rc: float = 10.0,
    N: int = 30,
    c_sample: float = 0.1,
    error_curve_n_samples: int = 4,
    error_curve_smooth_window: int = 15,
    cint_csample_ratios=None,
    field_lams=(0.1, 1.0, 10.0, 100.0),
    field_noise_std: float = 3.3333333,
    field_seed: int = 3,
    show: bool = True,
):
    if cint_csample_ratios is None:
        cint_csample_ratios = np.logspace(0, 2.0, 1001)

    # ---- Load + compute regime grids ----
    var_table = load_variance_table(
        summary_csv=summary_csv, N=N, Rc=Rc, Ri=Ri,
    )
    lambdas, ratios, strategy_grid, n_grid = regime_grid_from_variance_table(
        var_table,
        c_sample=c_sample,
        cint_csample_ratios=cint_csample_ratios,
    )

    # ---- Figure layout: 3 rows x 4 cols ----
    fig = plt.figure(figsize=(12.0, 12.5), constrained_layout=True)
    gs = fig.add_gridspec(
        nrows=3, ncols=4,
        height_ratios=[0.55, 1.0, 1.6],
    )

    # Top row: 4 field thumbnails (panel a as a strip).
    field_axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for ax_t, lam in zip(field_axes, field_lams):
        draw_field_thumbnail(ax_t, lam=lam,
                             noise_std=field_noise_std, seed=field_seed)

    # Middle row: error curve spans all 4 cols.
    ax_curve = fig.add_subplot(gs[1, :])
    draw_error_curve(
        ax_curve, summary_csv=summary_csv,
        N=N, Rc=Rc, Ri=Ri, n_samples=error_curve_n_samples,
        smooth_window=error_curve_smooth_window,
    )

    # Bottom row: regime + n_samples, each spans 2 cols.
    ax_reg = fig.add_subplot(gs[2, 0:2])
    ax_n   = fig.add_subplot(gs[2, 2:4])
    draw_regime_panel(ax_reg, strategy_grid, lambdas, ratios)
    draw_nsamples_panel(ax_n, n_grid, strategy_grid, lambdas, ratios)

    label_panel(field_axes[0], "a")
    label_panel(ax_curve,      "b")
    label_panel(ax_reg,        "c")
    label_panel(ax_n,          "d")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        # dpi only affects rasterized portions of the PDF (i.e. the
        # pcolormesh heatmaps); axes/labels/contours remain vector.
        fig.savefig(save_path, bbox_inches="tight", dpi=600)
        fig.savefig(save_path.replace(".pdf", ".png"),
                    dpi=600, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    plot_gradient_main()
