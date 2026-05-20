"""Full case-study-1 figure: angular-error diagnostic (top) + regime sweep (bottom).

  (a) Mean angular error vs environmental noise scale lambda for the three
      strategies (individual, collective aggregation, collective integration)
      at n_samples = 1. Provides an intuitive read on each algorithm's
      intrinsic accuracy before any cost trade-offs are applied.
  (b) Regime diagram: optimal strategy at each (lambda, c_int / c_sample).
  (c) Information used: optimal n_samples for the winning strategy.

Formatted to match ``case_study_2/plot_case_study_2.py``. Regime panels
reuse the logic from ``plot_gradient_regime.py``.
"""

from __future__ import annotations

import hashlib
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


# On-disk cache for raw-CSV slices. Avoids re-streaming the 66M-row sweep
# every time the figure is rebuilt.
CACHE_DIR = ".cache_case_study_1"

from plot_gradient_regime import (
    AGG_COLOR,
    LABEL_TO_INT,
    POOL_COLOR,
    SOLO_COLOR,
    load_variance_table,
    regime_grid_from_variance_table,
)
from case_study_gradient import generate_field_frame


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

def _angular_error(gx, gy, true_g=(0.0, 1.0)):
    """Signed angular error (radians) between estimate (gx, gy) and true_g,
    wrapped to [-pi, pi]. Vectorised over arrays."""
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    a0 = np.arctan2(true_g[1], true_g[0])
    a1 = np.arctan2(gy, gx)
    d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    # Zero-estimate trials get pi/2 (chance-level magnitude).
    zero_mask = (gx == 0) & (gy == 0)
    d = np.where(zero_mask, np.pi / 2, d)
    return d


def _slice_cache_path(raw_csv, N, Rc, Ri, n_samples):
    """Return a deterministic cache path for the requested raw-CSV slice.

    The cache key includes the raw CSV's absolute path AND its mtime+size,
    so a regenerated/appended raw CSV invalidates old caches automatically.
    """
    abs_path = os.path.abspath(raw_csv)
    try:
        st = os.stat(abs_path)
        fingerprint = f"{abs_path}|{st.st_mtime_ns}|{st.st_size}"
    except FileNotFoundError:
        fingerprint = abs_path
    key = (
        f"{fingerprint}|N={N}|Rc={Rc}|Ri={Ri}|n_samples={n_samples}"
    )
    digest = hashlib.md5(key.encode()).hexdigest()[:12]
    fname = f"slice_N{N}_Rc{Rc}_Ri{Ri}_ns{n_samples}_{digest}.pkl"
    return os.path.join(CACHE_DIR, fname)


def _load_raw_slice(raw_csv, N, Rc, Ri, n_samples, chunksize=2_000_000,
                    use_cache=True):
    """Stream the raw per-trial CSV and return only the rows matching the
    requested (N, Rc, Ri, n_samples) slice. Returns a DataFrame.

    A parquet cache (under CACHE_DIR) is keyed by raw-CSV fingerprint and
    slice parameters, so repeat calls are instant. The cache invalidates
    automatically when raw_csv's mtime or size changes.
    """
    cache_path = _slice_cache_path(raw_csv, N, Rc, Ri, n_samples)
    if use_cache and os.path.exists(cache_path):
        try:
            df = pd.read_pickle(cache_path)
            print(f"  cache hit -> {cache_path}")
            return df
        except Exception as e:
            print(f"  cache read failed ({e}); falling back to CSV stream.")

    print(f"  streaming raw CSV slice (N={N}, Rc={Rc}, Ri={Ri}, "
          f"n_samples={n_samples}) -- one-time cost.")
    pieces = []
    for chunk in pd.read_csv(raw_csv, chunksize=chunksize):
        mask = (
            (chunk["N"] == N)
            & (chunk["Rc"] == Rc)
            & (chunk["Ri"] == Ri)
            & (chunk["n_samples"] == n_samples)
        )
        if mask.any():
            pieces.append(chunk.loc[mask].copy())
    if not pieces:
        raise ValueError(
            f"No rows in raw CSV for "
            f"(N={N}, Rc={Rc}, Ri={Ri}, n_samples={n_samples})."
        )
    df = pd.concat(pieces, ignore_index=True)
    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        try:
            df.to_pickle(cache_path)
            print(f"  cached slice -> {cache_path}")
        except Exception as e:
            print(f"  cache write failed ({e}); continuing without cache.")
    return df


def _aggregate_angular_error(slice_df):
    """Per-lam mean |angular error| + standard error, for each strategy.

    Returns dict: strategy -> (lam_array, mean_array, se_array).
    """
    # Compute per-trial absolute angular errors.
    slice_df = slice_df.copy()
    for prefix in ("solo", "agg", "int"):
        slice_df[f"abs_err_{prefix}"] = np.abs(
            _angular_error(slice_df[f"{prefix}_gx"], slice_df[f"{prefix}_gy"])
        )

    grouped = slice_df.groupby("lam")
    lams = np.array(sorted(slice_df["lam"].unique()))
    out = {}
    for prefix in ("solo", "agg", "int"):
        col = f"abs_err_{prefix}"
        mean = grouped[col].mean().reindex(lams).to_numpy()
        std  = grouped[col].std(ddof=1).reindex(lams).to_numpy()
        n    = grouped[col].count().reindex(lams).to_numpy()
        se   = std / np.sqrt(n)
        out[prefix] = (lams, mean, se)
    return out


def draw_error_curve(ax, raw_csv, N, Rc, Ri, n_samples=4,
                     ci_z=1.96, smooth_window=15):
    """Mean |angular error| vs lambda for each strategy, with CI bands.

    Loads per-trial estimates from the raw sweep CSV (not the summary),
    computes per-trial angular errors directly, aggregates per lambda,
    and shows mean +/- ci_z*SE as a shaded band. A light rolling mean
    (in log-lambda order) is applied to the central curve to suppress
    the per-cell MC jitter while keeping the band raw.
    """
    raw = _load_raw_slice(raw_csv, N=N, Rc=Rc, Ri=Ri, n_samples=n_samples)
    agg = _aggregate_angular_error(raw)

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

    Matches the styling of case_study_gradient.py: viridis colormap with
    white contour overlay (alpha 0.28) for the topographic-map look.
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

def plot_case_study_1(
    summary_csv: str = "gradient_sweep_summary.csv",
    raw_csv: str = "gradient_sweep_.csv",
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
        ax_curve, raw_csv=raw_csv,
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
    plot_case_study_1()
