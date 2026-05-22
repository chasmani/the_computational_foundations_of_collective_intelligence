"""Step 6: regime-diagram plot for the nest-choice case study.

Reads ``nest_choice_sweep_overnight_waypoint.csv`` (one row per (c_m, Delta_q) cell) and draws
a single-panel imshow of the winning algorithm.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch


DEFAULT_CSV = "nest_choice_sweep_overnight_waypoint.csv"

# Colour scheme: race = blue (flexible, low-cost moves; rock ants),
#                inhibition = red (high-cost, consensus-driven; honeybees),
#                individual = grey (kept for completeness, expected to never win).
COLOR = {
    "race":       "#4E79A7",
    "inhibition": "#E15759",
    "individual": "#888888",
}
ALGO_ORDER = ["race", "inhibition", "individual"]
ALGO_TO_INT = {a: i for i, a in enumerate(ALGO_ORDER)}


def load_sweep(csv_path: str = DEFAULT_CSV) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} not found. Run sweep_nest_choice.py first."
        )
    df = pd.read_csv(csv_path)
    return df


def make_grids(df: pd.DataFrame):
    """Return c_m_vals, dq_vals, and several (n_dq, n_cm) grids.

    Grids returned: winner, margin (U_race - U_inhibition),
    n_samples_winner (= N * deliberation time of the winning algorithm,
    clamped to >=1 timestep for inhibition).
    """
    required = {"winner", "U_race", "U_inhibition", "n_samples_winner"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"CSV is missing columns {sorted(missing)}. "
            "Re-run sweep_nest_choice.py to regenerate the sweep with the "
            "current code."
        )
    c_m_vals = np.sort(df["c_m"].unique())
    dq_vals  = np.sort(df["Delta_q"].unique())
    shape = (len(dq_vals), len(c_m_vals))
    winner_grid = np.full(shape, -1, dtype=int)
    margin_grid = np.full(shape, np.nan, dtype=float)
    ns_grid     = np.full(shape, np.nan, dtype=float)
    for _, row in df.iterrows():
        i_dq = int(np.argmin(np.abs(dq_vals - row["Delta_q"])))
        i_cm = int(np.argmin(np.abs(c_m_vals - row["c_m"])))
        winner_grid[i_dq, i_cm] = ALGO_TO_INT[row["winner"]]
        margin_grid[i_dq, i_cm] = row["U_race"] - row["U_inhibition"]
        ns_grid[i_dq, i_cm]     = row["n_samples_winner"]
    return c_m_vals, dq_vals, winner_grid, margin_grid, ns_grid


def label_panel(ax, label, x=-0.12, y=1.02):
    ax.text(x, y, label, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=18, fontweight="bold")


def plot_regime(
    csv_path: str = DEFAULT_CSV,
    save_path: str | None = "images/case_study_nest_choice.pdf",
    show: bool = True,
):
    df = load_sweep(csv_path)
    c_m_vals, dq_vals, winner_grid, _, ns_grid = make_grids(df)

    cmap_regime = ListedColormap([COLOR[a] for a in ALGO_ORDER])
    # Both axes log for unified visual grammar with dimensionless ratios.
    extent = (
        float(np.log10(c_m_vals[0])),  float(np.log10(c_m_vals[-1])),
        float(np.log10(dq_vals[0])),   float(np.log10(dq_vals[-1])),
    )

    fig = plt.figure(figsize=(12.5, 5.2), constrained_layout=True)
    gs  = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1.0, 1.0, 0.05])
    ax_reg = fig.add_subplot(gs[0, 0])
    ax_ns  = fig.add_subplot(gs[0, 1])
    ax_cb  = fig.add_subplot(gs[0, 2])

    # -- Panel (a): winner regime
    ax_reg.imshow(
        winner_grid,
        origin="lower", aspect="auto", extent=extent,
        cmap=cmap_regime,
        vmin=-0.5, vmax=len(ALGO_ORDER) - 0.5,
        interpolation="nearest",
    )
    ax_reg.set_xlabel(r"$\log_{10}\, (c_m / q_1)$  (relative move cost)")
    ax_reg.set_ylabel(r"$\log_{10}\, (\Delta q / q_1)$  (relative quality difference)")
    ax_reg.set_title("Optimal algorithm")
    present = sorted(set(winner_grid.flatten().tolist()))
    handles = [
        Patch(facecolor=COLOR[a], edgecolor="#404040", label=a.capitalize())
        for a in ALGO_ORDER if ALGO_TO_INT[a] in present
    ]
    ax_reg.legend(handles=handles, loc="upper right", frameon=True, fontsize=10)
    label_panel(ax_reg, "a")

    # -- Panel (b): number of samples used before first commitment.
    # n_samples = N * deliberation_time, where deliberation_time is
    # the mean time-to-first-move for race or max(1, T_decide) for
    # inhibition (1-timestep physical floor; the colony needs at least
    # one sampling cycle even when the DDM closes faster analytically).
    ns_for_plot = np.where(ns_grid > 0, ns_grid, np.nan)
    finite = ns_for_plot[np.isfinite(ns_for_plot)]
    vmin = float(finite.min()) if finite.size else 1.0
    vmax = float(finite.max()) if finite.size else 1000.0
    use_log = (vmax / max(vmin, 1e-6)) > 5
    norm = LogNorm(vmin=vmin, vmax=vmax) if use_log else None
    im_ns = ax_ns.imshow(
        ns_for_plot,
        origin="lower", aspect="auto", extent=extent,
        cmap="viridis", norm=norm,
        interpolation="nearest",
    )
    # Overlay the regime boundary so the reader can match panel (a).
    cm_centres = np.log10(c_m_vals)
    dq_centres = np.log10(dq_vals)
    ax_ns.contour(
        cm_centres, dq_centres, winner_grid.astype(float),
        levels=[ALGO_TO_INT["race"] + 0.5],
        colors="k", linewidths=1.2,
    )
    ax_ns.set_xlabel(r"$\log_{10}\, (c_m / q_1)$  (relative move cost)")
    ax_ns.set_title("Information used before first choice")
    label_panel(ax_ns, "b")

    cbar = fig.colorbar(im_ns, cax=ax_cb)
    cbar.set_label("Samples before first commitment", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        csv = sys.argv[1]
        # Save next to the CSV using its base name.
        base = os.path.splitext(os.path.basename(csv))[0]
        out  = f"images/{base}.pdf"
        plot_regime(csv_path=csv, save_path=out)
    else:
        plot_regime()
