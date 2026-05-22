"""Case-study-2 robustness figure.

3x3 small-multiples grid of regime panels showing how the optimal
algorithm regime shifts when we vary:
  Row 1: Colony size N         (2, 4, 8)
  Row 2: Observation noise sigma (1, 3, 10)
  Row 3: Reference quality q_1   (0.5, 1, 2)

Reads the seven CSVs in ``robustness_data/`` produced by
``sweep_nest_choice_robustness.py``. The baseline CSV is reused in the
appropriate column of each row.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from regime_nest_choice import (
    ALGO_ORDER,
    ALGO_TO_INT,
    load_sweep,
    make_grids,
)
from plot_nest_choice_main import COLOR, ALGO_LABEL


# Style.
REGION_ALPHA   = 0.75
BOUNDARY_COLOR = "#404040"


def _load_winner_grid(csv_path):
    df = load_sweep(csv_path)
    c_m_vals, dq_vals, winner_grid, _, _ = make_grids(df)
    return c_m_vals, dq_vals, winner_grid


def draw_panel(ax, c_m_vals, dq_vals, winner_grid, title, is_baseline=False):
    cmap = ListedColormap([COLOR[a] for a in ALGO_ORDER])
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
    ax.set_box_aspect(1.0)
    ax.tick_params(labelsize=9, direction="out", length=3)

    full_title = title + ("  (baseline)" if is_baseline else "")
    ax.set_title(full_title, fontsize=10,
                 fontweight=("bold" if is_baseline else "normal"))


def plot_robustness(data_dir: str = "robustness_data",
                    save_path: str = "images/case_study_2_robustness.pdf",
                    show: bool = True):
    # Map each (row, col) to a CSV label and a column title. Baseline CSV
    # is reused in every row's baseline column.
    BASELINE = "baseline"
    variations = [
        ("Colony size  $N$", [
            ("$N = 2$",  BASELINE),
            ("$N = 4$",  "N_4"),
            ("$N = 8$",  "N_8"),
        ]),
        (r"Observation noise  $\sigma$", [
            (r"$\sigma = 1$",  "sigma_1"),
            (r"$\sigma = 3$",  BASELINE),
            (r"$\sigma = 10$", "sigma_10"),
        ]),
        (r"Reference quality  $q_1$", [
            (r"$q_1 = 0.5$", "q1_0.5"),
            (r"$q_1 = 1$",   BASELINE),
            (r"$q_1 = 2$",   "q1_2"),
        ]),
    ]

    # Load each CSV once.
    cache = {}
    def get(label):
        if label not in cache:
            csv_path = os.path.join(
                data_dir, f"nest_choice_robustness_{label}.csv",
            )
            cache[label] = _load_winner_grid(csv_path)
        return cache[label]

    fig, axes = plt.subplots(3, 3, figsize=(11.0, 12.0),
                             constrained_layout=True)

    for row, (row_label, cols) in enumerate(variations):
        for col, (col_title, label) in enumerate(cols):
            c_m_vals, dq_vals, winner_grid = get(label)
            ax = axes[row, col]
            draw_panel(
                ax, c_m_vals, dq_vals, winner_grid,
                title=col_title, is_baseline=(label == BASELINE),
            )
            if col == 0:
                ax.set_ylabel(r"$\Delta q$", fontsize=10)
            else:
                ax.tick_params(labelleft=False)
            if row == 2:
                ax.set_xlabel(r"$c_m$", fontsize=10)
            else:
                ax.tick_params(labelbottom=False)

        axes[row, 0].annotate(
            row_label,
            xy=(-0.32, 0.5), xycoords="axes fraction",
            ha="center", va="center", rotation=90,
            fontsize=12, fontweight="bold",
        )

    # Shared legend at the bottom (only algorithms that appear).
    present = set()
    for label in {l for _, cols in variations for _, l in cols}:
        _, _, w = get(label)
        present.update(int(v) for v in np.unique(w))
    handles = [
        Patch(facecolor=COLOR[a], edgecolor=BOUNDARY_COLOR,
              alpha=REGION_ALPHA, label=ALGO_LABEL[a])
        for a in ALGO_ORDER if ALGO_TO_INT[a] in present
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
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
