"""Robustness sweeps for Case Study 2.

Runs 7 coarse (c_m, Delta_q) sweeps -- one baseline plus six one-parameter
variations -- to probe how the regime diagram shifts under changes in
colony size N, observation noise sigma, and reference quality q_1.

Each variation writes its own CSV under ``robustness_data/``. Re-running
the script skips cells already in the existing CSVs (cell-level resume).

Coarser than ``sweep_nest_choice.py`` (51x51 grid, 500 race trials per
optimisation evaluation, ~5-10 min per variation versus ~hours).

Run::

    python sweep_nest_choice_robustness.py

to generate everything.
"""

from __future__ import annotations

import hashlib
import os
import time
from itertools import product

import numpy as np
import pandas as pd

from simulate_nest_choice import (
    NestChoiceConfig,
    optimise_a_inhibition_scalar,
    optimise_k_individual,
    optimise_theta_race_scalar,
)


# ---------------------------------------------------------------------------
# Coarse sweep settings (much smaller than sweep_nest_choice.py)
# ---------------------------------------------------------------------------

N_CM           = 101
N_DQ           = 101
C_M_RANGE      = np.geomspace(1.0, 100.0, N_CM)
DELTA_Q_RANGE  = np.geomspace(0.1, 10.0, N_DQ)
N_TRIALS       = 1000

RACE_BOUNDS    = (0.01, 10.0)
RACE_XATOL     = 0.02
RACE_MAX_MOVES = 2
INHIB_BOUNDS   = (1e-3, 30.0)
INHIB_XATOL    = 1e-4

# Baseline matching sweep_nest_choice.py.
BASELINE_CFG_KWARGS = dict(h=100, N=2, sigma=3.0, q1=1.0, c_sample=0.0)

OUT_DIR = "robustness_data"
CHECKPOINT_EVERY = 100   # rows written between disk flushes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cell_seed(c_m: float, dq: float, base: int = 0) -> int:
    """Deterministic per-cell seed, mirroring sweep_nest_choice.cell_seed."""
    key = f"{c_m:.10g}|{dq:.10g}|{base}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def _cell_key(c_m: float, dq: float) -> str:
    return f"{c_m:.10g}|{dq:.10g}"


def _winner_and_delib(U_ind, U_inhib, U_race, k_star, T_decide_inhib,
                      tfm_race, cfg):
    utilities = {"individual": U_ind, "inhibition": U_inhib, "race": U_race}
    winner = max(utilities, key=utilities.get)
    if winner == "race":
        delib = (float(tfm_race) if np.isfinite(tfm_race)
                 else float(cfg.h))
    elif winner == "inhibition":
        delib = max(1.0, float(T_decide_inhib))
    else:
        delib = float(2 * int(k_star))
    return winner, delib


# ---------------------------------------------------------------------------
# Single variation
# ---------------------------------------------------------------------------

def run_one_variation(label: str, cfg_overrides: dict, csv_path: str,
                      verbose: bool = True) -> pd.DataFrame:
    """Run a single (c_m, Delta_q) sweep at a configuration variation.

    cfg_overrides: dict of ``NestChoiceConfig`` keyword overrides
                   (e.g. ``{"N": 4}``); unspecified keys fall back to
                   BASELINE_CFG_KWARGS.
    """
    cfg_kwargs = {**BASELINE_CFG_KWARGS, **cfg_overrides}
    cfg = NestChoiceConfig(**cfg_kwargs)

    # Resume support: load existing CSV if present.
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        done_keys = {_cell_key(r["c_m"], r["Delta_q"])
                     for _, r in existing.iterrows()}
        records = existing.to_dict("records")
    else:
        existing = pd.DataFrame()
        done_keys = set()
        records = []

    todo = [(cm, dq) for cm, dq in product(C_M_RANGE, DELTA_Q_RANGE)
            if _cell_key(cm, dq) not in done_keys]
    if not todo:
        if verbose:
            print(f"  [{label}] already complete ({len(done_keys)} cells).")
        return pd.DataFrame(records)

    total = len(C_M_RANGE) * len(DELTA_Q_RANGE)
    t_start = time.time()
    n_done = 0

    for cm, dq in todo:
        k_star, U_ind = optimise_k_individual(dq, cm, cfg)
        a_star, U_inhib, T_decide = optimise_a_inhibition_scalar(
            dq, cm, cfg, bounds=INHIB_BOUNDS, xatol=INHIB_XATOL,
        )
        seed = _cell_seed(cm, dq)
        theta_star, U_race, tfm_race = optimise_theta_race_scalar(
            dq, cm, cfg,
            n_trials=N_TRIALS,
            seed=seed,
            bounds=RACE_BOUNDS,
            xatol=RACE_XATOL,
            max_moves=RACE_MAX_MOVES,
        )
        winner, delib = _winner_and_delib(
            U_ind, U_inhib, U_race, k_star, T_decide, tfm_race, cfg,
        )

        records.append({
            "c_m":            float(cm),
            "Delta_q":        float(dq),
            "U_individual":   float(U_ind),
            "U_inhibition":   float(U_inhib),
            "U_race":         float(U_race),
            "k_star":         int(k_star),
            "a_star":         float(a_star),
            "theta_star":     float(theta_star),
            "T_decide_inhib": float(T_decide),
            "tfm_race":       float(tfm_race),
            "deliberation_time_winner": delib,
            "n_samples_winner":          float(cfg.N) * delib,
            "winner":         winner,
            # Cfg traceability columns (constant within file).
            "cfg_N":     cfg.N,
            "cfg_sigma": cfg.sigma,
            "cfg_q1":    cfg.q1,
            "cfg_h":     cfg.h,
        })
        n_done += 1

        if n_done % CHECKPOINT_EVERY == 0:
            pd.DataFrame(records).to_csv(csv_path, index=False)

        if verbose and (n_done == 1 or n_done % 200 == 0
                        or n_done == len(todo)):
            elapsed = time.time() - t_start
            eta = elapsed / n_done * (len(todo) - n_done)
            print(f"  [{label}] {n_done}/{len(todo)} cells "
                  f"({n_done + len(done_keys)}/{total} total)  "
                  f"elapsed={elapsed/60:.1f}min  eta={eta/60:.1f}min")

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    if verbose:
        print(f"  [{label}] wrote {len(df)} cells -> {csv_path} "
              f"in {(time.time() - t_start)/60:.1f}min.")
    return df


# ---------------------------------------------------------------------------
# Variations: 7 sweeps (baseline + 6 one-parameter shifts)
# ---------------------------------------------------------------------------

# Baseline (N=2, sigma=3, q1=1) is the middle column of every row in the
# robustness figure; we run it once and reuse the CSV everywhere.
VARIATIONS = [
    ("baseline", {}),
    ("N_4",      {"N": 4}),
    ("N_8",      {"N": 8}),
    ("sigma_1",  {"sigma": 1.0}),
    ("sigma_10", {"sigma": 10.0}),
    ("q1_0.5",   {"q1": 0.5}),
    ("q1_2",     {"q1": 2.0}),
]


def run_all_robustness_sweeps(out_dir: str = OUT_DIR,
                              verbose: bool = True) -> None:
    """One-call entry point: runs all 7 variations to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    t_total = time.time()
    for i, (label, overrides) in enumerate(VARIATIONS):
        csv_path = os.path.join(
            out_dir, f"nest_choice_robustness_{label}.csv",
        )
        if verbose:
            print(f"\n=== Variation {i + 1}/{len(VARIATIONS)}: {label} "
                  f"(overrides={overrides}) ===")
        run_one_variation(label, overrides, csv_path, verbose=verbose)

    if verbose:
        elapsed_h = (time.time() - t_total) / 3600
        print(f"\nAll {len(VARIATIONS)} variations complete in "
              f"{elapsed_h:.2f} h. CSVs in {out_dir}/.")


if __name__ == "__main__":
    run_all_robustness_sweeps()
