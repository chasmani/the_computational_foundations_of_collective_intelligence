"""High-resolution overnight sweep over (c_m, Delta_q).

Differences from sweep_nest_choice.py:
  - 200x200 grid (40,000 cells; ~13x denser than the quick sweep).
  - Race's theta optimised via scipy.optimize.minimize_scalar with CRN,
    which converges in ~10-15 evaluations versus 25 for a grid scan.
  - Writes a separate CSV so the quick CSV is preserved for fast iteration.

Estimated runtime on a current laptop: 4-6 hours. Tunable via the constants
at the top of the file.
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
# Sweep configuration
# ---------------------------------------------------------------------------

CFG = NestChoiceConfig(h=100, N=2, sigma=3.0, q1=1.0, c_sample=0.0)

N_CM = 1001
N_DQ = 1001
# c_m: log-spaced in [0.5, 100]. Trimmed to the range where the meaningful
# race-vs-inhibition tradeoff lives.
C_M_RANGE     = np.geomspace(1, 100.0, N_CM)
# Delta_q: log-spaced in [0.1, 10]. Lower bound chosen to exclude the
# very-low-Delta_q region where neither algorithm has informative samples
# (and where inhibition's lack of an 'abstain' option would otherwise create
# a small artificial race-wins corner).
DELTA_Q_RANGE = np.geomspace(10 ** -1, 10 ** 1, N_DQ)

# Race optimisation - single-pass scipy at a per-cell seed.
# Per-cell seeds (rather than one seed for the whole sweep) decorrelate
# Monte Carlo noise across cells, eliminating the horizontal-finger
# artifacts that result from shared noise patterns along the Delta_q axis.
# CRN within a cell (across theta evaluations) is preserved because scipy
# re-seeds from the same per-cell seed at every theta call.
RACE_BOUNDS         = (0.01, 10.0)
RACE_XATOL          = 0.02
N_TRIALS_PER_BATCH  = 1000
N_BATCHES_TARGET    = 1
RACE_SEED_BASE      = 0             # base for per-cell seed derivation
# Cap on race switches per trial. 2 = max one correction after first commit;
# None = unbounded (race may oscillate freely).
RACE_MAX_MOVES      = 2

# Inhibition's analytical optimisation (closed form, scipy bounded).
INHIB_BOUNDS = (1e-3, 30.0)
INHIB_XATOL  = 1e-4

DEFAULT_CSV = "nest_choice_sweep_overnight.csv"
CHECKPOINT_EVERY = 500       # rows updated per save; smaller = more durable, more io


def cell_key(c_m: float, dq: float) -> str:
    """Stable string key for a (c_m, Delta_q) cell.

    geomspace is deterministic in its formula, so the same parameter value
    produced by different grid sizes serialises to the same string. This lets
    a finer grid (e.g. 1001x1001) pick up cells already computed by a coarser
    overlapping grid (e.g. 501x501) without re-running them.
    """
    return f"{c_m:.10g}|{dq:.10g}"


def cell_seed(c_m: float, dq: float, batch_idx: int, base: int = 0) -> int:
    """Deterministic per-cell RNG seed.

    Different cells get independent noise (eliminating correlated-noise
    'finger' artifacts across the grid), while within a cell scipy can
    still reuse the same seed across theta evaluations to make the
    optimisation objective deterministic in theta (CRN within cell).
    """
    key = f"{c_m:.10g}|{dq:.10g}|{batch_idx}|{base}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def _recompute_winner_fields(r: dict) -> None:
    """Re-derive winner / deliberation_time / n_samples for record r in place."""
    utilities = {
        "individual": r["U_individual"],
        "inhibition": r["U_inhibition"],
        "race":       r["U_race"],
    }
    winner = max(utilities, key=utilities.get)
    if winner == "race":
        delib = (float(r["tfm_race"])
                 if np.isfinite(r["tfm_race"]) else float(CFG.h))
    elif winner == "inhibition":
        delib = max(1.0, float(r["T_decide_inhib"]))
    else:
        delib = float(2 * int(r["k_star"]))
    r["winner"] = winner
    r["deliberation_time_winner"] = delib
    r["n_samples_winner"] = float(CFG.N) * delib


def sweep(csv_path: str = DEFAULT_CSV, verbose: bool = True) -> pd.DataFrame:
    """Outer loop over batches, inner over cells.

    Each batch is one complete sweep over the grid at one fresh seed. After
    each batch, every cell has one more sample averaged in. The CSV is
    checkpointed every CHECKPOINT_EVERY cell updates within a batch and
    fully saved at the end of each batch.

    Resume: an existing CSV's ``n_batches`` per row tells us how many batches
    have been incorporated for that cell. We skip cells that already have
    >= batch_idx + 1 batches.
    """
    # ---- Load existing records (if any) into a dict keyed by cell ----
    records: dict[str, dict] = {}
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        for _, row in existing.iterrows():
            r = row.to_dict()
            if "n_batches" not in r or pd.isna(r["n_batches"]):
                r["n_batches"] = 1
            else:
                r["n_batches"] = int(r["n_batches"])
            records[cell_key(r["c_m"], r["Delta_q"])] = r
        print(f"Resuming from {csv_path}: {len(records)} cells already on disk.")

    total_cells = len(C_M_RANGE) * len(DELTA_Q_RANGE)
    t_start = time.time()

    def save_records():
        df = pd.DataFrame(list(records.values()))
        # Stable column order for human readability.
        cols = ["c_m", "Delta_q",
                "U_individual", "U_inhibition", "U_race",
                "k_star", "a_star", "theta_star",
                "T_decide_inhib", "tfm_race",
                "deliberation_time_winner", "n_samples_winner",
                "winner", "n_batches"]
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
        df.to_csv(csv_path, index=False)
        return df

    for batch_idx in range(N_BATCHES_TARGET):
        # Cells still missing this batch.
        cells_to_do = [(cm, dq) for cm, dq in product(C_M_RANGE, DELTA_Q_RANGE)
                       if records.get(cell_key(cm, dq), {}).get("n_batches", 0) <= batch_idx]
        if not cells_to_do:
            print(f"Batch {batch_idx + 1}/{N_BATCHES_TARGET} already complete; skipping.")
            continue
        print(f"\n=== Batch {batch_idx + 1}/{N_BATCHES_TARGET}  "
              f"(per-cell seeds from base={RACE_SEED_BASE})  "
              f"{len(cells_to_do)} cells to compute ===")

        n_in_batch = 0
        t_batch_start = time.time()

        for cm, dq in cells_to_do:
            key = cell_key(cm, dq)
            r = records.get(key)

            # Analytical pieces (deterministic; cell-level, recompute first
            # batch only).
            if r is None:
                k_star, U_ind = optimise_k_individual(dq, cm, CFG)
                a_star, U_inhib, T_decide_inhib = optimise_a_inhibition_scalar(
                    dq, cm, CFG, bounds=INHIB_BOUNDS, xatol=INHIB_XATOL,
                )

            # Race: scalar opt with a per-cell seed so noise is independent
            # across cells; scipy re-seeds from the same value at every
            # theta call within this cell (CRN within cell).
            seed = cell_seed(cm, dq, batch_idx, base=RACE_SEED_BASE)
            theta_star_new, U_race_new, tfm_new = optimise_theta_race_scalar(
                dq, cm, CFG,
                n_trials=N_TRIALS_PER_BATCH,
                seed=seed,
                bounds=RACE_BOUNDS,
                xatol=RACE_XATOL,
                max_moves=RACE_MAX_MOVES,
            )

            if r is None:
                r = {
                    "c_m": float(cm),
                    "Delta_q": float(dq),
                    "U_individual": float(U_ind),
                    "U_inhibition": float(U_inhib),
                    "U_race": float(U_race_new),
                    "k_star": int(k_star),
                    "a_star": float(a_star),
                    "theta_star": float(theta_star_new),
                    "T_decide_inhib": float(T_decide_inhib),
                    "tfm_race": float(tfm_new),
                    "n_batches": 1,
                }
            else:
                n_old = int(r["n_batches"])
                # Running mean for U_race.
                r["U_race"] = (r["U_race"] * n_old + U_race_new) / (n_old + 1)
                # Running mean for tfm_race, ignoring NaN entries.
                old_tfm = r.get("tfm_race", np.nan)
                old_finite = np.isfinite(old_tfm)
                new_finite = np.isfinite(tfm_new)
                if old_finite and new_finite:
                    r["tfm_race"] = (old_tfm * n_old + tfm_new) / (n_old + 1)
                elif new_finite:
                    r["tfm_race"] = float(tfm_new)
                # If new is NaN, keep old.
                r["theta_star"] = float(theta_star_new)  # latest batch's theta
                r["n_batches"] = n_old + 1

            _recompute_winner_fields(r)
            records[key] = r

            n_in_batch += 1

            if n_in_batch % CHECKPOINT_EVERY == 0:
                save_records()

            if verbose and (n_in_batch == 1 or n_in_batch % 200 == 0
                            or n_in_batch == len(cells_to_do)):
                elapsed_batch = time.time() - t_batch_start
                eta_batch = (elapsed_batch / n_in_batch
                             * (len(cells_to_do) - n_in_batch))
                elapsed_total = time.time() - t_start
                # Total ETA: this batch's ETA + remaining batches' time.
                batches_left_after = N_BATCHES_TARGET - batch_idx - 1
                eta_total = eta_batch + batches_left_after * (
                    elapsed_batch / n_in_batch * len(cells_to_do))
                print(f"  seed={seed}  pass {batch_idx+1}/{N_BATCHES_TARGET}  "
                      f"[{n_in_batch:>6}/{len(cells_to_do)}]  "
                      f"c_m={cm:8.3g}  Dq={dq:8.3g}  "
                      f"batch_eta={eta_batch/60:5.1f}min  "
                      f"total_eta={eta_total/3600:5.2f}h")

        save_records()
        print(f"Batch {batch_idx + 1}/{N_BATCHES_TARGET} complete.")

    df = save_records()
    if verbose:
        elapsed_h = (time.time() - t_start) / 3600
        print()
        print(f"Wrote {len(df)} cells to {csv_path} in {elapsed_h:.2f} h.")
        print(f"Effective trials per cell: {N_BATCHES_TARGET * N_TRIALS_PER_BATCH}")
        print()
        print("Winner counts:")
        print(df["winner"].value_counts().to_string())
    return df


if __name__ == "__main__":
    sweep()
