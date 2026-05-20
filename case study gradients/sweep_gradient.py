"""
Parameter sweep for the gradient-sensing case study.

Loops over the Cartesian product of (N, Rc, Ri, lam, n_samples, seed) arrays
and appends per-trial estimates to a CSV. Each row is one trial: the three
2D estimate vectors (Solo, Aggregation, Integration) plus the parameters
that produced them.

If the CSV file already exists, rows for parameter combinations already
present are skipped (so the sweep is resumable — stop it, restart, it
picks up where it left off).

CSV schema (one row per trial):
    N, Rc, Ri, lam, n_samples, noise_std, meas_std, seed,
    solo_gx, solo_gy, agg_gx, agg_gy, int_gx, int_gy
"""

import csv
import itertools
import os
from pathlib import Path

import numpy as np

from simulate_gradient import simulate_one_trial


CSV_COLUMNS = [
    "N", "Rc", "Ri", "lam", "n_samples",
    "noise_std", "meas_std", "seed",
    "solo_gx", "solo_gy",
    "agg_gx",  "agg_gy",
    "int_gx",  "int_gy",
]


def _load_existing_keys(csv_path):
    """Return the set of (N, Rc, Ri, lam, n_samples, noise_std, meas_std, seed)
    tuples already present in csv_path. Used for skip_existing resumability."""
    if not os.path.exists(csv_path):
        return set()
    keys = set()
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                keys.add((
                    int(row["N"]),
                    float(row["Rc"]),
                    float(row["Ri"]),
                    float(row["lam"]),
                    int(row["n_samples"]),
                    float(row["noise_std"]),
                    float(row["meas_std"]),
                    int(row["seed"]),
                ))
            except (KeyError, ValueError):
                continue
    return keys


def parameter_sweep(
    csv_path,
    N_list,
    Rc_list,
    Ri_list,
    lam_list,
    n_samples_list,
    seed_list,
    noise_std=3.0,
    meas_std=1.0,
    true_g=(0.0, 1.0),
    skip_existing=True,
    verbose=True,
    progress_every=20,
):
    """Run a Cartesian-product MC sweep and append rows to csv_path.

    Each row is one trial = one (N, Rc, Ri, lam, n_samples, seed) combination.
    If csv_path exists and skip_existing=True, combinations already present
    are not re-run.

    Iteration order: outer-most is N (and Rc, Ri), then lam, n_samples, seed
    innermost. This means partial sweeps leave you with complete seeds at
    early parameter points rather than one seed across all points.
    """
    csv_path = Path(csv_path)
    file_exists = csv_path.exists()
    existing_keys = _load_existing_keys(csv_path) if skip_existing else set()

    combos = list(itertools.product(
        N_list, Rc_list, Ri_list, lam_list, n_samples_list, seed_list,
    ))
    total = len(combos)

    n_written = 0
    n_skipped = 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(CSV_COLUMNS)

        for idx, (N, Rc, Ri, lam, n_samples, seed) in enumerate(combos):
            key = (
                int(N), float(Rc), float(Ri), float(lam),
                int(n_samples), float(noise_std), float(meas_std), int(seed),
            )
            if key in existing_keys:
                n_skipped += 1
                continue

            result = simulate_one_trial(
                Rc=Rc, N=int(N), Ri=Ri, lam=lam, n_samples=int(n_samples),
                noise_std=noise_std, meas_std=meas_std,
                true_g=true_g, seed=int(seed),
            )

            writer.writerow([
                int(N), float(Rc), float(Ri), float(lam), int(n_samples),
                float(noise_std), float(meas_std), int(seed),
                float(result["solo"][0]), float(result["solo"][1]),
                float(result["agg"][0]),  float(result["agg"][1]),
                float(result["int"][0]),  float(result["int"][1]),
            ])
            f.flush()
            n_written += 1

            if verbose and n_written % progress_every == 0:
                print(f"[{idx+1}/{total}] written: N={N} Rc={Rc} lam={lam:.3g} "
                      f"n={n_samples} seed={seed}   (wrote {n_written}, skipped {n_skipped})")

    if verbose:
        print(f"Sweep complete. CSV at {csv_path}.  Wrote {n_written} new rows; "
              f"skipped {n_skipped} already-present rows.")


if __name__ == "__main__":
    # Example sweep — edit arrays here to taste.
    N_list         = [100] # 10, 30, 100
    Rc_list        = [3.0, 10.0, 30] # 5, 20
    Ri_list        = [1.0]
    lam_list       = np.logspace(-1.0, 2, 1001).tolist()
    n_samples_list = [1,2,3, 4, 5, 6, 7, 8, 9, 10]
    seed_list      = list(range(1, 200))  # 100 trials

    parameter_sweep(    
        csv_path="gradient_sweep_.csv",
        N_list=N_list,
        Rc_list=Rc_list,
        Ri_list=Ri_list,
        lam_list=lam_list,
        n_samples_list=n_samples_list,
        seed_list=seed_list,
        noise_std=3.0,
        meas_std=1.0,
        skip_existing=True,
    )
