"""
Stream the large per-trial sweep CSV produced by sweep_gradient.py,
compute mean(angle_error^2) per (N, Rc, Ri, lam, n_samples, noise_std, meas_std)
cell, and write a small summary CSV.

Input CSV schema (one row per trial):
    N, Rc, Ri, lam, n_samples, noise_std, meas_std, seed,
    solo_gx, solo_gy, agg_gx, agg_gy, int_gx, int_gy

Output CSV schema (one row per cell):
    N, Rc, Ri, lam, n_samples, noise_std, meas_std,
    var_solo, var_agg, var_int, n_trials

The input is processed in chunks to avoid loading the whole file into memory.
A dict accumulator keeps running sums of squared angular errors and trial
counts per cell; at the end we divide to get the means.
"""

import time
import numpy as np
import pandas as pd


GROUP_KEYS = ["N", "Rc", "Ri", "lam", "n_samples", "noise_std", "meas_std"]


def signed_angle_error_vec(gx, gy, true_g=(0.0, 1.0)):
    """Vectorised signed angle error (radians) between estimates and true_g.

    Zero-magnitude estimates return pi (worst-case wrap).
    """
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    out = np.full_like(gx, np.pi)
    nonzero = mag > 0
    if nonzero.any():
        a0 = np.arctan2(true_g[1], true_g[0])
        a1 = np.arctan2(gy[nonzero], gx[nonzero])
        out[nonzero] = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    return out


def aggregate_csv(
    input_csv,
    output_csv,
    chunksize=1_000_000,
    true_g=(0.0, 1.0),
    verbose=True,
):
    """Stream input_csv in chunks, accumulate per-cell sums-of-squares, write summary."""
    # Accumulator: cell_key -> [sum_sq_solo, sum_sq_agg, sum_sq_int, count]
    acc = {}
    n_rows = 0
    t0 = time.time()
    n_chunks = 0

    for chunk in pd.read_csv(input_csv, chunksize=chunksize):
        n_chunks += 1
        n_rows += len(chunk)

        # Compute squared angular errors row-wise
        chunk = chunk.copy()
        chunk["sq_solo"] = signed_angle_error_vec(chunk["solo_gx"].values,
                                                  chunk["solo_gy"].values,
                                                  true_g) ** 2
        chunk["sq_agg"]  = signed_angle_error_vec(chunk["agg_gx"].values,
                                                  chunk["agg_gy"].values,
                                                  true_g) ** 2
        chunk["sq_int"]  = signed_angle_error_vec(chunk["int_gx"].values,
                                                  chunk["int_gy"].values,
                                                  true_g) ** 2

        # Aggregate within the chunk first (much faster than per-row dict updates)
        grouped = chunk.groupby(GROUP_KEYS).agg(
            sum_sq_solo=("sq_solo", "sum"),
            sum_sq_agg =("sq_agg",  "sum"),
            sum_sq_int =("sq_int",  "sum"),
            count      =("seed",    "count"),
        )

        # Merge chunk-aggregated values into the global accumulator
        for key, row in grouped.iterrows():
            if key in acc:
                a = acc[key]
                a[0] += row["sum_sq_solo"]
                a[1] += row["sum_sq_agg"]
                a[2] += row["sum_sq_int"]
                a[3] += row["count"]
            else:
                acc[key] = [
                    row["sum_sq_solo"],
                    row["sum_sq_agg"],
                    row["sum_sq_int"],
                    row["count"],
                ]

        if verbose:
            dt = time.time() - t0
            print(f"  chunk {n_chunks}: {n_rows:,} rows total, "
                  f"{len(acc):,} cells, {dt:.1f}s elapsed")

    if verbose:
        print(f"Streaming complete: {n_rows:,} rows in {time.time()-t0:.1f}s")
        print(f"Unique cells: {len(acc):,}")

    # Build output DataFrame
    rows = []
    for key, (sum_s, sum_a, sum_i, count) in acc.items():
        row = dict(zip(GROUP_KEYS, key))
        row["var_solo"] = sum_s / count if count > 0 else np.nan
        row["var_agg"]  = sum_a / count if count > 0 else np.nan
        row["var_int"]  = sum_i / count if count > 0 else np.nan
        row["n_trials"] = int(count)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(GROUP_KEYS).reset_index(drop=True)
    out_df.to_csv(output_csv, index=False)

    if verbose:
        print(f"Wrote {output_csv}: {len(out_df):,} rows")
        print(f"  unique N: {sorted(out_df['N'].unique())}")
        print(f"  unique Rc: {sorted(out_df['Rc'].unique())}")
        print(f"  unique Ri: {sorted(out_df['Ri'].unique())}")
        print(f"  lambda range: {out_df['lam'].min():.3g} to {out_df['lam'].max():.3g}")
        print(f"  unique n_samples: {sorted(out_df['n_samples'].unique())}")
        print(f"  trials per cell: median {int(out_df['n_trials'].median())}, "
              f"min {int(out_df['n_trials'].min())}, max {int(out_df['n_trials'].max())}")


if __name__ == "__main__":
    input_csv  = "gradient_sweep_.csv"
    output_csv = "gradient_sweep_summary.csv"

    aggregate_csv(
        input_csv=input_csv,
        output_csv=output_csv,
        chunksize=1_000_000,
    )
