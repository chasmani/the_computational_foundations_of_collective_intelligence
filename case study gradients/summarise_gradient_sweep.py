"""
Stream the large per-trial sweep CSV produced by sweep_gradient.py and write a
small per-cell summary CSV.

For each (N, Rc, Ri, lam, n_samples, noise_std, meas_std) cell we record, for
each strategy (solo, agg, int):
    var_*  -- mean squared angular error  (used by the regime diagram)
    mae_*  -- mean absolute angular error  (the error-vs-lambda curve)
    se_*   -- standard error of the mean absolute angular error
              (= sample_std(|error|) / sqrt(n); used for the curve's CI band)

Recording mae_* and se_* lets plot_gradient_main.py draw the error curve and its
confidence band straight from this summary, with no second pass over the raw
sweep.

Input CSV schema (one row per trial):
    N, Rc, Ri, lam, n_samples, noise_std, meas_std, seed,
    solo_gx, solo_gy, agg_gx, agg_gy, int_gx, int_gy

Output CSV schema (one row per cell):
    N, Rc, Ri, lam, n_samples, noise_std, meas_std,
    var_solo, var_agg, var_int,
    mae_solo, mae_agg, mae_int,
    se_solo,  se_agg,  se_int,
    n_trials

The input is processed in chunks to avoid loading the whole file into memory.
A dict accumulator keeps running sums of absolute errors, squared errors, and
trial counts per cell; at the end we divide to get the per-cell statistics.
The accumulate/finalise steps are exposed as functions so a resumable driver
can reuse exactly the same maths.
"""

import time
import numpy as np
import pandas as pd


GROUP_KEYS = ["N", "Rc", "Ri", "lam", "n_samples", "noise_std", "meas_std"]
STRATEGIES = ("solo", "agg", "int")


def angular_error_vec(gx, gy, true_g=(0.0, 1.0)):
    """Signed angular error (radians) between estimates and true_g, wrapped to
    [-pi, pi]. Zero-magnitude estimates return pi/2 (chance-level magnitude).

    This matches _angular_error in plot_gradient_main.py exactly, so the
    statistics derived here reproduce the figure's curve.
    """
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    a0 = np.arctan2(true_g[1], true_g[0])
    a1 = np.arctan2(gy, gx)
    d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    zero_mask = (gx == 0) & (gy == 0)
    return np.where(zero_mask, np.pi / 2, d)


def accumulate_chunk(chunk, acc, true_g=(0.0, 1.0)):
    """Fold one chunk of per-trial rows into the running accumulator ``acc``.

    acc maps cell_key -> {abs_solo, sq_solo, ..., count} of running sums.
    """
    chunk = chunk.copy()
    for s in STRATEGIES:
        err = angular_error_vec(chunk[f"{s}_gx"].values,
                                chunk[f"{s}_gy"].values, true_g)
        chunk[f"abs_{s}"] = np.abs(err)
        chunk[f"sq_{s}"]  = err ** 2

    abs_aggs = {f"abs_{s}": (f"abs_{s}", "sum") for s in STRATEGIES}
    sq_aggs  = {f"sq_{s}":  (f"sq_{s}",  "sum") for s in STRATEGIES}
    grouped = chunk.groupby(GROUP_KEYS).agg(
        **abs_aggs, **sq_aggs, count=("seed", "count"),
    )

    for key, row in grouped.iterrows():
        if key in acc:
            a = acc[key]
            for s in STRATEGIES:
                a[f"abs_{s}"] += row[f"abs_{s}"]
                a[f"sq_{s}"]  += row[f"sq_{s}"]
            a["count"] += row["count"]
        else:
            acc[key] = {
                **{f"abs_{s}": row[f"abs_{s}"] for s in STRATEGIES},
                **{f"sq_{s}":  row[f"sq_{s}"]  for s in STRATEGIES},
                "count": row["count"],
            }
    return acc


def finalise(acc, output_csv, verbose=True):
    """Turn the accumulator into per-cell statistics and write the summary CSV."""
    rows = []
    for key, sums in acc.items():
        count = sums["count"]
        row = dict(zip(GROUP_KEYS, key))
        for s in STRATEGIES:
            sum_abs = sums[f"abs_{s}"]
            sum_sq  = sums[f"sq_{s}"]
            mean_abs = sum_abs / count if count > 0 else np.nan
            mean_sq  = sum_sq  / count if count > 0 else np.nan
            # Sample variance of |error| (ddof=1), then standard error of mean.
            if count > 1:
                sample_var = (sum_sq - sum_abs ** 2 / count) / (count - 1)
                sample_var = max(sample_var, 0.0)  # guard tiny negative fp
                se = np.sqrt(sample_var / count)
            else:
                se = np.nan
            row[f"var_{s}"] = mean_sq
            row[f"mae_{s}"] = mean_abs
            row[f"se_{s}"]  = se
        row["n_trials"] = int(count)
        rows.append(row)

    out_cols = (
        GROUP_KEYS
        + [f"var_{s}" for s in STRATEGIES]
        + [f"mae_{s}" for s in STRATEGIES]
        + [f"se_{s}"  for s in STRATEGIES]
        + ["n_trials"]
    )
    out_df = pd.DataFrame(rows)[out_cols]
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
    return out_df


def aggregate_csv(
    input_csv,
    output_csv,
    chunksize=1_000_000,
    true_g=(0.0, 1.0),
    verbose=True,
):
    """Stream input_csv in chunks, accumulate per-cell sums, write summary."""
    acc = {}
    n_rows = 0
    t0 = time.time()
    n_chunks = 0

    for chunk in pd.read_csv(input_csv, chunksize=chunksize):
        n_chunks += 1
        n_rows += len(chunk)
        accumulate_chunk(chunk, acc, true_g)
        if verbose:
            dt = time.time() - t0
            print(f"  chunk {n_chunks}: {n_rows:,} rows total, "
                  f"{len(acc):,} cells, {dt:.1f}s elapsed")

    if verbose:
        print(f"Streaming complete: {n_rows:,} rows in {time.time()-t0:.1f}s")
        print(f"Unique cells: {len(acc):,}")

    return finalise(acc, output_csv, verbose=verbose)


if __name__ == "__main__":
    input_csv  = "gradient_sweep_.csv"
    output_csv = "gradient_sweep_summary.csv"

    aggregate_csv(
        input_csv=input_csv,
        output_csv=output_csv,
        chunksize=1_000_000,
    )
