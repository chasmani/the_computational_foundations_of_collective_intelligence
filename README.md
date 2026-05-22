# The Computational Foundations of Collective Intelligence

Code for the simulations and figures in Pilgrim et al., *The Computational Foundations of Collective Intelligence*.

## Requirements

Python 3.9+ with NumPy, SciPy, pandas, matplotlib, and networkx (the last is used only by the schematic). For example:

```bash
pip install numpy scipy pandas matplotlib networkx
```

## Reproducing the figures

The pre-computed CSVs are included, so the figures can in principle be rebuilt without re-running the (slow) simulations. Run scripts from inside their own case-study directory, since they import their sibling modules and read CSVs by relative path.

### Figure 1 — schematic

```bash
cd "schematic"
python plot_fig_1_schematic.py
```

### Case study 1 — gradient sensing

The full pipeline is:

```bash
cd "case study gradients"
python sweep_gradient.py          # → gradient_sweep_.csv (one row per trial; resumable)
python summarise_gradient_sweep.py   # gradient_sweep_.csv → gradient_sweep_summary.csv
python plot_gradient_main.py         # main figure
python plot_gradient_robustness.py   # robustness grid
```

`sweep_gradient.py` writes one row per Monte Carlo trial and skips parameter combinations already present, so it can be stopped and restarted. The default sweep is large; `gradient_sweep_summary.csv` is the small per-cell summary the figures actually consume, and it is committed here. Edit the parameter arrays at the bottom of `sweep_gradient.py` to change the sweep.

### Case study 2 — nest-site choice

```bash
cd "case study nest choice"
python sweep_nest_choice.py              # → main (c_m, Δq) sweep CSV (slow: hours)
python sweep_nest_choice_robustness.py   # → robustness_data/*.csv (minutes per variation; resumable)
python plot_nest_choice_main.py          # main figure
python plot_nest_choice_robustness.py    # robustness grid
```

`sweep_nest_choice.py` is the high-resolution sweep used for the main figure (~4–6 hours on a laptop); `sweep_nest_choice_robustness.py` runs a baseline plus six one-parameter variations on a coarser grid. Both resume at the cell level. The pre-computed outputs (`nest_choice_sweep_overnight_waypoint.csv` and the CSVs in `robustness_data/`) are committed, so the plotting scripts can be run without re-sweeping.

## Notes on the simulation models

In the gradient case study the field is a Gaussian random field with a squared-exponential covariance (`SpatiotemporalField` in `simulate_gradient.py`); each trial draws sample positions, samples the field with added measurement noise, and fits OLS gradient estimates per strategy. Errors are summarised as the mean squared angular deviation from the true gradient direction. The raw 2D estimate of every trial is saved so the data can be re-analysed under different conventions without re-running.

In the nest-choice case study each algorithm has both a simulation and, where available, an analytical sanity check (`simulate_nest_choice.py`). 
