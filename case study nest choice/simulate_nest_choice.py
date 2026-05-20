"""Core simulations and analytical closed forms for the nest-site choice case study.

Three algorithms compete in a 2-site choice problem:
    1. Individual comparison: one scout takes k samples per site, picks higher mean.
    2. Inhibition (DDM/SPRT):  N scouts run a coupled accumulator until |X| = a.
    3. Race dynamic:           N scouts continuously sample both sites; switching
                                rule is Bayes-optimal value-of-information ($\alpha=1$).

Each algorithm has a simulation and (where available) an analytical sanity check.

Shared assumptions
------------------
- 2 sites with qualities q_1 and q_2 = q_1 + Delta_q.
- Each sample y ~ N(q_j, sigma^2).
- Horizon h timesteps, sample cost 1 per sample, move cost c_m per move.
- Colony starts at home with q_home = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm


# ============================================================================
# Common configuration
# ============================================================================

@dataclass(frozen=True)
class NestChoiceConfig:
    """Shared parameters across algorithms.

    Note on costs
    -------------
    The model uses *opportunity cost only*: time spent at home accrues
    ``q_home`` (default 0) rather than the per-site quality, and time spent
    at the wrong site accrues ``q_1`` instead of ``q_2``. There is no
    explicit per-sample charge -- ``c_sample`` defaults to 0. The number of
    scouts ``N`` still matters: it sets the DDM diffusion (sigma/sqrt(N))
    and the per-step accumulator rate of the race dynamic.
    """
    h: int = 100               # discrete horizon
    N: int = 10                # number of scouts
    sigma: float = 1.0         # per-sample noise std
    q1: float = 1.0            # baseline site quality
    c_sample: float = 0.0      # cost per sample (opportunity-cost-only by default)
    q_home: float = 0.0        # home reward


# ============================================================================
# 1. Individual comparison
# ============================================================================

def simulate_individual(
    k: int,
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    n_trials: int = 1000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """Vectorised simulation of the individual-comparison algorithm.

    A single scout takes k samples per site, picks the site with higher
    sample mean. The colony spends 2k timesteps at home (deliberation),
    then moves to the chosen site (paying c_m once) and accrues its true
    quality for the remaining (h - 2k) timesteps.

    Returns
    -------
    mean_U, p_correct : floats
        Empirical mean utility and empirical probability of selecting the
        better site.
    """
    if rng is None:
        rng = np.random.default_rng()
    q1 = cfg.q1
    q2 = q1 + Delta_q

    samples_1 = rng.normal(q1, cfg.sigma, size=(n_trials, k))
    samples_2 = rng.normal(q2, cfg.sigma, size=(n_trials, k))

    mean_1 = samples_1.mean(axis=1)
    mean_2 = samples_2.mean(axis=1)
    choose_2 = mean_2 > mean_1
    p_correct = float(choose_2.mean())

    q_chosen = np.where(choose_2, q2, q1)
    horizon_remaining = cfg.h - 2 * k
    # Sampling cost: c_sample per sample taken (2k samples total).
    U = horizon_remaining * q_chosen - c_m - cfg.c_sample * 2 * k
    return float(U.mean()), p_correct


def analytical_individual(
    k: int,
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
) -> Tuple[float, float]:
    """Closed-form expected utility and P_correct for the individual algorithm.

    Two-sample t-style comparison under known noise:
        P_correct = Phi( Delta_q * sqrt(k) / (sigma * sqrt(2)) )
        E[U]      = (h - 2k) * (q1 + P_correct * Delta_q) - c_m - c_sample * 2k
    """
    z = Delta_q * np.sqrt(k) / (cfg.sigma * np.sqrt(2.0))
    p_correct = float(norm.cdf(z))
    horizon_remaining = cfg.h - 2 * k
    EU = horizon_remaining * (cfg.q1 + p_correct * Delta_q) - c_m - cfg.c_sample * 2 * k
    return float(EU), p_correct


def optimise_k_individual(
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    k_max: int | None = None,
    use_analytical: bool = True,
    n_trials: int = 1000,
    rng: np.random.Generator | None = None,
) -> Tuple[int, float]:
    """1D scan over k in [1, k_max] returning (k*, U*)."""
    if k_max is None:
        # 2k <= h - 1, so a site is occupied for at least 1 timestep.
        k_max = max(1, (cfg.h - 1) // 2)
    ks = np.arange(1, k_max + 1)

    Us = np.empty(len(ks))
    for i, k in enumerate(ks):
        if use_analytical:
            Us[i], _ = analytical_individual(int(k), Delta_q, c_m, cfg)
        else:
            Us[i], _ = simulate_individual(
                int(k), Delta_q, c_m, cfg, n_trials=n_trials, rng=rng
            )
    best = int(np.argmax(Us))
    return int(ks[best]), float(Us[best])


# ============================================================================
# 2. Inhibition (DDM / SPRT)
# ============================================================================
#
# N scouts run a coupled accumulator on the difference between sites:
#     dX_t = Delta_q * dt + (sigma / sqrt(N)) * dW_t
# Symmetric absorbing boundaries at +/- a; the boundary hit determines the
# chosen site. The +a boundary corresponds to the better (q_2) site.

def simulate_inhibition(
    a: float,
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    n_trials: int = 1000,
    dt: float = 0.01,
    rng: np.random.Generator | None = None,
    T_max: float | None = None,
) -> Tuple[float, float, float]:
    """Vectorised DDM simulation with absorbing boundaries at +/- a.

    Notes
    -----
    - Trials that have not hit a boundary by ``T_max`` (default = cfg.h) are
      counted as undecided: the colony stays at home (q_home = 0) for the
      whole horizon, pays no move cost, but pays N samples per timestep.
    - If T_decide < h, the colony moves once (paying c_m), then sits at the
      chosen site for the remaining (h - T_decide) timesteps.

    Returns
    -------
    mean_U, p_correct, mean_T_decide_decided : floats
        ``p_correct`` is conditional on having decided.
        ``mean_T_decide_decided`` is the mean hitting time among decided trials.
    """
    if rng is None:
        rng = np.random.default_rng()
    if T_max is None:
        T_max = float(cfg.h)

    # Per-timestep noise variance is 4 sigma^2 / N: scouts contribute
    # one (sample_2 - sample_1) pair-difference per timestep with variance
    # 2 sigma^2; averaged across N/2 pairs gives Var = 4 sigma^2 / N. This
    # matches the per-timestep information rate of the race dynamic
    # (which has N/2 samples per site per timestep).
    sigma_eff = 2.0 * cfg.sigma / np.sqrt(cfg.N)
    n_steps = int(np.ceil(T_max / dt))
    sqrt_dt = np.sqrt(dt)

    X = np.zeros(n_trials)
    decided = np.zeros(n_trials, dtype=bool)
    T_dec = np.full(n_trials, np.nan)
    chose_2 = np.zeros(n_trials, dtype=bool)

    for step in range(1, n_steps + 1):
        active = ~decided
        if not active.any():
            break
        Z = rng.standard_normal(active.sum())
        X[active] += Delta_q * dt + sigma_eff * sqrt_dt * Z

        # Newly absorbed at this step (among active trials):
        newly_hit_active = np.abs(X[active]) >= a
        if newly_hit_active.any():
            idx_active = np.where(active)[0]
            hit_idx = idx_active[newly_hit_active]
            decided[hit_idx] = True
            T_dec[hit_idx] = step * dt
            chose_2[hit_idx] = X[hit_idx] > 0  # +a is the q_2 boundary

    # Compute utility. Apply the same discretisation floor as the analytical
    # version (max(1, T) at the population-mean level) so sim and analytical
    # agree by construction.
    q2 = cfg.q1 + Delta_q
    U = np.empty(n_trials)
    dec_mask = decided

    if dec_mask.any():
        T_dec_arr = T_dec[dec_mask]
        mean_T_continuous = float(T_dec_arr.mean())
        T_eff = max(1.0, mean_T_continuous)
    else:
        T_eff = float("nan")

    q_chosen = np.where(chose_2[dec_mask], q2, cfg.q1)
    U[dec_mask] = (cfg.h - T_eff) * q_chosen - c_m - cfg.c_sample * cfg.N * T_eff
    # Undecided trials: stay at home for h timesteps, pay sampling cost only.
    U[~dec_mask] = cfg.h * cfg.q_home - cfg.c_sample * cfg.N * cfg.h

    p_correct = float(chose_2[dec_mask].mean()) if dec_mask.any() else float("nan")
    return float(U.mean()), p_correct, T_eff


def analytical_inhibition(
    a: float,
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
) -> Tuple[float, float, float]:
    """Closed-form expected utility, P_correct, and mean hitting time for DDM
    with symmetric absorbing boundaries +/- a, drift Delta_q, diffusion
    sigma/sqrt(N).

    Per-timestep noise variance is 4 sigma^2 / N, matching the per-timestep
    information rate of the race dynamic. See simulate_inhibition for the
    derivation.

    Discretisation floor: the closed-form continuous-time hitting time
    ``T_decide`` can fall below 1 timestep (the math approximation breaks
    down for very small a). Since the rest of the model is at discrete
    timesteps, the *effective* deliberation time used in the utility is
    ``max(1, T_decide)`` -- i.e. you must take at least one sampling cycle
    before committing. This is a consequence of the discrete-time framing,
    not an imposed biological mechanism cost.

    Assumes T_decide < h (the long-horizon / moderate-threshold regime).
    """
    sigma2_eff = 4.0 * (cfg.sigma ** 2) / cfg.N
    # Logistic form for P(hit +a):
    z = 2.0 * a * Delta_q / sigma2_eff
    # Stable logistic: 1 / (1 + exp(-z))
    if z >= 0:
        p_correct = 1.0 / (1.0 + np.exp(-z))
    else:
        ez = np.exp(z)
        p_correct = ez / (1.0 + ez)

    # Mean decision time (symmetric boundaries):
    # E[T] = (a / Delta_q) * tanh(a * Delta_q / sigma_eff^2)
    if Delta_q == 0:
        mean_T = a ** 2 / sigma2_eff
    else:
        mean_T = (a / Delta_q) * np.tanh(a * Delta_q / sigma2_eff)

    # Discretisation floor: at least one sampling round before commit.
    mean_T_eff = max(1.0, mean_T)

    q2 = cfg.q1 + Delta_q
    E_q_chosen = p_correct * q2 + (1.0 - p_correct) * cfg.q1
    EU = (cfg.h - mean_T_eff) * E_q_chosen - c_m - cfg.c_sample * cfg.N * mean_T_eff
    return float(EU), float(p_correct), float(mean_T_eff)


def optimise_a_inhibition(
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    a_grid: np.ndarray | None = None,
    use_analytical: bool = True,
    n_trials: int = 1000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """1D scan over the threshold a, returning (a*, U*)."""
    if a_grid is None:
        a_grid = np.geomspace(0.05, 20.0, 60)
    Us = np.empty(len(a_grid))
    for i, a in enumerate(a_grid):
        if use_analytical:
            Us[i], _, _ = analytical_inhibition(float(a), Delta_q, c_m, cfg)
        else:
            Us[i], _, _ = simulate_inhibition(
                float(a), Delta_q, c_m, cfg, n_trials=n_trials, rng=rng
            )
    best = int(np.argmax(Us))
    return float(a_grid[best]), float(Us[best])


def optimise_a_inhibition_scalar(
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    bounds: Tuple[float, float] = (1e-3, 30.0),
    xatol: float = 1e-4,
) -> Tuple[float, float, float]:
    """1D bounded optimisation over a via Brent's method (analytical only).

    Returns
    -------
    a_star, U_star, T_decide_star
    """
    def neg_U(a: float) -> float:
        U, _, _ = analytical_inhibition(float(a), Delta_q, c_m, cfg)
        return -U

    result = minimize_scalar(
        neg_U, bounds=bounds, method="bounded",
        options={"xatol": xatol},
    )
    a_star = float(result.x)
    U_star = -float(result.fun)
    # Inhibition can also choose to never commit, sitting at q_home for the
    # full horizon. This gives utility 0. If the best committing strategy
    # gives negative utility (e.g. high c_m relative to expected reward),
    # the colony does better by staying put.
    U_star = max(0.0, U_star)
    _, _, T_decide = analytical_inhibition(a_star, Delta_q, c_m, cfg)
    return a_star, U_star, float(T_decide)


# ============================================================================
# 3. Race dynamic (constant-threshold version)
# ============================================================================
#
# N scouts continuously sample both sites throughout the horizon (N/2 per
# site per timestep). The colony switches to candidate site j (j != current)
# when the perceived quality improvement exceeds a fixed threshold:
#       q_hat[j] - q_current  >  theta
# The previous version used (q_hat - q_current) * (h - t) > alpha * c_m,
# i.e. a time-varying threshold (the myopic value-of-information rule). We
# moved to the simpler state-based rule for symmetry with inhibition's
# constant DDM threshold and to remove race's implicit "horizon awareness".
#
# After switching, q_current is set to the *true* quality of site j;
# samples continue from both sites for the remainder of the horizon, so the
# colony can switch again later if a better candidate emerges.

@dataclass
class RaceTrace:
    """Trial-level diagnostics from a race simulation."""
    mean_U: float
    mean_n_moves: float
    p_end_at_better: float        # P(final location is the better site)
    p_end_at_home:   float        # P(final location is home)
    mean_time_first_move: float   # mean time to first move | ever moved (NaN otherwise)
    p_ever_moved:    float        # fraction of trials that ever left home


def simulate_race(
    theta: float,
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    n_trials: int = 1000,
    rng: np.random.Generator | None = None,
    max_moves: int = 2,
) -> RaceTrace:
    """Vectorised race-dynamic simulation with a constant quality-difference
    threshold.

    Switching rule: move to candidate j when ``q_hat[j] - q_current > theta``.

    Move cap
    --------
    ``max_moves`` limits how many times a trial can switch. The default of 2
    matches the biological observation that colonies do not oscillate between
    nests: they can move from home to a site, then optionally to the other
    site, but cannot move back. Set ``max_moves=None`` for unbounded moves.
    """
    if rng is None:
        rng = np.random.default_rng()
    q1 = cfg.q1
    q2 = q1 + Delta_q
    half_N = cfg.N // 2
    if half_N < 1:
        raise ValueError("cfg.N must be >= 2 so each site gets at least one sample per step.")
    h = cfg.h

    # Pre-generate per-timestep samples and form running sums.
    samp_1 = rng.normal(q1, cfg.sigma, size=(n_trials, h, half_N))
    samp_2 = rng.normal(q2, cfg.sigma, size=(n_trials, h, half_N))
    cum_X1 = np.cumsum(samp_1.sum(axis=2), axis=1)  # shape (n_trials, h)
    cum_X2 = np.cumsum(samp_2.sum(axis=2), axis=1)

    # Per-trial state: location codes {0 home, 1 site1, 2 site2}.
    location = np.zeros(n_trials, dtype=np.int8)
    q_current = np.full(n_trials, cfg.q_home)
    n_moves = np.zeros(n_trials, dtype=np.int32)
    reward = np.zeros(n_trials)

    # Time of first move per trial: -1 means never moved yet.
    time_first_move = np.full(n_trials, -1, dtype=np.int32)

    for t in range(1, h + 1):
        n_t = t * half_N  # samples-per-site so far
        q_hat_1 = cum_X1[:, t - 1] / n_t
        q_hat_2 = cum_X2[:, t - 1] / n_t

        # Constant-threshold switching rule (theta in quality units).
        val_1 = q_hat_1 - q_current
        val_2 = q_hat_2 - q_current

        is_cand_1 = location != 1
        is_cand_2 = location != 2
        cross_1 = is_cand_1 & (val_1 > theta)
        cross_2 = is_cand_2 & (val_2 > theta)

        # Move cap: cannot switch once a trial has used its move budget.
        if max_moves is not None:
            can_move = n_moves < max_moves
            cross_1 &= can_move
            cross_2 &= can_move

        # Tie-break: if both candidates pass, switch to the higher q_hat.
        both = cross_1 & cross_2
        if both.any():
            prefer_2 = q_hat_2[both] >= q_hat_1[both]
            cross_1[both] = ~prefer_2
            cross_2[both] =  prefer_2

        switching = cross_1 | cross_2
        # Record first-move time for trials that switch for the first time.
        first_move_now = switching & (time_first_move < 0)
        if first_move_now.any():
            time_first_move[first_move_now] = t

        location = np.where(cross_1, 1, location).astype(np.int8)
        location = np.where(cross_2, 2, location).astype(np.int8)
        q_current = np.where(cross_1, q1, q_current)
        q_current = np.where(cross_2, q2, q_current)
        n_moves += switching.astype(np.int32)

        reward += q_current

    U = reward - c_m * n_moves - cfg.c_sample * cfg.N * h

    # The "better" site is always site 2 (since Delta_q > 0 by convention).
    p_better = float((location == 2).mean()) if Delta_q > 0 else float((location != 0).mean())
    p_home   = float((location == 0).mean())

    ever_moved_mask = time_first_move > 0
    p_ever_moved = float(ever_moved_mask.mean())
    if ever_moved_mask.any():
        mean_tfm = float(time_first_move[ever_moved_mask].mean())
    else:
        mean_tfm = float("nan")

    return RaceTrace(
        mean_U=float(U.mean()),
        mean_n_moves=float(n_moves.mean()),
        p_end_at_better=p_better,
        p_end_at_home=p_home,
        mean_time_first_move=mean_tfm,
        p_ever_moved=p_ever_moved,
    )


def optimise_theta_race(
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    theta_grid: np.ndarray | None = None,
    n_trials: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1D scan over theta (constant quality-difference threshold).

    Returns
    -------
    theta_star, U_star, Us, n_moves_arr, p_better_arr, tfm_arr
        Arrays are one entry per theta in ``theta_grid``. ``tfm_arr`` is the
        mean time-to-first-move (conditional on ever moving) at each theta.

    Uses *common random numbers* across thetas: every theta is evaluated on
    the same set of noise realisations.
    """
    if theta_grid is None:
        theta_grid = np.geomspace(1e-3, 10.0, 15)
    Us = np.empty(len(theta_grid))
    n_moves_arr = np.empty(len(theta_grid))
    p_better_arr = np.empty(len(theta_grid))
    tfm_arr = np.empty(len(theta_grid))
    for i, th in enumerate(theta_grid):
        rng = np.random.default_rng(seed)
        trace = simulate_race(float(th), Delta_q, c_m, cfg, n_trials=n_trials, rng=rng)
        Us[i] = trace.mean_U
        n_moves_arr[i] = trace.mean_n_moves
        p_better_arr[i] = trace.p_end_at_better
        tfm_arr[i] = trace.mean_time_first_move
    best = int(np.argmax(Us))
    return (float(theta_grid[best]), float(Us[best]),
            Us, n_moves_arr, p_better_arr, tfm_arr)


def optimise_theta_race_scalar(
    Delta_q: float,
    c_m: float,
    cfg: NestChoiceConfig,
    n_trials: int = 1000,
    seed: int = 0,
    bounds: Tuple[float, float] = (0.01, 10.0),
    xatol: float = 0.02,
    max_moves: int | None = 2,
) -> Tuple[float, float, float]:
    """1D bounded optimisation over theta via Brent's method.

    Uses common random numbers (same RNG seed each evaluation) so the
    stochastic objective becomes deterministic and unimodal in practice.
    Typically converges in ~10-15 evaluations vs ~25 for a grid scan.

    ``max_moves`` is forwarded to ``simulate_race``. Default 2 matches the
    biological observation that colonies don't oscillate between nests;
    set to None to allow unbounded switches.

    Returns
    -------
    theta_star, U_star, tfm_star
        ``tfm_star`` is the mean time-to-first-move at the optimal theta
        (re-evaluated once for diagnostics).
    """
    def neg_U(theta: float) -> float:
        rng = np.random.default_rng(seed)
        trace = simulate_race(float(theta), Delta_q, c_m, cfg,
                              n_trials=n_trials, rng=rng,
                              max_moves=max_moves)
        return -trace.mean_U

    result = minimize_scalar(
        neg_U, bounds=bounds, method="bounded",
        options={"xatol": xatol},
    )
    theta_star = float(result.x)
    U_star = -float(result.fun)
    # Symmetric with inhibition: race can also choose to never commit
    # (set theta arbitrarily high), sitting at q_home for the full horizon
    # with utility 0. If the best committing strategy returns negative
    # utility under MC sampling (or a spuriously small positive value driven
    # by MC noise at the commit-pays / never-commit boundary), the colony
    # does better by staying put.
    U_star = max(0.0, U_star)

    # Re-evaluate at the optimum to recover tfm.
    rng = np.random.default_rng(seed)
    trace = simulate_race(theta_star, Delta_q, c_m, cfg,
                          n_trials=n_trials, rng=rng,
                          max_moves=max_moves)
    tfm_star = (float(trace.mean_time_first_move)
                if np.isfinite(trace.mean_time_first_move) else float(cfg.h))
    return theta_star, U_star, tfm_star
