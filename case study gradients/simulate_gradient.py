"""
Simulation engine for the gradient-sensing case study.

Given ecological parameters (Rc, N, Ri, lam) and individual sensing
parameters (n_samples), this script runs Monte Carlo trials of three
strategies — Solo Sampling, Collective Aggregation, Collective
Integration — on a Gaussian random field defined by SpatiotemporalField.

DATA OUTPUT
-----------
For each trial we save the raw 2D gradient *estimate* of each strategy
(not just the angular error or its variance). This lets us re-analyse the
same simulation under different conventions later (alternative averaging
rules, alternative true_g, distribution checks, etc.) without re-running.

PER-TRIAL PROTOCOL
------------------
Each trial:
  1. Construct a fresh SpatiotemporalField with the trial's seed.
  2. Draw fresh sample positions:
       Solo  : n_samples points uniformly in a disk of radius Ri.
       Group : N centres uniformly in a disk of radius Rc; each
               individual gets n_samples points in a local disk of
               radius Ri around its centre.
  3. Sample the field at all positions, add iid measurement noise.
  4. Solo  : OLS regression on the n_samples points -> 2D slope estimate.
     Agg   : per-individual OLS, then component-wise mean of the N
             individual slope estimates (vector mean, not angle mean).
     Int   : pooled OLS over all N * n_samples points -> 2D slope estimate.
"""

import numpy as np
from scipy.spatial.distance import cdist


# ==================== Field model ====================
class SpatiotemporalField:
    def __init__(self, true_gradient, noise_std=1.0, scale_space=1.0,
                 scale_time=1.0, seed=1, detrend=None):
        np.random.seed(seed)
        self.g = np.array(true_gradient, dtype=float)
        self.noise_std = float(noise_std)
        self.scale_space = float(scale_space)
        self.scale_time = float(scale_time)
        self.detrend = detrend

    def _construct_design_matrix(self, x, t):
        x = np.atleast_2d(x)
        t = np.atleast_2d(t).reshape(-1, 1)
        return np.hstack([x, t])

    def _compute_covariance_matrix(self, x, t):
        x = np.atleast_2d(x)
        t = np.atleast_2d(t).reshape(-1, 1)
        dists_space_sq = cdist(x, x, "sqeuclidean")
        dists_time_sq  = cdist(t, t, "sqeuclidean")
        exponent = -0.5 * (dists_space_sq / (self.scale_space ** 2) +
                           dists_time_sq  / (self.scale_time  ** 2))
        Sigma = (self.noise_std ** 2) * (self.scale_space ** 2) * np.exp(exponent)
        Sigma += np.eye(len(Sigma)) * 1e-6
        return Sigma

    def sample(self, x, t):
        X = self._construct_design_matrix(x, t)
        Sigma = self._compute_covariance_matrix(x, t)
        trend = X @ self.g
        try:
            L = np.linalg.cholesky(Sigma)
            u = np.random.normal(size=X.shape[0])
            epsilon = L @ u
        except np.linalg.LinAlgError:
            epsilon = np.random.multivariate_normal(np.zeros(X.shape[0]), Sigma)
        return trend + epsilon + 10


# ==================== Geometry and OLS helpers ====================
def sample_in_disk(r, n, rng):
    th = rng.uniform(0, 2 * np.pi, size=n)
    rad = r * np.sqrt(rng.uniform(0, 1, size=n))
    return np.c_[rad * np.cos(th), rad * np.sin(th)]


def ols_grad_with_intercept(x, y):
    """Returns the 2D slope estimate (gx, gy) from an OLS fit with intercept."""
    X = np.c_[np.ones(len(x)), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[1:3]


# ==================== Single trial ====================
def simulate_one_trial(
    Rc, N, Ri, lam, n_samples,
    noise_std=3.0, meas_std=1.0,
    true_g=(0.0, 1.0),
    seed=0,
):
    """Run a single MC trial. Returns a dict of raw 2D estimate vectors:
        {'solo': (gx, gy), 'agg': (gx, gy), 'int': (gx, gy)}
    """
    rng = np.random.default_rng(seed)

    # Geometry
    x_solo = sample_in_disk(Ri, n_samples, rng)
    centres = sample_in_disk(Rc, N, rng)
    x_groups = [centres[i] + sample_in_disk(Ri, n_samples, rng) for i in range(N)]
    x_multi = np.vstack(x_groups)

    X_all = np.vstack([x_solo, x_multi])
    t_all = np.zeros((len(X_all), 1))

    # Field realisation
    field = SpatiotemporalField(
        true_gradient=[true_g[0], true_g[1], 0.0],
        noise_std=noise_std,
        scale_space=float(lam),
        scale_time=1e9,
        seed=seed,
    )
    y_all = field.sample(X_all, t_all)
    if meas_std and meas_std > 0:
        y_all = y_all + rng.normal(0.0, meas_std, size=y_all.shape)

    y_solo = y_all[:len(x_solo)]
    y_multi = y_all[len(x_solo):]

    # Solo
    g_solo = ols_grad_with_intercept(x_solo, y_solo)

    # Aggregation: per-individual estimates, vector-averaged
    g_individuals = []
    for i in range(N):
        xi = x_groups[i]
        yi = y_multi[i*n_samples:(i+1)*n_samples]
        g_i = ols_grad_with_intercept(xi, yi)
        mag = np.linalg.norm(g_i)
        if mag > 0:
            g_individuals.append(g_i / mag)
    g_agg = np.mean(np.vstack(g_individuals), axis=0) if g_individuals else np.zeros(2)

    # Integration: pooled regression on all samples
    g_int = ols_grad_with_intercept(x_multi, y_multi)

    return {'solo': g_solo, 'agg': g_agg, 'int': g_int}


# ==================== Multi-trial runner ====================
def run_trials(
    Rc, N, Ri, lam, n_samples,
    noise_std=3.0, meas_std=1.0,
    true_g=(0.0, 1.0),
    n_trials=200, seed0=1,
):
    """Run n_trials independent MC trials. Returns per-trial estimates.

    Returns dict:
        {'solo': array shape (n_trials, 2),
         'agg':  array shape (n_trials, 2),
         'int':  array shape (n_trials, 2)}
    """
    g_solo = np.zeros((n_trials, 2))
    g_agg = np.zeros((n_trials, 2))
    g_int = np.zeros((n_trials, 2))

    for k in range(n_trials):
        result = simulate_one_trial(
            Rc=Rc, N=N, Ri=Ri, lam=lam, n_samples=n_samples,
            noise_std=noise_std, meas_std=meas_std,
            true_g=true_g, seed=seed0 + k,
        )
        g_solo[k] = result['solo']
        g_agg[k]  = result['agg']
        g_int[k]  = result['int']

    return {'solo': g_solo, 'agg': g_agg, 'int': g_int}


# ==================== Analysis helpers (operate on saved estimates) ====================
def signed_angle_error(g_hat, true_g=(0.0, 1.0)):
    """Signed angle (radians) between estimated and true gradient, wrapped to [-pi, pi]."""
    g_hat = np.asarray(g_hat, dtype=float)
    if np.allclose(g_hat, 0):
        return np.pi  # worst-case: estimator failed
    a0 = np.arctan2(true_g[1], true_g[0])
    a1 = np.arctan2(g_hat[1],  g_hat[0])
    return (a1 - a0 + np.pi) % (2 * np.pi) - np.pi


def angle_errors_from_estimates(estimates, true_g=(0.0, 1.0)):
    """Convert per-trial estimate arrays into signed angular errors (radians).

    estimates: dict from run_trials.
    Returns: dict of strategy -> array of n_trials signed angles.
    """
    out = {}
    for key, arr in estimates.items():
        out[key] = np.array([signed_angle_error(g, true_g) for g in arr])
    return out


def variance_from_estimates(estimates, true_g=(0.0, 1.0)):
    """Angular-error variance per strategy, computed from saved per-trial estimates."""
    angs = angle_errors_from_estimates(estimates, true_g)
    return {key: float(np.mean(np.square(arr))) for key, arr in angs.items()}


if __name__ == "__main__":
    # Smoke test


    for n_samples in range(1,6):
        print(f"n_samples = {n_samples}")


        estimates = run_trials(
            Rc=10.0, N=30, Ri=1.0, lam=0.01, n_samples=n_samples,
            noise_std=3.0, meas_std=1.0,
            n_trials=10000, seed0=1,
            )
        var = variance_from_estimates(estimates)
        print(f"  solo var(angle) = {var['solo']:.4g}")
        print(f"  agg  var(angle) = {var['agg']:.4g}")
        print(f"  int  var(angle) = {var['int']:.4g}")

        print("\n\n")
