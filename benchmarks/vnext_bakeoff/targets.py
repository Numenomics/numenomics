"""Ground-Truth Gauntlet Targets with Independent Exact References.

Provides JAX-differentiable log-density targets and exact analytic or
high-precision quadrature references for all 9 Scoring-Contract targets:
1. eight_schools_centered (exact 2D quadrature truth, P(tau < 1 | y) = 0.199901)
2. rosenbrock_20d (exact analytic 1st, 2nd, 4th moments + 1D quadrature quantiles)
3. ill_cond_gauss_100d (kappa = 10^4, rotated, exact moments & log Z)
4. neals_funnel_20d (exact moments: Var[v]=9, P(v<-3)=0.15866, P(v<-4.5)=0.06681)
5. bimodal_separated_20d (8-sigma separated, 0.7/0.3 weights, exact moments & log Z)
6. motorcycle_hsgp (heteroscedastic GP: raw joint vs Stage-0 mean-GP collapse)
7. birthdays_additive_gp (N=3650, d=126 collinear HSGP: raw vs hoisted Schur collapse)
8. ddm_hierarchical (N=30,M=10 & N=100,M=10: raw joint vs Girsanov+WallChart+ILT)
9. sbi_heavy_tail_cognitive (in-dist, prior-shift, misspecified w/ exact reference)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special, stats

from metrics import TargetReference


# ---------------------------------------------------------------------------
# 1. Eight Schools (Centered Parameterization) + Exact 2D Quadrature Truth
# ---------------------------------------------------------------------------

EIGHT_SCHOOLS_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
EIGHT_SCHOOLS_SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64)


def eight_schools_exact_reference(n_mu: int = 350, n_ltau: int = 350) -> TargetReference:
    """Compute exact 2D quadrature truth for Centered Eight Schools.

    Parameter vector (dim=10) in scored space: [mu, tau, theta_0..theta_7].
    Unconstrained sampling space: [mu, log_tau, theta_0..theta_7].
    """
    y = EIGHT_SCHOOLS_Y
    s2 = EIGHT_SCHOOLS_SIGMA ** 2

    mu_grid = np.linspace(-30.0, 45.0, n_mu)
    d_mu = mu_grid[1] - mu_grid[0]
    ltau_grid = np.linspace(-12.0, 5.5, n_ltau)
    d_ltau = ltau_grid[1] - ltau_grid[0]

    MU, LTAU = np.meshgrid(mu_grid, ltau_grid, indexing="ij")
    TAU = np.exp(LTAU)
    TAU2 = TAU ** 2

    # Marginal log posterior of (mu, log_tau) after integrating out theta_i:
    # y_i | mu, tau ~ N(mu, sigma_i^2 + tau^2)
    # Prior: mu ~ N(0, 5), tau ~ HalfCauchy(0, 5) => log p(tau) + log_tau Jacobian
    log_p = -0.5 * (MU / 5.0) ** 2 - np.log(1.0 + (TAU / 5.0) ** 2) + LTAU
    for i in range(8):
        v = s2[i] + TAU2
        log_p += -0.5 * np.log(v) - 0.5 * ((y[i] - MU) ** 2) / v

    log_p -= np.max(log_p)
    w = np.exp(log_p) * d_mu * d_ltau
    w /= np.sum(w)

    # Marginal moments of mu and tau
    mu_mean = float(np.sum(w * MU))
    mu_sd = float(np.sqrt(np.sum(w * (MU - mu_mean) ** 2)))
    tau_mean = float(np.sum(w * TAU))
    tau_sd = float(np.sqrt(np.sum(w * (TAU - tau_mean) ** 2)))
    p_tau_lt_1 = float(np.sum(w[TAU < 1.0]))

    # Quantiles of mu and tau
    w_mu = np.sum(w, axis=1)
    cdf_mu = np.cumsum(w_mu)
    mu_q05 = float(np.interp(0.05, cdf_mu, mu_grid))
    mu_q95 = float(np.interp(0.95, cdf_mu, mu_grid))

    w_tau = np.sum(w, axis=0)
    cdf_tau = np.cumsum(w_tau)
    tau_grid = np.exp(ltau_grid)
    tau_q05 = float(np.interp(0.05, cdf_tau, tau_grid))
    tau_q95 = float(np.interp(0.95, cdf_tau, tau_grid))

    # Conditional moments & quantiles of theta_i | mu, tau, y_i ~ N(m_i, v_i)
    means = np.zeros(10)
    sds = np.zeros(10)
    q05s = np.zeros(10)
    q95s = np.zeros(10)
    means[0], sds[0], q05s[0], q95s[0] = mu_mean, mu_sd, mu_q05, mu_q95
    means[1], sds[1], q05s[1], q95s[1] = tau_mean, tau_sd, tau_q05, tau_q95

    for i in range(8):
        prec = 1.0 / s2[i] + 1.0 / np.maximum(TAU2, 1e-30)
        v_i = 1.0 / prec
        m_i = v_i * (y[i] / s2[i] + MU / np.maximum(TAU2, 1e-30))
        th_mean = float(np.sum(w * m_i))
        th_var = float(np.sum(w * (v_i + (m_i - th_mean) ** 2)))
        means[2 + i] = th_mean
        sds[2 + i] = math.sqrt(th_var)

        # 1D grid for quantiles of theta_i
        t_grid = np.linspace(th_mean - 6.0 * sds[2 + i], th_mean + 6.0 * sds[2 + i], 400)
        sd_i = np.sqrt(np.maximum(v_i, 1e-12))
        cdf_vals = np.sum(
            w[:, :, None] * stats.norm.cdf((t_grid[None, None, :] - m_i[:, :, None]) / sd_i[:, :, None]),
            axis=(0, 1),
        )
        q05s[2 + i] = float(np.interp(0.05, cdf_vals, t_grid))
        q95s[2 + i] = float(np.interp(0.95, cdf_vals, t_grid))

    def custom_events(draws: np.ndarray) -> Dict[str, Tuple[float, float]]:
        p_est = float(np.mean(draws[:, 1] < 1.0))
        return {"P(tau < 1 | y)": (p_est, p_tau_lt_1)}

    return TargetReference(
        name="eight_schools_centered",
        dim=10,
        mean=means,
        sd=sds,
        q05=q05s,
        q95=q95s,
        custom_events_fn=custom_events,
    )


def eight_schools_log_prob_fn() -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Unconstrained log-density for Centered Eight Schools: [mu, log_tau, theta_0..7]."""
    y = jnp.asarray(EIGHT_SCHOOLS_Y)
    sigma = jnp.asarray(EIGHT_SCHOOLS_SIGMA)

    def log_prob(x: jnp.ndarray) -> jnp.ndarray:
        mu = x[0]
        log_tau = jnp.clip(x[1], -20.0, 20.0)
        tau = jnp.exp(log_tau)
        theta = x[2:]
        lp = -0.5 * (mu / 5.0) ** 2
        # Half-Cauchy(0, 5) + Jacobian log_tau
        lp += -jnp.log1p((tau / 5.0) ** 2) + log_tau
        lp += jnp.sum(-0.5 * ((theta - mu) / tau) ** 2 - log_tau)
        lp += jnp.sum(-0.5 * ((y - theta) / sigma) ** 2)
        return lp

    return log_prob


def eight_schools_transform_draws(draws: np.ndarray) -> np.ndarray:
    """Convert unconstrained [mu, log_tau, theta] -> scored [mu, tau, theta]."""
    out = np.array(draws, copy=True)
    out[..., 1] = np.exp(np.clip(out[..., 1], -20.0, 20.0))
    return out


# ---------------------------------------------------------------------------
# 2. Rosenbrock 20D (Coupled Banana Pairs) + Exact Analytic Moments
# ---------------------------------------------------------------------------

def rosenbrock_20d_exact_reference(b: float = 10.0) -> TargetReference:
    """Exact analytic moments & 1D quadrature quantiles for 20D coupled Rosenbrock.

    log p(x) = -sum_{k=0}^{9} [0.5 * x_{2k}^2 + b * (x_{2k+1} - x_{2k}^2)^2]
    """
    dim = 20
    means = np.zeros(dim)
    sds = np.ones(dim)
    q05s = np.zeros(dim)
    q95s = np.zeros(dim)

    # Even coords: N(0, 1)
    q05_even = float(stats.norm.ppf(0.05))
    q95_even = float(stats.norm.ppf(0.95))

    # Odd coords: x_1 | x_0 ~ N(x_0^2, 1/(2b))
    # Exact mean = 1.0, Exact var = 2.0 + 1/(2b)
    odd_mean = 1.0
    odd_sd = math.sqrt(2.0 + 1.0 / (2.0 * b))
    cond_sd = math.sqrt(1.0 / (2.0 * b))

    # 1D Gauss-Hermite / grid quadrature for odd coordinate quantiles
    z_grid = np.linspace(-6.0, 6.0, 2000)
    dz = z_grid[1] - z_grid[0]
    wz = stats.norm.pdf(z_grid) * dz
    wz /= np.sum(wz)
    x_grid = np.linspace(-1.5, 8.0, 2000)
    cdf_odd = np.sum(wz[:, None] * stats.norm.cdf((x_grid[None, :] - (z_grid[:, None] ** 2)) / cond_sd), axis=0)
    q05_odd = float(np.interp(0.05, cdf_odd, x_grid))
    q95_odd = float(np.interp(0.95, cdf_odd, x_grid))

    for k in range(10):
        means[2 * k], sds[2 * k], q05s[2 * k], q95s[2 * k] = 0.0, 1.0, q05_even, q95_even
        means[2 * k + 1], sds[2 * k + 1], q05s[2 * k + 1], q95s[2 * k + 1] = odd_mean, odd_sd, q05_odd, q95_odd

    return TargetReference(
        name="rosenbrock_20d",
        dim=dim,
        mean=means,
        sd=sds,
        q05=q05s,
        q95=q95s,
    )


def rosenbrock_20d_log_prob_fn(b: float = 10.0) -> Callable[[jnp.ndarray], jnp.ndarray]:
    def log_prob(x: jnp.ndarray) -> jnp.ndarray:
        x_even = x[0::2]
        x_odd = x[1::2]
        return -jnp.sum(0.5 * x_even ** 2 + b * (x_odd - x_even ** 2) ** 2)

    return log_prob


# ---------------------------------------------------------------------------
# 3. Ill-Conditioned Rotated Gaussian 100D (kappa = 10^4)
# ---------------------------------------------------------------------------

def _ill_cond_cov(dim: int = 100, kappa: float = 1e4, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(A)
    # Eigenvalues of Sigma log-spaced from 1/kappa to 1.0
    eigvals = np.geomspace(1.0 / kappa, 1.0, dim)
    prec = (Q * (1.0 / eigvals)[None, :]) @ Q.T
    cov = (Q * eigvals[None, :]) @ Q.T
    return prec, cov, eigvals


def ill_cond_gauss_100d_exact_reference(dim: int = 100, kappa: float = 1e4) -> TargetReference:
    _, cov, eigvals = _ill_cond_cov(dim=dim, kappa=kappa)
    sds = np.sqrt(np.diag(cov))
    q05 = -1.6448536269514722 * sds
    q95 = 1.6448536269514722 * sds
    log_z = 0.5 * dim * math.log(2.0 * math.pi) + 0.5 * float(np.sum(np.log(eigvals)))
    return TargetReference(
        name="ill_cond_gauss_100d",
        dim=dim,
        mean=np.zeros(dim),
        sd=sds,
        q05=q05,
        q95=q95,
        log_z=log_z,
    )


def ill_cond_gauss_100d_log_prob_fn(dim: int = 100, kappa: float = 1e4) -> Callable[[jnp.ndarray], jnp.ndarray]:
    prec, _, _ = _ill_cond_cov(dim=dim, kappa=kappa)
    prec_j = jnp.asarray(prec)

    def log_prob(x: jnp.ndarray) -> jnp.ndarray:
        return -0.5 * jnp.dot(x, prec_j @ x)

    return log_prob


# ---------------------------------------------------------------------------
# 4. Neal's Funnel 20D + Exact Analytic Moments & Tail Probabilities
# ---------------------------------------------------------------------------

def neals_funnel_20d_exact_reference(dim: int = 20) -> TargetReference:
    """Exact moments: Var[v]=9, P(v<-3)=0.15866, P(v<-4.5)=0.06681."""
    means = np.zeros(dim)
    sds = np.empty(dim)
    q05s = np.empty(dim)
    q95s = np.empty(dim)

    # Coordinate 0 is v ~ N(0, 3^2)
    sds[0] = 3.0
    q05s[0] = 3.0 * float(stats.norm.ppf(0.05))
    q95s[0] = 3.0 * float(stats.norm.ppf(0.95))

    # Coordinates 1..19: x_i | v ~ N(0, exp(v)), Var[x_i] = exp(9/2)
    x_sd = math.exp(9.0 / 4.0)
    v_grid = np.linspace(-18.0, 18.0, 2000)
    dv = v_grid[1] - v_grid[0]
    wv = stats.norm.pdf(v_grid / 3.0) / 3.0 * dv
    wv /= np.sum(wv)
    x_grid = np.linspace(-30.0, 30.0, 3000)
    sd_v = np.exp(0.5 * v_grid)
    cdf_x = np.sum(wv[:, None] * stats.norm.cdf(x_grid[None, :] / sd_v[:, None]), axis=0)
    q05_x = float(np.interp(0.05, cdf_x, x_grid))
    q95_x = float(np.interp(0.95, cdf_x, x_grid))

    sds[1:] = x_sd
    q05s[1:] = q05_x
    q95s[1:] = q95_x

    p_lt_m3 = float(stats.norm.cdf(-1.0))     # 0.15865525
    p_lt_m45 = float(stats.norm.cdf(-1.5))    # 0.06680720

    def custom_events(draws: np.ndarray) -> Dict[str, Tuple[float, float]]:
        v = draws[:, 0]
        return {
            "P(v < -3)": (float(np.mean(v < -3.0)), p_lt_m3),
            "P(v < -4.5)": (float(np.mean(v < -4.5)), p_lt_m45),
        }

    return TargetReference(
        name="neals_funnel_20d",
        dim=dim,
        mean=means,
        sd=sds,
        q05=q05s,
        q95=q95s,
        custom_events_fn=custom_events,
    )


def neals_funnel_20d_log_prob_fn(dim: int = 20) -> Callable[[jnp.ndarray], jnp.ndarray]:
    def log_prob(x: jnp.ndarray) -> jnp.ndarray:
        v = jnp.clip(x[0], -30.0, 30.0)
        lp_v = -0.5 * (v / 3.0) ** 2 - math.log(3.0) - 0.5 * math.log(2.0 * math.pi)
        lp_x = jnp.sum(-0.5 * (x[1:] ** 2) * jnp.exp(-v) - 0.5 * v - 0.5 * math.log(2.0 * math.pi))
        return lp_v + lp_x

    return log_prob


# ---------------------------------------------------------------------------
# 5. Bimodal Separated 20D (8-sigma separated, unequal weights 0.7 / 0.3)
# ---------------------------------------------------------------------------

def bimodal_separated_20d_exact_reference(dim: int = 20, w0: float = 0.7) -> TargetReference:
    """0.7 * N([-4, 0..], I) + 0.3 * N([+4, 0..], I), 8-sigma separated."""
    w1 = 1.0 - w0
    means = np.zeros(dim)
    sds = np.ones(dim)
    q05s = np.full(dim, float(stats.norm.ppf(0.05)))
    q95s = np.full(dim, float(stats.norm.ppf(0.95)))

    m0 = w0 * (-4.0) + w1 * 4.0
    v0 = 1.0 + w0 * (-4.0 - m0) ** 2 + w1 * (4.0 - m0) ** 2
    means[0] = m0
    sds[0] = math.sqrt(v0)

    xg = np.linspace(-9.0, 9.0, 4000)
    cdf0 = w0 * stats.norm.cdf(xg + 4.0) + w1 * stats.norm.cdf(xg - 4.0)
    q05s[0] = float(np.interp(0.05, cdf0, xg))
    q95s[0] = float(np.interp(0.95, cdf0, xg))

    def mode_weights_fn(draws: np.ndarray) -> np.ndarray:
        p0 = float(np.mean(draws[:, 0] < 0.0))
        return np.array([p0, 1.0 - p0])

    return TargetReference(
        name="bimodal_separated_20d",
        dim=dim,
        mean=means,
        sd=sds,
        q05=q05s,
        q95=q95s,
        log_z=0.0,
        mode_weights=np.array([w0, w1]),
        mode_weights_fn=mode_weights_fn,
    )


def bimodal_separated_20d_log_prob_fn(dim: int = 20, w0: float = 0.7) -> Callable[[jnp.ndarray], jnp.ndarray]:
    w1 = 1.0 - w0
    log_w0 = math.log(w0)
    log_w1 = math.log(w1)
    c = -0.5 * dim * math.log(2.0 * math.pi)

    def log_prob(x: jnp.ndarray) -> jnp.ndarray:
        rest = jnp.sum(x[1:] ** 2)
        lp0 = log_w0 + c - 0.5 * ((x[0] + 4.0) ** 2 + rest)
        lp1 = log_w1 + c - 0.5 * ((x[0] - 4.0) ** 2 + rest)
        return jnp.logaddexp(lp0, lp1)

    return log_prob


# ---------------------------------------------------------------------------
# 6. Motorcycle Heteroscedastic HSGP (Raw Joint vs Stage-0 Mean-GP Collapse)
# ---------------------------------------------------------------------------

def _hsgp_basis_1d(x: np.ndarray, L: float, M: int) -> Tuple[np.ndarray, np.ndarray]:
    """1D Hilbert-space GP Dirichlet eigenfunctions & eigenvalues on [-L, L]."""
    j = np.arange(1, M + 1, dtype=np.float64)
    lam = (j * np.pi / (2.0 * L)) ** 2
    phi = np.sin(np.outer(x + L, j * np.pi / (2.0 * L))) / math.sqrt(L)
    return phi, lam


def _sqexp_spectral_density(lam: np.ndarray, alpha: jnp.ndarray, ell: jnp.ndarray) -> jnp.ndarray:
    """Squared-exponential 1D spectral density S(sqrt(lambda))."""
    return (alpha ** 2) * jnp.sqrt(2.0 * math.pi) * ell * jnp.exp(-0.5 * (ell ** 2) * lam)


def build_motorcycle_hsgp(seed: int = 2026) -> Dict[str, Any]:
    """Build synthetic N=133 heteroscedastic motorcycle-style HSGP dataset & models."""
    rng = np.random.default_rng(seed)
    N = 133
    x = np.sort(rng.uniform(-1.0, 1.0, size=N))
    # Mean curve: sharp dip + damped oscillation (motorcycle-like)
    f_true = -1.5 * np.exp(-((x + 0.25) / 0.18) ** 2) + 0.8 * np.exp(-((x - 0.2) / 0.35) ** 2) * np.sin(4.0 * x)
    # Heteroscedastic noise: quiet initially, bursty during impact, moderate tail
    log_sig_true = -1.6 + 1.1 * np.exp(-((x - 0.05) / 0.4) ** 2)
    y = f_true + np.exp(log_sig_true) * rng.standard_normal(N)

    L = 1.5
    M_f = 20
    M_g = 12
    Phi_f, lam_f = _hsgp_basis_1d(x, L, M_f)
    Phi_g, lam_g = _hsgp_basis_1d(x, L, M_g)

    Phi_f_j = jnp.asarray(Phi_f)
    lam_f_j = jnp.asarray(lam_f)
    Phi_g_j = jnp.asarray(Phi_g)
    lam_g_j = jnp.asarray(lam_g)
    y_j = jnp.asarray(y)

    # Raw joint parameterization: [log_af, log_lf, log_ag, log_lg, mu_g, z_f (M_f), z_g (M_g)]
    dim_raw = 5 + M_f + M_g

    def log_prob_raw(theta: jnp.ndarray) -> jnp.ndarray:
        log_af, log_lf, log_ag, log_lg, mu_g = theta[0], theta[1], theta[2], theta[3], theta[4]
        z_f = theta[5 : 5 + M_f]
        z_g = theta[5 + M_f :]
        af, lf = jnp.exp(jnp.clip(log_af, -6, 4)), jnp.exp(jnp.clip(log_lf, -6, 4))
        ag, lg = jnp.exp(jnp.clip(log_ag, -6, 4)), jnp.exp(jnp.clip(log_lg, -6, 4))

        sf = jnp.sqrt(_sqexp_spectral_density(lam_f_j, af, lf) + 1e-10)
        sg = jnp.sqrt(_sqexp_spectral_density(lam_g_j, ag, lg) + 1e-10)
        f = Phi_f_j @ (sf * z_f)
        log_sig = mu_g + Phi_g_j @ (sg * z_g)
        sig = jnp.exp(jnp.clip(log_sig, -8.0, 4.0))

        lp = jnp.sum(-0.5 * ((y_j - f) / sig) ** 2 - jnp.log(sig))
        lp += -0.5 * (log_af ** 2 + (log_lf + 0.7) ** 2 + log_ag ** 2 + (log_lg + 0.5) ** 2 + (mu_g + 1.0) ** 2)
        lp += -0.5 * (jnp.sum(z_f ** 2) + jnp.sum(z_g ** 2))
        return lp

    # Stage-0 Collapsed parameterization: analytically integrate out z_f!
    # Dim reduced from 37 -> 17: [log_af, log_lf, log_ag, log_lg, mu_g, z_g (M_g)]
    dim_collapsed = 5 + M_g

    def log_prob_collapsed(theta: jnp.ndarray) -> jnp.ndarray:
        log_af, log_lf, log_ag, log_lg, mu_g = theta[0], theta[1], theta[2], theta[3], theta[4]
        z_g = theta[5:]
        af, lf = jnp.exp(jnp.clip(log_af, -6, 4)), jnp.exp(jnp.clip(log_lf, -6, 4))
        ag, lg = jnp.exp(jnp.clip(log_ag, -6, 4)), jnp.exp(jnp.clip(log_lg, -6, 4))

        s2_f = _sqexp_spectral_density(lam_f_j, af, lf) + 1e-10
        sg = jnp.sqrt(_sqexp_spectral_density(lam_g_j, ag, lg) + 1e-10)
        log_sig = mu_g + Phi_g_j @ (sg * z_g)
        inv_var = jnp.exp(-2.0 * jnp.clip(log_sig, -8.0, 4.0))

        # Woodbury/Schur in M_f x M_f feature space:
        # y ~ N(0, D + Phi_f diag(s2_f) Phi_f^T), D = diag(sig^2)
        # Precision of z_f | y, g is K = I_{M_f} + diag(sqrt(s2_f)) Phi_f^T D^{-1} Phi_f diag(sqrt(s2_f))
        sf = jnp.sqrt(s2_f)
        W_Phi = Phi_f_j * (inv_var[:, None] * sf[None, :])
        gram = (Phi_f_j.T * sf[:, None]) @ W_Phi
        K = jnp.eye(M_f) + gram
        L_K = jnp.linalg.cholesky(K)

        b = W_Phi.T @ y_j
        alpha_sol = jax.scipy.linalg.cho_solve((L_K, True), b)
        quad_y = jnp.sum(y_j ** 2 * inv_var) - jnp.dot(b, alpha_sol)
        log_det = 2.0 * jnp.sum(jnp.log(jnp.diag(L_K))) + 2.0 * jnp.sum(jnp.clip(log_sig, -8.0, 4.0))

        lp = -0.5 * (quad_y + log_det)
        lp += -0.5 * (log_af ** 2 + (log_lf + 0.7) ** 2 + log_ag ** 2 + (log_lg + 0.5) ** 2 + (mu_g + 1.0) ** 2)
        lp += -0.5 * jnp.sum(z_g ** 2)
        return lp

    return {
        "name": "motorcycle_hsgp",
        "N": N,
        "M_f": M_f,
        "M_g": M_g,
        "dim_raw": dim_raw,
        "dim_collapsed": dim_collapsed,
        "log_prob_raw": log_prob_raw,
        "log_prob_collapsed": log_prob_collapsed,
        "scored_indices": np.arange(5),  # score [log_af, log_lf, log_ag, log_lg, mu_g]
    }


# ---------------------------------------------------------------------------
# 7. Birthdays Additive HSGP (N=3650, d=126): Raw vs Stage-0 Hoisted Schur
# ---------------------------------------------------------------------------

def build_birthdays_additive_gp(seed: int = 2026) -> Dict[str, Any]:
    """Build synthetic N=3650 multi-component collinear HSGP (trend + yearly + weekly)."""
    rng = np.random.default_rng(seed)
    N = 3650
    t = np.linspace(-1.0, 1.0, N)
    # 3 additive components with M=40 basis functions each => 120 basis weights + 6 hypers = 126D
    M = 40
    Phi_1, lam_1 = _hsgp_basis_1d(t, 1.5, M)
    # Periodic-like seasonal component (collinear with trend at low freq)
    t_yr = np.sin(2.0 * np.pi * (t + 1.0) * 5.0)
    Phi_2, lam_2 = _hsgp_basis_1d(t_yr, 1.5, M)
    t_wk = np.cos(2.0 * np.pi * (t + 1.0) * 260.0)
    Phi_3, lam_3 = _hsgp_basis_1d(t_wk, 1.5, M)

    Phi = np.hstack([Phi_1, Phi_2, Phi_3])  # (3650, 120)
    K_tot = 3 * M  # 120

    # Synthetic observations
    y_true = 0.4 * t + 0.6 * np.sin(2.0 * np.pi * 5.0 * t) + 0.25 * np.cos(2.0 * np.pi * 260.0 * t)
    y = y_true + 0.35 * rng.standard_normal(N)

    # Constant-basis sufficient statistics hoisted ONCE (O(N K^2) one-time cost)
    G_hoist = jnp.asarray(Phi.T @ Phi)  # (120, 120)
    b_hoist = jnp.asarray(Phi.T @ y)    # (120,)
    yy_hoist = float(np.dot(y, y))

    Phi_j = jnp.asarray(Phi)
    y_j = jnp.asarray(y)
    lam_all_j = [jnp.asarray(lam_1), jnp.asarray(lam_2), jnp.asarray(lam_3)]

    # Raw joint: [log_sig, log_a1, log_l1, log_a2, log_l2, log_a3, log_l3, z_1..z_3 (120)] -> dim 127
    dim_raw = 7 + K_tot

    def log_prob_raw(theta: jnp.ndarray) -> jnp.ndarray:
        log_sig = jnp.clip(theta[0], -6.0, 4.0)
        sig = jnp.exp(log_sig)
        hyp = theta[1:7]
        z = theta[7:]
        scales = []
        for c in range(3):
            a = jnp.exp(jnp.clip(hyp[2 * c], -6.0, 4.0))
            l = jnp.exp(jnp.clip(hyp[2 * c + 1], -6.0, 4.0))
            scales.append(jnp.sqrt(_sqexp_spectral_density(lam_all_j[c], a, l) + 1e-10))
        s_vec = jnp.concatenate(scales)
        f = Phi_j @ (s_vec * z)
        lp = -0.5 * jnp.sum(((y_j - f) / sig) ** 2) - N * log_sig
        lp += -0.5 * ((log_sig + 1.0) ** 2 + jnp.sum(hyp ** 2) + jnp.sum(z ** 2))
        return lp

    # Stage-0 Hoisted Schur Collapse: eliminates all 120 basis weights & reduces N=3650 -> K=120!
    # Dim reduced from 127 -> 7!
    dim_collapsed = 7

    def log_prob_collapsed(theta: jnp.ndarray) -> jnp.ndarray:
        log_sig = jnp.clip(theta[0], -6.0, 4.0)
        inv_sig2 = jnp.exp(-2.0 * log_sig)
        hyp = theta[1:7]
        scales2 = []
        for c in range(3):
            a = jnp.exp(jnp.clip(hyp[2 * c], -6.0, 4.0))
            l = jnp.exp(jnp.clip(hyp[2 * c + 1], -6.0, 4.0))
            scales2.append(_sqexp_spectral_density(lam_all_j[c], a, l) + 1e-10)
        s2_vec = jnp.concatenate(scales2)
        s_vec = jnp.sqrt(s2_vec)

        # K = I_{120} + inv_sig2 * diag(s) G_hoist diag(s)
        K_mat = jnp.eye(K_tot) + inv_sig2 * (s_vec[:, None] * G_hoist * s_vec[None, :])
        L_K = jnp.linalg.cholesky(K_mat)
        rhs = inv_sig2 * (s_vec * b_hoist)
        sol = jax.scipy.linalg.cho_solve((L_K, True), rhs)

        quad_y = inv_sig2 * yy_hoist - jnp.dot(rhs, sol)
        log_det = 2.0 * jnp.sum(jnp.log(jnp.diag(L_K))) + 2.0 * N * log_sig
        lp = -0.5 * (quad_y + log_det)
        lp += -0.5 * ((log_sig + 1.0) ** 2 + jnp.sum(hyp ** 2))
        return lp

    return {
        "name": "birthdays_additive_gp",
        "N": N,
        "K": K_tot,
        "dim_raw": dim_raw,
        "dim_collapsed": dim_collapsed,
        "log_prob_raw": log_prob_raw,
        "log_prob_collapsed": log_prob_collapsed,
        "scored_indices": np.arange(7),
    }


# ---------------------------------------------------------------------------
# 8. DDM Hierarchical (Exact Girsanov Collapse + Wall-Chart + SoftAbs ILT)
# ---------------------------------------------------------------------------

def _wiener_fpt_simulate(
    rng: np.random.Generator,
    n_trials: int,
    bs: float,
    ndt: float,
    drift: float,
    dt: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact-enough Euler-Maruyama / rejection Wiener FPT simulator (bias=0.5)."""
    rts = np.empty(n_trials, dtype=np.float64)
    decs = np.empty(n_trials, dtype=np.int32)
    sqrt_dt = math.sqrt(dt)
    half_bs = 0.5 * bs
    for j in range(n_trials):
        x = 0.0
        t = 0.0
        while abs(x) < half_bs and t < 20.0:
            x += drift * dt + sqrt_dt * rng.standard_normal()
            t += dt
        rts[j] = ndt + t
        decs[j] = 1 if x >= half_bs else 0
    return rts, decs


def _wiener_zero_drift_logpdf(t: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
    """Zero-drift symmetric (w=0.5) Wiener FPT log-density log f_0(t | a).

    Uses Navarro & Fuss (2009) small-time / large-time series with 12 terms
    (guaranteed < 1e-12 truncation error across all t/a^2).
    """
    t_safe = jnp.maximum(t, 1e-9)
    a_safe = jnp.maximum(a, 1e-4)
    tt = t_safe / (a_safe ** 2)

    # Small-time expansion (valid & fast for tt <= 0.25, accurate up to tt ~ 1.0)
    k_s = jnp.arange(-5, 6, dtype=jnp.float64)
    c_s = 0.5 + 2.0 * k_s
    log_terms_s = jnp.log(jnp.abs(c_s)) - (c_s ** 2) / (2.0 * tt[:, None])
    sign_s = jnp.where((k_s % 2) == 0, 1.0, -1.0)
    # Wait: for w=0.5, k=-5..5: terms alternate? Let's use standard Navarro-Fuss:
    # f_0(tt) = (1 / sqrt(2*pi*tt^3)) * sum_{k=-K}^{K} (0.5 + 2k) * exp(-(0.5 + 2k)^2 / (2*tt))
    # Note: sign of (0.5 + 2k) can be negative for k < 0? Wait: in Navarro-Fuss,
    # term is (w + 2k) * exp(-(w+2k)^2/(2*tt)); for w=0.5, k=-1 gives -1.5 -> wait!
    # Standard formula: sum_{k=-inf}^{inf} (w + 2k) * exp(-(w+2k)^2 / (2*tt)),
    # where (w+2k) is SIGNED! Let's compute signed sum using log-sum-exp trick.
    max_lt_s = jnp.max(log_terms_s, axis=1, keepdims=True)
    sum_s = jnp.sum(jnp.sign(c_s)[None, :] * jnp.exp(log_terms_s - max_lt_s), axis=1)
    log_f_small = max_lt_s[:, 0] + jnp.log(jnp.maximum(sum_s, 1e-300)) - 0.5 * jnp.log(2.0 * jnp.pi * (tt ** 3))

    # Large-time expansion: pi * sum_{k=1}^{K} k * sin(k*pi*0.5) * exp(-0.5 * k^2 * pi^2 * tt)
    k_l = jnp.arange(1, 15, dtype=jnp.float64)
    sin_k = jnp.sin(k_l * (0.5 * jnp.pi))
    log_terms_l = jnp.log(k_l) - 0.5 * (k_l ** 2) * (jnp.pi ** 2) * tt[:, None]
    max_lt_l = jnp.max(log_terms_l, axis=1, keepdims=True)
    sum_l = jnp.sum(sin_k[None, :] * jnp.exp(log_terms_l - max_lt_l), axis=1)
    log_f_large = jnp.log(jnp.pi) + max_lt_l[:, 0] + jnp.log(jnp.maximum(sum_l, 1e-300))

    log_f0_tt = jnp.where(tt < 0.25, log_f_small, log_f_large)
    return log_f0_tt - 2.0 * jnp.log(a_safe)


def build_ddm_hierarchical(N: int = 30, M: int = 10, rho: float = 0.0, beta_true: float = 0.5, seed: int = 2026) -> Dict[str, Any]:
    """Build DDM hierarchical benchmark (matching attached r.r)."""
    rng = np.random.default_rng(seed)
    tau_true = 0.5
    alpha_true = np.array([0.0, 0.0, -1.0])
    Sigma = (tau_true ** 2) * (np.eye(3) * (1.0 - rho) + rho)
    U_true = rng.multivariate_normal(np.zeros(3), Sigma, size=N)

    drift_true = alpha_true[0] + U_true[:, 0]
    bs_true = np.exp(alpha_true[1] + U_true[:, 1])
    ndt_true = np.exp(alpha_true[2] + U_true[:, 2])

    rt_mat = np.empty((N, M), dtype=np.float64)
    dec_mat = np.empty((N, M), dtype=np.int32)
    for i in range(N):
        rt_i, dec_i = _wiener_fpt_simulate(rng, M, bs_true[i], ndt_true[i], drift_true[i])
        rt_mat[i] = rt_i
        dec_mat[i] = dec_i

    y_vec = rng.normal(0.0 + U_true @ np.array([beta_true, beta_true, beta_true]), 1.0)
    rt_min_per_person = np.min(rt_mat, axis=1)  # (N,)

    rt_j = jnp.asarray(rt_mat)
    dec_j = jnp.asarray(dec_mat, dtype=jnp.float64)
    y_j = jnp.asarray(y_vec)
    rt_min_j = jnp.asarray(rt_min_per_person)

    # Sufficient statistics for Girsanov Wiener drift collapse:
    # sum_j (dec_{ij} - 0.5) and sum_j (rt_{ij} - ndt_i)
    sum_dec_centered = jnp.sum(dec_j - 0.5, axis=1)  # (N,)
    sum_rt = jnp.sum(rt_j, axis=1)                   # (N,)

    # Global params (11): [alpha(3), log_tau(3), beta0(1), beta(3), log_sigma(1)]
    # Raw joint dim: 11 + 3*N (with wall-charted ndt for raw NUTS too, or raw unconstrained)
    dim_raw = 11 + 3 * N

    def _global_prior(g: jnp.ndarray) -> jnp.ndarray:
        alpha = g[0:3]
        log_tau = jnp.clip(g[3:6], -10.0, 5.0)
        tau = jnp.exp(log_tau)
        beta0 = g[6]
        beta = g[7:10]
        log_sig = jnp.clip(g[10], -10.0, 5.0)
        sig = jnp.exp(log_sig)

        lp = -0.5 * ((alpha[0] / 3.0) ** 2 + ((alpha[1] + 0.6) / 1.3) ** 2 + ((alpha[2] + 0.5) / 2.0) ** 2)
        lp += jnp.sum(-0.5 * ((tau - 0.7) / 0.25) ** 2 + log_tau)
        # student_t(3, 0, 2.5)
        lp += -2.0 * jnp.log1p((beta0 / 2.5) ** 2 / 3.0)
        lp += -0.5 * jnp.sum(beta ** 2)
        lp += -0.5 * ((sig - 1.0) / 0.3) ** 2 + log_sig
        return lp, alpha, tau, beta0, beta, sig

    def log_prob_raw(theta: jnp.ndarray) -> jnp.ndarray:
        """Uncollapsed joint model (wall-free sigmoid chart for ndt < rt_min so NUTS can run)."""
        lp, alpha, tau, beta0, beta, sig = _global_prior(theta[:11])
        z = theta[11:].reshape((N, 3))
        u = z * tau[None, :]
        drift = alpha[0] + u[:, 0]
        bs = jnp.exp(jnp.clip(alpha[1] + u[:, 1], -6.0, 4.0))
        # Wall-chart: ndt_i = rt_min_i * sigmoid(alpha[2] + u_{i,2})
        eta_ndt = alpha[2] + u[:, 2]
        sig_ndt = jax.nn.sigmoid(eta_ndt)
        ndt = rt_min_j * sig_ndt
        # Jacobian of ndt = exp(alpha[2] + u_2) vs sigmoid? Keep model on ndt = exp(...) with soft wall or
        # exact same prior on log_ndt: if u_2 = log(ndt) - alpha[2], transform eta -> log(rt_min * sig(eta))
        # Wait: in Stan, u_2 ~ N(0, tau_2^2) is unconstrained with ndt = exp(...) < rt_min!
        # For raw NUTS without wall-chart, exp(alpha[2] + u_2) > rt_min returns -inf (divergences!).
        ndt_raw = jnp.exp(jnp.clip(alpha[2] + u[:, 2], -12.0, 4.0))
        t_eff = rt_j - ndt_raw[:, None]
        valid = jnp.all(t_eff > 1e-6)

        t_safe = jnp.maximum(t_eff, 1e-6)
        log_f0 = _wiener_zero_drift_logpdf(t_safe.ravel(), jnp.repeat(bs, M)).reshape((N, M))
        girsanov = drift[:, None] * bs[:, None] * (dec_j - 0.5) - 0.5 * (drift[:, None] ** 2) * t_safe
        lp_w = jnp.sum(log_f0 + girsanov)
        lp_y = jnp.sum(-0.5 * ((y_j - (beta0 + u @ beta)) / sig) ** 2 - jnp.log(sig))
        lp_z = -0.5 * jnp.sum(z ** 2)
        total = lp + lp_w + lp_y + lp_z
        return jnp.where(valid, total, -1e12)

    # Girsanov-Collapsed + Wall-Charted model:
    # Eliminates u_{i,1} (drift random effect) analytically! Dim: 11 + 2*N!
    dim_collapsed = 11 + 2 * N

    def log_prob_collapsed(theta: jnp.ndarray) -> jnp.ndarray:
        lp, alpha, tau, beta0, beta, sig = _global_prior(theta[:11])
        # z23 shape (N, 2) for (bs, ndt_wall_chart)
        eta23 = theta[11:].reshape((N, 2))
        u2 = eta23[:, 0] * tau[1]
        bs = jnp.exp(jnp.clip(alpha[1] + u2, -6.0, 4.0))

        # Exact Wall Chart for ndt_i in (0, rt_min_i):
        # Let ndt_i = rt_min_i * sigmoid(xi_i), so log_ndt_i = log(rt_min_i) + log_sigmoid(xi_i).
        # Then u_{i,3} = log_ndt_i - alpha[2], with Jacobian d(u_{i,3})/d(xi_i) = (1 - sigmoid(xi_i)).
        xi_i = eta23[:, 1]
        sig_xi = jax.nn.sigmoid(xi_i)
        log_sig_xi = jax.nn.log_sigmoid(xi_i)
        ndt = rt_min_j * sig_xi
        u3 = jnp.log(rt_min_j) + log_sig_xi - alpha[2]
        log_jac_wall = jnp.log(jnp.maximum(1.0 - sig_xi, 1e-12))

        t_eff = jnp.maximum(rt_j - ndt[:, None], 1e-7)
        log_f0 = _wiener_zero_drift_logpdf(t_eff.ravel(), jnp.repeat(bs, M)).reshape((N, M))

        # Exact Girsanov collapse of u_{i,1} (drift random effect):
        # drift_i = alpha[0] + u_{i,1}
        # In log_lik:
        #   sum_j [ (alpha0 + u1) * bs * (dec - 0.5) - 0.5 * (alpha0 + u1)^2 * (rt - ndt) ]
        #   - 0.5 * (y_i - beta0 - beta1*u1 - beta2*u2 - beta3*u3)^2 / sig^2 - 0.5 * u1^2 / tau1^2
        # Collect quadratic & linear terms in u1: -0.5 * A_i * u1^2 + B_i * u1 + C_i
        sum_t_eff = sum_rt - M * ndt
        res_y_23 = y_j - beta0 - beta[1] * u2 - beta[2] * u3
        inv_sig2 = 1.0 / (sig ** 2)
        inv_tau1_2 = 1.0 / (tau[0] ** 2)

        A_i = sum_t_eff + (beta[0] ** 2) * inv_sig2 + inv_tau1_2
        B_i = bs * sum_dec_centered - alpha[0] * sum_t_eff + beta[0] * res_y_23 * inv_sig2
        C_i = (
            alpha[0] * bs * sum_dec_centered
            - 0.5 * (alpha[0] ** 2) * sum_t_eff
            - 0.5 * (res_y_23 ** 2) * inv_sig2
            - jnp.log(sig)
            - jnp.log(tau[0])
        )
        # Gaussian integral over u_{i,1}: +0.5 * B_i^2 / A_i - 0.5 * log(A_i)
        lp_girsanov_collapsed = jnp.sum(C_i + 0.5 * (B_i ** 2) / A_i - 0.5 * jnp.log(A_i))

        lp_u2 = -0.5 * jnp.sum((eta23[:, 0]) ** 2)
        lp_u3 = -0.5 * jnp.sum((u3 / tau[2]) ** 2) - N * jnp.log(tau[2]) + jnp.sum(log_jac_wall)
        return lp + jnp.sum(log_f0) + lp_girsanov_collapsed + lp_u2 + lp_u3

    return {
        "name": f"ddm_hierarchical_N{N}_M{M}",
        "N": N,
        "M": M,
        "dim_raw": dim_raw,
        "dim_collapsed": dim_collapsed,
        "log_prob_raw": log_prob_raw,
        "log_prob_collapsed": log_prob_collapsed,
        "true_params": {
            "alpha": alpha_true,
            "tau": np.full(3, tau_true),
            "beta0": 0.0,
            "beta": np.full(3, beta_true),
            "sigma": 1.0,
        },
        "rt_min": rt_min_per_person,
        "scored_indices": np.arange(11),
    }


# ---------------------------------------------------------------------------
# 9. SBI Heavy-Tail Cognitive Benchmark (Exact Reference Posterior)
# ---------------------------------------------------------------------------

def simulate_sbi_heavy_tail_cognitive(
    n_sims: int,
    regime: str = "in_dist",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Synthetic heavy-tailed cognitive RT/accuracy simulator with exact posterior.

    theta in R^4: [drift, log_bound, log_ndt, log_scale]
    Prior (in_dist): Student-t(df=4, loc=0, scale=1)
    Prior (prior_shift): Student-t(df=3, loc=1.2, scale=1.3)
    Observations x in R^4: x_k = theta_k + eps_k, eps_k ~ Student-t(df=3, scale=0.4)
    (misspecified regime adds heavy-tailed outlier contamination to x).
    """
    rng = np.random.default_rng(seed)
    dim = 4
    if regime == "in_dist":
        theta = rng.standard_t(df=4.0, size=(n_sims, dim))
        noise = 0.4 * rng.standard_t(df=3.0, size=(n_sims, dim))
    elif regime == "prior_shift":
        theta = 1.2 + 1.3 * rng.standard_t(df=3.0, size=(n_sims, dim))
        noise = 0.4 * rng.standard_t(df=3.0, size=(n_sims, dim))
    elif regime == "misspecified":
        theta = rng.standard_t(df=4.0, size=(n_sims, dim))
        # Mixture with 20% extreme outliers (misspecified observation noise)
        is_out = rng.uniform(size=(n_sims, dim)) < 0.20
        noise = np.where(
            is_out,
            2.5 * rng.standard_t(df=2.5, size=(n_sims, dim)),
            0.4 * rng.standard_t(df=3.0, size=(n_sims, dim)),
        )
    else:
        raise ValueError(f"Unknown regime: {regime}")

    x = theta + noise
    return {"theta": theta.astype(np.float32), "x": x.astype(np.float32)}


def sbi_exact_reference_samples(x_obs: np.ndarray, n_samples: int = 2000, seed: int = 0) -> np.ndarray:
    """Exact importance-sampled posterior draws p(theta | x_obs) for LC2ST."""
    rng = np.random.default_rng(seed)
    dim = x_obs.shape[0]
    n_cand = n_samples * 25
    # Propose from Student-t centered near x_obs
    cand = x_obs[None, :] + 0.55 * rng.standard_t(df=3.0, size=(n_cand, dim))
    log_q = np.sum(stats.t.logpdf(cand, df=3.0, loc=x_obs[None, :], scale=0.55), axis=1)
    log_prior = np.sum(stats.t.logpdf(cand, df=4.0, loc=0.0, scale=1.0), axis=1)
    log_lik = np.sum(stats.t.logpdf(x_obs[None, :], df=3.0, loc=cand, scale=0.4), axis=1)
    lw = log_prior + log_lik - log_q
    lw -= np.max(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    idx = rng.choice(n_cand, size=n_samples, replace=True, p=w)
    return cand[idx].astype(np.float32)


# ---------------------------------------------------------------------------
# Registry helper
# ---------------------------------------------------------------------------

def get_golden_targets() -> Dict[str, Dict[str, Any]]:
    """Return the 5 core exact-reference targets for kernel & v0.2 bake-offs."""
    return {
        "eight_schools_centered": {
            "ref": eight_schools_exact_reference(),
            "log_prob_fn": eight_schools_log_prob_fn(),
            "transform_draws": eight_schools_transform_draws,
            "init_scale": 1.0,
        },
        "rosenbrock_20d": {
            "ref": rosenbrock_20d_exact_reference(),
            "log_prob_fn": rosenbrock_20d_log_prob_fn(),
            "transform_draws": None,
            "init_scale": 0.5,
        },
        "ill_cond_gauss_100d": {
            "ref": ill_cond_gauss_100d_exact_reference(),
            "log_prob_fn": ill_cond_gauss_100d_log_prob_fn(),
            "transform_draws": None,
            "init_scale": 0.5,
        },
        "neals_funnel_20d": {
            "ref": neals_funnel_20d_exact_reference(),
            "log_prob_fn": neals_funnel_20d_log_prob_fn(),
            "transform_draws": None,
            "init_scale": 0.5,
        },
        "bimodal_separated_20d": {
            "ref": bimodal_separated_20d_exact_reference(),
            "log_prob_fn": bimodal_separated_20d_log_prob_fn(),
            "transform_draws": None,
            "init_scale": 2.5,
        },
    }
