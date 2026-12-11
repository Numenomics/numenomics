//! Exact $\pi$-invariant hierarchical, barycentric, and involutive-symmetry transforms.
//!
//! Zero-magic-number design:
//! * [`FunnelTransform`] — exact 2-level triangular diffeomorphism $T : \mathbb{R}^d \to \mathbb{R}^d$
//!   with exact Jacobian $\ln|\det DT(z)| = \sum_j a_j (z_{p(j)} - \bar{x}_{p(j)})$, fitted
//!   exclusively from measured pilot draws via a Bonferroni-corrected $F$-test at user price
//!   [`crate::laws::UserContract::alpha`].
//! * [`BarycentricOrtho`] — exact Helmert / sum-to-zero orthogonalization ($Q \in O(K)$,
//!   $|\det Q| = 1$, $\ln|\det Q| = 0$) for ordered cutpoints and crossed random-effect blocks.
//! * [`asis_interweave_step`] — exact Yu & Meng (2011) Ancillarity–Sufficiency
//!   Interweaving Strategy (ASIS) step between centered and noncentered parameterizations.
//! * [`involutive_symmetry_mh`] — exact unit-Jacobian involutive MH move ($S^2 = I$,
//!   $|\det DS| = 1$) for BNN neuron sign-flips and hidden-unit permutations.

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::Substream;

use crate::num::lgamma;
use crate::target::Target;

/// Regularized incomplete beta function `I_x(a, b)` via Lentz's continued fraction
/// (Numerical Recipes / DLMF 8.17.22), exact to ~1e-13 for `a, b > 0, x in [0, 1]`.
fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = log_bt.exp();
    let cf = |x: f64, a: f64, b: f64| -> f64 {
        let tiny = 1e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = (1.0 - qab * x / qap).recip();
        if d.abs() < tiny {
            d = tiny;
        }
        let mut h = d;
        for m in 1..=200 {
            let mf = f64::from(m);
            let m2 = 2.0 * mf;
            let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = d.recip();
            h *= d * c;
            let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = d.recip();
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-13 {
                break;
            }
        }
        h
    };
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * cf(x, a, b) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * cf(1.0 - x, b, a) / b).clamp(0.0, 1.0)
    }
}

/// Exact finite-sample upper `alpha_tail` quantile of `F(1, df2)`:
/// `P(F(1, df2) >= f) = I_{df2 / (df2 + f)}(df2 / 2, 1 / 2) = alpha_tail`.
pub fn f1_upper_quantile(df2: f64, alpha_tail: f64) -> f64 {
    let df2 = df2.max(1.0);
    let target = alpha_tail.clamp(1e-15, 0.5);
    let a = 0.5 * df2;
    let b = 0.5;
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..80 {
        let mid = f64::midpoint(lo, hi);
        if reg_incomplete_beta(mid, a, b) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x = f64::midpoint(lo, hi);
    df2 * (1.0 - x) / x.max(f64::MIN_POSITIVE)
}

/// A single child edge $p \to j$ in a 2-level [`FunnelTransform`]:
/// $x_j = c_j + \beta_j z_p + \exp(a_j (z_p - \bar{x}_p)) z_j$.
#[derive(Clone, Debug, PartialEq)]
pub struct FunnelEdge {
    /// Child coordinate index $j$.
    pub child: usize,
    /// Root/parent coordinate index $p$.
    pub parent: usize,
    /// Parent sample mean $\bar{x}_p$ (centering point).
    pub parent_mean: f64,
    /// Conditional linear intercept $c_j = \bar{x}_j - \beta_j \bar{x}_p$.
    pub intercept: f64,
    /// Conditional linear slope $\beta_j = \mathrm{Cov}(x_p, x_j) / \mathrm{Var}(x_p)$.
    pub linear_slope: f64,
    /// Log-scale funnel slope $a_j$.
    pub log_scale_slope: f64,
}

/// Exact 2-level triangular diffeomorphism $T : \mathbb{R}^d \to \mathbb{R}^d$
/// mapping whitened/de-funneled coordinates $z$ to target coordinates $x = T(z)$.
#[derive(Clone, Debug, PartialEq)]
pub struct FunnelTransform {
    /// Ambient dimension $d$.
    pub dim: usize,
    /// Edges indexed by child (each child appears at most once; parents never appear as children).
    pub edges: Vec<FunnelEdge>,
    /// Lookup from coordinate $j$ to edge index in `edges`, if $j$ is a child.
    child_edge: Vec<Option<usize>>,
}

impl FunnelTransform {
    /// Identity transform on $\mathbb{R}^d$.
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            edges: Vec::new(),
            child_edge: vec![None; dim],
        }
    }

    /// Construct a [`FunnelTransform`] from explicit edges, filtering out any edge whose
    /// parent is also a child so the 2-level DAG property (triangularity) holds by construction.
    pub fn from_edges(dim: usize, raw_edges: Vec<FunnelEdge>) -> Self {
        let mut is_child = vec![false; dim];
        for e in &raw_edges {
            if e.child < dim && e.parent < dim && e.child != e.parent {
                is_child[e.child] = true;
            }
        }
        let mut edges = Vec::new();
        let mut child_edge = vec![None; dim];
        for e in raw_edges {
            if e.child < dim
                && e.parent < dim
                && e.child != e.parent
                && !is_child[e.parent]
                && child_edge[e.child].is_none()
                && e.parent_mean.is_finite()
                && e.intercept.is_finite()
                && e.linear_slope.is_finite()
                && e.log_scale_slope.is_finite()
            {
                let idx = edges.len();
                child_edge[e.child] = Some(idx);
                edges.push(e);
            }
        }
        Self {
            dim,
            edges,
            child_edge,
        }
    }

    /// Fit a [`FunnelTransform`] from measured pilot draws `draws` ($N \times d$) using a
    /// Bonferroni-corrected $F$-test at significance level `alpha` (zero magic numbers).
    pub fn fit_from_draws(dim: usize, draws: &[Vec<f64>], alpha: f64) -> Self {
        let n = draws.len();
        if dim < 2 || n < 8 {
            return Self::identity(dim);
        }
        let nf = n as f64;
        let mut mean = vec![0.0_f64; dim];
        for d in draws {
            if d.len() != dim || d.iter().any(|v| !v.is_finite()) {
                return Self::identity(dim);
            }
            for j in 0..dim {
                mean[j] += d[j];
            }
        }
        for m in &mut mean {
            *m /= nf;
        }

        let mut var = vec![0.0_f64; dim];
        for d in draws {
            for j in 0..dim {
                let dj = d[j] - mean[j];
                var[j] += dj * dj;
            }
        }
        for v in &mut var {
            *v /= (nf - 1.0).max(1.0);
        }

        // Exact finite-sample Bonferroni-corrected F(1, n - 2) upper quantile at level alpha.
        let n_pairs = (dim * (dim - 1)).max(1) as f64;
        let alpha_bonf = (alpha / n_pairs).clamp(1e-12, 0.5);
        let f_crit = f1_upper_quantile(nf - 2.0, alpha_bonf);

        // For each coordinate j, find the strongest statistically significant scale parent s.
        let mut best_for_child: Vec<Option<(f64, FunnelEdge)>> = vec![None; dim];
        let mut resid = vec![0.0_f64; n];
        let mut log_r = vec![0.0_f64; n];

        for j in 0..dim {
            if var[j] <= 1e-24 {
                continue;
            }
            for s in 0..dim {
                if s == j || var[s] <= 1e-24 {
                    continue;
                }
                let mut cov_sj = 0.0_f64;
                for d in draws {
                    cov_sj += (d[s] - mean[s]) * (d[j] - mean[j]);
                }
                cov_sj /= nf - 1.0;
                let beta = cov_sj / var[s];
                let intercept = mean[j] - beta * mean[s];

                let mut var_r = 0.0_f64;
                for (k, d) in draws.iter().enumerate() {
                    let r = d[j] - (intercept + beta * d[s]);
                    resid[k] = r;
                    var_r += r * r;
                }
                var_r /= nf - 1.0;
                let v_floor = (var_r / nf).max(1e-30);

                let mut mean_y = 0.0_f64;
                for k in 0..n {
                    let y = 0.5 * (resid[k] * resid[k] + v_floor).ln();
                    log_r[k] = y;
                    mean_y += y;
                }
                mean_y /= nf;

                let mut cov_sy = 0.0_f64;
                let mut var_y = 0.0_f64;
                for k in 0..n {
                    let ds = draws[k][s] - mean[s];
                    let dy = log_r[k] - mean_y;
                    cov_sy += ds * dy;
                    var_y += dy * dy;
                }
                cov_sy /= nf - 1.0;
                var_y /= nf - 1.0;
                if var_y <= 1e-24 {
                    continue;
                }

                let r2 = ((cov_sy * cov_sy) / (var[s] * var_y)).clamp(0.0, 0.999_999);
                let f_stat = (nf - 2.0) * r2 / (1.0 - r2);
                let a = cov_sy / var[s];
                if f_stat > f_crit && a.is_finite() && a.abs() > 1e-6 {
                    let replace = best_for_child[j]
                        .as_ref()
                        .is_none_or(|(best_f, _)| f_stat > *best_f);
                    if replace {
                        best_for_child[j] = Some((
                            f_stat,
                            FunnelEdge {
                                child: j,
                                parent: s,
                                parent_mean: mean[s],
                                intercept,
                                linear_slope: beta,
                                log_scale_slope: a,
                            },
                        ));
                    }
                }
            }
        }

        // Enforce 2-level DAG: if a node is both a strong parent and a child, keep it as a
        // root (since scale hyperparameters are roots of the hierarchical graph).
        let mut is_parent = vec![false; dim];
        for (_, e) in best_for_child.iter().flatten() {
            is_parent[e.parent] = true;
        }
        let mut edges = Vec::new();
        for (j, item) in best_for_child.into_iter().enumerate() {
            if !is_parent[j]
                && let Some((_, e)) = item
            {
                edges.push(e);
            }
        }
        Self::from_edges(dim, edges)
    }

    /// Number of active funnel edges.
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// Forward map $x = T(z)$ and exact $\ln|\det DT(z)|$.
    pub fn forward(&self, z: &[f64], x_out: &mut [f64]) -> f64 {
        x_out.copy_from_slice(z);
        let mut log_det = 0.0_f64;
        for e in &self.edges {
            let zp = z[e.parent];
            let exponent = e.log_scale_slope * (zp - e.parent_mean);
            let scale = exponent.exp();
            if !scale.is_finite() || scale <= 0.0 {
                return f64::NEG_INFINITY;
            }
            x_out[e.child] = e.intercept + e.linear_slope * zp + scale * z[e.child];
            log_det += exponent;
        }
        log_det
    }

    /// Inverse map $z = T^{-1}(x)$.
    pub fn inverse(&self, x: &[f64], z_out: &mut [f64]) {
        z_out.copy_from_slice(x);
        for e in &self.edges {
            let xp = x[e.parent];
            let exponent = -e.log_scale_slope * (xp - e.parent_mean);
            let inv_scale = exponent.exp();
            z_out[e.child] = inv_scale * (x[e.child] - e.intercept - e.linear_slope * xp);
        }
    }

    /// Pull back gradient $g_x = \nabla_x \ln \pi(x)$ at $x = T(z)$ to
    /// $g_z = \nabla_z (\ln \pi(T(z)) + \ln|\det DT(z)|)$.
    pub fn pullback_grad(&self, z: &[f64], grad_x: &[f64], grad_z: &mut [f64]) {
        grad_z.copy_from_slice(grad_x);
        for e in &self.edges {
            let zp = z[e.parent];
            let exponent = e.log_scale_slope * (zp - e.parent_mean);
            let scale = exponent.exp();
            let gx_c = grad_x[e.child];
            grad_z[e.child] = scale * gx_c;
            grad_z[e.parent] += (e.linear_slope + e.log_scale_slope * scale * z[e.child]) * gx_c
                + e.log_scale_slope;
        }
    }
}

/// A [`Target`] wrapped by an exact [`FunnelTransform`] $x = T(z)$.
#[derive(Debug)]
pub struct FunnelTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    transform: FunnelTransform,
}

impl<'a, T: Target + ?Sized> FunnelTarget<'a, T> {
    /// Wrap `inner` with `transform`.
    pub fn new(inner: &'a T, transform: FunnelTransform) -> Self {
        Self { inner, transform }
    }

    /// Access the underlying transform.
    pub fn transform(&self) -> &FunnelTransform {
        &self.transform
    }
}

impl<T: Target + ?Sized> Target for FunnelTarget<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let mut x = vec![0.0_f64; z.len()];
        let log_det = self.transform.forward(z, &mut x);
        if !log_det.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lp = self.inner.log_density(&x);
        if lp.is_finite() {
            lp + log_det
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let d = z.len();
        let mut x = vec![0.0_f64; d];
        let log_det = self.transform.forward(z, &mut x);
        if !log_det.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut gx = vec![0.0_f64; d];
        let lp = self.inner.log_density_grad(&x, &mut gx);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.transform.pullback_grad(z, &gx, grad);
        lp + log_det
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Exact Helmert / barycentric orthogonalization $Q \in O(K)$ for a $K$-element block
/// (e.g. ordinal cutpoints or crossed random-effect levels).
///
/// The first coordinate is the block mean $\bar{\kappa} = \frac{1}{\sqrt{K}}\sum_{i=1}^K \kappa_i$,
/// and the remaining $K-1$ coordinates are orthonormal Helmert contrasts. Since $Q \in O(K)$,
/// $|\det Q| = 1$ and $\ln|\det Q| = 0$ identically.
#[derive(Clone, Debug)]
pub struct BarycentricOrtho {
    /// Block size $K$.
    pub k: usize,
    /// Orthonormal $K \times K$ Helmert matrix $Q$ (row-major).
    q: Vec<f64>,
}

impl BarycentricOrtho {
    /// Build the exact $K \times K$ Helmert orthogonal matrix ($Q^T Q = I_K$, $|\det Q| = 1$).
    pub fn new(k: usize) -> Self {
        let mut q = vec![0.0_f64; k * k];
        if k == 0 {
            return Self { k, q };
        }
        let inv_sqrt_k = 1.0 / (k as f64).sqrt();
        for j in 0..k {
            q[j] = inv_sqrt_k;
        }
        for i in 1..k {
            let denom = ((i * (i + 1)) as f64).sqrt();
            for j in 0..i {
                q[i * k + j] = 1.0 / denom;
            }
            q[i * k + i] = -(i as f64) / denom;
        }
        Self { k, q }
    }

    /// Map $z \in \mathbb{R}^K \mapsto \kappa = Q^T z$ (unit Jacobian).
    pub fn forward(&self, z: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for i in 0..self.k {
            let zi = z[i];
            for j in 0..self.k {
                out[j] += self.q[i * self.k + j] * zi;
            }
        }
    }

    /// Inverse map $\kappa \mapsto z = Q \kappa$.
    pub fn inverse(&self, kappa: &[f64], out: &mut [f64]) {
        for i in 0..self.k {
            let mut s = 0.0_f64;
            for j in 0..self.k {
                s += self.q[i * self.k + j] * kappa[j];
            }
            out[i] = s;
        }
    }
}

/// Exact Yu & Meng (2011) ASIS interweaving step on a centered/noncentered pair
/// $(\mu, \tau, \theta_{1..J})$:
/// 1. Map $\theta_j \mapsto \tilde{\theta}_j = (\theta_j - \mu)/\tau$ (exact bijection).
/// 2. Propose $(\mu', \log\tau')$ while holding $\tilde{\theta}$ fixed, accepting with exact
///    MH ratio $\pi(\mu', \tau', \mu' + \tau'\tilde{\theta}) (\tau')^J / (\pi(\mu, \tau, \theta) \tau^J)$.
///
/// Since $(\mu, \log\tau, \tilde{\theta}) \leftrightarrow (\mu, \log\tau, \theta)$ is an exact
/// diffeomorphism with Jacobian $\tau^J$, any $\tilde{\pi}$-invariant kernel on $(\mu, \log\tau)$
/// given $\tilde{\theta}$ is exactly $\pi$-invariant.
pub fn asis_interweave_step<F>(
    target: &F,
    state: &mut [f64],
    mu_idx: usize,
    log_tau_idx: usize,
    theta_indices: &[usize],
    step_scale: f64,
    rng: &mut Substream,
) -> bool
where
    F: Target + ?Sized,
{
    let j_cnt = theta_indices.len() as f64;
    let mu = state[mu_idx];
    let lt = state[log_tau_idx];
    let tau = lt.exp();
    if !tau.is_finite() || tau <= 0.0 {
        return false;
    }

    let z_tilde: Vec<f64> = theta_indices
        .iter()
        .map(|&idx| (state[idx] - mu) / tau)
        .collect();

    let lp_cur = target.log_density(state);
    if !lp_cur.is_finite() {
        return false;
    }

    let z = crate::sampling::std_normal_vec(rng, 2);
    let mu_prop = mu + step_scale * z[0];
    let lt_prop = lt + step_scale * z[1];
    let tau_prop = lt_prop.exp();
    if !tau_prop.is_finite() || tau_prop <= 0.0 {
        return false;
    }

    let mut prop = state.to_vec();
    prop[mu_idx] = mu_prop;
    prop[log_tau_idx] = lt_prop;
    for (&idx, &zt) in theta_indices.iter().zip(z_tilde.iter()) {
        prop[idx] = mu_prop + tau_prop * zt;
    }

    let lp_prop = target.log_density(&prop);
    if !lp_prop.is_finite() {
        return false;
    }

    let log_acc = (lp_prop - lp_cur) + j_cnt * (lt_prop - lt);
    let u = ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
    if log_acc >= 0.0 || u < log_acc.exp() {
        state.copy_from_slice(&prop);
        true
    } else {
        false
    }
}

/// Exact unit-Jacobian involutive Metropolis–Hastings move $x' = S(x)$ where $S^2 = I$
/// and $|\det DS(x)| = 1$ (e.g. BNN hidden-unit sign flip or neuron permutation).
///
/// Detailed balance holds with acceptance probability $\min(1, \pi(S(x)) / \pi(x))$ whenever
/// $S$ is an involution with unit Jacobian determinant.
pub fn involutive_symmetry_mh<F, S>(
    target: &F,
    state: &mut [f64],
    involution: S,
    rng: &mut Substream,
) -> bool
where
    F: Target + ?Sized,
    S: Fn(&[f64], &mut [f64]),
{
    let lp_cur = target.log_density(state);
    if !lp_cur.is_finite() {
        return false;
    }
    let mut prop = vec![0.0_f64; state.len()];
    involution(state, &mut prop);
    let lp_prop = target.log_density(&prop);
    if !lp_prop.is_finite() {
        return false;
    }
    let log_acc = lp_prop - lp_cur;
    let u = ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
    if log_acc >= 0.0 || u < log_acc.exp() {
        state.copy_from_slice(&prop);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::FnTarget;
    use numenomics_core::rng::PhaseDomain;

    #[test]
    fn funnel_transform_bijection_and_gradient_exact() {
        let ft = FunnelTransform::from_edges(
            4,
            vec![
                FunnelEdge {
                    child: 1,
                    parent: 0,
                    parent_mean: -0.5,
                    intercept: 0.2,
                    linear_slope: 0.7,
                    log_scale_slope: 1.0,
                },
                FunnelEdge {
                    child: 2,
                    parent: 0,
                    parent_mean: -0.5,
                    intercept: -0.1,
                    linear_slope: -0.3,
                    log_scale_slope: 0.8,
                },
            ],
        );
        let z = [-0.2, 1.1, -0.7, 0.4];
        let mut x = [0.0; 4];
        let mut z_rt = [0.0; 4];
        let log_det = ft.forward(&z, &mut x);
        ft.inverse(&x, &mut z_rt);
        for i in 0..4 {
            assert!((z[i] - z_rt[i]).abs() < 1e-12);
        }
        assert!((log_det - (1.0 * 0.3 + 0.8 * 0.3)).abs() < 1e-12);

        // Verify pullback gradient on a non-trivial target via finite differences
        let base = FnTarget::new(
            4,
            |x: &[f64]| -0.5 * (x[0] * x[0] + (x[1] - x[0]).powi(2) + x[2].cos() + x[3] * x[3]),
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0] + (x[1] - x[0]);
                g[1] = -(x[1] - x[0]);
                g[2] = 0.5 * x[2].sin();
                g[3] = -x[3];
                -0.5 * (x[0] * x[0] + (x[1] - x[0]).powi(2) + x[2].cos() + x[3] * x[3])
            },
        );
        let wrapped = FunnelTarget::new(&base, ft);
        let mut g = [0.0; 4];
        let lp = wrapped.log_density_grad(&z, &mut g);
        let eps = 1e-6;
        for i in 0..4 {
            let mut zp = z;
            let mut zm = z;
            zp[i] += eps;
            zm[i] -= eps;
            let fd = (wrapped.log_density(&zp) - wrapped.log_density(&zm)) / (2.0 * eps);
            assert!(
                (g[i] - fd).abs() < 1e-6,
                "coord {i}: analytic={} fd={fd} (lp={lp})",
                g[i]
            );
        }
    }

    #[test]
    fn barycentric_ortho_is_orthogonal() {
        let bo = BarycentricOrtho::new(5);
        let z = [1.2, -0.4, 0.7, -1.1, 0.3];
        let mut k = [0.0; 5];
        let mut z2 = [0.0; 5];
        bo.forward(&z, &mut k);
        bo.inverse(&k, &mut z2);
        let n_z: f64 = z.iter().map(|v| v * v).sum();
        let n_k: f64 = k.iter().map(|v| v * v).sum();
        assert!((n_z - n_k).abs() < 1e-12);
        for i in 0..5 {
            assert!((z[i] - z2[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn involutive_symmetry_preserves_symmetric_target() {
        let target = FnTarget::new(
            2,
            |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        let mut state = [0.7, -1.3];
        let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
        let accepted = involutive_symmetry_mh(
            &target,
            &mut state,
            |s, out| {
                out[0] = -s[0];
                out[1] = -s[1];
            },
            &mut rng,
        );
        assert!(accepted);
        assert!((state[0] + 0.7).abs() < 1e-12);
        assert!((state[1] - 1.3).abs() < 1e-12);
    }

    #[test]
    fn fit_from_draws_detects_eight_schools_funnel() {
        let mut rng = Substream::new(123, PhaseDomain::Production, 0, 0);
        let mut draws = Vec::with_capacity(400);
        for _ in 0..400 {
            let z = crate::sampling::std_normal_vec(&mut rng, 6);
            let mu = 0.5 + 0.3 * z[0];
            let lt = -1.5 + 1.1 * z[1];
            let tau = lt.exp();
            draws.push(vec![
                mu,
                lt,
                mu + tau * z[2],
                mu + tau * z[3],
                mu + tau * z[4],
                mu + tau * z[5],
            ]);
        }
        let ft = FunnelTransform::fit_from_draws(6, &draws, 0.05);
        assert!(
            ft.n_edges() >= 3,
            "expected funnel edges from log_tau (coord 1), got {:?}",
            ft.edges
        );
    }

    /// S1 regression: exact finite-sample `F(1, df2)` upper quantile matches known values
    /// and strictly exceeds the asymptotic chi^2_1 quantile at small `N`.
    #[test]
    fn f1_upper_quantile_matches_exact_small_n_values() {
        // Exact textbook values at alpha = 0.05: F(1, 1) = 161.4476, F(1, 10) = 4.9646,
        // F(1, 1000) ~ 3.8508 (approaching chi^2_1(0.95) = 3.8415).
        let f1 = super::f1_upper_quantile(1.0, 0.05);
        let f10 = super::f1_upper_quantile(10.0, 0.05);
        let f1000 = super::f1_upper_quantile(1000.0, 0.05);
        assert!((f1 - 161.4476).abs() < 1e-2, "F(1,1)={f1}");
        assert!((f10 - 4.9646).abs() < 1e-3, "F(1,10)={f10}");
        assert!((f1000 - 3.8508).abs() < 2e-3, "F(1,1000)={f1000}");
        assert!(f1 > f10 && f10 > f1000 && f1000 > 3.841);
    }

    /// S2 regression: `FunnelTransform::fit_from_draws` detects BOTH negative log-scale
    /// slopes (e.g. log-precision parameterization) AND steep slopes with `|a| > 1.0`.
    #[test]
    fn fit_from_draws_retains_negative_and_steep_slopes() {
        let mut rng = Substream::new(321, PhaseDomain::Production, 0, 0);
        let mut draws = Vec::with_capacity(400);
        for _ in 0..400 {
            let z = crate::sampling::std_normal_vec(&mut rng, 3);
            let s = 0.8 * z[0];
            // Coord 1 has negative slope a = -0.9; coord 2 has steep slope a = 1.6.
            let x1 = (-0.9 * s).exp() * z[1];
            let x2 = (1.6 * s).exp() * z[2];
            draws.push(vec![s, x1, x2]);
        }
        let ft = FunnelTransform::fit_from_draws(3, &draws, 0.05);
        let e1 = ft
            .edges
            .iter()
            .find(|e| e.child == 1 && e.parent == 0)
            .expect("missing negative-slope edge 0 -> 1");
        let e2 = ft
            .edges
            .iter()
            .find(|e| e.child == 2 && e.parent == 0)
            .expect("missing steep-slope edge 0 -> 2");
        assert!(
            e1.log_scale_slope < -0.5,
            "expected negative slope near -0.9, got {}",
            e1.log_scale_slope
        );
        assert!(
            e2.log_scale_slope > 1.05,
            "expected unclipped steep slope > 1.0, got {}",
            e2.log_scale_slope
        );
    }
}
