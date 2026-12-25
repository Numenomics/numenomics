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
/// $x_j = c_j + \beta_j z_p + \beta_{\mu,j}(z_\mu - \bar{x}_\mu) + \exp(a_j (z_p - \bar{x}_p)) z_j$.
#[derive(Clone, Debug, PartialEq)]
pub struct FunnelEdge {
    /// Child coordinate index $j$.
    pub child: usize,
    /// Root/parent scale coordinate index $p$.
    pub parent: usize,
    /// Parent sample mean $\bar{x}_p$ (centering point).
    pub parent_mean: f64,
    /// Conditional linear intercept $c_j = \bar{x}_j - \beta_j \bar{x}_p$.
    pub intercept: f64,
    /// Conditional linear slope $\beta_j = \mathrm{Cov}(x_p, x_j) / \mathrm{Var}(x_p)$.
    pub linear_slope: f64,
    /// Log-scale funnel slope $a_j$.
    pub log_scale_slope: f64,
    /// Optional root location parent $(\mu, \beta_\mu, \bar{x}_\mu)$ for 2-parent
    /// hierarchical blocks $\theta_j \mid \mu, \tau$.
    pub loc_parent: Option<(usize, f64, f64)>,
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
                && e.loc_parent.is_none_or(|(mu, bm, mm)| {
                    mu < dim && mu != e.child && !is_child[mu] && bm.is_finite() && mm.is_finite()
                })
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

        // Transpose and center draws into contiguous column-major layout `cols[j * n + k]`
        // so inner loops operate on contiguous slices with zero pointer chasing.
        let mut cols = vec![0.0_f64; dim * n];
        for (k, d) in draws.iter().enumerate() {
            for j in 0..dim {
                cols[j * n + k] = d[j] - mean[j];
            }
        }
        let mut var = vec![0.0_f64; dim];
        for j in 0..dim {
            let col_j = &cols[j * n..(j + 1) * n];
            let s2: f64 = col_j.iter().map(|&v| v * v).sum();
            var[j] = s2 / (nf - 1.0).max(1.0);
        }

        // Split `alpha` cleanly across the 3 F-test stages (pairwise scale, location-parent,
        // and sibling expansion) so total FWER <= alpha.
        let alpha_stage1 = alpha / 3.0;
        let alpha_loc = alpha / 3.0;
        let alpha_sib = alpha / 3.0;

        // Exact finite-sample Bonferroni-corrected F(1, n - 2) upper quantile at level alpha_stage1.
        let n_pairs = (dim * (dim - 1)).max(1) as f64;
        let alpha_bonf = (alpha_stage1 / n_pairs).clamp(1e-12, 0.5);
        let f_crit = f1_upper_quantile(nf - 2.0, alpha_bonf);

        // For each coordinate j, find the strongest statistically significant scale parent s.
        // Parallelized across `j` via `par_map` (deterministic, WASM-serial with
        // `--no-default-features`) by accumulating squared residuals `(cj - beta * cs)^2`
        // directly with Neumaier compensated summation (avoiding catastrophic cancellation
        // in `var[j] - beta * cov_sj` for nearly collinear coordinates) and shifted `log_r`.
        let best_for_child: Vec<Option<(f64, FunnelEdge)>> = crate::par::par_map(dim, |j| {
            if var[j] <= 1e-24 {
                return None;
            }
            let col_j = &cols[j * n..(j + 1) * n];
            let mut best: Option<(f64, FunnelEdge)> = None;
            for s in 0..dim {
                if s == j || var[s] <= 1e-24 {
                    continue;
                }
                let col_s = &cols[s * n..(s + 1) * n];
                let cov_sj: f64 = col_s
                    .iter()
                    .zip(col_j)
                    .map(|(&cs, &cj)| cs * cj)
                    .sum::<f64>()
                    / (nf - 1.0);
                let beta = cov_sj / var[s];
                let intercept = mean[j] - beta * mean[s];

                // Accumulate squared residuals `(x_j - mu_j - beta * (x_s - mu_s))^2`
                // directly with Neumaier summation instead of `var[j] - beta * cov_sj`,
                // which suffers catastrophic cancellation when `x_j` and `x_s` are
                // nearly collinear.
                let mut sum_r2 = 0.0_f64;
                let mut comp_r2 = 0.0_f64;
                for (&cj, &cs) in col_j.iter().zip(col_s.iter()) {
                    let r = cj - beta * cs;
                    let r2 = r * r;
                    let t = sum_r2 + r2;
                    comp_r2 += if sum_r2.abs() >= r2.abs() {
                        (sum_r2 - t) + r2
                    } else {
                        (r2 - t) + sum_r2
                    };
                    sum_r2 = t;
                }
                let var_r = ((sum_r2 + comp_r2) / (nf - 1.0)).max(0.0);
                let v_floor = (var_r / nf).max(1e-30);
                let y0 = 0.5 * (var_r + v_floor).ln();

                let mut sum_dy = 0.0_f64;
                let mut sum_dy2 = 0.0_f64;
                let mut sum_sy = 0.0_f64;
                for (&cj, &cs) in col_j.iter().zip(col_s.iter()) {
                    let r = cj - beta * cs;
                    let dy = 0.5 * (r * r + v_floor).ln() - y0;
                    sum_dy += dy;
                    sum_dy2 += dy * dy;
                    sum_sy += cs * dy;
                }
                let mean_dy = sum_dy / nf;
                // Because `col_s` is centered (`sum(cs) == 0`), `sum_k cs * (dy_k - mean_dy) == sum_sy`.
                let cov_sy = sum_sy / (nf - 1.0);
                let var_y = (sum_dy2 - nf * mean_dy * mean_dy).max(0.0) / (nf - 1.0);
                if var_y <= 1e-24 {
                    continue;
                }

                let r2 = ((cov_sy * cov_sy) / (var[s] * var_y)).clamp(0.0, 0.999_999);
                let f_stat = (nf - 2.0) * r2 / (1.0 - r2);
                let a = cov_sy / var[s];
                if f_stat > f_crit && a.is_finite() && a.abs() > 1e-6 {
                    let replace = best.as_ref().is_none_or(|(best_f, _)| f_stat > *best_f);
                    if replace {
                        best = Some((
                            f_stat,
                            FunnelEdge {
                                child: j,
                                parent: s,
                                parent_mean: mean[s],
                                intercept,
                                linear_slope: beta,
                                log_scale_slope: a,
                                loc_parent: None,
                            },
                        ));
                    }
                }
            }
            best
        });
        let mut resid = vec![0.0_f64; n];
        let mut log_r = vec![0.0_f64; n];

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
        let mut ft = Self::from_edges(dim, edges);
        // Refine 2-parent hierarchical blocks (mu, log_tau, theta_{1..J}): if a non-child
        // root `mu` is significantly correlated with the block mean of `parent`'s children
        // (Bonferroni F-test at level `alpha_loc`), fit 2-predictor OLS of `x_j` on `(x_p, x_mu)`
        // and re-estimate `log_scale_slope` from the `(x_p, x_mu)`-residualized log-scale.
        let asis = detect_asis_blocks(dim, draws, &ft, alpha_loc);
        // S1: Reserve EVERY detected location parent across all blocks BEFORE sibling
        // expansion so no later block's location parent can ever become a child.
        let mut reserved_loc_parents = vec![false; dim];
        for blk in &asis {
            if let Some(mi) = blk.mu_idx {
                reserved_loc_parents[mi] = true;
            }
        }
        // S4: Count exact number of eligible sibling-expansion tests across all blocks
        // with a detected location parent for clean Bonferroni allocation of `alpha_sib`.
        let n_sib_tests: usize = asis
            .iter()
            .filter_map(|blk| blk.mu_idx.map(|mu_idx| (blk.log_tau_idx, mu_idx)))
            .map(|(p, mu_idx)| {
                (0..dim)
                    .filter(|&j| {
                        j != p
                            && j != mu_idx
                            && !reserved_loc_parents[j]
                            && ft.child_edge[j].is_none()
                            && var[j] > 1e-24
                            && !ft.edges.iter().any(|e| {
                                e.parent == j || e.loc_parent.is_some_and(|(m, _, _)| m == j)
                            })
                    })
                    .count()
            })
            .sum();
        let f_crit_sib = f1_upper_quantile(
            nf - 2.0,
            (alpha_sib / n_sib_tests.max(1) as f64).clamp(1e-12, 0.5),
        );
        for blk in asis {
            let Some(mu_idx) = blk.mu_idx else {
                continue;
            };
            let p = blk.log_tau_idx;
            if ft.child_edge[p].is_some() || ft.child_edge[mu_idx].is_some() {
                continue;
            }
            let c_pm: f64 = draws
                .iter()
                .map(|d| (d[p] - mean[p]) * (d[mu_idx] - mean[mu_idx]))
                .sum::<f64>()
                / (nf - 1.0);
            let det = var[p] * var[mu_idx] - c_pm * c_pm;
            if det <= 1e-24 * var[p] * var[mu_idx] {
                continue;
            }
            for e in &mut ft.edges {
                if e.parent != p {
                    continue;
                }
                let j = e.child;
                let cov_pj: f64 = draws
                    .iter()
                    .map(|d| (d[p] - mean[p]) * (d[j] - mean[j]))
                    .sum::<f64>()
                    / (nf - 1.0);
                let cov_mj: f64 = draws
                    .iter()
                    .map(|d| (d[mu_idx] - mean[mu_idx]) * (d[j] - mean[j]))
                    .sum::<f64>()
                    / (nf - 1.0);
                let beta_p = (var[mu_idx] * cov_pj - c_pm * cov_mj) / det;
                let beta_mu = (var[p] * cov_mj - c_pm * cov_pj) / det;
                let intercept = mean[j] - beta_p * mean[p];
                let mut var_r = 0.0_f64;
                for (k, d) in draws.iter().enumerate() {
                    let r =
                        d[j] - (intercept + beta_p * d[p] + beta_mu * (d[mu_idx] - mean[mu_idx]));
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
                let cov_py: f64 = (0..n)
                    .map(|k| (draws[k][p] - mean[p]) * (log_r[k] - mean_y))
                    .sum::<f64>()
                    / (nf - 1.0);
                let a = cov_py / var[p];
                if beta_p.is_finite() && beta_mu.is_finite() && a.is_finite() && a.abs() > 1e-6 {
                    e.intercept = intercept;
                    e.linear_slope = beta_p;
                    e.log_scale_slope = a;
                    e.loc_parent = Some((mu_idx, beta_mu, mean[mu_idx]));
                }
            }
            // Also check any remaining non-child, non-root coordinates `j` whose
            // (mu, p)-residualized log-scale is significantly coupled to `p`.
            let mut extra_edges = Vec::new();
            for j in 0..dim {
                if j == p
                    || j == mu_idx
                    || reserved_loc_parents[j]
                    || ft.child_edge[j].is_some()
                    || var[j] <= 1e-24
                {
                    continue;
                }
                if ft
                    .edges
                    .iter()
                    .any(|e| e.parent == j || e.loc_parent.is_some_and(|(m, _, _)| m == j))
                {
                    continue;
                }
                let cov_pj: f64 = draws
                    .iter()
                    .map(|d| (d[p] - mean[p]) * (d[j] - mean[j]))
                    .sum::<f64>()
                    / (nf - 1.0);
                let cov_mj: f64 = draws
                    .iter()
                    .map(|d| (d[mu_idx] - mean[mu_idx]) * (d[j] - mean[j]))
                    .sum::<f64>()
                    / (nf - 1.0);
                let beta_p = (var[mu_idx] * cov_pj - c_pm * cov_mj) / det;
                let beta_mu = (var[p] * cov_mj - c_pm * cov_pj) / det;
                let intercept = mean[j] - beta_p * mean[p];
                let mut var_r = 0.0_f64;
                for (k, d) in draws.iter().enumerate() {
                    let r =
                        d[j] - (intercept + beta_p * d[p] + beta_mu * (d[mu_idx] - mean[mu_idx]));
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
                let mut cov_py = 0.0_f64;
                let mut var_y = 0.0_f64;
                for k in 0..n {
                    let dp = draws[k][p] - mean[p];
                    let dy = log_r[k] - mean_y;
                    cov_py += dp * dy;
                    var_y += dy * dy;
                }
                cov_py /= nf - 1.0;
                var_y /= nf - 1.0;
                if var_y <= 1e-24 {
                    continue;
                }
                let r2 = ((cov_py * cov_py) / (var[p] * var_y)).clamp(0.0, 0.999_999);
                let f_stat = (nf - 2.0) * r2 / (1.0 - r2);
                let a = cov_py / var[p];
                if f_stat > f_crit_sib
                    && beta_p.is_finite()
                    && beta_mu.is_finite()
                    && a.is_finite()
                    && a.abs() > 1e-6
                {
                    extra_edges.push(FunnelEdge {
                        child: j,
                        parent: p,
                        parent_mean: mean[p],
                        intercept,
                        linear_slope: beta_p,
                        log_scale_slope: a,
                        loc_parent: Some((mu_idx, beta_mu, mean[mu_idx])),
                    });
                }
            }
            for e in extra_edges {
                let idx = ft.edges.len();
                ft.child_edge[e.child] = Some(idx);
                ft.edges.push(e);
            }
        }
        // Revalidate 2-level DAG / triangularity invariant on the final edge set so no
        // edge's `parent` or `loc_parent` is ever a child of any edge.
        Self::from_edges(dim, ft.edges)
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
            let loc_shift = e.loc_parent.map_or(0.0, |(mu, bm, mm)| bm * (z[mu] - mm));
            x_out[e.child] = e.intercept + e.linear_slope * zp + loc_shift + scale * z[e.child];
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
            let loc_shift = e.loc_parent.map_or(0.0, |(mu, bm, mm)| bm * (x[mu] - mm));
            z_out[e.child] =
                inv_scale * (x[e.child] - e.intercept - e.linear_slope * xp - loc_shift);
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
            if let Some((mu, bm, _)) = e.loc_parent {
                grad_z[mu] += bm * gx_c;
            }
        }
    }
}

std::thread_local! {
    /// Per-thread scratch pool for [`FunnelTarget`]: zero cross-thread lock contention and
    /// re-entrant-safe when one `FunnelTarget` wraps another.
    static FUNNEL_SCRATCH_POOL: core::cell::RefCell<Vec<(Vec<f64>, Vec<f64>)>> =
        const { core::cell::RefCell::new(Vec::new()) };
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

    fn with_scratch<R>(d: usize, f: impl FnOnce(&mut [f64], &mut [f64]) -> R) -> R {
        let (mut x, mut gx) = FUNNEL_SCRATCH_POOL
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_else(|| (vec![0.0_f64; d], vec![0.0_f64; d]));
        if x.len() != d {
            x.resize(d, 0.0);
        }
        if gx.len() != d {
            gx.resize(d, 0.0);
        }
        let r = f(&mut x, &mut gx);
        FUNNEL_SCRATCH_POOL.with(|pool| {
            let mut p = pool.borrow_mut();
            if p.len() < 8 {
                p.push((x, gx));
            }
        });
        r
    }
}

impl<T: Target + ?Sized> Target for FunnelTarget<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        Self::with_scratch(z.len(), |x, _| {
            let log_det = self.transform.forward(z, x);
            if !log_det.is_finite() {
                return f64::NEG_INFINITY;
            }
            let lp = self.inner.log_density(x);
            if lp.is_finite() {
                lp + log_det
            } else {
                f64::NEG_INFINITY
            }
        })
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        Self::with_scratch(z.len(), |x, gx| {
            let log_det = self.transform.forward(z, x);
            if !log_det.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let lp = self.inner.log_density_grad(x, gx);
            if !lp.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            self.transform.pullback_grad(z, gx, grad);
            lp + log_det
        })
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

/// Detected hierarchical ASIS block `(mu_idx, log_tau_idx, theta_indices)` with measured
/// proposal scale `step_scale` (Gelman–Roberts–Gilks `2.38 / sqrt(d_sub) * sd`).
#[derive(Clone, Debug, PartialEq)]
pub struct AsisBlock {
    /// Optional location hyperparameter index (`None` for zero-mean random effects).
    pub mu_idx: Option<usize>,
    /// Log-scale hyperparameter index.
    pub log_tau_idx: usize,
    /// Child random-effect coordinate indices.
    pub theta_indices: Vec<usize>,
    /// Measured proposal scale for `(mu, log_tau)`.
    pub step_scale: f64,
    /// Optional `FunnelTransform` when the chain state `z` is in `FunnelTarget` coordinates
    /// (`x = T(z)`): ASIS proposes in `x`-space and maps back `z' = T^{-1}(x')` with exact
    /// Jacobian correction `log|det DT(z)| - log|det DT(z')|`.
    pub funnel: Option<FunnelTransform>,
}

/// Detect hierarchical ASIS blocks from a fitted [`FunnelTransform`] and pilot/ensemble
/// draws `draws` using a Bonferroni-corrected `F(1, N - 2)` test at user price `alpha`
/// (zero magic numbers).
pub fn detect_asis_blocks(
    dim: usize,
    draws: &[Vec<f64>],
    ft: &FunnelTransform,
    alpha: f64,
) -> Vec<AsisBlock> {
    let n = draws.len();
    if ft.edges.is_empty() || n < 8 || dim < 2 {
        return Vec::new();
    }
    let nf = n as f64;
    let mut by_parent: Vec<(usize, Vec<usize>)> = Vec::new();
    for e in &ft.edges {
        if let Some((_, children)) = by_parent.iter_mut().find(|(p, _)| *p == e.parent) {
            children.push(e.child);
        } else {
            by_parent.push((e.parent, vec![e.child]));
        }
    }

    let mut is_child = vec![false; dim];
    for e in &ft.edges {
        if e.child < dim {
            is_child[e.child] = true;
        }
    }

    let mut mean = vec![0.0_f64; dim];
    for d in draws {
        if d.len() != dim {
            return Vec::new();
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

    // S4: Allocate Bonferroni alpha across the actual number of eligible location
    // comparisons (`sum over eligible groups of eligible non-child roots != log_tau_idx`).
    let n_loc_tests: usize = by_parent
        .iter()
        .filter(|(lt, th)| th.len() >= 2 && var[*lt] > 1e-24)
        .map(|(lt, _)| {
            (0..dim)
                .filter(|&r| r != *lt && !is_child[r] && var[r] > 1e-24)
                .count()
        })
        .sum();
    let f_crit = f1_upper_quantile(
        nf - 2.0,
        (alpha / n_loc_tests.max(1) as f64).clamp(1e-12, 0.5),
    );
    let mut blocks = Vec::new();

    for (log_tau_idx, theta_indices) in by_parent {
        if theta_indices.len() < 2 || var[log_tau_idx] <= 1e-24 {
            continue;
        }
        // Group mean across children to test for a shared location hyperparameter `mu`.
        let mut bar_theta = vec![0.0_f64; n];
        let mut mean_bar = 0.0_f64;
        let k_f = theta_indices.len() as f64;
        for (k, d) in draws.iter().enumerate() {
            let b = theta_indices.iter().map(|&j| d[j]).sum::<f64>() / k_f;
            bar_theta[k] = b;
            mean_bar += b;
        }
        mean_bar /= nf;
        let var_bar = bar_theta
            .iter()
            .map(|&b| (b - mean_bar) * (b - mean_bar))
            .sum::<f64>()
            / (nf - 1.0);

        let mut best_mu: Option<(f64, usize)> = None;
        if var_bar > 1e-24 {
            for r in 0..dim {
                if r == log_tau_idx || is_child[r] || var[r] <= 1e-24 {
                    continue;
                }
                let cov: f64 = draws
                    .iter()
                    .zip(bar_theta.iter())
                    .map(|(d, &b)| (d[r] - mean[r]) * (b - mean_bar))
                    .sum::<f64>()
                    / (nf - 1.0);
                let r2 = ((cov * cov) / (var[r] * var_bar)).clamp(0.0, 0.999_999);
                let f_stat = (nf - 2.0) * r2 / (1.0 - r2);
                if f_stat > f_crit && best_mu.is_none_or(|(bf, _)| f_stat > bf) {
                    best_mu = Some((f_stat, r));
                }
            }
        }

        let mu_idx = best_mu.map(|(_, r)| r);
        let sd_lt = var[log_tau_idx].sqrt();
        // Gelman-Roberts-Gilks optimal RWM scaling: 2.38 / sqrt(d_sub) * sd.
        let step_scale = if let Some(mi) = mu_idx {
            let sd_mu = var[mi].sqrt();
            (2.38 / std::f64::consts::SQRT_2) * sd_lt.max(sd_mu).max(1e-4)
        } else {
            2.38 * sd_lt.max(1e-4)
        };
        blocks.push(AsisBlock {
            mu_idx,
            log_tau_idx,
            theta_indices,
            step_scale,
            funnel: None,
        });
    }
    blocks
}

/// Exact Yu & Meng (2011) ASIS interweaving step that also maintains `(lp, grad)` in sync
/// with `state` for HMC/NUTS chains, supporting both location-scale `(mu, log_tau)` and
/// scale-only `(None, log_tau)` hierarchical blocks, optionally pushed through a
/// [`FunnelTransform`] `x = T(z)` with exact Jacobian correction.
#[allow(clippy::too_many_arguments)]
pub fn asis_interweave_step_grad<F>(
    target: &F,
    state: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    mu_idx: Option<usize>,
    log_tau_idx: usize,
    theta_indices: &[usize],
    step_scale: f64,
    funnel: Option<&FunnelTransform>,
    rng: &mut Substream,
) -> bool
where
    F: Target + ?Sized,
{
    let d = state.len();
    if !lp.is_finite() {
        return false;
    }
    let (x_cur, log_det_cur) = if let Some(ft) = funnel {
        let mut x = vec![0.0_f64; d];
        let ld = ft.forward(state, &mut x);
        if !ld.is_finite() {
            return false;
        }
        (x, ld)
    } else {
        (state.to_vec(), 0.0)
    };

    let j_cnt = theta_indices.len() as f64;
    let mu = mu_idx.map_or(0.0, |i| x_cur[i]);
    let lt = x_cur[log_tau_idx];
    let tau = lt.exp();
    if !tau.is_finite() || tau <= 0.0 {
        return false;
    }

    let z_tilde: Vec<f64> = theta_indices
        .iter()
        .map(|&idx| (x_cur[idx] - mu) / tau)
        .collect();

    let z = crate::sampling::std_normal_vec(rng, 2);
    let mu_prop = if mu_idx.is_some() {
        mu + step_scale * z[0]
    } else {
        0.0
    };
    let lt_prop = lt + step_scale * z[1];
    let tau_prop = lt_prop.exp();
    if !tau_prop.is_finite() || tau_prop <= 0.0 {
        return false;
    }

    let mut x_prop = x_cur;
    if let Some(mi) = mu_idx {
        x_prop[mi] = mu_prop;
    }
    x_prop[log_tau_idx] = lt_prop;
    for (&idx, &zt) in theta_indices.iter().zip(z_tilde.iter()) {
        x_prop[idx] = mu_prop + tau_prop * zt;
    }

    let (z_prop, log_det_prop) = if let Some(ft) = funnel {
        let mut zp = vec![0.0_f64; d];
        ft.inverse(&x_prop, &mut zp);
        let mut x_rt = vec![0.0_f64; d];
        let ld = ft.forward(&zp, &mut x_rt);
        if !ld.is_finite() || !zp.iter().all(|v| v.is_finite()) {
            return false;
        }
        (zp, ld)
    } else {
        (x_prop, 0.0)
    };

    let mut g_prop = vec![0.0_f64; d];
    let lp_prop = target.log_density_grad(&z_prop, &mut g_prop);
    if !lp_prop.is_finite() || !g_prop.iter().all(|g| g.is_finite()) {
        return false;
    }

    let log_acc = (lp_prop - log_det_prop) - (*lp - log_det_cur) + j_cnt * (lt_prop - lt);
    let u = ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
    if log_acc >= 0.0 || u < log_acc.exp() {
        state.copy_from_slice(&z_prop);
        *lp = lp_prop;
        grad.copy_from_slice(&g_prop);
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
                    loc_parent: None,
                },
                FunnelEdge {
                    child: 2,
                    parent: 0,
                    parent_mean: -0.5,
                    intercept: -0.1,
                    linear_slope: -0.3,
                    log_scale_slope: 0.8,
                    loc_parent: Some((3, 0.9, 0.1)),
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

    /// Sol Loop R1 S1 regression: 2-block hierarchical model where sibling expansion in an
    /// earlier block could otherwise turn a later block's location parent into a child,
    /// breaking triangularity (`inverse(forward(z)) != z` and analytic vs FD gradient).
    #[test]
    fn two_block_sibling_expansion_preserves_triangularity_and_exact_grad() {
        for seed in 0..250 {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
            let mut draws = Vec::with_capacity(400);
            for _ in 0..400 {
                let z = crate::sampling::std_normal_vec(&mut rng, 8);
                let ma = 3.0 * z[0];
                let a = 0.8 * z[1];
                let mb = ma + 0.3 * a.exp() * z[4];
                let b = 0.8 * z[5];
                draws.push(vec![
                    ma,
                    a,
                    ma + a.exp() * z[2],
                    ma + a.exp() * z[3],
                    mb,
                    b,
                    mb + b.exp() * z[6],
                    mb + b.exp() * z[7],
                ]);
            }
            let ft = FunnelTransform::fit_from_draws(8, &draws, 0.05);
            for e in &ft.edges {
                assert!(
                    !ft.edges.iter().any(|f| f.child == e.parent),
                    "seed {seed}: scale parent {} is also a child: {:?}",
                    e.parent,
                    ft.edges
                );
                if let Some((mu, _, _)) = e.loc_parent {
                    assert!(
                        !ft.edges.iter().any(|f| f.child == mu),
                        "seed {seed}: loc parent {mu} is also a child: {:?}",
                        ft.edges
                    );
                }
            }
            let z = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
            let mut x = [0.0; 8];
            let mut rt = [0.0; 8];
            let ld = ft.forward(&z, &mut x);
            assert!(ld.is_finite());
            ft.inverse(&x, &mut rt);
            for i in 0..8 {
                assert!(
                    (z[i] - rt[i]).abs() < 1e-10,
                    "seed {seed} coord {i}: roundtrip mismatch {} vs {}",
                    z[i],
                    rt[i]
                );
            }
            let gx: Vec<f64> = x.iter().map(|v| -v).collect();
            let mut g = [0.0; 8];
            ft.pullback_grad(&z, &gx, &mut g);
            let lp = |u: &[f64]| {
                let mut v = [0.0; 8];
                let l = ft.forward(u, &mut v);
                -0.5 * v.iter().map(|y| y * y).sum::<f64>() + l
            };
            let eps = 1e-6;
            for i in 0..8 {
                let mut zp = z;
                let mut zm = z;
                zp[i] += eps;
                zm[i] -= eps;
                let fd = (lp(&zp) - lp(&zm)) / (2.0 * eps);
                assert!(
                    (g[i] - fd).abs() < 1e-6,
                    "seed {seed} coord {i}: analytic {} != fd {}",
                    g[i],
                    fd
                );
            }
        }
    }

    #[test]
    fn fit_from_draws_nearly_collinear_funnel_avoids_cancellation() {
        let mut rng = Substream::new(7, PhaseDomain::Production, 0, 0);
        let mut draws = Vec::with_capacity(4096);
        for _ in 0..4096 {
            let z = crate::sampling::std_normal_vec(&mut rng, 2);
            let s = z[0];
            let x = 1e12 * s + (0.5 * s).exp() * z[1];
            draws.push(vec![s, x]);
        }
        let ft = FunnelTransform::fit_from_draws(2, &draws, 0.05);
        let e = ft
            .edges
            .iter()
            .find(|e| e.child == 1 && e.parent == 0)
            .expect("expected edge 0 -> 1 on nearly collinear funnel");
        assert!(
            (e.log_scale_slope - 0.5).abs() < 0.1,
            "expected log_scale_slope ~0.5, got {}",
            e.log_scale_slope
        );
    }
}
