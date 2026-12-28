#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use std::sync::Arc;
use std::thread;

use numenomics_cascade::cascade::engine::OutputContract;
use numenomics_cascade::cascade::engine::schur::{SchurCollapseSpec, SchurCollapsedTarget};
use numenomics_cascade::linalg;
use numenomics_cascade::target::{Counted, EvalCounter, Target};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::HALF_LN_2PI;
use numenomics_ir::graph::Expr;
use numenomics_ir::{CompiledScalarExpr, SymbolicQuadFactor, SymbolicSparsePrec};

/// Non-proportional graph Gaussian target:
///   `H(u_1, u_2) = exp(u_1) * I + exp(u_2) * L_G`
/// where `L_G` is an arbitrary undirected graph Laplacian (edges `(u, v)` with `u < v`).
///
/// Because `dH/du_1 = exp(u_1) I` and `dH/du_2 = exp(u_2) L_G` are linearly independent,
/// `log det H(u)` depends nontrivially on BOTH diagonal and off-diagonal selected inverse entries.
struct GraphLaplacianTarget {
    b: usize,
    adj: Vec<Vec<usize>>,
    colors: Vec<usize>,
    n_colors: usize,
    /// Optional additive diagonal override (for bad-condition tests).
    diag_override: Option<Vec<f64>>,
    /// Optional edge weight multiplier (defaults to `1.0`; negative creates indefinite matrices).
    edge_scale: f64,
    /// Optional additive linear gradient term `lin * w_0` (for secant cancellation tests).
    linear_offset_0: f64,
}

impl GraphLaplacianTarget {
    fn from_edges(b: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj = vec![Vec::<usize>::new(); b];
        for &(u, v) in edges {
            if u != v {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
        }
        // Greedy distance-2 coloring.
        let mut colors = vec![usize::MAX; b];
        let mut n_colors = 0usize;
        let mut used = vec![false; b + 1];
        for v in 0..b {
            used.fill(false);
            for &u in &adj[v] {
                if colors[u] != usize::MAX {
                    used[colors[u]] = true;
                }
                for &w in &adj[u] {
                    if w != v && colors[w] != usize::MAX {
                        used[colors[w]] = true;
                    }
                }
            }
            let c = used.iter().position(|&u| !u).unwrap();
            colors[v] = c;
            n_colors = n_colors.max(c + 1);
        }
        Self {
            b,
            adj,
            colors,
            n_colors,
            diag_override: None,
            edge_scale: 1.0,
            linear_offset_0: 0.0,
        }
    }

    fn grid_2d(side: usize) -> Self {
        let mut edges = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                if r + 1 < side {
                    edges.push((i, (r + 1) * side + c));
                }
                if c + 1 < side {
                    edges.push((i, r * side + c + 1));
                }
            }
        }
        Self::from_edges(side * side, &edges)
    }

    fn tridiagonal(b: usize) -> Self {
        let edges: Vec<(usize, usize)> = (0..b - 1).map(|i| (i, i + 1)).collect();
        Self::from_edges(b, &edges)
    }

    fn star(b: usize) -> Self {
        // Hub at 0 connected to all leaves 1..b (dense fill-in under natural order, zero under AMD).
        let edges: Vec<(usize, usize)> = (1..b).map(|i| (0, i)).collect();
        Self::from_edges(b, &edges)
    }

    fn disconnected_chains(n_chains: usize, chain_len: usize) -> Self {
        let b = n_chains * chain_len;
        let mut edges = Vec::new();
        for k in 0..n_chains {
            let base = k * chain_len;
            for i in 0..chain_len - 1 {
                edges.push((base + i, base + i + 1));
            }
        }
        Self::from_edges(b, &edges)
    }

    fn complete(b: usize) -> Self {
        let mut edges = Vec::new();
        for i in 0..b {
            for j in (i + 1)..b {
                edges.push((i, j));
            }
        }
        Self::from_edges(b, &edges)
    }

    fn complete_bipartite(m: usize, n: usize) -> Self {
        let mut edges = Vec::new();
        for i in 0..m {
            for j in 0..n {
                edges.push((i, m + j));
            }
        }
        Self::from_edges(m + n, &edges)
    }

    fn build_spec(&self, prec_parents: Vec<usize>) -> SchurCollapseSpec {
        let mut support = Vec::new();
        for i in 0..self.b {
            support.push((i, i));
            for &j in &self.adj[i] {
                support.push((i, j));
            }
        }
        SchurCollapseSpec::new(
            3 + self.b,
            (3..3 + self.b).collect(),
            vec![0, 1, 2],
            support,
            self.colors.clone(),
            self.n_colors,
            prec_parents,
            1,
            0,
        )
        .expect("valid graph Schur spec")
    }

    fn dense_h(&self, u1: f64, u2: f64) -> Vec<f64> {
        let b = self.b;
        let tau = u1.exp();
        let kap = u2.exp() * self.edge_scale;
        let mut h = vec![0.0; b * b];
        for i in 0..b {
            let d_base = self.diag_override.as_ref().map_or(tau, |ov| ov[i]);
            h[i * b + i] = d_base + kap * (self.adj[i].len() as f64);
            for &j in &self.adj[i] {
                h[i * b + j] = -kap;
            }
        }
        h
    }

    fn dense_reference_marginal_and_grad(&self, u: &[f64]) -> (f64, [f64; 3], Vec<f64>, Vec<f64>) {
        let b = self.b;
        let u0 = u[0];
        let u1 = u[1];
        let u2 = u[2];
        let tau = u1.exp();
        let kap = u2.exp() * self.edge_scale;
        let mut h = self.dense_h(u1, u2);
        numenomics_ir::linalg::cholesky_f64(&mut h, b).expect("dense reference SPD");
        let log_det = linalg::chol_log_det(&h, b);
        let h_inv = linalg::chol_inverse(&h, b);

        // Exact conditional mean is w*_i = u0 * c_i (since quadratic is centered at m(u0)).
        let w_star: Vec<f64> = (0..b)
            .map(|i| u0 * (0.15 + 0.02 * ((i % 11) as f64)))
            .collect();
        let lp = -0.5 * (u0 * u0 + u1 * u1 + u2 * u2) + (b as f64) * HALF_LN_2PI - 0.5 * log_det;

        // Exact analytical gradients using tr(H^{-1} dH/du_k):
        // dH/du_1 = tau * I -> tr(H^{-1} dH/du_1) = tau * sum_i H^{-1}_{ii}
        // dH/du_2 = kap * L_G -> tr(H^{-1} dH/du_2) = kap * sum_i (deg_i H^{-1}_{ii} - sum_{j~i} H^{-1}_{ij})
        let mut tr1 = 0.0;
        let mut tr2 = 0.0;
        for i in 0..b {
            tr1 += tau * h_inv[i * b + i];
            let mut row_l = (self.adj[i].len() as f64) * h_inv[i * b + i];
            for &j in &self.adj[i] {
                row_l -= h_inv[i * b + j];
            }
            tr2 += kap * row_l;
        }
        let grad = [-u0, -u1 - 0.5 * tr1, -u2 - 0.5 * tr2];
        (lp, grad, w_star, h_inv)
    }
}

impl Target for GraphLaplacianTarget {
    fn dim(&self) -> usize {
        3 + self.b
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let b = self.b;
        let u0 = x[0];
        let u1 = x[1];
        let u2 = x[2];
        let tau = u1.exp();
        let kap = u2.exp() * self.edge_scale;
        let w = &x[3..3 + b];

        let mut r = vec![0.0; b];
        let mut c_vec = vec![0.0; b];
        for i in 0..b {
            c_vec[i] = 0.15 + 0.02 * ((i % 11) as f64);
            r[i] = w[i] - u0 * c_vec[i];
        }

        let mut q_diag = 0.0;
        let mut q_lap = 0.0;
        let mut g_u0 = -u0;
        for i in 0..b {
            let d_base = self.diag_override.as_ref().map_or(tau, |ov| ov[i]);
            let mut lap_r_i = (self.adj[i].len() as f64) * r[i];
            for &j in &self.adj[i] {
                lap_r_i -= r[j];
            }
            let hr_i = d_base * r[i] + kap * lap_r_i;
            q_diag += d_base * r[i] * r[i];
            q_lap += kap * r[i] * lap_r_i;
            g_u0 += c_vec[i] * hr_i;
            grad[3 + i] = -hr_i;
        }
        grad[3] += self.linear_offset_0;
        grad[0] = g_u0;
        grad[1] = -u1 - 0.5 * q_diag;
        grad[2] = -u2 - 0.5 * q_lap;
        -0.5 * (u0 * u0 + u1 * u1 + u2 * u2) - f64::midpoint(q_diag, q_lap)
            + self.linear_offset_0 * w[0]
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        let b = self.b;
        let tau = x[1].exp();
        let kap = x[2].exp() * self.edge_scale;
        let lp = self.log_density(x);
        hvp_out.fill(0.0);
        for i in 0..b {
            let d_base = self.diag_override.as_ref().map_or(tau, |ov| ov[i]);
            let mut lap_v = (self.adj[i].len() as f64) * v[3 + i];
            for &j in &self.adj[i] {
                lap_v -= v[3 + j];
            }
            hvp_out[3 + i] = -(d_base * v[3 + i] + kap * lap_v);
        }
        Some(lp)
    }
}

#[test]
fn sparse_takahashi_matches_dense_reference_across_topologies() {
    let u = [0.42, -0.35, 0.28];

    // 1. 2D Grid / ICAR (b = 16, 64, 144) — exercises both diagonal and off-diagonal Takahashi
    //    entries under both ExactSecant and MeteredHvp modes.
    for side in [4usize, 8, 12] {
        let target = GraphLaplacianTarget::grid_2d(side);
        let spec = target.build_spec(vec![1, 2]);
        assert!(
            spec.uses_sparse_plan(),
            "2D grid {side}x{side} must activate sparse Takahashi plan"
        );
        let (lp_ref, g_ref, w_ref, cov_ref) = target.dense_reference_marginal_and_grad(&u);

        for use_hvp in [false, true] {
            let schur = if use_hvp {
                SchurCollapsedTarget::new(&target, spec.clone())
            } else {
                SchurCollapsedTarget::new_exact_secant(&target, spec.clone())
            };
            let mut grad = [0.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            let lp_only = schur.log_density(&u);
            assert!(
                (lp - lp_ref).abs() < 1e-12,
                "grid {side}x{side} hvp={use_hvp} lp={lp} ref={lp_ref}"
            );
            assert!((lp_only - lp_ref).abs() < 1e-12);
            for j in 0..3 {
                assert!(
                    (grad[j] - g_ref[j]).abs() < 1e-7 * (1.0 + g_ref[j].abs()),
                    "grid {side}x{side} hvp={use_hvp} grad[{j}]={} ref={}",
                    grad[j],
                    g_ref[j]
                );
            }
            if side <= 8 && !use_hvp {
                let (mean_full, cov_w) = schur.conditional_full_moments(&u).expect("moments ok");
                let b = side * side;
                for i in 0..b {
                    assert!((mean_full[3 + i] - w_ref[i]).abs() < 1e-12);
                    for k in 0..b {
                        assert!(
                            (cov_w[i * b + k] - cov_ref[i * b + k]).abs() < 1e-12,
                            "cov[{i},{k}] diff={}",
                            (cov_w[i * b + k] - cov_ref[i * b + k]).abs()
                        );
                    }
                }
            }
        }
    }

    // 2. Tridiagonal AR(1), Disconnected components, Star graph (AMD eliminates hub fill-in).
    for (name, target) in [
        ("tridiag-32", GraphLaplacianTarget::tridiagonal(32)),
        (
            "disconnected-3x8",
            GraphLaplacianTarget::disconnected_chains(3, 8),
        ),
        ("star-32", GraphLaplacianTarget::star(32)),
    ] {
        let spec = target.build_spec(vec![1, 2]);
        assert!(
            spec.uses_sparse_plan(),
            "{name} must activate sparse Takahashi plan"
        );
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let (lp_ref, g_ref, w_ref, cov_ref) = target.dense_reference_marginal_and_grad(&u);
        let mut grad = [0.0; 3];
        let lp = schur.log_density_grad(&u, &mut grad);
        assert!(
            (lp - lp_ref).abs() < 1e-12,
            "{name}: lp={lp} ref={lp_ref} diff={}",
            (lp - lp_ref).abs()
        );
        for j in 0..3 {
            assert!(
                (grad[j] - g_ref[j]).abs() < 1e-7 * (1.0 + g_ref[j].abs()),
                "{name}: grad[{j}]={} ref={}",
                grad[j],
                g_ref[j]
            );
        }
        let (mean_full, cov_w) = schur.conditional_full_moments(&u).expect("moments ok");
        let b = target.b;
        for i in 0..b {
            assert!((mean_full[3 + i] - w_ref[i]).abs() < 1e-12);
            for k in 0..b {
                assert!((cov_w[i * b + k] - cov_ref[i * b + k]).abs() < 1e-12);
            }
        }
    }

    // 3. Fallback regimes: small block (b < 16), dense complete graph (b = 20), and high-fill-in
    //    complete bipartite graph K_{10, 10} must cleanly fall back to dense path and match ref.
    for (name, target) in [
        ("small-tridiag-12", GraphLaplacianTarget::tridiagonal(12)),
        ("dense-complete-20", GraphLaplacianTarget::complete(20)),
        (
            "high-fill-bipartite-10x10",
            GraphLaplacianTarget::complete_bipartite(10, 10),
        ),
    ] {
        let spec = target.build_spec(vec![1, 2]);
        assert!(
            !spec.uses_sparse_plan(),
            "{name} must fall back to dense path"
        );
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let (lp_ref, g_ref, w_ref, cov_ref) = target.dense_reference_marginal_and_grad(&u);
        let mut grad = [0.0; 3];
        let lp = schur.log_density_grad(&u, &mut grad);
        assert!((lp - lp_ref).abs() < 1e-12, "{name} lp mismatch");
        for j in 0..3 {
            assert!((grad[j] - g_ref[j]).abs() < 1e-7 * (1.0 + g_ref[j].abs()));
        }
        let (mean_full, cov_w) = schur
            .conditional_full_moments(&u)
            .expect("fallback moments");
        let b = target.b;
        for i in 0..b {
            assert!((mean_full[3 + i] - w_ref[i]).abs() < 1e-12);
            for k in 0..b {
                assert!((cov_w[i * b + k] - cov_ref[i * b + k]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn sparse_takahashi_matches_dense_schur_to_1e12_on_exact_same_target() {
    let u = [-0.27, 0.41, -0.19];
    for side in [4usize, 6] {
        let target = GraphLaplacianTarget::grid_2d(side);
        let b = side * side;
        let sparse_spec = target.build_spec(vec![1, 2]);
        assert!(sparse_spec.uses_sparse_plan());

        // Same mathematical target, declared with full support so it runs the dense path.
        let mut full_support = Vec::with_capacity(b * b);
        for r in 0..b {
            for c in 0..b {
                full_support.push((r, c));
            }
        }
        let dense_spec = SchurCollapseSpec::new(
            3 + b,
            (3..3 + b).collect(),
            vec![0, 1, 2],
            full_support,
            (0..b).collect(),
            b,
            vec![1, 2],
            1,
            0,
        )
        .expect("dense spec");
        assert!(!dense_spec.uses_sparse_plan());

        for use_hvp in [false, true] {
            let s_schur = if use_hvp {
                SchurCollapsedTarget::new(&target, sparse_spec.clone())
            } else {
                SchurCollapsedTarget::new_exact_secant(&target, sparse_spec.clone())
            };
            let d_schur = if use_hvp {
                SchurCollapsedTarget::new(&target, dense_spec.clone())
            } else {
                SchurCollapsedTarget::new_exact_secant(&target, dense_spec.clone())
            };

            let mut g_s = [0.0; 3];
            let mut g_d = [0.0; 3];
            let lp_s = s_schur.log_density_grad(&u, &mut g_s);
            let lp_d = d_schur.log_density_grad(&u, &mut g_d);
            assert!(
                (lp_s - lp_d).abs() < 1e-12,
                "side={side} hvp={use_hvp} lp diff={}",
                (lp_s - lp_d).abs()
            );
            for j in 0..3 {
                assert!(
                    (g_s[j] - g_d[j]).abs() < 1e-11,
                    "side={side} hvp={use_hvp} grad[{j}] sparse={} dense={} diff={}",
                    g_s[j],
                    g_d[j],
                    (g_s[j] - g_d[j]).abs()
                );
            }
        }
    }

    // Empty `prec_parent_core_indices` on sparse plan must skip FD perturbations cleanly.
    let mut const_prec_target = GraphLaplacianTarget::grid_2d(4);
    const_prec_target.diag_override = Some(vec![2.0; 16]);
    let spec_empty = const_prec_target.build_spec(vec![]);
    assert!(spec_empty.uses_sparse_plan());
    let schur_empty = SchurCollapsedTarget::new_exact_secant(&const_prec_target, spec_empty);
    let mut g = [0.0; 3];
    let lp = schur_empty.log_density_grad(&[0.5, 0.0, 0.0], &mut g);
    assert!(lp.is_finite());
    assert!((g[0] - (-0.5)).abs() < 1e-12);
}

#[test]
fn sparse_and_dense_schur_central_finite_diff_gradient_checks() {
    let u3 = [0.31, -0.22, 0.17];
    let eps = 1e-5;
    for (name, target, expect_sparse) in [
        ("sparse-grid-4x4", GraphLaplacianTarget::grid_2d(4), true),
        ("sparse-star-20", GraphLaplacianTarget::star(20), true),
        (
            "dense-complete-18",
            GraphLaplacianTarget::complete(18),
            false,
        ),
    ] {
        let spec = target.build_spec(vec![1, 2]);
        assert_eq!(spec.uses_sparse_plan(), expect_sparse, "{name}");
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let mut grad = [0.0; 3];
        let lp = schur.log_density_grad(&u3, &mut grad);
        assert!(lp.is_finite(), "{name}");
        for j in 0..3 {
            let mut up = u3;
            let mut um = u3;
            up[j] += eps;
            um[j] -= eps;
            let fd = (schur.log_density(&up) - schur.log_density(&um)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-9 * (1.0 + fd.abs()),
                "{name} grad[{j}]={} fd={fd} diff={}",
                grad[j],
                (grad[j] - fd).abs()
            );
        }
    }
}

#[test]
fn bad_conditions_ill_conditioned_indefinite_zero_diag_and_secant_cancel_rejected() {
    let u = [0.2, 0.0, 0.0];

    for (kind, mut base_target, expect_sparse) in [
        ("sparse-grid-25", GraphLaplacianTarget::grid_2d(5), true),
        (
            "dense-complete-18",
            GraphLaplacianTarget::complete(18),
            false,
        ),
    ] {
        let b = base_target.b;
        let spec = base_target.build_spec(vec![1, 2]);
        assert_eq!(spec.uses_sparse_plan(), expect_sparse, "{kind}");

        // (a) Ill-conditioned Hessian (cond ~ 1e14): near-singular Laplacian + 1e-14 I,
        //     checked under BOTH ExactSecant and MeteredHvp.
        base_target.diag_override = Some(vec![1e-14; b]);
        base_target.edge_scale = 1.0;
        base_target.linear_offset_0 = 0.0;
        for use_hvp in [false, true] {
            let schur = if use_hvp {
                SchurCollapsedTarget::new(&base_target, spec.clone())
            } else {
                SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone())
            };
            let mut grad = [99.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "{kind} hvp={use_hvp}: cond=1e14 must return -inf"
            );
            assert_eq!(grad, [0.0; 3], "{kind}: cond=1e14 must zero grad");
            assert_eq!(schur.log_density(&u), f64::NEG_INFINITY);
            assert!(schur.conditional_full_moments(&u).is_none());
            let mut rng = Substream::new(11, PhaseDomain::Production, 0, 0);
            assert!(schur.lift_draw(&u, &mut rng).is_none());
            assert!(schur.recovery_failures() > 0);
        }

        // (b) Indefinite / negative eigenvalue.
        base_target.diag_override = Some(vec![0.1; b]);
        base_target.edge_scale = -2.0;
        {
            let schur = SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone());
            let mut grad = [99.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            assert_eq!(lp, f64::NEG_INFINITY, "{kind}: indefinite must return -inf");
            assert_eq!(grad, [0.0; 3]);
            assert!(schur.conditional_full_moments(&u).is_none());
            assert!(schur.recovery_failures() > 0);
        }

        // (c) Zero diagonal entry (H[0, 0] == 0).
        let mut z_diag = vec![1.0; b];
        z_diag[0] = -(base_target.adj[0].len() as f64);
        base_target.diag_override = Some(z_diag);
        base_target.edge_scale = 1.0;
        {
            let schur = SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone());
            let mut grad = [99.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "{kind}: zero diagonal must return -inf"
            );
            assert_eq!(grad, [0.0; 3]);
            assert!(schur.conditional_full_moments(&u).is_none());
            assert!(schur.recovery_failures() > 0);
        }

        // (d) Catastrophic ExactSecant cancellation (`|g_W(u, 0)_0| = 1e14 >> H_{00}`).
        base_target.diag_override = None;
        base_target.edge_scale = 1.0;
        base_target.linear_offset_0 = 1e14;
        {
            let schur = SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone());
            let mut grad = [99.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            assert_eq!(
                lp,
                f64::NEG_INFINITY,
                "{kind}: cancelled secant must return -inf"
            );
            assert_eq!(grad, [0.0; 3]);
            assert!(schur.recovery_failures() > 0);
        }

        // (e) Non-finite core input (NaN / +inf).
        base_target.linear_offset_0 = 0.0;
        {
            let schur = SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone());
            let mut grad = [99.0; 3];
            assert_eq!(
                schur.log_density_grad(&[f64::NAN, 0.0, 0.0], &mut grad),
                f64::NEG_INFINITY
            );
            assert_eq!(grad, [0.0; 3]);
            assert_eq!(
                schur.log_density(&[0.0, f64::INFINITY, 0.0]),
                f64::NEG_INFINITY
            );
        }
    }
}

#[test]
fn sparse_schur_lift_draw_exact_distribution_and_antithetic() {
    let target = GraphLaplacianTarget::grid_2d(4);
    let b = target.b;
    let spec = target.build_spec(vec![1, 2]);
    assert!(spec.uses_sparse_plan());
    let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
    let u = [0.3, -0.2, 0.4];
    let (mean_full, cov_w) = schur.conditional_full_moments(&u).expect("moments ok");

    // Antithetic pair must be rejected for IndependentBatch and exact for IntegralEstimate.
    let mut rng_anti = Substream::new(42, PhaseDomain::Production, 0, 0);
    assert!(
        schur
            .lift_draw_antithetic(&u, OutputContract::IndependentBatch, &mut rng_anti)
            .is_none()
    );
    let (xp, xm) = schur
        .lift_draw_antithetic(&u, OutputContract::IntegralEstimate, &mut rng_anti)
        .expect("antithetic lift ok");
    for k in 0..mean_full.len() {
        assert!((f64::midpoint(xp[k], xm[k]) - mean_full[k]).abs() < 1e-12);
    }

    let n_draws = 3_000usize;
    let mut sum = vec![0.0; b];
    let mut cov_emp = vec![0.0; b * b];
    for s in 0..n_draws {
        let mut rng = Substream::new(2025, PhaseDomain::Production, s as u32, 0);
        let draw = schur.lift_draw(&u, &mut rng).expect("sparse lift ok");
        for i in 0..b {
            let di = draw[3 + i] - mean_full[3 + i];
            sum[i] += di;
            for j in 0..b {
                cov_emp[i * b + j] += di * (draw[3 + j] - mean_full[3 + j]);
            }
        }
    }
    let inv_n = (n_draws as f64).recip();
    for i in 0..b {
        let emp_mean = sum[i] * inv_n;
        let true_sd = cov_w[i * b + i].sqrt();
        assert!(
            emp_mean.abs() < 0.08 * true_sd,
            "coord {i} emp_mean={emp_mean}"
        );
        let emp_var = cov_emp[i * b + i] * inv_n - emp_mean * emp_mean;
        assert!(
            (emp_var - cov_w[i * b + i]).abs() < 0.12 * cov_w[i * b + i],
            "coord {i} emp_var={emp_var} true={}",
            cov_w[i * b + i]
        );
    }
    let emp_cov01 = cov_emp[1] * inv_n - (sum[0] * inv_n) * (sum[1] * inv_n);
    assert!(
        (emp_cov01 - cov_w[1]).abs() < 0.08 * (cov_w[0] * cov_w[b + 1]).sqrt(),
        "emp_cov01={emp_cov01} true={}",
        cov_w[1]
    );
}

struct NestedSchurTarget<'a> {
    inner_schur: &'a SchurCollapsedTarget<'a, GraphLaplacianTarget>,
    outer_base: &'a GraphLaplacianTarget,
}

impl Target for NestedSchurTarget<'_> {
    fn dim(&self) -> usize {
        self.outer_base.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let lp_outer = self.outer_base.log_density_grad(x, grad);
        let mut g_in = [0.0; 3];
        let lp_in = self.inner_schur.log_density_grad(&x[..3], &mut g_in);
        for j in 0..3 {
            grad[j] += 0.1 * g_in[j];
        }
        lp_outer + 0.1 * lp_in
    }
}

#[test]
fn multithreaded_tls_and_reentrancy_bit_identical() {
    let sparse_target = Arc::new(GraphLaplacianTarget::grid_2d(6));
    let sparse_spec = sparse_target.build_spec(vec![1, 2]);
    assert!(sparse_spec.uses_sparse_plan());

    let dense_target = Arc::new(GraphLaplacianTarget::complete(18));
    let dense_spec = dense_target.build_spec(vec![1, 2]);
    assert!(!dense_spec.uses_sparse_plan());

    let pts = [
        [0.15, -0.25, 0.35],
        [-0.45, 0.30, -0.10],
        [0.60, -0.05, 0.22],
    ];

    let s_ref = SchurCollapsedTarget::new_exact_secant(sparse_target.as_ref(), sparse_spec.clone());
    let d_ref = SchurCollapsedTarget::new_exact_secant(dense_target.as_ref(), dense_spec.clone());

    let eval_all = move |s: &SchurCollapsedTarget<'_, GraphLaplacianTarget>,
                         d: &SchurCollapsedTarget<'_, GraphLaplacianTarget>| {
        let mut out = Vec::new();
        for u in &pts {
            let mut g = [0.0; 3];
            let lp = s.log_density_grad(u, &mut g);
            out.push((
                lp.to_bits(),
                [g[0].to_bits(), g[1].to_bits(), g[2].to_bits()],
            ));
            let lp = d.log_density_grad(u, &mut g);
            out.push((
                lp.to_bits(),
                [g[0].to_bits(), g[1].to_bits(), g[2].to_bits()],
            ));
        }
        out
    };
    let expected = eval_all(&s_ref, &d_ref);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let st = Arc::clone(&sparse_target);
        let ss = sparse_spec.clone();
        let dt = Arc::clone(&dense_target);
        let ds = dense_spec.clone();
        handles.push(thread::spawn(move || {
            let s = SchurCollapsedTarget::new_exact_secant(st.as_ref(), ss);
            let d = SchurCollapsedTarget::new_exact_secant(dt.as_ref(), ds);
            let mut res = Vec::new();
            for _ in 0..4 {
                res = eval_all(&s, &d);
            }
            res
        }));
    }
    for h in handles {
        let got = h.join().expect("worker thread panicked");
        assert_eq!(
            got, expected,
            "multi-threaded TLS evaluation must be bit-identical"
        );
    }

    // Re-entrant nested SchurCollapsedTarget: outer target's `log_density_grad` calls an inner
    // `SchurCollapsedTarget` while `SCHUR_TLS` is already borrowed -> must fall back cleanly.
    let nested = NestedSchurTarget {
        inner_schur: &s_ref,
        outer_base: sparse_target.as_ref(),
    };
    let outer_schur = SchurCollapsedTarget::new_exact_secant(&nested, sparse_spec);
    let mut g_nest = [0.0; 3];
    let lp_nest = outer_schur.log_density_grad(&pts[0], &mut g_nest);
    let mut g_base = [0.0; 3];
    let lp_base = s_ref.log_density_grad(&pts[0], &mut g_base);
    assert!(
        (lp_nest - 1.1 * lp_base).abs() < 1e-11,
        "re-entrant Schur lp mismatch: {lp_nest} vs {}",
        1.1 * lp_base
    );
    for j in 0..3 {
        assert!((g_nest[j] - 1.1 * g_base[j]).abs() < 1e-10);
    }
}

#[test]
fn symbolic_sparse_prec_takes_precedence_over_sparse_plan_without_regression() {
    // Star graph with b = 20: qualifies for BOTH `SparseSchurPlan` (sparse AMD + Takahashi) AND
    // `#155` `SymSparsePrec` (block-arrowhead analytical precision, strictly 2 grads/eval).
    let target = GraphLaplacianTarget::star(20);
    let spec = target.build_spec(vec![1, 2]);
    assert!(
        spec.uses_sparse_plan(),
        "star-20 must build a SparseSchurPlan"
    );

    let tau_expr = CompiledScalarExpr::from_expr(&Expr::Slot(1).exp());
    let kap_expr = CompiledScalarExpr::from_expr(&Expr::Slot(2).exp());
    let one = CompiledScalarExpr::from_expr(&Expr::c(1.0));
    let neg_one = CompiledScalarExpr::from_expr(&Expr::c(-1.0));
    let base_entries = (0..20).map(|i| (i, i, tau_expr.clone())).collect();
    let rank1_factors = (1..20)
        .map(|i| SymbolicQuadFactor {
            weight: kap_expr.clone(),
            terms: vec![(0, one.clone()), (i, neg_one.clone())],
        })
        .collect();
    let sp = SymbolicSparsePrec {
        base_entries,
        rank1_factors,
    };

    let u = [0.35, -0.4, 0.25];
    let sparse_only = SchurCollapsedTarget::new_exact_secant(&target, spec.clone());
    let mut g_sparse = [0.0; 3];
    let lp_sparse = sparse_only.log_density_grad(&u, &mut g_sparse);

    let counter = EvalCounter::new();
    let counted = Counted::new(&target, &counter);
    let mut sym_schur = SchurCollapsedTarget::new_exact_secant(&counted, spec);
    let (ok, _) = sym_schur.try_enable_symbolic_sparse_prec(sp);
    assert!(ok, "symbolic block-arrowhead precision must verify");
    assert!(sym_schur.has_symbolic_sparse_prec());

    let before = counter.total();
    let mut g_sym = [0.0; 3];
    let lp_sym = sym_schur.log_density_grad(&u, &mut g_sym);
    assert_eq!(
        counter.total() - before,
        2,
        "symbolic sparse precision must still use strictly 2 target grads/eval"
    );
    assert!((lp_sym - lp_sparse).abs() < 1e-12);
    for j in 0..3 {
        assert!((g_sym[j] - g_sparse[j]).abs() < 1e-7 * (1.0 + g_sym[j].abs()));
    }
}

#[test]
fn sparse_and_dense_reject_perturbed_secant_conditioning_collapse() {
    // Astra P1 counterexample: 8 independent 2x2 blocks (b = 16, triggers sparse plan;
    // also tested with b = 4 for dense path), each with diagonal `0.999999 + 1e-6 * exp(u)`,
    // off-diagonal `0.999999`, and linear gradient `1e11 * u` per eliminated coordinate.
    // At u = 0, base conditioning passes (~3.55e-9 <= 1e-7), while at u = +/-1e-5 the perturbed
    // secant rounding destroys the 1e-6 diagonal perturbation (perturbed product > 3.5e-3 >> 1e-7).
    struct PerturbedCollapseTarget {
        n_blocks: usize,
    }

    impl Target for PerturbedCollapseTarget {
        fn dim(&self) -> usize {
            1 + 2 * self.n_blocks
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let u = x[0];
            let diag = 0.999_999 + 1e-6 * u.exp();
            let off = 0.999_999;
            let lin = 1e11 * u;
            let mut lp = -0.5 * u * u;
            for blk in 0..self.n_blocks {
                let w0 = x[1 + 2 * blk];
                let w1 = x[1 + 2 * blk + 1];
                lp += lin * (w0 + w1) - 0.5 * diag * (w0 * w0 + w1 * w1) - off * w0 * w1;
            }
            lp
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u = x[0];
            let exp_u = u.exp();
            let diag = 0.999_999 + 1e-6 * exp_u;
            let off = 0.999_999;
            let lin = 1e11 * u;
            let mut lp = -0.5 * u * u;
            let mut gu = -u;
            for blk in 0..self.n_blocks {
                let i0 = 1 + 2 * blk;
                let i1 = i0 + 1;
                let w0 = x[i0];
                let w1 = x[i1];
                lp += lin * (w0 + w1) - 0.5 * diag * (w0 * w0 + w1 * w1) - off * w0 * w1;
                gu += 1e11 * (w0 + w1) - 0.5 * 1e-6 * exp_u * (w0 * w0 + w1 * w1);
                grad[i0] = lin - (diag * w0 + off * w1);
                grad[i1] = lin - (off * w0 + diag * w1);
            }
            grad[0] = gu;
            lp
        }
    }

    for &(n_blocks, expect_sparse) in &[(8_usize, true), (2_usize, false)] {
        let b = 2 * n_blocks;
        let target = PerturbedCollapseTarget { n_blocks };
        let mut pairs = Vec::new();
        for blk in 0..n_blocks {
            let a = 2 * blk;
            let c = a + 1;
            pairs.push((a, a));
            pairs.push((c, c));
            pairs.push((a, c));
            pairs.push((c, a));
        }
        let colors: Vec<usize> = (0..b).map(|i| i % 2).collect();
        let spec = SchurCollapseSpec::new(
            1 + b,
            (1..=b).collect(),
            vec![0],
            pairs,
            colors,
            2,
            vec![0],
            1,
            0,
        )
        .unwrap();
        assert_eq!(spec.uses_sparse_plan(), expect_sparse);

        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let mut grad = [0.0; 1];
        let lp = schur.log_density_grad(&[0.0], &mut grad);
        assert!(
            lp == f64::NEG_INFINITY && schur.recovery_failures() > 0,
            "perturbed secant conditioning collapse must be rejected (sparse={expect_sparse}): lp={lp}, grad={grad:?}"
        );
    }
}

#[test]
fn sparse_and_dense_reject_asymmetric_secant_and_hvp_and_nonfinite_core_grad() {
    struct AdversarialSparseTarget {
        b: usize,
        scale: f64,
        asymmetric_secant: bool,
        asymmetric_hvp: bool,
        nan_core_grad: bool,
    }

    impl Target for AdversarialSparseTarget {
        fn dim(&self) -> usize {
            1 + self.b
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let u = x[0];
            let s = self.scale;
            let mut lp = -0.5 * u * u;
            for i in 0..self.b {
                let wi = x[1 + i];
                lp -= (1.5 * s) * wi * wi;
                if i + 1 < self.b {
                    lp -= (0.25 * s) * wi * x[2 + i];
                }
            }
            lp
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u = x[0];
            let s = self.scale;
            grad[0] = if self.nan_core_grad { f64::NAN } else { -u };
            for i in 0..self.b {
                let mut g = -(3.0 * s) * x[1 + i];
                if i > 0 {
                    g -= (0.25 * s) * x[i];
                }
                if i + 1 < self.b {
                    let c = if self.asymmetric_secant && i == 0 {
                        0.75 * s // inconsistent with (1, 0) = 0.25*s -> 3x discrepancy
                    } else {
                        0.25 * s
                    };
                    g -= c * x[2 + i];
                }
                grad[1 + i] = g;
            }
            self.log_density(x)
        }

        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            let s = self.scale;
            hvp_out[0] = -v[0];
            for i in 0..self.b {
                let mut hv = -(3.0 * s) * v[1 + i];
                if i > 0 {
                    hv -= (0.25 * s) * v[i];
                }
                if i + 1 < self.b {
                    let c = if self.asymmetric_hvp && i == 0 {
                        0.75 * s
                    } else {
                        0.25 * s
                    };
                    hv -= c * v[2 + i];
                }
                hvp_out[1 + i] = hv;
            }
            Some(self.log_density(x))
        }
    }

    let make_tridiag_spec = |b: usize| {
        let mut pairs = Vec::new();
        for i in 0..b {
            pairs.push((i, i));
            if i + 1 < b {
                pairs.push((i, i + 1));
                pairs.push((i + 1, i));
            }
        }
        let colors: Vec<usize> = (0..b).map(|i| i % 3).collect();
        SchurCollapseSpec::new(
            1 + b,
            (1..=b).collect(),
            vec![0],
            pairs,
            colors,
            3,
            vec![],
            1,
            0,
        )
        .unwrap()
    };

    // Asymmetric secant & HVP rejected at both unit scale (1.0) and small scale (1e-8)
    // across sparse (b=16) and dense (b=4) paths.
    for &(b, expect_sparse) in &[(16_usize, true), (4_usize, false)] {
        let spec = make_tridiag_spec(b);
        assert_eq!(spec.uses_sparse_plan(), expect_sparse);
        for &scale in &[1.0_f64, 1e-8_f64] {
            let t_sec = AdversarialSparseTarget {
                b,
                scale,
                asymmetric_secant: true,
                asymmetric_hvp: false,
                nan_core_grad: false,
            };
            let s_sec = SchurCollapsedTarget::new_exact_secant(&t_sec, spec.clone());
            assert_eq!(
                s_sec.log_density(&[0.2]),
                f64::NEG_INFINITY,
                "asymmetric secant must be rejected (b={b}, scale={scale:e})"
            );

            let t_hvp = AdversarialSparseTarget {
                b,
                scale,
                asymmetric_secant: false,
                asymmetric_hvp: true,
                nan_core_grad: false,
            };
            let s_hvp = SchurCollapsedTarget::new(&t_hvp, spec.clone());
            assert_eq!(
                s_hvp.log_density(&[0.2]),
                f64::NEG_INFINITY,
                "asymmetric HVP must be rejected (b={b}, scale={scale:e})"
            );
        }

        let t_nan = AdversarialSparseTarget {
            b,
            scale: 1.0,
            asymmetric_secant: false,
            asymmetric_hvp: false,
            nan_core_grad: true,
        };
        let s_nan = SchurCollapsedTarget::new_exact_secant(&t_nan, spec);
        assert_eq!(
            s_nan.log_density(&[0.2]),
            f64::NEG_INFINITY,
            "non-finite core grad must reject log_density even when grad_out is None (sparse={expect_sparse})"
        );
    }
}

#[test]
fn sparse_midpoint_handles_1e308_spd_blocks_without_overflow() {
    // Large-scale symmetric SPD block (diag = 1.5e308, off = 1e308) must not overflow
    // intermediate averaging when symmetrizing mirrored entries (`f64::midpoint`).
    struct HugeSpdBlocks {
        n_blocks: usize,
    }
    impl Target for HugeSpdBlocks {
        fn dim(&self) -> usize {
            1 + 2 * self.n_blocks
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut lp = -0.5 * x[0] * x[0];
            for blk in 0..self.n_blocks {
                let w0 = x[1 + 2 * blk];
                let w1 = x[2 + 2 * blk];
                if w0 != 0.0 || w1 != 0.0 {
                    lp -= 0.75e308 * (w0 * w0 + w1 * w1) + 1.0e308 * w0 * w1;
                }
            }
            lp
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = -x[0];
            for blk in 0..self.n_blocks {
                let i0 = 1 + 2 * blk;
                let i1 = i0 + 1;
                let w0 = x[i0];
                let w1 = x[i1];
                grad[i0] = if w0 == 0.0 && w1 == 0.0 {
                    0.0
                } else {
                    -(1.5e308 * w0 + 1.0e308 * w1)
                };
                grad[i1] = if w0 == 0.0 && w1 == 0.0 {
                    0.0
                } else {
                    -(1.0e308 * w0 + 1.5e308 * w1)
                };
            }
            self.log_density(x)
        }
        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            hvp_out[0] = -v[0];
            for blk in 0..self.n_blocks {
                let i0 = 1 + 2 * blk;
                let i1 = i0 + 1;
                hvp_out[i0] = -(1.5e308 * v[i0] + 1.0e308 * v[i1]);
                hvp_out[i1] = -(1.0e308 * v[i0] + 1.5e308 * v[i1]);
            }
            Some(self.log_density(x))
        }
    }
    let n_blocks = 8_usize;
    let b = 2 * n_blocks;
    let mut pairs = Vec::new();
    for blk in 0..n_blocks {
        let a = 2 * blk;
        let c = a + 1;
        pairs.push((a, a));
        pairs.push((c, c));
        pairs.push((a, c));
        pairs.push((c, a));
    }
    let colors: Vec<usize> = (0..b).map(|i| i % 2).collect();
    let huge_spec = SchurCollapseSpec::new(
        1 + b,
        (1..=b).collect(),
        vec![0],
        pairs,
        colors,
        2,
        vec![],
        1,
        0,
    )
    .unwrap();
    assert!(huge_spec.uses_sparse_plan());
    let huge_target = HugeSpdBlocks { n_blocks };
    let huge_schur = SchurCollapsedTarget::new(&huge_target, huge_spec);
    let lp_huge = huge_schur.log_density(&[0.2]);
    assert!(
        lp_huge.is_finite(),
        "symmetric 1e308 SPD block must not overflow midpoint averaging: lp={lp_huge}"
    );
}
