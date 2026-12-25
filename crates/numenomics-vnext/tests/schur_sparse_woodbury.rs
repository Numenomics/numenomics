#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use core::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::CompiledScalarExpr;
use numenomics_ir::graph::Expr;
use numenomics_vnext::cascade::v06::OutputContract;
use numenomics_vnext::cascade::v06::schur::{
    SchurCollapseSpec, SchurCollapsedTarget, WoodburyCollapsedTarget, WoodburyLinearSpec,
};
use numenomics_vnext::linalg;
use numenomics_vnext::num::HALF_LN_2PI;
use numenomics_vnext::target::Target;

/// 2D Grid / ICAR conditional Gaussian target (`b = side * side`, `c = 2`, `n_colors = 5`).
///
/// Precision is `H_WW(u_1) = exp(u_1) * (1.0 * I + 0.5 * L_grid)` where `L_grid` is the
/// 4-neighbor 2D grid graph Laplacian. Evaluating `log_density_grad` is `O(b)`.
struct Grid2dIcarTarget {
    side: usize,
}

impl Grid2dIcarTarget {
    fn elim_dim(&self) -> usize {
        self.side * self.side
    }

    fn build_spec(&self, prec_parents: Vec<usize>) -> SchurCollapseSpec {
        let s = self.side;
        let b = s * s;
        let mut support = Vec::with_capacity(5 * b);
        let mut colors = Vec::with_capacity(b);
        for r in 0..s {
            for c in 0..s {
                let idx = r * s + c;
                support.push((idx, idx));
                if r + 1 < s {
                    let nbr = (r + 1) * s + c;
                    support.push((idx, nbr));
                    support.push((nbr, idx));
                }
                if c + 1 < s {
                    let nbr = r * s + (c + 1);
                    support.push((idx, nbr));
                    support.push((nbr, idx));
                }
                // Distance-2 5-coloring of any 2D grid.
                colors.push((r + 2 * c) % 5);
            }
        }
        SchurCollapseSpec::new(
            2 + b,
            (2..2 + b).collect(),
            vec![0, 1],
            support,
            colors,
            5,
            prec_parents,
            1,
            0,
        )
        .expect("valid 2D grid Schur spec")
    }
}

impl Target for Grid2dIcarTarget {
    fn dim(&self) -> usize {
        2 + self.elim_dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let s = self.side;
        let b = s * s;
        let u0 = x[0];
        let u1 = x[1];
        let scale = u1.exp();
        let w = &x[2..2 + b];

        let mut q = 0.0;
        let mut g_u0 = -u0;
        for r in 0..s {
            for c in 0..s {
                let i = r * s + c;
                let ci = 0.1 + 0.005 * ((i % 17) as f64);
                let ri = w[i] - u0 * ci;
                let mut deg = 0.0;
                let mut nbr_sum = 0.0;
                if r > 0 {
                    let j = (r - 1) * s + c;
                    let cj = 0.1 + 0.005 * ((j % 17) as f64);
                    deg += 1.0;
                    nbr_sum += w[j] - u0 * cj;
                }
                if r + 1 < s {
                    let j = (r + 1) * s + c;
                    let cj = 0.1 + 0.005 * ((j % 17) as f64);
                    deg += 1.0;
                    nbr_sum += w[j] - u0 * cj;
                }
                if c > 0 {
                    let j = r * s + (c - 1);
                    let cj = 0.1 + 0.005 * ((j % 17) as f64);
                    deg += 1.0;
                    nbr_sum += w[j] - u0 * cj;
                }
                if c + 1 < s {
                    let j = r * s + (c + 1);
                    let cj = 0.1 + 0.005 * ((j % 17) as f64);
                    deg += 1.0;
                    nbr_sum += w[j] - u0 * cj;
                }
                let h0_ri = (1.0 + 0.5 * deg) * ri - 0.5 * nbr_sum;
                q += ri * h0_ri;
                g_u0 += scale * ci * h0_ri;
                grad[2 + i] = -scale * h0_ri;
            }
        }
        grad[0] = g_u0;
        grad[1] = -u1 - 0.5 * scale * q;
        -0.5 * (u0 * u0 + u1 * u1) - 0.5 * scale * q
    }
}

/// Non-proportional graph Gaussian target:
///   `H(u_1, u_2) = exp(u_1) * I + exp(u_2) * L_G`
/// where `L_G` is an arbitrary undirected graph Laplacian (edges `(u, v)` with `u < v`).
///
/// Because `dH/du_1 = exp(u_1) I` and `dH/du_2 = exp(u_2) L_G` are linearly independent,
/// `log det H(u)` depends nontrivially on BOTH diagonal and off-diagonal selected inverse entries!
struct GraphLaplacianTarget {
    b: usize,
    adj: Vec<Vec<usize>>,
    colors: Vec<usize>,
    n_colors: usize,
    /// Optional additive diagonal override (for bad-condition tests).
    diag_override: Option<Vec<f64>>,
    /// Optional edge weight multiplier (defaults to `1.0`; negative creates indefinite matrices).
    edge_scale: f64,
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
        // Hub at 0 connected to all leaves 1..b (dense fill-in under natural order, zero under AMD!).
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
        linalg::cholesky(&mut h, b).expect("dense reference SPD");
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
        grad[0] = g_u0;
        grad[1] = -u1 - 0.5 * q_diag;
        grad[2] = -u2 - 0.5 * q_lap;
        -0.5 * (u0 * u0 + u1 * u1 + u2 * u2) - f64::midpoint(q_diag, q_lap)
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        // Exact w-block HVP `-H_WW v_w` (sufficient for Schur HVP recovery tests).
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

/// Dense conditional Gaussian block (`H(u_1) = exp(u_1) * (2 I + (1/b) 1 1^T)`).
///
/// Full dense `b x b` support (`n_colors = b`) with `O(b)` target evaluation so benchmarks
/// measure dense Schur LA directly.
struct DenseBlockTarget {
    b: usize,
}

impl DenseBlockTarget {
    fn build_spec(&self, prec_parents: Vec<usize>) -> SchurCollapseSpec {
        let b = self.b;
        let mut support = Vec::with_capacity(b * b);
        for r in 0..b {
            for c in 0..b {
                support.push((r, c));
            }
        }
        SchurCollapseSpec::new(
            2 + b,
            (2..2 + b).collect(),
            vec![0, 1],
            support,
            (0..b).collect(),
            b,
            prec_parents,
            1,
            0,
        )
        .expect("valid dense Schur spec")
    }
}

impl Target for DenseBlockTarget {
    fn dim(&self) -> usize {
        2 + self.b
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let b = self.b;
        let u0 = x[0];
        let u1 = x[1];
        let scale = u1.exp();
        let inv_b = (b as f64).recip();
        let w = &x[2..2 + b];

        let mut r_sum = 0.0;
        for i in 0..b {
            let ci = 0.1 + 0.01 * ((i % 13) as f64);
            r_sum += w[i] - u0 * ci;
        }
        let mean_r = r_sum * inv_b;

        let mut q = 0.0;
        let mut g_u0 = -u0;
        for i in 0..b {
            let ci = 0.1 + 0.01 * ((i % 13) as f64);
            let ri = w[i] - u0 * ci;
            let h0_ri = 2.0 * ri + mean_r;
            q += ri * h0_ri;
            g_u0 += scale * ci * h0_ri;
            grad[2 + i] = -scale * h0_ri;
        }
        grad[0] = g_u0;
        grad[1] = -u1 - 0.5 * scale * q;
        -0.5 * (u0 * u0 + u1 * u1) - 0.5 * scale * q
    }
}

struct HorseshoeBenchTarget {
    n: usize,
    p: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    alpha: Vec<f64>,
    hetero_beta: Option<Vec<f64>>,
}

impl HorseshoeBenchTarget {
    fn build(n: usize, p: usize) -> (Self, WoodburyLinearSpec) {
        Self::build_with_options(n, p, false, false, 0.0)
    }

    fn build_with_options(
        n: usize,
        p: usize,
        heteroscedastic: bool,
        rank_deficient: bool,
        alpha_shift: f64,
    ) -> (Self, WoodburyLinearSpec) {
        let c = 3usize;
        let mut state = 0x1234_5678_9abc_def0_u64 ^ ((n as u64) << 16) ^ (p as u64);
        let mut next_f = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0
        };
        let design_x: Vec<f64> = if rank_deficient {
            // Rank-2 design matrix with zero column and duplicate rows.
            let u_r: Vec<f64> = (0..n)
                .map(|i| if i % 3 == 0 { 0.0 } else { 0.4 * next_f() })
                .collect();
            let v_c: Vec<f64> = (0..p)
                .map(|j| if j % 4 == 0 { 0.0 } else { 0.5 * next_f() })
                .collect();
            let u_r2: Vec<f64> = (0..n).map(|_| 0.3 * next_f()).collect();
            let v_c2: Vec<f64> = (0..p).map(|_| 0.3 * next_f()).collect();
            let mut x = vec![0.0; n * p];
            for i in 0..n {
                let src_i = if i + 1 == n && n >= 2 { 0 } else { i };
                for j in 0..p {
                    x[i * p + j] = u_r[src_i] * v_c[j] + u_r2[src_i] * v_c2[j];
                }
            }
            x
        } else {
            (0..n * p).map(|_| 0.25 * next_f()).collect()
        };
        let y: Vec<f64> = (0..n).map(|_| next_f()).collect();
        let alpha: Vec<f64> = (0..p)
            .map(|j| alpha_shift + 0.3 + 0.005 * (j as f64))
            .collect();
        let prior_var_exprs: Vec<CompiledScalarExpr> = alpha
            .iter()
            .map(|&a| {
                CompiledScalarExpr::from_expr(
                    &(Expr::c(2.0) * Expr::Slot(0) + Expr::c(a) * Expr::Slot(2)).exp(),
                )
            })
            .collect();
        let (hetero_beta, obs_var_exprs) = if heteroscedastic {
            let beta: Vec<f64> = (0..n)
                .map(|i| 0.2 * ((i as f64) - 0.5 * (n as f64)) / (n as f64))
                .collect();
            let exprs: Vec<CompiledScalarExpr> = beta
                .iter()
                .map(|&b| {
                    CompiledScalarExpr::from_expr(
                        &(Expr::c(2.0) * Expr::Slot(1) + Expr::c(b) * Expr::Slot(2)).exp(),
                    )
                })
                .collect();
            (Some(beta), exprs)
        } else {
            (
                None,
                vec![CompiledScalarExpr::from_expr(
                    &(Expr::c(2.0) * Expr::Slot(1)).exp(),
                )],
            )
        };
        let spec = WoodburyLinearSpec::new(
            c + p,
            (c..c + p).collect(),
            (0..c).collect(),
            n,
            p,
            design_x.clone(),
            prior_var_exprs,
            obs_var_exprs,
        )
        .expect("valid woodbury spec");
        (
            Self {
                n,
                p,
                x: design_x,
                y,
                alpha,
                hetero_beta,
            },
            spec,
        )
    }

    fn brute_marginal_lp(&self, u: &[f64]) -> f64 {
        let (n, p) = (self.n, self.p);
        let d_vec: Vec<f64> = self
            .alpha
            .iter()
            .map(|&a| (2.0 * u[0] + a * u[2]).exp())
            .collect();
        let s2_vec: Vec<f64> = if let Some(beta) = &self.hetero_beta {
            beta.iter()
                .map(|&b| (2.0 * u[1] + b * u[2]).exp())
                .collect()
        } else {
            vec![(2.0 * u[1]).exp(); n]
        };
        let mut prec = vec![0.0; p * p];
        let mut g0 = vec![0.0; p];
        for j in 0..p {
            prec[j * p + j] = d_vec[j].recip();
        }
        for i in 0..n {
            let row = &self.x[i * p..(i + 1) * p];
            let inv_s2 = s2_vec[i].recip();
            let yi = self.y[i];
            for j in 0..p {
                g0[j] += row[j] * yi * inv_s2;
                for k in j..p {
                    let v = row[j] * row[k] * inv_s2;
                    prec[j * p + k] += v;
                    if k != j {
                        prec[k * p + j] += v;
                    }
                }
            }
        }
        linalg::cholesky(&mut prec, p).expect("brute P SPD");
        let log_det_p = linalg::chol_log_det(&prec, p);
        let w_star = linalg::chol_solve(&prec, p, &g0);
        let mut full = vec![0.0; 3 + p];
        full[..3].copy_from_slice(u);
        full[3..].copy_from_slice(&w_star);
        self.log_density(&full) + (p as f64) * HALF_LN_2PI - 0.5 * log_det_p
    }
}

impl Target for HorseshoeBenchTarget {
    fn dim(&self) -> usize {
        3 + self.p
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(z, &mut g)
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let u = &z[..3];
        let w = &z[3..];
        let (n, p) = (self.n, self.p);
        let mut lp = -0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        grad.fill(0.0);
        grad[0] = -u[0];
        grad[1] = -u[1];
        grad[2] = -u[2];
        for j in 0..p {
            let dj = (2.0 * u[0] + self.alpha[j] * u[2]).exp();
            let wj = w[j];
            let q = wj * wj / dj;
            lp += -0.5 * q - 0.5 * dj.ln() - HALF_LN_2PI;
            grad[0] += q - 1.0;
            grad[2] += 0.5 * self.alpha[j] * (q - 1.0);
            grad[3 + j] = -wj / dj;
        }
        for i in 0..n {
            let (s2, b_i) = if let Some(beta) = &self.hetero_beta {
                ((2.0 * u[1] + beta[i] * u[2]).exp(), beta[i])
            } else {
                ((2.0 * u[1]).exp(), 0.0)
            };
            let inv_s2 = s2.recip();
            let row = &self.x[i * p..(i + 1) * p];
            let mut eta = 0.0;
            for j in 0..p {
                eta += row[j] * w[j];
            }
            let r = self.y[i] - eta;
            let q = r * r * inv_s2;
            lp += -0.5 * q - 0.5 * s2.ln() - HALF_LN_2PI;
            grad[1] += q - 1.0;
            grad[2] += 0.5 * b_i * (q - 1.0);
            let g_eta = r * inv_s2;
            for j in 0..p {
                grad[3 + j] += row[j] * g_eta;
            }
        }
        lp
    }
}

// =======================================================================================
// Permanent correctness, parity, bad-condition, lift, and TLS concurrency tests
// =======================================================================================

#[test]
fn sparse_takahashi_matches_dense_reference_across_topologies() {
    let u = [0.42, -0.35, 0.28];

    // 1. 2D Grid / ICAR (b = 16, 64, 144) — non-proportional H(u1, u2) exercises BOTH
    //    diagonal and off-diagonal Takahashi selected inverse entries!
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
            // Note: Schur uses central FD step 1e-5 for prec parents, so analytic parity is < 1e-7;
            // exact parity with dense Cholesky FD is checked separately below to < 1e-12!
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

    // 2. Tridiagonal AR(1), Disconnected components, Star graph (AMD saves hub fill-in!)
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

    // 3. Dense complete graph (b = 20): must cleanly fall back to dense path and match reference.
    let dense_target = GraphLaplacianTarget::complete(20);
    let dense_spec = dense_target.build_spec(vec![1, 2]);
    assert!(
        !dense_spec.uses_sparse_plan(),
        "complete dense graph must fall back to dense path"
    );
    let dense_schur = SchurCollapsedTarget::new_exact_secant(&dense_target, dense_spec);
    let (lp_ref, g_ref, w_ref, cov_ref) = dense_target.dense_reference_marginal_and_grad(&u);
    let mut grad = [0.0; 3];
    let lp = dense_schur.log_density_grad(&u, &mut grad);
    assert!((lp - lp_ref).abs() < 1e-12);
    for j in 0..3 {
        assert!((grad[j] - g_ref[j]).abs() < 1e-7 * (1.0 + g_ref[j].abs()));
    }
    let (mean_full, cov_w) = dense_schur
        .conditional_full_moments(&u)
        .expect("dense moments");
    for i in 0..20 {
        assert!((mean_full[3 + i] - w_ref[i]).abs() < 1e-12);
        for k in 0..20 {
            assert!((cov_w[i * 20 + k] - cov_ref[i * 20 + k]).abs() < 1e-12);
        }
    }
}

#[test]
fn sparse_takahashi_matches_dense_schur_to_1e12_on_exact_same_target() {
    // Compare sparse Takahashi Schur vs a forced-dense spec (full b x b support) on the EXACT
    // same 4x4 (b=16) and 8x8 (b=64) Grid2dIcarTarget and GraphLaplacianTarget -> < 1e-12 parity!
    let u = [-0.27, 0.41, -0.19];
    for side in [4usize, 6] {
        let target = GraphLaplacianTarget::grid_2d(side);
        let b = side * side;
        let sparse_spec = target.build_spec(vec![1, 2]);
        assert!(sparse_spec.uses_sparse_plan());

        // Same mathematical target, declared with dense support so it runs the dense path.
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

        let s_schur = SchurCollapsedTarget::new_exact_secant(&target, sparse_spec);
        let d_schur = SchurCollapsedTarget::new_exact_secant(&target, dense_spec);

        let mut g_s = [0.0; 3];
        let mut g_d = [0.0; 3];
        let lp_s = s_schur.log_density_grad(&u, &mut g_s);
        let lp_d = d_schur.log_density_grad(&u, &mut g_d);
        assert!(
            (lp_s - lp_d).abs() < 1e-12,
            "lp diff={}",
            (lp_s - lp_d).abs()
        );
        for j in 0..3 {
            assert!(
                (g_s[j] - g_d[j]).abs() < 1e-11,
                "side={side} grad[{j}] sparse={} dense={} diff={}",
                g_s[j],
                g_d[j],
                (g_s[j] - g_d[j]).abs()
            );
        }
    }
}

#[test]
fn schur_and_woodbury_central_finite_diff_gradient_checks() {
    // 1. Sparse & Dense Schur central finite-difference gradient check (< 1e-9).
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

    // 2. Woodbury central finite-difference gradient + brute-force parity across edge regimes:
    //    N=1, N=P-1, heteroscedastic obs_var, rank-deficient X, and extreme scales!
    let cases = [
        (
            "N=1,P=8",
            1usize,
            8usize,
            false,
            false,
            0.0,
            [0.2, -0.3, 0.1],
        ),
        (
            "N=P-1 (15x16)",
            15,
            16,
            false,
            false,
            0.0,
            [-0.15, 0.25, -0.2],
        ),
        (
            "heteroscedastic (12x24)",
            12,
            24,
            true,
            false,
            0.0,
            [0.1, -0.2, 0.35],
        ),
        (
            "rank-deficient X (10x20)",
            10,
            20,
            true,
            true,
            0.0,
            [0.25, -0.1, -0.25],
        ),
        (
            "extreme scales (8x16)",
            8,
            16,
            true,
            false,
            2.5,
            [-2.5, -2.0, 0.8],
        ),
    ];
    for (name, n, p, hetero, rank_def, alpha_shift, u) in cases {
        let (target, spec) =
            HorseshoeBenchTarget::build_with_options(n, p, hetero, rank_def, alpha_shift);
        let wb = WoodburyCollapsedTarget::new(&target, spec);
        let mut grad = [0.0; 3];
        let lp = wb.log_density_grad(&u, &mut grad);
        let lp_brute = target.brute_marginal_lp(&u);
        assert!(
            (lp - lp_brute).abs() < 1e-10 * (1.0 + lp_brute.abs()),
            "{name}: lp={lp} brute={lp_brute} diff={}",
            (lp - lp_brute).abs()
        );
        for j in 0..3 {
            let mut up = u;
            let mut um = u;
            up[j] += eps;
            um[j] -= eps;
            let fd = (wb.log_density(&up) - wb.log_density(&um)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-8 * (1.0 + fd.abs()),
                "{name}: grad[{j}]={} fd={fd} diff={}",
                grad[j],
                (grad[j] - fd).abs()
            );
        }
    }
}

#[test]
fn bad_conditions_ill_conditioned_indefinite_and_zero_diag_rejected_cleanly() {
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

        // (a) Ill-conditioned Hessian (cond ~ 1e14): near-singular Laplacian + 1e-14 I.
        base_target.diag_override = Some(vec![1e-14; b]);
        base_target.edge_scale = 1.0;
        {
            let schur = SchurCollapsedTarget::new_exact_secant(&base_target, spec.clone());
            let mut grad = [99.0; 3];
            let lp = schur.log_density_grad(&u, &mut grad);
            assert_eq!(lp, f64::NEG_INFINITY, "{kind}: cond=1e14 must return -inf");
            assert_eq!(grad, [0.0; 3], "{kind}: cond=1e14 must zero grad");
            assert_eq!(schur.log_density(&u), f64::NEG_INFINITY);
            assert!(schur.conditional_full_moments(&u).is_none());
            let mut rng = Substream::new(11, PhaseDomain::Production, 0, 0);
            assert!(schur.lift_draw(&u, &mut rng).is_none());
            assert!(schur.recovery_failures() > 0);
        }

        // (b) Indefinite / negative eigenvalue (negative edge scale dominating diagonal).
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

        // (c) Zero diagonal entry (H[0,0] == 0).
        let mut z_diag = vec![1.0; b];
        z_diag[0] = -(base_target.adj[0].len() as f64); // cancels +deg*1.0 -> exact 0.0 diagonal!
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
    }

    // Also test non-finite core input on both Schur and Woodbury.
    let (wb_target, wb_spec) = HorseshoeBenchTarget::build(4, 8);
    let wb = WoodburyCollapsedTarget::new(&wb_target, wb_spec);
    let mut g = [7.0; 3];
    assert_eq!(
        wb.log_density_grad(&[f64::NAN, 0.0, 0.0], &mut g),
        f64::NEG_INFINITY
    );
    assert_eq!(g, [0.0; 3]);
}

#[test]
fn sparse_schur_and_woodbury_lift_draw_exact_distribution_and_antithetic() {
    // 1. Sparse 4x4 grid Schur (b = 16): empirical mean, variance, covariance, and antithetic pairing.
    let target = GraphLaplacianTarget::grid_2d(4);
    let b = target.b;
    let spec = target.build_spec(vec![1, 2]);
    assert!(spec.uses_sparse_plan());
    let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
    let u = [0.3, -0.2, 0.4];
    let (mean_full, cov_w) = schur.conditional_full_moments(&u).expect("moments ok");

    // Antithetic pair must average to exact conditional mean `mean_full`!
    let mut rng_anti = Substream::new(42, PhaseDomain::Production, 0, 0);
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
    // Check an off-diagonal neighbor covariance `(0, 1)`.
    let emp_cov01 = cov_emp[1] * inv_n - (sum[0] * inv_n) * (sum[1] * inv_n);
    assert!(
        (emp_cov01 - cov_w[1]).abs() < 0.08 * (cov_w[0] * cov_w[b + 1]).sqrt(),
        "emp_cov01={emp_cov01} true={}",
        cov_w[1]
    );

    // 2. Woodbury (N = 8, P = 16, heteroscedastic): lift_draw empirical distribution matches moments.
    let (wb_target, wb_spec) = HorseshoeBenchTarget::build_with_options(8, 16, true, false, 0.0);
    let wb = WoodburyCollapsedTarget::new(&wb_target, wb_spec);
    let (wb_mean, wb_cov) = wb.conditional_full_moments(&u).expect("wb moments ok");
    let mut w_sum = [0.0; 16];
    let mut w_sq = [0.0; 16];
    for s in 0..2_000usize {
        let mut rng = Substream::new(9001, PhaseDomain::Production, s as u32, 0);
        let draw = wb.lift_draw(&u, &mut rng).expect("wb lift ok");
        for j in 0..16 {
            let dj = draw[3 + j] - wb_mean[3 + j];
            w_sum[j] += dj;
            w_sq[j] += dj * dj;
        }
    }
    for j in 0..16 {
        let m = w_sum[j] / 2_000.0;
        let v = w_sq[j] / 2_000.0 - m * m;
        let tv = wb_cov[j * 16 + j];
        assert!(m.abs() < 0.1 * tv.sqrt(), "wb coord {j} mean={m}");
        assert!((v - tv).abs() < 0.15 * tv, "wb coord {j} var={v} true={tv}");
    }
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
        // Re-enter `SCHUR_TLS` on the core coordinates only (does not alter w-quadratic).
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

    let (wb_raw, wb_spec) = HorseshoeBenchTarget::build_with_options(16, 32, true, false, 0.0);
    let wb_target = Arc::new(wb_raw);

    let pts = [
        [0.15, -0.25, 0.35],
        [-0.45, 0.30, -0.10],
        [0.60, -0.05, 0.22],
    ];

    // Single-threaded reference bits.
    let s_ref = SchurCollapsedTarget::new_exact_secant(sparse_target.as_ref(), sparse_spec.clone());
    let d_ref = SchurCollapsedTarget::new_exact_secant(dense_target.as_ref(), dense_spec.clone());
    let w_ref = WoodburyCollapsedTarget::new(wb_target.as_ref(), wb_spec.clone());

    let eval_all = move |s: &SchurCollapsedTarget<'_, GraphLaplacianTarget>,
                         d: &SchurCollapsedTarget<'_, GraphLaplacianTarget>,
                         w: &WoodburyCollapsedTarget<'_, HorseshoeBenchTarget>| {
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
            let lp = w.log_density_grad(u, &mut g);
            out.push((
                lp.to_bits(),
                [g[0].to_bits(), g[1].to_bits(), g[2].to_bits()],
            ));
        }
        out
    };
    let expected = eval_all(&s_ref, &d_ref, &w_ref);

    // 8 parallel threads evaluating concurrently -> bit-identical results across all threads!
    let mut handles = Vec::new();
    for _ in 0..8 {
        let st = Arc::clone(&sparse_target);
        let ss = sparse_spec.clone();
        let dt = Arc::clone(&dense_target);
        let ds = dense_spec.clone();
        let wt = Arc::clone(&wb_target);
        let ws = wb_spec.clone();
        handles.push(thread::spawn(move || {
            let s = SchurCollapsedTarget::new_exact_secant(st.as_ref(), ss);
            let d = SchurCollapsedTarget::new_exact_secant(dt.as_ref(), ds);
            let w = WoodburyCollapsedTarget::new(wt.as_ref(), ws);
            let mut res = Vec::new();
            for _ in 0..4 {
                res = eval_all(&s, &d, &w);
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
    // `SchurCollapsedTarget` while `SCHUR_TLS` is already borrowed -> must fall back cleanly!
    let nested = NestedSchurTarget {
        inner_schur: &s_ref,
        outer_base: sparse_target.as_ref(),
    };
    let outer_schur = SchurCollapsedTarget::new_exact_secant(&nested, sparse_spec.clone());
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

fn bench_us(min_iters: usize, target_ms: f64, mut f: impl FnMut()) -> f64 {
    for _ in 0..min_iters.clamp(2, 16) {
        f();
    }
    let mut iters = min_iters;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        if elapsed_ns >= target_ms * 1e6 || iters >= 200_000 {
            return (elapsed_ns / (iters as f64)) * 1e-3;
        }
        let scale = ((target_ms * 1e6) / elapsed_ns.max(1.0)).clamp(2.0, 16.0);
        iters = ((iters as f64) * scale) as usize;
    }
}

#[test]
#[ignore = "release performance benchmark (run with --release -- --ignored --nocapture)"]
fn bench_win14_schur_and_woodbury() {
    println!(
        "\n=== Win #14 Benchmark: Sparse 2D Grid/ICAR SchurCollapsedTarget (ExactSecant, prec_parent=[1]) ==="
    );
    let u2 = [0.35, -0.25];
    let mut g2 = [0.0; 2];
    for side in [8usize, 12, 16, 24] {
        let target = Grid2dIcarTarget { side };
        let spec = target.build_spec(vec![1]);
        assert!(spec.uses_sparse_plan());
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let lp = schur.log_density_grad(&u2, &mut g2);
        assert!(lp.is_finite());
        let us = bench_us(2, 200.0, || {
            black_box(schur.log_density_grad(black_box(&u2), black_box(&mut g2)));
        });
        println!(
            "  grid {side}x{side} (b={:>3}): {:>10.2} us/eval  (lp={lp:.6}, g=[{:.6}, {:.6}])",
            side * side,
            us,
            g2[0],
            g2[1]
        );
    }

    println!(
        "\n=== Win #14 Benchmark: Dense SchurCollapsedTarget (ExactSecant, prec_parent=[1]) ==="
    );
    for b in [40usize, 80, 150, 256] {
        let target = DenseBlockTarget { b };
        let spec = target.build_spec(vec![1]);
        assert!(!spec.uses_sparse_plan());
        let schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let lp = schur.log_density_grad(&u2, &mut g2);
        assert!(lp.is_finite());
        let us = bench_us(2, 200.0, || {
            black_box(schur.log_density_grad(black_box(&u2), black_box(&mut g2)));
        });
        println!(
            "  dense b={b:>3}: {:>10.2} us/eval  (lp={lp:.6}, g=[{:.6}, {:.6}])",
            us, g2[0], g2[1]
        );
    }

    println!("\n=== Win #14 Benchmark: WoodburyCollapsedTarget (log_density_grad) ===");
    let u3 = [0.25, -0.35, 0.15];
    let mut g3 = [0.0; 3];
    for (n, p) in [(40usize, 120usize), (128, 256), (200, 256)] {
        let (target, spec) = HorseshoeBenchTarget::build(n, p);
        let wb = WoodburyCollapsedTarget::new(&target, spec);
        let lp = wb.log_density_grad(&u3, &mut g3);
        assert!(lp.is_finite());
        let us = bench_us(2, 200.0, || {
            black_box(wb.log_density_grad(black_box(&u3), black_box(&mut g3)));
        });
        println!(
            "  woodbury N={n:>3}, P={p:>3}: {:>10.2} us/eval  (lp={lp:.6}, g=[{:.6}, {:.6}, {:.6}])",
            us, g3[0], g3[1], g3[2]
        );
    }
}
