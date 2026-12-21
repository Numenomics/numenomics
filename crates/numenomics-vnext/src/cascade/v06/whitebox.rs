//! Layer-2 White-Box structural diffeomorphism wrapper (`Cascade v0.6`).
//!
//! Composes Pass 0 (leading affine peeling `u = A * z + b`) and Pass 1 (acyclic
//! triangular hierarchical non-centering / Regularized Horseshoe / bivariate Cholesky
//! funnel bijection `u[c] = mu(u_pa) + exp(phi(u_pa)) * v[c]`) extracted from any
//! PPL-agnostic [`numenomics_ir::ModelGraph`] into a single exact, globally invertible
//! pulled-back [`Target`] with zero-allocation hot-path evaluation.
//!
//! Every target evaluation still flows through the wrapped [`Target`] (honestly metered
//! through `libapin_meter.so` when backed by `BridgeStan`), and exact change-of-variables
//! log-Jacobians (`-log|det A| + sum_c phi_c(u_pa)`) preserve evidence `Z` identically
//! (formally proved in `pudding/lean/src/Cascade/Transforms/StructuralPassAndContractV06.lean`).

use std::sync::Mutex;

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_ir::{
    AffinePeel, ModelGraph, StructuralFunnelEdge, TapeScratch, apply_funnel_forward,
    apply_funnel_vjp_with_mask,
};

use crate::target::Target;

struct WhiteBoxScratch {
    u: Vec<f64>,
    z: Vec<f64>,
    grad_z: Vec<f64>,
    grad_u: Vec<f64>,
    adj_u: Vec<f64>,
    dir_z: Vec<f64>,
    hvp_z: Vec<f64>,
    tape: TapeScratch,
}

impl WhiteBoxScratch {
    fn new(dim: usize) -> Self {
        Self {
            u: vec![0.0; dim],
            z: vec![0.0; dim],
            grad_z: vec![0.0; dim],
            grad_u: vec![0.0; dim],
            adj_u: vec![0.0; dim],
            dir_z: vec![0.0; dim],
            hvp_z: vec![0.0; dim],
            tape: TapeScratch::default(),
        }
    }
}

/// Exact Layer-2 white-box pulled-back target `v -> u(v) -> z(u(v))`.
pub struct StructuralPulledTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    dim: usize,
    peel: Option<AffinePeel>,
    funnel_edges: Vec<StructuralFunnelEdge>,
    funnel_is_child: Vec<bool>,
    pool: Mutex<Vec<WhiteBoxScratch>>,
}

impl<T: Target + ?Sized> core::fmt::Debug for StructuralPulledTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StructuralPulledTarget")
            .field("dim", &self.dim)
            .field("peeled", &self.peel.is_some())
            .field("funnel_edges", &self.funnel_edges.len())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> StructuralPulledTarget<'a, T> {
    /// Construct from a [`ModelGraph`], selectively enabling Pass 0 affine peeling and
    /// Pass 1 structural funnel non-centering.
    #[must_use]
    pub fn from_model_graph(
        inner: &'a T,
        mg: &ModelGraph,
        enable_peel: bool,
        enable_funnel: bool,
    ) -> Self {
        let dim = inner.dim();
        let peel = if enable_peel {
            mg.affine_peel
                .as_ref()
                .filter(|p| p.dim == dim && p.log_abs_det_a.is_finite())
                .cloned()
        } else {
            None
        };
        let funnel_edges = if enable_funnel && mg.dim == dim {
            mg.funnel_edges
                .iter()
                .filter(|e| {
                    // Astra P0.2: never apply a post-peel funnel edge to raw `z` coordinates.
                    peel.is_some()
                        || !(e.requires_affine_peel
                            || mg.requires_affine_peel
                            || mg.affine_peel.is_some())
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let mut funnel_is_child = vec![false; dim];
        for e in &funnel_edges {
            if e.child < dim {
                funnel_is_child[e.child] = true;
            }
        }
        Self {
            inner,
            dim,
            peel,
            funnel_edges,
            funnel_is_child,
            pool: Mutex::new(Vec::new()),
        }
    }

    /// True if neither Pass 0 peeling nor Pass 1 funnel non-centering is active.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.peel.is_none() && self.funnel_edges.is_empty()
    }

    /// True if Pass 0 affine peeling is active.
    #[must_use]
    pub const fn has_affine_peel(&self) -> bool {
        self.peel.is_some()
    }

    /// Borrow the active Pass 0 affine peel transform, if any.
    #[must_use]
    pub const fn affine_peel(&self) -> Option<&AffinePeel> {
        self.peel.as_ref()
    }

    /// Number of active Pass 1 structural funnel edges.
    #[must_use]
    pub fn n_funnel_edges(&self) -> usize {
        self.funnel_edges.len()
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut WhiteBoxScratch) -> R) -> R {
        let mut sc = self
            .pool
            .lock()
            .ok()
            .and_then(|mut p| p.pop())
            .unwrap_or_else(|| WhiteBoxScratch::new(self.dim));
        let r = f(&mut sc);
        if let Ok(mut p) = self.pool.lock() {
            p.push(sc);
        }
        r
    }

    /// Map peeled coordinates `u` to original coordinates `z = A^{-1} (u - b)`.
    fn apply_peel_forward(peel: &AffinePeel, u: &[f64], z: &mut [f64]) {
        let d = peel.dim;
        for row in 0..d {
            let row_off = row * d;
            let mut acc = 0.0_f64;
            for col in 0..d {
                acc += peel.matrix_a_inv[row_off + col] * (u[col] - peel.shift_b[col]);
            }
            z[row] = acc;
        }
    }

    /// Pull back gradient `grad_u = (A^{-1})^T grad_z`.
    fn apply_peel_vjp(peel: &AffinePeel, grad_z: &[f64], grad_u: &mut [f64]) {
        let d = peel.dim;
        grad_u.fill(0.0);
        for row in 0..d {
            let gz = grad_z[row];
            if gz == 0.0 {
                continue;
            }
            let row_off = row * d;
            for col in 0..d {
                grad_u[col] += peel.matrix_a_inv[row_off + col] * gz;
            }
        }
    }

    /// Map tangent direction `dir_u` to `dir_z = A^{-1} dir_u`.
    fn apply_peel_jvp(peel: &AffinePeel, dir_u: &[f64], dir_z: &mut [f64]) {
        let d = peel.dim;
        for row in 0..d {
            let row_off = row * d;
            let mut acc = 0.0_f64;
            for col in 0..d {
                acc += peel.matrix_a_inv[row_off + col] * dir_u[col];
            }
            dir_z[row] = acc;
        }
    }

    /// Push a single draw `v` forward into original target coordinates `z`.
    #[must_use]
    pub fn push_forward_draw(&self, v: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return v.to_vec();
        }
        self.with_scratch(|sc| {
            if self.funnel_edges.is_empty() {
                sc.u.copy_from_slice(v);
            } else {
                let _ = apply_funnel_forward(&self.funnel_edges, v, &mut sc.u, &mut sc.tape);
            }
            if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.z);
                sc.z.clone()
            } else {
                sc.u.clone()
            }
        })
    }

    /// Push all chains `[C][N][D]` forward into original target coordinates `z`.
    #[must_use]
    pub fn push_forward_chains(&self, chains: Vec<Vec<Vec<f64>>>) -> Vec<Vec<Vec<f64>>> {
        if self.is_identity() {
            return chains;
        }
        chains
            .into_iter()
            .map(|ch| ch.iter().map(|v| self.push_forward_draw(v)).collect())
            .collect()
    }
}

impl<T: Target + ?Sized> Target for StructuralPulledTarget<'_, T> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, v: &[f64]) -> f64 {
        if self.is_identity() {
            return self.inner.log_density(v);
        }
        if v.len() != self.dim || !v.iter().all(|x| x.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let mut log_det = 0.0_f64;
            if self.funnel_edges.is_empty() {
                sc.u.copy_from_slice(v);
            } else {
                log_det += apply_funnel_forward(&self.funnel_edges, v, &mut sc.u, &mut sc.tape);
            }
            if !log_det.is_finite() || !sc.u.iter().all(|x| x.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let lp = if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.z);
                if !sc.z.iter().all(|x| x.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                log_det -= peel.log_abs_det_a;
                self.inner.log_density(&sc.z)
            } else {
                self.inner.log_density(&sc.u)
            };
            let total = lp + log_det;
            if total.is_finite() {
                total
            } else {
                f64::NEG_INFINITY
            }
        })
    }

    fn log_density_grad(&self, v: &[f64], grad: &mut [f64]) -> f64 {
        if self.is_identity() {
            return self.inner.log_density_grad(v, grad);
        }
        if v.len() != self.dim || grad.len() != self.dim || !v.iter().all(|x| x.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let mut log_det = 0.0_f64;
            if self.funnel_edges.is_empty() {
                sc.u.copy_from_slice(v);
            } else {
                log_det += apply_funnel_forward(&self.funnel_edges, v, &mut sc.u, &mut sc.tape);
            }
            if !log_det.is_finite() || !sc.u.iter().all(|x| x.is_finite()) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let lp = if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.z);
                if !sc.z.iter().all(|x| x.is_finite()) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                log_det -= peel.log_abs_det_a;
                let lp_z = self.inner.log_density_grad(&sc.z, &mut sc.grad_z);
                if !lp_z.is_finite() || !sc.grad_z.iter().all(|g| g.is_finite()) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                Self::apply_peel_vjp(peel, &sc.grad_z, &mut sc.grad_u);
                lp_z
            } else {
                let lp_u = self.inner.log_density_grad(&sc.u, &mut sc.grad_u);
                if !lp_u.is_finite() || !sc.grad_u.iter().all(|g| g.is_finite()) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                lp_u
            };
            let total = lp + log_det;
            if !total.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            if self.funnel_edges.is_empty() {
                grad.copy_from_slice(&sc.grad_u);
            } else {
                apply_funnel_vjp_with_mask(
                    &self.funnel_edges,
                    &self.funnel_is_child,
                    &sc.u,
                    &sc.grad_u,
                    grad,
                    &mut sc.adj_u,
                    &mut sc.tape,
                );
            }
            if grad.iter().all(|g| g.is_finite()) {
                total
            } else {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        })
    }

    fn log_density_hvp(&self, v: &[f64], dir: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        // Exact linear HVP pullback is valid when no nonlinear funnel bijection is active.
        if !self.funnel_edges.is_empty() {
            return None;
        }
        if self.peel.is_none() {
            return self.inner.log_density_hvp(v, dir, hvp_out);
        }
        if v.len() != self.dim
            || dir.len() != self.dim
            || hvp_out.len() != self.dim
            || !v.iter().all(|x| x.is_finite())
            || !dir.iter().all(|x| x.is_finite())
        {
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        self.with_scratch(|sc| {
            let peel = self.peel.as_ref()?;
            Self::apply_peel_forward(peel, v, &mut sc.z);
            Self::apply_peel_jvp(peel, dir, &mut sc.dir_z);
            let lp_z = self
                .inner
                .log_density_hvp(&sc.z, &sc.dir_z, &mut sc.hvp_z)?;
            if !lp_z.is_finite() || !sc.hvp_z.iter().all(|h| h.is_finite()) {
                hvp_out.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            Self::apply_peel_vjp(peel, &sc.hvp_z, hvp_out);
            let total = lp_z - peel.log_abs_det_a;
            if total.is_finite() && hvp_out.iter().all(|h| h.is_finite()) {
                Some(total)
            } else {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
        })
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

    struct SaltedFunnelTarget {
        a: [[f64; 2]; 2],
        b: [f64; 2],
        log_abs_det_a: f64,
    }

    impl SaltedFunnelTarget {
        fn u_of(&self, z: &[f64]) -> [f64; 2] {
            [
                self.a[0][0] * z[0] + self.a[0][1] * z[1] + self.b[0],
                self.a[1][0] * z[0] + self.a[1][1] * z[1] + self.b[1],
            ]
        }
    }

    impl Target for SaltedFunnelTarget {
        fn dim(&self) -> usize {
            2
        }

        fn log_density(&self, z: &[f64]) -> f64 {
            let mut g = [0.0; 2];
            self.log_density_grad(z, &mut g)
        }

        fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
            let u = self.u_of(z);
            let tau = u[0];
            let th = u[1];
            let inv_s2 = (-2.0 * tau).exp();
            // tau ~ N(0, 1), th | tau ~ N(0, exp(tau))
            let lp = -0.5 * tau * tau - 0.5 * th * th * inv_s2 - tau + self.log_abs_det_a;
            let gu0 = -tau + th * th * inv_s2 - 1.0;
            let gu1 = -th * inv_s2;
            grad[0] = self.a[0][0] * gu0 + self.a[1][0] * gu1;
            grad[1] = self.a[0][1] * gu0 + self.a[1][1] * gu1;
            lp
        }
    }

    #[test]
    fn affine_peel_plus_funnel_flattens_salted_funnel_to_standard_normal() {
        let a = [[1.2, -0.5], [0.4, 0.9]];
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        let a_inv = vec![a[1][1] / det, -a[0][1] / det, -a[1][0] / det, a[0][0] / det];
        let b = [0.3, -0.7];
        let target = SaltedFunnelTarget {
            a,
            b,
            log_abs_det_a: det.abs().ln(),
        };

        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[2], false).unwrap();
        let u0 = g.var(blk, 0);
        let u1 = g.var(blk, 1);
        g.add_factor(
            "prior_u0",
            FactorKind::StdNormal,
            core::slice::from_ref(&u0),
        )
        .unwrap();
        g.add_factor(
            "prior_u1",
            FactorKind::Normal,
            &[u1, Expr::c(0.0), u0.exp()],
        )
        .unwrap();

        let mut mg = ModelGraph::from_factor_graph("test", g);
        mg.affine_peel = Some(AffinePeel {
            dim: 2,
            matrix_a: vec![a[0][0], a[0][1], a[1][0], a[1][1]],
            matrix_a_inv: a_inv,
            shift_b: b.to_vec(),
            log_abs_det_a: det.abs().ln(),
            peeled_var: "u".to_owned(),
        });
        assert_eq!(mg.funnel_edges.len(), 1);

        let pulled = StructuralPulledTarget::from_model_graph(&target, &mg, true, true);
        let v = [-1.7, 0.85];
        let mut grad = [0.0; 2];
        let lp = pulled.log_density_grad(&v, &mut grad);
        // Pulled-back density must equal exact standard normal -0.5*(v0^2 + v1^2)!
        let expected_lp = -0.5 * (v[0] * v[0] + v[1] * v[1]);
        assert!((lp - expected_lp).abs() < 1e-12, "lp={lp} vs {expected_lp}");
        assert!((grad[0] - (-v[0])).abs() < 1e-12);
        assert!((grad[1] - (-v[1])).abs() < 1e-12);

        // Verify push_forward_draw roundtrip.
        let z = pulled.push_forward_draw(&v);
        let u = target.u_of(&z);
        assert!((u[0] - v[0]).abs() < 1e-12);
        assert!((u[1] - v[0].exp() * v[1]).abs() < 1e-12);
    }
}
