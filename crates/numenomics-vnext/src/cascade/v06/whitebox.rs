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

use core::cell::RefCell;

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::simd;
use numenomics_ir::{
    AffinePeel, CompiledScalarExpr, ModelGraph, StructuralFunnelEdge, TapeScratch,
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
    u_diff: Vec<f64>,
    /// Cached per-unique root-only `log_scale` values `phi` and `exp(phi)`.
    uniq_scale_phi: Vec<f64>,
    uniq_scale_exp: Vec<f64>,
    /// Cached per-unique root-only `loc` values `mu`.
    uniq_loc_mu: Vec<f64>,
    /// Accumulated VJP multipliers for unique root-only expressions.
    uniq_scale_mult: Vec<f64>,
    uniq_loc_mult: Vec<f64>,
    /// Per-edge cached `(exp_phi, mu)` for chained (non-root) funnel edges.
    edge_exp_phi: Vec<f64>,
    edge_mu: Vec<f64>,
    tape: TapeScratch,
}

impl WhiteBoxScratch {
    fn new() -> Self {
        Self {
            u: Vec::new(),
            z: Vec::new(),
            grad_z: Vec::new(),
            grad_u: Vec::new(),
            adj_u: Vec::new(),
            dir_z: Vec::new(),
            hvp_z: Vec::new(),
            u_diff: Vec::new(),
            uniq_scale_phi: Vec::new(),
            uniq_scale_exp: Vec::new(),
            uniq_loc_mu: Vec::new(),
            uniq_scale_mult: Vec::new(),
            uniq_loc_mult: Vec::new(),
            edge_exp_phi: Vec::new(),
            edge_mu: Vec::new(),
            tape: TapeScratch::default(),
        }
    }

    #[inline]
    fn ensure_len(&mut self, dim: usize, n_edges: usize, n_uniq_scale: usize, n_uniq_loc: usize) {
        if self.u.len() != dim {
            self.u.resize(dim, 0.0);
            self.z.resize(dim, 0.0);
            self.grad_z.resize(dim, 0.0);
            self.grad_u.resize(dim, 0.0);
            self.adj_u.resize(dim, 0.0);
            self.dir_z.resize(dim, 0.0);
            self.hvp_z.resize(dim, 0.0);
            self.u_diff.resize(dim, 0.0);
        }
        if self.edge_exp_phi.len() < n_edges {
            self.edge_exp_phi.resize(n_edges, 0.0);
            self.edge_mu.resize(n_edges, 0.0);
        }
        if self.uniq_scale_phi.len() < n_uniq_scale {
            self.uniq_scale_phi.resize(n_uniq_scale, 0.0);
            self.uniq_scale_exp.resize(n_uniq_scale, 0.0);
            self.uniq_scale_mult.resize(n_uniq_scale, 0.0);
        }
        if self.uniq_loc_mu.len() < n_uniq_loc {
            self.uniq_loc_mu.resize(n_uniq_loc, 0.0);
            self.uniq_loc_mult.resize(n_uniq_loc, 0.0);
        }
    }
}

thread_local! {
    static WHITEBOX_TLS: RefCell<WhiteBoxScratch> = RefCell::new(WhiteBoxScratch::new());
}

/// Children belonging to a root-only plate group sharing identical `(scale_group, loc_group)`.
enum PlateChildren {
    Contiguous(core::ops::Range<usize>),
    Indexed(Vec<usize>),
}

/// Batched root-only plate group sharing one `(scale_group, loc_group)` pair.
struct RootPlateGroup {
    scale_group: usize,
    loc_group: Option<usize>,
    children: PlateChildren,
}

/// Non-root (chained) funnel edge depending on an earlier funnel child.
struct ChainedEdge {
    child: usize,
    scale_group: Option<usize>,
    loc_group: Option<usize>,
    chained_scale: Option<CompiledScalarExpr>,
    chained_loc: Option<CompiledScalarExpr>,
}

/// Exact Layer-2 white-box pulled-back target `v -> u(v) -> z(u(v))`.
pub struct StructuralPulledTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    dim: usize,
    peel: Option<AffinePeel>,
    funnel_edges: Vec<StructuralFunnelEdge>,
    funnel_is_child: Vec<bool>,
    uniq_scale: Vec<CompiledScalarExpr>,
    uniq_loc: Vec<CompiledScalarExpr>,
    root_plates: Vec<RootPlateGroup>,
    chained_edges: Vec<ChainedEdge>,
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
        let funnel_edges: Vec<StructuralFunnelEdge> = if enable_funnel && mg.dim == dim {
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

        // Deduplicate root-only scale and location expressions and batch root-only children
        // into compact contiguous/indexed plate groups (zero per-edge struct bloat or branching!).
        let mut uniq_scale: Vec<CompiledScalarExpr> = Vec::new();
        let mut uniq_loc: Vec<CompiledScalarExpr> = Vec::new();
        let mut raw_plates: Vec<(usize, Option<usize>, Vec<usize>)> = Vec::new();
        let mut chained_edges: Vec<ChainedEdge> = Vec::new();

        let is_root_only = |expr: &CompiledScalarExpr| -> bool {
            expr.deps.iter().all(|&s| s < dim && !funnel_is_child[s])
        };

        for e in &funnel_edges {
            let (scale_group, chained_scale) = if is_root_only(&e.log_scale_expr) {
                let g = uniq_scale
                    .iter()
                    .position(|u| u == &e.log_scale_expr)
                    .unwrap_or_else(|| {
                        uniq_scale.push(e.log_scale_expr.clone());
                        uniq_scale.len() - 1
                    });
                (Some(g), None)
            } else {
                (None, Some(e.log_scale_expr.clone()))
            };

            let (loc_group, chained_loc) = match &e.loc_expr {
                Some(loc) if is_root_only(loc) => {
                    let g = uniq_loc.iter().position(|u| u == loc).unwrap_or_else(|| {
                        uniq_loc.push(loc.clone());
                        uniq_loc.len() - 1
                    });
                    (Some(g), None)
                }
                Some(loc) => (None, Some(loc.clone())),
                None => (None, None),
            };

            if let (Some(sg), None) = (scale_group, &chained_loc) {
                if let Some(p) = raw_plates
                    .iter_mut()
                    .find(|p| p.0 == sg && p.1 == loc_group)
                {
                    p.2.push(e.child);
                } else {
                    raw_plates.push((sg, loc_group, vec![e.child]));
                }
            } else {
                chained_edges.push(ChainedEdge {
                    child: e.child,
                    scale_group,
                    loc_group,
                    chained_scale,
                    chained_loc,
                });
            }
        }

        let root_plates = raw_plates
            .into_iter()
            .map(|(scale_group, loc_group, mut children)| {
                children.sort_unstable();
                let is_contig =
                    !children.is_empty() && children.windows(2).all(|w| w[1] == w[0] + 1);
                let plate_children = if is_contig {
                    let start = children[0];
                    let end = start + children.len();
                    PlateChildren::Contiguous(start..end)
                } else {
                    PlateChildren::Indexed(children)
                };
                RootPlateGroup {
                    scale_group,
                    loc_group,
                    children: plate_children,
                }
            })
            .collect();

        Self {
            inner,
            dim,
            peel,
            funnel_edges,
            funnel_is_child,
            uniq_scale,
            uniq_loc,
            root_plates,
            chained_edges,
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

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut WhiteBoxScratch) -> R) -> R {
        let dim = self.dim;
        let n_edges = self.chained_edges.len();
        let n_us = self.uniq_scale.len();
        let n_ul = self.uniq_loc.len();
        WHITEBOX_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_len(dim, n_edges, n_us, n_ul);
                f(&mut sc)
            } else {
                let mut sc = WhiteBoxScratch::new();
                sc.ensure_len(dim, n_edges, n_us, n_ul);
                f(&mut sc)
            }
        })
    }

    /// Execute compiled funnel forward pass `v -> sc.u`, caching `exp(phi)` and `mu` in `sc`.
    #[inline]
    fn eval_funnel_forward_cached(&self, v: &[f64], sc: &mut WhiteBoxScratch) -> f64 {
        sc.u.copy_from_slice(v);
        for (g, expr) in self.uniq_scale.iter().enumerate() {
            let phi = expr.eval_val(v, &mut sc.tape);
            sc.uniq_scale_phi[g] = phi;
            sc.uniq_scale_exp[g] = phi.exp();
        }
        for (g, expr) in self.uniq_loc.iter().enumerate() {
            sc.uniq_loc_mu[g] = expr.eval_val(v, &mut sc.tape);
        }
        let mut log_det = 0.0_f64;
        // 1. Batched root-only plate groups (unit-stride vectorizable when contiguous).
        for plate in &self.root_plates {
            let phi = sc.uniq_scale_phi[plate.scale_group];
            let exp_phi = sc.uniq_scale_exp[plate.scale_group];
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            match &plate.children {
                PlateChildren::Contiguous(range) => {
                    simd::funnel_plate_forward(
                        &v[range.clone()],
                        mu,
                        exp_phi,
                        &mut sc.u[range.clone()],
                    );
                    #[allow(clippy::cast_precision_loss)]
                    {
                        log_det += (range.len() as f64) * phi;
                    }
                }
                PlateChildren::Indexed(idxs) => {
                    for &c in idxs {
                        sc.u[c] = mu + exp_phi * v[c];
                    }
                    #[allow(clippy::cast_precision_loss)]
                    {
                        log_det += (idxs.len() as f64) * phi;
                    }
                }
            }
        }
        // 2. Chained (non-root) edges in topological order.
        for (idx, edge) in self.chained_edges.iter().enumerate() {
            let (phi, exp_phi) = match edge.scale_group {
                Some(g) => (sc.uniq_scale_phi[g], sc.uniq_scale_exp[g]),
                None => {
                    let expr = edge.chained_scale.as_ref().expect("chained scale");
                    let p = expr.eval_val(&sc.u, &mut sc.tape);
                    let ep = p.exp();
                    sc.edge_exp_phi[idx] = ep;
                    (p, ep)
                }
            };
            let mu = match edge.loc_group {
                Some(g) => sc.uniq_loc_mu[g],
                None => match &edge.chained_loc {
                    Some(loc) => {
                        let m = loc.eval_val(&sc.u, &mut sc.tape);
                        sc.edge_mu[idx] = m;
                        m
                    }
                    None => 0.0,
                },
            };
            sc.u[edge.child] = mu + exp_phi * v[edge.child];
            log_det += phi;
        }
        log_det
    }

    /// Exact reverse-topological VJP pullback reusing forward-cached `exp(phi)` and `mu`
    /// and batching shared root-only parent adjoints into a single tape reverse pass.
    #[inline]
    fn eval_funnel_vjp_cached(&self, sc: &mut WhiteBoxScratch, grad_v: &mut [f64]) {
        let dim = self.dim;
        let n_us = self.uniq_scale.len();
        let n_ul = self.uniq_loc.len();
        sc.adj_u.copy_from_slice(&sc.grad_u);
        sc.uniq_scale_mult[..n_us].fill(0.0);
        sc.uniq_loc_mult[..n_ul].fill(0.0);

        // 1. Reverse pass over chained (non-root) edges first (they may depend on root children).
        for (idx, edge) in self.chained_edges.iter().enumerate().rev() {
            let c = edge.child;
            let g_c = sc.adj_u[c];
            let exp_phi = match edge.scale_group {
                Some(g) => sc.uniq_scale_exp[g],
                None => sc.edge_exp_phi[idx],
            };
            grad_v[c] = g_c * exp_phi;

            let mu = match edge.loc_group {
                Some(g) => {
                    sc.uniq_loc_mult[g] += g_c;
                    sc.uniq_loc_mu[g]
                }
                None => match &edge.chained_loc {
                    Some(loc) => {
                        loc.eval_val_and_accum_grad(&sc.u, g_c, &mut sc.adj_u, &mut sc.tape);
                        sc.edge_mu[idx]
                    }
                    None => 0.0,
                },
            };

            let mult_phi = g_c * (sc.u[c] - mu) + 1.0;
            match edge.scale_group {
                Some(g) => {
                    sc.uniq_scale_mult[g] += mult_phi;
                }
                None => {
                    let expr = edge.chained_scale.as_ref().expect("chained scale");
                    expr.eval_val_and_accum_grad(&sc.u, mult_phi, &mut sc.adj_u, &mut sc.tape);
                }
            }
        }

        // 2. Batched root-only plate groups (zero per-edge branching; unit-stride reductions).
        for plate in &self.root_plates {
            let exp_phi = sc.uniq_scale_exp[plate.scale_group];
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            let mut sum_gc = 0.0_f64;
            let mut sum_gc_u = 0.0_f64;
            let count: usize;
            match &plate.children {
                PlateChildren::Contiguous(range) => {
                    count = range.len();
                    let (sg, sgu) = simd::funnel_plate_vjp(
                        &sc.adj_u[range.clone()],
                        &sc.u[range.clone()],
                        mu,
                        exp_phi,
                        &mut grad_v[range.clone()],
                    );
                    sum_gc = sg;
                    sum_gc_u = sgu;
                }
                PlateChildren::Indexed(idxs) => {
                    count = idxs.len();
                    for &c in idxs {
                        let gc = sc.adj_u[c];
                        grad_v[c] = gc * exp_phi;
                        sum_gc += gc;
                        sum_gc_u += gc * (sc.u[c] - mu);
                    }
                }
            }
            if let Some(lg) = plate.loc_group {
                sc.uniq_loc_mult[lg] += sum_gc;
            }
            #[allow(clippy::cast_precision_loss)]
            {
                sc.uniq_scale_mult[plate.scale_group] += sum_gc_u + (count as f64);
            }
        }

        // 3. Backpropagate batched multipliers for each unique root-only expression ONCE.
        for (g, expr) in self.uniq_loc.iter().enumerate() {
            let mult = sc.uniq_loc_mult[g];
            if mult != 0.0 {
                expr.eval_val_and_accum_grad(&sc.u, mult, &mut sc.adj_u, &mut sc.tape);
            }
        }
        for (g, expr) in self.uniq_scale.iter().enumerate() {
            let mult = sc.uniq_scale_mult[g];
            if mult != 0.0 {
                expr.eval_val_and_accum_grad(&sc.u, mult, &mut sc.adj_u, &mut sc.tape);
            }
        }

        for j in 0..dim {
            if !self.funnel_is_child[j] {
                grad_v[j] = sc.adj_u[j];
            }
        }
    }

    /// Map peeled coordinates `u` to original coordinates `z = A^{-1} (u - b)`.
    fn apply_peel_forward(peel: &AffinePeel, u: &[f64], u_diff: &mut [f64], z: &mut [f64]) {
        let d = peel.dim;
        for c in 0..d {
            u_diff[c] = u[c] - peel.shift_b[c];
        }
        simd::gemv_row_major(&peel.matrix_a_inv, d, d, &u_diff[..d], &mut z[..d]);
    }

    /// Pull back gradient `grad_u = (A^{-1})^T grad_z`.
    fn apply_peel_vjp(peel: &AffinePeel, grad_z: &[f64], grad_u: &mut [f64]) {
        let d = peel.dim;
        grad_u[..d].fill(0.0);
        simd::gemv_t_accum_strided(&peel.matrix_a_inv, d, d, d, &grad_z[..d], &mut grad_u[..d]);
    }

    /// Map tangent direction `dir_u` to `dir_z = A^{-1} dir_u`.
    fn apply_peel_jvp(peel: &AffinePeel, dir_u: &[f64], dir_z: &mut [f64]) {
        let d = peel.dim;
        simd::gemv_row_major(&peel.matrix_a_inv, d, d, &dir_u[..d], &mut dir_z[..d]);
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
                let _ = self.eval_funnel_forward_cached(v, sc);
            }
            if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.u_diff, &mut sc.z);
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
        if v.len() != self.dim || !simd::all_finite(v) {
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let mut log_det = 0.0_f64;
            if self.funnel_edges.is_empty() {
                sc.u.copy_from_slice(v);
            } else {
                log_det += self.eval_funnel_forward_cached(v, sc);
            }
            if !log_det.is_finite() || !simd::all_finite(&sc.u) {
                return f64::NEG_INFINITY;
            }
            let lp = if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.u_diff, &mut sc.z);
                if !simd::all_finite(&sc.z) {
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
        if v.len() != self.dim || grad.len() != self.dim || !simd::all_finite(v) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| {
            let mut log_det = 0.0_f64;
            if self.funnel_edges.is_empty() {
                sc.u.copy_from_slice(v);
            } else {
                log_det += self.eval_funnel_forward_cached(v, sc);
            }
            if !log_det.is_finite() || !simd::all_finite(&sc.u) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let lp = if let Some(peel) = &self.peel {
                Self::apply_peel_forward(peel, &sc.u, &mut sc.u_diff, &mut sc.z);
                if !simd::all_finite(&sc.z) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                log_det -= peel.log_abs_det_a;
                let lp_z = self.inner.log_density_grad(&sc.z, &mut sc.grad_z);
                if !lp_z.is_finite() || !simd::all_finite(&sc.grad_z) {
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                Self::apply_peel_vjp(peel, &sc.grad_z, &mut sc.grad_u);
                lp_z
            } else {
                let lp_u = self.inner.log_density_grad(&sc.u, &mut sc.grad_u);
                if !lp_u.is_finite() || !simd::all_finite(&sc.grad_u) {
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
                self.eval_funnel_vjp_cached(sc, grad);
            }
            if simd::all_finite(grad) {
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
            || !simd::all_finite(v)
            || !simd::all_finite(dir)
        {
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        self.with_scratch(|sc| {
            let peel = self.peel.as_ref()?;
            Self::apply_peel_forward(peel, v, &mut sc.u_diff, &mut sc.z);
            Self::apply_peel_jvp(peel, dir, &mut sc.dir_z);
            let lp_z = self
                .inner
                .log_density_hvp(&sc.z, &sc.dir_z, &mut sc.hvp_z)?;
            if !lp_z.is_finite() || !simd::all_finite(&sc.hvp_z) {
                hvp_out.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            Self::apply_peel_vjp(peel, &sc.hvp_z, hvp_out);
            let total = lp_z - peel.log_abs_det_a;
            if total.is_finite() && simd::all_finite(hvp_out) {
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
