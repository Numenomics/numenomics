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
    /// Per-edge cached `(exp_alpha_phi, mu)` for chained (non-root) funnel edges.
    edge_exp_phi: Vec<f64>,
    edge_mu: Vec<f64>,
    /// Per-child cached `exp(alpha_c * phi_c)` when partial non-centering (`!all_alpha_one`) is active.
    child_exp_phi: Vec<f64>,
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
            child_exp_phi: Vec::new(),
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
            self.child_exp_phi.resize(dim, 1.0);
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
    /// True when `inner` already operates in post-affine-peel coordinates `u = A * z + b`
    /// (including the `-ln|det A|` Jacobian), so evaluation skips `A^{-1}` / `A^{-T}` matvecs
    /// while [`Self::push_forward_draw`] / [`Self::push_forward_chains`] still map `u -> z`.
    peel_already_applied: bool,
    funnel_edges: Vec<StructuralFunnelEdge>,
    /// Per-edge frozen partial non-centering exponent `alpha_c in [0, 1]`, indexed by child coordinate.
    /// Defaults to `1.0` for all coordinates (fully non-centered).
    child_alpha: Vec<f64>,
    /// True when every active funnel edge has `alpha_c == 1.0`, enabling the zero-overhead SIMD plate fast path.
    all_alpha_one: bool,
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
            .field("peel_already_applied", &self.peel_already_applied)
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
        Self::from_model_graph_with_peeled_inner(inner, mg, enable_peel, enable_funnel, false)
    }

    /// Construct from a [`ModelGraph`] where `inner` may already operate directly in
    /// post-affine-peel coordinates `u = A * z + b` (e.g. a peeled [`CompiledDensity`]).
    ///
    /// When `peel_already_applied` is `true` and a valid affine peel is active, `log_density`,
    /// `log_density_grad`, and `log_density_hvp` skip the `A^{-1}` / `A^{-T}` matvecs while
    /// [`Self::push_forward_draw`] and [`Self::push_forward_chains`] still map draws back to
    /// original `z`-space.
    #[must_use]
    pub fn from_model_graph_with_peeled_inner(
        inner: &'a T,
        mg: &ModelGraph,
        enable_peel: bool,
        enable_funnel: bool,
        peel_already_applied: bool,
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

        let peel_already_applied = peel_already_applied && peel.is_some();
        let child_alpha = vec![1.0_f64; dim];
        Self {
            inner,
            dim,
            peel,
            peel_already_applied,
            funnel_edges,
            child_alpha,
            all_alpha_one: true,
            funnel_is_child,
            uniq_scale,
            uniq_loc,
            root_plates,
            chained_edges,
        }
    }

    /// True if all active funnel edges use full non-centering (`alpha_c == 1.0`).
    #[must_use]
    pub const fn all_alpha_one(&self) -> bool {
        self.all_alpha_one
    }

    /// Borrow the per-edge partial non-centering exponents `alpha` (ordered like `funnel_edges`).
    #[must_use]
    pub fn alpha(&self) -> Vec<f64> {
        self.funnel_edges
            .iter()
            .map(|e| {
                if e.child < self.child_alpha.len() {
                    self.child_alpha[e.child]
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// Freeze per-edge partial non-centering exponents `alpha_c in [0, 1]` (ordered like
    /// `funnel_edges`). Call at most once at the end of Stage-1 warmup strictly before
    /// Stage-2 metric fitting and Stage-3 freeze.
    pub fn set_alpha(&mut self, new_alpha: &[f64]) {
        let mut all_one = true;
        for (i, e) in self.funnel_edges.iter().enumerate() {
            if e.child < self.dim {
                let raw = new_alpha.get(i).copied().unwrap_or(1.0);
                let a = if raw.is_finite() {
                    raw.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.child_alpha[e.child] = a;
                if a != 1.0 {
                    all_one = false;
                }
            }
        }
        self.all_alpha_one = all_one;
    }

    /// Compute closed-form empirical Fisher contraction exponents `alpha_c in [0, 1]`
    /// with conservative deadband (`>= 0.75 -> 1.0`, `<= 0.15 -> 0.0`).
    ///
    /// Keeps prior-like coordinates (e.g. BNN plates) at `alpha_c = 1.0` while partially
    /// centering genuinely likelihood-dominated coordinates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn fit_partial_centering_alpha(
        &self,
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        current_alpha: &[f64],
    ) -> Vec<f64> {
        let n_edges = self.funnel_edges.len();
        let default_out: Vec<f64> = (0..n_edges)
            .map(|i| {
                let a = current_alpha.get(i).copied().unwrap_or(1.0);
                if a.is_finite() {
                    a.clamp(0.0, 1.0)
                } else {
                    1.0
                }
            })
            .collect();
        let n = positions.len().min(grads.len());
        if n_edges == 0 || n < 8 {
            return default_out;
        }
        let mut out = default_out;
        for (i, e) in self.funnel_edges.iter().enumerate() {
            let c = e.child;
            if c >= self.dim {
                continue;
            }
            let mut sum_v = 0.0_f64;
            let mut sum_g = 0.0_f64;
            let mut count = 0_usize;
            for t in 0..n {
                let q = &positions[t];
                let g = &grads[t];
                if q.len() == self.dim && g.len() == self.dim {
                    let vc = q[c];
                    let gc = g[c];
                    if vc.is_finite() && gc.is_finite() {
                        sum_v += vc;
                        sum_g += gc;
                        count += 1;
                    }
                }
            }
            if count < 8 {
                continue;
            }
            let inv_c = (count as f64).recip();
            let mean_v = sum_v * inv_c;
            let mean_g = sum_g * inv_c;
            let mut m2_v = 0.0_f64;
            let mut m2_g = 0.0_f64;
            for t in 0..n {
                let q = &positions[t];
                let g = &grads[t];
                if q.len() == self.dim && g.len() == self.dim {
                    let vc = q[c];
                    let gc = g[c];
                    if vc.is_finite() && gc.is_finite() {
                        let dv = vc - mean_v;
                        let dg = gc - mean_g;
                        m2_v += dv * dv;
                        m2_g += dg * dg;
                    }
                }
            }
            let denom = (count - 1) as f64;
            let var_v = m2_v / denom;
            let var_g = m2_g / denom;
            if !var_v.is_finite() || !var_g.is_finite() || var_v <= 0.0 || var_g <= 0.0 {
                continue;
            }
            let kappa = (var_v / var_g).sqrt().clamp(0.0, 1.0);
            out[i] = if kappa >= 0.75 {
                1.0
            } else if kappa <= 0.15 {
                0.0
            } else {
                kappa
            };
        }
        out
    }

    /// Exact bijection chain remapping from `v_old` (under `old_alpha`) to `v_new` (under
    /// `new_alpha`) preserving `u(v_new; new_alpha) == u(v_old; old_alpha)` identically.
    ///
    /// Both `old_alpha` and `new_alpha` are indexed like `funnel_edges` (length `n_funnel_edges`).
    #[must_use]
    pub fn remap_alpha(&self, v_old: &[f64], old_alpha: &[f64], new_alpha: &[f64]) -> Vec<f64> {
        if self.funnel_edges.is_empty() || v_old.len() != self.dim {
            return v_old.to_vec();
        }
        self.with_scratch(|sc| {
            // Forward-evaluate `u` using `old_alpha` so parent values are exact.
            sc.u.copy_from_slice(v_old);
            for (g, expr) in self.uniq_scale.iter().enumerate() {
                let phi = expr.eval_val(v_old, &mut sc.tape);
                sc.uniq_scale_phi[g] = phi;
            }
            for (g, expr) in self.uniq_loc.iter().enumerate() {
                sc.uniq_loc_mu[g] = expr.eval_val(v_old, &mut sc.tape);
            }
            let mut v_new = v_old.to_vec();
            let mut edge_pos = vec![0_usize; self.dim];
            for (i, e) in self.funnel_edges.iter().enumerate() {
                if e.child < self.dim {
                    edge_pos[e.child] = i;
                }
            }
            for plate in &self.root_plates {
                let phi = sc.uniq_scale_phi[plate.scale_group];
                let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
                match &plate.children {
                    PlateChildren::Contiguous(range) => {
                        for c in range.clone() {
                            let idx = edge_pos[c];
                            let a_old = old_alpha.get(idx).copied().unwrap_or(1.0);
                            let a_new = new_alpha.get(idx).copied().unwrap_or(1.0);
                            sc.u[c] = mu + (a_old * phi).exp() * v_old[c];
                            v_new[c] = ((a_old - a_new) * phi).exp() * v_old[c];
                        }
                    }
                    PlateChildren::Indexed(idxs) => {
                        for &c in idxs {
                            let idx = edge_pos[c];
                            let a_old = old_alpha.get(idx).copied().unwrap_or(1.0);
                            let a_new = new_alpha.get(idx).copied().unwrap_or(1.0);
                            sc.u[c] = mu + (a_old * phi).exp() * v_old[c];
                            v_new[c] = ((a_old - a_new) * phi).exp() * v_old[c];
                        }
                    }
                }
            }
            for edge in &self.chained_edges {
                let c = edge.child;
                let phi = match edge.scale_group {
                    Some(g) => sc.uniq_scale_phi[g],
                    None => edge
                        .chained_scale
                        .as_ref()
                        .expect("chained scale")
                        .eval_val(&sc.u, &mut sc.tape),
                };
                let mu = match edge.loc_group {
                    Some(g) => sc.uniq_loc_mu[g],
                    None => match &edge.chained_loc {
                        Some(loc) => loc.eval_val(&sc.u, &mut sc.tape),
                        None => 0.0,
                    },
                };
                let idx = edge_pos[c];
                let a_old = old_alpha.get(idx).copied().unwrap_or(1.0);
                let a_new = new_alpha.get(idx).copied().unwrap_or(1.0);
                sc.u[c] = mu + (a_old * phi).exp() * v_old[c];
                v_new[c] = ((a_old - a_new) * phi).exp() * v_old[c];
            }
            v_new
        })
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

    /// True if `inner` already operates in post-affine-peel coordinates `u = A * z + b`.
    #[must_use]
    pub const fn peel_already_applied(&self) -> bool {
        self.peel_already_applied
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

    /// Execute compiled funnel forward pass `v -> sc.u`, caching `exp(alpha * phi)` and `mu` in `sc`.
    #[inline]
    fn eval_funnel_forward_cached(&self, v: &[f64], sc: &mut WhiteBoxScratch) -> f64 {
        sc.u.copy_from_slice(v);
        let all_one = self.all_alpha_one;
        for (g, expr) in self.uniq_scale.iter().enumerate() {
            let phi = expr.eval_val(v, &mut sc.tape);
            sc.uniq_scale_phi[g] = phi;
            if all_one {
                sc.uniq_scale_exp[g] = phi.exp();
            }
        }
        for (g, expr) in self.uniq_loc.iter().enumerate() {
            sc.uniq_loc_mu[g] = expr.eval_val(v, &mut sc.tape);
        }
        let mut log_det = 0.0_f64;
        // 1. Batched root-only plate groups (unit-stride vectorizable when contiguous & all_alpha_one).
        for plate in &self.root_plates {
            let phi = sc.uniq_scale_phi[plate.scale_group];
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            if all_one {
                let exp_phi = sc.uniq_scale_exp[plate.scale_group];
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
            } else {
                match &plate.children {
                    PlateChildren::Contiguous(range) => {
                        for c in range.clone() {
                            let a_phi = self.child_alpha[c] * phi;
                            let exp_a = a_phi.exp();
                            sc.child_exp_phi[c] = exp_a;
                            sc.u[c] = mu + exp_a * v[c];
                            log_det += a_phi;
                        }
                    }
                    PlateChildren::Indexed(idxs) => {
                        for &c in idxs {
                            let a_phi = self.child_alpha[c] * phi;
                            let exp_a = a_phi.exp();
                            sc.child_exp_phi[c] = exp_a;
                            sc.u[c] = mu + exp_a * v[c];
                            log_det += a_phi;
                        }
                    }
                }
            }
        }
        // 2. Chained (non-root) edges in topological order.
        for (idx, edge) in self.chained_edges.iter().enumerate() {
            let c = edge.child;
            let (a_phi, exp_a) = if all_one {
                match edge.scale_group {
                    Some(g) => (sc.uniq_scale_phi[g], sc.uniq_scale_exp[g]),
                    None => {
                        let expr = edge.chained_scale.as_ref().expect("chained scale");
                        let p = expr.eval_val(&sc.u, &mut sc.tape);
                        let ep = p.exp();
                        sc.edge_exp_phi[idx] = ep;
                        (p, ep)
                    }
                }
            } else {
                let phi = match edge.scale_group {
                    Some(g) => sc.uniq_scale_phi[g],
                    None => edge
                        .chained_scale
                        .as_ref()
                        .expect("chained scale")
                        .eval_val(&sc.u, &mut sc.tape),
                };
                let ap = self.child_alpha[c] * phi;
                let ep = ap.exp();
                sc.edge_exp_phi[idx] = ep;
                (ap, ep)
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
            sc.u[c] = mu + exp_a * v[c];
            log_det += a_phi;
        }
        log_det
    }

    /// Exact reverse-topological VJP pullback reusing forward-cached `exp(alpha * phi)` and `mu`
    /// and batching shared root-only parent adjoints into a single tape reverse pass.
    #[inline]
    fn eval_funnel_vjp_cached(&self, sc: &mut WhiteBoxScratch, grad_v: &mut [f64]) {
        let dim = self.dim;
        let all_one = self.all_alpha_one;
        let n_us = self.uniq_scale.len();
        let n_ul = self.uniq_loc.len();
        sc.adj_u.copy_from_slice(&sc.grad_u);
        sc.uniq_scale_mult[..n_us].fill(0.0);
        sc.uniq_loc_mult[..n_ul].fill(0.0);

        // 1. Reverse pass over chained (non-root) edges first (they may depend on root children).
        for (idx, edge) in self.chained_edges.iter().enumerate().rev() {
            let c = edge.child;
            let g_c = sc.adj_u[c];
            let exp_a = if all_one {
                match edge.scale_group {
                    Some(g) => sc.uniq_scale_exp[g],
                    None => sc.edge_exp_phi[idx],
                }
            } else {
                sc.edge_exp_phi[idx]
            };
            grad_v[c] = g_c * exp_a;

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

            let alpha_c = if all_one { 1.0 } else { self.child_alpha[c] };
            let mult_phi = alpha_c * (g_c * (sc.u[c] - mu) + 1.0);
            if mult_phi != 0.0 {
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
        }

        // 2. Batched root-only plate groups (zero per-edge branching; unit-stride reductions when all_alpha_one).
        for plate in &self.root_plates {
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            if all_one {
                let exp_phi = sc.uniq_scale_exp[plate.scale_group];
                let sum_gc: f64;
                let sum_gc_u: f64;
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
                        let mut sg = 0.0_f64;
                        let mut sgu = 0.0_f64;
                        for &c in idxs {
                            let gc = sc.adj_u[c];
                            grad_v[c] = gc * exp_phi;
                            sg += gc;
                            sgu += gc * (sc.u[c] - mu);
                        }
                        sum_gc = sg;
                        sum_gc_u = sgu;
                    }
                }
                if let Some(lg) = plate.loc_group {
                    sc.uniq_loc_mult[lg] += sum_gc;
                }
                #[allow(clippy::cast_precision_loss)]
                {
                    sc.uniq_scale_mult[plate.scale_group] += sum_gc_u + (count as f64);
                }
            } else {
                let mut sum_gc = 0.0_f64;
                let mut sum_mult = 0.0_f64;
                match &plate.children {
                    PlateChildren::Contiguous(range) => {
                        for c in range.clone() {
                            let gc = sc.adj_u[c];
                            let exp_a = sc.child_exp_phi[c];
                            grad_v[c] = gc * exp_a;
                            sum_gc += gc;
                            sum_mult += self.child_alpha[c] * (gc * (sc.u[c] - mu) + 1.0);
                        }
                    }
                    PlateChildren::Indexed(idxs) => {
                        for &c in idxs {
                            let gc = sc.adj_u[c];
                            let exp_a = sc.child_exp_phi[c];
                            grad_v[c] = gc * exp_a;
                            sum_gc += gc;
                            sum_mult += self.child_alpha[c] * (gc * (sc.u[c] - mu) + 1.0);
                        }
                    }
                }
                if let Some(lg) = plate.loc_group {
                    sc.uniq_loc_mult[lg] += sum_gc;
                }
                sc.uniq_scale_mult[plate.scale_group] += sum_mult;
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
        if self.funnel_edges.is_empty() && self.peel_already_applied {
            let lp = self.inner.log_density(v);
            return if lp.is_finite() {
                lp
            } else {
                f64::NEG_INFINITY
            };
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
            let lp = if let Some(peel) = self.peel.as_ref().filter(|_| !self.peel_already_applied) {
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
        if self.funnel_edges.is_empty() && self.peel_already_applied {
            let lp = self.inner.log_density_grad(v, grad);
            if lp.is_finite() && simd::all_finite(grad) {
                return lp;
            }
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
            let lp = if let Some(peel) = self.peel.as_ref().filter(|_| !self.peel_already_applied) {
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
        if self.peel.is_none() || self.peel_already_applied {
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

    #[test]
    fn partial_centering_alpha_gradients_and_bijection_roundtrip() {
        let target = SaltedFunnelTarget {
            a: [[1.0, 0.0], [0.0, 1.0]],
            b: [0.0, 0.0],
            log_abs_det_a: 0.0,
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
        let mg = ModelGraph::from_factor_graph("partial", g);
        let mut pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);
        assert!(pulled.all_alpha_one());

        let v_nc = [-1.2_f64, 0.7_f64];
        let u_ref = pulled.push_forward_draw(&v_nc);

        let fd_eps = 1e-6_f64;
        for alpha in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            pulled.set_alpha(&[1.0]);
            let v_mapped = pulled.remap_alpha(&v_nc, &[1.0], &[alpha]);
            pulled.set_alpha(&[alpha]);
            assert_eq!(pulled.all_alpha_one(), alpha == 1.0);

            // Bijection roundtrip: u(v_mapped; alpha) == u(v_nc; 1.0).
            let u_mapped = pulled.push_forward_draw(&v_mapped);
            for (um, ur) in u_mapped.iter().zip(&u_ref) {
                assert!((um - ur).abs() < 1e-12, "alpha={alpha}: {um} vs {ur}");
            }

            // Remapping back to 1.0 recovers v_nc exactly.
            let v_back = pulled.remap_alpha(&v_mapped, &[alpha], &[1.0]);
            for (vb, vn) in v_back.iter().zip(&v_nc) {
                assert!((vb - vn).abs() < 1e-12, "alpha={alpha}: {vb} vs {vn}");
            }

            // Exact log-density and finite-difference gradient check.
            let mut grad = [0.0_f64; 2];
            let lp = pulled.log_density_grad(&v_mapped, &mut grad);
            let expected_lp = -0.5 * v_mapped[0] * v_mapped[0]
                - 0.5 * v_mapped[1] * v_mapped[1] * (2.0 * (alpha - 1.0) * v_mapped[0]).exp()
                + (alpha - 1.0) * v_mapped[0];
            assert!(
                (lp - expected_lp).abs() < 1e-11,
                "alpha={alpha}: {lp} vs {expected_lp}"
            );

            for j in 0..2 {
                let mut vp = v_mapped.clone();
                let mut vm = v_mapped.clone();
                vp[j] += fd_eps;
                vm[j] -= fd_eps;
                let fd = (pulled.log_density(&vp) - pulled.log_density(&vm)) / (2.0 * fd_eps);
                assert!(
                    (grad[j] - fd).abs() < 1e-6,
                    "alpha={alpha} j={j}: analytic={} vs fd={fd}",
                    grad[j]
                );
            }
        }

        // Verify empirical Fisher contraction deadband on synthetic prior-like vs likelihood-dominated samples.
        let n = 64_usize;
        let prior_pos: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![0.0, ((i as f64) - 31.5) / 18.5])
            .collect();
        let prior_grd: Vec<Vec<f64>> = prior_pos.iter().map(|p| vec![0.0, -p[1]]).collect();
        let a_prior = pulled.fit_partial_centering_alpha(&prior_pos, &prior_grd, &[1.0]);
        assert_eq!(a_prior, vec![1.0]);

        let lik_pos: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![0.0, (((i as f64) - 31.5) / 18.5) * 0.1])
            .collect();
        let lik_grd: Vec<Vec<f64>> = lik_pos.iter().map(|p| vec![0.0, -100.0 * p[1]]).collect();
        let a_lik = pulled.fit_partial_centering_alpha(&lik_pos, &lik_grd, &[1.0]);
        assert_eq!(a_lik, vec![0.0]);
    }
}
