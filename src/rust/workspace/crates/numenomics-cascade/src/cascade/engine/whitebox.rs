//! Layer-2 White-Box structural diffeomorphism wrapper.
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
use numenomics_core::{simd, vmath};
use numenomics_ir::{
    AffinePeel, CompiledScalarExpr, ExprBatch, ExprBatchScratch, FunnelMap, FunnelMapScratch,
    ModelGraph, StructuralFunnelEdge, TapeScratch,
};

use crate::target::Target;

/// Approximate Gaussian likelihood `N(center; theta, 1 / information)` for one hierarchical child.
///
/// Any finite `information >= 0.0` and finite `center` define an exact, globally invertible
/// smooth partial-centering diffeomorphism with known log-Jacobian. `information == 0.0`
/// reduces identically to standard non-centering (`u[c] = mu + exp(phi) * v[c]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChildEvidence {
    /// Precision `I >= 0` contributed by the likelihood; `0.0` leaves the child non-centered.
    pub information: f64,
    /// Approximate likelihood center `h`.
    pub center: f64,
}

impl ChildEvidence {
    /// Returns `true` iff `information` is finite and non-negative and `center` is finite.
    #[must_use]
    #[inline]
    pub fn is_valid(self) -> bool {
        self.information.is_finite() && self.information >= 0.0 && self.center.is_finite()
    }

    /// Returns `true` iff this child has positive finite likelihood information.
    #[must_use]
    #[inline]
    pub fn is_active(self) -> bool {
        self.is_valid() && self.information > 0.0
    }
}

/// Compute `(mid, log_scale, q, 1 - q)` for smooth partial centering without overflow or
/// cancellation across arbitrary prior log-scales `phi` and positive `ev.information`.
///
/// Formally proved in `pudding/lean/src/Cascade/Transforms/GroupWhitening.lean`:
/// - `x = 2 * phi + ln(I)`
/// - `q = sigmoid(x)`, `omq = sigmoid(-x) = 1 - q`
/// - `mid = (1 - q) * mu + q * h`
/// - `ls = phi - 0.5 * softplus(x)`
///   `= -0.5 * (ln(I) + ln(1 + exp(-x)))` for `x >= 0` (avoids `phi - phi` cancellation)
///   `= phi - 0.5 * ln(1 + exp(x))` for `x < 0`
#[inline]
pub(crate) fn evidence_params(phi: f64, mu: f64, ev: ChildEvidence) -> (f64, f64, f64, f64) {
    if !(ev.information > 0.0) {
        return (mu, phi, 0.0, 1.0);
    }
    let ln_info = ev.information.ln();
    let x = 2.0 * phi + ln_info;
    let (q, omq, ls) = if x >= 0.0 {
        let ex = (-x).exp();
        let inv = 1.0 / (1.0 + ex);
        (inv, ex * inv, -0.5 * (ln_info + ex.ln_1p()))
    } else {
        let ex = x.exp();
        let inv = 1.0 / (1.0 + ex);
        (ex * inv, inv, phi - 0.5 * ex.ln_1p())
    };
    let mid = omq * mu + q * ev.center;
    (mid, ls, q, omq)
}

/// Reference to an evaluated expression value in [`EvidenceFunnelPlan`].
#[derive(Clone, Copy)]
enum ExprRef {
    Zero,
    Root(usize),
    Level(usize),
}

/// One topological level of funnel edges whose expressions depend only on roots and strictly
/// earlier levels. All non-root expressions in the level share a single compiled [`ExprBatch`].
struct EvidenceLevel {
    batch: Option<ExprBatch>,
    n_batch_out: usize,
    children: Vec<usize>,
    scale_refs: Vec<ExprRef>,
    loc_refs: Vec<ExprRef>,
    active: Vec<bool>,
    ln_info: Vec<f64>,
    center: Vec<f64>,
    any_active: bool,
}

/// Lazily allocated scratch buffers for the batched smooth partial-centering (`ChildEvidence`) path.
#[derive(Default)]
struct EvidenceScratch {
    adj_u: Vec<f64>,
    root_vals: Vec<f64>,
    root_seeds: Vec<f64>,
    root_sc: ExprBatchScratch,
    level_vals: Vec<Vec<f64>>,
    level_sc: Vec<ExprBatchScratch>,
    level_seeds: Vec<f64>,
    phi_buf: Vec<f64>,
    mu_buf: Vec<f64>,
    x_buf: Vec<f64>,
    ex_buf: Vec<f64>,
    tail_buf: Vec<f64>,
    ls_buf: Vec<f64>,
    exp_ls_buf: Vec<f64>,
    child_exp_phi: Vec<f64>,
    child_mid: Vec<f64>,
    child_q: Vec<f64>,
    child_omq: Vec<f64>,
}

impl EvidenceScratch {
    #[inline]
    fn ensure_len(
        &mut self,
        dim: usize,
        n_root_out: usize,
        levels: &[EvidenceLevel],
        max_level_edges: usize,
        max_level_out: usize,
    ) {
        if self.adj_u.len() != dim {
            self.adj_u.resize(dim, 0.0);
            self.child_exp_phi.resize(dim, 1.0);
            self.child_mid.resize(dim, 0.0);
            self.child_q.resize(dim, 0.0);
            self.child_omq.resize(dim, 1.0);
        }
        if self.root_vals.len() < n_root_out {
            self.root_vals.resize(n_root_out, 0.0);
            self.root_seeds.resize(n_root_out, 0.0);
        }
        if self.level_vals.len() < levels.len() {
            self.level_vals.resize_with(levels.len(), Vec::new);
            self.level_sc
                .resize_with(levels.len(), ExprBatchScratch::default);
        }
        for (vals, lv) in self.level_vals.iter_mut().zip(levels) {
            if vals.len() < lv.n_batch_out {
                vals.resize(lv.n_batch_out, 0.0);
            }
        }
        if self.level_seeds.len() < max_level_out {
            self.level_seeds.resize(max_level_out, 0.0);
        }
        if self.phi_buf.len() < max_level_edges {
            self.phi_buf.resize(max_level_edges, 0.0);
            self.mu_buf.resize(max_level_edges, 0.0);
            self.x_buf.resize(max_level_edges, 0.0);
            self.ex_buf.resize(max_level_edges, 0.0);
            self.tail_buf.resize(max_level_edges, 0.0);
            self.ls_buf.resize(max_level_edges, 0.0);
            self.exp_ls_buf.resize(max_level_edges, 0.0);
        }
    }
}

/// Level-batched [`ExprBatch`] forward/VJP evaluator for active smooth partial centering
/// (`ChildEvidence`). Eliminates per-edge scalar `eval_val`, `reverse_grad`, and libm `exp`/`ln`
/// calls by compiling root and per-level expressions into hash-consed [`ExprBatch`] programs and
/// evaluating partial-centering transforms and exponentials with `vmath`.
struct EvidenceFunnelPlan {
    funnel_is_child: Vec<bool>,
    root_batch: Option<ExprBatch>,
    n_root_out: usize,
    levels: Vec<EvidenceLevel>,
    max_level_edges: usize,
    max_level_out: usize,
}

impl EvidenceFunnelPlan {
    fn compile(
        funnel_edges: &[StructuralFunnelEdge],
        child_evidence: &[ChildEvidence],
        dim: usize,
    ) -> Self {
        let mut funnel_is_child = vec![false; dim];
        for e in funnel_edges {
            if e.child < dim {
                funnel_is_child[e.child] = true;
            }
        }
        let is_root_only = |expr: &CompiledScalarExpr| -> bool {
            expr.deps.iter().all(|&s| s < dim && !funnel_is_child[s])
        };

        // Topological level of each coordinate: `0` for roots, `1 + max dep level` for children.
        let mut coord_depth = vec![0_usize; dim];
        let mut by_level: Vec<Vec<&StructuralFunnelEdge>> = Vec::new();
        for e in funnel_edges {
            let mut dep_depth = 0_usize;
            for &s in &e.log_scale_expr.deps {
                if s < dim {
                    dep_depth = dep_depth.max(coord_depth[s]);
                }
            }
            if let Some(loc) = &e.loc_expr {
                for &s in &loc.deps {
                    if s < dim {
                        dep_depth = dep_depth.max(coord_depth[s]);
                    }
                }
            }
            if e.child < dim {
                coord_depth[e.child] = dep_depth + 1;
            }
            if by_level.len() <= dep_depth {
                by_level.resize_with(dep_depth + 1, Vec::new);
            }
            by_level[dep_depth].push(e);
        }

        let mut root_exprs: Vec<CompiledScalarExpr> = Vec::new();
        let intern = |pool: &mut Vec<CompiledScalarExpr>, expr: &CompiledScalarExpr| -> usize {
            pool.iter().position(|u| u == expr).unwrap_or_else(|| {
                pool.push(expr.clone());
                pool.len() - 1
            })
        };

        let mut levels = Vec::with_capacity(by_level.len());
        let mut max_level_edges = 0_usize;
        let mut max_level_out = 0_usize;

        for edges in by_level {
            let mut level_exprs: Vec<CompiledScalarExpr> = Vec::new();
            let m = edges.len();
            let mut children = Vec::with_capacity(m);
            let mut scale_refs = Vec::with_capacity(m);
            let mut loc_refs = Vec::with_capacity(m);

            for e in edges {
                children.push(e.child);
                let sref = if is_root_only(&e.log_scale_expr) {
                    ExprRef::Root(intern(&mut root_exprs, &e.log_scale_expr))
                } else {
                    ExprRef::Level(intern(&mut level_exprs, &e.log_scale_expr))
                };
                scale_refs.push(sref);

                let lref = match &e.loc_expr {
                    None => ExprRef::Zero,
                    Some(loc) if is_root_only(loc) => ExprRef::Root(intern(&mut root_exprs, loc)),
                    Some(loc) => ExprRef::Level(intern(&mut level_exprs, loc)),
                };
                loc_refs.push(lref);
            }

            let n_batch_out = level_exprs.len();
            let batch = if level_exprs.is_empty() {
                None
            } else {
                Some(
                    ExprBatch::compile(level_exprs.iter(), dim)
                        .expect("valid funnel edges compile into ExprBatch"),
                )
            };
            max_level_edges = max_level_edges.max(m);
            max_level_out = max_level_out.max(n_batch_out);
            levels.push(EvidenceLevel {
                batch,
                n_batch_out,
                children,
                scale_refs,
                loc_refs,
                active: vec![false; m],
                ln_info: vec![0.0; m],
                center: vec![0.0; m],
                any_active: false,
            });
        }

        let n_root_out = root_exprs.len();
        let root_batch = if root_exprs.is_empty() {
            None
        } else {
            Some(
                ExprBatch::compile(root_exprs.iter(), dim)
                    .expect("valid root funnel expressions compile into ExprBatch"),
            )
        };

        let mut plan = Self {
            funnel_is_child,
            root_batch,
            n_root_out,
            levels,
            max_level_edges,
            max_level_out,
        };
        plan.update_evidence(child_evidence);
        plan
    }

    fn update_evidence(&mut self, child_evidence: &[ChildEvidence]) {
        for level in &mut self.levels {
            let mut any_active = false;
            for (k, &c) in level.children.iter().enumerate() {
                let ev = child_evidence.get(c).copied().unwrap_or_default();
                if ev.information > 0.0 {
                    level.active[k] = true;
                    level.ln_info[k] = ev.information.ln();
                    level.center[k] = ev.center;
                    any_active = true;
                } else {
                    level.active[k] = false;
                    level.ln_info[k] = 0.0;
                    level.center[k] = 0.0;
                }
            }
            level.any_active = any_active;
        }
    }

    #[inline]
    fn forward(&self, v: &[f64], u: &mut [f64], sc: &mut EvidenceScratch) -> f64 {
        sc.ensure_len(
            v.len(),
            self.n_root_out,
            &self.levels,
            self.max_level_edges,
            self.max_level_out,
        );
        u.copy_from_slice(v);
        if let Some(rb) = &self.root_batch {
            rb.eval(v, &mut sc.root_vals[..self.n_root_out], &mut sc.root_sc);
        }

        let mut log_det = 0.0_f64;
        for (lv_idx, level) in self.levels.iter().enumerate() {
            let m = level.children.len();
            if let Some(lb) = &level.batch {
                lb.eval(
                    u,
                    &mut sc.level_vals[lv_idx][..level.n_batch_out],
                    &mut sc.level_sc[lv_idx],
                );
            }
            let lvals = &sc.level_vals[lv_idx];
            for k in 0..m {
                let phi = match level.scale_refs[k] {
                    ExprRef::Root(i) => sc.root_vals[i],
                    ExprRef::Level(i) => lvals[i],
                    ExprRef::Zero => 0.0,
                };
                let mu = match level.loc_refs[k] {
                    ExprRef::Zero => 0.0,
                    ExprRef::Root(i) => sc.root_vals[i],
                    ExprRef::Level(i) => lvals[i],
                };
                sc.phi_buf[k] = phi;
                sc.mu_buf[k] = mu;
                sc.x_buf[k] = if level.active[k] {
                    2.0 * phi + level.ln_info[k]
                } else {
                    0.0
                };
            }
            if level.any_active {
                vmath::exp_neg_abs_and_ln1p(
                    &sc.x_buf[..m],
                    &mut sc.ex_buf[..m],
                    &mut sc.tail_buf[..m],
                );
            }
            for k in 0..m {
                let c = level.children[k];
                let phi = sc.phi_buf[k];
                let mu = sc.mu_buf[k];
                if level.active[k] {
                    let x = sc.x_buf[k];
                    let ex = sc.ex_buf[k];
                    let tail = sc.tail_buf[k];
                    let inv = 1.0 / (1.0 + ex);
                    let (q, omq, ls) = if x >= 0.0 {
                        (inv, ex * inv, -0.5 * (level.ln_info[k] + tail))
                    } else {
                        (ex * inv, inv, phi - 0.5 * tail)
                    };
                    sc.ls_buf[k] = ls;
                    sc.child_mid[c] = omq * mu + q * level.center[k];
                    sc.child_q[c] = q;
                    sc.child_omq[c] = omq;
                } else {
                    sc.ls_buf[k] = phi;
                    sc.child_mid[c] = mu;
                    sc.child_q[c] = 0.0;
                    sc.child_omq[c] = 1.0;
                }
                log_det += sc.ls_buf[k];
            }
            vmath::exp(&sc.ls_buf[..m], &mut sc.exp_ls_buf[..m]);
            for k in 0..m {
                let c = level.children[k];
                let s = sc.exp_ls_buf[k];
                sc.child_exp_phi[c] = s;
                u[c] = sc.child_mid[c] + s * v[c];
            }
        }
        log_det
    }

    #[inline]
    fn pull_back(&self, u: &[f64], grad_u: &[f64], grad_v: &mut [f64], sc: &mut EvidenceScratch) {
        let dim = u.len();
        sc.adj_u.copy_from_slice(grad_u);
        sc.root_seeds[..self.n_root_out].fill(0.0);

        for (lv_idx, level) in self.levels.iter().enumerate().rev() {
            let n_out = level.n_batch_out;
            sc.level_seeds[..n_out].fill(0.0);
            let lvals = &sc.level_vals[lv_idx];
            for k in 0..level.children.len() {
                let c = level.children[k];
                let g_c = sc.adj_u[c];
                grad_v[c] = g_c * sc.child_exp_phi[c];
                let mu = match level.loc_refs[k] {
                    ExprRef::Zero => 0.0,
                    ExprRef::Root(i) => sc.root_vals[i],
                    ExprRef::Level(i) => lvals[i],
                };
                let (mult_mu, mult_phi) = if level.active[k] {
                    let omq = sc.child_omq[c];
                    let q = sc.child_q[c];
                    let mid = sc.child_mid[c];
                    (
                        g_c * omq,
                        omq * (g_c * (2.0 * q * (level.center[k] - mu) + (u[c] - mid)) + 1.0),
                    )
                } else {
                    (g_c, g_c * (u[c] - mu) + 1.0)
                };
                match level.loc_refs[k] {
                    ExprRef::Zero => {}
                    ExprRef::Root(i) => sc.root_seeds[i] += mult_mu,
                    ExprRef::Level(i) => sc.level_seeds[i] += mult_mu,
                }
                match level.scale_refs[k] {
                    ExprRef::Zero => {}
                    ExprRef::Root(i) => sc.root_seeds[i] += mult_phi,
                    ExprRef::Level(i) => sc.level_seeds[i] += mult_phi,
                }
            }
            if let Some(lb) = &level.batch {
                lb.accumulate_vjp(
                    &sc.level_seeds[..n_out],
                    &mut sc.adj_u,
                    &mut sc.level_sc[lv_idx],
                );
            }
        }

        if let Some(rb) = &self.root_batch {
            rb.accumulate_vjp(
                &sc.root_seeds[..self.n_root_out],
                &mut sc.adj_u,
                &mut sc.root_sc,
            );
        }

        for j in 0..dim {
            if !self.funnel_is_child[j] {
                grad_v[j] = sc.adj_u[j];
            }
        }
    }
}

#[derive(Default)]
struct WhiteBoxScratch {
    u: Vec<f64>,
    z: Vec<f64>,
    grad_z: Vec<f64>,
    grad_u: Vec<f64>,
    dir_z: Vec<f64>,
    hvp_z: Vec<f64>,
    u_diff: Vec<f64>,
    funnel: FunnelMapScratch,
    evidence: EvidenceScratch,
}

impl WhiteBoxScratch {
    fn ensure_len(&mut self, dim: usize) {
        if self.u.len() != dim {
            for buf in [
                &mut self.u,
                &mut self.z,
                &mut self.grad_z,
                &mut self.grad_u,
                &mut self.dir_z,
                &mut self.hvp_z,
                &mut self.u_diff,
            ] {
                buf.resize(dim, 0.0);
            }
        }
    }
}

thread_local! {
    static WHITEBOX_TLS: RefCell<WhiteBoxScratch> = RefCell::new(WhiteBoxScratch::default());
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
    /// Frozen partial non-centering exponent `alpha_c in [0, 1]` of each edge; `1.0`, fully
    /// non-centered, by default.
    alpha: Vec<f64>,
    /// `funnel_edges` with these exponents; `None` iff there are no edges.
    funnel: Option<FunnelMap>,
    /// Per-edge frozen approximate likelihood evidence `(I_c, h_c)`, indexed by child coordinate.
    /// Defaults to `ChildEvidence::default()` (`information = 0.0`, purely non-centered).
    child_evidence: Vec<ChildEvidence>,
    /// Active smooth partial-centering evaluator; `None` when every child has `information == 0.0`,
    /// preserving the batched [`FunnelMap`] fast path with zero overhead.
    evidence_plan: Option<EvidenceFunnelPlan>,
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
        let alpha = vec![1.0; funnel_edges.len()];
        // Edges that are no triangular map are left out; non-centering is optional.
        let funnel = FunnelMap::compile(&funnel_edges, &alpha, dim)
            .ok()
            .filter(|_| !funnel_edges.is_empty());
        let (funnel_edges, alpha) = if funnel.is_some() {
            (funnel_edges, alpha)
        } else {
            (Vec::new(), Vec::new())
        };
        let peel_already_applied = peel_already_applied && peel.is_some();
        let child_evidence = vec![ChildEvidence::default(); dim];
        Self {
            inner,
            dim,
            peel,
            peel_already_applied,
            funnel_edges,
            alpha,
            funnel,
            child_evidence,
            evidence_plan: None,
        }
    }

    /// Child coordinates in topological edge order.
    pub fn children(&self) -> impl Iterator<Item = usize> + '_ {
        self.funnel_edges.iter().map(|e| e.child)
    }

    /// True if all active funnel edges have zero group-whitening evidence (`information == 0.0`).
    #[must_use]
    pub const fn all_evidence_zero(&self) -> bool {
        self.evidence_plan.is_none()
    }

    /// Number of funnel edges with active (`information > 0.0`) group-whitening evidence.
    #[must_use]
    pub fn n_whitened_children(&self) -> usize {
        self.funnel_edges
            .iter()
            .filter(|e| {
                e.child < self.child_evidence.len() && self.child_evidence[e.child].is_active()
            })
            .count()
    }

    /// Borrow the per-edge [`ChildEvidence`] ordered like `funnel_edges`.
    #[must_use]
    pub fn evidence(&self) -> Vec<ChildEvidence> {
        self.funnel_edges
            .iter()
            .map(|e| {
                self.child_evidence
                    .get(e.child)
                    .copied()
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Freeze per-edge approximate likelihood [`ChildEvidence`] (ordered like `funnel_edges`).
    ///
    /// Returns `false` and leaves the target untouched if `new_evidence.len() != n_funnel_edges()`
    /// or any entry has negative/non-finite `information` or non-finite `center`.
    pub fn set_evidence(&mut self, new_evidence: &[ChildEvidence]) -> bool {
        if new_evidence.len() != self.funnel_edges.len()
            || !new_evidence.iter().all(|e| e.is_valid())
        {
            return false;
        }
        let mut all_zero = true;
        for (e, &ev) in self.funnel_edges.iter().zip(new_evidence) {
            if e.child < self.dim {
                let norm = if ev.information > 0.0 {
                    all_zero = false;
                    ev
                } else {
                    ChildEvidence::default()
                };
                self.child_evidence[e.child] = norm;
            }
        }
        if all_zero {
            self.evidence_plan = None;
        } else {
            if let Some(plan) = &mut self.evidence_plan {
                plan.update_evidence(&self.child_evidence);
            } else {
                self.evidence_plan = Some(EvidenceFunnelPlan::compile(
                    &self.funnel_edges,
                    &self.child_evidence,
                    self.dim,
                ));
            }
            if !self.all_alpha_one() {
                self.alpha.fill(1.0);
                if self.funnel.is_some() {
                    let map = FunnelMap::compile(&self.funnel_edges, &self.alpha, self.dim);
                    self.funnel = Some(map.expect("these edges compiled with other exponents"));
                }
            }
        }
        true
    }

    /// Map current working coordinates `v` forward to peeled coordinates `u`.
    #[must_use]
    pub fn funnel_forward_to_u(&self, v: &[f64]) -> Vec<f64> {
        if self.funnel_edges.is_empty() || v.len() != self.dim {
            return v.to_vec();
        }
        self.with_scratch(|sc| {
            let _ = self.funnel_forward(v, sc);
            sc.u.clone()
        })
    }

    /// Exact inverse map `u -> v` for a candidate per-edge `evidence` slice (ordered like
    /// `funnel_edges`).
    #[must_use]
    pub fn funnel_inverse_from_u(&self, u: &[f64], evidence: &[ChildEvidence]) -> Vec<f64> {
        if self.funnel_edges.is_empty() || u.len() != self.dim {
            return u.to_vec();
        }
        let mut v = u.to_vec();
        let mut tape = TapeScratch::default();
        for (i, e) in self.funnel_edges.iter().enumerate() {
            if e.child >= self.dim {
                continue;
            }
            let phi = e.log_scale_expr.eval_val(u, &mut tape);
            let mu = e
                .loc_expr
                .as_ref()
                .map_or(0.0, |loc| loc.eval_val(u, &mut tape));
            let ev = evidence.get(i).copied().unwrap_or_default();
            let (mid, ls, _, _) = evidence_params(phi, mu, ev);
            v[e.child] = (u[e.child] - mid) * (-ls).exp();
        }
        v
    }

    /// Evaluate the prior `(loc, log_scale)` of every funnel edge at peeled coordinates `u`.
    #[must_use]
    pub fn priors_at_u(&self, u: &[f64], tape: &mut TapeScratch) -> Vec<(f64, f64)> {
        self.funnel_edges
            .iter()
            .map(|e| {
                let loc = e
                    .loc_expr
                    .as_ref()
                    .map_or(0.0, |expr| expr.eval_val(u, tape));
                let phi = e.log_scale_expr.eval_val(u, tape);
                (loc, phi)
            })
            .collect()
    }

    /// True if all active funnel edges use full non-centering (`alpha_c == 1.0`).
    #[must_use]
    pub fn all_alpha_one(&self) -> bool {
        self.alpha.iter().all(|&a| a >= 1.0)
    }

    /// Per-edge partial non-centering exponents `alpha` (ordered like `funnel_edges`).
    #[must_use]
    pub fn alpha(&self) -> Vec<f64> {
        self.alpha.clone()
    }

    /// Freeze per-edge partial non-centering exponents `alpha_c in [0, 1]` (ordered like
    /// `funnel_edges`). Call at most once at the end of Stage-1 warmup strictly before
    /// Stage-2 metric fitting and Stage-3 freeze.
    pub fn set_alpha(&mut self, new_alpha: &[f64]) {
        for (i, a) in self.alpha.iter_mut().enumerate() {
            let raw = new_alpha.get(i).copied().unwrap_or(1.0);
            *a = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
        self.child_evidence.fill(ChildEvidence::default());
        self.evidence_plan = None;
        if self.funnel.is_some() {
            let map = FunnelMap::compile(&self.funnel_edges, &self.alpha, self.dim);
            self.funnel = Some(map.expect("these edges compiled with other exponents"));
        }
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
        let mut u = v_old.to_vec();
        let mut v_new = v_old.to_vec();
        let mut tape = TapeScratch::default();
        for (i, e) in self.funnel_edges.iter().enumerate() {
            let c = e.child;
            let a_old = old_alpha.get(i).copied().unwrap_or(1.0);
            let a_new = new_alpha.get(i).copied().unwrap_or(1.0);
            let phi = e.log_scale_expr.eval_val(&u, &mut tape);
            let mu = e
                .loc_expr
                .as_ref()
                .map_or(0.0, |loc| loc.eval_val(&u, &mut tape));
            u[c] = mu + (a_old * phi).exp() * v_old[c];
            v_new[c] = ((a_old - a_new) * phi).exp() * v_old[c];
        }
        v_new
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
        WHITEBOX_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_len(self.dim);
                f(&mut sc)
            } else {
                let mut sc = WhiteBoxScratch::default();
                sc.ensure_len(self.dim);
                f(&mut sc)
            }
        })
    }

    /// Write `u(v)` to `sc.u`; returns the log-Jacobian of the funnel.
    fn funnel_forward(&self, v: &[f64], sc: &mut WhiteBoxScratch) -> f64 {
        if let Some(plan) = &self.evidence_plan {
            plan.forward(v, &mut sc.u, &mut sc.evidence)
        } else if let Some(funnel) = &self.funnel {
            funnel.forward(v, &mut sc.u, &mut sc.funnel)
        } else {
            sc.u.copy_from_slice(v);
            0.0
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
            let _ = self.funnel_forward(v, sc);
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
            let mut log_det = self.funnel_forward(v, sc);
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
            let mut log_det = self.funnel_forward(v, sc);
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
            if let Some(plan) = &self.evidence_plan {
                plan.pull_back(&sc.u, &sc.grad_u, grad, &mut sc.evidence);
            } else if let Some(funnel) = &self.funnel {
                funnel.pull_back(&sc.grad_u, grad, &mut sc.funnel);
            } else {
                grad.copy_from_slice(&sc.grad_u);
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

/// Fail-closed structural detector for Layer-2 `ESS + ASIS` (`C3-A3`) uncollapsed
/// latent-Gaussian GP / GMRF blocks (`NumenomicsPPL.V010EllipticalAsis`, `pudding#189`).
///
/// Enforces exact exclusion of:
/// - models already collapsed or owned by [`crate::cascade::engine::gp_collapse`]
///   (`gp_collapsed_already || gp_collapse::is_gp_collapsed_model(mg)`),
/// - models without an uncollapsed latent Gaussian block (`mg.ess_asis_gp.is_none()`),
/// - models with unsupported distribution modifiers (`has_unsupported_modifiers == true`),
/// - post-peel specs whose affine peel is disabled or unavailable,
/// - latent dimensions outside `ESS_ASIS_MIN_LATENT_DIM..=ESS_ASIS_MAX_LATENT_DIM` (`4..=512`),
/// - hyperparameter dimensions outside `1..=ESS_ASIS_MAX_PHI_DIM` (`1..=8`),
/// - invalid/overlapping coordinate partitions or uncompilable `phi_prior_graph`.
///
/// # Errors
/// Returns an [`EssAsisDeclineReason`] describing the exact structural invariant that failed
/// whenever the model cannot soundly be routed to `ESS + ASIS`.
pub fn select_ess_asis_gp(
    mg: &ModelGraph,
    has_affine_peel: bool,
    gp_collapsed_already: bool,
) -> Result<
    &numenomics_ir::EssAsisGpSpec,
    crate::cascade::engine::elliptical_asis::EssAsisDeclineReason,
> {
    use crate::cascade::engine::elliptical_asis::{
        ESS_ASIS_MAX_LATENT_DIM, ESS_ASIS_MAX_PHI_DIM, ESS_ASIS_MIN_LATENT_DIM,
        EssAsisDeclineReason,
    };
    use crate::cascade::engine::gp_collapse::is_gp_collapsed_model;

    if gp_collapsed_already || is_gp_collapsed_model(mg) {
        return Err(EssAsisDeclineReason::AlreadyCollapsedByGpCollapse);
    }
    let Some(spec) = mg.ess_asis_gp() else {
        return Err(EssAsisDeclineReason::NoUncollapsedLatentGaussianBlock);
    };
    if !mg.has_verified_ess_asis_gp() {
        return Err(EssAsisDeclineReason::UnverifiedProvenance);
    }
    if spec.has_unsupported_modifiers() {
        return Err(EssAsisDeclineReason::UnsupportedModifier);
    }
    if (spec.requires_affine_peel() || mg.requires_affine_peel || mg.affine_peel.is_some())
        && !has_affine_peel
    {
        return Err(EssAsisDeclineReason::RequiresAffinePeelUnavailable);
    }
    if spec.n_latent() < ESS_ASIS_MIN_LATENT_DIM {
        return Err(EssAsisDeclineReason::LatentDimTooSmall {
            dim_f: spec.n_latent(),
            min_dim: ESS_ASIS_MIN_LATENT_DIM,
        });
    }
    if spec.n_latent() > ESS_ASIS_MAX_LATENT_DIM {
        return Err(EssAsisDeclineReason::LatentDimTooLarge {
            dim_f: spec.n_latent(),
            max_dim: ESS_ASIS_MAX_LATENT_DIM,
        });
    }
    let d_phi = spec.phi_coords().len();
    if d_phi == 0 || d_phi > ESS_ASIS_MAX_PHI_DIM {
        return Err(EssAsisDeclineReason::HyperDimOutOfRange {
            dim_phi: d_phi,
            max_dim: ESS_ASIS_MAX_PHI_DIM,
        });
    }
    if !spec.is_valid_partition(mg.dim) {
        return Err(EssAsisDeclineReason::InvalidSpecification(format!(
            "phi_coords ({d_phi}) + latent_coords ({}) do not partition 0..{}",
            spec.latent_coords().len(),
            mg.dim
        )));
    }
    if !spec.validate_expr_tapes() {
        return Err(EssAsisDeclineReason::InvalidSpecification(
            "scalar expression tape failed slot/bounds validation".to_owned(),
        ));
    }
    if numenomics_ir::CompiledDensity::compile(spec.phi_prior_graph())
        .map_or(true, |cd| cd.dim() != d_phi)
    {
        return Err(EssAsisDeclineReason::InvalidSpecification(
            "phi_prior_graph failed compilation or dimension check".to_owned(),
        ));
    }
    Ok(spec)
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

    #[test]
    fn non_finite_and_overflow_inputs_return_neg_infinity_with_zero_grad() {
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
        let mg = ModelGraph::from_factor_graph("overflow", g);
        let pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);

        for v in [
            [1000.0, 1.0],
            [1000.0, 0.0],
            [f64::NAN, 0.5],
            [0.5, f64::INFINITY],
        ] {
            let mut grad = [99.0; 2];
            assert_eq!(pulled.log_density(&v), f64::NEG_INFINITY);
            assert_eq!(pulled.log_density_grad(&v, &mut grad), f64::NEG_INFINITY);
            assert_eq!(grad, [0.0, 0.0]);
        }
    }

    struct LinearTarget {
        weights: Vec<f64>,
    }

    impl Target for LinearTarget {
        fn dim(&self) -> usize {
            self.weights.len()
        }

        fn log_density(&self, u: &[f64]) -> f64 {
            u.iter().zip(&self.weights).map(|(x, w)| x * w).sum()
        }

        fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
            grad.copy_from_slice(&self.weights);
            self.log_density(u)
        }
    }

    #[test]
    fn child_evidence_roundtrip_vjp_and_extreme_scales() {
        // 4D nested hierarchy: root u0 (log_tau1), root u1 (mu), root-plate child u2 | (u1, u0),
        // chained child u3 | (u2, 0.5 * u2 + u0).
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[4], false).unwrap();
        let u0 = g.var(blk, 0);
        let u1 = g.var(blk, 1);
        let u2 = g.var(blk, 2);
        let u3 = g.var(blk, 3);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        g.add_factor("p1", FactorKind::StdNormal, core::slice::from_ref(&u1))
            .unwrap();
        g.add_factor(
            "p2",
            FactorKind::Normal,
            &[u2.clone(), u1, u0.clone().exp()],
        )
        .unwrap();
        g.add_factor(
            "p3",
            FactorKind::Normal,
            &[u3, u2.clone(), (Expr::c(0.5) * u2 + u0).exp()],
        )
        .unwrap();
        let mg = ModelGraph::from_factor_graph("nested_evidence", g);
        assert_eq!(mg.funnel_edges.len(), 2);

        let target = LinearTarget {
            weights: vec![0.7, -0.4, 1.1, -0.8],
        };
        let mut pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);
        assert!(pulled.all_evidence_zero());

        // Invalid evidence must be rejected without mutating state.
        for bad in [
            ChildEvidence {
                information: -1.0,
                center: 0.0,
            },
            ChildEvidence {
                information: f64::NAN,
                center: 0.0,
            },
            ChildEvidence {
                information: f64::INFINITY,
                center: 0.0,
            },
            ChildEvidence {
                information: 1.0,
                center: f64::NAN,
            },
        ] {
            assert!(!pulled.set_evidence(&[bad, ChildEvidence::default()]));
            assert!(pulled.all_evidence_zero());
        }
        assert!(!pulled.set_evidence(&[ChildEvidence::default()]));

        // Check non-centered (I=0), moderate (I=4), and centered-limit (I=1e12) regimes.
        let v = [-0.6, 0.9, -1.3, 0.8];
        let cases = [
            [ChildEvidence::default(), ChildEvidence::default()],
            [
                ChildEvidence {
                    information: 4.0,
                    center: -0.5,
                },
                ChildEvidence {
                    information: 12.0,
                    center: 1.2,
                },
            ],
            [
                ChildEvidence {
                    information: 1e12,
                    center: 2.3,
                },
                ChildEvidence {
                    information: 0.0,
                    center: 0.0,
                },
            ],
        ];
        let eps = 1e-6_f64;
        for ev in cases {
            assert!(pulled.set_evidence(&ev));
            assert_eq!(pulled.evidence(), ev);

            // Exact forward/inverse roundtrip u(v) -> v.
            let u = pulled.funnel_forward_to_u(&v);
            let v_back = pulled.funnel_inverse_from_u(&u, &ev);
            let rt_tol = if ev[0].information > 1e8 { 1e-9 } else { 1e-12 };
            for (got, want) in v_back.iter().zip(&v) {
                assert!(
                    (got - want).abs() < rt_tol * (1.0 + want.abs()),
                    "{got} vs {want}"
                );
            }

            // Centered limit check for I = 1e12: u[2] sits near center 2.3 with scale ~1e-6.
            if ev[0].information > 1e10 {
                let expected_u2 = ev[0].center + ev[0].information.sqrt().recip() * v[2];
                assert!((u[2] - expected_u2).abs() < 1e-10);
            }

            // VJP gradient parity vs central finite differences.
            let mut grad = [0.0; 4];
            let lp = pulled.log_density_grad(&v, &mut grad);
            assert!(lp.is_finite());
            for j in 0..4 {
                let mut vp = v;
                let mut vm = v;
                vp[j] += eps;
                vm[j] -= eps;
                let fd = (pulled.log_density(&vp) - pulled.log_density(&vm)) / (2.0 * eps);
                let tol = 1e-6 * (1.0 + fd.abs());
                assert!(
                    (grad[j] - fd).abs() < tol,
                    "ev={ev:?} j={j}: analytic={} fd={fd}",
                    grad[j]
                );
            }
        }

        // Extreme log-scales phi = ±50 and ±800: must remain finite without overflow or cancellation.
        let extreme_ev = [
            ChildEvidence {
                information: 4.0,
                center: -1.0,
            },
            ChildEvidence::default(),
        ];
        assert!(pulled.set_evidence(&extreme_ev));
        for phi in [50.0_f64, -50.0, 800.0, -800.0] {
            let (mid, ls, q, omq) = evidence_params(phi, 3.0, extreme_ev[0]);
            assert!(mid.is_finite() && ls.is_finite() && q.is_finite() && omq.is_finite());
            if phi > 0.0 {
                assert!((mid - (-1.0)).abs() < 1e-12);
                assert!((ls - (-0.5 * 4.0_f64.ln())).abs() < 1e-12);
                assert!((q - 1.0).abs() < 1e-12);
            } else {
                assert!((mid - 3.0).abs() < 1e-12);
                assert!((ls - phi).abs() < 1e-12);
                assert!(q.abs() < 1e-12);
            }
        }
        // Single-edge extreme target evaluation (phi = ±50): exact finite density & gradient.
        let mut g1 = FactorGraph::new();
        let b1 = g1.add_block("u", VarType::Continuous, &[2], false).unwrap();
        let x0 = g1.var(b1, 0);
        let x1 = g1.var(b1, 1);
        g1.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&x0))
            .unwrap();
        g1.add_factor("p1", FactorKind::Normal, &[x1, Expr::c(3.0), x0.exp()])
            .unwrap();
        let mg1 = ModelGraph::from_factor_graph("extreme_1edge", g1);
        let lin1 = LinearTarget {
            weights: vec![0.0, 1.0],
        };
        let mut p1 = StructuralPulledTarget::from_model_graph(&lin1, &mg1, false, true);
        assert!(p1.set_evidence(&[extreme_ev[0]]));
        for phi in [50.0_f64, -50.0, 800.0, -800.0] {
            let mut g_out = [0.0; 2];
            let lp = p1.log_density_grad(&[phi, 1.0], &mut g_out);
            assert!(lp.is_finite(), "phi={phi} lp={lp}");
            assert!(g_out.iter().all(|x| x.is_finite()), "phi={phi} g={g_out:?}");
        }
    }

    #[test]
    fn evidence_funnel_expr_batch_dyadic_and_3level_matches_scalar_and_richardson_fd() {
        // Build a 2-level dyadic-network-shaped funnel DAG (6 roots + 26 household + 156 dyad = 188 dims)
        // mirroring `friends_dyadic_network`, plus check exact parity against scalar `evidence_params`
        // and 4th-order Richardson FD (<= 1e-10).
        let h_cnt = 13_usize;
        let k_cnt = 78_usize;
        let dim = 6 + 2 * h_cnt + 2 * k_cnt;
        let mut g = FactorGraph::new();
        let blk = g
            .add_block("u", VarType::Continuous, &[dim], false)
            .unwrap();
        let u: Vec<Expr> = (0..dim).map(|i| g.var(blk, i)).collect();
        for r in 0..6 {
            g.add_factor(format!("r{r}"), FactorKind::StdNormal, &[u[r].clone()])
                .unwrap();
        }
        let sg = u[1].clone().exp();
        let sr = u[2].clone().exp();
        let rho_gr = Expr::c(2.0) * (Expr::c(2.0) * u[3].clone()).sigmoid() - Expr::c(1.0);
        let sech_gr = (Expr::c(1.0) - rho_gr.clone().square()).sqrt();
        let sd = u[4].clone().exp();
        let rho_d = Expr::c(2.0) * (Expr::c(2.0) * u[5].clone()).sigmoid() - Expr::c(1.0);
        let sech_d = (Expr::c(1.0) - rho_d.clone().square()).sqrt();

        for hh in 0..h_cnt {
            let ig = 6 + 2 * hh;
            let ir = ig + 1;
            g.add_factor(
                format!("gh{hh}"),
                FactorKind::Normal,
                &[u[ig].clone(), Expr::c(0.0), sg.clone()],
            )
            .unwrap();
            let loc = sr.clone() * rho_gr.clone() * u[ig].clone() / sg.clone();
            let scale = sr.clone() * sech_gr.clone();
            g.add_factor(
                format!("rh{hh}"),
                FactorKind::Normal,
                &[u[ir].clone(), loc, scale],
            )
            .unwrap();
        }
        let off_d = 6 + 2 * h_cnt;
        for kk in 0..k_cnt {
            let i0 = off_d + 2 * kk;
            let i1 = i0 + 1;
            g.add_factor(
                format!("dab{kk}"),
                FactorKind::Normal,
                &[u[i0].clone(), Expr::c(0.0), sd.clone()],
            )
            .unwrap();
            let loc = rho_d.clone() * u[i0].clone();
            let scale = sd.clone() * sech_d.clone();
            g.add_factor(
                format!("dba{kk}"),
                FactorKind::Normal,
                &[u[i1].clone(), loc, scale],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("dyadic_funnel", g);
        assert_eq!(mg.funnel_edges.len(), 2 * h_cnt + 2 * k_cnt);

        let weights: Vec<f64> = (0..dim).map(|i| ((i as f64 + 1.0) * 0.43).sin()).collect();
        let target = LinearTarget { weights };
        let mut pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);

        // Two distinct evidence updates to test both `compile` and `update_evidence`.
        for round in 0..2 {
            let ev: Vec<ChildEvidence> = (0..mg.funnel_edges.len())
                .map(|i| {
                    if (i + round) % 5 == 0 {
                        ChildEvidence::default()
                    } else {
                        ChildEvidence {
                            information: 0.5 + ((i * 7 + round * 3) % 19) as f64 * 0.8,
                            center: ((i as f64 + round as f64) * 0.37).cos() * 1.5,
                        }
                    }
                })
                .collect();
            assert!(pulled.set_evidence(&ev));
            assert_eq!(
                pulled.evidence_plan.as_ref().expect("plan").levels.len(),
                2,
                "dyadic funnel should decompose into exactly 2 topological ExprBatch levels"
            );

            let v: Vec<f64> = (0..dim)
                .map(|i| ((i as f64 + 0.5 + round as f64) * 0.29).sin() * 0.6)
                .collect();
            let mut grad = vec![0.0; dim];
            let lp = pulled.log_density_grad(&v, &mut grad);
            let lp_val = pulled.log_density(&v);
            assert!((lp - lp_val).abs() <= 1e-13 * lp.abs().max(1.0));

            // Compare against direct scalar forward evaluation of every edge.
            let mut u_ref = v.clone();
            let mut ld_ref = 0.0;
            let mut tape = TapeScratch::default();
            for (i, e) in mg.funnel_edges.iter().enumerate() {
                let phi = e.log_scale_expr.eval_val(&u_ref, &mut tape);
                let mu = e
                    .loc_expr
                    .as_ref()
                    .map_or(0.0, |loc| loc.eval_val(&u_ref, &mut tape));
                let (mid, ls, _, _) = evidence_params(phi, mu, ev[i]);
                u_ref[e.child] = mid + ls.exp() * v[e.child];
                ld_ref += ls;
            }
            let lp_ref = target.log_density(&u_ref) + ld_ref;
            assert!(
                (lp - lp_ref).abs() <= 1e-12 * lp_ref.abs().max(1.0),
                "round {round}: lp={lp} vs ref={lp_ref}"
            );

            // 4th-order Richardson FD on all 6 roots + sample of level-0 & level-1 children.
            let top = grad.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
            let step = 1e-3;
            let probe_coords = [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                14,
                15,
                off_d,
                off_d + 1,
                dim - 2,
                dim - 1,
            ];
            for &j in &probe_coords {
                let at = |d: f64| {
                    let mut pt = v.clone();
                    pt[j] += d;
                    pulled.log_density(&pt)
                };
                let fd = (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                    / (12.0 * step);
                assert!(
                    (grad[j] - fd).abs() <= 1e-10 * top,
                    "round {round} coord {j}: analytic={} vs fd={fd}",
                    grad[j]
                );
            }
        }
    }
}
