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
    AffinePeel, CompiledScalarExpr, FunnelMap, FunnelMapScratch, ModelGraph, StructuralFunnelEdge,
    TapeScratch,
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

/// Lazily allocated scratch buffers for the smooth partial-centering (`ChildEvidence`) path.
#[derive(Default)]
struct EvidenceScratch {
    adj_u: Vec<f64>,
    uniq_scale_phi: Vec<f64>,
    uniq_loc_mu: Vec<f64>,
    uniq_scale_mult: Vec<f64>,
    uniq_loc_mult: Vec<f64>,
    edge_mu: Vec<f64>,
    child_exp_phi: Vec<f64>,
    child_mid: Vec<f64>,
    child_q: Vec<f64>,
    child_omq: Vec<f64>,
    tape: TapeScratch,
}

impl EvidenceScratch {
    #[inline]
    fn ensure_len(&mut self, dim: usize, n_edges: usize, n_uniq_scale: usize, n_uniq_loc: usize) {
        if self.adj_u.len() != dim {
            self.adj_u.resize(dim, 0.0);
            self.child_exp_phi.resize(dim, 1.0);
            self.child_mid.resize(dim, 0.0);
            self.child_q.resize(dim, 0.0);
            self.child_omq.resize(dim, 1.0);
        }
        if self.edge_mu.len() < n_edges {
            self.edge_mu.resize(n_edges, 0.0);
        }
        if self.uniq_scale_phi.len() < n_uniq_scale {
            self.uniq_scale_phi.resize(n_uniq_scale, 0.0);
            self.uniq_scale_mult.resize(n_uniq_scale, 0.0);
        }
        if self.uniq_loc_mu.len() < n_uniq_loc {
            self.uniq_loc_mu.resize(n_uniq_loc, 0.0);
            self.uniq_loc_mult.resize(n_uniq_loc, 0.0);
        }
    }
}

/// Plate-deduplicated forward/VJP evaluator for active smooth partial centering (`ChildEvidence`).
struct EvidenceFunnelPlan {
    funnel_is_child: Vec<bool>,
    uniq_scale: Vec<CompiledScalarExpr>,
    uniq_loc: Vec<CompiledScalarExpr>,
    root_plates: Vec<RootPlateGroup>,
    chained_edges: Vec<ChainedEdge>,
}

impl EvidenceFunnelPlan {
    fn compile(funnel_edges: &[StructuralFunnelEdge], dim: usize) -> Self {
        let mut funnel_is_child = vec![false; dim];
        for e in funnel_edges {
            if e.child < dim {
                funnel_is_child[e.child] = true;
            }
        }
        let mut uniq_scale: Vec<CompiledScalarExpr> = Vec::new();
        let mut uniq_loc: Vec<CompiledScalarExpr> = Vec::new();
        let mut raw_plates: Vec<(usize, Option<usize>, Vec<usize>)> = Vec::new();
        let mut chained_edges: Vec<ChainedEdge> = Vec::new();

        let is_root_only = |expr: &CompiledScalarExpr| -> bool {
            expr.deps.iter().all(|&s| s < dim && !funnel_is_child[s])
        };

        for e in funnel_edges {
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
            funnel_is_child,
            uniq_scale,
            uniq_loc,
            root_plates,
            chained_edges,
        }
    }

    #[inline]
    fn forward(
        &self,
        v: &[f64],
        child_evidence: &[ChildEvidence],
        u: &mut [f64],
        sc: &mut EvidenceScratch,
    ) -> f64 {
        sc.ensure_len(
            v.len(),
            self.chained_edges.len(),
            self.uniq_scale.len(),
            self.uniq_loc.len(),
        );
        u.copy_from_slice(v);
        for (g, expr) in self.uniq_scale.iter().enumerate() {
            sc.uniq_scale_phi[g] = expr.eval_val(v, &mut sc.tape);
        }
        for (g, expr) in self.uniq_loc.iter().enumerate() {
            sc.uniq_loc_mu[g] = expr.eval_val(v, &mut sc.tape);
        }
        let mut log_det = 0.0_f64;
        for plate in &self.root_plates {
            let phi = sc.uniq_scale_phi[plate.scale_group];
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            let mut eval_child = |c: usize| {
                let ev = child_evidence[c];
                let (mid, ls, q, omq) = evidence_params(phi, mu, ev);
                let s = ls.exp();
                sc.child_exp_phi[c] = s;
                sc.child_mid[c] = mid;
                sc.child_q[c] = q;
                sc.child_omq[c] = omq;
                u[c] = mid + s * v[c];
                log_det += ls;
            };
            match &plate.children {
                PlateChildren::Contiguous(range) => {
                    for c in range.clone() {
                        eval_child(c);
                    }
                }
                PlateChildren::Indexed(idxs) => {
                    for &c in idxs {
                        eval_child(c);
                    }
                }
            }
        }
        for (idx, edge) in self.chained_edges.iter().enumerate() {
            let c = edge.child;
            let mu = match edge.loc_group {
                Some(g) => sc.uniq_loc_mu[g],
                None => match &edge.chained_loc {
                    Some(loc) => {
                        let m = loc.eval_val(u, &mut sc.tape);
                        sc.edge_mu[idx] = m;
                        m
                    }
                    None => 0.0,
                },
            };
            let phi = match edge.scale_group {
                Some(g) => sc.uniq_scale_phi[g],
                None => edge
                    .chained_scale
                    .as_ref()
                    .expect("chained scale")
                    .eval_val(u, &mut sc.tape),
            };
            let ev = child_evidence[c];
            let (mid, ls, q, omq) = evidence_params(phi, mu, ev);
            let s = ls.exp();
            sc.child_exp_phi[c] = s;
            sc.child_mid[c] = mid;
            sc.child_q[c] = q;
            sc.child_omq[c] = omq;
            u[c] = mid + s * v[c];
            log_det += ls;
        }
        log_det
    }

    #[inline]
    fn pull_back(
        &self,
        child_evidence: &[ChildEvidence],
        u: &[f64],
        grad_u: &[f64],
        grad_v: &mut [f64],
        sc: &mut EvidenceScratch,
    ) {
        let dim = u.len();
        let n_us = self.uniq_scale.len();
        let n_ul = self.uniq_loc.len();
        sc.adj_u.copy_from_slice(grad_u);
        sc.uniq_scale_mult[..n_us].fill(0.0);
        sc.uniq_loc_mult[..n_ul].fill(0.0);

        for (idx, edge) in self.chained_edges.iter().enumerate().rev() {
            let c = edge.child;
            let g_c = sc.adj_u[c];
            grad_v[c] = g_c * sc.child_exp_phi[c];
            let ev = child_evidence[c];
            let omq = sc.child_omq[c];
            let mult_mu = if ev.information > 0.0 { g_c * omq } else { g_c };
            let mu = match edge.loc_group {
                Some(g) => {
                    sc.uniq_loc_mult[g] += mult_mu;
                    sc.uniq_loc_mu[g]
                }
                None => match &edge.chained_loc {
                    Some(loc) => {
                        if mult_mu != 0.0 {
                            loc.eval_val_and_accum_grad(u, mult_mu, &mut sc.adj_u, &mut sc.tape);
                        }
                        sc.edge_mu[idx]
                    }
                    None => 0.0,
                },
            };
            let mult_phi = if ev.information > 0.0 {
                let q = sc.child_q[c];
                let mid = sc.child_mid[c];
                omq * (g_c * (2.0 * q * (ev.center - mu) + (u[c] - mid)) + 1.0)
            } else {
                g_c * (u[c] - mu) + 1.0
            };
            if mult_phi != 0.0 {
                match edge.scale_group {
                    Some(g) => {
                        sc.uniq_scale_mult[g] += mult_phi;
                    }
                    None => {
                        let expr = edge.chained_scale.as_ref().expect("chained scale");
                        expr.eval_val_and_accum_grad(u, mult_phi, &mut sc.adj_u, &mut sc.tape);
                    }
                }
            }
        }

        for plate in &self.root_plates {
            let mu = plate.loc_group.map_or(0.0, |g| sc.uniq_loc_mu[g]);
            let mut sum_mult_mu = 0.0_f64;
            let mut sum_mult_phi = 0.0_f64;
            let mut accum_child = |c: usize| {
                let gc = sc.adj_u[c];
                grad_v[c] = gc * sc.child_exp_phi[c];
                let ev = child_evidence[c];
                if ev.information > 0.0 {
                    let q = sc.child_q[c];
                    let omq = sc.child_omq[c];
                    let mid = sc.child_mid[c];
                    sum_mult_mu += gc * omq;
                    sum_mult_phi += omq * (gc * (2.0 * q * (ev.center - mu) + (u[c] - mid)) + 1.0);
                } else {
                    sum_mult_mu += gc;
                    sum_mult_phi += gc * (u[c] - mu) + 1.0;
                }
            };
            match &plate.children {
                PlateChildren::Contiguous(range) => {
                    for c in range.clone() {
                        accum_child(c);
                    }
                }
                PlateChildren::Indexed(idxs) => {
                    for &c in idxs {
                        accum_child(c);
                    }
                }
            }
            if let Some(lg) = plate.loc_group {
                sc.uniq_loc_mult[lg] += sum_mult_mu;
            }
            sc.uniq_scale_mult[plate.scale_group] += sum_mult_phi;
        }

        for (g, expr) in self.uniq_loc.iter().enumerate() {
            let mult = sc.uniq_loc_mult[g];
            if mult != 0.0 {
                expr.eval_val_and_accum_grad(u, mult, &mut sc.adj_u, &mut sc.tape);
            }
        }
        for (g, expr) in self.uniq_scale.iter().enumerate() {
            let mult = sc.uniq_scale_mult[g];
            if mult != 0.0 {
                expr.eval_val_and_accum_grad(u, mult, &mut sc.adj_u, &mut sc.tape);
            }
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
            if self.evidence_plan.is_none() {
                self.evidence_plan =
                    Some(EvidenceFunnelPlan::compile(&self.funnel_edges, self.dim));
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
            plan.forward(v, &self.child_evidence, &mut sc.u, &mut sc.evidence)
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
                plan.pull_back(
                    &self.child_evidence,
                    &sc.u,
                    &sc.grad_u,
                    grad,
                    &mut sc.evidence,
                );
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
}
