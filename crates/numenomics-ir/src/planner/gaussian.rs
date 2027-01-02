//! Exact elimination of log-quadratic (conditionally Gaussian) latent blocks.
//!
//! A coordinate block `W` is eliminable when every factor touching it is *log-quadratic* in
//! `W`: Gaussian-family factors whose location argument is affine in `W` with `W`-free
//! scale, and Wiener first-passage factors whose drift is affine in `W` (the Girsanov tilt
//! `v B - v^2 T / 2`). The joint contribution is `c + b^T w - w^T P w / 2` and
//!
//! ```text
//! ln \int exp(c + b^T w - w^T P w / 2) dw = c + b^T P^{-1} b / 2 + (d/2) ln 2 pi - ln det P / 2,
//! w | rest ~ N(P^{-1} b, P^{-1}).
//! ```
//!
//! Linear-Gaussian members with a data-only design use hoisted sufficient statistics
//! (`G = A^T A`, `A^T y`, ...) so the per-evaluation cost is independent of `n`.
//!
//! When every member factor has a data-constant design matrix (only scalar precision/scale
//! and offset expressions depend on kept coordinates), three exact pre-hoisted fast paths
//! eliminate per-evaluation `FactorNode` tape sweeps and dense `P^{-1}` inversions:
//!
//! 1. **Spectral 2-Group** (`P = tau_y G + tau_w M_0`, `M_0` SPD): precomputes the
//!    generalized eigendecomposition once so log-density + exact analytic gradient runs in
//!    `O(d)` and exact back-sampling runs in `O(d^2)` with zero Cholesky.
//! 2. **Block-Arrowhead Schur** (`J` independent `b_j <= 8` plate blocks + `H <= 16` hubs):
//!    pre-hoists all observations into block sufficient statistics so log-density, exact
//!    analytic gradient, and exact back-sampling all run in `O(J b^3 + H^3)`.
//! 3. **Pre-Hoisted Multi-Group with Diagonal-Inverse Trace Identity** (`P = tau_y G_y + D`):
//!    pre-hoists all observations into constant group sufficient statistics and computes
//!    `tr(P^{-1} G_y) = (d - sum_i (P^{-1})_{ii} D_i) / tau_y` using only `diag(P^{-1})`
//!    from `L^{-1}` column norms (avoiding dense `chol_inverse_sym`).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock, RwLock};

use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{
    AffineForm, BinOp, FactorKind, FactorNode, LinearGaussianSpec, LocalTape, NoiseKind,
    OffsetKind, PrecisionKind, SlotSource, TNode, UnOp,
};
use crate::linalg;
use crate::program::{Program, ProgramBuilder, ProgramScratch};
use crate::scalar::{Dual, Real};
use crate::wiener::{self, Boundary};
use numenomics_core::special::HALF_LN_2PI;

/// Scalar log-quadratic family of a member factor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ScalarFamily {
    /// `Normal(x | mu, sigma)`, affine residual `x - mu`.
    Normal,
    /// `StdNormal(x)`, affine `x`.
    StdNormal,
    /// Wiener first passage with affine drift.
    Wiener {
        /// Response time.
        rt: f64,
        /// Boundary.
        boundary: Boundary,
    },
}

/// How a member factor contributes its quadratic form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MemberForm {
    /// Scalar family with one affine argument.
    Scalar {
        /// Affine argument.
        r: AffineForm,
        /// Family.
        family: ScalarFamily,
    },
    /// Linear-Gaussian with design columns mapped to `W` indices (or `None`).
    LinearGaussian {
        /// Per design column: eliminated index or `None` for `W`-free columns.
        cols: Vec<Option<usize>>,
    },
    /// Multivariate normal (precision form) with affine residual components.
    Mvn {
        /// Affine residual `x_i - mean_i`.
        r: Vec<AffineForm>,
    },
}

/// Planner-produced marginal factor of one eliminated block.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GaussianMarginalSpec {
    /// Block dimension `|W|`.
    pub dim: usize,
    /// Contributing (absorbed) factors.
    pub members: Vec<FactorNode>,
    /// Quadratic extraction rule per member.
    pub forms: Vec<MemberForm>,
    /// Names of the eliminated coordinates.
    pub names: Vec<String>,
    /// `true` if a member uses hoisted sufficient statistics.
    pub hoisted: bool,
}

/// Assembled quadratic form `c + b^T w - w^T P w / 2`.
pub(crate) struct Quadratic<T> {
    pub(crate) p: Vec<T>,
    pub(crate) b: Vec<T>,
    pub(crate) c: T,
    /// `true` if assembly encountered an out-of-support or non-finite scale/standardized term.
    pub(crate) invalid: bool,
}

/// `true` if the factor kind can be log-quadratic in some coordinates.
#[must_use]
pub(crate) fn quadratic_capable(kind: &FactorKind) -> bool {
    match kind {
        FactorKind::Normal
        | FactorKind::StdNormal
        | FactorKind::WienerFirstPassage { .. }
        | FactorKind::LinearGaussian(_)
        | FactorKind::MultiNormalPrec(_) => true,
        FactorKind::AggregatedCell(cell) => matches!(
            cell.member.kind,
            FactorKind::Normal | FactorKind::StdNormal | FactorKind::WienerFirstPassage { .. }
        ),
        _ => false,
    }
}

/// Derive the member form of `node` for the eliminated slots `w_index` (appends nodes to
/// the tape). Returns `None` if the factor is not log-quadratic in those slots.
pub(crate) fn member_form(
    node: &mut FactorNode,
    w_index: &dyn Fn(usize) -> Option<usize>,
) -> Option<MemberForm> {
    if let FactorKind::AggregatedCell(cell) = &mut node.kind {
        if !matches!(
            cell.member.kind,
            FactorKind::Normal | FactorKind::StdNormal | FactorKind::WienerFirstPassage { .. }
        ) {
            return None;
        }
        return member_form(&mut cell.member, w_index);
    }
    let is_w = |s: usize| w_index(s).is_some();
    let args = node.args.clone();
    let free = |node: &FactorNode, i: usize| !node.tape.depends_on(args[i], &is_w);
    match &node.kind {
        FactorKind::Normal => {
            if !free(node, 2) {
                return None;
            }
            let r = node.tape.push_bin(BinOp::Sub, args[0], args[1]);
            let r = node.tape.affine(r, w_index)?;
            Some(MemberForm::Scalar {
                r,
                family: ScalarFamily::Normal,
            })
        }
        FactorKind::StdNormal => {
            let r = node.tape.affine(args[0], w_index)?;
            Some(MemberForm::Scalar {
                r,
                family: ScalarFamily::StdNormal,
            })
        }
        FactorKind::WienerFirstPassage { rt, boundary } => {
            let (rt, boundary) = (*rt, *boundary);
            if !(free(node, 0) && free(node, 1) && free(node, 2)) {
                return None;
            }
            let r = node.tape.affine(args[3], w_index)?;
            Some(MemberForm::Scalar {
                r,
                family: ScalarFamily::Wiener { rt, boundary },
            })
        }
        FactorKind::LinearGaussian(spec) => {
            let p = spec.p;
            let mut cols = Vec::with_capacity(p);
            for (j, &a) in args.iter().enumerate().take(p) {
                match node.tape.nodes[a as usize] {
                    TNode::Slot(s) if is_w(s) => cols.push(w_index(s)),
                    _ if free(node, j) => cols.push(None),
                    _ => return None,
                }
            }
            if (p..args.len()).any(|i| !free(node, i)) {
                return None;
            }
            Some(MemberForm::LinearGaussian { cols })
        }
        FactorKind::MultiNormalPrec(spec) => {
            let d = spec.d;
            if (2 * d..args.len()).any(|i| !free(node, i)) {
                return None;
            }
            let mut r = Vec::with_capacity(d);
            for i in 0..d {
                let ri = node.tape.push_bin(BinOp::Sub, args[i], args[d + i]);
                r.push(node.tape.affine(ri, w_index)?);
            }
            Some(MemberForm::Mvn { r })
        }
        _ => None,
    }
}

/// Receiver of the log-quadratic contributions `c + b^T w - w^T P w / 2` of member factors.
///
/// [`Quadratic`] accumulates them (all four semantics); [`AdjointSink`] contracts their
/// tangents with the reverse-mode adjoint of `ln Z` so a gradient factors `P` only once
/// (see [`MarginalAdjoint`]).
pub(crate) trait QuadSink<T> {
    /// A new member factor starts (index into [`GaussianMarginalSpec::members`]).
    fn begin_member(&mut self, member: usize) {
        let _ = member;
    }
    /// `P_kl += x`.
    fn add_p(&mut self, k: usize, l: usize, x: T);
    /// `b_k += x`.
    fn add_b(&mut self, k: usize, x: T);
    /// `c += x`.
    fn add_c(&mut self, x: T);
    /// Mark the quadratic form as invalid (e.g. non-positive/non-finite scale or non-finite
    /// standardized term), poisoning `c` to `-inf` so callers fail closed.
    fn mark_invalid(&mut self) {}
    /// Scalar term `alpha + beta r - gamma r^2 / 2` with affine `r = r0 + sum_k c_k w_k`:
    /// `c += alpha + beta r0 - gamma r0^2 / 2`, `b += (beta - gamma r0) c`,
    /// `P += gamma c c^T`.
    fn add_scalar(&mut self, coefs: &[(usize, T)], r0: &T, alpha: T, beta: &T, gamma: &T);
}

impl<T: Real> QuadSink<T> for Quadratic<T> {
    fn add_p(&mut self, k: usize, l: usize, x: T) {
        let d = self.b.len();
        self.p[k * d + l] = self.p[k * d + l].clone() + x;
    }
    fn add_b(&mut self, k: usize, x: T) {
        self.b[k] = self.b[k].clone() + x;
    }
    fn add_c(&mut self, x: T) {
        self.c = self.c.clone() + x;
    }
    fn mark_invalid(&mut self) {
        self.invalid = true;
        self.c = T::cst(f64::NEG_INFINITY);
    }
    fn add_scalar(&mut self, coefs: &[(usize, T)], r0: &T, alpha: T, beta: &T, gamma: &T) {
        let d = self.b.len();
        for (k, ck) in coefs {
            let gk = gamma.clone() * ck.clone();
            for (l, cl) in coefs {
                self.p[k * d + l] = self.p[k * d + l].clone() + gk.clone() * cl.clone();
            }
            self.b[*k] =
                self.b[*k].clone() + (beta.clone() - gamma.clone() * r0.clone()) * ck.clone();
        }
        self.c = self.c.clone() + alpha + beta.clone() * r0.clone()
            - (gamma.clone() * r0.sq()).scale(0.5);
    }
}

/// `true` if the tape reads a slot accepted by `active`.
fn reads_any(tape: &LocalTape, active: &dyn Fn(usize) -> bool) -> bool {
    tape.nodes
        .iter()
        .any(|n| matches!(*n, TNode::Slot(s) if active(s)))
}

/// Assemble the quadratic form at the slot values of `src`.
///
/// # Errors
/// Propagates tape and Wiener-series errors.
pub(crate) fn assemble<T: Real>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<Quadratic<T>> {
    let d = spec.dim;
    let mut q = Quadratic {
        p: vec![T::cst(0.0); d * d],
        b: vec![T::cst(0.0); d],
        c: T::cst(0.0),
        invalid: false,
    };
    assemble_into(spec, src, None, &mut q)?;
    Ok(q)
}

/// Stream every member's quadratic contribution into `q`. With `active`, members whose
/// tape reads no active slot are skipped (their contribution has zero tangent).
///
/// # Errors
/// Propagates tape and Wiener-series errors.
pub(crate) fn assemble_into<T: Real, S: QuadSink<T>>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
    active: Option<&dyn Fn(usize) -> bool>,
    q: &mut S,
) -> IrResult<()> {
    for (mi, (m_raw, form)) in spec.members.iter().zip(&spec.forms).enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        if let Some(active) = active
            && !reads_any(&m.tape, active)
        {
            continue;
        }
        q.begin_member(mi);
        let vals = m.tape.eval(src, None)?;
        let v = |i: u32| vals[i as usize].clone();
        let arg = |i: usize| vals[m.args[i] as usize].clone();
        match form {
            MemberForm::Scalar { r, family } => {
                let r0 = v(r.offset);
                let coefs: Vec<(usize, T)> = r.terms.iter().map(|&(k, c)| (k, v(c))).collect();
                match family {
                    ScalarFamily::Normal => {
                        let sigma = arg(2);
                        let sv = sigma.value();
                        if !T::is_enclosure() && (!sv.is_finite() || sv <= 0.0) {
                            // Out-of-support or non-finite scale: fail closed immediately without
                            // falling through to `1 / sigma^2` (which would square negative
                            // `sigma` into a positive precision!).
                            q.mark_invalid();
                            return Ok(());
                        }
                        // Standardize residual & coefficients by `sigma` when `sigma^2` would
                        // overflow or underflow (`|sigma| > 1e150` or `< 1e-150`, e.g. matched
                        // scales `sigma = 1e155, 1e200`); keep exact `sigma.sq().recip()` in the
                        // normal square range to preserve bit-identical normal-range behavior.
                        if !T::is_enclosure() && !(1e-150..=1e150).contains(&sv) {
                            let r0_std = r0 / sigma.clone();
                            if !r0_std.value().is_finite() {
                                q.mark_invalid();
                                return Ok(());
                            }
                            let mut coefs_std: Vec<(usize, T)> = Vec::with_capacity(coefs.len());
                            for (k, c) in coefs {
                                let c_std = c / sigma.clone();
                                if !c_std.value().is_finite() {
                                    q.mark_invalid();
                                    return Ok(());
                                }
                                coefs_std.push((k, c_std));
                            }
                            let mut alpha = -sigma.ln() - T::cst(HALF_LN_2PI);
                            let mut gamma = T::cst(1.0);
                            if mult.to_bits() != 1.0_f64.to_bits() {
                                alpha = alpha.scale(mult);
                                gamma = gamma.scale(mult);
                            }
                            q.add_scalar(&coefs_std, &r0_std, alpha, &T::cst(0.0), &gamma);
                        } else {
                            if !T::is_enclosure()
                                && (!r0.value().is_finite()
                                    || coefs.iter().any(|(_, c)| !c.value().is_finite()))
                            {
                                q.mark_invalid();
                                return Ok(());
                            }
                            let mut alpha = -sigma.ln() - T::cst(HALF_LN_2PI);
                            let mut gamma = sigma.sq().recip();
                            if mult.to_bits() != 1.0_f64.to_bits() {
                                alpha = alpha.scale(mult);
                                gamma = gamma.scale(mult);
                            }
                            q.add_scalar(&coefs, &r0, alpha, &T::cst(0.0), &gamma);
                        }
                    }
                    ScalarFamily::StdNormal => {
                        let mut alpha = T::cst(-HALF_LN_2PI);
                        let mut gamma = T::cst(1.0);
                        if mult.to_bits() != 1.0_f64.to_bits() {
                            alpha = alpha.scale(mult);
                            gamma = gamma.scale(mult);
                        }
                        q.add_scalar(&coefs, &r0, alpha, &T::cst(0.0), &gamma);
                    }
                    ScalarFamily::Wiener { rt, boundary } => {
                        let t = T::cst(*rt) - arg(1);
                        let (mut alpha, mut beta, mut gamma) =
                            wiener::drift_quadratic(&t, &arg(0), &arg(2), *boundary)?;
                        if mult.to_bits() != 1.0_f64.to_bits() {
                            alpha = alpha.scale(mult);
                            beta = beta.scale(mult);
                            gamma = gamma.scale(mult);
                        }
                        q.add_scalar(&coefs, &r0, alpha, &beta, &gamma);
                    }
                }
            }
            MemberForm::LinearGaussian { cols } => {
                let FactorKind::LinearGaussian(lg) = &m.kind else {
                    return Err(IrError::InvalidGraph("member form/kind mismatch".into()));
                };
                assemble_linear_gaussian(q, lg, cols, &arg);
            }
            MemberForm::Mvn { r } => {
                let FactorKind::MultiNormalPrec(mv) = &m.kind else {
                    return Err(IrError::InvalidGraph("member form/kind mismatch".into()));
                };
                let dm = mv.d;
                let r0: Vec<T> = r.iter().map(|f| v(f.offset)).collect();
                let terms: Vec<Vec<(usize, T)>> = r
                    .iter()
                    .map(|f| f.terms.iter().map(|&(k, c)| (k, v(c))).collect())
                    .collect();
                #[allow(clippy::cast_precision_loss)]
                let dmf = dm as f64;
                match &mv.prec {
                    PrecisionKind::Diagonal => {
                        for i in 0..dm {
                            let qi = arg(2 * dm + i);
                            let qv = qi.value();
                            if !T::is_enclosure() && (!qv.is_finite() || qv <= 0.0) {
                                q.mark_invalid();
                                return Ok(());
                            }
                            let alpha = qi.ln().scale(0.5) - T::cst(HALF_LN_2PI);
                            q.add_scalar(&terms[i], &r0[i], alpha, &T::cst(0.0), &qi);
                        }
                    }
                    PrecisionKind::DenseScaled { q0, log_det_q0 } => {
                        let s = arg(2 * dm);
                        let sv = s.value();
                        if !T::is_enclosure() && (!sv.is_finite() || sv <= 0.0) {
                            q.mark_invalid();
                            return Ok(());
                        }
                        let quad0 = add_dense_scaled(q, q0, dm, &s, &r0, &terms);
                        q.add_c(
                            (s.ln().scale(dmf) + T::cst(*log_det_q0)).scale(0.5)
                                - T::cst(dmf * HALF_LN_2PI)
                                - quad0.scale(0.5),
                        );
                    }
                    PrecisionKind::SemiDefiniteScaled {
                        q0,
                        rank,
                        log_pdet_q0,
                    } => {
                        let s = arg(2 * dm);
                        let sv = s.value();
                        if !T::is_enclosure() && (!sv.is_finite() || sv <= 0.0) {
                            q.mark_invalid();
                            return Ok(());
                        }
                        #[allow(clippy::cast_precision_loss)]
                        let rf = *rank as f64;
                        let quad0 = add_dense_scaled(q, q0, dm, &s, &r0, &terms);
                        q.add_c(
                            (s.ln().scale(rf) + T::cst(*log_pdet_q0)).scale(0.5)
                                - T::cst(rf * HALF_LN_2PI)
                                - quad0.scale(0.5),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// `P += s C^T Q0 C`, `b -= s C^T Q0 r0` for affine residuals `r = r0 + C w`; returns
/// `r0^T (s Q0) r0`.
fn add_dense_scaled<T: Real, S: QuadSink<T>>(
    q: &mut S,
    q0: &[f64],
    dm: usize,
    s: &T,
    r0: &[T],
    terms: &[Vec<(usize, T)>],
) -> T {
    let mut quad0 = T::cst(0.0);
    for i in 0..dm {
        for j in 0..dm {
            let qij = q0[i * dm + j];
            if qij == 0.0 {
                continue;
            }
            let sq = s.scale(qij);
            quad0 = quad0 + sq.clone() * r0[i].clone() * r0[j].clone();
            for (k, ck) in &terms[i] {
                q.add_b(*k, -(sq.clone() * ck.clone() * r0[j].clone()));
                for (l, cl) in &terms[j] {
                    q.add_p(*k, *l, sq.clone() * ck.clone() * cl.clone());
                }
            }
        }
    }
    quad0
}

fn assemble_linear_gaussian<T: Real, S: QuadSink<T>>(
    q: &mut S,
    lg: &LinearGaussianSpec,
    cols: &[Option<usize>],
    arg: &dyn Fn(usize) -> T,
) {
    let (n, p) = (lg.n, lg.p);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let n_off = match lg.offset {
        OffsetKind::None => 0,
        OffsetKind::Scalar => 1,
        OffsetKind::PerRow => n,
    };
    let x: Vec<Option<T>> = cols
        .iter()
        .enumerate()
        .map(|(j, c)| c.is_none().then(|| arg(j)))
        .collect();
    let noise0 = p + n_off;
    if !T::is_enclosure() && matches!(lg.noise, NoiseKind::SharedSigma) {
        let sv = arg(noise0).value();
        if !sv.is_finite() || sv <= 0.0 {
            q.mark_invalid();
            return;
        }
    }
    if !T::is_enclosure()
        && let (Some(h), true, NoiseKind::SharedSigma) = (&lg.hoisted, lg.hoistable(), lg.noise)
    {
        let sigma = arg(noise0);
        let tau = sigma.sq().recip();
        let o = matches!(lg.offset, OffsetKind::Scalar).then(|| arg(p));
        // g_j = (A^T y)_j - o (A^T 1)_j.
        let g: Vec<T> = (0..p)
            .map(|j| match &o {
                Some(o) => T::cst(h.aty[j]) - o.scale(h.at1[j]),
                None => T::cst(h.aty[j]),
            })
            .collect();
        let mut rest = T::cst(h.yty);
        let mut abs_rest = h.yty.abs();
        if let Some(o) = &o {
            let ov = o.value().abs();
            rest = rest - o.scale(2.0 * h.sum_y) + o.sq().scale(nf);
            abs_rest += (2.0 * h.sum_y.abs()) * ov + nf * ov * ov;
        }
        for j in 0..p {
            if let Some(xj) = &x[j] {
                let xjv = xj.value().abs();
                rest = rest - (xj.clone() * g[j].clone()).scale(2.0);
                abs_rest += 2.0
                    * xjv
                    * (h.aty[j].abs()
                        + o.as_ref()
                            .map_or(0.0, |ov| ov.value().abs() * h.at1[j].abs()));
                for k2 in 0..p {
                    if let Some(xk) = &x[k2] {
                        let gm = h.gram[j * p + k2];
                        if gm != 0.0 {
                            rest = rest + (xj.clone() * xk.clone()).scale(gm);
                            abs_rest += gm.abs() * xjv * xk.value().abs();
                        }
                    }
                }
            }
        }
        let tau_v = tau.value().abs();
        let rest_v = rest.value();
        let cancelled = !rest_v.is_finite()
            || rest_v < 0.0
            || (tau_v * f64::EPSILON * abs_rest > REST_CANCEL_TOL * (1.0 + (tau_v * rest_v).abs()));
        if !cancelled {
            for (j, cj) in cols.iter().enumerate() {
                let Some(kw) = *cj else { continue };
                let mut bj = g[j].clone();
                for (n2, xn) in x.iter().enumerate() {
                    if let Some(xn) = xn {
                        let gm = h.gram[j * p + n2];
                        if gm != 0.0 {
                            bj = bj - xn.scale(gm);
                        }
                    }
                }
                q.add_b(kw, tau.clone() * bj);
                for (l, cl) in cols.iter().enumerate() {
                    if let Some(lw) = *cl {
                        let gm = h.gram[j * p + l];
                        if gm != 0.0 {
                            q.add_p(kw, lw, tau.scale(gm));
                        }
                    }
                }
            }
            q.add_c(-sigma.ln().scale(nf) - T::cst(nf * HALF_LN_2PI) - (tau * rest).scale(0.5));
            return;
        }
    }
    for r in 0..n {
        let row = &lg.design[r * p..(r + 1) * p];
        let mut r0 = T::cst(lg.y[r]);
        match lg.offset {
            OffsetKind::None => {}
            OffsetKind::Scalar => r0 = r0 - arg(p),
            OffsetKind::PerRow => r0 = r0 - arg(p + r),
        }
        let mut coefs: Vec<(usize, T)> = Vec::new();
        for (j, aij) in row.iter().enumerate() {
            if *aij == 0.0 {
                continue;
            }
            match (&cols[j], &x[j]) {
                (Some(k), _) => coefs.push((*k, T::cst(-aij))),
                (None, Some(xj)) => r0 = r0 - xj.scale(*aij),
                (None, None) => {}
            }
        }
        // residual y - mean = r0 + sum_k (-a_k) w_k.
        let (alpha, gamma) = match lg.noise {
            NoiseKind::SharedSigma => {
                let s = arg(noise0);
                (-s.ln() - T::cst(HALF_LN_2PI), s.sq().recip())
            }
            NoiseKind::PerRowLogVariance => {
                let lv = arg(noise0 + r);
                if !T::is_enclosure() && !lv.value().is_finite() {
                    q.mark_invalid();
                    return;
                }
                (-lv.scale(0.5) - T::cst(HALF_LN_2PI), (-lv).exp())
            }
        };
        q.add_scalar(&coefs, &r0, alpha, &T::cst(0.0), &gamma);
    }
}

/// `ln Z = c + |y|^2 / 2 + (d/2) ln 2 pi - ln det P / 2` from `y = L^{-1} b` and `P = L L^T`.
fn log_z_from_factor<T: Real>(c: T, y: &[T], l: &[T], d: usize) -> T {
    let mut quad = T::cst(0.0);
    for yi in y {
        quad = quad + yi.sq();
    }
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - linalg::chol_log_det(l, d).scale(0.5)
}

// =======================================================================================
// Pre-hoisted exact fast paths (Spectral 2-Group, Block-Arrowhead Schur, Multi-Group)
// =======================================================================================

/// Maximum number of distinct kept offset expressions per precision group.
const MAX_GROUP_OFFSETS: usize = 16;
/// Maximum leaf-block size for Block-Arrowhead Schur fast path.
const MAX_ARROWHEAD_BLOCK: usize = 8;
/// Maximum global hub size for Block-Arrowhead Schur fast path.
const MAX_ARROWHEAD_HUB: usize = 16;
/// Maximum memory (bytes) allowed for compiling one pre-hoisted fast path.
/// Keeps high-dimensional multi-group specs bounded well within the planner's budget.
const MAX_FAST_PATH_BYTES: usize = 32 << 20;
/// Relative/absolute cancellation threshold on expanded residual quadratics `tau * u^T Q_g u`.
/// When `tau * f64::EPSILON * sum |Q_{ij}| |u_i| |u_j|` exceeds this fraction of `1 + |tau * rest|`
/// (or `rest < 0`), the fast path falls back to exact unexpanded residual evaluation.
const REST_CANCEL_TOL: f64 = 1e-9;

/// Outcome of a pre-hoisted fast-path evaluation: either an exact result or a request to
/// fall back to the general path (e.g. due to residual cancellation or intermediate overflow).
pub(crate) enum FastEval<R> {
    Ok(R),
    Fallback,
}

/// Scalar expression over kept constrained slots (direct slot, scaled slot, or compiled tape).
#[derive(Clone, Debug)]
enum ScalarExpr {
    Slot(usize),
    ScaledSlot { slot: usize, scale: f64 },
    Tape { tape: LocalTape, root: u32 },
}

/// Sink for accumulating constrained-slot gradients (implemented for both sparse [`FastSlotGrads`]
/// and dense `&mut [f64]` buffers for zero-allocation Stage-0 evaluation).
trait SlotGradSink {
    fn add_grad(&mut self, slot: usize, val: f64);
}

impl SlotGradSink for FastSlotGrads {
    #[inline]
    fn add_grad(&mut self, slot: usize, val: f64) {
        self.add(slot, val);
    }
}

impl SlotGradSink for [f64] {
    #[inline]
    fn add_grad(&mut self, slot: usize, val: f64) {
        if val != 0.0 {
            self[slot] += val;
        }
    }
}

const MAX_FAST_INLINE_GRADS: usize = 8;

/// Small inline-first storage for sparse slot adjoints (zero heap allocation for `<= 8` slots).
#[derive(Clone, Debug)]
struct FastSlotGrads {
    inline: [(usize, f64); MAX_FAST_INLINE_GRADS],
    len: usize,
    overflow: Vec<(usize, f64)>,
}

impl FastSlotGrads {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [(0, 0.0); MAX_FAST_INLINE_GRADS],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn add(&mut self, slot: usize, val: f64) {
        if val == 0.0 {
            return;
        }
        for i in 0..self.len {
            if self.inline[i].0 == slot {
                self.inline[i].1 += val;
                return;
            }
        }
        for (s, g) in &mut self.overflow {
            if *s == slot {
                *g += val;
                return;
            }
        }
        if self.len < MAX_FAST_INLINE_GRADS {
            self.inline[self.len] = (slot, val);
            self.len += 1;
        } else {
            self.overflow.push((slot, val));
        }
    }

    #[inline]
    fn scatter_into(&self, slot_grad: &mut [f64]) {
        for i in 0..self.len {
            let (s, g) = self.inline[i];
            slot_grad[s] += g;
        }
        for &(s, g) in &self.overflow {
            slot_grad[s] += g;
        }
    }
}

impl ScalarExpr {
    /// Extract a pure linear scaling `scale * slot[s]` if `node` simplifies directly to one
    /// (covers `Slot(s)`, `Neg(Slot(s))`, `Const * Slot(s)`, `Slot(s) * Const`, `Slot(s) / Const`,
    /// and nested negations/scalings without runtime `LocalTape` allocation).
    fn try_extract_scaled_slot(tape: &LocalTape, node: u32) -> Option<(usize, f64)> {
        match tape.nodes[node as usize] {
            TNode::Slot(s) => Some((s, 1.0)),
            TNode::Un(UnOp::Neg, a) => {
                let (s, k) = Self::try_extract_scaled_slot(tape, a)?;
                Some((s, -k))
            }
            TNode::Bin(BinOp::Mul, a, b) => {
                if let TNode::Const(c) = tape.nodes[a as usize]
                    && c.is_finite()
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, b)
                {
                    let prod = c * k;
                    return prod.is_finite().then_some((s, prod));
                }
                if let TNode::Const(c) = tape.nodes[b as usize]
                    && c.is_finite()
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, a)
                {
                    let prod = c * k;
                    return prod.is_finite().then_some((s, prod));
                }
                None
            }
            TNode::Bin(BinOp::Div, a, b) => {
                if let TNode::Const(c) = tape.nodes[b as usize]
                    && c.is_finite()
                    && c != 0.0
                    && let Some((s, k)) = Self::try_extract_scaled_slot(tape, a)
                {
                    let q = k / c;
                    return q.is_finite().then_some((s, q));
                }
                None
            }
            _ => None,
        }
    }

    fn from_tape_node(tape: &LocalTape, node: u32) -> (String, Self) {
        if let Some((s, scale)) = Self::try_extract_scaled_slot(tape, node) {
            if scale.to_bits() == 1.0_f64.to_bits() {
                return (format!("slot:{s}"), Self::Slot(s));
            }
            return (
                format!("sslot:{s}:{:016x}", scale.to_bits()),
                Self::ScaledSlot { slot: s, scale },
            );
        }
        let expr = tape.to_expr(node);
        let key = format!("expr:{expr:?}");
        let mut sub = LocalTape::new();
        let root = sub.push_expr(&expr);
        (key, Self::Tape { tape: sub, root })
    }

    #[inline]
    fn eval<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<T> {
        match self {
            Self::Slot(s) => Ok(src.slot(*s)),
            Self::ScaledSlot { slot, scale } => Ok(src.slot(*slot).scale(*scale)),
            Self::Tape { tape, root } => {
                let vals = tape.eval(src, None)?;
                Ok(vals[*root as usize].clone())
            }
        }
    }

    #[inline]
    fn reverse_accum<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        seed: f64,
        out: &mut S,
    ) -> IrResult<()> {
        if seed == 0.0 {
            return Ok(());
        }
        match self {
            Self::Slot(s) => {
                out.add_grad(*s, seed);
                Ok(())
            }
            Self::ScaledSlot { slot, scale } => {
                out.add_grad(*slot, seed * *scale);
                Ok(())
            }
            Self::Tape { tape, root } => {
                let vals = tape.eval(src, None)?;
                let mut adj = vec![0.0_f64; tape.len()];
                adj[*root as usize] = seed;
                let max_slot = tape
                    .nodes
                    .iter()
                    .filter_map(|n| match *n {
                        TNode::Slot(s) => Some(s),
                        _ => None,
                    })
                    .max()
                    .map_or(0, |m| m + 1);
                if max_slot == 0 {
                    return Ok(());
                }
                let mut tmp = vec![0.0_f64; max_slot];
                tape.reverse_grad(&vals, &mut adj, &mut tmp);
                for (s, g) in tmp.into_iter().enumerate() {
                    if g != 0.0 {
                        out.add_grad(s, g);
                    }
                }
                Ok(())
            }
        }
    }
}

/// How a precision group's scalar multiplier `tau_g` and log-normalizer are computed.
#[derive(Clone, Debug)]
enum GroupPrec {
    /// Constant precision `tau` (log-normalizer already absorbed in `const_alpha`).
    Const { tau: f64 },
    /// Normal scale `sigma > 0`: `tau = 1 / sigma^2`, log-normalizer `-rank * ln(sigma)`.
    InvSqSigma { expr: ScalarExpr, rank: f64 },
    /// Direct precision scale `s > 0` (`MultiNormalPrec`): `tau = s`, log-normalizer `0.5 * rank * ln(s)`.
    DirectPrec { expr: ScalarExpr, rank: f64 },
}

/// Outcome of evaluating a [`GroupPrec`] in generic `T: Real`.
enum GroupPrecEval<T> {
    /// Positive finite raw parameter and positive finite precision `tau`.
    Valid { tau: T, ln_norm: T },
    /// Positive finite raw parameter whose precision `tau` overflowed or underflowed (caller
    /// must route to `FastEval::Fallback`, e.g. scale-invariant QR).
    OverflowOrUnderflow,
    /// Out-of-support (`<= 0`) or non-finite raw parameter (caller must fail closed with `-inf`).
    Invalid,
}

/// Outcome of evaluating a [`GroupPrec`] in `f64`.
#[derive(Clone, Copy, Debug)]
enum GroupPrecF64 {
    /// Positive finite raw parameter and positive finite precision `tau`.
    Valid { tau: f64, ln_norm: f64, raw: f64 },
    /// Positive finite raw parameter whose precision `tau` overflowed or underflowed (caller
    /// must route to `FastEval::Fallback` before consuming RNG).
    OverflowOrUnderflow,
    /// Out-of-support (`<= 0`) or non-finite raw parameter (caller must fail closed with `-inf`
    /// or `Err(NotPositiveDefinite)` before consuming RNG).
    Invalid,
}

impl GroupPrec {
    /// Evaluate `GroupPrec` for generic `T: Real`, enforcing raw-scale positivity and finiteness
    /// for all non-enclosure types at the type level.
    #[inline]
    fn eval<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<GroupPrecEval<T>> {
        match self {
            Self::Const { tau } => Ok(GroupPrecEval::Valid {
                tau: T::cst(*tau),
                ln_norm: T::cst(0.0),
            }),
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval(src)?;
                let raw = sigma.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return Ok(GroupPrecEval::Invalid);
                }
                let tau = sigma.sq().recip();
                let tv = tau.value();
                if !T::is_enclosure() && (!tv.is_finite() || tv <= 0.0) {
                    return Ok(GroupPrecEval::OverflowOrUnderflow);
                }
                let ln_norm = -sigma.ln().scale(*rank);
                Ok(GroupPrecEval::Valid { tau, ln_norm })
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval(src)?;
                let raw = s.value();
                if !T::is_enclosure() && (!raw.is_finite() || raw <= 0.0) {
                    return Ok(GroupPrecEval::Invalid);
                }
                let ln_norm = s.ln().scale(0.5 * *rank);
                Ok(GroupPrecEval::Valid { tau: s, ln_norm })
            }
        }
    }

    /// Evaluate `GroupPrec` in `f64`, enforcing raw-scale positivity/finiteness and precision
    /// overflow/underflow handling at the type level.
    #[inline]
    fn eval_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<GroupPrecF64> {
        match self {
            Self::Const { tau } => Ok(GroupPrecF64::Valid {
                tau: *tau,
                ln_norm: 0.0,
                raw: *tau,
            }),
            Self::InvSqSigma { expr, rank } => {
                let sigma = expr.eval(src)?;
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Ok(GroupPrecF64::Invalid);
                }
                let tau = (sigma * sigma).recip();
                if !tau.is_finite() || tau <= 0.0 {
                    return Ok(GroupPrecF64::OverflowOrUnderflow);
                }
                let ln_norm = -sigma.ln() * *rank;
                Ok(GroupPrecF64::Valid {
                    tau,
                    ln_norm,
                    raw: sigma,
                })
            }
            Self::DirectPrec { expr, rank } => {
                let s = expr.eval(src)?;
                if !s.is_finite() || s <= 0.0 {
                    return Ok(GroupPrecF64::Invalid);
                }
                let ln_norm = s.ln() * (0.5 * *rank);
                Ok(GroupPrecF64::Valid {
                    tau: s,
                    ln_norm,
                    raw: s,
                })
            }
        }
    }

    /// Propagate `d ln Z / d tau` (plus log-normalizer derivative) into slot gradients.
    #[inline]
    fn backprop_tau<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        raw_val: f64,
        tau: f64,
        d_tau: f64,
        out: &mut S,
    ) -> IrResult<()> {
        match self {
            Self::Const { .. } => Ok(()),
            Self::InvSqSigma { expr, rank } => {
                // d(-rank * ln(sigma))/dsigma = -rank / sigma; d(tau)/dsigma = -2 * tau / sigma.
                let d_sigma = (-*rank - 2.0 * tau * d_tau) / raw_val;
                expr.reverse_accum(src, d_sigma, out)
            }
            Self::DirectPrec { expr, rank } => {
                // d(0.5 * rank * ln(s))/ds = 0.5 * rank / s.
                let d_s = 0.5 * *rank / raw_val + d_tau;
                expr.reverse_accum(src, d_s, out)
            }
        }
    }
}

/// Group-level offset + scalar residual statistics (shared across all 3 fast paths).
#[derive(Clone, Debug)]
struct GroupHeader {
    prec: GroupPrec,
    const_alpha: f64,
    /// Dynamic offset expressions `e_0, ..., e_{m-1}`; `u = [1.0, e_0 - a_0, ..., e_{m-1} - a_{m-1}]`.
    offsets: Vec<ScalarExpr>,
    /// Constant centering shifts `a_0, ..., a_{m-1}` (e.g. data mean `y_bar` for a scalar
    /// regression intercept) eliminating catastrophic cancellation in `u^T Q_g u` and `(Q_g u)_i`
    /// near the posterior mode while leaving gradients w.r.t. `offsets` unchanged (`d(e - a)/de = 1`).
    offset_shifts: Vec<f64>,
    /// Symmetric `(1 + m) x (1 + m)` matrix `Q_g` such that `rest_g = u^T Q_g u`.
    q_res: Vec<f64>,
}

impl GroupHeader {
    fn n_u(&self) -> usize {
        1 + self.offsets.len()
    }

    fn eval_u<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<Vec<T>> {
        let mut u = Vec::with_capacity(self.n_u());
        u.push(T::cst(1.0));
        for (expr, &shift) in self.offsets.iter().zip(&self.offset_shifts) {
            let v = expr.eval(src)?;
            u.push(if shift == 0.0 { v } else { v - T::cst(shift) });
        }
        Ok(u)
    }

    /// Compute `rest = u^T Q_g u` generically, returning `None` if catastrophic cancellation
    /// is detected (signaling fallback to exact unexpanded residual evaluation).
    fn eval_rest_checked<T: Real>(&self, tau: &T, u: &[T]) -> Option<T> {
        let m = u.len();
        if m == 1 {
            return Some(T::cst(self.q_res[0]));
        }
        let tau_v = tau.value().abs();
        let mut rest = T::cst(0.0);
        let mut abs_rest = 0.0_f64;
        for i in 0..m {
            let ui_abs = u[i].value().abs();
            let mut row_dot = T::cst(0.0);
            let mut abs_row = 0.0_f64;
            for j in 0..m {
                let qij = self.q_res[i * m + j];
                if qij != 0.0 {
                    row_dot = row_dot + u[j].scale(qij);
                    abs_row += qij.abs() * u[j].value().abs();
                }
            }
            if i >= 1 {
                let qu_v = row_dot.value();
                if !qu_v.is_finite()
                    || tau_v * f64::EPSILON * abs_row
                        > REST_CANCEL_TOL * (1.0 + (tau_v * qu_v).abs())
                {
                    return None;
                }
            }
            abs_rest += ui_abs * abs_row;
            rest = rest + u[i].clone() * row_dot;
        }
        let rest_v = rest.value();
        if !rest_v.is_finite()
            || rest_v < 0.0
            || tau_v * f64::EPSILON * abs_rest > REST_CANCEL_TOL * (1.0 + (tau_v * rest_v).abs())
        {
            return None;
        }
        Some(rest)
    }

    /// Fill stack buffer `u[0..n_u]` in `f64` with zero heap allocation.
    #[inline]
    fn eval_u_f64_buf(
        &self,
        src: &dyn SlotSource<f64>,
        out: &mut [f64; MAX_GROUP_OFFSETS + 1],
    ) -> IrResult<usize> {
        out[0] = 1.0;
        for (i, (expr, &shift)) in self.offsets.iter().zip(&self.offset_shifts).enumerate() {
            out[1 + i] = expr.eval(src)? - shift;
        }
        Ok(1 + self.offsets.len())
    }

    /// Compute `rest = u^T Q_g u` and `q_u = Q_g u` in `f64` into a stack buffer (zero heap alloc),
    /// returning `None` if catastrophic cancellation is detected.
    #[inline]
    fn eval_rest_and_qu_checked_f64_buf(
        &self,
        tau: f64,
        u: &[f64],
        qu_out: &mut [f64; MAX_GROUP_OFFSETS + 1],
    ) -> Option<f64> {
        let m = u.len();
        if m == 1 {
            let q00 = self.q_res[0];
            qu_out[0] = q00;
            return Some(q00);
        }
        let tau_v = tau.abs();
        let mut rest = 0.0;
        let mut abs_rest = 0.0;
        for i in 0..m {
            let mut s = 0.0;
            let mut abs_row = 0.0;
            for j in 0..m {
                let qij = self.q_res[i * m + j];
                if qij != 0.0 {
                    s += qij * u[j];
                    abs_row += qij.abs() * u[j].abs();
                }
            }
            if i >= 1
                && (!s.is_finite()
                    || tau_v * f64::EPSILON * abs_row > REST_CANCEL_TOL * (1.0 + (tau_v * s).abs()))
            {
                return None;
            }
            qu_out[i] = s;
            rest += u[i] * s;
            abs_rest += u[i].abs() * abs_row;
        }
        if !rest.is_finite()
            || rest < 0.0
            || tau_v * f64::EPSILON * abs_rest > REST_CANCEL_TOL * (1.0 + (tau_v * rest).abs())
        {
            return None;
        }
        Some(rest)
    }
}

/// Memory budget tracker for fast-path compilation (returns `None` on cap overflow).
struct MemBudget {
    used: usize,
    limit: usize,
}

impl MemBudget {
    const fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    fn charge(&mut self, bytes: usize) -> Option<()> {
        let next = self.used.checked_add(bytes)?;
        if next > self.limit {
            return None;
        }
        self.used = next;
        Some(())
    }
}

/// Sparse-first symmetric Gram matrix accumulator: stays compact for diagonal/sparse groups
/// (avoiding `O(K d^2)` allocation explosions) and promotes to dense only when `nnz > 2 * d`
/// and within `MemBudget`.
enum GramAccum {
    Sparse(HashMap<(usize, usize), f64>),
    Dense(Vec<f64>),
}

impl GramAccum {
    fn new(dim: usize, budget: &mut MemBudget) -> Option<Self> {
        if dim <= 32 {
            let bytes = dim.checked_mul(dim)?.checked_mul(size_of::<f64>())?;
            budget.charge(bytes)?;
            Some(Self::Dense(vec![0.0; dim * dim]))
        } else {
            Some(Self::Sparse(HashMap::new()))
        }
    }

    fn add(
        &mut self,
        dim: usize,
        i: usize,
        j: usize,
        val: f64,
        budget: &mut MemBudget,
    ) -> Option<()> {
        if val == 0.0 {
            return Some(());
        }
        match self {
            Self::Dense(v) => {
                v[i * dim + j] += val;
                Some(())
            }
            Self::Sparse(map) => {
                if let Some(slot) = map.get_mut(&(i, j)) {
                    *slot += val;
                    return Some(());
                }
                // Approximate HashMap entry footprint (key + value + control/load factor).
                budget.charge(32)?;
                map.insert((i, j), val);
                if map.len() > 4 * dim {
                    let bytes = dim.checked_mul(dim)?.checked_mul(size_of::<f64>())?;
                    budget.charge(bytes)?;
                    let mut dense = vec![0.0; dim * dim];
                    for (&(r, c), &v) in map.iter() {
                        dense[r * dim + c] = v;
                    }
                    *self = Self::Dense(dense);
                }
                Some(())
            }
        }
    }

    fn into_group_mat(self, dim: usize) -> GroupMat {
        match self {
            Self::Dense(gram) => classify_group_mat(&gram, dim),
            Self::Sparse(map) => {
                let mut diag = Vec::new();
                let mut lower = Vec::new();
                for ((i, j), v) in map {
                    if v == 0.0 {
                        continue;
                    }
                    if i == j {
                        diag.push((i, v));
                    } else if i > j {
                        lower.push((i, j, v));
                    }
                }
                diag.sort_unstable_by_key(|&(i, _)| i);
                lower.sort_unstable_by_key(|&(i, j, _)| (i, j));
                if lower.is_empty() {
                    GroupMat::Diagonal(diag)
                } else {
                    GroupMat::Sparse { diag, lower }
                }
            }
        }
    }
}

/// Intermediate unified constant-design (or per-coordinate parameter-scaled) representation
/// extracted once from `GaussianMarginalSpec`.
struct HoistedGroup {
    header: GroupHeader,
    /// Compact symmetric PSD matrix `G_g` (`Diagonal`, `Sparse`, or `Dense`).
    mat: GroupMat,
    /// Linear basis vectors `B_g` of shape `(1 + m) x d` (empty if identically zero).
    lin_basis: Vec<f64>,
    /// Optional per-coordinate dynamic scaling `s_{g,k}(θ)` (`P_g = τ_g S_g G_g S_g`,
    /// `b_g = τ_g S_g L_g^T u_g`). Empty for constant-design groups.
    coord_scales: Vec<(usize, ScalarExpr)>,
}

impl HoistedGroup {
    #[inline]
    fn lin_get(&self, d: usize, t: usize, k: usize) -> f64 {
        if self.lin_basis.is_empty() {
            0.0
        } else {
            self.lin_basis[t * d + k]
        }
    }
}

struct HoistedForm {
    dim: usize,
    groups: Vec<HoistedGroup>,
}

/// Evaluate a tape node if it is purely constant (reads no slots or holes).
fn eval_const_node(tape: &LocalTape, node: u32) -> Option<f64> {
    fn rec(nodes: &[TNode], idx: u32) -> Option<f64> {
        match nodes[idx as usize] {
            TNode::Const(v) => v.is_finite().then_some(v),
            TNode::Slot(_) | TNode::Hole => None,
            TNode::Un(op, a) => {
                let x = rec(nodes, a)?;
                let y = crate::graph::expr::apply_un(op, &x);
                y.is_finite().then_some(y)
            }
            TNode::Bin(op, a, b) => {
                let x = rec(nodes, a)?;
                let y = rec(nodes, b)?;
                let z = match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => x / y,
                    BinOp::LogAddExp => f64::log_add_exp(&x, &y),
                    BinOp::LogDiffExp => f64::log_diff_exp(&x, &y),
                    BinOp::Max => f64::fmax(&x, &y),
                    BinOp::Min => f64::fmin(&x, &y),
                    BinOp::Log1pSqDiv => f64::log1p_sq_div(&x, &y),
                };
                z.is_finite().then_some(z)
            }
        }
    }
    rec(&tape.nodes, node)
}

/// Decompose a `keep`-only tape node into `const_val + sum_k coef_k * expr_k`.
fn decompose_offset(
    tape: &LocalTape,
    node: u32,
    scale: f64,
    const_out: &mut f64,
    terms_out: &mut BTreeMap<String, (ScalarExpr, f64)>,
) -> Option<()> {
    if scale == 0.0 {
        return Some(());
    }
    if let Some(c) = eval_const_node(tape, node) {
        *const_out += scale * c;
        return Some(());
    }
    match tape.nodes[node as usize] {
        TNode::Hole => None,
        TNode::Un(UnOp::Neg, a) => decompose_offset(tape, a, -scale, const_out, terms_out),
        TNode::Bin(BinOp::Add, a, b) => {
            decompose_offset(tape, a, scale, const_out, terms_out)?;
            decompose_offset(tape, b, scale, const_out, terms_out)
        }
        TNode::Bin(BinOp::Sub, a, b) => {
            decompose_offset(tape, a, scale, const_out, terms_out)?;
            decompose_offset(tape, b, -scale, const_out, terms_out)
        }
        TNode::Bin(BinOp::Mul, a, b) => {
            if let Some(ca) = eval_const_node(tape, a) {
                decompose_offset(tape, b, scale * ca, const_out, terms_out)
            } else if let Some(cb) = eval_const_node(tape, b) {
                decompose_offset(tape, a, scale * cb, const_out, terms_out)
            } else {
                let (key, expr) = ScalarExpr::from_tape_node(tape, node);
                let entry = terms_out.entry(key).or_insert((expr, 0.0));
                entry.1 += scale;
                Some(())
            }
        }
        TNode::Bin(BinOp::Div, a, b) => {
            if let Some(cb) = eval_const_node(tape, b)
                && cb != 0.0
            {
                decompose_offset(tape, a, scale / cb, const_out, terms_out)
            } else {
                let (key, expr) = ScalarExpr::from_tape_node(tape, node);
                let entry = terms_out.entry(key).or_insert((expr, 0.0));
                entry.1 += scale;
                Some(())
            }
        }
        _ => {
            let (key, expr) = ScalarExpr::from_tape_node(tape, node);
            let entry = terms_out.entry(key).or_insert((expr, 0.0));
            entry.1 += scale;
            Some(())
        }
    }
}

/// Extract a scalar coefficient `c_node = const_factor * optional_dynamic_scale(θ)` from a
/// `keep`-only tape node (e.g. `-floor[n] * sigma_beta` -> `(-floor[n], Some(sigma_beta))`).
fn extract_scaled_coef(tape: &LocalTape, node: u32) -> Option<(f64, Option<(String, ScalarExpr)>)> {
    if let Some(c) = eval_const_node(tape, node) {
        return Some((c, None));
    }
    match tape.nodes[node as usize] {
        TNode::Hole => None,
        TNode::Un(UnOp::Neg, a) => {
            let (c, s) = extract_scaled_coef(tape, a)?;
            Some((-c, s))
        }
        TNode::Bin(BinOp::Mul, a, b) => {
            if let Some(ca) = eval_const_node(tape, a) {
                if ca == 0.0 {
                    return Some((0.0, None));
                }
                let (cb, s) = extract_scaled_coef(tape, b)?;
                Some((ca * cb, s))
            } else if let Some(cb) = eval_const_node(tape, b) {
                if cb == 0.0 {
                    return Some((0.0, None));
                }
                let (ca, s) = extract_scaled_coef(tape, a)?;
                Some((ca * cb, s))
            } else {
                Some((1.0, Some(ScalarExpr::from_tape_node(tape, node))))
            }
        }
        TNode::Bin(BinOp::Div, a, b) => {
            if let Some(cb) = eval_const_node(tape, b)
                && cb != 0.0
            {
                let (ca, s) = extract_scaled_coef(tape, a)?;
                Some((ca / cb, s))
            } else {
                Some((1.0, Some(ScalarExpr::from_tape_node(tape, node))))
            }
        }
        _ => Some((1.0, Some(ScalarExpr::from_tape_node(tape, node)))),
    }
}

#[derive(Clone)]
enum CoordScaleKey {
    Unset,
    Unit,
    Scaled(String),
}

struct GroupBuilder {
    prec: GroupPrec,
    const_alpha: f64,
    offset_map: HashMap<String, usize>,
    offsets: Vec<ScalarExpr>,
    offset_shifts: Vec<f64>,
    gram: GramAccum,
    /// Per-u-index linear basis row of length `d` allocated lazily on first nonzero entry.
    lin_rows: Vec<Option<Vec<f64>>>,
    /// Per-u-index symmetric residual matrix stored dynamically as `Vec<Vec<f64>>`.
    q_rows: Vec<Vec<f64>>,
    /// Per-coordinate dynamic scale lock (`Unset`, constant `1.0`, or keyed `ScalarExpr`).
    coord_scale_keys: Vec<CoordScaleKey>,
    coord_scales: Vec<Option<ScalarExpr>>,
    dim: usize,
}

impl GroupBuilder {
    fn new(prec: GroupPrec, dim: usize, budget: &mut MemBudget) -> Option<Self> {
        let gram = GramAccum::new(dim, budget)?;
        Some(Self {
            prec,
            const_alpha: 0.0,
            offset_map: HashMap::new(),
            offsets: Vec::new(),
            offset_shifts: Vec::new(),
            gram,
            lin_rows: vec![None],
            q_rows: vec![vec![0.0]],
            coord_scale_keys: vec![CoordScaleKey::Unset; dim],
            coord_scales: vec![None; dim],
            dim,
        })
    }

    fn register_coord_scale(
        &mut self,
        k: usize,
        scale: Option<(String, ScalarExpr)>,
    ) -> Option<()> {
        match (&self.coord_scale_keys[k], scale) {
            (CoordScaleKey::Unset, None) => {
                self.coord_scale_keys[k] = CoordScaleKey::Unit;
                Some(())
            }
            (CoordScaleKey::Unset, Some((key, expr))) => {
                self.coord_scale_keys[k] = CoordScaleKey::Scaled(key);
                self.coord_scales[k] = Some(expr);
                Some(())
            }
            (CoordScaleKey::Unit, None) => Some(()),
            (CoordScaleKey::Scaled(prev), Some((key, _))) if *prev == key => Some(()),
            _ => None,
        }
    }

    fn intern_offset(&mut self, key: String, expr: ScalarExpr) -> Option<usize> {
        if let Some(&idx) = self.offset_map.get(&key) {
            return Some(idx);
        }
        if self.offsets.len() >= MAX_GROUP_OFFSETS {
            return None;
        }
        let u_idx = 1 + self.offsets.len();
        self.offsets.push(expr);
        self.offset_shifts.push(0.0);
        self.offset_map.insert(key, u_idx);
        self.lin_rows.push(None);
        let new_m = 1 + self.offsets.len();
        for row in &mut self.q_rows {
            row.resize(new_m, 0.0);
        }
        self.q_rows.push(vec![0.0; new_m]);
        Some(u_idx)
    }

    /// `true` iff offset `u_idx >= 1` has not yet been accumulated into `lin_rows` or `q_rows`,
    /// so its constant centering shift `offset_shifts[u_idx - 1]` may be chosen freely.
    fn offset_unused(&self, u_idx: usize) -> bool {
        self.lin_rows[u_idx].is_none()
            && self.q_rows[u_idx].iter().all(|&x| x == 0.0)
            && self.q_rows.iter().all(|row| row[u_idx] == 0.0)
    }

    /// Express `r0_const + sum_k c_k e_{u_k - 1}` in the shifted basis
    /// `u_t = e_{t-1} - offset_shifts[t-1]`.
    fn shift_r0_terms(&self, r0_const: f64, dyn_terms: &[(usize, f64)]) -> Vec<(usize, f64)> {
        let mut c0 = r0_const;
        for &(u_idx, c) in dyn_terms {
            c0 += c * self.offset_shifts[u_idx - 1];
        }
        let mut out = Vec::with_capacity(1 + dyn_terms.len());
        if c0 != 0.0 {
            out.push((0, c0));
        }
        out.extend_from_slice(dyn_terms);
        out
    }

    fn add_gram(&mut self, i: usize, j: usize, val: f64, budget: &mut MemBudget) -> Option<()> {
        self.gram.add(self.dim, i, j, val, budget)
    }

    fn add_lin(&mut self, u_idx: usize, k: usize, val: f64, budget: &mut MemBudget) -> Option<()> {
        if val == 0.0 {
            return Some(());
        }
        if self.lin_rows[u_idx].is_none() {
            let bytes = self.dim.checked_mul(size_of::<f64>())?;
            budget.charge(bytes)?;
            self.lin_rows[u_idx] = Some(vec![0.0; self.dim]);
        }
        if let Some(row) = &mut self.lin_rows[u_idx] {
            row[k] += val;
        }
        Some(())
    }

    /// Add one scalar quadratic residual term `r = r0(u) + sum_k a_k w_k` with weight `w_scale`
    /// (`P += tau * w_scale * a a^T`, `b -= tau * w_scale * r0 a`, `c -= 0.5 * tau * w_scale * r0^2`).
    fn add_rank1_residual(
        &mut self,
        w_scale: f64,
        r0_terms: &[(usize, f64)],
        coefs: &[(usize, f64)],
        budget: &mut MemBudget,
    ) -> Option<()> {
        if w_scale == 0.0 {
            return Some(());
        }
        for &(k, ak) in coefs {
            let wak = w_scale * ak;
            for &(l, al) in coefs {
                self.add_gram(k, l, wak * al, budget)?;
            }
            for &(u_idx, c_u) in r0_terms {
                self.add_lin(u_idx, k, -wak * c_u, budget)?;
            }
        }
        for &(u1, c1) in r0_terms {
            let wc1 = w_scale * c1;
            for &(u2, c2) in r0_terms {
                self.q_rows[u1][u2] += wc1 * c2;
            }
        }
        Some(())
    }

    fn finish(self, budget: &mut MemBudget) -> Option<HoistedGroup> {
        let m = 1 + self.offsets.len();
        let d = self.dim;
        let any_lin = self
            .lin_rows
            .iter()
            .any(|row| row.as_ref().is_some_and(|r| r.iter().any(|&x| x != 0.0)));
        let lin_basis = if any_lin {
            let alloc_rows = self.lin_rows.iter().filter(|r| r.is_some()).count();
            let extra_rows = m.saturating_sub(alloc_rows);
            if extra_rows > 0 {
                let bytes = extra_rows.checked_mul(d)?.checked_mul(size_of::<f64>())?;
                budget.charge(bytes)?;
            }
            let mut basis = vec![0.0; m * d];
            for (t, row_opt) in self.lin_rows.iter().enumerate() {
                if let Some(row) = row_opt {
                    basis[t * d..(t + 1) * d].copy_from_slice(row);
                }
            }
            basis
        } else {
            Vec::new()
        };
        let mut q_res = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                q_res[i * m + j] = self.q_rows[i][j];
            }
        }
        let coord_scales: Vec<(usize, ScalarExpr)> = self
            .coord_scales
            .into_iter()
            .enumerate()
            .filter_map(|(k, opt)| opt.map(|expr| (k, expr)))
            .collect();
        Some(HoistedGroup {
            header: GroupHeader {
                prec: self.prec,
                const_alpha: self.const_alpha,
                offsets: self.offsets,
                offset_shifts: self.offset_shifts,
                q_res,
            },
            mat: self.gram.into_group_mat(d),
            lin_basis,
            coord_scales,
        })
    }
}

/// Extract a unified constant-design `HoistedForm` from `spec`.
/// Returns `None` if any member has a `keep`-dependent design matrix, Wiener factor,
/// per-row noise/offset, or exceeds memory/size bounds (triggering exact fallback to the general path).
#[allow(clippy::too_many_lines)]
fn extract_hoisted_form(spec: &GaussianMarginalSpec) -> Option<HoistedForm> {
    let d = spec.dim;
    if d == 0 || spec.members.len() != spec.forms.len() || spec.members.is_empty() {
        return None;
    }

    let mut budget = MemBudget::new(MAX_FAST_PATH_BYTES);
    let mut group_map: HashMap<String, usize> = HashMap::new();
    let mut builders: Vec<GroupBuilder> = Vec::new();

    let get_or_insert = |map: &mut HashMap<String, usize>,
                         builders: &mut Vec<GroupBuilder>,
                         budget: &mut MemBudget,
                         key: String,
                         prec: GroupPrec|
     -> Option<usize> {
        if let Some(&idx) = map.get(&key) {
            Some(idx)
        } else {
            let idx = builders.len();
            builders.push(GroupBuilder::new(prec, d, budget)?);
            map.insert(key, idx);
            Some(idx)
        }
    };

    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        match form {
            MemberForm::Scalar { r, family } => {
                // Extract `const_factor * optional_coord_scale(θ)` per eliminated coordinate.
                let mut coefs: Vec<(usize, f64)> = Vec::with_capacity(r.terms.len());
                let mut coef_scales: Vec<(usize, Option<(String, ScalarExpr)>)> =
                    Vec::with_capacity(r.terms.len());
                for &(k, c_node) in &r.terms {
                    let (c_val, scale_opt) = extract_scaled_coef(&m.tape, c_node)?;
                    if c_val != 0.0 {
                        coefs.push((k, c_val));
                        coef_scales.push((k, scale_opt));
                    }
                }
                let (gi, weight) = match family {
                    ScalarFamily::StdNormal => {
                        let gi = get_or_insert(
                            &mut group_map,
                            &mut builders,
                            &mut budget,
                            "const:1".to_owned(),
                            GroupPrec::Const { tau: 1.0 },
                        )?;
                        builders[gi].const_alpha -= mult * HALF_LN_2PI;
                        (gi, mult)
                    }
                    ScalarFamily::Normal => {
                        let s_node = m.args[2];
                        if let Some(s_val) = eval_const_node(&m.tape, s_node) {
                            if !(s_val > 0.0) || !s_val.is_finite() {
                                return None;
                            }
                            let tau = mult / (s_val * s_val);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                "const:1".to_owned(),
                                GroupPrec::Const { tau: 1.0 },
                            )?;
                            builders[gi].const_alpha += mult * (-s_val.ln() - HALF_LN_2PI);
                            (gi, tau)
                        } else {
                            let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                format!("inv_sq:{s_key}"),
                                GroupPrec::InvSqSigma {
                                    expr: s_expr,
                                    rank: 0.0,
                                },
                            )?;
                            if let GroupPrec::InvSqSigma { rank, .. } = &mut builders[gi].prec {
                                *rank += mult;
                            }
                            builders[gi].const_alpha -= mult * HALF_LN_2PI;
                            (gi, mult)
                        }
                    }
                    ScalarFamily::Wiener { .. } => return None,
                };

                let mut r0_const = 0.0;
                let mut r0_map: BTreeMap<String, (ScalarExpr, f64)> = BTreeMap::new();
                decompose_offset(&m.tape, r.offset, 1.0, &mut r0_const, &mut r0_map)?;

                let gb = &mut builders[gi];
                for (k, scale_opt) in coef_scales {
                    gb.register_coord_scale(k, scale_opt)?;
                }
                let mut dyn_terms: Vec<(usize, f64)> = Vec::with_capacity(r0_map.len());
                for (okey, (oexpr, c)) in r0_map {
                    if c != 0.0 {
                        let u_idx = gb.intern_offset(okey, oexpr)?;
                        dyn_terms.push((u_idx, c));
                    }
                }
                let r0_terms = gb.shift_r0_terms(r0_const, &dyn_terms);
                gb.add_rank1_residual(weight, &r0_terms, &coefs, &mut budget)?;
            }
            MemberForm::LinearGaussian { cols } => {
                if mult.to_bits() != 1.0_f64.to_bits() {
                    return None;
                }
                let FactorKind::LinearGaussian(lg) = &m.kind else {
                    return None;
                };
                if lg.noise != NoiseKind::SharedSigma || matches!(lg.offset, OffsetKind::PerRow) {
                    return None;
                }
                let (n, p) = (lg.n, lg.p);
                #[allow(clippy::cast_precision_loss)]
                let nf = n as f64;
                let n_off = usize::from(matches!(lg.offset, OffsetKind::Scalar));
                let noise0 = p + n_off;
                let s_node = m.args[noise0];
                let (gi, weight) = if let Some(s_val) = eval_const_node(&m.tape, s_node) {
                    if !(s_val > 0.0) || !s_val.is_finite() {
                        return None;
                    }
                    let gi = get_or_insert(
                        &mut group_map,
                        &mut builders,
                        &mut budget,
                        "const:1".to_owned(),
                        GroupPrec::Const { tau: 1.0 },
                    )?;
                    builders[gi].const_alpha += -nf * s_val.ln() - nf * HALF_LN_2PI;
                    (gi, 1.0 / (s_val * s_val))
                } else {
                    let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                    let gi = get_or_insert(
                        &mut group_map,
                        &mut builders,
                        &mut budget,
                        format!("inv_sq:{s_key}"),
                        GroupPrec::InvSqSigma {
                            expr: s_expr,
                            rank: 0.0,
                        },
                    )?;
                    if let GroupPrec::InvSqSigma { rank, .. } = &mut builders[gi].prec {
                        *rank += nf;
                    }
                    builders[gi].const_alpha -= nf * HALF_LN_2PI;
                    (gi, 1.0)
                };

                let gb = &mut builders[gi];

                // LinearGaussian always contributes unscaled (unit-scale) eliminated columns:
                // lock unit scale on every eliminated coordinate touched by this member so a
                // keep-dependent `coord_scale` from a scalar member in the same precision group
                // cannot silently rescale this LinearGaussian contribution.
                for &kw in cols.iter().flatten() {
                    gb.register_coord_scale(kw, None)?;
                }
                let mut o_const = 0.0;
                let mut o_terms: Vec<(usize, f64)> = Vec::new();
                if matches!(lg.offset, OffsetKind::Scalar) {
                    let mut omap = BTreeMap::new();
                    decompose_offset(&m.tape, m.args[p], 1.0, &mut o_const, &mut omap)?;
                    for (okey, (oexpr, c)) in omap {
                        if c != 0.0 {
                            let u_idx = gb.intern_offset(okey, oexpr)?;
                            o_terms.push((u_idx, c));
                        }
                    }
                }
                let mut kept_decomp: Vec<(usize, f64, Vec<(usize, f64)>)> = Vec::new();
                for (j, cj) in cols.iter().enumerate() {
                    if cj.is_none() {
                        let mut xc = 0.0;
                        let mut xmap = BTreeMap::new();
                        decompose_offset(&m.tape, m.args[j], 1.0, &mut xc, &mut xmap)?;
                        let mut xterms = Vec::new();
                        for (okey, (oexpr, c)) in xmap {
                            if c != 0.0 {
                                let u_idx = gb.intern_offset(okey, oexpr)?;
                                xterms.push((u_idx, c));
                            }
                        }
                        kept_decomp.push((j, xc, xterms));
                    }
                }

                // Center a fresh single-variable scalar intercept (e.g. `Intercept` in GLM
                // regressions) at the response mean `y_bar = mean(y)` so `y - o` is accumulated
                // directly around `y - y_bar`, eliminating catastrophic cancellation in
                // `u^T Q_g u` and `(Q_g u)_i` near the posterior mode.
                if matches!(lg.offset, OffsetKind::Scalar) && o_terms.len() == 1 && n > 0 {
                    let (u_idx, c) = o_terms[0];
                    if c != 0.0 && gb.offset_unused(u_idx) {
                        let y_bar = lg.y.iter().sum::<f64>() / nf;
                        let shift = (y_bar - o_const) / c;
                        if shift.is_finite() {
                            gb.offset_shifts[u_idx - 1] = shift;
                        }
                    }
                }
                let mut o_const_shifted = o_const;
                for &(u_idx, c) in &o_terms {
                    o_const_shifted += c * gb.offset_shifts[u_idx - 1];
                }
                for (_, xc, xterms) in &mut kept_decomp {
                    for &(u_idx, c) in xterms.iter() {
                        *xc += c * gb.offset_shifts[u_idx - 1];
                    }
                }
                let y_shift = if o_const_shifted.is_finite() {
                    o_const_shifted
                } else {
                    0.0
                };
                let o_const = o_const_shifted - y_shift;

                // Compute (or reuse) sufficient statistics around `dy_r = y_r - y_shift`
                // (`G = A^T A`, `A^T dy`, `A^T 1`, `dy^T dy`, `sum dy`).
                let (gram_a, aty, at1, yty, sum_y): (
                    std::borrow::Cow<'_, [f64]>,
                    std::borrow::Cow<'_, [f64]>,
                    std::borrow::Cow<'_, [f64]>,
                    f64,
                    f64,
                ) = if let Some(h) = &lg.hoisted {
                    if y_shift == 0.0 {
                        (
                            std::borrow::Cow::Borrowed(&h.gram),
                            std::borrow::Cow::Borrowed(&h.aty),
                            std::borrow::Cow::Borrowed(&h.at1),
                            h.yty,
                            h.sum_y,
                        )
                    } else {
                        let mut ay = vec![0.0; p];
                        let mut yy = 0.0;
                        let mut sy = 0.0;
                        for r in 0..n {
                            let dy = lg.y[r] - y_shift;
                            yy += dy * dy;
                            sy += dy;
                            let row = &lg.design[r * p..(r + 1) * p];
                            for j in 0..p {
                                let aj = row[j];
                                if aj != 0.0 {
                                    ay[j] += aj * dy;
                                }
                            }
                        }
                        (
                            std::borrow::Cow::Borrowed(&h.gram),
                            std::borrow::Cow::Owned(ay),
                            std::borrow::Cow::Borrowed(&h.at1),
                            yy,
                            sy,
                        )
                    }
                } else {
                    let gr_bytes = p.checked_mul(p)?.checked_mul(size_of::<f64>())?;
                    if gr_bytes > MAX_FAST_PATH_BYTES {
                        return None;
                    }
                    let mut gr = vec![0.0; p * p];
                    let mut ay = vec![0.0; p];
                    let mut a1 = vec![0.0; p];
                    let mut yy = 0.0;
                    let mut sy = 0.0;
                    for r in 0..n {
                        let dy = lg.y[r] - y_shift;
                        yy += dy * dy;
                        sy += dy;
                        let row = &lg.design[r * p..(r + 1) * p];
                        for j in 0..p {
                            let aj = row[j];
                            if aj == 0.0 {
                                continue;
                            }
                            ay[j] += aj * dy;
                            a1[j] += aj;
                            for l in j..p {
                                let al = row[l];
                                if al != 0.0 {
                                    gr[j * p + l] += aj * al;
                                }
                            }
                        }
                    }
                    for j in 0..p {
                        for l in 0..j {
                            gr[j * p + l] = gr[l * p + j];
                        }
                    }
                    (
                        std::borrow::Cow::Owned(gr),
                        std::borrow::Cow::Owned(ay),
                        std::borrow::Cow::Owned(a1),
                        yy,
                        sy,
                    )
                };

                // Helper: map `o` and `x_j` into u-vector terms:
                // r_{0, i} = (y_i - o_const - sum_m A_{im} xc_m) - sum_t o_t u_t - sum_{m, t} A_{im} x_{m, t} u_t.
                // 1) Eliminated-eliminated Gram block:
                for (j, cj) in cols.iter().enumerate() {
                    let Some(kw) = *cj else { continue };
                    for (l, cl) in cols.iter().enumerate() {
                        if let Some(lw) = *cl {
                            let gm = gram_a[j * p + l];
                            if gm != 0.0 {
                                gb.add_gram(kw, lw, weight * gm, &mut budget)?;
                            }
                        }
                    }
                    // Linear basis row 0 (const): weight * (aty[j] - o_const * at1[j] - sum_m gram_a[j, m] * xc_m).
                    let mut b0 = aty[j] - o_const * at1[j];
                    for &(jm, xc, _) in &kept_decomp {
                        if xc != 0.0 {
                            b0 -= gram_a[j * p + jm] * xc;
                        }
                    }
                    gb.add_lin(0, kw, weight * b0, &mut budget)?;
                    // Linear basis from `o` dynamic terms: -at1[j] * c
                    for &(u_idx, c) in &o_terms {
                        gb.add_lin(u_idx, kw, -weight * at1[j] * c, &mut budget)?;
                    }
                    // Linear basis from kept columns dynamic terms: -gram_a[j, jm] * c
                    for (jm, _, xterms) in &kept_decomp {
                        let gm = gram_a[j * p + *jm];
                        if gm != 0.0 {
                            for &(u_idx, c) in xterms {
                                gb.add_lin(u_idx, kw, -weight * gm * c, &mut budget)?;
                            }
                        }
                    }
                }

                // 2) Scalar residual matrix Q_g = u^T Q_g u:
                // Express r0_i = (y_i) * u_0 + (-o_const * u_0 - sum o_t u_t) * 1 + sum_m (-xc_m u_0 - sum x_{m,t} u_t) A_{im}.
                // Let `o_all = [(0, o_const)] + o_terms`, `x_all[m] = [(0, xc_m)] + xterms_m`.
                let mut o_all: Vec<(usize, f64)> = Vec::with_capacity(1 + o_terms.len());
                if o_const != 0.0 {
                    o_all.push((0, o_const));
                }
                o_all.extend_from_slice(&o_terms);

                // y^T y on (0, 0)
                gb.q_rows[0][0] += weight * yty;
                // -2 (y^T 1) o
                for &(u_idx, c) in &o_all {
                    let v = -weight * sum_y * c;
                    gb.q_rows[0][u_idx] += v;
                    gb.q_rows[u_idx][0] += v;
                }
                // + n o^2
                for &(u1, c1) in &o_all {
                    for &(u2, c2) in &o_all {
                        gb.q_rows[u1][u2] += weight * nf * c1 * c2;
                    }
                }
                // Kept columns terms
                for (idx1, (j1, xc1, xt1)) in kept_decomp.iter().enumerate() {
                    let mut x1_all: Vec<(usize, f64)> = Vec::with_capacity(1 + xt1.len());
                    if *xc1 != 0.0 {
                        x1_all.push((0, *xc1));
                    }
                    x1_all.extend_from_slice(xt1);
                    // -2 (A^T y)[j1] * x1
                    for &(u_idx, c) in &x1_all {
                        let v = -weight * aty[*j1] * c;
                        gb.q_rows[0][u_idx] += v;
                        gb.q_rows[u_idx][0] += v;
                    }
                    // +2 (A^T 1)[j1] * o * x1
                    for &(uo, co) in &o_all {
                        for &(ux, cx) in &x1_all {
                            let v = weight * at1[*j1] * co * cx;
                            gb.q_rows[uo][ux] += v;
                            gb.q_rows[ux][uo] += v;
                        }
                    }
                    // + x1 * gram_a[j1, j2] * x2
                    for (idx2, (j2, xc2, xt2)) in kept_decomp.iter().enumerate() {
                        if idx2 < idx1 {
                            continue;
                        }
                        let gm = gram_a[*j1 * p + *j2];
                        if gm == 0.0 {
                            continue;
                        }
                        let mut x2_all: Vec<(usize, f64)> = Vec::with_capacity(1 + xt2.len());
                        if *xc2 != 0.0 {
                            x2_all.push((0, *xc2));
                        }
                        x2_all.extend_from_slice(xt2);
                        for &(u1, c1) in &x1_all {
                            for &(u2, c2) in &x2_all {
                                let v = weight * gm * c1 * c2;
                                gb.q_rows[u1][u2] += v;
                                if idx1 != idx2 {
                                    gb.q_rows[u2][u1] += v;
                                }
                            }
                        }
                    }
                }
            }
            MemberForm::Mvn { r } => {
                if mult.to_bits() != 1.0_f64.to_bits() {
                    return None;
                }
                let FactorKind::MultiNormalPrec(mv) = &m.kind else {
                    return None;
                };
                let dm = mv.d;
                let mut row_coefs: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dm);
                for ri in r {
                    let mut cs = Vec::with_capacity(ri.terms.len());
                    for &(k, c_node) in &ri.terms {
                        let c_val = eval_const_node(&m.tape, c_node)?;
                        if c_val != 0.0 {
                            cs.push((k, c_val));
                        }
                    }
                    row_coefs.push(cs);
                }
                match &mv.prec {
                    PrecisionKind::Diagonal => {
                        for i in 0..dm {
                            let q_node = m.args[2 * dm + i];
                            let (gi, weight) = if let Some(qv) = eval_const_node(&m.tape, q_node) {
                                if !(qv > 0.0) || !qv.is_finite() {
                                    return None;
                                }
                                let gi = get_or_insert(
                                    &mut group_map,
                                    &mut builders,
                                    &mut budget,
                                    "const:1".to_owned(),
                                    GroupPrec::Const { tau: 1.0 },
                                )?;
                                builders[gi].const_alpha += 0.5 * qv.ln() - HALF_LN_2PI;
                                (gi, qv)
                            } else {
                                let (q_key, q_expr) = ScalarExpr::from_tape_node(&m.tape, q_node);
                                let gi = get_or_insert(
                                    &mut group_map,
                                    &mut builders,
                                    &mut budget,
                                    format!("prec:{q_key}"),
                                    GroupPrec::DirectPrec {
                                        expr: q_expr,
                                        rank: 0.0,
                                    },
                                )?;
                                if let GroupPrec::DirectPrec { rank, .. } = &mut builders[gi].prec {
                                    *rank += 1.0;
                                }
                                builders[gi].const_alpha -= HALF_LN_2PI;
                                (gi, 1.0)
                            };
                            let mut r0_const = 0.0;
                            let mut r0_map = BTreeMap::new();
                            decompose_offset(
                                &m.tape,
                                r[i].offset,
                                1.0,
                                &mut r0_const,
                                &mut r0_map,
                            )?;
                            let gb = &mut builders[gi];
                            for &(k, _) in &row_coefs[i] {
                                gb.register_coord_scale(k, None)?;
                            }
                            let mut dyn_terms = Vec::with_capacity(r0_map.len());
                            for (okey, (oexpr, c)) in r0_map {
                                if c != 0.0 {
                                    let u_idx = gb.intern_offset(okey, oexpr)?;
                                    dyn_terms.push((u_idx, c));
                                }
                            }
                            let r0_terms = gb.shift_r0_terms(r0_const, &dyn_terms);
                            gb.add_rank1_residual(weight, &r0_terms, &row_coefs[i], &mut budget)?;
                        }
                    }
                    PrecisionKind::DenseScaled { q0, log_det_q0 }
                    | PrecisionKind::SemiDefiniteScaled {
                        q0,
                        log_pdet_q0: log_det_q0,
                        ..
                    } => {
                        #[allow(clippy::cast_precision_loss)]
                        let rf = match &mv.prec {
                            PrecisionKind::DenseScaled { .. } => dm as f64,
                            PrecisionKind::SemiDefiniteScaled { rank, .. } => *rank as f64,
                            PrecisionKind::Diagonal => unreachable!(),
                        };
                        let s_node = m.args[2 * dm];
                        let (gi, weight) = if let Some(sv) = eval_const_node(&m.tape, s_node) {
                            if !(sv > 0.0) || !sv.is_finite() {
                                return None;
                            }
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                "const:1".to_owned(),
                                GroupPrec::Const { tau: 1.0 },
                            )?;
                            builders[gi].const_alpha +=
                                f64::midpoint(rf * sv.ln(), *log_det_q0) - rf * HALF_LN_2PI;
                            (gi, sv)
                        } else {
                            let (s_key, s_expr) = ScalarExpr::from_tape_node(&m.tape, s_node);
                            let gi = get_or_insert(
                                &mut group_map,
                                &mut builders,
                                &mut budget,
                                format!("prec:{s_key}"),
                                GroupPrec::DirectPrec {
                                    expr: s_expr,
                                    rank: 0.0,
                                },
                            )?;
                            if let GroupPrec::DirectPrec { rank, .. } = &mut builders[gi].prec {
                                *rank += rf;
                            }
                            builders[gi].const_alpha += 0.5 * *log_det_q0 - rf * HALF_LN_2PI;
                            (gi, 1.0)
                        };
                        let gb = &mut builders[gi];
                        for cs in &row_coefs {
                            for &(k, _) in cs {
                                gb.register_coord_scale(k, None)?;
                            }
                        }
                        let mut row_r0: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dm);
                        for ri in r {
                            let mut r0c = 0.0;
                            let mut r0m = BTreeMap::new();
                            decompose_offset(&m.tape, ri.offset, 1.0, &mut r0c, &mut r0m)?;
                            let mut dyn_terms = Vec::with_capacity(r0m.len());
                            for (okey, (oexpr, c)) in r0m {
                                if c != 0.0 {
                                    let u_idx = gb.intern_offset(okey, oexpr)?;
                                    dyn_terms.push((u_idx, c));
                                }
                            }
                            row_r0.push(gb.shift_r0_terms(r0c, &dyn_terms));
                        }
                        for i in 0..dm {
                            for j in 0..dm {
                                let qij = q0[i * dm + j];
                                if qij == 0.0 {
                                    continue;
                                }
                                let wq = weight * qij;
                                for &(k, ck) in &row_coefs[i] {
                                    for &(l, cl) in &row_coefs[j] {
                                        gb.add_gram(k, l, wq * ck * cl, &mut budget)?;
                                    }
                                    for &(u_idx, cu) in &row_r0[j] {
                                        gb.add_lin(u_idx, k, -wq * ck * cu, &mut budget)?;
                                    }
                                }
                                for &(u1, c1) in &row_r0[i] {
                                    for &(u2, c2) in &row_r0[j] {
                                        gb.q_rows[u1][u2] += wq * c1 * c2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if builders.is_empty() {
        return None;
    }
    let mut groups = Vec::with_capacity(builders.len());
    for gb in builders {
        groups.push(gb.finish(&mut budget)?);
    }
    Some(HoistedForm { dim: d, groups })
}

// ---------------------------------------------------------------------------------------
// Symmetric eigendecomposition (faer Par::Seq when enabled, pure-Rust Householder+QL else)
// ---------------------------------------------------------------------------------------

/// Compute `A = Q diag(lam) Q^T` for symmetric `d x d` row-major `a`.
/// Returns `(lam, q_row_major)` where column `k` of `Q` (`q[i * d + k]`) is the eigenvector
/// for `lam[k]`.
fn symmetric_evd(a: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if d == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    if d == 1 {
        return Some((vec![a[0]], vec![1.0]));
    }
    #[cfg(feature = "faer")]
    {
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
        use faer::{Mat, MatRef, Par, Spec};

        // `a` is symmetric, so column-major view of row-major slice equals `a`.
        let a_ref = MatRef::from_column_major_slice(a, d, d);
        let mut u = Mat::<f64>::zeros(d, d);
        let mut s = Diag::<f64>::zeros(d);
        let req =
            self_adjoint_evd_scratch::<f64>(d, ComputeEigenvectors::Yes, Par::Seq, Spec::default());
        let mut mem = MemBuffer::new(req);
        self_adjoint_evd(
            a_ref,
            s.as_mut(),
            Some(u.as_mut()),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .ok()?;
        let lam: Vec<f64> = (0..d).map(|k| s[k]).collect();
        let mut q = vec![0.0; d * d];
        for i in 0..d {
            for k in 0..d {
                q[i * d + k] = u[(i, k)];
            }
        }
        Some((lam, q))
    }
    #[cfg(not(feature = "faer"))]
    {
        symmetric_evd_householder_ql(a, d)
    }
}

/// Pure-Rust `O(d^3)` Householder tridiagonalization (`tred2`) + implicit QL with Wilkinson
/// shift (`tql2`). Zero `unsafe`, WASM-clean, deterministic.
#[cfg(not(feature = "faer"))]
#[allow(clippy::too_many_lines)]
fn symmetric_evd_householder_ql(a: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut z = a.to_vec();
    let mut diag = vec![0.0; d];
    let mut sub = vec![0.0; d];

    // Step 1: Householder reduction to symmetric tridiagonal form (`tred2`).
    for i in (1..d).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * d + k].abs();
            }
            if scale == 0.0 {
                sub[i] = z[i * d + l];
            } else {
                for k in 0..=l {
                    z[i * d + k] /= scale;
                    h += z[i * d + k] * z[i * d + k];
                }
                let f = z[i * d + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                sub[i] = scale * g;
                h -= f * g;
                z[i * d + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[j * d + i] = z[i * d + j] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[j * d + k] * z[i * d + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * d + j] * z[i * d + k];
                    }
                    sub[j] = g_acc / h;
                    f_acc += sub[j] * z[i * d + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f = z[i * d + j];
                    let g = sub[j] - hh * f;
                    sub[j] = g;
                    for k in 0..=j {
                        z[j * d + k] -= f * sub[k] + g * z[i * d + k];
                    }
                }
            }
        } else {
            sub[i] = z[i * d + l];
        }
        diag[i] = h;
    }
    diag[0] = 0.0;
    sub[0] = 0.0;
    // Accumulate orthogonal Householder reflectors into `z`.
    for i in 0..d {
        if diag[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += z[i * d + k] * z[k * d + j];
                }
                for k in 0..i {
                    z[k * d + j] -= g * z[k * d + i];
                }
            }
        }
        diag[i] = z[i * d + i];
        z[i * d + i] = 1.0;
        for j in 0..i {
            z[j * d + i] = 0.0;
            z[i * d + j] = 0.0;
        }
    }

    // Step 2: Implicit QL with Wilkinson shift (`tql2`).
    for i in 1..d {
        sub[i - 1] = sub[i];
    }
    sub[d - 1] = 0.0;

    for l in 0..d {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < d {
                let dd = diag[m].abs() + diag[m + 1].abs();
                if sub[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return None;
            }
            let mut g = (diag[l + 1] - diag[l]) / (2.0 * sub[l]);
            let r = g.hypot(1.0);
            g = diag[m] - diag[l] + sub[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            for i in (l..m).rev() {
                let f = s * sub[i];
                let b = c * sub[i];
                let r = f.hypot(g);
                sub[i + 1] = r;
                if r == 0.0 {
                    diag[i + 1] -= p;
                    sub[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diag[i + 1] - p;
                let r2 = (diag[i] - g) * s + 2.0 * c * b;
                p = s * r2;
                diag[i + 1] = g + p;
                g = c * r2 - b;
                for k in 0..d {
                    let fk = z[k * d + i + 1];
                    z[k * d + i + 1] = s * z[k * d + i] + c * fk;
                    z[k * d + i] = c * z[k * d + i] - s * fk;
                }
            }
            diag[l] -= p;
            sub[l] = g;
            sub[m] = 0.0;
        }
    }
    Some((diag, z))
}

// ---------------------------------------------------------------------------------------
// Fast Path A: Spectral 2-Group (`P = tau_y G + tau_w M_0`, `M_0` SPD)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SpectralTwoGroup {
    dim: usize,
    /// Data group (`G`, `tau_y`) header.
    data_hdr: GroupHeader,
    /// Prior group (`M_0`, `tau_w`) header.
    prior_hdr: GroupHeader,
    /// Generalized eigenvalues `lam_k >= 0` (`V^T G V = diag(lam)`, `V^T M_0 V = I`).
    lam: Vec<f64>,
    /// `V` (`d x d`, row-major): `P^{-1} = V diag(1 / (tau_y lam_k + tau_w)) V^T`.
    v_mat: Vec<f64>,
    /// `ln det(M_0)` (`0.0` when `M_0 = I`).
    log_det_m0: f64,
    /// Pre-rotated linear basis `V^T B_{data, t}` for each `t in 0..data_hdr.n_u()`, shape `n_u x d`.
    bt_data: Vec<f64>,
    /// Pre-rotated linear basis `V^T B_{prior, t}` for each `t in 0..prior_hdr.n_u()`, shape `n_u x d`.
    bt_prior: Vec<f64>,
    /// True if `bt_prior` is identically zero and `data_hdr.n_u() == 1` (the `b = tau_y b_0` hot case).
    pure_scaled_data_rhs: bool,
}

fn is_diagonal_spd(mat: &[f64], d: usize) -> Option<(bool, Vec<f64>)> {
    let mut is_identity = true;
    let mut diag = Vec::with_capacity(d);
    for i in 0..d {
        let di = mat[i * d + i];
        if !(di > 0.0) || !di.is_finite() {
            return None;
        }
        #[allow(clippy::float_cmp)]
        if di != 1.0 {
            is_identity = false;
        }
        diag.push(di);
        for j in 0..d {
            if i != j && mat[i * d + j] != 0.0 {
                return None;
            }
        }
    }
    Some((is_identity, diag))
}

/// Compute `||V^T M V - diag(target_diag)||_F`, returning `None` if any intermediate is nonfinite.
fn congruent_diag_residual_frob(
    m: &[f64],
    v: &[f64],
    d: usize,
    target_diag: &[f64],
) -> Option<f64> {
    // T = M * V (row-major d x d), inner loop contiguous over k.
    let mut mv = vec![0.0; d * d];
    for i in 0..d {
        let mv_row = &mut mv[i * d..(i + 1) * d];
        for j in 0..d {
            let mij = m[i * d + j];
            if mij == 0.0 {
                continue;
            }
            let v_row = &v[j * d..(j + 1) * d];
            for k in 0..d {
                mv_row[k] += mij * v_row[k];
            }
        }
    }
    // R = V^T * (M * V) (row-major d x d), inner loop contiguous over b.
    let mut r = vec![0.0; d * d];
    for i in 0..d {
        let v_row = &v[i * d..(i + 1) * d];
        let mv_row = &mv[i * d..(i + 1) * d];
        for a in 0..d {
            let via = v_row[a];
            if via == 0.0 {
                continue;
            }
            let r_row = &mut r[a * d..(a + 1) * d];
            for b in 0..d {
                r_row[b] += via * mv_row[b];
            }
        }
    }
    let mut err_sq = 0.0_f64;
    for a in 0..d {
        for b in 0..d {
            let val = r[a * d + b];
            if !val.is_finite() {
                return None;
            }
            let expected = if a == b { target_diag[a] } else { 0.0 };
            let diff = val - expected;
            err_sq += diff * diff;
        }
    }
    err_sq.is_finite().then(|| err_sq.sqrt())
}

#[allow(clippy::too_many_lines)]
fn try_build_spectral(form: &HoistedForm) -> Option<SpectralTwoGroup> {
    if form.groups.len() != 2 {
        return None;
    }
    let d = form.dim;
    let gram0 = form.groups[0].mat.to_dense(d);
    let gram1 = form.groups[1].mat.to_dense(d);
    // Choose candidate `(data_idx, prior_idx)` orderings: prefer identity `M_0`, then diagonal
    // SPD `M_0`, then whichever dense group is well-conditioned SPD (trying both orders so a
    // rank-deficient data Gram with tiny roundoff pivots never shadows a well-conditioned `M_0`).
    let d0 = is_diagonal_spd(&gram0, d);
    let d1 = is_diagonal_spd(&gram1, d);
    let prior_is_zero = matches!(
        (&d0, &d1),
        (Some((true, _)), Some((false, _)) | None) | (Some(_), None)
    );
    let candidates: [(usize, usize); 2] = if prior_is_zero {
        [(1, 0), (0, 1)]
    } else {
        [(0, 1), (1, 0)]
    };
    for (data_idx, prior_idx) in candidates {
        if let Some(sp) = try_build_spectral_ordered(form, &gram0, &gram1, data_idx, prior_idx) {
            return Some(sp);
        }
    }
    None
}

#[allow(clippy::too_many_lines)]
fn try_build_spectral_ordered(
    form: &HoistedForm,
    gram0: &[f64],
    gram1: &[f64],
    data_idx: usize,
    prior_idx: usize,
) -> Option<SpectralTwoGroup> {
    let d = form.dim;
    let g_data = &form.groups[data_idx];
    let g_prior = &form.groups[prior_idx];
    let (gram_data, gram_prior) = if data_idx == 0 {
        (gram0, gram1)
    } else {
        (gram1, gram0)
    };

    let (lam, v_mat, log_det_m0) = if let Some((is_id, diag_m0)) = is_diagonal_spd(gram_prior, d) {
        if is_id {
            let (lam, q) = symmetric_evd(gram_data, d)?;
            (lam, q, 0.0)
        } else {
            let inv_sqrt: Vec<f64> = diag_m0.iter().map(|&m| 1.0 / m.sqrt()).collect();
            let mut g_tilde = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    g_tilde[i * d + j] = inv_sqrt[i] * gram_data[i * d + j] * inv_sqrt[j];
                }
            }
            let (lam, u) = symmetric_evd(&g_tilde, d)?;
            let mut v = vec![0.0; d * d];
            for i in 0..d {
                for k in 0..d {
                    v[i * d + k] = inv_sqrt[i] * u[i * d + k];
                }
            }
            let ld: f64 = diag_m0.iter().map(|&m| m.ln()).sum();
            (lam, v, ld)
        }
    } else {
        let mut l0 = gram_prior.to_vec();
        linalg::cholesky_f64(&mut l0, d).ok()?;
        let ld = linalg::chol_log_det(&l0, d);
        // Form G_tilde = L0^{-1} G L0^{-T} via two triangular solves.
        let mut tmp = vec![0.0; d * d];
        let mut col = vec![0.0; d];
        for j in 0..d {
            for i in 0..d {
                col[i] = gram_data[i * d + j];
            }
            linalg::solve_lower(&l0, d, &mut col);
            for i in 0..d {
                tmp[i * d + j] = col[i];
            }
        }
        let mut g_tilde = vec![0.0; d * d];
        for i in 0..d {
            col.copy_from_slice(&tmp[i * d..(i + 1) * d]);
            linalg::solve_lower(&l0, d, &mut col);
            for j in 0..d {
                g_tilde[i * d + j] = col[j];
            }
        }
        // Symmetrize floating-point roundoff.
        for i in 0..d {
            for j in 0..i {
                let avg = f64::midpoint(g_tilde[i * d + j], g_tilde[j * d + i]);
                g_tilde[i * d + j] = avg;
                g_tilde[j * d + i] = avg;
            }
        }
        let (lam, u) = symmetric_evd(&g_tilde, d)?;
        let mut v = vec![0.0; d * d];
        for k in 0..d {
            for i in 0..d {
                col[i] = u[i * d + k];
            }
            linalg::solve_upper_t(&l0, d, &mut col);
            for i in 0..d {
                v[i * d + k] = col[i];
            }
        }
        (lam, v, ld)
    };

    if !log_det_m0.is_finite() || !v_mat.iter().all(|x| x.is_finite()) {
        return None;
    }

    // Validate PSD eigenvalues (clamp tiny negative roundoff relative to `lam_max`, never `.max(1.0)`).
    let lam_max = lam.iter().copied().fold(0.0_f64, f64::max);
    if !lam_max.is_finite() {
        return None;
    }
    let mut lam_clean = Vec::with_capacity(d);
    for &lk in &lam {
        if !lk.is_finite() {
            return None;
        }
        let neg_tol = if lam_max == 0.0 {
            0.0
        } else {
            -1e-10 * lam_max
        };
        if lk < neg_tol {
            return None;
        }
        lam_clean.push(lk.max(0.0));
    }

    // Independently validate BOTH generalized eigenvector identities:
    //   1) `||V^T M_0 V - I||_F <= 1e-8 * sqrt(d)`
    //   2) `||V^T G V - diag(lam)||_F <= 1e-8 * ||diag(lam)||_F` (exact zero if G == 0)
    #[allow(clippy::cast_precision_loss)]
    let eye_frob = (d as f64).sqrt();
    let ones = vec![1.0; d];
    let err_m0 = congruent_diag_residual_frob(gram_prior, &v_mat, d, &ones)?;
    if err_m0 > 1e-8 * eye_frob {
        return None;
    }

    let g_is_zero = gram_data.iter().all(|&x| x == 0.0);
    let lam_frob = lam_clean.iter().map(|&l| l * l).sum::<f64>().sqrt();
    if !lam_frob.is_finite() || (!g_is_zero && lam_frob == 0.0) {
        return None;
    }
    let err_g = congruent_diag_residual_frob(gram_data, &v_mat, d, &lam_clean)?;
    if err_g > 1e-8 * lam_frob {
        return None;
    }

    // Pre-rotate linear basis vectors: bt[t * d + k] = sum_i V[i, k] * B[t * d + i].
    let rotate_basis = |lin_basis: &[f64], n_u: usize| -> Vec<f64> {
        let mut out = vec![0.0; n_u * d];
        if lin_basis.is_empty() {
            return out;
        }
        for t in 0..n_u {
            let src_row = &lin_basis[t * d..(t + 1) * d];
            let dst_row = &mut out[t * d..(t + 1) * d];
            for i in 0..d {
                let bi = src_row[i];
                if bi == 0.0 {
                    continue;
                }
                let vrow = &v_mat[i * d..(i + 1) * d];
                for k in 0..d {
                    dst_row[k] += bi * vrow[k];
                }
            }
        }
        out
    };

    let bt_data = rotate_basis(&g_data.lin_basis, g_data.header.n_u());
    let bt_prior = rotate_basis(&g_prior.lin_basis, g_prior.header.n_u());
    let pure_scaled_data_rhs =
        g_data.header.n_u() == 1 && g_prior.header.n_u() == 1 && bt_prior.iter().all(|&x| x == 0.0);

    Some(SpectralTwoGroup {
        dim: d,
        data_hdr: g_data.header.clone(),
        prior_hdr: g_prior.header.clone(),
        lam: lam_clean,
        v_mat,
        log_det_m0,
        bt_data,
        bt_prior,
        pure_scaled_data_rhs,
    })
}

impl SpectralTwoGroup {
    fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let d = self.dim;
        let (tau_y, ln_y) = match self.data_hdr.prec.eval(src)? {
            GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
            GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
        };
        let (tau_w, ln_w) = match self.prior_hdr.prec.eval(src)? {
            GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
            GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
        };
        let u_y = self.data_hdr.eval_u(src)?;
        let u_w = self.prior_hdr.eval_u(src)?;
        let Some(rest_y) = self.data_hdr.eval_rest_checked(&tau_y, &u_y) else {
            return Ok(FastEval::Fallback);
        };
        let Some(rest_w) = self.prior_hdr.eval_rest_checked(&tau_w, &u_w) else {
            return Ok(FastEval::Fallback);
        };

        let c = ln_y + T::cst(self.data_hdr.const_alpha) - (tau_y.clone() * rest_y).scale(0.5)
            + ln_w
            + T::cst(self.prior_hdr.const_alpha)
            - (tau_w.clone() * rest_w).scale(0.5);
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let mut quad = T::cst(0.0);
        let mut log_det = T::cst(self.log_det_m0);

        if self.pure_scaled_data_rhs {
            for k in 0..d {
                let dk = tau_y.scale(self.lam[k]) + tau_w.clone();
                if !(dk.lower() > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {}",
                        dk.value()
                    )));
                }
                if !dk.value().is_finite() {
                    return Ok(FastEval::Fallback);
                }
                // Scale `bk / sqrt(dk)` before squaring so `bk ~ 1e156, dk ~ 1e300` never overflows.
                let s = (tau_y.clone() / dk.sqrt()).scale(self.bt_data[k]);
                quad = quad + s.sq();
                log_det = log_det + dk.ln();
            }
        } else {
            let coef_y: Vec<T> = u_y.iter().map(|ut| tau_y.clone() * ut.clone()).collect();
            let coef_w: Vec<T> = u_w.iter().map(|ut| tau_w.clone() * ut.clone()).collect();
            for k in 0..d {
                let dk = tau_y.scale(self.lam[k]) + tau_w.clone();
                if !(dk.lower() > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {}",
                        dk.value()
                    )));
                }
                if !dk.value().is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let mut bk = T::cst(0.0);
                for (t, cy) in coef_y.iter().enumerate() {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        bk = bk + cy.scale(v);
                    }
                }
                for (t, cw) in coef_w.iter().enumerate() {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        bk = bk + cw.scale(v);
                    }
                }
                let s = bk / dk.sqrt();
                quad = quad + s.sq();
                log_det = log_det + dk.ln();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        let out = c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5);
        if !out.value().is_finite() {
            return Ok(FastEval::Fallback);
        }
        Ok(FastEval::Ok(out))
    }

    fn eval_val_grad(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let d = self.dim;
        let (tau_y, ln_y, raw_y) = match self.data_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
            }
        };
        let (tau_w, ln_w, raw_w) = match self.prior_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
            }
        };
        let mut u_y_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut u_w_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let ny = self.data_hdr.eval_u_f64_buf(src, &mut u_y_buf)?;
        let nw = self.prior_hdr.eval_u_f64_buf(src, &mut u_w_buf)?;
        let mut qu_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut qu_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let Some(rest_y) =
            self.data_hdr
                .eval_rest_and_qu_checked_f64_buf(tau_y, &u_y_buf[..ny], &mut qu_y)
        else {
            return Ok(FastEval::Fallback);
        };
        let Some(rest_w) =
            self.prior_hdr
                .eval_rest_and_qu_checked_f64_buf(tau_w, &u_w_buf[..nw], &mut qu_w)
        else {
            return Ok(FastEval::Fallback);
        };

        let c = ln_y + self.data_hdr.const_alpha - (tau_y * rest_y) * 0.5
            + ln_w
            + self.prior_hdr.const_alpha
            - (tau_w * rest_w) * 0.5;
        if !c.is_finite() {
            return Ok(FastEval::Ok((c, FastSlotGrads::new())));
        }

        let mut quad = 0.0;
        let mut log_det = self.log_det_m0;
        let mut d_tau_y = -0.5 * rest_y;
        let mut d_tau_w = -0.5 * rest_w;
        let mut d_u_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut d_u_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        for t in 1..ny {
            d_u_y[t] -= tau_y * qu_y[t];
        }
        for t in 1..nw {
            d_u_w[t] -= tau_w * qu_w[t];
        }

        if self.pure_scaled_data_rhs {
            let mut d_ty_quad = 0.0;
            let mut d_ty_p = 0.0;
            let mut d_tw_p = 0.0;
            for k in 0..d {
                let lk = self.lam[k];
                let dk = tau_y * lk + tau_w;
                if !(dk > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {dk}"
                    )));
                }
                if !dk.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let b0k = self.bt_data[k];
                let sqrt_d = dk.sqrt();
                let s = (tau_y / sqrt_d) * b0k;
                quad += s * s;
                log_det += dk.ln();
                let inv_d = 1.0 / dk;
                let bk_div_d = (tau_y / dk) * b0k;
                let term = bk_div_d * bk_div_d + inv_d;
                d_ty_quad += bk_div_d * b0k;
                d_ty_p += lk * term;
                d_tw_p += term;
            }
            d_tau_y += d_ty_quad - 0.5 * d_ty_p;
            d_tau_w -= 0.5 * d_tw_p;
        } else {
            let mut coef_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut coef_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..ny {
                coef_y[t] = tau_y * u_y_buf[t];
            }
            for t in 0..nw {
                coef_w[t] = tau_w * u_w_buf[t];
            }
            let mut d_cy = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut d_cw = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut d_ty_p = 0.0;
            let mut d_tw_p = 0.0;
            for k in 0..d {
                let lk = self.lam[k];
                let dk = tau_y * lk + tau_w;
                if !(dk > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {dk}"
                    )));
                }
                if !dk.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let mut bk = 0.0;
                for t in 0..ny {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        bk += coef_y[t] * v;
                    }
                }
                for t in 0..nw {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        bk += coef_w[t] * v;
                    }
                }
                let sqrt_d = dk.sqrt();
                let s = bk / sqrt_d;
                quad += s * s;
                log_det += dk.ln();
                let inv_d = 1.0 / dk;
                let bk_div_d = bk / dk;
                let term = bk_div_d * bk_div_d + inv_d;
                d_ty_p += lk * term;
                d_tw_p += term;
                for t in 0..ny {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        d_cy[t] += bk_div_d * v;
                    }
                }
                for t in 0..nw {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        d_cw[t] += bk_div_d * v;
                    }
                }
            }
            d_tau_y -= 0.5 * d_ty_p;
            d_tau_w -= 0.5 * d_tw_p;
            for t in 0..ny {
                d_tau_y += u_y_buf[t] * d_cy[t];
                if t >= 1 {
                    d_u_y[t] += tau_y * d_cy[t];
                }
            }
            for t in 0..nw {
                d_tau_w += u_w_buf[t] * d_cw[t];
                if t >= 1 {
                    d_u_w[t] += tau_w * d_cw[t];
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;
        if !value.is_finite()
            || !d_tau_y.is_finite()
            || !d_tau_w.is_finite()
            || !d_u_y[1..ny].iter().all(|v| v.is_finite())
            || !d_u_w[1..nw].iter().all(|v| v.is_finite())
        {
            return Ok(FastEval::Fallback);
        }

        let mut grads = FastSlotGrads::new();
        self.data_hdr
            .prec
            .backprop_tau(src, raw_y, tau_y, d_tau_y, &mut grads)?;
        self.prior_hdr
            .prec
            .backprop_tau(src, raw_w, tau_w, d_tau_w, &mut grads)?;
        for (idx, expr) in self.data_hdr.offsets.iter().enumerate() {
            expr.reverse_accum(src, d_u_y[1 + idx], &mut grads)?;
        }
        for (idx, expr) in self.prior_hdr.offsets.iter().enumerate() {
            expr.reverse_accum(src, d_u_w[1 + idx], &mut grads)?;
        }
        Ok(FastEval::Ok((value, grads)))
    }

    /// Exact `O(d^2)` spectral back-sampling with zero Cholesky:
    /// `w = V * (b_tilde / d_k + z / sqrt(d_k))`.
    fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        let d = self.dim;
        let tau_y = match self.data_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, .. } => tau,
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid or non-finite data scale in spectral conditional sample".into(),
                ));
            }
        };
        let tau_w = match self.prior_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, .. } => tau,
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid or non-finite prior scale in spectral conditional sample".into(),
                ));
            }
        };
        // Pre-validate every spectral eigenvalue BEFORE consuming any RNG.
        for &lam_k in &self.lam {
            let dk = tau_y * lam_k + tau_w;
            if !(dk > 0.0) || !dk.is_finite() {
                return Ok(FastEval::Fallback);
            }
        }
        let mut u_y_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut u_w_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let ny = self.data_hdr.eval_u_f64_buf(src, &mut u_y_buf)?;
        let nw = self.prior_hdr.eval_u_f64_buf(src, &mut u_w_buf)?;

        let mut y_spec = vec![0.0; d];
        if self.pure_scaled_data_rhs {
            for k in 0..d {
                let dk = tau_y * self.lam[k] + tau_w;
                let bk = tau_y * self.bt_data[k];
                let z = rng.normal_f64();
                y_spec[k] = bk / dk + z / dk.sqrt();
            }
        } else {
            let mut coef_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut coef_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..ny {
                coef_y[t] = tau_y * u_y_buf[t];
            }
            for t in 0..nw {
                coef_w[t] = tau_w * u_w_buf[t];
            }
            for k in 0..d {
                let dk = tau_y * self.lam[k] + tau_w;
                let mut bk = 0.0;
                for t in 0..ny {
                    bk += coef_y[t] * self.bt_data[t * d + k];
                }
                for t in 0..nw {
                    bk += coef_w[t] * self.bt_prior[t * d + k];
                }
                let z = rng.normal_f64();
                y_spec[k] = bk / dk + z / dk.sqrt();
            }
        }

        let mut w = vec![0.0; d];
        for i in 0..d {
            let vrow = &self.v_mat[i * d..(i + 1) * d];
            let mut s = 0.0;
            for k in 0..d {
                s += vrow[k] * y_spec[k];
            }
            w[i] = s;
        }
        Ok(FastEval::Ok(w))
    }
}

// ---------------------------------------------------------------------------------------
// Fast Path B: Pre-Hoisted Block-Arrowhead Schur (`J` blocks `b_j <= 8` + `H <= 16` hubs)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct FlatBlockGroup {
    group_idx: usize,
    g_bb_off: usize,
    c_bh_off: usize,
    b_lin_off: usize,
    has_g: bool,
    has_c: bool,
    has_b: bool,
}

#[derive(Clone, Copy, Debug)]
struct FlatBlock {
    coord_off: usize,
    b_dim: usize,
    bg_start: usize,
    bg_end: usize,
}

#[derive(Clone, Debug)]
struct ArrowheadHubGroup {
    group_idx: usize,
    /// `H x H` row-major block `G_{g, H}`.
    g_hh: Vec<f64>,
    /// `(1 + m_g) x H` row-major linear basis `B_{g, H}` (empty if identically zero).
    b_lin: Vec<f64>,
}

#[derive(Clone, Debug)]
struct BlockArrowhead {
    dim: usize,
    headers: Vec<GroupHeader>,
    blocks: Vec<FlatBlock>,
    bg_entries: Vec<FlatBlockGroup>,
    block_coords_flat: Vec<usize>,
    g_bb_flat: Vec<f64>,
    c_bh_flat: Vec<f64>,
    b_lin_flat: Vec<f64>,
    /// Original eliminated-coordinate indices belonging to the hub (`H <= 16`).
    hub_coords: Vec<usize>,
    hub_groups: Vec<ArrowheadHubGroup>,
    /// True when every leaf block has `b_dim == 2` and `hub_coords.len() == 2`
    /// (register-unrolled varying-intercept+slope hot path).
    all_b2_h2: bool,
}

fn find_components_excluding(adj: &[Vec<usize>], excluded: &[bool]) -> Vec<Vec<usize>> {
    let d = adj.len();
    let mut visited = excluded.to_vec();
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for i in 0..d {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        stack.push(i);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

#[allow(clippy::too_many_lines)]
fn try_build_block_arrowhead(form: &HoistedForm) -> Option<BlockArrowhead> {
    let d = form.dim;
    if d < 2 {
        return None;
    }
    // Build undirected adjacency graph of combined sparsity pattern in O(nnz) across all groups.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    let mut coord_groups: Vec<Vec<usize>> = vec![Vec::new(); d];
    for (gi, g) in form.groups.iter().enumerate() {
        match &g.mat {
            GroupMat::Diagonal(diag) => {
                for &(i, _) in diag {
                    coord_groups[i].push(gi);
                }
            }
            GroupMat::Sparse { diag, lower } => {
                for &(i, _) in diag {
                    coord_groups[i].push(gi);
                }
                for &(i, j, _) in lower {
                    adj[i].push(j);
                    adj[j].push(i);
                    coord_groups[i].push(gi);
                    coord_groups[j].push(gi);
                }
            }
            GroupMat::Dense(gram) => {
                for i in 0..d {
                    let mut touched = gram[i * d + i] != 0.0;
                    for j in 0..i {
                        if gram[i * d + j] != 0.0 || gram[j * d + i] != 0.0 {
                            adj[i].push(j);
                            adj[j].push(i);
                            touched = true;
                            coord_groups[j].push(gi);
                        }
                    }
                    if touched {
                        coord_groups[i].push(gi);
                    }
                }
            }
        }
        if !g.lin_basis.is_empty() {
            let n_u = g.header.n_u();
            for k in 0..d {
                if (0..n_u).any(|t| g.lin_basis[t * d + k] != 0.0) {
                    coord_groups[k].push(gi);
                }
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    for gs in &mut coord_groups {
        gs.sort_unstable();
        gs.dedup();
    }

    let mut is_hub = vec![false; d];
    let mut hub_coords = Vec::new();
    for i in 0..d {
        if adj[i].len() > MAX_ARROWHEAD_BLOCK {
            is_hub[i] = true;
            hub_coords.push(i);
        }
    }
    if hub_coords.len() > MAX_ARROWHEAD_HUB {
        return None;
    }

    // Greedily peel remaining hub vertices (degree >= 3 in a large component) for small-J models.
    loop {
        let comps = find_components_excluding(&adj, &is_hub);
        let Some(big) = comps.iter().find(|c| c.len() > MAX_ARROWHEAD_BLOCK) else {
            break;
        };
        if hub_coords.len() >= MAX_ARROWHEAD_HUB {
            return None;
        }
        // Pick the vertex in `big` with maximum degree within `big`.
        let mut best_v = None;
        let mut best_deg = 2usize; // must have degree >= 3 to be a hub
        for &u in big {
            let deg = adj[u].iter().filter(|&&v| !is_hub[v]).count();
            if deg > best_deg {
                best_deg = deg;
                best_v = Some(u);
            }
        }
        let v = best_v?;
        is_hub[v] = true;
        hub_coords.push(v);
    }

    hub_coords.sort_unstable();
    let h_dim = hub_coords.len();
    // Ensure hubs are genuinely a minority of coordinates (so dense bipartite graphs like pilots
    // go to Fast Path C Multi-Group rather than peeling half the graph into a hub).
    if h_dim > 0 && h_dim * 3 > d {
        return None;
    }
    let comps = find_components_excluding(&adj, &is_hub);
    if comps.len() < 2 {
        return None;
    }
    if comps.iter().any(|c| c.len() > MAX_ARROWHEAD_BLOCK) {
        return None;
    }

    let headers: Vec<GroupHeader> = form.groups.iter().map(|g| g.header.clone()).collect();
    let mut blocks = Vec::with_capacity(comps.len());
    let mut bg_entries = Vec::new();
    let mut block_coords_flat = Vec::with_capacity(d);
    let mut g_bb_flat = Vec::new();
    let mut c_bh_flat = Vec::new();
    let mut b_lin_flat = Vec::new();
    let mut cand_groups: Vec<usize> = Vec::new();

    for comp in comps {
        let b_dim = comp.len();
        let coord_off = block_coords_flat.len();
        block_coords_flat.extend_from_slice(&comp);
        let bg_start = bg_entries.len();
        cand_groups.clear();
        for &c in &comp {
            cand_groups.extend_from_slice(&coord_groups[c]);
        }
        cand_groups.sort_unstable();
        cand_groups.dedup();
        for &gi in &cand_groups {
            let g = &form.groups[gi];
            let n_u = g.header.n_u();
            let mut has_g = false;
            for r in 0..b_dim {
                let cr = comp[r];
                for c in 0..b_dim {
                    if g.mat.get(d, cr, comp[c]) != 0.0 {
                        has_g = true;
                        break;
                    }
                }
                if has_g {
                    break;
                }
            }
            let mut has_c = false;
            if h_dim > 0 {
                for r in 0..b_dim {
                    let cr = comp[r];
                    for h in 0..h_dim {
                        if g.mat.get(d, cr, hub_coords[h]) != 0.0 {
                            has_c = true;
                            break;
                        }
                    }
                    if has_c {
                        break;
                    }
                }
            }
            let mut has_b = false;
            if !g.lin_basis.is_empty() {
                for t in 0..n_u {
                    for r in 0..b_dim {
                        if g.lin_get(d, t, comp[r]) != 0.0 {
                            has_b = true;
                            break;
                        }
                    }
                    if has_b {
                        break;
                    }
                }
            }
            if has_g || has_c || has_b {
                let g_bb_off = g_bb_flat.len();
                if has_g {
                    for r in 0..b_dim {
                        let cr = comp[r];
                        for c in 0..b_dim {
                            g_bb_flat.push(g.mat.get(d, cr, comp[c]));
                        }
                    }
                }
                let c_bh_off = c_bh_flat.len();
                if has_c {
                    for r in 0..b_dim {
                        let cr = comp[r];
                        for h in 0..h_dim {
                            c_bh_flat.push(g.mat.get(d, cr, hub_coords[h]));
                        }
                    }
                }
                let b_lin_off = b_lin_flat.len();
                if has_b {
                    for t in 0..n_u {
                        for r in 0..b_dim {
                            b_lin_flat.push(g.lin_get(d, t, comp[r]));
                        }
                    }
                }
                bg_entries.push(FlatBlockGroup {
                    group_idx: gi,
                    g_bb_off,
                    c_bh_off,
                    b_lin_off,
                    has_g,
                    has_c,
                    has_b,
                });
            }
        }
        let bg_end = bg_entries.len();
        blocks.push(FlatBlock {
            coord_off,
            b_dim,
            bg_start,
            bg_end,
        });
    }

    let mut hub_groups = Vec::new();
    if h_dim > 0 {
        cand_groups.clear();
        for &hc in &hub_coords {
            cand_groups.extend_from_slice(&coord_groups[hc]);
        }
        cand_groups.sort_unstable();
        cand_groups.dedup();
        for &gi in &cand_groups {
            let g = &form.groups[gi];
            let n_u = g.header.n_u();
            let mut g_hh = vec![0.0; h_dim * h_dim];
            let mut has_g = false;
            for r in 0..h_dim {
                let cr = hub_coords[r];
                for c in 0..h_dim {
                    let v = g.mat.get(d, cr, hub_coords[c]);
                    if v != 0.0 {
                        g_hh[r * h_dim + c] = v;
                        has_g = true;
                    }
                }
            }
            let mut b_lin = Vec::new();
            let mut has_b = false;
            if !g.lin_basis.is_empty() {
                b_lin.resize(n_u * h_dim, 0.0);
                for t in 0..n_u {
                    for r in 0..h_dim {
                        let v = g.lin_get(d, t, hub_coords[r]);
                        if v != 0.0 {
                            b_lin[t * h_dim + r] = v;
                            has_b = true;
                        }
                    }
                }
                if !has_b {
                    b_lin.clear();
                }
            }
            if has_g || has_b {
                hub_groups.push(ArrowheadHubGroup {
                    group_idx: gi,
                    g_hh,
                    b_lin,
                });
            }
        }
    }

    let flat_bytes = (g_bb_flat.len() + c_bh_flat.len() + b_lin_flat.len()) * size_of::<f64>();
    if flat_bytes > MAX_FAST_PATH_BYTES {
        return None;
    }

    let all_b2_h2 = h_dim == 2 && blocks.iter().all(|b| b.b_dim == 2);
    Some(BlockArrowhead {
        dim: d,
        headers,
        blocks,
        bg_entries,
        block_coords_flat,
        g_bb_flat,
        c_bh_flat,
        b_lin_flat,
        hub_coords,
        hub_groups,
        all_b2_h2,
    })
}

/// Tiny inline lower Cholesky (`n <= 16`) on a caller-provided buffer (zero heap alloc).
#[inline]
fn small_cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    if n == 1 {
        let d0 = a[0];
        if !(d0 > 0.0) || !d0.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 0 = {d0}"
            )));
        }
        a[0] = d0.sqrt();
        return Ok(());
    }
    if n == 2 {
        let d0 = a[0];
        if !(d0 > 0.0) || !d0.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 0 = {d0}"
            )));
        }
        let l00 = d0.sqrt();
        let l10 = a[2] / l00;
        let d1 = a[3] - l10 * l10;
        if !(d1 > 0.0) || !d1.is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "block pivot 1 = {d1}"
            )));
        }
        a[0] = l00;
        a[1] = 0.0;
        a[2] = l10;
        a[3] = d1.sqrt();
        return Ok(());
    }
    linalg::cholesky_f64(a, n)
}

/// Inline lower-triangular solve `L x = b` specialized for `n = 1, 2`.
#[inline]
fn small_solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    if n == 1 {
        b[0] /= l[0];
        return;
    }
    if n == 2 {
        let x0 = b[0] / l[0];
        b[0] = x0;
        b[1] = (b[1] - l[2] * x0) / l[3];
        return;
    }
    linalg::solve_lower(l, n, b);
}

/// Inline upper-triangular transpose solve `L^T x = b` specialized for `n = 1, 2`.
#[inline]
fn small_solve_upper_t(l: &[f64], n: usize, b: &mut [f64]) {
    if n == 1 {
        b[0] /= l[0];
        return;
    }
    if n == 2 {
        let x1 = b[1] / l[3];
        b[1] = x1;
        b[0] = (b[0] - l[2] * x1) / l[0];
        return;
    }
    linalg::solve_upper_t(l, n, b);
}

/// Tiny symmetric inverse `A^{-1} = L^{-T} L^{-1}` for `n <= 16` on caller buffers.
#[inline]
fn small_chol_inv_sym(l: &[f64], n: usize, out: &mut [f64]) {
    if n == 1 {
        let inv = 1.0 / l[0];
        out[0] = inv * inv;
        return;
    }
    if n == 2 {
        let inv00 = 1.0 / l[0];
        let inv11 = 1.0 / l[3];
        let inv10 = -l[2] * inv00 * inv11;
        out[0] = inv00 * inv00 + inv10 * inv10;
        out[1] = inv10 * inv11;
        out[2] = out[1];
        out[3] = inv11 * inv11;
        return;
    }
    let mut li = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
    for j in 0..n {
        li[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * n + k] * li[j * n + k];
            }
            li[j * n + i] = -s / l[i * n + i];
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in i..n {
                s += li[i * n + k] * li[j * n + k];
            }
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
}

/// Reusable thread-local scratch buffers for zero-allocation `BlockArrowhead` and
/// `HoistedMultiGroup` evaluations.
#[derive(Default)]
struct FastScratch {
    taus: Vec<f64>,
    raws: Vec<f64>,
    us: Vec<([f64; MAX_GROUP_OFFSETS + 1], usize)>,
    coefs: Vec<[f64; MAX_GROUP_OFFSETS + 1]>,
    d_tau: Vec<f64>,
    d_u: Vec<[f64; MAX_GROUP_OFFSETS + 1]>,
    traces: Vec<f64>,
    ba_l: Vec<f64>,
    ba_y: Vec<f64>,
    ba_u: Vec<f64>,
    ba_meta: Vec<(usize, usize, usize, bool)>,
    /// Compact per-block factor cache for the `b_dim == 2, h_dim == 2` hot path:
    /// `[l00, l10, l11, y0, y1, u00, u01, u10, u11]`.
    ba_2x2: Vec<[f64; 9]>,
    mg_p: Vec<f64>,
    mg_b: Vec<f64>,
    mg_li: Vec<f64>,
    mg_diag: Vec<f64>,
    mg_scales: Vec<f64>,
    mg_sigma: Vec<f64>,
    mg_d_s: Vec<f64>,
}

thread_local! {
    static FAST_SCRATCH: RefCell<FastScratch> = RefCell::new(FastScratch::default());
}

#[inline]
fn with_fast_scratch<R>(f: impl FnOnce(&mut FastScratch) -> R) -> R {
    FAST_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            return f(&mut sc);
        }
        let mut fallback = FastScratch::default();
        f(&mut fallback)
    })
}

impl BlockArrowhead {
    fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let k_groups = self.headers.len();
        let mut taus = Vec::with_capacity(k_groups);
        let mut coefs: Vec<Vec<T>> = Vec::with_capacity(k_groups);
        let mut c = T::cst(0.0);
        for hdr in &self.headers {
            let (tau, ln_norm) = match hdr.prec.eval(src)? {
                GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
            };
            let u = hdr.eval_u(src)?;
            let Some(rest) = hdr.eval_rest_checked(&tau, &u) else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + T::cst(hdr.const_alpha) - (tau.clone() * rest).scale(0.5);
            let cu: Vec<T> = u.iter().map(|ut| tau.clone() * ut.clone()).collect();
            taus.push(tau);
            coefs.push(cu);
        }
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let h_dim = self.hub_coords.len();
        let mut s_mat = vec![T::cst(0.0); h_dim * h_dim];
        let mut r_vec = vec![T::cst(0.0); h_dim];
        if h_dim > 0 {
            for hg in &self.hub_groups {
                let tau = &taus[hg.group_idx];
                let cu = &coefs[hg.group_idx];
                for i in 0..(h_dim * h_dim) {
                    let v = hg.g_hh[i];
                    if v != 0.0 {
                        s_mat[i] = s_mat[i].clone() + tau.scale(v);
                    }
                }
                if !hg.b_lin.is_empty() {
                    for (t, ct) in cu.iter().enumerate() {
                        for h in 0..h_dim {
                            let v = hg.b_lin[t * h_dim + h];
                            if v != 0.0 {
                                r_vec[h] = r_vec[h].clone() + ct.scale(v);
                            }
                        }
                    }
                }
            }
        }

        let mut quad = T::cst(0.0);
        let mut log_det = T::cst(0.0);

        for blk in &self.blocks {
            let b_dim = blk.b_dim;
            let bb = b_dim * b_dim;
            let bh = b_dim * h_dim;
            let mut p_j = vec![T::cst(0.0); bb];
            let mut b_j = vec![T::cst(0.0); b_dim];
            let mut c_j = vec![T::cst(0.0); bh];
            let mut has_c = false;
            for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                let tau = &taus[bg.group_idx];
                let cu = &coefs[bg.group_idx];
                if bg.has_g {
                    let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                    for i in 0..bb {
                        let v = g_bb[i];
                        if v != 0.0 {
                            p_j[i] = p_j[i].clone() + tau.scale(v);
                        }
                    }
                }
                if bg.has_c {
                    has_c = true;
                    let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                    for i in 0..bh {
                        let v = c_bh[i];
                        if v != 0.0 {
                            c_j[i] = c_j[i].clone() + tau.scale(v);
                        }
                    }
                }
                if bg.has_b {
                    let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                    for (t, ct) in cu.iter().enumerate() {
                        for r in 0..b_dim {
                            let v = b_lin[t * b_dim + r];
                            if v != 0.0 {
                                b_j[r] = b_j[r].clone() + ct.scale(v);
                            }
                        }
                    }
                }
            }
            T::cholesky(&mut p_j, b_dim)?;
            log_det = log_det + linalg::chol_log_det(&p_j, b_dim);
            linalg::solve_lower(&p_j, b_dim, &mut b_j);
            for r in 0..b_dim {
                quad = quad + b_j[r].sq();
            }
            if h_dim > 0 && has_c {
                // Solve L_j U_j = C_j column by column.
                let mut u_cols: Vec<Vec<T>> = Vec::with_capacity(h_dim);
                for h in 0..h_dim {
                    let mut col: Vec<T> = (0..b_dim).map(|r| c_j[r * h_dim + h].clone()).collect();
                    linalg::solve_lower(&p_j, b_dim, &mut col);
                    // r_vec[h] -= col . b_j
                    let mut dot_y = T::cst(0.0);
                    for r in 0..b_dim {
                        dot_y = dot_y + col[r].clone() * b_j[r].clone();
                    }
                    r_vec[h] = r_vec[h].clone() - dot_y;
                    u_cols.push(col);
                }
                for h1 in 0..h_dim {
                    for h2 in 0..=h1 {
                        let mut dot = T::cst(0.0);
                        for r in 0..b_dim {
                            dot = dot + u_cols[h1][r].clone() * u_cols[h2][r].clone();
                        }
                        s_mat[h1 * h_dim + h2] = s_mat[h1 * h_dim + h2].clone() - dot.clone();
                        if h1 != h2 {
                            s_mat[h2 * h_dim + h1] = s_mat[h2 * h_dim + h1].clone() - dot;
                        }
                    }
                }
            }
        }

        if h_dim > 0 {
            T::cholesky(&mut s_mat, h_dim)?;
            log_det = log_det + linalg::chol_log_det(&s_mat, h_dim);
            linalg::solve_lower(&s_mat, h_dim, &mut r_vec);
            for h in 0..h_dim {
                quad = quad + r_vec[h].sq();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = self.dim as f64;
        Ok(FastEval::Ok(
            c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5),
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        with_fast_scratch(|scratch| self.eval_val_grad_with_scratch(src, scratch))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_with_scratch(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let k_groups = self.headers.len();
        scratch.taus.clear();
        scratch.raws.clear();
        scratch.us.clear();
        scratch.coefs.clear();
        scratch.d_tau.clear();
        scratch.d_tau.resize(k_groups, 0.0);
        scratch.d_u.clear();
        let mut c = 0.0_f64;

        for (gi, hdr) in self.headers.iter().enumerate() {
            let (tau, ln_norm, raw) = match hdr.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => {
                    return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
                }
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = hdr.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = hdr.eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + hdr.const_alpha - (tau * rest) * 0.5;
            scratch.d_tau[gi] -= 0.5 * rest;
            let mut du = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 1..nu {
                du[t] -= tau * qu[t];
            }
            let mut cu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..nu {
                cu[t] = tau * u_buf[t];
            }
            scratch.taus.push(tau);
            scratch.raws.push(raw);
            scratch.us.push((u_buf, nu));
            scratch.coefs.push(cu);
            scratch.d_u.push(du);
        }
        if !c.is_finite() {
            return Ok(FastEval::Ok((c, FastSlotGrads::new())));
        }

        let taus = &scratch.taus;
        let us = &scratch.us;
        let coefs = &scratch.coefs;
        let d_tau = &mut scratch.d_tau;
        let d_u = &mut scratch.d_u;

        // Specialized register-unrolled hot path for `b_dim == 2, h_dim == 2`
        // (e.g. varying-intercept + varying-slope hierarchical models).
        if self.all_b2_h2 {
            let mut s00 = 0.0_f64;
            let mut s10 = 0.0_f64;
            let mut s11 = 0.0_f64;
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            for hg in &self.hub_groups {
                let tau = taus[hg.group_idx];
                s00 += tau * hg.g_hh[0];
                s10 += tau * hg.g_hh[2];
                s11 += tau * hg.g_hh[3];
                if !hg.b_lin.is_empty() {
                    let nu = us[hg.group_idx].1;
                    let cu = &coefs[hg.group_idx][..nu];
                    for (t, &ct) in cu.iter().enumerate() {
                        r0 += ct * hg.b_lin[t * 2];
                        r1 += ct * hg.b_lin[t * 2 + 1];
                    }
                }
            }

            scratch.ba_2x2.clear();
            let mut quad = 0.0_f64;
            let mut log_det = 0.0_f64;

            for blk in &self.blocks {
                let mut p00 = 0.0_f64;
                let mut p10 = 0.0_f64;
                let mut p11 = 0.0_f64;
                let mut b0 = 0.0_f64;
                let mut b1 = 0.0_f64;
                let mut c00 = 0.0_f64;
                let mut c01 = 0.0_f64;
                let mut c10 = 0.0_f64;
                let mut c11 = 0.0_f64;
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let tau = taus[bg.group_idx];
                    if bg.has_g {
                        let g = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + 4];
                        p00 += tau * g[0];
                        p10 += tau * g[2];
                        p11 += tau * g[3];
                    }
                    if bg.has_c {
                        let ch = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + 4];
                        c00 += tau * ch[0];
                        c01 += tau * ch[1];
                        c10 += tau * ch[2];
                        c11 += tau * ch[3];
                    }
                    if bg.has_b {
                        let nu = us[bg.group_idx].1;
                        let cu = &coefs[bg.group_idx][..nu];
                        let bl = &self.b_lin_flat[bg.b_lin_off..];
                        for (t, &ct) in cu.iter().enumerate() {
                            b0 += ct * bl[t * 2];
                            b1 += ct * bl[t * 2 + 1];
                        }
                    }
                }
                if !(p00 > 0.0) || !p00.is_finite() {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "block pivot 0 = {p00}"
                    )));
                }
                let l00 = p00.sqrt();
                let l10 = p10 / l00;
                let d1 = p11 - l10 * l10;
                if !(d1 > 0.0) || !d1.is_finite() {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "block pivot 1 = {d1}"
                    )));
                }
                let l11 = d1.sqrt();
                log_det += (l00.ln() + l11.ln()) * 2.0;

                let y0 = b0 / l00;
                let y1 = (b1 - l10 * y0) / l11;
                quad += y0 * y0;
                quad += y1 * y1;

                let u00 = c00 / l00;
                let u10 = (c10 - l10 * u00) / l11;
                let u01 = c01 / l00;
                let u11 = (c11 - l10 * u01) / l11;
                r0 -= u00 * y0 + u10 * y1;
                r1 -= u01 * y0 + u11 * y1;
                s00 -= u00 * u00 + u10 * u10;
                s10 -= u01 * u00 + u11 * u10;
                s11 -= u01 * u01 + u11 * u11;

                scratch
                    .ba_2x2
                    .push([l00, l10, l11, y0, y1, u00, u01, u10, u11]);
            }

            if !(s00 > 0.0) || !s00.is_finite() {
                return Err(IrError::NotPositiveDefinite(format!("hub pivot 0 = {s00}")));
            }
            let ls00 = s00.sqrt();
            let inv_ls00 = 1.0 / ls00;
            let ls10 = s10 / ls00;
            let ds1 = s11 - ls10 * ls10;
            if !(ds1 > 0.0) || !ds1.is_finite() {
                return Err(IrError::NotPositiveDefinite(format!("hub pivot 1 = {ds1}")));
            }
            let ls11 = ds1.sqrt();
            let inv_ls11 = 1.0 / ls11;
            log_det += (ls00.ln() + ls11.ln()) * 2.0;

            let ry0 = r0 / ls00;
            let ry1 = (r1 - ls10 * ry0) / ls11;
            quad += ry0 * ry0;
            quad += ry1 * ry1;

            let mh1 = ry1 * inv_ls11;
            let mh0 = (ry0 - ls10 * mh1) * inv_ls00;
            let is10 = -ls10 * inv_ls00 * inv_ls11;
            let si00 = inv_ls00 * inv_ls00 + is10 * is10;
            let si10 = is10 * inv_ls11;
            let si11 = inv_ls11 * inv_ls11;

            let hm00 = mh0 * mh0 + si00;
            let hm10 = mh1 * mh0 + si10;
            let hm11 = mh1 * mh1 + si11;
            for hg in &self.hub_groups {
                let gi = hg.group_idx;
                let dot_p = hg.g_hh[0] * hm00 + 2.0 * hg.g_hh[2] * hm10 + hg.g_hh[3] * hm11;
                d_tau[gi] -= 0.5 * dot_p;
                if !hg.b_lin.is_empty() {
                    let tau_g = taus[gi];
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let bm = hg.b_lin[t * 2] * mh0 + hg.b_lin[t * 2 + 1] * mh1;
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
            }

            for (blk, &[l00, l10, l11, y0, y1, u00, u01, u10, u11]) in
                self.blocks.iter().zip(&scratch.ba_2x2)
            {
                let inv00 = 1.0 / l00;
                let inv11 = 1.0 / l11;
                let inv10 = -l10 * inv00 * inv11;
                let w10 = u10 * inv11;
                let w00 = (u00 - l10 * w10) * inv00;
                let w11 = u11 * inv11;
                let w01 = (u01 - l10 * w11) * inv00;
                let t0 = y0 - (u00 * mh0 + u01 * mh1);
                let t1 = y1 - (u10 * mh0 + u11 * mh1);
                let mj1 = t1 * inv11;
                let mj0 = (t0 - l10 * mj1) * inv00;
                let ws00 = w00 * si00 + w01 * si10;
                let ws01 = w00 * si10 + w01 * si11;
                let ws10 = w10 * si00 + w11 * si10;
                let ws11 = w10 * si10 + w11 * si11;
                let iv00 = inv00 * inv00 + inv10 * inv10 + ws00 * w00 + ws01 * w01;
                let iv10 = inv10 * inv11 + ws10 * w00 + ws11 * w01;
                let iv11 = inv11 * inv11 + ws10 * w10 + ws11 * w11;

                let m00 = mj0 * mj0 + iv00;
                let m10 = mj1 * mj0 + iv10;
                let m11 = mj1 * mj1 + iv11;
                let e00 = mj0 * mh0 - ws00;
                let e01 = mj0 * mh1 - ws01;
                let e10 = mj1 * mh0 - ws10;
                let e11 = mj1 * mh1 - ws11;

                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    let mut dot_p = 0.0;
                    if bg.has_g {
                        let g = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + 4];
                        dot_p += g[0] * m00 + 2.0 * g[2] * m10 + g[3] * m11;
                    }
                    if bg.has_c {
                        let ch = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + 4];
                        dot_p += 2.0 * (ch[0] * e00 + ch[1] * e01 + ch[2] * e10 + ch[3] * e11);
                    }
                    d_tau[gi] -= 0.5 * dot_p;
                    if bg.has_b {
                        let bl = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let bm = bl[t * 2] * mj0 + bl[t * 2 + 1] * mj1;
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            }

            #[allow(clippy::cast_precision_loss)]
            let df = self.dim as f64;
            let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;
            let mut grads = FastSlotGrads::new();
            for (gi, hdr) in self.headers.iter().enumerate() {
                hdr.prec
                    .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], &mut grads)?;
                for (idx, expr) in hdr.offsets.iter().enumerate() {
                    expr.reverse_accum(src, d_u[gi][1 + idx], &mut grads)?;
                }
            }
            return Ok(FastEval::Ok((value, grads)));
        }

        let h_dim = self.hub_coords.len();
        let mut s_mat = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
        let mut r_vec = [0.0_f64; MAX_ARROWHEAD_HUB];
        if h_dim > 0 {
            for hg in &self.hub_groups {
                let tau = taus[hg.group_idx];
                let nu = us[hg.group_idx].1;
                let cu = &coefs[hg.group_idx][..nu];
                for i in 0..(h_dim * h_dim) {
                    let v = hg.g_hh[i];
                    if v != 0.0 {
                        s_mat[i] += tau * v;
                    }
                }
                if !hg.b_lin.is_empty() {
                    for (t, &ct) in cu.iter().enumerate() {
                        for h in 0..h_dim {
                            let v = hg.b_lin[t * h_dim + h];
                            if v != 0.0 {
                                r_vec[h] += ct * v;
                            }
                        }
                    }
                }
            }
            scratch.ba_l.clear();
            scratch.ba_y.clear();
            scratch.ba_u.clear();
            scratch.ba_meta.clear();
        }

        let mut quad = 0.0_f64;
        let mut log_det = 0.0_f64;
        let mut p_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
        let mut b_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];
        let mut c_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
        let mut u_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for blk in &self.blocks {
            let b_dim = blk.b_dim;
            let bb = b_dim * b_dim;
            let bh = b_dim * h_dim;
            let p_j = &mut p_buf[..bb];
            let b_j = &mut b_buf[..b_dim];
            p_j.fill(0.0);
            b_j.fill(0.0);
            let mut has_c = false;
            if h_dim > 0 {
                c_buf[..bh].fill(0.0);
            }
            for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                let tau = taus[bg.group_idx];
                let nu = us[bg.group_idx].1;
                let cu = &coefs[bg.group_idx][..nu];
                if bg.has_g {
                    let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                    for i in 0..bb {
                        let v = g_bb[i];
                        if v != 0.0 {
                            p_j[i] += tau * v;
                        }
                    }
                }
                if bg.has_c {
                    has_c = true;
                    let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                    for i in 0..bh {
                        let v = c_bh[i];
                        if v != 0.0 {
                            c_buf[i] += tau * v;
                        }
                    }
                }
                if bg.has_b {
                    let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                    for (t, &ct) in cu.iter().enumerate() {
                        for r in 0..b_dim {
                            let v = b_lin[t * b_dim + r];
                            if v != 0.0 {
                                b_j[r] += ct * v;
                            }
                        }
                    }
                }
            }

            small_cholesky_f64(p_j, b_dim)?;
            let mut ld_j = 0.0;
            for r in 0..b_dim {
                ld_j += p_j[r * b_dim + r].ln();
            }
            log_det += ld_j * 2.0;
            small_solve_lower(p_j, b_dim, b_j);
            for r in 0..b_dim {
                quad += b_j[r] * b_j[r];
            }

            if h_dim == 0 {
                let mut mu_j = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                mu_j[..b_dim].copy_from_slice(b_j);
                small_solve_upper_t(p_j, b_dim, &mut mu_j[..b_dim]);
                let mut inv_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
                small_chol_inv_sym(p_j, b_dim, &mut inv_j[..bb]);
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        let mut dot_p = 0.0;
                        for r in 0..b_dim {
                            for c_idx in 0..b_dim {
                                let gval = g_bb[r * b_dim + c_idx];
                                if gval != 0.0 {
                                    dot_p +=
                                        gval * (mu_j[r] * mu_j[c_idx] + inv_j[r * b_dim + c_idx]);
                                }
                            }
                        }
                        d_tau[gi] -= 0.5 * dot_p;
                    }
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let mut bm = 0.0;
                            for r in 0..b_dim {
                                bm += b_lin[t * b_dim + r] * mu_j[r];
                            }
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            } else {
                let l_off = scratch.ba_l.len();
                let y_off = scratch.ba_y.len();
                let u_off = scratch.ba_u.len();
                scratch.ba_l.extend_from_slice(p_j);
                scratch.ba_y.extend_from_slice(b_j);
                if has_c {
                    let u_j = &mut u_buf[..bh];
                    for h in 0..h_dim {
                        for r in 0..b_dim {
                            col_buf[r] = c_buf[r * h_dim + h];
                        }
                        small_solve_lower(p_j, b_dim, &mut col_buf[..b_dim]);
                        let mut dot_y = 0.0;
                        for r in 0..b_dim {
                            u_j[r * h_dim + h] = col_buf[r];
                            dot_y += col_buf[r] * b_j[r];
                        }
                        r_vec[h] -= dot_y;
                    }
                    for h1 in 0..h_dim {
                        for h2 in 0..=h1 {
                            let mut dot = 0.0;
                            for r in 0..b_dim {
                                dot += u_j[r * h_dim + h1] * u_j[r * h_dim + h2];
                            }
                            s_mat[h1 * h_dim + h2] -= dot;
                            if h1 != h2 {
                                s_mat[h2 * h_dim + h1] -= dot;
                            }
                        }
                    }
                    scratch.ba_u.extend_from_slice(u_j);
                }
                scratch.ba_meta.push((l_off, y_off, u_off, has_c));
            }
        }

        if h_dim > 0 {
            let hh = h_dim * h_dim;
            small_cholesky_f64(&mut s_mat[..hh], h_dim)?;
            let mut ld_h = 0.0;
            for h in 0..h_dim {
                ld_h += s_mat[h * h_dim + h].ln();
            }
            log_det += ld_h * 2.0;
            small_solve_lower(&s_mat[..hh], h_dim, &mut r_vec[..h_dim]);
            for h in 0..h_dim {
                quad += r_vec[h] * r_vec[h];
            }

            let mut mu_h = [0.0_f64; MAX_ARROWHEAD_HUB];
            mu_h[..h_dim].copy_from_slice(&r_vec[..h_dim]);
            small_solve_upper_t(&s_mat[..hh], h_dim, &mut mu_h[..h_dim]);
            let mut s_inv = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
            small_chol_inv_sym(&s_mat[..hh], h_dim, &mut s_inv[..hh]);

            for hg in &self.hub_groups {
                let gi = hg.group_idx;
                let mut dot_p = 0.0;
                for h1 in 0..h_dim {
                    for h2 in 0..h_dim {
                        let gv = hg.g_hh[h1 * h_dim + h2];
                        if gv != 0.0 {
                            dot_p += gv * (mu_h[h1] * mu_h[h2] + s_inv[h1 * h_dim + h2]);
                        }
                    }
                }
                d_tau[gi] -= 0.5 * dot_p;
                if !hg.b_lin.is_empty() {
                    let tau_g = taus[gi];
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let mut bm = 0.0;
                        for h in 0..h_dim {
                            bm += hg.b_lin[t * h_dim + h] * mu_h[h];
                        }
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
            }

            let mut inv_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
            let mut mu_j = [0.0_f64; MAX_ARROWHEAD_BLOCK];
            let mut w_j = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut ws = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut sig_jh = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];

            for (blk, &(l_off, y_off, u_off, has_c)) in self.blocks.iter().zip(&scratch.ba_meta) {
                let b_dim = blk.b_dim;
                let bb = b_dim * b_dim;
                let bh = b_dim * h_dim;
                let l_j = &scratch.ba_l[l_off..l_off + bb];
                let y_j = &scratch.ba_y[y_off..y_off + b_dim];
                small_chol_inv_sym(l_j, b_dim, &mut inv_j[..bb]);

                if has_c {
                    let u_j = &scratch.ba_u[u_off..u_off + bh];
                    for h in 0..h_dim {
                        for r in 0..b_dim {
                            col_buf[r] = u_j[r * h_dim + h];
                        }
                        small_solve_upper_t(l_j, b_dim, &mut col_buf[..b_dim]);
                        for r in 0..b_dim {
                            w_j[r * h_dim + h] = col_buf[r];
                        }
                    }
                    for r in 0..b_dim {
                        let mut s = y_j[r];
                        for h in 0..h_dim {
                            s -= u_j[r * h_dim + h] * mu_h[h];
                        }
                        mu_j[r] = s;
                    }
                    small_solve_upper_t(l_j, b_dim, &mut mu_j[..b_dim]);

                    for r in 0..b_dim {
                        for h2 in 0..h_dim {
                            let mut s = 0.0;
                            for h1 in 0..h_dim {
                                s += w_j[r * h_dim + h1] * s_inv[h1 * h_dim + h2];
                            }
                            ws[r * h_dim + h2] = s;
                            sig_jh[r * h_dim + h2] = -s;
                        }
                    }
                    for r1 in 0..b_dim {
                        for r2 in 0..=r1 {
                            let mut s = 0.0;
                            for h in 0..h_dim {
                                s += ws[r1 * h_dim + h] * w_j[r2 * h_dim + h];
                            }
                            inv_j[r1 * b_dim + r2] += s;
                            if r1 != r2 {
                                inv_j[r2 * b_dim + r1] += s;
                            }
                        }
                    }
                } else {
                    mu_j[..b_dim].copy_from_slice(y_j);
                    small_solve_upper_t(l_j, b_dim, &mut mu_j[..b_dim]);
                }

                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let gi = bg.group_idx;
                    let mut dot_p = 0.0;
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        for r in 0..b_dim {
                            for c_idx in 0..b_dim {
                                let gv = g_bb[r * b_dim + c_idx];
                                if gv != 0.0 {
                                    dot_p +=
                                        gv * (mu_j[r] * mu_j[c_idx] + inv_j[r * b_dim + c_idx]);
                                }
                            }
                        }
                    }
                    if bg.has_c {
                        let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                        let mut dot_c = 0.0;
                        for r in 0..b_dim {
                            for h in 0..h_dim {
                                let cv = c_bh[r * h_dim + h];
                                if cv != 0.0 {
                                    dot_c += cv * (mu_j[r] * mu_h[h] + sig_jh[r * h_dim + h]);
                                }
                            }
                        }
                        dot_p += 2.0 * dot_c;
                    }
                    d_tau[gi] -= 0.5 * dot_p;
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        let tau_g = taus[gi];
                        let (ug, nu) = &us[gi];
                        for t in 0..*nu {
                            let mut bm = 0.0;
                            for r in 0..b_dim {
                                bm += b_lin[t * b_dim + r] * mu_j[r];
                            }
                            d_tau[gi] += ug[t] * bm;
                            if t >= 1 {
                                d_u[gi][t] += tau_g * bm;
                            }
                        }
                    }
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = self.dim as f64;
        let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;

        let mut grads = FastSlotGrads::new();
        for (gi, hdr) in self.headers.iter().enumerate() {
            hdr.prec
                .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], &mut grads)?;
            for (idx, expr) in hdr.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], &mut grads)?;
            }
        }
        Ok(FastEval::Ok((value, grads)))
    }

    /// Exact `O(J b^3 + H^3)` hierarchical block back-sampling:
    /// `w_H ~ N(S^{-1} r, S^{-1})`, then independently `w_j | w_H ~ N(P_j^{-1}(b_j - C_j w_H), P_j^{-1})`.
    #[allow(clippy::too_many_lines)]
    fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_fast_scratch(|scratch| {
            scratch.taus.clear();
            scratch.us.clear();
            scratch.coefs.clear();
            for hdr in &self.headers {
                let tau = match hdr.prec.eval_f64(src)? {
                    GroupPrecF64::Valid { tau, .. } => tau,
                    GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                    GroupPrecF64::Invalid => {
                        return Err(IrError::NotPositiveDefinite(
                            "invalid or non-finite scale in block arrowhead conditional sample"
                                .into(),
                        ));
                    }
                };
                let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
                let nu = hdr.eval_u_f64_buf(src, &mut u_buf)?;
                let mut cu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
                for t in 0..nu {
                    cu[t] = tau * u_buf[t];
                }
                scratch.taus.push(tau);
                scratch.us.push((u_buf, nu));
                scratch.coefs.push(cu);
            }
            if scratch.taus.iter().any(|&t| !(t > 0.0 && t.is_finite())) {
                return Ok(FastEval::Fallback);
            }
            let taus = &scratch.taus;
            let us = &scratch.us;
            let coefs = &scratch.coefs;

            let h_dim = self.hub_coords.len();
            let mut s_mat = [0.0_f64; MAX_ARROWHEAD_HUB * MAX_ARROWHEAD_HUB];
            let mut r_vec = [0.0_f64; MAX_ARROWHEAD_HUB];
            let mut p_hub_diag_max = [1.0_f64; MAX_ARROWHEAD_HUB];
            if h_dim > 0 {
                for hg in &self.hub_groups {
                    let tau = taus[hg.group_idx];
                    let nu = us[hg.group_idx].1;
                    let cu = &coefs[hg.group_idx][..nu];
                    for i in 0..(h_dim * h_dim) {
                        let v = hg.g_hh[i];
                        if v != 0.0 {
                            s_mat[i] += tau * v;
                        }
                    }
                    if !hg.b_lin.is_empty() {
                        for (t, &ct) in cu.iter().enumerate() {
                            for h in 0..h_dim {
                                let v = hg.b_lin[t * h_dim + h];
                                if v != 0.0 {
                                    r_vec[h] += ct * v;
                                }
                            }
                        }
                    }
                }
                for h in 0..h_dim {
                    p_hub_diag_max[h] = s_mat[h * h_dim + h].abs().max(1.0);
                }
                scratch.ba_l.clear();
                scratch.ba_y.clear();
                scratch.ba_u.clear();
                scratch.ba_meta.clear();
            }

            let mut w_out = vec![0.0; self.dim];
            let mut p_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
            let mut b_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];
            let mut c_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut u_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_HUB];
            let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

            for blk in &self.blocks {
                let b_dim = blk.b_dim;
                let bb = b_dim * b_dim;
                let bh = b_dim * h_dim;
                let p_j = &mut p_buf[..bb];
                let b_j = &mut b_buf[..b_dim];
                p_j.fill(0.0);
                b_j.fill(0.0);
                let mut has_c = false;
                if h_dim > 0 {
                    c_buf[..bh].fill(0.0);
                }
                for bg in &self.bg_entries[blk.bg_start..blk.bg_end] {
                    let tau = taus[bg.group_idx];
                    let nu = us[bg.group_idx].1;
                    let cu = &coefs[bg.group_idx][..nu];
                    if bg.has_g {
                        let g_bb = &self.g_bb_flat[bg.g_bb_off..bg.g_bb_off + bb];
                        for i in 0..bb {
                            let v = g_bb[i];
                            if v != 0.0 {
                                p_j[i] += tau * v;
                            }
                        }
                    }
                    if bg.has_c {
                        has_c = true;
                        let c_bh = &self.c_bh_flat[bg.c_bh_off..bg.c_bh_off + bh];
                        for i in 0..bh {
                            let v = c_bh[i];
                            if v != 0.0 {
                                c_buf[i] += tau * v;
                            }
                        }
                    }
                    if bg.has_b {
                        let b_lin = &self.b_lin_flat[bg.b_lin_off..];
                        for (t, &ct) in cu.iter().enumerate() {
                            for r in 0..b_dim {
                                let v = b_lin[t * b_dim + r];
                                if v != 0.0 {
                                    b_j[r] += ct * v;
                                }
                            }
                        }
                    }
                }
                small_cholesky_f64(p_j, b_dim)?;
                small_solve_lower(p_j, b_dim, b_j);

                if h_dim == 0 {
                    let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                    for r in 0..b_dim {
                        rhs[r] = b_j[r] + rng.normal_f64();
                    }
                    small_solve_upper_t(p_j, b_dim, &mut rhs[..b_dim]);
                    let coords = &self.block_coords_flat[blk.coord_off..blk.coord_off + b_dim];
                    for (r, &coord) in coords.iter().enumerate() {
                        w_out[coord] = rhs[r];
                    }
                } else {
                    let l_off = scratch.ba_l.len();
                    let y_off = scratch.ba_y.len();
                    let u_off = scratch.ba_u.len();
                    scratch.ba_l.extend_from_slice(p_j);
                    scratch.ba_y.extend_from_slice(b_j);
                    if has_c {
                        let u_j = &mut u_buf[..bh];
                        for h in 0..h_dim {
                            for r in 0..b_dim {
                                col_buf[r] = c_buf[r * h_dim + h];
                            }
                            small_solve_lower(p_j, b_dim, &mut col_buf[..b_dim]);
                            let mut dot_y = 0.0;
                            for r in 0..b_dim {
                                u_j[r * h_dim + h] = col_buf[r];
                                dot_y += col_buf[r] * b_j[r];
                            }
                            r_vec[h] -= dot_y;
                        }
                        for h1 in 0..h_dim {
                            for h2 in 0..=h1 {
                                let mut dot = 0.0;
                                for r in 0..b_dim {
                                    dot += u_j[r * h_dim + h1] * u_j[r * h_dim + h2];
                                }
                                s_mat[h1 * h_dim + h2] -= dot;
                                if h1 != h2 {
                                    s_mat[h2 * h_dim + h1] -= dot;
                                }
                            }
                        }
                        scratch.ba_u.extend_from_slice(u_j);
                    }
                    scratch.ba_meta.push((l_off, y_off, u_off, has_c));
                }
            }

            if h_dim > 0 {
                let hh = h_dim * h_dim;
                // #391 Schur SPD cancellation guard before consuming RNG.
                for h in 0..h_dim {
                    let dv = s_mat[h * h_dim + h];
                    if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[h] {
                        return Ok(FastEval::Fallback);
                    }
                }
                if small_cholesky_f64(&mut s_mat[..hh], h_dim).is_err() {
                    return Ok(FastEval::Fallback);
                }
                small_solve_lower(&s_mat[..hh], h_dim, &mut r_vec[..h_dim]);
                let mut w_h = [0.0_f64; MAX_ARROWHEAD_HUB];
                for h in 0..h_dim {
                    w_h[h] = r_vec[h] + rng.normal_f64();
                }
                small_solve_upper_t(&s_mat[..hh], h_dim, &mut w_h[..h_dim]);
                for (h, &coord) in self.hub_coords.iter().enumerate() {
                    w_out[coord] = w_h[h];
                }
                let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                for (blk, &(l_off, y_off, u_off, has_c)) in self.blocks.iter().zip(&scratch.ba_meta)
                {
                    let b_dim = blk.b_dim;
                    let bb = b_dim * b_dim;
                    let bh = b_dim * h_dim;
                    let l_j = &scratch.ba_l[l_off..l_off + bb];
                    let y_j = &scratch.ba_y[y_off..y_off + b_dim];
                    let u_j = if has_c {
                        &scratch.ba_u[u_off..u_off + bh]
                    } else {
                        &[]
                    };
                    for r in 0..b_dim {
                        let mut val = y_j[r] + rng.normal_f64();
                        if has_c {
                            for h in 0..h_dim {
                                val -= u_j[r * h_dim + h] * w_h[h];
                            }
                        }
                        rhs[r] = val;
                    }
                    small_solve_upper_t(l_j, b_dim, &mut rhs[..b_dim]);
                    let coords = &self.block_coords_flat[blk.coord_off..blk.coord_off + b_dim];
                    for (r, &coord) in coords.iter().enumerate() {
                        w_out[coord] = rhs[r];
                    }
                }
            }
            Ok(FastEval::Ok(w_out))
        })
    }
}

// ---------------------------------------------------------------------------------------
// Fast Path C: Pre-Hoisted Multi-Group with Diagonal-Inverse Trace Identity
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum GroupMat {
    Diagonal(Vec<(usize, f64)>),
    Sparse {
        /// Diagonal entries `(i, val)`, sorted by `i`.
        diag: Vec<(usize, f64)>,
        /// Strictly lower-triangle entries `(i, j, val)` with `i > j`, sorted by `(i, j)`.
        lower: Vec<(usize, usize, f64)>,
    },
    Dense(Vec<f64>),
}

impl GroupMat {
    #[inline]
    fn get(&self, d: usize, i: usize, j: usize) -> f64 {
        match self {
            Self::Diagonal(diag) => {
                if i != j {
                    return 0.0;
                }
                diag.binary_search_by_key(&i, |&(idx, _)| idx)
                    .map_or(0.0, |pos| diag[pos].1)
            }
            Self::Sparse { diag, lower } => {
                if i == j {
                    diag.binary_search_by_key(&i, |&(idx, _)| idx)
                        .map_or(0.0, |pos| diag[pos].1)
                } else {
                    let (r, c) = if i > j { (i, j) } else { (j, i) };
                    lower
                        .binary_search_by_key(&(r, c), |&(ri, ci, _)| (ri, ci))
                        .map_or(0.0, |pos| lower[pos].2)
                }
            }
            Self::Dense(gram) => gram[i * d + j],
        }
    }

    fn to_dense(&self, d: usize) -> Vec<f64> {
        match self {
            Self::Dense(gram) => gram.clone(),
            Self::Diagonal(diag) => {
                let mut out = vec![0.0; d * d];
                for &(i, v) in diag {
                    out[i * d + i] = v;
                }
                out
            }
            Self::Sparse { diag, lower } => {
                let mut out = vec![0.0; d * d];
                for &(i, v) in diag {
                    out[i * d + i] = v;
                }
                for &(i, j, v) in lower {
                    out[i * d + j] = v;
                    out[j * d + i] = v;
                }
                out
            }
        }
    }
}

#[derive(Clone, Debug)]
struct MultiGroupEntry {
    header: GroupHeader,
    mat: GroupMat,
    /// `(1 + m_g) x d` row-major linear basis (empty if identically zero).
    lin_basis: Vec<f64>,
    /// Optional per-coordinate dynamic scaling `s_{g,k}(θ)`.
    coord_scales: Vec<(usize, ScalarExpr)>,
}

#[derive(Clone, Debug)]
struct HoistedMultiGroup {
    dim: usize,
    groups: Vec<MultiGroupEntry>,
    /// Index of the unique dense group when all other groups are `Diagonal` or `Sparse`.
    unique_dense_group: Option<usize>,
    /// True if all non-dense groups are strictly `Diagonal` (so ONLY `diag(P^{-1})` is needed).
    only_diag_others: bool,
    /// True if any group carries non-trivial per-coordinate dynamic scaling `coord_scales`.
    any_coord_scales: bool,
    /// Pre-evaluated exact constant `ln Z` when every group is compile-time constant
    /// (zero kept dependencies -> zero gradient and O(1) return).
    const_log_z: Option<f64>,
}

fn classify_group_mat(gram: &[f64], d: usize) -> GroupMat {
    let mut diag = Vec::new();
    let mut lower = Vec::new();
    for i in 0..d {
        let di = gram[i * d + i];
        if di != 0.0 {
            diag.push((i, di));
        }
        for j in 0..i {
            let v = gram[i * d + j];
            if v != 0.0 {
                lower.push((i, j, v));
            }
        }
    }
    if lower.is_empty() {
        GroupMat::Diagonal(diag)
    } else if lower.len() <= 2 * d {
        GroupMat::Sparse { diag, lower }
    } else {
        GroupMat::Dense(gram.to_vec())
    }
}

fn build_multigroup(form: HoistedForm) -> Option<HoistedMultiGroup> {
    let d = form.dim;
    // Bound thread-local dense scratch (`mg_p` + `mg_li` = 2 * d^2 * 8 bytes).
    let scratch_bytes = d.checked_mul(d)?.checked_mul(2 * size_of::<f64>())?;
    if scratch_bytes > MAX_FAST_PATH_BYTES {
        return None;
    }
    let mut groups = Vec::with_capacity(form.groups.len());
    let mut dense_indices = Vec::new();
    let mut any_sparse = false;
    let mut any_coord_scales = false;
    for (gi, g) in form.groups.into_iter().enumerate() {
        match &g.mat {
            GroupMat::Dense(_) => dense_indices.push(gi),
            GroupMat::Sparse { .. } => any_sparse = true,
            GroupMat::Diagonal(_) => {}
        }
        any_coord_scales |= !g.coord_scales.is_empty();
        groups.push(MultiGroupEntry {
            header: g.header,
            mat: g.mat,
            lin_basis: g.lin_basis,
            coord_scales: g.coord_scales,
        });
    }
    let unique_dense_group = if dense_indices.len() == 1 {
        Some(dense_indices[0])
    } else {
        None
    };
    let only_diag_others = dense_indices.len() <= 1 && !any_sparse;
    let all_const = groups.iter().all(|g| {
        matches!(g.header.prec, GroupPrec::Const { .. })
            && g.header.offsets.is_empty()
            && g.coord_scales.is_empty()
    });
    let mut mg = HoistedMultiGroup {
        dim: d,
        groups,
        unique_dense_group,
        only_diag_others,
        any_coord_scales,
        const_log_z: None,
    };
    if all_const
        && let Ok(FastEval::Ok(v)) = mg.eval_generic::<f64>(&EmptySlotSource)
        && v.is_finite()
    {
        mg.const_log_z = Some(v);
    }
    Some(mg)
}

/// Lower-triangle `f64` Cholesky (`A = L L^T`), delegating directly to [`linalg::cholesky_f64`]
/// (which dispatches to `faer::Par::Seq` for `n >= 32` when `faer` is enabled and zeroes the
/// strict upper triangle).
#[inline]
fn fast_cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    linalg::cholesky_f64(a, n)
}

/// Compute lower-triangular inverse `L^{-1}` stored column-major (`li[j * d + i] = (L^{-1})_{ij}`
/// for `i >= j`) into `li` (`d * d`) and `diag(P^{-1})_j = sum_{i >= j} (L^{-1})_{ij}^2` into
/// `diag` (`d`), zero heap allocations once buffers are warm.
fn compute_lower_inv_and_diag(l: &[f64], d: usize, li: &mut [f64], diag: &mut [f64]) {
    #[cfg(feature = "faer")]
    if d >= 48 {
        use faer::linalg::triangular_inverse::invert_lower_triangular;
        use faer::{MatMut, MatRef, Par};
        let mut li_row = vec![0.0; d * d];
        invert_lower_triangular(
            MatMut::from_row_major_slice_mut(&mut li_row, d, d),
            MatRef::from_row_major_slice(l, d, d),
            Par::Seq,
        );
        for i in 0..d {
            for j in 0..=i {
                li[j * d + i] = li_row[i * d + j];
            }
        }
        for j in 0..d {
            let col = &li[j * d..(j + 1) * d];
            let mut s = 0.0;
            for &v in &col[j..d] {
                s += v * v;
            }
            diag[j] = s;
        }
        return;
    }
    for j in 0..d {
        let base = j * d;
        let inv_jj = 1.0 / l[j * d + j];
        li[base + j] = inv_jj;
        let mut norm_sq = inv_jj * inv_jj;
        for i in (j + 1)..d {
            let l_slice = &l[i * d + j..i * d + i];
            let li_slice = &li[base + j..base + i];
            let mut s = 0.0;
            for (&lv, &liv) in l_slice.iter().zip(li_slice) {
                s += lv * liv;
            }
            let val = -s / l[i * d + i];
            li[base + i] = val;
            norm_sq += val * val;
        }
        diag[j] = norm_sq;
    }
}

/// Entry `(P^{-1})_{ij} = sum_{k >= max(i,j)} (L^{-1})_{ki} (L^{-1})_{kj}` from column-major `L^{-1}`.
#[inline]
fn pinv_entry_from_li(li: &[f64], d: usize, i: usize, j: usize) -> f64 {
    let start = i.max(j);
    let ci = &li[i * d..(i + 1) * d];
    let cj = &li[j * d..(j + 1) * d];
    let mut s = 0.0;
    for k in start..d {
        s += ci[k] * cj[k];
    }
    s
}

impl HoistedMultiGroup {
    /// Assemble `(P, b)` in `f64`.
    ///
    /// Returns `Err(NotPositiveDefinite)` immediately if any group has a non-positive or
    /// non-finite raw scale/precision (preventing negative `sigma` from squaring into positive
    /// precision), `Ok(false)` if a valid positive extreme scale overflowed/underflowed `tau`
    /// (signaling `FastEval::Fallback` to QR), or `Ok(true)` on normal assembly.
    fn assemble_f64_into(
        &self,
        src: &dyn SlotSource<f64>,
        p: &mut [f64],
        b: &mut [f64],
    ) -> IrResult<bool> {
        let d = self.dim;
        p[..d * d].fill(0.0);
        b[..d].fill(0.0);
        let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut s_buf = if self.any_coord_scales {
            vec![1.0_f64; d]
        } else {
            Vec::new()
        };
        for g in &self.groups {
            let tau = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, .. } => tau,
                GroupPrecF64::OverflowOrUnderflow => return Ok(false),
                GroupPrecF64::Invalid => {
                    return Err(IrError::NotPositiveDefinite(
                        "invalid or non-finite scale in hoisted multi-group".into(),
                    ));
                }
            };
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * row[k];
                        }
                    }
                }
            } else {
                s_buf.fill(1.0);
                for (k, expr) in &g.coord_scales {
                    let sv = expr.eval::<f64>(src)?;
                    if !sv.is_finite() {
                        return Err(IrError::NotPositiveDefinite(
                            "non-finite coordinate scale in hoisted multi-group".into(),
                        ));
                    }
                    s_buf[*k] = sv;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let si = s_buf[i];
                            p[i * d + i] += tau * si * si * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let si = s_buf[i];
                            p[i * d + i] += tau * si * si * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * s_buf[i] * s_buf[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s_buf[i];
                            for j in 0..=i {
                                p[row_off + j] += tsi * s_buf[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * s_buf[k] * row[k];
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(T::cst(v)));
        }
        let d = self.dim;
        let mut p = vec![T::cst(0.0); d * d];
        let mut b = vec![T::cst(0.0); d];
        let mut c = T::cst(0.0);

        for g in &self.groups {
            let (tau, ln_norm) = match g.header.prec.eval(src)? {
                GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
            };
            let u = g.header.eval_u(src)?;
            let Some(rest) = g.header.eval_rest_checked(&tau, &u) else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + T::cst(g.header.const_alpha) - (tau.clone() * rest).scale(0.5);
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                        for &(i, j, v) in lower {
                            let tv = tau.scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = tau.scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + ct.scale(row[k]);
                            }
                        }
                    }
                }
            } else {
                let mut s = vec![T::cst(1.0); d];
                for (k, expr) in &g.coord_scales {
                    s[*k] = expr.eval(src)?;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                        for &(i, j, v) in lower {
                            let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + (ct.clone() * s[k].clone()).scale(row[k]);
                            }
                        }
                    }
                }
            }
        }
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }
        let p_diag: Vec<f64> = (0..d)
            .map(|i| p[i * d + i].value().abs().max(1.0))
            .collect();
        let chol_res = T::cholesky(&mut p, d);
        let cancelled = chol_res.is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i].value();
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            });
        if cancelled && !T::is_enclosure() {
            return Ok(FastEval::Fallback);
        }
        chol_res?;
        linalg::solve_lower(&p, d, &mut b);
        Ok(FastEval::Ok(log_z_from_factor(c, &b, &p, d)))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let mut grads = FastSlotGrads::new();
        match self.eval_val_grad_into(src, &mut grads)? {
            FastEval::Ok(v) => Ok(FastEval::Ok((v, grads))),
            FastEval::Fallback => Ok(FastEval::Fallback),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_into<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(v));
        }
        if self.dim <= 2 && self.groups.len() <= 4 && self.any_coord_scales {
            return self.eval_val_grad_small_d2(src, grads);
        }
        with_fast_scratch(|scratch| self.eval_val_grad_with_scratch(src, scratch, grads))
    }

    /// Zero-TLS, zero-allocation stack fast path for `d <= 2, k_groups <= 4` with per-coord
    /// parameter scales (e.g., 1D/2D non-centered hierarchical plate blocks like `radon_vis_nc`).
    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_small_d2<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let k_groups = self.groups.len();
        let mut p = [0.0_f64; 4];
        let mut b = [0.0_f64; 2];
        let mut c = 0.0_f64;
        let mut taus = [0.0_f64; 4];
        let mut raws = [0.0_f64; 4];
        let mut d_tau = [0.0_f64; 4];
        let mut us = [([0.0_f64; MAX_GROUP_OFFSETS + 1], 0usize); 4];
        let mut d_u = [[0.0_f64; MAX_GROUP_OFFSETS + 1]; 4];
        let mut scales = [[1.0_f64; 2]; 4];

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            d_tau[gi] -= 0.5 * rest;
            for t in 1..nu {
                d_u[gi][t] -= tau * qu[t];
            }
            if !g.coord_scales.is_empty() {
                for (k, expr) in &g.coord_scales {
                    scales[gi][*k] = expr.eval::<f64>(src)?;
                }
            }
            let s = &scales[gi];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                    for &(i, j, v) in lower {
                        p[i * d + j] += tau * s[i] * s[j] * v;
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let row_off = i * d;
                        let tsi = tau * s[i];
                        for j in 0..=i {
                            p[row_off + j] += tsi * s[j] * gram[row_off + j];
                        }
                    }
                }
            }
            if !g.lin_basis.is_empty() {
                for t in 0..nu {
                    let ct = tau * u_buf[t];
                    if ct == 0.0 {
                        continue;
                    }
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    for k in 0..d {
                        b[k] += ct * s[k] * row[k];
                    }
                }
            }
            taus[gi] = tau;
            raws[gi] = raw;
            us[gi] = (u_buf, nu);
        }

        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let (mu, sigma, value) = if d == 1 {
            let p00 = p[0];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 1x1 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let y0 = b[0] / l00;
            let mu0 = y0 / l00;
            let inv_l00 = 1.0 / l00;
            let val = c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln();
            ([mu0, 0.0], [inv_l00 * inv_l00, 0.0, 0.0, 0.0], val)
        } else {
            let p00 = p[0];
            let p10 = p[2];
            let p11 = p[3];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 2x2 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let l10 = p10 / l00;
            let d11 = p11 - l10 * l10;
            if !d11.is_finite() || d11 <= 1e-12 * p11.abs().max(1.0) {
                return Ok(FastEval::Fallback);
            }
            let l11 = d11.sqrt();
            let y0 = b[0] / l00;
            let y1 = (b[1] - l10 * y0) / l11;
            let quad = y0 * y0 + y1 * y1;
            let val = c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln());
            let mu1 = y1 / l11;
            let mu0 = (y0 - l10 * mu1) / l00;
            let inv_l00 = 1.0 / l00;
            let inv_l11 = 1.0 / l11;
            let inv_l10 = -l10 * inv_l00 * inv_l11;
            let s00 = inv_l00 * inv_l00 + inv_l10 * inv_l10;
            let s10 = inv_l10 * inv_l11;
            let s11 = inv_l11 * inv_l11;
            ([mu0, mu1], [s00, s10, s10, s11], val)
        };

        for (gi, g) in self.groups.iter().enumerate() {
            let has_scales = !g.coord_scales.is_empty();
            let s = &scales[gi];
            let tau_g = taus[gi];
            let mut m_g_sum = 0.0;
            let mut d_s = [0.0_f64; 2];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                    for &(i, j, v) in lower {
                        let si = s[i];
                        let sj = s[j];
                        let mij = mu[i] * mu[j] + sigma[i * d + j];
                        m_g_sum += 2.0 * mij * si * sj * v;
                        if has_scales {
                            d_s[i] -= tau_g * mij * v * sj;
                            d_s[j] -= tau_g * mij * v * si;
                        }
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let si = s[i];
                        let row = &gram[i * d..(i + 1) * d];
                        let v_ii = row[i];
                        if v_ii != 0.0 {
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v_ii;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v_ii * si;
                            }
                        }
                        for j in 0..i {
                            let v_ij = row[j];
                            if v_ij != 0.0 {
                                let sj = s[j];
                                let mij = mu[i] * mu[j] + sigma[i * d + j];
                                m_g_sum += 2.0 * mij * si * sj * v_ij;
                                if has_scales {
                                    d_s[i] -= tau_g * mij * v_ij * sj;
                                    d_s[j] -= tau_g * mij * v_ij * si;
                                }
                            }
                        }
                    }
                }
            }
            d_tau[gi] -= 0.5 * m_g_sum;
            if !g.lin_basis.is_empty() {
                let (ug, nu) = &us[gi];
                for t in 0..*nu {
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    let mut bm = 0.0;
                    for k in 0..d {
                        let rk = row[k];
                        if rk != 0.0 {
                            bm += rk * s[k] * mu[k];
                            if has_scales {
                                d_s[k] += tau_g * ug[t] * rk * mu[k];
                            }
                        }
                    }
                    d_tau[gi] += ug[t] * bm;
                    if t >= 1 {
                        d_u[gi][t] += tau_g * bm;
                    }
                }
            }
            if has_scales {
                for (k, expr) in &g.coord_scales {
                    expr.reverse_accum(src, d_s[*k], grads)?;
                }
            }
        }
        for gi in 0..k_groups {
            let g = &self.groups[gi];
            g.header
                .prec
                .backprop_tau(src, raws[gi], taus[gi], d_tau[gi], grads)?;
            for (idx, expr) in g.header.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
            }
        }
        Ok(FastEval::Ok(value))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_with_scratch<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let dd = d * d;
        let k_groups = self.groups.len();
        if scratch.mg_p.len() < dd {
            scratch.mg_p.resize(dd, 0.0);
        }
        if scratch.mg_b.len() < d {
            scratch.mg_b.resize(d, 0.0);
        }
        let p = &mut scratch.mg_p[..dd];
        let b = &mut scratch.mg_b[..d];
        p.fill(0.0);
        b.fill(0.0);
        let mut c = 0.0;

        scratch.taus.clear();
        scratch.raws.clear();
        scratch.us.clear();
        scratch.d_tau.clear();
        scratch.d_tau.resize(k_groups, 0.0);
        scratch.d_u.clear();
        scratch.traces.clear();
        scratch.traces.resize(k_groups, 0.0);
        if self.any_coord_scales {
            let need = k_groups * d;
            if scratch.mg_scales.len() < need {
                scratch.mg_scales.resize(need, 1.0);
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            scratch.d_tau[gi] -= 0.5 * rest;
            let mut du = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 1..nu {
                du[t] -= tau * qu[t];
            }
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * row[k];
                        }
                    }
                }
            } else {
                let s = &mut scratch.mg_scales[gi * d..(gi + 1) * d];
                s.fill(1.0);
                for (k, expr) in &g.coord_scales {
                    s[*k] = expr.eval::<f64>(src)?;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * s[i] * s[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s[i];
                            for j in 0..=i {
                                p[row_off + j] += tsi * s[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * s[k] * row[k];
                        }
                    }
                }
            }
            scratch.taus.push(tau);
            scratch.raws.push(raw);
            scratch.us.push((u_buf, nu));
            scratch.d_u.push(du);
        }

        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let taus = &scratch.taus;
        let us = &scratch.us;
        let d_tau = &mut scratch.d_tau;
        let d_u = &mut scratch.d_u;
        let traces = &mut scratch.traces;

        if self.any_coord_scales {
            if scratch.mg_sigma.len() < dd {
                scratch.mg_sigma.resize(dd, 0.0);
            }
            if scratch.mg_d_s.len() < d {
                scratch.mg_d_s.resize(d, 0.0);
            }
            let sigma = &mut scratch.mg_sigma[..dd];
            let value = if d == 1 {
                let p00 = p[0];
                if !(p00 > 0.0 && p00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 1x1 precision in hoisted multi-group".into(),
                    ));
                }
                let l00 = p00.sqrt();
                let y0 = b[0] / l00;
                b[0] = y0 / l00;
                let inv_l00 = 1.0 / l00;
                sigma[0] = inv_l00 * inv_l00;
                c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln()
            } else if d == 2 {
                let p00 = p[0];
                let p10 = p[2];
                let p11 = p[3];
                if !(p00 > 0.0 && p00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 2x2 precision in hoisted multi-group".into(),
                    ));
                }
                let l00 = p00.sqrt();
                let l10 = p10 / l00;
                let d11 = p11 - l10 * l10;
                if !(d11 > 0.0 && d11.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 2x2 precision in hoisted multi-group".into(),
                    ));
                }
                let l11 = d11.sqrt();
                let y0 = b[0] / l00;
                let y1 = (b[1] - l10 * y0) / l11;
                let mu1 = y1 / l11;
                let mu0 = (y0 - l10 * mu1) / l00;
                b[0] = mu0;
                b[1] = mu1;
                let inv_l00 = 1.0 / l00;
                let inv_l11 = 1.0 / l11;
                let inv_l10 = -l10 * inv_l00 * inv_l11;
                let s00 = inv_l00 * inv_l00 + inv_l10 * inv_l10;
                let s10 = inv_l10 * inv_l11;
                let s11 = inv_l11 * inv_l11;
                sigma[0] = s00;
                sigma[1] = s10;
                sigma[2] = s10;
                sigma[3] = s11;
                let quad = y0 * y0 + y1 * y1;
                c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln())
            } else {
                if scratch.mg_diag.len() < d {
                    scratch.mg_diag.resize(d, 0.0);
                }
                for i in 0..d {
                    scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
                }
                if fast_cholesky_f64(p, d).is_err()
                    || (0..d).any(|i| {
                        let lv = p[i * d + i];
                        !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                    })
                {
                    return Ok(FastEval::Fallback);
                }
                linalg::solve_lower(p, d, b);
                let v = log_z_from_factor(c, b, p, d);
                linalg::solve_upper_t(p, d, b);
                linalg::chol_inverse_sym(p, d, sigma);
                v
            };
            let mu = &*b;
            let scales_flat = &scratch.mg_scales;
            let d_s = &mut scratch.mg_d_s[..d];
            for (gi, g) in self.groups.iter().enumerate() {
                let has_scales = !g.coord_scales.is_empty();
                let s_slice = if has_scales {
                    &scales_flat[gi * d..(gi + 1) * d]
                } else {
                    &[]
                };
                let tau_g = taus[gi];
                let s_at = |idx: usize| if has_scales { s_slice[idx] } else { 1.0 };
                let mut m_g_sum = 0.0;
                if has_scales {
                    d_s.fill(0.0);
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let si = s_at(i);
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v * si;
                            }
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let si = s_at(i);
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v * si;
                            }
                        }
                        for &(i, j, v) in lower {
                            let si = s_at(i);
                            let sj = s_at(j);
                            let mij = mu[i] * mu[j] + sigma[i * d + j];
                            m_g_sum += 2.0 * mij * si * sj * v;
                            if has_scales {
                                d_s[i] -= tau_g * mij * v * sj;
                                d_s[j] -= tau_g * mij * v * si;
                            }
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let si = s_at(i);
                            let row = &gram[i * d..(i + 1) * d];
                            let v_ii = row[i];
                            if v_ii != 0.0 {
                                let mii = mu[i] * mu[i] + sigma[i * d + i];
                                m_g_sum += mii * si * si * v_ii;
                                if has_scales {
                                    d_s[i] -= tau_g * mii * v_ii * si;
                                }
                            }
                            for j in 0..i {
                                let v_ij = row[j];
                                if v_ij != 0.0 {
                                    let sj = s_at(j);
                                    let mij = mu[i] * mu[j] + sigma[i * d + j];
                                    m_g_sum += 2.0 * mij * si * sj * v_ij;
                                    if has_scales {
                                        d_s[i] -= tau_g * mij * v_ij * sj;
                                        d_s[j] -= tau_g * mij * v_ij * si;
                                    }
                                }
                            }
                        }
                    }
                }
                d_tau[gi] -= 0.5 * m_g_sum;
                if !g.lin_basis.is_empty() {
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        let mut bm = 0.0;
                        for k in 0..d {
                            let rk = row[k];
                            if rk != 0.0 {
                                bm += rk * s_at(k) * mu[k];
                                if has_scales {
                                    d_s[k] += tau_g * ug[t] * rk * mu[k];
                                }
                            }
                        }
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
                if has_scales {
                    for (k, expr) in &g.coord_scales {
                        expr.reverse_accum(src, d_s[*k], grads)?;
                    }
                }
            }
            for (gi, g) in self.groups.iter().enumerate() {
                g.header
                    .prec
                    .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], grads)?;
                for (idx, expr) in g.header.offsets.iter().enumerate() {
                    expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
                }
            }
            return Ok(FastEval::Ok(value));
        }

        if scratch.mg_diag.len() < d {
            scratch.mg_diag.resize(d, 0.0);
        }
        for i in 0..d {
            scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
        }
        if fast_cholesky_f64(p, d).is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
            })
        {
            return Ok(FastEval::Fallback);
        }
        linalg::solve_lower(p, d, b);
        let value = log_z_from_factor(c, b, p, d);
        linalg::solve_upper_t(p, d, b);
        let mu = &*b;

        if k_groups == 1 && taus[0] != 0.0 {
            #[allow(clippy::cast_precision_loss)]
            {
                traces[0] = (d as f64) / taus[0];
            }
        } else if self.unique_dense_group.is_some() || self.only_diag_others {
            if scratch.mg_li.len() < dd {
                scratch.mg_li.resize(dd, 0.0);
            }
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            let li = &mut scratch.mg_li[..dd];
            let diag_pinv = &mut scratch.mg_diag[..d];
            compute_lower_inv_and_diag(p, d, li, diag_pinv);
            let mut sum_other = 0.0;
            for (gi, g) in self.groups.iter().enumerate() {
                if self.unique_dense_group == Some(gi) {
                    continue;
                }
                let tr = match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum::<f64>()
                    }
                    GroupMat::Sparse { diag, lower } => {
                        let mut s: f64 = diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum();
                        for &(i, j, v) in lower {
                            s += 2.0 * v * pinv_entry_from_li(li, d, i, j);
                        }
                        s
                    }
                    GroupMat::Dense(_) => unreachable!(),
                };
                traces[gi] = tr;
                sum_other += taus[gi] * tr;
            }
            if let Some(gd) = self.unique_dense_group {
                let tau_d = taus[gd];
                if tau_d == 0.0 {
                    if scratch.mg_sigma.len() < dd {
                        scratch.mg_sigma.resize(dd, 0.0);
                    }
                    let sigma = &mut scratch.mg_sigma[..dd];
                    linalg::chol_inverse_sym(p, d, sigma);
                    if let GroupMat::Dense(gram) = &self.groups[gd].mat {
                        let mut tr = 0.0;
                        for i in 0..d {
                            tr += sigma[i * d + i] * gram[i * d + i];
                            for j in 0..i {
                                tr += 2.0 * sigma[i * d + j] * gram[i * d + j];
                            }
                        }
                        traces[gd] = tr;
                    }
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        traces[gd] = ((d as f64) - sum_other) / tau_d;
                    }
                }
            }
        } else {
            if scratch.mg_sigma.len() < dd {
                scratch.mg_sigma.resize(dd, 0.0);
            }
            let sigma = &mut scratch.mg_sigma[..dd];
            linalg::chol_inverse_sym(p, d, sigma);
            for (gi, g) in self.groups.iter().enumerate() {
                traces[gi] = match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        diag.iter().map(|&(i, v)| sigma[i * d + i] * v).sum()
                    }
                    GroupMat::Sparse { diag, lower } => {
                        let mut s: f64 = diag.iter().map(|&(i, v)| sigma[i * d + i] * v).sum();
                        for &(i, j, v) in lower {
                            s += 2.0 * v * sigma[i * d + j];
                        }
                        s
                    }
                    GroupMat::Dense(gram) => {
                        let mut tr = 0.0;
                        for i in 0..d {
                            tr += sigma[i * d + i] * gram[i * d + i];
                            for j in 0..i {
                                tr += 2.0 * sigma[i * d + j] * gram[i * d + j];
                            }
                        }
                        tr
                    }
                };
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            let mu_g_mu = match &g.mat {
                GroupMat::Diagonal(diag) => {
                    diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum::<f64>()
                }
                GroupMat::Sparse { diag, lower } => {
                    let mut s: f64 = diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum();
                    for &(i, j, v) in lower {
                        s += 2.0 * v * mu[i] * mu[j];
                    }
                    s
                }
                GroupMat::Dense(gram) => {
                    let mut s = 0.0;
                    for i in 0..d {
                        let mi = mu[i];
                        let row = &gram[i * d..(i + 1) * d];
                        let mut rs = row[i] * mi;
                        for j in 0..i {
                            rs += 2.0 * row[j] * mu[j];
                        }
                        s += mi * rs;
                    }
                    s
                }
            };
            d_tau[gi] -= f64::midpoint(mu_g_mu, traces[gi]);
            if !g.lin_basis.is_empty() {
                let tau_g = taus[gi];
                let (ug, nu) = &us[gi];
                for t in 0..*nu {
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    let mut bm = 0.0;
                    for k in 0..d {
                        bm += row[k] * mu[k];
                    }
                    d_tau[gi] += ug[t] * bm;
                    if t >= 1 {
                        d_u[gi][t] += tau_g * bm;
                    }
                }
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            g.header
                .prec
                .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], grads)?;
            for (idx, expr) in g.header.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
            }
        }
        Ok(FastEval::Ok(value))
    }

    fn conditional(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(Vec<f64>, Vec<f64>)>> {
        let d = self.dim;
        let mut p = vec![0.0; d * d];
        let mut mean = vec![0.0; d];
        if !self.assemble_f64_into(src, &mut p, &mut mean)? {
            return Ok(FastEval::Fallback);
        }
        let p_diag: Vec<f64> = (0..d).map(|i| p[i * d + i].abs().max(1.0)).collect();
        if linalg::cholesky_f64(&mut p, d).is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            })
        {
            return Ok(FastEval::Fallback);
        }
        linalg::solve_lower(&p, d, &mut mean);
        linalg::solve_upper_t(&p, d, &mut mean);
        Ok(FastEval::Ok((mean, p)))
    }

    fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_fast_scratch(|scratch| {
            let d = self.dim;
            let dd = d * d;
            if scratch.mg_p.len() < dd {
                scratch.mg_p.resize(dd, 0.0);
            }
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            let mut y = vec![0.0; d];
            if !self.assemble_f64_into(src, &mut scratch.mg_p[..dd], &mut y)? {
                return Ok(FastEval::Fallback);
            }
            for i in 0..d {
                scratch.mg_diag[i] = scratch.mg_p[i * d + i].abs().max(1.0);
            }
            // Relative pivot guard BEFORE consuming RNG so rank-deficient / cancelled precision
            // matrices route cleanly through QR / fallback instead of sampling from roundoff noise.
            if fast_cholesky_f64(&mut scratch.mg_p[..dd], d).is_err()
                || (0..d).any(|i| {
                    let lv = scratch.mg_p[i * d + i];
                    !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                })
            {
                return Ok(FastEval::Fallback);
            }
            linalg::solve_lower(&scratch.mg_p[..dd], d, &mut y);
            for yi in &mut y {
                *yi += rng.normal_f64();
            }
            linalg::solve_upper_t(&scratch.mg_p[..dd], d, &mut y);
            Ok(FastEval::Ok(y))
        })
    }
}

// ---------------------------------------------------------------------------------------
// Fast Path D: Dynamic Block-Arrowhead Schur (general dynamically-parameterized blocks)
// ---------------------------------------------------------------------------------------

/// Empty slot source used when evaluating slot-free compile-time constant member tapes.
struct EmptySlotSource;

impl SlotSource<f64> for EmptySlotSource {
    #[inline]
    fn slot(&self, _s: usize) -> f64 {
        0.0
    }
    #[inline]
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Location of an eliminated coordinate inside [`DynamicBlockArrowhead`].
#[derive(Clone, Copy, Debug)]
enum ArrowCoordLoc {
    Leaf { block: usize, local: usize },
    Hub { local: usize },
}

/// Compact arrowhead quadratic accumulator implementing [`QuadSink<T>`]: stores only the
/// `J` leaf blocks `D_j` (`b_j x b_j`), leaf-hub cross blocks `C_j` (`b_j x H`), hub block
/// `P_H` (`H x H`), and linear vectors `(b_leaf, b_hub)`, never allocating a dense `d x d` matrix.
struct ArrowheadQuad<'a, T> {
    h_dim: usize,
    coord_loc: &'a [ArrowCoordLoc],
    leaf_dims: &'a [usize],
    leaf_d_off: &'a [usize],
    leaf_c_off: &'a [usize],
    leaf_b_off: &'a [usize],
    d_mats: Vec<T>,
    c_mats: Vec<T>,
    b_leaves: Vec<T>,
    p_hub: Vec<T>,
    b_hub: Vec<T>,
    c: T,
}

impl<'a, T: Real> ArrowheadQuad<'a, T> {
    fn new(dba: &'a DynamicBlockArrowhead) -> Self {
        Self {
            h_dim: dba.h_dim,
            coord_loc: &dba.coord_loc,
            leaf_dims: &dba.leaf_dims,
            leaf_d_off: &dba.leaf_d_off,
            leaf_c_off: &dba.leaf_c_off,
            leaf_b_off: &dba.leaf_b_off,
            d_mats: vec![T::cst(0.0); dba.total_d_len],
            c_mats: vec![T::cst(0.0); dba.total_c_len],
            b_leaves: vec![T::cst(0.0); dba.total_b_len],
            p_hub: vec![T::cst(0.0); dba.h_dim * dba.h_dim],
            b_hub: vec![T::cst(0.0); dba.h_dim],
            c: T::cst(0.0),
        }
    }
}

impl<T: Real> QuadSink<T> for ArrowheadQuad<'_, T> {
    #[inline]
    fn add_p(&mut self, k: usize, l: usize, x: T) {
        match (self.coord_loc[k], self.coord_loc[l]) {
            (
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r1,
                },
                ArrowCoordLoc::Leaf {
                    block: b2,
                    local: r2,
                },
            ) => {
                debug_assert_eq!(b1, b2);
                let bd = self.leaf_dims[b1];
                let idx = self.leaf_d_off[b1] + r1 * bd + r2;
                self.d_mats[idx] = self.d_mats[idx].clone() + x;
            }
            (
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r,
                },
                ArrowCoordLoc::Hub { local: h },
            )
            | (
                ArrowCoordLoc::Hub { local: h },
                ArrowCoordLoc::Leaf {
                    block: b1,
                    local: r,
                },
            ) => {
                let idx = self.leaf_c_off[b1] + r * self.h_dim + h;
                self.c_mats[idx] = self.c_mats[idx].clone() + x.scale(0.5);
            }
            (ArrowCoordLoc::Hub { local: h1 }, ArrowCoordLoc::Hub { local: h2 }) => {
                let idx = h1 * self.h_dim + h2;
                self.p_hub[idx] = self.p_hub[idx].clone() + x;
            }
        }
    }

    #[inline]
    fn add_b(&mut self, k: usize, x: T) {
        match self.coord_loc[k] {
            ArrowCoordLoc::Leaf { block, local } => {
                let idx = self.leaf_b_off[block] + local;
                self.b_leaves[idx] = self.b_leaves[idx].clone() + x;
            }
            ArrowCoordLoc::Hub { local } => {
                self.b_hub[local] = self.b_hub[local].clone() + x;
            }
        }
    }

    #[inline]
    fn add_c(&mut self, x: T) {
        self.c = self.c.clone() + x;
    }

    #[inline]
    fn mark_invalid(&mut self) {
        self.c = T::cst(f64::NEG_INFINITY);
    }

    fn add_scalar(&mut self, coefs: &[(usize, T)], r0: &T, alpha: T, beta: &T, gamma: &T) {
        let b_mult = beta.clone() - gamma.clone() * r0.clone();
        for (k, ck) in coefs {
            let gk = gamma.clone() * ck.clone();
            for (l, cl) in coefs {
                self.add_p(*k, *l, gk.clone() * cl.clone());
            }
            self.add_b(*k, b_mult.clone() * ck.clone());
        }
        self.c = self.c.clone() + alpha + beta.clone() * r0.clone()
            - (gamma.clone() * r0.sq()).scale(0.5);
    }
}

/// Compact compiled metadata for one dynamic `Normal`/`StdNormal` member of
/// [`DynamicBlockArrowhead`], with affine terms pre-partitioned into `(leaf, hub)` spans so the
/// forward and reverse assembly loops are completely branchless over term kinds.
#[derive(Clone, Copy, Debug)]
struct CompiledArrowMember {
    /// Value index in [`DynamicBlockArrowhead::program`] for residual offset `r0`.
    r0_val: u32,
    /// Index into [`DynamicBlockArrowhead::unique_sigma_vals`], or `u32::MAX` for `StdNormal`.
    sigma_idx: u32,
    /// Aggregated cell multiplicity (`1.0` for plain factors).
    mult: f64,
    /// Leaf block index touched by this member, or `u32::MAX` if hub-only.
    leaf_block: u32,
    /// Start index in [`DynamicBlockArrowhead::leaf_term_coords`] / `locals` / `vals`.
    leaf_start: u32,
    /// Number of leaf affine terms (`0..=MAX_ARROWHEAD_BLOCK`).
    leaf_len: u16,
    /// Start index in [`DynamicBlockArrowhead::hub_term_coords`] / `locals` / `vals`.
    hub_start: u32,
    /// Number of hub affine terms (`0..=MAX_ARROWHEAD_HUB`).
    hub_len: u16,
}

/// Range-safe reciprocal fast-path helper: returns `1.0 / s` when normal (`1e-300..=1e300`) so
/// hot loops multiply instead of dividing, or `0.0` outside that range to signal exact division.
#[inline]
fn inv_sigma_fast(s: f64) -> f64 {
    if (1e-300..=1e300).contains(&s) {
        1.0 / s
    } else {
        0.0
    }
}

/// Range-safe standardization `x / s` shared across primal evaluation, reverse-mode AD, and
/// conditional sampling so matched extreme scales (`sigma = 1e155`, `1e200`, `1e308`) never
/// underflow `1 / sigma^2`.
#[inline]
fn scale_by_sigma(x: f64, inv_s: f64, s: f64) -> f64 {
    if inv_s == 0.0 { x / s } else { x * inv_s }
}

/// Thread-local reusable buffers for [`DynamicBlockArrowhead`] `f64` primal + adjoint evaluation.
#[derive(Default)]
struct DynamicArrowScratch {
    prog_scratch: ProgramScratch,
    sig_alpha: Vec<f64>,
    sig_s: Vec<f64>,
    sig_inv_s: Vec<f64>,
    sig_d_log_s: Vec<f64>,
    d_mats: Vec<f64>,
    c_mats: Vec<f64>,
    y_mats: Vec<f64>,
    k_mats: Vec<f64>,
    b_leaves: Vec<f64>,
    u_leaves: Vec<f64>,
    p_hub: Vec<f64>,
    s_hub: Vec<f64>,
    b_hub: Vec<f64>,
    sigma_hub: Vec<f64>,
    sigma_jh: Vec<f64>,
    sigma_jj: Vec<f64>,
    w_hub: Vec<f64>,
    w_full: Vec<f64>,
}

const DYN_ARROW_SCRATCH_CAP: usize = 8;

thread_local! {
    static DYN_ARROW_SCRATCH: RefCell<Vec<(u64, DynamicArrowScratch)>> =
        const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_dyn_arrow_scratch<R>(prog_id: u64, f: impl FnOnce(&mut DynamicArrowScratch) -> R) -> R {
    DYN_ARROW_SCRATCH.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            if let Some(pos) = cache.iter().position(|(id, _)| *id == prog_id) {
                return f(&mut cache[pos].1);
            }
            if cache.len() >= DYN_ARROW_SCRATCH_CAP {
                cache.remove(0);
            }
            cache.push((prog_id, DynamicArrowScratch::default()));
            let last = cache.len() - 1;
            return f(&mut cache[last].1);
        }
        let mut fallback = DynamicArrowScratch::default();
        f(&mut fallback)
    })
}

/// General dynamic block-arrowhead fast path (`J >= 1` disjoint leaf blocks of size `b_j <= 8`
/// plus `H <= 16` hubs, with `H == 0` for small `d <= 8` blocks).
///
/// Compiles all dynamic member tapes once into a single shared hash-consed SIMD [`Program`] with
/// deduplicated scale evaluations, pre-hoists all constant members (such as `StdNormal` priors)
/// into constant arrowhead buffers, and pre-partitions dynamic member terms into `(leaf, hub)`
/// spans for branchless `O(N_members + J (b^3 + b^2 H + b H^2) + H^3)` evaluation.
#[derive(Clone, Debug)]
struct DynamicBlockArrowhead {
    spec: GaussianMarginalSpec,
    dim: usize,
    h_dim: usize,
    hub_coords: Vec<usize>,
    leaf_blocks: Vec<Vec<usize>>,
    leaf_dims: Vec<usize>,
    leaf_d_off: Vec<usize>,
    leaf_c_off: Vec<usize>,
    leaf_b_off: Vec<usize>,
    total_d_len: usize,
    total_c_len: usize,
    total_b_len: usize,
    coord_loc: Vec<ArrowCoordLoc>,
    used_slots: Vec<usize>,
    program: Program,
    unique_sigma_vals: Vec<u32>,
    compiled_members: Vec<CompiledArrowMember>,
    leaf_term_coords: Vec<u32>,
    leaf_term_locals: Vec<u16>,
    leaf_term_vals: Vec<u32>,
    hub_term_coords: Vec<u32>,
    hub_term_locals: Vec<u16>,
    hub_term_vals: Vec<u32>,
    /// Pre-hoisted constant member contributions (all `r0`, `sigma`, and `ck` compile-time const).
    const_d_mats: Vec<f64>,
    const_c_mats: Vec<f64>,
    const_b_leaves: Vec<f64>,
    const_p_hub: Vec<f64>,
    const_b_hub: Vec<f64>,
    const_c_scalar: f64,
}

const MAX_DYN_ARROW_DIM: usize = 2048;
const MAX_DYN_ARROW_MEMBERS: usize = 4096;

#[allow(clippy::too_many_lines)]
fn try_build_dynamic_block_arrowhead(spec: &GaussianMarginalSpec) -> Option<DynamicBlockArrowhead> {
    let d = spec.dim;
    if d == 0
        || d > MAX_DYN_ARROW_DIM
        || spec.members.is_empty()
        || spec.members.len() != spec.forms.len()
        || spec.members.len() > MAX_DYN_ARROW_MEMBERS
    {
        return None;
    }

    // Collect eliminated coordinates touched by each member to build static sparsity graph.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    let mut member_coords: Vec<Vec<usize>> = Vec::with_capacity(spec.members.len());
    let mut used_slots: Vec<usize> = Vec::new();
    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        let m = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => cell.member.as_ref(),
            _ => m_raw,
        };
        for node in &m.tape.nodes {
            if let TNode::Slot(s) = *node {
                used_slots.push(s);
            }
        }
        let mut coords: Vec<usize> = Vec::new();
        match form {
            MemberForm::Scalar {
                r,
                family: ScalarFamily::Normal | ScalarFamily::StdNormal,
            } => {
                for &(k, _) in &r.terms {
                    coords.push(k);
                }
            }
            // Keep dense LinearGaussian / Mvn / Wiener blocks on their dedicated paths.
            _ => return None,
        }
        coords.sort_unstable();
        coords.dedup();
        for &u in &coords {
            if u >= d {
                return None;
            }
            for &v in &coords {
                if u != v {
                    adj[u].push(v);
                }
            }
        }
        member_coords.push(coords);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    used_slots.sort_unstable();
    used_slots.dedup();
    let mut slot_to_local: HashMap<usize, usize> = HashMap::with_capacity(used_slots.len());
    for (li, &s) in used_slots.iter().enumerate() {
        slot_to_local.insert(s, li);
    }

    let (hub_coords, leaf_blocks) = if d <= MAX_ARROWHEAD_BLOCK {
        (Vec::new(), vec![(0..d).collect::<Vec<usize>>()])
    } else {
        let mut is_hub = vec![false; d];
        let mut hubs = Vec::new();
        for i in 0..d {
            if adj[i].len() > MAX_ARROWHEAD_BLOCK {
                is_hub[i] = true;
                hubs.push(i);
            }
        }
        if hubs.len() > MAX_ARROWHEAD_HUB {
            return None;
        }
        loop {
            let comps = find_components_excluding(&adj, &is_hub);
            let Some(big) = comps.iter().find(|c| c.len() > MAX_ARROWHEAD_BLOCK) else {
                break;
            };
            if hubs.len() >= MAX_ARROWHEAD_HUB {
                return None;
            }
            let mut best_v = None;
            let mut best_deg = 2usize;
            for &u in big {
                let deg = adj[u].iter().filter(|&&v| !is_hub[v]).count();
                if deg > best_deg {
                    best_deg = deg;
                    best_v = Some(u);
                }
            }
            let v = best_v?;
            is_hub[v] = true;
            hubs.push(v);
        }
        hubs.sort_unstable();
        if !hubs.is_empty() && hubs.len() * 3 > d {
            return None;
        }
        let comps = find_components_excluding(&adj, &is_hub);
        if comps.len() < 2 || comps.iter().any(|c| c.len() > MAX_ARROWHEAD_BLOCK) {
            return None;
        }
        (hubs, comps)
    };

    let h_dim = hub_coords.len();
    let mut coord_loc = vec![ArrowCoordLoc::Hub { local: 0 }; d];
    for (hi, &hc) in hub_coords.iter().enumerate() {
        coord_loc[hc] = ArrowCoordLoc::Hub { local: hi };
    }
    let mut leaf_dims = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_d_off = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_c_off = Vec::with_capacity(leaf_blocks.len());
    let mut leaf_b_off = Vec::with_capacity(leaf_blocks.len());
    let mut total_d_len = 0usize;
    let mut total_c_len = 0usize;
    let mut total_b_len = 0usize;
    for (bi, blk) in leaf_blocks.iter().enumerate() {
        let bd = blk.len();
        leaf_dims.push(bd);
        leaf_d_off.push(total_d_len);
        leaf_c_off.push(total_c_len);
        leaf_b_off.push(total_b_len);
        total_d_len = total_d_len.checked_add(bd * bd)?;
        total_c_len = total_c_len.checked_add(bd * h_dim)?;
        total_b_len = total_b_len.checked_add(bd)?;
        for (li, &c) in blk.iter().enumerate() {
            coord_loc[c] = ArrowCoordLoc::Leaf {
                block: bi,
                local: li,
            };
        }
    }

    // Defensive invariant check: no member factor may connect two distinct leaf blocks.
    for coords in &member_coords {
        let mut seen_block: Option<usize> = None;
        for &c in coords {
            if let ArrowCoordLoc::Leaf { block, .. } = coord_loc[c] {
                if let Some(prev) = seen_block
                    && prev != block
                {
                    return None;
                }
                seen_block = Some(block);
            }
        }
    }

    // Pre-hoist compile-time constant members and compile all dynamic member tapes into a single
    // shared hash-consed SIMD Program with terms partitioned into (leaf, hub) spans.
    let mut pb = ProgramBuilder::new(used_slots.len(), Vec::new());
    let mut roots: Vec<u32> = Vec::new();
    let mut unique_sigma_nodes: Vec<u32> = Vec::new();
    let mut sigma_node_to_idx: HashMap<u32, u32> = HashMap::new();
    let mut raw_members: Vec<(u32, u32, f64, u32, u32, u16, u32, u16)> =
        Vec::with_capacity(spec.members.len());
    let mut leaf_term_coords: Vec<u32> = Vec::new();
    let mut leaf_term_locals: Vec<u16> = Vec::new();
    let mut leaf_term_nodes: Vec<u32> = Vec::new();
    let mut hub_term_coords: Vec<u32> = Vec::new();
    let mut hub_term_locals: Vec<u16> = Vec::new();
    let mut hub_term_nodes: Vec<u32> = Vec::new();

    let mut const_d_mats = vec![0.0_f64; total_d_len];
    let mut const_c_mats = vec![0.0_f64; total_c_len];
    let mut const_b_leaves = vec![0.0_f64; total_b_len];
    let mut const_p_hub = vec![0.0_f64; h_dim * h_dim];
    let mut const_b_hub = vec![0.0_f64; h_dim];
    let mut const_c_scalar = 0.0_f64;

    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        let MemberForm::Scalar { r, family } = form else {
            return None;
        };

        // Pre-hoist constant-only members (e.g. `StdNormal` or constant-hyperparam `Normal` priors)
        // directly into the constant arrowhead buffers using standardized `(r_std, c_std)` scale
        // arithmetic so matched extreme scales never underflow `1 / sigma^2`.
        if !m.tape.nodes.iter().any(|n| matches!(n, TNode::Slot(_))) {
            let empty_src = EmptySlotSource;
            if let Ok(cvals) = m.tape.eval(&empty_src, None) {
                let r0 = cvals[r.offset as usize];
                let scale_ok = match family {
                    ScalarFamily::Normal => {
                        let s = cvals[*m.args.get(2)? as usize];
                        if s > 0.0 && s.is_finite() {
                            Some((-s.ln() - HALF_LN_2PI, inv_sigma_fast(s), s))
                        } else {
                            None
                        }
                    }
                    ScalarFamily::StdNormal => Some((-HALF_LN_2PI, 1.0, 1.0)),
                    ScalarFamily::Wiener { .. } => return None,
                };
                if let Some((alpha_u, inv_s, s)) = scale_ok {
                    let alpha = alpha_u * mult;
                    let r_std = scale_by_sigma(r0, inv_s, s);
                    let mut c_std_vals = Vec::with_capacity(r.terms.len());
                    let mut all_ok =
                        alpha.is_finite() && r_std.is_finite() && (r_std * r_std).is_finite();
                    if all_ok {
                        for &(k, ck_node) in &r.terms {
                            let ck_std = scale_by_sigma(cvals[ck_node as usize], inv_s, s);
                            if !ck_std.is_finite() || !(ck_std * ck_std).is_finite() {
                                all_ok = false;
                                break;
                            }
                            c_std_vals.push((k, ck_std));
                        }
                    }
                    if all_ok {
                        let b_mult = -mult * r_std;
                        const_c_scalar += alpha - 0.5 * mult * r_std * r_std;
                        for &(k, ck) in &c_std_vals {
                            let gk = mult * ck;
                            match coord_loc[k] {
                                ArrowCoordLoc::Leaf {
                                    block: b1,
                                    local: r1,
                                } => {
                                    const_b_leaves[leaf_b_off[b1] + r1] += b_mult * ck;
                                    let bd = leaf_dims[b1];
                                    let d_base = leaf_d_off[b1] + r1 * bd;
                                    let c_base = leaf_c_off[b1] + r1 * h_dim;
                                    for &(l, cl) in &c_std_vals {
                                        match coord_loc[l] {
                                            ArrowCoordLoc::Leaf { local: r2, .. } => {
                                                const_d_mats[d_base + r2] += gk * cl;
                                            }
                                            ArrowCoordLoc::Hub { local: h2 } => {
                                                const_c_mats[c_base + h2] += gk * cl;
                                            }
                                        }
                                    }
                                }
                                ArrowCoordLoc::Hub { local: h1 } => {
                                    const_b_hub[h1] += b_mult * ck;
                                    let p_base = h1 * h_dim;
                                    for &(l, cl) in &c_std_vals {
                                        if let ArrowCoordLoc::Hub { local: h2 } = coord_loc[l] {
                                            const_p_hub[p_base + h2] += gk * cl;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
            }
        }

        let map = pb
            .import_with(&m.tape, |b, s| {
                slot_to_local
                    .get(&s)
                    .map(|&li| b.slot(li))
                    .ok_or_else(|| "missing slot in dynamic block arrowhead".to_owned())
            })
            .ok()?;
        let r0_node = *map.get(r.offset as usize)?;
        roots.push(r0_node);
        let sigma_idx = match family {
            ScalarFamily::Normal => {
                let s_node = *map.get(*m.args.get(2)? as usize)?;
                if let Some(&idx) = sigma_node_to_idx.get(&s_node) {
                    idx
                } else {
                    let idx = u32::try_from(unique_sigma_nodes.len()).ok()?;
                    unique_sigma_nodes.push(s_node);
                    sigma_node_to_idx.insert(s_node, idx);
                    roots.push(s_node);
                    idx
                }
            }
            ScalarFamily::StdNormal => u32::MAX,
            ScalarFamily::Wiener { .. } => return None,
        };
        let leaf_start = u32::try_from(leaf_term_coords.len()).ok()?;
        let hub_start = u32::try_from(hub_term_coords.len()).ok()?;
        let mut leaf_block = u32::MAX;
        for &(k, ck_node) in &r.terms {
            let ck = *map.get(ck_node as usize)?;
            roots.push(ck);
            match coord_loc[k] {
                ArrowCoordLoc::Leaf { block, local } => {
                    let blk_u32 = u32::try_from(block).ok()?;
                    if leaf_block != u32::MAX && leaf_block != blk_u32 {
                        return None;
                    }
                    leaf_block = blk_u32;
                    leaf_term_coords.push(u32::try_from(k).ok()?);
                    leaf_term_locals.push(u16::try_from(local).ok()?);
                    leaf_term_nodes.push(ck);
                }
                ArrowCoordLoc::Hub { local } => {
                    hub_term_coords.push(u32::try_from(k).ok()?);
                    hub_term_locals.push(u16::try_from(local).ok()?);
                    hub_term_nodes.push(ck);
                }
            }
        }
        let leaf_len = u16::try_from(leaf_term_coords.len() - leaf_start as usize).ok()?;
        let hub_len = u16::try_from(hub_term_coords.len() - hub_start as usize).ok()?;
        raw_members.push((
            r0_node, sigma_idx, mult, leaf_block, leaf_start, leaf_len, hub_start, hub_len,
        ));
    }

    let (program, val_pos) = pb.finish(&roots);
    let resolve_val = |node: u32| -> Option<u32> {
        let pos = *val_pos.get(node as usize)?;
        (pos != u32::MAX).then_some(pos)
    };
    let mut unique_sigma_vals = Vec::with_capacity(unique_sigma_nodes.len());
    for &sn in &unique_sigma_nodes {
        unique_sigma_vals.push(resolve_val(sn)?);
    }
    let mut leaf_term_vals = Vec::with_capacity(leaf_term_nodes.len());
    for &tn in &leaf_term_nodes {
        leaf_term_vals.push(resolve_val(tn)?);
    }
    let mut hub_term_vals = Vec::with_capacity(hub_term_nodes.len());
    for &tn in &hub_term_nodes {
        hub_term_vals.push(resolve_val(tn)?);
    }
    let mut compiled_members = Vec::with_capacity(raw_members.len());
    for (r0_node, sigma_idx, mult, leaf_block, leaf_start, leaf_len, hub_start, hub_len) in
        raw_members
    {
        compiled_members.push(CompiledArrowMember {
            r0_val: resolve_val(r0_node)?,
            sigma_idx,
            mult,
            leaf_block,
            leaf_start,
            leaf_len,
            hub_start,
            hub_len,
        });
    }

    Some(DynamicBlockArrowhead {
        spec: spec.clone(),
        dim: d,
        h_dim,
        hub_coords,
        leaf_blocks,
        leaf_dims,
        leaf_d_off,
        leaf_c_off,
        leaf_b_off,
        total_d_len,
        total_c_len,
        total_b_len,
        coord_loc,
        used_slots,
        program,
        unique_sigma_vals,
        compiled_members,
        leaf_term_coords,
        leaf_term_locals,
        leaf_term_vals,
        hub_term_coords,
        hub_term_locals,
        hub_term_vals,
        const_d_mats,
        const_c_mats,
        const_b_leaves,
        const_p_hub,
        const_b_hub,
        const_c_scalar,
    })
}

impl DynamicBlockArrowhead {
    fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let mut aq = ArrowheadQuad::<T>::new(self);
        assemble_into(&self.spec, src, None, &mut aq)?;
        if !aq.c.value().is_finite() {
            return Ok(FastEval::Ok(if T::is_enclosure() {
                aq.c
            } else {
                T::cst(f64::NEG_INFINITY)
            }));
        }

        let h = self.h_dim;
        let mut s_hub = aq.p_hub.clone();
        let p_hub_diag_max: Vec<f64> = (0..h)
            .map(|i| aq.p_hub[i * h + i].value().abs().max(1.0))
            .collect();
        let mut b_hub = aq.b_hub;
        let mut log_det = T::cst(0.0);
        let mut quad = T::cst(0.0);

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &mut aq.d_mats[d_off..d_off + bd * bd];
            let u_slice = &mut aq.b_leaves[b_off..b_off + bd];
            if bd == 1 {
                let d00 = l_slice[0].clone();
                if !(d00.value() > 0.0 && d00.value().is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive leaf precision in dynamic block arrowhead".into(),
                    ));
                }
                let l00 = d00.sqrt();
                log_det = log_det + l00.ln().scale(2.0);
                let u0 = u_slice[0].clone() / l00.clone();
                quad = quad + u0.sq();
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &aq.c_mats[c_off..c_off + h];
                    let mut y = Vec::with_capacity(h);
                    for col in 0..h {
                        let yk = c_slice[col].clone() / l00.clone();
                        b_hub[col] = b_hub[col].clone() - yk.clone() * u0.clone();
                        y.push(yk);
                    }
                    for r in 0..h {
                        for c_idx in 0..=r {
                            let prod = y[r].clone() * y[c_idx].clone();
                            s_hub[r * h + c_idx] = s_hub[r * h + c_idx].clone() - prod.clone();
                            if r != c_idx {
                                s_hub[c_idx * h + r] = s_hub[c_idx * h + r].clone() - prod;
                            }
                        }
                    }
                }
            } else {
                T::cholesky(l_slice, bd)?;
                for r in 0..bd {
                    log_det = log_det + l_slice[r * bd + r].ln().scale(2.0);
                }
                linalg::solve_lower(l_slice, bd, u_slice);
                for u_i in u_slice.iter() {
                    quad = quad + u_i.sq();
                }
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &aq.c_mats[c_off..c_off + bd * h];
                    let mut y_cols = vec![T::cst(0.0); bd * h];
                    let mut col_buf = vec![T::cst(0.0); bd];
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = c_slice[r * h + col].clone();
                        }
                        linalg::solve_lower(l_slice, bd, &mut col_buf);
                        let mut dot_u = T::cst(0.0);
                        for r in 0..bd {
                            dot_u = dot_u + col_buf[r].clone() * u_slice[r].clone();
                            y_cols[col * bd + r] = col_buf[r].clone();
                        }
                        b_hub[col] = b_hub[col].clone() - dot_u;
                    }
                    for r in 0..h {
                        for c_idx in 0..=r {
                            let mut s = T::cst(0.0);
                            for k in 0..bd {
                                s = s + y_cols[r * bd + k].clone() * y_cols[c_idx * bd + k].clone();
                            }
                            s_hub[r * h + c_idx] = s_hub[r * h + c_idx].clone() - s.clone();
                            if r != c_idx {
                                s_hub[c_idx * h + r] = s_hub[c_idx * h + r].clone() - s;
                            }
                        }
                    }
                }
            }
        }

        if h > 0 {
            // #391 Schur SPD cancellation guard: fall back cleanly to dense Cholesky if subtraction
            // cancels > 12 digits on any hub diagonal.
            for i in 0..h {
                let dv = s_hub[i * h + i].value();
                if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[i] {
                    return Ok(FastEval::Fallback);
                }
            }
            T::cholesky(&mut s_hub, h)?;
            for i in 0..h {
                log_det = log_det + s_hub[i * h + i].ln().scale(2.0);
            }
            linalg::solve_lower(&s_hub, h, &mut b_hub);
            for u_i in &b_hub {
                quad = quad + u_i.sq();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let log_z =
            aq.c + quad.scale(0.5) + T::cst((self.dim as f64) * HALF_LN_2PI) - log_det.scale(0.5);
        Ok(FastEval::Ok(log_z))
    }

    /// Shared forward pass + range-safe standardized `(r_std, c_std)` arrowhead assembly + leaf
    /// Cholesky + hub Schur complement + `#391` diagonal cancellation guard.
    ///
    /// Used identically by [`Self::eval_val_f64`], [`Self::eval_val_grad_with_scratch`], and
    /// [`Self::sample_conditional_with_scratch`] so density, reverse-mode AD, and conditional
    /// back-sampling share identical scale arithmetic and fail-closed guards (always checked
    /// before consuming any RNG).
    #[allow(clippy::too_many_lines)]
    fn assemble_and_factor_f64<const FOR_REVERSE: bool>(
        &self,
        src: &dyn SlotSource<f64>,
        sc: &mut DynamicArrowScratch,
        err_on_nonpos_sigma: bool,
    ) -> IrResult<FastEval<Option<(f64, f64, f64)>>> {
        let h = self.h_dim;

        self.program
            .forward_mode::<FOR_REVERSE>(&mut sc.prog_scratch, |slots| {
                for (dst, &gs) in slots.iter_mut().zip(&self.used_slots) {
                    *dst = src.slot(gs);
                }
            });
        let vals = &sc.prog_scratch.vals;

        let n_sig = self.unique_sigma_vals.len();
        sc.sig_alpha.resize(n_sig, 0.0);
        sc.sig_s.resize(n_sig, 0.0);
        sc.sig_inv_s.resize(n_sig, 0.0);
        for (si, &s_val) in self.unique_sigma_vals.iter().enumerate() {
            let s = vals[s_val as usize];
            if !(s > 0.0 && s.is_finite()) {
                if err_on_nonpos_sigma {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive scale in dynamic block arrowhead conditional sample".into(),
                    ));
                }
                return Ok(FastEval::Ok(None));
            }
            sc.sig_s[si] = s;
            sc.sig_inv_s[si] = inv_sigma_fast(s);
            sc.sig_alpha[si] = -s.ln() - HALF_LN_2PI;
        }

        sc.d_mats.resize(self.total_d_len, 0.0);
        sc.d_mats[..self.total_d_len].copy_from_slice(&self.const_d_mats);
        sc.c_mats.resize(self.total_c_len, 0.0);
        sc.c_mats[..self.total_c_len].copy_from_slice(&self.const_c_mats);
        sc.b_leaves.resize(self.total_b_len, 0.0);
        sc.b_leaves[..self.total_b_len].copy_from_slice(&self.const_b_leaves);
        sc.p_hub.resize(h * h, 0.0);
        sc.p_hub[..h * h].copy_from_slice(&self.const_p_hub);
        sc.b_hub.resize(h, 0.0);
        sc.b_hub[..h].copy_from_slice(&self.const_b_hub);

        let mut c_scalar = self.const_c_scalar;
        let mut h_std = [0.0_f64; MAX_ARROWHEAD_HUB];
        let mut l_std = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for m in &self.compiled_members {
            let (alpha, inv_s, s) = if m.sigma_idx == u32::MAX {
                (-HALF_LN_2PI * m.mult, 1.0, 1.0)
            } else {
                let si = m.sigma_idx as usize;
                (sc.sig_alpha[si] * m.mult, sc.sig_inv_s[si], sc.sig_s[si])
            };
            let r_std = scale_by_sigma(vals[m.r0_val as usize], inv_s, s);
            if !r_std.is_finite() {
                return Ok(FastEval::Fallback);
            }
            let b_mult = -m.mult * r_std;
            c_scalar += alpha - 0.5 * m.mult * r_std * r_std;

            let hl0 = m.hub_start as usize;
            let n_hub = m.hub_len as usize;
            let h_locs = &self.hub_term_locals[hl0..hl0 + n_hub];
            let h_vals = &self.hub_term_vals[hl0..hl0 + n_hub];
            for a in 0..n_hub {
                let cs = scale_by_sigma(vals[h_vals[a] as usize], inv_s, s);
                if !cs.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                h_std[a] = cs;
            }
            for a in 0..n_hub {
                let h1 = h_locs[a] as usize;
                let c1 = h_std[a];
                let g1 = m.mult * c1;
                sc.b_hub[h1] += b_mult * c1;
                let p_row = h1 * h;
                sc.p_hub[p_row + h1] += g1 * c1;
                for b in (a + 1)..n_hub {
                    let h2 = h_locs[b] as usize;
                    let prod = g1 * h_std[b];
                    sc.p_hub[p_row + h2] += prod;
                    sc.p_hub[h2 * h + h1] += prod;
                }
            }

            let ll0 = m.leaf_start as usize;
            let n_leaf = m.leaf_len as usize;
            if n_leaf == 1 {
                let bi = m.leaf_block as usize;
                let r1 = self.leaf_term_locals[ll0] as usize;
                let cl = scale_by_sigma(vals[self.leaf_term_vals[ll0] as usize], inv_s, s);
                if !cl.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let gl = m.mult * cl;
                let bd = self.leaf_dims[bi];
                sc.b_leaves[self.leaf_b_off[bi] + r1] += b_mult * cl;
                sc.d_mats[self.leaf_d_off[bi] + r1 * bd + r1] += gl * cl;
                if n_hub > 0 {
                    let c_base = self.leaf_c_off[bi] + r1 * h;
                    for a in 0..n_hub {
                        sc.c_mats[c_base + h_locs[a] as usize] += gl * h_std[a];
                    }
                }
            } else if n_leaf > 1 {
                let bi = m.leaf_block as usize;
                let bd = self.leaf_dims[bi];
                let d_off = self.leaf_d_off[bi];
                let c_off = self.leaf_c_off[bi];
                let b_off = self.leaf_b_off[bi];
                let l_locs = &self.leaf_term_locals[ll0..ll0 + n_leaf];
                let l_vals = &self.leaf_term_vals[ll0..ll0 + n_leaf];
                for a in 0..n_leaf {
                    let cs = scale_by_sigma(vals[l_vals[a] as usize], inv_s, s);
                    if !cs.is_finite() {
                        return Ok(FastEval::Fallback);
                    }
                    l_std[a] = cs;
                }
                for a in 0..n_leaf {
                    let r1 = l_locs[a] as usize;
                    let c1 = l_std[a];
                    let g1 = m.mult * c1;
                    sc.b_leaves[b_off + r1] += b_mult * c1;
                    let d_row = d_off + r1 * bd;
                    sc.d_mats[d_row + r1] += g1 * c1;
                    for b in (a + 1)..n_leaf {
                        let r2 = l_locs[b] as usize;
                        let prod = g1 * l_std[b];
                        sc.d_mats[d_row + r2] += prod;
                        sc.d_mats[d_off + r2 * bd + r1] += prod;
                    }
                    if n_hub > 0 {
                        let c_row = c_off + r1 * h;
                        for b in 0..n_hub {
                            sc.c_mats[c_row + h_locs[b] as usize] += g1 * h_std[b];
                        }
                    }
                }
            }
        }

        if !err_on_nonpos_sigma && !c_scalar.is_finite() {
            return Ok(FastEval::Ok(None));
        }

        sc.y_mats.resize(self.total_c_len, 0.0);
        sc.u_leaves.resize(self.total_b_len, 0.0);
        sc.u_leaves[..self.total_b_len].copy_from_slice(&sc.b_leaves[..self.total_b_len]);
        sc.s_hub.resize(h * h, 0.0);
        sc.s_hub[..h * h].copy_from_slice(&sc.p_hub[..h * h]);
        let mut p_hub_diag_max = [1.0_f64; MAX_ARROWHEAD_HUB];
        for i in 0..h {
            p_hub_diag_max[i] = sc.p_hub[i * h + i].abs().max(1.0);
        }

        let mut log_det = 0.0_f64;
        let mut quad = 0.0_f64;
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &mut sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &mut sc.u_leaves[b_off..b_off + bd];
            if bd == 1 {
                let d00 = l_slice[0];
                if !(d00 > 0.0 && d00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive leaf precision in dynamic block arrowhead".into(),
                    ));
                }
                let l00 = d00.sqrt();
                l_slice[0] = l00;
                let inv_l00 = 1.0 / l00;
                log_det += 2.0 * l00.ln();
                let u0 = u_slice[0] * inv_l00;
                u_slice[0] = u0;
                quad += u0 * u0;
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &sc.c_mats[c_off..c_off + h];
                    let y_slice = &mut sc.y_mats[c_off..c_off + h];
                    for col in 0..h {
                        let yk = c_slice[col] * inv_l00;
                        y_slice[col] = yk;
                        sc.b_hub[col] -= yk * u0;
                    }
                    for r in 0..h {
                        let yr = y_slice[r];
                        let row_off = r * h;
                        for col in 0..=r {
                            sc.s_hub[row_off + col] -= yr * y_slice[col];
                        }
                    }
                }
            } else {
                let mut d_diag_max = [1.0_f64; MAX_ARROWHEAD_BLOCK];
                for r in 0..bd {
                    d_diag_max[r] = l_slice[r * bd + r].abs().max(1.0);
                }
                if linalg::cholesky_f64(l_slice, bd).is_err() {
                    return Ok(FastEval::Fallback);
                }
                for r in 0..bd {
                    let lr = l_slice[r * bd + r];
                    if !lr.is_finite() || lr * lr <= 1e-12 * d_diag_max[r] {
                        return Ok(FastEval::Fallback);
                    }
                    log_det += 2.0 * lr.ln();
                }
                linalg::solve_lower(l_slice, bd, u_slice);
                for &u_i in u_slice.iter() {
                    quad += u_i * u_i;
                }
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let c_slice = &sc.c_mats[c_off..c_off + bd * h];
                    let y_slice = &mut sc.y_mats[c_off..c_off + bd * h];
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = c_slice[r * h + col];
                        }
                        linalg::solve_lower(l_slice, bd, &mut col_buf[..bd]);
                        let mut dot_u = 0.0;
                        for r in 0..bd {
                            let v = col_buf[r];
                            y_slice[r * h + col] = v;
                            dot_u += v * u_slice[r];
                        }
                        sc.b_hub[col] -= dot_u;
                    }
                    for r in 0..h {
                        let row_off = r * h;
                        for col in 0..=r {
                            let mut s_acc = 0.0;
                            for k in 0..bd {
                                s_acc += y_slice[k * h + r] * y_slice[k * h + col];
                            }
                            sc.s_hub[row_off + col] -= s_acc;
                        }
                    }
                }
            }
        }

        if h > 0 {
            // #391 Schur SPD cancellation guard: fall back cleanly before Cholesky or RNG.
            for r in 0..h {
                for col in (r + 1)..h {
                    sc.s_hub[r * h + col] = sc.s_hub[col * h + r];
                }
                let dv = sc.s_hub[r * h + r];
                if !dv.is_finite() || dv <= 1e-12 * p_hub_diag_max[r] {
                    return Ok(FastEval::Fallback);
                }
            }
            if linalg::cholesky_f64(&mut sc.s_hub[..h * h], h).is_err() {
                return Ok(FastEval::Fallback);
            }
            for i in 0..h {
                let lh = sc.s_hub[i * h + i];
                if !lh.is_finite() || lh * lh <= 1e-12 * p_hub_diag_max[i] {
                    return Ok(FastEval::Fallback);
                }
                log_det += 2.0 * lh.ln();
            }
            linalg::solve_lower(&sc.s_hub[..h * h], h, &mut sc.b_hub[..h]);
            for &u_i in &sc.b_hub[..h] {
                quad += u_i * u_i;
            }
        }

        Ok(FastEval::Ok(Some((c_scalar, log_det, quad))))
    }

    /// Value-only `f64` evaluation using the exact same compiled `Program`, pre-hoisted constant
    /// buffers, standardized scale arithmetic, and branchless arrowhead Schur algebra as
    /// [`Self::eval_val_grad_with_scratch`] so `eval_log_density` and `eval_log_density_grad`
    /// are bit-for-bit identical.
    fn eval_val_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            match self.assemble_and_factor_f64::<false>(src, sc, false)? {
                FastEval::Fallback => Ok(FastEval::Fallback),
                FastEval::Ok(None) => Ok(FastEval::Ok(f64::NEG_INFINITY)),
                FastEval::Ok(Some((c_scalar, log_det, quad))) => {
                    #[allow(clippy::cast_precision_loss)]
                    let value =
                        c_scalar + 0.5 * quad + (self.dim as f64) * HALF_LN_2PI - 0.5 * log_det;
                    Ok(FastEval::Ok(value))
                }
            }
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let mut grads = FastSlotGrads::new();
        match self.eval_val_grad_into(src, &mut grads)? {
            FastEval::Ok(v) => Ok(FastEval::Ok((v, grads))),
            FastEval::Fallback => Ok(FastEval::Fallback),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_into<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            self.eval_val_grad_with_scratch(src, sc, grads)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_val_grad_with_scratch<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        sc: &mut DynamicArrowScratch,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let h = self.h_dim;

        let (c_scalar, log_det, quad) =
            match self.assemble_and_factor_f64::<true>(src, sc, false)? {
                FastEval::Fallback => return Ok(FastEval::Fallback),
                FastEval::Ok(None) => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
                FastEval::Ok(Some(t)) => t,
            };

        sc.w_hub.resize(h, 0.0);
        sc.sigma_hub.resize(h * h, 0.0);
        if h > 0 {
            sc.w_hub[..h].copy_from_slice(&sc.b_hub[..h]);
            linalg::solve_upper_t(&sc.s_hub[..h * h], h, &mut sc.w_hub[..h]);
            linalg::chol_inverse_sym(&sc.s_hub[..h * h], h, &mut sc.sigma_hub[..h * h]);
        }

        #[allow(clippy::cast_precision_loss)]
        let value = c_scalar + 0.5 * quad + (d as f64) * HALF_LN_2PI - 0.5 * log_det;

        // Compute exact conditional mean `w` and Takahashi/Schur selected inverse blocks
        // `(P^{-1})_{HH} = sigma_hub`, `(P^{-1})_{jH} = sigma_jh`, `(P^{-1})_{jj} = sigma_jj`.
        sc.w_full.resize(d, 0.0);
        for (hi, &hc) in self.hub_coords.iter().enumerate() {
            sc.w_full[hc] = sc.w_hub[hi];
        }
        sc.k_mats.resize(self.total_c_len, 0.0);
        sc.sigma_jh.resize(self.total_c_len, 0.0);
        sc.sigma_jj.resize(self.total_d_len, 0.0);
        let mut d_inv_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK * MAX_ARROWHEAD_BLOCK];
        let mut col_buf = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &sc.u_leaves[b_off..b_off + bd];
            let sjj_slice = &mut sc.sigma_jj[d_off..d_off + bd * bd];
            if bd == 1 {
                let l00 = l_slice[0];
                let inv_l00 = 1.0 / l00;
                let inv_d00 = inv_l00 * inv_l00;
                let mut rhs = u_slice[0];
                let mut extra_var = 0.0;
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + h];
                    let k_slice = &mut sc.k_mats[c_off..c_off + h];
                    let sjh_slice = &mut sc.sigma_jh[c_off..c_off + h];
                    for col in 0..h {
                        rhs -= y_slice[col] * sc.w_hub[col];
                        k_slice[col] = y_slice[col] * inv_l00;
                    }
                    for col in 0..h {
                        let sh_col = &sc.sigma_hub[col * h..(col + 1) * h];
                        let mut acc = 0.0;
                        for r in 0..h {
                            acc += k_slice[r] * sh_col[r];
                        }
                        sjh_slice[col] = -acc;
                        extra_var += acc * k_slice[col];
                    }
                }
                sc.w_full[self.leaf_blocks[bi][0]] = rhs * inv_l00;
                sjj_slice[0] = inv_d00 + extra_var;
            } else {
                let mut wj = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                wj[..bd].copy_from_slice(u_slice);
                linalg::chol_inverse_sym(l_slice, bd, &mut d_inv_buf[..bd * bd]);
                sjj_slice.copy_from_slice(&d_inv_buf[..bd * bd]);
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + bd * h];
                    let k_slice = &mut sc.k_mats[c_off..c_off + bd * h];
                    let sjh_slice = &mut sc.sigma_jh[c_off..c_off + bd * h];
                    for r in 0..bd {
                        let mut yw = 0.0;
                        for col in 0..h {
                            yw += y_slice[r * h + col] * sc.w_hub[col];
                        }
                        wj[r] -= yw;
                    }
                    for col in 0..h {
                        for r in 0..bd {
                            col_buf[r] = y_slice[r * h + col];
                        }
                        linalg::solve_upper_t(l_slice, bd, &mut col_buf[..bd]);
                        for r in 0..bd {
                            k_slice[r * h + col] = col_buf[r];
                        }
                    }
                    for r in 0..bd {
                        for col in 0..h {
                            let sh_col = &sc.sigma_hub[col * h..(col + 1) * h];
                            let mut acc = 0.0;
                            for p in 0..h {
                                acc += k_slice[r * h + p] * sh_col[p];
                            }
                            sjh_slice[r * h + col] = -acc;
                        }
                    }
                    for r1 in 0..bd {
                        for r2 in 0..=r1 {
                            let mut acc = 0.0;
                            for col in 0..h {
                                acc -= sjh_slice[r1 * h + col] * k_slice[r2 * h + col];
                            }
                            sjj_slice[r1 * bd + r2] += acc;
                            if r1 != r2 {
                                sjj_slice[r2 * bd + r1] += acc;
                            }
                        }
                    }
                }
                linalg::solve_upper_t(l_slice, bd, &mut wj[..bd]);
                for (li, &c) in self.leaf_blocks[bi].iter().enumerate() {
                    sc.w_full[c] = wj[li];
                }
            }
        }

        // Seed standardized Fisher-identity adjoints directly into the shared Program's adjoint
        // buffer, then run ONE SIMD-batched reverse pass back to `used_slots`.
        let n_sig = self.unique_sigma_vals.len();
        self.program.clear_adjoints(&mut sc.prog_scratch);
        sc.sig_d_log_s.resize(n_sig, 0.0);
        sc.sig_d_log_s[..n_sig].fill(0.0);

        let vals = &sc.prog_scratch.vals;
        let adj = &mut sc.prog_scratch.adj;
        let w_full = &sc.w_full[..d];
        let sigma_hub = &sc.sigma_hub[..h * h];
        let sigma_jh = &sc.sigma_jh[..self.total_c_len];
        let sigma_jj = &sc.sigma_jj[..self.total_d_len];
        let leaf_dims = &self.leaf_dims;
        let leaf_d_off = &self.leaf_d_off;
        let leaf_c_off = &self.leaf_c_off;
        let mut h_std = [0.0_f64; MAX_ARROWHEAD_HUB];
        let mut l_std = [0.0_f64; MAX_ARROWHEAD_BLOCK];

        for m in &self.compiled_members {
            let (inv_s, s) = if m.sigma_idx == u32::MAX {
                (1.0, 1.0)
            } else {
                let si = m.sigma_idx as usize;
                (sc.sig_inv_s[si], sc.sig_s[si])
            };
            let r_std = scale_by_sigma(vals[m.r0_val as usize], inv_s, s);
            let ll0 = m.leaf_start as usize;
            let n_leaf = m.leaf_len as usize;
            let hl0 = m.hub_start as usize;
            let n_hub = m.hub_len as usize;
            let h_coords = &self.hub_term_coords[hl0..hl0 + n_hub];
            let h_locs = &self.hub_term_locals[hl0..hl0 + n_hub];
            let h_vals = &self.hub_term_vals[hl0..hl0 + n_hub];

            let mut z_mu = r_std;
            for a in 0..n_hub {
                let cs = scale_by_sigma(vals[h_vals[a] as usize], inv_s, s);
                h_std[a] = cs;
                z_mu += cs * w_full[h_coords[a] as usize];
            }

            let mut q_std = 0.0_f64;
            if n_leaf == 1 {
                let bi = m.leaf_block as usize;
                let r1 = self.leaf_term_locals[ll0] as usize;
                let c_leaf = scale_by_sigma(vals[self.leaf_term_vals[ll0] as usize], inv_s, s);
                let w_leaf = w_full[self.leaf_term_coords[ll0] as usize];
                z_mu += c_leaf * w_leaf;
                let jj_val = sigma_jj[leaf_d_off[bi] + r1 * leaf_dims[bi] + r1];
                let jh_row = leaf_c_off[bi] + r1 * h;
                let mut sc_leaf = jj_val * c_leaf;
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let sjh_v = sigma_jh[jh_row + h1];
                    sc_leaf += sjh_v * ch;
                    let mut sc_h = sjh_v * c_leaf;
                    let hh_row = h1 * h;
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
                q_std += c_leaf * sc_leaf;
                adj[self.leaf_term_vals[ll0] as usize] -=
                    m.mult * scale_by_sigma(z_mu * w_leaf + sc_leaf, inv_s, s);
            } else if n_leaf == 0 {
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let hh_row = h1 * h;
                    let mut sc_h = 0.0_f64;
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
            } else {
                let bi = m.leaf_block as usize;
                let bd = leaf_dims[bi];
                let d_off = leaf_d_off[bi];
                let c_off = leaf_c_off[bi];
                let l_coords = &self.leaf_term_coords[ll0..ll0 + n_leaf];
                let l_locs = &self.leaf_term_locals[ll0..ll0 + n_leaf];
                let l_vals = &self.leaf_term_vals[ll0..ll0 + n_leaf];
                for a in 0..n_leaf {
                    let cs = scale_by_sigma(vals[l_vals[a] as usize], inv_s, s);
                    l_std[a] = cs;
                    z_mu += cs * w_full[l_coords[a] as usize];
                }
                for a in 0..n_leaf {
                    let r1 = l_locs[a] as usize;
                    let c1 = l_std[a];
                    let jj_row = d_off + r1 * bd;
                    let jh_row = c_off + r1 * h;
                    let mut sc_l = 0.0_f64;
                    for b in 0..n_leaf {
                        sc_l += sigma_jj[jj_row + l_locs[b] as usize] * l_std[b];
                    }
                    for b in 0..n_hub {
                        sc_l += sigma_jh[jh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += c1 * sc_l;
                    adj[l_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[l_coords[a] as usize] + sc_l, inv_s, s);
                }
                for a in 0..n_hub {
                    let h1 = h_locs[a] as usize;
                    let ch = h_std[a];
                    let hh_row = h1 * h;
                    let mut sc_h = 0.0_f64;
                    for b in 0..n_leaf {
                        let r2 = l_locs[b] as usize;
                        sc_h += sigma_jh[c_off + r2 * h + h1] * l_std[b];
                    }
                    for b in 0..n_hub {
                        sc_h += sigma_hub[hh_row + h_locs[b] as usize] * h_std[b];
                    }
                    q_std += ch * sc_h;
                    adj[h_vals[a] as usize] -= m.mult
                        * scale_by_sigma(z_mu * w_full[h_coords[a] as usize] + sc_h, inv_s, s);
                }
            }
            adj[m.r0_val as usize] -= m.mult * scale_by_sigma(z_mu, inv_s, s);
            if m.sigma_idx != u32::MAX {
                let si = m.sigma_idx as usize;
                sc.sig_d_log_s[si] += m.mult * (z_mu * z_mu + q_std - 1.0);
            }
        }

        for (si, &s_val) in self.unique_sigma_vals.iter().enumerate() {
            adj[s_val as usize] +=
                scale_by_sigma(sc.sig_d_log_s[si], sc.sig_inv_s[si], sc.sig_s[si]);
        }

        self.program.reverse(&mut sc.prog_scratch);
        let slot_adjs = &sc.prog_scratch.adj[..self.used_slots.len()];
        for (&gs, &g) in self.used_slots.iter().zip(slot_adjs) {
            grads.add_grad(gs, g);
        }
        Ok(FastEval::Ok(value))
    }

    fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_dyn_arrow_scratch(self.program.id(), |sc| {
            self.sample_conditional_with_scratch(src, rng, sc)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn sample_conditional_with_scratch(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
        sc: &mut DynamicArrowScratch,
    ) -> IrResult<FastEval<Vec<f64>>> {
        let d = self.dim;
        let h = self.h_dim;

        // Shared range-safe standardized assembly + leaf Cholesky + #391 hub Schur cancellation
        // guard, all completed BEFORE consuming any RNG.
        match self.assemble_and_factor_f64::<false>(src, sc, true)? {
            FastEval::Fallback => return Ok(FastEval::Fallback),
            FastEval::Ok(None) => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid precision in dynamic block arrowhead conditional sample".into(),
                ));
            }
            FastEval::Ok(Some(_)) => {}
        }

        sc.w_hub.resize(h, 0.0);
        if h > 0 {
            for i in 0..h {
                sc.w_hub[i] = sc.b_hub[i] + rng.normal_f64();
            }
            linalg::solve_upper_t(&sc.s_hub[..h * h], h, &mut sc.w_hub[..h]);
        }

        let mut out = vec![0.0_f64; d];
        for (hi, &hc) in self.hub_coords.iter().enumerate() {
            out[hc] = sc.w_hub[hi];
        }
        for bi in 0..self.leaf_blocks.len() {
            let bd = self.leaf_dims[bi];
            let d_off = self.leaf_d_off[bi];
            let b_off = self.leaf_b_off[bi];
            let l_slice = &sc.d_mats[d_off..d_off + bd * bd];
            let u_slice = &sc.u_leaves[b_off..b_off + bd];
            if bd == 1 {
                let mut rhs = u_slice[0] + rng.normal_f64();
                if h > 0 {
                    let c_off = self.leaf_c_off[bi];
                    let y_slice = &sc.y_mats[c_off..c_off + h];
                    for col in 0..h {
                        rhs -= y_slice[col] * sc.w_hub[col];
                    }
                }
                out[self.leaf_blocks[bi][0]] = rhs / l_slice[0];
            } else {
                let mut rhs = [0.0_f64; MAX_ARROWHEAD_BLOCK];
                for r in 0..bd {
                    let mut v = u_slice[r] + rng.normal_f64();
                    if h > 0 {
                        let c_off = self.leaf_c_off[bi];
                        let y_slice = &sc.y_mats[c_off..c_off + bd * h];
                        for col in 0..h {
                            v -= y_slice[r * h + col] * sc.w_hub[col];
                        }
                    }
                    rhs[r] = v;
                }
                linalg::solve_upper_t(l_slice, bd, &mut rhs[..bd]);
                for (li, &c) in self.leaf_blocks[bi].iter().enumerate() {
                    out[c] = rhs[li];
                }
            }
        }
        Ok(FastEval::Ok(out))
    }
}

// ---------------------------------------------------------------------------------------
// Unified compiled fast-path dispatch + lock-free thread-local + shared cache
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum CompiledFastPathInner {
    SpectralTwoGroup(Box<SpectralTwoGroup>),
    BlockArrowhead(BlockArrowhead),
    MultiGroup(HoistedMultiGroup),
    DynamicBlockArrowhead(Box<DynamicBlockArrowhead>),
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledFastPath(CompiledFastPathInner);

impl CompiledFastPath {
    const fn kind_name(&self) -> &'static str {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(_) => "spectral_2group",
            CompiledFastPathInner::BlockArrowhead(_) => "block_arrowhead",
            CompiledFastPathInner::MultiGroup(_) => "multigroup_hoisted",
            CompiledFastPathInner::DynamicBlockArrowhead(_) => "dynamic_block_arrowhead",
        }
    }

    pub(crate) fn compile(spec: &GaussianMarginalSpec) -> Option<Self> {
        if let Some(form) = extract_hoisted_form(spec) {
            let any_coord_scales = form.groups.iter().any(|g| !g.coord_scales.is_empty());
            // Priority:
            // 1. Spectral 2-Group when K == 2 (and d <= 256, constant design).
            // 2. Block-Arrowhead Schur when leaf blocks b_j <= 8 and hub H <= 16 (constant design).
            // 3. Pre-Hoisted Multi-Group (constant design or per-coord parameter-scaled).
            if !any_coord_scales {
                if form.groups.len() == 2
                    && form.dim <= 256
                    && let Some(sp) = try_build_spectral(&form)
                {
                    return Some(Self(CompiledFastPathInner::SpectralTwoGroup(Box::new(sp))));
                }
                if let Some(ba) = try_build_block_arrowhead(&form) {
                    return Some(Self(CompiledFastPathInner::BlockArrowhead(ba)));
                }
            }
            if let Some(mg) = build_multigroup(form) {
                return Some(Self(CompiledFastPathInner::MultiGroup(mg)));
            }
        }
        // 4. Dynamic Block-Arrowhead Schur (general dynamically-parameterized blocks with
        //    leaf blocks b_j <= 8 and hubs H <= 16, including small blocks d <= 8 with H == 0).
        try_build_dynamic_block_arrowhead(spec)
            .map(|dba| Self(CompiledFastPathInner::DynamicBlockArrowhead(Box::new(dba))))
    }

    fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.eval_generic(src),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.eval_generic(src),
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_generic(src),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_generic(src),
        }
    }

    fn eval_val_grad(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.eval_val_grad(src),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.eval_val_grad(src),
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_val_grad(src),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_val_grad(src),
        }
    }

    /// Evaluate marginal log-density and accumulate constrained-slot gradients directly into
    /// `slot_grad` without intermediate [`FastSlotGrads`] allocation.
    pub(crate) fn eval_val_grad_into(
        &self,
        src: &dyn SlotSource<f64>,
        slot_grad: &mut [f64],
    ) -> IrResult<FastEval<f64>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => match sp.eval_val_grad(src)? {
                FastEval::Ok((v, grads)) => {
                    grads.scatter_into(slot_grad);
                    Ok(FastEval::Ok(v))
                }
                FastEval::Fallback => Ok(FastEval::Fallback),
            },
            CompiledFastPathInner::BlockArrowhead(ba) => match ba.eval_val_grad(src)? {
                FastEval::Ok((v, grads)) => {
                    grads.scatter_into(slot_grad);
                    Ok(FastEval::Ok(v))
                }
                FastEval::Fallback => Ok(FastEval::Fallback),
            },
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_val_grad_into(src, slot_grad),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => {
                dba.eval_val_grad_into(src, slot_grad)
            }
        }
    }

    /// Evaluate marginal log-density in `f64` via the compiled fast path (bit-identical to
    /// [`Self::eval_val_grad_into`]).
    pub(crate) fn eval_val_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        match &self.0 {
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_val_f64(src),
            _ => self.eval_generic(src),
        }
    }

    pub(crate) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.sample_conditional(src, rng),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.sample_conditional(src, rng),
            CompiledFastPathInner::MultiGroup(mg) => mg.sample_conditional(src, rng),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.sample_conditional(src, rng),
        }
    }
}

/// Complete 128-bit content hash (no pointer addresses, no sampling).
/// Used as a fast pre-filter before exact bit-level full structural equality verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SpecHash128 {
    h1: u64,
    h2: u64,
}

#[inline]
fn mix64(h: &mut u64, x: u64) {
    *h ^= x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    *h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
}

#[inline]
fn mix64_alt(h: &mut u64, x: u64) {
    *h ^= x.wrapping_add(0x517C_C1B7_2722_0A95);
    *h = h.rotate_right(31).wrapping_mul(0xBF58_476D_1CE4_E5B9);
}

#[inline]
fn mix_f64_slice(xs: &[f64], h1: &mut u64, h2: &mut u64) {
    mix64(h1, xs.len() as u64);
    mix64_alt(h2, xs.len() as u64);
    for &x in xs {
        let bits = x.to_bits();
        mix64(h1, bits);
        mix64_alt(h2, bits);
    }
}

#[inline]
fn f64_bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

#[inline]
fn f64_slice_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
}

fn tnode_bits_eq(a: &TNode, b: &TNode) -> bool {
    match (*a, *b) {
        (TNode::Const(x), TNode::Const(y)) => f64_bits_eq(x, y),
        (TNode::Slot(x), TNode::Slot(y)) => x == y,
        (TNode::Hole, TNode::Hole) => true,
        (TNode::Un(op1, a1), TNode::Un(op2, a2)) => op1 == op2 && a1 == a2,
        (TNode::Bin(op1, a1, b1), TNode::Bin(op2, a2, b2)) => op1 == op2 && a1 == a2 && b1 == b2,
        _ => false,
    }
}

fn affine_eq(a: &crate::graph::AffineForm, b: &crate::graph::AffineForm) -> bool {
    a.offset == b.offset && a.terms == b.terms
}

fn scalar_family_bits_eq(a: &ScalarFamily, b: &ScalarFamily) -> bool {
    match (a, b) {
        (ScalarFamily::Normal, ScalarFamily::Normal)
        | (ScalarFamily::StdNormal, ScalarFamily::StdNormal) => true,
        (
            ScalarFamily::Wiener {
                rt: rt1,
                boundary: b1,
            },
            ScalarFamily::Wiener {
                rt: rt2,
                boundary: b2,
            },
        ) => f64_bits_eq(*rt1, *rt2) && b1 == b2,
        _ => false,
    }
}

fn member_form_bits_eq(a: &MemberForm, b: &MemberForm) -> bool {
    match (a, b) {
        (MemberForm::Scalar { r: r1, family: f1 }, MemberForm::Scalar { r: r2, family: f2 }) => {
            affine_eq(r1, r2) && scalar_family_bits_eq(f1, f2)
        }
        (MemberForm::LinearGaussian { cols: c1 }, MemberForm::LinearGaussian { cols: c2 }) => {
            c1 == c2
        }
        (MemberForm::Mvn { r: r1 }, MemberForm::Mvn { r: r2 }) => {
            r1.len() == r2.len() && r1.iter().zip(r2).all(|(x, y)| affine_eq(x, y))
        }
        _ => false,
    }
}

fn factor_kind_bits_eq(a: &FactorKind, b: &FactorKind) -> bool {
    match (a, b) {
        (FactorKind::Normal, FactorKind::Normal)
        | (FactorKind::StdNormal, FactorKind::StdNormal) => true,
        (
            FactorKind::WienerFirstPassage {
                rt: rt1,
                boundary: b1,
            },
            FactorKind::WienerFirstPassage {
                rt: rt2,
                boundary: b2,
            },
        ) => f64_bits_eq(*rt1, *rt2) && b1 == b2,
        (FactorKind::LinearGaussian(l1), FactorKind::LinearGaussian(l2)) => {
            l1.n == l2.n
                && l1.p == l2.p
                && l1.offset == l2.offset
                && l1.noise == l2.noise
                && f64_slice_bits_eq(&l1.y, &l2.y)
                && f64_slice_bits_eq(&l1.design, &l2.design)
                && match (&l1.hoisted, &l2.hoisted) {
                    (None, None) => true,
                    (Some(h1), Some(h2)) => {
                        f64_slice_bits_eq(&h1.gram, &h2.gram)
                            && f64_slice_bits_eq(&h1.aty, &h2.aty)
                            && f64_slice_bits_eq(&h1.at1, &h2.at1)
                            && f64_bits_eq(h1.yty, h2.yty)
                            && f64_bits_eq(h1.sum_y, h2.sum_y)
                    }
                    _ => false,
                }
        }
        (FactorKind::MultiNormalPrec(m1), FactorKind::MultiNormalPrec(m2)) => {
            m1.d == m2.d
                && match (&m1.prec, &m2.prec) {
                    (PrecisionKind::Diagonal, PrecisionKind::Diagonal) => true,
                    (
                        PrecisionKind::DenseScaled {
                            q0: q1,
                            log_det_q0: l1,
                        },
                        PrecisionKind::DenseScaled {
                            q0: q2,
                            log_det_q0: l2,
                        },
                    ) => f64_bits_eq(*l1, *l2) && f64_slice_bits_eq(q1, q2),
                    (
                        PrecisionKind::SemiDefiniteScaled {
                            q0: q1,
                            rank: r1,
                            log_pdet_q0: l1,
                        },
                        PrecisionKind::SemiDefiniteScaled {
                            q0: q2,
                            rank: r2,
                            log_pdet_q0: l2,
                        },
                    ) => r1 == r2 && f64_bits_eq(*l1, *l2) && f64_slice_bits_eq(q1, q2),
                    _ => false,
                }
        }
        (FactorKind::AggregatedCell(a1), FactorKind::AggregatedCell(a2)) => {
            a1.count == a2.count
                && a1.member.args == a2.member.args
                && a1.member.tape.nodes.len() == a2.member.tape.nodes.len()
                && a1
                    .member
                    .tape
                    .nodes
                    .iter()
                    .zip(&a2.member.tape.nodes)
                    .all(|(x, y)| tnode_bits_eq(x, y))
                && factor_kind_bits_eq(&a1.member.kind, &a2.member.kind)
        }
        // Conservative miss for any unexpected member factor kind.
        _ => false,
    }
}

/// Exact bit-level structural equality across every field that influences `CompiledFastPath`.
fn spec_structurally_eq(a: &GaussianMarginalSpec, b: &GaussianMarginalSpec) -> bool {
    if a.dim != b.dim
        || a.hoisted != b.hoisted
        || a.members.len() != b.members.len()
        || a.forms.len() != b.forms.len()
    {
        return false;
    }
    for (fa, fb) in a.forms.iter().zip(&b.forms) {
        if !member_form_bits_eq(fa, fb) {
            return false;
        }
    }
    for (ma, mb) in a.members.iter().zip(&b.members) {
        if ma.args != mb.args
            || ma.tape.nodes.len() != mb.tape.nodes.len()
            || !ma
                .tape
                .nodes
                .iter()
                .zip(&mb.tape.nodes)
                .all(|(x, y)| tnode_bits_eq(x, y))
            || !factor_kind_bits_eq(&ma.kind, &mb.kind)
        {
            return false;
        }
    }
    true
}

fn hash_member_full(m: &FactorNode, form: &MemberForm, h1: &mut u64, h2: &mut u64) {
    mix64(h1, m.args.len() as u64);
    for &a in &m.args {
        mix64(h1, u64::from(a));
    }
    mix64_alt(h2, m.tape.nodes.len() as u64);
    for node in &m.tape.nodes {
        match *node {
            TNode::Const(v) => {
                let bits = v.to_bits();
                mix64(h1, bits ^ 0x0101_0000);
                mix64_alt(h2, bits);
            }
            TNode::Slot(s) => {
                mix64(h1, (s as u64) ^ 0x1111_0000);
                mix64_alt(h2, s as u64);
            }
            TNode::Hole => {
                mix64(h1, 0x2222_0000);
                mix64_alt(h2, 0x2222_0000);
            }
            TNode::Un(op, a) => {
                let (tag, extra): (u64, u64) = match op {
                    UnOp::Neg => (1, 0),
                    UnOp::Abs => (2, 0),
                    UnOp::Exp => (3, 0),
                    UnOp::Ln => (4, 0),
                    UnOp::Sqrt => (5, 0),
                    UnOp::Square => (6, 0),
                    UnOp::Recip => (7, 0),
                    UnOp::Sin => (8, 0),
                    UnOp::Cos => (9, 0),
                    UnOp::Atan => (10, 0),
                    UnOp::Ln1p => (11, 0),
                    UnOp::Expm1 => (12, 0),
                    UnOp::Softplus => (13, 0),
                    UnOp::Sigmoid => (14, 0),
                    UnOp::LogSigmoid => (15, 0),
                    UnOp::Erf => (16, 0),
                    UnOp::NormalLcdf => (17, 0),
                    UnOp::NormalLccdf => (18, 0),
                    UnOp::Lgamma => (19, 0),
                    UnOp::PowI(n) => (20, u64::from(n.cast_unsigned())),
                    UnOp::AssertPosFinite => (21, 0),
                    UnOp::Log1pSq => (22, 0),
                    UnOp::BesselIve(n) => (23, u64::from(n.cast_unsigned())),
                };
                let v = (tag << 32) | u64::from(a) | 0x3333_0000_0000_0000;
                mix64(h1, v);
                mix64_alt(h2, extra ^ v);
            }
            TNode::Bin(op, a, b) => {
                let v = ((op as u64) << 40) | (u64::from(a) << 20) | u64::from(b);
                mix64(h1, v);
                mix64_alt(h2, v);
            }
        }
    }
    match &m.kind {
        FactorKind::Normal => mix64(h1, 0xA001),
        FactorKind::StdNormal => mix64(h1, 0xA002),
        FactorKind::WienerFirstPassage { rt, boundary } => {
            mix64(h1, 0xA003);
            mix64(h1, rt.to_bits());
            mix64_alt(h2, *boundary as u64);
        }
        FactorKind::LinearGaussian(lg) => {
            mix64(h1, 0xA004);
            mix64(h1, lg.n as u64);
            mix64_alt(h2, lg.p as u64);
            mix64(h1, lg.offset as u64);
            mix64_alt(h2, lg.noise as u64);
            mix_f64_slice(&lg.y, h1, h2);
            mix_f64_slice(&lg.design, h1, h2);
            if let Some(h) = &lg.hoisted {
                mix64(h1, 1);
                mix_f64_slice(&h.gram, h1, h2);
                mix_f64_slice(&h.aty, h1, h2);
                mix_f64_slice(&h.at1, h1, h2);
                mix64(h1, h.yty.to_bits());
                mix64_alt(h2, h.sum_y.to_bits());
            } else {
                mix64(h1, 0);
            }
        }
        FactorKind::MultiNormalPrec(mv) => {
            mix64(h1, 0xA005);
            mix64(h1, mv.d as u64);
            match &mv.prec {
                PrecisionKind::Diagonal => mix64_alt(h2, 1),
                PrecisionKind::DenseScaled { q0, log_det_q0 } => {
                    mix64_alt(h2, 2);
                    mix64(h1, log_det_q0.to_bits());
                    mix_f64_slice(q0, h1, h2);
                }
                PrecisionKind::SemiDefiniteScaled {
                    q0,
                    rank,
                    log_pdet_q0,
                } => {
                    mix64_alt(h2, 3);
                    mix64(h1, *rank as u64);
                    mix64_alt(h2, log_pdet_q0.to_bits());
                    mix_f64_slice(q0, h1, h2);
                }
            }
        }
        FactorKind::AggregatedCell(cell) => {
            mix64(h1, 0xA006);
            mix64_alt(h2, cell.count);
            hash_member_full(&cell.member, form, h1, h2);
        }
        _ => mix64(h1, 0xAFFF),
    }
    match form {
        MemberForm::Scalar { r, family } => {
            mix64(h1, 0xB001);
            mix64(h1, u64::from(r.offset));
            mix64_alt(h2, r.terms.len() as u64);
            for &(k, c) in &r.terms {
                mix64(h1, (k as u64) ^ (u64::from(c) << 32));
            }
            match family {
                ScalarFamily::Normal => mix64_alt(h2, 1),
                ScalarFamily::StdNormal => mix64_alt(h2, 2),
                ScalarFamily::Wiener { rt, boundary } => {
                    mix64_alt(h2, 3);
                    mix64(h1, rt.to_bits());
                    mix64_alt(h2, *boundary as u64);
                }
            }
        }
        MemberForm::LinearGaussian { cols } => {
            mix64(h1, 0xB002);
            mix64_alt(h2, cols.len() as u64);
            for c in cols {
                mix64(h1, c.map_or(u64::MAX, |k| k as u64));
            }
        }
        MemberForm::Mvn { r } => {
            mix64(h1, 0xB003);
            mix64_alt(h2, r.len() as u64);
            for ri in r {
                mix64(h1, u64::from(ri.offset));
                mix64_alt(h2, ri.terms.len() as u64);
                for &(k, c) in &ri.terms {
                    mix64(h1, (k as u64) ^ (u64::from(c) << 32));
                }
            }
        }
    }
}

fn hash_spec_full(spec: &GaussianMarginalSpec) -> SpecHash128 {
    let mut h1 = 0x243F_6A88_85A3_08D3_u64;
    let mut h2 = 0x1319_8A2E_0370_7344_u64;
    mix64(&mut h1, spec.dim as u64);
    mix64_alt(&mut h2, u64::from(spec.hoisted));
    mix64(&mut h1, spec.members.len() as u64);
    mix64_alt(&mut h2, spec.forms.len() as u64);
    for (m, form) in spec.members.iter().zip(&spec.forms) {
        hash_member_full(m, form, &mut h1, &mut h2);
    }
    SpecHash128 { h1, h2 }
}

type FastPathCacheSlot = Option<Arc<CompiledFastPath>>;

#[derive(Clone)]
struct CachedFastPathEntry {
    hash: SpecHash128,
    snapshot: Arc<GaussianMarginalSpec>,
    compiled: FastPathCacheSlot,
}

const TLS_CACHE_CAP: usize = 8;
const GLOBAL_CACHE_CAP: usize = 64;

thread_local! {
    static TLS_FAST_PATH: RefCell<Vec<CachedFastPathEntry>> =
        const { RefCell::new(Vec::new()) };
}

fn global_cache() -> &'static RwLock<Vec<CachedFastPathEntry>> {
    static CACHE: OnceLock<RwLock<Vec<CachedFastPathEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(Vec::new()))
}

/// Borrow the cached compiled fast path verified by full content hash AND exact bit-level
/// structural equality against an owned snapshot (zero false hits under in-place mutation or
/// allocator address reuse).
fn with_fast_path<R>(
    spec: &GaussianMarginalSpec,
    f: impl FnOnce(Option<&CompiledFastPath>) -> R,
) -> R {
    let hash = hash_spec_full(spec);
    let mut f = Some(f);
    // L1: thread-local borrow verified by full structural equality.
    let tls_result = TLS_FAST_PATH.with(|cell| {
        let guard = cell.borrow();
        guard
            .iter()
            .find(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
            .map(|e| (f.take().unwrap())(e.compiled.as_deref()))
    });
    if let Some(res) = tls_result {
        return res;
    }
    // L2: shared global cache verified by full structural equality.
    let shared_hit = global_cache().read().ok().and_then(|guard| {
        guard
            .iter()
            .find(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
            .cloned()
    });
    let entry = if let Some(hit) = shared_hit {
        hit
    } else {
        let compiled = CompiledFastPath::compile(spec).map(Arc::new);
        let entry = CachedFastPathEntry {
            hash,
            snapshot: Arc::new(spec.clone()),
            compiled,
        };
        if let Ok(mut guard) = global_cache().write()
            && !guard
                .iter()
                .any(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
        {
            if guard.len() >= GLOBAL_CACHE_CAP {
                guard.remove(0);
            }
            guard.push(entry.clone());
        }
        entry
    };
    TLS_FAST_PATH.with(|cell| {
        if let Ok(mut v) = cell.try_borrow_mut() {
            if v.len() >= TLS_CACHE_CAP {
                v.remove(0);
            }
            v.push(entry.clone());
        }
    });
    (f.take().unwrap())(entry.compiled.as_deref())
}

/// Name of the active pre-hoisted fast path for `spec`, or `None` if it uses the general path.
#[must_use]
pub fn fast_path_kind(spec: &GaussianMarginalSpec) -> Option<&'static str> {
    with_fast_path(spec, |fp| fp.map(CompiledFastPath::kind_name))
}

/// Exact `f64` marginal log-density of the eliminated block using a pre-resolved immutable fast
/// path (bit-identical to [`MarginalAdjoint::new_with_fast_path`]).
pub(crate) fn marginal_log_density_f64_with_fast_path(
    spec: &GaussianMarginalSpec,
    fp: Option<&CompiledFastPath>,
    src: &dyn SlotSource<f64>,
) -> IrResult<f64> {
    if let Some(fp) = fp {
        match fp.eval_val_f64(src)? {
            FastEval::Ok(val) => return Ok(val),
            FastEval::Fallback => {}
        }
    }
    marginal_log_density_general(spec, src)
}

/// Exact marginal log-density of the eliminated block using a pre-resolved immutable fast path
/// (owned by [`crate::graph::FactorGraph`], avoiding per-call hashing/equality overhead).
pub(crate) fn marginal_log_density_with_fast_path<T: Real>(
    spec: &GaussianMarginalSpec,
    fp: Option<&CompiledFastPath>,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    // Rigorous enclosures (Interval, Dual<Interval>, Jet2<Interval>) must always use the
    // outward-rounded general path so no f64-precomputed Gram/eigenbasis drops rounding bounds.
    if T::is_enclosure() {
        return marginal_log_density_general(spec, src);
    }
    if let Some(fp) = fp {
        match fp.eval_generic(src)? {
            FastEval::Ok(val) => return Ok(val),
            FastEval::Fallback => {}
        }
    }
    marginal_log_density_general(spec, src)
}

/// Exact marginal log-density of the eliminated block.
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
pub fn marginal_log_density<T: Real>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    // Rigorous enclosures (Interval, Dual<Interval>, Jet2<Interval>) bypass ALL fast paths.
    if T::is_enclosure() {
        return marginal_log_density_general(spec, src);
    }
    let fast_res = with_fast_path(spec, |fp| fp.map(|fp| fp.eval_generic(src)));
    if let Some(res) = fast_res {
        match res? {
            FastEval::Ok(val) => return Ok(val),
            FastEval::Fallback => {}
        }
    }
    marginal_log_density_general(spec, src)
}

/// Exact square-root Householder QR factorization of a pure-scalar `Normal`/`StdNormal`
/// `GaussianMarginalSpec` (`A w = rhs` with `P = A^T A`, `b = A^T rhs`).
///
/// Triggered ONLY when normal-equations Cholesky detects catastrophic cancellation
/// (`L_{ii}^2 <= 1e-12 * P_{ii}`) or numerical NPD, avoiding condition-number squaring
/// (`kappa(A^T A) = kappa(A)^2`) and residual norm cancellation.
///
/// Returns `Ok(Some((l_lower, y1, alpha_sum, r_perp_sq)))` where `L = R^T` is lower-triangular
/// with positive diagonal (`L L^T = P`), `L y1 = b`, `w = L^{-T} y1`, and
/// `c + 0.5 b^T P^{-1} b = alpha_sum - 0.5 * r_perp_sq`.
#[allow(clippy::too_many_lines)]
fn qr_scalar_factor<T: Real>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<Option<(Vec<T>, Vec<T>, T, T)>> {
    if T::is_enclosure() {
        return Ok(None);
    }
    let d = spec.dim;
    let m_total = spec.members.len();
    if d == 0 || d > 256 || m_total < d || m_total > 4096 || m_total != spec.forms.len() {
        return Ok(None);
    }
    if !spec.forms.iter().all(|f| {
        matches!(
            f,
            MemberForm::Scalar {
                family: ScalarFamily::Normal | ScalarFamily::StdNormal,
                ..
            }
        )
    }) {
        return Ok(None);
    }

    let mut a = vec![T::cst(0.0); m_total * d];
    let mut rhs = vec![T::cst(0.0); m_total];
    let mut alpha_sum = T::cst(0.0);
    let mut m_rows = 0usize;

    for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
        #[allow(clippy::cast_precision_loss)]
        let (m, mult) = match &m_raw.kind {
            FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
            _ => (m_raw, 1.0),
        };
        if mult == 0.0 {
            continue;
        }
        if !(mult > 0.0 && mult.is_finite()) {
            return Ok(None);
        }
        let MemberForm::Scalar { r, family } = form else {
            return Ok(None);
        };
        let vals = m.tape.eval(src, None)?;
        let r0 = vals[r.offset as usize].clone();
        let w_sqrt = mult.sqrt();
        let row = &mut a[m_rows * d..(m_rows + 1) * d];
        match family {
            ScalarFamily::Normal => {
                let sigma = vals[m.args[2] as usize].clone();
                let sv = sigma.value();
                if !(sv > 0.0 && sv.is_finite()) {
                    return Ok(None);
                }
                let r_std = r0 / sigma.clone();
                if !r_std.value().is_finite() {
                    return Ok(None);
                }
                rhs[m_rows] = -r_std.scale(w_sqrt);
                for &(k, c_node) in &r.terms {
                    let c_std = vals[c_node as usize].clone() / sigma.clone();
                    if !c_std.value().is_finite() {
                        return Ok(None);
                    }
                    row[k] = row[k].clone() + c_std.scale(w_sqrt);
                }
                alpha_sum = alpha_sum + (-sigma.ln() - T::cst(HALF_LN_2PI)).scale(mult);
            }
            ScalarFamily::StdNormal => {
                if !r0.value().is_finite() {
                    return Ok(None);
                }
                rhs[m_rows] = -r0.scale(w_sqrt);
                for &(k, c_node) in &r.terms {
                    let cv = vals[c_node as usize].clone();
                    if !cv.value().is_finite() {
                        return Ok(None);
                    }
                    row[k] = row[k].clone() + cv.scale(w_sqrt);
                }
                alpha_sum = alpha_sum + T::cst(-HALF_LN_2PI * mult);
            }
            ScalarFamily::Wiener { .. } => return Ok(None),
        }
        m_rows += 1;
    }

    if m_rows < d {
        return Err(IrError::NotPositiveDefinite(
            "underdetermined Gaussian marginal in QR factorization".into(),
        ));
    }

    // Sort rows by descending row max-abs norm (Björck weighted-LS QR row sorting) so stiff
    // weight ratios (e.g. `sigma = 1e-155` vs unit prior `1.0`) keep the small-weight rows in
    // the trailing orthogonal complement `rhs[d..]` without 155-digit cancellation.
    let mut row_order: Vec<(usize, f64)> = (0..m_rows)
        .map(|i| {
            let mut rmax = 0.0_f64;
            for j in 0..d {
                let av = a[i * d + j].value().abs();
                if av > rmax {
                    rmax = av;
                }
            }
            (i, rmax)
        })
        .collect();
    row_order.sort_by(|x, y| y.1.total_cmp(&x.1));
    if row_order
        .iter()
        .enumerate()
        .any(|(pos, &(orig, _))| pos != orig)
    {
        let mut a_sorted = Vec::with_capacity(m_rows * d);
        let mut rhs_sorted = Vec::with_capacity(m_rows);
        for &(orig, _) in &row_order {
            a_sorted.extend_from_slice(&a[orig * d..(orig + 1) * d]);
            rhs_sorted.push(rhs[orig].clone());
        }
        a = a_sorted;
        rhs = rhs_sorted;
    }

    // Track original column 2-norms (range-safe scaled by `max_abs`) so rank-deficient columns
    // whose post-reflection residual is pure roundoff (`~2.22e-16 * col_norm`) fail closed.
    let mut col_norms = vec![0.0_f64; d];
    for j in 0..d {
        let mut max_abs = 0.0_f64;
        for i in 0..m_rows {
            let av = a[i * d + j].value().abs();
            if !av.is_finite() {
                return Err(IrError::NotPositiveDefinite(
                    "non-finite entry in Gaussian marginal QR factorization".into(),
                ));
            }
            if av > max_abs {
                max_abs = av;
            }
        }
        if !(max_abs > 0.0) {
            return Err(IrError::NotPositiveDefinite(
                "zero column in Gaussian marginal QR factorization".into(),
            ));
        }
        let inv_max = inv_sigma_fast(max_abs);
        let mut ssq = 0.0_f64;
        for i in 0..m_rows {
            let sc = scale_by_sigma(a[i * d + j].value(), inv_max, max_abs);
            ssq += sc * sc;
        }
        let cn = ssq.sqrt() * max_abs;
        if !(cn > 0.0 && cn.is_finite()) {
            return Err(IrError::NotPositiveDefinite(
                "non-finite column norm in Gaussian marginal QR factorization".into(),
            ));
        }
        col_norms[j] = cn;
    }

    let mut v = vec![T::cst(0.0); m_rows];
    for k in 0..d {
        let mut max_abs = 0.0_f64;
        for i in k..m_rows {
            let av = a[i * d + k].value().abs();
            if !av.is_finite() {
                return Err(IrError::NotPositiveDefinite(
                    "non-finite pivot column in Gaussian marginal QR factorization".into(),
                ));
            }
            if av > max_abs {
                max_abs = av;
            }
        }
        if !(max_abs > 0.0) {
            return Err(IrError::NotPositiveDefinite(
                "rank-deficient zero pivot in Gaussian marginal QR factorization".into(),
            ));
        }
        let inv_max = inv_sigma_fast(max_abs);
        let len = m_rows - k;
        let mut norm_sq = T::cst(0.0);
        for i in 0..len {
            let scaled = if inv_max == 0.0 {
                a[(k + i) * d + k].clone() / T::cst(max_abs)
            } else {
                a[(k + i) * d + k].scale(inv_max)
            };
            norm_sq = norm_sq + scaled.sq();
            v[i] = scaled;
        }
        let norm_scaled = norm_sq.sqrt();
        let r_kk_val = norm_scaled.value() * max_abs;
        if !(r_kk_val > 0.0 && r_kk_val.is_finite()) || r_kk_val <= 1e-12 * col_norms[k] {
            return Err(IrError::NotPositiveDefinite(
                "rank-deficient Gaussian marginal in QR factorization".into(),
            ));
        }
        // Unit-norm scaled Householder reflector (`||v||_2 == 1`, `H = I - 2 v v^T`):
        // every intermediate scalar is O(1) so reflector arithmetic never overflows or underflows
        // even when columns have scale `1e±155` or `1e±200`.
        let s_scaled = if v[0].value() >= 0.0 {
            norm_scaled
        } else {
            -norm_scaled
        };
        v[0] = v[0].clone() + s_scaled.clone();
        let v_norm_sq = (s_scaled.clone() * v[0].clone()).scale(2.0);
        let vn2 = v_norm_sq.value();
        if !(vn2 > 0.0 && vn2.is_finite()) {
            return Err(IrError::NotPositiveDefinite(
                "degenerate Householder reflector in Gaussian marginal QR factorization".into(),
            ));
        }
        let inv_v_norm = v_norm_sq.sqrt().recip();
        for vi in &mut v[..len] {
            *vi = vi.clone() * inv_v_norm.clone();
        }
        a[k * d + k] = -s_scaled.scale(max_abs);
        for i in (k + 1)..m_rows {
            a[i * d + k] = T::cst(0.0);
        }
        for j in (k + 1)..d {
            let mut dot = T::cst(0.0);
            for i in 0..len {
                dot = dot + v[i].clone() * a[(k + i) * d + j].clone();
            }
            let two_dot = dot.scale(2.0);
            for i in 0..len {
                a[(k + i) * d + j] = a[(k + i) * d + j].clone() - two_dot.clone() * v[i].clone();
            }
        }
        let mut dot_r = T::cst(0.0);
        for i in 0..len {
            dot_r = dot_r + v[i].clone() * rhs[k + i].clone();
        }
        let two_dot_r = dot_r.scale(2.0);
        for i in 0..len {
            rhs[k + i] = rhs[k + i].clone() - two_dot_r.clone() * v[i].clone();
        }
    }

    let mut l = vec![T::cst(0.0); d * d];
    let mut y1 = vec![T::cst(0.0); d];
    for k in 0..d {
        let diag_v = a[k * d + k].value();
        if !diag_v.is_finite() || diag_v.abs() <= 1e-12 * col_norms[k] {
            return Err(IrError::NotPositiveDefinite(
                "rank-deficient R diagonal in Gaussian marginal QR factorization".into(),
            ));
        }
        let neg = diag_v < 0.0;
        let yk = if neg { -rhs[k].clone() } else { rhs[k].clone() };
        if !yk.value().is_finite() {
            return Err(IrError::NotPositiveDefinite(
                "non-finite transformed rhs in Gaussian marginal QR factorization".into(),
            ));
        }
        y1[k] = yk;
        for j in k..d {
            let rkj = if neg {
                -a[k * d + j].clone()
            } else {
                a[k * d + j].clone()
            };
            if !rkj.value().is_finite() {
                return Err(IrError::NotPositiveDefinite(
                    "non-finite R factor in Gaussian marginal QR factorization".into(),
                ));
            }
            l[j * d + k] = rkj;
        }
    }
    let mut r_perp_sq = T::cst(0.0);
    for r_i in &rhs[d..m_rows] {
        if !r_i.value().is_finite() {
            return Err(IrError::NotPositiveDefinite(
                "non-finite orthogonal residual in Gaussian marginal QR factorization".into(),
            ));
        }
        r_perp_sq = r_perp_sq + r_i.sq();
    }
    Ok(Some((l, y1, alpha_sum, r_perp_sq)))
}

/// General unspecialized marginal log-density (reference / fallback path).
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
pub fn marginal_log_density_general<T: Real>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    let Quadratic {
        mut p,
        b,
        c,
        invalid,
    } = assemble(spec, src)?;
    if invalid {
        return Ok(T::cst(f64::NEG_INFINITY));
    }
    let d = spec.dim;
    if !c.value().is_finite() {
        // Normal-equations `c = -0.5 ||rhs||^2` can overflow at extreme valid scales
        // (e.g. `sigma = 1e-155`) even when the QR residual `r_perp` is O(1) finite.
        if !T::is_enclosure()
            && let Some((l, _y1, alpha_sum, r_perp_sq)) = qr_scalar_factor(spec, src)?
        {
            let mut log_det = T::cst(0.0);
            for i in 0..d {
                log_det = log_det + l[i * d + i].ln().scale(2.0);
            }
            #[allow(clippy::cast_precision_loss)]
            let df = d as f64;
            return Ok(
                alpha_sum - r_perp_sq.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5)
            );
        }
        return Ok(c);
    }
    let p_diag: Vec<f64> = (0..d)
        .map(|i| p[i * d + i].value().abs().max(1.0))
        .collect();
    let chol_res = T::cholesky(&mut p, d);
    let cancelled = chol_res.is_err()
        || (0..d).any(|i| {
            let lv = p[i * d + i].value();
            !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
        });
    if cancelled
        && !T::is_enclosure()
        && let Some((l, _y1, alpha_sum, r_perp_sq)) = qr_scalar_factor(spec, src)?
    {
        let mut log_det = T::cst(0.0);
        for i in 0..d {
            log_det = log_det + l[i * d + i].ln().scale(2.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        return Ok(alpha_sum - r_perp_sq.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5));
    }
    chol_res?;
    let mut y = b;
    linalg::solve_lower(&p, d, &mut y);
    Ok(log_z_from_factor(c, &y, &p, d))
}

/// Exact marginal log-density and constrained-slot gradient via the active fast path (or
/// general fallback), accumulating into `slot_grad`.
///
/// # Errors
/// Propagates [`marginal_log_density`] and adjoint errors.
pub fn marginal_log_density_grad(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<f64>,
    slot_grad: &mut [f64],
) -> IrResult<f64> {
    let adj = MarginalAdjoint::new(spec, src)?;
    let _ = adj.try_slot_grads(spec, src, slot_grad)?;
    Ok(adj.value)
}

/// Exact marginal log-density and constrained-slot gradient via the general unspecialized path,
/// accumulating into `slot_grad` (reference path for parity testing).
///
/// # Errors
/// Propagates [`marginal_log_density_general`] and adjoint errors.
pub fn marginal_log_density_grad_general(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<f64>,
    slot_grad: &mut [f64],
) -> IrResult<f64> {
    let adj = MarginalAdjoint::new_general(spec, src)?;
    let _ = adj.try_slot_grads(spec, src, slot_grad)?;
    Ok(adj.value)
}

/// `f64` primal of one Gaussian marginal plus the reverse-mode adjoint of
/// `ln Z(P, b, c) = c + b^T P^{-1} b / 2 + (d/2) ln 2 pi - ln det P / 2`:
///
/// ```text
/// d ln Z / d c = 1,   d ln Z / d b = w = P^{-1} b,   d ln Z / d P = -(w w^T + P^{-1}) / 2.
/// ```
///
/// Pre-hoisted constant-design blocks evaluate both value and exact slot adjoints in a single
/// fast-path pass (zero `N`-row tape sweeps and zero dense `P^{-1}`); general blocks factor
/// `P` once and contract tangents with the dense adjoint.
#[derive(Debug)]
pub(crate) struct MarginalAdjoint {
    /// `ln Z` (bit-identical to `marginal_log_density::<f64>`).
    pub(crate) value: f64,
    /// Precomputed sparse slot adjoints when a fast path handled this marginal in one pass.
    fast_slot_grads: Option<FastSlotGrads>,
    /// `w = P^{-1} b` (zero when fast path active or `c` is not finite).
    w: Vec<f64>,
    /// `P^{-1}` (row-major, symmetric; empty when fast path active).
    sigma: Vec<f64>,
    /// Lower Cholesky factor `L = R^T` populated ONLY when the QR cancellation fallback ran, so
    /// `Sigma * c = L^{-T}(L^{-1} c)` avoids catastrophic cancellation in `Sigma` contractions.
    l_qr: Option<Vec<f64>>,
    /// Lazily cached `c^T P^{-1} c` per (member, scalar-term ordinal); `NaN` = not cached.
    csc: Vec<Vec<f64>>,
}

impl MarginalAdjoint {
    /// Factor the assembled precision once at the `f64` slot values of `src`, using a
    /// pre-resolved immutable fast path owned by [`crate::graph::FactorGraph`].
    pub(crate) fn new_with_fast_path(
        spec: &GaussianMarginalSpec,
        fp: Option<&CompiledFastPath>,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<Self> {
        if let Some(fp) = fp {
            match fp.eval_val_grad(src)? {
                FastEval::Ok((value, grads)) => {
                    return Ok(Self {
                        value,
                        fast_slot_grads: Some(grads),
                        w: Vec::new(),
                        sigma: Vec::new(),
                        l_qr: None,
                        csc: Vec::new(),
                    });
                }
                FastEval::Fallback => {}
            }
        }
        Self::new_general(spec, src)
    }

    /// Factor the assembled precision once at the `f64` slot values of `src`.
    ///
    /// # Errors
    /// Same as `marginal_log_density::<f64>`.
    pub(crate) fn new(spec: &GaussianMarginalSpec, src: &dyn SlotSource<f64>) -> IrResult<Self> {
        let fast_res = with_fast_path(spec, |fp| fp.map(|fp| fp.eval_val_grad(src)));
        if let Some(res) = fast_res {
            match res? {
                FastEval::Ok((value, grads)) => {
                    return Ok(Self {
                        value,
                        fast_slot_grads: Some(grads),
                        w: Vec::new(),
                        sigma: Vec::new(),
                        l_qr: None,
                        csc: Vec::new(),
                    });
                }
                FastEval::Fallback => {}
            }
        }
        Self::new_general(spec, src)
    }

    fn new_general(spec: &GaussianMarginalSpec, src: &dyn SlotSource<f64>) -> IrResult<Self> {
        let Quadratic {
            mut p,
            b,
            c,
            invalid,
        } = assemble(spec, src)?;
        let d = spec.dim;
        let csc = vec![Vec::new(); spec.members.len()];
        if invalid {
            return Ok(Self {
                value: f64::NEG_INFINITY,
                fast_slot_grads: None,
                w: vec![0.0; d],
                sigma: vec![0.0; d * d],
                l_qr: None,
                csc,
            });
        }
        if !c.is_finite() {
            if let Some((l, y1, alpha_sum, r_perp_sq)) = qr_scalar_factor(spec, src)? {
                #[allow(clippy::cast_precision_loss)]
                let value = alpha_sum - 0.5 * r_perp_sq + (d as f64) * HALF_LN_2PI
                    - 0.5 * linalg::chol_log_det(&l, d);
                let mut w = y1;
                linalg::solve_upper_t(&l, d, &mut w);
                let mut sigma = vec![0.0; d * d];
                linalg::chol_inverse_sym(&l, d, &mut sigma);
                return Ok(Self {
                    value,
                    fast_slot_grads: None,
                    w,
                    sigma,
                    l_qr: Some(l),
                    csc,
                });
            }
            return Ok(Self {
                value: c,
                fast_slot_grads: None,
                w: vec![0.0; d],
                sigma: vec![0.0; d * d],
                l_qr: None,
                csc,
            });
        }
        let p_diag: Vec<f64> = (0..d).map(|i| p[i * d + i].abs().max(1.0)).collect();
        let chol_res = <f64 as Real>::cholesky(&mut p, d);
        let cancelled = chol_res.is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            });
        if cancelled && let Some((l, y1, alpha_sum, r_perp_sq)) = qr_scalar_factor(spec, src)? {
            #[allow(clippy::cast_precision_loss)]
            let value = alpha_sum - 0.5 * r_perp_sq + (d as f64) * HALF_LN_2PI
                - 0.5 * linalg::chol_log_det(&l, d);
            let mut w = y1;
            linalg::solve_upper_t(&l, d, &mut w);
            let mut sigma = vec![0.0; d * d];
            linalg::chol_inverse_sym(&l, d, &mut sigma);
            return Ok(Self {
                value,
                fast_slot_grads: None,
                w,
                sigma,
                l_qr: Some(l),
                csc,
            });
        }
        chol_res?;
        let mut y = b;
        linalg::solve_lower(&p, d, &mut y);
        let value = log_z_from_factor(c, &y, &p, d);
        let mut w = y;
        linalg::solve_upper_t(&p, d, &mut w);
        let mut sigma = vec![0.0; d * d];
        linalg::chol_inverse_sym(&p, d, &mut sigma);
        Ok(Self {
            value,
            fast_slot_grads: None,
            w,
            sigma,
            l_qr: None,
            csc,
        })
    }

    /// Directional derivative of `ln Z` along the tangent carried by `src`; only members
    /// reading an `active` slot (one with a non-zero tangent) are visited.
    ///
    /// # Errors
    /// Propagates tape and Wiener-series errors.
    pub(crate) fn directional(
        &mut self,
        spec: &GaussianMarginalSpec,
        src: &dyn SlotSource<Dual<f64>>,
        active: &dyn Fn(usize) -> bool,
    ) -> IrResult<f64> {
        let mut sink = AdjointSink {
            d: spec.dim,
            w: &self.w,
            sigma: &self.sigma,
            csc: &mut self.csc,
            member: 0,
            ordinal: 0,
            acc: 0.0,
        };
        assemble_into(spec, src, Some(active), &mut sink)?;
        Ok(sink.acc)
    }

    /// Compute exact `d ln Z / d slot[s]` for all constrained slots in a single reverse pass.
    /// Handles all [`MemberForm`] variants (`Scalar`, hoisted & row-loop `LinearGaussian`,
    /// and all `Mvn` precision forms) using Fisher's identity / EM Q-function adjoints:
    ///
    /// ```text
    /// d ln Z / d theta = d/d theta [ c + w^T b - 1/2 w^T P w - 1/2 tr(Sigma P) ]_{w, Sigma fixed}.
    /// ```
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_slot_grads(
        &self,
        spec: &GaussianMarginalSpec,
        src: &dyn SlotSource<f64>,
        slot_grad: &mut [f64],
    ) -> IrResult<bool> {
        if !self.value.is_finite() {
            return Ok(true);
        }
        if let Some(grads) = &self.fast_slot_grads {
            grads.scatter_into(slot_grad);
            return Ok(true);
        }
        let d = spec.dim;
        let sigma_get = |k1: usize, k2: usize| self.sigma[k1 * d + k2];
        for (m_raw, form) in spec.members.iter().zip(&spec.forms) {
            #[allow(clippy::cast_precision_loss)]
            let (m, mult) = match &m_raw.kind {
                FactorKind::AggregatedCell(cell) => (cell.member.as_ref(), cell.count as f64),
                _ => (m_raw, 1.0),
            };
            let vals = m.tape.eval(src, None)?;
            let mut adj = vec![0.0_f64; m.tape.len()];
            eval_one_member_adj(
                m,
                mult,
                form,
                &vals,
                &self.w,
                &sigma_get,
                self.l_qr.as_deref(),
                &mut adj,
            )?;
            m.tape.reverse_grad(&vals, &mut adj, slot_grad);
        }
        Ok(true)
    }
}

/// Accumulate Fisher-identity reverse-mode tape adjoints for one member factor `(m, form)`
/// (with optional cell multiplicity `mult`) given conditional mean `w` and selected-inverse
/// lookup `sigma_get(k1, k2) = (P^{-1})_{k1, k2}`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn eval_one_member_adj(
    m: &FactorNode,
    mult: f64,
    form: &MemberForm,
    vals: &[f64],
    w: &[f64],
    sigma_get: &dyn Fn(usize, usize) -> f64,
    l_qr: Option<&[f64]>,
    adj: &mut [f64],
) -> IrResult<()> {
    match form {
        MemberForm::Scalar { r, family } => {
            let r0 = vals[r.offset as usize];
            if matches!(family, ScalarFamily::Normal) {
                let s_node = m.args[2];
                let s = vals[s_node as usize];
                let inv_s = inv_sigma_fast(s);
                let r0_std = scale_by_sigma(r0, inv_s, s);
                let mut u_std = 0.0;
                for &(k, c) in &r.terms {
                    u_std += w[k] * scale_by_sigma(vals[c as usize], inv_s, s);
                }
                let z_m = r0_std + u_std;
                adj[r.offset as usize] += -mult * scale_by_sigma(z_m, inv_s, s);
                if let Some(l) = l_qr {
                    // Use exact triangular solves `Sigma * c_std = L^{-T} (L^{-1} c_std)` so
                    // ill-conditioned cancelled problems never lose precision in `Sigma * c`.
                    let d = w.len();
                    let mut u = vec![0.0_f64; d];
                    for &(k, c) in &r.terms {
                        u[k] += scale_by_sigma(vals[c as usize], inv_s, s);
                    }
                    linalg::solve_lower(l, d, &mut u);
                    let csc_std: f64 = u.iter().map(|&v| v * v).sum();
                    linalg::solve_upper_t(l, d, &mut u);
                    for &(k1, c1) in &r.terms {
                        adj[c1 as usize] += -mult * scale_by_sigma(z_m * w[k1] + u[k1], inv_s, s);
                    }
                    adj[s_node as usize] +=
                        mult * scale_by_sigma(z_m * z_m + csc_std - 1.0, inv_s, s);
                    return Ok(());
                }
                let mut csc_std = 0.0;
                for &(k1, c1) in &r.terms {
                    let v1 = scale_by_sigma(vals[c1 as usize], inv_s, s);
                    let mut acc = 0.0;
                    for &(k2, c2) in &r.terms {
                        acc += sigma_get(k1, k2) * scale_by_sigma(vals[c2 as usize], inv_s, s);
                    }
                    csc_std += v1 * acc;
                }
                for &(k1, c1) in &r.terms {
                    let mut sigma_c = 0.0;
                    for &(k2, c2) in &r.terms {
                        sigma_c += sigma_get(k1, k2) * scale_by_sigma(vals[c2 as usize], inv_s, s);
                    }
                    adj[c1 as usize] += -mult * scale_by_sigma(z_m * w[k1] + sigma_c, inv_s, s);
                }
                adj[s_node as usize] += mult * scale_by_sigma(z_m * z_m + csc_std - 1.0, inv_s, s);
                return Ok(());
            }
            if matches!(family, ScalarFamily::StdNormal)
                && let Some(l) = l_qr
            {
                let mut u_w = 0.0;
                for &(k, c) in &r.terms {
                    u_w += w[k] * vals[c as usize];
                }
                let res_m = r0 + u_w;
                adj[r.offset as usize] += -mult * res_m;
                let d = w.len();
                let mut u = vec![0.0_f64; d];
                for &(k, c) in &r.terms {
                    u[k] += vals[c as usize];
                }
                linalg::solve_lower(l, d, &mut u);
                linalg::solve_upper_t(l, d, &mut u);
                for &(k1, c1) in &r.terms {
                    adj[c1 as usize] += -mult * (res_m * w[k1] + u[k1]);
                }
                return Ok(());
            }
            let mut u = 0.0;
            for &(k, c) in &r.terms {
                u += w[k] * vals[c as usize];
            }
            let mut csc = 0.0;
            for &(k1, c1) in &r.terms {
                let v1 = vals[c1 as usize];
                let mut s = 0.0;
                for &(k2, c2) in &r.terms {
                    s += sigma_get(k1, k2) * vals[c2 as usize];
                }
                csc += v1 * s;
            }
            let (beta, gamma): (f64, f64) = match family {
                ScalarFamily::Normal => unreachable!(),
                ScalarFamily::StdNormal => (0.0, 1.0),
                ScalarFamily::Wiener { rt, boundary } => {
                    let n0 = m.args[0];
                    let n1 = m.args[1];
                    let n2 = m.args[2];
                    let x0 = vals[n0 as usize];
                    let t0 = *rt - vals[n1 as usize];
                    let v0 = vals[n2 as usize];
                    let (_a, b, g) = wiener::drift_quadratic(&t0, &x0, &v0, *boundary)?;
                    let res_m = r0 + u;
                    let d_g = -0.5 * (res_m * res_m + csc);
                    for (idx, node) in [n0, n1, n2].into_iter().enumerate() {
                        let dx = Dual::seed(x0, if idx == 0 { 1.0 } else { 0.0 });
                        let dt = Dual::seed(t0, if idx == 1 { -1.0 } else { 0.0 });
                        let dv = Dual::seed(v0, if idx == 2 { 1.0 } else { 0.0 });
                        let (da, db, dg) = wiener::drift_quadratic(&dt, &dx, &dv, *boundary)?;
                        adj[node as usize] += mult * (da.d + db.d * res_m + dg.d * d_g);
                    }
                    (b, g)
                }
            };
            let res_m = r0 + u;
            adj[r.offset as usize] += mult * (beta - gamma * res_m);
            for &(k1, c1) in &r.terms {
                let mut sigma_c = 0.0;
                for &(k2, c2) in &r.terms {
                    sigma_c += sigma_get(k1, k2) * vals[c2 as usize];
                }
                adj[c1 as usize] +=
                    mult * (w[k1] * (beta - gamma * r0) - gamma * (u * w[k1] + sigma_c));
            }
        }
        MemberForm::LinearGaussian { cols } => {
            let FactorKind::LinearGaussian(lg) = &m.kind else {
                return Err(IrError::InvalidGraph("member form/kind mismatch".into()));
            };
            let off_count = match lg.offset {
                OffsetKind::None => 0,
                OffsetKind::Scalar => 1,
                OffsetKind::PerRow => lg.n,
            };
            let noise0 = lg.p + off_count;
            let elim_cols: Vec<(usize, usize)> = cols
                .iter()
                .enumerate()
                .filter_map(|(j, c)| c.map(|k| (j, k)))
                .collect();
            let kept_cols: Vec<usize> = cols
                .iter()
                .enumerate()
                .filter_map(|(j, c)| c.is_none().then_some(j))
                .collect();

            let use_hoisted = if let (Some(h), true, NoiseKind::SharedSigma) =
                (&lg.hoisted, lg.hoistable(), lg.noise)
            {
                let p = lg.p;
                #[allow(clippy::cast_precision_loss)]
                let nf = lg.n as f64;
                let s_node = m.args[noise0];
                let sigma = vals[s_node as usize];
                let tau = 1.0 / (sigma * sigma);
                let o = matches!(lg.offset, OffsetKind::Scalar).then(|| vals[m.args[p] as usize]);
                let z: Vec<f64> = cols
                    .iter()
                    .enumerate()
                    .map(|(j, c)| match *c {
                        Some(k) => w[k],
                        None => vals[m.args[j] as usize],
                    })
                    .collect();
                let mut gz = vec![0.0; p];
                for j in 0..p {
                    let grow = &h.gram[j * p..(j + 1) * p];
                    let mut acc = 0.0;
                    for (&gjl, &zl) in grow.iter().zip(&z) {
                        acc += gjl * zl;
                    }
                    gz[j] = acc;
                }
                let mut quad_mean = h.yty + o.map_or(0.0, |ov| -2.0 * ov * h.sum_y + nf * ov * ov);
                let mut abs_quad_mean =
                    h.yty.abs() + o.map_or(0.0, |ov| 2.0 * ov.abs() * h.sum_y.abs() + nf * ov * ov);
                for j in 0..p {
                    let gj = h.aty[j] - o.map_or(0.0, |ov| ov * h.at1[j]);
                    quad_mean += z[j] * (gz[j] - 2.0 * gj);
                    let abs_gj = h.aty[j].abs() + o.map_or(0.0, |ov| ov.abs() * h.at1[j].abs());
                    abs_quad_mean += z[j].abs() * (gz[j].abs() + 2.0 * abs_gj);
                }
                let cancelled = !quad_mean.is_finite()
                    || quad_mean < 0.0
                    || tau * f64::EPSILON * abs_quad_mean
                        > REST_CANCEL_TOL * (1.0 + (tau * quad_mean).abs());
                if cancelled {
                    false
                } else {
                    for &j in &kept_cols {
                        let gj = h.aty[j] - o.map_or(0.0, |ov| ov * h.at1[j]);
                        adj[m.args[j] as usize] += tau * (gj - gz[j]);
                    }
                    if let Some(ov) = o {
                        let at1_dot_z: f64 = h.at1.iter().zip(&z).map(|(&a, &zv)| a * zv).sum();
                        adj[m.args[p] as usize] += tau * (h.sum_y - nf * ov - at1_dot_z);
                    }
                    if !m.tape.is_const(s_node) {
                        let mut tr_term = 0.0;
                        for &(j1, k1) in &elim_cols {
                            let grow = &h.gram[j1 * p..(j1 + 1) * p];
                            let mut acc = 0.0;
                            for &(j2, k2) in &elim_cols {
                                acc += grow[j2] * sigma_get(k1, k2);
                            }
                            tr_term += acc;
                        }
                        adj[s_node as usize] += (tau * (quad_mean + tr_term) - nf) / sigma;
                    }
                    true
                }
            } else {
                false
            };
            if !use_hoisted {
                for r in 0..lg.n {
                    let row = &lg.design[r * lg.p..(r + 1) * lg.p];
                    let mut r0 = lg.y[r];
                    match lg.offset {
                        OffsetKind::None => {}
                        OffsetKind::Scalar => r0 -= vals[m.args[lg.p] as usize],
                        OffsetKind::PerRow => r0 -= vals[m.args[lg.p + r] as usize],
                    }
                    for &j in &kept_cols {
                        let aij = row[j];
                        if aij != 0.0 {
                            r0 -= aij * vals[m.args[j] as usize];
                        }
                    }
                    let mut u = 0.0;
                    let mut csc = 0.0;
                    for &(j1, k1) in &elim_cols {
                        let a1 = row[j1];
                        if a1 == 0.0 {
                            continue;
                        }
                        u -= a1 * w[k1];
                        let mut sc = 0.0;
                        for &(j2, k2) in &elim_cols {
                            sc += sigma_get(k1, k2) * row[j2];
                        }
                        csc += a1 * sc;
                    }
                    let res_m = r0 + u;
                    let quad_term = res_m * res_m + csc;
                    let gamma = match lg.noise {
                        NoiseKind::SharedSigma => {
                            let s_node = m.args[noise0];
                            let s = vals[s_node as usize];
                            let g = 1.0 / (s * s);
                            adj[s_node as usize] += (g * quad_term - 1.0) / s;
                            g
                        }
                        NoiseKind::PerRowLogVariance => {
                            let lv_node = m.args[noise0 + r];
                            let g = (-vals[lv_node as usize]).exp();
                            adj[lv_node as usize] += -0.5 + 0.5 * g * quad_term;
                            g
                        }
                    };
                    let d_off = gamma * res_m;
                    match lg.offset {
                        OffsetKind::None => {}
                        OffsetKind::Scalar => adj[m.args[lg.p] as usize] += d_off,
                        OffsetKind::PerRow => adj[m.args[lg.p + r] as usize] += d_off,
                    }
                    for &j in &kept_cols {
                        let aij = row[j];
                        if aij != 0.0 {
                            adj[m.args[j] as usize] += d_off * aij;
                        }
                    }
                }
            }
        }
        MemberForm::Mvn { r } => {
            let FactorKind::MultiNormalPrec(mv) = &m.kind else {
                return Err(IrError::InvalidGraph("member form/kind mismatch".into()));
            };
            let dm = mv.d;
            match &mv.prec {
                PrecisionKind::Diagonal => {
                    for i in 0..dm {
                        let qi_node = m.args[2 * dm + i];
                        let qi = vals[qi_node as usize];
                        let ri = &r[i];
                        let r0 = vals[ri.offset as usize];
                        let mut u = 0.0;
                        for &(k, c) in &ri.terms {
                            u += w[k] * vals[c as usize];
                        }
                        let mut csc = 0.0;
                        for &(k1, c1) in &ri.terms {
                            let v1 = vals[c1 as usize];
                            let mut s = 0.0;
                            for &(k2, c2) in &ri.terms {
                                s += sigma_get(k1, k2) * vals[c2 as usize];
                            }
                            csc += v1 * s;
                        }
                        let res_m = r0 + u;
                        adj[qi_node as usize] += 0.5 * (1.0 / qi - (res_m * res_m + csc));
                        adj[ri.offset as usize] += -qi * res_m;
                        for &(k1, c1) in &ri.terms {
                            let mut sigma_c = 0.0;
                            for &(k2, c2) in &ri.terms {
                                sigma_c += sigma_get(k1, k2) * vals[c2 as usize];
                            }
                            adj[c1 as usize] += -qi * (res_m * w[k1] + sigma_c);
                        }
                    }
                }
                PrecisionKind::DenseScaled { q0, .. }
                | PrecisionKind::SemiDefiniteScaled { q0, .. } => {
                    #[allow(clippy::cast_precision_loss)]
                    let rf = match &mv.prec {
                        PrecisionKind::DenseScaled { .. } => dm as f64,
                        PrecisionKind::SemiDefiniteScaled { rank, .. } => *rank as f64,
                        PrecisionKind::Diagonal => unreachable!(),
                    };
                    let s_node = m.args[2 * dm];
                    let s = vals[s_node as usize];
                    let mut res = vec![0.0; dm];
                    for i in 0..dm {
                        let mut v = vals[r[i].offset as usize];
                        for &(k, c) in &r[i].terms {
                            v += vals[c as usize] * w[k];
                        }
                        res[i] = v;
                    }
                    let mut q_res = vec![0.0; dm];
                    let mut quad_mean = 0.0;
                    for i in 0..dm {
                        let qrow = &q0[i * dm..(i + 1) * dm];
                        let mut qri = 0.0;
                        for j in 0..dm {
                            let qij = qrow[j];
                            if qij != 0.0 {
                                qri += qij * res[j];
                            }
                        }
                        q_res[i] = qri;
                        quad_mean += res[i] * qri;
                        adj[r[i].offset as usize] += -s * qri;
                    }
                    let any_nonconst_c = r
                        .iter()
                        .any(|f| f.terms.iter().any(|&(_, c)| !m.tape.is_const(c)));
                    let all_single = r.iter().all(|f| f.terms.len() <= 1);
                    if !any_nonconst_c && all_single {
                        if !m.tape.is_const(s_node) {
                            let single: Vec<Option<(usize, f64)>> = r
                                .iter()
                                .map(|f| f.terms.first().map(|&(k, c)| (k, vals[c as usize])))
                                .collect();
                            let mut tr_term = 0.0;
                            for i in 0..dm {
                                let Some((ki, ci)) = single[i] else {
                                    continue;
                                };
                                let qrow = &q0[i * dm..(i + 1) * dm];
                                let mut acc = 0.0;
                                for j in 0..dm {
                                    let qij = qrow[j];
                                    if qij != 0.0
                                        && let Some((kj, cj)) = single[j]
                                    {
                                        acc += qij * cj * sigma_get(ki, kj);
                                    }
                                }
                                tr_term += ci * acc;
                            }
                            adj[s_node as usize] += 0.5 * (rf / s - (quad_mean + tr_term));
                        }
                    } else {
                        let mut active_w: Vec<usize> = r
                            .iter()
                            .flat_map(|f| f.terms.iter().map(|&(k, _)| k))
                            .collect();
                        active_w.sort_unstable();
                        active_w.dedup();
                        let a = active_w.len();
                        let mut cs = vec![0.0; dm * a];
                        for i in 0..dm {
                            let cs_row = &mut cs[i * a..(i + 1) * a];
                            for &(k, c) in &r[i].terms {
                                let cv = vals[c as usize];
                                for (loc_l, &wl) in active_w.iter().enumerate() {
                                    cs_row[loc_l] += cv * sigma_get(k, wl);
                                }
                            }
                        }
                        let mut tr_term = 0.0;
                        for i in 0..dm {
                            let qrow = &q0[i * dm..(i + 1) * dm];
                            for &(k, c) in &r[i].terms {
                                let loc_k = active_w
                                    .binary_search(&k)
                                    .expect("active_w contains every term index");
                                let mut qcs_ik = 0.0;
                                for j in 0..dm {
                                    let qij = qrow[j];
                                    if qij != 0.0 {
                                        qcs_ik += qij * cs[j * a + loc_k];
                                    }
                                }
                                tr_term += vals[c as usize] * qcs_ik;
                                adj[c as usize] += -s * (q_res[i] * w[k] + qcs_ik);
                            }
                        }
                        if !m.tape.is_const(s_node) {
                            adj[s_node as usize] += 0.5 * (rf / s - (quad_mean + tr_term));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Contracts first-order tangents of `(P, b, c)` with the adjoint of [`MarginalAdjoint`].
struct AdjointSink<'a> {
    d: usize,
    w: &'a [f64],
    sigma: &'a [f64],
    csc: &'a mut [Vec<f64>],
    member: usize,
    ordinal: usize,
    acc: f64,
}

impl AdjointSink<'_> {
    /// `x^T P^{-1} y` for sparse coefficient lists.
    fn form(&self, x: &[(usize, f64)], y: &[(usize, f64)]) -> f64 {
        let mut s = 0.0;
        for &(k, xk) in x {
            let row = &self.sigma[k * self.d..(k + 1) * self.d];
            let mut t = 0.0;
            for &(l, yl) in y {
                t += row[l] * yl;
            }
            s += xk * t;
        }
        s
    }
}

impl QuadSink<Dual<f64>> for AdjointSink<'_> {
    fn begin_member(&mut self, member: usize) {
        self.member = member;
        self.ordinal = 0;
    }

    fn add_p(&mut self, k: usize, l: usize, x: Dual<f64>) {
        // The Cholesky reads the lower triangle only: an off-diagonal lower entry moves
        // both symmetric entries (factor 2), upper entries are never read.
        if x.d == 0.0 || k < l {
            return;
        }
        let pbar = -0.5 * (self.w[k] * self.w[l] + self.sigma[k * self.d + l]);
        let weight = if k == l { pbar } else { 2.0 * pbar };
        self.acc += weight * x.d;
    }

    fn add_b(&mut self, k: usize, x: Dual<f64>) {
        self.acc += self.w[k] * x.d;
    }

    fn add_c(&mut self, x: Dual<f64>) {
        self.acc += x.d;
    }

    fn add_scalar(
        &mut self,
        coefs: &[(usize, Dual<f64>)],
        r0: &Dual<f64>,
        alpha: Dual<f64>,
        beta: &Dual<f64>,
        gamma: &Dual<f64>,
    ) {
        let ordinal = self.ordinal;
        self.ordinal += 1;
        let coef_moves = coefs.iter().any(|(_, c)| c.d != 0.0);
        if alpha.d == 0.0 && beta.d == 0.0 && gamma.d == 0.0 && r0.d == 0.0 && !coef_moves {
            return;
        }
        let (r, rd) = (r0.v, r0.d);
        let (bt, btd) = (beta.v, beta.d);
        let (g, gd) = (gamma.v, gamma.d);
        // u = w^T c, u' = w^T c'.
        let mut u = 0.0;
        let mut ud = 0.0;
        for (k, c) in coefs {
            u += self.w[*k] * c.v;
            ud += self.w[*k] * c.d;
        }
        // dc + w^T db with c += alpha + beta r0 - gamma r0^2 / 2, b += (beta - gamma r0) c.
        let mut acc = alpha.d + btd * r + bt * rd - 0.5 * gd * r * r - g * r * rd
            + (btd - gd * r - g * rd) * u
            + (bt - g * r) * ud;
        // <dP, Pbar> with P += gamma c c^T and Pbar = -(w w^T + P^{-1}) / 2:
        //   gamma' c^T Pbar c + 2 gamma c'^T Pbar c.
        let primal = || -> Vec<(usize, f64)> { coefs.iter().map(|(k, c)| (*k, c.v)).collect() };
        if gd != 0.0 {
            let cache = &mut self.csc[self.member];
            if cache.len() <= ordinal {
                cache.resize(ordinal + 1, f64::NAN);
            }
            let mut csc = cache[ordinal];
            if csc.is_nan() {
                let c = primal();
                csc = self.form(&c, &c);
                self.csc[self.member][ordinal] = csc;
            }
            acc -= 0.5 * gd * (u * u + csc);
        }
        if coef_moves && g != 0.0 {
            let tangent: Vec<(usize, f64)> = coefs.iter().map(|(k, c)| (*k, c.d)).collect();
            acc -= g * (u * ud + self.form(&tangent, &primal()));
        }
        self.acc += acc;
    }
}

/// Exact conditional `w | rest ~ N(mean, (L L^T)^{-1})`: returns `(mean, L)` where `L` is
/// the lower Cholesky factor of the conditional precision.
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the precision is not SPD.
pub fn conditional(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<f64>,
) -> IrResult<(Vec<f64>, Vec<f64>)> {
    let fast_res = with_fast_path(spec, |fp| match &fp?.0 {
        CompiledFastPathInner::MultiGroup(mg) => Some(mg.conditional(src)),
        _ => None,
    });
    if let Some(res) = fast_res {
        match res? {
            FastEval::Ok(pair) => return Ok(pair),
            FastEval::Fallback => {}
        }
    }
    let Quadratic {
        mut p, b, invalid, ..
    } = assemble(spec, src)?;
    if invalid {
        return Err(IrError::NotPositiveDefinite(
            "invalid or non-finite scale in Gaussian conditional".into(),
        ));
    }
    let d = spec.dim;
    let p_diag: Vec<f64> = (0..d).map(|i| p[i * d + i].abs().max(1.0)).collect();
    let chol_res = linalg::cholesky_f64(&mut p, d);
    let cancelled = chol_res.is_err()
        || (0..d).any(|i| {
            let lv = p[i * d + i];
            !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
        });
    if cancelled && let Some((l, y1, _, _)) = qr_scalar_factor(spec, src)? {
        let mut mean = y1;
        linalg::solve_upper_t(&l, d, &mut mean);
        return Ok((mean, l));
    }
    chol_res?;
    let mut mean = b;
    linalg::solve_lower(&p, d, &mut mean);
    linalg::solve_upper_t(&p, d, &mut mean);
    Ok((mean, p))
}

/// Draw one exact sample `w | rest ~ N(P^{-1} b, P^{-1})` using a pre-resolved immutable
/// fast path owned by [`crate::graph::FactorGraph`].
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
pub(crate) fn sample_conditional_with_fast_path(
    spec: &GaussianMarginalSpec,
    fp: Option<&CompiledFastPath>,
    src: &dyn SlotSource<f64>,
    rng: &mut Substream,
) -> IrResult<Vec<f64>> {
    if let Some(fp) = fp {
        match fp.sample_conditional(src, rng)? {
            FastEval::Ok(w) => return Ok(w),
            FastEval::Fallback => {}
        }
    }
    let (mean, l) = conditional(spec, src)?;
    let d = spec.dim;
    let mut z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    linalg::solve_upper_t(&l, d, &mut z);
    for (zi, mi) in z.iter_mut().zip(mean) {
        *zi += mi;
    }
    Ok(z)
}

/// Draw one exact sample `w | rest ~ N(P^{-1} b, P^{-1})` using the pre-hoisted fast path
/// when available (Spectral `O(d^2)` with zero Cholesky, Block-Arrowhead `O(J b^3 + H^3)`,
/// or Pre-Hoisted Multi-Group without `N`-row tape sweeps).
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
pub fn sample_conditional(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<f64>,
    rng: &mut Substream,
) -> IrResult<Vec<f64>> {
    let fast_res = with_fast_path(spec, |fp| fp.map(|fp| fp.sample_conditional(src, rng)));
    if let Some(res) = fast_res {
        match res? {
            FastEval::Ok(w) => return Ok(w),
            FastEval::Fallback => {}
        }
    }
    let (mean, l) = conditional(spec, src)?;
    let d = spec.dim;
    let mut z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    linalg::solve_upper_t(&l, d, &mut z);
    for (zi, mi) in z.iter_mut().zip(mean) {
        *zi += mi;
    }
    Ok(z)
}

/// Exact conditional covariance `P^{-1}` (dense, `f64`).
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the precision is not SPD.
pub fn conditional_covariance(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<f64>,
) -> IrResult<Vec<f64>> {
    let (_, l) = conditional(spec, src)?;
    let mut cov = vec![0.0; spec.dim * spec.dim];
    linalg::chol_inverse_sym(&l, spec.dim, &mut cov);
    Ok(cov)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind};
    use crate::planner::{self, PlannerConfig};
    use crate::schema::{SupportConstraint, VarType};

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn centered_scalar_offset_avoids_mode_cancellation_fallback_and_matches_general() {
        // Large non-zero response mean `y_bar = 100.0`, `N = 500`, `p = 6`, small `sigma = 0.12`:
        // without offset centering, `(Q_g u)_1` cancels `~50_000` at `o == y_bar` and falls back
        // to the O(N p^2) general path. With centering, SpectralTwoGroup succeeds directly with
        // full machine accuracy.
        let n = 500_usize;
        let p = 6_usize;
        let mut design = vec![0.0; n * p];
        for r in 0..n {
            for j in 0..p {
                design[r * p + j] = (((r * (j + 2) + j * 13) as f64) * 0.17).sin();
            }
        }
        let y_mean_target = 100.0_f64;
        let y: Vec<f64> = (0..n)
            .map(|r| y_mean_target + 0.12 * ((r as f64) * 0.31).cos())
            .collect();
        let y_bar = y.iter().sum::<f64>() / (n as f64);

        let mut fg = FactorGraph::new();
        fg.add_block("b", VarType::Continuous, &[p], false).unwrap();
        fg.add_block("intercept", VarType::Continuous, &[], false)
            .unwrap();
        fg.add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
        for j in 0..p {
            fg.add_factor(
                format!("prior_b_{j}"),
                FactorKind::Normal,
                &[Expr::slot(j), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        }
        fg.add_factor(
            "prior_int",
            FactorKind::StudentT,
            &[Expr::slot(p), Expr::c(3.0), Expr::c(100.0), Expr::c(10.0)],
        )
        .unwrap();
        fg.add_factor(
            "prior_sig",
            FactorKind::Cauchy,
            &[Expr::slot(p + 1), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        let mut args: Vec<Expr> = (0..p).map(Expr::slot).collect();
        args.push(Expr::slot(p)); // scalar intercept
        args.push(Expr::slot(p + 1)); // sigma
        fg.add_factor(
            "lik",
            FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
                y,
                design,
                n,
                p,
                offset: OffsetKind::Scalar,
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            })),
            &args,
        )
        .unwrap();

        let pcfg = PlannerConfig {
            apply_wall_charts: false,
            hoist_sufficient_statistics: false,
            contract_discrete: false,
            integrate_cutpoints: false,
            eliminate_gaussian: true,
            ..PlannerConfig::default()
        };
        let plan = planner::compile(&fg, &pcfg).expect("planner::compile");
        let red = plan.reduced();
        let spec = red
            .factors()
            .iter()
            .find_map(|f| match &f.kind {
                FactorKind::GaussianMarginal(s) => Some(s.as_ref()),
                _ => None,
            })
            .expect("GaussianMarginal");
        let fp = CompiledFastPath::compile(spec).expect("CompiledFastPath");
        assert_eq!(fp.kind_name(), "spectral_2group");

        // Evaluate right at the mode `intercept == y_bar, sigma == 0.12` AND off-mode.
        for &(intercept, sigma) in &[(y_bar, 0.12), (y_bar + 1e-9, 0.05), (y_bar - 2.5, 0.5)] {
            struct TwoSlots([f64; 2]);
            impl SlotSource<f64> for TwoSlots {
                fn slot(&self, s: usize) -> f64 {
                    self.0[s]
                }
                fn disc(&self, _s: usize) -> i64 {
                    0
                }
            }
            let src = TwoSlots([intercept, sigma]);
            let FastEval::Ok(lp_fast) = fp.eval_generic(&src).expect("fast eval_generic") else {
                panic!(
                    "expected spectral_2group fast eval without fallback at ({intercept}, {sigma})"
                );
            };
            let FastEval::Ok((lp_vg, grads_fast)) =
                fp.eval_val_grad(&src).expect("fast eval_val_grad")
            else {
                panic!(
                    "expected spectral_2group eval_val_grad without fallback at ({intercept}, {sigma})"
                );
            };
            let lp_gen = marginal_log_density_general(spec, &src).expect("general eval");
            assert!(
                (lp_fast - lp_gen).abs() < 1e-11 * (1.0 + lp_gen.abs()),
                "lp mismatch at ({intercept}, {sigma}): fast={lp_fast} gen={lp_gen}"
            );
            assert!((lp_vg - lp_fast).abs() < 1e-12 * (1.0 + lp_fast.abs()));

            // Compare fast gradient vs general `MarginalAdjoint::new_general` directional derivatives.
            let mut gen_adj = MarginalAdjoint::new_general(spec, &src).expect("general adjoint");
            let mut g_fast = [0.0_f64; 2];
            for &(s, dv) in &grads_fast.inline[..grads_fast.len] {
                g_fast[s] += dv;
            }
            for &(s, dv) in &grads_fast.overflow {
                g_fast[s] += dv;
            }
            for i in 0..2 {
                struct TwoDuals([Dual<f64>; 2]);
                impl SlotSource<Dual<f64>> for TwoDuals {
                    fn slot(&self, s: usize) -> Dual<f64> {
                        self.0[s]
                    }
                    fn disc(&self, _s: usize) -> i64 {
                        0
                    }
                }
                let dsrc = TwoDuals([
                    Dual::seed(intercept, if i == 0 { 1.0 } else { 0.0 }),
                    Dual::seed(sigma, if i == 1 { 1.0 } else { 0.0 }),
                ]);
                let g_gen_i = gen_adj
                    .directional(spec, &dsrc, &|s| s == i)
                    .expect("general directional");
                assert!(
                    (g_fast[i] - g_gen_i).abs() < 1e-9 * (1.0 + g_gen_i.abs()),
                    "grad[{i}] mismatch at ({intercept}, {sigma}): fast={} gen={g_gen_i}",
                    g_fast[i],
                );
            }
        }
    }
}
