//! Core log-quadratic types and quadratic-form assembly.

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{
    AffineForm, BinOp, FactorKind, FactorNode, LinearGaussianSpec, LocalTape, NoiseKind,
    OffsetKind, PrecisionKind, SlotSource, TNode,
};
use crate::linalg;
use crate::scalar::Real;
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
pub(super) fn log_z_from_factor<T: Real>(c: T, y: &[T], l: &[T], d: usize) -> T {
    let mut quad = T::cst(0.0);
    for yi in y {
        quad = quad + yi.sq();
    }
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - linalg::chol_log_det(l, d).scale(0.5)
}

/// Relative/absolute cancellation threshold on expanded residual quadratics `tau * u^T Q_g u`.
/// When `tau * f64::EPSILON * sum |Q_{ij}| |u_i| |u_j|` exceeds this fraction of `1 + |tau * rest|`
/// (or `rest < 0`), the fast path falls back to exact unexpanded residual evaluation.
pub(super) const REST_CANCEL_TOL: f64 = 1e-9;

/// Range-safe reciprocal fast-path helper: returns `1.0 / s` when normal (`1e-300..=1e300`) so
/// hot loops multiply instead of dividing, or `0.0` outside that range to signal exact division.
#[inline]
pub(super) fn inv_sigma_fast(s: f64) -> f64 {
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
pub(super) fn scale_by_sigma(x: f64, inv_s: f64, s: f64) -> f64 {
    if inv_s == 0.0 { x / s } else { x * inv_s }
}
