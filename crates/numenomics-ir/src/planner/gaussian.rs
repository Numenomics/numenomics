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

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::{
    AffineForm, BinOp, FactorKind, FactorNode, LinearGaussianSpec, LocalTape, NoiseKind,
    OffsetKind, PrecisionKind, SlotSource, TNode,
};
use crate::linalg;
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
}

/// `true` if the factor kind can be log-quadratic in some coordinates.
#[must_use]
pub(crate) const fn quadratic_capable(kind: &FactorKind) -> bool {
    matches!(
        kind,
        FactorKind::Normal
            | FactorKind::StdNormal
            | FactorKind::WienerFirstPassage { .. }
            | FactorKind::LinearGaussian(_)
            | FactorKind::MultiNormalPrec(_)
    )
}

/// Derive the member form of `node` for the eliminated slots `w_index` (appends nodes to
/// the tape). Returns `None` if the factor is not log-quadratic in those slots.
pub(crate) fn member_form(
    node: &mut FactorNode,
    w_index: &dyn Fn(usize) -> Option<usize>,
) -> Option<MemberForm> {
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
    for (mi, (m, form)) in spec.members.iter().zip(&spec.forms).enumerate() {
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
                let (alpha, beta, gamma) = match family {
                    ScalarFamily::Normal => {
                        let sigma = arg(2);
                        (
                            -sigma.ln() - T::cst(HALF_LN_2PI),
                            T::cst(0.0),
                            sigma.sq().recip(),
                        )
                    }
                    ScalarFamily::StdNormal => (T::cst(-HALF_LN_2PI), T::cst(0.0), T::cst(1.0)),
                    ScalarFamily::Wiener { rt, boundary } => {
                        let t = T::cst(*rt) - arg(1);
                        wiener::drift_quadratic(&t, &arg(0), &arg(2), *boundary)?
                    }
                };
                q.add_scalar(&coefs, &r0, alpha, &beta, &gamma);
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
                            let alpha = qi.ln().scale(0.5) - T::cst(HALF_LN_2PI);
                            q.add_scalar(&terms[i], &r0[i], alpha, &T::cst(0.0), &qi);
                        }
                    }
                    PrecisionKind::DenseScaled { q0, log_det_q0 } => {
                        let s = arg(2 * dm);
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
    if let (Some(h), true, NoiseKind::SharedSigma) = (&lg.hoisted, lg.hoistable(), lg.noise) {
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
        if let Some(o) = &o {
            rest = rest - o.scale(2.0 * h.sum_y) + o.sq().scale(nf);
        }
        for j in 0..p {
            if let Some(xj) = &x[j] {
                rest = rest - (xj.clone() * g[j].clone()).scale(2.0);
                for k2 in 0..p {
                    if let Some(xk) = &x[k2] {
                        let gm = h.gram[j * p + k2];
                        if gm != 0.0 {
                            rest = rest + (xj.clone() * xk.clone()).scale(gm);
                        }
                    }
                }
            }
        }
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

/// Exact marginal log-density of the eliminated block.
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] if the conditional precision is not SPD.
pub(crate) fn marginal_log_density<T: Real>(
    spec: &GaussianMarginalSpec,
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    let Quadratic { mut p, b, c } = assemble(spec, src)?;
    if !c.value().is_finite() {
        return Ok(c);
    }
    let d = spec.dim;
    T::cholesky(&mut p, d)?;
    let mut y = b;
    linalg::solve_lower(&p, d, &mut y);
    Ok(log_z_from_factor(c, &y, &p, d))
}

/// `f64` primal of one Gaussian marginal plus the reverse-mode adjoint of
/// `ln Z(P, b, c) = c + b^T P^{-1} b / 2 + (d/2) ln 2 pi - ln det P / 2`:
///
/// ```text
/// d ln Z / d c = 1,   d ln Z / d b = w = P^{-1} b,   d ln Z / d P = -(w w^T + P^{-1}) / 2.
/// ```
///
/// One Cholesky per gradient evaluation: every coordinate's directional derivative is the
/// contraction of the (first-order, [`Dual`]) tangents of `(P, b, c)` with this adjoint,
/// and scalar members (Wiener / normal / per-row noise) are contracted in closed form
/// without materializing `dP` (`O(|c|)` per member once `c^T P^{-1} c` is cached).
#[derive(Debug)]
pub(crate) struct MarginalAdjoint {
    /// `ln Z` (bit-identical to `marginal_log_density::<f64>`).
    pub(crate) value: f64,
    /// `w = P^{-1} b` (zero when `c` is not finite).
    w: Vec<f64>,
    /// `P^{-1}` (row-major, symmetric; zero when `c` is not finite).
    sigma: Vec<f64>,
    /// Lazily cached `c^T P^{-1} c` per (member, scalar-term ordinal); `NaN` = not cached.
    csc: Vec<Vec<f64>>,
}

impl MarginalAdjoint {
    /// Factor the assembled precision once at the `f64` slot values of `src`.
    ///
    /// # Errors
    /// Same as `marginal_log_density::<f64>`.
    pub(crate) fn new(spec: &GaussianMarginalSpec, src: &dyn SlotSource<f64>) -> IrResult<Self> {
        let Quadratic { mut p, b, c } = assemble(spec, src)?;
        let d = spec.dim;
        let csc = vec![Vec::new(); spec.members.len()];
        if !c.is_finite() {
            return Ok(Self {
                value: c,
                w: vec![0.0; d],
                sigma: vec![0.0; d * d],
                csc,
            });
        }
        <f64 as Real>::cholesky(&mut p, d)?;
        let mut y = b;
        linalg::solve_lower(&p, d, &mut y);
        let value = log_z_from_factor(c, &y, &p, d);
        let mut w = y;
        linalg::solve_upper_t(&p, d, &mut w);
        let mut sigma = vec![0.0; d * d];
        linalg::chol_inverse_sym(&p, d, &mut sigma);
        Ok(Self {
            value,
            w,
            sigma,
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
        let d = spec.dim;
        for (m, form) in spec.members.iter().zip(&spec.forms) {
            let vals = m.tape.eval(src, None)?;
            let mut adj = vec![0.0_f64; m.tape.len()];
            match form {
                MemberForm::Scalar { r, family } => {
                    let r0 = vals[r.offset as usize];
                    let mut u = 0.0;
                    for &(k, c) in &r.terms {
                        u += self.w[k] * vals[c as usize];
                    }
                    let mut csc = 0.0;
                    for &(k1, c1) in &r.terms {
                        let v1 = vals[c1 as usize];
                        let row = &self.sigma[k1 * d..(k1 + 1) * d];
                        let mut s = 0.0;
                        for &(k2, c2) in &r.terms {
                            s += row[k2] * vals[c2 as usize];
                        }
                        csc += v1 * s;
                    }
                    let (beta, gamma, normal_scale): (f64, f64, Option<(u32, f64)>) = match family {
                        ScalarFamily::Normal => {
                            let s_node = m.args[2];
                            let s = vals[s_node as usize];
                            (0.0, 1.0 / (s * s), Some((s_node, s)))
                        }
                        ScalarFamily::StdNormal => (0.0, 1.0, None),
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
                                let (da, db, dg) =
                                    wiener::drift_quadratic(&dt, &dx, &dv, *boundary)?;
                                adj[node as usize] += da.d + db.d * res_m + dg.d * d_g;
                            }
                            (b, g, None)
                        }
                    };
                    let res_m = r0 + u;
                    adj[r.offset as usize] += beta - gamma * res_m;
                    for &(k1, c1) in &r.terms {
                        let row = &self.sigma[k1 * d..(k1 + 1) * d];
                        let mut sigma_c = 0.0;
                        for &(k2, c2) in &r.terms {
                            sigma_c += row[k2] * vals[c2 as usize];
                        }
                        adj[c1 as usize] +=
                            self.w[k1] * (beta - gamma * r0) - gamma * (u * self.w[k1] + sigma_c);
                    }
                    if let Some((s_node, s)) = normal_scale {
                        adj[s_node as usize] += (gamma * (res_m * res_m + csc) - 1.0) / s;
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
                    // Precompute indices of eliminated and kept columns.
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

                    if let (Some(h), true, NoiseKind::SharedSigma) =
                        (&lg.hoisted, lg.hoistable(), lg.noise)
                    {
                        let p = lg.p;
                        #[allow(clippy::cast_precision_loss)]
                        let nf = lg.n as f64;
                        let s_node = m.args[noise0];
                        let sigma = vals[s_node as usize];
                        let tau = 1.0 / (sigma * sigma);
                        let o = matches!(lg.offset, OffsetKind::Scalar)
                            .then(|| vals[m.args[p] as usize]);
                        // Joint coefficient vector `z`: eliminated entries use `w[k]`, kept use `arg[j]`.
                        let z: Vec<f64> = cols
                            .iter()
                            .enumerate()
                            .map(|(j, c)| match *c {
                                Some(k) => self.w[k],
                                None => vals[m.args[j] as usize],
                            })
                            .collect();
                        // Single `O(p^2)` Gram matvec `gz = G z`.
                        let mut gz = vec![0.0; p];
                        for j in 0..p {
                            let grow = &h.gram[j * p..(j + 1) * p];
                            let mut acc = 0.0;
                            for (&gjl, &zl) in grow.iter().zip(&z) {
                                acc += gjl * zl;
                            }
                            gz[j] = acc;
                        }
                        // Kept coordinate adjoints: `d E / d x_j = tau * (g_j - (G z)_j)`.
                        for &j in &kept_cols {
                            let gj = h.aty[j] - o.map_or(0.0, |ov| ov * h.at1[j]);
                            adj[m.args[j] as usize] += tau * (gj - gz[j]);
                        }
                        // Scalar offset adjoint: `d E / d o = tau * (sum_y - n * o - (A^T 1)^T z)`.
                        if let Some(ov) = o {
                            let at1_dot_z: f64 = h.at1.iter().zip(&z).map(|(&a, &zv)| a * zv).sum();
                            adj[m.args[p] as usize] += tau * (h.sum_y - nf * ov - at1_dot_z);
                        }
                        // Noise scale adjoint: `d E / d sigma = (tau * (Q(z, o) + tr(G_EE Sigma)) - n) / sigma`.
                        if !m.tape.is_const(s_node) {
                            let mut quad_mean =
                                h.yty + o.map_or(0.0, |ov| -2.0 * ov * h.sum_y + nf * ov * ov);
                            for j in 0..p {
                                let gj = h.aty[j] - o.map_or(0.0, |ov| ov * h.at1[j]);
                                quad_mean += z[j] * (gz[j] - 2.0 * gj);
                            }
                            let mut tr_term = 0.0;
                            for &(j1, k1) in &elim_cols {
                                let grow = &h.gram[j1 * p..(j1 + 1) * p];
                                let srow = &self.sigma[k1 * d..(k1 + 1) * d];
                                let mut acc = 0.0;
                                for &(j2, k2) in &elim_cols {
                                    acc += grow[j2] * srow[k2];
                                }
                                tr_term += acc;
                            }
                            adj[s_node as usize] += (tau * (quad_mean + tr_term) - nf) / sigma;
                        }
                    } else {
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
                                u -= a1 * self.w[k1];
                                let srow = &self.sigma[k1 * d..(k1 + 1) * d];
                                let mut sc = 0.0;
                                for &(j2, k2) in &elim_cols {
                                    sc += srow[k2] * row[j2];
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
                                    u += self.w[k] * vals[c as usize];
                                }
                                let mut csc = 0.0;
                                for &(k1, c1) in &ri.terms {
                                    let v1 = vals[c1 as usize];
                                    let srow = &self.sigma[k1 * d..(k1 + 1) * d];
                                    let mut s = 0.0;
                                    for &(k2, c2) in &ri.terms {
                                        s += srow[k2] * vals[c2 as usize];
                                    }
                                    csc += v1 * s;
                                }
                                let res_m = r0 + u;
                                adj[qi_node as usize] += 0.5 * (1.0 / qi - (res_m * res_m + csc));
                                adj[ri.offset as usize] += -qi * res_m;
                                for &(k1, c1) in &ri.terms {
                                    let srow = &self.sigma[k1 * d..(k1 + 1) * d];
                                    let mut sigma_c = 0.0;
                                    for &(k2, c2) in &ri.terms {
                                        sigma_c += srow[k2] * vals[c2 as usize];
                                    }
                                    adj[c1 as usize] += -qi * (res_m * self.w[k1] + sigma_c);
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
                            // Residual mean `res_i = r0_i + sum_{(k, c)} c_{ik} w_k`.
                            let mut res = vec![0.0; dm];
                            for i in 0..dm {
                                let mut v = vals[r[i].offset as usize];
                                for &(k, c) in &r[i].terms {
                                    v += vals[c as usize] * self.w[k];
                                }
                                res[i] = v;
                            }
                            // `q_res = Q0 * res` and `quad_mean = res^T Q0 res` (skips zero entries).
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
                                        .map(|f| {
                                            f.terms.first().map(|&(k, c)| (k, vals[c as usize]))
                                        })
                                        .collect();
                                    let mut tr_term = 0.0;
                                    for i in 0..dm {
                                        let Some((ki, ci)) = single[i] else {
                                            continue;
                                        };
                                        let qrow = &q0[i * dm..(i + 1) * dm];
                                        let srow = &self.sigma[ki * d..(ki + 1) * d];
                                        let mut acc = 0.0;
                                        for j in 0..dm {
                                            let qij = qrow[j];
                                            if qij != 0.0
                                                && let Some((kj, cj)) = single[j]
                                            {
                                                acc += qij * cj * srow[kj];
                                            }
                                        }
                                        tr_term += ci * acc;
                                    }
                                    adj[s_node as usize] += 0.5 * (rf / s - (quad_mean + tr_term));
                                }
                            } else {
                                // General sparse `C`: compute `(C Sigma)_{i, l}` for active `w`
                                // coordinates `l`, then `(Q0 C Sigma)_{i, k}` for every `(k, c)`.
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
                                        let srow = &self.sigma[k * d..(k + 1) * d];
                                        for (loc_l, &wl) in active_w.iter().enumerate() {
                                            cs_row[loc_l] += cv * srow[wl];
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
                                        adj[c as usize] += -s * (q_res[i] * self.w[k] + qcs_ik);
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
            m.tape.reverse_grad(&vals, &mut adj, slot_grad);
        }
        Ok(true)
    }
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
    let Quadratic { mut p, b, .. } = assemble(spec, src)?;
    let d = spec.dim;
    linalg::cholesky_f64(&mut p, d)?;
    let mut mean = b;
    linalg::solve_lower(&p, d, &mut mean);
    linalg::solve_upper_t(&p, d, &mut mean);
    Ok((mean, p))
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
