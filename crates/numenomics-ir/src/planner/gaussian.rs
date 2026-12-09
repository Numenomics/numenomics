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
    AffineForm, BinOp, FactorKind, FactorNode, LinearGaussianSpec, NoiseKind, OffsetKind,
    PrecisionKind, SlotSource, TNode,
};
use crate::linalg;
use crate::scalar::Real;
use crate::special::HALF_LN_2PI;
use crate::wiener::{self, Boundary};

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

fn add_scalar<T: Real>(
    q: &mut Quadratic<T>,
    d: usize,
    coefs: &[(usize, T)],
    r0: &T,
    alpha: T,
    beta: &T,
    gamma: &T,
) {
    for (k, ck) in coefs {
        let gk = gamma.clone() * ck.clone();
        for (l, cl) in coefs {
            q.p[k * d + l] = q.p[k * d + l].clone() + gk.clone() * cl.clone();
        }
        q.b[*k] = q.b[*k].clone() + (beta.clone() - gamma.clone() * r0.clone()) * ck.clone();
    }
    q.c = q.c.clone() + alpha + beta.clone() * r0.clone() - (gamma.clone() * r0.sq()).scale(0.5);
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
    for (m, form) in spec.members.iter().zip(&spec.forms) {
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
                add_scalar(&mut q, d, &coefs, &r0, alpha, &beta, &gamma);
            }
            MemberForm::LinearGaussian { cols } => {
                let FactorKind::LinearGaussian(lg) = &m.kind else {
                    return Err(IrError::InvalidGraph("member form/kind mismatch".into()));
                };
                assemble_linear_gaussian(&mut q, d, lg, cols, &arg);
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
                            add_scalar(&mut q, d, &terms[i], &r0[i], alpha, &T::cst(0.0), &qi);
                        }
                    }
                    PrecisionKind::DenseScaled { q0, log_det_q0 } => {
                        let s = arg(2 * dm);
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
                                    q.b[*k] =
                                        q.b[*k].clone() - sq.clone() * ck.clone() * r0[j].clone();
                                    for (l, cl) in &terms[j] {
                                        q.p[k * d + l] = q.p[k * d + l].clone()
                                            + sq.clone() * ck.clone() * cl.clone();
                                    }
                                }
                            }
                        }
                        q.c = q.c.clone() + (s.ln().scale(dmf) + T::cst(*log_det_q0)).scale(0.5)
                            - T::cst(dmf * HALF_LN_2PI)
                            - quad0.scale(0.5);
                    }
                    PrecisionKind::SemiDefiniteScaled {
                        q0,
                        rank,
                        log_pdet_q0,
                    } => {
                        let s = arg(2 * dm);
                        #[allow(clippy::cast_precision_loss)]
                        let rf = *rank as f64;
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
                                    q.b[*k] =
                                        q.b[*k].clone() - sq.clone() * ck.clone() * r0[j].clone();
                                    for (l, cl) in &terms[j] {
                                        q.p[k * d + l] = q.p[k * d + l].clone()
                                            + sq.clone() * ck.clone() * cl.clone();
                                    }
                                }
                            }
                        }
                        q.c = q.c.clone() + (s.ln().scale(rf) + T::cst(*log_pdet_q0)).scale(0.5)
                            - T::cst(rf * HALF_LN_2PI)
                            - quad0.scale(0.5);
                    }
                }
            }
        }
    }
    Ok(q)
}

fn assemble_linear_gaussian<T: Real>(
    q: &mut Quadratic<T>,
    d: usize,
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
            q.b[kw] = q.b[kw].clone() + tau.clone() * bj;
            for (l, cl) in cols.iter().enumerate() {
                if let Some(lw) = *cl {
                    let gm = h.gram[j * p + l];
                    if gm != 0.0 {
                        q.p[kw * d + lw] = q.p[kw * d + lw].clone() + tau.scale(gm);
                    }
                }
            }
        }
        q.c =
            q.c.clone() - sigma.ln().scale(nf) - T::cst(nf * HALF_LN_2PI) - (tau * rest).scale(0.5);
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
        add_scalar(q, d, &coefs, &r0, alpha, &T::cst(0.0), &gamma);
    }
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
    let mut quad = T::cst(0.0);
    for yi in &y {
        quad = quad + yi.sq();
    }
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    Ok(c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - linalg::chol_log_det(&p, d).scale(0.5))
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
    Ok(linalg::chol_inverse(&l, spec.dim))
}
