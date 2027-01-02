//! Marginal log-density, reverse-mode adjoints, and exact conditional sampling.

use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;

use crate::error::{IrError, IrResult};
use crate::graph::{FactorKind, FactorNode, NoiseKind, OffsetKind, PrecisionKind, SlotSource};
use crate::linalg;
use crate::scalar::{Dual, Real};
use crate::wiener;

use super::assemble::{
    GaussianMarginalSpec, MemberForm, QuadSink, Quadratic, REST_CANCEL_TOL, ScalarFamily, assemble,
    assemble_into, inv_sigma_fast, log_z_from_factor, scale_by_sigma,
};
use super::cache::{CompiledFastPath, CompiledFastPathInner, with_fast_path};
use super::hoist::{FastEval, FastSlotGrads};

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

    pub(super) fn new_general(
        spec: &GaussianMarginalSpec,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<Self> {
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
