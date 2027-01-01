//! Generic (single-definition) factor log-densities.

use super::expr::SlotSource;
use super::{
    FactorKind, FactorNode, LinearGaussianSpec, MvnPrecSpec, NoiseKind, OffsetKind, PrecisionKind,
};
use crate::array_map::CmpOp;
use crate::error::{IrError, IrResult};
use crate::scalar::{Dual, Real};
use crate::wiener::{self, Boundary};
use numenomics_core::special::{self, HALF_LN_2PI};

/// Stable `ln(1 - e^d)` for `d < 0`.
pub(crate) fn log1m_exp<T: Real>(d: &T) -> T {
    if d.value() > -core::f64::consts::LN_2 {
        (-d.exp_m1()).ln()
    } else {
        (-d.exp()).ln_1p()
    }
}

/// Log-density of one factor at the slot values supplied by `src`.
///
/// # Errors
/// Propagates semantics errors (opaque leaves without the needed extension, interval
/// boxes touching a Wiener wall, ...).
pub(crate) fn log_density<T: Real>(f: &FactorNode, src: &dyn SlotSource<T>) -> IrResult<T> {
    match &f.kind {
        FactorKind::AggregatedCell(cell) => {
            let member_vals = cell.member.tape.eval(src, None)?;
            let base = log_density_from_vals(&cell.member, &member_vals, src)?;
            #[allow(clippy::cast_precision_loss)]
            let n = cell.count as f64;
            return Ok(base.scale(n));
        }
        FactorKind::GaussianMarginal(g) => {
            return crate::planner::gaussian::marginal_log_density(g, src);
        }
        FactorKind::DiscreteMarginal(d) => {
            return crate::planner::discrete::marginal_log_density(d, src);
        }
        FactorKind::OrderedPrefixMarginal(o) => {
            return crate::planner::ordinal::marginal_log_density(o, src);
        }
        _ => {}
    }
    let vals = f.tape.eval(src, None)?;
    log_density_from_vals(f, &vals, src)
}

/// `true` if `kind` has a closed-form `O(cost(value))` reverse-mode argument adjoint.
const fn has_analytic_reverse(kind: &FactorKind) -> bool {
    matches!(
        kind,
        FactorKind::LinearGaussian(_)
            | FactorKind::MultiNormalPrec(_)
            | FactorKind::MultinomialLogit { .. }
            | FactorKind::Multinomial { .. }
            | FactorKind::CategoricalLogit { .. }
            | FactorKind::Categorical { .. }
            | FactorKind::OrderedLogistic { .. }
            | FactorKind::OrderedProbit { .. }
            | FactorKind::SelectExpression { .. }
            | FactorKind::CondBranchExpression(_)
    )
}

/// Value of `f` with its slot gradient added to `slot_grad`, by reverse mode through the
/// tape. Vector/matrix factor families compute exact closed-form argument adjoints in a
/// single pass; remaining tape factors differentiate the density in its own live arguments
/// forward (one pass per distinct argument), so a GLM row costs `O(|tape|)` whatever its
/// number of predictors.
///
/// Returns `None`, with `slot_grad` untouched, when forward mode per coordinate is the
/// better or only choice: planner marginals, opaque leaves, and non-analytic factors that
/// read no more than one coordinate beyond their live argument count. The choice never
/// depends on the point or on any subset of requested coordinates.
///
/// # Errors
/// See [`log_density`].
pub(crate) fn reverse_grad(
    f: &FactorNode,
    src: &dyn SlotSource<f64>,
    slot_grad: &mut [f64],
) -> IrResult<Option<f64>> {
    // An aggregated cell is `count` copies of its member template.
    let (node, scale) = match &f.kind {
        #[allow(clippy::cast_precision_loss)]
        FactorKind::AggregatedCell(cell) => (&*cell.member, cell.count as f64),
        _ => (f, 1.0),
    };
    if node.kind.is_marginal()
        || matches!(
            node.kind,
            FactorKind::OpaqueLeaf(_)
                | FactorKind::CompiledOpaque(_)
                | FactorKind::AggregatedCell(_)
        )
    {
        return Ok(None);
    }
    if has_analytic_reverse(&node.kind) {
        if f.scope.is_empty() {
            return Ok(None);
        }
        let vals = node.tape.eval(src, None)?;
        let mut adj = vec![0.0; vals.len()];
        let value = analytic_reverse_args(node, scale, &vals, &mut adj);
        if value.is_finite() {
            node.tape.reverse_grad(&vals, &mut adj, slot_grad);
        }
        return Ok(Some(if matches!(f.kind, FactorKind::AggregatedCell(_)) {
            value.scale(scale)
        } else {
            value
        }));
    }
    // Two forward passes cost no more than a value, one argument pass and a reverse sweep.
    if f.scope.len() <= 2 {
        return Ok(None);
    }
    let mut roots: Vec<u32> = node
        .args
        .iter()
        .copied()
        .filter(|&a| !node.tape.is_const(a))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    if roots.len() + 1 >= f.scope.len() {
        return Ok(None);
    }
    let vals = node.tape.eval(src, None)?;
    let value = log_density_from_vals(node, &vals, src)?;
    let mut duals: Vec<Dual<f64>> = vals.iter().map(|&v| Dual::constant(v)).collect();
    let mut adj = vec![0.0; vals.len()];
    let dual_src = Primal(src);
    for &r in &roots {
        let r = r as usize;
        duals[r].d = 1.0;
        adj[r] = scale * log_density_from_vals(node, &duals, &dual_src)?.d;
        duals[r].d = 0.0;
    }
    node.tape.reverse_grad(&vals, &mut adj, slot_grad);
    Ok(Some(if matches!(f.kind, FactorKind::AggregatedCell(_)) {
        value.scale(scale)
    } else {
        value
    }))
}

/// Exact `d/dx ln Phi(x) = phi(x) / Phi(x)`, computed stably in log space.
#[inline]
fn normal_lcdf_deriv(x: f64, lp: f64) -> f64 {
    ((-0.5 * x * x) - lp).exp() * (-HALF_LN_2PI).exp()
}

/// Closed-form single-pass value and argument adjoints for multi-argument factor families.
///
/// The primal value matches [`log_density_from_vals::<f64>`] operation for operation so
/// `eval_log_density_grad` stays bit-identical to `eval_log_density`.
#[allow(clippy::too_many_lines)]
fn analytic_reverse_args(node: &FactorNode, scale: f64, vals: &[f64], adj: &mut [f64]) -> f64 {
    let args = &node.args;
    let a = |i: usize| vals[args[i] as usize];
    match &node.kind {
        FactorKind::LinearGaussian(spec) => linear_gaussian_reverse(spec, args, scale, vals, adj),
        FactorKind::MultiNormalPrec(spec) => mvn_prec_reverse(spec, args, scale, vals, adj),
        FactorKind::MultinomialLogit { counts } => {
            let k_len = counts.len();
            let etas: Vec<f64> = (0..k_len).map(a).collect();
            let total = etas.iter().enumerate().fold(0.0, |acc, (i, &e)| {
                #[allow(clippy::cast_precision_loss)]
                let ci = counts[i] as f64;
                acc + e * ci
            });
            #[allow(clippy::cast_precision_loss)]
            let n_total = counts.iter().sum::<u64>() as f64;
            let lse = special::log_sum_exp(&etas);
            let lp = multinomial_const(counts) + total - lse * n_total;
            if lp.is_finite() && lse.is_finite() {
                for (i, &ci_u) in counts.iter().enumerate() {
                    #[allow(clippy::cast_precision_loss)]
                    let ci = ci_u as f64;
                    let p_i = (etas[i] - lse).exp();
                    adj[args[i] as usize] += scale * (ci - n_total * p_i);
                }
            }
            lp
        }
        FactorKind::Multinomial { counts } => {
            let lp = multinomial_const(counts) + term_sum(counts, &|i| a(i).ln());
            if lp.is_finite() {
                for (i, &ci) in counts.iter().enumerate() {
                    if ci > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let cf = ci as f64;
                        adj[args[i] as usize] += scale * (cf / a(i));
                    }
                }
            }
            lp
        }
        FactorKind::CategoricalLogit { k, n_cat } => {
            let etas: Vec<f64> = (0..*n_cat).map(a).collect();
            let lse = special::log_sum_exp(&etas);
            let lp = etas[*k - 1] - lse;
            if lp.is_finite() && lse.is_finite() {
                for (i, &eta_i) in etas.iter().enumerate() {
                    let p_i = (eta_i - lse).exp();
                    let ind = if i + 1 == *k { 1.0 } else { 0.0 };
                    adj[args[i] as usize] += scale * (ind - p_i);
                }
            }
            lp
        }
        FactorKind::Categorical { k, .. } => {
            let p = a(*k - 1);
            let lp = p.ln();
            if lp.is_finite() {
                adj[args[*k - 1] as usize] += scale / p;
            }
            lp
        }
        FactorKind::OrderedLogistic { k, n_cat } => {
            let (k, n_cat) = (*k, *n_cat);
            let eta = a(0);
            if k == 1 {
                let x = a(1) - eta;
                let lp = x.log_sigmoid();
                if lp.is_finite() {
                    let g = scale * special::sigmoid(-x);
                    adj[args[1] as usize] += g;
                    adj[args[0] as usize] -= g;
                }
                lp
            } else if k == n_cat {
                let x = eta - a(n_cat - 1);
                let lp = x.log_sigmoid();
                if lp.is_finite() {
                    let g = scale * special::sigmoid(-x);
                    adj[args[0] as usize] += g;
                    adj[args[n_cat - 1] as usize] -= g;
                }
                lp
            } else {
                let d_lo = eta - a(k - 1);
                let d_hi = eta - a(k);
                let lo = d_lo.log_sigmoid();
                let hi = d_hi.log_sigmoid();
                let diff = hi - lo;
                let lp = lo + log1m_exp(&diff);
                if lp.is_finite() {
                    let w = if diff > -core::f64::consts::LN_2 {
                        diff.exp() / (-diff.exp_m1())
                    } else {
                        let e = diff.exp();
                        e / (1.0 - e)
                    };
                    // Multiply `(1 + w)` by `sigmoid(-d_lo)` before scaling so extreme positive
                    // tails never overflow `scale * w`.
                    let g_lo = (1.0 + w) * special::sigmoid(-d_lo);
                    let g_hi = -w * special::sigmoid(-d_hi);
                    adj[args[0] as usize] += scale * (g_lo + g_hi);
                    adj[args[k - 1] as usize] -= scale * g_lo;
                    adj[args[k] as usize] -= scale * g_hi;
                }
                lp
            }
        }
        FactorKind::SelectExpression { cmp } => {
            let (av, bv) = (a(0), a(1));
            if av.is_nan() || bv.is_nan() {
                adj[args[2] as usize] += f64::NAN;
                adj[args[3] as usize] += f64::NAN;
                f64::NAN
            } else if CmpOp::from(*cmp).eval(av, bv) {
                adj[args[2] as usize] += scale;
                a(2)
            } else {
                adj[args[3] as usize] += scale;
                a(3)
            }
        }
        FactorKind::CondBranchExpression(spec) => {
            if 2usize.checked_add(spec.n_captured) != Some(args.len()) {
                return f64::NAN;
            }
            let (av, bv) = (a(0), a(1));
            if av.is_nan() || bv.is_nan() {
                return f64::NAN;
            }
            let (tape, root) = if CmpOp::from(spec.cmp).eval(av, bv) {
                (&spec.then_tape, spec.then_root)
            } else {
                (&spec.else_tape, spec.else_root)
            };
            let caps: Vec<f64> = (0..spec.n_captured).map(|j| a(2 + j)).collect();
            let Ok(sub_vals) = tape.eval(&SliceSlotSource(&caps), None) else {
                return f64::NAN;
            };
            let raw = sub_vals[root as usize];
            let lp = spec.scale * raw;
            if lp.is_finite() && spec.scale != 0.0 {
                let mut sub_adj = vec![0.0_f64; sub_vals.len()];
                sub_adj[root as usize] = scale * spec.scale;
                let mut cap_grad = vec![0.0_f64; spec.n_captured];
                tape.reverse_grad(&sub_vals, &mut sub_adj, &mut cap_grad);
                for (j, &cg) in cap_grad.iter().enumerate() {
                    adj[args[2 + j] as usize] += cg;
                }
            }
            lp
        }
        FactorKind::OrderedProbit { k, n_cat } => {
            let (k, n_cat) = (*k, *n_cat);
            let eta = a(0);
            if k == 1 {
                let x = a(1) - eta;
                let lp = x.normal_lcdf();
                if lp.is_finite() {
                    let g = scale * normal_lcdf_deriv(x, lp);
                    adj[args[1] as usize] += g;
                    adj[args[0] as usize] -= g;
                }
                lp
            } else if k == n_cat {
                let x = eta - a(n_cat - 1);
                let lp = x.normal_lcdf();
                if lp.is_finite() {
                    let g = scale * normal_lcdf_deriv(x, lp);
                    adj[args[0] as usize] += g;
                    adj[args[n_cat - 1] as usize] -= g;
                }
                lp
            } else {
                let d_lo = a(k - 1) - eta;
                let d_hi = a(k) - eta;
                let lp = if d_lo > 0.0 {
                    let hi = d_lo.normal_lccdf();
                    let lo = d_hi.normal_lccdf();
                    f64::log_diff_exp(&hi, &lo)
                } else {
                    let lo = d_lo.normal_lcdf();
                    let hi = d_hi.normal_lcdf();
                    f64::log_diff_exp(&hi, &lo)
                };
                if lp.is_finite() {
                    // Exact log-space ratios `phi(d_hi) / (Phi(d_hi) - Phi(d_lo))` and
                    // `phi(d_lo) / (Phi(d_hi) - Phi(d_lo))`, avoiding overflow in extreme tails.
                    let g_hi = ((-0.5 * d_hi * d_hi) - HALF_LN_2PI - lp).exp();
                    let g_lo = ((-0.5 * d_lo * d_lo) - HALF_LN_2PI - lp).exp();
                    adj[args[k] as usize] += scale * g_hi;
                    adj[args[k - 1] as usize] -= scale * g_lo;
                    adj[args[0] as usize] += scale * (g_lo - g_hi);
                }
                lp
            }
        }
        _ => unreachable!("analytic_reverse_args called on unsupported factor kind"),
    }
}

/// Single-sweep value + reverse argument adjoints for [`LinearGaussianSpec`].
fn linear_gaussian_reverse(
    spec: &LinearGaussianSpec,
    args: &[u32],
    scale: f64,
    vals: &[f64],
    adj: &mut [f64],
) -> f64 {
    let (n, p) = (spec.n, spec.p);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let n_off = match spec.offset {
        OffsetKind::None => 0,
        OffsetKind::Scalar => 1,
        OffsetKind::PerRow => n,
    };
    let x: Vec<f64> = (0..p).map(|j| vals[args[j] as usize]).collect();
    let noise0 = p + n_off;
    match spec.noise {
        NoiseKind::SharedSigma => {
            let sigma = vals[args[noise0] as usize];
            if let (Some(h), true) = (&spec.hoisted, spec.hoistable()) {
                let o = match spec.offset {
                    OffsetKind::Scalar => Some(vals[args[p] as usize]),
                    _ => None,
                };
                let mut rr = h.yty;
                let mut lin = 0.0;
                let mut gx = vec![0.0; p];
                let mut coefs = vec![0.0; p];
                for j in 0..p {
                    let mut coef = h.aty[j];
                    if let Some(ov) = o {
                        coef -= ov * h.at1[j];
                    }
                    coefs[j] = coef;
                    lin += coef * x[j];
                    let grow = &h.gram[j * p..(j + 1) * p];
                    let mut row = 0.0;
                    for k in 0..p {
                        let g = grow[k];
                        if g != 0.0 {
                            row += x[k] * g;
                        }
                    }
                    gx[j] = row;
                    rr += row * x[j];
                }
                rr -= lin * 2.0;
                if let Some(ov) = o {
                    rr = rr - ov * (2.0 * h.sum_y) + (ov * ov) * nf;
                }
                let lp = -sigma.ln() * nf - (nf * HALF_LN_2PI) - rr / ((sigma * sigma) * 2.0);
                if lp.is_finite() {
                    let inv_s2 = 1.0 / (sigma * sigma);
                    let s_tau = scale * inv_s2;
                    for j in 0..p {
                        adj[args[j] as usize] += s_tau * (coefs[j] - gx[j]);
                    }
                    if let Some(ov) = o {
                        let at1_dot_x: f64 = h.at1.iter().zip(&x).map(|(&a, &xj)| a * xj).sum();
                        adj[args[p] as usize] += s_tau * (h.sum_y - nf * ov - at1_dot_x);
                    }
                    adj[args[noise0] as usize] += scale * (inv_s2 * rr - nf) / sigma;
                }
                lp
            } else {
                let mut rr = 0.0;
                let mut at_res = vec![0.0; p];
                let mut sum_res = 0.0;
                let mut res_per_row = if matches!(spec.offset, OffsetKind::PerRow) {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                };
                for r in 0..n {
                    let row = &spec.design[r * p..(r + 1) * p];
                    let mut m = match spec.offset {
                        OffsetKind::None => 0.0,
                        OffsetKind::Scalar => vals[args[p] as usize],
                        OffsetKind::PerRow => vals[args[p + r] as usize],
                    };
                    for (aij, &xj) in row.iter().zip(&x) {
                        if *aij != 0.0 {
                            m += xj * *aij;
                        }
                    }
                    let res = spec.y[r] - m;
                    rr += res * res;
                    sum_res += res;
                    if matches!(spec.offset, OffsetKind::PerRow) {
                        res_per_row.push(res);
                    }
                    for (acc, &aij) in at_res.iter_mut().zip(row) {
                        *acc += aij * res;
                    }
                }
                let lp = -sigma.ln() * nf - (nf * HALF_LN_2PI) - rr / ((sigma * sigma) * 2.0);
                if lp.is_finite() {
                    let inv_s2 = 1.0 / (sigma * sigma);
                    let s_tau = scale * inv_s2;
                    for j in 0..p {
                        adj[args[j] as usize] += s_tau * at_res[j];
                    }
                    match spec.offset {
                        OffsetKind::None => {}
                        OffsetKind::Scalar => adj[args[p] as usize] += s_tau * sum_res,
                        OffsetKind::PerRow => {
                            for (r, &res) in res_per_row.iter().enumerate() {
                                adj[args[p + r] as usize] += s_tau * res;
                            }
                        }
                    }
                    adj[args[noise0] as usize] += scale * (inv_s2 * rr - nf) / sigma;
                }
                lp
            }
        }
        NoiseKind::PerRowLogVariance => {
            let mut lp = -nf * HALF_LN_2PI;
            let mut x_adj = vec![0.0; p];
            let mut scalar_off_adj = 0.0;
            // Defer writing into `adj` until `lp.is_finite()` is known.
            let mut row_lv_adj = Vec::with_capacity(n);
            let mut row_off_adj = if matches!(spec.offset, OffsetKind::PerRow) {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            };
            for r in 0..n {
                let row = &spec.design[r * p..(r + 1) * p];
                let mut m = match spec.offset {
                    OffsetKind::None => 0.0,
                    OffsetKind::Scalar => vals[args[p] as usize],
                    OffsetKind::PerRow => vals[args[p + r] as usize],
                };
                for (aij, &xj) in row.iter().zip(&x) {
                    if *aij != 0.0 {
                        m += xj * *aij;
                    }
                }
                let lv = vals[args[noise0 + r] as usize];
                let res = spec.y[r] - m;
                let res2 = res * res;
                let inv_v = (-lv).exp();
                lp = lp - lv * 0.5 - (res2 * inv_v) * 0.5;
                row_lv_adj.push(scale * (-0.5 + 0.5 * res2 * inv_v));
                let g_m = scale * res * inv_v;
                match spec.offset {
                    OffsetKind::None => {}
                    OffsetKind::Scalar => scalar_off_adj += g_m,
                    OffsetKind::PerRow => row_off_adj.push(g_m),
                }
                for (acc, &aij) in x_adj.iter_mut().zip(row) {
                    *acc += g_m * aij;
                }
            }
            if lp.is_finite() {
                for j in 0..p {
                    adj[args[j] as usize] += x_adj[j];
                }
                match spec.offset {
                    OffsetKind::None => {}
                    OffsetKind::Scalar => adj[args[p] as usize] += scalar_off_adj,
                    OffsetKind::PerRow => {
                        for (r, &g_m) in row_off_adj.iter().enumerate() {
                            adj[args[p + r] as usize] += g_m;
                        }
                    }
                }
                for (r, &g_lv) in row_lv_adj.iter().enumerate() {
                    adj[args[noise0 + r] as usize] += g_lv;
                }
            }
            lp
        }
    }
}

/// Single-sweep value + reverse argument adjoints for [`MvnPrecSpec`].
fn mvn_prec_reverse(
    spec: &MvnPrecSpec,
    args: &[u32],
    scale: f64,
    vals: &[f64],
    adj: &mut [f64],
) -> f64 {
    let d = spec.d;
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    let r: Vec<f64> = (0..d)
        .map(|i| vals[args[i] as usize] - vals[args[d + i] as usize])
        .collect();
    match &spec.prec {
        PrecisionKind::Diagonal => {
            let mut lp = -df * HALF_LN_2PI;
            for (i, &ri) in r.iter().enumerate() {
                let q = vals[args[2 * d + i] as usize];
                lp = lp + q.ln() * 0.5 - (q * (ri * ri)) * 0.5;
            }
            if lp.is_finite() {
                for (i, &ri) in r.iter().enumerate() {
                    let q = vals[args[2 * d + i] as usize];
                    let gr = -scale * q * ri;
                    adj[args[i] as usize] += gr;
                    adj[args[d + i] as usize] -= gr;
                    adj[args[2 * d + i] as usize] += scale * (0.5 / q - 0.5 * ri * ri);
                }
            }
            lp
        }
        PrecisionKind::DenseScaled { q0, log_det_q0 } => {
            mvn_scaled_reverse(d, df, q0, *log_det_q0, &r, args, scale, vals, adj)
        }
        PrecisionKind::SemiDefiniteScaled {
            q0,
            rank,
            log_pdet_q0,
        } => {
            #[allow(clippy::cast_precision_loss)]
            let rf = *rank as f64;
            mvn_scaled_reverse(d, rf, q0, *log_pdet_q0, &r, args, scale, vals, adj)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mvn_scaled_reverse(
    d: usize,
    rf: f64,
    q0: &[f64],
    log_det: f64,
    r: &[f64],
    args: &[u32],
    scale: f64,
    vals: &[f64],
    adj: &mut [f64],
) -> f64 {
    let s = vals[args[2 * d] as usize];
    let mut quad = 0.0;
    let mut qr = vec![0.0; d];
    for i in 0..d {
        let qrow = &q0[i * d..(i + 1) * d];
        let mut row = 0.0;
        for j in 0..d {
            let q = qrow[j];
            if q != 0.0 {
                row += r[j] * q;
            }
        }
        qr[i] = row;
        quad += row * r[i];
    }
    #[allow(clippy::manual_midpoint)]
    let lp = (s.ln() * rf + log_det) * 0.5 - (rf * HALF_LN_2PI) - (s * quad) * 0.5;
    if lp.is_finite() {
        let neg_ss = -scale * s;
        for i in 0..d {
            let gr = neg_ss * qr[i];
            adj[args[i] as usize] += gr;
            adj[args[d + i] as usize] -= gr;
        }
        adj[args[2 * d] as usize] += scale * 0.5 * (rf / s - quad);
    }
    lp
}

/// `f64` slots seen as constants of the forward pass over a factor's arguments.
struct Primal<'a>(&'a dyn SlotSource<f64>);

impl SlotSource<Dual<f64>> for Primal<'_> {
    fn slot(&self, s: usize) -> Dual<f64> {
        Dual::constant(self.0.slot(s))
    }
    fn disc(&self, s: usize) -> i64 {
        self.0.disc(s)
    }
}

/// Log-density given pre-evaluated tape values.
pub(crate) fn log_density_from_vals<T: Real>(
    f: &FactorNode,
    vals: &[T],
    src: &dyn SlotSource<T>,
) -> IrResult<T> {
    let a = |i: usize| vals[f.args[i] as usize].clone();
    let c = T::cst;
    Ok(match &f.kind {
        FactorKind::Normal => normal_lpdf(&a(0), &a(1), &a(2)),
        FactorKind::StdNormal => -a(0).sq().scale(0.5) - c(HALF_LN_2PI),
        FactorKind::StudentT => {
            let (x, nu, mu, sigma) = (a(0), a(1), a(2), a(3));
            let z = (x - mu) / sigma.clone();
            let half_nu1 = nu.add_f(1.0).scale(0.5);
            half_nu1.lgamma()
                - nu.scale(0.5).lgamma()
                - (nu.scale(core::f64::consts::PI)).ln().scale(0.5)
                - sigma.ln()
                - half_nu1 * (z.sq() / nu).ln_1p()
        }
        FactorKind::Gamma => {
            let (x, alpha, beta) = (a(0), a(1), a(2));
            if x.lower() <= 0.0 || alpha.lower() <= 0.0 || beta.lower() <= 0.0 {
                if T::is_enclosure() {
                    return Err(IrError::InvalidInterval(
                        "gamma argument interval reaches <= 0".into(),
                    ));
                }
                c(f64::NEG_INFINITY)
            } else {
                alpha.clone() * beta.ln() - alpha.lgamma() + alpha.add_f(-1.0) * x.ln() - beta * x
            }
        }
        FactorKind::Beta => {
            let (x, p, q) = (a(0), a(1), a(2));
            if x.lower() <= 0.0 || x.upper() >= 1.0 || p.lower() <= 0.0 || q.lower() <= 0.0 {
                if T::is_enclosure() {
                    return Err(IrError::InvalidInterval(
                        "beta argument interval reaches outside (0, 1) or <= 0".into(),
                    ));
                }
                c(f64::NEG_INFINITY)
            } else {
                p.add_f(-1.0) * x.ln()
                    + q.add_f(-1.0) * (-x).ln_1p()
                    + (p.clone() + q.clone()).lgamma()
                    - p.lgamma()
                    - q.lgamma()
            }
        }
        FactorKind::Cauchy => {
            let z = (a(0) - a(1)) / a(2);
            -c(special::LN_PI) - a(2).ln() - z.sq().ln_1p()
        }
        FactorKind::LogNormal => {
            let (x, mu, sigma) = (a(0), a(1), a(2));
            if x.lower() <= 0.0 || sigma.lower() <= 0.0 {
                if T::is_enclosure() {
                    return Err(IrError::InvalidInterval(
                        "log_normal argument interval reaches <= 0".into(),
                    ));
                }
                c(f64::NEG_INFINITY)
            } else {
                let lx = x.ln();
                let z = (lx.clone() - mu) / sigma.clone();
                -z.sq().scale(0.5) - sigma.ln() - c(HALF_LN_2PI) - lx
            }
        }
        FactorKind::InvGamma => {
            let (x, alpha, beta) = (a(0), a(1), a(2));
            if x.lower() <= 0.0 || alpha.lower() <= 0.0 || beta.lower() <= 0.0 {
                if T::is_enclosure() {
                    return Err(IrError::InvalidInterval(
                        "inv_gamma argument interval reaches <= 0".into(),
                    ));
                }
                c(f64::NEG_INFINITY)
            } else {
                alpha.clone() * beta.ln() - alpha.lgamma() - alpha.add_f(1.0) * x.ln() - beta / x
            }
        }
        FactorKind::Exponential => {
            let (x, lam) = (a(0), a(1));
            if x.lower() < 0.0 {
                if T::is_enclosure() {
                    return Err(IrError::InvalidInterval(
                        "exponential outcome interval reaches below 0".into(),
                    ));
                }
                c(f64::NEG_INFINITY)
            } else {
                lam.ln() - lam * x
            }
        }
        FactorKind::Poisson { k } => {
            let lam = a(0);
            #[allow(clippy::cast_precision_loss)]
            let kf = *k as f64;
            let lk = c(-special::lgamma(kf + 1.0));
            if *k == 0 {
                -lam + lk
            } else {
                c(kf) * lam.ln() - lam + lk
            }
        }
        FactorKind::PoissonLog { k } => {
            let eta = a(0);
            #[allow(clippy::cast_precision_loss)]
            let kf = *k as f64;
            let lk = c(-special::lgamma(kf + 1.0));
            if *k == 0 {
                -eta.exp() + lk
            } else {
                c(kf) * eta.clone() - eta.exp() + lk
            }
        }
        FactorKind::BernoulliLogit { y } => {
            let eta = a(0);
            if *y {
                -(-eta).softplus()
            } else {
                -eta.softplus()
            }
        }
        FactorKind::OrderedLogistic { k, n_cat } => {
            let (k, n_cat) = (*k, *n_cat);
            let eta = a(0);
            let cut = |j: usize| a(j); // c_j is argument j (1-based cutpoints)
            if k == 1 {
                (cut(1) - eta).log_sigmoid()
            } else if k == n_cat {
                (eta - cut(n_cat - 1)).log_sigmoid()
            } else {
                let lo = (eta.clone() - cut(k - 1)).log_sigmoid();
                let hi = (eta - cut(k)).log_sigmoid();
                lo.clone() + log1m_exp(&(hi - lo))
            }
        }
        FactorKind::LinearGaussian(spec) => linear_gaussian(spec, &|i| a(i)),
        FactorKind::MultiNormalPrec(spec) => mvn_prec(spec, &|i| a(i)),
        FactorKind::WienerFirstPassage { rt, boundary } => {
            let (aa, ndt, w, v) = (a(0), a(1), a(2), a(3));
            let t = c(*rt) - ndt;
            match boundary {
                Boundary::Upper => wiener::upper_lpdf_decision_time(&t, &aa, &w, &v)?,
                Boundary::Lower => wiener::upper_lpdf_decision_time(&t, &aa, &(c(1.0) - w), &(-v))?,
            }
        }
        FactorKind::WienerSurvival { rt } => {
            let (aa, ndt, w, v) = (a(0), a(1), a(2), a(3));
            let t = c(*rt) - ndt;
            wiener::wiener_lccdf_decision_time(&t, &aa, &w, &v)?
        }
        FactorKind::FiniteDiscreteTable(t) => {
            let values: Vec<i64> = t.vars.iter().map(|&s| src.disc(s)).collect();
            match t.index(&values) {
                Some(i) => a(i),
                None => c(f64::NEG_INFINITY),
            }
        }
        FactorKind::LogBarrier { n } => a(0).ln().scale(*n),
        FactorKind::OpaqueLeaf(spec) => {
            let args: Vec<T> = (0..f.args.len()).map(a).collect();
            let h = spec
                .handle
                .as_ref()
                .ok_or_else(|| IrError::SemanticsUnavailable {
                    semantics: "log_density",
                    factor: f.label.clone(),
                    reason: format!(
                        "opaque leaf `{}` has no evaluation backend attached",
                        spec.name
                    ),
                })?;
            T::opaque_eval(h.as_ref(), &f.label, &args)?
        }
        FactorKind::CompiledOpaque(spec) => {
            let args: Vec<T> = (0..f.args.len()).map(a).collect();
            let ev = spec.eval().ok_or_else(|| IrError::SemanticsUnavailable {
                semantics: "log_density",
                factor: f.label.clone(),
                reason: format!(
                    "compiled opaque factor `{}` has no evaluator attached",
                    spec.name
                ),
            })?;
            T::opaque_eval(ev, &f.label, &args)?
        }
        FactorKind::OrderedProbit { k, n_cat } => {
            let (k, n_cat) = (*k, *n_cat);
            let eta = a(0);
            let cut = |j: usize| a(j);
            if k == 1 {
                (cut(1) - eta).normal_lcdf()
            } else if k == n_cat {
                (eta - cut(n_cat - 1)).normal_lcdf()
            } else {
                let d_lo = cut(k - 1) - eta.clone();
                let d_hi = cut(k) - eta;
                // Reflect positive-tail differences via Phi(d_hi) - Phi(d_lo) =
                // Phi(-d_lo) - Phi(-d_hi) so log_diff_exp never subtracts two ~0 log-CDFs.
                if d_lo.value() > 0.0 {
                    let hi = d_lo.normal_lccdf();
                    let lo = d_hi.normal_lccdf();
                    T::log_diff_exp(&hi, &lo)
                } else {
                    let lo = d_lo.normal_lcdf();
                    let hi = d_hi.normal_lcdf();
                    T::log_diff_exp(&hi, &lo)
                }
            }
        }
        FactorKind::Categorical { k, .. } => a(*k - 1).ln(),
        FactorKind::CategoricalLogit { k, n_cat } => {
            let etas: Vec<T> = (0..*n_cat).map(a).collect();
            etas[k - 1].clone() - T::logsumexp(&etas)
        }
        FactorKind::Multinomial { counts } => {
            c(multinomial_const(counts)) + term_sum(counts, &|i| a(i).ln())
        }
        FactorKind::MultinomialLogit { counts } => {
            let etas: Vec<T> = (0..counts.len()).map(a).collect();
            let total: T = etas.iter().enumerate().fold(T::cst(0.0), |acc, (i, e)| {
                // counts are data; scale by their f64 value exactly as in BinomialLogit.
                #[allow(clippy::cast_precision_loss)]
                let ci = counts[i] as f64;
                acc + e.clone().scale(ci)
            });
            c(multinomial_const(counts)) + total
                - T::logsumexp(&etas).scale(counts.iter().sum::<u64>() as f64)
        }
        FactorKind::Binomial { y, n } => {
            #[allow(clippy::cast_precision_loss)]
            let (yf, nf) = (*y as f64, *n as f64);
            let p = a(0);
            let mut out = c(binomial_const(*y, *n));
            if *y > 0 {
                out = out + p.clone().ln().scale(yf);
            }
            if *y < *n {
                out = out + (-p).ln_1p().scale(nf - yf);
            }
            out
        }
        FactorKind::BinomialLogit { y, n } => {
            #[allow(clippy::cast_precision_loss)]
            let (yf, nf) = (*y as f64, *n as f64);
            let eta = a(0);
            let mut out = c(binomial_const(*y, *n));
            if *y > 0 {
                out = out + eta.clone().log_sigmoid().scale(yf);
            }
            if *y < *n {
                out = out + (-eta).log_sigmoid().scale(nf - yf);
            }
            out
        }
        FactorKind::AggregatedCell(_) => {
            return Err(IrError::InvalidGraph(
                "aggregated cell evaluated through tape path".into(),
            ));
        }
        FactorKind::Expression => a(0),
        FactorKind::SelectExpression { cmp } => T::select_cmp(*cmp, &a(0), &a(1), &a(2), &a(3)),
        FactorKind::CondBranchExpression(spec) => {
            spec.validate(&f.label)?;
            if 2usize.checked_add(spec.n_captured) != Some(f.args.len()) {
                return Err(IrError::InvalidGraph(format!(
                    "factor `{}` (cond_branch_expression) arity mismatch: n_captured={} vs args={}",
                    f.label,
                    spec.n_captured,
                    f.args.len()
                )));
            }
            let lhs = a(0);
            let rhs = a(1);
            let caps: Vec<T> = (0..spec.n_captured).map(|j| a(2 + j)).collect();
            let src_caps = SliceSlotSource(&caps);
            if T::is_enclosure() {
                let then_vals = spec.then_tape.eval(&src_caps, None)?;
                let else_vals = spec.else_tape.eval(&src_caps, None)?;
                T::select_cmp(
                    spec.cmp,
                    &lhs,
                    &rhs,
                    &then_vals[spec.then_root as usize],
                    &else_vals[spec.else_root as usize],
                )
                .scale(spec.scale)
            } else {
                let (av, bv) = (lhs.value(), rhs.value());
                if av.is_nan() || bv.is_nan() {
                    return Ok(T::cst(f64::NAN));
                }
                let (tape, root) = if CmpOp::from(spec.cmp).eval(av, bv) {
                    (&spec.then_tape, spec.then_root)
                } else {
                    (&spec.else_tape, spec.else_root)
                };
                let sub_vals = tape.eval(&src_caps, None)?;
                sub_vals[root as usize].clone().scale(spec.scale)
            }
        }
        FactorKind::GaussianMarginal(_)
        | FactorKind::DiscreteMarginal(_)
        | FactorKind::OrderedPrefixMarginal(_) => {
            return Err(IrError::InvalidGraph(
                "marginal factor evaluated through tape path".into(),
            ));
        }
    })
}

/// `SlotSource` backed by an evaluated slice of captured branch arguments.
struct SliceSlotSource<'a, T>(&'a [T]);

impl<T: Clone> SlotSource<T> for SliceSlotSource<'_, T> {
    fn slot(&self, s: usize) -> T {
        self.0[s].clone()
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// `ln C(n, y)` (binomial coefficient, in log space).
fn binomial_const(y: u64, n: u64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (yf, nf) = (y as f64, n as f64);
    special::lgamma(nf + 1.0) - special::lgamma(yf + 1.0) - special::lgamma(nf - yf + 1.0)
}

/// `ln N! - sum_i ln c_i!` (multinomial coefficient, in log space).
fn multinomial_const(counts: &[u64]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let total: f64 = counts.iter().sum::<u64>() as f64;
    let mut acc = special::lgamma(total + 1.0);
    for &ci in counts {
        #[allow(clippy::cast_precision_loss)]
        let cf = ci as f64;
        acc -= special::lgamma(cf + 1.0);
    }
    acc
}

fn term_sum<T: Real>(counts: &[u64], term: &dyn Fn(usize) -> T) -> T {
    let mut acc = T::cst(0.0);
    for (i, &ci) in counts.iter().enumerate() {
        if ci > 0 {
            #[allow(clippy::cast_precision_loss)]
            let cf = ci as f64;
            acc = acc + term(i).scale(cf);
        }
    }
    acc
}

/// `ln N(x | mu, sigma)`.
pub(crate) fn normal_lpdf<T: Real>(x: &T, mu: &T, sigma: &T) -> T {
    let z = (x.clone() - mu.clone()) / sigma.clone();
    -z.sq().scale(0.5) - sigma.ln() - T::cst(HALF_LN_2PI)
}

/// Linear-Gaussian log-likelihood; uses hoisted sufficient statistics when present.
pub(crate) fn linear_gaussian<T: Real>(spec: &LinearGaussianSpec, a: &dyn Fn(usize) -> T) -> T {
    let (n, p) = (spec.n, spec.p);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let n_off = match spec.offset {
        OffsetKind::None => 0,
        OffsetKind::Scalar => 1,
        OffsetKind::PerRow => n,
    };
    let x: Vec<T> = (0..p).map(a).collect();
    let noise0 = p + n_off;
    let mean_row = |r: usize| {
        let row = &spec.design[r * p..(r + 1) * p];
        let mut m = match spec.offset {
            OffsetKind::None => T::cst(0.0),
            OffsetKind::Scalar => a(p),
            OffsetKind::PerRow => a(p + r),
        };
        for (aij, xj) in row.iter().zip(&x) {
            if *aij != 0.0 {
                m = m + xj.scale(*aij);
            }
        }
        m
    };
    match spec.noise {
        NoiseKind::SharedSigma => {
            let sigma = a(noise0);
            let rr = if let (Some(h), true) = (&spec.hoisted, spec.hoistable()) {
                let o = match spec.offset {
                    OffsetKind::Scalar => Some(a(p)),
                    _ => None,
                };
                let mut rr = T::cst(h.yty);
                let mut lin = T::cst(0.0);
                for j in 0..p {
                    let mut coef = T::cst(h.aty[j]);
                    if let Some(o) = &o {
                        coef = coef - o.scale(h.at1[j]);
                    }
                    lin = lin + coef * x[j].clone();
                    let mut row = T::cst(0.0);
                    for k in 0..p {
                        let g = h.gram[j * p + k];
                        if g != 0.0 {
                            row = row + x[k].scale(g);
                        }
                    }
                    rr = rr + row * x[j].clone();
                }
                rr = rr - lin.scale(2.0);
                if let Some(o) = &o {
                    rr = rr - o.scale(2.0 * h.sum_y) + o.sq().scale(nf);
                }
                rr
            } else {
                let mut rr = T::cst(0.0);
                for r in 0..n {
                    let res = T::cst(spec.y[r]) - mean_row(r);
                    rr = rr + res.sq();
                }
                rr
            };
            -sigma.ln().scale(nf) - T::cst(nf * HALF_LN_2PI) - rr / sigma.sq().scale(2.0)
        }
        NoiseKind::PerRowLogVariance => {
            let mut lp = T::cst(-nf * HALF_LN_2PI);
            for r in 0..n {
                let lv = a(noise0 + r);
                let res = T::cst(spec.y[r]) - mean_row(r);
                lp = lp - lv.scale(0.5) - (res.sq() * (-lv).exp()).scale(0.5);
            }
            lp
        }
    }
}

/// Multivariate normal in precision form.
pub(crate) fn mvn_prec<T: Real>(spec: &MvnPrecSpec, a: &dyn Fn(usize) -> T) -> T {
    let d = spec.d;
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    let r: Vec<T> = (0..d).map(|i| a(i) - a(d + i)).collect();
    match &spec.prec {
        PrecisionKind::Diagonal => {
            let mut lp = T::cst(-df * HALF_LN_2PI);
            for (i, ri) in r.iter().enumerate() {
                let q = a(2 * d + i);
                lp = lp + q.ln().scale(0.5) - (q * ri.sq()).scale(0.5);
            }
            lp
        }
        PrecisionKind::DenseScaled { q0, log_det_q0 } => {
            let s = a(2 * d);
            let mut quad = T::cst(0.0);
            for i in 0..d {
                let mut row = T::cst(0.0);
                for j in 0..d {
                    let q = q0[i * d + j];
                    if q != 0.0 {
                        row = row + r[j].scale(q);
                    }
                }
                quad = quad + row * r[i].clone();
            }
            (s.ln().scale(df) + T::cst(*log_det_q0)).scale(0.5)
                - T::cst(df * HALF_LN_2PI)
                - (s * quad).scale(0.5)
        }
        PrecisionKind::SemiDefiniteScaled {
            q0,
            rank,
            log_pdet_q0,
        } => {
            let s = a(2 * d);
            #[allow(clippy::cast_precision_loss)]
            let rf = *rank as f64;
            let mut quad = T::cst(0.0);
            for i in 0..d {
                let mut row = T::cst(0.0);
                for j in 0..d {
                    let q = q0[i * d + j];
                    if q != 0.0 {
                        row = row + r[j].scale(q);
                    }
                }
                quad = quad + row * r[i].clone();
            }
            (s.ln().scale(rf) + T::cst(*log_pdet_q0)).scale(0.5)
                - T::cst(rf * HALF_LN_2PI)
                - (s * quad).scale(0.5)
        }
    }
}
