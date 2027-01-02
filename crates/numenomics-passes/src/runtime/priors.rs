//! Scalar priors, expression resolvers, and certificate-factor accounting.

use super::BoundData;
use crate::plan::CompiledPlan;
use numenomics_cert::CertWitness;
use numenomics_core::special::{HALF_LN_2PI, LN_PI, digamma, lgamma, log1p_sq, log1p_sq_div};
use numenomics_model::{
    Atom, DimId, DistFamily, ExprId, ExprKind, FactorId, FaultKind, Literal, Outcome, SourceSpan,
    VarId,
};
use std::collections::BTreeMap;
use std::f64::consts::LN_2;

#[derive(Debug, Clone, Copy)]
pub(super) enum ScalarParamRef {
    Const(f64),
    StateIdx(usize),
}

impl ScalarParamRef {
    pub(super) fn eval(self, theta: &[f64]) -> f64 {
        match self {
            Self::Const(c) => c,
            Self::StateIdx(i) => theta[i],
        }
    }

    pub(super) fn add_grad(self, grad: f64, g_theta: &mut [f64]) {
        if let Self::StateIdx(i) = self {
            g_theta[i] += grad;
        }
    }

    /// Partial with respect to this argument, computed only if it is a state variable.
    fn partial(self, f: impl FnOnce() -> f64) -> f64 {
        match self {
            Self::Const(_) => 0.0,
            Self::StateIdx(_) => f(),
        }
    }
}

/// Surviving prior factor on reduced state variables (scalar, broadcast, or vector).
#[derive(Debug, Clone)]
pub(super) enum PriorKind {
    /// Scalar distribution applied elementwise over `[c_offset .. c_offset + c_len]`.
    Elementwise(Vec<ScalarParamRef>),
    /// `dirichlet(alpha)` on a `Simplex(K)` variable.
    Dirichlet(Vec<f64>),
    /// `lkj_corr_chol(eta)` kernel on a `CholCorr(K)` variable.
    LkjCorrChol { dim: usize, eta: f64 },
}

#[derive(Debug, Clone)]
pub(super) struct PriorFactor {
    pub(super) c_offset: usize,
    pub(super) c_len: usize,
    pub(super) u_offset: usize,
    pub(super) is_unit_interval: bool,
    pub(super) family: DistFamily,
    pub(super) kind: PriorKind,
    pub(super) span: SourceSpan,
}

/// Scalar prior log-density with partials in `x` and in each state-valued argument.
#[derive(Debug, Clone, Copy)]
pub(super) struct ScalarPrior {
    pub(super) logp: f64,
    pub(super) d_x: f64,
    pub(super) d_args: [f64; 3],
}

/// Families that [`scalar_prior_val_grad`] evaluates.
pub(super) const fn has_scalar_prior(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::HalfNormal
            | DistFamily::Cauchy
            | DistFamily::HalfCauchy
            | DistFamily::StudentT
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Beta
            | DistFamily::LogNormal
            | DistFamily::Uniform
    )
}

/// Exact log-density of `x ~ family(args)` and its partials, including the partials in
/// hyperparameters that are themselves sampled.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(super) fn scalar_prior_val_grad(
    family: DistFamily,
    x: f64,
    args: &[ScalarParamRef],
    theta: &[f64],
    site: SourceSpan,
) -> Result<ScalarPrior, Outcome> {
    let arg = |i: usize| args[i].eval(theta);
    let supported = |ok: bool| {
        if ok {
            Ok(())
        } else {
            Err(Outcome::OutsideSupport)
        }
    };
    let (logp, d_x, d_args) = match family {
        DistFamily::Normal => {
            let (mu, s) = (arg(0), arg(1));
            supported(s > 0.0)?;
            let z = (x - mu) / s;
            (
                -HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -z / s,
                [z / s, (z * z - 1.0) / s, 0.0],
            )
        }
        DistFamily::HalfNormal => {
            let s = arg(0);
            supported(x > 0.0 && s > 0.0)?;
            let z = x / s;
            (
                LN_2 - HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -z / s,
                [(z * z - 1.0) / s, 0.0, 0.0],
            )
        }
        DistFamily::LogNormal => {
            let (mu, s) = (arg(0), arg(1));
            supported(x > 0.0 && s > 0.0)?;
            let lx = x.ln();
            let z = (lx - mu) / s;
            (
                -lx - HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -(1.0 + z / s) / x,
                [z / s, (z * z - 1.0) / s, 0.0],
            )
        }
        DistFamily::Cauchy => {
            let (loc, s) = (arg(0), arg(1));
            supported(s > 0.0)?;
            let z = (x - loc) / s;
            let (d_loc, d_s) = if z.abs() > 1e50 {
                let inv = 1.0 / z;
                let inv2 = inv * inv;
                let denom = 1.0 + inv2;
                (2.0 * inv / denom / s, (1.0 - inv2) / denom / s)
            } else {
                let z2 = z * z;
                let denom = 1.0 + z2;
                (2.0 * z / denom / s, (z2 - 1.0) / denom / s)
            };
            (-LN_PI - s.ln() - log1p_sq(z), -d_loc, [d_loc, d_s, 0.0])
        }
        DistFamily::HalfCauchy => {
            let s = arg(0);
            supported(x > 0.0 && s > 0.0)?;
            let z = x / s;
            let (d_x, d_s) = if z.abs() > 1e50 {
                let inv = 1.0 / z;
                let inv2 = inv * inv;
                let denom = 1.0 + inv2;
                (-2.0 * inv / denom / s, (1.0 - inv2) / denom / s)
            } else {
                let z2 = z * z;
                let denom = 1.0 + z2;
                (-2.0 * z / denom / s, (z2 - 1.0) / denom / s)
            };
            (LN_2 - LN_PI - s.ln() - log1p_sq(z), d_x, [d_s, 0.0, 0.0])
        }
        DistFamily::StudentT | DistFamily::HalfStudentT => {
            let half = family == DistFamily::HalfStudentT;
            let nu = arg(0);
            let (mu, s) = if half {
                (0.0, arg(1))
            } else {
                (arg(1), arg(2))
            };
            supported(nu > 0.0 && s > 0.0 && (!half || x > 0.0))?;
            let z = (x - mu) / s;
            let half_p1 = f64::midpoint(nu, 1.0);
            let log_kernel = log1p_sq_div(z, nu);
            let logp = lgamma(half_p1)
                - lgamma(0.5 * nu)
                - f64::midpoint(nu.ln(), LN_PI)
                - s.ln()
                - half_p1 * log_kernel;
            let s_nu = nu.sqrt();
            let (d_mu, d_s, d_kernel_ratio) = if z.abs() > 1e50 * s_nu {
                let t = s_nu / z.abs();
                let denom = 1.0 + t * t;
                let inv_z = 1.0 / z.abs();
                let ratio = (1.0 - inv_z * inv_z) / denom;
                (((nu + 1.0) / denom) / z / s, (nu * ratio) / s, ratio)
            } else {
                let r = z / s_nu;
                let r2 = r * r;
                let denom = 1.0 + r2;
                let inv_denom = 1.0 / denom;
                let r2_over_denom = r2 * inv_denom;
                (
                    (((nu + 1.0) / s_nu) * (r * inv_denom)) / s,
                    (nu * r2_over_denom - inv_denom) / s,
                    r2_over_denom - inv_denom / nu,
                )
            };
            let d_dof = args[0].partial(|| {
                let d_norm = digamma(half_p1) - digamma(0.5 * nu);
                let d_kernel = d_kernel_ratio - log_kernel;
                f64::midpoint(d_norm, d_kernel)
            });
            if half {
                (logp + LN_2, -d_mu, [d_dof, d_s, 0.0])
            } else {
                (logp, -d_mu, [d_dof, d_mu, d_s])
            }
        }
        DistFamily::Exponential => {
            let rate = arg(0);
            supported(x > 0.0 && rate > 0.0)?;
            (rate.ln() - rate * x, -rate, [1.0 / rate - x, 0.0, 0.0])
        }
        DistFamily::Beta => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && x < 1.0 && a > 0.0 && b > 0.0)?;
            let (lx, l1mx) = (x.ln(), (-x).ln_1p());
            (
                lgamma(a + b) - lgamma(a) - lgamma(b) + (a - 1.0) * lx + (b - 1.0) * l1mx,
                (a - 1.0) / x - (b - 1.0) / (1.0 - x),
                [
                    args[0].partial(|| lx + digamma(a + b) - digamma(a)),
                    args[1].partial(|| l1mx + digamma(a + b) - digamma(b)),
                    0.0,
                ],
            )
        }
        DistFamily::Gamma => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && a > 0.0 && b > 0.0)?;
            let (lx, lb) = (x.ln(), b.ln());
            (
                a * lb - lgamma(a) + (a - 1.0) * lx - b * x,
                (a - 1.0) / x - b,
                [args[0].partial(|| lb - digamma(a) + lx), a / b - x, 0.0],
            )
        }
        DistFamily::InvGamma => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && a > 0.0 && b > 0.0)?;
            let (lx, lb) = (x.ln(), b.ln());
            (
                a * lb - lgamma(a) - (a + 1.0) * lx - b / x,
                -(a + 1.0) / x + b / (x * x),
                [
                    args[0].partial(|| lb - digamma(a) - lx),
                    a / b - 1.0 / x,
                    0.0,
                ],
            )
        }
        DistFamily::Uniform => {
            let (lo, hi) = (arg(0), arg(1));
            supported(hi > lo && x >= lo && x <= hi)?;
            let width = hi - lo;
            (-width.ln(), 0.0, [1.0 / width, -1.0 / width, 0.0])
        }
        other => {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unsupported surviving scalar prior `{}`", other.as_str()),
            });
        }
    };
    Ok(ScalarPrior { logp, d_x, d_args })
}

pub(super) fn resolve_dirichlet_alpha(
    plan: &CompiledPlan,
    expr: ExprId,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Real(val),
                }
                | Atom::Const(Literal::Real(val)),
            ..
        }) => Ok(vec![*val; expected_len]),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Int(val),
                }
                | Atom::Const(Literal::Int(val)),
            ..
        }) => Ok(vec![*val as f64; expected_len]),
        _ => Err(format!(
            "unsupported dirichlet concentration expression at {expr:?}"
        )),
    }
}

/// IDs of the placeholder factors that certified eliminations left for their marginals.
pub(super) fn certified_marginal_kernels(
    plan: &CompiledPlan,
) -> Result<BTreeMap<FactorId, &'static str>, String> {
    let mut out = BTreeMap::new();
    let certificates = plan
        .hmm_marginals
        .iter()
        .map(|e| &e.certificate)
        .chain(plan.eliminations.iter().map(|e| &e.certificate))
        .chain(plan.multi_obs_eliminations.iter().map(|e| &e.certificate))
        .chain(plan.mv_eliminations.iter().map(|e| &e.certificate))
        .chain(plan.nc_mv_eliminations.iter().map(|e| &e.certificate))
        .chain(plan.nc_2d_eliminations.iter().map(|e| &e.certificate))
        .chain(plan.dense_gp_eliminations.iter().map(|e| &e.certificate))
        .chain(
            plan.kronecker_gp_eliminations
                .iter()
                .map(|e| &e.certificate),
        )
        .chain(
            plan.dynamic_block_eliminations
                .iter()
                .map(|e| &e.certificate),
        )
        .chain(plan.conjugate_eliminations.iter().map(|e| &e.certificate));
    for cert in certificates {
        let entry = match &cert.witness {
            CertWitness::LogQuadBlockDiag(w) => {
                Some((w.marginal_factor_id, "logquad.block_diag_marginal"))
            }
            CertWitness::LogQuadNonCenteredBlockDiag(w) => Some((
                w.marginal_factor_id,
                "logquad.non_centered_block_diag_marginal",
            )),
            CertWitness::LogQuadMultiObsBlockDiag(w) => Some((
                w.marginal_factor_id,
                numenomics_cert::KERNEL_LOGQUAD_MULTI_OBS_MARGINAL,
            )),
            CertWitness::LogQuadBlockDiagMv(w) => Some((
                w.marginal_factor,
                numenomics_cert::RULE_LOGQUAD_BLOCK_DIAG_MV,
            )),
            CertWitness::LogQuadNonCenteredBlockDiagMv(w) => Some((
                w.marginal_factor_id,
                "logquad.non_centered_block_diag_mv_marginal",
            )),
            CertWitness::LogQuadNonCentered2dBlockDiag(w) => Some((
                w.marginal_factor_id,
                numenomics_cert::KERNEL_LOGQUAD_NC_2D_MARGINAL,
            )),
            CertWitness::DenseGp(w) => Some((
                w.marginal_factor_id,
                numenomics_cert::KERNEL_DENSE_GP_MARGINAL,
            )),
            CertWitness::KroneckerGp(w) => Some((
                w.marginal_factor_id,
                numenomics_cert::KERNEL_KRONECKER_GP_MARGINAL,
            )),
            CertWitness::DynamicBlock(w) => Some((
                w.marginal_factor_id,
                numenomics_cert::KERNEL_DYNAMIC_BLOCK_MARGINAL,
            )),
            CertWitness::NonGaussianConjugate(w) => {
                Some((w.marginal_factor_id, w.family.marginal_kernel()))
            }
            CertWitness::HmmMarginal(w) => {
                Some((w.marginal_factor, numenomics_cert::RULE_HMM_MARGINAL))
            }
            CertWitness::NonCenter(_)
            | CertWitness::FpStabilize(_)
            | CertWitness::ThinQr(_)
            | CertWitness::HelmertCollapse(_)
            | CertWitness::HelmertZeroMean(_)
            | CertWitness::PartialCenter(_)
            | CertWitness::CirculantGp(_) => None,
        };
        if let Some((fid, kernel)) = entry
            && out.insert(fid, kernel).is_some()
        {
            return Err(format!(
                "duplicate certified marginal factor id {fid:?} across rewrites"
            ));
        }
    }
    Ok(out)
}

pub(super) fn is_fatal_data_bind_error(err: &str) -> bool {
    err.contains("must be strictly positive and finite")
        || err.contains("must be a non-negative integer")
        || err.contains("must be 0 or 1")
        || err.contains("must be positive with a finite, nonzero precision")
        || err.contains("missing dynamic dim")
        || err.contains("missing data `")
        || err.contains("out of range")
}

pub(super) fn extract_plate_gather_var(
    plan: &CompiledPlan,
    expr: ExprId,
    dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = plan.post_constrained.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = plan.post_constrained.exprs.get(source)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::PlateIndex(p),
        ..
    } = plan.post_constrained.exprs.get(index)?.kind
    else {
        return None;
    };
    (p == dim).then_some(vid)
}

pub(super) fn const_f64(plan: &CompiledPlan, expr: ExprId) -> Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| -v),
        _ => Err(format!("expected constant bound expression at {expr:?}")),
    }
}

pub(super) fn extract_var_ref(plan: &CompiledPlan, expr: ExprId) -> Option<VarId> {
    match plan.post_constrained.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(vid),
        _ => None,
    }
}

/// Resolves a scalar constant, scalar data value, or scalar state variable. A reference to a
/// vector is an error: reading its first entry would silently drop the others.
pub(super) fn resolve_scalar_expr(
    plan: &CompiledPlan,
    expr: ExprId,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<ScalarParamRef, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v)),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v as f64)),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| ScalarParamRef::Const(-v)),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            let d = &plan.post_constrained;
            let var = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
                .ok_or_else(|| format!("unresolved scalar variable {vid:?}"))?;
            if !var.ty.dims.is_empty() {
                return Err(format!(
                    "expected a scalar argument, got the array `{}`",
                    var.name
                ));
            }
            if let Some(&offset) = var_idx_map.get(vid) {
                return Ok(ScalarParamRef::StateIdx(offset));
            }
            #[allow(clippy::cast_precision_loss)]
            let value = match (data.reals.get(&var.name), data.ints.get(&var.name)) {
                (Some(v), _) if v.len() == 1 => v[0],
                (None, Some(v)) if v.len() == 1 => v[0] as f64,
                _ => return Err(format!("missing scalar data `{}`", var.name)),
            };
            if !value.is_finite() {
                return Err(format!("scalar data `{}` is not finite", var.name));
            }
            Ok(ScalarParamRef::Const(value))
        }
        _ => Err(format!(
            "unsupported scalar expression {expr:?} in Gate 2 evaluator"
        )),
    }
}
