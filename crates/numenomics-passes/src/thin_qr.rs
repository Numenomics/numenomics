//! Pass 5 automatic Stan-scaled Thin-QR orthogonalization (`X = Q_ast R_ast`,
//! `beta = R_ast^{-1} theta`, `log |det J| = -sum_i ln |R_ast[i, i]|`).
//!
//! Matches `NumenomicsPPL.V010StructuralPasses` Section 2 (`pudding@8c71b251`) 1-for-1:
//! - `thinQR_linearPredictor_eq`: `X *ᵥ (R⁻¹ *ᵥ θ) = Q *ᵥ θ`
//! - `stanScaledQR_eq`: `c = √(N - 1)`, `Q_ast = c • Q`, `R_ast = c⁻¹ • R`
//! - `upperTriangular_inv_log_abs_det`: `log |det(R_ast⁻¹)| = -∑_i log |R_ast[i, i]|`
//! - `thinQR_soundRewrite`: exact `SoundRewrite` for arbitrary prior `p_beta` and likelihood `lik`.

#![forbid(unsafe_code)]

use crate::logquad::{expr_uses_var, support_bounds_use_var};
use crate::runtime::BoundData;
use numenomics_cert::{
    CertError, CertWitness, RULE_THIN_QR, RewriteCertificate, THEOREM_THIN_QR, ThinQrWitness,
    verify_certificate,
};
use numenomics_core::dense::qr_thin_row_major;
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistModifier, Dtype, Evidence,
    ExprId, ExprKind, ExprStore, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelId,
    KernelKind, MapOp, PotentialRole, ReduceOp, Rewrite, RuleId, Size, SourceSpan, Stage, Support,
    THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL, VarDecl, VarId,
    VarKind,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Hard upper bound on the column-scaled condition number `kappa(X * diag(1 / ||X[:,j]||_2))`
/// above which Stan-scaled Thin-QR is refused as numerically rank-deficient (even when
/// `ThinQrConfig::force == true`). Prevents catastrophic cancellation in `R_ast^{-1} * theta`.
pub const THIN_QR_HARD_MAX_COND_EST: f64 = 1e8;

/// Threshold configuration controlling when automatic Stan-scaled Thin-QR fires on a design matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinQrConfig {
    /// Minimum required row count (`N >= 2` required by `stanScaledQR_eq`).
    pub min_n: usize,
    /// Minimum required column count (`P >= 2` required for orthogonalization benefit).
    pub min_p: usize,
    /// Minimum maximum off-diagonal absolute column correlation to trigger Thin-QR.
    pub min_max_abs_corr: f64,
    /// Minimum condition-number estimate to trigger Thin-QR.
    pub min_cond_est: f64,
    /// If `true`, bypasses the collinearity/conditioning threshold (still strictly enforces
    /// `N >= 2`, `P >= 2`, `N >= P`, finiteness, and full column rank `rank(X) == P`!).
    pub force: bool,
}

impl Default for ThinQrConfig {
    fn default() -> Self {
        Self {
            min_n: 2,
            min_p: 2,
            min_max_abs_corr: 0.25,
            min_cond_est: 5.0,
            force: false,
        }
    }
}

/// Explicit soundness or heuristic reason why a Thin-QR candidate was declined.
#[derive(Debug, Clone, PartialEq)]
pub enum ThinQrDeclineReason {
    /// Design matrix has fewer than `min_n` rows (`N < 2` violates `stanScaledQR_eq`).
    TooFewRows {
        /// Actual row count.
        n: usize,
    },
    /// Design matrix has fewer than `min_p` columns (`P < 2`).
    TooFewCols {
        /// Actual column count.
        p: usize,
    },
    /// Design matrix is wide (`N < P`), so thin QR cannot have full column rank.
    MoreColsThanRows {
        /// Row count `N`.
        n: usize,
        /// Column count `P`.
        p: usize,
    },
    /// Design matrix contains NaN or Inf entries.
    NonFiniteDesign,
    /// Design matrix is rank-deficient (`rank(X) < P`, violating `R.det != 0`) or exceeds the
    /// hard column-scaled condition-number cap (`> 1e8`).
    RankDeficient,
    /// Parameter `beta` has a hierarchical prior whose parameters depend on another model
    /// parameter (e.g. `beta[j] ~ normal(0, tau)`), so Thin-QR is declined to avoid disrupting
    /// hierarchical shrinkage / partial centering.
    HierarchicalPrior,
    /// Design matrix is already well-conditioned / nearly orthogonal.
    WellConditioned {
        /// Maximum absolute off-diagonal column correlation.
        max_abs_col_corr: f64,
        /// Estimated condition number of `R_ast`.
        cond_est: f64,
    },
    /// Missing design matrix values or dimension sizes in `BoundData`.
    MissingData {
        /// Description of missing binding.
        detail: String,
    },
}

impl fmt::Display for ThinQrDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewRows { n } => write!(f, "design matrix has N={n} < 2 rows"),
            Self::TooFewCols { p } => write!(f, "design matrix has P={p} < 2 columns"),
            Self::MoreColsThanRows { n, p } => {
                write!(f, "design matrix has N={n} < P={p} (wide matrix)")
            }
            Self::NonFiniteDesign => write!(f, "design matrix contains non-finite entries"),
            Self::RankDeficient => {
                write!(
                    f,
                    "design matrix is rank-deficient or exceeds hard condition-number cap (>{THIN_QR_HARD_MAX_COND_EST:.0e})"
                )
            }
            Self::HierarchicalPrior => write!(
                f,
                "parameter prior depends on another model parameter (hierarchical shrinkage); declining Thin-QR"
            ),
            Self::WellConditioned {
                max_abs_col_corr,
                cond_est,
            } => write!(
                f,
                "design matrix is already well-conditioned (max|corr|={max_abs_col_corr:.3}, cond={cond_est:.2})"
            ),
            Self::MissingData { detail } => write!(f, "missing design data: {detail}"),
        }
    }
}

/// Verified Stan-scaled thin-QR decomposition and conditioning diagnostics for a design matrix `X`.
#[derive(Debug, Clone)]
pub struct ThinQrDesignReport {
    /// Row count `N >= 2`.
    pub n: usize,
    /// Column count `P >= 2` (`N >= P`).
    pub p: usize,
    /// Stan-scaled orthogonal factor `Q_ast = sqrt(N - 1) * Q` (row-major `N x P`).
    pub q_ast: Vec<f64>,
    /// Stan-scaled upper-triangular factor `R_ast = R / sqrt(N - 1)` (row-major `P x P`).
    pub r_ast: Vec<f64>,
    /// Exact upper-triangular inverse `R_ast^{-1}` (row-major `P x P`).
    pub r_ast_inv: Vec<f64>,
    /// Exact log-Jacobian `log |det(R_ast^{-1})| = -sum_i ln |R_ast[i, i]|`.
    pub log_abs_det_inv: f64,
    /// Maximum absolute off-diagonal column correlation / cosine similarity.
    pub max_abs_col_corr: f64,
    /// Estimated condition number of `R_ast`.
    pub cond_est: f64,
    /// `true` iff `max_abs_col_corr` or `cond_est` exceeds the configured threshold.
    pub is_ill_conditioned: bool,
}

/// Structural Thin-QR candidate discovered in a [`Density<Constrained>`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinQrCandidate {
    /// Unconstrained regression coefficient vector `beta: real[pred_dim]`.
    pub beta_var: VarId,
    /// Name of `beta_var`.
    pub beta_name: String,
    /// `Stage::Data` design matrix (`data_vars` or parameter-free `deterministic_vars`),
    /// shaped `[obs_dim, pred_dim]` when `!transposed` or `[pred_dim, obs_dim]` when `transposed`.
    pub design_var: VarId,
    /// Name of `design_var`.
    pub design_name: String,
    /// Observation dimension `N`.
    pub obs_dim: DimId,
    /// Predictor dimension `P`.
    pub pred_dim: DimId,
    /// `true` iff `design_var` has shape `[pred_dim, obs_dim]` (transposed column-major layout,
    /// e.g. centered `brms` `Xc` bindings built via `scan_all`).
    pub transposed: bool,
    /// All linear-predictor expression IDs matching `X_eff @ beta` or `dot(X_eff[i], beta)`.
    pub sites: Vec<ExprId>,
    /// Span of `beta_var`.
    pub span: SourceSpan,
}

/// Certified Pass 5 automatic Thin-QR orthogonalization rewrite.
#[derive(Debug, Clone)]
pub struct ThinQrRewrite {
    /// Original coefficient vector name (`beta`).
    pub beta_name: String,
    /// Original coefficient vector ID (becomes deterministic `beta = R_ast^{-1} @ theta`).
    pub beta_var: VarId,
    /// Fresh orthogonalized parameter name (`beta_theta`).
    pub theta_name: String,
    /// Fresh orthogonalized parameter ID (`theta`).
    pub theta_var: VarId,
    /// Design matrix variable name (`X` or `Xc`).
    pub design_name: String,
    /// Design matrix variable ID (`data_vars` or parameter-free `deterministic_vars`).
    pub design_var: VarId,
    /// Observation row dimension `N`.
    pub obs_dim: DimId,
    /// Predictor column dimension `P`.
    pub pred_dim: DimId,
    /// `true` iff `design_var` is stored transposed as `[pred_dim, obs_dim]`.
    pub transposed: bool,
    /// `thin_qr.q_ast(X_eff)` expression in `post.exprs`.
    pub q_ast_expr: ExprId,
    /// `thin_qr.r_ast_inv(X_eff)` expression in `post.exprs`.
    pub r_ast_inv_expr: ExprId,
    /// Fresh Jacobian potential factor ID in `post.factors`.
    pub jacobian_factor_id: FactorId,
    /// Certified `(pre_expr, post_expr)` linear-predictor substitutions.
    pub rewritten_sites: Vec<(ExprId, ExprId)>,
    /// Verified rewrite certificate (`NumenomicsPPL.thinQR_soundRewrite`).
    pub certificate: RewriteCertificate,
    /// Proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Inverts an upper-triangular `p x p` row-major matrix `R` with strictly positive diagonal
/// via exact back-substitution.
///
/// # Errors
/// Returns `Err` if any diagonal entry is non-finite or `<= 0.0`, or if any entry overflows.
pub fn invert_upper_triangular(r: &[f64], p: usize) -> Result<Vec<f64>, &'static str> {
    if r.len() != p * p || p == 0 {
        return Err("invert_upper_triangular dimension mismatch");
    }
    let mut inv = vec![0.0_f64; p * p];
    for j in 0..p {
        let diag_j = r[j * p + j];
        if !(diag_j > 0.0 && diag_j.is_finite()) {
            return Err("upper-triangular matrix has non-positive or non-finite diagonal");
        }
        inv[j * p + j] = 1.0 / diag_j;
        for i in (0..j).rev() {
            let mut acc = 0.0_f64;
            for k in (i + 1)..=j {
                acc += r[i * p + k] * inv[k * p + j];
            }
            let diag_i = r[i * p + i];
            if !(diag_i > 0.0 && diag_i.is_finite()) {
                return Err("upper-triangular matrix has non-positive or non-finite diagonal");
            }
            inv[i * p + j] = -acc / diag_i;
        }
    }
    if !inv.iter().all(|v| v.is_finite()) {
        return Err("upper-triangular inverse overflowed");
    }
    Ok(inv)
}

/// Shared zero-overhead production admission gate for Pass 5 Thin-QR orthogonalization
/// (`NumenomicsPlan.DiffRef.checkThinQr`, `pudding@8c71b251`).
///
/// Called both by [`stan_scaled_thin_qr`] and the offline Lean↔Rust differential checker
/// (`check-structural`).
#[inline]
#[must_use]
pub const fn check_thin_qr_production_gate(input: &numenomics_cert::ThinQrInput) -> bool {
    input.n_pred >= 1
        && input.n_pred <= input.n_obs
        && input.data_only_design
        && input.r_nonsingular
        && input.linear_predictor_only
        && (!input.scaled_stan_qr || input.n_obs >= 2)
}

/// Computes Stan-scaled thin QR (`Q_ast = sqrt(N - 1) Q`, `R_ast = R / sqrt(N - 1)`,
/// `R_ast^{-1}`, `log |det(R_ast^{-1})| = -sum_i ln |R_ast[i, i]|`) and checks full column rank
/// and conditioning against `cfg`.
///
/// # Errors
/// Returns [`ThinQrDeclineReason`] if `N < 2`, `P < 2`, `N < P`, any entry is non-finite, or
/// `X` is rank-deficient (`det R == 0`).
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn stan_scaled_thin_qr(
    x: &[f64],
    n: usize,
    p: usize,
    cfg: ThinQrConfig,
) -> Result<ThinQrDesignReport, ThinQrDeclineReason> {
    // Dimension admission gate shared with `NumenomicsPlan.DiffRef.checkThinQr`:
    // checks `p >= 1`, `p <= n`, and `n >= 2` (for Stan `sqrt(n - 1)` scaling) before
    // applying the stricter heuristic `cfg.min_n` / `cfg.min_p` thresholds.
    if !check_thin_qr_production_gate(&numenomics_cert::ThinQrInput {
        n_obs: n,
        n_pred: p,
        data_only_design: true,
        r_nonsingular: true,
        linear_predictor_only: true,
        scaled_stan_qr: true,
    }) {
        if n < 2 {
            return Err(ThinQrDeclineReason::TooFewRows { n });
        }
        if p < 1 {
            return Err(ThinQrDeclineReason::TooFewCols { p });
        }
        return Err(ThinQrDeclineReason::MoreColsThanRows { n, p });
    }
    if n < cfg.min_n.max(2) {
        return Err(ThinQrDeclineReason::TooFewRows { n });
    }
    if p < cfg.min_p.max(2) {
        return Err(ThinQrDeclineReason::TooFewCols { p });
    }
    if x.len() != n * p || !x.iter().all(|v| v.is_finite()) {
        return Err(ThinQrDeclineReason::NonFiniteDesign);
    }

    // Maximum absolute off-diagonal column correlation (Pearson for non-constant columns,
    // cosine similarity when either column is constant such as an intercept column) and
    // column 2-norms for scale-invariant rank & condition-number checks.
    let mut max_abs_col_corr = 0.0_f64;
    let mut col_means = vec![0.0_f64; p];
    let mut col_stds = vec![0.0_f64; p];
    let mut col_norms = vec![0.0_f64; p];
    for j in 0..p {
        let mut s = 0.0;
        let mut sq = 0.0;
        for i in 0..n {
            let v = x[i * p + j];
            s += v;
            sq += v * v;
        }
        let mean = s / (n as f64);
        col_means[j] = mean;
        col_norms[j] = sq.sqrt();
        if !(col_norms[j] > 0.0 && col_norms[j].is_finite()) {
            return Err(ThinQrDeclineReason::RankDeficient);
        }
        let mut var = 0.0;
        for i in 0..n {
            let d = x[i * p + j] - mean;
            var += d * d;
        }
        col_stds[j] = var.sqrt();
    }

    let (q, r) = qr_thin_row_major(n, p, x).map_err(|_| ThinQrDeclineReason::RankDeficient)?;

    // Scaled diagonal rank tolerance (`max(N, P) * f64::EPSILON * col_norm`, with safety factor)
    // and column-scaled condition number `kappa(X * diag(1 / col_norm))` hard cap (`1e8`,
    // enforced EVEN when `cfg.force == true`).
    let rel_rank_tol = (16.0 * (n.max(p) as f64) * f64::EPSILON).max(1e-13);
    let mut r_unit = vec![0.0_f64; p * p];
    let mut unit_diag_min = f64::INFINITY;
    let mut unit_diag_max = 0.0_f64;
    for i in 0..p {
        let diag_abs = r[i * p + i].abs();
        if !(diag_abs > rel_rank_tol * col_norms[i] && diag_abs.is_finite()) {
            return Err(ThinQrDeclineReason::RankDeficient);
        }
        for j in i..p {
            r_unit[i * p + j] = r[i * p + j] / col_norms[j];
        }
        let u_diag = r_unit[i * p + i].abs();
        unit_diag_min = unit_diag_min.min(u_diag);
        unit_diag_max = unit_diag_max.max(u_diag);
    }
    let r_unit_inv =
        invert_upper_triangular(&r_unit, p).map_err(|_| ThinQrDeclineReason::RankDeficient)?;
    let norm_ru = r_unit.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_ru_inv = r_unit_inv.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scaled_frob_cond = (norm_ru * norm_ru_inv) / (p as f64);
    let scaled_diag_cond = if unit_diag_min > 0.0 {
        unit_diag_max / unit_diag_min
    } else {
        f64::INFINITY
    };
    let scaled_cond_est = scaled_frob_cond.max(scaled_diag_cond);
    if !scaled_cond_est.is_finite() || scaled_cond_est > THIN_QR_HARD_MAX_COND_EST {
        return Err(ThinQrDeclineReason::RankDeficient);
    }

    let c = ((n - 1) as f64).sqrt();
    let q_ast: Vec<f64> = q.into_iter().map(|v| c * v).collect();
    let r_ast: Vec<f64> = r.into_iter().map(|v| v / c).collect();
    let r_ast_inv =
        invert_upper_triangular(&r_ast, p).map_err(|_| ThinQrDeclineReason::RankDeficient)?;

    // Exact log |det(R_ast^{-1})| = -sum_i ln |R_ast[i, i]| (`upperTriangular_inv_log_abs_det`).
    let mut log_abs_det_inv = 0.0_f64;
    let mut diag_min = f64::INFINITY;
    let mut diag_max = 0.0_f64;
    let mut r_nonsingular = true;
    for i in 0..p {
        let d = r_ast[i * p + i].abs();
        if !(d > 0.0 && d.is_finite()) {
            r_nonsingular = false;
            break;
        }
        log_abs_det_inv -= d.ln();
        diag_min = diag_min.min(d);
        diag_max = diag_max.max(d);
    }
    if !check_thin_qr_production_gate(&numenomics_cert::ThinQrInput {
        n_obs: n,
        n_pred: p,
        data_only_design: true,
        r_nonsingular,
        linear_predictor_only: true,
        scaled_stan_qr: true,
    }) {
        return Err(ThinQrDeclineReason::RankDeficient);
    }

    // Condition-number estimate: max(diag_max/diag_min, ||R_ast||_F * ||R_ast^{-1}||_F / P).
    let norm_r = r_ast.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_rinv = r_ast_inv.iter().map(|v| v * v).sum::<f64>().sqrt();
    let frob_cond = (norm_r * norm_rinv) / (p as f64);
    let diag_cond = if diag_min > 0.0 {
        diag_max / diag_min
    } else {
        f64::INFINITY
    };
    let cond_est = frob_cond.max(diag_cond);
    // Accumulate all pairs while the row is hot. For pairs with a
    // constant column use the original cosine similarity convention.
    let centered: Vec<_> = (0..p).map(|j| col_stds[j] > 1e-12 * col_norms[j]).collect();
    let mut products = vec![0.0; p * p];
    let mut deviations = vec![0.0; p];
    for row in x.chunks_exact(p) {
        for j in 0..p {
            deviations[j] = row[j] - col_means[j];
        }
        for j in 0..p {
            let sums = &mut products[j * p..][..p];
            if centered[j] {
                for k in j + 1..p {
                    sums[k] += if centered[k] {
                        deviations[j] * deviations[k]
                    } else {
                        row[j] * row[k]
                    };
                }
            } else {
                for k in j + 1..p {
                    sums[k] += row[j] * row[k];
                }
            }
        }
    }
    for j in 0..p {
        for k in j + 1..p {
            let norms = if centered[j] && centered[k] {
                &col_stds
            } else {
                &col_norms
            };
            max_abs_col_corr =
                max_abs_col_corr.max((products[j * p + k] / (norms[j] * norms[k])).abs());
        }
    }

    let is_ill_conditioned =
        max_abs_col_corr >= cfg.min_max_abs_corr || cond_est >= cfg.min_cond_est;

    Ok(ThinQrDesignReport {
        n,
        p,
        q_ast,
        r_ast,
        r_ast_inv,
        log_abs_det_inv,
        max_abs_col_corr,
        cond_est,
        is_ill_conditioned,
    })
}

/// Deterministically reconstructs `beta = R_ast^{-1} *ᵥ theta`.
#[must_use]
pub fn thin_qr_reconstruct_beta(r_ast_inv: &[f64], p: usize, theta: &[f64]) -> Vec<f64> {
    let mut beta = vec![0.0_f64; p];
    for i in 0..p {
        let mut s = 0.0;
        for j in i..p {
            s += r_ast_inv[i * p + j] * theta[j];
        }
        beta[i] = s;
    }
    beta
}

/// Returns `true` iff `expr` represents the effective `N x P` design matrix for `(design_var, transposed)`:
/// `Atom::Ref(design_var)` when `!transposed`, or `transpose(Atom::Ref(design_var))` when `transposed`.
pub(crate) fn is_thin_qr_design_mat_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    transposed: bool,
) -> bool {
    let is_ref = |e: ExprId| {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(id),
                dims,
            }) if *id == design_var && dims.is_empty()
        )
    };
    if transposed {
        matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Contract { inputs, output })
                if inputs.len() == 1
                    && inputs[0].1.len() == 2
                    && output.len() == 2
                    && inputs[0].1[0] != inputs[0].1[1]
                    && output[0] == inputs[0].1[1]
                    && output[1] == inputs[0].1[0]
                    && is_ref(inputs[0].0)
        )
    } else {
        is_ref(expr)
    }
}

/// Transitively verifies that `vid` in `d` is either a `Stage::Data | Stage::Static` input
/// variable in `d.data_vars` or a parameter-free `Stage::Data | Stage::Static` deterministic
/// variable in `d.deterministic_vars` (zero `state_vars`, zero `_rng`, zero free `PlateIndex`,
/// acyclic).
#[must_use]
pub fn is_strictly_data_design_var(d: &Density<Constrained>, vid: VarId) -> bool {
    if let Some(dv) = d.data_vars.iter().find(|v| v.id == vid) {
        return dv.kind == VarKind::Data
            && matches!(dv.ty.stage, Stage::Static | Stage::Data)
            && !d.deterministic_vars.iter().any(|v| v.id == vid)
            && !d.state_vars.iter().any(|v| v.id == vid);
    }
    is_strictly_data_det_var(d, vid)
}

#[allow(clippy::too_many_lines)]
fn is_strictly_data_det_var(d: &Density<Constrained>, root_var: VarId) -> bool {
    fn check_det_var(
        d: &Density<Constrained>,
        vid: VarId,
        active_dets: &mut Vec<VarId>,
        verified_dets: &mut BTreeSet<VarId>,
    ) -> bool {
        if verified_dets.contains(&vid) {
            return true;
        }
        if active_dets.contains(&vid) {
            return false;
        }
        if d.state_vars.iter().any(|v| v.id == vid) || d.data_vars.iter().any(|v| v.id == vid) {
            return false;
        }
        let Some(dv) = d.deterministic_vars.iter().find(|v| v.id == vid) else {
            return false;
        };
        if dv.kind != VarKind::Deterministic || !matches!(dv.ty.stage, Stage::Static | Stage::Data)
        {
            return false;
        }
        let Some(init) = dv.init else {
            return false;
        };
        active_dets.push(vid);
        let mut bound_plates = Vec::new();
        let mut bound_vars = Vec::new();
        let mut seen_exprs = BTreeSet::new();
        let ok = check_expr(
            d,
            init,
            &mut bound_plates,
            &mut bound_vars,
            active_dets,
            verified_dets,
            &mut seen_exprs,
        );
        active_dets.pop();
        if ok {
            verified_dets.insert(vid);
        }
        ok
    }

    #[allow(clippy::too_many_lines)]
    fn check_expr(
        d: &Density<Constrained>,
        expr: ExprId,
        bound_plates: &mut Vec<DimId>,
        bound_vars: &mut Vec<VarId>,
        active_dets: &mut Vec<VarId>,
        verified_dets: &mut BTreeSet<VarId>,
        seen_exprs: &mut BTreeSet<ExprId>,
    ) -> bool {
        if bound_plates.is_empty() && bound_vars.is_empty() && !seen_exprs.insert(expr) {
            return true;
        }
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_) | Atom::Fill { .. },
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            } => bound_plates.contains(dim),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if bound_vars.contains(vid) {
                    return true;
                }
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return dv.kind == VarKind::Data
                        && matches!(dv.ty.stage, Stage::Static | Stage::Data);
                }
                check_det_var(d, *vid, active_dets, verified_dets)
            }
            ExprKind::Map { args, .. } => args.iter().all(|&a| {
                check_expr(
                    d,
                    a,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }),
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound_plates.len();
                bound_plates.extend_from_slice(dims);
                let mut inner_seen = BTreeSet::new();
                let ok = check_expr(
                    d,
                    *arg,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    &mut inner_seen,
                );
                bound_plates.truncate(prev);
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                check_expr(
                    d,
                    *source,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                ) && check_expr(
                    d,
                    *index,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }
            ExprKind::Contract { inputs, .. } => inputs.iter().all(|&(e, _)| {
                check_expr(
                    d,
                    e,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                )
            }),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                ..
            } => {
                if !check_expr(
                    d,
                    *init,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    seen_exprs,
                ) {
                    return false;
                }
                bound_plates.push(*seq_dim);
                bound_vars.push(*carry_var);
                let mut inner_seen = BTreeSet::new();
                let ok = check_expr(
                    d,
                    *body,
                    bound_plates,
                    bound_vars,
                    active_dets,
                    verified_dets,
                    &mut inner_seen,
                );
                bound_vars.pop();
                bound_plates.pop();
                ok
            }
            ExprKind::Call { kernel, args } => {
                if kernel.0.ends_with("_rng") {
                    return false;
                }
                if !args.iter().all(|&a| {
                    check_expr(
                        d,
                        a,
                        bound_plates,
                        bound_vars,
                        active_dets,
                        verified_dets,
                        seen_exprs,
                    )
                }) {
                    return false;
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0) {
                    let Some(ode) = d.user_ode(ode_id) else {
                        return false;
                    };
                    let mut ode_plates = Vec::new();
                    let mut ode_vars = vec![ode.time_var, ode.state_var];
                    let mut ode_seen = BTreeSet::new();
                    if !check_expr(
                        d,
                        ode.rhs,
                        &mut ode_plates,
                        &mut ode_vars,
                        active_dets,
                        verified_dets,
                        &mut ode_seen,
                    ) {
                        return false;
                    }
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0) {
                    let Some(alg) = d.user_algebra(alg_id) else {
                        return false;
                    };
                    let mut alg_plates = Vec::new();
                    let mut alg_vars = vec![alg.state_var];
                    let mut alg_seen = BTreeSet::new();
                    if !check_expr(
                        d,
                        alg.residual,
                        &mut alg_plates,
                        &mut alg_vars,
                        active_dets,
                        verified_dets,
                        &mut alg_seen,
                    ) {
                        return false;
                    }
                }
                true
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                exprs.into_iter().all(|e| {
                    check_expr(
                        d,
                        e,
                        bound_plates,
                        bound_vars,
                        active_dets,
                        verified_dets,
                        seen_exprs,
                    )
                })
            }
        }
    }

    let mut active_dets = Vec::new();
    let mut verified_dets = BTreeSet::new();
    check_det_var(d, root_var, &mut active_dets, &mut verified_dets)
}

/// Evaluates the effective `N x P` row-major `f64` design matrix for `(design_var, transposed)`
/// against concrete `data`.
///
/// Supports both direct `VarKind::Data` matrices and parameter-free `Stage::Data` deterministic
/// bindings (such as centered `brms` `Xc = scan_all ...`), transposing `[P, N]` matrices into
/// row-major `[N, P]` when `transposed == true`.
///
/// # Errors
/// Returns an error string if dimensions or data bindings are missing, shapes do not match
/// `(obs_dim, pred_dim)`, or concrete evaluation of a deterministic design matrix fails.
pub fn eval_thin_qr_design_matrix(
    pre: &Density<Constrained>,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    transposed: bool,
    data: &BoundData,
) -> Result<Vec<f64>, String> {
    let n = resolve_dim_for_qr(pre, obs_dim, data)?;
    let p = resolve_dim_for_qr(pre, pred_dim, data)?;
    let expected_dims = if transposed {
        [pred_dim, obs_dim]
    } else {
        [obs_dim, pred_dim]
    };
    let expected_shape = if transposed { [p, n] } else { [n, p] };

    let raw = if let Some(dv) = pre.data_vars.iter().find(|v| v.id == design_var) {
        if dv.ty.dims.as_slice() != expected_dims {
            return Err(format!(
                "data design `{}` dims {:?} do not match expected {:?}",
                dv.name, dv.ty.dims, expected_dims
            ));
        }
        let vals = if let Some(rv) = data.reals.get(&dv.name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(&dv.name) {
            #[allow(clippy::cast_precision_loss)]
            {
                iv.iter().map(|&v| v as f64).collect()
            }
        } else {
            return Err(format!("data `{}` not bound", dv.name));
        };
        if vals.len() != n.saturating_mul(p) {
            return Err(format!(
                "data `{}` len {} != expected {}",
                dv.name,
                vals.len(),
                n.saturating_mul(p)
            ));
        }
        vals
    } else if pre.deterministic_vars.iter().any(|v| v.id == design_var) {
        let mat = crate::lower_density::eval_data_stage_var_matrix(pre, design_var, data)?;
        if mat.dims.as_slice() != expected_dims || mat.shape.as_slice() != expected_shape {
            return Err(format!(
                "deterministic design {design_var:?} has dims {:?} / shape {:?}, expected {expected_dims:?} / {expected_shape:?}",
                mat.dims, mat.shape
            ));
        }
        mat.values
    } else {
        return Err(format!("design variable {design_var:?} not found"));
    };

    if !transposed {
        return Ok(raw);
    }
    let mut out = vec![0.0_f64; n * p];
    for j in 0..p {
        for i in 0..n {
            out[i * p + j] = raw[j * n + i];
        }
    }
    Ok(out)
}

/// Discovers structural Thin-QR candidates `(beta, X)` in `pre` (supporting both direct
/// `VarKind::Data` inputs and parameter-free `Stage::Data` deterministic bindings, in either
/// standard `[N, P]` or transposed `[P, N]` orientation).
#[must_use]
pub fn analyze_thin_qr(pre: &Density<Constrained>) -> Vec<ThinQrCandidate> {
    let mut out = Vec::new();
    let reachable = collect_reachable_exprs(pre);
    for beta in &pre.state_vars {
        if beta.kind != VarKind::Param
            || beta.ty.dtype != Dtype::Real
            || beta.ty.support != Support::Real
            || beta.ty.dims.len() != 1
        {
            continue;
        }
        if support_bounds_use_var(pre, beta.id) {
            continue;
        }
        let pred_dim = beta.ty.dims[0];

        // Collect all `X_eff @ beta` or `dot(X_eff[i], beta)` sites grouped by `(design_var, transposed)`.
        let mut by_design: BTreeMap<(VarId, bool), (DimId, Vec<ExprId>)> = BTreeMap::new();
        for (idx, node) in pre.exprs.nodes().iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let eid = ExprId(idx as u32);
            if let Some((design_var, obs_dim, transposed)) =
                match_design_beta_site(pre, &node.kind, beta.id, pred_dim)
            {
                let entry = by_design
                    .entry((design_var, transposed))
                    .or_insert_with(|| (obs_dim, Vec::new()));
                if !entry.1.contains(&eid) {
                    entry.1.push(eid);
                }
            }
        }

        // Keep only sites reachable from active factors or deterministic vars.
        for ((design_var, transposed), (obs_dim, mut sites)) in by_design {
            sites.retain(|e| reachable.contains(e));
            if sites.is_empty() {
                continue;
            }
            let Some(design_decl) = pre
                .data_vars
                .iter()
                .chain(&pre.deterministic_vars)
                .find(|v| v.id == design_var)
            else {
                continue;
            };
            out.push(ThinQrCandidate {
                beta_var: beta.id,
                beta_name: beta.name.clone(),
                design_var,
                design_name: design_decl.name.clone(),
                obs_dim,
                pred_dim,
                transposed,
                sites,
                span: beta.span,
            });
        }
    }
    out
}

/// Attempts Pass 5 automatic Stan-scaled Thin-QR orthogonalization on one candidate in `pre`,
/// validating full column rank (`rank(X) == P`), `N >= 2`, `P >= 2`, and collinearity /
/// conditioning on `data` before emitting and replaying a certified [`ThinQrWitness`].
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
#[allow(clippy::too_many_lines)]
pub fn thin_qr_one_with_data(
    pre: &Density<Constrained>,
    data: &BoundData,
    already_done: &[VarId],
    reserved_names: &[&str],
    cfg: ThinQrConfig,
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<ThinQrRewrite>, CertError> {
    let candidates = analyze_thin_qr(pre);
    for cand in candidates {
        if already_done.contains(&cand.beta_var) {
            continue;
        }
        if prior_depends_on_other_param(pre, &cand) {
            decisions_out.push(decline_decision(
                &cand,
                DecisionStatus::Skipped,
                &ThinQrDeclineReason::HierarchicalPrior,
            ));
            continue;
        }
        let n = match resolve_dim_for_qr(pre, cand.obs_dim, data) {
            Ok(v) => v,
            Err(detail) => {
                decisions_out.push(decline_decision(
                    &cand,
                    DecisionStatus::Skipped,
                    &ThinQrDeclineReason::MissingData { detail },
                ));
                continue;
            }
        };
        let p = match resolve_dim_for_qr(pre, cand.pred_dim, data) {
            Ok(v) => v,
            Err(detail) => {
                decisions_out.push(decline_decision(
                    &cand,
                    DecisionStatus::Skipped,
                    &ThinQrDeclineReason::MissingData { detail },
                ));
                continue;
            }
        };
        let x_vals = match eval_thin_qr_design_matrix(
            pre,
            cand.design_var,
            cand.obs_dim,
            cand.pred_dim,
            cand.transposed,
            data,
        ) {
            Ok(vals) => vals,
            Err(detail) => {
                decisions_out.push(decline_decision(
                    &cand,
                    DecisionStatus::Skipped,
                    &ThinQrDeclineReason::MissingData { detail },
                ));
                continue;
            }
        };
        let data_only_design = is_strictly_data_design_var(pre, cand.design_var);
        let linear_predictor_only =
            !cand.sites.is_empty() && !support_bounds_use_var(pre, cand.beta_var);
        let report_res = stan_scaled_thin_qr(&x_vals, n, p, cfg);
        let r_nonsingular = report_res.is_ok();
        if !check_thin_qr_production_gate(&numenomics_cert::ThinQrInput {
            n_obs: n,
            n_pred: p,
            data_only_design,
            r_nonsingular,
            linear_predictor_only,
            scaled_stan_qr: true,
        }) {
            let reason = report_res
                .err()
                .unwrap_or(ThinQrDeclineReason::RankDeficient);
            decisions_out.push(decline_decision(&cand, DecisionStatus::Refused, &reason));
            continue;
        }
        let report = match report_res {
            Ok(r) => r,
            Err(reason) => {
                decisions_out.push(decline_decision(&cand, DecisionStatus::Refused, &reason));
                continue;
            }
        };
        if !cfg.force && !report.is_ill_conditioned {
            decisions_out.push(decline_decision(
                &cand,
                DecisionStatus::Skipped,
                &ThinQrDeclineReason::WellConditioned {
                    max_abs_col_corr: report.max_abs_col_corr,
                    cond_est: report.cond_est,
                },
            ));
            continue;
        }

        let rewrite = build_certified_thin_qr(pre, &cand, &report, reserved_names)?;
        return Ok(Some(rewrite));
    }
    Ok(None)
}

fn decline_decision(
    cand: &ThinQrCandidate,
    status: DecisionStatus,
    reason: &ThinQrDeclineReason,
) -> Decision {
    Decision {
        pass: 5,
        rule: RuleId::new(RULE_THIN_QR),
        status,
        reason: format!("{} ({}): {reason}", cand.beta_name, cand.design_name),
        spans: vec![cand.span],
        predicted_cost: None,
    }
}

/// Returns `true` iff any latent prior factor or raw `potential += ...` summand couples
/// `cand.beta_var` (outside its certified `X @ beta` / row-dot / sum-product linear-predictor
/// sites) with another model `Param`, e.g. hierarchical shrinkage `beta[j] ~ normal(0, tau)` or
/// a regularized horseshoe `potential += normal_lpdf(beta[j], 0, tau * lam_tilde[j])`.
fn prior_depends_on_other_param(pre: &Density<Constrained>, cand: &ThinQrCandidate) -> bool {
    let beta_var = cand.beta_var;
    let param_ids: BTreeSet<VarId> = pre
        .state_vars
        .iter()
        .filter(|v| v.kind == VarKind::Param && v.id != beta_var)
        .map(|v| v.id)
        .collect();
    if param_ids.is_empty() {
        return false;
    }
    let site_set: BTreeSet<ExprId> = cand.sites.iter().copied().collect();
    let empty_skip = BTreeSet::new();
    let uses_other_param =
        |root: ExprId| expr_reaches_var(pre, root, &empty_skip, |vid| param_ids.contains(&vid));
    let uses_beta_outside_sites =
        |root: ExprId| expr_reaches_var(pre, root, &site_set, |vid| vid == beta_var);

    for f in &pre.factors {
        match &f.kind {
            FactorKind::Dist {
                role: FactorRole::Latent,
                value,
                args,
                ..
            } => {
                if expr_uses_var(pre, *value, beta_var) && args.iter().any(|&a| uses_other_param(a))
                {
                    return true;
                }
            }
            FactorKind::Potential {
                role: PotentialRole::Prior { target, .. },
                expr,
                ..
            } if *target == beta_var && uses_other_param(*expr) => {
                return true;
            }
            FactorKind::Potential {
                role: PotentialRole::Raw,
                expr,
                ..
            } => {
                let mut summands = Vec::new();
                let mut seen_v = BTreeSet::new();
                collect_additive_summands(pre, *expr, &mut seen_v, &mut summands);
                if summands
                    .into_iter()
                    .any(|s| uses_beta_outside_sites(s) && uses_other_param(s))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Walks `root` (following deterministic variable bindings) without descending into any expression
/// in `skip_exprs`, returning `true` iff any referenced variable satisfies `pred`.
fn expr_reaches_var(
    pre: &Density<Constrained>,
    root: ExprId,
    skip_exprs: &BTreeSet<ExprId>,
    pred: impl Fn(VarId) -> bool,
) -> bool {
    let mut seen_e = BTreeSet::new();
    let mut seen_v = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(eid) = stack.pop() {
        if skip_exprs.contains(&eid) || !seen_e.insert(eid) {
            continue;
        }
        let Some(node) = pre.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if pred(*vid) {
                    return true;
                }
                if seen_v.insert(*vid)
                    && let Some(dv) = pre.deterministic_vars.iter().find(|v| v.id == *vid)
                    && let Some(init) = dv.init
                {
                    stack.push(init);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = pre.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = pre.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|(e, _)| *e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(lo) => lo.collect_exprs(&mut stack),
        }
    }
    false
}

/// Flattens top-level additive log-density terms (`+`, `-`, unary `-`), following scalar
/// deterministic aliases so combined `potential += prior + normal_lpdf(y, X @ beta, sigma)`
/// statements evaluate prior coupling per summand without false positives on likelihood terms.
fn collect_additive_summands(
    pre: &Density<Constrained>,
    eid: ExprId,
    seen_v: &mut BTreeSet<VarId>,
    out: &mut Vec<ExprId>,
) {
    let Some(node) = pre.exprs.get(eid) else {
        out.push(eid);
        return;
    };
    match &node.kind {
        ExprKind::Map {
            op: MapOp::Add | MapOp::Sub | MapOp::Neg,
            args,
        } => {
            for &a in args {
                collect_additive_summands(pre, a, seen_v, out);
            }
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } if dims.is_empty() => {
            if let Some(dv) = pre.deterministic_vars.iter().find(|v| v.id == *vid)
                && let Some(init) = dv.init
                && seen_v.insert(*vid)
            {
                collect_additive_summands(pre, init, seen_v, out);
                seen_v.remove(vid);
            } else {
                out.push(eid);
            }
        }
        _ => out.push(eid),
    }
}

fn resolve_dim_for_qr(
    pre: &Density<Constrained>,
    dim_id: DimId,
    data: &BoundData,
) -> Result<usize, String> {
    let dim = pre
        .dims
        .iter()
        .find(|d| d.id == dim_id)
        .ok_or_else(|| format!("unknown dim {dim_id:?}"))?;
    match &dim.size {
        Size::Static(n) => Ok(*n),
        Size::Dynamic(name) => data
            .dim_sizes
            .get(name)
            .or_else(|| data.dim_sizes.get(&dim.name))
            .copied()
            .ok_or_else(|| format!("dynamic dim `{}` not bound", dim.name)),
    }
}

#[allow(clippy::too_many_lines)]
fn build_certified_thin_qr(
    pre: &Density<Constrained>,
    cand: &ThinQrCandidate,
    report: &ThinQrDesignReport,
    reserved_names: &[&str],
) -> Result<ThinQrRewrite, CertError> {
    let beta_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == cand.beta_var)
        .expect("candidate beta_var exists in pre.state_vars");

    let next_var_id = VarId(
        pre.state_vars
            .iter()
            .chain(&pre.data_vars)
            .chain(&pre.deterministic_vars)
            .map(|v| v.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );
    let next_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );
    let theta_name = allocate_fresh_name(pre, &format!("{}_theta", beta_decl.name), reserved_names);
    let theta_decl = VarDecl {
        id: next_var_id,
        name: theta_name.clone(),
        kind: VarKind::Param,
        ty: beta_decl.ty.clone(),
        init: None,
        span: beta_decl.span,
    };

    let mut post = pre.clone();
    if let Some(slot) = post.state_vars.iter_mut().find(|v| v.id == cand.beta_var) {
        *slot = theta_decl;
    }

    let span = cand.span;
    let design_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(cand.design_var),
            dims: Vec::new(),
        },
        span,
    );
    let design_mat_expr = if cand.transposed {
        post.exprs.push(
            ExprKind::Contract {
                inputs: vec![(design_ref, vec![0, 1])],
                output: vec![1, 0],
            },
            span,
        )
    } else {
        design_ref
    };
    let q_ast_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_Q_AST_KERNEL),
            args: vec![design_mat_expr],
        },
        span,
    );
    let r_ast_inv_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_R_AST_INV_KERNEL),
            args: vec![design_mat_expr],
        },
        span,
    );
    let log_jac_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_LOG_ABS_DET_INV_KERNEL),
            args: vec![design_mat_expr],
        },
        span,
    );
    let theta_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(next_var_id),
            dims: Vec::new(),
        },
        span,
    );

    // Build exact rewritten linear-predictor expressions `Q_ast @ theta` / `dot(Q_ast[i], theta)`.
    let mut subst = BTreeMap::new();
    let mut rewritten_sites = Vec::with_capacity(cand.sites.len());
    for &pre_e in &cand.sites {
        let post_e = build_rewritten_site(&mut post.exprs, pre, pre_e, cand, q_ast_expr, theta_ref);
        subst.insert(pre_e, post_e);
        rewritten_sites.push((pre_e, post_e));
    }

    // Rewrite existing deterministic vars and factors bottom-up using `subst`.
    let mut memo = subst.clone();
    for dv in &mut post.deterministic_vars {
        if let Some(init) = dv.init {
            dv.init = Some(rewrite_expr_with_subst(
                &mut post.exprs,
                pre,
                init,
                &mut memo,
            ));
        }
    }
    for f in &mut post.factors {
        rewrite_factor_with_subst(&mut post.exprs, pre, f, &mut memo);
    }

    // Append deterministic reconstruction binding `beta = R_ast^{-1} @ theta`.
    let beta_init = post.exprs.push(
        ExprKind::Contract {
            inputs: vec![(r_ast_inv_expr, vec![0, 1]), (theta_ref, vec![1])],
            output: vec![0],
        },
        span,
    );
    let mut beta_det = beta_decl.clone();
    beta_det.kind = VarKind::Deterministic;
    beta_det.init = Some(beta_init);
    post.deterministic_vars.push(beta_det);

    // Append constant Jacobian potential `-sum_i ln |R_ast[i, i]|`.
    post.factors.push(Factor {
        id: next_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: log_jac_expr,
            scope: vec![cand.design_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span,
    });

    let witness = ThinQrWitness {
        beta_var: cand.beta_var,
        theta_var: next_var_id,
        design_var: cand.design_var,
        obs_dim: cand.obs_dim,
        pred_dim: cand.pred_dim,
        transposed: cand.transposed,
        q_ast_expr,
        r_ast_inv_expr,
        jacobian_factor_id: next_factor_id,
        rewritten_sites: rewritten_sites.clone(),
    };

    let cert = RewriteCertificate::seal(
        RULE_THIN_QR,
        THEOREM_THIN_QR,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::ThinQr(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let reconstruct = Kernel::new(KernelKind::Deterministic {
        bindings: vec![(cand.beta_var, beta_init)],
    });
    let short_hash = &cert.digest.to_hex()[..6];
    let decision = Decision {
        pass: 5,
        rule: RuleId::new(RULE_THIN_QR),
        status: DecisionStatus::Fired,
        reason: format!(
            "{} = R_ast^-1 @ {theta_name} (X={}, N={}, P={}, max|corr|={:.3}, cond={:.1}), cert=Proved@{short_hash}",
            cand.beta_name,
            cand.design_name,
            report.n,
            report.p,
            report.max_abs_col_corr,
            report.cond_est,
        ),
        spans: vec![span],
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_THIN_QR),
        evidence: Evidence::Proved {
            theorem: THEOREM_THIN_QR.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(ThinQrRewrite {
        beta_name: cand.beta_name.clone(),
        beta_var: cand.beta_var,
        theta_name,
        theta_var: next_var_id,
        design_name: cand.design_name.clone(),
        design_var: cand.design_var,
        obs_dim: cand.obs_dim,
        pred_dim: cand.pred_dim,
        transposed: cand.transposed,
        q_ast_expr,
        r_ast_inv_expr,
        jacobian_factor_id: next_factor_id,
        rewritten_sites,
        certificate: cert,
        rewrite,
    })
}

#[allow(clippy::too_many_lines)]
fn match_design_beta_site(
    d: &Density<Constrained>,
    kind: &ExprKind,
    beta_var: VarId,
    pred_dim: DimId,
) -> Option<(VarId, DimId, bool)> {
    let is_beta = |e: ExprId| {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                dims,
            }) if *v == beta_var && dims.is_empty()
        )
    };
    let lookup_design_dims = |vid: VarId| -> Option<[DimId; 2]> {
        if !is_strictly_data_design_var(d, vid) {
            return None;
        }
        let dv = d
            .data_vars
            .iter()
            .chain(&d.deterministic_vars)
            .find(|v| v.id == vid)?;
        if dv.ty.dtype == Dtype::Real && dv.ty.dims.len() == 2 {
            Some([dv.ty.dims[0], dv.ty.dims[1]])
        } else {
            None
        }
    };
    let match_standard_ref = |e: ExprId| -> Option<(VarId, DimId, bool)> {
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) = d.exprs.get(e).map(|n| &n.kind)
        else {
            return None;
        };
        if !dims.is_empty() {
            return None;
        }
        let [d0, d1] = lookup_design_dims(*vid)?;
        (d1 == pred_dim).then_some((*vid, d0, false))
    };
    let match_transposed_ref = |e: ExprId| -> Option<(VarId, DimId, bool)> {
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) = d.exprs.get(e).map(|n| &n.kind)
        else {
            return None;
        };
        if !dims.is_empty() {
            return None;
        }
        let [d0, d1] = lookup_design_dims(*vid)?;
        (d0 == pred_dim).then_some((*vid, d1, true))
    };
    let match_transpose_of_transposed = |e: ExprId| -> Option<(VarId, DimId, bool)> {
        let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(e).map(|n| &n.kind) else {
            return None;
        };
        if inputs.len() == 1
            && inputs[0].1.len() == 2
            && output.len() == 2
            && inputs[0].1[0] != inputs[0].1[1]
            && output[0] == inputs[0].1[1]
            && output[1] == inputs[0].1[0]
        {
            match_transposed_ref(inputs[0].0)
        } else {
            None
        }
    };
    let match_design_row = |e: ExprId| -> Option<(VarId, DimId, bool)> {
        let Some(ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        }) = d.exprs.get(e).map(|n| &n.kind)
        else {
            return None;
        };
        if !is_scalar_gather_index(d, *index, 0) {
            return None;
        }
        if *axis == 0
            && let Some((dv, obs_dim, false)) = match_standard_ref(*source)
            && *dim == obs_dim
        {
            return Some((dv, obs_dim, false));
        }
        if let Some((dv, obs_dim, true)) = match_transposed_ref(*source)
            && *dim == obs_dim
            && *axis == usize::from(pred_dim == obs_dim)
        {
            return Some((dv, obs_dim, true));
        }
        if *axis == 0
            && let Some((dv, obs_dim, true)) = match_transpose_of_transposed(*source)
            && *dim == obs_dim
        {
            return Some((dv, obs_dim, true));
        }
        None
    };

    match kind {
        ExprKind::Contract { inputs, output } if inputs.len() == 2 => {
            if output.len() == 1 {
                let out_lbl = output[0];
                let check = |(m_e, m_lbls): &(ExprId, Vec<u8>),
                             (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                    if !is_beta(*v_e)
                        || m_lbls.len() != 2
                        || v_lbls.len() != 1
                        || m_lbls[0] == m_lbls[1]
                    {
                        return None;
                    }
                    if m_lbls[0] == out_lbl && m_lbls[1] == v_lbls[0] {
                        return match_standard_ref(*m_e)
                            .or_else(|| match_transpose_of_transposed(*m_e));
                    }
                    if m_lbls[0] == v_lbls[0] && m_lbls[1] == out_lbl {
                        return match_transposed_ref(*m_e);
                    }
                    None
                };
                return check(&inputs[0], &inputs[1]).or_else(|| check(&inputs[1], &inputs[0]));
            }

            if output.is_empty() {
                let check = |(r_e, r_lbls): &(ExprId, Vec<u8>),
                             (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                    if !is_beta(*v_e)
                        || r_lbls.len() != 1
                        || v_lbls.len() != 1
                        || r_lbls[0] != v_lbls[0]
                    {
                        return None;
                    }
                    match_design_row(*r_e)
                };
                return check(&inputs[0], &inputs[1]).or_else(|| check(&inputs[1], &inputs[0]));
            }
            None
        }
        // Elementwise sum-product forms:
        // - `sum(X_eff * beta, P)` / `sum(beta * X_eff, P)` -> `Q_ast @ theta`
        // - `sum(X_eff[i] * beta)` / `sum(beta * X_eff[i])` -> `dot(Q_ast[i], theta)`
        ExprKind::Reduce {
            op: ReduceOp::Sum,
            dims,
            arg,
        } if dims.as_slice() == [pred_dim] => {
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(*arg).map(|n| &n.kind)
            else {
                return None;
            };
            if args.len() != 2 {
                return None;
            }
            let check = |x_e: ExprId, v_e: ExprId| -> Option<(VarId, DimId, bool)> {
                if !is_beta(v_e) {
                    return None;
                }
                match_standard_ref(x_e)
                    .filter(|&(_, obs_dim, _)| obs_dim != pred_dim)
                    .or_else(|| {
                        match_transposed_ref(x_e).filter(|&(_, obs_dim, _)| obs_dim != pred_dim)
                    })
                    .or_else(|| {
                        match_transpose_of_transposed(x_e)
                            .filter(|&(_, obs_dim, _)| obs_dim != pred_dim)
                    })
                    .or_else(|| match_design_row(x_e))
            };
            check(args[0], args[1]).or_else(|| check(args[1], args[0]))
        }
        _ => None,
    }
}

/// Returns `true` iff `expr` is provably scalar (0-dimensional) so `Gather { source: X, axis: 0, index: expr }`
/// selects a single 1D row of `X` (`real[P]`) rather than a 2D batch slice (`real[M, P]`).
fn is_scalar_gather_index(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::PlateIndex(_) | Atom::Fill { .. },
            dims,
        } => dims.is_empty(),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } => {
            dims.is_empty()
                && d.state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty())
        }
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            let source_is_1d_dim = matches!(
                d.exprs.get(*source).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    dims,
                }) if dims.is_empty()
                    && d.state_vars
                        .iter()
                        .chain(&d.data_vars)
                        .chain(&d.deterministic_vars)
                        .find(|v| v.id == *vid)
                        .is_some_and(|v| v.ty.dims.as_slice() == [*dim])
            );
            source_is_1d_dim && is_scalar_gather_index(d, *index, depth + 1)
        }
        ExprKind::Map { op, args } if !matches!(op, MapOp::Expand(_)) => {
            !args.is_empty()
                && args
                    .iter()
                    .all(|&a| is_scalar_gather_index(d, a, depth + 1))
        }
        _ => false,
    }
}

fn build_rewritten_site(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    pre_e: ExprId,
    cand: &ThinQrCandidate,
    q_ast_expr: ExprId,
    theta_ref: ExprId,
) -> ExprId {
    let node = pre.exprs.get(pre_e).expect("valid site ExprId");
    let span = node.span;
    let build_row_dot = |exprs: &mut ExprStore, index: ExprId| {
        let q_row = exprs.push(
            ExprKind::Gather {
                source: q_ast_expr,
                dim: cand.obs_dim,
                axis: 0,
                index,
            },
            span,
        );
        exprs.push(
            ExprKind::Contract {
                inputs: vec![(q_row, vec![0]), (theta_ref, vec![0])],
                output: Vec::new(),
            },
            span,
        )
    };
    match &node.kind {
        ExprKind::Contract { inputs, output } => {
            if output.len() == 1 {
                let out_lbl = output[0];
                let contract_lbl = u8::from(out_lbl == 0);
                exprs.push(
                    ExprKind::Contract {
                        inputs: vec![
                            (q_ast_expr, vec![out_lbl, contract_lbl]),
                            (theta_ref, vec![contract_lbl]),
                        ],
                        output: vec![out_lbl],
                    },
                    span,
                )
            } else {
                // Row dot `dot(X[i], beta)` -> `dot(Q_ast[i], theta)`.
                let index = inputs
                    .iter()
                    .find_map(|&(e, _)| match pre.exprs.get(e).map(|n| &n.kind) {
                        Some(ExprKind::Gather { index, .. }) => Some(*index),
                        _ => None,
                    })
                    .expect("row dot site has Gather");
                build_row_dot(exprs, index)
            }
        }
        ExprKind::Reduce {
            op: ReduceOp::Sum,
            arg,
            ..
        } => {
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = pre.exprs.get(*arg).map(|n| &n.kind)
            else {
                unreachable!("matched sum-mul site always wraps MapOp::Mul");
            };
            if let Some(index) =
                args.iter()
                    .find_map(|&e| match pre.exprs.get(e).map(|n| &n.kind) {
                        Some(ExprKind::Gather { index, .. }) => Some(*index),
                        _ => None,
                    })
            {
                // Row sum-product `sum(X[i] * beta)` -> `dot(Q_ast[i], theta)`.
                build_row_dot(exprs, index)
            } else {
                // Vectorized `sum(X * beta, P)` -> `Q_ast @ theta`.
                exprs.push(
                    ExprKind::Contract {
                        inputs: vec![(q_ast_expr, vec![0, 1]), (theta_ref, vec![1])],
                        output: vec![0],
                    },
                    span,
                )
            }
        }
        _ => unreachable!("matched site is always Contract or Reduce(Sum, Map(Mul, ...))"),
    }
}

fn collect_reachable_exprs(d: &Density<Constrained>) -> BTreeSet<ExprId> {
    fn walk(d: &Density<Constrained>, e: ExprId, out: &mut BTreeSet<ExprId>) {
        if !out.insert(e) {
            return;
        }
        let Some(node) = d.exprs.get(e) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                for &a in args {
                    walk(d, a, out);
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    walk(d, a, out);
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = d.user_ode(ode_id)
                {
                    walk(d, ode.rhs, out);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = d.user_algebra(alg_id)
                {
                    walk(d, alg.residual, out);
                }
            }
            ExprKind::Reduce { arg, .. } => walk(d, *arg, out),
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, out);
                walk(d, *index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(inp, _) in inputs {
                    walk(d, inp, out);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                walk(d, *init, out);
                walk(d, *body, out);
            }
            ExprKind::LinOp(lo) => {
                let mut child = Vec::new();
                lo.collect_exprs(&mut child);
                for c in child {
                    walk(d, c, out);
                }
            }
        }
    }
    let mut out = BTreeSet::new();
    for dv in &d.deterministic_vars {
        if let Some(init) = dv.init {
            walk(d, init, &mut out);
        }
    }
    for f in &d.factors {
        match &f.kind {
            FactorKind::Dist { value, args, .. } => {
                walk(d, *value, &mut out);
                for &a in args {
                    walk(d, a, &mut out);
                }
            }
            FactorKind::Potential { expr, .. } => walk(d, *expr, &mut out),
            _ => {}
        }
        if let Some(m) = &f.modifier {
            walk_modifier(d, m, &mut out);
        }
    }
    out
}

fn walk_modifier(d: &Density<Constrained>, m: &DistModifier, out: &mut BTreeSet<ExprId>) {
    fn walk_e(d: &Density<Constrained>, e: ExprId, out: &mut BTreeSet<ExprId>) {
        if !out.insert(e) {
            return;
        }
        let Some(node) = d.exprs.get(e) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                for &a in args {
                    walk_e(d, a, out);
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    walk_e(d, a, out);
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = d.user_ode(ode_id)
                {
                    walk_e(d, ode.rhs, out);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = d.user_algebra(alg_id)
                {
                    walk_e(d, alg.residual, out);
                }
            }
            ExprKind::Reduce { arg, .. } => walk_e(d, *arg, out),
            ExprKind::Gather { source, index, .. } => {
                walk_e(d, *source, out);
                walk_e(d, *index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(inp, _) in inputs {
                    walk_e(d, inp, out);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                walk_e(d, *init, out);
                walk_e(d, *body, out);
            }
            ExprKind::LinOp(lo) => {
                let mut child = Vec::new();
                lo.collect_exprs(&mut child);
                for c in child {
                    walk_e(d, c, out);
                }
            }
        }
    }
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(l) = b.lo {
                walk_e(d, l, out);
            }
            if let Some(u) = b.hi {
                walk_e(d, u, out);
            }
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => walk_e(d, *e, out),
        DistModifier::Chain(v) => {
            for item in v {
                walk_modifier(d, item, out);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn rewrite_expr_with_subst(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    e: ExprId,
    memo: &mut BTreeMap<ExprId, ExprId>,
) -> ExprId {
    if let Some(&mapped) = memo.get(&e) {
        return mapped;
    }
    let Some(node) = pre.exprs.get(e) else {
        return e;
    };
    let span = node.span;
    let new_kind = match &node.kind {
        ExprKind::Atom { .. } | ExprKind::LinOp(_) => {
            memo.insert(e, e);
            return e;
        }
        ExprKind::Map { op, args } => {
            let new_args: Vec<ExprId> = args
                .iter()
                .map(|&a| rewrite_expr_with_subst(exprs, pre, a, memo))
                .collect();
            if new_args == *args {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Map {
                op: *op,
                args: new_args,
            }
        }
        ExprKind::Call { kernel, args } => {
            let new_args: Vec<ExprId> = args
                .iter()
                .map(|&a| rewrite_expr_with_subst(exprs, pre, a, memo))
                .collect();
            if new_args == *args {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Call {
                kernel: kernel.clone(),
                args: new_args,
            }
        }
        ExprKind::Reduce { op, dims, arg } => {
            let new_arg = rewrite_expr_with_subst(exprs, pre, *arg, memo);
            if new_arg == *arg {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Reduce {
                op: *op,
                dims: dims.clone(),
                arg: new_arg,
            }
        }
        ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        } => {
            let ns = rewrite_expr_with_subst(exprs, pre, *source, memo);
            let ni = rewrite_expr_with_subst(exprs, pre, *index, memo);
            if ns == *source && ni == *index {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Gather {
                source: ns,
                dim: *dim,
                axis: *axis,
                index: ni,
            }
        }
        ExprKind::Contract { inputs, output } => {
            let new_inputs: Vec<(ExprId, Vec<u8>)> = inputs
                .iter()
                .map(|(inp, lbls)| {
                    (
                        rewrite_expr_with_subst(exprs, pre, *inp, memo),
                        lbls.clone(),
                    )
                })
                .collect();
            if new_inputs == *inputs {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Contract {
                inputs: new_inputs,
                output: output.clone(),
            }
        }
        ExprKind::Scan {
            seq_dim,
            init,
            carry_var,
            body,
            output,
        } => {
            let ni = rewrite_expr_with_subst(exprs, pre, *init, memo);
            let nb = rewrite_expr_with_subst(exprs, pre, *body, memo);
            if ni == *init && nb == *body {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Scan {
                seq_dim: *seq_dim,
                init: ni,
                carry_var: *carry_var,
                body: nb,
                output: *output,
            }
        }
    };
    let id = exprs.push(new_kind, span);
    memo.insert(e, id);
    id
}

fn rewrite_factor_with_subst(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    f: &mut Factor,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match &mut f.kind {
        FactorKind::Dist { value, args, .. } => {
            *value = rewrite_expr_with_subst(exprs, pre, *value, memo);
            for a in args {
                *a = rewrite_expr_with_subst(exprs, pre, *a, memo);
            }
        }
        FactorKind::Potential { expr, .. } => {
            *expr = rewrite_expr_with_subst(exprs, pre, *expr, memo);
        }
        _ => {}
    }
    if let Some(m) = &mut f.modifier {
        rewrite_modifier_with_subst(exprs, pre, m, memo);
    }
}

fn rewrite_modifier_with_subst(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    m: &mut DistModifier,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(l) = &mut b.lo {
                *l = rewrite_expr_with_subst(exprs, pre, *l, memo);
            }
            if let Some(u) = &mut b.hi {
                *u = rewrite_expr_with_subst(exprs, pre, *u, memo);
            }
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => {
            *e = rewrite_expr_with_subst(exprs, pre, *e, memo);
        }
        DistModifier::Chain(v) => {
            for item in v {
                rewrite_modifier_with_subst(exprs, pre, item, memo);
            }
        }
    }
}

fn allocate_fresh_name(
    pre: &Density<Constrained>,
    primary: &str,
    reserved_names: &[&str],
) -> String {
    let mut taken: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    taken.extend(reserved_names.iter().copied());
    if !taken.contains(primary) {
        return primary.to_owned();
    }
    for suffix in 1usize.. {
        let candidate = format!("{primary}_{suffix}");
        if !taken.contains(candidate.as_str()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix iterator")
}
