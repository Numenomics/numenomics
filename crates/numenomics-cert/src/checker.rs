//! Minimal trusted certificate replay verifier (Gate 2 Stop Condition: tiny, pure,
//! auditable, zero `unsafe`, zero floating-point heuristics).

use crate::cert::{
    CertWitness, ConjugateFamily, ConjugateObsAccess, DenseGpWitness,
    DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior, DynamicBlockTermAccess,
    DynamicBlockWitness, FpStabilizeWitness, HelmertCollapseWitness, HelmertZeroMeanWitness,
    HmmEmissionArg, HmmMarginalWitness, KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON,
    KERNEL_DYNAMIC_BLOCK_MARGINAL, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT, KERNEL_KRONECKER_GP_MARGINAL,
    KERNEL_KRONECKER_GP_RECONSTRUCT, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR, KERNEL_LOGQUAD_MULTI_OBS_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_MARGINAL, KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC,
    KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC, KERNEL_LOGQUAD_NC_MV_COND_LINEAR,
    KERNEL_LOGQUAD_NC_MV_COND_PREC, KroneckerGpWitness, LogQuadBlockDiagMvWitness,
    LogQuadBlockDiagWitness, LogQuadMultiObsBlockDiagWitness, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, MultiObsFactorWitness, NonCenterWitness,
    NonGaussianConjugateWitness, ObsIndexSpec, PartialCenterWitness, RULE_DENSE_GP_MARGINAL,
    RULE_DYNAMIC_BLOCK_MARGINAL, RULE_FP_STABILIZE, RULE_HELMERT_COLLAPSE, RULE_HELMERT_ZERO_MEAN,
    RULE_HMM_MARGINAL, RULE_KRONECKER_GP_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG,
    RULE_LOGQUAD_BLOCK_DIAG_MV, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RULE_NON_CENTER, RULE_PARTIAL_CENTER, RULE_THIN_QR,
    RewriteCertificate, THEOREM_DENSE_GP_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL,
    THEOREM_FP_STABILIZE, THEOREM_HELMERT_COLLAPSE, THEOREM_HELMERT_ZERO_MEAN,
    THEOREM_HMM_MARGINAL, THEOREM_KRONECKER_GP_MARGINAL, THEOREM_LOGQUAD_BLOCK_DIAG,
    THEOREM_LOGQUAD_BLOCK_DIAG_MV, THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, THEOREM_NON_CENTER,
    THEOREM_PARTIAL_CENTER, THEOREM_THIN_QR, ThinQrWitness,
};
use crate::fp::{
    bitwise_eq_tainted_exprs, expr_kind_bits_eq, map_expr_children, map_factor_exprs, zip_children,
    zip_expr_children,
};
use crate::tono::{
    block_diag_precision_obligation, dense_gp_positivity_obligation, replay_tono_cert,
};
use numenomics_model::{
    Atom, Constrained, Density, DensityKernel, DimId, DimKind, DistFamily, DistModifier, Dtype,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, GpKernel,
    HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL, LinOp, Literal, MapOp,
    PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL, PotentialRole, ReduceOp, Stage,
    Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL, VarId,
    VarKind,
};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Deterministic certificate rejection reason.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CertError {
    /// Certificate SHA-256 digest does not match its payload.
    #[error("corrupted certificate: digest mismatch")]
    DigestMismatch,
    /// Pre/post densities do not share the certified Level 1 `Model` hash.
    #[error("certificate model_hash mismatch")]
    ModelHashMismatch,
    /// Pre-rewrite density hash does not match `cert.pre_density_hash`.
    #[error("pre-rewrite density content hash mismatch")]
    PreDensityHashMismatch,
    /// Post-rewrite density hash does not match `cert.post_density_hash`.
    #[error("post-rewrite density content hash mismatch")]
    PostDensityHashMismatch,
    /// Certificate represents a vacuous rewrite (identical pre/post density or blank rule/theorem).
    #[error("vacuous rewrite certificate: {0}")]
    VacuousRewrite(String),
    /// Unknown or unregistered rule/theorem pair.
    #[error("unknown rule/theorem pair: rule=`{rule}`, theorem=`{theorem}`")]
    UnknownTheorem {
        /// Claimed rule ID.
        rule: String,
        /// Claimed theorem name.
        theorem: String,
    },
    /// Constrained-frame rewrite unexpectedly carried bijector Jacobians.
    #[error("constrained-frame density must have zero bijector Jacobians")]
    UnexpectedJacobians,
    /// Eliminated variable missing or has invalid dtype/dims/support.
    #[error("invalid eliminated variable {0:?}: {1}")]
    InvalidEliminatedVar(VarId, String),
    /// Post-rewrite state variables do not equal `pre.state_vars \ {eliminated}`.
    #[error("post-rewrite surviving state variables do not match pre minus eliminated")]
    SurvivingStateMismatch,
    /// Claimed prior factor does not match `alpha[g] ~ normal(mu, tau)`.
    #[error("invalid Gaussian prior factor: {0}")]
    InvalidPriorFactor(String),
    /// Claimed observation factor does not match `observe y[...] ~ normal(alpha[...], sigma)`.
    #[error("invalid Gaussian observation factor: {0}")]
    InvalidObsFactor(String),
    /// Eliminated variable is referenced outside its certified prior and observation factors.
    #[error("unsound elimination: variable {0:?} is still referenced outside certified factors")]
    LeakedVariableReference(VarId),
    /// Scale parameter could not be algebraically proved strictly positive (`P > 0` side-condition).
    #[error("unproved strict positivity for scale expression {0:?}")]
    UnprovedPositiveDefiniteness(ExprId),
    /// Flat word-array Tono proof certificate replay failed.
    #[error("Tono precision certificate replay failed: {0}")]
    TonoReplayFailed(String),
    /// Post-rewrite factor list does not match replacing `{prior, obs}` with `marginal`.
    #[error("post-rewrite factor structure invalid: {0}")]
    InvalidPostFactors(String),
    /// A `certified` compile met a rewrite whose evidence is not [`Evidence::Proved`]
    /// by its own replayed certificate.
    ///
    /// [`Evidence::Proved`]: numenomics_model::Evidence::Proved
    #[error("certified compile refuses unproved rewrite `{rule}`: {evidence}")]
    UnprovedRewrite {
        /// Rewrite rule ID.
        rule: String,
        /// Description of the evidence that was offered instead.
        evidence: String,
    },
    /// Pass 5 non-centering witness or affine pushforward specification failed verification.
    #[error("invalid non-centering rewrite: {0}")]
    InvalidNonCenter(String),
    /// Pass 3 HMM forward marginalization witness failed verification.
    #[error("invalid HMM marginalization rewrite: {0}")]
    InvalidHmmMarginal(String),
    /// Pass 4 multivariate `BlockDiag(k)` varying-slopes witness failed verification.
    #[error("invalid multivariate BlockDiag elimination: {0}")]
    InvalidBlockDiagMv(String),
    /// Pass 1 floating-point stabilization witness failed verification.
    #[error("invalid floating-point stabilization: {0}")]
    InvalidFpStabilize(String),
    /// Pass 4 dense RBF GP witness failed the 5-point `NumenomicsPPL.denseGp_sound` contract.
    #[error("invalid dense GP elimination: {0}")]
    InvalidDenseGp(String),
    /// Pass 4 dynamic Gaussian block witness failed `DynamicBlock.lean` soundness verification.
    #[error("invalid dynamic Gaussian block elimination: {0}")]
    InvalidDynamicBlock(String),
    /// Pass 4 non-Gaussian conjugate witness failed `V010StructuralPasses.lean` verification.
    #[error("invalid non-Gaussian conjugate elimination: {0}")]
    InvalidConjugate(String),
    /// Pass 5 automatic thin-QR orthogonalization witness failed verification.
    #[error("invalid thin-QR orthogonalization rewrite: {0}")]
    InvalidThinQr(String),
    /// Pass 5 Helmert intercept-mean collapse witness failed verification.
    #[error("invalid Helmert intercept-mean collapse rewrite: {0}")]
    InvalidHelmertCollapse(String),
    /// Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination witness failed verification.
    #[error("invalid Helmert zero-mean elimination rewrite: {0}")]
    InvalidHelmertZeroMean(String),
    /// Pass 5 partial centering witness failed verification.
    #[error("invalid partial centering rewrite: {0}")]
    InvalidPartialCenter(String),
    /// Pass 4 Kronecker 2D GP witness failed `KroneckerGpV010.lean` soundness verification.
    #[error("invalid Kronecker 2D GP elimination: {0}")]
    InvalidKroneckerGp(String),
}

/// Verifies `cert` against `(pre, post)` directly, rejecting any tampered or unsound rewrite.
///
/// # Errors
/// Returns a deterministic [`CertError`] if any hash, digest, side-condition,
/// exhaustiveness invariant, or positivity proof fails.
#[allow(clippy::too_many_lines)]
pub fn verify_certificate(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    cert: &RewriteCertificate,
) -> Result<(), CertError> {
    if cert.compute_digest() != cert.digest {
        return Err(CertError::DigestMismatch);
    }
    if cert.rule_id.trim().is_empty() || cert.theorem.trim().is_empty() {
        return Err(CertError::VacuousRewrite(
            "rule_id and theorem must be non-empty".into(),
        ));
    }
    if pre.model_hash != cert.model_hash || post.model_hash != cert.model_hash {
        return Err(CertError::ModelHashMismatch);
    }
    let pre_hash = pre.content_hash();
    if pre_hash != cert.pre_density_hash {
        return Err(CertError::PreDensityHashMismatch);
    }
    let post_hash = post.content_hash();
    if post_hash != cert.post_density_hash {
        return Err(CertError::PostDensityHashMismatch);
    }
    if pre_hash == post_hash {
        return Err(CertError::VacuousRewrite(
            "pre and post density content hashes are identical".into(),
        ));
    }
    if !pre.jacobians.is_empty() || !post.jacobians.is_empty() {
        return Err(CertError::UnexpectedJacobians);
    }
    let mut pre_fids = BTreeSet::new();
    for f in &pre.factors {
        if !pre_fids.insert(f.id) {
            return Err(CertError::InvalidPostFactors(format!(
                "duplicate factor id {:?} in pre.factors",
                f.id
            )));
        }
    }
    let mut post_fids = BTreeSet::new();
    for f in &post.factors {
        if !post_fids.insert(f.id) {
            return Err(CertError::InvalidPostFactors(format!(
                "duplicate factor id {:?} in post.factors",
                f.id
            )));
        }
    }

    match &cert.witness {
        CertWitness::LogQuadBlockDiag(w) => {
            if cert.rule_id != RULE_LOGQUAD_BLOCK_DIAG || cert.theorem != THEOREM_LOGQUAD_BLOCK_DIAG
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_block_diag(pre, post, w)
        }
        CertWitness::NonCenter(w) => {
            if cert.rule_id != RULE_NON_CENTER || cert.theorem != THEOREM_NON_CENTER {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_non_center(pre, post, w)
        }
        CertWitness::HmmMarginal(w) => {
            if cert.rule_id != RULE_HMM_MARGINAL || cert.theorem != THEOREM_HMM_MARGINAL {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_hmm_marginal(pre, post, w)
        }
        CertWitness::LogQuadBlockDiagMv(w) => {
            if cert.rule_id != RULE_LOGQUAD_BLOCK_DIAG_MV
                || cert.theorem != THEOREM_LOGQUAD_BLOCK_DIAG_MV
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_block_diag_mv(pre, post, w)
        }
        CertWitness::FpStabilize(w) => {
            if cert.rule_id != RULE_FP_STABILIZE || cert.theorem != THEOREM_FP_STABILIZE {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_fp_stabilize(pre, post, w)
        }
        CertWitness::LogQuadNonCenteredBlockDiag(w) => {
            if cert.rule_id != RULE_LOGQUAD_NC_BLOCK_DIAG
                || cert.theorem != THEOREM_LOGQUAD_NC_BLOCK_DIAG
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_nc_block_diag(pre, post, w)
        }
        CertWitness::LogQuadNonCenteredBlockDiagMv(w) => {
            if cert.rule_id != RULE_LOGQUAD_NC_BLOCK_DIAG_MV
                || cert.theorem != THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_nc_block_diag_mv(pre, post, w)
        }
        CertWitness::LogQuadMultiObsBlockDiag(w) => {
            if cert.rule_id != RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG
                || cert.theorem != THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_multi_obs_block_diag(pre, post, w)
        }
        CertWitness::DenseGp(w) => {
            if cert.rule_id != RULE_DENSE_GP_MARGINAL || cert.theorem != THEOREM_DENSE_GP_MARGINAL {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_dense_gp(pre, post, w)
        }
        CertWitness::DynamicBlock(w) => {
            if cert.rule_id != RULE_DYNAMIC_BLOCK_MARGINAL
                || cert.theorem != THEOREM_DYNAMIC_BLOCK_MARGINAL
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_dynamic_block(pre, post, w)
        }
        CertWitness::NonGaussianConjugate(w) => {
            if cert.rule_id != w.family.rule_id() || cert.theorem != w.expected_theorem() {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_non_gaussian_conjugate(pre, post, w)
        }
        CertWitness::ThinQr(w) => {
            if cert.rule_id != RULE_THIN_QR || cert.theorem != THEOREM_THIN_QR {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_thin_qr(pre, post, w)
        }
        CertWitness::HelmertCollapse(w) => {
            if cert.rule_id != RULE_HELMERT_COLLAPSE || cert.theorem != THEOREM_HELMERT_COLLAPSE {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_helmert_collapse(pre, post, w)
        }
        CertWitness::PartialCenter(w) => {
            if cert.rule_id != RULE_PARTIAL_CENTER || cert.theorem != THEOREM_PARTIAL_CENTER {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_partial_center(pre, post, w)
        }
        CertWitness::KroneckerGp(w) => {
            if cert.rule_id != RULE_KRONECKER_GP_MARGINAL
                || cert.theorem != THEOREM_KRONECKER_GP_MARGINAL
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_kronecker_gp(pre, post, w)
        }
        CertWitness::HelmertZeroMean(w) => {
            if cert.rule_id != RULE_HELMERT_ZERO_MEAN || cert.theorem != THEOREM_HELMERT_ZERO_MEAN {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_helmert_zero_mean(pre, post, w)
        }
    }
}

/// Verifies that `post` is `pre` with the expressions in `w.sites` replaced, and nothing else.
///
/// Walks the pairs `old -> new` that the factors and deterministic definitions put in
/// correspondence. Each pair is one of three: a site, whose two sides must match its rule; the
/// same expression, with no site below it; or a copy of the old node over corresponding children.
fn verify_fp_stabilize(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &FpStabilizeWitness,
) -> Result<(), CertError> {
    let invalid = |message: String| CertError::InvalidFpStabilize(message);

    // 1. Every site is listed once and introduces a fresh expression.
    if w.sites.is_empty() {
        return Err(CertError::VacuousRewrite(
            "fp_stabilize witness lists no site".into(),
        ));
    }
    let eq_tainted = bitwise_eq_tainted_exprs(pre);
    let mut sites = BTreeMap::new();
    for site in &w.sites {
        if (site.new_expr.0 as usize) < pre.exprs.len() {
            return Err(invalid(format!("{:?} is not fresh", site.new_expr)));
        }
        if eq_tainted.contains(&site.old_expr) {
            return Err(invalid(format!(
                "{:?} feeds a bitwise equality/inequality comparison and cannot be rewritten",
                site.old_expr
            )));
        }
        if sites.insert(site.old_expr, site).is_some() {
            return Err(invalid(format!("duplicate site {:?}", site.old_expr)));
        }
    }

    // 2. Only expressions change.
    if post.state_vars != pre.state_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;

    // 3. Factors and deterministic definitions agree up to the expressions they refer to.
    let mut pending = BTreeMap::new();
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for fp_stabilize".into(),
        ));
    }
    for (old, new) in pre.factors.iter().zip(&post.factors) {
        let pairs = zip_children(old, new, map_factor_exprs).ok_or_else(|| {
            CertError::InvalidPostFactors(format!("factor {:?} altered by fp_stabilize", old.id))
        })?;
        for (old_expr, new_expr) in pairs {
            relate(&mut pending, old_expr, new_expr)?;
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid("deterministic variable count mismatch".into()));
    }
    for (old, new) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        let mut expected = old.clone();
        expected.init = new.init;
        if expected != *new || old.init.is_some() != new.init.is_some() {
            return Err(invalid(format!(
                "deterministic variable `{}` altered",
                old.name
            )));
        }
        if let (Some(old_expr), Some(new_expr)) = (old.init, new.init) {
            relate(&mut pending, old_expr, new_expr)?;
        }
    }

    // 4. Resolve the pairs from the highest old expression down. Operands precede their node in
    //    the arena, so a pair is complete when it is reached, and the walk terminates.
    while let Some((old, new)) = pending.pop_last() {
        let (Some(old_node), Some(new_node)) = (pre.exprs.get(old), post.exprs.get(new)) else {
            return Err(invalid(format!("dangling pair {old:?} -> {new:?}")));
        };
        let pairs: Vec<(ExprId, ExprId)> = if let Some(site) = sites.remove(&old) {
            if site.new_expr != new {
                return Err(invalid(format!(
                    "{old:?} is replaced by {new:?}, not by its certified {:?}",
                    site.new_expr
                )));
            }
            let lhs = site.rule.match_lhs(pre, old).ok_or_else(|| {
                invalid(format!(
                    "{old:?} does not match the pattern of {:?}",
                    site.rule
                ))
            })?;
            let rhs = site.rule.match_rhs(post, new).ok_or_else(|| {
                invalid(format!("{new:?} is not the replacement of {:?}", site.rule))
            })?;
            lhs.into_iter().zip(rhs).collect()
        } else {
            zip_expr_children(&old_node.kind, &new_node.kind)
                .ok_or_else(|| invalid(format!("{new:?} is not a copy of {old:?}")))?
        };
        for (old_child, new_child) in pairs {
            if old_child >= old {
                return Err(invalid(format!(
                    "{old:?} precedes its operand {old_child:?}"
                )));
            }
            relate(&mut pending, old_child, new_child)?;
        }
    }

    // 5. A site that nothing refers to certifies nothing.
    if let Some(unused) = sites.keys().next() {
        return Err(CertError::VacuousRewrite(format!(
            "no factor or deterministic variable uses the site {unused:?}"
        )));
    }
    Ok(())
}

/// Records that `new` replaces `old`. An expression has one replacement throughout.
fn relate(
    pending: &mut BTreeMap<ExprId, ExprId>,
    old: ExprId,
    new: ExprId,
) -> Result<(), CertError> {
    let known = *pending.entry(old).or_insert(new);
    if known != new {
        return Err(CertError::InvalidFpStabilize(format!(
            "{old:?} is replaced by both {known:?} and {new:?}"
        )));
    }
    Ok(())
}

/// How a certified rewrite is permitted to update `deterministic_vars`.
#[derive(Clone, Copy)]
enum FrameDetVars<'a> {
    /// `post.deterministic_vars` must equal `pre.deterministic_vars` verbatim.
    Unchanged,
    /// `post.deterministic_vars` must equal `pre.deterministic_vars` minus `pruned`
    /// (every entry distinct and present in `pre.deterministic_vars`).
    Pruned(&'a [VarId]),
    /// `deterministic_vars` undergoes a pass-specific transformation verified directly
    /// by the calling verifier (`verify_fp_stabilize`, `verify_non_center`).
    VerifiedByPass,
}

/// Shared frame-preservation invariant enforced by every certificate verifier:
/// - `dims`, `data_vars`, and `user_odes` are preserved verbatim;
/// - `deterministic_vars` satisfies `det_vars`;
/// - `post.exprs` strictly extends `pre.exprs` with bit-identical pre-existing nodes and
///   acyclic topological suffix operands (`ensure_exprs_preserved`).
fn ensure_frame_preserved(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    det_vars: FrameDetVars<'_>,
    make_err: impl Fn(String) -> CertError,
) -> Result<(), CertError> {
    if post.dims != pre.dims {
        return Err(make_err("post.dims altered by rewrite".into()));
    }
    if post.data_vars != pre.data_vars {
        return Err(make_err("post.data_vars altered by rewrite".into()));
    }
    if post.user_odes != pre.user_odes {
        return Err(make_err("post.user_odes altered by rewrite".into()));
    }
    if post.user_algebras != pre.user_algebras {
        return Err(make_err("post.user_algebras altered by rewrite".into()));
    }
    match det_vars {
        FrameDetVars::Unchanged => {
            if post.deterministic_vars != pre.deterministic_vars {
                return Err(make_err(
                    "post.deterministic_vars altered by rewrite".into(),
                ));
            }
        }
        FrameDetVars::Pruned(pruned) => {
            let mut seen = BTreeSet::new();
            for &vid in pruned {
                if !seen.insert(vid) {
                    return Err(make_err("duplicate pruned_det_vars entry".into()));
                }
                if !pre.deterministic_vars.iter().any(|v| v.id == vid) {
                    return Err(make_err(format!(
                        "pruned deterministic var {vid:?} not found in pre.deterministic_vars"
                    )));
                }
            }
            let expected_post_dets: Vec<_> = pre
                .deterministic_vars
                .iter()
                .filter(|v| !seen.contains(&v.id))
                .cloned()
                .collect();
            if post.deterministic_vars != expected_post_dets {
                return Err(make_err(
                    "post.deterministic_vars must equal pre.deterministic_vars minus pruned_det_vars"
                        .into(),
                ));
            }
        }
        FrameDetVars::VerifiedByPass => {}
    }
    ensure_exprs_preserved(pre, post)?;
    Ok(())
}

/// Recursively collects every `VarId` referenced by `expr` in `d`, descending transitively
/// through `deterministic_vars` and `user_odes` (matching `numenomics_passes::logquad::collect_expr_vars`).
fn collect_expr_vars(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<VarId>) {
    let mut visited = BTreeSet::new();
    collect_expr_vars_inner(d, expr, out, &mut visited);
}

fn collect_expr_vars_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    out: &mut Vec<VarId>,
    visited: &mut BTreeSet<VarId>,
) {
    let Some(node) = d.exprs.get(expr) else {
        return;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            out.push(*vid);
            if !visited.insert(*vid) {
                return;
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                collect_expr_vars_inner(d, init, out, visited);
            }
        }
        ExprKind::Atom { .. } => {}
        ExprKind::Map { args, .. } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
        }
        ExprKind::Call { kernel, args } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = d.user_ode(ode_id)
            {
                collect_expr_vars_inner(d, ode.rhs, out, visited);
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = d.user_algebra(alg_id)
            {
                collect_expr_vars_inner(d, alg.residual, out, visited);
            }
        }
        ExprKind::Reduce { arg, .. } => collect_expr_vars_inner(d, *arg, out, visited),
        ExprKind::Gather { source, index, .. } => {
            collect_expr_vars_inner(d, *source, out, visited);
            collect_expr_vars_inner(d, *index, out, visited);
        }
        ExprKind::Contract { inputs, .. } => {
            for &(e, _) in inputs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            for e in exprs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::Scan { init, body, .. } => {
            collect_expr_vars_inner(d, *init, out, visited);
            collect_expr_vars_inner(d, *body, out, visited);
        }
    }
}

/// Validates the shell of a Pass 3/4 marginal factor:
/// - unmodified (`modifier.is_none()`) with empty `plates`;
/// - `FactorKind::Potential` with `role == PotentialRole::Raw`;
/// - exact sorted, deduplicated `scope` matching `expected_scope`.
///
/// Returns the marginal potential's `ExprId` for kernel-call verification.
fn extract_raw_marginal_potential(
    marginal: &Factor,
    mut expected_scope: Vec<VarId>,
    label: &str,
) -> Result<ExprId, CertError> {
    if !marginal.plates.is_empty() || marginal.modifier.is_some() {
        return Err(CertError::InvalidPostFactors(format!(
            "{label} marginal factor must be unmodified with empty plates"
        )));
    }
    let FactorKind::Potential { expr, scope, role } = &marginal.kind else {
        return Err(CertError::InvalidPostFactors(format!(
            "{label} marginal factor must be a Potential"
        )));
    };
    if *role != PotentialRole::Raw {
        return Err(CertError::InvalidPostFactors(format!(
            "{label} marginal factor must have PotentialRole::Raw"
        )));
    }
    expected_scope.sort_unstable();
    expected_scope.dedup();
    if *scope != expected_scope {
        return Err(CertError::InvalidPostFactors(format!(
            "{label} marginal factor scope does not match certified variables"
        )));
    }
    Ok(*expr)
}

/// Checks that `post.exprs` extends `pre.exprs` with bit-identical `Literal::Real` values
/// (rejecting signed-zero `+0.0` vs `-0.0` or NaN-payload tampering) and that every appended
/// suffix node references only strictly preceding operands (no forward refs or unreachable cycles).
fn ensure_exprs_preserved(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
) -> Result<(), CertError> {
    if post.exprs.len() < pre.exprs.len() {
        return Err(CertError::InvalidPostFactors(
            "post.exprs truncated pre.exprs".into(),
        ));
    }
    for (idx, (old, new)) in pre.exprs.nodes().iter().zip(post.exprs.nodes()).enumerate() {
        if !expr_kind_bits_eq(&old.kind, &new.kind) {
            return Err(CertError::InvalidPostFactors(format!(
                "post.exprs altered pre-existing expression ExprId({idx})"
            )));
        }
    }
    for idx in pre.exprs.len()..post.exprs.len() {
        #[allow(clippy::cast_possible_truncation)]
        let node_id = ExprId(idx as u32);
        let Some(node) = post.exprs.get(node_id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "missing post expression {node_id:?}"
            )));
        };
        let mut bad_child = None;
        let _ = map_expr_children(&node.kind, &mut |child| {
            if child >= node_id && bad_child.is_none() {
                bad_child = Some(child);
            }
            child
        });
        if let Some(child) = bad_child {
            return Err(CertError::InvalidPostFactors(format!(
                "post expression {node_id:?} references non-preceding operand {child:?}"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_logquad_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables must equal `pre.state_vars \ {eliminated_var}`.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches `plate g in plate_dim { alpha[g] ~ normal(prior_mean, prior_sd) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.prior_mean, w.prior_sd]
            && is_plate_gather(pre, *value, w.eliminated_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(eliminated_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 4. Observation factor matches `observe y[...] ~ normal(alpha[...], obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    if !pre
        .data_vars
        .iter()
        .any(|v| v.id == w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return Err(CertError::InvalidObsFactor(
            "obs_var must be Real[obs_plate] in data_vars".into(),
        ));
    }
    if let ObsIndexSpec::IndexedMap {
        obs_dim,
        index_map_var,
    } = w.obs_index
        && !pre.data_vars.iter().any(|v| {
            v.id == index_map_var
                && v.ty.dtype == Dtype::Index(w.plate_dim)
                && v.ty.dims == [obs_dim]
        })
    {
        return Err(CertError::InvalidObsFactor(
            "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
        ));
    }
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_plate]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, obs_plate)
            && matches_obs_mean(pre, args[0], w) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal referencing eliminated_var via DirectPlate or IndexedMap"
                    .into(),
            ));
        }
    }

    // 5. Exhaustiveness: eliminated_var may not appear in any other factor, support bound, or scale/mean args.
    if expr_refs_var(pre, w.prior_mean, w.eliminated_var)
        || expr_refs_var(pre, w.prior_sd, w.eliminated_var)
        || expr_refs_var(pre, w.obs_sd, w.eliminated_var)
        || support_bounds_ref_var(pre, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id
            && factor.id != w.obs_factor_id
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 6. Algebraic strict positivity of `prior_sd` and `obs_sd` (`P_post(g) > 0` side-condition).
    if !is_algebraically_positive(pre, w.prior_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_sd));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 6a. `obs_sd` is constant within an observation: a scalar, `se[i]`, or `se[g[i]]` through the
    //     same index map as the mean. Any other indexing would pair `y[i]` with a foreign scale.
    if classify_obs_scale(pre, w.obs_sd, w.plate_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]` over the observation plate, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 6b. Replay flat word-array Tono precision certificate (`1/tau^2 + n_g/sigma^2 > 0`).
    replay_tono_cert(&w.precision_tono_cert, &block_diag_precision_obligation())
        .map_err(|e| CertError::TonoReplayFailed(e.to_string()))?;

    // 7. Post frame & expressions preserve pre, and post factors equal
    //    surviving pre factors plus the certified fresh marginal factor.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidPostFactors,
    )?;
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.prior_sd, &mut expected_scope);
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "centered 1D")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.block_diag_marginal"
                    && args.as_slice() == [w.prior_mean, w.prior_sd, w.obs_sd]
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.block_diag_marginal(prior_mean, prior_sd, obs_sd)`"
                .into(),
        ));
    }
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    // 8. Verify certified centered conditional reconstruction expressions in `post.exprs`.
    verify_centered_1d_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Verifies Pass 4 1D multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
/// block-diagonal elimination (`NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`).
#[allow(clippy::too_many_lines)]
fn verify_logquad_multi_obs_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadMultiObsBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables equal `pre.state_vars \ {eliminated_var}`, and frame fields are unchanged.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidPostFactors,
    )?;

    // 3. Prior factor matches unmodified `plate g in plate_dim { alpha[g] ~ normal(prior_mean, prior_sd) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.prior_mean, w.prior_sd]
            && is_plate_gather(pre, *value, w.eliminated_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(eliminated_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    if expr_refs_var(pre, w.prior_mean, w.eliminated_var)
        || expr_refs_var(pre, w.prior_sd, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if !expr_plate_indices_subset(pre, w.prior_mean, w.plate_dim)
        || !expr_plate_indices_subset(pre, w.prior_sd, w.plate_dim)
    {
        return Err(CertError::InvalidPriorFactor(
            "prior mean/sd references a plate index outside plate_dim".into(),
        ));
    }
    if !is_algebraically_positive(pre, w.prior_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_sd));
    }

    // 4. Verify M >= 1 distinct affine-Gaussian observation factors with optional Stage::Data `| mi(mask)`.
    if w.obs_factors.is_empty() {
        return Err(CertError::InvalidObsFactor(
            "multi-obs elimination requires at least one observation factor".into(),
        ));
    }
    let mut claimed_factor_ids = BTreeSet::new();
    claimed_factor_ids.insert(w.prior_factor_id);
    for obs_w in &w.obs_factors {
        if !claimed_factor_ids.insert(obs_w.factor_id) {
            return Err(CertError::InvalidObsFactor(format!(
                "duplicate or colliding factor id {:?} in obs_factors",
                obs_w.factor_id
            )));
        }
        let obs = find_factor(&pre.factors, obs_w.factor_id)
            .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
        let obs_plate = match obs_w.obs_index {
            ObsIndexSpec::DirectPlate => w.plate_dim,
            ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
        };
        if !pre
            .data_vars
            .iter()
            .any(|v| v.id == obs_w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            return Err(CertError::InvalidObsFactor(
                "obs_var must be Real[obs_plate] in data_vars (not a parameter)".into(),
            ));
        }
        if let ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } = obs_w.obs_index
            && !pre.data_vars.iter().any(|v| {
                v.id == index_map_var
                    && v.ty.dtype == Dtype::Index(w.plate_dim)
                    && v.ty.dims == [obs_dim]
            })
        {
            return Err(CertError::InvalidObsFactor(
                "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
            ));
        }

        // Modifier check: strictly None or single `DistModifier::Mi { is_missing }` with Stage::Data mask.
        match (obs_w.missing_mask, &obs.modifier) {
            (None, None) => {}
            (Some(mask_expr), Some(DistModifier::Mi { is_missing }))
                if *is_missing == mask_expr =>
            {
                if expr_refs_var(pre, mask_expr, w.eliminated_var) {
                    return Err(CertError::LeakedVariableReference(w.eliminated_var));
                }
                if !is_strictly_data_mask(pre, mask_expr, obs_plate) {
                    return Err(CertError::InvalidObsFactor(
                        "missing_mask must be strictly Stage::Data (Bool/Int, no state_vars, no foreign plate indices)"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "observation factor may carry at most a single Stage::Data `| mi(mask)` modifier (no trunc/cens/weight/chain)"
                        .into(),
                ));
            }
        }

        if obs.plates != [obs_plate] {
            return Err(CertError::InvalidObsFactor(
                "observation factor plates must match [obs_plate]".into(),
            ));
        }
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &obs.kind
        else {
            return Err(CertError::InvalidObsFactor(
                "observation factor must be Observed Normal".into(),
            ));
        };
        if args.len() != 2
            || args[1] != obs_w.obs_sd
            || !is_plate_gather(pre, *value, obs_w.obs_var, obs_plate)
        {
            return Err(CertError::InvalidObsFactor(
                "observation factor must target Gather(obs_var, obs_plate, PlateIndex) with certified obs_sd"
                    .into(),
            ));
        }
        if !matches_multi_obs_affine_mean(pre, post, args[0], w, obs_w) {
            return Err(CertError::InvalidObsFactor(
                "observation mean does not match certified affine form `offset ± slope * var[idx]`"
                    .into(),
            ));
        }
        if obs_w
            .offset
            .is_some_and(|e| expr_refs_var(post, e, w.eliminated_var))
            || obs_w
                .slope
                .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
            || expr_refs_var(pre, obs_w.obs_sd, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if obs_w
            .offset
            .is_some_and(|e| !expr_plate_indices_subset(post, e, obs_plate))
            || obs_w
                .slope
                .is_some_and(|e| !expr_plate_indices_subset(pre, e, obs_plate))
            || !expr_plate_indices_subset(pre, obs_w.obs_sd, obs_plate)
        {
            return Err(CertError::InvalidObsFactor(
                "offset/slope/obs_sd references a plate index outside obs_plate".into(),
            ));
        }
        if !is_algebraically_positive(pre, obs_w.obs_sd) {
            return Err(CertError::UnprovedPositiveDefiniteness(obs_w.obs_sd));
        }
    }

    // 6. Exhaustiveness: eliminated_var may not appear in support bounds, deterministics, or any other factor.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &pre.factors {
        if !claimed_factor_ids.contains(&factor.id)
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 7. Post factors equal surviving pre factors plus the certified fresh marginal factor.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !claimed_factor_ids.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.prior_sd, &mut expected_scope);
    for obs_w in &w.obs_factors {
        if let Some(off) = obs_w.offset {
            collect_expr_vars(post, off, &mut expected_scope);
        }
        if let Some(s) = obs_w.slope {
            collect_expr_vars(pre, s, &mut expected_scope);
        }
        collect_expr_vars(pre, obs_w.obs_sd, &mut expected_scope);
        if let Some(mask) = obs_w.missing_mask {
            collect_expr_vars(pre, mask, &mut expected_scope);
        }
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "multi-obs")?;

    verify_multi_obs_marginal_and_reconstruct_exprs(post, marg_expr, w)?;
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    Ok(())
}

fn is_const_bool(d: &Density<Constrained>, expr: ExprId, expected: bool) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(b)),
                dims,
            } if *b == expected && dims.is_empty()
        )
    })
}

#[allow(clippy::too_many_lines)]
fn verify_multi_obs_marginal_and_reconstruct_exprs(
    post: &Density<Constrained>,
    marg_expr: ExprId,
    w: &LogQuadMultiObsBlockDiagWitness,
) -> Result<(), CertError> {
    let check_obs_tuple = |args: &[ExprId], cursor: &mut usize, obs_w: &MultiObsFactorWitness| {
        let idx_var = match obs_w.obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
        };
        let need = 6 + usize::from(idx_var.is_some());
        if *cursor + need > args.len() {
            return false;
        }
        let ok = is_direct_var_ref(post, args[*cursor], obs_w.obs_var)
            && matches_opt_expr_or_const(post, args[*cursor + 1], obs_w.offset, 0.0)
            && matches_opt_expr_or_const(post, args[*cursor + 2], obs_w.slope, 1.0)
            && is_const_bool(post, args[*cursor + 3], obs_w.negate_slope)
            && args[*cursor + 4] == obs_w.obs_sd
            && match obs_w.missing_mask {
                Some(mask) => args[*cursor + 5] == mask,
                None => is_const_bool(post, args[*cursor + 5], false),
            }
            && idx_var.is_none_or(|iv| is_direct_var_ref(post, args[*cursor + 6], iv));
        *cursor += need;
        ok
    };

    let valid_marg = post.exprs.get(marg_expr).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_MARGINAL
            || args.len() < 2
            || args[0] != w.prior_mean
            || args[1] != w.prior_sd
        {
            return false;
        }
        let mut cur = 2;
        for obs_w in &w.obs_factors {
            if !check_obs_tuple(args, &mut cur, obs_w) {
                return false;
            }
        }
        cur == args.len()
    });
    if !valid_marg {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_LOGQUAD_MULTI_OBS_MARGINAL}` with canonical witness args"
        )));
    }

    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_COND_PREC
            || args.is_empty()
            || args[0] != w.prior_sd
        {
            return false;
        }
        let mut cur = 1;
        for obs_w in &w.obs_factors {
            let idx_var = match obs_w.obs_index {
                ObsIndexSpec::DirectPlate => None,
                ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
            };
            let need = 3 + usize::from(idx_var.is_some());
            if cur + need > args.len() {
                return false;
            }
            let ok = matches_opt_expr_or_const(post, args[cur], obs_w.slope, 1.0)
                && args[cur + 1] == obs_w.obs_sd
                && match obs_w.missing_mask {
                    Some(mask) => args[cur + 2] == mask,
                    None => is_const_bool(post, args[cur + 2], false),
                }
                && idx_var.is_none_or(|iv| is_direct_var_ref(post, args[cur + 3], iv));
            if !ok {
                return false;
            }
            cur += need;
        }
        cur == args.len()
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_MULTI_OBS_COND_PREC}` with canonical witness args"
        )));
    }

    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR
            || args.len() < 2
            || args[0] != w.prior_mean
            || args[1] != w.prior_sd
        {
            return false;
        }
        let mut cur = 2;
        for obs_w in &w.obs_factors {
            if !check_obs_tuple(args, &mut cur, obs_w) {
                return false;
            }
        }
        cur == args.len()
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR}` with canonical witness args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

/// Checks that every `Atom::PlateIndex` reachable in `expr` (including through deterministic
/// bindings) is either `allowed_plate` or bound by an enclosing `Reduce`.
fn expr_plate_indices_subset(d: &Density<Constrained>, expr: ExprId, allowed_plate: DimId) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        allowed_plate: DimId,
        bound: &mut Vec<DimId>,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => *p == allowed_plate || bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited_vars.contains(vid) {
                    return true;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_none_or(|init| walk(d, init, allowed_plate, bound, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Atom { .. } => true,
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| walk(d, a, allowed_plate, bound, visited_vars)),
            ExprKind::Call { kernel, args } => {
                args.iter()
                    .all(|&a| walk(d, a, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_none_or(|ode| walk(d, ode.rhs, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_none_or(|alg| walk(d, alg.residual, allowed_plate, bound, visited_vars))
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev_len = bound.len();
                bound.extend_from_slice(dims);
                let ok = walk(d, *arg, allowed_plate, bound, visited_vars);
                bound.truncate(prev_len);
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, allowed_plate, bound, visited_vars)
                    && walk(d, *index, allowed_plate, bound, visited_vars)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .all(|&(e, _)| walk(d, e, allowed_plate, bound, visited_vars)),
            ExprKind::LinOp(linop) => {
                let mut linop_exprs = Vec::new();
                linop.collect_exprs(&mut linop_exprs);
                linop_exprs
                    .into_iter()
                    .all(|e| walk(d, e, allowed_plate, bound, visited_vars))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                let init_ok = walk(d, *init, allowed_plate, bound, visited_vars);
                bound.push(*seq_dim);
                let body_ok = walk(d, *body, allowed_plate, bound, visited_vars);
                bound.pop();
                init_ok && body_ok
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, allowed_plate, &mut bound, &mut visited)
}

/// Checks that `expr` is strictly `Stage::Data` (`Bool`/`Int` typed, referencing no `state_vars`,
/// no opaque calls, and no plate index outside `obs_plate`).
#[allow(clippy::too_many_lines)]
fn is_strictly_data_mask(d: &Density<Constrained>, expr: ExprId, obs_plate: DimId) -> bool {
    fn is_data_only(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: DimId,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => *p == obs_plate,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if d.data_vars
                    .iter()
                    .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    return true;
                }
                if visited_vars.contains(vid) {
                    return false;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .is_some_and(|init| is_data_only(d, init, obs_plate, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && is_data_only(d, *source, obs_plate, visited_vars)
                    && is_data_only(d, *index, obs_plate, visited_vars)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && is_data_only(d, a, obs_plate, visited_vars)),
            _ => false,
        }
    }

    fn is_bool_or_int_dtype(d: &Density<Constrained>, expr: ExprId) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(_) | Literal::Int(_)),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => d
                .data_vars
                .iter()
                .chain(&d.deterministic_vars)
                .find(|v| v.id == *vid)
                .is_some_and(|v| matches!(v.ty.dtype, Dtype::Bool | Dtype::Int)),
            ExprKind::Gather { source, .. } => *source < expr && is_bool_or_int_dtype(d, *source),
            ExprKind::Map {
                op: MapOp::Select,
                args,
            } if args.len() == 3 => {
                args[1] < expr
                    && args[2] < expr
                    && is_bool_or_int_dtype(d, args[1])
                    && is_bool_or_int_dtype(d, args[2])
            }
            ExprKind::Map { op, .. } => matches!(
                op,
                MapOp::Not
                    | MapOp::And
                    | MapOp::Or
                    | MapOp::Eq
                    | MapOp::Ne
                    | MapOp::Lt
                    | MapOp::Le
                    | MapOp::Gt
                    | MapOp::Ge
            ),
            _ => false,
        }
    }

    let mut visited = Vec::new();
    is_data_only(d, expr, obs_plate, &mut visited) && is_bool_or_int_dtype(d, expr)
}

/// Verifies that `mean_expr` in `pre` is algebraically equal to `offset ± slope * var[idx]`
/// as certified by `obs_w`.
#[allow(clippy::too_many_lines)]
fn matches_multi_obs_affine_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadMultiObsBlockDiagWitness,
    obs_w: &MultiObsFactorWitness,
) -> bool {
    fn decompose_pre(
        pre: &Density<Constrained>,
        expr: ExprId,
        target: VarId,
        neg: bool,
        offsets: &mut Vec<(bool, ExprId)>,
        var_terms: &mut Vec<(bool, ExprId)>,
    ) {
        if !expr_refs_var(pre, expr, target) {
            offsets.push((neg, expr));
            return;
        }
        let Some(node) = pre.exprs.get(expr) else {
            var_terms.push((neg, expr));
            return;
        };
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                decompose_pre(pre, args[0], target, neg, offsets, var_terms);
                decompose_pre(pre, args[1], target, neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose_pre(pre, args[0], target, neg, offsets, var_terms);
                decompose_pre(pre, args[1], target, !neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                decompose_pre(pre, args[0], target, !neg, offsets, var_terms);
            }
            _ => var_terms.push((neg, expr)),
        }
    }

    fn decompose_post_offset(
        post: &Density<Constrained>,
        pre_len: usize,
        expr: ExprId,
        neg: bool,
        out: &mut Vec<(bool, ExprId)>,
    ) -> bool {
        if (expr.0 as usize) < pre_len {
            out.push((neg, expr));
            return true;
        }
        let Some(node) = post.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                decompose_post_offset(post, pre_len, args[0], neg, out)
                    && decompose_post_offset(post, pre_len, args[1], neg, out)
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose_post_offset(post, pre_len, args[0], neg, out)
                    && decompose_post_offset(post, pre_len, args[1], !neg, out)
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => decompose_post_offset(post, pre_len, args[0], !neg, out),
            _ => false,
        }
    }

    let mut offsets = Vec::new();
    let mut var_terms = Vec::new();
    decompose_pre(
        pre,
        mean_expr,
        w.eliminated_var,
        false,
        &mut offsets,
        &mut var_terms,
    );
    if var_terms.len() != 1 {
        return false;
    }
    let (var_neg, var_expr) = var_terms[0];

    let slope_ok = match obs_w.slope {
        None => {
            var_neg == obs_w.negate_slope
                && matches_indexed_ref(
                    pre,
                    var_expr,
                    w.eliminated_var,
                    w.plate_dim,
                    &obs_w.obs_index,
                )
        }
        Some(s) => {
            if (s.0 as usize) >= pre.exprs.len() {
                return false;
            }
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = pre.exprs.get(var_expr).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 2 {
                return false;
            }
            let other = if matches_indexed_ref(
                pre,
                args[0],
                w.eliminated_var,
                w.plate_dim,
                &obs_w.obs_index,
            ) {
                args[1]
            } else if matches_indexed_ref(
                pre,
                args[1],
                w.eliminated_var,
                w.plate_dim,
                &obs_w.obs_index,
            ) {
                args[0]
            } else {
                return false;
            };
            if var_neg == obs_w.negate_slope {
                other == s
            } else {
                matches!(
                    pre.exprs.get(other).map(|n| &n.kind),
                    Some(ExprKind::Map {
                        op: MapOp::Neg,
                        args: neg_args,
                    }) if neg_args.as_slice() == [s]
                )
            }
        }
    };
    if !slope_ok {
        return false;
    }

    match (offsets.as_slice(), obs_w.offset) {
        ([], None) => true,
        ([(false, single)], Some(off)) if *single == off => true,
        (_, Some(off)) if !offsets.is_empty() => {
            let mut post_offsets = Vec::new();
            decompose_post_offset(post, pre.exprs.len(), off, false, &mut post_offsets)
                && post_offsets == offsets
        }
        _ => false,
    }
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// centered 1D conditional posterior `P_g = 1/tau^2 + sum_{i: idx[i]=g} obs_sd_i^{-2}`
/// and `b_g = mu/tau^2 + sum_{i: idx[i]=g} y_i / obs_sd_i^2`.
fn verify_centered_1d_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };

    let expected_prec_len = 2 + usize::from(index_map_var.is_some());
    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_COND_PREC
                    && args.len() == expected_prec_len
                    && args[0] == w.prior_sd
                    && args[1] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[2], idx))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_COND_PREC}` with certified [prior_sd, obs_sd, index_map?] args"
        )));
    }

    let expected_lin_len = 4 + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_COND_LINEAR
                    && args.len() == expected_lin_len
                    && is_direct_var_ref(post, args[0], w.obs_var)
                    && args[1] == w.prior_mean
                    && args[2] == w.prior_sd
                    && args[3] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[4], idx))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_COND_LINEAR}` with certified [obs_var, prior_mean, prior_sd, obs_sd, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_logquad_nc_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables must equal `pre.state_vars \ {eliminated_var}`.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches unmodified `plate g in plate_dim { z[g] ~ normal(0, 1) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    if !is_std_normal_prior(pre, prior, w.eliminated_var, w.plate_dim) {
        return Err(CertError::InvalidPriorFactor(
            "must be unmodified Latent Normal(0, 1) over Gather(eliminated_var, plate_dim, PlateIndex)"
                .into(),
        ));
    }

    // 4. Scalar prior location/scale expressions (when present) must be plate-free scalars.
    if let Some(mu) = w.prior_mean
        && !is_scalar_nc_param(pre, mu)
    {
        return Err(CertError::InvalidObsFactor(
            "non-centered prior_mean must be a plate-free scalar constant or parameter".into(),
        ));
    }
    if let Some(tau) = w.prior_sd
        && !is_scalar_nc_param(pre, tau)
    {
        return Err(CertError::InvalidObsFactor(
            "non-centered prior_sd must be a plate-free scalar constant or parameter".into(),
        ));
    }

    // 5. Observation factor matches `observe y[...] ~ normal(mu + tau * z[...], obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    if !pre
        .data_vars
        .iter()
        .any(|v| v.id == w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return Err(CertError::InvalidObsFactor(
            "obs_var must be Real[obs_plate] in data_vars".into(),
        ));
    }
    if let ObsIndexSpec::IndexedMap {
        obs_dim,
        index_map_var,
    } = w.obs_index
        && !pre.data_vars.iter().any(|v| {
            v.id == index_map_var
                && v.ty.dtype == Dtype::Index(w.plate_dim)
                && v.ty.dims == [obs_dim]
        })
    {
        return Err(CertError::InvalidObsFactor(
            "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
        ));
    }
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_plate]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, obs_plate)
            && matches_nc_affine_indexed(
                pre,
                args[0],
                w.eliminated_var,
                w.plate_dim,
                &w.obs_index,
                w.prior_mean,
                w.prior_sd,
            ) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal with non-centered affine mean over eliminated_var"
                    .into(),
            ));
        }
    }

    // 6. Exhaustiveness: eliminated_var (and pruned deterministic vars) may not leak into
    //    prior_mean, prior_sd, obs_sd, support bounds, or any surviving factor.
    let eliminated = [w.eliminated_var];
    if w.prior_mean
        .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        || w.prior_sd
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        || expr_refs_var(pre, w.obs_sd, w.eliminated_var)
        || support_bounds_ref_var(pre, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id && factor.id != w.obs_factor_id {
            if factor_refs_var(pre, factor, w.eliminated_var) {
                return Err(CertError::LeakedVariableReference(w.eliminated_var));
            }
            for &det_id in &w.pruned_det_vars {
                if factor_refs_var(pre, factor, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
        }
    }

    // 7. Strict positivity & indexing of `obs_sd`. (Posterior precision `1 + tau^2 * W >= 1 > 0`
    //    unconditionally for all finite real `tau`, so `prior_sd` requires no positivity guard.)
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }
    if classify_obs_scale(pre, w.obs_sd, w.plate_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]` over the observation plate, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 8. Verify frame preservation, deterministic pruning leak checks, and post factors.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Pruned(&w.pruned_det_vars),
        CertError::InvalidPostFactors,
    )?;
    verify_pruned_det_vars_no_leaks(post, &eliminated, &w.pruned_det_vars)?;
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let mut expected_args = vec![w.obs_sd];
    if let Some(mu) = w.prior_mean {
        collect_expr_vars(pre, mu, &mut expected_scope);
        expected_args.push(mu);
    }
    if let Some(tau) = w.prior_sd {
        collect_expr_vars(pre, tau, &mut expected_scope);
        expected_args.push(tau);
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "non-centered 1D")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.non_centered_block_diag_marginal"
                    && args.as_slice() == expected_args.as_slice()
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.non_centered_block_diag_marginal` with certified args"
                .into(),
        ));
    }
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for &det_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }

    // 9. Verify certified non-centered conditional reconstruction expressions in `post.exprs`.
    verify_nc_1d_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Checks that `expr` in `post` matches `Some(expected)` by `ExprId`, or `None` by constant `default`.
fn matches_opt_expr_or_const(
    post: &Density<Constrained>,
    expr: ExprId,
    expected: Option<ExprId>,
    default_val: f64,
) -> bool {
    match expected {
        Some(exp) => expr == exp,
        None => is_const_num(post, expr, default_val),
    }
}

/// Checks that `expr` in `post` is a direct scalar/vector variable reference `Atom::Ref(var_id)`.
fn is_direct_var_ref(post: &Density<Constrained>, expr: ExprId, var_id: VarId) -> bool {
    post.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Ref(id),
                dims,
            } if *id == var_id && dims.is_empty()
        )
    })
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// non-centered 1D conditional posterior `P_g = 1 + tau^2 * W_g` and
/// `b_g = tau * sum_{i: idx[i]=g} (y_i - mu) / obs_sd_i^2`.
fn verify_nc_1d_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagWitness,
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };

    let expected_prec_len = 2 + usize::from(index_map_var.is_some());
    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_NC_COND_PREC
                    && args.len() == expected_prec_len
                    && matches_opt_expr_or_const(post, args[0], w.prior_sd, 1.0)
                    && args[1] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[2], idx))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_NC_COND_PREC}` with certified [prior_sd, obs_sd, index_map?] args"
        )));
    }

    let expected_lin_len = 4 + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_NC_COND_LINEAR
                    && args.len() == expected_lin_len
                    && is_direct_var_ref(post, args[0], w.obs_var)
                    && matches_opt_expr_or_const(post, args[1], w.prior_mean, 0.0)
                    && matches_opt_expr_or_const(post, args[2], w.prior_sd, 1.0)
                    && args[3] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[4], idx))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_NC_COND_LINEAR}` with certified [obs_var, prior_mean, prior_sd, obs_sd, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, expr, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
    }
    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// non-centered MV conditional posterior `P_g = I_K + L_0^T (X_g^T W_g X_g) L_0` and
/// `b_g = L_0^T X_g^T W_g (y_g - X_g mu)`.
fn verify_nc_mv_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagMvWitness,
    eliminated_vars: &[VarId],
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };
    let k = w.terms.len();
    let expected_prec_len = 1 + 2 * k + usize::from(index_map_var.is_some());
    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_NC_MV_COND_PREC
            || args.len() != expected_prec_len
            || args[0] != w.obs_sd
        {
            return false;
        }
        for (idx, term) in w.terms.iter().enumerate() {
            let base = 1 + 2 * idx;
            if !matches_opt_expr_or_const(post, args[base], term.prior_sd, 1.0) {
                return false;
            }
            let cov_ok = match term.covariate_var {
                Some(cv) => is_direct_var_ref(post, args[base + 1], cv),
                None => is_const_num(post, args[base + 1], 1.0),
            };
            if !cov_ok {
                return false;
            }
        }
        index_map_var.is_none_or(|idx_var| is_direct_var_ref(post, args[1 + 2 * k], idx_var))
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_NC_MV_COND_PREC}` with certified [obs_sd, (prior_sd, cov)*, index_map?] args"
        )));
    }

    let expected_lin_len = 2 + 3 * k + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_NC_MV_COND_LINEAR
            || args.len() != expected_lin_len
            || !is_direct_var_ref(post, args[0], w.obs_var)
            || args[1] != w.obs_sd
        {
            return false;
        }
        for (idx, term) in w.terms.iter().enumerate() {
            let base = 2 + 3 * idx;
            if !matches_opt_expr_or_const(post, args[base], term.prior_mean, 0.0)
                || !matches_opt_expr_or_const(post, args[base + 1], term.prior_sd, 1.0)
            {
                return false;
            }
            let cov_ok = match term.covariate_var {
                Some(cv) => is_direct_var_ref(post, args[base + 2], cv),
                None => is_const_num(post, args[base + 2], 1.0),
            };
            if !cov_ok {
                return false;
            }
        }
        index_map_var.is_none_or(|idx_var| is_direct_var_ref(post, args[2 + 3 * k], idx_var))
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_NC_MV_COND_LINEAR}` with certified [obs_var, obs_sd, (prior_mean, prior_sd, cov)*, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        for &elim_id in eliminated_vars {
            if expr_refs_var(post, expr, elim_id) {
                return Err(CertError::LeakedVariableReference(elim_id));
            }
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, expr, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_logquad_nc_block_diag_mv(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagMvWitness,
) -> Result<(), CertError> {
    if w.terms.len() < 2 {
        return Err(CertError::InvalidBlockDiagMv(
            "non-centered multivariate BlockDiag elimination requires at least 2 coupled terms"
                .into(),
        ));
    }
    if !pre.dims.iter().any(|d| d.id == w.group_dim) {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim not found in pre.dims".into(),
        ));
    }
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.group_dim,
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            if !pre.data_vars.iter().any(|v| {
                v.id == index_map_var
                    && v.ty.dtype == Dtype::Index(w.group_dim)
                    && v.ty.dims == [obs_dim]
            }) {
                return Err(CertError::InvalidBlockDiagMv(
                    "index_map_var must be Index(group_dim)[obs_dim] in data_vars".into(),
                ));
            }
            obs_dim
        }
    };
    if !pre
        .data_vars
        .iter()
        .any(|v| v.id == w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_var must be Real[obs_plate] in data_vars".into(),
        ));
    }

    // 1. Validate distinct eliminated state vars, distinct standard-normal priors, and covariates.
    let mut eliminated_vars = Vec::with_capacity(w.terms.len());
    let mut eliminated_factors = Vec::with_capacity(w.terms.len() + 1);
    for term in &w.terms {
        if eliminated_vars.contains(&term.eliminated_var) {
            return Err(CertError::InvalidBlockDiagMv(
                "duplicate eliminated_var in non-centered mv terms".into(),
            ));
        }
        if eliminated_factors.contains(&term.prior_factor_id)
            || term.prior_factor_id == w.obs_factor_id
        {
            return Err(CertError::InvalidBlockDiagMv(
                "duplicate or colliding prior_factor_id in non-centered mv terms".into(),
            ));
        }
        let elim = pre
            .state_vars
            .iter()
            .find(|v| v.id == term.eliminated_var)
            .ok_or_else(|| {
                CertError::InvalidEliminatedVar(term.eliminated_var, "not in pre.state_vars".into())
            })?;
        if elim.ty.dtype != Dtype::Real
            || elim.ty.support != Support::Real
            || elim.ty.dims != [w.group_dim]
        {
            return Err(CertError::InvalidEliminatedVar(
                term.eliminated_var,
                "must be Real[group_dim] with unconstrained Support::Real".into(),
            ));
        }
        let prior = find_factor(&pre.factors, term.prior_factor_id)
            .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
        if !is_std_normal_prior(pre, prior, term.eliminated_var, w.group_dim) {
            return Err(CertError::InvalidPriorFactor(
                "each non-centered mv term must have unmodified Latent Normal(0, 1) prior".into(),
            ));
        }
        if let Some(mu) = term.prior_mean
            && !is_scalar_nc_param(pre, mu)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "non-centered mv prior_mean must be a plate-free scalar".into(),
            ));
        }
        if let Some(tau) = term.prior_sd
            && !is_scalar_nc_param(pre, tau)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "non-centered mv prior_sd must be a plate-free scalar".into(),
            ));
        }
        if let Some(cov_var) = term.covariate_var
            && !pre
                .data_vars
                .iter()
                .any(|v| v.id == cov_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            return Err(CertError::InvalidBlockDiagMv(
                "covariate_var must be Real[obs_plate] in data_vars".into(),
            ));
        }
        eliminated_vars.push(term.eliminated_var);
        eliminated_factors.push(term.prior_factor_id);
    }
    eliminated_factors.push(w.obs_factor_id);

    // 2. Post state vars must equal pre state vars minus all eliminated vars.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| !eliminated_vars.contains(&v.id))
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Observation factor matches `observe y[...] ~ normal(sum_r cov_r * (mu_r + tau_r * z_r[...]), obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_plate]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, obs_plate) =>
        {
            let mut summands = Vec::new();
            flatten_add_tree(pre, args[0], &mut summands);
            if summands.len() != w.terms.len() {
                return Err(CertError::InvalidObsFactor(
                    "observation mean additive term count does not match witness terms".into(),
                ));
            }
            for (&summand, term) in summands.iter().zip(&w.terms) {
                let matched = match term.covariate_var {
                    None => matches_nc_affine_indexed(
                        pre,
                        summand,
                        term.eliminated_var,
                        w.group_dim,
                        &w.obs_index,
                        term.prior_mean,
                        term.prior_sd,
                    ),
                    Some(cov_var) => matches_nc_weighted_term(
                        pre,
                        summand,
                        cov_var,
                        obs_plate,
                        term.eliminated_var,
                        w.group_dim,
                        &w.obs_index,
                        term.prior_mean,
                        term.prior_sd,
                    ),
                };
                if !matched {
                    return Err(CertError::InvalidObsFactor(
                        "observation mean summand does not match certified non-centered mv term"
                            .into(),
                    ));
                }
            }
        }
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal over y[i] with certified non-centered linear predictor"
                    .into(),
            ));
        }
    }

    // 4. Exhaustiveness: none of the eliminated vars (or pruned det vars) may leak outside certified factors.
    for &elim_id in &eliminated_vars {
        if expr_refs_var(pre, w.obs_sd, elim_id) || support_bounds_ref_var(pre, elim_id) {
            return Err(CertError::LeakedVariableReference(elim_id));
        }
        for term in &w.terms {
            if term
                .prior_mean
                .is_some_and(|e| expr_refs_var(pre, e, elim_id))
                || term
                    .prior_sd
                    .is_some_and(|e| expr_refs_var(pre, e, elim_id))
            {
                return Err(CertError::LeakedVariableReference(elim_id));
            }
        }
    }
    for factor in &pre.factors {
        if !eliminated_factors.contains(&factor.id) {
            for &elim_id in &eliminated_vars {
                if factor_refs_var(pre, factor, elim_id) {
                    return Err(CertError::LeakedVariableReference(elim_id));
                }
            }
            for &det_id in &w.pruned_det_vars {
                if factor_refs_var(pre, factor, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
        }
    }

    // 5. Strict positivity & indexing of `obs_sd`.
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }
    if classify_obs_scale(pre, w.obs_sd, w.group_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]`, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 6. Verify frame preservation, deterministic pruning leak checks, and post factors.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Pruned(&w.pruned_det_vars),
        CertError::InvalidPostFactors,
    )?;
    verify_pruned_det_vars_no_leaks(post, &eliminated_vars, &w.pruned_det_vars)?;
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !eliminated_factors.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-centered mv BlockDiag elimination".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let mut expected_args = vec![w.obs_sd];
    for term in &w.terms {
        if let Some(mu) = term.prior_mean {
            collect_expr_vars(pre, mu, &mut expected_scope);
            expected_args.push(mu);
        }
        if let Some(tau) = term.prior_sd {
            collect_expr_vars(pre, tau, &mut expected_scope);
            expected_args.push(tau);
        }
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "non-centered MV")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.non_centered_block_diag_mv_marginal"
                    && args.as_slice() == expected_args.as_slice()
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.non_centered_block_diag_mv_marginal` with certified args"
                .into(),
        ));
    }
    for &elim_id in &eliminated_vars {
        if factor_refs_var(post, marginal, elim_id) {
            return Err(CertError::LeakedVariableReference(elim_id));
        }
    }
    for &det_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }

    // 7. Verify certified non-centered MV conditional reconstruction expressions in `post.exprs`.
    verify_nc_mv_reconstruct_exprs(post, w, &eliminated_vars)?;

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_non_center(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &NonCenterWitness,
) -> Result<(), CertError> {
    // 1. Centered variable must be an unconstrained real vector over `[plate_dim]`.
    let centered = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.centered_var)
        .ok_or_else(|| {
            CertError::InvalidNonCenter("centered_var not found in pre.state_vars".into())
        })?;
    if centered.ty.dtype != Dtype::Real
        || centered.ty.support != Support::Real
        || centered.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidNonCenter(
            "centered_var must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Non-centered variable ID must be fresh in `pre`.
    let id_exists_in_pre = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.non_centered_var);
    if id_exists_in_pre {
        return Err(CertError::InvalidNonCenter(
            "non_centered_var ID collides with an existing pre variable".into(),
        ));
    }

    // 3. Prior factor in `pre` matches unmodified `theta[g] ~ normal(loc, scale)`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.loc, w.scale]
            && is_plate_gather(pre, *value, w.centered_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(centered_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 4. Acyclicity: `loc`, `scale`, and other variables' support bounds may not depend on `centered_var`.
    if expr_refs_var(pre, w.loc, w.centered_var)
        || expr_refs_var(pre, w.scale, w.centered_var)
        || support_bounds_ref_var(pre, w.centered_var)
    {
        return Err(CertError::LeakedVariableReference(w.centered_var));
    }

    // 5. Algebraic strict positivity of `scale` (`σ > 0` pushforward diffeomorphism).
    if !is_algebraically_positive(pre, w.scale) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.scale));
    }

    // 6. `post` preserves frame (`dims`, `data_vars`, `user_odes`, `exprs`) and `post.state_vars`
    //    equals `pre.state_vars` with `centered_var` replaced by `non_centered_var` (whose name is
    //    also fresh in `pre`).
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::VerifiedByPass,
        CertError::InvalidNonCenter,
    )?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_z = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.centered_var {
            if post_v.id != w.non_centered_var
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.dims != [w.plate_dim]
            {
                return Err(CertError::InvalidNonCenter(
                    "replacement state var must be fresh Real[plate_dim] with Support::Real".into(),
                ));
            }
            if post_v.name.trim().is_empty() {
                return Err(CertError::InvalidNonCenter(
                    "non_centered_var name must be non-empty".into(),
                ));
            }
            let name_exists_in_pre = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .chain(&pre.deterministic_vars)
                .any(|v| v.name == post_v.name);
            if name_exists_in_pre {
                return Err(CertError::InvalidNonCenter(format!(
                    "non_centered_var name `{}` collides with an existing pre variable",
                    post_v.name
                )));
            }
            saw_z = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_z {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 7. `post.deterministic_vars` preserves `pre.deterministic_vars` and appends the exact
    //    plate-free affine pushforward binding `centered_var = lifted(loc) + lifted(scale) * non_centered_var`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(CertError::InvalidNonCenter(
            "post.deterministic_vars must equal pre plus the single affine binding".into(),
        ));
    }
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d != post_d {
            return Err(CertError::InvalidNonCenter(
                "existing deterministic variable altered during non-centering".into(),
            ));
        }
    }
    let binding = post.deterministic_vars.last().ok_or_else(|| {
        CertError::InvalidNonCenter("missing affine deterministic binding".into())
    })?;
    if binding.id != w.centered_var
        || binding.name != centered.name
        || binding.kind != VarKind::Deterministic
        || binding.ty != centered.ty
    {
        return Err(CertError::InvalidNonCenter(
            "affine binding must preserve centered_var name and type as Deterministic over [plate_dim]"
                .into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(CertError::InvalidNonCenter(
            "affine binding missing init expression".into(),
        ));
    };
    let Some((post_loc, post_scale)) =
        extract_affine_non_center(post, init_expr, w.non_centered_var)
    else {
        return Err(CertError::InvalidNonCenter(
            "affine binding init must equal `loc + scale * non_centered_var`".into(),
        ));
    };
    if check_lifted_plate_expr(pre, post, w.loc, post_loc, w.plate_dim).is_none() {
        return Err(CertError::InvalidNonCenter(
            "affine binding location is not a valid plate-free lifting of witness `loc`".into(),
        ));
    }
    if check_lifted_plate_expr(pre, post, w.scale, post_scale, w.plate_dim).is_none() {
        return Err(CertError::InvalidNonCenter(
            "affine binding scale is not a valid plate-free lifting of witness `scale`".into(),
        ));
    }

    // 8. `post.factors` replaces `prior_factor_id` with fresh `z[g] ~ normal(0, 1)` and preserves all others.
    ensure_fresh_factor_id(pre, w.std_prior_factor_id, "std_prior_factor_id")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-centering".into(),
        ));
    }
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id)
        .collect();
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let std_prior = find_factor(&post.factors, w.std_prior_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("std_prior_factor_id not found in post.factors".into())
    })?;
    match &std_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if std_prior.modifier.is_none()
            && std_prior.plates == [w.plate_dim]
            && args.len() == 2
            && is_const_num(post, args[0], 0.0)
            && is_const_num(post, args[1], 1.0)
            && is_plate_gather(post, *value, w.non_centered_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPostFactors(
                "std_prior must be unmodified Latent Normal(0, 1) over non_centered_var".into(),
            ));
        }
    }

    Ok(())
}

/// Returns `true` iff `family` is a supported Pass 3 HMM emission distribution family.
const fn is_supported_hmm_emission_family(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::LogNormal
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::StudentT
            | DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::Bernoulli
            | DistFamily::BernoulliLogit
            | DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::NegBinomial2
            | DistFamily::NegBinomial2Log
            | DistFamily::Categorical
            | DistFamily::CategoricalLogit
    )
}

/// Returns `true` iff `obs_dtype` is valid for observed data under `family`.
const fn hmm_obs_dtype_compatible(family: DistFamily, obs_dtype: Dtype) -> bool {
    match family {
        DistFamily::Normal
        | DistFamily::LogNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::StudentT => matches!(obs_dtype, Dtype::Real),
        DistFamily::Poisson
        | DistFamily::PoissonLog
        | DistFamily::Bernoulli
        | DistFamily::BernoulliLogit
        | DistFamily::Binomial
        | DistFamily::BinomialLogit
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log => matches!(obs_dtype, Dtype::Int | Dtype::Real),
        DistFamily::Categorical | DistFamily::CategoricalLogit => matches!(obs_dtype, Dtype::Int),
        _ => false,
    }
}

/// Returns `true` iff argument `arg_idx` of `family` must be algebraically strictly positive.
const fn hmm_arg_requires_positivity(family: DistFamily, arg_idx: usize) -> bool {
    matches!(
        (family, arg_idx),
        (
            DistFamily::Normal | DistFamily::LogNormal | DistFamily::NegBinomial2Log,
            1
        ) | (DistFamily::Exponential | DistFamily::Poisson, 0)
            | (DistFamily::Gamma | DistFamily::NegBinomial2, 0 | 1)
            | (DistFamily::StudentT, 0 | 2)
    )
}

fn is_finite_numeric_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() && v.is_finite()
        ) || matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(_)),
                dims,
            } if dims.is_empty()
        )
    })
}

#[derive(Debug, Clone, Copy)]
enum ExpectedHmmCallArg {
    VarRef(VarId),
    ExactExpr(ExprId),
}

#[allow(clippy::too_many_lines)]
fn verify_hmm_emission_arg(
    pre: &Density<Constrained>,
    w: &HmmMarginalWitness,
    obs_support: &Support,
    arg_idx: usize,
    arg_expr: ExprId,
    arg_spec: &HmmEmissionArg,
) -> Result<bool, CertError> {
    let is_categorical = matches!(
        w.emission_family,
        DistFamily::Categorical | DistFamily::CategoricalLogit
    );
    let is_binomial_trials = matches!(
        w.emission_family,
        DistFamily::Binomial | DistFamily::BinomialLogit
    ) && arg_idx == 0;

    if let Some(vid) = arg_spec.var()
        && vid == w.discrete_var
    {
        return Err(CertError::LeakedVariableReference(w.discrete_var));
    }

    let depends_on_state = match *arg_spec {
        HmmEmissionArg::Const(eid) => {
            if is_categorical {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical HMM emission parameter cannot be a scalar constant".into(),
                ));
            }
            if eid != arg_expr || !is_finite_numeric_const(pre, arg_expr) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} constant expression mismatch or non-finite"
                )));
            }
            false
        }
        HmmEmissionArg::Scalar { var } => {
            if is_categorical {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical HMM emission parameter cannot be scalar".into(),
                ));
            }
            if !is_var_ref(pre, arg_expr, var) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} does not match scalar ref {var:?}"
                )));
            }
            if is_binomial_trials {
                let data_v = pre.data_vars.iter().find(|v| v.id == var).ok_or_else(|| {
                    CertError::InvalidHmmMarginal(
                        "binomial HMM trial count `n` must be a data variable".into(),
                    )
                })?;
                if !matches!(data_v.ty.stage, Stage::Static | Stage::Data)
                    || !matches!(data_v.ty.dtype, Dtype::Int | Dtype::Real)
                    || !data_v.ty.dims.is_empty()
                {
                    return Err(CertError::InvalidHmmMarginal(
                        "binomial HMM scalar trial count `n` must be Stage::Data scalar Int/Real"
                            .into(),
                    ));
                }
            } else {
                let v = pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .find(|v| v.id == var)
                    .ok_or_else(|| {
                        CertError::InvalidHmmMarginal(format!(
                            "emission arg {arg_idx} scalar var {var:?} not in state/data vars"
                        ))
                    })?;
                if pre.data_vars.iter().any(|dv| dv.id == var)
                    && !matches!(v.ty.stage, Stage::Static | Stage::Data)
                {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} data var {var:?} must be Stage::Data/Static"
                    )));
                }
                if v.ty.dtype != Dtype::Real || !v.ty.dims.is_empty() {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} scalar var {var:?} must be scalar Real"
                    )));
                }
            }
            false
        }
        HmmEmissionArg::PerState { var } => {
            if is_categorical || is_binomial_trials {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} of `{}` cannot be 1D PerState",
                    w.emission_family.as_str()
                )));
            }
            if !is_state_indexed_by_z(pre, arg_expr, var, w) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} must be indexed by discrete_var as var[z[t]]"
                )));
            }
            let v = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .find(|v| v.id == var)
                .ok_or_else(|| {
                    CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} per-state var {var:?} not in state/data vars"
                    ))
                })?;
            if pre.data_vars.iter().any(|dv| dv.id == var)
                && !matches!(v.ty.stage, Stage::Static | Stage::Data)
            {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} data var {var:?} must be Stage::Data/Static"
                )));
            }
            if v.ty.dtype != Dtype::Real || v.ty.dims != [w.state_dim] {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} per-state var {var:?} must be Real[state_dim]"
                )));
            }
            true
        }
        HmmEmissionArg::PerStateVec { var, event_dim } => {
            if !is_categorical || arg_idx != 0 {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "PerStateVec emission arg is only valid for Categorical/CategoricalLogit, not `{}`",
                    w.emission_family.as_str()
                )));
            }
            if !pre.dims.iter().any(|d| d.id == event_dim) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission event_dim not found".into(),
                ));
            }
            if let Support::Finite(fin_dim) = *obs_support
                && fin_dim != event_dim
            {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission event_dim does not match Finite obs_var support".into(),
                ));
            }
            if !is_state_indexed_by_z(pre, arg_expr, var, w) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission arg must be indexed by discrete_var as var[z[t]]".into(),
                ));
            }
            let is_state_var = pre.state_vars.iter().any(|v| v.id == var);
            let v = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .find(|v| v.id == var)
                .ok_or_else(|| {
                    CertError::InvalidHmmMarginal(format!(
                        "categorical emission var {var:?} not in state/data vars"
                    ))
                })?;
            if !is_state_var && !matches!(v.ty.stage, Stage::Static | Stage::Data) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission data var must be Stage::Data/Static".into(),
                ));
            }
            if v.ty.dtype != Dtype::Real || v.ty.dims != [w.state_dim, event_dim] {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission var must be Real[state_dim, event_dim]".into(),
                ));
            }
            if w.emission_family == DistFamily::Categorical
                && is_state_var
                && v.ty.support != Support::Simplex(event_dim)
            {
                return Err(CertError::InvalidHmmMarginal(
                    "latent Categorical HMM emission probs must have Support::Simplex(event_dim)"
                        .into(),
                ));
            }
            true
        }
        HmmEmissionArg::PerTimeData { var } => {
            if !is_binomial_trials {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "PerTimeData emission arg is only valid for Binomial/BinomialLogit trials, not `{}` arg {arg_idx}",
                    w.emission_family.as_str()
                )));
            }
            if !is_plate_gather(pre, arg_expr, var, w.time_dim) {
                return Err(CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be indexed as n[t]".into(),
                ));
            }
            let data_v = pre.data_vars.iter().find(|v| v.id == var).ok_or_else(|| {
                CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be in data_vars".into(),
                )
            })?;
            if !matches!(data_v.ty.stage, Stage::Static | Stage::Data)
                || !matches!(data_v.ty.dtype, Dtype::Int | Dtype::Real)
                || data_v.ty.dims != [w.time_dim]
            {
                return Err(CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be Stage::Data Int/Real[time_dim]"
                        .into(),
                ));
            }
            false
        }
    };

    if hmm_arg_requires_positivity(w.emission_family, arg_idx)
        && !is_algebraically_positive(pre, arg_expr)
    {
        return Err(CertError::UnprovedPositiveDefiniteness(arg_expr));
    }

    Ok(depends_on_state)
}

#[allow(clippy::too_many_lines)]
fn verify_hmm_marginal(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HmmMarginalWitness,
) -> Result<(), CertError> {
    // 1. `time_dim` must be an ordered Seq dimension and `state_dim` must exist.
    let time_dim_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.time_dim)
        .ok_or_else(|| CertError::InvalidHmmMarginal("time_dim not found".into()))?;
    if time_dim_decl.kind != DimKind::Seq {
        return Err(CertError::InvalidHmmMarginal(
            "time_dim must have DimKind::Seq".into(),
        ));
    }
    if !pre.dims.iter().any(|d| d.id == w.state_dim) {
        return Err(CertError::InvalidHmmMarginal("state_dim not found".into()));
    }

    // 2. `discrete_var` must be a 1D Finite(state_dim) latent variable over [time_dim].
    let z_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.discrete_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.discrete_var, "not in pre.state_vars".into())
        })?;
    if z_decl.ty.dtype != Dtype::Int
        || z_decl.ty.support != Support::Finite(w.state_dim)
        || z_decl.ty.dims != [w.time_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.discrete_var,
            "must be Int[time_dim] with Support::Finite(state_dim)".into(),
        ));
    }

    // 3. `post.state_vars` must equal `pre.state_vars \ {discrete_var}` and frame must be preserved.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.discrete_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidHmmMarginal,
    )?;

    // 4. Verify `init_probs_var`, `trans_var`, `emission_family`, and `obs_var`.
    if !is_supported_hmm_emission_family(w.emission_family) {
        return Err(CertError::InvalidHmmMarginal(format!(
            "unsupported HMM emission family `{}`",
            w.emission_family.as_str()
        )));
    }
    if w.emission_args.len() != w.emission_family.arity() {
        return Err(CertError::InvalidHmmMarginal(format!(
            "HMM emission `{}` expects {} arg(s), witness supplied {}",
            w.emission_family.as_str(),
            w.emission_family.arity(),
            w.emission_args.len()
        )));
    }

    let init_v = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.init_probs_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("init_probs_var not in state_vars".into()))?;
    if init_v.ty.dtype != Dtype::Real
        || init_v.ty.support != Support::Simplex(w.state_dim)
        || init_v.ty.dims != [w.state_dim]
    {
        return Err(CertError::InvalidHmmMarginal(
            "init_probs_var must be Real[state_dim] with Support::Simplex(state_dim)".into(),
        ));
    }
    let trans_v = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.trans_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("trans_var not in state_vars".into()))?;
    if trans_v.ty.dtype != Dtype::Real
        || trans_v.ty.support != Support::Simplex(w.state_dim)
        || trans_v.ty.dims != [w.state_dim, w.state_dim]
    {
        return Err(CertError::InvalidHmmMarginal(
            "trans_var must be Real[state_dim, state_dim] with Support::Simplex(state_dim)".into(),
        ));
    }
    let obs_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("obs_var not found in data_vars".into()))?;
    if !matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
        || obs_decl.ty.dims != [w.time_dim]
        || !hmm_obs_dtype_compatible(w.emission_family, obs_decl.ty.dtype)
    {
        return Err(CertError::InvalidHmmMarginal(format!(
            "obs_var must be Stage::Data over [time_dim] with dtype compatible with `{}`",
            w.emission_family.as_str()
        )));
    }

    // 5. Verify transition factor: unmodified Latent Categorical over [time_dim].
    let trans_factor = find_factor(&pre.factors, w.transition_factor)
        .ok_or_else(|| CertError::InvalidHmmMarginal("transition_factor not found".into()))?;
    match &trans_factor.kind {
        FactorKind::Dist {
            family: DistFamily::Categorical,
            value,
            args,
            role: FactorRole::Latent,
        } if trans_factor.modifier.is_none()
            && trans_factor.plates == [w.time_dim]
            && args.len() == 1
            && is_plate_gather(pre, *value, w.discrete_var, w.time_dim)
            && matches_hmm_select(pre, args[0], w) => {}
        _ => {
            return Err(CertError::InvalidHmmMarginal(
                "transition_factor must be unmodified Latent Categorical over select(t == 0, pi, trans[z[t - 1]])"
                    .into(),
            ));
        }
    }

    // 6. Verify emission factor: Observed supported family over [time_dim] with optional Stage::Data `| mi(mask)`.
    let emit_factor = find_factor(&pre.factors, w.emission_factor)
        .ok_or_else(|| CertError::InvalidHmmMarginal("emission_factor not found".into()))?;
    if emit_factor.plates != [w.time_dim] {
        return Err(CertError::InvalidHmmMarginal(
            "emission_factor must be plated strictly over [time_dim]".into(),
        ));
    }
    match (w.missing_mask, &emit_factor.modifier) {
        (None, None) => {}
        (Some(mask_expr), Some(DistModifier::Mi { is_missing })) if *is_missing == mask_expr => {
            if expr_refs_var(pre, mask_expr, w.discrete_var) {
                return Err(CertError::LeakedVariableReference(w.discrete_var));
            }
            if !is_strictly_data_mask(pre, mask_expr, w.time_dim)
                || !dynamic_expr_is_scalar_in_plate(pre, mask_expr, Some(w.time_dim), 0)
            {
                return Err(CertError::InvalidHmmMarginal(
                    "HMM missing_mask must be a scalar Stage::Data Bool/Int expression (no state_vars, no foreign plate indices)"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidHmmMarginal(
                "emission_factor may carry at most a single Stage::Data `| mi(mask)` modifier matching witness.missing_mask"
                    .into(),
            ));
        }
    }
    match &emit_factor.kind {
        FactorKind::Dist {
            family,
            value,
            args,
            role: FactorRole::Observed,
        } if *family == w.emission_family
            && args.len() == w.emission_args.len()
            && is_plate_gather(pre, *value, w.obs_var, w.time_dim) =>
        {
            let mut has_state_dep = false;
            for (arg_idx, (&arg_expr, arg_spec)) in args.iter().zip(&w.emission_args).enumerate() {
                if verify_hmm_emission_arg(
                    pre,
                    w,
                    &obs_decl.ty.support,
                    arg_idx,
                    arg_expr,
                    arg_spec,
                )? {
                    has_state_dep = true;
                }
            }
            if !has_state_dep {
                return Err(CertError::InvalidHmmMarginal(
                    "emission_factor must depend on discrete_var via at least one per-state argument"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidHmmMarginal(format!(
                "emission_factor must be Observed `{}` over [time_dim] on obs_var[t] with matching args",
                w.emission_family.as_str()
            )));
        }
    }

    // 7. Exhaustiveness: discrete_var must not leak into support bounds, deterministics,
    //    other pre factors, or any post factor.
    if support_bounds_ref_var(pre, w.discrete_var) {
        return Err(CertError::LeakedVariableReference(w.discrete_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.discrete_var))
        {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }
    for factor in &pre.factors {
        if factor.id != w.transition_factor
            && factor.id != w.emission_factor
            && factor_refs_var(pre, factor, w.discrete_var)
        {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }
    for factor in &post.factors {
        if factor_refs_var(post, factor, w.discrete_var) {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }

    // 8. Post factors must equal surviving pre factors plus the certified fresh marginal factor.
    ensure_fresh_factor_id(pre, w.marginal_factor, "marginal_factor")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.transition_factor && f.id != w.emission_factor)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for HMM marginalization".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.init_probs_var, w.trans_var];
    let mut expected_call_args = vec![
        ExpectedHmmCallArg::VarRef(w.init_probs_var),
        ExpectedHmmCallArg::VarRef(w.trans_var),
    ];
    for arg_spec in &w.emission_args {
        match *arg_spec {
            HmmEmissionArg::Const(eid) => {
                expected_call_args.push(ExpectedHmmCallArg::ExactExpr(eid));
            }
            HmmEmissionArg::Scalar { var }
            | HmmEmissionArg::PerState { var }
            | HmmEmissionArg::PerStateVec { var, .. }
            | HmmEmissionArg::PerTimeData { var } => {
                expected_scope.push(var);
                expected_call_args.push(ExpectedHmmCallArg::VarRef(var));
            }
        }
    }
    expected_scope.push(w.obs_var);
    expected_call_args.push(ExpectedHmmCallArg::VarRef(w.obs_var));
    if let Some(mask) = w.missing_mask {
        collect_expr_vars(pre, mask, &mut expected_scope);
        expected_call_args.push(ExpectedHmmCallArg::ExactExpr(mask));
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "HMM")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == RULE_HMM_MARGINAL
                    && args.len() == expected_call_args.len()
                    && args
                        .iter()
                        .zip(&expected_call_args)
                        .all(|(&arg, &exp)| match exp {
                            ExpectedHmmCallArg::VarRef(vid) => is_direct_var_ref(post, arg, vid),
                            ExpectedHmmCallArg::ExactExpr(eid) => arg == eid,
                        })
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(format!(
            "HMM marginal potential must call `{RULE_HMM_MARGINAL}` with certified [init_probs, trans, emission_args..., obs_var, missing_mask?] args"
        )));
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_logquad_block_diag_mv(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<(), CertError> {
    // 1. Validate dimensions and eliminated 2D unconstrained Real[group_dim, feature_dim] variable.
    if w.group_dim == w.feature_dim
        || !pre.dims.iter().any(|d| d.id == w.group_dim)
        || !pre.dims.iter().any(|d| d.id == w.feature_dim)
    {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim and feature_dim must exist and be distinct".into(),
        ));
    }
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.group_dim, w.feature_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[group_dim, feature_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state vars must equal pre state vars minus eliminated_var.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Validate prior parameters (mu, tau?, l_omega?) and observation scale (sigma).
    let obs_dim = verify_mv_vars(pre, w)?;

    // 4. Verify unmodified Latent MvNormalChol prior over [group_dim].
    let prior = find_factor(&pre.factors, w.prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior_factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::MvNormalChol,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.group_dim]
            && args.len() == 2
            && is_plate_gather(pre, *value, w.eliminated_var, w.group_dim)
            && is_var_ref(pre, args[0], w.prior_mu_var)
            && matches_mv_chol_scale(pre, args[1], w) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent MvNormalChol over beta[g] with mu and certified Cholesky scale"
                    .into(),
            ));
        }
    }

    // 5. Verify unmodified Observed Normal over [obs_dim] with dot(X[i], beta[group[i]]).
    let obs = find_factor(&pre.factors, w.obs_factor)
        .ok_or_else(|| CertError::InvalidObsFactor("obs_factor not found".into()))?;
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_dim]
            && args.len() == 2
            && is_plate_gather(pre, *value, w.obs_y_var, obs_dim)
            && matches_mv_dot_mean(pre, args[0], w, obs_dim)
            && is_var_ref(pre, args[1], w.obs_sigma_var) =>
        {
            if !is_algebraically_positive(pre, args[1]) {
                return Err(CertError::UnprovedPositiveDefiniteness(args[1]));
            }
        }
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal over y[i] with dot(X[i], beta[group[i]]) and positive sigma"
                    .into(),
            ));
        }
    }

    // 6. Exhaustiveness: eliminated_var must not leak into any other pre/post factor or support bound.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor
            && factor.id != w.obs_factor
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &post.factors {
        if factor_refs_var(post, factor, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 7. Post frame & expressions preserve pre, and post factors must equal surviving
    //    pre factors plus the certified fresh unmodified Potential marginal.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidBlockDiagMv,
    )?;
    ensure_fresh_factor_id(pre, w.marginal_factor, "marginal_factor")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor && f.id != w.obs_factor)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for multivariate BlockDiag elimination".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor not found in post.factors".into())
    })?;
    let mut expected_marg_vars = vec![w.prior_mu_var, w.obs_sigma_var];
    if let Some(tau_id) = w.prior_tau_var {
        expected_marg_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_marg_vars.push(chol_id);
    }
    let marg_expr = extract_raw_marginal_potential(
        marginal,
        expected_marg_vars.clone(),
        "multivariate BlockDiag",
    )?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == RULE_LOGQUAD_BLOCK_DIAG_MV
                    && args.len() == expected_marg_vars.len()
                    && args
                        .iter()
                        .zip(&expected_marg_vars)
                        .all(|(&arg, &vid)| is_direct_var_ref(post, arg, vid))
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(format!(
            "multivariate BlockDiag marginal potential must call `{RULE_LOGQUAD_BLOCK_DIAG_MV}` with certified [prior_mu, obs_sigma, prior_tau?, prior_chol_corr?] args"
        )));
    }

    // 8. Verify certified centered MV conditional reconstruction expressions in `post.exprs`.
    verify_centered_mv_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// centered MV conditional posterior `P_g = Sigma_0^{-1} + (X_g^T X_g) / sigma^2` and
/// `b_g = Sigma_0^{-1} mu + (X_g^T y_g) / sigma^2`.
fn verify_centered_mv_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<(), CertError> {
    let mut expected_prec_vars = vec![w.obs_sigma_var, w.design_var, w.group_map_var];
    if let Some(tau_id) = w.prior_tau_var {
        expected_prec_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_prec_vars.push(chol_id);
    }

    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_MV_COND_PREC
                    && args.len() == expected_prec_vars.len()
                    && args
                        .iter()
                        .zip(&expected_prec_vars)
                        .all(|(&arg, &var_id)| is_direct_var_ref(post, arg, var_id))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_MV_COND_PREC}` with certified [obs_sigma, design, group_map, prior_tau?, prior_chol_corr?] args"
        )));
    }

    let mut expected_lin_vars = vec![
        w.obs_y_var,
        w.obs_sigma_var,
        w.design_var,
        w.group_map_var,
        w.prior_mu_var,
    ];
    if let Some(tau_id) = w.prior_tau_var {
        expected_lin_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_lin_vars.push(chol_id);
    }

    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_MV_COND_LINEAR
                    && args.len() == expected_lin_vars.len()
                    && args
                        .iter()
                        .zip(&expected_lin_vars)
                        .all(|(&arg, &var_id)| is_direct_var_ref(post, arg, var_id))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_MV_COND_LINEAR}` with certified [obs_y, obs_sigma, design, group_map, prior_mu, prior_tau?, prior_chol_corr?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

fn verify_mv_vars(
    pre: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<DimId, CertError> {
    if w.prior_tau_var.is_none() && w.prior_chol_corr_var.is_none() {
        return Err(CertError::InvalidBlockDiagMv(
            "at least one of prior_tau_var or prior_chol_corr_var must be present".into(),
        ));
    }
    let mu_decl = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .find(|v| v.id == w.prior_mu_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_mu_var not found".into()))?;
    if mu_decl.ty.dtype != Dtype::Real || mu_decl.ty.dims != [w.feature_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "prior_mu_var must be Real[feature_dim]".into(),
        ));
    }
    if let Some(tau_id) = w.prior_tau_var {
        let tau_decl = pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .find(|v| v.id == tau_id)
            .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_tau_var not found".into()))?;
        if tau_decl.ty.dtype != Dtype::Real
            || tau_decl.ty.dims != [w.feature_dim]
            || !var_has_nonneg_lower_support(pre, tau_id)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "prior_tau_var must be strictly positive Real[feature_dim]".into(),
            ));
        }
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        let chol_decl = pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .find(|v| v.id == chol_id)
            .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_chol_corr_var not found".into()))?;
        let valid_support = chol_decl.ty.support == Support::CholCorr(w.feature_dim)
            || chol_decl.ty.support == Support::CholCov(w.feature_dim, w.feature_dim)
            || chol_decl.ty.support == Support::Spd(w.feature_dim);
        if chol_decl.ty.dtype != Dtype::Real
            || chol_decl.ty.dims != [w.feature_dim, w.feature_dim]
            || !valid_support
        {
            return Err(CertError::InvalidBlockDiagMv(
                "prior_chol_corr_var must be CholCorr/Spd[feature_dim, feature_dim]".into(),
            ));
        }
    }
    let sigma_decl = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .find(|v| v.id == w.obs_sigma_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("obs_sigma_var not found".into()))?;
    if sigma_decl.ty.dtype != Dtype::Real
        || !sigma_decl.ty.dims.is_empty()
        || !var_has_nonneg_lower_support(pre, w.obs_sigma_var)
    {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_sigma_var must be strictly positive scalar Real".into(),
        ));
    }
    let design_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.design_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("design_var not in data_vars".into()))?;
    if design_decl.ty.dtype != Dtype::Real
        || design_decl.ty.dims.len() != 2
        || design_decl.ty.dims[1] != w.feature_dim
    {
        return Err(CertError::InvalidBlockDiagMv(
            "design_var must be Real[obs_dim, feature_dim]".into(),
        ));
    }
    let obs_dim = design_decl.ty.dims[0];
    let group_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.group_map_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("group_map_var not in data_vars".into()))?;
    if group_decl.ty.dtype != Dtype::Index(w.group_dim) || group_decl.ty.dims != [obs_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "group_map_var must be Index(group_dim)[obs_dim]".into(),
        ));
    }
    let y_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_y_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("obs_y_var not in data_vars".into()))?;
    if y_decl.ty.dtype != Dtype::Real || y_decl.ty.dims != [obs_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_y_var must be Real[obs_dim]".into(),
        ));
    }
    Ok(obs_dim)
}

fn unwrap_deterministic(d: &Density<Constrained>, mut expr: ExprId) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) {
            break;
        }
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            break;
        };
        visited.push(*vid);
        expr = init;
    }
    expr
}

fn is_diag_of_var(d: &Density<Constrained>, expr: ExprId, dim: DimId, var: VarId) -> bool {
    let expr = unwrap_deterministic(d, expr);
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::LinOp(LinOp::Diag {
            dim: op_dim,
            diag,
        })) if *op_dim == dim && is_var_ref(d, *diag, var)
    )
}

fn matches_mv_chol_scale(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
) -> bool {
    let expr = unwrap_deterministic(d, expr);
    match (w.prior_tau_var, w.prior_chol_corr_var) {
        (Some(tau_id), Some(chol_id)) => match d.exprs.get(expr).map(|n| &n.kind) {
            Some(ExprKind::Contract { inputs, output }) => {
                inputs.len() == 2
                    && output.as_slice() == [0, 2]
                    && inputs[0].1.as_slice() == [0, 1]
                    && inputs[1].1.as_slice() == [1, 2]
                    && is_diag_of_var(d, inputs[0].0, w.feature_dim, tau_id)
                    && is_var_ref(d, unwrap_deterministic(d, inputs[1].0), chol_id)
            }
            Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) => {
                args.len() == 2
                    && is_var_ref(d, unwrap_deterministic(d, args[0]), tau_id)
                    && is_var_ref(d, unwrap_deterministic(d, args[1]), chol_id)
            }
            _ => false,
        },
        (None, Some(chol_id)) => is_var_ref(d, expr, chol_id),
        (Some(tau_id), None) => is_diag_of_var(d, expr, w.feature_dim, tau_id),
        (None, None) => false,
    }
}

fn is_indexed_beta_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
    obs_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *dim == w.group_dim
        && is_var_ref(d, *source, w.eliminated_var)
        && is_plate_gather(d, *index, w.group_map_var, obs_dim)
}

fn matches_mv_dot_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
    obs_dim: DimId,
) -> bool {
    let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if inputs.len() != 2 || !output.is_empty() || inputs[0].1.len() != 1 || inputs[1].1.len() != 1 {
        return false;
    }
    if inputs[0].1[0] != inputs[1].1[0] {
        return false;
    }
    let a = inputs[0].0;
    let b = inputs[1].0;
    (is_plate_gather(d, a, w.design_var, obs_dim) && is_indexed_beta_gather(d, b, w, obs_dim))
        || (is_plate_gather(d, b, w.design_var, obs_dim)
            && is_indexed_beta_gather(d, a, w, obs_dim))
}

fn is_var_ref(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == target
    )
}

fn support_bounds_ref_var(d: &Density<Constrained>, target: VarId) -> bool {
    d.state_vars
        .iter()
        .chain(&d.deterministic_vars)
        .filter(|v| v.id != target)
        .any(|v| {
            v.ty.support
                .bound_exprs()
                .into_iter()
                .any(|e| expr_refs_var(d, e, target))
        })
}

fn is_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Eq,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && ((is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
            || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim)))
}

fn is_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0),
        MapOp::Lt => is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim),
        MapOp::Ne => {
            (is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
                || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn is_int_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) if *v == target
    )
}

fn is_time_minus_one(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2 && is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 1)
}

fn is_trans_prev_gather(d: &Density<Constrained>, expr: ExprId, w: &HmmMarginalWitness) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != w.state_dim || !is_var_ref(d, *source, w.trans_var) {
        return false;
    }
    let Some(ExprKind::Gather {
        source: z_src,
        dim: z_dim,
        axis: 0,
        index: z_idx,
    }) = d.exprs.get(*index).map(|n| &n.kind)
    else {
        return false;
    };
    *z_dim == w.time_dim
        && is_var_ref(d, *z_src, w.discrete_var)
        && is_time_minus_one(d, *z_idx, w.time_dim)
}

fn matches_hmm_select(d: &Density<Constrained>, expr: ExprId, w: &HmmMarginalWitness) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 3 {
        return false;
    }
    let (cond, then_e, else_e) = (args[0], args[1], args[2]);
    (is_time_eq_zero(d, cond, w.time_dim)
        && is_var_ref(d, then_e, w.init_probs_var)
        && is_trans_prev_gather(d, else_e, w))
        || (is_time_gt_zero(d, cond, w.time_dim)
            && is_trans_prev_gather(d, then_e, w)
            && is_var_ref(d, else_e, w.init_probs_var))
}

fn is_state_indexed_by_z(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    w: &HmmMarginalWitness,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *dim == w.state_dim
        && is_var_ref(d, *source, var)
        && is_plate_gather(d, *index, w.discrete_var, w.time_dim)
}

fn extract_affine_non_center(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
) -> Option<(ExprId, ExprId)> {
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args: mul_args,
    } = &d.exprs.get(args[1])?.kind
    else {
        return None;
    };
    if mul_args.len() != 2 {
        return None;
    }
    matches!(
        d.exprs.get(mul_args[1]).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == z_var
    )
    .then_some((args[0], mul_args[0]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiftedKind {
    Scalar,
    Vector,
}

/// Verifies that `lifted` in `post.exprs` is a sound, plate-free lifting of `raw` in `pre.exprs`
/// over `plate_dim`: either `raw` has no `PlateIndex` and `lifted == raw`, or `lifted` is a
/// plate-free 1D expression over `[plate_dim]` whose entry `g` equals `raw | PlateIndex(plate_dim)=g`.
fn check_lifted_plate_expr(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    raw: ExprId,
    lifted: ExprId,
    plate_dim: DimId,
) -> Option<LiftedKind> {
    if !expr_has_plate_index(pre, raw) {
        return (raw == lifted).then_some(LiftedKind::Scalar);
    }
    match &pre.exprs.get(raw)?.kind {
        ExprKind::Gather {
            source: raw_src,
            dim: raw_dim,
            axis: 0,
            index: raw_idx,
        } => {
            if *raw_src >= raw || *raw_idx >= raw {
                return None;
            }
            if expr_has_plate_index(pre, *raw_src) || expr_1d_dim(pre, *raw_src) != Some(*raw_dim) {
                return None;
            }
            if matches!(
                pre.exprs.get(*raw_idx).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(p),
                    ..
                }) if *p == plate_dim
            ) {
                return (*raw_dim == plate_dim && lifted == *raw_src).then_some(LiftedKind::Vector);
            }
            let ExprKind::Gather {
                source: lift_src,
                dim: lift_dim,
                axis: 0,
                index: lift_idx,
            } = &post.exprs.get(lifted)?.kind
            else {
                return None;
            };
            if *lift_src != *raw_src || *lift_dim != *raw_dim {
                return None;
            }
            (check_lifted_plate_expr(pre, post, *raw_idx, *lift_idx, plate_dim)
                == Some(LiftedKind::Vector))
            .then_some(LiftedKind::Vector)
        }
        ExprKind::Map {
            op: raw_op,
            args: raw_args,
        } if is_liftable_map_op(*raw_op) => {
            let ExprKind::Map {
                op: lift_op,
                args: lift_args,
            } = &post.exprs.get(lifted)?.kind
            else {
                return None;
            };
            if *lift_op != *raw_op || raw_args.len() != lift_args.len() {
                return None;
            }
            let mut any_vec = false;
            for (&ra, &la) in raw_args.iter().zip(lift_args) {
                if ra >= raw {
                    return None;
                }
                match check_lifted_plate_expr(pre, post, ra, la, plate_dim)? {
                    LiftedKind::Scalar => {}
                    LiftedKind::Vector => any_vec = true,
                }
            }
            any_vec.then_some(LiftedKind::Vector)
        }
        _ => None,
    }
}

fn expr_has_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(_),
            ..
        } => true,
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args.iter().any(|&a| a < expr && expr_has_plate_index(d, a)),
        ExprKind::Call { kernel, args } => {
            args.iter().any(|&a| a < expr && expr_has_plate_index(d, a))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| ode.rhs < expr && expr_has_plate_index(d, ode.rhs))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| alg.residual < expr && expr_has_plate_index(d, alg.residual))
        }
        ExprKind::Reduce { arg, .. } => *arg < expr && expr_has_plate_index(d, *arg),
        ExprKind::Gather { source, index, .. } => {
            (*source < expr && expr_has_plate_index(d, *source))
                || (*index < expr && expr_has_plate_index(d, *index))
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| e < expr && expr_has_plate_index(d, e)),
        ExprKind::Scan { init, body, .. } => {
            (*init < expr && expr_has_plate_index(d, *init))
                || (*body < expr && expr_has_plate_index(d, *body))
        }
        ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            exprs
                .iter()
                .any(|&e| e < expr && expr_has_plate_index(d, e))
        }
    }
}

fn expr_1d_dim(d: &Density<Constrained>, expr: ExprId) -> Option<DimId> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .and_then(|v| (v.ty.dims.len() == 1).then_some(v.ty.dims[0])),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => (dims.len() == 1).then_some(dims[0]),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => (*source < expr && *index < expr && expr_1d_dim(d, *source) == Some(*dim))
            .then(|| expr_1d_dim(d, *index))?,
        ExprKind::Map { op, args } if is_liftable_map_op(*op) => {
            let mut common: Option<DimId> = None;
            for &a in args {
                if a >= expr {
                    return None;
                }
                if expr_is_scalar(d, a) {
                    continue;
                }
                let dim = expr_1d_dim(d, a)?;
                if let Some(prev) = common {
                    if prev != dim {
                        return None;
                    }
                } else {
                    common = Some(dim);
                }
            }
            common
        }
        _ => None,
    }
}

fn expr_is_scalar(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            ..
        } => true,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .chain(&d.deterministic_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| v.ty.dims.is_empty()),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => dims.is_empty(),
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => {
            *source < expr
                && *index < expr
                && expr_1d_dim(d, *source) == Some(*dim)
                && expr_is_scalar(d, *index)
        }
        ExprKind::Map { op, args } if is_liftable_map_op(*op) => {
            args.iter().all(|&a| a < expr && expr_is_scalar(d, a))
        }
        _ => false,
    }
}

const fn is_liftable_map_op(op: MapOp) -> bool {
    matches!(
        op,
        MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Log1pExp
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Expm1
            | MapOp::Lgamma
            | MapOp::NormalCdf
            | MapOp::PhiApprox
            | MapOp::CloglogInv
            | MapOp::Add
            | MapOp::Sub
            | MapOp::Mul
            | MapOp::Div
            | MapOp::Pow
            | MapOp::LogAddExp
            | MapOp::LogDiffExp
    )
}

#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
fn is_const_num(d: &Density<Constrained>, expr: ExprId, target: f64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => (*v as f64) == target,
        _ => false,
    }
}

fn find_factor(factors: &[Factor], id: numenomics_model::FactorId) -> Option<&Factor> {
    factors.iter().find(|f| f.id == id)
}

fn ensure_fresh_factor_id(
    pre: &Density<Constrained>,
    new_factor_id: numenomics_model::FactorId,
    label: &str,
) -> Result<(), CertError> {
    if pre.factors.iter().any(|f| f.id == new_factor_id) {
        return Err(CertError::InvalidPostFactors(format!(
            "{label} {new_factor_id:?} collides with an existing pre factor"
        )));
    }
    Ok(())
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = node.kind
    else {
        return false;
    };
    gdim == dim
        && matches!(
            d.exprs.get(source).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                ..
            }) if *v == var
        )
        && matches!(
            d.exprs.get(index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim
        )
}

fn matches_obs_mean(
    d: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadBlockDiagWitness,
) -> bool {
    matches_indexed_ref(d, mean_expr, w.eliminated_var, w.plate_dim, &w.obs_index)
}

fn matches_indexed_ref(
    d: &Density<Constrained>,
    expr: ExprId,
    target_var: VarId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> bool {
    match *obs_index {
        ObsIndexSpec::DirectPlate => is_plate_gather(d, expr, target_var, plate_dim),
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            let Some(node) = d.exprs.get(expr) else {
                return false;
            };
            let ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } = node.kind
            else {
                return false;
            };
            dim == plate_dim
                && is_var_ref(d, source, target_var)
                && is_plate_gather(d, index, index_map_var, obs_dim)
        }
    }
}

fn is_std_normal_prior(
    d: &Density<Constrained>,
    factor: &Factor,
    var: VarId,
    plate_dim: DimId,
) -> bool {
    matches!(
        &factor.kind,
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if factor.modifier.is_none()
            && factor.plates == [plate_dim]
            && args.len() == 2
            && is_plate_gather(d, *value, var, plate_dim)
            && is_exact_zero_lit(d, args[0])
            && is_exact_one_lit(d, args[1])
    )
}

fn is_exact_zero_lit(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 0,
        _ => false,
    }
}

fn is_exact_one_lit(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => (*v - 1.0).abs() == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 1,
        _ => false,
    }
}

fn is_scalar_nc_param(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(_)),
            ..
        }) => true,
        Some(ExprKind::Map {
            op: MapOp::Neg,
            args,
        }) if args.len() == 1 => is_scalar_nc_param(d, args[0]),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .any(|v| v.id == *vid && v.ty.dtype == Dtype::Real && v.ty.dims.is_empty()),
        _ => false,
    }
}

fn matches_affine_form(
    d: &Density<Constrained>,
    expr: ExprId,
    is_z: &impl Fn(ExprId) -> bool,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    let is_scaled_z = |e: ExprId, tau: ExprId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) if args.len() == 2
                && ((args[0] == tau && is_z(args[1])) || (args[1] == tau && is_z(args[0])))
        )
    };
    match (prior_mean, prior_sd) {
        (None, None) => is_z(expr),
        (None, Some(tau)) => is_scaled_z(expr, tau),
        (Some(mu), None) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Add,
                args,
            }) if args.len() == 2
                && ((args[0] == mu && is_z(args[1])) || (args[1] == mu && is_z(args[0])))
        ),
        (Some(mu), Some(tau)) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Add,
                args,
            }) if args.len() == 2
                && ((args[0] == mu && is_scaled_z(args[1], tau))
                    || (args[1] == mu && is_scaled_z(args[0], tau)))
        ),
    }
}

fn matches_nc_affine_indexed(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    // Form A: direct indexed affine expression `mu + tau * z[idx]` inside observation mean.
    if matches_affine_form(
        d,
        expr,
        &|e| matches_indexed_ref(d, e, z_var, plate_dim, obs_index),
        prior_mean,
        prior_sd,
    ) {
        return true;
    }
    // Form B: gathered deterministic variable `det[idx]` whose init is `mu + tau * z`.
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != plate_dim {
        return false;
    }
    let Some(ExprKind::Atom {
        atom: Atom::Ref(det_vid),
        ..
    }) = d.exprs.get(*source).map(|n| &n.kind)
    else {
        return false;
    };
    if !matches_indexed_ref(d, expr, *det_vid, plate_dim, obs_index) {
        return false;
    }
    let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *det_vid) else {
        return false;
    };
    if det.ty.dtype != Dtype::Real || det.ty.dims != [plate_dim] {
        return false;
    }
    let Some(mut cur_expr) = det.init else {
        return false;
    };
    let mut visited = vec![*det_vid];
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(alias_vid),
        ..
    }) = d.exprs.get(cur_expr).map(|n| &n.kind)
    {
        if *alias_vid == z_var || visited.contains(alias_vid) {
            break;
        }
        let Some(next_init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *alias_vid && v.ty.dims == [plate_dim])
            .and_then(|v| v.init)
        else {
            break;
        };
        visited.push(*alias_vid);
        cur_expr = next_init;
    }
    matches_affine_form(
        d,
        cur_expr,
        &|e| is_var_ref(d, e, z_var),
        prior_mean,
        prior_sd,
    )
}

#[allow(clippy::too_many_arguments)]
fn matches_nc_weighted_term(
    d: &Density<Constrained>,
    expr: ExprId,
    cov_var: VarId,
    obs_plate: DimId,
    z_var: VarId,
    group_dim: DimId,
    obs_index: &ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    (is_plate_gather(d, args[0], cov_var, obs_plate)
        && matches_nc_affine_indexed(
            d, args[1], z_var, group_dim, obs_index, prior_mean, prior_sd,
        ))
        || (is_plate_gather(d, args[1], cov_var, obs_plate)
            && matches_nc_affine_indexed(
                d, args[0], z_var, group_dim, obs_index, prior_mean, prior_sd,
            ))
}

fn flatten_add_tree(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprKind::Map {
        op: MapOp::Add,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && args.len() == 2
    {
        flatten_add_tree(d, args[0], out);
        flatten_add_tree(d, args[1], out);
        return;
    }
    out.push(expr);
}

fn verify_pruned_det_vars_no_leaks(
    post: &Density<Constrained>,
    eliminated_vars: &[VarId],
    pruned_det_vars: &[VarId],
) -> Result<(), CertError> {
    for &dead_id in eliminated_vars.iter().chain(pruned_det_vars.iter()) {
        if support_bounds_ref_var(post, dead_id) {
            return Err(CertError::LeakedVariableReference(dead_id));
        }
        for dv in &post.deterministic_vars {
            if dv
                .init
                .is_some_and(|init| expr_refs_var(post, init, dead_id))
            {
                return Err(CertError::LeakedVariableReference(dead_id));
            }
        }
        for factor in &post.factors {
            if factor_refs_var(post, factor, dead_id) {
                return Err(CertError::LeakedVariableReference(dead_id));
            }
        }
    }
    Ok(())
}

/// How a certified observation scale `obs_sd` maps an observation to its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObsScaleSpec {
    /// One scalar constant, latent parameter, or data value shared by all observations.
    Scalar,
    /// Data vector over the observation plate: `se[i]`.
    PerObservation(VarId),
    /// Data vector over the eliminated plate, gathered like the mean: `se[g[i]]`
    /// (or `se[g]` when the two plates coincide, reported as [`Self::PerObservation`]).
    PerGroup(VarId),
}

/// Classifies the indexing of `obs_sd` in an observation whose mean is `alpha[...]` under
/// `obs_index`. Returns `None` for every form the elimination theorem does not cover.
///
/// The checker and the data binder share this function, so the scale that a certificate
/// approves is the scale that the evaluator reads.
#[must_use]
pub fn classify_obs_scale(
    d: &Density<Constrained>,
    obs_sd: ExprId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> Option<ObsScaleSpec> {
    let (source, dim, index) = match &d.exprs.get(obs_sd)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            ..
        } => return Some(ObsScaleSpec::Scalar),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            return d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .any(|v| v.id == *vid && v.ty.dims.is_empty())
                .then_some(ObsScaleSpec::Scalar);
        }
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => (*source, *dim, *index),
        _ => return None,
    };
    let ExprKind::Atom {
        atom: Atom::Ref(scale_var),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    if !d
        .data_vars
        .iter()
        .any(|v| v.id == scale_var && v.ty.dims == [dim])
    {
        return None;
    }
    let obs_dim = match *obs_index {
        ObsIndexSpec::DirectPlate => plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    if dim == obs_dim && is_plate_index(d, index, obs_dim) {
        return Some(ObsScaleSpec::PerObservation(scale_var));
    }
    match *obs_index {
        ObsIndexSpec::IndexedMap { index_map_var, .. }
            if dim == plate_dim && is_plate_gather(d, index, index_map_var, obs_dim) =>
        {
            Some(ObsScaleSpec::PerGroup(scale_var))
        }
        _ => None,
    }
}

fn is_algebraically_positive(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => var_has_nonneg_lower_support(d, *vid),
        ExprKind::Gather { source, .. } => is_algebraically_positive(d, *source),
        _ => false,
    }
}

fn var_has_nonneg_lower_support(d: &Density<Constrained>, vid: VarId) -> bool {
    let var = d
        .state_vars
        .iter()
        .chain(&d.data_vars)
        .chain(&d.deterministic_vars)
        .find(|v| v.id == vid);
    let Some(v) = var else {
        return false;
    };
    match v.ty.support {
        Support::Lower(lo) | Support::Interval(lo, _) => match d.exprs.get(lo).map(|n| &n.kind) {
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(c)),
                ..
            }) => *c >= 0.0 && c.is_finite(),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Int(c)),
                ..
            }) => *c >= 0,
            _ => false,
        },
        _ => false,
    }
}

fn factor_refs_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
    if factor.modifier.as_ref().is_some_and(|modifier| {
        modifier
            .exprs()
            .into_iter()
            .any(|e| expr_refs_var(d, e, target))
    }) {
        return true;
    }
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_refs_var(d, *value, target) || args.iter().any(|&a| expr_refs_var(d, a, target))
        }
        FactorKind::LogQuad {
            block,
            precision,
            linear,
            constant,
        } => {
            let mut linop_exprs = Vec::new();
            precision.collect_exprs(&mut linop_exprs);
            block.contains(&target)
                || expr_refs_var(d, *linear, target)
                || expr_refs_var(d, *constant, target)
                || linop_exprs.iter().any(|&e| expr_refs_var(d, e, target))
        }
        FactorKind::Table {
            finite_vars,
            logits,
        } => finite_vars.contains(&target) || expr_refs_var(d, *logits, target),
        FactorKind::Potential { expr, scope, role } => {
            scope.contains(&target)
                || expr_refs_var(d, *expr, target)
                || matches!(
                    role,
                    numenomics_model::PotentialRole::FlatPrior { target: v }
                        | numenomics_model::PotentialRole::Prior { target: v, .. }
                        if *v == target
                )
                || matches!(
                    role,
                    numenomics_model::PotentialRole::Observed {
                        is_missing,
                        value,
                    } if is_missing.is_some_and(|miss| expr_refs_var(d, miss, target))
                        || value.is_some_and(|val| expr_refs_var(d, val, target))
                )
        }
    }
}

fn expr_refs_var(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    let mut visited = Vec::new();
    expr_refs_var_inner(d, expr, target, &mut visited)
}

fn expr_refs_var_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    target: VarId,
    visited: &mut Vec<VarId>,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if *vid == target {
                return true;
            }
            if visited.contains(vid) {
                return false;
            }
            visited.push(*vid);
            d.deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
                .is_some_and(|init| expr_refs_var_inner(d, init, target, visited))
        }
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_refs_var_inner(d, a, target, visited)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_refs_var_inner(d, a, target, visited))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_refs_var_inner(d, ode.rhs, target, visited))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_refs_var_inner(d, alg.residual, target, visited))
        }
        ExprKind::Reduce { arg, .. } => expr_refs_var_inner(d, *arg, target, visited),
        ExprKind::Gather { source, index, .. } => {
            expr_refs_var_inner(d, *source, target, visited)
                || expr_refs_var_inner(d, *index, target, visited)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_refs_var_inner(d, e, target, visited)),
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            exprs
                .iter()
                .any(|&e| expr_refs_var_inner(d, e, target, visited))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_refs_var_inner(d, *init, target, visited)
                || expr_refs_var_inner(d, *body, target, visited)
        }
    }
}

/// Verifies Pass 4 certified dense RBF GP elimination (`NumenomicsPPL.denseGp_sound`).
///
/// Strictly enforces Astra+Opus's 5-point Lean 4 contract (`pudding#149`):
/// 1. Strictly positive, scalar, `Stage::Data` jitter strictly outside amplitude (`K = α² R_ℓ + j I`),
///    independent of `θ` (rejects zero jitter, parameter-stage jitter, vector jitter, and `α²(R_ℓ + j I)`).
/// 2. Certified Lean subset: RBF kernel, `Stage::Data` `X` (`Real[N]` or `Real[N, D]`) and `y` (`Real[N]`),
///    1 observation per latent row (`H = I`, no offsets/scales/modifiers), and scalar observation noise `σ > 0`.
/// 3. Exhaustiveness across all surviving pre factors, deterministics, and support bounds.
/// 4. Tono Farkas positivity replay (`jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`).
/// 5. Canonical post-density marginal (`KERNEL_DENSE_GP_MARGINAL`) and non-deduplicating Matheron
///    reconstruction (`KERNEL_DENSE_GP_MATHERON`) keeping `jitter_expr` and `obs_sd` strictly separate
///    (never folding jitter into observation noise).
#[allow(clippy::too_many_lines)]
fn verify_dense_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &DenseGpWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidDenseGp(msg);

    // 1. Latent dim exists and eliminated_var is unconstrained Real[latent_dim] in state_vars.
    if !pre.dims.iter().any(|d| d.id == w.latent_dim) {
        return Err(invalid(format!("unknown latent_dim {:?}", w.latent_dim)));
    }
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.kind != VarKind::Param
        || elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims.as_slice() != [w.latent_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Param Real[latent_dim] with Support::Real".into(),
        ));
    }

    // 2. Frame (`dims`, `data_vars`, `deterministic_vars`, `user_odes`, `exprs`) preserved;
    //    `post.state_vars == pre \ {eliminated_var}`.
    ensure_frame_preserved(pre, post, FrameDetVars::Unchanged, invalid)?;
    let expected_surviving: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_surviving {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches unmodified unplated `f ~ mv_normal(prior_mean, prior_covariance)`.
    if w.prior_factor_id == w.obs_factor_id {
        return Err(invalid(
            "prior_factor_id and obs_factor_id must be distinct".into(),
        ));
    }
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("dense GP prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates.is_empty()
            && args.as_slice() == [w.prior_mean, w.prior_covariance]
            && is_direct_var_ref(pre, *value, w.eliminated_var) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "dense GP prior must be unmodified unplated Latent MvNormal(prior_mean, prior_covariance) on eliminated_var"
                    .into(),
            ));
        }
    }

    // 4. Prior mean m(theta) is free of eliminated_var, plate-free, and scalar or [latent_dim].
    if expr_refs_var(pre, w.prior_mean, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if expr_has_free_plate_index(pre, w.prior_mean) {
        return Err(invalid(
            "prior_mean must not contain free plate indices".into(),
        ));
    }
    let Some(mean_dims) = dense_gp_expr_dims(pre, w.prior_mean) else {
        return Err(invalid("could not determine shape of prior_mean".into()));
    };
    if !mean_dims.is_empty() && mean_dims.as_slice() != [w.latent_dim] {
        return Err(invalid(format!(
            "prior_mean shape {mean_dims:?} must be scalar [] or [{:?}]",
            w.latent_dim
        )));
    }

    // 5. Contract Points 1 & 2: covariance K resolves strictly to top-level
    //    `LinOp::Sum([LinOp::Kernel(Rbf, X, [alpha, ell]), LinOp::Diag(j, N)])`
    //    (in either order, NEVER inside `LinOp::Scale`!).
    let cov_resolved = resolve_det_expr_acyclic(pre, w.prior_covariance)
        .ok_or_else(|| invalid("cyclic or dangling prior_covariance reference".into()))?;
    let Some(ExprKind::LinOp(LinOp::Sum(terms))) = pre.exprs.get(cov_resolved).map(|n| &n.kind)
    else {
        return Err(invalid(
            "prior_covariance must resolve to top-level LinOp::Sum([Kernel(Rbf), Diag(jitter)]) outside amplitude"
                .into(),
        ));
    };
    if terms.len() != 2 {
        return Err(invalid(format!(
            "prior_covariance LinOp::Sum must have exactly 2 terms (RBF kernel + scalar jitter diag), found {}",
            terms.len()
        )));
    }
    let matched_pair = match (&terms[0], &terms[1]) {
        (
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
            LinOp::Diag { dim: d_dim, diag },
        )
        | (
            LinOp::Diag { dim: d_dim, diag },
            LinOp::Kernel {
                dim: k_dim,
                kernel: GpKernel::Rbf,
                inputs,
                params,
            },
        ) => {
            *k_dim == w.latent_dim
                && *d_dim == w.latent_dim
                && *inputs == w.inputs_expr
                && params.as_slice() == [w.amplitude_expr, w.lengthscale_expr]
                && *diag == w.jitter_expr
        }
        _ => false,
    };
    if !matched_pair {
        return Err(invalid(
            "prior_covariance must be exact top-level `rbf(X, alpha, ell) + diag(j, N)` matching witness fields"
                .into(),
        ));
    }

    // 5a. Inputs X: strictly Stage::Data Real[N] or Real[N, D].
    if !is_data_stage_gp_inputs(pre, w.inputs_expr, w.latent_dim) {
        return Err(invalid(
            "inputs_expr must be Stage::Data Real[latent_dim] or Real[latent_dim, D] independent of state_vars"
                .into(),
        ));
    }

    // 5b. Jitter j: strictly positive, finite, scalar, Stage::Data (independent of theta).
    if !is_strictly_positive_scalar_data_expr(pre, w.jitter_expr) {
        return Err(invalid(
            "jitter_expr must be strictly positive, finite, scalar, Stage::Data (independent of parameters)"
                .into(),
        ));
    }

    // 5c. Amplitude alpha and length-scale ell: scalar, plate-free, free of eliminated_var, positive.
    for &(label, expr) in &[
        ("amplitude_expr", w.amplitude_expr),
        ("lengthscale_expr", w.lengthscale_expr),
    ] {
        if expr_refs_var(pre, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if expr_has_free_plate_index(pre, expr) {
            return Err(invalid(format!(
                "{label} must not contain free plate indices"
            )));
        }
        if dense_gp_expr_dims(pre, expr).as_deref() != Some(&[]) {
            return Err(invalid(format!("{label} must be scalar")));
        }
        if !is_algebraically_positive(pre, expr) {
            return Err(CertError::UnprovedPositiveDefiniteness(expr));
        }
    }

    // 6. Observation factor: unmodified 1-to-1 `plate i in N { observe y[i] ~ normal(f[i], sigma) }`
    //    with Stage::Data `y: Real[N]` and scalar positive `sigma`.
    let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
        CertError::InvalidObsFactor("dense GP observation factor not found".into())
    })?;
    if !pre.data_vars.iter().any(|v| {
        v.id == w.obs_var
            && v.ty.dtype == Dtype::Real
            && v.ty.dims.as_slice() == [w.latent_dim]
            && matches!(v.ty.stage, Stage::Static | Stage::Data)
    }) {
        return Err(CertError::InvalidObsFactor(
            "obs_var must be Stage::Data Real[latent_dim] in data_vars".into(),
        ));
    }
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates.as_slice() == [w.latent_dim]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, w.latent_dim)
            && is_plate_gather(pre, args[0], w.eliminated_var, w.latent_dim) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "dense GP observation must be unmodified 1-to-1 Observed Normal `y[i] ~ normal(f[i], sigma)` over [latent_dim]"
                    .into(),
            ));
        }
    }
    if expr_refs_var(pre, w.obs_sd, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if expr_has_free_plate_index(pre, w.obs_sd)
        || dense_gp_expr_dims(pre, w.obs_sd).as_deref() != Some(&[])
    {
        return Err(invalid(
            "obs_sd must be a scalar independent of latent_dim (heteroscedastic noise is outside DenseGp Lean subset)"
                .into(),
        ));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 7. Exhaustiveness: eliminated_var may not appear in any other factor, deterministic var, or support bound.
    if support_bounds_ref_var(pre, w.eliminated_var)
        || pre.deterministic_vars.iter().any(|dv| {
            dv.init
                .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        })
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id
            && factor.id != w.obs_factor_id
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 8. Replay flat word-array Tono positivity certificate (`jitter > 0, ell > 0, sigma > 0`).
    replay_tono_cert(&w.positivity_tono_cert, &dense_gp_positivity_obligation())
        .map_err(|e| CertError::TonoReplayFailed(e.to_string()))?;

    // 9. Post density replaces {prior, obs} with fresh marginal_factor_id.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for dense GP".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.inputs_expr, &mut expected_scope);
    collect_expr_vars(pre, w.amplitude_expr, &mut expected_scope);
    collect_expr_vars(pre, w.lengthscale_expr, &mut expected_scope);
    collect_expr_vars(pre, w.jitter_expr, &mut expected_scope);
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    expected_scope.push(w.obs_var);
    expected_scope.retain(|&v| v != w.eliminated_var);
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "dense GP")?;

    // 10. Contract Point 4: Both marginal and Matheron reconstruction calls MUST keep
    //     `jitter_expr` and `obs_sd` strictly separate and identical to witness fields!
    let check_dense_gp_call = |expr_id: ExprId, expected_kernel: &str| {
        post.exprs.get(expr_id).is_some_and(|node| {
            matches!(
                &node.kind,
                ExprKind::Call { kernel, args }
                    if kernel.0 == expected_kernel
                        && args.len() == 7
                        && args[0] == w.prior_mean
                        && args[1] == w.inputs_expr
                        && args[2] == w.amplitude_expr
                        && args[3] == w.lengthscale_expr
                        && args[4] == w.jitter_expr
                        && is_direct_var_ref(post, args[5], w.obs_var)
                        && args[6] == w.obs_sd
            )
        })
    };
    if !check_dense_gp_call(marg_expr, KERNEL_DENSE_GP_MARGINAL) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_DENSE_GP_MARGINAL}` with canonical un-folded witness args"
        )));
    }
    if !check_dense_gp_call(w.reconstruct_matheron, KERNEL_DENSE_GP_MATHERON) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_matheron must call `{KERNEL_DENSE_GP_MATHERON}` with canonical un-folded witness args"
        )));
    }
    if factor_refs_var(post, marginal, w.eliminated_var)
        || expr_refs_var(post, w.reconstruct_matheron, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    Ok(())
}

/// Fail-closed replay verifier for `Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv`
/// (`scaledDesign_precision`, `groupedDesign_precision`, `TakahashiSelectedInverse`).
#[allow(clippy::too_many_lines)]
fn verify_dynamic_block(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &DynamicBlockWitness,
) -> Result<(), CertError> {
    let invalid = CertError::InvalidDynamicBlock;

    if w.eliminated_vars.is_empty() {
        return Err(invalid(
            "dynamic block requires at least one eliminated variable".into(),
        ));
    }
    if w.obs_factors.is_empty() {
        return Err(invalid(
            "dynamic block requires at least one observation factor".into(),
        ));
    }
    ensure_frame_preserved(pre, post, FrameDetVars::Pruned(&w.pruned_det_vars), invalid)?;

    // 1. Validate distinct eliminated state variables and their Gaussian priors.
    let mut elim_var_ids = Vec::with_capacity(w.eliminated_vars.len());
    let mut elim_var_set = BTreeSet::new();
    let mut elim_factor_set = BTreeSet::new();

    for ev in &w.eliminated_vars {
        if !elim_var_set.insert(ev.var_id) {
            return Err(invalid(
                "duplicate eliminated var in DynamicBlockWitness".into(),
            ));
        }
        if !elim_factor_set.insert(ev.prior_factor_id) {
            return Err(invalid(
                "duplicate prior_factor_id in DynamicBlockWitness".into(),
            ));
        }
        if let Some(mp) = &ev.markov_prior {
            if let Some(init_fid) = mp.init_factor_id
                && !elim_factor_set.insert(init_fid)
            {
                return Err(invalid(
                    "duplicate init_factor_id in DynamicBlockWitness".into(),
                ));
            }
            if let Some(flat_fid) = mp.flat_prior_factor_id
                && !elim_factor_set.insert(flat_fid)
            {
                return Err(invalid(
                    "duplicate flat_prior_factor_id in DynamicBlockWitness".into(),
                ));
            }
        }
        let var = pre
            .state_vars
            .iter()
            .find(|v| v.id == ev.var_id)
            .ok_or_else(|| {
                CertError::InvalidEliminatedVar(ev.var_id, "not found in pre.state_vars".into())
            })?;
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real {
            return Err(CertError::InvalidEliminatedVar(
                ev.var_id,
                "must have Dtype::Real and unconstrained Support::Real".into(),
            ));
        }
        match ev.plate_dim {
            None => {
                if !var.ty.dims.is_empty() {
                    return Err(CertError::InvalidEliminatedVar(
                        ev.var_id,
                        "scalar dynamic block var must have empty dims".into(),
                    ));
                }
            }
            Some(dim) => {
                if var.ty.dims.as_slice() != [dim] {
                    return Err(CertError::InvalidEliminatedVar(
                        ev.var_id,
                        "1D dynamic block var dims do not match witness plate_dim".into(),
                    ));
                }
                if !pre.dims.iter().any(|d| d.id == dim) {
                    return Err(invalid("plate_dim not found in pre.dims".into()));
                }
            }
        }
        elim_var_ids.push(ev.var_id);
    }

    // Validate pruned_det_vars: distinct, all present in `pre.deterministic_vars`, all have init.
    let mut pruned_det_set = BTreeSet::new();
    for &dv_id in &w.pruned_det_vars {
        if !pruned_det_set.insert(dv_id) {
            return Err(invalid(
                "duplicate pruned_det_var in DynamicBlockWitness".into(),
            ));
        }
        let Some(dv) = pre.deterministic_vars.iter().find(|v| v.id == dv_id) else {
            return Err(invalid(format!(
                "pruned_det_var {dv_id:?} not found in pre.deterministic_vars"
            )));
        };
        if dv.init.is_none() {
            return Err(invalid(format!(
                "pruned_det_var {dv_id:?} has no initializer"
            )));
        }
    }

    // Check each prior factor: either
    // - unmodified Latent Normal(x, prior_mean, prior_sd) on var's plate (independent or Markov),
    //   OR
    // - unmodified Raw Potential on a `DimKind::Seq` plate encoding a first-order linear-Gaussian
    //   Markov chain via `normal_lpdf` (`select(t == 0, normal_lpdf(...), normal_lpdf(...))`,
    //   direct `normal_lpdf`, or split `init_factor_id` + `select(t > 0, normal_lpdf(...), 0.0)`).
    for ev in &w.eliminated_vars {
        let prior = find_factor(&pre.factors, ev.prior_factor_id).ok_or_else(|| {
            CertError::InvalidPriorFactor("dynamic block prior factor not found".into())
        })?;
        let expected_plates: Vec<DimId> = ev.plate_dim.into_iter().collect();
        if expr_refs_any_var(pre, ev.prior_sd, &elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !is_strictly_positive_dynamic(pre, ev.prior_sd, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(ev.prior_sd));
        }
        match &prior.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if prior.modifier.is_none()
                && prior.plates == expected_plates
                && args.len() == 2
                && args[0] == ev.prior_mean
                && args[1] == ev.prior_sd
                && match ev.plate_dim {
                    None => is_direct_var_ref(pre, *value, ev.var_id),
                    Some(dim) => is_plate_gather(pre, *value, ev.var_id, dim),
                } =>
            {
                match &ev.markov_prior {
                    None => {
                        if expr_refs_any_var(pre, ev.prior_mean, &elim_var_ids) {
                            return Err(CertError::LeakedVariableReference(ev.var_id));
                        }
                        if ev.is_non_centered
                            && (!is_const_real_val(pre, ev.prior_mean, 0.0)
                                || !is_const_real_val(pre, ev.prior_sd, 1.0))
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "is_non_centered=true requires normal(0, 1) prior".into(),
                            ));
                        }
                    }
                    Some(mp) => {
                        if ev.is_non_centered {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior cannot have is_non_centered=true".into(),
                            ));
                        }
                        if mp.init_sd.is_some()
                            || mp.init_factor_id.is_some()
                            || mp.flat_prior_factor_id.is_some()
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "Dist(Normal) markov_prior must not set init_sd, init_factor_id, or flat_prior_factor_id"
                                    .into(),
                            ));
                        }
                        let Some(time_dim) = ev.plate_dim else {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior requires a 1D Seq plate_dim".into(),
                            ));
                        };
                        if !pre
                            .dims
                            .iter()
                            .any(|d| d.id == time_dim && d.kind == DimKind::Seq)
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior plate_dim must have DimKind::Seq".into(),
                            ));
                        }
                        verify_dynamic_markov_prior_mean(
                            pre,
                            post,
                            ev,
                            mp,
                            time_dim,
                            &elim_var_ids,
                            &pruned_det_set,
                        )?;
                    }
                }
            }
            FactorKind::Potential {
                expr,
                role: PotentialRole::Raw,
                ..
            } if prior.modifier.is_none()
                && prior.plates == expected_plates
                && *expr == ev.prior_mean =>
            {
                let Some(mp) = &ev.markov_prior else {
                    return Err(CertError::InvalidPriorFactor(
                        "Potential prior factor requires markov_prior witness".into(),
                    ));
                };
                if ev.is_non_centered {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior cannot have is_non_centered=true".into(),
                    ));
                }
                let Some(time_dim) = ev.plate_dim else {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior requires a 1D Seq plate_dim".into(),
                    ));
                };
                if !pre
                    .dims
                    .iter()
                    .any(|d| d.id == time_dim && d.kind == DimKind::Seq)
                {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior plate_dim must have DimKind::Seq".into(),
                    ));
                }
                if !dynamic_expr_is_scalar_in_plate(pre, ev.prior_sd, Some(time_dim), 0) {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior prior_sd must be scalar in time_dim".into(),
                    ));
                }
                if let Some(sd0) = mp.init_sd {
                    if expr_refs_any_var(pre, sd0, &elim_var_ids) {
                        return Err(CertError::LeakedVariableReference(ev.var_id));
                    }
                    if !is_strictly_positive_dynamic(pre, sd0, 0) {
                        return Err(CertError::UnprovedPositiveDefiniteness(sd0));
                    }
                    if !dynamic_expr_is_scalar_in_plate(pre, sd0, Some(time_dim), 0) {
                        return Err(CertError::InvalidPriorFactor(
                            "markov_prior init_sd must be scalar in time_dim".into(),
                        ));
                    }
                }
                if let Some(flat_fid) = mp.flat_prior_factor_id {
                    let flat_f = find_factor(&pre.factors, flat_fid).ok_or_else(|| {
                        CertError::InvalidPriorFactor(
                            "markov_prior flat_prior_factor_id not found".into(),
                        )
                    })?;
                    let ok = flat_f.modifier.is_none()
                        && matches!(
                            &flat_f.kind,
                            FactorKind::Potential {
                                expr: fexpr,
                                role: PotentialRole::FlatPrior { target },
                                ..
                            } if *target == ev.var_id && is_const_real_val(pre, *fexpr, 0.0)
                        );
                    if !ok {
                        return Err(CertError::InvalidPriorFactor(
                            "markov_prior flat_prior_factor_id must be a zero-valued FlatPrior for var_id"
                                .into(),
                        ));
                    }
                }
                verify_dynamic_markov_potential_prior(
                    pre,
                    post,
                    ev,
                    mp,
                    *expr,
                    time_dim,
                    &elim_var_ids,
                    &pruned_det_set,
                )?;
            }
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "dynamic block prior must be unmodified Latent Normal or Markov normal_lpdf Potential on var's plate"
                        .into(),
                ));
            }
        }
    }

    // 2. Validate every observation factor: Observed Normal (unmodified or single Stage::Data
    //    `| mi(mask)`), strictly positive obs_sd free of ALL eliminated vars (GDSEM
    //    latent-to-scale soundness guard!), and exact affine decomposition of the location
    //    expression matching `offset + sum(terms)`.
    for obs in &w.obs_factors {
        if !elim_factor_set.insert(obs.factor_id) {
            return Err(invalid(
                "duplicate or colliding obs factor_id in DynamicBlockWitness".into(),
            ));
        }
        if obs.terms.is_empty() {
            return Err(CertError::InvalidObsFactor(
                "dynamic block observation must have at least one linear term".into(),
            ));
        }
        let expected_obs_dims: Vec<DimId> = obs.obs_dim.into_iter().collect();
        if let Some(dim) = obs.obs_dim
            && !pre.dims.iter().any(|d| d.id == dim)
        {
            return Err(CertError::InvalidObsFactor(
                "obs_dim not found in pre.dims".into(),
            ));
        }
        if !pre.data_vars.iter().any(|v| {
            v.id == obs.obs_var
                && v.ty.dtype == Dtype::Real
                && v.ty.dims == expected_obs_dims
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
        }) {
            return Err(CertError::InvalidObsFactor(
                "obs_var must be Stage::Data Real matching obs_dim in data_vars".into(),
            ));
        }

        let factor = find_factor(&pre.factors, obs.factor_id).ok_or_else(|| {
            CertError::InvalidObsFactor("dynamic block observation factor not found".into())
        })?;
        match (obs.missing_mask, &factor.modifier) {
            (None, None) => {}
            (Some(mask_expr), Some(DistModifier::Mi { is_missing }))
                if *is_missing == mask_expr =>
            {
                let Some(odim) = obs.obs_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "dynamic block missing_mask requires 1D obs_dim".into(),
                    ));
                };
                for &ev_id in &elim_var_ids {
                    if expr_refs_var(pre, mask_expr, ev_id) {
                        return Err(CertError::LeakedVariableReference(ev_id));
                    }
                }
                if !is_strictly_data_mask(pre, mask_expr, odim)
                    || !dynamic_expr_is_scalar_in_plate(pre, mask_expr, Some(odim), 0)
                {
                    return Err(CertError::InvalidObsFactor(
                        "dynamic block missing_mask must be a scalar Stage::Data Bool/Int expression (no state_vars, no foreign plate indices)"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "dynamic block observation may carry at most a single Stage::Data `| mi(mask)` modifier"
                        .into(),
                ));
            }
        }
        let mean_expr = match &factor.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Observed,
            } if factor.plates == expected_obs_dims
                && args.len() == 2
                && args[1] == obs.obs_sd
                && match obs.obs_dim {
                    None => is_direct_var_ref(pre, *value, obs.obs_var),
                    Some(dim) => is_plate_gather(pre, *value, obs.obs_var, dim),
                } =>
            {
                args[0]
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "dynamic block observation must be Observed Normal matching obs_var and obs_sd"
                        .into(),
                ));
            }
        };

        // Strict GDSEM latent-to-scale soundness guard: obs_sd MUST be free of all eliminated vars
        // and algebraically strictly positive (`G_i(theta) = 1/sigma_i(theta)^2 > 0`).
        for &ev_id in &elim_var_ids {
            if expr_refs_var(pre, obs.obs_sd, ev_id) {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
        if !is_strictly_positive_dynamic(pre, obs.obs_sd, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(obs.obs_sd));
        }
        if let Some(off) = obs.offset {
            if post.exprs.get(off).is_none() {
                return Err(CertError::InvalidObsFactor(
                    "witness offset expr not found in post.exprs".into(),
                ));
            }
            for &ev_id in &elim_var_ids {
                if expr_refs_var(post, off, ev_id) {
                    return Err(CertError::LeakedVariableReference(ev_id));
                }
            }
        }

        // Validate each declared linear term's structural types, scalar/plate-free scale shapes,
        // and freedom from eliminated vars.
        for term in &obs.terms {
            let Some(ev) = w.eliminated_vars.get(term.var_idx) else {
                return Err(invalid("term.var_idx out of bounds".into()));
            };
            if let Some(s) = term.scale {
                for &ev_id in &elim_var_ids {
                    if expr_refs_var(pre, s, ev_id) {
                        return Err(CertError::LeakedVariableReference(ev_id));
                    }
                }
                if !dynamic_expr_is_scalar_in_plate(pre, s, obs.obs_dim, 0) {
                    return Err(invalid(
                        "dynamic block term scale must evaluate to a scalar inside obs plate"
                            .into(),
                    ));
                }
            }
            match term.access {
                DynamicBlockTermAccess::Scalar => {
                    if ev.plate_dim.is_some() {
                        return Err(invalid(
                            "Scalar access requires scalar eliminated var".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::DirectPlate => {
                    if ev.plate_dim.is_none() || ev.plate_dim != obs.obs_dim {
                        return Err(invalid(
                            "DirectPlate access requires eliminated plate_dim == obs_dim".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::IndexedMap { index_map_var } => {
                    let (Some(pdim), Some(odim)) = (ev.plate_dim, obs.obs_dim) else {
                        return Err(invalid(
                            "IndexedMap access requires both plate_dim and obs_dim".into(),
                        ));
                    };
                    if !pre.data_vars.iter().any(|v| {
                        v.id == index_map_var
                            && v.ty.dtype == Dtype::Index(pdim)
                            && v.ty.dims.as_slice() == [odim]
                    }) {
                        return Err(invalid(
                            "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::MatVecDot {
                    design_var,
                    per_coord_scale,
                } => {
                    let (Some(pdim), Some(odim)) = (ev.plate_dim, obs.obs_dim) else {
                        return Err(invalid(
                            "MatVecDot access requires both plate_dim and obs_dim".into(),
                        ));
                    };
                    if !pre.data_vars.iter().any(|v| {
                        v.id == design_var
                            && v.ty.dtype == Dtype::Real
                            && v.ty.dims.as_slice() == [odim, pdim]
                            && matches!(v.ty.stage, Stage::Static | Stage::Data)
                    }) {
                        return Err(invalid(
                            "design_var must be Stage::Data Real[obs_dim, plate_dim] in data_vars"
                                .into(),
                        ));
                    }
                    if let Some(pcs) = per_coord_scale {
                        for &ev_id in &elim_var_ids {
                            if expr_refs_var(pre, pcs, ev_id) {
                                return Err(CertError::LeakedVariableReference(ev_id));
                            }
                        }
                        if expr_has_free_plate_index(pre, pcs) {
                            return Err(invalid(
                                "MatVecDot per_coord_scale must not depend on free plate indices"
                                    .into(),
                            ));
                        }
                    }
                }
            }
        }

        // Decompose `mean_expr` into additive leaves and verify exact 1-to-1 match with
        // `obs.offset` + `obs.terms` (fail-closed on any nonlinear or unmatched leaf!).
        let mut leaves = Vec::new();
        decompose_dynamic_additive_leaves(pre, mean_expr, &pruned_det_set, false, &mut leaves, 0);

        let mut offset_leaves = Vec::new();
        let mut matched_terms = vec![false; obs.terms.len()];
        for &(leaf_neg, leaf_expr) in &leaves {
            if !expr_refs_any_var(pre, leaf_expr, &elim_var_ids) {
                offset_leaves.push((leaf_neg, leaf_expr));
                continue;
            }
            let mut found = false;
            for (t_idx, term) in obs.terms.iter().enumerate() {
                if matched_terms[t_idx] {
                    continue;
                }
                if leaf_matches_dynamic_term(
                    pre,
                    leaf_expr,
                    leaf_neg,
                    obs.obs_dim,
                    &w.eliminated_vars[term.var_idx],
                    term,
                    &pruned_det_set,
                ) {
                    matched_terms[t_idx] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(CertError::InvalidObsFactor(
                    "observation mean contains nonlinear or unmatched eliminated-var term".into(),
                ));
            }
        }
        if matched_terms.iter().any(|&m| !m) {
            return Err(CertError::InvalidObsFactor(
                "declared DynamicBlock linear term not present in observation mean".into(),
            ));
        }

        // Verify offset leaves match `obs.offset` exactly.
        match obs.offset {
            None => {
                if !offset_leaves.is_empty() {
                    return Err(CertError::InvalidObsFactor(
                        "observation mean has non-empty offset leaves but witness offset is None"
                            .into(),
                    ));
                }
            }
            Some(off_expr) => {
                let mut expected_off_leaves = Vec::new();
                decompose_dynamic_additive_leaves(
                    post,
                    off_expr,
                    &pruned_det_set,
                    false,
                    &mut expected_off_leaves,
                    0,
                );
                if expected_off_leaves.len() != offset_leaves.len() {
                    return Err(CertError::InvalidObsFactor(
                        "witness offset leaf count disagrees with observation mean offset".into(),
                    ));
                }
                let mut used = vec![false; expected_off_leaves.len()];
                for &(lneg, lexpr) in &offset_leaves {
                    let Some(pos) =
                        expected_off_leaves
                            .iter()
                            .enumerate()
                            .position(|(i, &(eneg, eexpr))| {
                                !used[i]
                                    && eneg == lneg
                                    && exprs_structurally_equal(post, lexpr, eexpr, 0)
                            })
                    else {
                        return Err(CertError::InvalidObsFactor(
                            "witness offset does not match observation mean offset leaves".into(),
                        ));
                    };
                    used[pos] = true;
                }
            }
        }
    }

    // 3. Exhaustiveness: no eliminated var or pruned det var may leak into any surviving factor,
    //    surviving deterministic var, or support bound.
    for &ev_id in &elim_var_ids {
        if support_bounds_ref_var(pre, ev_id) {
            return Err(CertError::LeakedVariableReference(ev_id));
        }
        for dv in &pre.deterministic_vars {
            if !pruned_det_set.contains(&dv.id)
                && dv.init.is_some_and(|e| expr_refs_var(pre, e, ev_id))
            {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
        for factor in &pre.factors {
            if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, ev_id) {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
    }
    for &dv_id in &w.pruned_det_vars {
        if support_bounds_ref_var(pre, dv_id) {
            return Err(CertError::LeakedVariableReference(dv_id));
        }
        for dv in &pre.deterministic_vars {
            if !pruned_det_set.contains(&dv.id)
                && dv.init.is_some_and(|e| expr_refs_var(pre, e, dv_id))
            {
                return Err(CertError::LeakedVariableReference(dv_id));
            }
        }
        for factor in &pre.factors {
            if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, dv_id) {
                return Err(CertError::LeakedVariableReference(dv_id));
            }
        }
    }

    // 4. Verify post state vars and factors (frame fields were verified upfront).
    let expected_post_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| !elim_var_set.contains(&v.id))
        .cloned()
        .collect();
    if post.state_vars != expected_post_state {
        return Err(CertError::SurvivingStateMismatch);
    }

    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !elim_factor_set.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for dynamic block".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    let mut expected_args = Vec::new();
    for ev in &w.eliminated_vars {
        if let Some(mp) = &ev.markov_prior {
            collect_expr_vars(post, mp.init_mean, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(mp.init_mean));
            if let Some(drift) = mp.step_drift {
                collect_expr_vars(post, drift, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(drift));
            }
            if let Some(coef) = mp.step_coef {
                collect_expr_vars(pre, coef, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(coef));
            }
            collect_expr_vars(pre, ev.prior_sd, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_sd));
            if let Some(sd0) = mp.init_sd {
                collect_expr_vars(pre, sd0, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(sd0));
            }
        } else {
            collect_expr_vars(pre, ev.prior_mean, &mut expected_scope);
            collect_expr_vars(pre, ev.prior_sd, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_mean));
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_sd));
        }
    }
    for obs in &w.obs_factors {
        if let Some(mask) = obs.missing_mask {
            collect_expr_vars(pre, mask, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(mask));
        }
        if let Some(off) = obs.offset {
            collect_expr_vars(post, off, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(off));
        }
        collect_expr_vars(pre, obs.obs_sd, &mut expected_scope);
        expected_args.push(ExpectedDynamicCallArg::ExactExpr(obs.obs_sd));
        expected_args.push(ExpectedDynamicCallArg::ObsVarRef(obs.obs_var));
        for term in &obs.terms {
            if let Some(s) = term.scale {
                collect_expr_vars(pre, s, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(s));
            }
            if let DynamicBlockTermAccess::MatVecDot {
                per_coord_scale: Some(pcs),
                ..
            } = term.access
            {
                collect_expr_vars(pre, pcs, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(pcs));
            }
        }
    }
    expected_scope.retain(|vid| !elim_var_set.contains(vid) && !pruned_det_set.contains(vid));
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "dynamic block")?;

    let check_dynamic_call = |expr_id: ExprId, expected_kernel: &str| {
        post.exprs.get(expr_id).is_some_and(|node| {
            let ExprKind::Call { kernel, args } = &node.kind else {
                return false;
            };
            if kernel.0 != expected_kernel || args.len() != expected_args.len() {
                return false;
            }
            args.iter()
                .zip(&expected_args)
                .all(|(&arg, exp)| match *exp {
                    ExpectedDynamicCallArg::ExactExpr(eid) => arg == eid,
                    ExpectedDynamicCallArg::ObsVarRef(vid) => is_direct_var_ref(post, arg, vid),
                })
        })
    };
    if !check_dynamic_call(marg_expr, KERNEL_DYNAMIC_BLOCK_MARGINAL) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_DYNAMIC_BLOCK_MARGINAL}` with canonical witness args"
        )));
    }
    if !check_dynamic_call(w.reconstruct_expr, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_expr must call `{KERNEL_DYNAMIC_BLOCK_RECONSTRUCT}` with canonical witness args"
        )));
    }
    for &ev_id in &elim_var_ids {
        if factor_refs_var(post, marginal, ev_id) || expr_refs_var(post, w.reconstruct_expr, ev_id)
        {
            return Err(CertError::LeakedVariableReference(ev_id));
        }
    }
    for &dv_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, dv_id) || expr_refs_var(post, w.reconstruct_expr, dv_id)
        {
            return Err(CertError::LeakedVariableReference(dv_id));
        }
    }

    Ok(())
}

enum ExpectedDynamicCallArg {
    ExactExpr(ExprId),
    ObsVarRef(VarId),
}

fn dynamic_expr_is_scalar_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: Option<DimId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(dims) = dense_gp_expr_dims(d, expr) else {
        return false;
    };
    if !dims.is_empty() {
        return false;
    }
    // Also ensure any free PlateIndex inside `expr` matches `obs_dim` (never unbound).
    dynamic_expr_plate_indices_subset(d, expr, obs_dim, depth)
}

fn dynamic_expr_plate_indices_subset(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed: Option<DimId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => allowed == Some(*dim),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_none_or(|init| dynamic_expr_plate_indices_subset(d, init, allowed, depth + 1)),
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| dynamic_expr_plate_indices_subset(d, a, allowed, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .all(|&a| dynamic_expr_plate_indices_subset(d, a, allowed, depth + 1))
                && numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_none_or(|ode| {
                        dynamic_expr_plate_indices_subset(d, ode.rhs, allowed, depth + 1)
                    })
                && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_none_or(|alg| {
                        dynamic_expr_plate_indices_subset(d, alg.residual, allowed, depth + 1)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            dynamic_expr_plate_indices_subset(d, *source, allowed, depth + 1)
                && dynamic_expr_plate_indices_subset(d, *index, allowed, depth + 1)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| dynamic_expr_plate_indices_subset(d, e, allowed, depth + 1)),
        _ => false,
    }
}

fn is_const_real_val(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    d.exprs.get(expr).is_some_and(|node| match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } => dims.is_empty() && v.to_bits() == expected.to_bits(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } => {
            dims.is_empty()
                && i32::try_from(*v).is_ok_and(|iv| f64::from(iv).to_bits() == expected.to_bits())
        }
        _ => false,
    })
}

fn expr_refs_any_var(d: &Density<Constrained>, expr: ExprId, targets: &[VarId]) -> bool {
    targets.iter().any(|&t| expr_refs_var(d, expr, t))
}

fn is_strictly_positive_dynamic(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if var_has_nonneg_lower_support(d, *vid) {
                return true;
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                return is_strictly_positive_dynamic(d, init, depth + 1);
            }
            false
        }
        ExprKind::Gather { source, .. } => is_strictly_positive_dynamic(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus,
            args,
        } => args.len() == 1,
        ExprKind::Map {
            op: MapOp::Sqrt,
            args,
        } => args.len() == 1 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_dynamic(d, args[0], depth + 1)
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => args.len() == 2 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
                && is_strictly_positive_dynamic(d, args[2], depth + 1)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
fn verify_dynamic_markov_prior_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = pre.exprs.get(ev.prior_mean).map(|n| &n.kind)
    else {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior mean must be select(t == 0 / t > 0, init_mean, step_mean)".into(),
        ));
    };
    if args.len() != 3 {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior select must have 3 arguments".into(),
        ));
    }
    let (init_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
        (args[1], args[2])
    } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
        (args[2], args[1])
    } else {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior select condition must test t == 0 or t > 0 on time_dim".into(),
        ));
    };

    if !exprs_structurally_equal(pre, init_branch, mp.init_mean, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean does not match select init branch".into(),
        ));
    }
    if expr_refs_any_var(pre, mp.init_mean, elim_var_ids) {
        return Err(CertError::LeakedVariableReference(ev.var_id));
    }
    if !dynamic_expr_is_scalar_in_plate(pre, mp.init_mean, Some(time_dim), 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean must be scalar in time_dim".into(),
        ));
    }

    if let Some(coef) = mp.step_coef {
        if expr_refs_any_var(pre, coef, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(pre, coef, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_coef must be scalar in time_dim".into(),
            ));
        }
    }
    if let Some(drift) = mp.step_drift {
        if post.exprs.get(drift).is_none() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift expr not found in post.exprs".into(),
            ));
        }
        if expr_refs_any_var(post, drift, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(post, drift, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift must be scalar in time_dim".into(),
            ));
        }
    }

    let mut step_leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, step_branch, pruned_det_set, false, &mut step_leaves, 0);

    let mut drift_leaves = Vec::new();
    let mut matched_lag = false;
    for &(leaf_neg, leaf_expr) in &step_leaves {
        if !expr_refs_any_var(pre, leaf_expr, elim_var_ids) {
            drift_leaves.push((leaf_neg, leaf_expr));
            continue;
        }
        if matched_lag {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step branch must contain exactly one lag-1 term".into(),
            ));
        }
        if leaf_neg != mp.negate_coef {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior lag-1 sign does not match witness negate_coef".into(),
            ));
        }
        let core = unwrap_pruned_det(pre, leaf_expr, pruned_det_set, 0);
        let ok = match mp.step_coef {
            None => is_dynamic_lag_one_gather(pre, core, ev.var_id, time_dim),
            Some(expected_coef) => {
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args: margs,
                }) = pre.exprs.get(core).map(|n| &n.kind)
                    && margs.len() == 2
                {
                    (exprs_structurally_equal(pre, margs[0], expected_coef, 0)
                        && is_dynamic_lag_one_gather(pre, margs[1], ev.var_id, time_dim))
                        || (exprs_structurally_equal(pre, margs[1], expected_coef, 0)
                            && is_dynamic_lag_one_gather(pre, margs[0], ev.var_id, time_dim))
                } else {
                    false
                }
            }
        };
        if !ok {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step term must be (±coef *) x[t - 1]".into(),
            ));
        }
        matched_lag = true;
    }
    if !matched_lag {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior step branch missing x[t - 1] term".into(),
        ));
    }

    match mp.step_drift {
        None => {
            if !drift_leaves.is_empty() {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior step branch has drift leaves but witness step_drift is None"
                        .into(),
                ));
            }
        }
        Some(drift_expr) => {
            let mut expected_drift_leaves = Vec::new();
            decompose_dynamic_additive_leaves(
                post,
                drift_expr,
                pruned_det_set,
                false,
                &mut expected_drift_leaves,
                0,
            );
            if expected_drift_leaves.len() != drift_leaves.len() {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior witness step_drift leaf count mismatch".into(),
                ));
            }
            let mut used = vec![false; expected_drift_leaves.len()];
            for &(lneg, lexpr) in &drift_leaves {
                let Some(pos) =
                    expected_drift_leaves
                        .iter()
                        .enumerate()
                        .position(|(i, &(eneg, eexpr))| {
                            !used[i]
                                && eneg == lneg
                                && exprs_structurally_equal(post, lexpr, eexpr, 0)
                        })
                else {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior witness step_drift does not match step drift leaves".into(),
                    ));
                };
                used[pos] = true;
            }
        }
    }
    Ok(())
}

fn extract_normal_lpdf_args(
    d: &Density<Constrained>,
    expr: ExprId,
) -> Option<(ExprId, ExprId, ExprId)> {
    let ExprKind::Call { kernel, args } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if DensityKernel::from_name(&kernel.0) == Some(DensityKernel::NormalLpdf) && args.len() == 3 {
        Some((args[0], args[1], args[2]))
    } else {
        None
    }
}

fn is_dynamic_zero_index_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *dim == time_dim
        && is_direct_var_ref(d, *source, var_id)
        && (is_dynamic_int_or_real_const(d, *index, 0)
            || is_dynamic_plate_index(d, *index, time_dim))
}

fn verify_dynamic_leaves_match_expr(
    post: &Density<Constrained>,
    expected_leaves: &[(bool, ExprId)],
    witness_expr: Option<ExprId>,
    pruned_det_set: &BTreeSet<VarId>,
    label: &str,
) -> Result<(), CertError> {
    let filtered: Vec<(bool, ExprId)> = expected_leaves
        .iter()
        .copied()
        .filter(|&(_, e)| !is_const_real_val(post, e, 0.0))
        .collect();
    match witness_expr {
        None => {
            if !filtered.is_empty() {
                return Err(CertError::InvalidPriorFactor(format!(
                    "{label}: residual has non-zero leaves but witness expr is None"
                )));
            }
        }
        Some(w_expr) => {
            let mut w_leaves = Vec::new();
            decompose_dynamic_additive_leaves(
                post,
                w_expr,
                pruned_det_set,
                false,
                &mut w_leaves,
                0,
            );
            let w_filtered: Vec<(bool, ExprId)> = w_leaves
                .into_iter()
                .filter(|&(_, e)| !is_const_real_val(post, e, 0.0))
                .collect();
            if w_filtered.len() != filtered.len() {
                return Err(CertError::InvalidPriorFactor(format!(
                    "{label}: witness leaf count mismatch"
                )));
            }
            let mut used = vec![false; w_filtered.len()];
            for &(lneg, lexpr) in &filtered {
                let Some(pos) = w_filtered
                    .iter()
                    .enumerate()
                    .position(|(i, &(eneg, eexpr))| {
                        !used[i] && eneg == lneg && exprs_structurally_equal(post, lexpr, eexpr, 0)
                    })
                else {
                    return Err(CertError::InvalidPriorFactor(format!(
                        "{label}: witness expr does not match parsed leaves"
                    )));
                };
                used[pos] = true;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_normal_lpdf_init_branch(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    branch_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, branch_expr) else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init branch must call normal_lpdf(x, mu, sd)".into(),
        ));
    };
    let expected_sd0 = mp.init_sd.unwrap_or(ev.prior_sd);
    if !exprs_structurally_equal(pre, sd, expected_sd0, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init sd does not match witness".into(),
        ));
    }
    let mut leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, lhs, pruned_det_set, false, &mut leaves, 0);
    decompose_dynamic_additive_leaves(pre, rhs, pruned_det_set, true, &mut leaves, 0);

    let mut x_sign: Option<bool> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_refs_any_var(pre, leaf, elim_var_ids) {
            other_leaves.push((neg, leaf));
            continue;
        }
        if x_sign.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "markov potential init branch must contain exactly one x[0] term".into(),
            ));
        }
        let core = unwrap_pruned_det(pre, leaf, pruned_det_set, 0);
        if !is_dynamic_zero_index_gather(pre, core, ev.var_id, time_dim) {
            return Err(CertError::InvalidPriorFactor(
                "markov potential init branch variable term must be x[0] or x[t]".into(),
            ));
        }
        x_sign = Some(neg);
    }
    let Some(neg_x) = x_sign else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init branch missing x[0] term".into(),
        ));
    };
    let init_mean_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| (if neg_x { neg } else { !neg }, e))
        .collect();
    verify_dynamic_leaves_match_expr(
        post,
        &init_mean_leaves,
        Some(mp.init_mean),
        pruned_det_set,
        "markov potential init_mean",
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn verify_normal_lpdf_step_branch(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    branch_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, branch_expr) else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch must call normal_lpdf(x, mu, sd)".into(),
        ));
    };
    if !exprs_structurally_equal(pre, sd, ev.prior_sd, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step sd does not match witness prior_sd".into(),
        ));
    }
    let mut leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, lhs, pruned_det_set, false, &mut leaves, 0);
    decompose_dynamic_additive_leaves(pre, rhs, pruned_det_set, true, &mut leaves, 0);

    let mut cur_sign: Option<bool> = None;
    let mut lag_term: Option<(bool, ExprId)> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_refs_any_var(pre, leaf, elim_var_ids) {
            other_leaves.push((neg, leaf));
            continue;
        }
        let core = unwrap_pruned_det(pre, leaf, pruned_det_set, 0);
        if is_plate_gather(pre, core, ev.var_id, time_dim) {
            if cur_sign.is_some() {
                return Err(CertError::InvalidPriorFactor(
                    "markov potential step branch has duplicate x[t] term".into(),
                ));
            }
            cur_sign = Some(neg);
        } else {
            if lag_term.is_some() {
                return Err(CertError::InvalidPriorFactor(
                    "markov potential step branch must have exactly one lag-1 term".into(),
                ));
            }
            lag_term = Some((neg, core));
        }
    }
    let Some(neg_cur) = cur_sign else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch missing x[t] term".into(),
        ));
    };
    let Some((neg_lag_raw, lag_core)) = lag_term else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch missing x[t - 1] term".into(),
        ));
    };
    let neg_lag_norm = if neg_cur { !neg_lag_raw } else { neg_lag_raw };
    let expected_negate_coef = !neg_lag_norm;
    if expected_negate_coef != mp.negate_coef {
        return Err(CertError::InvalidPriorFactor(
            "markov potential lag-1 sign does not match witness negate_coef".into(),
        ));
    }
    let lag_ok = match mp.step_coef {
        None => is_dynamic_lag_one_gather(pre, lag_core, ev.var_id, time_dim),
        Some(expected_coef) => {
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args: margs,
            }) = pre.exprs.get(lag_core).map(|n| &n.kind)
                && margs.len() == 2
            {
                (exprs_structurally_equal(pre, margs[0], expected_coef, 0)
                    && is_dynamic_lag_one_gather(pre, margs[1], ev.var_id, time_dim))
                    || (exprs_structurally_equal(pre, margs[1], expected_coef, 0)
                        && is_dynamic_lag_one_gather(pre, margs[0], ev.var_id, time_dim))
            } else {
                false
            }
        }
    };
    if !lag_ok {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step term must be (±coef *) x[t - 1]".into(),
        ));
    }
    let drift_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| {
            let norm = if neg_cur { !neg } else { neg };
            (!norm, e)
        })
        .collect();
    verify_dynamic_leaves_match_expr(
        post,
        &drift_leaves,
        mp.step_drift,
        pruned_det_set,
        "markov potential step_drift",
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn verify_dynamic_markov_potential_prior(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    pot_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    if post.exprs.get(mp.init_mean).is_none() {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean not found in post.exprs".into(),
        ));
    }
    if expr_refs_any_var(post, mp.init_mean, elim_var_ids) {
        return Err(CertError::LeakedVariableReference(ev.var_id));
    }
    if !dynamic_expr_is_scalar_in_plate(post, mp.init_mean, Some(time_dim), 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean must be scalar in time_dim".into(),
        ));
    }
    if let Some(coef) = mp.step_coef {
        if expr_refs_any_var(pre, coef, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(pre, coef, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_coef must be scalar in time_dim".into(),
            ));
        }
    }
    if let Some(drift) = mp.step_drift {
        if post.exprs.get(drift).is_none() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift not found in post.exprs".into(),
            ));
        }
        if expr_refs_any_var(post, drift, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(post, drift, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift must be scalar in time_dim".into(),
            ));
        }
    }

    // Case A: Split two-factor form (unplated `t == 0` factor + plated `select(t == 0, 0.0, normal_lpdf(...))`).
    if let Some(init_fid) = mp.init_factor_id {
        let init_factor = find_factor(&pre.factors, init_fid).ok_or_else(|| {
            CertError::InvalidPriorFactor("markov_prior init_factor_id not found".into())
        })?;
        if !init_factor.plates.is_empty() || init_factor.modifier.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior init_factor must be unplated and unmodified".into(),
            ));
        }
        let expected_sd0 = mp.init_sd.unwrap_or(ev.prior_sd);
        match &init_factor.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if args.len() == 2
                && is_dynamic_zero_index_gather(pre, *value, ev.var_id, time_dim)
                && exprs_structurally_equal(post, args[0], mp.init_mean, 0)
                && exprs_structurally_equal(pre, args[1], expected_sd0, 0) => {}
            FactorKind::Potential {
                expr: init_expr,
                role: PotentialRole::Raw,
                ..
            } => {
                verify_normal_lpdf_init_branch(
                    pre,
                    post,
                    ev,
                    mp,
                    *init_expr,
                    time_dim,
                    elim_var_ids,
                    pruned_det_set,
                )?;
            }
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior init_factor must be Latent Normal(x[0], ...) or normal_lpdf Potential"
                        .into(),
                ));
            }
        }
        let Some(ExprKind::Map {
            op: MapOp::Select,
            args,
        }) = pre.exprs.get(pot_expr).map(|n| &n.kind)
        else {
            return Err(CertError::InvalidPriorFactor(
                "split markov potential must be select(t == 0 / t > 0, 0.0, normal_lpdf(...))"
                    .into(),
            ));
        };
        if args.len() != 3 {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select must have 3 arguments".into(),
            ));
        }
        let (zero_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
            (args[1], args[2])
        } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
            (args[2], args[1])
        } else {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select condition must test t == 0 or t > 0".into(),
            ));
        };
        if !is_const_real_val(pre, zero_branch, 0.0) {
            return Err(CertError::InvalidPriorFactor(
                "split markov potential t == 0 branch must be 0.0".into(),
            ));
        }
        return verify_normal_lpdf_step_branch(
            pre,
            post,
            ev,
            mp,
            step_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    // Case B: Single plated `select(t == 0 / t > 0, normal_lpdf(...), normal_lpdf(...))`.
    if let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = pre.exprs.get(pot_expr).map(|n| &n.kind)
    {
        if args.len() != 3 {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select must have 3 arguments".into(),
            ));
        }
        let (init_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
            (args[1], args[2])
        } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
            (args[2], args[1])
        } else {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select condition must test t == 0 or t > 0".into(),
            ));
        };
        verify_normal_lpdf_init_branch(
            pre,
            post,
            ev,
            mp,
            init_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        )?;
        return verify_normal_lpdf_step_branch(
            pre,
            post,
            ev,
            mp,
            step_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    // Case C: Direct plated `normal_lpdf(x[t], select(t == 0, init_mean, step_mean), sd)`.
    if let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, pot_expr) {
        if mp.init_sd.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "direct normal_lpdf markov potential must not set init_sd".into(),
            ));
        }
        if !is_plate_gather(pre, lhs, ev.var_id, time_dim)
            || !exprs_structurally_equal(pre, sd, ev.prior_sd, 0)
        {
            return Err(CertError::InvalidPriorFactor(
                "direct normal_lpdf markov potential must have form normal_lpdf(x[t], select(...), prior_sd)"
                    .into(),
            ));
        }
        let mut fake_ev = ev.clone();
        fake_ev.prior_mean = rhs;
        return verify_dynamic_markov_prior_mean(
            pre,
            post,
            &fake_ev,
            mp,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    Err(CertError::InvalidPriorFactor(
        "markov potential must be select(t == 0, normal_lpdf(...), normal_lpdf(...)) or normal_lpdf(x[t], select(...), sd)"
            .into(),
    ))
}

#[allow(clippy::too_many_lines)]
fn verify_non_gaussian_conjugate(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &NonGaussianConjugateWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidConjugate(msg);
    ensure_frame_preserved(pre, post, FrameDetVars::Unchanged, invalid)?;
    if w.obs_factors.is_empty() {
        return Err(invalid(
            "non-Gaussian conjugate witness requires at least one observation factor".into(),
        ));
    }

    // 1. Validate eliminated latent variable shape and exact natural support.
    let var = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not found in pre.state_vars".into())
        })?;
    if var.ty.dtype != Dtype::Real {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "conjugate latent variable must have Dtype::Real".into(),
        ));
    }
    if let Some(pdim) = w.plate_dim
        && !pre.dims.iter().any(|d| d.id == pdim)
    {
        return Err(invalid("plate_dim not found in pre.dims".into()));
    }
    match w.family {
        ConjugateFamily::BetaBinomial => {
            if w.event_dim.is_some() {
                return Err(invalid("BetaBinomial must have event_dim = None".into()));
            }
            let expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Beta latent dims do not match plate_dim".into(),
                ));
            }
            let valid_unit = matches!(
                var.ty.support,
                Support::Interval(lo, hi)
                    if is_const_real_val(pre, lo, 0.0) && is_const_real_val(pre, hi, 1.0)
            );
            if !valid_unit {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Beta latent must have exact natural support Interval(0, 1)".into(),
                ));
            }
        }
        ConjugateFamily::GammaPoisson => {
            if w.event_dim.is_some() {
                return Err(invalid("GammaPoisson must have event_dim = None".into()));
            }
            let expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Gamma latent dims do not match plate_dim".into(),
                ));
            }
            let valid_pos =
                matches!(var.ty.support, Support::Lower(lo) if is_const_real_val(pre, lo, 0.0));
            if !valid_pos {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Gamma latent must have exact natural support Lower(0)".into(),
                ));
            }
        }
        ConjugateFamily::DirichletMultinomial => {
            let Some(k_dim) = w.event_dim else {
                return Err(invalid(
                    "DirichletMultinomial requires event_dim = Some(K)".into(),
                ));
            };
            if !pre
                .dims
                .iter()
                .any(|d| d.id == k_dim && !matches!(d.size, numenomics_model::Size::Static(0)))
            {
                return Err(invalid(
                    "DirichletMultinomial event_dim missing or zero-sized".into(),
                ));
            }
            let mut expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            expected_dims.push(k_dim);
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Dirichlet latent dims do not match [plate_dim..., event_dim]".into(),
                ));
            }
            if var.ty.support != Support::Simplex(k_dim) {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Dirichlet latent must have exact natural support Simplex(K)".into(),
                ));
            }
        }
    }

    // 2. Verify no support bounds or deterministic initializers leak `eliminated_var`.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for dv in &pre.deterministic_vars {
        if let Some(init) = dv.init
            && expr_refs_var(pre, init, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 3. Validate conjugate prior factor and strict positivity of hyperparameters.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("conjugate prior factor not found".into()))?;
    let expected_prior_plates: Vec<DimId> = w.plate_dim.into_iter().collect();
    if prior.modifier.is_some() || prior.plates != expected_prior_plates {
        return Err(CertError::InvalidPriorFactor(
            "conjugate prior must be unmodified and match plate_dim".into(),
        ));
    }
    let matches_latent_access = |expr: ExprId| match w.plate_dim {
        None => is_direct_var_ref(pre, expr, w.eliminated_var),
        Some(pdim) => is_plate_gather(pre, expr, w.eliminated_var, pdim),
    };
    match (w.family, &prior.kind) {
        (
            ConjugateFamily::BetaBinomial,
            FactorKind::Dist {
                family: DistFamily::Beta,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 2
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2 == Some(args[1]) => {}
        (
            ConjugateFamily::GammaPoisson,
            FactorKind::Dist {
                family: DistFamily::Gamma,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 2
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2 == Some(args[1]) => {}
        (
            ConjugateFamily::DirichletMultinomial,
            FactorKind::Dist {
                family: DistFamily::Dirichlet,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 1
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2.is_none() => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "prior factor does not match conjugate family and witness params".into(),
            ));
        }
    }
    if expr_refs_var(pre, w.prior_param1, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if !is_strictly_positive_conjugate(pre, w.prior_param1, 0) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_param1));
    }
    if !dynamic_expr_plate_indices_subset(pre, w.prior_param1, w.plate_dim, 0) {
        return Err(CertError::InvalidPriorFactor(
            "conjugate prior_param1 references foreign plate index".into(),
        ));
    }
    if let Some(p2) = w.prior_param2 {
        if expr_refs_var(pre, p2, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if !is_strictly_positive_conjugate(pre, p2, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(p2));
        }
        if !dynamic_expr_plate_indices_subset(pre, p2, w.plate_dim, 0) {
            return Err(CertError::InvalidPriorFactor(
                "conjugate prior_param2 references foreign plate index".into(),
            ));
        }
    }

    // 4. Validate every absorbed conjugate observation factor.
    let mut elim_factor_set: BTreeSet<FactorId> = BTreeSet::new();
    elim_factor_set.insert(w.prior_factor_id);

    for obs in &w.obs_factors {
        if !elim_factor_set.insert(obs.factor_id) {
            return Err(invalid(
                "duplicate or colliding obs factor_id in NonGaussianConjugateWitness".into(),
            ));
        }
        let factor = find_factor(&pre.factors, obs.factor_id).ok_or_else(|| {
            CertError::InvalidObsFactor("conjugate observation factor not found".into())
        })?;
        if factor.modifier.is_some() {
            return Err(CertError::InvalidObsFactor(
                "conjugate observation factor must be unmodified".into(),
            ));
        }
        let obs_plate: Option<DimId> = match obs.access {
            ConjugateObsAccess::Shared { obs_dim } => {
                if w.plate_dim.is_some() {
                    return Err(CertError::InvalidObsFactor(
                        "Shared access requires unplated conjugate latent".into(),
                    ));
                }
                if let Some(od) = obs_dim
                    && !pre.dims.iter().any(|d| d.id == od)
                {
                    return Err(CertError::InvalidObsFactor(
                        "obs_dim not found in pre.dims".into(),
                    ));
                }
                obs_dim
            }
            ConjugateObsAccess::DirectPlate => {
                let Some(pdim) = w.plate_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "DirectPlate access requires plated conjugate latent".into(),
                    ));
                };
                Some(pdim)
            }
            ConjugateObsAccess::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                let Some(pdim) = w.plate_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "IndexedMap access requires plated conjugate latent".into(),
                    ));
                };
                if !pre.data_vars.iter().any(|v| {
                    v.id == index_map_var
                        && v.ty.dtype == Dtype::Index(pdim)
                        && v.ty.dims.as_slice() == [obs_dim]
                        && matches!(v.ty.stage, Stage::Static | Stage::Data)
                }) {
                    return Err(CertError::InvalidObsFactor(
                        "conjugate IndexedMap requires validated Stage::Data Index(plate_dim)[obs_dim]"
                            .into(),
                    ));
                }
                Some(obs_dim)
            }
        };
        let expected_obs_plates: Vec<DimId> = obs_plate.into_iter().collect();
        if factor.plates != expected_obs_plates {
            return Err(CertError::InvalidObsFactor(
                "conjugate observation factor plates do not match access".into(),
            ));
        }

        let mut expected_obs_dims = expected_obs_plates.clone();
        if let Some(k_dim) = w.event_dim {
            expected_obs_dims.push(k_dim);
        }
        if !pre.data_vars.iter().any(|v| {
            v.id == obs.obs_var
                && matches!(v.ty.dtype, Dtype::Int | Dtype::Real)
                && v.ty.dims == expected_obs_dims
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
        }) {
            return Err(CertError::InvalidObsFactor(
                "conjugate obs_var must be Stage::Data count array matching observation dims"
                    .into(),
            ));
        }

        let matches_obs_value = |expr: ExprId| match obs_plate {
            None => is_direct_var_ref(pre, expr, obs.obs_var),
            Some(od) => is_plate_gather(pre, expr, obs.obs_var, od),
        };
        let matches_latent_obs = |expr: ExprId| match obs.access {
            ConjugateObsAccess::Shared { .. } => is_direct_var_ref(pre, expr, w.eliminated_var),
            ConjugateObsAccess::DirectPlate => w
                .plate_dim
                .is_some_and(|pdim| is_plate_gather(pre, expr, w.eliminated_var, pdim)),
            ConjugateObsAccess::IndexedMap {
                obs_dim,
                index_map_var,
            } => w.plate_dim.is_some_and(|pdim| {
                matches_indexed_ref(
                    pre,
                    expr,
                    w.eliminated_var,
                    pdim,
                    &ObsIndexSpec::IndexedMap {
                        obs_dim,
                        index_map_var,
                    },
                )
            }),
        };

        match (w.family, &factor.kind) {
            (
                ConjugateFamily::BetaBinomial,
                FactorKind::Dist {
                    family: DistFamily::Binomial,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 2 && matches_obs_value(*value) => {
                let Some(n_expr) = obs.aux_expr else {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial observation requires aux_expr = Some(n)".into(),
                    ));
                };
                if args[0] != n_expr || !matches_latent_obs(args[1]) {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial observation must be binomial(n, p)".into(),
                    ));
                }
                if !is_strictly_data_expr_in_plate(pre, n_expr, obs_plate) {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial trial count n must be Stage::Data/Static scalar in obs plate"
                            .into(),
                    ));
                }
            }
            (
                ConjugateFamily::GammaPoisson,
                FactorKind::Dist {
                    family: DistFamily::Poisson,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 1 && matches_obs_value(*value) => {
                let rate_expr = args[0];
                match obs.aux_expr {
                    None => {
                        if !matches_latent_obs(rate_expr) {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson observation without exposure must be poisson(lam)"
                                    .into(),
                            ));
                        }
                    }
                    Some(exp_expr) => {
                        let mul_ok = matches!(
                            pre.exprs.get(rate_expr).map(|n| &n.kind),
                            Some(ExprKind::Map {
                                op: MapOp::Mul,
                                args: margs,
                            }) if margs.len() == 2
                                && ((margs[0] == exp_expr && matches_latent_obs(margs[1]))
                                    || (margs[1] == exp_expr && matches_latent_obs(margs[0])))
                        );
                        if !mul_ok {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson observation with exposure must be poisson(e * lam)"
                                    .into(),
                            ));
                        }
                        if !is_strictly_data_expr_in_plate(pre, exp_expr, obs_plate)
                            || expr_is_negative_const(pre, exp_expr)
                        {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson exposure must be non-negative Stage::Data/Static scalar"
                                    .into(),
                            ));
                        }
                    }
                }
            }
            (
                ConjugateFamily::DirichletMultinomial,
                FactorKind::Dist {
                    family: DistFamily::Multinomial,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 1
                && obs.aux_expr.is_none()
                && matches_obs_value(*value)
                && matches_latent_obs(args[0]) => {}
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "observation factor does not match conjugate family and witness".into(),
                ));
            }
        }
    }

    // 5. Verify no other factor in `pre.factors` references `eliminated_var`.
    for factor in &pre.factors {
        if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 6. Verify `post.state_vars` and `post.factors` + marginal & reconstruct calls.
    let expected_post_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_state {
        return Err(CertError::SurvivingStateMismatch);
    }

    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !elim_factor_set.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-Gaussian conjugate elimination".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;

    let mut expected_scope = Vec::new();
    let mut expected_args = Vec::new();
    collect_expr_vars(pre, w.prior_param1, &mut expected_scope);
    expected_args.push(ExpectedDynamicCallArg::ExactExpr(w.prior_param1));
    if let Some(p2) = w.prior_param2 {
        collect_expr_vars(pre, p2, &mut expected_scope);
        expected_args.push(ExpectedDynamicCallArg::ExactExpr(p2));
    }
    for obs in &w.obs_factors {
        expected_args.push(ExpectedDynamicCallArg::ObsVarRef(obs.obs_var));
        if let Some(aux) = obs.aux_expr {
            collect_expr_vars(pre, aux, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(aux));
        }
        if let ConjugateObsAccess::IndexedMap { index_map_var, .. } = obs.access {
            expected_args.push(ExpectedDynamicCallArg::ObsVarRef(index_map_var));
        }
    }
    expected_scope.retain(|&vid| vid != w.eliminated_var);
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "conjugate")?;

    let check_call = |expr_id: ExprId, expected_kernel: &str| {
        post.exprs.get(expr_id).is_some_and(|node| {
            let ExprKind::Call { kernel, args } = &node.kind else {
                return false;
            };
            if kernel.0 != expected_kernel || args.len() != expected_args.len() {
                return false;
            }
            args.iter()
                .zip(&expected_args)
                .all(|(&arg, exp)| match *exp {
                    ExpectedDynamicCallArg::ExactExpr(eid) => arg == eid,
                    ExpectedDynamicCallArg::ObsVarRef(vid) => is_direct_var_ref(post, arg, vid),
                })
        })
    };
    if !check_call(marg_expr, w.family.marginal_kernel()) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{}` with canonical witness args",
            w.family.marginal_kernel()
        )));
    }
    if !check_call(w.reconstruct_expr, w.family.reconstruct_kernel()) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_expr must call `{}` with canonical witness args",
            w.family.reconstruct_kernel()
        )));
    }
    if factor_refs_var(post, marginal, w.eliminated_var)
        || expr_refs_var(post, w.reconstruct_expr, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    Ok(())
}

fn expr_const_f64_cert(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    match d.exprs.get(expr).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } if v.is_finite() => Some(*v),
        #[allow(clippy::cast_precision_loss)]
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => Some(*v as f64),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => expr_const_f64_cert(d, args[0]).map(|v| -v),
        _ => None,
    }
}

fn expr_is_negative_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    expr_const_f64_cert(d, expr).is_some_and(|v| v < 0.0)
}

fn expr_support_bounds_cert(
    d: &Density<Constrained>,
    expr: ExprId,
    depth: usize,
) -> (Option<f64>, Option<f64>) {
    if depth > 16 {
        return (None, None);
    }
    if let Some(c) = expr_const_f64_cert(d, expr) {
        return (Some(c), Some(c));
    }
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            if let Some(v) = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
            {
                return match v.ty.support {
                    Support::Lower(lo) => (expr_const_f64_cert(d, lo), None),
                    Support::Upper(hi) => (None, expr_const_f64_cert(d, hi)),
                    Support::Interval(lo, hi) => {
                        (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi))
                    }
                    Support::Simplex(_) => (Some(0.0), Some(1.0)),
                    _ => (None, None),
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                return expr_support_bounds_cert(d, init, depth + 1);
            }
            (None, None)
        }
        Some(ExprKind::Gather { source, .. }) => expr_support_bounds_cert(d, *source, depth + 1),
        _ => (None, None),
    }
}

/// Conservative algebraic strict-positivity checker for conjugate hyperparameters (`α > 0`, `β > 0`).
///
/// Extends `is_strictly_positive_dynamic` with bounded-interval difference rules such as
/// `1.0 - m > 0` for `m: unit` (`Interval(0, 1)`), `Simplex` support, and `Fill`/`vec_like`.
#[allow(clippy::too_many_lines)]
fn is_strictly_positive_conjugate(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
            {
                return match v.ty.support {
                    Support::Lower(lo) => expr_const_f64_cert(d, lo).is_some_and(|c| c >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi)),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) => true,
                    _ => false,
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                return is_strictly_positive_conjugate(d, init, depth + 1);
            }
            false
        }
        ExprKind::Gather { source, .. } => is_strictly_positive_conjugate(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid,
            args,
        } => args.len() == 1,
        ExprKind::Map {
            op: MapOp::Sqrt | MapOp::Inv | MapOp::Expand(_),
            args,
        } => args.len() == 1 && is_strictly_positive_conjugate(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_conjugate(d, args[0], depth + 1)
                && is_strictly_positive_conjugate(d, args[1], depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            if let Some(a_const) = expr_const_f64_cert(d, args[0])
                && let (_, Some(b_hi)) = expr_support_bounds_cert(d, args[1], depth + 1)
                && expr_const_f64_cert(d, args[1]).is_none()
                && a_const >= b_hi
            {
                return true;
            }
            if let Some(b_const) = expr_const_f64_cert(d, args[1])
                && let (Some(a_lo), _) = expr_support_bounds_cert(d, args[0], depth + 1)
                && expr_const_f64_cert(d, args[0]).is_none()
                && a_lo >= b_const
            {
                return true;
            }
            if let (Some(a_c), Some(b_c)) = (
                expr_const_f64_cert(d, args[0]),
                expr_const_f64_cert(d, args[1]),
            ) {
                return a_c > b_c;
            }
            false
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => args.len() == 2 && is_strictly_positive_conjugate(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_strictly_positive_conjugate(d, args[1], depth + 1)
                && is_strictly_positive_conjugate(d, args[2], depth + 1)
        }
        ExprKind::Call { kernel, args }
            if kernel.0 == numenomics_model::VEC_LIKE_KERNEL && args.len() >= 2 =>
        {
            args[1..]
                .iter()
                .all(|&a| is_strictly_positive_conjugate(d, a, depth + 1))
        }
        _ => false,
    }
}

fn is_strictly_data_expr_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: Option<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_) | Atom::Fill { .. },
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => obs_plate == Some(*p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if d.data_vars
                    .iter()
                    .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    return true;
                }
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, obs_plate, visited));
                visited.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && walk(d, *source, obs_plate, visited)
                    && walk(d, *index, obs_plate, visited)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && walk(d, a, obs_plate, visited)),
            _ => false,
        }
    }
    let mut visited = Vec::new();
    walk(d, expr, obs_plate, &mut visited) && dynamic_expr_is_scalar_in_plate(d, expr, obs_plate, 0)
}

fn is_dynamic_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn is_dynamic_int_or_real_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) => dims.is_empty() && *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => {
            dims.is_empty()
                && i32::try_from(target).is_ok_and(|iv| v.to_bits() == f64::from(iv).to_bits())
        }
        _ => false,
    }
}

fn is_dynamic_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Eq => {
            (is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0))
                || (is_dynamic_int_or_real_const(d, args[0], 0)
                    && is_dynamic_plate_index(d, args[1], time_dim))
        }
        MapOp::Le => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0)
        }
        MapOp::Ge => {
            is_dynamic_int_or_real_const(d, args[0], 0)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Lt => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 1)
        }
        MapOp::Gt => {
            is_dynamic_int_or_real_const(d, args[0], 1)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        _ => false,
    }
}

fn is_dynamic_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0)
        }
        MapOp::Lt => {
            is_dynamic_int_or_real_const(d, args[0], 0)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Ge => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 1)
        }
        MapOp::Le => {
            is_dynamic_int_or_real_const(d, args[0], 1)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Ne => {
            (is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0))
                || (is_dynamic_int_or_real_const(d, args[0], 0)
                    && is_dynamic_plate_index(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_dynamic_lag_one_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != time_dim || !is_direct_var_ref(d, *source, var_id) {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(*index).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && is_dynamic_plate_index(d, args[0], time_dim)
        && is_dynamic_int_or_real_const(d, args[1], 1)
}

fn decompose_dynamic_additive_leaves(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_det_set: &BTreeSet<VarId>,
    neg: bool,
    out: &mut Vec<(bool, ExprId)>,
    depth: usize,
) {
    if depth > 64 {
        out.push((neg, expr));
        return;
    }
    let Some(node) = d.exprs.get(expr) else {
        out.push((neg, expr));
        return;
    };
    match &node.kind {
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, neg, out, depth + 1);
            decompose_dynamic_additive_leaves(d, args[1], pruned_det_set, neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, neg, out, depth + 1);
            decompose_dynamic_additive_leaves(d, args[1], pruned_det_set, !neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, !neg, out, depth + 1);
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } if pruned_det_set.contains(vid) => {
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                decompose_dynamic_additive_leaves(d, init, pruned_det_set, neg, out, depth + 1);
            } else {
                out.push((neg, expr));
            }
        }
        _ => out.push((neg, expr)),
    }
}

fn exprs_structurally_equal(d: &Density<Constrained>, a: ExprId, b: ExprId, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth > 32 {
        return false;
    }
    let (Some(na), Some(nb)) = (d.exprs.get(a), d.exprs.get(b)) else {
        return false;
    };
    match (&na.kind, &nb.kind) {
        (ExprKind::Atom { atom: aa, dims: da }, ExprKind::Atom { atom: ab, dims: db }) => {
            da == db && expr_kind_bits_eq(&na.kind, &nb.kind) && aa == ab
        }
        (ExprKind::Map { op: oa, args: aa }, ExprKind::Map { op: ob, args: ab }) => {
            oa == ob
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab)
                    .all(|(&ca, &cb)| exprs_structurally_equal(d, ca, cb, depth + 1))
        }
        (
            ExprKind::Gather {
                source: sa,
                index: ia,
                dim: da,
                axis: axa,
            },
            ExprKind::Gather {
                source: sb,
                index: ib,
                dim: db,
                axis: axb,
            },
        ) => {
            da == db
                && axa == axb
                && exprs_structurally_equal(d, *sa, *sb, depth + 1)
                && exprs_structurally_equal(d, *ia, *ib, depth + 1)
        }
        (
            ExprKind::Call {
                kernel: ka,
                args: aa,
            },
            ExprKind::Call {
                kernel: kb,
                args: ab,
            },
        ) => {
            ka == kb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab)
                    .all(|(&ca, &cb)| exprs_structurally_equal(d, ca, cb, depth + 1))
        }
        _ => expr_kind_bits_eq(&na.kind, &nb.kind),
    }
}

fn unwrap_pruned_det(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_det_set: &BTreeSet<VarId>,
    depth: usize,
) -> ExprId {
    if depth > 16 {
        return expr;
    }
    if let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && pruned_det_set.contains(vid)
        && let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
    {
        return unwrap_pruned_det(d, init, pruned_det_set, depth + 1);
    }
    expr
}

#[allow(clippy::too_many_arguments)]
fn leaf_matches_dynamic_term(
    d: &Density<Constrained>,
    leaf_expr: ExprId,
    leaf_neg: bool,
    obs_dim: Option<DimId>,
    ev: &crate::cert::DynamicBlockVarWitness,
    term: &DynamicBlockLinearTermWitness,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    if leaf_neg != term.negate {
        return false;
    }
    let core = unwrap_pruned_det(d, leaf_expr, pruned_det_set, 0);
    // Split optional outer multiplication `scale * inner` or `inner * scale` (also handles
    // `Gather(Mul(scale, x), idx)` when `u = lam * z` was a pruned det var).
    match term.scale {
        None => inner_matches_dynamic_access(d, core, obs_dim, ev, &term.access, pruned_det_set),
        Some(expected_scale) => {
            // Case 1: direct `Mul(a, b)` where one side equals `expected_scale` and the other
            // matches `term.access`.
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(core).map(|n| &n.kind)
                && args.len() == 2
            {
                let lhs_scale = exprs_structurally_equal(d, args[0], expected_scale, 0)
                    && inner_matches_dynamic_access(
                        d,
                        args[1],
                        obs_dim,
                        ev,
                        &term.access,
                        pruned_det_set,
                    );
                let rhs_scale = exprs_structurally_equal(d, args[1], expected_scale, 0)
                    && inner_matches_dynamic_access(
                        d,
                        args[0],
                        obs_dim,
                        ev,
                        &term.access,
                        pruned_det_set,
                    );
                if lhs_scale || rhs_scale {
                    return true;
                }
            }
            // Case 2: `Gather { source: Ref(det_var), index, .. }` where `det_var = expected_scale * x`
            // (with scalar `expected_scale`).
            if let Some(ExprKind::Gather { source, index, .. }) = d.exprs.get(core).map(|n| &n.kind)
            {
                let src_inner = unwrap_pruned_det(d, *source, pruned_det_set, 0);
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                }) = d.exprs.get(src_inner).map(|n| &n.kind)
                    && args.len() == 2
                {
                    let (scale_arg, vec_arg) =
                        if exprs_structurally_equal(d, args[0], expected_scale, 0) {
                            (args[0], args[1])
                        } else if exprs_structurally_equal(d, args[1], expected_scale, 0) {
                            (args[1], args[0])
                        } else {
                            return false;
                        };
                    let _ = scale_arg;
                    if is_direct_var_ref(d, vec_arg, ev.var_id) {
                        return gather_index_matches_access(d, *index, obs_dim, &term.access);
                    }
                }
            }
            false
        }
    }
}

fn gather_index_matches_access(
    d: &Density<Constrained>,
    index: ExprId,
    obs_dim: Option<DimId>,
    access: &DynamicBlockTermAccess,
) -> bool {
    let Some(odim) = obs_dim else {
        return false;
    };
    match *access {
        DynamicBlockTermAccess::DirectPlate => {
            matches!(
                d.exprs.get(index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(dim),
                    ..
                }) if *dim == odim
            )
        }
        DynamicBlockTermAccess::IndexedMap { index_map_var } => {
            is_plate_gather(d, index, index_map_var, odim)
        }
        DynamicBlockTermAccess::Scalar | DynamicBlockTermAccess::MatVecDot { .. } => false,
    }
}

fn inner_matches_dynamic_access(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: Option<DimId>,
    ev: &crate::cert::DynamicBlockVarWitness,
    access: &DynamicBlockTermAccess,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    let inner = unwrap_pruned_det(d, expr, pruned_det_set, 0);
    match *access {
        DynamicBlockTermAccess::Scalar => is_direct_var_ref(d, inner, ev.var_id),
        DynamicBlockTermAccess::DirectPlate => {
            let Some(odim) = obs_dim else {
                return false;
            };
            is_plate_gather(d, inner, ev.var_id, odim)
        }
        DynamicBlockTermAccess::IndexedMap { index_map_var } => {
            let Some(odim) = obs_dim else {
                return false;
            };
            matches!(
                d.exprs.get(inner).map(|n| &n.kind),
                Some(ExprKind::Gather { source, index, .. })
                    if is_direct_var_ref(d, *source, ev.var_id)
                        && is_plate_gather(d, *index, index_map_var, odim)
            )
        }
        DynamicBlockTermAccess::MatVecDot {
            design_var,
            per_coord_scale,
        } => {
            let Some(odim) = obs_dim else {
                return false;
            };
            // Pattern A: `dot(X[i], vec)` or `dot(vec, X[i])` where `vec` is `x` or `per_coord_scale * x`.
            if let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(inner).map(|n| &n.kind)
                && inputs.len() == 2
                && output.is_empty()
                && inputs[0].1.len() == 1
                && inputs[1].1.len() == 1
                && inputs[0].1[0] == inputs[1].1[0]
            {
                let (a, b) = (inputs[0].0, inputs[1].0);
                let a_is_x = is_plate_gather(d, a, design_var, odim);
                let b_is_x = is_plate_gather(d, b, design_var, odim);
                if a_is_x
                    && vec_matches_scaled_var(d, b, ev.var_id, per_coord_scale, pruned_det_set)
                {
                    return true;
                }
                if b_is_x
                    && vec_matches_scaled_var(d, a, ev.var_id, per_coord_scale, pruned_det_set)
                {
                    return true;
                }
            }
            // Pattern B: `(X @ vec)[i]` (`Gather { source: Contract(X, vec), index: PlateIndex(odim) }`).
            if let Some(ExprKind::Gather { source, index, .. }) =
                d.exprs.get(inner).map(|n| &n.kind)
                && matches!(
                    d.exprs.get(*index).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::PlateIndex(dim),
                        ..
                    }) if *dim == odim
                )
            {
                let src = unwrap_pruned_det(d, *source, pruned_det_set, 0);
                if let Some(ExprKind::Contract { inputs, output }) =
                    d.exprs.get(src).map(|n| &n.kind)
                    && inputs.len() == 2
                    && output.as_slice() == [0]
                    && inputs[0].1.as_slice() == [0, 1]
                    && inputs[1].1.as_slice() == [1]
                {
                    return is_direct_var_ref(d, inputs[0].0, design_var)
                        && vec_matches_scaled_var(
                            d,
                            inputs[1].0,
                            ev.var_id,
                            per_coord_scale,
                            pruned_det_set,
                        );
                }
            }
            false
        }
    }
}

fn vec_matches_scaled_var(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    per_coord_scale: Option<ExprId>,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    let inner = unwrap_pruned_det(d, expr, pruned_det_set, 0);
    match per_coord_scale {
        None => is_direct_var_ref(d, inner, var_id),
        Some(expected_pcs) => {
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(inner).map(|n| &n.kind)
                && args.len() == 2
            {
                return (exprs_structurally_equal(d, args[0], expected_pcs, 0)
                    && is_direct_var_ref(d, args[1], var_id))
                    || (exprs_structurally_equal(d, args[1], expected_pcs, 0)
                        && is_direct_var_ref(d, args[0], var_id));
            }
            false
        }
    }
}

fn resolve_det_expr_acyclic(d: &Density<Constrained>, mut expr: ExprId) -> Option<ExprId> {
    let mut visited = Vec::new();
    for _ in 0..32 {
        let node = d.exprs.get(expr)?;
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return Some(expr);
        };
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            return Some(expr);
        };
        if visited.contains(vid) {
            return None;
        }
        visited.push(*vid);
        expr = init;
    }
    None
}

fn expr_has_free_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        bound: &mut Vec<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return true;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => !bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let has = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, bound, visited));
                visited.pop();
                has
            }
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } => args.iter().any(|&a| walk(d, a, bound, visited)),
            ExprKind::Call { kernel, args } => {
                args.iter().any(|&a| walk(d, a, bound, visited))
                    || numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_some_and(|ode| walk(d, ode.rhs, bound, visited))
                    || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_some_and(|alg| walk(d, alg.residual, bound, visited))
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, bound, visited) || walk(d, *index, bound, visited)
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound.len();
                bound.extend_from_slice(dims);
                let has = walk(d, *arg, bound, visited);
                bound.truncate(prev);
                has
            }
            ExprKind::Contract { inputs, .. } => {
                inputs.iter().any(|&(e, _)| walk(d, e, bound, visited))
            }
            ExprKind::LinOp(op) => {
                let mut exprs = Vec::new();
                op.collect_exprs(&mut exprs);
                exprs.into_iter().any(|e| walk(d, e, bound, visited))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                if walk(d, *init, bound, visited) {
                    return true;
                }
                bound.push(*seq_dim);
                let has = walk(d, *body, bound, visited);
                bound.pop();
                has
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, &mut bound, &mut visited)
}

fn dense_gp_expr_dims(d: &Density<Constrained>, expr: ExprId) -> Option<Vec<DimId>> {
    let mut visited = Vec::new();
    dense_gp_expr_dims_inner(d, expr, &mut visited)
}

fn dense_gp_expr_dims_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
) -> Option<Vec<DimId>> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .chain(&d.deterministic_vars)
                .find(|v| v.id == *vid)
            {
                return Some(v.ty.dims.clone());
            }
            if visited.contains(vid) {
                return None;
            }
            visited.push(*vid);
            let res = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
                .and_then(|init| dense_gp_expr_dims_inner(d, init, visited));
            visited.pop();
            res
        }
        ExprKind::Atom { dims, .. } => Some(dims.clone()),
        ExprKind::Gather { source, dim, .. } => {
            let mut dims = dense_gp_expr_dims_inner(d, *source, visited)?;
            if let Some(pos) = dims.iter().position(|&x| x == *dim) {
                dims.remove(pos);
            }
            Some(dims)
        }
        ExprKind::Map { op, args } => {
            if let MapOp::Expand(dim) = op {
                let mut dims = dense_gp_expr_dims_inner(d, *args.first()?, visited)?;
                if !dims.contains(dim) {
                    dims.push(*dim);
                }
                return Some(dims);
            }
            let mut best = Vec::new();
            for &a in args {
                let ad = dense_gp_expr_dims_inner(d, a, visited)?;
                if ad.len() > best.len() {
                    best = ad;
                }
            }
            Some(best)
        }
        ExprKind::LinOp(op) => op.primary_dim().map(|dim| vec![dim, dim]),
        _ => None,
    }
}

/// Checks that `expr` is strictly positive, finite, scalar (`dims == []`), and `Stage::Data` /
/// `Stage::Static` (independent of all `state_vars`).
fn is_strictly_positive_scalar_data_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } => return dims.is_empty() && *v > 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } => return dims.is_empty() && *v > 0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } => {
                if !dims.is_empty() || d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    return dv.ty.dtype == Dtype::Real
                        && dv.ty.dims.is_empty()
                        && matches!(dv.ty.stage, Stage::Static | Stage::Data)
                        && var_has_nonneg_lower_support(d, *vid);
                }
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
                    return false;
                };
                if !matches!(det.ty.stage, Stage::Static | Stage::Data) || !det.ty.dims.is_empty() {
                    return false;
                }
                let Some(init) = det.init else {
                    return false;
                };
                cur = init;
            }
            _ => return false,
        }
    }
    false
}

/// Checks that `expr` is strictly `Stage::Data` / `Stage::Static` with `Dtype::Real` and
/// shape `[latent_dim]` or `[latent_dim, D]`.
fn is_data_stage_gp_inputs(d: &Density<Constrained>, expr: ExprId, latent_dim: DimId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(node) = d.exprs.get(cur) else {
            return false;
        };
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return false;
        };
        if d.state_vars.iter().any(|v| v.id == *vid) {
            return false;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
                return false;
            }
            return match dv.ty.dims.as_slice() {
                [d0] => *d0 == latent_dim,
                [d0, d1] => *d0 == latent_dim && d.dims.iter().any(|decl| decl.id == *d1),
                _ => false,
            };
        }
        if visited.contains(vid) {
            return false;
        }
        visited.push(*vid);
        let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
            return false;
        };
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return false;
        }
        let Some(init) = det.init else {
            return false;
        };
        cur = init;
    }
    false
}

/// Checks that `expr` resolves to a 1D `Stage::Data` / `Stage::Static` real vector on `[dim]`
/// (required by `KroneckerGpV010.periodicKernel_posSemidef`; 2D+ periodic kernels are indefinite).
fn is_data_stage_1d_gp_inputs(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    let mut visited = Vec::new();
    let mut cur = expr;
    for _ in 0..32 {
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) = d.exprs.get(cur).map(|n| &n.kind)
        else {
            return false;
        };
        if !dims.is_empty() {
            return false;
        }
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            return dv.ty.dtype == Dtype::Real
                && matches!(dv.ty.stage, Stage::Static | Stage::Data)
                && dv.ty.dims.as_slice() == [dim];
        }
        if visited.contains(vid) {
            return false;
        }
        visited.push(*vid);
        let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) else {
            return false;
        };
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return false;
        }
        let Some(init) = det.init else {
            return false;
        };
        cur = init;
    }
    false
}

fn is_single_var_kernel_call(
    d: &Density<Constrained>,
    expr: ExprId,
    expected_kernel: &str,
    expected_var: VarId,
) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == expected_kernel
                && args.len() == 1
                && is_direct_var_ref(d, args[0], expected_var)
    )
}

fn is_matvec_contract(
    d: &Density<Constrained>,
    expr: ExprId,
    mat_expr: ExprId,
    vec_var: VarId,
) -> bool {
    let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if inputs.len() != 2 || output.len() != 1 {
        return false;
    }
    let out_lbl = output[0];
    let check_pair = |(m_e, m_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        *m_e == mat_expr
            && is_direct_var_ref(d, *v_e, vec_var)
            && m_lbls.len() == 2
            && v_lbls.len() == 1
            && m_lbls[0] == out_lbl
            && m_lbls[1] == v_lbls[0]
            && m_lbls[0] != m_lbls[1]
    };
    check_pair(&inputs[0], &inputs[1]) || check_pair(&inputs[1], &inputs[0])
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

fn is_row_dot_contract(
    d: &Density<Constrained>,
    expr: ExprId,
    mat_expr: ExprId,
    obs_dim: DimId,
    vec_var: VarId,
) -> Option<ExprId> {
    let ExprKind::Contract { inputs, output } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if inputs.len() != 2 || !output.is_empty() {
        return None;
    }
    let check_pair = |(r_e, r_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
        if r_lbls.len() != 1 || v_lbls.len() != 1 || r_lbls[0] != v_lbls[0] {
            return None;
        }
        if !is_direct_var_ref(d, *v_e, vec_var) {
            return None;
        }
        match &d.exprs.get(*r_e)?.kind {
            ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } if *source == mat_expr && *dim == obs_dim && is_scalar_gather_index(d, *index, 0) => {
                Some(*index)
            }
            _ => None,
        }
    };
    check_pair(&inputs[0], &inputs[1]).or_else(|| check_pair(&inputs[1], &inputs[0]))
}

fn is_matvec_sum_mul_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    pred_dim: DimId,
    vec_var: VarId,
) -> bool {
    let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        dims,
        arg,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if dims.as_slice() != [pred_dim] {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(*arg).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    (is_direct_var_ref(d, args[0], design_var) && is_direct_var_ref(d, args[1], vec_var))
        || (is_direct_var_ref(d, args[1], design_var) && is_direct_var_ref(d, args[0], vec_var))
}

fn is_row_sum_mul_var(
    d: &Density<Constrained>,
    expr: ExprId,
    design_var: VarId,
    obs_dim: DimId,
    pred_dim: DimId,
    vec_var: VarId,
) -> Option<ExprId> {
    let ExprKind::Reduce {
        op: ReduceOp::Sum,
        dims,
        arg,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dims.as_slice() != [pred_dim] {
        return None;
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args,
    } = &d.exprs.get(*arg)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let check_pair = |r_e: ExprId, v_e: ExprId| -> Option<ExprId> {
        if !is_direct_var_ref(d, v_e, vec_var) {
            return None;
        }
        match &d.exprs.get(r_e)?.kind {
            ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } if is_direct_var_ref(d, *source, design_var)
                && *dim == obs_dim
                && is_scalar_gather_index(d, *index, 0) =>
            {
                Some(*index)
            }
            _ => None,
        }
    };
    check_pair(args[0], args[1]).or_else(|| check_pair(args[1], args[0]))
}

/// Checks that `post_e` equals `pre_e` modulo exact replacement of every `(k -> v)` in `subst`.
fn exprs_match_with_subst(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    subst: &BTreeMap<ExprId, ExprId>,
) -> bool {
    if let Some(&expected_post) = subst.get(&pre_e) {
        return post_e == expected_post;
    }
    if pre_e == post_e && pre.exprs.get(pre_e).is_some() {
        return true;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let (Some(pre_ch), Some(post_ch)) = (zip_expr_children(&pre_n.kind, &post_n.kind), Some(true))
    else {
        return false;
    };
    let _ = post_ch;
    pre_ch
        .into_iter()
        .all(|(a, b)| exprs_match_with_subst(pre, post, a, b, subst))
}

fn modifiers_match_with_fn(
    m1: Option<&DistModifier>,
    m2: Option<&DistModifier>,
    check: &dyn Fn(ExprId, ExprId) -> bool,
) -> bool {
    match (m1, m2) {
        (None, None) => true,
        (Some(DistModifier::Trunc(b1)), Some(DistModifier::Trunc(b2)))
        | (Some(DistModifier::Cens(b1)), Some(DistModifier::Cens(b2))) => {
            let l_ok = match (b1.lo, b2.lo) {
                (None, None) => true,
                (Some(a), Some(b)) => check(a, b),
                _ => false,
            };
            let u_ok = match (b1.hi, b2.hi) {
                (None, None) => true,
                (Some(a), Some(b)) => check(a, b),
                _ => false,
            };
            l_ok && u_ok
        }
        (Some(DistModifier::Weight(a)), Some(DistModifier::Weight(b)))
        | (Some(DistModifier::Mi { is_missing: a }), Some(DistModifier::Mi { is_missing: b })) => {
            check(*a, *b)
        }
        (Some(DistModifier::Chain(v1)), Some(DistModifier::Chain(v2))) => {
            v1.len() == v2.len()
                && v1
                    .iter()
                    .zip(v2)
                    .all(|(x, y)| modifiers_match_with_fn(Some(x), Some(y), check))
        }
        _ => false,
    }
}

fn factors_match_with_subst(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    subst: &BTreeMap<ExprId, ExprId>,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    if !modifiers_match_with_fn(
        pre_f.modifier.as_ref(),
        post_f.modifier.as_ref(),
        &|a, b| exprs_match_with_subst(pre, post, a, b, subst),
    ) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && exprs_match_with_subst(pre, post, *v1, *v2, subst)
                && a1
                    .iter()
                    .zip(a2)
                    .all(|(&x, &y)| exprs_match_with_subst(pre, post, x, y, subst))
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => r1 == r2 && s1 == s2 && exprs_match_with_subst(pre, post, *e1, *e2, subst),
        _ => pre_f == post_f,
    }
}

/// Verifies [`THEOREM_THIN_QR`] (`NumenomicsPPL.thinQR_soundRewrite`).
#[allow(clippy::too_many_lines)]
fn verify_thin_qr(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &ThinQrWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidThinQr(msg);

    // 1. Validate `beta_var`, `design_var`, and freshness of `theta_var`.
    let beta = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.beta_var)
        .ok_or_else(|| invalid("beta_var not found in pre.state_vars".into()))?;
    if beta.kind != VarKind::Param
        || beta.ty.dtype != Dtype::Real
        || beta.ty.support != Support::Real
        || beta.ty.dims.as_slice() != [w.pred_dim]
    {
        return Err(invalid(
            "beta_var must be unconstrained Param Real[pred_dim]".into(),
        ));
    }
    let design = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.design_var)
        .ok_or_else(|| invalid("design_var not found in pre.data_vars".into()))?;
    if design.ty.dtype != Dtype::Real
        || !matches!(design.ty.stage, Stage::Static | Stage::Data)
        || design.ty.dims.as_slice() != [w.obs_dim, w.pred_dim]
    {
        return Err(invalid(
            "design_var must be Stage::Data Real[obs_dim, pred_dim]".into(),
        ));
    }
    if support_bounds_ref_var(pre, w.beta_var) {
        return Err(CertError::LeakedVariableReference(w.beta_var));
    }
    let id_exists_in_pre = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.theta_var);
    if id_exists_in_pre {
        return Err(invalid(
            "theta_var ID collides with an existing pre variable".into(),
        ));
    }

    // 2. Frame preservation and state variable replacement (`beta -> theta`).
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_theta = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.beta_var {
            if post_v.id != w.theta_var
                || post_v.kind != VarKind::Param
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.dims.as_slice() != [w.pred_dim]
                || post_v.init.is_some()
            {
                return Err(invalid(
                    "replacement state var theta must be unconstrained Param Real[pred_dim] with Stage::Param and no init".into(),
                ));
            }
            if post_v.name.trim().is_empty()
                || pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .chain(&pre.deterministic_vars)
                    .any(|v| v.name == post_v.name)
            {
                return Err(invalid(format!(
                    "theta_var name `{}` is blank or collides with an existing pre variable",
                    post_v.name
                )));
            }
            saw_theta = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_theta {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Verify `q_ast_expr` and `r_ast_inv_expr`.
    if !is_single_var_kernel_call(post, w.q_ast_expr, THIN_QR_Q_AST_KERNEL, w.design_var) {
        return Err(invalid(
            "q_ast_expr must call thin_qr.q_ast(design_var)".into(),
        ));
    }
    if !is_single_var_kernel_call(
        post,
        w.r_ast_inv_expr,
        THIN_QR_R_AST_INV_KERNEL,
        w.design_var,
    ) {
        return Err(invalid(
            "r_ast_inv_expr must call thin_qr.r_ast_inv(design_var)".into(),
        ));
    }

    // 4. Verify every rewritten site `(pre_e, post_e)` is `X @ beta -> Q_ast @ theta`,
    //    `sum(X * beta, P) -> Q_ast @ theta`, `dot(X[i], beta) -> dot(Q_ast[i], theta)`, or
    //    `sum(X[i] * beta) -> dot(Q_ast[i], theta)`.
    if w.rewritten_sites.is_empty() {
        return Err(invalid(
            "rewritten_sites must contain at least one X @ beta site".into(),
        ));
    }
    let mut subst = BTreeMap::new();
    for &(pre_e, post_e) in &w.rewritten_sites {
        let pre_design_ref = match pre.exprs.get(pre_e).map(|n| &n.kind) {
            Some(ExprKind::Contract { inputs, .. }) => inputs.iter().find_map(|&(e, _)| {
                if is_direct_var_ref(pre, e, w.design_var) {
                    Some(e)
                } else if let Some(ExprKind::Gather { source, .. }) =
                    pre.exprs.get(e).map(|n| &n.kind)
                    && is_direct_var_ref(pre, *source, w.design_var)
                {
                    Some(*source)
                } else {
                    None
                }
            }),
            _ => None,
        };
        let pre_matvec = pre_design_ref
            .is_some_and(|design_ref| is_matvec_contract(pre, pre_e, design_ref, w.beta_var))
            || is_matvec_sum_mul_var(pre, pre_e, w.design_var, w.pred_dim, w.beta_var);
        let pre_row_idx = pre_design_ref
            .and_then(|design_ref| {
                is_row_dot_contract(pre, pre_e, design_ref, w.obs_dim, w.beta_var)
            })
            .or_else(|| {
                is_row_sum_mul_var(pre, pre_e, w.design_var, w.obs_dim, w.pred_dim, w.beta_var)
            });
        let valid_matvec =
            pre_matvec && is_matvec_contract(post, post_e, w.q_ast_expr, w.theta_var);
        let valid_row_dot = match (
            pre_row_idx,
            is_row_dot_contract(post, post_e, w.q_ast_expr, w.obs_dim, w.theta_var),
        ) {
            (Some(i1), Some(i2)) => i1 == i2,
            _ => false,
        };
        if !valid_matvec && !valid_row_dot {
            return Err(invalid(format!(
                "rewritten site ({pre_e:?} -> {post_e:?}) is not a valid X @ beta -> Q_ast @ theta rewrite"
            )));
        }
        if subst.insert(pre_e, post_e).is_some() {
            return Err(invalid(format!(
                "duplicate rewritten_sites entry for {pre_e:?}"
            )));
        }
    }

    // 5. `post.deterministic_vars` preserves `pre.deterministic_vars` (modulo `subst`) and appends
    //    `beta = R_ast^{-1} @ theta`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(invalid(
            "post.deterministic_vars must equal pre plus the deterministic beta = R_ast^{-1} @ theta binding"
                .into(),
        ));
    }
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "existing deterministic variable metadata altered during thin-QR".into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b)) if exprs_match_with_subst(pre, post, a, b, &subst) => {}
            _ => {
                return Err(invalid(
                    "existing deterministic variable init altered beyond certified X @ beta substitution"
                        .into(),
                ));
            }
        }
    }
    let beta_det = post
        .deterministic_vars
        .last()
        .ok_or_else(|| invalid("missing deterministic beta reconstruction binding".into()))?;
    if beta_det.id != w.beta_var
        || beta_det.name != beta.name
        || beta_det.kind != VarKind::Deterministic
        || beta_det.ty != beta.ty
    {
        return Err(invalid(
            "deterministic beta binding must preserve original beta id, name, and type".into(),
        ));
    }
    let Some(beta_init) = beta_det.init else {
        return Err(invalid("deterministic beta binding missing init".into()));
    };
    if !is_matvec_contract(post, beta_init, w.r_ast_inv_expr, w.theta_var) {
        return Err(invalid(
            "deterministic beta binding init must equal `thin_qr.r_ast_inv(X) @ theta`".into(),
        ));
    }

    // 6. `post.factors` preserves every pre factor (modulo `subst`) and appends the fresh
    //    constant log-Jacobian potential `-sum_i ln |R_ast[i, i]|`.
    ensure_fresh_factor_id(pre, w.jacobian_factor_id, "jacobian_factor_id")?;
    if post.factors.len() != pre.factors.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for thin-QR".into(),
        ));
    }
    for pre_f in &pre.factors {
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_with_subst(pre, post, pre_f, post_f, &subst) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} altered beyond certified X @ beta substitution",
                pre_f.id
            )));
        }
    }
    let jac_f = find_factor(&post.factors, w.jacobian_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("jacobian_factor_id not found in post.factors".into())
    })?;
    match &jac_f.kind {
        FactorKind::Potential {
            expr,
            scope,
            role: PotentialRole::Raw,
        } if jac_f.plates.is_empty()
            && jac_f.modifier.is_none()
            && scope.as_slice() == [w.design_var]
            && is_single_var_kernel_call(
                post,
                *expr,
                THIN_QR_LOG_ABS_DET_INV_KERNEL,
                w.design_var,
            ) => {}
        _ => {
            return Err(invalid(
                "jacobian_factor_id must be unmodified plate-free Potential(thin_qr.log_abs_det_inv(X))"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Checks that `post_e` equals `pre_e` with every additive combination `mu + u[idx]` / `u[idx] + mu`
/// (or `mu + u` / `u + mu`) replaced by `mu_eff + u_zs[idx]` / `u_zs[idx] + mu_eff`, and that
/// neither `mu` nor `u` appears standalone anywhere.
#[allow(clippy::too_many_arguments)]
fn exprs_match_helmert_sum(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
) -> bool {
    let mut visited_odes = Vec::new();
    exprs_match_helmert_sum_inner(
        pre,
        post,
        pre_e,
        post_e,
        mu,
        u,
        mu_eff,
        u_zs,
        scale_opt,
        &mut visited_odes,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exprs_match_helmert_sum_inner(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    visited_odes: &mut Vec<u32>,
) -> bool {
    let is_u_use =
        |d: &Density<Constrained>, e: ExprId, target: VarId| -> Option<Option<(DimId, ExprId)>> {
            if is_direct_var_ref(d, e, target) {
                return Some(None);
            }
            if let Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) = d.exprs.get(e).map(|n| &n.kind)
                && is_direct_var_ref(d, *source, target)
            {
                return Some(Some((*dim, *index)));
            }
            None
        };
    let unwrap_scaled_u_zs = |e: ExprId| -> Option<ExprId> {
        match scale_opt {
            None => Some(e),
            Some(sig) => {
                let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &post.exprs.get(e)?.kind
                else {
                    return None;
                };
                if args.len() != 2 {
                    return None;
                }
                if args[0] == sig {
                    Some(args[1])
                } else if args[1] == sig {
                    Some(args[0])
                } else {
                    None
                }
            }
        }
    };

    if let (
        Some(ExprKind::Map {
            op: MapOp::Add,
            args: a1,
        }),
        Some(ExprKind::Map {
            op: MapOp::Add,
            args: a2,
        }),
    ) = (
        pre.exprs.get(pre_e).map(|n| &n.kind),
        post.exprs.get(post_e).map(|n| &n.kind),
    ) && a1.len() == 2
        && a2.len() == 2
    {
        // Check `mu + u[idx] -> mu_eff + [sigma *] u_zs[idx]` (and commuted operand orders).
        let mut check_pair = |m1: ExprId, u1: ExprId, m2: ExprId, u2: ExprId| -> bool {
            if !is_direct_var_ref(pre, m1, mu) || !is_direct_var_ref(post, m2, mu_eff) {
                return false;
            }
            let Some(u2_inner) = unwrap_scaled_u_zs(u2) else {
                return false;
            };
            match (is_u_use(pre, u1, u), is_u_use(post, u2_inner, u_zs)) {
                (Some(None), Some(None)) => true,
                (Some(Some((d1, i1))), Some(Some((d2, i2)))) => {
                    d1 == d2
                        && exprs_match_helmert_sum_inner(
                            pre,
                            post,
                            i1,
                            i2,
                            mu,
                            u,
                            mu_eff,
                            u_zs,
                            scale_opt,
                            visited_odes,
                        )
                }
                _ => false,
            }
        };
        if check_pair(a1[0], a1[1], a2[0], a2[1])
            || check_pair(a1[1], a1[0], a2[1], a2[0])
            || check_pair(a1[0], a1[1], a2[1], a2[0])
            || check_pair(a1[1], a1[0], a2[0], a2[1])
        {
            return true;
        }
    }

    // Standalone reference to `mu` or `u` outside `mu + u[...]` is FORBIDDEN!
    if is_direct_var_ref(pre, pre_e, mu) || is_direct_var_ref(pre, pre_e, u) {
        return false;
    }
    if pre_e == post_e && !expr_refs_var(pre, pre_e, mu) && !expr_refs_var(pre, pre_e, u) {
        return true;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let Some(pairs) = zip_expr_children(&pre_n.kind, &post_n.kind) else {
        return false;
    };
    if let ExprKind::Call { kernel, .. } = &pre_n.kind
        && let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
    {
        let (Some(pre_ode), Some(post_ode)) = (pre.user_ode(ode_id), post.user_ode(ode_id)) else {
            return false;
        };
        if !visited_odes.contains(&ode_id) {
            visited_odes.push(ode_id);
            let rhs_ok = exprs_match_helmert_sum_inner(
                pre,
                post,
                pre_ode.rhs,
                post_ode.rhs,
                mu,
                u,
                mu_eff,
                u_zs,
                scale_opt,
                visited_odes,
            );
            visited_odes.pop();
            if !rhs_ok {
                return false;
            }
        }
    }
    pairs.into_iter().all(|(a, b)| {
        exprs_match_helmert_sum_inner(
            pre,
            post,
            a,
            b,
            mu,
            u,
            mu_eff,
            u_zs,
            scale_opt,
            visited_odes,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn factors_match_helmert_sum(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    let check = |a, b| exprs_match_helmert_sum(pre, post, a, b, mu, u, mu_eff, u_zs, scale_opt);
    if !modifiers_match_with_fn(pre_f.modifier.as_ref(), post_f.modifier.as_ref(), &check) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && check(*v1, *v2)
                && a1.iter().zip(a2).all(|(&x, &y)| check(x, y))
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => {
            let role_leaks = matches!(
                r1,
                PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. }
                    if *target == mu || *target == u
            ) || matches!(
                r1,
                PotentialRole::Observed { is_missing, value }
                    if is_missing.is_some_and(|m| expr_refs_var(pre, m, mu) || expr_refs_var(pre, m, u))
                        || value.is_some_and(|v| expr_refs_var(pre, v, mu) || expr_refs_var(pre, v, u))
            );
            if role_leaks || r1 != r2 || !check(*e1, *e2) {
                return false;
            }
            let touches_collapsed = expr_refs_var(pre, *e1, mu)
                || expr_refs_var(pre, *e1, u)
                || s1.contains(&mu)
                || s1.contains(&u);
            if touches_collapsed {
                let mut expected_scope = Vec::new();
                collect_expr_vars(post, *e2, &mut expected_scope);
                expected_scope.sort_unstable();
                expected_scope.dedup();
                *s2 == expected_scope
            } else {
                s1 == s2
            }
        }
        _ => pre_f == post_f && !factor_refs_var(pre, pre_f, mu) && !factor_refs_var(pre, pre_f, u),
    }
}

/// Verifies [`THEOREM_HELMERT_COLLAPSE`] (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
#[allow(clippy::too_many_lines)]
fn verify_helmert_collapse(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HelmertCollapseWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidHelmertCollapse(msg);

    if w.intercept_var == w.group_var || w.mu_eff_var == w.u_zs_var {
        return Err(invalid(
            "intercept/group and mu_eff/u_zs IDs must be distinct".into(),
        ));
    }
    if w.intercept_prior_factor == w.group_prior_factor {
        return Err(invalid("prior factor IDs must be distinct".into()));
    }

    // 1. Validate `mu: real` and `u: real[plate_dim]` in `pre.state_vars`.
    let mu_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.intercept_var)
        .ok_or_else(|| invalid("intercept_var not found in pre.state_vars".into()))?;
    if mu_decl.kind != VarKind::Param
        || mu_decl.ty.dtype != Dtype::Real
        || mu_decl.ty.support != Support::Real
        || !mu_decl.ty.dims.is_empty()
    {
        return Err(invalid(
            "intercept_var must be unconstrained scalar Param Real".into(),
        ));
    }
    let u_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.group_var)
        .ok_or_else(|| invalid("group_var not found in pre.state_vars".into()))?;
    if u_decl.kind != VarKind::Param
        || u_decl.ty.dtype != Dtype::Real
        || u_decl.ty.support != Support::Real
        || u_decl.ty.dims.as_slice() != [w.plate_dim]
    {
        return Err(invalid(
            "group_var must be unconstrained Param Real[plate_dim]".into(),
        ));
    }
    if support_bounds_ref_var(pre, w.intercept_var) || support_bounds_ref_var(pre, w.group_var) {
        return Err(invalid(
            "intercept_var or group_var is referenced in support bounds".into(),
        ));
    }

    // 2. Verify fresh IDs for `mu_eff_var` and `u_zs_var`.
    for &(label, vid) in &[("mu_eff_var", w.mu_eff_var), ("u_zs_var", w.u_zs_var)] {
        if pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .chain(&pre.deterministic_vars)
            .any(|v| v.id == vid)
        {
            return Err(invalid(format!("{label} ID collides with pre variable")));
        }
    }

    // 3. Verify Gaussian priors `mu ~ normal(mu_0, tau_0)` and `u[g] ~ normal(0, sigma)`.
    let mu_prior = find_factor(&pre.factors, w.intercept_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("intercept prior factor not found".into()))?;
    match &mu_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if mu_prior.modifier.is_none()
            && mu_prior.plates.is_empty()
            && args.as_slice() == [w.mu_0, w.tau_0]
            && is_direct_var_ref(pre, *value, w.intercept_var) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "intercept prior must be unmodified plate-free Latent Normal(mu_0, tau_0)".into(),
            ));
        }
    }
    let u_prior = find_factor(&pre.factors, w.group_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("group prior factor not found".into()))?;
    match &u_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if u_prior.modifier.is_none()
            && u_prior.plates.as_slice() == [w.plate_dim]
            && args.len() == 2
            && is_const_real_val(pre, args[0], 0.0)
            && args[1] == w.sigma
            && is_plate_gather(pre, *value, w.group_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "group prior must be unmodified plated Latent Normal(0, sigma) on group_var".into(),
            ));
        }
    }

    // 4. Acyclicity, plate-freeness, and algebraic positivity of `tau_0` and `sigma`.
    for &e in &[w.mu_0, w.tau_0, w.sigma] {
        if expr_refs_var(pre, e, w.intercept_var)
            || expr_refs_var(pre, e, w.group_var)
            || expr_has_free_plate_index(pre, e)
        {
            return Err(invalid(
                "prior hyperparameters (mu_0, tau_0, sigma) must be plate-free and independent of mu, u"
                    .into(),
            ));
        }
    }
    if !is_algebraically_positive(pre, w.tau_0) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.tau_0));
    }
    if !is_algebraically_positive(pre, w.sigma) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.sigma));
    }

    // 5. Frame preservation & `post.state_vars` replacement.
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut mu_eff_name: Option<&str> = None;
    let mut u_zs_name: Option<&str> = None;
    let pre_names: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.intercept_var {
            if post_v.id != w.mu_eff_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.stage != Stage::Param
                || !post_v.ty.dims.is_empty()
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid("invalid mu_eff replacement state variable".into()));
            }
            mu_eff_name = Some(post_v.name.as_str());
        } else if pre_v.id == w.group_var {
            if post_v.id != w.u_zs_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::ZeroSum(w.plate_dim)
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims.as_slice() != [w.plate_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid(
                    "invalid u_zs replacement state variable (must have Support::ZeroSum(plate_dim))"
                        .into(),
                ));
            }
            u_zs_name = Some(post_v.name.as_str());
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    let (Some(mu_eff_name), Some(u_zs_name)) = (mu_eff_name, u_zs_name) else {
        return Err(CertError::SurvivingStateMismatch);
    };
    if mu_eff_name == u_zs_name {
        return Err(invalid(format!(
            "mu_eff and u_zs must have distinct names, got duplicate `{mu_eff_name}`"
        )));
    }

    // 6. Verify user ODEs, deterministic variables, and surviving factors never leak deleted
    //    `mu` or `u`, and only use them via combined `mu + u[...]`.
    for ode in &pre.user_odes {
        if expr_refs_var(pre, ode.rhs, w.intercept_var) || expr_refs_var(pre, ode.rhs, w.group_var)
        {
            return Err(invalid(
                "user ODE RHS references collapsed intercept or group variable".into(),
            ));
        }
    }
    for ode in &post.user_odes {
        if expr_refs_var(post, ode.rhs, w.intercept_var)
            || expr_refs_var(post, ode.rhs, w.group_var)
        {
            return Err(invalid(
                "post user ODE RHS references deleted intercept or group variable".into(),
            ));
        }
    }
    for alg in &pre.user_algebras {
        if expr_refs_var(pre, alg.residual, w.intercept_var)
            || expr_refs_var(pre, alg.residual, w.group_var)
        {
            return Err(invalid(
                "user algebra residual references collapsed intercept or group variable".into(),
            ));
        }
    }
    for alg in &post.user_algebras {
        if expr_refs_var(post, alg.residual, w.intercept_var)
            || expr_refs_var(post, alg.residual, w.group_var)
        {
            return Err(invalid(
                "post user algebra residual references deleted intercept or group variable".into(),
            ));
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid(
            "deterministic_vars count must be preserved by Helmert collapse".into(),
        ));
    }
    let scale_opt = w.non_centered_zs.then_some(w.sigma);
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "deterministic variable metadata altered during Helmert collapse".into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b))
                if exprs_match_helmert_sum(
                    pre,
                    post,
                    a,
                    b,
                    w.intercept_var,
                    w.group_var,
                    w.mu_eff_var,
                    w.u_zs_var,
                    scale_opt,
                ) => {}
            _ => {
                return Err(invalid(
                    "deterministic variable uses mu or u outside combined mu + u[...] sum".into(),
                ));
            }
        }
    }

    ensure_fresh_factor_id(pre, w.collapsed_prior_factor, "collapsed_prior_factor")?;
    if post.factors.len() != pre.factors.len() - 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Helmert collapse".into(),
        ));
    }
    for pre_f in &pre.factors {
        if pre_f.id == w.intercept_prior_factor || pre_f.id == w.group_prior_factor {
            continue;
        }
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_helmert_sum(
            pre,
            post,
            pre_f,
            post_f,
            w.intercept_var,
            w.group_var,
            w.mu_eff_var,
            w.u_zs_var,
            scale_opt,
        ) {
            return Err(invalid(format!(
                "factor {:?} uses mu or u outside combined mu + u[...] sum",
                pre_f.id
            )));
        }
    }

    let collapsed_f = find_factor(&post.factors, w.collapsed_prior_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("collapsed_prior_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.mu_eff_var, w.u_zs_var];
    collect_expr_vars(pre, w.mu_0, &mut expected_scope);
    collect_expr_vars(pre, w.tau_0, &mut expected_scope);
    collect_expr_vars(pre, w.sigma, &mut expected_scope);
    let expr = extract_raw_marginal_potential(collapsed_f, expected_scope, "Helmert collapse")?;
    let valid_call = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == HELMERT_COLLAPSED_PRIOR_KERNEL
                && ((w.non_centered_zs && args.len() == 6 && is_const_real_val(post, args[5], 1.0))
                    || (!w.non_centered_zs && args.len() == 5))
                && is_direct_var_ref(post, args[0], w.mu_eff_var)
                && is_direct_var_ref(post, args[1], w.u_zs_var)
                && args[2] == w.mu_0
                && args[3] == w.tau_0
                && args[4] == w.sigma
    );
    if !valid_call {
        return Err(invalid(
            "collapsed_prior_factor must call helmert.intercept_mean_prior(mu_eff, u_zs, mu_0, tau_0, sigma)"
                .into(),
        ));
    }

    Ok(())
}

fn is_scalar_expr_in_density(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom { atom, dims } => {
            if !dims.is_empty() {
                return false;
            }
            match atom {
                Atom::Const(_) | Atom::PlateIndex(_) => true,
                Atom::Ref(vid) => d
                    .state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty()),
                Atom::Fill { .. } => false,
            }
        }
        ExprKind::Map { args, .. } => args.iter().all(|&a| is_scalar_expr_in_density(d, a)),
        _ => false,
    }
}

fn is_sum_of_var_over_dim(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Reduce {
            op: ReduceOp::Sum,
            arg,
            dims,
        }) if dims.as_slice() == [plate_dim] && is_direct_var_ref(d, *arg, u)
    )
}

fn is_plate_dim_len_expr(d: &Density<Constrained>, expr: ExprId, plate_dim: DimId) -> bool {
    let Some(dim_decl) = d.dims.iter().find(|dim| dim.id == plate_dim) else {
        return false;
    };
    if let numenomics_model::Size::Static(k) = dim_decl.size
        && k >= 2
    {
        #[allow(clippy::cast_precision_loss)]
        let kf = k as f64;
        if is_const_real_val(d, expr, kf) {
            return true;
        }
    }
    if let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && dims.as_slice() == [plate_dim]
        && matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(v),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim] && v.to_bits() == 1.0_f64.to_bits()
        )
    {
        return true;
    }
    if let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && dims.as_slice() == [plate_dim]
        && matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Int(1),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim]
        )
    {
        return true;
    }
    false
}

fn is_mean_of_var_over_dim(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            arg,
            dims,
        } => dims.as_slice() == [plate_dim] && is_direct_var_ref(d, *arg, u),
        ExprKind::Map {
            op: MapOp::Div,
            args,
        } if args.len() == 2 => {
            is_sum_of_var_over_dim(d, args[0], u, plate_dim)
                && is_plate_dim_len_expr(d, args[1], plate_dim)
        }
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let is_inv_k = |e: ExprId| -> bool {
                matches!(
                    d.exprs.get(e).map(|n| &n.kind),
                    Some(ExprKind::Map {
                        op: MapOp::Div,
                        args: da,
                    }) if da.len() == 2
                        && is_const_real_val(d, da[0], 1.0)
                        && is_plate_dim_len_expr(d, da[1], plate_dim)
                )
            };
            (is_sum_of_var_over_dim(d, args[0], u, plate_dim) && is_inv_k(args[1]))
                || (is_sum_of_var_over_dim(d, args[1], u, plate_dim) && is_inv_k(args[0]))
        }
        _ => false,
    }
}

/// Extracts `(opt_gather_index, is_negated)` if `expr` is `u - mean(u)`, `u[idx] - mean(u)`,
/// `u + (-mean(u))`, `(-mean(u)) + u`, or negated `mean(u) - u[idx]`.
#[allow(clippy::option_option)]
fn extract_centered_diff_node(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> Option<(Option<ExprId>, bool)> {
    let is_u_or_gather = |e: ExprId| -> Option<Option<ExprId>> {
        if is_direct_var_ref(d, e, u) {
            return Some(None);
        }
        if let Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) = d.exprs.get(e).map(|n| &n.kind)
            && *dim == plate_dim
            && is_direct_var_ref(d, *source, u)
        {
            return Some(Some(*index));
        }
        None
    };
    let is_neg_mean = |e: ExprId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Neg,
                args,
            }) if args.len() == 1 && is_mean_of_var_over_dim(d, args[0], u, plate_dim)
        )
    };
    match &d.exprs.get(expr)?.kind {
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            if let Some(idx_opt) = is_u_or_gather(args[0])
                && is_mean_of_var_over_dim(d, args[1], u, plate_dim)
            {
                return Some((idx_opt, false));
            }
            if is_mean_of_var_over_dim(d, args[0], u, plate_dim)
                && let Some(idx_opt) = is_u_or_gather(args[1])
            {
                return Some((idx_opt, true));
            }
            None
        }
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            if let Some(idx_opt) = is_u_or_gather(args[0])
                && is_neg_mean(args[1])
            {
                return Some((idx_opt, false));
            }
            if is_neg_mean(args[0])
                && let Some(idx_opt) = is_u_or_gather(args[1])
            {
                return Some((idx_opt, false));
            }
            None
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn exprs_match_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
) -> bool {
    let mut visited_odes = Vec::new();
    exprs_match_helmert_zero_mean_inner(
        pre,
        post,
        pre_e,
        post_e,
        u,
        plate_dim,
        u_zs,
        scale_opt,
        saw_centered,
        &mut visited_odes,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exprs_match_helmert_zero_mean_inner(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
    visited_odes: &mut Vec<u32>,
) -> bool {
    let unwrap_scaled_u_zs = |e: ExprId| -> Option<ExprId> {
        match scale_opt {
            None => Some(e),
            Some(sig) => {
                let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &post.exprs.get(e)?.kind
                else {
                    return None;
                };
                if args.len() != 2 {
                    return None;
                }
                if args[0] == sig {
                    Some(args[1])
                } else if args[1] == sig {
                    Some(args[0])
                } else {
                    None
                }
            }
        }
    };

    if let Some((idx_opt, is_negated)) = extract_centered_diff_node(pre, pre_e, u, plate_dim) {
        let target_post = if is_negated {
            let Some(ExprKind::Map {
                op: MapOp::Neg,
                args,
            }) = post.exprs.get(post_e).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 1 {
                return false;
            }
            args[0]
        } else {
            post_e
        };
        let Some(u2_inner) = unwrap_scaled_u_zs(target_post) else {
            return false;
        };
        let matched = match idx_opt {
            None => is_direct_var_ref(post, u2_inner, u_zs),
            Some(i1) => match post.exprs.get(u2_inner).map(|n| &n.kind) {
                Some(ExprKind::Gather {
                    source,
                    dim,
                    axis: 0,
                    index: i2,
                }) if *dim == plate_dim && is_direct_var_ref(post, *source, u_zs) => {
                    exprs_match_helmert_zero_mean_inner(
                        pre,
                        post,
                        i1,
                        *i2,
                        u,
                        plate_dim,
                        u_zs,
                        scale_opt,
                        saw_centered,
                        visited_odes,
                    )
                }
                _ => false,
            },
        };
        if matched {
            *saw_centered = true;
        }
        return matched;
    }

    // Standalone reference to `u` (or stray `u_zs`) outside `u - mean(u)` is FORBIDDEN,
    // strictly by `VarId` regardless of `dims` metadata!
    let is_any_var_ref = |d: &Density<Constrained>, e: ExprId, target: VarId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                ..
            }) if *v == target
        )
    };
    if is_any_var_ref(pre, pre_e, u)
        || is_any_var_ref(post, post_e, u)
        || is_any_var_ref(post, post_e, u_zs)
    {
        return false;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let Some(pairs) = zip_expr_children(&pre_n.kind, &post_n.kind) else {
        return false;
    };
    if let ExprKind::Call { kernel, .. } = &pre_n.kind
        && let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
    {
        let (Some(pre_ode), Some(post_ode)) = (pre.user_ode(ode_id), post.user_ode(ode_id)) else {
            return false;
        };
        if !visited_odes.contains(&ode_id) {
            visited_odes.push(ode_id);
            let rhs_ok = exprs_match_helmert_zero_mean_inner(
                pre,
                post,
                pre_ode.rhs,
                post_ode.rhs,
                u,
                plate_dim,
                u_zs,
                scale_opt,
                saw_centered,
                visited_odes,
            );
            visited_odes.pop();
            if !rhs_ok {
                return false;
            }
        }
    }
    pairs.into_iter().all(|(a, b)| {
        exprs_match_helmert_zero_mean_inner(
            pre,
            post,
            a,
            b,
            u,
            plate_dim,
            u_zs,
            scale_opt,
            saw_centered,
            visited_odes,
        )
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn factors_match_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    let mut check_mod = |a, b| {
        exprs_match_helmert_zero_mean(pre, post, a, b, u, plate_dim, u_zs, scale_opt, saw_centered)
    };
    if !modifiers_match_with_fn_mut(
        pre_f.modifier.as_ref(),
        post_f.modifier.as_ref(),
        &mut check_mod,
    ) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    *v1,
                    *v2,
                    u,
                    plate_dim,
                    u_zs,
                    scale_opt,
                    saw_centered,
                )
                && a1.iter().zip(a2).all(|(&x, &y)| {
                    exprs_match_helmert_zero_mean(
                        pre,
                        post,
                        x,
                        y,
                        u,
                        plate_dim,
                        u_zs,
                        scale_opt,
                        saw_centered,
                    )
                })
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => {
            let role_leaks = matches!(
                r1,
                PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. }
                    if *target == u
            ) || matches!(
                r1,
                PotentialRole::Observed { is_missing, value }
                    if is_missing.is_some_and(|m| expr_refs_var(pre, m, u))
                        || value.is_some_and(|v| expr_refs_var(pre, v, u))
            );
            if role_leaks
                || r1 != r2
                || !exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    *e1,
                    *e2,
                    u,
                    plate_dim,
                    u_zs,
                    scale_opt,
                    saw_centered,
                )
            {
                return false;
            }
            let touches_collapsed = expr_refs_var(pre, *e1, u) || s1.contains(&u);
            if touches_collapsed {
                let mut expected_scope = Vec::new();
                collect_expr_vars(post, *e2, &mut expected_scope);
                expected_scope.sort_unstable();
                expected_scope.dedup();
                *s2 == expected_scope
            } else {
                s1 == s2
            }
        }
        _ => pre_f == post_f && !factor_refs_var(pre, pre_f, u),
    }
}

fn modifiers_match_with_fn_mut(
    pre_m: Option<&DistModifier>,
    post_m: Option<&DistModifier>,
    check: &mut impl FnMut(ExprId, ExprId) -> bool,
) -> bool {
    match (pre_m, post_m) {
        (None, None) => true,
        (Some(DistModifier::Trunc(a)), Some(DistModifier::Trunc(b)))
        | (Some(DistModifier::Cens(a)), Some(DistModifier::Cens(b))) => {
            let lo_ok = match (a.lo, b.lo) {
                (None, None) => true,
                (Some(x), Some(y)) => check(x, y),
                _ => false,
            };
            let hi_ok = match (a.hi, b.hi) {
                (None, None) => true,
                (Some(x), Some(y)) => check(x, y),
                _ => false,
            };
            lo_ok && hi_ok
        }
        (Some(DistModifier::Weight(a)), Some(DistModifier::Weight(b)))
        | (Some(DistModifier::Mi { is_missing: a }), Some(DistModifier::Mi { is_missing: b })) => {
            check(*a, *b)
        }
        (Some(DistModifier::Chain(a)), Some(DistModifier::Chain(b))) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| modifiers_match_with_fn_mut(Some(x), Some(y), check))
        }
        _ => false,
    }
}

/// Verifies [`THEOREM_HELMERT_ZERO_MEAN`] (`NumenomicsPPL.helmert_isoGaussian_factorization`).
#[allow(clippy::too_many_lines)]
fn verify_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HelmertZeroMeanWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidHelmertZeroMean(msg);

    // 1. Validate `u: real[plate_dim]` in `pre.state_vars` and `plate_dim` cardinality.
    let u_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.group_var)
        .ok_or_else(|| invalid("group_var not found in pre.state_vars".into()))?;
    if u_decl.kind != VarKind::Param
        || u_decl.ty.dtype != Dtype::Real
        || u_decl.ty.support != Support::Real
        || u_decl.ty.dims.as_slice() != [w.plate_dim]
    {
        return Err(invalid(
            "group_var must be unconstrained Param Real[plate_dim]".into(),
        ));
    }
    let plate_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.plate_dim)
        .ok_or_else(|| invalid("plate_dim not found in pre.dims".into()))?;
    if let numenomics_model::Size::Static(k) = plate_decl.size
        && k < 2
    {
        return Err(invalid(format!(
            "plate_dim `{}` static size {k} < 2 (Helmert zero-mean elimination requires K >= 2)",
            plate_decl.name
        )));
    }
    if support_bounds_ref_var(pre, w.group_var) {
        return Err(invalid("group_var is referenced in support bounds".into()));
    }

    // 2. Verify fresh ID for `u_zs_var`.
    if pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.u_zs_var)
    {
        return Err(invalid("u_zs_var ID collides with pre variable".into()));
    }

    // 3. Verify isotropic zero-mean Gaussian prior `u[g] ~ normal(0, sigma)`.
    let u_prior = find_factor(&pre.factors, w.group_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("group prior factor not found".into()))?;
    match &u_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if u_prior.modifier.is_none()
            && u_prior.plates.as_slice() == [w.plate_dim]
            && args.len() == 2
            && is_const_real_val(pre, args[0], 0.0)
            && args[1] == w.sigma
            && is_plate_gather(pre, *value, w.group_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "group prior must be unmodified plated Latent Normal(0, sigma) on group_var".into(),
            ));
        }
    }

    // 4. Scalar, plate-free, acyclic, and algebraically positive `sigma`.
    if expr_refs_var(pre, w.sigma, w.group_var)
        || expr_has_free_plate_index(pre, w.sigma)
        || !is_scalar_expr_in_density(pre, w.sigma)
    {
        return Err(invalid(
            "prior scale sigma must be scalar, plate-free, and independent of group_var".into(),
        ));
    }
    if !is_algebraically_positive(pre, w.sigma) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.sigma));
    }

    // 5. Frame preservation & `post.state_vars` replacement.
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let pre_names: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    let mut found_u_zs = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.group_var {
            if post_v.id != w.u_zs_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::ZeroSum(w.plate_dim)
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims.as_slice() != [w.plate_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid(
                    "invalid u_zs replacement state variable (must have Support::ZeroSum(plate_dim))"
                        .into(),
                ));
            }
            found_u_zs = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !found_u_zs {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 6. Verify user ODEs, deterministic variables, and surviving factors never leak deleted `u`
    //    and only reference `u` strictly through centered `u - mean(u)`.
    for ode in &pre.user_odes {
        if expr_refs_var(pre, ode.rhs, w.group_var) {
            return Err(invalid(
                "user ODE RHS references collapsed zero-mean group variable".into(),
            ));
        }
    }
    for ode in &post.user_odes {
        if expr_refs_var(post, ode.rhs, w.group_var) {
            return Err(invalid(
                "post user ODE RHS references deleted zero-mean group variable".into(),
            ));
        }
    }
    for alg in &pre.user_algebras {
        if expr_refs_var(pre, alg.residual, w.group_var) {
            return Err(invalid(
                "user algebra residual references collapsed zero-mean group variable".into(),
            ));
        }
    }
    for alg in &post.user_algebras {
        if expr_refs_var(post, alg.residual, w.group_var) {
            return Err(invalid(
                "post user algebra residual references deleted zero-mean group variable".into(),
            ));
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid(
            "deterministic_vars count must be preserved by Helmert zero-mean elimination".into(),
        ));
    }
    let scale_opt = w.non_centered_zs.then_some(w.sigma);
    let mut saw_centered = false;
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "deterministic variable metadata altered during Helmert zero-mean elimination"
                    .into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b))
                if exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    a,
                    b,
                    w.group_var,
                    w.plate_dim,
                    w.u_zs_var,
                    scale_opt,
                    &mut saw_centered,
                ) => {}
            _ => {
                return Err(invalid(
                    "deterministic variable uses group_var outside centered `u - mean(u)`".into(),
                ));
            }
        }
    }

    ensure_fresh_factor_id(pre, w.collapsed_prior_factor, "collapsed_prior_factor")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Helmert zero-mean elimination".into(),
        ));
    }
    for pre_f in &pre.factors {
        if pre_f.id == w.group_prior_factor {
            continue;
        }
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_helmert_zero_mean(
            pre,
            post,
            pre_f,
            post_f,
            w.group_var,
            w.plate_dim,
            w.u_zs_var,
            scale_opt,
            &mut saw_centered,
        ) {
            return Err(invalid(format!(
                "factor {:?} uses group_var outside centered `u - mean(u)`",
                pre_f.id
            )));
        }
    }
    if !saw_centered {
        return Err(invalid(
            "group_var has no centered `u - mean(u)` uses in deterministics or factors".into(),
        ));
    }

    let collapsed_f = find_factor(&post.factors, w.collapsed_prior_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("collapsed_prior_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.u_zs_var];
    collect_expr_vars(pre, w.sigma, &mut expected_scope);
    let expr =
        extract_raw_marginal_potential(collapsed_f, expected_scope, "Helmert zero-mean prior")?;
    let valid_call = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == HELMERT_ZERO_MEAN_PRIOR_KERNEL
                && ((w.non_centered_zs && args.len() == 3 && is_const_real_val(post, args[2], 1.0))
                    || (!w.non_centered_zs && args.len() == 2))
                && is_direct_var_ref(post, args[0], w.u_zs_var)
                && args[1] == w.sigma
    );
    if !valid_call {
        return Err(invalid(
            "collapsed_prior_factor must call helmert.zero_mean_prior(u_zs, sigma[, 1.0])".into(),
        ));
    }

    Ok(())
}

fn check_alpha_const_args(d: &Density<Constrained>, args: &[ExprId], alpha_bits: &[u64]) -> bool {
    if args.len() != alpha_bits.len() {
        return false;
    }
    args.iter().zip(alpha_bits).all(|(&e, &bits)| {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            }) if dims.is_empty() && v.to_bits() == bits
        )
    })
}

/// Verifies [`THEOREM_PARTIAL_CENTER`] (`NumenomicsPPL.partialCenter_hierarchical_sound`).
#[allow(clippy::too_many_lines)]
fn verify_partial_center(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &PartialCenterWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidPartialCenter(msg);

    // 1. Validate `alpha_bits` in `[0.0, 1.0]` and length compatibility with static `plate_dim`.
    if w.alpha_bits.is_empty() {
        return Err(invalid("alpha_bits must be non-empty".into()));
    }
    let plate_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.plate_dim)
        .ok_or_else(|| invalid("plate_dim not found in pre.dims".into()))?;
    if let numenomics_model::Size::Static(n) = plate_decl.size
        && w.alpha_bits.len() != 1
        && w.alpha_bits.len() != n
    {
        return Err(invalid(format!(
            "alpha_bits length {} does not match static plate_dim `{}` size {n} (expected 1 or {n})",
            w.alpha_bits.len(),
            plate_decl.name
        )));
    }
    for &bits in &w.alpha_bits {
        let a = f64::from_bits(bits);
        if !(a.is_finite() && (0.0..=1.0).contains(&a)) {
            return Err(invalid(format!(
                "partial-centering exponent alpha={a} must be finite and in [0, 1]"
            )));
        }
    }

    // 2. Centered var must be unconstrained Real[plate_dim] in `pre.state_vars`.
    let centered = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.centered_var)
        .ok_or_else(|| invalid("centered_var not found in pre.state_vars".into()))?;
    if centered.ty.dtype != Dtype::Real
        || centered.ty.support != Support::Real
        || centered.ty.dims.as_slice() != [w.plate_dim]
    {
        return Err(invalid(
            "centered_var must be Real[plate_dim] with Support::Real".into(),
        ));
    }

    // 3. Freshness of `partial_var`.
    if pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.partial_var)
    {
        return Err(invalid(
            "partial_var ID collides with existing pre variable".into(),
        ));
    }

    // 4. Prior factor matches unmodified `theta[g] ~ normal(loc, scale)`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates.as_slice() == [w.plate_dim]
            && args.as_slice() == [w.loc, w.scale]
            && is_plate_gather(pre, *value, w.centered_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(centered_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 5. Acyclicity & algebraic strict positivity of `scale`.
    if expr_refs_var(pre, w.loc, w.centered_var)
        || expr_refs_var(pre, w.scale, w.centered_var)
        || support_bounds_ref_var(pre, w.centered_var)
    {
        return Err(CertError::LeakedVariableReference(w.centered_var));
    }
    if !is_algebraically_positive(pre, w.scale) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.scale));
    }

    // 6. Frame & state var replacement (`centered_var -> partial_var`).
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut saw_z = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.centered_var {
            if post_v.id != w.partial_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims.as_slice() != [w.plate_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .chain(&pre.deterministic_vars)
                    .any(|v| v.name == post_v.name)
            {
                return Err(invalid("invalid partial_var replacement".into()));
            }
            saw_z = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !saw_z {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 7. `post.deterministic_vars` appends `centered_var = partial_center.fwd(loc, scale, z, alpha...)`.
    if post.deterministic_vars.len() != pre.deterministic_vars.len() + 1 {
        return Err(invalid(
            "post.deterministic_vars must equal pre plus the partial-centering binding".into(),
        ));
    }
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d != post_d {
            return Err(invalid(
                "existing deterministic variable altered during partial centering".into(),
            ));
        }
    }
    let binding = post
        .deterministic_vars
        .last()
        .ok_or_else(|| invalid("missing partial-centering deterministic binding".into()))?;
    if binding.id != w.centered_var
        || binding.name != centered.name
        || binding.kind != VarKind::Deterministic
        || binding.ty != centered.ty
    {
        return Err(invalid(
            "partial-centering deterministic binding must preserve centered_var id/name/type"
                .into(),
        ));
    }
    let Some(init_expr) = binding.init else {
        return Err(invalid("partial-centering binding missing init".into()));
    };
    let (post_loc, post_scale) = match post.exprs.get(init_expr).map(|n| &n.kind) {
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == PARTIAL_CENTER_FWD_KERNEL
                && args.len() == 3 + w.alpha_bits.len()
                && is_direct_var_ref(post, args[2], w.partial_var)
                && check_alpha_const_args(post, &args[3..], &w.alpha_bits) =>
        {
            (args[0], args[1])
        }
        _ => {
            return Err(invalid(
                "deterministic init must call partial_center.fwd(loc, scale, partial_var, alpha...)"
                    .into(),
            ));
        }
    };
    if check_lifted_plate_expr(pre, post, w.loc, post_loc, w.plate_dim).is_none() {
        return Err(invalid(
            "partial-centering loc is not a valid plate-free lifting of witness loc".into(),
        ));
    }
    if check_lifted_plate_expr(pre, post, w.scale, post_scale, w.plate_dim).is_none() {
        return Err(invalid(
            "partial-centering scale is not a valid plate-free lifting of witness scale".into(),
        ));
    }

    // 8. `post.factors` replaces `prior_factor_id` with `partial_prior_factor_id`.
    ensure_fresh_factor_id(pre, w.partial_prior_factor_id, "partial_prior_factor_id")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for partial centering".into(),
        ));
    }
    for pre_f in pre.factors.iter().filter(|f| f.id != w.prior_factor_id) {
        if !post.factors.iter().any(|pf| pf == pre_f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                pre_f.id
            )));
        }
    }
    let partial_prior = find_factor(&post.factors, w.partial_prior_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("partial_prior_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.partial_var];
    collect_expr_vars(post, post_scale, &mut expected_scope);
    let expr = extract_raw_marginal_potential(partial_prior, expected_scope, "partial centering")?;
    let valid = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == PARTIAL_CENTER_PRIOR_KERNEL
                && args.len() == 2 + w.alpha_bits.len()
                && is_direct_var_ref(post, args[0], w.partial_var)
                && args[1] == post_scale
                && check_alpha_const_args(post, &args[2..], &w.alpha_bits)
    );
    if !valid {
        return Err(invalid(
            "partial_prior_factor must call partial_center.prior(partial_var, scale, alpha...)"
                .into(),
        ));
    }

    Ok(())
}

fn is_supported_kronecker_kernel(k: GpKernel) -> bool {
    matches!(
        k,
        GpKernel::Rbf
            | GpKernel::Matern32
            | GpKernel::Matern52
            | GpKernel::OrnsteinUhlenbeck
            | GpKernel::Periodic
    )
}

fn match_kronecker_factor_linop(
    op: &LinOp,
    dim: DimId,
    kernel: GpKernel,
    inputs: ExprId,
    params: &[ExprId],
    jitter: Option<ExprId>,
) -> bool {
    match jitter {
        None => matches!(
            op,
            LinOp::Kernel {
                dim: d,
                kernel: k,
                inputs: inp,
                params: ps,
            } if *d == dim && *k == kernel && *inp == inputs && ps.as_slice() == params
        ),
        Some(j_expr) => {
            let LinOp::Sum(terms) = op else {
                return false;
            };
            if terms.len() != 2 {
                return false;
            }
            let check = |a: &LinOp, b: &LinOp| {
                matches!(
                    (a, b),
                    (
                        LinOp::Kernel {
                            dim: d,
                            kernel: k,
                            inputs: inp,
                            params: ps,
                        },
                        LinOp::Diag { dim: dd, diag }
                    ) if *d == dim
                        && *k == kernel
                        && *inp == inputs
                        && ps.as_slice() == params
                        && *dd == dim
                        && *diag == j_expr
                )
            };
            check(&terms[0], &terms[1]) || check(&terms[1], &terms[0])
        }
    }
}

fn is_squared_expr_of(d: &Density<Constrained>, sq_expr: ExprId, base: ExprId) -> bool {
    match d.exprs.get(sq_expr).map(|n| &n.kind) {
        Some(ExprKind::Map {
            op: MapOp::Square,
            args,
        }) => args.len() == 1 && kron_expr_structurally_eq(d, args[0], base),
        Some(ExprKind::Map {
            op: MapOp::Mul,
            args,
        }) => {
            args.len() == 2
                && kron_expr_structurally_eq(d, args[0], base)
                && kron_expr_structurally_eq(d, args[1], base)
        }
        _ => false,
    }
}

fn kron_expr_structurally_eq(d: &Density<Constrained>, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (
        d.exprs.get(a).map(|n| &n.kind),
        d.exprs.get(b).map(|n| &n.kind),
    ) {
        (
            Some(ExprKind::Atom { atom: a1, dims: d1 }),
            Some(ExprKind::Atom { atom: a2, dims: d2 }),
        ) => a1 == a2 && d1 == d2,
        (Some(ExprKind::Map { op: o1, args: a1 }), Some(ExprKind::Map { op: o2, args: a2 })) => {
            o1 == o2
                && a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| kron_expr_structurally_eq(d, x, y))
        }
        _ => false,
    }
}

fn is_2d_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    dim1: DimId,
    dim2: DimId,
) -> bool {
    let Some(ExprKind::Gather {
        source: inner,
        dim: d2,
        axis: 0,
        index: i2,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *d2 != dim2
        || !matches!(
            d.exprs.get(*i2).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim2
        )
    {
        return false;
    }
    is_plate_gather(d, *inner, var, dim1)
}

/// Verifies [`THEOREM_KRONECKER_GP_MARGINAL`] (`NumenomicsPPL.KroneckerGpV010`).
#[allow(clippy::too_many_lines)]
fn verify_kronecker_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &KroneckerGpWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidKroneckerGp(msg);

    // 1. Validate dimensions and kernel families.
    if !pre.dims.iter().any(|d| d.id == w.dim1) || !pre.dims.iter().any(|d| d.id == w.dim2) {
        return Err(invalid("unknown Kronecker grid dim1 or dim2".into()));
    }
    if !is_supported_kronecker_kernel(w.kernel1) || !is_supported_kronecker_kernel(w.kernel2) {
        return Err(invalid(
            "Kronecker GP factors must use Lean-proved PSD kernels (Rbf/Matern32/Matern52/OU/Periodic)"
                .into(),
        ));
    }
    if w.params1.len() != w.kernel1.param_count() || w.params2.len() != w.kernel2.param_count() {
        return Err(invalid("kernel parameter arity mismatch".into()));
    }

    // 2. Validate Stage::Data inputs (strictly 1D for Periodic per KroneckerGpV010!).
    let inp1_ok = if w.kernel1 == GpKernel::Periodic {
        is_data_stage_1d_gp_inputs(pre, w.inputs1, w.dim1)
    } else {
        is_data_stage_gp_inputs(pre, w.inputs1, w.dim1)
    };
    let inp2_ok = if w.kernel2 == GpKernel::Periodic {
        is_data_stage_1d_gp_inputs(pre, w.inputs2, w.dim2)
    } else {
        is_data_stage_gp_inputs(pre, w.inputs2, w.dim2)
    };
    if !inp1_ok || !inp2_ok {
        return Err(invalid(
            "Kronecker GP inputs must be Stage::Data on [dim1]/[dim2] (strictly 1D for Periodic)"
                .into(),
        ));
    }

    // 3. Validate hyperparameters, optional jitters, obs_sd, and obs_var.
    for &p in w
        .params1
        .iter()
        .chain(&w.params2)
        .chain(std::iter::once(&w.obs_sd))
    {
        if expr_has_free_plate_index(pre, p) {
            return Err(invalid(
                "Kronecker GP hyperparameter has free plate index".into(),
            ));
        }
        if !is_algebraically_positive(pre, p) {
            return Err(CertError::UnprovedPositiveDefiniteness(p));
        }
        if let Some(elim) = w.eliminated_var
            && expr_refs_var(pre, p, elim)
        {
            return Err(CertError::LeakedVariableReference(elim));
        }
    }
    for j_opt in [w.jitter1, w.jitter2] {
        if let Some(j) = j_opt
            && !is_strictly_positive_scalar_data_expr(pre, j)
        {
            return Err(invalid(
                "Kronecker GP factor jitter must be strictly positive Stage::Data scalar".into(),
            ));
        }
    }
    let obs_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_var)
        .ok_or_else(|| invalid("obs_var not found in pre.data_vars".into()))?;
    if obs_decl.ty.dtype != Dtype::Real
        || !matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
        || obs_decl.ty.dims.as_slice() != [w.dim1, w.dim2]
    {
        return Err(invalid(
            "obs_var must be Stage::Data Real[dim1, dim2]".into(),
        ));
    }
    if expr_has_free_plate_index(pre, w.prior_mean) {
        return Err(invalid("prior_mean must be plate-free".into()));
    }
    if let Some(elim) = w.eliminated_var
        && expr_refs_var(pre, w.prior_mean, elim)
    {
        return Err(CertError::LeakedVariableReference(elim));
    }

    // 4. Frame preservation & state_vars check.
    ensure_frame_preserved(pre, post, FrameDetVars::Unchanged, invalid)?;
    let expected_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| Some(v.id) != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_state {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 5. Verify pre factors for Latent vs Direct Marginalized form.
    let mut captured = BTreeSet::new();
    match (w.eliminated_var, w.prior_factor_id, w.reconstruct_expr) {
        (Some(elim_var), Some(pf_id), Some(recon_expr)) => {
            if pf_id == w.obs_factor_id {
                return Err(invalid(
                    "prior_factor_id and obs_factor_id must be distinct".into(),
                ));
            }
            let elim = pre
                .state_vars
                .iter()
                .find(|v| v.id == elim_var)
                .ok_or_else(|| {
                    CertError::InvalidEliminatedVar(elim_var, "not in pre.state_vars".into())
                })?;
            if elim.kind != VarKind::Param
                || elim.ty.dtype != Dtype::Real
                || elim.ty.support != Support::Real
                || elim.ty.dims.as_slice() != [w.dim1, w.dim2]
            {
                return Err(CertError::InvalidEliminatedVar(
                    elim_var,
                    "must be unconstrained Param Real[dim1, dim2]".into(),
                ));
            }
            if support_bounds_ref_var(pre, elim_var) {
                return Err(CertError::LeakedVariableReference(elim_var));
            }
            let prior = find_factor(&pre.factors, pf_id).ok_or_else(|| {
                CertError::InvalidPriorFactor("Kronecker GP prior factor not found".into())
            })?;
            let cov_expr = match &prior.kind {
                FactorKind::Dist {
                    family: DistFamily::MvNormal,
                    value,
                    args,
                    role: FactorRole::Latent,
                } if prior.modifier.is_none()
                    && prior.plates.is_empty()
                    && args.len() == 2
                    && args[0] == w.prior_mean
                    && is_direct_var_ref(pre, *value, elim_var) =>
                {
                    args[1]
                }
                _ => {
                    return Err(CertError::InvalidPriorFactor(
                        "Kronecker GP prior must be unmodified unplated mv_normal(mean, kron(K1, K2))"
                            .into(),
                    ));
                }
            };
            let cov_resolved = resolve_det_expr_acyclic(pre, cov_expr)
                .ok_or_else(|| invalid("cyclic or dangling covariance expr".into()))?;
            let Some(ExprKind::LinOp(LinOp::Kron(op1, op2))) =
                pre.exprs.get(cov_resolved).map(|n| &n.kind)
            else {
                return Err(invalid(
                    "Kronecker GP prior covariance must resolve to LinOp::Kron(K1, K2)".into(),
                ));
            };
            if !match_kronecker_factor_linop(
                op1, w.dim1, w.kernel1, w.inputs1, &w.params1, w.jitter1,
            ) || !match_kronecker_factor_linop(
                op2, w.dim2, w.kernel2, w.inputs2, &w.params2, w.jitter2,
            ) {
                return Err(invalid(
                    "LinOp::Kron factors do not match witness kernel/inputs/params/jitter".into(),
                ));
            }
            let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
                CertError::InvalidObsFactor("Kronecker GP obs factor not found".into())
            })?;
            match &obs.kind {
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    role: FactorRole::Observed,
                } if obs.modifier.is_none()
                    && (obs.plates.as_slice() == [w.dim1, w.dim2]
                        || obs.plates.as_slice() == [w.dim2, w.dim1])
                    && args.len() == 2
                    && args[1] == w.obs_sd
                    && is_2d_plate_gather(pre, *value, w.obs_var, w.dim1, w.dim2)
                    && is_2d_plate_gather(pre, args[0], elim_var, w.dim1, w.dim2) => {}
                _ => {
                    return Err(CertError::InvalidObsFactor(
                        "Kronecker GP obs must be unmodified 2D plated observe y[i, j] ~ normal(f[i, j], sigma)"
                            .into(),
                    ));
                }
            }
            captured.insert(pf_id);
            captured.insert(w.obs_factor_id);
            for f in &pre.factors {
                if !captured.contains(&f.id) && factor_refs_var(pre, f, elim_var) {
                    return Err(CertError::LeakedVariableReference(elim_var));
                }
            }
            for dv in &pre.deterministic_vars {
                if dv.init.is_some_and(|e| expr_refs_var(pre, e, elim_var)) {
                    return Err(CertError::LeakedVariableReference(elim_var));
                }
            }
            if !kronecker_gp_call_args_match(post, recon_expr, KERNEL_KRONECKER_GP_RECONSTRUCT, w) {
                return Err(invalid(
                    "reconstruct_expr must call kronecker_gp.reconstruct with exact witness arguments"
                        .into(),
                ));
            }
        }
        (None, None, None) => {
            let obs = find_factor(&pre.factors, w.obs_factor_id).ok_or_else(|| {
                CertError::InvalidObsFactor("Kronecker GP obs factor not found".into())
            })?;
            let cov_expr = match &obs.kind {
                FactorKind::Dist {
                    family: DistFamily::MvNormal,
                    value,
                    args,
                    role: FactorRole::Observed,
                } if obs.modifier.is_none()
                    && obs.plates.is_empty()
                    && args.len() == 2
                    && args[0] == w.prior_mean
                    && is_direct_var_ref(pre, *value, w.obs_var) =>
                {
                    args[1]
                }
                _ => {
                    return Err(CertError::InvalidObsFactor(
                        "direct Kronecker GP obs must be unmodified unplated observe y ~ mv_normal(mean, kron(K1, K2) + diag(sigma^2, N1, N2))"
                            .into(),
                    ));
                }
            };
            let cov_resolved = resolve_det_expr_acyclic(pre, cov_expr)
                .ok_or_else(|| invalid("cyclic or dangling covariance expr".into()))?;
            let Some(ExprKind::LinOp(LinOp::Sum(terms))) =
                pre.exprs.get(cov_resolved).map(|n| &n.kind)
            else {
                return Err(invalid(
                    "direct Kronecker GP covariance must resolve to LinOp::Sum([Kron(K1, K2), Kron(Diag(sigma^2), Diag(1))])"
                        .into(),
                ));
            };
            if terms.len() != 2 {
                return Err(invalid(
                    "direct Kronecker GP covariance sum must have 2 terms".into(),
                ));
            }
            let check_pair = |kron_term: &LinOp, noise_term: &LinOp| -> bool {
                let LinOp::Kron(op1, op2) = kron_term else {
                    return false;
                };
                if !match_kronecker_factor_linop(
                    op1, w.dim1, w.kernel1, w.inputs1, &w.params1, w.jitter1,
                ) || !match_kronecker_factor_linop(
                    op2, w.dim2, w.kernel2, w.inputs2, &w.params2, w.jitter2,
                ) {
                    return false;
                }
                let LinOp::Kron(n1, n2) = noise_term else {
                    return false;
                };
                matches!(
                    (n1.as_ref(), n2.as_ref()),
                    (
                        LinOp::Diag { dim: d1, diag: s2 },
                        LinOp::Diag { dim: d2, diag: one }
                    ) if *d1 == w.dim1
                        && *d2 == w.dim2
                        && is_squared_expr_of(pre, *s2, w.obs_sd)
                        && is_const_real_val(pre, *one, 1.0)
                )
            };
            if !check_pair(&terms[0], &terms[1]) && !check_pair(&terms[1], &terms[0]) {
                return Err(invalid(
                    "direct Kronecker GP covariance does not match K1 ⊗ K2 + sigma^2 I".into(),
                ));
            }
            captured.insert(w.obs_factor_id);
        }
        _ => {
            return Err(invalid(
                "eliminated_var, prior_factor_id, and reconstruct_expr must be all Some or all None"
                    .into(),
            ));
        }
    }

    // 6. Verify `post.factors` replaces captured factors with `marginal_factor_id`.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let expected_len = pre.factors.len() - captured.len() + 1;
    if post.factors.len() != expected_len {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Kronecker GP".into(),
        ));
    }
    for f in &pre.factors {
        if !captured.contains(&f.id) && !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marg = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;
    let mut expected_scope = Vec::new();
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.inputs1, &mut expected_scope);
    collect_expr_vars(pre, w.inputs2, &mut expected_scope);
    for &p in w.params1.iter().chain(&w.params2) {
        collect_expr_vars(pre, p, &mut expected_scope);
    }
    if let Some(j1) = w.jitter1 {
        collect_expr_vars(pre, j1, &mut expected_scope);
    }
    if let Some(j2) = w.jitter2 {
        collect_expr_vars(pre, j2, &mut expected_scope);
    }
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    expected_scope.push(w.obs_var);
    if let Some(elim_var) = w.eliminated_var {
        expected_scope.retain(|&v| v != elim_var);
    }
    let marg_expr = extract_raw_marginal_potential(marg, expected_scope, "Kronecker GP")?;
    if !kronecker_gp_call_args_match(post, marg_expr, KERNEL_KRONECKER_GP_MARGINAL, w) {
        return Err(invalid(
            "marginal_factor_id must be unmodified plate-free Potential calling kronecker_gp.marginal with exact witness arguments"
                .into(),
        ));
    }

    Ok(())
}

/// Verifies that `call_expr` in `post.exprs` invokes `expected_kernel` with the exact canonical
/// argument sequence committed by `KroneckerGpWitness`:
/// `[prior_mean, inputs1, inputs2, Atom::Ref(obs_var), obs_sd, ...params1, ...params2, ...j1?, ...j2?]`.
fn kronecker_gp_call_args_match(
    post: &Density<Constrained>,
    call_expr: ExprId,
    expected_kernel: &str,
    w: &KroneckerGpWitness,
) -> bool {
    let Some(ExprKind::Call { kernel, args }) = post.exprs.get(call_expr).map(|n| &n.kind) else {
        return false;
    };
    if kernel.0 != expected_kernel {
        return false;
    }
    let p1_len = w.params1.len();
    let p2_len = w.params2.len();
    let j_len = usize::from(w.jitter1.is_some()) + usize::from(w.jitter2.is_some());
    if args.len() != 5 + p1_len + p2_len + j_len {
        return false;
    }
    if args[0] != w.prior_mean
        || args[1] != w.inputs1
        || args[2] != w.inputs2
        || !is_direct_var_ref(post, args[3], w.obs_var)
        || args[4] != w.obs_sd
    {
        return false;
    }
    if args[5..5 + p1_len] != w.params1[..] {
        return false;
    }
    if args[5 + p1_len..5 + p1_len + p2_len] != w.params2[..] {
        return false;
    }
    let mut j_idx = 5 + p1_len + p2_len;
    if let Some(j1) = w.jitter1 {
        if args[j_idx] != j1 {
            return false;
        }
        j_idx += 1;
    }
    if let Some(j2) = w.jitter2
        && args[j_idx] != j2
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tono::emit_block_diag_precision_cert;
    use numenomics_model::{Model, SourceSpan};

    fn dummy_cert(
        density: &Density<Constrained>,
        rule_id: &str,
        theorem: &str,
    ) -> RewriteCertificate {
        let hash = density.content_hash();
        RewriteCertificate::seal(
            rule_id,
            theorem,
            density.model_hash,
            hash,
            hash,
            CertWitness::LogQuadBlockDiag(LogQuadBlockDiagWitness {
                eliminated_var: VarId(0),
                plate_dim: DimId(0),
                prior_factor_id: numenomics_model::FactorId(0),
                obs_factor_id: numenomics_model::FactorId(1),
                obs_index: ObsIndexSpec::DirectPlate,
                prior_mean: ExprId(0),
                prior_sd: ExprId(1),
                obs_var: VarId(1),
                obs_sd: ExprId(2),
                marginal_factor_id: numenomics_model::FactorId(2),
                precision_tono_cert: emit_block_diag_precision_cert(),
                reconstruct_precision: ExprId(3),
                reconstruct_linear: ExprId(4),
            }),
        )
    }

    #[test]
    fn rejects_vacuous_rewrite_when_pre_equals_post() {
        let model = Model::new("vacuous", None, SourceSpan::default());
        let density = model.to_constrained_density();
        let cert = dummy_cert(
            &density,
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
        );
        assert!(matches!(
            verify_certificate(&density, &density, &cert),
            Err(CertError::VacuousRewrite(_))
        ));
    }

    #[test]
    fn rejects_blank_rule_or_theorem_as_vacuous() {
        let model = Model::new("blank_rule", None, SourceSpan::default());
        let density = model.to_constrained_density();

        let blank_rule = dummy_cert(&density, "   ", THEOREM_LOGQUAD_BLOCK_DIAG);
        assert!(matches!(
            verify_certificate(&density, &density, &blank_rule),
            Err(CertError::VacuousRewrite(_))
        ));

        let blank_theorem = dummy_cert(&density, RULE_LOGQUAD_BLOCK_DIAG, "");
        assert!(matches!(
            verify_certificate(&density, &density, &blank_theorem),
            Err(CertError::VacuousRewrite(_))
        ));
    }

    /// Builds a valid `(pre, post, witness, cert)` fixture for `LogQuadBlockDiag`:
    /// `mu ~ real`, `tau: positive`, `sigma: positive`, `alpha[G] ~ normal(mu, tau)`,
    /// `observe y[G] ~ normal(alpha[G], sigma)`, eliminating `alpha`.
    #[allow(clippy::too_many_lines)]
    fn valid_logquad_fixture() -> (
        Density<Constrained>,
        Density<Constrained>,
        LogQuadBlockDiagWitness,
        RewriteCertificate,
    ) {
        use numenomics_model::{FactorId, KernelId, PotentialRole, Size, Stage, Ty};

        let sp = SourceSpan::SYNTHETIC;
        let mut model = Model::new("lq_redteam", None, sp);
        let g_dim = model.add_dim("G", Size::Static(4), DimKind::Set, sp);

        let zero_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let pos_ty = Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Lower(zero_e),
            stage: Stage::Param,
        };

        let mu_v = model.add_var(
            "mu",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            sp,
        );
        let tau_v = model.add_var("tau", VarKind::Param, pos_ty.clone(), None, sp);
        let sigma_v = model.add_var("sigma", VarKind::Param, pos_ty, None, sp);
        let alpha_v = model.add_var(
            "alpha",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let y_v = model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );

        let mu_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(mu_v),
                dims: Vec::new(),
            },
            sp,
        );
        let tau_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(tau_v),
                dims: Vec::new(),
            },
            sp,
        );
        let sigma_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_v),
                dims: Vec::new(),
            },
            sp,
        );
        let alpha_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(alpha_v),
                dims: Vec::new(),
            },
            sp,
        );
        let y_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: Vec::new(),
            },
            sp,
        );
        let idx_g = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: Vec::new(),
            },
            sp,
        );
        let alpha_g = model.exprs.push(
            ExprKind::Gather {
                source: alpha_ref,
                dim: g_dim,
                axis: 0,
                index: idx_g,
            },
            sp,
        );
        let y_g = model.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: g_dim,
                axis: 0,
                index: idx_g,
            },
            sp,
        );

        let prior_fid = model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: alpha_g,
                args: vec![mu_e, tau_e],
                role: FactorRole::Latent,
            },
            sp,
        );
        let obs_fid = model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_g,
                args: vec![alpha_g, sigma_e],
                role: FactorRole::Observed,
            },
            sp,
        );

        let pre = model.to_constrained_density();
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != alpha_v);
        post.factors
            .retain(|f| f.id != prior_fid && f.id != obs_fid);

        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId("logquad.block_diag_marginal".into()),
                args: vec![mu_e, tau_e, sigma_e],
            },
            sp,
        );
        let recon_prec = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
                args: vec![tau_e, sigma_e],
            },
            sp,
        );
        let recon_lin = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_LINEAR.into()),
                args: vec![y_ref, mu_e, tau_e, sigma_e],
            },
            sp,
        );
        let marg_fid = FactorId(100);
        post.factors.push(Factor {
            id: marg_fid,
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope: vec![mu_v, tau_v, sigma_v],
                role: PotentialRole::Raw,
            },
            plates: Vec::new(),
            modifier: None,
            span: sp,
        });

        let witness = LogQuadBlockDiagWitness {
            eliminated_var: alpha_v,
            plate_dim: g_dim,
            prior_factor_id: prior_fid,
            obs_factor_id: obs_fid,
            obs_index: ObsIndexSpec::DirectPlate,
            prior_mean: mu_e,
            prior_sd: tau_e,
            obs_var: y_v,
            obs_sd: sigma_e,
            marginal_factor_id: marg_fid,
            precision_tono_cert: emit_block_diag_precision_cert(),
            reconstruct_precision: recon_prec,
            reconstruct_linear: recon_lin,
        };
        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(witness.clone()),
        );
        (pre, post, witness, cert)
    }

    fn reseal_lq(
        pre: &Density<Constrained>,
        post: &Density<Constrained>,
        w: LogQuadBlockDiagWitness,
    ) -> RewriteCertificate {
        RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(w),
        )
    }

    /// Red-team mutation suite: verifies that corrupting ANY security-critical field of a
    /// `LogQuadBlockDiag` certificate or density is deterministically rejected.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn red_team_logquad_block_diag_mutants_always_rejected() {
        use numenomics_model::{
            BijectorKind, BijectorTerm, ContentHash, ExprStore, FactorId, KernelId, PotentialRole,
        };

        let (pre, post, w, cert) = valid_logquad_fixture();
        verify_certificate(&pre, &post, &cert).expect("baseline valid fixture must pass");

        // 1. Single bit flip in digest.
        let mut bad_digest = cert.clone();
        bad_digest.digest.0[0] ^= 0x01;
        assert!(matches!(
            verify_certificate(&pre, &post, &bad_digest),
            Err(CertError::DigestMismatch)
        ));

        // 2. Tampered model_hash.
        let bad_mh = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            ContentHash([0xAA; 32]),
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(w.clone()),
        );
        assert!(matches!(
            verify_certificate(&pre, &post, &bad_mh),
            Err(CertError::ModelHashMismatch)
        ));

        // 3. Pre- and post-density hash mismatches.
        let bad_pre_h = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            ContentHash([0x11; 32]),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(w.clone()),
        );
        assert!(matches!(
            verify_certificate(&pre, &post, &bad_pre_h),
            Err(CertError::PreDensityHashMismatch)
        ));
        let bad_post_h = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            ContentHash([0x22; 32]),
            CertWitness::LogQuadBlockDiag(w.clone()),
        );
        assert!(matches!(
            verify_certificate(&pre, &post, &bad_post_h),
            Err(CertError::PostDensityHashMismatch)
        ));

        // 4. Wrong rule / theorem pair.
        let bad_thm = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_NON_CENTER,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(w.clone()),
        );
        assert!(matches!(
            verify_certificate(&pre, &post, &bad_thm),
            Err(CertError::UnknownTheorem { .. })
        ));

        // 5. Unexpected bijector Jacobian attached to constrained frame.
        let mut post_jac = post.clone();
        post_jac.jacobians.push(BijectorTerm {
            var: VarId(0),
            bijector: BijectorKind::LowerExp { lower: ExprId(0) },
            span: SourceSpan::SYNTHETIC,
        });
        assert!(matches!(
            verify_certificate(&pre, &post_jac, &reseal_lq(&pre, &post_jac, w.clone())),
            Err(CertError::UnexpectedJacobians)
        ));

        // 6. Duplicate FactorId in pre or post.
        let mut dup_pre = pre.clone();
        let dup_f = dup_pre.factors[0].clone();
        dup_pre.factors.push(dup_f);
        assert!(matches!(
            verify_certificate(&dup_pre, &post, &reseal_lq(&dup_pre, &post, w.clone())),
            Err(CertError::InvalidPostFactors(_))
        ));
        let mut dup_post = post.clone();
        let extra_post_factor = dup_post.factors[0].clone();
        dup_post.factors.push(extra_post_factor);
        assert!(matches!(
            verify_certificate(&pre, &dup_post, &reseal_lq(&pre, &dup_post, w.clone())),
            Err(CertError::InvalidPostFactors(_))
        ));

        // 7. Signed-zero tampering (`+0.0` -> `-0.0`) on a pre-existing Literal::Real in `post.exprs`.
        let mut neg_zero_post = post.clone();
        let mut tampered_store = ExprStore::default();
        for (idx, node) in post.exprs.nodes().iter().enumerate() {
            let kind = if idx == 0 {
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(-0.0)),
                    dims: Vec::new(),
                }
            } else {
                node.kind.clone()
            };
            tampered_store.push(kind, node.span);
        }
        neg_zero_post.exprs = tampered_store;
        assert!(matches!(
            verify_certificate(
                &pre,
                &neg_zero_post,
                &reseal_lq(&pre, &neg_zero_post, w.clone())
            ),
            Err(CertError::InvalidPostFactors(_))
        ));

        // 8. Forward-referencing (cyclic/dangling) appended node in `post.exprs`.
        let mut cyc_post = post.clone();
        #[allow(clippy::cast_possible_truncation)]
        let self_id = ExprId(cyc_post.exprs.len() as u32);
        cyc_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Neg,
                args: vec![self_id],
            },
            SourceSpan::SYNTHETIC,
        );
        assert!(matches!(
            verify_certificate(&pre, &cyc_post, &reseal_lq(&pre, &cyc_post, w.clone())),
            Err(CertError::InvalidPostFactors(_))
        ));

        // 9. Corrupted Tono precision certificates (empty, truncated, flipped word).
        for mut_tono in [
            Vec::new(),
            w.precision_tono_cert[..w.precision_tono_cert.len() - 1].to_vec(),
            {
                let mut v = w.precision_tono_cert.clone();
                v[0] ^= 0x55;
                v
            },
        ] {
            let mut bw = w.clone();
            bw.precision_tono_cert = mut_tono;
            assert!(matches!(
                verify_certificate(&pre, &post, &reseal_lq(&pre, &post, bw)),
                Err(CertError::TonoReplayFailed(_))
            ));
        }

        // 10. Unproved strict positivity (`prior_sd` = 0.0, -1.0, NaN, +inf, or unconstrained var).
        for bad_lit in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            let mut bp = pre.clone();
            let bad_sd = bp.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(bad_lit)),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            if let FactorKind::Dist { args, .. } = &mut bp.factors[0].kind {
                args[1] = bad_sd;
            }
            let mut bpost = post.clone();
            // Rebuild post.exprs prefix to preserve bp.exprs.
            let mut rebuilt = bp.exprs.clone();
            let me = rebuilt.push(
                ExprKind::Call {
                    kernel: KernelId("logquad.block_diag_marginal".into()),
                    args: vec![w.prior_mean, bad_sd, w.obs_sd],
                },
                SourceSpan::SYNTHETIC,
            );
            let rp = rebuilt.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
                    args: vec![bad_sd, w.obs_sd],
                },
                SourceSpan::SYNTHETIC,
            );
            let rl = rebuilt.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_COND_LINEAR.into()),
                    args: vec![ExprId(5), w.prior_mean, bad_sd, w.obs_sd],
                },
                SourceSpan::SYNTHETIC,
            );
            bpost.exprs = rebuilt;
            if let FactorKind::Potential { expr, .. } = &mut bpost.factors[0].kind {
                *expr = me;
            }
            let mut bw = w.clone();
            bw.prior_sd = bad_sd;
            bw.reconstruct_precision = rp;
            bw.reconstruct_linear = rl;
            assert!(
                matches!(
                    verify_certificate(&bp, &bpost, &reseal_lq(&bp, &bpost, bw)),
                    Err(CertError::UnprovedPositiveDefiniteness(_))
                ),
                "bad prior_sd={bad_lit} must fail positivity check"
            );
        }

        // 11. Leaked variable reference in an extra surviving factor.
        let mut leak_pre = pre.clone();
        let mut leak_post = post.clone();
        let leak_factor = Factor {
            id: FactorId(999),
            kind: FactorKind::Potential {
                expr: ExprId(4), // alpha_ref
                scope: vec![w.eliminated_var],
                role: PotentialRole::Raw,
            },
            plates: Vec::new(),
            modifier: None,
            span: SourceSpan::SYNTHETIC,
        };
        leak_pre.factors.push(leak_factor.clone());
        leak_post.factors.push(leak_factor);
        assert!(matches!(
            verify_certificate(
                &leak_pre,
                &leak_post,
                &reseal_lq(&leak_pre, &leak_post, w.clone())
            ),
            Err(CertError::LeakedVariableReference(_))
        ));

        // 12. Surviving state mismatch (eliminated variable left in `post.state_vars`).
        let mut keep_elim_post = post.clone();
        keep_elim_post.state_vars = pre.state_vars.clone();
        assert!(matches!(
            verify_certificate(
                &pre,
                &keep_elim_post,
                &reseal_lq(&pre, &keep_elim_post, w.clone())
            ),
            Err(CertError::SurvivingStateMismatch)
        ));

        // 13. Eliminated variable with constrained support (`Support::Lower(0.0)`).
        let mut constr_pre = pre.clone();
        constr_pre
            .state_vars
            .iter_mut()
            .find(|v| v.id == w.eliminated_var)
            .unwrap()
            .ty
            .support = Support::Lower(ExprId(0));
        assert!(matches!(
            verify_certificate(
                &constr_pre,
                &post,
                &reseal_lq(&constr_pre, &post, w.clone())
            ),
            Err(CertError::InvalidEliminatedVar(..))
        ));

        // 14. Marginal factor ID collides with an existing `pre` factor ID.
        let mut collide_post = post.clone();
        collide_post.factors[0].id = w.prior_factor_id;
        let mut collide_w = w.clone();
        collide_w.marginal_factor_id = w.prior_factor_id;
        assert!(matches!(
            verify_certificate(
                &pre,
                &collide_post,
                &reseal_lq(&pre, &collide_post, collide_w)
            ),
            Err(CertError::InvalidPostFactors(_))
        ));

        // 15. Corrupted reconstruction kernel expression (`reconstruct_precision` swapped args).
        let mut bad_recon_post = post.clone();
        let bad_prec = bad_recon_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
                args: vec![w.obs_sd, w.prior_sd], // swapped!
            },
            SourceSpan::SYNTHETIC,
        );
        let mut bad_recon_w = w;
        bad_recon_w.reconstruct_precision = bad_prec;
        assert!(matches!(
            verify_certificate(
                &pre,
                &bad_recon_post,
                &reseal_lq(&pre, &bad_recon_post, bad_recon_w)
            ),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    /// Red-team mutation suite for `FpStabilize`: verifies empty sites, duplicate sites,
    /// non-fresh replacement, unused site, bitwise-equality taint, wrong rule, and operand
    /// substitution are all deterministically rejected.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn red_team_fp_stabilize_mutants_always_rejected() {
        use crate::cert::FpRewriteSite;
        use crate::fp::FpRewriteRule;
        use numenomics_model::{PotentialRole, Stage, Ty};

        let sp = SourceSpan::SYNTHETIC;
        let mut model = Model::new("fp_redteam", None, sp);
        let x_v = model.add_var("x", VarKind::Param, Ty::scalar_real(Stage::Param), None, sp);
        let y_v = model.add_var("y", VarKind::Param, Ty::scalar_real(Stage::Param), None, sp);
        let x_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_v),
                dims: Vec::new(),
            },
            sp,
        );
        let y_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: Vec::new(),
            },
            sp,
        );
        let one_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let exp_x = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Exp,
                args: vec![x_e],
            },
            sp,
        );
        let one_p_exp = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![one_e, exp_x],
            },
            sp,
        );
        let old_e = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Log,
                args: vec![one_p_exp],
            },
            sp,
        );
        model.add_factor(
            Vec::new(),
            FactorKind::Potential {
                expr: old_e,
                scope: vec![x_v],
                role: PotentialRole::Raw,
            },
            sp,
        );

        let pre = model.to_constrained_density();
        let mut post = pre.clone();
        let new_e = post.exprs.push(
            ExprKind::Map {
                op: MapOp::Log1pExp,
                args: vec![x_e],
            },
            sp,
        );
        if let FactorKind::Potential { expr, .. } = &mut post.factors[0].kind {
            *expr = new_e;
        }

        let seal_fp =
            |a: &Density<Constrained>, b: &Density<Constrained>, sites: Vec<FpRewriteSite>| {
                RewriteCertificate::seal(
                    RULE_FP_STABILIZE,
                    THEOREM_FP_STABILIZE,
                    a.model_hash,
                    a.content_hash(),
                    b.content_hash(),
                    CertWitness::FpStabilize(FpStabilizeWitness { sites }),
                )
            };

        let valid_site = FpRewriteSite {
            rule: FpRewriteRule::LogOneAddExp,
            old_expr: old_e,
            new_expr: new_e,
        };
        verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![valid_site]))
            .expect("baseline valid fp_stabilize must pass");

        // 1. Empty sites -> VacuousRewrite.
        assert!(matches!(
            verify_certificate(&pre, &post, &seal_fp(&pre, &post, Vec::new())),
            Err(CertError::VacuousRewrite(_))
        ));

        // 2. Duplicate old_expr site -> InvalidFpStabilize.
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal_fp(&pre, &post, vec![valid_site, valid_site])
            ),
            Err(CertError::InvalidFpStabilize(_))
        ));

        // 3. Non-fresh new_expr pointing into pre.exprs -> InvalidFpStabilize.
        let non_fresh = FpRewriteSite {
            rule: FpRewriteRule::LogOneAddExp,
            old_expr: old_e,
            new_expr: x_e,
        };
        assert!(matches!(
            verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![non_fresh])),
            Err(CertError::InvalidFpStabilize(_))
        ));

        // 4. Wrong rule (`LogOneAdd` instead of `LogOneAddExp`) -> InvalidFpStabilize.
        let wrong_rule = FpRewriteSite {
            rule: FpRewriteRule::LogOneAdd,
            old_expr: old_e,
            new_expr: new_e,
        };
        assert!(matches!(
            verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![wrong_rule])),
            Err(CertError::InvalidFpStabilize(_))
        ));

        // 5. Swapped operand (`log1p_exp(y)` instead of `log1p_exp(x)`) -> InvalidFpStabilize.
        let mut wrong_arg_post = pre.clone();
        let bad_new_e = wrong_arg_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Log1pExp,
                args: vec![y_e],
            },
            sp,
        );
        if let FactorKind::Potential { expr, .. } = &mut wrong_arg_post.factors[0].kind {
            *expr = bad_new_e;
        }
        let wrong_arg_site = FpRewriteSite {
            rule: FpRewriteRule::LogOneAddExp,
            old_expr: old_e,
            new_expr: bad_new_e,
        };
        assert!(matches!(
            verify_certificate(
                &pre,
                &wrong_arg_post,
                &seal_fp(&pre, &wrong_arg_post, vec![wrong_arg_site])
            ),
            Err(CertError::InvalidFpStabilize(_))
        ));

        // 6. Bitwise-equality tainted site (`old_expr` feeds `MapOp::Eq`) -> InvalidFpStabilize.
        let mut eq_pre = pre.clone();
        let eq_e = eq_pre.exprs.push(
            ExprKind::Map {
                op: MapOp::Eq,
                args: vec![old_e, one_e],
            },
            sp,
        );
        eq_pre.factors.push(Factor {
            id: numenomics_model::FactorId(42),
            kind: FactorKind::Potential {
                expr: eq_e,
                scope: vec![x_v],
                role: PotentialRole::Raw,
            },
            plates: Vec::new(),
            modifier: None,
            span: sp,
        });
        let mut eq_post = eq_pre.clone();
        let eq_new_e = eq_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Log1pExp,
                args: vec![x_e],
            },
            sp,
        );
        if let FactorKind::Potential { expr, .. } = &mut eq_post.factors[0].kind {
            *expr = eq_new_e;
        }
        let eq_site = FpRewriteSite {
            rule: FpRewriteRule::LogOneAddExp,
            old_expr: old_e,
            new_expr: eq_new_e,
        };
        assert!(matches!(
            verify_certificate(
                &eq_pre,
                &eq_post,
                &seal_fp(&eq_pre, &eq_post, vec![eq_site])
            ),
            Err(CertError::InvalidFpStabilize(_))
        ));
    }

    /// Builds a valid `(pre, post, witness, cert)` fixture for `CertWitness::DenseGp`:
    /// `alpha: positive`, `ell: positive`, `sigma: positive`, `x: real[N]` (Data), `y: real[N]` (Data),
    /// `k_cov = rbf(x, alpha, ell) + diag(1e-6, N)`, `f: real[N] ~ mv_normal(zeros(N), k_cov)`,
    /// `plate i in N { observe y[i] ~ normal(f[i], sigma) }`.
    #[allow(clippy::too_many_lines)]
    fn valid_dense_gp_fixture() -> (
        Density<Constrained>,
        Density<Constrained>,
        DenseGpWitness,
        RewriteCertificate,
    ) {
        use crate::tono::emit_dense_gp_positivity_cert;
        use numenomics_model::{Dim, KernelId, PotentialRole, Size, Ty, VarDecl};

        let sp = SourceSpan::default();
        let mut model = Model::new("dense_gp_cert_test", None, sp);
        let dim_n = DimId(0);
        model.dims.push(Dim {
            id: dim_n,
            name: "N".into(),
            kind: DimKind::Set,
            size: Size::Dynamic("N".into()),
            span: sp,
        });

        let zero_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let pos_ty = Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Lower(zero_e),
            stage: Stage::Param,
        };
        let alpha_v = VarId(0);
        let ell_v = VarId(1);
        let sigma_v = VarId(2);
        let f_v = VarId(3);
        let x_v = VarId(4);
        let y_v = VarId(5);
        let k_cov_v = VarId(6);

        let x_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_v),
                dims: Vec::new(),
            },
            sp,
        );
        let alpha_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(alpha_v),
                dims: Vec::new(),
            },
            sp,
        );
        let ell_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(ell_v),
                dims: Vec::new(),
            },
            sp,
        );
        let sigma_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_v),
                dims: Vec::new(),
            },
            sp,
        );
        let jitter_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1e-6)),
                dims: Vec::new(),
            },
            sp,
        );
        let k_linop = LinOp::Sum(vec![
            LinOp::Kernel {
                dim: dim_n,
                kernel: GpKernel::Rbf,
                inputs: x_e,
                params: vec![alpha_e, ell_e],
            },
            LinOp::Diag {
                dim: dim_n,
                diag: jitter_e,
            },
        ]);
        let k_init_e = model.exprs.push(ExprKind::LinOp(k_linop), sp);
        let k_ref_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(k_cov_v),
                dims: Vec::new(),
            },
            sp,
        );
        let mean_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(0.0),
                },
                dims: vec![dim_n],
            },
            sp,
        );
        let f_ref_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(f_v),
                dims: Vec::new(),
            },
            sp,
        );
        let y_ref_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: Vec::new(),
            },
            sp,
        );
        let plate_i = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim_n),
                dims: Vec::new(),
            },
            sp,
        );
        let f_i = model.exprs.push(
            ExprKind::Gather {
                source: f_ref_e,
                dim: dim_n,
                axis: 0,
                index: plate_i,
            },
            sp,
        );
        let y_i = model.exprs.push(
            ExprKind::Gather {
                source: y_ref_e,
                dim: dim_n,
                axis: 0,
                index: plate_i,
            },
            sp,
        );
        let two_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let one_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            sp,
        );

        model.vars.push(VarDecl {
            id: alpha_v,
            name: "alpha".into(),
            kind: VarKind::Param,
            ty: pos_ty.clone(),
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: ell_v,
            name: "ell".into(),
            kind: VarKind::Param,
            ty: pos_ty.clone(),
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: sigma_v,
            name: "sigma".into(),
            kind: VarKind::Param,
            ty: pos_ty,
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: f_v,
            name: "f".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: x_v,
            name: "x".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: y_v,
            name: "y".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            span: sp,
        });
        model.vars.push(VarDecl {
            id: k_cov_v,
            name: "k_cov".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n, dim_n],
                support: Support::Spd(dim_n),
                stage: Stage::Param,
            },
            init: Some(k_init_e),
            span: sp,
        });

        model.factors.push(Factor {
            id: numenomics_model::FactorId(0),
            plates: Vec::new(),
            kind: FactorKind::Dist {
                family: DistFamily::HalfNormal,
                value: alpha_e,
                args: vec![two_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        });
        model.factors.push(Factor {
            id: numenomics_model::FactorId(1),
            plates: Vec::new(),
            kind: FactorKind::Dist {
                family: DistFamily::HalfNormal,
                value: ell_e,
                args: vec![two_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        });
        model.factors.push(Factor {
            id: numenomics_model::FactorId(2),
            plates: Vec::new(),
            kind: FactorKind::Dist {
                family: DistFamily::Exponential,
                value: sigma_e,
                args: vec![one_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        });
        let prior_fid = numenomics_model::FactorId(3);
        let obs_fid = numenomics_model::FactorId(4);
        model.factors.push(Factor {
            id: prior_fid,
            plates: Vec::new(),
            kind: FactorKind::Dist {
                family: DistFamily::MvNormal,
                value: f_ref_e,
                args: vec![mean_e, k_ref_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        });
        model.factors.push(Factor {
            id: obs_fid,
            plates: vec![dim_n],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_i,
                args: vec![f_i, sigma_e],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        });

        let pre = model.to_constrained_density();
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != f_v);
        post.factors
            .retain(|f| f.id != prior_fid && f.id != obs_fid);

        let y_post_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: Vec::new(),
            },
            sp,
        );
        let call_args = vec![mean_e, x_e, alpha_e, ell_e, jitter_e, y_post_ref, sigma_e];
        let marg_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: call_args.clone(),
            },
            sp,
        );
        let recon_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args: call_args,
            },
            sp,
        );
        let marg_fid = numenomics_model::FactorId(5);
        post.factors.push(Factor {
            id: marg_fid,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_e,
                scope: vec![alpha_v, ell_v, sigma_v, x_v, y_v],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });

        let witness = DenseGpWitness {
            eliminated_var: f_v,
            latent_dim: dim_n,
            prior_factor_id: prior_fid,
            obs_factor_id: obs_fid,
            prior_mean: mean_e,
            prior_covariance: k_ref_e,
            inputs_expr: x_e,
            amplitude_expr: alpha_e,
            lengthscale_expr: ell_e,
            jitter_expr: jitter_e,
            obs_var: y_v,
            obs_sd: sigma_e,
            marginal_factor_id: marg_fid,
            positivity_tono_cert: emit_dense_gp_positivity_cert(),
            reconstruct_matheron: recon_e,
        };
        let cert = RewriteCertificate::seal(
            RULE_DENSE_GP_MARGINAL,
            THEOREM_DENSE_GP_MARGINAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::DenseGp(witness.clone()),
        );
        (pre, post, witness, cert)
    }

    fn seal_dense_gp(
        pre: &Density<Constrained>,
        post: &Density<Constrained>,
        w: DenseGpWitness,
    ) -> RewriteCertificate {
        RewriteCertificate::seal(
            RULE_DENSE_GP_MARGINAL,
            THEOREM_DENSE_GP_MARGINAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::DenseGp(w),
        )
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dense_gp_accepts_valid_and_rejects_all_5_contract_mutant_violations() {
        use numenomics_model::{KernelId, PotentialRole, Ty, VarDecl};

        let (pre, post, w, cert) = valid_dense_gp_fixture();
        assert_eq!(verify_certificate(&pre, &post, &cert), Ok(()));

        let sp = SourceSpan::default();

        // Mutant 1a: Zero jitter (`diag(0.0, N)`) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let zero_j = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let k_zero = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: zero_j,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_zero);
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                zero_j,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.jitter_expr = zero_j;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 1b: Parameter-stage jitter (`j: positive` in state_vars) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let zero_bound = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let j_param_v = VarId(99);
            m_pre.state_vars.push(VarDecl {
                id: j_param_v,
                name: "j_param".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: Vec::new(),
                    support: Support::Lower(zero_bound),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            });
            let j_param_e = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(j_param_v),
                    dims: Vec::new(),
                },
                sp,
            );
            let k_param_j = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: j_param_e,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_param_j);
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                j_param_e,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.jitter_expr = j_param_e;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 1c: Jitter inside amplitude (`alpha^2 * (R_ell + j I)` via LinOp::Scale) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let one_e = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(1.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let a2_e = m_pre.exprs.push(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![w.amplitude_expr, w.amplitude_expr],
                },
                sp,
            );
            let k_inside = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Scale {
                    scalar: a2_e,
                    op: Box::new(LinOp::Sum(vec![
                        LinOp::Kernel {
                            dim: w.latent_dim,
                            kernel: GpKernel::Rbf,
                            inputs: w.inputs_expr,
                            params: vec![one_e, w.lengthscale_expr],
                        },
                        LinOp::Diag {
                            dim: w.latent_dim,
                            diag: w.jitter_expr,
                        },
                    ])),
                }),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_inside);
            let mut m_post = post.clone();
            // Rebuild post from m_pre to satisfy expr prefix check.
            m_post.exprs = m_pre.exprs.clone();
            m_post.deterministic_vars = m_pre.deterministic_vars.clone();
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                w.jitter_expr,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            if let Some(f) = m_post
                .factors
                .iter_mut()
                .find(|f| f.id == w.marginal_factor_id)
            {
                f.kind = FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                };
            }
            let mut mw = w.clone();
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 2a: Non-RBF kernel (`GpKernel::Matern32`) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let k_m32 = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Matern32,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: w.jitter_expr,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_m32);
            let mut m_post = post.clone();
            m_post.exprs = m_pre.exprs.clone();
            m_post.deterministic_vars = m_pre.deterministic_vars.clone();
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                w.jitter_expr,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            if let Some(f) = m_post
                .factors
                .iter_mut()
                .find(|f| f.id == w.marginal_factor_id)
            {
                f.kind = FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                };
            }
            let mut mw = w.clone();
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 2b: Non-scalar observation noise (`se[i]` heteroscedastic) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let zero_bound = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let se_v = VarId(100);
            m_pre.data_vars.push(VarDecl {
                id: se_v,
                name: "se".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![w.latent_dim],
                    support: Support::Lower(zero_bound),
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            });
            let se_ref = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(se_v),
                    dims: Vec::new(),
                },
                sp,
            );
            let pi = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(w.latent_dim),
                    dims: Vec::new(),
                },
                sp,
            );
            let se_i = m_pre.exprs.push(
                ExprKind::Gather {
                    source: se_ref,
                    dim: w.latent_dim,
                    axis: 0,
                    index: pi,
                },
                sp,
            );
            if let Some(Factor {
                kind: FactorKind::Dist { args, .. },
                ..
            }) = m_pre.factors.iter_mut().find(|f| f.id == w.obs_factor_id)
            {
                args[1] = se_i;
            }
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                w.jitter_expr,
                y_ref,
                se_i,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.obs_sd = se_i;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 4: Jitter folded into observation noise in post Matheron / marginal call
        // (`jitter = 0.0`, `obs_sd = sqrt(sigma^2 + j)`) -> InvalidPostFactors!
        {
            let mut m_post = post.clone();
            let zero_e = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let sig2 = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![w.obs_sd, w.obs_sd],
                },
                sp,
            );
            let folded_var = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![sig2, w.jitter_expr],
                },
                sp,
            );
            let folded_sd = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Sqrt,
                    args: vec![folded_var],
                },
                sp,
            );
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let folded_args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                zero_e,
                y_ref,
                folded_sd,
            ];
            let folded_recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args: folded_args,
                },
                sp,
            );
            let mut mw = w.clone();
            mw.reconstruct_matheron = folded_recon;
            assert!(matches!(
                verify_certificate(&pre, &m_post, &seal_dense_gp(&pre, &m_post, mw)),
                Err(CertError::InvalidPostFactors(_))
            ));
        }

        // Mutant 4b: Jitter folded into observation noise in post MARGINAL factor call
        // (`jitter = 0.0`, `obs_sd = sqrt(sigma^2 + j)` while Matheron stays valid) -> InvalidPostFactors!
        {
            let mut m_post = post.clone();
            let zero_e = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let sig2 = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![w.obs_sd, w.obs_sd],
                },
                sp,
            );
            let folded_var = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![sig2, w.jitter_expr],
                },
                sp,
            );
            let folded_sd = m_post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Sqrt,
                    args: vec![folded_var],
                },
                sp,
            );
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let folded_marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: vec![
                        w.prior_mean,
                        w.inputs_expr,
                        w.amplitude_expr,
                        w.lengthscale_expr,
                        zero_e,
                        y_ref,
                        folded_sd,
                    ],
                },
                sp,
            );
            if let Some(f) = m_post
                .factors
                .iter_mut()
                .find(|f| f.id == w.marginal_factor_id)
                && let FactorKind::Potential { expr, .. } = &mut f.kind
            {
                *expr = folded_marg;
            }
            assert!(matches!(
                verify_certificate(&pre, &m_post, &seal_dense_gp(&pre, &m_post, w.clone())),
                Err(CertError::InvalidPostFactors(_))
            ));
        }

        // Mutant 1d: Negative jitter literal (`diag(-1e-6, N)`) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let neg_j = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(-1e-6)),
                    dims: Vec::new(),
                },
                sp,
            );
            let k_neg = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: neg_j,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_neg);
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                neg_j,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.jitter_expr = neg_j;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 1e: Vector data jitter (`j_vec: positive[N]`) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let zero_bound = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let j_vec_v = VarId(101);
            m_pre.data_vars.push(VarDecl {
                id: j_vec_v,
                name: "j_vec".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![w.latent_dim],
                    support: Support::Lower(zero_bound),
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            });
            let j_vec_e = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(j_vec_v),
                    dims: Vec::new(),
                },
                sp,
            );
            let k_vec = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: j_vec_e,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_vec);
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                j_vec_e,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.jitter_expr = j_vec_e;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 1f: Aliased parameter-stage jitter (`j_alias = j_param` in deterministic_vars) -> InvalidDenseGp!
        {
            let mut m_pre = pre.clone();
            let zero_bound = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            );
            let j_param_v = VarId(102);
            let j_alias_v = VarId(103);
            m_pre.state_vars.push(VarDecl {
                id: j_param_v,
                name: "j_param".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: Vec::new(),
                    support: Support::Lower(zero_bound),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            });
            let j_param_e = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(j_param_v),
                    dims: Vec::new(),
                },
                sp,
            );
            m_pre.deterministic_vars.push(VarDecl {
                id: j_alias_v,
                name: "j_alias".into(),
                kind: VarKind::Deterministic,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: Vec::new(),
                    support: Support::Lower(zero_bound),
                    stage: Stage::Data, // even with forged Stage::Data metadata on the alias!
                },
                init: Some(j_param_e),
                span: sp,
            });
            let j_alias_e = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(j_alias_v),
                    dims: Vec::new(),
                },
                sp,
            );
            let k_alias = m_pre.exprs.push(
                ExprKind::LinOp(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![w.amplitude_expr, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: j_alias_e,
                    },
                ])),
                sp,
            );
            m_pre.deterministic_vars[0].init = Some(k_alias);
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != w.eliminated_var);
            m_post
                .factors
                .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
            let y_ref = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(w.obs_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args = vec![
                w.prior_mean,
                w.inputs_expr,
                w.amplitude_expr,
                w.lengthscale_expr,
                j_alias_e,
                y_ref,
                w.obs_sd,
            ];
            let marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                    args: args.clone(),
                },
                sp,
            );
            let recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                    args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: w.marginal_factor_id,
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope: Vec::new(),
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = w.clone();
            mw.jitter_expr = j_alias_e;
            mw.reconstruct_matheron = recon;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
                Err(CertError::InvalidDenseGp(_))
            ));
        }

        // Mutant 5: Corrupted Tono positivity certificate -> TonoReplayFailed!
        {
            let mut mw = w;
            mw.positivity_tono_cert[19] = 0; // zero jitter weight in Farkas combine
            assert!(matches!(
                verify_certificate(&pre, &post, &seal_dense_gp(&pre, &m_post_ref(&post), mw)),
                Err(CertError::TonoReplayFailed(_))
            ));
        }
    }

    fn m_post_ref(d: &Density<Constrained>) -> Density<Constrained> {
        d.clone()
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dynamic_block_markov_and_mi_mask_accepts_valid_and_rejects_mutants() {
        use crate::cert::{
            DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior, DynamicBlockObsWitness,
            DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
        };
        use numenomics_model::{
            Dim, DimKind, Factor, FactorId, FactorKind, FactorRole, KernelId, Literal, MapOp,
            Model, PotentialRole, Size, SourceSpan, Stage, Support, Ty, VarDecl, VarId, VarKind,
        };

        let sp = SourceSpan::default();
        let mut model = Model::new("dynamic_block_markov_mi_cert_test", None, sp);
        let t_dim = DimId(0);
        let sigma_innov = VarId(0);
        let sigma_obs = VarId(1);
        let x_var = VarId(2);
        let y_var = VarId(3);
        let miss_var = VarId(4);

        let zero_r = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let zero_i = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(0)),
                dims: Vec::new(),
            },
            sp,
        );
        let one_i = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            sp,
        );
        let t_idx = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(t_dim),
                dims: Vec::new(),
            },
            sp,
        );
        let t_eq_0 = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Eq,
                args: vec![t_idx, zero_i],
            },
            sp,
        );
        let t_minus_1 = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![t_idx, one_i],
            },
            sp,
        );
        let x_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_var),
                dims: Vec::new(),
            },
            sp,
        );
        let x_t = model.exprs.push(
            ExprKind::Gather {
                source: x_ref,
                dim: t_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );
        let x_prev = model.exprs.push(
            ExprKind::Gather {
                source: x_ref,
                dim: t_dim,
                axis: 0,
                index: t_minus_1,
            },
            sp,
        );
        let prior_mean = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![t_eq_0, zero_r, x_prev],
            },
            sp,
        );
        let sd_innov_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_innov),
                dims: Vec::new(),
            },
            sp,
        );
        let sd_obs_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_obs),
                dims: Vec::new(),
            },
            sp,
        );
        let y_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: Vec::new(),
            },
            sp,
        );
        let y_t = model.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: t_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );
        let miss_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(miss_var),
                dims: Vec::new(),
            },
            sp,
        );
        let miss_t = model.exprs.push(
            ExprKind::Gather {
                source: miss_ref,
                dim: t_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );

        let pos_ty = Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        };
        model.dims.push(Dim {
            id: t_dim,
            name: "T".into(),
            kind: DimKind::Seq,
            size: Size::Static(16),
            span: sp,
        });
        model.vars.extend([
            VarDecl {
                id: sigma_innov,
                name: "sigma_innov".into(),
                kind: VarKind::Param,
                ty: pos_ty.clone(),
                init: None,
                span: sp,
            },
            VarDecl {
                id: sigma_obs,
                name: "sigma_obs".into(),
                kind: VarKind::Param,
                ty: pos_ty,
                init: None,
                span: sp,
            },
            VarDecl {
                id: x_var,
                name: "x".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![t_dim],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: y_var,
                name: "y".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![t_dim],
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: miss_var,
                name: "is_missing".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Bool,
                    dims: vec![t_dim],
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            },
        ]);
        model.factors.extend([
            Factor {
                id: FactorId(0),
                plates: vec![t_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: x_t,
                    args: vec![prior_mean, sd_innov_ref],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![t_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: y_t,
                    args: vec![x_t, sd_obs_ref],
                    role: FactorRole::Observed,
                },
                modifier: Some(DistModifier::Mi { is_missing: miss_t }),
                span: sp,
            },
        ]);
        let pre = model.to_constrained_density();

        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != x_var);
        post.factors.clear();
        let y_call_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: Vec::new(),
            },
            sp,
        );
        let call_args = vec![zero_r, sd_innov_ref, miss_t, sd_obs_ref, y_call_ref];
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
                args: call_args.clone(),
            },
            sp,
        );
        let recon_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
                args: call_args,
            },
            sp,
        );
        post.factors.push(Factor {
            id: FactorId(2),
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope: vec![sigma_innov, sigma_obs, miss_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });

        let valid_w = DynamicBlockWitness {
            eliminated_vars: vec![DynamicBlockVarWitness {
                var_id: x_var,
                plate_dim: Some(t_dim),
                prior_factor_id: FactorId(0),
                prior_mean,
                prior_sd: sd_innov_ref,
                is_non_centered: false,
                markov_prior: Some(DynamicBlockMarkovPrior {
                    init_mean: zero_r,
                    step_drift: None,
                    step_coef: None,
                    negate_coef: false,
                    init_sd: None,
                    init_factor_id: None,
                    flat_prior_factor_id: None,
                }),
            }],
            obs_factors: vec![DynamicBlockObsWitness {
                factor_id: FactorId(1),
                obs_dim: Some(t_dim),
                obs_var: y_var,
                obs_sd: sd_obs_ref,
                offset: None,
                terms: vec![DynamicBlockLinearTermWitness {
                    var_idx: 0,
                    access: DynamicBlockTermAccess::DirectPlate,
                    scale: None,
                    negate: false,
                }],
                missing_mask: Some(miss_t),
            }],
            pruned_det_vars: Vec::new(),
            marginal_factor_id: FactorId(2),
            reconstruct_expr: recon_expr,
        };

        let seal =
            |pr: &Density<Constrained>, po: &Density<Constrained>, w: DynamicBlockWitness| {
                RewriteCertificate::seal(
                    RULE_DYNAMIC_BLOCK_MARGINAL,
                    THEOREM_DYNAMIC_BLOCK_MARGINAL,
                    pr.model_hash,
                    pr.content_hash(),
                    po.content_hash(),
                    CertWitness::DynamicBlock(w),
                )
            };

        // 1. Valid Markov + `| mi(...)` certificate passes!
        verify_certificate(&pre, &post, &seal(&pre, &post, valid_w.clone()))
            .expect("valid Markov + mi(mask) dynamic block cert must verify");

        // 2. Mutant: non-Seq dim (`DimKind::Set`) -> InvalidPriorFactor!
        {
            let mut m_pre = pre.clone();
            let mut m_post = post.clone();
            m_pre.dims[0].kind = DimKind::Set;
            m_post.dims[0].kind = DimKind::Set;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, valid_w.clone())),
                Err(CertError::InvalidPriorFactor(_))
            ));
        }

        // 3. Mutant: flipped `negate_coef` -> InvalidPriorFactor!
        {
            let mut mw = valid_w.clone();
            mw.eliminated_vars[0]
                .markov_prior
                .as_mut()
                .unwrap()
                .negate_coef = true;
            assert!(matches!(
                verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
                Err(CertError::InvalidPriorFactor(_))
            ));
        }

        // 4. Mutant: dropped `missing_mask` in witness while pre has `| mi(...)` -> InvalidObsFactor!
        {
            let mut mw = valid_w.clone();
            mw.obs_factors[0].missing_mask = None;
            assert!(matches!(
                verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
                Err(CertError::InvalidObsFactor(_))
            ));
        }

        // 5. Mutant: `is_non_centered = true` with `markov_prior` -> InvalidPriorFactor!
        {
            let mut mw = valid_w.clone();
            mw.eliminated_vars[0].is_non_centered = true;
            assert!(matches!(
                verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
                Err(CertError::InvalidPriorFactor(_))
            ));
        }

        // 6. Mutant (P1 #2): forged `pruned_det_vars` drops a deterministic mask alias from
        //    `post.deterministic_vars` and `scope` while leaving its `Ref` in both kernel calls
        //    -> LeakedVariableReference(alias_id)!
        {
            let mut m_pre = pre.clone();
            let alias_id = VarId(99);
            m_pre.deterministic_vars.push(VarDecl {
                id: alias_id,
                name: "mask_alias".into(),
                kind: VarKind::Deterministic,
                ty: Ty {
                    dtype: Dtype::Bool,
                    dims: Vec::new(),
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: Some(miss_t),
                span: sp,
            });
            let alias_ref = m_pre.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(alias_id),
                    dims: Vec::new(),
                },
                sp,
            );
            m_pre.factors[1].modifier = Some(DistModifier::Mi {
                is_missing: alias_ref,
            });

            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != x_var);
            m_post.deterministic_vars.retain(|v| v.id != alias_id);
            m_post.factors.clear();
            let y_call_ref2 = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(y_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let forged_args = vec![zero_r, sd_innov_ref, alias_ref, sd_obs_ref, y_call_ref2];
            let forged_marg = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
                    args: forged_args.clone(),
                },
                sp,
            );
            let forged_recon = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
                    args: forged_args,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: FactorId(2),
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: forged_marg,
                    scope: vec![sigma_innov, sigma_obs, miss_var],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = valid_w.clone();
            mw.pruned_det_vars = vec![alias_id];
            mw.obs_factors[0].missing_mask = Some(alias_ref);
            mw.reconstruct_expr = forged_recon;
            assert_eq!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
                Err(CertError::LeakedVariableReference(alias_id))
            );
        }

        // 7. Mutant (P2 #5): non-scalar unindexed vector `miss_ref` (`Bool[T]`) as `missing_mask`
        //    -> InvalidObsFactor!
        {
            let mut m_pre = pre.clone();
            m_pre.factors[1].modifier = Some(DistModifier::Mi {
                is_missing: miss_ref,
            });
            let mut m_post = m_pre.clone();
            m_post.state_vars.retain(|v| v.id != x_var);
            m_post.factors.clear();
            let y_call_ref2 = m_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(y_var),
                    dims: Vec::new(),
                },
                sp,
            );
            let args2 = vec![zero_r, sd_innov_ref, miss_ref, sd_obs_ref, y_call_ref2];
            let marg2 = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
                    args: args2.clone(),
                },
                sp,
            );
            let recon2 = m_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
                    args: args2,
                },
                sp,
            );
            m_post.factors.push(Factor {
                id: FactorId(2),
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg2,
                    scope: vec![sigma_innov, sigma_obs, miss_var],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let mut mw = valid_w.clone();
            mw.obs_factors[0].missing_mask = Some(miss_ref);
            mw.reconstruct_expr = recon2;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
                Err(CertError::InvalidObsFactor(_))
            ));
        }

        // 8. Mutant (P2 #5): `Stage::Param` variable in `data_vars` referenced by `missing_mask`
        //    -> InvalidObsFactor!
        {
            let mut m_pre = pre.clone();
            let mut m_post = post.clone();
            m_pre.data_vars[1].ty.stage = Stage::Param;
            m_post.data_vars[1].ty.stage = Stage::Param;
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, valid_w)),
                Err(CertError::InvalidObsFactor(_))
            ));
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn verify_hmm_marginal_non_normal_and_missing_mask_mutants() {
        use numenomics_model::{Dim, FactorId, KernelId, Model, Size, SourceSpan, Ty, VarDecl};
        let sp = SourceSpan::SYNTHETIC;
        let time_dim = DimId(0);
        let state_dim = DimId(1);
        let vocab_dim = DimId(2);
        let z_var = VarId(0);
        let pi_var = VarId(1);
        let trans_var = VarId(2);
        let rate_var = VarId(3);
        let y_var = VarId(4);
        let miss_var = VarId(5);
        let emit_cat_var = VarId(6);
        let y_cat_var = VarId(7);

        let mut exprs = Model::new("scratch", None, sp).exprs;
        let zero_r = exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let zero_i = exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(0)),
                dims: Vec::new(),
            },
            sp,
        );
        let one_i = exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            sp,
        );
        let t_idx = exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(time_dim),
                dims: Vec::new(),
            },
            sp,
        );
        let t_eq_0 = exprs.push(
            ExprKind::Map {
                op: MapOp::Eq,
                args: vec![t_idx, zero_i],
            },
            sp,
        );
        let t_sub_1 = exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![t_idx, one_i],
            },
            sp,
        );
        let z_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(z_var),
                dims: Vec::new(),
            },
            sp,
        );
        let z_t = exprs.push(
            ExprKind::Gather {
                source: z_ref,
                dim: time_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );
        let z_prev = exprs.push(
            ExprKind::Gather {
                source: z_ref,
                dim: time_dim,
                axis: 0,
                index: t_sub_1,
            },
            sp,
        );
        let pi_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(pi_var),
                dims: Vec::new(),
            },
            sp,
        );
        let trans_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(trans_var),
                dims: Vec::new(),
            },
            sp,
        );
        let trans_prev = exprs.push(
            ExprKind::Gather {
                source: trans_ref,
                dim: state_dim,
                axis: 0,
                index: z_prev,
            },
            sp,
        );
        let trans_sel = exprs.push(
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![t_eq_0, pi_ref, trans_prev],
            },
            sp,
        );
        let rate_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(rate_var),
                dims: Vec::new(),
            },
            sp,
        );
        let rate_z = exprs.push(
            ExprKind::Gather {
                source: rate_ref,
                dim: state_dim,
                axis: 0,
                index: z_t,
            },
            sp,
        );
        let y_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: Vec::new(),
            },
            sp,
        );
        let y_t = exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: time_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );
        let miss_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(miss_var),
                dims: Vec::new(),
            },
            sp,
        );
        let miss_t = exprs.push(
            ExprKind::Gather {
                source: miss_ref,
                dim: time_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );
        let emit_cat_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(emit_cat_var),
                dims: Vec::new(),
            },
            sp,
        );
        let emit_cat_z = exprs.push(
            ExprKind::Gather {
                source: emit_cat_ref,
                dim: state_dim,
                axis: 0,
                index: z_t,
            },
            sp,
        );
        let y_cat_ref = exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_cat_var),
                dims: Vec::new(),
            },
            sp,
        );
        let y_cat_t = exprs.push(
            ExprKind::Gather {
                source: y_cat_ref,
                dim: time_dim,
                axis: 0,
                index: t_idx,
            },
            sp,
        );

        let dims = vec![
            Dim {
                id: time_dim,
                name: "Time".into(),
                kind: DimKind::Seq,
                size: Size::Dynamic("Time".into()),
                span: sp,
            },
            Dim {
                id: state_dim,
                name: "State".into(),
                kind: DimKind::Set,
                size: Size::Dynamic("State".into()),
                span: sp,
            },
            Dim {
                id: vocab_dim,
                name: "Vocab".into(),
                kind: DimKind::Set,
                size: Size::Dynamic("Vocab".into()),
                span: sp,
            },
        ];

        let state_vars = [
            VarDecl {
                id: z_var,
                name: "z".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Int,
                    dims: vec![time_dim],
                    support: Support::Finite(state_dim),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: pi_var,
                name: "pi".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![state_dim],
                    support: Support::Simplex(state_dim),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: trans_var,
                name: "trans".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![state_dim, state_dim],
                    support: Support::Simplex(state_dim),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: rate_var,
                name: "rate".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![state_dim],
                    support: Support::Lower(zero_r),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            },
        ];

        let data_vars = vec![
            VarDecl {
                id: y_var,
                name: "y".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![time_dim],
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            },
            VarDecl {
                id: miss_var,
                name: "is_missing".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Bool,
                    dims: vec![time_dim],
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            },
        ];

        let mut m_poisson = Model::new("hmm_poisson_mi", None, sp);
        m_poisson.dims = dims.clone();
        m_poisson.vars = state_vars.iter().cloned().chain(data_vars).collect();
        m_poisson.exprs = exprs.clone();
        m_poisson.factors = vec![
            Factor {
                id: FactorId(0),
                plates: vec![time_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Categorical,
                    value: z_t,
                    args: vec![trans_sel],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![time_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Poisson,
                    value: y_t,
                    args: vec![rate_z],
                    role: FactorRole::Observed,
                },
                modifier: Some(DistModifier::Mi { is_missing: miss_t }),
                span: sp,
            },
        ];
        let pre_poisson = m_poisson.to_constrained_density();

        let build_post = |pre: &Density<Constrained>,
                          arg_vars: &[VarId],
                          mask: Option<ExprId>|
         -> Density<Constrained> {
            let mut post = pre.clone();
            post.state_vars.retain(|v| v.id != z_var);
            post.factors
                .retain(|f| f.id != FactorId(0) && f.id != FactorId(1));
            let mut call_args: Vec<ExprId> = arg_vars
                .iter()
                .map(|&vid| {
                    post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(vid),
                            dims: Vec::new(),
                        },
                        sp,
                    )
                })
                .collect();
            let mut scope = arg_vars.to_vec();
            if let Some(m) = mask {
                call_args.push(m);
                collect_expr_vars(pre, m, &mut scope);
            }
            scope.sort_unstable();
            scope.dedup();
            let marg = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(RULE_HMM_MARGINAL),
                    args: call_args,
                },
                sp,
            );
            post.factors.push(Factor {
                id: FactorId(2),
                plates: Vec::new(),
                kind: FactorKind::Potential {
                    expr: marg,
                    scope,
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            post
        };

        let seal =
            |pre: &Density<Constrained>, post: &Density<Constrained>, w: HmmMarginalWitness| {
                RewriteCertificate::seal(
                    RULE_HMM_MARGINAL,
                    THEOREM_HMM_MARGINAL,
                    pre.model_hash,
                    pre.content_hash(),
                    post.content_hash(),
                    CertWitness::HmmMarginal(w),
                )
            };

        let post_poisson = build_post(
            &pre_poisson,
            &[pi_var, trans_var, rate_var, y_var],
            Some(miss_t),
        );
        let valid_poisson_w = HmmMarginalWitness {
            discrete_var: z_var,
            time_dim,
            state_dim,
            transition_factor: FactorId(0),
            emission_factor: FactorId(1),
            emission_family: DistFamily::Poisson,
            init_probs_var: pi_var,
            trans_var,
            emission_args: vec![HmmEmissionArg::PerState { var: rate_var }],
            obs_var: y_var,
            missing_mask: Some(miss_t),
            marginal_factor: FactorId(2),
        };
        assert_eq!(
            verify_certificate(
                &pre_poisson,
                &post_poisson,
                &seal(&pre_poisson, &post_poisson, valid_poisson_w.clone())
            ),
            Ok(()),
            "valid masked Poisson HMM certificate must pass"
        );

        // Mutant 1: dropped `missing_mask` when pre has `| mi(miss_t)` -> InvalidHmmMarginal!
        {
            let mut mw = valid_poisson_w.clone();
            mw.missing_mask = None;
            assert!(matches!(
                verify_certificate(
                    &pre_poisson,
                    &post_poisson,
                    &seal(&pre_poisson, &post_poisson, mw)
                ),
                Err(CertError::InvalidHmmMarginal(_))
            ));
        }

        // Mutant 2: non-scalar vector `miss_ref` (`Bool[Time]`) as `missing_mask` -> InvalidHmmMarginal!
        {
            let mut m_pre = pre_poisson.clone();
            m_pre.factors[1].modifier = Some(DistModifier::Mi {
                is_missing: miss_ref,
            });
            let m_post = build_post(
                &m_pre,
                &[pi_var, trans_var, rate_var, y_var],
                Some(miss_ref),
            );
            let mut mw = valid_poisson_w.clone();
            mw.missing_mask = Some(miss_ref);
            assert!(matches!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
                Err(CertError::InvalidHmmMarginal(_))
            ));
        }

        // Mutant 3: `Stage::Param` variable in `data_vars` referenced by `missing_mask` -> InvalidHmmMarginal!
        {
            let mut m_pre = pre_poisson.clone();
            m_pre.data_vars[1].ty.stage = Stage::Param;
            let mut m_post = post_poisson.clone();
            m_post.data_vars[1].ty.stage = Stage::Param;
            assert!(matches!(
                verify_certificate(
                    &m_pre,
                    &m_post,
                    &seal(&m_pre, &m_post, valid_poisson_w.clone())
                ),
                Err(CertError::InvalidHmmMarginal(_))
            ));
        }

        // Mutant 4: `missing_mask` referencing eliminated `discrete_var` (`z[t]`) -> LeakedVariableReference!
        {
            let mut m_pre = pre_poisson.clone();
            m_pre.factors[1].modifier = Some(DistModifier::Mi { is_missing: z_t });
            let m_post = build_post(&m_pre, &[pi_var, trans_var, rate_var, y_var], Some(z_t));
            let mut mw = valid_poisson_w.clone();
            mw.missing_mask = Some(z_t);
            assert_eq!(
                verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
                Err(CertError::LeakedVariableReference(z_var))
            );
        }

        // Mutant 5: unconstrained (non-positive) `rate` on `Poisson` -> UnprovedPositiveDefiniteness!
        {
            let mut m_pre = pre_poisson.clone();
            m_pre.state_vars[3].ty.support = Support::Real;
            let mut m_post = post_poisson.clone();
            m_post.state_vars[2].ty.support = Support::Real;
            assert!(matches!(
                verify_certificate(
                    &m_pre,
                    &m_post,
                    &seal(&m_pre, &m_post, valid_poisson_w.clone())
                ),
                Err(CertError::UnprovedPositiveDefiniteness(_))
            ));
        }

        // Mutant 6: forged `emission_family` (`PoissonLog` when pre is `Poisson`) -> InvalidHmmMarginal!
        {
            let mut mw = valid_poisson_w.clone();
            mw.emission_family = DistFamily::PoissonLog;
            assert!(matches!(
                verify_certificate(
                    &pre_poisson,
                    &post_poisson,
                    &seal(&pre_poisson, &post_poisson, mw)
                ),
                Err(CertError::InvalidHmmMarginal(_))
            ));
        }

        // Mutant 7: `discrete_var` leaked into `deterministic_vars` -> LeakedVariableReference!
        {
            let mut m_pre = pre_poisson.clone();
            m_pre.deterministic_vars.push(VarDecl {
                id: VarId(88),
                name: "z_copy".into(),
                kind: VarKind::Deterministic,
                ty: Ty {
                    dtype: Dtype::Int,
                    dims: vec![time_dim],
                    support: Support::Finite(state_dim),
                    stage: Stage::Param,
                },
                init: Some(z_ref),
                span: sp,
            });
            let mut m_post = post_poisson.clone();
            m_post.deterministic_vars = m_pre.deterministic_vars.clone();
            assert_eq!(
                verify_certificate(
                    &m_pre,
                    &m_post,
                    &seal(&m_pre, &m_post, valid_poisson_w.clone())
                ),
                Err(CertError::LeakedVariableReference(z_var))
            );
        }

        // Mutant 8: valid `Categorical` HMM with `PerStateVec` passes; mismatched `obs_var` dtype
        // (`Real` instead of `Int`) or non-`Simplex` latent probs is rejected!
        {
            let mut cat_state = state_vars[..3].to_vec();
            cat_state.push(VarDecl {
                id: emit_cat_var,
                name: "emit".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![state_dim, vocab_dim],
                    support: Support::Simplex(vocab_dim),
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            });
            let cat_data = vec![VarDecl {
                id: y_cat_var,
                name: "y_cat".into(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Int,
                    dims: vec![time_dim],
                    support: Support::Finite(vocab_dim),
                    stage: Stage::Data,
                },
                init: None,
                span: sp,
            }];
            let mut m_cat = Model::new("hmm_cat", None, sp);
            m_cat.dims = dims;
            m_cat.vars = cat_state.into_iter().chain(cat_data).collect();
            m_cat.exprs = exprs;
            m_cat.factors = vec![
                Factor {
                    id: FactorId(0),
                    plates: vec![time_dim],
                    kind: FactorKind::Dist {
                        family: DistFamily::Categorical,
                        value: z_t,
                        args: vec![trans_sel],
                        role: FactorRole::Latent,
                    },
                    modifier: None,
                    span: sp,
                },
                Factor {
                    id: FactorId(1),
                    plates: vec![time_dim],
                    kind: FactorKind::Dist {
                        family: DistFamily::Categorical,
                        value: y_cat_t,
                        args: vec![emit_cat_z],
                        role: FactorRole::Observed,
                    },
                    modifier: None,
                    span: sp,
                },
            ];
            let pre_cat = m_cat.to_constrained_density();
            let post_cat = build_post(
                &pre_cat,
                &[pi_var, trans_var, emit_cat_var, y_cat_var],
                None,
            );
            let valid_cat_w = HmmMarginalWitness {
                discrete_var: z_var,
                time_dim,
                state_dim,
                transition_factor: FactorId(0),
                emission_factor: FactorId(1),
                emission_family: DistFamily::Categorical,
                init_probs_var: pi_var,
                trans_var,
                emission_args: vec![HmmEmissionArg::PerStateVec {
                    var: emit_cat_var,
                    event_dim: vocab_dim,
                }],
                obs_var: y_cat_var,
                missing_mask: None,
                marginal_factor: FactorId(2),
            };
            assert_eq!(
                verify_certificate(
                    &pre_cat,
                    &post_cat,
                    &seal(&pre_cat, &post_cat, valid_cat_w.clone())
                ),
                Ok(()),
                "valid Categorical HMM certificate must pass"
            );

            // Mutant 8a: Categorical obs_var with Real dtype -> InvalidHmmMarginal!
            let mut bad_obs_pre = pre_cat.clone();
            bad_obs_pre.data_vars[0].ty.dtype = Dtype::Real;
            let mut bad_obs_post = post_cat.clone();
            bad_obs_post.data_vars[0].ty.dtype = Dtype::Real;
            assert!(matches!(
                verify_certificate(
                    &bad_obs_pre,
                    &bad_obs_post,
                    &seal(&bad_obs_pre, &bad_obs_post, valid_cat_w.clone())
                ),
                Err(CertError::InvalidHmmMarginal(_))
            ));

            // Mutant 8b: Categorical latent probs with Support::Real instead of Simplex -> InvalidHmmMarginal!
            let mut bad_simplex_pre = pre_cat;
            bad_simplex_pre.state_vars[3].ty.support = Support::Real;
            let mut bad_simplex_post = post_cat;
            bad_simplex_post.state_vars[2].ty.support = Support::Real;
            assert!(matches!(
                verify_certificate(
                    &bad_simplex_pre,
                    &bad_simplex_post,
                    &seal(&bad_simplex_pre, &bad_simplex_post, valid_cat_w)
                ),
                Err(CertError::InvalidHmmMarginal(_))
            ));
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn red_team_non_gaussian_conjugate_mutants_always_rejected() {
        use crate::cert::{
            ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness, NonGaussianConjugateWitness,
            RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
            RULE_CONJUGATE_GAMMA_POISSON, THEOREM_CONJUGATE_BETA_BINOMIAL,
            THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED,
            THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY, THEOREM_CONJUGATE_GAMMA_POISSON,
            THEOREM_CONJUGATE_GAMMA_POISSON_PLATED,
        };
        use numenomics_model::{KernelId, Model, Size, Ty};

        let sp = SourceSpan::SYNTHETIC;
        let mut model = Model::new("conj_cert_test", None, sp);
        let g_dim = model.add_dim("G", Size::Static(4), DimKind::Set, sp);
        let zero = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let one = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let m_var = model.add_var(
            "m",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Interval(zero, one),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let kappa_var = model.add_var(
            "kappa",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Lower(one),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let p_var = model.add_var(
            "p",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Interval(zero, one),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let n_var = model.add_var(
            "n",
            VarKind::Data,
            Ty {
                dtype: Dtype::Int,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let y_var = model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Int,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );

        let m_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(m_var),
                dims: vec![],
            },
            sp,
        );
        let k_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(kappa_var),
                dims: vec![],
            },
            sp,
        );
        let one_minus_m = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![one, m_ref],
            },
            sp,
        );
        let alpha_expr = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![m_ref, k_ref],
            },
            sp,
        );
        let beta_expr = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![one_minus_m, k_ref],
            },
            sp,
        );
        let p_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(p_var),
                dims: vec![],
            },
            sp,
        );
        let n_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(n_var),
                dims: vec![],
            },
            sp,
        );
        let y_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let g_idx = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: vec![],
            },
            sp,
        );
        let p_g = model.exprs.push(
            ExprKind::Gather {
                source: p_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let n_g = model.exprs.push(
            ExprKind::Gather {
                source: n_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let y_g = model.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );

        model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Beta,
                value: p_g,
                args: vec![alpha_expr, beta_expr],
                role: FactorRole::Latent,
            },
            sp,
        );
        model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Binomial,
                value: y_g,
                args: vec![n_g, p_g],
                role: FactorRole::Observed,
            },
            sp,
        );

        let pre = model.to_constrained_density();
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != p_var);
        post.factors.clear();
        let y_call_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let call_args = vec![alpha_expr, beta_expr, y_call_ref, n_g];
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(ConjugateFamily::BetaBinomial.marginal_kernel().to_owned()),
                args: call_args.clone(),
            },
            sp,
        );
        let recon_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(
                    ConjugateFamily::BetaBinomial
                        .reconstruct_kernel()
                        .to_owned(),
                ),
                args: call_args,
            },
            sp,
        );
        let mut scope = vec![m_var, kappa_var, n_var];
        scope.sort_unstable();
        post.factors.push(Factor {
            id: FactorId(2),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });

        let valid_w = NonGaussianConjugateWitness {
            family: ConjugateFamily::BetaBinomial,
            eliminated_var: p_var,
            plate_dim: Some(g_dim),
            event_dim: None,
            prior_factor_id: FactorId(0),
            prior_param1: alpha_expr,
            prior_param2: Some(beta_expr),
            obs_factors: vec![ConjugateObsWitness {
                factor_id: FactorId(1),
                access: ConjugateObsAccess::DirectPlate,
                obs_var: y_var,
                aux_expr: Some(n_g),
            }],
            marginal_factor_id: FactorId(2),
            reconstruct_expr: recon_expr,
        };
        let seal = |pr: &Density<Constrained>,
                    po: &Density<Constrained>,
                    rule: &str,
                    thm: &str,
                    w: NonGaussianConjugateWitness| {
            RewriteCertificate::seal(
                rule,
                thm,
                pr.model_hash,
                pr.content_hash(),
                po.content_hash(),
                CertWitness::NonGaussianConjugate(w),
            )
        };

        // 1. Valid Beta-Binomial certificate passes.
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone(),
            ),
        )
        .expect("valid Beta-Binomial conjugate cert must pass");

        // 2. Mutant: mismatched theorem name -> UnknownTheorem!
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal(
                    &pre,
                    &post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_GAMMA_POISSON,
                    valid_w.clone()
                )
            ),
            Err(CertError::UnknownTheorem { .. })
        ));

        // 3. Mutant: non-natural truncated support on `p` -> InvalidEliminatedVar!
        let mut trunc_pre = pre.clone();
        trunc_pre.state_vars[2].ty.support = Support::Real;
        assert!(matches!(
            verify_certificate(
                &trunc_pre,
                &post,
                &seal(
                    &trunc_pre,
                    &post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w.clone()
                )
            ),
            Err(CertError::InvalidEliminatedVar(_, _))
        ));

        // 4. Mutant: unproved positivity on `kappa` (Support::Real) -> UnprovedPositiveDefiniteness!
        let mut unpos_pre = pre.clone();
        unpos_pre.state_vars[1].ty.support = Support::Real;
        let mut unpos_post = post.clone();
        unpos_post.state_vars[1].ty.support = Support::Real;
        assert!(matches!(
            verify_certificate(
                &unpos_pre,
                &unpos_post,
                &seal(
                    &unpos_pre,
                    &unpos_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w.clone()
                )
            ),
            Err(CertError::UnprovedPositiveDefiniteness(_))
        ));

        // 5. Mutant: tampered reconstruct_expr pointing to marg_expr -> InvalidPostFactors!
        let mut bad_recon = valid_w.clone();
        bad_recon.reconstruct_expr = marg_expr;
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal(
                    &pre,
                    &post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    bad_recon
                )
            ),
            Err(CertError::InvalidPostFactors(_))
        ));

        // 6. Mutant: multi-observation Beta-Binomial claiming raw 1-obs-per-latent
        //    `betaBinom_plate_fiberwise_sound` instead of the aggregated receipt tag -> UnknownTheorem!
        let mut multi_obs_w = valid_w.clone();
        let dup_obs = multi_obs_w.obs_factors[0].clone();
        multi_obs_w.obs_factors.push(dup_obs);
        assert_eq!(
            multi_obs_w.expected_theorem(),
            THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED
        );
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal(
                    &pre,
                    &post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    multi_obs_w
                )
            ),
            Err(CertError::UnknownTheorem { .. })
        ));

        // 7. Mutant: Dirichlet-Multinomial claiming raw pointwise identity without the
        //    explicit trusted simplex fiberwise composition tag -> UnknownTheorem!
        let mut dm_w = valid_w.clone();
        dm_w.family = ConjugateFamily::DirichletMultinomial;
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal(
                    &pre,
                    &post,
                    RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
                    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY,
                    dm_w
                )
            ),
            Err(CertError::UnknownTheorem { .. })
        ));

        // 8. Mutant: plated Gamma-Poisson (`plate_dim.is_some()`) claiming raw scalar
        //    `gammaPoisson_prod_fiberwise_sound` without `+trusted:plate_fiberwise_composition`
        //    -> UnknownTheorem!
        let mut plated_gp_w = valid_w.clone();
        plated_gp_w.family = ConjugateFamily::GammaPoisson;
        assert!(plated_gp_w.plate_dim.is_some());
        assert_eq!(
            plated_gp_w.expected_theorem(),
            THEOREM_CONJUGATE_GAMMA_POISSON_PLATED
        );
        assert!(matches!(
            verify_certificate(
                &pre,
                &post,
                &seal(
                    &pre,
                    &post,
                    RULE_CONJUGATE_GAMMA_POISSON,
                    THEOREM_CONJUGATE_GAMMA_POISSON,
                    plated_gp_w
                )
            ),
            Err(CertError::UnknownTheorem { .. })
        ));

        // 9. [Hostile Gate P0-4] Mutant: tampered `post.user_odes` -> REJECTED!
        let mut ode_post = post.clone();
        ode_post.user_odes.push(numenomics_model::UserOdeDef {
            id: 0,
            time_var: VarId(99),
            state_var: VarId(98),
            state_dim: g_dim,
            rhs: zero,
            stiff: false,
            span: sp,
        });
        assert!(
            verify_certificate(
                &pre,
                &ode_post,
                &seal(
                    &pre,
                    &ode_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w.clone()
                )
            )
            .is_err(),
            "verify_non_gaussian_conjugate MUST reject altered post.user_odes"
        );

        // 9b. Mutant: tampered `post.user_algebras` -> REJECTED!
        let mut alg_tamper_post = post.clone();
        alg_tamper_post
            .user_algebras
            .push(numenomics_model::UserAlgebraDef {
                id: 0,
                state_var: VarId(98),
                state_dim: g_dim,
                residual: zero,
                span: sp,
            });
        assert!(
            verify_certificate(
                &pre,
                &alg_tamper_post,
                &seal(
                    &pre,
                    &alg_tamper_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w.clone()
                )
            )
            .is_err(),
            "verify_non_gaussian_conjugate MUST reject altered post.user_algebras"
        );

        // 9c. Mutant: surviving factor calls `algebra_solver` whose `UserAlgebraDef::residual`
        //     captures the eliminated variable `p` -> REJECTED (hits `expr_refs_var_inner`)!
        let mut alg_pre = pre.clone();
        let alg_call_expr = alg_pre.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(format!("{}0", numenomics_model::ALGEBRA_SOLVER_USER_PREFIX)),
                args: vec![zero],
            },
            sp,
        );
        let alg_def = numenomics_model::UserAlgebraDef {
            id: 0,
            state_var: VarId(98),
            state_dim: g_dim,
            residual: p_ref,
            span: sp,
        };
        alg_pre.user_algebras.push(alg_def);
        let alg_surviving_factor = Factor {
            id: FactorId(99),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: alg_call_expr,
                scope: vec![],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        };
        alg_pre.factors.push(alg_surviving_factor.clone());
        let mut alg_post = alg_pre.clone();
        alg_post.state_vars.retain(|v| v.id != p_var);
        alg_post.factors.retain(|f| f.id == FactorId(99));
        let alg_y_ref = alg_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let alg_call_args = vec![alpha_expr, beta_expr, alg_y_ref, n_g];
        let alg_marg_expr = alg_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(ConjugateFamily::BetaBinomial.marginal_kernel().to_owned()),
                args: alg_call_args.clone(),
            },
            sp,
        );
        let alg_recon_expr = alg_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(
                    ConjugateFamily::BetaBinomial
                        .reconstruct_kernel()
                        .to_owned(),
                ),
                args: alg_call_args,
            },
            sp,
        );
        let mut alg_scope = vec![m_var, kappa_var, n_var];
        alg_scope.sort_unstable();
        alg_post.factors.push(Factor {
            id: FactorId(2),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: alg_marg_expr,
                scope: alg_scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut alg_w = valid_w.clone();
        alg_w.reconstruct_expr = alg_recon_expr;
        assert!(
            matches!(
                verify_certificate(
                    &alg_pre,
                    &alg_post,
                    &seal(
                        &alg_pre,
                        &alg_post,
                        RULE_CONJUGATE_BETA_BINOMIAL,
                        THEOREM_CONJUGATE_BETA_BINOMIAL,
                        alg_w
                    )
                ),
                Err(CertError::LeakedVariableReference(v)) if v == p_var
            ),
            "verify_non_gaussian_conjugate MUST reject forged cert with LeakedVariableReference when algebra_solver residual captures eliminated p"
        );
        // Also verify all 5 plate/var traversal helpers descend into `UserAlgebraDef::residual`.
        let mut alg_plate_d = alg_pre.clone();
        let plate_atom = alg_plate_d.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: vec![],
            },
            sp,
        );
        let alg_plate_call = alg_plate_d.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(format!("{}1", numenomics_model::ALGEBRA_SOLVER_USER_PREFIX)),
                args: vec![zero],
            },
            sp,
        );
        alg_plate_d
            .user_algebras
            .push(numenomics_model::UserAlgebraDef {
                id: 1,
                state_var: VarId(97),
                state_dim: g_dim,
                residual: plate_atom,
                span: sp,
            });
        assert!(expr_refs_var(&alg_pre, alg_call_expr, p_var));
        assert!(expr_has_plate_index(&alg_plate_d, alg_plate_call));
        assert!(expr_has_free_plate_index(&alg_plate_d, alg_plate_call));
        assert!(!expr_plate_indices_subset(
            &alg_plate_d,
            alg_plate_call,
            DimId(99)
        ));
        assert!(expr_plate_indices_subset(
            &alg_plate_d,
            alg_plate_call,
            g_dim
        ));
        assert!(!dynamic_expr_plate_indices_subset(
            &alg_plate_d,
            alg_plate_call,
            None,
            0
        ));

        // 10. [Hostile Gate P0-4] Mutant: signed-zero `+0.0` -> `-0.0` mutation in `post.exprs` -> REJECTED!
        let mut neg_zero_post = post.clone();
        let mut rebuilt = numenomics_model::ExprStore::default();
        for (idx, node) in post.exprs.nodes().iter().enumerate() {
            if idx == zero.0 as usize {
                rebuilt.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(-0.0)),
                        dims: vec![],
                    },
                    node.span,
                );
            } else {
                rebuilt.push(node.kind.clone(), node.span);
            }
        }
        neg_zero_post.exprs = rebuilt;
        assert!(
            verify_certificate(
                &pre,
                &neg_zero_post,
                &seal(
                    &pre,
                    &neg_zero_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w.clone()
                )
            )
            .is_err(),
            "verify_non_gaussian_conjugate MUST reject bit-level +0.0 vs -0.0 mutation in post.exprs"
        );

        // 11. [Hostile Gate P0-4] Mutant: cyclic / forward-ref appended expression in `post.exprs` -> REJECTED!
        let mut cyclic_post = post.clone();
        #[allow(clippy::cast_possible_truncation)]
        let self_id = ExprId(cyclic_post.exprs.len() as u32);
        cyclic_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Neg,
                args: vec![self_id],
            },
            sp,
        );
        assert!(
            verify_certificate(
                &pre,
                &cyclic_post,
                &seal(
                    &pre,
                    &cyclic_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    valid_w
                )
            )
            .is_err(),
            "verify_non_gaussian_conjugate MUST reject forward-ref/cyclic post.exprs suffix"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn hostile_gate_p0_3_p0_4_p1_2_cert_verifier_tamper_controls() {
        use numenomics_model::{KernelId, Model, Size, Ty, UserOdeDef, VarDecl};

        let sp = SourceSpan::SYNTHETIC;

        // ---- A. HelmertCollapse: ODE capture bypass (P0-3), duplicate names (P0-4), bad scope (P0-4) ----
        let mut hc_model = Model::new("hc_tamper_test", None, sp);
        let g_dim = hc_model.add_dim("G", Size::Static(4), DimKind::Set, sp);
        let t_dim = hc_model.add_dim("T", Size::Static(2), DimKind::Seq, sp);
        let zero = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let one = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let two = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: vec![],
            },
            sp,
        );
        let mu_var = hc_model.add_var(
            "mu",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let sigma_var = hc_model.add_var(
            "sigma",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Lower(zero),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let u_var = hc_model.add_var(
            "u",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let y_var = hc_model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let mu_eff_var = VarId(10);
        let u_zs_var = VarId(11);
        let ode_t_var = VarId(20);
        let ode_z_var = VarId(21);

        let mu_ref = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(mu_var),
                dims: vec![],
            },
            sp,
        );
        let sigma_ref = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_var),
                dims: vec![],
            },
            sp,
        );
        let u_ref = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![],
            },
            sp,
        );
        let y_ref = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let g_idx = hc_model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: vec![],
            },
            sp,
        );
        let u_g = hc_model.exprs.push(
            ExprKind::Gather {
                source: u_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let y_g = hc_model.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let mu_plus_u_g = hc_model.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![mu_ref, u_g],
            },
            sp,
        );
        // An ODE RHS that captures standalone `mu`!
        let ode_rhs_captures_mu = hc_model.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![mu_ref, one],
            },
            sp,
        );
        let ode_call_expr = hc_model.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new("ode.user_rk45.0"),
                args: vec![one],
            },
            sp,
        );
        hc_model.factors = vec![
            Factor {
                id: FactorId(0),
                plates: vec![],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: mu_ref,
                    args: vec![zero, two],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![g_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: u_g,
                    args: vec![zero, sigma_ref],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(2),
                plates: vec![g_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: y_g,
                    args: vec![mu_plus_u_g, one],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
        ];
        let base_pre = hc_model.to_constrained_density();

        let mut valid_hc_post = base_pre.clone();
        valid_hc_post.state_vars[0] = VarDecl {
            id: mu_eff_var,
            name: "mu_eff".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        };
        valid_hc_post.state_vars[2] = VarDecl {
            id: u_zs_var,
            name: "u_zs".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::ZeroSum(g_dim),
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        };
        let mu_eff_ref = valid_hc_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(mu_eff_var),
                dims: vec![],
            },
            sp,
        );
        let u_zs_ref = valid_hc_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_zs_var),
                dims: vec![],
            },
            sp,
        );
        let u_zs_g = valid_hc_post.exprs.push(
            ExprKind::Gather {
                source: u_zs_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let mu_eff_plus_u_zs = valid_hc_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![mu_eff_ref, u_zs_g],
            },
            sp,
        );
        let collapsed_expr = valid_hc_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(HELMERT_COLLAPSED_PRIOR_KERNEL),
                args: vec![mu_eff_ref, u_zs_ref, zero, two, sigma_ref],
            },
            sp,
        );
        valid_hc_post.factors = vec![
            Factor {
                id: FactorId(2),
                plates: vec![g_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: y_g,
                    args: vec![mu_eff_plus_u_zs, one],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(3),
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: collapsed_expr,
                    scope: vec![sigma_var, mu_eff_var, u_zs_var],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            },
        ];

        let hc_w = HelmertCollapseWitness {
            intercept_var: mu_var,
            group_var: u_var,
            plate_dim: g_dim,
            mu_eff_var,
            u_zs_var,
            intercept_prior_factor: FactorId(0),
            group_prior_factor: FactorId(1),
            mu_0: zero,
            tau_0: two,
            sigma: sigma_ref,
            collapsed_prior_factor: FactorId(3),
            non_centered_zs: false,
        };
        let seal_hc = |pr: &Density<Constrained>, po: &Density<Constrained>| {
            RewriteCertificate::seal(
                RULE_HELMERT_COLLAPSE,
                THEOREM_HELMERT_COLLAPSE,
                pr.model_hash,
                pr.content_hash(),
                po.content_hash(),
                CertWitness::HelmertCollapse(hc_w.clone()),
            )
        };

        // Control: valid Helmert collapse passes.
        verify_certificate(
            &base_pre,
            &valid_hc_post,
            &seal_hc(&base_pre, &valid_hc_post),
        )
        .expect("valid HelmertCollapse must pass");

        // Mutant A1 [P0-3]: ODE RHS captures standalone `mu`, called from surviving factor -> REJECTED!
        let mut ode_pre = base_pre.clone();
        ode_pre.user_odes.push(UserOdeDef {
            id: 0,
            time_var: ode_t_var,
            state_var: ode_z_var,
            state_dim: t_dim,
            rhs: ode_rhs_captures_mu,
            stiff: false,
            span: sp,
        });
        ode_pre.factors.push(Factor {
            id: FactorId(9),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: ode_call_expr,
                scope: vec![mu_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut ode_post = valid_hc_post.clone();
        ode_post.user_odes = ode_pre.user_odes.clone();
        ode_post.factors.push(Factor {
            id: FactorId(9),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: ode_call_expr,
                scope: vec![mu_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        assert!(
            verify_certificate(&ode_pre, &ode_post, &seal_hc(&ode_pre, &ode_post)).is_err(),
            "verify_helmert_collapse MUST reject forged certificate when user ODE RHS captures mu"
        );

        // Mutant A2 [P0-4]: duplicate `mu_eff.name == u_zs.name` -> REJECTED!
        let mut dup_name_post = valid_hc_post.clone();
        dup_name_post.state_vars[2].name = "mu_eff".into();
        assert!(
            verify_certificate(
                &base_pre,
                &dup_name_post,
                &seal_hc(&base_pre, &dup_name_post)
            )
            .is_err(),
            "verify_helmert_collapse MUST reject duplicate mu_eff.name == u_zs.name"
        );

        // Mutant A3 [P0-4]: non-canonical Potential.scope on `collapsed_prior_factor` -> REJECTED!
        let mut bad_scope_post = valid_hc_post.clone();
        if let FactorKind::Potential { scope, .. } = &mut bad_scope_post.factors[1].kind {
            *scope = vec![mu_eff_var]; // omitted sigma_var and u_zs_var
        }
        assert!(
            verify_certificate(
                &base_pre,
                &bad_scope_post,
                &seal_hc(&base_pre, &bad_scope_post)
            )
            .is_err(),
            "verify_helmert_collapse MUST reject non-canonical collapsed_prior_factor scope"
        );

        // Mutant A4 [Astra R1 P1 #3]: stale or forged surviving Potential.scope -> REJECTED!
        let mut pot_pre = base_pre.clone();
        pot_pre.factors.push(Factor {
            id: FactorId(8),
            plates: vec![g_dim],
            kind: FactorKind::Potential {
                expr: mu_plus_u_g,
                scope: vec![mu_var, u_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut pot_post_ok = valid_hc_post.clone();
        pot_post_ok.factors.push(Factor {
            id: FactorId(8),
            plates: vec![g_dim],
            kind: FactorKind::Potential {
                expr: mu_eff_plus_u_zs,
                scope: vec![mu_eff_var, u_zs_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        verify_certificate(&pot_pre, &pot_post_ok, &seal_hc(&pot_pre, &pot_post_ok))
            .expect("surviving Potential with rewritten canonical scope must pass");
        let mut pot_post_stale = pot_post_ok.clone();
        if let FactorKind::Potential { scope, .. } = &mut pot_post_stale.factors[2].kind {
            *scope = vec![mu_var, u_var]; // stale pre-collapse scope!
        }
        assert!(
            verify_certificate(
                &pot_pre,
                &pot_post_stale,
                &seal_hc(&pot_pre, &pot_post_stale)
            )
            .is_err(),
            "verify_helmert_collapse MUST reject stale surviving Potential.scope"
        );
        let mut pot_post_forged = pot_post_ok;
        if let FactorKind::Potential { scope, .. } = &mut pot_post_forged.factors[2].kind {
            *scope = vec![mu_eff_var]; // missing u_zs_var
        }
        assert!(
            verify_certificate(
                &pot_pre,
                &pot_post_forged,
                &seal_hc(&pot_pre, &pot_post_forged)
            )
            .is_err(),
            "verify_helmert_collapse MUST reject forged surviving Potential.scope"
        );

        // Mutant A5 [Astra R1 P2 #4]: replacement state decl metadata (kind/stage/init) -> REJECTED!
        let mut bad_hc_kind = valid_hc_post.clone();
        bad_hc_kind.state_vars[0].kind = VarKind::Deterministic;
        assert!(
            verify_certificate(&base_pre, &bad_hc_kind, &seal_hc(&base_pre, &bad_hc_kind)).is_err(),
            "verify_helmert_collapse MUST reject non-Param mu_eff"
        );
        let mut bad_hc_stage = valid_hc_post.clone();
        bad_hc_stage.state_vars[2].ty.stage = Stage::Data;
        assert!(
            verify_certificate(&base_pre, &bad_hc_stage, &seal_hc(&base_pre, &bad_hc_stage))
                .is_err(),
            "verify_helmert_collapse MUST reject Stage::Data u_zs"
        );
        let mut bad_hc_init = valid_hc_post.clone();
        bad_hc_init.state_vars[0].init = Some(zero);
        assert!(
            verify_certificate(&base_pre, &bad_hc_init, &seal_hc(&base_pre, &bad_hc_init)).is_err(),
            "verify_helmert_collapse MUST reject non-None init on mu_eff"
        );

        // ---- B. PartialCenter [P0-4]: alpha_bits.len() != 1 && != static plate_dim size ----
        let pc_var = VarId(12);
        let build_pc = |alphas: &[f64]| {
            let mut pc_post = base_pre.clone();
            pc_post.state_vars[2] = VarDecl {
                id: pc_var,
                name: "u_pc".into(),
                kind: VarKind::Param,
                ty: base_pre.state_vars[2].ty.clone(),
                init: None,
                span: sp,
            };
            let z_ref = pc_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(pc_var),
                    dims: vec![],
                },
                sp,
            );
            let mut a_exprs = Vec::new();
            let mut a_bits = Vec::new();
            for &a in alphas {
                a_bits.push(a.to_bits());
                a_exprs.push(pc_post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(a)),
                        dims: vec![],
                    },
                    sp,
                ));
            }
            let mut fwd_args = vec![zero, sigma_ref, z_ref];
            fwd_args.extend_from_slice(&a_exprs);
            let fwd_init = pc_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
                    args: fwd_args,
                },
                sp,
            );
            let mut det = base_pre.state_vars[2].clone();
            det.kind = VarKind::Deterministic;
            det.init = Some(fwd_init);
            pc_post.deterministic_vars.push(det);

            let mut prior_args = vec![z_ref, sigma_ref];
            prior_args.extend_from_slice(&a_exprs);
            let prior_e = pc_post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(PARTIAL_CENTER_PRIOR_KERNEL),
                    args: prior_args,
                },
                sp,
            );
            pc_post.factors.retain(|f| f.id != FactorId(1));
            pc_post.factors.push(Factor {
                id: FactorId(4),
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: prior_e,
                    scope: vec![sigma_var, pc_var],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let w = PartialCenterWitness {
                centered_var: u_var,
                partial_var: pc_var,
                plate_dim: g_dim,
                prior_factor_id: FactorId(1),
                partial_prior_factor_id: FactorId(4),
                loc: zero,
                scale: sigma_ref,
                alpha_bits: a_bits,
            };
            let cert = RewriteCertificate::seal(
                RULE_PARTIAL_CENTER,
                THEOREM_PARTIAL_CENTER,
                base_pre.model_hash,
                base_pre.content_hash(),
                pc_post.content_hash(),
                CertWitness::PartialCenter(w),
            );
            (pc_post, cert)
        };

        // Valid lengths for static plate_dim size 4: 1 (uniform) and 4 (per-group).
        let (pc_ok1, cert_ok1) = build_pc(&[0.5]);
        verify_certificate(&base_pre, &pc_ok1, &cert_ok1).expect("alpha len 1 valid");
        let (pc_ok4, cert_ok4) = build_pc(&[0.1, 0.3, 0.7, 0.9]);
        verify_certificate(&base_pre, &pc_ok4, &cert_ok4).expect("alpha len 4 valid");

        // Invalid lengths for static plate_dim size 4: 2 and 5 -> REJECTED!
        let (pc_bad2, cert_bad2) = build_pc(&[0.2, 0.8]);
        assert!(
            verify_certificate(&base_pre, &pc_bad2, &cert_bad2).is_err(),
            "verify_partial_center MUST reject alpha_bits.len()=2 for static plate_dim size 4"
        );
        let (pc_bad5, cert_bad5) = build_pc(&[0.1, 0.2, 0.3, 0.4, 0.5]);
        assert!(
            verify_certificate(&base_pre, &pc_bad5, &cert_bad5).is_err(),
            "verify_partial_center MUST reject alpha_bits.len()=5 for static plate_dim size 4"
        );

        // [Astra R1 P2 #4] PartialCenter replacement state decl metadata (kind/stage/init) -> REJECTED!
        let reseal_pc = |po: &Density<Constrained>, base_cert: &RewriteCertificate| {
            RewriteCertificate::seal(
                RULE_PARTIAL_CENTER,
                THEOREM_PARTIAL_CENTER,
                base_pre.model_hash,
                base_pre.content_hash(),
                po.content_hash(),
                base_cert.witness.clone(),
            )
        };
        let mut pc_bad_kind = pc_ok1.clone();
        pc_bad_kind.state_vars[2].kind = VarKind::Deterministic;
        assert!(
            verify_certificate(&base_pre, &pc_bad_kind, &reseal_pc(&pc_bad_kind, &cert_ok1))
                .is_err(),
            "verify_partial_center MUST reject non-Param partial_var"
        );
        let mut pc_bad_stage = pc_ok1.clone();
        pc_bad_stage.state_vars[2].ty.stage = Stage::Data;
        assert!(
            verify_certificate(
                &base_pre,
                &pc_bad_stage,
                &reseal_pc(&pc_bad_stage, &cert_ok1)
            )
            .is_err(),
            "verify_partial_center MUST reject Stage::Data partial_var"
        );
        let mut pc_bad_init = pc_ok1.clone();
        pc_bad_init.state_vars[2].init = Some(zero);
        assert!(
            verify_certificate(&base_pre, &pc_bad_init, &reseal_pc(&pc_bad_init, &cert_ok1))
                .is_err(),
            "verify_partial_center MUST reject non-None init on partial_var"
        );

        // ---- C. Kronecker GP [P1-2]: non-canonical Potential.scope -> REJECTED! ----
        let mut kmodel = Model::new("kgp_scope_test", None, sp);
        let d1 = kmodel.add_dim("N1", Size::Static(3), DimKind::Set, sp);
        let d2 = kmodel.add_dim("N2", Size::Static(3), DimKind::Set, sp);
        let k_zero = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let k_one = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let pos_ty = Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(k_zero),
            stage: Stage::Param,
        };
        let alpha1 = kmodel.add_var("alpha1", VarKind::Param, pos_ty.clone(), None, sp);
        let ell1 = kmodel.add_var("ell1", VarKind::Param, pos_ty.clone(), None, sp);
        let alpha2 = kmodel.add_var("alpha2", VarKind::Param, pos_ty.clone(), None, sp);
        let ell2 = kmodel.add_var("ell2", VarKind::Param, pos_ty.clone(), None, sp);
        let obs_sd_v = kmodel.add_var("sigma", VarKind::Param, pos_ty, None, sp);
        let x1_v = kmodel.add_var(
            "x1",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![d1],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let x2_v = kmodel.add_var(
            "x2",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![d2],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let y_grid_v = kmodel.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![d1, d2],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let a1_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(alpha1),
                dims: vec![],
            },
            sp,
        );
        let l1_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(ell1),
                dims: vec![],
            },
            sp,
        );
        let a2_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(alpha2),
                dims: vec![],
            },
            sp,
        );
        let l2_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(ell2),
                dims: vec![],
            },
            sp,
        );
        let sd_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_sd_v),
                dims: vec![],
            },
            sp,
        );
        let sd2_e = kmodel.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![sd_e, sd_e],
            },
            sp,
        );
        let x1_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x1_v),
                dims: vec![],
            },
            sp,
        );
        let x2_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x2_v),
                dims: vec![],
            },
            sp,
        );
        let y_e = kmodel.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_grid_v),
                dims: vec![],
            },
            sp,
        );
        let cov_e = kmodel.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kron(
                    Box::new(LinOp::Kernel {
                        dim: d1,
                        kernel: GpKernel::Rbf,
                        inputs: x1_e,
                        params: vec![a1_e, l1_e],
                    }),
                    Box::new(LinOp::Kernel {
                        dim: d2,
                        kernel: GpKernel::Rbf,
                        inputs: x2_e,
                        params: vec![a2_e, l2_e],
                    }),
                ),
                LinOp::Kron(
                    Box::new(LinOp::Diag {
                        dim: d1,
                        diag: sd2_e,
                    }),
                    Box::new(LinOp::Diag {
                        dim: d2,
                        diag: k_one,
                    }),
                ),
            ])),
            sp,
        );
        kmodel.factors = vec![Factor {
            id: FactorId(0),
            plates: vec![],
            kind: FactorKind::Dist {
                family: DistFamily::MvNormal,
                value: y_e,
                args: vec![k_zero, cov_e],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        }];
        let kgp_pre = kmodel.to_constrained_density();
        let mut kgp_post = kgp_pre.clone();
        let marg_call = kgp_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_KRONECKER_GP_MARGINAL),
                args: vec![k_zero, x1_e, x2_e, y_e, sd_e, a1_e, l1_e, a2_e, l2_e],
            },
            sp,
        );
        kgp_post.factors = vec![Factor {
            id: FactorId(1),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: marg_call,
                scope: vec![alpha1, ell1, alpha2, ell2, obs_sd_v, x1_v, x2_v, y_grid_v],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        }];
        let kgp_w = KroneckerGpWitness {
            eliminated_var: None,
            dim1: d1,
            dim2: d2,
            prior_factor_id: None,
            obs_factor_id: FactorId(0),
            prior_mean: k_zero,
            kernel1: GpKernel::Rbf,
            inputs1: x1_e,
            params1: vec![a1_e, l1_e],
            jitter1: None,
            kernel2: GpKernel::Rbf,
            inputs2: x2_e,
            params2: vec![a2_e, l2_e],
            jitter2: None,
            obs_var: y_grid_v,
            obs_sd: sd_e,
            marginal_factor_id: FactorId(1),
            reconstruct_expr: None,
        };
        let seal_kgp = |po: &Density<Constrained>| {
            RewriteCertificate::seal(
                RULE_KRONECKER_GP_MARGINAL,
                THEOREM_KRONECKER_GP_MARGINAL,
                kgp_pre.model_hash,
                kgp_pre.content_hash(),
                po.content_hash(),
                CertWitness::KroneckerGp(kgp_w.clone()),
            )
        };
        verify_certificate(&kgp_pre, &kgp_post, &seal_kgp(&kgp_post))
            .expect("canonical Kronecker GP scope must pass");

        // Mutant C1 [P1-2]: subset scope (only `y_grid_v`, omitting hyperparameters) -> REJECTED!
        let mut kgp_subset = kgp_post.clone();
        if let FactorKind::Potential { scope, .. } = &mut kgp_subset.factors[0].kind {
            *scope = vec![y_grid_v];
        }
        assert!(
            verify_certificate(&kgp_pre, &kgp_subset, &seal_kgp(&kgp_subset)).is_err(),
            "verify_kronecker_gp MUST reject permissive subset Potential.scope"
        );

        // Mutant C2 [P1-2]: extra bogus variable in scope -> REJECTED!
        let mut kgp_extra = kgp_post;
        if let FactorKind::Potential { scope, .. } = &mut kgp_extra.factors[0].kind {
            scope.push(VarId(999));
        }
        assert!(
            verify_certificate(&kgp_pre, &kgp_extra, &seal_kgp(&kgp_extra)).is_err(),
            "verify_kronecker_gp MUST reject extra variable in Potential.scope"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn verify_thin_qr_rejects_tampered_theta_stage_or_init() {
        use numenomics_model::{KernelId, Size, Ty, VarDecl};

        let sp = SourceSpan::SYNTHETIC;
        let mut model = Model::new("thin_qr_tamper", None, sp);
        let n_dim = model.add_dim("N", Size::Static(4), DimKind::Set, sp);
        let p_dim = model.add_dim("P", Size::Static(2), DimKind::Set, sp);
        let x_v = model.add_var(
            "X",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim, p_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let y_v = model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let beta_v = model.add_var(
            "beta",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let x_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_v),
                dims: vec![],
            },
            sp,
        );
        let beta_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(beta_v),
                dims: vec![],
            },
            sp,
        );
        let y_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: vec![],
            },
            sp,
        );
        let zero_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let one_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let x_beta_e = model.exprs.push(
            ExprKind::Contract {
                inputs: vec![(x_e, vec![0, 1]), (beta_e, vec![1])],
                output: vec![0],
            },
            sp,
        );
        model.factors = vec![
            Factor {
                id: FactorId(0),
                plates: vec![],
                kind: FactorKind::Dist {
                    value: beta_e,
                    family: DistFamily::Normal,
                    args: vec![zero_e, one_e],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![],
                kind: FactorKind::Dist {
                    value: y_e,
                    family: DistFamily::Normal,
                    args: vec![x_beta_e, one_e],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
        ];

        let pre = model.to_constrained_density();
        let theta_v = VarId(99);
        let mut post = pre.clone();
        post.state_vars[0] = VarDecl {
            id: theta_v,
            name: "beta__qr_theta".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        };
        let q_ast_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_Q_AST_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        let r_ast_inv_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_R_AST_INV_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        let theta_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(theta_v),
                dims: vec![],
            },
            sp,
        );
        let beta_init = post.exprs.push(
            ExprKind::Contract {
                inputs: vec![(r_ast_inv_e, vec![0, 1]), (theta_e, vec![1])],
                output: vec![0],
            },
            sp,
        );
        let q_theta_e = post.exprs.push(
            ExprKind::Contract {
                inputs: vec![(q_ast_e, vec![0, 1]), (theta_e, vec![1])],
                output: vec![0],
            },
            sp,
        );
        let jac_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_LOG_ABS_DET_INV_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        post.deterministic_vars.push(VarDecl {
            id: beta_v,
            name: "beta".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: Some(beta_init),
            span: sp,
        });
        post.factors[1].kind = FactorKind::Dist {
            value: y_e,
            family: DistFamily::Normal,
            args: vec![q_theta_e, one_e],
            role: FactorRole::Observed,
        };
        post.factors.push(Factor {
            id: FactorId(2),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: jac_e,
                scope: vec![x_v],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });

        let w = ThinQrWitness {
            beta_var: beta_v,
            theta_var: theta_v,
            design_var: x_v,
            obs_dim: n_dim,
            pred_dim: p_dim,
            q_ast_expr: q_ast_e,
            r_ast_inv_expr: r_ast_inv_e,
            jacobian_factor_id: FactorId(2),
            rewritten_sites: vec![(x_beta_e, q_theta_e)],
        };
        let seal = |po: &Density<Constrained>| {
            RewriteCertificate::seal(
                RULE_THIN_QR,
                THEOREM_THIN_QR,
                pre.model_hash,
                pre.content_hash(),
                po.content_hash(),
                CertWitness::ThinQr(w.clone()),
            )
        };
        verify_certificate(&pre, &post, &seal(&post)).expect("valid thin_qr must pass");

        // Tamper 1: forge `theta.ty.stage = Stage::Data` -> MUST be rejected.
        let mut bad_stage = post.clone();
        bad_stage.state_vars[0].ty.stage = Stage::Data;
        assert!(
            verify_certificate(&pre, &bad_stage, &seal(&bad_stage)).is_err(),
            "verify_thin_qr MUST reject theta with Stage::Data"
        );

        // Tamper 2: forge `theta.init = Some(...)` -> MUST be rejected.
        let mut bad_init = post;
        bad_init.state_vars[0].init = Some(zero_e);
        assert!(
            verify_certificate(&pre, &bad_init, &seal(&bad_init)).is_err(),
            "verify_thin_qr MUST reject theta with non-None init"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn helmert_zero_mean_certificate_tamper_and_soundness_checks() {
        use numenomics_model::{KernelId, Model, Size, Ty, VarDecl};

        let sp = SourceSpan::SYNTHETIC;
        let mut model = Model::new("hzm_tamper", None, sp);
        let g_dim = model.add_dim("G", Size::Static(4), DimKind::Seq, sp);
        let zero = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let one = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let two = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: vec![],
            },
            sp,
        );
        let sigma_var = model.add_var(
            "sigma",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Lower(zero),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let u_var = model.add_var(
            "u",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let y_var = model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let u_zs_var = VarId(y_var.0 + 1);

        let sigma_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_var),
                dims: vec![],
            },
            sp,
        );
        let u_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![],
            },
            sp,
        );
        let y_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let g_idx = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: vec![],
            },
            sp,
        );
        let u_g = model.exprs.push(
            ExprKind::Gather {
                source: u_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let y_g = model.exprs.push(
            ExprKind::Gather {
                source: y_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let u_mean = model.exprs.push(
            ExprKind::Reduce {
                op: ReduceOp::Mean,
                arg: u_ref,
                dims: vec![g_dim],
            },
            sp,
        );
        let u_centered = model.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![u_g, u_mean],
            },
            sp,
        );

        model.add_factor(
            vec![],
            FactorKind::Dist {
                family: DistFamily::HalfNormal,
                value: sigma_ref,
                args: vec![two],
                role: FactorRole::Latent,
            },
            sp,
        );
        let u_prior_fid = model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: u_g,
                args: vec![zero, sigma_ref],
                role: FactorRole::Latent,
            },
            sp,
        );
        let obs_fid = model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_g,
                args: vec![u_centered, one],
                role: FactorRole::Observed,
            },
            sp,
        );
        let pre = model.to_constrained_density();

        let mut post = pre.clone();
        post.state_vars[1] = VarDecl {
            id: u_zs_var,
            name: "u_zs".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::ZeroSum(g_dim),
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        };
        let u_zs_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_zs_var),
                dims: vec![],
            },
            sp,
        );
        let u_zs_g = post.exprs.push(
            ExprKind::Gather {
                source: u_zs_ref,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let collapsed_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(HELMERT_ZERO_MEAN_PRIOR_KERNEL),
                args: vec![u_zs_ref, sigma_ref],
            },
            sp,
        );
        let collapsed_fid = FactorId(obs_fid.0 + 1);
        post.factors = vec![
            pre.factors[0].clone(),
            Factor {
                id: obs_fid,
                plates: vec![g_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: y_g,
                    args: vec![u_zs_g, one],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: collapsed_fid,
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: collapsed_expr,
                    scope: vec![sigma_var, u_zs_var],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            },
        ];

        let w = HelmertZeroMeanWitness {
            group_var: u_var,
            plate_dim: g_dim,
            u_zs_var,
            group_prior_factor: u_prior_fid,
            sigma: sigma_ref,
            collapsed_prior_factor: collapsed_fid,
            non_centered_zs: false,
        };
        let seal =
            |pr: &Density<Constrained>, po: &Density<Constrained>, wit: &HelmertZeroMeanWitness| {
                RewriteCertificate::seal(
                    RULE_HELMERT_ZERO_MEAN,
                    THEOREM_HELMERT_ZERO_MEAN,
                    pr.model_hash,
                    pr.content_hash(),
                    po.content_hash(),
                    CertWitness::HelmertZeroMean(wit.clone()),
                )
            };
        verify_certificate(&pre, &post, &seal(&pre, &post, &w))
            .expect("valid helmert_zero_mean cert must verify");

        // Tamper 1: wrong theorem name (trying to cite intercept-collapse theorem).
        let wrong_thm = RewriteCertificate::seal(
            RULE_HELMERT_ZERO_MEAN,
            THEOREM_HELMERT_COLLAPSE,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::HelmertZeroMean(w.clone()),
        );
        assert!(verify_certificate(&pre, &post, &wrong_thm).is_err());

        // Tamper 2: `u_zs` has `Support::Real` instead of `Support::ZeroSum(g_dim)`.
        let mut bad_sup = post.clone();
        bad_sup.state_vars[1].ty.support = Support::Real;
        assert!(verify_certificate(&pre, &bad_sup, &seal(&pre, &bad_sup, &w)).is_err());

        // Tamper 3: `u_zs` has `Stage::Data` or non-None `init`.
        let mut bad_stage = post.clone();
        bad_stage.state_vars[1].ty.stage = Stage::Data;
        assert!(verify_certificate(&pre, &bad_stage, &seal(&pre, &bad_stage, &w)).is_err());
        let mut bad_init = post.clone();
        bad_init.state_vars[1].init = Some(zero);
        assert!(verify_certificate(&pre, &bad_init, &seal(&pre, &bad_init, &w)).is_err());

        // Tamper 4: non-canonical `collapsed_prior_factor` scope (missing `sigma_var`).
        let mut bad_scope = post.clone();
        if let FactorKind::Potential { scope, .. } = &mut bad_scope.factors[2].kind {
            *scope = vec![u_zs_var];
        }
        assert!(verify_certificate(&pre, &bad_scope, &seal(&pre, &bad_scope, &w)).is_err());

        // Tamper 5: `non_centered_zs` mismatch between witness and kernel args.
        let mut bad_w = w.clone();
        bad_w.non_centered_zs = true;
        assert!(verify_certificate(&pre, &post, &seal(&pre, &post, &bad_w)).is_err());

        // Tamper 6: static `K = 1 < 2`.
        let mut small_pre = pre.clone();
        small_pre.dims[0].size = Size::Static(1);
        let mut small_post = post.clone();
        small_post.dims[0].size = Size::Static(1);
        assert!(
            verify_certificate(&small_pre, &small_post, &seal(&small_pre, &small_post, &w))
                .is_err()
        );

        // Tamper 7: non-zero prior mean (`Normal(1.0, sigma)`).
        let mut nz_pre = pre.clone();
        if let FactorKind::Dist { args, .. } = &mut nz_pre.factors[1].kind {
            args[0] = one;
        }
        assert!(verify_certificate(&nz_pre, &post, &seal(&nz_pre, &post, &w)).is_err());

        // Tamper 8: uncentered reference to `u` in surviving factor (`y[g] ~ normal(u[g], 1)`).
        let mut uncentered_pre = pre.clone();
        if let FactorKind::Dist { args, .. } = &mut uncentered_pre.factors[2].kind {
            args[0] = u_g;
        }
        assert!(
            verify_certificate(&uncentered_pre, &post, &seal(&uncentered_pre, &post, &w)).is_err()
        );

        // Tamper 9: non-isotropic vector scale `sigma: real[G]` (`sigma_var` given dim `[g_dim]`).
        let mut vec_sig_pre = pre.clone();
        vec_sig_pre.state_vars[0].ty.dims = vec![g_dim];
        let mut vec_sig_post = post.clone();
        vec_sig_post.state_vars[0].ty.dims = vec![g_dim];
        assert!(
            verify_certificate(
                &vec_sig_pre,
                &vec_sig_post,
                &seal(&vec_sig_pre, &vec_sig_post, &w)
            )
            .is_err()
        );

        // Tamper 10: zero `u - mean(u)` uses in deterministics/factors (vacuous rewrite).
        let mut no_use_pre = pre.clone();
        if let FactorKind::Dist { args, .. } = &mut no_use_pre.factors[2].kind {
            args[0] = zero;
        }
        let mut no_use_post = post.clone();
        if let FactorKind::Dist { args, .. } = &mut no_use_post.factors[1].kind {
            args[0] = zero;
        }
        assert!(
            verify_certificate(
                &no_use_pre,
                &no_use_post,
                &seal(&no_use_pre, &no_use_post, &w)
            )
            .is_err()
        );

        // Tamper 11 (Astra R1 P1 #2): uncentered `Atom::Ref(u)` carrying nonempty `dims`
        // metadata in a surviving deterministic or likelihood MUST be rejected even with
        // freshly sealed certificate hashes.
        let mut dims_det_pre = pre.clone();
        let bad_ref_pre = dims_det_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![g_dim],
            },
            sp,
        );
        let leak_det_var = VarId(u_zs_var.0 + 1);
        let leak_det_decl = VarDecl {
            id: leak_det_var,
            name: "u_leak".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: Some(bad_ref_pre),
            span: sp,
        };
        dims_det_pre.deterministic_vars.push(leak_det_decl.clone());
        let mut dims_det_post = post.clone();
        let bad_ref_post = dims_det_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![g_dim],
            },
            sp,
        );
        dims_det_post.deterministic_vars.push(VarDecl {
            init: Some(bad_ref_post),
            ..leak_det_decl
        });
        assert!(
            verify_certificate(
                &dims_det_pre,
                &dims_det_post,
                &seal(&dims_det_pre, &dims_det_post, &w)
            )
            .is_err(),
            "verify_helmert_zero_mean MUST reject uncentered Atom::Ref(u) with nonempty dims in deterministic"
        );

        let mut dims_lik_pre = pre.clone();
        let bad_ref_lik_pre = dims_lik_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![g_dim],
            },
            sp,
        );
        let bad_g_pre = dims_lik_pre.exprs.push(
            ExprKind::Gather {
                source: bad_ref_lik_pre,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let bad_sum_pre = dims_lik_pre.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![u_centered, bad_g_pre],
            },
            sp,
        );
        if let FactorKind::Dist { args, .. } = &mut dims_lik_pre.factors[2].kind {
            args[0] = bad_sum_pre;
        }
        let mut dims_lik_post = post.clone();
        let bad_ref_lik_post = dims_lik_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(u_var),
                dims: vec![g_dim],
            },
            sp,
        );
        let bad_g_post = dims_lik_post.exprs.push(
            ExprKind::Gather {
                source: bad_ref_lik_post,
                dim: g_dim,
                axis: 0,
                index: g_idx,
            },
            sp,
        );
        let bad_sum_post = dims_lik_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![u_zs_g, bad_g_post],
            },
            sp,
        );
        if let FactorKind::Dist { args, .. } = &mut dims_lik_post.factors[1].kind {
            args[0] = bad_sum_post;
        }
        assert!(
            verify_certificate(
                &dims_lik_pre,
                &dims_lik_post,
                &seal(&dims_lik_pre, &dims_lik_post, &w)
            )
            .is_err(),
            "verify_helmert_zero_mean MUST reject uncentered Atom::Ref(u) with nonempty dims in likelihood"
        );
    }
}
