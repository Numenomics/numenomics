//! Shared certificate error taxonomy and density frame-preservation invariants.
//!
//! Enforces the common soundness contract required by every pass verifier: preserved
//! dimensions/data/ODE/algebraic frames, acyclic topological expression suffix extension,
//! canonical marginal potential extraction, and leak-free deterministic variable pruning.

use super::expr_walk::{expr_refs_var, factor_refs_var, support_bounds_ref_var};
use crate::fp::{expr_kind_bits_eq, map_expr_children};
use numenomics_model::{Constrained, Density, ExprId, Factor, FactorKind, PotentialRole, VarId};
use std::collections::BTreeSet;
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
    /// Pass 5 circulant-embedding spectral whitening witness failed `V011CirculantSkewT.lean` verification.
    #[error("invalid circulant GP whitening rewrite: {0}")]
    InvalidCirculantGp(String),
}

/// How a certified rewrite is permitted to update `deterministic_vars`.
#[derive(Clone, Copy)]
pub(super) enum FrameDetVars<'a> {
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
pub(super) fn ensure_frame_preserved(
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

/// Checks that `post.exprs` extends `pre.exprs` with bit-identical `Literal::Real` values
/// (rejecting signed-zero `+0.0` vs `-0.0` or NaN-payload tampering) and that every appended
/// suffix node references only strictly preceding operands (no forward refs or unreachable cycles).
pub(super) fn ensure_exprs_preserved(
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

/// Validates the shell of a Pass 3/4 marginal factor:
/// - unmodified (`modifier.is_none()`) with empty `plates`;
/// - `FactorKind::Potential` with `role == PotentialRole::Raw`;
/// - exact sorted, deduplicated `scope` matching `expected_scope`.
///
/// Returns the marginal potential's `ExprId` for kernel-call verification.
pub(super) fn extract_raw_marginal_potential(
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

pub(super) fn find_factor(factors: &[Factor], id: numenomics_model::FactorId) -> Option<&Factor> {
    factors.iter().find(|f| f.id == id)
}

pub(super) fn ensure_fresh_factor_id(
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

pub(super) fn verify_pruned_det_vars_no_leaks(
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

pub(super) enum ExpectedDynamicCallArg {
    ExactExpr(ExprId),
    ObsVarRef(VarId),
}
