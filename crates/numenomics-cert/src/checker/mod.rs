//! Minimal trusted certificate replay verifier (Gate 2 Stop Condition: tiny, pure,
//! auditable, zero `unsafe`, zero floating-point heuristics).
//!
//! Top-level dispatch (`verify_certificate`) and public API re-exports. Domain-specific
//! verifiers live in focused, acyclic private submodules underneath `checker/`.

mod conjugate;
mod dynamic_block;
mod expr_walk;
mod fp_stabilize;
mod frame;
mod gp;
mod helmert;
mod hmm;
mod logquad;
mod logquad_nc;
mod reparam;

#[cfg(test)]
mod tests;

pub use self::expr_walk::{ObsScaleSpec, classify_obs_scale, is_strictly_data_mask_opt};
pub use self::frame::CertError;
pub use self::gp::{
    is_circulant_nonneg_data_expr, is_circulant_positive_data_expr, is_circulant_positive_expr,
};

use self::conjugate::verify_non_gaussian_conjugate;
use self::dynamic_block::verify_dynamic_block;
use self::fp_stabilize::verify_fp_stabilize;
use self::gp::{verify_circulant_gp, verify_dense_gp, verify_kronecker_gp};
use self::helmert::{verify_helmert_collapse, verify_helmert_zero_mean};
use self::hmm::verify_hmm_marginal;
use self::logquad::{
    verify_logquad_block_diag, verify_logquad_block_diag_mv, verify_logquad_multi_obs_block_diag,
};
use self::logquad_nc::{
    verify_logquad_nc_2d_block_diag, verify_logquad_nc_block_diag, verify_logquad_nc_block_diag_mv,
};
use self::reparam::{verify_non_center, verify_partial_center, verify_thin_qr};
use crate::cert::{
    CertWitness, RULE_CIRCULANT_GP_WHITEN, RULE_DENSE_GP_MARGINAL, RULE_DYNAMIC_BLOCK_MARGINAL,
    RULE_FP_STABILIZE, RULE_HELMERT_COLLAPSE, RULE_HELMERT_ZERO_MEAN, RULE_HMM_MARGINAL,
    RULE_KRONECKER_GP_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RULE_LOGQUAD_NC_2D_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RULE_NON_CENTER, RULE_PARTIAL_CENTER, RULE_THIN_QR,
    RewriteCertificate, THEOREM_CIRCULANT_GP_WHITEN, THEOREM_DENSE_GP_MARGINAL,
    THEOREM_DYNAMIC_BLOCK_MARGINAL, THEOREM_FP_STABILIZE, THEOREM_HELMERT_COLLAPSE,
    THEOREM_HELMERT_ZERO_MEAN, THEOREM_HMM_MARGINAL, THEOREM_KRONECKER_GP_MARGINAL,
    THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG, THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, THEOREM_NON_CENTER,
    THEOREM_PARTIAL_CENTER, THEOREM_THIN_QR,
};
use numenomics_model::{Constrained, Density};
use std::collections::BTreeSet;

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
        CertWitness::LogQuadNonCentered2dBlockDiag(w) => {
            if cert.rule_id != RULE_LOGQUAD_NC_2D_BLOCK_DIAG
                || cert.theorem != THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_logquad_nc_2d_block_diag(pre, post, w)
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
        CertWitness::CirculantGp(w) => {
            if cert.rule_id != RULE_CIRCULANT_GP_WHITEN
                || cert.theorem != THEOREM_CIRCULANT_GP_WHITEN
            {
                return Err(CertError::UnknownTheorem {
                    rule: cert.rule_id.clone(),
                    theorem: cert.theorem.clone(),
                });
            }
            verify_circulant_gp(pre, post, w)
        }
    }
}
