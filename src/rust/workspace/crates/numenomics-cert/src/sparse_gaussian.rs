//! Trusted certificate and runtime audit checker for `transport.sparse_gaussian`
//! (`Cascade.Transforms.SparseGaussian.map_backSolve_joint` and `svPrecision_posDef`).
//!
//! Verifies:
//! 1. Tamper-evident SHA-256 certificate binding (`CanonicalEncoder`) and canonical
//!    `rule_id` / `theorem` identifiers.
//! 2. All Anneal-verified structural invariants in `numenomics_kernels::v09_sparse_gaussian`:
//!    elimination-tree acyclicity (`v09_etree_parent_acyclic`), CSC column spans
//!    (`v09_csc_col_span_valid`), reverse-order off-diagonal ordering
//!    (`v09_takahashi_offdiag_valid`), optional banded lower-slot bounds
//!    (`v09_banded_lower_slot_valid`), and optional arrowhead leaf/hub partition disjointness
//!    (`v09_arrowhead_blocks_disjoint`).
//! 3. Pointwise SPD diagonal positivity (`L_{ii} > 0`, finite), exact log-Jacobian
//!    `-∑_{i=0}^{dim-1} ln(L_{ii})`, and optional stationary SV precision consistency
//!    (`|φ| < 1`, `σ >= 0`, `D_i >= 0`, `L L^T == B_φ^T B_φ + σ^2 diag(D)`).
//!
//! Every check is strictly fail-closed on non-SPD, non-finite, or structurally malformed inputs.

use crate::cert::{RULE_TRANSPORT_SPARSE_GAUSSIAN, THEOREM_TRANSPORT_SPARSE_GAUSSIAN};
use numenomics_core::special::HALF_LN_2PI;
use numenomics_kernels::v09_sparse_gaussian::{
    v09_arrowhead_blocks_disjoint, v09_banded_lower_slot_valid, v09_csc_col_span_valid,
    v09_etree_parent_acyclic, v09_takahashi_offdiag_valid,
};
use numenomics_model::{CanonicalEncoder, ContentHash};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Optional arrowhead leaf/hub partition metadata checked via `v09_arrowhead_blocks_disjoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrowheadPartitionSpec {
    /// Number of leaf coordinates `[0, leaf_count)`.
    pub leaf_count: usize,
    /// Number of hub coordinates `[leaf_count, total_dim)`.
    pub hub_count: usize,
    /// Certified maximum hub count.
    pub max_hub: usize,
}

impl ArrowheadPartitionSpec {
    fn encode_canonical(self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.leaf_count as u64);
        enc.write_u64(self.hub_count as u64);
        enc.write_u64(self.max_hub as u64);
    }
}

/// Tamper-evident structural certificate for a `transport.sparse_gaussian` plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseGaussianTransportCert {
    /// Canonical rule/audit identifier ([`RULE_TRANSPORT_SPARSE_GAUSSIAN`]).
    pub rule_id: String,
    /// Canonical Lean 4 theorem ([`THEOREM_TRANSPORT_SPARSE_GAUSSIAN`]).
    pub theorem: String,
    /// Latent block dimension `dim >= 1`.
    pub dim: usize,
    /// Elimination tree parent indices (`len == dim`, `etree[j] == dim` encodes root).
    pub etree: Vec<usize>,
    /// Lower-triangular CSC column pointers of `L` (`len == dim + 1`).
    pub l_col_ptr: Vec<usize>,
    /// Lower-triangular CSC row indices of `L` (`len == l_col_ptr[dim]`, strictly ascending per col).
    pub l_row_idx: Vec<usize>,
    /// Optional lower half-bandwidth bound (e.g., `Some(1)` for tridiagonal SV transport).
    pub bandwidth: Option<usize>,
    /// Optional arrowhead leaf/hub partition specification.
    pub arrowhead: Option<ArrowheadPartitionSpec>,
    /// SHA-256 digest binding every field of this certificate.
    pub digest: ContentHash,
}

impl SparseGaussianTransportCert {
    /// Construct and cryptographically seal a new [`SparseGaussianTransportCert`].
    #[must_use]
    pub fn seal(
        dim: usize,
        etree: Vec<usize>,
        l_col_ptr: Vec<usize>,
        l_row_idx: Vec<usize>,
        bandwidth: Option<usize>,
        arrowhead: Option<ArrowheadPartitionSpec>,
    ) -> Self {
        let mut cert = Self {
            rule_id: RULE_TRANSPORT_SPARSE_GAUSSIAN.to_owned(),
            theorem: THEOREM_TRANSPORT_SPARSE_GAUSSIAN.to_owned(),
            dim,
            etree,
            l_col_ptr,
            l_row_idx,
            bandwidth,
            arrowhead,
            digest: ContentHash::default(),
        };
        cert.digest = cert.compute_digest();
        cert
    }

    /// Recompute the canonical SHA-256 digest binding every payload field.
    #[must_use]
    pub fn compute_digest(&self) -> ContentHash {
        let mut enc = CanonicalEncoder::new("numenomics.transport.sparse_gaussian.v1");
        enc.write_str(&self.rule_id);
        enc.write_str(&self.theorem);
        enc.write_u64(self.dim as u64);
        enc.write_slice(&self.etree, |e, &p| e.write_u64(p as u64));
        enc.write_slice(&self.l_col_ptr, |e, &p| e.write_u64(p as u64));
        enc.write_slice(&self.l_row_idx, |e, &r| e.write_u64(r as u64));
        match self.bandwidth {
            None => enc.write_tag(0),
            Some(bw) => {
                enc.write_tag(1);
                enc.write_u64(bw as u64);
            }
        }
        match self.arrowhead {
            None => enc.write_tag(0),
            Some(ah) => {
                enc.write_tag(1);
                ah.encode_canonical(&mut enc);
            }
        }
        enc.finish_hash()
    }

    /// Returns `true` iff `self.digest` matches [`Self::compute_digest`].
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        self.compute_digest() == self.digest
    }
}

/// Optional stationary SV precision parameters audited against `svPrecision_posDef`
/// (`Q(φ, σ) = B_φ^T B_φ + σ^2 diag(D)`).
#[derive(Debug, Clone, PartialEq)]
pub struct SvPrecisionAuditParams {
    /// Stationary AR(1) persistence parameter (`|phi| < 1`).
    pub phi: f64,
    /// Innovation scale (`sigma >= 0`, finite; may be arbitrarily small such as `e^{-40}`).
    pub sigma: f64,
    /// Non-negative observation precision diagonal `D` (`len == dim`, `D_i >= 0`).
    pub obs_prec: Vec<f64>,
}

/// Runtime evaluation point audited against a [`SparseGaussianTransportCert`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseGaussianTransportAuditPoint {
    /// Lower-triangular CSC entries of Cholesky factor `L(θ)` (`len == l_row_idx.len()`).
    pub l_vals: Vec<f64>,
    /// Reported log-Jacobian of `u ↦ L(θ)^{-T}(v(θ) + u)` (must equal `-∑ ln L_{ii}(θ)`).
    pub reported_log_jac: f64,
    /// Optional stationary SV precision parameters to verify `L L^T == B_φ^T B_φ + σ^2 D`.
    pub sv_params: Option<SvPrecisionAuditParams>,
}

/// Deterministic fail-closed rejection reason for `transport.sparse_gaussian` verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SparseGaussianCertError {
    /// Certificate SHA-256 digest does not match its payload.
    #[error("corrupted sparse_gaussian transport certificate: digest mismatch")]
    DigestMismatch,
    /// Claimed `rule_id` or `theorem` does not match `transport.sparse_gaussian`.
    #[error("invalid rule/theorem pair: rule=`{rule}`, theorem=`{theorem}`")]
    InvalidRuleOrTheorem {
        /// Claimed rule ID.
        rule: String,
        /// Claimed theorem name.
        theorem: String,
    },
    /// Structural invariant from `numenomics_kernels::v09_sparse_gaussian` failed.
    #[error("v09_sparse_gaussian structural invariant failed: {0}")]
    StructuralInvariant(String),
    /// Non-positive or non-finite Cholesky diagonal `L_{ii}`.
    #[error("non-SPD Cholesky factor at diagonal column {col}: L_ii is non-positive or non-finite")]
    NonPositiveDiagonal {
        /// Failing column index.
        col: usize,
    },
    /// Non-finite value or mismatched length in runtime factor / audit inputs.
    #[error("non-finite or malformed numeric audit input: {0}")]
    NonFiniteOrMalformed(String),
    /// Reported log-Jacobian disagrees with exact `-∑ ln(L_{ii})`.
    #[error("log-Jacobian mismatch: {0}")]
    LogJacobianMismatch(String),
    /// Stationary SV precision side-condition (`|φ| < 1`, `σ >= 0`, `D >= 0`, `L L^T == Q`) failed.
    #[error("SV precision audit failed: {0}")]
    InvalidSvPrecision(String),
    /// Guarded semi-BYM2 precision, rank-1 root, or Jacobian side-condition failed.
    #[error("guarded BYM2 audit failed: {0}")]
    InvalidGuardedBym2(String),
    /// Dynamic Gaussian block precision, solve, or marginal audit failed.
    #[error("dynamic Gaussian block audit failed: {0}")]
    InvalidDynamicBlock(String),
}

/// Runtime evaluation point audited against `Cascade.Transforms.GuardedRoot`,
/// `Cascade.Transforms.GuardedTransport`, and `Cascade.Transforms.PriorWarps`.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardedBym2AuditPoint {
    /// Lower-triangular CSC entries of Cholesky factor `L_0` of `P_0 = Pi (L_G + diag(d_ref)) Pi^T`.
    pub l_vals: Vec<f64>,
    /// Inverse permutation `new = perm_inv[old]` mapping original nodes to AMD-ordered columns.
    pub perm_inv: Vec<usize>,
    /// Positive-weight undirected spatial graph edges `(u, v, weight)` (`u < v < dim`).
    pub edges: Vec<(usize, usize, f64)>,
    /// Strictly positive reference grounding diagonal `d_ref[0..dim]`.
    pub diag_ref: Vec<f64>,
    /// Strictly positive soft sum-to-zero precision `kappa > 0`.
    pub soft_sum_prec: f64,
    /// Rank-1 soft-sum vector `v = sqrt(kappa) L_0^{-1} 1` in permuted frame (`len == dim`).
    pub rank1_v: Vec<f64>,
    /// Reported `alpha(q) = 1 / (sqrt(1 + q) + 1)`.
    pub rank1_alpha: f64,
    /// Reported `beta(q) = alpha(q) / sqrt(1 + q)`.
    pub rank1_beta: f64,
    /// Reported `log |det A| = -0.5 * ln(1 + q) - sum_i ln(L_{0,ii})`.
    pub reported_log_det_a: f64,
    /// Live volume scale `s(sigma, rho) > 0`.
    pub volume_scale: f64,
    /// Live unstructured loading `a = sigma * sqrt(1 - rho)`.
    pub theta_a: f64,
    /// Non-negative working observation weights `w[0..dim]`.
    pub obs_weights: Vec<f64>,
    /// Finite `Beta(1/2, 1/2)` warp log-Jacobian contribution (`0.0` if unwarped).
    pub beta_warp_log_jac: f64,
    /// Reported total forward log-Jacobian `J_rho + n * ln(s) + log |det A| - 0.5 * sum ln(1 + a^2 w_i)`.
    pub reported_total_log_jac: f64,
}

/// Verify structural invariants and digest of a [`SparseGaussianTransportCert`].
///
/// # Errors
/// Returns [`SparseGaussianCertError`] if the digest, rule/theorem identifiers, or any
/// `numenomics_kernels::v09_sparse_gaussian` invariant fails.
#[allow(clippy::too_many_lines)]
pub fn verify_sparse_gaussian_transport_cert(
    cert: &SparseGaussianTransportCert,
) -> Result<(), SparseGaussianCertError> {
    if !cert.verify_digest() {
        return Err(SparseGaussianCertError::DigestMismatch);
    }
    if cert.rule_id != RULE_TRANSPORT_SPARSE_GAUSSIAN
        || cert.theorem != THEOREM_TRANSPORT_SPARSE_GAUSSIAN
    {
        return Err(SparseGaussianCertError::InvalidRuleOrTheorem {
            rule: cert.rule_id.clone(),
            theorem: cert.theorem.clone(),
        });
    }
    let dim = cert.dim;
    if dim == 0 {
        return Err(SparseGaussianCertError::StructuralInvariant(
            "dim must be >= 1".to_owned(),
        ));
    }
    let dim32 = u32::try_from(dim).map_err(|_| {
        SparseGaussianCertError::StructuralInvariant("dim exceeds u32::MAX".to_owned())
    })?;
    if cert.etree.len() != dim {
        return Err(SparseGaussianCertError::StructuralInvariant(format!(
            "etree len {} != dim {dim}",
            cert.etree.len()
        )));
    }
    for (col, &parent) in cert.etree.iter().enumerate() {
        let col32 = u32::try_from(col).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("col exceeds u32::MAX".to_owned())
        })?;
        let par32 = u32::try_from(parent).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("etree parent exceeds u32::MAX".to_owned())
        })?;
        if v09_etree_parent_acyclic(col32, par32, dim32) != 1 {
            return Err(SparseGaussianCertError::StructuralInvariant(format!(
                "v09_etree_parent_acyclic failed at col={col}, parent={parent}, dim={dim}"
            )));
        }
    }

    if cert.l_col_ptr.len() != dim + 1 {
        return Err(SparseGaussianCertError::StructuralInvariant(format!(
            "l_col_ptr len {} != dim + 1 ({})",
            cert.l_col_ptr.len(),
            dim + 1
        )));
    }
    if cert.l_col_ptr[0] != 0 {
        return Err(SparseGaussianCertError::StructuralInvariant(format!(
            "l_col_ptr[0] must be 0, got {}",
            cert.l_col_ptr[0]
        )));
    }
    let l_nnz = cert.l_row_idx.len();
    if cert.l_col_ptr[dim] != l_nnz {
        return Err(SparseGaussianCertError::StructuralInvariant(format!(
            "l_col_ptr[dim] ({}) != l_row_idx.len() ({l_nnz})",
            cert.l_col_ptr[dim]
        )));
    }
    let nnz32 = u32::try_from(l_nnz).map_err(|_| {
        SparseGaussianCertError::StructuralInvariant("l_nnz exceeds u32::MAX".to_owned())
    })?;
    let bw32 = match cert.bandwidth {
        Some(bw) => Some(u32::try_from(bw).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("bandwidth exceeds u32::MAX".to_owned())
        })?),
        None => None,
    };

    for col in 0..dim {
        let start = cert.l_col_ptr[col];
        let end = cert.l_col_ptr[col + 1];
        let s32 = u32::try_from(start).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("col_start exceeds u32::MAX".to_owned())
        })?;
        let e32 = u32::try_from(end).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("col_end exceeds u32::MAX".to_owned())
        })?;
        if v09_csc_col_span_valid(s32, e32, nnz32) != 1 {
            return Err(SparseGaussianCertError::StructuralInvariant(format!(
                "v09_csc_col_span_valid failed at col={col}: [{start}, {end}) vs nnz={l_nnz}"
            )));
        }
        let col32 = u32::try_from(col).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("col exceeds u32::MAX".to_owned())
        })?;
        if cert.l_row_idx[start] != col {
            return Err(SparseGaussianCertError::StructuralInvariant(format!(
                "column {col} must start with diagonal row {col}, got {}",
                cert.l_row_idx[start]
            )));
        }
        let mut prev_row = col;
        if let Some(bw) = bw32
            && v09_banded_lower_slot_valid(col32, col32, dim32, bw) != 1
        {
            return Err(SparseGaussianCertError::StructuralInvariant(format!(
                "v09_banded_lower_slot_valid failed on diagonal ({col}, {col}) for bw={bw}"
            )));
        }
        for (p, &row) in cert.l_row_idx.iter().enumerate().take(end).skip(start + 1) {
            if row <= prev_row {
                return Err(SparseGaussianCertError::StructuralInvariant(format!(
                    "column {col} row indices not strictly ascending at slot {p}: {prev_row} -> {row}"
                )));
            }
            prev_row = row;
            let row32 = u32::try_from(row).map_err(|_| {
                SparseGaussianCertError::StructuralInvariant("row exceeds u32::MAX".to_owned())
            })?;
            let p32 = u32::try_from(p).map_err(|_| {
                SparseGaussianCertError::StructuralInvariant("slot exceeds u32::MAX".to_owned())
            })?;
            if v09_takahashi_offdiag_valid(col32, row32, dim32, p32, e32, nnz32) != 1 {
                return Err(SparseGaussianCertError::StructuralInvariant(format!(
                    "v09_takahashi_offdiag_valid failed at col={col}, row={row}, slot={p}"
                )));
            }
            if let Some(bw) = bw32
                && v09_banded_lower_slot_valid(row32, col32, dim32, bw) != 1
            {
                return Err(SparseGaussianCertError::StructuralInvariant(format!(
                    "v09_banded_lower_slot_valid failed at ({row}, {col}) for bw={bw}"
                )));
            }
        }
    }

    if let Some(ah) = cert.arrowhead {
        let l32 = u32::try_from(ah.leaf_count).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("leaf_count exceeds u32::MAX".to_owned())
        })?;
        let h32 = u32::try_from(ah.hub_count).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("hub_count exceeds u32::MAX".to_owned())
        })?;
        let m32 = u32::try_from(ah.max_hub).map_err(|_| {
            SparseGaussianCertError::StructuralInvariant("max_hub exceeds u32::MAX".to_owned())
        })?;
        if v09_arrowhead_blocks_disjoint(l32, h32, dim32, m32) != 1 {
            return Err(SparseGaussianCertError::StructuralInvariant(format!(
                "v09_arrowhead_blocks_disjoint failed: leaf={} hub={} dim={dim} max_hub={}",
                ah.leaf_count, ah.hub_count, ah.max_hub
            )));
        }
    }

    Ok(())
}

/// Audit a runtime evaluation point `(L(θ), reported_log_jac, optional sv_params)` against a
/// [`SparseGaussianTransportCert`], returning the exact certified log-Jacobian `-∑ ln(L_{ii})`.
///
/// Fails closed if any structural invariant, finiteness check, diagonal positivity check
/// (`L_{ii} > 0`), log-Jacobian check, or SV precision consistency check fails.
///
/// # Errors
/// Returns [`SparseGaussianCertError`] on any structural, SPD, finiteness, or Jacobian violation.
pub fn audit_sparse_gaussian_transport_point(
    cert: &SparseGaussianTransportCert,
    point: &SparseGaussianTransportAuditPoint,
    log_jac_tol: f64,
) -> Result<f64, SparseGaussianCertError> {
    verify_sparse_gaussian_transport_cert(cert)?;
    if !log_jac_tol.is_finite() || log_jac_tol < 0.0 {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "log_jac_tol must be finite and non-negative".to_owned(),
        ));
    }
    let l_nnz = cert.l_row_idx.len();
    if point.l_vals.len() != l_nnz {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(format!(
            "l_vals len {} != certified l_nnz {l_nnz}",
            point.l_vals.len()
        )));
    }
    if point.l_vals.iter().any(|v| !v.is_finite()) {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "l_vals contains NaN or Inf".to_owned(),
        ));
    }
    if !point.reported_log_jac.is_finite() {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "reported_log_jac is not finite".to_owned(),
        ));
    }

    let mut sum_log_diag = 0.0_f64;
    for col in 0..cert.dim {
        let diag = point.l_vals[cert.l_col_ptr[col]];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SparseGaussianCertError::NonPositiveDiagonal { col });
        }
        sum_log_diag += diag.ln();
    }
    let expected_log_jac = -sum_log_diag;
    if !expected_log_jac.is_finite() {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "computed log-Jacobian is not finite".to_owned(),
        ));
    }
    let lj_err = (point.reported_log_jac - expected_log_jac).abs();
    if lj_err > log_jac_tol {
        return Err(SparseGaussianCertError::LogJacobianMismatch(format!(
            "reported={} expected={expected_log_jac} |diff|={lj_err:.3e} > tol={log_jac_tol:.3e}",
            point.reported_log_jac
        )));
    }

    if let Some(sv) = &point.sv_params {
        verify_sv_precision_consistency(cert, &point.l_vals, sv)?;
    }

    Ok(expected_log_jac)
}

fn verify_sv_precision_consistency(
    cert: &SparseGaussianTransportCert,
    l_vals: &[f64],
    sv: &SvPrecisionAuditParams,
) -> Result<(), SparseGaussianCertError> {
    if cert.bandwidth != Some(1) {
        return Err(SparseGaussianCertError::InvalidSvPrecision(
            "SV tridiagonal audit requires cert.bandwidth == Some(1)".to_owned(),
        ));
    }
    let dim = cert.dim;
    if !sv.phi.is_finite() || sv.phi.abs() >= 1.0 {
        return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
            "|phi| must be < 1 and finite, got {}",
            sv.phi
        )));
    }
    if !sv.sigma.is_finite() {
        return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
            "sigma must be finite, got {}",
            sv.sigma
        )));
    }
    if sv.obs_prec.len() != dim {
        return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
            "obs_prec len {} != dim {dim}",
            sv.obs_prec.len()
        )));
    }
    if sv.obs_prec.iter().any(|&d| !d.is_finite() || d < 0.0) {
        return Err(SparseGaussianCertError::InvalidSvPrecision(
            "obs_prec must be finite and >= 0".to_owned(),
        ));
    }
    let sigma2 = sv.sigma * sv.sigma;
    if !sigma2.is_finite() {
        return Err(SparseGaussianCertError::InvalidSvPrecision(
            "sigma^2 overflowed to non-finite".to_owned(),
        ));
    }

    // For a lower-bidiagonal factor `L`, `(L L^T)_{i,i} = L_{i,i}^2 + L_{i,i-1}^2` (for `i > 0`)
    // and `(L L^T)_{i+1,i} = L_{i+1,i} * L_{i,i}`.
    let phi = sv.phi;
    let phi2 = phi * phi;
    let mut prev_sub = 0.0_f64;
    for col in 0..dim {
        let start = cert.l_col_ptr[col];
        let end = cert.l_col_ptr[col + 1];
        let l_diag = l_vals[start];
        let l_sub = if col + 1 < dim {
            if end - start != 2 || cert.l_row_idx[start + 1] != col + 1 {
                return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
                    "expected tridiagonal subdiagonal at col {col}"
                )));
            }
            l_vals[start + 1]
        } else {
            if end - start != 1 {
                return Err(SparseGaussianCertError::InvalidSvPrecision(
                    "final column of tridiagonal L must have length 1".to_owned(),
                ));
            }
            0.0
        };

        let expected_diag = if dim == 1 {
            (1.0 - phi) * (1.0 + phi) + sigma2 * sv.obs_prec[0]
        } else if col == 0 || col + 1 == dim {
            1.0 + sigma2 * sv.obs_prec[col]
        } else {
            1.0 + phi2 + sigma2 * sv.obs_prec[col]
        };
        let got_diag = l_diag * l_diag + prev_sub * prev_sub;
        let diag_tol = 1e-10 * (1.0 + expected_diag.abs());
        if (got_diag - expected_diag).abs() > diag_tol {
            return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
                "(L L^T)_{{{col},{col}}}={got_diag} != Q={expected_diag}"
            )));
        }

        if col + 1 < dim {
            let got_sub = l_sub * l_diag;
            let expected_sub = -phi;
            let sub_tol = 1e-10 * (1.0 + expected_sub.abs());
            if (got_sub - expected_sub).abs() > sub_tol {
                return Err(SparseGaussianCertError::InvalidSvPrecision(format!(
                    "(L L^T)_{{{},{col}}}={got_sub} != Q={expected_sub}",
                    col + 1
                )));
            }
        }
        prev_sub = l_sub;
    }
    Ok(())
}

/// Audit a runtime `guarded` semi-BYM2 evaluation point against a [`SparseGaussianTransportCert`]
/// and the formally verified `GuardedRoot` / `GuardedTransport` / `PriorWarps` invariants,
/// returning the exact certified total forward log-Jacobian.
///
/// Verifies in `O(nnz(L_0) + |E|)` time:
/// 1. All `v09_sparse_gaussian` structural invariants and SHA-256 certificate digest.
/// 2. Strict diagonal positivity `L_{0,ii} > 0`, exact diagonal factorization consistency
///    `(L_0 L_0^T)_{r,r} == P_{0,r,r}` for every row `r`, and matrix-vector action consistency
///    `L_0 (L_0^T x) == P_0 x` across deterministic probe vectors (catching any mutated edge
///    weight or non-SPD factor).
/// 3. `softSum_rankOne_root`: `kappa > 0`, `L_0 v == sqrt(kappa) 1`, `q = v^T v >= 0`,
///    `alpha = 1 / (sqrt(1 + q) + 1)`.
/// 4. `rankOne_core_inv`: `beta = alpha / sqrt(1 + q)` and `alpha - beta - alpha * beta * q == 0`.
/// 5. `precisionRoot_forward`: `log |det A| == -0.5 * ln(1 + q) - sum_i ln(L_{0,ii})`.
/// 6. `map_guardedSemi_joint`: `s > 0`, `w_i >= 0`, `d_i = 1 + a^2 w_i > 0`, and exact total
///    log-Jacobian `J_rho + n * ln(s) + log |det A| - 0.5 * sum_i ln(d_i)`.
///
/// # Errors
/// Returns [`SparseGaussianCertError`] on any structural, factorization, rank-1, or Jacobian
/// violation.
#[allow(clippy::too_many_lines)]
pub fn audit_guarded_bym2_transport_point(
    cert: &SparseGaussianTransportCert,
    point: &GuardedBym2AuditPoint,
    tol: f64,
) -> Result<f64, SparseGaussianCertError> {
    verify_sparse_gaussian_transport_cert(cert)?;
    if !tol.is_finite() || tol < 0.0 {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "tol must be finite and non-negative".to_owned(),
        ));
    }
    let n = cert.dim;
    let n_f64 = f64::from(u32::try_from(n).map_err(|_| {
        SparseGaussianCertError::StructuralInvariant("dim exceeds u32::MAX".to_owned())
    })?);
    let l_nnz = cert.l_row_idx.len();
    if point.l_vals.len() != l_nnz {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(format!(
            "l_vals len {} != certified l_nnz {l_nnz}",
            point.l_vals.len()
        )));
    }
    if point.perm_inv.len() != n
        || point.diag_ref.len() != n
        || point.rank1_v.len() != n
        || point.obs_weights.len() != n
    {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(
            "mismatched vector lengths in GuardedBym2AuditPoint".to_owned(),
        ));
    }
    if point.l_vals.iter().any(|v| !v.is_finite())
        || point.diag_ref.iter().any(|&d| !d.is_finite() || d <= 0.0)
        || point.rank1_v.iter().any(|v| !v.is_finite())
        || point.obs_weights.iter().any(|&w| !w.is_finite() || w < 0.0)
    {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(
            "non-finite or out-of-domain vector entry in GuardedBym2AuditPoint".to_owned(),
        ));
    }
    if !point.soft_sum_prec.is_finite()
        || point.soft_sum_prec <= 0.0
        || !point.rank1_alpha.is_finite()
        || !point.rank1_beta.is_finite()
        || !point.reported_log_det_a.is_finite()
        || !point.volume_scale.is_finite()
        || point.volume_scale <= 0.0
        || !point.theta_a.is_finite()
        || !point.beta_warp_log_jac.is_finite()
        || !point.reported_total_log_jac.is_finite()
    {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(
            "non-finite or out-of-domain scalar in GuardedBym2AuditPoint".to_owned(),
        ));
    }

    // Verify `perm_inv` is a bijection on `0..n`.
    let mut seen = vec![false; n];
    for &p in &point.perm_inv {
        if p >= n || seen[p] {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(
                "perm_inv is not a valid bijection on 0..dim".to_owned(),
            ));
        }
        seen[p] = true;
    }

    // 1. Check strict diagonal positivity of `L_0` and accumulate `sum ln(L_{0,ii})` +
    //    exact row-wise diagonal of `L_0 L_0^T`: `(L_0 L_0^T)_{r,r} = sum_{p: row(p) == r} L[p]^2`.
    let mut sum_log_diag = 0.0_f64;
    let mut llt_diag = vec![0.0_f64; n];
    for col in 0..n {
        let start = cert.l_col_ptr[col];
        let end = cert.l_col_ptr[col + 1];
        let diag = point.l_vals[start];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SparseGaussianCertError::NonPositiveDiagonal { col });
        }
        sum_log_diag += diag.ln();
        for p in start..end {
            let v = point.l_vals[p];
            llt_diag[cert.l_row_idx[p]] += v * v;
        }
    }

    // 2. Verify exact diagonal consistency `(L_0 L_0^T)_{r,r} == P_{0,r,r}` for all `r` and
    //    verify edge validity (`u != v`, `w > 0`).
    let mut p0_diag = vec![0.0_f64; n];
    for (old_i, &d_i) in point.diag_ref.iter().enumerate() {
        p0_diag[point.perm_inv[old_i]] = d_i;
    }
    for &(u, v, w) in &point.edges {
        if u >= n || v >= n || u == v || !w.is_finite() || w <= 0.0 {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(format!(
                "invalid graph edge ({u}, {v}, {w})"
            )));
        }
        p0_diag[point.perm_inv[u]] += w;
        p0_diag[point.perm_inv[v]] += w;
    }
    for r in 0..n {
        let diag_tol = tol.max(1e-10) * (1.0 + p0_diag[r].abs());
        if (llt_diag[r] - p0_diag[r]).abs() > diag_tol {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(format!(
                "(L_0 L_0^T)_{{{r},{r}}}={} != P_0={}",
                llt_diag[r], p0_diag[r]
            )));
        }
    }

    // 3. Verify `L_0 (L_0^T x) == P_0 x` on 3 deterministic probe vectors (`O(l_nnz + |E|)`).
    let mut x_probe = vec![0.0_f64; n];
    let mut lt_x = vec![0.0_f64; n];
    let mut applied_p = vec![0.0_f64; n];
    let mut p0_x = vec![0.0_f64; n];
    for probe_id in 0u32..3 {
        for (r, slot) in x_probe.iter_mut().enumerate() {
            let r_f64 = f64::from(u32::try_from(r).unwrap_or(u32::MAX));
            let phase = (r_f64 + 1.0) * f64::from(probe_id + 1);
            *slot = (phase * 0.618_033_988_749_894_9).sin()
                + 0.35 * (phase * 1.324_717_957_244_746).cos();
        }
        // `lt_x = L_0^T x_probe`
        for col in 0..n {
            let start = cert.l_col_ptr[col];
            let end = cert.l_col_ptr[col + 1];
            let mut acc = 0.0_f64;
            for p in start..end {
                acc += point.l_vals[p] * x_probe[cert.l_row_idx[p]];
            }
            lt_x[col] = acc;
        }
        // `applied_p = L_0 lt_x`
        applied_p.fill(0.0);
        for col in 0..n {
            let s = lt_x[col];
            let start = cert.l_col_ptr[col];
            let end = cert.l_col_ptr[col + 1];
            for p in start..end {
                applied_p[cert.l_row_idx[p]] += point.l_vals[p] * s;
            }
        }
        // `p0_x = P_0 x_probe`
        for (old_i, &d_i) in point.diag_ref.iter().enumerate() {
            let pr = point.perm_inv[old_i];
            p0_x[pr] = d_i * x_probe[pr];
        }
        for &(u, v, w) in &point.edges {
            let pu = point.perm_inv[u];
            let pv = point.perm_inv[v];
            let diff = w * (x_probe[pu] - x_probe[pv]);
            p0_x[pu] += diff;
            p0_x[pv] -= diff;
        }
        let mut max_err = 0.0_f64;
        let mut scale = 1.0_f64;
        for r in 0..n {
            max_err = max_err.max((applied_p[r] - p0_x[r]).abs());
            scale = scale.max(p0_x[r].abs());
        }
        let matvec_tol = tol.max(1e-9) * scale * n_f64.sqrt();
        if !max_err.is_finite() || max_err > matvec_tol {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(format!(
                "L_0 L_0^T probe {probe_id} mismatch: max_err={max_err:.3e} > tol={matvec_tol:.3e}"
            )));
        }
    }

    // 4. Verify `softSum_rankOne_root`: `L_0 v == sqrt(kappa) 1`.
    let sqrt_kappa = point.soft_sum_prec.sqrt();
    let mut lv = vec![0.0_f64; n];
    for col in 0..n {
        let vc = point.rank1_v[col];
        let start = cert.l_col_ptr[col];
        let end = cert.l_col_ptr[col + 1];
        for p in start..end {
            lv[cert.l_row_idx[p]] += point.l_vals[p] * vc;
        }
    }
    let lv_tol = tol.max(1e-9) * (1.0 + sqrt_kappa) * n_f64.sqrt();
    for (r, &lvr) in lv.iter().enumerate() {
        if !lvr.is_finite() || (lvr - sqrt_kappa).abs() > lv_tol {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(format!(
                "(L_0 v)[{r}]={lvr} != sqrt(kappa)={sqrt_kappa}"
            )));
        }
    }

    // 5. Verify `alpha`, `beta`, and `rankOne_core_inv`: `alpha - beta - alpha * beta * q == 0`.
    let q: f64 = point.rank1_v.iter().map(|&vi| vi * vi).sum();
    if !q.is_finite() || q < 0.0 {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(
            "q = v^T v is not finite non-negative".to_owned(),
        ));
    }
    let s1q = (1.0 + q).sqrt();
    let expected_alpha = (s1q + 1.0).recip();
    let expected_beta = expected_alpha / s1q;
    let inv_ident = point.rank1_alpha - point.rank1_beta - point.rank1_alpha * point.rank1_beta * q;
    let coeff_tol = tol.max(1e-12);
    if (point.rank1_alpha - expected_alpha).abs() > coeff_tol * (1.0 + expected_alpha)
        || (point.rank1_beta - expected_beta).abs() > coeff_tol * (1.0 + expected_beta)
        || inv_ident.abs() > coeff_tol * (1.0 + q * point.rank1_alpha * point.rank1_beta)
    {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(format!(
            "rankOne_core_inv failed: alpha={} (exp {expected_alpha}), beta={} (exp {expected_beta}), ident={inv_ident:.3e}",
            point.rank1_alpha, point.rank1_beta
        )));
    }

    // 6. Verify `precisionRoot_forward`: `log |det A| == -0.5 * ln(1 + q) - sum_i ln(L_{0,ii})`.
    let expected_log_det_a = -0.5 * (1.0 + q).ln() - sum_log_diag;
    if !expected_log_det_a.is_finite()
        || (point.reported_log_det_a - expected_log_det_a).abs()
            > tol * (1.0 + expected_log_det_a.abs())
    {
        return Err(SparseGaussianCertError::LogJacobianMismatch(format!(
            "log |det A| mismatch: reported={} expected={expected_log_det_a}",
            point.reported_log_det_a
        )));
    }

    // 7. Verify `map_guardedSemi_joint`: `d_i = 1 + a^2 w_i > 0` and exact total log-Jacobian.
    let a2 = point.theta_a * point.theta_a;
    if !a2.is_finite() {
        return Err(SparseGaussianCertError::InvalidGuardedBym2(
            "a^2 overflowed".to_owned(),
        ));
    }
    let mut sum_log_d = 0.0_f64;
    for &wi in &point.obs_weights {
        let di = 1.0 + a2 * wi;
        if !di.is_finite() || di <= 0.0 {
            return Err(SparseGaussianCertError::InvalidGuardedBym2(
                "conditional precision d_i = 1 + a^2 w_i is not finite positive".to_owned(),
            ));
        }
        sum_log_d += di.ln();
    }
    let expected_total_lj =
        point.beta_warp_log_jac + n_f64 * point.volume_scale.ln() + expected_log_det_a
            - 0.5 * sum_log_d;
    if !expected_total_lj.is_finite() {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "computed total BYM2 log-Jacobian is not finite".to_owned(),
        ));
    }
    let lj_err = (point.reported_total_log_jac - expected_total_lj).abs();
    if lj_err > tol * (1.0 + expected_total_lj.abs()) {
        return Err(SparseGaussianCertError::LogJacobianMismatch(format!(
            "guarded BYM2 total log-Jacobian mismatch: reported={} expected={expected_total_lj} |diff|={lj_err:.3e}",
            point.reported_total_log_jac
        )));
    }
    Ok(expected_total_lj)
}

/// Runtime evaluation point audited against `Cascade.Transforms.DynamicBlock`
/// (`scaledDesign_precision`, `groupedDesign_precision`, `dynamicBlock_logMarginal_deriv`)
/// and `Cascade.Transforms.TakahashiSelectedInverse`.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicBlockAuditPoint {
    /// Lower-triangular CSC entries of Cholesky factor `L(θ)` (`Q(θ) = L(θ) L(θ)^T`).
    pub l_vals: Vec<f64>,
    /// Linear term `b(θ)` in the permuted frame (`len == dim`).
    pub linear_b: Vec<f64>,
    /// Conditional mode `m(θ) = Q(θ)^{-1} b(θ)` in the permuted frame (`len == dim`).
    pub mode_m: Vec<f64>,
    /// Base term `base(θ)` independent of eliminated latents.
    pub base: f64,
    /// Reported marginal log-density `base + 0.5 * b^T m - 0.5 * log det Q + (dim/2) ln(2π)`.
    pub reported_log_marginal: f64,
}

/// Audit a runtime evaluation point of a dynamic conditionally Gaussian block against a
/// [`SparseGaussianTransportCert`] (`DynamicBlock.lean` + `TakahashiSelectedInverse.lean`),
/// returning the exact certified marginal log-density.
///
/// Verifies in `O(nnz(L))` time:
/// 1. All `v09_sparse_gaussian` structural invariants and SHA-256 certificate digest.
/// 2. Strict diagonal positivity `L_{ii} > 0` (`Q = L L^T ≻ 0`).
/// 3. Exact linear system consistency `L (L^T m) == b`.
/// 4. Exact canonical log-marginal `base + 0.5 * b^T m - ∑ ln(L_{ii}) + (dim/2) ln(2π)`.
///
/// # Errors
/// Returns [`SparseGaussianCertError`] on any structural, SPD, solve, or log-marginal violation.
pub fn audit_dynamic_block_point(
    cert: &SparseGaussianTransportCert,
    point: &DynamicBlockAuditPoint,
    tol: f64,
) -> Result<f64, SparseGaussianCertError> {
    verify_sparse_gaussian_transport_cert(cert)?;
    if !tol.is_finite() || tol < 0.0 {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "tol must be finite and non-negative".to_owned(),
        ));
    }
    let n = cert.dim;
    let l_nnz = cert.l_row_idx.len();
    if point.l_vals.len() != l_nnz || point.linear_b.len() != n || point.mode_m.len() != n {
        return Err(SparseGaussianCertError::InvalidDynamicBlock(
            "mismatched vector lengths in DynamicBlockAuditPoint".to_owned(),
        ));
    }
    if point.l_vals.iter().any(|v| !v.is_finite())
        || point.linear_b.iter().any(|v| !v.is_finite())
        || point.mode_m.iter().any(|v| !v.is_finite())
        || !point.base.is_finite()
        || !point.reported_log_marginal.is_finite()
    {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "non-finite entry in DynamicBlockAuditPoint".to_owned(),
        ));
    }

    let mut sum_log_diag = 0.0_f64;
    for col in 0..n {
        let diag = point.l_vals[cert.l_col_ptr[col]];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SparseGaussianCertError::NonPositiveDiagonal { col });
        }
        sum_log_diag += diag.ln();
    }

    // Verify `L (L^T m) == b` in `O(nnz(L))`.
    let mut lt_m = vec![0.0_f64; n];
    for col in 0..n {
        let mut acc = 0.0_f64;
        for p in cert.l_col_ptr[col]..cert.l_col_ptr[col + 1] {
            acc += point.l_vals[p] * point.mode_m[cert.l_row_idx[p]];
        }
        lt_m[col] = acc;
    }
    let mut q_m = vec![0.0_f64; n];
    for col in 0..n {
        let s = lt_m[col];
        for p in cert.l_col_ptr[col]..cert.l_col_ptr[col + 1] {
            q_m[cert.l_row_idx[p]] += point.l_vals[p] * s;
        }
    }
    let b_scale = point
        .linear_b
        .iter()
        .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
    let n_f64 = f64::from(u32::try_from(n).map_err(|_| {
        SparseGaussianCertError::StructuralInvariant("dim exceeds u32::MAX".to_owned())
    })?);
    let solve_tol = tol.max(1e-9) * b_scale * n_f64.sqrt();
    for i in 0..n {
        let err = (q_m[i] - point.linear_b[i]).abs();
        if !err.is_finite() || err > solve_tol {
            return Err(SparseGaussianCertError::InvalidDynamicBlock(format!(
                "(L L^T m)[{i}]={} != b[{i}]={} (err={err:.3e} > tol={solve_tol:.3e})",
                q_m[i], point.linear_b[i]
            )));
        }
    }

    let quad: f64 = point
        .linear_b
        .iter()
        .zip(&point.mode_m)
        .map(|(&b_i, &m_i)| b_i * m_i)
        .sum();
    let expected = point.base + 0.5 * quad - sum_log_diag + n_f64 * HALF_LN_2PI;
    if !expected.is_finite() {
        return Err(SparseGaussianCertError::NonFiniteOrMalformed(
            "computed dynamic block log-marginal is not finite".to_owned(),
        ));
    }
    let err = (point.reported_log_marginal - expected).abs();
    if err > tol * (1.0 + expected.abs()) {
        return Err(SparseGaussianCertError::InvalidDynamicBlock(format!(
            "log_marginal mismatch: reported={} expected={expected} |diff|={err:.3e}",
            point.reported_log_marginal
        )));
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tridiag_cert(dim: usize) -> SparseGaussianTransportCert {
        let etree: Vec<usize> = (0..dim).map(|j| j + 1).collect();
        let mut l_col_ptr = Vec::with_capacity(dim + 1);
        let mut l_row_idx = Vec::with_capacity(2 * dim - 1);
        l_col_ptr.push(0);
        for j in 0..dim {
            l_row_idx.push(j);
            if j + 1 < dim {
                l_row_idx.push(j + 1);
            }
            l_col_ptr.push(l_row_idx.len());
        }
        SparseGaussianTransportCert::seal(dim, etree, l_col_ptr, l_row_idx, Some(1), None)
    }

    fn tridiag_chol_sv(dim: usize, phi: f64, sigma: f64, obs_prec: &[f64]) -> (Vec<f64>, f64) {
        let sigma2 = sigma * sigma;
        let phi2 = phi * phi;
        let mut l_vals = Vec::with_capacity(2 * dim - 1);
        let mut prev_sub = 0.0_f64;
        let mut log_jac = 0.0_f64;
        for col in 0..dim {
            let q_diag = if dim == 1 {
                (1.0 - phi) * (1.0 + phi) + sigma2 * obs_prec[0]
            } else if col == 0 || col + 1 == dim {
                1.0 + sigma2 * obs_prec[col]
            } else {
                1.0 + phi2 + sigma2 * obs_prec[col]
            };
            let l_diag = (q_diag - prev_sub * prev_sub).sqrt();
            log_jac -= l_diag.ln();
            l_vals.push(l_diag);
            if col + 1 < dim {
                let l_sub = -phi / l_diag;
                l_vals.push(l_sub);
                prev_sub = l_sub;
            }
        }
        (l_vals, log_jac)
    }

    #[test]
    fn sparse_gaussian_transport_cert_and_sv_point_audit_pass() {
        let dim = 6usize;
        let cert = tridiag_cert(dim);
        verify_sparse_gaussian_transport_cert(&cert).expect("tridiagonal cert valid");

        let obs_prec = vec![0.5, 0.0, 1.3, 0.2, 0.7, 0.4];
        for &sigma in &[
            0.3_f64,
            -0.3_f64,
            0.0_f64,
            1e-6_f64,
            (-40.0_f64).exp(),
            -(-40.0_f64).exp(),
        ] {
            let phi = 0.92;
            let (l_vals, log_jac) = tridiag_chol_sv(dim, phi, sigma, &obs_prec);
            let point = SparseGaussianTransportAuditPoint {
                l_vals,
                reported_log_jac: log_jac,
                sv_params: Some(SvPrecisionAuditParams {
                    phi,
                    sigma,
                    obs_prec: obs_prec.clone(),
                }),
            };
            let verified_lj = audit_sparse_gaussian_transport_point(&cert, &point, 1e-12)
                .expect("SV point audit passes");
            assert!((verified_lj - log_jac).abs() < 1e-14);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sparse_gaussian_transport_cert_fail_closed_negative_controls() {
        let dim = 4usize;
        let cert = tridiag_cert(dim);
        let obs_prec = vec![0.5; dim];
        let (l_vals, log_jac) = tridiag_chol_sv(dim, 0.85, 0.25, &obs_prec);

        // 1. Tampered digest rejected.
        let mut tampered = cert.clone();
        tampered.bandwidth = Some(2);
        assert_eq!(
            verify_sparse_gaussian_transport_cert(&tampered),
            Err(SparseGaussianCertError::DigestMismatch)
        );

        // 2. Cyclic etree rejected by v09_etree_parent_acyclic.
        let bad_etree = SparseGaussianTransportCert::seal(
            dim,
            vec![1, 1, 3, 4], // col 1 has parent 1 (not > 1)
            cert.l_col_ptr.clone(),
            cert.l_row_idx.clone(),
            Some(1),
            None,
        );
        assert!(matches!(
            verify_sparse_gaussian_transport_cert(&bad_etree),
            Err(SparseGaussianCertError::StructuralInvariant(_))
        ));

        // 3. Bandwidth violation rejected by v09_banded_lower_slot_valid.
        let bad_bw = SparseGaussianTransportCert::seal(
            3,
            vec![1, 2, 3],
            vec![0, 3, 4, 5],
            vec![0, 1, 2, 1, 2], // (2, 0) violates bandwidth 1
            Some(1),
            None,
        );
        assert!(matches!(
            verify_sparse_gaussian_transport_cert(&bad_bw),
            Err(SparseGaussianCertError::StructuralInvariant(_))
        ));

        // 4. Non-positive diagonal L_ii <= 0 rejected.
        let mut zero_diag_l = l_vals.clone();
        zero_diag_l[cert.l_col_ptr[1]] = 0.0;
        let pt_zero = SparseGaussianTransportAuditPoint {
            l_vals: zero_diag_l,
            reported_log_jac: log_jac,
            sv_params: None,
        };
        assert_eq!(
            audit_sparse_gaussian_transport_point(&cert, &pt_zero, 1e-12),
            Err(SparseGaussianCertError::NonPositiveDiagonal { col: 1 })
        );

        // 5. NaN in L rejected.
        let mut nan_l = l_vals.clone();
        nan_l[1] = f64::NAN;
        let pt_nan = SparseGaussianTransportAuditPoint {
            l_vals: nan_l,
            reported_log_jac: log_jac,
            sv_params: None,
        };
        assert!(matches!(
            audit_sparse_gaussian_transport_point(&cert, &pt_nan, 1e-12),
            Err(SparseGaussianCertError::NonFiniteOrMalformed(_))
        ));

        // 6. Wrong log-Jacobian rejected.
        let pt_bad_lj = SparseGaussianTransportAuditPoint {
            l_vals: l_vals.clone(),
            reported_log_jac: log_jac + 1e-6,
            sv_params: None,
        };
        assert!(matches!(
            audit_sparse_gaussian_transport_point(&cert, &pt_bad_lj, 1e-12),
            Err(SparseGaussianCertError::LogJacobianMismatch(_))
        ));

        // 7. |phi| >= 1, non-finite/overflowing sigma, negative obs_prec, or inconsistent L L^T != Q rejected.
        for bad_sv in [
            SvPrecisionAuditParams {
                phi: 1.0,
                sigma: 0.25,
                obs_prec: obs_prec.clone(),
            },
            SvPrecisionAuditParams {
                phi: -1.01,
                sigma: 0.25,
                obs_prec: obs_prec.clone(),
            },
            SvPrecisionAuditParams {
                phi: 0.85,
                sigma: f64::NAN,
                obs_prec: obs_prec.clone(),
            },
            SvPrecisionAuditParams {
                phi: 0.85,
                sigma: 1e200,
                obs_prec: obs_prec.clone(),
            },
            SvPrecisionAuditParams {
                phi: 0.85,
                sigma: 0.25,
                obs_prec: vec![0.5, -0.1, 0.5, 0.5],
            },
            SvPrecisionAuditParams {
                phi: 0.5, // does not match L factored at phi=0.85
                sigma: 0.25,
                obs_prec: obs_prec.clone(),
            },
        ] {
            let pt = SparseGaussianTransportAuditPoint {
                l_vals: l_vals.clone(),
                reported_log_jac: log_jac,
                sv_params: Some(bad_sv),
            };
            assert!(matches!(
                audit_sparse_gaussian_transport_point(&cert, &pt, 1e-12),
                Err(SparseGaussianCertError::InvalidSvPrecision(_))
            ));
        }
    }

    #[test]
    fn guarded_bym2_transport_point_audit_passes_and_rejects_mutated_edges_or_root() {
        // 4-node path graph (tridiagonal Laplacian): 0-1-2-3.
        let n = 4usize;
        let cert = SparseGaussianTransportCert::seal(
            n,
            vec![1, 2, 3, 4],
            vec![0, 2, 4, 6, 7],
            vec![0, 1, 1, 2, 2, 3, 3],
            None,
            None,
        );
        let edges = vec![(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)];
        let diag_ref = vec![0.4, 0.7, 0.5, 0.9];
        // Factor tridiagonal P_0 = L_G + diag(diag_ref).
        let mut l_vals = Vec::with_capacity(7);
        let mut prev_sub = 0.0_f64;
        let mut sum_log_l = 0.0_f64;
        for (col, &d_ref) in diag_ref.iter().enumerate() {
            let deg = if col == 0 || col + 1 == n { 1.0 } else { 2.0 };
            let l_diag = (deg + d_ref - prev_sub * prev_sub).sqrt();
            sum_log_l += l_diag.ln();
            l_vals.push(l_diag);
            if col + 1 < n {
                let l_sub = -1.0 / l_diag;
                l_vals.push(l_sub);
                prev_sub = l_sub;
            }
        }
        let kappa = 625.0_f64;
        let sqrt_k = kappa.sqrt();
        // Solve L_0 v = sqrt_k * 1.
        let mut v = vec![sqrt_k; n];
        for col in 0..n {
            let start = cert.l_col_ptr[col];
            v[col] /= l_vals[start];
            if col + 1 < n {
                v[col + 1] -= l_vals[start + 1] * v[col];
            }
        }
        let q: f64 = v.iter().map(|&vi| vi * vi).sum();
        let s1q = (1.0 + q).sqrt();
        let alpha = (s1q + 1.0).recip();
        let beta = alpha / s1q;
        let log_det_a = -0.5 * (1.0 + q).ln() - sum_log_l;
        let obs_weights = vec![2.5, 1.2, 3.8, 0.9];
        let theta_a = 0.35_f64;
        let volume_scale = 1.08_f64;
        let beta_warp_log_jac = -0.42_f64;
        let sum_log_d: f64 = obs_weights
            .iter()
            .map(|&w| (1.0 + theta_a * theta_a * w).ln())
            .sum();
        let total_lj = beta_warp_log_jac + 4.0 * volume_scale.ln() + log_det_a - 0.5 * sum_log_d;

        let valid = GuardedBym2AuditPoint {
            l_vals,
            perm_inv: vec![0, 1, 2, 3],
            edges,
            diag_ref,
            soft_sum_prec: kappa,
            rank1_v: v,
            rank1_alpha: alpha,
            rank1_beta: beta,
            reported_log_det_a: log_det_a,
            volume_scale,
            theta_a,
            obs_weights,
            beta_warp_log_jac,
            reported_total_log_jac: total_lj,
        };
        let audited = audit_guarded_bym2_transport_point(&cert, &valid, 1e-12)
            .expect("valid guarded BYM2 point passes");
        assert!((audited - total_lj).abs() < 1e-13);

        // Negative control 1: mutated edge weight rejected fail-closed.
        let mut bad_edge = valid.clone();
        bad_edge.edges[1].2 = 1.05;
        assert!(matches!(
            audit_guarded_bym2_transport_point(&cert, &bad_edge, 1e-12),
            Err(SparseGaussianCertError::InvalidGuardedBym2(_))
        ));

        // Negative control 2: wrong sign / using alpha instead of beta rejected.
        let mut bad_beta = valid.clone();
        bad_beta.rank1_beta = bad_beta.rank1_alpha;
        assert!(matches!(
            audit_guarded_bym2_transport_point(&cert, &bad_beta, 1e-12),
            Err(SparseGaussianCertError::InvalidGuardedBym2(_))
        ));

        // Negative control 3: non-positive volume scale rejected.
        let mut bad_scale = valid.clone();
        bad_scale.volume_scale = 0.0;
        assert!(matches!(
            audit_guarded_bym2_transport_point(&cert, &bad_scale, 1e-12),
            Err(SparseGaussianCertError::InvalidGuardedBym2(_))
        ));

        // Negative control 4: mismatched total log-Jacobian rejected.
        let mut bad_lj = valid;
        bad_lj.reported_total_log_jac += 1e-6;
        assert!(matches!(
            audit_guarded_bym2_transport_point(&cert, &bad_lj, 1e-12),
            Err(SparseGaussianCertError::LogJacobianMismatch(_))
        ));
    }

    #[test]
    fn dynamic_block_point_audit_passes_and_rejects_tampering() {
        // 3x3 tridiagonal SPD L: diag = [2, 1.5, 2.5], subdiag = [0.5, -0.4]
        let cert = SparseGaussianTransportCert::seal(
            3,
            vec![1, 2, 3],
            vec![0, 2, 4, 5],
            vec![0, 1, 1, 2, 2],
            Some(1),
            None,
        );
        let l_vals = vec![2.0, 0.5, 1.5, -0.4, 2.5];
        let mode_m = vec![0.3, -0.7, 1.1];
        // Compute b = L (L^T m)
        let lt_m = [
            2.0 * 0.3 + 0.5 * (-0.7),
            1.5 * (-0.7) + (-0.4) * 1.1,
            2.5 * 1.1,
        ];
        let linear_b = vec![
            2.0 * lt_m[0],
            0.5 * lt_m[0] + 1.5 * lt_m[1],
            -0.4 * lt_m[1] + 2.5 * lt_m[2],
        ];
        let base = -1.25;
        let quad: f64 = linear_b.iter().zip(&mode_m).map(|(b, m)| b * m).sum();
        let sum_log_diag = 2.0_f64.ln() + 1.5_f64.ln() + 2.5_f64.ln();
        let reported_log_marginal = base + 0.5 * quad - sum_log_diag + 3.0 * HALF_LN_2PI;

        let valid = DynamicBlockAuditPoint {
            l_vals,
            linear_b,
            mode_m,
            base,
            reported_log_marginal,
        };
        let audited =
            audit_dynamic_block_point(&cert, &valid, 1e-12).expect("valid dynamic block passes");
        assert!((audited - reported_log_marginal).abs() < 1e-13);

        let mut bad_mode = valid.clone();
        bad_mode.mode_m[1] += 1e-4;
        assert!(matches!(
            audit_dynamic_block_point(&cert, &bad_mode, 1e-12),
            Err(SparseGaussianCertError::InvalidDynamicBlock(_))
        ));

        let mut bad_lp = valid.clone();
        bad_lp.reported_log_marginal += 1e-5;
        assert!(matches!(
            audit_dynamic_block_point(&cert, &bad_lp, 1e-12),
            Err(SparseGaussianCertError::InvalidDynamicBlock(_))
        ));

        let mut bad_diag = valid;
        bad_diag.l_vals[2] = 0.0;
        assert!(matches!(
            audit_dynamic_block_point(&cert, &bad_diag, 1e-12),
            Err(SparseGaussianCertError::NonPositiveDiagonal { col: 1 })
        ));
    }
}
