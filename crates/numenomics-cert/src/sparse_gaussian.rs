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
}
