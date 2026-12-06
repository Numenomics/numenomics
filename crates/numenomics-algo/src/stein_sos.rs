//! Paper 09: Stein-Constrained Lasserre Moment-SOS Certified Bounds.
//!
//! Pure-Rust, BLAS-free candidate builder (portable to `wasm32`) for 1D polynomial objectives `h(x)` under
//! polynomial-potential targets with Stein operator `(A g)(x) = p_1(x) g'(x) + p_0(x) g(x)`.
//!
//! Constructs lower and upper dual Stein-SOS certificates `(g_lo, L_lo)` and `(g_hi, L_hi)`
//! (via exact Stein inversion when the operator is surjective on `h`, and pure-Rust ADMM
//! moment-SOS SDP projection via `faer` eigendecomposition otherwise), then verifies them
//! through [`numenomics_core::cert::verify_to_guarantee`] (`SteinSosVerifier`) so ONLY
//! exact-dyadic verified identities mint [`GuaranteeLevel::Certified`].
//!
//! Native Rust core (optional `default-features = false` for `wasm32` with zero OS threads, I/O, BLAS/LAPACK, or `std::time`).

use faer::{Mat, Side};
use numenomics_core::cert::{
    GuaranteeLevel, ProofInputs, ProofKind, SteinSosProofArtifact, SteinSosSideProof,
    SteinSosTargetSpec, SteinSosVerifier, UnverifiedProofArtifact, VerificationTarget,
    verify_to_guarantee,
};
use numenomics_core::oracle::OracleError;
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision};
use numenomics_core::result::{
    AuditDiagnostics, AuditVerdictArchive, CertificateDiagnostics, InferenceResult, ResultPayload,
    RunProvenance,
};
use numenomics_core::rng::RNG_SPEC_ID;
use serde::{Deserialize, Serialize};

use crate::math::{solve_chol_in_place, solve_chol_vec, stabilized_cholesky};

/// Configuration for Paper 09 pure-Rust Stein-SOS moment-bound certification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteinSosConfig {
    /// Minimum monomial basis size `m` for the SOS Gram matrix `Q = L L^T` (degree `2 * (m - 1)`).
    pub gram_dim: usize,
    /// Maximum allowed `L_inf` residual on non-constant (`k >= 1`) polynomial coefficients.
    pub tolerance: f64,
    /// Maximum ADMM iterations when solving non-surjective polynomial-potential SDPs.
    pub admm_iters: usize,
    /// ADMM augmented-Lagrangian penalty parameter `\rho > 0`.
    pub admm_rho: f64,
    /// Execution device recorded in provenance.
    pub device: ExecutionDevice,
}

impl Default for SteinSosConfig {
    fn default() -> Self {
        Self {
            gram_dim: 3,
            tolerance: 1e-8,
            admm_iters: 600,
            admm_rho: 1.0,
            device: ExecutionDevice::cpu(),
        }
    }
}

/// Complete output of Paper 09 Stein-SOS certification.
#[derive(Clone, Debug, PartialEq)]
pub struct SteinSosRunOutput {
    /// Canonical `InferenceResult` with `ResultPayload::CertifiedBound` and
    /// `GuaranteeLevel::Certified(VerifiedCertificate)` when verified by `SteinSosVerifier`.
    pub result: InferenceResult,
    /// Replayable unverified proof artifact submitted to `SteinSosVerifier`.
    pub proof_artifact: UnverifiedProofArtifact,
}

/// Trim trailing near-exact zero coefficients (keeping at least length 1).
fn poly_degree(coeffs: &[f64]) -> usize {
    let mut d = coeffs.len().saturating_sub(1);
    while d > 0 && coeffs[d] == 0.0 {
        d -= 1;
    }
    d
}

/// Evaluate Stein operator `(A x^j)(x) = j * p_1(x) * x^{j-1} + p_0(x) * x^j` into a dense
/// coefficient vector of length `out_len`.
#[allow(clippy::cast_precision_loss)]
fn apply_stein_monomial(p0: &[f64], p1: &[f64], j: usize, out_len: usize) -> Vec<f64> {
    let mut out = vec![0.0; out_len];
    for (k, &c) in p0.iter().enumerate() {
        if c != 0.0 && k + j < out_len {
            out[k + j] += c;
        }
    }
    if j > 0 {
        let jf = j as f64;
        for (k, &c) in p1.iter().enumerate() {
            if c != 0.0 && k + j - 1 < out_len {
                out[k + j - 1] += jf * c;
            }
        }
    }
    out
}

/// Compute `A * g` in floating point for polynomial `g`.
fn apply_stein_poly(p0: &[f64], p1: &[f64], g: &[f64], out_len: usize) -> Vec<f64> {
    let mut out = vec![0.0; out_len];
    for (j, &gj) in g.iter().enumerate() {
        if gj == 0.0 {
            continue;
        }
        let col = apply_stein_monomial(p0, p1, j, out_len);
        for (k, v) in col.into_iter().enumerate() {
            out[k] += gj * v;
        }
    }
    out
}

/// Attempt exact Stein inversion `A_{1..} g = target_nonconst` via top-down back-substitution
/// (exact in binary64 for Gaussian/triangular Stein operators) or normal-equations fallback.
fn try_exact_stein_solve(
    p0: &[f64],
    p1: &[f64],
    target_poly: &[f64],
    max_g_deg: usize,
) -> Option<(Vec<f64>, f64)> {
    let deg_h = poly_degree(target_poly);
    if deg_h == 0 {
        return Some((vec![0.0], 0.0));
    }
    let deg_p0 = poly_degree(p0);
    let deg_p1 = poly_degree(p1);
    let shift = deg_p0.max(deg_p1.saturating_sub(1));
    if shift == 0 {
        return None;
    }

    // Fast exact back-substitution when leading degree of A(x^j) is strictly j + shift
    // (e.g. Gaussian N(mu, sigma^2): p1 = [1], p0 = [mu/sigma^2, -1/sigma^2], shift = 1).
    let out_len = deg_h + 1;
    let lead_p0 = p0.get(shift).copied().unwrap_or(0.0);
    if deg_p0 == shift && deg_p1 <= shift && lead_p0 != 0.0 && deg_h >= shift {
        let g_len = (deg_h - shift + 1).min(max_g_deg + 1);
        let mut g = vec![0.0; g_len];
        let mut rem = vec![0.0; out_len];
        for (k, rem_k) in rem.iter_mut().enumerate().take(out_len) {
            *rem_k = target_poly.get(k).copied().unwrap_or(0.0);
        }
        for j in (0..g_len).rev() {
            let deg_idx = j + shift;
            if deg_idx < out_len {
                let col = apply_stein_monomial(p0, p1, j, out_len);
                let pivot = col[deg_idx];
                if pivot != 0.0 {
                    let gj = rem[deg_idx] / pivot;
                    g[j] = gj;
                    for k in 0..out_len {
                        rem[k] -= gj * col[k];
                    }
                }
            }
        }
        let max_res = rem.iter().skip(1).fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_res <= 1e-12 {
            return Some((g, max_res));
        }
    }

    // General least-squares solve of A_{1..} g = target_{1..} via normal equations.
    let n_rows = deg_h;
    let n_cols = (max_g_deg + 1).min(deg_h + 1);
    let mut a_cols = Vec::with_capacity(n_cols);
    for j in 0..n_cols {
        let col = apply_stein_monomial(p0, p1, j, out_len + shift + 2);
        // Reject columns that spill nonzero terms above deg_h if we want exact cancellation.
        let spills = col.iter().skip(out_len).any(|&v| v != 0.0);
        if !spills {
            a_cols.push((j, col));
        }
    }
    if a_cols.is_empty() {
        return None;
    }
    let m_c = a_cols.len();
    let mut ata = Mat::zeros(m_c, m_c);
    let mut atb = vec![0.0; m_c];
    for i in 0..m_c {
        for r in 0..n_rows {
            let bi = target_poly.get(r + 1).copied().unwrap_or(0.0);
            atb[i] += a_cols[i].1[r + 1] * bi;
            for j in 0..m_c {
                ata[(i, j)] += a_cols[i].1[r + 1] * a_cols[j].1[r + 1];
            }
        }
    }
    let (chol, _) = stabilized_cholesky(&ata)?;
    let sol = solve_chol_vec(&chol, &atb);
    let mut g = vec![0.0; max_g_deg + 1];
    for (idx, &(j, _)) in a_cols.iter().enumerate() {
        g[j] = sol[idx];
    }
    let ag = apply_stein_poly(p0, p1, &g, out_len + shift + 2);
    let mut max_res = 0.0_f64;
    for k in 1..ag.len().max(target_poly.len()) {
        let hk = target_poly.get(k).copied().unwrap_or(0.0);
        let agk = ag.get(k).copied().unwrap_or(0.0);
        max_res = max_res.max((hk - agk).abs());
    }
    if max_res <= 1e-12 {
        Some((g, max_res))
    } else {
        None
    }
}

/// Extract a strictly lower-triangular PSD Cholesky factor `L` (`L_{ii} >= 0`, `L_{ij} = 0` for `j > i`)
/// from a symmetric PSD matrix `Z` using zero-pivot Cholesky-Banachiewicz.
fn psd_cholesky_lower(z: &Mat<f64>) -> Vec<f64> {
    let m = z.nrows();
    let mut l = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = z[(i, j)];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                l[i * m + i] = if sum > 0.0 { sum.sqrt() } else { 0.0 };
            } else {
                let diag = l[j * m + j];
                l[i * m + j] = if diag > 1e-14 { sum / diag } else { 0.0 };
            }
        }
    }
    l
}

/// Reconstruct polynomial coefficients `s_k = sum_{i+j=k} (L L^T)_{ij}` in floating point.
fn reconstruct_sos_f64(l: &[f64], m: usize) -> Vec<f64> {
    let mut s = vec![0.0; 2 * m - 1];
    for i in 0..m {
        for j in 0..m {
            let k_max = i.min(j);
            let mut q_ij = 0.0;
            for k in 0..=k_max {
                q_ij += l[i * m + k] * l[j * m + k];
            }
            s[i + j] += q_ij;
        }
    }
    s
}

/// Project symmetric matrix `A` onto the PSD cone `\mathbb{S}_+^m` in-place into `out`,
/// reusing scratch matrix `sym` across ADMM iterations.
fn project_psd_in_place(a: &Mat<f64>, sym: &mut Mat<f64>, out: &mut Mat<f64>) {
    let m = a.nrows();
    for i in 0..m {
        for j in 0..m {
            sym[(i, j)] = f64::midpoint(a[(i, j)], a[(j, i)]);
            out[(i, j)] = 0.0;
        }
    }
    let Ok(evd) = sym.self_adjoint_eigen(Side::Lower) else {
        return;
    };
    let u = evd.U();
    let s = evd.S();
    for k in 0..m {
        let lam = s[k].max(0.0);
        if lam == 0.0 {
            continue;
        }
        for i in 0..m {
            for j in 0..m {
                out[(i, j)] += lam * u[(i, k)] * u[(j, k)];
            }
        }
    }
}

/// Solve single-sided lower-bound Stein-SOS dual problem for observable `target_poly`:
/// maximize `c` s.t. `target_poly(x) - (A g)(x) - m(x)^T (L L^T) m(x) = c`.
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn solve_single_side(
    p0: &[f64],
    p1: &[f64],
    target_poly: &[f64],
    config: &SteinSosConfig,
) -> Result<(SteinSosSideProof, f64), OracleError> {
    let deg_h = poly_degree(target_poly);
    let deg_p0 = poly_degree(p0);
    let deg_p1 = poly_degree(p1);
    let stein_shift = deg_p0.max(deg_p1.saturating_sub(1));

    // Fast path: exact Stein inversion with L = [0.0] (zero SOS slack, tight exact bound).
    let max_g_deg_fast = deg_h.saturating_sub(stein_shift).max(1) + 2;
    if let Some((g_exact, _)) = try_exact_stein_solve(p0, p1, target_poly, max_g_deg_fast) {
        let ag = apply_stein_poly(p0, p1, &g_exact, deg_h + stein_shift + 4);
        let c_val =
            target_poly.first().copied().unwrap_or(0.0) - ag.first().copied().unwrap_or(0.0);
        return Ok((
            SteinSosSideProof {
                g_coeffs: g_exact,
                gram_dim: 1,
                gram_cholesky_lower: vec![0.0],
            },
            c_val,
        ));
    }

    // General pure-Rust ADMM SDP solver for non-surjective polynomial potentials.
    let min_m = (deg_h / 2) + 1;
    let m = config.gram_dim.max(min_m).max(2);
    let max_deg = 2 * (m - 1);
    let g_len = (max_deg + 1).saturating_sub(stein_shift);
    let n_eq = max_deg; // degrees k = 1..=max_deg

    // Symmetric matrix vectorization index map: (i, j) with i <= j -> idx in 0..n_q.
    let n_q = m * (m + 1) / 2;
    let mut pair_of = Vec::with_capacity(n_q);
    for i in 0..m {
        for j in i..m {
            pair_of.push((i, j));
        }
    }
    let sqrt2 = core::f64::consts::SQRT_2;

    // Build equality constraint matrix E * [q; g] = h_{1..=max_deg}
    // where q_idx = Q_{ii} (if i == j) or sqrt(2) * Q_{ij} (if i < j).
    let n_vars = n_q + g_len;
    let mut e_mat = Mat::zeros(n_eq, n_vars);
    for (idx, &(i, j)) in pair_of.iter().enumerate() {
        let deg_k = i + j;
        if deg_k >= 1 && deg_k <= max_deg {
            e_mat[(deg_k - 1, idx)] = if i == j { 1.0 } else { sqrt2 };
        }
    }
    let mut c_obj = vec![0.0; n_vars];
    c_obj[0] = 1.0; // Q_{00}
    for j in 0..g_len {
        let col = apply_stein_monomial(p0, p1, j, max_deg + 1);
        c_obj[n_q + j] = col[0];
        for k in 1..=max_deg {
            e_mat[(k - 1, n_q + j)] = col[k];
        }
    }

    let mut rhs_h = vec![0.0; n_eq];
    for k in 1..=max_deg {
        rhs_h[k - 1] = target_poly.get(k).copied().unwrap_or(0.0);
    }

    // Regularized normal equations for the ADMM (q, g)-update:
    // min 0.5 * rho * ||q - v||^2 + 0.5 * eps_g * ||g||^2 + c^T x + 0.5 * mu * ||E x - b||^2
    // Using a large equality penalty `mu` yields an SPD system solved via faer Cholesky once!
    let rho = config.admm_rho.max(1e-3);
    let mu = 1e6 * rho;
    let eps_g = 1e-9;

    let mut sys = Mat::zeros(n_vars, n_vars);
    for i in 0..n_q {
        sys[(i, i)] += rho;
    }
    for j in 0..g_len {
        sys[(n_q + j, n_q + j)] += eps_g;
    }
    for r in 0..n_eq {
        for i in 0..n_vars {
            let eri = e_mat[(r, i)];
            if eri == 0.0 {
                continue;
            }
            for j in 0..n_vars {
                sys[(i, j)] += mu * eri * e_mat[(r, j)];
            }
        }
    }
    let (sys_chol, _) = stabilized_cholesky(&sys).ok_or_else(|| OracleError::NonFiniteOutput {
        detail: "failed to factorize Stein-SOS ADMM linear system".to_owned(),
    })?;

    let mut et_b = vec![0.0; n_vars];
    for r in 0..n_eq {
        for i in 0..n_vars {
            et_b[i] += e_mat[(r, i)] * rhs_h[r];
        }
    }

    let mut z_mat: Mat<f64> = Mat::zeros(m, m);
    let mut y_mat: Mat<f64> = Mat::zeros(m, m);
    let mut q_mat: Mat<f64> = Mat::zeros(m, m);
    let mut g_vec = vec![0.0; g_len];

    // Preallocate reusable ADMM scratch vectors and matrices (zero allocations per iteration).
    let mut base_rhs = vec![0.0; n_vars];
    for i in 0..n_vars {
        base_rhs[i] = mu * et_b[i] - c_obj[i];
    }
    let mut rhs = vec![0.0; n_vars];
    let mut q_plus_y: Mat<f64> = Mat::zeros(m, m);
    let mut sym: Mat<f64> = Mat::zeros(m, m);

    for _ in 0..config.admm_iters {
        rhs.copy_from_slice(&base_rhs);
        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let diff = z_mat[(i, j)] - y_mat[(i, j)];
            let scaled = if i == j { diff } else { sqrt2 * diff };
            rhs[idx] += rho * scaled;
        }
        solve_chol_in_place(&sys_chol, &mut rhs);

        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let val = if i == j { rhs[idx] } else { rhs[idx] / sqrt2 };
            q_mat[(i, j)] = val;
            q_mat[(j, i)] = val;
        }
        g_vec.copy_from_slice(&rhs[n_q..n_vars]);

        for i in 0..m {
            for j in 0..m {
                q_plus_y[(i, j)] = q_mat[(i, j)] + y_mat[(i, j)];
            }
        }
        project_psd_in_place(&q_plus_y, &mut sym, &mut z_mat);

        for i in 0..m {
            for j in 0..m {
                y_mat[(i, j)] += q_mat[(i, j)] - z_mat[(i, j)];
            }
        }
    }

    // Extract strictly lower-triangular PSD factor L and refine g against exact L L^T.
    let l_lower = psd_cholesky_lower(&z_mat);
    let s_poly = reconstruct_sos_f64(&l_lower, m);
    let mut rem_poly = vec![0.0; max_deg + 1];
    for k in 0..=max_deg {
        rem_poly[k] = target_poly.get(k).copied().unwrap_or(0.0) - s_poly[k];
    }
    if g_len > 0 {
        let mut ata = Mat::zeros(g_len, g_len);
        let mut atb = vec![0.0; g_len];
        for i in 0..g_len {
            let ci = apply_stein_monomial(p0, p1, i, max_deg + 1);
            for k in 1..=max_deg {
                atb[i] += ci[k] * rem_poly[k];
            }
            for j in 0..g_len {
                let cj = apply_stein_monomial(p0, p1, j, max_deg + 1);
                for k in 1..=max_deg {
                    ata[(i, j)] += ci[k] * cj[k];
                }
            }
        }
        if let Some((chol_g, _)) = stabilized_cholesky(&ata) {
            g_vec = solve_chol_vec(&chol_g, &atb);
        }
    }

    let ag = apply_stein_poly(p0, p1, &g_vec, max_deg + 1);
    let c_val = rem_poly[0] - ag[0];

    Ok((
        SteinSosSideProof {
            g_coeffs: g_vec,
            gram_dim: m,
            gram_cholesky_lower: l_lower,
        },
        c_val,
    ))
}

/// Compute and independently certify lower and upper bounds on `E_p[h(X)]` using Paper 09
/// Stein-Constrained Lasserre Moment-SOS dual polynomials verified by [`SteinSosVerifier`].
///
/// # Errors
/// Returns [`OracleError`] if `spec` or `config` is invalid or numerical construction fails.
pub fn run_stein_sos(
    spec: &SteinSosTargetSpec,
    config: &SteinSosConfig,
) -> Result<SteinSosRunOutput, OracleError> {
    if spec.observable_poly.is_empty() {
        return Err(OracleError::DomainError {
            message: "SteinSosTargetSpec::observable_poly must be non-empty".to_owned(),
        });
    }
    if !config.tolerance.is_finite() || config.tolerance < 0.0 {
        return Err(OracleError::DomainError {
            message: "SteinSosConfig::tolerance must be finite and >= 0".to_owned(),
        });
    }

    // Lower bound: h(x) - (A g_lo)(x) - s_lo(x) = c_lo.
    let (lower_proof, c_lo_est) = solve_single_side(
        &spec.stein_p0,
        &spec.stein_p1,
        &spec.observable_poly,
        config,
    )?;

    // Upper bound: h(x) + (A g_hi)(x) + s_hi(x) = c_hi
    // <=> (-h)(x) - (A g_hi)(x) - s_hi(x) = -c_hi.
    let neg_h: Vec<f64> = spec.observable_poly.iter().map(|&v| -v).collect();
    let (upper_proof, neg_c_hi_est) =
        solve_single_side(&spec.stein_p0, &spec.stein_p1, &neg_h, config)?;
    let c_hi_est = -neg_c_hi_est;

    // Outward pad claimed bounds slightly so verifier-computed exact-dyadic endpoints are enclosed.
    let pad = if spec.abs_moment_bounds.is_empty() {
        0.0
    } else {
        let m_sum: f64 = spec.abs_moment_bounds.iter().sum();
        (config.tolerance * m_sum).next_up()
    };
    let claimed_lower = (c_lo_est - pad).next_down().next_down();
    let claimed_upper = (c_hi_est + pad).next_up().next_up();

    let proof_artifact = UnverifiedProofArtifact {
        target_digest: spec.target_digest,
        claimed_lower,
        claimed_upper,
        proof_kind: ProofKind::SteinSos,
        proof_inputs: ProofInputs::SteinSos(SteinSosProofArtifact {
            lower_proof,
            upper_proof,
            tolerance: config.tolerance,
        }),
    };

    // Independently verify in exact dyadic arithmetic via Layer 0 SteinSosVerifier.
    let guarantee = verify_to_guarantee(&proof_artifact, &VerificationTarget::SteinSos(spec));

    // Only expose `ResultPayload::CertifiedBound` when `SteinSosVerifier` minted `Certified`.
    // When verification fails, return an explicit `AuditVerdict` refusal so inverted or
    // unverified candidate endpoints are NEVER exposed as a bound.
    let payload = match &guarantee {
        GuaranteeLevel::Certified(cert) => ResultPayload::CertifiedBound {
            lower: cert.verified_lower(),
            upper: cert.verified_upper(),
            diagnostics: CertificateDiagnostics {
                verifier_id: cert.verifier_id().to_owned(),
                residual_margin: cert.residual_margin(),
                coverage_ratio: 1.0,
            },
        },
        GuaranteeLevel::Uncertified { reason } => ResultPayload::AuditVerdict {
            data: AuditVerdictArchive {
                passed: false,
                summary: format!("Stein-SOS verification failed: {reason:?}"),
                refusal_reasons: vec![format!("{reason:?}")],
            },
            diagnostics: AuditDiagnostics {
                checks_run: 1,
                checks_failed: 1,
            },
        },
        GuaranteeLevel::Empirical | GuaranteeLevel::ExactReplay => ResultPayload::AuditVerdict {
            data: AuditVerdictArchive {
                passed: false,
                summary: "Stein-SOS did not produce a verified certificate".to_owned(),
                refusal_reasons: vec!["not_certified".to_owned()],
            },
            diagnostics: AuditDiagnostics {
                checks_run: 1,
                checks_failed: 1,
            },
        },
    };

    let provenance = RunProvenance {
        method_name: "Stein-SOS".to_owned(),
        oracle_name: format!(
            "SteinSosTarget(deg_h={})",
            poly_degree(&spec.observable_poly)
        ),
        device_profile: config.device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: 0,
        gil_bound: false,
        notes: vec![
            format!("verifier={}", SteinSosVerifier::VERIFIER_ID),
            format!("tolerance={:.3e}", config.tolerance),
        ],
    };

    let result = InferenceResult::new(provenance, guarantee, payload).map_err(|e| {
        OracleError::BackendFailure {
            message: e.to_string(),
        }
    })?;

    Ok(SteinSosRunOutput {
        result,
        proof_artifact,
    })
}
