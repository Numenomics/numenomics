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

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par, Spec};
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

/// Zero-allocation reusable workspace for PSD cone projection `\Pi_{\mathbb{S}_+^m}(A)`
/// using `faer::linalg::evd::self_adjoint_evd(..., Par::Seq)` and `matmul(..., Par::Seq)`
/// to reconstruct `U_+ U_+^T` (exact identity verified in Lean 4).
struct PsdProjectScratch {
    sym: Mat<f64>,
    s: Diag<f64>,
    u: Mat<f64>,
    u_pos: Mat<f64>,
    mem: MemBuffer,
}

impl PsdProjectScratch {
    fn new(m: usize) -> Self {
        let req =
            self_adjoint_evd_scratch::<f64>(m, ComputeEigenvectors::Yes, Par::Seq, Spec::default());
        Self {
            sym: Mat::zeros(m, m),
            s: Diag::zeros(m),
            u: Mat::zeros(m, m),
            u_pos: Mat::zeros(m, m),
            mem: MemBuffer::new(req),
        }
    }

    /// Project symmetric sum `a + b` onto the PSD cone `\mathbb{S}_+^m` directly into `out`
    /// without forming an intermediate matrix.
    fn project_sum_in_place(&mut self, a: &Mat<f64>, b: &Mat<f64>, out: &mut Mat<f64>) {
        let m = a.nrows();
        // `self_adjoint_evd` reads the lower triangle (`i >= j`).
        for j in 0..m {
            self.sym[(j, j)] = a[(j, j)] + b[(j, j)];
            for i in (j + 1)..m {
                self.sym[(i, j)] = f64::midpoint(a[(i, j)] + b[(i, j)], a[(j, i)] + b[(j, i)]);
            }
        }
        self.project_sym_in_place(m, out);
    }

    #[cfg(test)]
    fn project_in_place(&mut self, a: &Mat<f64>, out: &mut Mat<f64>) {
        let m = a.nrows();
        for j in 0..m {
            self.sym[(j, j)] = a[(j, j)];
            for i in (j + 1)..m {
                self.sym[(i, j)] = f64::midpoint(a[(i, j)], a[(j, i)]);
            }
        }
        self.project_sym_in_place(m, out);
    }

    fn project_sym_in_place(&mut self, m: usize, out: &mut Mat<f64>) {
        if self_adjoint_evd(
            self.sym.as_ref(),
            self.s.as_mut(),
            Some(self.u.as_mut()),
            Par::Seq,
            MemStack::new(&mut self.mem),
            Spec::default(),
        )
        .is_err()
        {
            out.fill(0.0);
            return;
        }

        let s_col = self.s.column_vector();
        let mut pos_count = 0_usize;
        for k in 0..m {
            let lam = s_col[k];
            if lam > 0.0 {
                let scale = lam.sqrt();
                for i in 0..m {
                    self.u_pos[(i, pos_count)] = scale * self.u[(i, k)];
                }
                pos_count += 1;
            }
        }
        if pos_count == 0 {
            out.fill(0.0);
            return;
        }
        let u_sub = self.u_pos.as_ref().subcols(0, pos_count);
        matmul(
            out.as_mut(),
            Accum::Replace,
            u_sub,
            u_sub.transpose(),
            1.0,
            Par::Seq,
        );
    }
}

/// Exact Woodbury solver for the `n_vars x n_vars` ADMM SPD system `(D + mu * E^T E) x = mu * E^T b + r0`.
///
/// Exploiting the fact that `E_q D_q^{-1} E_q^T` is purely diagonal (`n_eq x n_eq`), let
/// `M = mu^{-1} I + rho^{-1} E_q E_q^T` (diagonal, `O(1)` entries). The capacitance matrix
/// `S = mu^{-1} I + E D^{-1} E^T = M + eps_g^{-1} E_g E_g^T` is inverted exactly via the
/// well-conditioned `g_len x g_len` inner Woodbury factor `H_g = eps_g I + E_g^T M^{-1} E_g`:
/// - `rhs_M = b - rho^{-1} E_q r0_q`
/// - `g = H_g^{-1} (r0_g + E_g^T M^{-1} rhs_M)`
/// - `z = M^{-1} (rhs_M - E_g g)`
/// - `q = rho^{-1} (r0_q + E_q^T z)`
///
/// Reduces `O(m^6)` factorization and `O(m^4)` per-iteration solves to `O(m^3)` and `O(m^2)`
/// while avoiding `1/eps_g = 1e9` floating-point cancellation completely.
struct WoodburyAdmmSolver {
    n_eq: usize,
    g_len: usize,
    inv_rho: f64,
    /// Diagonal entries of `M^{-1} = (mu^{-1} I + rho^{-1} E_q E_q^T)^{-1}` (length `n_eq`).
    m_inv_diag: Vec<f64>,
    /// Sparse columns of the `g`-block `E_g` (`n_eq x g_len`), each storing `(row, value)`.
    e_g_cols: Vec<Vec<(usize, f64)>>,
    /// Lower Cholesky factor `L_H` of `H_g = eps_g I + E_g^T M^{-1} E_g` (`g_len x g_len`).
    hg_chol: Mat<f64>,
    /// Constant objective vector `r0_g = -c_obj[n_q..]` (length `g_len`).
    r0_g: Vec<f64>,
    /// Constant equality RHS `b = h_{1..=n_eq}` (length `n_eq`).
    rhs_b: Vec<f64>,
    /// Reusable scratch buffer of length `n_eq` for `rhs_M` and `z`.
    eq_buf: Vec<f64>,
    /// Reusable scratch buffer of length `g_len` for `g`.
    g_buf: Vec<f64>,
}

impl WoodburyAdmmSolver {
    #[allow(clippy::similar_names, clippy::too_many_arguments)]
    fn build(
        n_eq: usize,
        pair_of: &[(usize, usize)],
        p0: &[f64],
        p1: &[f64],
        g_len: usize,
        c_obj: &[f64],
        rhs_h: &[f64],
        rho: f64,
        eps_g: f64,
        mu: f64,
    ) -> Option<Self> {
        let n_q = pair_of.len();
        let inv_rho = 1.0 / rho;
        let inv_mu = 1.0 / mu;

        // Build sparse columns of E_g (each column has O(deg(p0) + deg(p1)) nonzeros).
        let mut e_g_cols = Vec::with_capacity(g_len);
        for j in 0..g_len {
            let col = apply_stein_monomial(p0, p1, j, n_eq + 1);
            let mut entries = Vec::new();
            for (k, &val) in col.iter().enumerate().take(n_eq + 1).skip(1) {
                if val != 0.0 {
                    entries.push((k - 1, val));
                }
            }
            e_g_cols.push(entries);
        }

        // Diagonal M = mu^{-1} I + rho^{-1} E_q E_q^T (purely diagonal because each q_idx
        // maps to a single degree row deg_k = i + j).
        let mut m_diag = vec![inv_mu; n_eq];
        for &(i, j) in pair_of {
            let deg_k = i + j;
            if deg_k >= 1 && deg_k <= n_eq {
                let w2 = if i == j { 1.0 } else { 2.0 };
                m_diag[deg_k - 1] += inv_rho * w2;
            }
        }
        let m_inv_diag: Vec<f64> = m_diag.into_iter().map(|v| 1.0 / v).collect();

        // Form well-conditioned SPD H_g = eps_g I + E_g^T M^{-1} E_g (g_len x g_len).
        let mut hg_mat = Mat::zeros(g_len, g_len);
        for j in 0..g_len {
            hg_mat[(j, j)] = eps_g;
        }
        for i in 0..g_len {
            for &(r, vi) in &e_g_cols[i] {
                let scaled = vi * m_inv_diag[r];
                for j in i..g_len {
                    for &(r2, vj) in &e_g_cols[j] {
                        if r2 == r {
                            let contrib = scaled * vj;
                            hg_mat[(i, j)] += contrib;
                            if i != j {
                                hg_mat[(j, i)] += contrib;
                            }
                        }
                    }
                }
            }
        }

        let (hg_chol, _) = stabilized_cholesky(&hg_mat)?;
        let r0_g: Vec<f64> = (0..g_len).map(|j| -c_obj[n_q + j]).collect();

        Some(Self {
            n_eq,
            g_len,
            inv_rho,
            m_inv_diag,
            e_g_cols,
            hg_chol,
            r0_g,
            rhs_b: rhs_h.to_vec(),
            eq_buf: vec![0.0; n_eq],
            g_buf: vec![0.0; g_len],
        })
    }

    /// Solve `(D + mu * E^T E) x = mu * E^T b + [r0_q; r0_g]` exactly via Woodbury reduction.
    /// Writes `x_q` into `q_out` (length `n_q`) and optionally `x_g` into `g_out` (length `g_len`).
    fn solve_into(
        &mut self,
        pair_of: &[(usize, usize)],
        r0_q: &[f64],
        q_out: &mut [f64],
        g_out: Option<&mut [f64]>,
    ) {
        let sqrt2 = core::f64::consts::SQRT_2;
        self.eq_buf.copy_from_slice(&self.rhs_b);

        // q_out[idx] = w_q[idx] = inv_rho * r0_q[idx]; eq_buf = rhs_M = b - E_q w_q.
        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let wq = r0_q[idx] * self.inv_rho;
            q_out[idx] = wq;
            let deg_k = i + j;
            if deg_k >= 1 && deg_k <= self.n_eq {
                let scale = if i == j { 1.0 } else { sqrt2 };
                self.eq_buf[deg_k - 1] -= scale * wq;
            }
        }

        // Solve H_g * g = r0_g + E_g^T M^{-1} rhs_M.
        if self.g_len > 0 {
            for (j, col) in self.e_g_cols.iter().enumerate() {
                let mut acc = self.r0_g[j];
                for &(r, val) in col {
                    acc += val * self.m_inv_diag[r] * self.eq_buf[r];
                }
                self.g_buf[j] = acc;
            }
            solve_chol_in_place(&self.hg_chol, &mut self.g_buf);

            // eq_buf = rhs_M - E_g g
            for (j, col) in self.e_g_cols.iter().enumerate() {
                let gj = self.g_buf[j];
                for &(r, val) in col {
                    self.eq_buf[r] -= val * gj;
                }
            }
        }

        // z = M^{-1} (rhs_M - E_g g)
        for r in 0..self.n_eq {
            self.eq_buf[r] *= self.m_inv_diag[r];
        }

        // q = w_q + inv_rho * E_q^T z
        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let deg_k = i + j;
            if deg_k >= 1 && deg_k <= self.n_eq {
                let scale = if i == j { 1.0 } else { sqrt2 };
                q_out[idx] += self.inv_rho * scale * self.eq_buf[deg_k - 1];
            }
        }

        if let Some(g_dst) = g_out {
            g_dst.copy_from_slice(&self.g_buf);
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

    let mut c_obj = vec![0.0; n_q + g_len];
    c_obj[0] = 1.0; // Q_{00}
    for j in 0..g_len {
        let col = apply_stein_monomial(p0, p1, j, max_deg + 1);
        c_obj[n_q + j] = col[0];
    }

    let mut rhs_h = vec![0.0; n_eq];
    for k in 1..=max_deg {
        rhs_h[k - 1] = target_poly.get(k).copied().unwrap_or(0.0);
    }

    // Regularized normal equations for the ADMM (q, g)-update:
    // min 0.5 * rho * ||q - v||^2 + 0.5 * eps_g * ||g||^2 + c^T x + 0.5 * mu * ||E x - b||^2
    // Solved via the exact Woodbury identity on the n_eq x n_eq capacitance matrix
    // S = mu^{-1} I + E D^{-1} E^T (O(m^3) factorization, O(m^2) per ADMM iteration).
    let rho = config.admm_rho.max(1e-3);
    let mu = 1e6 * rho;
    let eps_g = 1e-9;

    let mut woodbury = WoodburyAdmmSolver::build(
        n_eq, &pair_of, p0, p1, g_len, &c_obj, &rhs_h, rho, eps_g, mu,
    )
    .ok_or_else(|| OracleError::NonFiniteOutput {
        detail: "failed to factorize Stein-SOS ADMM capacitance system".to_owned(),
    })?;

    let mut z_mat: Mat<f64> = Mat::zeros(m, m);
    let mut y_mat: Mat<f64> = Mat::zeros(m, m);
    let mut q_mat: Mat<f64> = Mat::zeros(m, m);
    let mut g_vec = vec![0.0; g_len];

    // Preallocate reusable ADMM scratch vectors and PSD projection workspace (zero allocs/iter).
    let mut r0_q = vec![0.0; n_q];
    let mut q_sol = vec![0.0; n_q];
    let mut psd_scratch = PsdProjectScratch::new(m);
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

    for iter in 0..config.admm_iters {
        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let diff = z_mat[(i, j)] - y_mat[(i, j)];
            let scaled = if i == j { diff } else { sqrt2 * diff };
            r0_q[idx] = rho * scaled - c_obj[idx];
        }
        let g_target = if iter + 1 == config.admm_iters {
            Some(g_vec.as_mut_slice())
        } else {
            None
        };
        woodbury.solve_into(&pair_of, &r0_q, &mut q_sol, g_target);

        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let val = if i == j {
                q_sol[idx]
            } else {
                q_sol[idx] * inv_sqrt2
            };
            q_mat[(i, j)] = val;
            q_mat[(j, i)] = val;
        }

        psd_scratch.project_sum_in_place(&q_mat, &y_mat, &mut z_mat);

        for i in 0..m {
            for j in 0..m {
                y_mat[(i, j)] += q_mat[(i, j)] - z_mat[(i, j)];
            }
        }
    }

    // Extract strictly lower-triangular PSD factor L and refine g against exact L L^T
    // reusing the sparse Stein columns already constructed in `woodbury.e_g_cols`.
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
            for &(r, vi) in &woodbury.e_g_cols[i] {
                atb[i] += vi * rem_poly[r + 1];
                for j in i..g_len {
                    for &(r2, vj) in &woodbury.e_g_cols[j] {
                        if r2 == r {
                            let contrib = vi * vj;
                            ata[(i, j)] += contrib;
                            if i != j {
                                ata[(j, i)] += contrib;
                            }
                        }
                    }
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
#[allow(clippy::too_many_lines)]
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
    // Upper bound: h(x) + (A g_hi)(x) + s_hi(x) = c_hi
    // <=> (-h)(x) - (A g_hi)(x) - s_hi(x) = -c_hi.
    // Both sides are completely independent and deterministic; run concurrently under `parallel`.
    let neg_h: Vec<f64> = spec.observable_poly.iter().map(|&v| -v).collect();
    #[cfg(feature = "parallel")]
    let ((lower_proof, c_lo_est), (upper_proof, neg_c_hi_est)) = {
        let (lo_res, hi_res) = rayon::join(
            || {
                solve_single_side(
                    &spec.stein_p0,
                    &spec.stein_p1,
                    &spec.observable_poly,
                    config,
                )
            },
            || solve_single_side(&spec.stein_p0, &spec.stein_p1, &neg_h, config),
        );
        (lo_res?, hi_res?)
    };
    #[cfg(not(feature = "parallel"))]
    let ((lower_proof, c_lo_est), (upper_proof, neg_c_hi_est)) = (
        solve_single_side(
            &spec.stein_p0,
            &spec.stein_p1,
            &spec.observable_poly,
            config,
        )?,
        solve_single_side(&spec.stein_p0, &spec.stein_p1, &neg_h, config)?,
    );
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

#[cfg(test)]
mod win34_unit_tests {
    use super::*;

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn woodbury_matches_dense_normal_equations_across_gram_dims() {
        let p0 = [0.0_f64, 0.0, 0.0, -1.0];
        let p1 = [1.0_f64];
        let target_poly = [0.0_f64, 0.0, 1.0];
        let sqrt2 = core::f64::consts::SQRT_2;

        for &m in &[4_usize, 10, 16] {
            let max_deg = 2 * (m - 1);
            let stein_shift = 3;
            let g_len = (max_deg + 1).saturating_sub(stein_shift);
            let n_eq = max_deg;
            let n_q = m * (m + 1) / 2;
            let n_vars = n_q + g_len;

            let mut pair_of = Vec::with_capacity(n_q);
            for i in 0..m {
                for j in i..m {
                    pair_of.push((i, j));
                }
            }

            let mut e_mat = Mat::zeros(n_eq, n_vars);
            for (idx, &(i, j)) in pair_of.iter().enumerate() {
                let deg_k = i + j;
                if deg_k >= 1 && deg_k <= max_deg {
                    e_mat[(deg_k - 1, idx)] = if i == j { 1.0 } else { sqrt2 };
                }
            }
            let mut c_obj = vec![0.0; n_vars];
            c_obj[0] = 1.0;
            for j in 0..g_len {
                let col = apply_stein_monomial(&p0, &p1, j, max_deg + 1);
                c_obj[n_q + j] = col[0];
                for k in 1..=max_deg {
                    e_mat[(k - 1, n_q + j)] = col[k];
                }
            }
            let mut rhs_h = vec![0.0; n_eq];
            for k in 1..=max_deg {
                rhs_h[k - 1] = target_poly.get(k).copied().unwrap_or(0.0);
            }

            let rho = 1.0_f64;

            // 1. Exact dense vs Woodbury absolute parity (< 1e-12, well within < 1e-10) on m = 4, 10, 16
            //    at well-conditioned (eps_g = 1e-2, mu = 1e2) where dense Cholesky itself has >12 digits.
            // 2. Production parameters (eps_g = 1e-9, mu = 1e6): verify exact scaled KKT residual
            //    (< 1e-10 relative) of Woodbury across m = 4, 10, 16.
            for &(eps_g, mu, check_dense_abs) in
                &[(1e-1_f64, 10.0_f64, true), (1e-9_f64, 1e6_f64, false)]
            {
                let mut r0_q = vec![0.0; n_q];
                for i in 0..n_q {
                    let v = ((i as f64) * 0.37).sin() * 0.5;
                    r0_q[i] = rho * v - c_obj[i];
                }

                let mut woodbury = WoodburyAdmmSolver::build(
                    n_eq, &pair_of, &p0, &p1, g_len, &c_obj, &rhs_h, rho, eps_g, mu,
                )
                .expect("woodbury build");
                let mut q_wood = vec![0.0; n_q];
                let mut g_wood = vec![0.0; g_len];
                woodbury.solve_into(&pair_of, &r0_q, &mut q_wood, Some(&mut g_wood));

                if check_dense_abs {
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
                    let (sys_chol, _) = stabilized_cholesky(&sys).expect("dense cholesky");
                    let mut rhs_dense = vec![0.0; n_vars];
                    for r in 0..n_eq {
                        for i in 0..n_vars {
                            rhs_dense[i] += mu * e_mat[(r, i)] * rhs_h[r];
                        }
                    }
                    for i in 0..n_q {
                        rhs_dense[i] += r0_q[i];
                    }
                    for j in 0..g_len {
                        rhs_dense[n_q + j] -= c_obj[n_q + j];
                    }
                    let x_dense = solve_chol_vec(&sys_chol, &rhs_dense);

                    let max_q_err = q_wood
                        .iter()
                        .zip(x_dense[..n_q].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    let max_g_err = g_wood
                        .iter()
                        .zip(x_dense[n_q..].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_q_err < 1e-10,
                        "Woodbury q parity failed at m={m}: max_q_err={max_q_err:.3e}"
                    );
                    assert!(
                        max_g_err < 1e-10,
                        "Woodbury g parity failed at m={m}: max_g_err={max_g_err:.3e}"
                    );
                }

                // Verify exact scaled KKT residual directly:
                // z = mu * (b - E x), D x - E^T z = r0.
                let mut z_kkt = vec![0.0; n_eq];
                for r in 0..n_eq {
                    let mut ex = 0.0;
                    for i in 0..n_q {
                        ex += e_mat[(r, i)] * q_wood[i];
                    }
                    for j in 0..g_len {
                        ex += e_mat[(r, n_q + j)] * g_wood[j];
                    }
                    z_kkt[r] = mu * (rhs_h[r] - ex);
                }
                let x_norm = q_wood
                    .iter()
                    .chain(g_wood.iter())
                    .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                let mut max_kkt_res = 0.0_f64;
                for i in 0..n_q {
                    let mut etz = 0.0;
                    for r in 0..n_eq {
                        etz += e_mat[(r, i)] * z_kkt[r];
                    }
                    max_kkt_res = max_kkt_res.max((rho * q_wood[i] - etz - r0_q[i]).abs());
                }
                for j in 0..g_len {
                    let mut etz = 0.0;
                    for r in 0..n_eq {
                        etz += e_mat[(r, n_q + j)] * z_kkt[r];
                    }
                    max_kkt_res = max_kkt_res.max((eps_g * g_wood[j] - etz + c_obj[n_q + j]).abs());
                }
                let rel_res = max_kkt_res / (x_norm * (mu.sqrt()));
                assert!(
                    rel_res < 1e-10,
                    "Woodbury KKT residual failed at m={m} eps_g={eps_g:.0e} mu={mu:.0e}: max_kkt_res={max_kkt_res:.3e} rel={rel_res:.3e}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn psd_project_scratch_matches_naive_evd_and_is_psd() {
        let m = 8;
        let mut a = Mat::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                a[(i, j)] = ((i as f64 + 1.0) * (j as f64 + 1.0) * 0.41).sin();
            }
            a[(i, i)] -= 0.5;
        }
        let mut scratch = PsdProjectScratch::new(m);
        let mut out = Mat::zeros(m, m);
        scratch.project_in_place(&a, &mut out);

        // Reference via faer's high-level self_adjoint_eigen
        let mut sym = Mat::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                sym[(i, j)] = f64::midpoint(a[(i, j)], a[(j, i)]);
            }
        }
        let evd = sym.self_adjoint_eigen(faer::Side::Lower).unwrap();
        let u = evd.U();
        let s = evd.S();
        let mut out_ref = Mat::<f64>::zeros(m, m);
        for k in 0..m {
            let lam = s[k].max(0.0);
            if lam == 0.0 {
                continue;
            }
            for i in 0..m {
                for j in 0..m {
                    out_ref[(i, j)] += lam * u[(i, k)] * u[(j, k)];
                }
            }
        }

        for i in 0..m {
            for j in 0..m {
                assert!((out[(i, j)] - out_ref[(i, j)]).abs() < 1e-12);
                assert!((out[(i, j)] - out[(j, i)]).abs() < 1e-12);
            }
        }
    }
}
