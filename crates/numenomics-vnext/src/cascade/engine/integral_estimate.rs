//! Explicit [`OutputContract::IntegralEstimate`] engine with frozen two-round defensive
//! digital-shift RQMC + antithetic reflection and exact factorized non-Gaussian leaf lifting
//! (`FactorizedLiftAndFrozenIsV06.lean`, Astra §2.2–§2.3).
//!
//! Strictly enforces `numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc`:
//! [`OutputContract::IndependentBatch`] (`tag = 0`) is always rejected before any RQMC or
//! antithetic draw is produced.

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_kernels::v06_checkers::{
    v06_defensive_alpha_bps_valid, v06_output_contract_allows_rqmc, v06_sobol_digital_shift_xor,
};
use serde::{Deserialize, Serialize};

use crate::cascade::engine::OutputContract;
use crate::error::VNextError;
use crate::linalg;
use crate::num::{
    HALF_LN_2PI, kish_ess, lgamma, logsumexp, norm_quantile, normalize_log_weights, variance,
};
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::polish::chi2_over_nu_quantile;

/// Minimum allowed defensive mixture weight in basis points (`2% = 200 bps`).
pub const MIN_DEFENSIVE_ALPHA_BPS: u32 = 200;
/// Degrees of freedom for the defensive heavy-tail Student-t component.
const DEFENSIVE_DF: f64 = 3.0;
/// Scale inflation multiplier for the defensive Student-t component.
const DEFENSIVE_SCALE: f64 = 2.5;
/// Number of independent digital-shift RQMC replicates in Round 2.
pub const DEFAULT_N_REPLICATES: usize = 8;

/// Numeric contract tag passed to `v06_output_contract_allows_rqmc`.
#[must_use]
pub const fn output_contract_tag(contract: OutputContract) -> u32 {
    match contract {
        OutputContract::IndependentBatch => 0,
        OutputContract::IntegralEstimate => 1,
    }
}

/// Summary of a frozen two-round [`OutputContract::IntegralEstimate`] run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegralEstimateSummary {
    /// Target normalization provenance reported by the wrapped [`Target`].
    pub normalization_provenance: NormalizationProvenance,
    /// `true` iff `normalization_provenance == NormalizationProvenance::Exact` and
    /// `log_z_hat` is an absolute log-evidence estimate rather than a relative/unnormalized integral.
    pub is_absolute_evidence: bool,
    /// Absolute log-evidence estimate (`Some(log_z_hat)` iff `is_absolute_evidence == true`).
    pub absolute_log_z_hat: Option<f64>,
    /// Unbiased-in-`Z` log-integral estimate `ln(mean_r Z_r)` of the raw target density.
    pub log_z_hat: f64,
    /// Delta-method Monte Carlo standard error of `log_z_hat` across replicates.
    pub log_z_mcse: f64,
    /// Grand mean estimate across independent replicates (in original coordinates when mapped).
    pub mean_estimate: Vec<f64>,
    /// Honest replicate-level MCSE `std(mean_r) / sqrt(R_0)`.
    pub mean_mcse: Vec<f64>,
    /// Grand second-moment estimate `E[x_j^2]` across independent replicates (in original coordinates when mapped).
    pub second_moment_estimate: Vec<f64>,
    /// Combined Kish ESS across all Round-2 draws.
    pub kish_ess: f64,
    /// Combined Paper-14 HZ-PSIS Pareto `k_hat` across all Round-2 log-weights.
    pub psis_khat: f64,
    /// Frozen defensive mixture weight `alpha` chosen in Round 1.
    pub defensive_alpha: f64,
    /// Number of independent Round-2 replicates `R_0`.
    pub n_replicates: usize,
    /// Total points (including antithetic pairs) per replicate `M`.
    pub points_per_replicate: usize,
    /// Total target evaluations consumed across Round 1 and Round 2.
    pub total_evals: u64,
}

/// Candidate leaf block passed to [`eval_factorized_leaf_lift`].
#[derive(Clone, Debug)]
pub struct LeafBlockCandidates<'a> {
    /// Candidate leaf vectors `z_{j, 0..K_j}`.
    pub candidates: &'a [Vec<f64>],
    /// Exact log importance weights `ln(f_j(u, z_{ji}) / r_j(z_{ji} | u))`.
    pub log_weights: &'a [f64],
}

/// Result of exact factorized non-Gaussian leaf lifting at a single core draw `u`.
#[derive(Clone, Debug, PartialEq)]
pub struct FactorizedLeafLift {
    /// One selected candidate per leaf block `j`.
    pub selected_leaves: Vec<Vec<f64>>,
    /// Index of the selected candidate within each block `j`.
    pub selected_indices: Vec<usize>,
    /// Unbiased per-block integral estimates `I_hat_j = (1 / K_j) * sum_i w_{ji}`.
    pub block_integral_estimates: Vec<f64>,
    /// Exact outer importance weight `A = (g(u) / q_U(u)) * prod_j I_hat_j` (zero-sum safe).
    pub outer_weight: f64,
    /// Log outer importance weight (`-inf` when `outer_weight == 0.0`).
    pub log_outer_weight: f64,
}

/// Exact factorized non-Gaussian leaf lifting (`FactorizedLiftAndFrozenIsV06.lean`, Astra §2.2).
///
/// Accumulates block log-estimates directly in log space so extreme positive/negative log-weights
/// (e.g. `[800.0, -800.0]`) cancel exactly without intermediate linear overflow/underflow.
/// Returns `None` on invalid block dimensions, `NaN`, or `+inf` overflow; returns
/// `outer_weight = 0.0, log_outer_weight = -inf` only for genuine zero mass.
#[must_use]
pub fn eval_factorized_leaf_lift(
    log_g_over_q_u: f64,
    blocks: &[LeafBlockCandidates<'_>],
    rng: &mut Substream,
) -> Option<FactorizedLeafLift> {
    if log_g_over_q_u.is_nan() || log_g_over_q_u == f64::INFINITY {
        return None;
    }
    let mut selected_leaves = Vec::with_capacity(blocks.len());
    let mut selected_indices = Vec::with_capacity(blocks.len());
    let mut block_integral_estimates = Vec::with_capacity(blocks.len());
    let mut log_prod_i_hat = 0.0_f64;
    let mut zero_block = log_g_over_q_u == f64::NEG_INFINITY;

    for block in blocks {
        let k = block.candidates.len();
        if k == 0 || k != block.log_weights.len() {
            return None;
        }
        if block
            .log_weights
            .iter()
            .any(|w| w.is_nan() || *w == f64::INFINITY)
        {
            return None;
        }
        let lse = logsumexp(block.log_weights);
        if lse.is_nan() || lse == f64::INFINITY {
            return None;
        }
        if lse == f64::NEG_INFINITY {
            zero_block = true;
            block_integral_estimates.push(0.0);
            selected_indices.push(0);
            selected_leaves.push(block.candidates[0].clone());
            continue;
        }
        let log_i_hat = lse - (k as f64).ln();
        let i_hat = log_i_hat.exp();
        // Accumulate strictly in log space so `[800.0, -800.0]` yields `0.0` (`exp(0) == 1.0`).
        log_prod_i_hat += log_i_hat;
        let probs = normalize_log_weights(block.log_weights);
        let chosen = sampling::categorical(rng, &probs);
        block_integral_estimates.push(i_hat);
        selected_indices.push(chosen);
        selected_leaves.push(block.candidates[chosen].clone());
    }

    let (log_outer_weight, outer_weight) = if zero_block {
        (f64::NEG_INFINITY, 0.0)
    } else {
        let lo = log_g_over_q_u + log_prod_i_hat;
        if lo.is_nan() || lo == f64::INFINITY {
            return None;
        }
        if lo == f64::NEG_INFINITY {
            (f64::NEG_INFINITY, 0.0)
        } else {
            (lo, lo.exp())
        }
    };

    Some(FactorizedLeafLift {
        selected_leaves,
        selected_indices,
        block_integral_estimates,
        outer_weight,
        log_outer_weight,
    })
}

/// Frozen defensive mixture proposal `(1 - alpha) N(mu, L L^T) + alpha t_3(mu, c^2 L L^T)`.
#[derive(Clone, Debug)]
struct FrozenDefensiveProposal {
    dim: usize,
    mu: Vec<f64>,
    chol: Vec<f64>,
    log_det_chol: f64,
    alpha: f64,
    log_one_minus_alpha: f64,
    log_alpha: f64,
    t_norm_const: f64,
}

impl FrozenDefensiveProposal {
    fn from_mu_chol(mu: Vec<f64>, chol: Vec<f64>, alpha: f64) -> Result<Self, VNextError> {
        let dim = mu.len();
        let log_det_chol = linalg::chol_log_det(&chol, dim) * 0.5;
        if !log_det_chol.is_finite() {
            return Err(VNextError::Numerical("non-finite proposal log_det".into()));
        }
        let df = DEFENSIVE_DF;
        let log_det_def = log_det_chol + (dim as f64) * DEFENSIVE_SCALE.ln();
        let t_norm_const = lgamma(0.5 * (df + dim as f64))
            - lgamma(0.5 * df)
            - 0.5 * (dim as f64) * (df * core::f64::consts::PI).ln()
            - log_det_def;
        Ok(Self {
            dim,
            mu,
            chol,
            log_det_chol,
            alpha,
            log_one_minus_alpha: (1.0 - alpha).ln(),
            log_alpha: alpha.ln(),
            t_norm_const,
        })
    }

    /// Log proposal density for a displacement `delta = L * (scale * eps)` where
    /// `eps_norm_sq = ||eps||^2` and `scale = 1.0` (core Gaussian) or `c / sqrt(s)` (defensive t).
    #[inline]
    fn log_pdf_from_whitened(&self, whitened_norm_sq: f64) -> f64 {
        let log_core =
            -(self.dim as f64) * HALF_LN_2PI - self.log_det_chol - 0.5 * whitened_norm_sq;
        let log_def = self.t_norm_const
            - 0.5
                * (DEFENSIVE_DF + self.dim as f64)
                * (whitened_norm_sq / (DEFENSIVE_DF * DEFENSIVE_SCALE * DEFENSIVE_SCALE)).ln_1p();
        let a = self.log_one_minus_alpha + log_core;
        let b = self.log_alpha + log_def;
        let m = a.max(b);
        m + ((a - m).exp() + (b - m).exp()).ln()
    }
}

/// 32-bit Sobol direction-number table with exact primitive-polynomial generation over `GF(2)`.
struct SobolNet {
    /// `dirs[dim][bit]` for `dim in 0..total_dim`, `bit in 0..32`.
    dirs: Vec<[u32; 32]>,
}

impl SobolNet {
    fn new(total_dim: usize) -> Self {
        let mut dirs = Vec::with_capacity(total_dim);
        // Dimension 0: van der Corput base 2.
        let mut v0 = [0u32; 32];
        for (bit, slot) in v0.iter_mut().enumerate() {
            *slot = 1u32 << (31 - bit);
        }
        if total_dim > 0 {
            dirs.push(v0);
        }

        // Standard Bratley & Fox / Joe & Kuo primitive polynomials & initial direction numbers.
        const PRESETS: &[(u32, u32, &[u32])] = &[
            (1, 0, &[1]),
            (2, 1, &[1, 3]),
            (3, 1, &[1, 3, 1]),
            (3, 2, &[1, 1, 1]),
            (4, 1, &[1, 1, 3, 3]),
            (4, 4, &[1, 3, 5, 13]),
            (5, 2, &[1, 1, 5, 5, 17]),
            (5, 4, &[1, 1, 5, 5, 5]),
            (5, 7, &[1, 1, 7, 11, 19]),
            (5, 11, &[1, 1, 5, 1, 1]),
            (5, 13, &[1, 1, 1, 3, 11]),
            (5, 14, &[1, 3, 5, 5, 31]),
        ];

        let mut next_deg = 6u32;
        let mut next_a = 1u32;
        for d in 1..total_dim {
            if let Some(&(s, a, init_m)) = PRESETS.get(d - 1) {
                dirs.push(Self::build_dir(s, a, init_m));
            } else {
                // Find next primitive polynomial over GF(2) (fallback for d > 13).
                let (s, a) = Self::next_primitive_poly(&mut next_deg, &mut next_a);
                let init_m = vec![1u32; s as usize];
                dirs.push(Self::build_dir(s, a, &init_m));
            }
        }
        Self { dirs }
    }

    fn build_dir(s: u32, a: u32, init_m: &[u32]) -> [u32; 32] {
        let su = s as usize;
        let mut v = [0u32; 32];
        for i in 0..su {
            v[i] = init_m[i] << (31 - i);
        }
        for i in su..32 {
            let mut val = v[i - su] ^ (v[i - su] >> su);
            for k in 1..su {
                if ((a >> (su - 1 - k)) & 1) != 0 {
                    val ^= v[i - k];
                }
            }
            v[i] = val;
        }
        v
    }

    fn poly_mod_gf2(mut p: u64, q: u64, deg_q: u32) -> u64 {
        while p != 0 {
            let deg_p = p.ilog2();
            if deg_p < deg_q {
                break;
            }
            p ^= q << (deg_p - deg_q);
        }
        p
    }

    fn is_irreducible_gf2(poly: u64, deg: u32) -> bool {
        let max_d = deg / 2;
        for d in 1..=max_d {
            let start = 1u64 << d;
            let end = 1u64 << (d + 1);
            for div in (start | 1)..end {
                if (div & 1) == 0 {
                    continue;
                }
                if Self::poly_mod_gf2(poly, div, d) == 0 {
                    return false;
                }
            }
        }
        true
    }

    fn next_primitive_poly(deg: &mut u32, a: &mut u32) -> (u32, u32) {
        loop {
            let s = *deg;
            let limit = 1u32 << (s - 1);
            while *a < limit {
                let cur_a = *a;
                *a += 1;
                let poly = (1u64 << s) | (u64::from(cur_a) << 1) | 1u64;
                if Self::is_irreducible_gf2(poly, s) {
                    // Check primitivity via order of x mod poly == 2^s - 1.
                    let order = (1u64 << s) - 1;
                    let mut x_pow = 1u64;
                    let mut is_prim = true;
                    for step in 1..order {
                        x_pow = Self::poly_mod_gf2(x_pow << 1, poly, s);
                        if x_pow == 1 && step < order {
                            is_prim = false;
                            break;
                        }
                    }
                    if is_prim {
                        return (s, cur_a);
                    }
                }
            }
            *deg += 1;
            *a = 0;
        }
    }

    /// Generate raw 32-bit Sobol coordinate for point index `idx` and dimension `dim`.
    #[inline]
    fn raw_point(&self, idx: usize, dim: usize) -> u32 {
        let gray = idx ^ (idx >> 1);
        let dir = &self.dirs[dim];
        let mut acc = 0u32;
        let mut g = gray;
        let mut bit = 0usize;
        while g != 0 && bit < 32 {
            if (g & 1) != 0 {
                acc ^= dir[bit];
            }
            g >>= 1;
            bit += 1;
        }
        acc
    }

    /// Digitally shifted coordinate strictly inside `(0, 1)`.
    #[inline]
    fn shifted_unit(&self, idx: usize, dim: usize, shift: u32) -> f64 {
        let raw = self.raw_point(idx, dim);
        let shifted = v06_sobol_digital_shift_xor(raw, shift);
        (f64::from(shifted) + 0.5) * (1.0 / 4_294_967_296.0)
    }
}

/// Fit `(mu, chol_cov)` from draws with mild ridge regularization guaranteeing SPD Cholesky.
fn fit_proposal_from_draws(
    draws: &[Vec<f64>],
    dim: usize,
) -> Result<(Vec<f64>, Vec<f64>), VNextError> {
    if draws.len() < 2 {
        let mut chol = vec![0.0; dim * dim];
        for i in 0..dim {
            chol[i * dim + i] = 1.0;
        }
        return Ok((vec![0.0; dim], chol));
    }
    let n = draws.len() as f64;
    let mut mu = vec![0.0; dim];
    for x in draws {
        for j in 0..dim {
            mu[j] += x[j];
        }
    }
    for m in &mut mu {
        *m /= n;
    }

    let mut cov = vec![0.0; dim * dim];
    if draws.len() >= dim + 2 {
        for x in draws {
            for r in 0..dim {
                let dr = x[r] - mu[r];
                for c in 0..=r {
                    cov[r * dim + c] += dr * (x[c] - mu[c]);
                }
            }
        }
        let inv_nm1 = 1.0 / (n - 1.0);
        for r in 0..dim {
            for c in 0..=r {
                cov[r * dim + c] *= inv_nm1;
                cov[c * dim + r] = cov[r * dim + c];
            }
        }
    } else {
        // Diagonal variance fallback when pilot sample count is small.
        for x in draws {
            for j in 0..dim {
                let dj = x[j] - mu[j];
                cov[j * dim + j] += dj * dj;
            }
        }
        let inv_nm1 = 1.0 / (n - 1.0);
        for j in 0..dim {
            cov[j * dim + j] = (cov[j * dim + j] * inv_nm1).max(1e-4);
        }
    }

    let mean_diag = (0..dim).map(|i| cov[i * dim + i].max(1e-6)).sum::<f64>() / (dim as f64);
    let mut ridge = 1e-6 * mean_diag;
    for _ in 0..8 {
        let mut cand = cov.clone();
        for i in 0..dim {
            cand[i * dim + i] += ridge;
        }
        if linalg::cholesky(&mut cand, dim).is_ok() {
            return Ok((mu, cand));
        }
        ridge *= 10.0;
    }
    Err(VNextError::Numerical(
        "failed to factorize pilot proposal covariance".into(),
    ))
}

/// Run the frozen two-round defensive digital-shift RQMC + antithetic integral estimator.
///
/// Strictly rejects [`OutputContract::IndependentBatch`] via `v06_output_contract_allows_rqmc`.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if called under [`OutputContract::IndependentBatch`] or
/// on a zero-dimensional target, or [`VNextError::Numerical`] if proposal fitting or replicate
/// evaluation fails to produce finite importance weights.
pub fn run_integral_estimate<T: Target + Sync>(
    target: &T,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<IntegralEstimateSummary, VNextError> {
    let dim = target.dim();
    run_integral_estimate_mapped(target, pilot_draws, contract, seed, budget, dim, |x| {
        let m2 = x.iter().map(|v| v * v).collect();
        Ok((x.to_vec(), m2))
    })
}

/// Run the frozen two-round defensive digital-shift RQMC + antithetic integral estimator,
/// mapping each sampling-space point `x` to original-coordinate conditional first and second
/// moments `(E[z | x], E[z^2 | x])` of length `moment_dim` (e.g. exact Rao-Blackwellized
/// moments under Schur collapse or forward-pushed draws under structural non-centering).
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if called under [`OutputContract::IndependentBatch`] or
/// on a zero-dimensional target/moment vector, or [`VNextError::Numerical`] if proposal fitting
/// fails, mapped moments are non-finite, or importance weights vanish in any replicate.
pub fn run_integral_estimate_mapped<T, F>(
    target: &T,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<IntegralEstimateSummary, VNextError>
where
    T: Target + Sync,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError>,
{
    if v06_output_contract_allows_rqmc(output_contract_tag(contract)) != 1 {
        return Err(VNextError::InvalidInput(
            "RQMC/antithetic integral estimation is forbidden under OutputContract::IndependentBatch"
                .into(),
        ));
    }

    let dim = target.dim();
    if dim == 0 || moment_dim == 0 {
        return Err(VNextError::InvalidInput("zero-dimensional target".into()));
    }
    let normalization_provenance = target.normalization();
    let is_absolute_evidence = matches!(normalization_provenance, NormalizationProvenance::Exact);
    let n_replicates = DEFAULT_N_REPLICATES;
    if budget < (n_replicates as u64) * 4 {
        return Err(VNextError::InvalidInput(
            "evaluation budget too small for two-round RQMC integral estimate".into(),
        ));
    }

    let mut total_evals = 0u64;

    // ---------------- Round 1: Frozen Pilot ----------------
    let (mu, chol) = if pilot_draws.len() >= 2 {
        fit_proposal_from_draws(pilot_draws, dim)?
    } else {
        // Run a tiny isotropic pilot to seed the proposal when caller supplies no pilot draws.
        let n_init = (budget / 12).clamp(8, 64) as usize;
        let mut init_rng = sampling::stream(seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let mut pts = Vec::with_capacity(n_init);
        let mut lws = Vec::with_capacity(n_init);
        for _ in 0..n_init {
            let x: Vec<f64> = (0..dim).map(|_| init_rng.normal_f64()).collect();
            let norm_sq: f64 = x.iter().map(|v| v * v).sum();
            let log_q = -(dim as f64) * HALF_LN_2PI - 0.5 * norm_sq;
            let lp = target.log_density(&x);
            total_evals += 1;
            if lp.is_finite() {
                pts.push(x);
                lws.push(lp - log_q);
            }
        }
        if pts.len() >= 2 {
            let w = normalize_log_weights(&lws);
            let mut m = vec![0.0; dim];
            for (x, &wi) in pts.iter().zip(w.iter()) {
                for j in 0..dim {
                    m[j] += wi * x[j];
                }
            }
            let mut cov = vec![0.0; dim * dim];
            for (x, &wi) in pts.iter().zip(w.iter()) {
                for j in 0..dim {
                    let dj = x[j] - m[j];
                    cov[j * dim + j] += wi * dj * dj;
                }
            }
            for j in 0..dim {
                cov[j * dim + j] = cov[j * dim + j].max(1e-2).sqrt();
            }
            (m, cov)
        } else {
            let mut id = vec![0.0; dim * dim];
            for i in 0..dim {
                id[i * dim + i] = 1.0;
            }
            (vec![0.0; dim], id)
        }
    };

    // Small validation batch to measure pilot PSIS `k_hat` and select defensive `alpha_bps`.
    let n_val = ((budget.saturating_sub(total_evals)) / 10).clamp(16, 256) as usize;
    let pilot_prop = FrozenDefensiveProposal::from_mu_chol(mu.clone(), chol.clone(), 0.05)?;
    let mut val_rng = sampling::stream(seed, PhaseDomain::Pilot, 1, StreamTag::Proposal, 1);
    let mut val_lw = Vec::with_capacity(n_val);
    let mut eps = vec![0.0; dim];
    let mut delta = vec![0.0; dim];
    let mut theta = vec![0.0; dim];
    for _ in 0..n_val {
        let is_def = val_rng.uniform_f64_half_open() < pilot_prop.alpha;
        let mut eps_sq = 0.0;
        for e in &mut eps {
            let z = val_rng.normal_f64();
            eps_sq += z * z;
            *e = z;
        }
        let scale = if is_def {
            DEFENSIVE_SCALE / sampling::chi2_over_nu(&mut val_rng, DEFENSIVE_DF).sqrt()
        } else {
            1.0
        };
        let whitened_sq = scale * scale * eps_sq;
        for e in &mut eps {
            *e *= scale;
        }
        linalg::mul_lower_into(&pilot_prop.chol, dim, &eps, &mut delta);
        for j in 0..dim {
            theta[j] = pilot_prop.mu[j] + delta[j];
        }
        let lp = target.log_density(&theta);
        total_evals += 1;
        let lq = pilot_prop.log_pdf_from_whitened(whitened_sq);
        if lp.is_finite() && lq.is_finite() {
            val_lw.push(lp - lq);
        } else {
            val_lw.push(f64::NEG_INFINITY);
        }
    }

    let pilot_khat = compute_hz_psis(&val_lw, TiedWeightsPolicy::Undefined).k_hat;
    let alpha_bps: u32 = match pilot_khat {
        Some(k) if k.is_finite() && k <= 0.15 => 200,
        Some(k) if k.is_finite() && k <= 0.35 => 500,
        _ => 1200,
    };
    if v06_defensive_alpha_bps_valid(alpha_bps, MIN_DEFENSIVE_ALPHA_BPS) != 1 {
        return Err(VNextError::Numerical(
            "defensive alpha_bps failed validation".into(),
        ));
    }
    let defensive_alpha = f64::from(alpha_bps) / 10_000.0;

    // Completely freeze proposal before Round 2.
    let frozen = FrozenDefensiveProposal::from_mu_chol(mu, chol, defensive_alpha)?;

    // ---------------- Round 2: Fresh Independent Digital-Shift RQMC Replicates ----------------
    let rem_budget = budget.saturating_sub(total_evals);
    let max_pairs_per_rep = (rem_budget / ((n_replicates * 2) as u64)) as usize;
    if max_pairs_per_rep == 0 {
        return Err(VNextError::InvalidInput(
            "remaining budget exhausted after Round-1 pilot".into(),
        ));
    }
    // Use largest power of 2 <= max_pairs_per_rep to preserve exact Sobol base-2 net balance.
    let pairs_per_rep = max_pairs_per_rep
        .checked_next_power_of_two()
        .map_or(max_pairs_per_rep, |p| {
            if p > max_pairs_per_rep { p / 2 } else { p }
        })
        .max(1);
    let points_per_rep = 2 * pairs_per_rep;
    let sobol_dims = dim + 2; // dim normals + 1 chi2/df scale + 1 mixture selector.
    let sobol = SobolNet::new(sobol_dims);

    let mut rep_log_z = Vec::with_capacity(n_replicates);
    let mut rep_means = vec![Vec::with_capacity(n_replicates); moment_dim];
    let mut rep_m2 = vec![Vec::with_capacity(n_replicates); moment_dim];
    let mut all_lw = Vec::with_capacity(n_replicates * points_per_rep);

    let mut theta_p = vec![0.0; dim];
    let mut theta_m = vec![0.0; dim];

    for r in 0..n_replicates {
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Production,
            r as u64,
            StreamTag::Proposal,
            2,
        );
        let shifts: Vec<u32> = (0..sobol_dims).map(|_| rng.next_u32()).collect();

        let mut rep_lw = Vec::with_capacity(points_per_rep);
        let mut rep_xs = Vec::with_capacity(points_per_rep);

        for i in 0..pairs_per_rep {
            let u_mix = sobol.shifted_unit(i, dim + 1, shifts[dim + 1]);
            let is_def = u_mix < frozen.alpha;

            let mut eps_sq = 0.0;
            for j in 0..dim {
                let u = sobol.shifted_unit(i, j, shifts[j]);
                let z = norm_quantile(u);
                eps_sq += z * z;
                eps[j] = z;
            }
            // Both antithetic points share the same chi-square scale and mixture component.
            let scale = if is_def {
                let u_rad = sobol.shifted_unit(i, dim, shifts[dim]);
                DEFENSIVE_SCALE / chi2_over_nu_quantile(u_rad, DEFENSIVE_DF).sqrt()
            } else {
                1.0
            };
            let whitened_sq = scale * scale * eps_sq;
            for e in &mut eps {
                *e *= scale;
            }
            linalg::mul_lower_into(&frozen.chol, dim, &eps, &mut delta);
            for j in 0..dim {
                theta_p[j] = frozen.mu[j] + delta[j];
                theta_m[j] = frozen.mu[j] - delta[j];
            }
            let log_q = frozen.log_pdf_from_whitened(whitened_sq);

            let lp_p = target.log_density(&theta_p);
            let lp_m = target.log_density(&theta_m);
            total_evals += 2;

            let lw_p = if lp_p.is_finite() && log_q.is_finite() {
                lp_p - log_q
            } else {
                f64::NEG_INFINITY
            };
            let lw_m = if lp_m.is_finite() && log_q.is_finite() {
                lp_m - log_q
            } else {
                f64::NEG_INFINITY
            };
            rep_lw.push(lw_p);
            rep_lw.push(lw_m);
            rep_xs.push(theta_p.clone());
            rep_xs.push(theta_m.clone());
        }

        let log_z_r = logsumexp(&rep_lw) - (points_per_rep as f64).ln();
        if !log_z_r.is_finite() {
            return Err(VNextError::Numerical(format!(
                "importance weights vanished or became non-finite in RQMC replicate {r} (log_z_r={log_z_r})"
            )));
        }
        rep_log_z.push(log_z_r);
        let w_r = normalize_log_weights(&rep_lw);
        if w_r.iter().any(|w| !w.is_finite()) || w_r.iter().sum::<f64>() <= 0.0 {
            return Err(VNextError::Numerical(format!(
                "normalized importance weights undefined in RQMC replicate {r}"
            )));
        }
        let mut m1_acc = vec![0.0_f64; moment_dim];
        let mut m2_acc = vec![0.0_f64; moment_dim];
        for (x, &wi) in rep_xs.iter().zip(w_r.iter()) {
            if wi == 0.0 {
                continue;
            }
            let (m1_x, m2_x) = map_moments(x)?;
            if m1_x.len() != moment_dim || m2_x.len() != moment_dim {
                return Err(VNextError::InvalidInput(
                    "mapped moment dimension mismatch".into(),
                ));
            }
            for j in 0..moment_dim {
                if !m1_x[j].is_finite() || !m2_x[j].is_finite() {
                    return Err(VNextError::Numerical(
                        "non-finite mapped moment in RQMC replicate".into(),
                    ));
                }
                m1_acc[j] += wi * m1_x[j];
                m2_acc[j] += wi * m2_x[j];
            }
        }
        for j in 0..moment_dim {
            rep_means[j].push(m1_acc[j]);
            rep_m2[j].push(m2_acc[j]);
        }
        all_lw.extend_from_slice(&rep_lw);
    }

    let r_f = n_replicates as f64;
    let log_z_hat = logsumexp(&rep_log_z) - r_f.ln();
    if !log_z_hat.is_finite() {
        return Err(VNextError::Numerical(
            "overall importance weights vanished or became non-finite".into(),
        ));
    }
    let log_z_mcse = if n_replicates >= 2 {
        let rel_var: f64 = rep_log_z
            .iter()
            .map(|&lz| {
                let d = (lz - log_z_hat).exp() - 1.0;
                d * d
            })
            .sum::<f64>()
            / (r_f - 1.0);
        (rel_var / r_f).sqrt()
    } else {
        f64::NAN
    };

    let mut mean_estimate = Vec::with_capacity(moment_dim);
    let mut mean_mcse = Vec::with_capacity(moment_dim);
    let mut second_moment_estimate = Vec::with_capacity(moment_dim);
    for j in 0..moment_dim {
        mean_estimate.push(rep_means[j].iter().sum::<f64>() / r_f);
        mean_mcse.push(variance(&rep_means[j]).sqrt() / r_f.sqrt());
        second_moment_estimate.push(rep_m2[j].iter().sum::<f64>() / r_f);
    }

    let ess = kish_ess(&normalize_log_weights(&all_lw));
    let psis_khat = compute_hz_psis(&all_lw, TiedWeightsPolicy::Undefined)
        .k_hat
        .unwrap_or(f64::NAN);

    Ok(IntegralEstimateSummary {
        normalization_provenance,
        is_absolute_evidence,
        absolute_log_z_hat: is_absolute_evidence.then_some(log_z_hat),
        log_z_hat,
        log_z_mcse,
        mean_estimate,
        mean_mcse,
        second_moment_estimate,
        kish_ess: ess,
        psis_khat,
        defensive_alpha,
        n_replicates,
        points_per_replicate: points_per_rep,
        total_evals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact normalized 4D correlated Gaussian shifted by `mu`.
    struct CorrelatedGaussian4D {
        mu: [f64; 4],
        chol: [f64; 16],
        log_det_chol: f64,
    }

    impl CorrelatedGaussian4D {
        fn new() -> Self {
            let mu = [1.2, -0.8, 0.5, 2.0];
            let mut cov = [
                1.0, 0.5, 0.25, 0.1, 0.5, 1.5, 0.4, 0.2, 0.25, 0.4, 0.8, 0.3, 0.1, 0.2, 0.3, 1.2,
            ];
            linalg::cholesky(&mut cov, 4).unwrap();
            let log_det_chol = linalg::chol_log_det(&cov, 4) * 0.5;
            Self {
                mu,
                chol: cov,
                log_det_chol,
            }
        }
    }

    impl Target for CorrelatedGaussian4D {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut diff = [
                x[0] - self.mu[0],
                x[1] - self.mu[1],
                x[2] - self.mu[2],
                x[3] - self.mu[3],
            ];
            linalg::solve_lower(&self.chol, 4, &mut diff);
            let q: f64 = diff.iter().map(|v| v * v).sum();
            -4.0 * HALF_LN_2PI - self.log_det_chol - 0.5 * q
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp = self.log_density(x);
            let mut diff = [
                x[0] - self.mu[0],
                x[1] - self.mu[1],
                x[2] - self.mu[2],
                x[3] - self.mu[3],
            ];
            linalg::solve_lower(&self.chol, 4, &mut diff);
            linalg::solve_upper_t(&self.chol, 4, &mut diff);
            for j in 0..4 {
                grad[j] = -diff[j];
            }
            lp
        }
    }

    #[test]
    fn independent_batch_contract_is_strictly_rejected() {
        let target = CorrelatedGaussian4D::new();
        let err = run_integral_estimate(&target, &[], OutputContract::IndependentBatch, 42, 4096);
        assert!(err.is_err());
    }

    #[test]
    fn integral_estimate_recovers_4d_correlated_gaussian_with_rqmc_gain() {
        let target = CorrelatedGaussian4D::new();
        let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
        let mut pilot_draws = Vec::with_capacity(64);
        for _ in 0..64 {
            let z = [
                rng.normal_f64(),
                rng.normal_f64(),
                rng.normal_f64(),
                rng.normal_f64(),
            ];
            let delta = linalg::mul_lower(&target.chol, 4, &z);
            pilot_draws.push((0..4).map(|j| target.mu[j] + delta[j]).collect());
        }

        let summary = run_integral_estimate(
            &target,
            &pilot_draws,
            OutputContract::IntegralEstimate,
            99,
            8 * 256 + 1024,
        )
        .expect("integral estimate succeeds");

        assert_eq!(summary.n_replicates, 8);
        assert!(
            summary.log_z_hat.abs() < 0.02,
            "log_z_hat={} (expected 0.0)",
            summary.log_z_hat
        );
        assert!(summary.defensive_alpha >= 0.02 && summary.defensive_alpha <= 0.12);
        assert!(summary.kish_ess > 0.0);

        let total_pts = (summary.n_replicates * summary.points_per_replicate) as f64;
        for j in 0..4 {
            let err = (summary.mean_estimate[j] - target.mu[j]).abs();
            assert!(
                err < 0.01,
                "mean[{j}]={} exact={} err={err}",
                summary.mean_estimate[j],
                target.mu[j]
            );
            // i.i.d. MCSE for coordinate j would be `sqrt(Var(x_j) / total_pts)`.
            let true_var: f64 = (0..=j).map(|k| target.chol[j * 4 + k].powi(2)).sum();
            let iid_mcse = (true_var / total_pts).sqrt();
            assert!(
                summary.mean_mcse[j] < iid_mcse,
                "coord {j}: rqmc mcse={} should beat iid mcse={iid_mcse}",
                summary.mean_mcse[j]
            );
        }
    }

    #[test]
    fn factorized_leaf_lift_matches_analytic_normalizing_constant_and_mean() {
        // 2-block non-Gaussian factorized target given fixed core `u`:
        //   Block 0: z_0 ~ Exp(lambda=1) proposal, f_0(z_0) = exp(-2 * z_0)  (exact Z_0 = 0.5, E[z_0] = 0.5)
        //   Block 1: z_1 ~ Uniform(0, 1) proposal, f_1(z_1) = 3 * z_1^2      (exact Z_1 = 1.0, E[z_1] = 0.75)
        // Outer factor g(u) / q_U(u) = 2.0  =>  exact E[A] = 2.0 * 0.5 * 1.0 = 1.0.
        let n_trials = 4_000;
        let k_j = 8usize;
        let mut sum_a = 0.0;
        let mut sum_a_z0 = 0.0;
        let mut sum_a_z1 = 0.0;

        for t in 0..n_trials {
            let mut rng = Substream::new(2026, PhaseDomain::Production, t as u32, 0);

            let mut c0 = Vec::with_capacity(k_j);
            let mut lw0 = Vec::with_capacity(k_j);
            let mut c1 = Vec::with_capacity(k_j);
            let mut lw1 = Vec::with_capacity(k_j);
            for _ in 0..k_j {
                let u0 = rng.uniform_f64();
                let z0 = -u0.ln();
                c0.push(vec![z0]);
                // ln(exp(-2*z0) / exp(-z0)) = -z0
                lw0.push(-z0);

                let z1 = rng.uniform_f64();
                c1.push(vec![z1]);
                // ln(3*z1^2 / 1)
                lw1.push((3.0 * z1 * z1).ln());
            }

            let blocks = [
                LeafBlockCandidates {
                    candidates: &c0,
                    log_weights: &lw0,
                },
                LeafBlockCandidates {
                    candidates: &c1,
                    log_weights: &lw1,
                },
            ];
            let lift =
                eval_factorized_leaf_lift(2.0_f64.ln(), &blocks, &mut rng).expect("lift succeeds");
            sum_a += lift.outer_weight;
            sum_a_z0 += lift.outer_weight * lift.selected_leaves[0][0];
            sum_a_z1 += lift.outer_weight * lift.selected_leaves[1][0];
        }

        let z_est = sum_a / (n_trials as f64);
        let ez0 = sum_a_z0 / sum_a;
        let ez1 = sum_a_z1 / sum_a;

        assert!((z_est - 1.0).abs() < 0.04, "z_est={z_est} expected 1.0");
        assert!((ez0 - 0.5).abs() < 0.03, "ez0={ez0} expected 0.5");
        assert!((ez1 - 0.75).abs() < 0.03, "ez1={ez1} expected 0.75");

        // Zero-sum safety check: all `-inf` log weights produce `outer_weight == 0.0` cleanly.
        let c_zero = vec![vec![0.0], vec![1.0]];
        let lw_zero = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut rng = Substream::new(9, PhaseDomain::Production, 0, 0);
        let zero_lift = eval_factorized_leaf_lift(
            0.0,
            &[LeafBlockCandidates {
                candidates: &c_zero,
                log_weights: &lw_zero,
            }],
            &mut rng,
        )
        .expect("zero-sum safe");
        assert_eq!(zero_lift.outer_weight, 0.0);
        assert_eq!(zero_lift.log_outer_weight, f64::NEG_INFINITY);
    }

    #[test]
    fn adversarial_factorized_leaf_lift_accumulates_in_log_space() {
        // Astra P0.6: [800.0, -800.0] must cancel cleanly in log space to 1.0 (not inf * 0 = 0).
        let c0 = vec![vec![0.0]];
        let c1 = vec![vec![1.0]];
        let blocks = [
            LeafBlockCandidates {
                candidates: &c0,
                log_weights: &[800.0],
            },
            LeafBlockCandidates {
                candidates: &c1,
                log_weights: &[-800.0],
            },
        ];
        let mut rng = Substream::new(13, PhaseDomain::Production, 0, 0);
        let lift = eval_factorized_leaf_lift(0.0, &blocks, &mut rng).expect("must not overflow");
        assert!((lift.log_outer_weight - 0.0).abs() < 1e-12);
        assert!((lift.outer_weight - 1.0).abs() < 1e-12);

        // NaN or +inf must return None rather than masquerading as zero mass.
        let bad = [LeafBlockCandidates {
            candidates: &c0,
            log_weights: &[f64::NAN],
        }];
        assert!(eval_factorized_leaf_lift(0.0, &bad, &mut rng).is_none());
        let inf_bad = [LeafBlockCandidates {
            candidates: &c0,
            log_weights: &[f64::INFINITY],
        }];
        assert!(eval_factorized_leaf_lift(0.0, &inf_bad, &mut rng).is_none());
    }

    #[test]
    fn adversarial_zero_weight_uniform_returns_error_not_zero_mean() {
        // Astra P0.7: Uniform(1e6, 1e6+1) with pilot near 0 gives all -inf weights;
        // must return Err rather than Ok(mean_estimate = [0.0]).
        struct FarUniform;
        impl Target for FarUniform {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                if (1_000_000.0..=1_000_001.0).contains(&x[0]) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = 0.0;
                self.log_density(x)
            }
        }
        let target = FarUniform;
        let pilot = vec![vec![0.0], vec![0.1], vec![-0.1], vec![0.2]];
        let res = run_integral_estimate(&target, &pilot, OutputContract::IntegralEstimate, 7, 1024);
        assert!(
            res.is_err(),
            "zero-weight IntegralEstimate must return Err, got {res:?}"
        );
    }
}
