//! Kernels 2 & 3 (Waste-Free Tempered SMC, Batched Plate Block CSIR) and free-width profiler.

use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::device::GpuError;

use super::batched_hmc::{
    CheesHmcSoaConfig, next_normal_pair, run_persistent_chees_hmc_soa,
    run_persistent_chees_hmc_soa_with_snapshots,
};
use super::buffer::SoaParticleBuffer;
use super::double_float::ForcePrecisionMode;
use super::targets::{AnisotropicGaussianTarget, SoaTarget};
use super::{
    DEFAULT_WARP_ALIGN, SOA_PAR_ELEM_THRESHOLD, SOA_PAR_RNG_THRESHOLD, SOA_PARTICLE_CHUNK,
};

// ============================================================================
// 7. Kernel 2: Waste-Free Tempered SMC (SoA)
// ============================================================================

/// Configuration for [`run_waste_free_tempered_smc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemperedSmcSoaConfig {
    /// Total ensemble size `N = n_ancestors * chain_length`.
    pub n_particles: usize,
    /// Number of resampled ancestors `M` per tempering stage (must divide `n_particles`).
    /// Setting `n_ancestors < n_particles` activates Dau & Chopin (2022) waste-free SMC
    /// where each ancestor runs `P - 1 = (N / M) - 1` HMC steps and all `N` states are kept.
    pub n_ancestors: usize,
    /// Leapfrog steps per mutation transition.
    pub n_leapfrog: usize,
    /// Leapfrog step size `epsilon > 0`.
    pub step_size: f64,
    /// Target CESS fraction in `(0, 1)` for adaptive tempering schedule bisection.
    pub cess_target_fraction: f64,
    /// Maximum tempering stages (safety bound).
    pub max_stages: usize,
    /// Reference Gaussian prior mean (`len == dim`).
    pub prior_mean: Vec<f64>,
    /// Reference Gaussian prior std (`len == dim`, all `> 0`).
    pub prior_std: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
}

/// Output from [`run_waste_free_tempered_smc_soa`].
#[derive(Clone, Debug, PartialEq)]
pub struct TemperedSmcSoaResult {
    /// Final particle ensemble at `beta = 1.0` in coalesced SoA layout.
    pub particles: SoaParticleBuffer,
    /// Unbiased-in-Z log normalizing constant estimate `log Z_hat`.
    pub log_z_hat: f64,
    /// Adaptive inverse-temperature ladder `0.0 = beta_0 < beta_1 < ... <= beta_T = 1.0`.
    pub betas: Vec<f64>,
    /// Per-stage relative CESS (`CESS / N`) achieved at each tempering step.
    pub cess_fractions: Vec<f64>,
    /// Final per-coordinate posterior mean.
    pub posterior_mean: Vec<f64>,
    /// Final per-coordinate posterior variance.
    pub posterior_var: Vec<f64>,
    /// Mean HMC mutation acceptance rate across all stages.
    pub mean_accept_rate: f64,
}

/// Tempered target `log pi_beta(x) = (1 - beta) * log pi_0(x) + beta * log pi_1(x)`.
///
/// Fuses the analytical diagonal Gaussian prior directly into `logp_out` and `grad_out`
/// after evaluating `self.target.eval_soa`, avoiding any per-substep `SoaParticleBuffer`
/// or `Vec` heap allocation while staying bit-identical to explicit prior evaluation.
struct TemperedTarget<'a, T: SoaTarget> {
    target: &'a T,
    prior: &'a AnisotropicGaussianTarget,
    prior_log_norm: f64,
    beta: f64,
}

impl<T: SoaTarget> SoaTarget for TemperedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        self.target.eval_soa(q, logp_out, grad_out);

        let b = self.beta;
        let one_minus_b = 1.0 - b;
        let log_norm = self.prior_log_norm;
        let q_stride = q.stride();
        let g_stride = grad_out.stride();
        let q_raw = q.raw_slice();
        let mean = &self.prior.mean;
        let inv_var = &self.prior.inv_var;

        let combine_lp_chunk = |(chunk_idx, lp_chunk): (usize, &mut [f64])| {
            let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
            let len = lp_chunk.len();
            let mut lp_prior = [log_norm; SOA_PARTICLE_CHUNK];
            for coord in 0..d {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                for i in 0..len {
                    let diff = qs[i] - mu;
                    lp_prior[i] -= 0.5 * iv * diff * diff;
                }
            }
            for i in 0..len {
                lp_chunk[i] = one_minus_b * lp_prior[i] + b * lp_chunk[i];
            }
        };

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n]
                .chunks_mut(SOA_PARTICLE_CHUNK)
                .enumerate()
                .for_each(combine_lp_chunk);
            for coord in 0..d {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = q.coord_slice(coord);
                let gt = grad_out.coord_slice_mut(coord);
                for p in 0..n {
                    let gp = -iv * (qs[p] - mu);
                    gt[p] = one_minus_b * gp + b * gt[p];
                }
            }
            return;
        }

        rayon::join(
            || {
                logp_out[..n]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .enumerate()
                    .for_each(combine_lp_chunk);
            },
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(g_stride)
                    .enumerate()
                    .for_each(|(coord, g_row)| {
                        let mu = mean[coord];
                        let iv = inv_var[coord];
                        let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                        let gt = &mut g_row[..n];
                        for p in 0..n {
                            let gp = -iv * (qs[p] - mu);
                            gt[p] = one_minus_b * gp + b * gt[p];
                        }
                    });
            },
        );
    }
}

/// Compute relative Conditional ESS `CESS(delta_beta) / N` for uniform-weight particles
/// without temporary heap allocations.
#[allow(clippy::cast_precision_loss)]
fn relative_cess(log_potential: &[f64], delta_beta: f64) -> f64 {
    let n = log_potential.len();
    let n_f = n as f64;
    let mut max1 = f64::NEG_INFINITY;
    let mut max2 = f64::NEG_INFINITY;
    for &lp in log_potential {
        let v = delta_beta * lp;
        max1 = max1.max(v);
        max2 = max2.max(2.0 * v);
    }
    let lse1 = if max1.is_finite() {
        let sum1: f64 = log_potential
            .iter()
            .map(|&lp| (delta_beta * lp - max1).exp())
            .sum();
        max1 + sum1.ln()
    } else {
        max1
    };
    let lse2 = if max2.is_finite() {
        let sum2: f64 = log_potential
            .iter()
            .map(|&lp| (2.0 * (delta_beta * lp) - max2).exp())
            .sum();
        max2 + sum2.ln()
    } else {
        max2
    };
    if !lse1.is_finite() || !lse2.is_finite() {
        return 0.0;
    }
    // CESS / N = (sum w_i)^2 / (N * sum w_i^2) = exp(2*lse1 - lse2 - ln(N))
    (2.0 * lse1 - lse2 - n_f.ln()).exp().clamp(0.0, 1.0)
}

/// Bisect `delta_beta in (0, 1 - beta]` so `CESS(delta_beta) / N >= target_frac`.
fn choose_delta_beta(log_potential: &[f64], beta: f64, target_frac: f64) -> f64 {
    let remaining = 1.0 - beta;
    if relative_cess(log_potential, remaining) >= target_frac {
        return remaining;
    }
    let mut lo = 0.0;
    let mut hi = remaining;
    for _ in 0..48 {
        let mid = f64::midpoint(lo, hi);
        if relative_cess(log_potential, mid) >= target_frac {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.max(1e-6_f64.min(remaining))
}

/// Systematic resampling over `log_w` with finite `lse = log_sum_exp(log_w)`.
///
/// Tracks `last_finite_idx` over finite positive-weight slots, clamps `cdf[last_finite_idx] = 1.0`,
/// and advances `cursor` while `cursor < last_finite_idx && (!log_w[cursor].is_finite() || cdf[cursor] <= u)`
/// (strict `u < cdf`), ensuring neither `u == 0.0` nor CDF rounding below `1.0` can ever select a
/// `-inf` (zero-weight) particle (`#333`).
#[allow(clippy::cast_precision_loss)]
pub(super) fn systematic_resample_from_log_weights(
    log_w: &[f64],
    lse: f64,
    u0: f64,
    cdf: &mut [f64],
    ancestor_idx: &mut [usize],
) {
    let n = log_w.len();
    let m = ancestor_idx.len();
    let mut acc = 0.0_f64;
    let mut last_finite_idx = 0_usize;
    let mut found_positive = false;
    for p in 0..n {
        if log_w[p].is_finite() {
            let w = (log_w[p] - lse).exp();
            if w > 0.0 {
                acc += w;
                last_finite_idx = p;
                found_positive = true;
            }
        }
        cdf[p] = acc;
    }
    debug_assert!(
        found_positive,
        "finite LSE guarantees at least one positive weight"
    );
    cdf[last_finite_idx] = 1.0;

    let mut cursor = 0_usize;
    for (a, slot) in ancestor_idx.iter_mut().enumerate() {
        let u = (u0 + (a as f64)) / (m as f64);
        while cursor < last_finite_idx && (!log_w[cursor].is_finite() || cdf[cursor] <= u) {
            cursor += 1;
        }
        *slot = cursor;
    }
}

/// Categorical draw from normalized weights `norm_w` paired with raw `log_w` for `u in [0, 1)`.
///
/// Tracks `last_finite_idx`, skips `-inf` / zero-weight slots, and tests strict `u < cdf`
/// so neither `u == 0.0` with candidate `0` at `-inf` nor CDF rounding `< 1.0` with
/// candidate `K - 1` at `-inf` can ever select a `-inf` slot (`#333`).
pub(super) fn select_categorical_from_weights(log_w: &[f64], norm_w: &[f64], u: f64) -> usize {
    let mut last_finite_idx = 0_usize;
    let mut found_positive = false;
    let mut cdf = 0.0_f64;
    for (j, (&lw, &w)) in log_w.iter().zip(norm_w.iter()).enumerate() {
        if !lw.is_finite() || w <= 0.0 {
            continue;
        }
        last_finite_idx = j;
        found_positive = true;
        cdf += w;
        if u < cdf {
            return j;
        }
    }
    debug_assert!(
        found_positive,
        "finite LSE guarantees at least one positive weight"
    );
    last_finite_idx
}

/// Execute GPU-style Waste-Free Tempered SMC in coalesced SoA layout.
///
/// # Errors
/// Returns [`GpuError`] if configuration shapes or parameters are invalid, or
/// [`GpuError::WeightExtinction`] if a tempering stage produces a non-finite log-sum-exp
/// across particle incremental weights (e.g. all `-inf` or any `NaN` / `+inf`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub fn run_waste_free_tempered_smc_soa<T: SoaTarget>(
    target: &T,
    config: &TemperedSmcSoaConfig,
) -> Result<TemperedSmcSoaResult, GpuError> {
    let d = target.dim();
    let n = config.n_particles;
    let m = config.n_ancestors;
    if n == 0 || m == 0 || !n.is_multiple_of(m) {
        return Err(GpuError::InvalidLaunchShape(format!(
            "n_ancestors ({m}) must be >= 1 and divide n_particles ({n})"
        )));
    }
    if config.prior_mean.len() != d || config.prior_std.len() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: config.prior_mean.len(),
        });
    }
    if !(0.0..1.0).contains(&config.cess_target_fraction) {
        return Err(GpuError::InvalidLaunchShape(
            "cess_target_fraction must be in (0, 1)".to_owned(),
        ));
    }

    let chain_len = n / m;
    let prior = AnisotropicGaussianTarget {
        mean: config.prior_mean.clone(),
        inv_var: config.prior_std.iter().map(|&s| 1.0 / (s * s)).collect(),
    };
    let prior_log_norm = prior.log_norm();

    // 1. Initialize N particles from reference prior pi_0 in SoA layout (hoisted flat buffer).
    let mut particles = SoaParticleBuffer::with_default_align(d, n)?;
    let init_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Pilot);
    let mut draws_flat = vec![0.0_f64; n * d];
    let gen_init_particle = |(p, x): (usize, &mut [f64])| {
        let mut rng = Substream::from_phase_key(init_key, p as u32, 0);
        let mut j = 0;
        while j < d {
            let (z0, z1) = next_normal_pair(&mut rng);
            x[j] = config.prior_mean[j] + config.prior_std[j] * z0;
            if j + 1 < d {
                x[j + 1] = config.prior_mean[j + 1] + config.prior_std[j + 1] * z1;
            }
            j += 2;
        }
    };
    if n >= 32 && d * n >= SOA_PAR_RNG_THRESHOLD {
        draws_flat
            .par_chunks_mut(d)
            .enumerate()
            .for_each(gen_init_particle);
    } else {
        draws_flat
            .chunks_mut(d)
            .enumerate()
            .for_each(gen_init_particle);
    }
    for coord in 0..d {
        let qs = particles.coord_slice_mut(coord);
        for (p, dst) in qs.iter_mut().enumerate() {
            *dst = draws_flat[p * d + coord];
        }
    }

    let mut beta = 0.0_f64;
    let mut log_z_hat = 0.0_f64;
    let mut betas = vec![0.0_f64];
    let mut cess_fractions = Vec::new();
    let mut lp_target = vec![0.0; n];
    let mut lp_prior = vec![0.0; n];
    let mut log_pot = vec![0.0; n];
    let mut log_w = vec![0.0; n];
    let mut cdf = vec![0.0; n];
    let mut ancestor_idx = vec![0_usize; m];
    let mut grad_scratch = SoaParticleBuffer::with_default_align(d, n)?;
    let mut ancestors = SoaParticleBuffer::with_default_align(d, m)?;
    let mut mom = SoaParticleBuffer::with_default_align(d, m)?;
    let mut next_particles = SoaParticleBuffer::with_default_align(d, n)?;

    let resamp_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Resampling);
    let mut accept_sum = 0.0_f64;
    let mut accept_stages = 0_usize;

    for stage in 0..config.max_stages {
        if beta >= 1.0 - 1e-12 {
            break;
        }
        target.eval_soa(&particles, &mut lp_target, &mut grad_scratch);
        // Compute reference Gaussian prior log-density directly (no unused gradient writes).
        lp_prior.fill(prior_log_norm);
        for coord in 0..d {
            let mu = prior.mean[coord];
            let iv = prior.inv_var[coord];
            let qs = particles.coord_slice(coord);
            for p in 0..n {
                let diff = qs[p] - mu;
                lp_prior[p] -= 0.5 * iv * diff * diff;
            }
        }
        for p in 0..n {
            log_pot[p] = lp_target[p] - lp_prior[p];
        }

        let delta_beta = choose_delta_beta(&log_pot, beta, config.cess_target_fraction);
        let next_beta = (beta + delta_beta).min(1.0);
        let actual_db = next_beta - beta;
        cess_fractions.push(relative_cess(&log_pot, actual_db));

        for p in 0..n {
            log_w[p] = actual_db * log_pot[p];
        }
        let lse = log_sum_exp(&log_w);
        if !lse.is_finite() {
            return Err(GpuError::WeightExtinction {
                detail: format!(
                    "waste-free tempered SMC stage {stage} (beta={next_beta:.6}): non-finite log-sum-exp ({lse}) across {n} particles"
                ),
            });
        }
        log_z_hat += lse - (n as f64).ln();

        // Normalized CDF + systematic resampling of M ancestors: skip `-inf`/zero-weight
        // slots with strict `u < cdf` and bound `cursor <= last_finite_idx` so `u == 0.0`
        // or CDF rounding can never select a `-inf` particle (#333).
        let mut rng = Substream::from_phase_key(resamp_key, 0, stage as u64);
        let u0 = rng.uniform_f64_half_open();
        systematic_resample_from_log_weights(&log_w, lse, u0, &mut cdf, &mut ancestor_idx);
        // Coalesced `coord`-outer gather of resampled ancestors.
        for coord in 0..d {
            let src = particles.coord_slice(coord);
            let dst = ancestors.coord_slice_mut(coord);
            for (a, &src_idx) in ancestor_idx.iter().enumerate() {
                dst[a] = src[src_idx];
            }
        }

        // Waste-Free Mutation: retain ancestors (slot 0) + (chain_len - 1) HMC steps,
        // or when chain_len == 1 run 2 HMC steps on all M = N particles.
        let tempered = TemperedTarget {
            target,
            prior: &prior,
            prior_log_norm,
            beta: next_beta,
        };
        mom.raw_slice_mut().fill(0.0);

        if chain_len == 1 {
            let hmc_cfg = CheesHmcSoaConfig {
                n_steps: 2,
                n_leapfrog: config.n_leapfrog,
                step_size: config.step_size,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: config.seed.wrapping_add(10_000 + stage as u64),
                step_offset: 0,
            };
            let res = run_persistent_chees_hmc_soa(&tempered, &mut ancestors, &mut mom, &hmc_cfg)?;
            accept_sum += res.accept_rate;
            accept_stages += 1;
            core::mem::swap(&mut particles, &mut ancestors);
        } else {
            // Slot 0 = resampled ancestors themselves.
            for coord in 0..d {
                let dst = next_particles.coord_slice_mut(coord);
                let src = ancestors.coord_slice(coord);
                dst[0..m].copy_from_slice(src);
            }
            // Slots 1..chain_len = sequential HMC transitions of the M ancestors in a single
            // persistent carry-over rollout (carries `(lp, grad)` and scratch buffers across
            // all `chain_len - 1` steps, eliminating `chain_len - 2` redundant initial
            // `eval_soa` calls and `4 * (chain_len - 1)` `SoaParticleBuffer` allocations).
            let hmc_cfg = CheesHmcSoaConfig {
                n_steps: chain_len - 1,
                n_leapfrog: config.n_leapfrog,
                step_size: config.step_size,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: config.seed.wrapping_add(10_000 + stage as u64),
                step_offset: 1,
            };
            let _res = run_persistent_chees_hmc_soa_with_snapshots(
                &tempered,
                &mut ancestors,
                &mut mom,
                &hmc_cfg,
                false,
                Some((&mut next_particles, m, &mut accept_sum, &mut accept_stages)),
            )?;
            core::mem::swap(&mut particles, &mut next_particles);
        }

        beta = next_beta;
        betas.push(beta);
    }

    let posterior_mean = particles.coord_means();
    let posterior_var = particles.coord_vars();
    let mean_accept_rate = if accept_stages > 0 {
        accept_sum / (accept_stages as f64)
    } else {
        0.0
    };

    Ok(TemperedSmcSoaResult {
        particles,
        log_z_hat,
        betas,
        cess_fractions,
        posterior_mean,
        posterior_var,
        mean_accept_rate,
    })
}

// ============================================================================
// 8. Kernel 3: Batched Plate Block Conditional SIR (SoA)
// ============================================================================

/// Zero-magic-number §4 Square-Root Allocation Law for Block Conditional SIR:
/// `K_i^* = 1 + ceil(sqrt(2 * (1 + chi2_hat) * C_i))`, where `C_i = c_phi / (N * c_block)`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn optimal_csir_candidates(chi2_hat: f64, c_phi: f64, n_blocks: usize, c_block: f64) -> usize {
    if n_blocks == 0
        || !c_block.is_finite()
        || c_block <= 0.0
        || !c_phi.is_finite()
        || c_phi <= 0.0
        || !chi2_hat.is_finite()
    {
        return 2;
    }
    let c_i = c_phi / ((n_blocks as f64) * c_block);
    let radicand = (2.0 * (1.0 + chi2_hat.max(0.0)) * c_i).max(0.0);
    if !radicand.is_finite() {
        return usize::MAX;
    }
    1_usize
        .saturating_add(radicand.sqrt().ceil() as usize)
        .max(2)
}

/// Configuration for [`run_batched_block_csir_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockCsirSoaConfig {
    /// Number of independent plate blocks `N`.
    pub n_blocks: usize,
    /// Number of candidates `K` per block (`>= 2`).
    pub n_candidates: usize,
    /// Parameter dimension per block `d_b >= 1`.
    pub block_dim: usize,
    /// Per-block diagonal Gaussian proposal means (`len == n_blocks * block_dim`, row-major).
    pub proposal_means: Vec<f64>,
    /// Per-block diagonal Gaussian proposal stds (`len == n_blocks * block_dim`, all `> 0`).
    pub proposal_stds: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Step index for counter-based RNG substreams.
    pub step_idx: u64,
}

/// Output from [`run_batched_block_csir_soa`].
#[derive(Clone, Debug, PartialEq)]
pub struct BlockCsirSoaResult {
    /// One categorically resampled draw per block (`[block_dim, align(n_blocks)]` SoA).
    pub resampled_draws: SoaParticleBuffer,
    /// Selected candidate index `k in 0..K` for each block (`len == n_blocks`).
    pub selected_indices: Vec<usize>,
    /// Unbiased-in-Z per-block log normalizing constant estimate `log Z_hat_i` (`len == n_blocks`).
    pub block_log_z: Vec<f64>,
    /// Rao-Blackwellized per-block posterior mean (`[block_dim, align(n_blocks)]` SoA).
    pub rb_means: SoaParticleBuffer,
    /// Rao-Blackwellized per-block posterior variance (`[block_dim, align(n_blocks)]` SoA).
    pub rb_vars: SoaParticleBuffer,
    /// Per-block importance-weight ESS (`len == n_blocks`).
    pub block_ess: Vec<f64>,
}

struct BlockSummary {
    log_z: f64,
    chosen: usize,
    ess: f64,
    rb_mu: Vec<f64>,
    rb_var: Vec<f64>,
}

/// Evaluate `N * K` independent low-`d` block proposals in a single coalesced flat SoA
/// launch `[block_dim, align(N * K)]`, performing per-block categorical resampling,
/// unbiased `log Z_hat_i` estimation, and Rao-Blackwellized posterior moment accumulation.
///
/// When `conditional_states` is `Some(states)` (`[block_dim, align(N)]`), candidate `k = 0`
/// of each block is fixed to the conditioning state (exact Conditional SIR invariance);
/// when `None`, all `K` candidates are fresh i.i.d. draws (exact SIR / unbiased `Z_hat_i`).
///
/// `eval_block_logp(block_idx, candidate_flat_idx, proposals_soa)` returns `log p_i(x_{i,k})`.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes or parameters, or [`GpuError::WeightExtinction`]
/// if any block's candidate log-weights have a non-finite log-sum-exp (e.g. all `-inf` or
/// any `NaN` / `+inf`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub fn run_batched_block_csir_soa<F>(
    config: &BlockCsirSoaConfig,
    conditional_states: Option<&SoaParticleBuffer>,
    eval_block_logp: F,
) -> Result<BlockCsirSoaResult, GpuError>
where
    F: Fn(usize, usize, &SoaParticleBuffer) -> f64 + Sync,
{
    let n = config.n_blocks;
    let k = config.n_candidates;
    let d = config.block_dim;
    if n == 0 || k < 2 || d == 0 {
        return Err(GpuError::InvalidLaunchShape(format!(
            "Block CSIR requires n_blocks >= 1, n_candidates >= 2, block_dim >= 1 (got N={n}, K={k}, d={d})"
        )));
    }
    let expected_prop = n * d;
    if config.proposal_means.len() != expected_prop || config.proposal_stds.len() != expected_prop {
        return Err(GpuError::ShapeMismatch {
            expected: expected_prop,
            actual: config.proposal_means.len(),
        });
    }
    if let Some(cond) = conditional_states
        && (cond.dim() != d || cond.n_particles() != n)
    {
        return Err(GpuError::ShapeMismatch {
            expected: n * d,
            actual: cond.dim() * cond.n_particles(),
        });
    }

    let total_candidates = n * k;
    let mut proposals_soa = SoaParticleBuffer::with_default_align(d, total_candidates)?;
    let prop_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);

    // 1. Generate all N * K proposals into flat coalesced SoA `[d, align(N * K)]`.
    let raw_proposals: Vec<Vec<f64>> = (0..total_candidates)
        .into_par_iter()
        .map(|flat| {
            let block_i = flat / k;
            let cand_k = flat % k;
            if cand_k == 0
                && let Some(cond) = conditional_states
            {
                return (0..d).map(|c| cond.get(c, block_i)).collect();
            }
            let mut rng = Substream::from_phase_key(prop_key, flat as u32, config.step_idx);
            let mut x = vec![0.0; d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                let idx0 = block_i * d + j;
                x[j] = config.proposal_means[idx0] + config.proposal_stds[idx0] * z0;
                if j + 1 < d {
                    let idx1 = block_i * d + j + 1;
                    x[j + 1] = config.proposal_means[idx1] + config.proposal_stds[idx1] * z1;
                }
                j += 2;
            }
            x
        })
        .collect();

    for coord in 0..d {
        let slice = proposals_soa.coord_slice_mut(coord);
        for (dst, row) in slice.iter_mut().zip(&raw_proposals) {
            *dst = row[coord];
        }
    }

    // 2. Coalesced flat evaluation of log importance weights log w_{i,k} = log p_i(x) - log q_i(x).
    let log_weights: Vec<f64> = (0..total_candidates)
        .into_par_iter()
        .map(|flat| {
            let block_i = flat / k;
            let log_p = eval_block_logp(block_i, flat, &proposals_soa);
            let mut log_q = 0.0;
            for coord in 0..d {
                let idx = block_i * d + coord;
                let mu = config.proposal_means[idx];
                let sd = config.proposal_stds[idx];
                let diff = (proposals_soa.get(coord, flat) - mu) / sd;
                log_q -= 0.5 * diff * diff + sd.ln() + HALF_LN_2PI;
            }
            log_p - log_q
        })
        .collect();

    // 3. Per-block log Z_hat_i, ESS, categorical resampling, and Rao-Blackwellized moments.
    let is_conditional = conditional_states.is_some();
    let resamp_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Resampling);
    let block_summaries: Vec<Result<BlockSummary, GpuError>> = (0..n)
        .into_par_iter()
        .map(|block_i| {
            let base = block_i * k;
            let lw = &log_weights[base..base + k];
            let lse = log_sum_exp(lw);
            if !lse.is_finite() {
                return Err(GpuError::WeightExtinction {
                    detail: format!(
                        "batched block CSIR block {block_i}: non-finite log-sum-exp ({lse}) across {k} candidates"
                    ),
                });
            }
            // In conditional mode (incumbent at slot 0), unbiased block evidence averages
            // strictly over the K - 1 fresh candidate weights (slots 1..K); categorical
            // transition resampling and Rao-Blackwellized moments still use all K candidates.
            let log_z = if is_conditional {
                let lse_fresh = log_sum_exp(&lw[1..]);
                lse_fresh - ((k - 1) as f64).ln()
            } else {
                lse - (k as f64).ln()
            };

            let mut norm_w = vec![0.0; k];
            let mut sum_w2 = 0.0;
            for j in 0..k {
                let w = (lw[j] - lse).exp();
                norm_w[j] = w;
                sum_w2 += w * w;
            }
            let ess = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };

            // Categorical resampling draw: track `last_finite_idx`, skip `-inf`/zero-weight
            // slots, and check strict `u < cdf` so neither `u == 0.0` nor CDF rounding can
            // ever select a `-inf` candidate (#333).
            let mut rng = Substream::from_phase_key(resamp_key, block_i as u32, config.step_idx);
            let u = rng.uniform_f64_half_open();
            let chosen = select_categorical_from_weights(lw, &norm_w, u);

            // Rao-Blackwellized posterior mean & variance across all K candidates.
            let mut rb_mu = vec![0.0; d];
            let mut rb_var = vec![0.0; d];
            for coord in 0..d {
                let mut mu = 0.0;
                for (j, &weight) in norm_w.iter().enumerate() {
                    mu += weight * proposals_soa.get(coord, base + j);
                }
                let mut var = 0.0;
                for (j, &weight) in norm_w.iter().enumerate() {
                    let diff = proposals_soa.get(coord, base + j) - mu;
                    var += weight * diff * diff;
                }
                rb_mu[coord] = mu;
                rb_var[coord] = var;
            }
            Ok(BlockSummary {
                log_z,
                chosen,
                ess,
                rb_mu,
                rb_var,
            })
        })
        .collect();
    let block_summaries: Vec<BlockSummary> = block_summaries
        .into_iter()
        .collect::<Result<Vec<_>, GpuError>>()?;

    let mut resampled_draws = SoaParticleBuffer::with_default_align(d, n)?;
    let mut rb_means = SoaParticleBuffer::with_default_align(d, n)?;
    let mut rb_vars = SoaParticleBuffer::with_default_align(d, n)?;
    let mut block_log_z = Vec::with_capacity(n);
    let mut selected_indices = Vec::with_capacity(n);
    let mut block_ess = Vec::with_capacity(n);

    for (block_i, summary) in block_summaries.into_iter().enumerate() {
        block_log_z.push(summary.log_z);
        selected_indices.push(summary.chosen);
        block_ess.push(summary.ess);
        let flat_chosen = block_i * k + summary.chosen;
        for coord in 0..d {
            resampled_draws.set(coord, block_i, proposals_soa.get(coord, flat_chosen));
            rb_means.set(coord, block_i, summary.rb_mu[coord]);
            rb_vars.set(coord, block_i, summary.rb_var[coord]);
        }
    }

    Ok(BlockCsirSoaResult {
        resampled_draws,
        selected_indices,
        block_log_z,
        rb_means,
        rb_vars,
        block_ess,
    })
}

// ============================================================================
// 9. Device Free-Width Profiler (`measure_free_width_curve`)
// ============================================================================

/// Single measurement point on the empirical device batch-width cost curve `c(B)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreeWidthPoint {
    /// Batch size `B` (number of parallel particles/chains).
    pub batch_size: usize,
    /// Measured wall-clock cost per batched evaluation `c(B)` in seconds.
    pub cost_secs: f64,
    /// Throughput `B / c(B)` in particle-evaluations per second.
    pub throughput: f64,
    /// Estimated working-set memory footprint in bytes for this batch size.
    pub memory_bytes: usize,
}

/// Empirical free-width curve returned by [`measure_free_width_curve`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreeWidthProfile {
    /// Measured `(B, c(B), B / c(B))` sweep points in increasing order of `B`.
    pub points: Vec<FreeWidthPoint>,
    /// Optimal free parallel width `W = argmax_B (B / c(B))` under `memory_budget_bytes`.
    pub optimal_width: usize,
    /// Peak measured throughput `W / c(W)` in particle-evaluations per second.
    pub peak_throughput: f64,
    /// Configured memory budget `M_mem` in bytes.
    pub memory_budget_bytes: usize,
}

/// Empirically sweep batch sizes `B in {1, 2, 4, 8, ...}` under memory budget
/// `memory_budget_bytes` (`M_mem`) to measure `c(B)` and return `W = argmax_B B / c(B)`
/// for Cascade vNext's §4 zero-magic-number kernel selector.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] if `dim == 0`, `max_batch == 0`, or
/// `memory_budget_bytes` cannot fit even `B = 1`.
#[allow(clippy::cast_precision_loss)]
pub fn measure_free_width_curve<T: SoaTarget>(
    target: &T,
    memory_budget_bytes: usize,
    max_batch: usize,
    iters_per_point: usize,
) -> Result<FreeWidthProfile, GpuError> {
    let d = target.dim();
    if d == 0 || max_batch == 0 || iters_per_point == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "dim, max_batch, and iters_per_point must all be >= 1".to_owned(),
        ));
    }

    // Working set per batch: q + grad (2 SoA f64 buffers) + logp (1 f64 per particle).
    let mut points = Vec::new();
    let mut b = 1_usize;
    while b <= max_batch {
        let stride = b.div_ceil(DEFAULT_WARP_ALIGN) * DEFAULT_WARP_ALIGN;
        let mem_bytes =
            2 * d * stride * core::mem::size_of::<f64>() + b * core::mem::size_of::<f64>();
        if mem_bytes > memory_budget_bytes {
            break;
        }

        let mut q = SoaParticleBuffer::with_default_align(d, b)?;
        for coord in 0..d {
            let s = q.coord_slice_mut(coord);
            for (p, v) in s.iter_mut().enumerate() {
                *v = 0.01 * ((p + coord) as f64);
            }
        }
        let mut lp = vec![0.0; b];
        let mut grad = SoaParticleBuffer::with_default_align(d, b)?;

        // Warmup evaluation.
        target.eval_soa(&q, &mut lp, &mut grad);

        // Timed sweep (take median of 3 mini-trials to suppress OS jitter).
        let mut trial_secs = [0.0_f64; 3];
        for slot in &mut trial_secs {
            let t0 = Instant::now();
            for _ in 0..iters_per_point {
                target.eval_soa(&q, &mut lp, &mut grad);
                core::hint::black_box(&lp);
            }
            *slot = t0.elapsed().as_secs_f64() / (iters_per_point as f64);
        }
        trial_secs.sort_by(f64::total_cmp);
        let cost_secs = trial_secs[1].max(1e-12);
        let throughput = (b as f64) / cost_secs;

        points.push(FreeWidthPoint {
            batch_size: b,
            cost_secs,
            throughput,
            memory_bytes: mem_bytes,
        });

        match b.checked_mul(2) {
            Some(next) => b = next,
            None => break,
        }
    }

    let best = points
        .iter()
        .copied()
        .max_by(|a, b| a.throughput.total_cmp(&b.throughput))
        .ok_or_else(|| {
            GpuError::InvalidLaunchShape(format!(
                "memory_budget_bytes ({memory_budget_bytes}) too small for B=1 at dim={d}"
            ))
        })?;

    Ok(FreeWidthProfile {
        points,
        optimal_width: best.batch_size,
        peak_throughput: best.throughput,
        memory_budget_bytes,
    })
}

/// Kernel choice returned by the §4 zero-magic-number predicted wall-clock law.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VnextKernelChoice {
    /// Branchless fixed-shape ChEES-HMC (preferred at wide free parallel width `W`).
    CheesHmc,
    /// Pooled `BdLr`-NUTS (preferred at narrow free parallel width `W`).
    PooledNuts,
}

/// Select between ChEES-HMC and Pooled NUTS using §4's zero-magic-number wall-clock law:
/// minimize `S_k(B) + n_k * tau_k(B)` where `tau_k(B) = c(B) * g_bar_k(B) / (B * e_k)`.
///
/// Requires `batch_size >= 2 * (metric_rank + 2)` to admit cross-fold ChEES-HMC.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn select_kernel_by_wall_clock(
    batch_size: usize,
    metric_rank: usize,
    c_batch: f64,
    warmup_cost_chees: f64,
    warmup_cost_nuts: f64,
    n_req_ess: f64,
    g_bar_chees: f64,
    e_chees: f64,
    g_bar_nuts_lockstep: f64,
    e_nuts: f64,
) -> VnextKernelChoice {
    if batch_size < 2 * (metric_rank + 2) || e_chees <= 0.0 {
        return VnextKernelChoice::PooledNuts;
    }
    if e_nuts <= 0.0 {
        return VnextKernelChoice::CheesHmc;
    }
    let b_f = batch_size as f64;
    let tau_chees = (c_batch * g_bar_chees) / (b_f * e_chees);
    let tau_nuts = (c_batch * g_bar_nuts_lockstep) / (b_f * e_nuts);
    let total_chees = warmup_cost_chees + n_req_ess * tau_chees;
    let total_nuts = warmup_cost_nuts + n_req_ess * tau_nuts;
    if total_chees <= total_nuts {
        VnextKernelChoice::CheesHmc
    } else {
        VnextKernelChoice::PooledNuts
    }
}
