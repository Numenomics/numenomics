//! Kernel 1: Persistent multi-step branchless ChEES-HMC (SoA CPU + Vulkan fast path).

use core::f64::consts::PI;

use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::device::GpuError;

use super::buffer::SoaParticleBuffer;
use super::double_float::{ForcePrecisionMode, allow_f32_forces, estimate_f32_roundoff_energy_err};
use super::targets::{GpuSoaTargetSpec, SoaTarget};
#[cfg(feature = "vulkan")]
use super::vulkan_runtime::{
    CheesHmcGpuScratchSlot, get_or_init_vulkan_soa_runtime, require_gpu_buffer,
};
use super::{SOA_PAR_ELEM_THRESHOLD, SOA_PARTICLE_CHUNK};

/// Precision check for `f32` device state & target quantization (`S18`):
/// returns `true` iff `f32` representation of states, target parameters, and step
/// scales retains at least `sqrt(f32::EPSILON)` sub-step and target-scale resolution
/// so leapfrog drifts never quantize away (e.g. `N(10^8, 1)` falls back cleanly to `f64`).
#[allow(clippy::cast_possible_truncation)]
fn f32_ulp_at(x: f64) -> f64 {
    let ax = x.abs();
    if !ax.is_finite() {
        return f64::INFINITY;
    }
    if ax == 0.0 {
        return f64::from(f32::MIN_POSITIVE);
    }
    let f = ax as f32;
    if !f.is_finite() {
        return f64::INFINITY;
    }
    (f64::from(f.next_up()) - f64::from(f)).abs()
}

/// Static (state-independent) check for whether the `f32`-state Vulkan WGSL kernel preserves
/// leapfrog step resolution for `(spec, inv_mass, config)`.
///
/// Crucially, this predicate depends **exclusively** on static target and sampler parameters
/// (never on current particle positions `q`), so `MixedFp32ForcesDoubleFloatMh` never switches
/// transition kernels based on a particle's or ensemble's state.
#[allow(clippy::cast_possible_truncation)]
fn f32_device_quantization_safe(
    spec: &GpuSoaTargetSpec,
    inv_mass: &[f64],
    config: &CheesHmcSoaConfig,
) -> bool {
    let sqrt_eps = f64::from(f32::EPSILON).sqrt();
    let eps = config.step_size;
    let eps32 = eps as f32;
    if !eps.is_finite()
        || eps <= 0.0
        || !eps32.is_finite()
        || eps32 <= 0.0
        || (eps - f64::from(eps32)).abs() > sqrt_eps * eps
    {
        return false;
    }
    let d = inv_mass.len();
    for (j, &inv_mass_j) in inv_mass.iter().enumerate().take(d) {
        let inv_mass_f32 = inv_mass_j as f32;
        if !inv_mass_j.is_finite()
            || inv_mass_j <= 0.0
            || !inv_mass_f32.is_finite()
            || inv_mass_f32 <= 0.0
            || (inv_mass_j - f64::from(inv_mass_f32)).abs() > sqrt_eps * inv_mass_j
        {
            return false;
        }
        let drift_scale = eps * inv_mass_j.sqrt();
        match spec {
            GpuSoaTargetSpec::AnisotropicGaussian { mean, inv_var } => {
                let mean_j = mean[j];
                let inv_var_j = inv_var[j];
                let mean_f32 = mean_j as f32;
                let inv_var_f32 = inv_var_j as f32;
                if !mean_j.is_finite()
                    || !inv_var_j.is_finite()
                    || inv_var_j <= 0.0
                    || !mean_f32.is_finite()
                    || !inv_var_f32.is_finite()
                    || inv_var_f32 <= 0.0
                    || (inv_var_j - f64::from(inv_var_f32)).abs() > sqrt_eps * inv_var_j
                {
                    return false;
                }
                let sigma = (1.0 / inv_var_j).sqrt();
                let tol = sqrt_eps * drift_scale.min(sigma);
                let ref_scale = mean_j.abs() + 4.0 * sigma;
                if !ref_scale.is_finite()
                    || f32_ulp_at(ref_scale) > tol
                    || (mean_j - f64::from(mean_f32)).abs() > tol
                {
                    return false;
                }
            }
            GpuSoaTargetSpec::Rosenbrock { a, b } => {
                let shift_f32 = *a as f32;
                let curv_f32 = *b as f32;
                if !a.is_finite()
                    || !b.is_finite()
                    || *b <= 0.0
                    || !shift_f32.is_finite()
                    || !curv_f32.is_finite()
                    || curv_f32 <= 0.0
                    || (*a - f64::from(shift_f32)).abs() > sqrt_eps * drift_scale
                    || (*b - f64::from(curv_f32)).abs() > sqrt_eps * b.abs().max(1.0)
                {
                    return false;
                }
                let ref_scale = a.abs().max(a * a) + 4.0;
                if !ref_scale.is_finite() || f32_ulp_at(ref_scale) > sqrt_eps * drift_scale {
                    return false;
                }
            }
        }
    }
    true
}

/// Execute [`PERSISTENT_CHEES_HMC_SOA_WGSL`] directly on a real Vulkan `wgpu` device,
/// reusing the cached compute pipeline, bind-group layout, and lock-free [`ScratchSlotPool`]
/// buffers, and reading back `q`, `momentum`, and `accept_counts`.
#[cfg(feature = "vulkan")]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
fn try_run_persistent_chees_hmc_wgpu(
    spec: &GpuSoaTargetSpec,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    inv_mass: &[f64],
    config: &CheesHmcSoaConfig,
) -> Option<Result<CheesHmcSoaResult, GpuError>> {
    if !f32_device_quantization_safe(spec, inv_mass, config) {
        return None;
    }
    let d = q.dim();
    let n = q.n_particles();
    if d == 0 || n == 0 || d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return None;
    }
    let stride = q.stride();
    let n_u32 = u32::try_from(n).ok()?;
    let d_u32 = u32::try_from(d).ok()?;
    let stride_u32 = u32::try_from(stride).ok()?;
    let n_steps_u32 = u32::try_from(config.n_steps).ok()?;
    let n_leapfrog_u32 = u32::try_from(config.n_leapfrog).ok()?;

    let runtime = get_or_init_vulkan_soa_runtime()?;
    // Fail-closed WGSL §15.7 / Jeannerod-Zimmermann (ARITH 2025) guard (#320):
    // refuse the GPU Dekker DF MH acceptance path and fall back to exact host `f64`
    // MH acceptance if this adapter drops `df_*` error terms or fails the live probe.
    if !runtime.dekker_df_probe().is_safe_for_df_mh() {
        return None;
    }
    let limits = runtime.ctx.limits();
    let workgroups = n_u32.div_ceil(64);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return None;
    }

    let q_elems = q.raw_slice().len();
    let p_elems = momentum.raw_slice().len();
    let q_bytes = u64::try_from(q_elems.checked_mul(4)?).ok()?;
    let p_bytes = u64::try_from(p_elems.checked_mul(4)?).ok()?;
    let dim_bytes = u64::try_from(d.checked_mul(4)?).ok()?;
    let accept_elems = n.checked_mul(2)?;
    let accept_bytes = u64::try_from(accept_elems.checked_mul(4)?).ok()?;

    let device = runtime.ctx.device();
    let queue = runtime.ctx.queue();
    let kernel = runtime.chees_hmc();

    let mut slot_guard = kernel
        .scratch_pool
        .acquire_or_overflow(CheesHmcGpuScratchSlot::default);
    if slot_guard
        .ensure_buffers(device, limits, q_bytes, p_bytes, dim_bytes, accept_bytes)
        .is_err()
    {
        return None;
    }

    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);
    let rho = config.momentum_persistence as f32;
    let sqrt_one_minus_rho2 =
        (1.0 - config.momentum_persistence * config.momentum_persistence).sqrt() as f32;

    let slot = &mut *slot_guard;
    let (target_kind, param_a, param_b) = match spec {
        GpuSoaTargetSpec::AnisotropicGaussian { mean, inv_var } => {
            slot.mean_host.clear();
            slot.mean_host.extend(mean.iter().map(|&v| v as f32));
            slot.inv_var_host.clear();
            slot.inv_var_host.extend(inv_var.iter().map(|&v| v as f32));
            (0_u32, 0.0_f32, 0.0_f32)
        }
        GpuSoaTargetSpec::Rosenbrock { a, b } => {
            slot.mean_host.resize(d, 0.0_f32);
            slot.mean_host.fill(0.0_f32);
            slot.inv_var_host.resize(d, 1.0_f32);
            slot.inv_var_host.fill(1.0_f32);
            (1_u32, *a as f32, *b as f32)
        }
    };
    slot.inv_mass_host.clear();
    slot.inv_mass_host
        .extend(inv_mass.iter().map(|&v| v as f32));
    slot.q_host.resize(q_elems, 0.0_f32);
    q.write_f32_soa_into(&mut slot.q_host);
    slot.p_host.resize(p_elems, 0.0_f32);
    momentum.write_f32_soa_into(&mut slot.p_host);
    slot.accept_host.resize(accept_elems, 0_u32);

    // Pack HmcParams (16 x 4 = 64 bytes) matching WGSL struct layout exactly,
    // including both 32-bit words of the 64-bit `step_offset` (`S26`).
    let step_offset_lo = config.step_offset as u32;
    let step_offset_hi = (config.step_offset >> 32) as u32;
    let uniform_words: [u32; 16] = [
        n_u32,
        d_u32,
        stride_u32,
        n_steps_u32,
        n_leapfrog_u32,
        phase_key[0],
        phase_key[1],
        step_offset_lo,
        (config.step_size as f32).to_bits(),
        rho.to_bits(),
        sqrt_one_minus_rho2.to_bits(),
        u32::from(config.halton_jitter),
        target_kind,
        param_a.to_bits(),
        param_b.to_bits(),
        step_offset_hi,
    ];

    let params_buf = match require_gpu_buffer(slot.params_buf.as_ref(), "hmc-params") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_buf = match require_gpu_buffer(slot.q_buf.as_ref(), "hmc-q-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_buf = match require_gpu_buffer(slot.p_buf.as_ref(), "hmc-p-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let mean_buf = match require_gpu_buffer(slot.mean_buf.as_ref(), "hmc-target-mean") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let inv_var_buf = match require_gpu_buffer(slot.inv_var_buf.as_ref(), "hmc-target-inv-var") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let inv_mass_buf = match require_gpu_buffer(slot.inv_mass_buf.as_ref(), "hmc-inv-mass") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let accept_buf = match require_gpu_buffer(slot.accept_buf.as_ref(), "hmc-accept-counts") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_prop_buf = match require_gpu_buffer(slot.q_prop_buf.as_ref(), "hmc-q-prop-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_prop_buf = match require_gpu_buffer(slot.p_prop_buf.as_ref(), "hmc-p-prop-soa") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let q_staging = match require_gpu_buffer(slot.q_staging.as_ref(), "hmc-q-staging") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let p_staging = match require_gpu_buffer(slot.p_staging.as_ref(), "hmc-p-staging") {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let accept_staging =
        match require_gpu_buffer(slot.accept_staging.as_ref(), "hmc-accept-staging") {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };

    queue.write_buffer(
        params_buf,
        0,
        crate::device::vulkan::u32_slice_as_ne_bytes(&uniform_words),
    );
    queue.write_buffer(
        q_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.q_host),
    );
    queue.write_buffer(
        p_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.p_host),
    );
    queue.write_buffer(
        mean_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.mean_host),
    );
    queue.write_buffer(
        inv_var_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.inv_var_host),
    );
    queue.write_buffer(
        inv_mass_buf,
        0,
        crate::device::vulkan::f32_slice_as_ne_bytes(&slot.inv_mass_host),
    );

    let bind_group = slot.bind_group.get_or_insert_with(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hmc-bind-group"),
            layout: &kernel.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mean_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: inv_var_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: inv_mass_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: accept_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: q_prop_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: p_prop_buf.as_entire_binding(),
                },
            ],
        })
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hmc-compute-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hmc-compute-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &*bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(q_buf, 0, q_staging, 0, q_bytes);
    encoder.copy_buffer_to_buffer(p_buf, 0, p_staging, 0, p_bytes);
    encoder.copy_buffer_to_buffer(accept_buf, 0, accept_staging, 0, accept_bytes);
    queue.submit(Some(encoder.finish()));

    if let Err(e) =
        crate::device::vulkan::readback_staging_buffer(device, q_staging, q_bytes, |raw| {
            for (dst, &chunk) in slot.q_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_ne_bytes(chunk);
            }
        })
    {
        return Some(Err(e));
    }
    if let Err(e) =
        crate::device::vulkan::readback_staging_buffer(device, p_staging, p_bytes, |raw| {
            for (dst, &chunk) in slot.p_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_ne_bytes(chunk);
            }
        })
    {
        return Some(Err(e));
    }
    if let Err(e) = crate::device::vulkan::readback_staging_buffer(
        device,
        accept_staging,
        accept_bytes,
        |raw| {
            for (dst, &chunk) in slot.accept_host.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = u32::from_ne_bytes(chunk);
            }
        },
    ) {
        return Some(Err(e));
    }

    for (dst, &src) in q.raw_slice_mut().iter_mut().zip(&slot.q_host) {
        *dst = f64::from(src);
    }
    for (dst, &src) in momentum.raw_slice_mut().iter_mut().zip(&slot.p_host) {
        *dst = f64::from(src);
    }

    let accept_counts: Vec<usize> = slot.accept_host[..n].iter().map(|&c| c as usize).collect();
    let n_divergent: usize = slot.accept_host[n..2 * n].iter().map(|&c| c as usize).sum();
    let total_accepts: usize = accept_counts.iter().sum();
    let denom = (n * config.n_steps).max(1) as f64;
    let mut total_grad_evals = 0_usize;
    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            #[allow(clippy::cast_sign_loss)]
            let l = ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog);
            l
        } else {
            config.n_leapfrog
        };
        total_grad_evals += n * (l_steps + 1);
    }

    Some(Ok(CheesHmcSoaResult {
        accept_rate: (total_accepts as f64) / denom,
        accept_counts,
        n_divergent,
        used_f32_forces: true,
        executed_on_device: true,
        predicted_f32_roundoff_err: f64::NAN,
        final_means: q.coord_means(),
        final_vars: q.coord_vars(),
        total_grad_evals,
    }))
}

// ============================================================================
// 6. Kernel 1: Persistent Multi-Step Branchless ChEES-HMC (SoA)
// ============================================================================

/// Configuration for [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheesHmcSoaConfig {
    /// Number of persistent outer HMC transitions (zero per-step host readback).
    pub n_steps: usize,
    /// Maximum leapfrog substeps `L` per transition.
    pub n_leapfrog: usize,
    /// Leapfrog step size `epsilon > 0`.
    pub step_size: f64,
    /// Partial momentum refreshment persistence `rho in [0, 1)`.
    pub momentum_persistence: f64,
    /// Enable ChEES Halton-sequence trajectory jittering (`L_t in [1, n_leapfrog]`).
    pub halton_jitter: bool,
    /// Optional diagonal inverse mass matrix (`len == dim`; empty defaults to all `1.0`).
    pub inv_mass_diag: Vec<f64>,
    /// Inner force precision policy (strictly gated by [`allow_f32_forces`]).
    pub force_precision: ForcePrecisionMode,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Starting step offset for deterministic counter-based RNG substreams.
    pub step_offset: u64,
}

impl Default for CheesHmcSoaConfig {
    fn default() -> Self {
        Self {
            n_steps: 64,
            n_leapfrog: 8,
            step_size: 0.12,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 42,
            step_offset: 0,
        }
    }
}

/// Symmetric Hamiltonian energy error threshold (`|Delta H| > threshold`) above which a
/// ChEES-HMC transition is classified as a divergence and rejected (preserving detailed
/// balance; matching Stan / Numenomics `MAX_ENERGY_ERROR`).
pub(super) const CHEES_DIVERGENCE_ENERGY_THRESHOLD: f64 = 1000.0;

/// Returns `true` when a ChEES-HMC transition must be rejected as divergent: either the
/// energy change, proposed log-density, or proposed kinetic energy is non-finite, or
/// `|Delta H| > CHEES_DIVERGENCE_ENERGY_THRESHOLD`.
///
/// The symmetric `|Delta H|` guard (rather than one-sided `Delta H > 1000.0`) is required
/// for exact detailed balance: accepting `Delta H < -1000.0` while rejecting its
/// time-reversed transition (`Delta H_rev = -Delta H > 1000.0`) violates reversibility.
#[inline]
pub(super) fn is_chees_transition_divergent(log_alpha: f64, lp_prop: f64, kin_prop: f64) -> bool {
    let delta_h = -log_alpha;
    !delta_h.is_finite()
        || !lp_prop.is_finite()
        || !kin_prop.is_finite()
        || delta_h.abs() > CHEES_DIVERGENCE_ENERGY_THRESHOLD
}

/// Exact 23-bit midpoint open-interval uniform map matching WGSL `u32_to_open_uniform`:
/// `u = ((w >> 9) + 0.5) * 2^-23 = (2 * (w / 512) + 1) * 2^-24`, strictly inside `(0, 1)`.
///
/// Backed by the Anneal-verified kernel `numenomics_kernels::soa_index::midpoint_uniform23_numerator`
/// and Lean 4 proof `NumenomicsPPL.midpointUniform23_eq_dyadic24` / `midpointUniform23_lt_one`.
#[inline]
#[must_use]
pub fn u32_to_open_uniform_f32(w: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let num = numenomics_kernels::soa_index::midpoint_uniform23_numerator(w) as f32;
    num * 5.960_464_5e-8_f32
}

/// Output summary from [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheesHmcSoaResult {
    /// Overall Metropolis–Hastings acceptance rate across all particles and steps.
    pub accept_rate: f64,
    /// Per-particle acceptance counts (`len == n_particles`).
    pub accept_counts: Vec<usize>,
    /// Number of divergent transitions (non-finite proposed energy/kinetic energy or
    /// `|Delta H| > 1000.0`) across all particles and steps.
    pub n_divergent: usize,
    /// Whether mixed `f32` inner forces + Dekker [`DoubleFloat`] MH verification was active.
    pub used_f32_forces: bool,
    /// Whether the kernel executed on a real Vulkan `wgpu` device (vs. CPU SoA host fallback).
    pub executed_on_device: bool,
    /// Predicted `f32` roundoff energy error evaluated by the §4 gate (`f64::NAN` when the
    /// pre-GPU CPU gradient pass is skipped on the direct Vulkan device fast path so callers
    /// never mistake an unevaluated diagnostic for zero error and [`allow_f32_forces`] fails closed).
    pub predicted_f32_roundoff_err: f64,
    /// Final per-coordinate ensemble means across all particles.
    pub final_means: Vec<f64>,
    /// Final per-coordinate ensemble variances across all particles.
    pub final_vars: Vec<f64>,
    /// Total leapfrog force evaluations executed (`n_particles * sum_t L_t`).
    pub total_grad_evals: usize,
}

/// Van der Corput base-2 Halton sequence in `(0, 1]` for ChEES trajectory jittering.
#[inline]
#[must_use]
fn halton_base2(mut index: u64) -> f64 {
    let mut f = 0.5;
    let mut r = 0.0;
    while index > 0 {
        if (index & 1) == 1 {
            r += f;
        }
        index >>= 1;
        f *= 0.5;
    }
    r
}

/// Reserved Philox counter lane (`0xFFFF_FFFF`) for Metropolis–Hastings accept/reject draws
/// under the same `phase_key` as momentum refreshment (which uses lanes `0..dim.div_ceil(2)`).
///
/// Because `Philox-4x32-10` is a 128-bit bijection for any fixed key, keeping momentum lanes
/// strictly below `MH_ACCEPT_COUNTER_LANE` gives a literal, collision-free guarantee matching
/// [`PERSISTENT_CHEES_HMC_SOA_WGSL`] with zero key-hash truncation assumptions.
pub const MH_ACCEPT_COUNTER_LANE: u32 = u32::MAX;

/// Draw an exact 52-bit open uniform `f64` in `[2^-53, 1.0 - 2^-53]` from the reserved
/// [`MH_ACCEPT_COUNTER_LANE`] under the fixed `phase_key` via [`Substream::from_phase_key_at_lane`].
#[inline]
fn draw_mh_accept_uniform_f64(phase_key: [u32; 2], pid: u32, step_id: u64) -> f64 {
    let mut rng =
        Substream::from_phase_key_at_lane(phase_key, pid, step_id, MH_ACCEPT_COUNTER_LANE);
    rng.uniform_f64()
}

/// Draw a standard normal pair `(z0, z1)` via Box–Muller from a [`Substream`].
#[inline]
pub(super) fn next_normal_pair(rng: &mut Substream) -> (f64, f64) {
    let u1 = rng.uniform_f64();
    let u2 = rng.uniform_f64();
    let rad = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * PI * u2;
    (rad * theta.cos(), rad * theta.sin())
}

/// Compute per-particle kinetic energy `K(p) = sum_{coord=0..d} 0.5 * inv_mass[coord] * p[coord, idx]^2`
/// in exact `coord = 0..d` left-fold order (parallelized across contiguous particle chunks).
fn compute_kinetic_chees_soa(buf: &SoaParticleBuffer, inv_mass: &[f64], out: &mut [f64]) {
    let n = buf.n_particles();
    let d = buf.dim();
    if d * n < SOA_PAR_ELEM_THRESHOLD {
        out[..n].fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = buf.coord_slice(coord);
            for p in 0..n {
                out[p] += 0.5 * im * ps[p] * ps[p];
            }
        }
        return;
    }
    let stride = buf.stride();
    let raw = buf.raw_slice();
    out[..n]
        .par_chunks_mut(SOA_PARTICLE_CHUNK)
        .enumerate()
        .for_each(|(chunk_idx, k_chunk)| {
            let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
            let len = k_chunk.len();
            k_chunk.fill(0.0);
            for (coord, &im) in inv_mass.iter().enumerate() {
                let half_im = 0.5 * im;
                let ps = &raw[coord * stride + p0..coord * stride + p0 + len];
                for i in 0..len {
                    k_chunk[i] += half_im * ps[i] * ps[i];
                }
            }
        });
}

/// Evaluates the §4 roundoff and quantization gate once on a warmup/pilot ensemble and returns
/// a **frozen** production [`ForcePrecisionMode`] (`Fp64` or `MixedFp32ForcesDoubleFloatMh`).
///
/// Freezing the precision choice before production preserves exact detailed balance across
/// multi-step batches and allows safe dispatch to the WGSL device path when representable.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes, step size, or inverse mass vector.
#[allow(clippy::cast_precision_loss)]
pub fn select_force_precision_from_pilot<T: SoaTarget>(
    target: &T,
    pilot_q: &SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    integrator_err_budget: f64,
) -> Result<ForcePrecisionMode, GpuError> {
    let d = target.dim();
    let n = pilot_q.n_particles();
    if pilot_q.dim() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: pilot_q.dim(),
        });
    }
    if !(config.step_size.is_finite() && config.step_size > 0.0) {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if config.n_leapfrog == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "n_leapfrog must be >= 1".to_owned(),
        ));
    }
    if d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return Err(GpuError::InvalidLaunchShape(
            "dimension exceeds disjoint Philox counter-lane budget".to_owned(),
        ));
    }
    let inv_mass = validate_inv_mass_diag(&config.inv_mass_diag, d)?;
    if n == 0 || d == 0 {
        return Ok(ForcePrecisionMode::Fp64);
    }
    let mut lp_cur = vec![0.0; n];
    let mut grad_cur = SoaParticleBuffer::new(d, n, pilot_q.warp_align())?;
    target.eval_soa(pilot_q, &mut lp_cur, &mut grad_cur);
    let grad_sq_sum: f64 = (0..d)
        .map(|c| grad_cur.coord_slice(c).iter().map(|&g| g * g).sum::<f64>())
        .sum();
    let grad_rms = (grad_sq_sum / ((d * n) as f64)).sqrt().max(1e-12);
    let pred_roundoff_err =
        estimate_f32_roundoff_energy_err(d, config.n_leapfrog, config.step_size, grad_rms);
    let gpu_spec = target.gpu_target_spec();
    let quant_safe = gpu_spec
        .as_ref()
        .is_none_or(|s| f32_device_quantization_safe(s, &inv_mass, config));
    let forces_fit_f32 = (0..d).all(|c| {
        grad_cur.coord_slice(c).iter().all(|&g| {
            if g.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                let g32 = g as f32;
                g32.is_finite() && (g == 0.0 || g32 != 0.0)
            } else {
                true
            }
        })
    });
    if quant_safe && forces_fit_f32 && allow_f32_forces(pred_roundoff_err, integrator_err_budget) {
        Ok(ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh)
    } else {
        Ok(ForcePrecisionMode::Fp64)
    }
}

/// Validate `inv_mass_diag` (empty defaults to `vec![1.0; d]`): every entry must be finite,
/// strictly positive, and have a finite reciprocal and square-root mass.
fn validate_inv_mass_diag(inv_mass_diag: &[f64], d: usize) -> Result<Vec<f64>, GpuError> {
    if inv_mass_diag.is_empty() {
        return Ok(vec![1.0; d]);
    }
    if inv_mass_diag.len() != d {
        return Err(GpuError::ShapeMismatch {
            expected: d,
            actual: inv_mass_diag.len(),
        });
    }
    for (coord, &im) in inv_mass_diag.iter().enumerate() {
        if !im.is_finite() || im <= 0.0 || !(1.0 / im).is_finite() || !(1.0 / im).sqrt().is_finite()
        {
            return Err(GpuError::InvalidLaunchShape(format!(
                "inv_mass_diag[{coord}] must be finite, strictly positive, and have finite sqrt(1/im); got {im}"
            )));
        }
    }
    Ok(inv_mass_diag.to_vec())
}

/// Strictly particle-local, position-only deterministic force kick for [`ForcePrecisionMode::Auto`].
///
/// For each particle `p` independently, inspects only `grad_buf[*, p]` at the current knot `q_p`
/// and rounds particle `p`'s kick to `f32 as f64` iff particle `p`'s own gradient fits finite
/// non-subnormal `f32` and passes [`allow_f32_forces`]. Because the resulting force map
/// `F_auto(q_p)` depends exclusively on `q_p` (independent of initial state, momentum, step count,
/// or other particles), velocity-Verlet remains exactly volume-preserving and time-reversible
/// (`NumenomicsPPL.leapfrogRollout_reversible` / `leapfrogRollout_measurePreserving`).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn kick_auto_local_forces(
    step_mult: f64,
    n_leapfrog: usize,
    eps: f64,
    integrator_err_budget: f64,
    grad_buf: &SoaParticleBuffer,
    p_buf: &mut SoaParticleBuffer,
    any_f32_used: &mut bool,
) {
    let d = grad_buf.dim();
    let n = grad_buf.n_particles();
    let inv_d = 1.0 / (d.max(1) as f64);
    for p in 0..n {
        let mut sq_sum = 0.0_f64;
        let mut fits_f32 = true;
        for coord in 0..d {
            let g = grad_buf.coord_slice(coord)[p];
            if g.is_finite() {
                sq_sum += g * g;
                let g32 = g as f32;
                if !g32.is_finite() || (g != 0.0 && g32 == 0.0) {
                    fits_f32 = false;
                }
            } else {
                fits_f32 = false;
            }
        }
        let g_rms = (sq_sum * inv_d).sqrt().max(1e-12);
        let pred_err = estimate_f32_roundoff_energy_err(d, n_leapfrog, eps, g_rms);
        let use_f32_p = fits_f32 && allow_f32_forces(pred_err, integrator_err_budget);
        if use_f32_p {
            *any_f32_used = true;
            for coord in 0..d {
                let g32 = grad_buf.coord_slice(coord)[p] as f32;
                p_buf.coord_slice_mut(coord)[p] += step_mult * f64::from(g32);
            }
        } else {
            for coord in 0..d {
                let g64 = grad_buf.coord_slice(coord)[p];
                p_buf.coord_slice_mut(coord)[p] += step_mult * g64;
            }
        }
    }
}

/// Execute persistent multi-step branchless ChEES-HMC in coalesced SoA layout.
///
/// Updates `q` and `momentum` in place across all `config.n_steps` transitions without
/// per-step host readbacks, using deterministic counter-based `Philox-4x32-10` substreams
/// per `(particle, step)` (1-thread vs N-thread bit-identical).
///
/// When `MixedFp32ForcesDoubleFloatMh` is selected (or admitted by [`allow_f32_forces`]
/// under [`ForcePrecisionMode::Auto`]), inner leapfrog forces are evaluated in `f32` SoA
/// while position/momentum integration stays symplectic & time-reversible and Hamiltonian
/// Metropolis–Hastings acceptance uses Dekker [`DoubleFloat`] energy differences — preserving
/// the exact target stationary distribution with zero bias.
///
/// # Errors
/// Returns [`GpuError`] on invalid shapes, step size, or momentum persistence.
pub fn run_persistent_chees_hmc_soa<T: SoaTarget>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
) -> Result<CheesHmcSoaResult, GpuError> {
    run_persistent_chees_hmc_soa_with_snapshots(target, q, momentum, config, true, None)
}

/// Run persistent pure-`f64` ChEES-HMC on a single contiguous particle chunk `p_start..p_start+chunk_n`
/// completely inside L1/L2 cache with zero synchronization barriers across all `config.n_steps`.
///
/// When `record_steps` is `true`, captures each step's post-MH particle coordinates in
/// `snapshots` (flat `[n_steps][dim][chunk_n]`) and per-step acceptance counts in `step_accepts`
/// for Waste-Free Tempered SMC without per-step allocations or barriers.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
fn run_chees_hmc_fp64_chunk_serial<T: SoaTarget>(
    target: &T,
    q_parent: &SoaParticleBuffer,
    mom_parent: &SoaParticleBuffer,
    lp_init: &[f64],
    grad_init: &SoaParticleBuffer,
    p_start: usize,
    chunk_n: usize,
    inv_mass: &[f64],
    sqrt_mass: &[f64],
    config: &CheesHmcSoaConfig,
    phase_key: [u32; 2],
    record_steps: bool,
) -> (
    SoaParticleBuffer,
    SoaParticleBuffer,
    Vec<usize>,
    usize,
    usize,
    Vec<f64>,
    Vec<usize>,
) {
    let d = target.dim();
    let align = q_parent.warp_align();
    let mut q = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut momentum = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut grad_cur = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut grad_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut q_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");
    let mut p_prop = SoaParticleBuffer::new(d, chunk_n, align).expect("valid chunk SoA");

    for coord in 0..d {
        q.coord_slice_mut(coord)
            .copy_from_slice(&q_parent.coord_slice(coord)[p_start..p_start + chunk_n]);
        momentum
            .coord_slice_mut(coord)
            .copy_from_slice(&mom_parent.coord_slice(coord)[p_start..p_start + chunk_n]);
        grad_cur
            .coord_slice_mut(coord)
            .copy_from_slice(&grad_init.coord_slice(coord)[p_start..p_start + chunk_n]);
    }
    let mut lp_cur = lp_init[p_start..p_start + chunk_n].to_vec();
    let mut lp_prop = vec![0.0_f64; chunk_n];
    let mut kin_cur = vec![0.0_f64; chunk_n];
    let mut kin_prop = vec![0.0_f64; chunk_n];
    let mut accept_counts = vec![0_usize; chunk_n];
    let mut accepted_mask = vec![false; chunk_n];
    // Odd padded stride prevents power-of-2 L1 cache-set aliasing during transpose.
    let noise_d_stride = d | 1;
    let mut noise_buf = vec![0.0_f64; chunk_n * noise_d_stride];

    let mut snapshots = if record_steps {
        vec![0.0_f64; config.n_steps * d * chunk_n]
    } else {
        Vec::new()
    };
    let mut step_accepts_vec = if record_steps {
        vec![0_usize; config.n_steps]
    } else {
        Vec::new()
    };

    let rho = config.momentum_persistence;
    let noise_scale = (1.0 - rho * rho).sqrt();
    let eps = config.step_size;
    let half_eps = 0.5 * eps;
    let mut total_grad_evals = 0_usize;
    let mut n_divergent = 0_usize;

    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog)
        } else {
            config.n_leapfrog
        };

        // 1. Per-particle deterministic Philox noise (using GLOBAL particle index `p_start + p`).
        for p in 0..chunk_n {
            let mut rng = Substream::from_phase_key(phase_key, (p_start + p) as u32, step_id);
            let row = &mut noise_buf[p * noise_d_stride..p * noise_d_stride + d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                row[j] = z0;
                if j + 1 < d {
                    row[j + 1] = z1;
                }
                j += 2;
            }
        }

        // Refresh momentum + compute K(p_0) + copy q/p into proposal + initial half-kick.
        kin_cur.fill(0.0);
        for coord in 0..d {
            let sm = sqrt_mass[coord];
            let im = inv_mass[coord];
            let qs = q.coord_slice(coord);
            let qp = q_prop.coord_slice_mut(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice_mut(coord);
            let gs = grad_cur.coord_slice(coord);
            for p in 0..chunk_n {
                let p_new = rho * ps[p] + noise_scale * sm * noise_buf[p * noise_d_stride + coord];
                ps[p] = p_new;
                kin_cur[p] += 0.5 * im * p_new * p_new;
                qp[p] = qs[p];
                pp[p] = p_new + half_eps * gs[p];
            }
        }

        // 2. Branchless symplectic leapfrog rollout (`l_steps` substeps).
        for lf in 0..l_steps {
            for (coord, &im) in inv_mass.iter().enumerate() {
                let qs = q_prop.coord_slice_mut(coord);
                let ps = p_prop.coord_slice(coord);
                for p in 0..chunk_n {
                    qs[p] += eps * im * ps[p];
                }
            }
            target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
            let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
            for coord in 0..d {
                let gs = grad_prop.coord_slice(coord);
                let ps = p_prop.coord_slice_mut(coord);
                for p in 0..chunk_n {
                    ps[p] += step_mult * gs[p];
                }
            }
        }
        total_grad_evals += chunk_n * l_steps;

        // Compute proposed kinetic energy K(p_1).
        kin_prop.fill(0.0);
        for (coord, &im) in inv_mass.iter().enumerate() {
            let ps = p_prop.coord_slice(coord);
            for p in 0..chunk_n {
                kin_prop[p] += 0.5 * im * ps[p] * ps[p];
            }
        }

        // 3. Exact f64 Metropolis–Hastings accept/reject using reserved disjoint counter lane
        //    `MH_ACCEPT_COUNTER_LANE` under `phase_key` (literal bijection separation).
        let mut step_acc = 0_usize;
        for p in 0..chunk_n {
            let u = draw_mh_accept_uniform_f64(phase_key, (p_start + p) as u32, step_id);
            let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
            let is_div = is_chees_transition_divergent(log_alpha, lp_prop[p], kin_prop[p]);
            if is_div {
                n_divergent += 1;
            }
            let accept = !is_div && u.ln() < log_alpha;
            accepted_mask[p] = accept;
            if accept {
                accept_counts[p] += 1;
                lp_cur[p] = lp_prop[p];
                step_acc += 1;
            }
        }

        for coord in 0..d {
            let qs = q.coord_slice_mut(coord);
            let qp = q_prop.coord_slice(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice(coord);
            let gc = grad_cur.coord_slice_mut(coord);
            let gp = grad_prop.coord_slice(coord);
            for p in 0..chunk_n {
                if accepted_mask[p] {
                    qs[p] = qp[p];
                    ps[p] = pp[p];
                    gc[p] = gp[p];
                } else {
                    ps[p] = -ps[p];
                }
            }
        }

        if record_steps {
            step_accepts_vec[step] = step_acc;
            let step_base = step * d * chunk_n;
            for coord in 0..d {
                snapshots[step_base + coord * chunk_n..step_base + (coord + 1) * chunk_n]
                    .copy_from_slice(q.coord_slice(coord));
            }
        }
    }

    (
        q,
        momentum,
        accept_counts,
        n_divergent,
        total_grad_evals,
        snapshots,
        step_accepts_vec,
    )
}

/// Internal ChEES-HMC driver supporting single-fork particle-chunk parallelism across all
/// `config.n_steps` and an optional Waste-Free SMC multi-step snapshot capture.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
pub(super) fn run_persistent_chees_hmc_soa_with_snapshots<T: SoaTarget>(
    target: &T,
    q: &mut SoaParticleBuffer,
    momentum: &mut SoaParticleBuffer,
    config: &CheesHmcSoaConfig,
    allow_device_path: bool,
    mut step_sink: Option<(&mut SoaParticleBuffer, usize, &mut f64, &mut usize)>,
) -> Result<CheesHmcSoaResult, GpuError> {
    #[cfg(not(feature = "vulkan"))]
    let _ = allow_device_path;

    let d = target.dim();
    let n = q.n_particles();
    if q.dim() != d || momentum.dim() != d || momentum.n_particles() != n {
        return Err(GpuError::ShapeMismatch {
            expected: d * n,
            actual: momentum.dim() * momentum.n_particles(),
        });
    }
    if config.step_size <= 0.0 || !config.step_size.is_finite() {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&config.momentum_persistence) {
        return Err(GpuError::InvalidLaunchShape(
            "momentum_persistence must be in [0, 1)".to_owned(),
        ));
    }
    if config.n_leapfrog == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "n_leapfrog must be >= 1".to_owned(),
        ));
    }
    if d.div_ceil(2) >= MH_ACCEPT_COUNTER_LANE as usize {
        return Err(GpuError::InvalidLaunchShape(
            "dimension exceeds disjoint Philox counter-lane budget".to_owned(),
        ));
    }

    let inv_mass = validate_inv_mass_diag(&config.inv_mass_diag, d)?;

    #[cfg(feature = "vulkan")]
    if allow_device_path
        && matches!(
            config.force_precision,
            ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh
        )
        && let Some(spec) = target.gpu_target_spec()
        && f32_device_quantization_safe(&spec, &inv_mass, config)
        && let Some(device_res) =
            try_run_persistent_chees_hmc_wgpu(&spec, q, momentum, &inv_mass, config)
    {
        return device_res;
    }

    let sqrt_mass: Vec<f64> = inv_mass.iter().map(|&im| (1.0 / im).sqrt()).collect();

    let align = q.warp_align();
    let stride = q.stride();
    let mut lp_cur = vec![0.0; n];
    let mut grad_cur = SoaParticleBuffer::new(d, n, align)?;
    target.eval_soa(q, &mut lp_cur, &mut grad_cur);

    // Diagnostic-only initial RMS gradient summary (never used to switch Auto dynamics).
    let grad_sq_sum: f64 = (0..d)
        .map(|c| grad_cur.coord_slice(c).iter().map(|&g| g * g).sum::<f64>())
        .sum();
    let grad_rms = (grad_sq_sum / ((d * n) as f64)).sqrt().max(1e-12);
    let pred_roundoff_err =
        estimate_f32_roundoff_energy_err(d, config.n_leapfrog, config.step_size, grad_rms);

    let phase_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Production);

    // Fast path for pure-`f64` persistent ChEES-HMC: partition `n` particles into L1/L2-sized
    // chunks and execute ALL `config.n_steps` inside ONE single Rayon fork-join (zero per-step
    // and zero per-leapfrog thread barriers, 100% bit-exact via global particle indices).
    let total_work = n
        .saturating_mul(d)
        .saturating_mul(config.n_steps)
        .saturating_mul(config.n_leapfrog);
    if !cfg!(miri)
        && matches!(config.force_precision, ForcePrecisionMode::Fp64)
        && config.n_steps > 0
        && n >= 64
        && total_work >= 131_072
    {
        let max_chunks = rayon::current_num_threads().max(1);
        let chunk_n = n.div_ceil(max_chunks).clamp(16, 128);
        let chunk_ranges: Vec<(usize, usize)> = (0..n)
            .step_by(chunk_n)
            .map(|p0| (p0, (n - p0).min(chunk_n)))
            .collect();
        let record_steps = step_sink.is_some();
        let q_ref: &SoaParticleBuffer = q;
        let mom_ref: &SoaParticleBuffer = momentum;
        let lp_ref: &[f64] = &lp_cur;
        let grad_ref: &SoaParticleBuffer = &grad_cur;

        let chunk_results: Vec<_> = chunk_ranges
            .par_iter()
            .map(|&(p0, len)| {
                run_chees_hmc_fp64_chunk_serial(
                    target,
                    q_ref,
                    mom_ref,
                    lp_ref,
                    grad_ref,
                    p0,
                    len,
                    &inv_mass,
                    &sqrt_mass,
                    config,
                    phase_key,
                    record_steps,
                )
            })
            .collect();

        let mut accept_counts = vec![0_usize; n];
        let mut n_divergent = 0_usize;
        let mut total_grad_evals = 0_usize;
        let mut per_step_accepts = if record_steps {
            vec![0_usize; config.n_steps]
        } else {
            Vec::new()
        };

        for ((p0, len), (q_ch, p_ch, acc_ch, div_ch, evals_ch, snaps_ch, step_acc_ch)) in
            chunk_ranges.into_iter().zip(chunk_results)
        {
            for coord in 0..d {
                q.coord_slice_mut(coord)[p0..p0 + len].copy_from_slice(q_ch.coord_slice(coord));
                momentum.coord_slice_mut(coord)[p0..p0 + len]
                    .copy_from_slice(p_ch.coord_slice(coord));
            }
            accept_counts[p0..p0 + len].copy_from_slice(&acc_ch);
            n_divergent += div_ch;
            total_grad_evals += evals_ch;
            if let Some((ref mut dst_buf, base_stride, _, _)) = step_sink {
                for step in 0..config.n_steps {
                    per_step_accepts[step] += step_acc_ch[step];
                    let step_offset = (step + 1) * base_stride + p0;
                    let src_step_base = step * d * len;
                    for coord in 0..d {
                        dst_buf.coord_slice_mut(coord)[step_offset..step_offset + len]
                            .copy_from_slice(
                                &snaps_ch[src_step_base + coord * len
                                    ..src_step_base + (coord + 1) * len],
                            );
                    }
                }
            }
        }

        if let Some((_, _, accept_sum, accept_stages)) = step_sink {
            let n_f = n as f64;
            for acc in per_step_accepts {
                *accept_sum += (acc as f64) / n_f;
                *accept_stages += 1;
            }
        }

        let total_accepts: usize = accept_counts.iter().sum();
        let denom = (n * config.n_steps).max(1) as f64;
        return Ok(CheesHmcSoaResult {
            accept_rate: (total_accepts as f64) / denom,
            accept_counts,
            n_divergent,
            used_f32_forces: false,
            executed_on_device: false,
            predicted_f32_roundoff_err: pred_roundoff_err,
            final_means: q.coord_means(),
            final_vars: q.coord_vars(),
            total_grad_evals,
        });
    }

    // Serial/small, mixed-f32-force, or particle-local Auto path (zero per-step heap allocations).
    let mut lp_prop = vec![0.0; n];
    let mut grad_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut q_prop = SoaParticleBuffer::new(d, n, align)?;
    let mut p_prop = SoaParticleBuffer::new(d, n, align)?;
    let is_mixed_f32 = matches!(
        config.force_precision,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh
    );
    let mut grad_f32_buf = if is_mixed_f32 {
        vec![0.0_f32; q.backing_len()]
    } else {
        Vec::new()
    };
    let mut used_f32_forces = is_mixed_f32;

    let rho = config.momentum_persistence;
    let noise_scale = (1.0 - rho * rho).sqrt();
    let eps = config.step_size;
    let half_eps = 0.5 * eps;

    let noise_d_stride = d | 1;
    let mut noise_buf = if config.n_steps > 0 {
        vec![0.0_f64; n * noise_d_stride]
    } else {
        Vec::new()
    };
    let mut accepted_mask = vec![false; n];
    let mut accept_counts = vec![0_usize; n];
    let mut n_divergent = 0_usize;
    let mut total_grad_evals = 0_usize;
    let mut kin_cur = vec![0.0; n];
    let mut kin_prop = vec![0.0; n];

    for step in 0..config.n_steps {
        let step_id = config.step_offset + (step as u64);
        let l_steps = if config.halton_jitter && config.n_leapfrog > 1 {
            let h = halton_base2(step_id + 1);
            ((h * (config.n_leapfrog as f64)).ceil() as usize).clamp(1, config.n_leapfrog)
        } else {
            config.n_leapfrog
        };

        // 1. Partial momentum refreshment (hoisted flat buffer, deterministic Philox).
        for p in 0..n {
            let mut rng = Substream::from_phase_key(phase_key, p as u32, step_id);
            let z_slice = &mut noise_buf[p * noise_d_stride..p * noise_d_stride + d];
            let mut j = 0;
            while j < d {
                let (z0, z1) = next_normal_pair(&mut rng);
                z_slice[j] = z0;
                if j + 1 < d {
                    z_slice[j + 1] = z1;
                }
                j += 2;
            }
        }

        kin_cur.fill(0.0);
        for coord in 0..d {
            let sm = sqrt_mass[coord];
            let im = inv_mass[coord];
            let ps = momentum.coord_slice_mut(coord);
            for p in 0..n {
                let p_new = rho * ps[p] + noise_scale * sm * noise_buf[p * noise_d_stride + coord];
                ps[p] = p_new;
                kin_cur[p] += 0.5 * im * p_new * p_new;
            }
        }

        q_prop.raw_slice_mut().copy_from_slice(q.raw_slice());
        p_prop.raw_slice_mut().copy_from_slice(momentum.raw_slice());

        // 2. Branchless symplectic leapfrog rollout (`l_steps` substeps).
        match config.force_precision {
            ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh => {
                let kick_symmetric_f32 =
                    |step_mult: f64,
                     q_buf: &SoaParticleBuffer,
                     p_buf: &mut SoaParticleBuffer,
                     g32_buf: &mut [f32],
                     lp_tmp: &mut [f64],
                     g64_tmp: &mut SoaParticleBuffer,
                     evals: &mut usize| {
                        target.eval_grad_f32_soa(q_buf, g32_buf);
                        *evals += n;
                        let has_overflow = (0..d).any(|c| {
                            g32_buf[c * stride..c * stride + n]
                                .iter()
                                .any(|g| !g.is_finite())
                        });
                        if has_overflow {
                            target.eval_soa(q_buf, lp_tmp, g64_tmp);
                            *evals += n;
                            for coord in 0..d {
                                let g32 = &g32_buf[coord * stride..coord * stride + n];
                                let g64 = g64_tmp.coord_slice(coord);
                                let ps = p_buf.coord_slice_mut(coord);
                                for p in 0..n {
                                    let force = if g32[p].is_finite() {
                                        f64::from(g32[p])
                                    } else {
                                        g64[p]
                                    };
                                    ps[p] += step_mult * force;
                                }
                            }
                        } else {
                            for coord in 0..d {
                                let g32 = &g32_buf[coord * stride..coord * stride + n];
                                let ps = p_buf.coord_slice_mut(coord);
                                for p in 0..n {
                                    ps[p] += step_mult * f64::from(g32[p]);
                                }
                            }
                        }
                    };
                kick_symmetric_f32(
                    half_eps,
                    &q_prop,
                    &mut p_prop,
                    &mut grad_f32_buf,
                    &mut lp_prop,
                    &mut grad_prop,
                    &mut total_grad_evals,
                );
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    kick_symmetric_f32(
                        step_mult,
                        &q_prop,
                        &mut p_prop,
                        &mut grad_f32_buf,
                        &mut lp_prop,
                        &mut grad_prop,
                        &mut total_grad_evals,
                    );
                }
                target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                total_grad_evals += n;
            }
            ForcePrecisionMode::Auto {
                integrator_err_budget,
            } => {
                kick_auto_local_forces(
                    half_eps,
                    config.n_leapfrog,
                    eps,
                    integrator_err_budget,
                    &grad_cur,
                    &mut p_prop,
                    &mut used_f32_forces,
                );
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    kick_auto_local_forces(
                        step_mult,
                        config.n_leapfrog,
                        eps,
                        integrator_err_budget,
                        &grad_prop,
                        &mut p_prop,
                        &mut used_f32_forces,
                    );
                }
                total_grad_evals += n * l_steps;
            }
            ForcePrecisionMode::Fp64 => {
                for coord in 0..d {
                    let gs = grad_cur.coord_slice(coord);
                    let ps = p_prop.coord_slice_mut(coord);
                    for p in 0..n {
                        ps[p] += half_eps * gs[p];
                    }
                }
                for lf in 0..l_steps {
                    for (coord, &im) in inv_mass.iter().enumerate() {
                        let qs = q_prop.coord_slice_mut(coord);
                        let ps = p_prop.coord_slice(coord);
                        for p in 0..n {
                            qs[p] += eps * im * ps[p];
                        }
                    }
                    target.eval_soa(&q_prop, &mut lp_prop, &mut grad_prop);
                    let step_mult = if lf + 1 == l_steps { half_eps } else { eps };
                    for coord in 0..d {
                        let gs = grad_prop.coord_slice(coord);
                        let ps = p_prop.coord_slice_mut(coord);
                        for p in 0..n {
                            ps[p] += step_mult * gs[p];
                        }
                    }
                }
                total_grad_evals += n * l_steps;
            }
        }

        compute_kinetic_chees_soa(&p_prop, &inv_mass, &mut kin_prop);

        // 3. Exact Metropolis–Hastings accept/reject in native `f64` using reserved disjoint
        //    counter lane `MH_ACCEPT_COUNTER_LANE` under `phase_key`.
        let mut step_accepts = 0_usize;
        for p in 0..n {
            let u = draw_mh_accept_uniform_f64(phase_key, p as u32, step_id);
            let log_alpha = (-lp_cur[p] + kin_cur[p]) - (-lp_prop[p] + kin_prop[p]);
            let is_div = is_chees_transition_divergent(log_alpha, lp_prop[p], kin_prop[p]);
            if is_div {
                n_divergent += 1;
            }
            let accept = !is_div && u.ln() < log_alpha;
            accepted_mask[p] = accept;
            if accept {
                accept_counts[p] += 1;
                lp_cur[p] = lp_prop[p];
                step_accepts += 1;
            }
        }

        for coord in 0..d {
            let qs = q.coord_slice_mut(coord);
            let qp = q_prop.coord_slice(coord);
            let ps = momentum.coord_slice_mut(coord);
            let pp = p_prop.coord_slice(coord);
            let gc = grad_cur.coord_slice_mut(coord);
            let gp = grad_prop.coord_slice(coord);
            for p in 0..n {
                if accepted_mask[p] {
                    qs[p] = qp[p];
                    ps[p] = pp[p];
                    gc[p] = gp[p];
                } else {
                    ps[p] = -ps[p];
                }
            }
        }

        if let Some((ref mut dst_buf, base_stride, ref mut accept_sum, ref mut accept_stages)) =
            step_sink
        {
            **accept_sum += (step_accepts as f64) / (n as f64);
            **accept_stages += 1;
            let offset = (step + 1) * base_stride;
            for coord in 0..d {
                let dst = dst_buf.coord_slice_mut(coord);
                let src = q.coord_slice(coord);
                dst[offset..offset + n].copy_from_slice(src);
            }
        }
    }

    let total_accepts: usize = accept_counts.iter().sum();
    let denom = (n * config.n_steps).max(1) as f64;
    Ok(CheesHmcSoaResult {
        accept_rate: (total_accepts as f64) / denom,
        accept_counts,
        n_divergent,
        used_f32_forces,
        executed_on_device: false,
        predicted_f32_roundoff_err: pred_roundoff_err,
        final_means: q.coord_means(),
        final_vars: q.coord_vars(),
        total_grad_evals,
    })
}
