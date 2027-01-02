//! SoA target abstraction and analytical test/benchmark targets.

use numenomics_core::special::HALF_LN_2PI;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::buffer::SoaParticleBuffer;
use super::{SOA_PAR_ELEM_THRESHOLD, SOA_PARTICLE_CHUNK};

// ============================================================================
// 5. SoA Target Abstraction & Analytical Test/Benchmark Targets
// ============================================================================

/// Native WGSL target parameterization for direct GPU SoA device execution.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuSoaTargetSpec {
    /// Diagonal anisotropic Gaussian (`target_kind = 0`).
    AnisotropicGaussian {
        /// Target mean vector (`len == dim`) in full `f64` for quantization gating.
        mean: Vec<f64>,
        /// Diagonal precision vector (`len == dim`) in full `f64` for quantization gating.
        inv_var: Vec<f64>,
    },
    /// Coupled-pair hybrid Rosenbrock (`target_kind = 1`).
    Rosenbrock {
        /// Location parameter `a`.
        a: f64,
        /// Banana curvature parameter `b`.
        b: f64,
    },
}

/// Batched SoA target log-density & gradient evaluator.
pub trait SoaTarget: Sync {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;

    /// Optional GPU-native target parameterization for direct WGSL device execution.
    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        None
    }

    /// Evaluate log-density `logp_out[p]` and gradient `grad_out[d, p]` for all particles
    /// in coalesced SoA layout.
    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    );

    /// Evaluate `f32` forces (gradients) in coalesced `[dim, stride]` SoA layout for
    /// mixed-precision leapfrog inner loops.
    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let mut lp = vec![0.0; q.n_particles()];
        let mut grad64 = SoaParticleBuffer::new(q.dim(), q.n_particles(), q.warp_align())
            .expect("valid SoA shape");
        self.eval_soa(q, &mut lp, &mut grad64);
        grad64.write_f32_soa_into(grad_f32_out);
    }
}

/// Diagonal anisotropic multivariate Gaussian target:
/// `log p(x) = -0.5 * sum_j inv_var[j] * (x[j] - mean[j])^2 + log_norm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnisotropicGaussianTarget {
    /// Target mean vector `mu` of length `dim`.
    pub mean: Vec<f64>,
    /// Diagonal precision vector `1 / sigma_j^2 > 0` of length `dim`.
    pub inv_var: Vec<f64>,
}

impl AnisotropicGaussianTarget {
    /// Exact normalizing log-constant `0.5 * sum_j ln(inv_var[j]) - d * HALF_LN_2PI`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_norm(&self) -> f64 {
        let sum_log_iv: f64 = self.inv_var.iter().map(|&iv| iv.ln()).sum();
        0.5 * sum_log_iv - (self.mean.len() as f64) * HALF_LN_2PI
    }
}

impl SoaTarget for AnisotropicGaussianTarget {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        Some(GpuSoaTargetSpec::AnisotropicGaussian {
            mean: self.mean.clone(),
            inv_var: self.inv_var.clone(),
        })
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        let log_norm = self.log_norm();

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            let lp = &mut logp_out[..n];
            lp.fill(log_norm);
            for coord in 0..d {
                let mu = self.mean[coord];
                let iv = self.inv_var[coord];
                let half_iv = 0.5 * iv;
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for ((&qv, gv), lpv) in qs.iter().zip(gs.iter_mut()).zip(lp.iter_mut()) {
                    let diff = qv - mu;
                    *lpv -= half_iv * diff * diff;
                    *gv = -iv * diff;
                }
            }
            return;
        }

        let stride = grad_out.stride();
        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let mean = &self.mean;
        let inv_var = &self.inv_var;
        let coord_min = d.div_ceil(6).max(4);
        let p_chunks = n.div_ceil(SOA_PARTICLE_CHUNK);
        let p_min = p_chunks.div_ceil(6).max(1);

        rayon::join(
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(stride)
                    .with_min_len(coord_min)
                    .enumerate()
                    .for_each(|(coord, g_row)| {
                        let mu = mean[coord];
                        let iv = inv_var[coord];
                        let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                        let gs = &mut g_row[..n];
                        for p in 0..n {
                            gs[p] = -iv * (qs[p] - mu);
                        }
                    });
            },
            || {
                logp_out[..n]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .with_min_len(p_min)
                    .enumerate()
                    .for_each(|(chunk_idx, lp_chunk)| {
                        let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                        let len = lp_chunk.len();
                        lp_chunk.fill(log_norm);
                        for coord in 0..d {
                            let mu = mean[coord];
                            let half_iv = 0.5 * inv_var[coord];
                            let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                            for i in 0..len {
                                let diff = qs[i] - mu;
                                lp_chunk[i] -= half_iv * diff * diff;
                            }
                        }
                    });
            },
        );
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n = q.n_particles();
        let d = self.dim();
        let stride = q.stride();
        if d * n < SOA_PAR_ELEM_THRESHOLD {
            for coord in 0..d {
                let mu = self.mean[coord];
                let iv = self.inv_var[coord];
                let qs = q.coord_slice(coord);
                let row = &mut grad_f32_out[coord * stride..coord * stride + n];
                for p in 0..n {
                    row[p] = (-iv * (qs[p] - mu)) as f32;
                }
            }
            return;
        }
        let q_raw = q.raw_slice();
        let mean = &self.mean;
        let inv_var = &self.inv_var;
        grad_f32_out
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(|(coord, g_row)| {
                let mu = mean[coord];
                let iv = inv_var[coord];
                let qs = &q_raw[coord * stride..coord * stride + n];
                let row = &mut g_row[..n];
                for p in 0..n {
                    row[p] = (-iv * (qs[p] - mu)) as f32;
                }
            });
    }
}

/// Coupled-pair hybrid Rosenbrock target in even dimension `dim = 2m`:
/// `log p(x) = -sum_{i=0}^{m-1} [ (a - x_{2i})^2 + b * (x_{2i+1} - x_{2i}^2)^2 ]`.
///
/// Exact analytic marginal moments:
/// - `E[x_{2i}] = a`, `Var[x_{2i}] = 0.5`
/// - `E[x_{2i+1}] = a^2 + 0.5`, `Var[x_{2i+1}] = 1/(2b) + 2 a^2 + 0.5`
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RosenbrockTarget {
    /// Total dimension (must be even and `>= 2`).
    pub dim: usize,
    /// Location parameter `a` (typically `1.0`).
    pub a: f64,
    /// Banana curvature parameter `b > 0` (e.g. `10.0` or `20.0`).
    pub b: f64,
}

impl RosenbrockTarget {
    /// Exact analytic marginal posterior mean for every coordinate.
    #[must_use]
    pub fn exact_means(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for i in (0..self.dim).step_by(2) {
            out[i] = self.a;
            out[i + 1] = self.a * self.a + 0.5;
        }
        out
    }

    /// Exact analytic marginal posterior variance for every coordinate.
    #[must_use]
    pub fn exact_vars(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for i in (0..self.dim).step_by(2) {
            out[i] = 0.5;
            out[i + 1] = 0.5 / self.b + 2.0 * self.a * self.a + 0.5;
        }
        out
    }
}

impl SoaTarget for RosenbrockTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
        if self.dim >= 2 && self.dim.is_multiple_of(2) {
            Some(GpuSoaTargetSpec::Rosenbrock {
                a: self.a,
                b: self.b,
            })
        } else {
            None
        }
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n_particles = q.n_particles();
        let shift_a = self.a;
        let curv_b = self.b;

        if self.dim * n_particles < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n_particles].fill(0.0);
            for pair in (0..self.dim).step_by(2) {
                let x0 = q.coord_slice(pair);
                let x1 = q.coord_slice(pair + 1);
                let stride = grad_out.stride();
                let raw = grad_out.raw_slice_mut();
                let (left, right) = raw.split_at_mut((pair + 1) * stride);
                let g0 = &mut left[pair * stride..pair * stride + n_particles];
                let g1 = &mut right[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    logp_out[pid] -= r1 * r1 + curv_b * r2 * r2;
                    g0[pid] = 2.0 * r1 + 4.0 * curv_b * first * r2;
                    g1[pid] = -2.0 * curv_b * r2;
                }
            }
            return;
        }

        let g_stride = grad_out.stride();
        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let n_pairs = self.dim / 2;

        rayon::join(
            || {
                grad_out
                    .raw_slice_mut()
                    .par_chunks_mut(2 * g_stride)
                    .take(n_pairs)
                    .enumerate()
                    .for_each(|(pair_idx, pair_rows)| {
                        let pair = 2 * pair_idx;
                        let x0 = &q_raw[pair * q_stride..pair * q_stride + n_particles];
                        let x1 = &q_raw[(pair + 1) * q_stride..(pair + 1) * q_stride + n_particles];
                        let (r0, r1_slice) = pair_rows.split_at_mut(g_stride);
                        let g0 = &mut r0[..n_particles];
                        let g1 = &mut r1_slice[..n_particles];
                        for pid in 0..n_particles {
                            let first = x0[pid];
                            let second = x1[pid];
                            let r1 = shift_a - first;
                            let r2 = second - first * first;
                            g0[pid] = 2.0 * r1 + 4.0 * curv_b * first * r2;
                            g1[pid] = -2.0 * curv_b * r2;
                        }
                    });
            },
            || {
                logp_out[..n_particles]
                    .par_chunks_mut(SOA_PARTICLE_CHUNK)
                    .enumerate()
                    .for_each(|(chunk_idx, lp_chunk)| {
                        let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                        let len = lp_chunk.len();
                        lp_chunk.fill(0.0);
                        for pair_idx in 0..n_pairs {
                            let pair = 2 * pair_idx;
                            let x0 = &q_raw[pair * q_stride + p0..pair * q_stride + p0 + len];
                            let x1 = &q_raw
                                [(pair + 1) * q_stride + p0..(pair + 1) * q_stride + p0 + len];
                            for i in 0..len {
                                let first = x0[i];
                                let second = x1[i];
                                let r1 = shift_a - first;
                                let r2 = second - first * first;
                                lp_chunk[i] -= r1 * r1 + curv_b * r2 * r2;
                            }
                        }
                    });
            },
        );
    }

    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        let n_particles = q.n_particles();
        let stride = q.stride();
        let shift_a = self.a;
        let curv_b = self.b;
        if self.dim * n_particles < SOA_PAR_ELEM_THRESHOLD {
            for pair in (0..self.dim).step_by(2) {
                let x0 = q.coord_slice(pair);
                let x1 = q.coord_slice(pair + 1);
                let (left, right) = grad_f32_out.split_at_mut((pair + 1) * stride);
                let g0 = &mut left[pair * stride..pair * stride + n_particles];
                let g1 = &mut right[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    g0[pid] = (2.0 * r1 + 4.0 * curv_b * first * r2) as f32;
                    g1[pid] = (-2.0 * curv_b * r2) as f32;
                }
            }
            return;
        }
        let q_raw = q.raw_slice();
        let n_pairs = self.dim / 2;
        grad_f32_out
            .par_chunks_mut(2 * stride)
            .take(n_pairs)
            .enumerate()
            .for_each(|(pair_idx, pair_rows)| {
                let pair = 2 * pair_idx;
                let x0 = &q_raw[pair * stride..pair * stride + n_particles];
                let x1 = &q_raw[(pair + 1) * stride..(pair + 1) * stride + n_particles];
                let (r0, r1_slice) = pair_rows.split_at_mut(stride);
                let g0 = &mut r0[..n_particles];
                let g1 = &mut r1_slice[..n_particles];
                for pid in 0..n_particles {
                    let first = x0[pid];
                    let second = x1[pid];
                    let r1 = shift_a - first;
                    let r2 = second - first * first;
                    g0[pid] = (2.0 * r1 + 4.0 * curv_b * first * r2) as f32;
                    g1[pid] = (-2.0 * curv_b * r2) as f32;
                }
            });
    }
}

/// Normalized two-component spherical Gaussian mixture target (`log Z = 0.0` exactly):
/// `p(x) = weight_a * N(x | mode_a, sigma_a^2 I) + (1 - weight_a) * N(x | mode_b, sigma_b^2 I)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BimodalGaussianTarget {
    /// Center of mode A.
    pub mode_a: Vec<f64>,
    /// Center of mode B.
    pub mode_b: Vec<f64>,
    /// Standard deviation of mode A (`> 0`).
    pub sigma_a: f64,
    /// Standard deviation of mode B (`> 0`).
    pub sigma_b: f64,
    /// Mixture weight of mode A in `(0, 1)`.
    pub weight_a: f64,
}

impl SoaTarget for BimodalGaussianTarget {
    fn dim(&self) -> usize {
        self.mode_a.len()
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        let d = self.dim();
        let inv_var_first = 1.0 / (self.sigma_a * self.sigma_a);
        let inv_var_second = 1.0 / (self.sigma_b * self.sigma_b);
        let log_const_first = self.weight_a.ln() - (d as f64) * (self.sigma_a.ln() + HALF_LN_2PI);
        let log_const_second =
            (1.0 - self.weight_a).ln() - (d as f64) * (self.sigma_b.ln() + HALF_LN_2PI);

        let q_stride = q.stride();
        let q_raw = q.raw_slice();
        let mode_a = &self.mode_a;
        let mode_b = &self.mode_b;

        // Zero-allocation fast path for small/chunked particle counts (e.g. L1-resident HMC chunks).
        if n <= SOA_PARTICLE_CHUNK {
            let mut sq_a = [0.0_f64; SOA_PARTICLE_CHUNK];
            let mut sq_b = [0.0_f64; SOA_PARTICLE_CHUNK];
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                for i in 0..n {
                    let da = qs[i] - ma;
                    let db = qs[i] - mb;
                    sq_a[i] += da * da;
                    sq_b[i] += db * db;
                }
            }
            let mut resp_a = [0.0_f64; SOA_PARTICLE_CHUNK];
            for i in 0..n {
                let la = log_const_first - 0.5 * inv_var_first * sq_a[i];
                let lb = log_const_second - 0.5 * inv_var_second * sq_b[i];
                let m = la.max(lb);
                let ea = (la - m).exp();
                let eb = (lb - m).exp();
                let sum = ea + eb;
                logp_out[i] = m + sum.ln();
                resp_a[i] = ea / sum;
            }
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for i in 0..n {
                    let ra = resp_a[i];
                    let rb = 1.0 - ra;
                    gs[i] = -ra * inv_var_first * (qs[i] - ma) - rb * inv_var_second * (qs[i] - mb);
                }
            }
            return;
        }

        let mut resp_a = vec![0.0; n];

        let eval_lp_chunk =
            |(chunk_idx, (lp_chunk, ra_chunk)): (usize, (&mut [f64], &mut [f64]))| {
                let p0 = chunk_idx * SOA_PARTICLE_CHUNK;
                let len = lp_chunk.len();
                let mut sq_a = [0.0_f64; SOA_PARTICLE_CHUNK];
                let mut sq_b = [0.0_f64; SOA_PARTICLE_CHUNK];
                for coord in 0..d {
                    let ma = mode_a[coord];
                    let mb = mode_b[coord];
                    let qs = &q_raw[coord * q_stride + p0..coord * q_stride + p0 + len];
                    for i in 0..len {
                        let da = qs[i] - ma;
                        let db = qs[i] - mb;
                        sq_a[i] += da * da;
                        sq_b[i] += db * db;
                    }
                }
                for i in 0..len {
                    let la = log_const_first - 0.5 * inv_var_first * sq_a[i];
                    let lb = log_const_second - 0.5 * inv_var_second * sq_b[i];
                    let m = la.max(lb);
                    let ea = (la - m).exp();
                    let eb = (lb - m).exp();
                    let sum = ea + eb;
                    lp_chunk[i] = m + sum.ln();
                    ra_chunk[i] = ea / sum;
                }
            };

        if d * n < SOA_PAR_ELEM_THRESHOLD {
            logp_out[..n]
                .chunks_mut(SOA_PARTICLE_CHUNK)
                .zip(resp_a.chunks_mut(SOA_PARTICLE_CHUNK))
                .enumerate()
                .for_each(eval_lp_chunk);
            for coord in 0..d {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = q.coord_slice(coord);
                let gs = grad_out.coord_slice_mut(coord);
                for p in 0..n {
                    let ra = resp_a[p];
                    let rb = 1.0 - ra;
                    gs[p] = -ra * inv_var_first * (qs[p] - ma) - rb * inv_var_second * (qs[p] - mb);
                }
            }
            return;
        }

        let p_chunks = n.div_ceil(SOA_PARTICLE_CHUNK);
        let p_min = p_chunks.div_ceil(8).max(1);
        logp_out[..n]
            .par_chunks_mut(SOA_PARTICLE_CHUNK)
            .with_min_len(p_min)
            .zip(resp_a.par_chunks_mut(SOA_PARTICLE_CHUNK))
            .enumerate()
            .for_each(eval_lp_chunk);

        let g_stride = grad_out.stride();
        let coord_min = d.div_ceil(8).max(4);
        let resp_ref = &resp_a;
        grad_out
            .raw_slice_mut()
            .par_chunks_mut(g_stride)
            .with_min_len(coord_min)
            .enumerate()
            .for_each(|(coord, g_row)| {
                let ma = mode_a[coord];
                let mb = mode_b[coord];
                let qs = &q_raw[coord * q_stride..coord * q_stride + n];
                let gs = &mut g_row[..n];
                for p in 0..n {
                    let ra = resp_ref[p];
                    let rb = 1.0 - ra;
                    gs[p] = -ra * inv_var_first * (qs[p] - ma) - rb * inv_var_second * (qs[p] - mb);
                }
            });
    }
}
