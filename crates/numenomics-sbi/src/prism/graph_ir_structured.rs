//! Pure-Rust backend-free CPU `f64`/`f32` structured (`ExchangeableSet` / `Sequence1D`) `GraphIr`
//! posterior runtime for `.numsbi/v1` artifacts.
//!
//! Zero Burn/CubeCL/GPU dependencies; WASM-clean and deterministic via [`Substream`].
//! Enables `numenomics-sbi` and `numenomics sbi` CLI to natively execute GPU-trained structured
//! posteriors (from `numenomics-sbi-train-gpu`) offline on CPU `f64`.

use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

use super::artifact_v1::NamedTensorBlob;
use super::encoder::ObservationSchema;
use super::graph_ir_dense::{
    ExportedDensePosterior, ExportedFlowCore, IsotropicRmsScaler, SupportBoundSpec,
    support_forward_vec, support_inverse_vec,
};
use crate::SbiError;

/// Exact saturation thresholds matching `ParamSupport` (`support.rs`).
const BOUNDED_SATURATION_U: f64 = 36.0;
const HALF_BOUNDED_SATURATION_U: f64 = 700.0;

#[inline]
fn is_bound_saturated_u(bound: SupportBoundSpec, u: f64) -> bool {
    if !u.is_finite() {
        return true;
    }
    match bound {
        SupportBoundSpec::Unbounded => false,
        SupportBoundSpec::Bounded { .. } => u.abs() >= BOUNDED_SATURATION_U,
        SupportBoundSpec::Lower { .. } | SupportBoundSpec::Upper { .. } => {
            u.abs() >= HALF_BOUNDED_SATURATION_U
        }
    }
}

fn factor_spd_lower_marginal(a: &[f64], n: usize) -> Result<Vec<f64>, SbiError> {
    let n2 = n.checked_mul(n).ok_or_else(|| SbiError::InvalidConfig {
        detail: format!("Stage0MarginalTransport dimension overflow for n={n}"),
    })?;
    if n == 0 || a.len() != n2 {
        return Err(SbiError::DimensionMismatch {
            expected: n2,
            actual: a.len(),
        });
    }
    let mut l = vec![0.0_f64; n2];
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        let d = a[i * n + i];
        if !d.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite covariance diagonal at index {i}"),
            });
        }
        max_diag = max_diag.max(d.abs());
    }
    let pivot_floor = (1e-18 * max_diag).max(1e-30);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if !sum.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite covariance entry at ({i}, {j})"),
                });
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= pivot_floor {
                    return Err(SbiError::NumericalFailure {
                        detail: format!(
                            "non-SPD covariance in Stage0MarginalTransport at pivot {i}: {sum}"
                        ),
                    });
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

fn solve_lower_marginal(chol: &[f64], dim: usize, rhs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for i in 0..dim {
        let mut acc = rhs[i];
        for j in 0..i {
            acc -= chol[i * dim + j] * out[j];
        }
        out[i] = acc / chol[i * dim + i];
    }
    out
}

/// Train-only marginal Gaussian whitening Stage-0 transport `T_0(u)` for structured
/// (`ExchangeableSet` / `Sequence1D`) modalities where raw observations have variable length.
///
/// Forward whitening: `z = L_u^{-1} (u - mu_u)` with exact constant `log |det J| = -sum_i log L_{ii}`.
/// Inverse mapping:   `u = mu_u + L_u z` with exact `log |det J^{-1}| = -log |det J|`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0MarginalTransport {
    /// Parameter dimension `d_theta >= 1`.
    pub param_dim: usize,
    /// Train mean of `u` (`[param_dim]`).
    pub mean_u: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_u` (`[param_dim * param_dim]`, row-major).
    pub chol_lower: Vec<f64>,
    /// Exact constant whitening log-determinant `-sum_i log L_u[i, i]`.
    pub log_det_whiten: f64,
}

impl Stage0MarginalTransport {
    /// Fit marginal `(mean_u, L_u)` strictly on `Train` rows `u_rows`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on `< 2` rows, invalid dimensions, non-finite entries, or Cholesky failure.
    #[allow(clippy::cast_precision_loss)]
    pub fn fit_train_only(u_rows: &[Vec<f64>], ridge_floor: f64) -> Result<Self, SbiError> {
        let n = u_rows.len();
        if n < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("Stage0MarginalTransport requires >= 2 rows, got {n}"),
            });
        }
        let param_dim = u_rows[0].len();
        if param_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "Stage0MarginalTransport requires param_dim >= 1".to_owned(),
            });
        }
        let d2 = param_dim
            .checked_mul(param_dim)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("Stage0MarginalTransport param_dim overflow: {param_dim}"),
            })?;
        if !ridge_floor.is_finite() || ridge_floor <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("invalid ridge_floor={ridge_floor}"),
            });
        }
        for (i, u) in u_rows.iter().enumerate() {
            if u.len() != param_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: param_dim,
                    actual: u.len(),
                });
            }
            if !u.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite entry at row {i} in Stage0MarginalTransport"),
                });
            }
        }
        let inv_n = 1.0 / (n as f64);
        let mut mean_u = vec![0.0_f64; param_dim];
        for u in u_rows {
            for j in 0..param_dim {
                mean_u[j] += u[j] * inv_n;
            }
        }
        let inv_df = 1.0 / ((n - 1) as f64);
        let mut cov = vec![0.0_f64; d2];
        let mut du = vec![0.0_f64; param_dim];
        for u in u_rows {
            for j in 0..param_dim {
                du[j] = u[j] - mean_u[j];
            }
            for a in 0..param_dim {
                for b in 0..=a {
                    cov[a * param_dim + b] += du[a] * du[b] * inv_df;
                }
            }
        }
        let mut avg_var = 0.0_f64;
        for a in 0..param_dim {
            avg_var += cov[a * param_dim + a];
            for b in 0..a {
                cov[b * param_dim + a] = cov[a * param_dim + b];
            }
        }
        let raw_avg_var = (avg_var / (param_dim as f64)).max(0.0);
        let scale_ref = if raw_avg_var > 0.0 { raw_avg_var } else { 1.0 };
        let eff_ridge = (ridge_floor * scale_ref).max(1e-30);
        for a in 0..param_dim {
            cov[a * param_dim + a] += eff_ridge;
        }
        let chol_lower = factor_spd_lower_marginal(&cov, param_dim)?;
        let log_det_whiten: f64 = -(0..param_dim)
            .map(|i| chol_lower[i * param_dim + i].ln())
            .sum::<f64>();
        Ok(Self {
            param_dim,
            mean_u,
            chol_lower,
            log_det_whiten,
        })
    }

    /// Fail-closed structural and SPD validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions, finiteness, Cholesky pivots, or log-det are invalid.
    pub fn validate(&self, expected_param_dim: usize) -> Result<(), SbiError> {
        let d = self.param_dim;
        if d == 0 || d != expected_param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: expected_param_dim,
                actual: d,
            });
        }
        let d2 = d.checked_mul(d).ok_or_else(|| SbiError::InvalidConfig {
            detail: format!("Stage0MarginalTransport dimension overflow: {d}"),
        })?;
        if self.mean_u.len() != d || self.chol_lower.len() != d2 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0MarginalTransport buffer mismatch: mean_u={} chol_lower={} for d={d}",
                    self.mean_u.len(),
                    self.chol_lower.len()
                ),
            });
        }
        if !self.mean_u.iter().all(|v| v.is_finite())
            || !self.chol_lower.iter().all(|v| v.is_finite())
            || !self.log_det_whiten.is_finite()
        {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite parameter in Stage0MarginalTransport".to_owned(),
            });
        }
        let mut expected_ld = 0.0_f64;
        for i in 0..d {
            let diag = self.chol_lower[i * d + i];
            if !(diag > 0.0 && diag.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "non-positive Cholesky diagonal in Stage0MarginalTransport at {i}: {diag}"
                    ),
                });
            }
            expected_ld -= diag.ln();
        }
        if (self.log_det_whiten - expected_ld).abs() > 1e-6 * (1.0 + expected_ld.abs()) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0MarginalTransport log_det_whiten ({}) inconsistent with Cholesky diagonal ({expected_ld})",
                    self.log_det_whiten
                ),
            });
        }
        Ok(())
    }

    /// Exact `f64` forward whitening `z = L_u^{-1} (u - mu_u)` and `log |det J|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite values.
    pub fn whiten_f64(&self, u: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if u.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: u.len(),
            });
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite u in Stage0MarginalTransport::whiten_f64".to_owned(),
            });
        }
        let diff: Vec<f64> = u
            .iter()
            .zip(self.mean_u.iter())
            .map(|(a, b)| a - b)
            .collect();
        let z = solve_lower_marginal(&self.chol_lower, self.param_dim, &diff);
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite whitened z in Stage0MarginalTransport::whiten_f64".to_owned(),
            });
        }
        Ok((z, self.log_det_whiten))
    }

    /// Exact `f64` inverse unwhitening `u = mu_u + L_u z` and `log |det J^{-1}|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite values.
    pub fn unwhiten_f64(&self, z: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite z in Stage0MarginalTransport::unwhiten_f64".to_owned(),
            });
        }
        let mut u = self.mean_u.clone();
        let d = self.param_dim;
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += self.chol_lower[i * d + j] * z[j];
            }
            u[i] += acc;
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite unwhitened u in Stage0MarginalTransport::unwhiten_f64"
                    .to_owned(),
            });
        }
        Ok((u, -self.log_det_whiten))
    }
}

// ============================================================================
// SetTransformer CPU f64 / f32 Snapshot
// ============================================================================

/// Plain backend-free linear layer snapshot (`y = x W + b`, row-major `[in_dim, out_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSetLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSetLinear {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}) != expected ({exp_in}, {exp_out})",
                    self.in_dim, self.out_dim
                ),
            });
        }
        let exp_w = exp_in
            .checked_mul(exp_out)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} weight size overflow for ({exp_in}, {exp_out})"),
            })?;
        if self.weight.len() != exp_w || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} weight/bias lengths ({}, {}) do not match ({exp_in}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite weight or bias in {label}"),
            });
        }
        Ok(())
    }

    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.bias.clone();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * w;
            }
        }
        out
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self.bias.iter().map(|&v| v as f32).collect();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * (w as f32);
            }
        }
        out
    }

    fn push_blobs(&self, prefix: &str, out: &mut Vec<NamedTensorBlob>) {
        out.push(NamedTensorBlob {
            name: format!("{prefix}.weight"),
            shape: vec![self.in_dim, self.out_dim],
            data: self.weight.clone(),
        });
        out.push(NamedTensorBlob {
            name: format!("{prefix}.bias"),
            shape: vec![self.out_dim],
            data: self.bias.clone(),
        });
    }
}

/// Plain backend-free `Full-SAB` block snapshot inside [`CpuSetTransformerSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuFullSabSnapshot {
    pub attn_norm_gain: Vec<f64>,
    pub q_norm_gain: Vec<f64>,
    pub k_norm_gain: Vec<f64>,
    pub q_proj: CpuSetLinear,
    pub k_proj: CpuSetLinear,
    pub v_proj: CpuSetLinear,
    pub out_proj: CpuSetLinear,
    pub attn_gate: Vec<f64>,
    pub ffn_norm_gain: Vec<f64>,
    pub ffn_w_glu: CpuSetLinear,
    pub ffn_up: CpuSetLinear,
    pub ffn_down: CpuSetLinear,
    pub ffn_res_gate: Vec<f64>,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub d_head: usize,
}

#[inline]
fn set_silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn set_silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn set_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn set_sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn set_neg_softplus_f64(u: f64) -> f64 {
    -(u.max(0.0) + (-u.abs()).exp().ln_1p())
}

#[inline]
fn set_neg_softplus_f32(u: f32) -> f32 {
    -(u.max(0.0) + (-u.abs()).exp().ln_1p())
}

#[allow(clippy::cast_precision_loss)]
fn rms_norm_vec_f64(x: &[f64], gain: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
    let inv_rms = 1.0 / (ms + 1e-6_f64).sqrt();
    x.iter()
        .zip(gain.iter())
        .map(|(&v, &g)| v * inv_rms * g)
        .collect()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn rms_norm_vec_f32(x: &[f32], gain: &[f64]) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0_f32 / (ms + 1e-6_f32).sqrt();
    x.iter()
        .zip(gain.iter())
        .map(|(&v, &g)| v * inv_rms * (g as f32))
        .collect()
}

impl CpuFullSabSnapshot {
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn forward_f64(&self, tokens: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = tokens.len();
        if n == 0 {
            return Vec::new();
        }
        let h = self.hidden_dim;
        let nh = self.n_heads;
        let dh = self.d_head;
        let scale = 1.0 / (dh as f64).sqrt();

        let mut qs = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        for tok in tokens {
            let hn = rms_norm_vec_f64(tok, &self.attn_norm_gain);
            let mut q = self.q_proj.forward_f64(&hn);
            let mut k = self.k_proj.forward_f64(&hn);
            let v = self.v_proj.forward_f64(&hn);
            for hd in 0..nh {
                let s = hd * dh;
                let qn = rms_norm_vec_f64(&q[s..s + dh], &self.q_norm_gain);
                let kn = rms_norm_vec_f64(&k[s..s + dh], &self.k_norm_gain);
                q[s..s + dh].copy_from_slice(&qn);
                k[s..s + dh].copy_from_slice(&kn);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let a_gate: Vec<f64> = self.attn_gate.iter().map(|&g| set_sigmoid_f64(g)).collect();
        let f_gate: Vec<f64> = self
            .ffn_res_gate
            .iter()
            .map(|&g| set_sigmoid_f64(g))
            .collect();

        let mut after_attn = Vec::with_capacity(n);
        let mut scores = vec![0.0_f64; n];
        for i in 0..n {
            let mut ctx = vec![0.0_f64; h];
            for hd in 0..nh {
                let s = hd * dh;
                let mut smax = f64::NEG_INFINITY;
                for j in 0..n {
                    let mut dot = 0.0_f64;
                    for d in 0..dh {
                        dot += qs[i][s + d] * ks[j][s + d];
                    }
                    scores[j] = dot * scale;
                    if scores[j] > smax {
                        smax = scores[j];
                    }
                }
                let mut wsum = 0.0_f64;
                for sc in &mut scores {
                    *sc = (*sc - smax).exp();
                    wsum += *sc;
                }
                for j in 0..n {
                    let w = scores[j] / wsum;
                    for d in 0..dh {
                        ctx[s + d] += w * vs[j][s + d];
                    }
                }
            }
            let out_proj = self.out_proj.forward_f64(&ctx);
            let mut x1 = vec![0.0_f64; h];
            for d in 0..h {
                x1[d] = tokens[i][d] + out_proj[d] * a_gate[d];
            }
            after_attn.push(x1);
        }

        let mut out = Vec::with_capacity(n);
        for x1 in &after_attn {
            let hn = rms_norm_vec_f64(x1, &self.ffn_norm_gain);
            let g = self.ffn_w_glu.forward_f64(&hn);
            let u = self.ffn_up.forward_f64(&hn);
            let swiglu: Vec<f64> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| set_silu_f64(gv) * uv)
                .collect();
            let ffn = self.ffn_down.forward_f64(&swiglu);
            let mut x2 = vec![0.0_f64; h];
            for d in 0..h {
                x2[d] = x1[d] + ffn[d] * f_gate[d];
            }
            out.push(x2);
        }
        out
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn forward_f32(&self, tokens: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            return Vec::new();
        }
        let h = self.hidden_dim;
        let nh = self.n_heads;
        let dh = self.d_head;
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let mut qs = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        for tok in tokens {
            let hn = rms_norm_vec_f32(tok, &self.attn_norm_gain);
            let mut q = self.q_proj.forward_f32(&hn);
            let mut k = self.k_proj.forward_f32(&hn);
            let v = self.v_proj.forward_f32(&hn);
            for hd in 0..nh {
                let s = hd * dh;
                let qn = rms_norm_vec_f32(&q[s..s + dh], &self.q_norm_gain);
                let kn = rms_norm_vec_f32(&k[s..s + dh], &self.k_norm_gain);
                q[s..s + dh].copy_from_slice(&qn);
                k[s..s + dh].copy_from_slice(&kn);
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let a_gate: Vec<f32> = self
            .attn_gate
            .iter()
            .map(|&g| set_sigmoid_f32(g as f32))
            .collect();
        let f_gate: Vec<f32> = self
            .ffn_res_gate
            .iter()
            .map(|&g| set_sigmoid_f32(g as f32))
            .collect();

        let mut after_attn = Vec::with_capacity(n);
        let mut scores = vec![0.0_f32; n];
        for i in 0..n {
            let mut ctx = vec![0.0_f32; h];
            for hd in 0..nh {
                let s = hd * dh;
                let mut smax = f32::NEG_INFINITY;
                for j in 0..n {
                    let mut dot = 0.0_f32;
                    for d in 0..dh {
                        dot += qs[i][s + d] * ks[j][s + d];
                    }
                    scores[j] = dot * scale;
                    if scores[j] > smax {
                        smax = scores[j];
                    }
                }
                let mut wsum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - smax).exp();
                    wsum += *sc;
                }
                for j in 0..n {
                    let w = scores[j] / wsum;
                    for d in 0..dh {
                        ctx[s + d] += w * vs[j][s + d];
                    }
                }
            }
            let out_proj = self.out_proj.forward_f32(&ctx);
            let mut x1 = vec![0.0_f32; h];
            for d in 0..h {
                x1[d] = tokens[i][d] + out_proj[d] * a_gate[d];
            }
            after_attn.push(x1);
        }

        let mut out = Vec::with_capacity(n);
        for x1 in &after_attn {
            let hn = rms_norm_vec_f32(x1, &self.ffn_norm_gain);
            let g = self.ffn_w_glu.forward_f32(&hn);
            let u = self.ffn_up.forward_f32(&hn);
            let swiglu: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| set_silu_f32(gv) * uv)
                .collect();
            let ffn = self.ffn_down.forward_f32(&swiglu);
            let mut x2 = vec![0.0_f32; h];
            for d in 0..h {
                x2[d] = x1[d] + ffn[d] * f_gate[d];
            }
            out.push(x2);
        }
        out
    }
}

/// Complete backend-free CPU `f64`/`f32` snapshot of `SetTransformerEncoder` for `.numsbi/v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSetTransformerSnapshot {
    pub item_dim: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub n_pma_heads: usize,
    pub use_goat_sink: bool,
    pub use_reliability_logit: bool,
    pub phi0: CpuSetLinear,
    pub phi1: CpuSetLinear,
    pub sab_blocks: Vec<CpuFullSabSnapshot>,
    pub pma_keys: CpuSetLinear,
    pub reliability_gate: CpuSetLinear,
    pub goat_sink_logits: Vec<f64>,
    pub v_norm_gain: Vec<f64>,
    pub rho0: CpuSetLinear,
    pub rho1: CpuSetLinear,
}

impl CpuSetTransformerSnapshot {
    /// Fail-closed structural and finiteness validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, head count, buffer length, or parameter is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self, expected_item_dim: usize) -> Result<(), SbiError> {
        if self.item_dim == 0
            || self.item_dim != expected_item_dim
            || self.embed_dim == 0
            || self.hidden_dim == 0
            || self.n_pma_heads == 0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "CpuSetTransformerSnapshot invalid dims: item_dim={} (expected {expected_item_dim}), embed_dim={}, hidden_dim={}, n_pma_heads={}",
                    self.item_dim, self.embed_dim, self.hidden_dim, self.n_pma_heads
                ),
            });
        }
        let h = self.hidden_dim;
        let k = self.n_pma_heads;
        self.phi0.validate_dims(self.item_dim, h, "set.phi0")?;
        self.phi1.validate_dims(h, h, "set.phi1")?;
        for (idx, blk) in self.sab_blocks.iter().enumerate() {
            if blk.hidden_dim != h
                || blk.n_heads == 0
                || blk.d_head == 0
                || blk.n_heads.checked_mul(blk.d_head) != Some(h)
            {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "set.sab[{idx}] invalid dims: hidden_dim={}, n_heads={}, d_head={}",
                        blk.hidden_dim, blk.n_heads, blk.d_head
                    ),
                });
            }
            if blk.attn_norm_gain.len() != h
                || blk.q_norm_gain.len() != blk.d_head
                || blk.k_norm_gain.len() != blk.d_head
                || blk.attn_gate.len() != h
                || blk.ffn_norm_gain.len() != h
                || blk.ffn_res_gate.len() != h
            {
                return Err(SbiError::InvalidConfig {
                    detail: format!("set.sab[{idx}] norm/gate vector length mismatch"),
                });
            }
            if !blk.attn_norm_gain.iter().all(|v| v.is_finite())
                || !blk.q_norm_gain.iter().all(|v| v.is_finite())
                || !blk.k_norm_gain.iter().all(|v| v.is_finite())
                || !blk.attn_gate.iter().all(|v| v.is_finite())
                || !blk.ffn_norm_gain.iter().all(|v| v.is_finite())
                || !blk.ffn_res_gate.iter().all(|v| v.is_finite())
            {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite norm/gate in set.sab[{idx}]"),
                });
            }
            blk.q_proj
                .validate_dims(h, h, &format!("set.sab[{idx}].q_proj"))?;
            blk.k_proj
                .validate_dims(h, h, &format!("set.sab[{idx}].k_proj"))?;
            blk.v_proj
                .validate_dims(h, h, &format!("set.sab[{idx}].v_proj"))?;
            blk.out_proj
                .validate_dims(h, h, &format!("set.sab[{idx}].out_proj"))?;
            let ffn_mid = blk.ffn_w_glu.out_dim;
            if ffn_mid == 0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("set.sab[{idx}] ffn_w_glu out_dim must be >= 1"),
                });
            }
            blk.ffn_w_glu
                .validate_dims(h, ffn_mid, &format!("set.sab[{idx}].ffn_w_glu"))?;
            blk.ffn_up
                .validate_dims(h, ffn_mid, &format!("set.sab[{idx}].ffn_up"))?;
            blk.ffn_down
                .validate_dims(ffn_mid, h, &format!("set.sab[{idx}].ffn_down"))?;
        }
        self.pma_keys.validate_dims(h, k, "set.pma_keys")?;
        self.reliability_gate
            .validate_dims(h, k, "set.reliability_gate")?;
        if self.goat_sink_logits.len() != k
            || self.v_norm_gain.len() != h
            || !self.goat_sink_logits.iter().all(|v| v.is_finite())
            || !self.v_norm_gain.iter().all(|v| v.is_finite())
        {
            return Err(SbiError::InvalidConfig {
                detail: "set goat_sink_logits or v_norm_gain invalid".to_owned(),
            });
        }
        let pooled_dim = 4_usize
            .checked_add(k)
            .and_then(|c| c.checked_mul(h))
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "CpuSetTransformerSnapshot pooled_dim overflow".to_owned(),
            })?;
        self.rho0.validate_dims(pooled_dim, h, "set.rho0")?;
        self.rho1.validate_dims(h, self.embed_dim, "set.rho1")?;
        Ok(())
    }

    /// Pure-Rust CPU `f64` permutation-invariant encoding of a variable-`N` set (`&[Vec<f64>]`).
    /// Items containing non-finite entries are excluded identically to Burn sanitization.
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn forward_f64(&self, items: &[Vec<f64>]) -> Vec<f64> {
        let h = self.hidden_dim;
        let k = self.n_pma_heads;
        let valid_items: Vec<&[f64]> = items
            .iter()
            .filter(|row| row.len() == self.item_dim && row.iter().all(|v| v.is_finite()))
            .map(Vec::as_slice)
            .collect();
        let n = valid_items.len();

        let mut pooled = vec![0.0_f64; (4 + k) * h + 2];
        if n > 0 {
            let mut embs: Vec<Vec<f64>> = valid_items
                .iter()
                .map(|row| {
                    let h0: Vec<f64> = self
                        .phi0
                        .forward_f64(row)
                        .into_iter()
                        .map(set_silu_f64)
                        .collect();
                    self.phi1.forward_f64(&h0)
                })
                .collect();
            for sab in &self.sab_blocks {
                embs = sab.forward_f64(&embs);
            }

            let nf = n as f64;
            let mut mean = vec![0.0_f64; h];
            let mut min_p = vec![f64::INFINITY; h];
            let mut max_p = vec![f64::NEG_INFINITY; h];
            for e in &embs {
                for d in 0..h {
                    mean[d] += e[d] / nf;
                    if e[d] < min_p[d] {
                        min_p[d] = e[d];
                    }
                    if e[d] > max_p[d] {
                        max_p[d] = e[d];
                    }
                }
            }
            let mut std_safe = vec![0.0_f64; h];
            for e in &embs {
                for d in 0..h {
                    let diff = e[d] - mean[d];
                    std_safe[d] += (diff * diff) / nf;
                }
            }
            for s in &mut std_safe {
                *s = (*s + 1e-6_f64).sqrt();
            }

            let inv_sqrt_h = 1.0 / (h as f64).sqrt();
            let mut logits_nk = vec![vec![0.0_f64; k]; n];
            for (i, e) in embs.iter().enumerate() {
                let pk = self.pma_keys.forward_f64(e);
                let rel = if self.use_reliability_logit {
                    Some(self.reliability_gate.forward_f64(e))
                } else {
                    None
                };
                for head in 0..k {
                    let mut l = pk[head] * inv_sqrt_h;
                    if let Some(r) = &rel {
                        l += set_neg_softplus_f64(r[head]);
                    }
                    logits_nk[i][head] = l;
                }
            }

            let v_pma: Vec<Vec<f64>> = if self.use_goat_sink {
                embs.iter()
                    .map(|e| rms_norm_vec_f64(e, &self.v_norm_gain))
                    .collect()
            } else {
                embs
            };

            let mut pma = vec![0.0_f64; k * h];
            for head in 0..k {
                let mut lmax = if self.use_goat_sink {
                    self.goat_sink_logits[head]
                } else {
                    f64::NEG_INFINITY
                };
                for row in &logits_nk {
                    if row[head] > lmax {
                        lmax = row[head];
                    }
                }
                let mut denom = if self.use_goat_sink {
                    (self.goat_sink_logits[head] - lmax).exp()
                } else {
                    0.0_f64
                };
                let mut exps = Vec::with_capacity(n);
                for row in &logits_nk {
                    let w = (row[head] - lmax).exp();
                    exps.push(w);
                    denom += w;
                }
                let off = head * h;
                for (i, &w) in exps.iter().enumerate() {
                    let wn = w / denom;
                    for d in 0..h {
                        pma[off + d] += wn * v_pma[i][d];
                    }
                }
            }

            pooled[0..h].copy_from_slice(&mean);
            pooled[h..2 * h].copy_from_slice(&std_safe);
            pooled[2 * h..3 * h].copy_from_slice(&min_p);
            pooled[3 * h..4 * h].copy_from_slice(&max_p);
            pooled[4 * h..(4 + k) * h].copy_from_slice(&pma);
            pooled[(4 + k) * h] = nf.ln();
            pooled[(4 + k) * h + 1] = 1.0 / nf.sqrt();
        }
        let r0: Vec<f64> = self
            .rho0
            .forward_f64(&pooled)
            .into_iter()
            .map(set_silu_f64)
            .collect();
        self.rho1.forward_f64(&r0)
    }

    /// Intrinsic CPU `f32` encoding of a variable-`N` set for `ParityEvidence` calibration.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn forward_cpu_f32(&self, items: &[Vec<f32>]) -> Vec<f32> {
        let h = self.hidden_dim;
        let k = self.n_pma_heads;
        let valid_items: Vec<&[f32]> = items
            .iter()
            .filter(|row| row.len() == self.item_dim && row.iter().all(|v| v.is_finite()))
            .map(Vec::as_slice)
            .collect();
        let n = valid_items.len();

        let mut pooled = vec![0.0_f32; (4 + k) * h + 2];
        if n > 0 {
            let mut embs: Vec<Vec<f32>> = valid_items
                .iter()
                .map(|row| {
                    let h0: Vec<f32> = self
                        .phi0
                        .forward_f32(row)
                        .into_iter()
                        .map(set_silu_f32)
                        .collect();
                    self.phi1.forward_f32(&h0)
                })
                .collect();
            for sab in &self.sab_blocks {
                embs = sab.forward_f32(&embs);
            }

            let nf = n as f32;
            let mut mean = vec![0.0_f32; h];
            let mut min_p = vec![f32::INFINITY; h];
            let mut max_p = vec![f32::NEG_INFINITY; h];
            for e in &embs {
                for d in 0..h {
                    mean[d] += e[d];
                    if e[d] < min_p[d] {
                        min_p[d] = e[d];
                    }
                    if e[d] > max_p[d] {
                        max_p[d] = e[d];
                    }
                }
            }
            for m in &mut mean {
                *m /= nf;
            }
            let mut std_safe = vec![0.0_f32; h];
            for e in &embs {
                for d in 0..h {
                    let diff = e[d] - mean[d];
                    std_safe[d] += diff * diff;
                }
            }
            for s in &mut std_safe {
                *s = (*s / nf + 1e-6_f32).sqrt();
            }

            let inv_sqrt_h = 1.0_f32 / (h as f32).sqrt();
            let mut logits_nk = vec![vec![0.0_f32; k]; n];
            for (i, e) in embs.iter().enumerate() {
                let pk = self.pma_keys.forward_f32(e);
                let rel = if self.use_reliability_logit {
                    Some(self.reliability_gate.forward_f32(e))
                } else {
                    None
                };
                for head in 0..k {
                    let mut l = pk[head] * inv_sqrt_h;
                    if let Some(r) = &rel {
                        l += set_neg_softplus_f32(r[head]);
                    }
                    logits_nk[i][head] = l;
                }
            }

            let v_pma: Vec<Vec<f32>> = if self.use_goat_sink {
                embs.iter()
                    .map(|e| rms_norm_vec_f32(e, &self.v_norm_gain))
                    .collect()
            } else {
                embs
            };

            let mut pma = vec![0.0_f32; k * h];
            for head in 0..k {
                let sink_f32 = self.goat_sink_logits[head] as f32;
                let mut lmax = if self.use_goat_sink {
                    sink_f32
                } else {
                    f32::NEG_INFINITY
                };
                for row in &logits_nk {
                    if row[head] > lmax {
                        lmax = row[head];
                    }
                }
                let mut denom = if self.use_goat_sink {
                    (sink_f32 - lmax).exp()
                } else {
                    0.0_f32
                };
                let mut exps = Vec::with_capacity(n);
                for row in &logits_nk {
                    let w = (row[head] - lmax).exp();
                    exps.push(w);
                    denom += w;
                }
                let off = head * h;
                for (i, &w) in exps.iter().enumerate() {
                    let wn = w / denom;
                    for d in 0..h {
                        pma[off + d] += wn * v_pma[i][d];
                    }
                }
            }

            pooled[0..h].copy_from_slice(&mean);
            pooled[h..2 * h].copy_from_slice(&std_safe);
            pooled[2 * h..3 * h].copy_from_slice(&min_p);
            pooled[3 * h..4 * h].copy_from_slice(&max_p);
            pooled[4 * h..(4 + k) * h].copy_from_slice(&pma);
            pooled[(4 + k) * h] = nf.ln();
            pooled[(4 + k) * h + 1] = 1.0_f32 / nf.sqrt();
        }
        let r0: Vec<f32> = self
            .rho0
            .forward_f32(&pooled)
            .into_iter()
            .map(set_silu_f32)
            .collect();
        self.rho1.forward_f32(&r0)
    }

    /// Serialize encoder weights into backend-free `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::new();
        self.phi0.push_blobs("encoder.set.phi0", &mut blobs);
        self.phi1.push_blobs("encoder.set.phi1", &mut blobs);
        for (i, sab) in self.sab_blocks.iter().enumerate() {
            let p = format!("encoder.set.sab{i}");
            blobs.push(NamedTensorBlob {
                name: format!("{p}.attn_norm_gain"),
                shape: vec![sab.attn_norm_gain.len()],
                data: sab.attn_norm_gain.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("{p}.q_norm_gain"),
                shape: vec![sab.q_norm_gain.len()],
                data: sab.q_norm_gain.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("{p}.k_norm_gain"),
                shape: vec![sab.k_norm_gain.len()],
                data: sab.k_norm_gain.clone(),
            });
            sab.q_proj.push_blobs(&format!("{p}.q_proj"), &mut blobs);
            sab.k_proj.push_blobs(&format!("{p}.k_proj"), &mut blobs);
            sab.v_proj.push_blobs(&format!("{p}.v_proj"), &mut blobs);
            sab.out_proj
                .push_blobs(&format!("{p}.out_proj"), &mut blobs);
            blobs.push(NamedTensorBlob {
                name: format!("{p}.attn_gate"),
                shape: vec![sab.attn_gate.len()],
                data: sab.attn_gate.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("{p}.ffn_norm_gain"),
                shape: vec![sab.ffn_norm_gain.len()],
                data: sab.ffn_norm_gain.clone(),
            });
            sab.ffn_w_glu
                .push_blobs(&format!("{p}.ffn_w_glu"), &mut blobs);
            sab.ffn_up.push_blobs(&format!("{p}.ffn_up"), &mut blobs);
            sab.ffn_down
                .push_blobs(&format!("{p}.ffn_down"), &mut blobs);
            blobs.push(NamedTensorBlob {
                name: format!("{p}.ffn_res_gate"),
                shape: vec![sab.ffn_res_gate.len()],
                data: sab.ffn_res_gate.clone(),
            });
        }
        self.pma_keys.push_blobs("encoder.set.pma_keys", &mut blobs);
        self.reliability_gate
            .push_blobs("encoder.set.reliability_gate", &mut blobs);
        blobs.push(NamedTensorBlob {
            name: "encoder.set.goat_sink_logits".to_owned(),
            shape: vec![self.goat_sink_logits.len()],
            data: self.goat_sink_logits.clone(),
        });
        blobs.push(NamedTensorBlob {
            name: "encoder.set.v_norm_gain".to_owned(),
            shape: vec![self.v_norm_gain.len()],
            data: self.v_norm_gain.clone(),
        });
        self.rho0.push_blobs("encoder.set.rho0", &mut blobs);
        self.rho1.push_blobs("encoder.set.rho1", &mut blobs);
        blobs
    }
}

// ============================================================================
// SpectralSequence CPU f64 / f32 Snapshot
// ============================================================================

/// Plain backend-free linear layer snapshot (`y = x W + b`, row-major `[in_dim, out_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSeqLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSeqLinear {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}) != expected ({exp_in}, {exp_out})",
                    self.in_dim, self.out_dim
                ),
            });
        }
        let exp_w = exp_in
            .checked_mul(exp_out)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} weight size overflow for ({exp_in}, {exp_out})"),
            })?;
        if self.weight.len() != exp_w || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} weight/bias lengths ({}, {}) do not match ({exp_in}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite weight or bias in {label}"),
            });
        }
        Ok(())
    }

    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.bias.clone();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * w;
            }
        }
        out
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self.bias.iter().map(|&v| v as f32).collect();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * (w as f32);
            }
        }
        out
    }

    fn push_blobs(&self, prefix: &str, out: &mut Vec<NamedTensorBlob>) {
        out.push(NamedTensorBlob {
            name: format!("{prefix}.weight"),
            shape: vec![self.in_dim, self.out_dim],
            data: self.weight.clone(),
        });
        out.push(NamedTensorBlob {
            name: format!("{prefix}.bias"),
            shape: vec![self.out_dim],
            data: self.bias.clone(),
        });
    }
}

/// Plain backend-free 1D convolution snapshot (`weight: [out_ch, in_ch, kernel_size]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSeqConv1d {
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel_size: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSeqConv1d {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_ch != exp_in || self.out_ch != exp_out || self.kernel_size == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} conv dims (in={}, out={}, k={}) != expected ({exp_in}, {exp_out})",
                    self.in_ch, self.out_ch, self.kernel_size
                ),
            });
        }
        let exp_w = exp_out
            .checked_mul(exp_in)
            .and_then(|v| v.checked_mul(self.kernel_size))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} conv weight size overflow"),
            })?;
        if self.weight.len() != exp_w || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} conv weight/bias lengths ({}, {}) != ({exp_w}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite conv weight or bias in {label}"),
            });
        }
        Ok(())
    }

    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::needless_range_loop
    )]
    fn forward_masked_silu_f64(&self, seq: &[Vec<f64>], valid: &[bool]) -> Vec<Vec<f64>> {
        let len = seq.len();
        let pad = self.kernel_size / 2;
        let mut out = vec![vec![0.0_f64; self.out_ch]; len];
        for t in 0..len {
            if !valid[t] {
                continue;
            }
            for oc in 0..self.out_ch {
                let mut acc = self.bias[oc];
                let out_off = oc * self.in_ch * self.kernel_size;
                for ic in 0..self.in_ch {
                    let in_off = out_off + ic * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let s_idx = (t as isize) + (k as isize) - (pad as isize);
                        if s_idx >= 0 && (s_idx as usize) < len {
                            acc += seq[s_idx as usize][ic] * self.weight[in_off + k];
                        }
                    }
                }
                out[t][oc] = acc / (1.0 + (-acc).exp());
            }
        }
        out
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::needless_range_loop
    )]
    fn forward_masked_silu_f32(&self, seq: &[Vec<f32>], valid: &[bool]) -> Vec<Vec<f32>> {
        let len = seq.len();
        let pad = self.kernel_size / 2;
        let mut out = vec![vec![0.0_f32; self.out_ch]; len];
        for t in 0..len {
            if !valid[t] {
                continue;
            }
            for oc in 0..self.out_ch {
                let mut acc = self.bias[oc] as f32;
                let out_off = oc * self.in_ch * self.kernel_size;
                for ic in 0..self.in_ch {
                    let in_off = out_off + ic * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let s_idx = (t as isize) + (k as isize) - (pad as isize);
                        if s_idx >= 0 && (s_idx as usize) < len {
                            acc += seq[s_idx as usize][ic] * (self.weight[in_off + k] as f32);
                        }
                    }
                }
                out[t][oc] = acc / (1.0_f32 + (-acc).exp());
            }
        }
        out
    }

    fn push_blobs(&self, prefix: &str, out: &mut Vec<NamedTensorBlob>) {
        out.push(NamedTensorBlob {
            name: format!("{prefix}.weight"),
            shape: vec![self.out_ch, self.in_ch, self.kernel_size],
            data: self.weight.clone(),
        });
        out.push(NamedTensorBlob {
            name: format!("{prefix}.bias"),
            shape: vec![self.out_ch],
            data: self.bias.clone(),
        });
    }
}

/// Complete backend-free CPU `f64`/`f32` snapshot of `SpectralSequenceEncoder` for `.numsbi/v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSpectralSequenceSnapshot {
    pub input_channels: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub window_half: usize,
    pub n_sinks: usize,
    pub n_freq_bins: usize,
    pub embed_dim: usize,
    pub use_fnse_lags: bool,
    pub conv0: CpuSeqConv1d,
    pub conv1: CpuSeqConv1d,
    pub sink_tokens: Vec<f64>,
    pub q_proj: CpuSeqLinear,
    pub k_proj: CpuSeqLinear,
    pub v_proj: CpuSeqLinear,
    pub out_proj: CpuSeqLinear,
    pub rho0: CpuSeqLinear,
    pub rho1: CpuSeqLinear,
}

impl CpuSpectralSequenceSnapshot {
    /// Fail-closed structural and finiteness validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, head count, buffer length, or parameter is invalid.
    pub fn validate(&self, expected_channels: usize) -> Result<(), SbiError> {
        if self.input_channels == 0
            || self.input_channels != expected_channels
            || self.d_model == 0
            || self.n_heads == 0
            || !self.d_model.is_multiple_of(self.n_heads)
            || self.n_freq_bins == 0
            || self.embed_dim == 0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "CpuSpectralSequenceSnapshot invalid dims: input_channels={} (expected {expected_channels}), d_model={}, n_heads={}, n_freq_bins={}, embed_dim={}",
                    self.input_channels,
                    self.d_model,
                    self.n_heads,
                    self.n_freq_bins,
                    self.embed_dim
                ),
            });
        }
        let d = self.d_model;
        let conv_in_ch = if self.use_fnse_lags {
            self.input_channels
                .checked_mul(3)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "CpuSpectralSequenceSnapshot conv_in_ch overflow".to_owned(),
                })?
        } else {
            self.input_channels
        };
        self.conv0.validate_dims(conv_in_ch, d, "seq.conv0")?;
        self.conv1.validate_dims(d, d, "seq.conv1")?;
        let exp_sinks = self
            .n_sinks
            .checked_mul(d)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "CpuSpectralSequenceSnapshot sink_tokens size overflow".to_owned(),
            })?;
        if self.sink_tokens.len() != exp_sinks || !self.sink_tokens.iter().all(|v| v.is_finite()) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "seq.sink_tokens length {} != {} * {d} or non-finite",
                    self.sink_tokens.len(),
                    self.n_sinks
                ),
            });
        }
        self.q_proj.validate_dims(d, d, "seq.q_proj")?;
        self.k_proj.validate_dims(d, d, "seq.k_proj")?;
        self.v_proj.validate_dims(d, d, "seq.v_proj")?;
        self.out_proj.validate_dims(d, d, "seq.out_proj")?;
        let spectral_dim = 3_usize
            .checked_mul(self.input_channels)
            .and_then(|v| v.checked_mul(self.n_freq_bins))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "CpuSpectralSequenceSnapshot spectral_dim overflow".to_owned(),
            })?;
        let pooled_dim = 3_usize
            .checked_mul(d)
            .and_then(|v| v.checked_add(spectral_dim))
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "CpuSpectralSequenceSnapshot pooled_dim overflow".to_owned(),
            })?;
        self.rho0.validate_dims(pooled_dim, d, "seq.rho0")?;
        self.rho1.validate_dims(d, self.embed_dim, "seq.rho1")?;
        Ok(())
    }

    /// Pure-Rust CPU `f64` encoding of a variable-length sequence (`&[Vec<f64>]`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn forward_f64(&self, seq: &[Vec<f64>]) -> Vec<f64> {
        let len = seq.len();
        let c = self.input_channels;
        let d = self.d_model;
        let k_bins = self.n_freq_bins;
        let spectral_dim = 3 * c * k_bins;
        let mut pooled = vec![0.0_f64; 3 * d + spectral_dim + 2];

        let mut valid = vec![false; len];
        let mut clean = vec![vec![0.0_f64; c]; len];
        let mut n_valid = 0_usize;
        for t in 0..len {
            if seq[t].len() == c && seq[t].iter().all(|v| v.is_finite()) {
                valid[t] = true;
                clean[t].copy_from_slice(&seq[t]);
                n_valid += 1;
            }
        }

        if n_valid > 0 {
            let conv_in: Vec<Vec<f64>> = if self.use_fnse_lags {
                (0..len)
                    .map(|t| {
                        let mut row = vec![0.0_f64; 3 * c];
                        row[..c].copy_from_slice(&clean[t]);
                        if t > 0 && valid[t] && valid[t - 1] {
                            for ch in 0..c {
                                row[c + ch] = clean[t][ch] - clean[t - 1][ch];
                                row[2 * c + ch] = clean[t][ch] * clean[t - 1][ch];
                            }
                        }
                        row
                    })
                    .collect()
            } else {
                clean.clone()
            };

            let h0 = self.conv0.forward_masked_silu_f64(&conv_in, &valid);
            let h = self.conv1.forward_masked_silu_f64(&h0, &valid);

            let total_k = self.n_sinks + len;
            let nh = self.n_heads;
            let dh = d / nh;
            let scale = 1.0 / (dh as f64).sqrt();

            let mut kv_in = Vec::with_capacity(total_k);
            for s in 0..self.n_sinks {
                kv_in.push(self.sink_tokens[s * d..(s + 1) * d].to_vec());
            }
            for ht in &h {
                kv_in.push(ht.clone());
            }
            let ks: Vec<Vec<f64>> = kv_in.iter().map(|r| self.k_proj.forward_f64(r)).collect();
            let vs: Vec<Vec<f64>> = kv_in.iter().map(|r| self.v_proj.forward_f64(r)).collect();

            let mut tokens = vec![vec![0.0_f64; d]; len];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                let q = self.q_proj.forward_f64(&h[t]);
                let mut ctx = vec![0.0_f64; d];
                for hd in 0..nh {
                    let s_off = hd * dh;
                    let mut allowed_idx =
                        Vec::with_capacity(self.n_sinks + 2 * self.window_half + 1);
                    for s in 0..self.n_sinks {
                        allowed_idx.push(s);
                    }
                    let lo = t.saturating_sub(self.window_half);
                    let hi = (t + self.window_half + 1).min(len);
                    for s in lo..hi {
                        if valid[s] {
                            allowed_idx.push(self.n_sinks + s);
                        }
                    }
                    let mut lmax = f64::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(allowed_idx.len());
                    for &ki in &allowed_idx {
                        let mut dot = 0.0_f64;
                        for j in 0..dh {
                            dot += q[s_off + j] * ks[ki][s_off + j];
                        }
                        let sc = dot * scale;
                        if sc > lmax {
                            lmax = sc;
                        }
                        logits.push(sc);
                    }
                    let mut wsum = 0.0_f64;
                    for sc in &mut logits {
                        *sc = (*sc - lmax).exp();
                        wsum += *sc;
                    }
                    for (&ki, &w) in allowed_idx.iter().zip(logits.iter()) {
                        let wn = w / wsum;
                        for j in 0..dh {
                            ctx[s_off + j] += wn * vs[ki][s_off + j];
                        }
                    }
                }
                let proj = self.out_proj.forward_f64(&ctx);
                for j in 0..d {
                    tokens[t][j] = h[t][j] + proj[j];
                }
            }

            let nf = n_valid as f64;
            let mut mean = vec![0.0_f64; d];
            let mut max_p = vec![f64::NEG_INFINITY; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    mean[j] += tokens[t][j] / nf;
                    if tokens[t][j] > max_p[j] {
                        max_p[j] = tokens[t][j];
                    }
                }
            }
            let mut std_safe = vec![0.0_f64; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    let diff = tokens[t][j] - mean[j];
                    std_safe[j] += (diff * diff) / nf;
                }
            }
            for s in &mut std_safe {
                *s = (*s + 1e-6_f64).sqrt();
            }

            let inv_sqrt_l = 1.0 / nf.sqrt();
            let n_feat = c * k_bins;
            let mut log_power = vec![0.0_f64; n_feat];
            let mut unit_cos = vec![0.0_f64; n_feat];
            let mut unit_sin = vec![0.0_f64; n_feat];
            for ch in 0..c {
                for k in 0..k_bins {
                    let omega = std::f64::consts::PI * ((k + 1) as f64) / (k_bins as f64);
                    let mut ck = 0.0_f64;
                    let mut sk = 0.0_f64;
                    for t in 0..len {
                        if !valid[t] {
                            continue;
                        }
                        let angle = omega * (t as f64);
                        ck += clean[t][ch] * angle.cos();
                        sk += clean[t][ch] * angle.sin();
                    }
                    ck *= inv_sqrt_l;
                    sk *= inv_sqrt_l;
                    let pwr = ck * ck + sk * sk;
                    let amp = (pwr + 1e-6_f64).sqrt();
                    let idx = ch * k_bins + k;
                    log_power[idx] = pwr.ln_1p();
                    unit_cos[idx] = ck / amp;
                    unit_sin[idx] = sk / amp;
                }
            }

            pooled[0..d].copy_from_slice(&mean);
            pooled[d..2 * d].copy_from_slice(&std_safe);
            pooled[2 * d..3 * d].copy_from_slice(&max_p);
            pooled[3 * d..3 * d + n_feat].copy_from_slice(&log_power);
            pooled[3 * d + n_feat..3 * d + 2 * n_feat].copy_from_slice(&unit_cos);
            pooled[3 * d + 2 * n_feat..3 * d + 3 * n_feat].copy_from_slice(&unit_sin);
            pooled[3 * d + spectral_dim] = nf.ln();
            pooled[3 * d + spectral_dim + 1] = inv_sqrt_l;
        }
        let r0: Vec<f64> = self
            .rho0
            .forward_f64(&pooled)
            .into_iter()
            .map(|x| x / (1.0 + (-x).exp()))
            .collect();
        self.rho1.forward_f64(&r0)
    }

    /// Intrinsic CPU `f32` encoding of a variable-length sequence for `ParityEvidence` calibration.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn forward_cpu_f32(&self, seq: &[Vec<f32>]) -> Vec<f32> {
        let len = seq.len();
        let c = self.input_channels;
        let d = self.d_model;
        let k_bins = self.n_freq_bins;
        let spectral_dim = 3 * c * k_bins;
        let mut pooled = vec![0.0_f32; 3 * d + spectral_dim + 2];

        let mut valid = vec![false; len];
        let mut clean = vec![vec![0.0_f32; c]; len];
        let mut n_valid = 0_usize;
        for t in 0..len {
            if seq[t].len() == c && seq[t].iter().all(|v| v.is_finite()) {
                valid[t] = true;
                clean[t].copy_from_slice(&seq[t]);
                n_valid += 1;
            }
        }

        if n_valid > 0 {
            let conv_in: Vec<Vec<f32>> = if self.use_fnse_lags {
                (0..len)
                    .map(|t| {
                        let mut row = vec![0.0_f32; 3 * c];
                        row[..c].copy_from_slice(&clean[t]);
                        if t > 0 && valid[t] && valid[t - 1] {
                            for ch in 0..c {
                                row[c + ch] = clean[t][ch] - clean[t - 1][ch];
                                row[2 * c + ch] = clean[t][ch] * clean[t - 1][ch];
                            }
                        }
                        row
                    })
                    .collect()
            } else {
                clean.clone()
            };

            let h0 = self.conv0.forward_masked_silu_f32(&conv_in, &valid);
            let h = self.conv1.forward_masked_silu_f32(&h0, &valid);

            let total_k = self.n_sinks + len;
            let nh = self.n_heads;
            let dh = d / nh;
            let scale = 1.0_f32 / (dh as f32).sqrt();

            let mut kv_in = Vec::with_capacity(total_k);
            for s in 0..self.n_sinks {
                kv_in.push(
                    self.sink_tokens[s * d..(s + 1) * d]
                        .iter()
                        .map(|&v| v as f32)
                        .collect(),
                );
            }
            for ht in &h {
                kv_in.push(ht.clone());
            }
            let ks: Vec<Vec<f32>> = kv_in.iter().map(|r| self.k_proj.forward_f32(r)).collect();
            let vs: Vec<Vec<f32>> = kv_in.iter().map(|r| self.v_proj.forward_f32(r)).collect();

            let mut tokens = vec![vec![0.0_f32; d]; len];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                let q = self.q_proj.forward_f32(&h[t]);
                let mut ctx = vec![0.0_f32; d];
                for hd in 0..nh {
                    let s_off = hd * dh;
                    let mut allowed_idx =
                        Vec::with_capacity(self.n_sinks + 2 * self.window_half + 1);
                    for s in 0..self.n_sinks {
                        allowed_idx.push(s);
                    }
                    let lo = t.saturating_sub(self.window_half);
                    let hi = (t + self.window_half + 1).min(len);
                    for s in lo..hi {
                        if valid[s] {
                            allowed_idx.push(self.n_sinks + s);
                        }
                    }
                    let mut lmax = f32::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(allowed_idx.len());
                    for &ki in &allowed_idx {
                        let mut dot = 0.0_f32;
                        for j in 0..dh {
                            dot += q[s_off + j] * ks[ki][s_off + j];
                        }
                        let sc = dot * scale;
                        if sc > lmax {
                            lmax = sc;
                        }
                        logits.push(sc);
                    }
                    let mut wsum = 0.0_f32;
                    for sc in &mut logits {
                        *sc = (*sc - lmax).exp();
                        wsum += *sc;
                    }
                    for (&ki, &w) in allowed_idx.iter().zip(logits.iter()) {
                        let wn = w / wsum;
                        for j in 0..dh {
                            ctx[s_off + j] += wn * vs[ki][s_off + j];
                        }
                    }
                }
                let proj = self.out_proj.forward_f32(&ctx);
                for j in 0..d {
                    tokens[t][j] = h[t][j] + proj[j];
                }
            }

            let nf = n_valid as f32;
            let mut mean = vec![0.0_f32; d];
            let mut max_p = vec![f32::NEG_INFINITY; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    mean[j] += tokens[t][j];
                    if tokens[t][j] > max_p[j] {
                        max_p[j] = tokens[t][j];
                    }
                }
            }
            for m in &mut mean {
                *m /= nf;
            }
            let mut std_safe = vec![0.0_f32; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    let diff = tokens[t][j] - mean[j];
                    std_safe[j] += diff * diff;
                }
            }
            for s in &mut std_safe {
                *s = (*s / nf + 1e-6_f32).sqrt();
            }

            let inv_sqrt_l = 1.0_f32 / nf.sqrt();
            let n_feat = c * k_bins;
            let mut log_power = vec![0.0_f32; n_feat];
            let mut unit_cos = vec![0.0_f32; n_feat];
            let mut unit_sin = vec![0.0_f32; n_feat];
            for ch in 0..c {
                for k in 0..k_bins {
                    let omega = std::f64::consts::PI * ((k + 1) as f64) / (k_bins as f64);
                    let mut ck = 0.0_f32;
                    let mut sk = 0.0_f32;
                    for t in 0..len {
                        if !valid[t] {
                            continue;
                        }
                        let angle = omega * (t as f64);
                        ck += clean[t][ch] * (angle.cos() as f32);
                        sk += clean[t][ch] * (angle.sin() as f32);
                    }
                    ck *= inv_sqrt_l;
                    sk *= inv_sqrt_l;
                    let pwr = ck * ck + sk * sk;
                    let amp = (pwr + 1e-6_f32).sqrt();
                    let idx = ch * k_bins + k;
                    log_power[idx] = pwr.ln_1p();
                    unit_cos[idx] = ck / amp;
                    unit_sin[idx] = sk / amp;
                }
            }

            pooled[0..d].copy_from_slice(&mean);
            pooled[d..2 * d].copy_from_slice(&std_safe);
            pooled[2 * d..3 * d].copy_from_slice(&max_p);
            pooled[3 * d..3 * d + n_feat].copy_from_slice(&log_power);
            pooled[3 * d + n_feat..3 * d + 2 * n_feat].copy_from_slice(&unit_cos);
            pooled[3 * d + 2 * n_feat..3 * d + 3 * n_feat].copy_from_slice(&unit_sin);
            pooled[3 * d + spectral_dim] = nf.ln();
            pooled[3 * d + spectral_dim + 1] = inv_sqrt_l;
        }
        let r0: Vec<f32> = self
            .rho0
            .forward_f32(&pooled)
            .into_iter()
            .map(|x| x / (1.0_f32 + (-x).exp()))
            .collect();
        self.rho1.forward_f32(&r0)
    }

    /// Serialize encoder weights into backend-free `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::new();
        self.conv0.push_blobs("encoder.seq.conv0", &mut blobs);
        self.conv1.push_blobs("encoder.seq.conv1", &mut blobs);
        blobs.push(NamedTensorBlob {
            name: "encoder.seq.sink_tokens".to_owned(),
            shape: vec![self.n_sinks, self.d_model],
            data: self.sink_tokens.clone(),
        });
        self.q_proj.push_blobs("encoder.seq.q_proj", &mut blobs);
        self.k_proj.push_blobs("encoder.seq.k_proj", &mut blobs);
        self.v_proj.push_blobs("encoder.seq.v_proj", &mut blobs);
        self.out_proj.push_blobs("encoder.seq.out_proj", &mut blobs);
        self.rho0.push_blobs("encoder.seq.rho0", &mut blobs);
        self.rho1.push_blobs("encoder.seq.rho1", &mut blobs);
        blobs
    }
}

// ============================================================================
// ExportedStructuredEncoder / ExportedStructuredPosterior / ExportedPosterior
// ============================================================================

/// Backend-free CPU `f64` structured observation encoder inside [`ExportedStructuredPosterior`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedStructuredEncoder {
    SetTransformer(CpuSetTransformerSnapshot),
    SpectralSequence(CpuSpectralSequenceSnapshot),
}

impl ExportedStructuredEncoder {
    /// Output embedding dimension conditioned into the downstream flow core.
    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        match self {
            Self::SetTransformer(enc) => enc.embed_dim,
            Self::SpectralSequence(enc) => enc.embed_dim,
        }
    }

    /// Human-readable encoder kind tag for CLI/binding diagnostics.
    #[must_use]
    pub const fn kind_label(&self) -> &'static str {
        match self {
            Self::SetTransformer(_) => "SetTransformer",
            Self::SpectralSequence(_) => "SpectralSequence",
        }
    }

    /// Observation schema corresponding to this structured encoder.
    #[must_use]
    pub const fn observation_schema(&self, obs_dim: usize) -> ObservationSchema {
        match self {
            Self::SetTransformer(_) => ObservationSchema::ExchangeableSet { item_dim: obs_dim },
            Self::SpectralSequence(_) => ObservationSchema::Sequence1D { channels: obs_dim },
        }
    }

    /// Fail-closed structural and finiteness validation.
    ///
    /// # Errors
    /// Returns [`SbiError`] if encoder dimensions or parameters are invalid.
    pub fn validate(&self, obs_dim: usize) -> Result<(), SbiError> {
        match self {
            Self::SetTransformer(enc) => enc.validate(obs_dim),
            Self::SpectralSequence(enc) => enc.validate(obs_dim),
        }
    }

    /// Pure-Rust CPU `f64` forward pass over scaled structured observation rows.
    #[must_use]
    pub fn forward_f64(&self, scaled_rows: &[Vec<f64>]) -> Vec<f64> {
        match self {
            Self::SetTransformer(enc) => enc.forward_f64(scaled_rows),
            Self::SpectralSequence(enc) => enc.forward_f64(scaled_rows),
        }
    }
}

/// Complete backend-free CPU `f64` structured (`ExchangeableSet` / `Sequence1D`) posterior snapshot
/// embedded inside `.numsbi/v1` `GraphIr`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedStructuredPosterior {
    pub param_dim: usize,
    pub obs_dim: usize,
    pub bounds: Vec<SupportBoundSpec>,
    pub scaler: IsotropicRmsScaler,
    pub stage0: Stage0MarginalTransport,
    pub encoder: ExportedStructuredEncoder,
    pub flow: ExportedFlowCore,
}

/// Sample an ensemble member index proportionally to strictly positive weights.
///
/// # Errors
/// Returns [`SbiError`] if no strictly positive finite weight exists.
pub fn pick_positive_weight_member(
    weights: &[f64],
    rng: &mut Substream,
) -> Result<usize, SbiError> {
    let w_sum: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return Err(SbiError::InvalidConfig {
            detail: "ensemble stack_weights must have finite positive sum".to_owned(),
        });
    }
    let u = rng.uniform_f64() * w_sum;
    let mut cdf = 0.0_f64;
    let mut chosen =
        weights
            .iter()
            .rposition(|&w| w > 0.0)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "no positive stack weight available".to_owned(),
            })?;
    for (mi, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        cdf += w;
        if u < cdf {
            chosen = mi;
            break;
        }
    }
    Ok(chosen)
}

impl ExportedStructuredPosterior {
    /// Fail-closed structural, SPD, encoder, and flow validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, bound, scaler, Stage-0, encoder, or flow field is invalid.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.param_dim == 0 || self.obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ExportedStructuredPosterior requires param_dim/obs_dim >= 1 (got {}/{})",
                    self.param_dim, self.obs_dim
                ),
            });
        }
        if self.bounds.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: self.bounds.len(),
            });
        }
        for (j, &b) in self.bounds.iter().enumerate() {
            if !b.is_valid() {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid support bound at coord {j}: {b:?}"),
                });
            }
        }
        if self.scaler.mean.len() != self.obs_dim || self.scaler.scale.len() != self.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "scaler length mismatch: mean={} scale={} expected obs_dim={}",
                    self.scaler.mean.len(),
                    self.scaler.scale.len(),
                    self.obs_dim
                ),
            });
        }
        if !self.scaler.mean.iter().all(|v| v.is_finite())
            || !self.scaler.scale.iter().all(|&s| s.is_finite() && s > 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: "scaler mean/scale must be finite with scale > 0".to_owned(),
            });
        }
        self.stage0.validate(self.param_dim)?;
        self.encoder.validate(self.obs_dim)?;
        let cond_dim = self.encoder.embed_dim();
        match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != cond_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "GmmRqs dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, cond_dim
                        ),
                    });
                }
                snap.validate()?;
            }
            ExportedFlowCore::GmmRqsEnsemble(ens) => {
                ens.validate(self.param_dim, cond_dim)?;
            }
            ExportedFlowCore::DualCouplingEnsemble(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != cond_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "DualCouplingEnsemble dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, cond_dim
                        ),
                    });
                }
                snap.validate()?;
            }
        }
        Ok(())
    }

    /// Observation schema (`ExchangeableSet` or `Sequence1D`) accepted by this structured posterior.
    #[must_use]
    pub const fn observation_schema(&self) -> ObservationSchema {
        self.encoder.observation_schema(self.obs_dim)
    }

    /// Human-readable encoder kind label (`SetTransformer` or `SpectralSequence`).
    #[must_use]
    pub const fn encoder_kind_label(&self) -> &'static str {
        self.encoder.kind_label()
    }

    /// Human-readable flow core kind label.
    #[must_use]
    pub const fn flow_kind_label(&self) -> &'static str {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => "GmmRqs",
            ExportedFlowCore::GmmRqsEnsemble(_) => "GmmRqsEnsemble",
            ExportedFlowCore::DualCouplingEnsemble(_) => "DualCouplingEnsemble",
        }
    }

    /// Number of flow ensemble members.
    #[must_use]
    pub fn n_members(&self) -> usize {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => 1,
            ExportedFlowCore::GmmRqsEnsemble(e) => e.members.len(),
            ExportedFlowCore::DualCouplingEnsemble(e) => e.members.len(),
        }
    }

    /// Ensemble stacking weights.
    #[must_use]
    pub fn stack_weights(&self) -> Vec<f64> {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => vec![1.0],
            ExportedFlowCore::GmmRqsEnsemble(e) => e.stack_weights.clone(),
            ExportedFlowCore::DualCouplingEnsemble(e) => e.stack_weights.clone(),
        }
    }

    /// Check whether `theta` lies strictly inside all coordinate supports.
    #[must_use]
    pub fn is_in_strict_support(&self, theta: &[f64]) -> bool {
        theta.len() == self.param_dim
            && self
                .bounds
                .iter()
                .zip(theta.iter())
                .all(|(&b, &t)| b.is_in_strict_support(t))
    }

    /// Check a flat batch of query points `[n_points, param_dim]` for support-boundary saturation
    /// on in-support points, returning the number of strict out-of-support points.
    ///
    /// # Errors
    /// Returns [`SbiError`] (`NUMSBI_SUPPORT_SATURATION`) if any in-support query saturates the
    /// support chart, or on length mismatch / overflow.
    pub fn check_no_support_saturation(
        &self,
        flat_thetas: &[f64],
        n_points: usize,
    ) -> Result<usize, SbiError> {
        let d = self.param_dim;
        let expected_len = n_points
            .checked_mul(d)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("query batch size overflow ({n_points} * {d})"),
            })?;
        if flat_thetas.len() != expected_len {
            return Err(SbiError::DimensionMismatch {
                expected: expected_len,
                actual: flat_thetas.len(),
            });
        }
        let mut saturation_count = 0_usize;
        let mut out_of_support_count = 0_usize;
        for i in 0..n_points {
            let th = &flat_thetas[i * d..(i + 1) * d];
            if self.is_in_strict_support(th) {
                match support_forward_vec(&self.bounds, th, false) {
                    Some((u, ld))
                        if ld.is_finite()
                            && self
                                .bounds
                                .iter()
                                .zip(u.iter())
                                .all(|(&b, &uj)| !is_bound_saturated_u(b, uj)) => {}
                    _ => saturation_count += 1,
                }
            } else {
                out_of_support_count += 1;
            }
        }
        if saturation_count > 0 {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{n_points} in-support query point(s) saturated the parameter support chart boundary"
                ),
            });
        }
        Ok(out_of_support_count)
    }

    /// Encode a structured observation (`&[Vec<f64>]`) into the conditioning embedding `ctx`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on empty observation, row width mismatch, or non-finite entries.
    pub fn encode_structured_f64(&self, obs_rows: &[Vec<f64>]) -> Result<Vec<f64>, SbiError> {
        if obs_rows.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "structured observation cannot be empty".to_owned(),
            });
        }
        let mut scaled = Vec::with_capacity(obs_rows.len());
        for (row_idx, row) in obs_rows.iter().enumerate() {
            if row.len() != self.obs_dim {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "structured observation row {row_idx} length mismatch: expected {}, got {}",
                        self.obs_dim,
                        row.len()
                    ),
                });
            }
            if !row.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite entry in structured observation row {row_idx}"),
                });
            }
            let scaled_row = self.scaler.transform_row(row);
            if !scaled_row.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite scaled entry in structured observation row {row_idx}"
                    ),
                });
            }
            scaled.push(scaled_row);
        }
        let ctx = self.encoder.forward_f64(&scaled);
        if !ctx.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite structured encoder embedding".to_owned(),
            });
        }
        Ok(ctx)
    }

    /// Evaluate fail-closed CPU `f64` normalized `log q(theta | ctx)` using a pre-encoded
    /// structured conditioning vector `ctx` (from [`Self::encode_structured_f64`]) on an already
    /// validated posterior snapshot.
    ///
    /// Use this in batch `log_prob` loops to avoid re-validating weights and re-running the
    /// structured encoder for every query point.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, non-finite inputs, support saturation on an
    /// in-support query, or non-finite intermediate density values.
    pub fn log_prob_with_ctx_checked_f64(
        &self,
        theta: &[f64],
        ctx: &[f64],
    ) -> Result<f64, SbiError> {
        if theta.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: theta.len(),
            });
        }
        let expected_ctx = self.encoder.embed_dim();
        if ctx.len() != expected_ctx {
            return Err(SbiError::DimensionMismatch {
                expected: expected_ctx,
                actual: ctx.len(),
            });
        }
        if !theta.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail:
                    "NUMSBI_NUMERICAL_FAILURE: non-finite theta in log_prob_with_ctx_checked_f64"
                        .to_owned(),
            });
        }
        if !ctx.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail:
                    "NUMSBI_NUMERICAL_FAILURE: non-finite ctx in log_prob_with_ctx_checked_f64"
                        .to_owned(),
            });
        }
        if !self.is_in_strict_support(theta) {
            return Ok(f64::NEG_INFINITY);
        }
        let (u, ld_sup) = match support_forward_vec(&self.bounds, theta, false) {
            Some((u, ld))
                if ld.is_finite()
                    && self
                        .bounds
                        .iter()
                        .zip(u.iter())
                        .all(|(&b, &uj)| !is_bound_saturated_u(b, uj)) =>
            {
                (u, ld)
            }
            _ => {
                return Err(SbiError::NumericalFailure {
                    detail: "NUMSBI_SUPPORT_SATURATION: in-support query saturated the parameter support chart boundary"
                        .to_owned(),
                });
            }
        };
        let (z, ld_stage0) = self.stage0.whiten_f64(&u)?;
        if !ld_stage0.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: non-finite stage0 log_det_whiten".to_owned(),
            });
        }
        let lp_z = match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => snap.log_prob_u_f64(&z, ctx),
            ExportedFlowCore::GmmRqsEnsemble(ens) => ens.log_prob_u_f64(&z, ctx),
            ExportedFlowCore::DualCouplingEnsemble(snap) => {
                snap.log_prob_z_checked_f64(&z, ctx)?
            }
        };
        let total = lp_z + ld_stage0 + ld_sup;
        if !lp_z.is_finite() || !total.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_NUMERICAL_FAILURE: non-finite structured log_prob ({total}) for in-support query"
                ),
            });
        }
        Ok(total)
    }

    /// Fail-closed CPU `f64` normalized `log q(theta | obs_rows)` distinguishing strict
    /// out-of-support points (`Ok(-inf)`) from support saturation (`NUMSBI_SUPPORT_SATURATION`)
    /// and numerical/config failures (`Err(...)`).
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid snapshot, wrong dimensions, non-finite inputs, support
    /// saturation on an in-support query, or non-finite intermediate density values.
    pub fn log_prob_structured_checked_f64(
        &self,
        theta: &[f64],
        obs_rows: &[Vec<f64>],
    ) -> Result<f64, SbiError> {
        self.validate()?;
        let ctx = self.encode_structured_f64(obs_rows)?;
        self.log_prob_with_ctx_checked_f64(theta, &ctx)
    }

    /// Exact pure-Rust CPU `f64` normalized `log q(theta | obs_rows)` for `ExchangeableSet` / `Sequence1D`.
    /// Returns `-inf` on invalid lengths, non-finite inputs, numerical overflow, or out-of-support `theta`.
    #[must_use]
    pub fn log_prob_structured_f64(&self, theta: &[f64], obs_rows: &[Vec<f64>]) -> f64 {
        match self.log_prob_structured_checked_f64(theta, obs_rows) {
            Ok(v) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }

    /// Exact pure-Rust CPU `f64` posterior sampling `theta ~ q(theta | obs_rows)` for structured modalities.
    ///
    /// # Errors
    /// Returns [`SbiError`] if snapshot validation fails, `obs_rows` is malformed/non-finite,
    /// or sampling encounters numerical failure.
    pub fn sample_structured_f64(
        &self,
        obs_rows: &[Vec<f64>],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        self.validate()?;
        let ctx = self.encode_structured_f64(obs_rows)?;
        let mut draws = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let z = match &self.flow {
                ExportedFlowCore::GmmRqs(snap) => snap.sample_u_f64(&ctx, rng),
                ExportedFlowCore::GmmRqsEnsemble(ens) => {
                    let chosen = pick_positive_weight_member(&ens.stack_weights, rng)?;
                    ens.members[chosen].sample_u_f64(&ctx, rng)
                }
                ExportedFlowCore::DualCouplingEnsemble(snap) => snap.sample_z_f64(&ctx, rng),
            };
            if !z.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite latent sample in ExportedStructuredPosterior".to_owned(),
                });
            }
            let (u, _) = self.stage0.unwhiten_f64(&z)?;
            let th = support_inverse_vec(&self.bounds, &u);
            if !th.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite parameter draw in ExportedStructuredPosterior".to_owned(),
                });
            }
            draws.push(th);
        }
        Ok(draws)
    }
}

/// Unified pure-Rust CPU `f64` `GraphIr` posterior decoded from `.numsbi/v1`.
#[derive(Clone, Debug, PartialEq)]
pub enum ExportedPosterior {
    Dense(Box<ExportedDensePosterior>),
    Structured(Box<ExportedStructuredPosterior>),
}

impl ExportedPosterior {
    /// Borrow the dense posterior variant, if applicable.
    #[must_use]
    pub fn as_dense(&self) -> Option<&ExportedDensePosterior> {
        match self {
            Self::Dense(p) => Some(p.as_ref()),
            Self::Structured(_) => None,
        }
    }

    /// Borrow the structured posterior variant, if applicable.
    #[must_use]
    pub fn as_structured(&self) -> Option<&ExportedStructuredPosterior> {
        match self {
            Self::Structured(p) => Some(p.as_ref()),
            Self::Dense(_) => None,
        }
    }

    /// Evaluate dense `log q(theta | y)`; returns `-inf` for structured posteriors.
    #[must_use]
    pub fn log_prob_theta_f64(&self, theta: &[f64], y: &[f64]) -> f64 {
        match self {
            Self::Dense(p) => p.log_prob_theta_f64(theta, y),
            Self::Structured(_) => f64::NEG_INFINITY,
        }
    }

    /// Sample from dense `q(theta | y)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] for structured posteriors or invalid observations.
    pub fn sample_theta_f64(
        &self,
        y: &[f64],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        match self {
            Self::Dense(p) => p.sample_theta_f64(y, n_draws, rng),
            Self::Structured(_) => Err(SbiError::InvalidConfig {
                detail: "sample_theta_f64 requires a dense posterior; use sample_structured_f64"
                    .to_owned(),
            }),
        }
    }

    /// Evaluate structured `log q(theta | obs_rows)`; returns `-inf` for dense posteriors.
    #[must_use]
    pub fn log_prob_structured_f64(&self, theta: &[f64], obs_rows: &[Vec<f64>]) -> f64 {
        match self {
            Self::Structured(p) => p.log_prob_structured_f64(theta, obs_rows),
            Self::Dense(_) => f64::NEG_INFINITY,
        }
    }

    /// Sample from structured `q(theta | obs_rows)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] for dense posteriors or invalid structured observations.
    pub fn sample_structured_f64(
        &self,
        obs_rows: &[Vec<f64>],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        match self {
            Self::Structured(p) => p.sample_structured_f64(obs_rows, n_draws, rng),
            Self::Dense(_) => Err(SbiError::InvalidConfig {
                detail:
                    "sample_structured_f64 requires a structured posterior; use sample_theta_f64"
                        .to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::*;
    use crate::prism::artifact_v1::{
        ArtifactCapability, ArtifactPayloadV1, CouplingVisitSpec, GpuArchTier, GradParityReceipt,
        GraphTopologyKind, NUMSBI_SCHEMA_V1, NumsbiArtifactV1, NumsbiProvenanceV1, ParityEvidence,
        TrainBackendKind, TrainPrecisionMode, TypedGraphIrArtifact,
    };
    use crate::prism::graph_ir_dense::{
        CpuCompactMlpMember, CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot,
        CpuDualCouplingMemberSnapshot, CpuLinearMember,
    };

    fn zero_lin(in_dim: usize, out_dim: usize) -> CpuLinearMember {
        CpuLinearMember {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    fn zero_set_lin(in_dim: usize, out_dim: usize) -> CpuSetLinear {
        CpuSetLinear {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    fn zero_seq_lin(in_dim: usize, out_dim: usize) -> CpuSeqLinear {
        CpuSeqLinear {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    fn demo_dual_flow(dim: usize, cond_dim: usize) -> ExportedFlowCore {
        let blk = CpuDualCouplingBlockMember {
            act_log_scale: vec![0.0; dim],
            act_bias: vec![0.0; dim],
            perm_fwd: (0..dim).rev().collect(),
            perm_inv: (0..dim).rev().collect(),
            d1: dim / 2,
            d2: dim - dim / 2,
            net1: CpuCompactMlpMember {
                fc1: zero_lin(dim / 2 + cond_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2 * (dim - dim / 2)),
            },
            net2: CpuCompactMlpMember {
                fc1: zero_lin(dim - dim / 2 + cond_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2 * (dim / 2)),
            },
        };
        ExportedFlowCore::DualCouplingEnsemble(CpuDualCouplingEnsembleSnapshot {
            dim,
            cond_dim,
            stack_weights: vec![1.0],
            members: vec![CpuDualCouplingMemberSnapshot {
                blocks: vec![blk],
                mobius: None,
                low_rank_base: None,
            }],
        })
    }

    fn demo_set_encoder(item_dim: usize, embed_dim: usize) -> CpuSetTransformerSnapshot {
        let h = 4;
        let k = 2;
        let mut phi0 = zero_set_lin(item_dim, h);
        for (idx, w) in phi0.weight.iter_mut().enumerate() {
            *w = 0.25 * (f64::from(u32::try_from(idx % 5).unwrap()) - 2.0);
        }
        let mut phi1 = zero_set_lin(h, h);
        for i in 0..h {
            phi1.weight[i * h + i] = 0.5;
        }
        let mut rho0 = zero_set_lin((4 + k) * h + 2, h);
        for i in 0..h {
            rho0.weight[i * h + i] = 0.5;
        }
        let mut rho1 = zero_set_lin(h, embed_dim);
        for i in 0..embed_dim.min(h) {
            rho1.weight[i * embed_dim + i] = 1.0;
        }
        CpuSetTransformerSnapshot {
            item_dim,
            embed_dim,
            hidden_dim: h,
            n_pma_heads: k,
            use_goat_sink: true,
            use_reliability_logit: true,
            phi0,
            phi1,
            sab_blocks: Vec::new(),
            pma_keys: zero_set_lin(h, k),
            reliability_gate: zero_set_lin(h, k),
            goat_sink_logits: vec![0.0; k],
            v_norm_gain: vec![1.0; h],
            rho0,
            rho1,
        }
    }

    fn demo_seq_encoder(channels: usize, embed_dim: usize) -> CpuSpectralSequenceSnapshot {
        let d = 4;
        let k_bins = 3;
        let conv_in = 3 * channels;
        let spectral_dim = 3 * channels * k_bins;
        let pooled_dim = 3 * d + spectral_dim + 2;
        CpuSpectralSequenceSnapshot {
            input_channels: channels,
            d_model: d,
            n_heads: 2,
            window_half: 2,
            n_sinks: 1,
            n_freq_bins: k_bins,
            embed_dim,
            use_fnse_lags: true,
            conv0: CpuSeqConv1d {
                in_ch: conv_in,
                out_ch: d,
                kernel_size: 3,
                weight: vec![0.1; d * conv_in * 3],
                bias: vec![0.0; d],
            },
            conv1: CpuSeqConv1d {
                in_ch: d,
                out_ch: d,
                kernel_size: 3,
                weight: vec![0.05; d * d * 3],
                bias: vec![0.0; d],
            },
            sink_tokens: vec![0.0; d],
            q_proj: zero_seq_lin(d, d),
            k_proj: zero_seq_lin(d, d),
            v_proj: zero_seq_lin(d, d),
            out_proj: zero_seq_lin(d, d),
            rho0: zero_seq_lin(pooled_dim, d),
            rho1: zero_seq_lin(d, embed_dim),
        }
    }

    fn wrap_graph_ir(post: &ExportedStructuredPosterior) -> NumsbiArtifactV1 {
        NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: "structured-test".to_owned(),
                model_id: "demo-structured-2d".to_owned(),
                simulator_version: "v1".to_owned(),
                backend: TrainBackendKind::BurnWgpuVulkan,
                arch: GpuArchTier::NvidiaSm120Blackwell,
                precision: TrainPrecisionMode::NativeF32,
                burn_ge_023: false,
                cuda_tf32_opt_out: false,
                shared_autotune_cache: false,
                capability: ArtifactCapability::NormalizedPosterior,
                support_charts_fitted_in_f64: true,
                calibration_computed_in_f64: true,
                parity_evidence: ParityEvidence::LogDensity {
                    n_probe: 64,
                    n_nonfinite: 0,
                    median_nats: 1e-4,
                    p90_nats: 2e-4,
                    max_nats: 4e-4,
                    cpu32_median_nats: 1e-4,
                    cpu32_p90_nats: 2e-4,
                },
                grad_receipt: GradParityReceipt {
                    driver_build_id: "burn-0.22.1-wgpu".to_owned(),
                    op_families_checked: true,
                    full_batch_checked: true,
                    n_nonfinite: 0,
                    max_rel_err: 1e-4,
                },
            },
            payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
                topology: GraphTopologyKind::GmmCouplingFlow,
                param_dim: post.param_dim,
                causal_edges: Vec::new(),
                coupling_visits: vec![
                    CouplingVisitSpec {
                        mask: vec![false, true],
                        edges: vec![(0, 1)],
                    },
                    CouplingVisitSpec {
                        mask: vec![true, false],
                        edges: vec![(1, 0)],
                    },
                ],
                required_inversion_depth: 2,
                inversion_depth_executed: 2,
                config_json: serde_json::to_string(post).unwrap(),
                tensors: vec![NamedTensorBlob {
                    name: "ensemble.stack_weights".to_owned(),
                    shape: vec![1],
                    data: vec![1.0],
                }],
            }),
        }
    }

    #[test]
    fn stage0_marginal_transport_roundtrip_and_tamper_guards() {
        let rows = vec![
            vec![0.1, -0.3],
            vec![0.5, 0.2],
            vec![-0.4, 0.7],
            vec![0.9, -0.1],
            vec![-0.2, 0.4],
        ];
        let tr = Stage0MarginalTransport::fit_train_only(&rows, 1e-4).unwrap();
        tr.validate(2).unwrap();
        let u = [0.25, -0.15];
        let (z, ld_fwd) = tr.whiten_f64(&u).unwrap();
        let (rec, ld_inv) = tr.unwhiten_f64(&z).unwrap();
        assert!((ld_fwd + ld_inv).abs() < 1e-12);
        for (a, b) in u.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // Forged log_det_whiten fails closed
        let mut forged = tr.clone();
        forged.log_det_whiten += 1.0;
        assert!(forged.validate(2).is_err());

        // Overflow dimension fails closed
        let mut huge = tr;
        huge.param_dim = usize::MAX;
        assert!(huge.validate(usize::MAX).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn structured_set_and_sequence_graph_ir_roundtrip_saturation_and_permutation_invariance() {
        let stage0 = Stage0MarginalTransport {
            param_dim: 2,
            mean_u: vec![0.0, 0.0],
            chol_lower: vec![1.0, 0.0, 0.0, 1.0],
            log_det_whiten: 0.0,
        };
        let scaler = IsotropicRmsScaler {
            mean: vec![0.0, 0.0],
            scale: vec![1.0, 1.0],
            used_isotropic: true,
            max_to_median_std_ratio: 1.0,
        };

        // 1. ExchangeableSet (SetTransformer)
        let set_post = ExportedStructuredPosterior {
            param_dim: 2,
            obs_dim: 2,
            bounds: vec![
                SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
                SupportBoundSpec::Unbounded,
            ],
            scaler: scaler.clone(),
            stage0: stage0.clone(),
            encoder: ExportedStructuredEncoder::SetTransformer(demo_set_encoder(2, 4)),
            flow: demo_dual_flow(2, 4),
        };
        set_post.validate().unwrap();
        let art_set = wrap_graph_ir(&set_post);
        art_set.verify_contract().unwrap();
        let decoded = ExportedPosterior::Structured(Box::new(set_post));
        let loaded = decoded.as_structured().expect("must dispatch Structured");
        assert_eq!(loaded.encoder_kind_label(), "SetTransformer");
        assert_eq!(
            loaded.observation_schema(),
            ObservationSchema::ExchangeableSet { item_dim: 2 }
        );

        let obs_a = vec![vec![0.1, -0.2], vec![0.4, 0.3], vec![-0.5, 0.7]];
        let obs_b = vec![vec![-0.5, 0.7], vec![0.1, -0.2], vec![0.4, 0.3]];
        let lp_a = loaded
            .log_prob_structured_checked_f64(&[0.5, 0.1], &obs_a)
            .unwrap();
        let lp_b = loaded
            .log_prob_structured_checked_f64(&[0.5, 0.1], &obs_b)
            .unwrap();
        assert!(lp_a.is_finite());
        assert!(
            (lp_a - lp_b).abs() < 1e-12,
            "SetTransformer must be permutation invariant"
        );

        // Out-of-support returns Ok(-inf); saturated in-support returns NUMSBI_SUPPORT_SATURATION
        assert_eq!(
            loaded
                .log_prob_structured_checked_f64(&[-0.1, 0.0], &obs_a)
                .unwrap(),
            f64::NEG_INFINITY
        );
        let sat_err = loaded
            .log_prob_structured_checked_f64(&[1e-300, 0.0], &obs_a)
            .unwrap_err();
        assert!(sat_err.to_string().contains("NUMSBI_SUPPORT_SATURATION"));
        assert!(
            loaded
                .check_no_support_saturation(&[1e-300, 0.0], 1)
                .is_err()
        );
        assert_eq!(
            loaded
                .check_no_support_saturation(&[0.5, 0.0, -0.2, 0.0], 2)
                .unwrap(),
            1
        );

        let mut rng = Substream::new(2027, PhaseDomain::Production, 1, 0);
        let draws = loaded.sample_structured_f64(&obs_a, 8, &mut rng).unwrap();
        assert_eq!(draws.len(), 8);
        assert!(
            draws
                .iter()
                .all(|d| d.len() == 2 && d[0] > 0.0 && d[0] < 1.0 && d[1].is_finite())
        );

        // 2. Sequence1D (SpectralSequence)
        let spectral_post = ExportedStructuredPosterior {
            param_dim: 2,
            obs_dim: 2,
            bounds: vec![
                SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
                SupportBoundSpec::Unbounded,
            ],
            scaler,
            stage0,
            encoder: ExportedStructuredEncoder::SpectralSequence(demo_seq_encoder(2, 4)),
            flow: demo_dual_flow(2, 4),
        };
        spectral_post.validate().unwrap();
        let spectral_art = wrap_graph_ir(&spectral_post);
        spectral_art.verify_contract().unwrap();
        let decoded_seq = ExportedPosterior::Structured(Box::new(spectral_post));
        let loaded_seq = decoded_seq
            .as_structured()
            .expect("must dispatch Structured");
        assert_eq!(loaded_seq.encoder_kind_label(), "SpectralSequence");
        assert_eq!(
            loaded_seq.observation_schema(),
            ObservationSchema::Sequence1D { channels: 2 }
        );
        let lp_seq = loaded_seq
            .log_prob_structured_checked_f64(&[0.4, -0.2], &obs_a)
            .unwrap();
        assert!(lp_seq.is_finite());
        let ctx_seq = loaded_seq.encode_structured_f64(&obs_a).unwrap();
        let lp_seq_cached = loaded_seq
            .log_prob_with_ctx_checked_f64(&[0.4, -0.2], &ctx_seq)
            .unwrap();
        assert_eq!(lp_seq.to_bits(), lp_seq_cached.to_bits());
        let seq_draws = loaded_seq
            .sample_structured_f64(&obs_a, 6, &mut rng)
            .unwrap();
        assert_eq!(seq_draws.len(), 6);

        // Scaled observation overflow (tiny scaler scale -> +/-inf) must fail closed, never silently mask to zeros
        let mut tiny_scale_post = loaded_seq.clone();
        tiny_scale_post.scaler.scale = vec![1e-308, 1.0];
        let overflow_err = tiny_scale_post
            .encode_structured_f64(&[vec![1e20, 0.1]])
            .unwrap_err();
        assert!(
            overflow_err
                .to_string()
                .contains("NUMSBI_NUMERICAL_FAILURE")
        );
    }
}
