//! End-to-end joint Burn GPU training for structured observation modalities
//! (`GpuSbiObsModality::ExchangeableSet` via `SetTransformerEncoder::frontier_full_sab` and
//! `GpuSbiObsModality::Sequence1D` via `SpectralSequenceEncoder`) with `1/M` shared-encoder
//! gradient scaling (`scale_shared_context_grad`), `.numsbi/v1` export, and pure-Rust CPU `f64`
//! reload & parity verification.

use std::time::Instant;

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::{
    ArtifactCapability, ArtifactPayloadV1, GraphTopologyKind, NUMSBI_MIN_PROBE_COUNT,
    NUMSBI_SCHEMA_V1, NamedTensorBlob, NumsbiArtifactV1, NumsbiProvenanceV1, TrainBackendKind,
    TrainPrecisionMode, TypedGraphIrArtifact,
};

use crate::arch_router::{
    GpuSbiArchitecturePlan, GpuSbiEncoderPlan, GpuSbiFlowPlan, GpuSbiObsModality,
    GpuSbiRoutingRequest, select_gpu_sbi_architecture,
};
use crate::batched_ensemble::{
    BatchedDualCouplingConfig, BatchedDualCouplingEnsemble, IsotropicRmsScaler,
    fit_log_score_stacking_weights_f64, scale_shared_context_grad,
};
use crate::gmm_coupling::{BatchedRqsCouplingEnsemble, GmmCouplingConfig};
use crate::parity::{build_grad_parity_receipt, build_log_density_parity_evidence};
use crate::set_transformer::{SetTransformerConfig, SetTransformerEncoder, bucket_set_len};
use crate::spectral_seq::{SpectralSequenceConfig, SpectralSequenceEncoder};
use crate::stage0_transport::Stage0MarginalTransport;
use crate::trainer::{
    CpuRqsEnsembleF32Ext, CpuRqsEnsembleSnapshot, ExportedFlowCore, ExportedPosterior,
    ExportedStructuredEncoder, ExportedStructuredPosterior, ExportedStructuredPosteriorExt,
    FitExportOutput, FitExportReport, HeldoutEvalMetrics, TrainDataset, TrainOptions, cosine_lr,
    energy_score, measure_op_vjp_parity, support_forward_vec,
};

/// Joint `SetTransformerEncoder` + `BatchedRqsCouplingEnsemble` (`ExchangeableSet`, `D <= 6`).
#[derive(Module, Debug)]
struct JointSetRqs {
    encoder: SetTransformerEncoder,
    flow: BatchedRqsCouplingEnsemble,
    num_members: usize,
}

impl JointSetRqs {
    fn log_prob_members_train(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = scale_shared_context_grad(self.encoder.forward(obs, mask), self.num_members);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_members_eval(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = self.encoder.forward(obs, mask);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_stacked(
        &self,
        z: Tensor<2>,
        obs: Tensor<3>,
        mask: Tensor<2>,
        weights: &[f32],
    ) -> Tensor<1> {
        let ctx = self.encoder.forward(obs, mask);
        self.flow.log_prob_stacked(z, ctx, weights)
    }
}

/// Joint `SetTransformerEncoder` + `BatchedDualCouplingEnsemble` (`ExchangeableSet`, `D >= 7`).
#[derive(Module, Debug)]
struct JointSetDual {
    encoder: SetTransformerEncoder,
    flow: BatchedDualCouplingEnsemble,
    num_members: usize,
}

impl JointSetDual {
    fn log_prob_members_train(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = scale_shared_context_grad(self.encoder.forward(obs, mask), self.num_members);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_members_eval(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = self.encoder.forward(obs, mask);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_stacked(
        &self,
        z: Tensor<2>,
        obs: Tensor<3>,
        mask: Tensor<2>,
        weights: &[f32],
    ) -> Tensor<1> {
        let ctx = self.encoder.forward(obs, mask);
        self.flow.log_prob_stacked(z, ctx, weights)
    }
}

/// Joint `SpectralSequenceEncoder` + `BatchedRqsCouplingEnsemble` (`Sequence1D`, `D <= 6`).
#[derive(Module, Debug)]
struct JointSeqRqs {
    encoder: SpectralSequenceEncoder,
    flow: BatchedRqsCouplingEnsemble,
    num_members: usize,
}

impl JointSeqRqs {
    fn log_prob_members_train(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = scale_shared_context_grad(self.encoder.forward(obs, mask), self.num_members);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_members_eval(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = self.encoder.forward(obs, mask);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_stacked(
        &self,
        z: Tensor<2>,
        obs: Tensor<3>,
        mask: Tensor<2>,
        weights: &[f32],
    ) -> Tensor<1> {
        let ctx = self.encoder.forward(obs, mask);
        self.flow.log_prob_stacked(z, ctx, weights)
    }
}

/// Joint `SpectralSequenceEncoder` + `BatchedDualCouplingEnsemble` (`Sequence1D`, `D >= 7`).
#[derive(Module, Debug)]
struct JointSeqDual {
    encoder: SpectralSequenceEncoder,
    flow: BatchedDualCouplingEnsemble,
    num_members: usize,
}

impl JointSeqDual {
    fn log_prob_members_train(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = scale_shared_context_grad(self.encoder.forward(obs, mask), self.num_members);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_members_eval(&self, z_m: Tensor<3>, obs: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let ctx = self.encoder.forward(obs, mask);
        let [batch, d_ctx] = ctx.dims();
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, d_ctx]);
        self.flow.log_prob_members(z_m, ctx_m)
    }

    fn log_prob_stacked(
        &self,
        z: Tensor<2>,
        obs: Tensor<3>,
        mask: Tensor<2>,
        weights: &[f32],
    ) -> Tensor<1> {
        let ctx = self.encoder.forward(obs, mask);
        self.flow.log_prob_stacked(z, ctx, weights)
    }
}

/// Pack variable-length structured observations `[N][L_i][D_feat]` into fixed-shape padded tensors
/// `(obs_dev: [N, L_pad, D_feat], mask_dev: [N, L_pad], pad_len)`.
///
/// Rounds `max_len` up to a multiple of 32 (capped at `>= 16` via [`bucket_set_len`] for tiny sets)
/// so sequence length stays static per packed split bucket without wasting quadratic `O(L^2)`
/// attention memory (e.g. `L=320` stays `320` instead of jumping to `512`).
fn pack_structured_to_device(
    obs_list: &[Vec<Vec<f64>>],
    feat_dim: usize,
    ad_dev: &Device,
) -> (Tensor<3>, Tensor<2>, usize) {
    let n = obs_list.len();
    let max_len = obs_list.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let bucket_len = if max_len <= 64 {
        bucket_set_len(max_len)
    } else {
        max_len.div_ceil(32) * 32
    };
    let mut flat_obs = vec![0.0_f32; n * bucket_len * feat_dim];
    let mut flat_mask = vec![0.0_f32; n * bucket_len];
    for (i, seq) in obs_list.iter().enumerate() {
        for (t, row) in seq.iter().enumerate() {
            let base = (i * bucket_len + t) * feat_dim;
            for (c, &v) in row.iter().enumerate() {
                flat_obs[base + c] = v as f32;
            }
            flat_mask[i * bucket_len + t] = 1.0_f32;
        }
    }
    let obs_t =
        Tensor::<1>::from_floats(flat_obs.as_slice(), ad_dev).reshape([n, bucket_len, feat_dim]);
    let mask_t = Tensor::<1>::from_floats(flat_mask.as_slice(), ad_dev).reshape([n, bucket_len]);
    (obs_t, mask_t, bucket_len)
}

fn uniform_ens_score(mat: &[Vec<f64>], n_val: usize) -> f64 {
    let m = mat.len();
    let log_inv_m = -(m as f64).ln();
    let mut sum = 0.0_f64;
    for i in 0..n_val {
        let mut m_max = f64::NEG_INFINITY;
        for row in mat {
            m_max = m_max.max(row[i]);
        }
        let s: f64 = mat.iter().map(|row| (row[i] - m_max).exp()).sum();
        sum += m_max + s.ln() + log_inv_m;
    }
    sum / (n_val as f64)
}

fn stacked_ens_score(mat: &[Vec<f64>], stack_w: &[f64], n_val: usize) -> f64 {
    let w_sum: f64 = stack_w.iter().sum();
    (0..n_val)
        .map(|i| {
            let terms: Vec<f64> = mat
                .iter()
                .zip(stack_w.iter())
                .map(|(row, &w)| {
                    if w <= 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        (w / w_sum).ln() + row[i]
                    }
                })
                .collect();
            log_sum_exp(&terms)
        })
        .sum::<f64>()
        / (n_val as f64)
}

/// Evaluate chunked validation matrix `[M, N_val]` without blowing up VRAM on large `L_bucket`.
fn eval_val_mat_chunked(
    n_val: usize,
    num_members: usize,
    chunk_size: usize,
    tz_val_all: &Tensor<2>,
    obs_val_all: &Tensor<3>,
    mask_val_all: &Tensor<2>,
    eval_chunk: impl Fn(Tensor<3>, Tensor<3>, Tensor<2>) -> Tensor<2>,
) -> Vec<Vec<f64>> {
    let [_, d] = tz_val_all.dims();
    let [_, l, feat] = obs_val_all.dims();
    let mut mat = vec![vec![0.0_f64; n_val]; num_members];
    let mut start = 0;
    while start < n_val {
        let end = (start + chunk_size).min(n_val);
        let c = end - start;
        let tz_m = tz_val_all
            .clone()
            .slice([start..end, 0..d])
            .unsqueeze_dim::<3>(0)
            .expand([num_members, c, d]);
        let obs_c = obs_val_all.clone().slice([start..end, 0..l, 0..feat]);
        let mask_c = mask_val_all.clone().slice([start..end, 0..l]);
        let flat: Vec<f32> = eval_chunk(tz_m, obs_c, mask_c)
            .into_data()
            .try_to_vec()
            .unwrap();
        for mi in 0..num_members {
            for j in 0..c {
                mat[mi][start + j] = f64::from(flat[mi * c + j]);
            }
        }
        start = end;
    }
    mat
}

/// Evaluate chunked stacked probe log-densities `[n_probe]` without exceeding `chunk_size` VRAM.
fn eval_probe_chunked(
    n_probe: usize,
    chunk_size: usize,
    tz_all: &Tensor<2>,
    obs_all: &Tensor<3>,
    mask_all: &Tensor<2>,
    eval_chunk: impl Fn(Tensor<2>, Tensor<3>, Tensor<2>) -> Tensor<1>,
) -> Vec<f64> {
    let [_, d] = tz_all.dims();
    let [_, l, feat] = obs_all.dims();
    let mut out = Vec::with_capacity(n_probe);
    let mut start = 0;
    while start < n_probe {
        let end = (start + chunk_size).min(n_probe);
        let tz_c = tz_all.clone().slice([start..end, 0..d]);
        let obs_c = obs_all.clone().slice([start..end, 0..l, 0..feat]);
        let mask_c = mask_all.clone().slice([start..end, 0..l]);
        let vals: Vec<f32> = eval_chunk(tz_c, obs_c, mask_c)
            .into_data()
            .try_to_vec()
            .unwrap();
        out.extend(vals.into_iter().map(f64::from));
        start = end;
    }
    out
}

/// Measure full-batch input `z` VJP AND joint (encoder + flow) parameter VJP parity vs CPU `f64` FD.
#[allow(clippy::too_many_arguments)]
fn measure_structured_vjp_parity(
    ad_dev: &Device,
    z_probe: &[Vec<f64>],
    obs_probe: &[Vec<Vec<f64>>],
    feat_dim: usize,
    gpu_eval: impl Fn(Tensor<2>, Tensor<3>, Tensor<2>) -> Tensor<1>,
    extract_param_grads: impl Fn(&burn::tensor::Gradients) -> Vec<f64>,
    cpu64_eval: impl Fn(&[f64], &[Vec<f64>]) -> f64,
    cpu64_param_fd: impl Fn(&[Vec<f64>], &[Vec<Vec<f64>>]) -> Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let n = z_probe.len().min(4);
    let d = z_probe[0].len();
    let z_flat: Vec<f32> = z_probe[..n]
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let tz = Tensor::<1>::from_floats(z_flat.as_slice(), ad_dev)
        .reshape([n, d])
        .require_grad();
    let (obs_t, mask_t, _) = pack_structured_to_device(&obs_probe[..n], feat_dim, ad_dev);
    let lp = gpu_eval(tz.clone(), obs_t, mask_t);
    let grads = lp.sum().backward();
    let g_gpu: Vec<f32> = tz.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
    let g_param_gpu = extract_param_grads(&grads);
    let g_param_ref = cpu64_param_fd(&z_probe[..n], &obs_probe[..n]);
    assert_eq!(
        g_param_gpu.len(),
        g_param_ref.len(),
        "structured parameter VJP parity length mismatch"
    );

    let eps = 1e-5_f64;
    let mut out_gpu = Vec::with_capacity(n * d + g_param_gpu.len());
    let mut out_ref = Vec::with_capacity(n * d + g_param_ref.len());
    for i in 0..n {
        let mut zp = z_probe[i].clone();
        let mut zm = z_probe[i].clone();
        for j in 0..d {
            let orig = z_probe[i][j];
            zp[j] = orig + eps;
            zm[j] = orig - eps;
            let fd =
                (cpu64_eval(&zp, &obs_probe[i]) - cpu64_eval(&zm, &obs_probe[i])) / (2.0 * eps);
            zp[j] = orig;
            zm[j] = orig;
            out_gpu.push(f64::from(g_gpu[i * d + j]));
            out_ref.push(fd);
        }
    }
    out_gpu.extend_from_slice(&g_param_gpu);
    out_ref.extend_from_slice(&g_param_ref);
    (out_gpu, out_ref)
}

/// Complete end-to-end trainer for `ExchangeableSet` and `Sequence1D` modalities.
#[allow(clippy::too_many_lines)]
pub(crate) fn fit_and_export_structured(
    dataset: &TrainDataset,
    opts: &TrainOptions,
    device: &Device,
) -> Result<FitExportOutput, SbiError> {
    let n_total = dataset.thetas.len();
    let ys_struct = dataset
        .ys_structured
        .as_ref()
        .ok_or_else(|| SbiError::InvalidConfig {
            detail: format!(
                "modality {:?} requires ys_structured to be populated",
                dataset.modality
            ),
        })?;
    if n_total < 80 || ys_struct.len() != n_total {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "fit_and_export requires >= 80 matched (theta, ys_structured) pairs, got thetas={n_total}, ys_structured={}",
                ys_struct.len()
            ),
        });
    }
    if dataset.param_dim < 2 || dataset.obs_dim < 1 || dataset.bounds.len() != dataset.param_dim {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "invalid dimensions: param_dim={}, obs_dim={}, bounds={}",
                dataset.param_dim,
                dataset.obs_dim,
                dataset.bounds.len()
            ),
        });
    }
    if opts.max_vram_mib < 256 {
        return Err(SbiError::InvalidConfig {
            detail: format!("max_vram_mib must be >= 256 MiB, got {}", opts.max_vram_mib),
        });
    }

    // Validate all training rows up front
    for (row_idx, (th, obs)) in dataset.thetas.iter().zip(ys_struct.iter()).enumerate() {
        if th.len() != dataset.param_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "training theta length mismatch at row {row_idx}: expected {}, got {}",
                    dataset.param_dim,
                    th.len()
                ),
            });
        }
        if obs.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: format!("empty structured observation at training row {row_idx}"),
            });
        }
        for (t, item) in obs.iter().enumerate() {
            if item.len() != dataset.obs_dim {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "training structured observation row {row_idx} step {t} dim mismatch: expected {}, got {}",
                        dataset.obs_dim,
                        item.len()
                    ),
                });
            }
            if !item.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "non-finite structured observation at training row {row_idx} step {t}"
                    ),
                });
            }
        }
    }

    // Validate optional held-out test set up front
    match (&dataset.test_thetas, &dataset.test_ys_structured) {
        (Some(tt), Some(ty)) => {
            if tt.len() != ty.len() {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "held-out structured test length mismatch: test_thetas={}, test_ys_structured={}",
                        tt.len(),
                        ty.len()
                    ),
                });
            }
            for (row_idx, (th, obs)) in tt.iter().zip(ty.iter()).enumerate() {
                if th.len() != dataset.param_dim || obs.is_empty() {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "held-out structured test row {row_idx} invalid theta len ({}) or empty obs",
                            th.len()
                        ),
                    });
                }
                if !th.iter().all(|v| v.is_finite()) {
                    return Err(SbiError::NumericalFailure {
                        detail: format!("non-finite held-out theta at row {row_idx}"),
                    });
                }
                for (t, item) in obs.iter().enumerate() {
                    if item.len() != dataset.obs_dim {
                        return Err(SbiError::InvalidConfig {
                            detail: format!(
                                "held-out structured test row {row_idx} step {t} dim mismatch"
                            ),
                        });
                    }
                    if !item.iter().all(|v| v.is_finite()) {
                        return Err(SbiError::NumericalFailure {
                            detail: format!(
                                "non-finite held-out structured observation at row {row_idx} step {t}"
                            ),
                        });
                    }
                }
            }
        }
        (None, None) => {}
        _ => {
            return Err(SbiError::InvalidConfig {
                detail: "test_thetas and test_ys_structured must either both be present or both be omitted".to_owned(),
            });
        }
    }

    if dataset.spatial_grid.is_some() {
        return Err(SbiError::InvalidConfig {
            detail: "spatial_grid is only supported for GpuSbiObsModality::Dense".to_owned(),
        });
    }

    let mut plan: GpuSbiArchitecturePlan = select_gpu_sbi_architecture(GpuSbiRoutingRequest {
        theta_dim: dataset.param_dim,
        n_sim: n_total,
        modality: dataset.modality,
        max_vram_mib: opts.max_vram_mib,
        spatial_grid: None,
    });

    // 1) Deterministic 90/10 split + CPU f64 support, per-item/step IsotropicRmsScaler, marginal Stage-0
    let mut split_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5350_4C54, 0);
    let mut perm: Vec<usize> = (0..n_total).collect();
    for i in (1..n_total).rev() {
        let j = (split_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64)) as usize;
        perm.swap(i, j);
    }
    let n_val = (n_total / 10).max(16).min(n_total / 3);
    let idx_val = &perm[..n_val];
    let idx_tr = &perm[n_val..];
    let n_tr = idx_tr.len();

    let mut u_tr = Vec::with_capacity(n_tr);
    let mut all_tr_items = Vec::new();
    for &idx in idx_tr {
        let (u, _) =
            support_forward_vec(&dataset.bounds, &dataset.thetas[idx], true).ok_or_else(|| {
                SbiError::NumericalFailure {
                    detail: format!("non-finite or out-of-support training theta at row {idx}"),
                }
            })?;
        u_tr.push(u);
        for item in &ys_struct[idx] {
            all_tr_items.push(item.clone());
        }
    }

    let scaler = IsotropicRmsScaler::fit_train_only(&all_tr_items, 100.0);
    let stage0 = Stage0MarginalTransport::fit_train_only(&u_tr, 1e-4)?;

    let mut z_tr = Vec::with_capacity(n_tr);
    let mut obs_tr = Vec::with_capacity(n_tr);
    for (local_i, &idx) in idx_tr.iter().enumerate() {
        let (z, _) = stage0.whiten_f64(&u_tr[local_i])?;
        z_tr.push(z);
        obs_tr.push(
            ys_struct[idx]
                .iter()
                .map(|r| scaler.transform_row(r))
                .collect::<Vec<_>>(),
        );
    }

    let mut z_val = Vec::with_capacity(n_val);
    let mut obs_val = Vec::with_capacity(n_val);
    for &idx in idx_val {
        let (u, _) =
            support_forward_vec(&dataset.bounds, &dataset.thetas[idx], true).ok_or_else(|| {
                SbiError::NumericalFailure {
                    detail: format!("non-finite or out-of-support validation theta at row {idx}"),
                }
            })?;
        let (z, _) = stage0.whiten_f64(&u)?;
        z_val.push(z);
        obs_val.push(
            ys_struct[idx]
                .iter()
                .map(|r| scaler.transform_row(r))
                .collect::<Vec<_>>(),
        );
    }

    // Build deterministic n_probe = 64 parity probe set
    let n_probe = NUMSBI_MIN_PROBE_COUNT;
    let mut z_probe = Vec::with_capacity(n_probe);
    let mut obs_probe = Vec::with_capacity(n_probe);
    for i in 0..n_val.min(n_probe) {
        z_probe.push(z_val[i].clone());
        obs_probe.push(obs_val[i].clone());
    }
    for i in 0..n_probe.saturating_sub(z_probe.len()) {
        z_probe.push(z_tr[i].clone());
        obs_probe.push(obs_tr[i].clone());
    }

    let ad_dev = device.clone().autodiff();
    let t_start = Instant::now();

    let (obs_tr_dev, mask_tr_dev, bucket_tr) =
        pack_structured_to_device(&obs_tr, dataset.obs_dim, &ad_dev);
    let (obs_val_dev, mask_val_dev, _) =
        pack_structured_to_device(&obs_val, dataset.obs_dim, &ad_dev);
    let (obs_probe_dev, mask_probe_dev, _) =
        pack_structured_to_device(&obs_probe, dataset.obs_dim, &ad_dev);

    // Portable GPU batch size strictly respecting the <= 8 GB consumer-GPU VRAM ceiling:
    // Full-SAB attention scales as O(B * L^2), so cap B * L^2 <= 3.5e6 (e.g. L=320 -> bs<=32,
    // L=512 -> bs<=12) while keeping bs=128/256 for compact L<=64 sets/sequences.
    let sab_vram_cap = if dataset.modality == GpuSbiObsModality::ExchangeableSet {
        let vram_scale = (opts.max_vram_mib.min(8192) as f64) / 8192.0;
        let max_bl2 = (3_500_000.0 * vram_scale).max(262_144.0) as usize;
        let raw = (max_bl2 / (bucket_tr * bucket_tr).max(1)).clamp(8, 256);
        (raw / 8) * 8
    } else {
        256
    };
    let default_bs = if matches!(
        opts.backend,
        TrainBackendKind::BurnCuda
            | TrainBackendKind::BurnWgpuVulkan
            | TrainBackendKind::BurnWgpuMetal
    ) {
        let base_gpu_bs = if n_tr >= 2048 {
            plan.batch_size.max(256)
        } else {
            plan.batch_size.max(128)
        };
        base_gpu_bs.min(sab_vram_cap)
    } else {
        plan.batch_size.min(sab_vram_cap)
    };
    let bs = opts.batch_size.unwrap_or(default_bs).min(n_tr).max(1);
    plan.batch_size = bs;
    let eval_chunk = bs.clamp(8, 32);
    let steps_per_epoch = (n_tr / bs).max(1);
    let total_steps = opts.epochs.max(1) * steps_per_epoch;

    let z_tr_f32: Vec<f32> = z_tr
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let z_tr_dev =
        Tensor::<1>::from_floats(z_tr_f32.as_slice(), &ad_dev).reshape([n_tr, dataset.param_dim]);
    let z_val_f32: Vec<f32> = z_val
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let z_val_dev =
        Tensor::<1>::from_floats(z_val_f32.as_slice(), &ad_dev).reshape([n_val, dataset.param_dim]);
    let z_probe_f32: Vec<f32> = z_probe
        .iter()
        .flat_map(|r| r.iter().map(|&v| v as f32))
        .collect();
    let z_probe_dev = Tensor::<1>::from_floats(z_probe_f32.as_slice(), &ad_dev)
        .reshape([n_probe, dataset.param_dim]);
    let obs_probe_f32: Vec<Vec<Vec<f32>>> = obs_probe
        .iter()
        .map(|s| {
            s.iter()
                .map(|r| r.iter().map(|&v| v as f32).collect())
                .collect()
        })
        .collect();

    // 2) Dispatch across the 4 exact (Encoder x Flow) combinations with 1/M shared-encoder grad scaling
    let (
        topology,
        exported_encoder,
        flow_core,
        coupling_visits,
        req_depth,
        mut blobs,
        stack_weights,
        epochs_run,
        best_val_log_q,
        parity_ev,
        grad_receipt,
    ) = match (&plan.encoder, plan.flow.clone()) {
        (
            GpuSbiEncoderPlan::FrontierFullSabSet {
                n_sab_layers,
                n_sab_heads,
                hidden_dim,
                n_pma_heads,
                embed_dim,
                ..
            },
            GpuSbiFlowPlan::BatchedRqsSpline {
                num_members,
                depth,
                hidden_width,
                num_bins,
            },
        ) => {
            let lr = opts.learning_rate.unwrap_or(1.5e-3);
            let wd = opts.weight_decay.unwrap_or(1.0e-3);
            let enc_cfg = SetTransformerConfig {
                item_dim: dataset.obs_dim,
                hidden_dim: *hidden_dim,
                n_pma_heads: *n_pma_heads,
                embed_dim: *embed_dim,
                use_goat_sink: true,
                use_reliability_logit: true,
                n_sab_layers: *n_sab_layers,
                n_sab_heads: *n_sab_heads,
                sab_ffn_mult: 4,
            };
            let flow_cfg = GmmCouplingConfig {
                dim: dataset.param_dim,
                cond_dim: *embed_dim,
                n_blocks: depth,
                n_bins: num_bins,
                bound: 5.0,
                hidden_dim: hidden_width,
                n_components: 4,
                base_df: Some(7.0),
                epochs: opts.epochs,
                batch_size: bs,
                learning_rate: lr,
                weight_decay: wd,
                cautious_weight_decay: true,
            };
            let mut model = JointSetRqs {
                encoder: SetTransformerEncoder::new(&enc_cfg, &ad_dev),
                flow: BatchedRqsCouplingEnsemble::new(&flow_cfg, num_members, opts.seed, &ad_dev),
                num_members,
            };
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5345_5452, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let mut best_val = uniform_ens_score(
                &eval_val_mat_chunked(
                    n_val,
                    num_members,
                    eval_chunk,
                    &z_val_dev,
                    &obs_val_dev,
                    &mask_val_dev,
                    |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                ),
                n_val,
            );
            let mut best_model = model.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let ob = obs_tr_dev.clone().select(0, idx.clone());
                    let mk = mask_tr_dev.clone().select(0, idx);
                    let loss = model
                        .log_prob_members_train(tz_m, ob, mk)
                        .mean_dim(1)
                        .sum()
                        .neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &model);
                    model = optim.step(cosine_lr(lr, step_idx, total_steps), model, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(
                    &eval_val_mat_chunked(
                        n_val,
                        num_members,
                        eval_chunk,
                        &z_val_dev,
                        &obs_val_dev,
                        &mask_val_dev,
                        |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                    ),
                    n_val,
                );
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_model = model.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let val_mat = eval_val_mat_chunked(
                n_val,
                num_members,
                eval_chunk,
                &z_val_dev,
                &obs_val_dev,
                &mask_val_dev,
                |zm, ob, mk| best_model.log_prob_members_eval(zm, ob, mk),
            );
            let stack_w = fit_log_score_stacking_weights_f64(&val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let stacked_val = stacked_ens_score(&val_mat, &stack_w, n_val);

            let enc_snap = best_model.encoder.export_cpu_snapshot();
            let ens_snap = CpuRqsEnsembleSnapshot {
                members: best_model.flow.export_cpu_snapshots(),
                stack_weights: stack_w.clone(),
            };

            let gpu_lp = eval_probe_chunked(
                n_probe,
                eval_chunk,
                &z_probe_dev,
                &obs_probe_dev,
                &mask_probe_dev,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
            );
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c32 = enc_snap.forward_cpu_f32(&obs_probe_f32[i]);
                    ens_snap.log_prob_u_cpu_f32(
                        &z_probe_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &c32,
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c64 = enc_snap.forward_f64(&obs_probe[i]);
                    ens_snap.log_prob_u_f64(&z_probe[i], &c64)
                })
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let n_phi0_chk = enc_snap.phi0.bias.len().min(2);
            let n_enc_chk = enc_snap.rho1.bias.len().min(2);
            let l2_len = ens_snap.members[dom_mi].blocks[0].l2.bias.len();
            let n_l2_chk = l2_len.min(4);
            let (bat_g, bat_r) = measure_structured_vjp_parity(
                &ad_dev,
                &z_probe,
                &obs_probe,
                dataset.obs_dim,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_phi0_chk + n_enc_chk + n_l2_chk);
                    let g_phi0 = best_model
                        .encoder
                        .phi0_bias_grad_f64(grads)
                        .expect("missing set encoder phi0.bias grad");
                    let g_enc = best_model
                        .encoder
                        .rho1_bias_grad_f64(grads)
                        .expect("missing set encoder rho1.bias grad");
                    let g_l2 = best_model
                        .flow
                        .first_block_l2_bias_grad_f64(grads)
                        .expect("missing rqs blocks[0].l2.bias grad");
                    out.extend_from_slice(&g_phi0[..n_phi0_chk]);
                    out.extend_from_slice(&g_enc[..n_enc_chk]);
                    out.extend_from_slice(&g_l2[dom_mi * l2_len..dom_mi * l2_len + n_l2_chk]);
                    out
                },
                |z, obs| {
                    let c = enc_snap.forward_f64(obs);
                    ens_snap.log_prob_u_f64(z, &c)
                },
                |zs, obss| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_phi0_chk + n_enc_chk + n_l2_chk);
                    let mut e_mut = enc_snap.clone();
                    for k in 0..n_phi0_chk {
                        let orig = e_mut.phi0.bias[k];
                        e_mut.phi0.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.phi0.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.phi0.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_enc_chk {
                        let orig = e_mut.rho1.bias[k];
                        e_mut.rho1.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    let ctxs: Vec<Vec<f64>> =
                        obss.iter().map(|o| enc_snap.forward_f64(o)).collect();
                    let mut s_mut = ens_snap.clone();
                    for k in 0..n_l2_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].l2.bias[k];
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_u_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_u_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = ens_snap.members[0].coupling_visits();
            let req_depth = visits.len();
            let mut blobs = enc_snap.to_named_tensor_blobs();
            blobs.push(NamedTensorBlob {
                name: "ensemble.stack_weights".to_owned(),
                shape: vec![stack_w.len()],
                data: stack_w.clone(),
            });
            for (mi, mem) in ens_snap.members.iter().enumerate() {
                for mut b in mem.to_named_tensor_blobs() {
                    b.name = format!("m{mi}.{}", b.name);
                    blobs.push(b);
                }
            }
            (
                GraphTopologyKind::GmmCouplingFlow,
                ExportedStructuredEncoder::SetTransformer(enc_snap),
                ExportedFlowCore::GmmRqsEnsemble(ens_snap),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                stacked_val,
                parity_ev,
                grad_rec,
            )
        }
        (
            GpuSbiEncoderPlan::FrontierFullSabSet {
                n_sab_layers,
                n_sab_heads,
                hidden_dim,
                n_pma_heads,
                embed_dim,
                ..
            },
            GpuSbiFlowPlan::BatchedDualCoupling {
                num_members,
                depth,
                hidden_width,
                use_conformal_mobius,
                use_low_rank_base,
                low_rank_dim,
            },
        ) => {
            let lr = opts.learning_rate.unwrap_or(1.0e-3);
            let wd = opts.weight_decay.unwrap_or(3.0e-3);
            let eff_low_rank = if use_low_rank_base {
                low_rank_dim.min(dataset.param_dim)
            } else {
                0
            };
            let enc_cfg = SetTransformerConfig {
                item_dim: dataset.obs_dim,
                hidden_dim: *hidden_dim,
                n_pma_heads: *n_pma_heads,
                embed_dim: *embed_dim,
                use_goat_sink: true,
                use_reliability_logit: true,
                n_sab_layers: *n_sab_layers,
                n_sab_heads: *n_sab_heads,
                sab_ffn_mult: 4,
            };
            let flow_cfg = BatchedDualCouplingConfig {
                num_members,
                dim: dataset.param_dim,
                cond_dim: *embed_dim,
                depth,
                hidden_dim: hidden_width,
                seed: opts.seed,
                use_conformal_mobius,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: eff_low_rank,
            };
            let mut model = JointSetDual {
                encoder: SetTransformerEncoder::new(&enc_cfg, &ad_dev),
                flow: BatchedDualCouplingEnsemble::new(&flow_cfg, &ad_dev),
                num_members,
            };
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5345_5444, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let mut best_val = uniform_ens_score(
                &eval_val_mat_chunked(
                    n_val,
                    num_members,
                    eval_chunk,
                    &z_val_dev,
                    &obs_val_dev,
                    &mask_val_dev,
                    |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                ),
                n_val,
            );
            let mut best_model = model.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let ob = obs_tr_dev.clone().select(0, idx.clone());
                    let mk = mask_tr_dev.clone().select(0, idx);
                    let loss = model
                        .log_prob_members_train(tz_m, ob, mk)
                        .mean_dim(1)
                        .sum()
                        .neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &model);
                    model = optim.step(cosine_lr(lr, step_idx, total_steps), model, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(
                    &eval_val_mat_chunked(
                        n_val,
                        num_members,
                        eval_chunk,
                        &z_val_dev,
                        &obs_val_dev,
                        &mask_val_dev,
                        |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                    ),
                    n_val,
                );
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_model = model.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let val_mat = eval_val_mat_chunked(
                n_val,
                num_members,
                eval_chunk,
                &z_val_dev,
                &obs_val_dev,
                &mask_val_dev,
                |zm, ob, mk| best_model.log_prob_members_eval(zm, ob, mk),
            );
            let stack_w = fit_log_score_stacking_weights_f64(&val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let stacked_val = stacked_ens_score(&val_mat, &stack_w, n_val);

            let enc_snap = best_model.encoder.export_cpu_snapshot();
            let snap = best_model.flow.to_cpu_snapshot(stack_w.clone());

            let gpu_lp = eval_probe_chunked(
                n_probe,
                eval_chunk,
                &z_probe_dev,
                &obs_probe_dev,
                &mask_probe_dev,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
            );
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c32 = enc_snap.forward_cpu_f32(&obs_probe_f32[i]);
                    snap.log_prob_z_cpu_f32(
                        &z_probe_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &c32,
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c64 = enc_snap.forward_f64(&obs_probe[i]);
                    snap.log_prob_z_f64(&z_probe[i], &c64)
                })
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let d_param = dataset.param_dim;
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let n_phi0_chk = enc_snap.phi0.bias.len().min(2);
            let n_enc_chk = enc_snap.rho1.bias.len().min(2);
            let n_act_chk = d_param.min(4);
            let (bat_g, bat_r) = measure_structured_vjp_parity(
                &ad_dev,
                &z_probe,
                &obs_probe,
                dataset.obs_dim,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_phi0_chk + n_enc_chk + n_act_chk);
                    let g_phi0 = best_model
                        .encoder
                        .phi0_bias_grad_f64(grads)
                        .expect("missing set encoder phi0.bias grad");
                    let g_enc = best_model
                        .encoder
                        .rho1_bias_grad_f64(grads)
                        .expect("missing set encoder rho1.bias grad");
                    let g_act = best_model
                        .flow
                        .first_actnorm_bias_grad_f64(grads)
                        .expect("missing dual acts[0].bias grad");
                    out.extend_from_slice(&g_phi0[..n_phi0_chk]);
                    out.extend_from_slice(&g_enc[..n_enc_chk]);
                    out.extend_from_slice(&g_act[dom_mi * d_param..dom_mi * d_param + n_act_chk]);
                    out
                },
                |z, obs| {
                    let c = enc_snap.forward_f64(obs);
                    snap.log_prob_z_f64(z, &c)
                },
                |zs, obss| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_phi0_chk + n_enc_chk + n_act_chk);
                    let mut e_mut = enc_snap.clone();
                    for k in 0..n_phi0_chk {
                        let orig = e_mut.phi0.bias[k];
                        e_mut.phi0.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.phi0.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.phi0.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_enc_chk {
                        let orig = e_mut.rho1.bias[k];
                        e_mut.rho1.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    let ctxs: Vec<Vec<f64>> =
                        obss.iter().map(|o| enc_snap.forward_f64(o)).collect();
                    let mut s_mut = snap.clone();
                    for j in 0..n_act_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].act_bias[j];
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_z_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_z_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = snap.coupling_visits();
            let req_depth = visits.len();
            let mut blobs = enc_snap.to_named_tensor_blobs();
            blobs.extend(snap.to_named_tensor_blobs());
            (
                GraphTopologyKind::GmmCouplingFlow,
                ExportedStructuredEncoder::SetTransformer(enc_snap),
                ExportedFlowCore::DualCouplingEnsemble(snap),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                stacked_val,
                parity_ev,
                grad_rec,
            )
        }
        (
            GpuSbiEncoderPlan::SpectralSequence {
                d_model,
                n_heads,
                window_size,
                n_sinks,
                n_freq_bins,
                embed_dim,
                use_fnse_lags,
                ..
            },
            GpuSbiFlowPlan::BatchedRqsSpline {
                num_members,
                depth,
                hidden_width,
                num_bins,
            },
        ) => {
            let lr = opts.learning_rate.unwrap_or(1.5e-3);
            let wd = opts.weight_decay.unwrap_or(1.0e-3);
            let enc_cfg = SpectralSequenceConfig {
                input_channels: dataset.obs_dim,
                d_model: *d_model,
                n_heads: *n_heads,
                kernel_size: 5,
                window_size: *window_size,
                n_sinks: *n_sinks,
                n_freq_bins: *n_freq_bins,
                embed_dim: *embed_dim,
                use_fnse_lags: *use_fnse_lags,
            };
            let flow_cfg = GmmCouplingConfig {
                dim: dataset.param_dim,
                cond_dim: *embed_dim,
                n_blocks: depth,
                n_bins: num_bins,
                bound: 5.0,
                hidden_dim: hidden_width,
                n_components: 4,
                base_df: Some(7.0),
                epochs: opts.epochs,
                batch_size: bs,
                learning_rate: lr,
                weight_decay: wd,
                cautious_weight_decay: true,
            };
            let mut model = JointSeqRqs {
                encoder: SpectralSequenceEncoder::new(&enc_cfg, &ad_dev),
                flow: BatchedRqsCouplingEnsemble::new(&flow_cfg, num_members, opts.seed, &ad_dev),
                num_members,
            };
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5345_5152, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let mut best_val = uniform_ens_score(
                &eval_val_mat_chunked(
                    n_val,
                    num_members,
                    eval_chunk,
                    &z_val_dev,
                    &obs_val_dev,
                    &mask_val_dev,
                    |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                ),
                n_val,
            );
            let mut best_model = model.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let ob = obs_tr_dev.clone().select(0, idx.clone());
                    let mk = mask_tr_dev.clone().select(0, idx);
                    let loss = model
                        .log_prob_members_train(tz_m, ob, mk)
                        .mean_dim(1)
                        .sum()
                        .neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &model);
                    model = optim.step(cosine_lr(lr, step_idx, total_steps), model, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(
                    &eval_val_mat_chunked(
                        n_val,
                        num_members,
                        eval_chunk,
                        &z_val_dev,
                        &obs_val_dev,
                        &mask_val_dev,
                        |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                    ),
                    n_val,
                );
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_model = model.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let val_mat = eval_val_mat_chunked(
                n_val,
                num_members,
                eval_chunk,
                &z_val_dev,
                &obs_val_dev,
                &mask_val_dev,
                |zm, ob, mk| best_model.log_prob_members_eval(zm, ob, mk),
            );
            let stack_w = fit_log_score_stacking_weights_f64(&val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let stacked_val = stacked_ens_score(&val_mat, &stack_w, n_val);

            let enc_snap = best_model.encoder.export_cpu_snapshot();
            let ens_snap = CpuRqsEnsembleSnapshot {
                members: best_model.flow.export_cpu_snapshots(),
                stack_weights: stack_w.clone(),
            };

            let gpu_lp = eval_probe_chunked(
                n_probe,
                eval_chunk,
                &z_probe_dev,
                &obs_probe_dev,
                &mask_probe_dev,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
            );
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c32 = enc_snap.forward_cpu_f32(&obs_probe_f32[i]);
                    ens_snap.log_prob_u_cpu_f32(
                        &z_probe_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &c32,
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c64 = enc_snap.forward_f64(&obs_probe[i]);
                    ens_snap.log_prob_u_f64(&z_probe[i], &c64)
                })
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let n_conv0_chk = enc_snap.conv0.bias.len().min(2);
            let n_enc_chk = enc_snap.rho1.bias.len().min(2);
            let l2_len = ens_snap.members[dom_mi].blocks[0].l2.bias.len();
            let n_l2_chk = l2_len.min(4);
            let (bat_g, bat_r) = measure_structured_vjp_parity(
                &ad_dev,
                &z_probe,
                &obs_probe,
                dataset.obs_dim,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_conv0_chk + n_enc_chk + n_l2_chk);
                    let g_conv0 = best_model
                        .encoder
                        .conv0_bias_grad_f64(grads)
                        .expect("missing seq encoder conv0.bias grad");
                    let g_enc = best_model
                        .encoder
                        .rho1_bias_grad_f64(grads)
                        .expect("missing seq encoder rho1.bias grad");
                    let g_l2 = best_model
                        .flow
                        .first_block_l2_bias_grad_f64(grads)
                        .expect("missing rqs blocks[0].l2.bias grad");
                    out.extend_from_slice(&g_conv0[..n_conv0_chk]);
                    out.extend_from_slice(&g_enc[..n_enc_chk]);
                    out.extend_from_slice(&g_l2[dom_mi * l2_len..dom_mi * l2_len + n_l2_chk]);
                    out
                },
                |z, obs| {
                    let c = enc_snap.forward_f64(obs);
                    ens_snap.log_prob_u_f64(z, &c)
                },
                |zs, obss| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_conv0_chk + n_enc_chk + n_l2_chk);
                    let mut e_mut = enc_snap.clone();
                    for k in 0..n_conv0_chk {
                        let orig = e_mut.conv0.bias[k];
                        e_mut.conv0.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.conv0.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.conv0.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_enc_chk {
                        let orig = e_mut.rho1.bias[k];
                        e_mut.rho1.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| ens_snap.log_prob_u_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    let ctxs: Vec<Vec<f64>> =
                        obss.iter().map(|o| enc_snap.forward_f64(o)).collect();
                    let mut s_mut = ens_snap.clone();
                    for k in 0..n_l2_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].l2.bias[k];
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_u_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_u_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].l2.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = ens_snap.members[0].coupling_visits();
            let req_depth = visits.len();
            let mut blobs = enc_snap.to_named_tensor_blobs();
            blobs.push(NamedTensorBlob {
                name: "ensemble.stack_weights".to_owned(),
                shape: vec![stack_w.len()],
                data: stack_w.clone(),
            });
            for (mi, mem) in ens_snap.members.iter().enumerate() {
                for mut b in mem.to_named_tensor_blobs() {
                    b.name = format!("m{mi}.{}", b.name);
                    blobs.push(b);
                }
            }
            (
                GraphTopologyKind::GmmCouplingFlow,
                ExportedStructuredEncoder::SpectralSequence(enc_snap),
                ExportedFlowCore::GmmRqsEnsemble(ens_snap),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                stacked_val,
                parity_ev,
                grad_rec,
            )
        }
        (
            GpuSbiEncoderPlan::SpectralSequence {
                d_model,
                n_heads,
                window_size,
                n_sinks,
                n_freq_bins,
                embed_dim,
                use_fnse_lags,
                ..
            },
            GpuSbiFlowPlan::BatchedDualCoupling {
                num_members,
                depth,
                hidden_width,
                use_conformal_mobius,
                use_low_rank_base,
                low_rank_dim,
            },
        ) => {
            let lr = opts.learning_rate.unwrap_or(1.0e-3);
            let wd = opts.weight_decay.unwrap_or(3.0e-3);
            let eff_low_rank = if use_low_rank_base {
                low_rank_dim.min(dataset.param_dim)
            } else {
                0
            };
            let enc_cfg = SpectralSequenceConfig {
                input_channels: dataset.obs_dim,
                d_model: *d_model,
                n_heads: *n_heads,
                kernel_size: 5,
                window_size: *window_size,
                n_sinks: *n_sinks,
                n_freq_bins: *n_freq_bins,
                embed_dim: *embed_dim,
                use_fnse_lags: *use_fnse_lags,
            };
            let flow_cfg = BatchedDualCouplingConfig {
                num_members,
                dim: dataset.param_dim,
                cond_dim: *embed_dim,
                depth,
                hidden_dim: hidden_width,
                seed: opts.seed,
                use_conformal_mobius,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: eff_low_rank,
            };
            let mut model = JointSeqDual {
                encoder: SpectralSequenceEncoder::new(&enc_cfg, &ad_dev),
                flow: BatchedDualCouplingEnsemble::new(&flow_cfg, &ad_dev),
                num_members,
            };
            let mut optim = AdamWConfig::new()
                .with_weight_decay(wd)
                .with_cautious_weight_decay(true)
                .init();
            let mut step_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x5345_5144, 0);
            let mut order: Vec<usize> = (0..n_tr).collect();

            let mut best_val = uniform_ens_score(
                &eval_val_mat_chunked(
                    n_val,
                    num_members,
                    eval_chunk,
                    &z_val_dev,
                    &obs_val_dev,
                    &mask_val_dev,
                    |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                ),
                n_val,
            );
            let mut best_model = model.clone();
            let mut no_improve = 0_usize;
            let mut step_idx = 0_usize;
            let mut epochs_done = 0_usize;

            for ep in 0..opts.epochs {
                for i in (1..n_tr).rev() {
                    let j = (step_rng.uniform_f64().clamp(0.0, 1.0 - 1e-12) * ((i + 1) as f64))
                        as usize;
                    order.swap(i, j);
                }
                let order_i32: Vec<i32> = order.iter().map(|&v| v as i32).collect();
                let order_dev =
                    Tensor::<1, Int>::from_data(TensorData::new(order_i32, [n_tr]), &ad_dev);
                for blk in 0..steps_per_epoch {
                    let idx = order_dev.clone().slice(blk * bs..(blk + 1) * bs);
                    let tz_m = z_tr_dev
                        .clone()
                        .select(0, idx.clone())
                        .unsqueeze_dim::<3>(0)
                        .expand([num_members, bs, dataset.param_dim]);
                    let ob = obs_tr_dev.clone().select(0, idx.clone());
                    let mk = mask_tr_dev.clone().select(0, idx);
                    let loss = model
                        .log_prob_members_train(tz_m, ob, mk)
                        .mean_dim(1)
                        .sum()
                        .neg();
                    let grads = GradientsParams::from_grads(loss.backward(), &model);
                    model = optim.step(cosine_lr(lr, step_idx, total_steps), model, grads);
                    step_idx += 1;
                }
                epochs_done = ep + 1;
                let v = uniform_ens_score(
                    &eval_val_mat_chunked(
                        n_val,
                        num_members,
                        eval_chunk,
                        &z_val_dev,
                        &obs_val_dev,
                        &mask_val_dev,
                        |zm, ob, mk| model.log_prob_members_eval(zm, ob, mk),
                    ),
                    n_val,
                );
                if v.is_finite() && v > best_val + 1e-4 {
                    best_val = v;
                    best_model = model.clone();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if no_improve >= opts.patience {
                        break;
                    }
                }
            }

            let val_mat = eval_val_mat_chunked(
                n_val,
                num_members,
                eval_chunk,
                &z_val_dev,
                &obs_val_dev,
                &mask_val_dev,
                |zm, ob, mk| best_model.log_prob_members_eval(zm, ob, mk),
            );
            let stack_w = fit_log_score_stacking_weights_f64(&val_mat, 100);
            let stack_w_f32: Vec<f32> = stack_w.iter().map(|&w| w as f32).collect();
            let stacked_val = stacked_ens_score(&val_mat, &stack_w, n_val);

            let enc_snap = best_model.encoder.export_cpu_snapshot();
            let snap = best_model.flow.to_cpu_snapshot(stack_w.clone());

            let gpu_lp = eval_probe_chunked(
                n_probe,
                eval_chunk,
                &z_probe_dev,
                &obs_probe_dev,
                &mask_probe_dev,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
            );
            let cpu32_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c32 = enc_snap.forward_cpu_f32(&obs_probe_f32[i]);
                    snap.log_prob_z_cpu_f32(
                        &z_probe_f32[i * dataset.param_dim..(i + 1) * dataset.param_dim],
                        &c32,
                    )
                })
                .collect();
            let cpu64_lp: Vec<f64> = (0..n_probe)
                .map(|i| {
                    let c64 = enc_snap.forward_f64(&obs_probe[i]);
                    snap.log_prob_z_f64(&z_probe[i], &c64)
                })
                .collect();
            let parity_ev = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

            let (op_g, op_r) = measure_op_vjp_parity(&ad_dev);
            let d_param = dataset.param_dim;
            let dom_mi = stack_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let n_conv0_chk = enc_snap.conv0.bias.len().min(2);
            let n_enc_chk = enc_snap.rho1.bias.len().min(2);
            let n_act_chk = d_param.min(4);
            let (bat_g, bat_r) = measure_structured_vjp_parity(
                &ad_dev,
                &z_probe,
                &obs_probe,
                dataset.obs_dim,
                |tz, ob, mk| best_model.log_prob_stacked(tz, ob, mk, &stack_w_f32),
                |grads| {
                    let mut out = Vec::with_capacity(n_conv0_chk + n_enc_chk + n_act_chk);
                    let g_conv0 = best_model
                        .encoder
                        .conv0_bias_grad_f64(grads)
                        .expect("missing seq encoder conv0.bias grad");
                    let g_enc = best_model
                        .encoder
                        .rho1_bias_grad_f64(grads)
                        .expect("missing seq encoder rho1.bias grad");
                    let g_act = best_model
                        .flow
                        .first_actnorm_bias_grad_f64(grads)
                        .expect("missing dual acts[0].bias grad");
                    out.extend_from_slice(&g_conv0[..n_conv0_chk]);
                    out.extend_from_slice(&g_enc[..n_enc_chk]);
                    out.extend_from_slice(&g_act[dom_mi * d_param..dom_mi * d_param + n_act_chk]);
                    out
                },
                |z, obs| {
                    let c = enc_snap.forward_f64(obs);
                    snap.log_prob_z_f64(z, &c)
                },
                |zs, obss| {
                    let eps = 1e-5_f64;
                    let mut out = Vec::with_capacity(n_conv0_chk + n_enc_chk + n_act_chk);
                    let mut e_mut = enc_snap.clone();
                    for k in 0..n_conv0_chk {
                        let orig = e_mut.conv0.bias[k];
                        e_mut.conv0.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.conv0.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.conv0.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    for k in 0..n_enc_chk {
                        let orig = e_mut.rho1.bias[k];
                        e_mut.rho1.bias[k] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(obss.iter())
                            .map(|(z, o)| snap.log_prob_z_f64(z, &e_mut.forward_f64(o)))
                            .sum();
                        e_mut.rho1.bias[k] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    let ctxs: Vec<Vec<f64>> =
                        obss.iter().map(|o| enc_snap.forward_f64(o)).collect();
                    let mut s_mut = snap.clone();
                    for j in 0..n_act_chk {
                        let orig = s_mut.members[dom_mi].blocks[0].act_bias[j];
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig + eps;
                        let lp_p: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_z_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig - eps;
                        let lp_m: f64 = zs
                            .iter()
                            .zip(ctxs.iter())
                            .map(|(z, c)| s_mut.log_prob_z_f64(z, c))
                            .sum();
                        s_mut.members[dom_mi].blocks[0].act_bias[j] = orig;
                        out.push((lp_p - lp_m) / (2.0 * eps));
                    }
                    out
                },
            );
            let grad_rec = build_grad_parity_receipt(
                opts.driver_build_id.clone(),
                &op_g,
                &op_r,
                &bat_g,
                &bat_r,
                5.0e-2,
            );
            let visits = snap.coupling_visits();
            let req_depth = visits.len();
            let mut blobs = enc_snap.to_named_tensor_blobs();
            blobs.extend(snap.to_named_tensor_blobs());
            (
                GraphTopologyKind::GmmCouplingFlow,
                ExportedStructuredEncoder::SpectralSequence(enc_snap),
                ExportedFlowCore::DualCouplingEnsemble(snap),
                visits,
                req_depth,
                blobs,
                stack_w,
                epochs_done,
                stacked_val,
                parity_ev,
                grad_rec,
            )
        }
        _ => {
            return Err(SbiError::InvalidConfig {
                detail: format!("unsupported structured encoder plan: {:?}", plan.encoder),
            });
        }
    };

    let train_wall_s = t_start.elapsed().as_secs_f64();

    // Preprocessing blobs
    blobs.push(NamedTensorBlob {
        name: "preprocess.scaler.mean".to_owned(),
        shape: vec![scaler.mean.len()],
        data: scaler.mean.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.scaler.scale".to_owned(),
        shape: vec![scaler.scale.len()],
        data: scaler.scale.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.mean_u".to_owned(),
        shape: vec![stage0.mean_u.len()],
        data: stage0.mean_u.clone(),
    });
    blobs.push(NamedTensorBlob {
        name: "preprocess.stage0.chol_lower".to_owned(),
        shape: vec![stage0.param_dim, stage0.param_dim],
        data: stage0.chol_lower.clone(),
    });

    let posterior = ExportedStructuredPosterior {
        param_dim: dataset.param_dim,
        obs_dim: dataset.obs_dim,
        bounds: dataset.bounds.clone(),
        scaler,
        stage0,
        encoder: exported_encoder,
        flow: flow_core,
    };
    let config_json = serde_json::to_string(&posterior).map_err(|e| SbiError::InvalidConfig {
        detail: format!("failed to serialize ExportedStructuredPosterior config_json: {e}"),
    })?;

    let (parity_median_nats, parity_p90_nats, parity_max_nats, parity_n_nonfinite) =
        match &parity_ev {
            numenomics_sbi::prism::artifact_v1::ParityEvidence::LogDensity {
                median_nats,
                p90_nats,
                max_nats,
                n_nonfinite,
                ..
            } => (*median_nats, *p90_nats, *max_nats, *n_nonfinite),
            _ => (f64::NAN, f64::NAN, f64::NAN, usize::MAX),
        };
    let grad_max_rel_err = grad_receipt.max_rel_err;

    let provenance = NumsbiProvenanceV1 {
        schema: NUMSBI_SCHEMA_V1.to_owned(),
        artifact_id: opts.artifact_id.clone(),
        model_id: dataset.model_id.clone(),
        simulator_version: dataset.simulator_version.clone(),
        backend: opts.backend,
        arch: opts.arch,
        precision: TrainPrecisionMode::NativeF32,
        burn_ge_023: false,
        cuda_tf32_opt_out: false,
        shared_autotune_cache: false,
        capability: ArtifactCapability::NormalizedPosterior,
        support_charts_fitted_in_f64: true,
        calibration_computed_in_f64: true,
        parity_evidence: parity_ev,
        grad_receipt,
    };
    let artifact = NumsbiArtifactV1 {
        provenance,
        payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
            topology,
            param_dim: dataset.param_dim,
            causal_edges: Vec::new(),
            coupling_visits,
            required_inversion_depth: req_depth,
            inversion_depth_executed: req_depth,
            config_json,
            tensors: blobs,
        }),
    };

    let contract_verified = match artifact.verify_contract() {
        Ok(()) => true,
        Err(err) => {
            let is_cuda_022_gate = opts.allow_dev_cuda_022
                && opts.backend == TrainBackendKind::BurnCuda
                && err.to_string().contains("NUMSBI_DISALLOWED_GPU_CONFIG");
            if is_cuda_022_gate {
                let grad_ok = numenomics_sbi::prism::artifact_v1::grad_receipt_admissible(
                    opts.backend,
                    &artifact.provenance.grad_receipt,
                );
                if parity_n_nonfinite != 0
                    || !parity_median_nats.is_finite()
                    || parity_median_nats > 1.0e-2
                    || !parity_p90_nats.is_finite()
                    || parity_p90_nats > 2.5e-2
                    || !grad_ok
                {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "NUMSBI_DEV_CUDA_PARITY_FAILED: n_nonfinite={parity_n_nonfinite}, parity_median={parity_median_nats:.3e}, p90={parity_p90_nats:.3e}, grad_err={grad_max_rel_err:.3e}"
                        ),
                    });
                }
                false
            } else {
                return Err(err);
            }
        }
    };

    // 3) Pure-Rust CPU f64 reload roundtrip & optional held-out structured evaluation
    let reloaded = ExportedStructuredPosterior::from_numsbi_artifact(&artifact)?;
    let heldout = match (&dataset.test_thetas, &dataset.test_ys_structured) {
        (Some(tt), Some(ty)) if !tt.is_empty() => {
            let mut eval_rng = Substream::new(opts.seed, PhaseDomain::Pilot, 0x4556_414C, 0);
            let mut lq_sum = 0.0_f64;
            let mut es_sum = 0.0_f64;
            let mut infer_elapsed_s = 0.0_f64;
            for i in 0..tt.len() {
                let t_obs = Instant::now();
                lq_sum += reloaded.log_prob_structured_f64(&tt[i], &ty[i]);
                let draws =
                    reloaded.sample_structured_f64(&ty[i], opts.eval_n_draws, &mut eval_rng)?;
                infer_elapsed_s += t_obs.elapsed().as_secs_f64();
                es_sum += energy_score(&draws, &tt[i]);
            }
            Some(HeldoutEvalMetrics {
                n_eval: tt.len(),
                n_draws: opts.eval_n_draws,
                mean_heldout_log_q: lq_sum / (tt.len() as f64),
                mean_energy_score: es_sum / (tt.len() as f64),
                cpu_infer_ms_per_obs: (infer_elapsed_s * 1000.0) / (tt.len() as f64),
            })
        }
        _ => None,
    };

    let report = FitExportReport {
        plan,
        backend: opts.backend,
        arch: opts.arch,
        epochs_run,
        best_val_log_q,
        train_wall_s,
        contract_verified,
        parity_median_nats,
        parity_p90_nats,
        parity_max_nats,
        grad_max_rel_err,
        stack_weights,
        heldout,
    };

    Ok(FitExportOutput {
        artifact,
        posterior: ExportedPosterior::Structured(Box::new(reloaded)),
        report,
    })
}
