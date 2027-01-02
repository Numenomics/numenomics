//! Paper 08: Polished Black-Box INLA (Laplace/Schur Marginalization + Defensive Student-`t`
//! Quadrature + Paper 14 `HzPsis` with `TiedWeightsPolicy::Undefined` + Single-Stage Unburned
//! IMH Polish).
//!
//! Uses `faer` Cholesky for conditional latent precision factorization and Schur-complement
//! marginal precision, stamps derivative provenance honestly, and triggers fresh-proposal
//! IMH polish whenever `k_hat >= 0.7`.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

#[cfg(test)]
use faer::MatMut;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, Par};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, DerivativeSource, EvalOutcome, GradEvaluator,
    HessianEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{
    InferenceResult, ResultPayload, TailIndexOutcome, TailIndexQuality, WeightedParticlesArchive,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_core::special::log_sum_exp;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    can_report_evidence, make_provenance, mvt_log_norm, sample_chi2, stabilized_cholesky,
};

/// Tile size for batched BLAS-3 proposal TRSM and Schur-shift GEMM.
const INLA_BATCH_SIZE: usize = 64;

/// How Paper 08 partitions parameters into latent Gaussian block `x` and hyperparameter block `phi`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartitionMode {
    /// Explicit user-supplied index partition covering `0..dim` disjointly.
    UserSupplied {
        /// Indices of latent parameters `x`.
        latent_indices: Vec<usize>,
        /// Indices of hyperparameters `phi`.
        hyper_indices: Vec<usize>,
    },
    /// Explicitly costed finite-difference Hessian coupling heuristic.
    ///
    /// Probes the joint Hessian at the mode and assigns up to `max_hyper_dim` coordinates
    /// with the strongest off-diagonal coupling energy to `hyper_indices`.
    FiniteDiffHeuristic {
        /// Maximum number of hyperparameters to select (clamped to `[1, dim - 1]`).
        max_hyper_dim: usize,
    },
}

/// Configuration for Paper 08 Polished Black-Box INLA.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolishedInlaConfig {
    /// Latent vs hyperparameter index partition strategy.
    pub partition: PartitionMode,
    /// Degrees of freedom for the defensive Student-`t` hyperparameter proposal (default `5.0`).
    pub hyper_df: f64,
    /// Degrees of freedom for the defensive Student-`t` conditional latent proposal (default `7.0`).
    pub latent_df: f64,
    /// Finite-difference step size when `HessianEvaluator` is unavailable (default `1e-4`).
    pub fd_step: f64,
    /// Maximum Newton / gradient ascent iterations for mode finding (default `40`).
    pub max_opt_iters: usize,
    /// Pareto `k_hat` threshold triggering single-stage unburned IMH polish (default `0.7`).
    pub polish_k_threshold: f64,
}

impl Default for PolishedInlaConfig {
    fn default() -> Self {
        Self {
            partition: PartitionMode::FiniteDiffHeuristic { max_hyper_dim: 1 },
            hyper_df: 5.0,
            latent_df: 7.0,
            fd_step: 1e-4,
            max_opt_iters: 40,
            polish_k_threshold: 0.7,
        }
    }
}

/// Validate that `latent` and `hyper` form a disjoint partition of `0..dim` with both non-empty.
fn validate_partition(dim: usize, latent: &[usize], hyper: &[usize]) -> Result<(), OracleError> {
    if latent.is_empty() || hyper.is_empty() || latent.len() + hyper.len() != dim {
        return Err(OracleError::DomainError {
            message: format!(
                "INLA partition must be non-empty and cover 0..{dim}; got latent={}, hyper={}",
                latent.len(),
                hyper.len()
            ),
        });
    }
    let mut seen = vec![false; dim];
    for &idx in latent.iter().chain(hyper.iter()) {
        if idx >= dim || seen[idx] {
            return Err(OracleError::DomainError {
                message: format!(
                    "invalid or duplicate index {idx} in INLA partition for dim={dim}"
                ),
            });
        }
        seen[idx] = true;
    }
    Ok(())
}

/// Choose latent vs hyperparameter partition from Hessian off-diagonal coupling energy.
fn heuristic_partition_from_precision(
    prec: &Mat<f64>,
    max_hyper_dim: usize,
) -> (Vec<usize>, Vec<usize>) {
    let dim = prec.nrows();
    let n_hyper = max_hyper_dim.clamp(1, dim.saturating_sub(1));
    let mut scores: Vec<(usize, f64)> = (0..dim)
        .map(|i| {
            let mut coupling = 0.0;
            let diag_i = prec[(i, i)].abs().max(1e-8);
            for j in 0..dim {
                if i != j {
                    let diag_j = prec[(j, j)].abs().max(1e-8);
                    let norm_off = prec[(i, j)].abs() / (diag_i * diag_j).sqrt();
                    coupling += norm_off * norm_off;
                }
            }
            (i, coupling)
        })
        .collect();
    // Sort descending by coupling energy; break ties deterministically by index.
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut hyper: Vec<usize> = scores.iter().take(n_hyper).map(|&(i, _)| i).collect();
    let mut latent: Vec<usize> = scores.iter().skip(n_hyper).map(|&(i, _)| i).collect();
    hyper.sort_unstable();
    latent.sort_unstable();
    (latent, hyper)
}

/// Locate the joint MAP/mode via damped gradient ascent with backtracking line search.
fn find_joint_mode<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    max_iters: usize,
) -> Result<Vec<f64>, OracleError> {
    let mut theta = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    let mut cur_lp = match eval.log_density_grad(&theta, &mut grad)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => lp,
        _ => {
            return Err(OracleError::DomainError {
                message: "initial origin point is outside support in Polished INLA".to_owned(),
            });
        }
    };

    let mut candidate = vec![0.0; dim];
    let mut cand_grad = vec![0.0; dim];
    let mut step = 0.25_f64;

    for _ in 0..max_iters {
        let gnorm: f64 = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if gnorm < 1e-7 {
            break;
        }
        let inv_scale = if gnorm > 10.0 { 10.0 / gnorm } else { 1.0 };
        let mut accepted = false;
        let mut s = step;
        for _ in 0..10 {
            for i in 0..dim {
                candidate[i] = theta[i] + s * inv_scale * grad[i];
            }
            if let Ok(EvalOutcome::Finite(lp_c)) = eval.log_density_grad(&candidate, &mut cand_grad)
                && lp_c.is_finite()
                && lp_c >= cur_lp
            {
                theta.copy_from_slice(&candidate);
                grad.copy_from_slice(&cand_grad);
                cur_lp = lp_c;
                step = (s * 1.25).min(1.0);
                accepted = true;
                break;
            }
            s *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Ok(theta)
}

/// Approximate negative Hessian `-H(theta)` via central finite differences of the gradient.
fn fd_neg_hessian<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    h: f64,
) -> Result<Mat<f64>, OracleError> {
    let d = theta.len();
    let mut prec = Mat::zeros(d, d);
    let mut pt = theta.to_vec();
    let mut gp = vec![0.0; d];
    let mut gm = vec![0.0; d];

    for j in 0..d {
        pt[j] = theta[j] + h;
        let ok_p = matches!(eval.log_density_grad(&pt, &mut gp)?, EvalOutcome::Finite(_));
        pt[j] = theta[j] - h;
        let ok_m = matches!(eval.log_density_grad(&pt, &mut gm)?, EvalOutcome::Finite(_));
        pt[j] = theta[j];
        if ok_p && ok_m {
            for i in 0..d {
                prec[(i, j)] = -(gp[i] - gm[i]) / (2.0 * h);
            }
        } else {
            prec[(j, j)] = 1.0;
        }
    }
    // Symmetrize.
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(prec[(i, j)], prec[(j, i)]);
            prec[(i, j)] = avg;
            prec[(j, i)] = avg;
        }
    }
    Ok(prec)
}

/// Approximate negative Hessian `-H(theta)` via central finite differences of the gradient
/// concurrently across coordinate columns when `parallel` is enabled.
fn fd_neg_hessian_parallel<O>(oracle: &O, theta: &[f64], h: f64) -> Result<Mat<f64>, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    #[cfg(feature = "parallel")]
    {
        let d = theta.len();
        let columns: Vec<(usize, Option<Vec<f64>>)> = (0..d)
            .into_par_iter()
            .map_init(
                || {
                    (
                        oracle.spawn_worker_evaluator(),
                        theta.to_vec(),
                        vec![0.0; d],
                        vec![0.0; d],
                    )
                },
                |(eval_res, pt, gp, gm), j| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    pt[j] = theta[j] + h;
                    let ok_p = matches!(eval.log_density_grad(pt, gp)?, EvalOutcome::Finite(_));
                    pt[j] = theta[j] - h;
                    let ok_m = matches!(eval.log_density_grad(pt, gm)?, EvalOutcome::Finite(_));
                    pt[j] = theta[j];
                    if ok_p && ok_m {
                        let col: Vec<f64> = (0..d).map(|i| -(gp[i] - gm[i]) / (2.0 * h)).collect();
                        Ok((j, Some(col)))
                    } else {
                        Ok((j, None))
                    }
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;

        let mut prec = Mat::zeros(d, d);
        for (j, col_opt) in columns {
            if let Some(col) = col_opt {
                for (i, &val) in col.iter().enumerate() {
                    prec[(i, j)] = val;
                }
            } else {
                prec[(j, j)] = 1.0;
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let avg = f64::midpoint(prec[(i, j)], prec[(j, i)]);
                prec[(i, j)] = avg;
                prec[(j, i)] = avg;
            }
        }
        Ok(prec)
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut eval = oracle.spawn_worker_evaluator()?;
        fd_neg_hessian(&mut eval, theta, h)
    }
}

/// Reusable per-worker scratch buffers for Paper 08 batched INLA proposal draws.
struct InlaBatchScratch {
    z_h_mat: Mat<f64>,
    z_x_mat: Mat<f64>,
    shift_x_mat: Mat<f64>,
    scale_h: Vec<f64>,
    scale_x: Vec<f64>,
    log_q: Vec<f64>,
}

impl InlaBatchScratch {
    fn new(n_x: usize, n_h: usize, batch_cap: usize) -> Self {
        let cap = batch_cap.max(1);
        Self {
            z_h_mat: Mat::zeros(n_h, cap),
            z_x_mat: Mat::zeros(n_x, cap),
            shift_x_mat: Mat::zeros(n_x, cap),
            scale_h: vec![0.0; cap],
            scale_x: vec![0.0; cap],
            log_q: vec![0.0; cap],
        }
    }
}

/// Precomputed Laplace / Schur-complement conditional and marginal proposal factors.
struct InlaLaplaceFactor {
    latent_idx: Vec<usize>,
    hyper_idx: Vec<usize>,
    partition_label: &'static str,
    mode_x: Vec<f64>,
    mode_h: Vec<f64>,
    l_pxx: Mat<f64>,
    l_phh: Mat<f64>,
    log_norm_x: f64,
    log_norm_h: f64,
    schur_map: Mat<f64>,
    log_det_pxx: f64,
}

impl InlaLaplaceFactor {
    /// Factorize the joint negative Hessian `prec_full` into conditional latent Cholesky
    /// and Schur-complement marginal hyperparameter Cholesky factors.
    #[allow(clippy::similar_names)]
    fn build(
        dim: usize,
        config: &PolishedInlaConfig,
        mode: &[f64],
        prec_full: &Mat<f64>,
    ) -> Result<Self, OracleError> {
        let (latent_idx, hyper_idx, partition_label) = match &config.partition {
            PartitionMode::UserSupplied {
                latent_indices,
                hyper_indices,
            } => {
                validate_partition(dim, latent_indices, hyper_indices)?;
                (
                    latent_indices.clone(),
                    hyper_indices.clone(),
                    "UserSupplied",
                )
            }
            PartitionMode::FiniteDiffHeuristic { max_hyper_dim } => {
                let (lat, hyp) = heuristic_partition_from_precision(prec_full, *max_hyper_dim);
                validate_partition(dim, &lat, &hyp)?;
                (lat, hyp, "FiniteDiffHeuristic")
            }
        };

        let n_x = latent_idx.len();
        let n_h = hyper_idx.len();

        let mut p_xx = Mat::zeros(n_x, n_x);
        let mut p_xh = Mat::zeros(n_x, n_h);
        let mut p_hh = Mat::zeros(n_h, n_h);

        for (r, &ir) in latent_idx.iter().enumerate() {
            for (c, &ic) in latent_idx.iter().enumerate() {
                p_xx[(r, c)] = prec_full[(ir, ic)];
            }
            for (c, &jc) in hyper_idx.iter().enumerate() {
                p_xh[(r, c)] = prec_full[(ir, jc)];
            }
        }
        for (r, &ir) in hyper_idx.iter().enumerate() {
            for (c, &ic) in hyper_idx.iter().enumerate() {
                p_hh[(r, c)] = prec_full[(ir, ic)];
            }
        }

        let (l_pxx, log_det_pxx) =
            stabilized_cholesky(&p_xx).ok_or_else(|| OracleError::DomainError {
                message: "failed faer Cholesky factorization of conditional latent precision P_xx"
                    .to_owned(),
            })?;

        // BLAS-3 Cholesky Schur complement (`Par::Seq`):
        //   1. Y = L_pxx^{-1} P_xh            (lower TRSM)
        //   2. P_marg_hh = P_hh - Y^T Y        (GEMM)
        //   3. schur_map = L_pxx^{-T} Y        (upper TRSM)
        let mut y = p_xh;
        solve_lower_triangular_in_place(l_pxx.as_ref(), y.as_mut(), Par::Seq);

        let mut p_marg_hh = p_hh;
        matmul(
            p_marg_hh.as_mut(),
            Accum::Add,
            y.transpose(),
            y.as_ref(),
            -1.0,
            Par::Seq,
        );
        for i in 0..n_h {
            for j in (i + 1)..n_h {
                let avg = f64::midpoint(p_marg_hh[(i, j)], p_marg_hh[(j, i)]);
                p_marg_hh[(i, j)] = avg;
                p_marg_hh[(j, i)] = avg;
            }
        }

        let mut schur_map = y;
        solve_upper_triangular_in_place(l_pxx.transpose(), schur_map.as_mut(), Par::Seq);

        let (l_phh, log_det_phh) =
            stabilized_cholesky(&p_marg_hh).ok_or_else(|| OracleError::DomainError {
                message: "failed faer Cholesky factorization of Schur marginal precision"
                    .to_owned(),
            })?;

        // Since Sigma = (L_prec L_prec^T)^{-1}, log|det L_cov| = -log|det L_prec| = -0.5 * log_det_P.
        let log_norm_x = mvt_log_norm(n_x, config.latent_df, -0.5 * log_det_pxx);
        let log_norm_h = mvt_log_norm(n_h, config.hyper_df, -0.5 * log_det_phh);

        let mode_x: Vec<f64> = latent_idx.iter().map(|&i| mode[i]).collect();
        let mode_h: Vec<f64> = hyper_idx.iter().map(|&i| mode[i]).collect();

        Ok(Self {
            latent_idx,
            hyper_idx,
            partition_label,
            mode_x,
            mode_h,
            l_pxx,
            l_phh,
            log_norm_x,
            log_norm_h,
            schur_map,
            log_det_pxx,
        })
    }

    /// Draw a contiguous batch of `b_len` joint proposals `(x, phi)` with exact per-particle
    /// `Substream` RNG sequencing using batched BLAS-3 TRSM and Schur-shift GEMM (`Par::Seq`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn draw_proposal_batch<E: DensityEvaluator>(
        &self,
        eval: &mut E,
        config: &PolishedInlaConfig,
        seed: u64,
        phase: PhaseDomain,
        start_idx: usize,
        b_len: usize,
        scratch: &mut InlaBatchScratch,
        particles_chunk: &mut [f64],
        log_weights_out: &mut [f64],
        mut u_acc_out: Option<&mut [f64]>,
    ) -> Result<(), OracleError> {
        if b_len == 0 {
            return Ok(());
        }
        let n_x = self.latent_idx.len();
        let n_h = self.hyper_idx.len();
        let dim = n_x + n_h;
        let half_df_h_plus_d = f64::midpoint(config.hyper_df, n_h as f64);
        let half_df_x_plus_d = f64::midpoint(config.latent_df, n_x as f64);

        // 1. Sample exact per-particle RNG draws in identical Substream order.
        for k in 0..b_len {
            let mut rng = Substream::new(seed, phase, 0, (start_idx + k) as u64);

            let chi2_h = sample_chi2(config.hyper_df, &mut rng);
            scratch.scale_h[k] = (config.hyper_df / chi2_h).sqrt();
            let zh_col = scratch
                .z_h_mat
                .col_mut(k)
                .try_as_col_major_mut()
                .expect("faer Mat column is contiguous")
                .as_slice_mut();
            rng.fill_normal_f64(zh_col);
            let zh_norm_sq = dot(zh_col, zh_col);
            let log_q_h = self.log_norm_h - half_df_h_plus_d * (zh_norm_sq / chi2_h).ln_1p();

            let chi2_x = sample_chi2(config.latent_df, &mut rng);
            scratch.scale_x[k] = (config.latent_df / chi2_x).sqrt();
            let zx_col = scratch
                .z_x_mat
                .col_mut(k)
                .try_as_col_major_mut()
                .expect("faer Mat column is contiguous")
                .as_slice_mut();
            rng.fill_normal_f64(zx_col);
            let zx_norm_sq = dot(zx_col, zx_col);
            let log_q_x = self.log_norm_x - half_df_x_plus_d * (zx_norm_sq / chi2_x).ln_1p();

            scratch.log_q[k] = log_q_h + log_q_x;

            if let Some(ref mut u_out) = u_acc_out {
                u_out[k] = rng.uniform_f64();
            }
        }

        // 2. Batched BLAS-3 upper TRSM for L_phh^T U_h = Z_h, then scale columns to dphi = scale_h * U_h.
        solve_upper_triangular_in_place(
            self.l_phh.transpose(),
            scratch.z_h_mat.subcols_mut(0, b_len),
            Par::Seq,
        );
        for k in 0..b_len {
            let sh = scratch.scale_h[k];
            let col = scratch
                .z_h_mat
                .col_mut(k)
                .try_as_col_major_mut()
                .expect("faer Mat column is contiguous")
                .as_slice_mut();
            for v in col.iter_mut() {
                *v *= sh;
            }
        }

        // 3. Batched BLAS-3 GEMM for Schur conditional mean shift: shift_x = -schur_map * dphi.
        matmul(
            scratch.shift_x_mat.subcols_mut(0, b_len),
            Accum::Replace,
            self.schur_map.as_ref(),
            scratch.z_h_mat.subcols(0, b_len),
            -1.0,
            Par::Seq,
        );

        // 4. Batched BLAS-3 upper TRSM for L_pxx^T U_x = Z_x.
        solve_upper_triangular_in_place(
            self.l_pxx.transpose(),
            scratch.z_x_mat.subcols_mut(0, b_len),
            Par::Seq,
        );

        // 5. Assemble each particle and evaluate target log-density.
        for k in 0..b_len {
            let slot = &mut particles_chunk[k * dim..(k + 1) * dim];
            let sx = scratch.scale_x[k];
            let shift_col = scratch
                .shift_x_mat
                .col(k)
                .try_as_col_major()
                .expect("faer Mat column is contiguous")
                .as_slice();
            let ux_col = scratch
                .z_x_mat
                .col(k)
                .try_as_col_major()
                .expect("faer Mat column is contiguous")
                .as_slice();
            for (r, &ir) in self.latent_idx.iter().enumerate() {
                slot[ir] = self.mode_x[r] + shift_col[r] + sx * ux_col[r];
            }
            let dphi_col = scratch
                .z_h_mat
                .col(k)
                .try_as_col_major()
                .expect("faer Mat column is contiguous")
                .as_slice();
            for (c, &ic) in self.hyper_idx.iter().enumerate() {
                slot[ic] = self.mode_h[c] + dphi_col[c];
            }

            let log_q_joint = scratch.log_q[k];
            log_weights_out[k] = match eval.log_density(slot) {
                Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => lp - log_q_joint,
                Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
                | Err(OracleError::DomainError { .. }) => f64::NEG_INFINITY,
                Err(fatal) => return Err(fatal),
            };
        }
        Ok(())
    }

    /// Draw one joint proposal `(x, phi)` via contiguous column-major BLAS-3 TRSM/GEMV (`Par::Seq`).
    #[cfg(test)]
    fn draw_proposal<E: DensityEvaluator>(
        &self,
        eval: &mut E,
        config: &PolishedInlaConfig,
        rng: &mut Substream,
        scratch: &mut InlaBatchScratch,
        theta_out: &mut [f64],
    ) -> Result<f64, OracleError> {
        let n_x = self.latent_idx.len();
        let n_h = self.hyper_idx.len();
        let log_q_h = sample_prec_chol_mvt_col(
            &self.l_phh,
            config.hyper_df,
            self.log_norm_h,
            rng,
            scratch.z_h_mat.subcols_mut(0, 1),
        );
        matmul(
            scratch.shift_x_mat.subcols_mut(0, 1),
            Accum::Replace,
            self.schur_map.as_ref(),
            scratch.z_h_mat.subcols(0, 1),
            -1.0,
            Par::Seq,
        );
        let log_q_x = sample_prec_chol_mvt_col(
            &self.l_pxx,
            config.latent_df,
            self.log_norm_x,
            rng,
            scratch.z_x_mat.subcols_mut(0, 1),
        );
        let shift_col = scratch
            .shift_x_mat
            .col(0)
            .try_as_col_major()
            .expect("faer Mat column is contiguous")
            .as_slice();
        let dx_col = scratch
            .z_x_mat
            .col(0)
            .try_as_col_major()
            .expect("faer Mat column is contiguous")
            .as_slice();
        for (r, &ir) in self.latent_idx.iter().enumerate().take(n_x) {
            theta_out[ir] = self.mode_x[r] + shift_col[r] + dx_col[r];
        }
        let dphi_col = scratch
            .z_h_mat
            .col(0)
            .try_as_col_major()
            .expect("faer Mat column is contiguous")
            .as_slice();
        for (c, &ic) in self.hyper_idx.iter().enumerate().take(n_h) {
            theta_out[ic] = self.mode_h[c] + dphi_col[c];
        }
        let log_q_joint = log_q_h + log_q_x;
        match eval.log_density(theta_out) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => Ok(lp - log_q_joint),
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. }) => Ok(f64::NEG_INFINITY),
            Err(fatal) => Err(fatal),
        }
    }
}

/// Assemble the final Paper 08 [`InferenceResult`].
#[allow(clippy::too_many_arguments)]
fn assemble_polished_inla_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    factor: &InlaLaplaceFactor,
    hessian_source: DerivativeSource,
    particles: Vec<f64>,
    log_weights: Vec<f64>,
    hz: &numenomics_diag::psis::HzPsisResult,
    needs_polish: bool,
    imh_accept_rate: Option<f64>,
    report_evidence: bool,
    log_evidence_est: Option<f64>,
) -> Result<InferenceResult, OracleError> {
    let dim = desc.dim;
    let n_particles = log_weights.len();
    let mut notes = vec![
        "algorithm=Paper08-PolishedBlackBoxINLA".to_owned(),
        format!("partition_mode={}", factor.partition_label),
        format!(
            "n_latent={},n_hyper={}",
            factor.latent_idx.len(),
            factor.hyper_idx.len()
        ),
        format!("hessian_source={hessian_source:?}"),
        format!("laplace_log_det_pxx={:.6}", factor.log_det_pxx),
        format!("imh_polish_triggered={needs_polish}"),
        format!("evidence_reported={report_evidence}"),
    ];
    if let Some(rate) = imh_accept_rate {
        notes.push(format!("imh_accept_rate={rate:.4}"));
    }

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: dim,
        particles: Arc::from(particles),
        log_weights: Arc::from(log_weights),
        log_evidence_est,
    };
    let provenance = make_provenance("Polished Black-Box INLA", desc, &device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: archive,
            diagnostics: hz.to_importance_diagnostics(),
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Sample zero-mean multivariate Student-`t(df, 0, (L_prec L_prec^T)^{-1})` directly into a
/// contiguous `d x 1` column via `faer` upper TRSM (`Par::Seq`) and return its exact log-density.
#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
fn sample_prec_chol_mvt_col(
    l_prec: &Mat<f64>,
    df: f64,
    log_norm: f64,
    rng: &mut Substream,
    mut col_mat: MatMut<'_, f64>,
) -> f64 {
    let d = l_prec.nrows();
    let chi2 = sample_chi2(df, rng);
    let scale = (df / chi2).sqrt();
    let z_norm_sq = {
        let z = col_mat
            .as_mut()
            .col_mut(0)
            .try_as_col_major_mut()
            .expect("faer Mat column is contiguous")
            .as_slice_mut();
        rng.fill_normal_f64(z);
        dot(z, z)
    };
    solve_upper_triangular_in_place(l_prec.transpose(), col_mat.as_mut(), Par::Seq);
    let out = col_mat
        .col_mut(0)
        .try_as_col_major_mut()
        .expect("faer Mat column is contiguous")
        .as_slice_mut();
    for v in out.iter_mut() {
        *v *= scale;
    }
    let half_df_plus_d = f64::midpoint(df, d as f64);
    log_norm - half_df_plus_d * (z_norm_sq / chi2).ln_1p()
}

/// Core Paper 08 Polished Black-Box INLA implementation parameterized by a negative-Hessian provider.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn execute_polished_inla_core<O, E, H>(
    run: &PreparedRun<'_, O, InferencePlan>,
    config: &PolishedInlaConfig,
    eval: &mut E,
    hessian_source: DerivativeSource,
    mut eval_neg_hessian: H,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    E: GradEvaluator,
    H: FnMut(&mut E, &[f64]) -> Result<Mat<f64>, OracleError>,
{
    let desc = run.oracle().descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if dim < 2 {
        return Err(OracleError::DomainError {
            message: format!("Paper 08 Polished INLA requires dim >= 2, got {dim}"),
        });
    }

    // 1. Find joint mode theta_hat and joint negative Hessian P = -H(theta_hat).
    let mode = find_joint_mode(eval, dim, config.max_opt_iters)?;
    let prec_full = eval_neg_hessian(eval, &mode)?;

    // 2-3. Partition and compute Laplace / Schur-complement factors.
    let factor = InlaLaplaceFactor::build(dim, config, &mode, &prec_full)?;

    // 4. Production importance draws in `PhaseDomain::Production` tiled in chunks of `INLA_BATCH_SIZE`.
    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = vec![0.0; n_particles];
    let batch_cap = INLA_BATCH_SIZE.min(n_particles.max(1));
    let mut scratch =
        InlaBatchScratch::new(factor.latent_idx.len(), factor.hyper_idx.len(), batch_cap);

    let mut start = 0_usize;
    while start < n_particles {
        let b_len = (n_particles - start).min(INLA_BATCH_SIZE);
        factor.draw_proposal_batch(
            eval,
            config,
            plan.seed,
            PhaseDomain::Production,
            start,
            b_len,
            &mut scratch,
            &mut particles[start * dim..(start + b_len) * dim],
            &mut log_weights[start..start + b_len],
            None,
        )?;
        start += b_len;
    }

    // 5. Paper 14 HzPsis with Paper 08's mandatory `TiedWeightsPolicy::Undefined`!
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);

    // 6. Single-stage unburned IMH polish initialized at the max-weight production particle
    //    when k_hat >= polish_k_threshold (default 0.7) or Fail.
    let needs_polish = match hz.tail_index {
        TailIndexOutcome::Finite(k) | TailIndexOutcome::TiedWeightsSentinel(k) => {
            k >= config.polish_k_threshold
        }
        TailIndexOutcome::TiedWeightsUndefined => false,
    } || hz.quality == TailIndexQuality::Fail && hz.k_hat.is_some();

    // Compute pre-polish IS log-evidence BEFORE IMH polish resets weights to uniform.
    let report_evidence = can_report_evidence(&desc);
    let log_evidence_est = if report_evidence {
        let lse = log_sum_exp(&log_weights);
        if lse.is_finite() {
            Some(lse - (n_particles as f64).ln())
        } else {
            None
        }
    } else {
        None
    };

    let mut imh_accept_rate = None;
    if needs_polish && n_particles > 0 {
        let mut cur_theta = vec![0.0; dim];
        let mut prop_chunk = vec![0.0; batch_cap * dim];
        let mut prop_lws = vec![0.0; batch_cap];
        let mut u_accs = vec![0.0; batch_cap];
        // Initialize from highest-weight production particle.
        let best_idx = log_weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        cur_theta.copy_from_slice(&particles[best_idx * dim..(best_idx + 1) * dim]);
        let mut cur_lw = log_weights[best_idx];

        let mut accepted = 0_usize;
        let mut start_p = 0_usize;
        while start_p < n_particles {
            let b_len = (n_particles - start_p).min(INLA_BATCH_SIZE);
            factor.draw_proposal_batch(
                eval,
                config,
                plan.seed,
                PhaseDomain::Resampling,
                start_p,
                b_len,
                &mut scratch,
                &mut prop_chunk[..b_len * dim],
                &mut prop_lws[..b_len],
                Some(&mut u_accs[..b_len]),
            )?;
            for k in 0..b_len {
                let prop_lw = prop_lws[k];
                let log_alpha = if cur_lw.is_finite() {
                    (prop_lw - cur_lw).min(0.0)
                } else if prop_lw.is_finite() {
                    0.0
                } else {
                    f64::NEG_INFINITY
                };
                if log_alpha.is_finite() && u_accs[k].ln() < log_alpha {
                    cur_theta.copy_from_slice(&prop_chunk[k * dim..(k + 1) * dim]);
                    cur_lw = prop_lw;
                    accepted += 1;
                }
                let i = start_p + k;
                particles[i * dim..(i + 1) * dim].copy_from_slice(&cur_theta);
            }
            start_p += b_len;
        }
        // IMH polish replaces particles with unweighted MCMC draws; reset log-weights to uniform 0.0
        // while preserving the pre-polish IS `log_evidence_est` separately.
        log_weights.fill(0.0);
        imh_accept_rate = Some((accepted as f64) / (n_particles as f64));
    }

    assemble_polished_inla_result(
        &desc,
        *run.device(),
        plan,
        &factor,
        hessian_source,
        particles,
        log_weights,
        &hz,
        needs_polish,
        imh_accept_rate,
        report_evidence,
        log_evidence_est,
    )
}

/// Parallel core Paper 08 Polished Black-Box INLA implementation over a [`PreparedParallelRun`].
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn execute_polished_inla_parallel_core<O, H>(
    run: &PreparedParallelRun<'_, O, InferencePlan>,
    config: &PolishedInlaConfig,
    hessian_source: DerivativeSource,
    eval_neg_hessian: H,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
    H: FnOnce(&O, &[f64]) -> Result<Mat<f64>, OracleError>,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if dim < 2 {
        return Err(OracleError::DomainError {
            message: format!("Paper 08 Polished INLA requires dim >= 2, got {dim}"),
        });
    }

    // 1. Find joint mode theta_hat and joint negative Hessian P = -H(theta_hat).
    let mode = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        find_joint_mode(&mut eval, dim, config.max_opt_iters)?
    };
    let prec_full = eval_neg_hessian(oracle, &mode)?;

    // 2-3. Partition and compute Laplace / Schur-complement factors.
    let factor = InlaLaplaceFactor::build(dim, config, &mode, &prec_full)?;

    // 4. Production importance draws in `PhaseDomain::Production` tiled in chunks of `INLA_BATCH_SIZE`
    //    so parallel and serial paths share the exact same BLAS-3 TRSM/GEMM batches (bit-identical).
    let n_particles = plan.n_draws;
    let seed = plan.seed;
    let n_x = factor.latent_idx.len();
    let n_h = factor.hyper_idx.len();
    let batch_cap = INLA_BATCH_SIZE.min(n_particles.max(1));

    #[cfg(feature = "parallel")]
    let (mut particles, mut log_weights) = {
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = vec![0.0; n_particles];
        particles
            .par_chunks_mut(INLA_BATCH_SIZE * dim)
            .zip(log_weights.par_chunks_mut(INLA_BATCH_SIZE))
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        oracle.spawn_worker_evaluator(),
                        InlaBatchScratch::new(n_x, n_h, batch_cap),
                    )
                },
                |(eval_res, scratch),
                 (chunk_idx, (p_chunk, lw_chunk))|
                 -> Result<(), OracleError> {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let start = chunk_idx * INLA_BATCH_SIZE;
                    let b_len = lw_chunk.len();
                    factor.draw_proposal_batch(
                        eval,
                        config,
                        seed,
                        PhaseDomain::Production,
                        start,
                        b_len,
                        scratch,
                        p_chunk,
                        lw_chunk,
                        None,
                    )
                },
            )?;
        (particles, log_weights)
    };

    #[cfg(not(feature = "parallel"))]
    let (mut particles, mut log_weights) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut scratch = InlaBatchScratch::new(n_x, n_h, batch_cap);
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = vec![0.0; n_particles];
        let mut start = 0_usize;
        while start < n_particles {
            let b_len = (n_particles - start).min(INLA_BATCH_SIZE);
            factor.draw_proposal_batch(
                &mut eval,
                config,
                seed,
                PhaseDomain::Production,
                start,
                b_len,
                &mut scratch,
                &mut particles[start * dim..(start + b_len) * dim],
                &mut log_weights[start..start + b_len],
                None,
            )?;
            start += b_len;
        }
        (particles, log_weights)
    };

    // 5. Paper 14 HzPsis with Paper 08's mandatory `TiedWeightsPolicy::Undefined`!
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);

    // 6. Single-stage unburned IMH polish initialized at the max-weight production particle
    //    when k_hat >= polish_k_threshold (default 0.7) or Fail.
    let needs_polish = match hz.tail_index {
        TailIndexOutcome::Finite(k) | TailIndexOutcome::TiedWeightsSentinel(k) => {
            k >= config.polish_k_threshold
        }
        TailIndexOutcome::TiedWeightsUndefined => false,
    } || hz.quality == TailIndexQuality::Fail && hz.k_hat.is_some();

    let report_evidence = can_report_evidence(&desc);
    let log_evidence_est = if report_evidence {
        let lse = log_sum_exp(&log_weights);
        if lse.is_finite() {
            Some(lse - (n_particles as f64).ln())
        } else {
            None
        }
    } else {
        None
    };

    let mut imh_accept_rate = None;
    if needs_polish && n_particles > 0 {
        let best_idx = log_weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        let mut cur_theta = particles[best_idx * dim..(best_idx + 1) * dim].to_vec();
        let mut cur_lw = log_weights[best_idx];

        // Independent Metropolis-Hastings proposals are tiled identically to the serial path,
        // guaranteeing bit-identical acceptance decisions and trajectories.
        let mut prop_all = vec![0.0; n_particles * dim];
        let mut prop_lws = vec![0.0; n_particles];
        let mut u_accs = vec![0.0; n_particles];

        #[cfg(feature = "parallel")]
        {
            prop_all
                .par_chunks_mut(INLA_BATCH_SIZE * dim)
                .zip(prop_lws.par_chunks_mut(INLA_BATCH_SIZE))
                .zip(u_accs.par_chunks_mut(INLA_BATCH_SIZE))
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            oracle.spawn_worker_evaluator(),
                            InlaBatchScratch::new(n_x, n_h, batch_cap),
                        )
                    },
                    |(eval_res, scratch),
                     (chunk_idx, ((p_chunk, lw_chunk), u_chunk))|
                     -> Result<(), OracleError> {
                        let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                        let start = chunk_idx * INLA_BATCH_SIZE;
                        let b_len = lw_chunk.len();
                        factor.draw_proposal_batch(
                            eval,
                            config,
                            seed,
                            PhaseDomain::Resampling,
                            start,
                            b_len,
                            scratch,
                            p_chunk,
                            lw_chunk,
                            Some(u_chunk),
                        )
                    },
                )?;
        }

        #[cfg(not(feature = "parallel"))]
        {
            let mut eval = oracle.spawn_worker_evaluator()?;
            let mut scratch = InlaBatchScratch::new(n_x, n_h, batch_cap);
            let mut start_p = 0_usize;
            while start_p < n_particles {
                let b_len = (n_particles - start_p).min(INLA_BATCH_SIZE);
                factor.draw_proposal_batch(
                    &mut eval,
                    config,
                    seed,
                    PhaseDomain::Resampling,
                    start_p,
                    b_len,
                    &mut scratch,
                    &mut prop_all[start_p * dim..(start_p + b_len) * dim],
                    &mut prop_lws[start_p..start_p + b_len],
                    Some(&mut u_accs[start_p..start_p + b_len]),
                )?;
                start_p += b_len;
            }
        }

        let mut accepted = 0_usize;
        for i in 0..n_particles {
            let prop_lw = prop_lws[i];
            let log_alpha = if cur_lw.is_finite() {
                (prop_lw - cur_lw).min(0.0)
            } else if prop_lw.is_finite() {
                0.0
            } else {
                f64::NEG_INFINITY
            };
            if log_alpha.is_finite() && u_accs[i].ln() < log_alpha {
                cur_theta.copy_from_slice(&prop_all[i * dim..(i + 1) * dim]);
                cur_lw = prop_lw;
                accepted += 1;
            }
            particles[i * dim..(i + 1) * dim].copy_from_slice(&cur_theta);
        }
        log_weights.fill(0.0);
        imh_accept_rate = Some((accepted as f64) / (n_particles as f64));
    }

    assemble_polished_inla_result(
        &desc,
        *run.device(),
        plan,
        &factor,
        hessian_source,
        particles,
        log_weights,
        &hz,
        needs_polish,
        imh_accept_rate,
        report_evidence,
        log_evidence_est,
    )
}

/// Run Paper 08 Polished Black-Box INLA using exact/oracle `HessianEvaluator`.
///
/// # Errors
/// Returns [`OracleError`] on invalid partition, Cholesky failure, or evaluator failure.
#[allow(clippy::needless_pass_by_value)]
pub fn run_polished_inla_hessian<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &PolishedInlaConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: HessianEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let source = run
        .oracle()
        .descriptor()
        .hessian_source
        .unwrap_or(DerivativeSource::ExactAd);
    let mut eval = run.oracle().acquire_evaluator()?;
    let mut grad_buf = vec![0.0; dim];
    let mut hess_buf = vec![0.0; dim * dim];

    execute_polished_inla_core(&run, config, &mut eval, source, |ev, theta| {
        match ev.log_density_hessian(theta, &mut grad_buf, &mut hess_buf)? {
            EvalOutcome::Finite(_) => {
                let prec = Mat::from_fn(dim, dim, |i, j| -hess_buf[i * dim + j]);
                Ok(prec)
            }
            EvalOutcome::OutsideSupport => Err(OracleError::DomainError {
                message: "mode outside support during Hessian evaluation".to_owned(),
            }),
        }
    })
}

/// Run Paper 08 Polished Black-Box INLA concurrently via `rayon` (with deterministic
/// single-threaded fallback when `parallel` is disabled) using exact/oracle `HessianEvaluator`.
///
/// Produces **bit-identical** particles, log-weights, and diagnostics compared to
/// [`run_polished_inla_hessian`].
///
/// # Errors
/// Returns [`OracleError`] on invalid partition, Cholesky failure, or evaluator failure.
#[allow(clippy::needless_pass_by_value)]
pub fn run_polished_inla_hessian_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &PolishedInlaConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: HessianEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let source = run
        .oracle()
        .descriptor()
        .hessian_source
        .unwrap_or(DerivativeSource::ExactAd);
    execute_polished_inla_parallel_core(&run, config, source, |oracle, theta| {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut grad_buf = vec![0.0; dim];
        let mut hess_buf = vec![0.0; dim * dim];
        match eval.log_density_hessian(theta, &mut grad_buf, &mut hess_buf)? {
            EvalOutcome::Finite(_) => {
                let prec = Mat::from_fn(dim, dim, |i, j| -hess_buf[i * dim + j]);
                Ok(prec)
            }
            EvalOutcome::OutsideSupport => Err(OracleError::DomainError {
                message: "mode outside support during Hessian evaluation".to_owned(),
            }),
        }
    })
}

/// Run Paper 08 Polished Black-Box INLA using `GradEvaluator` with explicitly stamped
/// finite-difference Hessian approximation (`DerivativeSource::FiniteDifference`).
///
/// # Errors
/// Returns [`OracleError`] on invalid partition, Cholesky failure, or evaluator failure.
#[allow(clippy::needless_pass_by_value)]
pub fn run_polished_inla_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &PolishedInlaConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let mut eval = run.oracle().acquire_evaluator()?;
    let h = config.fd_step.max(1e-6);
    execute_polished_inla_core(
        &run,
        config,
        &mut eval,
        DerivativeSource::FiniteDifference,
        |ev, theta| fd_neg_hessian(ev, theta, h),
    )
}

/// Run Paper 08 Polished Black-Box INLA concurrently via `rayon` (with deterministic
/// single-threaded fallback when `parallel` is disabled) using parallel finite-difference
/// Hessian columns, parallel importance quadrature, and parallel IMH polish proposals.
///
/// Produces **bit-identical** particles, log-weights, and diagnostics compared to
/// [`run_polished_inla_local`].
///
/// # Errors
/// Returns [`OracleError`] on invalid partition, Cholesky failure, or evaluator failure.
#[allow(clippy::needless_pass_by_value)]
pub fn run_polished_inla_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &PolishedInlaConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let h = config.fd_step.max(1e-6);
    execute_polished_inla_parallel_core(
        &run,
        config,
        DerivativeSource::FiniteDifference,
        |oracle, theta| fd_neg_hessian_parallel(oracle, theta, h),
    )
}

#[cfg(test)]
mod win20_unit_parity {
    use super::*;
    use crate::math::solve_chol_in_place;

    struct UnitQuadEval(usize);
    impl DensityEvaluator for UnitQuadEval {
        fn dim(&self) -> usize {
            self.0
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let s: f64 = theta.iter().map(|x| x * x).sum();
            Ok(EvalOutcome::Finite(-0.5 * s))
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn inla_build_and_batched_vs_single_draw_parity() {
        faer::set_global_parallelism(faer::Par::Seq);
        for &(n_x, n_h) in &[(1usize, 1usize), (13, 5), (24, 8)] {
            let dim = n_x + n_h;
            let mut prec = Mat::zeros(dim, dim);
            for i in 0..dim {
                prec[(i, i)] = 5.0 + 0.2 * i as f64;
                if i + 1 < dim {
                    prec[(i, i + 1)] = 0.4;
                    prec[(i + 1, i)] = 0.4;
                }
            }
            for r in 0..n_x {
                for c in 0..n_h {
                    let v = 0.15 / (1.0 + ((r + c) % 5) as f64);
                    prec[(r, n_x + c)] += v;
                    prec[(n_x + c, r)] += v;
                }
            }
            let mode: Vec<f64> = (0..dim).map(|i| 0.1 * i as f64 - 0.5).collect();
            let cfg = PolishedInlaConfig {
                partition: PartitionMode::UserSupplied {
                    latent_indices: (0..n_x).collect(),
                    hyper_indices: (n_x..dim).collect(),
                },
                ..PolishedInlaConfig::default()
            };
            let factor = InlaLaplaceFactor::build(dim, &cfg, &mode, &prec).unwrap();

            // Scalar reference for schur_map and P_marg_hh.
            let mut p_xx = Mat::zeros(n_x, n_x);
            let mut p_xh = Mat::zeros(n_x, n_h);
            let mut p_hh = Mat::zeros(n_h, n_h);
            for r in 0..n_x {
                for c in 0..n_x {
                    p_xx[(r, c)] = prec[(r, c)];
                }
                for c in 0..n_h {
                    p_xh[(r, c)] = prec[(r, n_x + c)];
                }
            }
            for r in 0..n_h {
                for c in 0..n_h {
                    p_hh[(r, c)] = prec[(n_x + r, n_x + c)];
                }
            }
            let (l_xx, _) = stabilized_cholesky(&p_xx).unwrap();
            let mut ref_schur = Mat::zeros(n_x, n_h);
            for c in 0..n_h {
                let mut col: Vec<f64> = (0..n_x).map(|r| p_xh[(r, c)]).collect();
                solve_chol_in_place(&l_xx, &mut col);
                for r in 0..n_x {
                    ref_schur[(r, c)] = col[r];
                }
            }
            for r in 0..n_x {
                for c in 0..n_h {
                    assert!(
                        (factor.schur_map[(r, c)] - ref_schur[(r, c)]).abs() < 1e-12,
                        "schur_map mismatch at ({r},{c})"
                    );
                }
            }
            let mut ref_marg = p_hh.clone();
            for i in 0..n_h {
                for j in 0..n_h {
                    let mut dval = 0.0;
                    for r in 0..n_x {
                        dval += p_xh[(r, i)] * ref_schur[(r, j)];
                    }
                    ref_marg[(i, j)] -= dval;
                }
            }
            for i in 0..n_h {
                for j in (i + 1)..n_h {
                    let avg = f64::midpoint(ref_marg[(i, j)], ref_marg[(j, i)]);
                    ref_marg[(i, j)] = avg;
                    ref_marg[(j, i)] = avg;
                }
            }
            let (ref_l_phh, _) = stabilized_cholesky(&ref_marg).unwrap();
            for i in 0..n_h {
                for j in 0..n_h {
                    assert!(
                        (factor.l_phh[(i, j)] - ref_l_phh[(i, j)]).abs() < 1e-12,
                        "l_phh mismatch at ({i},{j})"
                    );
                }
            }

            // Batched vs single-draw proposal parity across non-multiple-of-64 counts.
            for &n_p in &[1usize, 3, 63, 64, 65, 130] {
                let mut p_batch = vec![0.0; n_p * dim];
                let mut lw_batch = vec![0.0; n_p];
                let mut scratch_b = InlaBatchScratch::new(n_x, n_h, INLA_BATCH_SIZE);
                let mut eval = UnitQuadEval(dim);
                let mut start = 0;
                while start < n_p {
                    let bl = (n_p - start).min(INLA_BATCH_SIZE);
                    factor
                        .draw_proposal_batch(
                            &mut eval,
                            &cfg,
                            777,
                            PhaseDomain::Production,
                            start,
                            bl,
                            &mut scratch_b,
                            &mut p_batch[start * dim..(start + bl) * dim],
                            &mut lw_batch[start..start + bl],
                            None,
                        )
                        .unwrap();
                    start += bl;
                }

                let mut scratch_1 = InlaBatchScratch::new(n_x, n_h, 1);
                let mut slot = vec![0.0; dim];
                for i in 0..n_p {
                    let mut rng = Substream::new(777, PhaseDomain::Production, 0, i as u64);
                    let lw_single = factor
                        .draw_proposal(&mut eval, &cfg, &mut rng, &mut scratch_1, &mut slot)
                        .unwrap();
                    assert!(
                        (lw_batch[i] - lw_single).abs() < 1e-12,
                        "lw mismatch for n_p={n_p}, i={i}: {} vs {}",
                        lw_batch[i],
                        lw_single
                    );
                    for j in 0..dim {
                        assert!(
                            (p_batch[i * dim + j] - slot[j]).abs() < 1e-12,
                            "particle mismatch for n_p={n_p}, i={i}, j={j}"
                        );
                    }
                }
            }
        }
    }
}
