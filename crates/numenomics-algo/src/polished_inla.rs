//! Paper 08: Polished Black-Box INLA (Laplace/Schur Marginalization + Defensive Student-`t`
//! Quadrature + Paper 14 `HzPsis` with `TiedWeightsPolicy::Undefined` + Delayed-Acceptance IMH Polish).
//!
//! Uses `faer` Cholesky for conditional latent precision factorization and Schur-complement
//! marginal precision, stamps derivative provenance honestly, and triggers fresh-proposal
//! IMH polish whenever `k_hat >= 0.7`.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use faer::Mat;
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
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    can_report_evidence, dot, log_sum_exp, make_provenance, mvt_log_norm, sample_chi2,
    solve_chol_in_place, solve_upper_transpose_in_place, stabilized_cholesky,
};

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
    /// Pareto `k_hat` threshold triggering delayed-acceptance IMH polish (default `0.7`).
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

/// Reusable per-worker scratch buffers for Paper 08 INLA proposal draws.
struct InlaScratch {
    phi: Vec<f64>,
    cond_mean_x: Vec<f64>,
    x_draw: Vec<f64>,
    z_buf: Vec<f64>,
}

impl InlaScratch {
    fn new(n_x: usize, n_h: usize) -> Self {
        Self {
            phi: vec![0.0; n_h],
            cond_mean_x: vec![0.0; n_x],
            x_draw: vec![0.0; n_x],
            z_buf: vec![0.0; n_x.max(n_h)],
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

        let mut schur_map = Mat::zeros(n_x, n_h);
        let mut col_buf = vec![0.0; n_x];
        for c in 0..n_h {
            for r in 0..n_x {
                col_buf[r] = p_xh[(r, c)];
            }
            solve_chol_in_place(&l_pxx, &mut col_buf);
            for r in 0..n_x {
                schur_map[(r, c)] = col_buf[r];
            }
        }

        let mut p_marg_hh = p_hh.clone();
        for i in 0..n_h {
            for j in 0..n_h {
                let mut dot_val = 0.0;
                for r in 0..n_x {
                    dot_val += p_xh[(r, i)] * schur_map[(r, j)];
                }
                p_marg_hh[(i, j)] -= dot_val;
            }
        }
        for i in 0..n_h {
            for j in (i + 1)..n_h {
                let avg = f64::midpoint(p_marg_hh[(i, j)], p_marg_hh[(j, i)]);
                p_marg_hh[(i, j)] = avg;
                p_marg_hh[(j, i)] = avg;
            }
        }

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

    /// Draw one joint proposal `(x, phi)` using reusable `scratch` and return its exact importance log-weight.
    fn draw_proposal<E: DensityEvaluator>(
        &self,
        eval: &mut E,
        config: &PolishedInlaConfig,
        rng: &mut Substream,
        scratch: &mut InlaScratch,
        theta_out: &mut [f64],
    ) -> Result<f64, OracleError> {
        let n_x = self.latent_idx.len();
        let n_h = self.hyper_idx.len();
        let log_q_h = sample_prec_chol_mvt(
            &self.mode_h,
            &self.l_phh,
            config.hyper_df,
            self.log_norm_h,
            rng,
            &mut scratch.z_buf,
            &mut scratch.phi,
        );

        // Conditional latent mode via Schur linear shift: x_hat(phi) = mode_x - M * (phi - mode_h).
        scratch.cond_mean_x.copy_from_slice(&self.mode_x);
        for (r, mean_r) in scratch.cond_mean_x.iter_mut().enumerate().take(n_x) {
            let mut shift = 0.0;
            for (c, &phi_c) in scratch.phi.iter().enumerate().take(n_h) {
                shift += self.schur_map[(r, c)] * (phi_c - self.mode_h[c]);
            }
            *mean_r -= shift;
        }

        let log_q_x = sample_prec_chol_mvt(
            &scratch.cond_mean_x,
            &self.l_pxx,
            config.latent_df,
            self.log_norm_x,
            rng,
            &mut scratch.z_buf,
            &mut scratch.x_draw,
        );

        for (r, &ir) in self.latent_idx.iter().enumerate() {
            theta_out[ir] = scratch.x_draw[r];
        }
        for (c, &ic) in self.hyper_idx.iter().enumerate() {
            theta_out[ic] = scratch.phi[c];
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

/// Sample a multivariate Student-`t(df, mean, (L_prec L_prec^T)^{-1})` vector directly from
/// precision Cholesky `L_prec` (zero matrix inversion, zero allocations) and return its exact log-density.
#[allow(clippy::cast_precision_loss)]
fn sample_prec_chol_mvt(
    mean: &[f64],
    l_prec: &Mat<f64>,
    df: f64,
    log_norm: f64,
    rng: &mut Substream,
    z_buf: &mut [f64],
    out: &mut [f64],
) -> f64 {
    let d = mean.len();
    let chi2 = sample_chi2(df, rng);
    let scale = (df / chi2).sqrt();
    let z = &mut z_buf[..d];
    rng.fill_normal_f64(z);
    let z_norm_sq = dot(z, z);
    // Solve L_prec^T u = z in-place so Cov(u) = (L_prec L_prec^T)^{-1} = P^{-1}.
    solve_upper_transpose_in_place(l_prec, z);
    for i in 0..d {
        out[i] = mean[i] + scale * z[i];
    }
    // ||L_prec^T (out - mean)||^2 / df = (scale^2 * ||z_orig||^2) / df = z_norm_sq / chi2.
    let half_df_plus_d = f64::midpoint(df, d as f64);
    log_norm - half_df_plus_d * (z_norm_sq / chi2).ln_1p()
}

/// Core Paper 08 Polished Black-Box INLA implementation parameterized by a negative-Hessian provider.
#[allow(clippy::cast_precision_loss)]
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

    // 4. Production importance draws in `PhaseDomain::Production`.
    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);
    let mut scratch = InlaScratch::new(factor.latent_idx.len(), factor.hyper_idx.len());

    for i in 0..n_particles {
        let mut rng = Substream::new(plan.seed, PhaseDomain::Production, 0, i as u64);
        let slot = &mut particles[i * dim..(i + 1) * dim];
        let lw = factor.draw_proposal(eval, config, &mut rng, &mut scratch, slot)?;
        log_weights.push(lw);
    }

    // 5. Paper 14 HzPsis with Paper 08's mandatory `TiedWeightsPolicy::Undefined`!
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);

    // 6. Delayed-acceptance IMH polish when k_hat >= polish_k_threshold (default 0.7) or Fail.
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
        let mut prop_theta = vec![0.0; dim];
        // Initialize from highest-weight production particle.
        let best_idx = log_weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        cur_theta.copy_from_slice(&particles[best_idx * dim..(best_idx + 1) * dim]);
        let mut cur_lw = log_weights[best_idx];

        let mut accepted = 0_usize;
        for i in 0..n_particles {
            let mut rng = Substream::new(plan.seed, PhaseDomain::Resampling, 0, i as u64);
            let prop_lw =
                factor.draw_proposal(eval, config, &mut rng, &mut scratch, &mut prop_theta)?;
            let log_alpha = if cur_lw.is_finite() {
                (prop_lw - cur_lw).min(0.0)
            } else if prop_lw.is_finite() {
                0.0
            } else {
                f64::NEG_INFINITY
            };
            if log_alpha.is_finite() && rng.uniform_f64().ln() < log_alpha {
                cur_theta.copy_from_slice(&prop_theta);
                cur_lw = prop_lw;
                accepted += 1;
            }
            particles[i * dim..(i + 1) * dim].copy_from_slice(&cur_theta);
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

    // 4. Production importance draws in `PhaseDomain::Production`.
    let n_particles = plan.n_draws;
    let seed = plan.seed;
    let n_x = factor.latent_idx.len();
    let n_h = factor.hyper_idx.len();

    #[cfg(feature = "parallel")]
    let (mut particles, mut log_weights) = {
        let evaluated: Vec<(Vec<f64>, f64)> = (0..n_particles)
            .into_par_iter()
            .map_init(
                || (oracle.spawn_worker_evaluator(), InlaScratch::new(n_x, n_h)),
                |(eval_res, scratch), i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
                    let mut slot = vec![0.0; dim];
                    let lw = factor.draw_proposal(eval, config, &mut rng, scratch, &mut slot)?;
                    Ok((slot, lw))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut particles = Vec::with_capacity(n_particles * dim);
        let mut log_weights = Vec::with_capacity(n_particles);
        for (slot, lw) in evaluated {
            particles.extend_from_slice(&slot);
            log_weights.push(lw);
        }
        (particles, log_weights)
    };

    #[cfg(not(feature = "parallel"))]
    let (mut particles, mut log_weights) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut scratch = InlaScratch::new(n_x, n_h);
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = Vec::with_capacity(n_particles);
        for i in 0..n_particles {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, i as u64);
            let slot = &mut particles[i * dim..(i + 1) * dim];
            let lw = factor.draw_proposal(&mut eval, config, &mut rng, &mut scratch, slot)?;
            log_weights.push(lw);
        }
        (particles, log_weights)
    };

    // 5. Paper 14 HzPsis with Paper 08's mandatory `TiedWeightsPolicy::Undefined`!
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);

    // 6. Delayed-acceptance IMH polish when k_hat >= polish_k_threshold (default 0.7) or Fail.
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

        // Independent Metropolis-Hastings proposals are embarrassingly parallel across i;
        // only the O(n_particles) accept/reject scan is sequential, guaranteeing bit-identity.
        #[cfg(feature = "parallel")]
        let proposals: Vec<(Vec<f64>, f64, f64)> = (0..n_particles)
            .into_par_iter()
            .map_init(
                || (oracle.spawn_worker_evaluator(), InlaScratch::new(n_x, n_h)),
                |(eval_res, scratch), i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut rng = Substream::new(seed, PhaseDomain::Resampling, 0, i as u64);
                    let mut prop_theta = vec![0.0; dim];
                    let prop_lw =
                        factor.draw_proposal(eval, config, &mut rng, scratch, &mut prop_theta)?;
                    let u_acc = rng.uniform_f64();
                    Ok((prop_theta, prop_lw, u_acc))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;

        #[cfg(not(feature = "parallel"))]
        let proposals: Vec<(Vec<f64>, f64, f64)> = {
            let mut eval = oracle.spawn_worker_evaluator()?;
            let mut scratch = InlaScratch::new(n_x, n_h);
            let mut out = Vec::with_capacity(n_particles);
            for i in 0..n_particles {
                let mut rng = Substream::new(seed, PhaseDomain::Resampling, 0, i as u64);
                let mut prop_theta = vec![0.0; dim];
                let prop_lw = factor.draw_proposal(
                    &mut eval,
                    config,
                    &mut rng,
                    &mut scratch,
                    &mut prop_theta,
                )?;
                let u_acc = rng.uniform_f64();
                out.push((prop_theta, prop_lw, u_acc));
            }
            out
        };

        let mut accepted = 0_usize;
        for (i, (prop_theta, prop_lw, u_acc)) in proposals.into_iter().enumerate() {
            let log_alpha = if cur_lw.is_finite() {
                (prop_lw - cur_lw).min(0.0)
            } else if prop_lw.is_finite() {
                0.0
            } else {
                f64::NEG_INFINITY
            };
            if log_alpha.is_finite() && u_acc.ln() < log_alpha {
                cur_theta.copy_from_slice(&prop_theta);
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
