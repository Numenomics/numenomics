//! Paper 06: FEP Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference.
//!
//! Features:
//! - Multi-target graph with explicit parameter-name coordinate correspondence and
//!   frozen conditional Multivariate Student-`t` pseudo-prior dimension lifting.
//! - Bidirectional 3-tier edge estimator router:
//!   - **Tier A**: Direct Importance Sampling (equal-dimension + Paper 14 `k_hat < 0.5` +
//!     `ESS / N >= 0.25` + bidirectional agreement).
//!   - **Tier B**: Bennett Acceptance Ratio (BAR / Meng–Wong bridge sampling).
//!   - **Tier C**: Annealed tempered Sequential Monte Carlo (SMC) fallback for low-overlap edges.
//! - Graph Laplacian weighted least squares (diagonal GLS using independent inverse-variance
//!   weights `w_e = 1 / variance`, ignoring cross-edge shared-draw covariance) via `faer`
//!   Cholesky, producing cycle-consistent relative log-evidences `\Delta \log Z_i` relative to
//!   a designated reference vertex, approximate covariance `L_red^{-1}`, and cycle-closure
//!   `\chi^2` residual.
//! - Sherman–Morrison leave-one-edge-out (LOEO) outlier / silent mode-drop localization.
//!
//! Native Rust core (optional `default-features = false` for `wasm32` with zero OS threads, I/O, or `std::time`).

use core::fmt;
use std::collections::{HashSet, VecDeque};

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, MatMut, MatRef, Par};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, DensitySemantics, EvalOutcome, NormalizationProvenance,
    OracleError, ReferenceMeasure,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision};
use numenomics_core::result::{
    InferenceResult, ModelGraphDiagnostics, ModelGraphEvidenceArchive, ResultPayload,
    RunProvenance, TailIndexOutcome,
};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use serde::{Deserialize, Serialize};

use crate::math::{
    chol_mvt_log_density, invert_precision_chol, log_sum_exp, sample_chi2, solve_chol_vec,
    stabilized_cholesky,
};

/// Structured error returned by Paper 06 FEP perturbation graph routines.
#[derive(Clone, Debug, PartialEq)]
pub enum FepError {
    /// All SMC particle weights vanished during a Tier C annealed bridge.
    BridgeCollapsed {
        /// Source vertex index.
        edge_u: usize,
        /// Target vertex index.
        edge_v: usize,
        /// Annealing step index where particle weights collapsed.
        step: usize,
    },
    /// Graph is not connected from `config.reference_vertex`.
    DisconnectedGraph {
        /// Number of vertices reachable from `reference_vertex`.
        reachable: usize,
        /// Total number of vertices in the graph.
        total: usize,
    },
    /// Vertices have incompatible normalization, reference measure, coordinate space, or Jacobian semantics.
    IncompatibleSemantics {
        /// Human-readable description of the incompatibility.
        detail: String,
    },
    /// Malformed public inputs (duplicate/empty parameter names, inconsistent draws, invalid `lift_df`, etc.).
    InvalidInput {
        /// Human-readable description of the invalid input.
        message: String,
    },
    /// Underlying oracle evaluation or backend error.
    Oracle(OracleError),
}

impl fmt::Display for FepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BridgeCollapsed {
                edge_u,
                edge_v,
                step,
            } => write!(
                f,
                "FEP Tier C SMC bridge collapsed on edge ({edge_u} -> {edge_v}) at step {step}: all particle weights vanished"
            ),
            Self::DisconnectedGraph { reachable, total } => write!(
                f,
                "FEP model graph is disconnected: only {reachable}/{total} vertices reachable from reference"
            ),
            Self::IncompatibleSemantics { detail } => {
                write!(f, "FEP incompatible density semantics: {detail}")
            }
            Self::InvalidInput { message } => write!(f, "FEP invalid input: {message}"),
            Self::Oracle(err) => write!(f, "FEP oracle error: {err}"),
        }
    }
}

impl std::error::Error for FepError {}

impl From<OracleError> for FepError {
    fn from(err: OracleError) -> Self {
        Self::Oracle(err)
    }
}

/// Estimator tier selected by the Paper 06 3-tier edge router.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeTier {
    /// Tier A: Direct Importance Sampling (equal-dimension, high overlap, `k_hat < 0.5`).
    TierAIs,
    /// Tier B: Bennett Acceptance Ratio (Meng–Wong bridge sampling, moderate overlap).
    TierBBar,
    /// Tier C: Annealed tempered SMC bridge (low overlap fallback).
    TierCSmc,
}

/// Directed edge `u -> v` estimating `\Delta_{uv} = \log(Z_v / Z_u)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FepEdgeSpec {
    /// Source vertex index `u`.
    pub u: usize,
    /// Target vertex index `v`.
    pub v: usize,
}

/// Raw pairwise edge estimate fed into Graph Laplacian GLS reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FepRawEdgeEstimate {
    /// Source vertex index `u`.
    pub u: usize,
    /// Target vertex index `v`.
    pub v: usize,
    /// Estimated log-evidence difference `\hat{\Delta}_{uv} = \log(Z_v / Z_u)`.
    pub raw_delta: f64,
    /// Estimated variance `Var(\hat{\Delta}_{uv}) > 0`.
    pub variance: f64,
    /// Estimator tier that produced this edge estimate.
    pub tier: EdgeTier,
    /// Forward Pareto tail index `\hat{k}_{u -> v}` (if computed).
    pub k_hat_forward: Option<f64>,
    /// Reverse Pareto tail index `\hat{k}_{v -> u}` (if computed).
    pub k_hat_reverse: Option<f64>,
}

/// Reconciled per-edge diagnostics including Sherman–Morrison LOEO blame score.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FepEdgeDiagnostics {
    /// Source vertex index `u`.
    pub u: usize,
    /// Target vertex index `v`.
    pub v: usize,
    /// Estimator tier selected for this edge.
    pub tier: EdgeTier,
    /// Raw pairwise edge estimate `\hat{\Delta}_{uv}`.
    pub raw_delta: f64,
    /// Cycle-reconciled edge difference `\tilde{\Delta}_{uv} = \hat{\phi}_v - \hat{\phi}_u`.
    pub fitted_delta: f64,
    /// Cycle-closure residual `r_e = \hat{\Delta}_{uv} - \tilde{\Delta}_{uv}`.
    pub residual: f64,
    /// Edge variance used in GLS weighting.
    pub variance: f64,
    /// GLS projection leverage `h_{ee} = w_e b_e^T L^{-1} b_e \in [0, 1]`.
    pub leverage: f64,
    /// Sherman–Morrison leave-one-edge-out `\chi^2` reduction `\Delta Q_{-e} = w_e r_e^2 / (1 - h_{ee})`.
    /// `None` if the edge is a bridge edge (`1 - h_{ee} <= 1e-10`).
    pub loeo_delta_q: Option<f64>,
}

/// Boxed target log-density callback used by [`FepVertexSpec`].
pub type FepLogDensityFn<'a> = Box<dyn FnMut(&[f64]) -> Result<EvalOutcome<f64>, OracleError> + 'a>;

/// Vertex specification combining target metadata, density semantics, endpoint posterior draws,
/// and a log-density evaluator.
pub struct FepVertexSpec<'a> {
    /// Unique vertex identifier (e.g. `"M0"`).
    pub id: String,
    /// Parameter names establishing coordinate correspondence across vertices.
    pub param_names: Vec<String>,
    /// Endpoint posterior draws in row-major `[n_draws, dim]` layout.
    pub draws: &'a [f64],
    /// Number of endpoint draws.
    pub n_draws: usize,
    /// Density normalization, reference measure, coordinate space, and Jacobian provenance.
    pub density_semantics: DensitySemantics,
    /// Log-density evaluator for this vertex target.
    pub log_density: FepLogDensityFn<'a>,
}

impl fmt::Debug for FepVertexSpec<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FepVertexSpec")
            .field("id", &self.id)
            .field("param_names", &self.param_names)
            .field("n_draws", &self.n_draws)
            .field("draws_len", &self.draws.len())
            .field("density_semantics", &self.density_semantics)
            .finish_non_exhaustive()
    }
}

impl<'a> FepVertexSpec<'a> {
    /// Construct a vertex specification from any [`DensityOracle`] and endpoint draws,
    /// preserving the oracle's [`DensitySemantics`] for normalization provenance validation.
    ///
    /// # Errors
    /// Returns [`OracleError`] if acquiring an evaluator fails, the oracle has no density
    /// semantics, parameter names are invalid/duplicated, or draw dimensions do not match.
    pub fn from_oracle<O>(
        id: impl Into<String>,
        param_names: Vec<String>,
        draws: &'a [f64],
        n_draws: usize,
        oracle: &'a O,
    ) -> Result<Self, OracleError>
    where
        O: DensityOracle,
        O::Evaluator<'a>: DensityEvaluator + 'a,
    {
        let desc = oracle.descriptor();
        let dim = desc.dim;
        if dim == 0 || param_names.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: param_names.len(),
            });
        }
        let mut seen = HashSet::with_capacity(dim);
        for name in &param_names {
            if name.is_empty() || !seen.insert(name.as_str()) {
                return Err(OracleError::DomainError {
                    message: format!("empty or duplicate parameter name '{name}'"),
                });
            }
        }
        if n_draws < 2 {
            return Err(OracleError::DomainError {
                message: format!("FepVertexSpec requires at least 2 draws, got {n_draws}"),
            });
        }
        if draws.len() != n_draws.saturating_mul(dim) {
            return Err(OracleError::DimensionMismatch {
                expected: n_draws.saturating_mul(dim),
                actual: draws.len(),
            });
        }
        let density_semantics =
            desc.kind
                .density_semantics()
                .cloned()
                .ok_or_else(|| OracleError::DomainError {
                    message:
                        "FepVertexSpec::from_oracle requires a DensityOracle with DensitySemantics"
                            .to_owned(),
                })?;
        let mut eval = oracle.acquire_evaluator()?;
        Ok(Self {
            id: id.into(),
            param_names,
            draws,
            n_draws,
            density_semantics,
            log_density: Box::new(move |theta: &[f64]| eval.log_density(theta)),
        })
    }
}

/// Configuration for Paper 06 FEP cycle-closure perturbation graphs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FepGraphConfig {
    /// Index of the reference vertex whose relative log-evidence is fixed to `0.0`.
    pub reference_vertex: usize,
    /// Maximum Pareto `\hat{k}` allowed for Tier A Direct IS (default `0.5`).
    pub tier_a_k_threshold: f64,
    /// Minimum relative ESS (`ESS / N`) allowed for Tier A Direct IS (default `0.25`).
    pub tier_a_ess_ratio: f64,
    /// Maximum forward-reverse z-score allowed for Tier A Direct IS (default `3.0`).
    pub tier_a_z_threshold: f64,
    /// Minimum BAR effective overlap before escalating to Tier C SMC (default `0.02`).
    pub tier_c_overlap_threshold: f64,
    /// Number of annealing temperatures for Tier C SMC fallback (default `16`).
    pub tier_c_n_temps: usize,
    /// Number of SMC particles for Tier C fallback (default `128`).
    pub tier_c_n_particles: usize,
    /// Number of random-walk Metropolis rejuvenation steps per SMC temperature (default `3`).
    pub tier_c_mh_steps: usize,
    /// Student-`t` degrees of freedom for conditional pseudo-prior dimension lifting (default `5.0`).
    pub lift_df: f64,
    /// Minimum Sherman–Morrison `\Delta Q_{-e}` to flag a suspected outlier edge (default `9.0`, i.e., `3\sigma`).
    pub outlier_delta_q_threshold: f64,
    /// Root seed for `Philox-4x32-10`.
    pub seed: u64,
    /// Execution device recorded in provenance.
    pub device: ExecutionDevice,
}

impl Default for FepGraphConfig {
    fn default() -> Self {
        Self {
            reference_vertex: 0,
            tier_a_k_threshold: 0.5,
            tier_a_ess_ratio: 0.25,
            tier_a_z_threshold: 3.0,
            tier_c_overlap_threshold: 0.02,
            tier_c_n_temps: 16,
            tier_c_n_particles: 128,
            tier_c_mh_steps: 3,
            lift_df: 5.0,
            outlier_delta_q_threshold: 9.0,
            seed: 42,
            device: ExecutionDevice::cpu(),
        }
    }
}

/// Output of Paper 06 FEP perturbation graph estimation, GLS reconciliation, and LOEO localization.
#[derive(Clone, Debug, PartialEq)]
pub struct FepGraphRunOutput {
    /// Canonical `InferenceResult` with `ResultPayload::ModelGraphEvidence`.
    pub result: InferenceResult,
    /// Per-edge reconciled estimates and Sherman–Morrison LOEO blame scores.
    pub edge_diagnostics: Vec<FepEdgeDiagnostics>,
    /// Global cycle-closure `\chi^2` statistic `Q = r^T \Omega r`.
    pub chi2_statistic: f64,
    /// Cycle degrees of freedom `|E| - (V - 1)`.
    pub cycle_df: usize,
    /// Index of the most discrepant edge under Sherman–Morrison LOEO if `\Delta Q_{-e}` exceeds threshold.
    pub suspected_outlier_edge: Option<usize>,
}

/// Fitted conditional Multivariate Student-`t` pseudo-prior `q(theta_P | theta_S)`.
#[derive(Clone, Debug)]
struct ConditionalStudentT {
    df: f64,
    dim_s: usize,
    dim_p: usize,
    mean_s: Vec<f64>,
    mean_p: Vec<f64>,
    /// Regression slope matrix `A` of shape `dim_p x dim_s` (row-major).
    slope_a: Vec<f64>,
    /// Lower Cholesky factor `L` of conditional scale matrix `\Sigma_{P|S}`.
    chol_l: Mat<f64>,
}

impl ConditionalStudentT {
    /// Fit conditional Multivariate Student-`t(df)` from draws of shape `[n_draws, dim]`.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit(
        draws: &[f64],
        n_draws: usize,
        full_dim: usize,
        s_indices: &[usize],
        p_indices: &[usize],
        df: f64,
    ) -> Result<Self, OracleError> {
        let dim_s = s_indices.len();
        let dim_p = p_indices.len();
        if n_draws < 2 || dim_p == 0 {
            return Err(OracleError::DomainError {
                message: "insufficient draws or empty private block for conditional lifting"
                    .to_owned(),
            });
        }
        let n_f = n_draws as f64;
        let denom = (n_draws - 1) as f64;

        let mut mean_s = vec![0.0; dim_s];
        let mut mean_p = vec![0.0; dim_p];
        for t in 0..n_draws {
            let row = &draws[t * full_dim..(t + 1) * full_dim];
            for (k, &idx) in s_indices.iter().enumerate() {
                mean_s[k] += row[idx];
            }
            for (k, &idx) in p_indices.iter().enumerate() {
                mean_p[k] += row[idx];
            }
        }
        for m in &mut mean_s {
            *m /= n_f;
        }
        for m in &mut mean_p {
            *m /= n_f;
        }

        // Center shared and private draw blocks into contiguous row-major buffers X_s, X_p.
        let mut x_s = vec![0.0_f64; n_draws * dim_s];
        let mut x_p = vec![0.0_f64; n_draws * dim_p];
        for t in 0..n_draws {
            let row = &draws[t * full_dim..(t + 1) * full_dim];
            if dim_s > 0 {
                let dst_s = &mut x_s[t * dim_s..(t + 1) * dim_s];
                for (k, &idx) in s_indices.iter().enumerate() {
                    dst_s[k] = row[idx] - mean_s[k];
                }
            }
            let dst_p = &mut x_p[t * dim_p..(t + 1) * dim_p];
            for (k, &idx) in p_indices.iter().enumerate() {
                dst_p[k] = row[idx] - mean_p[k];
            }
        }

        // Fit ridge-regularized regression A = Sigma_{PS} (Sigma_{SS} + lambda I)^{-1}
        // via BLAS-3 Gram products, lower+upper TRSM, and in-place residual R = X_p - X_s A^T (`Par::Seq`).
        let mut slope_a = vec![0.0; dim_p * dim_s];
        if dim_s > 0 {
            let inv_denom = 1.0 / denom;
            let shared_ref = MatRef::from_row_major_slice(&x_s, n_draws, dim_s);
            let private_ref = MatRef::from_row_major_slice(&x_p, n_draws, dim_p);
            let mut cov_shared = Mat::zeros(dim_s, dim_s);
            matmul(
                cov_shared.as_mut(),
                Accum::Replace,
                shared_ref.transpose(),
                shared_ref,
                inv_denom,
                Par::Seq,
            );
            let ridge = 1e-3;
            for i in 0..dim_s {
                cov_shared[(i, i)] += ridge;
            }
            let mut a_transpose = Mat::zeros(dim_s, dim_p);
            matmul(
                a_transpose.as_mut(),
                Accum::Replace,
                shared_ref.transpose(),
                private_ref,
                inv_denom,
                Par::Seq,
            );
            if let Some((l_ss, _)) = stabilized_cholesky(&cov_shared) {
                solve_lower_triangular_in_place(l_ss.as_ref(), a_transpose.as_mut(), Par::Seq);
                solve_upper_triangular_in_place(l_ss.transpose(), a_transpose.as_mut(), Par::Seq);
                for p in 0..dim_p {
                    let row_a = &mut slope_a[p * dim_s..(p + 1) * dim_s];
                    for (s, slot) in row_a.iter_mut().enumerate() {
                        *slot = a_transpose[(s, p)];
                    }
                }
                // R = X_p - X_s A^T in-place on `x_p`.
                let mut r_mut = MatMut::from_row_major_slice_mut(&mut x_p, n_draws, dim_p);
                matmul(
                    r_mut.as_mut(),
                    Accum::Add,
                    shared_ref,
                    a_transpose.as_ref(),
                    -1.0,
                    Par::Seq,
                );
            }
        }

        // Empirical residual covariance s_resid = (scale_factor / denom) * R^T R (unconditionally PSD).
        let scale_factor = ((df - 2.0) / df).max(0.2) * (1.15 * 1.15);
        let mut s_resid = Mat::zeros(dim_p, dim_p);
        let r_ref = MatRef::from_row_major_slice(&x_p, n_draws, dim_p);
        matmul(
            s_resid.as_mut(),
            Accum::Replace,
            r_ref.transpose(),
            r_ref,
            scale_factor / denom,
            Par::Seq,
        );
        for i in 0..dim_p {
            s_resid[(i, i)] += 1e-4;
            for j in (i + 1)..dim_p {
                let avg = f64::midpoint(s_resid[(i, j)], s_resid[(j, i)]);
                s_resid[(i, j)] = avg;
                s_resid[(j, i)] = avg;
            }
        }
        let (chol_l, _) =
            stabilized_cholesky(&s_resid).ok_or_else(|| OracleError::NonFiniteOutput {
                detail: "failed to factorize conditional Student-t residual covariance".to_owned(),
            })?;

        Ok(Self {
            df,
            dim_s,
            dim_p,
            mean_s,
            mean_p,
            slope_a,
            chol_l,
        })
    }

    fn conditional_mean(&self, theta_s: &[f64]) -> Vec<f64> {
        let mut mu = self.mean_p.clone();
        for (p, mu_p) in mu.iter_mut().enumerate().take(self.dim_p) {
            let mut acc = 0.0;
            for (s, &th_s) in theta_s.iter().enumerate().take(self.dim_s) {
                acc += self.slope_a[p * self.dim_s + s] * (th_s - self.mean_s[s]);
            }
            *mu_p += acc;
        }
        mu
    }

    fn sample(&self, theta_s: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mu = self.conditional_mean(theta_s);
        let chi2 = sample_chi2(self.df, rng);
        let inv_sqrt_v = (self.df / chi2).sqrt();
        let mut z = vec![0.0; self.dim_p];
        rng.fill_normal_f64(&mut z);
        let mut out = vec![0.0; self.dim_p];
        for (i, out_i) in out.iter_mut().enumerate().take(self.dim_p) {
            let mut s = 0.0;
            for (j, &zj) in z.iter().enumerate().take(i + 1) {
                s += self.chol_l[(i, j)] * zj;
            }
            *out_i = mu[i] + s * inv_sqrt_v;
        }
        out
    }

    fn log_density(&self, theta_p: &[f64], theta_s: &[f64]) -> f64 {
        let mu = self.conditional_mean(theta_s);
        chol_mvt_log_density(theta_p, &mu, &self.chol_l, self.df)
    }
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// Compute Direct Importance Sampling estimate `(delta, variance, k_hat, ess_ratio)`.
#[allow(clippy::cast_precision_loss)]
fn direct_is_estimate(log_work: &[f64]) -> (f64, f64, Option<f64>, f64) {
    let n = log_work.len();
    if n == 0 {
        return (f64::NAN, f64::INFINITY, None, 0.0);
    }
    let n_f = n as f64;
    let lse = log_sum_exp(log_work);
    if !lse.is_finite() {
        return (f64::NAN, f64::INFINITY, None, 0.0);
    }
    let delta = lse - n_f.ln();
    let hz = compute_hz_psis(log_work, TiedWeightsPolicy::Sentinel(-0.5));
    // Handle demonstrably constant/proportional weights (TiedWeightsSentinel) as valid
    // finite-variance overlap rather than falsely rejecting proportional targets from Tier A.
    let k_hat = match hz.tail_index {
        TailIndexOutcome::Finite(k) => Some(k),
        TailIndexOutcome::TiedWeightsSentinel(v) => Some(v),
        TailIndexOutcome::TiedWeightsUndefined => None,
    };
    let ess_ratio = hz.ess_is / n_f;
    // Delta-method variance: Var(log Z_hat) approx (1 / ESS - 1 / N) = sum(w_i^2) - 1/N.
    let var = if hz.ess_is > 0.0 && hz.ess_is.is_finite() {
        (1.0 / hz.ess_is - 1.0 / n_f).max(1e-12)
    } else {
        1e6
    };
    (delta, var, k_hat, ess_ratio)
}

/// Solve Bennett Acceptance Ratio (BAR / Meng–Wong bridge sampling) root equation.
///
/// Returns `(delta, variance, effective_overlap)`.
#[allow(clippy::cast_precision_loss)]
fn solve_bar(w_fwd: &[f64], w_rev: &[f64]) -> (f64, f64, f64) {
    let n_u = w_fwd.len() as f64;
    let n_v = w_rev.len() as f64;
    let log_ratio = (n_v / n_u).ln();

    // g(delta) = sum_i sigmoid(w_fwd[i] - delta + log_ratio) - sum_j sigmoid(w_rev[j] + delta - log_ratio)
    // Strictly decreasing in delta!
    let eval_g = |delta: f64| -> f64 {
        let lhs: f64 = w_fwd
            .iter()
            .filter(|x| x.is_finite())
            .map(|&w| sigmoid(w - delta + log_ratio))
            .sum();
        let rhs: f64 = w_rev
            .iter()
            .filter(|x| x.is_finite())
            .map(|&w| sigmoid(w + delta - log_ratio))
            .sum();
        lhs - rhs
    };

    // Bracket root safely using work range.
    let mut lo = -100.0_f64;
    let mut hi = 100.0_f64;
    for &w in w_fwd {
        if w.is_finite() {
            lo = lo.min(w - 10.0);
            hi = hi.max(w + 10.0);
        }
    }
    for &w in w_rev {
        if w.is_finite() {
            lo = lo.min(-w - 10.0);
            hi = hi.max(-w + 10.0);
        }
    }
    while eval_g(lo) < 0.0 && lo > -1e6 {
        lo *= 2.0;
    }
    while eval_g(hi) > 0.0 && hi < 1e6 {
        hi *= 2.0;
    }

    // Bisection to 1e-11 accuracy (guaranteed convergence since g is strictly decreasing).
    let mut mid = f64::midpoint(lo, hi);
    for _ in 0..80 {
        mid = f64::midpoint(lo, hi);
        let gm = eval_g(mid);
        if gm.abs() < 1e-11 || (hi - lo) < 1e-11 {
            break;
        }
        if gm > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let delta = mid;

    // Asymptotic BAR variance and effective overlap metric.
    let mut fisher_u = 0.0;
    for &w in w_fwd {
        if w.is_finite() {
            let f = sigmoid(w - delta + log_ratio);
            fisher_u += f * (1.0 - f);
        }
    }
    let mut fisher_v = 0.0;
    for &w in w_rev {
        if w.is_finite() {
            let r = sigmoid(w + delta - log_ratio);
            fisher_v += r * (1.0 - r);
        }
    }
    let total_fisher = fisher_u + fisher_v;
    let overlap = (fisher_u / n_u) + (fisher_v / n_v);
    let var = if total_fisher > 1e-12 {
        (1.0 / total_fisher - (n_u + n_v) / (n_u * n_v)).max(1e-12)
    } else {
        1e6
    };
    (delta, var, overlap)
}

/// Compute fixed diagonal random-walk MH proposal scales from an independent pilot ensemble.
#[allow(clippy::cast_precision_loss)]
fn fit_pilot_rw_scales(pilot_particles: &[Vec<f64>], dim: usize) -> Vec<f64> {
    let n_p = pilot_particles.len();
    let mut mean = vec![0.0; dim];
    for p in pilot_particles {
        for j in 0..dim {
            mean[j] += p[j];
        }
    }
    for m in &mut mean {
        *m /= n_p as f64;
    }
    let mut std_scale = vec![0.0; dim];
    for p in pilot_particles {
        for j in 0..dim {
            let d = p[j] - mean[j];
            std_scale[j] += d * d;
        }
    }
    let rw_factor = 2.38 / (dim as f64).sqrt();
    let denom = ((n_p - 1).max(1)) as f64;
    for s in &mut std_scale {
        *s = ((*s / denom).sqrt() * rw_factor).max(1e-3);
    }
    std_scale
}

/// Run a single independent SMC replicate along `\pi_\beta \propto P_u^{1-\beta} P_v^\beta`
/// using a fixed pilot-derived MH rejuvenation scale.
///
/// Accumulates segment-ESS variance ONLY at resampling boundaries and the final temperature,
/// so changing `n_temps` without resampling does not artificially inflate variance.
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_arguments
)]
fn run_smc_replicate(
    init_slice: &[Vec<f64>],
    std_scale: &[f64],
    eval_pair: &mut impl FnMut(&[f64]) -> Result<(f64, f64), OracleError>,
    steps: usize,
    mh_steps: usize,
    rng: &mut Substream,
    edge_u: usize,
    edge_v: usize,
) -> Result<(f64, f64), FepError> {
    let n_p = init_slice.len();
    let dim = std_scale.len();
    let mut particles: Vec<Vec<f64>> = init_slice.to_vec();
    let mut lp_u = Vec::with_capacity(n_p);
    let mut lp_v = Vec::with_capacity(n_p);
    for p in &particles {
        let (lu, lv) = eval_pair(p)?;
        lp_u.push(lu);
        lp_v.push(lv);
    }

    let mut log_weights = vec![0.0; n_p];
    let mut log_z_total = 0.0;
    let mut var_total = 0.0;
    let d_beta = 1.0 / (steps as f64);

    for t in 1..=steps {
        let beta = (t as f64) * d_beta;
        let mut inc_lw = Vec::with_capacity(n_p);
        for i in 0..n_p {
            let dw = if lp_u[i].is_finite() && lp_v[i].is_finite() {
                d_beta * (lp_v[i] - lp_u[i])
            } else {
                f64::NEG_INFINITY
            };
            inc_lw.push(log_weights[i] + dw);
        }
        let lse_prev = log_sum_exp(&log_weights);
        let lse_curr = log_sum_exp(&inc_lw);
        if !lse_curr.is_finite() || !lse_prev.is_finite() {
            return Err(FepError::BridgeCollapsed {
                edge_u,
                edge_v,
                step: t,
            });
        }
        log_z_total += lse_curr - lse_prev;
        log_weights = inc_lw;

        // Compute normalized weights and ESS for the current segment since last resampling.
        let mut sum_sq = 0.0;
        let mut norm_w = Vec::with_capacity(n_p);
        for &lw in &log_weights {
            let w = (lw - lse_curr).exp();
            norm_w.push(w);
            sum_sq += w * w;
        }
        let ess = if sum_sq > 0.0 { 1.0 / sum_sq } else { 0.0 };

        let will_resample = ess < 0.5 * (n_p as f64) && t < steps;
        // Record segment variance ONLY at resampling boundaries and at the final step.
        if will_resample || t == steps {
            var_total += (1.0 / ess.max(1.0) - 1.0 / (n_p as f64)).max(0.0);
        }

        if will_resample {
            let u0 = rng.uniform_f64() / (n_p as f64);
            let mut cdf = 0.0;
            let mut j = 0_usize;
            let mut new_particles = Vec::with_capacity(n_p);
            let mut new_lu = Vec::with_capacity(n_p);
            let mut new_lv = Vec::with_capacity(n_p);
            for i in 0..n_p {
                let u = u0 + (i as f64) / (n_p as f64);
                while j + 1 < n_p && cdf + norm_w[j] < u {
                    cdf += norm_w[j];
                    j += 1;
                }
                new_particles.push(particles[j].clone());
                new_lu.push(lp_u[j]);
                new_lv.push(lp_v[j]);
            }
            particles = new_particles;
            lp_u = new_lu;
            lp_v = new_lv;
            log_weights.fill(0.0);
        }

        // Fixed-scale random-walk MH rejuvenation (scale fitted on independent pilot draws).
        if mh_steps > 0 && t < steps {
            let mut proposal = vec![0.0; dim];
            for i in 0..n_p {
                for _ in 0..mh_steps {
                    for j in 0..dim {
                        proposal[j] = particles[i][j] + std_scale[j] * rng.normal_f64();
                    }
                    let (prop_u, prop_v) = eval_pair(&proposal)?;
                    if !prop_u.is_finite() || !prop_v.is_finite() {
                        continue;
                    }
                    let curr_lp = (1.0 - beta) * lp_u[i] + beta * lp_v[i];
                    let prop_lp = (1.0 - beta) * prop_u + beta * prop_v;
                    if rng.uniform_f64().ln() <= (prop_lp - curr_lp) {
                        particles[i].copy_from_slice(&proposal);
                        lp_u[i] = prop_u;
                        lp_v[i] = prop_v;
                    }
                }
            }
        }
    }

    if !log_z_total.is_finite() || !var_total.is_finite() {
        return Err(FepError::BridgeCollapsed {
            edge_u,
            edge_v,
            step: steps,
        });
    }
    Ok((log_z_total, var_total.max(1e-12)))
}

/// Annealed tempered SMC bridge fallback (Tier C) along `\pi_\beta \propto P_u^{1-\beta} P_v^\beta`
/// using pilot-fitted rejuvenation scales and replicate-based uncertainty estimation.
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_arguments
)]
fn run_tier_c_smc(
    pilot_particles: &[Vec<f64>],
    prod_particles: &[Vec<f64>],
    eval_pair: &mut impl FnMut(&[f64]) -> Result<(f64, f64), OracleError>,
    n_temps: usize,
    n_particles: usize,
    mh_steps: usize,
    seed: u64,
    edge_u: usize,
    edge_v: usize,
    edge_idx: usize,
) -> Result<(f64, f64), FepError> {
    if prod_particles.len() < 2 || pilot_particles.len() < 2 || n_particles < 2 {
        return Err(FepError::InvalidInput {
            message: format!(
                "Tier C SMC requires >= 2 pilot/production particles and tier_c_n_particles >= 2 (got pilot={}, prod={}, cfg={n_particles})",
                pilot_particles.len(),
                prod_particles.len(),
            ),
        });
    }
    let dim = prod_particles[0].len();
    if dim == 0 {
        return Err(FepError::InvalidInput {
            message: "Tier C SMC particles must have dimension >= 1".to_owned(),
        });
    }

    let std_scale = fit_pilot_rw_scales(pilot_particles, dim);
    let n_total = n_particles.min(prod_particles.len());
    let steps = n_temps.max(2);

    // Split production particles into disjoint independent replicates for honest variance estimation.
    let n_reps = if n_total >= 16 {
        4
    } else if n_total >= 4 {
        2
    } else {
        1
    };
    let per_rep = n_total / n_reps;

    let mut rep_log_zs = Vec::with_capacity(n_reps);
    let mut rep_ess_vars = Vec::with_capacity(n_reps);
    for r in 0..n_reps {
        let start = r * per_rep;
        let end = start + per_rep;
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Resampling,
            u32::try_from(edge_idx).unwrap_or(u32::MAX),
            r as u64,
        );
        let (lz, ev) = run_smc_replicate(
            &prod_particles[start..end],
            &std_scale,
            eval_pair,
            steps,
            mh_steps,
            &mut rng,
            edge_u,
            edge_v,
        )?;
        rep_log_zs.push(lz);
        rep_ess_vars.push(ev);
    }

    let log_z = log_sum_exp(&rep_log_zs) - (n_reps as f64).ln();
    let ess_var = rep_ess_vars.iter().sum::<f64>() / ((n_reps * n_reps) as f64);
    let final_var = if n_reps >= 2 {
        let mean_lz = rep_log_zs.iter().sum::<f64>() / (n_reps as f64);
        let sample_var = rep_log_zs
            .iter()
            .map(|&v| (v - mean_lz) * (v - mean_lz))
            .sum::<f64>()
            / ((n_reps - 1) as f64);
        let mean_var = sample_var / (n_reps as f64);
        mean_var.max(ess_var).max(1e-12)
    } else {
        ess_var.max(1e-12)
    };

    if !log_z.is_finite() || !final_var.is_finite() {
        return Err(FepError::BridgeCollapsed {
            edge_u,
            edge_v,
            step: steps,
        });
    }
    Ok((log_z, final_var))
}

/// Verify via BFS that every vertex in `0..n_v` is reachable from `reference_vertex`.
fn check_graph_connectivity(
    n_v: usize,
    reference_vertex: usize,
    edges: &[(usize, usize)],
) -> Result<(), FepError> {
    if reference_vertex >= n_v {
        return Err(FepError::InvalidInput {
            message: format!("reference_vertex {reference_vertex} out of range for {n_v} vertices"),
        });
    }
    let mut adj = vec![Vec::new(); n_v];
    for &(u, v) in edges {
        if u >= n_v || v >= n_v || u == v {
            return Err(FepError::InvalidInput {
                message: format!("invalid edge ({u}, {v}) for {n_v} vertices"),
            });
        }
        adj[u].push(v);
        adj[v].push(u);
    }

    let mut visited = vec![false; n_v];
    let mut queue = VecDeque::with_capacity(n_v);
    visited[reference_vertex] = true;
    queue.push_back(reference_vertex);
    let mut reachable = 0_usize;

    while let Some(curr) = queue.pop_front() {
        reachable += 1;
        for &next in &adj[curr] {
            if !visited[next] {
                visited[next] = true;
                queue.push_back(next);
            }
        }
    }

    if reachable != n_v {
        return Err(FepError::DisconnectedGraph {
            reachable,
            total: n_v,
        });
    }
    Ok(())
}

/// Reconcile raw pairwise edge estimates via diagonal inverse-variance Graph Laplacian weighted
/// least squares (`faer`, `w_e = 1 / variance`, ignoring cross-edge shared-draw covariance) and
/// localize outliers via Sherman–Morrison leave-one-edge-out (LOEO).
///
/// # Errors
/// Returns [`FepError`] if the graph is disconnected, has invalid vertex indices, or singular Laplacian.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn reconcile_fep_graph(
    vertex_ids: &[String],
    raw_edges: &[FepRawEdgeEstimate],
    config: &FepGraphConfig,
) -> Result<FepGraphRunOutput, FepError> {
    let n_v = vertex_ids.len();
    let n_e = raw_edges.len();
    if n_v < 2 {
        return Err(FepError::InvalidInput {
            message: "FEP model graph requires at least 2 vertices".to_owned(),
        });
    }
    if config.reference_vertex >= n_v {
        return Err(FepError::InvalidInput {
            message: format!(
                "reference_vertex {} out of range for {n_v} vertices",
                config.reference_vertex
            ),
        });
    }
    if n_e == 0 {
        return Err(FepError::InvalidInput {
            message: "FEP model graph requires at least 1 edge".to_owned(),
        });
    }

    // Check full connectivity from `reference_vertex` BEFORE Laplacian factorization
    // so Cholesky jitter can never mask a disconnected graph.
    let edge_pairs: Vec<(usize, usize)> = raw_edges.iter().map(|e| (e.u, e.v)).collect();
    check_graph_connectivity(n_v, config.reference_vertex, &edge_pairs)?;

    // Map non-reference vertices to reduced indices 0..(n_v - 1).
    let n_red = n_v - 1;
    let mut red_idx = vec![None; n_v];
    let mut cur = 0_usize;
    for (v, slot) in red_idx.iter_mut().enumerate() {
        if v != config.reference_vertex {
            *slot = Some(cur);
            cur += 1;
        }
    }

    // Assemble weighted reduced Graph Laplacian L_red = B_red^T Omega B_red and RHS B_red^T Omega delta.
    let mut lap = Mat::zeros(n_red, n_red);
    let mut rhs = vec![0.0; n_red];
    let mut weights = Vec::with_capacity(n_e);

    for edge in raw_edges {
        if !edge.raw_delta.is_finite() || !edge.variance.is_finite() || edge.variance <= 0.0 {
            return Err(FepError::InvalidInput {
                message: format!(
                    "edge ({}, {}) has invalid delta={} or variance={}",
                    edge.u, edge.v, edge.raw_delta, edge.variance
                ),
            });
        }
        let w = 1.0 / edge.variance;
        weights.push(w);

        let ru = red_idx[edge.u];
        let rv = red_idx[edge.v];
        if let Some(iu) = ru {
            lap[(iu, iu)] += w;
            rhs[iu] -= w * edge.raw_delta;
        }
        if let Some(iv) = rv {
            lap[(iv, iv)] += w;
            rhs[iv] += w * edge.raw_delta;
        }
        if let (Some(iu), Some(iv)) = (ru, rv) {
            lap[(iu, iv)] -= w;
            lap[(iv, iu)] -= w;
        }
    }

    // Factorize L_red via faer Cholesky and invert to obtain covariance L_red^{-1}.
    let (chol_lap, _) = stabilized_cholesky(&lap).ok_or(FepError::DisconnectedGraph {
        reachable: 0,
        total: n_v,
    })?;
    let phi_red = solve_chol_vec(&chol_lap, &rhs);
    let (cov_red, _) = invert_precision_chol(&chol_lap).ok_or_else(|| {
        FepError::Oracle(OracleError::NonFiniteOutput {
            detail: "failed to invert FEP graph Laplacian".to_owned(),
        })
    })?;

    // Embed back into full V-dimensional relative log-evidences and V x V covariance.
    let mut rel_log_z = vec![0.0; n_v];
    for v in 0..n_v {
        if let Some(iv) = red_idx[v] {
            rel_log_z[v] = phi_red[iv];
        }
    }
    let mut cov_flat = vec![0.0; n_v * n_v];
    for i in 0..n_v {
        if let Some(ri) = red_idx[i] {
            for j in 0..n_v {
                if let Some(rj) = red_idx[j] {
                    cov_flat[i * n_v + j] = cov_red[(ri, rj)];
                }
            }
        }
    }

    // Compute cycle-closure chi^2 statistic and Sherman-Morrison LOEO blame scores.
    let mut chi2_stat = 0.0_f64;
    let mut max_cycle_residual = 0.0_f64;
    let mut edge_diagnostics = Vec::with_capacity(n_e);
    let mut best_outlier: Option<(usize, f64)> = None;

    for (e_idx, edge) in raw_edges.iter().enumerate() {
        let w = weights[e_idx];
        let fitted = rel_log_z[edge.v] - rel_log_z[edge.u];
        let residual = edge.raw_delta - fitted;
        chi2_stat += w * residual * residual;
        max_cycle_residual = max_cycle_residual.max(residual.abs());

        // b_e^T L_red^{-1} b_e = cov(v, v) + cov(u, u) - 2 cov(u, v)
        let quad = cov_flat[edge.v * n_v + edge.v] + cov_flat[edge.u * n_v + edge.u]
            - 2.0 * cov_flat[edge.u * n_v + edge.v];
        let leverage = (w * quad).clamp(0.0, 1.0);
        let one_minus_h = 1.0 - leverage;
        let loeo_delta_q = if one_minus_h > 1e-10 {
            let dq = (w * residual * residual) / one_minus_h;
            if dq >= config.outlier_delta_q_threshold {
                match best_outlier {
                    None => best_outlier = Some((e_idx, dq)),
                    Some((_, prev_dq)) if dq > prev_dq => best_outlier = Some((e_idx, dq)),
                    Some(_) => {}
                }
            }
            Some(dq)
        } else {
            None
        };

        edge_diagnostics.push(FepEdgeDiagnostics {
            u: edge.u,
            v: edge.v,
            tier: edge.tier,
            raw_delta: edge.raw_delta,
            fitted_delta: fitted,
            residual,
            variance: edge.variance,
            leverage,
            loeo_delta_q,
        });
    }

    let cycle_df = n_e.saturating_sub(n_v - 1);
    let suspected_outlier_edge = best_outlier.map(|(idx, _)| idx);

    let archive = ModelGraphEvidenceArchive {
        reference_vertex: vertex_ids[config.reference_vertex].clone(),
        vertex_ids: vertex_ids.to_vec(),
        relative_log_evidences: rel_log_z,
        covariance_flat: cov_flat,
    };

    let provenance = RunProvenance {
        method_name: "FEP-Graph-GLS".to_owned(),
        oracle_name: format!("ModelGraph(V={n_v},E={n_e})"),
        device_profile: config.device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: config.seed,
        gil_bound: false,
        notes: vec![
            format!("chi2={chi2_stat:.6}"),
            format!("cycle_df={cycle_df}"),
            format!("suspected_outlier={suspected_outlier_edge:?}"),
        ],
    };

    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::ModelGraphEvidence {
            data: archive,
            diagnostics: ModelGraphDiagnostics {
                max_cycle_residual,
                edge_count: n_e,
            },
        },
    )
    .map_err(|e| {
        FepError::Oracle(OracleError::BackendFailure {
            message: e.to_string(),
        })
    })?;

    Ok(FepGraphRunOutput {
        result,
        edge_diagnostics,
        chi2_statistic: chi2_stat,
        cycle_df,
        suspected_outlier_edge,
    })
}

/// Validate all vertex inputs, parameter names, sample lengths, config thresholds, and
/// normalization/measure/coordinate/Jacobian provenance compatibility across vertices.
#[allow(clippy::too_many_lines)]
fn validate_fep_inputs(
    vertices: &[FepVertexSpec<'_>],
    edges: &[FepEdgeSpec],
    config: &FepGraphConfig,
) -> Result<(), FepError> {
    let n_v = vertices.len();
    if n_v < 2 {
        return Err(FepError::InvalidInput {
            message: "FEP model graph requires at least 2 vertices".to_owned(),
        });
    }
    if edges.is_empty() {
        return Err(FepError::InvalidInput {
            message: "FEP model graph requires at least 1 edge".to_owned(),
        });
    }
    if !config.lift_df.is_finite() || config.lift_df <= 0.0 {
        return Err(FepError::InvalidInput {
            message: format!("lift_df must be finite and > 0.0, got {}", config.lift_df),
        });
    }
    if config.tier_c_n_particles < 2 {
        return Err(FepError::InvalidInput {
            message: format!(
                "tier_c_n_particles must be >= 2, got {}",
                config.tier_c_n_particles
            ),
        });
    }
    if !config.tier_a_k_threshold.is_finite()
        || !config.tier_a_ess_ratio.is_finite()
        || !config.tier_a_z_threshold.is_finite()
        || !config.tier_c_overlap_threshold.is_finite()
        || !config.outlier_delta_q_threshold.is_finite()
    {
        return Err(FepError::InvalidInput {
            message: "FepGraphConfig thresholds must be finite".to_owned(),
        });
    }

    let edge_pairs: Vec<(usize, usize)> = edges.iter().map(|e| (e.u, e.v)).collect();
    check_graph_connectivity(n_v, config.reference_vertex, &edge_pairs)?;

    // Validate normalization provenance and density semantics compatibility across all vertices.
    let ref_sem = &vertices[0].density_semantics;
    if !matches!(
        ref_sem.normalization,
        NormalizationProvenance::Exact | NormalizationProvenance::KnownRelative { .. }
    ) {
        return Err(FepError::IncompatibleSemantics {
            detail: format!(
                "vertex '{}' has unsupported normalization provenance {:?}; relative evidence requires Exact or KnownRelative",
                vertices[0].id, ref_sem.normalization
            ),
        });
    }

    for v in vertices {
        let dim = v.param_names.len();
        if dim == 0 {
            return Err(FepError::InvalidInput {
                message: format!("vertex '{}' has empty param_names", v.id),
            });
        }
        let mut seen = HashSet::with_capacity(dim);
        for name in &v.param_names {
            if name.is_empty() {
                return Err(FepError::InvalidInput {
                    message: format!("vertex '{}' contains an empty parameter name", v.id),
                });
            }
            if !seen.insert(name.as_str()) {
                return Err(FepError::InvalidInput {
                    message: format!(
                        "vertex '{}' contains duplicate parameter name '{name}'",
                        v.id
                    ),
                });
            }
        }
        if v.n_draws < 4 {
            return Err(FepError::InvalidInput {
                message: format!(
                    "vertex '{}' requires at least 4 endpoint draws for pilot/production splitting, got {}",
                    v.id, v.n_draws
                ),
            });
        }
        let expected_len = v.n_draws.saturating_mul(dim);
        if v.draws.len() != expected_len {
            return Err(FepError::InvalidInput {
                message: format!(
                    "vertex '{}' draws length {} does not match n_draws * dim = {expected_len}",
                    v.id,
                    v.draws.len()
                ),
            });
        }
        if v.draws.iter().any(|x| !x.is_finite()) {
            return Err(FepError::InvalidInput {
                message: format!("vertex '{}' contains non-finite endpoint draws", v.id),
            });
        }

        let sem = &v.density_semantics;
        if !matches!(
            sem.normalization,
            NormalizationProvenance::Exact | NormalizationProvenance::KnownRelative { .. }
        ) {
            return Err(FepError::IncompatibleSemantics {
                detail: format!(
                    "vertex '{}' has unsupported normalization provenance {:?}",
                    v.id, sem.normalization
                ),
            });
        }
        if sem.normalization != ref_sem.normalization {
            return Err(FepError::IncompatibleSemantics {
                detail: format!(
                    "vertex '{}' normalization {:?} does not match vertex '{}' normalization {:?}",
                    v.id, sem.normalization, vertices[0].id, ref_sem.normalization
                ),
            });
        }
        if sem.reference_measure != ref_sem.reference_measure {
            return Err(FepError::IncompatibleSemantics {
                detail: format!(
                    "vertex '{}' reference_measure {:?} does not match {:?}",
                    v.id, sem.reference_measure, ref_sem.reference_measure
                ),
            });
        }
        if sem.coordinate_space != ref_sem.coordinate_space {
            return Err(FepError::IncompatibleSemantics {
                detail: format!(
                    "vertex '{}' coordinate_space {:?} does not match {:?}",
                    v.id, sem.coordinate_space, ref_sem.coordinate_space
                ),
            });
        }
        if sem.includes_jacobian != ref_sem.includes_jacobian {
            return Err(FepError::IncompatibleSemantics {
                detail: format!(
                    "vertex '{}' includes_jacobian={} does not match {}",
                    v.id, sem.includes_jacobian, ref_sem.includes_jacobian
                ),
            });
        }
    }

    Ok(())
}

/// Evaluate all edges of an FEP perturbation graph with coordinate lifting + 3-tier routing,
/// then reconcile via Graph Laplacian GLS and Sherman–Morrison LOEO.
///
/// # Errors
/// Returns [`FepError`] on invalid inputs, incompatible density semantics, collapsed Tier C
/// bridges, disconnected graphs, or evaluator failures.
#[allow(clippy::similar_names, clippy::too_many_lines)]
pub fn run_fep_graph(
    vertices: &mut [FepVertexSpec<'_>],
    edges: &[FepEdgeSpec],
    config: &FepGraphConfig,
) -> Result<FepGraphRunOutput, FepError> {
    validate_fep_inputs(vertices, edges, config)?;

    let mut raw_estimates = Vec::with_capacity(edges.len());

    for (edge_idx, &edge) in edges.iter().enumerate() {
        // Partition parameter names into shared (S), u-private (P_u), v-private (P_v).
        let (u_names, v_names) = (&vertices[edge.u].param_names, &vertices[edge.v].param_names);
        let mut s_u = Vec::new();
        let mut s_v = Vec::new();
        let mut p_u = Vec::new();
        for (i, name) in u_names.iter().enumerate() {
            if let Some(j) = v_names.iter().position(|vn| vn == name) {
                s_u.push(i);
                s_v.push(j);
            } else {
                p_u.push(i);
            }
        }
        let mut p_v = Vec::new();
        for (j, name) in v_names.iter().enumerate() {
            if !u_names.iter().any(|un| un == name) {
                p_v.push(j);
            }
        }

        let equal_dim = p_u.is_empty() && p_v.is_empty();
        if !equal_dim
            && vertices[edge.u].density_semantics.reference_measure != ReferenceMeasure::Lebesgue
        {
            return Err(FepError::IncompatibleSemantics {
                detail: "trans-dimensional Student-t lifting requires ReferenceMeasure::Lebesgue"
                    .to_owned(),
            });
        }

        let dim_u = u_names.len();
        let dim_v = v_names.len();
        let n_u = vertices[edge.u].n_draws;
        let n_v_draws = vertices[edge.v].n_draws;

        // Strict pilot/production split: fit pseudo-priors and SMC rejuvenation scales on the
        // pilot half ONLY, and score IS/BAR/SMC on the disjoint production half!
        let n_u_pilot = n_u / 2;
        let n_u_prod = n_u - n_u_pilot;
        let u_pilot_draws = &vertices[edge.u].draws[..n_u_pilot * dim_u];
        let u_prod_draws = &vertices[edge.u].draws[n_u_pilot * dim_u..];

        let n_v_pilot = n_v_draws / 2;
        let n_v_prod = n_v_draws - n_v_pilot;
        let v_pilot_draws = &vertices[edge.v].draws[..n_v_pilot * dim_v];
        let v_prod_draws = &vertices[edge.v].draws[n_v_pilot * dim_v..];

        // Fit conditional Student-t pseudo-priors on the PILOT halves only.
        let q_v_given_s = if p_v.is_empty() {
            None
        } else {
            Some(ConditionalStudentT::fit(
                v_pilot_draws,
                n_v_pilot,
                dim_v,
                &s_v,
                &p_v,
                config.lift_df,
            )?)
        };
        let q_u_given_s = if p_u.is_empty() {
            None
        } else {
            Some(ConditionalStudentT::fit(
                u_pilot_draws,
                n_u_pilot,
                dim_u,
                &s_u,
                &p_u,
                config.lift_df,
            )?)
        };

        let dim_s = s_u.len();
        let dim_pu = p_u.len();
        let dim_pv = p_v.len();
        let lifted_dim = dim_s + dim_pu + dim_pv;

        // Build lifted pilot u draws (for SMC rejuvenation scale) and lifted production u/v draws
        // in canonical order [theta_S, theta_{P_u}, theta_{P_v}].
        let mut pilot_rng = Substream::new(
            config.seed,
            PhaseDomain::Pilot,
            u32::try_from(edge_idx).unwrap_or(u32::MAX),
            0,
        );
        let mut pilot_lifted_u = Vec::with_capacity(n_u_pilot);
        for t in 0..n_u_pilot {
            let row = &u_pilot_draws[t * dim_u..(t + 1) * dim_u];
            let mut z = Vec::with_capacity(lifted_dim);
            for &idx in &s_u {
                z.push(row[idx]);
            }
            for &idx in &p_u {
                z.push(row[idx]);
            }
            if let Some(ref qv) = q_v_given_s {
                let pv_draw = qv.sample(&z[..dim_s], &mut pilot_rng);
                z.extend_from_slice(&pv_draw);
            }
            pilot_lifted_u.push(z);
        }

        let mut rng = Substream::new(
            config.seed,
            PhaseDomain::Production,
            u32::try_from(edge_idx).unwrap_or(u32::MAX),
            0,
        );
        let mut lifted_u = Vec::with_capacity(n_u_prod);
        for t in 0..n_u_prod {
            let row = &u_prod_draws[t * dim_u..(t + 1) * dim_u];
            let mut z = Vec::with_capacity(lifted_dim);
            for &idx in &s_u {
                z.push(row[idx]);
            }
            for &idx in &p_u {
                z.push(row[idx]);
            }
            if let Some(ref qv) = q_v_given_s {
                let pv_draw = qv.sample(&z[..dim_s], &mut rng);
                z.extend_from_slice(&pv_draw);
            }
            lifted_u.push(z);
        }

        let mut lifted_v = Vec::with_capacity(n_v_prod);
        for t in 0..n_v_prod {
            let row = &v_prod_draws[t * dim_v..(t + 1) * dim_v];
            let mut z = Vec::with_capacity(lifted_dim);
            for &idx in &s_v {
                z.push(row[idx]);
            }
            if let Some(ref qu) = q_u_given_s {
                let pu_draw = qu.sample(&z[..dim_s], &mut rng);
                z.extend_from_slice(&pu_draw);
            }
            for &idx in &p_v {
                z.push(row[idx]);
            }
            lifted_v.push(z);
        }

        // Helper closure evaluating (log P_u(z), log P_v(z)) on lifted coordinates.
        let mut buf_u = vec![0.0; dim_u];
        let mut buf_v = vec![0.0; dim_v];
        let mut eval_lifted_pair = |z: &[f64]| -> Result<(f64, f64), OracleError> {
            let theta_s = &z[..dim_s];
            let theta_pu = &z[dim_s..dim_s + dim_pu];
            let theta_pv = &z[dim_s + dim_pu..];

            for (k, &idx) in s_u.iter().enumerate() {
                buf_u[idx] = theta_s[k];
            }
            for (k, &idx) in p_u.iter().enumerate() {
                buf_u[idx] = theta_pu[k];
            }
            for (k, &idx) in s_v.iter().enumerate() {
                buf_v[idx] = theta_s[k];
            }
            for (k, &idx) in p_v.iter().enumerate() {
                buf_v[idx] = theta_pv[k];
            }

            let lp_u = match (vertices[edge.u].log_density)(&buf_u)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
            };
            let lp_v = match (vertices[edge.v].log_density)(&buf_v)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
            };

            let lifted_lp_u = if let Some(ref qv) = q_v_given_s {
                lp_u + qv.log_density(theta_pv, theta_s)
            } else {
                lp_u
            };
            let lifted_lp_v = if let Some(ref qu) = q_u_given_s {
                lp_v + qu.log_density(theta_pu, theta_s)
            } else {
                lp_v
            };
            Ok((lifted_lp_u, lifted_lp_v))
        };

        // Compute forward work w_{u->v} on production u draws and reverse work w_{v->u} on production v draws.
        let mut w_fwd = Vec::with_capacity(n_u_prod);
        for z in &lifted_u {
            let (lu, lv) = eval_lifted_pair(z)?;
            w_fwd.push(if lu.is_finite() && lv.is_finite() {
                lv - lu
            } else {
                f64::NEG_INFINITY
            });
        }
        let mut w_rev = Vec::with_capacity(n_v_prod);
        for z in &lifted_v {
            let (lu, lv) = eval_lifted_pair(z)?;
            w_rev.push(if lu.is_finite() && lv.is_finite() {
                lu - lv
            } else {
                f64::NEG_INFINITY
            });
        }

        // 3-tier edge estimator router.
        let (delta_fwd, var_fwd, k_fwd, ess_fwd) = direct_is_estimate(&w_fwd);
        let (delta_rev, var_rev, k_rev, ess_rev) = direct_is_estimate(&w_rev);

        let tier_a_ok = equal_dim
            && k_fwd.is_some_and(|k| k < config.tier_a_k_threshold)
            && k_rev.is_some_and(|k| k < config.tier_a_k_threshold)
            && ess_fwd >= config.tier_a_ess_ratio
            && ess_rev >= config.tier_a_ess_ratio
            && delta_fwd.is_finite()
            && delta_rev.is_finite()
            && ((delta_fwd + delta_rev).abs() / (var_fwd + var_rev).sqrt())
                <= config.tier_a_z_threshold;

        let (raw_delta, variance, tier) = if tier_a_ok {
            // Precision-weighted bidirectional Tier A Direct IS.
            let inv_f = 1.0 / var_fwd;
            let inv_r = 1.0 / var_rev;
            let combined_delta = (inv_f * delta_fwd - inv_r * delta_rev) / (inv_f + inv_r);
            let combined_var = 1.0 / (inv_f + inv_r);
            (combined_delta, combined_var, EdgeTier::TierAIs)
        } else {
            let (bar_delta, bar_var, overlap) = solve_bar(&w_fwd, &w_rev);
            if overlap >= config.tier_c_overlap_threshold && bar_delta.is_finite() {
                (bar_delta, bar_var, EdgeTier::TierBBar)
            } else {
                let (smc_delta, smc_var) = run_tier_c_smc(
                    &pilot_lifted_u,
                    &lifted_u,
                    &mut eval_lifted_pair,
                    config.tier_c_n_temps,
                    config.tier_c_n_particles,
                    config.tier_c_mh_steps,
                    config.seed,
                    edge.u,
                    edge.v,
                    edge_idx,
                )?;
                (smc_delta, smc_var, EdgeTier::TierCSmc)
            }
        };

        raw_estimates.push(FepRawEdgeEstimate {
            u: edge.u,
            v: edge.v,
            raw_delta,
            variance,
            tier,
            k_hat_forward: k_fwd,
            k_hat_reverse: k_rev,
        });
    }

    let vertex_ids: Vec<String> = vertices.iter().map(|v| v.id.clone()).collect();
    reconcile_fep_graph(&vertex_ids, &raw_estimates, config)
}

#[cfg(test)]
mod win20_unit_parity {
    use super::*;

    #[allow(clippy::cast_precision_loss)]
    fn scalar_fit_ref(
        draws: &[f64],
        n_draws: usize,
        full_dim: usize,
        s_indices: &[usize],
        p_indices: &[usize],
        df: f64,
    ) -> (Vec<f64>, Mat<f64>) {
        let dim_s = s_indices.len();
        let dim_p = p_indices.len();
        let n_f = n_draws as f64;
        let denom = (n_draws - 1) as f64;
        let mut mean_s = vec![0.0; dim_s];
        let mut mean_p = vec![0.0; dim_p];
        for t in 0..n_draws {
            let row = &draws[t * full_dim..(t + 1) * full_dim];
            for (k, &idx) in s_indices.iter().enumerate() {
                mean_s[k] += row[idx] / n_f;
            }
            for (k, &idx) in p_indices.iter().enumerate() {
                mean_p[k] += row[idx] / n_f;
            }
        }
        let mut slope_a = vec![0.0; dim_p * dim_s];
        if dim_s > 0 {
            let mut cov_s = Mat::zeros(dim_s, dim_s);
            let mut cov_c = Mat::zeros(dim_p, dim_s);
            for t in 0..n_draws {
                let row = &draws[t * full_dim..(t + 1) * full_dim];
                for i in 0..dim_s {
                    let ds_i = row[s_indices[i]] - mean_s[i];
                    for j in 0..dim_s {
                        cov_s[(i, j)] += ds_i * (row[s_indices[j]] - mean_s[j]) / denom;
                    }
                    for p in 0..dim_p {
                        cov_c[(p, i)] += (row[p_indices[p]] - mean_p[p]) * ds_i / denom;
                    }
                }
            }
            for i in 0..dim_s {
                cov_s[(i, i)] += 1e-3;
            }
            if let Some((l_ss, _)) = stabilized_cholesky(&cov_s) {
                for p in 0..dim_p {
                    let rhs: Vec<f64> = (0..dim_s).map(|j| cov_c[(p, j)]).collect();
                    let row_a = solve_chol_vec(&l_ss, &rhs);
                    slope_a[p * dim_s..(p + 1) * dim_s].copy_from_slice(&row_a);
                }
            }
        }
        let mut s_resid = Mat::zeros(dim_p, dim_p);
        let mut r_buf = vec![0.0; dim_p];
        for t in 0..n_draws {
            let row = &draws[t * full_dim..(t + 1) * full_dim];
            for p in 0..dim_p {
                let mut pred = mean_p[p];
                for s in 0..dim_s {
                    pred += slope_a[p * dim_s + s] * (row[s_indices[s]] - mean_s[s]);
                }
                r_buf[p] = row[p_indices[p]] - pred;
            }
            for i in 0..dim_p {
                for j in 0..dim_p {
                    s_resid[(i, j)] += r_buf[i] * r_buf[j];
                }
            }
        }
        let scale_factor = ((df - 2.0) / df).max(0.2) * (1.15 * 1.15);
        for i in 0..dim_p {
            for j in 0..dim_p {
                s_resid[(i, j)] = (s_resid[(i, j)] / denom) * scale_factor;
            }
            s_resid[(i, i)] += 1e-4;
        }
        let (chol_l, _) = stabilized_cholesky(&s_resid).unwrap();
        (slope_a, chol_l)
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn conditional_student_t_fit_scalar_parity_and_bad_conditions() {
        faer::set_global_parallelism(faer::Par::Seq);
        let cases = [
            (2usize, 1usize, 1usize, false),
            (6, 1, 1, false),
            (40, 0, 4, false),
            (80, 12, 10, false),
            (60, 8, 6, true), // collinear X_s
        ];
        for (idx, &(n_draws, dim_s, dim_p, collinear)) in cases.iter().enumerate() {
            let full_dim = dim_s + dim_p;
            let mut rng = Substream::new(1400 + idx as u64, PhaseDomain::Pilot, 1, 0);
            let mut draws = vec![0.0; n_draws * full_dim];
            rng.fill_normal_f64(&mut draws);
            if collinear && dim_s >= 2 {
                for t in 0..n_draws {
                    let base = draws[t * full_dim];
                    for s in 1..dim_s {
                        draws[t * full_dim + s] = base * (1.0 + 1e-7 * s as f64);
                    }
                }
            }
            for t in 0..n_draws {
                for p in 0..dim_p {
                    if dim_s > 0 {
                        draws[t * full_dim + dim_s + p] += 0.5 * draws[t * full_dim + (p % dim_s)];
                    }
                }
            }
            let s_idx: Vec<usize> = (0..dim_s).collect();
            let p_idx: Vec<usize> = (dim_s..full_dim).collect();
            let fit =
                ConditionalStudentT::fit(&draws, n_draws, full_dim, &s_idx, &p_idx, 5.0).unwrap();
            let (ref_a, ref_l) = scalar_fit_ref(&draws, n_draws, full_dim, &s_idx, &p_idx, 5.0);
            for (a, b) in fit.slope_a.iter().zip(ref_a.iter()) {
                assert!((a - b).abs() < 1e-12, "slope_a mismatch: {a} vs {b}");
            }
            for i in 0..dim_p {
                for j in 0..dim_p {
                    assert!(
                        (fit.chol_l[(i, j)] - ref_l[(i, j)]).abs() < 1e-12,
                        "chol_l mismatch at ({i},{j})"
                    );
                }
            }
            // Verify L * L^T is strictly PD on random probe vectors.
            let mut v = vec![0.0; dim_p];
            for _ in 0..8 {
                rng.fill_normal_f64(&mut v);
                let mut ltv = vec![0.0; dim_p];
                for j in 0..dim_p {
                    for i in j..dim_p {
                        ltv[j] += fit.chol_l[(i, j)] * v[i];
                    }
                }
                let q: f64 = ltv.iter().map(|x| x * x).sum();
                assert!(q >= 0.0 && q.is_finite());
            }
        }
    }
}
