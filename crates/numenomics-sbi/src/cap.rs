//! Regime A: Compositional Amortised Block Proposals (`CAP`, Harlequin #17).
//!
//! Amortizes small 2--4D atomic factor conditionals `q_psi(theta_block | s(data_block), phi)`
//! with:
//! - Permutation-invariant [`DeepSetEncoder`] (elementwise MLP + mean / scaled-sum / max pooling)
//!   for variable trial count `M` and compositional scaling to arbitrary plate size `N`.
//! - Exact analytically normalized, exactly samplable density heads (NO ODE flow matching):
//!   - [`StudentTMixtureHead`]: Conditional Multivariate Student-$t_\nu$ Mixture with full
//!     lower-triangular Cholesky precision factors.
//!   - [`RqsCouplingHead`]: Exact-Jacobian Conditional Rational-Quadratic Spline coupling flow.
//! - Exact backprop + Adam training on NLL warm-start AND the sampler-cost $\chi^2$ objective
//!   `log E_pi[pi / q_def]` with defensive prior/Student-$t$ component weight `lambda`.
//! - Exact Block Conditional SIR (`block_csir_step`) with Rao-Blackwellized expectations,
//!   unbiased block evidence `Z_hat`, the Square-Root Allocation Law `K_i*`, and online
//!   self-distillation (`distill_exact_draws`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::adapter::{
    DefensiveComponent, ExternalProposalAdapter, PriorDefensiveProposal, ProposalContext,
    ProposalScope, StudentTDefensiveProposal,
};
use crate::nn::{
    AdamState, Linear, RQS_MAX_BINS, ResMlp, ResMlpCache, ResMlpGrads, ln_gamma, log_add_exp,
    log_pdf_standard_normal, log_pdf_standard_t, log_sum_exp, rqs_backward_1d, rqs_forward_1d,
    rqs_inverse_1d, rqs_params_per_dim, sample_categorical, sample_chi2, sample_standard_t,
    shuffle_indices, silu, silu_deriv,
};

/// Clamping range for log-diagonal precision entries `a_{k,i}` (`P_k[i,i] = exp(a_{k,i})`).
const LOG_DIAG_CLAMP: f64 = 3.5;

// ============================================================================
// Equivariant Permutation-Invariant DeepSet Encoder
// ============================================================================

/// Permutation-invariant `DeepSets` encoder for variable trial count `M`:
///
/// Maps `items: &[Vec<f64>]` (each in `R^{item_dim}`) and global hyperparameters `phi`
/// (in `R^{hyper_dim}`) via:
/// `e_m = phi_elem(x_m)` -> `[mean(e), sum(e)/sqrt(M), max(e), phi]` -> `rho(.)` in `R^{summary_dim}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepSetEncoder {
    item_dim: usize,
    hyper_dim: usize,
    elem_hidden: usize,
    summary_dim: usize,
    elem_l0: Linear,
    elem_l1: Linear,
    post_mlp: ResMlp,
}

#[derive(Clone, Debug)]
struct DeepSetCache {
    n_items: usize,
    z0: Vec<Vec<f64>>,
    h0: Vec<Vec<f64>>,
    z1: Vec<Vec<f64>>,
    argmax: Vec<usize>,
    pooled_input: Vec<f64>,
    post_cache: ResMlpCache,
}

#[derive(Clone, Debug)]
struct DeepSetGrads {
    gw0: Vec<f64>,
    gb0: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    post: ResMlpGrads,
}

impl DeepSetGrads {
    fn zeros_like(enc: &DeepSetEncoder) -> Self {
        Self {
            gw0: vec![0.0; enc.elem_l0.w.len()],
            gb0: vec![0.0; enc.elem_l0.b.len()],
            gw1: vec![0.0; enc.elem_l1.w.len()],
            gb1: vec![0.0; enc.elem_l1.b.len()],
            post: ResMlpGrads::zeros_like(&enc.post_mlp),
        }
    }

    fn zero(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.post.zero();
    }

    fn append_to(&self, dst: &mut Vec<f64>) {
        dst.extend_from_slice(&self.gw0);
        dst.extend_from_slice(&self.gb0);
        dst.extend_from_slice(&self.gw1);
        dst.extend_from_slice(&self.gb1);
        self.post.append_to(dst);
    }
}

impl DeepSetEncoder {
    /// Construct a new permutation-invariant [`DeepSetEncoder`].
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `item_dim`, `elem_hidden`, or `summary_dim` is 0.
    pub fn new(
        item_dim: usize,
        hyper_dim: usize,
        elem_hidden: usize,
        summary_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if item_dim == 0 || elem_hidden == 0 || summary_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "DeepSetEncoder dimensions must be positive".to_owned(),
            });
        }
        let elem_l0 = Linear::new_xavier(item_dim, elem_hidden, 1.0, rng);
        let elem_l1 = Linear::new_xavier(elem_hidden, elem_hidden, 0.7, rng);
        let post_in = 3 * elem_hidden + hyper_dim;
        let post_mlp = ResMlp::new(post_in, elem_hidden.max(summary_dim), summary_dim, 0.7, rng);
        Ok(Self {
            item_dim,
            hyper_dim,
            elem_hidden,
            summary_dim,
            elem_l0,
            elem_l1,
            post_mlp,
        })
    }

    /// Output summary dimension.
    #[must_use]
    pub const fn summary_dim(&self) -> usize {
        self.summary_dim
    }

    /// Expected per-item dimension.
    #[must_use]
    pub const fn item_dim(&self) -> usize {
        self.item_dim
    }

    /// Expected hyperparameter dimension.
    #[must_use]
    pub const fn hyper_dim(&self) -> usize {
        self.hyper_dim
    }

    fn param_count(&self) -> usize {
        self.elem_l0.param_count() + self.elem_l1.param_count() + self.post_mlp.param_count()
    }

    fn append_params(&self, dst: &mut Vec<f64>) {
        self.elem_l0.append_params(dst);
        self.elem_l1.append_params(dst);
        self.post_mlp.append_params(dst);
    }

    fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.elem_l0.load_params(src, offset);
        self.elem_l1.load_params(src, offset);
        self.post_mlp.load_params(src, offset);
    }

    /// Encode a variable-length set of `items` and global `hyperparams` into `R^{summary_dim}`.
    ///
    /// Strictly invariant to any permutation of `items`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `items` is empty or dimensions mismatch.
    pub fn encode(&self, items: &[Vec<f64>], hyperparams: &[f64]) -> Result<Vec<f64>, SbiError> {
        let mut out = vec![0.0; self.summary_dim];
        let _ = self.forward_cached(items, hyperparams, &mut out)?;
        Ok(out)
    }

    fn forward_cached(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        out: &mut [f64],
    ) -> Result<DeepSetCache, SbiError> {
        let m = items.len();
        if m == 0 {
            return Err(SbiError::InsufficientData {
                detail: "DeepSetEncoder requires at least 1 observation item".to_owned(),
            });
        }
        if hyperparams.len() != self.hyper_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.hyper_dim,
                actual: hyperparams.len(),
            });
        }
        let eh = self.elem_hidden;
        let mut z0_all = Vec::with_capacity(m);
        let mut h0_all = Vec::with_capacity(m);
        let mut z1_all = Vec::with_capacity(m);

        let mut sum = vec![0.0; eh];
        let mut max_v = vec![f64::NEG_INFINITY; eh];
        let mut argmax = vec![0_usize; eh];

        for (idx, item) in items.iter().enumerate() {
            if item.len() != self.item_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: self.item_dim,
                    actual: item.len(),
                });
            }
            let mut z0 = vec![0.0; eh];
            let mut h0 = vec![0.0; eh];
            let mut z1 = vec![0.0; eh];
            self.elem_l0.forward(item, &mut z0);
            for j in 0..eh {
                h0[j] = silu(z0[j]);
            }
            self.elem_l1.forward(&h0, &mut z1);
            for j in 0..eh {
                let v = silu(z1[j]);
                sum[j] += v;
                if v > max_v[j] {
                    max_v[j] = v;
                    argmax[j] = idx;
                }
            }
            z0_all.push(z0);
            h0_all.push(h0);
            z1_all.push(z1);
        }

        let m_f = m as f64;
        let inv_m = 1.0 / m_f;
        let inv_sqrt_m = 1.0 / m_f.sqrt();

        let mut pooled_input = Vec::with_capacity(3 * eh + self.hyper_dim);
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_m);
        }
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_sqrt_m);
        }
        for j in 0..eh {
            pooled_input.push(max_v[j]);
        }
        pooled_input.extend_from_slice(hyperparams);

        let post_cache = self.post_mlp.forward_cached(&pooled_input, out);
        Ok(DeepSetCache {
            n_items: m,
            z0: z0_all,
            h0: h0_all,
            z1: z1_all,
            argmax,
            pooled_input,
            post_cache,
        })
    }

    fn backward_accum(
        &self,
        items: &[Vec<f64>],
        d_summary: &[f64],
        cache: &DeepSetCache,
        grads: &mut DeepSetGrads,
    ) {
        let eh = self.elem_hidden;
        let mut d_pooled = vec![0.0; 3 * eh + self.hyper_dim];
        self.post_mlp.backward_accum(
            &cache.pooled_input,
            d_summary,
            &cache.post_cache,
            &mut grads.post,
            &mut d_pooled,
        );

        let m_f = cache.n_items as f64;
        let inv_m = 1.0 / m_f;
        let inv_sqrt_m = 1.0 / m_f.sqrt();

        let mut dh1 = vec![0.0; eh];
        let mut dz1 = vec![0.0; eh];
        let mut dh0 = vec![0.0; eh];
        let mut dz0 = vec![0.0; eh];
        let mut dx = vec![0.0; self.item_dim];

        for idx in 0..cache.n_items {
            for j in 0..eh {
                let mut g = d_pooled[j] * inv_m + d_pooled[eh + j] * inv_sqrt_m;
                if cache.argmax[j] == idx {
                    g += d_pooled[2 * eh + j];
                }
                dh1[j] = g;
                dz1[j] = g * silu_deriv(cache.z1[idx][j]);
            }
            self.elem_l1.backward_accum(
                &cache.h0[idx],
                &dz1,
                &mut grads.gw1,
                &mut grads.gb1,
                &mut dh0,
            );
            for j in 0..eh {
                dz0[j] = dh0[j] * silu_deriv(cache.z0[idx][j]);
            }
            self.elem_l0
                .backward_accum(&items[idx], &dz0, &mut grads.gw0, &mut grads.gb0, &mut dx);
        }
    }
}

// ============================================================================
// Head 1: Conditional Multivariate Student-t Mixture (Exact Normalized Density)
// ============================================================================

/// Exact analytically normalized Conditional Multivariate Student-$t_\nu$ Mixture density head.
///
/// Each component `k` predicts a mixture logit `alpha_k`, mean `mu_k`, and lower-triangular
/// Cholesky precision factor `P_k` (`P_k[i,i] = exp(clamp(a_{k,i}))`) such that
/// `u_k = P_k (theta - mu_k) ~ t_nu(0, I_d)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudentTMixtureHead {
    dim: usize,
    n_components: usize,
    df: f64,
    net: ResMlp,
}

impl StudentTMixtureHead {
    /// Construct a new Conditional Multivariate Student-$t_\nu$ Mixture head.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `dim == 0`, `n_components == 0`, or `df <= 0`.
    pub fn new(
        summary_dim: usize,
        dim: usize,
        n_components: usize,
        df: f64,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || n_components == 0 || summary_dim == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "StudentTMixtureHead dimensions and n_components must be positive"
                    .to_owned(),
            });
        }
        if !df.is_finite() || df <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("StudentTMixtureHead df must be finite and > 0, got {df}"),
            });
        }
        let out_dim = Self::raw_out_dim(dim, n_components);
        let net = ResMlp::new(summary_dim, hidden_dim, out_dim, 0.25, rng);
        Ok(Self {
            dim,
            n_components,
            df,
            net,
        })
    }

    #[inline]
    const fn tril_count(dim: usize) -> usize {
        dim * (dim + 1) / 2
    }

    #[inline]
    const fn raw_out_dim(dim: usize, n_components: usize) -> usize {
        n_components * (1 + dim + Self::tril_count(dim))
    }

    #[inline]
    fn comp_offsets(&self, k: usize) -> (usize, usize, usize) {
        let d = self.dim;
        let tril = Self::tril_count(d);
        let logit_idx = k;
        let mu_off = self.n_components + k * d;
        let p_off = self.n_components * (1 + d) + k * tril;
        (logit_idx, mu_off, p_off)
    }

    fn param_count(&self) -> usize {
        self.net.param_count()
    }

    fn append_params(&self, dst: &mut Vec<f64>) {
        self.net.append_params(dst);
    }

    fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.net.load_params(src, offset);
    }

    /// Evaluate exact normalized `log q(theta | summary)`.
    #[must_use]
    pub fn log_prob(&self, theta: &[f64], summary: &[f64]) -> f64 {
        let mut raw = vec![0.0; Self::raw_out_dim(self.dim, self.n_components)];
        self.net.forward(summary, &mut raw);
        self.log_prob_from_raw(theta, &raw)
    }

    fn log_prob_from_raw(&self, theta: &[f64], raw: &[f64]) -> f64 {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let base_const = ln_gamma(f64::midpoint(self.df, d_f))
            - ln_gamma(0.5 * self.df)
            - 0.5 * d_f * (self.df * PI).ln();

        let mut comp_lps = Vec::with_capacity(k_n);
        let mut u = vec![0.0; d];
        for k in 0..k_n {
            let (logit_idx, mu_off, p_off) = self.comp_offsets(k);
            let log_pi = raw[logit_idx] - lse_logits;
            let mu = &raw[mu_off..mu_off + d];
            let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

            let mut log_det = 0.0;
            let mut sq_norm = 0.0;
            let mut p_idx = 0;
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..i {
                    acc += p_raw[p_idx] * (theta[j] - mu[j]);
                    p_idx += 1;
                }
                let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                p_idx += 1;
                let diag = a_ii.exp();
                acc += diag * (theta[i] - mu[i]);
                u[i] = acc;
                log_det += a_ii;
                sq_norm += acc * acc;
            }
            let lp_k = log_pi + base_const + log_det
                - f64::midpoint(self.df, d_f) * (sq_norm / self.df).ln_1p();
            comp_lps.push(lp_k);
        }
        log_sum_exp(&comp_lps)
    }

    /// Exact sample `theta ~ q(. | summary)` matching [`Self::log_prob`] to machine precision.
    #[must_use]
    pub fn sample_one(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let k_n = self.n_components;
        let mut raw = vec![0.0; Self::raw_out_dim(d, k_n)];
        self.net.forward(summary, &mut raw);

        let logits = &raw[0..k_n];
        let lse = log_sum_exp(logits);
        let probs: Vec<f64> = logits.iter().map(|&l| (l - lse).exp()).collect();
        let k = sample_categorical(&probs, rng);

        let (_, mu_off, p_off) = self.comp_offsets(k);
        let mu = &raw[mu_off..mu_off + d];
        let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

        // Draw u ~ t_df(0, I_d), then solve P_k * delta = u via forward substitution.
        let chi2 = sample_chi2(self.df, rng);
        let t_scale = (self.df / chi2).sqrt();
        let mut delta = vec![0.0; d];
        let mut p_idx = 0;
        for i in 0..d {
            let ui = rng.normal_f64() * t_scale;
            let mut rhs = ui;
            for j in 0..i {
                rhs -= p_raw[p_idx] * delta[j];
                p_idx += 1;
            }
            let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
            p_idx += 1;
            delta[i] = rhs / a_ii.exp();
        }
        let mut theta = vec![0.0; d];
        for i in 0..d {
            theta[i] = mu[i] + delta[i];
        }
        theta
    }

    /// Compute `log q(theta | summary)` and accumulate `weight * d(log q)/d(params)` and
    /// return `weight * d(log q)/d(summary)`.
    fn log_prob_and_grad(
        &self,
        theta: &[f64],
        summary: &[f64],
        weight: f64,
        grads: &mut ResMlpGrads,
        d_summary_out: &mut [f64],
    ) -> f64 {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let out_dim = Self::raw_out_dim(d, k_n);
        let mut raw = vec![0.0; out_dim];
        let cache = self.net.forward_cached(summary, &mut raw);

        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let pi_probs: Vec<f64> = logits.iter().map(|&l| (l - lse_logits).exp()).collect();
        let base_const = ln_gamma(f64::midpoint(self.df, d_f))
            - ln_gamma(0.5 * self.df)
            - 0.5 * d_f * (self.df * PI).ln();

        let mut comp_lps = Vec::with_capacity(k_n);
        let mut us = vec![vec![0.0; d]; k_n];
        let mut sq_norms = vec![0.0; k_n];
        for k in 0..k_n {
            let (logit_idx, mu_off, p_off) = self.comp_offsets(k);
            let log_pi = raw[logit_idx] - lse_logits;
            let mu = &raw[mu_off..mu_off + d];
            let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

            let mut log_det = 0.0;
            let mut sq_norm = 0.0;
            let mut p_idx = 0;
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..i {
                    acc += p_raw[p_idx] * (theta[j] - mu[j]);
                    p_idx += 1;
                }
                let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                p_idx += 1;
                let diag = a_ii.exp();
                acc += diag * (theta[i] - mu[i]);
                us[k][i] = acc;
                log_det += a_ii;
                sq_norm += acc * acc;
            }
            sq_norms[k] = sq_norm;
            comp_lps.push(
                log_pi + base_const + log_det
                    - f64::midpoint(self.df, d_f) * (sq_norm / self.df).ln_1p(),
            );
        }

        let log_q = log_sum_exp(&comp_lps);
        let mut d_raw = vec![0.0; out_dim];

        for k in 0..k_n {
            let resp = (comp_lps[k] - log_q).exp();
            let w_k = weight * resp;
            let (logit_idx, mu_off, p_off) = self.comp_offsets(k);

            // Gradient w.r.t. mixture logits: sum_j w_j (1_{j=k} - pi_k) = weight * (resp_k - pi_k)
            d_raw[logit_idx] = weight * (resp - pi_probs[k]);

            // Gradient of lp_k w.r.t. u_k: -((df + d) / (df + ||u_k||^2)) * u_k
            let coeff = -(self.df + d_f) / (self.df + sq_norms[k]);
            let mu = &raw[mu_off..mu_off + d];
            let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

            let mut p_idx = 0;
            for i in 0..d {
                let du_i = w_k * coeff * us[k][i];
                for j in 0..i {
                    let diff_j = theta[j] - mu[j];
                    d_raw[p_off + p_idx] += du_i * diff_j;
                    d_raw[mu_off + j] -= du_i * p_raw[p_idx];
                    p_idx += 1;
                }
                let raw_a = p_raw[p_idx];
                let a_ii = raw_a.clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let diag = a_ii.exp();
                let diff_i = theta[i] - mu[i];
                d_raw[mu_off + i] -= du_i * diag;
                // Derivative through clamp: 1 inside (-CLAMP, CLAMP), 0 outside.
                if raw_a > -LOG_DIAG_CLAMP && raw_a < LOG_DIAG_CLAMP {
                    d_raw[p_off + p_idx] += w_k + du_i * diag * diff_i;
                }
                p_idx += 1;
            }
        }

        self.net
            .backward_accum(summary, &d_raw, &cache, grads, d_summary_out);
        log_q
    }
}

// ============================================================================
// Head 2: Exact-Jacobian Conditional Rational-Quadratic Spline Coupling Head
// ============================================================================

/// Single conditional RQS coupling layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct RqsCouplingLayer {
    dim: usize,
    active_dims: Vec<usize>,
    passive_dims: Vec<usize>,
    cond_net: ResMlp,
}

/// Exact analytically normalized, exact-Jacobian Conditional RQS Coupling flow head.
///
/// Composes `n_layers` alternating-mask monotonic Rational-Quadratic Spline coupling layers
/// over an exact normal or isotropic Student-$t_\nu$ base distribution (NO ODE solver).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RqsCouplingHead {
    dim: usize,
    n_bins: usize,
    bound: f64,
    base_df: Option<f64>,
    layers: Vec<RqsCouplingLayer>,
}

impl RqsCouplingHead {
    /// Construct a new Conditional RQS Coupling head.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions, `n_bins`, `bound`, or `base_df` are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        summary_dim: usize,
        dim: usize,
        n_layers: usize,
        n_bins: usize,
        bound: f64,
        base_df: Option<f64>,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || n_layers == 0 || summary_dim == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "RqsCouplingHead dimensions and n_layers must be positive".to_owned(),
            });
        }
        if !(2..=RQS_MAX_BINS).contains(&n_bins) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "RqsCouplingHead n_bins must be in 2..={RQS_MAX_BINS}, got {n_bins}"
                ),
            });
        }
        if !bound.is_finite() || bound <= 0.5 {
            return Err(SbiError::InvalidConfig {
                detail: format!("RqsCouplingHead bound must be finite > 0.5, got {bound}"),
            });
        }
        if let Some(df) = base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("RqsCouplingHead base_df must be finite > 0, got {df}"),
            });
        }

        let per_dim = rqs_params_per_dim(n_bins);
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let (active_dims, passive_dims) = if dim == 1 {
                (vec![0], Vec::new())
            } else {
                let mut act = Vec::new();
                let mut pas = Vec::new();
                for i in 0..dim {
                    if (i % 2) == (l % 2) {
                        act.push(i);
                    } else {
                        pas.push(i);
                    }
                }
                (act, pas)
            };
            let in_dim = passive_dims.len() + summary_dim;
            let out_dim = active_dims.len() * per_dim;
            // Zero-init output layer so the initial flow is the exact identity!
            let cond_net = ResMlp::new(in_dim, hidden_dim, out_dim, 0.0, rng);
            layers.push(RqsCouplingLayer {
                dim,
                active_dims,
                passive_dims,
                cond_net,
            });
        }
        Ok(Self {
            dim,
            n_bins,
            bound,
            base_df,
            layers,
        })
    }

    fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.cond_net.param_count()).sum()
    }

    fn append_params(&self, dst: &mut Vec<f64>) {
        for l in &self.layers {
            l.cond_net.append_params(dst);
        }
    }

    fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        for l in &mut self.layers {
            l.cond_net.load_params(src, offset);
        }
    }

    fn base_log_prob(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn base_log_prob_grad(&self, z: &[f64], dz_out: &mut [f64]) {
        match self.base_df {
            Some(df) => {
                let d_f = z.len() as f64;
                let sq: f64 = z.iter().map(|v| v * v).sum();
                let coeff = -(df + d_f) / (df + sq);
                for i in 0..z.len() {
                    dz_out[i] = coeff * z[i];
                }
            }
            None => {
                for i in 0..z.len() {
                    dz_out[i] = -z[i];
                }
            }
        }
    }

    /// Exact normalized `log q(theta | summary) = log p_0(z) + sum_l log |det J_l|`.
    #[must_use]
    pub fn log_prob(&self, theta: &[f64], summary: &[f64]) -> f64 {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut x = theta.to_vec();
        let mut total_log_det = 0.0;
        for layer in &self.layers {
            let mut cond_in = Vec::with_capacity(layer.passive_dims.len() + summary.len());
            for &p in &layer.passive_dims {
                cond_in.push(x[p]);
            }
            cond_in.extend_from_slice(summary);
            let mut raw = vec![0.0; layer.active_dims.len() * per_dim];
            layer.cond_net.forward(&cond_in, &mut raw);
            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let (y, ld) = rqs_forward_1d(x[dim_idx], raw_slice, self.n_bins, self.bound);
                x[dim_idx] = y;
                total_log_det += ld;
            }
        }
        self.base_log_prob(&x) + total_log_det
    }

    /// Exact sample `theta ~ q(. | summary)` by drawing `z ~ p_0` and applying exact analytical
    /// inverse RQS coupling layers.
    #[must_use]
    pub fn sample_one(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut x = vec![0.0; self.dim];
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, &mut x),
            None => rng.fill_normal_f64(&mut x),
        }
        for layer in self.layers.iter().rev() {
            let mut cond_in = Vec::with_capacity(layer.passive_dims.len() + summary.len());
            for &p in &layer.passive_dims {
                cond_in.push(x[p]);
            }
            cond_in.extend_from_slice(summary);
            let mut raw = vec![0.0; layer.active_dims.len() * per_dim];
            layer.cond_net.forward(&cond_in, &mut raw);
            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let (prev_x, _) = rqs_inverse_1d(x[dim_idx], raw_slice, self.n_bins, self.bound);
                x[dim_idx] = prev_x;
            }
        }
        x
    }

    /// Compute `log q(theta | summary)` and accumulate exact analytical gradients into
    /// `layer_grads` and `d_summary_out`.
    fn log_prob_and_grad(
        &self,
        theta: &[f64],
        summary: &[f64],
        weight: f64,
        layer_grads: &mut [ResMlpGrads],
        d_summary_out: &mut [f64],
    ) -> f64 {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let n_l = self.layers.len();
        let mut xs = Vec::with_capacity(n_l + 1);
        let mut cond_ins = Vec::with_capacity(n_l);
        let mut raws = Vec::with_capacity(n_l);
        let mut caches = Vec::with_capacity(n_l);

        let mut x = theta.to_vec();
        xs.push(x.clone());
        let mut total_log_det = 0.0;
        for layer in &self.layers {
            let mut cond_in = Vec::with_capacity(layer.passive_dims.len() + summary.len());
            for &p in &layer.passive_dims {
                cond_in.push(x[p]);
            }
            cond_in.extend_from_slice(summary);
            let mut raw = vec![0.0; layer.active_dims.len() * per_dim];
            let cache = layer.cond_net.forward_cached(&cond_in, &mut raw);
            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let (y, ld) = rqs_forward_1d(x[dim_idx], raw_slice, self.n_bins, self.bound);
                x[dim_idx] = y;
                total_log_det += ld;
            }
            cond_ins.push(cond_in);
            raws.push(raw);
            caches.push(cache);
            xs.push(x.clone());
        }

        let log_q = self.base_log_prob(&x) + total_log_det;

        // Backward pass from z = xs[n_l] back to theta = xs[0].
        let mut dx = vec![0.0; self.dim];
        self.base_log_prob_grad(&x, &mut dx);
        for v in &mut dx {
            *v *= weight;
        }
        d_summary_out.fill(0.0);

        for l in (0..n_l).rev() {
            let layer = &self.layers[l];
            let x_in = &xs[l];
            let raw = &raws[l];
            let mut d_raw = vec![0.0; raw.len()];
            let mut dx_prev = dx.clone();

            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let d_raw_slice = &mut d_raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let dx_a = rqs_backward_1d(
                    x_in[dim_idx],
                    raw_slice,
                    self.n_bins,
                    self.bound,
                    dx[dim_idx],
                    weight,
                    d_raw_slice,
                );
                dx_prev[dim_idx] = dx_a;
            }

            let mut d_cond_in = vec![0.0; cond_ins[l].len()];
            layer.cond_net.backward_accum(
                &cond_ins[l],
                &d_raw,
                &caches[l],
                &mut layer_grads[l],
                &mut d_cond_in,
            );
            for (p_idx, &dim_idx) in layer.passive_dims.iter().enumerate() {
                dx_prev[dim_idx] += d_cond_in[p_idx];
            }
            let sum_off = layer.passive_dims.len();
            for j in 0..summary.len() {
                d_summary_out[j] += d_cond_in[sum_off + j];
            }
            dx = dx_prev;
        }
        log_q
    }
}

// ============================================================================
// CAP Block Proposal & Training (NLL + Chi-Squared Objective + Self-Distillation)
// ============================================================================

/// Exact normalized density head architecture for [`CapBlockProposal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CapHeadKind {
    /// Conditional Multivariate Student-$t_\nu$ Mixture.
    StudentTMixture {
        /// Number of mixture components `K`.
        n_components: usize,
        /// Student-$t$ degrees of freedom `nu`.
        df: f64,
    },
    /// Exact-Jacobian Conditional Rational-Quadratic Spline Coupling flow.
    RqsCoupling {
        /// Number of alternating coupling layers.
        n_layers: usize,
        /// Number of monotonic RQS bins per layer (`2..=16`).
        n_bins: usize,
        /// Spline support boundary `B` (`[-B, B]` with identity tails outside).
        bound: f64,
        /// Optional Student-$t$ base degrees of freedom (`None` = standard normal base).
        base_df: Option<f64>,
    },
}

/// Hyperparameters for [`CapBlockProposal`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapConfig {
    /// Per-item observation dimension `d_x` in a block's observation set.
    pub item_dim: usize,
    /// Global hyperparameter dimension `d_phi` conditioning the block (0 if none).
    pub hyper_dim: usize,
    /// Block parameter dimension `d_theta` (typically 1--4).
    pub param_dim: usize,
    /// Elementwise `DeepSets` hidden width.
    pub elem_hidden: usize,
    /// Pooled summary embedding dimension `d_s`.
    pub summary_dim: usize,
    /// Density head hidden width.
    pub head_hidden: usize,
    /// Exact density head choice.
    pub head_kind: CapHeadKind,
    /// Defensive Student-$t$ mixture weight `lambda in (0, 1)`.
    pub defensive_lambda: f64,
    /// Scale of the defensive isotropic Student-$t$ component.
    pub defensive_scale: f64,
    /// Degrees of freedom of the defensive Student-$t$ component.
    pub defensive_df: f64,
    /// NLL warm-start epochs.
    pub nll_epochs: usize,
    /// Sampler-cost $\chi^2$ fine-tuning epochs (`log E_pi[pi / q_def]`).
    pub chi2_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// L2 weight decay.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for CapConfig {
    fn default() -> Self {
        Self {
            item_dim: 1,
            hyper_dim: 0,
            param_dim: 2,
            elem_hidden: 24,
            summary_dim: 16,
            head_hidden: 24,
            head_kind: CapHeadKind::StudentTMixture {
                n_components: 3,
                df: 6.0,
            },
            defensive_lambda: 0.05,
            defensive_scale: 3.0,
            defensive_df: 5.0,
            nll_epochs: 40,
            chi2_epochs: 20,
            batch_size: 32,
            learning_rate: 5e-3,
            weight_decay: 1e-4,
            seed: 42,
        }
    }
}

/// Training summary returned by [`CapBlockProposal::fit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapTrainingSummary {
    /// Number of training block datasets.
    pub n_train: usize,
    /// Mean NLL before training.
    pub initial_nll: f64,
    /// Mean NLL after NLL warm-start.
    pub post_nll_stage: f64,
    /// Final mean NLL after $\chi^2$ stage.
    pub final_nll: f64,
    /// Final $\log \mathbb{E}[\pi / q_{\text{def}}]$ proxy (if target log-densities were supplied).
    pub final_log_chi2_loss: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum CapHead {
    StudentTMixture(StudentTMixtureHead),
    RqsCoupling(RqsCouplingHead),
}

enum CapHeadGrads {
    StudentTMixture(ResMlpGrads),
    RqsCoupling(Vec<ResMlpGrads>),
}

impl CapHeadGrads {
    fn zeros_like(head: &CapHead) -> Self {
        match head {
            CapHead::StudentTMixture(h) => Self::StudentTMixture(ResMlpGrads::zeros_like(&h.net)),
            CapHead::RqsCoupling(h) => Self::RqsCoupling(
                h.layers
                    .iter()
                    .map(|l| ResMlpGrads::zeros_like(&l.cond_net))
                    .collect(),
            ),
        }
    }

    fn zero(&mut self) {
        match self {
            Self::StudentTMixture(g) => g.zero(),
            Self::RqsCoupling(gs) => {
                for g in gs {
                    g.zero();
                }
            }
        }
    }

    fn append_to(&self, dst: &mut Vec<f64>) {
        match self {
            Self::StudentTMixture(g) => g.append_to(dst),
            Self::RqsCoupling(gs) => {
                for g in gs {
                    g.append_to(dst);
                }
            }
        }
    }
}

/// Compositional Amortised Block Proposal (`CAP`) combining a permutation-invariant
/// [`DeepSetEncoder`], an exact normalized density head ([`StudentTMixtureHead`] or
/// [`RqsCouplingHead`]), and a full-support defensive mixture component (either heavy-tailed
/// Student-$t$ or the exact block prior [`PriorDefensiveProposal`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapBlockProposal {
    config: CapConfig,
    encoder: DeepSetEncoder,
    head: CapHead,
    defensive: DefensiveComponent,
    block_id: usize,
}

/// Single training block example `(items, hyperparams, theta, optional log_target_density)`.
#[derive(Clone, Debug)]
pub struct CapBlockExample<'a> {
    /// Variable-length block observations `[M][item_dim]`.
    pub items: &'a [Vec<f64>],
    /// Global hyperparameters `phi` (`[hyper_dim]`).
    pub hyperparams: &'a [f64],
    /// Block parameter draw `theta_block` (`[param_dim]`).
    pub theta: &'a [f64],
    /// Optional unnormalized target log-density `log pi(theta_block | items, phi)` for exact
    /// $\chi^2$ sampler-cost training.
    pub target_log_prob: Option<f64>,
}

impl CapBlockProposal {
    /// Construct an untrained [`CapBlockProposal`] from `config` using the default isotropic
    /// [`StudentTDefensiveProposal`] defensive component.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `defensive_lambda` is not strictly in `(0, 1)`
    /// (`F-4`: required for the Lean-proved `C / lambda` finite-variance bound) or any other
    /// configuration parameter is invalid.
    pub fn new(config: CapConfig, block_id: usize) -> Result<Self, SbiError> {
        let defensive = StudentTDefensiveProposal::isotropic(
            config.param_dim,
            config.defensive_scale,
            config.defensive_df,
            ProposalScope::Block {
                block_id,
                dim: config.param_dim,
            },
        )?;
        Self::with_defensive(config, block_id, DefensiveComponent::StudentT(defensive))
    }

    /// Construct an untrained [`CapBlockProposal`] using the exact IR block prior as its
    /// defensive component (`F-4`), unlocking Lean's `cap_weight_bounded_likelihood`
    /// (`w <= L_max / lambda`) and eliminating out-of-support defensive draws.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] or [`SbiError::DimensionMismatch`] if `config` or
    /// `prior` is invalid.
    pub fn with_prior_defensive(
        config: CapConfig,
        block_id: usize,
        prior: PriorDefensiveProposal,
    ) -> Result<Self, SbiError> {
        Self::with_defensive(config, block_id, DefensiveComponent::Prior(prior))
    }

    /// Construct an untrained [`CapBlockProposal`] with an explicit [`DefensiveComponent`].
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `defensive_lambda` is not strictly in `(0, 1)`,
    /// or [`SbiError::DimensionMismatch`] if `defensive.dim() != config.param_dim`.
    pub fn with_defensive(
        config: CapConfig,
        block_id: usize,
        defensive: DefensiveComponent,
    ) -> Result<Self, SbiError> {
        if !config.defensive_lambda.is_finite()
            || config.defensive_lambda <= 0.0
            || config.defensive_lambda >= 1.0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "defensive_lambda must be strictly in (0, 1), got {}",
                    config.defensive_lambda
                ),
            });
        }
        if defensive.dim() != config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: config.param_dim,
                actual: defensive.dim(),
            });
        }
        let mut rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 0);
        let encoder = DeepSetEncoder::new(
            config.item_dim,
            config.hyper_dim,
            config.elem_hidden,
            config.summary_dim,
            &mut rng,
        )?;
        let head = match config.head_kind {
            CapHeadKind::StudentTMixture { n_components, df } => {
                CapHead::StudentTMixture(StudentTMixtureHead::new(
                    config.summary_dim,
                    config.param_dim,
                    n_components,
                    df,
                    config.head_hidden,
                    &mut rng,
                )?)
            }
            CapHeadKind::RqsCoupling {
                n_layers,
                n_bins,
                bound,
                base_df,
            } => CapHead::RqsCoupling(RqsCouplingHead::new(
                config.summary_dim,
                config.param_dim,
                n_layers,
                n_bins,
                bound,
                base_df,
                config.head_hidden,
                &mut rng,
            )?),
        };
        Ok(Self {
            config,
            encoder,
            head,
            defensive,
            block_id,
        })
    }

    /// Reference to the defensive mixture component (`StudentT` or `Prior`).
    #[must_use]
    pub const fn defensive(&self) -> &DefensiveComponent {
        &self.defensive
    }

    /// Reference to the underlying [`DeepSetEncoder`].
    #[must_use]
    pub const fn encoder(&self) -> &DeepSetEncoder {
        &self.encoder
    }

    /// Configuration of this CAP proposal.
    #[must_use]
    pub const fn config(&self) -> &CapConfig {
        &self.config
    }

    fn total_params(&self) -> usize {
        self.encoder.param_count()
            + match &self.head {
                CapHead::StudentTMixture(h) => h.param_count(),
                CapHead::RqsCoupling(h) => h.param_count(),
            }
    }

    fn flatten_params(&self) -> Vec<f64> {
        let mut p = Vec::with_capacity(self.total_params());
        self.encoder.append_params(&mut p);
        match &self.head {
            CapHead::StudentTMixture(h) => h.append_params(&mut p),
            CapHead::RqsCoupling(h) => h.append_params(&mut p),
        }
        p
    }

    fn load_params(&mut self, src: &[f64]) {
        let mut offset = 0;
        self.encoder.load_params(src, &mut offset);
        match &mut self.head {
            CapHead::StudentTMixture(h) => h.load_params(src, &mut offset),
            CapHead::RqsCoupling(h) => h.load_params(src, &mut offset),
        }
    }

    /// Exact normalized neural component log-density `log q_psi(theta | items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn log_prob_neural(
        &self,
        theta: &[f64],
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let summary = self.encoder.encode(items, hyperparams)?;
        Ok(match &self.head {
            CapHead::StudentTMixture(h) => h.log_prob(theta, &summary),
            CapHead::RqsCoupling(h) => h.log_prob(theta, &summary),
        })
    }

    /// Exact normalized defensive mixture log-density
    /// `log((1 - lambda) q_psi(theta | s) + lambda q_def(theta))`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn log_prob_block(
        &self,
        theta: &[f64],
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<f64, SbiError> {
        let lp_neural = self.log_prob_neural(theta, items, hyperparams)?;
        let lam = self.config.defensive_lambda;
        let lp_def =
            self.defensive
                .eval_log_prob(theta)
                .ok_or_else(|| SbiError::NumericalFailure {
                    detail: "defensive component evaluation failed".to_owned(),
                })?;
        Ok(log_add_exp((1.0 - lam).ln() + lp_neural, lam.ln() + lp_def))
    }

    /// Sample `n` exact draws from the defensive mixture `q_def(theta | items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn sample_block(
        &self,
        n: usize,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let summary = self.encoder.encode(items, hyperparams)?;
        let lam = self.config.defensive_lambda;
        let mut out = Vec::with_capacity(n);
        let dummy_ctx = ProposalContext::block(self.block_id, &[], hyperparams);
        for _ in 0..n {
            if lam > 0.0 && rng.uniform_f64() < lam {
                let mut d = self.defensive.sample(1, dummy_ctx, rng)?;
                out.push(d.pop().unwrap_or_default());
            } else {
                let draw = match &self.head {
                    CapHead::StudentTMixture(h) => h.sample_one(&summary, rng),
                    CapHead::RqsCoupling(h) => h.sample_one(&summary, rng),
                };
                out.push(draw);
            }
        }
        Ok(out)
    }

    /// Train this [`CapBlockProposal`] with Adam on NLL warm-start followed by the sampler-cost
    /// $\chi^2$ objective `log E_pi[pi / q_def]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `examples` is empty or dimensions mismatch.
    pub fn fit(
        &mut self,
        examples: &[CapBlockExample<'_>],
    ) -> Result<CapTrainingSummary, SbiError> {
        if examples.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "CAP training requires at least 1 block example".to_owned(),
            });
        }
        let initial_nll = self.mean_nll(examples)?;
        let mut adam = AdamState::new(self.total_params());
        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 1, 0);

        // Stage 1: NLL warm-start
        self.run_epochs(
            examples,
            self.config.nll_epochs,
            false,
            self.config.learning_rate,
            &mut adam,
            &mut rng,
        )?;
        let post_nll_stage = self.mean_nll(examples)?;

        // Stage 2: Sampler-cost chi^2 objective (when target_log_prob is available, uses exact
        // importance-weighted chi^2 gradient; otherwise uses defensive-weighted NLL).
        let has_target_lp = examples.iter().all(|e| e.target_log_prob.is_some());
        if self.config.chi2_epochs > 0 {
            self.run_epochs(
                examples,
                self.config.chi2_epochs,
                has_target_lp,
                self.config.learning_rate * 0.4,
                &mut adam,
                &mut rng,
            )?;
        }
        let final_nll = self.mean_nll(examples)?;
        let final_log_chi2_loss = if has_target_lp {
            Some(self.mean_log_chi2(examples)?)
        } else {
            None
        };

        Ok(CapTrainingSummary {
            n_train: examples.len(),
            initial_nll,
            post_nll_stage,
            final_nll,
            final_log_chi2_loss,
        })
    }

    /// Online self-distillation: update `q_psi` directly from exact posterior draws produced by
    /// Block CSIR (or exact MCMC) to strictly reduce `chi^2` across sequential datasets.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `exact_examples` is empty or dimensions mismatch.
    pub fn distill_exact_draws(
        &mut self,
        exact_examples: &[CapBlockExample<'_>],
        epochs: usize,
        learning_rate: f64,
        seed: u64,
    ) -> Result<f64, SbiError> {
        if exact_examples.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "distill_exact_draws requires at least 1 exact posterior draw".to_owned(),
            });
        }
        let mut adam = AdamState::new(self.total_params());
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 7, 0);
        let has_target_lp = exact_examples.iter().all(|e| e.target_log_prob.is_some());
        self.run_epochs(
            exact_examples,
            epochs,
            has_target_lp,
            learning_rate,
            &mut adam,
            &mut rng,
        )?;
        self.mean_nll(exact_examples)
    }

    fn mean_nll(&self, examples: &[CapBlockExample<'_>]) -> Result<f64, SbiError> {
        let mut sum = 0.0;
        for ex in examples {
            sum -= self.log_prob_block(ex.theta, ex.items, ex.hyperparams)?;
        }
        Ok(sum / (examples.len() as f64))
    }

    fn mean_log_chi2(&self, examples: &[CapBlockExample<'_>]) -> Result<f64, SbiError> {
        let mut log_ratios = Vec::with_capacity(examples.len());
        for ex in examples {
            let lp_t = ex.target_log_prob.unwrap_or(0.0);
            let lp_q = self.log_prob_block(ex.theta, ex.items, ex.hyperparams)?;
            log_ratios.push(lp_t - lp_q);
        }
        Ok(log_sum_exp(&log_ratios) - (examples.len() as f64).ln())
    }

    fn run_epochs(
        &mut self,
        examples: &[CapBlockExample<'_>],
        epochs: usize,
        use_chi2_objective: bool,
        base_lr: f64,
        adam: &mut AdamState,
        rng: &mut Substream,
    ) -> Result<(), SbiError> {
        let n = examples.len();
        let bs = self.config.batch_size.clamp(1, n);
        let mut order: Vec<usize> = (0..n).collect();
        let mut enc_grads = DeepSetGrads::zeros_like(&self.encoder);
        let mut head_grads = CapHeadGrads::zeros_like(&self.head);
        let mut flat_grads = Vec::with_capacity(self.total_params());
        let mut d_summary = vec![0.0; self.config.summary_dim];
        let mut summary = vec![0.0; self.config.summary_dim];
        let lam = self.config.defensive_lambda;

        for ep in 0..epochs {
            shuffle_indices(&mut order, rng);
            // Smooth cosine decay
            let prog = (ep as f64) / (epochs.max(1) as f64);
            let lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let batch = &order[start..end];
                let b_len = batch.len();

                // Compute per-sample importance weights for chi^2 objective (or uniform 1/B for NLL).
                let mut sample_weights = vec![1.0 / (b_len as f64); b_len];
                if use_chi2_objective {
                    let mut log_r = Vec::with_capacity(b_len);
                    for &idx in batch {
                        let ex = &examples[idx];
                        let lp_t = ex.target_log_prob.unwrap_or(0.0);
                        let lp_q = self.log_prob_block(ex.theta, ex.items, ex.hyperparams)?;
                        log_r.push(lp_t - lp_q);
                    }
                    let lse = log_sum_exp(&log_r);
                    for (j, &lr_val) in log_r.iter().enumerate() {
                        sample_weights[j] = (lr_val - lse).exp();
                    }
                }

                enc_grads.zero();
                head_grads.zero();

                for (j, &idx) in batch.iter().enumerate() {
                    let ex = &examples[idx];
                    let enc_cache =
                        self.encoder
                            .forward_cached(ex.items, ex.hyperparams, &mut summary)?;

                    // Defensive mixture chain rule:
                    // d(-log q_def)/d(theta) = -((1 - lam) * q_neural / q_def) * d(log q_neural)/d(theta).
                    let lp_neural = match &self.head {
                        CapHead::StudentTMixture(h) => h.log_prob(ex.theta, &summary),
                        CapHead::RqsCoupling(h) => h.log_prob(ex.theta, &summary),
                    };
                    let neural_resp = if lam > 0.0 {
                        let lp_def = self.defensive.eval_log_prob(ex.theta).unwrap_or(-1e6);
                        let t_n = (1.0 - lam).ln() + lp_neural;
                        let t_d = lam.ln() + lp_def;
                        (t_n - log_add_exp(t_n, t_d)).exp()
                    } else {
                        1.0
                    };
                    // Negative sign because we MINIMIZE -log q (or log E[pi/q]).
                    let eff_w = -sample_weights[j] * neural_resp;

                    match (&self.head, &mut head_grads) {
                        (CapHead::StudentTMixture(h), CapHeadGrads::StudentTMixture(g)) => {
                            let _ =
                                h.log_prob_and_grad(ex.theta, &summary, eff_w, g, &mut d_summary);
                        }
                        (CapHead::RqsCoupling(h), CapHeadGrads::RqsCoupling(gs)) => {
                            let _ =
                                h.log_prob_and_grad(ex.theta, &summary, eff_w, gs, &mut d_summary);
                        }
                        _ => unreachable!(),
                    }
                    self.encoder
                        .backward_accum(ex.items, &d_summary, &enc_cache, &mut enc_grads);
                }

                flat_grads.clear();
                enc_grads.append_to(&mut flat_grads);
                head_grads.append_to(&mut flat_grads);

                let mut params = self.flatten_params();
                adam.update(&mut params, &flat_grads, lr, self.config.weight_decay, 5.0);
                self.load_params(&params);

                start = end;
            }
        }
        Ok(())
    }
}

impl ExternalProposalAdapter for CapBlockProposal {
    fn dim(&self) -> usize {
        self.config.param_dim
    }

    fn scope(&self) -> ProposalScope {
        ProposalScope::Block {
            block_id: self.block_id,
            dim: self.config.param_dim,
        }
    }

    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let items = unpack_flat_items(context.data, self.config.item_dim)?;
        self.sample_block(n, &items, context.hyperparams, rng)
    }

    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64> {
        let items = unpack_flat_items(context.data, self.config.item_dim).ok()?;
        self.log_prob_block(theta, &items, context.hyperparams).ok()
    }

    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.defensive.eval_log_prob(theta)
    }
}

fn unpack_flat_items(flat: &[f64], item_dim: usize) -> Result<Vec<Vec<f64>>, SbiError> {
    if item_dim == 0 || flat.is_empty() || !flat.len().is_multiple_of(item_dim) {
        return Err(SbiError::DimensionMismatch {
            expected: item_dim,
            actual: flat.len(),
        });
    }
    Ok(flat.chunks_exact(item_dim).map(<[f64]>::to_vec).collect())
}

// ============================================================================
// Exact Block Conditional SIR + Square-Root Allocation Law
// ============================================================================

/// Exact discrete **Square-Root Allocation Law** for Block Conditional SIR (`F-1`,
/// Lean theorem `SbiCalibration.sqrt_alloc_integer_step`):
///
/// Minimizes `(a + m) * (1 + 2 * (1 + chi2) / m)` over integer fresh-candidate counts `m >= 1`,
/// where `a = c_ratio` when the incumbent target log-density is cached (`incumbent_cached = true`)
/// and `a = c_ratio + 1` when the incumbent must be re-evaluated (`incumbent_cached = false`).
///
/// Going from `m` to `m + 1` fresh candidates improves total cost×IAT iff `ab > m * (m + 1)`
/// with `ab = 2 * (1 + chi2) * a`. Always returns `K = 1 + m >= 2`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn sqrt_alloc_integer_step(chi2_hat: f64, c_ratio: f64, incumbent_cached: bool) -> usize {
    if !chi2_hat.is_finite() || !c_ratio.is_finite() || c_ratio < 0.0 {
        return 2;
    }
    let a_cost = if incumbent_cached {
        c_ratio
    } else {
        c_ratio + 1.0
    };
    if a_cost <= 0.0 {
        return 2;
    }
    let chi2 = chi2_hat.max(0.0);
    let ab = 2.0 * (1.0 + chi2) * a_cost;
    if !ab.is_finite() {
        return usize::MAX;
    }
    let mut m = ab.sqrt().floor().max(1.0) as usize;
    if m < usize::MAX && ab > (m as f64) * ((m.saturating_add(1)) as f64) {
        m = m.saturating_add(1);
    }
    1_usize.saturating_add(m)
}

/// Zero-magic-number **Square-Root Allocation Law** for Block Conditional SIR
/// (cached-incumbent exact discrete optimum via [`sqrt_alloc_integer_step`]).
///
/// `c_ratio = c_phi / (N * c_{block,i})`. Always returns at least `2` so at least 1 fresh
/// candidate competes with the incumbent.
#[must_use]
pub fn square_root_allocation_k(chi2_hat: f64, c_ratio: f64) -> usize {
    sqrt_alloc_integer_step(chi2_hat, c_ratio, true)
}

/// Output of one exact $\pi$-invariant Block Conditional SIR step ([`block_csir_step`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockCsirResult {
    /// Next block state `theta_next` drawn from the exact Conditional SIR kernel.
    pub next_state: Vec<f64>,
    /// Exact unnormalized target log-density `log pi(next_state)` of the chosen candidate,
    /// ready to be passed as `incumbent_log_target` on the next CSIR step if global `phi` is
    /// unchanged (`F-1` incumbent caching).
    pub next_log_target: Option<f64>,
    /// Rao-Blackwellized first-moment expectation `sum_{k=1}^K w_bar_k * theta^{(k)}`.
    pub rb_mean: Vec<f64>,
    /// Rao-Blackwellized second-moment expectation `sum_{k=1}^K w_bar_k * (theta^{(k)})^2`.
    pub rb_second_moment: Vec<f64>,
    /// Unbiased block log-evidence estimate `log Z_hat_i` computed strictly from the `K - 1`
    /// fresh independent proposals (independent of the incumbent).
    pub log_evidence_est: f64,
    /// Estimated importance-weight $\hat{\chi}_i^2$ discrepancy from the `K - 1` fresh proposals.
    pub chi2_hat: f64,
    /// Kish effective sample size across all `K` candidates.
    pub ess: f64,
    /// `true` iff one of the `K - 1` fresh proposals replaced the incumbent.
    pub accepted_fresh: bool,
}

/// Execute one exact $\pi$-invariant **Block Conditional SIR** update:
///
/// Competes the incumbent `incumbent` against `k_candidates - 1` fresh draws from `proposal`,
/// evaluates exact unnormalized target log-densities via `log_target`, returns the next state,
/// its cached target log-density (`next_log_target`), Rao-Blackwellized moments, unbiased block
/// evidence `log Z_hat_i` (strictly from fresh draws), and estimated `chi2_hat`.
///
/// When `incumbent_log_target` is `Some(lp_inc)` (e.g., global hyperparameters `phi` did not
/// change since the previous CSIR step), `log_target` is NOT re-evaluated on `incumbent`,
/// reducing target evaluations from `K` to `K - 1` (`F-1`).
///
/// # Errors
/// Returns [`SbiError`] if `k_candidates < 2`, dimensions mismatch, or proposal lacks `log_prob`.
#[allow(clippy::too_many_lines)]
pub fn block_csir_step<P, F>(
    incumbent: &[f64],
    incumbent_log_target: Option<f64>,
    k_candidates: usize,
    proposal: &P,
    context: ProposalContext<'_>,
    mut log_target: F,
    rng: &mut Substream,
) -> Result<BlockCsirResult, SbiError>
where
    P: ExternalProposalAdapter,
    F: FnMut(&[f64]) -> Result<EvalOutcome<f64>, SbiError>,
{
    if k_candidates < 2 {
        return Err(SbiError::InvalidConfig {
            detail: format!("block_csir_step requires k_candidates >= 2, got {k_candidates}"),
        });
    }
    let d = proposal.dim();
    if incumbent.len() != d {
        return Err(SbiError::DimensionMismatch {
            expected: d,
            actual: incumbent.len(),
        });
    }

    let n_fresh = k_candidates - 1;
    let fresh = proposal.sample(n_fresh, context, rng)?;

    let mut candidates = Vec::with_capacity(k_candidates);
    candidates.push(incumbent.to_vec());
    candidates.extend(fresh);

    let mut log_weights = Vec::with_capacity(k_candidates);
    let mut cand_log_targets: Vec<Option<f64>> = Vec::with_capacity(k_candidates);
    for (idx, cand) in candidates.iter().enumerate() {
        let lp_q = proposal
            .log_prob(cand, context)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "block_csir_step requires a proposal with exact log_prob".to_owned(),
            })?;
        let target_outcome = if idx == 0 {
            if let Some(lp_cached) = incumbent_log_target {
                if lp_cached.is_finite() {
                    EvalOutcome::Finite(lp_cached)
                } else {
                    EvalOutcome::OutsideSupport
                }
            } else {
                log_target(cand)?
            }
        } else {
            log_target(cand)?
        };
        let (lw, cached_lp) = match target_outcome {
            EvalOutcome::Finite(lp_t) => (lp_t - lp_q, Some(lp_t)),
            EvalOutcome::OutsideSupport => (f64::NEG_INFINITY, None),
        };
        log_weights.push(lw);
        cand_log_targets.push(cached_lp);
    }

    // Unbiased evidence Z_hat = (1 / n_fresh) * sum_{k=1..K} exp(lw_k) using ONLY fresh draws!
    let fresh_lws = &log_weights[1..];
    let lse_fresh = log_sum_exp(fresh_lws);
    let log_evidence_est = lse_fresh - (n_fresh as f64).ln();

    // Estimate chi^2 = (n_fresh * sum w_k^2) / (sum w_k)^2 - 1 on fresh draws.
    let chi2_hat = if lse_fresh.is_finite() {
        let sum_sq: f64 = fresh_lws
            .iter()
            .filter(|lw| lw.is_finite())
            .map(|&lw| {
                let wn = (lw - lse_fresh).exp();
                wn * wn
            })
            .sum();
        ((n_fresh as f64) * sum_sq - 1.0).max(0.0)
    } else {
        f64::INFINITY
    };

    // Normalized Conditional SIR weights across all K candidates (incumbent + fresh).
    let lse_all = log_sum_exp(&log_weights);
    if !lse_all.is_finite() {
        return Err(SbiError::NumericalFailure {
            detail: "all Block CSIR candidates had zero weight (-inf)".to_owned(),
        });
    }
    let mut probs = Vec::with_capacity(k_candidates);
    let mut sum_sq_all = 0.0;
    for &lw in &log_weights {
        let w = if lw.is_finite() {
            (lw - lse_all).exp()
        } else {
            0.0
        };
        probs.push(w);
        sum_sq_all += w * w;
    }
    let ess = if sum_sq_all > 0.0 {
        1.0 / sum_sq_all
    } else {
        0.0
    };

    let chosen = sample_categorical(&probs, rng);
    let mut rb_mean = vec![0.0; d];
    let mut rb_second_moment = vec![0.0; d];
    for (k, cand) in candidates.iter().enumerate() {
        let wk = probs[k];
        for j in 0..d {
            rb_mean[j] += wk * cand[j];
            rb_second_moment[j] += wk * cand[j] * cand[j];
        }
    }

    Ok(BlockCsirResult {
        next_state: candidates[chosen].clone(),
        next_log_target: cand_log_targets[chosen],
        rb_mean,
        rb_second_moment,
        log_evidence_est,
        chi2_hat,
        ess,
        accepted_fresh: chosen != 0,
    })
}
