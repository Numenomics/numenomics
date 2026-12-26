//! Tier 2 fused L1-tiled CPU megakernel and compact `vec4<u32>` GPU-ready bytecode.
//!
//! Lowers hierarchical logistic (`bernoulli_logit`) and Gaussian GLMM models of the form
//!
//! ```text
//! eta[i] = alpha0 + dot(x[i], beta) + u[group[i]]
//! y[i]   ~ likelihood(eta[i])
//! alpha0, beta[j], u[g] ~ Normal(0, prior_sd)
//! ```
//!
//! into both:
//! 1. A single-pass L1-tiled CPU megakernel (`TILE = 32`, [`BumpArena`] scratch, zero
//!    per-evaluation heap allocations) computing `logp` and the full exact reverse-mode
//!    gradient simultaneously, and
//! 2. A compact flat `vec4<u32>` (`[u32; 4]`) [`BytecodeProgram`] ready for direct upload
//!    into a persistent WGSL storage/uniform buffer (matching `numenomics-gpu/src/vnext_soa.rs`)
//!    with zero shader recompilation.

use crate::arena::BumpArena;
use numenomics_model::{
    Draw, Evaluator, Facts, FaultKind, Layout, Outcome, Posterior, SourceSpan, VarLayout,
};
use std::f64::consts::PI;
use std::sync::Arc;

/// Default L1-resident observation tile width.
pub const DEFAULT_TILE: usize = 32;

/// Number of `u32` words per `vec4<u32>` bytecode instruction packet.
pub const INSTR_WORDS: usize = 4;

/// Clear output gradient, accumulators, `logp`, and tile cursor.
pub const OP_ZERO_STATE: u32 = 0;
/// Load scalar intercept `alpha0 = theta[src0]`.
pub const OP_LOAD_ALPHA0: u32 = 1;
/// Load fixed-effect vector `beta = theta[src0..src0 + src1]`.
pub const OP_LOAD_BETA: u32 = 2;
/// Begin observation tile (`src0 = n_obs`, `src1 = tile_size`).
pub const OP_BEGIN_OBS_TILE: u32 = 3;
/// Compute tile dot products `eta[t] = dot(x[obs_base + t], beta)` (`src1 = n_features`).
pub const OP_DOT_X_BETA: u32 = 4;
/// Add scalar intercept `eta[t] += alpha0`.
pub const OP_ADD_ALPHA0: u32 = 5;
/// Gather group random effect `eta[t] += theta[src0 + group[obs_base + t]]`.
pub const OP_GATHER_U: u32 = 6;
/// Evaluate `bernoulli_logit` log-likelihood and `d_eta = y - sigmoid(eta)`.
pub const OP_BERNOULLI_LOGIT_VG: u32 = 7;
/// Evaluate Gaussian log-likelihood and `d_eta = (y - eta) / sigma^2`.
pub const OP_GAUSSIAN_VG: u32 = 8;
/// Accumulate scalar intercept adjoint `d_alpha0 += sum_t d_eta[t]`.
pub const OP_ACCUM_GRAD_ALPHA0: u32 = 9;
/// Accumulate fixed-effect adjoint `d_beta += X_tile^T @ d_eta` (`src1 = n_features`).
pub const OP_ACCUM_GRAD_BETA: u32 = 10;
/// Scatter-add random-effect adjoint `grad[dst + group[obs_base + t]] += d_eta[t]`.
pub const OP_SCATTER_GRAD_U: u32 = 11;
/// Advance tile cursor by `src1` and branch to `src0` if `obs_base < n_obs`.
pub const OP_END_OBS_TILE: u32 = 12;
/// Write accumulated `d_alpha0` to `grad[dst]` and `d_beta` to `grad[src0..]`.
pub const OP_STORE_PARAM_GRADS: u32 = 13;
/// Add isotropic `Normal(0, prior_sd)` prior log-density and gradient over `src0` params.
pub const OP_PRIOR_NORMAL_ALL: u32 = 14;
/// Terminate bytecode execution.
pub const OP_HALT: u32 = 15;

/// Supported observation likelihoods for fused GLMM lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlmmLikelihood {
    /// `y[i] ~ bernoulli_logit(eta[i])` with `y[i] in {0, 1}`.
    BernoulliLogit,
    /// `y[i] ~ normal(eta[i], obs_sd)` with fixed known `obs_sd > 0`.
    Gaussian,
}

/// Specification emitted into a flat `vec4<u32>` [`BytecodeProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmmSpec {
    /// Observation likelihood opcode selector.
    pub likelihood: GlmmLikelihood,
    /// Number of observations `N`.
    pub n_obs: u32,
    /// Number of fixed-effect covariates `P`.
    pub n_features: u32,
    /// Observation tile width (typically `32`).
    pub tile_size: u32,
    /// Offset of `alpha0` in `theta`.
    pub alpha0_off: u32,
    /// Offset of `beta` in `theta`.
    pub beta_off: u32,
    /// Offset of `u` in `theta`.
    pub u_off: u32,
    /// Total parameter count `1 + P + G`.
    pub total_dim: u32,
}

/// Pre-allocated scratch buffers for [`BytecodeProgram::eval_value_grad`].
///
/// Allocated once per worker thread so repeated evaluations perform zero heap allocations.
#[derive(Debug, Clone)]
pub struct BytecodeScratch {
    eta: Vec<f64>,
    d_eta: Vec<f64>,
    beta: Vec<f64>,
    d_beta: Vec<f64>,
    alpha0: f64,
    d_alpha0: f64,
}

impl BytecodeScratch {
    /// Allocates reusable VM scratch buffers for the given tile width and feature count.
    #[must_use]
    pub fn new(tile_size: usize, n_features: usize) -> Self {
        Self {
            eta: vec![0.0_f64; tile_size],
            d_eta: vec![0.0_f64; tile_size],
            beta: vec![0.0_f64; n_features],
            d_beta: vec![0.0_f64; n_features],
            alpha0: 0.0,
            d_alpha0: 0.0,
        }
    }

    /// Allocates VM scratch buffers sized exactly for `plan`.
    #[must_use]
    pub fn for_plan(plan: &GlmmFusedPlan) -> Self {
        Self::new(plan.tile_size(), plan.data().n_features)
    }
}

/// Compact flat `vec4<u32>` (`[u32; 4]`) instruction stream matching the persistent
/// storage/uniform buffer layout expected by `numenomics-gpu/src/vnext_soa.rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytecodeProgram {
    instrs: Vec<[u32; 4]>,
    words: Vec<u32>,
}

impl BytecodeProgram {
    /// Builds a [`BytecodeProgram`] from a vector of `vec4<u32>` instructions.
    #[must_use]
    pub fn from_instrs(instrs: Vec<[u32; 4]>) -> Self {
        let mut words = Vec::with_capacity(instrs.len() * INSTR_WORDS);
        for packet in &instrs {
            words.extend_from_slice(packet);
        }
        Self { instrs, words }
    }

    /// Creates an empty program.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            instrs: Vec::new(),
            words: Vec::new(),
        }
    }

    /// Appends a single `(op, dst, src0, src1)` instruction packet.
    pub fn push(&mut self, op: u32, dst: u32, src0: u32, src1: u32) {
        self.instrs.push([op, dst, src0, src1]);
        self.words.extend_from_slice(&[op, dst, src0, src1]);
    }

    /// Instruction packets as a slice of `[u32; 4]`.
    #[must_use]
    pub fn instrs(&self) -> &[[u32; 4]] {
        &self.instrs
    }

    /// Flat `u32` word stream (`len() == instrs().len() * 4`) ready for GPU upload.
    #[must_use]
    pub fn as_u32_words(&self) -> &[u32] {
        &self.words
    }

    /// Number of `vec4<u32>` instructions in the stream.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.instrs.len()
    }

    /// Returns `true` if the program contains no instructions.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.instrs.is_empty()
    }

    /// Total encoded byte size of the instruction stream (`len() * 16`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.instrs.len() * INSTR_WORDS * size_of::<u32>()
    }

    /// Executes this `vec4<u32>` instruction stream on `data` at parameter vector `theta`,
    /// writing the exact reverse-mode gradient into `grad` using pre-allocated `scratch`
    /// with zero heap allocations.
    ///
    /// # Errors
    /// Returns an error string if dimensions mismatch, an unknown opcode is encountered,
    /// scratch buffers are undersized, or execution runs past the end of the program.
    #[allow(clippy::too_many_lines)]
    pub fn eval_value_grad(
        &self,
        data: &GlmmData,
        theta: &[f64],
        grad: &mut [f64],
        scratch: &mut BytecodeScratch,
    ) -> Result<f64, String> {
        let dim = data.dim();
        if theta.len() != dim || grad.len() != dim {
            return Err(format!(
                "GLMM bytecode dimension mismatch: expected {dim}, got theta={} grad={}",
                theta.len(),
                grad.len()
            ));
        }
        let n_features = data.n_features;
        if scratch.beta.len() < n_features || scratch.d_beta.len() < n_features {
            return Err(format!(
                "GLMM bytecode scratch too small for {n_features} features"
            ));
        }

        let inv_obs_var = 1.0 / (data.obs_sd * data.obs_sd);
        let obs_log_norm = -0.5 * (2.0 * PI).ln() - data.obs_sd.ln();
        let inv_prior_var = 1.0 / (data.prior_sd * data.prior_sd);
        let prior_log_norm = 0.5 * (2.0 * PI).ln() + data.prior_sd.ln();

        let mut pc = 0_usize;
        let mut obs_base = 0_usize;
        let mut n_obs = 0_usize;
        let mut tile_len = 0_usize;
        let mut logp = 0.0_f64;

        loop {
            let &[op, dst, src0, src1] = self
                .instrs
                .get(pc)
                .ok_or_else(|| format!("bytecode pc {pc} out of bounds"))?;

            match op {
                OP_ZERO_STATE => {
                    grad.fill(0.0);
                    scratch.d_alpha0 = 0.0;
                    scratch.d_beta[..n_features].fill(0.0);
                    logp = 0.0;
                    obs_base = 0;
                }
                OP_LOAD_ALPHA0 => {
                    scratch.alpha0 = theta[src0 as usize];
                }
                OP_LOAD_BETA => {
                    let off = src0 as usize;
                    let p = src1 as usize;
                    scratch.beta[..p].copy_from_slice(&theta[off..off + p]);
                }
                OP_BEGIN_OBS_TILE => {
                    n_obs = src0 as usize;
                    let ts = src1 as usize;
                    if scratch.eta.len() < ts || scratch.d_eta.len() < ts {
                        return Err(format!("bytecode tile buffer smaller than tile size {ts}"));
                    }
                    tile_len = n_obs.saturating_sub(obs_base).min(ts);
                }
                OP_DOT_X_BETA => {
                    let p = src1 as usize;
                    for t in 0..tile_len {
                        let row_start = (obs_base + t) * p;
                        let row = &data.x[row_start..row_start + p];
                        let mut dot = 0.0_f64;
                        for j in 0..p {
                            dot += row[j] * scratch.beta[j];
                        }
                        scratch.eta[t] = dot;
                    }
                }
                OP_ADD_ALPHA0 => {
                    let a0 = scratch.alpha0;
                    for e in &mut scratch.eta[..tile_len] {
                        *e += a0;
                    }
                }
                OP_GATHER_U => {
                    let u_off = src0 as usize;
                    for t in 0..tile_len {
                        let g = data.group[obs_base + t] as usize;
                        scratch.eta[t] += theta[u_off + g];
                    }
                }
                OP_BERNOULLI_LOGIT_VG => {
                    for t in 0..tile_len {
                        let yi = data.y[obs_base + t];
                        let (ll, sig) = bernoulli_logit_val_sig(yi, scratch.eta[t]);
                        logp += ll;
                        scratch.d_eta[t] = yi - sig;
                    }
                }
                OP_GAUSSIAN_VG => {
                    for t in 0..tile_len {
                        let yi = data.y[obs_base + t];
                        let (ll, deriv) =
                            gaussian_val_deriv(yi, scratch.eta[t], inv_obs_var, obs_log_norm);
                        logp += ll;
                        scratch.d_eta[t] = deriv;
                    }
                }
                OP_ACCUM_GRAD_ALPHA0 => {
                    let mut sum = 0.0_f64;
                    for &de in &scratch.d_eta[..tile_len] {
                        sum += de;
                    }
                    scratch.d_alpha0 += sum;
                }
                OP_ACCUM_GRAD_BETA => {
                    let p = src1 as usize;
                    for t in 0..tile_len {
                        let de = scratch.d_eta[t];
                        let row_start = (obs_base + t) * p;
                        let row = &data.x[row_start..row_start + p];
                        for j in 0..p {
                            scratch.d_beta[j] += de * row[j];
                        }
                    }
                }
                OP_SCATTER_GRAD_U => {
                    let u_off = dst as usize;
                    for t in 0..tile_len {
                        let g = data.group[obs_base + t] as usize;
                        grad[u_off + g] += scratch.d_eta[t];
                    }
                }
                OP_END_OBS_TILE => {
                    obs_base += src1 as usize;
                    if obs_base < n_obs {
                        pc = src0 as usize;
                        continue;
                    }
                }
                OP_STORE_PARAM_GRADS => {
                    grad[dst as usize] += scratch.d_alpha0;
                    let beta_off = src0 as usize;
                    grad[beta_off..beta_off + n_features]
                        .copy_from_slice(&scratch.d_beta[..n_features]);
                }
                OP_PRIOR_NORMAL_ALL => {
                    let total = src0 as usize;
                    for (&t, g) in theta[..total].iter().zip(&mut grad[..total]) {
                        logp += -0.5 * t * t * inv_prior_var - prior_log_norm;
                        *g -= t * inv_prior_var;
                    }
                }
                OP_HALT => return Ok(logp),
                _ => return Err(format!("unknown GLMM bytecode opcode {op} at pc {pc}")),
            }
            pc += 1;
        }
    }
}

impl Default for BytecodeProgram {
    fn default() -> Self {
        Self::new()
    }
}

/// Validated dataset for a hierarchical logistic or Gaussian GLMM.
#[derive(Debug, Clone)]
pub struct GlmmData {
    /// Row-major covariate matrix `[n_obs * n_features]`.
    pub x: Vec<f64>,
    /// Observed responses `[n_obs]`.
    pub y: Vec<f64>,
    /// Group assignment per observation `[n_obs]`, each strictly `< n_groups`.
    pub group: Vec<u32>,
    /// Number of observations `N`.
    pub n_obs: usize,
    /// Number of groups `G`.
    pub n_groups: usize,
    /// Number of fixed-effect features `P`.
    pub n_features: usize,
    /// Fixed observation standard deviation (used by [`GlmmLikelihood::Gaussian`]).
    pub obs_sd: f64,
    /// Isotropic prior standard deviation on `alpha0`, `beta`, and `u`.
    pub prior_sd: f64,
}

impl GlmmData {
    /// Constructs and validates a [`GlmmData`] bundle.
    ///
    /// # Errors
    /// Returns an error string if array lengths mismatch, any group index is out of bounds,
    /// or `obs_sd` / `prior_sd` are non-positive or non-finite.
    pub fn new(
        x: Vec<f64>,
        y: Vec<f64>,
        group: Vec<u32>,
        n_groups: usize,
        n_features: usize,
        obs_sd: f64,
        prior_sd: f64,
    ) -> Result<Self, String> {
        let n_obs = y.len();
        let expected_x = n_obs
            .checked_mul(n_features)
            .ok_or_else(|| "GLMM x matrix size overflow".to_owned())?;
        if x.len() != expected_x {
            return Err(format!(
                "GLMM x length mismatch: expected {expected_x} ({n_obs} x {n_features}), got {}",
                x.len()
            ));
        }
        if group.len() != n_obs {
            return Err(format!(
                "GLMM group length mismatch: expected {n_obs}, got {}",
                group.len()
            ));
        }
        if n_groups == 0 {
            return Err("GLMM requires at least 1 group".to_owned());
        }
        for (i, &g) in group.iter().enumerate() {
            if (g as usize) >= n_groups {
                return Err(format!(
                    "GLMM group[{i}] = {g} out of bounds for n_groups = {n_groups}"
                ));
            }
        }
        if !(obs_sd > 0.0 && obs_sd.is_finite()) {
            return Err(format!("GLMM obs_sd must be finite and > 0, got {obs_sd}"));
        }
        if !(prior_sd > 0.0 && prior_sd.is_finite()) {
            return Err(format!(
                "GLMM prior_sd must be finite and > 0, got {prior_sd}"
            ));
        }
        Ok(Self {
            x,
            y,
            group,
            n_obs,
            n_groups,
            n_features,
            obs_sd,
            prior_sd,
        })
    }

    /// Convenience constructor for Bernoulli-logit GLMM data (`prior_sd = 1.0`).
    ///
    /// # Errors
    /// Returns an error string on invalid shapes, group bounds, or non-finite prior scale.
    pub fn new_bernoulli(
        x: Vec<f64>,
        y: Vec<f64>,
        group: Vec<u32>,
        n_groups: usize,
        n_features: usize,
        prior_sd: f64,
    ) -> Result<Self, String> {
        Self::new(x, y, group, n_groups, n_features, 1.0, prior_sd)
    }

    /// Convenience constructor for Gaussian GLMM data with fixed observation sd `obs_sd`.
    ///
    /// # Errors
    /// Returns an error string on invalid shapes, group bounds, or non-positive scales.
    pub fn new_gaussian(
        x: Vec<f64>,
        y: Vec<f64>,
        group: Vec<u32>,
        n_groups: usize,
        n_features: usize,
        obs_sd: f64,
        prior_sd: f64,
    ) -> Result<Self, String> {
        Self::new(x, y, group, n_groups, n_features, obs_sd, prior_sd)
    }

    /// Total parameter count `1 + n_features + n_groups`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        1 + self.n_features + self.n_groups
    }
}

/// Lowered Tier 2 fused L1-tiled CPU megakernel + `vec4<u32>` GPU-ready bytecode plan.
#[derive(Debug, Clone)]
pub struct GlmmFusedPlan {
    data: GlmmData,
    likelihood: GlmmLikelihood,
    tile_size: usize,
    spec: GlmmSpec,
    bytecode: BytecodeProgram,
    inv_obs_var: f64,
    obs_log_norm: f64,
    inv_prior_var: f64,
    prior_log_norm: f64,
}

impl GlmmFusedPlan {
    /// Lowers a validated [`GlmmData`] dataset into a fused CPU megakernel and
    /// compact `vec4<u32>` [`BytecodeProgram`].
    ///
    /// # Errors
    /// Returns an error string if `tile_size == 0` or dimensions exceed `u32::MAX`.
    pub fn from_data(
        data: GlmmData,
        likelihood: GlmmLikelihood,
        tile_size: usize,
    ) -> Result<Self, String> {
        if tile_size == 0 {
            return Err("GLMM tile_size must be >= 1".to_owned());
        }
        let n_obs =
            u32::try_from(data.n_obs).map_err(|_| "GLMM n_obs exceeds u32::MAX".to_owned())?;
        let n_features = u32::try_from(data.n_features)
            .map_err(|_| "GLMM n_features exceeds u32::MAX".to_owned())?;
        let ts =
            u32::try_from(tile_size).map_err(|_| "GLMM tile_size exceeds u32::MAX".to_owned())?;
        let total_dim =
            u32::try_from(data.dim()).map_err(|_| "GLMM dim exceeds u32::MAX".to_owned())?;

        let spec = GlmmSpec {
            likelihood,
            n_obs,
            n_features,
            tile_size: ts,
            alpha0_off: 0,
            beta_off: 1,
            u_off: 1 + n_features,
            total_dim,
        };
        let bytecode = compile_glmm_bytecode(spec);
        let inv_obs_var = 1.0 / (data.obs_sd * data.obs_sd);
        let obs_log_norm = -0.5 * (2.0 * PI).ln() - data.obs_sd.ln();
        let inv_prior_var = 1.0 / (data.prior_sd * data.prior_sd);
        let prior_log_norm = 0.5 * (2.0 * PI).ln() + data.prior_sd.ln();

        Ok(Self {
            data,
            likelihood,
            tile_size,
            spec,
            bytecode,
            inv_obs_var,
            obs_log_norm,
            inv_prior_var,
            prior_log_norm,
        })
    }

    /// Compiles a GLMM specification into a flat `vec4<u32>` [`BytecodeProgram`].
    #[must_use]
    pub fn compile_bytecode(spec: GlmmSpec) -> BytecodeProgram {
        compile_glmm_bytecode(spec)
    }

    /// Borrow the bound GLMM data.
    #[must_use]
    pub const fn data(&self) -> &GlmmData {
        &self.data
    }

    /// Observation likelihood family.
    #[must_use]
    pub const fn likelihood(&self) -> GlmmLikelihood {
        self.likelihood
    }

    /// L1 tile width (default `32`).
    #[must_use]
    pub const fn tile_size(&self) -> usize {
        self.tile_size
    }

    /// Emitted GLMM bytecode specification.
    #[must_use]
    pub const fn spec(&self) -> GlmmSpec {
        self.spec
    }

    /// Borrow the compact `vec4<u32>` bytecode program.
    #[must_use]
    pub const fn bytecode(&self) -> &BytecodeProgram {
        &self.bytecode
    }

    /// Number of `f64` elements required in a [`BumpArena`] for [`Self::eval_fused_value_grad`].
    #[must_use]
    pub const fn required_scratch_f64(&self) -> usize {
        2 * self.tile_size + 2 * self.data.n_features
    }

    /// Allocates a [`BumpArena`] sized exactly for this plan.
    #[must_use]
    pub fn new_arena(&self) -> BumpArena {
        BumpArena::with_capacity(self.required_scratch_f64())
    }

    /// Tier 2 single-pass fused L1-tiled CPU megakernel.
    ///
    /// Uses `arena` for scratch (`eta`, `d_eta`, `beta`, `d_beta`) and performs
    /// **zero heap allocations** per call. Computes exact `logp` and exact full
    /// reverse-mode gradient into `grad` in one pass over the observation tiles.
    ///
    /// # Panics
    /// Panics if `theta.len() != dim`, `grad.len() != dim`, or `arena` is smaller than
    /// [`Self::required_scratch_f64`].
    #[must_use]
    pub fn eval_fused_value_grad(
        &self,
        theta: &[f64],
        grad: &mut [f64],
        arena: &mut BumpArena,
    ) -> f64 {
        let dim = self.data.dim();
        assert_eq!(theta.len(), dim, "theta length mismatch");
        assert_eq!(grad.len(), dim, "grad length mismatch");

        let p = self.data.n_features;
        let u_off = 1 + p;
        let n_obs = self.data.n_obs;
        let ts = self.tile_size;

        arena.reset();
        let (tile_buf, beta_buf) = arena.alloc_slice(2 * ts + 2 * p).split_at_mut(2 * ts);
        let (eta_tile, d_eta_tile) = tile_buf.split_at_mut(ts);
        let (beta, d_beta) = beta_buf.split_at_mut(p);

        let alpha0 = theta[0];
        beta.copy_from_slice(&theta[1..u_off]);
        d_beta.fill(0.0);
        let u = &theta[u_off..];

        grad.fill(0.0);
        let grad_u = &mut grad[u_off..];

        let mut logp = 0.0_f64;
        let mut d_alpha0 = 0.0_f64;

        let full_tiles = n_obs / ts;
        for tile_idx in 0..full_tiles {
            let base = tile_idx * ts;
            let x_tile = &self.data.x[base * p..(base + ts) * p];
            let y_tile = &self.data.y[base..base + ts];
            let g_tile = &self.data.group[base..base + ts];

            // Forward pass (L1/register-resident tile)
            for t in 0..ts {
                let row = &x_tile[t * p..(t + 1) * p];
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot += row[j] * beta[j];
                }
                let eta = alpha0 + dot + u[g_tile[t] as usize];
                eta_tile[t] = eta;

                let (ll, de) = self.eval_obs_val_deriv(y_tile[t], eta);
                logp += ll;
                d_eta_tile[t] = de;
            }

            // Reverse pass while `d_eta_tile`, `x_tile`, `g_tile` stay hot in L1
            for t in 0..ts {
                let de = d_eta_tile[t];
                d_alpha0 += de;
                let row = &x_tile[t * p..(t + 1) * p];
                for j in 0..p {
                    d_beta[j] += de * row[j];
                }
                grad_u[g_tile[t] as usize] += de;
            }
        }

        // Tail tile (when `n_obs` is not an exact multiple of `tile_size`)
        let rem_base = full_tiles * ts;
        let rem = n_obs - rem_base;
        if rem > 0 {
            let x_tile = &self.data.x[rem_base * p..n_obs * p];
            let y_tile = &self.data.y[rem_base..n_obs];
            let g_tile = &self.data.group[rem_base..n_obs];

            for t in 0..rem {
                let row = &x_tile[t * p..(t + 1) * p];
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot += row[j] * beta[j];
                }
                let eta = alpha0 + dot + u[g_tile[t] as usize];
                eta_tile[t] = eta;

                let (ll, de) = self.eval_obs_val_deriv(y_tile[t], eta);
                logp += ll;
                d_eta_tile[t] = de;
            }

            for t in 0..rem {
                let de = d_eta_tile[t];
                d_alpha0 += de;
                let row = &x_tile[t * p..(t + 1) * p];
                for j in 0..p {
                    d_beta[j] += de * row[j];
                }
                grad_u[g_tile[t] as usize] += de;
            }
        }

        grad[0] = d_alpha0;
        grad[1..u_off].copy_from_slice(d_beta);

        // Isotropic Normal(0, prior_sd) priors across all parameters
        for (gk, &tk) in grad.iter_mut().zip(theta.iter()) {
            logp += -0.5 * tk * tk * self.inv_prior_var - self.prior_log_norm;
            *gk -= tk * self.inv_prior_var;
        }

        logp
    }

    #[inline]
    fn eval_obs_val_deriv(&self, y: f64, eta: f64) -> (f64, f64) {
        match self.likelihood {
            GlmmLikelihood::BernoulliLogit => {
                let (ll, sig) = bernoulli_logit_val_sig(y, eta);
                (ll, y - sig)
            }
            GlmmLikelihood::Gaussian => {
                gaussian_val_deriv(y, eta, self.inv_obs_var, self.obs_log_norm)
            }
        }
    }
}

/// Compiles a [`GlmmSpec`] into a compact `vec4<u32>` [`BytecodeProgram`].
#[must_use]
pub fn compile_glmm_bytecode(spec: GlmmSpec) -> BytecodeProgram {
    let mut prog = BytecodeProgram::new();
    prog.push(OP_ZERO_STATE, 0, 0, 0);
    prog.push(OP_LOAD_ALPHA0, 0, spec.alpha0_off, 0);
    prog.push(OP_LOAD_BETA, 0, spec.beta_off, spec.n_features);

    let loop_pc = u32::try_from(prog.len()).unwrap_or(0);
    prog.push(OP_BEGIN_OBS_TILE, 0, spec.n_obs, spec.tile_size);
    prog.push(OP_DOT_X_BETA, 0, 0, spec.n_features);
    prog.push(OP_ADD_ALPHA0, 0, 0, 0);
    prog.push(OP_GATHER_U, 0, spec.u_off, 0);
    let vg_op = match spec.likelihood {
        GlmmLikelihood::BernoulliLogit => OP_BERNOULLI_LOGIT_VG,
        GlmmLikelihood::Gaussian => OP_GAUSSIAN_VG,
    };
    prog.push(vg_op, 1, 0, 0);
    prog.push(OP_ACCUM_GRAD_ALPHA0, 0, 1, 0);
    prog.push(OP_ACCUM_GRAD_BETA, 0, 1, spec.n_features);
    prog.push(OP_SCATTER_GRAD_U, spec.u_off, 1, 0);
    prog.push(OP_END_OBS_TILE, 0, loop_pc, spec.tile_size);

    prog.push(OP_STORE_PARAM_GRADS, spec.alpha0_off, spec.beta_off, 0);
    prog.push(OP_PRIOR_NORMAL_ALL, 0, spec.total_dim, 0);
    prog.push(OP_HALT, 0, 0, 0);
    prog
}

/// Numerically stable Bernoulli-logit `(log_prob, sigmoid(eta))` using a single `exp()`.
#[inline]
#[must_use]
pub fn bernoulli_logit_val_sig(y: f64, eta: f64) -> (f64, f64) {
    if eta >= 0.0 {
        let e = (-eta).exp();
        let inv = 1.0 / (1.0 + e);
        let softplus = eta + e.ln_1p();
        (y * eta - softplus, inv)
    } else {
        let e = eta.exp();
        let inv = 1.0 / (1.0 + e);
        let softplus = e.ln_1p();
        (y * eta - softplus, e * inv)
    }
}

/// Exact Gaussian `(log_prob, d_log_prob / d_eta)` for fixed variance.
#[inline]
#[must_use]
pub fn gaussian_val_deriv(y: f64, eta: f64, inv_var: f64, log_norm: f64) -> (f64, f64) {
    let resid = y - eta;
    (log_norm - 0.5 * resid * resid * inv_var, resid * inv_var)
}

/// [`Posterior`] wrapper over a [`GlmmFusedPlan`] for direct Cascade / NUTS sampling.
#[derive(Debug, Clone)]
pub struct FusedGlmmPosterior {
    plan: Arc<GlmmFusedPlan>,
    layout: Layout,
    facts: Facts,
}

impl FusedGlmmPosterior {
    /// Wraps a lowered [`GlmmFusedPlan`] as a thread-safe [`Posterior`].
    #[must_use]
    pub fn new(plan: GlmmFusedPlan) -> Self {
        let p = plan.data.n_features;
        let g = plan.data.n_groups;
        let total_dim = plan.data.dim();
        let layout = Layout {
            vars: vec![
                VarLayout {
                    name: "alpha0".to_owned(),
                    dims: Vec::new(),
                    shape: Vec::new(),
                    offset: 0,
                    len: 1,
                },
                VarLayout {
                    name: "beta".to_owned(),
                    dims: Vec::new(),
                    shape: vec![p],
                    offset: 1,
                    len: p,
                },
                VarLayout {
                    name: "u".to_owned(),
                    dims: Vec::new(),
                    shape: vec![g],
                    offset: 1 + p,
                    len: g,
                },
            ],
            total_dim,
            unconstrained: true,
        };
        let facts = Facts {
            plate_count: 2,
            has_discrete_latents: false,
            notes: vec![format!(
                "Tier 2 fused L1-tiled GLMM ({:?}, TILE={}, bytecode={} vec4<u32> / {} bytes)",
                plan.likelihood,
                plan.tile_size,
                plan.bytecode.len(),
                plan.bytecode.byte_len()
            )],
        };
        Self {
            plan: Arc::new(plan),
            layout,
            facts,
        }
    }

    /// Borrow the underlying [`GlmmFusedPlan`].
    #[must_use]
    pub fn plan(&self) -> &GlmmFusedPlan {
        &self.plan
    }

    /// Borrow the compact `vec4<u32>` GPU-ready bytecode program.
    #[must_use]
    pub fn bytecode(&self) -> &BytecodeProgram {
        self.plan.bytecode()
    }
}

/// Worker-local zero-allocation evaluator spawned by [`FusedGlmmPosterior::evaluator`].
#[derive(Debug)]
pub struct FusedGlmmEvaluator {
    plan: Arc<GlmmFusedPlan>,
    arena: BumpArena,
}

impl Evaluator for FusedGlmmEvaluator {
    fn dim(&self) -> usize {
        self.plan.data.dim()
    }

    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome {
        let dim = self.plan.data.dim();
        if q.len() != dim || g.len() != dim {
            return Outcome::Fault {
                site: SourceSpan::SYNTHETIC,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "FusedGlmmEvaluator expected dim {dim}, got q={} g={}",
                    q.len(),
                    g.len()
                ),
            };
        }
        for &qi in q {
            if !qi.is_finite() {
                return Outcome::Fault {
                    site: SourceSpan::SYNTHETIC,
                    kind: if qi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate in FusedGlmmEvaluator".to_owned(),
                };
            }
        }

        let logp = self.plan.eval_fused_value_grad(q, g, &mut self.arena);
        if !logp.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Outcome::Fault {
                site: SourceSpan::SYNTHETIC,
                kind: if logp.is_nan() || g.iter().any(|v| v.is_nan()) {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite log-density or gradient in FusedGlmmEvaluator".to_owned(),
            };
        }
        Outcome::Finite(logp)
    }
}

impl Posterior for FusedGlmmPosterior {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn evaluator(&self) -> Box<dyn Evaluator> {
        let arena = self.plan.new_arena();
        Box::new(FusedGlmmEvaluator {
            plan: Arc::clone(&self.plan),
            arena,
        })
    }

    fn facts(&self) -> &Facts {
        &self.facts
    }

    fn reconstruct(&self, q: &[f64], _seed: u64) -> Result<Draw, String> {
        let dim = self.plan.data.dim();
        if q.len() != dim {
            return Err(format!(
                "FusedGlmmPosterior::reconstruct expected dim {dim}, got {}",
                q.len()
            ));
        }
        let u_off = 1 + self.plan.data.n_features;
        let mut draw = Draw::default();
        draw.values.insert("alpha0".to_owned(), vec![q[0]]);
        draw.values.insert("beta".to_owned(), q[1..u_off].to_vec());
        draw.values.insert("u".to_owned(), q[u_off..].to_vec());
        Ok(draw)
    }
}
