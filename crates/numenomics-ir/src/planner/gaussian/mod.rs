//! Exact elimination of log-quadratic (conditionally Gaussian) latent blocks.
//!
//! A coordinate block `W` is eliminable when every factor touching it is *log-quadratic* in
//! `W`: Gaussian-family factors whose location argument is affine in `W` with `W`-free
//! scale, and Wiener first-passage factors whose drift is affine in `W` (the Girsanov tilt
//! `v B - v^2 T / 2`). The joint contribution is `c + b^T w - w^T P w / 2` and
//!
//! ```text
//! ln \int exp(c + b^T w - w^T P w / 2) dw = c + b^T P^{-1} b / 2 + (d/2) ln 2 pi - ln det P / 2,
//! w | rest ~ N(P^{-1} b, P^{-1}).
//! ```
//!
//! Linear-Gaussian members with a data-only design use hoisted sufficient statistics
//! (`G = A^T A`, `A^T y`, ...) so the per-evaluation cost is independent of `n`.
//!
//! When every member factor has a data-constant design matrix (only scalar precision/scale
//! and offset expressions depend on kept coordinates), three exact pre-hoisted fast paths
//! eliminate per-evaluation `FactorNode` tape sweeps and dense `P^{-1}` inversions:
//!
//! 1. **Spectral 2-Group** (`P = tau_y G + tau_w M_0`, `M_0` SPD): precomputes the
//!    generalized eigendecomposition once so log-density + exact analytic gradient runs in
//!    `O(d)` and exact back-sampling runs in `O(d^2)` with zero Cholesky.
//! 2. **Block-Arrowhead Schur** (`J` independent `b_j <= 8` plate blocks + `H <= 16` hubs):
//!    pre-hoists all observations into block sufficient statistics so log-density, exact
//!    analytic gradient, and exact back-sampling all run in `O(J b^3 + H^3)`.
//! 3. **Pre-Hoisted Multi-Group with Diagonal-Inverse Trace Identity** (`P = tau_y G_y + D`):
//!    pre-hoists all observations into constant group sufficient statistics and computes
//!    `tr(P^{-1} G_y) = (d - sum_i (P^{-1})_{ii} D_i) / tau_y` using only `diag(P^{-1})`
//!    from `L^{-1}` column norms (avoiding dense `chol_inverse_sym`).

mod arrowhead_dynamic;
mod arrowhead_hoisted;
mod assemble;
mod cache;
mod eig;
mod eval;
mod hoist;
mod multigroup;
mod spectral_2group;
#[cfg(test)]
mod tests;

pub use assemble::{GaussianMarginalSpec, MemberForm, ScalarFamily};
#[allow(unused_imports)]
pub(crate) use assemble::{
    QuadSink, Quadratic, assemble, assemble_into, member_form, quadratic_capable,
};
pub(crate) use cache::CompiledFastPath;
pub(crate) use eval::{
    MarginalAdjoint, marginal_log_density_f64_with_fast_path, marginal_log_density_with_fast_path,
    sample_conditional_with_fast_path,
};
pub use eval::{
    conditional, conditional_covariance, fast_path_kind, marginal_log_density,
    marginal_log_density_general, marginal_log_density_grad, marginal_log_density_grad_general,
    sample_conditional,
};
pub(crate) use hoist::FastEval;
