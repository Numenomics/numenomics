//! Black-box neck-pencil multi-driver funnel recovery and affine-invariant transport.
//!
//! Targets in the high-dimensional hierarchical scale-coupled family
//!
//! ```text
//! log p(z) = F(z) - (1/2) sum_{k=1}^K exp(-2 a_k^T z) ||C_k z - d_k||^2 + linear(z)
//! ```
//!
//! (which includes rotated multi-layer Bayesian neural networks such as `friends_digits_bnn`
//! and `friends_breast_cancer_bnn`, and general multi-driver funnels under arbitrary invertible
//! affine salts `A`) share an exact, affine-invariant generalized-eigenvalue pencil signature in
//! the prior-dominated neck:
//!
//! 1. **Exponential-growth pre-screen (~24-48 gradients):** Probe along differences `v = z_b - z_a`
//!    between warmup chain states. Linear/Gaussian and bounded-likelihood non-funnel targets exhibit
//!    at most linear gradient growth (`||g(z + s v) - g(z)|| / (s ||g(z + v) - g(z)||) ≈ 1`) and
//!    reject immediately with zero Hessians. Exponential-precision funnels grow super-linearly and
//!    identify a sweet-spot neck point `x_1` where the prior dominates without `f64` overflow.
//! 2. **Neck pencil `H_1^{-1} H_2`:** Evaluate two Hessians `H_1 = H(x_1)` and `H_2 = H(x_2)` with
//!    `x_2 = x_1 + delta v`. Every scale-coupled group of `m_k` children sharing driver `a_k`
//!    produces a real positive eigenvalue `r_k = exp(-2 a_k^T (x_2 - x_1))` repeated at least
//!    `m_k - 1` times, invariant under any invertible affine reparameterization `A`.
//! 3. **Exact driver recovery:** Probing twice inside each repeated eigenspace along normalized
//!    vectors `e` yields `T = (g(x_1 + e) + g(x_1 - e) - 2 g(x_1)) / 2 || a_k`, rescaled to exact
//!    magnitude via `-ln(r_k) / (2 a_hat^T (x_2 - x_1))` and cross-checked for two-probe agreement
//!    and orthogonality to the child eigenspace.
//! 4. **Isolated deep-neck child blocks:** Stepping along the minimum-norm dual direction `v_k`
//!    (`a_k^T v_k = 1`, `a_j^T v_k = 0` for `j != k`) isolates block `k`, recovering its exact
//!    rank `n_k`, covector matrix `C_k` (including its `a_k`-component), and center `d_k`.
//! 5. **Dual-score James-Stein complement shear (zero extra target evals):** For any leftover
//!    non-child, non-driver coordinates `b` (e.g., BNN biases), an arbitrary complement shears child
//!    weights `w_k = exp(t_k) q_k` into `b` and creates artificial exponential driver stiffness.
//!    Regressing likelihood-residual child and driver scores onto leftover scores `g_b = D_b^T g`
//!    with mode-wise James-Stein positive-part shrinkage removes artificial coupling while
//!    preserving an exact unit-Jacobian shear.
//! 6. **Smooth `C^2` flat-top transport & strict admission gates:** Exact bijection with `C^2`
//!    flat-top log-scale saturation (`phi(t) = t` identically on `|t| <= 0.75 B`, strictly bounded
//!    by `|phi(t)| < B = 13 ln 2`), verified for floating-point round-trip invertibility,
//!    finite-difference VJP pullback parity, unseen-point precision scaling, and non-trivial prior
//!    curvature fraction before installation.
//!
//! The pencil multiplicity lemma and complement-shear multi-driver bijectivity / unit-Jacobian
//! theorems are formalized in Lean 4 (`Cascade.Transforms.NeckPencil`).

use std::f64::consts::LN_2;
use std::sync::atomic::{AtomicUsize, Ordering};

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{ComputeEigenvectors, evd_real, evd_scratch};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
use faer::linalg::lu::partial_pivoting::inverse::{
    inverse as lu_inverse, inverse_scratch as lu_inverse_scratch,
};
use faer::linalg::lu::partial_pivoting::solve::{
    solve_in_place as lu_solve_in_place, solve_in_place_scratch as lu_solve_in_place_scratch,
};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::linalg::svd::{ComputeSvdVectors, svd as faer_svd, svd_scratch as faer_svd_scratch};
use faer::{Conj, Mat, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::stats;

use crate::linalg;
use crate::par::par_map;

/// Maximum magnitude of `|phi(t_k)|` in the `C^2` flat-top log-scale saturation (`2^13` scale
/// factor, `2^26` precision ratio — matching `COND_GAUSS_MAX_EXPONENT / 2`).
pub const NECK_MAX_LOG_SCALE: f64 = 13.0 * LN_2;

/// Fraction of `NECK_MAX_LOG_SCALE` over which `phi(t) = t` is the exact identity (`C^2` join).
const FLAT_TOP_FRAC: f64 = 0.75;

/// Tuning and strict acceptance thresholds for [`NeckPencilTransport`].
#[derive(Clone, Debug, PartialEq)]
pub struct NeckPencilConfig {
    /// Minimum target dimension for the API (the engine gates at `d > 64`).
    pub min_dim: usize,
    /// Maximum number of warmup anchor pairs inspected during the cheap pre-screen.
    pub max_pairs: usize,
    /// Maximum number of neck rays evaluated with two-Hessian pencils.
    pub max_rays: usize,
    /// Maximum number of independent drivers recovered.
    pub max_drivers: usize,
    /// Minimum repeated-eigenvalue cluster size (`m_k - 1 >= min_cluster_size`).
    pub min_cluster_size: usize,
    /// Minimum super-linear gradient growth ratio required to trigger Hessian pencils.
    pub min_growth_ratio: f64,
    /// Preferred lower bound on super-linear growth ratio for sweet-spot neck depth.
    pub target_growth_lo: f64,
    /// Preferred upper bound on super-linear growth ratio for sweet-spot neck depth.
    pub target_growth_hi: f64,
    /// Upper cap on `||g(x)||` during neck stepping to prevent `f64` cancellation.
    pub max_grad_norm: f64,
    /// Log-eigenvalue clustering tolerance for grouping repeated pencil eigenvalues.
    pub cluster_tol: f64,
    /// Minimum `|ln(r_k)|` for a pencil eigenvalue cluster to count as scale-varying.
    pub min_abs_log_eig: f64,
    /// Maximum allowed relative round-trip error `||T^{-1}(T(u)) - u|| / (1 + ||u||)`.
    pub max_roundtrip_rel_err: f64,
    /// Maximum allowed relative finite-difference VJP pullback error.
    pub max_vjp_rel_err: f64,
    /// Minimum median prior-to-total precision fraction at typical draws for a block to be
    /// admitted (rejects data-dominated blocks where non-centering would hurt).
    pub min_prior_frac: f64,
    /// Maximum allowed median neck-mass scaling rate `kappa / n := 1 + (v · grad log p) / n`
    /// evaluated along the neck `C_k x = d_k` across warmup anchors. A true scale prior carries
    /// log-normalizer `-n t` (`kappa / n = g'(t) / n`, centered at `0` and potentially negative
    /// for small rank / strong prior shrinkage); a likelihood block carries no `-n t` normalizer
    /// (`kappa / n = 1 + g'(t) / n`, centered at `1`). Blocks pass the one-sided gate
    /// `kappa / n < max_neck_mass_rate` (default midpoint `0.5`, formalized in
    /// `Cascade.Transforms.NeckPencil.neckMassRate_midpoint_separation`).
    pub max_neck_mass_rate: f64,
    /// Maximum allowed median separability discrepancy
    /// `|kappa_proj(x_proj) - kappa_analytic(z)| / n`, where
    /// `kappa_analytic(z) / n := 1 + (v · grad log p(z) - exp(-2 a^T z) ||C_k z - d_k||^2) / n`.
    /// The default threshold (`4.0`) is an empirical separability guard (not Lean-derived).
    /// `discrepancy = 0` holds whenever the non-block residual `g` has `v · grad g` unchanged by
    /// projecting `z` onto `C_k x = d_k` (regardless of how negative `g'(t) / n` is); a large
    /// discrepancy refutes separability (e.g. non-centered intercept likelihood blocks whose
    /// projection onto `C_k x = d_k` blows up non-block data residuals).
    pub max_neck_mass_sep: f64,
    /// Deterministic Philox root seed for probe vectors.
    pub seed: u64,
}

impl Default for NeckPencilConfig {
    fn default() -> Self {
        Self {
            min_dim: 8,
            max_pairs: 4,
            max_rays: 6,
            max_drivers: 8,
            min_cluster_size: 3,
            min_growth_ratio: 20.0,
            target_growth_lo: 200.0,
            target_growth_hi: 1e6,
            max_grad_norm: 1e11,
            cluster_tol: 2e-3,
            min_abs_log_eig: 0.02,
            max_roundtrip_rel_err: 1e-7,
            max_vjp_rel_err: 1e-5,
            min_prior_frac: 0.01,
            max_neck_mass_rate: 0.5,
            max_neck_mass_sep: 4.0,
            seed: 0x4E45_434B_5045_4E43,
        }
    }
}

/// Detailed discovery, complement-shear, and admission diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NeckPencilDiagnostics {
    /// True iff all discovery, structural, numerical, and admission gates passed.
    pub active: bool,
    /// Human-readable reason if rejected (`None` when `active == true`).
    pub reject_reason: Option<String>,
    /// Target dimension.
    pub dim: usize,
    /// Total metered target gradient evaluations consumed.
    pub probes_used: usize,
    /// Number of independent drivers recovered.
    pub n_drivers: usize,
    /// Child block ranks `[n_1, ..., n_K]`.
    pub child_ranks: Vec<usize>,
    /// Leftover (non-child, non-driver) complement dimension `r = d - sum(n_k) - K`.
    pub complement_dim: usize,
    /// True if dual-score James-Stein complement shear was applied and accepted.
    pub complement_shear_applied: bool,
    /// Worst relative round-trip error observed during numerical verification.
    pub max_roundtrip_err: f64,
    /// Worst relative VJP finite-difference error observed during numerical verification.
    pub max_vjp_err: f64,
    /// Empirical driver-score standard deviations before complement shear (`S = 0`).
    pub driver_score_sd_before: Vec<f64>,
    /// Empirical driver-score standard deviations after complement shear.
    pub driver_score_sd_after: Vec<f64>,
    /// Minimum observed median prior-to-total precision fraction across admitted child blocks.
    pub min_prior_frac_observed: f64,
    /// Maximum signed median neck-mass scaling rate `kappa / n` across admitted child blocks
    /// (`None` when no block is admitted).
    pub max_neck_mass_rate_observed: Option<f64>,
    /// Signed median neck-mass scaling rates `kappa / n` for all candidate blocks that reached
    /// the neck-mass gate (including rejected candidates).
    pub candidate_neck_mass_rates: Vec<f64>,
}

/// Affine-invariant multi-driver funnel transport `x = T(u)`.
///
/// Transported coordinates `u` pack:
/// - `u[0 .. n_children]`: non-centered child coordinates `q_1, ..., q_K` (unit prior scale),
/// - `u[n_children .. n_children + n_drivers]`: shifted driver coordinates `t_k = a_k^T x - l_{0,k}`,
/// - `u[n_children + n_drivers .. dim]`: leftover complement coordinates `b`.
///
/// The forward map is `p = (exp(phi(t_1)) q_1, ..., exp(phi(t_K)) q_K, t, b)` followed by
/// `x = z_off + B p`, where `B = F^{-1}` and `phi` is the `C^2` flat-top saturation bounded by
/// `NECK_MAX_LOG_SCALE`.
#[derive(Clone, Debug, PartialEq)]
pub struct NeckPencilTransport {
    dim: usize,
    child_ranks: Vec<usize>,
    n_children: usize,
    /// Row-major `d x d` forward covector matrix `F = [C_1; ...; C_K; A_s; K_0]`.
    f_mat: Vec<f64>,
    /// Row-major `d x d` inverse `B = F^{-1}`.
    b_mat: Vec<f64>,
    /// Row-major `d x d` transpose `B^T = F^{-T}` for fast SIMD pullback `gemv_row_major`.
    b_mat_t: Vec<f64>,
    /// Row offsets `d_off = [d_1, ..., d_K, l_{0,1}, ..., l_{0,K}, d_b]` (length `d`).
    d_off: Vec<f64>,
    /// Target-space origin `z_off = B d_off` (length `d`).
    z_off: Vec<f64>,
    /// Constant `ln|det B|`.
    log_abs_det_b: f64,
    /// Smooth `C^2` flat-top log-scale bound `B_ell`.
    bound_log_scale: f64,
    /// Affine-invariant initial inverse-mass diagonal in transported `u`-space derived from the
    /// reference Hessian `M_b` after block-orthogonal alignment (used to warm-start re-equilibration).
    initial_inv_mass_diag: Vec<f64>,
    /// Diagnostics captured when constructed.
    diagnostics: NeckPencilDiagnostics,
}

/// Smooth `C^2` flat-top saturation `t -> (phi(t), phi'(t))` matching the exact identity on
/// `|t| <= 0.75 * bound` and staying strictly within `(-bound, +bound)`.
#[inline]
pub(crate) fn smooth_log_scale(t: f64, bound: f64) -> (f64, f64) {
    let lin = FLAT_TOP_FRAC * bound;
    let abs_t = t.abs();
    if abs_t <= lin {
        (t, 1.0)
    } else {
        let wing = bound - lin;
        let th = ((abs_t - lin) / wing).tanh();
        let mag = lin + wing * th;
        (mag.copysign(t), 1.0 - th * th)
    }
}

/// Conservative gradient evaluation budget for a full neck-pencil fit in `dim` dimensions
/// (2-3 pencil rays + reference metric + 2-3 isolated deep-neck Hessians per driver).
#[must_use]
pub const fn estimated_fit_evals(dim: usize) -> u64 {
    // 14 Hessians * (2 * dim) + ~200 scalar probes.
    let d = dim as u64;
    28_u64.saturating_mul(d).saturating_add(256)
}

/// Cheap pre-screen cost (gradient probes only, zero Hessians) before committing to a pencil.
#[must_use]
pub const fn prescreen_evals() -> u64 {
    64
}

impl NeckPencilTransport {
    /// Discover and fit a multi-driver funnel transport from warmup positions, stored warmup
    /// gradients, and metered target evaluations using default strict configuration.
    pub fn discover_and_fit(
        warmup_positions: &[Vec<f64>],
        warmup_grads: &[Vec<f64>],
        eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
    ) -> (Option<Self>, NeckPencilDiagnostics) {
        Self::discover_and_fit_with_config(
            warmup_positions,
            warmup_grads,
            &NeckPencilConfig::default(),
            eval,
        )
    }

    /// Discover and fit with an explicit [`NeckPencilConfig`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::similar_names
    )]
    pub fn discover_and_fit_with_config(
        warmup_positions: &[Vec<f64>],
        warmup_grads: &[Vec<f64>],
        cfg: &NeckPencilConfig,
        eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
    ) -> (Option<Self>, NeckPencilDiagnostics) {
        let mut diag = NeckPencilDiagnostics::default();
        let reject = |diag: &mut NeckPencilDiagnostics, probes: &AtomicUsize, msg: String| {
            diag.active = false;
            diag.probes_used = probes.load(Ordering::Relaxed);
            diag.reject_reason = Some(msg);
        };

        let probes = AtomicUsize::new(0);
        let Some(first) = warmup_positions.first() else {
            reject(
                &mut diag,
                &probes,
                "no warmup positions supplied".to_owned(),
            );
            return (None, diag);
        };
        let d = first.len();
        diag.dim = d;
        if d < cfg.min_dim {
            reject(
                &mut diag,
                &probes,
                format!("dimension {d} below min_dim {}", cfg.min_dim),
            );
            return (None, diag);
        }

        // Collect paired finite warmup positions (and matching stored gradients when available).
        let mut draws: Vec<&[f64]> = Vec::new();
        let mut stored_grads: Vec<&[f64]> = Vec::new();
        let has_matching_grads = warmup_grads.len() == warmup_positions.len();
        for (idx, pos) in warmup_positions.iter().enumerate() {
            if pos.len() != d || !pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            if has_matching_grads {
                let g = &warmup_grads[idx];
                if g.len() == d && g.iter().all(|v| v.is_finite()) {
                    draws.push(pos.as_slice());
                    stored_grads.push(g.as_slice());
                }
            } else {
                draws.push(pos.as_slice());
            }
        }
        if draws.len() < 4 {
            reject(
                &mut diag,
                &probes,
                format!("fewer than 4 finite warmup positions ({})", draws.len()),
            );
            return (None, diag);
        }

        let metered = |x: &[f64]| -> Option<(f64, Vec<f64>)> {
            probes.fetch_add(1, Ordering::Relaxed);
            let (lp, g) = eval(x)?;
            if !lp.is_finite() || g.len() != d || !g.iter().all(|v| v.is_finite()) {
                return None;
            }
            Some((lp, g))
        };

        // Coordinate scales for scale-invariant finite-difference Hessians.
        let coord_scales = coord_fd_scales(&draws, d);

        // ---- Stage 0: Select well-separated anchor draws spanning the pooled chain history.
        let n_anchors = draws.len().min(8);
        let anchor_indices: Vec<usize> = (0..n_anchors)
            .map(|i| {
                if n_anchors == 1 {
                    0
                } else {
                    i * (draws.len() - 1) / (n_anchors - 1)
                }
            })
            .collect();

        // Candidate pairs crossing early/late and distinct chains.
        let pair_specs: [(usize, usize); 4] = [
            (0, n_anchors / 2),
            (1.min(n_anchors - 1), (n_anchors / 2 + 1).min(n_anchors - 1)),
            (0, n_anchors - 1),
            (n_anchors / 4, (3 * n_anchors / 4).min(n_anchors - 1)),
        ];

        // Precompute anchor pairs `(z_a, g_a, v)` combining cross-chain anchor differences with
        // affine-covariant empirical-covariance directions `v ~ N(0, Sigma_z)`.
        let mut base_pairs: Vec<(&[f64], Vec<f64>, Vec<f64>)> = Vec::new();
        for &(ia, ib) in pair_specs.iter().take(cfg.max_pairs) {
            if ia == ib {
                continue;
            }
            let za = draws[anchor_indices[ia]];
            let zb = draws[anchor_indices[ib]];
            let v: Vec<f64> = (0..d).map(|j| zb[j] - za[j]).collect();
            let v_norm = l2_norm(&v);
            if !v_norm.is_finite() || v_norm < 1e-12 {
                continue;
            }
            let g_anchor: Vec<f64> = if stored_grads.len() == draws.len() {
                stored_grads[anchor_indices[ia]].to_vec()
            } else {
                let Some((_, g)) = metered(za) else {
                    continue;
                };
                g
            };
            base_pairs.push((za, g_anchor, v));
        }

        // Empirical warmup mean and centered draw matrix `X_c` (`N_s x d`) for affine-covariant
        // covariance deflation `v_perp = v - Sigma_z A_s^T (A_s Sigma_z A_s^T)^{-1} (A_s v)`.
        let n_cov = draws.len().min(256);
        let mut z_mean = vec![0.0_f64; d];
        for i in 0..n_cov {
            let z = draws[i * draws.len() / n_cov];
            for j in 0..d {
                z_mean[j] += z[j];
            }
        }
        for m in &mut z_mean {
            *m /= n_cov as f64;
        }
        let mut x_centered = vec![0.0_f64; n_cov * d];
        for i in 0..n_cov {
            let z = draws[i * draws.len() / n_cov];
            let row = &mut x_centered[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = z[j] - z_mean[j];
            }
        }
        // Add 2 affine-covariant empirical-covariance directions `v ~ N(0, Sigma_z)` so chain
        // periodicity can never hide an independent driver.
        let inv_sqrt_ncov = 1.0 / (n_cov as f64).sqrt();
        for extra_idx in 0..2_usize {
            let anchor_i = anchor_indices[(extra_idx * 2 + 1).min(n_anchors - 1)];
            let za = draws[anchor_i];
            let g_anchor: Vec<f64> = if stored_grads.len() == draws.len() {
                stored_grads[anchor_i].to_vec()
            } else {
                let Some((_, g)) = metered(za) else {
                    continue;
                };
                g
            };
            let mut rng_dir =
                Substream::new(cfg.seed, PhaseDomain::Pilot, 0xD1A2_0001, extra_idx as u64);
            let mut v = vec![0.0_f64; d];
            for i in 0..n_cov {
                let w = rng_dir.normal_f64() * inv_sqrt_ncov;
                simd::axpy(&mut v, w, &x_centered[i * d..(i + 1) * d]);
            }
            if l2_norm(&v) > 1e-12 {
                base_pairs.push((za, g_anchor, v));
            }
        }

        let z0 = draws[anchor_indices[n_anchors / 2]];
        let z1 = draws[anchor_indices[0]];
        let has_z1 = z1 != z0;
        let neck_anchors: Vec<&[f64]> = anchor_indices.iter().map(|&idx| draws[idx]).collect();
        let neck_anchor_grads: Vec<Option<&[f64]>> = anchor_indices
            .iter()
            .map(|&idx| (stored_grads.len() == draws.len()).then(|| stored_grads[idx]))
            .collect();

        // Lazily computed affine-invariant reference metric `(mb, r_mat, mb_inv, g_z0_norm)` shared
        // between fast 1-driver likelihood screening and Stage 3 (zero duplicate reference Hessians).
        let mut ref_metric: Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> = None;
        let init_ref_metric = |slot: &mut Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>,
                               diag_ref: &mut NeckPencilDiagnostics|
         -> Option<()> {
            if slot.is_some() {
                return Some(());
            }
            let Some(h_z0) = finite_diff_hessian(z0, &coord_scales, &metered) else {
                reject(
                    diag_ref,
                    &probes,
                    "failed to compute reference Hessian at z0".to_owned(),
                );
                return None;
            };
            let mb = if has_z1 {
                if let Some(h_z1) = finite_diff_hessian(z1, &coord_scales, &metered) {
                    average_abs_hessian(&h_z0, &h_z1, d)
                } else {
                    abs_hessian(&h_z0, d)
                }
            } else {
                abs_hessian(&h_z0, d)
            };
            let Some((r_mat, mb_inv)) = metric_sqrt_inv(&mb, d) else {
                reject(
                    diag_ref,
                    &probes,
                    "reference metric eigendecomposition failed".to_owned(),
                );
                return None;
            };
            let Some((_, g_z0)) = metered(z0) else {
                reject(
                    diag_ref,
                    &probes,
                    "reference gradient at z0 failed".to_owned(),
                );
                return None;
            };
            let g_z0_norm = l2_norm(&g_z0).max(1.0);
            *slot = Some((mb, r_mat, mb_inv, g_z0_norm));
            Some(())
        };

        // ---- Stage 1 & 2: Deflated exponential-growth pre-screen + neck pencil H_1^{-1} H_2.
        // In each round we project candidate directions into `ker(A_discovered)` using the
        // affine-covariant empirical covariance metric `Sigma_z`:
        //   v_perp = v - Sigma_z A_s^T (A_s Sigma_z A_s^T)^{-1} (A_s v)
        // which satisfies `A_s v_perp = 0` identically, stays inside the posterior span, and is
        // 100% invariant under any invertible affine reparameterization `A`.
        let mut drivers: Vec<RecoveredDriver> = Vec::new();
        let mut fast_checks: Vec<Option<CachedSingleDriverCheck>> = Vec::new();
        let mut any_fast_admitted = false;
        let mut rng_fast = Substream::new(cfg.seed, PhaseDomain::Pilot, 0xC4EC_5000, 0);
        let mut rays_evaluated = 0_usize;

        while rays_evaluated < cfg.max_rays && drivers.len() < cfg.max_drivers {
            let mut ray_jobs: Vec<(&[f64], &[f64], Vec<f64>, f64)> =
                Vec::with_capacity(base_pairs.len() * 2);
            for (za, g_anchor, v_raw) in &base_pairs {
                let v = if drivers.is_empty() {
                    v_raw.clone()
                } else {
                    project_cov_orthogonal_to_drivers(v_raw, &drivers, &x_centered, n_cov, d)
                };
                let vn = l2_norm(&v);
                if !vn.is_finite() || vn < 1e-10 * l2_norm(v_raw).max(1e-12) {
                    continue;
                }
                ray_jobs.push((za, g_anchor.as_slice(), v.clone(), 1.0_f64));
                ray_jobs.push((za, g_anchor.as_slice(), v, -1.0_f64));
            }
            let mut candidate_rays: Vec<NeckRay> = par_map(ray_jobs.len(), |idx| {
                let (za, g_anchor, ref v, sign) = ray_jobs[idx];
                find_neck_ray(za, g_anchor, v, sign, cfg, &metered)
            })
            .into_iter()
            .flatten()
            .collect();

            if candidate_rays.is_empty() {
                break;
            }
            candidate_rays.sort_by(|a, b| a.sweet_score.total_cmp(&b.sweet_score));

            let prev_n = drivers.len();
            // Try the best ray in this deflated subspace (and if it fails to yield a driver, try
            // the second-best ray before giving up on this round).
            let mut tried_in_round = 0_usize;
            for ray in candidate_rays.iter().take(2) {
                if rays_evaluated >= cfg.max_rays || drivers.len() >= cfg.max_drivers {
                    break;
                }
                let ray_idx = rays_evaluated;
                rays_evaluated += 1;
                tried_in_round += 1;

                let x1 = &ray.x1;
                let dx: Vec<f64> = ray.v.iter().map(|&vi| ray.delta * vi).collect();
                let x2: Vec<f64> = (0..d).map(|j| x1[j] + dx[j]).collect();
                let Some((_, g1)) = metered(x1) else {
                    continue;
                };
                let Some(h1) = finite_diff_hessian(x1, &coord_scales, &metered) else {
                    continue;
                };
                let Some(h2) = finite_diff_hessian(&x2, &coord_scales, &metered) else {
                    continue;
                };

                let clusters = pencil_clusters(&h1, &h2, d, cfg);
                let mut rng =
                    Substream::new(cfg.seed, PhaseDomain::Pilot, 0xA2B3_C4D5, ray_idx as u64);

                for cluster in clusters.into_iter().take(4) {
                    if drivers.len() >= cfg.max_drivers {
                        break;
                    }
                    let Some(cand) = recover_driver_from_cluster(
                        x1, &g1, &h1, &dx, &cluster, &drivers, &mut rng, &metered,
                    ) else {
                        continue;
                    };
                    merge_or_add_driver(&mut drivers, cand, cfg.max_drivers);
                }

                if drivers.len() > prev_n {
                    break;
                }
            }

            // If a full deflated round found no new driver, all discoverable drivers are found.
            if drivers.len() == prev_n || tried_in_round == 0 {
                break;
            }

            // Fast 1-driver per-driver screening (aligning with the Lean-proved `kappa / n < 0.5`
            // gate): screen newly discovered drivers once and cache orthogonal 1-driver results
            // for Stage 3 so Stage 3 never duplicates isolation work. Never abort discovery early on
            // rejected likelihood blocks — a mixed target with >= 2 likelihood blocks and 1 prior
            // block must exhaust discovery so the prior funnel is still found and admitted.
            if !any_fast_admitted {
                fast_checks.resize_with(drivers.len(), || None);
                if init_ref_metric(&mut ref_metric, &mut diag).is_none() {
                    return (None, diag);
                }
                let (_mb_ref, r_mat_ref, mb_inv_ref, g_z0_norm) = ref_metric.as_ref().unwrap();
                for i in prev_n..drivers.len() {
                    let drv_a = &drivers[i].a;
                    let Some(single_vs) = isolated_dual_directions(drv_a, mb_inv_ref, 1, d) else {
                        continue;
                    };
                    let v_single = single_vs[0].clone();
                    let outcome = screen_single_driver_block(
                        z0,
                        has_z1.then_some(z1),
                        *g_z0_norm,
                        drv_a,
                        &v_single,
                        r_mat_ref,
                        mb_inv_ref,
                        &coord_scales,
                        &neck_anchors,
                        &neck_anchor_grads,
                        d,
                        cfg,
                        &mut rng_fast,
                        &metered,
                    );
                    if matches!(outcome, SingleDriverScreenOutcome::Admitted { .. }) {
                        any_fast_admitted = true;
                    }
                    fast_checks[i] = Some(CachedSingleDriverCheck {
                        a: drv_a.clone(),
                        v_single,
                        outcome,
                    });
                    if any_fast_admitted {
                        break;
                    }
                }
            }
        }

        if drivers.is_empty() {
            let reason = if rays_evaluated == 0 {
                "no exponential neck growth along warmup differences"
            } else {
                "neck pencil found no verified repeated-eigenvalue driver"
            };
            reject(&mut diag, &probes, reason.to_owned());
            return (None, diag);
        }

        let k_drivers = drivers.len();
        diag.n_drivers = k_drivers;

        // ---- Stage 3: Isolated deep-neck child quadratic forms, ranks, and centers.
        // Reuse the lazily computed affine-invariant reference metric `M_b` from `(z0, z1)`.
        if init_ref_metric(&mut ref_metric, &mut diag).is_none() {
            return (None, diag);
        }
        let (mb, r_mat, mb_inv, g_z0_norm) = ref_metric.take().unwrap();

        // Stack driver covectors A_s (k_drivers x d).
        let mut a_rows = vec![0.0_f64; k_drivers * d];
        for (i, drv) in drivers.iter().enumerate() {
            a_rows[i * d..(i + 1) * d].copy_from_slice(&drv.a);
        }

        // Compute isolated dual directions v_i = M_b^{-1} A_s^T (A_s M_b^{-1} A_s^T)^{-1} e_i.
        let Some(dual_vs) = isolated_dual_directions(&a_rows, &mb_inv, k_drivers, d) else {
            reject(
                &mut diag,
                &probes,
                "drivers are linearly dependent".to_owned(),
            );
            return (None, diag);
        };

        // Interleave block isolation with unseen precision, prior-dominance, and one-sided
        // neck-mass verification (`kappa / n < cfg.max_neck_mass_rate` and separability guard).
        // Reuse any cached 1-driver check whose dual direction `v_single` is orthogonal to all
        // other discovered drivers (`|a_j^T v_single| < 1e-3`), checking every discovered driver
        // before rejecting so prior blocks discovered after >= 2 likelihood blocks are never lost.
        fast_checks.resize_with(k_drivers, || None);
        let mut admitted_blocks: Vec<ChildBlock> = Vec::new();
        let mut min_prior_frac = f64::INFINITY;
        let mut max_neck_mass_rate: Option<f64> = None;
        let mut candidate_neck_mass_rates: Vec<f64> = Vec::new();
        let mut any_recovered = false;
        let mut rng_chk = Substream::new(cfg.seed, PhaseDomain::Pilot, 0xC4EC_5001, 0);

        for (i, drv) in drivers.iter().enumerate() {
            let cached_reusable = fast_checks[i].as_ref().is_some_and(|c| {
                l2_diff(&c.a, &drv.a) <= 1e-6 * l2_norm(&drv.a).max(1.0)
                    && drivers
                        .iter()
                        .enumerate()
                        .all(|(j, other)| j == i || simd::dot(&other.a, &c.v_single).abs() < 1e-3)
            });
            if cached_reusable && let Some(cached) = fast_checks[i].take() {
                match cached.outcome {
                    SingleDriverScreenOutcome::Admitted {
                        block,
                        prior_frac,
                        kappa_rate,
                    } => {
                        any_recovered = true;
                        candidate_neck_mass_rates.push(kappa_rate);
                        min_prior_frac = min_prior_frac.min(prior_frac);
                        max_neck_mass_rate = Some(
                            max_neck_mass_rate.map_or(kappa_rate, |prev| prev.max(kappa_rate)),
                        );
                        admitted_blocks.push(block);
                        continue;
                    }
                    SingleDriverScreenOutcome::LikelihoodRejected { kappa_rate } => {
                        any_recovered = true;
                        if let Some(rate) = kappa_rate {
                            candidate_neck_mass_rates.push(rate);
                        }
                        continue;
                    }
                    SingleDriverScreenOutcome::Inconclusive { kappa_rate } => {
                        if k_drivers == 1 {
                            if let Some(rate) = kappa_rate {
                                candidate_neck_mass_rates.push(rate);
                            }
                            continue;
                        }
                    }
                }
            }

            let Ok(block) = recover_isolated_block(
                z0,
                g_z0_norm,
                &drv.a,
                &dual_vs[i],
                &r_mat,
                &coord_scales,
                k_drivers,
                d,
                cfg,
                &metered,
            ) else {
                continue;
            };
            any_recovered = true;

            if let Ok(prior_frac) = verify_block_unseen_and_prior_frac(
                z0,
                has_z1.then_some(z1),
                &r_mat,
                &mb_inv,
                &block,
                d,
                &mut rng_chk,
                &metered,
            ) && prior_frac >= cfg.min_prior_frac
            {
                let Ok((kappa_rate, sep_err)) = compute_neck_mass_rate(
                    &neck_anchors,
                    &neck_anchor_grads,
                    &a_rows,
                    &mb_inv,
                    &block,
                    i,
                    k_drivers,
                    d,
                    &metered,
                ) else {
                    continue;
                };
                candidate_neck_mass_rates.push(kappa_rate);
                if kappa_rate < cfg.max_neck_mass_rate && sep_err < cfg.max_neck_mass_sep {
                    min_prior_frac = min_prior_frac.min(prior_frac);
                    max_neck_mass_rate =
                        Some(max_neck_mass_rate.map_or(kappa_rate, |prev| prev.max(kappa_rate)));
                    admitted_blocks.push(block);
                }
            }
        }

        diag.candidate_neck_mass_rates = candidate_neck_mass_rates;

        if !any_recovered {
            reject(
                &mut diag,
                &probes,
                "isolated deep-neck block recovery failed for all candidate drivers".to_owned(),
            );
            return (None, diag);
        }

        if admitted_blocks.is_empty() {
            reject(
                &mut diag,
                &probes,
                "no recovered child block passed unseen precision, prior-dominance & neck-mass check"
                    .to_owned(),
            );
            return (None, diag);
        }

        diag.min_prior_frac_observed = min_prior_frac;
        diag.max_neck_mass_rate_observed = max_neck_mass_rate;

        // Sort blocks by descending child rank for canonical ordering.
        admitted_blocks.sort_by_key(|a| std::cmp::Reverse(a.rank));
        let n_drivers = admitted_blocks.len();
        let child_ranks: Vec<usize> = admitted_blocks.iter().map(|b| b.rank).collect();
        let n_children: usize = child_ranks.iter().sum();
        let n_q = n_children + n_drivers;
        if n_children == 0 || n_q > d {
            reject(
                &mut diag,
                &probes,
                format!("invalid block ranks {child_ranks:?} for dim {d}"),
            );
            return (None, diag);
        }
        diag.n_drivers = n_drivers;
        diag.child_ranks.clone_from(&child_ranks);
        let r_comp = d - n_q;
        diag.complement_dim = r_comp;

        // Build Q_raw (n_q x d) and d_q (n_q), absorbing warmup median log-scale l_{0,k} into
        // each child block so typical-set shifted driver coordinates t_k = a_k^T z - l_{0,k} are
        // centered around 0 (inside the exact identity core of the C^2 flat-top saturation!).
        let mut q_raw = vec![0.0_f64; n_q * d];
        let mut d_q = vec![0.0_f64; n_q];
        let mut l0_vec = Vec::with_capacity(n_drivers);
        let mut row_cursor = 0_usize;

        for block in &admitted_blocks {
            let mut l_vals: Vec<f64> = draws.iter().map(|z| simd::dot(&block.a, z)).collect();
            let l0 = stats::median(&mut l_vals).unwrap_or(0.0);
            l0_vec.push(l0);
            let scale = (-l0).exp();
            for j in 0..block.rank {
                let dst = &mut q_raw[(row_cursor + j) * d..(row_cursor + j + 1) * d];
                let src = &block.c_mat[j * d..(j + 1) * d];
                for c in 0..d {
                    dst[c] = src[c] * scale;
                }
                d_q[row_cursor + j] = block.d_vec[j] * scale;
            }
            row_cursor += block.rank;
        }
        for (i, block) in admitted_blocks.iter().enumerate() {
            q_raw[(n_children + i) * d..(n_children + i + 1) * d].copy_from_slice(&block.a);
            d_q[n_children + i] = l0_vec[i];
        }

        // Verify Q_raw has full row rank (no overlapping child blocks across drivers).
        if !check_full_row_rank(&q_raw, n_q, d) {
            reject(
                &mut diag,
                &probes,
                "recovered child blocks + drivers are rank-deficient".to_owned(),
            );
            return (None, diag);
        }

        // ---- Stage 4: Complement shear recovery via mode-wise James-Stein score LS (0 evals!).
        // Collect training (z, g) pairs from stored warmup gradients (no extra target calls).
        let (k0_mat, shear_applied, sd_before, sd_after) = if r_comp == 0 {
            (Vec::new(), false, Vec::new(), Vec::new())
        } else {
            let Some(db_cols) = nullspace_basis(&q_raw, n_q, d) else {
                reject(
                    &mut diag,
                    &probes,
                    "SVD nullspace basis for Q_raw failed".to_owned(),
                );
                return (None, diag);
            };
            let fit_res = if stored_grads.len() == draws.len() && draws.len() >= r_comp + 8 {
                fit_complement_shear(
                    &q_raw,
                    &d_q,
                    &child_ranks,
                    &db_cols,
                    &draws,
                    &stored_grads,
                    d,
                    NECK_MAX_LOG_SCALE,
                )
            } else {
                None
            };
            if let Some((k0, applied, sb, sa)) = fit_res {
                (k0, applied, sb, sa)
            } else {
                // Fallback to orthonormal Euclidean complement D_b^T.
                (
                    transpose_flat(&db_cols, d, r_comp),
                    false,
                    Vec::new(),
                    Vec::new(),
                )
            }
        };

        diag.complement_shear_applied = shear_applied;
        diag.driver_score_sd_before = sd_before;
        diag.driver_score_sd_after = sd_after;

        // Center leftover coordinates around their warmup median.
        let mut d_off = vec![0.0_f64; d];
        d_off[..n_q].copy_from_slice(&d_q);
        for i in 0..r_comp {
            let row = &k0_mat[i * d..(i + 1) * d];
            let mut vals: Vec<f64> = draws.iter().map(|z| simd::dot(row, z)).collect();
            d_off[n_q + i] = stats::median(&mut vals).unwrap_or(0.0);
        }

        // Assemble F = [Q_raw; K_0], then fix the orthogonal gauge inside every child block C_k
        // and complement block K_0 using the affine-invariant reference Hessian M_b (0 extra evals!).
        // Rotating C_k <- Q_k^T C_k preserves ||q_k||^2, |det F|, and the N(0, I) prior identically
        // while diagonalizing within-block data curvature before Stage-2 sampling even begins.
        let mut f_mat = vec![0.0_f64; d * d];
        f_mat[..n_q * d].copy_from_slice(&q_raw);
        if r_comp > 0 {
            f_mat[n_q * d..].copy_from_slice(&k0_mat);
        }

        let Some(init_transport) = Self::from_parts(
            d,
            child_ranks.clone(),
            f_mat.clone(),
            d_off.clone(),
            NECK_MAX_LOG_SCALE,
            diag.clone(),
        ) else {
            reject(
                &mut diag,
                &probes,
                "assembled transform matrix F is singular".to_owned(),
            );
            return (None, diag);
        };

        let init_inv_mass = align_blocks_with_metric(
            &mut f_mat,
            &mut d_off,
            &init_transport.b_mat,
            &child_ranks,
            &mb,
            d,
        );

        let Some(mut transport) = Self::from_parts(
            d,
            child_ranks,
            f_mat,
            d_off,
            NECK_MAX_LOG_SCALE,
            diag.clone(),
        ) else {
            reject(
                &mut diag,
                &probes,
                "block-aligned transform matrix F is singular".to_owned(),
            );
            return (None, diag);
        };
        transport.initial_inv_mass_diag = init_inv_mass;

        // ---- Stage 5: Strict floating-point round-trip invertibility + FD VJP pullback check.
        let mut rng_num = Substream::new(cfg.seed, PhaseDomain::Pilot, 0xF10A_7002, 0);
        let (rt_err, vjp_err) = verify_numerical_invariants(&transport, &mut rng_num);
        diag.max_roundtrip_err = rt_err;
        diag.max_vjp_err = vjp_err;
        if !rt_err.is_finite() || rt_err > cfg.max_roundtrip_rel_err {
            reject(
                &mut diag,
                &probes,
                format!("round-trip invertibility check failed (rel_err={rt_err:.3e})"),
            );
            return (None, diag);
        }
        if !vjp_err.is_finite() || vjp_err > cfg.max_vjp_rel_err {
            reject(
                &mut diag,
                &probes,
                format!("finite-difference VJP pullback check failed (rel_err={vjp_err:.3e})"),
            );
            return (None, diag);
        }

        // Verify transformed typical-set child norms are well-scaled (neither exploded nor collapsed).
        let mut child_norm_ok = true;
        for (k, &nk) in transport.child_ranks.iter().enumerate() {
            let offset: usize = transport.child_ranks[..k].iter().sum();
            let mut rms_vals: Vec<f64> = Vec::with_capacity(draws.len());
            let mut u_buf = vec![0.0_f64; d];
            for z in &draws {
                transport.inverse_into(z, &mut u_buf);
                let sq: f64 = u_buf[offset..offset + nk].iter().map(|v| v * v).sum();
                rms_vals.push((sq / nk as f64).sqrt());
            }
            let med_rms = stats::median(&mut rms_vals).unwrap_or(0.0);
            if !med_rms.is_finite() || !(0.05..=20.0).contains(&med_rms) {
                child_norm_ok = false;
                break;
            }
        }
        if !child_norm_ok {
            reject(
                &mut diag,
                &probes,
                "transformed child RMS outside sanity range [0.05, 20.0]".to_owned(),
            );
            return (None, diag);
        }

        // Joint multi-driver independence check (when K >= 2): step simultaneously into all K
        // necks along `z_all = z0 + sum_i s_i v_i` and probe each block along exact `D_k u`
        // (satisfying `C_j D_k = 0` and `a_i^T D_k = 0` to machine precision). Independent single-
        // exponential drivers give `obs_curv / pred_curv ≈ 1.0` on every block; coupled sum-of-
        // exponentials / LKJ-correlated drivers (e.g. `1/(1 - tanh(eta)^2)`) violate `>= 2.0` on
        // at least one block and reject cleanly.
        if n_drivers >= 2
            && !verify_joint_neck_independence(
                &transport,
                &admitted_blocks,
                z0,
                cfg,
                &mut rng_num,
                &metered,
            )
        {
            reject(
                &mut diag,
                &probes,
                "joint multi-driver neck independence check failed (coupled or non-single-exp prior)"
                    .to_owned(),
            );
            return (None, diag);
        }

        diag.active = true;
        diag.probes_used = probes.load(Ordering::Relaxed);
        transport.diagnostics = diag.clone();
        (Some(transport), diag)
    }

    /// Construct from verified `(F, d_off)` parts, computing `B = F^{-1}`, `B^T`, `z_off`, and
    /// `ln|det B|`. Returns `None` if `F` is singular or non-finite.
    pub(crate) fn from_parts(
        dim: usize,
        child_ranks: Vec<usize>,
        f_mat: Vec<f64>,
        d_off: Vec<f64>,
        bound_log_scale: f64,
        diagnostics: NeckPencilDiagnostics,
    ) -> Option<Self> {
        let n_children: usize = child_ranks.iter().sum();
        let n_drivers = child_ranks.len();
        if dim == 0
            || n_children == 0
            || n_children + n_drivers > dim
            || f_mat.len() != dim * dim
            || d_off.len() != dim
            || !f_mat.iter().all(|v| v.is_finite())
            || !d_off.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let (b_mat, log_abs_det_f) = lu_inverse_and_logdet(&f_mat, dim)?;
        if !log_abs_det_f.is_finite() || !b_mat.iter().all(|v| v.is_finite()) {
            return None;
        }
        let b_mat_t = transpose_flat(&b_mat, dim, dim);
        let z_off = linalg::matvec(&b_mat, dim, dim, &d_off);
        if !z_off.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self {
            dim,
            child_ranks,
            n_children,
            f_mat,
            b_mat,
            b_mat_t,
            d_off,
            z_off,
            log_abs_det_b: -log_abs_det_f,
            bound_log_scale,
            initial_inv_mass_diag: vec![1.0_f64; dim],
            diagnostics,
        })
    }

    /// Refit ONLY the leftover complement shear `K_0` from well-mixed target-space `(positions, grads)`
    /// (zero extra target evaluations!), preserving the exact child & driver rows `Q_raw`.
    ///
    /// Returns `Some(refined)` iff the leftover dimension `r > 0`, the new complement strictly
    /// reduces the mean squared driver score on `positions_x`, and all numerical invariants pass.
    #[must_use]
    pub fn refine_complement(
        &self,
        positions_x: &[Vec<f64>],
        grads_x: &[Vec<f64>],
    ) -> Option<Self> {
        let d = self.dim;
        let n_q = self.n_children + self.child_ranks.len();
        let r_comp = d - n_q;
        if r_comp == 0 || positions_x.len() != grads_x.len() {
            return None;
        }
        let mut draws: Vec<&[f64]> = Vec::new();
        let mut grads: Vec<&[f64]> = Vec::new();
        for (x, g) in positions_x.iter().zip(grads_x) {
            if x.len() == d
                && g.len() == d
                && x.iter().all(|v| v.is_finite())
                && g.iter().all(|v| v.is_finite())
            {
                draws.push(x.as_slice());
                grads.push(g.as_slice());
            }
        }
        if draws.len() < r_comp + 16 {
            return None;
        }

        let q_raw = &self.f_mat[..n_q * d];
        let d_q = &self.d_off[..n_q];
        let db_cols = nullspace_basis(q_raw, n_q, d)?;

        // Measure current driver score energy on these draws.
        let cur_energy = driver_score_energy(
            &self.b_mat,
            q_raw,
            d_q,
            &self.child_ranks,
            &draws,
            &grads,
            d,
        );

        let (k0_mat, applied, sb, sa) = fit_complement_shear(
            q_raw,
            d_q,
            &self.child_ranks,
            &db_cols,
            &draws,
            &grads,
            d,
            self.bound_log_scale,
        )?;
        if !applied {
            return None;
        }

        let mut f_new = vec![0.0_f64; d * d];
        f_new[..n_q * d].copy_from_slice(q_raw);
        f_new[n_q * d..].copy_from_slice(&k0_mat);

        let mut d_new = self.d_off.clone();
        for i in 0..r_comp {
            let row = &k0_mat[i * d..(i + 1) * d];
            let mut vals: Vec<f64> = draws.iter().map(|z| simd::dot(row, z)).collect();
            d_new[n_q + i] = stats::median(&mut vals).unwrap_or(0.0);
        }

        let mut new_diag = self.diagnostics.clone();
        new_diag.complement_shear_applied = true;
        new_diag.driver_score_sd_before = sb;
        new_diag.driver_score_sd_after = sa;

        let candidate = Self::from_parts(
            d,
            self.child_ranks.clone(),
            f_new,
            d_new,
            self.bound_log_scale,
            new_diag,
        )?;

        let new_energy = driver_score_energy(
            &candidate.b_mat,
            q_raw,
            d_q,
            &self.child_ranks,
            &draws,
            &grads,
            d,
        );
        // Require a clear improvement (>= 5% reduction in driver-score energy).
        if !(new_energy.is_finite() && cur_energy.is_finite() && new_energy < 0.95 * cur_energy) {
            return None;
        }

        let mut rng_num = Substream::new(0x5245_4649_4E45, PhaseDomain::Pilot, 0xF10A_7003, 0);
        let (rt_err, vjp_err) = verify_numerical_invariants(&candidate, &mut rng_num);
        if !(rt_err.is_finite() && rt_err <= 1e-7 && vjp_err.is_finite() && vjp_err <= 1e-5) {
            return None;
        }

        Some(candidate)
    }

    /// Invert `pullback_grad_into` to recover target-space gradient `grad_x` from `(u, grad_u)`
    /// with zero target evaluations.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn invert_pullback_grad(&self, u: &[f64], grad_u: &[f64]) -> Vec<f64> {
        let d = self.dim;
        let mut gp = grad_u.to_vec();
        let mut cursor = 0_usize;
        for (k, &nk) in self.child_ranks.iter().enumerate() {
            let tk = u[self.n_children + k];
            let (sk, dsk) = smooth_log_scale(tk, self.bound_log_scale);
            let inv_ek = (-sk).exp();
            let mut dot_kq = 0.0_f64;
            for j in cursor..cursor + nk {
                dot_kq += grad_u[j] * u[j];
                gp[j] = inv_ek * grad_u[j];
            }
            gp[self.n_children + k] = grad_u[self.n_children + k] - dsk * (dot_kq + nk as f64);
            cursor += nk;
        }
        // grad_p = B^T grad_x => grad_x = F^T grad_p.
        linalg::matvec_t(&self.f_mat, d, d, &gp)
    }

    /// Refit the leftover complement shear `K_0` (when `r > 0`) AND apply within-block orthogonal
    /// empirical Fisher alignment `C_k <- Q_k^T C_k`, `K_0 <- Q_b^T K_0` directly from well-mixed
    /// transported-space Stage-2 histories `(positions_u, grads_u)` with zero target evaluations.
    ///
    /// Returns `Some((refined, remapped_pos_u, remapped_grad_u))` so the caller can immediately
    /// fit Stage 3's mass matrix on the freshly aligned Stage-2 histories instead of discarding them.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn refine_from_transport_histories(
        &self,
        positions_u: &[Vec<f64>],
        grads_u: &[Vec<f64>],
    ) -> Option<(Self, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let d = self.dim;
        let n_q = self.n_children + self.child_ranks.len();
        let r_comp = d - n_q;
        if positions_u.len() != grads_u.len() || positions_u.len() < 48 {
            return None;
        }
        let mut valid_u: Vec<Vec<f64>> = Vec::with_capacity(positions_u.len());
        let mut valid_gu: Vec<Vec<f64>> = Vec::with_capacity(positions_u.len());
        let mut positions_x: Vec<Vec<f64>> = Vec::with_capacity(positions_u.len());
        let mut grads_x: Vec<Vec<f64>> = Vec::with_capacity(positions_u.len());
        for (u, gu) in positions_u.iter().zip(grads_u) {
            if u.len() != d
                || gu.len() != d
                || !u.iter().all(|v| v.is_finite())
                || !gu.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let (x, _) = self.forward(u);
            let gx = self.invert_pullback_grad(u, gu);
            if x.iter().all(|v| v.is_finite()) && gx.iter().all(|v| v.is_finite()) {
                valid_u.push(u.clone());
                valid_gu.push(gu.clone());
                positions_x.push(x);
                grads_x.push(gx);
            }
        }
        if positions_x.len() < 48 {
            return None;
        }

        // Step 1: Refine complement shear K_0 if r_comp > 0 and it reduces driver-score energy.
        let (mid_transport, shear_improved) = if r_comp > 0 && positions_x.len() >= r_comp + 16 {
            if let Some(sheared) = self.refine_complement(&positions_x, &grads_x) {
                (sheared, true)
            } else {
                (self.clone(), false)
            }
        } else {
            (self.clone(), false)
        };

        // Step 2: Obtain (u_mid, g_mid) under `mid_transport` (0 target evals).
        let (u_mid, g_mid) = if shear_improved {
            remap_histories_to_transport(&mid_transport, &positions_x, &grads_x)?
        } else {
            (valid_u, valid_gu)
        };

        // Step 3: Within-block orthogonal empirical Fisher alignment (Q_k^T C_k, Q_b^T K_0).
        // Preserves ||q_k||^2, |det F|, and the exact N(0, I) prior identically while collapsing
        // within-block data correlations (Hadamard total-correlation reduction).
        let log_diag_before = block_fisher_log_diag_sum(&g_mid, &self.child_ranks, n_q, d);
        let mut f_aligned = mid_transport.f_mat.clone();
        let mut d_aligned = mid_transport.d_off.clone();
        align_blocks_with_empirical_fisher(
            &mut f_aligned,
            &mut d_aligned,
            &g_mid,
            &self.child_ranks,
            n_q,
            d,
        );

        let mut cand_diag = mid_transport.diagnostics.clone();
        let candidate_opt = Self::from_parts(
            d,
            self.child_ranks.clone(),
            f_aligned,
            d_aligned,
            self.bound_log_scale,
            cand_diag.clone(),
        );
        if let Some(mut candidate) = candidate_opt {
            let mut rng_num = Substream::new(0x5245_4649_4E45, PhaseDomain::Pilot, 0xF10A_7004, 0);
            let (rt_err, vjp_err) = verify_numerical_invariants(&candidate, &mut rng_num);
            if rt_err.is_finite()
                && rt_err <= 1e-7
                && vjp_err.is_finite()
                && vjp_err <= 1e-5
                && let Some((u_new, g_new)) =
                    remap_histories_to_transport(&candidate, &positions_x, &grads_x)
            {
                let log_diag_after = block_fisher_log_diag_sum(&g_new, &self.child_ranks, n_q, d);
                let corr_nats_removed = log_diag_before - log_diag_after;
                if corr_nats_removed.is_finite()
                    && (corr_nats_removed > 0.5 || (shear_improved && corr_nats_removed >= -0.05))
                {
                    cand_diag.max_roundtrip_err = rt_err;
                    cand_diag.max_vjp_err = vjp_err;
                    candidate.diagnostics = cand_diag;
                    return Some((candidate, u_new, g_new));
                }
            }
        }

        // Fall back to shear-only update if complement shear improved even without alignment gain.
        if shear_improved {
            Some((mid_transport, u_mid, g_mid))
        } else {
            None
        }
    }

    /// Affine-invariant initial inverse-mass diagonal in `u`-space from the Stage-1 reference
    /// Hessian `M_b` after block-orthogonal alignment.
    #[must_use]
    pub fn initial_inv_mass_diag(&self) -> &[f64] {
        &self.initial_inv_mass_diag
    }

    /// Target dimension `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Total number of rescaled children `sum_k n_k`.
    #[must_use]
    pub fn n_children(&self) -> usize {
        self.n_children
    }

    /// Number of independent scale drivers `K`.
    #[must_use]
    pub fn n_drivers(&self) -> usize {
        self.child_ranks.len()
    }

    /// Child ranks `[n_1, ..., n_K]`.
    #[must_use]
    pub fn child_ranks(&self) -> &[usize] {
        &self.child_ranks
    }

    /// Diagnostics produced during discovery and gating.
    #[must_use]
    pub fn diagnostics(&self) -> &NeckPencilDiagnostics {
        &self.diagnostics
    }

    /// Forward map `x = T(u)` returning `(x, ln|det DT(u)|)`.
    #[must_use]
    pub fn forward(&self, u: &[f64]) -> (Vec<f64>, f64) {
        let mut x = vec![0.0_f64; self.dim];
        let ld = self.forward_into(u, &mut x);
        (x, ld)
    }

    /// Forward map `x = T(u)` into `x`; returns `ln|det DT(u)|`.
    #[allow(clippy::cast_precision_loss)]
    pub fn forward_into(&self, u: &[f64], x: &mut [f64]) -> f64 {
        let d = self.dim;
        let mut stack_p = [0.0_f64; 1024];
        let mut heap_p;
        let p: &mut [f64] = if d <= 1024 {
            &mut stack_p[..d]
        } else {
            heap_p = vec![0.0_f64; d];
            &mut heap_p
        };

        let mut log_det = self.log_abs_det_b;
        let mut cursor = 0_usize;
        for (k, &nk) in self.child_ranks.iter().enumerate() {
            let tk = u[self.n_children + k];
            let (sk, _) = smooth_log_scale(tk, self.bound_log_scale);
            let ek = sk.exp();
            log_det += (nk as f64) * sk;
            for j in cursor..cursor + nk {
                p[j] = ek * u[j];
            }
            cursor += nk;
        }
        p[self.n_children..d].copy_from_slice(&u[self.n_children..d]);

        simd::gemv_row_major(&self.b_mat, d, d, p, x);
        for i in 0..d {
            x[i] += self.z_off[i];
        }
        log_det
    }

    /// Exact inverse `u = T^{-1}(x)`.
    #[must_use]
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let mut u = vec![0.0_f64; self.dim];
        self.inverse_into(x, &mut u);
        u
    }

    /// Exact inverse `u = T^{-1}(x)` into `u`.
    pub fn inverse_into(&self, x: &[f64], u: &mut [f64]) {
        let d = self.dim;
        simd::gemv_row_major(&self.f_mat, d, d, x, u);
        for i in 0..d {
            u[i] -= self.d_off[i];
        }
        let mut cursor = 0_usize;
        for (k, &nk) in self.child_ranks.iter().enumerate() {
            let tk = u[self.n_children + k];
            let (sk, _) = smooth_log_scale(tk, self.bound_log_scale);
            let inv_ek = (-sk).exp();
            for j in cursor..cursor + nk {
                u[j] *= inv_ek;
            }
            cursor += nk;
        }
    }

    /// Gradient of `lp(T(u)) + ln|det DT(u)|` w.r.t. `u`, given `grad_x = grad lp(T(u))`.
    #[allow(clippy::cast_precision_loss)]
    pub fn pullback_grad_into(&self, u: &[f64], grad_x: &[f64], grad_u: &mut [f64]) {
        let d = self.dim;
        // grad_u <- B^T grad_x = grad_p
        simd::gemv_row_major(&self.b_mat_t, d, d, grad_x, grad_u);

        let mut cursor = 0_usize;
        for (k, &nk) in self.child_ranks.iter().enumerate() {
            let tk = u[self.n_children + k];
            let (sk, dsk) = smooth_log_scale(tk, self.bound_log_scale);
            let ek = sk.exp();
            let mut dot_kq = 0.0_f64;
            for j in cursor..cursor + nk {
                let gq_j = ek * grad_u[j];
                grad_u[j] = gq_j;
                dot_kq += gq_j * u[j];
            }
            grad_u[self.n_children + k] += dsk * (dot_kq + nk as f64);
            cursor += nk;
        }
    }
}

// ============================================================================
// Internal Discovery, Pencil, Block Recovery & Complement Helpers
// ============================================================================

struct NeckRay {
    x1: Vec<f64>,
    v: Vec<f64>,
    delta: f64,
    sweet_score: f64,
}

struct PencilCluster {
    log_eig: f64,
    /// Columns of the eigenspace basis (`d x c`, column-major in outer Vec).
    basis: Vec<Vec<f64>>,
}

struct RecoveredDriver {
    a: Vec<f64>,
    /// Quality metric: closer to 1.0 means cleaner second-difference scale parity.
    scale_parity_err: f64,
}

struct ChildBlock {
    a: Vec<f64>,
    v: Vec<f64>,
    s_neck: f64,
    rank: usize,
    /// `rank x d` row-major child covectors `C_k`.
    c_mat: Vec<f64>,
    /// `rank` child center offsets `d_k`.
    d_vec: Vec<f64>,
}

/// Affine-covariant projection of `v` onto `ker(A_s)` under the empirical warmup covariance
/// `Sigma_z = (1/N) X_c^T X_c`:
///   `v_perp = v - Sigma_z A_s^T (A_s Sigma_z A_s^T)^{-1} (A_s v)`.
///
/// Computed in `O(N K d)` without forming the `d x d` covariance matrix. Falls back to Euclidean
/// projection only if `A_s Sigma_z A_s^T` is singular.
#[allow(clippy::cast_precision_loss)]
fn project_cov_orthogonal_to_drivers(
    v: &[f64],
    drivers: &[RecoveredDriver],
    x_centered: &[f64],
    n_cov: usize,
    d: usize,
) -> Vec<f64> {
    let k = drivers.len();
    if k == 0 {
        return v.to_vec();
    }
    // B_i = (1/N) X_c^T (X_c a_i) = Sigma_z a_i (length d each), computed via `y_i = X_c a_i`.
    let mut b_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut rhs = vec![0.0_f64; k];
    let inv_n = 1.0 / (n_cov.max(1) as f64);
    for (i, drv) in drivers.iter().enumerate() {
        rhs[i] = simd::dot(&drv.a, v);
        let y = linalg::matvec(x_centered, n_cov, d, &drv.a);
        let mut bi = linalg::matvec_t(x_centered, n_cov, d, &y);
        for val in &mut bi {
            *val *= inv_n;
        }
        b_cols.push(bi);
    }
    // Gram_{ij} = a_i^T Sigma_z a_j = a_i^T b_j.
    let mut gram = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..k {
            gram[i * k + j] = simd::dot(&drivers[i].a, &b_cols[j]);
        }
    }
    let Some((gram_inv, _)) = lu_inverse_and_logdet(&gram, k) else {
        // Fallback: Euclidean projection if warmup draws had zero variance along a driver.
        let mut egram = vec![0.0_f64; k * k];
        for i in 0..k {
            for j in i..k {
                let g = simd::dot(&drivers[i].a, &drivers[j].a);
                egram[i * k + j] = g;
                egram[j * k + i] = g;
            }
        }
        let Some((egi, _)) = lu_inverse_and_logdet(&egram, k) else {
            return v.to_vec();
        };
        let coeffs = linalg::matvec(&egi, k, k, &rhs);
        let mut out = v.to_vec();
        for i in 0..k {
            simd::axpy(&mut out, -coeffs[i], &drivers[i].a);
        }
        return out;
    };
    let coeffs = linalg::matvec(&gram_inv, k, k, &rhs);
    let mut out = v.to_vec();
    for i in 0..k {
        simd::axpy(&mut out, -coeffs[i], &b_cols[i]);
    }
    out
}

/// Probe `z_a + sign * s * v` over geometric `s` to detect super-linear exponential growth
/// and land inside the numerical sweet spot (`growth in [target_lo, target_hi]`, `||g|| <= max`).
fn find_neck_ray(
    za: &[f64],
    g_anchor: &[f64],
    v: &[f64],
    sign: f64,
    cfg: &NeckPencilConfig,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Option<NeckRay> {
    let d = za.len();
    let step_x = |s: f64| -> Vec<f64> { (0..d).map(|j| za[j] + sign * s * v[j]).collect() };

    // Baseline linear increment at s = 1.0.
    let x_unit = step_x(1.0);
    let (_, g_unit) = eval(&x_unit)?;
    let diff_unit = l2_diff(&g_unit, g_anchor).max(1e-12);

    let target_log_mid = 0.5 * (cfg.target_growth_lo.ln() + cfg.target_growth_hi.ln());
    let mut best: Option<(f64, Vec<f64>, f64)> = None; // (s, x, sweet_score)
    let mut prev_s = 1.0_f64;
    let mut prev_ok = true;

    for &s in &[2.0_f64, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0] {
        let x = step_x(s);
        let Some((_, g)) = eval(&x) else {
            // Overshot support: bisect once between prev_s and s if we haven't found a ray yet.
            if best.is_none() && prev_ok {
                try_bisect_ray(
                    prev_s,
                    s,
                    g_anchor,
                    diff_unit,
                    target_log_mid,
                    &step_x,
                    cfg,
                    eval,
                    &mut best,
                );
            }
            break;
        };
        let gn = l2_norm(&g);
        if !gn.is_finite() || gn > cfg.max_grad_norm {
            if best.is_none() && prev_ok {
                try_bisect_ray(
                    prev_s,
                    s,
                    g_anchor,
                    diff_unit,
                    target_log_mid,
                    &step_x,
                    cfg,
                    eval,
                    &mut best,
                );
            }
            break;
        }
        let ratio = l2_diff(&g, g_anchor) / (s * diff_unit);
        if ratio >= cfg.min_growth_ratio {
            let sweet_score = (ratio.ln() - target_log_mid).abs();
            let replace = best
                .as_ref()
                .is_none_or(|(_, _, prev_score)| sweet_score < *prev_score);
            if replace {
                best = Some((s, x, sweet_score));
            }
            if ratio >= cfg.target_growth_hi {
                // Already past upper sweet-spot boundary; bisect once if previous had < min_growth.
                if prev_ok && best.as_ref().is_some_and(|(_, _, sc)| *sc > 2.0) {
                    try_bisect_ray(
                        prev_s,
                        s,
                        g_anchor,
                        diff_unit,
                        target_log_mid,
                        &step_x,
                        cfg,
                        eval,
                        &mut best,
                    );
                }
                break;
            }
        }
        prev_s = s;
        prev_ok = true;
    }

    let (s_star, x1, sweet_score) = best?;
    // Choose delta so |2 a^T (x2 - x1)| ~ 0.3 - 0.8 across arbitrary step magnitudes.
    let delta = sign * (s_star / 20.0).clamp(0.05, 0.5);
    Some(NeckRay {
        x1,
        v: v.to_vec(),
        delta,
        sweet_score,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_bisect_ray(
    mut lo: f64,
    mut hi: f64,
    g_anchor: &[f64],
    diff_unit: f64,
    target_log_mid: f64,
    step_x: &dyn Fn(f64) -> Vec<f64>,
    cfg: &NeckPencilConfig,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
    best: &mut Option<(f64, Vec<f64>, f64)>,
) {
    for _ in 0..3 {
        let mid = 0.5 * (lo + hi);
        let x = step_x(mid);
        let Some((_, g)) = eval(&x) else {
            hi = mid;
            continue;
        };
        let gn = l2_norm(&g);
        if !gn.is_finite() || gn > cfg.max_grad_norm {
            hi = mid;
            continue;
        }
        let ratio = l2_diff(&g, g_anchor) / (mid * diff_unit);
        if ratio >= cfg.min_growth_ratio {
            let score = (ratio.ln() - target_log_mid).abs();
            if best.as_ref().is_none_or(|(_, _, prev)| score < *prev) {
                *best = Some((mid, x, score));
            }
            if ratio > cfg.target_growth_hi {
                hi = mid;
            } else {
                lo = mid;
            }
        } else {
            lo = mid;
        }
    }
}

/// Symmetrized central-difference Hessian `H(x) = nabla^2 log p(x)` parallelized across columns.
fn finite_diff_hessian(
    x: &[f64],
    coord_scales: &[f64],
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Option<Vec<f64>> {
    let d = x.len();
    let cols: Option<Vec<Vec<f64>>> = par_map(d, |j| {
        let h = 2e-4 * coord_scales[j];
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[j] += h;
        xm[j] -= h;
        let (_, gp) = eval(&xp)?;
        let (_, gm) = eval(&xm)?;
        let inv_2h = 0.5 / h;
        Some((0..d).map(|i| (gp[i] - gm[i]) * inv_2h).collect())
    })
    .into_iter()
    .collect();
    let cols = cols?;
    let mut h_mat = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in i..d {
            let val = 0.5 * (cols[j][i] + cols[i][j]);
            if !val.is_finite() {
                return None;
            }
            h_mat[i * d + j] = val;
            h_mat[j * d + i] = val;
        }
    }
    Some(h_mat)
}

/// Compute the thin orthogonal factor `Q` (`m x min(m, n)`) of `a` with explicit `Par::Seq`.
fn thin_qr_q_seq(a: &Mat<f64>) -> Mat<f64> {
    let (m, n) = a.shape();
    let size = m.min(n);
    if size == 0 {
        return Mat::zeros(m, 0);
    }
    let mut qr = a.clone();
    let bs = recommended_block_size::<f64>(m, n).max(1);
    let mut q_coeff = Mat::<f64>::zeros(bs, size);
    let qr_req = qr_in_place_scratch::<f64>(m, n, bs, Par::Seq, Spec::default());
    let apply_req =
        apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(m, bs, size);
    let mut mem = MemBuffer::new(qr_req.or(apply_req));
    qr_in_place(
        qr.as_mut(),
        q_coeff.as_mut(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    let mut q = Mat::<f64>::identity(m, size);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr.as_ref().subcols(0, size),
        q_coeff.as_ref(),
        Conj::No,
        q.as_mut(),
        Par::Seq,
        MemStack::new(&mut mem),
    );
    q
}

/// Fast symmetric Cholesky-congruence path for [`pencil_clusters`] when `-H_1` is well-conditioned
/// SPD: factoring `-H_1 = L L^T` reduces `H_1^{-1} H_2 v = r v` to the exact symmetric eigenproblem
/// `(L^{-1} (-H_2) L^{-T}) u = r u` (`v = L^{-T} u`), ~5–10× faster than general nonsymmetric EVD.
#[allow(clippy::cast_precision_loss)]
fn pencil_clusters_symmetric_spd(
    h1: &[f64],
    h2: &[f64],
    d: usize,
    cfg: &NeckPencilConfig,
) -> Option<Vec<PencilCluster>> {
    let mut l_owned = faer::Mat::from_fn(d, d, |i, j| {
        if i >= j {
            -0.5 * (h1[i * d + j] + h1[j * d + i])
        } else {
            0.0
        }
    });
    let mut chol_mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        d,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        l_owned.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut chol_mem),
        Spec::default(),
    )
    .ok()?;
    let l = l_owned.as_ref();
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;
    for i in 0..d {
        let v = l[(i, i)];
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        min_d = min_d.min(v);
        max_d = max_d.max(v);
    }
    if !(max_d > 0.0 && min_d > 1e-6 * max_d) {
        return None;
    }

    // Solve `L X = -H_2`, then `L Y = X^T` so `S = 0.5 * (Y + Y^T) = L^{-1} (-H_2) L^{-T}`.
    let mut work = faer::Mat::from_fn(d, d, |i, j| -0.5 * (h2[i * d + j] + h2[j * d + i]));
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l,
        work.as_mut(),
        faer::Par::Seq,
    );
    let mut sym_t = work.transpose().to_owned();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(
        l,
        sym_t.as_mut(),
        faer::Par::Seq,
    );
    let mut s_row = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let v = 0.5 * (sym_t[(i, j)] + sym_t[(j, i)]);
            if !v.is_finite() {
                return None;
            }
            s_row[i * d + j] = v;
            s_row[j * d + i] = v;
        }
    }

    let (vals, vecs) = linalg::sym_eig(&s_row, d);
    let mut real_pos: Vec<(f64, usize)> = Vec::new();
    for (k, &re) in vals.iter().enumerate() {
        if re > 0.0 && re.is_finite() {
            let log_r = re.ln();
            if log_r.is_finite() && log_r.abs() >= cfg.min_abs_log_eig {
                real_pos.push((log_r, k));
            }
        }
    }
    real_pos.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut clusters: Vec<PencilCluster> = Vec::new();
    let mut k = 0_usize;
    while k < real_pos.len() {
        let mut q = k;
        while q + 1 < real_pos.len() {
            let tol = cfg.cluster_tol.max(1e-2 * real_pos[k].0.abs());
            if real_pos[q + 1].0 - real_pos[q].0 < tol {
                q += 1;
            } else {
                break;
            }
        }
        let size = q - k + 1;
        if size >= cfg.min_cluster_size {
            let mean_log: f64 =
                real_pos[k..=q].iter().map(|&(lr, _)| lr).sum::<f64>() / (size as f64);
            // Back-transform `V = L^{-T} U_cluster` only for qualifying repeated clusters.
            let mut v_mat = faer::Mat::<f64>::zeros(d, size);
            for (c_idx, &(_, col_idx)) in real_pos[k..=q].iter().enumerate() {
                for i in 0..d {
                    v_mat[(i, c_idx)] = vecs[i * d + col_idx];
                }
            }
            faer::linalg::triangular_solve::solve_upper_triangular_in_place(
                l.transpose(),
                v_mat.as_mut(),
                faer::Par::Seq,
            );
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(size);
            for c_idx in 0..size {
                let col: Vec<f64> = (0..d).map(|i| v_mat[(i, c_idx)]).collect();
                if !col.iter().all(|v| v.is_finite()) {
                    return None;
                }
                basis.push(col);
            }
            clusters.push(PencilCluster {
                log_eig: mean_log,
                basis,
            });
        }
        k = q + 1;
    }

    clusters.sort_by_key(|a| std::cmp::Reverse(a.basis.len()));
    Some(clusters)
}

/// Solve `H_1^{-1} H_2`, compute its real positive eigenspectrum via `faer`, and cluster repeated
/// log-eigenvalues with multiplicity `>= cfg.min_cluster_size`.
#[allow(clippy::cast_precision_loss)]
fn pencil_clusters(h1: &[f64], h2: &[f64], d: usize, cfg: &NeckPencilConfig) -> Vec<PencilCluster> {
    if d >= 16
        && let Some(clusters) = pencil_clusters_symmetric_spd(h1, h2, d, cfg)
    {
        return clusters;
    }
    let mut m1 = faer::Mat::from_fn(d, d, |i, j| h1[i * d + j]);
    let mut pencil = faer::Mat::from_fn(d, d, |i, j| h2[i * d + j]);
    let mut perm = vec![0usize; d];
    let mut perm_inv = vec![0usize; d];
    let factor_req = lu_in_place_scratch::<usize, f64>(d, d, Par::Seq, Spec::default());
    let solve_req = lu_solve_in_place_scratch::<usize, f64>(d, d, Par::Seq);
    let evd_req = evd_scratch::<f64>(
        d,
        ComputeEigenvectors::No,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    );
    let mut mem = MemBuffer::new(factor_req.or(solve_req).or(evd_req));
    let (_, row_perm) = lu_in_place(
        m1.as_mut(),
        &mut perm,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    for i in 0..d {
        let piv = m1[(i, i)];
        if !piv.is_finite() || piv == 0.0 {
            return Vec::new();
        }
    }
    lu_solve_in_place(
        m1.as_ref(),
        m1.as_ref(),
        row_perm,
        pencil.as_mut(),
        Par::Seq,
        MemStack::new(&mut mem),
    );
    let mut s_re = Diag::<f64>::zeros(d);
    let mut s_im = Diag::<f64>::zeros(d);
    let mut u_real = Mat::<f64>::zeros(d, d);
    if evd_real(
        pencil.as_ref(),
        s_re.as_mut(),
        s_im.as_mut(),
        None,
        Some(u_real.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .is_err()
    {
        return Vec::new();
    }

    // In `evd_real`, a real eigenvalue has `s_im[k] == 0.0` with eigenvector column `k`;
    // a complex conjugate pair `(k, k + 1)` has `s_im[k] != 0.0` and shares real-part column `k`.
    let mut real_pos: Vec<(f64, usize)> = Vec::new();
    let mut k_idx = 0usize;
    while k_idx < d {
        let re = s_re[k_idx];
        let im = s_im[k_idx];
        if im == 0.0 {
            if re > 0.0 && re.is_finite() {
                let log_r = re.ln();
                if log_r.is_finite() && log_r.abs() >= cfg.min_abs_log_eig {
                    real_pos.push((log_r, k_idx));
                }
            }
            k_idx += 1;
        } else {
            let mag = re.hypot(im);
            if re > 0.0 && mag.is_finite() && im.abs() <= 1e-3 * mag {
                let log_r = re.ln();
                if log_r.is_finite() && log_r.abs() >= cfg.min_abs_log_eig {
                    real_pos.push((log_r, k_idx));
                    if k_idx + 1 < d {
                        real_pos.push((log_r, k_idx));
                    }
                }
            }
            k_idx += 2;
        }
    }
    real_pos.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut clusters: Vec<PencilCluster> = Vec::new();
    let mut k = 0_usize;
    while k < real_pos.len() {
        let mut q = k;
        while q + 1 < real_pos.len() {
            let tol = cfg.cluster_tol.max(1e-2 * real_pos[k].0.abs());
            if real_pos[q + 1].0 - real_pos[q].0 < tol {
                q += 1;
            } else {
                break;
            }
        }
        let size = q - k + 1;
        if size >= cfg.min_cluster_size {
            let mean_log: f64 =
                real_pos[k..=q].iter().map(|&(lr, _)| lr).sum::<f64>() / (size as f64);
            let mut basis: Vec<Vec<f64>> = Vec::with_capacity(size);
            for &(_, col_idx) in &real_pos[k..=q] {
                let col: Vec<f64> = (0..d).map(|i| u_real[(i, col_idx)]).collect();
                basis.push(col);
            }
            clusters.push(PencilCluster {
                log_eig: mean_log,
                basis,
            });
        }
        k = q + 1;
    }

    // Largest clusters first (highest-rank child groups first).
    clusters.sort_by_key(|a| std::cmp::Reverse(a.basis.len()));
    clusters
}

/// Probe twice inside a repeated pencil eigenspace to extract exact driver covector `a_k`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn recover_driver_from_cluster(
    x1: &[f64],
    g1: &[f64],
    h1: &[f64],
    dx: &[f64],
    cluster: &PencilCluster,
    existing_drivers: &[RecoveredDriver],
    rng: &mut Substream,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Option<RecoveredDriver> {
    let d = x1.len();
    let c = cluster.basis.len();
    if c == 0 {
        return None;
    }
    // Thin QR orthonormalization of the cluster eigenvector matrix B (d x c).
    let b_mat = faer::Mat::from_fn(d, c, |i, j| cluster.basis[j][i]);
    let q_mat = thin_qr_q_seq(&b_mat);
    let q_cols: Vec<Vec<f64>> = (0..c)
        .map(|j| (0..d).map(|i| q_mat[(i, j)]).collect())
        .collect();

    // Use two deterministic sign-balanced combinations of `Q_B` columns first (`all +1` and
    // alternating `+1/-1`, orthogonal for even `c` and linearly independent for `c >= 2`), falling
    // back to random directions only if a deterministic direction becomes near-zero after
    // deflation (`0 <= qe <= 1e-12`). Fail closed immediately on non-finite or clearly negative
    // curvature (`qe < -1e-12`), non-Gaussianity, or leakage.
    let mut estimates: Vec<(Vec<f64>, f64)> = Vec::with_capacity(2);
    for probe in 0..4_usize {
        if estimates.len() >= 2 {
            break;
        }
        let mut e = vec![0.0_f64; d];
        if probe < 2 {
            let inv_sqrt_c = (c as f64).sqrt().recip();
            for (col_idx, col) in q_cols.iter().enumerate() {
                let sign = if probe == 0 || col_idx % 2 == 0 {
                    1.0_f64
                } else {
                    -1.0_f64
                };
                simd::axpy(&mut e, sign * inv_sqrt_c, col);
            }
        } else {
            for col in &q_cols {
                let z = rng.normal_f64();
                simd::axpy(&mut e, z, col);
            }
        }
        // Deflate against already-discovered drivers within span(Q_B) when dimension permits,
        // avoiding second-difference leakage from deeper orthogonal drivers.
        if c > existing_drivers.len() + 1 {
            for prev in existing_drivers {
                let p_dot_q: Vec<f64> = q_cols.iter().map(|col| simd::dot(col, &prev.a)).collect();
                let mut proj = vec![0.0_f64; d];
                for (col, &coeff) in q_cols.iter().zip(&p_dot_q) {
                    simd::axpy(&mut proj, coeff, col);
                }
                let pn2 = simd::dot(&proj, &proj);
                if pn2 > 1e-24 {
                    let c_dot = simd::dot(&e, &proj) / pn2;
                    simd::axpy(&mut e, -c_dot, &proj);
                }
            }
        }
        // Negative Hessian quadratic form q_e = -e^T H_1 e (precision along e).
        // Fail closed on non-finite or clearly negative curvature; retry only near-zero
        // post-deflation degeneracy.
        let h1_e = linalg::matvec(h1, d, d, &e);
        let qe = -simd::dot(&e, &h1_e);
        if !qe.is_finite() || qe < -1e-12 {
            return None;
        }
        if qe <= 1e-12 {
            continue;
        }
        let inv_sqrt_qe = 1.0 / qe.sqrt();
        for v in &mut e {
            *v *= inv_sqrt_qe;
        }

        let xp: Vec<f64> = (0..d).map(|i| x1[i] + e[i]).collect();
        let xm: Vec<f64> = (0..d).map(|i| x1[i] - e[i]).collect();
        let (_, gp) = eval(&xp)?;
        let (_, gm) = eval(&xm)?;
        let t_vec: Vec<f64> = (0..d)
            .map(|i| 0.5 * (gp[i] + gm[i] - 2.0 * g1[i]))
            .collect();
        let t_norm = l2_norm(&t_vec);
        if !t_norm.is_finite() || t_norm < 1e-12 {
            return None;
        }

        // Verify Gaussianity in the child subspace: T must be nearly orthogonal to span(Q_B).
        let mut child_proj_sq = 0.0_f64;
        for col in &q_cols {
            let pr = simd::dot(col, &t_vec);
            child_proj_sq += pr * pr;
        }
        if child_proj_sq.sqrt() / t_norm > 0.08 {
            return None;
        }

        // Exact magnitude & sign via eigenvalue identity: ln(r) = -2 a^T dx.
        let t_hat: Vec<f64> = t_vec.iter().map(|&v| v / t_norm).collect();
        let t_hat_dx = simd::dot(&t_hat, dx);
        let dx_norm = l2_norm(dx).max(1e-12);
        if t_hat_dx.abs() < 1e-6 * dx_norm {
            return None;
        }
        let scale = -cluster.log_eig / (2.0 * t_hat_dx);
        // Since T = +(e^{-2 a^T x} e^T P e) a already carries the exact sign of a, scale MUST be > 0.
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let a_est: Vec<f64> = t_hat.iter().map(|&v| v * scale).collect();
        let ratio = t_norm / scale;
        // Reject extreme leakage ratios (e.g., contamination from a much deeper driver).
        if !(0.05..=200.0).contains(&ratio) {
            return None;
        }
        let parity_err = ratio.ln().abs();
        estimates.push((a_est, parity_err));
    }

    if estimates.len() < 2 {
        return None;
    }

    // Two-probe consistency check.
    let (a0, p0) = &estimates[0];
    let (a1, p1) = &estimates[1];
    let n0 = l2_norm(a0);
    let n1 = l2_norm(a1);
    if n0 <= 1e-12 || n1 <= 1e-12 {
        return None;
    }
    let cos = simd::dot(a0, a1) / (n0 * n1);
    let norm_diff = (n0 - n1).abs() / n0.max(n1);
    if cos < 0.99 || norm_diff > 0.08 {
        return None;
    }

    let a_avg: Vec<f64> = (0..d).map(|i| 0.5 * (a0[i] + a1[i])).collect();
    Some(RecoveredDriver {
        a: a_avg,
        scale_parity_err: 0.5 * (p0 + p1),
    })
}

fn merge_or_add_driver(
    drivers: &mut Vec<RecoveredDriver>,
    cand: RecoveredDriver,
    max_drivers: usize,
) {
    let cn = l2_norm(&cand.a);
    if cn <= 1e-12 {
        return;
    }
    for prev in drivers.iter_mut() {
        let pn = l2_norm(&prev.a);
        let cos = simd::dot(&cand.a, &prev.a) / (cn * pn);
        if cos.abs() > 0.97 {
            if cand.scale_parity_err < prev.scale_parity_err {
                *prev = cand;
            }
            return;
        }
    }
    // Check linear independence from existing drivers via Gram-Schmidt residual.
    let mut orth = cand.a.clone();
    for prev in drivers.iter() {
        let pn2 = simd::dot(&prev.a, &prev.a);
        if pn2 > 1e-24 {
            let proj = simd::dot(&orth, &prev.a) / pn2;
            simd::axpy(&mut orth, -proj, &prev.a);
        }
    }
    if l2_norm(&orth) < 0.1 * cn || drivers.len() >= max_drivers {
        return;
    }
    drivers.push(cand);
}

/// Symmetrized `|H|` with an absolute `1e-2` eigenvalue floor for building a well-conditioned
/// reference metric (approximately affine-covariant where curvatures stay well above `1e-2`).
fn abs_hessian(h: &[f64], d: usize) -> Vec<f64> {
    let (vals, vecs) = linalg::sym_eig(h, d);
    linalg::eig_rebuild(&vals, &vecs, d, |w| w.abs().max(1e-2))
}

fn average_abs_hessian(h0: &[f64], h1: &[f64], d: usize) -> Vec<f64> {
    let a0 = abs_hessian(h0, d);
    let a1 = abs_hessian(h1, d);
    (0..d * d).map(|i| 0.5 * (a0[i] + a1[i])).collect()
}

/// Compute `R = V diag(1/sqrt(w))` and `M_b^{-1} = R R^T` from SPD `M_b`.
fn metric_sqrt_inv(mb: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let (vals, vecs) = linalg::sym_eig(mb, d);
    let mut r_mat = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let w = vals[j].max(1e-2);
            r_mat[i * d + j] = vecs[i * d + j] / w.sqrt();
        }
    }
    let mb_inv = matmul_t(&r_mat, &r_mat, d, d, d);
    if !mb_inv.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((r_mat, mb_inv))
}

/// Compute minimum `M_b`-norm dual directions `v_i` satisfying `A_s v_i = e_i`.
fn isolated_dual_directions(
    a_rows: &[f64],
    mb_inv: &[f64],
    k: usize,
    d: usize,
) -> Option<Vec<Vec<f64>>> {
    // M = M_b^{-1} A_s^T (d x k)
    let mi_at = matmul_t(mb_inv, a_rows, d, d, k);
    // Gram = A_s M_b^{-1} A_s^T (k x k)
    let gram = matmul(a_rows, &mi_at, k, d, k);
    let (gram_inv, _) = lu_inverse_and_logdet(&gram, k)?;
    // V = M Gram^{-1} (d x k)
    let v_mat = matmul(&mi_at, &gram_inv, d, k, k);
    let mut out = Vec::with_capacity(k);
    for col in 0..k {
        let v: Vec<f64> = (0..d).map(|row| v_mat[row * d_cols(k) + col]).collect();
        if !v.iter().all(|x| x.is_finite()) {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

#[inline]
const fn d_cols(k: usize) -> usize {
    k
}

/// Result of screening a single candidate driver before full multi-driver isolation.
enum SingleDriverScreenOutcome {
    Admitted {
        block: ChildBlock,
        prior_frac: f64,
        kappa_rate: f64,
    },
    LikelihoodRejected {
        kappa_rate: Option<f64>,
    },
    Inconclusive {
        kappa_rate: Option<f64>,
    },
}

/// Cached 1-driver screening result reusable in Stage 3 when `v_single` is orthogonal to all
/// other discovered drivers.
struct CachedSingleDriverCheck {
    a: Vec<f64>,
    v_single: Vec<f64>,
    outcome: SingleDriverScreenOutcome,
}

/// Fast 1-driver isolation + prior-dominance + `kappa / n < max_neck_mass_rate` screen used to
/// reject likelihood-dominated blocks early before running all ray rounds and isolating 8 blocks.
#[allow(clippy::too_many_arguments)]
fn screen_single_driver_block(
    z0: &[f64],
    z1: Option<&[f64]>,
    g_z0_norm: f64,
    a: &[f64],
    v_single: &[f64],
    r_mat: &[f64],
    mb_inv: &[f64],
    coord_scales: &[f64],
    neck_anchors: &[&[f64]],
    neck_anchor_grads: &[Option<&[f64]>],
    d: usize,
    cfg: &NeckPencilConfig,
    rng: &mut Substream,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> SingleDriverScreenOutcome {
    let Ok(block) = recover_isolated_block(
        z0,
        g_z0_norm,
        a,
        v_single,
        r_mat,
        coord_scales,
        1,
        d,
        cfg,
        eval,
    ) else {
        return SingleDriverScreenOutcome::Inconclusive { kappa_rate: None };
    };
    match verify_block_unseen_and_prior_frac(z0, z1, r_mat, mb_inv, &block, d, rng, eval) {
        Ok(prior_frac) if prior_frac >= cfg.min_prior_frac => {
            let Ok((kappa_rate, sep_err)) = compute_neck_mass_rate(
                neck_anchors,
                neck_anchor_grads,
                a,
                mb_inv,
                &block,
                0,
                1,
                d,
                eval,
            ) else {
                return SingleDriverScreenOutcome::Inconclusive { kappa_rate: None };
            };
            if kappa_rate < cfg.max_neck_mass_rate && sep_err < cfg.max_neck_mass_sep {
                SingleDriverScreenOutcome::Admitted {
                    block,
                    prior_frac,
                    kappa_rate,
                }
            } else if kappa_rate >= cfg.max_neck_mass_rate && sep_err < cfg.max_neck_mass_sep {
                SingleDriverScreenOutcome::LikelihoodRejected {
                    kappa_rate: Some(kappa_rate),
                }
            } else {
                SingleDriverScreenOutcome::Inconclusive {
                    kappa_rate: Some(kappa_rate),
                }
            }
        }
        Ok(_low_prior_frac) => SingleDriverScreenOutcome::LikelihoodRejected { kappa_rate: None },
        Err(_) => SingleDriverScreenOutcome::Inconclusive { kappa_rate: None },
    }
}

/// Step exclusively into driver `a`'s neck along `z0 + s * v`, extract converged quadratic form
/// `P_k = K^T (-H(x) / exp(-2 a^T x)) K`, exact rank `n_k`, covectors `C_k`, and center `d_k`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn recover_isolated_block(
    z0: &[f64],
    g_z0_norm: f64,
    a: &[f64],
    v: &[f64],
    r_mat: &[f64],
    coord_scales: &[f64],
    k_drivers: usize,
    d: usize,
    cfg: &NeckPencilConfig,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Result<ChildBlock, String> {
    // Cheap 6-gradient depth scan to find the safe neck window where ||g|| grows without overflow.
    let candidate_depths = [-3.0_f64, -5.0, -7.0, -9.0, -11.0, -13.0];
    let mut safe_depths: Vec<f64> = Vec::new();
    for &s in &candidate_depths {
        let x: Vec<f64> = (0..d).map(|j| z0[j] + s * v[j]).collect();
        let Some((_, g)) = eval(&x) else {
            break;
        };
        let gn = l2_norm(&g);
        if !gn.is_finite() || gn > cfg.max_grad_norm {
            break;
        }
        safe_depths.push(s);
        // Stop probing deeper once gradient grew by 10^7x over z0 (already very deep in neck).
        if gn > 1e7 * g_z0_norm && safe_depths.len() >= 2 {
            break;
        }
    }
    if safe_depths.is_empty() {
        // Try gentler depths if z0 was already very deep in the neck.
        for &s in &[-1.0_f64, -2.0] {
            let x: Vec<f64> = (0..d).map(|j| z0[j] + s * v[j]).collect();
            if let Some((_, g)) = eval(&x) {
                let gn = l2_norm(&g);
                if gn.is_finite() && gn <= cfg.max_grad_norm {
                    safe_depths.push(s);
                }
            }
        }
    }
    if safe_depths.is_empty() {
        return Err("no safe neck depth".to_owned());
    }

    // Take at most the deepest 3 safe depths (starting from moderate toward deep) until P_k converges.
    let start_idx = safe_depths.len().saturating_sub(3);
    let eval_depths = &safe_depths[start_idx..];

    // Oblique projector `K = I - v a^T` (so `K^T a = 0` and `K v = 0`): for `d >= 32`,
    // `K^T M K = M - u a^T - a u^T + (v^T u) a a^T` where `u = M v` (`O(d^2)` instead of `2 d^3`);
    // for `d < 32`, keep the explicit matrix product bit-identical to the reference path.
    let (k_mat, k_mat_t) = if d < 32 {
        let mut km = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                km[i * d + j] = if i == j { 1.0 } else { 0.0 } - v[i] * a[j];
            }
        }
        let kmt = transpose_flat(&km, d, d);
        (km, kmt)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut prev_pk: Option<Vec<f64>> = None;
    let mut best_state: Option<(f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64)> = None;

    for &s in eval_depths {
        let x: Vec<f64> = (0..d).map(|j| z0[j] + s * v[j]).collect();
        let w0 = (-2.0 * simd::dot(a, &x)).exp();
        if !w0.is_finite() || w0 <= 1e-300 {
            continue;
        }
        let Some(h_x) = finite_diff_hessian(&x, coord_scales, eval) else {
            continue;
        };
        let Some((_, g_x)) = eval(&x) else {
            continue;
        };
        let inv_w0 = 1.0 / w0;
        let m_scaled: Vec<f64> = h_x.iter().map(|&val| -val * inv_w0).collect();
        let pk = if d < 32 {
            let mk = matmul(&m_scaled, &k_mat, d, d, d);
            let mut pk = matmul(&k_mat_t, &mk, d, d, d);
            for i in 0..d {
                for j in i + 1..d {
                    let avg = 0.5 * (pk[i * d + j] + pk[j * d + i]);
                    pk[i * d + j] = avg;
                    pk[j * d + i] = avg;
                }
            }
            pk
        } else {
            let mut u = vec![0.0_f64; d];
            simd::gemv_row_major(&m_scaled, d, d, v, &mut u);
            let v_u = simd::dot(v, &u);
            let mut pk = vec![0.0_f64; d * d];
            for i in 0..d {
                let ui = u[i];
                let ai = a[i];
                let row = i * d;
                pk[row + i] = m_scaled[row + i] - 2.0 * ui * ai + v_u * ai * ai;
                for j in (i + 1)..d {
                    let val = m_scaled[row + j] - ui * a[j] - ai * u[j] + v_u * ai * a[j];
                    pk[row + j] = val;
                    pk[j * d + i] = val;
                }
            }
            pk
        };
        let pk_norm = l2_norm(&pk);
        if !pk_norm.is_finite() || pk_norm <= 1e-18 {
            continue;
        }
        let converged = prev_pk.as_ref().is_some_and(|old| {
            let diff = l2_diff(&pk, old);
            diff / pk_norm < 5e-3
        });
        prev_pk = Some(pk.clone());
        best_state = Some((s, x, g_x, m_scaled, pk, inv_w0));
        if converged {
            break;
        }
    }

    let Some((s_neck, x, g_x, m_scaled, pk, inv_w0)) = best_state else {
        return Err("all neck Hessians failed".to_owned());
    };

    // Affine-invariant rank detection via eigenvalues of R^T P_k R.
    let pk_r = matmul(&pk, r_mat, d, d, d);
    let r_t = transpose_flat(r_mat, d, d);
    let mut rt_pk_r = matmul(&r_t, &pk_r, d, d, d);
    for i in 0..d {
        for j in i + 1..d {
            let avg = 0.5 * (rt_pk_r[i * d + j] + rt_pk_r[j * d + i]);
            rt_pk_r[i * d + j] = avg;
            rt_pk_r[j * d + i] = avg;
        }
    }
    let mut eigs = linalg::sym_eigvals(&rt_pk_r, d);
    eigs.sort_by(|a, b| b.total_cmp(a));
    if eigs[0] <= 0.0 || !eigs[0].is_finite() {
        return Err(format!("non-positive top eig {:.3e}", eigs[0]));
    }

    let mut sig_eigs: Vec<f64> = eigs
        .iter()
        .copied()
        .filter(|&e| e > 1e-3 * eigs[0])
        .collect();
    let Some(med_sig) = stats::median(&mut sig_eigs) else {
        return Err("no significant eigenvalues".to_owned());
    };
    let max_rank = d.saturating_sub(k_drivers);
    let mut best_rank = 0_usize;
    let mut best_gap = 0.0_f64;
    for idx in 0..max_rank.min(d - 1) {
        if eigs[idx] <= 1e-3 * med_sig {
            break;
        }
        let gap = eigs[idx] / eigs[idx + 1].abs().max(1e-9);
        if gap > best_gap {
            best_gap = gap;
            best_rank = idx + 1;
        }
    }
    if best_rank == 0 || best_gap < 15.0 {
        return Err(format!(
            "weak gap={best_gap:.2} at rank={best_rank} s_neck={s_neck:.1}"
        ));
    }

    // Factor P_k = C_tilde^T C_tilde using top `best_rank` eigenpairs.
    let (pk_vals, pk_vecs) = linalg::sym_eig(&pk, d);
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| pk_vals[j].total_cmp(&pk_vals[i]));

    let mut c_mat = vec![0.0_f64; best_rank * d];
    // Right pseudoinverse C_w^T has row j = u_j / sqrt(lambda_j) (since rows of C_tilde are orthogonal!).
    let mut cw_t = vec![0.0_f64; best_rank * d];
    for r_i in 0..best_rank {
        let col = order[r_i];
        let lam = pk_vals[col];
        if !lam.is_finite() || lam <= 1e-18 {
            return Err(format!("non-positive pk_val[{r_i}]={lam:.3e}"));
        }
        let s_lam = lam.sqrt();
        let inv_s_lam = 1.0 / s_lam;
        for j in 0..d {
            let u = pk_vecs[j * d + col];
            c_mat[r_i * d + j] = u * s_lam;
            cw_t[r_i * d + j] = u * inv_s_lam;
        }
    }

    // Exact center y(x) and driver-component correction t_k:
    //   g_w = -K^T g(x) / w0,  y_x = C_w^T g_w,
    //   m_v = K^T (M_scaled v), t_k = C_w^T (m_v + 2 g_w),
    //   C_true = C_tilde + t_k a^T,  d_true = C_true x - y_x.
    let apply_kt = |w: &[f64]| -> Vec<f64> {
        if d < 32 {
            linalg::matvec(&k_mat_t, d, d, w)
        } else {
            let vw = simd::dot(v, w);
            (0..d).map(|j| w[j] - vw * a[j]).collect()
        }
    };
    let kt_g = apply_kt(&g_x);
    let gw: Vec<f64> = kt_g.iter().map(|&val| -val * inv_w0).collect();
    let yx = linalg::matvec(&cw_t, best_rank, d, &gw);

    let mv_raw = linalg::matvec(&m_scaled, d, d, v);
    let mv = apply_kt(&mv_raw);
    let mv_plus_2gw: Vec<f64> = (0..d).map(|j| mv[j] + 2.0 * gw[j]).collect();
    let t_corr = linalg::matvec(&cw_t, best_rank, d, &mv_plus_2gw);

    for r_i in 0..best_rank {
        let tr = t_corr[r_i];
        let row = &mut c_mat[r_i * d..(r_i + 1) * d];
        simd::axpy(row, tr, a);
    }
    let cx = linalg::matvec(&c_mat, best_rank, d, &x);
    let d_vec: Vec<f64> = (0..best_rank).map(|r_i| cx[r_i] - yx[r_i]).collect();

    if !c_mat.iter().all(|v| v.is_finite()) || !d_vec.iter().all(|v| v.is_finite()) {
        return Err("non-finite C_k or d_k".to_owned());
    }

    Ok(ChildBlock {
        a: a.to_vec(),
        v: v.to_vec(),
        s_neck,
        rank: best_rank,
        c_mat,
        d_vec,
    })
}

/// Verify block precision scaling at an unseen neck depth relative to `block.s_neck` using an
/// affine-covariant `M_b`-dual child direction `dir = M_b^{-1} C_k^T u`, and compute the exact
/// affine-invariant mean prior-to-total precision fraction `(w0_mb / n_k) ||C_k R||_F^2` matched
/// to `M_b = (|H(z0)| + |H(z1)|) / 2`.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn verify_block_unseen_and_prior_frac(
    z0: &[f64],
    z1: Option<&[f64]>,
    r_mat: &[f64],
    mb_inv: &[f64],
    block: &ChildBlock,
    d: usize,
    rng: &mut Substream,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Result<f64, String> {
    // 1. Exact affine-invariant mean prior-to-total precision fraction matched to M_b:
    //    tr(M_b^{-1} P_k^{prior, avg}) / n_k = (w0_mb / n_k) ||C_k R||_F^2.
    let w0_z0 = (-2.0 * simd::dot(&block.a, z0)).exp();
    let w0_mb = match z1 {
        Some(z_other) => {
            let w0_z1 = (-2.0 * simd::dot(&block.a, z_other)).exp();
            if w0_z1.is_finite() {
                0.5 * (w0_z0 + w0_z1)
            } else {
                w0_z0
            }
        }
        None => w0_z0,
    };
    if !w0_mb.is_finite() || w0_mb <= 0.0 {
        return Err("non-finite w0_mb".to_owned());
    }
    let cr = matmul(&block.c_mat, r_mat, block.rank, d, d);
    let cr_frob_sq: f64 = cr.iter().map(|v| v * v).sum();
    let mean_prior_frac = w0_mb * cr_frob_sq / (block.rank as f64);
    // A true independent Gaussian prior satisfies P_prior <= P_total (mean_prior_frac <= 1.0 up
    // to minor likelihood non-convexity margin). Values > 1.35 indicate a parameter-coupled
    // precision (e.g. LKJ-correlated blocks whose effective precision varies across anchors).
    if !mean_prior_frac.is_finite() || mean_prior_frac <= 0.0 || mean_prior_frac > 1.35 {
        return Err(format!("invalid mean_prior_frac={mean_prior_frac:.4}"));
    }

    // Helper: construct an affine-covariant normalized child direction `dir = M_b^{-1} covec`
    // projected into `ker(a)` along `block.v` (`a^T block.v = 1`), and verify observed directional
    // curvature at `anchor + s * block.v` matches `exp(-2 a^T z_chk) ||C_k dir||^2`.
    let make_child_dir = |covec: &[f64]| -> Option<(Vec<f64>, f64)> {
        let mut dir = linalg::matvec(mb_inv, d, d, covec);
        let a_dot_dir = simd::dot(&block.a, &dir);
        simd::axpy(&mut dir, -a_dot_dir, &block.v);
        let dn = l2_norm(&dir);
        if !dn.is_finite() || dn <= 1e-12 {
            return None;
        }
        for val in &mut dir {
            *val /= dn;
        }
        let c_dir = linalg::matvec(&block.c_mat, block.rank, d, &dir);
        let c_dir_sq = simd::dot(&c_dir, &c_dir);
        if !c_dir_sq.is_finite() || c_dir_sq <= 1e-18 {
            return None;
        }
        Some((dir, c_dir_sq))
    };

    let check_curv_ratio =
        |anchor: &[f64], s_chk: f64, dir: &[f64], c_dir_sq: f64| -> Option<f64> {
            let z_chk: Vec<f64> = (0..d).map(|j| anchor[j] + s_chk * block.v[j]).collect();
            let w_chk = (-2.0 * simd::dot(&block.a, &z_chk)).exp();
            let pred_curv = w_chk * c_dir_sq;
            if !pred_curv.is_finite() || pred_curv <= 1e-12 {
                return None;
            }
            let h_step = (1e-4 / pred_curv.sqrt()).clamp(1e-7, 1e-3);
            let zp: Vec<f64> = (0..d).map(|j| z_chk[j] + h_step * dir[j]).collect();
            let zm: Vec<f64> = (0..d).map(|j| z_chk[j] - h_step * dir[j]).collect();
            let (_, gp) = eval(&zp)?;
            let (_, gm) = eval(&zm)?;
            let mut dg = vec![0.0_f64; d];
            for j in 0..d {
                dg[j] = (gp[j] - gm[j]) / (2.0 * h_step);
            }
            let obs_curv = -simd::dot(dir, &dg);
            if obs_curv.is_finite() && obs_curv > 0.0 {
                Some(obs_curv / pred_curv)
            } else {
                None
            }
        };

    // 2. Deterministic balanced child direction inside span(C_k) (with random fallback if
    //    degenerate) to eliminate seed jitter in unseen curvature verification.
    let mut covec_det = vec![0.0_f64; d];
    for r_i in 0..block.rank {
        let sign = if r_i % 2 == 0 { 1.0_f64 } else { -1.0_f64 };
        let row = &block.c_mat[r_i * d..(r_i + 1) * d];
        simd::axpy(&mut covec_det, sign, row);
    }
    let (dir_rand, c_rand_sq) = if let Some(pair) = make_child_dir(&covec_det) {
        pair
    } else {
        let mut covec_rand = vec![0.0_f64; d];
        for r_i in 0..block.rank {
            let coeff = rng.normal_f64();
            let row = &block.c_mat[r_i * d..(r_i + 1) * d];
            simd::axpy(&mut covec_rand, coeff, row);
        }
        let Some(pair) = make_child_dir(&covec_rand) else {
            return Err("degenerate random child dir".to_owned());
        };
        pair
    };

    // 3. Unseen neck-depth check at `z0 + s_chk * v` (`s_neck ± 0.5`).
    let mut z0_ok = false;
    let mut last_ratio = f64::NAN;
    for &s_chk in &[block.s_neck - 0.5, block.s_neck + 0.5, block.s_neck - 1.0] {
        if let Some(ratio) = check_curv_ratio(z0, s_chk, &dir_rand, c_rand_sq) {
            last_ratio = ratio;
            if (0.75..=1.35).contains(&ratio) {
                z0_ok = true;
                break;
            }
        }
    }
    if !z0_ok {
        return Err(format!(
            "unseen ratio={last_ratio:.3} at s_neck={:.1} pf={mean_prior_frac:.4}",
            block.s_neck
        ));
    }

    // 4. Cross-anchor constant-P_k check at `z1 + s_other * v` matched to the EXACT same neck
    //    depth (`a^T (z1 + s_other * v) = a^T (z0 + s_neck * v)`). True scale-coupled Gaussian
    //    blocks have constant P_k across anchors (ratio ≈ 1.0 on both a random child direction AND
    //    the weakest singular row of C_k); parameter-coupled blocks (e.g. LKJ correlation rho) fail.
    if let Some(z_other) = z1 {
        let s_other = block.s_neck + simd::dot(&block.a, z0) - simd::dot(&block.a, z_other);
        let mut z1_rand_ok = false;
        for &ds in &[0.0_f64, -0.5, 0.5] {
            if let Some(ratio) = check_curv_ratio(z_other, s_other + ds, &dir_rand, c_rand_sq)
                && (0.75..=1.35).contains(&ratio)
            {
                z1_rand_ok = true;
                break;
            }
        }
        if !z1_rand_ok {
            return Err("cross-anchor constant-P_k check failed on random child dir".to_owned());
        }

        // Also check the weakest row of C_k (last recovered singular direction) at `z1` to catch
        // any spurious non-child coordinate (like a correlation parameter) appended to the block.
        let weak_row = &block.c_mat[(block.rank - 1) * d..block.rank * d];
        if let Some((dir_weak, c_weak_sq)) = make_child_dir(weak_row) {
            let mut weak_ok = false;
            for &ds in &[0.0_f64, -0.5, 0.5] {
                if let Some(ratio) = check_curv_ratio(z_other, s_other + ds, &dir_weak, c_weak_sq)
                    && (0.70..=1.45).contains(&ratio)
                {
                    weak_ok = true;
                    break;
                }
            }
            if !weak_ok {
                return Err(
                    "cross-anchor constant-P_k check failed on weakest child row".to_owned(),
                );
            }
        }
    }

    Ok(mean_prior_frac)
}

/// Evaluate the signed median neck-mass scaling rate
/// `kappa / n := 1 + (v_neck · grad log p(x_proj)) / n_k` and separability discrepancy
/// `|kappa_proj(x_proj) - kappa_analytic(z)| / n_k` across warmup anchors projected onto
/// the neck `{C_k x = d_k, A_s x = A_s z}` in the `M_b` reference metric.
///
/// `v_neck` is the minimum-`M_b`-norm neck-tangent dual direction satisfying `C_k v_neck = 0`,
/// `a_k^T v_neck = 1`, and `a_j^T v_neck = 0` (`j != k`). Exact linear-coordinate invariance holds
/// for any linearly transforming direction `v` (`Cascade.Transforms.NeckPencil.neckMassRate_affine_invariant`);
/// `M_b` itself is approximately affine-covariant away from its `1e-2` eigenvalue floor.
///
/// For any separable scale-coupled block `log p(z) = -alpha n (a^T z) - (1/2) exp(-2 a^T z) ||C z - d||^2 + g(z)`
/// with `v_neck · grad g(x_proj) = v_neck · grad g(z)`, the projected rate at `x_proj` equals the
/// unprojected analytic rate `1 + (v_neck · grad log p(z) - exp(-2 a^T z) ||C z - d||^2) / n`
/// identically regardless of the sign or magnitude of `g'(t) / n`.
///
/// Fails closed if the projector linear solve fails scale-aware residual checks on `C_k v_neck`,
/// `A_s v_neck - e_k`, or `C_k x_proj - d_k`, or if fewer than half of the supplied anchors yield
/// accurate finite gradient evaluations.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn compute_neck_mass_rate(
    anchors: &[&[f64]],
    anchor_grads: &[Option<&[f64]>],
    a_rows: &[f64],
    mb_inv: &[f64],
    block: &ChildBlock,
    block_idx: usize,
    k_drivers: usize,
    d: usize,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> Result<(f64, f64), String> {
    const PROJ_REL_TOL: f64 = 1e-6;
    const DRIVER_ABS_TOL: f64 = 1e-5;

    let nk = block.rank;
    if nk == 0 || anchors.is_empty() {
        return Err("empty block or anchors".to_owned());
    }

    let c_norm = l2_norm(&block.c_mat).max(1.0);
    let d_norm = l2_norm(&block.d_vec);

    // Assemble M = [C_k; A_sub], solve G = M M_b^{-1} M^T, construct v_neck = B G^{-1} e_drv,
    // and verify scale-aware residuals on `C_k v_neck = 0` and `A_sub v_neck = e_drv`.
    let build_projector =
        |use_all_drivers: bool| -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, usize, usize, Vec<f64>)> {
            let n_drv = if use_all_drivers { k_drivers } else { 1 };
            let m = nk + n_drv;
            if m > d {
                return None;
            }
            let mut m_mat = vec![0.0_f64; m * d];
            m_mat[..nk * d].copy_from_slice(&block.c_mat);
            if use_all_drivers {
                m_mat[nk * d..].copy_from_slice(a_rows);
            } else {
                m_mat[nk * d..].copy_from_slice(&block.a);
            }
            let b_mat = matmul_t(mb_inv, &m_mat, d, d, m);
            let g_mat = matmul(&m_mat, &b_mat, m, d, m);
            let (g_inv, _) = lu_inverse_and_logdet(&g_mat, m)?;
            let drv_sub_idx = if use_all_drivers { block_idx } else { 0 };
            let drv_row = nk + drv_sub_idx;

            let mut e_drv = vec![0.0_f64; m];
            e_drv[drv_row] = 1.0;
            let mu_vec = linalg::matvec(&g_inv, m, m, &e_drv);
            let v_neck = linalg::matvec(&b_mat, d, m, &mu_vec);
            if !v_neck.iter().all(|x| x.is_finite()) {
                return None;
            }

            // Verify scale-aware residuals on `C_k v_neck = 0` and `A_sub v_neck = e_drv`.
            let v_norm = l2_norm(&v_neck);
            let cv = linalg::matvec(&block.c_mat, nk, d, &v_neck);
            let cv_res = l2_norm(&cv);
            if !cv_res.is_finite() || cv_res > PROJ_REL_TOL * c_norm * v_norm.max(1.0) {
                return None;
            }
            for j in 0..n_drv {
                let a_row = &m_mat[(nk + j) * d..(nk + j + 1) * d];
                let expected = if j == drv_sub_idx { 1.0 } else { 0.0 };
                let err = (simd::dot(a_row, &v_neck) - expected).abs();
                if !err.is_finite() || err > DRIVER_ABS_TOL {
                    return None;
                }
            }

            let drv_rows = m_mat[nk * d..].to_vec();
            Some((b_mat, g_inv, v_neck, m, n_drv, drv_rows))
        };

    let Some((b_mat, g_inv, v_neck, m, n_drv, drv_rows)) =
        build_projector(true).or_else(|| build_projector(false))
    else {
        return Err("degenerate or inaccurate [C_k; A_s] neck projector".to_owned());
    };

    let inv_n = 1.0 / (nk as f64);
    let min_valid_anchors = anchors.len().div_ceil(2).max(1);
    let mut rates: Vec<f64> = Vec::with_capacity(anchors.len());
    let mut sep_errs: Vec<f64> = Vec::with_capacity(anchors.len());
    let mut rhs = vec![0.0_f64; m];

    for (anchor_idx, &z) in anchors.iter().enumerate() {
        // Residual r = [C_k z - d_k; 0] -> x_proj = z - B G^{-1} r satisfies C_k x_proj = d_k
        // and A_sub x_proj = A_sub z.
        let cz = linalg::matvec(&block.c_mat, nk, d, z);
        let mut quad_sq = 0.0_f64;
        for i in 0..nk {
            let ri = cz[i] - block.d_vec[i];
            rhs[i] = ri;
            quad_sq += ri * ri;
        }
        for item in &mut rhs[nk..m] {
            *item = 0.0;
        }
        let r_orig_norm = quad_sq.sqrt();
        let lam = linalg::matvec(&g_inv, m, m, &rhs);
        let delta = linalg::matvec(&b_mat, d, m, &lam);
        let mut x_proj = vec![0.0_f64; d];
        for j in 0..d {
            x_proj[j] = z[j] - delta[j];
        }
        if !x_proj.iter().all(|x| x.is_finite()) {
            continue;
        }

        // Verify scale-aware projection residuals `||C_k x_proj - d_k||` and `|A_sub delta|`.
        let c_proj = linalg::matvec(&block.c_mat, nk, d, &x_proj);
        let res_c = l2_diff(&c_proj, &block.d_vec);
        let scale_c = r_orig_norm
            .max(c_norm * l2_norm(&x_proj))
            .max(d_norm)
            .max(1.0);
        if !res_c.is_finite() || res_c > PROJ_REL_TOL * scale_c {
            continue;
        }
        let delta_norm = l2_norm(&delta);
        let mut drv_ok = true;
        for j in 0..n_drv {
            let a_row = &drv_rows[j * d..(j + 1) * d];
            let a_scale = 1.0 + l2_norm(a_row) * delta_norm;
            let drift = simd::dot(a_row, &delta).abs();
            if !drift.is_finite() || drift > DRIVER_ABS_TOL * a_scale {
                drv_ok = false;
                break;
            }
        }
        if !drv_ok {
            continue;
        }

        let Some((_, g_proj)) = eval(&x_proj) else {
            continue;
        };
        let kappa_over_n = 1.0 + simd::dot(&v_neck, &g_proj) * inv_n;
        if !kappa_over_n.is_finite() {
            continue;
        }
        rates.push(kappa_over_n);

        // Separability check against unprojected anchor gradient (zero extra evals when stored).
        let stored_gz = anchor_grads.get(anchor_idx).copied().flatten();
        let owned_gz;
        let gz_opt: Option<&[f64]> = if let Some(g) = stored_gz {
            Some(g)
        } else if let Some((_, g)) = eval(z) {
            owned_gz = g;
            Some(&owned_gz)
        } else {
            None
        };
        if let Some(g_z) = gz_opt {
            let w0 = (-2.0 * simd::dot(&block.a, z)).exp();
            let kappa_analytic = 1.0 + (simd::dot(&v_neck, g_z) - w0 * quad_sq) * inv_n;
            if kappa_analytic.is_finite() {
                sep_errs.push((kappa_over_n - kappa_analytic).abs());
            }
        }
    }

    if rates.len() < min_valid_anchors {
        return Err(format!(
            "insufficient valid neck-mass anchor evaluations ({} < {min_valid_anchors})",
            rates.len()
        ));
    }
    let med_rate =
        stats::median(&mut rates).ok_or_else(|| "median failed for neck-mass rate".to_owned())?;
    let med_sep = if sep_errs.len() >= min_valid_anchors {
        stats::median(&mut sep_errs).unwrap_or(f64::INFINITY)
    } else {
        return Err(format!(
            "insufficient valid separability anchor evaluations ({} < {min_valid_anchors})",
            sep_errs.len()
        ));
    };
    Ok((med_rate, med_sep))
}

/// Check that `Q_raw` (`n_q x d`) has full row rank via singular-value ratio (`Par::Seq`,
/// skipping singular vectors `U`/`V`).
fn check_full_row_rank(q_raw: &[f64], n_q: usize, d: usize) -> bool {
    let mat = faer::Mat::from_fn(n_q, d, |i, j| q_raw[i * d + j]);
    let size = n_q.min(d);
    if size < n_q || n_q == 0 {
        return false;
    }
    let mut s = Diag::<f64>::zeros(size);
    let mut mem = MemBuffer::new(faer_svd_scratch::<f64>(
        n_q,
        d,
        ComputeSvdVectors::No,
        ComputeSvdVectors::No,
        Par::Seq,
        Spec::default(),
    ));
    if faer_svd(
        mat.as_ref(),
        s.as_mut(),
        None,
        None,
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .is_err()
    {
        return false;
    }
    let s_max = s[0];
    let s_min = s[n_q - 1];
    s_max.is_finite() && s_min.is_finite() && s_max > 0.0 && s_min / s_max > 1e-5
}

/// Orthonormal basis `D_b` (`d x r`, row-major) for `ker(Q_raw)` (`Par::Seq`, skipping `U`).
fn nullspace_basis(q_raw: &[f64], n_q: usize, d: usize) -> Option<Vec<f64>> {
    let r = d.checked_sub(n_q)?;
    if r == 0 {
        return Some(Vec::new());
    }
    let mat = faer::Mat::from_fn(n_q, d, |i, j| q_raw[i * d + j]);
    let size = n_q.min(d);
    let mut s = Diag::<f64>::zeros(size);
    let mut v = Mat::<f64>::zeros(d, d);
    let mut mem = MemBuffer::new(faer_svd_scratch::<f64>(
        n_q,
        d,
        ComputeSvdVectors::No,
        ComputeSvdVectors::Full,
        Par::Seq,
        Spec::default(),
    ));
    faer_svd(
        mat.as_ref(),
        s.as_mut(),
        None,
        Some(v.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let mut db = vec![0.0_f64; d * r];
    for i in 0..d {
        for j in 0..r {
            let val = v[(i, n_q + j)];
            if !val.is_finite() {
                return None;
            }
            db[i * r + j] = val;
        }
    }
    Some(db)
}

/// Fit the leftover complement `K_0 = orth_rows(D_b^T - S Q_raw)` using mode-wise James-Stein
/// positive-part shrinkage on stored warmup `(positions, grads)` (zero extra target evals!).
///
/// Returns `(k0_mat, shear_applied, driver_sd_before, driver_sd_after)`.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn fit_complement_shear(
    q_raw: &[f64],
    d_q: &[f64],
    child_ranks: &[usize],
    db_cols: &[f64],
    draws: &[&[f64]],
    grads: &[&[f64]],
    d: usize,
    bound_log_scale: f64,
) -> Option<(Vec<f64>, bool, Vec<f64>, Vec<f64>)> {
    let n_children: usize = child_ranks.iter().sum();
    let n_drivers = child_ranks.len();
    let n_q = n_children + n_drivers;
    let r = d - n_q;
    if r == 0 || draws.len() != grads.len() {
        return None;
    }

    // Evenly subsample up to 512 draws to bound O(T * d^2) linear algebra to a few milliseconds.
    let cap = 512_usize;
    let t_len = draws.len().min(cap);
    if t_len < r + 4 {
        return None;
    }
    let indices: Vec<usize> = (0..t_len).map(|i| i * draws.len() / t_len).collect();

    // Build initial F_0 = [Q_raw; D_b^T] and invert to obtain D_Q^{(0)} = F_0^{-1}[:, :n_q].
    let db_t = transpose_flat(db_cols, d, r);
    let mut f0 = vec![0.0_f64; d * d];
    f0[..n_q * d].copy_from_slice(q_raw);
    f0[n_q * d..].copy_from_slice(&db_t);
    let (f0_inv, _) = lu_inverse_and_logdet(&f0, d)?;
    let mut dq0 = vec![0.0_f64; d * n_q];
    for i in 0..d {
        dq0[i * n_q..(i + 1) * n_q].copy_from_slice(&f0_inv[i * d..i * d + n_q]);
    }

    // Stack subsampled Z_tr (T x d) and G_tr (T x d).
    let mut z_tr = vec![0.0_f64; t_len * d];
    let mut g_tr = vec![0.0_f64; t_len * d];
    for (row, &idx) in indices.iter().enumerate() {
        z_tr[row * d..(row + 1) * d].copy_from_slice(draws[idx]);
        g_tr[row * d..(row + 1) * d].copy_from_slice(grads[idx]);
    }

    // Leftover scores G_b = G_tr D_b (T x r) and empirical Fisher G_bb = (1/T) G_b^T G_b (r x r).
    let gb = matmul(&g_tr, db_cols, t_len, d, r);
    let gb_t = transpose_flat(&gb, t_len, r);
    let mut gbb = matmul(&gb_t, &gb, r, t_len, r);
    let inv_t = 1.0 / (t_len as f64);
    for v in &mut gbb {
        *v *= inv_t;
    }
    let (lam_g, v_g) = linalg::sym_eig(&gbb, r);
    let lam_max = lam_g.iter().copied().fold(0.0_f64, f64::max);
    if !lam_max.is_finite() || lam_max <= 1e-18 {
        return Some((db_t, false, Vec::new(), Vec::new()));
    }

    // Orthogonal score modes U = G_b V_g (T x r), U^T U = T diag(lam_g).
    let u_mat = matmul(&gb, &v_g, t_len, r, r);
    let u_t = transpose_flat(&u_mat, t_len, r);

    // Initial child/driver coordinates P_tr = Z_tr Q_raw^T - d_q (T x n_q) and raw scores Y_raw = G_tr D_Q^{(0)} (T x n_q).
    let mut p_tr = matmul_t(&z_tr, q_raw, t_len, d, n_q);
    for row in 0..t_len {
        for j in 0..n_q {
            p_tr[row * n_q + j] -= d_q[j];
        }
    }
    let y_raw = matmul(&g_tr, &dq0, t_len, d, n_q);

    // Subtract exact known child prior score `-exp(-2 phi(t_k)) w_k` to isolate likelihood score.
    let mut y_like = y_raw.clone();
    let mut cursor = 0_usize;
    for (k, &nk) in child_ranks.iter().enumerate() {
        for row in 0..t_len {
            let tk = p_tr[row * n_q + n_children + k];
            let (sk, _) = smooth_log_scale(tk, bound_log_scale);
            let prec = (-2.0 * sk).exp();
            for j in cursor..cursor + nk {
                y_like[row * n_q + j] += prec * p_tr[row * n_q + j];
            }
        }
        cursor += nk;
    }

    // Compute baseline driver score SDs (S = 0).
    let sd_before = driver_score_sds_from_y(&y_raw, &p_tr, child_ranks, t_len, n_q);

    // Mode-wise James-Stein positive-part shrunk OLS for each child block `S_k` (r x n_k).
    let mut s_mat = vec![0.0_f64; r * n_q];
    let dof = (t_len.saturating_sub(r)).max(1) as f64;
    let mut cursor = 0_usize;
    for &nk in child_ranks {
        // Extract Y_k (T x nk).
        let mut yk = vec![0.0_f64; t_len * nk];
        for row in 0..t_len {
            yk[row * nk..(row + 1) * nk]
                .copy_from_slice(&y_like[row * n_q + cursor..row * n_q + cursor + nk]);
        }
        // S_ols (r x nk) in eigenbasis U.
        let ut_yk = matmul(&u_t, &yk, r, t_len, nk);
        let mut s_ols = vec![0.0_f64; r * nk];
        for i in 0..r {
            if lam_g[i] > 1e-10 * lam_max {
                let factor = -inv_t / lam_g[i];
                for j in 0..nk {
                    s_ols[i * nk + j] = factor * ut_yk[i * nk + j];
                }
            }
        }
        // Residual sum of squares across all nk columns: ||Y_k + U S_ols||_F^2.
        let u_s = matmul(&u_mat, &s_ols, t_len, r, nk);
        let mut res_sq = 0.0_f64;
        for idx in 0..t_len * nk {
            let rv = yk[idx] + u_s[idx];
            res_sq += rv * rv;
        }
        let sigma2_sum = res_sq / dof;

        let mut s_shrunk = vec![0.0_f64; r * nk];
        for i in 0..r {
            if lam_g[i] <= 1e-10 * lam_max {
                continue;
            }
            let e_obs: f64 = s_ols[i * nk..(i + 1) * nk].iter().map(|v| v * v).sum();
            let e_noise = sigma2_sum / ((t_len as f64) * lam_g[i]);
            let wt = (1.0 - e_noise / e_obs.max(1e-30)).max(0.0);
            for j in 0..nk {
                s_shrunk[i * nk + j] = wt * s_ols[i * nk + j];
            }
        }
        // Rotate back to D_b basis: S_k = V_g S_shrunk (r x nk).
        let sk_db = matmul(&v_g, &s_shrunk, r, r, nk);
        for i in 0..r {
            for j in 0..nk {
                s_mat[i * n_q + cursor + j] = sk_db[i * nk + j];
            }
        }
        cursor += nk;
    }

    // Driver columns `S_{ell, k}` (r x 1 each) from residual driver score after child shear.
    let mut cursor = 0_usize;
    for (k, &nk) in child_ranks.iter().enumerate() {
        let mut sk_mat = vec![0.0_f64; r * nk];
        for i in 0..r {
            sk_mat[i * nk..(i + 1) * nk]
                .copy_from_slice(&s_mat[i * n_q + cursor..i * n_q + cursor + nk]);
        }
        let gb_sk = matmul(&gb, &sk_mat, t_len, r, nk);
        let mut rk = vec![0.0_f64; t_len];
        for row in 0..t_len {
            let mut dot_kw = 0.0_f64;
            for j in 0..nk {
                let g_adj = y_raw[row * n_q + cursor + j] + gb_sk[row * nk + j];
                dot_kw += g_adj * p_tr[row * n_q + cursor + j];
            }
            rk[row] = (nk as f64) + y_raw[row * n_q + n_children + k] + dot_kw;
        }
        let mean_rk: f64 = rk.iter().sum::<f64>() * inv_t;
        for val in &mut rk {
            *val -= mean_rk;
        }
        let ut_rk = linalg::matvec(&u_t, r, t_len, &rk);
        let mut s_ols = vec![0.0_f64; r];
        for i in 0..r {
            if lam_g[i] > 1e-10 * lam_max {
                s_ols[i] = -inv_t * ut_rk[i] / lam_g[i];
            }
        }
        let u_s = linalg::matvec(&u_mat, t_len, r, &s_ols);
        let mut res_sq = 0.0_f64;
        for row in 0..t_len {
            let rv = rk[row] + u_s[row];
            res_sq += rv * rv;
        }
        let sig2 = res_sq / dof;
        let mut s_shrunk = vec![0.0_f64; r];
        for i in 0..r {
            if lam_g[i] <= 1e-10 * lam_max {
                continue;
            }
            let e_obs = s_ols[i] * s_ols[i];
            let e_noise = sig2 / ((t_len as f64) * lam_g[i]);
            let wt = (1.0 - e_noise / e_obs.max(1e-30)).max(0.0);
            s_shrunk[i] = wt * s_ols[i];
        }
        let sl_db = linalg::matvec(&v_g, r, r, &s_shrunk);
        for i in 0..r {
            s_mat[i * n_q + n_children + k] = sl_db[i];
        }
        cursor += nk;
    }

    // Evaluate driver score SDs after applying S: Y_after = Y_raw + G_b S.
    let gb_s = matmul(&gb, &s_mat, t_len, r, n_q);
    let y_after: Vec<f64> = (0..t_len * n_q).map(|idx| y_raw[idx] + gb_s[idx]).collect();
    let sd_after = driver_score_sds_from_y(&y_after, &p_tr, child_ranks, t_len, n_q);

    // Only accept S if total driver-score variance does not worsen.
    let var_before: f64 = sd_before.iter().map(|s| s * s).sum();
    let var_after: f64 = sd_after.iter().map(|s| s * s).sum();
    if !(var_after.is_finite() && var_after <= var_before * 1.001) {
        return Some((db_t, false, sd_before.clone(), sd_before));
    }

    // Form K_0^{raw} = D_b^T - S Q_raw (r x d) and row-orthonormalize via QR of (K_0^{raw})^T.
    // Left-multiplying K_0 by an invertible r x r matrix leaves D_Q = [D_1..D_K, D_ell] IDENTICAL
    // while keeping F well-conditioned!
    let s_q = matmul(&s_mat, q_raw, r, n_q, d);
    let mut k0_raw = vec![0.0_f64; r * d];
    for idx in 0..r * d {
        k0_raw[idx] = db_t[idx] - s_q[idx];
    }
    let k0_t_mat = faer::Mat::from_fn(d, r, |i, j| k0_raw[j * d + i]);
    let q_orth = thin_qr_q_seq(&k0_t_mat);
    let mut k0_orth = vec![0.0_f64; r * d];
    for i in 0..r {
        for j in 0..d {
            let val = q_orth[(j, i)];
            if !val.is_finite() {
                return Some((db_t, false, sd_before.clone(), sd_before));
            }
            k0_orth[i * d + j] = val;
        }
    }

    Some((k0_orth, true, sd_before, sd_after))
}

#[allow(clippy::cast_precision_loss)]
fn driver_score_sds_from_y(
    y: &[f64],
    p_tr: &[f64],
    child_ranks: &[usize],
    t_len: usize,
    n_q: usize,
) -> Vec<f64> {
    let n_children: usize = child_ranks.iter().sum();
    let mut sds = Vec::with_capacity(child_ranks.len());
    let mut cursor = 0_usize;
    for (k, &nk) in child_ranks.iter().enumerate() {
        let mut vals = Vec::with_capacity(t_len);
        for row in 0..t_len {
            let mut dot_kw = 0.0_f64;
            for j in cursor..cursor + nk {
                dot_kw += y[row * n_q + j] * p_tr[row * n_q + j];
            }
            vals.push((nk as f64) + y[row * n_q + n_children + k] + dot_kw);
        }
        let mean: f64 = vals.iter().sum::<f64>() / (t_len as f64);
        let var: f64 = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (t_len as f64);
        sds.push(var.sqrt());
        cursor += nk;
    }
    sds
}

#[allow(clippy::cast_precision_loss)]
fn driver_score_energy(
    b_mat: &[f64],
    q_raw: &[f64],
    d_q: &[f64],
    child_ranks: &[usize],
    draws: &[&[f64]],
    grads: &[&[f64]],
    d: usize,
) -> f64 {
    let n_children: usize = child_ranks.iter().sum();
    let n_q = n_children + child_ranks.len();
    let t_len = draws.len().min(256);
    if t_len < 4 {
        return f64::INFINITY;
    }
    let mut dq = vec![0.0_f64; d * n_q];
    for i in 0..d {
        dq[i * n_q..(i + 1) * n_q].copy_from_slice(&b_mat[i * d..i * d + n_q]);
    }
    let mut z_tr = vec![0.0_f64; t_len * d];
    let mut g_tr = vec![0.0_f64; t_len * d];
    for row in 0..t_len {
        let idx = row * draws.len() / t_len;
        z_tr[row * d..(row + 1) * d].copy_from_slice(draws[idx]);
        g_tr[row * d..(row + 1) * d].copy_from_slice(grads[idx]);
    }
    let mut p_tr = matmul_t(&z_tr, q_raw, t_len, d, n_q);
    for row in 0..t_len {
        for j in 0..n_q {
            p_tr[row * n_q + j] -= d_q[j];
        }
    }
    let y = matmul(&g_tr, &dq, t_len, d, n_q);
    let sds = driver_score_sds_from_y(&y, &p_tr, child_ranks, t_len, n_q);
    sds.iter().map(|s| s * s).sum()
}

/// Fix the orthogonal gauge inside every child block `C_k` and complement block `K_0` using the
/// affine-invariant reference Hessian `M_b`: for block columns `D_k` of `B = F^{-1}`, diagonalize
/// `H_k = D_k^T M_b D_k = Q_k Lambda_k Q_k^T` and replace `C_k <- Q_k^T C_k`, `d_k <- Q_k^T d_k`.
///
/// Returns an affine-invariant initial inverse-mass diagonal in the aligned `u`-coordinates.
#[allow(clippy::cast_precision_loss)]
fn align_blocks_with_metric(
    f_mat: &mut [f64],
    d_off: &mut [f64],
    b_mat: &[f64],
    child_ranks: &[usize],
    mb: &[f64],
    d: usize,
) -> Vec<f64> {
    let mut init_inv_mass = vec![1.0_f64; d];
    let n_children: usize = child_ranks.iter().sum();
    let n_drivers = child_ranks.len();
    let n_q = n_children + n_drivers;
    let r_comp = d - n_q;

    let mut rotate_block = |start: usize, m: usize, clamp_hi: f64| {
        if m == 0 {
            return;
        }
        // Extract D_blk (d x m) from columns `start .. start + m` of B.
        let mut d_blk = vec![0.0_f64; d * m];
        for i in 0..d {
            d_blk[i * m..(i + 1) * m].copy_from_slice(&b_mat[i * d + start..i * d + start + m]);
        }
        let mb_d = matmul(mb, &d_blk, d, d, m);
        let d_blk_t = transpose_flat(&d_blk, d, m);
        let mut h_blk = matmul(&d_blk_t, &mb_d, m, d, m);
        for i in 0..m {
            for j in i + 1..m {
                let avg = 0.5 * (h_blk[i * m + j] + h_blk[j * m + i]);
                h_blk[i * m + j] = avg;
                h_blk[j * m + i] = avg;
            }
        }
        if !h_blk.iter().all(|v| v.is_finite()) {
            return;
        }
        if m == 1 {
            init_inv_mass[start] = (1.0 / h_blk[0].max(1e-2)).clamp(0.02, clamp_hi);
            return;
        }
        let (vals, q_mat) = linalg::sym_eig(&h_blk, m);
        if !vals.iter().all(|v| v.is_finite()) || !q_mat.iter().all(|v| v.is_finite()) {
            return;
        }
        let q_t = transpose_flat(&q_mat, m, m);
        let c_old = &f_mat[start * d..(start + m) * d];
        let c_new = matmul(&q_t, c_old, m, m, d);
        let d_new = linalg::matvec(&q_t, m, m, &d_off[start..start + m]);
        if c_new.iter().all(|v| v.is_finite()) && d_new.iter().all(|v| v.is_finite()) {
            f_mat[start * d..(start + m) * d].copy_from_slice(&c_new);
            d_off[start..start + m].copy_from_slice(&d_new);
            for j in 0..m {
                init_inv_mass[start + j] = (1.0 / vals[j].max(1e-2)).clamp(0.02, clamp_hi);
            }
        }
    };

    let mut cursor = 0_usize;
    for &nk in child_ranks {
        rotate_block(cursor, nk, 2.0);
        cursor += nk;
    }
    if r_comp > 0 {
        rotate_block(n_q, r_comp, 4.0);
    }
    drop(rotate_block);
    // Drivers have O(1) log-scale typical-set variation after non-centering.
    for k in 0..n_drivers {
        init_inv_mass[n_children + k] = 0.5;
    }
    init_inv_mass
}

/// Apply within-block orthogonal rotations `Q_k^T` diagonalizing the Stage-2 empirical Fisher
/// `F_k = (1/T) G_k^T G_k` for each child block and complement block.
#[allow(clippy::cast_precision_loss)]
fn align_blocks_with_empirical_fisher(
    f_mat: &mut [f64],
    d_off: &mut [f64],
    grads_u: &[Vec<f64>],
    child_ranks: &[usize],
    n_q: usize,
    d: usize,
) {
    let t_len = grads_u.len();
    if t_len < 16 {
        return;
    }
    let inv_t = 1.0 / (t_len as f64);
    let mut rotate_block = |start: usize, m: usize| {
        if m < 2 {
            return;
        }
        let mut g_blk = vec![0.0_f64; t_len * m];
        for (row, g) in grads_u.iter().enumerate() {
            g_blk[row * m..(row + 1) * m].copy_from_slice(&g[start..start + m]);
        }
        let g_blk_t = transpose_flat(&g_blk, t_len, m);
        let mut f_blk = matmul(&g_blk_t, &g_blk, m, t_len, m);
        for v in &mut f_blk {
            *v *= inv_t;
        }
        for i in 0..m {
            for j in i + 1..m {
                let avg = 0.5 * (f_blk[i * m + j] + f_blk[j * m + i]);
                f_blk[i * m + j] = avg;
                f_blk[j * m + i] = avg;
            }
        }
        if !f_blk.iter().all(|v| v.is_finite()) {
            return;
        }
        let (_, q_mat) = linalg::sym_eig(&f_blk, m);
        if !q_mat.iter().all(|v| v.is_finite()) {
            return;
        }
        let q_t = transpose_flat(&q_mat, m, m);
        let c_old = &f_mat[start * d..(start + m) * d];
        let c_new = matmul(&q_t, c_old, m, m, d);
        let d_new = linalg::matvec(&q_t, m, m, &d_off[start..start + m]);
        if c_new.iter().all(|v| v.is_finite()) && d_new.iter().all(|v| v.is_finite()) {
            f_mat[start * d..(start + m) * d].copy_from_slice(&c_new);
            d_off[start..start + m].copy_from_slice(&d_new);
        }
    };

    let mut cursor = 0_usize;
    for &nk in child_ranks {
        rotate_block(cursor, nk);
        cursor += nk;
    }
    if d > n_q {
        rotate_block(n_q, d - n_q);
    }
}

/// Sum of `ln(E[g_j^2])` over child and complement coordinates; strictly decreases under orthogonal
/// block rotations whenever within-block Fisher correlations are removed (Hadamard's inequality).
#[allow(clippy::cast_precision_loss)]
fn block_fisher_log_diag_sum(
    grads_u: &[Vec<f64>],
    child_ranks: &[usize],
    n_q: usize,
    d: usize,
) -> f64 {
    let t_len = grads_u.len();
    if t_len == 0 {
        return 0.0;
    }
    let inv_t = 1.0 / (t_len as f64);
    let n_children: usize = child_ranks.iter().sum();
    let mut sum = 0.0_f64;
    for j in (0..n_children).chain(n_q..d) {
        let msq: f64 = grads_u.iter().map(|g| g[j] * g[j]).sum::<f64>() * inv_t;
        sum += msq.max(1e-18).ln();
    }
    sum
}

/// Map target-space `(positions_x, grads_x)` into a candidate transport's `(u, grad_u)` space
/// with zero target evaluations.
fn remap_histories_to_transport(
    transport: &NeckPencilTransport,
    positions_x: &[Vec<f64>],
    grads_x: &[Vec<f64>],
) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let d = transport.dim;
    let mut u_out = Vec::with_capacity(positions_x.len());
    let mut gu_out = Vec::with_capacity(positions_x.len());
    for (x, gx) in positions_x.iter().zip(grads_x) {
        let u = transport.inverse(x);
        let mut gu = vec![0.0_f64; d];
        transport.pullback_grad_into(&u, gx, &mut gu);
        if !u.iter().all(|v| v.is_finite()) || !gu.iter().all(|v| v.is_finite()) {
            return None;
        }
        u_out.push(u);
        gu_out.push(gu);
    }
    Some((u_out, gu_out))
}

/// Verify exact multi-driver independence at a joint deep-neck point `z_all = z0 + sum_i s_i v_i`
/// using exact dual block columns `dir = D_k u` (`C_j dir = 0` for `j != k`, `a_i^T dir = 0`).
///
/// For any true independent multi-driver funnel `-(1/2) sum_k exp(-2 a_k^T z) ||C_k z - d_k||^2`,
/// every block satisfies `obs_curv / pred_curv ≈ 1.0`. For coupled LKJ / sum-of-exponential
/// priors (`0.5 * (exp(-2 log_s) + exp(-2 (log_s ± eta)))`), at least one coupled block satisfies
/// `obs_curv / pred_curv >= 1 + exp(|2 eta|) >= 2.0` and is rejected cleanly.
#[allow(clippy::too_many_arguments)]
fn verify_joint_neck_independence(
    transport: &NeckPencilTransport,
    blocks: &[ChildBlock],
    z0: &[f64],
    cfg: &NeckPencilConfig,
    rng: &mut Substream,
    eval: &(dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync),
) -> bool {
    let d = transport.dim;
    let k_n = blocks.len();
    if k_n < 2 {
        return true;
    }

    // Find the deepest safe simultaneous neck scaling in {1.0, 0.75, 0.5}.
    let mut z_all_opt: Option<Vec<f64>> = None;
    for &scale in &[1.0_f64, 0.75, 0.5] {
        let mut z_cand = z0.to_vec();
        for blk in blocks {
            let s_i = ((blk.s_neck + 1.0).min(-3.0)) * scale;
            simd::axpy(&mut z_cand, s_i, &blk.v);
        }
        if let Some((_, g)) = eval(&z_cand) {
            let gn = l2_norm(&g);
            if gn.is_finite() && gn <= cfg.max_grad_norm {
                z_all_opt = Some(z_cand);
                break;
            }
        }
    }
    let Some(z_all) = z_all_opt else {
        return false;
    };

    let mut offset = 0_usize;
    for (k, &nk) in transport.child_ranks.iter().enumerate() {
        // Random unit vector u in R^{nk} -> dir = D_k u (normalized).
        let mut u_vec: Vec<f64> = (0..nk).map(|_| rng.normal_f64()).collect();
        let u_norm = l2_norm(&u_vec);
        if !u_norm.is_finite() || u_norm <= 1e-12 {
            return false;
        }
        for v in &mut u_vec {
            *v /= u_norm;
        }
        let mut dir = vec![0.0_f64; d];
        for i in 0..d {
            let row_slice = &transport.b_mat[i * d + offset..i * d + offset + nk];
            dir[i] = simd::dot(row_slice, &u_vec);
        }
        let d_norm = l2_norm(&dir);
        if !d_norm.is_finite() || d_norm <= 1e-12 {
            return false;
        }
        for v in &mut dir {
            *v /= d_norm;
        }

        // Exact predicted curvature along `dir`: `||C_k^{scaled} dir||^2 = 1 / d_norm^2`,
        // scaled by `exp(-2 (a_k^T z_all - l_{0,k}))`.
        let tk = simd::dot(&blocks[k].a, &z_all) - transport.d_off[transport.n_children + k];
        let pred_curv = (-2.0 * tk).exp() / (d_norm * d_norm);
        if !pred_curv.is_finite() || pred_curv <= 1e-12 {
            return false;
        }
        let h_step = (1e-4 / pred_curv.sqrt()).clamp(1e-7, 1e-3);
        let zp: Vec<f64> = (0..d).map(|j| z_all[j] + h_step * dir[j]).collect();
        let zm: Vec<f64> = (0..d).map(|j| z_all[j] - h_step * dir[j]).collect();
        let (Some((_, gp)), Some((_, gm))) = (eval(&zp), eval(&zm)) else {
            return false;
        };
        let mut dg = vec![0.0_f64; d];
        for j in 0..d {
            dg[j] = (gp[j] - gm[j]) / (2.0 * h_step);
        }
        let obs_curv = -simd::dot(&dir, &dg);
        if !obs_curv.is_finite() || obs_curv <= 0.0 {
            return false;
        }
        let ratio = obs_curv / pred_curv;
        if !(0.70..=1.45).contains(&ratio) {
            return false;
        }
        offset += nk;
    }

    true
}

/// Strict floating-point round-trip invertibility + directional finite-difference VJP pullback
/// verification across typical-set, saturation-junction, and deep-tail points.
fn verify_numerical_invariants(transport: &NeckPencilTransport, rng: &mut Substream) -> (f64, f64) {
    let d = transport.dim;
    let b = transport.bound_log_scale;
    let test_ts = [0.0_f64, 1.5, -1.5, 0.75 * b, -0.75 * b, 1.3 * b, -1.3 * b];

    let mut max_rt = 0.0_f64;
    let mut max_vjp = 0.0_f64;
    let mut x_buf = vec![0.0_f64; d];
    let mut u_rec = vec![0.0_f64; d];
    let mut x_rec = vec![0.0_f64; d];
    let mut gu = vec![0.0_f64; d];

    for &t_val in &test_ts {
        let mut u: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 0.5).collect();
        for k in 0..transport.n_drivers() {
            u[transport.n_children + k] = t_val;
        }
        let ld = transport.forward_into(&u, &mut x_buf);
        if !ld.is_finite() || !x_buf.iter().all(|v| v.is_finite()) {
            return (f64::INFINITY, f64::INFINITY);
        }
        transport.inverse_into(&x_buf, &mut u_rec);
        let rt1 = l2_diff(&u, &u_rec) / (1.0 + l2_norm(&u));
        let _ = transport.forward_into(&u_rec, &mut x_rec);
        let rt2 = l2_diff(&x_buf, &x_rec) / (1.0 + l2_norm(&x_buf));
        max_rt = max_rt.max(rt1).max(rt2);

        // Directional finite-difference check of `phi(u) = gx^T T(u) + ln|det DT(u)|`.
        let gx: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        transport.pullback_grad_into(&u, &gx, &mut gu);
        if !gu.iter().all(|v| v.is_finite()) {
            return (f64::INFINITY, f64::INFINITY);
        }
        let mut dir: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let dn = l2_norm(&dir).max(1e-12);
        for v in &mut dir {
            *v /= dn;
        }
        let h = 1e-6 * (1.0 + t_val.abs());
        let up: Vec<f64> = (0..d).map(|i| u[i] + h * dir[i]).collect();
        let um: Vec<f64> = (0..d).map(|i| u[i] - h * dir[i]).collect();
        let mut xp = vec![0.0_f64; d];
        let mut xm = vec![0.0_f64; d];
        let ldp = transport.forward_into(&up, &mut xp);
        let ldm = transport.forward_into(&um, &mut xm);
        let fp = simd::dot(&gx, &xp) + ldp;
        let fm = simd::dot(&gx, &xm) + ldm;
        let fd_dir = (fp - fm) / (2.0 * h);
        let an_dir = simd::dot(&gu, &dir);
        let rel = (an_dir - fd_dir).abs() / (1.0 + fd_dir.abs());
        max_vjp = max_vjp.max(rel);
    }

    (max_rt, max_vjp)
}

// ============================================================================
// Small Dense Linear Algebra & Statistics Helpers (`faer` + SIMD)
// ============================================================================

fn l2_norm(v: &[f64]) -> f64 {
    simd::dot(v, v).sqrt()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[allow(clippy::cast_precision_loss)]
fn coord_fd_scales(draws: &[&[f64]], d: usize) -> Vec<f64> {
    let n = draws.len() as f64;
    let mut mean = vec![0.0_f64; d];
    for x in draws {
        for j in 0..d {
            mean[j] += x[j];
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mut scales = vec![1.0_f64; d];
    for j in 0..d {
        let var: f64 = draws
            .iter()
            .map(|x| {
                let diff = x[j] - mean[j];
                diff * diff
            })
            .sum::<f64>()
            / n;
        let sd = var.sqrt();
        scales[j] = if sd.is_finite() && sd > 1e-4 {
            sd.clamp(1e-3, 1e3)
        } else {
            1.0
        };
    }
    scales
}

fn transpose_flat(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

fn matmul(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 4096 {
        let a_ref = faer::MatRef::from_row_major_slice(a, rows, inner);
        let b_ref = faer::MatRef::from_row_major_slice(b, inner, cols);
        let out_mut = faer::MatMut::from_row_major_slice_mut(&mut out, rows, cols);
        faer::linalg::matmul::matmul(
            out_mut,
            faer::Accum::Replace,
            a_ref,
            b_ref,
            1.0,
            faer::Par::Seq,
        );
        return out;
    }
    for (row, ar) in out.chunks_exact_mut(cols).zip(a.chunks_exact(inner)) {
        for (&v, br) in ar.iter().zip(b.chunks_exact(cols)) {
            simd::axpy(row, v, br);
        }
    }
    out
}

fn matmul_t(a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    if rows == 0 || inner == 0 || cols == 0 {
        return out;
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 4096 {
        let a_ref = faer::MatRef::from_row_major_slice(a, rows, inner);
        let b_ref = faer::MatRef::from_row_major_slice(b, cols, inner);
        let out_mut = faer::MatMut::from_row_major_slice_mut(&mut out, rows, cols);
        faer::linalg::matmul::matmul(
            out_mut,
            faer::Accum::Replace,
            a_ref,
            b_ref.transpose(),
            1.0,
            faer::Par::Seq,
        );
        return out;
    }
    for (row, ar) in out.chunks_exact_mut(cols).zip(a.chunks_exact(inner)) {
        simd::gemv_row_major(b, cols, inner, ar, row);
    }
    out
}

/// Partial-pivoting LU inverse and `ln|det A|` via `faer` (`Par::Seq`).
fn lu_inverse_and_logdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    if n == 0 {
        return Some((Vec::new(), 0.0));
    }
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut mat = faer::Mat::from_fn(n, n, |i, j| a[i * n + j]);
    let mut perm = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let factor_req = lu_in_place_scratch::<usize, f64>(n, n, Par::Seq, Spec::default());
    let inv_req = lu_inverse_scratch::<usize, f64>(n, Par::Seq);
    let mut mem = MemBuffer::new(factor_req.or(inv_req));
    let (_, row_perm) = lu_in_place(
        mat.as_mut(),
        &mut perm,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    let mut log_abs_det = 0.0_f64;
    for i in 0..n {
        let piv = mat[(i, i)].abs();
        if !piv.is_finite() || piv <= 1e-15 {
            return None;
        }
        log_abs_det += piv.ln();
    }
    let mut inv_mat = Mat::<f64>::zeros(n, n);
    lu_inverse(
        inv_mat.as_mut(),
        mat.as_ref(),
        mat.as_ref(),
        row_perm,
        Par::Seq,
        MemStack::new(&mut mem),
    );
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = inv_mat[(i, j)];
            if !v.is_finite() {
                return None;
            }
            inv[i * n + j] = v;
        }
    }
    Some((inv, log_abs_det))
}

// ============================================================================
// Unit & Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic salted 2-driver BNN-style hierarchical funnel:
    ///   w1 ~ N(0, exp(2 l1) I_{n1}), w2 ~ N(0, exp(2 l2) I_{n2}),
    ///   b ~ N(0, I_{nb}), l1, l2 ~ N(0, 1),
    ///   plus nonlinear tanh-like likelihood coupling (w1, w2, b),
    ///   observed under a non-orthogonal affine salt `u = A z + shift`.
    struct SaltedTwoDriverBnn {
        dim: usize,
        n1: usize,
        n2: usize,
        nb: usize,
        a_salt: Vec<f64>,
        a_salt_t: Vec<f64>,
        a_inv: Vec<f64>,
        shift: Vec<f64>,
        /// Design matrix `X` (`n_obs x n1`) and output weights `y` for likelihood coupling.
        x_feat: Vec<f64>,
        b_mix: Vec<f64>,
        n_obs: usize,
    }

    impl SaltedTwoDriverBnn {
        fn new(n1: usize, n2: usize, nb: usize, seed: u64) -> Self {
            let dim = n1 + n2 + nb + 2;
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x7E57_0001, 0);
            // Random non-orthogonal invertible salt: Q * diag(exp(U(-0.5, 0.5))) + small shear.
            let raw = faer::Mat::from_fn(dim, dim, |_, _| rng.normal_f64());
            let q = raw.qr().compute_thin_Q();
            let mut a_salt = vec![0.0_f64; dim * dim];
            let scales: Vec<f64> = (0..dim).map(|_| (rng.normal_f64() * 0.25).exp()).collect();
            for i in 0..dim {
                for j in 0..dim {
                    a_salt[i * dim + j] = q[(i, j)] * scales[j];
                }
            }
            // Add non-orthogonal shear between biases and weights to stress-test complement recovery!
            let b_start = n1 + n2;
            for bi in 0..nb {
                for wj in 0..n2 {
                    a_salt[(b_start + bi) * dim + n1 + wj] += 0.15 * rng.normal_f64();
                }
            }
            let a_salt_t = transpose_flat(&a_salt, dim, dim);
            let (a_inv, _) = lu_inverse_and_logdet(&a_salt, dim).expect("invertible salt");
            let shift: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 0.3).collect();

            let n_obs = 16;
            let x_feat: Vec<f64> = (0..n_obs * (n1 + n2))
                .map(|_| rng.normal_f64() * 0.2)
                .collect();
            let b_mix: Vec<f64> = (0..n_obs * nb).map(|_| rng.normal_f64() * 0.5).collect();

            Self {
                dim,
                n1,
                n2,
                nb,
                a_salt,
                a_salt_t,
                a_inv,
                shift,
                x_feat,
                b_mix,
                n_obs,
            }
        }

        #[allow(clippy::cast_precision_loss)]
        fn eval_u(&self, u: &[f64]) -> (f64, Vec<f64>) {
            let d = self.dim;
            let b_start = self.n1 + self.n2;
            let l1_idx = b_start + self.nb;
            let l2_idx = l1_idx + 1;
            let l1 = u[l1_idx];
            let l2 = u[l2_idx];
            let p1 = (-2.0 * l1).exp();
            let p2 = (-2.0 * l2).exp();

            let mut lp = 0.0_f64;
            let mut g = vec![0.0_f64; d];

            // Child priors: w_k ~ N(0, exp(2 l_k) I_{n_k}).
            let mut q1 = 0.0_f64;
            for j in 0..self.n1 {
                q1 += u[j] * u[j];
                g[j] -= p1 * u[j];
            }
            lp += -0.5 * p1 * q1 - (self.n1 as f64) * l1;
            g[l1_idx] += p1 * q1 - (self.n1 as f64);

            let mut q2 = 0.0_f64;
            for j in self.n1..self.n1 + self.n2 {
                q2 += u[j] * u[j];
                g[j] -= p2 * u[j];
            }
            lp += -0.5 * p2 * q2 - (self.n2 as f64) * l2;
            g[l2_idx] += p2 * q2 - (self.n2 as f64);

            // Bias prior: b ~ N(0, I_{nb}).
            for j in b_start..b_start + self.nb {
                lp -= 0.5 * u[j] * u[j];
                g[j] -= u[j];
            }
            // Driver priors: l1, l2 ~ N(0, 1).
            lp -= 0.5 * (l1 * l1 + l2 * l2);
            g[l1_idx] -= l1;
            g[l2_idx] -= l2;

            // Bounded-growth tanh likelihood coupling (w1, w2, b) with stiff bias wall.
            for o in 0..self.n_obs {
                let mut eta = 0.0_f64;
                let xrow = &self.x_feat[o * (self.n1 + self.n2)..(o + 1) * (self.n1 + self.n2)];
                for j in 0..self.n1 + self.n2 {
                    eta += xrow[j] * u[j];
                }
                let brow = &self.b_mix[o * self.nb..(o + 1) * self.nb];
                for j in 0..self.nb {
                    eta += 4.0 * brow[j] * u[b_start + j];
                }
                let th = eta.tanh();
                let target_y = if o % 2 == 0 { 0.5 } else { -0.5 };
                let err = th - target_y;
                lp -= 2.0 * err * err;
                let d_eta = -4.0 * err * (1.0 - th * th);
                for j in 0..self.n1 + self.n2 {
                    g[j] += d_eta * xrow[j];
                }
                for j in 0..self.nb {
                    g[b_start + j] += d_eta * 4.0 * brow[j];
                }
            }
            (lp, g)
        }

        fn eval_z(&self, z: &[f64]) -> Option<(f64, Vec<f64>)> {
            let mut u = linalg::matvec(&self.a_salt, self.dim, self.dim, z);
            for i in 0..self.dim {
                u[i] += self.shift[i];
            }
            let (lp, gu) = self.eval_u(&u);
            if !lp.is_finite() {
                return None;
            }
            let gz = linalg::matvec(&self.a_salt_t, self.dim, self.dim, &gu);
            if !gz.iter().all(|v| v.is_finite()) {
                return None;
            }
            Some((lp, gz))
        }

        /// Simulate rough centered warmup draws (narrowly exploring around prior typical set).
        fn centered_warmup_draws(&self, n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x7E57_0002, 0);
            let mut zs = Vec::with_capacity(n);
            let mut gs = Vec::with_capacity(n);
            let b_start = self.n1 + self.n2;
            for i in 0..n {
                // Simulate 4 chains with slightly different driver levels.
                let chain = i % 4;
                let l1_base = -0.3 + 0.25 * (chain as f64);
                let l2_base = 0.2 - 0.25 * (chain as f64);
                let l1 = l1_base + 0.15 * rng.normal_f64();
                let l2 = l2_base + 0.15 * rng.normal_f64();
                let mut u = vec![0.0_f64; self.dim];
                for j in 0..self.n1 {
                    u[j] = l1.exp() * rng.normal_f64();
                }
                for j in self.n1..self.n1 + self.n2 {
                    u[j] = l2.exp() * rng.normal_f64();
                }
                for j in b_start..b_start + self.nb {
                    u[j] = 0.1 * rng.normal_f64();
                }
                u[b_start + self.nb] = l1;
                u[b_start + self.nb + 1] = l2;
                let shifted: Vec<f64> = (0..self.dim).map(|j| u[j] - self.shift[j]).collect();
                let z = linalg::matvec(&self.a_inv, self.dim, self.dim, &shifted);
                let (_, g) = self.eval_z(&z).expect("finite draw");
                zs.push(z);
                gs.push(g);
            }
            (zs, gs)
        }
    }

    #[test]
    fn vjp_and_roundtrip_parity_across_tails_and_saturation_junctions() {
        let model = SaltedTwoDriverBnn::new(20, 10, 4, 0x1111);
        let (zs, gs) = model.centered_warmup_draws(64, 0x2222);
        let (opt, diag) = NeckPencilTransport::discover_and_fit(&zs, &gs, &|z| model.eval_z(z));
        let transport = opt.unwrap_or_else(|| panic!("expected active transport: {diag:?}"));
        assert!(diag.active);
        assert_eq!(transport.n_drivers(), 2, "diag={diag:?}");
        assert_eq!(transport.child_ranks(), &[20, 10]);
        assert_eq!(diag.complement_dim, 4);

        // Verify tight FD VJP parity (<= 1e-9) and exact round-trip across +/- tails and junctions.
        let b = NECK_MAX_LOG_SCALE;
        let test_ts = [
            0.0,
            2.0,
            -2.0,
            0.75 * b - 1e-4,
            0.75 * b,
            0.75 * b + 1e-4,
            -0.75 * b,
            1.5 * b,
            -1.5 * b,
            50.0,
            -50.0,
        ];
        let mut rng = Substream::new(0x3333, PhaseDomain::Pilot, 0x7E57_0003, 0);
        let d = transport.dim();
        for &tv in &test_ts {
            let mut u: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            u[transport.n_children()] = tv;
            u[transport.n_children() + 1] = tv;

            let (x, ld) = transport.forward(&u);
            assert!(ld.is_finite() && x.iter().all(|v| v.is_finite()));
            let u_back = transport.inverse(&x);
            let rt_err = l2_diff(&u, &u_back) / (1.0 + l2_norm(&u));
            assert!(
                rt_err < 1e-11,
                "round-trip failed at t={tv}: err={rt_err:.3e}"
            );

            // Full component-wise FD VJP check. On linear coordinates (children + complement),
            // `T(u)` is exactly affine so `h = 1e-4` eliminates cancellation at large `exp(t)`;
            // on nonlinear driver coordinates, `h = 1e-6 * (1 + |t|)` achieves <= 1e-9 parity.
            let gx: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let mut gu = vec![0.0_f64; d];
            transport.pullback_grad_into(&u, &gx, &mut gu);
            let drv_lo = transport.n_children();
            let drv_hi = drv_lo + transport.n_drivers();
            for idx in 0..d {
                let is_driver = (drv_lo..drv_hi).contains(&idx);
                // Richardson-extrapolated central difference on nonlinear driver coordinates
                // eliminates O(h^2) truncation while keeping h large enough to avoid f64 cancellation
                // even at exp(phi(t)) ~ 8000 in the deep tails.
                let central_diff = |step: f64| -> f64 {
                    let mut up = u.clone();
                    let mut um = u.clone();
                    up[idx] += step;
                    um[idx] -= step;
                    let (xp, ldp) = transport.forward(&up);
                    let (xm, ldm) = transport.forward(&um);
                    let dx: Vec<f64> = (0..d).map(|i| xp[i] - xm[i]).collect();
                    (simd::dot(&gx, &dx) + (ldp - ldm)) / (2.0 * step)
                };
                let fd = if is_driver {
                    // Use larger step in the saturated wing (|t| > 1.0 * B) where exp(phi(t)) ~ 8000
                    // dominates f64 roundoff, while staying tightly local near the 0.75*B junction.
                    let step = if tv.abs() > 2.0 * b {
                        1e-2
                    } else if tv.abs() > b {
                        5e-4
                    } else {
                        1e-5
                    };
                    let d1 = central_diff(step);
                    let d2 = central_diff(2.0 * step);
                    (4.0 * d1 - d2) / 3.0
                } else {
                    central_diff(1e-2)
                };
                let err = (gu[idx] - fd).abs() / (1.0 + fd.abs());
                assert!(
                    err <= 1e-9,
                    "VJP mismatch at t={tv} coord={idx}: an={} fd={} err={err:.3e}",
                    gu[idx],
                    fd
                );
            }
        }
    }

    #[test]
    fn salted_two_driver_bnn_recovers_exact_blocks_and_reduces_driver_stiffness() {
        let model = SaltedTwoDriverBnn::new(24, 12, 4, 0xABCD_1234);
        let (zs, gs) = model.centered_warmup_draws(120, 0xABCD_5678);
        let (opt, diag) = NeckPencilTransport::discover_and_fit(&zs, &gs, &|z| model.eval_z(z));
        let transport = opt.unwrap_or_else(|| panic!("expected active transport: {diag:?}"));
        assert!(diag.active, "diag={diag:?}");
        assert_eq!(transport.n_drivers(), 2);
        assert_eq!(transport.child_ranks(), &[24, 12]);
        assert!(
            diag.complement_shear_applied,
            "expected complement shear to activate"
        );

        // Verify pulled-back density matches original target density + log_det identically.
        let mut rng = Substream::new(0x9999, PhaseDomain::Pilot, 0x7E57_0004, 0);
        let d = transport.dim();
        let u: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 0.5).collect();
        let (x, ld) = transport.forward(&u);
        let (lp_x, gx) = model.eval_z(&x).expect("eval x");
        let mut gu = vec![0.0_f64; d];
        transport.pullback_grad_into(&u, &gx, &mut gu);

        let mut dir: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let dn = l2_norm(&dir);
        for v in &mut dir {
            *v /= dn;
        }
        let h = 1e-6;
        let up: Vec<f64> = (0..d).map(|i| u[i] + h * dir[i]).collect();
        let um: Vec<f64> = (0..d).map(|i| u[i] - h * dir[i]).collect();
        let (xp, ldp) = transport.forward(&up);
        let (xm, ldm) = transport.forward(&um);
        let fp = model.eval_z(&xp).unwrap().0 + ldp;
        let fm = model.eval_z(&xm).unwrap().0 + ldm;
        let fd = (fp - fm) / (2.0 * h);
        let an = simd::dot(&gu, &dir);
        assert!(
            (an - fd).abs() / (1.0 + fd.abs()) < 1e-8,
            "pulled-back target grad mismatch: lp_x+ld={} an={an} fd={fd}",
            lp_x + ld
        );
    }

    #[test]
    fn fast_rejection_on_non_funnel_gaussian_logistic_and_curved_targets() {
        let d = 32_usize;
        let mut rng = Substream::new(0xDEAD_BEEF, PhaseDomain::Pilot, 0x7E57_0005, 0);
        let draws: Vec<Vec<f64>> = (0..40)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();

        // 1. Ill-conditioned correlated Gaussian: must reject in prescreen (< 80 probes, 0 Hessians).
        let scales: Vec<f64> = (0..d)
            .map(|j| 10.0_f64.powf(4.0 * (j as f64) / (d as f64)))
            .collect();
        let eval_gauss = |x: &[f64]| -> Option<(f64, Vec<f64>)> {
            let mut lp = 0.0;
            let mut g = vec![0.0; d];
            for j in 0..d {
                lp -= 0.5 * scales[j] * x[j] * x[j];
                g[j] = -scales[j] * x[j];
            }
            Some((lp, g))
        };
        let grads_g: Vec<Vec<f64>> = draws.iter().map(|z| eval_gauss(z).unwrap().1).collect();
        let (opt_g, diag_g) = NeckPencilTransport::discover_and_fit(&draws, &grads_g, &eval_gauss);
        assert!(opt_g.is_none(), "must reject Gaussian: {diag_g:?}");
        assert!(
            diag_g.probes_used < 100,
            "Gaussian should reject in cheap pre-screen, used {} probes",
            diag_g.probes_used
        );

        // 2. Logistic regression with Gaussian prior: must reject in prescreen (< 100 probes).
        let eval_logistic = |x: &[f64]| -> Option<(f64, Vec<f64>)> {
            let mut lp = 0.0;
            let mut g = vec![0.0; d];
            for j in 0..d {
                lp -= 0.5 * x[j] * x[j];
                g[j] = -x[j];
            }
            let eta: f64 = x
                .iter()
                .enumerate()
                .map(|(j, &v)| if j % 2 == 0 { v } else { -v })
                .sum();
            let sig = 1.0 / (1.0 + (-eta).exp());
            lp -= (1.0 + eta.exp()).ln();
            for j in 0..d {
                let s = if j % 2 == 0 { 1.0 } else { -1.0 };
                g[j] -= s * sig;
            }
            Some((lp, g))
        };
        let grads_l: Vec<Vec<f64>> = draws.iter().map(|z| eval_logistic(z).unwrap().1).collect();
        let (opt_l, diag_l) =
            NeckPencilTransport::discover_and_fit(&draws, &grads_l, &eval_logistic);
        assert!(opt_l.is_none(), "must reject logistic: {diag_l:?}");
        assert!(
            diag_l.probes_used < 100,
            "logistic should reject in cheap pre-screen, used {} probes",
            diag_l.probes_used
        );

        // 3. Rosenbrock / curved non-funnel target: must reject cleanly.
        let eval_curved = |x: &[f64]| -> Option<(f64, Vec<f64>)> {
            let mut lp = 0.0;
            let mut g = vec![0.0; d];
            for j in 0..d - 1 {
                let r = x[j + 1] - x[j] * x[j];
                lp -= 0.5 * (10.0 * r * r + (1.0 - x[j]).powi(2));
                g[j] += 20.0 * r * x[j] + (1.0 - x[j]);
                g[j + 1] -= 10.0 * r;
            }
            Some((lp, g))
        };
        let grads_c: Vec<Vec<f64>> = draws.iter().map(|z| eval_curved(z).unwrap().1).collect();
        let (opt_c, diag_c) = NeckPencilTransport::discover_and_fit(&draws, &grads_c, &eval_curved);
        assert!(opt_c.is_none(), "must reject curved Rosenbrock: {diag_c:?}");
    }

    #[test]
    fn salted_two_driver_bnn_end_to_end_adaptive_walnuts_rhat() {
        use crate::cascade::engine::{CascadeConfig, run_cascade};
        use crate::target::Target;
        use numenomics_diag::rhat::rank_split_rhat;

        // 72D (> 64 engine gate!) salted 2-driver BNN-style funnel: n1=40, n2=24, nb=6, K=2.
        struct TargetAdapter(SaltedTwoDriverBnn);
        impl Target for TargetAdapter {
            fn dim(&self) -> usize {
                self.0.dim
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.eval_z(x).map_or(f64::NEG_INFINITY, |(lp, _)| lp)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                if let Some((lp, g)) = self.0.eval_z(x) {
                    grad.copy_from_slice(&g);
                    lp
                } else {
                    grad.fill(0.0);
                    f64::NEG_INFINITY
                }
            }
        }

        // Verify that running real centered Stage-1 NUTS warmup on a salted 2-driver BNN-style
        // funnel produces draws from which NeckPencilTransport recovers BOTH drivers and samples
        // with R-hat < 1.05 on both drivers!
        let model = SaltedTwoDriverBnn::new(24, 12, 4, 0xBEEF_4242);
        let target = TargetAdapter(model);
        let d = target.dim();
        assert_eq!(d, 42);

        // The worse R-hat of the two drivers for one pair of seeds. With 160 Stage-1 draws to fit
        // from, about one pair in ten ends above 1.05, so the test takes the median of five.
        let worse_rhat = |offset: u64| -> f64 {
            // Stage-1 centered warmup (disable SubspaceFunnel/ChildFunnels so we explicitly exercise
            // NeckPencil discovery from real centered NUTS draws!).
            let cfg_stage1 = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 40,
                seed: 0xC0DE_4242 + offset,
                parallel_chains: true,
                enable_funnel: false,
                enable_symmetry: false,
                ..CascadeConfig::default()
            };
            let warm_out = run_cascade(&target, &cfg_stage1);
            assert!(warm_out.abstain_reason.is_none());
            let mut stage1_pos: Vec<Vec<f64>> = Vec::new();
            let mut stage1_grad: Vec<Vec<f64>> = Vec::new();
            for ch in &warm_out.chains {
                for z in ch {
                    if let Some((_, g)) = target.0.eval_z(z) {
                        stage1_pos.push(z.clone());
                        stage1_grad.push(g);
                    }
                }
            }

            let (opt, diag) =
                NeckPencilTransport::discover_and_fit(&stage1_pos, &stage1_grad, &|z| {
                    target.0.eval_z(z)
                });
            let transport = opt.unwrap_or_else(|| panic!("expected NeckPencil active: {diag:?}"));
            assert_eq!(transport.n_drivers(), 2, "diag={diag:?}");
            assert_eq!(transport.child_ranks(), &[24, 12], "diag={diag:?}");

            // Sample in the transported coordinates with Cascade and verify R-hat < 1.05 on BOTH drivers!
            struct TransportedTarget<'a> {
                base: &'a SaltedTwoDriverBnn,
                t: &'a NeckPencilTransport,
            }
            impl Target for TransportedTarget<'_> {
                fn dim(&self) -> usize {
                    self.base.dim
                }
                fn log_density(&self, u: &[f64]) -> f64 {
                    let (z, ld) = self.t.forward(u);
                    self.base
                        .eval_z(&z)
                        .map_or(f64::NEG_INFINITY, |(lp, _)| lp + ld)
                }
                fn log_density_grad(&self, u: &[f64], grad: &mut [f64]) -> f64 {
                    let (z, ld) = self.t.forward(u);
                    if let Some((lp, gz)) = self.base.eval_z(&z) {
                        self.t.pullback_grad_into(u, &gz, grad);
                        lp + ld
                    } else {
                        grad.fill(0.0);
                        f64::NEG_INFINITY
                    }
                }
            }

            let trans_target = TransportedTarget {
                base: &target.0,
                t: &transport,
            };
            let cfg_prod = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 300,
                seed: 0xC0DE_7272 + offset,
                parallel_chains: true,
                enable_funnel: false,
                enable_symmetry: false,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&trans_target, &cfg_prod);
            assert!(
                out.abstain_reason.is_none(),
                "abstained: {:?}, notes={:?}",
                out.abstain_reason,
                out.diagnostics.notes
            );

            // Project draws back through T(u) -> z -> original u_orig = A z + shift and verify R-hat < 1.05!
            let b_start = target.0.n1 + target.0.n2;
            let l1_idx = b_start + target.0.nb;
            let l2_idx = l1_idx + 1;
            let mut l1_chains: Vec<Vec<f64>> = Vec::with_capacity(out.chains.len());
            let mut l2_chains: Vec<Vec<f64>> = Vec::with_capacity(out.chains.len());
            for ch in &out.chains {
                let mut c1 = Vec::with_capacity(ch.len());
                let mut c2 = Vec::with_capacity(ch.len());
                for u_trans in ch {
                    let (z, _) = transport.forward(u_trans);
                    let mut u_orig = linalg::matvec(&target.0.a_salt, d, d, &z);
                    for i in 0..d {
                        u_orig[i] += target.0.shift[i];
                    }
                    c1.push(u_orig[l1_idx]);
                    c2.push(u_orig[l2_idx]);
                }
                l1_chains.push(c1);
                l2_chains.push(c2);
            }
            let s1: Vec<&[f64]> = l1_chains.iter().map(Vec::as_slice).collect();
            let s2: Vec<&[f64]> = l2_chains.iter().map(Vec::as_slice).collect();
            let rhat1 = rank_split_rhat(&s1).value;
            let rhat2 = rank_split_rhat(&s2).value;
            assert!(
                rhat1.is_finite() && rhat2.is_finite(),
                "R-hat {rhat1}, {rhat2}, notes={:?}",
                out.diagnostics.notes
            );
            rhat1.max(rhat2)
        };
        let mut rhats: Vec<f64> = (0..5).map(worse_rhat).collect();
        rhats.sort_by(f64::total_cmp);
        assert!(rhats[2] < 1.05, "median R-hat too high: {rhats:?}");
    }

    #[test]
    fn neck_mass_gate_admits_centered_scale_prior_and_rejects_noncentered_likelihood_block() {
        // Helper: random well-conditioned invertible affine salt `A` (d x d) and `A^{-1}`.
        let make_salt = |d: usize, seed: u64| -> (Vec<f64>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5A17_0001, 0);
            let mut a = vec![0.0_f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    a[i * d + j] = (if i == j { 1.0 } else { 0.0 })
                        + 0.15 * rng.normal_f64() / (d as f64).sqrt();
                }
            }
            let (a_inv, _) = lu_inverse_and_logdet(&a, d).expect("salt invertible");
            (a, a_inv)
        };

        // ---- Case 1: Centered scale-prior funnel (carries `-n * t` normalizer, kappa/n ≈ 0).
        // u = [x_0..x_{n-1}, b_0..b_{nb-1}, t], dim = n + nb + 1.
        // log p(u) = -n t - 0.5 exp(-2 t) ||x - mu||^2 - 0.05 ||x||^2 - 0.5 ||b||^2 - 0.5 (t/1.5)^2.
        let n_prior = 20_usize;
        let nb = 2_usize;
        let d_prior = n_prior + nb + 1;
        let (a_p, a_p_inv) = make_salt(d_prior, 0xC3A7_0001);
        let a_p_t = transpose_flat(&a_p, d_prior, d_prior);
        let eval_prior_u = |u: &[f64]| -> (f64, Vec<f64>) {
            let t = u[n_prior + nb];
            let w = (-2.0 * t).exp();
            let mut lp = -(n_prior as f64) * t - 0.5 * (t / 1.5).powi(2);
            let mut g = vec![0.0_f64; d_prior];
            let mut quad = 0.0_f64;
            for i in 0..n_prior {
                let mu_i = 0.25 * ((i % 3) as f64 - 1.0);
                let r = u[i] - mu_i;
                quad += r * r;
                lp -= 0.05 * u[i] * u[i];
                g[i] = -w * r - 0.10 * u[i];
            }
            lp -= 0.5 * w * quad;
            for j in 0..nb {
                let b = u[n_prior + j];
                lp -= 0.5 * b * b;
                g[n_prior + j] = -b;
            }
            g[n_prior + nb] = -(n_prior as f64) + w * quad - t / (1.5 * 1.5);
            (lp, g)
        };
        let eval_prior_z = |z: &[f64]| -> Option<(f64, Vec<f64>)> {
            let u = linalg::matvec(&a_p, d_prior, d_prior, z);
            let (lp, gu) = eval_prior_u(&u);
            if !lp.is_finite() || !gu.iter().all(|v| v.is_finite()) {
                return None;
            }
            let gz = linalg::matvec(&a_p_t, d_prior, d_prior, &gu);
            Some((lp, gz))
        };

        let mut rng_p = Substream::new(0xC3A7_0002, PhaseDomain::Pilot, 0x7E57_0010, 0);
        let mut zs_p = Vec::with_capacity(64);
        let mut gs_p = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d_prior];
            let t = 1.2 * rng_p.normal_f64();
            let s = t.exp();
            u[n_prior + nb] = t;
            for i in 0..n_prior {
                let mu_i = 0.25 * ((i % 3) as f64 - 1.0);
                u[i] = mu_i + s * rng_p.normal_f64();
            }
            for j in 0..nb {
                u[n_prior + j] = rng_p.normal_f64();
            }
            let z = linalg::matvec(&a_p_inv, d_prior, d_prior, &u);
            let (_, g) = eval_prior_z(&z).unwrap();
            zs_p.push(z);
            gs_p.push(g);
        }
        let (opt_p, diag_p) = NeckPencilTransport::discover_and_fit(&zs_p, &gs_p, &eval_prior_z);
        assert!(
            opt_p.is_some() && diag_p.active,
            "centered scale-prior funnel must be admitted: {diag_p:?}"
        );
        assert_eq!(diag_p.child_ranks, vec![n_prior]);
        let rate_p = diag_p
            .max_neck_mass_rate_observed
            .expect("admitted prior block should record signed neck-mass rate");
        assert!(
            rate_p.abs() < 0.25,
            "expected signed kappa/n near 0 for true prior, got {rate_p:.4}"
        );

        // ---- Case 2: Non-centered Radon-like likelihood block (NO `-n t` normalizer, kappa/n ≈ 1).
        // u = [b_raw_0..b_raw_{n-1}, comp_0..comp_{nb-1}, log_sigma_y, log_sigma_b], dim = n + nb + 2.
        // Quadratic likelihood term has precision `exp(-2 (log_sigma_y - log_sigma_b))` without any
        // `-n (log_sigma_y - log_sigma_b)` normalizer; `log_sigma_y` is tightly data-pinned while
        // `log_sigma_b` varies in the posterior, mirroring `radon_variable_intercept_slope_noncentered`.
        let n_lik = 20_usize;
        let d_lik = n_lik + nb + 2;
        let (a_l, a_l_inv) = make_salt(d_lik, 0xBAD0_0001);
        let a_l_t = transpose_flat(&a_l, d_lik, d_lik);
        let eval_lik_u = |u: &[f64]| -> (f64, Vec<f64>) {
            let log_sy = u[n_lik + nb];
            let log_sb = u[n_lik + nb + 1];
            let t = log_sy - log_sb;
            let w = (-2.0 * t).exp(); // (sigma_b / sigma_y)^2
            let mut lp = -0.5 * 500.0 * log_sy * log_sy - 0.5 * log_sb * log_sb;
            let mut g = vec![0.0_f64; d_lik];
            let mut quad = 0.0_f64;
            for i in 0..n_lik {
                let r = u[i];
                quad += r * r;
                // Non-centered unit Gaussian prior on `b_raw` (no `t` dependence!)
                lp -= 0.5 * r * r;
                g[i] = -(w + 1.0) * r;
            }
            lp -= 0.5 * w * quad;
            for j in 0..nb {
                let c = u[n_lik + j];
                lp -= 0.5 * c * c;
                g[n_lik + j] = -c;
            }
            g[n_lik + nb] = w * quad - 500.0 * log_sy;
            g[n_lik + nb + 1] = -w * quad - log_sb;
            (lp, g)
        };
        let eval_lik_z = |z: &[f64]| -> Option<(f64, Vec<f64>)> {
            let u = linalg::matvec(&a_l, d_lik, d_lik, z);
            let (lp, gu) = eval_lik_u(&u);
            if !lp.is_finite() || !gu.iter().all(|v| v.is_finite()) {
                return None;
            }
            let gz = linalg::matvec(&a_l_t, d_lik, d_lik, &gu);
            Some((lp, gz))
        };

        let mut rng_l = Substream::new(0xBAD0_0002, PhaseDomain::Pilot, 0x7E57_0011, 0);
        let mut zs_l = Vec::with_capacity(64);
        let mut gs_l = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d_lik];
            let log_sy = 0.04 * rng_l.normal_f64();
            let log_sb = 0.8 * rng_l.normal_f64();
            let w = (-2.0 * (log_sy - log_sb)).exp();
            let sd_b = (1.0 / (w + 1.0)).sqrt();
            u[n_lik + nb] = log_sy;
            u[n_lik + nb + 1] = log_sb;
            for i in 0..n_lik {
                u[i] = sd_b * rng_l.normal_f64();
            }
            for j in 0..nb {
                u[n_lik + j] = rng_l.normal_f64();
            }
            let z = linalg::matvec(&a_l_inv, d_lik, d_lik, &u);
            let (_, g) = eval_lik_z(&z).unwrap();
            zs_l.push(z);
            gs_l.push(g);
        }

        // Without the neck-mass gate, the likelihood block passes unseen-precision & prior_frac
        // checks and would falsely install with |kappa/n| ≈ 1.0.
        let cfg_no_kappa = NeckPencilConfig {
            max_neck_mass_rate: f64::INFINITY,
            ..NeckPencilConfig::default()
        };
        let (opt_no_gate, diag_no_gate) = NeckPencilTransport::discover_and_fit_with_config(
            &zs_l,
            &gs_l,
            &cfg_no_kappa,
            &eval_lik_z,
        );
        assert!(
            opt_no_gate.is_some() && diag_no_gate.active,
            "control check: likelihood block should be recovered when kappa gate is disabled: {diag_no_gate:?}"
        );
        assert_eq!(diag_no_gate.child_ranks, vec![n_lik]);
        let rate_no_gate = diag_no_gate
            .max_neck_mass_rate_observed
            .expect("admitted likelihood block should record signed neck-mass rate");
        assert!(
            rate_no_gate > 0.85,
            "expected signed kappa/n ≈ 1.0 for likelihood block, got {rate_no_gate:.4}"
        );

        // With the default `max_neck_mass_rate = 0.5` gate, the likelihood block MUST be rejected,
        // `max_neck_mass_rate_observed` must be `None` (not `0.0`), and `candidate_neck_mass_rates`
        // must preserve the signed rejected candidate rate (`> 0.85`).
        let (opt_gated, diag_gated) =
            NeckPencilTransport::discover_and_fit(&zs_l, &gs_l, &eval_lik_z);
        assert!(
            opt_gated.is_none() && !diag_gated.active,
            "non-centered likelihood block must be rejected by kappa/n gate: {diag_gated:?}"
        );
        assert!(
            diag_gated.max_neck_mass_rate_observed.is_none(),
            "rejected run must not report an admitted max_neck_mass_rate_observed: {diag_gated:?}"
        );
        assert!(
            diag_gated
                .candidate_neck_mass_rates
                .iter()
                .any(|&r| r > 0.85),
            "rejected run must preserve signed candidate kappa/n > 0.85: {diag_gated:?}"
        );
    }

    #[test]
    fn neck_mass_gate_admits_negative_kappa_halfnormal_funnel_and_handles_mixed_blocks() {
        // ---- (a) Genuine small-rank centered funnel with HalfNormal(1) prior and large data
        // spread pushing typical `sigma ≈ 3.0`, so `g'(t) = 1 - sigma^2 ≈ -8` and
        // `kappa / n = g'(t) / n ≈ -1.33 < -0.5`. One-sided `kappa / n < 0.5` + separability
        // check MUST admit it and preserve its signed negative rate!
        let n_hn = 6_usize;
        let nb = 2_usize;
        let d_hn = n_hn + nb + 1;
        // Data observations y_i with wide spread (~3.0) and moderate observation noise (tau_y = 2.0)
        // so the posterior stays genuinely prior-coupled (`prior_frac ≈ 0.3–0.6`) while `sigma`
        // sits in the HalfNormal(1) upper tail (`sigma ≈ 2.5–3.2` => `kappa / n < -0.5`).
        let y_obs: [f64; 6] = [-4.2, -2.8, -1.6, 1.9, 3.1, 4.4];
        let obs_prec = 0.25_f64; // 1 / 2.0^2
        let eval_hn = |u: &[f64]| -> Option<(f64, Vec<f64>)> {
            let t = u[n_hn + nb]; // log sigma
            let sig2 = (2.0 * t).exp();
            let w = (-2.0 * t).exp();
            if !sig2.is_finite() || !w.is_finite() {
                return None;
            }
            // HalfNormal(1) on sigma = exp(t): log p(t) = -0.5 exp(2 t) + t, g'(t) = 1 - exp(2 t).
            let mut lp = -(n_hn as f64) * t + t - 0.5 * sig2;
            let mut g = vec![0.0_f64; d_hn];
            let mut quad = 0.0_f64;
            for i in 0..n_hn {
                let x = u[i];
                let r_y = x - y_obs[i];
                quad += x * x;
                lp -= 0.5 * obs_prec * r_y * r_y;
                g[i] = -w * x - obs_prec * r_y;
            }
            lp -= 0.5 * w * quad;
            for j in 0..nb {
                let b = u[n_hn + j];
                lp -= 0.5 * b * b;
                g[n_hn + j] = -b;
            }
            g[n_hn + nb] = -(n_hn as f64) + w * quad + 1.0 - sig2;
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        };

        let mut rng_hn = Substream::new(0xFA1F_0001, PhaseDomain::Pilot, 0x7E57_0020, 0);
        let mut zs_hn = Vec::with_capacity(64);
        let mut gs_hn = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d_hn];
            // Typical posterior draws around log(sigma) ≈ 1.0 (sigma ≈ 2.72 => g'(t)/6 ≈ -1.06).
            let t = 1.0 + 0.25 * rng_hn.normal_f64();
            let w = (-2.0 * t).exp();
            let post_prec = w + obs_prec;
            let post_sd = (1.0 / post_prec).sqrt();
            u[n_hn + nb] = t;
            for i in 0..n_hn {
                let post_mean = (obs_prec * y_obs[i]) / post_prec;
                u[i] = post_mean + post_sd * rng_hn.normal_f64();
            }
            for j in 0..nb {
                u[n_hn + j] = rng_hn.normal_f64();
            }
            let (_, g) = eval_hn(&u).unwrap();
            zs_hn.push(u);
            gs_hn.push(g);
        }
        let (opt_hn, diag_hn) = NeckPencilTransport::discover_and_fit(&zs_hn, &gs_hn, &eval_hn);
        assert!(
            opt_hn.is_some() && diag_hn.active,
            "negative-kappa HalfNormal centered funnel must be admitted: {diag_hn:?}"
        );
        assert_eq!(diag_hn.child_ranks, vec![n_hn]);
        let rate_hn = diag_hn
            .max_neck_mass_rate_observed
            .expect("must record signed neck-mass rate");
        assert!(
            rate_hn < -0.5,
            "expected genuine HalfNormal funnel to have signed kappa/n < -0.5, got {rate_hn:.4}"
        );

        // ---- (b) Mixed two-block model: one genuine centered scale-prior block (rank 16,
        // kappa/n ≈ 0) AND one non-centered Radon-like likelihood block (rank 16, kappa/n ≈ 1)
        // in the same target. Must admit ONLY the prior block and reject the likelihood block!
        let n_p = 16_usize;
        let n_l = 16_usize;
        let d_mix = n_p + n_l + nb + 3; // [x_prior(16), b_lik(16), comp(2), t_prior, log_sy, log_sb]
        let t_p_idx = n_p + n_l + nb;
        let lsy_idx = t_p_idx + 1;
        let lsb_idx = t_p_idx + 2;

        let eval_mix = |u: &[f64]| -> Option<(f64, Vec<f64>)> {
            let tp = u[t_p_idx];
            let lsy = u[lsy_idx];
            let lsb = u[lsb_idx];
            let wp = (-2.0 * tp).exp();
            let wl = (-2.0 * (lsy - lsb)).exp();
            if !wp.is_finite() || !wl.is_finite() {
                return None;
            }
            let mut lp = -(n_p as f64) * tp
                - 0.5 * (tp / 1.5).powi(2)
                - 0.5 * 500.0 * lsy * lsy
                - 0.5 * lsb * lsb;
            let mut g = vec![0.0_f64; d_mix];
            let mut qp = 0.0_f64;
            for i in 0..n_p {
                let x = u[i];
                qp += x * x;
                lp -= 0.05 * x * x;
                g[i] = -wp * x - 0.10 * x;
            }
            lp -= 0.5 * wp * qp;
            let mut ql = 0.0_f64;
            for i in 0..n_l {
                let r = u[n_p + i];
                ql += r * r;
                lp -= 0.5 * r * r;
                g[n_p + i] = -(wl + 1.0) * r;
            }
            lp -= 0.5 * wl * ql;
            for j in 0..nb {
                let c = u[n_p + n_l + j];
                lp -= 0.5 * c * c;
                g[n_p + n_l + j] = -c;
            }
            g[t_p_idx] = -(n_p as f64) + wp * qp - tp / (1.5 * 1.5);
            g[lsy_idx] = wl * ql - 500.0 * lsy;
            g[lsb_idx] = -wl * ql - lsb;
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        };

        let mut rng_m = Substream::new(0x1111_2222, PhaseDomain::Pilot, 0x7E57_0021, 0);
        let mut zs_m = Vec::with_capacity(64);
        let mut gs_m = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d_mix];
            let tp = 1.2 * rng_m.normal_f64();
            let sp = tp.exp();
            let lsy = 0.04 * rng_m.normal_f64();
            let lsb = 0.8 * rng_m.normal_f64();
            let wl = (-2.0 * (lsy - lsb)).exp();
            let sd_l = (1.0 / (wl + 1.0)).sqrt();
            u[t_p_idx] = tp;
            u[lsy_idx] = lsy;
            u[lsb_idx] = lsb;
            for i in 0..n_p {
                u[i] = sp * rng_m.normal_f64();
            }
            for i in 0..n_l {
                u[n_p + i] = sd_l * rng_m.normal_f64();
            }
            for j in 0..nb {
                u[n_p + n_l + j] = rng_m.normal_f64();
            }
            let (_, g) = eval_mix(&u).unwrap();
            zs_m.push(u);
            gs_m.push(g);
        }

        let (opt_m, diag_m) = NeckPencilTransport::discover_and_fit(&zs_m, &gs_m, &eval_mix);
        assert!(
            opt_m.is_some() && diag_m.active,
            "mixed model must admit the prior block: {diag_m:?}"
        );
        assert_eq!(
            diag_m.n_drivers, 1,
            "mixed model must admit only the 1 prior block, rejecting the likelihood block: {diag_m:?}"
        );
        assert_eq!(diag_m.child_ranks, vec![n_p]);
        let admitted_rate = diag_m.max_neck_mass_rate_observed.unwrap();
        assert!(
            admitted_rate < 0.25,
            "admitted block should be the prior block (kappa/n ≈ 0), got {admitted_rate:.4}"
        );
        assert!(
            diag_m.candidate_neck_mass_rates.iter().any(|&r| r > 0.85),
            "candidate diagnostics should record the rejected likelihood block (> 0.85): {:?}",
            diag_m.candidate_neck_mass_rates
        );
    }

    #[test]
    fn compute_neck_mass_rate_fails_closed_on_few_anchors_and_ill_conditioned_projector() {
        let d = 8_usize;
        let nk = 4_usize;
        // Identity metric M_b^{-1} = I_8.
        let mut mb_inv = vec![0.0_f64; d * d];
        for i in 0..d {
            mb_inv[i * d + i] = 1.0;
        }
        // Clean block: children are coords 0..4, driver is coord 7.
        let mut c_mat = vec![0.0_f64; nk * d];
        for i in 0..nk {
            c_mat[i * d + i] = 1.0;
        }
        let mut a = vec![0.0_f64; d];
        a[d - 1] = 1.0;
        let block = ChildBlock {
            a: a.clone(),
            v: a.clone(),
            s_neck: -7.0,
            rank: nk,
            c_mat,
            d_vec: vec![0.0; nk],
        };
        let anchor_vecs: Vec<Vec<f64>> = (0..8)
            .map(|k| {
                let mut z = vec![0.0_f64; d];
                z[0] = (k as f64) + 1.0;
                z[d - 1] = 0.1 * (k as f64);
                z
            })
            .collect();
        let anchors: Vec<&[f64]> = anchor_vecs.iter().map(Vec::as_slice).collect();

        // Pure prior target: log p = -nk * z[7] - 0.5 * exp(-2 z[7]) * ||z[0..4]||^2.
        let eval_clean = |x: &[f64]| -> (f64, Vec<f64>) {
            let t = x[d - 1];
            let w = (-2.0 * t).exp();
            let mut g = vec![0.0_f64; d];
            let mut q = 0.0_f64;
            for i in 0..nk {
                q += x[i] * x[i];
                g[i] = -w * x[i];
            }
            g[d - 1] = -(nk as f64) + w * q;
            (-(nk as f64) * t - 0.5 * w * q, g)
        };
        let anchor_grad_vecs: Vec<Vec<f64>> = anchors.iter().map(|z| eval_clean(z).1).collect();
        let anchor_grads: Vec<Option<&[f64]>> = anchor_grad_vecs
            .iter()
            .map(|g| Some(g.as_slice()))
            .collect();

        // 1. Fewer than half (3 of 8) finite evaluations -> MUST fail closed.
        let calls = AtomicUsize::new(0);
        let res_few = compute_neck_mass_rate(
            &anchors,
            &anchor_grads,
            &a,
            &mb_inv,
            &block,
            0,
            1,
            d,
            &|x| {
                let idx = calls.fetch_add(1, Ordering::Relaxed);
                if idx < 3 { Some(eval_clean(x)) } else { None }
            },
        );
        assert!(
            res_few.is_err(),
            "expected failure when only 3/8 anchors are finite, got {res_few:?}"
        );

        // Control: exactly half (4 of 8) finite evaluations -> succeeds with kappa/n ≈ 0.0.
        let calls_ok = AtomicUsize::new(0);
        let res_half = compute_neck_mass_rate(
            &anchors,
            &anchor_grads,
            &a,
            &mb_inv,
            &block,
            0,
            1,
            d,
            &|x| {
                let idx = calls_ok.fetch_add(1, Ordering::Relaxed);
                if idx < 4 { Some(eval_clean(x)) } else { None }
            },
        );
        let (rate_half, sep_half) = res_half.expect("4/8 finite anchors should pass");
        assert!(rate_half.abs() < 1e-10, "rate_half={rate_half}");
        assert!(sep_half < 1e-10, "sep_half={sep_half}");

        // 2. Ill-conditioned / near-singular projector: make row 0 of `C_k` nearly collinear with
        //    driver `a` (`c_0 = a + 1e-10 * e_0`), so `G = M M^T` has a ~1e-20 eigenvalue (near
        //    LU breakdown) and violates the scale-aware projector residual check -> MUST fail closed.
        let mut bad_c = block.c_mat.clone();
        bad_c[0] = 1e-10;
        bad_c[d - 1] = 1.0;
        let bad_block = ChildBlock {
            c_mat: bad_c,
            ..block
        };
        let res_bad = compute_neck_mass_rate(
            &anchors,
            &anchor_grads,
            &a,
            &mb_inv,
            &bad_block,
            0,
            1,
            d,
            &|x| Some(eval_clean(x)),
        );
        assert!(
            res_bad.is_err(),
            "expected failure on near-singular [C_k; a^T] projector, got {res_bad:?}"
        );
    }

    #[test]
    fn neck_mass_separability_guard_rejects_low_kappa_high_sep_candidate() {
        // Non-separable quadratic likelihood `-0.5 * alpha * ||x - m * t * 1||^2` is negligible
        // compared to `exp(-2 t)` in the deep neck (`t << 0`, so two-Hessian pencil recovery and
        // unseen-point checks pass cleanly), has `prior_frac ≈ 0.35 >> 0.01` at typical draws
        // around `t ≈ 1`, and yields `kappa_proj / n ≈ -alpha * m^2 * t < 0 < 0.5` along the
        // projected neck `x_proj = 0`. However, projecting `x` from `mean(x) ≈ alpha * m * t /
        // (w + alpha)` to `0` shifts `v · grad g` by `alpha * m * mean(x) ≈ 8.0 > 4.0`, so the
        // empirical `max_neck_mass_sep = 4.0` guard must reject it.
        let n = 16_usize;
        let nb = 2_usize;
        let d = n + nb + 1; // [x(16), b(2), t]
        let t_idx = d - 1;
        let alpha = 0.25_f64;
        let m_shift = 7.0_f64;
        let t_mean = 1.0_f64;

        let eval_nonsep = |u: &[f64]| -> Option<(f64, Vec<f64>)> {
            let t = u[t_idx];
            let w = (-2.0 * t).exp();
            if !w.is_finite() {
                return None;
            }
            let mut q = 0.0_f64;
            let mut q_shift = 0.0_f64;
            let mut sum_shift = 0.0_f64;
            let mut g = vec![0.0_f64; d];
            for i in 0..n {
                let xi = u[i];
                let diff = xi - m_shift * t;
                q += xi * xi;
                q_shift += diff * diff;
                sum_shift += diff;
                g[i] = -w * xi - alpha * diff;
            }
            let mut lp =
                -(n as f64) * t - 0.5 * w * q - 0.5 * alpha * q_shift - 0.5 * (t - t_mean).powi(2);
            for j in 0..nb {
                let bj = u[n + j];
                lp -= 0.5 * bj * bj;
                g[n + j] = -bj;
            }
            g[t_idx] = -(n as f64) + w * q + alpha * m_shift * sum_shift - (t - t_mean);
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        };

        let mut rng = Substream::new(0x5E9A_0001, PhaseDomain::Pilot, 0x7E57_0099, 0);
        let mut zs = Vec::with_capacity(64);
        let mut gs = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d];
            let t = t_mean + 0.5 * rng.normal_f64();
            let w = (-2.0 * t).exp();
            let prec = w + alpha;
            let cond_mean = alpha * m_shift * t / prec;
            let sd_x = (1.0 / prec).sqrt();
            u[t_idx] = t;
            for i in 0..n {
                u[i] = cond_mean + sd_x * rng.normal_f64();
            }
            for j in 0..nb {
                u[n + j] = rng.normal_f64();
            }
            let (_, g) = eval_nonsep(&u).unwrap();
            zs.push(u);
            gs.push(g);
        }

        // Control: disabling only `max_neck_mass_sep` (keeping `max_neck_mass_rate = 0.5`) must
        // admit the block with `kappa / n < 0.5`.
        let cfg_nosep = NeckPencilConfig {
            max_neck_mass_sep: f64::INFINITY,
            ..NeckPencilConfig::default()
        };
        let (opt_nosep, diag_nosep) =
            NeckPencilTransport::discover_and_fit_with_config(&zs, &gs, &cfg_nosep, &eval_nonsep);
        assert!(
            opt_nosep.is_some() && diag_nosep.active,
            "control with max_neck_mass_sep=inf should admit block: {diag_nosep:?}"
        );
        let rate_ctrl = diag_nosep
            .max_neck_mass_rate_observed
            .expect("control run must record kappa/n");
        assert!(
            rate_ctrl < 0.5,
            "candidate must satisfy kappa/n < 0.5, got {rate_ctrl:.4}"
        );

        // With the default empirical separability guard (`max_neck_mass_sep = 4.0`), the same
        // candidate (`kappa/n < 0.5`, `sep > 4.0`) must be rejected.
        let (opt_default, diag_default) =
            NeckPencilTransport::discover_and_fit(&zs, &gs, &eval_nonsep);
        assert!(
            opt_default.is_none() && !diag_default.active,
            "default max_neck_mass_sep=4.0 must reject non-separable candidate with kappa/n < 0.5: {diag_default:?}"
        );
        assert!(
            diag_default.max_neck_mass_rate_observed.is_none(),
            "rejected run must not report an admitted max_neck_mass_rate_observed: {diag_default:?}"
        );
        assert!(
            diag_default
                .candidate_neck_mass_rates
                .iter()
                .any(|&r| r < 0.5),
            "candidate diagnostics must show the rejected block had kappa/n < 0.5: {:?}",
            diag_default.candidate_neck_mass_rates
        );
    }

    #[test]
    fn pencil_clusters_symmetric_spd_matches_general_lu_eigen() {
        let d = 32;
        let cfg = NeckPencilConfig::default();
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 7, 0);
        // Random invertible transform `A` so `-H_1 = A^T D_1 A` is dense SPD and `-H_2 = A^T D_2 A`
        // shares exact repeated pencil eigenvalues `r_k = D_2[i] / D_1[i]`.
        let mut a = vec![0.0_f64; d * d];
        for i in 0..d {
            a[i * d + i] = 2.0 + 0.1 * rng.normal_f64();
            for j in 0..d {
                if i != j {
                    a[i * d + j] = 0.08 * rng.normal_f64();
                }
            }
        }
        let mut d1 = vec![1.0_f64; d];
        let mut d2 = vec![1.0_f64; d];
        // Cluster 1: 8 children with ratio exp(0.6).
        for i in 0..8 {
            d1[i] = 10.0 + (i as f64);
            d2[i] = d1[i] * 0.6_f64.exp();
        }
        // Cluster 2: 5 children with ratio exp(-0.45).
        for i in 8..13 {
            d1[i] = 3.0 + (i as f64) * 0.5;
            d2[i] = d1[i] * (-0.45_f64).exp();
        }
        // Background coordinates with distinct non-repeated ratios well separated from 0.6 and -0.45.
        for i in 13..d {
            d1[i] = 1.0 + 0.2 * (i as f64);
            d2[i] = d1[i] * (0.85 + 0.07 * ((i - 12) as f64)).exp();
        }
        let build_neg_h = |diag: &[f64]| -> Vec<f64> {
            let mut h = vec![0.0_f64; d * d];
            for r in 0..d {
                for c in 0..=r {
                    let mut s = 0.0;
                    for k in 0..d {
                        s += a[k * d + r] * diag[k] * a[k * d + c];
                    }
                    h[r * d + c] = -s;
                    h[c * d + r] = -s;
                }
            }
            h
        };
        let h1 = build_neg_h(&d1);
        let h2 = build_neg_h(&d2);

        let fast = pencil_clusters_symmetric_spd(&h1, &h2, d, &cfg)
            .expect("SPD -H_1 must take symmetric Cholesky congruence fast path");
        assert_eq!(
            fast.len(),
            2,
            "expected 2 repeated clusters, got {}",
            fast.len()
        );
        assert_eq!(fast[0].basis.len(), 8);
        assert_eq!(fast[1].basis.len(), 5);
        assert!((fast[0].log_eig - 0.6).abs() < 1e-10);
        assert!((fast[1].log_eig - (-0.45)).abs() < 1e-10);

        // Verify generalized eigenvector equation `(H_2 - exp(log_eig) H_1) v = 0` for every
        // recovered vector `v`.
        for cl in &fast {
            let r = cl.log_eig.exp();
            for v in &cl.basis {
                let h1v = linalg::matvec(&h1, d, d, v);
                let h2v = linalg::matvec(&h2, d, d, v);
                let mut res_sq = 0.0;
                let mut ref_sq = 0.0;
                for i in 0..d {
                    let diff = h2v[i] - r * h1v[i];
                    res_sq += diff * diff;
                    ref_sq += h2v[i] * h2v[i];
                }
                let rel = (res_sq / ref_sq.max(1e-30)).sqrt();
                assert!(rel < 1e-11, "generalized eigen residual too large: {rel:e}");
            }
        }
    }

    #[test]
    fn rejects_pure_multi_likelihood_blocks_after_screening_all_drivers() {
        // 6 independent likelihood-dominated scale blocks (rank 6 each, `kappa / n ≈ 1.0`,
        // zero `-n * t` normalizer). Per-driver screening caches orthogonal 1-driver rejections
        // without aborting discovery early and rejects cleanly after all drivers are checked.
        let n_blocks = 6_usize;
        let rank = 6_usize;
        let d = n_blocks * (rank + 1) + 2; // 44D
        let eval_lik = |u: &[f64]| -> Option<(f64, Vec<f64>)> {
            let mut lp = 0.0_f64;
            let mut g = vec![0.0_f64; d];
            for b in 0..n_blocks {
                let child_off = b * rank;
                let drv_idx = n_blocks * rank + b;
                let t = u[drv_idx];
                let w = (-2.0 * t).exp();
                if !w.is_finite() {
                    return None;
                }
                let mut q = 0.0_f64;
                for j in 0..rank {
                    let r = u[child_off + j];
                    q += r * r;
                    lp -= 0.5 * (w + 1.0) * r * r;
                    g[child_off + j] = -(w + 1.0) * r;
                }
                // Likelihood block: NO `-rank * t` prior normalizer, only a weak prior on `t`.
                lp -= 0.5 * t * t;
                g[drv_idx] = w * q - t;
            }
            for j in (n_blocks * (rank + 1))..d {
                lp -= 0.5 * u[j] * u[j];
                g[j] = -u[j];
            }
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        };

        let mut rng = Substream::new(0x5151_6262, PhaseDomain::Pilot, 0x7E57_0099, 0);
        let mut zs = Vec::with_capacity(64);
        let mut gs = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut u = vec![0.0_f64; d];
            for b in 0..n_blocks {
                let t = 0.8 * rng.normal_f64();
                let w = (-2.0 * t).exp();
                let sd = (1.0 / (w + 1.0)).sqrt();
                u[n_blocks * rank + b] = t;
                for j in 0..rank {
                    u[b * rank + j] = sd * rng.normal_f64();
                }
            }
            for item in &mut u[(n_blocks * (rank + 1))..d] {
                *item = rng.normal_f64();
            }
            let (_, g) = eval_lik(&u).unwrap();
            zs.push(u);
            gs.push(g);
        }

        let (opt, diag) = NeckPencilTransport::discover_and_fit(&zs, &gs, &eval_lik);
        assert!(
            opt.is_none() && !diag.active,
            "pure likelihood-dominated multi-block target must be rejected: {diag:?}"
        );
        assert!(
            diag.candidate_neck_mass_rates.len() >= 2
                && diag.candidate_neck_mass_rates.iter().all(|&r| r >= 0.5),
            "expected all checked likelihood blocks to record kappa/n >= 0.5, got {:?}",
            diag.candidate_neck_mass_rates
        );
    }

    #[test]
    fn likelihood_first_multi_block_still_discovers_and_admits_prior_funnel() {
        // Regression guard against early likelihood-block abort:
        // 3 likelihood-dominated blocks (rank 8, driver SD 0.7 -> higher rank dominates early
        // ray discovery so >= 2 likelihood blocks are screened FIRST) + 1 genuine centered
        // scale-prior funnel block (rank 5, driver SD 1.2), verified across multiple seeds.
        // Every seed must reject the likelihood blocks (kappa/n >= 0.5) AND still discover and
        // admit the genuine prior funnel block (kappa/n < 0.25, rank 5).
        let n_lik = 3_usize;
        let rank_l = 8_usize;
        let rank_p = 5_usize;
        let nb = 2_usize;
        let lik_drv_sd = 0.7_f64;
        let prior_drv_sd = 1.2_f64;
        let lik_children = n_lik * rank_l;
        let prior_off = lik_children;
        let comp_off = prior_off + rank_p;
        let lik_drv_off = comp_off + nb;
        let prior_drv_idx = lik_drv_off + n_lik;
        let d = prior_drv_idx + 1;

        let eval_mixed = |u: &[f64]| -> Option<(f64, Vec<f64>)> {
            let mut lp = 0.0_f64;
            let mut g = vec![0.0_f64; d];
            // 3 likelihood-dominated blocks (no `-rank_l * t` prior normalizer; kappa/n ≈ 1.0).
            let lik_var = lik_drv_sd * lik_drv_sd;
            for b in 0..n_lik {
                let off = b * rank_l;
                let t = u[lik_drv_off + b];
                let w = (-2.0 * t).exp();
                if !w.is_finite() {
                    return None;
                }
                let mut q = 0.0_f64;
                for j in 0..rank_l {
                    let r = u[off + j];
                    q += r * r;
                    lp -= 0.5 * (w + 1.0) * r * r;
                    g[off + j] = -(w + 1.0) * r;
                }
                lp -= 0.5 * t * t / lik_var;
                g[lik_drv_off + b] = w * q - t / lik_var;
            }
            // 1 genuine centered scale-prior funnel block (`-rank_p * tp`, kappa/n ≈ 0.0).
            let tp = u[prior_drv_idx];
            let wp = (-2.0 * tp).exp();
            if !wp.is_finite() {
                return None;
            }
            let mut qp = 0.0_f64;
            for j in 0..rank_p {
                let x = u[prior_off + j];
                qp += x * x;
                lp -= 0.01 * x * x;
                g[prior_off + j] = -wp * x - 0.02 * x;
            }
            let prior_var = prior_drv_sd * prior_drv_sd;
            let tp_c = tp + 0.5;
            lp += -(rank_p as f64) * tp - 0.5 * wp * qp - 0.5 * tp_c * tp_c / prior_var;
            g[prior_drv_idx] = -(rank_p as f64) + wp * qp - tp_c / prior_var;

            for j in 0..nb {
                let c = u[comp_off + j];
                lp -= 0.5 * c * c;
                g[comp_off + j] = -c;
            }
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        };

        let seeds = [
            0x7777_8888_u64,
            0x1234_5678,
            0xDEAD_BEEF,
            0xCAFE_BABE,
            0x9E37_79B9,
        ];
        let mut seeds_with_two_lik_before_prior = 0_usize;
        for &seed in &seeds {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x7E57_0105, 0);
            let mut zs = Vec::with_capacity(64);
            let mut gs = Vec::with_capacity(64);
            for _ in 0..64 {
                let mut u = vec![0.0_f64; d];
                for b in 0..n_lik {
                    let t = lik_drv_sd * rng.normal_f64();
                    let w = (-2.0 * t).exp();
                    let sd = (1.0 / (w + 1.0)).sqrt();
                    u[lik_drv_off + b] = t;
                    for j in 0..rank_l {
                        u[b * rank_l + j] = sd * rng.normal_f64();
                    }
                }
                let tp = -0.5 + prior_drv_sd * rng.normal_f64();
                let wp = (-2.0 * tp).exp();
                let sp = (1.0 / (wp + 0.02)).sqrt();
                u[prior_drv_idx] = tp;
                for j in 0..rank_p {
                    u[prior_off + j] = sp * rng.normal_f64();
                }
                for j in 0..nb {
                    u[comp_off + j] = rng.normal_f64();
                }
                let (_, g) = eval_mixed(&u).unwrap();
                zs.push(u);
                gs.push(g);
            }

            let cfg = NeckPencilConfig {
                seed,
                ..NeckPencilConfig::default()
            };
            let (opt, diag) =
                NeckPencilTransport::discover_and_fit_with_config(&zs, &gs, &cfg, &eval_mixed);
            assert!(
                opt.is_some() && diag.active,
                "seed={seed:#x}: prior funnel block must still be discovered and admitted after >= 2 likelihood blocks: {diag:?}"
            );
            assert_eq!(
                diag.n_drivers, 1,
                "seed={seed:#x}: must admit only the 1 genuine prior funnel block: {diag:?}"
            );
            assert_eq!(diag.child_ranks, vec![rank_p], "seed={seed:#x}");
            let admitted_rate = diag
                .max_neck_mass_rate_observed
                .expect("must record admitted prior block kappa/n");
            assert!(
                admitted_rate < 0.25,
                "seed={seed:#x}: admitted block should be the prior block (kappa/n ≈ 0), got {admitted_rate:.4}"
            );
            let n_rejected_lik = diag
                .candidate_neck_mass_rates
                .iter()
                .filter(|&&r| r >= 0.5)
                .count();
            assert!(
                n_rejected_lik >= 2,
                "seed={seed:#x}: expected >= 2 likelihood blocks discovered and rejected alongside the admitted prior block, got {:?}",
                diag.candidate_neck_mass_rates
            );
            if let Some(prior_pos) = diag
                .candidate_neck_mass_rates
                .iter()
                .position(|&r| r < 0.25)
            {
                let lik_before_prior = diag.candidate_neck_mass_rates[..prior_pos]
                    .iter()
                    .filter(|&&r| r >= 0.5)
                    .count();
                if lik_before_prior >= 2 {
                    seeds_with_two_lik_before_prior += 1;
                }
            }
        }
        assert!(
            seeds_with_two_lik_before_prior >= 1,
            "expected at least one seed to discover >= 2 likelihood blocks BEFORE the prior block so early-abort regression is genuinely exercised"
        );
    }
}
