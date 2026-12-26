//! Black-box score-subspace intersection and frozen conditional Gaussian transport.
//!
//! Targets in the exponential-precision hierarchical family
//!
//! ```text
//! l(x) = q_0(x) + exp(-2 a^T x) q_1(x) + f(a^T x)
//! ```
//!
//! (which includes Eight Schools, Few-Group, Bayesian linear regression with unknown scale,
//! and arbitrary affine rotations, translations, and moving conditional centers) share a
//! universal rank-3 score signature along any line `x(s) = x_0 + s v`:
//!
//! ```text
//! g(x_0 + s v) = affine(s) + exp(-2 (a^T v) s) (w_0 + s w_1) + psi(s) a
//! ```
//!
//! Taking second differences removes `affine(s)` identically, so every accepted line yields a
//! rank-3 orthogonal projector `P_i` containing the hidden driver `a`. Intersecting `m >= 3`
//! independent projectors via `M = sum P_i` recovers `a` exactly — even if warmup draws never
//! visited the narrow neck.
//!
//! Given `a`, slicing the affine conditional score `U^T g(x_0 + a t + U y) = h(t) - P(t) y` on
//! three equally spaced slices plus one extra origin probe recovers `(A, B, k, h_0..h_3)`
//! algebraically, verifies signed matrix proportionality and slice residuals on an independent
//! slice, and constructs a smooth, bounded, exact conditional Gaussian transport `T(t, z)` with
//! closed-form inverse, log-determinant, and VJP pullback.

use std::cell::RefCell;
use std::f64::consts::LN_2;

use faer::{Accum, MatMut, MatRef, Par};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;

use crate::linalg;

const COND_GAUSS_STACK_CAP: usize = 64;
/// Threshold `|s|` above which [`CondGaussianTransport`] uses the log-domain `log_add_exp`
/// branch instead of the direct `exp(s)` fast path (always above `COND_GAUSS_MAX_EXPONENT ≈ 18.02`).
const COND_GAUSS_LOG_DOMAIN_THRESHOLD: f64 = 20.0;

thread_local! {
    static COND_GAUSS_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_cond_gauss_scratch<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    if n <= COND_GAUSS_STACK_CAP {
        let mut buf = [0.0_f64; COND_GAUSS_STACK_CAP];
        f(&mut buf[..n])
    } else {
        let mut buf = COND_GAUSS_SCRATCH.with(|cell| {
            let mut b = cell.borrow_mut();
            std::mem::take(&mut *b)
        });
        if buf.len() < n {
            buf.resize(n, 0.0);
        }
        let out = f(&mut buf[..n]);
        COND_GAUSS_SCRATCH.with(|cell| {
            let mut slot = cell.borrow_mut();
            if buf.capacity() >= slot.capacity() {
                *slot = buf;
            }
        });
        out
    }
}

/// Maximum magnitude of `|2 k t_tilde|` in the bounded log-domain extension (`2^26` ratio).
pub const COND_GAUSS_MAX_EXPONENT: f64 = 26.0 * LN_2;

/// Tuning and strict acceptance thresholds for [`CondGaussianTransport`].
#[derive(Clone, Debug, PartialEq)]
pub struct CondGaussianConfig {
    /// Number of independent random lines probed in Step 1.
    pub n_lines: usize,
    /// Number of equally spaced gradient probes per line (must be `>= 7` for 5 second diffs).
    pub points_per_line: usize,
    /// Step size along each line in standardized coordinates.
    pub line_step: f64,
    /// Minimum `sigma_3 / sigma_1` for a line to satisfy the rank-3 signature.
    pub rank3_min_s3_ratio: f64,
    /// Maximum `sigma_4 / sigma_1` for a line to satisfy the rank-3 signature.
    pub rank3_max_s4_ratio: f64,
    /// Minimum `sigma_1 / max_k ||g_k||` to reject purely affine/Gaussian targets.
    pub min_non_affine_ratio: f64,
    /// Minimum number of accepted rank-3 lines required for intersection.
    pub min_accepted_lines: usize,
    /// Minimum spectral concentration `lambda_1 / m`.
    pub min_lambda1_ratio: f64,
    /// Maximum second eigenvalue ratio `lambda_2 / m` for uniqueness of the intersection.
    pub max_lambda2_ratio: f64,
    /// Maximum relative Frobenius residual in `D_+ = r D_-`.
    pub max_prop_residual: f64,
    /// Maximum relative residual on linearity and independent slice checks.
    pub max_slice_residual: f64,
    /// Maximum allowed violation outside `[0, 1]` for generalized eigenvalues `lambda_j`.
    pub max_psd_violation: f64,
    /// Maximum relative roundtrip error `||T^{-1}(T(u)) - u|| / (1 + ||u||)`.
    pub max_roundtrip_rel_err: f64,
    /// Maximum relative log-det / VJP finite-difference check error.
    pub max_jacobian_rel_err: f64,
    /// Minimum `max_j lambda_j` scale contrast at the reference slice.
    pub min_lambda_contrast: f64,
    /// Minimum spread reduction `exp(4 (sd_raw - sd_after))` on untouched warmup draws.
    pub min_spread_reduction: f64,
    /// Deterministic Philox root seed for probe directions.
    pub seed: u64,
}

impl Default for CondGaussianConfig {
    fn default() -> Self {
        Self {
            n_lines: 5,
            points_per_line: 7,
            line_step: 0.15,
            rank3_min_s3_ratio: 1e-8,
            rank3_max_s4_ratio: 1e-4,
            min_non_affine_ratio: 1e-8,
            min_accepted_lines: 3,
            min_lambda1_ratio: 0.999,
            max_lambda2_ratio: 0.95,
            max_prop_residual: 1e-3,
            max_slice_residual: 1e-3,
            max_psd_violation: 1e-3,
            max_roundtrip_rel_err: 1e-6,
            max_jacobian_rel_err: 1e-4,
            min_lambda_contrast: 0.05,
            min_spread_reduction: 2.0,
            seed: 0xC06D_6175,
        }
    }
}

/// Detailed discovery, structural verification, and deployment-gate diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CondGaussianDiagnostics {
    /// True if all discovery, structural, numerical, and profitability gates passed.
    pub active: bool,
    /// Human-readable reason if rejected (`None` when `active == true`).
    pub reject_reason: Option<String>,
    /// Target dimension.
    pub dim: usize,
    /// Total metered target gradient evaluations consumed.
    pub probes_used: usize,
    /// Number of Step-1 lines passing the strict rank-3 signature.
    pub lines_accepted: usize,
    /// Top eigenvalue concentration `lambda_1 / m` of the summed rank-3 projectors.
    pub lambda1_ratio: f64,
    /// Second eigenvalue concentration `lambda_2 / m` of the summed rank-3 projectors.
    pub lambda2_ratio: f64,
    /// Recovered exponential precision decay rate `k` (canonicalized `k > 0`).
    pub recovered_k: f64,
    /// Relative Frobenius residual `||D_+ - r D_-||_F / ||D_-||_F`.
    pub prop_residual: f64,
    /// Worst relative linearity residual on slice-0 random complement check.
    pub linearity_residual: f64,
    /// Worst relative prediction residual on the independent check slice.
    pub check_slice_residual: f64,
    /// Minimum generalized eigenvalue `lambda_j` before clamping to `[0, 1]`.
    pub min_eig_lambda: f64,
    /// Maximum generalized eigenvalue `lambda_j` before clamping to `[0, 1]`.
    pub max_eig_lambda: f64,
    /// Worst relative roundtrip error observed in the numerical sanity check.
    pub max_roundtrip_err: f64,
    /// Deployed spread reduction on untouched warmup draws.
    pub spread_reduction: f64,
    /// Smooth tanh bound `B_t` on `t` ensuring `|2 k t_tilde| <= 26 ln 2`.
    pub bound_t: f64,
}

/// Frozen conditional Gaussian transport `T: (t, z) -> x`.
///
/// The transported coordinate vector `u` packs the driver coordinate `t = u[0]` followed by
/// the `(d - 1)` conditional Gaussian coordinates `z = u[1..d]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CondGaussianTransport {
    dim: usize,
    /// Reference point `x_0` in target space.
    x0: Vec<f64>,
    /// Unit driver direction `a_hat` in target space (oriented so `k > 0`).
    driver: Vec<f64>,
    /// Orthonormal complement `U` (`d x (d - 1)`, row-major, columns are basis vectors `u_j`).
    complement: Vec<f64>,
    /// Cholesky factor `L_0` of `P(0)` (`m x m`, row-major lower-triangular, `m = d - 1`).
    l0: Vec<f64>,
    /// Orthogonal eigenvector matrix `Q` (`m x m`, row-major, columns are eigenvectors).
    q: Vec<f64>,
    /// `V = L_0^{-T} Q` (`m x m`, row-major) so `V^T P(0) V = I` and `V^T B V = diag(lambdas)`.
    v_mat: Vec<f64>,
    /// Precomputed fused basis `W = U V` (`d x m`, row-major) for SIMD `forward_into`.
    w_mat: Vec<f64>,
    /// Precomputed fused transpose `W^T = V^T U^T` (`m x d`, row-major) for SIMD `pullback_grad_into`.
    w_mat_t: Vec<f64>,
    /// Precomputed inverse basis `W_inv = Q^T L_0^T U^T` (`m x d`, row-major) for SIMD `inverse_into`.
    w_inv_mat: Vec<f64>,
    /// Clamped generalized eigenvalues `lambda_j in [0, 1]`.
    lambdas: Vec<f64>,
    /// Precomputed `ln(1 - lambda_j)` (`NEG_INFINITY` when `lambda_j == 1`).
    log_one_minus_lambda: Vec<f64>,
    /// Precomputed `ln(lambda_j)` (`NEG_INFINITY` when `lambda_j == 0`).
    log_lambda: Vec<f64>,
    /// Transformed mean-score coefficients `h_tilde_0..3 = V^T h_0..3` (length `m` each).
    h_tilde_0: Vec<f64>,
    h_tilde_1: Vec<f64>,
    h_tilde_2: Vec<f64>,
    h_tilde_3: Vec<f64>,
    /// Positive exponential rate `k` in `P(t) = A + exp(-2 k t_tilde) B`.
    rate_k: f64,
    /// Smooth log-domain bound `B_t = COND_GAUSS_MAX_EXPONENT / (2 k)`.
    bound_t: f64,
    /// Constant `ln|det V| = -ln|det L_0|`.
    log_abs_det_v: f64,
    /// Diagnostics captured when constructed.
    diagnostics: CondGaussianDiagnostics,
}

#[derive(Clone, Copy)]
struct SliceScalar {
    log_p: f64,
    dlog_p_dt: f64,
    m: f64,
    dm_dt: f64,
    inv_sqrt_p: f64,
    sqrt_p: f64,
}

impl CondGaussianTransport {
    /// Discover a hidden conditional Gaussian driver from warmup positions and metered
    /// gradient probes using default strict configuration.
    pub fn discover_and_fit(
        warmup_positions: &[Vec<f64>],
        eval: &mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
    ) -> (Option<Self>, CondGaussianDiagnostics) {
        Self::discover_and_fit_with_config(warmup_positions, &CondGaussianConfig::default(), eval)
    }

    /// Discover and fit with an explicit [`CondGaussianConfig`].
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn discover_and_fit_with_config(
        warmup_positions: &[Vec<f64>],
        cfg: &CondGaussianConfig,
        eval: &mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
    ) -> (Option<Self>, CondGaussianDiagnostics) {
        let mut diag = CondGaussianDiagnostics::default();
        fn reject(diag: &mut CondGaussianDiagnostics, reason: impl Into<String>) {
            diag.active = false;
            diag.reject_reason = Some(reason.into());
        }

        let Some(first) = warmup_positions.first() else {
            reject(&mut diag, "no warmup positions supplied");
            return (None, diag);
        };
        let d = first.len();
        diag.dim = d;
        if d < 4 {
            reject(
                &mut diag,
                format!("dimension {d} < 4 cannot identify a unique rank-3 intersection"),
            );
            return (None, diag);
        }
        if cfg.points_per_line < 7 || cfg.n_lines < cfg.min_accepted_lines {
            reject(&mut diag, "invalid line/point configuration");
            return (None, diag);
        }

        let finite_draws: Vec<&Vec<f64>> = warmup_positions
            .iter()
            .filter(|x| x.len() == d && x.iter().all(|v| v.is_finite()))
            .collect();
        if finite_draws.len() < 5 {
            reject(&mut diag, "fewer than 5 finite warmup positions");
            return (None, diag);
        }

        let (center, scales) = robust_center_and_scale(&finite_draws, d);
        let Some(anchors) = select_distinct_anchors(&finite_draws, &center, &scales, cfg.n_lines)
        else {
            reject(&mut diag, "fewer than 3 distinct warmup anchors");
            return (None, diag);
        };

        let mut probes_used = 0_usize;
        let mut metered = |x: &[f64]| -> Option<Vec<f64>> {
            probes_used += 1;
            let (lp, g) = eval(x)?;
            if !lp.is_finite() || g.len() != d || !g.iter().all(|v| v.is_finite()) {
                return None;
            }
            Some(g)
        };

        // ---- Step 1: Score-subspace intersection in standardized coordinates.
        let n_pts = cfg.points_per_line;
        let n_d2 = n_pts - 2;
        let half = (n_pts as f64 - 1.0) * 0.5;
        let mut projector_sum = vec![0.0_f64; d * d];
        let mut accepted = 0_usize;

        for line_idx in 0..cfg.n_lines {
            let anchor = anchors[line_idx % anchors.len()];
            let mut rng =
                Substream::new(cfg.seed, PhaseDomain::Pilot, 0xA11E_5101, line_idx as u64);
            // Draw affine-invariant direction from the empirical warmup covariance:
            // v = (1 / sqrt(N)) * sum_n r_n * (x_n - center), r_n ~ N(0, 1).
            // Guarantees a^T v ~ N(0, Var_warmup(a^T x)) under arbitrary rotations and shears.
            let mut v_orig = vec![0.0_f64; d];
            let inv_sqrt_n = 1.0 / (finite_draws.len() as f64).sqrt();
            for x_draw in &finite_draws {
                let r = rng.normal_f64() * inv_sqrt_n;
                for j in 0..d {
                    v_orig[j] += r * (x_draw[j] - center[j]);
                }
            }
            // Fallback to diagonal-scaled isotropic draw if the empirical combination collapsed.
            let v_std_norm: f64 = (0..d)
                .map(|j| {
                    let s = v_orig[j] / scales[j];
                    s * s
                })
                .sum::<f64>()
                .sqrt();
            if !v_std_norm.is_finite() || v_std_norm < 1e-12 {
                let u_dir: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                for j in 0..d {
                    v_orig[j] = u_dir[j] * scales[j];
                }
            }

            let mut step = cfg.line_step;
            let mut accepted_line = None;
            for attempt in 0..2 {
                let mut grads: Vec<Vec<f64>> = Vec::with_capacity(n_pts);
                let mut ok = true;
                let mut g_max_norm = 0.0_f64;
                for p_idx in 0..n_pts {
                    let s = (p_idx as f64 - half) * step;
                    let x_probe: Vec<f64> = (0..d).map(|j| anchor[j] + s * v_orig[j]).collect();
                    let Some(g_orig) = metered(&x_probe) else {
                        ok = false;
                        break;
                    };
                    // Standardized gradient: g_std = S * g_orig.
                    let g_std: Vec<f64> = (0..d).map(|j| scales[j] * g_orig[j]).collect();
                    g_max_norm = g_max_norm.max(dot(&g_std, &g_std).sqrt());
                    grads.push(g_std);
                }
                if !ok || g_max_norm <= 0.0 || !g_max_norm.is_finite() {
                    break;
                }

                // Second differences (column-major d x n_d2).
                let mut d2_cols: Vec<Vec<f64>> = Vec::with_capacity(n_d2);
                for k in 0..n_d2 {
                    let col: Vec<f64> = (0..d)
                        .map(|j| grads[k + 2][j] - 2.0 * grads[k + 1][j] + grads[k][j])
                        .collect();
                    d2_cols.push(col);
                }

                let Some((u_left, sigma)) = thin_svd_columns(&d2_cols, d) else {
                    break;
                };
                if sigma.len() < 4 || sigma[0] <= 0.0 || !sigma[0].is_finite() {
                    break;
                }
                let s1 = sigma[0];
                // If an endpoint exponential dominated the line (`s2/s1 < 1e-5`), retry once
                // with a smaller step so all three rank-3 singular directions are well-resolved.
                if attempt == 0 && sigma[1] < 1e-5 * s1 {
                    step *= 0.2;
                    continue;
                }
                if s1 <= cfg.min_non_affine_ratio * g_max_norm {
                    break;
                }
                if sigma[2] <= cfg.rank3_min_s3_ratio * s1 {
                    break;
                }
                if sigma[3] > cfg.rank3_max_s4_ratio * s1 {
                    break;
                }
                accepted_line = Some(u_left);
                break;
            }
            let Some(u_left) = accepted_line else {
                continue;
            };

            // Accumulate rank-3 projector P_i = U_3 U_3^T.
            for r in 0..d {
                for c in 0..=r {
                    let mut val = 0.0;
                    for col in u_left.iter().take(3) {
                        val += col[r] * col[c];
                    }
                    projector_sum[r * d + c] += val;
                    if r != c {
                        projector_sum[c * d + r] += val;
                    }
                }
            }
            accepted += 1;
        }

        diag.lines_accepted = accepted;
        if accepted < cfg.min_accepted_lines {
            diag.probes_used = probes_used;
            reject(
                &mut diag,
                format!(
                    "only {accepted} lines passed rank-3 signature (need >= {})",
                    cfg.min_accepted_lines
                ),
            );
            return (None, diag);
        }

        let (eig_vals, eig_vecs) = linalg::sym_eig(&projector_sum, d);
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| eig_vals[b].total_cmp(&eig_vals[a]));
        let m_lines = accepted as f64;
        let l1r = eig_vals[order[0]] / m_lines;
        let l2r = eig_vals[order[1]] / m_lines;
        let l3r = eig_vals.get(order[2]).copied().unwrap_or(0.0) / m_lines;
        diag.lambda1_ratio = l1r;
        diag.lambda2_ratio = l2r;
        // Normally a unique driver satisfies l1/m >= 0.999 and l2/m <= 0.95.
        // In strongly anisotropic centered hierarchies (e.g. mu vs theta with 100x scale ratio),
        // w_0 = nabla q_1(x_0) can align closely with mu across all lines, leaving a 2D
        // intersection (l1/m >= 0.999, l2/m > 0.95, l3/m <= 0.95). In that case Step 2 tests
        // both candidates and rejects any non-driver (constant-precision mu) immediately.
        let n_candidates = if l1r >= cfg.min_lambda1_ratio && l2r <= cfg.max_lambda2_ratio {
            1
        } else if l1r >= cfg.min_lambda1_ratio && l3r <= cfg.max_lambda2_ratio {
            2
        } else {
            diag.probes_used = probes_used;
            reject(
                &mut diag,
                format!(
                    "projector intersection not concentrated (l1/m={l1r:.6}, l2/m={l2r:.6}, l3/m={l3r:.6})"
                ),
            );
            return (None, diag);
        };

        let mut last_reject_reason = None;
        for cand_idx in 0..n_candidates {
            let top = order[cand_idx];
            let mut driver: Vec<f64> = (0..d).map(|j| eig_vecs[j * d + top] / scales[j]).collect();
            let drv_norm = dot(&driver, &driver).sqrt();
            if !drv_norm.is_finite() || drv_norm <= 0.0 {
                last_reject_reason = Some("degenerate recovered driver norm".to_owned());
                continue;
            }
            for v in &mut driver {
                *v /= drv_norm;
            }
            let (opt, mut cand_diag) = Self::fit_for_driver(
                &finite_draws,
                &anchors,
                &center,
                driver,
                cfg,
                &mut metered,
                diag.clone(),
            );
            if let Some(mut transport) = opt {
                drop(metered);
                cand_diag.probes_used = probes_used;
                transport.diagnostics = cand_diag.clone();
                return (Some(transport), cand_diag);
            }
            last_reject_reason.clone_from(&cand_diag.reject_reason);
            diag = cand_diag;
        }
        drop(metered);
        diag.probes_used = probes_used;
        reject(
            &mut diag,
            last_reject_reason
                .unwrap_or_else(|| "no candidate driver passed verification".to_owned()),
        );
        (None, diag)
    }

    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn fit_for_driver(
        finite_draws: &[&Vec<f64>],
        anchors: &[&Vec<f64>],
        center: &[f64],
        mut driver: Vec<f64>,
        cfg: &CondGaussianConfig,
        metered: &mut dyn FnMut(&[f64]) -> Option<Vec<f64>>,
        mut diag: CondGaussianDiagnostics,
    ) -> (Option<Self>, CondGaussianDiagnostics) {
        fn reject(diag: &mut CondGaussianDiagnostics, reason: impl Into<String>) {
            diag.active = false;
            diag.reject_reason = Some(reason.into());
        }
        let d = driver.len();

        // ---- Step 2: Exact slice precision & slope recovery.
        let mut t_draws: Vec<f64> = finite_draws
            .iter()
            .map(|x| dot(&driver, x) - dot(&driver, center))
            .collect();
        let t_med_offset = median_slice(&mut t_draws);
        let t_mad = mad_scale(&t_draws, t_med_offset);
        let delta = (0.5 * t_mad).max(1e-3);
        if !delta.is_finite() {
            reject(&mut diag, "non-finite slice spacing");
            return (None, diag);
        }

        // Choose anchor x0 whose driver coordinate is nearest the warmup median.
        let t_center_target = dot(&driver, center) + t_med_offset;
        let x0 = finite_draws
            .iter()
            .min_by(|a, b| {
                (dot(&driver, a) - t_center_target)
                    .abs()
                    .total_cmp(&(dot(&driver, b) - t_center_target).abs())
            })
            .map(|x| (*x).clone())
            .expect("non-empty finite_draws");

        let m = d - 1;
        let comp = householder_complement(&driver);

        // Compute per-complement-direction step size from warmup projection scales.
        let mut h_y = vec![0.0_f64; m];
        for (j, hj) in h_y.iter_mut().enumerate() {
            let mut proj: Vec<f64> = finite_draws
                .iter()
                .map(|x| {
                    let mut acc = 0.0;
                    for row in 0..d {
                        acc += comp[row * m + j] * (x[row] - x0[row]);
                    }
                    acc
                })
                .collect();
            let med = median_slice(&mut proj);
            let s = mad_scale(&proj, med);
            *hj = (0.25 * s).max(1e-4);
        }

        let eval_slice = |t: f64,
                          metered: &mut dyn FnMut(&[f64]) -> Option<Vec<f64>>|
         -> Option<(Vec<f64>, Vec<f64>)> {
            let base_x: Vec<f64> = (0..d).map(|row| x0[row] + t * driver[row]).collect();
            let g0 = metered(&base_x)?;
            let h_t = comp_transpose_mul(&comp, d, m, &g0);
            let mut p_mat = vec![0.0_f64; m * m];
            for j in 0..m {
                let step = h_y[j];
                let xp: Vec<f64> = (0..d)
                    .map(|row| base_x[row] + step * comp[row * m + j])
                    .collect();
                let gp = metered(&xp)?;
                let g_perp = comp_transpose_mul(&comp, d, m, &gp);
                for i in 0..m {
                    p_mat[i * m + j] = -(g_perp[i] - h_t[i]) / step;
                }
            }
            // Symmetrize P(t).
            for i in 0..m {
                for j in 0..i {
                    let sym = 0.5 * (p_mat[i * m + j] + p_mat[j * m + i]);
                    p_mat[i * m + j] = sym;
                    p_mat[j * m + i] = sym;
                }
            }
            Some((h_t, p_mat))
        };

        let Some((h_neg, p_neg)) = eval_slice(-delta, metered) else {
            reject(&mut diag, "failed to probe slice -delta");
            return (None, diag);
        };
        let Some((h_zero, p_zero)) = eval_slice(0.0, metered) else {
            reject(&mut diag, "failed to probe slice 0");
            return (None, diag);
        };
        let Some((h_pos, p_pos)) = eval_slice(delta, metered) else {
            reject(&mut diag, "failed to probe slice +delta");
            return (None, diag);
        };

        // Linearity check at slice 0 with an independent random complement vector.
        let mut chk_rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x51C0_0001, 0);
        let rand_y0: Vec<f64> = (0..m)
            .map(|j| chk_rng.normal_f64() * h_y[j] * 2.0)
            .collect();
        let x_lin: Vec<f64> = (0..d)
            .map(|row| {
                let mut acc = x0[row];
                for j in 0..m {
                    acc += comp[row * m + j] * rand_y0[j];
                }
                acc
            })
            .collect();
        let Some(g_lin) = metered(&x_lin) else {
            reject(&mut diag, "failed linearity probe at slice 0");
            return (None, diag);
        };
        let g_lin_perp = comp_transpose_mul(&comp, d, m, &g_lin);
        let pred_lin: Vec<f64> = (0..m)
            .map(|i| h_zero[i] - dot(&p_zero[i * m..(i + 1) * m], &rand_y0))
            .collect();
        let lin_err = rel_vec_err(&g_lin_perp, &pred_lin, &h_zero);
        diag.linearity_residual = lin_err;
        if !(lin_err <= cfg.max_slice_residual) {
            reject(
                &mut diag,
                format!("conditional score not affine at slice 0 (rel_err={lin_err:.3e})"),
            );
            return (None, diag);
        }

        // Check signed matrix proportionality D_+ = r D_-.
        let d_pos: Vec<f64> = (0..m * m).map(|k| p_pos[k] - p_zero[k]).collect();
        let d_neg: Vec<f64> = (0..m * m).map(|k| p_zero[k] - p_neg[k]).collect();
        let norm_p0 = frob_norm(&p_zero);
        let norm_dn = frob_norm(&d_neg);
        if !(norm_p0 > 0.0 && norm_dn > 1e-8 * norm_p0) {
            reject(
                &mut diag,
                "precision does not vary appreciably across slices",
            );
            return (None, diag);
        }
        let r = dot(&d_pos, &d_neg) / (norm_dn * norm_dn);
        if !r.is_finite() || r <= 0.0 || (r - 1.0).abs() < 1e-6 {
            reject(
                &mut diag,
                format!("invalid proportionality ratio r={r:.3e}"),
            );
            return (None, diag);
        }
        let prop_res = (0..m * m)
            .map(|k| {
                let diff = d_pos[k] - r * d_neg[k];
                diff * diff
            })
            .sum::<f64>()
            .sqrt()
            / norm_dn;
        diag.prop_residual = prop_res;
        if !(prop_res <= cfg.max_prop_residual) {
            reject(
                &mut diag,
                format!("matrix proportionality check failed (res={prop_res:.3e}, r={r:.4})"),
            );
            return (None, diag);
        }

        let mut k_rate = -r.ln() / (2.0 * delta);
        if !k_rate.is_finite() || k_rate.abs() < 1e-8 {
            reject(&mut diag, "degenerate recovered rate k");
            return (None, diag);
        }

        // Least-squares recovery of B from D_+ = (r - 1) B and D_- = (1 - r^{-1}) B.
        let c_p = r - 1.0;
        let c_n = 1.0 - 1.0 / r;
        let denom = c_p * c_p + c_n * c_n;
        let mut b_mat = vec![0.0_f64; m * m];
        let mut a_mat = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..=i {
                let idx = i * m + j;
                let idx_t = j * m + i;
                let bv = (c_p * d_pos[idx] + c_n * d_neg[idx]) / denom;
                let av = p_zero[idx] - bv;
                b_mat[idx] = bv;
                b_mat[idx_t] = bv;
                a_mat[idx] = av;
                a_mat[idx_t] = av;
            }
        }

        // Canonicalize orientation so k > 0 (flipping driver negates t).
        let mut h_neg_s = h_neg;
        let mut h_pos_s = h_pos;
        if k_rate < 0.0 {
            k_rate = -k_rate;
            for v in &mut driver {
                *v = -*v;
            }
            std::mem::swap(&mut h_neg_s, &mut h_pos_s);
        }
        diag.recovered_k = k_rate;

        // Solve the exact 4x4 system for h(t) = h0 + t h1 + exp(-2kt)(h2 + t h3).
        let kd = 2.0 * k_rate * delta;
        let u4 = if kd <= 3.0 { 2.0 } else { 0.5 };
        let t4 = u4 * delta;
        let x_t4: Vec<f64> = (0..d).map(|row| x0[row] + t4 * driver[row]).collect();
        let Some(g_t4) = metered(&x_t4) else {
            reject(&mut diag, "failed to probe 4th slice origin");
            return (None, diag);
        };
        let h_t4 = comp_transpose_mul(&comp, d, m, &g_t4);
        let ts = [-delta, 0.0, delta, t4];
        let hs = [&h_neg_s, &h_zero, &h_pos_s, &h_t4];
        let Some([h0, h1, h2, h3]) = fit_mean_score_terms(&ts, &hs, k_rate, m) else {
            reject(&mut diag, "failed to solve 4x4 mean-score system");
            return (None, diag);
        };

        // Independent 5th slice verification (checks both h(t5) and P(t5) * r5).
        let u5 = if kd <= 3.0 { -0.5 } else { 1.5 };
        let t5 = u5 * delta;
        let x_t5: Vec<f64> = (0..d).map(|row| x0[row] + t5 * driver[row]).collect();
        let Some(g_t5_0) = metered(&x_t5) else {
            reject(&mut diag, "failed to probe independent check slice origin");
            return (None, diag);
        };
        let h_t5_obs = comp_transpose_mul(&comp, d, m, &g_t5_0);
        let e5 = (-2.0 * k_rate * t5).exp();
        let h_t5_pred: Vec<f64> = (0..m)
            .map(|i| (h0[i] + t5 * h1[i]) + e5 * (h2[i] + t5 * h3[i]))
            .collect();
        let h5_err = rel_vec_err(&h_t5_obs, &h_t5_pred, &h_zero);

        let rand_y5: Vec<f64> = (0..m)
            .map(|j| chk_rng.normal_f64() * h_y[j] * 2.0)
            .collect();
        let x_t5_r: Vec<f64> = (0..d)
            .map(|row| {
                let mut acc = x_t5[row];
                for j in 0..m {
                    acc += comp[row * m + j] * rand_y5[j];
                }
                acc
            })
            .collect();
        let Some(g_t5_r) = metered(&x_t5_r) else {
            reject(
                &mut diag,
                "failed to probe independent check slice off-axis",
            );
            return (None, diag);
        };
        let g_t5_r_perp = comp_transpose_mul(&comp, d, m, &g_t5_r);
        let pred_t5_r: Vec<f64> = (0..m)
            .map(|i| {
                let mut py = 0.0;
                for j in 0..m {
                    py += (a_mat[i * m + j] + e5 * b_mat[i * m + j]) * rand_y5[j];
                }
                h_t5_pred[i] - py
            })
            .collect();
        let p5_err = rel_vec_err(&g_t5_r_perp, &pred_t5_r, &h_zero);

        // Also check off-axis prediction at slice 4!
        let rand_y4: Vec<f64> = (0..m)
            .map(|j| chk_rng.normal_f64() * h_y[j] * 2.0)
            .collect();
        let x_t4_r: Vec<f64> = (0..d)
            .map(|row| {
                let mut acc = x_t4[row];
                for j in 0..m {
                    acc += comp[row * m + j] * rand_y4[j];
                }
                acc
            })
            .collect();
        let Some(g_t4_r) = metered(&x_t4_r) else {
            reject(&mut diag, "failed to probe slice-4 off-axis check");
            return (None, diag);
        };
        let e4 = (-2.0 * k_rate * t4).exp();
        let g_t4_r_perp = comp_transpose_mul(&comp, d, m, &g_t4_r);
        let pred_t4_r: Vec<f64> = (0..m)
            .map(|i| {
                let mut py = 0.0;
                for j in 0..m {
                    py += (a_mat[i * m + j] + e4 * b_mat[i * m + j]) * rand_y4[j];
                }
                h_t4[i] - py
            })
            .collect();
        let p4_err = rel_vec_err(&g_t4_r_perp, &pred_t4_r, &h_zero);

        let check_err = h5_err.max(p5_err).max(p4_err);
        diag.check_slice_residual = check_err;
        if !(check_err <= cfg.max_slice_residual) {
            reject(
                &mut diag,
                format!(
                    "independent slice verification failed (h5={h5_err:.3e}, p5={p5_err:.3e}, p4={p4_err:.3e})"
                ),
            );
            return (None, diag);
        }

        // ---- Step 3: Simultaneous congruence diagonalization.
        let mut l0 = p_zero;
        if linalg::cholesky(&mut l0, m).is_err() {
            reject(&mut diag, "slice precision P(0) is not positive definite");
            return (None, diag);
        }
        let log_abs_det_v = -0.5 * linalg::chol_log_det(&l0, m);

        // Compute S = L_0^{-1} B L_0^{-T} symmetrically.
        let mut tmp = vec![0.0_f64; m * m];
        for j in 0..m {
            let mut col: Vec<f64> = (0..m).map(|i| b_mat[i * m + j]).collect();
            linalg::solve_lower(&l0, m, &mut col);
            for i in 0..m {
                tmp[i * m + j] = col[i];
            }
        }
        let mut s_mat = vec![0.0_f64; m * m];
        for i in 0..m {
            let mut row: Vec<f64> = (0..m).map(|j| tmp[i * m + j]).collect();
            linalg::solve_lower(&l0, m, &mut row);
            for j in 0..m {
                s_mat[i * m + j] = row[j];
            }
        }
        for i in 0..m {
            for j in 0..i {
                let sym = 0.5 * (s_mat[i * m + j] + s_mat[j * m + i]);
                s_mat[i * m + j] = sym;
                s_mat[j * m + i] = sym;
            }
        }

        let (raw_lambdas, q) = linalg::sym_eig(&s_mat, m);
        let min_l = raw_lambdas.iter().copied().fold(f64::INFINITY, f64::min);
        let max_l = raw_lambdas
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        diag.min_eig_lambda = min_l;
        diag.max_eig_lambda = max_l;
        if !min_l.is_finite()
            || !max_l.is_finite()
            || min_l < -cfg.max_psd_violation
            || max_l > 1.0 + cfg.max_psd_violation
        {
            reject(
                &mut diag,
                format!(
                    "generalized eigenvalues outside [0, 1] (min={min_l:.4e}, max={max_l:.4e})"
                ),
            );
            return (None, diag);
        }

        let lambdas: Vec<f64> = raw_lambdas.into_iter().map(|l| l.clamp(0.0, 1.0)).collect();
        let log_one_minus_lambda: Vec<f64> = lambdas
            .iter()
            .map(|&l| {
                if l >= 1.0 {
                    f64::NEG_INFINITY
                } else {
                    (-l).ln_1p()
                }
            })
            .collect();
        let log_lambda: Vec<f64> = lambdas
            .iter()
            .map(|&l| if l <= 0.0 { f64::NEG_INFINITY } else { l.ln() })
            .collect();

        // V = L_0^{-T} Q (column j of V is L_0^{-T} column j of Q).
        let mut v_mat = vec![0.0_f64; m * m];
        for j in 0..m {
            let mut col: Vec<f64> = (0..m).map(|i| q[i * m + j]).collect();
            linalg::solve_upper_t(&l0, m, &mut col);
            for i in 0..m {
                v_mat[i * m + j] = col[i];
            }
        }

        let h_tilde_0 = mat_t_mul(&v_mat, m, m, &h0);
        let h_tilde_1 = mat_t_mul(&v_mat, m, m, &h1);
        let h_tilde_2 = mat_t_mul(&v_mat, m, m, &h2);
        let h_tilde_3 = mat_t_mul(&v_mat, m, m, &h3);

        // Precompute fused forward/pullback/inverse bases via faer `Par::Seq` GEMM
        // (`FusedBasisPullback.lean`: `W = U V`, `W^T = V^T U^T`, `W_inv = Q^T L_0^T U^T`).
        let mut w_mat = vec![0.0_f64; d * m];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut w_mat, d, m),
            Accum::Replace,
            MatRef::from_row_major_slice(&comp, d, m),
            MatRef::from_row_major_slice(&v_mat, m, m),
            1.0,
            Par::Seq,
        );
        let mut w_mat_t = vec![0.0_f64; m * d];
        for i in 0..d {
            let src = &w_mat[i * m..(i + 1) * m];
            for j in 0..m {
                w_mat_t[j * d + i] = src[j];
            }
        }
        let mut qt_l0t = vec![0.0_f64; m * m];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut qt_l0t, m, m),
            Accum::Replace,
            MatRef::from_row_major_slice(&q, m, m).transpose(),
            MatRef::from_row_major_slice(&l0, m, m).transpose(),
            1.0,
            Par::Seq,
        );
        let mut w_inv_mat = vec![0.0_f64; m * d];
        faer::linalg::matmul::matmul(
            MatMut::from_row_major_slice_mut(&mut w_inv_mat, m, d),
            Accum::Replace,
            MatRef::from_row_major_slice(&qt_l0t, m, m),
            MatRef::from_row_major_slice(&comp, d, m).transpose(),
            1.0,
            Par::Seq,
        );

        let bound_t = COND_GAUSS_MAX_EXPONENT / (2.0 * k_rate);
        if !bound_t.is_finite() || bound_t <= 0.0 {
            reject(&mut diag, "non-finite smooth bound B_t");
            return (None, diag);
        }
        diag.bound_t = bound_t;

        let mut transport = Self {
            dim: d,
            x0,
            driver,
            complement: comp,
            l0,
            q,
            v_mat,
            w_mat,
            w_mat_t,
            w_inv_mat,
            lambdas,
            log_one_minus_lambda,
            log_lambda,
            h_tilde_0,
            h_tilde_1,
            h_tilde_2,
            h_tilde_3,
            rate_k: k_rate,
            bound_t,
            log_abs_det_v,
            diagnostics: CondGaussianDiagnostics::default(),
        };

        // ---- Step 4: Strict deployment gate.
        // (a) Meaningful scale contrast.
        if !(max_l > cfg.min_lambda_contrast) {
            reject(
                &mut diag,
                format!("insufficient scale contrast (max_lambda={max_l:.4})"),
            );
            return (None, diag);
        }

        // (b) Roundtrip & VJP sanity checks at representative extreme scales.
        let mut num_rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0xCA11_B8A7, 0);
        let mut worst_rt = 0.0_f64;
        let test_ts = [
            -2.0 * bound_t,
            -0.8 * bound_t,
            0.0,
            0.8 * bound_t,
            2.0 * bound_t,
        ];
        let mut x_buf = vec![0.0_f64; d];
        let mut u_rt = vec![0.0_f64; d];
        let mut grad_u = vec![0.0_f64; d];
        for &t_test in &test_ts {
            let mut u = vec![0.0_f64; d];
            u[0] = t_test;
            for uj in &mut u[1..] {
                *uj = num_rng.normal_f64();
            }
            let ld = transport.forward_into(&u, &mut x_buf);
            if !ld.is_finite() || !x_buf.iter().all(|v| v.is_finite()) {
                reject(&mut diag, "non-finite forward map at extreme scale");
                return (None, diag);
            }
            transport.inverse_into(&x_buf, &mut u_rt);
            if !u_rt.iter().all(|v| v.is_finite()) {
                reject(&mut diag, "non-finite inverse map at extreme scale");
                return (None, diag);
            }
            let err = (0..d).map(|j| (u_rt[j] - u[j]).powi(2)).sum::<f64>().sqrt()
                / (1.0 + dot(&u, &u).sqrt());
            worst_rt = worst_rt.max(err);
            if err > cfg.max_roundtrip_rel_err {
                reject(
                    &mut diag,
                    format!("roundtrip check failed at t={t_test:.2} (rel_err={err:.3e})"),
                );
                return (None, diag);
            }

            // Verify d/dt ln|det DT(u)| via central finite difference at this scale.
            let zero_gx = vec![0.0_f64; d];
            transport.pullback_grad_into(&u, &zero_gx, &mut grad_u);
            let h_fd = 1e-6 * (1.0 + t_test.abs());
            let mut u_p = u.clone();
            let mut u_m = u.clone();
            u_p[0] += h_fd;
            u_m[0] -= h_fd;
            let ld_p = transport.forward_into(&u_p, &mut x_buf);
            let ld_m = transport.forward_into(&u_m, &mut x_buf);
            let num_dld = (ld_p - ld_m) / (2.0 * h_fd);
            let err_dld = (grad_u[0] - num_dld).abs() / (1.0 + num_dld.abs());
            if !err_dld.is_finite() || err_dld > cfg.max_jacobian_rel_err {
                reject(
                    &mut diag,
                    format!("log-det derivative check failed at t={t_test:.2} (err={err_dld:.3e})"),
                );
                return (None, diag);
            }
        }
        diag.max_roundtrip_err = worst_rt;

        // (c) Profitable deployment check on untouched warmup draws.
        let active_js: Vec<usize> = transport
            .lambdas
            .iter()
            .enumerate()
            .filter_map(|(j, &l)| (l > cfg.min_lambda_contrast).then_some(j))
            .collect();
        if active_js.is_empty() {
            reject(&mut diag, "no active scaled conditional coordinates");
            return (None, diag);
        }
        let mut raw_log_radii = Vec::with_capacity(finite_draws.len());
        let mut trans_log_radii = Vec::with_capacity(finite_draws.len());
        let mut phi_vals = Vec::with_capacity(finite_draws.len());
        for draw in finite_draws {
            // Skip exact anchor draws used in Step 1 so the check evaluates untouched draws.
            if anchors.iter().any(|a| std::ptr::eq(*a, *draw)) && finite_draws.len() >= 16 {
                continue;
            }
            let (t, w_vec) = transport.to_driver_and_w(draw);
            let mut raw_sq = 0.0_f64;
            let mut trans_sq = 0.0_f64;
            let mut phi_sum = 0.0_f64;
            for &j in &active_js {
                let s = transport.slice_scalar(j, t);
                let raw_c = w_vec[j] - s.m;
                let z_c = s.sqrt_p * raw_c;
                raw_sq += raw_c * raw_c;
                trans_sq += z_c * z_c;
                phi_sum += -0.5 * s.log_p;
            }
            raw_log_radii.push(0.5 * raw_sq.max(1e-300).ln());
            trans_log_radii.push(0.5 * trans_sq.max(1e-300).ln());
            phi_vals.push(phi_sum / active_js.len() as f64);
        }
        let sr = (4.0 * (sd_winsorized(&raw_log_radii) - sd_winsorized(&trans_log_radii))).exp();
        let phi_spread = (4.0 * sd_winsorized(&phi_vals)).exp();
        diag.spread_reduction = sr;
        if !(sr.is_finite()
            && sr >= cfg.min_spread_reduction
            && phi_spread.is_finite()
            && phi_spread >= 1.25)
        {
            reject(
                &mut diag,
                format!(
                    "deployment unprofitable on warmup draws (spread_reduction={sr:.3}, phi_spread={phi_spread:.3})"
                ),
            );
            return (None, diag);
        }

        diag.active = true;
        transport.diagnostics = diag.clone();
        (Some(transport), diag)
    }

    /// Target dimension `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// True if this transport passed all discovery and deployment gates.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.diagnostics.active
    }

    /// Unit driver direction `a_hat` in target space (oriented so `k > 0`).
    #[must_use]
    pub fn driver(&self) -> &[f64] {
        &self.driver
    }

    /// Recovered exponential rate `k > 0`.
    #[must_use]
    pub fn rate_k(&self) -> f64 {
        self.rate_k
    }

    /// Maximum magnitude of `|2 k t_tilde|` (`26 ln 2`).
    #[must_use]
    pub fn max_log_scale(&self) -> f64 {
        COND_GAUSS_MAX_EXPONENT
    }

    /// Smooth tanh bound `B_t` on the driver coordinate `t`.
    #[must_use]
    pub fn bound_t(&self) -> f64 {
        self.bound_t
    }

    /// Clamped generalized eigenvalues `lambda_j in [0, 1]` of `B` relative to `P(0)`.
    #[must_use]
    pub fn lambdas(&self) -> &[f64] {
        &self.lambdas
    }

    /// Diagnostics produced during discovery and gating.
    #[must_use]
    pub fn diagnostics(&self) -> &CondGaussianDiagnostics {
        &self.diagnostics
    }

    /// Smooth `C^2` flat-top saturation map `t -> (t_tilde, dt_tilde / dt)` bounded strictly by
    /// `|t_tilde| < B_t` while remaining the exact identity `t_tilde = t` on `|t| <= 0.75 B_t`.
    ///
    /// Using bare `B_t tanh(t / B_t)` introduces cubic distortion `t^3 / (3 B_t^2)` even at
    /// moderate `t` (e.g. when warmup anchors `x_0` in a funnel neck so the opposite tail sits at
    /// `|t| ~ 0.5 B_t`), re-creating an artificial funnel across all `d - 1` child coordinates.
    /// Matching `t` identically on `[-0.75 B_t, +0.75 B_t]` and joining
    /// `sign(t) * (0.75 B_t + 0.25 B_t * tanh((|t| - 0.75 B_t) / (0.25 B_t)))` preserves `C^2`
    /// continuity (`t_tilde'' = 0` at `|t| = 0.75 B_t`), keeps `|2 k t_tilde| < 26 ln 2`, and
    /// eliminates all typical-set distortion.
    #[inline]
    fn smooth_t(&self, t: f64) -> (f64, f64) {
        let lin = 0.75 * self.bound_t;
        let abs_t = t.abs();
        if abs_t <= lin {
            (t, 1.0)
        } else {
            let wing = self.bound_t - lin;
            let th = ((abs_t - lin) / wing).tanh();
            let mag = lin + wing * th;
            (mag.copysign(t), 1.0 - th * th)
        }
    }

    /// Log-domain evaluation of `p_j(t)`, `log p_j(t)`, `m_j(t)`, and exact derivatives w.r.t. `t`.
    /// Safe for arbitrary `|s|` (including `|s| > 20`).
    #[inline]
    fn slice_scalar_log_domain(
        &self,
        j: usize,
        tt: f64,
        dtt: f64,
        s: f64,
        ds_dt: f64,
    ) -> SliceScalar {
        let u_j = self.h_tilde_0[j] + tt * self.h_tilde_1[j];
        let v_j = self.h_tilde_2[j] + tt * self.h_tilde_3[j];
        let du_dt = self.h_tilde_1[j] * dtt;
        let dv_dt = self.h_tilde_3[j] * dtt;

        let lam = self.lambdas[j];
        let (log_p, w, one_minus_w) = if lam <= 0.0 {
            (0.0, 0.0, 1.0)
        } else if lam >= 1.0 {
            (s, 1.0, 0.0)
        } else {
            let a = self.log_one_minus_lambda[j];
            let b = self.log_lambda[j] + s;
            let lp = log_add_exp(a, b);
            (lp, (b - lp).exp(), (a - lp).exp())
        };

        let inv_p = (-log_p).exp();
        let exp_s_over_p = (s - log_p).exp();
        let dlog_p_dt = w * ds_dt;

        let m = u_j * inv_p + v_j * exp_s_over_p;
        let dm_dt =
            (du_dt - u_j * dlog_p_dt) * inv_p + (dv_dt + v_j * one_minus_w * ds_dt) * exp_s_over_p;

        SliceScalar {
            log_p,
            dlog_p_dt,
            m,
            dm_dt,
            inv_sqrt_p: (-0.5 * log_p).exp(),
            sqrt_p: (0.5 * log_p).exp(),
        }
    }

    /// Stable evaluation of `p_j`, `log p_j`, `m_j`, and exact derivatives at arbitrary
    /// `(tt, dtt, s, ds_dt)`. Uses direct algebra for `|s| <= 20` and falls back to the
    /// overflow-free log-domain `log_add_exp` branch for `|s| > 20`.
    #[inline]
    fn slice_scalar_with_s(&self, j: usize, tt: f64, dtt: f64, s: f64, ds_dt: f64) -> SliceScalar {
        if s.abs() > COND_GAUSS_LOG_DOMAIN_THRESHOLD {
            return self.slice_scalar_log_domain(j, tt, dtt, s, ds_dt);
        }
        let exp_s = s.exp();
        let u_j = self.h_tilde_0[j] + tt * self.h_tilde_1[j];
        let v_j = self.h_tilde_2[j] + tt * self.h_tilde_3[j];
        let du_dt = self.h_tilde_1[j] * dtt;
        let dv_dt = self.h_tilde_3[j] * dtt;
        let lam = self.lambdas[j];
        let (log_p, inv_p, inv_sqrt_p, sqrt_p, exp_s_over_p, w, one_minus_w) = if lam <= 0.0 {
            (0.0, 1.0, 1.0, 1.0, exp_s, 0.0, 1.0)
        } else if lam >= 1.0 {
            let inv_p = 1.0 / exp_s;
            let inv_sqrt_p = inv_p.sqrt();
            (s, inv_p, inv_sqrt_p, exp_s.sqrt(), 1.0, 1.0, 0.0)
        } else {
            let one_minus_lam = 1.0 - lam;
            let p = one_minus_lam + lam * exp_s;
            let inv_p = 1.0 / p;
            let exp_s_over_p = exp_s * inv_p;
            (
                p.ln(),
                inv_p,
                inv_p.sqrt(),
                p.sqrt(),
                exp_s_over_p,
                lam * exp_s_over_p,
                one_minus_lam * inv_p,
            )
        };
        let dlog_p_dt = w * ds_dt;
        let m = (u_j + v_j * exp_s) * inv_p;
        let dm_dt =
            (du_dt - u_j * dlog_p_dt) * inv_p + (dv_dt + v_j * one_minus_w * ds_dt) * exp_s_over_p;
        SliceScalar {
            log_p,
            dlog_p_dt,
            m,
            dm_dt,
            inv_sqrt_p,
            sqrt_p,
        }
    }

    /// Stable evaluation of `p_j(t)`, `log p_j(t)`, `m_j(t)`, and exact derivatives w.r.t. `t`.
    #[inline]
    fn slice_scalar(&self, j: usize, t: f64) -> SliceScalar {
        let (tt, dtt) = self.smooth_t(t);
        let s = -2.0 * self.rate_k * tt;
        let ds_dt = -2.0 * self.rate_k * dtt;
        self.slice_scalar_with_s(j, tt, dtt, s, ds_dt)
    }

    /// Compute `(t, w)` where `t = a^T (x - x0)` and `w = W_inv (x - x0) = Q^T L_0^T U^T (x - x0)`.
    fn to_driver_and_w(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let d = self.dim;
        let m = d - 1;
        let mut w = vec![0.0_f64; m];
        let t = with_cond_gauss_scratch(d, |dx| {
            for i in 0..d {
                dx[i] = x[i] - self.x0[i];
            }
            let t = dot(&self.driver, dx);
            simd::gemv_row_major(&self.w_inv_mat, m, d, dx, &mut w);
            t
        });
        (t, w)
    }

    /// Forward map `x = T(u)` returning `(x, ln|det DT(u)|)`.
    #[must_use]
    pub fn forward(&self, u: &[f64]) -> (Vec<f64>, f64) {
        let mut x = vec![0.0_f64; self.dim];
        let ld = self.forward_into(u, &mut x);
        (x, ld)
    }

    /// Forward map `x = T(u)` into `x`; returns `ln|det DT(u)|`. Zero heap allocations per call.
    pub fn forward_into(&self, u: &[f64], x: &mut [f64]) -> f64 {
        let d = self.dim;
        let m = d - 1;
        let t = u[0];
        let (tt, dtt) = self.smooth_t(t);
        let s = -2.0 * self.rate_k * tt;
        let ds_dt = -2.0 * self.rate_k * dtt;

        let sum_log_p = with_cond_gauss_scratch(m, |w| {
            let mut sum_log_p = 0.0_f64;
            if s.abs() <= COND_GAUSS_LOG_DOMAIN_THRESHOLD {
                let exp_s = s.exp();
                let inv_exp_s = 1.0 / exp_s;
                let inv_sqrt_exp_s = inv_exp_s.sqrt();
                let mut prod_p = 1.0_f64;
                for j in 0..m {
                    let u_j = self.h_tilde_0[j] + tt * self.h_tilde_1[j];
                    let v_j = self.h_tilde_2[j] + tt * self.h_tilde_3[j];
                    let lam = self.lambdas[j];
                    let (m_j, inv_sqrt_p) = if lam <= 0.0 {
                        (u_j + v_j * exp_s, 1.0)
                    } else if lam >= 1.0 {
                        sum_log_p += s;
                        (u_j * inv_exp_s + v_j, inv_sqrt_exp_s)
                    } else {
                        let p = (1.0 - lam) + lam * exp_s;
                        let inv_p = 1.0 / p;
                        prod_p *= p;
                        if !(1e-100..=1e100).contains(&prod_p) {
                            sum_log_p += prod_p.ln();
                            prod_p = 1.0;
                        }
                        ((u_j + v_j * exp_s) * inv_p, inv_p.sqrt())
                    };
                    w[j] = m_j + inv_sqrt_p * u[1 + j];
                }
                if prod_p != 1.0 {
                    sum_log_p += prod_p.ln();
                }
            } else {
                for (j, wj) in w.iter_mut().enumerate() {
                    let sl = self.slice_scalar_log_domain(j, tt, dtt, s, ds_dt);
                    *wj = sl.m + sl.inv_sqrt_p * u[1 + j];
                    sum_log_p += sl.log_p;
                }
            }
            // x = x0 + t * driver + W w  (FusedBasisPullback.lean: W = U V).
            simd::gemv_row_major(&self.w_mat, d, m, w, x);
            for i in 0..d {
                x[i] += self.x0[i] + t * self.driver[i];
            }
            sum_log_p
        });
        self.log_abs_det_v - 0.5 * sum_log_p
    }

    /// Exact inverse `u = T^{-1}(x)`.
    #[must_use]
    pub fn inverse(&self, x: &[f64]) -> Vec<f64> {
        let mut u = vec![0.0_f64; self.dim];
        self.inverse_into(x, &mut u);
        u
    }

    /// Exact inverse `u = T^{-1}(x)` into `u`. Zero heap allocations per call.
    pub fn inverse_into(&self, x: &[f64], u: &mut [f64]) {
        let d = self.dim;
        let m = d - 1;
        with_cond_gauss_scratch(d + m, |scratch| {
            let (dx, w) = scratch.split_at_mut(d);
            for i in 0..d {
                dx[i] = x[i] - self.x0[i];
            }
            let t = dot(&self.driver, dx);
            simd::gemv_row_major(&self.w_inv_mat, m, d, dx, w);
            u[0] = t;
            let (tt, dtt) = self.smooth_t(t);
            let s = -2.0 * self.rate_k * tt;
            let ds_dt = -2.0 * self.rate_k * dtt;
            if s.abs() <= COND_GAUSS_LOG_DOMAIN_THRESHOLD {
                let exp_s = s.exp();
                let inv_exp_s = 1.0 / exp_s;
                let sqrt_exp_s = exp_s.sqrt();
                for j in 0..m {
                    let u_j = self.h_tilde_0[j] + tt * self.h_tilde_1[j];
                    let v_j = self.h_tilde_2[j] + tt * self.h_tilde_3[j];
                    let lam = self.lambdas[j];
                    let (m_j, sqrt_p) = if lam <= 0.0 {
                        (u_j + v_j * exp_s, 1.0)
                    } else if lam >= 1.0 {
                        (u_j * inv_exp_s + v_j, sqrt_exp_s)
                    } else {
                        let p = (1.0 - lam) + lam * exp_s;
                        let inv_p = 1.0 / p;
                        ((u_j + v_j * exp_s) * inv_p, p.sqrt())
                    };
                    u[1 + j] = sqrt_p * (w[j] - m_j);
                }
            } else {
                for (j, &wj) in w.iter().enumerate() {
                    let sl = self.slice_scalar_log_domain(j, tt, dtt, s, ds_dt);
                    u[1 + j] = sl.sqrt_p * (wj - sl.m);
                }
            }
        });
    }

    /// Gradient of `lp(T(u)) + ln|det DT(u)|` w.r.t. `u`, given `grad_x` at `x = T(u)`.
    #[must_use]
    pub fn log_density_grad_pullback(&self, u: &[f64], grad_x: &[f64]) -> Vec<f64> {
        let mut grad_u = vec![0.0_f64; self.dim];
        self.pullback_grad_into(u, grad_x, &mut grad_u);
        grad_u
    }

    /// Exact VJP pullback of `lp(T(u)) + ln|det DT(u)|` w.r.t. `u` into `grad_u`.
    /// Zero heap allocations per call.
    pub fn pullback_grad_into(&self, u: &[f64], grad_x: &[f64], grad_u: &mut [f64]) {
        let d = self.dim;
        let m = d - 1;
        let t = u[0];
        let g_t = dot(&self.driver, grad_x);
        let (tt, dtt) = self.smooth_t(t);
        let s = -2.0 * self.rate_k * tt;
        let ds_dt = -2.0 * self.rate_k * dtt;

        with_cond_gauss_scratch(m, |g_w| {
            // g_w = W^T grad_x = V^T (U^T grad_x)  (FusedBasisPullback.lean).
            simd::gemv_row_major(&self.w_mat_t, m, d, grad_x, g_w);
            let mut acc_dt = g_t;
            if s.abs() <= COND_GAUSS_LOG_DOMAIN_THRESHOLD {
                let exp_s = s.exp();
                let inv_exp_s = 1.0 / exp_s;
                let inv_sqrt_exp_s = inv_exp_s.sqrt();
                for j in 0..m {
                    let g_wj = g_w[j];
                    let u_j = self.h_tilde_0[j] + tt * self.h_tilde_1[j];
                    let v_j = self.h_tilde_2[j] + tt * self.h_tilde_3[j];
                    let du_dt = self.h_tilde_1[j] * dtt;
                    let dv_dt = self.h_tilde_3[j] * dtt;
                    let lam = self.lambdas[j];
                    let (inv_sqrt_p, dlog_p_dt, dm_dt) = if lam <= 0.0 {
                        (1.0, 0.0, du_dt + (dv_dt + v_j * ds_dt) * exp_s)
                    } else if lam >= 1.0 {
                        (
                            inv_sqrt_exp_s,
                            ds_dt,
                            (du_dt - u_j * ds_dt) * inv_exp_s + dv_dt,
                        )
                    } else {
                        let one_minus_lam = 1.0 - lam;
                        let p = one_minus_lam + lam * exp_s;
                        let inv_p = 1.0 / p;
                        let exp_s_over_p = exp_s * inv_p;
                        let w = lam * exp_s_over_p;
                        let one_minus_w = one_minus_lam * inv_p;
                        let dlog_p_dt = w * ds_dt;
                        let dm_dt = (du_dt - u_j * dlog_p_dt) * inv_p
                            + (dv_dt + v_j * one_minus_w * ds_dt) * exp_s_over_p;
                        (inv_p.sqrt(), dlog_p_dt, dm_dt)
                    };
                    let zj = u[1 + j];
                    grad_u[1 + j] = g_wj * inv_sqrt_p;
                    let dy_dt = dm_dt - 0.5 * dlog_p_dt * inv_sqrt_p * zj;
                    acc_dt += g_wj * dy_dt - 0.5 * dlog_p_dt;
                }
            } else {
                for j in 0..m {
                    let g_wj = g_w[j];
                    let sl = self.slice_scalar_log_domain(j, tt, dtt, s, ds_dt);
                    let zj = u[1 + j];
                    grad_u[1 + j] = g_wj * sl.inv_sqrt_p;
                    let dy_dt = sl.dm_dt - 0.5 * sl.dlog_p_dt * sl.inv_sqrt_p * zj;
                    acc_dt += g_wj * dy_dt - 0.5 * sl.dlog_p_dt;
                }
            }
            grad_u[0] = acc_dt;
        });
    }
}

/// Stable `ln(exp(a) + exp(b))`.
#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let lo = a.min(b);
    if !hi.is_finite() {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Exact thin SVD of `k` column vectors in `R^d` (`k <= d`, here `k = 5`), via
/// Householder QR reduction to `k x k` followed by one-sided Jacobi SVD.
/// Returns `(left_singular_vectors, singular_values)` sorted descending.
fn thin_svd_columns(cols: &[Vec<f64>], d: usize) -> Option<(Vec<Vec<f64>>, Vec<f64>)> {
    let k = cols.len();
    if k == 0 || k > d {
        return None;
    }
    // Pack into column-major `d x k` matrix A.
    let mut a = vec![0.0_f64; d * k];
    for (j, col) in cols.iter().enumerate() {
        if col.len() != d || !col.iter().all(|v| v.is_finite()) {
            return None;
        }
        a[j * d..(j + 1) * d].copy_from_slice(col);
    }

    // Householder QR of A (storing Householder vectors implicitly).
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut betas: Vec<f64> = Vec::with_capacity(k);
    for col in 0..k {
        let len = d - col;
        let mut v = vec![0.0_f64; len];
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let val = a[col * d + col + i];
            v[i] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() {
            return None;
        }
        let mut beta = 0.0;
        if norm > 0.0 {
            let alpha = if v[0] >= 0.0 { -norm } else { norm };
            v[0] -= alpha;
            let v_sq = dot(&v, &v);
            if v_sq > 0.0 {
                beta = 2.0 / v_sq;
            }
        }
        // Apply reflector to remaining columns col..k.
        if beta > 0.0 {
            for j in col..k {
                let mut dot_vj = 0.0_f64;
                for i in 0..len {
                    dot_vj += v[i] * a[j * d + col + i];
                }
                let scale = beta * dot_vj;
                for i in 0..len {
                    a[j * d + col + i] -= scale * v[i];
                }
            }
        }
        vs.push(v);
        betas.push(beta);
    }

    // Extract upper-triangular k x k matrix R (column-major).
    let mut r_cols = vec![vec![0.0_f64; k]; k];
    for j in 0..k {
        for i in 0..=j {
            r_cols[j][i] = a[j * d + i];
        }
    }

    // One-sided Jacobi SVD on the tiny k x k columns of R (no condition-number squaring!).
    let mut s_scale = 0.0_f64;
    for col in &r_cols {
        s_scale = s_scale.max(dot(col, col).sqrt());
    }
    if s_scale <= 0.0 || !s_scale.is_finite() {
        return None;
    }
    for _sweep in 0..60 {
        let mut converged = true;
        for p in 0..k {
            for q in p + 1..k {
                let alpha = dot(&r_cols[p], &r_cols[p]);
                let beta = dot(&r_cols[q], &r_cols[q]);
                let gamma = dot(&r_cols[p], &r_cols[q]);
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt().max(1e-300) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for i in 0..k {
                    let rp = r_cols[p][i];
                    let rq = r_cols[q][i];
                    r_cols[p][i] = c * rp - s * rq;
                    r_cols[q][i] = s * rp + c * rq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = r_cols
        .into_iter()
        .map(|col| {
            let sig = dot(&col, &col).sqrt();
            let u = if sig > 0.0 {
                col.into_iter().map(|v| v / sig).collect()
            } else {
                vec![0.0; k]
            };
            (sig, u)
        })
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let sigma: Vec<f64> = pairs.iter().map(|(s, _)| *s).collect();
    // Map left singular vectors back to R^d via Q (applying Householder reflectors in reverse).
    let mut left_vecs = Vec::with_capacity(k);
    for (_, u_small) in pairs {
        let mut full = vec![0.0_f64; d];
        full[..k].copy_from_slice(&u_small);
        for col in (0..k).rev() {
            let beta = betas[col];
            if beta <= 0.0 {
                continue;
            }
            let v = &vs[col];
            let mut dot_vf = 0.0_f64;
            for (i, &vi) in v.iter().enumerate() {
                dot_vf += vi * full[col + i];
            }
            let scale = beta * dot_vf;
            for (i, &vi) in v.iter().enumerate() {
                full[col + i] -= scale * vi;
            }
        }
        left_vecs.push(full);
    }

    Some((left_vecs, sigma))
}

/// Householder orthogonal complement `U` (`d x (d - 1)`, row-major) of unit vector `a`.
fn householder_complement(a: &[f64]) -> Vec<f64> {
    let d = a.len();
    let m = d - 1;
    let mut v = a.to_vec();
    let sign = if a[0] >= 0.0 { 1.0 } else { -1.0 };
    v[0] += sign;
    let v_sq = dot(&v, &v);
    let beta = if v_sq > 0.0 { 2.0 / v_sq } else { 0.0 };
    // Column j (1..d) of H = I - beta v v^T gives an orthonormal basis of a^perp.
    let mut u = vec![0.0_f64; d * m];
    for j in 0..m {
        let ej = j + 1;
        let scale = beta * v[ej];
        for i in 0..d {
            let id = if i == ej { 1.0 } else { 0.0 };
            u[i * m + j] = id - scale * v[i];
        }
    }
    u
}

/// Solve the 4x4 system `[1, t_i, e^{-2 k t_i}, t_i e^{-2 k t_i}] [h0, h1, h2, h3] = h_i`
/// for each of the `m` coordinates using Gaussian elimination with partial pivoting.
fn fit_mean_score_terms(
    ts: &[f64; 4],
    hs: &[&Vec<f64>; 4],
    k: f64,
    m: usize,
) -> Option<[Vec<f64>; 4]> {
    let mut a = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        let t = ts[i];
        let e = (-2.0 * k * t).exp();
        if !e.is_finite() {
            return None;
        }
        a[i] = [1.0, t, e, t * e];
    }
    let mut out = [vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    let mut aug = [[0.0_f64; 4]; 4];
    // Factorize once by tracking row pivots and multipliers (4x4 inverse via solving 4 RHS).
    let mut inv = [[0.0_f64; 4]; 4];
    for col in 0..4 {
        aug.copy_from_slice(&a);
        let mut rhs = [0.0_f64; 4];
        rhs[col] = 1.0;
        for p in 0..4 {
            let (pivot_row, pivot_abs) = (p..4)
                .map(|r| (r, aug[r][p].abs()))
                .max_by(|x, y| x.1.total_cmp(&y.1))?;
            if !pivot_abs.is_finite() || pivot_abs < 1e-14 {
                return None;
            }
            if pivot_row != p {
                aug.swap(p, pivot_row);
                rhs.swap(p, pivot_row);
            }
            let diag = aug[p][p];
            for r in p + 1..4 {
                let f = aug[r][p] / diag;
                for c in p..4 {
                    aug[r][c] -= f * aug[p][c];
                }
                rhs[r] -= f * rhs[p];
            }
        }
        let mut sol = [0.0_f64; 4];
        for r in (0..4).rev() {
            let mut sum = rhs[r];
            for c in r + 1..4 {
                sum -= aug[r][c] * sol[c];
            }
            sol[r] = sum / aug[r][r];
        }
        for r in 0..4 {
            inv[r][col] = sol[r];
        }
    }

    for j in 0..m {
        for r in 0..4 {
            let mut val = 0.0_f64;
            for c in 0..4 {
                val += inv[r][c] * hs[c][j];
            }
            if !val.is_finite() {
                return None;
            }
            out[r][j] = val;
        }
    }
    Some(out)
}

fn robust_center_and_scale(draws: &[&Vec<f64>], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut center = vec![0.0_f64; d];
    let mut scale = vec![1.0_f64; d];
    let mut col = Vec::with_capacity(draws.len());
    for j in 0..d {
        col.clear();
        for x in draws {
            col.push(x[j]);
        }
        let med = median_slice(&mut col);
        let s = mad_scale(&col, med);
        center[j] = med;
        scale[j] = if s.is_finite() && s > 1e-12 { s } else { 1.0 };
    }
    (center, scale)
}

fn select_distinct_anchors<'a>(
    draws: &[&'a Vec<f64>],
    center: &[f64],
    scale: &[f64],
    want: usize,
) -> Option<Vec<&'a Vec<f64>>> {
    let n = draws.len();
    let d = center.len();
    let mut picked: Vec<&'a Vec<f64>> = Vec::with_capacity(want);
    // Spread deterministic candidates evenly across the warmup history first, then fill.
    let stride = (n / want).max(1);
    for pass in 0..2 {
        for k in 0..n {
            if picked.len() >= want {
                break;
            }
            let idx = if pass == 0 { (k * stride) % n } else { k };
            let cand = draws[idx];
            let is_dup = picked.iter().any(|p| {
                let mut sq = 0.0_f64;
                for j in 0..d {
                    let diff = (cand[j] - p[j]) / scale[j];
                    sq += diff * diff;
                }
                sq < 1e-12
            });
            if !is_dup {
                picked.push(cand);
            }
        }
    }
    (picked.len() >= 3).then_some(picked)
}

fn comp_transpose_mul(comp: &[f64], d: usize, m: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; m];
    for i in 0..d {
        let vi = v[i];
        let row = &comp[i * m..(i + 1) * m];
        for j in 0..m {
            out[j] += row[j] * vi;
        }
    }
    out
}

fn mat_t_mul(mat: &[f64], rows: usize, cols: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; cols];
    for i in 0..rows {
        let vi = v[i];
        let row = &mat[i * cols..(i + 1) * cols];
        for j in 0..cols {
            out[j] += row[j] * vi;
        }
    }
    out
}

fn frob_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn rel_vec_err(obs: &[f64], pred: &[f64], ref_vec: &[f64]) -> f64 {
    let diff = obs
        .iter()
        .zip(pred)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let denom = dot(obs, obs)
        .sqrt()
        .max(dot(pred, pred).sqrt())
        .max(dot(ref_vec, ref_vec).sqrt())
        .max(1e-12);
    diff / denom
}

fn median_slice(v: &mut [f64]) -> f64 {
    let k = (v.len() - 1) / 2;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

#[allow(clippy::cast_precision_loss)]
fn mad_scale(values: &[f64], med: f64) -> f64 {
    let mut devs: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    let mad = median_slice(&mut devs) * 1.4826;
    if mad > 1e-12 && mad.is_finite() {
        return mad;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    var.sqrt()
}

#[allow(clippy::cast_precision_loss)]
fn sd_winsorized(y: &[f64]) -> f64 {
    let n = y.len();
    if n < 2 || !y.iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let mut sorted = y.to_vec();
    sorted.sort_by(f64::total_cmp);
    let lo_idx = ((n - 1) as f64 * 0.05).round() as usize;
    let hi_idx = ((n - 1) as f64 * 0.95).round() as usize;
    let lo = sorted[lo_idx];
    let hi = sorted[hi_idx];
    let mean = y.iter().map(|v| v.clamp(lo, hi)).sum::<f64>() / n as f64;
    let var = y
        .iter()
        .map(|v| {
            let c = v.clamp(lo, hi) - mean;
            c * c
        })
        .sum::<f64>()
        / n as f64;
    var.sqrt()
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    numenomics_core::simd::dot(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normals(rng: &mut Substream, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.normal_f64()).collect()
    }

    fn random_orth(rng: &mut Substream, d: usize) -> Vec<f64> {
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
        while cols.len() < d {
            let mut v = normals(rng, d);
            for _ in 0..2 {
                for b in &cols {
                    let c = dot(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b) {
                        *vi -= c * bi;
                    }
                }
            }
            let nrm = dot(&v, &v).sqrt();
            if nrm > 1e-6 {
                for vi in &mut v {
                    *vi /= nrm;
                }
                cols.push(v);
            }
        }
        // Row-major matrix with columns `cols`.
        let mut m = vec![0.0_f64; d * d];
        for (j, col) in cols.iter().enumerate() {
            for (i, &val) in col.iter().enumerate() {
                m[i * d + j] = val;
            }
        }
        m
    }

    /// Affine-transformed target `l_rot(z) = l(A^{-1}(z - shift))` with `A = Q diag(scale)`.
    struct AffineTarget<F> {
        d: usize,
        q: Vec<f64>,
        scale: Vec<f64>,
        shift: Vec<f64>,
        base: F,
    }

    impl<F: Fn(&[f64]) -> (f64, Vec<f64>)> AffineTarget<F> {
        fn eval(&self, z: &[f64]) -> (f64, Vec<f64>) {
            let d = self.d;
            let mut x = vec![0.0_f64; d];
            for j in 0..d {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += self.q[i * d + j] * (z[i] - self.shift[i]);
                }
                x[j] = acc / self.scale[j];
            }
            let (lp, gx) = (self.base)(&x);
            let mut gz = vec![0.0_f64; d];
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..d {
                    acc += self.q[i * d + j] * (gx[j] / self.scale[j]);
                }
                gz[i] = acc;
            }
            (lp, gz)
        }

        fn push(&self, x: &[f64]) -> Vec<f64> {
            let d = self.d;
            let mut z = self.shift.clone();
            for i in 0..d {
                for j in 0..d {
                    z[i] += self.q[i * d + j] * (self.scale[j] * x[j]);
                }
            }
            z
        }

        fn true_driver(&self, a_base: &[f64]) -> Vec<f64> {
            let d = self.d;
            let mut a = vec![0.0_f64; d];
            for i in 0..d {
                for j in 0..d {
                    a[i] += self.q[i * d + j] * (a_base[j] / self.scale[j]);
                }
            }
            let nrm = dot(&a, &a).sqrt();
            a.into_iter().map(|v| v / nrm).collect()
        }
    }

    /// Classic Eight Schools (centered): `x = (mu, log_tau, theta_1..theta_J)`.
    fn eight_schools_lp(x: &[f64], y: &[f64], sigma: &[f64]) -> (f64, Vec<f64>) {
        let j_n = y.len();
        let d = 2 + j_n;
        let mu = x[0];
        let log_tau = x[1];
        let inv_tau2 = (-2.0 * log_tau).exp();
        // mu ~ N(0, 5), log_tau ~ N(0, 1.5) + half-Cauchy(0, 5) Jacobian
        let mut lp =
            -0.5 * (mu / 5.0).powi(2) + log_tau - (1.0 + (2.0 * log_tau).exp() / 25.0).ln();
        let mut g = vec![0.0_f64; d];
        g[0] = -mu / 25.0;
        let tau2_over_25 = (2.0 * log_tau).exp() / 25.0;
        g[1] = 1.0 - 2.0 * tau2_over_25 / (1.0 + tau2_over_25);

        let mut q1_sum = 0.0_f64;
        for j in 0..j_n {
            let th = x[2 + j];
            let diff = th - mu;
            let obs_diff = th - y[j];
            let inv_sig2 = 1.0 / (sigma[j] * sigma[j]);
            lp += -0.5 * inv_tau2 * diff * diff - 0.5 * inv_sig2 * obs_diff * obs_diff;
            g[2 + j] = -inv_tau2 * diff - inv_sig2 * obs_diff;
            g[0] += inv_tau2 * diff;
            q1_sum += diff * diff;
        }
        g[1] += inv_tau2 * q1_sum;
        (lp, g)
    }

    fn eight_schools_data() -> (Vec<f64>, Vec<f64>) {
        (
            vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        )
    }

    /// Generate warmup draws ONLY in the wide mouth (`log_tau in [0.5, 3.0]`) to prove
    /// driver discovery never needs a warmup chain to visit the narrow neck!
    fn mouth_warmup_schools(
        rng: &mut Substream,
        j_n: usize,
        n: usize,
        log_tau_lo: f64,
        log_tau_hi: f64,
    ) -> Vec<Vec<f64>> {
        let mut draws = Vec::with_capacity(n);
        for _ in 0..n {
            let mu = 8.0 + 4.0 * rng.normal_f64();
            let log_tau = log_tau_lo + (log_tau_hi - log_tau_lo) * rng.uniform_f64();
            let tau = log_tau.exp();
            let mut x = vec![0.0_f64; 2 + j_n];
            x[0] = mu;
            x[1] = log_tau;
            for j in 0..j_n {
                x[2 + j] = mu + tau * rng.normal_f64();
            }
            draws.push(x);
        }
        draws
    }

    #[test]
    fn rotated_eight_schools_mouth_only_recovers_exact_driver_and_transport() {
        let (y, sigma) = eight_schools_data();
        let d = 10;
        for seed in 0..5 {
            let mut rng = Substream::new(100 + seed, PhaseDomain::Pilot, 0, 0);
            let target = AffineTarget {
                d,
                q: random_orth(&mut rng, d),
                scale: (0..d).map(|j| 10f64.powf(0.25 * j as f64 - 1.0)).collect(),
                shift: normals(&mut rng, d),
                base: |x: &[f64]| eight_schools_lp(x, &y, &sigma),
            };
            // Warmup draws strictly in the mouth (log_tau in [0.5, 3.0]).
            let warmup: Vec<Vec<f64>> = mouth_warmup_schools(&mut rng, 8, 80, 0.5, 3.0)
                .into_iter()
                .map(|x| target.push(&x))
                .collect();
            let (opt, diag) =
                CondGaussianTransport::discover_and_fit(&warmup, &mut |z| Some(target.eval(z)));
            let transport = opt.unwrap_or_else(|| panic!("seed {seed} rejected: {diag:?}"));
            assert!(transport.is_active());
            assert!(
                diag.probes_used <= 100,
                "too many probes: {}",
                diag.probes_used
            );

            let mut true_a = vec![0.0; d];
            true_a[1] = 1.0;
            let a_expected = target.true_driver(&true_a);
            let cos = dot(transport.driver(), &a_expected).abs();
            assert!(
                (1.0 - cos) < 1e-10,
                "seed {seed}: driver misalignment 1 - |cos| = {}",
                1.0 - cos
            );

            // Check exact roundtrip and VJP pullback against central finite differences
            // across physically valid driver values within the bounded region.
            let bt = transport.bound_t();
            for frac in [-0.4, -0.1, 0.0, 0.2, 0.5] {
                let t_test = frac * bt;
                let mut u = normals(&mut rng, d);
                u[0] = t_test;
                let (x, ld) = transport.forward(&u);
                let u_rt = transport.inverse(&x);
                for j in 0..d {
                    assert!(
                        (u_rt[j] - u[j]).abs() < 1e-8 * (1.0 + u[j].abs()),
                        "roundtrip j={j} t={t_test}: {} vs {}",
                        u_rt[j],
                        u[j]
                    );
                }
                let (lp_x, gx) = target.eval(&x);
                let grad_u = transport.log_density_grad_pullback(&u, &gx);
                let h = 1e-6 * (1.0 + t_test.abs());
                for j in 0..d {
                    let mut up = u.clone();
                    let mut um = u.clone();
                    up[j] += h;
                    um[j] -= h;
                    let (xp, ldp) = transport.forward(&up);
                    let (xm, ldm) = transport.forward(&um);
                    let num = ((target.eval(&xp).0 + ldp) - (target.eval(&xm).0 + ldm)) / (2.0 * h);
                    assert!(
                        (grad_u[j] - num).abs() < 1e-4 * (1.0 + num.abs()),
                        "VJP j={j} t={t_test}: {} vs {num} (lp={lp_x}, ld={ld})",
                        grad_u[j]
                    );
                }
            }
        }
    }

    #[test]
    fn rotated_few_group_recovers_exact_factorization() {
        // J = 4 groups (d = 6).
        let y = vec![12.0, -2.0, 5.0, 1.0];
        let sigma = vec![6.0, 8.0, 7.0, 9.0];
        let d = 6;
        let mut rng = Substream::new(202, PhaseDomain::Pilot, 0, 0);
        let target = AffineTarget {
            d,
            q: random_orth(&mut rng, d),
            scale: vec![0.5, 2.0, 1.0, 3.0, 0.7, 1.5],
            shift: normals(&mut rng, d),
            base: |x: &[f64]| eight_schools_lp(x, &y, &sigma),
        };
        let warmup: Vec<Vec<f64>> = mouth_warmup_schools(&mut rng, 4, 80, 0.5, 3.5)
            .into_iter()
            .map(|x| target.push(&x))
            .collect();
        let (opt, diag) =
            CondGaussianTransport::discover_and_fit(&warmup, &mut |z| Some(target.eval(z)));
        let transport = opt.unwrap_or_else(|| panic!("few-group rejected: {diag:?}"));
        let mut true_a = vec![0.0; d];
        true_a[1] = 1.0;
        let a_expected = target.true_driver(&true_a);
        let sin_err = (1.0 - dot(transport.driver(), &a_expected).abs().min(1.0))
            .max(0.0)
            .sqrt();
        assert!(sin_err < 1e-7, "driver angle sin={sin_err}");
        assert!(diag.spread_reduction > 2.0);
    }

    #[test]
    fn moving_center_model_with_cross_terms_is_recovered_exactly() {
        // Explicitly test h1 != 0 and h3 != 0 (linear cross terms in both q0 and q1!).
        let d = 7;
        let base_fn = |x: &[f64]| -> (f64, Vec<f64>) {
            let t = x[0];
            let e = (-2.0 * t).exp();
            let mut lp = -0.5 * t * t;
            let mut g = vec![0.0_f64; d];
            g[0] = -t;
            let mut q1_val = 0.0_f64;
            for j in 1..d {
                let c0 = 0.4 * (j as f64 - 3.0) * t;
                let c1 = -0.3 * (j as f64 - 2.0) * t;
                let d0 = x[j] - c0;
                let d1 = x[j] - c1;
                lp += -0.5 * d0 * d0 - 0.5 * e * d1 * d1;
                g[j] = -d0 - e * d1;
                g[0] += d0 * 0.4 * (j as f64 - 3.0) + e * d1 * (-0.3 * (j as f64 - 2.0));
                q1_val += -0.5 * d1 * d1;
            }
            g[0] += -2.0 * e * q1_val;
            (lp, g)
        };
        let mut rng = Substream::new(303, PhaseDomain::Pilot, 0, 0);
        let target = AffineTarget {
            d,
            q: random_orth(&mut rng, d),
            scale: vec![1.0; d],
            shift: normals(&mut rng, d),
            base: base_fn,
        };
        let warmup: Vec<Vec<f64>> = (0..100)
            .map(|_| {
                let t = -3.0 + 5.0 * rng.uniform_f64();
                let e = (-2.0 * t).exp();
                let mut x = vec![0.0_f64; d];
                x[0] = t;
                let p = 1.0 + e;
                let s = p.sqrt().recip();
                for j in 1..d {
                    let c0 = 0.4 * (j as f64 - 3.0) * t;
                    let c1 = -0.3 * (j as f64 - 2.0) * t;
                    let mean_j = (c0 + e * c1) / p;
                    x[j] = mean_j + s * rng.normal_f64();
                }
                target.push(&x)
            })
            .collect();
        let (opt, diag) =
            CondGaussianTransport::discover_and_fit(&warmup, &mut |z| Some(target.eval(z)));
        let transport = opt.unwrap_or_else(|| panic!("moving-center rejected: {diag:?}"));
        let u = normals(&mut rng, d);
        let (x, _) = transport.forward(&u);
        let (_, gx) = target.eval(&x);
        let grad_u = transport.log_density_grad_pullback(&u, &gx);
        let h = 1e-6;
        for j in 0..d {
            let mut up = u.clone();
            let mut um = u.clone();
            up[j] += h;
            um[j] -= h;
            let (xp, ldp) = transport.forward(&up);
            let (xm, ldm) = transport.forward(&um);
            let num = ((target.eval(&xp).0 + ldp) - (target.eval(&xm).0 + ldm)) / (2.0 * h);
            assert!(
                (grad_u[j] - num).abs() < 1e-6 * (1.0 + num.abs()),
                "moving-center VJP j={j}: {} vs {num}",
                grad_u[j]
            );
        }
    }

    #[test]
    fn zero_false_positives_on_non_family_targets() {
        let d = 8;
        // 1. Gaussian
        let mut rng = Substream::new(401, PhaseDomain::Pilot, 0, 0);
        let draws: Vec<Vec<f64>> = (0..80).map(|_| normals(&mut rng, d)).collect();
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&draws, &mut |x| {
            let lp = -0.5 * dot(x, x);
            let g = x.iter().map(|v| -v).collect();
            Some((lp, g))
        });
        assert!(opt.is_none(), "Gaussian falsely accepted: {diag:?}");

        // 2. Multivariate Student-t (nu = 5)
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&draws, &mut |x| {
            let nu = 5.0;
            let r2 = dot(x, x);
            let lp = -0.5 * (nu + d as f64) * (1.0 + r2 / nu).ln();
            let k = (nu + d as f64) / (nu + r2);
            let g = x.iter().map(|v| -k * v).collect();
            Some((lp, g))
        });
        assert!(opt.is_none(), "Student-t falsely accepted: {diag:?}");

        // 3. Twisted Banana (multi-dimensional Rosenbrock)
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&draws, &mut |x| {
            let mut lp = -0.5 * x[0] * x[0];
            let mut g = vec![0.0_f64; d];
            g[0] = -x[0];
            for j in 1..d {
                let r = x[j] - 0.5 * (x[0] * x[0] - 1.0);
                lp += -0.5 * r * r;
                g[j] = -r;
                g[0] += r * x[0];
            }
            Some((lp, g))
        });
        assert!(opt.is_none(), "Banana falsely accepted: {diag:?}");

        // 4. GARCH-like (variance depends nonlinearly on previous state, not single exp(-2 a^T x))
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&draws, &mut |x| {
            let mut lp = -0.5 * x[0] * x[0];
            let mut g = vec![0.0_f64; d];
            g[0] = -x[0];
            for j in 1..d {
                let v = 0.2 + 0.8 * x[j - 1] * x[j - 1];
                lp += -0.5 * v.ln() - 0.5 * x[j] * x[j] / v;
                g[j] -= x[j] / v;
                g[j - 1] += (-0.5 / v + 0.5 * x[j] * x[j] / (v * v)) * (1.6 * x[j - 1]);
            }
            Some((lp, g))
        });
        assert!(opt.is_none(), "GARCH falsely accepted: {diag:?}");

        // 5. Noncentered Eight Schools (contains both exp(t) and exp(2t) terms -> rank > 3!)
        let (y, sigma) = eight_schools_data();
        let nc_draws: Vec<Vec<f64>> = (0..80)
            .map(|_| {
                let mut x = normals(&mut rng, 10);
                x[1] = 0.5 + 2.0 * rng.uniform_f64();
                x
            })
            .collect();
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&nc_draws, &mut |x| {
            let mu = x[0];
            let log_tau = x[1];
            let tau = log_tau.exp();
            let mut lp =
                -0.5 * (mu / 5.0).powi(2) + log_tau - (1.0 + (2.0 * log_tau).exp() / 25.0).ln();
            let mut g = vec![0.0_f64; 10];
            g[0] = -mu / 25.0;
            let r25 = (2.0 * log_tau).exp() / 25.0;
            g[1] = 1.0 - 2.0 * r25 / (1.0 + r25);
            for j in 0..8 {
                let z = x[2 + j];
                let th = mu + tau * z;
                let inv_s2 = 1.0 / (sigma[j] * sigma[j]);
                let diff = th - y[j];
                lp += -0.5 * z * z - 0.5 * diff * diff * inv_s2;
                g[2 + j] = -z - diff * inv_s2 * tau;
                g[0] -= diff * inv_s2;
                g[1] -= diff * inv_s2 * tau * z;
            }
            Some((lp, g))
        });
        assert!(
            opt.is_none(),
            "Noncentered Eight Schools falsely accepted: {diag:?}"
        );
    }

    #[test]
    fn smooth_low_contrast_model_is_gated_out() {
        // Simulate a BLR-like model where log_sigma varies by only ~0.04 SD in warmup.
        let d = 8;
        let mut rng = Substream::new(505, PhaseDomain::Pilot, 0, 0);
        let draws: Vec<Vec<f64>> = (0..100)
            .map(|_| {
                let mut x = normals(&mut rng, d);
                x[0] = 0.04 * rng.normal_f64();
                for xj in &mut x[1..] {
                    *xj *= 0.2;
                }
                x
            })
            .collect();
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&draws, &mut |x| {
            let log_sig = x[0];
            let inv_s2 = (-2.0 * log_sig).exp();
            let mut lp = -0.5 * (log_sig / 0.04).powi(2);
            let mut g = vec![0.0_f64; d];
            g[0] = -log_sig / (0.04 * 0.04);
            let mut q1 = 0.0;
            for j in 1..d {
                lp += -0.5 * 20.0 * x[j] * x[j] - 0.5 * inv_s2 * x[j] * x[j];
                g[j] = -(20.0 + inv_s2) * x[j];
                q1 += x[j] * x[j];
            }
            g[0] += inv_s2 * q1;
            Some((lp, g))
        });
        assert!(
            opt.is_none(),
            "low-contrast BLR-like model should not deploy: {diag:?}"
        );
    }

    #[test]
    fn neck_anchored_funnel_stays_exact_in_opposite_tail_and_smooth_t_is_c2() {
        // Warmup draws anchored deep in the funnel neck (v in [-9, -5], x0[0] ~ -7).
        // Exploring the opposite wide tail v = +5 requires t = v - x0[0] ~ +12, which must
        // remain free of tanh-saturation distortion so the flattened target stays exact N(0, I).
        let d = 70_usize;
        let eval_funnel = |x: &[f64]| -> (f64, Vec<f64>) {
            let v = x[0];
            let inv_var = (-v).exp();
            let mut g = vec![0.0_f64; d];
            let mut sum_sq = 0.0_f64;
            for j in 1..d {
                sum_sq += x[j] * x[j];
                g[j] = -x[j] * inv_var;
            }
            let m = (d - 1) as f64;
            let lp = -0.5 * (v * v) / 9.0 - 0.5 * m * v - 0.5 * sum_sq * inv_var;
            g[0] = -v / 9.0 - 0.5 * m + 0.5 * sum_sq * inv_var;
            (lp, g)
        };
        let mut rng = Substream::new(707, PhaseDomain::Pilot, 0, 0);
        let warmup: Vec<Vec<f64>> = (0..120)
            .map(|_| {
                let v = -9.0 + 4.0 * rng.uniform_f64();
                let s = (0.5 * v).exp();
                let mut x = vec![0.0_f64; d];
                x[0] = v;
                for xj in &mut x[1..] {
                    *xj = s * rng.normal_f64();
                }
                x
            })
            .collect();

        let (opt, diag) =
            CondGaussianTransport::discover_and_fit(&warmup, &mut |x| Some(eval_funnel(x)));
        let transport = opt.unwrap_or_else(|| panic!("neck-anchored funnel rejected: {diag:?}"));
        let bt = transport.bound_t();

        // Check exact identity on |t| <= 0.75 * B_t, C^2 continuity across the junction, and
        // strict bound |t_tilde| <= B_t in the extreme tails.
        let lin = 0.75 * bt;
        for &t in &[-lin, -0.5 * bt, 0.0, 0.5 * bt, lin] {
            let (tt, dtt) = transport.smooth_t(t);
            assert_eq!(tt, t);
            assert_eq!(dtt, 1.0);
        }
        let eps = 1e-6 * bt;
        let (tt_l, dtt_l) = transport.smooth_t(lin - eps);
        let (tt_r, dtt_r) = transport.smooth_t(lin + eps);
        assert!((tt_r - tt_l - 2.0 * eps).abs() < 1e-10 * bt);
        assert!((dtt_l - 1.0).abs() < 1e-12);
        assert!((dtt_r - 1.0).abs() < 1e-9);
        // Second derivative d(dtt)/dt vanishes at the junction (`C^2` join).
        let d2_right = (dtt_r - 1.0) / eps;
        assert!(
            d2_right.abs() < 1e-4,
            "expected C^2 join, got d2={d2_right}"
        );
        for &t_ext in &[-100.0 * bt, 100.0 * bt] {
            let (tt, dtt) = transport.smooth_t(t_ext);
            assert!(tt.is_finite() && tt.abs() <= bt);
            assert!(dtt.is_finite() && (0.0..=1.0).contains(&dtt));
        }

        // At v = +5.0 (t = v - x0[0] ~ +12.0), the flattened target must still be exact
        // N(0, 9) x N(0, I_{d-1}) with zero conditional variance inflation or driver coupling.
        let v_wide = 5.0_f64;
        let s_wide = (0.5 * v_wide).exp();
        let mut x_wide = vec![0.0_f64; d];
        x_wide[0] = v_wide;
        for xj in &mut x_wide[1..] {
            *xj = s_wide * rng.normal_f64();
        }
        let u_wide = transport.inverse(&x_wide);
        assert!(
            u_wide[0].abs() > 10.0 && u_wide[0].abs() < lin,
            "expected off-center wide-tail t in (10, {lin:.2}), got {:.2}",
            u_wide[0]
        );
        let (_, gx_wide) = eval_funnel(&x_wide);
        let grad_u = transport.log_density_grad_pullback(&u_wide, &gx_wide);
        assert!(
            (grad_u[0] - (-v_wide / 9.0)).abs() < 1e-7,
            "driver gradient distorted at v={v_wide}: got {}, expected {}",
            grad_u[0],
            -v_wide / 9.0
        );
        for j in 1..d {
            assert!(
                (grad_u[j] - (-u_wide[j])).abs() < 1e-7 * (1.0 + u_wide[j].abs()),
                "child j={j} distorted at v={v_wide}: got {}, expected {}",
                grad_u[j],
                -u_wide[j]
            );
        }

        // Verify exact VJP pullback across the smooth_t junction and saturation shoulder.
        for frac in [-1.5, -0.9, -0.76, -0.75, -0.74, 0.74, 0.75, 0.76, 0.9, 1.5] {
            let mut u = normals(&mut rng, d);
            u[0] = frac * bt;
            let (x, _) = transport.forward(&u);
            let (_, gx) = eval_funnel(&x);
            let gu = transport.log_density_grad_pullback(&u, &gx);
            let h = 1e-6 * (1.0 + u[0].abs());
            let mut up = u.clone();
            let mut um = u.clone();
            up[0] += h;
            um[0] -= h;
            let (xp, ldp) = transport.forward(&up);
            let (xm, ldm) = transport.forward(&um);
            let num = ((eval_funnel(&xp).0 + ldp) - (eval_funnel(&xm).0 + ldm)) / (2.0 * h);
            assert!(
                (gu[0] - num).abs() < 1e-4 * (1.0 + num.abs()),
                "VJP across smooth_t at frac={frac}: {} vs {num}",
                gu[0]
            );
        }
    }

    #[test]
    fn extreme_exponent_saturation_matches_log_domain_and_finite_diff() {
        let (y, sigma) = eight_schools_data();
        let d = 10;
        let mut rng = Substream::new(606, PhaseDomain::Pilot, 0, 0);
        let target = AffineTarget {
            d,
            q: random_orth(&mut rng, d),
            scale: vec![1.0; d],
            shift: normals(&mut rng, d),
            base: |x: &[f64]| eight_schools_lp(x, &y, &sigma),
        };
        let warmup: Vec<Vec<f64>> = mouth_warmup_schools(&mut rng, 8, 80, 0.5, 3.0)
            .into_iter()
            .map(|x| target.push(&x))
            .collect();
        let (opt, diag) =
            CondGaussianTransport::discover_and_fit(&warmup, &mut |z| Some(target.eval(z)));
        let transport = opt.unwrap_or_else(|| panic!("failed fit: {diag:?}"));

        // 1. Direct parity check of `slice_scalar_with_s` vs `slice_scalar_log_domain` across
        // both fast-path (`|s| <= 20`) and extreme saturated exponents (`|s| = 25, 30, 100`).
        for &s in &[
            -100.0, -30.0, -25.0, -18.0, -5.0, 0.0, 5.0, 18.0, 25.0, 30.0, 100.0,
        ] {
            let tt = -s / (2.0 * transport.rate_k());
            let dtt = 0.25;
            let ds_dt = -2.0 * transport.rate_k() * dtt;
            for j in 0..(d - 1) {
                let got = transport.slice_scalar_with_s(j, tt, dtt, s, ds_dt);
                let want = transport.slice_scalar_log_domain(j, tt, dtt, s, ds_dt);
                for (name, a, b) in [
                    ("log_p", got.log_p, want.log_p),
                    ("dlog_p_dt", got.dlog_p_dt, want.dlog_p_dt),
                    ("m", got.m, want.m),
                    ("dm_dt", got.dm_dt, want.dm_dt),
                    ("inv_sqrt_p", got.inv_sqrt_p, want.inv_sqrt_p),
                    ("sqrt_p", got.sqrt_p, want.sqrt_p),
                ] {
                    assert!(a.is_finite(), "s={s} j={j} {name} not finite: {a}");
                    let tol = 1e-12 * (1.0 + b.abs());
                    assert!(
                        (a - b).abs() <= tol,
                        "s={s} j={j} {name}: got={a} vs ref={b} (diff={:.3e})",
                        (a - b).abs()
                    );
                }
            }
        }

        // 2. End-to-end forward/inverse/pullback finiteness and FD parity at saturated `t`.
        let bt = transport.bound_t();
        for &mult in &[-100.0, -30.0, -25.0, -1.5, 1.5, 25.0, 30.0, 100.0] {
            let mut u = normals(&mut rng, d);
            u[0] = mult * bt;
            let mut x = vec![0.0; d];
            let ld = transport.forward_into(&u, &mut x);
            assert!(ld.is_finite() && x.iter().all(|v| v.is_finite()));
            let mut u_rt = vec![0.0; d];
            transport.inverse_into(&x, &mut u_rt);
            assert!(u_rt.iter().all(|v| v.is_finite()));
            for j in 0..d {
                assert!(
                    (u_rt[j] - u[j]).abs() < 1e-6 * (1.0 + u[j].abs()),
                    "mult={mult} roundtrip j={j}: {} vs {}",
                    u_rt[j],
                    u[j]
                );
            }
            // Pull back a smooth bounded log-density `lp(x) = -0.5 * ln(1 + ||x||^2)` so values
            // stay O(1) even when `||x|| ~ 10^6`, keeping central FD free of catastrophic
            // cancellation at `|t| = 100 * bound_t`.
            let r2 = dot(&x, &x);
            let inv = 1.0 / (1.0 + r2);
            let gx: Vec<f64> = x.iter().map(|&v| -v * inv).collect();
            let mut gu = vec![0.0; d];
            transport.pullback_grad_into(&u, &gx, &mut gu);
            assert!(gu.iter().all(|v| v.is_finite()));
            let eval_f = |pt: &[f64]| {
                let (xp, ldp) = transport.forward(pt);
                -0.5 * (1.0 + dot(&xp, &xp)).ln() + ldp
            };
            for j in [0, 1, d - 1] {
                let h = 1e-5 * (1.0 + u[j].abs());
                let fd_step = |step: f64| {
                    let mut up = u.clone();
                    let mut um = u.clone();
                    up[j] += step;
                    um[j] -= step;
                    (eval_f(&up) - eval_f(&um)) / (2.0 * step)
                };
                let num = (4.0 * fd_step(0.5 * h) - fd_step(h)) / 3.0;
                assert!(
                    (gu[j] - num).abs() < 1e-7 * (1.0 + num.abs()),
                    "mult={mult} FD j={j}: got={} vs num={num}",
                    gu[j]
                );
            }
        }
    }
}
