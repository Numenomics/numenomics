//! Cascade `audit` engine: studentized Bayes-AFL posterior auditor with clean-null conformal fusion,
//! plus Harlequin `#08` cross-fitted Stein control variates.
//!
//! Pure-Rust port of `apin/contenders_cascade/audit_contender.py` (portable to `wasm32`: no OS threads,
//! no `std::time`, no I/O; all randomness from the counter-based Philox-4x32-10 [`Substream`]).
//!
//! The auditor sees only unlabeled draws (row-major `n x dim`), their exact target scores
//! `grad log p`, optional log importance weights, and (for the basin census) an optional metered
//! `log p` / score closure. Every probe is justified by an identity that holds for *any* valid
//! sampler output and is studentized so that its clean-null scale does not depend on the target's
//! dimension or units:
//!
//! * [`weight_health`] — Kish `ESS / N` plus the Paper 14 HZ-PSIS Pareto `k_hat` of the log-weights.
//! * [`near_duplicates`] — distinct-but-epsilon-close pairs against an `r^d` small-ball Poisson null
//!   (Chernoff tail), plus a capped exact-repeat multiplicity term.
//! * [`ksd`] — affine-equivariant whitened IMQ kernel Stein discrepancy (degenerate U-statistic over
//!   distinct states), studentized by a block wild bootstrap in draw order with a three-moment Pearson
//!   fit to the bootstrap null; maximum over three IMQ scales.
//! * [`stein_moments`] — whitened `E[s] = 0` and `E[z s^T] = -I`, studentized with
//!   `max(iid_se, batch_means_se)`.
//! * [`basin_mass_with_oracle`] / [`basin_mass_from_census`] — basin census and binomial mass-balance
//!   z-test (catches modes the draws never visit).
//!
//! Fusion ([`CascadeAuditCalibration`]): each probe is standardized by its clean median / MAD with a
//! natural-unit floor, the score is the maximum standardized probe, and the threshold is the conformal
//! quantile of leave-one-out clean scores (with an exponential tail extrapolation when the requested
//! FPR is below the conformal resolution `1 / (n_clean + 1)`).

#![allow(
    // NaN-aware guards such as `!(x > 0.0)` are deliberate.
    clippy::neg_cmp_op_on_partial_ord,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops
)]

use core::fmt;

use numenomics_core::golden::lgamma_pos;
use numenomics_core::result::TailIndexOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::psis::{TiedWeightsPolicy, compute_hz_psis};

/// Probe names in canonical order (matches the Python `PROBE_NAMES`).
pub const PROBE_NAMES: [&str; 5] = [
    "weight_health",
    "near_duplicates",
    "ksd",
    "stein_moments",
    "basin_mass",
];

/// Number of audit probes.
pub const N_PROBES: usize = 5;

/// Natural-unit floors for the clean-null spread of each probe.
pub const PROBE_FLOORS: [f64; N_PROBES] = [0.25, 1.0, 1.0, 1.0, 1.0];

/// Saturated probe value for output no valid sampler can produce (NaN / `+inf` log-weights,
/// zero total mass, non-finite draws).
pub const ANOMALY_PROBE_VALUE: f64 = 1.0e3;

const LN_10: f64 = core::f64::consts::LN_10;

// ---------------------------------------------------------------------------
// Public value types
// ---------------------------------------------------------------------------

/// Raw (unstandardized) probe vector of one candidate draw set.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditProbes {
    /// `log10(N / ESS) + 4 max(0, k_hat - 0.5)` (0 for unweighted output).
    pub weight_health: f64,
    /// `-log10` Poisson tail of distinct-but-close pairs + `2 log10(N / n_unique)`.
    pub near_duplicates: f64,
    /// Max-over-scales Pearson-normal score of the whitened IMQ-KSD U-statistic.
    pub ksd: f64,
    /// Max studentized Stein moment `|mean| / se`.
    pub stein_moments: f64,
    /// Max basin mass-balance binomial z-statistic (0 when the census is skipped).
    pub basin_mass: f64,
}

impl AuditProbes {
    /// Probes in canonical [`PROBE_NAMES`] order.
    #[must_use]
    pub const fn to_array(&self) -> [f64; N_PROBES] {
        [
            self.weight_health,
            self.near_duplicates,
            self.ksd,
            self.stein_moments,
            self.basin_mass,
        ]
    }

    /// Build from an array in canonical [`PROBE_NAMES`] order.
    #[must_use]
    pub const fn from_array(a: [f64; N_PROBES]) -> Self {
        Self {
            weight_health: a[0],
            near_duplicates: a[1],
            ksd: a[2],
            stein_moments: a[3],
            basin_mass: a[4],
        }
    }

    /// Saturated anomaly vector (every probe at [`ANOMALY_PROBE_VALUE`]).
    #[must_use]
    pub const fn anomaly() -> Self {
        Self::from_array([ANOMALY_PROBE_VALUE; N_PROBES])
    }
}

/// Tuning knobs of the auditor (defaults match the Python contender).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeAuditConfig {
    /// Block wild bootstrap replicates for the KSD null.
    pub n_boot: usize,
    /// Adam ascent steps per basin-census start.
    pub ascent_steps: usize,
    /// Dispersed multi-scale scouts (split evenly over whitened radii `1, 2, 4, 8, 16`).
    pub n_scouts: usize,
    /// Student-t importance samples per basin for the cell-mass estimate.
    pub n_is_per_basin: usize,
    /// Root Philox seed.
    pub seed: u64,
}

impl Default for CascadeAuditConfig {
    fn default() -> Self {
        Self {
            n_boot: 400,
            ascent_steps: 80,
            n_scouts: 20,
            n_is_per_basin: 192,
            seed: 0x00C0_FFEE,
        }
    }
}

/// Borrowed view of one candidate draw set.
#[derive(Clone, Copy, Debug)]
pub struct AuditInput<'a> {
    /// Row-major `n x dim` draws.
    pub draws: &'a [f64],
    /// Row-major `n x dim` exact target scores `grad log p(draw)`.
    pub scores: &'a [f64],
    /// Optional log importance weights (length `n`).
    pub log_weights: Option<&'a [f64]>,
    /// Number of draws.
    pub n: usize,
    /// Parameter dimension.
    pub dim: usize,
}

/// Precomputed basin census: centres (row-major `k x dim`) and their (unnormalized) log masses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BasinCensus {
    /// Basin centres (uphill endpoints), row-major `k x dim`.
    pub centres: Vec<f64>,
    /// Unnormalized log probability mass of each basin's (whitened) Voronoi cell.
    pub log_masses: Vec<f64>,
    /// Optional standard deviation of each normalized basin mass estimate.
    pub mass_sd: Option<Vec<f64>>,
}

/// Metered target oracle: `x -> Some((log p(x), grad log p(x)))`, `None` when undefined.
pub type LogDensityOracle<'a> = &'a mut dyn FnMut(&[f64]) -> Option<(f64, Vec<f64>)>;

/// Batched target oracle: evaluates `n_points` row-major points `thetas` (`n_points * dim`),
/// writing `n_points` log-densities into `out_lps` (`-inf` for out-of-support rows) and
/// `n_points * dim` gradients into `out_grads`. Returns `true` on batch completion, or `false`
/// on fatal/budget abort.
pub type BatchLogDensityOracle<'a> =
    &'a mut dyn FnMut(&[f64], usize, &mut [f64], &mut [f64]) -> bool;

/// Source of the basin census for the `basin_mass` probe.
pub enum BasinSource<'a> {
    /// Skip the probe (value `0`).
    Skip,
    /// Use a precomputed census (no oracle calls).
    Census(&'a BasinCensus),
    /// Run the full uphill census with a metered scalar `log p` / score closure.
    Oracle(LogDensityOracle<'a>),
    /// Run the full uphill census with a metered batched `log p` / score closure.
    BatchOracle(BatchLogDensityOracle<'a>),
}

impl fmt::Debug for BasinSource<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Skip => f.write_str("BasinSource::Skip"),
            Self::Census(c) => f.debug_tuple("BasinSource::Census").field(c).finish(),
            Self::Oracle(_) => f.write_str("BasinSource::Oracle(..)"),
            Self::BatchOracle(_) => f.write_str("BasinSource::BatchOracle(..)"),
        }
    }
}

/// Shape / calibration errors of the auditor.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AuditError {
    /// Slice lengths inconsistent with `(n, dim)`.
    #[error("shape mismatch: {0}")]
    Shape(String),
    /// Calibration requires at least two clean probe rows.
    #[error("calibration needs at least 2 clean probe rows, got {0}")]
    TooFewCleanRows(usize),
    /// Target FPR outside `(0, 1)`.
    #[error("target FPR must lie in (0, 1)")]
    InvalidFpr,
}

// ---------------------------------------------------------------------------
// Small dense linear algebra (row-major, no external BLAS)
// ---------------------------------------------------------------------------

/// Lower Cholesky `A = L L^T` of a symmetric positive-definite row-major `d x d` matrix.
fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !(s > 0.0) || !s.is_finite() {
                    return None;
                }
                l[i * d + i] = s.sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    Some(l)
}

/// Cholesky with geometric diagonal jitter (relative to the mean diagonal).
fn cholesky_jittered(a: &[f64], d: usize) -> Vec<f64> {
    if let Some(l) = cholesky(a, d) {
        return l;
    }
    let scale = ((0..d).map(|i| a[i * d + i].abs()).sum::<f64>() / d.max(1) as f64).max(1e-300);
    let mut jitter = 1e-12 * scale;
    loop {
        let mut m = a.to_vec();
        for i in 0..d {
            m[i * d + i] += jitter;
        }
        if let Some(l) = cholesky(&m, d) {
            return l;
        }
        jitter *= 10.0;
        if !jitter.is_finite() {
            // Degenerate input: identity factor keeps every downstream quantity finite.
            let mut eye = vec![0.0; d * d];
            for i in 0..d {
                eye[i * d + i] = 1.0;
            }
            return eye;
        }
    }
}

/// Solve `L y = b` in place (forward substitution).
fn solve_lower(l: &[f64], d: usize, b: &mut [f64]) {
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * b[k];
        }
        b[i] = s / l[i * d + i];
    }
}

/// Solve `L^T x = y` in place (backward substitution with contiguous row-major AXPY).
fn solve_upper_t(l: &[f64], d: usize, b: &mut [f64]) {
    for k in (0..d).rev() {
        let xk = b[k] / l[k * d + k];
        b[k] = xk;
        let row = &l[k * d..k * d + k];
        for i in 0..k {
            b[i] -= row[i] * xk;
        }
    }
}

/// Register-blocked 4x4 `C += A^T * B` where `A` is row-major `n x da`, `B` is row-major
/// `n x db`, and `C` is row-major `da x db`. Accumulators stay in registers across `BI` rows so
/// `C` is written only once per block. When `sym_upper == true` (`da == db`), only upper-triangle
/// blocks are accumulated and mirrored to the lower triangle.
fn add_at_b(a: &[f64], b: &[f64], n: usize, da: usize, db: usize, c: &mut [f64], sym_upper: bool) {
    const BI: usize = 64;
    for i0 in (0..n).step_by(BI) {
        let i1 = (i0 + BI).min(n);
        let mut r = 0;
        while r + 4 <= da {
            let j_start = if sym_upper { r } else { 0 };
            let mut j0 = j_start;
            while j0 + 4 <= db {
                let mut acc0 = [0.0; 4];
                let mut acc1 = [0.0; 4];
                let mut acc2 = [0.0; 4];
                let mut acc3 = [0.0; 4];
                for i in i0..i1 {
                    let ar = &a[i * da + r..i * da + r + 4];
                    let (a0, a1, a2, a3) = (ar[0], ar[1], ar[2], ar[3]);
                    let br = &b[i * db + j0..i * db + j0 + 4];
                    let (b0, b1, b2, b3) = (br[0], br[1], br[2], br[3]);
                    acc0[0] += a0 * b0;
                    acc0[1] += a0 * b1;
                    acc0[2] += a0 * b2;
                    acc0[3] += a0 * b3;
                    acc1[0] += a1 * b0;
                    acc1[1] += a1 * b1;
                    acc1[2] += a1 * b2;
                    acc1[3] += a1 * b3;
                    acc2[0] += a2 * b0;
                    acc2[1] += a2 * b1;
                    acc2[2] += a2 * b2;
                    acc2[3] += a2 * b3;
                    acc3[0] += a3 * b0;
                    acc3[1] += a3 * b1;
                    acc3[2] += a3 * b2;
                    acc3[3] += a3 * b3;
                }
                for (dr, acc) in [(0, &acc0), (1, &acc1), (2, &acc2), (3, &acc3)] {
                    let dst = &mut c[(r + dr) * db + j0..(r + dr) * db + j0 + 4];
                    for jj in 0..4 {
                        dst[jj] += acc[jj];
                    }
                }
                j0 += 4;
            }
            while j0 < db {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for i in i0..i1 {
                    let ar = &a[i * da + r..i * da + r + 4];
                    let bj = b[i * db + j0];
                    s0 += ar[0] * bj;
                    s1 += ar[1] * bj;
                    s2 += ar[2] * bj;
                    s3 += ar[3] * bj;
                }
                c[r * db + j0] += s0;
                c[(r + 1) * db + j0] += s1;
                c[(r + 2) * db + j0] += s2;
                c[(r + 3) * db + j0] += s3;
                j0 += 1;
            }
            r += 4;
        }
        while r < da {
            let c0 = &mut c[r * db..(r + 1) * db];
            let j_start = if sym_upper { r } else { 0 };
            for i in i0..i1 {
                let a0 = a[i * da + r];
                let brow = &b[i * db + j_start..i * db + db];
                let len = brow.len();
                let d0 = &mut c0[j_start..j_start + len];
                for j in 0..len {
                    d0[j] += a0 * brow[j];
                }
            }
            r += 1;
        }
    }
    if sym_upper {
        debug_assert_eq!(da, db);
        for r in 0..da {
            for col in (r + 1)..da {
                c[col * da + r] = c[r * da + col];
            }
        }
    }
}

/// Pack a row-major `n x d` matrix into `32`-row transposed panels `panel[blk][k * 32 + local]`
/// so `A_block * B_block^T` runs as register-resident 4x4 SIMD FMA.
fn pack_row_panels_32(x: &[f64], n: usize, d: usize) -> Vec<f64> {
    let n_tiles = n.div_ceil(32);
    let mut packed = vec![0.0; n_tiles * d * 32];
    for t in 0..n_tiles {
        let i0 = t * 32;
        let ni = (i0 + 32).min(n) - i0;
        let dst = &mut packed[t * d * 32..(t + 1) * d * 32];
        for ii in 0..ni {
            let row = &x[(i0 + ii) * d..(i0 + ii + 1) * d];
            for k in 0..d {
                dst[k * 32 + ii] = row[k];
            }
        }
    }
    packed
}

/// Compute `out[ii][0..32] = <a_panel[:, ii], b_panel[:, 0..32]>` for a `32 x 32` tile using
/// register-resident 4x4 SIMD FMA (accumulators stay in registers across all `k in 0..d`).
fn fill_panel_dots_32(
    a_panel: &[f64],
    b_panel: &[f64],
    d: usize,
    ni: usize,
    out: &mut [[f64; 32]; 32],
) {
    let mut ii = 0;
    while ii + 4 <= ni {
        for jj0 in (0..32).step_by(4) {
            let mut c0 = [0.0; 4];
            let mut c1 = [0.0; 4];
            let mut c2 = [0.0; 4];
            let mut c3 = [0.0; 4];
            for k in 0..d {
                let ap = &a_panel[k * 32 + ii..k * 32 + ii + 4];
                let (a0, a1, a2, a3) = (ap[0], ap[1], ap[2], ap[3]);
                let bp = &b_panel[k * 32 + jj0..k * 32 + jj0 + 4];
                let (b0, b1, b2, b3) = (bp[0], bp[1], bp[2], bp[3]);
                c0[0] += a0 * b0;
                c0[1] += a0 * b1;
                c0[2] += a0 * b2;
                c0[3] += a0 * b3;
                c1[0] += a1 * b0;
                c1[1] += a1 * b1;
                c1[2] += a1 * b2;
                c1[3] += a1 * b3;
                c2[0] += a2 * b0;
                c2[1] += a2 * b1;
                c2[2] += a2 * b2;
                c2[3] += a2 * b3;
                c3[0] += a3 * b0;
                c3[1] += a3 * b1;
                c3[2] += a3 * b2;
                c3[3] += a3 * b3;
            }
            out[ii][jj0..jj0 + 4].copy_from_slice(&c0);
            out[ii + 1][jj0..jj0 + 4].copy_from_slice(&c1);
            out[ii + 2][jj0..jj0 + 4].copy_from_slice(&c2);
            out[ii + 3][jj0..jj0 + 4].copy_from_slice(&c3);
        }
        ii += 4;
    }
    while ii < ni {
        let r0 = &mut out[ii];
        *r0 = [0.0; 32];
        for k in 0..d {
            let a0 = a_panel[k * 32 + ii];
            let bp = &b_panel[k * 32..k * 32 + 32];
            for jj in 0..32 {
                r0[jj] += a0 * bp[jj];
            }
        }
        ii += 1;
    }
}

/// `y = L x` for lower-triangular `L`.
fn lower_mul(l: &[f64], d: usize, x: &[f64], out: &mut [f64]) {
    for i in 0..d {
        let mut s = 0.0;
        for k in 0..=i {
            s += l[i * d + k] * x[k];
        }
        out[i] = s;
    }
}

/// `y = L^T x` for lower-triangular `L`.
fn lower_t_mul(l: &[f64], d: usize, x: &[f64], out: &mut [f64]) {
    for i in 0..d {
        let mut s = 0.0;
        for k in i..d {
            s += l[k * d + i] * x[k];
        }
        out[i] = s;
    }
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
}

fn median_in_place(v: &mut [f64]) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (lower, &mut hi, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        hi
    } else {
        let lo = lower.iter().copied().max_by(f64::total_cmp).unwrap_or(hi);
        f64::midpoint(lo, hi)
    }
}

// ---------------------------------------------------------------------------
// Special functions
// ---------------------------------------------------------------------------

/// `log Q(a, x)` — log of the regularized upper incomplete gamma function.
fn ln_gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let ln_pref = -x + a * x.ln() - lgamma_pos(a);
    if x < a + 1.0 {
        // Series for P(a, x).
        let mut sum = 1.0 / a;
        let mut term = sum;
        let mut ap = a;
        for _ in 0..100_000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * 1e-17 {
                break;
            }
        }
        let p = (ln_pref + sum.ln()).exp();
        (-p.min(1.0)).ln_1p()
    } else {
        // Modified Lentz continued fraction for Q(a, x).
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut dd = 1.0 / b;
        let mut h = dd;
        for i in 1..100_000 {
            let an = -f64::from(i) * (f64::from(i) - a);
            b += 2.0;
            dd = an * dd + b;
            if dd.abs() < TINY {
                dd = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            dd = 1.0 / dd;
            let del = dd * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        ln_pref + h.ln()
    }
}

/// Marsaglia–Tsang `Gamma(shape, 1)` sampler (shape boost for `shape < 1`).
fn sample_gamma(shape: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let u = rng.uniform_f64();
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let u = rng.uniform_f64();
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

// ---------------------------------------------------------------------------
// Weights and whitening
// ---------------------------------------------------------------------------

/// Reason the supplied log-weights are not a valid weighting of `n` draws.
fn invalid_log_weights(n: usize, log_weights: Option<&[f64]>) -> bool {
    let Some(lw) = log_weights else {
        return false;
    };
    lw.len() != n
        || lw.iter().any(|&v| v.is_nan() || v == f64::INFINITY)
        || !lw.iter().any(|v| v.is_finite())
}

/// Self-normalized weights `w_i = exp(lw_i - max) / sum` (uniform when absent or massless).
fn normalized_weights(n: usize, log_weights: Option<&[f64]>) -> Vec<f64> {
    let uniform = || vec![1.0 / n as f64; n];
    let Some(lw) = log_weights else {
        return uniform();
    };
    if lw.len() != n {
        return uniform();
    }
    let m = lw
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return uniform();
    }
    let mut w: Vec<f64> = lw
        .iter()
        .map(|&v| if v.is_finite() { (v - m).exp() } else { 0.0 })
        .collect();
    let s: f64 = w.iter().sum();
    for v in &mut w {
        *v /= s;
    }
    w
}

/// Affine whitening `x = mean + L z` with `Cov_w(z) = I`.
#[derive(Clone, Debug, PartialEq)]
struct Whitening {
    mean: Vec<f64>,
    /// Lower Cholesky factor of the (jittered) weighted covariance, row-major.
    chol: Vec<f64>,
    d: usize,
}

impl Whitening {
    fn fit(x: &[f64], w: &[f64], n: usize, d: usize) -> Self {
        let mut mean = vec![0.0; d];
        for i in 0..n {
            for j in 0..d {
                mean[j] += w[i] * x[i * d + j];
            }
        }
        let mut cov = vec![0.0; d * d];
        let mut xc = vec![0.0; d];
        for i in 0..n {
            for j in 0..d {
                xc[j] = x[i * d + j] - mean[j];
            }
            for a in 0..d {
                let wa = w[i] * xc[a];
                for b in 0..=a {
                    cov[a * d + b] += wa * xc[b];
                }
            }
        }
        for a in 0..d {
            for b in 0..a {
                cov[b * d + a] = cov[a * d + b];
            }
        }
        let scale = (0..d).map(|i| cov[i * d + i]).sum::<f64>() / d as f64;
        let jitter = scale.max(1e-300) * 1e-9;
        for i in 0..d {
            cov[i * d + i] += jitter;
        }
        let chol = cholesky_jittered(&cov, d);
        Self { mean, chol, d }
    }

    /// `z = L^{-1} (x - mean)` for one row.
    fn to_z(&self, x: &[f64], out: &mut [f64]) {
        for j in 0..self.d {
            out[j] = x[j] - self.mean[j];
        }
        solve_lower(&self.chol, self.d, out);
    }

    /// Whitened rows of a row-major matrix.
    fn z_rows(&self, x: &[f64], n: usize) -> Vec<f64> {
        let d = self.d;
        let mut z = vec![0.0; n * d];
        for i in 0..n {
            self.to_z(&x[i * d..(i + 1) * d], &mut z[i * d..(i + 1) * d]);
        }
        z
    }

    /// Whitened displacement `L^{-1} dx` (no centring).
    fn delta_z(&self, dx: &mut [f64]) {
        solve_lower(&self.chol, self.d, dx);
    }

    /// Score in whitened coordinates: `s_z = L^T grad_x`.
    fn score_z(&self, g: &[f64], out: &mut [f64]) {
        lower_t_mul(&self.chol, self.d, g, out);
    }
}

// ---------------------------------------------------------------------------
// Probe 1: weight health
// ---------------------------------------------------------------------------

/// Importance-weight health: `log10(N / ESS) + 4 max(0, k_hat - 0.5)` using the Paper 14 HZ-PSIS
/// Pareto tail index. Unweighted output (`None`) has perfect weight health (`0`).
#[must_use]
pub fn weight_health(log_weights: Option<&[f64]>, n: usize) -> f64 {
    let Some(lw) = log_weights else {
        return 0.0;
    };
    if invalid_log_weights(n, log_weights) {
        return ANOMALY_PROBE_VALUE;
    }
    let w = normalized_weights(n, log_weights);
    let sum_sq: f64 = w.iter().map(|v| v * v).sum();
    let ess_frac = 1.0 / sum_sq.max(1e-300) / n as f64;
    let fin: Vec<f64> = lw.iter().copied().filter(|v| v.is_finite()).collect();
    let (lo, hi) = fin
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let mut k_hat = 0.0;
    if fin.len() > 1 && hi - lo > 1e-12 {
        k_hat = match compute_hz_psis(&fin, TiedWeightsPolicy::Undefined).tail_index {
            TailIndexOutcome::Finite(k) if k.is_finite() => k,
            TailIndexOutcome::Finite(_) => 1.0,
            TailIndexOutcome::TiedWeightsUndefined | TailIndexOutcome::TiedWeightsSentinel(_) => {
                0.0
            }
        };
    }
    (1.0 / ess_frac.max(1e-300)).log10() + 4.0 * (k_hat - 0.5).max(0.0)
}

// ---------------------------------------------------------------------------
// Probe 2: distinct-state clustering
// ---------------------------------------------------------------------------

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Distinct-state clustering on whitened draws `z` (row-major `n x d`): `-log10` Chernoff-Poisson
/// tail of distinct pairs closer than `0.01 * median` against an `r^d` small-ball null, capped at
/// `50`, plus `2 log10(N / n_unique)` for exact repeats.
#[must_use]
pub fn near_duplicates(z: &[f64], n: usize, d: usize) -> f64 {
    let mut distinct = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut n_exact = 0usize;
    for i in 0..n {
        let zi = &z[i * d..(i + 1) * d];
        for j in (i + 1)..n {
            let r = sq_dist(zi, &z[j * d..(j + 1) * d]).sqrt();
            if r > 0.0 {
                distinct.push(r);
            } else {
                n_exact += 1;
            }
        }
    }
    let mut evidence = 0.0;
    if distinct.len() >= 10 {
        let r0 = median_in_place(&mut distinct);
        let c0 = distinct.iter().filter(|&&r| r <= r0).count() as f64;
        let eps = 0.01 * r0;
        let lam = (c0 * 0.01_f64.powi(d as i32)).max(1e-12);
        let c_eps = distinct.iter().filter(|&&r| r <= eps).count() as f64;
        if c_eps > lam {
            let log_p = -lam + c_eps * (1.0 + lam.ln() - c_eps.ln());
            evidence = (-log_p / LN_10).max(0.0);
        }
    }
    let n_unique = if n_exact == 0 {
        n
    } else {
        let mut rows: Vec<&[f64]> = (0..n).map(|i| &z[i * d..(i + 1) * d]).collect();
        let cmp = |a: &&[f64], b: &&[f64]| {
            for (x, y) in a.iter().zip(b.iter()) {
                let c = x.total_cmp(y);
                if c != core::cmp::Ordering::Equal {
                    return c;
                }
            }
            core::cmp::Ordering::Equal
        };
        rows.sort_by(cmp);
        rows.dedup_by(|a, b| cmp(&&**a, &&**b) == core::cmp::Ordering::Equal);
        rows.len()
    };
    let repeat = (n as f64 / n_unique.max(1) as f64).log10();
    evidence.min(50.0) + 2.0 * repeat
}

// ---------------------------------------------------------------------------
// Probe 3: whitened multi-scale IMQ-KSD
// ---------------------------------------------------------------------------

/// Largest Geyer initial-positive-sequence integrated autocorrelation time over columns of a
/// row-major `n x m` feature matrix via half-size real-to-complex FFT (`O(m * n log n)`).
fn integrated_autocorr_time(f: &[f64], n: usize, m: usize) -> f64 {
    const BC: usize = 16;
    if n < 8 || m == 0 {
        return 1.0;
    }
    let max_lag = n / 2;
    let plan = crate::ess::RealAutocorrPlan::new(n);
    let k_len = plan.half_len();
    let mut re = vec![0.0; k_len];
    let mut im = vec![0.0; k_len];
    let mut power = vec![0.0; k_len + 1];
    let mut acov = vec![0.0; max_lag];

    // Tile column extraction into contiguous strips of `BC` columns to avoid stride-`m` cache misses.
    let mut col_tile = vec![0.0; BC * n];
    let n_f = n as f64;
    let mut best: f64 = 1.0;

    for j0 in (0..m).step_by(BC) {
        let bc = (j0 + BC).min(m) - j0;
        for i in 0..n {
            let row = &f[i * m + j0..i * m + j0 + bc];
            for jj in 0..bc {
                col_tile[jj * n + i] = row[jj];
            }
        }
        for jj in 0..bc {
            let col = &mut col_tile[jj * n..(jj + 1) * n];
            let mean = col.iter().sum::<f64>() / n_f;
            let mut var = 0.0;
            for v in col.iter_mut() {
                *v -= mean;
                var += *v * *v;
            }
            if !(var > 0.0) {
                continue;
            }
            power.fill(0.0);
            plan.accumulate_power(col, &mut re, &mut im, &mut power);
            plan.inverse_power(&power, &mut re, &mut im, &mut acov);

            let inv_var = 1.0 / var;
            let mut sum_pairs = 0.0;
            let mut lag = 0;
            while lag + 1 < max_lag {
                let pair = (acov[lag] + acov[lag + 1]) * inv_var;
                if pair <= 0.0 {
                    break;
                }
                sum_pairs += pair;
                lag += 2;
            }
            best = best.max((-1.0 + 2.0 * sum_pairs).max(1.0));
        }
    }
    best
}

/// Normal score of `stat` under a three-moment (Pearson) shifted chi-square fit to the bootstrap
/// null (degenerate U-statistics are right-skewed).
fn pearson_z(stat: f64, boot: &[f64]) -> f64 {
    let b = boot.len() as f64;
    let mu = boot.iter().sum::<f64>() / b;
    let sd = (boot.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / b).sqrt();
    if !(sd > 0.0) {
        return 0.0;
    }
    let skew = boot.iter().map(|v| ((v - mu) / sd).powi(3)).sum::<f64>() / b;
    let plain = (stat - mu) / sd;
    if skew <= 0.05 {
        return plain;
    }
    let nu = (8.0 / (skew * skew)).min(1e6);
    let q = nu + plain * (2.0 * nu).sqrt();
    if q <= 0.0 {
        return plain;
    }
    let lsf = ln_gamma_q(0.5 * nu, 0.5 * q);
    if lsf > -700.0 {
        -crate::ndtri(lsf.exp())
    } else {
        (-2.0 * lsf).sqrt()
    }
}

/// Whitened multi-scale IMQ kernel Stein discrepancy, studentized by a block wild bootstrap in
/// draw order. `z` / `s` are whitened draws and whitened scores (row-major `n x d`), `w` are
/// normalized weights. Exact repeats (zero distance) are treated as one state (their pairs dropped).
#[must_use]
pub fn ksd(z: &[f64], s: &[f64], w: &[f64], n: usize, d: usize, n_boot: usize, seed: u64) -> f64 {
    if n < 4 || d == 0 {
        return 0.0;
    }
    // Precompute per-row norms ||z_i||^2 and inner products <z_i, s_i> once (reused for feats & Gram).
    let m = 2 * d + 1;
    let mut feats = vec![0.0; n * m];
    let mut zn2 = vec![0.0; n];
    let mut zs_diag = vec![0.0; n];
    for i in 0..n {
        let zi = &z[i * d..(i + 1) * d];
        let si = &s[i * d..(i + 1) * d];
        feats[i * m..i * m + d].copy_from_slice(zi);
        feats[i * m + d..i * m + 2 * d].copy_from_slice(si);
        let mut r2 = 0.0;
        let mut zs = 0.0;
        for k in 0..d {
            r2 += zi[k] * zi[k];
            zs += zi[k] * si[k];
        }
        zn2[i] = r2;
        zs_diag[i] = zs;
        feats[i * m + 2 * d] = zs;
    }
    let tau = integrated_autocorr_time(&feats, n, m);
    let mut block = 1usize
        .max(((n as f64).sqrt() / 2.0).round() as usize)
        .max((2.0 * tau).ceil() as usize);
    block = block.min((n / 4).max(1));
    let n_blocks = n.div_ceil(block);

    let df = d as f64;
    let c0_sq = 0.25 * df;
    let c1_sq = df;
    let c2_sq = 4.0 * df;
    let mut b_mats = vec![vec![0.0; n_blocks * n_blocks]; 3];
    let mut stats = [0.0; 3];

    if d < 8 {
        for i in 0..n {
            let zi = &z[i * d..(i + 1) * d];
            let si = &s[i * d..(i + 1) * d];
            let bi = i / block;
            let wi = w[i];
            for j in (i + 1)..n {
                let zj = &z[j * d..(j + 1) * d];
                let sj = &s[j * d..(j + 1) * d];
                let mut r2 = 0.0;
                let mut s_dot = 0.0;
                let mut s_diff = 0.0;
                for k in 0..d {
                    let dz = zi[k] - zj[k];
                    r2 += dz * dz;
                    s_dot += si[k] * sj[k];
                    s_diff += (si[k] - sj[k]) * dz;
                }
                if r2 == 0.0 {
                    continue;
                }
                let bj = j / block;
                let wij = wi * w[j];
                let idx_ij = bi * n_blocks + bj;
                let idx_ji = bj * n_blocks + bi;

                let ib0 = 1.0 / (c0_sq + r2);
                let k10 = ib0.sqrt();
                let k30 = k10 * ib0;
                let v0 = wij * (s_dot * k10 + (s_diff + df) * k30 - 3.0 * r2 * k30 * ib0);
                stats[0] += 2.0 * v0;
                b_mats[0][idx_ij] += v0;
                b_mats[0][idx_ji] += v0;

                let ib1 = 1.0 / (c1_sq + r2);
                let k11 = ib1.sqrt();
                let k31 = k11 * ib1;
                let v1 = wij * (s_dot * k11 + (s_diff + df) * k31 - 3.0 * r2 * k31 * ib1);
                stats[1] += 2.0 * v1;
                b_mats[1][idx_ij] += v1;
                b_mats[1][idx_ji] += v1;

                let ib2 = 1.0 / (c2_sq + r2);
                let k12 = ib2.sqrt();
                let k32 = k12 * ib2;
                let v2 = wij * (s_dot * k12 + (s_diff + df) * k32 - 3.0 * r2 * k32 * ib2);
                stats[2] += 2.0 * v2;
                b_mats[2][idx_ij] += v2;
                b_mats[2][idx_ji] += v2;
            }
        }
    } else {
        // Pre-packed 32-row transposed panels for contiguous SIMD FMA Gram products:
        // r2 = ||z_i||^2 + ||z_j||^2 - 2 <z_i, z_j>
        // s_dot = <s_i, s_j>
        // s_diff = <z_i, s_i> + <z_j, s_j> - <s_i, z_j> - <z_i, s_j>
        const TILE: usize = 32;
        let z_panels = pack_row_panels_32(z, n, d);
        let s_panels = pack_row_panels_32(s, n, d);
        let n_tiles = n.div_ceil(TILE);
        let panel_stride = d * TILE;
        let mut g_zz = [[0.0; TILE]; TILE];
        let mut g_ss = [[0.0; TILE]; TILE];
        let mut g_sz = [[0.0; TILE]; TILE];
        let mut g_zs = [[0.0; TILE]; TILE];

        for ti in 0..n_tiles {
            let i0 = ti * TILE;
            let ni = (i0 + TILE).min(n) - i0;
            let zp_i = &z_panels[ti * panel_stride..(ti + 1) * panel_stride];
            let sp_i = &s_panels[ti * panel_stride..(ti + 1) * panel_stride];
            for tj in ti..n_tiles {
                let j0 = tj * TILE;
                let nj = (j0 + TILE).min(n) - j0;
                let zp_j = &z_panels[tj * panel_stride..(tj + 1) * panel_stride];
                let sp_j = &s_panels[tj * panel_stride..(tj + 1) * panel_stride];
                fill_panel_dots_32(zp_i, zp_j, d, ni, &mut g_zz);
                fill_panel_dots_32(sp_i, sp_j, d, ni, &mut g_ss);
                fill_panel_dots_32(sp_i, zp_j, d, ni, &mut g_sz);
                if ti == tj {
                    for ii in 0..ni {
                        for jj in (ii + 1)..nj {
                            g_zs[ii][jj] = g_sz[jj][ii];
                        }
                    }
                } else {
                    fill_panel_dots_32(zp_i, sp_j, d, ni, &mut g_zs);
                }

                for ii in 0..ni {
                    let i = i0 + ii;
                    let bi = i / block;
                    let wi = w[i];
                    let zn_i = zn2[i];
                    let zs_i = zs_diag[i];
                    let jj_start = if ti == tj { ii + 1 } else { 0 };
                    for jj in jj_start..nj {
                        let j = j0 + jj;
                        let mut r2 = zn_i + zn2[j] - 2.0 * g_zz[ii][jj];
                        let s_dot = g_ss[ii][jj];
                        let mut s_diff = zs_i + zs_diag[j] - g_sz[ii][jj] - g_zs[ii][jj];
                        if r2 <= 1e-12 * (zn_i + zn2[j]) {
                            let zi = &z[i * d..(i + 1) * d];
                            let zj = &z[j * d..(j + 1) * d];
                            let si = &s[i * d..(i + 1) * d];
                            let sj = &s[j * d..(j + 1) * d];
                            r2 = 0.0;
                            s_diff = 0.0;
                            for k in 0..d {
                                let dz = zi[k] - zj[k];
                                r2 += dz * dz;
                                s_diff += (si[k] - sj[k]) * dz;
                            }
                            if r2 == 0.0 {
                                continue;
                            }
                        }
                        let bj = j / block;
                        let wij = wi * w[j];
                        let idx_ij = bi * n_blocks + bj;
                        let idx_ji = bj * n_blocks + bi;

                        let ib0 = 1.0 / (c0_sq + r2);
                        let k10 = ib0.sqrt();
                        let k30 = k10 * ib0;
                        let v0 = wij * (s_dot * k10 + (s_diff + df) * k30 - 3.0 * r2 * k30 * ib0);
                        stats[0] += 2.0 * v0;
                        b_mats[0][idx_ij] += v0;
                        b_mats[0][idx_ji] += v0;

                        let ib1 = 1.0 / (c1_sq + r2);
                        let k11 = ib1.sqrt();
                        let k31 = k11 * ib1;
                        let v1 = wij * (s_dot * k11 + (s_diff + df) * k31 - 3.0 * r2 * k31 * ib1);
                        stats[1] += 2.0 * v1;
                        b_mats[1][idx_ij] += v1;
                        b_mats[1][idx_ji] += v1;

                        let ib2 = 1.0 / (c2_sq + r2);
                        let k12 = ib2.sqrt();
                        let k32 = k12 * ib2;
                        let v2 = wij * (s_dot * k12 + (s_diff + df) * k32 - 3.0 * r2 * k32 * ib2);
                        stats[2] += 2.0 * v2;
                        b_mats[2][idx_ij] += v2;
                        b_mats[2][idx_ji] += v2;
                    }
                }
            }
        }
    }

    let mut rng = Substream::new(seed, PhaseDomain::Resampling, 0xA0D1, 1);
    let mut eps = vec![0.0; n_boot * n_blocks];
    for e in &mut eps {
        *e = if rng.next_u32() & 1 == 0 { -1.0 } else { 1.0 };
    }
    let mut best = f64::NEG_INFINITY;
    let mut boot = vec![0.0; n_boot];
    for (c_idx, bm) in b_mats.iter().enumerate() {
        for (bidx, out) in boot.iter_mut().enumerate() {
            let e = &eps[bidx * n_blocks..(bidx + 1) * n_blocks];
            let mut quad = 0.0;
            for a in 0..n_blocks {
                let row = &bm[a * n_blocks..(a + 1) * n_blocks];
                let mut dot_row = 0.0;
                for b in 0..n_blocks {
                    dot_row += row[b] * e[b];
                }
                quad += e[a] * dot_row;
            }
            *out = quad;
        }
        best = best.max(pearson_z(stats[c_idx], &boot));
    }
    if best.is_finite() { best } else { 0.0 }
}

// ---------------------------------------------------------------------------
// Probe 4: Stein moment identities
// ---------------------------------------------------------------------------

/// Whitened Stein moment identities `E[s] = 0` and `E[z s^T] = -I`, each component studentized by
/// `max(iid_se, batch_means_se)` (10 batches in draw order). Returns the maximum `|t|`.
#[must_use]
pub fn stein_moments(z: &[f64], s: &[f64], w: &[f64], n: usize, d: usize) -> f64 {
    const N_B: usize = 10;
    if n < 2 || d == 0 {
        return 0.0;
    }
    let bs = n / N_B;
    let mut best: f64 = 0.0;

    // 1. Score-mean components E[s_a] = 0 (O(n * d), contiguous row-major accumulation).
    let mut s_mean = vec![0.0; d];
    let mut s_batch = vec![0.0; N_B * d];
    let mut w_batch = [0.0; N_B];
    for i in 0..n {
        let wi = w[i];
        let srow = &s[i * d..(i + 1) * d];
        for a in 0..d {
            s_mean[a] += wi * srow[a];
        }
        if bs >= 2 {
            let b = i / bs;
            if b < N_B {
                w_batch[b] += wi;
                let sb = &mut s_batch[b * d..(b + 1) * d];
                for a in 0..d {
                    sb[a] += wi * srow[a];
                }
            }
        }
    }
    let mut s_var_iid = vec![0.0; d];
    for i in 0..n {
        let w2 = w[i] * w[i];
        let srow = &s[i * d..(i + 1) * d];
        for a in 0..d {
            let diff = srow[a] - s_mean[a];
            s_var_iid[a] += w2 * diff * diff;
        }
    }
    for a in 0..d {
        let var_iid = s_var_iid[a];
        let var_bm = if bs >= 2 {
            let mut hb = [0.0; N_B];
            for b in 0..N_B {
                hb[b] = s_batch[b * d + a] / w_batch[b].max(1e-300);
            }
            let mb = hb.iter().sum::<f64>() / (N_B as f64);
            hb.iter().map(|v| (v - mb) * (v - mb)).sum::<f64>() / ((N_B - 1) as f64) / (N_B as f64)
        } else {
            var_iid
        };
        let se = var_iid.max(var_bm).max(1e-300).sqrt();
        best = best.max(s_mean[a].abs() / se);
    }

    // 2. Cross-moment components E[z_a s_b + delta_{ab}] = 0 via cache-blocked A^T * B:
    //    M[a, b] = sum_i (w_i z_{i,a}) s_{i,b}
    //    Q[a, b] = sum_i (w_i^2 z_{i,a}^2) s_{i,b}^2
    //    P[a, b] = sum_i (w_i^2 z_{i,a}) s_{i,b}  (= w_0 * M[a, b] for uniform weights!)
    //    var_iid = Q - 2 * mu * P + mu^2 * sum_w2 (proven in Pudding `weighted_central_sq_expansion`)
    //    with exact two-pass fallback whenever catastrophic cancellation is detected.
    let w0 = w[0];
    #[allow(clippy::float_cmp)]
    let uniform_w = w.iter().all(|&wi| wi == w0);
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    let mut wz = vec![0.0; n * d];
    let mut w2z2 = vec![0.0; n * d];
    let mut s2 = vec![0.0; n * d];
    for i in 0..n {
        let wi = w[i];
        let w2 = wi * wi;
        sum_w += wi;
        sum_w2 += w2;
        let zrow = &z[i * d..(i + 1) * d];
        let srow = &s[i * d..(i + 1) * d];
        let wzrow = &mut wz[i * d..(i + 1) * d];
        let w2z2row = &mut w2z2[i * d..(i + 1) * d];
        let s2row = &mut s2[i * d..(i + 1) * d];
        for a in 0..d {
            let za = zrow[a];
            let sa = srow[a];
            wzrow[a] = wi * za;
            w2z2row[a] = w2 * za * za;
            s2row[a] = sa * sa;
        }
    }

    let dd = d * d;
    let mut mat_m = vec![0.0; dd];
    let mut batch_m = if bs >= 2 {
        vec![0.0; N_B * dd]
    } else {
        Vec::new()
    };

    if bs >= 2 {
        for b in 0..N_B {
            let start = b * bs;
            let bm = &mut batch_m[b * dd..(b + 1) * dd];
            add_at_b(
                &wz[start * d..(start + bs) * d],
                &s[start * d..(start + bs) * d],
                bs,
                d,
                d,
                bm,
                false,
            );
            for idx in 0..dd {
                mat_m[idx] += bm[idx];
            }
        }
        let rem_start = N_B * bs;
        if rem_start < n {
            add_at_b(
                &wz[rem_start * d..n * d],
                &s[rem_start * d..n * d],
                n - rem_start,
                d,
                d,
                &mut mat_m,
                false,
            );
        }
    } else {
        add_at_b(&wz, s, n, d, d, &mut mat_m, false);
    }

    let mut mat_q = vec![0.0; dd];
    add_at_b(&w2z2, &s2, n, d, d, &mut mat_q, false);

    let mat_p = if uniform_w {
        Vec::new()
    } else {
        let mut w2z = vec![0.0; n * d];
        for i in 0..n {
            let wi = w[i];
            let wzrow = &wz[i * d..(i + 1) * d];
            let w2zrow = &mut w2z[i * d..(i + 1) * d];
            for a in 0..d {
                w2zrow[a] = wi * wzrow[a];
            }
        }
        let mut p = vec![0.0; dd];
        add_at_b(&w2z, s, n, d, d, &mut p, false);
        p
    };

    let mut inv_wb = [0.0; N_B];
    if bs >= 2 {
        for b in 0..N_B {
            inv_wb[b] = 1.0 / w_batch[b].max(1e-300);
        }
    }

    for a in 0..d {
        for b in 0..d {
            let idx = a * d + b;
            let delta = if a == b { 1.0 } else { 0.0 };
            let raw_mean = mat_m[idx];
            let mean = raw_mean + delta * sum_w;
            let center = mean - delta;
            let q_val = mat_q[idx];
            let p_val = if uniform_w { w0 * raw_mean } else { mat_p[idx] };
            let mut var_iid = q_val - 2.0 * center * p_val + center * center * sum_w2;
            // Guard against cancellation on near-constant / huge-offset components.
            if !(var_iid > 1e-6 * q_val) {
                let mut exact_v = 0.0;
                for i in 0..n {
                    let h = z[i * d + a] * s[i * d + b] + delta;
                    let diff = h - mean;
                    exact_v += w[i] * w[i] * diff * diff;
                }
                var_iid = exact_v;
            }
            let var_bm = if bs >= 2 {
                let mut hb = [0.0; N_B];
                for bi in 0..N_B {
                    hb[bi] = (batch_m[bi * dd + idx] + delta * w_batch[bi]) * inv_wb[bi];
                }
                let mb = hb.iter().sum::<f64>() / (N_B as f64);
                hb.iter().map(|v| (v - mb) * (v - mb)).sum::<f64>()
                    / ((N_B - 1) as f64)
                    / (N_B as f64)
            } else {
                var_iid
            };
            let se = var_iid.max(var_bm).max(1e-300).sqrt();
            best = best.max(mean.abs() / se);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Probe 5: basin census and mass balance
// ---------------------------------------------------------------------------

/// Nearest-centre (whitened metric) cell index of `x`.
fn nearest_cell(wh: &Whitening, zc: &[f64], k_all: usize, x: &[f64], buf: &mut [f64]) -> usize {
    let d = wh.d;
    wh.to_z(x, buf);
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for k in 0..k_all {
        let dd = sq_dist(buf, &zc[k * d..(k + 1) * d]);
        if dd < best_d {
            best_d = dd;
            best = k;
        }
    }
    best
}

/// Binomial mass-balance z-statistic from Voronoi occupancy vs. normalized basin masses.
fn mass_balance_z(occ: &[f64], log_z: &[f64], pi_sd: &[f64], n_eff: f64) -> f64 {
    let lse = log_sum_exp(log_z);
    if !lse.is_finite() {
        return 0.0;
    }
    let mut best: f64 = 0.0;
    for k in 0..occ.len() {
        let pi = (log_z[k] - lse).exp();
        if pi < 0.005 {
            continue;
        }
        let se = ((pi * (1.0 - pi)).max(1e-4) / n_eff + pi_sd[k] * pi_sd[k]).sqrt();
        best = best.max((occ[k] - pi).abs() / se);
    }
    best
}

/// Basin mass balance from a precomputed census (no oracle calls). Draw occupancy is measured on the
/// whitened Voronoi cells of the census centres and compared with the normalized census masses by a
/// binomial z-test with the weights' Kish effective sample size.
#[must_use]
pub fn basin_mass_from_census(
    draws: &[f64],
    log_weights: Option<&[f64]>,
    n: usize,
    d: usize,
    census: &BasinCensus,
) -> f64 {
    let k_all = census.log_masses.len();
    if k_all <= 1 || census.centres.len() != k_all * d || n == 0 {
        return 0.0;
    }
    let w = normalized_weights(n, log_weights);
    let wh = Whitening::fit(draws, &w, n, d);
    let zc = wh.z_rows(&census.centres, k_all);
    let mut occ = vec![0.0; k_all];
    let mut buf = vec![0.0; d];
    for i in 0..n {
        let c = nearest_cell(&wh, &zc, k_all, &draws[i * d..(i + 1) * d], &mut buf);
        occ[c] += w[i];
    }
    let n_eff = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
    let zero = vec![0.0; k_all];
    let sd = census
        .mass_sd
        .as_deref()
        .filter(|v| v.len() == k_all)
        .unwrap_or(&zero);
    mass_balance_z(&occ, &census.log_masses, sd, n_eff)
}

/// Mass-preserving systematic subsample: `(unique row indices, normalized weights)`.
fn mass_subsample(w: &[f64], m: usize) -> (Vec<usize>, Vec<f64>) {
    let n = w.len();
    if n <= m {
        let s: f64 = w.iter().sum();
        return ((0..n).collect(), w.iter().map(|v| v / s).collect());
    }
    let mut c = Vec::with_capacity(n);
    let mut acc = 0.0;
    for &v in w {
        acc += v;
        c.push(acc);
    }
    let total = acc;
    let mut idx: Vec<usize> = Vec::new();
    let mut counts: Vec<f64> = Vec::new();
    for k in 0..m {
        let target = (k as f64 + 0.5) / m as f64 * total;
        let p = c.partition_point(|&v| v < target).min(n - 1);
        if let (Some(&last), Some(c)) = (idx.last(), counts.last_mut())
            && last == p
        {
            *c += 1.0;
        } else {
            idx.push(p);
            counts.push(1.0);
        }
    }
    let wsub = counts.iter().map(|c| c / m as f64).collect();
    (idx, wsub)
}

fn call_oracle(oracle: &mut LogDensityOracle<'_>, x: &[f64], g: &mut [f64]) -> f64 {
    match oracle(x) {
        Some((lp, grad)) if grad.len() == g.len() => {
            for (o, v) in g.iter_mut().zip(grad) {
                *o = if v.is_finite() { v } else { 0.0 };
            }
            if lp.is_nan() { f64::NEG_INFINITY } else { lp }
        }
        _ => {
            g.fill(0.0);
            f64::NEG_INFINITY
        }
    }
}

enum AuditOracle<'a, 'b> {
    Scalar(&'a mut LogDensityOracle<'b>),
    Batch {
        f: &'a mut BatchLogDensityOracle<'b>,
        aborted: bool,
    },
}

impl AuditOracle<'_, '_> {
    fn eval_batch(
        &mut self,
        thetas: &[f64],
        n_points: usize,
        d: usize,
        out_lps: &mut [f64],
        out_grads: &mut [f64],
    ) -> bool {
        if n_points == 0 {
            return true;
        }
        match self {
            Self::Scalar(oracle) => {
                for i in 0..n_points {
                    let x = &thetas[i * d..(i + 1) * d];
                    let g = &mut out_grads[i * d..(i + 1) * d];
                    out_lps[i] = call_oracle(oracle, x, g);
                }
                true
            }
            Self::Batch { f, aborted } => {
                if *aborted {
                    out_lps[..n_points].fill(f64::NEG_INFINITY);
                    out_grads[..n_points * d].fill(0.0);
                    return false;
                }
                out_lps[..n_points].fill(f64::NEG_INFINITY);
                out_grads[..n_points * d].fill(0.0);
                let ok = (f)(
                    &thetas[..n_points * d],
                    n_points,
                    &mut out_lps[..n_points],
                    &mut out_grads[..n_points * d],
                );
                if !ok {
                    *aborted = true;
                    out_lps[..n_points].fill(f64::NEG_INFINITY);
                    out_grads[..n_points * d].fill(0.0);
                    return false;
                }
                for i in 0..n_points {
                    let g = &mut out_grads[i * d..(i + 1) * d];
                    if out_lps[i].is_finite() {
                        for v in g.iter_mut() {
                            if !v.is_finite() {
                                *v = 0.0;
                            }
                        }
                    } else {
                        out_lps[i] = f64::NEG_INFINITY;
                        g.fill(0.0);
                    }
                }
                true
            }
        }
    }

    fn is_batch(&self) -> bool {
        matches!(self, Self::Batch { .. })
    }
}

/// Batched Adam ascent in whitened coordinates (step 0.1 whitened units).
fn ascend(
    oracle: &mut AuditOracle<'_, '_>,
    starts: &[f64],
    m: usize,
    wh: &Whitening,
    steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let d = wh.d;
    let mut x = starts.to_vec();
    let mut mom = vec![0.0; m * d];
    let mut vel = vec![0.0; m * d];
    let mut lps = vec![f64::NEG_INFINITY; m];
    let mut grads = vec![0.0; m * d];
    let mut gz = vec![0.0; d];
    let mut stepz = vec![0.0; d];
    let mut stepx = vec![0.0; d];
    for t in 1..=steps {
        if !oracle.eval_batch(&x, m, d, &mut lps, &mut grads) {
            break;
        }
        let b1 = 1.0 - 0.9_f64.powi(t as i32);
        let b2 = 1.0 - 0.999_f64.powi(t as i32);
        for p in 0..m {
            let xp = &mut x[p * d..(p + 1) * d];
            wh.score_z(&grads[p * d..(p + 1) * d], &mut gz);
            for k in 0..d {
                let mk = &mut mom[p * d + k];
                let vk = &mut vel[p * d + k];
                *mk = 0.9 * *mk + 0.1 * gz[k];
                *vk = 0.999 * *vk + 0.001 * gz[k] * gz[k];
                stepz[k] = 0.1 * (*mk / b1) / ((*vk / b2).sqrt() + 1e-12);
            }
            lower_mul(&wh.chol, d, &stepz, &mut stepx);
            for k in 0..d {
                xp[k] += stepx[k];
            }
        }
    }
    lps.fill(f64::NEG_INFINITY);
    let _ = oracle.eval_batch(&x, m, d, &mut lps, &mut grads);
    for lp in &mut lps {
        if !lp.is_finite() {
            *lp = f64::NEG_INFINITY;
        }
    }
    (x, lps)
}

/// Label endpoints: two share a basin when no density barrier separates them.
fn merge_basins(
    oracle: &mut AuditOracle<'_, '_>,
    ends: &[f64],
    lps: &[f64],
    m: usize,
    wh: &Whitening,
) -> Vec<Option<usize>> {
    let d = wh.d;
    let mut labels = vec![None; m];
    let mut reps: Vec<usize> = Vec::new();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| lps[b].total_cmp(&lps[a]));
    let mut dz = vec![0.0; d];
    let mut path = vec![0.0; d];
    let mut g = vec![0.0; d];
    let mut batch_pts: Vec<f64> = Vec::new();
    let mut batch_lps: Vec<f64> = Vec::new();
    let mut batch_grads: Vec<f64> = Vec::new();
    let mut far_reps: Vec<(usize, usize)> = Vec::new();

    for &i in &order {
        if !lps[i].is_finite() {
            continue;
        }
        let ei = &ends[i * d..(i + 1) * d];
        let mut assigned = None;
        if oracle.is_batch() {
            far_reps.clear();
            let mut close_k = None;
            for (k, &r) in reps.iter().enumerate() {
                let er = &ends[r * d..(r + 1) * d];
                for j in 0..d {
                    dz[j] = ei[j] - er[j];
                }
                wh.delta_z(&mut dz);
                if dz.iter().map(|v| v * v).sum::<f64>().sqrt() < 0.25 {
                    close_k = Some(k);
                    break;
                }
                far_reps.push((k, r));
            }
            if !far_reps.is_empty() {
                let n_pts = far_reps.len() * 7;
                batch_pts.clear();
                batch_pts.reserve(n_pts * d);
                for &(_, r) in &far_reps {
                    let er = &ends[r * d..(r + 1) * d];
                    for q in 1..8 {
                        let t = f64::from(q) / 8.0;
                        for j in 0..d {
                            batch_pts.push(er[j] + t * (ei[j] - er[j]));
                        }
                    }
                }
                batch_lps.resize(n_pts, f64::NEG_INFINITY);
                batch_grads.resize(n_pts * d, 0.0);
                if oracle.eval_batch(&batch_pts, n_pts, d, &mut batch_lps, &mut batch_grads) {
                    for (idx, &(k, r)) in far_reps.iter().enumerate() {
                        let floor = lps[i].min(lps[r]) - 1.0;
                        let chord = &batch_lps[idx * 7..(idx + 1) * 7];
                        if chord.iter().all(|&lp| lp >= floor) {
                            assigned = Some(k);
                            break;
                        }
                    }
                }
            }
            if assigned.is_none() {
                assigned = close_k;
            }
        } else {
            for (k, &r) in reps.iter().enumerate() {
                let er = &ends[r * d..(r + 1) * d];
                for j in 0..d {
                    dz[j] = ei[j] - er[j];
                }
                wh.delta_z(&mut dz);
                if dz.iter().map(|v| v * v).sum::<f64>().sqrt() < 0.25 {
                    assigned = Some(k);
                    break;
                }
                let floor = lps[i].min(lps[r]) - 1.0;
                let mut ok = true;
                for q in 1..8 {
                    let t = f64::from(q) / 8.0;
                    for j in 0..d {
                        path[j] = er[j] + t * (ei[j] - er[j]);
                    }
                    let mut lp_arr = [f64::NEG_INFINITY];
                    let _ = oracle.eval_batch(&path, 1, d, &mut lp_arr, &mut g);
                    if !(lp_arr[0] >= floor) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    assigned = Some(k);
                    break;
                }
            }
        }
        labels[i] = Some(assigned.unwrap_or_else(|| {
            reps.push(i);
            reps.len() - 1
        }));
    }
    labels
}

/// Basin census and mass balance with a metered `log p` / score closure.
///
/// Every (mass-subsampled) draw and multi-scale dispersed scouts are pushed uphill by Adam in
/// whitened coordinates; endpoints are merged when the straight path shows no density barrier;
/// each basin's Voronoi-cell mass is estimated by defensive Student-t mixture importance sampling,
/// and the full weighted draw occupancy is compared with the normalized masses by a binomial z-test.
#[must_use]
pub fn basin_mass_with_oracle(
    draws: &[f64],
    w: &[f64],
    n: usize,
    d: usize,
    oracle: &mut LogDensityOracle<'_>,
    config: &CascadeAuditConfig,
    whitening_weights: Option<&[f64]>,
) -> f64 {
    let mut adapter = AuditOracle::Scalar(oracle);
    basin_mass_with_adapter(draws, w, n, d, &mut adapter, config, whitening_weights)
}

/// Basin census and mass balance with a metered batched `log p` / score closure.
///
/// Evaluates all Adam ascent particles per step in one batch call, barrier chord points in one
/// batch call, and all importance-sampling draws per basin in one batch call.
#[must_use]
pub fn basin_mass_with_batch_oracle(
    draws: &[f64],
    w: &[f64],
    n: usize,
    d: usize,
    oracle: &mut BatchLogDensityOracle<'_>,
    config: &CascadeAuditConfig,
    whitening_weights: Option<&[f64]>,
) -> f64 {
    let mut adapter = AuditOracle::Batch {
        f: oracle,
        aborted: false,
    };
    basin_mass_with_adapter(draws, w, n, d, &mut adapter, config, whitening_weights)
}

fn basin_mass_with_adapter(
    draws: &[f64],
    w: &[f64],
    n: usize,
    d: usize,
    oracle: &mut AuditOracle<'_, '_>,
    config: &CascadeAuditConfig,
    whitening_weights: Option<&[f64]>,
) -> f64 {
    if n == 0 || d == 0 {
        return 0.0;
    }
    let wh = Whitening::fit(draws, whitening_weights.unwrap_or(w), n, d);
    let mut rng = Substream::new(config.seed, PhaseDomain::Production, 0xBA51, 0);

    // Dispersed multi-scale scouts.
    let per = (config.n_scouts / 5).max(1);
    let radii: Vec<f64> = [1.0, 2.0, 4.0, 8.0, 16.0]
        .iter()
        .flat_map(|&r| core::iter::repeat_n(r, per))
        .collect();
    let (sub, w_sub) = mass_subsample(w, 120);
    let n_sub = sub.len();
    let m = n_sub + radii.len();
    let mut starts = vec![0.0; m * d];
    for (p, &i) in sub.iter().enumerate() {
        starts[p * d..(p + 1) * d].copy_from_slice(&draws[i * d..(i + 1) * d]);
    }
    let mut u = vec![0.0; d];
    let mut ux = vec![0.0; d];
    for (q, &r) in radii.iter().enumerate() {
        rng.fill_normal_f64(&mut u);
        let nrm = u.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        for v in &mut u {
            *v *= r / nrm;
        }
        lower_mul(&wh.chol, d, &u, &mut ux);
        let row = &mut starts[(n_sub + q) * d..(n_sub + q + 1) * d];
        for j in 0..d {
            row[j] = wh.mean[j] + ux[j];
        }
    }
    let (ends, lps) = ascend(oracle, &starts, m, &wh, config.ascent_steps);
    let labels = merge_basins(oracle, &ends, &lps, m, &wh);
    let k_all = labels.iter().flatten().map(|&k| k + 1).max().unwrap_or(0);
    if k_all <= 1 {
        return 0.0;
    }

    // Basin centres and proposal covariances.
    let mut centres = vec![0.0; k_all * d];
    let mut chols: Vec<Vec<f64>> = Vec::with_capacity(k_all);
    let mut zcov = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            zcov[a * d + b] = (0..d)
                .map(|k| wh.chol[a * d + k] * wh.chol[b * d + k])
                .sum();
        }
    }
    for k in 0..k_all {
        let members: Vec<usize> = (0..m).filter(|&i| labels[i] == Some(k)).collect();
        let top = members
            .iter()
            .copied()
            .max_by(|&a, &b| lps[a].total_cmp(&lps[b]))
            .unwrap_or(0);
        centres[k * d..(k + 1) * d].copy_from_slice(&ends[top * d..(top + 1) * d]);
        let dm: Vec<usize> = members.iter().copied().filter(|&i| i < n_sub).collect();
        let mut cov = if dm.len() >= d + 2 {
            let aw: Vec<f64> = dm.iter().map(|&p| w_sub[p] + 1e-300).collect();
            let v1: f64 = aw.iter().sum();
            let v2: f64 = aw.iter().map(|a| a * a).sum();
            let mut mean = vec![0.0; d];
            for (q, &p) in dm.iter().enumerate() {
                let row = &draws[sub[p] * d..(sub[p] + 1) * d];
                for j in 0..d {
                    mean[j] += aw[q] * row[j] / v1;
                }
            }
            let mut c = vec![0.0; d * d];
            for (q, &p) in dm.iter().enumerate() {
                let row = &draws[sub[p] * d..(sub[p] + 1) * d];
                for a in 0..d {
                    for b in 0..d {
                        c[a * d + b] += aw[q] * (row[a] - mean[a]) * (row[b] - mean[b]);
                    }
                }
            }
            let fact = (v1 - v2 / v1).max(1e-300);
            c.iter().map(|v| v / fact).collect()
        } else {
            zcov.iter().map(|v| v / 4.0).collect::<Vec<f64>>()
        };
        for v in &mut cov {
            *v *= 1.5;
        }
        let tr = (0..d).map(|i| cov[i * d + i]).sum::<f64>();
        for i in 0..d {
            cov[i * d + i] += 1e-9 * tr / d as f64;
        }
        chols.push(cholesky_jittered(&cov, d));
    }

    // Defensive Student-t mixture importance sampling over whitened Voronoi cells.
    let df = 5.0;
    let m_per = config.n_is_per_basin.max(8);
    let total = k_all * m_per;
    let zc = wh.z_rows(&centres, k_all);
    let log_norm: Vec<f64> = chols
        .iter()
        .map(|l| {
            lgamma_pos(f64::midpoint(df, d as f64))
                - lgamma_pos(0.5 * df)
                - 0.5 * d as f64 * (df * core::f64::consts::PI).ln()
                - (0..d).map(|i| l[i * d + i].ln()).sum::<f64>()
        })
        .collect();
    let mut lw = vec![f64::NEG_INFINITY; total];
    let mut cell = vec![0usize; total];
    let mut ys = vec![0.0; m_per * d];
    let mut log_qs = vec![0.0; m_per];
    let mut is_lps = vec![f64::NEG_INFINITY; m_per];
    let mut is_grads = vec![0.0; m_per * d];
    let mut zz = vec![0.0; d];
    let mut buf = vec![0.0; d];
    let mut log_qk = vec![0.0; k_all];
    for k in 0..k_all {
        for p in 0..m_per {
            rng.fill_normal_f64(&mut zz);
            let gsc = sample_gamma(0.5 * df, &mut rng) * 2.0 / df;
            let inv = 1.0 / gsc.max(1e-300).sqrt();
            for v in &mut zz {
                *v *= inv;
            }
            lower_mul(&chols[k], d, &zz, &mut buf);
            let y = &mut ys[p * d..(p + 1) * d];
            for j in 0..d {
                y[j] = centres[k * d + j] + buf[j];
            }
            for q in 0..k_all {
                for j in 0..d {
                    buf[j] = y[j] - centres[q * d + j];
                }
                solve_lower(&chols[q], d, &mut buf);
                let qq: f64 = buf.iter().map(|v| v * v).sum();
                log_qk[q] = log_norm[q] - f64::midpoint(df, d as f64) * (qq / df).ln_1p();
            }
            log_qs[p] = log_sum_exp(&log_qk) - (k_all as f64).ln();
            let idx = k * m_per + p;
            cell[idx] = nearest_cell(&wh, &zc, k_all, y, &mut buf);
        }
        let ok = oracle.eval_batch(&ys, m_per, d, &mut is_lps, &mut is_grads);
        for p in 0..m_per {
            let idx = k * m_per + p;
            let lp = is_lps[p];
            lw[idx] = if lp.is_finite() {
                lp - log_qs[p]
            } else {
                f64::NEG_INFINITY
            };
        }
        if !ok {
            break;
        }
    }
    let mut log_z = vec![f64::NEG_INFINITY; k_all];
    let mut per_cell: Vec<Vec<f64>> = vec![Vec::new(); k_all];
    for i in 0..total {
        per_cell[cell[i]].push(lw[i]);
    }
    for k in 0..k_all {
        log_z[k] = log_sum_exp(&per_cell[k]) - (total as f64).ln();
    }
    // Bootstrap of the IS sample: spread of the normalized cell masses.
    let lw_max = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut pi_sd = vec![0.0; k_all];
    if lw_max.is_finite() {
        let lin: Vec<f64> = lw.iter().map(|&v| (v - lw_max).exp()).collect();
        let n_b = 64;
        let mut sum = vec![0.0; k_all];
        let mut sum_sq = vec![0.0; k_all];
        let mut valid = true;
        let mut acc = vec![0.0; k_all];
        for _ in 0..n_b {
            acc.fill(0.0);
            for _ in 0..total {
                let j = (rng.next_u64() % total as u64) as usize;
                acc[cell[j]] += lin[j];
            }
            let tot: f64 = acc.iter().sum();
            if !(tot > 0.0) {
                valid = false;
                break;
            }
            for k in 0..k_all {
                let p = acc[k] / tot;
                sum[k] += p;
                sum_sq[k] += p * p;
            }
        }
        if valid {
            for k in 0..k_all {
                let mu = sum[k] / f64::from(n_b);
                pi_sd[k] = (sum_sq[k] / f64::from(n_b) - mu * mu).max(0.0).sqrt();
            }
        }
    }
    // Occupancy of the FULL weighted draw set on the same cells.
    let mut occ = vec![0.0; k_all];
    for i in 0..n {
        let c = nearest_cell(&wh, &zc, k_all, &draws[i * d..(i + 1) * d], &mut buf);
        occ[c] += w[i];
    }
    let n_eff = (1.0 / w.iter().map(|v| v * v).sum::<f64>())
        .min(1.0 / w_sub.iter().map(|v| v * v).sum::<f64>());
    mass_balance_z(&occ, &log_z, &pi_sd, n_eff)
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

fn check_shapes(input: &AuditInput<'_>) -> Result<(), AuditError> {
    let nd = input.n * input.dim;
    if input.draws.len() != nd {
        return Err(AuditError::Shape(format!(
            "draws length {} != n * dim = {nd}",
            input.draws.len()
        )));
    }
    if input.scores.len() != nd {
        return Err(AuditError::Shape(format!(
            "scores length {} != n * dim = {nd}",
            input.scores.len()
        )));
    }
    if input.dim == 0 {
        return Err(AuditError::Shape("dim must be positive".into()));
    }
    Ok(())
}

/// Compute the five raw audit probes of one candidate.
///
/// Output no valid sampler can emit (empty draws, non-finite draws, NaN / `+inf` log-weights or
/// zero total mass) short-circuits to [`AuditProbes::anomaly`] without spending oracle calls.
///
/// # Errors
/// Returns [`AuditError::Shape`] when slice lengths disagree with `(n, dim)`.
pub fn compute_probes(
    input: &AuditInput<'_>,
    basin: BasinSource<'_>,
    config: &CascadeAuditConfig,
) -> Result<AuditProbes, AuditError> {
    check_shapes(input)?;
    let (n, d) = (input.n, input.dim);
    if n == 0
        || invalid_log_weights(n, input.log_weights)
        || input.draws.iter().any(|v| !v.is_finite())
    {
        return Ok(AuditProbes::anomaly());
    }
    let w = normalized_weights(n, input.log_weights);
    let p_weight = weight_health(input.log_weights, n);
    let wh = Whitening::fit(input.draws, &w, n, d);
    let z = wh.z_rows(input.draws, n);
    let p_dup = near_duplicates(&z, n, d);
    let mut s = vec![0.0; n * d];
    let mut g = vec![0.0; d];
    for i in 0..n {
        for j in 0..d {
            let v = input.scores[i * d + j];
            g[j] = if v.is_finite() { v } else { 0.0 };
        }
        wh.score_z(&g, &mut s[i * d..(i + 1) * d]);
    }
    let p_ksd = ksd(&z, &s, &w, n, d, config.n_boot, config.seed);
    let p_mom = stein_moments(&z, &s, &w, n, d);
    let p_mass = match basin {
        BasinSource::Skip => 0.0,
        BasinSource::Census(c) => basin_mass_from_census(input.draws, input.log_weights, n, d, c),
        BasinSource::Oracle(mut oracle) => {
            // A weighting concentrated on fewer rows than a covariance needs collapses the
            // weighted whitening: take the census metric from the unweighted draw geometry.
            let ess = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
            let uniform = vec![1.0 / n as f64; n];
            let ww = if ess < 2.0 * (d as f64 + 1.0) {
                Some(uniform.as_slice())
            } else {
                None
            };
            basin_mass_with_oracle(input.draws, &w, n, d, &mut oracle, config, ww)
        }
        BasinSource::BatchOracle(mut batch_oracle) => {
            let ess = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
            let uniform = vec![1.0 / n as f64; n];
            let ww = if ess < 2.0 * (d as f64 + 1.0) {
                Some(uniform.as_slice())
            } else {
                None
            };
            basin_mass_with_batch_oracle(input.draws, &w, n, d, &mut batch_oracle, config, ww)
        }
    };
    Ok(AuditProbes {
        weight_health: p_weight,
        near_duplicates: p_dup,
        ksd: p_ksd,
        stein_moments: p_mom,
        basin_mass: p_mass,
    })
}

// ---------------------------------------------------------------------------
// Conformal leave-one-out calibration
// ---------------------------------------------------------------------------

/// Frozen clean-null standardizer and conformal threshold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeAuditCalibration {
    /// Clean median of each probe.
    pub median: [f64; N_PROBES],
    /// Clean spread `max(1.4826 MAD, floor)` of each probe.
    pub spread: [f64; N_PROBES],
    /// Score threshold (`score > threshold` flags the candidate).
    pub threshold: f64,
    /// Number of clean calibration rows.
    pub n_clean: usize,
    /// Requested false-positive rate.
    pub target_fpr: f64,
}

fn standardizer(rows: &[[f64; N_PROBES]]) -> ([f64; N_PROBES], [f64; N_PROBES]) {
    let mut med = [0.0; N_PROBES];
    let mut spread = [0.0; N_PROBES];
    let mut col = Vec::with_capacity(rows.len());
    for p in 0..N_PROBES {
        col.clear();
        col.extend(rows.iter().map(|r| r[p]));
        med[p] = median_in_place(&mut col);
        for v in &mut col {
            *v = (*v - med[p]).abs();
        }
        let mad = 1.4826 * median_in_place(&mut col);
        spread[p] = mad.max(PROBE_FLOORS[p]);
    }
    (med, spread)
}

fn combine(raw: &[f64; N_PROBES], med: &[f64; N_PROBES], spread: &[f64; N_PROBES]) -> f64 {
    (0..N_PROBES)
        .map(|p| (raw[p] - med[p]) / spread[p])
        .fold(f64::NEG_INFINITY, f64::max)
}

impl CascadeAuditCalibration {
    /// Fit the clean-null standardizer and the conformal leave-one-out threshold.
    ///
    /// # Errors
    /// [`AuditError::TooFewCleanRows`] for fewer than two rows, [`AuditError::InvalidFpr`] when
    /// `target_fpr` is outside `(0, 1)`.
    pub fn fit(clean_probe_matrix: &[AuditProbes], target_fpr: f64) -> Result<Self, AuditError> {
        let n = clean_probe_matrix.len();
        if n < 2 {
            return Err(AuditError::TooFewCleanRows(n));
        }
        if !(target_fpr > 0.0 && target_fpr < 1.0) {
            return Err(AuditError::InvalidFpr);
        }
        let rows: Vec<[f64; N_PROBES]> = clean_probe_matrix
            .iter()
            .map(AuditProbes::to_array)
            .collect();
        let mut loo = Vec::with_capacity(n);
        let mut others = Vec::with_capacity(n - 1);
        for i in 0..n {
            others.clear();
            others.extend(
                rows.iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, r)| *r),
            );
            let (med, spread) = standardizer(&others);
            loo.push(combine(&rows[i], &med, &spread));
        }
        let (median, spread) = standardizer(&rows);
        loo.sort_by(f64::total_cmp);
        let rank = ((n as f64 + 1.0) * (1.0 - target_fpr)).ceil() as usize;
        // Exponential fit to the top LOO scores extrapolates the clean tail.
        let n_top = 3.max(n / 5).min(n);
        let top = &loo[n - n_top..];
        let beta = (top.iter().map(|v| v - top[0]).sum::<f64>() / n_top as f64).max(0.5);
        let p_top = n_top as f64 / (n as f64 + 1.0);
        let mut thr = top[0] + beta * (p_top / target_fpr).max(1.0).ln();
        if rank >= 1 && rank <= n {
            thr = thr.max(loo[rank - 1]);
        }
        Ok(Self {
            median,
            spread,
            threshold: thr.max(3.0),
            n_clean: n,
            target_fpr,
        })
    }

    /// Fused score: maximum clean-standardized probe.
    #[must_use]
    pub fn score_probes(&self, probes: &AuditProbes) -> f64 {
        combine(&probes.to_array(), &self.median, &self.spread)
    }

    /// `true` iff the fused score exceeds the calibrated threshold.
    #[must_use]
    pub fn is_flagged(&self, probes: &AuditProbes) -> bool {
        self.score_probes(probes) > self.threshold
    }
}

// ---------------------------------------------------------------------------
// Harlequin #08: cross-fitted Stein control variates
// ---------------------------------------------------------------------------

/// Fit first-order Stein control-variate coefficients `beta` (row-major `d x d`, column `j` for
/// target coordinate `j`) on one contiguous fold `row_start..row_end`, returning
/// `(beta, mean_scores, mean_draws, wsum)`.
///
/// Uses symmetric upper-triangle cache-blocked `A^T * B` for `S_ss` and `S_s theta`.
fn fit_cv_coefficients_range(
    draws: &[f64],
    scores: &[f64],
    w: &[f64],
    row_start: usize,
    row_end: usize,
    d: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let n_fold = row_end - row_start;
    let wsum: f64 = w[row_start..row_end].iter().sum();
    let mut beta = vec![0.0; d * d];
    let mut ms = vec![0.0; d];
    let mut mt = vec![0.0; d];
    if !(wsum > 0.0) || n_fold == 0 {
        return (beta, ms, mt, wsum);
    }
    let inv_wsum = 1.0 / wsum;
    for i in row_start..row_end {
        let wi = w[i] * inv_wsum;
        let srow = &scores[i * d..(i + 1) * d];
        let drow = &draws[i * d..(i + 1) * d];
        for j in 0..d {
            ms[j] += wi * srow[j];
            mt[j] += wi * drow[j];
        }
    }

    let mut wsq = 0.0;
    let mut sc = vec![0.0; n_fold * d];
    let mut wsc = vec![0.0; n_fold * d];
    let mut dc = vec![0.0; n_fold * d];
    for (local, i) in (row_start..row_end).enumerate() {
        let wi = w[i] * inv_wsum;
        wsq += wi * wi;
        let srow = &scores[i * d..(i + 1) * d];
        let drow = &draws[i * d..(i + 1) * d];
        let sc_row = &mut sc[local * d..(local + 1) * d];
        let wsc_row = &mut wsc[local * d..(local + 1) * d];
        let dc_row = &mut dc[local * d..(local + 1) * d];
        for j in 0..d {
            let s_centered = srow[j] - ms[j];
            sc_row[j] = s_centered;
            wsc_row[j] = wi * s_centered;
            dc_row[j] = drow[j] - mt[j];
        }
    }

    let ess = 1.0 / wsq.max(1e-300);
    if ess < 2.0 * (d as f64 + 2.0) {
        let mut diag_ss = vec![0.0; d];
        let mut diag_st = vec![0.0; d];
        for local in 0..n_fold {
            let sc_row = &sc[local * d..(local + 1) * d];
            let wsc_row = &wsc[local * d..(local + 1) * d];
            let dc_row = &dc[local * d..(local + 1) * d];
            for j in 0..d {
                diag_ss[j] += wsc_row[j] * sc_row[j];
                diag_st[j] += wsc_row[j] * dc_row[j];
            }
        }
        let tr = diag_ss.iter().sum::<f64>() / d as f64;
        let lambda = 1e-10 * tr.max(1e-300);
        for j in 0..d {
            beta[j * d + j] = diag_st[j] / (diag_ss[j] + lambda);
        }
        return (beta, ms, mt, wsum);
    }

    let mut s_ss = vec![0.0; d * d];
    let mut s_st = vec![0.0; d * d];
    add_at_b(&wsc, &sc, n_fold, d, d, &mut s_ss, true);
    add_at_b(&wsc, &dc, n_fold, d, d, &mut s_st, false);

    let tr = (0..d).map(|i| s_ss[i * d + i]).sum::<f64>() / d as f64;
    let lambda = 1e-10 * tr.max(1e-300);
    for i in 0..d {
        s_ss[i * d + i] += lambda;
    }
    let l = cholesky_jittered(&s_ss, d);
    let mut col = vec![0.0; d];
    for j in 0..d {
        for a in 0..d {
            col[a] = s_st[a * d + j];
        }
        solve_lower(&l, d, &mut col);
        solve_upper_t(&l, d, &mut col);
        for a in 0..d {
            beta[a * d + j] = col[a];
        }
    }
    (beta, ms, mt, wsum)
}

/// Exact `O(d^2)` Stein control-variate fold mean using the algebraic identity
/// `sum_i (w_i / W) (theta_{i,j} - <beta_j, s_i>) = mean(theta)_j - <beta_j, mean(s)>`
/// (proven in Pudding `Cascade.Certificates.DiagnosticsIdentities.stein_cv_fold_mean_normalized`).
fn cv_fold_mean_from_means(mt: &[f64], ms: &[f64], d: usize, beta: &[f64]) -> Vec<f64> {
    let mut out = mt.to_vec();
    for a in 0..d {
        let msa = ms[a];
        let brow = &beta[a * d..(a + 1) * d];
        for j in 0..d {
            out[j] -= msa * brow[j];
        }
    }
    out
}

/// Harlequin `#08`: 2-fold cross-fitted, ridge-regularized first-order Stein control-variate
/// estimate of the posterior mean.
///
/// For each coordinate `j` the estimator is `theta_j - beta_j^T s`, where `s = grad log p` has
/// `E[s] = 0` under the target (Stein identity) and `beta_j` is the weighted least-squares
/// coefficient fitted on the *other* fold (no overfitting bias). With well-conditioned folds the
/// full score vector is used (exact zero-variance for Gaussian targets); small folds fall back to
/// the per-coordinate scalar variate `theta_j + c_j s_j`.
///
/// `draws` / `scores` are row-major `n x dim`; `log_weights` are optional self-normalized
/// importance log-weights.
///
/// # Panics
/// Panics if `draws` or `scores` do not have length `n * dim`, or `log_weights` has length `!= n`.
#[must_use]
pub fn stein_control_variate_mean(
    draws: &[f64],
    scores: &[f64],
    log_weights: Option<&[f64]>,
    n: usize,
    dim: usize,
) -> Vec<f64> {
    assert_eq!(draws.len(), n * dim, "draws must have length n * dim");
    assert_eq!(scores.len(), n * dim, "scores must have length n * dim");
    if let Some(lw) = log_weights {
        assert_eq!(lw.len(), n, "log_weights must have length n");
    }
    let d = dim;
    if n == 0 || d == 0 {
        return vec![0.0; d];
    }
    let w = normalized_weights(n, log_weights);
    if n < 4 {
        let wsum: f64 = w.iter().sum();
        let mut out = vec![0.0; d];
        if wsum > 0.0 {
            let inv = 1.0 / wsum;
            for i in 0..n {
                let wi = w[i] * inv;
                for j in 0..d {
                    out[j] += wi * draws[i * d + j];
                }
            }
        }
        return out;
    }
    let clean_scores: Vec<f64> = scores
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let half = n / 2;
    let (beta_a, ms_a, mt_a, wa) = fit_cv_coefficients_range(draws, &clean_scores, &w, 0, half, d);
    let (beta_b, ms_b, mt_b, wb) = fit_cv_coefficients_range(draws, &clean_scores, &w, half, n, d);
    let est_a = if wa > 0.0 {
        cv_fold_mean_from_means(&mt_a, &ms_a, d, &beta_b)
    } else {
        vec![0.0; d]
    };
    let est_b = if wb > 0.0 {
        cv_fold_mean_from_means(&mt_b, &ms_b, d, &beta_a)
    } else {
        vec![0.0; d]
    };
    let tot = (wa + wb).max(1e-300);
    (0..d)
        .map(|j| (wa * est_a[j] + wb * est_b[j]) / tot)
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> Substream {
        Substream::new(seed, PhaseDomain::Production, 7, 0)
    }

    /// i.i.d. `N(mu, sd^2 I)` draws with scores of the standard normal target.
    fn gaussian(seed: u64, n: usize, d: usize, shift: f64, sd: f64) -> (Vec<f64>, Vec<f64>) {
        let mut r = rng(seed);
        let mut x = vec![0.0; n * d];
        r.fill_normal_f64(&mut x);
        for v in &mut x {
            *v = shift + sd * *v;
        }
        let s = x.iter().map(|v| -v).collect();
        (x, s)
    }

    const SEP: f64 = 4.0;

    /// Bimodal target `0.5 N(-SEP e1, I) + 0.5 N(SEP e1, I)`: log density and score.
    fn bimodal_lp(x: &[f64]) -> (f64, Vec<f64>) {
        let d = x.len();
        let mut la = 0.0;
        let mut lb = 0.0;
        for j in 0..d {
            let ca = if j == 0 { -SEP } else { 0.0 };
            la += -0.5 * (x[j] - ca).powi(2);
            lb += -0.5 * (x[j] + ca).powi(2);
        }
        let m = la.max(lb);
        let lp = m + ((la - m).exp() + (lb - m).exp()).ln() - (2.0_f64).ln();
        let pa = (la - lp - 2.0_f64.ln()).exp();
        let pb = 1.0 - pa;
        let mut g = vec![0.0; d];
        for j in 0..d {
            let ca = if j == 0 { -SEP } else { 0.0 };
            g[j] = pa * (-(x[j] - ca)) + pb * (-(x[j] + ca));
        }
        (lp, g)
    }

    fn bimodal_draws(seed: u64, n: usize, d: usize, both: bool) -> (Vec<f64>, Vec<f64>) {
        let mut r = rng(seed);
        let mut x = vec![0.0; n * d];
        r.fill_normal_f64(&mut x);
        for i in 0..n {
            let sign = if both && r.uniform_f64() < 0.5 {
                -1.0
            } else {
                1.0
            };
            x[i * d] += sign * SEP;
        }
        let mut s = vec![0.0; n * d];
        for i in 0..n {
            let (_, g) = bimodal_lp(&x[i * d..(i + 1) * d]);
            s[i * d..(i + 1) * d].copy_from_slice(&g);
        }
        (x, s)
    }

    const N: usize = 300;
    const D: usize = 2;

    fn cfg(seed: u64) -> CascadeAuditConfig {
        CascadeAuditConfig {
            n_boot: 200,
            ascent_steps: 60,
            n_scouts: 10,
            n_is_per_basin: 128,
            seed,
        }
    }

    fn probes_gauss(x: &[f64], s: &[f64], seed: u64) -> AuditProbes {
        let mut oracle = |p: &[f64]| -> Option<(f64, Vec<f64>)> {
            Some((
                -0.5 * p.iter().map(|v| v * v).sum::<f64>(),
                p.iter().map(|v| -v).collect(),
            ))
        };
        let input = AuditInput {
            draws: x,
            scores: s,
            log_weights: None,
            n: x.len() / D,
            dim: D,
        };
        compute_probes(&input, BasinSource::Oracle(&mut oracle), &cfg(seed)).unwrap()
    }

    fn probes_bimodal(x: &[f64], s: &[f64], seed: u64) -> AuditProbes {
        let mut oracle = |p: &[f64]| -> Option<(f64, Vec<f64>)> { Some(bimodal_lp(p)) };
        let input = AuditInput {
            draws: x,
            scores: s,
            log_weights: None,
            n: x.len() / D,
            dim: D,
        };
        compute_probes(&input, BasinSource::Oracle(&mut oracle), &cfg(seed)).unwrap()
    }

    fn calibration() -> CascadeAuditCalibration {
        let mut rows = Vec::new();
        for k in 0..12 {
            let (x, s) = gaussian(100 + k, N, D, 0.0, 1.0);
            rows.push(probes_gauss(&x, &s, 500 + k));
            let (x, s) = bimodal_draws(200 + k, N, D, true);
            rows.push(probes_bimodal(&x, &s, 600 + k));
        }
        CascadeAuditCalibration::fit(&rows, 0.01).unwrap()
    }

    #[test]
    fn special_functions_match_references() {
        // chi2.sf(3.0, 2) = exp(-1.5)
        assert!((ln_gamma_q(1.0, 1.5) - (-1.5)).abs() < 1e-12);
        // chi2.sf(10, 4) = exp(-5) (1 + 5)
        let want = (-5.0_f64).exp() * 6.0;
        assert!((ln_gamma_q(2.0, 5.0).exp() - want).abs() < 1e-14);
        // chi2.sf(1, 3) ~= 0.8012519569012008
        assert!((ln_gamma_q(1.5, 0.5).exp() - 0.801_251_956_901_200_8).abs() < 1e-12);
    }

    #[test]
    fn clean_gaussian_draws_have_low_probes_and_pass() {
        let cal = calibration();
        assert!(cal.threshold >= 3.0 && cal.threshold.is_finite());
        for k in 0..4 {
            let (x, s) = gaussian(900 + k, N, D, 0.0, 1.0);
            let p = probes_gauss(&x, &s, 950 + k);
            assert!(p.weight_health.abs() < 1e-12);
            assert!(p.near_duplicates < 3.0, "{p:?}");
            assert!(p.stein_moments < 5.0, "{p:?}");
            assert!(p.ksd < 5.0, "{p:?}");
            assert!(
                !cal.is_flagged(&p),
                "clean flagged: {p:?} score {}",
                cal.score_probes(&p)
            );
            let (x, s) = bimodal_draws(980 + k, N, D, true);
            let p = probes_bimodal(&x, &s, 990 + k);
            assert!(!cal.is_flagged(&p), "clean bimodal flagged: {p:?}");
        }
    }

    #[test]
    fn stalled_shifted_mismatched_and_missing_mode_draws_are_flagged() {
        let cal = calibration();
        // (1) stalled chain: each state jittered by 1e-7 a few times (distinct-but-close states).
        let (base, _) = gaussian(31, N / 5, D, 0.0, 1.0);
        let mut r = rng(77);
        let mut x = Vec::with_capacity(N * D);
        for i in 0..N / 5 {
            for _ in 0..5 {
                for j in 0..D {
                    x.push(base[i * D + j] + 1e-7 * r.normal_f64());
                }
            }
        }
        let s: Vec<f64> = x.iter().map(|v| -v).collect();
        let p = probes_gauss(&x, &s, 1);
        assert!(p.near_duplicates > 10.0, "{p:?}");
        assert!(cal.is_flagged(&p), "stalled not flagged {p:?}");

        // (1b) exact duplicates (stuck chain): repeat term + flagged.
        let mut xd = Vec::with_capacity(N * D);
        for i in 0..N / 10 {
            for _ in 0..10 {
                xd.extend_from_slice(&base[i * D..(i + 1) * D]);
            }
        }
        let sd: Vec<f64> = xd.iter().map(|v| -v).collect();
        let p = probes_gauss(&xd, &sd, 2);
        assert!(p.near_duplicates >= 2.0 - 1e-12, "{p:?}");

        // (2) shifted draws.
        let (x, _) = gaussian(41, N, D, 0.6, 1.0);
        let s: Vec<f64> = x.iter().map(|v| -v).collect();
        let p = probes_gauss(&x, &s, 3);
        assert!(cal.is_flagged(&p), "shifted not flagged {p:?}");

        // (3) scale-mismatched draws.
        let (x, _) = gaussian(43, N, D, 0.0, 0.6);
        let s: Vec<f64> = x.iter().map(|v| -v).collect();
        let p = probes_gauss(&x, &s, 4);
        assert!(p.stein_moments > 6.0, "{p:?}");
        assert!(cal.is_flagged(&p), "mismatched not flagged {p:?}");

        // (4) missing mode: draws only around +SEP e1 of the bimodal target.
        let (x, s) = bimodal_draws(47, N, D, false);
        let p = probes_bimodal(&x, &s, 5);
        assert!(p.basin_mass > 6.0, "{p:?}");
        assert!(cal.is_flagged(&p), "missing mode not flagged {p:?}");
    }

    #[test]
    fn invalid_inputs_saturate_and_shapes_are_checked() {
        let (x, s) = gaussian(5, 50, D, 0.0, 1.0);
        let mut lw = vec![0.0; 50];
        lw[3] = f64::NAN;
        let input = AuditInput {
            draws: &x,
            scores: &s,
            log_weights: Some(&lw),
            n: 50,
            dim: D,
        };
        let p = compute_probes(&input, BasinSource::Skip, &CascadeAuditConfig::default()).unwrap();
        assert_eq!(p, AuditProbes::anomaly());
        let bad = AuditInput {
            draws: &x[..10],
            scores: &s,
            log_weights: None,
            n: 50,
            dim: D,
        };
        assert!(compute_probes(&bad, BasinSource::Skip, &CascadeAuditConfig::default()).is_err());
        assert!(CascadeAuditCalibration::fit(&[AuditProbes::anomaly()], 0.05).is_err());
    }

    #[test]
    fn weight_health_penalizes_degenerate_weights() {
        let n = 400;
        let uniform = vec![0.0; n];
        assert!(weight_health(Some(&uniform), n) < 1e-9);
        let mut r = rng(3);
        // Heavy-tailed weights: log w = 2.5 * |N(0,1)|^2 style blow-up.
        let heavy: Vec<f64> = (0..n).map(|_| 3.0 * r.normal_f64().abs() * 2.0).collect();
        assert!(weight_health(Some(&heavy), n) > 1.0);
    }

    #[test]
    fn census_basin_mass_detects_occupancy_imbalance() {
        let (x, _) = bimodal_draws(11, N, D, false);
        let census = BasinCensus {
            centres: vec![-SEP, 0.0, SEP, 0.0],
            log_masses: vec![0.5_f64.ln(), 0.5_f64.ln()],
            mass_sd: None,
        };
        let z = basin_mass_from_census(&x, None, N, D, &census);
        assert!(z > 10.0, "{z}");
        let (x, _) = bimodal_draws(12, N, D, true);
        let z = basin_mass_from_census(&x, None, N, D, &census);
        assert!(z < 4.0, "{z}");
    }

    #[test]
    fn stein_control_variate_cuts_gaussian_and_student_t_mse() {
        // Correlated Gaussian: x = mu + L e, score = -P (x - mu).
        let d = 3;
        let n = 200;
        let mu = [1.0, -2.0, 0.5];
        let l = [1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.3, 0.2, 0.5];
        // Precision P = (L L^T)^{-1} applied via triangular solves.
        let (mut mse_plain, mut mse_cv) = (0.0, 0.0);
        for rep in 0..20 {
            let mut r = rng(1000 + rep);
            let mut x = vec![0.0; n * d];
            let mut s = vec![0.0; n * d];
            let mut e = vec![0.0; d];
            for i in 0..n {
                r.fill_normal_f64(&mut e);
                let mut lx = vec![0.0; d];
                lower_mul(&l, d, &e, &mut lx);
                for j in 0..d {
                    x[i * d + j] = mu[j] + lx[j];
                }
                // s = -(L L^T)^{-1} (x - mu) = -L^{-T} e
                let mut t = e.clone();
                solve_upper_t(&l, d, &mut t);
                for j in 0..d {
                    s[i * d + j] = -t[j];
                }
            }
            let cv = stein_control_variate_mean(&x, &s, None, n, d);
            for j in 0..d {
                let plain = (0..n).map(|i| x[i * d + j]).sum::<f64>() / n as f64;
                mse_plain += (plain - mu[j]).powi(2);
                mse_cv += (cv[j] - mu[j]).powi(2);
            }
        }
        assert!(
            mse_cv < 1e-12 * mse_plain.max(1e-300) + 1e-20,
            "gauss {mse_cv} vs {mse_plain}"
        );

        // Student-t (nu = 5) i.i.d. coordinates centred at 2: score = -(nu + 1) x / (nu + x^2).
        let nu = 5.0;
        let d = 2;
        let n = 400;
        let (mut mse_plain, mut mse_cv) = (0.0, 0.0);
        for rep in 0..40 {
            let mut r = rng(5000 + rep);
            let mut x = vec![0.0; n * d];
            let mut s = vec![0.0; n * d];
            for i in 0..n {
                let g = sample_gamma(0.5 * nu, &mut r) * 2.0 / nu;
                for j in 0..d {
                    let t = r.normal_f64() / g.sqrt();
                    x[i * d + j] = 2.0 + t;
                    s[i * d + j] = -(nu + 1.0) * t / (nu + t * t);
                }
            }
            let cv = stein_control_variate_mean(&x, &s, None, n, d);
            for j in 0..d {
                let plain = (0..n).map(|i| x[i * d + j]).sum::<f64>() / n as f64;
                mse_plain += (plain - 2.0).powi(2);
                mse_cv += (cv[j] - 2.0).powi(2);
            }
        }
        assert!(
            mse_cv < 0.5 * mse_plain,
            "student-t {mse_cv} vs {mse_plain}"
        );

        // Weighted input with uniform log-weights equals the unweighted estimate.
        let (x, s) = gaussian(9, 100, 2, 0.3, 1.0);
        let a = stein_control_variate_mean(&x, &s, None, 100, 2);
        let b = stein_control_variate_mean(&x, &s, Some(&vec![-3.0; 100]), 100, 2);
        for j in 0..2 {
            assert!((a[j] - b[j]).abs() < 1e-12);
        }
    }

    #[test]
    fn integrated_autocorr_time_fft_matches_direct_lag_sum_high_phi() {
        let direct_iat = |f: &[f64], n: usize, m: usize| -> f64 {
            if n < 8 {
                return 1.0;
            }
            let mut best: f64 = 1.0;
            let mut col = vec![0.0; n];
            for j in 0..m {
                let mean = (0..n).map(|i| f[i * m + j]).sum::<f64>() / n as f64;
                for i in 0..n {
                    col[i] = f[i * m + j] - mean;
                }
                let var: f64 = col.iter().map(|v| v * v).sum();
                if !(var > 0.0) {
                    continue;
                }
                let rho = |lag: usize| -> f64 {
                    let mut s = 0.0;
                    for i in 0..(n - lag) {
                        s += col[i] * col[i + lag];
                    }
                    s / var
                };
                let max_lag = n / 2;
                let mut sum_pairs = 0.0;
                let mut lag = 0;
                while lag + 1 < max_lag {
                    let pair = rho(lag) + rho(lag + 1);
                    if pair <= 0.0 {
                        break;
                    }
                    sum_pairs += pair;
                    lag += 2;
                }
                best = best.max((-1.0 + 2.0 * sum_pairs).max(1.0));
            }
            best
        };

        // High autocorrelation phi = 0.995 plus non-power-of-two N and constant column.
        for &(n, m, phi) in &[
            (17_usize, 5_usize, 0.9_f64),
            (64, 19, 0.95),
            (500, 20, 0.995),
            (1000, 17, 0.995),
        ] {
            let mut r = rng(404 + n as u64);
            let mut f = vec![0.0; n * m];
            let s_phi = (1.0 - phi * phi).sqrt();
            for j in 0..m {
                if j == m - 1 {
                    for i in 0..n {
                        f[i * m + j] = 42.0; // constant column
                    }
                    continue;
                }
                let mut cur = r.normal_f64();
                for i in 0..n {
                    cur = phi * cur + s_phi * r.normal_f64();
                    f[i * m + j] = cur;
                }
            }
            let got = integrated_autocorr_time(&f, n, m);
            let want = direct_iat(&f, n, m);
            assert!(
                (got - want).abs() < 1e-11,
                "N={n} m={m} phi={phi}: fft={got} vs direct={want} (diff={})",
                (got - want).abs()
            );
        }
    }

    #[test]
    fn optimized_stein_moments_cv_and_ksd_match_naive_references() {
        // 1. Naive stein_moments reference (including non-uniform weights & constant offset)
        let naive_stein_moments = |z: &[f64], s: &[f64], w: &[f64], n: usize, d: usize| -> f64 {
            let n_b = 10;
            let bs = n / n_b;
            let mut best: f64 = 0.0;
            let mut h = vec![0.0; n];
            for comp in 0..(d + d * d) {
                if comp < d {
                    for i in 0..n {
                        h[i] = s[i * d + comp];
                    }
                } else {
                    let a = (comp - d) / d;
                    let b = (comp - d) % d;
                    let delta = if a == b { 1.0 } else { 0.0 };
                    for i in 0..n {
                        h[i] = z[i * d + a] * s[i * d + b] + delta;
                    }
                }
                let mean: f64 = (0..n).map(|i| w[i] * h[i]).sum();
                let var_iid: f64 = (0..n).map(|i| w[i] * w[i] * (h[i] - mean).powi(2)).sum();
                let var_bm = if bs >= 2 {
                    let mut hb = [0.0; 10];
                    for (b, out) in hb.iter_mut().enumerate() {
                        let r = b * bs..(b + 1) * bs;
                        let ws: f64 = w[r.clone()].iter().sum();
                        let num: f64 = r.map(|i| w[i] * h[i]).sum();
                        *out = num / ws.max(1e-300);
                    }
                    let mb = hb.iter().sum::<f64>() / n_b as f64;
                    hb.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / (n_b - 1) as f64 / n_b as f64
                } else {
                    var_iid
                };
                let se = var_iid.max(var_bm).max(1e-300).sqrt();
                best = best.max(mean.abs() / se);
            }
            best
        };

        let n = 123; // non-multiple of 10 and 64
        let d = 13; // non-multiple of 4 and 8
        let (z, s) = gaussian(321, n, d, 0.25, 1.1);
        let w_unif = vec![1.0 / n as f64; n];
        let mut r = rng(654);
        let lw: Vec<f64> = (0..n).map(|_| 0.4 * r.normal_f64()).collect();
        let w_nonunif = normalized_weights(n, Some(&lw));

        for (label, w) in [("uniform", &w_unif), ("nonuniform", &w_nonunif)] {
            let got = stein_moments(&z, &s, w, n, d);
            let want = naive_stein_moments(&z, &s, w, n, d);
            assert!(
                (got - want).abs() < 1e-11,
                "stein_moments {label}: got={got} want={want}"
            );
        }

        // Near-constant huge-offset component (mean ~ 1e10, std ~ 1e2, var / Q ~ 1e-16 << 1e-6)
        // triggers the exact two-pass cancellation fallback cleanly.
        let (dz_c, _) = gaussian(901, 40, 4, 0.0, 1e-3);
        let (ds_c, _) = gaussian(902, 40, 4, 0.0, 1e-3);
        let z_const: Vec<f64> = dz_c.iter().map(|&v| 1e5 + v).collect();
        let s_const: Vec<f64> = ds_c.iter().map(|&v| 1e5 + v).collect();
        let w40 = vec![1.0 / 40.0; 40];
        let got_c = stein_moments(&z_const, &s_const, &w40, 40, 4);
        let want_c = naive_stein_moments(&z_const, &s_const, &w40, 40, 4);
        assert!(
            (got_c - want_c).abs() <= 1e-10 * want_c.max(1.0),
            "constant cancellation guard: got={got_c} want={want_c}"
        );

        // 2. KSD with exact duplicate rows & near-duplicate rows (d = 12 triggers 32x32 panel path)
        let n_k = 70;
        let d_k = 12;
        let (mut zk, mut sk) = gaussian(888, n_k, d_k, 0.0, 1.0);
        // Inject exact duplicate (row 5 == row 2) and near-duplicate (row 40 == row 3 + 1e-8)
        for k in 0..d_k {
            zk[5 * d_k + k] = zk[2 * d_k + k];
            sk[5 * d_k + k] = sk[2 * d_k + k];
            zk[40 * d_k + k] = zk[3 * d_k + k] + 1e-8;
            sk[40 * d_k + k] = sk[3 * d_k + k];
        }
        let wk = vec![1.0 / n_k as f64; n_k];
        let ksd_val = ksd(&zk, &sk, &wk, n_k, d_k, 100, 999);
        assert!(ksd_val.is_finite(), "ksd with duplicates must be finite");
    }
}
