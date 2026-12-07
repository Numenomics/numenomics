//! Paper 01: Jet-Sheaf Atlas (Affine-Chart Radial Taylor Collapse).
//!
//! Builds a Partition-of-Unity atlas of local Mahalanobis charts, evaluates 4th-order
//! directional Taylor jets along rays (`TaylorJet4Evaluator` or honest finite-difference
//! fallback), collapses each ray onto a truncated radial Student-`t` proposal with exact
//! closed-form normalizer, and produces importance-weighted particles with Paper 14 `HzPsis`.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use core::f64::consts::PI;
use std::sync::Arc;

use faer::Mat;
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, DerivativeSource, EvalOutcome, Jet4, OracleDescriptor,
    OracleError, SyncOracle, TaylorJet4Evaluator,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{InferenceResult, ResultPayload, WeightedParticlesArchive};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    can_report_evidence, invert_precision_chol, log_sum_exp, make_provenance, sample_chi2,
    stabilized_cholesky,
};

/// A single affine Mahalanobis chart in the Jet-Sheaf Atlas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffineChartSpec {
    /// Chart center `mu_c` in `R^d`.
    pub center: Vec<f64>,
    /// Optional diagonal precision scales (if `None`, estimated locally via finite differences).
    pub diag_scale: Option<Vec<f64>>,
    /// Positive chart selection weight `w_c > 0` (normalized internally).
    pub weight: f64,
}

/// Configuration for Paper 01 Jet-Sheaf Atlas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JetSheafConfig {
    /// Affine chart specifications. If empty, a single chart at the origin is constructed.
    pub charts: Vec<AffineChartSpec>,
    /// Finite-difference step size `h` used when `TaylorJet4` is unavailable (default `1e-2`).
    pub fd_step: f64,
    /// Minimum radial proposal scale (default `0.15`).
    pub min_radial_scale: f64,
    /// Maximum radial proposal scale (default `8.0`).
    pub max_radial_scale: f64,
}

impl Default for JetSheafConfig {
    fn default() -> Self {
        Self {
            charts: Vec::new(),
            fd_step: 1e-2,
            min_radial_scale: 0.15,
            max_radial_scale: 8.0,
        }
    }
}

/// Internal compiled affine chart with lower Cholesky `L` of covariance `Sigma = L L^T`.
#[derive(Clone, Debug)]
struct CompiledChart {
    center: Vec<f64>,
    chol_l: Mat<f64>,
    inv_diag: Vec<f64>,
    log_det_l: f64,
    weight: f64,
    log_weight: f64,
    f0_at_center: Option<f64>,
}

impl CompiledChart {
    /// Compute squared Mahalanobis distance `||L^{-1}(theta - center)||^2` using scratch `z`.
    fn mahalanobis_sq(&self, theta: &[f64], z: &mut [f64]) -> f64 {
        let d = self.center.len();
        for i in 0..d {
            let mut s = theta[i] - self.center[i];
            for (j, &zj) in z.iter().enumerate().take(i) {
                s -= self.chol_l[(i, j)] * zj;
            }
            z[i] = s * self.inv_diag[i];
        }
        z[..d].iter().map(|&zi| zi * zi).sum()
    }

    /// Map whitened vector `y` to `theta = center + L * y`.
    fn map_from_whitened(&self, y: &[f64], out: &mut [f64]) {
        let d = self.center.len();
        for (i, dst) in out.iter_mut().enumerate().take(d) {
            let mut acc = self.center[i];
            for (j, &yj) in y.iter().enumerate().take(i + 1) {
                acc += self.chol_l[(i, j)] * yj;
            }
            *dst = acc;
        }
    }

    /// Map direction `u` to ray direction `v = L * u`.
    fn map_direction(&self, u: &[f64], out: &mut [f64]) {
        let d = self.center.len();
        for (i, dst) in out.iter_mut().enumerate().take(d) {
            let mut acc = 0.0;
            for (j, &uj) in u.iter().enumerate().take(i + 1) {
                acc += self.chol_l[(i, j)] * uj;
            }
            *dst = acc;
        }
    }
}

/// Exact CDF of Student-`t(df = 3)` in closed elementary form:
/// `F(x) = 0.5 + (1/pi) * ( (x/sqrt(3)) / (1 + x^2/3) + atan(x/sqrt(3)) )`.
#[inline]
pub(crate) fn student_t3_cdf(x: f64) -> f64 {
    let s = x / 3.0_f64.sqrt();
    0.5 + (s / (1.0 + s * s) + s.atan()) / PI
}

/// Exact survival function `1 - F(x)` of Student-`t(df = 3)` without tail cancellation.
#[inline]
pub(crate) fn student_t3_sf(x: f64) -> f64 {
    if x <= 0.0 {
        return (1.0 - student_t3_cdf(x)).clamp(0.5, 1.0);
    }
    let s = x / 3.0_f64.sqrt();
    if s > 100.0 {
        let inv_s = 1.0 / s;
        let inv_s2 = inv_s * inv_s;
        let inv_s3 = inv_s2 * inv_s;
        let series = (2.0 / 3.0) * inv_s3 - (4.0 / 5.0) * inv_s3 * inv_s2
            + (6.0 / 7.0) * inv_s3 * inv_s2 * inv_s2;
        return (series / PI).clamp(0.0, 0.5);
    }
    (((1.0 / s).atan() - s / (1.0 + s * s)) / PI).clamp(0.0, 0.5)
}

/// Exact log-PDF of Student-`t(df = 3, loc, scale)`.
#[inline]
pub(crate) fn student_t3_log_pdf(x: f64, loc: f64, scale: f64) -> f64 {
    // lgamma(2) - lgamma(1.5) - 0.5 * ln(3*pi) = ln(2 / (pi * sqrt(3)))
    const LOG_C3: f64 = -1.000_888_849_623_509_5;
    let z = (x - loc) / scale;
    LOG_C3 - scale.ln() - 2.0 * (z * z / 3.0).ln_1p()
}

/// Sample `r > 0` from Student-`t(df = 3, loc, scale)` truncated to `(0, +inf)`,
/// returning `(r, log_pdf_truncated(r))` via exact uncapped rejection sampling.
///
/// Because radial mode `loc > 0`, the acceptance probability `P(R > 0) = student_t3_sf(-loc / scale)`
/// is at least `0.5`, and the sampling law equals the returned continuous log-PDF identically
/// with no tail clamping or radius floor.
pub(crate) fn sample_truncated_t3(loc: f64, scale: f64, rng: &mut Substream) -> (f64, f64) {
    debug_assert!(loc > 0.0 && loc.is_finite());
    debug_assert!(scale > 0.0 && scale.is_finite());
    let a = -loc / scale;
    let sf0 = student_t3_sf(a);
    let log_z_pos = sf0.ln();
    loop {
        let z = rng.normal_f64();
        let chi2 = sample_chi2(3.0, rng);
        if chi2 <= 0.0 || !chi2.is_finite() {
            continue;
        }
        let t = z / (chi2 / 3.0).sqrt();
        let r = loc + scale * t;
        if r > 0.0 && r.is_finite() {
            let log_pdf = student_t3_log_pdf(r, loc, scale) - log_z_pos;
            return (r, log_pdf);
        }
    }
}

/// Log surface area of the unit sphere `S^{d-1}`: `ln(2) + (d/2)*ln(pi) - lgamma(d/2)`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn log_sphere_area(dim: usize) -> f64 {
    let half_d = 0.5 * (dim as f64);
    2.0_f64.ln() + half_d * PI.ln() - lgamma_pos(half_d)
}

/// Collapse a 4th-order directional Taylor jet `c[0..5]` (factorial convention:
/// `g(r) = c0 + c1*r + c2*r^2 + c3*r^3 + c4*r^4`) into a radial Student-`t(3)` mode and scale
/// for the polar integrand `r^{d-1} exp(g(r))`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn collapse_radial_jet(
    jet: Jet4,
    dim: usize,
    min_scale: f64,
    max_scale: f64,
) -> (f64, f64) {
    let dm1 = (dim.saturating_sub(1)) as f64;
    let c1 = jet[1];
    let c2 = jet[2];
    let c3 = jet[3];
    // Clamp positive quartic term so the collapsed radial surrogate stays proper.
    let c4 = jet[4].min(0.0);

    // Quadratic radial mode r* solving (d-1)/r + c1 + 2*c2*r = 0.
    let mut r = if c2 < -1e-6 {
        let neg_2c2 = -2.0 * c2;
        let disc = (c1 * c1 + 4.0 * neg_2c2 * dm1).max(0.0);
        ((c1 + disc.sqrt()) / (2.0 * neg_2c2)).max(0.1)
    } else {
        (dm1.max(1.0)).sqrt()
    };

    // Refine with up to 6 damped Newton steps on h(r) = (d-1)*ln(r) + c1*r + c2*r^2 + c3*r^3 + c4*r^4.
    for _ in 0..6 {
        let h1 = dm1 / r + c1 + 2.0 * c2 * r + 3.0 * c3 * r * r + 4.0 * c4 * r * r * r;
        let h2 = -dm1 / (r * r) + 2.0 * c2 + 6.0 * c3 * r + 12.0 * c4 * r * r;
        if !h1.is_finite() || !h2.is_finite() || h2 >= -1e-6 {
            break;
        }
        let step = (-h1 / h2).clamp(-0.5 * r, r);
        let r_next = (r + step).max(1e-3);
        r = r_next;
        if step.abs() < 1e-6 {
            break;
        }
    }

    let h2 = -dm1 / (r * r) + 2.0 * c2 + 6.0 * c3 * r + 12.0 * c4 * r * r;
    let scale = if h2.is_finite() && h2 < -1e-6 {
        (-1.0 / h2).sqrt().clamp(min_scale, max_scale)
    } else {
        1.0_f64.clamp(min_scale, max_scale)
    };
    (r.clamp(0.05, 50.0), scale)
}

/// 5-point central finite-difference 4th-order directional Taylor jet fallback
/// returning factorial coefficients `c[k] = (1/k!) d^k/dt^k f(theta + t*dir)|_{t=0}`.
///
/// When `f0_opt` is `Some(f0)`, reuses the precomputed `f(theta)` value at `t = 0.0`,
/// reducing oracle evaluations from 5 to 4 per ray (100% bit-identical).
pub(crate) fn fd_jet4_affine_with_f0<E: DensityEvaluator>(
    eval: &mut E,
    theta: &[f64],
    dir: &[f64],
    h: f64,
    f0_opt: Option<f64>,
    scratch: &mut [f64],
) -> Result<EvalOutcome<Jet4>, OracleError> {
    let mut vals = [0.0_f64; 5];
    let offsets = [-2.0 * h, -h, 0.0, h, 2.0 * h];
    for (idx, &t) in offsets.iter().enumerate() {
        if idx == 2
            && let Some(f0) = f0_opt
        {
            vals[2] = f0;
            continue;
        }
        for i in 0..theta.len() {
            scratch[i] = theta[i] + t * dir[i];
        }
        match eval.log_density(scratch)? {
            EvalOutcome::Finite(v) if v.is_finite() => vals[idx] = v,
            EvalOutcome::OutsideSupport | EvalOutcome::Finite(_) => {
                return Ok(EvalOutcome::OutsideSupport);
            }
        }
    }
    let fm2 = vals[0];
    let fm1 = vals[1];
    let f0 = vals[2];
    let fp1 = vals[3];
    let fp2 = vals[4];

    // Standard 5-point central stencils:
    let d1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
    let d2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * h * h);
    let d3 = (-fm2 + 2.0 * fm1 - 2.0 * fp1 + fp2) / (2.0 * h * h * h);
    let d4 = (fm2 - 4.0 * fm1 + 6.0 * f0 - 4.0 * fp1 + fp2) / (h * h * h * h);

    // Convert raw derivatives to factorial Taylor coefficients c[k] = d^k / k!.
    Ok(EvalOutcome::Finite([f0, d1, d2 * 0.5, d3 / 6.0, d4 / 24.0]))
}

/// 5-point central finite-difference 4th-order directional Taylor jet fallback
/// returning factorial coefficients `c[k] = (1/k!) d^k/dt^k f(theta + t*dir)|_{t=0}`.
#[allow(dead_code)]
pub(crate) fn fd_jet4_affine<E: DensityEvaluator>(
    eval: &mut E,
    theta: &[f64],
    dir: &[f64],
    h: f64,
    scratch: &mut [f64],
) -> Result<EvalOutcome<Jet4>, OracleError> {
    fd_jet4_affine_with_f0(eval, theta, dir, h, None, scratch)
}

/// Estimate local negative Hessian precision at `center` via central finite differences
/// and factorize its inverse covariance with `faer` Cholesky.
fn estimate_chart_chol<E: DensityEvaluator>(
    eval: &mut E,
    center: &[f64],
    h: f64,
) -> Result<(Mat<f64>, f64), OracleError> {
    let d = center.len();
    let f0 = match eval.log_density(center)? {
        EvalOutcome::Finite(v) if v.is_finite() => v,
        _ => {
            let eye = Mat::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.0 });
            return Ok((eye, 0.0));
        }
    };

    let mut prec = Mat::zeros(d, d);
    let mut pt = center.to_vec();
    // Diagonal second derivatives.
    for i in 0..d {
        pt[i] = center[i] + h;
        let fp = eval.log_density(&pt)?;
        pt[i] = center[i] - h;
        let fm = eval.log_density(&pt)?;
        pt[i] = center[i];
        let diag = match (fp, fm) {
            (EvalOutcome::Finite(vp), EvalOutcome::Finite(vm)) => {
                let d2 = (vp - 2.0 * f0 + vm) / (h * h);
                (-d2).clamp(1e-2, 1e4)
            }
            _ => 1.0,
        };
        prec[(i, i)] = diag;
    }

    // Off-diagonal second derivatives for small/moderate dimensions.
    if d <= 16 {
        for i in 0..d {
            for j in (i + 1)..d {
                pt[i] = center[i] + h;
                pt[j] = center[j] + h;
                let fpp = eval.log_density(&pt)?;
                pt[j] = center[j] - h;
                let fpm = eval.log_density(&pt)?;
                pt[i] = center[i] - h;
                let fmm = eval.log_density(&pt)?;
                pt[j] = center[j] + h;
                let fmp = eval.log_density(&pt)?;
                pt[i] = center[i];
                pt[j] = center[j];
                if let (
                    EvalOutcome::Finite(vpp),
                    EvalOutcome::Finite(vpm),
                    EvalOutcome::Finite(vmp),
                    EvalOutcome::Finite(vmm),
                ) = (fpp, fpm, fmp, fmm)
                {
                    let neg_hij = -(vpp - vpm - vmp + vmm) / (4.0 * h * h);
                    if neg_hij.is_finite() {
                        prec[(i, j)] = neg_hij;
                        prec[(j, i)] = neg_hij;
                    }
                }
            }
        }
    }

    // Fast diagonal inverse Cholesky when d > 16 (precision matrix is purely diagonal).
    if d > 16 {
        let mut l_cov = Mat::zeros(d, d);
        let mut log_det_l = 0.0;
        for i in 0..d {
            let s = prec[(i, i)].sqrt().recip();
            l_cov[(i, i)] = s;
            log_det_l += s.ln();
        }
        if log_det_l.is_finite() {
            return Ok((l_cov, log_det_l));
        }
    } else if let Some((l_prec, _)) = stabilized_cholesky(&prec)
        && let Some((_cov, l_cov)) = invert_precision_chol(&l_prec)
    {
        let mut log_det_l = 0.0;
        for i in 0..d {
            log_det_l += l_cov[(i, i)].ln();
        }
        if log_det_l.is_finite() {
            return Ok((l_cov, log_det_l));
        }
    }

    let eye = Mat::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.0 });
    Ok((eye, 0.0))
}

/// Compile a single [`AffineChartSpec`] into a [`CompiledChart`].
fn compile_single_chart<E: DensityEvaluator>(
    eval: &mut E,
    dim: usize,
    spec: &AffineChartSpec,
    sum_w: f64,
    fd_step: f64,
) -> Result<CompiledChart, OracleError> {
    if spec.center.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: spec.center.len(),
        });
    }
    let f0_at_center = match eval.log_density(&spec.center)? {
        EvalOutcome::Finite(v) if v.is_finite() => Some(v),
        _ => None,
    };
    let (chol_l, log_det_l) = if let Some(ref scales) = spec.diag_scale {
        if scales.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: scales.len(),
            });
        }
        let l = Mat::from_fn(
            dim,
            dim,
            |i, j| if i == j { scales[i].max(1e-4) } else { 0.0 },
        );
        let ld: f64 = scales.iter().map(|s| s.max(1e-4).ln()).sum();
        (l, ld)
    } else {
        estimate_chart_chol(eval, &spec.center, fd_step)?
    };
    let inv_diag: Vec<f64> = (0..dim).map(|i| chol_l[(i, i)].recip()).collect();
    let weight = spec.weight.max(1e-12) / sum_w;
    let log_weight = weight.ln();
    Ok(CompiledChart {
        center: spec.center.clone(),
        chol_l,
        inv_diag,
        log_det_l,
        weight,
        log_weight,
        f0_at_center,
    })
}

/// Resolve chart specs (defaulting to a single chart at the origin if empty).
fn resolve_chart_specs(dim: usize, config: &JetSheafConfig) -> Vec<AffineChartSpec> {
    if config.charts.is_empty() {
        vec![AffineChartSpec {
            center: vec![0.0; dim],
            diag_scale: None,
            weight: 1.0,
        }]
    } else {
        config.charts.clone()
    }
}

/// Compile user-supplied (or default origin) charts into Mahalanobis charts with `faer` Cholesky.
fn compile_charts<E: DensityEvaluator>(
    eval: &mut E,
    dim: usize,
    config: &JetSheafConfig,
) -> Result<Vec<CompiledChart>, OracleError> {
    let specs = resolve_chart_specs(dim, config);
    let sum_w: f64 = specs.iter().map(|s| s.weight.max(1e-12)).sum();
    let mut compiled = Vec::with_capacity(specs.len());
    for spec in &specs {
        compiled.push(compile_single_chart(
            eval,
            dim,
            spec,
            sum_w,
            config.fd_step,
        )?);
    }
    Ok(compiled)
}

/// Compile charts in parallel across `SyncOracle` workers (with deterministic sequential fallback).
fn compile_charts_parallel<O: SyncOracle>(
    oracle: &O,
    dim: usize,
    config: &JetSheafConfig,
) -> Result<Vec<CompiledChart>, OracleError> {
    let specs = resolve_chart_specs(dim, config);
    let sum_w: f64 = specs.iter().map(|s| s.weight.max(1e-12)).sum();

    #[cfg(feature = "parallel")]
    {
        specs
            .par_iter()
            .map_init(
                || oracle.spawn_worker_evaluator(),
                |eval_res, spec| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    compile_single_chart(eval, dim, spec, sum_w, config.fd_step)
                },
            )
            .collect()
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut compiled = Vec::with_capacity(specs.len());
        for spec in &specs {
            compiled.push(compile_single_chart(
                &mut eval,
                dim,
                spec,
                sum_w,
                config.fd_step,
            )?);
        }
        Ok(compiled)
    }
}

/// Reusable per-worker scratch buffers for Paper 01 ray evaluations.
struct JetSheafScratch {
    u: Vec<f64>,
    ray_dir: Vec<f64>,
    y: Vec<f64>,
    maha_z: Vec<f64>,
    pou_logits: Vec<f64>,
}

impl JetSheafScratch {
    fn new(dim: usize, n_charts: usize) -> Self {
        Self {
            u: vec![0.0; dim],
            ray_dir: vec![0.0; dim],
            y: vec![0.0; dim],
            maha_z: vec![0.0; dim],
            pou_logits: vec![0.0; n_charts],
        }
    }
}

/// Evaluate a single Paper 01 Jet-Sheaf particle `particle_idx` into `slot` and return its log-weight.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn eval_jet_sheaf_particle<E, F>(
    eval: &mut E,
    dim: usize,
    phase_key: [u32; 2],
    particle_idx: usize,
    charts: &[CompiledChart],
    log_area: f64,
    config: &JetSheafConfig,
    eval_jet: &mut F,
    scratch: &mut JetSheafScratch,
    slot: &mut [f64],
) -> Result<f64, OracleError>
where
    E: DensityEvaluator,
    F: FnMut(&mut E, &[f64], &[f64], Option<f64>) -> Result<EvalOutcome<Jet4>, OracleError>,
{
    let n_charts = charts.len();
    let mut rng = Substream::from_phase_key(phase_key, 0, particle_idx as u64);

    // 1. Sample chart index c ~ Categorical(w_c).
    let c_idx = if n_charts == 1 {
        0
    } else {
        let u_cat = rng.uniform_f64();
        let mut acc = 0.0;
        let mut chosen = n_charts - 1;
        for (idx, ch) in charts.iter().enumerate() {
            acc += ch.weight;
            if u_cat <= acc {
                chosen = idx;
                break;
            }
        }
        chosen
    };
    let chart = &charts[c_idx];

    // 2. Sample unit direction u on S^{d-1} and map to chart ray v = L_c * u.
    let mut norm_sq = 0.0;
    for ui in &mut scratch.u {
        let z = rng.normal_f64();
        *ui = z;
        norm_sq += z * z;
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
    for ui in &mut scratch.u {
        *ui *= inv_norm;
    }
    chart.map_direction(&scratch.u, &mut scratch.ray_dir);

    // 3. Evaluate 4th-order directional Taylor jet along ray_dir from chart.center.
    let (r_loc, r_scale) =
        match eval_jet(eval, &chart.center, &scratch.ray_dir, chart.f0_at_center)? {
            EvalOutcome::Finite(jet) => {
                collapse_radial_jet(jet, dim, config.min_radial_scale, config.max_radial_scale)
            }
            EvalOutcome::OutsideSupport => (
                ((dim.saturating_sub(1)) as f64).max(1.0).sqrt(),
                1.0_f64.clamp(config.min_radial_scale, config.max_radial_scale),
            ),
        };

    // 4. Sample radial distance r > 0 from truncated Student-t(3, r_loc, r_scale).
    let (r, log_q_r) = sample_truncated_t3(r_loc, r_scale, &mut rng);

    // 5. Construct theta = center + r * L_c * u.
    for j in 0..dim {
        scratch.y[j] = r * scratch.u[j];
    }
    chart.map_from_whitened(&scratch.y, slot);

    // Exact chart proposal log-density:
    // log q_c(theta) = log q_r(r | u) - log A_{d-1} - (d - 1)*ln(r) - log|det L_c|.
    let log_q_c = log_q_r - log_area - ((dim.saturating_sub(1)) as f64) * r.ln() - chart.log_det_l;

    // Partition-of-Unity log-weight log(psi_c(theta)) - log(w_c).
    let log_pou_ratio = if n_charts == 1 {
        0.0
    } else {
        for (k, ch) in charts.iter().enumerate() {
            scratch.pou_logits[k] =
                ch.log_weight - 0.5 * ch.mahalanobis_sq(slot, &mut scratch.maha_z);
        }
        let lse_pou = log_sum_exp(&scratch.pou_logits);
        (scratch.pou_logits[c_idx] - lse_pou) - chart.log_weight
    };

    match eval.log_density(slot) {
        Ok(EvalOutcome::Finite(log_p)) if log_p.is_finite() => Ok(log_pou_ratio + log_p - log_q_c),
        Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
        | Err(OracleError::DomainError { .. }) => Ok(f64::NEG_INFINITY),
        Err(fatal) => Err(fatal),
    }
}

/// Assemble the final Paper 01 [`InferenceResult`] from evaluated particles and log-weights.
#[allow(clippy::cast_precision_loss)]
fn assemble_jet_sheaf_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    n_charts: usize,
    derivative_source: DerivativeSource,
    particles: Vec<f64>,
    log_weights: Vec<f64>,
) -> Result<InferenceResult, OracleError> {
    let dim = desc.dim;
    let n_particles = log_weights.len();
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Sentinel(-0.5));
    let report_evidence = can_report_evidence(desc);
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

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: dim,
        particles: Arc::from(particles),
        log_weights: Arc::from(log_weights),
        log_evidence_est,
    };

    let notes = vec![
        "algorithm=Paper01-JetSheafAtlas".to_owned(),
        format!("n_charts={n_charts}"),
        format!("derivative_source={derivative_source:?}"),
        format!("evidence_reported={report_evidence}"),
    ];
    let provenance = make_provenance("Jet-Sheaf Atlas", desc, &device, plan, notes);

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

fn validate_jet_sheaf_config(config: &JetSheafConfig) -> Result<(), OracleError> {
    if !config.min_radial_scale.is_finite()
        || !config.max_radial_scale.is_finite()
        || config.min_radial_scale <= 0.0
        || config.min_radial_scale > config.max_radial_scale
    {
        return Err(OracleError::DomainError {
            message: format!(
                "JetSheafConfig radial scale bounds must be finite, positive, and ordered (got [{}, {}])",
                config.min_radial_scale, config.max_radial_scale
            ),
        });
    }
    Ok(())
}

/// Core Paper 01 Jet-Sheaf execution parameterized by a jet provider closure.
fn execute_jet_sheaf_core<O, E, F>(
    run: &PreparedRun<'_, O, InferencePlan>,
    config: &JetSheafConfig,
    eval: &mut E,
    derivative_source: DerivativeSource,
    mut eval_jet: F,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    E: DensityEvaluator,
    F: FnMut(&mut E, &[f64], &[f64], Option<f64>) -> Result<EvalOutcome<Jet4>, OracleError>,
{
    validate_jet_sheaf_config(config)?;
    let desc = run.oracle().descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_particles = plan.n_draws;

    let charts = compile_charts(eval, dim, config)?;
    let n_charts = charts.len();
    let log_area = log_sphere_area(dim);
    let phase_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);

    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);
    let mut scratch = JetSheafScratch::new(dim, n_charts);

    for i in 0..n_particles {
        let slot = &mut particles[i * dim..(i + 1) * dim];
        let log_w = eval_jet_sheaf_particle(
            eval,
            dim,
            phase_key,
            i,
            &charts,
            log_area,
            config,
            &mut eval_jet,
            &mut scratch,
            slot,
        )?;
        log_weights.push(log_w);
    }

    assemble_jet_sheaf_result(
        &desc,
        *run.device(),
        plan,
        n_charts,
        derivative_source,
        particles,
        log_weights,
    )
}

/// Parallel core Paper 01 Jet-Sheaf execution over a validated [`PreparedParallelRun`].
fn execute_jet_sheaf_parallel_core<O, F>(
    run: &PreparedParallelRun<'_, O, InferencePlan>,
    config: &JetSheafConfig,
    derivative_source: DerivativeSource,
    eval_jet: F,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    F: Fn(
            &mut O::WorkerEvaluator,
            &[f64],
            &[f64],
            Option<f64>,
            &mut [f64],
        ) -> Result<EvalOutcome<Jet4>, OracleError>
        + Sync,
{
    validate_jet_sheaf_config(config)?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "Paper 01 Jet-Sheaf Atlas requires dim >= 1".to_owned(),
        });
    }
    let n_particles = plan.n_draws;
    let phase_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);

    let charts = compile_charts_parallel(oracle, dim, config)?;
    let n_charts = charts.len();
    let log_area = log_sphere_area(dim);

    #[cfg(feature = "parallel")]
    let (particles, log_weights) = {
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = vec![0.0; n_particles];
        particles
            .par_chunks_mut(dim)
            .zip(log_weights.par_iter_mut())
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        oracle.spawn_worker_evaluator(),
                        JetSheafScratch::new(dim, n_charts),
                        vec![0.0; dim],
                    )
                },
                |(eval_res, scratch, fd_scratch), (i, (slot, lw_out))| -> Result<(), OracleError> {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut jet_fn =
                        |ev: &mut O::WorkerEvaluator, th: &[f64], dir: &[f64], f0: Option<f64>| {
                            eval_jet(ev, th, dir, f0, fd_scratch)
                        };
                    *lw_out = eval_jet_sheaf_particle(
                        eval,
                        dim,
                        phase_key,
                        i,
                        &charts,
                        log_area,
                        config,
                        &mut jet_fn,
                        scratch,
                        slot,
                    )?;
                    Ok(())
                },
            )?;
        (particles, log_weights)
    };

    #[cfg(not(feature = "parallel"))]
    let (particles, log_weights) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut scratch = JetSheafScratch::new(dim, n_charts);
        let mut fd_scratch = vec![0.0; dim];
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = Vec::with_capacity(n_particles);
        for i in 0..n_particles {
            let slot = &mut particles[i * dim..(i + 1) * dim];
            let mut jet_fn =
                |ev: &mut O::WorkerEvaluator, th: &[f64], dir: &[f64], f0: Option<f64>| {
                    eval_jet(ev, th, dir, f0, &mut fd_scratch)
                };
            let log_w = eval_jet_sheaf_particle(
                &mut eval,
                dim,
                phase_key,
                i,
                &charts,
                log_area,
                config,
                &mut jet_fn,
                &mut scratch,
                slot,
            )?;
            log_weights.push(log_w);
        }
        (particles, log_weights)
    };

    assemble_jet_sheaf_result(
        &desc,
        *run.device(),
        plan,
        n_charts,
        derivative_source,
        particles,
        log_weights,
    )
}

/// Run Paper 01 Jet-Sheaf Atlas using exact `TaylorJet4Evaluator` directional jets.
///
/// Records the Oracle's analytical/AD `DerivativeSource` honestly in `RunProvenance::notes`.
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure or dimension mismatch.
#[allow(clippy::needless_pass_by_value)]
pub fn run_jet_sheaf_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &JetSheafConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: TaylorJet4Evaluator,
{
    let mut eval = run.oracle().acquire_evaluator()?;
    let source = run
        .oracle()
        .descriptor()
        .grad_source
        .unwrap_or(DerivativeSource::ExactAd);
    execute_jet_sheaf_core(&run, config, &mut eval, source, |ev, theta, dir, _f0| {
        let mut jet = [0.0; 5];
        match ev.log_density_jet4_affine(theta, dir, &mut jet)? {
            EvalOutcome::Finite(()) => Ok(EvalOutcome::Finite(jet)),
            EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
        }
    })
}

/// Run Paper 01 Jet-Sheaf Atlas concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) using exact `TaylorJet4Evaluator` directional jets.
///
/// Produces **bit-identical** particles, log-weights, and diagnostics compared to
/// [`run_jet_sheaf_local`].
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure or dimension mismatch.
#[allow(clippy::needless_pass_by_value)]
pub fn run_jet_sheaf_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &JetSheafConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: TaylorJet4Evaluator,
{
    let source = run
        .oracle()
        .descriptor()
        .grad_source
        .unwrap_or(DerivativeSource::ExactAd);
    execute_jet_sheaf_parallel_core(&run, config, source, |ev, theta, dir, _f0, _fd_scratch| {
        let mut jet = [0.0; 5];
        match ev.log_density_jet4_affine(theta, dir, &mut jet)? {
            EvalOutcome::Finite(()) => Ok(EvalOutcome::Finite(jet)),
            EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
        }
    })
}

/// Run Paper 01 Jet-Sheaf Atlas using a 5-point central finite-difference `Jet4` fallback
/// for Oracles that do not implement `TaylorJet4Evaluator`.
///
/// Explicitly stamps `DerivativeSource::FiniteDifference` in `RunProvenance::notes`.
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure or dimension mismatch.
#[allow(clippy::needless_pass_by_value)]
pub fn run_jet_sheaf_fd_fallback<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &JetSheafConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: DensityEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let mut eval = run.oracle().acquire_evaluator()?;
    let h = config.fd_step.max(1e-5);
    let mut scratch = vec![0.0; dim];
    execute_jet_sheaf_core(
        &run,
        config,
        &mut eval,
        DerivativeSource::FiniteDifference,
        |ev, theta, dir, f0| fd_jet4_affine_with_f0(ev, theta, dir, h, f0, &mut scratch),
    )
}

/// Run Paper 01 Jet-Sheaf Atlas concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) using the 5-point central finite-difference `Jet4`
/// fallback.
///
/// Produces **bit-identical** particles, log-weights, and diagnostics compared to
/// [`run_jet_sheaf_fd_fallback`].
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure or dimension mismatch.
#[allow(clippy::needless_pass_by_value)]
pub fn run_jet_sheaf_fd_fallback_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &JetSheafConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: DensityEvaluator,
{
    let h = config.fd_step.max(1e-5);
    execute_jet_sheaf_parallel_core(
        &run,
        config,
        DerivativeSource::FiniteDifference,
        |ev, theta, dir, f0, fd_scratch| fd_jet4_affine_with_f0(ev, theta, dir, h, f0, fd_scratch),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t3_log_pdf_normalizer_is_exact() {
        let exact_log_c3 = (2.0 / (PI * 3.0_f64.sqrt())).ln();
        let got = student_t3_log_pdf(0.0, 0.0, 1.0);
        assert!(
            (got - exact_log_c3).abs() < 1e-15,
            "expected {exact_log_c3}, got {got}"
        );
        assert!((got - (-1.000_888_849_623_509_5)).abs() < 1e-15);
    }
}
