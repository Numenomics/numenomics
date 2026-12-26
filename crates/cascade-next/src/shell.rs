//! Frozen independence proposals from an opaque HMC pilot. Experiment 017.
//! The replay path uses the same fit and streams, without any oracle access.
pub(crate) mod chart;
use super::{Adaptation, Density, Failure, PhaseDomain, Substream, hmc, sample_hmc};
use faer::{Accum, MatMut, MatRef, Par};
use numenomics_core::simd;

const WIDTH: f64 = 0.75;
const DISCARD: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellFit {
    Affine,
    Conditional,
    Cloud,
}

/// All moments are in the original oracle coordinates. Density scores omit
/// additive constants shared across the frozen proposal.
#[derive(Debug)]
pub struct ShellPlan {
    pub mean: Vec<f64>,
    pub covariance: Vec<f64>,
    pub slope: f64,
    pub curvature: f64,
    pub proposals: Vec<Vec<f64>>,
    pub scores: Vec<f64>,
    pub log_uniforms: Vec<f64>,
}

fn number(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("bounded problem size"))
}

fn transform(lower: &[f64], z: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; z.len()];
    simd::lower_tri_matvec(lower, z.len(), z, &mut out);
    out
}

fn reflect(x: &mut [f64], normal: &[f64]) {
    let c = -2.0 * simd::dot(x, normal);
    simd::axpy(x, c, normal);
}

pub(crate) fn transpose_lower(lower: &[f64], d: usize) -> Vec<f64> {
    let mut upper = vec![0.0; d * d];
    for i in 0..d {
        let row = &lower[i * d..=i * d + i];
        for (j, &v) in row.iter().enumerate() {
            upper[j * d + i] = v;
        }
    }
    upper
}

struct Warp {
    normal: Vec<f64>,
    shift: Vec<f64>,
    slope: f64,
}

impl Warp {
    fn fit(rows_flat: &mut [f64], d: usize, conditional: bool) -> Self {
        let n_usize = rows_flat.len() / d;
        let n = number(n_usize);
        let mut axis = vec![0.; d];
        for row in rows_flat.chunks_exact(d) {
            let contrast = simd::norm_sq(row) - number(d) - 2.;
            simd::axpy(&mut axis, contrast, row);
        }
        // Choose the sign that avoids cancellation in the Householder vector.
        let length = simd::norm_sq(&axis).sqrt();
        if length == 0. {
            axis[0] = 1.;
        }
        axis[0] += length.copysign(axis[0]);
        let inv_length = 1.0 / simd::norm_sq(&axis).sqrt();
        for x in &mut axis {
            *x *= inv_length;
        }
        let mut shift = vec![0.; d];
        if !conditional || d == 1 {
            return Self {
                normal: axis,
                shift,
                slope: 0.,
            };
        }
        let mut denom = n / 4.;
        let mut mean = 0.;
        for row in rows_flat.chunks_exact_mut(d) {
            reflect(row, &axis);
            let f = row[0] * row[0] - 1.;
            mean += row[0] / n;
            denom += f * f;
            simd::axpy(&mut shift[1..], f, &row[1..]);
        }
        let divisor = denom.max(simd::norm_sq(&shift).sqrt() / 0.75);
        for c in &mut shift {
            *c /= divisor;
        }
        let mut xy = 0.;
        let mut xx = n / 4.;
        for row in rows_flat.chunks_exact(d) {
            let a = row[0];
            let f = a * a - 1.;
            let ss: f64 = row[1..]
                .iter()
                .zip(&shift[1..])
                .map(|(x, c)| (x - f * c).powi(2))
                .sum();
            xy += (a - mean) * 0.5 * (ss / number(d - 1)).max(1e-12).ln();
            xx += (a - mean).powi(2);
        }
        Self {
            normal: axis,
            shift,
            slope: (xy / xx).clamp(-0.65, 0.65),
        }
    }

    fn forward(&self, z: &mut [f64]) -> f64 {
        let log_scale = self.slope * (z[0] - self.slope);
        let f = z[0] * z[0] - 1.;
        let scale = log_scale.exp();
        for (u, c) in z[1..].iter_mut().zip(&self.shift[1..]) {
            *u = f * c + scale * *u;
        }
        reflect(z, &self.normal);
        number(z.len() - 1) * log_scale
    }
}

fn choose(rng: &mut Substream, size: u32) -> usize {
    let threshold = size.wrapping_neg() % size;
    loop {
        let x = rng.next_u32();
        if x >= threshold {
            return (x % size) as usize;
        }
    }
}

/// Batched cloud log-sum-exp scores using BLAS-3 polarization `||z - c||^2 = ||z||^2 + ||c||^2 - 2 <z, c>`
/// and the formally verified adaptive exp tail cutoff.
fn cloud_scores_batch(z_flat: &[f64], m: usize, c_flat: &[f64], n: usize, d: usize) -> Vec<f64> {
    const BLOCK: usize = 256;
    let inv_2w2 = -0.5 / (WIDTH * WIDTH);
    // For n <= 4096, cutoff = -45.0 so n * exp(-45) < 1.2e-16 < f64::EPSILON.
    // For n > 4096, adaptive log shift keeps the uniform error bound <= 4096 * exp(-45).
    #[allow(clippy::cast_precision_loss)]
    let cutoff = -(45.0 + ((n as f64) / 4096.0).max(1.0).ln());

    let c_norm2: Vec<f64> = c_flat.chunks_exact(d).map(simd::norm_sq).collect();
    let c_mat = MatRef::from_row_major_slice(c_flat, n, d);

    let mut scores = Vec::with_capacity(m);
    let mut g_buf = vec![0.0; n * m.min(BLOCK)];

    for start in (0..m).step_by(BLOCK) {
        let b = (m - start).min(BLOCK);
        let z_block = &z_flat[start * d..(start + b) * d];
        let z_mat = MatRef::from_row_major_slice(z_block, b, d);
        let g_mat = MatMut::from_column_major_slice_mut(&mut g_buf[..n * b], n, b);
        faer::linalg::matmul::matmul(
            g_mat,
            Accum::Replace,
            c_mat,
            z_mat.transpose(),
            1.0,
            Par::Seq,
        );

        for i in 0..b {
            let zn = simd::norm_sq(&z_block[i * d..(i + 1) * d]);
            let col = &mut g_buf[i * n..(i + 1) * n];
            let mut peak = f64::NEG_INFINITY;
            for (g, &cn) in col.iter_mut().zip(&c_norm2) {
                let d2 = (zn + cn - 2.0 * *g).max(0.0);
                let term = inv_2w2 * d2;
                *g = term;
                if term > peak {
                    peak = term;
                }
            }
            let mut sum = 0.0;
            for &term in col.iter() {
                let diff = term - peak;
                if diff > cutoff || diff.is_nan() {
                    sum += diff.exp();
                }
            }
            scores.push(peak + sum.ln());
        }
    }
    scores
}

#[cfg(test)]
fn cloud_score(z: &[f64], centers: &[Vec<f64>]) -> f64 {
    let d = z.len();
    let n = centers.len();
    let mut c_flat = Vec::with_capacity(n * d);
    for c in centers {
        c_flat.extend_from_slice(c);
    }
    cloud_scores_batch(z, 1, &c_flat, n, d)[0]
}

struct Frame {
    mean: Vec<f64>,
    lower: Vec<f64>,
    covariance: Vec<f64>,
    rows_flat: Vec<f64>,
}

impl Frame {
    fn fit(pilot: &[Vec<f64>], cloud: bool) -> Result<Self, Failure> {
        let n_usize = pilot.len();
        let n = number(n_usize);
        let d = pilot[0].len();
        let mut mean = vec![0.; d];
        for x in pilot {
            for (m, v) in mean.iter_mut().zip(x) {
                *m += v / n;
            }
        }
        let mut rows_flat = vec![0.0; n_usize * d];
        for (dst_row, x) in rows_flat.chunks_exact_mut(d).zip(pilot) {
            for ((dst, &v), &m) in dst_row.iter_mut().zip(x).zip(&mean) {
                *dst = v - m;
            }
        }
        let mut covariance = vec![0.0; d * d];
        {
            let x_mat = MatRef::from_row_major_slice(&rows_flat, n_usize, d);
            let cov_mat = MatMut::from_row_major_slice_mut(&mut covariance, d, d);
            faer::linalg::matmul::matmul(
                cov_mat,
                Accum::Replace,
                x_mat.transpose(),
                x_mat,
                1.0 / (n - 1.0),
                Par::Seq,
            );
        }
        let ridge = 1e-8 + 0.001 * (0..d).map(|i| covariance[i * d + i]).sum::<f64>() / number(d);
        let mut lower = covariance.clone();
        for i in 0..d {
            lower[i * d + i] += ridge;
        }
        if cloud {
            for (v, base) in covariance.iter_mut().zip(&lower) {
                *v = WIDTH * WIDTH * base + (1. - WIDTH * WIDTH) * (n - 1.) / n * *v;
            }
        } else {
            covariance.clone_from(&lower);
        }
        simd::cholesky_in_place(&mut lower, d).map_err(|_| Failure::Numerical)?;
        let cloud_scale = (1.0 - WIDTH * WIDTH).sqrt();
        for row in rows_flat.chunks_exact_mut(d) {
            simd::solve_lower_in_place(&lower, d, row);
            if cloud {
                for x in row {
                    *x *= cloud_scale;
                }
            }
        }
        Ok(Self {
            mean,
            lower,
            covariance,
            rows_flat,
        })
    }
}

/// Recreate the proposal stream from the original pilot without scoring a target.
///
/// # Errors
/// Returns an error on unsupported sizes, invalid pilot data or numerical failure.
pub fn shell_plan(pilot: &[Vec<f64>], seed: u64, fit: ShellFit) -> Result<ShellPlan, Failure> {
    let d = pilot.first().map_or(0, Vec::len);
    let n = pilot.len();
    if !(1..=128).contains(&d)
        || !(2..=4096).contains(&n)
        || pilot.iter().any(|x| x.len() != d || !simd::all_finite(x))
    {
        return Err(Failure::InvalidSize);
    }
    let cloud = fit == ShellFit::Cloud;
    let Frame {
        mean,
        lower,
        mut covariance,
        mut rows_flat,
    } = Frame::fit(pilot, cloud)?;
    let warp = if cloud {
        None
    } else {
        Some(Warp::fit(&mut rows_flat, d, fit == ShellFit::Conditional))
    };
    let (slope, curvature) = if let Some(w) = &warp {
        let mut c = w.shift.clone();
        reflect(&mut c, &w.normal);
        let delta = transform(&lower, &c);
        for i in 0..d {
            for j in 0..d {
                covariance[i * d + j] += 2. * delta[i] * delta[j];
            }
        }
        (w.slope, simd::norm_sq(&w.shift).sqrt())
    } else {
        (0., 0.)
    };
    let mut noise = Substream::new(seed, PhaseDomain::Production, 17, 0);
    let mut select = Substream::new(seed, PhaseDomain::Production, 17, 1);
    let mut accept = Substream::new(seed, PhaseDomain::Production, 17, 2);
    let total = n + DISCARD + 1;
    let mut proposals = Vec::with_capacity(total);
    let mut log_uniforms = Vec::with_capacity(total);

    let scores = if let Some(w) = &warp {
        let mut scores = Vec::with_capacity(total);
        let mut z = vec![0.0; d];
        for _ in 0..total {
            for v in &mut z {
                *v = noise.normal_f64();
            }
            let score = -0.5 * simd::norm_sq(&z) - w.forward(&mut z);
            let mut x = transform(&lower, &z);
            for (v, m) in x.iter_mut().zip(&mean) {
                *v += m;
            }
            if !score.is_finite() || !simd::all_finite(&x) {
                return Err(Failure::Numerical);
            }
            proposals.push(x);
            scores.push(score);
            log_uniforms.push(accept.uniform_f64().ln());
        }
        scores
    } else {
        let n_u32 = u32::try_from(n).map_err(|_| Failure::InvalidSize)?;
        let mut z_flat = vec![0.0; total * d];
        for row in z_flat.chunks_exact_mut(d) {
            for v in row.iter_mut() {
                *v = noise.normal_f64();
            }
            let idx = choose(&mut select, n_u32);
            let center = &rows_flat[idx * d..(idx + 1) * d];
            for (v, &c) in row.iter_mut().zip(center) {
                *v = c + WIDTH * *v;
            }
            log_uniforms.push(accept.uniform_f64().ln());
        }
        let scores = cloud_scores_batch(&z_flat, total, &rows_flat, n, d);
        for (z_row, &score) in z_flat.chunks_exact(d).zip(&scores) {
            let mut x = transform(&lower, z_row);
            for (v, m) in x.iter_mut().zip(&mean) {
                *v += m;
            }
            if !score.is_finite() || !simd::all_finite(&x) {
                return Err(Failure::Numerical);
            }
            proposals.push(x);
        }
        scores
    };
    if !simd::all_finite(&covariance) {
        return Err(Failure::Numerical);
    }
    Ok(ShellPlan {
        mean,
        covariance,
        slope,
        curvature,
        proposals,
        scores,
        log_uniforms,
    })
}

fn correct(plan: &ShellPlan, values: &[f64]) -> Result<Vec<Vec<f64>>, Failure> {
    if values.len() != plan.proposals.len() || !values[0].is_finite() {
        return Err(Failure::InvalidOrigin);
    }
    let mut current = 0;
    let mut ratio = values[0] - plan.scores[0];
    if !ratio.is_finite() {
        return Err(Failure::Numerical);
    }
    let mut draws = Vec::new();
    for (i, &value) in values.iter().enumerate().skip(1) {
        let next = value - plan.scores[i];
        if value != f64::NEG_INFINITY && !next.is_finite() {
            return Err(Failure::Numerical);
        }
        if plan.log_uniforms[i] < next - ratio {
            current = i;
            ratio = next;
        }
        if i > DISCARD {
            draws.push(plan.proposals[current].clone());
        }
    }
    Ok(draws)
}

/// Charge the complete pooled HMC pilot and each proposal, including burn-in.
///
/// # Errors
/// Returns an error on a failed pilot, invalid proposal, oracle failure or budget overrun.
pub fn sample_shell(
    target: &impl Density,
    dim: usize,
    count: usize,
    budget: usize,
    seed: u64,
    fit: ShellFit,
) -> Result<Vec<Vec<f64>>, Failure> {
    if !(8..=4096).contains(&count) {
        return Err(Failure::InvalidSize);
    }
    if budget < hmc::cost(8, count) + count + DISCARD + 1 {
        return Err(Failure::Budget);
    }
    let pilot = sample_hmc(target, dim, count, budget, seed, Adaptation::Pooled)?;
    let plan = shell_plan(&pilot.draws, seed, fit)?;
    let mut values = Vec::new();
    for chunk in plan.proposals.chunks(128) {
        let batch = target.log_densities(chunk);
        if batch.len() != chunk.len() {
            return Err(Failure::Numerical);
        }
        values.extend(batch);
    }
    correct(&plan, &values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_inverse_and_log_volume() {
        let warp = Warp {
            normal: vec![0.6, 0.8, 0.],
            shift: vec![0., 0.4, -0.25],
            slope: 0.31,
        };
        let noise = [-0.77, 1.3, -1.06];
        let mut mapped = noise;
        let volume = warp.forward(&mut mapped);
        reflect(&mut mapped, &warp.normal);
        for j in 1..3 {
            let v = (mapped[j] - (mapped[0] * mapped[0] - 1.) * warp.shift[j])
                * (-warp.slope * (mapped[0] - warp.slope)).exp();
            assert!((v - noise[j]).abs() < 1e-12);
        }
        let mut jac = [[0.; 3]; 3];
        for i in 0..3 {
            let (mut a, mut b) = (noise, noise);
            a[i] += 1e-5;
            b[i] -= 1e-5;
            warp.forward(&mut a);
            warp.forward(&mut b);
            for j in 0..3 {
                jac[i][j] = (a[j] - b[j]) / 2e-5;
            }
        }
        let [a, b, c] = jac;
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        assert!((det.abs().ln() - volume).abs() < 1e-8);
    }

    #[test]
    fn symmetric_width_interaction_can_hide_the_axis() {
        let mut rows = vec![3., 1., -3., -1., 0.5, -2., -0.5, 2.];
        let w = Warp::fit(&mut rows, 2, true);
        assert!(
            w.normal[1].abs() < 1e-12 && w.slope.abs() < 1e-12 && simd::norm_sq(&w.shift) < 1e-12
        );
    }

    #[test]
    fn mixture_uses_all_centers_and_population_covariance() {
        let centers = [vec![-1.], vec![1.]];
        let plan = shell_plan(&centers, 7, ShellFit::Cloud).unwrap();
        let var = 1. - WIDTH * WIDTH + WIDTH * WIDTH * (2.002 + 1e-8);
        assert!((plan.covariance[0] - var).abs() < 1e-12);
        let expected = (1. + (-2. / (WIDTH * WIDTH)).exp()).ln();
        assert!((cloud_score(&[1.], &centers) - expected).abs() < 1e-12);
    }

    #[test]
    fn moment_formula_includes_curvature_and_scale() {
        // Integrate over the scalar driver. Use a symmetric two-point
        // rule for each transverse noise (only its first two moments enter).
        let w = Warp {
            normal: vec![1., 0.],
            shift: vec![0., 0.32],
            slope: -0.45,
        };
        let (mut mean, mut second) = (0., 0.);
        for i in -1200..=1200 {
            let a = f64::from(i) / 100.;
            let weight = (-0.5 * a * a).exp() / (200. * std::f64::consts::TAU.sqrt());
            for e in [-1., 1.] {
                let mut z = [a, e];
                w.forward(&mut z);
                mean += weight * z[1];
                second += weight * z[1].powi(2);
            }
        }
        assert!(mean.abs() < 1e-11 && (second - 1. - 2. * 0.32_f64.powi(2)).abs() < 1e-11);
    }

    #[test]
    fn rejection_retains_incumbent() {
        let pilot = vec![vec![1., 0.], vec![-1., 0.], vec![0., 0.5]];
        for arm in [ShellFit::Affine, ShellFit::Conditional, ShellFit::Cloud] {
            let p = shell_plan(&pilot, 17, arm).unwrap();
            let mut values = p.scores.clone();
            let start = DISCARD + 1;
            values[start] = f64::NEG_INFINITY;
            let x = correct(&p, &values).unwrap();
            assert_eq!(x[0], p.proposals[DISCARD]);
            assert_eq!(x[1..], p.proposals[start + 1..]);
            values[start] = f64::NAN;
            assert_eq!(correct(&p, &values), Err(Failure::Numerical));
        }
    }

    #[test]
    fn win27_cloud_scores_batch_adversarial_and_large_n() {
        let naive_score = |z: &[f64], c_flat: &[f64], d: usize| -> f64 {
            let terms: Vec<f64> = c_flat
                .chunks_exact(d)
                .map(|c| {
                    let r: f64 = z.iter().zip(c).map(|(x, m)| (x - m).powi(2)).sum();
                    -0.5 * r / (WIDTH * WIDTH)
                })
                .collect();
            let peak = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            peak + terms.iter().map(|v| (v - peak).exp()).sum::<f64>().ln()
        };

        // 1. Extreme outliers (diff < -100) + identical points (d2 == 0) across d = 1, 2, 64.
        for &d in &[1_usize, 2, 64] {
            let mut rng = Substream::new(27, PhaseDomain::Pilot, 12, d as u64);
            let mut c_flat = Vec::new();
            // Two identical centers at origin, plus extreme outliers at +/- 50.
            c_flat.extend(std::iter::repeat_n(0.0, d));
            c_flat.extend(std::iter::repeat_n(0.0, d));
            c_flat.extend(std::iter::repeat_n(50.0, d));
            c_flat.extend(std::iter::repeat_n(-50.0, d));
            for _ in 0..16 {
                for _ in 0..d {
                    c_flat.push(rng.normal_f64());
                }
            }
            let n = c_flat.len() / d;
            // Probes: exact duplicate of origin, exact duplicate of +50 outlier (all other terms < -100!),
            // extreme far point at +200, and random points.
            let mut z_flat = Vec::new();
            z_flat.extend(std::iter::repeat_n(0.0, d));
            z_flat.extend(std::iter::repeat_n(50.0, d));
            z_flat.extend(std::iter::repeat_n(200.0, d));
            for _ in 0..8 {
                for _ in 0..d {
                    z_flat.push(rng.normal_f64());
                }
            }
            let m = z_flat.len() / d;
            let got = cloud_scores_batch(&z_flat, m, &c_flat, n, d);
            for (i, &s) in got.iter().enumerate() {
                let expected = naive_score(&z_flat[i * d..(i + 1) * d], &c_flat, d);
                assert!(s.is_finite(), "non-finite score at d={d} i={i}");
                assert!(
                    (s - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                    "cloud mismatch at d={d} i={i}: got={s}, expected={expected}"
                );
            }
        }

        // 2. Large n = 5000 (> 4096) exercising the adaptive cutoff shift.
        let n = 5000_usize;
        let d = 4_usize;
        let mut rng = Substream::new(27, PhaseDomain::Pilot, 13, 5000);
        let c_flat: Vec<f64> = (0..n * d).map(|_| rng.normal_f64()).collect();
        let m = 8_usize;
        let z_flat: Vec<f64> = (0..m * d).map(|_| rng.normal_f64()).collect();
        let got = cloud_scores_batch(&z_flat, m, &c_flat, n, d);
        for (i, &s) in got.iter().enumerate() {
            let expected = naive_score(&z_flat[i * d..(i + 1) * d], &c_flat, d);
            assert!(
                (s - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                "large-n mismatch at i={i}: got={s}, expected={expected}"
            );
        }
    }
}
