//! Frozen independence proposals from an opaque HMC pilot. Experiment 017.
//! The replay path uses the same fit and streams, without any oracle access.
pub(crate) mod chart;
use super::{Adaptation, Density, Failure, PhaseDomain, Substream, hmc, norm2, sample_hmc};
use numenomics_ir::linalg::{cholesky_f64, solve_lower};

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

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn transform(lower: &[f64], z: &[f64]) -> Vec<f64> {
    lower
        .chunks_exact(z.len())
        .enumerate()
        .map(|(i, row)| dot(&row[..=i], z))
        .collect()
}

fn reflect(x: &mut [f64], normal: &[f64]) {
    let c = 2. * dot(x, normal);
    for (v, n) in x.iter_mut().zip(normal) {
        *v -= c * n;
    }
}

struct Warp {
    normal: Vec<f64>,
    shift: Vec<f64>,
    slope: f64,
}

impl Warp {
    fn fit(rows: &mut [Vec<f64>], conditional: bool) -> Self {
        let d = rows[0].len();
        let n = number(rows.len());
        let mut axis = vec![0.; d];
        for row in rows.iter() {
            let contrast = norm2(row) - number(d) - 2.;
            for (v, z) in axis.iter_mut().zip(row) {
                *v += contrast * z;
            }
        }
        // Choose the sign that avoids cancellation in the Householder vector.
        let length = norm2(&axis).sqrt();
        if length == 0. {
            axis[0] = 1.;
        }
        axis[0] += length.copysign(axis[0]);
        let length = norm2(&axis).sqrt();
        for x in &mut axis {
            *x /= length;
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
        for row in rows.iter_mut() {
            reflect(row, &axis);
            let f = row[0] * row[0] - 1.;
            mean += row[0] / n;
            denom += f * f;
            for (c, x) in shift[1..].iter_mut().zip(&row[1..]) {
                *c += f * x;
            }
        }
        let divisor = denom.max(norm2(&shift).sqrt() / 0.75);
        for c in &mut shift {
            *c /= divisor;
        }
        let mut xy = 0.;
        let mut xx = n / 4.;
        for row in rows.iter() {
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

fn cloud_score(z: &[f64], centers: &[Vec<f64>]) -> f64 {
    let terms = centers
        .iter()
        .map(|c| {
            let r: f64 = z.iter().zip(c).map(|(x, m)| (x - m).powi(2)).sum();
            -0.5 * r / (WIDTH * WIDTH)
        })
        .collect::<Vec<_>>();
    let peak = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    peak + terms.iter().map(|v| (v - peak).exp()).sum::<f64>().ln()
}

struct Frame {
    mean: Vec<f64>,
    lower: Vec<f64>,
    covariance: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

impl Frame {
    fn fit(pilot: &[Vec<f64>], cloud: bool) -> Result<Self, Failure> {
        let n = number(pilot.len());
        let d = pilot[0].len();
        let mut mean = vec![0.; d];
        for x in pilot {
            for (m, v) in mean.iter_mut().zip(x) {
                *m += v / n;
            }
        }
        let mut rows: Vec<Vec<f64>> = pilot
            .iter()
            .map(|x| x.iter().zip(&mean).map(|(v, m)| v - m).collect())
            .collect();
        let mut covariance = vec![0.; d * d];
        for x in &rows {
            for i in 0..d {
                for j in 0..d {
                    covariance[i * d + j] += x[i] * x[j] / (n - 1.);
                }
            }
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
        cholesky_f64(&mut lower, d).map_err(|_| Failure::Numerical)?;
        for row in &mut rows {
            solve_lower(&lower, d, row);
            if cloud {
                for x in row {
                    *x *= (1. - WIDTH * WIDTH).sqrt();
                }
            }
        }
        Ok(Self {
            mean,
            lower,
            covariance,
            rows,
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
        || pilot
            .iter()
            .any(|x| x.len() != d || !x.iter().all(|v| v.is_finite()))
    {
        return Err(Failure::InvalidSize);
    }
    let cloud = fit == ShellFit::Cloud;
    let Frame {
        mean,
        lower,
        mut covariance,
        mut rows,
    } = Frame::fit(pilot, cloud)?;
    let warp = if cloud {
        None
    } else {
        Some(Warp::fit(&mut rows, fit == ShellFit::Conditional))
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
        (w.slope, norm2(&w.shift).sqrt())
    } else {
        (0., 0.)
    };
    let mut noise = Substream::new(seed, PhaseDomain::Production, 17, 0);
    let mut select = Substream::new(seed, PhaseDomain::Production, 17, 1);
    let mut accept = Substream::new(seed, PhaseDomain::Production, 17, 2);
    let mut proposals = Vec::new();
    let mut scores = Vec::new();
    let mut log_uniforms = Vec::new();
    for _ in 0..=(n + DISCARD) {
        let mut z: Vec<f64> = (0..d).map(|_| noise.normal_f64()).collect();
        let score = if let Some(w) = &warp {
            -0.5 * norm2(&z) - w.forward(&mut z)
        } else {
            let i = choose(
                &mut select,
                u32::try_from(n).map_err(|_| Failure::InvalidSize)?,
            );
            for (x, c) in z.iter_mut().zip(&rows[i]) {
                *x = c + WIDTH * *x;
            }
            cloud_score(&z, &rows)
        };
        let mut x = transform(&lower, &z);
        for (v, m) in x.iter_mut().zip(&mean) {
            *v += m;
        }
        if !score.is_finite() || !x.iter().all(|v| v.is_finite()) {
            return Err(Failure::Numerical);
        }
        proposals.push(x);
        scores.push(score);
        log_uniforms.push(accept.uniform_f64().ln());
    }
    if !covariance.iter().all(|v| v.is_finite()) {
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
        let mut rows = vec![vec![3., 1.], vec![-3., -1.], vec![0.5, -2.], vec![-0.5, 2.]];
        let w = Warp::fit(&mut rows, true);
        assert!(w.normal[1].abs() < 1e-12 && w.slope.abs() < 1e-12 && norm2(&w.shift) < 1e-12);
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
}
