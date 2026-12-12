//! Frozen independence proposal fitted from log densities and gradients.

use super::{Density, Substream, norm2};
use numenomics_ir::linalg::{cholesky_f64, solve_upper_t};

pub(super) struct Radial {
    modes: Vec<Mode>,
    student_power: Option<f64>, // df + dimension
}

struct Mode {
    center: Vec<f64>,
    lower: Vec<f64>, // negative Hessian = L Lᵀ
    log_peak: f64,
    weight: f64,
}

impl Mode {
    fn fit(target: &impl Density, center: Vec<f64>, log_peak: f64) -> Option<Self> {
        let d = center.len();
        let mut lower = vec![0.; d * d];
        let mut x = center.clone();
        let mut minus = vec![0.; d];
        for j in 0..d {
            let h = 1e-5 * center[j].abs().max(1.);
            let plus = &mut lower[j * d..(j + 1) * d];
            x[j] = center[j] + h;
            if !target.evaluate(&x, Some(plus)).is_finite() {
                return None;
            }
            x[j] = center[j] - h;
            if !target.evaluate(&x, Some(&mut minus)).is_finite() {
                return None;
            }
            x[j] = center[j];
            for (p, m) in plus.iter_mut().zip(&minus) {
                *p = (m - *p) / (2. * h);
            }
        }
        for i in 0..d {
            for j in 0..i {
                lower[i * d + j] = lower[i * d + j].midpoint(lower[j * d + i]);
            }
        }
        cholesky_f64(&mut lower, d).ok()?;
        let log_det: f64 = (0..d).map(|i| lower[i * d + i].ln()).sum();
        Some(Self {
            center,
            lower,
            log_peak,
            weight: log_peak - log_det,
        })
    }

    fn decode(&self, mut z: Vec<f64>) -> Vec<f64> {
        solve_upper_t(&self.lower, z.len(), &mut z);
        for (x, m) in z.iter_mut().zip(&self.center) {
            *x += m;
        }
        z
    }

    fn radius2(&self, x: &[f64]) -> f64 {
        // ||Lᵀ(x - center)||²
        let d = self.center.len();
        (0..d)
            .map(|j| {
                let z: f64 = (j..d)
                    .map(|i| self.lower[i * d + j] * (x[i] - self.center[i]))
                    .sum();
                z * z
            })
            .sum()
    }

    fn student_power(&self, target: &impl Density, rng: &mut Substream) -> Option<f64> {
        let d = self.center.len();
        let r2 = super::dimension(d) + 2.;
        let mut g = vec![0.; d];
        let mut slopes = [0.; 9];
        for slope in &mut slopes {
            let mut z: Vec<_> = (0..d).map(|_| rng.normal_f64()).collect();
            let scale = (r2 / norm2(&z)).sqrt();
            for v in &mut z {
                *v *= scale;
            }
            let x = self.decode(z);
            if !target.evaluate(&x, Some(&mut g)).is_finite() {
                return None;
            }
            *slope = -g
                .iter()
                .zip(&x)
                .zip(&self.center)
                .map(|((v, x), m)| v * (x - m))
                .sum::<f64>()
                / r2;
            if !slope.is_finite() {
                return None;
            }
        }
        slopes.sort_unstable_by(f64::total_cmp);
        let b = slopes[slopes.len() / 2];
        // In mode precision coordinates b = (df+d)/(df+d+r²).
        // Treat attenuation within finite difference noise as Gaussian.
        let power = r2 * b / (1. - b);
        (b < 1. - 1e-8 && power > super::dimension(d)).then_some(power)
    }
}

impl Radial {
    pub(super) fn fit(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        extended: bool,
    ) -> Option<Self> {
        // Each ascent consumes at most 72 evaluations. Reserve probe calls too.
        let mut remaining = if extended { 3500 } else { 1491 };
        if d == 0 || d > remaining / 2 {
            return None;
        }
        let mut peaks = Vec::new();
        for start in 0..=16 {
            let x = if start == 0 {
                vec![0.; d]
            } else {
                (0..d).map(|_| 4. * rng.normal_f64()).collect()
            };
            if let Some(peak) = ascend(target, x, &mut remaining) {
                peaks.push(peak);
            }
        }
        if extended {
            let center = peaks.iter().max_by(|a, b| a.0.total_cmp(&b.0))?.1.clone();
            for _ in 0..8 {
                let offset = super::normal(rng, d);
                for sign in [-1., 1.] {
                    let start = center
                        .iter()
                        .zip(&offset)
                        .map(|(x, z)| x + sign * 5. * z)
                        .collect();
                    if let Some(peak) = ascend(target, start, &mut remaining) {
                        peaks.push(peak);
                    }
                }
            }
        }
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let reference = peaks.first()?.0;
        let mut modes: Vec<Mode> = Vec::new();
        for (lp, x) in peaks {
            if remaining < 2 * d {
                break;
            }
            if modes.iter().any(|m| m.radius2(&x) < 1e-6) {
                continue;
            }
            remaining -= 2 * d;
            if let Some(mode) = Mode::fit(target, x, lp - reference) {
                modes.push(mode);
            }
        }
        let first = modes.first()?;
        let student_power = if modes.len() == 1 {
            first.student_power(target, rng)
        } else if extended {
            // Share the exponent so every component has the same radial
            // normalizer. A locally Gaussian fit counts as infinite power.
            let mut powers: Vec<_> = modes
                .iter()
                .map(|m| m.student_power(target, rng).unwrap_or(f64::INFINITY))
                .collect();
            powers.sort_unstable_by(f64::total_cmp);
            let median = powers[powers.len() / 2];
            (median.is_finite() && median < 1e5).then_some(median)
        } else {
            None
        };
        let max = modes
            .iter()
            .map(|m| m.weight)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.;
        for m in &mut modes {
            m.weight = (m.weight - max).exp();
            total += m.weight;
        }
        for m in &mut modes {
            m.weight /= total;
        }
        Some(Self {
            modes,
            student_power,
        })
    }

    pub(super) fn propose(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let choice = rng.uniform_f64();
        self.draw(rng, choice, None, None)
    }

    pub(super) fn draw(
        &self,
        rng: &mut Substream,
        mut u: f64,
        noise: Option<Vec<f64>>,
        supplied_scale: Option<f64>,
    ) -> (Vec<f64>, f64) {
        let mut selected = &self.modes[0];
        for mode in &self.modes {
            selected = mode;
            u -= mode.weight;
            if u <= 0. {
                break;
            }
        }
        let d = selected.center.len();
        let scale = supplied_scale.unwrap_or_else(|| self.scale(rng));
        let mut z = noise.unwrap_or_else(|| super::normal(rng, d));
        for v in &mut z {
            *v *= scale;
        }
        let x = selected.decode(z);
        let log_q = self.log_q(&x);
        (x, log_q)
    }

    pub(super) fn has_tail(&self) -> bool {
        self.student_power.is_some()
    }

    pub(super) fn scale(&self, rng: &mut Substream) -> f64 {
        let d = self.modes[0].center.len();
        self.student_power.map_or(1., |power| {
            (power / chi_square(power - super::dimension(d), rng)).sqrt()
        })
    }

    pub(super) fn log_q(&self, x: &[f64]) -> f64 {
        // The determinant in each Gaussian cancels its inverse in the
        // Laplace mass. Only a shared normalizing constant is omitted.
        let mut sum = f64::NEG_INFINITY;
        for m in &self.modes {
            let squared = m.radius2(x);
            let energy = self
                .student_power
                .map_or(squared, |p| p * (squared / p).ln_1p());
            let term = m.log_peak - 0.5 * energy;
            if term != f64::NEG_INFINITY {
                sum = sum.max(term) + (-(sum - term).abs()).exp().ln_1p();
            }
        }
        sum
    }
}

// Armijo backtracking with a spectral step estimated from the last gradient change.
fn ascend(
    target: &impl Density,
    mut x: Vec<f64>,
    remaining: &mut usize,
) -> Option<(f64, Vec<f64>)> {
    let mut g = vec![0.; x.len()];
    let mut trial = x.clone();
    let mut next = g.clone();
    *remaining -= 1;
    let mut lp = target.evaluate(&x, Some(&mut g));
    let mut step = 1.;
    for _ in 1..72 {
        let slope = norm2(&g);
        if !lp.is_finite() || !slope.is_finite() {
            return None;
        }
        if slope < 1e-14 {
            return Some((lp, x));
        }
        for ((v, a), b) in trial.iter_mut().zip(&x).zip(&g) {
            *v = a + step * b;
        }
        *remaining -= 1;
        let value = target.evaluate(&trial, Some(&mut next));
        if !value.is_finite() || value < lp + 1e-4 * step * slope {
            step *= 0.5;
            continue;
        }
        let curvature: f64 = g.iter().zip(&next).map(|(a, b)| a * (a - b)).sum();
        step = if curvature > 0. {
            (step * slope / curvature).min(4. * step)
        } else {
            2. * step
        };
        std::mem::swap(&mut x, &mut trial);
        std::mem::swap(&mut g, &mut next);
        lp = value;
    }
    (norm2(&g) < 1e-10).then_some((lp, x))
}

// Marsaglia–Tsang gamma sampler, boosting shapes below one before rejection.
fn chi_square(df: f64, rng: &mut Substream) -> f64 {
    let shape = df / 2.;
    let (boosted_shape, boost) = if shape < 1. {
        (shape + 1., rng.uniform_f64().powf(1. / shape))
    } else {
        (shape, 1.)
    };
    let d = boosted_shape - 1. / 3.;
    let c = (9. * d).sqrt().recip();
    loop {
        let z = rng.normal_f64();
        let v = (1. + c * z).powi(3);
        if v > 0. && rng.uniform_f64().ln() < 0.5 * z * z + d * (1. - v + v.ln()) {
            return 2. * d * v * boost;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    #[test]
    fn mixture_scores_both_components_even_in_the_tails() {
        let mode = |center, scale| Mode {
            center: vec![center],
            lower: vec![scale],
            log_peak: -1000.,
            weight: 2. / (3. * scale),
        };
        let q = Radial {
            modes: vec![mode(-1., 2.), mode(2., 1.)],
            student_power: None,
        };
        assert!((q.log_q(&[0.]) - (-1002. + 2_f64.ln())).abs() < 1e-12);
    }

    #[test]
    fn common_power_preserves_overlap_and_peak_mass() {
        let q = Radial {
            modes: vec![
                Mode {
                    center: vec![-3.],
                    lower: vec![0.5],
                    log_peak: 0.,
                    weight: 0.8,
                },
                Mode {
                    center: vec![2.],
                    lower: vec![1.],
                    log_peak: -2_f64.ln(),
                    weight: 0.2,
                },
            ],
            student_power: Some(4.),
        };
        let expected = (1. + 9. / 16_f64).powi(-2) + 0.5 * (1. + 4. / 4_f64).powi(-2);
        assert!((q.log_q(&[0.]).exp() - expected).abs() < 1e-12);
    }

    #[test]
    fn cauchy_in_mode_coordinates() {
        struct Cauchy;
        impl Density for Cauchy {
            fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
                let t = x[0] - 1.;
                if let Some(g) = gradient {
                    g[0] = -2. * t / (1. + t * t);
                }
                -(t * t).ln_1p()
            }
        }
        let mut rng = Substream::new(0, PhaseDomain::Pilot, 0, 0);
        let q = Radial::fit(&Cauchy, 1, &mut rng, false).unwrap();
        assert!((q.student_power.unwrap() - 2.).abs() < 1e-5);
        let (x, lp) = q.propose(&mut rng);
        assert!((lp - Cauchy.evaluate(&x, None)).abs() < 1e-5);
    }
}
