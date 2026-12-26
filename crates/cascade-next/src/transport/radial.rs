//! Frozen independence proposal fitted from log densities and gradients.

pub(in crate::transport) mod search;
use super::{Density, Substream, norm2};
use crate::shell::transpose_lower;
use numenomics_core::simd;

pub(super) struct Radial {
    modes: Vec<Mode>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tails {
    Single,
    Shared,
    Local,
    Search(search::Search),
}

struct Mode {
    center: Vec<f64>,
    lower: Vec<f64>,   // negative Hessian = L Lᵀ
    upper_t: Vec<f64>, // cached Lᵀ for contiguous upper_tri_matvec_norm_sq
    log_peak: f64,
    weight: f64,
    power: Option<f64>, // df + dimension, None for a Gaussian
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
        simd::cholesky_in_place(&mut lower, d).ok()?;
        let log_det: f64 = (0..d).map(|i| lower[i * d + i].ln()).sum();
        let upper_t = transpose_lower(&lower, d);
        Some(Self {
            center,
            lower,
            upper_t,
            log_peak,
            weight: log_peak - log_det,
            power: None,
        })
    }

    fn scale(&self, rng: &mut Substream) -> f64 {
        self.power.map_or(1., |p| {
            (p / chi_square(p - super::dimension(self.center.len()), rng)).sqrt()
        })
    }

    fn decode(&self, mut z: Vec<f64>) -> Vec<f64> {
        simd::solve_upper_t_in_place(&self.lower, z.len(), &mut z);
        for (x, m) in z.iter_mut().zip(&self.center) {
            *x += m;
        }
        z
    }

    fn radius2(&self, x: &[f64]) -> f64 {
        // ||Lᵀ(x - center)||² via cached contiguous upper_t = Lᵀ
        let d = self.center.len();
        let mut diff_stack = [0.0; 128];
        let mut diff_heap = Vec::new();
        let diff: &mut [f64] = if d <= diff_stack.len() {
            &mut diff_stack[..d]
        } else {
            diff_heap.resize(d, 0.0);
            &mut diff_heap
        };
        for ((dst, &xi), &ci) in diff.iter_mut().zip(x).zip(&self.center) {
            *dst = xi - ci;
        }
        simd::upper_tri_matvec_norm_sq(&self.upper_t, d, diff)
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
    #[cfg(feature = "proposal-audit")]
    pub(super) fn components(&self) -> usize {
        self.modes.len()
    }

    pub(super) fn fit(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        tails: Tails,
    ) -> Option<Self> {
        let extended = tails != Tails::Single;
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
        Self::from_modes(target, modes, rng, tails)
    }

    fn from_modes(
        target: &impl Density,
        mut modes: Vec<Mode>,
        rng: &mut Substream,
        tails: Tails,
    ) -> Option<Self> {
        let first = modes.first()?;
        let d = first.center.len();
        if modes.len() == 1 {
            modes[0].power = first.student_power(target, rng);
        } else if tails != Tails::Single {
            for mode in &mut modes {
                mode.power = mode.student_power(target, rng).filter(|p| *p < 1e5);
            }
            fit_masses(&mut modes, super::dimension(d), tails);
        }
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
        Some(Self { modes })
    }

    pub(super) fn propose(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let choice = rng.uniform_f64();
        self.draw(rng, choice, None, None)
    }

    pub(super) fn component(&self, mut u: f64) -> usize {
        for (i, mode) in self.modes.iter().enumerate() {
            u -= mode.weight;
            if u <= 0. {
                return i;
            }
        }
        0
    }

    pub(super) fn radius(&self, component: usize, rng: &mut Substream) -> f64 {
        let mode = &self.modes[component];
        let squared = (0..mode.center.len())
            .map(|_| rng.normal_f64().powi(2))
            .sum::<f64>();
        squared.sqrt() * mode.scale(rng)
    }

    pub(super) fn draw(
        &self,
        rng: &mut Substream,
        u: f64,
        noise: Option<Vec<f64>>,
        supplied_scale: Option<f64>,
    ) -> (Vec<f64>, f64) {
        let selected = &self.modes[self.component(u)];
        let d = selected.center.len();
        let scale = supplied_scale.unwrap_or_else(|| selected.scale(rng));
        let mut z = noise.unwrap_or_else(|| super::normal(rng, d));
        for v in &mut z {
            *v *= scale;
        }
        let x = selected.decode(z);
        let log_q = self.log_q(&x);
        (x, log_q)
    }

    pub(super) fn shared_scale(&self) -> Option<impl Fn(&mut Substream) -> f64 + '_> {
        let first = &self.modes[0];
        (first.power.is_some() && self.modes.iter().all(|m| m.power == first.power))
            .then_some(move |rng: &mut Substream| first.scale(rng))
    }

    pub(super) fn log_q(&self, x: &[f64]) -> f64 {
        // The integral of each peak is in its selection probability.
        // Thus the unnormalized mixture sums peak heights times kernels.
        let mut sum = f64::NEG_INFINITY;
        for m in &self.modes {
            let squared = m.radius2(x);
            let energy = m.power.map_or(squared, |p| p * (squared / p).ln_1p());
            let term = m.log_peak - 0.5 * energy;
            if term != f64::NEG_INFINITY {
                sum = sum.max(term) + (-(sum - term).abs()).exp().ln_1p();
            }
        }
        sum
    }
}

// Integral of (1 + |z|²/p)^(-p/2) relative to (2π)^(d/2).
fn log_volume(p: f64, d: f64) -> f64 {
    use numenomics_ir::special::lgamma;
    0.5 * d * (0.5 * p).ln() + lgamma(0.5 * (p - d)) - lgamma(0.5 * p)
}

fn fit_masses(modes: &mut [Mode], d: f64, tails: Tails) {
    let mut powers: Vec<_> = modes
        .iter()
        .map(|m| m.power.unwrap_or(f64::INFINITY))
        .collect();
    powers.sort_unstable_by(f64::total_cmp);
    if matches!(tails, Tails::Local | Tails::Search(_))
        && powers[powers.len() - 1] - d > 1.2 * (powers[0] - d)
    {
        for m in modes {
            if let Some(p) = m.power {
                m.weight += log_volume(p, d);
            }
        }
    } else {
        let median = powers[powers.len() / 2];
        for m in modes {
            m.power = median.is_finite().then_some(median);
        }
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
            upper_t: vec![scale],
            log_peak: -1000.,
            weight: 2. / (3. * scale),
            power: None,
        };
        let q = Radial {
            modes: vec![mode(-1., 2.), mode(2., 1.)],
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
                    upper_t: vec![0.5],
                    log_peak: 0.,
                    weight: 0.8,
                    power: Some(4.),
                },
                Mode {
                    center: vec![2.],
                    lower: vec![1.],
                    upper_t: vec![1.],
                    log_peak: -2_f64.ln(),
                    weight: 0.2,
                    power: Some(4.),
                },
            ],
        };
        let expected = (1. + 9. / 16_f64).powi(-2) + 0.5 * (1. + 4. / 4_f64).powi(-2);
        assert!((q.log_q(&[0.]).exp() - expected).abs() < 1e-12);
    }

    #[test]
    fn different_tail_volumes_change_mass_but_preserve_peak_height() {
        // In d=2 the integral relative to a Gaussian is p/(p-2).
        let make = |power| Mode {
            center: vec![0., 0.],
            lower: vec![1., 0., 0., 1.],
            upper_t: vec![1., 0., 0., 1.],
            log_peak: 0.,
            weight: 0.,
            power,
        };
        let mut modes = vec![make(Some(4.)), make(None), make(Some(8.))];
        fit_masses(&mut modes, 2., Tails::Local);
        for (m, expected) in modes.iter().zip([2., 1., 4. / 3.]) {
            assert!((m.weight.exp() - expected).abs() < 1e-12);
        }
        let q = Radial { modes };
        assert!(q.shared_scale().is_none());
        let expected = 0.25 + (-2_f64).exp() + 1.5_f64.powi(-4);
        assert!((q.log_q(&[2., 0.]).exp() - expected).abs() < 1e-12);
        let mut close = vec![make(Some(4.)), make(Some(4.1))];
        fit_masses(&mut close, 2., Tails::Local);
        assert!(close.iter().all(|m| m.power == Some(4.1) && m.weight == 0.));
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
        let q = Radial::fit(&Cauchy, 1, &mut rng, Tails::Single).unwrap();
        assert!((q.modes[0].power.unwrap() - 2.).abs() < 1e-5);
        let (x, lp) = q.propose(&mut rng);
        assert!((lp - Cauchy.evaluate(&x, None)).abs() < 1e-5);
    }

    #[test]
    fn win27_mode_radius2_and_decode_parity() {
        use numenomics_ir::linalg::solve_upper_t;

        for &d in &[1_usize, 2, 16, 64, 128] {
            let mut rng = Substream::new(27, PhaseDomain::Pilot, 15, d as u64);
            let center: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let mut lower = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..i {
                    lower[i * d + j] = 0.05 * rng.normal_f64();
                }
                // Mix large and small pivots to stress ill-conditioning.
                lower[i * d + i] = if i % 3 == 0 { 10.0 } else { 0.1 };
            }
            let mode = Mode {
                center: center.clone(),
                upper_t: transpose_lower(&lower, d),
                lower: lower.clone(),
                log_peak: 0.0,
                weight: 1.0,
                power: None,
            };
            for _ in 0..16 {
                let x: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                let got_r2 = mode.radius2(&x);
                let ref_r2: f64 = (0..d)
                    .map(|j| {
                        let z: f64 = (j..d).map(|i| lower[i * d + j] * (x[i] - center[i])).sum();
                        z * z
                    })
                    .sum();
                assert!(
                    (got_r2 - ref_r2).abs() <= 1e-12 * (1.0 + ref_r2),
                    "radius2 mismatch at d={d}: got={got_r2}, ref={ref_r2}"
                );

                let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                let got_dec = mode.decode(z.clone());
                let mut ref_dec = z;
                solve_upper_t(&lower, d, &mut ref_dec);
                for (dst, m) in ref_dec.iter_mut().zip(&center) {
                    *dst += m;
                }
                for (a, b) in got_dec.iter().zip(&ref_dec) {
                    assert!(
                        (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                        "decode mismatch at d={d}: got={a}, ref={b}"
                    );
                }
            }
        }
    }
}
