//! Frozen coordinate map for experiment 018. The fit is shared with 017.
use super::{Failure, Frame, Warp, number, reflect, solve_lower, transform};

pub(crate) struct Chart {
    mean: Vec<f64>,
    lower: Vec<f64>,
    warp: Warp,
}

impl Chart {
    pub(crate) fn fit(history: &[Vec<f64>], conditional: bool) -> Result<Self, Failure> {
        let Frame {
            mean,
            lower,
            mut rows,
            ..
        } = Frame::fit(history, false)?;
        let warp = Warp::fit(&mut rows, conditional);
        Ok(Self { mean, lower, warp })
    }

    pub(crate) fn physical(&self, latent: &[f64]) -> Vec<f64> {
        let mut row = latent.to_owned();
        self.warp.forward(&mut row);
        let mut x = transform(&self.lower, &row);
        for (v, m) in x.iter_mut().zip(&self.mean) {
            *v += m;
        }
        x
    }

    pub(crate) fn inverse(&self, x: &mut [f64]) {
        for (v, m) in x.iter_mut().zip(&self.mean) {
            *v -= m;
        }
        solve_lower(&self.lower, x.len(), x);
        reflect(x, &self.warp.normal);
        let shift = x[0] * x[0] - 1.;
        let scale = self.scale_log(x[0]).exp();
        for (v, c) in x[1..].iter_mut().zip(&self.warp.shift[1..]) {
            *v = (*v - shift * c) / scale;
        }
    }

    fn scale_log(&self, driver: f64) -> f64 {
        self.warp.slope * (driver - self.warp.slope)
    }

    /// Convert a cached oracle evaluation to the latent log density and force.
    /// The determinant of the fixed affine part cancels from Hamiltonian ratios.
    pub(crate) fn pull(&self, latent: &[f64], lp: &mut f64, grad: &mut [f64]) {
        let d = grad.len();
        // L^T times the physical gradient. Ascending order preserves all inputs.
        for j in 0..d {
            grad[j] = (j..d).map(|i| self.lower[i * d + j] * grad[i]).sum();
        }
        reflect(grad, &self.warp.normal);
        let driver = latent[0];
        let slope = self.warp.slope;
        let log_scale = self.scale_log(driver);
        let scale = log_scale.exp();
        let width = number(d - 1);
        *lp += width * log_scale;
        grad[0] += width * slope;
        for i in 1..d {
            grad[0] += grad[i] * (2. * driver * self.warp.shift[i] + slope * scale * latent[i]);
            grad[i] *= scale;
        }
        if scale == 0. || !scale.is_finite() {
            *lp = f64::NEG_INFINITY;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm2;

    #[test]
    fn inverse_and_gradient_include_volume() {
        let chart = Chart {
            mean: vec![0.4, -0.5, 1.],
            lower: vec![1.2, 0., 0., 0.4, 0.7, 0., -0.8, 0.2, 2.],
            warp: Warp {
                normal: vec![0.6, 0.8, 0.],
                shift: vec![0., 0.17, -0.13],
                slope: -0.35,
            },
        };
        let potential = |z: &[f64]| -0.5 * norm2(&chart.physical(z)) + 2. * chart.scale_log(z[0]);
        for row in [[-2., 1., 0.3], [1.5, -1., 0.7], [0., 0., 0.]] {
            let mut x = chart.physical(&row);
            let mut value = -0.5 * norm2(&x);
            let mut force: Vec<_> = x.iter().map(|v| -*v).collect();
            chart.pull(&row, &mut value, &mut force);
            assert!((value - potential(&row)).abs() < 1e-12);
            chart.inverse(&mut x);
            for j in 0..3 {
                assert!((row[j] - x[j]).abs() < 1e-12);
                let mut plus = row;
                let mut minus = row;
                plus[j] += 1e-5;
                minus[j] -= 1e-5;
                let numerical = (potential(&plus) - potential(&minus)) / 2e-5;
                assert!((force[j] - numerical).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn two_independent_even_scales_can_hide_the_driver() {
        // Product grid: noise amplitudes are 1 or 3 according to |driver|.
        let mut history = Vec::new();
        for a in [-2_f64, -1., 1., 2.] {
            for b in [-2_f64, -1., 1., 2.] {
                for u in [-1., 1.] {
                    for v in [-1., 1.] {
                        history.push(vec![a, b, u * (2. * a.abs() - 1.), v * (2. * b.abs() - 1.)]);
                    }
                }
            }
        }
        let chart = Chart::fit(&history, true).unwrap();
        assert!(chart.warp.slope.abs() < 1e-12);
        assert!(norm2(&chart.warp.shift) < 1e-20);
    }
}
