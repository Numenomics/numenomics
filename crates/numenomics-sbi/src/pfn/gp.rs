//! Gaussian process conditioning. Explicit kernels use physical units.
//! Discovery kernels use a common inverse-gamma prior on the signal variance.
use super::{
    Context, ContinuousComponent, GpKernelKind, GpKernelSpec, Query, Result, VisibleSpec,
    bank::{dot, log_det, whiten},
    finite, invalid, nn, numerical, numerics, positive, size,
};
use faer::{Mat, Side};

#[derive(Clone, Debug)]
pub(super) enum Coordinates {
    Time,
    Features,
    Standardized(Vec<(usize, f64, f64)>),
}

impl Coordinates {
    fn point(&self, x: &[f64], time: f64) -> Vec<f64> {
        match self {
            Self::Time => vec![time],
            Self::Features => x.to_vec(),
            Self::Standardized(columns) => {
                columns.iter().map(|&(i, m, s)| (x[i] - m) / s).collect()
            }
        }
    }

    pub(super) fn discover(c: &Context, d: usize) -> Result<(Self, f64)> {
        let n = c.outcomes.len();
        size(n, n)?;
        let mut columns = vec![];
        for j in 0..d {
            let count = n.max(1) as f64;
            let mean = c.features.iter().map(|x| x[j]).sum::<f64>() / count;
            let sd = (c
                .features
                .iter()
                .map(|x| (x[j] - mean).powi(2))
                .sum::<f64>()
                / count)
                .sqrt();
            if sd > f64::EPSILON * mean.abs() {
                columns.push((j, mean, sd));
            }
        }
        let coords = Self::Standardized(columns);
        let x: Vec<_> = c.features.iter().map(|r| coords.point(r, 0.)).collect();
        let mut distances = vec![];
        for (i, row) in x.iter().enumerate() {
            for other in &x[..i] {
                distances.push(distance2(row, other).sqrt());
            }
        }
        distances.sort_unstable_by(f64::total_cmp);
        let median = if distances.is_empty() {
            1.
        } else {
            let m = distances.len() / 2;
            distances[m].midpoint(distances[(distances.len() - 1) / 2])
        };
        Ok((coords, if positive(median) { median } else { 1. }))
    }
}

fn distance2(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum()
}

impl GpKernelSpec {
    fn kernel(&self, x: &[f64], y: &[f64]) -> f64 {
        let r2 = distance2(x, y) / self.length_scale.powi(2);
        let corr = match self.kind {
            GpKernelKind::Rbf => (-0.5 * r2).exp(),
            GpKernelKind::Matern32 => {
                let t = (3. * r2).sqrt();
                (1. + t) * (-t).exp()
            }
        };
        self.amplitude.powi(2) * corr
    }
}

#[derive(Clone, Debug)]
pub(super) struct Gp {
    kernel: GpKernelSpec,
    coords: Coordinates,
    x: Vec<Vec<f64>>,
    lower: Mat<f64>,
    response: Vec<f64>,
    scatter: f64,
    df: Option<f64>,
    pub(super) evidence: f64,
}

impl Gp {
    pub(super) fn fit(
        c: &Context,
        s: &VisibleSpec,
        kernel: GpKernelSpec,
        coords: Coordinates,
    ) -> Result<Self> {
        let n = c.outcomes.len();
        size(n, n)?;
        if !positive(kernel.amplitude)
            || !positive(kernel.length_scale)
            || kernel.noise_sd < 0.
            || !kernel.noise_sd.is_finite()
        {
            return Err(invalid("invalid GP kernel parameters"));
        }
        let x: Vec<_> = c
            .features
            .iter()
            .enumerate()
            .map(|(i, f)| coords.point(f, c.timestamps.get(i).copied().unwrap_or(0.)))
            .collect();
        let k = Mat::from_fn(n, n, |i, j| {
            let noise = if i == j {
                let w = c.rel_precision.get(i).copied().unwrap_or(1.);
                kernel.noise_sd.powi(2) / w
            } else {
                0.
            };
            kernel.kernel(&x[i], &x[j]) + noise
        });
        let lower = if n == 0 {
            k
        } else {
            k.llt(Side::Lower).map_err(|_| numerical())?.L().to_owned()
        };
        let response = whiten(&lower, &c.outcomes)?;
        let energy = 0.5 * dot(&response, &response);
        let volume = -(n as f64) * nn::HALF_LN_2PI - 0.5 * log_det(&lower);
        let (evidence, scatter, df) = if matches!(coords, Coordinates::Standardized(_)) {
            let (a0, b0) = (s.nig_a0, s.nig_b0);
            let a = a0 + 0.5 * n as f64;
            let b = b0 + energy;
            (
                volume + nn::ln_gamma(a) - nn::ln_gamma(a0) + a0 * b0.ln() - a * b.ln(),
                b / a,
                Some(2. * a),
            )
        } else {
            (volume - energy, 1., None)
        };
        Ok(Self {
            kernel,
            coords,
            x,
            lower,
            response,
            scatter,
            df,
            evidence: finite(evidence)?,
        })
    }

    fn cross(&self, x: &[f64]) -> Result<Vec<f64>> {
        let k: Vec<_> = self
            .x
            .iter()
            .map(|other| self.kernel.kernel(x, other))
            .collect();
        whiten(&self.lower, &k)
    }

    pub(super) fn predict(
        &self,
        queries: &[Query],
        latent: bool,
        log_weight: f64,
        pairs: usize,
    ) -> Result<(ContinuousComponent, Vec<Vec<f64>>)> {
        let m = queries.len();
        size(m, self.x.len())?;
        let points: Vec<_> = queries
            .iter()
            .map(|q| self.coords.point(&q.features, q.timestamp))
            .collect();
        let white = points
            .iter()
            .map(|x| self.cross(x))
            .collect::<Result<Vec<_>>>()?;
        let cov = |i: usize, j: usize| {
            self.scatter * (self.kernel.kernel(&points[i], &points[j]) - dot(&white[i], &white[j]))
        };
        let factor = numerics::psd_factor(cov, m)?;
        let diag_var = if latent {
            vec![0.; m]
        } else {
            queries
                .iter()
                .map(|q| self.scatter * self.kernel.noise_sd.powi(2) / q.rel_precision)
                .collect()
        };
        let part = ContinuousComponent {
            log_weight,
            mean: white.iter().map(|v| dot(v, &self.response)).collect(),
            factor,
            diag_var,
            df: self.df,
        };
        // The dyadic state basis must not depend on the other requested
        // points. Project onto fixed conditional process values, retaining
        // the Schur remainder in each state's innovation variance.
        let anchors = self.anchors(pairs);
        let basis = anchors
            .iter()
            .map(|x| self.cross(x))
            .collect::<Result<Vec<_>>>()?;
        let chol = numerics::psd_factor(
            |i, j| {
                self.scatter
                    * (self.kernel.kernel(&anchors[i], &anchors[j]) - dot(&basis[i], &basis[j]))
            },
            anchors.len(),
        )?;
        let mut links = vec![];
        for (x, v) in points.iter().zip(white) {
            let mut row = vec![0.; anchors.len()];
            for (j, a) in anchors.iter().enumerate() {
                if chol[j][j] > 0. {
                    let k = self.scatter * (self.kernel.kernel(x, a) - dot(&v, &basis[j]));
                    row[j] = (k - dot(&row[..j], &chol[j][..j])) / chol[j][j];
                }
            }
            links.push(row);
        }
        Ok((part, links))
    }

    fn anchors(&self, pairs: usize) -> Vec<Vec<f64>> {
        if matches!(self.coords, Coordinates::Time) {
            let last = self.x.iter().map(|x| x[0]).reduce(f64::max).unwrap_or(0.);
            return (0..pairs)
                .map(|k| vec![last + (k + 1) as f64 * 0.5 * self.kernel.length_scale])
                .collect();
        }
        let count = pairs.min(self.x.len());
        (0..count)
            .map(|k| self.x[k * self.x.len() / count].clone())
            .collect()
    }
}
