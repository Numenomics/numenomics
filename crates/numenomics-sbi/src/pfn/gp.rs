//! Gaussian process conditioning. Explicit kernels use physical units.
//! Discovery kernels use a common inverse-gamma prior on the signal variance.
use super::{
    Context, ContinuousComponent, GpKernelKind, GpKernelSpec, Query, Result, VisibleSpec,
    bank::{dot, log_det, whiten},
    check_values, finite, invalid, nn, numerical, numerics, positive,
    process::Link,
    size,
};
use faer::Mat;
use std::sync::Arc;

/// A frozen affine feature coordinate, fitted without seeing any query.
#[derive(Clone, Copy, Debug)]
pub(super) struct Column {
    index: usize,
    origin: f64,
    step: f64,
}

impl Column {
    pub(super) fn value(self, x: &[f64]) -> f64 {
        (x[self.index] - self.origin) / self.step
    }
}

pub(super) struct Geometry {
    pub(super) columns: Vec<Column>,
    pub(super) clocks: Vec<Column>,
    pub(super) median: f64,
}

impl Geometry {
    pub(super) fn discover(c: &Context, d: usize) -> Result<Self> {
        let n = c.outcomes.len();
        size(n, n)?;
        let mut columns = vec![];
        let mut clocks = vec![];
        let allow_clock = n >= 3 && c.timestamps.windows(2).all(|t| (t[0] - t[1]).abs() <= 0.);
        for index in 0..d {
            let mut values: Vec<_> = c.features.iter().map(|x| x[index]).collect();
            values.sort_unstable_by(f64::total_cmp);
            if n < 2 || values[0] >= values[n - 1] {
                continue;
            }
            let origin = values.iter().sum::<f64>() / n as f64;
            let step = (values.iter().map(|x| (x - origin).powi(2)).sum::<f64>() / n as f64).sqrt();
            if !positive(step) {
                return Err(numerical());
            }
            columns.push(Column {
                index,
                origin,
                step,
            });
            if allow_clock && values.windows(2).all(|gap| gap[1] > gap[0]) {
                // The mean of the strictly positive gaps telescopes.
                let origin = values[0];
                let step = (values[n - 1] - origin) / (n - 1) as f64;
                if positive(step)
                    && values
                        .iter()
                        .enumerate()
                        .all(|(i, v)| ((v - origin) / step - i as f64).abs() <= 1e-5)
                {
                    clocks.push(Column {
                        index,
                        origin,
                        step,
                    });
                }
            }
        }
        let x: Vec<_> = c
            .features
            .iter()
            .map(|r| standardized(&columns, r))
            .collect();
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
        Ok(Self {
            columns,
            clocks,
            median: if positive(median) { median } else { 1. },
        })
    }
}

fn standardized(columns: &[Column], x: &[f64]) -> Vec<f64> {
    columns.iter().map(|col| col.value(x)).collect()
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
pub(super) enum Kernel {
    Explicit {
        spec: GpKernelSpec,
        time: bool,
    },
    Standardized {
        spec: GpKernelSpec,
        columns: Vec<Column>,
        polynomial: f64,
    },
    LinearAr {
        clock: Column,
        rho: f64,
        noise_sd: f64,
        prior_lower: Arc<Mat<f64>>,
    },
}

impl Kernel {
    fn point(&self, x: &[f64], time: f64) -> Result<Vec<f64>> {
        let point = match self {
            Self::Explicit { time: true, .. } => vec![time],
            Self::Explicit { time: false, .. } => x.to_vec(),
            Self::Standardized { columns, .. } => standardized(columns, x),
            Self::LinearAr {
                clock, prior_lower, ..
            } => {
                let mut point = whiten(prior_lower, x)?;
                point.push(clock.value(x));
                point
            }
        };
        check_values(&point)?;
        Ok(point)
    }

    fn noise_sd(&self) -> f64 {
        match self {
            Self::Explicit { spec, .. } | Self::Standardized { spec, .. } => spec.noise_sd,
            Self::LinearAr { noise_sd, .. } => *noise_sd,
        }
    }

    fn covariance(&self, x: &[f64], y: &[f64]) -> f64 {
        match self {
            Self::Explicit { spec, .. } => spec.kernel(x, y),
            Self::Standardized {
                spec, polynomial, ..
            } => {
                let base = 1. + dot(x, y) / x.len().max(1) as f64;
                spec.kernel(x, y) + polynomial * base.powi(2)
            }
            Self::LinearAr { rho, .. } => {
                let d = x.len() - 1;
                // The first d coordinates have been whitened by the prior
                // precision factor, so their inner product is x' P0^-1 y.
                1. + dot(&x[..d], &y[..d]) + rho.powf((x[d] - y[d]).abs()) / (1. - rho * rho)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Gp {
    kernel: Kernel,
    x: Vec<Vec<f64>>,
    lower: Mat<f64>,
    prior_mean: Vec<f64>,
    response: Vec<f64>,
    scatter: f64,
    df: Option<f64>,
    pub(super) evidence: f64,
}

/// Precomputed sorted standardized points and lower-triangular distance/polynomial
/// tables shared across all `Kernel::Standardized` GPs during `auto_discover`.
pub(super) struct StandardizedContext {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weight: Vec<f64>,
    dist2_tril: Vec<f64>,
    poly_base_sq_tril: Vec<f64>,
}

impl StandardizedContext {
    pub(super) fn new(c: &Context, columns: &[Column]) -> Result<Self> {
        let n = c.outcomes.len();
        size(n, n)?;
        let mut rows = c
            .features
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let point = standardized(columns, f);
                check_values(&point)?;
                let y = c.outcomes[i];
                let weight = c.rel_precision.get(i).copied().unwrap_or(1.);
                Ok((point, y, weight))
            })
            .collect::<Result<Vec<_>>>()?;
        rows.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
        });
        let x: Vec<Vec<f64>> = rows.iter().map(|r| r.0.clone()).collect();
        let y: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let weight: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let d_eff = columns.len().max(1) as f64;
        let inv_d = 1.0 / d_eff;
        let tril_len = n * (n + 1) / 2;
        let mut dist2_tril = vec![0.0; tril_len];
        let mut poly_base_sq_tril = vec![0.0; tril_len];
        for i in 0..n {
            let row_off = i * (i + 1) / 2;
            let xi = &x[i];
            for j in 0..=i {
                let xj = &x[j];
                dist2_tril[row_off + j] = distance2(xi, xj);
                let base = 1.0 + dot(xi, xj) * inv_d;
                poly_base_sq_tril[row_off + j] = base * base;
            }
        }
        Ok(Self {
            x,
            y,
            weight,
            dist2_tril,
            poly_base_sq_tril,
        })
    }
}

impl Gp {
    pub(super) fn fit_standardized_shared(
        ctx: &StandardizedContext,
        s: &VisibleSpec,
        spec: GpKernelSpec,
        columns: Vec<Column>,
        polynomial: f64,
    ) -> Result<Self> {
        if !positive(spec.amplitude)
            || !positive(spec.length_scale)
            || spec.noise_sd < 0.
            || !spec.noise_sd.is_finite()
        {
            return Err(invalid("invalid GP kernel parameters"));
        }
        let n = ctx.y.len();
        let inv_ls2 = 1.0 / (spec.length_scale * spec.length_scale);
        let amp2 = spec.amplitude * spec.amplitude;
        let noise2 = spec.noise_sd * spec.noise_sd;
        let k = Mat::from_fn(n, n, |i, j| {
            if j > i {
                return 0.0;
            }
            let idx = i * (i + 1) / 2 + j;
            let r2 = ctx.dist2_tril[idx] * inv_ls2;
            let corr = match spec.kind {
                GpKernelKind::Rbf => (-0.5 * r2).exp(),
                GpKernelKind::Matern32 => {
                    let t = (3.0 * r2).sqrt();
                    (1.0 + t) * (-t).exp()
                }
            };
            let cov = amp2 * corr + polynomial * ctx.poly_base_sq_tril[idx];
            if i == j {
                cov + noise2 / ctx.weight[i]
            } else {
                cov
            }
        });
        let lower = if n == 0 {
            k
        } else {
            numerics::llt_lower_seq(k)?
        };
        let response = whiten(&lower, &ctx.y)?;
        let energy = 0.5 * dot(&response, &response);
        let volume = -(n as f64) * nn::HALF_LN_2PI - 0.5 * log_det(&lower);
        let (a0, b0) = (s.nig_a0, s.nig_b0);
        let a = a0 + 0.5 * n as f64;
        let b = b0 + energy;
        let evidence = volume + nn::ln_gamma(a) - nn::ln_gamma(a0) + a0 * b0.ln() - a * b.ln();
        Ok(Self {
            kernel: Kernel::Standardized {
                spec,
                columns,
                polynomial,
            },
            x: ctx.x.clone(),
            lower,
            prior_mean: vec![],
            response,
            scatter: b / a,
            df: Some(2. * a),
            evidence: finite(evidence)?,
        })
    }

    pub(super) fn fit(c: &Context, s: &VisibleSpec, kernel: Kernel) -> Result<Self> {
        let n = c.outcomes.len();
        size(n, n)?;
        if let Kernel::Explicit { spec, .. } | Kernel::Standardized { spec, .. } = &kernel
            && (!positive(spec.amplitude)
                || !positive(spec.length_scale)
                || spec.noise_sd < 0.
                || !spec.noise_sd.is_finite())
        {
            return Err(invalid("invalid GP kernel parameters"));
        }
        let prior_mean = if matches!(kernel, Kernel::LinearAr { .. }) {
            s.prior_mean.clone()
        } else {
            vec![]
        };
        // Canonicalize the solve as well as the anchor set. Sorting only the
        // anchors would leave the Schur complement sensitive to roundoff.
        let mut rows = c
            .features
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let point = kernel.point(f, c.timestamps.get(i).copied().unwrap_or(0.))?;
                let y = c.outcomes[i] - dot(f, &prior_mean);
                let weight = c.rel_precision.get(i).copied().unwrap_or(1.);
                Ok((point, y, weight))
            })
            .collect::<Result<Vec<_>>>()?;
        rows.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
        });
        let k = Mat::from_fn(n, n, |i, j| {
            if j > i {
                return 0.0;
            }
            let noise = if i == j {
                kernel.noise_sd().powi(2) / rows[i].2
            } else {
                0.
            };
            kernel.covariance(&rows[i].0, &rows[j].0) + noise
        });
        let lower = if n == 0 {
            k
        } else {
            numerics::llt_lower_seq(k)?
        };
        let y: Vec<_> = rows.iter().map(|row| row.1).collect();
        let response = whiten(&lower, &y)?;
        let energy = 0.5 * dot(&response, &response);
        let volume = -(n as f64) * nn::HALF_LN_2PI - 0.5 * log_det(&lower);
        let (evidence, scatter, df) = if matches!(kernel, Kernel::Explicit { .. }) {
            (volume - energy, 1., None)
        } else {
            let (a0, b0) = (s.nig_a0, s.nig_b0);
            let a = a0 + 0.5 * n as f64;
            let b = b0 + energy;
            (
                volume + nn::ln_gamma(a) - nn::ln_gamma(a0) + a0 * b0.ln() - a * b.ln(),
                b / a,
                Some(2. * a),
            )
        };
        Ok(Self {
            kernel,
            x: rows.into_iter().map(|row| row.0).collect(),
            lower,
            prior_mean,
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
            .map(|other| self.kernel.covariance(x, other))
            .collect();
        whiten(&self.lower, &k)
    }

    fn factor(&self, points: &[Vec<f64>], white: &[Vec<f64>]) -> Result<numerics::PsdFactor> {
        let prior: Vec<_> = points
            .iter()
            .map(|x| self.scatter * self.kernel.covariance(x, x))
            .collect();
        numerics::psd_basis(
            |i, j| {
                self.scatter
                    * (self.kernel.covariance(&points[i], &points[j]) - dot(&white[i], &white[j]))
            },
            points.len(),
            Some(&prior),
        )
    }

    pub(super) fn predict(
        &self,
        queries: &[Query],
        latent: bool,
        log_weight: f64,
        pairs: usize,
    ) -> Result<(ContinuousComponent, Vec<Link>)> {
        let m = queries.len();
        size(m, self.x.len())?;
        let points = queries
            .iter()
            .map(|q| self.kernel.point(&q.features, q.timestamp))
            .collect::<Result<Vec<_>>>()?;
        let white = points
            .iter()
            .map(|x| self.cross(x))
            .collect::<Result<Vec<_>>>()?;
        let factor = self.factor(&points, &white)?.rows;
        let diag_var = if latent {
            vec![0.; m]
        } else {
            queries
                .iter()
                .map(|q| self.scatter * self.kernel.noise_sd().powi(2) / q.rel_precision)
                .collect()
        };
        let part = ContinuousComponent {
            log_weight,
            mean: white
                .iter()
                .zip(queries)
                .map(|(v, q)| dot(&q.features, &self.prior_mean) + dot(v, &self.response))
                .collect(),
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
        let chol = self.factor(&anchors, &basis)?;
        let mut links = vec![];
        for (i, x) in points.iter().enumerate() {
            let row = chol.anchor_row(|j| {
                self.scatter * (self.kernel.covariance(x, &anchors[j]) - dot(&white[i], &basis[j]))
            })?;
            let prior = self.kernel.covariance(x, x);
            let posterior = prior - dot(&white[i], &white[i]);
            let variance = if posterior > 64. * f64::EPSILON * prior {
                self.scatter * posterior
            } else {
                0.
            };
            links.push(Link::new(row, variance, 0.));
        }
        Ok((part, links))
    }

    fn anchors(&self, pairs: usize) -> Vec<Vec<f64>> {
        if let Kernel::Explicit { time: true, spec } = &self.kernel {
            let last = self.x.iter().map(|x| x[0]).reduce(f64::max).unwrap_or(0.);
            return (0..pairs)
                .map(|k| vec![last + (k + 1) as f64 * 0.5 * spec.length_scale])
                .collect();
        }
        let count = pairs.min(self.x.len());
        (0..count)
            .map(|k| self.x[k * self.x.len() / count].clone())
            .collect()
    }
}
