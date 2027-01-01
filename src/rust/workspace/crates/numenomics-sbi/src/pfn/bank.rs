//! Context-only conjugate updates, fixed working regressions and signed nodes.
use super::{
    BankCandidate, Context, ContinuousComponent, GATE_WIDTH, HEAD_WIDTH, Query, ResponseKind,
    ResponseScale, Result, VisibleSpec, attention_keys, check_values, dimension, finite,
    gp::Column, invalid, numerical, numerics, positive, size,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::linalg::qr::no_pivoting::solve::{solve_lstsq_in_place, solve_lstsq_in_place_scratch};
use faer::{Mat, Par, Spec};
use numenomics_core::simd::dot;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp, sigmoid, softplus};

pub(super) fn norm2(x: &[f64]) -> f64 {
    dot(x, x)
}

fn validate_row(x: &[f64], d: usize, w: f64) -> Result<()> {
    dimension(d, x.len())?;
    check_values(x)?;
    if !positive(w) {
        return Err(invalid("expected a positive relative precision"));
    }
    Ok(())
}

pub(super) fn check_context(c: &Context, d: usize) -> Result<()> {
    if d == 0 {
        return Err(invalid("empty feature vector"));
    }
    let n = c.outcomes.len();
    size(d, d)?;
    size(n, d)?;
    dimension(n, c.features.len())?;
    for len in [
        c.rel_precision.len(),
        c.group_ids.len(),
        c.timestamps.len(),
        c.lag_windows.len(),
    ] {
        if len != 0 {
            dimension(n, len)?;
        }
    }
    check_values(&c.timestamps)?;
    for lag in c.lag_windows.iter().flatten() {
        check_values(lag)?;
    }
    for (i, f) in c.features.iter().enumerate() {
        validate_row(f, d, c.rel_precision.get(i).copied().unwrap_or(1.))?;
    }
    Ok(())
}

pub(super) fn check_queries(queries: &[Query], d: usize) -> Result<()> {
    if queries.is_empty() {
        return Err(invalid("empty query block"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for q in queries {
        validate_row(&q.features, d, q.rel_precision)?;
        finite(q.timestamp)?;
        for lag in q.lag_windows.iter().chain(&q.policy_lag_windows) {
            check_values(lag)?;
        }
        if q.event_id.is_some_and(|id| !ids.insert(id)) {
            return Err(invalid(
                "deduplicate references to the same event before prediction",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Prior {
    mean: Vec<f64>,
    precision: Mat<f64>,
    lower: Mat<f64>,
    a: f64,
    b: f64,
    noise: Option<f64>,
}

impl Prior {
    fn energy(&self, beta: &[f64]) -> f64 {
        let delta: Vec<_> = beta.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        (0..delta.len())
            .map(|i| {
                (i..delta.len())
                    .map(|j| self.lower[(j, i)] * delta[j])
                    .sum::<f64>()
                    .powi(2)
            })
            .sum()
    }

    fn new(s: &VisibleSpec, h: &BankCandidate) -> Result<Self> {
        let d = s.feature_dim;
        let mut mean = if h.prior_mean.is_empty() {
            s.prior_mean.clone()
        } else {
            h.prior_mean.clone()
        };
        if mean.is_empty() {
            mean.resize(d, 0.);
        }
        dimension(d, mean.len())?;
        check_values(&mean)?;
        let diag = if h.prior_precision_diag.is_empty() {
            &s.prior_precision_diag
        } else {
            &h.prior_precision_diag
        };
        if !diag.is_empty() {
            dimension(d, diag.len())?;
            if !diag.iter().copied().all(positive) {
                return Err(invalid("invalid diagonal prior precision"));
            }
        }
        let full = h.prior_precision_full.as_ref().or({
            if h.prior_precision_diag.is_empty() {
                s.prior_precision_full.as_ref()
            } else {
                None
            }
        });
        let precision = if let Some(mat) = full {
            dimension(d, mat.len())?;
            for row in mat {
                dimension(d, row.len())?;
                check_values(row)?;
            }
            for (i, row) in mat.iter().enumerate() {
                if (0..i).any(|j| (row[j] - mat[j][i]).abs() > 0.) {
                    return Err(invalid("asymmetric precision"));
                }
            }
            Mat::from_fn(d, d, |i, j| mat[i][j])
        } else {
            Mat::from_fn(d, d, |i, j| {
                if i == j {
                    diag.get(i).copied().unwrap_or(1.)
                } else {
                    0.
                }
            })
        };
        let lower = numerics::llt_lower_seq(precision.clone())
            .map_err(|_| invalid("prior precision must be SPD"))?;
        let a = h.nig_a0.unwrap_or(s.nig_a0);
        let b = h.nig_b0.unwrap_or(s.nig_b0);
        let noise = h.known_noise_sd.or(s.known_noise_sd);
        if !positive(a)
            || !positive(b)
            || noise.is_some_and(|sd| !positive(sd * sd) || sd <= 0.)
            || !positive(h.prior_weight)
        {
            return Err(invalid("invalid visible prior hyperparameters"));
        }
        check_values(&h.warp_params)?;
        Ok(Self {
            mean,
            precision,
            lower,
            a,
            b,
            noise,
        })
    }
}

pub(super) fn prior_factor(s: &VisibleSpec) -> Result<Mat<f64>> {
    let h = BankCandidate {
        prior_weight: 1.,
        ..BankCandidate::default()
    };
    Ok(Prior::new(s, &h)?.lower)
}

/// Relative Student scale. Context and arbitrary future rows go through
/// exactly the same map, including the precision normalization in evidence.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NoiseScale {
    log_base: f64,
    shape: Option<(Column, f64, f64)>,
}

impl NoiseScale {
    pub(super) fn bank(columns: &[Column]) -> Vec<Self> {
        let mut scales = vec![];
        for base in [0.35_f64, 1., 2.5] {
            let log_base = base.ln();
            scales.push(Self {
                log_base,
                shape: None,
            });
            for &column in columns.iter().take(8) {
                for (b, d) in [(-0.8, 0.), (0.8, 0.), (-0.5, 0.4), (0., 0.4), (0.5, 0.4)] {
                    scales.push(Self {
                        log_base,
                        shape: Some((column, b, d)),
                    });
                }
            }
        }
        scales
    }

    fn precision(self, x: &[f64], weight: f64) -> f64 {
        let mut log_scale = self.log_base;
        if let Some((column, b, d)) = self.shape {
            let z = 3. * (column.value(x) / 3.).tanh();
            log_scale += b * z + d * (z * z - 1.);
        }
        weight * (-2. * log_scale).exp()
    }
}

#[derive(Clone, Debug)]
struct Row {
    x: Vec<f64>,
    y: f64,
    weight: f64,
    group: u64,
    time: f64,
    white: Vec<f64>,
    leverage: f64,
    residual: f64,
    innovation: f64,
}

fn context_rows(c: &Context, h: &BankCandidate, d: usize, noise: NoiseScale) -> Result<Vec<Row>> {
    let n = c.outcomes.len();
    dimension(n, h.context_features.len())?;
    if !h.context_rel_precision.is_empty() {
        dimension(n, h.context_rel_precision.len())?;
    }
    let mut rows = Vec::with_capacity(n);
    for (i, x) in h.context_features.iter().enumerate() {
        let weight = h
            .context_rel_precision
            .get(i)
            .or_else(|| c.rel_precision.get(i))
            .copied()
            .unwrap_or(1.);
        validate_row(x, d, weight)?;
        let weight = noise.precision(x, weight);
        rows.push(Row {
            x: x.clone(),
            y: c.outcomes[i],
            weight,
            group: c.group_ids.get(i).copied().unwrap_or(0),
            time: c.timestamps.get(i).copied().unwrap_or(0.),
            white: Vec::new(),
            leverage: 0.,
            residual: 0.,
            innovation: 0.,
        });
    }
    rows.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.weight.total_cmp(&b.weight))
            .then_with(|| a.group.cmp(&b.group))
    });
    Ok(rows)
}

pub(super) fn log_det(lower: &Mat<f64>) -> f64 {
    2. * (0..lower.nrows())
        .map(|i| lower[(i, i)].abs().ln())
        .sum::<f64>()
}

// Solve for the *change* from the prior mean. For near-collinear designs
// factor [L0^T; sqrt(W) F] directly instead of adding a numerical ridge.
fn solve(prior: &Prior, rows: &[Row], working: &[(f64, f64)]) -> Result<(Vec<f64>, Mat<f64>)> {
    let d = prior.mean.len();
    let mut p = prior.precision.clone();
    let mut rhs = vec![0.0; d];
    for (row, &(z, w)) in rows.iter().zip(working) {
        if !positive(w) || !z.is_finite() {
            return Err(numerical());
        }
        let innovation = z - dot(&prior.mean, &row.x);
        for (i, &x) in row.x.iter().enumerate() {
            rhs[i] += w * x * innovation;
            for j in 0..=i {
                p[(i, j)] += w * x * row.x[j];
            }
        }
    }
    let largest = (0..d).map(|i| p[(i, i)]).fold(0., f64::max);
    finite(largest)?;
    let conditioned = numerics::llt_lower_seq(p)
        .ok()
        .filter(|lower| (0..d).all(|i| lower[(i, i)].powi(2) > largest * 1e-10));
    let (shift, lower) = if let Some(lower) = conditioned {
        let sol = numerics::llt_solve_seq(&lower, &rhs)?;
        (sol, lower)
    } else {
        size(d + rows.len(), d)?;
        let augmented = Mat::from_fn(d + rows.len(), d, |i, j| {
            if i < d {
                if i <= j { prior.lower[(j, i)] } else { 0. }
            } else {
                working[i - d].1.sqrt() * rows[i - d].x[j]
            }
        });
        let response = Mat::from_fn(d + rows.len(), 1, |i, _| {
            if i < d {
                0.
            } else {
                let (z, w) = working[i - d];
                w.sqrt() * (z - dot(&prior.mean, &rows[i - d].x))
            }
        });
        let mut augmented = augmented;
        let (m, n) = augmented.shape();
        let bs = recommended_block_size::<f64>(m, n).max(1);
        let mut q_coeff = Mat::<f64>::zeros(bs, d);
        let qr_req = qr_in_place_scratch::<f64>(m, n, bs, Par::Seq, Spec::default());
        let lstsq_req = solve_lstsq_in_place_scratch::<f64>(m, n, bs, 1, Par::Seq);
        let mut mem = MemBuffer::new(qr_req.or(lstsq_req));
        qr_in_place(
            augmented.as_mut(),
            q_coeff.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        );
        let lower = Mat::from_fn(d, d, |i, j| {
            if i >= j {
                augmented[(j, i)] * augmented[(j, j)].signum()
            } else {
                0.
            }
        });
        if (0..d).any(|i| lower[(i, i)] <= largest.sqrt() * f64::EPSILON) {
            return Err(numerical());
        }
        let mut sol_mat = response;
        solve_lstsq_in_place(
            augmented.as_ref(),
            q_coeff.as_ref(),
            augmented.as_ref().subrows(0, d),
            sol_mat.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        let sol: Vec<f64> = (0..d).map(|i| sol_mat[(i, 0)]).collect();
        (sol, lower)
    };
    let mean: Vec<_> = (0..d).map(|i| prior.mean[i] + shift[i]).collect();
    check_values(&mean)?;
    finite(log_det(&lower))?;
    Ok((mean, lower))
}

pub(super) fn whiten(lower: &Mat<f64>, x: &[f64]) -> Result<Vec<f64>> {
    let mut v = x.to_vec();
    for i in 0..v.len() {
        let mut sum = v[i];
        for j in 0..i {
            sum -= lower[(i, j)] * v[j];
        }
        v[i] = finite(sum / lower[(i, i)])?;
    }
    Ok(v)
}

/// A Gaussian (no degrees of freedom) or Student predictive scale in raw units.
/// For Bernoulli these are working Gaussian parameters on the logit scale.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticPrediction {
    pub location: f64,
    pub scale: f64,
    pub degrees_of_freedom: Option<f64>,
    pub variance: Option<f64>,
    pub whitened: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct BankPosterior {
    pub mean: Vec<f64>,
    pub shape: f64,
    pub scale: f64,
    pub log_evidence: f64,
    pub known_noise_sd: Option<f64>,
    lower: Mat<f64>,
    rows: Vec<Row>,
    robust: Vec<f64>,
    directions: Vec<Vec<f64>>,
    pub(super) candidate: BankCandidate,
    pub(super) states: usize,
    pub(super) student_nu: Option<f64>,
    noise: NoiseScale,
    raw_groups: bool,
    token: [f64; GATE_WIDTH],
}

fn principal_axes(rows: &[Row], d: usize, rank: usize) -> Result<Vec<Vec<f64>>> {
    if rank == 0 {
        return Ok(vec![]);
    }
    if rank >= d || rows.is_empty() {
        return Ok((0..d.min(rank))
            .map(|k| (0..d).map(|i| f64::from(i == k)).collect())
            .collect());
    }
    let gram = Mat::from_fn(d, d, |i, j| {
        if j > i {
            return 0.0;
        }
        rows.iter()
            .map(|r| r.weight * r.white[i] * r.white[j])
            .sum::<f64>()
    });
    let (_, eig_u) = numerics::self_adjoint_eigen_seq(&gram)?;
    // faer returns ascending eigenvalues. Fix the sign using the largest
    // absolute coordinate, with the highest index breaking ties.
    let mut axes = Vec::with_capacity(rank);
    for k in (d - rank..d).rev() {
        let mut axis: Vec<_> = (0..d).map(|i| eig_u[(i, k)]).collect();
        let pivot = axis
            .iter()
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .copied()
            .ok_or_else(numerical)?;
        for v in &mut axis {
            *v *= pivot.signum();
        }
        check_values(&axis)?;
        axes.push(axis);
    }
    Ok(axes)
}

fn directions(rows: &[Row], d: usize, pairs: usize) -> Result<Vec<Vec<f64>>> {
    if pairs == 0 {
        return Ok(vec![]);
    }
    let rotation = numerics::frame(pairs, d)?;
    if pairs >= d {
        return Ok(rotation);
    }
    let axes = principal_axes(rows, d, pairs)?;
    Ok(rotation
        .iter()
        .map(|row| {
            (0..d)
                .map(|j| row.iter().zip(&axes).map(|(x, a)| x * a[j]).sum())
                .collect()
        })
        .collect())
}

// Exact likelihood derivatives. For Student errors the observed curvature
// can be negative, so only the optimization step is damped.
fn laplace_fit(
    prior: &Prior,
    rows: &mut [Row],
    student: Option<f64>,
) -> Result<(Vec<f64>, Mat<f64>, f64)> {
    let initial = if student.is_some() {
        let working: Vec<_> = rows.iter().map(|r| (r.y, r.weight)).collect();
        solve(prior, rows, &working)?.0
    } else {
        prior.mean.clone()
    };
    let objective = |beta: &[f64]| {
        let delta: Vec<_> = beta.iter().zip(&prior.mean).map(|(x, m)| x - m).collect();
        let mut h = prior.precision.clone();
        let mut grad: Vec<f64> = (0..beta.len())
            .map(|i| delta.iter().enumerate().map(|(j, d)| h[(i, j)] * d).sum())
            .collect();
        let mut loss = 0.5 * dot(&delta, &grad);
        for r in rows.iter() {
            let eta = dot(&r.x, beta);
            let (slope, curvature) = if let Some(nu) = student {
                let e = eta - r.y;
                let u = r.weight * e * e;
                let k = (nu + 1.) * r.weight / (nu + u);
                loss += nu.midpoint(1.) * (u / nu).ln_1p();
                (k * e, k * (nu - u) / (nu + u))
            } else {
                let p = sigmoid(eta);
                loss += r.weight * softplus(if r.y > 0. { -eta } else { eta });
                (r.weight * (p - r.y), r.weight * p * (1. - p))
            };
            for (i, &x) in r.x.iter().enumerate() {
                grad[i] += slope * x;
                for j in 0..=i {
                    h[(i, j)] += curvature * x * r.x[j];
                }
            }
        }
        (loss, grad, h)
    };
    let (mean, lower, loss) =
        numerics::minimize(initial, if student.is_some() { 50 } else { 15 }, objective)?;
    let mut evidence = 0.5 * (log_det(&prior.lower) - log_det(&lower)) - loss;
    if let Some(nu) = student {
        evidence += rows.len() as f64
            * (lgamma(nu.midpoint(1.)) - lgamma(0.5 * nu) - 0.5 * (nu * std::f64::consts::PI).ln())
            + 0.5 * rows.iter().map(|r| r.weight.ln()).sum::<f64>();
    } else {
        for row in rows {
            let p = sigmoid(dot(&row.x, &mean));
            row.weight *= (p * (1. - p)).max(1e-12);
        }
    }
    Ok((mean, lower, finite(evidence)?))
}

fn robust_fit(prior: &Prior, rows: &[Row], initial: &[f64], variance: f64) -> Result<Vec<f64>> {
    let mut mean = initial.to_vec();
    // Two fixed Student-t(4) working-precision steps. The common variance
    // cancels against the coefficient prior when expressed as relative weights.
    for _ in 0..2 {
        let working: Vec<_> = rows
            .iter()
            .map(|r| {
                let error = r.y - dot(&r.x, &mean);
                (
                    r.y,
                    r.weight * 5. / (4. + r.weight * error.powi(2) / variance),
                )
            })
            .collect();
        mean = solve(prior, rows, &working)?.0;
    }
    Ok(mean)
}

impl BankPosterior {
    pub(super) fn fit(
        c: &Context,
        s: &VisibleSpec,
        h: BankCandidate,
        states: usize,
        scale: ResponseScale,
        noise_scale: NoiseScale,
        raw_groups: bool,
    ) -> Result<Self> {
        let prior = Prior::new(s, &h)?;
        let mut rows = context_rows(c, &h, s.feature_dim, noise_scale)?;
        let binary = s.response_kind == ResponseKind::Bernoulli;
        let (mean, lower, laplace) = if binary || s.student_nu.is_some() {
            let (mean, lower, evidence) = laplace_fit(&prior, &mut rows, s.student_nu)?;
            (mean, lower, Some(evidence))
        } else {
            let obs: Vec<_> = rows.iter().map(|r| (r.y, r.weight)).collect();
            let (mean, lower) = solve(&prior, &rows, &obs)?;
            (mean, lower, None)
        };
        let n = rows.len() as f64;
        let shape = prior.a + 0.5 * n;
        let log_ratio = log_det(&lower) - log_det(&prior.lower);
        let mut energy = prior.energy(&mean);
        for row in &mut rows {
            row.white = whiten(&lower, &row.x)?;
            row.leverage = finite(row.weight * norm2(&row.white))?;
            let eta = dot(&row.x, &mean);
            row.residual = row.y - if binary { sigmoid(eta) } else { eta };
            row.innovation = row.y - dot(&row.x, &prior.mean);
            energy += row.weight * row.residual.powi(2);
        }
        let b = finite(prior.b + 0.5 * energy)?;
        let volume = 0.5 * (rows.iter().map(|r| r.weight.ln()).sum::<f64>() - log_ratio);
        let log_evidence = finite(if let Some(evidence) = laplace {
            evidence
        } else if rows.is_empty() {
            0.
        } else if let Some(sd) = prior.noise {
            volume - n * (HALF_LN_2PI + sd.ln()) - 0.5 * energy / sd.powi(2)
        } else {
            volume - n * HALF_LN_2PI + lgamma(shape) - lgamma(prior.a) + prior.a * prior.b.ln()
                - shape * b.ln()
        })?;
        let noise = if laplace.is_some() {
            Some(1.)
        } else {
            prior.noise
        };
        let variance = noise.map_or(b / shape, |sd| sd * sd);
        if !positive(variance) {
            return Err(numerical());
        }
        let robust = if laplace.is_some() || rows.is_empty() {
            mean.clone()
        } else {
            robust_fit(&prior, &rows, &mean, variance)?
        };
        let directions = directions(&rows, s.feature_dim, states / 2)?;
        let residuals: Vec<_> = rows
            .iter()
            .map(|r| r.weight.sqrt() * r.residual / variance.sqrt())
            .collect();
        let count = n.max(1.);
        let token = [
            n.ln_1p(),
            s.feature_dim as f64,
            log_ratio,
            if binary || n == 0. {
                0.
            } else {
                log_evidence / count + scale.scale.ln()
            },
            shape.ln(),
            // Binary measurement variance is fixed in working units. Retain
            // the signed success imbalance here so the gate can orient its
            // posterior weights even on a one-observation context.
            if binary {
                rows.iter().map(|r| 2. * r.y - 1.).sum::<f64>() / count
            } else {
                variance.ln() - 2. * scale.scale.ln()
            },
            residuals.iter().map(|v| v.abs()).sum::<f64>() / count,
            (norm2(&residuals) / count).sqrt(),
            rows.iter().map(|r| r.leverage).fold(0., f64::max),
            residuals.iter().filter(|v| v.abs() > 2.).count() as f64 / count,
            h.prior_weight.ln(),
            h.warp_params.first().copied().unwrap_or(0.),
            h.warp_params.get(1).copied().unwrap_or(0.),
            0.,
            0.,
            f64::from(binary),
        ];
        check_values(&token)?;
        Ok(Self {
            mean,
            shape,
            scale: b,
            known_noise_sd: noise,
            log_evidence,
            lower,
            rows,
            robust,
            directions,
            candidate: h,
            states,
            student_nu: s.student_nu,
            noise: noise_scale,
            raw_groups,
            token,
        })
    }

    fn variance(&self) -> Option<f64> {
        self.known_noise_sd
            .map(|sd| sd * sd)
            .or_else(|| (self.shape > 1.).then_some(self.scale / (self.shape - 1.)))
    }

    /// # Errors
    /// Requires a valid feature row and positive future measurement precision.
    pub fn predictive(&self, x: &[f64], weight: f64) -> Result<AnalyticPrediction> {
        dimension(self.mean.len(), x.len())?;
        self.predictive_at(x, self.noise.precision(x, weight))
    }

    fn predictive_at(&self, x: &[f64], weight: f64) -> Result<AnalyticPrediction> {
        validate_row(x, self.mean.len(), weight)?;
        let whitened = whiten(&self.lower, x)?;
        let factor = 1. / weight + norm2(&whitened);
        let sigma2 = self
            .known_noise_sd
            .map_or(self.scale / self.shape, |sd| sd * sd);
        let scale = finite((factor * sigma2).sqrt())?;
        if !positive(scale) {
            return Err(numerical());
        }
        Ok(AnalyticPrediction {
            location: finite(dot(&self.mean, x))?,
            scale,
            degrees_of_freedom: self.known_noise_sd.is_none().then_some(2. * self.shape),
            variance: self.variance().map(|k| finite(k * factor)).transpose()?,
            whitened,
        })
    }

    pub(super) fn gate(&self, r: usize) -> ([f64; GATE_WIDTH], f64) {
        let mut token = self.token;
        token[13] = (r / 2) as f64;
        token[14] = if self.states == 1 {
            0.
        } else if r.is_multiple_of(2) {
            -1.
        } else {
            1.
        };
        (
            token,
            self.log_evidence + self.candidate.prior_weight.ln() - (self.states as f64).ln(),
        )
    }
}

#[derive(Debug)]
pub(super) struct Projection {
    location: f64,
    factors: Vec<f64>,
    pub(super) innovation_sd: f64,
    features: [f64; HEAD_WIDTH - GATE_WIDTH],
    pub(super) omitted: f64,
}

impl Projection {
    pub(super) fn structured(location: f64, factors: Vec<f64>, innovation_sd: f64) -> Self {
        let mut features = [0.; HEAD_WIDTH - GATE_WIDTH];
        features[0] = location;
        features[2] = innovation_sd.max(1e-12).ln();
        features[3] = norm2(&factors);
        Self {
            location,
            factors,
            innovation_sd,
            features,
            omitted: 0.,
        }
    }

    /// Keep a shared shift for each sign pair, adjusting the common
    /// intercept to integrate the total posterior logit variance.
    pub(super) fn logit_correction(&self) -> f64 {
        let variance = self.features[3];
        let target = self.location / (1. + std::f64::consts::PI * variance / 8.).sqrt();
        if self.factors.is_empty() {
            return target - self.location;
        }
        let mut center = target;
        for _ in 0..8 {
            let mut error = 0.;
            let mut derivative = 0.;
            for &v in &self.factors {
                for shift in [-v, v] {
                    let p = sigmoid(center + shift);
                    error += p - sigmoid(target);
                    derivative += p * (1. - p);
                }
            }
            if error.abs() < 1e-13 || derivative < 1e-15 {
                break;
            }
            center -= (error / derivative).clamp(-4., 4.);
        }
        center - self.location
    }

    pub(super) fn node(&self, gate: &[f64; GATE_WIDTH], r: usize) -> ([f64; HEAD_WIDTH], f64) {
        let shift = gate[14] * self.factors.get(r / 2).copied().unwrap_or(0.);
        let mut token = [0.; HEAD_WIDTH];
        token[..GATE_WIDTH].copy_from_slice(gate);
        token[GATE_WIDTH..].copy_from_slice(&self.features);
        token[GATE_WIDTH + 1] = self.location + shift;
        (token, self.location + shift)
    }
}

impl BankPosterior {
    fn design<'a>(&'a self, queries: &'a [Query], j: usize) -> Result<(&'a [f64], f64)> {
        let q = &queries[j];
        let h = &self.candidate;
        if !h.query_features.is_empty() {
            dimension(queries.len(), h.query_features.len())?;
        }
        if !h.query_rel_precision.is_empty() {
            dimension(queries.len(), h.query_rel_precision.len())?;
        }
        let x = h.query_features.get(j).unwrap_or(&q.features);
        let w = h
            .query_rel_precision
            .get(j)
            .copied()
            .unwrap_or(q.rel_precision);
        dimension(self.mean.len(), x.len())?;
        Ok((x, self.noise.precision(x, w)))
    }

    pub(super) fn component(
        &self,
        queries: &[Query],
        latent: bool,
        log_weight: f64,
    ) -> Result<ContinuousComponent> {
        size(queries.len(), self.mean.len())?;
        let scatter = self
            .known_noise_sd
            .map_or(self.scale / self.shape, |v| v * v);
        let mut part = ContinuousComponent {
            log_weight,
            mean: vec![],
            factor: vec![],
            diag_var: vec![],
            df: self.known_noise_sd.is_none().then_some(2. * self.shape),
        };
        for j in 0..queries.len() {
            let (x, w) = self.design(queries, j)?;
            let pred = self.predictive_at(x, w)?;
            part.mean.push(pred.location);
            part.factor
                .push(pred.whitened.iter().map(|v| v * scatter.sqrt()).collect());
            part.diag_var.push(if latent { 0. } else { scatter / w });
        }
        Ok(part)
    }

    #[cfg(test)]
    pub(super) fn project(
        &self,
        queries: &[Query],
        j: usize,
        ctx_scale: ResponseScale,
        q_scale: ResponseScale,
        latent: bool,
    ) -> Result<Projection> {
        self.project_with_features(queries, j, ctx_scale, q_scale, latent, true)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn project_with_features(
        &self,
        queries: &[Query],
        j: usize,
        ctx_scale: ResponseScale,
        q_scale: ResponseScale,
        latent: bool,
        needs_features: bool,
    ) -> Result<Projection> {
        let q = &queries[j];
        let (x, w) = self.design(queries, j)?;
        let prediction = self.predictive_at(x, w)?;
        let u = &prediction.whitened;
        // A finite context-only gate cannot dedicate a state axis to every
        // future ID. Integrate its independent prior into this emission.
        let unseen = self.raw_groups && x[x.len() - 1] > 0.;
        let shared = &u[..u.len() - usize::from(unseen)];
        let mut factors: Vec<_> = self
            .directions
            .iter()
            .map(|axis| dot(shared, axis))
            .collect();
        let omitted = if !unseen && self.directions.len() >= u.len() {
            0.
        } else {
            (norm2(u) - norm2(&factors)).max(0.)
        };
        // At infinite Student variance use the predictive scale as the baseline.
        let kappa = self.variance().unwrap_or(self.scale / self.shape);
        for f in &mut factors {
            *f *= (kappa * (self.states / 2) as f64).sqrt() / q_scale.scale;
        }
        let raw_var = if latent {
            kappa * omitted
        } else {
            kappa * (1. / w + omitted)
        };
        let innovation_sd = raw_var.sqrt() / q_scale.scale;
        if !innovation_sd.is_finite() {
            return Err(numerical());
        }
        let location = q_scale.standardize(prediction.location)?;
        let features = if needs_features {
            let mut signed = 0.;
            let mut logits = Vec::with_capacity(self.rows.len());
            let mut group_count = 0.;
            let mut group_weight = 0.;
            let mut group_sum = 0.;
            // The group random-intercept working prior has variance kappa.
            for i in attention_keys(j, self.rows.len(), queries.len()) {
                let row = &self.rows[i];
                let distance = u
                    .iter()
                    .zip(&row.white)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
                let same = row.group == q.group_id;
                let score = 0.5 * (row.weight.ln() - distance) + f64::from(same)
                    - 0.05 * (row.time - q.timestamp).abs();
                logits.push(finite(score)?);
                signed += row.weight * dot(u, &row.white) * row.innovation;
                if same {
                    group_count += 1.;
                    group_weight += row.weight;
                    group_sum += row.weight * row.residual;
                }
            }
            let mut local = [0.; 4];
            if !logits.is_empty() {
                let normalizer = log_sum_exp(&logits);
                for i in attention_keys(j, self.rows.len(), queries.len()) {
                    let row = &self.rows[i];
                    let p = (logits[i] - normalizer).exp();
                    let e = row.residual / ctx_scale.scale;
                    for (v, value) in local.iter_mut().zip([e, e.abs(), e * e, row.leverage]) {
                        *v += p * value;
                    }
                }
            }
            let f = [
                location,
                0.,
                innovation_sd.max(1e-12).ln(),
                norm2(u),
                omitted,
                local[0],
                local[1],
                local[2],
                local[3],
                f64::ln_1p(group_count),
                group_weight / (1. + group_weight),
                group_sum / (1. + group_weight) / ctx_scale.scale,
                self.rows.last().map_or(0., |row| q.timestamp - row.time),
                signed / q_scale.scale,
                (dot(x, &self.robust) - prediction.location) / q_scale.scale,
                if latent {
                    0.
                } else {
                    (kappa / (1. + group_weight)).sqrt() / ctx_scale.scale
                },
            ];
            check_values(&f)?;
            f
        } else {
            let mut f = [0.; HEAD_WIDTH - GATE_WIDTH];
            f[0] = location;
            f[2] = innovation_sd.max(1e-12).ln();
            f[3] = norm2(u);
            f
        };
        check_values(&factors)?;
        Ok(Projection {
            location,
            factors,
            innovation_sd,
            features,
            omitted,
        })
    }
}
