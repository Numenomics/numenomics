//! Constrained posterior quadrature. Nodes and importance weights are fixed
//! at conditioning time, independently of future query sets and their order.
use super::{
    Context, ContinuousComponent, Query, Result, VisibleSpec,
    bank::{dot, log_det},
    check_values, dimension, finite, invalid, nn, numerics,
    process::Link,
    size,
};
use faer::Mat;
use std::f64::consts::TAU;

#[derive(Clone, Debug)]
pub(super) enum Node {
    Ar {
        beta: Vec<f64>,
        rho: f64,
        variance: f64,
        last: f64,
        residual: f64,
    },
    Media {
        z: Vec<f64>,
        variance: f64,
    },
}

type WeightedNodes = Vec<(f64, Node)>;

fn quadrature(
    map: &[f64],
    lower: &Mat<f64>,
    pairs: usize,
    target: impl Fn(&[f64]) -> (f64, Node),
) -> Result<WeightedNodes> {
    let dim = map.len();
    let volume = dim as f64 * nn::HALF_LN_2PI - 0.5 * log_det(lower) - ((2 * pairs) as f64).ln();
    let mut nodes = Vec::with_capacity(2 * pairs);
    let mut rng = super::Substream::new(0x4c41_504c, super::PhaseDomain::Pilot, 0, 0);
    for _ in 0..pairs {
        let xi: Vec<_> = (0..dim).map(|_| rng.normal_f64()).collect();
        let delta = numerics::backsolve(lower, &xi)?;
        let log_proposal = -0.5 * dot(&xi, &xi) - volume;
        for sign in [-1., 1.] {
            let z: Vec<_> = map.iter().zip(&delta).map(|(a, b)| a + sign * b).collect();
            let (loss, node) = target(&z);
            nodes.push((finite(-loss - log_proposal)?, node));
        }
    }
    Ok(nodes)
}

struct Ar<'a> {
    c: &'a Context,
    s: &'a VisibleSpec,
    simplex: bool,
    rho_index: usize,
}

impl Ar<'_> {
    fn parameters(&self, z: &[f64]) -> (Vec<f64>, f64, f64) {
        let mut beta = z[..self.rho_index].to_vec();
        if self.simplex {
            beta.push(0.);
            let norm = nn::log_sum_exp(&beta[1..]);
            for b in &mut beta[1..] {
                *b = (*b - norm).exp();
            }
        }
        let rho = 0.2 + 0.65 * nn::sigmoid(z[self.rho_index]);
        let sd = self
            .s
            .known_noise_sd
            .unwrap_or_else(|| z[self.rho_index + 1].exp());
        (beta, rho, sd * sd)
    }

    fn objective(&self, z: &[f64]) -> (f64, Vec<f64>) {
        let (beta, rho, var) = self.parameters(z);
        let mut grad = vec![0.; z.len()];
        let mut db = vec![0.; beta.len()];
        let mut energy = 0.;
        let mut drho = 0.;
        let mut previous = 0.;
        let n = self.c.outcomes.len() as f64;
        for (i, (x, &y)) in self.c.features.iter().zip(&self.c.outcomes).enumerate() {
            let error = y - dot(x, &beta);
            if i == 0 {
                energy = (1. - rho * rho) * error * error;
                drho = -rho * error * error;
                for (g, a) in db.iter_mut().zip(x) {
                    *g = -(1. - rho * rho) * error * a;
                }
            } else {
                let v = error - rho * previous;
                energy += v * v;
                drho -= v * previous;
                for ((g, a), b) in db.iter_mut().zip(x).zip(&self.c.features[i - 1]) {
                    *g -= v * (a - rho * b);
                }
            }
            previous = error;
        }
        let mut loss = n * (nn::HALF_LN_2PI + 0.5 * var.ln()) - 0.5 * (-rho * rho).ln_1p()
            + 0.5 * energy / var;
        let free = if self.simplex { 1 } else { beta.len() };
        // A declared noise SD makes P0 relative to the innovation variance.
        // With unknown noise the AR model has an independent Gaussian prior.
        let prior_scale = if self.s.known_noise_sd.is_some() {
            var
        } else {
            1.
        };
        for i in 0..free {
            let p = self.s.prior_precision_diag.get(i).copied().unwrap_or(1.) / prior_scale;
            let e = beta[i] - self.s.prior_mean.get(i).copied().unwrap_or(0.);
            loss += nn::HALF_LN_2PI + 0.5 * (p * e * e - p.ln());
            grad[i] = db[i] / var + p * e;
        }
        if self.simplex {
            // Dirichlet(1) density times the additive log-ratio Jacobian.
            let k = (beta.len() - 1) as f64;
            loss -= nn::ln_gamma(k) + beta[1..].iter().map(|b| b.ln()).sum::<f64>();
            let avg = dot(&db[1..], &beta[1..]);
            for i in 1..self.rho_index {
                grad[i] = beta[i] * (db[i] - avg) / var + k * beta[i] - 1.;
            }
        }
        let i = self.rho_index;
        let p = nn::sigmoid(z[i]);
        loss += nn::softplus(z[i]) + nn::softplus(-z[i]);
        grad[i] = (drho / var + rho / (1. - rho * rho)) * 0.65 * p * (1. - p) + 2. * p - 1.;
        if self.s.known_noise_sd.is_none() {
            let (a, b) = (self.s.nig_a0, self.s.nig_b0);
            loss += nn::ln_gamma(a) - a * b.ln() - 2f64.ln() + 2. * a * z[i + 1] + b / var;
            grad[i + 1] = n + 2. * a - (energy + 2. * b) / var;
        }
        (loss, grad)
    }

    // Differentiate the exact score, including the stationary first row
    // and both transform Jacobians, for the observed information.
    fn derivatives(&self, z: &[f64]) -> (f64, Vec<f64>, Mat<f64>) {
        let (loss, g) = self.objective(z);
        let mut h = Mat::zeros(z.len(), z.len());
        let mut offset = z.to_vec();
        for j in 0..z.len() {
            let step = 1e-5 * (1. + z[j].abs());
            offset[j] = z[j] + step;
            let up = self.objective(&offset).1;
            offset[j] = z[j] - step;
            let down = self.objective(&offset).1;
            offset[j] = z[j];
            for i in 0..z.len() {
                h[(i, j)] = (up[i] - down[i]) / (2. * step);
            }
        }
        (loss, g, h)
    }
}

pub(super) fn ar(c: &Context, s: &VisibleSpec, simplex: bool) -> Result<WeightedNodes> {
    if c.outcomes.is_empty() || (simplex && s.feature_dim < 2) {
        return Err(invalid(
            "AR conditioning needs observations and simplex regression needs donors",
        ));
    }
    let rho_index = s.feature_dim - usize::from(simplex);
    let fit = Ar {
        c,
        s,
        simplex,
        rho_index,
    };
    let mut start = vec![0.; rho_index + 1];
    if s.known_noise_sd.is_none() {
        let ms = dot(&c.outcomes, &c.outcomes) / c.outcomes.len() as f64;
        start.push(0.5 * ms.max(1e-4).ln());
    }
    size(start.len(), start.len())?;
    let (map, lower, _) = numerics::minimize(start, 40, |z| fit.derivatives(z))?;
    let n = c.outcomes.len() - 1;
    quadrature(&map, &lower, 12, |z| {
        let (beta, rho, variance) = fit.parameters(z);
        let residual = c.outcomes[n] - dot(&c.features[n], &beta);
        let last = c.timestamps.get(n).copied().unwrap_or(n as f64);
        (
            fit.objective(z).0,
            Node::Ar {
                beta,
                rho,
                variance,
                last,
                residual,
            },
        )
    })
}

fn check_window(window: &[Vec<f64>]) -> Result<()> {
    if window.is_empty() {
        return Err(invalid("missing media lag window"));
    }
    for lag in window {
        dimension(2, lag.len())?;
        check_values(lag)?;
        if lag.iter().any(|&v| v < 0.) {
            return Err(invalid("negative media spend"));
        }
    }
    Ok(())
}

// Windows start at lag zero. Return the response and its analytic derivatives
// in the unconstrained coordinates, including normalized geometric adstock.
fn media_features(t: f64, window: &[Vec<f64>], z: &[f64]) -> (f64, [f64; 12]) {
    let mut g = [0.; 12];
    let time = t / 52.;
    let (sin, cos) = (TAU * time).sin_cos();
    g[..4].copy_from_slice(&[1., time, sin, cos]);
    let mut mu = dot(&z[..4], &g[..4]);
    for j in 0..2 {
        let decay = nn::sigmoid(z[6 + j]);
        let slope = (0.3 * z[10 + j]).exp();
        let (mut value, mut mass, mut dv, mut dm) = (0., 0., 0., 0.);
        for lag in window.iter().rev() {
            dv = value + decay * dv;
            dm = mass + decay * dm;
            value = lag[j] + decay * value;
            mass = 1. + decay * mass;
        }
        if value == 0. {
            continue;
        }
        let logit = slope * ((value / mass).ln() - 0.4 * z[8 + j]);
        let hill = nn::sigmoid(logit);
        let effect = (0.4 * z[4 + j]).exp() * hill;
        let derivative = effect * (1. - hill);
        mu += effect;
        g[4 + j] = 0.4 * effect;
        g[6 + j] = derivative * slope * (dv / value - dm / mass) * decay * (1. - decay);
        g[8 + j] = -0.4 * derivative * slope;
        g[10 + j] = 0.3 * derivative * logit;
    }
    (mu, g)
}

fn media_objective(c: &Context, z: &[f64], var: f64) -> (f64, Vec<f64>, Mat<f64>) {
    let mut h = Mat::zeros(12, 12);
    let mut g = vec![0.; 12];
    let mut loss = 0.;
    for i in 0..12 {
        if i == 6 || i == 7 {
            let p = nn::sigmoid(z[i]);
            loss += 2. * (nn::softplus(z[i]) + nn::softplus(-z[i])) - 6f64.ln();
            g[i] = 4. * p - 2.;
            h[(i, i)] = 4. * p * (1. - p);
        } else {
            loss += nn::HALF_LN_2PI + 0.5 * z[i] * z[i];
            g[i] = z[i];
            h[(i, i)] = 1.;
        }
    }
    for (i, (window, &y)) in c.lag_windows.iter().zip(&c.outcomes).enumerate() {
        let t = c.timestamps.get(i).copied().unwrap_or(i as f64);
        let (mu, jac) = media_features(t, window, z);
        let e = mu - y;
        loss += nn::HALF_LN_2PI + var.ln().midpoint(e * e / var);
        for j in 0..12 {
            g[j] += e * jac[j] / var;
            for k in 0..=j {
                h[(j, k)] += jac[j] * jac[k] / var;
            }
        }
    }
    (loss, g, h)
}

pub(super) fn media(c: &Context, s: &VisibleSpec) -> Result<WeightedNodes> {
    dimension(c.outcomes.len(), c.lag_windows.len())?;
    for w in &c.lag_windows {
        check_window(w)?;
    }
    let variance = s.known_noise_sd.map_or(s.nig_b0 / s.nig_a0, |sd| sd * sd);
    let (map, lower, _) =
        numerics::minimize(vec![0.; 12], 50, |z| media_objective(c, z, variance))?;
    quadrature(&map, &lower, 16, |z| {
        (
            media_objective(c, z, variance).0,
            Node::Media {
                z: z.to_vec(),
                variance,
            },
        )
    })
}

impl Node {
    pub(super) fn predict(
        &self,
        queries: &[Query],
        latent: bool,
        log_weight: f64,
        pairs: usize,
    ) -> Result<(ContinuousComponent, Vec<Link>)> {
        let m = queries.len();
        let mut part = ContinuousComponent {
            log_weight,
            mean: vec![],
            factor: vec![vec![]; m],
            diag_var: vec![0.; m],
            df: None,
        };
        let mut links = vec![Link::default(); m];
        match *self {
            Self::Ar {
                ref beta,
                rho,
                variance,
                last,
                residual,
            } => {
                let leads: Vec<_> = queries
                    .iter()
                    .map(|q| (q.timestamp - last).max(1.))
                    .collect();
                for (q, &lead) in queries.iter().zip(&leads) {
                    part.mean
                        .push(dot(&q.features, beta) + rho.powf(lead) * residual);
                }
                if !latent {
                    let cov = |a: f64, b: f64| {
                        variance * rho.powf((a - b).abs()) * (1. - rho.powf(2. * a.min(b)))
                            / (1. - rho * rho)
                    };
                    part.factor = numerics::psd_factor(|i, j| cov(leads[i], leads[j]), m)?;
                    // C = variance B^-1 B^-T and ||B|| <= 1 + |rho| on
                    // every chronological prefix. Reserve delta I only for
                    // dyadic emissions and project the PSD remainder onto
                    // leads 1..=pairs, regardless of which leads were asked for.
                    let delta = variance / (1. + rho.abs()).powi(2);
                    let shared = |a: f64, b: f64| {
                        cov(a, b)
                            - if a.to_bits() == b.to_bits() {
                                delta
                            } else {
                                0.
                            }
                    };
                    let anchor = |i: usize| (i + 1) as f64;
                    let lower =
                        numerics::psd_basis(|i, j| shared(anchor(i), anchor(j)), pairs, None)?;
                    for (link, &lead) in links.iter_mut().zip(&leads) {
                        let row = lower.anchor_row(|j| shared(lead, anchor(j)))?;
                        *link = Link::new(row, cov(lead, lead), delta);
                    }
                }
            }
            Self::Media { ref z, variance } => {
                for q in queries {
                    check_window(&q.lag_windows)?;
                    let (base, base_grad) = media_features(q.timestamp, &q.lag_windows, z);
                    part.mean.push(if latent {
                        check_window(&q.policy_lag_windows)?;
                        dimension(q.lag_windows.len(), q.policy_lag_windows.len())?;
                        let (_, policy_grad) =
                            media_features(q.timestamp, &q.policy_lag_windows, z);
                        // d mu/d log b_j = b_j Hill_j. Subtract channel effects
                        // directly to avoid cancellation by a large baseline.
                        (policy_grad[4] - base_grad[4] + policy_grad[5] - base_grad[5]) / 0.4
                    } else {
                        base
                    });
                }
                if !latent {
                    part.diag_var.fill(variance);
                }
            }
        }
        Ok((part, links))
    }
}
