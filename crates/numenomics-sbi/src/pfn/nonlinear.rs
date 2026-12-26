//! Constrained posterior quadrature. Nodes and importance weights are fixed
//! at conditioning time, independently of future query sets and their order.
use super::{
    Context, ContinuousComponent, Query, Result, VisibleSpec,
    bank::{dot, log_det},
    check_values, dimension, finite, invalid, nn, numerics,
    process::Link,
    size,
};
use faer::{Accum, Mat, Par};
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

/// Precomputed exact sufficient statistics for stationary AR(1) regression energy:
/// `E(beta, rho) = Q0(beta) - 2 * rho * Q1(beta) + rho^2 * Q2(beta)`, where
/// `Qk(beta) = beta^T Ak beta - 2 * bk^T beta + ck` with symmetric `d x d` `Ak`.
struct Ar<'a> {
    s: &'a VisibleSpec,
    n: f64,
    d: usize,
    simplex: bool,
    rho_index: usize,
    a0: Vec<f64>,
    b0: Vec<f64>,
    c0: f64,
    a1: Vec<f64>,
    b1: Vec<f64>,
    c1: f64,
    a2: Vec<f64>,
    b2: Vec<f64>,
    c2: f64,
    prior_prec: Vec<f64>,
    prior_mean: Vec<f64>,
    prior_const: f64,
    nig_const: f64,
}

impl<'a> Ar<'a> {
    #[allow(clippy::too_many_lines)]
    fn new(c: &'a Context, s: &'a VisibleSpec, simplex: bool, rho_index: usize) -> Self {
        let n_obs = c.outcomes.len();
        let d = s.feature_dim;
        let dd = d * d;
        let mut a0 = vec![0.0; dd];
        let mut b0 = vec![0.0; d];
        let c0;
        let mut a1 = vec![0.0; dd];
        let mut b1 = vec![0.0; d];
        let mut c1 = 0.0;
        let mut a2 = vec![0.0; dd];
        let mut b2 = vec![0.0; d];
        let mut c2 = 0.0;

        if n_obs == 1 {
            let x0 = &c.features[0];
            let y0 = c.outcomes[0];
            c0 = y0 * y0;
            c2 = -c0;
            for i in 0..d {
                let xi = x0[i];
                b0[i] = y0 * xi;
                b2[i] = -b0[i];
                let row = i * d;
                for j in 0..d {
                    let v = xi * x0[j];
                    a0[row + j] = v;
                    a2[row + j] = -v;
                }
            }
        } else if n_obs == 2 {
            let (x0, x1) = (&c.features[0], &c.features[1]);
            let (y0, y1) = (c.outcomes[0], c.outcomes[1]);
            c0 = y0 * y0 + y1 * y1;
            c1 = y1 * y0;
            for i in 0..d {
                let (x0i, x1i) = (x0[i], x1[i]);
                b0[i] = y0 * x0i + y1 * x1i;
                b1[i] = f64::midpoint(y1 * x0i, y0 * x1i);
                let row = i * d;
                for j in 0..d {
                    a0[row + j] = x0i * x0[j] + x1i * x1[j];
                    a1[row + j] = f64::midpoint(x1i * x0[j], x0i * x1[j]);
                }
            }
        } else {
            // Pack X^T (d x n_obs, column-major) so each observation row copies contiguously.
            let mut x_t = Mat::<f64>::zeros(d, n_obs);
            for (i, row) in c.features.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    x_t[(j, i)] = v;
                }
            }
            // Matmul #1: interior Gram A2 = X_{1..n-1}^T X_{1..n-1} (avoids boundary subtraction).
            let x_mid = x_t.as_ref().subcols(1, n_obs - 2);
            let mut m2 = Mat::<f64>::zeros(d, d);
            faer::linalg::matmul::matmul(
                m2.as_mut(),
                Accum::Replace,
                x_mid,
                x_mid.transpose(),
                1.0,
                Par::Seq,
            );
            // Matmul #2: lag-1 cross-Gram C1 = X_{1..n}^T X_{0..n-1}, then symmetrize.
            let x_next = x_t.as_ref().subcols(1, n_obs - 1);
            let x_prev = x_t.as_ref().subcols(0, n_obs - 1);
            let mut m1 = Mat::<f64>::zeros(d, d);
            faer::linalg::matmul::matmul(
                m1.as_mut(),
                Accum::Replace,
                x_next,
                x_prev.transpose(),
                1.0,
                Par::Seq,
            );

            let x0 = &c.features[0];
            let x_last = &c.features[n_obs - 1];
            for i in 0..d {
                let row = i * d;
                let x0i = x0[i];
                let xli = x_last[i];
                for j in 0..d {
                    let v2 = f64::midpoint(m2[(i, j)], m2[(j, i)]);
                    a2[row + j] = v2;
                    a0[row + j] = v2 + x0i * x0[j] + xli * x_last[j];
                    a1[row + j] = f64::midpoint(m1[(i, j)], m1[(j, i)]);
                }
            }

            let y = &c.outcomes;
            let y0 = y[0];
            let y_last = y[n_obs - 1];
            for j in 0..d {
                b1[j] = y[1] * x0[j] + y[n_obs - 2] * x_last[j];
            }
            for i in 1..n_obs - 1 {
                let yi = y[i];
                let xi = &c.features[i];
                let y_neighbors = y[i - 1] + y[i + 1];
                c2 += yi * yi;
                for j in 0..d {
                    let xij = xi[j];
                    b2[j] += yi * xij;
                    b1[j] += y_neighbors * xij;
                }
            }
            c0 = c2 + y0 * y0 + y_last * y_last;
            for j in 0..d {
                b0[j] = b2[j] + y0 * x0[j] + y_last * x_last[j];
                b1[j] *= 0.5;
            }
            for i in 0..n_obs - 1 {
                c1 += y[i + 1] * y[i];
            }
        }

        let free = if simplex { 1 } else { d };
        let prior_scale = s.known_noise_sd.map_or(1.0, |sd| sd * sd);
        let mut prior_prec = Vec::with_capacity(free);
        let mut prior_mean = Vec::with_capacity(free);
        let mut prior_const = 0.0;
        for i in 0..free {
            let p = s.prior_precision_diag.get(i).copied().unwrap_or(1.0) / prior_scale;
            let m = s.prior_mean.get(i).copied().unwrap_or(0.0);
            prior_prec.push(p);
            prior_mean.push(m);
            prior_const += nn::HALF_LN_2PI - 0.5 * p.ln();
        }
        let nig_const = if s.known_noise_sd.is_none() {
            let (a, b) = (s.nig_a0, s.nig_b0);
            nn::ln_gamma(a) - a * b.ln() - 2f64.ln()
        } else {
            0.0
        };

        Self {
            s,
            n: n_obs as f64,
            d,
            simplex,
            rho_index,
            a0,
            b0,
            c0,
            a1,
            b1,
            c1,
            a2,
            b2,
            c2,
            prior_prec,
            prior_mean,
            prior_const,
            nig_const,
        }
    }

    fn parameters(&self, z: &[f64]) -> (Vec<f64>, f64, f64) {
        let mut beta = Vec::with_capacity(self.d);
        beta.extend_from_slice(&z[..self.rho_index]);
        if self.simplex {
            beta.push(0.0);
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

    /// Exact O(d^2) loss-only evaluation from already-decoded `(beta, rho, var)`.
    fn loss_from_params(&self, z: &[f64], beta: &[f64], rho: f64, var: f64) -> f64 {
        let d = self.d;
        let two_rho = 2.0 * rho;
        let rho2 = rho * rho;
        let mut energy = self.c0 - two_rho * self.c1 + rho2 * self.c2;
        for i in 0..d {
            let row = i * d;
            let a0_row = &self.a0[row..row + d];
            let a1_row = &self.a1[row..row + d];
            let a2_row = &self.a2[row..row + d];
            let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
            for j in 0..d {
                let bj = beta[j];
                s0 += a0_row[j] * bj;
                s1 += a1_row[j] * bj;
                s2 += a2_row[j] * bj;
            }
            let s_comb = s0 - two_rho * s1 + rho2 * s2;
            let b_comb = self.b0[i] - two_rho * self.b1[i] + rho2 * self.b2[i];
            energy += beta[i] * (s_comb - 2.0 * b_comb);
        }

        let mut loss = self.n * (nn::HALF_LN_2PI + 0.5 * var.ln()) - 0.5 * (-rho2).ln_1p()
            + 0.5 * energy / var
            + self.prior_const;
        for i in 0..self.prior_prec.len() {
            let e = beta[i] - self.prior_mean[i];
            loss += 0.5 * self.prior_prec[i] * e * e;
        }
        if self.simplex {
            let k = (d - 1) as f64;
            loss -= nn::ln_gamma(k) + beta[1..].iter().map(|b| b.ln()).sum::<f64>();
        }
        let z_rho = z[self.rho_index];
        loss += nn::softplus(z_rho) + nn::softplus(-z_rho);
        if self.s.known_noise_sd.is_none() {
            let (a, b) = (self.s.nig_a0, self.s.nig_b0);
            loss += self.nig_const + 2.0 * a * z[self.rho_index + 1] + b / var;
        }
        loss
    }

    /// Exact closed-form O(d^2) `(loss, gradient, Hessian)` in unconstrained coordinates `z`,
    /// covering both unconstrained and `simplex_donors`, logit-`rho`, and log-`sigma`.
    #[allow(clippy::too_many_lines)]
    fn derivatives(&self, z: &[f64]) -> (f64, Vec<f64>, Mat<f64>) {
        let dim = z.len();
        let d = self.d;
        let (beta, rho, var) = self.parameters(z);
        let inv_var = 1.0 / var;
        let two_rho = 2.0 * rho;
        let rho2 = rho * rho;

        let mut db = vec![0.0; d];
        let mut db_drho = vec![0.0; d];
        let (mut q0, mut q1, mut q2) = (self.c0, self.c1, self.c2);
        for i in 0..d {
            let row = i * d;
            let a0_row = &self.a0[row..row + d];
            let a1_row = &self.a1[row..row + d];
            let a2_row = &self.a2[row..row + d];
            let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
            for j in 0..d {
                let bj = beta[j];
                s0 += a0_row[j] * bj;
                s1 += a1_row[j] * bj;
                s2 += a2_row[j] * bj;
            }
            let bi = beta[i];
            let (b0i, b1i, b2i) = (self.b0[i], self.b1[i], self.b2[i]);
            let g0i = s0 - b0i;
            let g1i = s1 - b1i;
            let g2i = s2 - b2i;
            db[i] = g0i - two_rho * g1i + rho2 * g2i;
            db_drho[i] = 2.0 * (-g1i + rho * g2i);
            q0 += bi * (s0 - 2.0 * b0i);
            q1 += bi * (s1 - 2.0 * b1i);
            q2 += bi * (s2 - 2.0 * b2i);
        }

        let energy = q0 - two_rho * q1 + rho2 * q2;
        let drho = -q1 + rho * q2;
        let d2rho = q2;

        let mut grad = vec![0.0; dim];
        let mut h = Mat::<f64>::zeros(dim, dim);

        let mut loss = self.n * (nn::HALF_LN_2PI + 0.5 * var.ln()) - 0.5 * (-rho2).ln_1p()
            + 0.5 * energy * inv_var
            + self.prior_const;

        let free = self.prior_prec.len();
        for i in 0..free {
            let p = self.prior_prec[i];
            let e = beta[i] - self.prior_mean[i];
            loss += 0.5 * p * e * e;
            grad[i] = db[i] * inv_var + p * e;
        }

        let z_rho = z[self.rho_index];
        let p_rho = nn::sigmoid(z_rho);
        let p_rho_q = p_rho * (1.0 - p_rho);
        let rho_prime = 0.65 * p_rho_q;
        let rho_second = rho_prime * (1.0 - 2.0 * p_rho);
        let one_minus_rho2 = 1.0 - rho2;
        let l_rho = drho * inv_var + rho / one_minus_rho2;
        let l_rho_rho = d2rho * inv_var + (1.0 + rho2) / (one_minus_rho2 * one_minus_rho2);

        loss += nn::softplus(z_rho) + nn::softplus(-z_rho);
        grad[self.rho_index] = l_rho * rho_prime + 2.0 * p_rho - 1.0;
        h[(self.rho_index, self.rho_index)] =
            l_rho_rho * rho_prime * rho_prime + l_rho * rho_second + 2.0 * p_rho_q;

        let unknown_sd = self.s.known_noise_sd.is_none();
        let s_idx = self.rho_index + 1;
        if unknown_sd {
            let (a, b) = (self.s.nig_a0, self.s.nig_b0);
            loss += self.nig_const + 2.0 * a * z[s_idx] + b * inv_var;
            grad[s_idx] = self.n + 2.0 * a - (energy + 2.0 * b) * inv_var;
            h[(s_idx, s_idx)] = 2.0 * (energy + 2.0 * b) * inv_var;
            let h_rs = (-2.0 * drho * inv_var) * rho_prime;
            h[(self.rho_index, s_idx)] = h_rs;
            h[(s_idx, self.rho_index)] = h_rs;
        }

        if self.simplex {
            // Intercept (i = 0) and simplex donors (beta[1..d] = softmax(z[1..rho_index], 0)).
            let k = (d - 1) as f64;
            loss -= nn::ln_gamma(k) + beta[1..].iter().map(|b| b.ln()).sum::<f64>();
            let w = &beta[1..];
            let avg_db = dot(&db[1..], w);
            let avg_g = avg_db * inv_var;
            let avg_db_drho = dot(&db_drho[1..], w);

            // Intercept diagonal, rho cross, sigma cross.
            h[(0, 0)] = (self.a0[0] - two_rho * self.a1[0] + rho2 * self.a2[0]) * inv_var
                + self.prior_prec[0];
            let h_0r = (db_drho[0] * inv_var) * rho_prime;
            h[(0, self.rho_index)] = h_0r;
            h[(self.rho_index, 0)] = h_0r;
            if unknown_sd {
                let h_0s = -2.0 * db[0] * inv_var;
                h[(0, s_idx)] = h_0s;
                h[(s_idx, 0)] = h_0s;
            }

            if self.rho_index > 1 {
                // Precompute H_{a,0} and v_a = sum_{b=1}^{d-1} H_{a,b} w_b for a in 1..d.
                let mut h_col0 = vec![0.0; d];
                let mut hv = vec![0.0; d];
                let mut h0_avg = 0.0;
                let mut q_quad = 0.0;
                for a in 1..d {
                    let row = a * d;
                    let a0_row = &self.a0[row..row + d];
                    let a1_row = &self.a1[row..row + d];
                    let a2_row = &self.a2[row..row + d];
                    let ha0 = (a0_row[0] - two_rho * a1_row[0] + rho2 * a2_row[0]) * inv_var;
                    h_col0[a] = ha0;
                    h0_avg += beta[a] * ha0;
                    let mut va = 0.0;
                    for b in 1..d {
                        let hab = (a0_row[b] - two_rho * a1_row[b] + rho2 * a2_row[b]) * inv_var;
                        va += hab * beta[b];
                    }
                    hv[a] = va;
                    q_quad += beta[a] * va;
                }

                for i in 1..self.rho_index {
                    let wi = beta[i];
                    let gi = db[i] * inv_var;
                    grad[i] = wi * (gi - avg_g) + k * wi - 1.0;

                    // Intercept-simplex cross term.
                    let h_0i = wi * (h_col0[i] - h0_avg);
                    h[(0, i)] = h_0i;
                    h[(i, 0)] = h_0i;

                    // Simplex-simplex Hessian: J^T H J + sum_a g_a d^2 w_a + Dirichlet Hessian.
                    let row = i * d;
                    let a0_row = &self.a0[row..row + d];
                    let a1_row = &self.a1[row..row + d];
                    let a2_row = &self.a2[row..row + d];
                    let vi = hv[i];
                    for j in 1..=i {
                        let wj = beta[j];
                        let gj = db[j] * inv_var;
                        let hij = (a0_row[j] - two_rho * a1_row[j] + rho2 * a2_row[j]) * inv_var;
                        let mut val =
                            wi * wj * (hij - vi - hv[j] + q_quad - (gi + gj - 2.0 * avg_g) - k);
                        if i == j {
                            val += wi * (gi - avg_g + k);
                        }
                        h[(i, j)] = val;
                        h[(j, i)] = val;
                    }

                    // Simplex-rho and simplex-sigma cross terms.
                    let h_ir = (wi * (db_drho[i] - avg_db_drho) * inv_var) * rho_prime;
                    h[(i, self.rho_index)] = h_ir;
                    h[(self.rho_index, i)] = h_ir;
                    if unknown_sd {
                        let h_is = -2.0 * wi * (gi - avg_g);
                        h[(i, s_idx)] = h_is;
                        h[(s_idx, i)] = h_is;
                    }
                }
            }
        } else {
            // Unconstrained beta block: H_{ij} = A(rho)_{ij} / var + diag(prior_prec).
            for i in 0..d {
                let row = i * d;
                let a0_row = &self.a0[row..row + d];
                let a1_row = &self.a1[row..row + d];
                let a2_row = &self.a2[row..row + d];
                let diag = (a0_row[i] - two_rho * a1_row[i] + rho2 * a2_row[i]) * inv_var
                    + self.prior_prec[i];
                h[(i, i)] = diag;
                for j in 0..i {
                    let v = (a0_row[j] - two_rho * a1_row[j] + rho2 * a2_row[j]) * inv_var;
                    h[(i, j)] = v;
                    h[(j, i)] = v;
                }
                let h_ir = (db_drho[i] * inv_var) * rho_prime;
                h[(i, self.rho_index)] = h_ir;
                h[(self.rho_index, i)] = h_ir;
                if unknown_sd {
                    let h_is = -2.0 * db[i] * inv_var;
                    h[(i, s_idx)] = h_is;
                    h[(s_idx, i)] = h_is;
                }
            }
        }

        (loss, grad, h)
    }
}

pub(super) fn ar(c: &Context, s: &VisibleSpec, simplex: bool) -> Result<WeightedNodes> {
    if c.outcomes.is_empty() || (simplex && s.feature_dim < 2) {
        return Err(invalid(
            "AR conditioning needs observations and simplex regression needs donors",
        ));
    }
    let rho_index = s.feature_dim - usize::from(simplex);
    let fit = Ar::new(c, s, simplex, rho_index);
    let mut start = vec![0.; rho_index + 1];
    if s.known_noise_sd.is_none() {
        let ms = dot(&c.outcomes, &c.outcomes) / c.outcomes.len() as f64;
        start.push(0.5 * ms.max(1e-4).ln());
    }
    size(start.len(), start.len())?;
    let (map, lower, _) = numerics::minimize(start, 40, |z| fit.derivatives(z))?;
    let n = c.outcomes.len() - 1;
    let last_x = &c.features[n];
    let last_y = c.outcomes[n];
    let last = c.timestamps.get(n).copied().unwrap_or(n as f64);
    quadrature(&map, &lower, 12, |z| {
        let (beta, rho, variance) = fit.parameters(z);
        let loss = fit.loss_from_params(z, &beta, rho, variance);
        let residual = last_y - dot(last_x, &beta);
        (
            loss,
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

/// Precomputed observation-level data for `media` conditioning:
/// hoists `sin_cos` seasonality basis and packs lag windows contiguously in reverse order.
struct MediaCache<'a> {
    outcomes: &'a [f64],
    basis: Vec<[f64; 3]>,
    spends: Vec<[f64; 2]>,
    offsets: Vec<usize>,
    max_len: usize,
    uniform_len: Option<usize>,
    inv_var: f64,
    obs_log_const: f64,
}

impl<'a> MediaCache<'a> {
    fn new(c: &'a Context, var: f64) -> Self {
        let n = c.outcomes.len();
        let mut basis = Vec::with_capacity(n);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let total_lags: usize = c.lag_windows.iter().map(Vec::len).sum();
        let mut spends = Vec::with_capacity(total_lags);
        let mut max_len = 0usize;
        let first_len = c.lag_windows.first().map_or(0, Vec::len);
        let mut uniform = true;

        for (i, window) in c.lag_windows.iter().enumerate() {
            let t = c.timestamps.get(i).copied().unwrap_or(i as f64);
            let time = t / 52.0;
            let (sin, cos) = (TAU * time).sin_cos();
            basis.push([time, sin, cos]);
            let len = window.len();
            if len != first_len {
                uniform = false;
            }
            if len > max_len {
                max_len = len;
            }
            for lag in window.iter().rev() {
                spends.push([lag[0], lag[1]]);
            }
            offsets.push(spends.len());
        }

        Self {
            outcomes: &c.outcomes,
            basis,
            spends,
            offsets,
            max_len,
            uniform_len: uniform.then_some(first_len),
            inv_var: 1.0 / var,
            obs_log_const: n as f64 * (nn::HALF_LN_2PI + 0.5 * var.ln()),
        }
    }

    fn prior_loss(z: &[f64]) -> f64 {
        let mut loss = 0.0;
        for (i, &zi) in z.iter().enumerate() {
            if i == 6 || i == 7 {
                loss += 2.0 * (nn::softplus(zi) + nn::softplus(-zi)) - 6f64.ln();
            } else {
                loss += nn::HALF_LN_2PI + 0.5 * zi * zi;
            }
        }
        loss
    }

    fn adstock_mass_tables(decay: f64, max_len: usize) -> (Vec<f64>, Vec<f64>) {
        let mut inv_mass = vec![0.0; max_len + 1];
        let mut dm_over_mass = vec![0.0; max_len + 1];
        let (mut mass, mut dm) = (0.0, 0.0);
        for len in 1..=max_len {
            dm = mass + decay * dm;
            mass = 1.0 + decay * mass;
            inv_mass[len] = 1.0 / mass;
            dm_over_mass[len] = dm / mass;
        }
        (inv_mass, dm_over_mass)
    }

    fn adstock_mass_scalar(decay: f64, len: usize) -> (f64, f64) {
        let (mut mass, mut dm) = (0.0, 0.0);
        for _ in 0..len {
            dm = mass + decay * dm;
            mass = 1.0 + decay * mass;
        }
        (1.0 / mass, dm / mass)
    }

    /// Exact loss, gradient, and Gauss-Newton Hessian with `z`-only terms hoisted out of `0..n`.
    #[allow(clippy::too_many_lines)]
    fn objective(&self, z: &[f64]) -> (f64, Vec<f64>, Mat<f64>) {
        let mut h = Mat::zeros(12, 12);
        let mut g = vec![0.0; 12];
        let mut loss = self.obs_log_const;
        for i in 0..12 {
            let zi = z[i];
            if i == 6 || i == 7 {
                let p = nn::sigmoid(zi);
                loss += 2.0 * (nn::softplus(zi) + nn::softplus(-zi)) - 6f64.ln();
                g[i] = 4.0 * p - 2.0;
                h[(i, i)] = 4.0 * p * (1.0 - p);
            } else {
                loss += nn::HALF_LN_2PI + 0.5 * zi * zi;
                g[i] = zi;
                h[(i, i)] = 1.0;
            }
        }

        let decay = [nn::sigmoid(z[6]), nn::sigmoid(z[7])];
        let slope = [(0.3 * z[10]).exp(), (0.3 * z[11]).exp()];
        let amp = [(0.4 * z[4]).exp(), (0.4 * z[5]).exp()];
        let shift = [0.4 * z[8], 0.4 * z[9]];
        let decay_scale = [
            slope[0] * decay[0] * (1.0 - decay[0]),
            slope[1] * decay[1] * (1.0 - decay[1]),
        ];

        let mut g_obs = [0.0; 12];
        let mut h_obs = [[0.0; 12]; 12];
        let mut sse = 0.0;

        let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);

        if let Some(len) = self.uniform_len {
            let (inv_m0, dmm0) = Self::adstock_mass_scalar(decay[0], len);
            let (inv_m1, dmm1) = Self::adstock_mass_scalar(decay[1], len);
            let inv_m = [inv_m0, inv_m1];
            let dmm = [dmm0, dmm1];
            let (d0, d1) = (decay[0], decay[1]);

            for (i, (&b, &y)) in self.basis.iter().zip(self.outcomes).enumerate() {
                let start = i * len;
                let window = &self.spends[start..start + len];
                let mut jac = [0.0; 12];
                jac[0] = 1.0;
                jac[1] = b[0];
                jac[2] = b[1];
                jac[3] = b[2];
                let mut mu = z0 + z1 * b[0] + z2 * b[1] + z3 * b[2];

                let (mut v0, mut dv0) = (0.0, 0.0);
                let (mut v1, mut dv1) = (0.0, 0.0);
                for lag in window {
                    dv0 = v0 + d0 * dv0;
                    v0 = lag[0] + d0 * v0;
                    dv1 = v1 + d1 * dv1;
                    v1 = lag[1] + d1 * v1;
                }
                let vals = [v0, v1];
                let dvs = [dv0, dv1];
                for j in 0..2 {
                    let val = vals[j];
                    if val == 0.0 {
                        continue;
                    }
                    let logit = slope[j] * ((val * inv_m[j]).ln() - shift[j]);
                    let hill = nn::sigmoid(logit);
                    let effect = amp[j] * hill;
                    let deriv = effect * (1.0 - hill);
                    mu += effect;
                    jac[4 + j] = 0.4 * effect;
                    jac[6 + j] = deriv * decay_scale[j] * (dvs[j] / val - dmm[j]);
                    jac[8 + j] = -0.4 * deriv * slope[j];
                    jac[10 + j] = 0.3 * deriv * logit;
                }

                let e = mu - y;
                sse += e * e;
                for j in 0..12 {
                    let jj = jac[j];
                    g_obs[j] += e * jj;
                    let row = &mut h_obs[j];
                    for k in 0..=j {
                        row[k] += jj * jac[k];
                    }
                }
            }
        } else {
            let (inv_m0, dmm0) = Self::adstock_mass_tables(decay[0], self.max_len);
            let (inv_m1, dmm1) = Self::adstock_mass_tables(decay[1], self.max_len);
            let inv_m_tbl = [&inv_m0, &inv_m1];
            let dmm_tbl = [&dmm0, &dmm1];
            let (d0, d1) = (decay[0], decay[1]);

            for (i, (&b, &y)) in self.basis.iter().zip(self.outcomes).enumerate() {
                let start = self.offsets[i];
                let end = self.offsets[i + 1];
                let len = end - start;
                let window = &self.spends[start..end];
                let mut jac = [0.0; 12];
                jac[0] = 1.0;
                jac[1] = b[0];
                jac[2] = b[1];
                jac[3] = b[2];
                let mut mu = z0 + z1 * b[0] + z2 * b[1] + z3 * b[2];

                let (mut v0, mut dv0) = (0.0, 0.0);
                let (mut v1, mut dv1) = (0.0, 0.0);
                for lag in window {
                    dv0 = v0 + d0 * dv0;
                    v0 = lag[0] + d0 * v0;
                    dv1 = v1 + d1 * dv1;
                    v1 = lag[1] + d1 * v1;
                }
                let vals = [v0, v1];
                let dvs = [dv0, dv1];
                for j in 0..2 {
                    let val = vals[j];
                    if val == 0.0 {
                        continue;
                    }
                    let logit = slope[j] * ((val * inv_m_tbl[j][len]).ln() - shift[j]);
                    let hill = nn::sigmoid(logit);
                    let effect = amp[j] * hill;
                    let deriv = effect * (1.0 - hill);
                    mu += effect;
                    jac[4 + j] = 0.4 * effect;
                    jac[6 + j] = deriv * decay_scale[j] * (dvs[j] / val - dmm_tbl[j][len]);
                    jac[8 + j] = -0.4 * deriv * slope[j];
                    jac[10 + j] = 0.3 * deriv * logit;
                }

                let e = mu - y;
                sse += e * e;
                for j in 0..12 {
                    let jj = jac[j];
                    g_obs[j] += e * jj;
                    let row = &mut h_obs[j];
                    for k in 0..=j {
                        row[k] += jj * jac[k];
                    }
                }
            }
        }

        let inv_var = self.inv_var;
        loss += 0.5 * sse * inv_var;
        for j in 0..12 {
            g[j] += g_obs[j] * inv_var;
            for k in 0..=j {
                h[(j, k)] += h_obs[j][k] * inv_var;
            }
        }
        (loss, g, h)
    }

    /// Loss-only evaluator for quadrature nodes (skips `dv`, `dm`, gradient, and Hessian).
    fn loss_only(&self, z: &[f64]) -> f64 {
        let mut loss = self.obs_log_const + Self::prior_loss(z);
        let decay = [nn::sigmoid(z[6]), nn::sigmoid(z[7])];
        let slope = [(0.3 * z[10]).exp(), (0.3 * z[11]).exp()];
        let amp = [(0.4 * z[4]).exp(), (0.4 * z[5]).exp()];
        let shift = [0.4 * z[8], 0.4 * z[9]];
        let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);
        let (d0, d1) = (decay[0], decay[1]);
        let mut sse = 0.0;

        if let Some(len) = self.uniform_len {
            let (inv_m0, _) = Self::adstock_mass_scalar(d0, len);
            let (inv_m1, _) = Self::adstock_mass_scalar(d1, len);
            for (i, (&b, &y)) in self.basis.iter().zip(self.outcomes).enumerate() {
                let start = i * len;
                let window = &self.spends[start..start + len];
                let mut mu = z0 + z1 * b[0] + z2 * b[1] + z3 * b[2];
                let (mut v0, mut v1) = (0.0, 0.0);
                for lag in window {
                    v0 = lag[0] + d0 * v0;
                    v1 = lag[1] + d1 * v1;
                }
                if v0 != 0.0 {
                    let logit = slope[0] * ((v0 * inv_m0).ln() - shift[0]);
                    mu += amp[0] * nn::sigmoid(logit);
                }
                if v1 != 0.0 {
                    let logit = slope[1] * ((v1 * inv_m1).ln() - shift[1]);
                    mu += amp[1] * nn::sigmoid(logit);
                }
                let e = mu - y;
                sse += e * e;
            }
        } else {
            let (inv_m0, _) = Self::adstock_mass_tables(d0, self.max_len);
            let (inv_m1, _) = Self::adstock_mass_tables(d1, self.max_len);
            for (i, (&b, &y)) in self.basis.iter().zip(self.outcomes).enumerate() {
                let start = self.offsets[i];
                let end = self.offsets[i + 1];
                let len = end - start;
                let window = &self.spends[start..end];
                let mut mu = z0 + z1 * b[0] + z2 * b[1] + z3 * b[2];
                let (mut v0, mut v1) = (0.0, 0.0);
                for lag in window {
                    v0 = lag[0] + d0 * v0;
                    v1 = lag[1] + d1 * v1;
                }
                if v0 != 0.0 {
                    let logit = slope[0] * ((v0 * inv_m0[len]).ln() - shift[0]);
                    mu += amp[0] * nn::sigmoid(logit);
                }
                if v1 != 0.0 {
                    let logit = slope[1] * ((v1 * inv_m1[len]).ln() - shift[1]);
                    mu += amp[1] * nn::sigmoid(logit);
                }
                let e = mu - y;
                sse += e * e;
            }
        }

        loss += 0.5 * sse * self.inv_var;
        loss
    }
}

pub(super) fn media(c: &Context, s: &VisibleSpec) -> Result<WeightedNodes> {
    dimension(c.outcomes.len(), c.lag_windows.len())?;
    for w in &c.lag_windows {
        check_window(w)?;
    }
    let variance = s.known_noise_sd.map_or(s.nig_b0 / s.nig_a0, |sd| sd * sd);
    let cache = MediaCache::new(c, variance);
    let (map, lower, _) = numerics::minimize(vec![0.; 12], 50, |z| cache.objective(z))?;
    quadrature(&map, &lower, 16, |z| {
        (
            cache.loss_only(z),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_ar_objective(
        c: &Context,
        s: &VisibleSpec,
        simplex: bool,
        z: &[f64],
    ) -> (f64, Vec<f64>) {
        let rho_index = s.feature_dim - usize::from(simplex);
        let mut beta = z[..rho_index].to_vec();
        if simplex {
            beta.push(0.0);
            let norm = nn::log_sum_exp(&beta[1..]);
            for b in &mut beta[1..] {
                *b = (*b - norm).exp();
            }
        }
        let rho = 0.2 + 0.65 * nn::sigmoid(z[rho_index]);
        let sd = s.known_noise_sd.unwrap_or_else(|| z[rho_index + 1].exp());
        let var = sd * sd;
        let mut grad = vec![0.0; z.len()];
        let mut db = vec![0.0; beta.len()];
        let mut energy = 0.0;
        let mut drho = 0.0;
        let mut previous = 0.0;
        let n = c.outcomes.len() as f64;
        for (i, (x, &y)) in c.features.iter().zip(&c.outcomes).enumerate() {
            let error = y - dot(x, &beta);
            if i == 0 {
                energy = (1.0 - rho * rho) * error * error;
                drho = -rho * error * error;
                for (g, a) in db.iter_mut().zip(x) {
                    *g = -(1.0 - rho * rho) * error * a;
                }
            } else {
                let v = error - rho * previous;
                energy += v * v;
                drho -= v * previous;
                for ((g, a), b) in db.iter_mut().zip(x).zip(&c.features[i - 1]) {
                    *g -= v * (a - rho * b);
                }
            }
            previous = error;
        }
        let mut loss = n * (nn::HALF_LN_2PI + 0.5 * var.ln()) - 0.5 * (-rho * rho).ln_1p()
            + 0.5 * energy / var;
        let free = if simplex { 1 } else { beta.len() };
        let prior_scale = if s.known_noise_sd.is_some() { var } else { 1.0 };
        for i in 0..free {
            let p = s.prior_precision_diag.get(i).copied().unwrap_or(1.0) / prior_scale;
            let e = beta[i] - s.prior_mean.get(i).copied().unwrap_or(0.0);
            loss += nn::HALF_LN_2PI + 0.5 * (p * e * e - p.ln());
            grad[i] = db[i] / var + p * e;
        }
        if simplex {
            let k = (beta.len() - 1) as f64;
            loss -= nn::ln_gamma(k) + beta[1..].iter().map(|b| b.ln()).sum::<f64>();
            let avg = dot(&db[1..], &beta[1..]);
            for i in 1..rho_index {
                grad[i] = beta[i] * (db[i] - avg) / var + k * beta[i] - 1.0;
            }
        }
        let i = rho_index;
        let p = nn::sigmoid(z[i]);
        loss += nn::softplus(z[i]) + nn::softplus(-z[i]);
        grad[i] = (drho / var + rho / (1.0 - rho * rho)) * 0.65 * p * (1.0 - p) + 2.0 * p - 1.0;
        if s.known_noise_sd.is_none() {
            let (a, b) = (s.nig_a0, s.nig_b0);
            loss += nn::ln_gamma(a) - a * b.ln() - 2f64.ln() + 2.0 * a * z[i + 1] + b / var;
            grad[i + 1] = n + 2.0 * a - (energy + 2.0 * b) / var;
        }
        (loss, grad)
    }

    fn naive_media_objective(c: &Context, z: &[f64], var: f64) -> (f64, Vec<f64>, Mat<f64>) {
        let mut h = Mat::zeros(12, 12);
        let mut g = vec![0.0; 12];
        let mut loss = 0.0;
        for i in 0..12 {
            if i == 6 || i == 7 {
                let p = nn::sigmoid(z[i]);
                loss += 2.0 * (nn::softplus(z[i]) + nn::softplus(-z[i])) - 6f64.ln();
                g[i] = 4.0 * p - 2.0;
                h[(i, i)] = 4.0 * p * (1.0 - p);
            } else {
                loss += nn::HALF_LN_2PI + 0.5 * z[i] * z[i];
                g[i] = z[i];
                h[(i, i)] = 1.0;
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

    #[test]
    fn ar_analytic_derivatives_match_naive_and_fd_across_regimes() {
        let mut rng = super::super::Substream::new(0xA832, super::super::PhaseDomain::Pilot, 0, 0);
        for &n in &[1usize, 2, 3, 17, 100] {
            for &d in &[1usize, 2, 8] {
                for &simplex in &[false, true] {
                    if simplex && d < 2 {
                        continue;
                    }
                    for &known_sd in &[None, Some(0.35)] {
                        let mut c = Context::default();
                        for i in 0..n {
                            let row: Vec<f64> = (0..d)
                                .map(|j| if j == 0 { 1.0 } else { rng.normal_f64() })
                                .collect();
                            c.features.push(row);
                            c.outcomes.push(0.5 + rng.normal_f64());
                            c.timestamps.push(i as f64);
                        }
                        let s = VisibleSpec {
                            feature_dim: d,
                            residual_ar1: true,
                            known_noise_sd: known_sd,
                            effect_constraint: if simplex {
                                Some("simplex_donors".to_owned())
                            } else {
                                None
                            },
                            prior_mean: (0..d).map(|j| 0.1 * j as f64).collect(),
                            prior_precision_diag: (0..d).map(|j| 0.5 + 0.25 * j as f64).collect(),
                            ..VisibleSpec::default()
                        };
                        let rho_index = d - usize::from(simplex);
                        let fit = Ar::new(&c, &s, simplex, rho_index);
                        let dim = rho_index + 1 + usize::from(known_sd.is_none());
                        let z: Vec<f64> = (0..dim).map(|k| -0.4 + 0.15 * k as f64).collect();

                        let (loss, grad, hess) = fit.derivatives(&z);
                        let (beta, rho, var) = fit.parameters(&z);
                        let loss_only = fit.loss_from_params(&z, &beta, rho, var);
                        let (ref_loss, ref_grad) = naive_ar_objective(&c, &s, simplex, &z);

                        assert!(
                            (loss - ref_loss).abs() <= 1e-12 * (1.0 + ref_loss.abs()),
                            "loss mismatch n={n} d={d} simplex={simplex}: {loss} vs {ref_loss}"
                        );
                        assert!(
                            (loss_only - ref_loss).abs() <= 1e-12 * (1.0 + ref_loss.abs()),
                            "loss_only mismatch n={n} d={d} simplex={simplex}"
                        );
                        for i in 0..dim {
                            assert!(
                                (grad[i] - ref_grad[i]).abs() <= 1e-12 * (1.0 + ref_grad[i].abs()),
                                "grad[{i}] mismatch n={n} d={d} simplex={simplex}: {} vs {}",
                                grad[i],
                                ref_grad[i]
                            );
                        }
                        // Compare analytic Hessian against central FD of naive gradient.
                        let mut offset = z.clone();
                        for j in 0..dim {
                            let step = 1e-6 * (1.0 + z[j].abs());
                            offset[j] = z[j] + step;
                            let up = naive_ar_objective(&c, &s, simplex, &offset).1;
                            offset[j] = z[j] - step;
                            let down = naive_ar_objective(&c, &s, simplex, &offset).1;
                            offset[j] = z[j];
                            for i in 0..dim {
                                let fd = (up[i] - down[i]) / (2.0 * step);
                                let err = (hess[(i, j)] - fd).abs();
                                assert!(
                                    err <= 1e-7 * (1.0 + fd.abs()),
                                    "hess[({i},{j})] mismatch n={n} d={d} simplex={simplex} known_sd={known_sd:?}: {} vs {fd}",
                                    hess[(i, j)]
                                );
                                assert_eq!(hess[(i, j)].to_bits(), hess[(j, i)].to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn ar_analytic_derivatives_handle_extreme_rho_sigma_collinear_and_zero_x() {
        let mut rng = super::super::Substream::new(0xA833, super::super::PhaseDomain::Pilot, 0, 0);
        // 1. Direct sufficient-statistic energy parity for extreme rho near +/-0.999 and 0.0.
        for &n in &[1usize, 2, 3, 17, 100] {
            for &d in &[1usize, 2, 8] {
                let mut c = Context::default();
                for i in 0..n {
                    c.features
                        .push((0..d).map(|_| rng.normal_f64()).collect::<Vec<_>>());
                    c.outcomes.push(rng.normal_f64());
                    c.timestamps.push(i as f64);
                }
                let s = VisibleSpec {
                    feature_dim: d,
                    residual_ar1: true,
                    ..VisibleSpec::default()
                };
                let fit = Ar::new(&c, &s, false, d);
                let beta: Vec<f64> = (0..d).map(|j| -0.3 + 0.12 * j as f64).collect();
                let mut q0 = fit.c0;
                let mut q1 = fit.c1;
                let mut q2 = fit.c2;
                for i in 0..d {
                    let row = i * d;
                    let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
                    for j in 0..d {
                        s0 += fit.a0[row + j] * beta[j];
                        s1 += fit.a1[row + j] * beta[j];
                        s2 += fit.a2[row + j] * beta[j];
                    }
                    q0 += beta[i] * (s0 - 2.0 * fit.b0[i]);
                    q1 += beta[i] * (s1 - 2.0 * fit.b1[i]);
                    q2 += beta[i] * (s2 - 2.0 * fit.b2[i]);
                }
                for &rho in &[-0.999, -0.5, 0.0, 0.5, 0.999] {
                    let e_fast = q0 - 2.0 * rho * q1 + rho * rho * q2;
                    let mut e_naive = 0.0;
                    let mut prev = 0.0;
                    for (i, (x, &y)) in c.features.iter().zip(&c.outcomes).enumerate() {
                        let err = y - dot(x, &beta);
                        if i == 0 {
                            e_naive = (1.0 - rho * rho) * err * err;
                        } else {
                            let v = err - rho * prev;
                            e_naive += v * v;
                        }
                        prev = err;
                    }
                    assert!(
                        (e_fast - e_naive).abs() <= 1e-12 * (1.0 + e_naive.abs()),
                        "extreme rho={rho} n={n} d={d}: {e_fast} vs {e_naive}"
                    );
                }
            }
        }

        // 2. Extreme z_rho, extreme log_sigma, collinear X, and zero X.
        for &(label, collinear, zero_x) in &[
            ("collinear", true, false),
            ("zero_x", false, true),
            ("general", false, false),
        ] {
            let n = 17_i32;
            let d = 4;
            let mut c = Context::default();
            for i in 0..n {
                let row = if zero_x {
                    vec![0.0; d]
                } else if collinear {
                    let u = f64::from(i) * 0.1;
                    vec![1.0, u, 2.0 * u, -u]
                } else {
                    vec![1.0, rng.normal_f64(), rng.normal_f64(), rng.normal_f64()]
                };
                c.features.push(row);
                c.outcomes.push(0.5 + 0.2 * f64::from(i).sin());
                c.timestamps.push(f64::from(i));
            }
            for &simplex in &[false, true] {
                let s = VisibleSpec {
                    feature_dim: d,
                    residual_ar1: true,
                    effect_constraint: if simplex {
                        Some("simplex_donors".to_owned())
                    } else {
                        None
                    },
                    ..VisibleSpec::default()
                };
                let rho_index = d - usize::from(simplex);
                let fit = Ar::new(&c, &s, simplex, rho_index);
                for &(z_rho, log_sigma) in &[(-10.0, -4.0), (0.0, 0.0), (10.0, 4.0)] {
                    let mut z = vec![0.2; rho_index + 2];
                    z[rho_index] = z_rho;
                    z[rho_index + 1] = log_sigma;
                    let (loss, grad, hess) = fit.derivatives(&z);
                    let (ref_loss, ref_grad) = naive_ar_objective(&c, &s, simplex, &z);
                    assert!(
                        (loss - ref_loss).abs() <= 1e-12 * (1.0 + ref_loss.abs()),
                        "{label} simplex={simplex} z_rho={z_rho} log_sigma={log_sigma}"
                    );
                    for i in 0..z.len() {
                        assert!(
                            (grad[i] - ref_grad[i]).abs() <= 1e-12 * (1.0 + ref_grad[i].abs()),
                            "{label} grad[{i}]"
                        );
                    }
                    let mut offset = z.clone();
                    for j in 0..z.len() {
                        let step = 1e-6 * (1.0 + z[j].abs());
                        offset[j] = z[j] + step;
                        let up = naive_ar_objective(&c, &s, simplex, &offset).1;
                        offset[j] = z[j] - step;
                        let down = naive_ar_objective(&c, &s, simplex, &offset).1;
                        offset[j] = z[j];
                        for i in 0..z.len() {
                            let fd = (up[i] - down[i]) / (2.0 * step);
                            assert!(
                                (hess[(i, j)] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                                "{label} hess[({i},{j})] simplex={simplex} z_rho={z_rho} log_sigma={log_sigma}: {} vs {fd}",
                                hess[(i, j)]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn media_cache_matches_naive_on_uniform_variable_and_zero_spend() {
        for &n in &[1usize, 5, 52] {
            let mut c = Context::default();
            for i in 0..n {
                let len = if n == 5 { (i % 3) + 1 } else { 4 };
                let mut w = Vec::with_capacity(len);
                for lag in 0..len {
                    let s0 = if i == 0 {
                        0.0
                    } else {
                        0.3 + 0.2 * (i + lag) as f64
                    };
                    let s1 = if i % 2 == 0 {
                        0.0
                    } else {
                        0.5 + 0.1 * lag as f64
                    };
                    w.push(vec![s0, s1]);
                }
                c.features.push(vec![1.0]);
                c.timestamps.push(i as f64);
                c.lag_windows.push(w);
                c.outcomes.push(0.2 + 0.05 * i as f64);
            }
            let var = 0.04;
            let cache = MediaCache::new(&c, var);
            for z in [
                [0.0; 12],
                [
                    0.4, -0.2, 0.3, -0.1, 1.5, -1.2, 2.5, -2.5, 0.8, -0.7, 1.2, -1.1,
                ],
            ] {
                let (l, g, h) = cache.objective(&z);
                let l_only = cache.loss_only(&z);
                let (rl, rg, rh) = naive_media_objective(&c, &z, var);
                assert!((l - rl).abs() <= 1e-12 * (1.0 + rl.abs()));
                assert!((l_only - rl).abs() <= 1e-12 * (1.0 + rl.abs()));
                for j in 0..12 {
                    assert!((g[j] - rg[j]).abs() <= 1e-12 * (1.0 + rg[j].abs()));
                    for k in 0..=j {
                        assert!((h[(j, k)] - rh[(j, k)]).abs() <= 1e-12 * (1.0 + rh[(j, k)].abs()));
                    }
                }
            }
        }
    }
}
