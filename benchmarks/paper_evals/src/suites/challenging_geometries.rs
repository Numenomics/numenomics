//! Challenging-geometry targets drawn from the Seyboldt (`nutpie` / `posteriordb`) benchmark
//! set. Target names keep their historical `nutpie_` prefix so stored results stay comparable;
//! no external `nutpie` code runs here.

use std::f64::consts::PI;

use numenomics_vnext::target::Target;

use crate::math::{
    SplitMix64, cholesky, cholesky_solve, log_half_normal_lpdf_grad, normal_lpdf_grad,
    normal_obs_grad, seeded_orthogonal,
};
use crate::{EvalTarget, Suite};

// ---------------------------------------------------------------------------
// 1. nutpie_neals_funnel_10d: 10D Neal's Funnel
// ---------------------------------------------------------------------------

pub struct NealsFunnel10d {
    dim: usize,
}

impl NealsFunnel10d {
    pub const fn new() -> Self {
        Self { dim: 10 }
    }
}

impl Default for NealsFunnel10d {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for NealsFunnel10d {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let v = x[0];
        let (mut lp, gv) = normal_lpdf_grad(v, 0.0, 3.0);
        grad[0] = gv;
        let inv_var = (-v).exp();
        let half_v = 0.5 * v;
        let c = 0.5 * (2.0 * PI).ln();
        let mut sum_z2 = 0.0;
        for j in 1..self.dim {
            let xj = x[j];
            let z2 = xj * xj * inv_var;
            sum_z2 += z2;
            lp += -half_v - c - 0.5 * z2;
            grad[j] = -xj * inv_var;
        }
        grad[0] += -0.5 * ((self.dim - 1) as f64) + 0.5 * sum_z2;
        lp
    }
}

impl EvalTarget for NealsFunnel10d {
    fn name(&self) -> &'static str {
        "nutpie_neals_funnel_10d"
    }

    fn suite(&self) -> Suite {
        Suite::ChallengingGeometries
    }

    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut sd = vec![(9.0 / 4.0_f64).exp(); self.dim];
        sd[0] = 3.0;
        Some((vec![0.0; self.dim], sd))
    }
}

// ---------------------------------------------------------------------------
// 2. nutpie_radon_hier: Hierarchical Radon Varying-Intercept/Slope (45D)
// ---------------------------------------------------------------------------
// Layout: [mu_a, mu_b, log_sig_a, log_sig_b, log_sig_y, a_0..a_{J-1}, b_0..b_{J-1}]

pub struct RadonHier {
    n_counties: usize,
    county: Vec<usize>,
    x_floor: Vec<f64>,
    y: Vec<f64>,
}

impl RadonHier {
    pub fn new() -> Self {
        let n_counties = 20;
        let per_county = 12;
        let n_obs = n_counties * per_county;
        let mut rng = SplitMix64::new(0x4E55_5450_0002);
        let mut a = Vec::with_capacity(n_counties);
        let mut b = Vec::with_capacity(n_counties);
        for _ in 0..n_counties {
            a.push(1.4 + 0.35 * rng.next_normal());
            b.push(-0.65 + 0.25 * rng.next_normal());
        }
        let mut county = Vec::with_capacity(n_obs);
        let mut x_floor = Vec::with_capacity(n_obs);
        let mut y = Vec::with_capacity(n_obs);
        for c in 0..n_counties {
            for _ in 0..per_county {
                let xf = if rng.next_f64() < 0.25 { 1.0 } else { 0.0 };
                let yi = a[c] + b[c] * xf + 0.7 * rng.next_normal();
                county.push(c);
                x_floor.push(xf);
                y.push(yi);
            }
        }
        Self {
            n_counties,
            county,
            x_floor,
            y,
        }
    }
}

impl Default for RadonHier {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for RadonHier {
    fn dim(&self) -> usize {
        5 + 2 * self.n_counties
    }

    fn log_density(&self, theta: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(theta, &mut g)
    }

    fn log_density_grad(&self, theta: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        let mu_a = theta[0];
        let mu_b = theta[1];
        let lsa = theta[2];
        let lsb = theta[3];
        let lsy = theta[4];

        let (lp0, g0) = normal_lpdf_grad(mu_a, 0.0, 5.0);
        let (lp1, g1) = normal_lpdf_grad(mu_b, 0.0, 5.0);
        let (lp2, g2) = log_half_normal_lpdf_grad(lsa, 2.0);
        let (lp3, g3) = log_half_normal_lpdf_grad(lsb, 2.0);
        let (lp4, g4) = log_half_normal_lpdf_grad(lsy, 2.0);

        let mut lp = lp0 + lp1 + lp2 + lp3 + lp4;
        grad[0] += g0;
        grad[1] += g1;
        grad[2] += g2;
        grad[3] += g3;
        grad[4] += g4;

        let j_off_a = 5;
        let j_off_b = 5 + self.n_counties;
        for c in 0..self.n_counties {
            let (lpa, ga, gmu, gls) = normal_obs_grad(theta[j_off_a + c], mu_a, lsa);
            lp += lpa;
            grad[j_off_a + c] += ga;
            grad[0] += gmu;
            grad[2] += gls;

            let (lpb, gb, gmu_b, gls_b) = normal_obs_grad(theta[j_off_b + c], mu_b, lsb);
            lp += lpb;
            grad[j_off_b + c] += gb;
            grad[1] += gmu_b;
            grad[3] += gls_b;
        }

        for i in 0..self.y.len() {
            let c = self.county[i];
            let xf = self.x_floor[i];
            let pred = theta[j_off_a + c] + theta[j_off_b + c] * xf;
            let (lpy, _gx, gmu, gls) = normal_obs_grad(self.y[i], pred, lsy);
            lp += lpy;
            grad[j_off_a + c] += gmu;
            grad[j_off_b + c] += gmu * xf;
            grad[4] += gls;
        }
        lp
    }
}

impl EvalTarget for RadonHier {
    fn name(&self) -> &'static str {
        "nutpie_radon_hier"
    }

    fn suite(&self) -> Suite {
        Suite::ChallengingGeometries
    }
}

// ---------------------------------------------------------------------------
// 3. nutpie_low_rank_aniso_50d: 50D Strongly Anisotropic Low-Rank + Diag
// ---------------------------------------------------------------------------

pub struct LowRankAniso50d {
    dim: usize,
    prec: Vec<f64>,
    ref_sd: Vec<f64>,
}

impl LowRankAniso50d {
    pub fn new() -> Self {
        let d = 50;
        let q = seeded_orthogonal(0x4E55_5450_0003, d);
        let rank = 4;
        let spikes = [80.0_f64, 30.0, 12.0, 5.0];
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            cov[i * d + i] = 0.01 * 100.0_f64.powf((i as f64) / ((d - 1) as f64));
        }
        for r in 0..rank {
            for i in 0..d {
                for j in 0..d {
                    cov[i * d + j] += spikes[r] * q[i * d + r] * q[j * d + r];
                }
            }
        }
        let ref_sd: Vec<f64> = (0..d).map(|i| cov[i * d + i].sqrt()).collect();
        let chol = cholesky(&cov, d);
        let mut prec = vec![0.0; d * d];
        for col in 0..d {
            let mut e = vec![0.0; d];
            e[col] = 1.0;
            let inv_col = cholesky_solve(&chol, &e, d);
            for row in 0..d {
                prec[row * d + col] = inv_col[row];
            }
        }
        Self {
            dim: d,
            prec,
            ref_sd,
        }
    }
}

impl Default for LowRankAniso50d {
    fn default() -> Self {
        Self::new()
    }
}

impl Target for LowRankAniso50d {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        let mut lp = 0.0;
        for i in 0..d {
            let row = &self.prec[i * d..(i + 1) * d];
            let mut px_i = 0.0;
            for j in 0..d {
                px_i += row[j] * x[j];
            }
            grad[i] = -px_i;
            lp -= 0.5 * x[i] * px_i;
        }
        lp
    }
}

impl EvalTarget for LowRankAniso50d {
    fn name(&self) -> &'static str {
        "nutpie_low_rank_aniso_50d"
    }

    fn suite(&self) -> Suite {
        Suite::ChallengingGeometries
    }

    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        Some((vec![0.0; self.dim], self.ref_sd.clone()))
    }

    fn has_gaussian_marginals(&self) -> bool {
        true
    }
}
