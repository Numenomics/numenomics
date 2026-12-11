//! Non-Bayesian & approximate-Bayesian NN baselines:
//! - Two-loop L-BFGS MAP optimizer with Armijo backtracking line search
//! - 5-member Deep Ensemble
//! - Diagonal Fisher/Gauss-Newton Laplace approximation
//! - Predictive & calibration metrics (Accuracy, NLL, ELPD, 10-bin ECE)

use std::f64::consts::PI;

/// Deterministic PRNG for ensemble initialization and Laplace sampling.
pub struct BaselineRng(u64);

impl BaselineRng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PredictiveMetrics {
    pub accuracy_pct: f64,
    pub mean_nll: f64,
    pub total_elpd: f64,
    pub ece_10bin: f64,
}

/// Compute 10-bin Expected Calibration Error from `(confidence, is_correct)` pairs.
pub fn expected_calibration_error(conf_correct: &[(f64, bool)]) -> f64 {
    if conf_correct.is_empty() {
        return f64::NAN;
    }
    let mut bin_count = [0_usize; 10];
    let mut bin_conf = [0.0_f64; 10];
    let mut bin_acc = [0.0_f64; 10];
    for &(conf, correct) in conf_correct {
        let c = conf.clamp(0.0, 1.0);
        let b = ((c * 10.0).floor() as usize).min(9);
        bin_count[b] += 1;
        bin_conf[b] += c;
        if correct {
            bin_acc[b] += 1.0;
        }
    }
    let n = conf_correct.len() as f64;
    let mut ece = 0.0_f64;
    for b in 0..10 {
        if bin_count[b] > 0 {
            let cnt = bin_count[b] as f64;
            let avg_conf = bin_conf[b] / cnt;
            let avg_acc = bin_acc[b] / cnt;
            ece += (cnt / n) * (avg_acc - avg_conf).abs();
        }
    }
    ece
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Maximize `log_density_grad(x, grad)` using two-loop L-BFGS (minimizing `-log_density`).
/// Returns `(best_x, best_log_density, n_evals)`.
pub fn lbfgs_maximize<F>(
    x0: &[f64],
    mut log_density_grad: F,
    max_iters: usize,
    grad_tol: f64,
) -> (Vec<f64>, f64, u64)
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = x0.len();
    let m_hist = 10_usize;
    let mut x = x0.to_vec();
    let mut g_lp = vec![0.0_f64; dim];
    let mut evals = 1_u64;
    let mut lp = log_density_grad(&x, &mut g_lp);
    let mut f = -lp;
    let mut g: Vec<f64> = g_lp.iter().map(|&v| -v).collect();

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);

    for _iter in 0..max_iters {
        let g_norm = dot(&g, &g).sqrt();
        if g_norm <= grad_tol || !g_norm.is_finite() {
            break;
        }

        // Two-loop recursion for search direction q = -H_k * g
        let mut q = g.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0_f64; k];
        for i in (0..k).rev() {
            alpha[i] = rho_hist[i] * dot(&s_hist[i], &q);
            for j in 0..dim {
                q[j] -= alpha[i] * y_hist[i][j];
            }
        }
        let gamma = if k > 0 {
            let yy = dot(&y_hist[k - 1], &y_hist[k - 1]);
            if yy > 1e-16 {
                dot(&s_hist[k - 1], &y_hist[k - 1]) / yy
            } else {
                1.0
            }
        } else {
            1.0 / g_norm.max(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..k {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..dim {
                r[j] += s_hist[i][j] * (alpha[i] - beta);
            }
        }
        // Descent direction d = -r
        let mut d: Vec<f64> = r.iter().map(|&v| -v).collect();
        let mut slope = dot(&g, &d);
        if slope >= 0.0 || !slope.is_finite() {
            // Fall back to steepest descent
            d = g.iter().map(|&v| -v).collect();
            slope = -dot(&g, &g);
        }

        // Armijo backtracking line search
        let mut step = 1.0_f64;
        let c1 = 1e-4;
        let mut x_next = vec![0.0_f64; dim];
        let mut g_next_lp = vec![0.0_f64; dim];
        let mut lp_next = f64::NEG_INFINITY;
        let mut accepted = false;
        for _ls in 0..30 {
            for j in 0..dim {
                x_next[j] = x[j] + step * d[j];
            }
            evals += 1;
            lp_next = log_density_grad(&x_next, &mut g_next_lp);
            let f_next = -lp_next;
            if f_next.is_finite() && f_next <= f + c1 * step * slope {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let g_next: Vec<f64> = g_next_lp.iter().map(|&v| -v).collect();
        let s: Vec<f64> = (0..dim).map(|j| x_next[j] - x[j]).collect();
        let y: Vec<f64> = (0..dim).map(|j| g_next[j] - g[j]).collect();
        let sy = dot(&s, &y);
        if sy > 1e-12 * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() {
            if s_hist.len() == m_hist {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            rho_hist.push(1.0 / sy);
            s_hist.push(s);
            y_hist.push(y);
        }

        x = x_next;
        lp = lp_next;
        f = -lp;
        g = g_next;
    }

    (x, lp, evals)
}

/// Train a K-member Deep Ensemble with L-BFGS MAP from deterministic initializations.
pub fn train_deep_ensemble<F>(
    dim: usize,
    n_members: usize,
    init_scale: f64,
    seed: u64,
    mut log_density_grad: F,
    max_iters: usize,
) -> (Vec<Vec<f64>>, u64)
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let mut rng = BaselineRng::new(seed);
    let mut members = Vec::with_capacity(n_members);
    let mut total_evals = 0_u64;
    for _ in 0..n_members {
        let x0: Vec<f64> = (0..dim).map(|_| init_scale * rng.normal()).collect();
        let (x_map, _lp, evals) = lbfgs_maximize(&x0, &mut log_density_grad, max_iters, 1e-4);
        total_evals += evals;
        members.push(x_map);
    }
    (members, total_evals)
}

/// Draw `n_draws` samples from a Diagonal Laplace posterior `N(x_map, diag(precision)^{-1})`.
pub fn sample_diagonal_laplace(
    x_map: &[f64],
    precision_diag: &[f64],
    n_draws: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut rng = BaselineRng::new(seed);
    let stds: Vec<f64> = precision_diag
        .iter()
        .map(|&p| 1.0 / p.max(1e-6).sqrt())
        .collect();
    (0..n_draws)
        .map(|_| {
            x_map
                .iter()
                .zip(stds.iter())
                .map(|(&m, &s)| m + s * rng.normal())
                .collect()
        })
        .collect()
}
