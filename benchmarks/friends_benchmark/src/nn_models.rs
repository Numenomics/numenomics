//! Real-world neural network benchmarks for the Friends Benchmark suite:
//! 1. `DigitsBnn`: 8x8 UCI Optdigits handwritten digits (`64 -> 8 -> 10` tanh MLP, d = 612)
//! 2. `BreastCancerBnn`: UCI Breast Cancer Wisconsin (`30 -> 8 -> 1` tanh MLP, d = 259)
//!
//! Both provide:
//! - Exact unconstrained `log_density_grad(x, grad)` with hierarchical layer-wise scale priors
//!   (`log_tau_1, log_tau_2 ~ N(0, 1)`, `W_l ~ N(0, tau_l^2)`, biases `~ N(0, 2^2)`)
//! - L2-regularized MAP objective `map_log_density_grad(w, grad, prior_sigma)` for L-BFGS / Deep Ensemble
//! - Exact diagonal Fisher information `fisher_diag(w, prior_sigma)` for Diagonal Laplace
//! - Predictive & calibration evaluation (`Accuracy %`, `mean NLL`, `ELPD`, `10-bin ECE`)

use crate::breast_cancer_data;
use crate::digits_data;
use crate::models::{log_normal, log1p_exp, sigmoid};
use crate::nn_baselines::{PredictiveMetrics, expected_calibration_error};

// ---------------------------------------------------------------------------
// 1. Real Handwritten Digits BNN (8x8 UCI Optdigits, 64 -> 8 -> 10, d = 612)
// ---------------------------------------------------------------------------

pub struct DigitsBnn {
    pub x_train: Vec<[f64; 64]>,
    pub y_train: Vec<usize>,
    pub x_test: Vec<[f64; 64]>,
    pub y_test: Vec<usize>,
}

impl Default for DigitsBnn {
    fn default() -> Self {
        Self::new()
    }
}

impl DigitsBnn {
    pub const D_IN: usize = 64;
    pub const HIDDEN: usize = 8;
    pub const N_CLASSES: usize = 10;
    // W1: 8*64 = 512, b1: 8, W2: 10*8 = 80, b2: 10 => 610 weights/biases + 2 log_tau = 612
    pub const MAP_DIM: usize =
        Self::HIDDEN * Self::D_IN + Self::HIDDEN + Self::N_CLASSES * Self::HIDDEN + Self::N_CLASSES;
    pub const BNN_DIM: usize = Self::MAP_DIM + 2;

    const OFF_B1: usize = Self::HIDDEN * Self::D_IN; // 512
    const OFF_W2: usize = Self::OFF_B1 + Self::HIDDEN; // 520
    const OFF_B2: usize = Self::OFF_W2 + Self::N_CLASSES * Self::HIDDEN; // 600
    const IDX_LOG_TAU1: usize = Self::MAP_DIM; // 610
    const IDX_LOG_TAU2: usize = Self::MAP_DIM + 1; // 611

    pub fn new() -> Self {
        let n_tr = digits_data::N_TRAIN;
        let mut mean = [0.0_f64; 64];
        for row in &digits_data::TRAIN_X {
            for j in 0..64 {
                mean[j] += f64::from(row[j]);
            }
        }
        for m in &mut mean {
            *m /= n_tr as f64;
        }
        let mut sd = [0.0_f64; 64];
        for row in &digits_data::TRAIN_X {
            for j in 0..64 {
                let d = f64::from(row[j]) - mean[j];
                sd[j] += d * d;
            }
        }
        for s in &mut sd {
            *s = (*s / n_tr as f64).sqrt();
        }

        let standardize = |raw: &[u8; 64]| -> [f64; 64] {
            let mut out = [0.0_f64; 64];
            for j in 0..64 {
                if sd[j] > 1e-6 {
                    out[j] = (f64::from(raw[j]) - mean[j]) / sd[j];
                }
            }
            out
        };

        let x_train = digits_data::TRAIN_X.iter().map(standardize).collect();
        let y_train = digits_data::TRAIN_Y.iter().map(|&y| y as usize).collect();
        let x_test = digits_data::TEST_X.iter().map(standardize).collect();
        let y_test = digits_data::TEST_Y.iter().map(|&y| y as usize).collect();

        Self {
            x_train,
            y_train,
            x_test,
            y_test,
        }
    }

    pub fn dim(&self) -> usize {
        Self::BNN_DIM
    }

    pub fn map_dim(&self) -> usize {
        Self::MAP_DIM
    }

    /// Length of one hidden-unit block in blocked layout:
    /// `(W1[h, :] (64), b1[h] (1), W2[:, h] (10))`.
    pub const BLOCK_DIM: usize = Self::D_IN + 1 + Self::N_CLASSES;

    /// Exact hyperoctahedral symmetry group `B_8 = S_8 ⋉ {±1}^8` in blocked
    /// coordinates (see [`Self::symmetry_blocked_perm`]): permuting hidden
    /// units or flipping `(W1[h, :], b1[h], W2[:, h])` (odd `tanh`) leaves
    /// every logit — hence the likelihood and the isotropic-per-layer
    /// priors — exactly invariant. Refused at runtime by
    /// `verify_invariance` if ever called on a target breaking it.
    pub fn symmetry_group(
    ) -> Result<
        numenomics_vnext::symmetry::SymmetryGroup,
        numenomics_vnext::symmetry::SymmetryError,
    > {
        numenomics_vnext::symmetry::SymmetryGroup::hyperoctahedral(
            Self::BNN_DIM,
            Self::BLOCK_DIM,
            Self::HIDDEN,
        )
    }

    /// Blocked-layout permutation: `blocked[i] = original[perm[i]]`, grouping
    /// each hidden unit's scattered layer-major parameters contiguously,
    /// followed by the untouched remainder `(b2, log_tau_1, log_tau_2)`.
    pub fn symmetry_blocked_perm() -> Vec<usize> {
        let mut perm = Vec::with_capacity(Self::BNN_DIM);
        for h in 0..Self::HIDDEN {
            perm.extend(h * Self::D_IN..(h + 1) * Self::D_IN);
            perm.push(Self::OFF_B1 + h);
            for c in 0..Self::N_CLASSES {
                perm.push(Self::OFF_W2 + c * Self::HIDDEN + h);
            }
        }
        perm.extend(Self::OFF_B2..Self::BNN_DIM);
        perm
    }

    /// Forward pass returning 10 class logits. Works for both MAP (`len == 610`) and BNN (`len == 612`).
    pub fn forward_logits(&self, params: &[f64], x: &[f64; 64]) -> [f64; 10] {
        let mut a = [0.0_f64; Self::HIDDEN];
        for h in 0..Self::HIDDEN {
            let w_off = h * Self::D_IN;
            let mut z = params[Self::OFF_B1 + h];
            for j in 0..Self::D_IN {
                z += params[w_off + j] * x[j];
            }
            a[h] = z.tanh();
        }
        let mut logits = [0.0_f64; Self::N_CLASSES];
        for c in 0..Self::N_CLASSES {
            let w2_off = Self::OFF_W2 + c * Self::HIDDEN;
            let mut z = params[Self::OFF_B2 + c];
            for h in 0..Self::HIDDEN {
                z += params[w2_off + h] * a[h];
            }
            logits[c] = z;
        }
        logits
    }

    pub fn forward_probs(&self, params: &[f64], x: &[f64; 64]) -> [f64; 10] {
        softmax_10(&self.forward_logits(params, x))
    }

    /// Hierarchical Bayesian NN `log_density_grad` (d = 612).
    /// Priors:
    ///   log_tau_1, log_tau_2 ~ N(0, 1)
    ///   W1 ~ N(0, exp(2 * log_tau_1)), W2 ~ N(0, exp(2 * log_tau_2))
    ///   b1, b2 ~ N(0, 2^2)
    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != Self::BNN_DIM || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let lt1 = x[Self::IDX_LOG_TAU1];
        let lt2 = x[Self::IDX_LOG_TAU2];
        if !(-12.0..=8.0).contains(&lt1) || !(-12.0..=8.0).contains(&lt2) {
            return f64::NEG_INFINITY;
        }

        // log_tau_1, log_tau_2 ~ N(0, 1)
        let (lp_lt1, g_lt1) = log_normal(lt1, 0.0, 1.0);
        let (lp_lt2, g_lt2) = log_normal(lt2, 0.0, 1.0);
        let mut lp = lp_lt1 + lp_lt2;
        grad[Self::IDX_LOG_TAU1] += g_lt1;
        grad[Self::IDX_LOG_TAU2] += g_lt2;

        let inv_t1_sq = (-2.0 * lt1).exp();
        let inv_t2_sq = (-2.0 * lt2).exp();

        // Layer 1 weights W1 ~ N(0, tau_1^2)
        for i in 0..Self::OFF_B1 {
            let w = x[i];
            lp += -0.5 * w * w * inv_t1_sq - lt1;
            grad[i] += -w * inv_t1_sq;
            grad[Self::IDX_LOG_TAU1] += w * w * inv_t1_sq - 1.0;
        }
        // Layer 1 biases b1 ~ N(0, 2^2)
        for h in 0..Self::HIDDEN {
            let (lb, gb) = log_normal(x[Self::OFF_B1 + h], 0.0, 2.0);
            lp += lb;
            grad[Self::OFF_B1 + h] += gb;
        }
        // Layer 2 weights W2 ~ N(0, tau_2^2)
        for i in Self::OFF_W2..Self::OFF_B2 {
            let w = x[i];
            lp += -0.5 * w * w * inv_t2_sq - lt2;
            grad[i] += -w * inv_t2_sq;
            grad[Self::IDX_LOG_TAU2] += w * w * inv_t2_sq - 1.0;
        }
        // Layer 2 biases b2 ~ N(0, 2^2)
        for c in 0..Self::N_CLASSES {
            let (lb, gb) = log_normal(x[Self::OFF_B2 + c], 0.0, 2.0);
            lp += lb;
            grad[Self::OFF_B2 + c] += gb;
        }

        lp += self.accum_likelihood_grad(x, grad);
        lp
    }

    /// L2-regularized MAP objective `log_density_grad` (d = 610) for non-Bayesian baselines.
    pub fn map_log_density_grad(&self, w: &[f64], grad: &mut [f64], prior_sigma: f64) -> f64 {
        grad.fill(0.0);
        if w.len() != Self::MAP_DIM || w.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let inv_s2 = 1.0 / (prior_sigma * prior_sigma);
        let mut lp = 0.0_f64;
        for i in 0..Self::MAP_DIM {
            let wi = w[i];
            lp += -0.5 * wi * wi * inv_s2;
            grad[i] = -wi * inv_s2;
        }
        lp += self.accum_likelihood_grad(w, grad);
        lp
    }

    fn accum_likelihood_grad(&self, params: &[f64], grad: &mut [f64]) -> f64 {
        let mut ll = 0.0_f64;
        for (xi, &yi) in self.x_train.iter().zip(self.y_train.iter()) {
            let mut a = [0.0_f64; Self::HIDDEN];
            for h in 0..Self::HIDDEN {
                let w_off = h * Self::D_IN;
                let mut z = params[Self::OFF_B1 + h];
                for (&w, &xj) in params[w_off..w_off + Self::D_IN].iter().zip(xi.iter()) {
                    z += w * xj;
                }
                a[h] = z.tanh();
            }
            let mut logits = [0.0_f64; Self::N_CLASSES];
            for c in 0..Self::N_CLASSES {
                let w2_off = Self::OFF_W2 + c * Self::HIDDEN;
                let mut z = params[Self::OFF_B2 + c];
                for h in 0..Self::HIDDEN {
                    z += params[w2_off + h] * a[h];
                }
                logits[c] = z;
            }
            // One exp pass serves both the softmax probs and the logsumexp
            // (identical arithmetic to computing them separately).
            let (probs, lse) = softmax_10_logsumexp(&logits);
            ll += logits[yi] - lse;

            let mut g_a = [0.0_f64; Self::HIDDEN];
            for c in 0..Self::N_CLASSES {
                let g_logit = if c == yi { 1.0 - probs[c] } else { -probs[c] };
                grad[Self::OFF_B2 + c] += g_logit;
                let w2_off = Self::OFF_W2 + c * Self::HIDDEN;
                for h in 0..Self::HIDDEN {
                    grad[w2_off + h] += g_logit * a[h];
                    g_a[h] += g_logit * params[w2_off + h];
                }
            }
            for h in 0..Self::HIDDEN {
                let g_z = g_a[h] * (1.0 - a[h] * a[h]);
                grad[Self::OFF_B1 + h] += g_z;
                let w_off = h * Self::D_IN;
                for (&xj, g) in xi
                    .iter()
                    .zip(grad[w_off..w_off + Self::D_IN].iter_mut())
                {
                    *g += g_z * xj;
                }
            }
        }
        ll
    }

    /// Exact diagonal Fisher information + prior precision `1 / prior_sigma^2` at `w`.
    pub fn fisher_diag(&self, w: &[f64], prior_sigma: f64) -> Vec<f64> {
        let mut diag = vec![1.0 / (prior_sigma * prior_sigma); Self::MAP_DIM];
        let mut g_c = vec![0.0_f64; Self::MAP_DIM];
        // Reused per-sample accumulators (zero-filled each sample) instead of
        // allocating two `MAP_DIM` vectors per training point.
        let mut e_g = vec![0.0_f64; Self::MAP_DIM];
        let mut e_g2 = vec![0.0_f64; Self::MAP_DIM];
        for xi in &self.x_train {
            let mut a = [0.0_f64; Self::HIDDEN];
            for h in 0..Self::HIDDEN {
                let w_off = h * Self::D_IN;
                let mut z = w[Self::OFF_B1 + h];
                for j in 0..Self::D_IN {
                    z += w[w_off + j] * xi[j];
                }
                a[h] = z.tanh();
            }
            let mut logits = [0.0_f64; Self::N_CLASSES];
            for c in 0..Self::N_CLASSES {
                let w2_off = Self::OFF_W2 + c * Self::HIDDEN;
                let mut z = w[Self::OFF_B2 + c];
                for h in 0..Self::HIDDEN {
                    z += w[w2_off + h] * a[h];
                }
                logits[c] = z;
            }
            let probs = softmax_10(&logits);

            // For each class c, Fisher contribution is p_c * (g_c - E[g])^2.
            // Compute E[g^2] and (E[g])^2 per parameter via the 10 class Jacobians.
            e_g.fill(0.0);
            e_g2.fill(0.0);
            for c in 0..Self::N_CLASSES {
                let pc = probs[c];
                if pc < 1e-12 {
                    continue;
                }
                g_c.fill(0.0);
                g_c[Self::OFF_B2 + c] = 1.0;
                let w2_off = Self::OFF_W2 + c * Self::HIDDEN;
                for h in 0..Self::HIDDEN {
                    g_c[w2_off + h] = a[h];
                    let dz = w[w2_off + h] * (1.0 - a[h] * a[h]);
                    g_c[Self::OFF_B1 + h] = dz;
                    let w_off = h * Self::D_IN;
                    for j in 0..Self::D_IN {
                        g_c[w_off + j] = dz * xi[j];
                    }
                }
                for idx in 0..Self::MAP_DIM {
                    let v = g_c[idx];
                    if v != 0.0 {
                        e_g[idx] += pc * v;
                        e_g2[idx] += pc * v * v;
                    }
                }
            }
            for idx in 0..Self::MAP_DIM {
                diag[idx] += (e_g2[idx] - e_g[idx] * e_g[idx]).max(0.0);
            }
        }
        diag
    }

    pub fn evaluate_predictive(&self, draws: &[Vec<f64>]) -> PredictiveMetrics {
        if draws.is_empty() {
            return PredictiveMetrics {
                accuracy_pct: 0.0,
                mean_nll: f64::INFINITY,
                total_elpd: f64::NEG_INFINITY,
                ece_10bin: 1.0,
            };
        }
        let m = draws.len() as f64;
        let ln_s = m.ln();
        let mut total_elpd = 0.0_f64;
        let mut n_correct = 0_usize;
        let mut conf_correct = Vec::with_capacity(self.x_test.len());
        let mut log_probs_y = Vec::with_capacity(draws.len());

        for (xi, &yi) in self.x_test.iter().zip(self.y_test.iter()) {
            let mut mean_probs = [0.0_f64; Self::N_CLASSES];
            log_probs_y.clear();
            for d in draws {
                let logits = self.forward_logits(d, xi);
                let lse = logsumexp_10(&logits);
                log_probs_y.push(logits[yi] - lse);
                for c in 0..Self::N_CLASSES {
                    mean_probs[c] += (logits[c] - lse).exp();
                }
            }
            for mp in &mut mean_probs {
                *mp /= m;
            }
            total_elpd += logsumexp_slice(&log_probs_y) - ln_s;

            let mut best_c = 0;
            let mut best_p = mean_probs[0];
            for (c, &mp) in mean_probs.iter().enumerate().skip(1) {
                if mp > best_p {
                    best_p = mp;
                    best_c = c;
                }
            }
            let correct = best_c == yi;
            if correct {
                n_correct += 1;
            }
            conf_correct.push((best_p, correct));
        }
        let n_test = self.x_test.len() as f64;
        PredictiveMetrics {
            accuracy_pct: 100.0 * (n_correct as f64) / n_test,
            mean_nll: -total_elpd / n_test,
            total_elpd,
            ece_10bin: expected_calibration_error(&conf_correct),
        }
    }
}

#[inline]
fn logsumexp_10(logits: &[f64; 10]) -> f64 {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + logits.iter().map(|&z| (z - m).exp()).sum::<f64>().ln()
}

#[inline]
fn logsumexp_slice(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|&z| (z - m).exp()).sum::<f64>().ln()
}

#[inline]
fn ln_1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Softmax probabilities and logsumexp from a single exp pass; arithmetic
/// (max shift, sequential sum, `1/sum` scaling) is identical to computing
/// [`softmax_10`] and [`logsumexp_10`] separately.
#[inline]
fn softmax_10_logsumexp(logits: &[f64; 10]) -> ([f64; 10], f64) {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = [0.0_f64; 10];
    let mut sum = 0.0_f64;
    for c in 0..10 {
        let e = (logits[c] - m).exp();
        out[c] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in &mut out {
        *v *= inv;
    }
    (out, m + sum.ln())
}

#[inline]
fn softmax_10(logits: &[f64; 10]) -> [f64; 10] {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = [0.0_f64; 10];
    let mut sum = 0.0_f64;
    for c in 0..10 {
        let e = (logits[c] - m).exp();
        out[c] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in &mut out {
        *v *= inv;
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Real UCI Breast Cancer Tabular BNN (30 -> 8 -> 1, d = 259)
// ---------------------------------------------------------------------------

pub struct BreastCancerBnn {
    pub x_train: Vec<[f64; 30]>,
    pub y_train: Vec<f64>,
    pub x_test: Vec<[f64; 30]>,
    pub y_test: Vec<f64>,
}

impl Default for BreastCancerBnn {
    fn default() -> Self {
        Self::new()
    }
}

impl BreastCancerBnn {
    pub const D_IN: usize = 30;
    pub const HIDDEN: usize = 8;
    // W1: 8*30 = 240, b1: 8, W2: 8, b2: 1 => 257 weights/biases + 2 log_tau = 259
    pub const MAP_DIM: usize = Self::HIDDEN * Self::D_IN + Self::HIDDEN + Self::HIDDEN + 1;
    pub const BNN_DIM: usize = Self::MAP_DIM + 2;

    const OFF_B1: usize = Self::HIDDEN * Self::D_IN; // 240
    const OFF_W2: usize = Self::OFF_B1 + Self::HIDDEN; // 248
    const OFF_B2: usize = Self::OFF_W2 + Self::HIDDEN; // 256
    const IDX_LOG_TAU1: usize = Self::MAP_DIM; // 257
    const IDX_LOG_TAU2: usize = Self::MAP_DIM + 1; // 258

    pub fn new() -> Self {
        let n_tr = breast_cancer_data::N_TRAIN;
        let mut mean = [0.0_f64; 30];
        for row in &breast_cancer_data::TRAIN_X {
            for j in 0..30 {
                mean[j] += row[j];
            }
        }
        for m in &mut mean {
            *m /= n_tr as f64;
        }
        let mut sd = [0.0_f64; 30];
        for row in &breast_cancer_data::TRAIN_X {
            for j in 0..30 {
                let d = row[j] - mean[j];
                sd[j] += d * d;
            }
        }
        for s in &mut sd {
            *s = (*s / n_tr as f64).sqrt();
        }

        let standardize = |raw: &[f64; 30]| -> [f64; 30] {
            let mut out = [0.0_f64; 30];
            for j in 0..30 {
                if sd[j] > 1e-12 {
                    out[j] = (raw[j] - mean[j]) / sd[j];
                }
            }
            out
        };

        let x_train = breast_cancer_data::TRAIN_X
            .iter()
            .map(standardize)
            .collect();
        let y_train = breast_cancer_data::TRAIN_Y
            .iter()
            .map(|&y| f64::from(y))
            .collect();
        let x_test = breast_cancer_data::TEST_X.iter().map(standardize).collect();
        let y_test = breast_cancer_data::TEST_Y
            .iter()
            .map(|&y| f64::from(y))
            .collect();

        Self {
            x_train,
            y_train,
            x_test,
            y_test,
        }
    }

    pub fn dim(&self) -> usize {
        Self::BNN_DIM
    }

    pub fn map_dim(&self) -> usize {
        Self::MAP_DIM
    }

    /// Length of one hidden-unit block in blocked layout:
    /// `(W1[h, :] (30), b1[h] (1), W2[h] (1))`.
    pub const BLOCK_DIM: usize = Self::D_IN + 1 + 1;

    /// Exact hyperoctahedral symmetry group `B_8 = S_8 ⋉ {±1}^8` in blocked
    /// coordinates (see [`Self::symmetry_blocked_perm`]): permuting hidden
    /// units or flipping `(W1[h, :], b1[h], W2[h])` (odd `tanh`) leaves the
    /// logit — hence the likelihood and the isotropic-per-layer priors —
    /// exactly invariant. Refused at runtime by `verify_invariance` if ever
    /// called on a target breaking it.
    pub fn symmetry_group(
    ) -> Result<
        numenomics_vnext::symmetry::SymmetryGroup,
        numenomics_vnext::symmetry::SymmetryError,
    > {
        numenomics_vnext::symmetry::SymmetryGroup::hyperoctahedral(
            Self::BNN_DIM,
            Self::BLOCK_DIM,
            Self::HIDDEN,
        )
    }

    /// Blocked-layout permutation: `blocked[i] = original[perm[i]]`, grouping
    /// each hidden unit's scattered layer-major parameters contiguously,
    /// followed by the untouched remainder `(b2, log_tau_1, log_tau_2)`.
    pub fn symmetry_blocked_perm() -> Vec<usize> {
        let mut perm = Vec::with_capacity(Self::BNN_DIM);
        for h in 0..Self::HIDDEN {
            perm.extend(h * Self::D_IN..(h + 1) * Self::D_IN);
            perm.push(Self::OFF_B1 + h);
            perm.push(Self::OFF_W2 + h);
        }
        perm.extend(Self::OFF_B2..Self::BNN_DIM);
        perm
    }

    pub fn forward_logit(&self, params: &[f64], x: &[f64; 30]) -> f64 {
        let mut out = params[Self::OFF_B2];
        for h in 0..Self::HIDDEN {
            let w_off = h * Self::D_IN;
            let mut z = params[Self::OFF_B1 + h];
            for j in 0..Self::D_IN {
                z += params[w_off + j] * x[j];
            }
            out += params[Self::OFF_W2 + h] * z.tanh();
        }
        out
    }

    pub fn forward_prob(&self, params: &[f64], x: &[f64; 30]) -> f64 {
        sigmoid(self.forward_logit(params, x))
    }

    /// Hierarchical Bayesian NN `log_density_grad` (d = 259).
    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        if x.len() != Self::BNN_DIM || x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let lt1 = x[Self::IDX_LOG_TAU1];
        let lt2 = x[Self::IDX_LOG_TAU2];
        if !(-12.0..=8.0).contains(&lt1) || !(-12.0..=8.0).contains(&lt2) {
            return f64::NEG_INFINITY;
        }

        let (lp_lt1, g_lt1) = log_normal(lt1, 0.0, 1.0);
        let (lp_lt2, g_lt2) = log_normal(lt2, 0.0, 1.0);
        let mut lp = lp_lt1 + lp_lt2;
        grad[Self::IDX_LOG_TAU1] += g_lt1;
        grad[Self::IDX_LOG_TAU2] += g_lt2;

        let inv_t1_sq = (-2.0 * lt1).exp();
        let inv_t2_sq = (-2.0 * lt2).exp();

        for i in 0..Self::OFF_B1 {
            let w = x[i];
            lp += -0.5 * w * w * inv_t1_sq - lt1;
            grad[i] += -w * inv_t1_sq;
            grad[Self::IDX_LOG_TAU1] += w * w * inv_t1_sq - 1.0;
        }
        for h in 0..Self::HIDDEN {
            let (lb, gb) = log_normal(x[Self::OFF_B1 + h], 0.0, 2.0);
            lp += lb;
            grad[Self::OFF_B1 + h] += gb;
        }
        for h in 0..Self::HIDDEN {
            let w = x[Self::OFF_W2 + h];
            lp += -0.5 * w * w * inv_t2_sq - lt2;
            grad[Self::OFF_W2 + h] += -w * inv_t2_sq;
            grad[Self::IDX_LOG_TAU2] += w * w * inv_t2_sq - 1.0;
        }
        let (lb2, gb2) = log_normal(x[Self::OFF_B2], 0.0, 2.0);
        lp += lb2;
        grad[Self::OFF_B2] += gb2;

        lp += self.accum_likelihood_grad(x, grad);
        lp
    }

    /// L2-regularized MAP objective `log_density_grad` (d = 257).
    pub fn map_log_density_grad(&self, w: &[f64], grad: &mut [f64], prior_sigma: f64) -> f64 {
        grad.fill(0.0);
        if w.len() != Self::MAP_DIM || w.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let inv_s2 = 1.0 / (prior_sigma * prior_sigma);
        let mut lp = 0.0_f64;
        for i in 0..Self::MAP_DIM {
            let wi = w[i];
            lp += -0.5 * wi * wi * inv_s2;
            grad[i] = -wi * inv_s2;
        }
        lp += self.accum_likelihood_grad(w, grad);
        lp
    }

    fn accum_likelihood_grad(&self, params: &[f64], grad: &mut [f64]) -> f64 {
        let mut ll = 0.0_f64;
        for (xi, &yi) in self.x_train.iter().zip(self.y_train.iter()) {
            let mut a = [0.0_f64; Self::HIDDEN];
            let mut logit = params[Self::OFF_B2];
            for h in 0..Self::HIDDEN {
                let w_off = h * Self::D_IN;
                let mut z = params[Self::OFF_B1 + h];
                for (&w, &xj) in params[w_off..w_off + Self::D_IN].iter().zip(xi.iter()) {
                    z += w * xj;
                }
                let th = z.tanh();
                a[h] = th;
                logit += params[Self::OFF_W2 + h] * th;
            }
            let p = sigmoid(logit);
            ll += yi * logit - log1p_exp(logit);
            let g_logit = yi - p;
            grad[Self::OFF_B2] += g_logit;
            for h in 0..Self::HIDDEN {
                grad[Self::OFF_W2 + h] += g_logit * a[h];
                let g_z = g_logit * params[Self::OFF_W2 + h] * (1.0 - a[h] * a[h]);
                grad[Self::OFF_B1 + h] += g_z;
                let w_off = h * Self::D_IN;
                for (&xj, g) in xi
                    .iter()
                    .zip(grad[w_off..w_off + Self::D_IN].iter_mut())
                {
                    *g += g_z * xj;
                }
            }
        }
        ll
    }

    /// Exact diagonal Fisher information + prior precision `1 / prior_sigma^2` at `w`.
    pub fn fisher_diag(&self, w: &[f64], prior_sigma: f64) -> Vec<f64> {
        let mut diag = vec![1.0 / (prior_sigma * prior_sigma); Self::MAP_DIM];
        for xi in &self.x_train {
            let mut a = [0.0_f64; Self::HIDDEN];
            let mut logit = w[Self::OFF_B2];
            for h in 0..Self::HIDDEN {
                let w_off = h * Self::D_IN;
                let mut z = w[Self::OFF_B1 + h];
                for j in 0..Self::D_IN {
                    z += w[w_off + j] * xi[j];
                }
                let th = z.tanh();
                a[h] = th;
                logit += w[Self::OFF_W2 + h] * th;
            }
            let p = sigmoid(logit);
            let w_fish = p * (1.0 - p);
            diag[Self::OFF_B2] += w_fish;
            for h in 0..Self::HIDDEN {
                diag[Self::OFF_W2 + h] += w_fish * a[h] * a[h];
                let dz = w[Self::OFF_W2 + h] * (1.0 - a[h] * a[h]);
                let dz2 = w_fish * dz * dz;
                diag[Self::OFF_B1 + h] += dz2;
                let w_off = h * Self::D_IN;
                for j in 0..Self::D_IN {
                    diag[w_off + j] += dz2 * xi[j] * xi[j];
                }
            }
        }
        diag
    }

    pub fn evaluate_predictive(&self, draws: &[Vec<f64>]) -> PredictiveMetrics {
        if draws.is_empty() {
            return PredictiveMetrics {
                accuracy_pct: 0.0,
                mean_nll: f64::INFINITY,
                total_elpd: f64::NEG_INFINITY,
                ece_10bin: 1.0,
            };
        }
        let m = draws.len() as f64;
        let ln_s = m.ln();
        let mut total_elpd = 0.0_f64;
        let mut n_correct = 0_usize;
        let mut conf_correct = Vec::with_capacity(self.x_test.len());
        let mut log_probs_y = Vec::with_capacity(draws.len());

        for (xi, &yi) in self.x_test.iter().zip(self.y_test.iter()) {
            let y_sign = if yi > 0.5 { 1.0 } else { -1.0 };
            let mut p1_mean = 0.0_f64;
            log_probs_y.clear();
            for d in draws {
                let logit = self.forward_logit(d, xi);
                log_probs_y.push(-ln_1p_exp(-y_sign * logit));
                p1_mean += sigmoid(logit);
            }
            p1_mean /= m;
            total_elpd += logsumexp_slice(&log_probs_y) - ln_s;

            let pred_1 = p1_mean >= 0.5;
            let true_1 = yi > 0.5;
            let correct = pred_1 == true_1;
            if correct {
                n_correct += 1;
            }
            let conf = if pred_1 { p1_mean } else { 1.0 - p1_mean };
            conf_correct.push((conf, correct));
        }
        let n_test = self.x_test.len() as f64;
        PredictiveMetrics {
            accuracy_pct: 100.0 * (n_correct as f64) / n_test,
            mean_nll: -total_elpd / n_test,
            total_elpd,
            ece_10bin: expected_calibration_error(&conf_correct),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn_baselines::BaselineRng;

    fn check_grad_fd<F>(dim: usize, x: &[f64], f: F, name: &str)
    where
        F: Fn(&[f64], &mut [f64]) -> f64,
    {
        let mut g = vec![0.0_f64; dim];
        let lp = f(x, &mut g);
        assert!(lp.is_finite(), "{name}: lp not finite");
        let eps = 1e-5;
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        let mut dummy = vec![0.0_f64; dim];
        for i in 0..dim {
            xp[i] = x[i] + eps;
            xm[i] = x[i] - eps;
            let fd = (f(&xp, &mut dummy) - f(&xm, &mut dummy)) / (2.0 * eps);
            xp[i] = x[i];
            xm[i] = x[i];
            let err = (g[i] - fd).abs();
            assert!(
                err < 1e-6 * (1.0 + fd.abs()),
                "{name} coord {i}: analytic={} fd={} err={err}",
                g[i],
                fd
            );
        }
    }

    #[test]
    fn verify_digits_bnn_and_map_gradients() {
        let m = DigitsBnn::new();
        assert_eq!(m.dim(), 612);
        assert_eq!(m.map_dim(), 610);
        let mut rng = BaselineRng::new(101);
        let mut x: Vec<f64> = (0..m.dim()).map(|_| 0.15 * rng.normal()).collect();
        x[DigitsBnn::IDX_LOG_TAU1] = -0.35;
        x[DigitsBnn::IDX_LOG_TAU2] = 0.25;
        check_grad_fd(m.dim(), &x, |p, g| m.log_density_grad(p, g), "digits_bnn");
        check_grad_fd(
            m.map_dim(),
            &x[..m.map_dim()],
            |p, g| m.map_log_density_grad(p, g, 1.0),
            "digits_map",
        );
    }

    #[test]
    fn verify_breast_cancer_bnn_and_map_gradients() {
        let m = BreastCancerBnn::new();
        assert_eq!(m.dim(), 259);
        assert_eq!(m.map_dim(), 257);
        let mut rng = BaselineRng::new(202);
        let mut x: Vec<f64> = (0..m.dim()).map(|_| 0.15 * rng.normal()).collect();
        x[BreastCancerBnn::IDX_LOG_TAU1] = -0.4;
        x[BreastCancerBnn::IDX_LOG_TAU2] = 0.15;
        check_grad_fd(
            m.dim(),
            &x,
            |p, g| m.log_density_grad(p, g),
            "breast_cancer_bnn",
        );
        check_grad_fd(
            m.map_dim(),
            &x[..m.map_dim()],
            |p, g| m.map_log_density_grad(p, g, 1.0),
            "breast_cancer_map",
        );
    }

    #[test]
    fn symmetry_quotient_structure_verified_for_real_bnns() {
        use numenomics_vnext::symmetry::{CoordinatePermutation, PermutedTarget};
        use numenomics_vnext::target::FnTarget;

        // Digits (64 -> 8 -> 10): group audit + generator function invariance.
        {
            let m = DigitsBnn::new();
            let group = DigitsBnn::symmetry_group().unwrap();
            assert_eq!(group.dim(), m.dim());
            let perm = CoordinatePermutation::new(m.dim(), DigitsBnn::symmetry_blocked_perm())
                .unwrap();
            let target = FnTarget::new(
                m.dim(),
                |x: &[f64]| {
                    let mut g = vec![0.0; x.len()];
                    m.log_density_grad(x, &mut g)
                },
                |x: &[f64], g: &mut [f64]| m.log_density_grad(x, g),
            );
            let blocked = PermutedTarget::new(&target, &perm);
            let report = group
                .verify_invariance(&blocked, &vec![0.0; m.dim()], 7)
                .unwrap();
            assert!(report.n_checked > 0);
            // Every generator leaves all test logits invariant (to rounding).
            let mut rng = BaselineRng::new(303);
            let orig: Vec<f64> = (0..m.dim()).map(|_| 0.3 * rng.normal()).collect();
            let blocked_x = perm.apply(&orig).unwrap();
            for generator in group.generators() {
                let moved_orig = perm
                    .apply_inverse(&group.apply(&blocked_x, &generator).unwrap())
                    .unwrap();
                for xi in m.x_test.iter().take(4) {
                    let a = m.forward_logits(&orig, xi);
                    let b = m.forward_logits(&moved_orig, xi);
                    for c in 0..10 {
                        assert!(
                            (a[c] - b[c]).abs() < 1e-9 * (1.0 + a[c].abs()),
                            "digits generator logit drift class {c}"
                        );
                    }
                }
            }
        }

        // Breast cancer (30 -> 8 -> 1): group audit + generator invariance.
        {
            let m = BreastCancerBnn::new();
            let group = BreastCancerBnn::symmetry_group().unwrap();
            assert_eq!(group.dim(), m.dim());
            let perm =
                CoordinatePermutation::new(m.dim(), BreastCancerBnn::symmetry_blocked_perm())
                    .unwrap();
            let target = FnTarget::new(
                m.dim(),
                |x: &[f64]| {
                    let mut g = vec![0.0; x.len()];
                    m.log_density_grad(x, &mut g)
                },
                |x: &[f64], g: &mut [f64]| m.log_density_grad(x, g),
            );
            let blocked = PermutedTarget::new(&target, &perm);
            let report = group
                .verify_invariance(&blocked, &vec![0.0; m.dim()], 11)
                .unwrap();
            assert!(report.n_checked > 0);
            let mut rng = BaselineRng::new(404);
            let orig: Vec<f64> = (0..m.dim()).map(|_| 0.3 * rng.normal()).collect();
            let blocked_x = perm.apply(&orig).unwrap();
            for generator in group.generators() {
                let moved_orig = perm
                    .apply_inverse(&group.apply(&blocked_x, &generator).unwrap())
                    .unwrap();
                for xi in m.x_test.iter().take(4) {
                    let a = m.forward_logit(&orig, xi);
                    let b = m.forward_logit(&moved_orig, xi);
                    assert!(
                        (a - b).abs() < 1e-9 * (1.0 + a.abs()),
                        "breast generator logit drift {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn verify_dataset_integrity() {
        let d = DigitsBnn::new();
        assert_eq!(d.x_train.len(), 500);
        assert_eq!(d.x_test.len(), 300);
        let mut tr_counts = [0_usize; 10];
        for &y in &d.y_train {
            assert!(y < 10);
            tr_counts[y] += 1;
        }
        assert!(tr_counts.iter().all(|&c| (45..=55).contains(&c)));
        let mut te_counts = [0_usize; 10];
        for &y in &d.y_test {
            assert!(y < 10);
            te_counts[y] += 1;
        }
        assert!(te_counts.iter().all(|&c| (25..=35).contains(&c)));
        assert!(d.x_train.iter().flatten().all(|v| v.is_finite()));
        assert!(d.x_test.iter().flatten().all(|v| v.is_finite()));

        let bc = BreastCancerBnn::new();
        assert_eq!(bc.x_train.len(), 455);
        assert_eq!(bc.x_test.len(), 114);
        assert!(bc.x_train.iter().flatten().all(|v| v.is_finite()));
        assert!(bc.x_test.iter().flatten().all(|v| v.is_finite()));
        assert!(bc.y_train.iter().all(|&y| y == 0.0 || y == 1.0));
        assert!(bc.y_test.iter().all(|&y| y == 0.0 || y == 1.0));
    }

    #[test]
    fn verify_exact_nll_without_probability_floor() {
        // Digits: zero weights with incorrect-class bias 1000 -> NLL ~ 1000 (not 34.5388).
        let mut d = DigitsBnn::new();
        d.x_test.truncate(10);
        d.y_test = vec![0; 10];
        let mut params_d = vec![0.0_f64; d.map_dim()];
        params_d[DigitsBnn::OFF_B2 + 1] = 1000.0;
        let metrics_d = d.evaluate_predictive(&[params_d]);
        assert!(
            (metrics_d.mean_nll - 1000.0).abs() < 1e-6,
            "digits NLL should be ~1000.0, got {}",
            metrics_d.mean_nll
        );

        // Breast cancer: zero weights with incorrect-class bias 100 -> NLL ~ 100 (not 34.5388).
        let mut bc = BreastCancerBnn::new();
        bc.x_test.truncate(10);
        bc.y_test = vec![0.0; 10];
        let mut params_bc = vec![0.0_f64; bc.map_dim()];
        params_bc[BreastCancerBnn::OFF_B2] = 100.0;
        let metrics_bc = bc.evaluate_predictive(&[params_bc]);
        assert!(
            (metrics_bc.mean_nll - 100.0).abs() < 1e-6,
            "breast cancer NLL should be ~100.0, got {}",
            metrics_bc.mean_nll
        );
    }
}
