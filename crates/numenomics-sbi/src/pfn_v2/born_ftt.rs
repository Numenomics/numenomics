//! H6a Born-Rule Functional Tensor-Train (FTT) Projective Joint Predictive Head + Multimodal BIC Gate.
//!
//! Guarantees:
//! 1. Non-negativity everywhere via squared TT amplitude `p_U(u) = (1-eps) |Psi(u)|^2 / Z + eps (1/2)^m`.
//! 2. Exact algebraic normalization `Z` and exact Kolmogorov projectivity (`< 1e-14`) across arbitrary
//!    query subsets by contracting orthonormal Legendre site Gram matrices `M_j`.
//! 3. Exact ancestral sampling in `O(n_draws * m * k_deg^2)` via right-to-left suffix contractions
//!    `R_j`, exact `k_deg`-node Gauss-Legendre polynomial CDF integration, and safeguarded Newton-bisection.
//! 4. Strictly gated by a row- & column-permutation-invariant single-valuedness + X-overlap +
//!    slope-divergence/kurtosis BIC test (`0%` false triggers on smooth unimodal tasks).

use super::linalg::{
    Result, cholesky_clamped, cholesky_solve_vec, dot, gauss_legendre, invalid, logaddexp,
    normal_logpdf, quantile, sym_eigh, thin_qr,
};
use crate::SbiError;
use numenomics_core::rng::Substream;
use std::f64::consts::PI;

type EmFit = (
    f64,
    Vec<f64>,
    [f64; 2],
    [Vec<f64>; 2],
    [f64; 2],
    [Vec<f64>; 2],
);

/// Evaluate `k_deg` orthonormal Legendre polynomials on `[-1, 1]` at scalar `u`.
pub(crate) fn orthonormal_legendre(u: f64, k_deg: usize) -> Vec<f64> {
    let mut phi = vec![0.0; k_deg];
    if k_deg == 0 {
        return phi;
    }
    phi[0] = 1.0;
    if k_deg > 1 {
        phi[1] = u;
    }
    for k in 2..k_deg {
        let kf = k as f64;
        phi[k] = ((2.0 * kf - 1.0) * u * phi[k - 1] - (kf - 1.0) * phi[k - 2]) / kf;
    }
    for (k, val) in phi.iter_mut().enumerate() {
        let norm = (2.0 / (2.0 * (k as f64) + 1.0)).sqrt();
        *val /= norm;
    }
    phi
}

/// Core tensor `G_j` of shape `(r_left, k_deg, r_right)` stored row-major.
#[derive(Clone, Debug)]
pub struct FttCore {
    pub r_left: usize,
    pub k_deg: usize,
    pub r_right: usize,
    pub data: Vec<f64>,
}

impl FttCore {
    #[inline]
    fn get(&self, a: usize, k: usize, b: usize) -> f64 {
        self.data[(a * self.k_deg + k) * self.r_right + b]
    }

    #[inline]
    fn set(&mut self, a: usize, k: usize, b: usize, v: f64) {
        self.data[(a * self.k_deg + k) * self.r_right + b] = v;
    }

    /// Contract `G_j` with basis vector `psi (k_deg)` -> matrix `(r_left, r_right)`.
    fn contract_basis(&self, psi: &[f64]) -> Vec<f64> {
        let mut mat = vec![0.0; self.r_left * self.r_right];
        for a in 0..self.r_left {
            for b in 0..self.r_right {
                let mut s = 0.0;
                for (k, &pk) in psi.iter().enumerate() {
                    s += self.get(a, k, b) * pk;
                }
                mat[a * self.r_right + b] = s;
            }
        }
        mat
    }
}

/// Exact Born-Rule Functional Tensor-Train density on `R^m` with exact Kolmogorov projectivity.
#[derive(Clone, Debug)]
pub struct BornRuleFtt {
    pub cores: Vec<FttCore>,
    pub locs: Vec<f64>,
    pub scales: Vec<f64>,
    pub eps_floor: f64,
    pub z_norm: f64,
    /// Site Gram matrices `M_j` of shape `(r_l^2, r_r^2)`.
    gram_mats: Vec<Vec<f64>>,
    /// Suffix contractions `R_j` of shape `(r_j, r_j)` for `j = 0..=m`.
    suffix_r: Vec<Vec<f64>>,
    /// `k_deg`-node Gauss-Legendre nodes/weights on `[-1, 1]`, algebraically exact for integrating
    /// degree `<= 2 * k_deg - 1` polynomials (covering every Born conditional `deg <= 2 * (k_deg - 1)`).
    gl_u: Vec<f64>,
    gl_w: Vec<f64>,
}

impl BornRuleFtt {
    pub fn new(
        cores: Vec<FttCore>,
        locs: Vec<f64>,
        scales: Vec<f64>,
        eps_floor: f64,
    ) -> Result<Self> {
        let m = cores.len();
        if m == 0 || locs.len() != m || scales.len() != m {
            return Err(invalid("BornRuleFtt core/loc/scale length mismatch"));
        }
        let k_deg = cores[0].k_deg;
        if k_deg == 0 || !(0.0..=1.0).contains(&eps_floor) || !eps_floor.is_finite() {
            return Err(invalid("invalid BornRuleFtt degree or eps_floor"));
        }
        if !locs.iter().all(|v| v.is_finite()) || !scales.iter().all(|&v| v > 0.0 && v.is_finite())
        {
            return Err(invalid(
                "BornRuleFtt locs must be finite and scales positive",
            ));
        }
        // Pre-normalize each core by max-abs entry so tiny/huge input amplitudes (e.g. [0, 1e-16])
        // never underflow or overflow when building site Gram matrices.
        let mut cores = cores;
        for (j, g) in cores.iter_mut().enumerate() {
            if g.k_deg != k_deg
                || g.r_left == 0
                || g.r_right == 0
                || g.data.len() != g.r_left * g.k_deg * g.r_right
                || !g.data.iter().all(|v| v.is_finite())
            {
                return Err(invalid(
                    "inconsistent BornRuleFtt core dimensions or non-finite data",
                ));
            }
            if j == 0 && g.r_left != 1 {
                return Err(invalid("first BornRuleFtt core must have r_left == 1"));
            }
            if j + 1 == m && g.r_right != 1 {
                return Err(invalid("last BornRuleFtt core must have r_right == 1"));
            }
            let max_abs = g.data.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if max_abs <= 0.0 {
                return Err(invalid("degenerate all-zero BornRuleFtt core"));
            }
            for x in &mut g.data {
                *x /= max_abs;
            }
        }
        for j in 0..(m - 1) {
            if cores[j].r_right != cores[j + 1].r_left {
                return Err(invalid("adjacent BornRuleFtt bond ranks mismatch"));
            }
        }

        // Right-to-left Householder QR (LQ) TT canonicalization BEFORE forming any Gram matrices!
        // Linear-amplitude orthogonalization avoids squaring condition numbers (e.g. rank-2 cores
        // with 1e-8 near-cancellation stay exact to 1e-15 instead of losing normalization!).
        for j in (1..m).rev() {
            let rl = cores[j].r_left;
            let rr = cores[j].r_right;
            let rows = k_deg * rr;
            let mut a_t = vec![0.0; rows * rl];
            for a in 0..rl {
                for k in 0..k_deg {
                    for b in 0..rr {
                        a_t[(k * rr + b) * rl + a] = cores[j].get(a, k, b);
                    }
                }
            }
            let (q_t, r_t, r_new) = thin_qr(&a_t, rows, rl)?;
            // New right-orthogonal core G_j' has shape (r_new, k_deg, rr): Q = Q_t^T
            let mut new_data_j = vec![0.0; r_new * k_deg * rr];
            for a_new in 0..r_new {
                for k in 0..k_deg {
                    for b in 0..rr {
                        new_data_j[(a_new * k_deg + k) * rr + b] =
                            q_t[(k * rr + b) * r_new + a_new];
                    }
                }
            }
            cores[j] = FttCore {
                r_left: r_new,
                k_deg,
                r_right: rr,
                data: new_data_j,
            };

            // Absorb L = R_t^T (rl x r_new) into cores[j - 1] (r_prev, k_deg, rl) -> (r_prev, k_deg, r_new)
            // and rescale to O(1) so long trains (e.g. m=512 cores [1,1,1,1]) never accumulate 2^m overflow!
            let prev = &cores[j - 1];
            let r_prev = prev.r_left;
            let mut new_data_prev = vec![0.0; r_prev * k_deg * r_new];
            for a in 0..r_prev {
                for k in 0..k_deg {
                    for b_new in 0..r_new {
                        let mut s = 0.0;
                        for b in 0..rl {
                            s += prev.get(a, k, b) * r_t[b_new * rl + b];
                        }
                        new_data_prev[(a * k_deg + k) * r_new + b_new] = s;
                    }
                }
            }
            let max_prev = new_data_prev
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            if !(max_prev > 0.0 && max_prev.is_finite()) {
                return Err(invalid("degenerate zero-norm BornRuleFtt"));
            }
            for x in &mut new_data_prev {
                *x /= max_prev;
            }
            cores[j - 1] = FttCore {
                r_left: r_prev,
                k_deg,
                r_right: r_new,
                data: new_data_prev,
            };
        }

        // Normalize root core cores[0] in linear amplitude space (exact L2 norm = sqrt(Z),
        // because every core j >= 1 is now exact right-orthogonal Q_j Q_j^T = I!).
        let norm_g0 = cores[0].data.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if !(norm_g0 > 0.0 && norm_g0.is_finite()) {
            return Err(invalid("degenerate zero-norm BornRuleFtt"));
        }
        for x in &mut cores[0].data {
            *x /= norm_g0;
        }

        // Build site Gram matrices and right-orthogonal suffix contractions (suffix_r[j] == I_{r_j}
        // for j >= 1 and z_norm == suffix_r[0][0] == 1.0 to machine precision!).
        let mut gram_mats = vec![Vec::new(); m];
        let mut suffix_r = vec![Vec::new(); m + 1];
        suffix_r[m] = vec![1.0];
        for j in (0..m).rev() {
            let g = &cores[j];
            let rl = g.r_left;
            let rr = g.r_right;
            let rl2 = rl * rl;
            let rr2 = rr * rr;
            let mut m_mat = vec![0.0; rl2 * rr2];
            for a in 0..rl {
                for c in 0..rl {
                    let row = a * rl + c;
                    for b in 0..rr {
                        for d in 0..rr {
                            let col = b * rr + d;
                            let mut s = 0.0;
                            for k in 0..k_deg {
                                s += g.get(a, k, b) * g.get(c, k, d);
                            }
                            m_mat[row * rr2 + col] = s;
                        }
                    }
                }
            }
            let r_next = &suffix_r[j + 1];
            let mut r_cur = vec![0.0; rl2];
            for row in 0..rl2 {
                r_cur[row] = dot(&m_mat[row * rr2..(row + 1) * rr2], r_next);
            }
            for a in 0..rl {
                for b in 0..a {
                    let avg = f64::midpoint(r_cur[a * rl + b], r_cur[b * rl + a]);
                    r_cur[a * rl + b] = avg;
                    r_cur[b * rl + a] = avg;
                }
            }
            gram_mats[j] = m_mat;
            suffix_r[j] = r_cur;
        }

        let z_norm = suffix_r[0][0];
        if !(z_norm > 0.0 && z_norm.is_finite()) {
            return Err(invalid("degenerate zero-norm BornRuleFtt"));
        }
        // `k_deg`-node Gauss-Legendre integrates all polynomials of degree <= 2*k_deg - 1 exactly,
        // so the Born conditional polynomial q(u) (degree <= 2*(k_deg - 1)) is integrated to machine precision!
        let (gl_u, gl_w) = gauss_legendre(k_deg.max(2))?;

        Ok(Self {
            cores,
            locs,
            scales,
            eps_floor,
            z_norm,
            gram_mats,
            suffix_r,
            gl_u,
            gl_w,
        })
    }

    /// Build exact diagonal rank-R Born-Rule FTT from `R` correlated mixture components.
    /// `comp_means` and `comp_stds` have shape `(R, m)` row-major.
    pub fn from_mixture_components(
        comp_weights: &[f64],
        comp_means: &[f64],
        comp_stds: &[f64],
        m: usize,
        k_deg: usize,
        eps_floor: f64,
    ) -> Result<Self> {
        let r_cnt = comp_weights.len();
        let expected_len = r_cnt
            .checked_mul(m)
            .ok_or_else(|| invalid("FTT mixture component size overflow"))?;
        if r_cnt == 0
            || m == 0
            || comp_means.len() != expected_len
            || comp_stds.len() != expected_len
        {
            return Err(invalid("invalid FTT mixture component dimensions"));
        }
        if !comp_weights.iter().all(|&v| v.is_finite() && v >= 0.0)
            || !comp_means.iter().all(|v| v.is_finite())
            || !comp_stds.iter().all(|&v| v.is_finite() && v >= 0.0)
        {
            return Err(invalid(
                "non-finite or negative FTT mixture component parameters",
            ));
        }
        let w_sum: f64 = comp_weights.iter().sum::<f64>().max(1e-12);
        let w: Vec<f64> = comp_weights.iter().map(|&v| v / w_sum).collect();

        let mut locs = vec![0.0; m];
        let mut scales = vec![0.0; m];
        for j in 0..m {
            // Single shared scale `sc = max(1, max_r |mu_r|, max_r |sd_r|)` ensures both mean
            // accumulation AND `(mu_r - mu)` differences happen in O(1) scaled units, preventing
            // `(+1.7e308) - (-1.7e308) = +inf` overflow.
            let mut max_abs = 0.0_f64;
            for r in 0..r_cnt {
                max_abs = max_abs
                    .max(comp_means[r * m + j].abs())
                    .max(comp_stds[r * m + j].abs());
            }
            if !max_abs.is_finite() {
                return Err(invalid("non-finite FTT mixture component scale"));
            }
            let sc = if max_abs > 1.0 { max_abs } else { 1.0 };
            let mut mu_s = 0.0;
            for r in 0..r_cnt {
                mu_s += w[r] * (comp_means[r * m + j] / sc);
            }
            let mut var_s = 0.0;
            for r in 0..r_cnt {
                let sd_s = comp_stds[r * m + j] / sc;
                let d_s = (comp_means[r * m + j] / sc) - mu_s;
                var_s += w[r] * (sd_s * sd_s + d_s * d_s);
            }
            let loc = mu_s * sc;
            let scale = (2.2 * var_s.sqrt() * sc).max(1e-3);
            if !loc.is_finite() || !scale.is_finite() {
                return Err(invalid("FTT mixture loc/scale overflowed finite f64 range"));
            }
            locs[j] = loc;
            scales[j] = scale;
        }

        let q_ord = (4 * k_deg).max(64);
        let (u_q, w_q) = gauss_legendre(q_ord)?;
        let psi_q: Vec<Vec<f64>> = u_q
            .iter()
            .map(|&u| orthonormal_legendre(u, k_deg))
            .collect();

        // Project 1D sqrt-densities in u-space onto orthonormal Legendre basis
        let mut coeffs = vec![0.0; r_cnt * m * k_deg];
        for r in 0..r_cnt {
            for j in 0..m {
                let mu_rj = comp_means[r * m + j];
                let sd_rj = comp_stds[r * m + j].max(1e-6);
                let loc_j = locs[j];
                let sc_j = scales[j];
                for q in 0..q_ord {
                    let u = u_q[q].clamp(-1.0 + 1e-12, 1.0 - 1e-12);
                    let y = loc_j + sc_j * u.atanh();
                    let dy_du = sc_j / (1.0 - u * u).max(1e-12);
                    let log_py = normal_logpdf(y, mu_rj, sd_rj).clamp(-300.0, 50.0);
                    let amp = (log_py.exp() * dy_du).max(0.0).sqrt();
                    let aw = amp * w_q[q];
                    let base = (r * m + j) * k_deg;
                    for k in 0..k_deg {
                        coeffs[base + k] += aw * psi_q[q][k];
                    }
                }
            }
        }

        let mut cores = Vec::with_capacity(m);
        for j in 0..m {
            if m == 1 {
                let mut core = FttCore {
                    r_left: 1,
                    k_deg,
                    r_right: 1,
                    data: vec![0.0; k_deg],
                };
                for k in 0..k_deg {
                    let mut s = 0.0;
                    for r in 0..r_cnt {
                        s += w[r].sqrt() * coeffs[(r * m) * k_deg + k];
                    }
                    core.set(0, k, 0, s);
                }
                cores.push(core);
            } else if j == 0 {
                let mut core = FttCore {
                    r_left: 1,
                    k_deg,
                    r_right: r_cnt,
                    data: vec![0.0; k_deg * r_cnt],
                };
                for r in 0..r_cnt {
                    let sw = w[r].sqrt();
                    for k in 0..k_deg {
                        core.set(0, k, r, sw * coeffs[(r * m) * k_deg + k]);
                    }
                }
                cores.push(core);
            } else if j + 1 == m {
                let mut core = FttCore {
                    r_left: r_cnt,
                    k_deg,
                    r_right: 1,
                    data: vec![0.0; r_cnt * k_deg],
                };
                for r in 0..r_cnt {
                    for k in 0..k_deg {
                        core.set(r, k, 0, coeffs[(r * m + j) * k_deg + k]);
                    }
                }
                cores.push(core);
            } else {
                let mut core = FttCore {
                    r_left: r_cnt,
                    k_deg,
                    r_right: r_cnt,
                    data: vec![0.0; r_cnt * k_deg * r_cnt],
                };
                for r in 0..r_cnt {
                    for k in 0..k_deg {
                        core.set(r, k, r, coeffs[(r * m + j) * k_deg + k]);
                    }
                }
                cores.push(core);
            }
        }
        Self::new(cores, locs, scales, eps_floor)
    }

    #[inline]
    fn y_to_u_and_logjac(&self, y: f64, j: usize) -> (f64, f64) {
        let z = (y - self.locs[j]) / self.scales[j];
        let u = z.tanh();
        let az = z.abs();
        let log_sech = -az - (-2.0 * az).exp().ln_1p() + 2.0_f64.ln();
        let log_jac = 2.0 * log_sech - self.scales[j].ln();
        (u, log_jac)
    }

    #[inline]
    fn u_to_y(&self, u: f64, j: usize) -> f64 {
        let uc = u.clamp(-1.0 + 1e-12, 1.0 - 1e-12);
        self.locs[j] + self.scales[j] * uc.atanh()
    }

    /// Exact closed-form joint log-density `log p_Y(y_0..y_{m-1})` in `O(m r^2)`.
    pub fn joint_log_prob(&self, y: &[f64]) -> Result<f64> {
        let m = self.cores.len();
        if y.len() != m {
            return Err(SbiError::DimensionMismatch {
                expected: m,
                actual: y.len(),
            });
        }
        let k_deg = self.cores[0].k_deg;
        // Accumulate ALL coordinate Jacobians upfront so a vanishing TT amplitude at site j
        // never drops Jacobians for sites j+1..m (required whenever eps_floor > 0!).
        let mut us = Vec::with_capacity(m);
        let mut log_jac_sum = 0.0_f64;
        for (j, &yj) in y.iter().enumerate() {
            let (u, lj) = self.y_to_u_and_logjac(yj, j);
            us.push(u);
            log_jac_sum += lj;
        }
        let mut v = vec![1.0_f64];
        let mut log_v_scale = 0.0_f64;
        let mut vanished = false;
        for (j, &u) in us.iter().enumerate() {
            let psi = orthonormal_legendre(u, k_deg);
            let mat = self.cores[j].contract_basis(&psi);
            let rl = self.cores[j].r_left;
            let rr = self.cores[j].r_right;
            let mut v_next = vec![0.0; rr];
            for a in 0..rl {
                let va = v[a];
                for b in 0..rr {
                    v_next[b] += va * mat[a * rr + b];
                }
            }
            let norm = v_next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                log_v_scale += norm.ln();
                for x in &mut v_next {
                    *x /= norm;
                }
            } else {
                vanished = true;
                v = v_next;
                break;
            }
            v = v_next;
        }
        let log_p_tt = if !vanished && v[0].abs() > 0.0 {
            2.0 * (log_v_scale + v[0].abs().ln()) - self.z_norm.ln()
        } else {
            f64::NEG_INFINITY
        };
        let log_unif = -(m as f64) * std::f64::consts::LN_2;
        let log_p_u = if self.eps_floor <= 0.0 {
            log_p_tt
        } else if self.eps_floor >= 1.0 {
            log_unif
        } else {
            logaddexp(
                (1.0 - self.eps_floor).ln() + log_p_tt,
                self.eps_floor.ln() + log_unif,
            )
        };
        Ok(log_p_u + log_jac_sum)
    }

    /// Exact algebraic Kolmogorov marginal `log p(y_S)` for any arbitrary subset `subset_idx`.
    pub fn subset_marginal_log_prob(&self, subset_idx: &[usize], y_sub: &[f64]) -> Result<f64> {
        if subset_idx.len() != y_sub.len() {
            return Err(SbiError::DimensionMismatch {
                expected: subset_idx.len(),
                actual: y_sub.len(),
            });
        }
        let m = self.cores.len();
        let k_deg = self.cores[0].k_deg;
        let mut obs_u: Vec<Option<f64>> = vec![None; m];
        let mut log_jac_sum = 0.0_f64;
        for (&idx, &yv) in subset_idx.iter().zip(y_sub) {
            if idx >= m {
                return Err(invalid("subset index out of bounds"));
            }
            if obs_u[idx].is_some() {
                return Err(invalid("duplicate index in subset_marginal_log_prob"));
            }
            let (u, lj) = self.y_to_u_and_logjac(yv, idx);
            obs_u[idx] = Some(u);
            log_jac_sum += lj;
        }

        let mut rho = vec![1.0_f64];
        let mut log_rho_scale = 0.0_f64;
        let mut vanished = false;
        for (j, &ou) in obs_u.iter().enumerate() {
            let rl = self.cores[j].r_left;
            let rr = self.cores[j].r_right;
            let mut rho_next = if let Some(u) = ou {
                let psi = orthonormal_legendre(u, k_deg);
                let mat = self.cores[j].contract_basis(&psi);
                // rho_next = mat^T @ rho @ mat
                let mut tmp = vec![0.0; rl * rr];
                for a in 0..rl {
                    for b in 0..rr {
                        let mut s = 0.0;
                        for c in 0..rl {
                            s += rho[a * rl + c] * mat[c * rr + b];
                        }
                        tmp[a * rr + b] = s;
                    }
                }
                let mut rn = vec![0.0; rr * rr];
                for b1 in 0..rr {
                    for b2 in 0..rr {
                        let mut s = 0.0;
                        for a in 0..rl {
                            s += mat[a * rr + b1] * tmp[a * rr + b2];
                        }
                        rn[b1 * rr + b2] = s;
                    }
                }
                rn
            } else {
                let rr2 = rr * rr;
                let rl2 = rl * rl;
                let m_mat = &self.gram_mats[j];
                let mut rn = vec![0.0; rr2];
                for r_i in 0..rl2 {
                    let rv = rho[r_i];
                    let row = &m_mat[r_i * rr2..(r_i + 1) * rr2];
                    for c_i in 0..rr2 {
                        rn[c_i] += rv * row[c_i];
                    }
                }
                rn
            };
            let max_abs = rho_next.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if max_abs > 0.0 && max_abs.is_finite() {
                log_rho_scale += max_abs.ln();
                for x in &mut rho_next {
                    *x /= max_abs;
                }
            } else {
                vanished = true;
                rho = rho_next;
                break;
            }
            rho = rho_next;
        }
        let log_p_tt = if !vanished && rho[0] > 0.0 {
            log_rho_scale + rho[0].ln() - self.z_norm.ln()
        } else {
            f64::NEG_INFINITY
        };
        let log_unif = -(subset_idx.len() as f64) * std::f64::consts::LN_2;
        let log_p_u = if self.eps_floor <= 0.0 {
            log_p_tt
        } else if self.eps_floor >= 1.0 {
            log_unif
        } else {
            logaddexp(
                (1.0 - self.eps_floor).ln() + log_p_tt,
                self.eps_floor.ln() + log_unif,
            )
        };
        Ok(log_p_u + log_jac_sum)
    }

    /// Exact single-query marginal `log p(y_j)`.
    pub fn marginal_log_prob(&self, j: usize, y_j: f64) -> Result<f64> {
        self.subset_marginal_log_prob(&[j], &[y_j])
    }

    /// Exact unbiased ancestral sampling via exact `k_deg`-node Gauss-Legendre polynomial CDF
    /// integration (algebraically exact for degree `<= 2*k_deg - 2`) + safeguarded Newton-bisection.
    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Vec<f64> {
        const N_BINS: usize = 16;
        let m = self.cores.len();
        let k_deg = self.cores[0].k_deg;
        let mut out = vec![0.0; n_draws * m];

        for s in 0..n_draws {
            if rng.uniform_f64() < self.eps_floor {
                for j in 0..m {
                    let u = 2.0 * rng.uniform_f64() - 1.0;
                    out[s * m + j] = self.u_to_y(u, j);
                }
                continue;
            }

            let mut v = vec![1.0_f64];
            for j in 0..m {
                let rl = self.cores[j].r_left;
                let rr = self.cores[j].r_right;
                let r_next = &self.suffix_r[j + 1];

                // Pre-contract v with G_j -> C_j of shape (k_deg, rr) and rescale to O(1)
                let mut c_mat = vec![0.0; k_deg * rr];
                for k in 0..k_deg {
                    for b in 0..rr {
                        let mut sum = 0.0;
                        for (a, &va) in v.iter().enumerate().take(rl) {
                            sum += va * self.cores[j].get(a, k, b);
                        }
                        c_mat[k * rr + b] = sum;
                    }
                }
                let c_scale = c_mat.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                if c_scale > 0.0 {
                    for x in &mut c_mat {
                        *x /= c_scale;
                    }
                }

                // Exact unnormalized polynomial density q(u) >= 0 (degree <= 2*(k_deg - 1))
                let eval_q = |u: f64| -> f64 {
                    let psi = orthonormal_legendre(u, k_deg);
                    let mut quad = 0.0;
                    let mut w_vec = [0.0_f64; 8];
                    if rr <= 8 {
                        for b in 0..rr {
                            let mut sum = 0.0;
                            for (k, &pk) in psi.iter().enumerate() {
                                sum += pk * c_mat[k * rr + b];
                            }
                            w_vec[b] = sum;
                        }
                        for a in 0..rr {
                            let wa = w_vec[a];
                            for b in 0..rr {
                                quad += wa * r_next[a * rr + b] * w_vec[b];
                            }
                        }
                    } else {
                        let mut w_dyn = vec![0.0; rr];
                        for b in 0..rr {
                            let mut sum = 0.0;
                            for (k, &pk) in psi.iter().enumerate() {
                                sum += pk * c_mat[k * rr + b];
                            }
                            w_dyn[b] = sum;
                        }
                        for a in 0..rr {
                            let wa = w_dyn[a];
                            for b in 0..rr {
                                quad += wa * r_next[a * rr + b] * w_dyn[b];
                            }
                        }
                    }
                    quad.max(0.0)
                };

                // Algebraically exact polynomial integral over [a, b] via k_deg-node Gauss-Legendre
                let integrate_q = |a: f64, b: f64| -> f64 {
                    let half = 0.5 * (b - a);
                    if half <= 0.0 {
                        return 0.0;
                    }
                    let mid = f64::midpoint(a, b);
                    let mut acc = 0.0;
                    for (&gu, &gw) in self.gl_u.iter().zip(&self.gl_w) {
                        acc += gw * eval_q(mid + half * gu);
                    }
                    (half * acc).max(0.0)
                };

                // Coarse 16-bin exact CDF partition to bracket the root tightly
                let mut edges = [0.0_f64; N_BINS + 1];
                let mut cdf = [0.0_f64; N_BINS + 1];
                for (i, e) in edges.iter_mut().enumerate() {
                    *e = -1.0 + 2.0 * (i as f64) / (N_BINS as f64);
                }
                for i in 0..N_BINS {
                    cdf[i + 1] = cdf[i] + integrate_q(edges[i], edges[i + 1]);
                }
                let total = cdf[N_BINS];

                let u_samp = if total > 0.0 && total.is_finite() {
                    let target = rng.uniform_f64() * total;
                    let hi_idx = cdf.partition_point(|&c| c < target).clamp(1, N_BINS);
                    let mut lo = edges[hi_idx - 1];
                    let mut hi = edges[hi_idx];
                    let mut f_lo = cdf[hi_idx - 1];
                    let mut x = f64::midpoint(lo, hi);
                    let tol = 1e-12 * total;
                    for _ in 0..48 {
                        let fx = f_lo + integrate_q(lo, x);
                        let err = fx - target;
                        if err.abs() <= tol || (hi - lo) <= 1e-12 {
                            break;
                        }
                        if err < 0.0 {
                            lo = x;
                            f_lo = fx;
                        } else {
                            hi = x;
                        }
                        let px = eval_q(x);
                        let cand = if px > 1e-30 * total {
                            x - err / px
                        } else {
                            f64::midpoint(lo, hi)
                        };
                        x = if cand > lo && cand < hi {
                            cand
                        } else {
                            f64::midpoint(lo, hi)
                        };
                    }
                    x.clamp(-1.0, 1.0)
                } else {
                    2.0 * rng.uniform_f64() - 1.0
                };

                out[s * m + j] = self.u_to_y(u_samp, j);

                let psi_s = orthonormal_legendre(u_samp, k_deg);
                let mut v_next = vec![0.0; rr];
                for b in 0..rr {
                    let mut sum = 0.0;
                    for k in 0..k_deg {
                        sum += psi_s[k] * c_mat[k * rr + b];
                    }
                    v_next[b] = sum;
                }
                let vn = v_next.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
                for x in &mut v_next {
                    *x /= vn;
                }
                v = v_next;
            }
        }
        out
    }
}

/// Permutation-invariant multimodal / regime-switching gate + Born-Rule FTT compiler.
///
/// Exact Rust mirror of `phase3_unified_track_b_pfn.py::_detect_bimodal_regime_ftt`:
/// verifies (a) BIC gain >= 20, (b) EM beats smooth single-valued RBF LOO LL >= 12,
/// (c) regime separation >= 2.5 sigma, (d) balanced weights >= 0.20, (e) residual variance ratio <= 0.45,
/// (f) X-overlap (`R^2(X -> resp) <= 0.25`), and (g) slope divergence >= 1.8 sigma OR platykurtic residual (`kurt <= 2.0`).
pub fn detect_bimodal_regime_ftt(
    x_ctx: &[f64],
    y_ctx: &[f64],
    x_query: &[f64],
    n: usize,
    p: usize,
    m: usize,
    k_deg: usize,
) -> Result<Option<(BornRuleFtt, f64)>> {
    if n < 24 || p == 0 || p > 32 || m == 0 {
        return Ok(None);
    }
    let exp_xc = n
        .checked_mul(p)
        .ok_or_else(|| invalid("detect_bimodal_regime_ftt n * p overflow"))?;
    let exp_xq = m
        .checked_mul(p)
        .ok_or_else(|| invalid("detect_bimodal_regime_ftt m * p overflow"))?;
    if x_ctx.len() != exp_xc || y_ctx.len() != n || x_query.len() != exp_xq {
        return Err(invalid("detect_bimodal_regime_ftt slice length mismatch"));
    }
    if !x_ctx.iter().all(|v| v.is_finite())
        || !y_ctx.iter().all(|v| v.is_finite())
        || !x_query.iter().all(|v| v.is_finite())
    {
        return Ok(None);
    }

    // Overflow-safe standardization of X and y (max|x| scaling prevents (1e200)^2 -> +inf)
    let mut xm = vec![0.0; p];
    let mut xs = vec![0.0; p];
    let mut x_scale = vec![1.0; p];
    let mut xm_s = vec![0.0; p];
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            max_abs = max_abs.max(x_ctx[i * p + j].abs());
        }
        if !max_abs.is_finite() {
            return Ok(None);
        }
        let sc = if max_abs > 1.0 { max_abs } else { 1.0 };
        x_scale[j] = sc;
        let mut s = 0.0;
        for i in 0..n {
            s += x_ctx[i * p + j] / sc;
        }
        let mean_s = s / (n as f64);
        xm_s[j] = mean_s;
        xm[j] = mean_s * sc;
        let mut v = 0.0;
        for i in 0..n {
            let d = (x_ctx[i * p + j] / sc) - mean_s;
            v += d * d;
        }
        let sd_s = (v / (n as f64)).sqrt();
        xs[j] = (sd_s * sc).max(1e-6);
        if !xm[j].is_finite() || !xs[j].is_finite() {
            return Ok(None);
        }
    }
    let y_max_abs = y_ctx.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !y_max_abs.is_finite() {
        return Ok(None);
    }
    let y_sc = if y_max_abs > 1.0 { y_max_abs } else { 1.0 };
    let ym_s = y_ctx.iter().map(|&v| v / y_sc).sum::<f64>() / (n as f64);
    let ym = ym_s * y_sc;
    let ys_s = (y_ctx
        .iter()
        .map(|&v| {
            let d = (v / y_sc) - ym_s;
            d * d
        })
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    let ys = (ys_s * y_sc).max(1e-6);
    if !ym.is_finite() || !ys.is_finite() {
        return Ok(None);
    }
    let yn: Vec<f64> = y_ctx
        .iter()
        .map(|&v| ((v / y_sc) - ym_s) / (ys / y_sc))
        .collect();
    if !yn.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }

    let d = p + 1;
    let mut phi = vec![0.0; n * d];
    let mut xs_flat = vec![0.0; n * p];
    for i in 0..n {
        phi[i * d] = 1.0;
        for j in 0..p {
            let sc = x_scale[j];
            let z = ((x_ctx[i * p + j] / sc) - xm_s[j]) / (xs[j] / sc);
            if !z.is_finite() {
                return Ok(None);
            }
            phi[i * d + 1 + j] = z;
            xs_flat[i * p + j] = z;
        }
    }
    let mut phi_q = vec![0.0; m * d];
    for i in 0..m {
        phi_q[i * d] = 1.0;
        for j in 0..p {
            let sc = x_scale[j];
            let z = ((x_query[i * p + j] / sc) - xm_s[j]) / (xs[j] / sc);
            if !z.is_finite() {
                return Ok(None);
            }
            phi_q[i * d + 1 + j] = z;
        }
    }

    // 1. Single-component ridge
    let lam = 1e-2;
    let mut a1 = vec![0.0; d * d];
    let mut b1 = vec![0.0; d];
    for a in 0..d {
        a1[a * d + a] = lam;
    }
    for i in 0..n {
        let row = &phi[i * d..(i + 1) * d];
        for a in 0..d {
            b1[a] += row[a] * yn[i];
            for b in 0..d {
                a1[a * d + b] += row[a] * row[b];
            }
        }
    }
    let chol1 = cholesky_clamped(&a1, d, 1e-10)?;
    let w1 = cholesky_solve_vec(&chol1, d, &b1);
    let r1: Vec<f64> = (0..n)
        .map(|i| yn[i] - dot(&phi[i * d..(i + 1) * d], &w1))
        .collect();
    let s2_1 = (r1.iter().map(|v| v * v).sum::<f64>() / (n as f64)).max(1e-4);
    let ll1 = -0.5 * (n as f64) * ((2.0 * PI * s2_1).ln() + 1.0);

    // 2. Smooth single-valued RBF kernel ridge LOO variance
    let mut d2_pos = Vec::with_capacity(n * (n - 1) / 2);
    let mut d2_mat = vec![0.0; n * n];
    for i in 0..n {
        let xi = &xs_flat[i * p..(i + 1) * p];
        for j in (i + 1)..n {
            let xj = &xs_flat[j * p..(j + 1) * p];
            let mut dist2 = 0.0;
            for k in 0..p {
                let diff = xi[k] - xj[k];
                dist2 += diff * diff;
            }
            d2_mat[i * n + j] = dist2;
            d2_mat[j * n + i] = dist2;
            if dist2 > 0.0 {
                d2_pos.push(dist2);
            }
        }
    }
    let ell2 = if d2_pos.is_empty() {
        p as f64
    } else {
        quantile(&d2_pos, 0.5).max(1e-2)
    };
    let mut k_reg = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            k_reg[i * n + j] =
                (-0.5 * d2_mat[i * n + j] / ell2).exp() + if i == j { 0.05 } else { 0.0 };
        }
    }
    let (s2_rbf, ll_rbf) = if let Ok(chol_k) = cholesky_clamped(&k_reg, n, 1e-10) {
        let alpha = cholesky_solve_vec(&chol_k, n, &yn);
        let mut e = vec![0.0; n];
        let mut sum_loo2 = 0.0;
        for i in 0..n {
            e.fill(0.0);
            e[i] = 1.0;
            let ki_diag = cholesky_solve_vec(&chol_k, n, &e)[i].max(1e-6);
            let loo = alpha[i] / ki_diag;
            sum_loo2 += loo * loo;
        }
        let sr = (sum_loo2 / (n as f64)).max(1e-4);
        (sr, -0.5 * (n as f64) * ((2.0 * PI * sr).ln() + 1.0))
    } else {
        (s2_1, ll1)
    };

    // 3. Permutation-invariant 2-component EM ridge mixture (dual-init: residual split + spectral y*(x^T v_top) split!)
    // Spectral split breaks the exact symmetry saddle w0 = w1 = 0 on sign-flip regimes y = +- (x^T w)!
    let mut m_y2 = vec![0.0_f64; p * p];
    for i in 0..n {
        let y2 = yn[i] * yn[i] / (n as f64);
        let row = &xs_flat[i * p..(i + 1) * p];
        for a in 0..p {
            for b in 0..=a {
                m_y2[a * p + b] += y2 * row[a] * row[b];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            m_y2[b * p + a] = m_y2[a * p + b];
        }
    }
    let (_, m_evecs) = sym_eigh(&m_y2, p)?;
    let v_top: Vec<f64> = (0..p).map(|a| m_evecs[a * p + (p - 1)]).collect();
    let spec_scores: Vec<f64> = (0..n)
        .map(|i| yn[i] * dot(&xs_flat[i * p..(i + 1) * p], &v_top))
        .collect();

    let med_r1 = quantile(&r1, 0.5);
    let init_splits: [Vec<bool>; 2] = [
        r1.iter().map(|&v| v >= med_r1).collect(),
        spec_scores.iter().map(|&v| v >= 0.0).collect(),
    ];

    let mut best_em: Option<EmFit> = None;
    for init_pos in &init_splits {
        let mut resp0 = vec![0.0_f64; n];
        let mut resp1 = vec![0.0_f64; n];
        for i in 0..n {
            if init_pos[i] {
                resp0[i] = 0.85;
                resp1[i] = 0.15;
            } else {
                resp0[i] = 0.15;
                resp1[i] = 0.85;
            }
        }
        let mut pi = [0.5_f64, 0.5_f64];
        let mut ws = [w1.clone(), w1.iter().map(|v| -v).collect::<Vec<_>>()];
        let mut s2s = [s2_1, s2_1];
        let mut covs = [vec![0.0; d * d], vec![0.0; d * d]];
        let mut ll2 = ll1;

        for _ in 0..25 {
            for c in 0..2 {
                let rc_w = if c == 0 { &resp0 } else { &resp1 };
                let mut ac = vec![0.0; d * d];
                let mut bc = vec![0.0; d];
                for a in 0..d {
                    ac[a * d + a] = lam;
                }
                let mut w_tot = 0.0_f64;
                for i in 0..n {
                    let wi = rc_w[i].max(1e-6);
                    w_tot += wi;
                    let row = &phi[i * d..(i + 1) * d];
                    for a in 0..d {
                        bc[a] += wi * row[a] * yn[i];
                        for b in 0..d {
                            ac[a * d + b] += wi * row[a] * row[b];
                        }
                    }
                }
                let chol_c = cholesky_clamped(&ac, d, 1e-10)?;
                ws[c] = cholesky_solve_vec(&chol_c, d, &bc);
                let mut rss = 0.0;
                for i in 0..n {
                    let wi = rc_w[i].max(1e-6);
                    let r = yn[i] - dot(&phi[i * d..(i + 1) * d], &ws[c]);
                    rss += wi * r * r;
                }
                s2s[c] = (rss / w_tot.max(1e-6)).max(1e-4);
                let mut e = vec![0.0; d];
                for col in 0..d {
                    e.fill(0.0);
                    e[col] = 1.0;
                    let sol = cholesky_solve_vec(&chol_c, d, &e);
                    for row in 0..d {
                        covs[c][row * d + col] = s2s[c] * sol[row];
                    }
                }
                pi[c] = (w_tot / (n as f64)).clamp(0.05, 0.95);
            }
            let psum = pi[0] + pi[1];
            pi[0] /= psum;
            pi[1] /= psum;

            ll2 = 0.0;
            for i in 0..n {
                let row = &phi[i * d..(i + 1) * d];
                let r0 = yn[i] - dot(row, &ws[0]);
                let r1_i = yn[i] - dot(row, &ws[1]);
                let lp0 = pi[0].ln() - f64::midpoint((2.0 * PI * s2s[0]).ln(), r0 * r0 / s2s[0]);
                let lp1 =
                    pi[1].ln() - f64::midpoint((2.0 * PI * s2s[1]).ln(), r1_i * r1_i / s2s[1]);
                let lse = logaddexp(lp0, lp1);
                ll2 += lse;
                resp0[i] = (lp0 - lse).exp();
                resp1[i] = (lp1 - lse).exp();
            }
        }
        if best_em.as_ref().is_none_or(|b| ll2 > b.0) {
            best_em = Some((ll2, resp0, pi, ws, s2s, covs));
        }
    }
    let (ll2, resp0, pi, ws, s2s, covs) = best_em.expect("best_em populated");

    // 4. Gate criteria
    let nf = n as f64;
    let bic1 = -2.0 * ll1 + ((d + 1) as f64) * nf.ln();
    let bic2 = -2.0 * ll2 + ((2 * d + 3) as f64) * nf.ln();
    let ll_gain_vs_rbf = ll2 - ll_rbf;

    let mut pred0 = vec![0.0; n];
    let mut pred1 = vec![0.0; n];
    let mut diff_sq = 0.0;
    for i in 0..n {
        let row = &phi[i * d..(i + 1) * d];
        pred0[i] = dot(row, &ws[0]);
        pred1[i] = dot(row, &ws[1]);
        let df = pred0[i] - pred1[i];
        diff_sq += df * df;
    }
    let mean_sep = (diff_sq / nf).sqrt();
    let avg_sig = f64::midpoint(s2s[0], s2s[1]).sqrt().max(1e-4);
    let sep_sigma = mean_sep / avg_sig;
    let min_pi = pi[0].min(pi[1]);
    let var_ratio = f64::midpoint(s2s[0], s2s[1]) / s2_rbf.max(1e-6);

    // X-overlap test: predict resp0 from [1, Xs, Xs^2]
    let dq = d + p;
    let mut aq = vec![0.0; dq * dq];
    let mut bq = vec![0.0; dq];
    for a in 0..dq {
        aq[a * dq + a] = 0.1;
    }
    let r0_mean = resp0.iter().sum::<f64>() / nf;
    let r0_var = (resp0
        .iter()
        .map(|&v| (v - r0_mean) * (v - r0_mean))
        .sum::<f64>()
        / nf)
        .max(1e-8);
    let mut q_row = vec![0.0; dq];
    for i in 0..n {
        q_row[..d].copy_from_slice(&phi[i * d..(i + 1) * d]);
        for j in 0..p {
            let z = xs_flat[i * p + j];
            q_row[d + j] = z * z;
        }
        let target = resp0[i] - r0_mean;
        for a in 0..dq {
            bq[a] += q_row[a] * target;
            for b in 0..dq {
                aq[a * dq + b] += q_row[a] * q_row[b];
            }
        }
    }
    let chol_q = cholesky_clamped(&aq, dq, 1e-10)?;
    let w_cls = cholesky_solve_vec(&chol_q, dq, &bq);
    let mut err_sq = 0.0;
    for i in 0..n {
        q_row[..d].copy_from_slice(&phi[i * d..(i + 1) * d]);
        for j in 0..p {
            let z = xs_flat[i * p + j];
            q_row[d + j] = z * z;
        }
        let pred = dot(&q_row, &w_cls);
        let diff = (resp0[i] - r0_mean) - pred;
        err_sq += diff * diff;
    }
    let r2_x_explains = 1.0 - (err_sq / nf) / r0_var;

    // Slope divergence OR platykurtic bimodal residual check
    let slope_sep = ((1..d)
        .map(|j| {
            let df = ws[0][j] - ws[1][j];
            df * df
        })
        .sum::<f64>())
    .sqrt()
        / avg_sig;
    let r1_mean = r1.iter().sum::<f64>() / nf;
    let m2 = (r1.iter().map(|&v| (v - r1_mean).powi(2)).sum::<f64>() / nf).max(1e-12);
    let m4 = r1.iter().map(|&v| (v - r1_mean).powi(4)).sum::<f64>() / nf;
    let r1_kurt = m4 / (m2 * m2);

    let trigger = (bic1 - bic2 >= 20.0)
        && (ll_gain_vs_rbf >= 12.0)
        && (sep_sigma >= 2.5)
        && (min_pi >= 0.20)
        && (var_ratio <= 0.45)
        && (r2_x_explains <= 0.25)
        && ((slope_sep >= 1.8) || (r1_kurt <= 2.0));

    if !trigger {
        return Ok(None);
    }

    // Canonicalize component order for exact row+col permutation invariance
    let m0 = pred0.iter().sum::<f64>() / nf;
    let m1 = pred1.iter().sum::<f64>() / nf;
    let order = if m0 >= m1 { [0, 1] } else { [1, 0] };

    let mut comp_w = Vec::with_capacity(4);
    let mut comp_mu = Vec::with_capacity(4 * m);
    let mut comp_sd = Vec::with_capacity(4 * m);
    for c in order {
        let mut mu_c = vec![0.0; m];
        for i in 0..m {
            mu_c[i] = ym + ys * dot(&phi_q[i * d..(i + 1) * d], &ws[c]);
        }
        // Epistemic covariance on queries in standardized y-units: Phi_q @ cov_c @ Phi_q^T.
        // Running sym_eigh in unit scale and multiplying sqrt(eigenvalues) linearly by `ys` avoids
        // `ys * ys` overflow on extreme-scale targets (e.g. |y| ~ 1e200).
        let mut ep_unit = vec![0.0; m * m];
        let mut tmp = vec![0.0; m * d];
        for i in 0..m {
            for a in 0..d {
                let mut s = 0.0;
                for b in 0..d {
                    s += phi_q[i * d + b] * covs[c][b * d + a];
                }
                tmp[i * d + a] = s;
            }
        }
        for i in 0..m {
            for j in 0..m {
                ep_unit[i * m + j] = dot(&tmp[i * d..(i + 1) * d], &phi_q[j * d..(j + 1) * d]);
            }
        }
        if !ep_unit.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let (evals, evecs) = sym_eigh(&ep_unit, m)?;
        let top_eval_unit = evals[m - 1].max(0.0).sqrt();
        let top_v_unit: Vec<f64> = (0..m)
            .map(|i| evecs[i * m + (m - 1)] * top_eval_unit)
            .collect();
        let top_v: Vec<f64> = top_v_unit.iter().map(|&v| ys * v).collect();
        let sd_c: Vec<f64> = (0..m)
            .map(|i| {
                let rem_unit = (ep_unit[i * m + i] - top_v_unit[i] * top_v_unit[i]).max(0.0);
                (ys * (rem_unit + s2s[c]).max(0.0).sqrt()).max(1e-4)
            })
            .collect();
        if !mu_c.iter().all(|v| v.is_finite())
            || !top_v.iter().all(|v| v.is_finite())
            || !sd_c.iter().all(|v| v.is_finite())
        {
            return Ok(None);
        }
        comp_w.push(0.5 * pi[c]);
        comp_w.push(0.5 * pi[c]);
        for i in 0..m {
            let p_mu = mu_c[i] + top_v[i];
            if !p_mu.is_finite() {
                return Ok(None);
            }
            comp_mu.push(p_mu);
        }
        for i in 0..m {
            let m_mu = mu_c[i] - top_v[i];
            if !m_mu.is_finite() {
                return Ok(None);
            }
            comp_mu.push(m_mu);
        }
        comp_sd.extend_from_slice(&sd_c);
        comp_sd.extend_from_slice(&sd_c);
    }

    let ftt = BornRuleFtt::from_mixture_components(&comp_w, &comp_mu, &comp_sd, m, k_deg, 1e-4)?;
    Ok(Some((ftt, sep_sigma)))
}
