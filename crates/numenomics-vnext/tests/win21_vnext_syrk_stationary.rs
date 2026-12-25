//! Win #21 (`10WH`): Permanent parity, adversarial bad-conditions, and release microbenchmark
//! suite for `numenomics-vnext` SYRK, diagnostics, Block Lanczos, `moments_agree`,
//! `affine_mode_teleport_step`, and `basin_labels`.

#![allow(
    unknown_lints,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::suboptimal_flops,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::redundant_closure_for_method_calls
)]

use core::hint::black_box;
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_vnext::cascade::plan::fit_dplr;
use numenomics_vnext::linalg;
use numenomics_vnext::num::{
    bulk_ess, logsumexp, mean, norm_quantile, normalize_log_weights, rank_split_rhat_and_bulk_ess,
    split_rhat, variance,
};
use numenomics_vnext::sampling;
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::hmc::{Metric, Point, dense_cov_dof};
use numenomics_vnext::tce::moments_agree;
use numenomics_vnext::tce::proposal::{GaussianProposal, Proposal};
use numenomics_vnext::tce::smc::basin_labels;
use numenomics_vnext::tce::stationary::{
    affine_mode_teleport_step, convergence, metric_to_low_rank_diag,
};

const RELEASE: bool = !cfg!(debug_assertions);

// ---------------------------------------------------------------------------
// Reference helpers (naive scalar implementations for strict parity checks)
// ---------------------------------------------------------------------------

fn make_draws(n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
    (0..n)
        .map(|_| {
            let z0 = rng.normal_f64();
            let z1 = rng.normal_f64();
            (0..d)
                .map(|j| {
                    let s = 1.0 + 0.05 * (j % 7) as f64;
                    let c = if j % 3 == 0 {
                        0.4 * z0
                    } else if j % 3 == 1 {
                        0.3 * z1
                    } else {
                        0.0
                    };
                    s * (rng.normal_f64() + c)
                })
                .collect()
        })
        .collect()
}

fn naive_weighted_cov(samples: &[&[f64]], weights: Option<&[f64]>, scale: f64) -> Vec<f64> {
    let n = samples.len();
    let d = samples[0].len();
    let uniform = vec![1.0 / n as f64; n];
    let w = weights.unwrap_or(&uniform);
    let mut mu = vec![0.0; d];
    for (s, &wi) in samples.iter().zip(w) {
        for j in 0..d {
            mu[j] += wi * s[j];
        }
    }
    let mut cov = vec![0.0; d * d];
    for (s, &wi) in samples.iter().zip(w) {
        let wt = if weights.is_some() { wi } else { 1.0 };
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += wt * (s[i] - mu[i]) * (s[j] - mu[j]) * scale;
            }
        }
    }
    cov
}

fn naive_metric_from_samples(samples: &[&[f64]], weights: Option<&[f64]>) -> Metric {
    let n = samples.len();
    let d = samples.first().map_or(0, |s| s.len());
    if n == 0 || d == 0 {
        return Metric::identity(d);
    }
    let uniform = vec![1.0 / n as f64; n];
    let w = weights.unwrap_or(&uniform);
    let mut mu = vec![0.0; d];
    for (s, &wi) in samples.iter().zip(w) {
        for j in 0..d {
            mu[j] += wi * s[j];
        }
    }
    let ess = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
    if ess <= (d + 1) as f64 || dense_cov_dof(d).is_none_or(|p| ess < p as f64) {
        let mut diag = vec![0.0; d];
        for (s, &wi) in samples.iter().zip(w) {
            for j in 0..d {
                let y = s[j] - mu[j];
                diag[j] += wi * y * y;
            }
        }
        for v in &mut diag {
            if !(*v > 0.0 && v.is_finite()) {
                *v = 1.0;
            }
        }
        return Metric::Diag(diag);
    }
    let mut cov = vec![0.0; d * d];
    for (s, &wi) in samples.iter().zip(w) {
        for i in 0..d {
            for j in 0..=i {
                cov[i * d + j] += wi * (s[i] - mu[i]) * (s[j] - mu[j]);
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            cov[j * d + i] = cov[i * d + j];
        }
    }
    let mut l = cov.clone();
    if linalg::cholesky(&mut l, d).is_ok() {
        Metric::Dense(l)
    } else {
        Metric::Diag(
            (0..d)
                .map(|i| {
                    let v = cov[i * d + i];
                    if v > 0.0 && v.is_finite() { v } else { 1.0 }
                })
                .collect(),
        )
    }
}

fn naive_moments_agree(
    a: &[Vec<f64>],
    n_a: f64,
    b: &[Vec<f64>],
    n_b: f64,
    alpha: f64,
    seed: u64,
) -> bool {
    let d = a.first().map_or(0, Vec::len);
    if d == 0 || a.is_empty() || b.is_empty() {
        return false;
    }
    let size = |n: f64, len: usize| {
        if n.is_finite() && n >= 1.0 {
            n
        } else {
            len as f64
        }
    };
    let (n_a, n_b) = (size(n_a, a.len()), size(n_b, b.len()));
    let mut za_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut zb_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        let col_a: Vec<f64> = a.iter().map(|x| x[j]).collect();
        let m = mean(&col_a);
        let sd = variance(&col_a).sqrt();
        let inv = if sd > 1e-12 { 1.0 / sd } else { 1.0 };
        za_cols.push(col_a.into_iter().map(|v| (v - m) * inv).collect());
        zb_cols.push(b.iter().map(|x| (x[j] - m) * inv).collect());
    }
    let n_cross = d.saturating_mul(d.saturating_sub(1)) / 2;
    let n_rff = 16usize;
    let n_tests = (2 * d + n_cross + 2 * n_rff).max(1);
    let z = norm_quantile(1.0 - alpha / (2.0 * n_tests as f64));
    let test_pair = |fa: &[f64], fb: &[f64]| -> bool {
        let v = variance(fa).max(variance(fb));
        (mean(fa) - mean(fb)).abs() <= z * (v / n_a + v / n_b).sqrt()
    };
    for j in 0..d {
        for p in [1, 2] {
            let fa: Vec<f64> = a.iter().map(|x| x[j].powi(p)).collect();
            let fb: Vec<f64> = b.iter().map(|x| x[j].powi(p)).collect();
            if !test_pair(&fa, &fb) {
                return false;
            }
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let pa: Vec<f64> = za_cols[i]
                .iter()
                .zip(&za_cols[j])
                .map(|(x, y)| x * y)
                .collect();
            let pb: Vec<f64> = zb_cols[i]
                .iter()
                .zip(&zb_cols[j])
                .map(|(x, y)| x * y)
                .collect();
            if !test_pair(&pa, &pb) {
                return false;
            }
        }
    }
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Resampling,
        0,
        sampling::StreamTag::Fit,
        0x5246_4631,
    );
    let scales = [0.5_f64, 1.0, 2.0];
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    for r in 0..n_rff {
        let scale = scales[r % scales.len()] * inv_sqrt_d;
        let w: Vec<f64> = (0..d).map(|_| scale * rng.normal_f64()).collect();
        let dots_a: Vec<f64> = (0..a.len())
            .map(|t| (0..d).map(|j| w[j] * za_cols[j][t]).sum::<f64>())
            .collect();
        let dots_b: Vec<f64> = (0..b.len())
            .map(|t| (0..d).map(|j| w[j] * zb_cols[j][t]).sum::<f64>())
            .collect();
        let ca: Vec<f64> = dots_a.iter().map(|t| t.cos()).collect();
        let cb: Vec<f64> = dots_b.iter().map(|t| t.cos()).collect();
        if !test_pair(&ca, &cb) {
            return false;
        }
        let sa: Vec<f64> = dots_a.iter().map(|t| t.sin()).collect();
        let sb: Vec<f64> = dots_b.iter().map(|t| t.sin()).collect();
        if !test_pair(&sa, &sb) {
            return false;
        }
    }
    true
}

fn naive_affine_teleport_step(
    target: &dyn Target,
    basins: &[(&GaussianProposal, f64)],
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    rng: &mut Substream,
) -> bool {
    if basins.len() < 2
        || basins
            .iter()
            .any(|(g, _)| g.dim() != theta.len() || !g.log_det_half().is_finite())
    {
        return false;
    }
    let resp = |x: &[f64]| -> Option<Vec<f64>> {
        let lj: Vec<f64> = basins
            .iter()
            .map(|(g, w)| {
                if *w > 0.0 && w.is_finite() {
                    w.ln() + g.log_prob(x)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        if lj.iter().all(|v| !v.is_finite()) {
            None
        } else {
            Some(normalize_log_weights(&lj))
        }
    };
    let log_mix = |x: &[f64]| -> f64 {
        let terms: Vec<f64> = basins
            .iter()
            .map(|(g, w)| {
                if *w > 0.0 && w.is_finite() {
                    w.ln() + g.log_prob(x)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        logsumexp(&terms)
    };
    let barker_g_log = |log_r: f64| {
        if log_r >= 0.0 {
            -(-log_r).exp().ln_1p()
        } else {
            log_r - log_r.exp().ln_1p()
        }
    };
    let target_mode_dist = |skip: usize| -> Vec<f64> {
        let k = basins.len();
        let mut w: Vec<f64> = basins
            .iter()
            .enumerate()
            .map(|(idx, (_, wt))| {
                if idx == skip || !(*wt > 0.0 && wt.is_finite()) {
                    0.0
                } else {
                    *wt
                }
            })
            .collect();
        let s: f64 = w.iter().sum();
        if s > 0.0 && s.is_finite() {
            for v in &mut w {
                *v /= s;
            }
        } else {
            let u = 1.0 / (k - 1) as f64;
            for (idx, v) in w.iter_mut().enumerate() {
                *v = if idx == skip { 0.0 } else { u };
            }
        }
        w
    };
    let informed = |src: usize, x: &[f64]| -> Vec<f64> {
        let k = basins.len();
        let lx = log_mix(x);
        let mut lw = vec![f64::NEG_INFINITY; k];
        if lx.is_finite() {
            let whitened = basins[src].0.whiten(x);
            for (j, (gj, _)) in basins.iter().enumerate() {
                if j == src {
                    continue;
                }
                let y = gj.unwhiten(&whitened);
                if y.iter().any(|v| !v.is_finite()) {
                    continue;
                }
                let ly = log_mix(&y);
                if !ly.is_finite() {
                    continue;
                }
                let log_r = ly - lx + gj.log_det_half() - basins[src].0.log_det_half();
                lw[j] = barker_g_log(log_r);
            }
        }
        if lw.iter().any(|v| v.is_finite()) {
            normalize_log_weights(&lw)
        } else {
            target_mode_dist(src)
        }
    };

    let Some(resp_x) = resp(theta) else {
        return false;
    };
    let i = sampling::categorical(rng, &resp_x);
    let p_fwd = informed(i, theta);
    let j = sampling::categorical(rng, &p_fwd);
    let u = rng.uniform_f64();
    if i == j
        || !(resp_x[i] > 0.0 && resp_x[i].is_finite())
        || !(p_fwd[j] > 0.0 && p_fwd[j].is_finite())
    {
        return false;
    }
    let y = basins[j].0.unwhiten(&basins[i].0.whiten(theta));
    if y.len() != theta.len() || y.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut g = vec![0.0; y.len()];
    let lp_y = target.log_density_grad(&y, &mut g);
    if !lp_y.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let Some(resp_y) = resp(&y) else {
        return false;
    };
    let p_rev_i = informed(j, &y)[i];
    if !(resp_y[j] > 0.0 && resp_y[j].is_finite() && p_rev_i > 0.0 && p_rev_i.is_finite()) {
        return false;
    }
    let log_jac = basins[j].0.log_det_half() - basins[i].0.log_det_half();
    let log_a =
        (lp_y - *lp) + log_jac + (resp_y[j].ln() - resp_x[i].ln()) + (p_rev_i.ln() - p_fwd[j].ln());
    if u.ln() < log_a {
        theta.copy_from_slice(&y);
        *lp = lp_y;
        grad.copy_from_slice(&g);
        true
    } else {
        false
    }
}

fn naive_basin_labels(points: &[Point], w: &[f64], centers: &[Vec<f64>]) -> Vec<usize> {
    let n = points.len();
    if centers.len() < 2 || n == 0 {
        return vec![0; n];
    }
    let k = centers.len();
    let d = points[0].x.len();
    let wm = |members: &[usize]| -> (Vec<f64>, Vec<f64>, f64) {
        let total: f64 = members.iter().map(|&i| w[i]).sum();
        let wt = |i: usize| {
            if total > 0.0 {
                w[i] / total
            } else {
                1.0 / members.len().max(1) as f64
            }
        };
        let mut mu = vec![0.0; d];
        let mut sq = 0.0;
        for &i in members {
            let wi = wt(i);
            sq += wi * wi;
            for (m, x) in mu.iter_mut().zip(&points[i].x) {
                *m += wi * x;
            }
        }
        let mut var = vec![0.0; d];
        for &i in members {
            let wi = wt(i);
            for ((v, x), m) in var.iter_mut().zip(&points[i].x).zip(&mu) {
                *v += wi * (x - m) * (x - m);
            }
        }
        let ess = if sq > 0.0 { 1.0 / sq } else { 0.0 };
        (mu, var, ess)
    };
    let all: Vec<usize> = (0..n).collect();
    let (_, pooled, _) = wm(&all);
    let mut labels: Vec<usize> = points
        .iter()
        .map(|p| {
            centers
                .iter()
                .enumerate()
                .map(|(c, m)| {
                    let d2: f64 = p.x.iter().zip(m).map(|(a, b)| (a - b) * (a - b)).sum();
                    (c, d2)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(c, _)| c)
        })
        .collect();
    for _ in 0..n {
        type ClusterFit = (f64, Vec<f64>, Vec<f64>);
        let fits: Vec<Option<ClusterFit>> = (0..k)
            .map(|c| {
                let members: Vec<usize> = (0..n).filter(|&i| labels[i] == c).collect();
                let mass: f64 = members.iter().map(|&i| w[i]).sum();
                if !(mass > 0.0) {
                    return None;
                }
                let (mu, var, ess) = wm(&members);
                let var: Vec<f64> = var
                    .iter()
                    .zip(&pooled)
                    .map(|(v, p)| ((ess * v + p) / (ess + 1.0)).max(f64::MIN_POSITIVE))
                    .collect();
                Some((mass.ln(), mu, var))
            })
            .collect();
        let ll = |i: usize, c: usize| {
            fits[c].as_ref().map_or(f64::NEG_INFINITY, |(lm, mu, var)| {
                let q: f64 = points[i]
                    .x
                    .iter()
                    .zip(mu)
                    .zip(var)
                    .map(|((x, m), v)| v.ln() + (x - m) * (x - m) / v)
                    .sum();
                lm - 0.5 * q
            })
        };
        let mut changed = false;
        for i in 0..n {
            let cur = ll(i, labels[i]);
            let (best, lb) = (0..k)
                .map(|c| (c, ll(i, c)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((labels[i], cur));
            if lb > cur {
                labels[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut remap = vec![usize::MAX; k];
    let mut next = 0;
    for l in &mut labels {
        if remap[*l] == usize::MAX {
            remap[*l] = next;
            next += 1;
        }
        *l = remap[*l];
    }
    labels
}

fn make_dense_metric(d: usize, seed: u64) -> Metric {
    let mut rng = Substream::new(seed, PhaseDomain::Production, d as u32, 1);
    let mut a = vec![0.0; d * d];
    let r = d.min(8);
    let mut u = vec![0.0; d * r];
    for v in &mut u {
        *v = rng.normal_f64() / (d as f64).sqrt();
    }
    for i in 0..d {
        let diag_scale = 0.5 + 2.0 * ((i + 1) as f64 / d as f64);
        a[i * d + i] = diag_scale;
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..r {
                let w = if k < 4 { 4.0 + k as f64 } else { 0.8 };
                s += w * u[i * r + k] * u[j * r + k];
            }
            a[i * d + j] += s;
            a[j * d + i] = a[i * d + j];
        }
    }
    linalg::cholesky(&mut a, d).expect("SPD");
    Metric::Dense(a)
}

fn correlation_matrix(l: &[f64], d: usize) -> Vec<f64> {
    let mut cov = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..=j {
                s += l[i * d + k] * l[j * d + k];
            }
            cov[i * d + j] = s;
            cov[j * d + i] = s;
        }
    }
    let inv_sd: Vec<f64> = (0..d).map(|i| cov[i * d + i].sqrt().recip()).collect();
    let mut r = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            r[i * d + j] = cov[i * d + j] * inv_sd[i] * inv_sd[j];
        }
    }
    r
}

// ---------------------------------------------------------------------------
// 1. fit_dplr & Metric::from_samples / from_clustered_samples parity + bad conditions
// ---------------------------------------------------------------------------

#[test]
fn parity_fit_dplr_and_metric_syrk_and_bad_conditions() {
    // Parity across boundary dims d in {1, 2, 15, 16, 33, 64}
    for &d in &[1usize, 2, 15, 16, 33, 64] {
        let p_cov = dense_cov_dof(d).unwrap();
        let n = (p_cov + 40).max(64);
        let draws = make_draws(n, d, 100 + d as u64);
        let slice_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let vec_refs: Vec<&Vec<f64>> = draws.iter().collect();

        // Uniform weights Metric parity
        let got = Metric::from_samples(&slice_refs, None);
        let want = naive_metric_from_samples(&slice_refs, None);
        match (&got, &want) {
            (Metric::Dense(gl), Metric::Dense(wl)) => {
                let max_err = gl
                    .iter()
                    .zip(wl)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err < 1e-13, "d={d} uniform Dense err={max_err:e}");
            }
            (Metric::Diag(gd), Metric::Diag(wd)) => {
                let max_err = gd
                    .iter()
                    .zip(wd)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err < 1e-13, "d={d} uniform Diag err={max_err:e}");
            }
            _ => panic!("d={d} metric variant mismatch: got={got:?} want={want:?}"),
        }

        // Non-uniform weights including exact zeros
        let mut w_raw: Vec<f64> = (0..n)
            .map(|t| {
                if t % 7 == 0 {
                    0.0
                } else {
                    1.0 + (t % 5) as f64 * 0.2
                }
            })
            .collect();
        let w_sum: f64 = w_raw.iter().sum();
        for wi in &mut w_raw {
            *wi /= w_sum;
        }
        let got_w = Metric::from_samples(&slice_refs, Some(&w_raw));
        let want_w = naive_metric_from_samples(&slice_refs, Some(&w_raw));
        match (&got_w, &want_w) {
            (Metric::Dense(gl), Metric::Dense(wl)) => {
                let max_err = gl
                    .iter()
                    .zip(wl)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err < 1e-13, "d={d} weighted Dense err={max_err:e}");
            }
            (Metric::Diag(gd), Metric::Diag(wd)) => {
                let max_err = gd
                    .iter()
                    .zip(wd)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err < 1e-13, "d={d} weighted Diag err={max_err:e}");
            }
            _ => panic!("d={d} weighted metric variant mismatch"),
        }

        // fit_dplr parity vs naive covariance + sym_eig
        let (model, rank) = fit_dplr(&vec_refs, d).expect("fit_dplr SPD");
        let naive_cov = naive_weighted_cov(&slice_refs, None, 1.0 / (n - 1) as f64);
        let (vals, vecs) = linalg::sym_eig(&naive_cov, d);
        let mut logs: Vec<f64> = vals.iter().map(|v| v.ln()).collect();
        logs.sort_by(f64::total_cmp);
        let want_a = (-logs[d / 2]).exp();
        let mut idx: Vec<usize> = (0..d).collect();
        idx.sort_by(|&i, &j| {
            (vals[j].ln() + want_a.ln())
                .abs()
                .total_cmp(&(vals[i].ln() + want_a.ln()).abs())
        });
        let mut v_cols = Vec::new();
        let mut lambda = Vec::new();
        for &i in idx.iter().take(d.min(4)) {
            let prec = 1.0 / vals[i];
            if (prec / want_a - 1.0).abs() < 0.25 {
                continue;
            }
            v_cols.push((0..d).map(|r| vecs[r * d + i]).collect::<Vec<f64>>());
            lambda.push(prec - want_a);
        }
        let mut mu = vec![0.0; d];
        for s in &slice_refs {
            for j in 0..d {
                mu[j] += s[j] / n as f64;
            }
        }
        let want_model =
            numenomics_vnext::cascade::FrozenDplrHarmonic::new(mu, want_a, v_cols, lambda)
                .expect("naive dplr");
        let probe: Vec<f64> = (0..d).map(|j| ((j + 1) as f64 * 0.37).sin()).collect();
        let got_ax = model.apply_a(&probe);
        let want_ax = want_model.apply_a(&probe);
        let ax_scale = want_ax.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        let ax_err = got_ax
            .iter()
            .zip(&want_ax)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ax_err < 1e-11 * ax_scale,
            "d={d} fit_dplr apply_a rel err={:e}",
            ax_err / ax_scale
        );
        assert!(rank <= d.min(4));
    }

    // Bad conditions: tiny n = 1, 2
    for &n in &[1usize, 2] {
        let draws = make_draws(n, 20, 777 + n as u64);
        let vec_refs: Vec<&Vec<f64>> = draws.iter().collect();
        let slice_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        if n == 1 {
            assert!(fit_dplr(&vec_refs, 20).is_none());
        } else {
            // Rank-deficient (n=2 < d=20) -> fit_dplr returns None cleanly (not panic).
            assert!(fit_dplr(&vec_refs, 20).is_none());
        }
        let m = Metric::from_samples(&slice_refs, None);
        assert!(matches!(m, Metric::Diag(_)));
        assert!(m.diag_variances().iter().all(|&v| v.is_finite() && v > 0.0));
    }

    // Bad condition: rank-deficient / collinear / constant draws at d = 20 with large n (passes DoF check!)
    let d = 20usize;
    let n = 300usize;
    let mut rng = Substream::new(888, PhaseDomain::Production, 0, 0);
    let collinear: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            let z = rng.normal_f64();
            let mut row = vec![0.0; d];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = if j == 0 {
                    2.75 // constant coordinate
                } else if j == 1 || j == 2 {
                    z // exact collinear pair
                } else {
                    rng.normal_f64()
                };
            }
            row
        })
        .collect();
    let slice_refs: Vec<&[f64]> = collinear.iter().map(Vec::as_slice).collect();
    let m = Metric::from_samples(&slice_refs, None);
    let want = naive_metric_from_samples(&slice_refs, None);
    assert!(matches!(m, Metric::Diag(_)));
    match (&m, &want) {
        (Metric::Diag(gd), Metric::Diag(wd)) => {
            // Coordinate 0 is exact constant `2.75`: our `sum * inv_n` mean hits `2.75`
            // exactly (`var == 0.0 -> fallback 1.0`), whereas naive per-term `wi * s` can
            // retain ~1e-28 rounding dust. All non-constant coordinates match to < 1e-13.
            assert_eq!(gd[0], 1.0, "constant coord must fall back to 1.0");
            for (j, (&a, &b)) in gd.iter().zip(wd).enumerate().skip(1) {
                assert!((a - b).abs() < 1e-13, "collinear diag[{j}] {a} vs {b}");
            }
        }
        _ => panic!("expected Diag fallback on collinear draws"),
    }
    let vec_refs: Vec<&Vec<f64>> = collinear.iter().collect();
    assert!(fit_dplr(&vec_refs, d).is_none());
}

// ---------------------------------------------------------------------------
// 2. convergence, split_rhat, bulk_ess parity vs numenomics-diag + bad conditions
// ---------------------------------------------------------------------------

#[test]
fn parity_convergence_and_bulk_ess_vs_diag_and_bad_conditions() {
    // Parity across C in {1, 2, 4, 8}, N in {4, 17, 128}
    for &c in &[1usize, 2, 4, 8] {
        for &n in &[4usize, 17, 128] {
            let mut rng =
                Substream::new(2000 + (c * 100 + n) as u64, PhaseDomain::Production, 0, 0);
            let chains: Vec<Vec<f64>> = (0..c)
                .map(|ci| {
                    let mut x = (ci as f64) * 0.2;
                    (0..n)
                        .map(|_| {
                            x = 0.6 * x + 0.8 * rng.normal_f64();
                            x
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();

            let diag_rhat = rank_split_rhat(&refs).value;
            let diag_ess = bulk_tail_ess(&refs).ess_bulk;
            let got_rhat = split_rhat(&chains);
            let got_ess = bulk_ess(&chains);
            let (fused_rhat, fused_ess) = rank_split_rhat_and_bulk_ess(&chains);

            assert_eq!(got_rhat.to_bits(), fused_rhat.to_bits());
            assert_eq!(got_ess.to_bits(), fused_ess.to_bits());

            if diag_rhat.is_nan() {
                assert!(got_rhat.is_nan(), "C={c} N={n} expected NaN rhat");
            } else if diag_rhat.is_infinite() {
                assert!(got_rhat.is_infinite(), "C={c} N={n} expected Inf rhat");
            } else {
                assert!(
                    (got_rhat - diag_rhat).abs() < 1e-13,
                    "C={c} N={n} rhat {got_rhat} vs {diag_rhat}"
                );
            }
            assert!(
                (got_ess - diag_ess).abs() <= 1e-12 * diag_ess.max(1.0),
                "C={c} N={n} ess {got_ess} vs {diag_ess}"
            );
        }
    }

    // Bad conditions: identical constants, divergent constants, heavy ties, 1e-200, +-1e150, NaN/Inf
    let mut rng = Substream::new(2500, PhaseDomain::Production, 0, 0);
    let base: Vec<Vec<f64>> = (0..4)
        .map(|_| (0..64).map(|_| rng.normal_f64()).collect())
        .collect();

    let identical_const = vec![vec![42.0; 32]; 4];
    let divergent_const = vec![vec![1.0; 32], vec![2.0; 32], vec![1.0; 32], vec![2.0; 32]];
    let heavy_ties: Vec<Vec<f64>> = (0..4)
        .map(|ci| (0..64).map(|i| f64::from((i + ci) % 3)).collect())
        .collect();
    let tiny_scale: Vec<Vec<f64>> = base
        .iter()
        .map(|ch| ch.iter().map(|&v| v * 1e-200).collect())
        .collect();
    let huge_scale: Vec<Vec<f64>> = base
        .iter()
        .map(|ch| ch.iter().map(|&v| v * 1e150).collect())
        .collect();
    let mut with_nan = base.clone();
    with_nan[1][10] = f64::NAN;
    let mut with_inf = base.clone();
    with_inf[2][5] = f64::INFINITY;

    for (label, chains) in [
        ("identical_const", &identical_const),
        ("divergent_const", &divergent_const),
        ("heavy_ties", &heavy_ties),
        ("tiny_1e-200", &tiny_scale),
        ("huge_1e150", &huge_scale),
        ("with_nan", &with_nan),
        ("with_inf", &with_inf),
    ] {
        let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        let dr = rank_split_rhat(&refs).value;
        let de = bulk_tail_ess(&refs).ess_bulk;
        let (gr, ge) = rank_split_rhat_and_bulk_ess(chains);
        if dr.is_nan() {
            assert!(gr.is_nan(), "{label}: expected NaN rhat, got {gr}");
        } else if dr.is_infinite() {
            assert!(gr.is_infinite(), "{label}: expected Inf rhat, got {gr}");
        } else {
            assert!(
                (gr - dr).abs() < 1e-13,
                "{label}: rhat {gr} vs {dr} (diff={:e})",
                (gr - dr).abs()
            );
        }
        assert!(
            (ge - de).abs() <= 1e-12 * de.max(1.0),
            "{label}: ess {ge} vs {de}"
        );
    }

    // Scale invariance: base, 1e-200, and 1e150 must produce identical R-hat and ESS!
    let (r_base, e_base) = rank_split_rhat_and_bulk_ess(&base);
    let (r_tiny, e_tiny) = rank_split_rhat_and_bulk_ess(&tiny_scale);
    let (r_huge, e_huge) = rank_split_rhat_and_bulk_ess(&huge_scale);
    assert!((r_base - r_tiny).abs() < 1e-14 && (r_base - r_huge).abs() < 1e-14);
    assert!((e_base - e_tiny).abs() < 1e-12 && (e_base - e_huge).abs() < 1e-12);

    // Determinism & bit-identical repeatability of parallel `convergence()`
    let multi_d = 32usize;
    let multi_chains: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|ci| {
            let mut r = Substream::new(2600 + ci as u64, PhaseDomain::Production, 0, 0);
            (0..64)
                .map(|_| (0..multi_d).map(|_| r.normal_f64()).collect())
                .collect()
        })
        .collect();
    let sc = [0, 0, 1, 1];
    let c1 = convergence(&multi_chains, &sc, 100);
    let c2 = convergence(&multi_chains, &sc, 100);
    assert_eq!(c1.nested_rhat.to_bits(), c2.nested_rhat.to_bits());
    assert_eq!(c1.split_rhat.to_bits(), c2.split_rhat.to_bits());
    assert_eq!(c1.ess_bulk.to_bits(), c2.ess_bulk.to_bits());
    assert_eq!(c1.within_rhat.to_bits(), c2.within_rhat.to_bits());
    assert_eq!(c1.within_ess.to_bits(), c2.within_ess.to_bits());
}

// ---------------------------------------------------------------------------
// 3. metric_to_low_rank_diag: SPD, exact d=64 recovery, Block Lanczos d=256
// ---------------------------------------------------------------------------

#[test]
fn metric_to_low_rank_diag_exact_and_block_lanczos_bad_conditions() {
    // Exact recovery for d = 64
    let d64 = 64usize;
    let m64 = make_dense_metric(d64, 3100);
    let lr64 = metric_to_low_rank_diag(&m64, d64).expect("d=64 low rank");
    let Metric::Dense(ref l64) = m64 else {
        unreachable!();
    };
    let r64 = correlation_matrix(l64, d64);
    let (mut exact_eigs, _) = linalg::sym_eig(&r64, d64);
    exact_eigs.sort_by(f64::total_cmp);
    // SPD invariant check
    let mut rng = Substream::new(3101, PhaseDomain::Production, 0, 0);
    for _ in 0..8 {
        let p: Vec<f64> = (0..d64).map(|_| rng.normal_f64()).collect();
        let ke = lr64.kinetic_energy(&p);
        assert!(ke.is_finite() && ke > 0.0, "d=64 SPD kinetic={ke}");
    }
    // Check that the clamped extreme eigenvalues match exact_eigs to < 1e-11
    let mut expected_ext: Vec<f64> = (0..8)
        .chain((d64 - 8)..d64)
        .map(|idx| exact_eigs[idx].clamp(0.05, 20.0))
        .filter(|&lam| (lam - 1.0).abs() > 1e-6)
        .collect();
    expected_ext.sort_by(f64::total_cmp);
    let mut got_eigs: Vec<f64> = lr64.eig_delta().iter().map(|&d| 1.0 + d).collect();
    got_eigs.sort_by(f64::total_cmp);
    assert_eq!(got_eigs.len(), expected_ext.len(), "d=64 rank mismatch");
    for (k, (&g, &w)) in got_eigs.iter().zip(&expected_ext).enumerate() {
        assert!((g - w).abs() < 1e-11, "d=64 eig[{k}]: got {g} vs {w}");
    }

    // Block Lanczos tests for d = 128 (debug) / d = 256 (release)
    let d_big = if RELEASE { 256usize } else { 128usize };

    // 3a. Isotropic identity `I`: must cleanly detect invariant subspace and return pure diagonal
    let mut eye = vec![0.0; d_big * d_big];
    for i in 0..d_big {
        eye[i * d_big + i] = 1.0;
    }
    let lr_eye = metric_to_low_rank_diag(&Metric::Dense(eye), d_big).expect("eye");
    assert!(
        lr_eye.eig_delta().is_empty(),
        "isotropic I should produce rank-0 diagonal metric, got rank {}",
        lr_eye.eig_delta().len()
    );

    // 3b. Rank-1 spike: `C = I + alpha * u u^T` -> exact spike eigenvalue recovered!
    let mut u = vec![0.0; d_big];
    for (i, slot) in u.iter_mut().enumerate() {
        *slot = if i % 2 == 0 { 1.0 } else { -1.0 } / (d_big as f64).sqrt();
    }
    let alpha = 8.0;
    let mut cov_spike = vec![0.0; d_big * d_big];
    for i in 0..d_big {
        for j in 0..d_big {
            cov_spike[i * d_big + j] = (if i == j { 1.0 } else { 0.0 }) + alpha * u[i] * u[j];
        }
    }
    let mut l_spike = cov_spike.clone();
    linalg::cholesky(&mut l_spike, d_big).expect("spike chol");
    let lr_spike = metric_to_low_rank_diag(&Metric::Dense(l_spike), d_big).expect("spike");
    let max_eig = lr_spike
        .eig_delta()
        .iter()
        .map(|&d| 1.0 + d)
        .fold(0.0_f64, f64::max);
    // Correlation matrix R has diagonal 1, off-diagonal scaled by 1/(1 + alpha/d);
    // top eigenvalue of R = (1 + alpha) / (1 + alpha / d_big).
    let expected_top = (1.0 + alpha) / (1.0 + alpha / d_big as f64);
    assert!(
        (max_eig - expected_top).abs() < 1e-9,
        "rank-1 spike top eig={max_eig} vs expected={expected_top}"
    );

    // 3c. Repeated eigenvalues + ill-conditioned kappa = 1e6: SPD & Ritz values inside [0.05, 20.0]
    let mut a_ill = vec![0.0; d_big * d_big];
    let mut r2 = Substream::new(3200, PhaseDomain::Production, 0, 0);
    // Build orthonormal basis for 4 spiked directions with repeated eigenvalues
    let mut q_sp = vec![vec![0.0; d_big]; 4];
    for c in 0..4 {
        for i in 0..d_big {
            q_sp[c][i] = r2.normal_f64();
        }
        for prev in 0..c {
            let dot: f64 = q_sp[c].iter().zip(&q_sp[prev]).map(|(x, y)| x * y).sum();
            for i in 0..d_big {
                q_sp[c][i] -= dot * q_sp[prev][i];
            }
        }
        let nrm = q_sp[c].iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut q_sp[c] {
            *x /= nrm;
        }
    }
    for i in 0..d_big {
        // Diagonal scales spanning 1e6 (kappa = 1e6)
        let frac = i as f64 / (d_big - 1) as f64;
        let s = 10.0_f64.powf(6.0 * frac - 3.0);
        a_ill[i * d_big + i] = s;
    }
    // Add symmetric correlation spikes in whitened space: C = D^{1/2} (I + sum w_k q_k q_k^T) D^{1/2}
    let diag_sqrt: Vec<f64> = (0..d_big).map(|i| a_ill[i * d_big + i].sqrt()).collect();
    let weights = [10.0, 10.0, 5.0, -0.9];
    for i in 0..d_big {
        for j in 0..=i {
            let mut s = if i == j { 1.0 } else { 0.0 };
            for (c, &wk) in weights.iter().enumerate() {
                s += wk * q_sp[c][i] * q_sp[c][j];
            }
            let val = diag_sqrt[i] * s * diag_sqrt[j];
            a_ill[i * d_big + j] = val;
            a_ill[j * d_big + i] = val;
        }
    }
    linalg::cholesky(&mut a_ill, d_big).expect("ill chol");
    let lr_ill = metric_to_low_rank_diag(&Metric::Dense(a_ill), d_big).expect("ill lr");
    for &delta in lr_ill.eig_delta() {
        let lam = 1.0 + delta;
        assert!(
            (0.05..=20.0).contains(&lam),
            "Ritz value out of clamped bounds: {lam}"
        );
    }
    let p: Vec<f64> = (0..d_big).map(|_| r2.normal_f64()).collect();
    let ke = lr_ill.kinetic_energy(&p);
    assert!(
        ke.is_finite() && ke > 0.0,
        "ill-conditioned SPD kinetic={ke}"
    );
}

// ---------------------------------------------------------------------------
// 4. moments_agree: dense & blocked parity, S34 cancellation guard, mismatches
// ---------------------------------------------------------------------------

#[test]
fn parity_moments_agree_dense_blocked_and_s34_cancellation() {
    // Dense (d > n) and blocked (d <= n) parity against naive two-pass reference
    for &(d, n) in &[(12usize, 40usize), (48, 30), (64, 120), (140, 80)] {
        let a = make_draws(n, d, 4100 + d as u64);
        let b_same = make_draws(n, d, 4200 + d as u64);
        let mut b_shift = b_same.clone();
        for row in &mut b_shift {
            row[0] += 1.5;
        }
        let mut b_cross = b_same.clone();
        for row in &mut b_cross {
            row[1] = -row[0];
        }
        for (tag, b) in [("same", &b_same), ("shift", &b_shift), ("cross", &b_cross)] {
            let got = moments_agree(&a, n as f64, b, n as f64, 0.05, 77);
            let want = naive_moments_agree(&a, n as f64, b, n as f64, 0.05, 77);
            assert_eq!(got, want, "d={d} n={n} tag={tag}: got={got} want={want}");
        }
    }

    // S34 cancellation stress test at d = 24 (exercises the SYRK path + cancellation fallback!):
    // Coordinates (0, 1) have cross-products `1 +/- 1e-9` embedded in 22 Gaussian nuisances,
    // plus coordinates (2, 3) shifted by `1e5 + 1e-3 * z`.
    let d = 24usize;
    let n = 200usize;
    let make_s34 = |shift: f64| -> Vec<Vec<f64>> {
        let mut rng = Substream::new(4300, PhaseDomain::Production, 0, 0);
        (0..n)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                let delta = if (i / 2) % 2 == 0 { 1e-9 } else { -1e-9 };
                let mut row = vec![0.0; d];
                row[0] = s;
                row[1] = s + delta + s * shift;
                row[2] = 1e5 + 1e-3 * rng.normal_f64();
                row[3] = 1e5 + 1e-3 * rng.normal_f64();
                for slot in &mut row[4..] {
                    *slot = rng.normal_f64();
                }
                row
            })
            .collect()
    };
    let a = make_s34(0.0);
    let b_tiny = make_s34(1e-11);
    let b_detect = make_s34(1e-7);
    assert!(
        moments_agree(&a, n as f64, &b_tiny, n as f64, 0.05, 34),
        "S34 must accept 1e-11 shift"
    );
    assert!(
        !moments_agree(&a, n as f64, &b_detect, n as f64, 0.05, 34),
        "S34 must reject 1e-7 shift despite cancellation"
    );
    assert_eq!(
        moments_agree(&a, n as f64, &b_tiny, n as f64, 0.05, 34),
        naive_moments_agree(&a, n as f64, &b_tiny, n as f64, 0.05, 34)
    );
    assert_eq!(
        moments_agree(&a, n as f64, &b_detect, n as f64, 0.05, 34),
        naive_moments_agree(&a, n as f64, &b_detect, n as f64, 0.05, 34)
    );
}

// ---------------------------------------------------------------------------
// 5. affine_mode_teleport_step: exact involution & batched TRSM parity
// ---------------------------------------------------------------------------

#[test]
fn parity_affine_mode_teleport_step_vs_reference() {
    for &(k, d, sep) in &[
        (1usize, 8usize, 2.0_f64),
        (2, 12, 0.5),  // overlapping
        (2, 12, 10.0), // far apart
        (8, 16, 1.5),  // overlapping anisotropic
        (8, 24, 6.0),  // separated anisotropic
    ] {
        let gaussians: Vec<GaussianProposal> = (0..k)
            .map(|c| {
                let mut mu = vec![0.0; d];
                mu[c % d] = sep * (c as f64 - 0.5 * k as f64);
                let mut cov = vec![0.0; d * d];
                let scale = 0.4 + 0.5 * (c as f64);
                for i in 0..d {
                    cov[i * d + i] = scale * (1.0 + 0.1 * ((i + c) % 4) as f64);
                    if i > 0 {
                        let off = 0.15 * scale * ((i + 3 * c) as f64).sin();
                        cov[i * d + (i - 1)] = off;
                        cov[(i - 1) * d + i] = off;
                    }
                }
                GaussianProposal::from_cov(mu, &cov).expect("spd")
            })
            .collect();
        let basins: Vec<(&GaussianProposal, f64)> = gaussians
            .iter()
            .enumerate()
            .map(|(c, g)| (g, (c + 1) as f64 / (k * (k + 1) / 2) as f64))
            .collect();
        let target = FnTarget::new(
            d,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );

        let mut theta_fast = vec![0.25; d];
        let mut lp_fast = target.log_density(&theta_fast);
        let mut grad_fast = vec![0.0; d];
        target.log_density_grad(&theta_fast, &mut grad_fast);

        let mut theta_ref = theta_fast.clone();
        let mut lp_ref = lp_fast;
        let mut grad_ref = grad_fast.clone();

        for step in 0..40u64 {
            let mut rng_fast = Substream::new(5000 + k as u64, PhaseDomain::Production, 0, step);
            let mut rng_ref = Substream::new(5000 + k as u64, PhaseDomain::Production, 0, step);
            let acc_fast = affine_mode_teleport_step(
                &target,
                &basins,
                &mut theta_fast,
                &mut lp_fast,
                &mut grad_fast,
                &mut rng_fast,
            );
            let acc_ref = naive_affine_teleport_step(
                &target,
                &basins,
                &mut theta_ref,
                &mut lp_ref,
                &mut grad_ref,
                &mut rng_ref,
            );
            assert_eq!(acc_fast, acc_ref, "K={k} d={d} sep={sep} step={step}");
            assert!(
                (lp_fast - lp_ref).abs() < 1e-12,
                "K={k} d={d} step={step} lp {lp_fast} vs {lp_ref}"
            );
            let max_th = theta_fast
                .iter()
                .zip(&theta_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_th < 1e-12,
                "K={k} d={d} step={step} max_theta_err={max_th:e}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 6. basin_labels: 0 mismatches vs reference + collapsed variance & N < K
// ---------------------------------------------------------------------------

#[test]
fn parity_basin_labels_zero_mismatches_and_bad_conditions() {
    for &(n, d, k) in &[
        (64usize, 16usize, 1usize),
        (128, 24, 2),
        (256, 32, 8),
        (5, 8, 8),
    ] {
        let mut rng = Substream::new(6100 + (n + d + k) as u64, PhaseDomain::Production, 0, 0);
        let centers: Vec<Vec<f64>> = (0..k)
            .map(|c| {
                let mut v = vec![0.0; d];
                v[c % d] = 3.0;
                v[(c + 1) % d] = -1.5;
                v
            })
            .collect();
        let points: Vec<Point> = (0..n)
            .map(|i| {
                let c = i % k;
                let scale = 0.25 + 0.4 * (c as f64);
                let x = (0..d)
                    .map(|j| centers[c][j] + scale * rng.normal_f64())
                    .collect();
                Point {
                    x,
                    lp: 0.0,
                    aux: 0.0,
                    grad: Vec::new(),
                }
            })
            .collect();
        let w = vec![1.0 / n as f64; n];
        let got = basin_labels(&points, &w, &centers);
        let want = naive_basin_labels(&points, &w, &centers);
        assert_eq!(got, want, "N={n} d={d} K={k} mismatch");
    }

    // Bad condition: collapsed variance / identical points + zero weights
    let centers = vec![vec![0.0; 12], vec![5.0; 12], vec![-5.0; 12]];
    let ident_pts: Vec<Point> = (0..32)
        .map(|i| Point {
            x: if i < 16 { vec![0.0; 12] } else { vec![5.0; 12] },
            lp: 0.0,
            aux: 0.0,
            grad: Vec::new(),
        })
        .collect();
    let w = vec![1.0 / 32.0; 32];
    assert_eq!(
        basin_labels(&ident_pts, &w, &centers),
        naive_basin_labels(&ident_pts, &w, &centers)
    );
    let zero_w = vec![0.0; 32];
    assert_eq!(
        basin_labels(&ident_pts, &zero_w, &centers),
        naive_basin_labels(&ident_pts, &zero_w, &centers)
    );
}

// ---------------------------------------------------------------------------
// Release Microbenchmark
// ---------------------------------------------------------------------------

fn bench_ms<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    f(); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    best
}

#[test]
#[ignore = "release microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_win21_kernels() {
    println!("=== Win #21 Release Microbenchmark ===");

    // 1. plan.rs::fit_dplr
    for &(d, n) in &[(128usize, 4000usize), (256, 8000), (384, 12000)] {
        let draws = make_draws(n, d, 1001 + d as u64);
        let refs: Vec<&Vec<f64>> = draws.iter().collect();
        let ms = bench_ms(3, || {
            black_box(fit_dplr(black_box(&refs), d));
        });
        println!("fit_dplr d={d} n={n}: {ms:.3} ms");
    }

    // 2. stationary.rs::convergence
    for &(d, c, n) in &[(64usize, 8usize, 500usize), (256, 8, 1000), (512, 8, 1000)] {
        let mut rng = Substream::new(2001 + d as u64, PhaseDomain::Production, 0, 0);
        let chains: Vec<Vec<Vec<f64>>> = (0..c)
            .map(|_| {
                let mut cur = vec![0.0; d];
                (0..n)
                    .map(|_| {
                        for v in &mut cur {
                            *v = 0.7 * *v + 0.7 * rng.normal_f64();
                        }
                        cur.clone()
                    })
                    .collect()
            })
            .collect();
        let sc: Vec<usize> = (0..c).map(|i| i / 2).collect();
        let ms = bench_ms(3, || {
            black_box(convergence(black_box(&chains), black_box(&sc), 400));
        });
        println!("convergence d={d} C={c} N={n}: {ms:.3} ms");
    }

    // 3. stationary.rs::metric_to_low_rank_diag
    for &d in &[64usize, 128, 256, 512, 1024] {
        let m = make_dense_metric(d, 3001 + d as u64);
        let iters = if d >= 512 { 2 } else { 5 };
        let ms = bench_ms(iters, || {
            black_box(metric_to_low_rank_diag(black_box(&m), d));
        });
        println!("metric_to_low_rank_diag d={d}: {ms:.3} ms");
    }

    // 4. tce.rs::moments_agree (dense d > n and blocked d <= n)
    for &(label, d, n) in &[
        ("dense", 512usize, 400usize),
        ("dense", 1024, 500),
        ("blocked", 256, 2000),
        ("blocked", 512, 4000),
    ] {
        let a = make_draws(n, d, 4001 + d as u64);
        let b = make_draws(n, d, 4501 + d as u64);
        let ms = bench_ms(3, || {
            black_box(moments_agree(
                black_box(&a),
                n as f64,
                black_box(&b),
                n as f64,
                0.05,
                42,
            ));
        });
        println!("moments_agree[{label}] d={d} n={n}: {ms:.3} ms");
    }

    // 5. hmc.rs::Metric::from_samples (exercises from_deviations)
    for &(d, n) in &[(128usize, 12000usize), (200, 25000), (320, 60000)] {
        let draws = make_draws(n, d, 5001 + d as u64);
        let refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let ms = bench_ms(3, || {
            black_box(Metric::from_samples(black_box(&refs), None));
        });
        println!("Metric::from_samples d={d} n={n}: {ms:.3} ms");
    }

    // 6a. stationary.rs::affine_mode_teleport_step (K=32, d=64, 200 steps)
    {
        let (k, d, steps) = (32usize, 64usize, 200usize);
        let gaussians: Vec<GaussianProposal> = (0..k)
            .map(|c| {
                let mut mean = vec![0.0; d];
                mean[c % d] = 2.0 * (c as f64 - k as f64 * 0.5);
                let mut cov = vec![0.0; d * d];
                for i in 0..d {
                    cov[i * d + i] = 0.8 + 0.05 * ((i + c) % 5) as f64;
                    if i > 0 {
                        let v = 0.1 * ((c as f64 * 0.3 + i as f64).sin());
                        cov[i * d + (i - 1)] = v;
                        cov[(i - 1) * d + i] = v;
                    }
                }
                GaussianProposal::from_cov(mean, &cov).expect("spd")
            })
            .collect();
        let basins: Vec<(&GaussianProposal, f64)> =
            gaussians.iter().map(|g| (g, 1.0 / k as f64)).collect();
        let target = FnTarget::new(
            d,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let ms = bench_ms(3, || {
            let mut theta = vec![0.1; d];
            let mut lp = -0.5 * theta.iter().map(|v| v * v).sum::<f64>();
            let mut grad = theta.iter().map(|v| -v).collect::<Vec<_>>();
            let mut acc = 0usize;
            for s in 0..steps {
                let mut srng = Substream::new(6002, PhaseDomain::Production, 0, s as u64);
                if affine_mode_teleport_step(
                    &target,
                    black_box(&basins),
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &mut srng,
                ) {
                    acc += 1;
                }
            }
            black_box((acc, lp));
        });
        println!("affine_mode_teleport_step K={k} d={d} steps={steps}: {ms:.3} ms");
    }

    // 6b. smc.rs::basin_labels
    for &(n, d, k) in &[(1024usize, 64usize, 8usize), (2048, 128, 8)] {
        let mut rng = Substream::new(7001 + d as u64, PhaseDomain::Production, 0, 0);
        let centers: Vec<Vec<f64>> = (0..k)
            .map(|c| {
                let mut v = vec![0.0; d];
                v[c % d] = 3.0;
                v[(c + 1) % d] = -2.0;
                v
            })
            .collect();
        let points: Vec<Point> = (0..n)
            .map(|i| {
                let c = i % k;
                let scale = 0.5 + 0.3 * (c as f64);
                let x: Vec<f64> = (0..d)
                    .map(|j| centers[c][j] + scale * rng.normal_f64())
                    .collect();
                Point {
                    x,
                    lp: 0.0,
                    aux: 0.0,
                    grad: Vec::new(),
                }
            })
            .collect();
        let w = vec![1.0 / n as f64; n];
        let ms = bench_ms(5, || {
            black_box(basin_labels(
                black_box(&points),
                black_box(&w),
                black_box(&centers),
            ));
        });
        println!("basin_labels N={n} d={d} K={k}: {ms:.3} ms");
    }
}
