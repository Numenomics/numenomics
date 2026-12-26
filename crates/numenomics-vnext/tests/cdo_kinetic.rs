//! CDO-Kinetic on a mixed continuous / ordinal / categorical model, checked against exact
//! enumeration (the continuous coordinate integrates analytically).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

mod common;

use common::RELEASE;
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_vnext::target::{DiscreteKind, MixedTarget};
use numenomics_vnext::tce::cdo::{CdoConfig, run_cdo_kinetic};

/// `p(x, k, c) ∝ w_k v_c N(x; mu_c + 0.5 k, s_c^2) N(x; 0, 2^2)`, `k in 0..=4`, `c in 0..3`.
struct Mixed;

const W: [f64; 5] = [0.1, 0.3, 0.2, 0.25, 0.15];
const V: [f64; 3] = [0.5, 0.2, 0.3];
const MU: [f64; 3] = [-1.0, 0.5, 2.0];
const SC: [f64; 3] = [0.6, 1.0, 0.8];
const PRIOR_SD: f64 = 2.0;

fn ln_norm(x: f64, m: f64, s: f64) -> f64 {
    -0.5 * ((x - m) / s).powi(2) - s.ln() - HALF_LN_2PI
}

impl MixedTarget for Mixed {
    fn n_continuous(&self) -> usize {
        1
    }
    fn discrete(&self) -> Vec<DiscreteKind> {
        vec![
            DiscreteKind::Ordinal { lo: 0, hi: 4 },
            DiscreteKind::Categorical { k: 3 },
        ]
    }
    fn log_density_mixed(&self, x: &[f64], k: &[i64]) -> f64 {
        if !(0..=4).contains(&k[0]) || !(0..3).contains(&k[1]) {
            return f64::NEG_INFINITY;
        }
        let (kk, c) = (k[0] as usize, k[1] as usize);
        W[kk].ln()
            + V[c].ln()
            + ln_norm(x[0], MU[c] + 0.5 * kk as f64, SC[c])
            + ln_norm(x[0], 0.0, PRIOR_SD)
    }
    fn log_density_grad_mixed(&self, x: &[f64], k: &[i64], grad: &mut [f64]) -> f64 {
        let v = self.log_density_mixed(x, k);
        if v.is_finite() {
            let (kk, c) = (k[0] as usize, k[1] as usize);
            let m = MU[c] + 0.5 * kk as f64;
            grad[0] = -(x[0] - m) / (SC[c] * SC[c]) - x[0] / (PRIOR_SD * PRIOR_SD);
        }
        v
    }
}

#[test]
fn cdo_kinetic_matches_exact_enumeration() {
    // Exact joint p(k, c) = w_k v_c N(mu_c + 0.5k; 0, s_c^2 + 4).
    let mut lj = vec![vec![0.0; 3]; 5];
    for k in 0..5 {
        for c in 0..3 {
            lj[k][c] = W[k].ln()
                + V[c].ln()
                + ln_norm(MU[c] + 0.5 * k as f64, 0.0, (SC[c] * SC[c] + 4.0).sqrt());
        }
    }
    let flat: Vec<f64> = lj.iter().flatten().copied().collect();
    let lz = log_sum_exp(&flat);
    let pk: Vec<f64> = (0..5)
        .map(|k| (0..3).map(|c| (lj[k][c] - lz).exp()).sum())
        .collect();
    let pc: Vec<f64> = (0..3)
        .map(|c| (0..5).map(|k| (lj[k][c] - lz).exp()).sum())
        .collect();
    // Exact E[x]: conditional mean m tau^2 / (s^2 + tau^2).
    let mut ex = 0.0;
    for k in 0..5 {
        for c in 0..3 {
            let m = MU[c] + 0.5 * k as f64;
            ex += (lj[k][c] - lz).exp() * m * 4.0 / (SC[c] * SC[c] + 4.0);
        }
    }
    let cfg = CdoConfig {
        chains: 4,
        n_warmup: 300,
        n_draws: if RELEASE { 20_000 } else { 4_000 },
        seed: 77,
    };
    let out = run_cdo_kinetic(&Mixed, &[0.0], &[2, 0], &cfg).unwrap();
    let tol = if RELEASE { 0.015 } else { 0.035 };
    for k in 0..5 {
        assert!(
            (out.marginals[0][k] - pk[k]).abs() < tol,
            "ordinal k={k}: {} vs {}",
            out.marginals[0][k],
            pk[k]
        );
    }
    for c in 0..3 {
        assert!(
            (out.marginals[1][c] - pc[c]).abs() < tol,
            "categorical c={c}: {} vs {}",
            out.marginals[1][c],
            pc[c]
        );
    }
    // Joint configuration frequencies.
    for k in 0..5 {
        for c in 0..3 {
            let f = out.joint_frequency(&[k as i64, c as i64]);
            let p = (lj[k][c] - lz).exp();
            assert!((f - p).abs() < tol, "joint ({k},{c}): {f} vs {p}");
        }
    }
    let n: usize = out.x.iter().map(Vec::len).sum();
    let mx: f64 = out.x.iter().flatten().map(|x| x[0]).sum::<f64>() / n as f64;
    assert!((mx - ex).abs() < 4.0 * tol * 4.0, "E[x] {mx} vs {ex}");
    assert!(out.accept_x > 0.3 && out.accept_ordinal > 0.05);
}
