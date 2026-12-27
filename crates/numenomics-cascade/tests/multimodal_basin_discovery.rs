//! Regression tests for affine-salted multimodal basin discovery in Cascade v0.6/v0.8.
//!
//! Verifies that Phase-0 `run_parallel_scout` (specifically centroid-centered orthogonal-complement
//! discovery and curvature-adaptive single-anchor scaling in `transverse_score_discovery`)
//! discovers all modes reliably under random orthogonal rotations, anisotropic scalings, and
//! shifts, without adding false positives on unimodal targets.

use numenomics_cascade::cascade::engine::scout::{ScoutConfig, run_parallel_scout};
use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};
use numenomics_cascade::sampling::{self, StreamTag};
use numenomics_cascade::target::Target;
use numenomics_core::rng::PhaseDomain;

/// Random orthogonal rotation + diagonal scaling in `[0.5, 2.0]` + shift in `[-shift_abs, shift_abs]`.
struct SaltedTarget<T> {
    inner: T,
    a: Vec<f64>,
    b: Vec<f64>,
    log_det: f64,
}

impl<T: Target> SaltedTarget<T> {
    fn from_seed(inner: T, salt_seed: u64, shift_abs: f64) -> Self {
        let d = inner.dim();
        let mut rng = sampling::stream(salt_seed, PhaseDomain::Pilot, 1, StreamTag::Proposal, 77);
        let mut cols: Vec<Vec<f64>> = (0..d)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();
        for i in 0..d {
            for j in 0..i {
                let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(x, y)| x * y).sum();
                for k in 0..d {
                    cols[i][k] -= dot * cols[j][k];
                }
            }
            let nrm: f64 = cols[i].iter().map(|x| x * x).sum::<f64>().sqrt();
            for val in &mut cols[i] {
                *val /= nrm;
            }
        }
        let scales: Vec<f64> = (0..d)
            .map(|_| (0.5_f64.ln() + rng.uniform_f64() * (2.0_f64.ln() - 0.5_f64.ln())).exp())
            .collect();
        let mut a = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] = cols[j][i] * scales[j];
            }
        }
        let b: Vec<f64> = (0..d)
            .map(|_| -shift_abs + 2.0 * shift_abs * rng.uniform_f64())
            .collect();
        let log_det: f64 = scales.iter().map(|s| s.ln()).sum();
        Self {
            inner,
            a,
            b,
            log_det,
        }
    }

    fn z_to_u(&self, z: &[f64]) -> Vec<f64> {
        let d = self.dim();
        (0..d)
            .map(|i| self.b[i] + (0..d).map(|j| self.a[i * d + j] * z[j]).sum::<f64>())
            .collect()
    }
}

impl<T: Target> Target for SaltedTarget<T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let u = self.z_to_u(z);
        self.inner.log_density(&u) + self.log_det
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim();
        let u = self.z_to_u(z);
        let mut gu = vec![0.0; d];
        let lp = self.inner.log_density_grad(&u, &mut gu);
        grad.fill(0.0);
        for i in 0..d {
            for j in 0..d {
                grad[j] += self.a[i * d + j] * gu[i];
            }
        }
        lp + self.log_det
    }
}

struct StudentTMix {
    dim: usize,
    nu: f64,
    scale: f64,
    weights: Vec<f64>,
    centers: Vec<Vec<f64>>,
}

impl StudentTMix {
    fn three_mode_10d() -> Self {
        let mut centers = vec![vec![0.0; 10]; 3];
        centers[0][0] = -3.0;
        centers[0][1] = -3.0;
        centers[1][0] = 3.0;
        centers[1][1] = 3.0;
        centers[2][2] = 3.5;
        centers[2][3] = -3.5;
        Self {
            dim: 10,
            nu: 3.0,
            scale: 0.85,
            weights: vec![0.45, 0.35, 0.20],
            centers,
        }
    }

    fn four_mode_10d() -> Self {
        let mut centers = vec![vec![0.0; 10]; 4];
        centers[0][0] = -3.0;
        centers[0][1] = -3.0;
        centers[1][0] = 3.0;
        centers[1][1] = 3.0;
        centers[2][2] = 3.5;
        centers[2][3] = -3.5;
        centers[3][4] = -3.2;
        centers[3][5] = 3.2;
        Self {
            dim: 10,
            nu: 3.0,
            scale: 0.85,
            weights: vec![0.35, 0.25, 0.22, 0.18],
            centers,
        }
    }

    fn unimodal_10d() -> Self {
        Self {
            dim: 10,
            nu: 3.0,
            scale: 0.85,
            weights: vec![1.0],
            centers: vec![vec![0.0; 10]],
        }
    }
}

impl Target for StudentTMix {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }

    #[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let inv_s2 = 1.0 / (self.scale * self.scale);
        let a = self.nu + self.dim as f64;
        let k = self.centers.len();
        let mut lps = vec![0.0; k];
        let mut facs = vec![0.0; k];
        for c in 0..k {
            let r2: f64 = (0..self.dim)
                .map(|j| (x[j] - self.centers[c][j]).powi(2))
                .sum();
            let q = inv_s2 * r2;
            lps[c] = self.weights[c].ln() - 0.5 * a * (q / self.nu).ln_1p();
            facs[c] = -(a / (self.nu + q)) * inv_s2;
        }
        let m = lps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + lps.iter().map(|l| (l - m).exp()).sum::<f64>().ln();
        grad.fill(0.0);
        for c in 0..k {
            let w = (lps[c] - lse).exp() * facs[c];
            for j in 0..self.dim {
                grad[j] += w * (x[j] - self.centers[c][j]);
            }
        }
        lse
    }
}

struct BetaLogitMix10D {
    s: [f64; 10],
    p: [f64; 10],
    q: [f64; 10],
    weights: [f64; 3],
    centers: [[f64; 10]; 3],
}

impl BetaLogitMix10D {
    fn skewed_anisotropic() -> Self {
        let mut centers = [[0.0; 10]; 3];
        centers[0][0] = -3.2;
        centers[0][1] = -2.8;
        centers[1][0] = 3.2;
        centers[1][1] = 2.8;
        centers[2][2] = 3.6;
        centers[2][3] = -3.4;
        Self {
            s: [0.6, 0.9, 0.7, 1.1, 0.8, 0.5, 1.0, 0.75, 0.85, 0.65],
            p: [1.4, 0.8, 1.2, 0.9, 1.1, 1.5, 0.7, 1.0, 1.3, 0.9],
            q: [0.9, 1.3, 0.8, 1.4, 1.0, 0.8, 1.5, 1.1, 0.9, 1.2],
            weights: [0.45, 0.35, 0.20],
            centers,
        }
    }
}

impl Target for BetaLogitMix10D {
    fn dim(&self) -> usize {
        10
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = [0.0; 10];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let softplus = |v: f64| if v > 30.0 { v } else { v.exp().ln_1p() };
        let mut lps = [0.0; 3];
        let mut gs = [[0.0; 10]; 3];
        for c in 0..3 {
            let mut lp = self.weights[c].ln();
            for j in 0..10 {
                let t = (x[j] - self.centers[c][j]) / self.s[j];
                lp += -self.p[j] * softplus(-t) - self.q[j] * softplus(t);
                let th = (0.5 * t).tanh();
                gs[c][j] = 0.5 * (self.p[j] * (1.0 - th) - self.q[j] * (1.0 + th)) / self.s[j];
            }
            lps[c] = lp;
        }
        let m = lps[0].max(lps[1]).max(lps[2]);
        let lse = m + ((lps[0] - m).exp() + (lps[1] - m).exp() + (lps[2] - m).exp()).ln();
        grad.fill(0.0);
        for c in 0..3 {
            let w = (lps[c] - lse).exp();
            for j in 0..10 {
                grad[j] += w * gs[c][j];
            }
        }
        lse
    }
}

#[test]
fn salted_student_t_mix_10d_discovers_all_three_modes_across_seeds() {
    // Includes both the K=2 missing-mode seeds (salt 1001, 1002, 1007, 1009, 1016, 1018, 1022,
    // 1025) and the heavily shifted K=1 seed (salt 10007, scout seed 7) that previously failed.
    for i in 0..32_u64 {
        let target = SaltedTarget::from_seed(StudentTMix::three_mode_10d(), 1000 + i, 2.0);
        let rep = run_parallel_scout(&target, ScoutConfig::for_dim(10, 0, i, false));
        assert_eq!(
            rep.basins.len(),
            3,
            "salt={} scout_seed={i}: expected 3 basins, got {} (multimodal={}, evals={})",
            1000 + i,
            rep.basins.len(),
            rep.multimodal,
            rep.evals_used
        );
        assert!(rep.multimodal, "seed {i} must certify multimodal");
    }
    let shifted = SaltedTarget::from_seed(StudentTMix::three_mode_10d(), 10_007, 2.0);
    let rep = run_parallel_scout(&shifted, ScoutConfig::for_dim(10, 0, 7, false));
    assert_eq!(
        rep.basins.len(),
        3,
        "heavily shifted K=1 seed must recover all 3 modes (got {}, evals={})",
        rep.basins.len(),
        rep.evals_used
    );
    assert!(rep.multimodal);
}

#[test]
fn salted_skewed_beta_logit_and_four_mode_student_t_discover_all_modes() {
    for i in 0..32_u64 {
        let target =
            SaltedTarget::from_seed(BetaLogitMix10D::skewed_anisotropic(), 20_000 + i, 2.0);
        let rep = run_parallel_scout(&target, ScoutConfig::for_dim(10, 0, i, false));
        assert_eq!(
            rep.basins.len(),
            3,
            "BetaLogit seed {i}: expected 3 basins, got {} (evals={})",
            rep.basins.len(),
            rep.evals_used
        );
        assert!(rep.multimodal, "BetaLogit seed {i} must certify multimodal");
    }
    for i in 0..16_u64 {
        let target = SaltedTarget::from_seed(StudentTMix::four_mode_10d(), 30_000 + i, 2.0);
        let rep = run_parallel_scout(&target, ScoutConfig::for_dim(10, 0, i, false));
        assert_eq!(
            rep.basins.len(),
            4,
            "StudentT-4mode seed {i}: expected 4 basins, got {} (evals={})",
            rep.basins.len(),
            rep.evals_used
        );
        assert!(
            rep.multimodal,
            "StudentT-4mode seed {i} must certify multimodal"
        );
    }
}

#[test]
fn salted_unimodal_student_t_stays_unimodal_without_false_modes() {
    for i in 0..16_u64 {
        let target = SaltedTarget::from_seed(StudentTMix::unimodal_10d(), 40_000 + i, 2.0);
        let rep = run_parallel_scout(&target, ScoutConfig::for_dim(10, 0, i, false));
        assert_eq!(
            rep.basins.len(),
            1,
            "unimodal StudentT seed {i}: expected 1 basin, got {}",
            rep.basins.len()
        );
        assert!(
            !rep.multimodal,
            "unimodal StudentT seed {i} must not be multimodal"
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn e2e_salted_student_t_mix_10d_recovers_all_three_mode_weights() {
    let mut imh_count = 0_usize;
    for i in 0..8_u64 {
        let target = SaltedTarget::from_seed(StudentTMix::three_mode_10d(), 1000 + i, 2.0);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: i,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            out.abstain_reason.is_none(),
            "seed {i}: {:?}",
            out.abstain_reason
        );
        assert_eq!(out.diagnostics.n_basins, 3, "seed {i} missed a mode");
        assert_eq!(
            out.diagnostics.n_basins_effective, 3,
            "seed {i} effective basins"
        );
        if out.diagnostics.kernel == Some(CascadeKernel::FrozenStudentImh) {
            imh_count += 1;
        }
        let mut counts = [0_usize; 3];
        let mut total = 0_usize;
        for ch in &out.chains {
            for draw in ch {
                let u = target.z_to_u(draw);
                let best = (0..3)
                    .min_by(|&a, &b| {
                        let da: f64 = (0..10)
                            .map(|j| (u[j] - target.inner.centers[a][j]).powi(2))
                            .sum();
                        let db: f64 = (0..10)
                            .map(|j| (u[j] - target.inner.centers[b][j]).powi(2))
                            .sum();
                        da.total_cmp(&db)
                    })
                    .expect("3 modes");
                counts[best] += 1;
                total += 1;
            }
        }
        for (k, (&cnt, &exp)) in counts.iter().zip([0.45_f64, 0.35, 0.20].iter()).enumerate() {
            let got = (cnt as f64) / (total as f64);
            assert!(
                (got - exp).abs() < 0.08,
                "seed {i} mode {k}: occupancy {got:.3} vs expected {exp:.2} (counts={counts:?})"
            );
        }
    }
    assert!(
        imh_count >= 4,
        "expected FrozenStudentImh to remain admitted on >= 4/8 salted seeds, got {imh_count}/8"
    );
}
