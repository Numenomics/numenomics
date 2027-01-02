mod frozen_imh;
mod stage0_and_gates;

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::rng::PhaseDomain;
use numenomics_ir::{ModelGraph, WoodburyLinearBlock};

use super::compiled_target::CompiledTarget;
use super::dispatch::run_cascade_core;
use super::frozen_imh::{
    FrozenImhPlan, empirical_stationary_imh_accept, frozen_imh_thinning_stride,
    run_frozen_student_imh,
};
use super::routing::{
    FailClosedTarget, lift_collapsed_chains, select_schur_block, select_woodbury_block,
};
use super::stage0::{
    Stage0Outcome, Stage0ReducedTarget, back_sample_stage0_draw, try_run_stage0_gaussian_collapse,
};
use super::*;
use crate::cascade::multichart_tail::{ChartScale, StudentTComponent, StudentTMixture};
use crate::cascade::plan::{EvalBudget, Stopwatch};
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target};

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::VarType;

struct CorrelatedGaussian {
    dim: usize,
}

impl Target for CorrelatedGaussian {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for j in 0..self.dim {
            let s = if j == 0 { 0.25 } else { 1.0 + 0.2 * (j as f64) };
            let inv_v = 1.0 / (s * s);
            lp -= 0.5 * x[j] * x[j] * inv_v;
            grad[j] = -x[j] * inv_v;
        }
        lp
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

struct SymmetricBimodal {
    dim: usize,
    shift: f64,
}

impl Target for SymmetricBimodal {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d0_p = x[0] - self.shift;
        let d0_m = x[0] + self.shift;
        let mut rest = 0.0;
        for j in 1..self.dim {
            rest -= 0.5 * x[j] * x[j];
            grad[j] = -x[j];
        }
        let lp_p = -0.5 * d0_p * d0_p;
        let lp_m = -0.5 * d0_m * d0_m;
        let m = lp_p.max(lp_m);
        let wp = (lp_p - m).exp();
        let wm = (lp_m - m).exp();
        let denom = wp + wm;
        grad[0] = (-d0_p * wp - d0_m * wm) / denom;
        m + denom.ln() + rest
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

struct RosenbrockBanana;

impl Target for RosenbrockBanana {
    fn dim(&self) -> usize {
        4
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = [0.0; 4];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let a = x[0];
        let b = x[1] - 0.5 * (a * a - 1.0);
        let lp = -0.5 * a * a - 2.0 * b * b - 0.5 * x[2] * x[2] - 0.5 * x[3] * x[3];
        grad[0] = -a + 4.0 * b * a;
        grad[1] = -4.0 * b;
        grad[2] = -x[2];
        grad[3] = -x[3];
        lp
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

struct CenteredFunnel {
    k: usize,
}

impl Target for CenteredFunnel {
    fn dim(&self) -> usize {
        1 + self.k
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let log_tau = x[0];
        let inv_s2 = (-2.0 * log_tau).exp();
        let mut lp = -0.5 * log_tau * log_tau;
        let mut sum_sq = 0.0;
        for j in 1..=self.k {
            sum_sq += x[j] * x[j];
            lp -= 0.5 * x[j] * x[j] * inv_s2 + log_tau;
            grad[j] = -x[j] * inv_s2;
        }
        grad[0] = -log_tau + sum_sq * inv_s2 - (self.k as f64);
        lp
    }
}

#[test]
fn v06_routes_gaussian_to_row_mhmc_cleanly() {
    let target = CorrelatedGaussian { dim: 6 };
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 80,
        seed: 42,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained);
    assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::RowMhmc));
    assert!(out.diagnostics.constant_hessian);
    assert!(out.integral_estimate.is_none());
    assert_eq!(out.n_chains(), 2);
    assert_eq!(out.draws_per_chain(), 80);
    assert!(out.log_weights.is_none());
}

/// Equal mixture of Gaussians `N(m_k, diag s_k^2)`.
struct GaussianMixture(Vec<(Vec<f64>, Vec<f64>)>);

impl Target for GaussianMixture {
    fn dim(&self) -> usize {
        self.0[0].0.len()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; x.len()];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let logs: Vec<f64> = self
            .0
            .iter()
            .map(|(m, s)| {
                let z = x.iter().zip(m).zip(s).map(|((x, m), s)| (x - m) / s);
                -0.5 * z.map(|z| z * z).sum::<f64>() - s.iter().map(|s| s.ln()).sum::<f64>()
            })
            .collect();
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logs.iter().map(|l| (l - top).exp()).sum();
        grad.fill(0.0);
        for ((m, s), l) in self.0.iter().zip(&logs) {
            let share = (l - top).exp() / total;
            for i in 0..x.len() {
                grad[i] -= share * (x[i] - m[i]) / (s[i] * s[i]);
            }
        }
        top + total.ln()
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

fn run_mixture(parts: &[(&[f64], &[f64])], enable_symmetry: bool) -> CascadeOutput {
    let parts = parts.iter().map(|(m, s)| (m.to_vec(), s.to_vec()));
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 400,
        seed: 7,
        parallel_chains: false,
        enable_symmetry,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&GaussianMixture(parts.collect()), &cfg);
    assert!(!out.abstained);
    out
}

/// Share of each chain where `hit` holds.
fn shares(out: &CascadeOutput, hit: impl Fn(&[f64]) -> bool) -> Vec<f64> {
    let share = |c: &Vec<Vec<f64>>| c.iter().filter(|x| hit(x)).count() as f64 / c.len() as f64;
    out.chains.iter().map(share).collect()
}

#[test]
fn v06_samples_one_of_two_mirrored_basins_and_spreads_the_draws() {
    let target = SymmetricBimodal { dim: 4, shift: 5.0 };
    let base_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 400,
        seed: 7,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    // Default routing unfolds the symmetric orbit into `FrozenStudentImh` on clean low-D
    // light-tailed symmetric mixtures while preserving exact 50/50 mode balance.
    let imh_out = run_cascade(&target, &base_cfg);
    assert!(!imh_out.abstained);
    assert_eq!(
        imh_out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh)
    );
    assert_eq!(imh_out.diagnostics.n_basins_effective, 1);
    for share in shares(&imh_out, |x| x[0] > 0.0) {
        assert!((share - 0.5).abs() < 0.1, "{share}");
    }
    // When `AdaptiveWalnuts` is selected, it samples one folded copy and spreads draws.
    let aw_cfg = CascadeConfig {
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..base_cfg.clone()
    };
    let out = run_cascade(&target, &aw_cfg);
    assert!(!out.abstained);
    assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
    assert_eq!(out.diagnostics.n_basins_effective, 1);
    assert!(out.diagnostics.symmetry_spread);
    for share in shares(&out, |x| x[0] > 0.0) {
        assert!((share - 0.5).abs() < 0.1, "{share}");
    }
    // Without symmetry, the basins are two.
    let cfg = CascadeConfig {
        enable_symmetry: false,
        ..base_cfg
    };
    let out = run_cascade(&target, &cfg);
    assert!(matches!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh | CascadeKernel::MultiChartBridge)
    ));
    assert!(out.diagnostics.n_basins_effective >= 2);
}

/// Two components with a location and a scale each, as in a mixture model: exchanging the
/// labels exchanges the coordinates in pairs.
#[test]
fn v06_covers_both_labellings_of_a_mixture() {
    let parts: [(&[f64], &[f64]); 2] = [
        (&[-4.0, 4.0, 1.0, 2.5], &[0.4, 0.6, 0.2, 0.3]),
        (&[4.0, -4.0, 2.5, 1.0], &[0.6, 0.4, 0.3, 0.2]),
    ];
    // Default routing unfolds the symmetric orbit into `FrozenStudentImh` with exact balance.
    let out = run_mixture(&parts, true);
    assert!(matches!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh | CascadeKernel::AdaptiveWalnuts)
    ));
    for share in shares(&out, |x| x[0] > 0.0) {
        assert!((share - 0.5).abs() < 0.1, "{share}");
    }
    // A labelling is exchanged as a whole.
    let whole = |x: &[f64]| (x[0] > 0.0) == (x[1] < 0.0) && (x[0] > 0.0) == (x[2] > x[3]);
    assert!(shares(&out, whole).iter().all(|&s| s > 0.99));

    // Explicit `AdaptiveWalnuts` path also covers both labellings via symmetry spreading.
    let aw_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 400,
        seed: 7,
        parallel_chains: false,
        enable_symmetry: true,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let aw_parts = parts
        .iter()
        .map(|&(m, s)| (m.to_vec(), s.to_vec()))
        .collect();
    let aw_out = run_cascade(&GaussianMixture(aw_parts), &aw_cfg);
    assert!(!aw_out.abstained);
    assert_eq!(
        aw_out.diagnostics.kernel,
        Some(CascadeKernel::AdaptiveWalnuts)
    );
    assert!(aw_out.diagnostics.symmetry_spread);
    for share in shares(&aw_out, |x| x[0] > 0.0) {
        assert!((share - 0.5).abs() < 0.1, "{share}");
    }
    assert!(shares(&aw_out, whole).iter().all(|&s| s > 0.99));
}

#[test]
fn v06_keeps_basins_that_no_symmetry_relates() {
    let parts: [(&[f64], &[f64]); 2] = [
        (&[5.0, 1.0, 0.0], &[1.0, 0.8, 1.2]),
        (&[-5.0, -1.0, 2.0], &[0.8, 1.2, 1.0]),
    ];
    let with = run_mixture(&parts, true);
    assert!(matches!(
        with.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh | CascadeKernel::MultiChartBridge)
    ));
    assert_eq!(with.diagnostics.n_basins_effective, 2);
    assert!(!with.diagnostics.symmetry_spread);
    assert_eq!(with.chains, run_mixture(&parts, false).chains);
}

/// A basin of its own mirror image, and one that has another. Two thirds of the mass lie in
/// the pair, although the draws may come from one of its copies only.
#[test]
fn v06_weighs_basins_with_all_their_copies() {
    for seed in [1, 2, 7] {
        let parts = [[0.0, -7.0], [6.0, 4.0], [-6.0, 4.0]];
        let parts = parts.iter().map(|m| (m.to_vec(), vec![0.7; 2])).collect();
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 500,
            seed,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&GaussianMixture(parts), &cfg);
        assert!(out.diagnostics.symmetry_ln_order > 0.0);
        assert!(
            out.diagnostics.symmetry_spread
                || out.diagnostics.kernel == Some(CascadeKernel::FrozenStudentImh)
        );
        let (up, right) = (shares(&out, |x| x[1] > 0.0), shares(&out, |x| x[0] > 3.0));
        for (up, right) in up.iter().zip(&right) {
            assert!((up - 2.0 / 3.0).abs() < 0.07, "{seed}: {up}");
            assert!((right - 1.0 / 3.0).abs() < 0.07, "{seed}: {right}");
        }
    }
}

/// A tilt that hides near the mirror axis, and a constant of a size that would hide it anywhere.
#[test]
fn v06_ignores_the_additive_constant() {
    struct Tilted(f64);
    impl Target for Tilted {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.log_density_grad(x, &mut [0.0])
        }
        fn log_density_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
            let (a, t) = (x[0], (1e6 * x[0].powi(3)).tanh());
            g[0] = -a.powi(3) + 4.0 * a + 3e6 * a * a * (1.0 - t * t);
            -0.25 * (a * a - 4.0).powi(2) + t + self.0
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }
    for constant in [0.0, -1e9] {
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&Tilted(constant), &cfg);
        assert!(!out.diagnostics.symmetry_spread);
        // e / (e + 1/e)
        for share in shares(&out, |x| x[0] > 0.0) {
            assert!((share - 0.88).abs() < 0.06, "{constant}: {share}");
        }
    }
}

/// Even in the first coordinate up to 2.5, but not beyond, which a few points miss.
struct AlmostEven;

impl Target for AlmostEven {
    fn dim(&self) -> usize {
        2
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.log_density_grad(x, &mut [0.0; 2])
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let past = (x[0] - 2.5).max(0.0);
        let r = (1.0 + x[0] * x[0]).sqrt();
        grad[0] = -x[0] / r - 6.0 * past * past;
        grad[1] = 1.0 - x[1];
        -r - 0.5 * (x[1] - 1.0).powi(2) - 2.0 * past.powi(3)
    }
    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

#[test]
fn v06_repeats_the_run_if_the_draws_refute_a_symmetry() {
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 400,
        seed: 7,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&AlmostEven, &cfg);
    let note = |s: &str| out.diagnostics.notes.iter().any(|n| n.contains(s));
    assert!(note("repeated without it"), "{:?}", out.diagnostics.notes);
    assert!(!out.abstained && !out.diagnostics.symmetry_spread);
    assert!(out.diagnostics.symmetry_ln_order == 0.0 && out.diagnostics.symmetry_evals == 0);
    assert_eq!(out.draws_per_chain(), 400);
    let (low, high) = (|x: &[f64]| x[0] < -3.0, |x: &[f64]| x[0] > 3.0);
    let total = |v: Vec<f64>| v.iter().sum::<f64>();
    assert!(total(shares(&out, low)) > total(shares(&out, high)));
}

/// Two kinds of basin, each with a mirror image: neither kind may be lost.
#[test]
fn v06_folds_only_the_copies() {
    let out = run_mixture(
        &[
            (&[6.0, 0.0], &[1.0, 1.0]),
            (&[-6.0, 0.0], &[1.0, 1.0]),
            (&[6.0, 9.0], &[1.0, 1.0]),
            (&[-6.0, 9.0], &[1.0, 1.0]),
        ],
        true,
    );
    assert_eq!(out.diagnostics.n_basins_effective, 2);
    let chain_mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    for hit in [|x: &[f64]| x[0] > 0.0, |x: &[f64]| x[1] > 4.5] {
        let share = chain_mean(shares(&out, hit));
        assert!((share - 0.5).abs() < 0.12, "{share}");
    }
}

#[test]
fn v06_runs_adaptive_walnuts_on_curved_banana_with_zero_divergences() {
    let target = RosenbrockBanana;
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 120,
        seed: 19,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained);
    assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
    assert_eq!(
        out.diagnostics.output_contract,
        OutputContract::IndependentBatch
    );
    assert!(out.log_weights.is_none());
    assert!(out.integral_estimate.is_none());
    assert_eq!(out.diagnostics.n_divergent, 0);
    assert_eq!(out.n_chains(), 2);
    assert_eq!(out.draws_per_chain(), 120);
    assert!(out.flat_draws().iter().all(|v| v.is_finite()));
}

#[test]
fn v06_whitebox_flattens_centered_funnel_and_supports_integral_estimate_contract() {
    let target = CenteredFunnel { k: 4 };
    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let lt = g.var(blk, 0);
    g.add_factor(
        "prior_lt",
        FactorKind::StdNormal,
        core::slice::from_ref(&lt),
    )
    .unwrap();
    for j in 1..=4 {
        g.add_factor(
            format!("child_{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
        )
        .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("test", g);
    assert_eq!(mg.funnel_edges.len(), 4);

    let cfg_schur = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 80,
        seed: 11,
        parallel_chains: false,
        output_contract: OutputContract::IntegralEstimate,
        ..CascadeConfig::default()
    };
    let out_schur = run_cascade_with_model(&target, Some(&mg), &cfg_schur);
    assert!(!out_schur.abstained);
    assert!(out_schur.diagnostics.whitebox_active);
    assert_eq!(out_schur.diagnostics.whitebox_schur_eliminated, 4);
    assert_eq!(out_schur.diagnostics.n_divergent, 0);
    let ie_schur = out_schur
        .integral_estimate
        .as_ref()
        .expect("IntegralEstimate summary must be populated under Schur");
    assert!(ie_schur.log_z_hat.is_finite());
    assert!(ie_schur.log_z_mcse.is_finite() && ie_schur.log_z_mcse >= 0.0);
    assert!(ie_schur.kish_ess > 50.0);
    // Astra P1.5: 5D Schur IntegralEstimate MUST return 5D original-coordinate moments!
    assert_eq!(ie_schur.mean_estimate.len(), 5);
    assert_eq!(ie_schur.second_moment_estimate.len(), 5);
    // Astra P1.6: CenteredFunnel has Unknown normalization provenance.
    assert_eq!(
        ie_schur.normalization_provenance,
        NormalizationProvenance::Unknown
    );
    assert!(!ie_schur.is_absolute_evidence);
    assert!(ie_schur.absolute_log_z_hat.is_none());

    let cfg = CascadeConfig {
        enable_whitebox_schur: false,
        ..cfg_schur
    };
    let out = run_cascade_with_model(&target, Some(&mg), &cfg);
    assert!(!out.abstained);
    assert!(out.diagnostics.whitebox_active);
    assert_eq!(out.diagnostics.whitebox_funnel_edges, 4);
    assert_eq!(out.diagnostics.n_divergent, 0);
    let ie = out
        .integral_estimate
        .as_ref()
        .expect("IntegralEstimate summary must be populated");
    assert!(ie.log_z_hat.is_finite());
    assert!(ie.log_z_mcse.is_finite() && ie.log_z_mcse >= 0.0);
    assert!(ie.kish_ess > 50.0);
    assert_eq!(ie.mean_estimate.len(), 5);
}

#[test]
fn adversarial_disabled_affine_peel_invalidates_post_peel_schur_certificate() {
    // Astra P0.2: With `enable_whitebox_peel = false`, a ModelGraph whose Schur block
    // requires affine peeling MUST NOT apply that post-peel certificate to raw `z` coords.
    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let u0 = g.var(blk, 0);
    g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
        .unwrap();
    for j in 1..5 {
        g.add_factor(
            format!("p{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), Expr::c(0.0), u0.clone().exp()],
        )
        .unwrap();
    }
    let mut mg = ModelGraph::from_factor_graph("test", g);
    // Construct a swapped-coordinate affine peel (`u = P z`, swapping 0 and 4).
    let mut mat = vec![0.0; 25];
    let perm = [4, 1, 2, 3, 0];
    for (r, &c) in perm.iter().enumerate() {
        mat[r * 5 + c] = 1.0;
    }
    mg.affine_peel = Some(numenomics_ir::AffinePeel {
        dim: 5,
        matrix_a: mat.clone(),
        matrix_a_inv: mat,
        shift_b: vec![0.0; 5],
        log_abs_det_a: 0.0,
        peeled_var: "u".to_owned(),
    });
    mg.requires_affine_peel = true;
    for b in &mut mg.schur_blocks {
        b.requires_affine_peel = true;
    }
    for e in &mut mg.funnel_edges {
        e.requires_affine_peel = true;
    }

    // Swapped-coordinate funnel target: z[4] is the scale parent in raw z coordinates.
    struct SwappedFunnel;
    impl Target for SwappedFunnel {
        fn dim(&self) -> usize {
            5
        }
        fn log_density(&self, z: &[f64]) -> f64 {
            let mut g = [0.0; 5];
            self.log_density_grad(z, &mut g)
        }
        fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
            let lt = z[4];
            let inv_s2 = (-2.0 * lt).exp();
            let mut lp = -0.5 * lt * lt;
            let mut glt = -lt;
            for &j in &[1, 2, 3, 0] {
                lp -= 0.5 * z[j] * z[j] * inv_s2 + lt;
                glt += z[j] * z[j] * inv_s2 - 1.0;
                grad[j] = -z[j] * inv_s2;
            }
            grad[4] = glt;
            lp
        }
    }

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 5,
        parallel_chains: false,
        enable_whitebox_peel: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&SwappedFunnel, Some(&mg), &cfg);
    assert!(
        !out.diagnostics.whitebox_active,
        "post-peel Schur/funnel must be invalidated when affine peel is disabled"
    );
    assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
    assert_eq!(out.diagnostics.whitebox_funnel_edges, 0);
}

#[test]
fn adversarial_dplr_low_dim_no_panic_with_dense_disabled() {
    // Astra P1.8: DPLR must never panic for d = 2..=8 with `allow_dense_metric = false`.
    for dim in 2..=8 {
        let target = CorrelatedGaussian { dim };
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 60,
            seed: 100 + dim as u64,
            parallel_chains: false,
            allow_dense_metric: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained, "d={dim} unexpectedly abstained");
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
    }
}

#[test]
fn adversarial_forced_row_mhmc_respects_hard_max_evals() {
    // Helium #1 P1-3: forced ROW-MHMC with small max_evals must NEVER forward 0 to v0.5.
    for cap in [32usize, 512, 1000] {
        let target = CorrelatedGaussian { dim: 6 };
        let cfg = CascadeConfig {
            max_evals: cap,
            n_chains: 2,
            draws_per_chain: 80,
            seed: 23,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::RowMhmc),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            out.diagnostics.total_evals <= cap as u64,
            "cap={cap}: total_evals={} exceeded hard cap",
            out.diagnostics.total_evals
        );
    }
}

#[test]
fn adversarial_schur_lift_failure_abstains_instead_of_dropping_draws() {
    use core::sync::atomic::AtomicUsize;

    let base = CenteredFunnel { k: 4 };
    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let lt = g.var(blk, 0);
    g.add_factor(
        "prior_lt",
        FactorKind::StdNormal,
        core::slice::from_ref(&lt),
    )
    .unwrap();
    for j in 1..=4 {
        g.add_factor(
            format!("child_{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
        )
        .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("test", g);
    // Baseline run establishes the exact total evaluation count (including the 40 final lifts).
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        seed: 11,
        parallel_chains: false,
        output_contract: OutputContract::IndependentBatch,
        // The fault is injected by call number on the target itself, so the sampler has to
        // run on it; a compiled density would replace nearly all of those calls.
        enable_compiled_density: false,
        ..CascadeConfig::default()
    };
    let ib_ok = run_cascade_with_model(&base, Some(&mg), &cfg);
    assert!(!ib_ok.abstained);
    assert_eq!(ib_ok.diagnostics.whitebox_schur_eliminated, 4);
    assert_eq!(ib_ok.n_chains(), 2);
    assert_eq!(ib_ok.draws_per_chain(), 20);
    let ib_total = ib_ok.diagnostics.total_evals as usize;
    assert!(ib_total > 40);

    // Wrapper that fails strictly during the production Schur lift phase (leaving >= 2 draws
    // per chain if failed lifts were silently dropped).
    struct FailLiftAt {
        inner: CenteredFunnel,
        calls: AtomicUsize,
        fail_call: usize,
    }
    impl Target for FailLiftAt {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.log_density(x)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let idx = self.calls.fetch_add(1, Ordering::Relaxed);
            if idx == self.fail_call {
                grad.fill(f64::NAN);
                return f64::NEG_INFINITY;
            }
            self.inner.log_density_grad(x, grad)
        }
    }

    // Fail 10th-from-last call (strictly inside the 40-draw lift loop).
    let failing = FailLiftAt {
        inner: CenteredFunnel { k: 4 },
        calls: AtomicUsize::new(0),
        fail_call: ib_total - 10,
    };
    let fail_out = run_cascade_with_model(&failing, Some(&mg), &cfg);
    assert!(
        fail_out.abstained,
        "lift failure must abstain rather than silently dropping a draw"
    );
    assert!(
        fail_out
            .abstain_reason
            .as_deref()
            .is_some_and(|r| r.contains("conditional lift failed")),
        "unexpected abstain_reason: {:?}",
        fail_out.abstain_reason
    );
    assert_eq!(fail_out.chains.len(), 0);
    assert_eq!(fail_out.diagnostics.n_chains, 0);
    assert_eq!(fail_out.diagnostics.draws_per_chain, 0);
    assert!(fail_out.integral_estimate.is_none());
}

#[test]
fn adversarial_huge_mean_shift_never_silently_truncates_core_marginal() {
    // Astra follow-up finding #1: u ~ N(0, 1), w_i | u ~ N(2^33 * u^2, 1), i = 1..=4.
    // The true marginal on u is standard normal. Previously, failed symbolic verification
    // still admitted ExactSecant (0 precision parents), and the secant guard returned -inf
    // without incrementing stationarity_failures, silently truncating |u| <= 0.22897.
    struct HugeQuadraticMeanShift;
    impl HugeQuadraticMeanShift {
        const SCALE: f64 = (1_u64 << 33) as f64;
    }
    impl Target for HugeQuadraticMeanShift {
        fn dim(&self) -> usize {
            5
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 5];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u = x[0];
            let mu = Self::SCALE * u * u;
            let dmu = 2.0 * Self::SCALE * u;
            let mut lp = -0.5 * u * u;
            let mut gu = -u;
            for i in 1..5 {
                let r = x[i] - mu;
                lp -= 0.5 * r * r;
                gu += r * dmu;
                grad[i] = -r;
            }
            grad[0] = gu;
            lp
        }
    }

    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let u0 = g.var(blk, 0);
    g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
        .unwrap();
    let mu = Expr::c(HugeQuadraticMeanShift::SCALE) * u0.clone() * u0;
    for j in 1..=4 {
        g.add_factor(
            format!("child_{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), mu.clone(), Expr::c(1.0)],
        )
        .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("test", g);
    assert_eq!(mg.schur_blocks.len(), 1);
    assert_eq!(mg.schur_blocks[0].prec_parent_core_indices.len(), 0);

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 100,
        seed: 11,
        parallel_chains: false,
        // Keep Schur on the target; its values are too large to certify a lift.
        enable_compiled_density: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&HugeQuadraticMeanShift, Some(&mg), &cfg);
    assert_eq!(
        out.diagnostics.whitebox_schur_eliminated, 0,
        "failed symbolic probe must refuse to admit the unreliable secant route"
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("refusing unreliable secant route")),
        "expected refusal note, got: {:?}",
        out.diagnostics.notes
    );

    // Even when `diag_prec_exprs` is absent (no setup probe), a runtime secant rejection
    // MUST record recovery_failures and abort Schur rather than silently truncating |u|.
    let mut mg_no_sym = mg;
    mg_no_sym.schur_blocks[0].diag_prec_exprs = None;
    let out_no_sym = run_cascade_with_model(&HugeQuadraticMeanShift, Some(&mg_no_sym), &cfg);
    assert_eq!(
        out_no_sym.diagnostics.whitebox_schur_eliminated, 0,
        "runtime secant recovery failure must abort Schur rather than silently truncating"
    );
    assert!(
        out_no_sym
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Layer-2 Schur aborted after")),
        "expected recovery-failure fallback note, got: {:?}",
        out_no_sym.diagnostics.notes
    );
}

#[test]
fn adversarial_symbolic_precision_overflow_never_silently_truncates() {
    // Astra re-audit blocker: u ~ N(0, 1), w_i | u ~ N(0, exp(s(u))^2), i = 1..=4 with
    // s(u) = -400 / (1 + exp(10 * (u + shift))). Tests both:
    //   - `raw_nan_grad = true`: `grad[i] = -w * inv_var` gives `0.0 * inf = NaN`, caught by
    //     `Counted::log_density_grad` via `inner_counter.n_faults()`.
    //   - `raw_nan_grad = false`: zero-guarded `grad[i] = 0.0` at `w = 0`, caught directly
    //     by `eval_symbolic_diag_fast` via `schur.recovery_failures()`.
    struct SymbolicOverflowTarget {
        shift: f64,
        slope: f64,
        raw_nan_grad: bool,
    }
    impl SymbolicOverflowTarget {
        fn log_std_and_deriv(&self, u: f64) -> (f64, f64) {
            let z = self.slope * (u + self.shift);
            let ez = z.exp();
            let denom = 1.0 + ez;
            let s = -400.0 / denom;
            let ds = if ez.is_finite() {
                400.0 * self.slope * ez / (denom * denom)
            } else {
                0.0
            };
            (s, ds)
        }
    }
    impl Target for SymbolicOverflowTarget {
        fn dim(&self) -> usize {
            5
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 5];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let u = x[0];
            let (s, ds) = self.log_std_and_deriv(u);
            let inv_var = (-2.0 * s).exp();
            let mut lp = -0.5 * u * u;
            let mut gu = -u;
            for i in 1..5 {
                let w = x[i];
                let q = if w == 0.0 { 0.0 } else { w * w * inv_var };
                lp += -0.5 * q - s;
                gu += (q - 1.0) * ds;
                grad[i] = if !self.raw_nan_grad && w == 0.0 {
                    0.0
                } else {
                    -w * inv_var
                };
            }
            grad[0] = gu;
            lp
        }
    }

    let build_mg = |shift: f64, slope: f64| {
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let u0 = g.var(blk, 0);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        let z = Expr::c(slope) * (u0 + Expr::c(shift));
        let s = Expr::c(-400.0) / (Expr::c(1.0) + Expr::exp(z));
        let sigma = Expr::exp(s);
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), sigma.clone()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("sym_overflow", g);
        assert_eq!(mg.schur_blocks.len(), 1);
        assert!(mg.schur_blocks[0].diag_prec_exprs.is_some());
        mg
    };

    // Case 1 (shift = 1.0, slope = 10.0, exact Astra reproducer): overflow occurs around
    // u < -1.20627. Must abort Schur for BOTH raw `0*inf=NaN` gradients (Counted fault)
    // and zero-guarded gradients (symbolic recovery failure) under both output contracts.
    let mg_core = build_mg(1.0, 10.0);
    for raw_nan_grad in [true, false] {
        let target_core = SymbolicOverflowTarget {
            shift: 1.0,
            slope: 10.0,
            raw_nan_grad,
        };
        for contract in [
            OutputContract::IndependentBatch,
            OutputContract::IntegralEstimate,
        ] {
            let cfg = CascadeConfig {
                n_chains: 2,
                draws_per_chain: 100,
                seed: 11,
                parallel_chains: false,
                output_contract: contract,
                // Keep Schur on the target; its values are too large to certify a lift.
                enable_compiled_density: false,
                ..CascadeConfig::default()
            };
            let out = run_cascade_with_model(&target_core, Some(&mg_core), &cfg);
            assert_eq!(
                out.diagnostics.whitebox_schur_eliminated, 0,
                "symbolic precision overflow (raw_nan_grad={raw_nan_grad}, {contract:?}) must abort Schur"
            );
            assert!(
                out.diagnostics
                    .notes
                    .iter()
                    .any(|n| n.contains("Layer-2 Schur aborted after")),
                "expected Schur abort note (raw_nan_grad={raw_nan_grad}, {contract:?}), got: {:?}",
                out.diagnostics.notes
            );
        }
    }

    // Case 2: Deterministically inject a Counted oracle NaN-gradient fault strictly during
    // the post-sampling IntegralEstimate stage (after core sampling and conditional lifts
    // have succeeded with Schur active). Verify that the post-estimation guard abstains,
    // clears chains and integral_estimate, and omits the misleading logZ success note.
    struct DelayedFaultTarget {
        inner: CenteredFunnel,
        calls: AtomicU64,
        fault_at: u64,
    }
    impl Target for DelayedFaultTarget {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.inner.log_density(x)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let n = self.calls.fetch_add(1, Ordering::Relaxed);
            let lp = self.inner.log_density_grad(x, grad);
            if n == self.fault_at {
                grad[1] = f64::NAN;
            }
            lp
        }
    }
    let mut g_ie = FactorGraph::new();
    let blk_ie = g_ie
        .add_block("u", VarType::Continuous, &[5], false)
        .unwrap();
    let lt_ie = g_ie.var(blk_ie, 0);
    g_ie.add_factor(
        "prior_lt",
        FactorKind::StdNormal,
        core::slice::from_ref(&lt_ie),
    )
    .unwrap();
    for j in 1..=4 {
        g_ie.add_factor(
            format!("x_{j}"),
            FactorKind::Normal,
            &[g_ie.var(blk_ie, j), Expr::c(0.0), Expr::exp(lt_ie.clone())],
        )
        .unwrap();
    }
    let mg_ie = ModelGraph::from_factor_graph("delayed_fault_funnel", g_ie);
    let baseline_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        seed: 11,
        parallel_chains: false,
        output_contract: OutputContract::IndependentBatch,
        // The fault is injected by call number on the target itself, so the sampler has to
        // run on it; a compiled density would replace nearly all of those calls.
        enable_compiled_density: false,
        ..CascadeConfig::default()
    };
    let baseline_out = run_cascade_with_model(
        &DelayedFaultTarget {
            inner: CenteredFunnel { k: 4 },
            calls: AtomicU64::new(0),
            fault_at: u64::MAX,
        },
        Some(&mg_ie),
        &baseline_cfg,
    );
    assert_eq!(baseline_out.diagnostics.whitebox_schur_eliminated, 4);
    assert!(!baseline_out.abstained);

    let ie_cfg = CascadeConfig {
        output_contract: OutputContract::IntegralEstimate,
        ..baseline_cfg
    };
    let out_ie = run_cascade_with_model(
        &DelayedFaultTarget {
            inner: CenteredFunnel { k: 4 },
            calls: AtomicU64::new(0),
            fault_at: baseline_out.diagnostics.total_evals + 5,
        },
        Some(&mg_ie),
        &ie_cfg,
    );
    assert_eq!(
        out_ie.diagnostics.whitebox_schur_eliminated, 4,
        "delayed fault must trigger during integral-estimation stage with Schur active (notes={:?})",
        out_ie.diagnostics.notes
    );
    assert!(
        out_ie.abstained,
        "integral-stage symbolic overflow must abstain rather than return biased logZ"
    );
    assert!(out_ie.integral_estimate.is_none());
    assert_eq!(out_ie.chains.len(), 0);
    assert!(
        !out_ie
            .diagnostics
            .notes
            .iter()
            .any(|n| n.starts_with("IntegralEstimate (Schur orig-coord")),
        "discarded integral estimate must not leave a misleading success note: {:?}",
        out_ie.diagnostics.notes
    );
    assert!(
        out_ie
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("during post-sampling stage")),
        "expected post-sampling abort note, got: {:?}",
        out_ie.diagnostics.notes
    );
}

#[test]
fn adversarial_exhausted_scout_never_fabricates_multimodal_valley() {
    // Astra regression probe #3: 32D isotropic Gaussian with variance 1e6, seed 42,
    // max_evals = 7. Refused midpoint evaluations from an exhausted BudgetedTarget
    // must never be interpreted as deep multimodal valleys.
    struct WideGaussian32D;
    impl Target for WideGaussian32D {
        fn dim(&self) -> usize {
            32
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * 1e-6 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut sum_sq = 0.0;
            for (g, &v) in grad.iter_mut().zip(x.iter()) {
                sum_sq += v * v;
                *g = -1e-6 * v;
            }
            -0.5 * 1e-6 * sum_sq
        }
    }
    let cfg = CascadeConfig {
        max_evals: 7,
        n_chains: 2,
        draws_per_chain: 4,
        seed: 42,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&WideGaussian32D, &cfg);
    assert_ne!(
        out.diagnostics.kernel,
        Some(CascadeKernel::MultiChartBridge),
        "exhausted scout budget must never fabricate a multimodal barrier"
    );
    assert!(
        out.diagnostics.total_evals <= 7,
        "total_evals={} exceeded cap 7",
        out.diagnostics.total_evals
    );
}

#[test]
fn adversarial_schur_tiny_max_evals_never_exceeds_cap() {
    // Astra follow-up finding #3: setup probes must check affordability before calling target.
    let target = CenteredFunnel { k: 4 };
    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let lt = g.var(blk, 0);
    g.add_factor(
        "prior_lt",
        FactorKind::StdNormal,
        core::slice::from_ref(&lt),
    )
    .unwrap();
    for j in 1..=4 {
        g.add_factor(
            format!("child_{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
        )
        .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("test", g);
    for cap in [1_usize, 2, 3] {
        let counter = EvalCounter::new();
        let counted = Counted::new(&target, &counter);
        let cfg = CascadeConfig {
            max_evals: cap,
            n_chains: 2,
            draws_per_chain: 20,
            seed: 11,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&counted, Some(&mg), &cfg);
        assert!(
            counter.total() <= cap as u64,
            "cap={cap}: independent counter saw {} evals",
            counter.total()
        );
        assert!(
            out.diagnostics.total_evals <= cap as u64,
            "cap={cap}: diagnostics reported {} evals",
            out.diagnostics.total_evals
        );
    }
}

/// The integral estimate gets only what the scout and the v0.5 kernel left over.
#[test]
fn integral_estimate_after_a_v05_kernel_stays_within_the_budget() {
    let value = |x: &[f64]| -0.5 * x.iter().map(|x| x * x).sum::<f64>();
    let target = crate::target::FnTarget::new(4, value, move |x: &[f64], grad: &mut [f64]| {
        grad.iter_mut().zip(x).for_each(|(g, x)| *g = -x);
        value(x)
    });
    for kernel in [CascadeKernel::RowMhmc, CascadeKernel::MultiChartBridge] {
        let counter = EvalCounter::new();
        let cfg = CascadeConfig {
            max_evals: 10_000,
            n_chains: 2,
            draws_per_chain: 100_000,
            seed: 5,
            force_kernel: Some(kernel),
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&Counted::new(&target, &counter), &cfg);
        assert!(counter.total() <= 10_000, "{kernel:?}: {}", counter.total());
        assert_eq!(out.diagnostics.total_evals, counter.total(), "{kernel:?}");
    }
}

#[test]
fn adversarial_parallel_schur_lift_one_reservation_short_abstains_whole_batch() {
    let base = CenteredFunnel { k: 4 };
    let mut g = FactorGraph::new();
    let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
    let lt = g.var(blk, 0);
    g.add_factor(
        "prior_lt",
        FactorKind::StdNormal,
        core::slice::from_ref(&lt),
    )
    .unwrap();
    for j in 1..=4 {
        g.add_factor(
            format!("child_{j}"),
            FactorKind::Normal,
            &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
        )
        .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("test", g);
    let peeled = StructuralPulledTarget::from_model_graph(&base, &mg, false, false);
    let spec = SchurCollapseSpec::new(
        5,
        vec![1, 2, 3, 4],
        vec![0],
        (0..4).map(|i| (i, i)).collect(),
        vec![0; 4],
        1,
        vec![0],
        1,
        0,
    )
    .expect("valid spec");
    let mut schur = SchurCollapsedTarget::new_exact_secant(&base, spec);
    let exprs = (0..4)
        .map(|_| {
            numenomics_ir::CompiledScalarExpr::from_expr(&(Expr::c(-2.0) * Expr::Slot(0)).exp())
        })
        .collect();
    let (ok, _) = schur.try_enable_symbolic_diag_prec(exprs);
    assert!(ok);
    assert_eq!(schur.lift_draw_eval_cost(), 1);

    let core_chains: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|c| {
            (0..20)
                .map(|i| vec![0.05 * ((c + i) as f64 - 10.0)])
                .collect()
        })
        .collect();
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 20,
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    // 80 draws at cost 1 each, with only 79 reservations available across 4 threads.
    let res = lift_collapsed_chains(
        "Schur",
        |u_core, rng| schur.lift_draw(u_core, rng),
        &peeled,
        &core_chains,
        &cfg,
        79,
        1,
    );
    let err = res.expect_err("one-reservation-short parallel lift must abstain whole batch");
    assert!(
        err.contains("exhausted evaluation budget"),
        "unexpected error: {err}"
    );
}
