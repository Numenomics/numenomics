//! Comprehensive numerical proof & verification tests for `numenomics-cert-pdmp`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::needless_range_loop
)]

use numenomics_cert_pdmp::cert_core::{
    CertifiedCoreConfig, CertifiedCoreOutcome, ClaimScope, RefusalReason, RheeGlynnState,
    rhee_glynn_ratio, run_certified_core, run_certified_core_blockwise, verify_core_proof,
};
use numenomics_cert_pdmp::enclosure::{
    Interval, ReferenceMeasureKind, ResidualEnclosure, ResidualEnclosureTarget,
};
use numenomics_cert_pdmp::spdmp::{
    ImplicitIsingLatticeOracle, LazyCoordView, LinearRateBound, RayIntervalTarget, RayTaylorOracle,
    SparseCholeskyBarrierOracle, SpdmpConfig, StickyBpsConfig, StickyBpsTarget,
    run_sequential_sticky_zigzag, run_sticky_bps, run_windowed_parallel_sticky_zigzag,
};

// ============================================================================
// 1. Exact Tilted Integral on [0, 1] with exp(8x) (Fixes crown_os.rs bug)
// ============================================================================

#[derive(Debug)]
struct ExpTilt1D {
    slope: f64,
}

impl ResidualEnclosureTarget for ExpTilt1D {
    fn target_digest(&self) -> [u8; 32] {
        [1; 32]
    }
    fn dim(&self) -> usize {
        1
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        ReferenceMeasureKind::Lebesgue
    }
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
        Some(self.slope * z[0])
    }
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        let mid = f64::midpoint(cell_lo[0], cell_hi[0]);
        Some(ResidualEnclosure::QuadraticTaylor {
            center: vec![mid],
            const_term: self.slope * mid,
            linear: vec![self.slope],
            quad_diag: vec![0.0],
            remainder: Interval::point(0.0),
        })
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        Some(0.0)
    }
}

#[test]
fn certified_core_exp8x_exact_no_loose_corner_bug() {
    let target = ExpTilt1D { slope: 8.0 };
    let cfg = CertifiedCoreConfig {
        max_cells: 1,
        n_strat_samples: 64,
        n_rejection_samples: 128,
        claim_scope: ClaimScope::FullSpace,
        ..Default::default()
    };
    let out = run_certified_core(&target, &[0.0], &[1.0], &cfg);
    let CertifiedCoreOutcome::Certified(res) = out else {
        panic!("expected admission");
    };
    let truth = (8.0_f64.exp() - 1.0) / 8.0; // 372.494749...
    assert!((res.z_lo - truth).abs() < 1e-8, "z_lo={}", res.z_lo);
    assert!((res.z_hi - truth).abs() < 1e-8, "z_hi={}", res.z_hi);
    assert!(res.tv_cert.tv_bound < 1e-10, "tv={}", res.tv_cert.tv_bound);
    assert_eq!(res.n_rejection_accepted, 128);
    assert_eq!(res.n_rejection_proposals, 128); // 100% acceptance!
    assert!(verify_core_proof(&res.proof, &target).is_ok());
}

// ============================================================================
// 2. Eight Schools Collapsed 2D Core (mu, log_tau)
// ============================================================================

#[derive(Debug)]
struct EightSchools2D {
    y: [f64; 8],
    sigma: [f64; 8],
}

impl EightSchools2D {
    fn new() -> Self {
        Self {
            y: [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            sigma: [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        }
    }

    fn eval_point_full(&self, mu: f64, eta: f64) -> f64 {
        let tau = eta.exp();
        let tau2 = tau * tau;
        // N(0, 5^2) prior on mu + Half-Cauchy(0, 5) prior on tau + Jacobian eta
        let log_p_mu = -0.5 * (mu / 5.0).powi(2);
        let log_p_tau = -(1.0 + tau2 / 25.0).ln() + eta;
        let mut ll = 0.0;
        for j in 0..8 {
            let v = self.sigma[j] * self.sigma[j] + tau2;
            let d = self.y[j] - mu;
            ll += -0.5 * (v.ln() + (d * d) / v);
        }
        log_p_mu + log_p_tau + ll
    }
}

impl ResidualEnclosureTarget for EightSchools2D {
    fn target_digest(&self) -> [u8; 32] {
        [8; 32]
    }
    fn dim(&self) -> usize {
        2
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        ReferenceMeasureKind::Lebesgue
    }
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
        Some(self.eval_point_full(z[0], z[1]))
    }
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        let mu_c = f64::midpoint(cell_lo[0], cell_hi[0]);
        let eta_c = f64::midpoint(cell_lo[1], cell_hi[1]);
        let mu_iv = Interval::new(cell_lo[0], cell_hi[0])?;
        let eta_iv = Interval::new(cell_lo[1], cell_hi[1])?;
        let d_mu = mu_iv.sub(Interval::point(mu_c));
        let d_eta = eta_iv.sub(Interval::point(eta_c));

        // Center value and gradient at (mu_c, eta_c)
        let f0 = self.eval_point_full(mu_c, eta_c);
        let tau_c = eta_c.exp();
        let tau_sq_center = tau_c * tau_c;
        let mut g_mu = -mu_c / 25.0;
        let mut g_eta = 1.0 - (2.0 * tau_sq_center / 25.0) / (1.0 + tau_sq_center / 25.0);
        for j in 0..8 {
            let v = self.sigma[j] * self.sigma[j] + tau_sq_center;
            let diff = self.y[j] - mu_c;
            g_mu += diff / v;
            g_eta += (-1.0 / v + (diff * diff) / (v * v)) * tau_sq_center;
        }

        // Interval Hessian over [mu_iv, eta_iv] for sound 1st-order Taylor remainder:
        // f(z) in f(c) + g(c)^T (z - c) + 0.5 * (z - c)^T H(box) (z - c)
        let tau2_iv = eta_iv.mul(Interval::point(2.0)).exp();
        let one_plus = Interval::point(1.0).add(tau2_iv.mul(Interval::point(1.0 / 25.0)));
        // d^2/d_eta^2 (-ln(1 + tau2/25)) = -4 * (tau2/25) / (1 + tau2/25)^2
        let u_iv = tau2_iv.mul(Interval::point(1.0 / 25.0));
        let h_eta_prior = Interval::point(-4.0).mul(u_iv).div(one_plus.sq())?;

        let mut h_mumu = Interval::point(-1.0 / 25.0);
        let mut h_mueta = Interval::point(0.0);
        let mut h_etaeta = h_eta_prior;

        for j in 0..8 {
            let s2 = Interval::point(self.sigma[j] * self.sigma[j]);
            let v_iv = s2.add(tau2_iv);
            let diff_iv = Interval::point(self.y[j]).sub(mu_iv);
            let inv_v = Interval::point(1.0).div(v_iv)?;
            let inv_v2 = inv_v.sq();
            let inv_v3 = inv_v2.mul(inv_v);
            h_mumu = h_mumu.sub(inv_v);
            h_mueta = h_mueta.sub(Interval::point(2.0).mul(diff_iv).mul(tau2_iv).mul(inv_v2));
            // d/d_eta [ (-1/v + d^2/v^2) * tau2 ] = 2*tau2 * (-s2/v^2 + d^2*(s2 - tau2)/v^3)
            let term1 = s2.neg().mul(inv_v2);
            let term2 = diff_iv.sq().mul(s2.sub(tau2_iv)).mul(inv_v3);
            h_etaeta = h_etaeta.add(Interval::point(2.0).mul(tau2_iv).mul(term1.add(term2)));
        }

        let rem = Interval::point(0.5)
            .mul(h_mumu)
            .mul(d_mu.sq())
            .add(h_mueta.mul(d_mu).mul(d_eta))
            .add(Interval::point(0.5).mul(h_etaeta).mul(d_eta.sq()));

        Some(ResidualEnclosure::QuadraticTaylor {
            center: vec![mu_c, eta_c],
            const_term: f0,
            linear: vec![g_mu, g_eta],
            quad_diag: vec![0.0, 0.0],
            remainder: rem,
        })
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        None // Box-conditional test
    }
}

#[test]
fn certified_core_eight_schools_2d_box_conditional() {
    let target = EightSchools2D::new();
    let lo = [0.0, -1.0];
    let hi = [16.0, 2.8];

    // FullSpace must be refused due to unbounded exterior tail
    let full_cfg = CertifiedCoreConfig {
        claim_scope: ClaimScope::FullSpace,
        ..Default::default()
    };
    assert!(matches!(
        run_certified_core(&target, &lo, &hi, &full_cfg),
        CertifiedCoreOutcome::Refused {
            reason: RefusalReason::UnboundedExteriorTail,
            ..
        }
    ));

    // BoxConditional succeeds with tight [Z_lo, Z_hi], TV bound, Theorem-B & replayable proof
    let cfg = CertifiedCoreConfig {
        claim_scope: ClaimScope::BoxConditional,
        max_cells: 1024,
        target_relative_gap: 0.05,
        n_strat_samples: 4096,
        cost_budget: 1e18,
        ..Default::default()
    };
    let out = run_certified_core(&target, &lo, &hi, &cfg);
    let CertifiedCoreOutcome::Certified(res) = out else {
        panic!("expected BoxConditional certification: {out:?}");
    };

    // Exact 2D midpoint quadrature truth on 200x200 grid
    let nx = 200;
    let ny = 200;
    let dx = (hi[0] - lo[0]) / f64::from(nx);
    let dy = (hi[1] - lo[1]) / f64::from(ny);
    let mut quad_truth = 0.0_f64;
    for ix in 0..nx {
        let mu = lo[0] + (f64::from(ix) + 0.5) * dx;
        for iy in 0..ny {
            let eta = lo[1] + (f64::from(iy) + 0.5) * dy;
            quad_truth += target.eval_point_full(mu, eta).exp() * dx * dy;
        }
    }

    assert!(
        res.z_lo <= quad_truth * 1.005,
        "z_lo={} truth={quad_truth}",
        res.z_lo
    );
    assert!(
        res.z_hi >= quad_truth * 0.995,
        "z_hi={} truth={quad_truth}",
        res.z_hi
    );
    assert!(
        res.tv_cert.tv_bound < 0.15,
        "tv_bound={}",
        res.tv_cert.tv_bound
    );

    let rad99 = res.stratified.hoeffding_radius(0.01);
    assert!(
        (res.stratified.z_hat - quad_truth).abs() <= rad99 + 1e-6 * quad_truth,
        "z_hat={} truth={quad_truth} rad99={rad99}",
        res.stratified.z_hat
    );
    // Exact Pythagorean split: every weight lies in [a_k, b_k], so the kept `within` leg
    // obeys Popoviciu against the a-priori bound, and the gain is a proper fraction.
    let zs = &res.stratified;
    let vs = zs.variance_split;
    assert!(vs.within.is_finite() && vs.between.is_finite(), "{vs:?}");
    assert!(
        zs.empirical_sd() <= zs.sd_upper_bound * (1.0 + 1e-9),
        "empirical sd {} > bound {}",
        zs.empirical_sd(),
        zs.sd_upper_bound
    );
    assert!((0.0..=1.0).contains(&vs.stratification_reduction()));
    assert!(verify_core_proof(&res.proof, &target).is_ok());
}

// ============================================================================
// 3. Zero-Magic-Number Cost Admission Negative Control (12D Rough vs Smooth)
// ============================================================================

#[derive(Debug)]
struct HighDimCore {
    dim: usize,
    roughness: f64,
}

impl ResidualEnclosureTarget for HighDimCore {
    fn target_digest(&self) -> [u8; 32] {
        [12; 32]
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        ReferenceMeasureKind::StandardNormal
    }
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
        let s: f64 = z.iter().map(|&x| (self.roughness * x).sin()).sum();
        Some(2.0 * s)
    }
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        if self.roughness == 0.0 {
            return Some(ResidualEnclosure::Constant(Interval::point(0.0)));
        }
        let mut rem_half = 0.0_f64;
        for j in 0..self.dim {
            let w = cell_hi[j] - cell_lo[j];
            rem_half += 2.0 * (self.roughness * w * 0.5).min(1.0);
        }
        Some(ResidualEnclosure::Constant(Interval {
            lo: -rem_half,
            hi: rem_half,
        }))
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        Some(1e-6)
    }
}

#[test]
fn certified_core_admission_refuses_rough_12d_admits_smooth_12d() {
    let lo = vec![-4.0; 12];
    let hi = vec![4.0; 12];
    let cfg = CertifiedCoreConfig {
        target_eps: 1e-3,
        cost_budget: 1e5,
        enclosure_order: 2,
        n_strat_samples: 256,
        ..Default::default()
    };

    let rough = HighDimCore {
        dim: 12,
        roughness: 5.0,
    };
    let out_rough = run_certified_core(&rough, &lo, &hi, &cfg);
    assert!(matches!(
        out_rough,
        CertifiedCoreOutcome::Refused {
            reason: RefusalReason::BudgetExceeded { .. },
            ..
        }
    ));

    let smooth = HighDimCore {
        dim: 12,
        roughness: 0.0,
    };
    let out_smooth = run_certified_core(&smooth, &lo, &hi, &cfg);
    assert!(matches!(out_smooth, CertifiedCoreOutcome::Certified(_)));

    // Blockwise mode on two smooth 2D blocks
    let b1 = HighDimCore {
        dim: 2,
        roughness: 0.0,
    };
    let b2 = HighDimCore {
        dim: 2,
        roughness: 0.0,
    };
    let blk_res = run_certified_core_blockwise(
        &[
            (&b1, &[-4.0, -4.0], &[4.0, 4.0]),
            (&b2, &[-4.0, -4.0], &[4.0, 4.0]),
        ],
        &cfg,
    )
    .expect("blockwise should succeed");
    assert!((blk_res.total_log_z_lo - 0.0).abs() < 1e-3);
}

// ============================================================================
// 4. Rhee–Glynn Unbiasedness & Resumability Test
// ============================================================================

#[test]
fn rhee_glynn_ratio_unbiased_and_resumable() {
    // True ratio: mu = 2.5, with deterministic bracket sequence converging at rate 2^{-2 ell}
    let true_mu = 2.5_f64;
    let eval_level = |ell: usize| -> (f64, f64, f64, f64) {
        let err = 0.25_f64.powi(i32::try_from(ell).unwrap_or(i32::MAX)); // 2^{-2 ell} (s = 2)
        let num_mid = 5.0 + 0.8 * err;
        let den_mid = 2.0 - 0.2 * err;
        (num_mid - err, num_mid + err, den_mid - err, den_mid + err)
    };

    // Split run: 2000 + 2000 replicates must match single 4000-replicate run bit-for-bit!
    let mut state_split = RheeGlynnState::new(123, 1.5, 20);
    rhee_glynn_ratio(&mut state_split, 2000, eval_level);
    rhee_glynn_ratio(&mut state_split, 2000, eval_level);

    let mut state_full = RheeGlynnState::new(123, 1.5, 20);
    rhee_glynn_ratio(&mut state_full, 4000, eval_level);

    assert_eq!(state_split.replicates_done, state_full.replicates_done);
    assert_eq!(state_split.sum_est.to_bits(), state_full.sum_est.to_bits());

    let se = state_full.standard_error();
    assert!(
        (state_full.mean() - true_mu).abs() < 4.0 * se,
        "mean={} true={true_mu} se={se}",
        state_full.mean()
    );
}

// ============================================================================
// 5. AutoHorizon-SPDMP: 2x2 Ising-Mask Exact Enumeration Test
// ============================================================================

#[test]
fn spdmp_ising_2x2_exact_enumeration() {
    // 2x2 lattice (d = 4), diagonal Gaussian slab N(0, 1) (slab_prec = 1.0, slab_coupling = 0.0)
    // With sticky parameter kappa_i(gamma_{-i}) = kappa_0 * exp(h + J * sum_{j in N(i)} gamma_j).
    // Marginal slab integral int exp(-0.5 x^2) dx = sqrt(2 * pi).
    // Relative weight of gamma_i = 1 vs gamma_i = 0 is kappa_0 * exp(h) * sqrt(2 * pi),
    // and pairwise coupling exp(J * gamma_i * gamma_j) on edges!
    let rows = 2;
    let cols = 2;
    let kappa_0 = 0.5;
    let ising_h = -0.3;
    let ising_j = 0.6;
    let oracle = ImplicitIsingLatticeOracle::new(rows, cols, 1.0, 0.0, kappa_0, ising_h, ising_j);

    // Exact 2^4 = 16 enumeration
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let base_w = kappa_0 * ising_h.exp() * sqrt_2pi;
    let edges = [(0, 1), (0, 2), (1, 3), (2, 3)];
    let mut z = 0.0;
    let mut exact_marg = [0.0; 4];
    let mut exact_pair_01 = 0.0;
    for mask in 0..16_usize {
        let g = [
            (mask & 1) != 0,
            (mask & 2) != 0,
            (mask & 4) != 0,
            (mask & 8) != 0,
        ];
        let mut w = 1.0;
        for &gi in &g {
            if gi {
                w *= base_w;
            }
        }
        for &(u, v) in &edges {
            if g[u] && g[v] {
                w *= ising_j.exp();
            }
        }
        z += w;
        for i in 0..4 {
            if g[i] {
                exact_marg[i] += w;
            }
        }
        if g[0] && g[1] {
            exact_pair_01 += w;
        }
    }
    for m in &mut exact_marg {
        *m /= z;
    }
    exact_pair_01 /= z;
    let _ = exact_pair_01;

    let cfg = SpdmpConfig {
        total_time: 20_000.0,
        burnin_time: 500.0,
        seed: 77,
        ..Default::default()
    };
    let res = run_sequential_sticky_zigzag(&oracle, &cfg);
    assert_eq!(res.n_thinning_violations, 0);
    for i in 0..4 {
        assert!(
            (res.inclusion_probs[i] - exact_marg[i]).abs() < 0.025,
            "coord {i}: sim={} exact={}",
            res.inclusion_probs[i],
            exact_marg[i]
        );
        assert!(
            (res.posterior_second_moments[i] - exact_marg[i]).abs() < 0.06,
            "coord {i} m2: sim={} exact={}",
            res.posterior_second_moments[i],
            exact_marg[i]
        );
    }
}

// ============================================================================
// 6. 1D Ray Taylor-Model Certified Thinning (Zero Violations)
// ============================================================================

#[derive(Debug)]
struct QuarticRayTarget {
    dim: usize,
    kappa: f64,
}

impl RayIntervalTarget for QuarticRayTarget {
    fn dim(&self) -> usize {
        self.dim
    }
    fn for_each_neighbor(&self, _coord: usize, _f: &mut dyn FnMut(usize)) {}
    fn partial_deriv_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
        let x = state.pos(coord);
        x + 0.5 * x * x * x
    }
    fn ray_partial_deriv_interval(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        s_iv: Interval,
    ) -> Option<Interval> {
        let x0 = Interval::point(state.pos(coord));
        let v0 = Interval::point(state.vel(coord));
        let x_iv = x0.add(v0.mul(s_iv));
        Some(x_iv.add(Interval::point(0.5).mul(x_iv.sq().mul(x_iv))))
    }
    fn sticky_rate_lazy(&self, _coord: usize, _state: &LazyCoordView<'_>) -> f64 {
        self.kappa
    }
}

#[test]
fn spdmp_1d_ray_taylor_zero_violations() {
    let oracle = RayTaylorOracle::new(QuarticRayTarget { dim: 6, kappa: 0.4 });
    let cfg = SpdmpConfig {
        total_time: 500.0,
        burnin_time: 50.0,
        seed: 9,
        ..Default::default()
    };
    let res = run_sequential_sticky_zigzag(&oracle, &cfg);
    assert_eq!(res.n_thinning_violations, 0);
    assert!(res.n_reflections > 50);
}

// ============================================================================
// 7. Exact Analytic Log-Barrier Sparse Cholesky Test
// ============================================================================

#[test]
fn spdmp_sparse_cholesky_analytic_log_barrier() {
    let p = 3;
    let n_obs = 20;
    let scatter = vec![
        20.0, 0.0, 0.0, //
        0.0, 20.0, 0.0, //
        0.0, 0.0, 20.0, //
    ];
    let oracle = SparseCholeskyBarrierOracle::new(p, n_obs, scatter, 2.0, 0.5);
    let cfg = SpdmpConfig {
        total_time: 1000.0,
        burnin_time: 100.0,
        seed: 31,
        ..Default::default()
    };
    let res = run_sequential_sticky_zigzag(&oracle, &cfg);
    assert_eq!(res.n_thinning_violations, 0);
    for (idx, &(row, col)) in oracle.coords.iter().enumerate() {
        if row == col {
            assert!(res.final_x[idx] > 0.0, "diagonal Cholesky crossed 0!");
            assert!((res.inclusion_probs[idx] - 1.0).abs() < 1e-9);
            assert!(
                (res.posterior_means[idx] - 1.0).abs() < 0.15,
                "diag mean={}",
                res.posterior_means[idx]
            );
        }
    }
}

// ============================================================================
// 8. Bit-Identical Event Sequence: Sequential vs Windowed Parallel (16x16 & 64x64)
// ============================================================================

#[test]
fn spdmp_windowed_parallel_bit_identical_to_sequential() {
    for &(rows, cols, total_time) in &[(16_usize, 16_usize, 8.0), (64, 64, 1.5)] {
        let oracle = ImplicitIsingLatticeOracle::new(rows, cols, 1.0, 0.2, 0.5, 0.0, 0.3);
        let cfg = SpdmpConfig {
            total_time,
            burnin_time: 0.2,
            seed: 2026,
            record_trace: true,
            initial_window_delta: 0.15,
            ..Default::default()
        };
        let seq = run_sequential_sticky_zigzag(&oracle, &cfg);
        let par = run_windowed_parallel_sticky_zigzag(&oracle, &cfg);

        assert_eq!(
            seq.n_events, par.n_events,
            "n_events mismatch on {rows}x{cols}"
        );
        assert_eq!(seq.n_reflections, par.n_reflections);
        assert_eq!(seq.n_sticks, par.n_sticks);
        assert_eq!(seq.n_unsticks, par.n_unsticks);
        assert_eq!(seq.event_trace.len(), par.event_trace.len());
        for (k, (&a, &b)) in seq
            .event_trace
            .iter()
            .zip(par.event_trace.iter())
            .enumerate()
        {
            assert_eq!(a.1, b.1, "coord mismatch at event {k}");
            assert_eq!(a.2, b.2, "kind mismatch at event {k}");
            assert_eq!(a.0.to_bits(), b.0.to_bits(), "time mismatch at event {k}");
        }
        for i in 0..(rows * cols) {
            assert_eq!(seq.final_x[i].to_bits(), par.final_x[i].to_bits());
            assert_eq!(
                seq.inclusion_probs[i].to_bits(),
                par.inclusion_probs[i].to_bits()
            );
        }
    }
}

// ============================================================================
// 9. d = 10^6 Implicit-Neighbor Scaling & Memory (< 64 MB) Smoke Test
// ============================================================================

#[test]
fn spdmp_million_dim_implicit_lattice_under_64mb() {
    let rss_bytes = || -> usize {
        std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
            .map_or(0, |pages| pages * 4096)
    };
    let rss_before = rss_bytes();
    let oracle = ImplicitIsingLatticeOracle::new(1000, 1000, 1.0, 0.1, 0.5, 0.0, 0.2);
    let cfg = SpdmpConfig {
        total_time: 1.0,
        burnin_time: 0.0,
        max_events: 5_000,
        seed: 55,
        track_moments: false,
        record_trace: false,
        ..Default::default()
    };
    let res = run_sequential_sticky_zigzag(&oracle, &cfg);
    let rss_after = rss_bytes();
    let rss_delta_mb = (rss_after.saturating_sub(rss_before)) as f64 / (1024.0 * 1024.0);
    println!("d=10^6 RSS delta: {rss_delta_mb:.2} MB");
    assert!(
        rss_delta_mb < 64.0,
        "RSS delta {rss_delta_mb:.2} MB >= 64 MB"
    );
    assert_eq!(res.final_x.len(), 1_000_000);
    assert_eq!(res.n_events, 5_000);
    assert_eq!(res.n_thinning_violations, 0);
}

// ============================================================================
// 10. Global-Clock Sticky BPS on Coupled Dense Gaussian Spike-and-Slab
// ============================================================================

struct DenseGaussianBps {
    prec: Vec<f64>,
    dim: usize,
    kappa: f64,
}

impl StickyBpsTarget for DenseGaussianBps {
    fn dim(&self) -> usize {
        self.dim
    }
    fn grad_u(&self, x: &[f64], grad_out: &mut [f64]) {
        for i in 0..self.dim {
            let mut s = 0.0;
            for j in 0..self.dim {
                s += self.prec[i * self.dim + j] * x[j];
            }
            grad_out[i] = s;
        }
    }
    fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
        let mut a = 0.0;
        let mut b = 0.0;
        for i in 0..self.dim {
            if v[i] == 0.0 {
                continue;
            }
            let mut px = 0.0;
            let mut pv = 0.0;
            for j in 0..self.dim {
                let p_ij = self.prec[i * self.dim + j];
                px += p_ij * x[j];
                pv += p_ij * v[j];
            }
            a += v[i] * px;
            b += v[i] * pv;
        }
        (LinearRateBound::new(a, b), f64::INFINITY)
    }
    fn sticky_rate(&self, _coord: usize, _x: &[f64]) -> f64 {
        self.kappa
    }
}

#[test]
fn sticky_bps_coupled_gaussian_spike_and_slab() {
    // 2D isotropic Gaussian N(0, I) with sticky kappa = 0.5 -> p_inc = (0.5 * sqrt(2*pi)) / (1 + 0.5 * sqrt(2*pi))
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let w = 0.5 * sqrt_2pi;
    let exact_p = w / (1.0 + w);
    let target = DenseGaussianBps {
        prec: vec![1.0, 0.0, 0.0, 1.0],
        dim: 2,
        kappa: 0.5,
    };
    let cfg = StickyBpsConfig {
        total_time: 10_000.0,
        burnin_time: 500.0,
        refresh_rate: 1.0,
        seed: 99,
        ..Default::default()
    };
    let res = run_sticky_bps(&target, &cfg);
    for i in 0..2 {
        assert!(
            (res.inclusion_probs[i] - exact_p).abs() < 0.04,
            "bps coord {i}: sim={} exact={exact_p}",
            res.inclusion_probs[i]
        );
        assert!(
            (res.posterior_second_moments[i] - exact_p).abs() < 0.08,
            "bps coord {i} m2: sim={} exact={exact_p}",
            res.posterior_second_moments[i]
        );
    }
}

// ============================================================================
// 11. Formalization Upgrades: F-5, F-6, F-7, F-8, F-3, & Per-Coord Sparse Ising
// ============================================================================

#[test]
fn test_f6_f7_f8_half_ln_2pi_and_realized_work_ratio() {
    use numenomics_cert_pdmp::cert_core::assess_cost_admission;
    use numenomics_cert_pdmp::enclosure::HALF_LN_2PI_IV;
    use numenomics_core::special::HALF_LN_2PI;

    // F-6: unified nearest-f64 constant matching numenomics-ir (0x3fed67f1c864beb5)
    assert_eq!(HALF_LN_2PI.to_bits(), 0x3fed_67f1_c864_beb5_u64);
    assert_eq!(HALF_LN_2PI_IV.lo.next_up(), HALF_LN_2PI_IV.hi);
    assert_eq!(HALF_LN_2PI_IV.hi, HALF_LN_2PI);

    // F-8: Clamped h* == root_r reports realized_work_ratio >= optimal_work_ratio
    let root_enc = ResidualEnclosure::QuadraticTaylor {
        center: vec![0.0, 0.0],
        const_term: 0.0,
        linear: vec![0.0, 0.0],
        quad_diag: vec![0.0, 0.0],
        remainder: Interval {
            lo: -1e-6,
            hi: 1e-6,
        },
    };
    let cfg_clamped = CertifiedCoreConfig {
        target_eps: 0.5, // very loose => raw h* >> root_r => clamped!
        cell_cost: 100.0,
        eval_cost: 1.0,
        enclosure_order: 2,
        ..Default::default()
    };
    let adm_clamped = assess_cost_admission(&[-1.0, -1.0], &[1.0, 1.0], &root_enc, &cfg_clamped);
    assert!((adm_clamped.optimal_h - adm_clamped.root_scale_r).abs() < 1e-12);
    assert!(
        adm_clamped.realized_work_ratio > adm_clamped.optimal_work_ratio,
        "clamped h* = R should have realized_work_ratio ({}) > optimal_work_ratio ({})",
        adm_clamped.realized_work_ratio,
        adm_clamped.optimal_work_ratio
    );

    // Interior h* < root_r matches 2p / d_c
    let cfg_interior = CertifiedCoreConfig {
        target_eps: 1e-9, // tight => interior minimum
        cell_cost: 10.0,
        eval_cost: 1.0,
        enclosure_order: 2,
        ..Default::default()
    };
    let adm_int = assess_cost_admission(&[-1.0, -1.0], &[1.0, 1.0], &root_enc, &cfg_interior);
    assert!(adm_int.optimal_h < adm_int.root_scale_r);
    assert!(
        (adm_int.realized_work_ratio - adm_int.optimal_work_ratio).abs() < 1e-9,
        "interior realized_work_ratio ({}) should match 2p/d_c ({})",
        adm_int.realized_work_ratio,
        adm_int.optimal_work_ratio
    );
}

#[derive(Debug)]
struct FailingPointTarget;

impl ResidualEnclosureTarget for FailingPointTarget {
    fn target_digest(&self) -> [u8; 32] {
        [0xFE; 32]
    }
    fn dim(&self) -> usize {
        1
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        ReferenceMeasureKind::StandardNormal
    }
    fn eval_log_residual(&self, _z: &[f64]) -> Option<f64> {
        None // Simulate target evaluation failure inside certified box!
    }
    fn residual_enclosure(&self, _cell_lo: &[f64], _cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        Some(ResidualEnclosure::Constant(Interval { lo: -0.1, hi: 0.1 }))
    }
    fn exterior_tail_upper_bound(&self, _domain_lo: &[f64], _domain_hi: &[f64]) -> Option<f64> {
        Some(1e-4)
    }
}

#[test]
fn test_f5_non_silent_failed_point_eval_refuses() {
    let cfg = CertifiedCoreConfig {
        max_cells: 8,
        n_strat_samples: 32,
        claim_scope: ClaimScope::BoxConditional,
        ..Default::default()
    };
    let outcome = run_certified_core(&FailingPointTarget, &[-2.0], &[2.0], &cfg);
    match outcome {
        CertifiedCoreOutcome::Refused {
            reason: RefusalReason::InvalidTarget { .. },
            ..
        } => {}
        other => panic!("F-5 expected Refused(InvalidTarget), got {other:?}"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_f3_theorem_a_multi_method_and_full_space_t1_restoration() {
    use numenomics_cert_pdmp::cert_core::{
        CellMethod, ExactRestorerSpec, TheoremAConfig, certify_with_exact_restoration,
        run_theorem_a_stratified, verify_core_proof,
    };

    // Use the exact quadratic target (residual = -0.25 * z^2) + non-quadratic smooth target
    #[derive(Debug)]
    struct Smooth1dTarget;
    impl ResidualEnclosureTarget for Smooth1dTarget {
        fn target_digest(&self) -> [u8; 32] {
            [0xA3; 32]
        }
        fn dim(&self) -> usize {
            1
        }
        fn reference_measure(&self) -> ReferenceMeasureKind {
            ReferenceMeasureKind::StandardNormal
        }
        fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
            Some(0.3 * z[0].sin())
        }
        fn residual_enclosure(
            &self,
            cell_lo: &[f64],
            cell_hi: &[f64],
        ) -> Option<ResidualEnclosure> {
            let mid = f64::midpoint(cell_lo[0], cell_hi[0]);
            let h = 0.5 * (cell_hi[0] - cell_lo[0]);
            let c0 = 0.3 * mid.sin();
            let c1 = 0.3 * mid.cos();
            let c2 = -0.3 * mid.sin();
            let rem_bound = 0.3 * h.powi(3) / 6.0;
            Some(ResidualEnclosure::QuadraticTaylor {
                center: vec![mid],
                const_term: c0,
                linear: vec![c1],
                quad_diag: vec![c2],
                remainder: Interval {
                    lo: -rem_bound,
                    hi: rem_bound,
                },
            })
        }
        fn exterior_tail_upper_bound(&self, domain_lo: &[f64], domain_hi: &[f64]) -> Option<f64> {
            let r = domain_lo[0].abs().min(domain_hi[0].abs());
            Some((0.3_f64).exp() * (-0.5 * r * r).exp())
        }
    }

    let cfg = CertifiedCoreConfig {
        max_cells: 16,
        target_relative_gap: 1e-4,
        n_strat_samples: 256,
        claim_scope: ClaimScope::FullSpace,
        seed: 77,
        ..Default::default()
    };
    let CertifiedCoreOutcome::Certified(ok) =
        run_certified_core(&Smooth1dTarget, &[-5.0], &[5.0], &cfg)
    else {
        panic!("Smooth1dTarget should certify");
    };
    let verified = verify_core_proof(&ok.proof, &Smooth1dTarget).expect("verify proof");
    assert!(verified.verified_tv_bound <= ok.tv_cert.tv_bound + 1e-12);

    // Theorem A stochastic (antithetic quadratic IS)
    let ta_cfg = TheoremAConfig {
        eval_cost: 1.0,
        total_eval_budget: 256,
        allow_deterministic_quadrature: false,
        seed: 78,
    };
    let ta_est = run_theorem_a_stratified(&Smooth1dTarget, &ok.proof.cells, &ta_cfg)
        .expect("theorem A stochastic");
    assert!(
        ta_est
            .cell_plans
            .iter()
            .any(|p| p.method == CellMethod::AntitheticQuadraticIS),
        "expected AntitheticQuadraticIS on tilted quadratic cells"
    );
    assert!(
        ta_est.z_hat >= ok.z_lo - 1e-3 && ta_est.z_hat <= ok.z_hi + 1e-3,
        "Theorem A z_hat={} outside [{}, {}]",
        ta_est.z_hat,
        ok.z_lo,
        ok.z_hi
    );

    // Theorem A with deterministic Gauss-Legendre enabled
    let ta_gl_cfg = TheoremAConfig {
        allow_deterministic_quadrature: true,
        ..ta_cfg
    };
    let ta_gl = run_theorem_a_stratified(&Smooth1dTarget, &ok.proof.cells, &ta_gl_cfg)
        .expect("theorem A GL");
    assert!(
        ta_gl
            .cell_plans
            .iter()
            .any(|p| matches!(p.method, CellMethod::DeterministicGaussLegendre { .. })),
        "expected DeterministicGaussLegendre on low-d smooth cells"
    );
    assert!(ta_gl.z_hat >= ok.z_lo - 1e-3 && ta_gl.z_hat <= ok.z_hi + 1e-3);

    // Full-space T1 restoration (Lean `CertTv.tv_restoration`)
    let full_cert = certify_with_exact_restoration(
        &ok,
        vec![
            ExactRestorerSpec {
                name: "wiener_drift_collapse".to_owned(),
                restored_dim: 4,
            },
            ExactRestorerSpec {
                name: "gaussian_schur_block".to_owned(),
                restored_dim: 12,
            },
        ],
    );
    assert_eq!(full_cert.core_dim, 1);
    assert_eq!(full_cert.restored_dim, 16);
    assert_eq!(full_cert.full_dim, 17);
    assert_eq!(full_cert.tv_cert.tv_bound, ok.tv_cert.tv_bound);
}

#[test]
fn test_sparse_graph_ising_per_coord_vel_scale_invariance() {
    use numenomics_cert_pdmp::spdmp::{SparseGraphIsingOracle, SpdmpOracle};

    // 3-node star graph: node 0 connected to nodes 1 and 2 (degrees: [2, 1, 1]).
    // Slab precision tau = 1.0, slab_coupling = 0.0 (exact product slab, Ising mask coupled!).
    // Lean `ising_face_flux_balance_engine` proves stationary face weight
    //   w(S) = kappa_0^{|S|} * exp(h*|S| + J*edges(S))
    // is invariant to arbitrary per-coordinate velocity scales s_i > 0!
    let adj = vec![vec![1, 2], vec![0], vec![0]];
    let kappa_0 = 0.8;
    let ising_h = 0.2;
    let ising_j = 0.5;

    // Exact Ising inclusion probabilities by enumerating all 2^3 = 8 masks:
    // Note: slab density at 0 is phi(0) = 1/sqrt(2*pi); weight per active coord is
    // kappa_0 * exp(h) * sqrt(2*pi) (since release rate is s_i * kappa_i and hitting flux
    // of N(0,1) is 2 * (1/2) * s_i * phi(0) = s_i / sqrt(2*pi)).
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let mut z_mask = 0.0;
    let mut exact_p = [0.0_f64; 3];
    for mask in 0_u8..8 {
        let g = [
            usize::from((mask & 1) != 0),
            usize::from((mask & 2) != 0),
            usize::from((mask & 4) != 0),
        ];
        let n_active = (g[0] + g[1] + g[2]) as f64;
        let edges = (g[0] * g[1] + g[0] * g[2]) as f64;
        let w = (kappa_0 * sqrt_2pi).powf(n_active) * (ising_h * n_active + ising_j * edges).exp();
        z_mask += w;
        for i in 0..3 {
            if g[i] == 1 {
                exact_p[i] += w;
            }
        }
    }
    for p in &mut exact_p {
        *p /= z_mask;
    }

    // Heterogeneous per-coordinate velocity scales [0.5, 1.7, 2.3] (non-uniform!).
    let oracle = SparseGraphIsingOracle::new(adj, 1.0, 0.0, kappa_0, ising_h, ising_j)
        .with_vel_scales(vec![0.5, 1.7, 2.3]);
    let cfg = SpdmpConfig {
        total_time: 12_000.0,
        burnin_time: 500.0,
        max_events: 2_000_000,
        seed: 2026,
        track_moments: true,
        record_trace: false,
        ..Default::default()
    };
    let res = run_sequential_sticky_zigzag(&oracle, &cfg);
    assert_eq!(res.n_thinning_violations, 0);
    for i in 0..3 {
        assert!(
            (res.inclusion_probs[i] - exact_p[i]).abs() < 0.035,
            "SparseGraphIsingOracle coord {i}: sim={} exact={}",
            res.inclusion_probs[i],
            exact_p[i]
        );
    }

    // Also verify curvature preconditioning helper on ImplicitIsingLatticeOracle
    let lat = ImplicitIsingLatticeOracle::new(3, 3, 1.0, 0.5, 0.5, 0.0, 0.2)
        .with_curvature_preconditioning();
    // Corner (deg 2): 1/sqrt(1 + 1) = 1/sqrt(2); Center (deg 4): 1/sqrt(1 + 2) = 1/sqrt(3)
    assert!((lat.velocity_scale(0) - 1.0 / 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((lat.velocity_scale(4) - 1.0 / 3.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn test_s6_verify_core_proof_rejects_tiny_hole() {
    use numenomics_cert_pdmp::cert_core::CoreVerifyError;

    #[derive(Debug)]
    struct UnitLebesgueTarget;

    impl ResidualEnclosureTarget for UnitLebesgueTarget {
        fn target_digest(&self) -> [u8; 32] {
            [0x66; 32]
        }
        fn dim(&self) -> usize {
            1
        }
        fn reference_measure(&self) -> ReferenceMeasureKind {
            ReferenceMeasureKind::Lebesgue
        }
        fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
            Some(-0.25 * z[0] * z[0])
        }
        fn residual_enclosure(
            &self,
            cell_lo: &[f64],
            cell_hi: &[f64],
        ) -> Option<ResidualEnclosure> {
            let a = -0.25 * cell_lo[0] * cell_lo[0];
            let b = -0.25 * cell_hi[0] * cell_hi[0];
            Some(ResidualEnclosure::Constant(Interval {
                lo: a.min(b),
                hi: a.max(b),
            }))
        }
        fn exterior_tail_upper_bound(&self, _: &[f64], _: &[f64]) -> Option<f64> {
            None
        }
    }

    let cfg = CertifiedCoreConfig {
        max_cells: 4,
        target_relative_gap: 1e-6,
        n_strat_samples: 32,
        claim_scope: ClaimScope::BoxConditional,
        seed: 600,
        ..Default::default()
    };
    let CertifiedCoreOutcome::Certified(ok) =
        run_certified_core(&UnitLebesgueTarget, &[0.0], &[1.0], &cfg)
    else {
        panic!("UnitLebesgueTarget should certify");
    };
    assert!(verify_core_proof(&ok.proof, &UnitLebesgueTarget).is_ok());

    // Carve an uncovered 5e-10 hole in cell 0 (formerly accepted by 1e-9 volume tolerance).
    let mut forged = ok.proof.clone();
    forged.cells[0].upper[0] -= 5e-10;
    let err = verify_core_proof(&forged, &UnitLebesgueTarget)
        .expect_err("5e-10 uncovered hole MUST be rejected");
    assert_eq!(err, CoreVerifyError::UncoveredDomain);
}

#[test]
fn test_s7_lebesgue_tiny_quadratic_enclosure_soundness() {
    use numenomics_cert_pdmp::enclosure::compute_cell_mass_bounds;

    // S7: On [-1e8, 1e8] with quad_diag = 1e-14, 0.5 * beta * x^2 reaches 50.0,
    // so the true integral exceeds the flat volume 2e8 by > 10^10x!
    let enc = ResidualEnclosure::QuadraticTaylor {
        center: vec![0.0],
        const_term: 0.0,
        linear: vec![0.0],
        quad_diag: vec![1e-14],
        remainder: Interval::point(0.0),
    };
    let (mass_lo, mass_hi, _log_prop) =
        compute_cell_mass_bounds(ReferenceMeasureKind::Lebesgue, &[-1e8], &[1e8], &enc)
            .expect("compute_cell_mass_bounds");

    // True integral > integral over [9e7, 1e8] of exp(0.5 * 1e-14 * (9e7)^2) = 1e7 * exp(40.5)
    let lower_witness = 1e7 * (40.5_f64).exp();
    assert!(
        mass_hi >= lower_witness,
        "S7 soundness violation: mass_hi={mass_hi:e} < lower_witness={lower_witness:e}"
    );
    assert!(mass_lo <= mass_hi);
    // Flat volume 2e8 must be strictly bounded below mass_hi by > 100,000x
    assert!(mass_hi > 2e8 * 1e5);
}

#[test]
fn test_s8_robert_1995_tail_truncated_normal_exactness() {
    use numenomics_cert_pdmp::enclosure::sample_truncated_normal_1d_rng;
    use numenomics_core::rng::{PhaseDomain, Substream};

    // Exact E[Z | Z in [a, b]] for Z ~ N(0, 1) is (phi(a) - phi(b)) / (Phi(b) - Phi(a)).
    // On [6, 12], the old exponential-tilt approximation had E[Z] ~ 6 + 1/6 = 6.1667,
    // whereas the true truncated normal has E[Z] ~ 6.16216 and Var[Z] ~ 0.02556.
    // Even more sharply, test IS unbiasedness on [6, 12] and [20, 30] where we know
    // exact moments by numerical quadrature / asymptotic Mills ratio.
    for &(lo_tail, hi_tail) in &[(6.0_f64, 12.0_f64), (20.0_f64, 30.0_f64)] {
        let mut rng = Substream::new(8080, PhaseDomain::Production, 0, 0);
        let n_draws = 40_000_usize;
        let mut sum_z = 0.0;
        let mut sum_z2 = 0.0;
        for _ in 0..n_draws {
            let draw = sample_truncated_normal_1d_rng(0.0, 1.0, lo_tail, hi_tail, &mut rng);
            assert!(
                (lo_tail..=hi_tail).contains(&draw),
                "draw {draw} outside [{lo_tail}, {hi_tail}]"
            );
            sum_z += draw;
            sum_z2 += draw * draw;
        }
        let emp_mean = sum_z / (n_draws as f64);
        let emp_var = sum_z2 / (n_draws as f64) - emp_mean * emp_mean;

        // Compute exact E[Z] and E[Z^2] on [lo_tail, hi_tail] by 2000-point midpoint rule in shifted coords:
        // f(z) propto exp(-0.5 * (z^2 - a^2)) = exp(-0.5*(z-a)*(z+a)).
        let n_grid = 2000_usize;
        let step = (hi_tail - lo_tail) / (n_grid as f64);
        let mut z0 = 0.0;
        let mut z1 = 0.0;
        let mut z2 = 0.0;
        for idx in 0..n_grid {
            let pt = lo_tail + (idx as f64 + 0.5) * step;
            let wt = (-0.5 * (pt - lo_tail) * (pt + lo_tail)).exp() * step;
            z0 += wt;
            z1 += wt * pt;
            z2 += wt * pt * pt;
        }
        let exact_mean = z1 / z0;
        let exact_var = z2 / z0 - exact_mean * exact_mean;
        let se_mean = (exact_var / (n_draws as f64)).sqrt();

        assert!(
            (emp_mean - exact_mean).abs() < 4.5 * se_mean,
            "S8 tail [{lo_tail}, {hi_tail}]: emp_mean={emp_mean:.6}, exact_mean={exact_mean:.6}, se={se_mean:.6}"
        );
        assert!(
            (emp_var - exact_var).abs() < 0.08 * exact_var,
            "S8 tail [{lo_tail}, {hi_tail}]: emp_var={emp_var:.6}, exact_var={exact_var:.6}"
        );
    }
}

#[test]
fn test_s9_theorem_a_hoeffding_soundness_centered_gaussian() {
    use numenomics_cert_pdmp::cert_core::{CellMethod, TheoremAConfig, run_theorem_a_stratified};

    // Centered Gaussian under Lebesgue with tiny nonzero remainder on [-2, 2]:
    // r(z) = -0.5 * z^2 has linear = 0, quad_diag = -1.0, and tiny remainder [-1e-6, 1e-6].
    // S9: ConstantIS MUST NOT be selected with the quadratic gap, and Hoeffding SD must
    // soundly bound the actual sampled importance weights!
    #[derive(Debug)]
    struct CenteredGaussTightRem;

    impl ResidualEnclosureTarget for CenteredGaussTightRem {
        fn target_digest(&self) -> [u8; 32] {
            [0x99; 32]
        }
        fn dim(&self) -> usize {
            1
        }
        fn reference_measure(&self) -> ReferenceMeasureKind {
            ReferenceMeasureKind::Lebesgue
        }
        fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
            Some(-0.5 * z[0] * z[0] + 1e-7 * z[0].sin())
        }
        fn residual_enclosure(
            &self,
            cell_lo: &[f64],
            cell_hi: &[f64],
        ) -> Option<ResidualEnclosure> {
            let c = f64::midpoint(cell_lo[0], cell_hi[0]);
            Some(ResidualEnclosure::QuadraticTaylor {
                center: vec![c],
                const_term: -0.5 * c * c,
                linear: vec![-c],
                quad_diag: vec![-1.0],
                remainder: Interval {
                    lo: -1e-6,
                    hi: 1e-6,
                },
            })
        }
        fn exterior_tail_upper_bound(&self, _: &[f64], _: &[f64]) -> Option<f64> {
            None
        }
    }

    let cfg = CertifiedCoreConfig {
        max_cells: 1,
        target_relative_gap: 1e-12,
        n_strat_samples: 64,
        claim_scope: ClaimScope::BoxConditional,
        seed: 909,
        ..Default::default()
    };
    let CertifiedCoreOutcome::Certified(ok) =
        run_certified_core(&CenteredGaussTightRem, &[-2.0], &[2.0], &cfg)
    else {
        panic!("CenteredGaussTightRem should certify");
    };
    let ta_cfg = TheoremAConfig {
        eval_cost: 1.0,
        total_eval_budget: 64,
        allow_deterministic_quadrature: false,
        seed: 910,
    };
    let ta = run_theorem_a_stratified(&CenteredGaussTightRem, &ok.proof.cells, &ta_cfg)
        .expect("run_theorem_a_stratified");
    assert_ne!(
        ta.cell_plans[0].method,
        CellMethod::ConstantIS,
        "S9: ConstantIS must not be chosen on non-flat quadratic cell"
    );
    assert!(
        ta.z_hat >= ok.z_lo - 1e-9 && ta.z_hat <= ok.z_hi + 1e-9,
        "S9: z_hat={} outside [{}, {}]",
        ta.z_hat,
        ok.z_lo,
        ok.z_hi
    );
}

#[test]
fn test_s10_sticky_bps_exact_flux_balance_1d_spike_and_slab() {
    use numenomics_cert_pdmp::spdmp::{
        LinearRateBound, StickyBpsConfig, StickyBpsTarget, run_sticky_bps,
    };

    // 1D Gaussian spike-and-slab: U(x) = 0.5 * tau * x^2 with tau = 2.0, kappa = 0.6.
    // Exact inclusion prob: P(x != 0) = (kappa * sqrt(2*pi/tau)) / (1 + kappa * sqrt(2*pi/tau)).
    // Exact conditional slab variance: E[x^2 | x != 0] = 1 / tau = 0.5.
    struct OneDSpikeSlab {
        tau: f64,
        kappa: f64,
    }

    impl StickyBpsTarget for OneDSpikeSlab {
        fn dim(&self) -> usize {
            1
        }
        fn grad_u(&self, x: &[f64], grad_out: &mut [f64]) {
            grad_out[0] = self.tau * x[0];
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            (
                LinearRateBound::new(self.tau * x[0] * v[0], self.tau * v[0] * v[0]),
                f64::INFINITY,
            )
        }
        fn sticky_rate(&self, _coord: usize, _x: &[f64]) -> f64 {
            self.kappa
        }
    }

    let tau = 2.0_f64;
    let kappa = 0.6_f64;
    let target = OneDSpikeSlab { tau, kappa };
    let w_slab = kappa * (2.0 * core::f64::consts::PI / tau).sqrt();
    let exact_inc = w_slab / (1.0 + w_slab);
    let exact_slab_var = 1.0 / tau;

    let cfg = StickyBpsConfig {
        total_time: 12_000.0,
        burnin_time: 400.0,
        refresh_rate: 1.0,
        max_events: 2_000_000,
        seed: 1010,
        init_x: Some(vec![0.5]),
    };
    let res = run_sticky_bps(&target, &cfg);
    assert!(!res.budget_exhausted);
    assert!((res.simulated_time - cfg.total_time).abs() < 1e-12);
    let sim_inc = res.inclusion_probs[0];
    let sim_slab_var = res.posterior_second_moments[0] / sim_inc.max(1e-12);
    assert!(
        (sim_inc - exact_inc).abs() < 0.03,
        "S10 Sticky BPS inclusion prob: sim={sim_inc:.4}, exact={exact_inc:.4}"
    );
    assert!(
        (sim_slab_var - exact_slab_var).abs() < 0.06,
        "S10 Sticky BPS conditional slab var: sim={sim_slab_var:.4}, exact={exact_slab_var:.4}"
    );
}

#[test]
fn test_s12_spdmp_budget_exhaustion_no_extrapolation() {
    use numenomics_cert_pdmp::spdmp::{
        LinearRateBound, StickyBpsConfig, StickyBpsTarget, run_sticky_bps,
        run_windowed_parallel_sticky_zigzag,
    };

    struct UnitBps;
    impl StickyBpsTarget for UnitBps {
        fn dim(&self) -> usize {
            1
        }
        fn grad_u(&self, x: &[f64], g: &mut [f64]) {
            g[0] = x[0];
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            (
                LinearRateBound::new(x[0] * v[0], v[0] * v[0]),
                f64::INFINITY,
            )
        }
        fn sticky_rate(&self, _: usize, _: &[f64]) -> f64 {
            0.5
        }
    }

    // 1. Sticky Zig-Zag (both sequential and windowed parallel) with tiny max_events:
    let oracle = ImplicitIsingLatticeOracle::new(2, 2, 1.0, 0.0, 0.5, 0.0, 0.0);
    let cfg = SpdmpConfig {
        total_time: 10_000.0,
        burnin_time: 0.0,
        max_events: 25,
        seed: 1212,
        track_moments: true,
        record_trace: true,
        init_x: Some(vec![0.5, -0.5, 0.3, -0.3]),
        ..Default::default()
    };
    let seq = run_sequential_sticky_zigzag(&oracle, &cfg);
    let par = run_windowed_parallel_sticky_zigzag(&oracle, &cfg);
    assert!(seq.budget_exhausted);
    assert!(par.budget_exhausted);
    assert!(
        seq.simulated_time < 50.0,
        "must stop at last event, not total_time=10000"
    );
    assert_eq!(seq.simulated_time.to_bits(), seq.final_time.to_bits());
    assert_eq!(seq.simulated_time.to_bits(), par.simulated_time.to_bits());
    for &m2 in &seq.posterior_second_moments {
        assert!(
            m2 < 20.0,
            "S12: un-extrapolated second moment must stay bounded, got {m2}"
        );
    }

    // 2. Sticky BPS with tiny max_events:
    let bps_cfg = StickyBpsConfig {
        total_time: 10_000.0,
        burnin_time: 0.0,
        refresh_rate: 1.0,
        max_events: 25,
        seed: 1213,
        init_x: Some(vec![0.5]),
    };
    let bps = run_sticky_bps(&UnitBps, &bps_cfg);
    assert!(bps.budget_exhausted);
    assert!(
        bps.simulated_time < 100.0,
        "S12: Sticky BPS must stop at last event, got simulated_time={}",
        bps.simulated_time
    );
    assert!(
        bps.posterior_second_moments[0] < 50.0,
        "S12: Sticky BPS second moment must not blow up by extrapolation, got {}",
        bps.posterior_second_moments[0]
    );
    assert_eq!(
        bps.n_events, 25,
        "S23: Sticky BPS must report total processed events matching max_events cap"
    );
}

#[test]
fn test_s11_free_coord_at_zero_moves_in_sticky_bps() {
    struct FreeAtZero;
    impl StickyBpsTarget for FreeAtZero {
        fn dim(&self) -> usize {
            1
        }
        fn grad_u(&self, x: &[f64], g: &mut [f64]) {
            g[0] = x[0];
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            (
                LinearRateBound::new(x[0] * v[0], v[0] * v[0]),
                f64::INFINITY,
            )
        }
        fn sticky_rate(&self, _: usize, _: &[f64]) -> f64 {
            0.0
        }
    }

    let out = run_sticky_bps(
        &FreeAtZero,
        &StickyBpsConfig {
            total_time: 200.0,
            burnin_time: 20.0,
            refresh_rate: 1.0,
            max_events: 100_000,
            seed: 1111,
            init_x: Some(vec![0.0]),
        },
    );
    assert!(!out.budget_exhausted);
    assert!(
        out.posterior_second_moments[0] > 0.5 && out.posterior_second_moments[0] < 1.6,
        "S11: non-atom coordinate initialized at 0 must move and sample N(0,1), got E[x^2]={}",
        out.posterior_second_moments[0]
    );
    assert!(
        (out.inclusion_probs[0] - 1.0).abs() < 1e-9,
        "S11: non-atom coordinate must remain active, got inclusion={}",
        out.inclusion_probs[0]
    );
}

#[test]
fn test_s25_robert_sampler_overflow_safe_extreme_bounds() {
    let mut rng = numenomics_core::rng::Substream::new(
        2525,
        numenomics_core::rng::PhaseDomain::Production,
        0,
        0,
    );
    let draw1 = numenomics_cert_pdmp::enclosure::sample_truncated_normal_1d_rng(
        0.0, 1.0, 1e155, 2e155, &mut rng,
    );
    assert!(
        draw1.is_finite() && (1e155..=2e155).contains(&draw1),
        "S25: extreme right tail [1e155, 2e155] must terminate cleanly, got {draw1}"
    );
    let draw2 = numenomics_cert_pdmp::enclosure::sample_truncated_normal_1d_rng(
        0.0, 1.0, -2e155, -1e155, &mut rng,
    );
    assert!(
        draw2.is_finite() && (-2e155..=-1e155).contains(&draw2),
        "S25: extreme left tail [-2e155, -1e155] must terminate cleanly, got {draw2}"
    );
    // Unrepresentable standardized bounds (lo - mu) / sigma = +inf:
    let draw3 = numenomics_cert_pdmp::enclosure::sample_truncated_normal_1d_rng(
        0.0, 1e-300, 1e100, 2e100, &mut rng,
    );
    assert!(
        draw3.is_finite() && (1e100..=2e100).contains(&draw3),
        "S25: overflowing standardized bounds must terminate cleanly, got {draw3}"
    );
    // S25 (R3): mu = -1e308, sigma = 1e308, [1e308, 1.5e308] => true z in [2.0, 2.5].
    let n = 4000;
    let mut sum_scaled = 0.0;
    for _ in 0..n {
        let x = numenomics_cert_pdmp::enclosure::sample_truncated_normal_1d_rng(
            -1e308, 1e308, 1e308, 1.5e308, &mut rng,
        );
        assert!(x.is_finite() && (1e308..=1.5e308).contains(&x));
        sum_scaled += x / 1e308;
    }
    let mean_scaled = sum_scaled / f64::from(n);
    // For Z ~ N(0, 1) | [2, 2.5], E[Z] ~ 2.212 => E[X] / 1e308 ~ 1.212 (not 1.0!).
    assert!(
        (mean_scaled - 1.212).abs() < 0.03,
        "S25 (R3): scaled mean={mean_scaled:.4} expected ~1.212 (overflow bug returned 1.0)"
    );
}

#[test]
fn test_vnext_f3_norm_cdf_diff_interval_subnormal_tail_soundness() {
    use numenomics_cert_pdmp::enclosure::norm_cdf_diff_interval;
    use numenomics_core::special::{HALF_LN_2PI, erfc};

    // 1. Subnormal tail [38.184, 38.50]: a = 38.184 / sqrt(2) = 27.00016574023204 > 27.0.
    //    100-digit exact reference: Phi(38.50) - Phi(38.184) = 2.5952203739820142e-319.
    //    Previously `erfc_positive_large(ax)` hard-returned 0.0 for ax >= 27.0, yielding
    //    `hi = 8.399e-323` (~3,100-3,300x smaller than the true integral!).
    let true_mass = 2.595_220_373_982_014e-319_f64;
    let iv_pos = norm_cdf_diff_interval(38.184, 38.50);
    assert!(
        iv_pos.lo <= true_mass && true_mass <= iv_pos.hi,
        "vNext F-3 unsoundness on [38.184, 38.50]: lo={:e} <= true={:e} <= hi={:e} failed",
        iv_pos.lo,
        true_mass,
        iv_pos.hi
    );
    assert!(
        iv_pos.lo > 2.58e-319 && iv_pos.hi < 2.61e-319,
        "expected tight certified enclosure around 2.595e-319, got [{:e}, {:e}]",
        iv_pos.lo,
        iv_pos.hi
    );
    assert!(
        erfc(38.184 * core::f64::consts::FRAC_1_SQRT_2) > 5.0e-319,
        "erfc(27.00017) must not hard-return 0.0"
    );

    // 2. Symmetry in the negative subnormal tail [-38.50, -38.184].
    let iv_neg = norm_cdf_diff_interval(-38.50, -38.184);
    assert_eq!(iv_neg, iv_pos);

    // 3. Normal-tail argument-amplification point [28.284271247461902, 29.0] (a ~ 20.0):
    //    100-digit exact reference for the IEEE-754 f64 input lo = 28.284271247461902:
    //    Phi(29.0) - Phi(lo) = 2.697932802514085333949179326963347e-176.
    let true_a20 = 2.697_932_802_514_085_4e-176_f64;
    let iv_a20 = norm_cdf_diff_interval(28.284_271_247_461_902, 29.0);
    assert!(
        iv_a20.lo <= true_a20 && true_a20 <= iv_a20.hi,
        "unsound enclosure at a=20: lo={:e} <= true={:e} <= hi={:e} failed",
        iv_a20.lo,
        true_a20,
        iv_a20.hi
    );

    // 4. Deep underflow beyond 2^-1074 ([40.0, 41.0]): true integral ~ 1.1e-348 > 0,
    //    so certified upper bound must stay >= f64::from_bits(1).
    let iv_deep = norm_cdf_diff_interval(40.0, 41.0);
    assert_eq!(iv_deep.lo, 0.0);
    assert!(
        iv_deep.hi >= f64::from_bits(1),
        "deep underflow tail upper bound must be >= f64::from_bits(1), got {:e}",
        iv_deep.hi
    );

    // 5. Verify unified HALF_LN_2PI bit pattern matches numenomics-ir.
    assert_eq!(
        HALF_LN_2PI.to_bits(),
        numenomics_core::special::HALF_LN_2PI.to_bits()
    );
    assert_eq!(HALF_LN_2PI.to_bits(), 0x3fed_67f1_c864_beb5_u64);
}

// ============================================================================
// 12. 10WH Bad-Condition Regression Tests (Windowed-Par, Sticky BPS, Cholesky, Non-Const Kappa)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn test_windowed_parallel_bit_identical_bad_conditions() {
    use numenomics_cert_pdmp::spdmp::SparseGraphIsingOracle;

    let assert_bit_identical =
        |label: &str,
         seq: &numenomics_cert_pdmp::spdmp::SpdmpResult,
         par: &numenomics_cert_pdmp::spdmp::SpdmpResult| {
            assert_eq!(seq.n_events, par.n_events, "{label}: n_events mismatch");
            assert_eq!(
                seq.n_reflections, par.n_reflections,
                "{label}: n_reflections mismatch"
            );
            assert_eq!(seq.n_sticks, par.n_sticks, "{label}: n_sticks mismatch");
            assert_eq!(
                seq.n_unsticks, par.n_unsticks,
                "{label}: n_unsticks mismatch"
            );
            assert_eq!(
                seq.n_thinning_violations, 0,
                "{label}: seq thinning violations"
            );
            assert_eq!(
                par.n_thinning_violations, 0,
                "{label}: par thinning violations"
            );
            assert_eq!(
                seq.event_trace.len(),
                par.event_trace.len(),
                "{label}: trace len mismatch"
            );
            for (k, (&a, &b)) in seq
                .event_trace
                .iter()
                .zip(par.event_trace.iter())
                .enumerate()
            {
                assert_eq!(a.1, b.1, "{label}: coord mismatch at event {k}");
                assert_eq!(a.2, b.2, "{label}: kind mismatch at event {k}");
                assert_eq!(
                    a.0.to_bits(),
                    b.0.to_bits(),
                    "{label}: time mismatch at event {k}"
                );
            }
            for i in 0..seq.final_x.len() {
                assert_eq!(
                    seq.final_x[i].to_bits(),
                    par.final_x[i].to_bits(),
                    "{label}: final_x[{i}] mismatch"
                );
                assert_eq!(
                    seq.inclusion_probs[i].to_bits(),
                    par.inclusion_probs[i].to_bits(),
                    "{label}: inclusion_probs[{i}] mismatch"
                );
            }
        };

    // 1. 32x32 Ising lattice across tiny delta (1e-12), normal delta, and huge delta (1e6).
    let ising32 = ImplicitIsingLatticeOracle::new(32, 32, 1.0, 0.25, 0.5, 0.0, 0.35);
    for &delta in &[1e-12_f64, 1e-6, 0.25, 10.0, 1e6] {
        let cfg = SpdmpConfig {
            total_time: 1.5,
            burnin_time: 0.2,
            seed: 4242,
            record_trace: true,
            initial_window_delta: delta,
            ..Default::default()
        };
        let seq = run_sequential_sticky_zigzag(&ising32, &cfg);
        let par = run_windowed_parallel_sticky_zigzag(&ising32, &cfg);
        assert_bit_identical(&format!("32x32_delta={delta:e}"), &seq, &par);
    }

    // 2. Dense complete graph K_12 (every coordinate coupled to every other coordinate!)
    //    with both tiny and huge windows.
    let d_dense = 12_usize;
    let adj_complete: Vec<Vec<usize>> = (0..d_dense)
        .map(|i| (0..d_dense).filter(|&j| j != i).collect())
        .collect();
    let dense_oracle = SparseGraphIsingOracle::new(adj_complete, 1.5, 0.3, 0.6, 0.1, 0.25);
    for &delta in &[1e-10_f64, 10.0] {
        let cfg = SpdmpConfig {
            total_time: 4.0,
            burnin_time: 0.5,
            seed: 7070,
            record_trace: true,
            initial_window_delta: delta,
            ..Default::default()
        };
        let seq = run_sequential_sticky_zigzag(&dense_oracle, &cfg);
        let par = run_windowed_parallel_sticky_zigzag(&dense_oracle, &cfg);
        assert_bit_identical(&format!("complete_K12_delta={delta:e}"), &seq, &par);
    }

    // 3. SparseCholeskyBarrierOracle bit-identity between seq and par on p = 1, 2, 16.
    for &p in &[1_usize, 2, 16] {
        let mut scatter = vec![0.0_f64; p * p];
        for r in 0..p {
            scatter[r * p + r] = 25.0 + (r as f64);
            if r + 1 < p {
                scatter[r * p + (r + 1)] = -4.0;
                scatter[(r + 1) * p + r] = -4.0;
            }
        }
        let chol = SparseCholeskyBarrierOracle::new(p, 50, scatter, 2.0, 0.2);
        let cfg = SpdmpConfig {
            total_time: 3.0,
            burnin_time: 0.5,
            seed: 5151 + p as u64,
            record_trace: true,
            ..Default::default()
        };
        let seq = run_sequential_sticky_zigzag(&chol, &cfg);
        let par = run_windowed_parallel_sticky_zigzag(&chol, &cfg);
        assert_bit_identical(&format!("cholesky_barrier_p={p}"), &seq, &par);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_sticky_bps_lazy_incremental_parity_fallback_and_edge_cases() {
    struct StateDepStickyBps;
    impl StickyBpsTarget for StateDepStickyBps {
        fn dim(&self) -> usize {
            2
        }
        fn grad_u(&self, x: &[f64], g: &mut [f64]) {
            g[0] = x[0];
            g[1] = x[1];
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            let a = x[0] * v[0] + x[1] * v[1];
            let b = v[0] * v[0] + v[1] * v[1];
            (LinearRateBound::new(a, b), f64::INFINITY)
        }
        fn sticky_rate(&self, coord: usize, x: &[f64]) -> f64 {
            let other = x[1 - coord].abs();
            f64::midpoint(1.0, other.min(5.0))
        }
    }
    struct DiagQuadInc {
        dim: usize,
        tau: f64,
        kappa: f64,
    }
    impl StickyBpsTarget for DiagQuadInc {
        fn dim(&self) -> usize {
            self.dim
        }
        fn grad_u(&self, x: &[f64], grad_out: &mut [f64]) {
            for i in 0..self.dim {
                grad_out[i] = self.tau * x[i];
            }
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            let mut a = 0.0;
            let mut b = 0.0;
            for i in 0..self.dim {
                if v[i] != 0.0 {
                    a += self.tau * x[i] * v[i];
                    b += self.tau * v[i] * v[i];
                }
            }
            (LinearRateBound::new(a, b), f64::INFINITY)
        }
        fn sticky_rate(&self, _coord: usize, _x: &[f64]) -> f64 {
            self.kappa
        }
        fn has_local_sticky_rate(&self) -> bool {
            true
        }
        fn update_ray_bound_on_coord_change(
            &self,
            _coord: usize,
            old_x: f64,
            old_v: f64,
            new_x: f64,
            new_v: f64,
            prev_bound: LinearRateBound,
            prev_horizon: f64,
            dt: f64,
        ) -> Option<(LinearRateBound, f64)> {
            let a_shifted = prev_bound.a + prev_bound.b * dt;
            let new_a = a_shifted - self.tau * old_x * old_v + self.tau * new_x * new_v;
            let new_b = prev_bound.b - self.tau * old_v * old_v + self.tau * new_v * new_v;
            Some((LinearRateBound::new(new_a, new_b), prev_horizon))
        }
    }

    // Fallback target that does NOT override update_ray_bound_on_coord_change or has_local_sticky_rate.
    struct DiagQuadFallback {
        dim: usize,
        tau: f64,
        kappa: f64,
    }
    impl StickyBpsTarget for DiagQuadFallback {
        fn dim(&self) -> usize {
            self.dim
        }
        fn grad_u(&self, x: &[f64], grad_out: &mut [f64]) {
            for i in 0..self.dim {
                grad_out[i] = self.tau * x[i];
            }
        }
        fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
            let mut a = 0.0;
            let mut b = 0.0;
            for i in 0..self.dim {
                if v[i] != 0.0 {
                    a += self.tau * x[i] * v[i];
                    b += self.tau * v[i] * v[i];
                }
            }
            (LinearRateBound::new(a, b), f64::INFINITY)
        }
        fn sticky_rate(&self, _coord: usize, _x: &[f64]) -> f64 {
            self.kappa
        }
    }

    // 1. Exact parity between incremental O(1) path and default fallback path across D = 1, 2, 500, 2000.
    for &(dim, total_time) in &[(1_usize, 50.0_f64), (2, 50.0), (500, 4.0), (2000, 2.0)] {
        let inc_target = DiagQuadInc {
            dim,
            tau: 1.5,
            kappa: 0.5,
        };
        let fb_target = DiagQuadFallback {
            dim,
            tau: 1.5,
            kappa: 0.5,
        };
        let cfg = StickyBpsConfig {
            total_time,
            burnin_time: total_time * 0.2,
            refresh_rate: 1.0,
            max_events: 2_000_000,
            seed: 3141 + dim as u64,
            init_x: None,
        };
        let r_inc = run_sticky_bps(&inc_target, &cfg);
        let r_fb = run_sticky_bps(&fb_target, &cfg);
        assert_eq!(r_inc.n_events, r_fb.n_events, "D={dim}: n_events mismatch");
        assert_eq!(
            r_inc.n_reflections, r_fb.n_reflections,
            "D={dim}: n_reflections mismatch"
        );
        assert_eq!(
            r_inc.n_refreshes, r_fb.n_refreshes,
            "D={dim}: n_refreshes mismatch"
        );
        assert_eq!(r_inc.n_sticks, r_fb.n_sticks, "D={dim}: n_sticks mismatch");
        assert_eq!(
            r_inc.n_unsticks, r_fb.n_unsticks,
            "D={dim}: n_unsticks mismatch"
        );
        for i in 0..dim {
            let mean_diff = (r_inc.posterior_means[i] - r_fb.posterior_means[i]).abs();
            assert!(
                mean_diff < 1e-13,
                "D={dim} coord {i}: posterior_mean diff {mean_diff:e} >= 1e-13"
            );
            let m2_diff =
                (r_inc.posterior_second_moments[i] - r_fb.posterior_second_moments[i]).abs();
            assert!(
                m2_diff < 1e-13,
                "D={dim} coord {i}: second_moment diff {m2_diff:e} >= 1e-13"
            );
        }
    }

    // 2. All-stuck initial state (x = 0, kappa > 0) + zero refresh_rate edge case.
    let all_stuck_res = run_sticky_bps(
        &DiagQuadInc {
            dim: 8,
            tau: 1.0,
            kappa: 1.0,
        },
        &StickyBpsConfig {
            total_time: 10.0,
            burnin_time: 1.0,
            refresh_rate: 0.0,
            max_events: 100_000,
            seed: 909,
            init_x: Some(vec![0.0; 8]),
        },
    );
    assert!(!all_stuck_res.budget_exhausted);
    assert_eq!(all_stuck_res.n_refreshes, 0);
    assert!(
        all_stuck_res.n_unsticks > 0,
        "all-stuck coordinates must unstick even when refresh_rate == 0"
    );

    // 3. Immediate-reflection edge case: stiff curvature tau = 1e6, init_x = [1.0, -1.0].
    let stiff_res = run_sticky_bps(
        &DiagQuadInc {
            dim: 2,
            tau: 1e6,
            kappa: 0.5,
        },
        &StickyBpsConfig {
            total_time: 0.05,
            burnin_time: 0.0,
            refresh_rate: 1.0,
            max_events: 20_000,
            seed: 777,
            init_x: Some(vec![1.0, -1.0]),
        },
    );
    assert!(stiff_res.n_reflections > 0);
    assert!(stiff_res.posterior_means.iter().all(|v| v.is_finite()));
    assert!(stiff_res.final_x.iter().all(|v| v.is_finite()));

    // 4. Non-default target with state-dependent sticky_rate (reads other coords of x):
    //    verifies fallback syncs all coords before querying sticky_rate.
    let dep_res = run_sticky_bps(
        &StateDepStickyBps,
        &StickyBpsConfig {
            total_time: 20.0,
            burnin_time: 2.0,
            refresh_rate: 1.0,
            max_events: 100_000,
            seed: 444,
            init_x: Some(vec![0.5, -0.5]),
        },
    );
    assert!(!dep_res.budget_exhausted);
    assert!(dep_res.n_sticks > 0 && dep_res.n_unsticks > 0);
}

#[test]
fn test_sparse_cholesky_barrier_ill_conditioned_stress_and_reanchor() {
    // Construct an ill-conditioned SPD scatter matrix S with condition number 1e6
    // and run > 50,000 events (50+ 1024-event re-anchors), verifying zero thinning violations
    // and bit-identical seq vs par output.
    let p = 20_usize;
    let mut u = vec![0.0_f64; p];
    let mut norm2 = 0.0_f64;
    for (i, ui) in u.iter_mut().enumerate() {
        *ui = ((i as f64) + 1.0).cos() + 0.7;
        norm2 += *ui * *ui;
    }
    let inv_norm = 1.0 / norm2.sqrt();
    for ui in &mut u {
        *ui *= inv_norm;
    }
    let mut q = vec![0.0_f64; p * p];
    for r in 0..p {
        for c in 0..p {
            q[r * p + c] = if r == c { 1.0 } else { 0.0 } - 2.0 * u[r] * u[c];
        }
    }
    let mut scatter = vec![0.0_f64; p * p];
    for k in 0..p {
        let lam = 1e6_f64.powf((k as f64) / ((p - 1) as f64));
        for r in 0..p {
            let q_rk = q[r * p + k] * lam;
            for c in 0..p {
                scatter[r * p + c] += q_rk * q[c * p + k];
            }
        }
    }
    for r in 0..p {
        for c in (r + 1)..p {
            let avg = f64::midpoint(scatter[r * p + c], scatter[c * p + r]);
            scatter[r * p + c] = avg;
            scatter[c * p + r] = avg;
        }
    }

    let oracle = SparseCholeskyBarrierOracle::new(p, 500, scatter, 2.0, 0.1);
    let cfg = SpdmpConfig {
        total_time: 1.5,
        burnin_time: 0.1,
        max_events: 5_000_000,
        seed: 8080,
        track_moments: true,
        record_trace: false,
        ..Default::default()
    };
    let seq = run_sequential_sticky_zigzag(&oracle, &cfg);
    let par = run_windowed_parallel_sticky_zigzag(&oracle, &cfg);

    assert!(
        seq.n_events > 50_000,
        "barrier Cholesky stress test must exceed 50,000 events, got {}",
        seq.n_events
    );
    assert_eq!(
        seq.n_thinning_violations, 0,
        "ill-conditioned cond=1e6 barrier Cholesky must have zero thinning violations"
    );
    assert_eq!(seq.n_events, par.n_events);
    assert_eq!(seq.n_reflections, par.n_reflections);
    assert_eq!(seq.n_sticks, par.n_sticks);
    assert_eq!(seq.n_unsticks, par.n_unsticks);
    for (idx, &(row, col)) in oracle.coords.iter().enumerate() {
        assert_eq!(seq.final_x[idx].to_bits(), par.final_x[idx].to_bits());
        assert_eq!(
            seq.posterior_means[idx].to_bits(),
            par.posterior_means[idx].to_bits()
        );
        if row == col {
            assert!(
                seq.final_x[idx] > 0.0 && seq.final_x[idx].is_finite(),
                "diagonal ({row},{col}) violated positivity: {}",
                seq.final_x[idx]
            );
        }
    }
}

#[test]
fn test_non_constant_kappa_reschedules_stuck_coordinate_on_neighbor_flip() {
    use numenomics_cert_pdmp::spdmp::{LazyCoordView, SpdmpOracle};
    use numenomics_core::rng::Substream;

    // Custom 2D oracle where coord 0 starts stuck at x_0 = 0 with kappa = 1e-12 while
    // neighbor coord 1 is moving toward zero (x_1 = 0.05, v_1 = -1.0 -> sticks at t = 0.05).
    // Once coord 1 sticks (v_1 == 0 && x_1 == 0), coord 0's sticky_rate jumps to 100.0!
    // If stuck coordinates were wrongly skipped for non-constant kappa, coord 0 would NEVER
    // unstick within T = 2.0 (expected wait 1e12). Because `has_constant_sticky_rate()` defaults
    // to `false`, coord 0 MUST be rescheduled at t = 0.05 and unstick well before T = 2.0!
    struct SwitchingKappaOracle;
    impl SpdmpOracle for SwitchingKappaOracle {
        fn dim(&self) -> usize {
            2
        }
        fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize)) {
            f(1 - coord);
        }
        fn partial_deriv_lazy(
            &self,
            coord: usize,
            state: &LazyCoordView<'_>,
            _rng: &mut Substream,
        ) -> f64 {
            state.pos(coord)
        }
        fn event_bound_and_horizon_lazy(
            &self,
            coord: usize,
            state: &LazyCoordView<'_>,
        ) -> (LinearRateBound, f64) {
            let xi = state.pos(coord);
            let vi = state.vel(coord);
            (LinearRateBound::new(vi * xi, vi * vi), f64::INFINITY)
        }
        fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
            if coord == 0 {
                let nbr_stuck = state.pos(1) == 0.0 && state.vel(1) == 0.0;
                if nbr_stuck { 100.0 } else { 1e-12 }
            } else {
                0.01
            }
        }
    }

    let cfg = SpdmpConfig {
        total_time: 2.0,
        burnin_time: 0.0,
        max_events: 100_000,
        seed: 2026,
        track_moments: true,
        record_trace: true,
        initial_window_delta: 0.25,
        init_x: Some(vec![0.0, 0.05]),
        init_sign: Some(vec![1.0, -1.0]),
    };

    let seq = run_sequential_sticky_zigzag(&SwitchingKappaOracle, &cfg);
    let par = run_windowed_parallel_sticky_zigzag(&SwitchingKappaOracle, &cfg);

    assert_eq!(seq.n_events, par.n_events);
    assert_eq!(seq.event_trace, par.event_trace);
    assert!(
        seq.n_unsticks >= 1 && seq.inclusion_probs[0] > 0.5,
        "coord 0 MUST be rescheduled when neighbor 1 sticks (non-constant kappa!), got n_unsticks={}, p_inc0={}",
        seq.n_unsticks,
        seq.inclusion_probs[0]
    );
}
