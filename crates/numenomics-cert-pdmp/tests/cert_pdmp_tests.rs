//! Comprehensive numerical proof & verification tests for `numenomics-cert-pdmp`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp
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
