//! Comprehensive unit & integration tests for `Numenomics Cascade` (`transform.rs`, `cascade.rs`,
//! `nuts.rs` Fisher expanding windows, and `jet_sheaf.rs` truncated t3 parity).

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::manual_midpoint,
    clippy::assigning_clones
)]

use core::f64::consts::PI;

use numenomics_algo::cascade::{
    CascadeConfig, CascadeRoute, DefensiveMixture, RoutingGate, run_cascade_local,
    select_cascade_route,
};
use numenomics_algo::transform::{
    AffineOperator, AffineWhitening, FlattenedEvaluator, FrozenTransform, FunnelChild,
    FunnelTransform, LocalChart, QuadraticShear,
};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::ResultPayload;

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

// ============================================================================
// Reusable Analytical Test Oracles
// ============================================================================

struct ClosureOracle<F> {
    name: &'static str,
    dim: usize,
    f: F,
}

impl<F> LocalOracle for ClosureOracle<F>
where
    F: Fn(&[f64], &mut [f64]) -> EvalOutcome<f64>,
{
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.name.to_owned(),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::CallerThreadOnly,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.dim).map(|i| format!("x_{i}")).collect(),
        }
    }
}

struct ClosureEval<'a, F> {
    dim: usize,
    f: &'a F,
    scratch: Vec<f64>,
}

impl<F> DensityEvaluator for ClosureEval<'_, F>
where
    F: Fn(&[f64], &mut [f64]) -> EvalOutcome<f64>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        Ok((self.f)(theta, &mut self.scratch))
    }
}

impl<F> GradEvaluator for ClosureEval<'_, F>
where
    F: Fn(&[f64], &mut [f64]) -> EvalOutcome<f64>,
{
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        Ok((self.f)(theta, grad_out))
    }
}

impl<F> DensityOracle for ClosureOracle<F>
where
    F: Fn(&[f64], &mut [f64]) -> EvalOutcome<f64>,
{
    type Evaluator<'a>
        = ClosureEval<'a, F>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ClosureEval {
            dim: self.dim,
            f: &self.f,
            scratch: vec![0.0; self.dim],
        })
    }
}

fn cascade_plan(
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    ev: bool,
) -> InferencePlan {
    if ev {
        InferencePlan {
            method_name: "Numenomics Cascade".to_owned(),
            output_request: OutputRequest::AbsoluteEvidence,
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains,
            n_warmup,
            n_draws,
            seed,
        }
    } else {
        let mut p = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        p.method_name = "Numenomics Cascade".to_owned();
        p
    }
}

/// Extract weighted (or unweighted) expectation of a scalar function over an `InferenceResult`.
fn posterior_expectation(
    res: &numenomics_core::result::InferenceResult,
    f: impl Fn(&[f64]) -> f64,
) -> f64 {
    match res.payload() {
        ResultPayload::ChainDraws { data, .. } => {
            let nd = data.n_draws();
            let nc = data.n_chains();
            let np = data.n_params();
            let buf = data.draws_unconstrained();
            let mut sum = 0.0;
            let mut row = vec![0.0; np];
            for c in 0..nc {
                for d in 0..nd {
                    for p in 0..np {
                        row[p] = buf[d + c * nd + p * nd * nc];
                    }
                    sum += f(&row);
                }
            }
            sum / ((nc * nd) as f64)
        }
        ResultPayload::WeightedParticles { data, .. } => {
            let n = data.n_particles;
            let np = data.n_params;
            let max_lw = data
                .log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_w = 0.0;
            let mut sum_wf = 0.0;
            for i in 0..n {
                let lw = data.log_weights[i];
                if lw.is_finite() {
                    let w = (lw - max_lw).exp();
                    let row = &data.particles[i * np..(i + 1) * np];
                    sum_w += w;
                    sum_wf += w * f(row);
                }
            }
            sum_wf / sum_w
        }
        _ => f64::NAN,
    }
}

// ============================================================================
// 1. Exact Finite-Difference Gradient Check of FlattenedEvaluator & q_0(z)
// ============================================================================

#[test]
fn flattened_evaluator_and_q0_exact_gradient_check() {
    // 5D target: coupled nonlinear log-density.
    let oracle = ClosureOracle {
        name: "nonlinear_5d",
        dim: 5,
        f: |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for i in 0..5 {
                let s = 1.0 + 0.3 * (i as f64);
                lp += -0.5 * (th[i] / s).powi(2) - 0.05 * th[i].powi(4);
                g[i] = -th[i] / (s * s) - 0.2 * th[i].powi(3);
            }
            lp += 0.25 * (th[0] * th[1]).sin() - 0.15 * th[2] * th[3];
            g[0] += 0.25 * th[1] * (th[0] * th[1]).cos();
            g[1] += 0.25 * th[0] * (th[0] * th[1]).cos();
            g[2] -= 0.15 * th[3];
            g[3] -= 0.15 * th[2];
            EvalOutcome::Finite(lp)
        },
    };

    // Construct a full composite transform with:
    // - Multi-level funnel T_nc: 0 -> 1 (B=0) -> 2 (B>0 + location parent 3)
    // - Dense SPD T_aff
    // - Non-trivial QuadraticShear T_qtm on U_free = {3, 4} (wait: 3 is loc parent, let's put shear on {4, 3} or test separately!)
    // Let's make 0 -> 1 (B=0) -> 2 (B>0, loc parent 0 is already scale ancestor, use no loc parent on 3,4 so U_free={3,4})
    // Wait: let's test BOTH location parent AND shear in the same composite!
    let funnel_children = vec![
        FunnelChild {
            child_idx: 1,
            parent_idx: 0,
            alpha: 0.7,
            anchor_c: 0.3,
            log_a: 0.2,
            log_b: None, // exact B = 0 branch
            fit_r2: 1.0,
            loc_offset: -0.4,
            loc_parents: vec![(3, 0.85, 0.1)],
        },
        FunnelChild {
            child_idx: 2,
            parent_idx: 1, // 2-level chain: 0 -> 1 -> 2!
            alpha: -0.5,
            anchor_c: -0.2,
            log_a: 0.5,
            log_b: Some(-1.2), // B > 0 branch
            fit_r2: 0.99,
            loc_offset: 0.3,
            loc_parents: vec![(3, -0.4, 0.1)],
        },
    ];
    let funnel = FunnelTransform::from_parts(5, vec![0, 3, 4, 1, 2], funnel_children);

    // Symmetric SPD 5x5 matrix S = I + 0.15 * v v^T (analytic inverse via Sherman-Morrison).
    let v = [0.4_f64, -0.3, 0.5, -0.2, 0.35];
    let vtv: f64 = v.iter().map(|x| x * x).sum();
    let mut s_mat = vec![0.0; 25];
    let mut s_inv = vec![0.0; 25];
    let c_inv = -0.15 / (1.0 + 0.15 * vtv);
    for i in 0..5 {
        for j in 0..5 {
            s_mat[i * 5 + j] = (if i == j { 1.0 } else { 0.0 }) + 0.15 * v[i] * v[j];
            s_inv[i * 5 + j] = (if i == j { 1.0 } else { 0.0 }) + c_inv * v[i] * v[j];
        }
    }
    let affine = AffineWhitening {
        dim: 5,
        shift: vec![0.1, -0.2, 0.3, -0.1, 0.2],
        op: AffineOperator::DenseSpd {
            s_mat,
            s_inv,
            log_det: (1.0 + 0.15 * vtv).ln(),
        },
    };

    // Orthonormal 2-column basis on free_indices [3, 4].
    let inv_s2 = 2.0_f64.sqrt().recip();
    let shear = QuadraticShear {
        dim: 5,
        free_indices: vec![3, 4],
        basis: vec![vec![inv_s2, inv_s2], vec![-inv_s2, inv_s2]],
        coeffs: vec![(1, 0, 0, 0.35)],
        rho_before: 0.5,
        rho_after: 0.1,
    };

    let transform = FrozenTransform {
        dim: 5,
        funnel,
        affine,
        shear,
        charts: vec![LocalChart {
            center: vec![0.0; 5],
            scale: AffineWhitening::identity(5),
            weight: 1.0,
            mode_lp: 0.0,
        }],
        pathfinder_starts: Vec::new(),
        pathfinder_diag_scale: None,
        mode_converged: true,
        phase1_evals: 0,
        phase1_nonfinite: 0,
    };

    // Verify exact round-trip inverse T^{-1}(T(z)) == z.
    let z = vec![0.35, -0.42, 0.61, -0.28, 0.53];
    let (theta, _) = transform.forward(&z);
    let z_rt = transform.inverse(&theta);
    for i in 0..5 {
        assert!(
            (z[i] - z_rt[i]).abs() < 1e-12,
            "inverse mismatch at {i}: {} vs {}",
            z[i],
            z_rt[i]
        );
    }

    // Verify FlattenedEvaluator exact gradient vs central finite differences (< 1e-7).
    let mut raw_eval = oracle.acquire_evaluator().expect("acquire");
    let mut flat = FlattenedEvaluator::new(&mut raw_eval, &transform);
    let mut g_ana = vec![0.0; 5];
    let EvalOutcome::Finite(_) = flat.log_density_grad(&z, &mut g_ana).expect("grad") else {
        panic!("expected finite");
    };
    let h = 1e-6;
    for i in 0..5 {
        let mut zp = z.clone();
        let mut zm = z.clone();
        zp[i] += h;
        zm[i] -= h;
        let EvalOutcome::Finite(lp_p) = flat.log_density(&zp).expect("lp+") else {
            panic!("expected finite");
        };
        let EvalOutcome::Finite(lp_m) = flat.log_density(&zm).expect("lp-") else {
            panic!("expected finite");
        };
        let g_fd = (lp_p - lp_m) / (2.0 * h);
        assert!(
            (g_ana[i] - g_fd).abs() < 1e-7,
            "FlattenedEvaluator grad mismatch at {i}: ana={} fd={} err={}",
            g_ana[i],
            g_fd,
            (g_ana[i] - g_fd).abs()
        );
    }

    // Verify DefensiveMixture exact smooth gradient grad_z log q_0(z) (< 1e-7).
    let q0 = DefensiveMixture::new(&transform);
    let (_lq, gq_ana) = q0.log_density_and_grad(&z);
    for i in 0..5 {
        let mut zp = z.clone();
        let mut zm = z.clone();
        zp[i] += h;
        zm[i] -= h;
        let gq_fd = (q0.log_density(&zp) - q0.log_density(&zm)) / (2.0 * h);
        assert!(
            (gq_ana[i] - gq_fd).abs() < 1e-7,
            "DefensiveMixture grad mismatch at {i}: ana={} fd={}",
            gq_ana[i],
            gq_fd
        );
    }
}

// ============================================================================
// 2. 10D Neal's Funnel: Exact Black-Box Recovery
// ============================================================================

#[test]
fn neals_funnel_10d_black_box_recovery() {
    // v ~ N(0, 3^2), x_i | v ~ N(0, exp(v)) for i = 1..9 (so alpha_true = 0.5, B = 0, c_k = 0).
    let oracle = ClosureOracle {
        name: "neals_funnel_10d",
        dim: 10,
        f: |th: &[f64], g: &mut [f64]| {
            let v = th[0];
            if v.abs() > 60.0 {
                return EvalOutcome::OutsideSupport;
            }
            let inv_var = (-v).exp();
            let mut lp = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * (v * v) / 9.0;
            let mut sum_x2 = 0.0;
            for i in 1..10 {
                let xi = th[i];
                sum_x2 += xi * xi;
                lp += -HALF_LN_2PI - 0.5 * v - 0.5 * xi * xi * inv_var;
                g[i] = -xi * inv_var;
            }
            g[0] = -v / 9.0 - 4.5 + 0.5 * sum_x2 * inv_var;
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(4, 300, 300, 42, false);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let cfg = CascadeConfig::default();
    let out = run_cascade_local(prepared, &cfg).expect("cascade");

    assert_eq!(out.result.guarantee(), &GuaranteeLevel::Empirical);
    assert_eq!(
        out.recovered_funnel.children.len(),
        9,
        "expected all 9 funnel children recovered, got {:?}",
        out.recovered_funnel.children
    );
    for ch in &out.recovered_funnel.children {
        assert_eq!(ch.parent_idx, 0);
        assert!(
            (ch.alpha - 0.5).abs() < 0.05,
            "expected alpha ~ 0.5, got {}",
            ch.alpha
        );
        assert!(
            ch.anchor_c.abs() < 0.5,
            "expected Laplace anchor c_k ~ 0.0, got {}",
            ch.anchor_c
        );
        assert!(
            ch.log_b.is_none(),
            "expected exact B_i = 0 branch on Neal's funnel"
        );
    }

    let mean_v = posterior_expectation(&out.result, |th| th[0]);
    let sd_v = posterior_expectation(&out.result, |th| (th[0] - mean_v).powi(2)).sqrt();
    assert!(
        mean_v.abs() < 0.6,
        "Neal's funnel E[v] should be ~0, got {mean_v}"
    );
    assert!(
        (sd_v - 3.0).abs() < 0.7,
        "Neal's funnel SD[v] should be ~3.0, got {sd_v}"
    );
    if let ResultPayload::ChainDraws { diagnostics, .. } = out.result.payload() {
        assert_eq!(
            diagnostics.n_divergent, 0,
            "expected zero divergences on flattened Neal's funnel"
        );
    }
}

// ============================================================================
// 3. Centered Eight Schools: Exact Black-Box Recovery & P(tau < 1 | y) ~ 0.1999
// ============================================================================

#[test]
fn eight_schools_centered_black_box_recovery() {
    const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

    // Unconstrained 10D: [mu, log_tau, theta_1..theta_8]
    // mu ~ N(0, 5^2), tau = exp(log_tau) ~ HalfCauchy(0, 5) (+ log_tau Jacobian),
    // theta_j ~ N(mu, tau^2), y_j ~ N(theta_j, sigma_j^2).
    let oracle = ClosureOracle {
        name: "eight_schools_centered",
        dim: 10,
        f: |th: &[f64], g: &mut [f64]| {
            let mu = th[0];
            let log_tau = th[1];
            if log_tau.abs() > 40.0 {
                return EvalOutcome::OutsideSupport;
            }
            let tau = log_tau.exp();
            let inv_tau2 = (-2.0 * log_tau).exp();

            // Prior on mu: N(0, 5^2)
            let mut lp = -HALF_LN_2PI - 5.0_f64.ln() - 0.5 * (mu * mu) / 25.0;
            let mut g_mu = -mu / 25.0;

            // Prior on tau: HalfCauchy(0, 5) with Jacobian +log_tau
            // log p(tau) = ln(2 / (pi * 5)) - ln(1 + (tau/5)^2)
            let tau_over_5 = tau / 5.0;
            let denom = 1.0 + tau_over_5 * tau_over_5;
            lp += (2.0 / (PI * 5.0)).ln() - denom.ln() + log_tau;
            let mut g_log_tau = 1.0 - (2.0 * tau_over_5 * tau_over_5) / denom;

            for j in 0..8 {
                let tj = th[2 + j];
                let diff_mu = tj - mu;
                let diff_y = tj - Y[j];
                let inv_sig2 = 1.0 / (SIGMA[j] * SIGMA[j]);

                lp += -HALF_LN_2PI - log_tau - 0.5 * diff_mu * diff_mu * inv_tau2;
                lp += -HALF_LN_2PI - SIGMA[j].ln() - 0.5 * diff_y * diff_y * inv_sig2;

                g[2 + j] = -diff_mu * inv_tau2 - diff_y * inv_sig2;
                g_mu += diff_mu * inv_tau2;
                g_log_tau += -1.0 + diff_mu * diff_mu * inv_tau2;
            }
            g[0] = g_mu;
            g[1] = g_log_tau;
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(4, 400, 400, 12345, false);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let cfg = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        ..CascadeConfig::default()
    };
    let out = run_cascade_local(prepared, &cfg).expect("cascade eight schools");

    assert_eq!(
        out.recovered_funnel.children.len(),
        8,
        "expected all 8 school effects recovered as funnel children"
    );

    let mean_alpha = out
        .recovered_funnel
        .children
        .iter()
        .map(|c| c.alpha)
        .sum::<f64>()
        / 8.0;
    let anchor_c = out.recovered_funnel.children[0].anchor_c;
    let mean_w_mu = out
        .recovered_funnel
        .children
        .iter()
        .map(|c| {
            c.loc_parents
                .iter()
                .find(|&&(a, _, _)| a == 0)
                .map_or(0.0, |&(_, w, _)| w)
        })
        .sum::<f64>()
        / 8.0;

    let p_tau_lt_1 = posterior_expectation(&out.result, |th| if th[1] < 0.0 { 1.0 } else { 0.0 });
    let n_div = match out.result.payload() {
        ResultPayload::ChainDraws { diagnostics, .. } => diagnostics.n_divergent,
        _ => 0,
    };

    eprintln!(
        "EIGHT_SCHOOLS_METRICS: alpha_hat={mean_alpha:.6}, c_k_hat={anchor_c:.6}, w_j_mu_hat={mean_w_mu:.6}, n_div={n_div}, P(tau<1|y)={p_tau_lt_1:.6}"
    );

    assert!(
        (mean_alpha - 1.0).abs() < 0.08,
        "expected alpha_hat ~ 1.0, got {mean_alpha}"
    );
    assert!(
        (anchor_c - 1.27).abs() < 0.35,
        "expected Laplace anchor c_k ~ 1.27, got {anchor_c}"
    );
    assert!(
        (mean_w_mu - 1.0).abs() < 0.10,
        "expected deep-neck location coupling w_j_mu ~ 1.0, got {mean_w_mu}"
    );
    assert_eq!(
        n_div, 0,
        "expected 0 divergences on flattened Centered Eight Schools"
    );
    assert!(
        (p_tau_lt_1 - 0.1999).abs() < 0.045,
        "expected P(tau < 1 | y) ~ 0.1999, got {p_tau_lt_1}"
    );
}

// ============================================================================
// 4. 4-Mode Gaussian Mixture: Multimodal Chart Discovery & Recovery
// ============================================================================

#[test]
fn multimodal_4_mode_mixture_recovery() {
    const CENTERS: [[f64; 2]; 4] = [[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]];

    let oracle = ClosureOracle {
        name: "mixture_4_modes_2d",
        dim: 2,
        f: |th: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 4];
            let mut max_lp = f64::NEG_INFINITY;
            for (k, c) in CENTERS.iter().enumerate() {
                let d0 = th[0] - c[0];
                let d1 = th[1] - c[1];
                lps[k] = -(4.0_f64.ln()) - 2.0 * HALF_LN_2PI - 0.5 * (d0 * d0 + d1 * d1);
                if lps[k] > max_lp {
                    max_lp = lps[k];
                }
            }
            let mut sum_e = 0.0;
            for &lp in &lps {
                sum_e += (lp - max_lp).exp();
            }
            let total_lp = max_lp + sum_e.ln();
            let mut g0 = 0.0;
            let mut g1 = 0.0;
            for (k, c) in CENTERS.iter().enumerate() {
                let r = (lps[k] - total_lp).exp();
                g0 += r * (-(th[0] - c[0]));
                g1 += r * (-(th[1] - c[1]));
            }
            g[0] = g0;
            g[1] = g1;
            EvalOutcome::Finite(total_lp)
        },
    };

    let plan = cascade_plan(4, 200, 300, 77, true);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &CascadeConfig::default()).expect("cascade 4-mode");

    assert!(
        out.transform.charts.len() >= 4,
        "expected >= 4 charts discovered, got {}",
        out.transform.charts.len()
    );
    let q_pp = posterior_expectation(&out.result, |th| {
        if th[0] > 0.0 && th[1] > 0.0 { 1.0 } else { 0.0 }
    });
    let q_mm = posterior_expectation(&out.result, |th| {
        if th[0] < 0.0 && th[1] < 0.0 { 1.0 } else { 0.0 }
    });
    assert!(
        (q_pp - 0.25).abs() < 0.12 && (q_mm - 0.25).abs() < 0.12,
        "expected balanced quadrants (~0.25 each), got q_pp={q_pp}, q_mm={q_mm}"
    );
    let log_z = out.companion_log_evidence.expect("exact evidence expected");
    assert!(
        log_z.abs() < 0.25,
        "expected log Z ~ 0.0 for normalized 4-mode mixture, got {log_z}"
    );
}

// ============================================================================
// 5. Heavy-Tail Student-t(1.5) 4D: Polynomial Tail Safety & Exact Evidence
// ============================================================================

#[test]
fn heavy_tail_student_t15_4d() {
    let df = 1.5_f64;
    let d = 4_usize;
    let log_norm = lgamma_pos(0.5 * (df + d as f64))
        - lgamma_pos(0.5 * df)
        - 0.5 * (d as f64) * (df * PI).ln();

    let oracle = ClosureOracle {
        name: "student_t15_4d",
        dim: d,
        f: move |th: &[f64], g: &mut [f64]| {
            let q: f64 = th.iter().map(|x| x * x).sum();
            let lp = log_norm - 0.5 * (df + d as f64) * (q / df).ln_1p();
            let fac = -(df + d as f64) / (df + q);
            for i in 0..d {
                g[i] = fac * th[i];
            }
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(4, 200, 300, 99, true);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &CascadeConfig::default()).expect("cascade t1.5");

    // Quadratic shear MUST NOT falsely activate on polynomial tails.
    assert!(
        out.transform.shear.is_identity(),
        "T_qtm must not trigger on heavy-tail Student-t(1.5)"
    );
    let log_z = out.companion_log_evidence.expect("exact evidence expected");
    assert!(
        log_z.abs() < 0.30,
        "expected log Z ~ 0.0 for normalized Student-t(1.5) 4D, got {log_z}"
    );
}

// ============================================================================
// 6. 100D Ill-Conditioned Gaussian (kappa = 10^6)
// ============================================================================

#[test]
fn ill_conditioned_100d_gaussian() {
    let d = 100_usize;
    // Eigenvalues geometrically spaced from 1e-3 to 1e3 (condition number kappa = 10^6).
    let scales: Vec<f64> = (0..d)
        .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64) / ((d - 1) as f64)))
        .collect();
    let log_norm: f64 = scales.iter().map(|s| -HALF_LN_2PI - s.ln()).sum();

    let scales_c = scales.clone();
    let oracle = ClosureOracle {
        name: "ill_cond_100d",
        dim: d,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut lp = log_norm;
            for i in 0..d {
                let s = scales_c[i];
                let z = th[i] / s;
                lp -= 0.5 * z * z;
                g[i] = -th[i] / (s * s);
            }
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(2, 150, 200, 101, true);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &CascadeConfig::default()).expect("cascade 100D");

    assert_eq!(out.route, CascadeRoute::Tier0DefensiveIS);
    let log_z = out.companion_log_evidence.expect("exact evidence");
    assert!(
        log_z.abs() < 0.25,
        "expected log Z ~ 0.0 on 100D ill-conditioned Gaussian, got {log_z}"
    );
}

// ============================================================================
// 7. 200D DPLR Gaussian (Lanczos DPLR d > 128)
// ============================================================================

#[test]
fn dplr_200d_lanczos_gaussian() {
    let d = 200_usize;
    // Precision P = I + 9 * u1 u1^T + 4 * u2 u2^T (2 spiked eigenvalues: 10 and 5, bulk = 1).
    let mut u1 = vec![0.0; d];
    let mut u2 = vec![0.0; d];
    let inv_s = (d as f64).sqrt().recip();
    for i in 0..d {
        u1[i] = inv_s;
        u2[i] = if i % 2 == 0 { inv_s } else { -inv_s };
    }
    let log_det_p = 10.0_f64.ln() + 5.0_f64.ln();
    let log_norm = -(d as f64) * HALF_LN_2PI + 0.5 * log_det_p;

    let oracle = ClosureOracle {
        name: "dplr_200d",
        dim: d,
        f: move |th: &[f64], g: &mut [f64]| {
            let dot1: f64 = th.iter().zip(u1.iter()).map(|(a, b)| a * b).sum();
            let dot2: f64 = th.iter().zip(u2.iter()).map(|(a, b)| a * b).sum();
            let q: f64 =
                th.iter().map(|x| x * x).sum::<f64>() + 9.0 * dot1 * dot1 + 4.0 * dot2 * dot2;
            for i in 0..d {
                g[i] = -(th[i] + 9.0 * dot1 * u1[i] + 4.0 * dot2 * u2[i]);
            }
            EvalOutcome::Finite(log_norm - 0.5 * q)
        },
    };

    let plan = cascade_plan(2, 100, 150, 202, true);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &CascadeConfig::default()).expect("cascade 200D DPLR");

    assert!(
        matches!(out.transform.affine.op, AffineOperator::Diagonal { .. }),
        "expected Diagonal whitening operator for d = 200, got {:?}",
        out.transform.affine.op
    );
    let log_z = out.companion_log_evidence.expect("exact evidence");
    assert!(
        log_z.abs() < 0.35,
        "expected log Z ~ 0.0 on 200D DPLR Gaussian, got {log_z}"
    );
}

// ============================================================================
// 8. 10D Rosenbrock (Hybrid Banana): T_qtm Ridge Shear Validation
// ============================================================================

#[test]
fn rosenbrock_10d_quadratic_shear() {
    // 10D Hybrid Rosenbrock: 1 banana pair (x0, x1) + 8 Gaussian coordinates (x2..x9).
    let b = 25.0_f64;
    let oracle = ClosureOracle {
        name: "rosenbrock_10d",
        dim: 10,
        f: move |th: &[f64], g: &mut [f64]| {
            let x0 = th[0];
            let x1 = th[1];
            let r = x1 - x0 * x0;
            let mut lp = -0.5 * (x0 - 1.0).powi(2) - 0.5 * b * r * r;
            g[0] = -(x0 - 1.0) + 2.0 * b * x0 * r;
            g[1] = -b * r;
            for i in 2..10 {
                lp -= 0.5 * th[i] * th[i];
                g[i] = -th[i];
            }
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(4, 250, 250, 303, false);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &CascadeConfig::default()).expect("cascade rosenbrock");

    assert!(
        !out.transform.shear.is_identity(),
        "expected T_qtm ridge shear to activate on 10D Rosenbrock"
    );
    assert!(
        out.transform.shear.rho_after <= 0.75 * out.transform.shear.rho_before,
        "expected >= 25% reduction in rho_aff: before={}, after={}",
        out.transform.shear.rho_before,
        out.transform.shear.rho_after
    );
}

// ============================================================================
// 9. Rotated 2-Mode 5D Mixture: Tier-1 Outer-Mode Ray Check (Bayes-AFL Regression)
// ============================================================================

#[test]
fn rotated_2mode_5d_mixture_tier1_does_not_silently_miss_mode2() {
    // Orthogonal rotation Q in R^5 (Householder reflection I - 2 v v^T) applied to a
    // 2-mode 5D Gaussian mixture separated by 6.0 sigma along the first rotated axis:
    // mode 1 at 0, mode 2 at 6.0 * q_0.
    let v = [0.5_f64, -0.4, 0.3, -0.6, 0.360_555_127_546_398_96];
    let v_norm2: f64 = v.iter().map(|x| x * x).sum();
    let mut mu2 = [0.0_f64; 5];
    for i in 0..5 {
        let q_i0 = (if i == 0 { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[0] / v_norm2;
        mu2[i] = 6.0 * q_i0;
    }

    let oracle = ClosureOracle {
        name: "rotated_2mode_5d",
        dim: 5,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut q1 = 0.0;
            let mut q2 = 0.0;
            for i in 0..5 {
                let d1 = th[i];
                let d2 = th[i] - mu2[i];
                q1 += d1 * d1;
                q2 += d2 * d2;
            }
            let log_half = -(2.0_f64.ln());
            let lp1 = log_half - 5.0 * HALF_LN_2PI - 0.5 * q1;
            let lp2 = log_half - 5.0 * HALF_LN_2PI - 0.5 * q2;
            let m = lp1.max(lp2);
            let total_lp = m + ((lp1 - m).exp() + (lp2 - m).exp()).ln();
            let r1 = (lp1 - total_lp).exp();
            let r2 = (lp2 - total_lp).exp();
            for i in 0..5 {
                g[i] = r1 * (-th[i]) + r2 * (-(th[i] - mu2[i]));
            }
            EvalOutcome::Finite(total_lp)
        },
    };

    // 1. Direct unit check of the exact Bayes-AFL silent-failure condition:
    // single chart centered on mode 1 (0.0), Tier-0 failed, shell_flagged = false.
    let single_chart_transform = FrozenTransform {
        dim: 5,
        funnel: FunnelTransform::identity(5),
        affine: AffineWhitening::identity(5),
        shear: QuadraticShear::identity(5),
        charts: vec![LocalChart {
            center: vec![0.0; 5],
            scale: AffineWhitening::identity(5),
            weight: 1.0,
            mode_lp: -5.0 * HALF_LN_2PI - 2.0_f64.ln(),
        }],
        pathfinder_starts: Vec::new(),
        pathfinder_diag_scale: None,
        mode_converged: true,
        phase1_evals: 0,
        phase1_nonfinite: 0,
    };
    let forced_tier0_fail_gate = RoutingGate {
        m_gate: 128,
        k_hat: 0.75,
        k_hat_safe: 0.75,
        ess_raw: 12.0,
        ess_smooth: 12.0,
        min_eff: 12.0 / 128.0,
        shell_max_excess: 1.0,
        shell_flagged: false,
        shell_inconclusive: false,
        tier0_passed: false,
        m_prod: 1024,
    };
    let plan = cascade_plan(4, 200, 300, 2026, false);
    let cfg = CascadeConfig::default();
    let mut raw_eval = oracle.acquire_evaluator().expect("acquire");
    let mut flat = FlattenedEvaluator::new(&mut raw_eval, &single_chart_transform);
    let selected = select_cascade_route(
        &mut flat,
        &single_chart_transform,
        &forced_tier0_fail_gate,
        &plan,
        &cfg,
    )
    .expect("select route");
    assert_ne!(
        selected,
        CascadeRoute::Tier1RadialJetPoU,
        "Tier1RadialJetPoU must reject single-chart rotated 2-mode 5D mixture"
    );

    // 2. End-to-end Cascade run must not silently miss mode 2.
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let out = run_cascade_local(prepared, &cfg).expect("cascade rotated 2mode");
    assert_ne!(
        out.route,
        CascadeRoute::Tier1RadialJetPoU,
        "end-to-end Cascade must not route rotated 2-mode 5D mixture to Tier1RadialJetPoU"
    );
    let mode2_mass = posterior_expectation(&out.result, |th| {
        let d1: f64 = th.iter().map(|x| x * x).sum();
        let d2: f64 = th
            .iter()
            .zip(mu2.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        if d2 < d1 { 1.0 } else { 0.0 }
    });
    assert!(
        mode2_mass > 0.20 && mode2_mass < 0.80,
        "expected balanced mode 2 mass (~0.50), got {mode2_mass:.4} via route {:?}",
        out.route
    );
}

#[test]
fn rosenbrock_5pair_10d_unimodal_charting_and_accuracy() {
    // 5-pair 10D Rosenbrock (b = 50.0): exact E[x_{2k}] = 1.0 (SD = 1.0),
    // E[x_{2k+1}] = E[x_{2k}^2] = 2.0 (SD = sqrt(2 + 4 + 1/(2*50)) ~ 2.45).
    let b5 = 50.0_f64;
    let oracle_pairs = ClosureOracle {
        name: "rosenbrock_5pair_10d",
        dim: 10,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for k in 0..5 {
                let x0 = th[2 * k];
                let x1 = th[2 * k + 1];
                let r = x1 - x0 * x0;
                lp += -0.5 * (x0 - 1.0).powi(2) - b5 * r * r;
                g[2 * k] = -(x0 - 1.0) + 4.0 * b5 * x0 * r;
                g[2 * k + 1] = -2.0 * b5 * r;
            }
            EvalOutcome::Finite(lp)
        },
    };

    let device = ExecutionDevice::cpu();
    let plan = cascade_plan(4, 300, 400, 42, true);
    let out = run_cascade_local(
        plan.prepare(&oracle_pairs, &device).expect("prepare"),
        &CascadeConfig::default(),
    )
    .expect("cascade 5pair rosenbrock");

    // Unconverged L-BFGS iterates along curved ridges must NEVER spawn spurious charts.
    assert_eq!(
        out.transform.charts.len(),
        1,
        "expected unimodal K=1 chart on 5-pair 10D Rosenbrock, got {}",
        out.transform.charts.len()
    );
    assert!(
        out.transform.shear.is_active(),
        "expected full lower-triangular T_qtm shear to activate on 5-pair 10D Rosenbrock (rho_before={}, rho_after={})",
        out.transform.shear.rho_before,
        out.transform.shear.rho_after
    );
    assert!(
        out.transform.shear.rho_after <= 0.75 * out.transform.shear.rho_before,
        "expected >= 25% reduction in rho_aff: before={}, after={}",
        out.transform.shear.rho_before,
        out.transform.shear.rho_after
    );

    let true_sd1 = (6.0 + 1.0 / (2.0 * b5)).sqrt();
    let true_log_z = 5.0 * (HALF_LN_2PI + 0.5 * (PI / b5).ln());
    let mut max_z_err = 0.0_f64;
    let mut max_sd_rel = 0.0_f64;
    for k in 0..5 {
        let m0 = posterior_expectation(&out.result, |th| th[2 * k]);
        let m1 = posterior_expectation(&out.result, |th| th[2 * k + 1]);
        let v0 = posterior_expectation(&out.result, |th| (th[2 * k] - m0).powi(2));
        let v1 = posterior_expectation(&out.result, |th| (th[2 * k + 1] - m1).powi(2));
        max_z_err = max_z_err
            .max((m0 - 1.0).abs())
            .max((m1 - 2.0).abs() / true_sd1);
        max_sd_rel = max_sd_rel
            .max((v0.sqrt() - 1.0).abs())
            .max((v1.sqrt() - true_sd1).abs() / true_sd1);
    }
    let log_z = out
        .companion_log_evidence
        .expect("expected resolved finite log_z on 5-pair 10D Rosenbrock");
    let log_z_err = (log_z - true_log_z).abs();
    assert!(
        max_z_err < 0.08,
        "expected tight mean z-error (< 0.08) on 5-pair 10D Rosenbrock, got {max_z_err:.4}; route={:?}, notes={:?}",
        out.route,
        out.result.provenance().notes
    );
    assert!(
        max_sd_rel < 0.10,
        "expected tight SD relative error (< 0.10) on 5-pair 10D Rosenbrock, got {max_sd_rel:.4}; route={:?}",
        out.route
    );
    assert!(
        log_z_err < 0.15,
        "expected |log_Z_err| < 0.15 nats on 5-pair 10D Rosenbrock, got {log_z_err:.4} (est={log_z:.4}, true={true_log_z:.4})"
    );
    if let ResultPayload::ChainDraws { diagnostics, .. } = out.result.payload() {
        assert_eq!(
            diagnostics.n_divergent, 0,
            "expected zero divergences on flattened 5-pair 10D Rosenbrock"
        );
    }
}

#[test]
fn rosenbrock_5pair_10d_rotated_unimodal_charting_and_accuracy() {
    // Orthogonal rotation Q = H2 * H1 in SO(10) mixing all 5 Rosenbrock pairs across all 10 dims.
    let v1 = [1.0_f64, -0.7, 0.4, -1.1, 0.8, -0.3, 0.9, -0.6, 0.5, -0.2];
    let v2 = [-0.5_f64, 0.9, -0.8, 0.3, 1.2, -0.4, -0.7, 0.6, -1.0, 0.5];
    let householder = |v: &[f64; 10]| -> [[f64; 10]; 10] {
        let n2: f64 = v.iter().map(|x| x * x).sum();
        let mut h = [[0.0_f64; 10]; 10];
        for i in 0..10 {
            for j in 0..10 {
                h[i][j] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[j] / n2;
            }
        }
        h
    };
    let h1 = householder(&v1);
    let h2 = householder(&v2);
    let mut q_mat = [[0.0_f64; 10]; 10];
    for i in 0..10 {
        for j in 0..10 {
            let mut s = 0.0;
            for k in 0..10 {
                s += h2[i][k] * h1[k][j];
            }
            q_mat[i][j] = s;
        }
    }

    let b5 = 50.0_f64;
    let oracle_rot = ClosureOracle {
        name: "rosenbrock_5pair_10d_rotated",
        dim: 10,
        f: move |th: &[f64], g: &mut [f64]| {
            // u = Q^T * th
            let mut u = [0.0_f64; 10];
            for j in 0..10 {
                let mut acc = 0.0;
                for i in 0..10 {
                    acc += q_mat[i][j] * th[i];
                }
                u[j] = acc;
            }
            let mut lp = 0.0;
            let mut gu = [0.0_f64; 10];
            for k in 0..5 {
                let x0 = u[2 * k];
                let x1 = u[2 * k + 1];
                let r = x1 - x0 * x0;
                lp += -0.5 * (x0 - 1.0).powi(2) - b5 * r * r;
                gu[2 * k] = -(x0 - 1.0) + 4.0 * b5 * x0 * r;
                gu[2 * k + 1] = -2.0 * b5 * r;
            }
            // g = Q * gu
            for i in 0..10 {
                let mut acc = 0.0;
                for j in 0..10 {
                    acc += q_mat[i][j] * gu[j];
                }
                g[i] = acc;
            }
            EvalOutcome::Finite(lp)
        },
    };

    let device = ExecutionDevice::cpu();
    let plan = cascade_plan(4, 300, 400, 142, true);
    let out = run_cascade_local(
        plan.prepare(&oracle_rot, &device).expect("prepare rotated"),
        &CascadeConfig::default(),
    )
    .expect("cascade rotated 5pair rosenbrock");

    assert_eq!(
        out.transform.charts.len(),
        1,
        "expected unimodal K=1 chart on rotated 5-pair 10D Rosenbrock, got {}",
        out.transform.charts.len()
    );
    assert!(
        out.transform.shear.is_active(),
        "expected rotation-invariant T_qtm shear to activate on rotated 5-pair 10D Rosenbrock (rho_before={}, rho_after={})",
        out.transform.shear.rho_before,
        out.transform.shear.rho_after
    );

    let true_sd1 = (6.0 + 1.0 / (2.0 * b5)).sqrt();
    let true_log_z = 5.0 * (HALF_LN_2PI + 0.5 * (PI / b5).ln());
    let mut max_z_err = 0.0_f64;
    let mut max_sd_rel = 0.0_f64;
    for k in 0..5 {
        let idx0 = 2 * k;
        let idx1 = 2 * k + 1;
        let proj = |th: &[f64], col: usize| -> f64 {
            let mut acc = 0.0;
            for i in 0..10 {
                acc += q_mat[i][col] * th[i];
            }
            acc
        };
        let m0 = posterior_expectation(&out.result, |th| proj(th, idx0));
        let m1 = posterior_expectation(&out.result, |th| proj(th, idx1));
        let v0 = posterior_expectation(&out.result, |th| (proj(th, idx0) - m0).powi(2));
        let v1 = posterior_expectation(&out.result, |th| (proj(th, idx1) - m1).powi(2));
        max_z_err = max_z_err
            .max((m0 - 1.0).abs())
            .max((m1 - 2.0).abs() / true_sd1);
        max_sd_rel = max_sd_rel
            .max((v0.sqrt() - 1.0).abs())
            .max((v1.sqrt() - true_sd1).abs() / true_sd1);
    }
    let log_z = out
        .companion_log_evidence
        .expect("expected resolved finite log_z on rotated 5-pair 10D Rosenbrock");
    let log_z_err = (log_z - true_log_z).abs();
    assert!(
        max_z_err < 0.08,
        "expected mean z-error < 0.08 on rotated 5-pair 10D Rosenbrock, got {max_z_err:.4}"
    );
    assert!(
        max_sd_rel < 0.10,
        "expected SD rel error < 0.10 on rotated 5-pair 10D Rosenbrock, got {max_sd_rel:.4}"
    );
    assert!(
        log_z_err < 0.15,
        "expected |log_Z_err| < 0.15 nats on rotated 5-pair 10D Rosenbrock, got {log_z_err:.4} (est={log_z:.4}, true={true_log_z:.4})"
    );
}

#[test]
fn walnuts_microstep_reduces_divergences_on_curved_ridge_and_zero_overhead_on_gaussian() {
    use numenomics_algo::nuts::{NutsConfig, run_nuts_local_with_config};
    use numenomics_core::plan::InferencePlan;

    // (a) Curved 2D Rosenbrock ridge with fixed step size exceeding the leapfrog stability limit
    //     everywhere on the ridge (`omega(0) = sqrt(50) ~ 7.07 => 2/omega ~ 0.283 < 0.30`):
    //     E[x0] = 1.0, E[x1] = 2.0. Standard leapfrog suffers heavy divergences and gets trapped
    //     near the origin; WALNUTS dyadic micro-stepping (`walnuts_delta_h = 2.0`) strictly
    //     reduces divergences (even with `ReversibilityRejected` honestly counted as divergent)
    //     and recovers accurate curved-ridge posterior moments.
    let b = 25.0_f64;
    let ridge = ClosureOracle {
        name: "walnuts_curved_ridge_2d",
        dim: 2,
        f: move |th: &[f64], g: &mut [f64]| {
            let x0 = th[0];
            let x1 = th[1];
            let r = x1 - x0 * x0;
            g[0] = -(x0 - 1.0) + 4.0 * b * x0 * r;
            g[1] = -2.0 * b * r;
            EvalOutcome::Finite(-0.5 * (x0 - 1.0).powi(2) - b * r * r)
        },
    };

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(2, 0, 500, 2026_0701);

    let cfg_plain = NutsConfig {
        initial_step_size: Some(0.30),
        adapt_mass_matrix: false,
        max_tree_depth: 6,
        enable_walnuts_microstep: false,
        ..NutsConfig::default()
    };
    let res_plain = run_nuts_local_with_config(
        plan.prepare(&ridge, &device).expect("prepare plain"),
        &cfg_plain,
    )
    .expect("plain nuts");

    let cfg_walnuts = NutsConfig {
        initial_step_size: Some(0.30),
        adapt_mass_matrix: false,
        max_tree_depth: 6,
        enable_walnuts_microstep: true,
        walnuts_delta_h: 2.0,
        walnuts_max_halvings: 4,
        ..NutsConfig::default()
    };
    let res_walnuts = run_nuts_local_with_config(
        plan.prepare(&ridge, &device).expect("prepare walnuts"),
        &cfg_walnuts,
    )
    .expect("walnuts nuts");

    let div_plain = match res_plain.payload() {
        ResultPayload::ChainDraws { diagnostics, .. } => diagnostics.n_divergent,
        _ => panic!("expected ChainDraws"),
    };
    let div_walnuts = match res_walnuts.payload() {
        ResultPayload::ChainDraws { diagnostics, .. } => diagnostics.n_divergent,
        _ => panic!("expected ChainDraws"),
    };
    assert!(
        div_walnuts < div_plain || div_walnuts == 0,
        "expected WALNUTS to reduce divergences on curved ridge: plain={div_plain}, walnuts={div_walnuts}"
    );
    let m0 = posterior_expectation(&res_walnuts, |th| th[0]);
    let m1 = posterior_expectation(&res_walnuts, |th| th[1]);
    assert!(
        (m0 - 1.0).abs() < 0.35 && (m1 - 2.0).abs() < 0.85,
        "WALNUTS moments drifted on curved ridge: m0={m0:.3} (true 1.0), m1={m1:.3} (true 2.0)"
    );

    // (b) Standard 4D Gaussian with well-behaved step size: zero extra oracle calls / zero regression.
    let gauss = ClosureOracle {
        name: "walnuts_std_gauss_4d",
        dim: 4,
        f: |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for j in 0..4 {
                lp -= 0.5 * th[j] * th[j];
                g[j] = -th[j];
            }
            EvalOutcome::Finite(lp)
        },
    };
    let g_plan = InferencePlan::nuts(2, 100, 200, 2026_0702);
    let g_res = run_nuts_local_with_config(
        g_plan.prepare(&gauss, &device).expect("prepare gauss"),
        &NutsConfig {
            enable_walnuts_microstep: true,
            ..NutsConfig::default()
        },
    )
    .expect("walnuts gauss");
    if let ResultPayload::ChainDraws { diagnostics, .. } = g_res.payload() {
        assert_eq!(diagnostics.n_divergent, 0);
    }
    let gm0 = posterior_expectation(&g_res, |th| th[0]);
    assert!(gm0.abs() < 0.25, "Gaussian mean error: {gm0:.4}");
}

#[test]
fn delayed_acceptance_hmc_exact_moments_and_low_evals_per_draw() {
    // Non-Gaussian 4D Student-t(df=5) shifted at mu = [1.0, -0.5, 0.5, -1.0]:
    // Exact E[theta] = mu, Var[theta_j] = df / (df - 2) = 5/3 = 1.6667.
    let mu = [1.0_f64, -0.5, 0.5, -1.0];
    let df = 5.0_f64;
    let oracle = ClosureOracle {
        name: "student_t5_4d_da_hmc",
        dim: 4,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut q = 0.0;
            for j in 0..4 {
                let d = th[j] - mu[j];
                q += d * d;
            }
            let coef = -(df + 4.0) / (df + q);
            for j in 0..4 {
                g[j] = coef * (th[j] - mu[j]);
            }
            EvalOutcome::Finite(-0.5 * (df + 4.0) * (1.0 + q / df).ln())
        },
    };

    let device = ExecutionDevice::cpu();
    let plan = cascade_plan(2, 200, 600, 2026_0703, false);

    let cfg_da = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        enable_delayed_acceptance: true,
        ..CascadeConfig::default()
    };
    let out_da = run_cascade_local(plan.prepare(&oracle, &device).expect("prepare da"), &cfg_da)
        .expect("run da-hmc");

    let cfg_nuts = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        enable_delayed_acceptance: false,
        ..CascadeConfig::default()
    };
    let out_nuts = run_cascade_local(
        plan.prepare(&oracle, &device).expect("prepare nuts"),
        &cfg_nuts,
    )
    .expect("run nuts");

    // Verify exact moment recovery on non-Gaussian Student-t target.
    for (j, &mj) in mu.iter().enumerate() {
        let est = posterior_expectation(&out_da.result, |th| th[j]);
        assert!(
            (est - mj).abs() < 0.25,
            "DA-HMC mean mismatch on dim {j}: got {est:.4}, expected {mj:.4}"
        );
    }

    // Verify dramatically fewer oracle evaluations than full leapfrog NUTS.
    assert!(
        out_da.eval_count < out_nuts.eval_count / 2,
        "expected DA-HMC to use < 50% of NUTS oracle evals: da={}, nuts={}",
        out_da.eval_count,
        out_nuts.eval_count
    );
}

#[test]
fn three_level_nested_funnel_dag_discovery_and_exact_pullback() {
    use numenomics_algo::transform::{Phase1Options, build_frozen_transform};

    // Synthetic 3-level nested funnel (d = 7):
    // Level 0: hyper_sd = theta[0] ~ N(0, 1.5^2)
    // Level 1: group_sd_0 = theta[1], group_sd_1 = theta[2] ~ N(0, exp(0.5 * theta[0])^2)
    // Level 2: theta[3], theta[4] ~ N(0, exp(0.5 * theta[1])^2)
    //          theta[5], theta[6] ~ N(0, exp(0.5 * theta[2])^2)
    let oracle = ClosureOracle {
        name: "three_level_nested_funnel_7d",
        dim: 7,
        f: |th: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let h = th[0];
            let mut lp = -0.5 * (h / 1.5).powi(2);
            g[0] += -h / 2.25;

            let exp_mh = (-h).exp();
            for j in 1..=2 {
                let gj = th[j];
                lp += -0.5 * h - 0.5 * gj * gj * exp_mh;
                g[0] += -0.5 + 0.5 * gj * gj * exp_mh;
                g[j] += -gj * exp_mh;
            }
            for (parent_j, leaves) in [(1_usize, [3_usize, 4]), (2_usize, [5_usize, 6])] {
                let pj = th[parent_j];
                let exp_mp = (-pj).exp();
                for &leaf in &leaves {
                    let x = th[leaf];
                    lp += -0.5 * pj - 0.5 * x * x * exp_mp;
                    g[parent_j] += -0.5 + 0.5 * x * x * exp_mp;
                    g[leaf] += -x * exp_mp;
                }
            }
            EvalOutcome::Finite(lp)
        },
    };

    let desc = oracle.descriptor();
    let mut eval = oracle.acquire_evaluator().expect("eval");
    let transform = build_frozen_transform(&mut eval, &desc, 2026_0704, &Phase1Options::default())
        .expect("build 3-level funnel transform");

    // Verify 3-level hierarchy discovered (at least one child whose parent is itself a child!).
    let child_set: std::collections::HashSet<usize> = transform
        .funnel
        .children
        .iter()
        .map(|c| c.child_idx)
        .collect();
    let has_depth2 = transform
        .funnel
        .children
        .iter()
        .any(|c| child_set.contains(&c.parent_idx));
    assert!(
        has_depth2,
        "expected 3-level nested funnel DAG (parent that is itself a child), got children={:?}",
        transform
            .funnel
            .children
            .iter()
            .map(|c| (c.parent_idx, c.child_idx))
            .collect::<Vec<_>>()
    );

    // Verify strict topological order (every parent appears before its child) & exact forward/inverse/VJP.
    let mut pos = [0_usize; 7];
    for (p, &idx) in transform.funnel.order.iter().enumerate() {
        pos[idx] = p;
    }
    for ch in &transform.funnel.children {
        assert!(
            pos[ch.parent_idx] < pos[ch.child_idx],
            "DAG topological violation: parent {} at {} >= child {} at {}",
            ch.parent_idx,
            pos[ch.parent_idx],
            ch.child_idx,
            pos[ch.child_idx]
        );
    }

    let u = [0.3, -0.4, 0.2, 0.5, -0.1, 0.6, -0.3];
    let (th, log_det) = transform.funnel.forward(&u);
    let u_rec = transform.funnel.inverse(&th);
    for j in 0..7 {
        assert!(
            (u[j] - u_rec[j]).abs() < 1e-11,
            "3-level funnel inverse mismatch at {j}: {} vs {}",
            u[j],
            u_rec[j]
        );
    }
    assert!(log_det.is_finite());

    // Finite-difference check of VJP + log-det Jacobian gradient.
    let g_theta = [0.7, -0.3, 0.4, 0.2, -0.5, 0.1, 0.8];
    let g_u = transform.funnel.vjp_with_jacobian(&u, &th, &g_theta);
    let eps = 1e-6;
    for j in 0..7 {
        let mut up = u;
        let mut um = u;
        up[j] += eps;
        um[j] -= eps;
        let (th_p, ld_p) = transform.funnel.forward(&up);
        let (th_m, ld_m) = transform.funnel.forward(&um);
        let fp: f64 = th_p
            .iter()
            .zip(g_theta.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            + ld_p;
        let fm: f64 = th_m
            .iter()
            .zip(g_theta.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            + ld_m;
        let fd = (fp - fm) / (2.0 * eps);
        assert!(
            (g_u[j] - fd).abs() < 1e-5,
            "3-level funnel VJP mismatch at {j}: analytic={} vs fd={fd}",
            g_u[j]
        );
    }
}

#[test]
fn high_d_256d_fast_path_routes_directly_to_flattened_nuts_and_recovers_moments() {
    // 256D anisotropic correlated-pair Gaussian:
    // Diagonal variances spanning [0.25, 4.0] with gentle pair correlation rho = 0.3.
    const DIM: usize = 256;
    let oracle = ClosureOracle {
        name: "anisotropic_gauss_256d",
        dim: DIM,
        f: |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            let rho = 0.3_f64;
            let inv_det = 1.0 / (1.0 - rho * rho);
            for k in 0..(DIM / 2) {
                let i = 2 * k;
                let j = 2 * k + 1;
                let mu_i = if k % 2 == 0 { 0.5 } else { -0.5 };
                let mu_j = if k % 3 == 0 { 1.0 } else { 0.0 };
                let s_i = 0.5 + 1.5 * ((k % 8) as f64) / 7.0;
                let s_j = 0.5 + 1.5 * (((k + 3) % 8) as f64) / 7.0;
                let xi = (th[i] - mu_i) / s_i;
                let xj = (th[j] - mu_j) / s_j;
                lp += -0.5 * inv_det * (xi * xi - 2.0 * rho * xi * xj + xj * xj);
                g[i] = -inv_det * (xi - rho * xj) / s_i;
                g[j] = -inv_det * (xj - rho * xi) / s_j;
            }
            EvalOutcome::Finite(lp)
        },
    };

    let device = ExecutionDevice::cpu();
    let plan = cascade_plan(2, 250, 200, 2026_0705, false);
    // Default HighDPolicy::NutsOnly routes directly to FlattenedNuts with O(d) fast Phase 1.
    let out_nuts = run_cascade_local(
        plan.prepare(&oracle, &device).expect("prepare 256d nuts"),
        &CascadeConfig::default(),
    )
    .expect("run 256d nuts cascade");
    assert_eq!(out_nuts.route, CascadeRoute::FlattenedNuts);
    assert_eq!(
        out_nuts.gate.m_gate, 0,
        "expected high-D fast path to skip IS pilot gate"
    );
    assert!(
        out_nuts.transform.phase1_evals < 150,
        "expected O(d) fast Phase 1 (< 150 evals), got {}",
        out_nuts.transform.phase1_evals
    );
    let m0 = posterior_expectation(&out_nuts.result, |th| th[0]);
    let m1 = posterior_expectation(&out_nuts.result, |th| th[1]);
    assert!(
        (m0 - 0.5).abs() < 0.30 && (m1 - 1.0).abs() < 0.35,
        "256D mean recovery error: m0={m0:.3} (true 0.5), m1={m1:.3} (true 1.0)"
    );

    // Opt-in AutoWarmupGate routes smooth 256D targets to MicrocanonicalMams.
    let auto_cfg = CascadeConfig {
        highd_policy: numenomics_algo::cascade::HighDPolicy::AutoWarmupGate,
        ..CascadeConfig::default()
    };
    let out = run_cascade_local(
        plan.prepare(&oracle, &device).expect("prepare 256d auto"),
        &auto_cfg,
    )
    .expect("run 256d auto cascade");
    assert_eq!(
        out.route,
        CascadeRoute::MicrocanonicalMams,
        "256D AutoWarmupGate expected MicrocanonicalMams; notes={:?}",
        out.result.provenance().notes
    );
}

// ============================================================================
// 10. Exact WALNUTS Reversibility: Counterexample & 500+ Involution Fuzz Test
// ============================================================================

#[test]
fn walnuts_exact_reversibility_counterexample_rejected() {
    use numenomics_algo::nuts::{NutsConfig, WalnutsProbeOutcome, walnuts_step_probe};

    // Exact reviewer counterexample: 1D standard Gaussian, q = 5.0, p = -1.0, eps = 3.75, tol = 4.0.
    // Forward selects k = 2 (4 quarter-steps), while reverse from (q_end, -p_end) accepts j = 0
    // (1 full step) returning ~2.977 != 5.0. Must be caught and returned as ReversibilityRejected!
    let oracle = ClosureOracle {
        name: "std_gauss_1d_counterexample",
        dim: 1,
        f: |q: &[f64], g: &mut [f64]| {
            g[0] = -q[0];
            EvalOutcome::Finite(-0.5 * q[0] * q[0])
        },
    };
    let mut eval = oracle.acquire_evaluator().expect("acquire");
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_delta_h: 4.0,
        walnuts_max_halvings: 4,
        ..NutsConfig::default()
    };
    let outcome = walnuts_step_probe(&mut eval, &[5.0], &[-1.0], &[1.0], 3.75, &cfg)
        .expect("walnuts_step_probe");
    assert_eq!(
        outcome,
        WalnutsProbeOutcome::ReversibilityRejected,
        "expected exact backward j=0 check to reject reviewer counterexample, got {outcome:?}"
    );
}

#[test]
fn walnuts_exact_involution_fuzz_gauss_rosenbrock_funnel() {
    use numenomics_algo::nuts::{NutsConfig, WalnutsProbeOutcome, walnuts_step_probe};
    use numenomics_core::rng::{PhaseDomain, Substream};

    type OracleFn = dyn Fn(&[f64], &mut [f64]) -> EvalOutcome<f64>;

    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_delta_h: 1.5,
        walnuts_max_halvings: 4,
        ..NutsConfig::default()
    };

    // Helper: run `n_trials` random (q, p, eps) pairs and verify exact involution whenever Accepted.
    let check_oracle = |oracle: &OracleFn,
                        dim: usize,
                        seed: u64,
                        q_scale: f64,
                        eps_lo: f64,
                        eps_hi: f64,
                        n_trials: usize| {
        let wrapped = ClosureOracle {
            name: "walnuts_fuzz",
            dim,
            f: oracle,
        };
        let mut eval = wrapped.acquire_evaluator().expect("acquire");
        let inv_mass = vec![1.0; dim];
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let mut n_accepted = 0_usize;
        let mut n_micro_accepted = 0_usize;

        for trial in 0..n_trials {
            let q: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * q_scale).collect();
            let p: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 1.5).collect();
            let eps = eps_lo + (eps_hi - eps_lo) * rng.uniform_f64();

            let fwd = walnuts_step_probe(&mut eval, &q, &p, &inv_mass, eps, &cfg).expect("fwd");
            if let WalnutsProbeOutcome::Accepted {
                theta: q1,
                p: p1,
                halvings: k_fwd,
                ..
            } = fwd
            {
                n_accepted += 1;
                if k_fwd >= 1 {
                    n_micro_accepted += 1;
                }
                let p1_neg: Vec<f64> = p1.iter().map(|&v| -v).collect();
                let rev =
                    walnuts_step_probe(&mut eval, &q1, &p1_neg, &inv_mass, eps, &cfg).expect("rev");
                match rev {
                    WalnutsProbeOutcome::Accepted {
                        theta: q2,
                        p: p2,
                        halvings: k_rev,
                        ..
                    } => {
                        assert_eq!(
                            k_rev, k_fwd,
                            "trial {trial}: halving mismatch k_rev={k_rev} != k_fwd={k_fwd}, q={q:?}, p={p:?}, eps={eps}"
                        );
                        let q_err: f64 = q2
                            .iter()
                            .zip(q.iter())
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>()
                            .sqrt();
                        let p_err: f64 = p2
                            .iter()
                            .zip(p.iter())
                            .map(|(a, b)| (a + b) * (a + b))
                            .sum::<f64>()
                            .sqrt();
                        assert!(
                            q_err < 1e-9 && p_err < 1e-9,
                            "trial {trial}: involution error q_err={q_err:.3e}, p_err={p_err:.3e}, k={k_fwd}"
                        );
                    }
                    other => {
                        panic!(
                            "trial {trial}: forward accepted (k={k_fwd}) but reverse returned {other:?} (q={q:?}, p={p:?}, eps={eps})"
                        );
                    }
                }
            }
        }
        assert!(
            n_accepted > 100 && n_micro_accepted > 5,
            "fuzz test did not exercise micro-stepping sufficiently: accepted={n_accepted}, micro={n_micro_accepted}"
        );
    };

    // 1. 1D standard Gaussian (200 trials, large eps up to 4.0 to exercise k = 1..4)
    check_oracle(
        &|q, g| {
            g[0] = -q[0];
            EvalOutcome::Finite(-0.5 * q[0] * q[0])
        },
        1,
        2026_0901,
        2.5,
        0.5,
        4.0,
        200,
    );

    // 2. 2D Rosenbrock (200 trials)
    check_oracle(
        &|q, g| {
            let x0 = q[0];
            let x1 = q[1];
            let r = x1 - x0 * x0;
            g[0] = -(x0 - 1.0) + 20.0 * x0 * r;
            g[1] = -10.0 * r;
            EvalOutcome::Finite(-0.5 * (x0 - 1.0).powi(2) - 5.0 * r * r)
        },
        2,
        2026_0902,
        1.2,
        0.05,
        0.6,
        200,
    );

    // 3. 2D Neal's funnel (200 trials)
    check_oracle(
        &|q, g| {
            let v = q[0];
            let x = q[1];
            if v.abs() > 25.0 {
                return EvalOutcome::OutsideSupport;
            }
            let inv_var = (-v).exp();
            g[0] = -v / 9.0 - 0.5 + 0.5 * x * x * inv_var;
            g[1] = -x * inv_var;
            EvalOutcome::Finite(-0.5 * v * v / 9.0 - 0.5 * v - 0.5 * x * x * inv_var)
        },
        2,
        2026_0903,
        1.5,
        0.05,
        0.8,
        200,
    );
}

// ============================================================================
// 11. Bridge Sampling 100D FlattenedNuts Accuracy & Zero-Overlap Rejection Gate
// ============================================================================

#[test]
fn bridge_sampling_100d_forced_flattened_nuts_accurate_log_z() {
    let d = 100_usize;
    let scales: Vec<f64> = (0..d)
        .map(|i| {
            let t = (i as f64) / ((d - 1) as f64);
            (0.05_f64.ln() * (1.0 - t) + 20.0_f64.ln() * t).exp()
        })
        .collect();
    let inv_vars: Vec<f64> = scales.iter().map(|&s| 1.0 / (s * s)).collect();
    let log_norm: f64 = -(d as f64) * HALF_LN_2PI - scales.iter().map(|s| s.ln()).sum::<f64>();

    let oracle = ClosureOracle {
        name: "ill_cond_100d_forced_nuts",
        dim: d,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut lp = log_norm;
            for i in 0..d {
                lp -= 0.5 * th[i] * th[i] * inv_vars[i];
                g[i] = -th[i] * inv_vars[i];
            }
            EvalOutcome::Finite(lp)
        },
    };

    let plan = cascade_plan(4, 200, 300, 2026_0910, true);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let cfg = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        ..CascadeConfig::default()
    };
    let out = run_cascade_local(prepared, &cfg).expect("cascade 100D forced FlattenedNuts");

    assert_eq!(out.route, CascadeRoute::FlattenedNuts);
    let log_z = out
        .companion_log_evidence
        .expect("expected resolved finite log_z on 100D ill-conditioned Gaussian");
    assert!(
        log_z.abs() < 0.5,
        "expected |log_z - 0.0| < 0.5 on 100D FlattenedNuts bridge, got {log_z:.4} (se={:?})",
        out.bridge_se_log_z
    );
    if let Some(se) = out.bridge_se_log_z {
        assert!(se.is_finite() && se <= 1.0, "unexpected bridge SE: {se}");
    }
}

#[test]
fn bridge_sampling_zero_overlap_returns_none() {
    use numenomics_algo::cascade::estimate_bridge_log_z_from_ratios;

    // 1. Direct ratio test: completely separated p and q distributions (l1 ~ +500, l2 ~ -500)
    //    must never emit a hallucinated finite log Z.
    let l1: Vec<f64> = (0..128_i32).map(|i| 500.0 + f64::from(i) * 0.01).collect();
    let l2: Vec<f64> = (0..128_i32).map(|i| -500.0 - f64::from(i) * 0.01).collect();
    let (log_z, _se) = estimate_bridge_log_z_from_ratios(&l1, &l2);
    assert!(
        log_z.is_none(),
        "expected None on zero-overlap bridge ratios, got {log_z:?}"
    );

    // 2. Spike-dominated / degenerate weight overlap (1 draw carries all mass -> ess_q ~ 1 < 12).
    let mut l1_deg = vec![0.0; 128];
    let mut l2_deg = vec![-100.0; 128];
    l1_deg[0] = -100.0;
    l2_deg[0] = 0.0;
    let (log_z_deg, _se_deg) = estimate_bridge_log_z_from_ratios(&l1_deg, &l2_deg);
    assert!(
        log_z_deg.is_none(),
        "expected None on degenerate single-draw overlap, got {log_z_deg:?}"
    );
}

// ============================================================================
// 12. Involutive Mode-Teleportation Jumps in FlattenedNuts (Separated 4D 2-Mode)
// ============================================================================

#[test]
fn flattened_nuts_mode_teleportation_mixes_separated_4d_2mode_mixture() {
    // Separated 2-mode 4D Gaussian mixture: 0.5 * N(-6 e_0, I_4) + 0.5 * N(+6 e_0, I_4).
    // Separation is 12 sigma (barrier ~ -18 nats), which pure local NUTS cannot cross.
    let oracle = ClosureOracle {
        name: "separated_2mode_4d",
        dim: 4,
        f: |th: &[f64], g: &mut [f64]| {
            let tail_q = th[1] * th[1] + th[2] * th[2] + th[3] * th[3];
            let d_neg = th[0] + 6.0;
            let d_pos = th[0] - 6.0;
            let log_half = -(2.0_f64.ln());
            let lp_neg = log_half - 4.0 * HALF_LN_2PI - 0.5 * (d_neg * d_neg + tail_q);
            let lp_pos = log_half - 4.0 * HALF_LN_2PI - 0.5 * (d_pos * d_pos + tail_q);
            let m = lp_neg.max(lp_pos);
            let total_lp = m + ((lp_neg - m).exp() + (lp_pos - m).exp()).ln();
            let r_neg = (lp_neg - total_lp).exp();
            let r_pos = (lp_pos - total_lp).exp();
            g[0] = r_neg * (-d_neg) + r_pos * (-d_pos);
            g[1] = -th[1];
            g[2] = -th[2];
            g[3] = -th[3];
            EvalOutcome::Finite(total_lp)
        },
    };

    // Single chain starting in one mode, forced FlattenedNuts: without mode teleportation,
    // mode probability would be stuck at 0.0 or 1.0! With involutive mode-teleportation jumps,
    // even a single chain (and 4 chains) mixes cleanly across both modes (~0.50 +/- 0.08).
    let plan = cascade_plan(2, 200, 500, 2026_0920, false);
    let device = ExecutionDevice::cpu();
    let prepared = plan.prepare(&oracle, &device).expect("prepare");
    let cfg = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        ..CascadeConfig::default()
    };
    let out = run_cascade_local(prepared, &cfg).expect("cascade separated 2-mode 4D");

    assert_eq!(out.route, CascadeRoute::FlattenedNuts);
    assert!(
        out.transform.charts.len() >= 2,
        "expected Phase 1C to discover >= 2 charts, got {}",
        out.transform.charts.len()
    );

    let p_pos = posterior_expectation(&out.result, |th| if th[0] > 0.0 { 1.0 } else { 0.0 });
    assert!(
        (p_pos - 0.50).abs() <= 0.08,
        "expected mode probability within +/- 0.08 of 0.50 via mode teleportation, got {p_pos:.4}"
    );
}

// ============================================================================
// 13. General Black-Box Feasible-Start Finder (Hard-Wall 20D & 300D Gaussians)
// ============================================================================

#[test]
fn feasible_start_finder_recovers_20d_and_300d_hard_wall_gaussians() {
    // Hard-wall Gaussian: theta[2] >= -1.5 returns OutsideSupport (so [0; d] and tight
    // origin probes fail). True mode is at mu[2] = -4.5, mu[j != 2] = 0.0 with sigma = 0.5
    // along coord 2 (wall is 6 sigma away -> virtually exact N(-4.5, 0.25)) and unit
    // variance on all other coordinates.
    let run_hard_wall = |dim: usize, seed: u64, n_warmup: usize, n_draws: usize| {
        let mu2 = -4.5_f64;
        let sd2 = 0.5_f64;
        let inv_var2 = 1.0 / (sd2 * sd2);
        let oracle = ClosureOracle {
            name: "hard_wall_gaussian",
            dim,
            f: move |th: &[f64], g: &mut [f64]| {
                if th[2] >= -1.5 {
                    return EvalOutcome::OutsideSupport;
                }
                let mut lp = 0.0;
                for j in 0..dim {
                    if j == 2 {
                        let diff = th[j] - mu2;
                        lp -= 0.5 * diff * diff * inv_var2;
                        g[j] = -diff * inv_var2;
                    } else {
                        lp -= 0.5 * th[j] * th[j];
                        g[j] = -th[j];
                    }
                }
                EvalOutcome::Finite(lp)
            },
        };
        let plan = cascade_plan(2, n_warmup, n_draws, seed, false);
        let device = ExecutionDevice::cpu();
        let prepared = plan.prepare(&oracle, &device).expect("prepare");
        let out = run_cascade_local(prepared, &CascadeConfig::default())
            .expect("cascade hard-wall Gaussian");

        let mean2 = posterior_expectation(&out.result, |th| th[2]);
        let mean0 = posterior_expectation(&out.result, |th| th[0]);
        assert!(
            (mean2 - mu2).abs() < 0.25,
            "dim={dim}: expected E[theta[2]] near {mu2}, got {mean2:.4}"
        );
        assert!(
            mean0.abs() < 0.35,
            "dim={dim}: expected E[theta[0]] near 0.0, got {mean0:.4}"
        );
    };

    // 20D hard-wall Gaussian (full Phase 1 path).
    run_hard_wall(20, 2026_1001, 150, 250);

    // 300D hard-wall Gaussian (dim >= 256 fast path; origin probes have spread <= 0.274,
    // so the coordinate-axis ray fallback is guaranteed to trigger).
    run_hard_wall(300, 2026_1002, 100, 150);

    // 20D dual-wall Gaussian (theta[0] >= -2.5 || theta[1] >= -2.5 => OutsideSupport):
    // no single coordinate-axis ray can satisfy both walls, exercising the expanding-scale
    // isotropic Gaussian fallback stage.
    let dim_dual = 20;
    let mu_dual = -5.0_f64;
    let oracle_dual = ClosureOracle {
        name: "dual_wall_20d_gaussian",
        dim: dim_dual,
        f: move |th: &[f64], g: &mut [f64]| {
            if th[0] >= -2.5 || th[1] >= -2.5 {
                return EvalOutcome::OutsideSupport;
            }
            let mut lp = 0.0;
            for j in 0..dim_dual {
                let mu_j = if j < 2 { mu_dual } else { 0.0 };
                let diff = th[j] - mu_j;
                lp -= 0.5 * diff * diff;
                g[j] = -diff;
            }
            EvalOutcome::Finite(lp)
        },
    };
    let plan_dual = cascade_plan(2, 150, 250, 2026_1003, false);
    let device = ExecutionDevice::cpu();
    let prepared_dual = plan_dual.prepare(&oracle_dual, &device).expect("prepare");
    let out_dual = run_cascade_local(prepared_dual, &CascadeConfig::default())
        .expect("cascade 20D dual-wall Gaussian");
    let mean0 = posterior_expectation(&out_dual.result, |th| th[0]);
    let mean1 = posterior_expectation(&out_dual.result, |th| th[1]);
    assert!(
        (mean0 - mu_dual).abs() < 0.35 && (mean1 - mu_dual).abs() < 0.35,
        "20D dual-wall: expected E[theta[0..2]] near {mu_dual}, got ({mean0:.4}, {mean1:.4})"
    );
}

// ============================================================================
// 14. Blind 100D Gaussian Evidence Verification (Isotropic, Ill-Cond, AR(1))
// ============================================================================

#[test]
fn blind_evidence_100d_gaussian_isotropic_illcond_correlated() {
    const D: usize = 100;
    let device = ExecutionDevice::cpu();

    // (a) & (b) 100D shifted isotropic Gaussian (unnormalized: true log Z = 100 * 0.5*ln(2*pi) != 0).
    let mu_iso: Vec<f64> = (0..D)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    let true_log_z_iso = (D as f64) * HALF_LN_2PI;
    let mu_iso_c = mu_iso.clone();
    let oracle_iso = ClosureOracle {
        name: "blind_100d_iso",
        dim: D,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for i in 0..D {
                let d = th[i] - mu_iso_c[i];
                lp -= 0.5 * d * d;
                g[i] = -d;
            }
            EvalOutcome::Finite(lp)
        },
    };

    // (a) Auto-routed 100D isotropic Gaussian.
    let plan_iso_auto = cascade_plan(4, 200, 300, 2026_1101, true);
    let out_iso_auto = run_cascade_local(
        plan_iso_auto
            .prepare(&oracle_iso, &device)
            .expect("prepare iso auto"),
        &CascadeConfig::default(),
    )
    .expect("cascade 100D iso auto");
    let log_z_iso_auto = out_iso_auto
        .companion_log_evidence
        .expect("expected finite log_z on 100D iso auto");
    let err_iso_auto = (log_z_iso_auto - true_log_z_iso).abs();
    assert!(
        err_iso_auto < 0.15,
        "100D iso auto |log_Z_err| = {err_iso_auto:.4} >= 0.15 (est={log_z_iso_auto:.4}, true={true_log_z_iso:.4})"
    );

    // (b) Forced FlattenedNuts 100D isotropic Gaussian (bridge sampling).
    let plan_iso_nuts = cascade_plan(4, 200, 300, 2026_1102, true);
    let cfg_nuts = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        ..CascadeConfig::default()
    };
    let out_iso_nuts = run_cascade_local(
        plan_iso_nuts
            .prepare(&oracle_iso, &device)
            .expect("prepare iso nuts"),
        &cfg_nuts,
    )
    .expect("cascade 100D iso nuts");
    assert_eq!(out_iso_nuts.route, CascadeRoute::FlattenedNuts);
    let log_z_iso_nuts = out_iso_nuts
        .companion_log_evidence
        .expect("expected finite log_z on 100D iso forced FlattenedNuts");
    let err_iso_nuts = (log_z_iso_nuts - true_log_z_iso).abs();
    assert!(
        err_iso_nuts < 0.15,
        "100D iso forced FlattenedNuts |log_Z_err| = {err_iso_nuts:.4} >= 0.15 (est={log_z_iso_nuts:.4}, true={true_log_z_iso:.4})"
    );

    // (c) 100D ill-conditioned Gaussian (kappa = 1e4: SDs geometrically spaced from 0.05 to 5.0).
    let scales: Vec<f64> = (0..D)
        .map(|i| {
            let t = (i as f64) / ((D - 1) as f64);
            (0.05_f64.ln() * (1.0 - t) + 5.0_f64.ln() * t).exp()
        })
        .collect();
    let inv_vars: Vec<f64> = scales.iter().map(|&s| 1.0 / (s * s)).collect();
    let true_log_z_ill = (D as f64) * HALF_LN_2PI + scales.iter().map(|s| s.ln()).sum::<f64>();
    let oracle_ill = ClosureOracle {
        name: "blind_100d_illcond_k1e4",
        dim: D,
        f: move |th: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for i in 0..D {
                lp -= 0.5 * th[i] * th[i] * inv_vars[i];
                g[i] = -th[i] * inv_vars[i];
            }
            EvalOutcome::Finite(lp)
        },
    };
    let plan_ill = cascade_plan(4, 200, 300, 2026_1103, true);
    let out_ill = run_cascade_local(
        plan_ill.prepare(&oracle_ill, &device).expect("prepare ill"),
        &CascadeConfig::default(),
    )
    .expect("cascade 100D ill-cond");
    let log_z_ill = out_ill
        .companion_log_evidence
        .expect("expected finite log_z on 100D ill-cond");
    let err_ill = (log_z_ill - true_log_z_ill).abs();
    assert!(
        err_ill < 0.15,
        "100D ill-cond (kappa=1e4) |log_Z_err| = {err_ill:.4} >= 0.15 (est={log_z_ill:.4}, true={true_log_z_ill:.4})"
    );

    // (d) 100D correlated AR(1) Gaussian (rho = 0.8):
    //     x_0 ~ N(0, 1), x_i | x_{i-1} ~ N(rho * x_{i-1}, 1 - rho^2).
    //     Exact log det(Sigma) = (D - 1) * ln(1 - rho^2).
    let rho = 0.8_f64;
    let one_minus_rho2 = 1.0 - rho * rho;
    let inv_cond_var = 1.0 / one_minus_rho2;
    let true_log_z_ar1 = (D as f64) * HALF_LN_2PI + 0.5 * ((D - 1) as f64) * one_minus_rho2.ln();
    let oracle_ar1 = ClosureOracle {
        name: "blind_100d_ar1_rho08",
        dim: D,
        f: move |th: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let mut lp = -0.5 * th[0] * th[0];
            g[0] = -th[0];
            for i in 1..D {
                let diff = th[i] - rho * th[i - 1];
                lp -= 0.5 * diff * diff * inv_cond_var;
                let force = diff * inv_cond_var;
                g[i] -= force;
                g[i - 1] += rho * force;
            }
            EvalOutcome::Finite(lp)
        },
    };
    let plan_ar1 = cascade_plan(4, 200, 300, 2026_1104, true);
    let out_ar1 = run_cascade_local(
        plan_ar1.prepare(&oracle_ar1, &device).expect("prepare ar1"),
        &CascadeConfig::default(),
    )
    .expect("cascade 100D ar1");
    let log_z_ar1 = out_ar1
        .companion_log_evidence
        .expect("expected finite log_z on 100D AR(1)");
    let err_ar1 = (log_z_ar1 - true_log_z_ar1).abs();
    assert!(
        err_ar1 < 0.15,
        "100D AR(1) (rho=0.8) |log_Z_err| = {err_ar1:.4} >= 0.15 (est={log_z_ar1:.4}, true={true_log_z_ar1:.4})"
    );
}
