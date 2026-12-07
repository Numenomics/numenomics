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

use numenomics_algo::cascade::{CascadeConfig, CascadeRoute, DefensiveMixture, run_cascade_local};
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
        coeffs: vec![(1, 0, 0.35)],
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
        matches!(out.transform.affine.op, AffineOperator::Dplr { .. }),
        "expected Lanczos DPLR operator for d = 200, got {:?}",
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
