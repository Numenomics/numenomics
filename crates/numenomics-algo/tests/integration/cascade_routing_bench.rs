//! 8-family synthetic benchmark suite for Numenomics Cascade routing, ESS/s, and accuracy.
//!
//! Families:
//! 1. 8D correlated Gaussian (AR(1), rho = 0.85)
//! 2. 10D Neal's funnel
//! 3. 10D centered Eight Schools (unconstrained `mu, log_tau, theta_1..8`)
//! 4. 4D Student-t (nu = 1.5)
//! 5. 10D 4-mode Gaussian mixture
//! 6. 10D 3-mode Student-t (nu = 4) mixture
//! 7. 10D coupled Rosenbrock (5 banana pairs)
//! 8. 100D ill-conditioned Gaussian (kappa = 400^2)

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::manual_midpoint
)]

use core::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

use numenomics_algo::cascade::{CascadeConfig, run_cascade_parallel};
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::{InferenceResult, ResultPayload};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

type DensityFn = dyn Fn(&[f64], &mut [f64]) -> EvalOutcome<f64> + Send + Sync;

struct BenchOracle {
    name: &'static str,
    dim: usize,
    exact_norm: bool,
    f: Arc<DensityFn>,
}

impl LocalOracle for BenchOracle {
    fn descriptor(&self) -> OracleDescriptor {
        let sem = if self.exact_norm {
            DensitySemantics::exact_lebesgue()
        } else {
            DensitySemantics::unnormalized_lebesgue()
        };
        OracleDescriptor {
            name: self.name.to_owned(),
            dim: self.dim,
            kind: OracleKind::Density(sem),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.dim).map(|i| format!("x_{i}")).collect(),
        }
    }
}

struct BenchEval {
    dim: usize,
    f: Arc<DensityFn>,
    scratch: Vec<f64>,
}

impl DensityEvaluator for BenchEval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        Ok((self.f)(theta, &mut self.scratch))
    }
}

impl GradEvaluator for BenchEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        Ok((self.f)(theta, grad_out))
    }
}

impl DensityOracle for BenchOracle {
    type Evaluator<'a> = BenchEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(BenchEval {
            dim: self.dim,
            f: Arc::clone(&self.f),
            scratch: vec![0.0; self.dim],
        })
    }
}

impl SyncOracle for BenchOracle {
    type WorkerEvaluator = BenchEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(BenchEval {
            dim: self.dim,
            f: Arc::clone(&self.f),
            scratch: vec![0.0; self.dim],
        })
    }
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

fn make_plan(seed: u64, exact_norm: bool) -> InferencePlan {
    InferencePlan {
        method_name: "Numenomics Cascade".to_owned(),
        output_request: if exact_norm {
            OutputRequest::AbsoluteEvidence
        } else {
            OutputRequest::PosteriorDraws
        },
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        execution_precision: ExecutionPrecision::Fp64,
        requires_continuous_lebesgue: true,
        requires_unconstrained_jacobian: true,
        n_chains: 4,
        n_warmup: 400,
        n_draws: 500,
        seed,
    }
}

fn extract_moments_and_ess(res: &InferenceResult) -> (Vec<f64>, Vec<f64>, f64) {
    match res.payload() {
        ResultPayload::ChainDraws { data, diagnostics } => {
            let nd = data.n_draws();
            let nc = data.n_chains();
            let np = data.n_params();
            let buf = data.draws_unconstrained();
            let total = (nd * nc) as f64;
            let mut mean = vec![0.0; np];
            let mut var = vec![0.0; np];
            for p in 0..np {
                let base = p * nd * nc;
                let slice = &buf[base..base + nd * nc];
                let m = slice.iter().sum::<f64>() / total;
                let v = slice.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / total;
                mean[p] = m;
                var[p] = v;
            }
            let min_ess = diagnostics
                .ess_bulk
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::INFINITY, f64::min);
            (mean, var, if min_ess.is_finite() { min_ess } else { 0.0 })
        }
        ResultPayload::WeightedParticles { data, diagnostics } => {
            let n = data.n_particles;
            let d = data.n_params;
            let lse = log_sum_exp(&data.log_weights);
            let mut mean = vec![0.0; d];
            let mut m2 = vec![0.0; d];
            let mut w_sum = 0.0;
            for i in 0..n {
                let lw = data.log_weights[i];
                if !lw.is_finite() {
                    continue;
                }
                let w = (lw - lse).exp();
                w_sum += w;
                let row = &data.particles[i * d..(i + 1) * d];
                for j in 0..d {
                    mean[j] += w * row[j];
                    m2[j] += w * row[j] * row[j];
                }
            }
            let mut var = vec![0.0; d];
            if w_sum > 0.0 {
                for j in 0..d {
                    mean[j] /= w_sum;
                    var[j] = (m2[j] / w_sum - mean[j] * mean[j]).max(0.0);
                }
            }
            (mean, var, diagnostics.ess_is)
        }
        _ => (Vec::new(), Vec::new(), 0.0),
    }
}

struct FamilySpec {
    oracle: BenchOracle,
    true_mean: Vec<f64>,
    true_sd: Vec<f64>,
    has_finite_var: bool,
    true_log_z: Option<f64>,
}

fn build_8_families() -> Vec<FamilySpec> {
    // 1. 8D correlated Gaussian: AR(1) with rho = 0.85, unit marginal variance.
    let f1 = {
        let d = 8_usize;
        let rho = 0.85_f64;
        let omr2 = 1.0 - rho * rho;
        let log_norm = -0.5 * (d as f64) * (2.0 * PI).ln() - 0.5 * ((d - 1) as f64) * omr2.ln();
        let oracle = BenchOracle {
            name: "1_gauss8d_corr",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                g.fill(0.0);
                // x_0 ~ N(0, 1), x_i | x_{i-1} ~ N(rho * x_{i-1}, 1 - rho^2)
                let mut lp = log_norm - 0.5 * x[0] * x[0];
                g[0] = -x[0];
                for i in 1..d {
                    let r = x[i] - rho * x[i - 1];
                    lp -= 0.5 * r * r / omr2;
                    g[i] -= r / omr2;
                    g[i - 1] += rho * r / omr2;
                }
                EvalOutcome::Finite(lp)
            }),
        };
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd: vec![1.0; d],
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    // 2. 10D Neal's funnel: v ~ N(0, 3^2), x_i | v ~ N(0, exp(v))
    let f2 = {
        let d = 10_usize;
        let oracle = BenchOracle {
            name: "2_neal_funnel10d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let v = x[0];
                if !(-30.0..=30.0).contains(&v) {
                    return EvalOutcome::OutsideSupport;
                }
                let inv_var = (-v).exp();
                let mut lp = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * (v * v) / 9.0;
                let mut sum_sq = 0.0;
                for i in 1..d {
                    let xi = x[i];
                    sum_sq += xi * xi;
                    lp += -HALF_LN_2PI - 0.5 * v - 0.5 * xi * xi * inv_var;
                    g[i] = -xi * inv_var;
                }
                g[0] = -v / 9.0 - 0.5 * ((d - 1) as f64) + 0.5 * sum_sq * inv_var;
                EvalOutcome::Finite(lp)
            }),
        };
        let mut true_sd = vec![(0.5 * 9.0_f64).exp().sqrt(); d];
        true_sd[0] = 3.0;
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd,
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    // 3. 10D Centered Eight Schools: (mu, log_tau, theta_1..8)
    let f3 = {
        let y = [28.0_f64, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
        let sigma = [15.0_f64, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
        let oracle = BenchOracle {
            name: "3_eight_schools_cp",
            dim: 10,
            exact_norm: false,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let mu = x[0];
                let log_tau = x[1];
                if !(-20.0..=20.0).contains(&log_tau) {
                    return EvalOutcome::OutsideSupport;
                }
                let tau = log_tau.exp();
                let inv_tau2 = (-2.0 * log_tau).exp();
                // mu ~ N(0, 5^2)
                let mut lp = -0.5 * (mu / 5.0).powi(2);
                let mut g_mu = -mu / 25.0;
                // tau ~ HalfCauchy(0, 5) with Jacobian +log_tau
                let tau_over_5_sq = (tau / 5.0).powi(2);
                lp += -(1.0 + tau_over_5_sq).ln() + log_tau;
                let mut g_lt = -2.0 * tau_over_5_sq / (1.0 + tau_over_5_sq) + 1.0;

                for j in 0..8 {
                    let th = x[2 + j];
                    let diff_m = th - mu;
                    let diff_y = y[j] - th;
                    let inv_s2 = 1.0 / (sigma[j] * sigma[j]);
                    lp += -log_tau
                        - 0.5 * diff_m * diff_m * inv_tau2
                        - 0.5 * diff_y * diff_y * inv_s2;
                    g[2 + j] = -diff_m * inv_tau2 + diff_y * inv_s2;
                    g_mu += diff_m * inv_tau2;
                    g_lt += -1.0 + diff_m * diff_m * inv_tau2;
                }
                g[0] = g_mu;
                g[1] = g_lt;
                EvalOutcome::Finite(lp)
            }),
        };
        // Reference posterior means/sds for centered Eight Schools (mu ~ 4.4, log_tau ~ 1.0)
        FamilySpec {
            oracle,
            true_mean: vec![4.4, 1.0, 6.2, 4.9, 3.9, 4.7, 3.6, 4.0, 6.3, 4.9],
            true_sd: vec![3.3, 0.9, 5.6, 4.7, 5.3, 4.8, 4.7, 4.9, 5.1, 5.3],
            has_finite_var: true,
            true_log_z: None,
        }
    };

    // 4. 4D Multivariate Student-t(nu = 1.5, 0, I)
    let f4 = {
        let d = 4_usize;
        let nu = 1.5_f64;
        let half_nu_d = 0.5 * (nu + d as f64);
        let log_c =
            lgamma_pos(half_nu_d) - lgamma_pos(0.5 * nu) - 0.5 * (d as f64) * (nu * PI).ln();
        let oracle = BenchOracle {
            name: "4_student_t1.5_4d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let q: f64 = x.iter().map(|&v| v * v).sum();
                let lp = log_c - half_nu_d * (q / nu).ln_1p();
                let fac = -(nu + d as f64) / (nu + q);
                for i in 0..d {
                    g[i] = fac * x[i];
                }
                EvalOutcome::Finite(lp)
            }),
        };
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd: vec![2.5; d], // infinite variance for nu=1.5; IQR scale ~ 2.5
            has_finite_var: false,
            true_log_z: Some(0.0),
        }
    };

    // 5. 10D 4-mode Gaussian mixture: centers at (+/-3.5, +/-3.5, 0, ..., 0)
    let f5 = {
        let d = 10_usize;
        let centers: [[f64; 2]; 4] = [[3.5, 3.5], [3.5, -3.5], [-3.5, 3.5], [-3.5, -3.5]];
        let log_w = -(4.0_f64.ln());
        let log_norm = -(d as f64) * HALF_LN_2PI;
        let oracle = BenchOracle {
            name: "5_gmm4_10d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let mut lps = [0.0_f64; 4];
                let tail_q: f64 = x[2..].iter().map(|&v| v * v).sum();
                for (k, c) in centers.iter().enumerate() {
                    let dx0 = x[0] - c[0];
                    let dx1 = x[1] - c[1];
                    lps[k] = log_w + log_norm - 0.5 * (dx0 * dx0 + dx1 * dx1 + tail_q);
                }
                let lp = log_sum_exp(&lps);
                g.fill(0.0);
                for (k, c) in centers.iter().enumerate() {
                    let resp = (lps[k] - lp).exp();
                    g[0] -= resp * (x[0] - c[0]);
                    g[1] -= resp * (x[1] - c[1]);
                }
                for j in 2..d {
                    g[j] = -x[j];
                }
                EvalOutcome::Finite(lp)
            }),
        };
        let mut true_sd = vec![1.0; d];
        true_sd[0] = (1.0_f64 + 3.5 * 3.5).sqrt();
        true_sd[1] = (1.0_f64 + 3.5 * 3.5).sqrt();
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd,
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    // 6. 10D 3-mode Student-t(nu=4) mixture: equilateral triangle of radius 4.0 in (x0, x1)
    let f6 = {
        let d = 10_usize;
        let nu = 4.0_f64;
        let half_nu_d = 0.5 * (nu + d as f64);
        let log_c =
            lgamma_pos(half_nu_d) - lgamma_pos(0.5 * nu) - 0.5 * (d as f64) * (nu * PI).ln();
        let log_w = -(3.0_f64.ln());
        let r = 4.0_f64;
        let centers: [[f64; 2]; 3] = [
            [r, 0.0],
            [-0.5 * r, 0.5 * 3.0_f64.sqrt() * r],
            [-0.5 * r, -0.5 * 3.0_f64.sqrt() * r],
        ];
        let oracle = BenchOracle {
            name: "6_t3mix_10d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let mut lps = [0.0_f64; 3];
                let mut qs = [0.0_f64; 3];
                let tail_q: f64 = x[2..].iter().map(|&v| v * v).sum();
                for (k, c) in centers.iter().enumerate() {
                    let dx0 = x[0] - c[0];
                    let dx1 = x[1] - c[1];
                    let q = dx0 * dx0 + dx1 * dx1 + tail_q;
                    qs[k] = q;
                    lps[k] = log_w + log_c - half_nu_d * (q / nu).ln_1p();
                }
                let lp = log_sum_exp(&lps);
                g.fill(0.0);
                for (k, c) in centers.iter().enumerate() {
                    let resp = (lps[k] - lp).exp();
                    let fac = resp * (-(nu + d as f64) / (nu + qs[k]));
                    g[0] += fac * (x[0] - c[0]);
                    g[1] += fac * (x[1] - c[1]);
                    for j in 2..d {
                        g[j] += fac * x[j];
                    }
                }
                EvalOutcome::Finite(lp)
            }),
        };
        let mut true_sd = vec![(nu / (nu - 2.0)).sqrt(); d];
        true_sd[0] = (2.0 + 0.5 * r * r).sqrt();
        true_sd[1] = (2.0 + 0.5 * r * r).sqrt();
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd,
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    // 7. 10D coupled Rosenbrock (5 banana pairs):
    // x_{2k} ~ N(0, 1), x_{2k+1} | x_{2k} ~ N(x_{2k}^2 - 1, sigma^2), sigma = 0.25
    let f7 = {
        let d = 10_usize;
        let sigma = 0.25_f64;
        let inv_s2 = 1.0 / (sigma * sigma);
        let log_norm = -(d as f64) * HALF_LN_2PI - 5.0 * sigma.ln();
        let oracle = BenchOracle {
            name: "7_rosenbrock10d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let mut lp = log_norm;
                for k in 0..5 {
                    let a = x[2 * k];
                    let b = x[2 * k + 1];
                    let r = b - (a * a - 1.0);
                    lp += -0.5 * a * a - 0.5 * r * r * inv_s2;
                    g[2 * k] = -a + 2.0 * a * r * inv_s2;
                    g[2 * k + 1] = -r * inv_s2;
                }
                EvalOutcome::Finite(lp)
            }),
        };
        let mut true_sd = vec![1.0; d];
        for k in 0..5 {
            true_sd[2 * k] = 1.0;
            true_sd[2 * k + 1] = (2.0 + sigma * sigma).sqrt();
        }
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd,
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    // 8. 100D ill-conditioned Gaussian: diagonal scales log-spaced from 0.05 to 20.0
    let f8 = {
        let d = 100_usize;
        let scales: Vec<f64> = (0..d)
            .map(|i| {
                let t = (i as f64) / ((d - 1) as f64);
                (0.05_f64.ln() * (1.0 - t) + 20.0_f64.ln() * t).exp()
            })
            .collect();
        let inv_vars: Vec<f64> = scales.iter().map(|&s| 1.0 / (s * s)).collect();
        let log_norm: f64 = -(d as f64) * HALF_LN_2PI - scales.iter().map(|s| s.ln()).sum::<f64>();
        let true_sd = scales.clone();
        let oracle = BenchOracle {
            name: "8_illcond_gauss100d",
            dim: d,
            exact_norm: true,
            f: Arc::new(move |x: &[f64], g: &mut [f64]| {
                let mut lp = log_norm;
                for i in 0..d {
                    lp -= 0.5 * x[i] * x[i] * inv_vars[i];
                    g[i] = -x[i] * inv_vars[i];
                }
                EvalOutcome::Finite(lp)
            }),
        };
        FamilySpec {
            oracle,
            true_mean: vec![0.0; d],
            true_sd,
            has_finite_var: true,
            true_log_z: Some(0.0),
        }
    };

    vec![f1, f2, f3, f4, f5, f6, f7, f8]
}

#[test]
fn cascade_routing_8_family_benchmark() {
    let families = build_8_families();
    let device = ExecutionDevice::cpu();
    let config = CascadeConfig::default();

    println!(
        "\n{:<20} | {:<18} | {:>6} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>9} | {:>6} | {:>7} | {:>8}",
        "Family",
        "Route",
        "k_hat",
        "minEff",
        "shell",
        "ms",
        "evals",
        "ESS",
        "ESS/s",
        "z_err",
        "sd_err",
        "logZ_err"
    );
    println!("{}", "-".repeat(132));

    let mut total_ms = 0.0_f64;
    let mut geom_ess_s_log = 0.0_f64;
    let mut n_ok = 0_usize;

    for (idx, fam) in families.iter().enumerate() {
        let plan = make_plan(2026_0500 + idx as u64, fam.oracle.exact_norm);
        let prepared = plan
            .prepare_parallel(&fam.oracle, &device)
            .expect("prepare_parallel");
        let t0 = Instant::now();
        let outcome = run_cascade_parallel(prepared, &config).expect("run_cascade_parallel");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        total_ms += elapsed_ms;

        let (mean, var, ess) = extract_moments_and_ess(&outcome.result);
        let ess_per_s = ess / (elapsed_ms * 1e-3).max(1e-9);
        if ess_per_s > 0.0 && ess_per_s.is_finite() {
            geom_ess_s_log += ess_per_s.ln();
            n_ok += 1;
        }

        // Max standardized mean error across all coordinates.
        let z_err = mean
            .iter()
            .zip(fam.true_mean.iter())
            .zip(fam.true_sd.iter())
            .map(|((&m, &tm), &ts)| (m - tm).abs() / ts.max(1e-6))
            .fold(0.0_f64, f64::max);

        // Max relative SD error across all coordinates (for finite-variance families).
        let sd_err_str = if fam.has_finite_var {
            let sd_err = var
                .iter()
                .zip(fam.true_sd.iter())
                .map(|(&v, &ts)| (v.max(0.0).sqrt() - ts).abs() / ts.max(1e-6))
                .fold(0.0_f64, f64::max);
            format!("{sd_err:.3}")
        } else {
            "n/a".to_owned()
        };

        let log_z_err_str = match (fam.true_log_z, outcome.companion_log_evidence) {
            (Some(tz), Some(ez)) => format!("{:.3}", (ez - tz).abs()),
            _ => "n/a".to_owned(),
        };

        println!(
            "{:<20} | {:<18} | {:>6.3} | {:>6.3} | {:>6.2} | {:>8.1} | {:>8} | {:>8.1} | {:>9.0} | {:>6.3} | {:>7} | {:>8}",
            fam.oracle.name,
            format!("{:?}", outcome.route),
            outcome.gate.k_hat,
            outcome.gate.min_eff,
            outcome.gate.shell_max_excess,
            elapsed_ms,
            outcome.eval_count,
            ess,
            ess_per_s,
            z_err,
            sd_err_str,
            log_z_err_str,
        );

        assert!(
            ess > 20.0 && ess.is_finite(),
            "{}: ESS too low ({ess})",
            fam.oracle.name
        );
        assert!(
            z_err < 1.0,
            "{}: z_err too large ({z_err:.3}), route={:?}",
            fam.oracle.name,
            outcome.route
        );
        if let (Some(tz), Some(ez)) = (fam.true_log_z, outcome.companion_log_evidence) {
            assert!(
                (ez - tz).abs() < 1.5,
                "{}: logZ_err too large ({:.3}), route={:?}",
                fam.oracle.name,
                (ez - tz).abs(),
                outcome.route
            );
        }
    }

    let geom_ess_s = if n_ok > 0 {
        (geom_ess_s_log / (n_ok as f64)).exp()
    } else {
        0.0
    };
    println!("{}", "-".repeat(132));
    println!(
        "Total wall time: {total_ms:.1} ms | Geometric mean ESS/s: {geom_ess_s:.0} | Families passed: {n_ok}/{}",
        families.len()
    );
}
