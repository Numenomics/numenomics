use std::time::Instant;

use super::*;
use numenomics_cascade::cascade::engine::{CascadeConfig, run_cascade_with_model};
use numenomics_cascade::target::Target;
use serde_json::{Value, json};

/// Check `Target::log_density_hvp` against central finite differences of `log_density_grad`.
fn assert_hvp_matches_central_fd(target: &ReducedPosteriorTarget, x: &[f64], v: &[f64]) {
    let d = target.dim();
    let mut hvp = vec![0.0; d];
    let lp_hvp = target
        .log_density_hvp(x, v, &mut hvp)
        .expect("expected exact AD HVP to be available");
    let mut grad = vec![0.0; d];
    let lp_grad = target.log_density_grad(x, &mut grad);
    assert!(
        (lp_hvp - lp_grad).abs() < 1e-10,
        "HVP logp {lp_hvp} != grad logp {lp_grad}"
    );

    let eps = 1e-6;
    let x_plus: Vec<f64> = x.iter().zip(v).map(|(&xi, &vi)| xi + eps * vi).collect();
    let x_minus: Vec<f64> = x.iter().zip(v).map(|(&xi, &vi)| xi - eps * vi).collect();
    let mut g_plus = vec![0.0; d];
    let mut g_minus = vec![0.0; d];
    let _ = target.log_density_grad(&x_plus, &mut g_plus);
    let _ = target.log_density_grad(&x_minus, &mut g_minus);
    let mut max_err = 0.0_f64;
    for i in 0..d {
        let fd = (g_plus[i] - g_minus[i]) / (2.0 * eps);
        let scale = 1.0 + fd.abs().max(hvp[i].abs());
        let err = (hvp[i] - fd).abs() / scale;
        max_err = max_err.max(err);
        assert!(
            err < 1e-6,
            "HVP mismatch at coord {i}: ad={} fd={} rel_err={err:e}",
            hvp[i],
            fd
        );
    }
    assert!(max_err < 1e-6);
}

fn salted_matrix_json(d: usize) -> (Value, Value, f64) {
    // Well-conditioned lower-triangular + small superdiagonal invertible matrix A.
    let mut a = vec![vec![0.0_f64; d]; d];
    for i in 0..d {
        a[i][i] = 1.2 + 0.05 * (i % 5) as f64;
        if i + 1 < d {
            a[i + 1][i] = 0.15 * if i % 2 == 0 { 1.0 } else { -1.0 };
            a[i][i + 1] = 0.07;
        }
    }
    let b: Vec<f64> = (0..d).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
    let flat_a: Vec<f64> = a.iter().flatten().copied().collect();
    let peel = numenomics_ir::AffinePeel::new(flat_a, b.clone(), d, "u")
        .expect("salted test matrix must be invertible");
    (json!(a), json!(b), peel.log_abs_det_a)
}

#[test]
fn native_hvp_matches_central_fd_on_salted_nonlinear_model() {
    let d = 6;
    let (a, b, log_det) = salted_matrix_json(d);
    let src = r"
model salted_funnel_test[seq D = 6, seq J = 4](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[J]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu = u[0]
    log_tau = u[1]
    tau = exp(log_tau)
    rho = tanh(mu)
    potential(z) += normal_lpdf(mu, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + log1p_exp(-abs(rho))
        + log_abs_det_A
    plate j in J {
        theta_j = u[2 + j]
        potential(z) += normal_lpdf(theta_j, mu, tau)
            + normal_lpdf(y[j], theta_j, 0.8)
    }
}
";
    let data = json!({
        "A": a,
        "b": b,
        "log_abs_det_A": log_det,
        "y": [0.5, -0.4, 1.1, -0.2],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("salted_funnel_test"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open salted_funnel_test");
    let target = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    let x = vec![0.15, -0.25, 0.4, -0.1, 0.3, -0.2];
    let v = vec![0.7, -0.3, 0.5, 0.2, -0.6, 0.4];
    assert_hvp_matches_central_fd(&target, &x, &v);

    // Non-finite input maps cleanly to -inf with zeroed HVP and increments fault counter.
    let mut hvp_bad = vec![1.0; d];
    let bad_x = vec![f64::NAN; d];
    assert_eq!(
        target.log_density_hvp(&bad_x, &v, &mut hvp_bad),
        Some(f64::NEG_INFINITY)
    );
    assert!(hvp_bad.iter().all(|&h| h == 0.0));
    assert_eq!(target.faults(), 1);
}

#[test]
fn native_hvp_matches_central_fd_on_constrained_log_sum_exp_model() {
    let src = r"
model mix_test[seq N = 4](y: real[N]) {
    mu1: real ~ normal(-1.0, 2.0)
    mu2: real ~ normal(1.0, 2.0)
    sigma: positive ~ half_normal(1.5)
    w: unit ~ beta(2.0, 2.0)
    plate i in N {
        potential(mu1) += log_mix(w, normal_lpdf(y[i], mu1, sigma), normal_lpdf(y[i], mu2, sigma))
    }
}
";
    let data = json!({ "y": [-1.2, -0.7, 0.9, 1.4] });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("mix_test"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open mix_test");
    let mg = session.model_graph().expect("expected ModelGraph");
    assert!(mg.has_log_sum_exp, "log_mix must set has_log_sum_exp");
    assert!(mg.affine_peel.is_none());

    let target = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    let x = vec![-0.8, 0.9, -0.2, 0.3];
    let v = vec![0.5, -0.4, 0.6, -0.7];
    assert_hvp_matches_central_fd(&target, &x, &v);
}

#[test]
fn native_model_graph_extracts_peel_funnels_schur_and_certifies_with_cascade() {
    let d = 10;
    let (a, b, log_det) = salted_matrix_json(d);
    let src = r"
model salted_hier_test[seq D = 10, seq J = 8](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[J]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu = u[0]
    log_tau = u[1]
    tau = exp(log_tau)
    potential(z) += normal_lpdf(mu, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + log_abs_det_A
    plate j in J {
        potential(z) += normal_lpdf(u[2 + j], mu, tau)
            + select(y[j] > 0.0, -log1p_exp(-u[2 + j]), -log1p_exp(u[2 + j]))
    }
}
";
    let data = json!({
        "A": a,
        "b": b,
        "log_abs_det_A": log_det,
        "y": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("salted_hier_test"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open salted_hier_test");

    let mg = session
        .model_graph()
        .expect("FullNative must build ModelGraph");
    assert_eq!(mg.dim, d);
    assert!(mg.affine_peel.is_some(), "expected Pass 0 affine peel");
    assert!(mg.requires_affine_peel);
    assert_eq!(mg.funnel_edges.len(), 8, "expected 8 funnel edges");
    assert!(mg.funnel_edges.iter().all(|e| e.requires_affine_peel));
    assert!(
        mg.compile_peeled_density().is_some_and(|r| r.is_ok()),
        "peeled density must compile cleanly"
    );

    // Run Cascade end-to-end and verify 72-point oracle certification PASSES.
    let cfg = NativeRunConfig {
        seed: 42,
        n_chains: 2,
        draws_per_chain: 50,
        threads: Some(1),
        ..NativeRunConfig::default()
    };
    let res = session.run(&cfg).expect("cascade run");
    assert!(res.bench.completed);
    assert_eq!(
        res.worker_diagnostics.get("whitebox_affine_peeled"),
        Some(&Value::Bool(true)),
        "diagnostics: {}",
        res.worker_diagnostics
    );
    assert_eq!(
        res.worker_diagnostics.get("whitebox_funnel_edges"),
        Some(&Value::from(8)),
        "diagnostics: {}",
        res.worker_diagnostics
    );
    assert_eq!(
        res.worker_diagnostics.get("compiled_density_active"),
        Some(&Value::Bool(true)),
        "diagnostics: {}",
        res.worker_diagnostics
    );
    assert_eq!(
        res.worker_diagnostics.get("whitebox_active"),
        Some(&Value::Bool(true))
    );

    // BlackBox regime must NEVER attach a ModelGraph.
    let bb = NativeCascadeSession::open_num_source(
        src,
        Some("salted_hier_test"),
        &data,
        CascadeRegime::BlackBox,
    )
    .expect("open BlackBox");
    assert!(bb.model_graph().is_none());
}

#[test]
fn native_model_graph_extracts_woodbury_and_funnels_on_salted_horseshoe_mini() {
    // Mini p > n regularized horseshoe: N = 4 < P = 6, D = 4 + 2*6 = 16.
    let d = 16;
    let (a, b, log_det) = salted_matrix_json(d);
    let src = r"
model mini_hs[seq D = 16, seq N = 4, seq P = 6](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    X: real[N, P],
    y: real[N]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    alpha = u[0]
    log_sigma = u[1]
    log_tau = u[2]
    log_c2 = u[3]
    sigma = exp(log_sigma)
    potential(z) += normal_lpdf(alpha, 0.0, 2.0)
        + normal_lpdf(sigma, 0.0, 1.0) + log(2.0) + log_sigma
        + normal_lpdf(log_tau, 0.0, 1.0)
        + normal_lpdf(log_c2, 0.0, 1.0)
        + log_abs_det_A
    beta = scan_all j in P init 0.0 with |_| { u[10 + j] }
    plate j in P {
        log_lam_j = u[4 + j]
        a_j = 2.0 * (log_tau + log_lam_j)
        lo_j = select(log_c2 < a_j, log_c2, a_j)
        log_s_j = 0.5 * (lo_j - log1p_exp(-abs(log_c2 - a_j)))
        s_j = exp(log_s_j)
        potential(z) += normal_lpdf(log_lam_j, 0.0, 1.0)
            + normal_lpdf(beta[j], 0.0, s_j)
    }
    mu = alpha + X @ beta
    plate i in N {
        potential(z) += normal_lpdf(y[i], mu[i], sigma)
    }
}
";
    let data = json!({
        "A": a,
        "b": b,
        "log_abs_det_A": log_det,
        "X": [
            [1.0, -0.5, 0.2, 0.3, -0.1, 0.4],
            [-0.3, 1.1, -0.4, 0.2, 0.5, -0.2],
            [0.2, 0.3, 0.9, -0.6, 0.1, 0.3],
            [-0.4, -0.2, 0.3, 1.0, -0.5, 0.2],
        ],
        "y": [0.8, -0.3, 0.5, -0.6],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("mini_hs"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open mini_hs");
    let mg = session.model_graph().expect("expected ModelGraph");
    assert!(mg.affine_peel.is_some());
    assert_eq!(
        mg.funnel_edges.len(),
        6,
        "expected 6 horseshoe funnel edges"
    );
    assert!(
        !mg.woodbury_blocks.is_empty(),
        "expected Woodbury block for N=4 < P=6"
    );
    assert!(mg.woodbury_blocks.iter().all(|wb| wb.requires_affine_peel));
}

#[test]
fn pass4_eliminated_model_skips_model_graph_and_falls_back_hvp_to_none() {
    let src = r"
model eight_schools_test[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";
    let data = json!({
        "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("eight_schools_test"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open eight_schools_test");
    assert!(
        session.posterior().has_pass34_eliminations(),
        "Pass 4 should eliminate theta"
    );
    assert!(
        session.model_graph().is_none(),
        "Pass 4 eliminated model must not attach Layer-2 ModelGraph"
    );
    let target = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    let x = vec![0.0; target.dim()];
    let v = vec![1.0; target.dim()];
    let mut hvp = vec![0.0; target.dim()];
    assert!(target.log_density_hvp(&x, &v, &mut hvp).is_none());
}

#[test]
fn native_model_graph_handles_long_stateful_hmm_scan_without_dag_blowup() {
    let d = 5;
    let (a, b, log_det) = salted_matrix_json(d);
    let src = r"
fn lse2(a: real, b: real) -> real {
    m = select(a > b, a, b)
    m + log(exp(a - m) + exp(b - m))
}

model mini_hmm[seq D = 5, seq T = 60, seq K = 2](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[T]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu0 = u[0]
    mu1 = u[1]
    log_tau = u[2]
    tau = exp(log_tau)
    tr0 = u[3]
    tr1 = u[4]
    potential(z) += normal_lpdf(mu0, 0.0, 2.0)
        + normal_lpdf(mu1, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + normal_lpdf(tr0, 0.0, tau)
        + normal_lpdf(tr1, 0.0, tau)
        + log_abs_det_A
    lse_tr = lse2(0.0, tr0)
    la00 = 0.0 - lse_tr
    la01 = tr0 - lse_tr
    lse_tr1 = lse2(tr1, 0.0)
    la10 = tr1 - lse_tr1
    la11 = 0.0 - lse_tr1
    init_a = scan_all k in K init 0.0 with |_| {
        select(k == 0, normal_lpdf(y[0], mu0, 1.0), normal_lpdf(y[0], mu1, 1.0))
    }
    final_a = scan t in T init init_a with |prev| {
        select(
            t == 0,
            prev,
            scan_all j in K init 0.0 with |_| {
                select(
                    j == 0,
                    normal_lpdf(y[t], mu0, 1.0) + lse2(prev[0] + la00, prev[1] + la10),
                    normal_lpdf(y[t], mu1, 1.0) + lse2(prev[0] + la01, prev[1] + la11)
                )
            }
        )
    }
    potential(z) += log_sum_exp(final_a)
}
";
    let y: Vec<f64> = (0..60)
        .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
        .collect();
    let data = json!({
        "A": a,
        "b": b,
        "log_abs_det_A": log_det,
        "y": y,
    });
    let t0 = Instant::now();
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("mini_hmm"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open mini_hmm");
    assert!(
        t0.elapsed().as_secs_f64() < 5.0,
        "long stateful scan must lift quickly"
    );
    let mg = session.model_graph().expect("expected ModelGraph");
    assert!(mg.affine_peel.is_some());
    assert!(mg.has_log_sum_exp);
    assert_eq!(
        mg.funnel_edges.len(),
        2,
        "expected 2 transition funnel edges"
    );
    assert!(mg.compile_peeled_density().is_some_and(|r| r.is_ok()));

    let target = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    let x = vec![0.1, -0.2, -0.3, 0.4, -0.1];
    let v = vec![0.3, -0.4, 0.2, -0.5, 0.6];
    assert_hvp_matches_central_fd(&target, &x, &v);
}

#[test]
fn native_hvp_matches_central_fd_on_truncated_normal_lccdf() {
    // Regression for P0: `trunc(0.0, _)` lowers through `NormalLccdf` (`ln(1 - Phi(-mu/sigma))`),
    // where `mu = 0.0` evaluates `NormalLccdf''(0.0) = -2/pi` (previously flipped to `+2/pi`).
    let src = r"
model trunc_normal_test[seq N = 4](y: real[N]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.5)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | trunc(0.0, _)
    }
}
";
    let data = json!({ "y": [0.4, 1.1, 0.8, 1.6] });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("trunc_normal_test"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open trunc_normal_test");
    let target = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    for (x, v) in [
        (vec![0.0, 0.0], vec![1.0, 0.0]),
        (vec![0.0, 0.2], vec![0.6, -0.5]),
        (vec![0.8, -0.3], vec![-0.4, 0.7]),
        (vec![-1.2, 0.1], vec![0.9, 0.3]),
    ] {
        assert_hvp_matches_central_fd(&target, &x, &v);
    }
}

#[test]
fn native_model_graph_never_applies_whitebox_uncertified_on_unconstrained_normal_scale() {
    // Regression for P1-4 + Opus B.3: unconstrained scale `s: real` inside
    // `normal_lpdf(1.0, mu, s)` fails `CompiledDensity::compile(&mg.graph)`.
    // `from_lifted_factor_graph` must NEVER clone the oracle's own `source_density` for a
    // tautological self-audit: `density_audit_provenance(false)` must be `Unverified`,
    // `compile_density()` must return `Err`, and `require_certified_lift` must prevent any
    // white-box transform from activating under BOTH tiny and full budgets.
    let src = r"
model unc_scale_guard[seq J = 6](y: real[J]) {
    mu ~ normal(0.0, 2.0)
    log_tau ~ normal(0.0, 1.0)
    s ~ normal(1.0, 0.5)
    tau = exp(log_tau)
    potential(mu) += normal_lpdf(1.0, mu, s)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], 1.0)
    }
}
";
    let data = json!({ "y": [0.2, -0.3, 0.5, 0.1, -0.4, 0.6] });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("unc_scale_guard"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open unc_scale_guard");
    let mg = session.model_graph().expect("expected ModelGraph");
    assert_eq!(
        mg.density_audit_provenance(false),
        numenomics_ir::DensityAuditProvenance::Unverified,
        "uncompilable lifted graph must be explicitly Unverified (never tautologically cloned)"
    );
    assert!(
        mg.compile_density().is_err(),
        "uncompilable lifted graph must NOT silently substitute a cloned oracle density"
    );

    for (label, cfg) in [
        (
            "tiny budget",
            NativeRunConfig {
                seed: 1,
                max_evals: 20,
                n_chains: 2,
                draws_per_chain: 10,
                threads: Some(1),
                ..NativeRunConfig::default()
            },
        ),
        (
            "full budget",
            NativeRunConfig {
                seed: 1,
                max_evals: 0,
                n_chains: 2,
                draws_per_chain: 20,
                threads: Some(1),
                ..NativeRunConfig::default()
            },
        ),
    ] {
        let res = session.run(&cfg).expect(label);
        assert_eq!(
            res.worker_diagnostics.get("compiled_density_active"),
            Some(&Value::Bool(false)),
            "{label}: unverified graph must not claim compiled_density_active: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("whitebox_active"),
            Some(&Value::Bool(false)),
            "{label}: whitebox must NEVER activate without passing non-tautological audit: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("whitebox_funnel_edges"),
            Some(&Value::from(0)),
            "{label}: uncertified funnel edges must not activate: {}",
            res.worker_diagnostics
        );
    }
}

#[test]
fn native_model_graph_never_drops_opaque_ode_deps_for_false_schur() {
    // Regression for P1-5: an ODE solution indexed inside `mv_normal_lpdf` previously failed
    // `gather_tensor` and had its `Err` swallowed by `if let Ok(...)`, dropping the entire
    // likelihood from `FactorGraph` and falsely certifying a Schur block over `off`.
    let src = r"
model ode_mv_guard[seq N = 4, seq S = 2, seq P = 4](
    ts: real[N],
    y: real[N],
    C: spd[N]
) {
    theta: positive[P] ~ half_normal(1.0)
    z_init: positive[S] ~ half_normal(2.0)
    off: real[N] ~ normal(0.0, 1.0)
    sol = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta)
    potential(off) += mv_normal_lpdf(y, scan_all t in N init 0.0 with |_| { sol[t, 0] + off[t] }, C)
}
";
    let data = json!({
        "ts": [0.25, 0.5, 0.75, 1.0],
        "y": [1.0, 1.1, 0.9, 1.2],
        "C": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("ode_mv_guard"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open ode_mv_guard");
    if let Some(mg) = session.model_graph() {
        assert!(
            mg.schur_blocks.is_empty(),
            "must NEVER certify a false Schur block when an opaque ODE likelihood touches `off`: {:?}",
            mg.schur_blocks
        );
        assert!(
            mg.woodbury_blocks.is_empty(),
            "must NEVER certify a false Woodbury block when an opaque ODE likelihood touches `off`"
        );
    }
}

#[test]
#[allow(clippy::cast_possible_wrap)]
fn friends_dyadic_network_activates_all_182_funnel_edges_end_to_end() {
    // Regression for Opus review Finding 1 on #296: `friends_dyadic_network` averages ~66
    // nodes/factor (> `MAX_NODES_PER_FACTOR = 64`), yet `CompiledDensity::compile(&mg.graph)`
    // succeeds and certifies cleanly. Both `FullNative` (`from_lifted_factor_graph`) and
    // `ModelGraph::from_stan_mir` under `require_certified_lift = true` MUST keep ALL 182
    // funnel edges ACTIVE during Cascade execution (`whitebox_funnel_edges == 182`).
    const DYADIC_NUM: &str =
        include_str!("../../../numenomics-passes/tests/fixtures/friends_dyadic_network.num");
    const DYADIC_MIR: &str =
        include_str!("../../../numenomics-passes/tests/fixtures/friends_dyadic_network.mir");
    const H: usize = 13;
    const K: usize = H * (H - 1) / 2;
    const D: usize = 6 + 2 * H + 2 * K;

    let mut a_rows = vec![vec![0.0_f64; D]; D];
    for i in 0..D {
        a_rows[i][i] = 1.2 + 0.05 * (i % 5) as f64;
        if i + 1 < D {
            a_rows[i + 1][i] = 0.15;
            a_rows[i][i + 1] = 0.07;
        }
    }
    let b: Vec<f64> = (0..D).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
    let flat_a: Vec<f64> = a_rows.iter().flatten().copied().collect();
    let log_det = numenomics_ir::AffinePeel::new(flat_a, b.clone(), D, "u")
        .expect("invertible")
        .log_abs_det_a;
    let (hh_a, hh_b): (Vec<i64>, Vec<i64>) = (1..=H as i64)
        .flat_map(|i| (i + 1..=H as i64).map(move |j| (i, j)))
        .unzip();
    let y_ab: Vec<i64> = (0..K as i64).map(|k| (k * 7) % 5).collect();
    let y_ba: Vec<i64> = (0..K as i64).map(|k| (k * 3) % 4).collect();

    let data = json!({
        "D": D,
        "H": H,
        "K": K,
        "A": a_rows,
        "b": b,
        "log_abs_det_A": log_det,
        "hh_a": hh_a,
        "hh_b": hh_b,
        "y_ab": y_ab,
        "y_ba": y_ba,
    });

    // 1. Native `.num` path via `NativeCascadeSession::open_num_source` (FullNative).
    let session = NativeCascadeSession::open_num_source(
        DYADIC_NUM,
        Some("friends_dyadic_network"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open friends_dyadic_network");
    let mg = session.model_graph().expect("expected ModelGraph");
    assert_eq!(mg.funnel_edges.len(), 182);
    assert_eq!(
        mg.density_audit_provenance(true),
        numenomics_ir::DensityAuditProvenance::DirectFromGraph,
        "peeled graph compiles cleanly and must report DirectFromGraph regardless of node count heuristic"
    );
    let cfg = NativeRunConfig {
        seed: 7,
        n_chains: 1,
        draws_per_chain: 4,
        max_evals: 0,
        threads: Some(1),
        ..NativeRunConfig::default()
    };
    let res = session
        .run(&cfg)
        .expect("native friends_dyadic_network run");
    assert_eq!(
        res.worker_diagnostics.get("compiled_density_active"),
        Some(&Value::Bool(true)),
        "expected compiled density active: {}",
        res.worker_diagnostics
    );
    assert_eq!(
        res.worker_diagnostics.get("whitebox_funnel_edges"),
        Some(&Value::from(182)),
        "expected ALL 182 active funnel edges in FullNative Cascade run: {}",
        res.worker_diagnostics
    );

    // 2. Stan MIR path (`ModelGraph::from_stan_mir`, where `!compiles_well(&mg.graph)`
    //    selects `lift_density_peeled`) under `require_certified_lift = true`.
    let stan_mg =
        ModelGraph::from_stan_mir(DYADIC_MIR, None, &data.to_string()).expect("Stan MIR lift");
    assert_eq!(stan_mg.funnel_edges.len(), 182);
    let oracle = ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
    let cascade_cfg = CascadeConfig {
        seed: 7,
        n_chains: 1,
        draws_per_chain: 4,
        max_evals: 0,
        parallel_chains: false,
        require_certified_lift: true,
        ..CascadeConfig::default()
    };
    let stan_out = run_cascade_with_model(&oracle, Some(&stan_mg), &cascade_cfg);
    assert!(
        stan_out.diagnostics.compiled_density_active,
        "Stan MIR compiled density must certify: {:?}",
        stan_out.diagnostics.notes
    );
    assert_eq!(
        stan_out.diagnostics.whitebox_funnel_edges, 182,
        "Stan MIR under require_certified_lift must keep ALL 182 active funnel edges: {:?}",
        stan_out.diagnostics.notes
    );
}
