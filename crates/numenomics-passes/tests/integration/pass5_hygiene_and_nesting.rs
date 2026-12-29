//! Regression tests for `Numenomics/numenomics#228`:
//! 1. P0 Soundness: Pass 5 `{var}_z` name collision must never overwrite user parameters or `emit`s.
//! 2. P1 Nested non-centering: 2-level & 3-level nested hierarchical models (`v[h]`, `u[j] ~ normal(v[h[j]], t2)`)
//!    must compile, verify certificates, match `RefInterpreter` + FD gradients, and sample cleanly without
//!    `unbound plate index` errors (and non-vectorizable plate expressions must decline Pass 5 cleanly).

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{Draw, Outcome, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn check_fd_grad(post: &ReducedPosterior, q: &[f64], eps: f64, rel_tol: f64) -> (f64, Vec<f64>) {
    let mut ev = post.evaluator();
    let mut g = vec![0.0_f64; q.len()];
    let Outcome::Finite(lp) = ev.value_grad(q, &mut g) else {
        panic!("expected finite log-density at probe q");
    };
    let mut dummy = vec![0.0_f64; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + eps;
        let Outcome::Finite(plus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("plus FD failed at coord {i}");
        };
        qp[i] = q[i] - eps;
        let Outcome::Finite(minus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("minus FD failed at coord {i}");
        };
        qp[i] = q[i];
        let fd = (plus - minus) / (2.0 * eps);
        assert_close(
            g[i],
            fd,
            rel_tol * (1.0 + g[i].abs()),
            &format!("analytic vs FD grad[{i}]"),
        );
    }
    (lp, g)
}

/// Deterministic textbook leapfrog HMC sampler exercising `Posterior::evaluator`
/// and `Posterior::reconstruct` end-to-end without external crate dependencies.
fn run_hmc(
    post: &ReducedPosterior,
    init_q: &[f64],
    step_size: f64,
    n_leapfrog: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> (Vec<Draw>, usize) {
    let dim = init_q.len();
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
    let mut ev = post.evaluator();
    let mut pos = init_q.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let Outcome::Finite(mut lp) = ev.value_grad(&pos, &mut grad) else {
        panic!("HMC initial point not finite");
    };

    let mut q_prop = vec![0.0_f64; dim];
    let mut mom = vec![0.0_f64; dim];
    let mut p_prop = vec![0.0_f64; dim];
    let mut g_prop = vec![0.0_f64; dim];

    let mut draws = Vec::with_capacity(n_draws);
    let mut accepted = 0usize;

    for iter in 0..(n_warmup + n_draws) {
        for pi in &mut mom {
            *pi = rng.normal_f64();
        }
        let ke_cur: f64 = 0.5 * mom.iter().map(|x| x * x).sum::<f64>();
        q_prop.copy_from_slice(&pos);
        p_prop.copy_from_slice(&mom);
        g_prop.copy_from_slice(&grad);

        // Half-step momentum
        for i in 0..dim {
            p_prop[i] += 0.5 * step_size * g_prop[i];
        }
        let mut finite_traj = true;
        let mut lp_prop = lp;
        for step in 0..n_leapfrog {
            for i in 0..dim {
                q_prop[i] += step_size * p_prop[i];
            }
            if let Outcome::Finite(val) = ev.value_grad(&q_prop, &mut g_prop) {
                lp_prop = val;
            } else {
                finite_traj = false;
                break;
            }
            let mult = if step + 1 == n_leapfrog { 0.5 } else { 1.0 };
            for i in 0..dim {
                p_prop[i] += mult * step_size * g_prop[i];
            }
        }
        let u_acc = rng.uniform_f64_half_open();
        if finite_traj {
            let ke_prop: f64 = 0.5 * p_prop.iter().map(|x| x * x).sum::<f64>();
            let log_alpha = (lp_prop - ke_prop) - (lp - ke_cur);
            if log_alpha >= 0.0 || u_acc.ln() < log_alpha {
                pos.copy_from_slice(&q_prop);
                grad.copy_from_slice(&g_prop);
                lp = lp_prop;
                if iter >= n_warmup {
                    accepted += 1;
                }
            }
        }
        if iter >= n_warmup {
            let draw = post
                .reconstruct(&pos, seed.wrapping_add(iter as u64))
                .expect("reconstruct draw");
            draws.push(draw);
        }
    }
    (draws, accepted)
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

fn param_env_from_draw(draw: &Draw, model: &numenomics_model::Model) -> ParamEnv {
    let mut reals = BTreeMap::new();
    for v in &model.vars {
        if v.kind == numenomics_model::VarKind::Param
            && !v.ty.support.is_finite()
            && let Some(vals) = draw.values.get(&v.name)
        {
            reals.insert(v.name.clone(), vals.clone());
        }
    }
    ParamEnv {
        reals,
        discrete: BTreeMap::new(),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn p0_vector_theta_z_collision_matches_renamed_control_and_recovers_mean() {
    let colliding_src = r"
model collide_vec[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        theta_z[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + theta_z[j], sigma[j])
    }
}
";
    let control_src = r"
model control_vec[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        foo[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + foo[j], sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let colliding_model =
        compile_source(colliding_src, &reg, Some("collide_vec")).expect("compile collide");
    let control_model =
        compile_source(control_src, &reg, Some("control_vec")).expect("compile control");

    let colliding_plan =
        compile_plan(&colliding_model, CompileOptions::default()).expect("plan collide");
    let control_plan =
        compile_plan(&control_model, CompileOptions::default()).expect("plan control");

    assert_eq!(colliding_plan.non_centerings.len(), 1);
    assert_eq!(colliding_plan.non_centerings[0].centered_name, "theta");
    assert_eq!(
        colliding_plan.non_centerings[0].non_centered_name, "theta_z_1",
        "Pass 5 must allocate a fresh name when `theta_z` already exists in model.vars"
    );
    assert_eq!(control_plan.non_centerings.len(), 1);
    assert_eq!(control_plan.non_centerings[0].non_centered_name, "theta_z");

    colliding_plan
        .replay_certificates()
        .expect("collide certs replay");
    control_plan
        .replay_certificates()
        .expect("control certs replay");

    let bound = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![3.8, 2.5, 4.1, 3.2])
        .with_reals("sigma", vec![0.5, 0.6, 0.4, 0.7]);
    let ref_data = bound_to_ref_data(&bound);

    let colliding_post = ReducedPosterior::bind(colliding_plan, &bound).expect("bind collide");
    let control_post = ReducedPosterior::bind(control_plan, &bound).expect("bind control");
    assert_eq!(colliding_post.layout().total_dim, 2 + 4 + 4);
    assert_eq!(control_post.layout().total_dim, 2 + 4 + 4);

    // Probe point: [mu, ln(tau), theta_z_aux[0..4], user_theta_z[0..4]]
    let q = vec![0.4, -0.3, -0.5, 0.2, 0.8, -0.1, 2.95, 3.05, 3.12, 2.88];
    let (colliding_lp, colliding_grad) = check_fd_grad(&colliding_post, &q, 1e-6, 1e-6);
    let (control_lp, control_grad) = check_fd_grad(&control_post, &q, 1e-6, 1e-6);

    assert_close(colliding_lp, control_lp, 1e-13, "collide vs control logp");
    for (i, (&gc, &gt)) in colliding_grad.iter().zip(&control_grad).enumerate() {
        assert_close(gc, gt, 1e-12, &format!("collide vs control grad[{i}]"));
    }

    // RefInterpreter differential identity check
    let colliding_probe = colliding_post
        .reconstruct(&q, 11)
        .expect("reconstruct collide");
    let control_probe = control_post
        .reconstruct(&q, 11)
        .expect("reconstruct control");
    assert_eq!(
        colliding_probe.values["theta_z"],
        control_probe.values["foo"]
    );
    assert_eq!(
        colliding_probe.values["theta"],
        control_probe.values["theta"]
    );
    assert_eq!(
        colliding_probe.values["theta_z_1"],
        control_probe.values["theta_z"]
    );

    let (_, pass6_jac) = colliding_post.forward_transform(&q).expect("fwd");
    let nc_jac = colliding_post.non_center_jacobian(&q).expect("nc jac");
    let ref_params = param_env_from_draw(&colliding_probe, &colliding_model);
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&colliding_model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("ref eval failed");
    };
    assert_close(
        colliding_lp - pass6_jac - nc_jac,
        lp_ref,
        1e-12,
        "collide CompiledDensity vs RefInterpreter",
    );

    // Sampling check: recover `theta_z ~ 3.0` and match renamed `foo` control to machine precision!
    let init_q = vec![0.2, -0.5, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0];
    let (colliding_draws, colliding_acc) =
        run_hmc(&colliding_post, &init_q, 0.05, 8, 150, 250, 2026);
    let (control_draws, control_acc) = run_hmc(&control_post, &init_q, 0.05, 8, 150, 250, 2026);
    assert_eq!(colliding_acc, control_acc);
    assert!(
        colliding_acc > 100,
        "expected healthy HMC acceptance, got {colliding_acc}/250"
    );

    for (d_idx, (dc, dt)) in colliding_draws.iter().zip(&control_draws).enumerate() {
        for (a, b) in dc.values["theta_z"].iter().zip(&dt.values["foo"]) {
            assert_close(*a, *b, 1e-12, &format!("draw {d_idx} theta_z vs foo"));
        }
        for (a, b) in dc.values["theta"].iter().zip(&dt.values["theta"]) {
            assert_close(*a, *b, 1e-12, &format!("draw {d_idx} theta parity"));
        }
    }
    #[allow(clippy::cast_precision_loss)]
    for j in 0..4 {
        let mean_tz: f64 = colliding_draws
            .iter()
            .map(|d| d.values["theta_z"][j])
            .sum::<f64>()
            / (colliding_draws.len() as f64);
        assert!(
            (mean_tz - 3.0).abs() < 0.15,
            "theta_z[{j}] posterior mean {mean_tz:.3} should be near 3.0"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn p0_scalar_theta_z_collision_preserves_scalar_shape_in_both_specialized_and_general_paths() {
    // Variant A: exercises `bind_specialized` fast path
    let spec_src = r"
model collide_scalar_spec[J](y: int[J]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(2.0)
    theta_z ~ normal(3.0, 0.1)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ bernoulli_logit(theta[j])
    }
}
";
    // Variant B: exercises `bind_general` CompiledDensity path
    let gen_src = r"
model collide_scalar_gen[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    theta_z ~ normal(3.0, 0.1)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j] + theta_z, sigma[j])
    }
}
";
    let gen_ctl_src = r"
model control_scalar_gen[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    foo ~ normal(3.0, 0.1)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j] + foo, sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();

    // Variant A (specialized path)
    let m_spec = compile_source(spec_src, &reg, Some("collide_scalar_spec")).expect("compile");
    let plan_spec = compile_plan(&m_spec, CompileOptions::default()).expect("plan spec");
    assert_eq!(plan_spec.non_centerings.len(), 1);
    assert_eq!(plan_spec.non_centerings[0].non_centered_name, "theta_z_1");
    plan_spec.replay_certificates().expect("spec certs");

    let bound_spec = BoundData::new()
        .with_dim("J", 4)
        .with_ints("y", vec![1, 0, 1, 1]);
    let post_spec = ReducedPosterior::bind(plan_spec, &bound_spec).expect("bind spec");
    let q_spec = vec![0.1, -0.2, 3.04, -0.5, 0.3, 0.7, -0.4];
    let (lp_spec, _) = check_fd_grad(&post_spec, &q_spec, 1e-6, 1e-6);
    let draw_spec = post_spec.reconstruct(&q_spec, 9).expect("reconstruct spec");
    assert_eq!(
        draw_spec.values["theta_z"].len(),
        1,
        "scalar user `theta_z` must remain length 1 (not overwritten by 4-vector auxiliary)"
    );
    assert_close(
        draw_spec.values["theta_z"][0],
        3.04,
        1e-14,
        "scalar theta_z",
    );
    assert_eq!(draw_spec.values["theta_z_1"].len(), 4);
    assert_eq!(draw_spec.values["theta"].len(), 4);

    let (_, jac_spec) = post_spec.forward_transform(&q_spec).expect("fwd spec");
    let nc_jac_spec = post_spec.non_center_jacobian(&q_spec).expect("nc jac spec");
    let Outcome::Finite(lp_ref_spec) = RefInterpreter::new(&m_spec).eval_log_density(
        &bound_to_ref_data(&bound_spec),
        &param_env_from_draw(&draw_spec, &m_spec),
    ) else {
        panic!("ref spec failed");
    };
    assert_close(
        lp_spec - jac_spec - nc_jac_spec,
        lp_ref_spec,
        1e-12,
        "specialized scalar collide vs RefInterpreter",
    );

    // Variant B (general path + control sampling parity)
    let m_gen = compile_source(gen_src, &reg, Some("collide_scalar_gen")).expect("compile gen");
    let m_ctl = compile_source(gen_ctl_src, &reg, Some("control_scalar_gen")).expect("compile ctl");
    let plan_gen = compile_plan(&m_gen, CompileOptions::default()).expect("plan gen");
    let plan_ctl = compile_plan(&m_ctl, CompileOptions::default()).expect("plan ctl");
    assert_eq!(plan_gen.non_centerings[0].non_centered_name, "theta_z_1");
    plan_gen.replay_certificates().expect("gen certs");

    let bound_gen = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![3.5, 2.8, 4.0, 3.1])
        .with_reals("sigma", vec![0.5, 0.5, 0.5, 0.5]);
    let post_gen = ReducedPosterior::bind(plan_gen, &bound_gen).expect("bind gen");
    let post_ctl = ReducedPosterior::bind(plan_ctl, &bound_gen).expect("bind ctl");

    let q_gen = vec![0.3, -0.4, 2.97, 0.5, -0.3, 0.2, 0.1];
    let (lp_gen, g_gen) = check_fd_grad(&post_gen, &q_gen, 1e-6, 1e-6);
    let (lp_ctl, g_ctl) = check_fd_grad(&post_ctl, &q_gen, 1e-6, 1e-6);
    assert_close(lp_gen, lp_ctl, 1e-13, "scalar gen vs ctl logp");
    for (i, (&a, &b)) in g_gen.iter().zip(&g_ctl).enumerate() {
        assert_close(a, b, 1e-12, &format!("scalar gen vs ctl grad[{i}]"));
    }

    let init_q = vec![0.1, -0.5, 3.0, 0.0, 0.0, 0.0, 0.0];
    let (draws_gen, acc_gen) = run_hmc(&post_gen, &init_q, 0.05, 8, 120, 200, 99);
    let (draws_ctl, acc_ctl) = run_hmc(&post_ctl, &init_q, 0.05, 8, 120, 200, 99);
    assert_eq!(acc_gen, acc_ctl);
    assert!(acc_gen > 80);
    for (dg, dt) in draws_gen.iter().zip(&draws_ctl) {
        assert_eq!(dg.values["theta_z"].len(), 1);
        assert_close(
            dg.values["theta_z"][0],
            dt.values["foo"][0],
            1e-12,
            "scalar draw parity",
        );
    }
    #[allow(clippy::cast_precision_loss)]
    let mean_tz: f64 = draws_gen
        .iter()
        .map(|d| d.values["theta_z"][0])
        .sum::<f64>()
        / (draws_gen.len() as f64);
    assert!(
        (mean_tz - 3.0).abs() < 0.15,
        "scalar theta_z posterior mean {mean_tz:.3} should be near 3.0"
    );
}

#[test]
fn p0_emit_and_chained_suffix_collisions_allocate_guaranteed_fresh_names() {
    let emit_src = r"
model collide_emit[J](y: int[J]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(2.0)
    theta_z_1 ~ normal(-2.0, 0.2)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ bernoulli_logit(theta[j])
    }
    emit theta_z = theta + 3.0
    emit theta_z_2 = mu + theta_z_1
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(emit_src, &reg, Some("collide_emit")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.non_centerings.len(), 1);
    assert_eq!(
        plan.non_centerings[0].non_centered_name, "theta_z_3",
        "must skip emit `theta_z`, param `theta_z_1`, and emit `theta_z_2`"
    );
    plan.replay_certificates().expect("certs");

    let bound = BoundData::new()
        .with_dim("J", 3)
        .with_ints("y", vec![1, 0, 1]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let q = vec![0.25, -0.3, -1.9, 0.5, -0.4, 0.8];
    let (lp, _) = check_fd_grad(&post, &q, 1e-6, 1e-6);

    let draw = post.reconstruct(&q, 5).expect("reconstruct");
    assert_eq!(draw.values["theta"].len(), 3);
    assert_eq!(draw.values["theta_z_3"].len(), 3);
    assert_eq!(draw.values["theta_z"].len(), 3);
    assert_eq!(draw.values["theta_z_1"].len(), 1);
    assert_eq!(draw.values["theta_z_2"].len(), 1);

    let ref_data = bound_to_ref_data(&bound);
    let ref_params = param_env_from_draw(&draw, &model);
    let ref_emits = RefInterpreter::new(&model)
        .eval_emits(&ref_data, &ref_params)
        .expect("ref emits");
    for (a, b) in draw.values["theta_z"].iter().zip(&ref_emits["theta_z"]) {
        assert_close(*a, *b, 1e-13, "emit theta_z parity");
    }
    assert_close(
        draw.values["theta_z_2"][0],
        ref_emits["theta_z_2"][0],
        1e-13,
        "emit theta_z_2 parity",
    );

    let (_, jac) = post.forward_transform(&q).expect("fwd");
    let nc_jac = post.non_center_jacobian(&q).expect("nc jac");
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("ref failed");
    };
    assert_close(lp - jac - nc_jac, lp_ref, 1e-12, "emit collide vs ref");
}

#[test]
#[allow(clippy::too_many_lines)]
fn p1_nested_2level_hierarchical_normal_parity_cert_and_sampling() {
    let src = r"
model nested2[H, J](h: index[H][J], y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    t1: positive ~ half_normal(5.0)
    t2: positive ~ half_normal(5.0)
    plate g in H {
        v[g] ~ normal(mu, t1)
    }
    plate j in J {
        u[j] ~ normal(v[h[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nested2")).expect("compile nested2");

    for opt in [5u8, 6u8] {
        let plan = compile_plan(
            &model,
            CompileOptions {
                optimize: opt,
                certified: true,
                ..CompileOptions::default()
            },
        )
        .expect("compile plan");
        assert!(
            plan.eliminations.is_empty(),
            "Pass 4 must skip non-scalar nested prior `v[h[j]]` (opt={opt})"
        );
        assert_eq!(plan.non_centerings.len(), 2, "both v and u non-centered");
        assert_eq!(plan.non_centerings[0].centered_name, "v");
        assert_eq!(plan.non_centerings[0].non_centered_name, "v_z");
        assert_eq!(plan.non_centerings[1].centered_name, "u");
        assert_eq!(plan.non_centerings[1].non_centered_name, "u_z");
        plan.replay_certificates()
            .expect("nested2 certificate replay");
    }

    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let h_map = vec![0usize, 0, 1, 1, 2, 2];
    let bound = BoundData::new()
        .with_dim("H", 3)
        .with_dim("J", 6)
        .with_indices("h", &h_map)
        .with_reals("y", vec![-1.2, -0.8, 0.5, 0.9, 2.1, 2.4])
        .with_reals("sigma", vec![0.4, 0.5, 0.3, 0.4, 0.5, 0.6]);
    let ref_data = bound_to_ref_data(&bound);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind nested2");
    assert_eq!(post.layout().total_dim, 3 + 3 + 6);

    let mu = 0.6;
    let t1 = 1.3_f64;
    let t2 = 0.7_f64;
    let v_z = vec![-0.9, 0.2, 1.1];
    let u_z = vec![-0.4, 0.6, -0.2, 0.8, -0.5, 0.3];
    let mut q = vec![mu, t1.ln(), t2.ln()];
    q.extend_from_slice(&v_z);
    q.extend_from_slice(&u_z);

    let (lp, _) = check_fd_grad(&post, &q, 1e-6, 1e-6);

    let (_, pass6_jac) = post.forward_transform(&q).expect("fwd");
    let nc_jac = post.non_center_jacobian(&q).expect("nc jac");
    assert_close(
        nc_jac,
        3.0 * t1.ln() + 6.0 * t2.ln(),
        1e-13,
        "nested2 nc_jac",
    );

    let draw = post.reconstruct(&q, 42).expect("reconstruct nested2");
    let expected_v: Vec<f64> = v_z.iter().map(|&z| mu + t1 * z).collect();
    let expected_u: Vec<f64> = u_z
        .iter()
        .enumerate()
        .map(|(j, &z)| expected_v[h_map[j]] + t2 * z)
        .collect();
    for (g, (&a, &b)) in draw.values["v"].iter().zip(&expected_v).enumerate() {
        assert_close(a, b, 1e-13, &format!("reconstructed v[{g}]"));
    }
    for (j, (&a, &b)) in draw.values["u"].iter().zip(&expected_u).enumerate() {
        assert_close(a, b, 1e-13, &format!("reconstructed u[{j}]"));
    }

    let ref_params = param_env_from_draw(&draw, &model);
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("ref nested2 failed");
    };
    assert_close(
        lp - pass6_jac - nc_jac,
        lp_ref,
        1e-12,
        "nested2 CompiledDensity vs RefInterpreter",
    );

    // Sampling check
    let init_q = vec![
        0.5, -0.2, -0.5, -0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (draws, acc) = run_hmc(&post, &init_q, 0.08, 8, 120, 200, 777);
    assert!(acc > 80, "expected healthy HMC acceptance, got {acc}/200");
    #[allow(clippy::cast_precision_loss)]
    let u0_mean: f64 = draws.iter().map(|d| d.values["u"][0]).sum::<f64>() / (draws.len() as f64);
    #[allow(clippy::cast_precision_loss)]
    let u5_mean: f64 = draws.iter().map(|d| d.values["u"][5]).sum::<f64>() / (draws.len() as f64);
    assert!(
        u0_mean < u5_mean,
        "posterior should preserve group ordering: u[0]={u0_mean:.3} < u[5]={u5_mean:.3}"
    );
}

#[test]
fn p1_nested_2level_reverse_order_group_scale_and_bernoulli_logit() {
    // Includes linear arithmetic in `loc`, group-varying scale `t2[h[j]]`, `bernoulli_logit`,
    // and also verifies topological parent-first selection when `state_vars` lists `u` before `v`.
    let src = r"
model nested_rev[H, J](h: index[H][J], x: real[J], y: int[J]) {
    mu ~ normal(0.0, 2.0)
    beta ~ normal(0.0, 1.5)
    t1: positive ~ half_normal(2.0)
    plate g in H {
        t2[g]: positive ~ half_normal(2.0)
        v[g] ~ normal(mu, t1)
    }
    plate j in J {
        u[j] ~ normal(v[h[j]] + beta * x[j], t2[h[j]])
        observe y[j] ~ bernoulli_logit(u[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nested_rev")).expect("compile");

    // Verify topological parent-first selection even if `state_vars` places `u` ahead of `v`.
    let mut reversed_density = model.to_constrained_density();
    let pos_v = reversed_density
        .state_vars
        .iter()
        .position(|v| v.name == "v")
        .expect("v");
    let pos_u = reversed_density
        .state_vars
        .iter()
        .position(|v| v.name == "u")
        .expect("u");
    reversed_density.state_vars.swap(pos_v, pos_u);
    let first_nc = numenomics_passes::non_center_one(&reversed_density, &[])
        .expect("nc")
        .expect("some nc");
    assert_eq!(
        first_nc.centered_name, "v",
        "parent `v` must be non-centered before child `u` even when `u` precedes `v` in state_vars"
    );

    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.non_centerings.len(), 2);
    assert_eq!(plan.non_centerings[0].centered_name, "v");
    assert_eq!(plan.non_centerings[1].centered_name, "u");
    plan.replay_certificates().expect("nested_rev certs");

    let h_map = vec![0usize, 0, 1, 1, 2];
    let x = vec![-1.0, 0.5, 0.0, 1.2, -0.4];
    let bound = BoundData::new()
        .with_dim("H", 3)
        .with_dim("J", 5)
        .with_indices("h", &h_map)
        .with_reals("x", x)
        .with_ints("y", vec![0, 1, 1, 1, 0]);
    let ref_data = bound_to_ref_data(&bound);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind nested_rev");

    // Layout: mu, beta, t1, t2[0..3], v_z[0..3], u_z[0..5]
    let q = vec![
        0.3,
        -0.4,
        0.2_f64.ln(), // mu, beta, ln(t1)
        0.8_f64.ln(),
        1.1_f64.ln(),
        0.6_f64.ln(), // ln(t2[0..3])
        0.6,
        -0.2,
        0.9, // v_z[0..3]
        -0.3,
        0.5,
        0.1,
        -0.7,
        0.4, // u_z[0..5]
    ];
    let (lp, _) = check_fd_grad(&post, &q, 1e-6, 1e-6);

    let draw = post.reconstruct(&q, 19).expect("reconstruct nested_rev");
    let (_, pass6_jac) = post.forward_transform(&q).expect("fwd");
    let nc_jac = post.non_center_jacobian(&q).expect("nc jac");
    let t2_vals = [0.8_f64, 1.1, 0.6];
    let expected_nc_jac = 3.0 * 0.2_f64.ln() + h_map.iter().map(|&g| t2_vals[g].ln()).sum::<f64>();
    assert_close(nc_jac, expected_nc_jac, 1e-13, "group-varying nc_jac");

    let ref_params = param_env_from_draw(&draw, &model);
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("ref nested_rev failed");
    };
    assert_close(
        lp - pass6_jac - nc_jac,
        lp_ref,
        1e-12,
        "nested_rev CompiledDensity vs RefInterpreter",
    );
}

#[test]
fn p1_nested_3level_hierarchical_w_v_u_parity_cert_and_sampling() {
    let src = r"
model nested3[K, H, J](k_of_h: index[K][H], h_of_j: index[H][J], y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    t0: positive ~ half_normal(3.0)
    t1: positive ~ half_normal(3.0)
    t2: positive ~ half_normal(3.0)
    plate k in K {
        w[k] ~ normal(mu, t0)
    }
    plate g in H {
        v[g] ~ normal(w[k_of_h[g]], t1)
    }
    plate j in J {
        u[j] ~ normal(v[h_of_j[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nested3")).expect("compile nested3");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan nested3");

    assert!(plan.eliminations.is_empty());
    assert_eq!(plan.non_centerings.len(), 3);
    assert_eq!(plan.non_centerings[0].centered_name, "w");
    assert_eq!(plan.non_centerings[1].centered_name, "v");
    assert_eq!(plan.non_centerings[2].centered_name, "u");
    plan.replay_certificates().expect("nested3 certs");

    let k_of_h = vec![0usize, 0, 1, 1];
    let h_of_j = vec![0usize, 1, 1, 2, 3, 3];
    let bound = BoundData::new()
        .with_dim("K", 2)
        .with_dim("H", 4)
        .with_dim("J", 6)
        .with_indices("k_of_h", &k_of_h)
        .with_indices("h_of_j", &h_of_j)
        .with_reals("y", vec![-2.0, -1.0, -0.6, 1.1, 2.2, 2.5])
        .with_reals("sigma", vec![0.4, 0.5, 0.5, 0.4, 0.5, 0.4]);
    let ref_data = bound_to_ref_data(&bound);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind nested3");
    let q = vec![
        0.2,
        0.9_f64.ln(),
        0.6_f64.ln(),
        0.4_f64.ln(),
        -0.7,
        0.8, // w_z[0..2]
        -0.3,
        0.4,
        -0.2,
        0.5, // v_z[0..4]
        0.1,
        -0.5,
        0.3,
        -0.2,
        0.6,
        -0.4, // u_z[0..6]
    ];
    let (lp, _) = check_fd_grad(&post, &q, 1e-6, 1e-6);

    let draw = post.reconstruct(&q, 101).expect("reconstruct nested3");
    let (_, pass6_jac) = post.forward_transform(&q).expect("fwd");
    let nc_jac = post.non_center_jacobian(&q).expect("nc jac");
    assert_close(
        nc_jac,
        2.0 * 0.9_f64.ln() + 4.0 * 0.6_f64.ln() + 6.0 * 0.4_f64.ln(),
        1e-13,
        "nested3 nc_jac",
    );

    let ref_params = param_env_from_draw(&draw, &model);
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("ref nested3 failed");
    };
    assert_close(
        lp - pass6_jac - nc_jac,
        lp_ref,
        1e-12,
        "nested3 CompiledDensity vs RefInterpreter",
    );

    let init_q = vec![0.0; q.len()];
    let (draws, acc) = run_hmc(&post, &init_q, 0.06, 8, 120, 200, 314);
    assert!(acc > 80, "expected healthy HMC acceptance, got {acc}/200");
    assert!(
        draws
            .iter()
            .all(|d| d.values["w"].iter().all(|x| x.is_finite())
                && d.values["v"].iter().all(|x| x.is_finite())
                && d.values["u"].iter().all(|x| x.is_finite()))
    );
}

#[test]
fn p1_nested_with_user_deterministic_and_non_vectorizable_prior_declined_cleanly() {
    // Subtest A: user deterministic variable `v_shifted = v + 1.0` sitting between parent `v` and child `u`
    let det_src = r"
model nested_det[H, J](h: index[H][J], y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 3.0)
    t1: positive ~ half_normal(3.0)
    t2: positive ~ half_normal(3.0)
    plate g in H {
        v[g] ~ normal(mu, t1)
    }
    v_shifted = v + 1.0
    plate j in J {
        u[j] ~ normal(v_shifted[h[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let m_det = compile_source(det_src, &reg, Some("nested_det")).expect("compile det");
    let plan_det = compile_plan(&m_det, CompileOptions::default()).expect("plan det");
    assert_eq!(plan_det.non_centerings.len(), 2);
    plan_det.replay_certificates().expect("det certs");

    let bound_det = BoundData::new()
        .with_dim("H", 2)
        .with_dim("J", 4)
        .with_indices("h", &[0, 0, 1, 1])
        .with_reals("y", vec![0.5, 1.0, 2.0, 2.5])
        .with_reals("sigma", vec![0.5, 0.5, 0.5, 0.5]);
    let post_det = ReducedPosterior::bind(plan_det, &bound_det).expect("bind nested_det");
    let q_det = vec![
        0.3,
        0.8_f64.ln(),
        0.5_f64.ln(),
        -0.4,
        0.7,
        0.2,
        -0.3,
        0.5,
        -0.1,
    ];
    let (lp_det, _) = check_fd_grad(&post_det, &q_det, 1e-6, 1e-6);
    let draw_det = post_det.reconstruct(&q_det, 7).expect("reconstruct det");
    let (_, jac_det) = post_det.forward_transform(&q_det).expect("fwd det");
    let nc_jac_det = post_det.non_center_jacobian(&q_det).expect("nc jac det");
    let Outcome::Finite(lp_ref_det) = RefInterpreter::new(&m_det).eval_log_density(
        &bound_to_ref_data(&bound_det),
        &param_env_from_draw(&draw_det, &m_det),
    ) else {
        panic!("ref det failed");
    };
    assert_close(
        lp_det - jac_det - nc_jac_det,
        lp_ref_det,
        1e-12,
        "nested_det CompiledDensity vs RefInterpreter",
    );

    // Subtest B: non-vectorizable 2D diagonal gather `M[a[j], b[j]]` in `loc` must decline Pass 5
    // cleanly rather than emitting broken IR that fails with `unbound plate index`!
    let nonvec_src = r"
model nonvec_prior[A, B, J](m: real[A, B], a: index[A][J], b: index[B][J], y: real[J], sigma: positive[J]) {
    t2: positive ~ half_normal(3.0)
    plate j in J {
        u[j] ~ normal(m[a[j], b[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
}
";
    let m_nv = compile_source(nonvec_src, &reg, Some("nonvec_prior")).expect("compile nonvec");
    let plan_nv = compile_plan(&m_nv, CompileOptions::default()).expect("plan nonvec");
    assert!(
        plan_nv.non_centerings.is_empty(),
        "non-vectorizable 2D diagonal gather must decline Pass 5 cleanly"
    );
    plan_nv.replay_certificates().expect("nonvec certs");

    let bound_nv = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 2)
        .with_dim("J", 3)
        .with_reals("m", vec![1.0, 2.0, 3.0, 4.0])
        .with_indices("a", &[0, 1, 1])
        .with_indices("b", &[0, 0, 1])
        .with_reals("y", vec![1.1, 2.9, 4.2])
        .with_reals("sigma", vec![0.5, 0.5, 0.5]);
    let post_nv = ReducedPosterior::bind(plan_nv, &bound_nv).expect("bind nonvec cleanly");
    let q_nv = vec![0.7_f64.ln(), 1.2, 2.8, 3.9];
    let (lp_nv, _) = check_fd_grad(&post_nv, &q_nv, 1e-6, 1e-6);
    let draw_nv = post_nv.reconstruct(&q_nv, 3).expect("reconstruct nonvec");
    let (_, jac_nv) = post_nv.forward_transform(&q_nv).expect("fwd nonvec");
    let Outcome::Finite(lp_ref_nv) = RefInterpreter::new(&m_nv).eval_log_density(
        &bound_to_ref_data(&bound_nv),
        &param_env_from_draw(&draw_nv, &m_nv),
    ) else {
        panic!("ref nonvec failed");
    };
    assert_close(
        lp_nv - jac_nv,
        lp_ref_nv,
        1e-12,
        "nonvec fallback CompiledDensity vs RefInterpreter",
    );
}

fn expr_contains_plate_index(
    density: &numenomics_model::Density<numenomics_model::Constrained>,
    expr: numenomics_model::ExprId,
) -> bool {
    let Some(node) = density.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        numenomics_model::ExprKind::Atom {
            atom: numenomics_model::Atom::PlateIndex(_),
            ..
        } => true,
        numenomics_model::ExprKind::Atom { .. } => false,
        numenomics_model::ExprKind::Map { args, .. }
        | numenomics_model::ExprKind::Call { args, .. } => {
            args.iter().any(|&a| expr_contains_plate_index(density, a))
        }
        numenomics_model::ExprKind::Reduce { arg, .. } => expr_contains_plate_index(density, *arg),
        numenomics_model::ExprKind::Gather { source, index, .. } => {
            expr_contains_plate_index(density, *source)
                || expr_contains_plate_index(density, *index)
        }
        numenomics_model::ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_contains_plate_index(density, e)),
        numenomics_model::ExprKind::Scan { init, body, .. } => {
            expr_contains_plate_index(density, *init) || expr_contains_plate_index(density, *body)
        }
        numenomics_model::ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            exprs.iter().any(|&e| expr_contains_plate_index(density, e))
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn p1_tcb_rejects_tampered_nc_loc_dv_init_colliding_name_and_det_self_loop() {
    use numenomics_cert::{
        CertError, CertWitness, RULE_NON_CENTER, RewriteCertificate, THEOREM_NON_CENTER,
        verify_certificate,
    };
    use numenomics_model::{Atom, ExprId, ExprKind, MapOp, SourceSpan};

    let reg = ModuleRegistry::new();

    // 1. Nested model: `post_constrained.deterministic_vars` must carry ZERO dangling PlateIndex.
    let nested_src = r"
model nested2[H, J](h: index[H][J], y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    t1: positive ~ half_normal(5.0)
    t2: positive ~ half_normal(5.0)
    plate g in H {
        v[g] ~ normal(mu, t1)
    }
    plate j in J {
        u[j] ~ normal(v[h[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
}
";
    let model = compile_source(nested_src, &reg, Some("nested2")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    plan.replay_certificates().expect("clean plan replays");

    for dv in &plan.post_constrained.deterministic_vars {
        let init = dv.init.expect("det init");
        assert!(
            !expr_contains_plate_index(&plan.post_constrained, init),
            "deterministic var `{}` must be plate-free in post_constrained",
            dv.name
        );
    }

    let bound = BoundData::new()
        .with_dim("H", 2)
        .with_dim("J", 4)
        .with_indices("h", &[0, 0, 1, 1])
        .with_reals("y", vec![0.1, 0.2, 1.1, 1.2])
        .with_reals("sigma", vec![0.5, 0.5, 0.5, 0.5]);

    // Tamper A: corrupt `plan.non_centerings[1].loc` without touching `post` -> must fail BOTH
    // `replay_certificates()` AND `ReducedPosterior::bind()`.
    let mut bad_loc_plan = plan.clone();
    bad_loc_plan.non_centerings[1].loc = ExprId(0);
    assert!(
        matches!(
            bad_loc_plan.replay_certificates(),
            Err(CertError::InvalidNonCenter(_))
        ),
        "tampering NonCenterRewrite.loc must fail replay_certificates()"
    );
    assert!(
        ReducedPosterior::bind(bad_loc_plan, &bound).is_err(),
        "tampered NonCenterRewrite.loc must fail ReducedPosterior::bind()"
    );

    // Tamper B: corrupt `dv.init` in `post` to use wrong loc `ExprId(0)` and reseal certificate ->
    // `verify_certificate` must reject it.
    let pre_u = &plan.non_centerings[0].rewrite.post;
    let nc_u = &plan.non_centerings[1];
    let CertWitness::NonCenter(w_u) = &nc_u.certificate.witness else {
        panic!("expected NonCenterWitness");
    };
    let mut bad_dv_post = nc_u.rewrite.post.clone();
    let z_ref = bad_dv_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(w_u.non_centered_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let mul = bad_dv_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![nc_u.scale, z_ref],
        },
        SourceSpan::SYNTHETIC,
    );
    let bad_init = bad_dv_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![ExprId(0), mul],
        },
        SourceSpan::SYNTHETIC,
    );
    bad_dv_post.deterministic_vars.last_mut().unwrap().init = Some(bad_init);
    let bad_dv_cert = RewriteCertificate::seal(
        RULE_NON_CENTER,
        THEOREM_NON_CENTER,
        pre_u.model_hash,
        pre_u.content_hash(),
        bad_dv_post.content_hash(),
        CertWitness::NonCenter(w_u.clone()),
    );
    assert!(
        matches!(
            verify_certificate(pre_u, &bad_dv_post, &bad_dv_cert),
            Err(CertError::InvalidNonCenter(_))
        ),
        "tampered dv.init loc must fail TCB verify_certificate()"
    );

    // Tamper C: put raw PlateIndex-containing `w_u.loc` into `dv.init` and reseal -> TCB must reject.
    let mut raw_plate_post = nc_u.rewrite.post.clone();
    let z_ref2 = raw_plate_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(w_u.non_centered_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let mul2 = raw_plate_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![w_u.scale, z_ref2],
        },
        SourceSpan::SYNTHETIC,
    );
    let raw_init = raw_plate_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![w_u.loc, mul2],
        },
        SourceSpan::SYNTHETIC,
    );
    raw_plate_post.deterministic_vars.last_mut().unwrap().init = Some(raw_init);
    let raw_plate_cert = RewriteCertificate::seal(
        RULE_NON_CENTER,
        THEOREM_NON_CENTER,
        pre_u.model_hash,
        pre_u.content_hash(),
        raw_plate_post.content_hash(),
        CertWitness::NonCenter(w_u.clone()),
    );
    assert!(
        matches!(
            verify_certificate(pre_u, &raw_plate_post, &raw_plate_cert),
            Err(CertError::InvalidNonCenter(_))
        ),
        "dangling PlateIndex in post.deterministic_vars must fail TCB verify_certificate()"
    );

    // Tamper D: rename non-centered state variable to collide with existing `theta_z` in `pre` ->
    // TCB must reject with InvalidNonCenter.
    let collide_src = r"
model collide_tcb[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        theta_z[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + theta_z[j], sigma[j])
    }
}
";
    let m_col = compile_source(collide_src, &reg, Some("collide_tcb")).expect("compile");
    let plan_col = compile_plan(&m_col, CompileOptions::default()).expect("plan");
    let nc_col = &plan_col.non_centerings[0];
    let mut colliding_post = nc_col.rewrite.post.clone();
    colliding_post
        .state_vars
        .iter_mut()
        .find(|v| v.id == nc_col.non_centered_var)
        .unwrap()
        .name = "theta_z".to_owned();
    let colliding_cert = RewriteCertificate::seal(
        RULE_NON_CENTER,
        THEOREM_NON_CENTER,
        plan_col.pre_density.model_hash,
        plan_col.pre_density.content_hash(),
        colliding_post.content_hash(),
        nc_col.certificate.witness.clone(),
    );
    assert!(
        matches!(
            verify_certificate(&plan_col.pre_density, &colliding_post, &colliding_cert),
            Err(CertError::InvalidNonCenter(_))
        ),
        "colliding non_centered_var name must fail TCB verify_certificate()"
    );

    // Tamper E: direct self-loop in `post_constrained.deterministic_vars` must report a cycle.
    let mut cycle_plan = plan.clone();
    cycle_plan.non_centerings.clear();
    let dv_id = cycle_plan.post_constrained.deterministic_vars[0].id;
    let self_ref = cycle_plan.post_constrained.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(dv_id),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    cycle_plan.post_constrained.deterministic_vars[0].init = Some(self_ref);
    cycle_plan.pre_density = cycle_plan.post_constrained.clone();
    let err = ReducedPosterior::bind(cycle_plan, &bound).expect_err("self-loop must error");
    assert!(
        err.contains("cyclic deterministic variable dependency"),
        "expected cycle error, got: {err}"
    );

    // Tamper F: mutate `nc.plate_dim` or `nc.std_prior_factor_id` -> both `replay_certificates()`
    // and `ReducedPosterior::bind()` must reject it.
    let mut bad_dim_plan = plan.clone();
    bad_dim_plan.non_centerings[1].plate_dim = plan.non_centerings[0].plate_dim;
    assert!(
        matches!(
            bad_dim_plan.replay_certificates(),
            Err(CertError::InvalidNonCenter(_))
        ),
        "tampered NonCenterRewrite.plate_dim must fail replay_certificates()"
    );
    assert!(
        ReducedPosterior::bind(bad_dim_plan, &bound).is_err(),
        "tampered NonCenterRewrite.plate_dim must fail ReducedPosterior::bind()"
    );

    let mut bad_fid_plan = plan.clone();
    bad_fid_plan.non_centerings[1].std_prior_factor_id = plan.non_centerings[0].std_prior_factor_id;
    assert!(
        matches!(
            bad_fid_plan.replay_certificates(),
            Err(CertError::InvalidNonCenter(_))
        ),
        "tampered NonCenterRewrite.std_prior_factor_id must fail replay_certificates()"
    );
    assert!(
        ReducedPosterior::bind(bad_fid_plan, &bound).is_err(),
        "tampered NonCenterRewrite.std_prior_factor_id must fail ReducedPosterior::bind()"
    );

    // Tamper G: rename deterministic `binding.name` to existing parameter `"mu"` (and reseal) ->
    // `verify_certificate` must reject it.
    let mut renamed_det_post = nc_u.rewrite.post.clone();
    renamed_det_post.deterministic_vars.last_mut().unwrap().name = "mu".to_owned();
    let renamed_det_cert = RewriteCertificate::seal(
        RULE_NON_CENTER,
        THEOREM_NON_CENTER,
        pre_u.model_hash,
        pre_u.content_hash(),
        renamed_det_post.content_hash(),
        CertWitness::NonCenter(w_u.clone()),
    );
    assert!(
        matches!(
            verify_certificate(pre_u, &renamed_det_post, &renamed_det_cert),
            Err(CertError::InvalidNonCenter(_))
        ),
        "renaming deterministic binding to `mu` must fail TCB verify_certificate()"
    );
}
