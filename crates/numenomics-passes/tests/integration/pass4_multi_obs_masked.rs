//! Comprehensive soundness, decline, NaN-safety, and tamper-rejection tests for Pass 4
//! multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)` elimination
//! (`RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG` / `NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`).

use numenomics_cert::{
    CertError, CertWitness, LogQuadMultiObsBlockDiagWitness, MultiObsFactorWitness,
    RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RewriteCertificate, THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    verify_certificate,
};
use numenomics_model::{
    Atom, DistModifier, ExprKind, FactorKind, KernelKind, Literal, Outcome, Posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};

const EXPOSURE_MEASUREMENT_ERROR_SRC: &str = r"
model exposure_me[N](
    x_meas: real[N],
    se: positive[N],
    x_missing: bool[N],
    y: real[N]
) {
    mu_x ~ normal(0.0, 5.0)
    sigma_x: positive ~ half_normal(2.0)
    alpha ~ normal(0.0, 5.0)
    beta ~ normal(0.0, 2.0)
    sigma_y: positive ~ half_normal(2.0)
    plate i in N {
        x_true[i] ~ normal(mu_x, sigma_x)
        observe x_meas[i] ~ normal(x_true[i], se[i]) | mi(x_missing[i])
        observe y[i] ~ normal(alpha + beta * x_true[i], sigma_y)
    }
}
";

#[test]
fn multi_obs_masked_fires_certifies_and_handles_nan_missing_entries() {
    let reg = ModuleRegistry::new();
    let model = compile_source(EXPOSURE_MEASUREMENT_ERROR_SRC, &reg, None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

    assert!(plan.eliminations.is_empty());
    assert_eq!(plan.multi_obs_eliminations.len(), 1);
    let elim = &plan.multi_obs_eliminations[0];
    assert_eq!(elim.eliminated_name, "x_true");
    assert_eq!(elim.obs_factors.len(), 2);
    assert_eq!(elim.certificate.rule_id, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG);
    assert_eq!(
        elim.certificate.theorem,
        THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG
    );
    assert_eq!(plan.post_constrained.state_vars.len(), 5);

    let steps = plan.replay_certificates().expect("replay certificates");
    assert_eq!(steps.len(), 1);
    assert_eq!(
        steps[0].certificate.rule_id,
        RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG
    );

    // Bind with ACTUAL f64::NAN at missing x_meas entries!
    let data = BoundData::new()
        .with_dim("N", 6)
        .with_reals("x_meas", vec![1.0, f64::NAN, -0.5, f64::NAN, 2.1, 0.3])
        .with_reals("se", vec![0.2, 0.3, 0.25, 0.4, 0.15, 0.5])
        .with_ints("x_missing", vec![0, 1, 0, 1, 0, 0])
        .with_reals("y", vec![2.3, 0.7, -0.9, 1.4, 4.5, 0.8]);

    let post = ReducedPosterior::bind(plan, &data).expect("bind with NaN missing values");
    assert_eq!(post.layout().total_dim, 5);

    let q = [0.2, -0.3, 0.5, 1.1, -0.4];
    let mut g = [0.0; 5];
    let mut ev = post.evaluator();
    match ev.value_grad(&q, &mut g) {
        Outcome::Finite(lp) => {
            assert!(lp.is_finite(), "logp must be finite, got {lp}");
            assert!(
                g.iter().all(|v| v.is_finite()),
                "grad must be finite: {g:?}"
            );
        }
        other => panic!("expected Finite outcome, got {other:?}"),
    }

    // Also test exact zero slope `beta = 0.0` (coord 3 in unconstrained space)!
    let q_zero_slope = [0.2, -0.3, 0.5, 0.0, -0.4];
    let mut g_zero = [0.0; 5];
    match ev.value_grad(&q_zero_slope, &mut g_zero) {
        Outcome::Finite(lp) => {
            assert!(lp.is_finite(), "logp at beta=0 must be finite, got {lp}");
            assert!(
                g_zero.iter().all(|v| v.is_finite()),
                "grad at beta=0 must be finite: {g_zero:?}"
            );
        }
        other => panic!("expected Finite outcome at beta=0, got {other:?}"),
    }

    // Reconstruct x_true and verify all 6 entries are finite.
    let draw = post.reconstruct(&q, 42).expect("reconstruct");
    let x_true = draw.values.get("x_true").expect("x_true reconstructed");
    assert_eq!(x_true.len(), 6);
    assert!(x_true.iter().all(|v| v.is_finite()));

    // Unmasked NaN MUST be rejected at bind time!
    let bad_data = BoundData::new()
        .with_dim("N", 6)
        .with_reals("x_meas", vec![f64::NAN, f64::NAN, -0.5, f64::NAN, 2.1, 0.3])
        .with_reals("se", vec![0.2, 0.3, 0.25, 0.4, 0.15, 0.5])
        .with_ints("x_missing", vec![0, 1, 0, 1, 0, 0])
        .with_reals("y", vec![2.3, 0.7, -0.9, 1.4, 4.5, 0.8]);
    let plan2 = compile_plan(&model, CompileOptions::default()).expect("plan2");
    assert!(
        ReducedPosterior::bind(plan2, &bad_data).is_err(),
        "unmasked NaN in x_meas must fail bind"
    );
}

#[test]
fn all_missing_group_has_zero_marginal_and_exact_prior_conditional() {
    let src = r"
model all_missing[N](x_meas: real[N], se: positive[N], x_missing: bool[N]) {
    mu_x ~ normal(0.0, 5.0)
    sigma_x: positive ~ half_normal(2.0)
    plate i in N {
        x_true[i] ~ normal(mu_x, sigma_x)
        observe x_meas[i] ~ normal(x_true[i], se[i]) | mi(x_missing[i])
    }
}
";
    let prior_only_src = r"
model prior_only() {
    mu_x ~ normal(0.0, 5.0)
    sigma_x: positive ~ half_normal(2.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, None).expect("compile all_missing");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.multi_obs_eliminations.len(), 1);

    let data = BoundData::new()
        .with_dim("N", 5)
        .with_reals("x_meas", vec![f64::NAN; 5])
        .with_reals("se", vec![0.5; 5])
        .with_ints("x_missing", vec![1; 5]);
    let post = ReducedPosterior::bind(plan, &data).expect("bind all_missing");

    let prior_model = compile_source(prior_only_src, &reg, None).expect("compile prior_only");
    let prior_plan = compile_plan(&prior_model, CompileOptions::default()).expect("prior_plan");
    let prior_post = ReducedPosterior::bind(prior_plan, &BoundData::new()).expect("bind prior");

    let q = [1.35, -0.25];
    let mut g1 = [0.0; 2];
    let mut g2 = [0.0; 2];
    let Outcome::Finite(lp_all_miss) = post.evaluator().value_grad(&q, &mut g1) else {
        panic!("expected finite all_missing logp");
    };
    let Outcome::Finite(lp_prior) = prior_post.evaluator().value_grad(&q, &mut g2) else {
        panic!("expected finite prior_only logp");
    };
    assert!(
        (lp_all_miss - lp_prior).abs() < 1e-13,
        "all-missing marginal contribution must be identically 0: {lp_all_miss} vs {lp_prior}"
    );
    for (a, b) in g1.iter().zip(&g2) {
        assert!((a - b).abs() < 1e-13, "grad mismatch: {a} vs {b}");
    }

    // Conditional moments must equal exact prior (mu_x, sigma_x)!
    let expected_mu = q[0];
    let expected_sd = q[1].exp();
    let moments = post
        .conditional_multi_obs_moments(&q, 0)
        .expect("conditional moments");
    assert_eq!(moments.len(), 5);
    for (m, s) in moments {
        assert!((m - expected_mu).abs() < 1e-14, "mean {m} != {expected_mu}");
        assert!((s - expected_sd).abs() < 1e-14, "sd {s} != {expected_sd}");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass4_declines_unsound_modifiers_nonlinearity_and_heteroscedasticity() {
    let reg = ModuleRegistry::new();

    let decline_cases = [
        (
            "trunc_modifier",
            r"
model m[N](x_meas: real[N], se: positive[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | trunc(0.0, 10.0)
        observe y[i] ~ normal(x[i], sigma)
    }
}
",
        ),
        (
            "cens_modifier",
            r"
model m[N](x_meas: real[N], se: positive[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | cens(0.0, _)
        observe y[i] ~ normal(x[i], sigma)
    }
}
",
        ),
        (
            "weight_modifier",
            r"
model m[N](x_meas: real[N], se: positive[N], w: real[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | weight(w[i])
        observe y[i] ~ normal(x[i], sigma)
    }
}
",
        ),
        (
            "chained_mi_and_weight",
            r"
model m[N](x_meas: real[N], se: positive[N], miss: bool[N], w: real[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | mi(miss[i]) | weight(w[i])
        observe y[i] ~ normal(x[i], sigma)
    }
}
",
        ),
        (
            "nonlinear_square",
            r"
model m[N](x_meas: real[N], se: positive[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i])
        observe y[i] ~ normal(x[i] * x[i], sigma)
    }
}
",
        ),
        (
            "heteroscedastic_sigma_of_x",
            r"
model m[N](x_meas: real[N], se: positive[N], y: real[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i])
        observe y[i] ~ normal(0.0, exp(x[i]))
    }
}
",
        ),
    ];

    for (label, src) in decline_cases {
        let model = compile_source(src, &reg, None)
            .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("{label}: plan failed: {e}"));
        assert!(
            plan.eliminations.is_empty() && plan.multi_obs_eliminations.is_empty(),
            "{label}: Pass 4 must decline elimination, got elim={} multi_obs={}",
            plan.eliminations.len(),
            plan.multi_obs_eliminations.len()
        );
    }

    // Parameter-dependent `| mi(...)` is rejected at Pass 0 static check (and by Pass 4 / checker).
    let param_mi_src = r"
model m[N](x_meas: real[N], se: positive[N]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    thresh ~ normal(0.0, 1.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | mi(thresh > 0.0)
    }
}
";
    let err = compile_source(param_mi_src, &reg, None)
        .expect_err("parameter-dependent `| mi(...)` must be rejected by static stage checker");
    assert!(
        err.to_string().contains("StageViolation") || err.to_string().contains("Static or Data"),
        "expected StageViolation error, got: {err}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn coordinated_wrapper_and_witness_tampering_rejected_by_bind_and_checker() {
    let reg = ModuleRegistry::new();
    let model = compile_source(EXPOSURE_MEASUREMENT_ERROR_SRC, &reg, None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let data = BoundData::new()
        .with_dim("N", 4)
        .with_reals("x_meas", vec![1.0, f64::NAN, -0.5, 0.2])
        .with_reals("se", vec![0.2, 0.3, 0.25, 0.4])
        .with_ints("x_missing", vec![0, 1, 0, 0])
        .with_reals("y", vec![2.1, 0.5, -0.8, 0.3]);

    // 1. Tamper wrapper `negate_slope` without changing cert -> bind must reject!
    let mut bad_sign = plan.clone();
    bad_sign.multi_obs_eliminations[0].obs_factors[1].negate_slope = true;
    assert!(
        ReducedPosterior::bind(bad_sign, &data).is_err(),
        "tampered negate_slope wrapper field must fail bind"
    );

    // 2. Tamper wrapper `missing_mask` -> bind must reject!
    let mut bad_mask = plan.clone();
    bad_mask.multi_obs_eliminations[0].obs_factors[0].missing_mask = None;
    assert!(
        ReducedPosterior::bind(bad_mask, &data).is_err(),
        "tampered missing_mask wrapper field must fail bind"
    );

    // 3. Tamper wrapper `prior_mean` -> bind must reject!
    let mut bad_prior = plan.clone();
    bad_prior.multi_obs_eliminations[0].prior_mean = bad_prior.multi_obs_eliminations[0].prior_sd;
    assert!(
        ReducedPosterior::bind(bad_prior, &data).is_err(),
        "tampered prior_mean wrapper field must fail bind"
    );

    // 4. Tamper wrapper `rewrite.reconstruct` linear expr -> bind must reject!
    let mut bad_recon = plan.clone();
    let bogus_expr = bad_recon.multi_obs_eliminations[0].prior_sd;
    if let KernelKind::GaussianConditional { linear, .. } =
        &mut bad_recon.multi_obs_eliminations[0].rewrite.reconstruct.kind
    {
        *linear = bogus_expr;
    }
    assert!(
        ReducedPosterior::bind(bad_recon, &data).is_err(),
        "tampered reconstruction kernel linear expr must fail bind"
    );

    // 5. Direct checker forgery: swap pre's `| mi` modifier to a parameter-dependent mask
    //    and re-seal the certificate -> trusted `verify_certificate` MUST reject!
    let elim = &plan.multi_obs_eliminations[0];
    let CertWitness::LogQuadMultiObsBlockDiag(orig_w) = &elim.certificate.witness else {
        panic!("expected LogQuadMultiObsBlockDiag witness");
    };
    let mut forged_pre = plan.pre_density.clone();
    let alpha_var = forged_pre
        .state_vars
        .iter()
        .find(|v| v.name == "alpha")
        .expect("alpha")
        .id;
    let alpha_ref = forged_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha_var),
            dims: Vec::new(),
        },
        forged_pre.factors[0].span,
    );
    let zero_lit = forged_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        forged_pre.factors[0].span,
    );
    let param_mask = forged_pre.exprs.push(
        ExprKind::Map {
            op: numenomics_model::MapOp::Gt,
            args: vec![alpha_ref, zero_lit],
        },
        forged_pre.factors[0].span,
    );
    let obs0_fid = orig_w.obs_factors[0].factor_id;
    for f in &mut forged_pre.factors {
        if f.id == obs0_fid {
            f.modifier = Some(DistModifier::Mi {
                is_missing: param_mask,
            });
        }
    }
    let mut forged_post = elim.rewrite.post.clone();
    forged_post.exprs = forged_pre.exprs.clone();
    let forged_w = LogQuadMultiObsBlockDiagWitness {
        obs_factors: orig_w
            .obs_factors
            .iter()
            .enumerate()
            .map(|(idx, f)| MultiObsFactorWitness {
                missing_mask: if idx == 0 {
                    Some(param_mask)
                } else {
                    f.missing_mask
                },
                ..f.clone()
            })
            .collect(),
        ..orig_w.clone()
    };
    if let Some(mf) = forged_post
        .factors
        .iter_mut()
        .find(|f| f.id == orig_w.marginal_factor_id)
        && let FactorKind::Potential { expr, .. } = &mut mf.kind
    {
        *expr = param_mask;
    }
    let forged_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        forged_pre.model_hash,
        forged_pre.content_hash(),
        forged_post.content_hash(),
        CertWitness::LogQuadMultiObsBlockDiag(forged_w),
    );
    let err = verify_certificate(&forged_pre, &forged_post, &forged_cert)
        .expect_err("forged parameter-dependent mask must be rejected by verify_certificate");
    assert!(
        matches!(err, CertError::InvalidObsFactor(_)),
        "expected InvalidObsFactor for parameter-dependent mask, got {err:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn duplicate_factor_id_in_pre_or_post_is_rejected_by_checker_check_model_and_bind() {
    let src = r"
model dup_fid[N](
    y1: real[N],
    ms: bool[N],
    y2: real[N],
    w: real[N]
) {
    mu ~ normal(0.0, 3.0)
    tau: positive ~ half_normal(2.0)
    al ~ normal(0.0, 3.0)
    be ~ normal(0.0, 2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe y1[i] ~ normal(x[i], 1.0) | mi(ms[i])
        observe y2[i] ~ normal(al + be * x[i], 1.0)
        observe w[i] ~ normal(al, 1.0)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.multi_obs_eliminations.len(), 1);
    let elim = &plan.multi_obs_eliminations[0];
    let CertWitness::LogQuadMultiObsBlockDiag(orig_w) = &elim.certificate.witness else {
        panic!("expected LogQuadMultiObsBlockDiag witness");
    };
    let y1_fid = orig_w.obs_factors[0].factor_id;
    let w_var = model.var_by_name("w").expect("w").id;
    let w_fid = model
        .factors
        .iter()
        .find(|f| match &f.kind {
            FactorKind::Dist { value, .. } => matches!(
                model.exprs.get(*value).map(|n| &n.kind),
                Some(ExprKind::Gather { source, .. })
                    if matches!(
                        model.exprs.get(*source).map(|n| &n.kind),
                        Some(ExprKind::Atom { atom: Atom::Ref(vid), .. }) if *vid == w_var
                    )
            ),
            _ => false,
        })
        .expect("w factor")
        .id;
    assert_ne!(w_fid, y1_fid);

    // 1. Pass 0 `check_model` must reject duplicate FactorId in `model.factors`.
    let mut bad_model = model.clone();
    for f in &mut bad_model.factors {
        if f.id == w_fid {
            f.id = y1_fid;
        }
    }
    let check_errs = numenomics_model::check_model(&bad_model)
        .expect_err("check_model must reject duplicate FactorId");
    assert!(
        check_errs
            .iter()
            .any(|e| e.message.contains("duplicate factor id")),
        "expected duplicate factor id check error, got {check_errs:?}"
    );

    // 2. Forging duplicate FactorId in `pre.factors` so surviving `w` collides with eliminated `y1`
    //    and silently drops `w` in `post.factors` must be rejected by `verify_certificate`,
    //    `replay_certificates`, and `ReducedPosterior::bind`.
    let mut forged_pre = plan.pre_density.clone();
    for f in &mut forged_pre.factors {
        if f.id == w_fid {
            f.id = y1_fid;
        }
    }
    let mut forged_post = elim.rewrite.post.clone();
    forged_post.factors.retain(|f| f.id != w_fid);

    let forged_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        forged_pre.model_hash,
        forged_pre.content_hash(),
        forged_post.content_hash(),
        CertWitness::LogQuadMultiObsBlockDiag(orig_w.clone()),
    );
    let err = verify_certificate(&forged_pre, &forged_post, &forged_cert)
        .expect_err("verify_certificate must reject duplicate FactorId in pre.factors");
    assert!(
        matches!(err, CertError::InvalidPostFactors(ref m) if m.contains("duplicate factor id")),
        "expected duplicate factor id error, got {err:?}"
    );

    let mut forged_plan = plan.clone();
    forged_plan.pre_density = forged_pre;
    forged_plan.post_constrained = forged_post.clone();
    forged_plan.multi_obs_eliminations[0].rewrite.post = forged_post;
    forged_plan.multi_obs_eliminations[0].certificate = forged_cert;
    assert!(
        forged_plan.replay_certificates().is_err(),
        "replay_certificates must reject duplicate FactorId"
    );
    let data = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y1", vec![1.0, f64::NAN, 2.0])
        .with_ints("ms", vec![0, 1, 0])
        .with_reals("y2", vec![0.5, 0.2, 1.1])
        .with_reals("w", vec![0.3, -0.1, 0.4]);
    assert!(
        ReducedPosterior::bind(forged_plan, &data).is_err(),
        "ReducedPosterior::bind must reject duplicate FactorId"
    );

    // 3. Duplicate FactorId in `post.factors` must also be rejected by `verify_certificate`.
    let mut dup_post = elim.rewrite.post.clone();
    let dup_factor = dup_post.factors[0].clone();
    dup_post.factors.push(dup_factor);
    let dup_post_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
        plan.pre_density.model_hash,
        plan.pre_density.content_hash(),
        dup_post.content_hash(),
        CertWitness::LogQuadMultiObsBlockDiag(orig_w.clone()),
    );
    let err = verify_certificate(&plan.pre_density, &dup_post, &dup_post_cert)
        .expect_err("verify_certificate must reject duplicate FactorId in post.factors");
    assert!(
        matches!(err, CertError::InvalidPostFactors(ref m) if m.contains("duplicate factor id")),
        "expected duplicate factor id error in post, got {err:?}"
    );
}

#[test]
fn mi_column_also_used_as_predictor_rejects_nan_at_bind() {
    let reg = ModuleRegistry::new();
    let data = BoundData::new()
        .with_dim("N", 3)
        .with_reals("xm", vec![1.0, f64::NAN, 2.0])
        .with_ints("ms", vec![0, 1, 0])
        .with_reals("y", vec![0.5, 0.2, 1.0]);

    // Counterexample A: `xm` is `| mi`-guarded on one observation AND used in `select(xm[i] > 0.0, ...)`
    // in a separate observation factor. Must fail bind with non-finite error!
    let src_a = r"
model mi_pred_a[N](xm: real[N], ms: bool[N], y: real[N]) {
    mu ~ normal(0.0, 3.0)
    tau: positive ~ half_normal(2.0)
    b ~ normal(0.0, 2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe xm[i] ~ normal(x[i], 1.0) | mi(ms[i])
        observe y[i] ~ normal(b * select(xm[i] > 0.0, 1.0, 0.0), 1.0)
    }
}
";
    let model_a = compile_source(src_a, &reg, None).expect("compile src_a");
    let plan_a = compile_plan(&model_a, CompileOptions::default()).expect("plan src_a");
    let err_a = ReducedPosterior::bind(plan_a, &data)
        .expect_err("NaN in `xm` also used as predictor must fail bind");
    assert!(
        err_a.contains("non-finite"),
        "expected non-finite error for src_a, got: {err_a}"
    );

    // Counterexample B: `xm` is `| mi`-guarded AND used inside the affine offset of a second
    // multi-obs factor on `x`. Must fail bind with non-finite error!
    let src_b = r"
model mi_pred_b[N](xm: real[N], ms: bool[N], y: real[N]) {
    mu ~ normal(0.0, 3.0)
    tau: positive ~ half_normal(2.0)
    b ~ normal(0.0, 2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe xm[i] ~ normal(x[i], 1.0) | mi(ms[i])
        observe y[i] ~ normal(x[i] + b * select(xm[i] > 0.0, 1.0, 0.0), 1.0)
    }
}
";
    let model_b = compile_source(src_b, &reg, None).expect("compile src_b");
    let plan_b = compile_plan(&model_b, CompileOptions::default()).expect("plan src_b");
    assert_eq!(plan_b.multi_obs_eliminations.len(), 1);
    let err_b = ReducedPosterior::bind(plan_b, &data)
        .expect_err("NaN in `xm` also used in affine offset must fail bind");
    assert!(
        err_b.contains("non-finite"),
        "expected non-finite error for src_b, got: {err_b}"
    );

    // P3-1: Integer-encoded observed data in `BoundData::ints` is accepted for `real[N]` observations.
    let int_obs_model =
        compile_source(EXPOSURE_MEASUREMENT_ERROR_SRC, &reg, None).expect("compile");
    let int_obs_plan = compile_plan(&int_obs_model, CompileOptions::default()).expect("plan");
    let int_obs_data = BoundData::new()
        .with_dim("N", 3)
        .with_reals("x_meas", vec![1.0, f64::NAN, 2.0])
        .with_reals("se", vec![0.3, 0.4, 0.5])
        .with_ints("x_missing", vec![0, 1, 0])
        .with_ints("y", vec![1, 2, 3]);
    let post = ReducedPosterior::bind(int_obs_plan, &int_obs_data)
        .expect("int-encoded real observation data must bind cleanly");
    let mut g = [0.0; 5];
    assert!(matches!(
        post.evaluator().value_grad(&[0.1, -0.2, 0.3, 0.5, -0.1], &mut g),
        Outcome::Finite(v) if v.is_finite()
    ));
}

#[test]
fn masked_sigma_and_predictor_nan_bind_parity() {
    use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

    let reg = ModuleRegistry::new();
    let src_dist = r"
model masked_pred_sigma[N](y: real[N], x: real[N], sig: real[N], miss: bool[N]) {
    beta ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ normal(beta * x[i], sig[i]) | mi(miss[i])
    }
}
";
    let model = compile_source(src_dist, &reg, None).expect("compile masked_pred_sigma");
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, f64::NAN, -0.4])
        .with_reals("x", vec![0.5, f64::NAN, 1.5])
        .with_reals("sig", vec![0.8, f64::NAN, 0.6])
        .with_ints("miss", vec![0, 1, 0]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, f64::NAN, -0.4])
        .with_reals("x", vec![0.5, f64::NAN, 1.5])
        .with_reals("sig", vec![0.8, f64::NAN, 0.6])
        .with_bools("miss", &[false, true, false]);
    let post = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("plan"),
        &bound,
    )
    .expect("masked NaN in y/x/sig must bind cleanly");
    let mut g = [0.0];
    let Outcome::Finite(lp_compiled) = post.evaluator().value_grad(&[0.35], &mut g) else {
        panic!("expected finite compiled lp for masked_pred_sigma");
    };
    let Outcome::Finite(lp_ref) = RefInterpreter::new(&model)
        .eval_log_density(&data, &ParamEnv::new().with_real("beta", 0.35))
    else {
        panic!("expected finite ref lp for masked_pred_sigma");
    };
    assert!(
        (lp_compiled - lp_ref).abs() < 1e-11,
        "lp_compiled={lp_compiled} lp_ref={lp_ref}"
    );

    // Unmasked NaN in predictor x or sigma must still fail bind.
    for (field, vals) in [
        ("x", vec![f64::NAN, f64::NAN, 1.5]),
        ("sig", vec![f64::NAN, f64::NAN, 0.6]),
    ] {
        let mut bad = bound.clone();
        bad.reals.insert(field.to_owned(), vals);
        assert!(
            ReducedPosterior::bind(
                compile_plan(&model, CompileOptions::default()).expect("plan"),
                &bad,
            )
            .is_err(),
            "unmasked NaN in `{field}` must fail bind"
        );
    }
}

#[test]
fn masked_custom_dist_nan_bind_parity() {
    use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

    let reg = ModuleRegistry::new();
    let src_custom = r"
dist custom_norm(mu: real, s: real) |val| {
    -0.5 * ((val - mu) / s)^2 - log(s)
}
model masked_custom_dist[N](y: real[N], x: real[N], sig: real[N], miss: bool[N]) {
    beta ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ custom_norm(beta * x[i], sig[i]) | mi(miss[i])
    }
}
";
    let model = compile_source(src_custom, &reg, Some("masked_custom_dist")).expect("compile");
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, f64::NAN, -0.4])
        .with_reals("x", vec![0.5, f64::NAN, 1.5])
        .with_reals("sig", vec![0.8, f64::NAN, 0.6])
        .with_ints("miss", vec![0, 1, 0]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, f64::NAN, -0.4])
        .with_reals("x", vec![0.5, f64::NAN, 1.5])
        .with_reals("sig", vec![0.8, f64::NAN, 0.6])
        .with_bools("miss", &[false, true, false]);
    let post = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("plan"),
        &bound,
    )
    .expect("masked NaN in custom dist y/x/sig must bind cleanly");
    let mut g = [0.0];
    let Outcome::Finite(lp_compiled) = post.evaluator().value_grad(&[0.35], &mut g) else {
        panic!("expected finite compiled lp for masked_custom_dist");
    };
    let Outcome::Finite(lp_ref) = RefInterpreter::new(&model)
        .eval_log_density(&data, &ParamEnv::new().with_real("beta", 0.35))
    else {
        panic!("expected finite ref lp for masked_custom_dist");
    };
    assert!(
        (lp_compiled - lp_ref).abs() < 1e-11,
        "lp_compiled={lp_compiled} lp_ref={lp_ref}"
    );

    let mut bad = bound;
    bad.reals
        .insert("x".to_owned(), vec![f64::NAN, f64::NAN, 1.5]);
    assert!(
        ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bad,
        )
        .is_err(),
        "unmasked NaN in custom dist predictor must fail bind"
    );
}

#[test]
fn nan_computed_missingness_indicator_fails_bind_instead_of_dropping() {
    let reg = ModuleRegistry::new();
    let cases = [
        (
            "nan_mi_dist",
            r"
model nan_mi_dist[N](y: real[N], a: real[N], b: real[N]) {
    mu ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ normal(mu, 1.0) | mi((a[i] / b[i]) > 0.0)
    }
}
",
        ),
        (
            "nan_mi_custom_dist",
            r"
dist custom_norm(mu: real, s: real) |val| {
    -0.5 * ((val - mu) / s)^2 - log(s)
}
model nan_mi_custom_dist[N](y: real[N], a: real[N], b: real[N]) {
    mu ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ custom_norm(mu, 1.0) | mi((a[i] / b[i]) > 0.0)
    }
}
",
        ),
        (
            "nan_mi_multi_obs",
            r"
model nan_mi_multi_obs[N](y: real[N], a: real[N], b: real[N]) {
    mu ~ normal(0.0, 2.0)
    plate i in N {
        x[i] ~ normal(mu, 1.0)
        observe y[i] ~ normal(x[i], 1.0) | mi((a[i] / b[i]) > 0.0)
    }
}
",
        ),
    ];

    let bound = BoundData::new()
        .with_dim("N", 1)
        .with_reals("y", vec![1.0])
        .with_reals("a", vec![0.0])
        .with_reals("b", vec![0.0]);

    for (name, src) in cases {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let err = ReducedPosterior::bind(plan, &bound).expect_err(&format!(
            "`{name}`: NaN missingness indicator `(0/0) > 0` must fail bind instead of silently dropping"
        ));
        assert!(
            err.contains("non-finite"),
            "`{name}`: expected non-finite mi(...) error, got: {err}"
        );
    }
}
