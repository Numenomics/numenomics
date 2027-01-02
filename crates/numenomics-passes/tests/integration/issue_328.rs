//! Negative tampering regression suite for P0 issue `Numenomics/numenomics#328`:
//! 1. Mutated surviving `ExprId` in `post.exprs` rejected by `verify_hmm_marginal`
//!    (`ensure_exprs_preserved` via shared `ensure_frame_preserved`).
//! 2. Forged HMM & centered MV marginal factors (non-empty `plates`, `modifier.is_some()`,
//!    `FactorKind::Table`, wrong kernel name, wrong/swapped witness args, wrong `obs_var`)
//!    rejected by `verify_hmm_marginal` and `verify_logquad_block_diag_mv`.
//! 3. Tampered frame fields (`dims`, `data_vars`, `deterministic_vars`, `user_odes`)
//!    rejected across ALL Pass 1/3/4/5 certificate verifiers.
//! 4. Mismatched `HmmMarginalElimination` wrappers (mutated `obs_var`, `obs_var_name`,
//!    `emission_sigma_per_state`, `init_probs_var`, `discrete_name`, `reconstruct.kind`)
//!    rejected by BOTH `CompiledPlan::replay_certificates()` and `ReducedPosterior::bind()`.

#![allow(clippy::too_many_lines)]

use numenomics_cert::{
    CertError, CertWitness, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG_MV, RewriteCertificate,
    THEOREM_HMM_MARGINAL, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Density, Dim, DimId, DimKind, DistModifier, Dtype, ExprId, ExprKind,
    ExprStore, FactorId, FactorKind, KernelId, KernelKind, Literal, PotentialRole, Size,
    SourceSpan, Stage, Support, Ty, UserOdeDef, VarDecl, VarId, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};

const HMM_TWO_OBS_NUM: &str = r"
module test.issue328_hmm

model hmm_two_obs[seq Time, State](y: real[Time], y_alt: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";

const MV_CENTERED_NUM: &str = r"
module test.issue328_mv

model mv_centered[Group, K, Obs: nested(Group, group)](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs],
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, diag(tau) @ l_omega)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

const FP_STABILIZE_NUM: &str = r"
module test.issue328_fp

model fp_m(y: real) {
    x ~ normal(0, 1)
    s = log(1 + exp(x))
    observe y ~ normal(s, 1)
}
";

const CENTERED_1D_NUM: &str = r"
module test.issue328_c1d

model c1d[Group](y: real[Group]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], sigma)
    }
}
";

const MULTI_OBS_1D_NUM: &str = r"
module test.issue328_multi_obs

model multi_obs[Group](y1: real[Group], y2: real[Group]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
        observe y1[g] ~ normal(alpha[g], sigma)
        observe y2[g] ~ normal(alpha[g], sigma)
    }
}
";

const NC_1D_NUM: &str = r"
module test.issue328_nc1d

model nc1d[Group](y: real[Group]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], sigma)
    }
}
";

const NC_MV_NUM: &str = r"
module test.issue328_ncmv

model ncmv[Group, Obs](
    g: index[Group][Obs],
    x: real[Obs],
    y: real[Obs],
) {
    mu_a ~ normal(0, 5)
    tau_a: positive ~ half_normal(2)
    mu_b ~ normal(0, 5)
    tau_b: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate j in Group {
        z_a[j] ~ normal(0, 1)
        z_b[j] ~ normal(0, 1)
    }
    alpha = mu_a + tau_a * z_a
    beta = mu_b + tau_b * z_b
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]] + x[i] * beta[g[i]], sigma)
    }
}
";

const DENSE_GP_NUM: &str = include_str!("../fixtures/gp_rbf_centered.num");

const DYNAMIC_BLOCK_NUM: &str = r"
module test.issue328_dyn

model dyn_block[K = 2, J1, Obs](
    X: real[Obs, K],
    g1: index[J1][Obs],
    y: real[Obs],
) {
    intercept ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    tau_g1: positive ~ half_normal(1.0)
    lam_1 = sigma * tau_g1
    plate k in K {
        z_beta[k] ~ normal(0.0, 1.0)
    }
    plate j1 in J1 {
        z_g1[j1] ~ normal(0.0, 1.0)
    }
    u1 = lam_1 * z_g1
    plate i in Obs {
        observe y[i] ~ normal(intercept + dot(X[i], z_beta) + u1[g1[i]], sigma)
    }
}
";

const PASS5_NON_CENTER_NUM: &str = r"
module test.issue328_nc

model pass5_nc[Group](y: int[Group]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ bernoulli_logit(alpha[g])
    }
}
";

fn compile_and_plan(src: &str, entry: &str) -> numenomics_passes::CompiledPlan {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e:?}"));
    compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("failed to plan `{entry}`: {e:?}"))
}

fn reseal(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    cert: &RewriteCertificate,
    witness: CertWitness,
) -> RewriteCertificate {
    RewriteCertificate::seal(
        &cert.rule_id,
        &cert.theorem,
        cert.model_hash,
        pre.content_hash(),
        post.content_hash(),
        witness,
    )
}

fn forged_dummy_var(id: VarId, name: &str, kind: VarKind, stage: Stage) -> VarDecl {
    VarDecl {
        id,
        name: name.to_owned(),
        kind,
        ty: Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage,
        },
        init: None,
        internal: false,
        span: SourceSpan::SYNTHETIC,
    }
}

fn assert_frame_err(
    label: &str,
    field: &str,
    res: Result<(), CertError>,
    expected_needle: &str,
    extract_msg: fn(&CertError) -> Option<&str>,
) {
    let err = res.expect_err(&format!("{label}: tampered {field} must be rejected"));
    let msg = extract_msg(&err).unwrap_or_else(|| {
        panic!("{label}: tampered {field} returned unexpected CertError variant: {err:?}")
    });
    assert!(
        msg.contains(expected_needle),
        "{label}: tampered {field} error `{msg}` did not mention `{expected_needle}`"
    );
}

fn assert_frame_tampering_rejected(
    label: &str,
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    cert: &RewriteCertificate,
    extract_msg: fn(&CertError) -> Option<&str>,
) {
    // Baseline must verify cleanly.
    verify_certificate(pre, post, cert)
        .unwrap_or_else(|e| panic!("{label}: clean certificate must verify: {e}"));

    // 1. Tampered `post.dims` (re-sealed) must be rejected with the exact frame error.
    let mut bad_dims = post.clone();
    bad_dims.dims.push(Dim {
        id: DimId(9_999),
        name: "forged_dim".to_owned(),
        size: Size::Static(1),
        kind: DimKind::Set,
        span: SourceSpan::SYNTHETIC,
    });
    let cert_dims = reseal(pre, &bad_dims, cert, cert.witness.clone());
    assert_frame_err(
        label,
        "post.dims",
        verify_certificate(pre, &bad_dims, &cert_dims),
        "post.dims",
        extract_msg,
    );

    // 2. Tampered `post.data_vars` (re-sealed) must be rejected with the exact frame error.
    let mut bad_data = post.clone();
    bad_data.data_vars.push(forged_dummy_var(
        VarId(9_998),
        "forged_data",
        VarKind::Data,
        Stage::Data,
    ));
    let cert_data = reseal(pre, &bad_data, cert, cert.witness.clone());
    assert_frame_err(
        label,
        "post.data_vars",
        verify_certificate(pre, &bad_data, &cert_data),
        "post.data_vars",
        extract_msg,
    );

    // 3. Tampered `post.deterministic_vars` (re-sealed) must be rejected with the exact frame error.
    let mut bad_det = post.clone();
    bad_det.deterministic_vars.push(forged_dummy_var(
        VarId(9_997),
        "forged_det",
        VarKind::Deterministic,
        Stage::Param,
    ));
    let cert_det = reseal(pre, &bad_det, cert, cert.witness.clone());
    assert_frame_err(
        label,
        "post.deterministic_vars",
        verify_certificate(pre, &bad_det, &cert_det),
        "deterministic",
        extract_msg,
    );

    // 4. Tampered `post.user_odes` (re-sealed) must be rejected with the exact frame error.
    let mut bad_ode = post.clone();
    let state_dim = pre.dims.first().map_or(DimId(0), |d| d.id);
    bad_ode.user_odes.push(UserOdeDef {
        id: 77,
        time_var: VarId(9_995),
        state_var: VarId(9_996),
        state_dim,
        rhs: ExprId(0),
        stiff: false,
        span: SourceSpan::SYNTHETIC,
    });
    let cert_ode = reseal(pre, &bad_ode, cert, cert.witness.clone());
    assert_frame_err(
        label,
        "post.user_odes",
        verify_certificate(pre, &bad_ode, &cert_ode),
        "post.user_odes",
        extract_msg,
    );
}

fn assert_marginal_role_and_scope_tampering_rejected(
    label: &str,
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    cert: &RewriteCertificate,
    marginal_factor_id: FactorId,
) {
    // Baseline must verify cleanly.
    verify_certificate(pre, post, cert)
        .unwrap_or_else(|e| panic!("{label}: clean certificate must verify: {e}"));

    // 1. Forged `PotentialRole::Observed { is_missing: Some(true), value: None }` -> rejected.
    {
        let mut forged = post.clone();
        let true_expr = forged.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(true)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == marginal_factor_id)
            .expect("marginal factor");
        let FactorKind::Potential { role, .. } = &mut mf.kind else {
            panic!("{label}: expected Potential marginal factor");
        };
        *role = PotentialRole::Observed {
            is_missing: Some(true_expr),
            value: None,
        };
        let cert_f = reseal(pre, &forged, cert, cert.witness.clone());
        match verify_certificate(pre, &forged, &cert_f) {
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("PotentialRole::Raw") => {}
            other => panic!(
                "{label}: forged Observed role must fail with PotentialRole::Raw error, got {other:?}"
            ),
        }
    }

    // 2. Forged `PotentialRole::FlatPrior` -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == marginal_factor_id)
            .expect("marginal factor");
        let FactorKind::Potential { role, .. } = &mut mf.kind else {
            panic!("{label}: expected Potential marginal factor");
        };
        *role = PotentialRole::FlatPrior { target: VarId(0) };
        let cert_f = reseal(pre, &forged, cert, cert.witness.clone());
        match verify_certificate(pre, &forged, &cert_f) {
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("PotentialRole::Raw") => {}
            other => panic!(
                "{label}: forged FlatPrior role must fail with PotentialRole::Raw error, got {other:?}"
            ),
        }
    }

    // 3. Tampered `scope` with an extra variable -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == marginal_factor_id)
            .expect("marginal factor");
        let FactorKind::Potential { scope, .. } = &mut mf.kind else {
            panic!("{label}: expected Potential marginal factor");
        };
        scope.push(VarId(99_999));
        let cert_f = reseal(pre, &forged, cert, cert.witness.clone());
        match verify_certificate(pre, &forged, &cert_f) {
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("scope") => {}
            other => {
                panic!("{label}: extra scope var must fail with scope error, got {other:?}")
            }
        }
    }

    // 4. Cleared `scope` (missing certified variables) -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == marginal_factor_id)
            .expect("marginal factor");
        let FactorKind::Potential { scope, .. } = &mut mf.kind else {
            panic!("{label}: expected Potential marginal factor");
        };
        assert!(
            !scope.is_empty(),
            "{label}: expected non-empty certified scope"
        );
        scope.clear();
        let cert_f = reseal(pre, &forged, cert, cert.witness.clone());
        match verify_certificate(pre, &forged, &cert_f) {
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("scope") => {}
            other => {
                panic!("{label}: cleared scope must fail with scope error, got {other:?}")
            }
        }
    }

    // 5. Unsorted/reversed `scope` (when >= 2 vars) -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == marginal_factor_id)
            .expect("marginal factor");
        let FactorKind::Potential { scope, .. } = &mut mf.kind else {
            panic!("{label}: expected Potential marginal factor");
        };
        if scope.len() >= 2 {
            scope.reverse();
            let cert_f = reseal(pre, &forged, cert, cert.witness.clone());
            match verify_certificate(pre, &forged, &cert_f) {
                Err(CertError::InvalidPostFactors(msg)) if msg.contains("scope") => {}
                other => {
                    panic!("{label}: reversed scope must fail with scope error, got {other:?}")
                }
            }
        }
    }
}

#[test]
fn gap1_hmm_rejects_mutated_surviving_expr() {
    let plan = compile_and_plan(HMM_TWO_OBS_NUM, "hmm_two_obs");
    assert_eq!(plan.hmm_marginals.len(), 1);
    let hmm = &plan.hmm_marginals[0];
    let pre = &plan.pre_density;
    let post = &hmm.rewrite.post;

    // Locate a pre-existing literal expression node (e.g. the `5` in `normal(0, 5)`) and mutate it.
    let mut mutated_idx = None;
    let mut rebuilt = ExprStore::default();
    for (idx, node) in post.exprs.nodes().iter().enumerate() {
        if idx < pre.exprs.len()
            && mutated_idx.is_none()
            && matches!(
                node.kind,
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(_) | Literal::Int(_)),
                    ..
                }
            )
        {
            mutated_idx = Some(idx);
            rebuilt.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(999.0)),
                    dims: Vec::new(),
                },
                node.span,
            );
        } else {
            rebuilt.push(node.kind.clone(), node.span);
        }
    }
    assert!(
        mutated_idx.is_some(),
        "expected a pre-existing literal ExprId to tamper"
    );

    let mut tampered_post = post.clone();
    tampered_post.exprs = rebuilt;
    let cert = reseal(
        pre,
        &tampered_post,
        &hmm.certificate,
        hmm.certificate.witness.clone(),
    );
    assert!(
        matches!(
            verify_certificate(pre, &tampered_post, &cert),
            Err(CertError::InvalidPostFactors(_))
        ),
        "verify_hmm_marginal must reject mutated pre-existing ExprId in post.exprs"
    );
}

#[test]
fn gap2a_hmm_rejects_forged_marginal_factor() {
    let plan = compile_and_plan(HMM_TWO_OBS_NUM, "hmm_two_obs");
    let hmm = &plan.hmm_marginals[0];
    let pre = &plan.pre_density;
    let post = &hmm.rewrite.post;
    let CertWitness::HmmMarginal(w) = &hmm.certificate.witness else {
        panic!("expected HmmMarginalWitness");
    };
    let y_alt_var = pre
        .data_vars
        .iter()
        .find(|v| v.name == "y_alt")
        .expect("y_alt data var")
        .id;

    // 1. Non-empty plates on marginal_factor -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.plates = vec![w.time_dim];
        let cert = reseal(
            pre,
            &forged,
            &hmm.certificate,
            hmm.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 2. Non-empty modifier on marginal_factor -> rejected.
    {
        let mut forged = post.clone();
        let weight_expr = forged.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.modifier = Some(DistModifier::Weight(weight_expr));
        let cert = reseal(
            pre,
            &forged,
            &hmm.certificate,
            hmm.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 3. FactorKind::Table instead of Potential -> rejected.
    {
        let mut forged = post.clone();
        let zero = forged.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.kind = FactorKind::Table {
            finite_vars: Vec::new(),
            logits: zero,
        };
        let cert = reseal(
            pre,
            &forged,
            &hmm.certificate,
            hmm.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 4. Wrong kernel name -> rejected.
    {
        let mut forged = post.clone();
        let mut arg_vars = vec![w.init_probs_var, w.trans_var];
        arg_vars.extend(
            w.emission_args
                .iter()
                .filter_map(numenomics_passes::HmmEmissionArg::var),
        );
        arg_vars.push(w.obs_var);
        let args = arg_vars
            .into_iter()
            .map(|vid| {
                forged.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    SourceSpan::SYNTHETIC,
                )
            })
            .collect();
        let bad_call = forged.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new("forged.hmm_marginal"),
                args,
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        if let FactorKind::Potential { expr, .. } = &mut mf.kind {
            *expr = bad_call;
        }
        let cert = reseal(
            pre,
            &forged,
            &hmm.certificate,
            hmm.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("must call")
        ));
    }

    // 5. Wrong/swapped witness args (wrong obs_var in call) -> rejected.
    {
        let mut forged = post.clone();
        let mut arg_vars = vec![w.init_probs_var, w.trans_var];
        arg_vars.extend(
            w.emission_args
                .iter()
                .filter_map(numenomics_passes::HmmEmissionArg::var),
        );
        arg_vars.push(y_alt_var);
        let args = arg_vars
            .into_iter()
            .map(|vid| {
                forged.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    SourceSpan::SYNTHETIC,
                )
            })
            .collect();
        let bad_call = forged.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_HMM_MARGINAL),
                args,
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        if let FactorKind::Potential { expr, .. } = &mut mf.kind {
            *expr = bad_call;
        }
        let cert = reseal(
            pre,
            &forged,
            &hmm.certificate,
            hmm.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("must call")
        ));
    }

    // 6. Forged witness claiming `obs_var = y_alt` (with matching call & scope) -> rejected against emission factor!
    {
        let mut forged = post.clone();
        let mut arg_vars = vec![w.init_probs_var, w.trans_var];
        arg_vars.extend(
            w.emission_args
                .iter()
                .filter_map(numenomics_passes::HmmEmissionArg::var),
        );
        arg_vars.push(y_alt_var);
        let args = arg_vars
            .iter()
            .map(|&vid| {
                forged.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    SourceSpan::SYNTHETIC,
                )
            })
            .collect();
        let alt_call = forged.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_HMM_MARGINAL),
                args,
            },
            SourceSpan::SYNTHETIC,
        );
        let mut alt_scope = arg_vars;
        alt_scope.sort_unstable();
        alt_scope.dedup();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.kind = FactorKind::Potential {
            expr: alt_call,
            scope: alt_scope,
            role: PotentialRole::Raw,
        };
        let mut bad_w = w.clone();
        bad_w.obs_var = y_alt_var;
        let cert = RewriteCertificate::seal(
            RULE_HMM_MARGINAL,
            THEOREM_HMM_MARGINAL,
            hmm.certificate.model_hash,
            pre.content_hash(),
            forged.content_hash(),
            CertWitness::HmmMarginal(bad_w),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }
}

#[test]
fn gap2b_mv_block_diag_rejects_forged_marginal_factor() {
    let plan = compile_and_plan(MV_CENTERED_NUM, "mv_centered");
    assert_eq!(plan.mv_eliminations.len(), 1);
    let mv = &plan.mv_eliminations[0];
    let pre = &plan.pre_density;
    let post = &mv.rewrite.post;
    let CertWitness::LogQuadBlockDiagMv(w) = &mv.certificate.witness else {
        panic!("expected LogQuadBlockDiagMvWitness");
    };

    // 1. Non-empty plates on marginal_factor -> rejected.
    {
        let mut forged = post.clone();
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.plates = vec![w.group_dim];
        let cert = reseal(
            pre,
            &forged,
            &mv.certificate,
            mv.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 2. Non-empty modifier on marginal_factor -> rejected.
    {
        let mut forged = post.clone();
        let weight_expr = forged.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.5)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.modifier = Some(DistModifier::Weight(weight_expr));
        let cert = reseal(
            pre,
            &forged,
            &mv.certificate,
            mv.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 3. FactorKind::Table instead of Potential -> rejected.
    {
        let mut forged = post.clone();
        let zero = forged.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        mf.kind = FactorKind::Table {
            finite_vars: Vec::new(),
            logits: zero,
        };
        let cert = reseal(
            pre,
            &forged,
            &mv.certificate,
            mv.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 4. Wrong kernel name -> rejected.
    {
        let mut forged = post.clone();
        let mut var_ids = vec![w.prior_mu_var, w.obs_sigma_var];
        if let Some(t) = w.prior_tau_var {
            var_ids.push(t);
        }
        if let Some(c) = w.prior_chol_corr_var {
            var_ids.push(c);
        }
        let args: Vec<_> = var_ids
            .into_iter()
            .map(|vid| {
                forged.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    SourceSpan::SYNTHETIC,
                )
            })
            .collect();
        let bad_call = forged.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new("forged.mv_marginal"),
                args,
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        if let FactorKind::Potential { expr, .. } = &mut mf.kind {
            *expr = bad_call;
        }
        let cert = reseal(
            pre,
            &forged,
            &mv.certificate,
            mv.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("must call")
        ));
    }

    // 5. Swapped witness args (`[obs_sigma, prior_mu, ...]`) -> rejected.
    {
        let mut forged = post.clone();
        let mut var_ids = vec![w.obs_sigma_var, w.prior_mu_var];
        if let Some(t) = w.prior_tau_var {
            var_ids.push(t);
        }
        if let Some(c) = w.prior_chol_corr_var {
            var_ids.push(c);
        }
        let args: Vec<_> = var_ids
            .into_iter()
            .map(|vid| {
                forged.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    SourceSpan::SYNTHETIC,
                )
            })
            .collect();
        let bad_call = forged.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_LOGQUAD_BLOCK_DIAG_MV),
                args,
            },
            SourceSpan::SYNTHETIC,
        );
        let mf = forged
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor)
            .expect("marginal factor");
        if let FactorKind::Potential { expr, .. } = &mut mf.kind {
            *expr = bad_call;
        }
        let cert = reseal(
            pre,
            &forged,
            &mv.certificate,
            mv.certificate.witness.clone(),
        );
        assert!(matches!(
            verify_certificate(pre, &forged, &cert),
            Err(CertError::InvalidPostFactors(msg)) if msg.contains("must call")
        ));
    }
}

#[test]
fn gap3_all_pass_verifiers_reject_tampered_frame_fields() {
    // Pass 1: FpStabilize
    {
        let plan = compile_and_plan(FP_STABILIZE_NUM, "fp_m");
        assert!(!plan.fp_stabilizations.is_empty());
        let step = &plan.fp_stabilizations[0];
        assert_frame_tampering_rejected(
            "Pass 1 FpStabilize",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidFpStabilize(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 3: HmmMarginal
    {
        let plan = compile_and_plan(HMM_TWO_OBS_NUM, "hmm_two_obs");
        assert_eq!(plan.hmm_marginals.len(), 1);
        let step = &plan.hmm_marginals[0];
        assert_frame_tampering_rejected(
            "Pass 3 HmmMarginal",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidHmmMarginal(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: Centered 1D LogQuadBlockDiag
    {
        let plan = compile_and_plan(CENTERED_1D_NUM, "c1d");
        assert_eq!(plan.eliminations.len(), 1);
        let step = &plan.eliminations[0];
        assert!(matches!(
            step.certificate.witness,
            CertWitness::LogQuadBlockDiag(_)
        ));
        assert_frame_tampering_rejected(
            "Pass 4 Centered 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidPostFactors(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: Multi-Obs 1D LogQuadMultiObsBlockDiag
    {
        let plan = compile_and_plan(MULTI_OBS_1D_NUM, "multi_obs");
        assert_eq!(plan.multi_obs_eliminations.len(), 1);
        let step = &plan.multi_obs_eliminations[0];
        assert_frame_tampering_rejected(
            "Pass 4 MultiObs 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidPostFactors(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: Centered MV LogQuadBlockDiagMv
    {
        let plan = compile_and_plan(MV_CENTERED_NUM, "mv_centered");
        assert_eq!(plan.mv_eliminations.len(), 1);
        let step = &plan.mv_eliminations[0];
        assert_frame_tampering_rejected(
            "Pass 4 Centered MV",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidBlockDiagMv(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: Non-Centered 1D LogQuadNonCenteredBlockDiag
    {
        let plan = compile_and_plan(NC_1D_NUM, "nc1d");
        assert_eq!(plan.eliminations.len(), 1);
        let step = &plan.eliminations[0];
        assert!(matches!(
            step.certificate.witness,
            CertWitness::LogQuadNonCenteredBlockDiag(_)
        ));
        assert_frame_tampering_rejected(
            "Pass 4 Non-Centered 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidPostFactors(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: Non-Centered MV LogQuadNonCenteredBlockDiagMv
    {
        let plan = compile_and_plan(NC_MV_NUM, "ncmv");
        assert_eq!(plan.nc_mv_eliminations.len(), 1);
        let step = &plan.nc_mv_eliminations[0];
        assert_frame_tampering_rejected(
            "Pass 4 Non-Centered MV",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidPostFactors(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: DenseGp
    {
        let plan = compile_and_plan(DENSE_GP_NUM, "gp_rbf_centered");
        assert_eq!(plan.dense_gp_eliminations.len(), 1);
        let step = &plan.dense_gp_eliminations[0];
        assert_frame_tampering_rejected(
            "Pass 4 DenseGp",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidDenseGp(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 4: DynamicBlock
    {
        let plan = compile_and_plan(DYNAMIC_BLOCK_NUM, "dyn_block");
        assert_eq!(plan.dynamic_block_eliminations.len(), 1);
        let step = &plan.dynamic_block_eliminations[0];
        assert_frame_tampering_rejected(
            "Pass 4 DynamicBlock",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidDynamicBlock(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }

    // Pass 5: NonCenter
    {
        let plan = compile_and_plan(PASS5_NON_CENTER_NUM, "pass5_nc");
        assert_eq!(plan.non_centerings.len(), 1);
        let step = &plan.non_centerings[0];
        assert_frame_tampering_rejected(
            "Pass 5 NonCenter",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            |e| match e {
                CertError::InvalidNonCenter(m) => Some(m.as_str()),
                _ => None,
            },
        );
    }
}

#[test]
fn gap5_all_marginal_verifiers_reject_tampered_role_and_scope() {
    // 1. Pass 3: HmmMarginal
    {
        let plan = compile_and_plan(HMM_TWO_OBS_NUM, "hmm_two_obs");
        let step = &plan.hmm_marginals[0];
        let CertWitness::HmmMarginal(w) = &step.certificate.witness else {
            panic!("expected HmmMarginalWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 3 HmmMarginal",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor,
        );
    }

    // 2. Pass 4: Centered 1D LogQuadBlockDiag
    {
        let plan = compile_and_plan(CENTERED_1D_NUM, "c1d");
        let step = &plan.eliminations[0];
        let CertWitness::LogQuadBlockDiag(w) = &step.certificate.witness else {
            panic!("expected LogQuadBlockDiagWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 Centered 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }

    // 3. Pass 4: Multi-Obs 1D LogQuadMultiObsBlockDiag
    {
        let plan = compile_and_plan(MULTI_OBS_1D_NUM, "multi_obs");
        let step = &plan.multi_obs_eliminations[0];
        let CertWitness::LogQuadMultiObsBlockDiag(w) = &step.certificate.witness else {
            panic!("expected LogQuadMultiObsBlockDiagWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 MultiObs 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }

    // 4. Pass 4: Centered MV LogQuadBlockDiagMv
    {
        let plan = compile_and_plan(MV_CENTERED_NUM, "mv_centered");
        let step = &plan.mv_eliminations[0];
        let CertWitness::LogQuadBlockDiagMv(w) = &step.certificate.witness else {
            panic!("expected LogQuadBlockDiagMvWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 Centered MV",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor,
        );
    }

    // 5. Pass 4: Non-Centered 1D LogQuadNonCenteredBlockDiag
    {
        let plan = compile_and_plan(NC_1D_NUM, "nc1d");
        let step = &plan.eliminations[0];
        let CertWitness::LogQuadNonCenteredBlockDiag(w) = &step.certificate.witness else {
            panic!("expected LogQuadNonCenteredBlockDiagWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 Non-Centered 1D",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }

    // 6. Pass 4: Non-Centered MV LogQuadNonCenteredBlockDiagMv
    {
        let plan = compile_and_plan(NC_MV_NUM, "ncmv");
        let step = &plan.nc_mv_eliminations[0];
        let CertWitness::LogQuadNonCenteredBlockDiagMv(w) = &step.certificate.witness else {
            panic!("expected LogQuadNonCenteredBlockDiagMvWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 Non-Centered MV",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }

    // 7. Pass 4: DenseGp
    {
        let plan = compile_and_plan(DENSE_GP_NUM, "gp_rbf_centered");
        let step = &plan.dense_gp_eliminations[0];
        let CertWitness::DenseGp(w) = &step.certificate.witness else {
            panic!("expected DenseGpWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 DenseGp",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }

    // 8. Pass 4: DynamicBlock
    {
        let plan = compile_and_plan(DYNAMIC_BLOCK_NUM, "dyn_block");
        let step = &plan.dynamic_block_eliminations[0];
        let CertWitness::DynamicBlock(w) = &step.certificate.witness else {
            panic!("expected DynamicBlockWitness");
        };
        assert_marginal_role_and_scope_tampering_rejected(
            "Pass 4 DynamicBlock",
            &plan.pre_density,
            &step.rewrite.post,
            &step.certificate,
            w.marginal_factor_id,
        );
    }
}

#[test]
fn gap4_hmm_wrapper_tampering_rejected_by_replay_and_bind() {
    let plan = compile_and_plan(HMM_TWO_OBS_NUM, "hmm_two_obs");
    assert_eq!(plan.hmm_marginals.len(), 1);

    let bound = BoundData::new()
        .with_dim("Time", 4)
        .with_dim("State", 2)
        .with_reals("y", vec![-1.0, -0.8, 1.2, 1.4])
        .with_reals("y_alt", vec![9.0, 9.0, 9.0, 9.0]);

    // Clean plan replays and binds cleanly.
    plan.replay_certificates().expect("clean HMM replay");
    ReducedPosterior::bind(plan.clone(), &bound).expect("clean HMM bind");

    let y_alt_id = plan
        .pre_density
        .data_vars
        .iter()
        .find(|v| v.name == "y_alt")
        .expect("y_alt data var")
        .id;

    // 1. Tampered `obs_var_name` pointing to a different Real[Time] data series -> rejected!
    {
        let mut bad = plan.clone();
        bad.hmm_marginals[0].obs_var_name = "y_alt".to_owned();
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidHmmMarginal(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }

    // 2. Tampered `obs_var` ID -> rejected!
    {
        let mut bad = plan.clone();
        bad.hmm_marginals[0].obs_var = y_alt_id;
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidHmmMarginal(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }

    // 3. Flipped `emission_args[1]` PerState <-> Scalar on wrapper -> rejected!
    {
        let mut bad = plan.clone();
        let flipped = match &bad.hmm_marginals[0].emission_args[1] {
            numenomics_passes::HmmEmissionArgSpec::PerState { var, name } => {
                numenomics_passes::HmmEmissionArgSpec::Scalar {
                    var: *var,
                    name: name.clone(),
                }
            }
            numenomics_passes::HmmEmissionArgSpec::Scalar { var, name } => {
                numenomics_passes::HmmEmissionArgSpec::PerState {
                    var: *var,
                    name: name.clone(),
                }
            }
            other => panic!("expected scalar/per-state sigma arg, got {other:?}"),
        };
        bad.hmm_marginals[0].emission_args[1] = flipped;
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidHmmMarginal(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }

    // 4. Swapped `init_probs_var` and first emission arg var on wrapper -> rejected!
    {
        let mut bad = plan.clone();
        let hmm = &mut bad.hmm_marginals[0];
        if let numenomics_passes::HmmEmissionArgSpec::PerState { ref mut var, .. } =
            hmm.emission_args[0]
        {
            std::mem::swap(&mut hmm.init_probs_var, var);
        }
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidHmmMarginal(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }

    // 5. Altered `discrete_name` -> rejected!
    {
        let mut bad = plan.clone();
        bad.hmm_marginals[0].discrete_name = "forged_z".to_owned();
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidHmmMarginal(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }

    // 6. Tampered reconstruction kernel (`KernelKind::Identity` instead of `ForwardBackward`) -> rejected!
    {
        let mut bad = plan.clone();
        bad.hmm_marginals[0].rewrite.reconstruct.kind = KernelKind::Identity;
        assert!(matches!(
            bad.replay_certificates(),
            Err(CertError::InvalidPostFactors(_))
        ));
        assert!(ReducedPosterior::bind(bad, &bound).is_err());
    }
}
