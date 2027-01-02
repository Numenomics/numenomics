//! Non-Gaussian conjugate marginalization and algebra-residual traversal red-team tests.

use super::super::expr_walk::{
    dynamic_expr_plate_indices_subset, expr_has_free_plate_index, expr_has_plate_index,
    expr_plate_indices_subset, expr_refs_var,
};
use super::super::{CertError, verify_certificate};
use crate::cert::{CertWitness, RewriteCertificate};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DimKind, DistFamily, Dtype, ExprId, ExprKind, Factor,
    FactorId, FactorKind, FactorRole, Literal, MapOp, PotentialRole, SourceSpan, Stage, Support,
    VarId, VarKind,
};

#[test]
#[allow(clippy::too_many_lines)]
fn red_team_non_gaussian_conjugate_mutants_always_rejected() {
    use crate::cert::{
        ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness, NonGaussianConjugateWitness,
        RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
        RULE_CONJUGATE_GAMMA_POISSON, THEOREM_CONJUGATE_BETA_BINOMIAL,
        THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED,
        THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY, THEOREM_CONJUGATE_GAMMA_POISSON,
        THEOREM_CONJUGATE_GAMMA_POISSON_PLATED,
    };
    use numenomics_model::{KernelId, Model, Size, Ty};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("conj_cert_test", None, sp);
    let g_dim = model.add_dim("G", Size::Static(4), DimKind::Set, sp);
    let zero = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let m_var = model.add_var(
        "m",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Interval(zero, one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let kappa_var = model.add_var(
        "kappa",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let p_var = model.add_var(
        "p",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Interval(zero, one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let n_var = model.add_var(
        "n",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let y_var = model.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );

    let m_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(m_var),
            dims: vec![],
        },
        sp,
    );
    let k_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(kappa_var),
            dims: vec![],
        },
        sp,
    );
    let one_minus_m = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Sub,
            args: vec![one, m_ref],
        },
        sp,
    );
    let alpha_expr = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![m_ref, k_ref],
        },
        sp,
    );
    let beta_expr = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![one_minus_m, k_ref],
        },
        sp,
    );
    let p_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(p_var),
            dims: vec![],
        },
        sp,
    );
    let n_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(n_var),
            dims: vec![],
        },
        sp,
    );
    let y_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let g_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(g_dim),
            dims: vec![],
        },
        sp,
    );
    let p_g = model.exprs.push(
        ExprKind::Gather {
            source: p_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let n_g = model.exprs.push(
        ExprKind::Gather {
            source: n_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let y_g = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );

    model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Beta,
            value: p_g,
            args: vec![alpha_expr, beta_expr],
            role: FactorRole::Latent,
        },
        sp,
    );
    model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Binomial,
            value: y_g,
            args: vec![n_g, p_g],
            role: FactorRole::Observed,
        },
        sp,
    );

    let pre = model.to_constrained_density();
    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != p_var);
    post.factors.clear();
    let y_call_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let call_args = vec![alpha_expr, beta_expr, y_call_ref, n_g];
    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(ConjugateFamily::BetaBinomial.marginal_kernel().to_owned()),
            args: call_args.clone(),
        },
        sp,
    );
    let recon_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(
                ConjugateFamily::BetaBinomial
                    .reconstruct_kernel()
                    .to_owned(),
            ),
            args: call_args,
        },
        sp,
    );
    let mut scope = vec![m_var, kappa_var, n_var];
    scope.sort_unstable();
    post.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let valid_w = NonGaussianConjugateWitness {
        family: ConjugateFamily::BetaBinomial,
        eliminated_var: p_var,
        plate_dim: Some(g_dim),
        event_dim: None,
        prior_factor_id: FactorId(0),
        prior_param1: alpha_expr,
        prior_param2: Some(beta_expr),
        obs_factors: vec![ConjugateObsWitness {
            factor_id: FactorId(1),
            access: ConjugateObsAccess::DirectPlate,
            obs_var: y_var,
            aux_expr: Some(n_g),
        }],
        marginal_factor_id: FactorId(2),
        reconstruct_expr: recon_expr,
    };
    let seal = |pr: &Density<Constrained>,
                po: &Density<Constrained>,
                rule: &str,
                thm: &str,
                w: NonGaussianConjugateWitness| {
        RewriteCertificate::seal(
            rule,
            thm,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::NonGaussianConjugate(w),
        )
    };

    // 1. Valid Beta-Binomial certificate passes.
    verify_certificate(
        &pre,
        &post,
        &seal(
            &pre,
            &post,
            RULE_CONJUGATE_BETA_BINOMIAL,
            THEOREM_CONJUGATE_BETA_BINOMIAL,
            valid_w.clone(),
        ),
    )
    .expect("valid Beta-Binomial conjugate cert must pass");

    // 2. Mutant: mismatched theorem name -> UnknownTheorem!
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_GAMMA_POISSON,
                valid_w.clone()
            )
        ),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 3. Mutant: non-natural truncated support on `p` -> InvalidEliminatedVar!
    let mut trunc_pre = pre.clone();
    trunc_pre.state_vars[2].ty.support = Support::Real;
    assert!(matches!(
        verify_certificate(
            &trunc_pre,
            &post,
            &seal(
                &trunc_pre,
                &post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone()
            )
        ),
        Err(CertError::InvalidEliminatedVar(_, _))
    ));

    // 4. Mutant: unproved positivity on `kappa` (Support::Real) -> UnprovedPositiveDefiniteness!
    let mut unpos_pre = pre.clone();
    unpos_pre.state_vars[1].ty.support = Support::Real;
    let mut unpos_post = post.clone();
    unpos_post.state_vars[1].ty.support = Support::Real;
    assert!(matches!(
        verify_certificate(
            &unpos_pre,
            &unpos_post,
            &seal(
                &unpos_pre,
                &unpos_post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone()
            )
        ),
        Err(CertError::UnprovedPositiveDefiniteness(_))
    ));

    // 5. Mutant: tampered reconstruct_expr pointing to marg_expr -> InvalidPostFactors!
    let mut bad_recon = valid_w.clone();
    bad_recon.reconstruct_expr = marg_expr;
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                bad_recon
            )
        ),
        Err(CertError::InvalidPostFactors(_))
    ));

    // 6. Mutant: multi-observation Beta-Binomial claiming raw 1-obs-per-latent
    //    `betaBinom_plate_fiberwise_sound` instead of the aggregated receipt tag -> UnknownTheorem!
    let mut multi_obs_w = valid_w.clone();
    let dup_obs = multi_obs_w.obs_factors[0].clone();
    multi_obs_w.obs_factors.push(dup_obs);
    assert_eq!(
        multi_obs_w.expected_theorem(),
        THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED
    );
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                multi_obs_w
            )
        ),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 7. Mutant: Dirichlet-Multinomial claiming raw pointwise identity without the
    //    explicit trusted simplex fiberwise composition tag -> UnknownTheorem!
    let mut dm_w = valid_w.clone();
    dm_w.family = ConjugateFamily::DirichletMultinomial;
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
                THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY,
                dm_w
            )
        ),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 8. Mutant: plated Gamma-Poisson (`plate_dim.is_some()`) claiming raw scalar
    //    `gammaPoisson_prod_fiberwise_sound` without `+trusted:plate_fiberwise_composition`
    //    -> UnknownTheorem!
    let mut plated_gp_w = valid_w.clone();
    plated_gp_w.family = ConjugateFamily::GammaPoisson;
    assert!(plated_gp_w.plate_dim.is_some());
    assert_eq!(
        plated_gp_w.expected_theorem(),
        THEOREM_CONJUGATE_GAMMA_POISSON_PLATED
    );
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal(
                &pre,
                &post,
                RULE_CONJUGATE_GAMMA_POISSON,
                THEOREM_CONJUGATE_GAMMA_POISSON,
                plated_gp_w
            )
        ),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 9. [Hostile Gate P0-4] Mutant: tampered `post.user_odes` -> REJECTED!
    let mut ode_post = post.clone();
    ode_post.user_odes.push(numenomics_model::UserOdeDef {
        id: 0,
        time_var: VarId(99),
        state_var: VarId(98),
        state_dim: g_dim,
        rhs: zero,
        stiff: false,
        span: sp,
    });
    assert!(
        verify_certificate(
            &pre,
            &ode_post,
            &seal(
                &pre,
                &ode_post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone()
            )
        )
        .is_err(),
        "verify_non_gaussian_conjugate MUST reject altered post.user_odes"
    );

    // 9b. Mutant: tampered `post.user_algebras` -> REJECTED!
    let mut alg_tamper_post = post.clone();
    alg_tamper_post
        .user_algebras
        .push(numenomics_model::UserAlgebraDef {
            id: 0,
            state_var: VarId(98),
            state_dim: g_dim,
            residual: zero,
            span: sp,
        });
    assert!(
        verify_certificate(
            &pre,
            &alg_tamper_post,
            &seal(
                &pre,
                &alg_tamper_post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone()
            )
        )
        .is_err(),
        "verify_non_gaussian_conjugate MUST reject altered post.user_algebras"
    );

    // 9c. Mutant: surviving factor calls `algebra_solver` whose `UserAlgebraDef::residual`
    //     captures the eliminated variable `p` -> REJECTED (hits `expr_refs_var_inner`)!
    let mut alg_pre = pre.clone();
    let alg_call_expr = alg_pre.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(format!("{}0", numenomics_model::ALGEBRA_SOLVER_USER_PREFIX)),
            args: vec![zero],
        },
        sp,
    );
    let alg_def = numenomics_model::UserAlgebraDef {
        id: 0,
        state_var: VarId(98),
        state_dim: g_dim,
        residual: p_ref,
        span: sp,
    };
    alg_pre.user_algebras.push(alg_def);
    let alg_surviving_factor = Factor {
        id: FactorId(99),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: alg_call_expr,
            scope: vec![],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    };
    alg_pre.factors.push(alg_surviving_factor.clone());
    let mut alg_post = alg_pre.clone();
    alg_post.state_vars.retain(|v| v.id != p_var);
    alg_post.factors.retain(|f| f.id == FactorId(99));
    let alg_y_ref = alg_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let alg_call_args = vec![alpha_expr, beta_expr, alg_y_ref, n_g];
    let alg_marg_expr = alg_post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(ConjugateFamily::BetaBinomial.marginal_kernel().to_owned()),
            args: alg_call_args.clone(),
        },
        sp,
    );
    let alg_recon_expr = alg_post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(
                ConjugateFamily::BetaBinomial
                    .reconstruct_kernel()
                    .to_owned(),
            ),
            args: alg_call_args,
        },
        sp,
    );
    let mut alg_scope = vec![m_var, kappa_var, n_var];
    alg_scope.sort_unstable();
    alg_post.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: alg_marg_expr,
            scope: alg_scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let mut alg_w = valid_w.clone();
    alg_w.reconstruct_expr = alg_recon_expr;
    assert!(
        matches!(
            verify_certificate(
                &alg_pre,
                &alg_post,
                &seal(
                    &alg_pre,
                    &alg_post,
                    RULE_CONJUGATE_BETA_BINOMIAL,
                    THEOREM_CONJUGATE_BETA_BINOMIAL,
                    alg_w
                )
            ),
            Err(CertError::LeakedVariableReference(v)) if v == p_var
        ),
        "verify_non_gaussian_conjugate MUST reject forged cert with LeakedVariableReference when algebra_solver residual captures eliminated p"
    );
    // Also verify all 5 plate/var traversal helpers descend into `UserAlgebraDef::residual`.
    let mut alg_plate_d = alg_pre.clone();
    let plate_atom = alg_plate_d.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(g_dim),
            dims: vec![],
        },
        sp,
    );
    let alg_plate_call = alg_plate_d.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(format!("{}1", numenomics_model::ALGEBRA_SOLVER_USER_PREFIX)),
            args: vec![zero],
        },
        sp,
    );
    alg_plate_d
        .user_algebras
        .push(numenomics_model::UserAlgebraDef {
            id: 1,
            state_var: VarId(97),
            state_dim: g_dim,
            residual: plate_atom,
            span: sp,
        });
    assert!(expr_refs_var(&alg_pre, alg_call_expr, p_var));
    assert!(expr_has_plate_index(&alg_plate_d, alg_plate_call));
    assert!(expr_has_free_plate_index(&alg_plate_d, alg_plate_call));
    assert!(!expr_plate_indices_subset(
        &alg_plate_d,
        alg_plate_call,
        DimId(99)
    ));
    assert!(expr_plate_indices_subset(
        &alg_plate_d,
        alg_plate_call,
        g_dim
    ));
    assert!(!dynamic_expr_plate_indices_subset(
        &alg_plate_d,
        alg_plate_call,
        None,
        0
    ));

    // 10. [Hostile Gate P0-4] Mutant: signed-zero `+0.0` -> `-0.0` mutation in `post.exprs` -> REJECTED!
    let mut neg_zero_post = post.clone();
    let mut rebuilt = numenomics_model::ExprStore::default();
    for (idx, node) in post.exprs.nodes().iter().enumerate() {
        if idx == zero.0 as usize {
            rebuilt.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(-0.0)),
                    dims: vec![],
                },
                node.span,
            );
        } else {
            rebuilt.push(node.kind.clone(), node.span);
        }
    }
    neg_zero_post.exprs = rebuilt;
    assert!(
        verify_certificate(
            &pre,
            &neg_zero_post,
            &seal(
                &pre,
                &neg_zero_post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w.clone()
            )
        )
        .is_err(),
        "verify_non_gaussian_conjugate MUST reject bit-level +0.0 vs -0.0 mutation in post.exprs"
    );

    // 11. [Hostile Gate P0-4] Mutant: cyclic / forward-ref appended expression in `post.exprs` -> REJECTED!
    let mut cyclic_post = post.clone();
    #[allow(clippy::cast_possible_truncation)]
    let self_id = ExprId(cyclic_post.exprs.len() as u32);
    cyclic_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Neg,
            args: vec![self_id],
        },
        sp,
    );
    assert!(
        verify_certificate(
            &pre,
            &cyclic_post,
            &seal(
                &pre,
                &cyclic_post,
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL,
                valid_w
            )
        )
        .is_err(),
        "verify_non_gaussian_conjugate MUST reject forward-ref/cyclic post.exprs suffix"
    );
}
