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
            missing_mask: None,
        }],
        marginal_factor_id: FactorId(2),
        reconstruct_expr: recon_expr,
        pruned_det_vars: Vec::new(),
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

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn verify_conjugate_unit_design_col_and_mi_mask_accepts_valid_and_rejects_mutants() {
    use crate::cert::{
        ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness,
        KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL, KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT,
        NonGaussianConjugateWitness, RULE_CONJUGATE_BETA_BINOMIAL,
        THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED,
    };
    use numenomics_model::{DistModifier, KernelId, Model, Size, Ty};
    let sp = SourceSpan::SYNTHETIC;
    let mut m = Model::new("b2_1_cert", None, sp);
    let n_dim = m.add_dim("N", Size::Dynamic("N".into()), DimKind::Set, sp);
    let k_dim = m.add_dim("K", Size::Dynamic("K".into()), DimKind::Set, sp);
    let zero = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let zero_i = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: vec![],
        },
        sp,
    );
    let y_var = m.add_var(
        "Y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let trials_var = m.add_var(
        "trials",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let x_var = m.add_var(
        "X",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim, k_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let po_var = m.add_var(
        "prior_only",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let b_var = m.add_var(
        "b",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![k_dim],
            support: Support::Interval(zero, one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let zeros_n = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Fill {
                value: Literal::Real(0.0),
            },
            dims: vec![n_dim],
        },
        sp,
    );
    let mu_var = m.add_var(
        "mu",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        Some(zeros_n),
        sp,
    );
    let mu_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_var),
            dims: vec![],
        },
        sp,
    );
    let x_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: vec![],
        },
        sp,
    );
    let b_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(b_var),
            dims: vec![],
        },
        sp,
    );
    let xb = m.exprs.push(
        ExprKind::Contract {
            inputs: vec![(x_ref, vec![0, 1]), (b_ref, vec![1])],
            output: vec![0],
        },
        sp,
    );
    let mu2_init = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![mu_ref, xb],
        },
        sp,
    );
    let mu2_var = m.add_var(
        "mu_2",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        Some(mu2_init),
        sp,
    );
    let k_idx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(k_dim),
            dims: vec![],
        },
        sp,
    );
    let b_k = m.exprs.push(
        ExprKind::Gather {
            source: b_ref,
            dim: k_dim,
            axis: 0,
            index: k_idx,
        },
        sp,
    );
    let n_idx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n_dim),
            dims: vec![],
        },
        sp,
    );
    let y_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let y_i = m.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let t_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(trials_var),
            dims: vec![],
        },
        sp,
    );
    let t_i = m.exprs.push(
        ExprKind::Gather {
            source: t_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let mu2_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu2_var),
            dims: vec![],
        },
        sp,
    );
    let mu2_i = m.exprs.push(
        ExprKind::Gather {
            source: mu2_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let po_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(po_var),
            dims: vec![],
        },
        sp,
    );
    let mask_e = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Ne,
            args: vec![po_ref, zero_i],
        },
        sp,
    );
    m.factors.push(Factor {
        id: FactorId(0),
        plates: vec![k_dim],
        kind: FactorKind::Dist {
            family: DistFamily::Beta,
            value: b_k,
            args: vec![one, one],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    m.factors.push(Factor {
        id: FactorId(1),
        plates: vec![n_dim],
        kind: FactorKind::Dist {
            family: DistFamily::Binomial,
            value: y_i,
            args: vec![t_i, mu2_i],
            role: FactorRole::Observed,
        },
        modifier: Some(DistModifier::Mi { is_missing: mask_e }),
        span: sp,
    });

    let pre = m.to_constrained_density();
    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != b_var);
    post.deterministic_vars.retain(|v| v.id != mu2_var);
    post.factors.clear();
    let y_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let x_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: vec![],
        },
        sp,
    );
    let args = vec![one, one, y_arg, t_i, x_arg, mask_e];
    let marg_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL),
            args: args.clone(),
        },
        sp,
    );
    let recon_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT),
            args,
        },
        sp,
    );
    let mut scope = vec![trials_var, po_var];
    scope.sort_unstable();
    post.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: marg_e,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let valid_w = NonGaussianConjugateWitness {
        family: ConjugateFamily::BetaBinomial,
        eliminated_var: b_var,
        plate_dim: Some(k_dim),
        event_dim: None,
        prior_factor_id: FactorId(0),
        prior_param1: one,
        prior_param2: Some(one),
        obs_factors: vec![ConjugateObsWitness {
            factor_id: FactorId(1),
            access: ConjugateObsAccess::UnitDesignCol {
                obs_dim: n_dim,
                design_var: x_var,
                transposed: false,
            },
            obs_var: y_var,
            aux_expr: Some(t_i),
            missing_mask: Some(mask_e),
        }],
        marginal_factor_id: FactorId(2),
        reconstruct_expr: recon_e,
        pruned_det_vars: vec![mu2_var],
    };
    let seal =
        |pr: &Density<Constrained>, po: &Density<Constrained>, w: NonGaussianConjugateWitness| {
            RewriteCertificate::seal(
                RULE_CONJUGATE_BETA_BINOMIAL,
                THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED,
                pr.model_hash,
                pr.content_hash(),
                po.content_hash(),
                CertWitness::NonGaussianConjugate(w),
            )
        };

    verify_certificate(&pre, &post, &seal(&pre, &post, valid_w.clone()))
        .expect("valid UnitDesignCol + mi mask conjugate cert must pass");

    // Mutant 1: static K = 2 -> REJECTED!
    let mut pre_k2 = pre.clone();
    pre_k2.dims[1].size = Size::Static(2);
    let mut post_k2 = post.clone();
    post_k2.dims[1].size = Size::Static(2);
    assert!(
        verify_certificate(&pre_k2, &post_k2, &seal(&pre_k2, &post_k2, valid_w.clone())).is_err(),
        "UnitDesignCol MUST reject static K == 2"
    );

    // Mutant 2: omitting `missing_mask` from witness when factor carries `| mi(...)` -> REJECTED!
    let mut w_no_mask = valid_w.clone();
    w_no_mask.obs_factors[0].missing_mask = None;
    assert!(
        verify_certificate(&pre, &post, &seal(&pre, &post, w_no_mask)).is_err(),
        "UnitDesignCol MUST reject missing_mask mismatch"
    );

    // Mutant 3: pruning unrelated deterministic var `mu` -> REJECTED!
    let mut post_bad_prune = post.clone();
    post_bad_prune.deterministic_vars.clear();
    let mut w_bad_prune = valid_w.clone();
    w_bad_prune.pruned_det_vars = vec![mu_var, mu2_var];
    assert!(
        verify_certificate(
            &pre,
            &post_bad_prune,
            &seal(&pre, &post_bad_prune, w_bad_prune)
        )
        .is_err(),
        "UnitDesignCol MUST reject pruning unrelated deterministic vars"
    );

    // Mutant 4: `Dtype::Real` scalar data mask -> REJECTED!
    let mut pre_real_mask = pre.clone();
    let real_mask_var = VarId(
        pre_real_mask
            .data_vars
            .iter()
            .chain(&pre_real_mask.state_vars)
            .chain(&pre_real_mask.deterministic_vars)
            .map(|v| v.id.0)
            .max()
            .unwrap_or(0)
            + 1,
    );
    pre_real_mask.data_vars.push(numenomics_model::VarDecl {
        id: real_mask_var,
        name: "real_mask".to_owned(),
        kind: VarKind::Data,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Real,
            stage: Stage::Data,
        },
        init: None,
        span: sp,
    });
    let real_mask_expr = pre_real_mask.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(real_mask_var),
            dims: vec![],
        },
        sp,
    );
    pre_real_mask.factors[1].modifier = Some(DistModifier::Mi {
        is_missing: real_mask_expr,
    });
    let mut post_real_mask = pre_real_mask.clone();
    post_real_mask.state_vars.retain(|v| v.id != b_var);
    post_real_mask
        .deterministic_vars
        .retain(|v| v.id != mu2_var);
    post_real_mask.factors.clear();
    let y_arg_rm = post_real_mask.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let x_arg_rm = post_real_mask.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: vec![],
        },
        sp,
    );
    let args_rm = vec![one, one, y_arg_rm, t_i, x_arg_rm, real_mask_expr];
    let marg_rm = post_real_mask.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL),
            args: args_rm.clone(),
        },
        sp,
    );
    let recon_rm = post_real_mask.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT),
            args: args_rm,
        },
        sp,
    );
    let mut scope_rm = vec![trials_var, real_mask_var];
    scope_rm.sort_unstable();
    post_real_mask.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: marg_rm,
            scope: scope_rm,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let mut w_real_mask = valid_w.clone();
    w_real_mask.obs_factors[0].missing_mask = Some(real_mask_expr);
    w_real_mask.reconstruct_expr = recon_rm;
    assert!(
        verify_certificate(
            &pre_real_mask,
            &post_real_mask,
            &seal(&pre_real_mask, &post_real_mask, w_real_mask)
        )
        .is_err(),
        "verify_non_gaussian_conjugate MUST reject Dtype::Real scalar missing_mask"
    );

    // Mutant 5: listed `pruned_det_vars` entry (`mu2_var`) still referenced by a surviving factor -> REJECTED!
    let mut pre_leak = pre;
    let leak_factor = Factor {
        id: FactorId(9),
        plates: vec![n_dim],
        kind: FactorKind::Potential {
            expr: mu2_i,
            scope: vec![mu2_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    };
    pre_leak.factors.push(leak_factor.clone());
    let mut post_leak = post;
    post_leak.factors.push(leak_factor);
    assert!(
        verify_certificate(&pre_leak, &post_leak, &seal(&pre_leak, &post_leak, valid_w)).is_err(),
        "verify_non_gaussian_conjugate MUST reject pruned_det_vars entry leaked into surviving factor"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn redteam_conjugate_rejects_det_one_sub_bypass_data_lower_zero_and_nonfinite_ops() {
    use crate::cert::{
        ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness,
        KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL, KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT,
        NonGaussianConjugateWitness, RULE_CONJUGATE_BETA_BINOMIAL, THEOREM_CONJUGATE_BETA_BINOMIAL,
    };
    use numenomics_model::{KernelId, Model, Ty};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("conj_redteam", None, sp);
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
    let p_var = model.add_var(
        "p",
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
    let n_var = model.add_var(
        "n",
        VarKind::Data,
        Ty {
            dtype: Dtype::Int,
            dims: vec![],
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
            dims: vec![],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let p_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(p_var),
            dims: vec![],
        },
        sp,
    );
    let n_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(n_var),
            dims: vec![],
        },
        sp,
    );
    let y_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let prior_fid = model.add_factor(
        vec![],
        FactorKind::Dist {
            family: DistFamily::Beta,
            value: p_e,
            args: vec![one, one],
            role: FactorRole::Latent,
        },
        sp,
    );
    let obs_fid = model.add_factor(
        vec![],
        FactorKind::Dist {
            family: DistFamily::Binomial,
            value: y_e,
            args: vec![n_e, p_e],
            role: FactorRole::Observed,
        },
        sp,
    );
    let pre_base = model.to_constrained_density();
    let w_base = NonGaussianConjugateWitness {
        family: ConjugateFamily::BetaBinomial,
        eliminated_var: p_var,
        plate_dim: None,
        event_dim: None,
        prior_factor_id: prior_fid,
        prior_param1: one,
        prior_param2: Some(one),
        obs_factors: vec![ConjugateObsWitness {
            factor_id: obs_fid,
            obs_var: y_var,
            access: ConjugateObsAccess::Shared { obs_dim: None },
            aux_expr: Some(n_e),
            missing_mask: None,
        }],
        pruned_det_vars: vec![],
        marginal_factor_id: FactorId(2),
        reconstruct_expr: ExprId(0),
    };

    let test_param2 = |label: &str, build: &dyn Fn(&mut Density<Constrained>) -> ExprId| {
        let mut pre = pre_base.clone();
        let bad_p2 = build(&mut pre);
        if let Some(Factor {
            kind: FactorKind::Dist { args, .. },
            ..
        }) = pre
            .factors
            .iter_mut()
            .find(|f| f.id == w_base.prior_factor_id)
        {
            args[1] = bad_p2;
        }
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != w_base.eliminated_var);
        post.factors.retain(|f| {
            f.id != w_base.prior_factor_id
                && !w_base.obs_factors.iter().any(|o| o.factor_id == f.id)
        });
        let y_arg = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w_base.obs_factors[0].obs_var),
                dims: vec![],
            },
            sp,
        );
        let mut call_args = vec![w_base.prior_param1, bad_p2, y_arg];
        if let Some(aux) = w_base.obs_factors[0].aux_expr {
            call_args.push(aux);
        }
        let marg_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL),
                args: call_args.clone(),
            },
            sp,
        );
        let recon_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT),
                args: call_args,
            },
            sp,
        );
        let mut scope = Vec::new();
        crate::checker::expr_walk::collect_expr_vars(&pre, w_base.prior_param1, &mut scope);
        crate::checker::expr_walk::collect_expr_vars(&pre, bad_p2, &mut scope);
        if let Some(aux) = w_base.obs_factors[0].aux_expr {
            crate::checker::expr_walk::collect_expr_vars(&pre, aux, &mut scope);
        }
        scope.sort_unstable();
        scope.dedup();
        post.factors.push(Factor {
            id: w_base.marginal_factor_id,
            plates: vec![],
            kind: FactorKind::Potential {
                expr: marg_e,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w_base.clone();
        mw.prior_param2 = Some(bad_p2);
        mw.reconstruct_expr = recon_e;
        let cert = RewriteCertificate::seal(
            RULE_CONJUGATE_BETA_BINOMIAL,
            THEOREM_CONJUGATE_BETA_BINOMIAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::NonGaussianConjugate(mw),
        );
        assert!(
            matches!(
                verify_certificate(&pre, &post, &cert),
                Err(CertError::UnprovedPositiveDefiniteness(_))
            ),
            "conjugate TCB MUST reject `{label}` as UnprovedPositiveDefiniteness"
        );
    };

    // 1. Concrete `0.0 > 0` bypass: `Sub(Const(1.0), Ref(det_one))` where `det_one = 1.0`.
    test_param2("Sub(Const(1.0), Ref(det_one))", &|d| {
        let c1 = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let det_one_v = VarId(900);
        d.deterministic_vars.push(numenomics_model::VarDecl {
            id: det_one_v,
            name: "det_one".into(),
            kind: VarKind::Deterministic,
            ty: Ty::scalar_real(Stage::Static),
            init: Some(c1),
            span: sp,
        });
        let det_ref = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(det_one_v),
                dims: vec![],
            },
            sp,
        );
        d.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![c1, det_ref],
            },
            sp,
        )
    });

    // 2. Non-bijector data_var `Interval(0.0, 1.0)` in `Sub(Const(1.0), Ref(data_unit))`.
    test_param2("Sub(Const(1.0), Ref(data_unit))", &|d| {
        let c0 = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let c1 = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let dv = VarId(901);
        d.data_vars.push(numenomics_model::VarDecl {
            id: dv,
            name: "data_unit".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Interval(c0, c1),
                stage: Stage::Data,
            },
            init: None,
            span: sp,
        });
        let dv_ref = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(dv),
                dims: vec![],
            },
            sp,
        );
        d.exprs.push(
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![c1, dv_ref],
            },
            sp,
        )
    });

    // 3. `data_var` with `Support::Lower(0.0)` directly as conjugate hyperparameter.
    test_param2("data_var Support::Lower(0.0)", &|d| {
        let c0 = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let dv = VarId(902);
        d.data_vars.push(numenomics_model::VarDecl {
            id: dv,
            name: "data_lo0".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![],
                support: Support::Lower(c0),
                stage: Stage::Data,
            },
            init: None,
            span: sp,
        });
        d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(dv),
                dims: vec![],
            },
            sp,
        )
    });

    // 4. `exp(-inf)` as conjugate hyperparameter.
    test_param2("exp(-inf)", &|d| {
        let ninf = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(f64::NEG_INFINITY)),
                dims: vec![],
            },
            sp,
        );
        d.exprs.push(
            ExprKind::Map {
                op: MapOp::Exp,
                args: vec![ninf],
            },
            sp,
        )
    });

    // 5. `Select(true, 1.0, NaN)` as conjugate hyperparameter.
    test_param2("Select(true, 1.0, NaN)", &|d| {
        let ct = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(true)),
                dims: vec![],
            },
            sp,
        );
        let c1 = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let cnan = d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(f64::NAN)),
                dims: vec![],
            },
            sp,
        );
        d.exprs.push(
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![ct, c1, cnan],
            },
            sp,
        )
    });
}
