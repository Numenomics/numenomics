//! Hostile-gate tamper tests for `HelmertCollapse`, `PartialCenter`, Kronecker GP, `ThinQR`, and `HelmertZeroMean`.

use super::super::verify_certificate;
use crate::cert::{
    CertWitness, HelmertCollapseWitness, HelmertZeroMeanWitness, KERNEL_KRONECKER_GP_MARGINAL,
    KroneckerGpWitness, PartialCenterWitness, RULE_HELMERT_COLLAPSE, RULE_HELMERT_ZERO_MEAN,
    RULE_KRONECKER_GP_MARGINAL, RULE_PARTIAL_CENTER, RULE_THIN_QR, RewriteCertificate,
    THEOREM_HELMERT_COLLAPSE, THEOREM_HELMERT_ZERO_MEAN, THEOREM_KRONECKER_GP_MARGINAL,
    THEOREM_PARTIAL_CENTER, THEOREM_THIN_QR, ThinQrWitness,
};
use numenomics_model::{
    Atom, Constrained, Density, DimKind, DistFamily, Dtype, ExprKind, Factor, FactorId, FactorKind,
    FactorRole, GpKernel, HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL, LinOp,
    Literal, MapOp, Model, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL, PotentialRole,
    ReduceOp, SourceSpan, Stage, Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VarId, VarKind,
};

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn hostile_gate_p0_3_p0_4_p1_2_cert_verifier_tamper_controls() {
    use numenomics_model::{KernelId, Model, Size, Ty, UserOdeDef, VarDecl};

    let sp = SourceSpan::SYNTHETIC;

    // ---- A. HelmertCollapse: ODE capture bypass (P0-3), duplicate names (P0-4), bad scope (P0-4) ----
    let mut hc_model = Model::new("hc_tamper_test", None, sp);
    let g_dim = hc_model.add_dim("G", Size::Static(4), DimKind::Set, sp);
    let t_dim = hc_model.add_dim("T", Size::Static(2), DimKind::Seq, sp);
    let zero = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let two = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(2.0)),
            dims: vec![],
        },
        sp,
    );
    let mu_var = hc_model.add_var(
        "mu",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let sigma_var = hc_model.add_var(
        "sigma",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let u_var = hc_model.add_var(
        "u",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let y_var = hc_model.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let mu_eff_var = VarId(10);
    let u_zs_var = VarId(11);
    let ode_t_var = VarId(20);
    let ode_z_var = VarId(21);

    let mu_ref = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_var),
            dims: vec![],
        },
        sp,
    );
    let sigma_ref = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_var),
            dims: vec![],
        },
        sp,
    );
    let u_ref = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![],
        },
        sp,
    );
    let y_ref = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let g_idx = hc_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(g_dim),
            dims: vec![],
        },
        sp,
    );
    let u_g = hc_model.exprs.push(
        ExprKind::Gather {
            source: u_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let y_g = hc_model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let mu_plus_u_g = hc_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![mu_ref, u_g],
        },
        sp,
    );
    // An ODE RHS that captures standalone `mu`!
    let ode_rhs_captures_mu = hc_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![mu_ref, one],
        },
        sp,
    );
    let ode_call_expr = hc_model.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new("ode.user_rk45.0"),
            args: vec![one],
        },
        sp,
    );
    hc_model.factors = vec![
        Factor {
            id: FactorId(0),
            plates: vec![],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: mu_ref,
                args: vec![zero, two],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![g_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: u_g,
                args: vec![zero, sigma_ref],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(2),
            plates: vec![g_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_g,
                args: vec![mu_plus_u_g, one],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
    ];
    let base_pre = hc_model.to_constrained_density();

    let mut valid_hc_post = base_pre.clone();
    valid_hc_post.state_vars[0] = VarDecl {
        id: mu_eff_var,
        name: "mu_eff".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: None,
        span: sp,
    };
    valid_hc_post.state_vars[2] = VarDecl {
        id: u_zs_var,
        name: "u_zs".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::ZeroSum(g_dim),
            stage: Stage::Param,
        },
        init: None,
        span: sp,
    };
    let mu_eff_ref = valid_hc_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_eff_var),
            dims: vec![],
        },
        sp,
    );
    let u_zs_ref = valid_hc_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_zs_var),
            dims: vec![],
        },
        sp,
    );
    let u_zs_g = valid_hc_post.exprs.push(
        ExprKind::Gather {
            source: u_zs_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let mu_eff_plus_u_zs = valid_hc_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![mu_eff_ref, u_zs_g],
        },
        sp,
    );
    let collapsed_expr = valid_hc_post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(HELMERT_COLLAPSED_PRIOR_KERNEL),
            args: vec![mu_eff_ref, u_zs_ref, zero, two, sigma_ref],
        },
        sp,
    );
    valid_hc_post.factors = vec![
        Factor {
            id: FactorId(2),
            plates: vec![g_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_g,
                args: vec![mu_eff_plus_u_zs, one],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(3),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: collapsed_expr,
                scope: vec![sigma_var, mu_eff_var, u_zs_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        },
    ];

    let hc_w = HelmertCollapseWitness {
        intercept_var: mu_var,
        group_var: u_var,
        plate_dim: g_dim,
        mu_eff_var,
        u_zs_var,
        intercept_prior_factor: FactorId(0),
        group_prior_factor: FactorId(1),
        mu_0: zero,
        tau_0: two,
        sigma: sigma_ref,
        collapsed_prior_factor: FactorId(3),
        non_centered_zs: false,
    };
    let seal_hc = |pr: &Density<Constrained>, po: &Density<Constrained>| {
        RewriteCertificate::seal(
            RULE_HELMERT_COLLAPSE,
            THEOREM_HELMERT_COLLAPSE,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::HelmertCollapse(hc_w.clone()),
        )
    };

    // Control: valid Helmert collapse passes.
    verify_certificate(
        &base_pre,
        &valid_hc_post,
        &seal_hc(&base_pre, &valid_hc_post),
    )
    .expect("valid HelmertCollapse must pass");

    // Mutant A1 [P0-3]: ODE RHS captures standalone `mu`, called from surviving factor -> REJECTED!
    let mut ode_pre = base_pre.clone();
    ode_pre.user_odes.push(UserOdeDef {
        id: 0,
        time_var: ode_t_var,
        state_var: ode_z_var,
        state_dim: t_dim,
        rhs: ode_rhs_captures_mu,
        stiff: false,
        span: sp,
    });
    ode_pre.factors.push(Factor {
        id: FactorId(9),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: ode_call_expr,
            scope: vec![mu_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let mut ode_post = valid_hc_post.clone();
    ode_post.user_odes = ode_pre.user_odes.clone();
    ode_post.factors.push(Factor {
        id: FactorId(9),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: ode_call_expr,
            scope: vec![mu_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    assert!(
        verify_certificate(&ode_pre, &ode_post, &seal_hc(&ode_pre, &ode_post)).is_err(),
        "verify_helmert_collapse MUST reject forged certificate when user ODE RHS captures mu"
    );

    // Mutant A2 [P0-4]: duplicate `mu_eff.name == u_zs.name` -> REJECTED!
    let mut dup_name_post = valid_hc_post.clone();
    dup_name_post.state_vars[2].name = "mu_eff".into();
    assert!(
        verify_certificate(
            &base_pre,
            &dup_name_post,
            &seal_hc(&base_pre, &dup_name_post)
        )
        .is_err(),
        "verify_helmert_collapse MUST reject duplicate mu_eff.name == u_zs.name"
    );

    // Mutant A3 [P0-4]: non-canonical Potential.scope on `collapsed_prior_factor` -> REJECTED!
    let mut bad_scope_post = valid_hc_post.clone();
    if let FactorKind::Potential { scope, .. } = &mut bad_scope_post.factors[1].kind {
        *scope = vec![mu_eff_var]; // omitted sigma_var and u_zs_var
    }
    assert!(
        verify_certificate(
            &base_pre,
            &bad_scope_post,
            &seal_hc(&base_pre, &bad_scope_post)
        )
        .is_err(),
        "verify_helmert_collapse MUST reject non-canonical collapsed_prior_factor scope"
    );

    // Mutant A4 [Astra R1 P1 #3]: stale or forged surviving Potential.scope -> REJECTED!
    let mut pot_pre = base_pre.clone();
    pot_pre.factors.push(Factor {
        id: FactorId(8),
        plates: vec![g_dim],
        kind: FactorKind::Potential {
            expr: mu_plus_u_g,
            scope: vec![mu_var, u_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let mut pot_post_ok = valid_hc_post.clone();
    pot_post_ok.factors.push(Factor {
        id: FactorId(8),
        plates: vec![g_dim],
        kind: FactorKind::Potential {
            expr: mu_eff_plus_u_zs,
            scope: vec![mu_eff_var, u_zs_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    verify_certificate(&pot_pre, &pot_post_ok, &seal_hc(&pot_pre, &pot_post_ok))
        .expect("surviving Potential with rewritten canonical scope must pass");
    let mut pot_post_stale = pot_post_ok.clone();
    if let FactorKind::Potential { scope, .. } = &mut pot_post_stale.factors[2].kind {
        *scope = vec![mu_var, u_var]; // stale pre-collapse scope!
    }
    assert!(
        verify_certificate(
            &pot_pre,
            &pot_post_stale,
            &seal_hc(&pot_pre, &pot_post_stale)
        )
        .is_err(),
        "verify_helmert_collapse MUST reject stale surviving Potential.scope"
    );
    let mut pot_post_forged = pot_post_ok;
    if let FactorKind::Potential { scope, .. } = &mut pot_post_forged.factors[2].kind {
        *scope = vec![mu_eff_var]; // missing u_zs_var
    }
    assert!(
        verify_certificate(
            &pot_pre,
            &pot_post_forged,
            &seal_hc(&pot_pre, &pot_post_forged)
        )
        .is_err(),
        "verify_helmert_collapse MUST reject forged surviving Potential.scope"
    );

    // Mutant A5 [Astra R1 P2 #4]: replacement state decl metadata (kind/stage/init) -> REJECTED!
    let mut bad_hc_kind = valid_hc_post.clone();
    bad_hc_kind.state_vars[0].kind = VarKind::Deterministic;
    assert!(
        verify_certificate(&base_pre, &bad_hc_kind, &seal_hc(&base_pre, &bad_hc_kind)).is_err(),
        "verify_helmert_collapse MUST reject non-Param mu_eff"
    );
    let mut bad_hc_stage = valid_hc_post.clone();
    bad_hc_stage.state_vars[2].ty.stage = Stage::Data;
    assert!(
        verify_certificate(&base_pre, &bad_hc_stage, &seal_hc(&base_pre, &bad_hc_stage)).is_err(),
        "verify_helmert_collapse MUST reject Stage::Data u_zs"
    );
    let mut bad_hc_init = valid_hc_post.clone();
    bad_hc_init.state_vars[0].init = Some(zero);
    assert!(
        verify_certificate(&base_pre, &bad_hc_init, &seal_hc(&base_pre, &bad_hc_init)).is_err(),
        "verify_helmert_collapse MUST reject non-None init on mu_eff"
    );

    // ---- B. PartialCenter [P0-4]: alpha_bits.len() != 1 && != static plate_dim size ----
    let pc_var = VarId(12);
    let build_pc = |alphas: &[f64]| {
        let mut pc_post = base_pre.clone();
        pc_post.state_vars[2] = VarDecl {
            id: pc_var,
            name: "u_pc".into(),
            kind: VarKind::Param,
            ty: base_pre.state_vars[2].ty.clone(),
            init: None,
            span: sp,
        };
        let z_ref = pc_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(pc_var),
                dims: vec![],
            },
            sp,
        );
        let mut a_exprs = Vec::new();
        let mut a_bits = Vec::new();
        for &a in alphas {
            a_bits.push(a.to_bits());
            a_exprs.push(pc_post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(a)),
                    dims: vec![],
                },
                sp,
            ));
        }
        let mut fwd_args = vec![zero, sigma_ref, z_ref];
        fwd_args.extend_from_slice(&a_exprs);
        let fwd_init = pc_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
                args: fwd_args,
            },
            sp,
        );
        let mut det = base_pre.state_vars[2].clone();
        det.kind = VarKind::Deterministic;
        det.init = Some(fwd_init);
        pc_post.deterministic_vars.push(det);

        let mut prior_args = vec![z_ref, sigma_ref];
        prior_args.extend_from_slice(&a_exprs);
        let prior_e = pc_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(PARTIAL_CENTER_PRIOR_KERNEL),
                args: prior_args,
            },
            sp,
        );
        pc_post.factors.retain(|f| f.id != FactorId(1));
        pc_post.factors.push(Factor {
            id: FactorId(4),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: prior_e,
                scope: vec![sigma_var, pc_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let w = PartialCenterWitness {
            centered_var: u_var,
            partial_var: pc_var,
            plate_dim: g_dim,
            prior_factor_id: FactorId(1),
            partial_prior_factor_id: FactorId(4),
            loc: zero,
            scale: sigma_ref,
            alpha_bits: a_bits,
            from_non_centered: false,
            unit_leading_dim: None,
            scaled_det_var: None,
        };
        let cert = RewriteCertificate::seal(
            RULE_PARTIAL_CENTER,
            THEOREM_PARTIAL_CENTER,
            base_pre.model_hash,
            base_pre.content_hash(),
            pc_post.content_hash(),
            CertWitness::PartialCenter(w),
        );
        (pc_post, cert)
    };

    // Valid lengths for static plate_dim size 4: 1 (uniform) and 4 (per-group).
    let (pc_ok1, cert_ok1) = build_pc(&[0.5]);
    verify_certificate(&base_pre, &pc_ok1, &cert_ok1).expect("alpha len 1 valid");
    let (pc_ok4, cert_ok4) = build_pc(&[0.1, 0.3, 0.7, 0.9]);
    verify_certificate(&base_pre, &pc_ok4, &cert_ok4).expect("alpha len 4 valid");

    // Invalid lengths for static plate_dim size 4: 2 and 5 -> REJECTED!
    let (pc_bad2, cert_bad2) = build_pc(&[0.2, 0.8]);
    assert!(
        verify_certificate(&base_pre, &pc_bad2, &cert_bad2).is_err(),
        "verify_partial_center MUST reject alpha_bits.len()=2 for static plate_dim size 4"
    );
    let (pc_bad5, cert_bad5) = build_pc(&[0.1, 0.2, 0.3, 0.4, 0.5]);
    assert!(
        verify_certificate(&base_pre, &pc_bad5, &cert_bad5).is_err(),
        "verify_partial_center MUST reject alpha_bits.len()=5 for static plate_dim size 4"
    );

    // [Astra R1 P2 #4] PartialCenter replacement state decl metadata (kind/stage/init) -> REJECTED!
    let reseal_pc = |po: &Density<Constrained>, base_cert: &RewriteCertificate| {
        RewriteCertificate::seal(
            RULE_PARTIAL_CENTER,
            THEOREM_PARTIAL_CENTER,
            base_pre.model_hash,
            base_pre.content_hash(),
            po.content_hash(),
            base_cert.witness.clone(),
        )
    };
    let mut pc_bad_kind = pc_ok1.clone();
    pc_bad_kind.state_vars[2].kind = VarKind::Deterministic;
    assert!(
        verify_certificate(&base_pre, &pc_bad_kind, &reseal_pc(&pc_bad_kind, &cert_ok1)).is_err(),
        "verify_partial_center MUST reject non-Param partial_var"
    );
    let mut pc_bad_stage = pc_ok1.clone();
    pc_bad_stage.state_vars[2].ty.stage = Stage::Data;
    assert!(
        verify_certificate(
            &base_pre,
            &pc_bad_stage,
            &reseal_pc(&pc_bad_stage, &cert_ok1)
        )
        .is_err(),
        "verify_partial_center MUST reject Stage::Data partial_var"
    );
    let mut pc_bad_init = pc_ok1.clone();
    pc_bad_init.state_vars[2].init = Some(zero);
    assert!(
        verify_certificate(&base_pre, &pc_bad_init, &reseal_pc(&pc_bad_init, &cert_ok1)).is_err(),
        "verify_partial_center MUST reject non-None init on partial_var"
    );

    // ---- C. Kronecker GP [P1-2]: non-canonical Potential.scope -> REJECTED! ----
    let mut kmodel = Model::new("kgp_scope_test", None, sp);
    let d1 = kmodel.add_dim("N1", Size::Static(3), DimKind::Set, sp);
    let d2 = kmodel.add_dim("N2", Size::Static(3), DimKind::Set, sp);
    let k_zero = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let k_one = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let pos_ty = Ty {
        dtype: Dtype::Real,
        dims: vec![],
        support: Support::Lower(k_zero),
        stage: Stage::Param,
    };
    let alpha1 = kmodel.add_var("alpha1", VarKind::Param, pos_ty.clone(), None, sp);
    let ell1 = kmodel.add_var("ell1", VarKind::Param, pos_ty.clone(), None, sp);
    let alpha2 = kmodel.add_var("alpha2", VarKind::Param, pos_ty.clone(), None, sp);
    let ell2 = kmodel.add_var("ell2", VarKind::Param, pos_ty.clone(), None, sp);
    let obs_sd_v = kmodel.add_var("sigma", VarKind::Param, pos_ty, None, sp);
    let x1_v = kmodel.add_var(
        "x1",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![d1],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let x2_v = kmodel.add_var(
        "x2",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![d2],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let y_grid_v = kmodel.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![d1, d2],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let a1_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha1),
            dims: vec![],
        },
        sp,
    );
    let l1_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(ell1),
            dims: vec![],
        },
        sp,
    );
    let a2_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha2),
            dims: vec![],
        },
        sp,
    );
    let l2_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(ell2),
            dims: vec![],
        },
        sp,
    );
    let sd_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(obs_sd_v),
            dims: vec![],
        },
        sp,
    );
    let sd2_e = kmodel.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![sd_e, sd_e],
        },
        sp,
    );
    let x1_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x1_v),
            dims: vec![],
        },
        sp,
    );
    let x2_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x2_v),
            dims: vec![],
        },
        sp,
    );
    let y_e = kmodel.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_grid_v),
            dims: vec![],
        },
        sp,
    );
    let cov_e = kmodel.exprs.push(
        ExprKind::LinOp(LinOp::Sum(vec![
            LinOp::Kron(
                Box::new(LinOp::Kernel {
                    dim: d1,
                    kernel: GpKernel::Rbf,
                    inputs: x1_e,
                    params: vec![a1_e, l1_e],
                }),
                Box::new(LinOp::Kernel {
                    dim: d2,
                    kernel: GpKernel::Rbf,
                    inputs: x2_e,
                    params: vec![a2_e, l2_e],
                }),
            ),
            LinOp::Kron(
                Box::new(LinOp::Diag {
                    dim: d1,
                    diag: sd2_e,
                }),
                Box::new(LinOp::Diag {
                    dim: d2,
                    diag: k_one,
                }),
            ),
        ])),
        sp,
    );
    kmodel.factors = vec![Factor {
        id: FactorId(0),
        plates: vec![],
        kind: FactorKind::Dist {
            family: DistFamily::MvNormal,
            value: y_e,
            args: vec![k_zero, cov_e],
            role: FactorRole::Observed,
        },
        modifier: None,
        span: sp,
    }];
    let kgp_pre = kmodel.to_constrained_density();
    let mut kgp_post = kgp_pre.clone();
    let marg_call = kgp_post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_KRONECKER_GP_MARGINAL),
            args: vec![k_zero, x1_e, x2_e, y_e, sd_e, a1_e, l1_e, a2_e, l2_e],
        },
        sp,
    );
    kgp_post.factors = vec![Factor {
        id: FactorId(1),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: marg_call,
            scope: vec![alpha1, ell1, alpha2, ell2, obs_sd_v, x1_v, x2_v, y_grid_v],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    }];
    let kgp_w = KroneckerGpWitness {
        eliminated_var: None,
        dim1: d1,
        dim2: d2,
        prior_factor_id: None,
        obs_factor_id: FactorId(0),
        prior_mean: k_zero,
        kernel1: GpKernel::Rbf,
        inputs1: x1_e,
        params1: vec![a1_e, l1_e],
        jitter1: None,
        kernel2: GpKernel::Rbf,
        inputs2: x2_e,
        params2: vec![a2_e, l2_e],
        jitter2: None,
        obs_var: y_grid_v,
        obs_sd: sd_e,
        marginal_factor_id: FactorId(1),
        reconstruct_expr: None,
    };
    let seal_kgp = |po: &Density<Constrained>| {
        RewriteCertificate::seal(
            RULE_KRONECKER_GP_MARGINAL,
            THEOREM_KRONECKER_GP_MARGINAL,
            kgp_pre.model_hash,
            kgp_pre.content_hash(),
            po.content_hash(),
            CertWitness::KroneckerGp(kgp_w.clone()),
        )
    };
    verify_certificate(&kgp_pre, &kgp_post, &seal_kgp(&kgp_post))
        .expect("canonical Kronecker GP scope must pass");

    // Mutant C1 [P1-2]: subset scope (only `y_grid_v`, omitting hyperparameters) -> REJECTED!
    let mut kgp_subset = kgp_post.clone();
    if let FactorKind::Potential { scope, .. } = &mut kgp_subset.factors[0].kind {
        *scope = vec![y_grid_v];
    }
    assert!(
        verify_certificate(&kgp_pre, &kgp_subset, &seal_kgp(&kgp_subset)).is_err(),
        "verify_kronecker_gp MUST reject permissive subset Potential.scope"
    );

    // Mutant C2 [P1-2]: extra bogus variable in scope -> REJECTED!
    let mut kgp_extra = kgp_post;
    if let FactorKind::Potential { scope, .. } = &mut kgp_extra.factors[0].kind {
        scope.push(VarId(999));
    }
    assert!(
        verify_certificate(&kgp_pre, &kgp_extra, &seal_kgp(&kgp_extra)).is_err(),
        "verify_kronecker_gp MUST reject extra variable in Potential.scope"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn verify_thin_qr_rejects_tampered_theta_stage_or_init() {
    use numenomics_model::{KernelId, Size, Ty, VarDecl};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("thin_qr_tamper", None, sp);
    let n_dim = model.add_dim("N", Size::Static(4), DimKind::Set, sp);
    let p_dim = model.add_dim("P", Size::Static(2), DimKind::Set, sp);
    let x_v = model.add_var(
        "X",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim, p_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let y_v = model.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let beta_v = model.add_var(
        "beta",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![p_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let x_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_v),
            dims: vec![],
        },
        sp,
    );
    let beta_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(beta_v),
            dims: vec![],
        },
        sp,
    );
    let y_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: vec![],
        },
        sp,
    );
    let zero_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let x_beta_e = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(x_e, vec![0, 1]), (beta_e, vec![1])],
            output: vec![0],
        },
        sp,
    );
    model.factors = vec![
        Factor {
            id: FactorId(0),
            plates: vec![],
            kind: FactorKind::Dist {
                value: beta_e,
                family: DistFamily::Normal,
                args: vec![zero_e, one_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![],
            kind: FactorKind::Dist {
                value: y_e,
                family: DistFamily::Normal,
                args: vec![x_beta_e, one_e],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
    ];

    let pre = model.to_constrained_density();
    let theta_v = VarId(99);
    let mut post = pre.clone();
    post.state_vars[0] = VarDecl {
        id: theta_v,
        name: "beta__qr_theta".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![p_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: None,
        span: sp,
    };
    let q_ast_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_Q_AST_KERNEL),
            args: vec![x_e],
        },
        sp,
    );
    let r_ast_inv_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_R_AST_INV_KERNEL),
            args: vec![x_e],
        },
        sp,
    );
    let theta_e = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(theta_v),
            dims: vec![],
        },
        sp,
    );
    let beta_init = post.exprs.push(
        ExprKind::Contract {
            inputs: vec![(r_ast_inv_e, vec![0, 1]), (theta_e, vec![1])],
            output: vec![0],
        },
        sp,
    );
    let q_theta_e = post.exprs.push(
        ExprKind::Contract {
            inputs: vec![(q_ast_e, vec![0, 1]), (theta_e, vec![1])],
            output: vec![0],
        },
        sp,
    );
    let jac_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(THIN_QR_LOG_ABS_DET_INV_KERNEL),
            args: vec![x_e],
        },
        sp,
    );
    post.deterministic_vars.push(VarDecl {
        id: beta_v,
        name: "beta".into(),
        kind: VarKind::Deterministic,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![p_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: Some(beta_init),
        span: sp,
    });
    post.factors[1].kind = FactorKind::Dist {
        value: y_e,
        family: DistFamily::Normal,
        args: vec![q_theta_e, one_e],
        role: FactorRole::Observed,
    };
    post.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: jac_e,
            scope: vec![x_v],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let w = ThinQrWitness {
        beta_var: beta_v,
        theta_var: theta_v,
        design_var: x_v,
        obs_dim: n_dim,
        pred_dim: p_dim,
        transposed: false,
        q_ast_expr: q_ast_e,
        r_ast_inv_expr: r_ast_inv_e,
        jacobian_factor_id: FactorId(2),
        rewritten_sites: vec![(x_beta_e, q_theta_e)],
    };
    let seal = |po: &Density<Constrained>| {
        RewriteCertificate::seal(
            RULE_THIN_QR,
            THEOREM_THIN_QR,
            pre.model_hash,
            pre.content_hash(),
            po.content_hash(),
            CertWitness::ThinQr(w.clone()),
        )
    };
    verify_certificate(&pre, &post, &seal(&post)).expect("valid thin_qr must pass");

    // Tamper 1: forge `theta.ty.stage = Stage::Data` -> MUST be rejected.
    let mut bad_stage = post.clone();
    bad_stage.state_vars[0].ty.stage = Stage::Data;
    assert!(
        verify_certificate(&pre, &bad_stage, &seal(&bad_stage)).is_err(),
        "verify_thin_qr MUST reject theta with Stage::Data"
    );

    // Tamper 2: forge `theta.init = Some(...)` -> MUST be rejected.
    let mut bad_init = post;
    bad_init.state_vars[0].init = Some(zero_e);
    assert!(
        verify_certificate(&pre, &bad_init, &seal(&bad_init)).is_err(),
        "verify_thin_qr MUST reject theta with non-None init"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn verify_thin_qr_deterministic_stage_data_xc_and_fail_closed_tamper_controls() {
    use numenomics_model::{KernelId, ScanOutput, Size, Ty, VarDecl};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("thin_qr_det_xc", None, sp);
    let n_dim = model.add_dim("N", Size::Static(6), DimKind::Set, sp);
    let k_dim = model.add_dim("K", Size::Static(3), DimKind::Seq, sp);
    let kc_dim = model.add_dim("Kc", Size::Static(2), DimKind::Seq, sp);

    let x_v = model.add_var(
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
    let y_v = model.add_var(
        "Y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let b_v = model.add_var(
        "b",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![kc_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let alpha_v = model.add_var(
        "Intercept",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let carry_m = VarId(40);
    let carry_xc = VarId(41);

    let zero_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let one_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(1)),
            dims: vec![],
        },
        sp,
    );
    let zeros_n = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Fill {
                value: Literal::Real(0.0),
            },
            dims: vec![n_dim],
        },
        sp,
    );
    let x_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_v),
            dims: vec![],
        },
        sp,
    );
    let x_t = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(x_ref, vec![0, 1])],
            output: vec![1, 0],
        },
        sp,
    );
    let kc_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(kc_dim),
            dims: vec![],
        },
        sp,
    );
    let kc_plus_1 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![kc_idx, one_i],
        },
        sp,
    );
    let col_k = model.exprs.push(
        ExprKind::Gather {
            source: x_t,
            dim: k_dim,
            axis: 0,
            index: kc_plus_1,
        },
        sp,
    );
    let col_mean = model.exprs.push(
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            dims: vec![n_dim],
            arg: col_k,
        },
        sp,
    );
    let means_scan = model.exprs.push(
        ExprKind::Scan {
            seq_dim: kc_dim,
            init: zero_e,
            carry_var: carry_m,
            body: col_mean,
            output: ScanOutput::All,
        },
        sp,
    );
    let means_v = model.add_var(
        "means_X",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![kc_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        Some(means_scan),
        sp,
    );
    let means_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(means_v),
            dims: vec![],
        },
        sp,
    );
    let means_k = model.exprs.push(
        ExprKind::Gather {
            source: means_ref,
            dim: kc_dim,
            axis: 0,
            index: kc_idx,
        },
        sp,
    );
    let centered_col = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Sub,
            args: vec![col_k, means_k],
        },
        sp,
    );
    let xc_scan = model.exprs.push(
        ExprKind::Scan {
            seq_dim: kc_dim,
            init: zeros_n,
            carry_var: carry_xc,
            body: centered_col,
            output: ScanOutput::All,
        },
        sp,
    );
    let xc_v = model.add_var(
        "Xc",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![kc_dim, n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        Some(xc_scan),
        sp,
    );

    let xc_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(xc_v),
            dims: vec![],
        },
        sp,
    );
    let b_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(b_v),
            dims: vec![],
        },
        sp,
    );
    let alpha_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha_v),
            dims: vec![],
        },
        sp,
    );
    let y_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: vec![],
        },
        sp,
    );
    let n_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n_dim),
            dims: vec![],
        },
        sp,
    );
    let y_i = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let xc_i = model.exprs.push(
        ExprKind::Gather {
            source: xc_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let b_dot_xc_i = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(b_ref, vec![0]), (xc_i, vec![0])],
            output: vec![],
        },
        sp,
    );
    let mu_i = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![alpha_ref, b_dot_xc_i],
        },
        sp,
    );
    model.factors = vec![
        Factor {
            id: FactorId(0),
            plates: vec![],
            kind: FactorKind::Dist {
                value: b_ref,
                family: DistFamily::Normal,
                args: vec![zero_e, one_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![],
            kind: FactorKind::Dist {
                value: alpha_ref,
                family: DistFamily::Normal,
                args: vec![zero_e, one_e],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(2),
            plates: vec![n_dim],
            kind: FactorKind::Dist {
                value: y_i,
                family: DistFamily::Normal,
                args: vec![mu_i, one_e],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
    ];

    let pre = model.to_constrained_density();
    let theta_v = VarId(99);
    let build_post_and_witness =
        |base_pre: &Density<Constrained>, transposed_flag: bool, use_transpose_in_kernels: bool| {
            let mut post = base_pre.clone();
            post.state_vars[0] = VarDecl {
                id: theta_v,
                name: "b_theta".into(),
                kind: VarKind::Param,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![kc_dim],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                init: None,
                span: sp,
            };
            let xc_mat = if use_transpose_in_kernels {
                post.exprs.push(
                    ExprKind::Contract {
                        inputs: vec![(xc_ref, vec![0, 1])],
                        output: vec![1, 0],
                    },
                    sp,
                )
            } else {
                xc_ref
            };
            let q_ast_e = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(THIN_QR_Q_AST_KERNEL),
                    args: vec![xc_mat],
                },
                sp,
            );
            let r_ast_inv_e = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(THIN_QR_R_AST_INV_KERNEL),
                    args: vec![xc_mat],
                },
                sp,
            );
            let jac_e = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId::new(THIN_QR_LOG_ABS_DET_INV_KERNEL),
                    args: vec![xc_mat],
                },
                sp,
            );
            let theta_e = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(theta_v),
                    dims: vec![],
                },
                sp,
            );
            let q_row = post.exprs.push(
                ExprKind::Gather {
                    source: q_ast_e,
                    dim: n_dim,
                    axis: 0,
                    index: n_idx,
                },
                sp,
            );
            let q_dot_theta = post.exprs.push(
                ExprKind::Contract {
                    inputs: vec![(q_row, vec![0]), (theta_e, vec![0])],
                    output: vec![],
                },
                sp,
            );
            let new_mu_i = post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![alpha_ref, q_dot_theta],
                },
                sp,
            );
            let b_init = post.exprs.push(
                ExprKind::Contract {
                    inputs: vec![(r_ast_inv_e, vec![0, 1]), (theta_e, vec![1])],
                    output: vec![0],
                },
                sp,
            );
            post.deterministic_vars.push(VarDecl {
                id: b_v,
                name: "b".into(),
                kind: VarKind::Deterministic,
                ty: Ty {
                    dtype: Dtype::Real,
                    dims: vec![kc_dim],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                init: Some(b_init),
                span: sp,
            });
            post.factors[2].kind = FactorKind::Dist {
                value: y_i,
                family: DistFamily::Normal,
                args: vec![new_mu_i, one_e],
                role: FactorRole::Observed,
            };
            post.factors.push(Factor {
                id: FactorId(3),
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: jac_e,
                    scope: vec![xc_v],
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let w = ThinQrWitness {
                beta_var: b_v,
                theta_var: theta_v,
                design_var: xc_v,
                obs_dim: n_dim,
                pred_dim: kc_dim,
                transposed: transposed_flag,
                q_ast_expr: q_ast_e,
                r_ast_inv_expr: r_ast_inv_e,
                jacobian_factor_id: FactorId(3),
                rewritten_sites: vec![(b_dot_xc_i, q_dot_theta)],
            };
            let cert = RewriteCertificate::seal(
                RULE_THIN_QR,
                THEOREM_THIN_QR,
                base_pre.model_hash,
                base_pre.content_hash(),
                post.content_hash(),
                CertWitness::ThinQr(w),
            );
            (post, cert)
        };

    // 1. Valid transposed Stage::Data deterministic `Xc` passes TCB verification!
    let (valid_post, valid_cert) = build_post_and_witness(&pre, true, true);
    verify_certificate(&pre, &valid_post, &valid_cert)
        .expect("valid Stage::Data deterministic transposed Xc must verify");

    // 2. Digest commits to `transposed` flag.
    let (_, unt_cert) = build_post_and_witness(&pre, false, true);
    assert_ne!(
        valid_cert.digest, unt_cert.digest,
        "ThinQrWitness.transposed must be committed in certificate digest"
    );

    // 3. Mismatched `transposed: false` or omitted transpose in kernels MUST be rejected!
    let (bad_flag_post, bad_flag_cert) = build_post_and_witness(&pre, false, false);
    assert!(
        verify_certificate(&pre, &bad_flag_post, &bad_flag_cert).is_err(),
        "verify_thin_qr MUST reject transposed=false for [Kc, N] design_var"
    );
    let (bad_kern_post, bad_kern_cert) = build_post_and_witness(&pre, true, false);
    assert!(
        verify_certificate(&pre, &bad_kern_post, &bad_kern_cert).is_err(),
        "verify_thin_qr MUST reject thin_qr.*(Xc) without transpose when transposed=true"
    );

    // 4. Transitive parameter dependency (forging `means_X` to reference `Intercept` while lying
    //    that both `means_X` and `Xc` have `Stage::Data`) MUST be rejected fail-closed!
    let mut param_dep_pre = pre.clone();
    let bad_col_mean = param_dep_pre.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![col_mean, alpha_ref],
        },
        sp,
    );
    let bad_means_scan = param_dep_pre.exprs.push(
        ExprKind::Scan {
            seq_dim: kc_dim,
            init: zero_e,
            carry_var: carry_m,
            body: bad_col_mean,
            output: ScanOutput::All,
        },
        sp,
    );
    param_dep_pre.deterministic_vars[0].init = Some(bad_means_scan);
    let (param_dep_post, param_dep_cert) = build_post_and_witness(&param_dep_pre, true, true);
    assert!(
        verify_certificate(&param_dep_pre, &param_dep_post, &param_dep_cert).is_err(),
        "verify_thin_qr MUST reject deterministic Xc transitively depending on Param `Intercept`"
    );

    // 5. Direct `_rng` draw inside `Xc` initializer (forged `Stage::Data`) MUST be rejected!
    let mut rng_pre = pre.clone();
    let bad_rng = rng_pre.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new("normal_rng"),
            args: vec![zero_e, one_e],
        },
        sp,
    );
    let bad_rng_col = rng_pre.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![centered_col, bad_rng],
        },
        sp,
    );
    let bad_rng_scan = rng_pre.exprs.push(
        ExprKind::Scan {
            seq_dim: kc_dim,
            init: zeros_n,
            carry_var: carry_xc,
            body: bad_rng_col,
            output: ScanOutput::All,
        },
        sp,
    );
    rng_pre.deterministic_vars[1].init = Some(bad_rng_scan);
    let (rng_post, rng_cert) = build_post_and_witness(&rng_pre, true, true);
    assert!(
        verify_certificate(&rng_pre, &rng_post, &rng_cert).is_err(),
        "verify_thin_qr MUST reject deterministic Xc calling an `_rng` kernel"
    );

    // 6. Unbound free `PlateIndex` inside `Xc` initializer MUST be rejected!
    let mut free_plate_pre = pre.clone();
    let bad_fp_col = free_plate_pre.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![centered_col, n_idx],
        },
        sp,
    );
    let bad_fp_scan = free_plate_pre.exprs.push(
        ExprKind::Scan {
            seq_dim: kc_dim,
            init: zeros_n,
            carry_var: carry_xc,
            body: bad_fp_col,
            output: ScanOutput::All,
        },
        sp,
    );
    free_plate_pre.deterministic_vars[1].init = Some(bad_fp_scan);
    let (fp_post, fp_cert) = build_post_and_witness(&free_plate_pre, true, true);
    assert!(
        verify_certificate(&free_plate_pre, &fp_post, &fp_cert).is_err(),
        "verify_thin_qr MUST reject deterministic Xc containing unbound PlateIndex"
    );

    // 7. Cyclic deterministic dependency (`means_X` references `Xc`) MUST be rejected!
    let mut cyc_pre = pre.clone();
    let cyc_expr = cyc_pre.exprs.push(
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            dims: vec![n_dim],
            arg: xc_ref,
        },
        sp,
    );
    cyc_pre.deterministic_vars[0].init = Some(cyc_expr);
    let (cyc_post, cyc_cert) = build_post_and_witness(&cyc_pre, true, true);
    assert!(
        verify_certificate(&cyc_pre, &cyc_post, &cyc_cert).is_err(),
        "verify_thin_qr MUST reject cyclic deterministic design_var"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn helmert_zero_mean_certificate_tamper_and_soundness_checks() {
    use numenomics_model::{KernelId, Model, Size, Ty, VarDecl};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("hzm_tamper", None, sp);
    let g_dim = model.add_dim("G", Size::Static(4), DimKind::Seq, sp);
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
    let two = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(2.0)),
            dims: vec![],
        },
        sp,
    );
    let sigma_var = model.add_var(
        "sigma",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let u_var = model.add_var(
        "u",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let y_var = model.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let u_zs_var = VarId(y_var.0 + 1);

    let sigma_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_var),
            dims: vec![],
        },
        sp,
    );
    let u_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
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
    let u_g = model.exprs.push(
        ExprKind::Gather {
            source: u_ref,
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
    let u_mean = model.exprs.push(
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            arg: u_ref,
            dims: vec![g_dim],
        },
        sp,
    );
    let u_centered = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Sub,
            args: vec![u_g, u_mean],
        },
        sp,
    );

    model.add_factor(
        vec![],
        FactorKind::Dist {
            family: DistFamily::HalfNormal,
            value: sigma_ref,
            args: vec![two],
            role: FactorRole::Latent,
        },
        sp,
    );
    let u_prior_fid = model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: u_g,
            args: vec![zero, sigma_ref],
            role: FactorRole::Latent,
        },
        sp,
    );
    let obs_fid = model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_g,
            args: vec![u_centered, one],
            role: FactorRole::Observed,
        },
        sp,
    );
    let pre = model.to_constrained_density();

    let mut post = pre.clone();
    post.state_vars[1] = VarDecl {
        id: u_zs_var,
        name: "u_zs".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::ZeroSum(g_dim),
            stage: Stage::Param,
        },
        init: None,
        span: sp,
    };
    let u_zs_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_zs_var),
            dims: vec![],
        },
        sp,
    );
    let u_zs_g = post.exprs.push(
        ExprKind::Gather {
            source: u_zs_ref,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let collapsed_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(HELMERT_ZERO_MEAN_PRIOR_KERNEL),
            args: vec![u_zs_ref, sigma_ref],
        },
        sp,
    );
    let collapsed_fid = FactorId(obs_fid.0 + 1);
    post.factors = vec![
        pre.factors[0].clone(),
        Factor {
            id: obs_fid,
            plates: vec![g_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_g,
                args: vec![u_zs_g, one],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: collapsed_fid,
            plates: vec![],
            kind: FactorKind::Potential {
                expr: collapsed_expr,
                scope: vec![sigma_var, u_zs_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        },
    ];

    let w = HelmertZeroMeanWitness {
        group_var: u_var,
        plate_dim: g_dim,
        u_zs_var,
        group_prior_factor: u_prior_fid,
        sigma: sigma_ref,
        collapsed_prior_factor: collapsed_fid,
        non_centered_zs: false,
    };
    let seal =
        |pr: &Density<Constrained>, po: &Density<Constrained>, wit: &HelmertZeroMeanWitness| {
            RewriteCertificate::seal(
                RULE_HELMERT_ZERO_MEAN,
                THEOREM_HELMERT_ZERO_MEAN,
                pr.model_hash,
                pr.content_hash(),
                po.content_hash(),
                CertWitness::HelmertZeroMean(wit.clone()),
            )
        };
    verify_certificate(&pre, &post, &seal(&pre, &post, &w))
        .expect("valid helmert_zero_mean cert must verify");

    // Tamper 1: wrong theorem name (trying to cite intercept-collapse theorem).
    let wrong_thm = RewriteCertificate::seal(
        RULE_HELMERT_ZERO_MEAN,
        THEOREM_HELMERT_COLLAPSE,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::HelmertZeroMean(w.clone()),
    );
    assert!(verify_certificate(&pre, &post, &wrong_thm).is_err());

    // Tamper 2: `u_zs` has `Support::Real` instead of `Support::ZeroSum(g_dim)`.
    let mut bad_sup = post.clone();
    bad_sup.state_vars[1].ty.support = Support::Real;
    assert!(verify_certificate(&pre, &bad_sup, &seal(&pre, &bad_sup, &w)).is_err());

    // Tamper 3: `u_zs` has `Stage::Data` or non-None `init`.
    let mut bad_stage = post.clone();
    bad_stage.state_vars[1].ty.stage = Stage::Data;
    assert!(verify_certificate(&pre, &bad_stage, &seal(&pre, &bad_stage, &w)).is_err());
    let mut bad_init = post.clone();
    bad_init.state_vars[1].init = Some(zero);
    assert!(verify_certificate(&pre, &bad_init, &seal(&pre, &bad_init, &w)).is_err());

    // Tamper 4: non-canonical `collapsed_prior_factor` scope (missing `sigma_var`).
    let mut bad_scope = post.clone();
    if let FactorKind::Potential { scope, .. } = &mut bad_scope.factors[2].kind {
        *scope = vec![u_zs_var];
    }
    assert!(verify_certificate(&pre, &bad_scope, &seal(&pre, &bad_scope, &w)).is_err());

    // Tamper 5: `non_centered_zs` mismatch between witness and kernel args.
    let mut bad_w = w.clone();
    bad_w.non_centered_zs = true;
    assert!(verify_certificate(&pre, &post, &seal(&pre, &post, &bad_w)).is_err());

    // Tamper 6: static `K = 1 < 2`.
    let mut small_pre = pre.clone();
    small_pre.dims[0].size = Size::Static(1);
    let mut small_post = post.clone();
    small_post.dims[0].size = Size::Static(1);
    assert!(
        verify_certificate(&small_pre, &small_post, &seal(&small_pre, &small_post, &w)).is_err()
    );

    // Tamper 7: non-zero prior mean (`Normal(1.0, sigma)`).
    let mut nz_pre = pre.clone();
    if let FactorKind::Dist { args, .. } = &mut nz_pre.factors[1].kind {
        args[0] = one;
    }
    assert!(verify_certificate(&nz_pre, &post, &seal(&nz_pre, &post, &w)).is_err());

    // Tamper 8: uncentered reference to `u` in surviving factor (`y[g] ~ normal(u[g], 1)`).
    let mut uncentered_pre = pre.clone();
    if let FactorKind::Dist { args, .. } = &mut uncentered_pre.factors[2].kind {
        args[0] = u_g;
    }
    assert!(verify_certificate(&uncentered_pre, &post, &seal(&uncentered_pre, &post, &w)).is_err());

    // Tamper 9: non-isotropic vector scale `sigma: real[G]` (`sigma_var` given dim `[g_dim]`).
    let mut vec_sig_pre = pre.clone();
    vec_sig_pre.state_vars[0].ty.dims = vec![g_dim];
    let mut vec_sig_post = post.clone();
    vec_sig_post.state_vars[0].ty.dims = vec![g_dim];
    assert!(
        verify_certificate(
            &vec_sig_pre,
            &vec_sig_post,
            &seal(&vec_sig_pre, &vec_sig_post, &w)
        )
        .is_err()
    );

    // Tamper 10: zero `u - mean(u)` uses in deterministics/factors (vacuous rewrite).
    let mut no_use_pre = pre.clone();
    if let FactorKind::Dist { args, .. } = &mut no_use_pre.factors[2].kind {
        args[0] = zero;
    }
    let mut no_use_post = post.clone();
    if let FactorKind::Dist { args, .. } = &mut no_use_post.factors[1].kind {
        args[0] = zero;
    }
    assert!(
        verify_certificate(
            &no_use_pre,
            &no_use_post,
            &seal(&no_use_pre, &no_use_post, &w)
        )
        .is_err()
    );

    // Tamper 11 (Astra R1 P1 #2): uncentered `Atom::Ref(u)` carrying nonempty `dims`
    // metadata in a surviving deterministic or likelihood MUST be rejected even with
    // freshly sealed certificate hashes.
    let mut dims_det_pre = pre.clone();
    let bad_ref_pre = dims_det_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![g_dim],
        },
        sp,
    );
    let leak_det_var = VarId(u_zs_var.0 + 1);
    let leak_det_decl = VarDecl {
        id: leak_det_var,
        name: "u_leak".into(),
        kind: VarKind::Deterministic,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: Some(bad_ref_pre),
        span: sp,
    };
    dims_det_pre.deterministic_vars.push(leak_det_decl.clone());
    let mut dims_det_post = post.clone();
    let bad_ref_post = dims_det_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![g_dim],
        },
        sp,
    );
    dims_det_post.deterministic_vars.push(VarDecl {
        init: Some(bad_ref_post),
        ..leak_det_decl
    });
    assert!(
        verify_certificate(
            &dims_det_pre,
            &dims_det_post,
            &seal(&dims_det_pre, &dims_det_post, &w)
        )
        .is_err(),
        "verify_helmert_zero_mean MUST reject uncentered Atom::Ref(u) with nonempty dims in deterministic"
    );

    let mut dims_lik_pre = pre.clone();
    let bad_ref_lik_pre = dims_lik_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![g_dim],
        },
        sp,
    );
    let bad_g_pre = dims_lik_pre.exprs.push(
        ExprKind::Gather {
            source: bad_ref_lik_pre,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let bad_sum_pre = dims_lik_pre.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![u_centered, bad_g_pre],
        },
        sp,
    );
    if let FactorKind::Dist { args, .. } = &mut dims_lik_pre.factors[2].kind {
        args[0] = bad_sum_pre;
    }
    let mut dims_lik_post = post.clone();
    let bad_ref_lik_post = dims_lik_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![g_dim],
        },
        sp,
    );
    let bad_g_post = dims_lik_post.exprs.push(
        ExprKind::Gather {
            source: bad_ref_lik_post,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let bad_sum_post = dims_lik_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![u_zs_g, bad_g_post],
        },
        sp,
    );
    if let FactorKind::Dist { args, .. } = &mut dims_lik_post.factors[1].kind {
        args[0] = bad_sum_post;
    }
    assert!(
        verify_certificate(
            &dims_lik_pre,
            &dims_lik_post,
            &seal(&dims_lik_pre, &dims_lik_post, &w)
        )
        .is_err(),
        "verify_helmert_zero_mean MUST reject uncentered Atom::Ref(u) with nonempty dims in likelihood"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn verify_partial_center_from_non_centered_accepts_valid_and_rejects_mutants() {
    use numenomics_model::{KernelId, Size, Ty, VarDecl};
    let sp = SourceSpan::SYNTHETIC;
    let mut m = Model::new("brms_pc_cert", None, sp);
    let m1_dim = m.add_dim("M_1", Size::Static(1), DimKind::Seq, sp);
    let n1_dim = m.add_dim("N_1", Size::Static(3), DimKind::Set, sp);
    let zero_r = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one_r = m.exprs.push(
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
    let sd_var = m.add_var(
        "sd_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m1_dim],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let z_var = m.add_var(
        "z_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m1_dim, n1_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let sd_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sd_var),
            dims: vec![],
        },
        sp,
    );
    let sd_0 = m.exprs.push(
        ExprKind::Gather {
            source: sd_ref,
            dim: m1_dim,
            axis: 0,
            index: zero_i,
        },
        sp,
    );
    let z_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z_var),
            dims: vec![],
        },
        sp,
    );
    let z_0 = m.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: m1_dim,
            axis: 0,
            index: zero_i,
        },
        sp,
    );
    let r_init = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![sd_0, z_0],
        },
        sp,
    );
    let r_var = m.add_var(
        "r_1_1",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n1_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        Some(r_init),
        sp,
    );
    let m1_idx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(m1_dim),
            dims: vec![],
        },
        sp,
    );
    let n1_idx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n1_dim),
            dims: vec![],
        },
        sp,
    );
    let sd_i = m.exprs.push(
        ExprKind::Gather {
            source: sd_ref,
            dim: m1_dim,
            axis: 0,
            index: m1_idx,
        },
        sp,
    );
    let z_i = m.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: m1_dim,
            axis: 0,
            index: m1_idx,
        },
        sp,
    );
    let z_ij = m.exprs.push(
        ExprKind::Gather {
            source: z_i,
            dim: n1_dim,
            axis: 0,
            index: n1_idx,
        },
        sp,
    );
    m.factors.push(Factor {
        id: FactorId(0),
        plates: vec![m1_dim],
        kind: FactorKind::Dist {
            family: DistFamily::Exponential,
            value: sd_i,
            args: vec![one_r],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    m.factors.push(Factor {
        id: FactorId(1),
        plates: vec![m1_dim, n1_dim],
        kind: FactorKind::Dist {
            family: DistFamily::Normal,
            value: z_ij,
            args: vec![zero_r, one_r],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });

    let pre = m.to_constrained_density();
    let alphas = [0.2_f64, 0.5, 0.8];
    let pc_var = VarId(99);
    let mut post = pre.clone();
    post.state_vars[1] = VarDecl {
        id: pc_var,
        name: "z_1_pc".to_owned(),
        kind: VarKind::Param,
        ty: pre.state_vars[1].ty.clone(),
        init: None,
        span: sp,
    };
    let zeta_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(pc_var),
            dims: vec![],
        },
        sp,
    );
    let zeta_0 = post.exprs.push(
        ExprKind::Gather {
            source: zeta_ref,
            dim: m1_dim,
            axis: 0,
            index: zero_i,
        },
        sp,
    );
    let inv_sd0 = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Inv,
            args: vec![sd_0],
        },
        sp,
    );
    let mut a_exprs = Vec::new();
    let mut om_exprs = Vec::new();
    let mut a_bits = Vec::new();
    for &a in &alphas {
        a_bits.push(a.to_bits());
        a_exprs.push(post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(a)),
                dims: vec![],
            },
            sp,
        ));
        om_exprs.push(post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0 - a)),
                dims: vec![],
            },
            sp,
        ));
    }
    let mut r_args = vec![zero_r, sd_0, zeta_0];
    r_args.extend_from_slice(&a_exprs);
    let r_post_init = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: r_args,
        },
        sp,
    );
    post.deterministic_vars[0].init = Some(r_post_init);

    let mut z_args = vec![zero_r, inv_sd0, zeta_ref];
    z_args.extend_from_slice(&om_exprs);
    let z_post_init = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: z_args,
        },
        sp,
    );
    let mut z_det = pre.state_vars[1].clone();
    z_det.kind = VarKind::Deterministic;
    z_det.init = Some(z_post_init);
    post.deterministic_vars.push(z_det);

    let mut prior_args = vec![zeta_ref, sd_0];
    prior_args.extend_from_slice(&a_exprs);
    let prior_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_PRIOR_KERNEL),
            args: prior_args,
        },
        sp,
    );
    post.factors.retain(|f| f.id != FactorId(1));
    let mut scope = vec![sd_var, pc_var];
    scope.sort_unstable();
    post.factors.push(Factor {
        id: FactorId(2),
        plates: vec![],
        kind: FactorKind::Potential {
            expr: prior_e,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let valid_w = PartialCenterWitness {
        centered_var: z_var,
        partial_var: pc_var,
        plate_dim: n1_dim,
        prior_factor_id: FactorId(1),
        partial_prior_factor_id: FactorId(2),
        loc: zero_r,
        scale: sd_0,
        alpha_bits: a_bits,
        from_non_centered: true,
        unit_leading_dim: Some(m1_dim),
        scaled_det_var: Some(r_var),
    };
    let seal = |pr: &Density<Constrained>, po: &Density<Constrained>, w: &PartialCenterWitness| {
        RewriteCertificate::seal(
            RULE_PARTIAL_CENTER,
            THEOREM_PARTIAL_CENTER,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::PartialCenter(w.clone()),
        )
    };

    // Valid non-centered 2D brms partial-centering witness passes.
    verify_certificate(&pre, &post, &seal(&pre, &post, &valid_w))
        .expect("valid non-centered PartialCenterWitness must pass");

    // Mutant A: `unit_leading_dim` with static size 2 != 1 -> REJECTED!
    let mut pre_m2 = pre.clone();
    pre_m2.dims[0].size = Size::Static(2);
    let mut post_m2 = post.clone();
    post_m2.dims[0].size = Size::Static(2);
    assert!(
        verify_certificate(&pre_m2, &post_m2, &seal(&pre_m2, &post_m2, &valid_w)).is_err(),
        "verify_partial_center MUST reject unit_leading_dim with static size != 1"
    );

    // Mutant B: wrong `scaled_det_var` pre init (`sd_0 + z_0` instead of `sd_0 * z_0`) -> REJECTED!
    let mut pre_bad_r = pre.clone();
    let bad_r_pre = pre_bad_r.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![sd_0, z_0],
        },
        sp,
    );
    pre_bad_r.deterministic_vars[0].init = Some(bad_r_pre);
    let mut post_bad_r = post.clone();
    let _ = post_bad_r.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![sd_0, z_0],
        },
        sp,
    );
    assert!(
        verify_certificate(
            &pre_bad_r,
            &post_bad_r,
            &seal(&pre_bad_r, &post_bad_r, &valid_w)
        )
        .is_err(),
        "verify_partial_center MUST reject scaled_det_var whose pre init is not scale * z([0])"
    );

    // Mutant C: wrong `scaled_det_var` post init (`sd_0 * zeta_0` instead of `partial_center.fwd`) -> REJECTED!
    let mut post_bad_r_post = post.clone();
    let bad_r_post = post_bad_r_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![sd_0, zeta_0],
        },
        sp,
    );
    post_bad_r_post.deterministic_vars[0].init = Some(bad_r_post);
    assert!(
        verify_certificate(
            &pre,
            &post_bad_r_post,
            &seal(&pre, &post_bad_r_post, &valid_w)
        )
        .is_err(),
        "verify_partial_center MUST reject tampered scaled_det_var post init"
    );

    // Mutant D: missing `MapOp::Inv(scale)` in `z_1` binding (bare `scale` instead of `inv(scale)`) -> REJECTED!
    let mut post_no_inv = post;
    let mut bad_z_args = vec![zero_r, sd_0, zeta_ref];
    bad_z_args.extend_from_slice(&om_exprs);
    let bad_z_init = post_no_inv.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(PARTIAL_CENTER_FWD_KERNEL),
            args: bad_z_args,
        },
        sp,
    );
    post_no_inv.deterministic_vars.last_mut().unwrap().init = Some(bad_z_init);
    assert!(
        verify_certificate(&pre, &post_no_inv, &seal(&pre, &post_no_inv, &valid_w)).is_err(),
        "verify_partial_center MUST reject non-centered binding missing MapOp::Inv(scale)"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn redteam_verify_thin_qr_rejects_aliased_sum_mul_dims_and_static_dim_bounds() {
    use crate::CertError;
    use numenomics_model::{KernelId, ReduceOp, Size, Ty, VarDecl};

    let sp = SourceSpan::SYNTHETIC;
    let build_fixture = |n_size: Size, p_size: Size, alias_dims: bool, use_sum_mul: bool| {
        let mut model = Model::new("thin_qr_bounds_rt", None, sp);
        let n_dim = model.add_dim("N", n_size, DimKind::Set, sp);
        let p_dim = if alias_dims {
            n_dim
        } else {
            model.add_dim("P", p_size, DimKind::Set, sp)
        };
        let x_v = model.add_var(
            "X",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim, p_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let y_v = model.add_var(
            "y",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            sp,
        );
        let beta_v = model.add_var(
            "beta",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let x_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_v),
                dims: vec![],
            },
            sp,
        );
        let beta_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(beta_v),
                dims: vec![],
            },
            sp,
        );
        let y_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_v),
                dims: vec![],
            },
            sp,
        );
        let zero_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let one_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let x_beta_e = if use_sum_mul {
            let mul_e = model.exprs.push(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![x_e, beta_e],
                },
                sp,
            );
            model.exprs.push(
                ExprKind::Reduce {
                    op: ReduceOp::Sum,
                    dims: vec![p_dim],
                    arg: mul_e,
                },
                sp,
            )
        } else {
            model.exprs.push(
                ExprKind::Contract {
                    inputs: vec![(x_e, vec![0, 1]), (beta_e, vec![1])],
                    output: vec![0],
                },
                sp,
            )
        };
        model.factors = vec![
            Factor {
                id: FactorId(0),
                plates: vec![],
                kind: FactorKind::Dist {
                    value: beta_e,
                    family: DistFamily::Normal,
                    args: vec![zero_e, one_e],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![],
                kind: FactorKind::Dist {
                    value: y_e,
                    family: DistFamily::Normal,
                    args: vec![x_beta_e, one_e],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
        ];

        let pre = model.to_constrained_density();
        let theta_v = VarId(99);
        let mut post = pre.clone();
        post.state_vars[0] = VarDecl {
            id: theta_v,
            name: "beta__qr_theta".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            span: sp,
        };
        let q_ast_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_Q_AST_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        let r_ast_inv_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_R_AST_INV_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        let theta_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(theta_v),
                dims: vec![],
            },
            sp,
        );
        let beta_init = post.exprs.push(
            ExprKind::Contract {
                inputs: vec![(r_ast_inv_e, vec![0, 1]), (theta_e, vec![1])],
                output: vec![0],
            },
            sp,
        );
        let q_theta_e = post.exprs.push(
            ExprKind::Contract {
                inputs: vec![(q_ast_e, vec![0, 1]), (theta_e, vec![1])],
                output: vec![0],
            },
            sp,
        );
        let jac_e = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(THIN_QR_LOG_ABS_DET_INV_KERNEL),
                args: vec![x_e],
            },
            sp,
        );
        post.deterministic_vars.push(VarDecl {
            id: beta_v,
            name: "beta".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![p_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: Some(beta_init),
            span: sp,
        });
        post.factors[1].kind = FactorKind::Dist {
            value: y_e,
            family: DistFamily::Normal,
            args: vec![q_theta_e, one_e],
            role: FactorRole::Observed,
        };
        post.factors.push(Factor {
            id: FactorId(2),
            plates: vec![],
            kind: FactorKind::Potential {
                expr: jac_e,
                scope: vec![x_v],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let w = ThinQrWitness {
            beta_var: beta_v,
            theta_var: theta_v,
            design_var: x_v,
            obs_dim: n_dim,
            pred_dim: p_dim,
            transposed: false,
            q_ast_expr: q_ast_e,
            r_ast_inv_expr: r_ast_inv_e,
            jacobian_factor_id: FactorId(2),
            rewritten_sites: vec![(x_beta_e, q_theta_e)],
        };
        let cert = RewriteCertificate::seal(
            RULE_THIN_QR,
            THEOREM_THIN_QR,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::ThinQr(w),
        );
        (pre, post, cert)
    };

    // Baseline valid: N=4, P=2, distinct dims, ReduceOp::Sum(X * beta, P) -> accepted.
    let (pre_ok, post_ok, cert_ok) = build_fixture(Size::Static(4), Size::Static(2), false, true);
    verify_certificate(&pre_ok, &post_ok, &cert_ok)
        .expect("valid distinct-dim sum_mul thin-QR must verify");

    // 1. Aliased square dims `obs_dim == pred_dim` on `!transposed` ReduceOp::Sum(X * beta, P) -> REJECTED!
    let (pre_alias, post_alias, cert_alias) =
        build_fixture(Size::Static(4), Size::Static(4), true, true);
    assert!(
        matches!(
            verify_certificate(&pre_alias, &post_alias, &cert_alias),
            Err(CertError::InvalidThinQr(_))
        ),
        "verify_thin_qr MUST reject obs_dim == pred_dim on ReduceOp::Sum(X * beta, P)"
    );

    // 2. Static N < 2 (`N = 1, P = 1`) -> REJECTED!
    let (pre_n1, post_n1, cert_n1) = build_fixture(Size::Static(1), Size::Static(1), false, false);
    assert!(
        matches!(
            verify_certificate(&pre_n1, &post_n1, &cert_n1),
            Err(CertError::InvalidThinQr(_))
        ),
        "verify_thin_qr MUST reject static N < 2"
    );

    // 3. Static P < 1 (`N = 4, P = 0`) -> REJECTED!
    let (pre_zero_p, post_zero_p, cert_zero_p) =
        build_fixture(Size::Static(4), Size::Static(0), false, false);
    assert!(
        matches!(
            verify_certificate(&pre_zero_p, &post_zero_p, &cert_zero_p),
            Err(CertError::InvalidThinQr(_))
        ),
        "verify_thin_qr MUST reject static P < 1"
    );

    // 4. Static P > N (`N = 3, P = 4`) -> REJECTED!
    let (pre_p_gt_n, post_p_gt_n, cert_p_gt_n) =
        build_fixture(Size::Static(3), Size::Static(4), false, false);
    assert!(
        matches!(
            verify_certificate(&pre_p_gt_n, &post_p_gt_n, &cert_p_gt_n),
            Err(CertError::InvalidThinQr(_))
        ),
        "verify_thin_qr MUST reject static P > N"
    );
}
