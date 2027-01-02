//! Dynamic Gaussian block and HMM marginalization tamper/mutant tests.

use super::super::expr_walk::collect_expr_vars;
use super::super::{CertError, verify_certificate};
use crate::cert::{
    CertWitness, HmmEmissionArg, HmmMarginalWitness, KERNEL_DYNAMIC_BLOCK_MARGINAL,
    KERNEL_DYNAMIC_BLOCK_RECONSTRUCT, RULE_DYNAMIC_BLOCK_MARGINAL, RULE_HMM_MARGINAL,
    RewriteCertificate, THEOREM_DYNAMIC_BLOCK_MARGINAL, THEOREM_HMM_MARGINAL,
};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DimKind, DistFamily, DistModifier, Dtype, ExprId, ExprKind,
    Factor, FactorKind, FactorRole, Literal, MapOp, PotentialRole, Stage, Support, VarId, VarKind,
};

#[test]
#[allow(clippy::too_many_lines)]
fn dynamic_block_markov_and_mi_mask_accepts_valid_and_rejects_mutants() {
    use crate::cert::{
        DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior, DynamicBlockObsWitness,
        DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
    };
    use numenomics_model::{
        Dim, DimKind, Factor, FactorId, FactorKind, FactorRole, KernelId, Literal, MapOp, Model,
        PotentialRole, Size, SourceSpan, Stage, Support, Ty, VarDecl, VarId, VarKind,
    };

    let sp = SourceSpan::default();
    let mut model = Model::new("dynamic_block_markov_mi_cert_test", None, sp);
    let t_dim = DimId(0);
    let sigma_innov = VarId(0);
    let sigma_obs = VarId(1);
    let x_var = VarId(2);
    let y_var = VarId(3);
    let miss_var = VarId(4);

    let zero_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let zero_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: Vec::new(),
        },
        sp,
    );
    let one_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(1)),
            dims: Vec::new(),
        },
        sp,
    );
    let t_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(t_dim),
            dims: Vec::new(),
        },
        sp,
    );
    let t_eq_0 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Eq,
            args: vec![t_idx, zero_i],
        },
        sp,
    );
    let t_minus_1 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Sub,
            args: vec![t_idx, one_i],
        },
        sp,
    );
    let x_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: Vec::new(),
        },
        sp,
    );
    let x_t = model.exprs.push(
        ExprKind::Gather {
            source: x_ref,
            dim: t_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );
    let x_prev = model.exprs.push(
        ExprKind::Gather {
            source: x_ref,
            dim: t_dim,
            axis: 0,
            index: t_minus_1,
        },
        sp,
    );
    let prior_mean = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![t_eq_0, zero_r, x_prev],
        },
        sp,
    );
    let sd_innov_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_innov),
            dims: Vec::new(),
        },
        sp,
    );
    let sd_obs_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_obs),
            dims: Vec::new(),
        },
        sp,
    );
    let y_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: Vec::new(),
        },
        sp,
    );
    let y_t = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: t_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );
    let miss_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(miss_var),
            dims: Vec::new(),
        },
        sp,
    );
    let miss_t = model.exprs.push(
        ExprKind::Gather {
            source: miss_ref,
            dim: t_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );

    let pos_ty = Ty {
        dtype: Dtype::Real,
        dims: Vec::new(),
        support: Support::Lower(zero_r),
        stage: Stage::Param,
    };
    model.dims.push(Dim {
        id: t_dim,
        name: "T".into(),
        kind: DimKind::Seq,
        size: Size::Static(16),
        span: sp,
    });
    model.vars.extend([
        VarDecl {
            id: sigma_innov,
            name: "sigma_innov".into(),
            kind: VarKind::Param,
            ty: pos_ty.clone(),
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: sigma_obs,
            name: "sigma_obs".into(),
            kind: VarKind::Param,
            ty: pos_ty,
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: x_var,
            name: "x".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![t_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: y_var,
            name: "y".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![t_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: miss_var,
            name: "is_missing".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Bool,
                dims: vec![t_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        },
    ]);
    model.factors.extend([
        Factor {
            id: FactorId(0),
            plates: vec![t_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: x_t,
                args: vec![prior_mean, sd_innov_ref],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![t_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_t,
                args: vec![x_t, sd_obs_ref],
                role: FactorRole::Observed,
            },
            modifier: Some(DistModifier::Mi { is_missing: miss_t }),
            span: sp,
        },
    ]);
    let pre = model.to_constrained_density();

    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != x_var);
    post.factors.clear();
    let y_call_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: Vec::new(),
        },
        sp,
    );
    let call_args = vec![zero_r, sd_innov_ref, miss_t, sd_obs_ref, y_call_ref];
    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
            args: call_args.clone(),
        },
        sp,
    );
    let recon_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
            args: call_args,
        },
        sp,
    );
    post.factors.push(Factor {
        id: FactorId(2),
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope: vec![sigma_innov, sigma_obs, miss_var],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let valid_w = DynamicBlockWitness {
        eliminated_vars: vec![DynamicBlockVarWitness {
            var_id: x_var,
            plate_dim: Some(t_dim),
            prior_factor_id: FactorId(0),
            prior_mean,
            prior_sd: sd_innov_ref,
            is_non_centered: false,
            markov_prior: Some(DynamicBlockMarkovPrior {
                init_mean: zero_r,
                step_drift: None,
                step_coef: None,
                negate_coef: false,
                init_sd: None,
                init_factor_id: None,
                flat_prior_factor_id: None,
            }),
        }],
        obs_factors: vec![DynamicBlockObsWitness {
            factor_id: FactorId(1),
            obs_dim: Some(t_dim),
            obs_var: y_var,
            obs_sd: sd_obs_ref,
            offset: None,
            terms: vec![DynamicBlockLinearTermWitness {
                var_idx: 0,
                access: DynamicBlockTermAccess::DirectPlate,
                scale: None,
                negate: false,
            }],
            missing_mask: Some(miss_t),
        }],
        pruned_det_vars: Vec::new(),
        marginal_factor_id: FactorId(2),
        reconstruct_expr: recon_expr,
    };

    let seal = |pr: &Density<Constrained>, po: &Density<Constrained>, w: DynamicBlockWitness| {
        RewriteCertificate::seal(
            RULE_DYNAMIC_BLOCK_MARGINAL,
            THEOREM_DYNAMIC_BLOCK_MARGINAL,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::DynamicBlock(w),
        )
    };

    // 1. Valid Markov + `| mi(...)` certificate passes!
    verify_certificate(&pre, &post, &seal(&pre, &post, valid_w.clone()))
        .expect("valid Markov + mi(mask) dynamic block cert must verify");

    // 2. Mutant: non-Seq dim (`DimKind::Set`) -> InvalidPriorFactor!
    {
        let mut m_pre = pre.clone();
        let mut m_post = post.clone();
        m_pre.dims[0].kind = DimKind::Set;
        m_post.dims[0].kind = DimKind::Set;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, valid_w.clone())),
            Err(CertError::InvalidPriorFactor(_))
        ));
    }

    // 3. Mutant: flipped `negate_coef` -> InvalidPriorFactor!
    {
        let mut mw = valid_w.clone();
        mw.eliminated_vars[0]
            .markov_prior
            .as_mut()
            .unwrap()
            .negate_coef = true;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidPriorFactor(_))
        ));
    }

    // 4. Mutant: dropped `missing_mask` in witness while pre has `| mi(...)` -> InvalidObsFactor!
    {
        let mut mw = valid_w.clone();
        mw.obs_factors[0].missing_mask = None;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidObsFactor(_))
        ));
    }

    // 5. Mutant: `is_non_centered = true` with `markov_prior` -> InvalidPriorFactor!
    {
        let mut mw = valid_w.clone();
        mw.eliminated_vars[0].is_non_centered = true;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidPriorFactor(_))
        ));
    }

    // 6. Mutant (P1 #2): forged `pruned_det_vars` drops a deterministic mask alias from
    //    `post.deterministic_vars` and `scope` while leaving its `Ref` in both kernel calls
    //    -> LeakedVariableReference(alias_id)!
    {
        let mut m_pre = pre.clone();
        let alias_id = VarId(99);
        m_pre.deterministic_vars.push(VarDecl {
            id: alias_id,
            name: "mask_alias".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Bool,
                dims: Vec::new(),
                support: Support::Real,
                stage: Stage::Data,
            },
            init: Some(miss_t),
            internal: false,
            span: sp,
        });
        let alias_ref = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(alias_id),
                dims: Vec::new(),
            },
            sp,
        );
        m_pre.factors[1].modifier = Some(DistModifier::Mi {
            is_missing: alias_ref,
        });

        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != x_var);
        m_post.deterministic_vars.retain(|v| v.id != alias_id);
        m_post.factors.clear();
        let y_call_ref2 = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: Vec::new(),
            },
            sp,
        );
        let forged_args = vec![zero_r, sd_innov_ref, alias_ref, sd_obs_ref, y_call_ref2];
        let forged_marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
                args: forged_args.clone(),
            },
            sp,
        );
        let forged_recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
                args: forged_args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: FactorId(2),
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: forged_marg,
                scope: vec![sigma_innov, sigma_obs, miss_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = valid_w.clone();
        mw.pruned_det_vars = vec![alias_id];
        mw.obs_factors[0].missing_mask = Some(alias_ref);
        mw.reconstruct_expr = forged_recon;
        assert_eq!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::LeakedVariableReference(alias_id))
        );
    }

    // 7. Mutant (P2 #5): non-scalar unindexed vector `miss_ref` (`Bool[T]`) as `missing_mask`
    //    -> InvalidObsFactor!
    {
        let mut m_pre = pre.clone();
        m_pre.factors[1].modifier = Some(DistModifier::Mi {
            is_missing: miss_ref,
        });
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != x_var);
        m_post.factors.clear();
        let y_call_ref2 = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args2 = vec![zero_r, sd_innov_ref, miss_ref, sd_obs_ref, y_call_ref2];
        let marg2 = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_MARGINAL),
                args: args2.clone(),
            },
            sp,
        );
        let recon2 = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DYNAMIC_BLOCK_RECONSTRUCT),
                args: args2,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: FactorId(2),
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg2,
                scope: vec![sigma_innov, sigma_obs, miss_var],
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = valid_w.clone();
        mw.obs_factors[0].missing_mask = Some(miss_ref);
        mw.reconstruct_expr = recon2;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::InvalidObsFactor(_))
        ));
    }

    // 8. Mutant (P2 #5): `Stage::Param` variable in `data_vars` referenced by `missing_mask`
    //    -> InvalidObsFactor!
    {
        let mut m_pre = pre.clone();
        let mut m_post = post.clone();
        m_pre.data_vars[1].ty.stage = Stage::Param;
        m_post.data_vars[1].ty.stage = Stage::Param;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, valid_w)),
            Err(CertError::InvalidObsFactor(_))
        ));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn verify_hmm_marginal_non_normal_and_missing_mask_mutants() {
    use numenomics_model::{Dim, FactorId, KernelId, Model, Size, SourceSpan, Ty, VarDecl};
    let sp = SourceSpan::SYNTHETIC;
    let time_dim = DimId(0);
    let state_dim = DimId(1);
    let vocab_dim = DimId(2);
    let z_var = VarId(0);
    let pi_var = VarId(1);
    let trans_var = VarId(2);
    let rate_var = VarId(3);
    let y_var = VarId(4);
    let miss_var = VarId(5);
    let emit_cat_var = VarId(6);
    let y_cat_var = VarId(7);

    let mut exprs = Model::new("scratch", None, sp).exprs;
    let zero_r = exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let zero_i = exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: Vec::new(),
        },
        sp,
    );
    let one_i = exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(1)),
            dims: Vec::new(),
        },
        sp,
    );
    let t_idx = exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(time_dim),
            dims: Vec::new(),
        },
        sp,
    );
    let t_eq_0 = exprs.push(
        ExprKind::Map {
            op: MapOp::Eq,
            args: vec![t_idx, zero_i],
        },
        sp,
    );
    let t_sub_1 = exprs.push(
        ExprKind::Map {
            op: MapOp::Sub,
            args: vec![t_idx, one_i],
        },
        sp,
    );
    let z_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z_var),
            dims: Vec::new(),
        },
        sp,
    );
    let z_t = exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: time_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );
    let z_prev = exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: time_dim,
            axis: 0,
            index: t_sub_1,
        },
        sp,
    );
    let pi_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(pi_var),
            dims: Vec::new(),
        },
        sp,
    );
    let trans_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(trans_var),
            dims: Vec::new(),
        },
        sp,
    );
    let trans_prev = exprs.push(
        ExprKind::Gather {
            source: trans_ref,
            dim: state_dim,
            axis: 0,
            index: z_prev,
        },
        sp,
    );
    let trans_sel = exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![t_eq_0, pi_ref, trans_prev],
        },
        sp,
    );
    let rate_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(rate_var),
            dims: Vec::new(),
        },
        sp,
    );
    let rate_z = exprs.push(
        ExprKind::Gather {
            source: rate_ref,
            dim: state_dim,
            axis: 0,
            index: z_t,
        },
        sp,
    );
    let y_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: Vec::new(),
        },
        sp,
    );
    let y_t = exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: time_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );
    let miss_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(miss_var),
            dims: Vec::new(),
        },
        sp,
    );
    let miss_t = exprs.push(
        ExprKind::Gather {
            source: miss_ref,
            dim: time_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );
    let emit_cat_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(emit_cat_var),
            dims: Vec::new(),
        },
        sp,
    );
    let emit_cat_z = exprs.push(
        ExprKind::Gather {
            source: emit_cat_ref,
            dim: state_dim,
            axis: 0,
            index: z_t,
        },
        sp,
    );
    let y_cat_ref = exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_cat_var),
            dims: Vec::new(),
        },
        sp,
    );
    let y_cat_t = exprs.push(
        ExprKind::Gather {
            source: y_cat_ref,
            dim: time_dim,
            axis: 0,
            index: t_idx,
        },
        sp,
    );

    let dims = vec![
        Dim {
            id: time_dim,
            name: "Time".into(),
            kind: DimKind::Seq,
            size: Size::Dynamic("Time".into()),
            span: sp,
        },
        Dim {
            id: state_dim,
            name: "State".into(),
            kind: DimKind::Set,
            size: Size::Dynamic("State".into()),
            span: sp,
        },
        Dim {
            id: vocab_dim,
            name: "Vocab".into(),
            kind: DimKind::Set,
            size: Size::Dynamic("Vocab".into()),
            span: sp,
        },
    ];

    let state_vars = [
        VarDecl {
            id: z_var,
            name: "z".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Int,
                dims: vec![time_dim],
                support: Support::Finite(state_dim),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: pi_var,
            name: "pi".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim],
                support: Support::Simplex(state_dim),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: trans_var,
            name: "trans".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim, state_dim],
                support: Support::Simplex(state_dim),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: rate_var,
            name: "rate".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim],
                support: Support::Lower(zero_r),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
    ];

    let data_vars = vec![
        VarDecl {
            id: y_var,
            name: "y".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![time_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: miss_var,
            name: "is_missing".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Bool,
                dims: vec![time_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        },
    ];

    let mut m_poisson = Model::new("hmm_poisson_mi", None, sp);
    m_poisson.dims = dims.clone();
    m_poisson.vars = state_vars.iter().cloned().chain(data_vars).collect();
    m_poisson.exprs = exprs.clone();
    m_poisson.factors = vec![
        Factor {
            id: FactorId(0),
            plates: vec![time_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Categorical,
                value: z_t,
                args: vec![trans_sel],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![time_dim],
            kind: FactorKind::Dist {
                family: DistFamily::Poisson,
                value: y_t,
                args: vec![rate_z],
                role: FactorRole::Observed,
            },
            modifier: Some(DistModifier::Mi { is_missing: miss_t }),
            span: sp,
        },
    ];
    let pre_poisson = m_poisson.to_constrained_density();

    let build_post = |pre: &Density<Constrained>,
                      arg_vars: &[VarId],
                      mask: Option<ExprId>|
     -> Density<Constrained> {
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != z_var);
        post.factors
            .retain(|f| f.id != FactorId(0) && f.id != FactorId(1));
        let mut call_args: Vec<ExprId> = arg_vars
            .iter()
            .map(|&vid| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        dims: Vec::new(),
                    },
                    sp,
                )
            })
            .collect();
        let mut scope = arg_vars.to_vec();
        if let Some(m) = mask {
            call_args.push(m);
            collect_expr_vars(pre, m, &mut scope);
        }
        scope.sort_unstable();
        scope.dedup();
        let marg = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(RULE_HMM_MARGINAL),
                args: call_args,
            },
            sp,
        );
        post.factors.push(Factor {
            id: FactorId(2),
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        post
    };

    let seal = |pre: &Density<Constrained>, post: &Density<Constrained>, w: HmmMarginalWitness| {
        RewriteCertificate::seal(
            RULE_HMM_MARGINAL,
            THEOREM_HMM_MARGINAL,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::HmmMarginal(w),
        )
    };

    let post_poisson = build_post(
        &pre_poisson,
        &[pi_var, trans_var, rate_var, y_var],
        Some(miss_t),
    );
    let valid_poisson_w = HmmMarginalWitness {
        discrete_var: z_var,
        time_dim,
        state_dim,
        transition_factor: FactorId(0),
        emission_factor: FactorId(1),
        emission_family: DistFamily::Poisson,
        init_probs_var: pi_var,
        trans_var,
        emission_args: vec![HmmEmissionArg::PerState { var: rate_var }],
        obs_var: y_var,
        missing_mask: Some(miss_t),
        marginal_factor: FactorId(2),
    };
    assert_eq!(
        verify_certificate(
            &pre_poisson,
            &post_poisson,
            &seal(&pre_poisson, &post_poisson, valid_poisson_w.clone())
        ),
        Ok(()),
        "valid masked Poisson HMM certificate must pass"
    );

    // Mutant 1: dropped `missing_mask` when pre has `| mi(miss_t)` -> InvalidHmmMarginal!
    {
        let mut mw = valid_poisson_w.clone();
        mw.missing_mask = None;
        assert!(matches!(
            verify_certificate(
                &pre_poisson,
                &post_poisson,
                &seal(&pre_poisson, &post_poisson, mw)
            ),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }

    // Mutant 2: non-scalar vector `miss_ref` (`Bool[Time]`) as `missing_mask` -> InvalidHmmMarginal!
    {
        let mut m_pre = pre_poisson.clone();
        m_pre.factors[1].modifier = Some(DistModifier::Mi {
            is_missing: miss_ref,
        });
        let m_post = build_post(
            &m_pre,
            &[pi_var, trans_var, rate_var, y_var],
            Some(miss_ref),
        );
        let mut mw = valid_poisson_w.clone();
        mw.missing_mask = Some(miss_ref);
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }

    // Mutant 3: `Stage::Param` variable in `data_vars` referenced by `missing_mask` -> InvalidHmmMarginal!
    {
        let mut m_pre = pre_poisson.clone();
        m_pre.data_vars[1].ty.stage = Stage::Param;
        let mut m_post = post_poisson.clone();
        m_post.data_vars[1].ty.stage = Stage::Param;
        assert!(matches!(
            verify_certificate(
                &m_pre,
                &m_post,
                &seal(&m_pre, &m_post, valid_poisson_w.clone())
            ),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }

    // Mutant 4: `missing_mask` referencing eliminated `discrete_var` (`z[t]`) -> LeakedVariableReference!
    {
        let mut m_pre = pre_poisson.clone();
        m_pre.factors[1].modifier = Some(DistModifier::Mi { is_missing: z_t });
        let m_post = build_post(&m_pre, &[pi_var, trans_var, rate_var, y_var], Some(z_t));
        let mut mw = valid_poisson_w.clone();
        mw.missing_mask = Some(z_t);
        assert_eq!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::LeakedVariableReference(z_var))
        );
    }

    // Mutant 5: unconstrained (non-positive) `rate` on `Poisson` -> UnprovedPositiveDefiniteness!
    {
        let mut m_pre = pre_poisson.clone();
        m_pre.state_vars[3].ty.support = Support::Real;
        let mut m_post = post_poisson.clone();
        m_post.state_vars[2].ty.support = Support::Real;
        assert!(matches!(
            verify_certificate(
                &m_pre,
                &m_post,
                &seal(&m_pre, &m_post, valid_poisson_w.clone())
            ),
            Err(CertError::UnprovedPositiveDefiniteness(_))
        ));
    }

    // Mutant 6: forged `emission_family` (`PoissonLog` when pre is `Poisson`) -> InvalidHmmMarginal!
    {
        let mut mw = valid_poisson_w.clone();
        mw.emission_family = DistFamily::PoissonLog;
        assert!(matches!(
            verify_certificate(
                &pre_poisson,
                &post_poisson,
                &seal(&pre_poisson, &post_poisson, mw)
            ),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }

    // Mutant 7: `discrete_var` leaked into `deterministic_vars` -> LeakedVariableReference!
    {
        let mut m_pre = pre_poisson.clone();
        m_pre.deterministic_vars.push(VarDecl {
            id: VarId(88),
            name: "z_copy".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Int,
                dims: vec![time_dim],
                support: Support::Finite(state_dim),
                stage: Stage::Param,
            },
            init: Some(z_ref),
            internal: false,
            span: sp,
        });
        let mut m_post = post_poisson.clone();
        m_post.deterministic_vars = m_pre.deterministic_vars.clone();
        assert_eq!(
            verify_certificate(
                &m_pre,
                &m_post,
                &seal(&m_pre, &m_post, valid_poisson_w.clone())
            ),
            Err(CertError::LeakedVariableReference(z_var))
        );
    }

    // Mutant 8: valid `Categorical` HMM with `PerStateVec` passes; mismatched `obs_var` dtype
    // (`Real` instead of `Int`) or non-`Simplex` latent probs is rejected!
    {
        let mut cat_state = state_vars[..3].to_vec();
        cat_state.push(VarDecl {
            id: emit_cat_var,
            name: "emit".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![state_dim, vocab_dim],
                support: Support::Simplex(vocab_dim),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        });
        let cat_data = vec![VarDecl {
            id: y_cat_var,
            name: "y_cat".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Int,
                dims: vec![time_dim],
                support: Support::Finite(vocab_dim),
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        }];
        let mut m_cat = Model::new("hmm_cat", None, sp);
        m_cat.dims = dims;
        m_cat.vars = cat_state.into_iter().chain(cat_data).collect();
        m_cat.exprs = exprs;
        m_cat.factors = vec![
            Factor {
                id: FactorId(0),
                plates: vec![time_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Categorical,
                    value: z_t,
                    args: vec![trans_sel],
                    role: FactorRole::Latent,
                },
                modifier: None,
                span: sp,
            },
            Factor {
                id: FactorId(1),
                plates: vec![time_dim],
                kind: FactorKind::Dist {
                    family: DistFamily::Categorical,
                    value: y_cat_t,
                    args: vec![emit_cat_z],
                    role: FactorRole::Observed,
                },
                modifier: None,
                span: sp,
            },
        ];
        let pre_cat = m_cat.to_constrained_density();
        let post_cat = build_post(
            &pre_cat,
            &[pi_var, trans_var, emit_cat_var, y_cat_var],
            None,
        );
        let valid_cat_w = HmmMarginalWitness {
            discrete_var: z_var,
            time_dim,
            state_dim,
            transition_factor: FactorId(0),
            emission_factor: FactorId(1),
            emission_family: DistFamily::Categorical,
            init_probs_var: pi_var,
            trans_var,
            emission_args: vec![HmmEmissionArg::PerStateVec {
                var: emit_cat_var,
                event_dim: vocab_dim,
            }],
            obs_var: y_cat_var,
            missing_mask: None,
            marginal_factor: FactorId(2),
        };
        assert_eq!(
            verify_certificate(
                &pre_cat,
                &post_cat,
                &seal(&pre_cat, &post_cat, valid_cat_w.clone())
            ),
            Ok(()),
            "valid Categorical HMM certificate must pass"
        );

        // Mutant 8a: Categorical obs_var with Real dtype -> InvalidHmmMarginal!
        let mut bad_obs_pre = pre_cat.clone();
        bad_obs_pre.data_vars[0].ty.dtype = Dtype::Real;
        let mut bad_obs_post = post_cat.clone();
        bad_obs_post.data_vars[0].ty.dtype = Dtype::Real;
        assert!(matches!(
            verify_certificate(
                &bad_obs_pre,
                &bad_obs_post,
                &seal(&bad_obs_pre, &bad_obs_post, valid_cat_w.clone())
            ),
            Err(CertError::InvalidHmmMarginal(_))
        ));

        // Mutant 8b: Categorical latent probs with Support::Real instead of Simplex -> InvalidHmmMarginal!
        let mut bad_simplex_pre = pre_cat;
        bad_simplex_pre.state_vars[3].ty.support = Support::Real;
        let mut bad_simplex_post = post_cat;
        bad_simplex_post.state_vars[2].ty.support = Support::Real;
        assert!(matches!(
            verify_certificate(
                &bad_simplex_pre,
                &bad_simplex_post,
                &seal(&bad_simplex_pre, &bad_simplex_post, valid_cat_w)
            ),
            Err(CertError::InvalidHmmMarginal(_))
        ));
    }
}
