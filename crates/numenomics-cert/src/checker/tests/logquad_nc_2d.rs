//! Red-team TCB certificate verifier tests for:
//! 1. `CertWitness::LogQuadNonCentered2dBlockDiag` (2D `z_1[M_1, N_1]` uncorrelated & correlated
//!    varying-effects Schur collapse for `b15.10`, `b14.1`, `b14.12`).
//! 2. `CertWitness::LogQuadMultiObsBlockDiag` with `prior_missing_mask` (`b15.1` measurement
//!    error `Yl[i] ~ normal(...) | mi(prior_only != 0)`).

#![allow(clippy::similar_names, clippy::too_many_lines)]

use super::super::{CertError, verify_certificate};
use crate::cert::{
    CertWitness, KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR, KERNEL_LOGQUAD_MULTI_OBS_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_MARGINAL, KERNEL_LOGQUAD_NC_2D_COND_LINEAR,
    KERNEL_LOGQUAD_NC_2D_COND_PREC, KERNEL_LOGQUAD_NC_2D_MARGINAL, LogQuadMultiObsBlockDiagWitness,
    LogQuadNonCentered2dBlockDiagWitness, MultiObsFactorWitness, NonCentered2dCoupling,
    NonCentered2dTermWitness, ObsIndexSpec, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    RULE_LOGQUAD_NC_2D_BLOCK_DIAG, RewriteCertificate, THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
};
use numenomics_model::{
    Atom, Constrained, Density, DimKind, DistFamily, DistModifier, Dtype, ExprId, ExprKind, Factor,
    FactorId, FactorKind, FactorRole, KernelId, LinOp, Literal, MapOp, Model, PotentialRole, Size,
    SourceSpan, Stage, Support, Ty, VarId, VarKind,
};

#[test]
fn red_team_logquad_nc_2d_block_diag_mutants_always_rejected() {
    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("nc_2d_redteam", None, sp);
    let n_dim = model.add_dim("N", Size::Static(6), DimKind::Set, sp);
    let g_dim = model.add_dim("N_1", Size::Static(3), DimKind::Set, sp);
    let m_dim = model.add_dim("M_1", Size::Static(2), DimKind::Seq, sp);
    let zero_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );

    let y_var = model.add_var(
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
    let j1_var = model.add_var(
        "J_1",
        VarKind::Data,
        Ty {
            dtype: Dtype::Index(g_dim),
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let z11_var = model.add_var(
        "Z_1_1",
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
    let z12_var = model.add_var(
        "Z_1_2",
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
    let prior_only_var = model.add_var(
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

    let intercept_var = model.add_var(
        "Intercept",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        sp,
    );
    let sigma_var = model.add_var(
        "sigma",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let sd_var = model.add_var(
        "sd_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m_dim],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let chol_var = model.add_var(
        "L_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m_dim, m_dim],
            support: Support::CholCorr(m_dim),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let z_var = model.add_var(
        "z_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m_dim, g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );

    // Build `r_1 = transpose((diag(sd_1) @ L_1) @ z_1)`, `r_1_1 = transpose(r_1)[0]`,
    // `r_1_2 = transpose(r_1)[1]`.
    let sd_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sd_var),
            dims: vec![],
        },
        sp,
    );
    let chol_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(chol_var),
            dims: vec![],
        },
        sp,
    );
    let z_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z_var),
            dims: vec![],
        },
        sp,
    );
    let diag_sd = model.exprs.push(
        ExprKind::LinOp(LinOp::Diag {
            dim: m_dim,
            diag: sd_ref,
        }),
        sp,
    );
    let dl = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(diag_sd, vec![0, 1]), (chol_ref, vec![1, 2])],
            output: vec![0, 2],
        },
        sp,
    );
    let dlz = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(dl, vec![0, 1]), (z_ref, vec![1, 2])],
            output: vec![0, 2],
        },
        sp,
    );
    let r1_init = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(dlz, vec![0, 1])],
            output: vec![1, 0],
        },
        sp,
    );
    let r1_var = model.add_var(
        "r_1",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim, m_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        Some(r1_init),
        sp,
    );
    let r1_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(r1_var),
            dims: vec![],
        },
        sp,
    );
    let r1_t = model.exprs.push(
        ExprKind::Contract {
            inputs: vec![(r1_ref, vec![0, 1])],
            output: vec![1, 0],
        },
        sp,
    );
    let zero_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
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
    let r11_init = model.exprs.push(
        ExprKind::Gather {
            source: r1_t,
            dim: m_dim,
            axis: 0,
            index: zero_i,
        },
        sp,
    );
    let r12_init = model.exprs.push(
        ExprKind::Gather {
            source: r1_t,
            dim: m_dim,
            axis: 0,
            index: one_i,
        },
        sp,
    );
    let r11_var = model.add_var(
        "r_1_1",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        Some(r11_init),
        sp,
    );
    let r12_var = model.add_var(
        "r_1_2",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        Some(r12_init),
        sp,
    );

    // Prior: plate m in M_1 { plate g in N_1 { z_1[m, g] ~ normal(0, 1) } }
    let m_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(m_dim),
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
    let z_m = model.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: m_dim,
            axis: 0,
            index: m_idx,
        },
        sp,
    );
    let z_mg = model.exprs.push(
        ExprKind::Gather {
            source: z_m,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let prior_fid = model.add_factor(
        vec![m_dim, g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: z_mg,
            args: vec![zero_r, one_r],
            role: FactorRole::Latent,
        },
        sp,
    );

    // Obs: plate i in N { observe Y[i] ~ normal(Intercept + r_1_1[J_1[i]] * Z_1_1[i] + r_1_2[J_1[i]] * Z_1_2[i], sigma) | mi(prior_only != 0) }
    let n_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n_dim),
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
    let y_i = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let j1_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(j1_var),
            dims: vec![],
        },
        sp,
    );
    let j1_i = model.exprs.push(
        ExprKind::Gather {
            source: j1_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let r11_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(r11_var),
            dims: vec![],
        },
        sp,
    );
    let r12_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(r12_var),
            dims: vec![],
        },
        sp,
    );
    let r11_j = model.exprs.push(
        ExprKind::Gather {
            source: r11_ref,
            dim: g_dim,
            axis: 0,
            index: j1_i,
        },
        sp,
    );
    let r12_j = model.exprs.push(
        ExprKind::Gather {
            source: r12_ref,
            dim: g_dim,
            axis: 0,
            index: j1_i,
        },
        sp,
    );
    let z11_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z11_var),
            dims: vec![],
        },
        sp,
    );
    let z12_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z12_var),
            dims: vec![],
        },
        sp,
    );
    let z11_i = model.exprs.push(
        ExprKind::Gather {
            source: z11_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let z12_i = model.exprs.push(
        ExprKind::Gather {
            source: z12_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let term1 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![r11_j, z11_i],
        },
        sp,
    );
    let term2 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![r12_j, z12_i],
        },
        sp,
    );
    let int_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(intercept_var),
            dims: vec![],
        },
        sp,
    );
    let sig_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_var),
            dims: vec![],
        },
        sp,
    );
    let mu1 = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![int_ref, term1],
        },
        sp,
    );
    let mu_full = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![mu1, term2],
        },
        sp,
    );
    let po_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(prior_only_var),
            dims: vec![],
        },
        sp,
    );
    let mask_expr = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Ne,
            args: vec![po_ref, zero_i],
        },
        sp,
    );
    let obs_fid = model.add_factor_with_modifier(
        vec![n_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_i,
            args: vec![mu_full, sig_ref],
            role: FactorRole::Observed,
        },
        Some(DistModifier::Mi {
            is_missing: mask_expr,
        }),
        sp,
    );

    let pre = model.to_constrained_density();

    let build_post_and_witness =
        |pre_d: &Density<Constrained>,
         coupling: NonCentered2dCoupling,
         terms: Vec<NonCentered2dTermWitness>,
         base_offset: Option<ExprId>,
         obs_sd: ExprId,
         missing_mask: Option<ExprId>,
         pruned_det_vars: Vec<VarId>|
         -> (Density<Constrained>, LogQuadNonCentered2dBlockDiagWitness) {
            let mut post = pre_d.clone();
            post.state_vars.retain(|v| v.id != z_var);
            post.deterministic_vars
                .retain(|v| !pruned_det_vars.contains(&v.id));
            post.factors
                .retain(|f| f.id != prior_fid && f.id != obs_fid);

            let y_arg = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(y_var),
                    dims: vec![],
                },
                sp,
            );
            let base_arg = base_offset.unwrap_or_else(|| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Real(0.0)),
                        dims: vec![],
                    },
                    sp,
                )
            });
            let mask_arg = missing_mask.unwrap_or_else(|| {
                post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Bool(false)),
                        dims: vec![],
                    },
                    sp,
                )
            });

            let mut marg_args = vec![y_arg, base_arg, obs_sd, mask_arg];
            let mut prec_args = vec![obs_sd, mask_arg];
            if let NonCentered2dCoupling::Correlated {
                sd_var: sv,
                chol_var: cv,
            } = coupling
            {
                if let Some(s) = sv {
                    let r = post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(s),
                            dims: vec![],
                        },
                        sp,
                    );
                    marg_args.push(r);
                    prec_args.push(r);
                }
                if let Some(c) = cv {
                    let r = post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(c),
                            dims: vec![],
                        },
                        sp,
                    );
                    marg_args.push(r);
                    prec_args.push(r);
                }
            }
            for t in &terms {
                let row_e = post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Int(i64::try_from(t.row_idx).expect("row_idx"))),
                        dims: vec![],
                    },
                    sp,
                );
                let sd_e = t.sd_expr.unwrap_or_else(|| {
                    post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Const(Literal::Real(1.0)),
                            dims: vec![],
                        },
                        sp,
                    )
                });
                let cov_e = match t.covariate_var {
                    Some(cv) => post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Ref(cv),
                            dims: vec![],
                        },
                        sp,
                    ),
                    None => post.exprs.push(
                        ExprKind::Atom {
                            atom: Atom::Const(Literal::Real(1.0)),
                            dims: vec![],
                        },
                        sp,
                    ),
                };
                let neg_e = post.exprs.push(
                    ExprKind::Atom {
                        atom: Atom::Const(Literal::Bool(t.negate)),
                        dims: vec![],
                    },
                    sp,
                );
                marg_args.extend([row_e, sd_e, cov_e, neg_e]);
                prec_args.extend([row_e, sd_e, cov_e]);
            }
            let j_arg = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(j1_var),
                    dims: vec![],
                },
                sp,
            );
            marg_args.push(j_arg);
            prec_args.push(j_arg);

            let marg_expr = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_NC_2D_MARGINAL.into()),
                    args: marg_args.clone(),
                },
                sp,
            );
            let prec_expr = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_NC_2D_COND_PREC.into()),
                    args: prec_args,
                },
                sp,
            );
            let lin_expr = post.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_NC_2D_COND_LINEAR.into()),
                    args: marg_args,
                },
                sp,
            );
            let marg_fid = FactorId(10);
            let mut scope = vec![prior_only_var, intercept_var, sigma_var, sd_var, chol_var];
            scope.sort_unstable();
            scope.dedup();
            post.factors.push(Factor {
                id: marg_fid,
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: marg_expr,
                    scope,
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let w = LogQuadNonCentered2dBlockDiagWitness {
                eliminated_var: z_var,
                feature_dim: m_dim,
                group_dim: g_dim,
                prior_factor_id: prior_fid,
                obs_factor_id: obs_fid,
                obs_index: ObsIndexSpec::IndexedMap {
                    obs_dim: n_dim,
                    index_map_var: j1_var,
                },
                coupling,
                terms,
                base_offset,
                obs_var: y_var,
                obs_sd,
                missing_mask,
                pruned_det_vars,
                marginal_factor_id: marg_fid,
                reconstruct_precision: prec_expr,
                reconstruct_linear: lin_expr,
            };
            (post, w)
        };

    let seal = |pr: &Density<Constrained>,
                po: &Density<Constrained>,
                w: LogQuadNonCentered2dBlockDiagWitness| {
        RewriteCertificate::seal(
            RULE_LOGQUAD_NC_2D_BLOCK_DIAG,
            THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::LogQuadNonCentered2dBlockDiag(w),
        )
    };

    let valid_terms = vec![
        NonCentered2dTermWitness {
            row_idx: 0,
            sd_expr: None,
            covariate_var: Some(z11_var),
            negate: false,
        },
        NonCentered2dTermWitness {
            row_idx: 1,
            sd_expr: None,
            covariate_var: Some(z12_var),
            negate: false,
        },
    ];
    let valid_coupling = NonCentered2dCoupling::Correlated {
        sd_var: Some(sd_var),
        chol_var: Some(chol_var),
    };
    let valid_pruned = vec![r1_var, r11_var, r12_var];

    // 0. Valid correlated certificate passes!
    let (post, valid_w) = build_post_and_witness(
        &pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    verify_certificate(&pre, &post, &seal(&pre, &post, valid_w))
        .expect("valid correlated LogQuadNonCentered2dBlockDiag must pass");

    // 1. Mutant: parameter-dependent covariate (`Z_1_1` has `Stage::Param`) -> REJECTED!
    let mut param_cov_pre = pre.clone();
    param_cov_pre
        .data_vars
        .iter_mut()
        .find(|v| v.id == z11_var)
        .unwrap()
        .ty
        .stage = Stage::Param;
    let (pc_post, pc_w) = build_post_and_witness(
        &param_cov_pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        verify_certificate(
            &param_cov_pre,
            &pc_post,
            &seal(&param_cov_pre, &pc_post, pc_w)
        )
        .is_err(),
        "parameter-dependent covariate Z_1_1 must be rejected by TCB"
    );

    // 2. Mutant: leaked `pruned_det_vars` (leave `r_1_1` unpruned) -> REJECTED!
    let (leak_post, leak_w) = build_post_and_witness(
        &pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        vec![r1_var, r12_var],
    );
    assert!(
        verify_certificate(&pre, &leak_post, &seal(&pre, &leak_post, leak_w)).is_err(),
        "leaked pruned_det_vars must be rejected by TCB"
    );

    // 3. Mutant: non-positive `obs_sd` (`sigma` changed to `Support::Real`) -> REJECTED!
    let mut bad_sd_pre = pre.clone();
    bad_sd_pre
        .state_vars
        .iter_mut()
        .find(|v| v.id == sigma_var)
        .unwrap()
        .ty
        .support = Support::Real;
    let (bs_post, bs_w) = build_post_and_witness(
        &bad_sd_pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        matches!(
            verify_certificate(&bad_sd_pre, &bs_post, &seal(&bad_sd_pre, &bs_post, bs_w)),
            Err(CertError::UnprovedPositiveDefiniteness(_))
        ),
        "non-positive obs_sd must be rejected by TCB"
    );

    // 4. Mutant: tampered `base_offset` referencing `z_1` -> REJECTED!
    let (to_post, to_w) = build_post_and_witness(
        &pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(z_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        verify_certificate(&pre, &to_post, &seal(&pre, &to_post, to_w)).is_err(),
        "base_offset referencing eliminated z_1 must be rejected by TCB"
    );

    // 5. Mutant: non-Normal observation (`DistFamily::StudentT`) -> REJECTED!
    let mut non_norm_pre = pre.clone();
    let obs_f = non_norm_pre
        .factors
        .iter_mut()
        .find(|f| f.id == obs_fid)
        .unwrap();
    if let FactorKind::Dist { family, .. } = &mut obs_f.kind {
        *family = DistFamily::StudentT;
    }
    let (nn_post, nn_w) = build_post_and_witness(
        &non_norm_pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        verify_certificate(
            &non_norm_pre,
            &nn_post,
            &seal(&non_norm_pre, &nn_post, nn_w)
        )
        .is_err(),
        "non-Normal observation must be rejected by TCB"
    );

    // 6. Mutant: `Stage::Param` `missing_mask` (`prior_only` mutated to `Stage::Param`) -> REJECTED!
    let mut param_mask_pre = pre.clone();
    param_mask_pre
        .data_vars
        .iter_mut()
        .find(|v| v.id == prior_only_var)
        .unwrap()
        .ty
        .stage = Stage::Param;
    let (pm_post, pm_w) = build_post_and_witness(
        &param_mask_pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        verify_certificate(
            &param_mask_pre,
            &pm_post,
            &seal(&param_mask_pre, &pm_post, pm_w)
        )
        .is_err(),
        "Stage::Param missing_mask must be rejected by TCB"
    );

    // 7. Mutant: forged `L_1` with wrong shape (`[m_dim]` instead of `[m_dim, m_dim]`) -> REJECTED!
    let mut bad_chol_pre = pre.clone();
    bad_chol_pre
        .state_vars
        .iter_mut()
        .find(|v| v.id == chol_var)
        .unwrap()
        .ty
        .dims = vec![m_dim];
    let (bc_post, bc_w) = build_post_and_witness(
        &bad_chol_pre,
        valid_coupling.clone(),
        valid_terms.clone(),
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned.clone(),
    );
    assert!(
        verify_certificate(
            &bad_chol_pre,
            &bc_post,
            &seal(&bad_chol_pre, &bc_post, bc_w)
        )
        .is_err(),
        "wrong-shape L_1 must be rejected by TCB"
    );

    // 8. Mutant: duplicate `row_idx` (`[0, 0]`) -> REJECTED!
    let dup_terms = vec![
        NonCentered2dTermWitness {
            row_idx: 0,
            sd_expr: None,
            covariate_var: Some(z11_var),
            negate: false,
        },
        NonCentered2dTermWitness {
            row_idx: 0,
            sd_expr: None,
            covariate_var: Some(z12_var),
            negate: false,
        },
    ];
    let (dt_post, dt_w) = build_post_and_witness(
        &pre,
        valid_coupling,
        dup_terms,
        Some(int_ref),
        sig_ref,
        Some(mask_expr),
        valid_pruned,
    );
    assert!(
        verify_certificate(&pre, &dt_post, &seal(&pre, &dt_post, dt_w)).is_err(),
        "duplicate row_idx must be rejected by TCB"
    );
}

#[test]
fn red_team_logquad_nc_2d_uncorrelated_sd_det_plate_index_rejected() {
    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("nc_2d_uncorr_sd_plate", None, sp);
    let n_dim = model.add_dim("N", Size::Static(4), DimKind::Set, sp);
    let g_dim = model.add_dim("N_1", Size::Static(2), DimKind::Set, sp);
    let m_dim = model.add_dim("M_1", Size::Static(1), DimKind::Seq, sp);
    let zero_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );
    let one_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let zero_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: vec![],
        },
        sp,
    );
    let y_var = model.add_var(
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
    let j1_var = model.add_var(
        "J_1",
        VarKind::Data,
        Ty {
            dtype: Dtype::Index(g_dim),
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let sigma_var = model.add_var(
        "sigma",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let sd_vec_var = model.add_var(
        "sd_obs",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let z_var = model.add_var(
        "z_1",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![m_dim, g_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );

    // Deterministic variable hiding a free `PlateIndex(n_dim)` inside its initializer:
    // `bad_sd = sd_obs[PlateIndex(N)]`.
    let n_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n_dim),
            dims: vec![],
        },
        sp,
    );
    let sd_vec_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sd_vec_var),
            dims: vec![],
        },
        sp,
    );
    let sd_indexed = model.exprs.push(
        ExprKind::Gather {
            source: sd_vec_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let bad_sd_det = model.add_var(
        "bad_sd",
        VarKind::Deterministic,
        Ty::scalar_real(Stage::Param),
        Some(sd_indexed),
        sp,
    );
    let bad_sd_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(bad_sd_det),
            dims: vec![],
        },
        sp,
    );

    // Prior: plate m in M_1 { plate g in N_1 { z_1[m, g] ~ normal(0, 1) } }
    let z_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z_var),
            dims: vec![],
        },
        sp,
    );
    let m_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(m_dim),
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
    let z_m = model.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: m_dim,
            axis: 0,
            index: m_idx,
        },
        sp,
    );
    let z_mg = model.exprs.push(
        ExprKind::Gather {
            source: z_m,
            dim: g_dim,
            axis: 0,
            index: g_idx,
        },
        sp,
    );
    let prior_fid = model.add_factor(
        vec![m_dim, g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: z_mg,
            args: vec![zero_r, one_r],
            role: FactorRole::Latent,
        },
        sp,
    );

    // Obs: plate i in N { observe Y[i] ~ normal(bad_sd * z_1[0, J_1[i]], sigma) }
    let y_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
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
    let j1_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(j1_var),
            dims: vec![],
        },
        sp,
    );
    let j1_i = model.exprs.push(
        ExprKind::Gather {
            source: j1_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let z_row0 = model.exprs.push(
        ExprKind::Gather {
            source: z_ref,
            dim: m_dim,
            axis: 0,
            index: zero_i,
        },
        sp,
    );
    let z_0j = model.exprs.push(
        ExprKind::Gather {
            source: z_row0,
            dim: g_dim,
            axis: 0,
            index: j1_i,
        },
        sp,
    );
    let scaled = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Mul,
            args: vec![bad_sd_ref, z_0j],
        },
        sp,
    );
    let sig_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_var),
            dims: vec![],
        },
        sp,
    );
    let obs_fid = model.add_factor(
        vec![n_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_i,
            args: vec![scaled, sig_ref],
            role: FactorRole::Observed,
        },
        sp,
    );

    let pre = model.to_constrained_density();
    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != z_var);
    post.factors
        .retain(|f| f.id != prior_fid && f.id != obs_fid);

    let y_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_var),
            dims: vec![],
        },
        sp,
    );
    let mask_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Bool(false)),
            dims: vec![],
        },
        sp,
    );
    let cov_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: vec![],
        },
        sp,
    );
    let neg_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Bool(false)),
            dims: vec![],
        },
        sp,
    );
    let j_arg = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(j1_var),
            dims: vec![],
        },
        sp,
    );
    let marg_args = vec![
        y_arg, zero_r, sig_ref, mask_arg, zero_i, bad_sd_ref, cov_arg, neg_arg, j_arg,
    ];
    let prec_args = vec![sig_ref, mask_arg, zero_i, bad_sd_ref, cov_arg, j_arg];
    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_NC_2D_MARGINAL.into()),
            args: marg_args.clone(),
        },
        sp,
    );
    let prec_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_NC_2D_COND_PREC.into()),
            args: prec_args,
        },
        sp,
    );
    let lin_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_NC_2D_COND_LINEAR.into()),
            args: marg_args,
        },
        sp,
    );
    let marg_fid = FactorId(10);
    let mut scope = vec![sigma_var, bad_sd_det, sd_vec_var];
    scope.sort_unstable();
    post.factors.push(Factor {
        id: marg_fid,
        plates: vec![],
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let w = LogQuadNonCentered2dBlockDiagWitness {
        eliminated_var: z_var,
        feature_dim: m_dim,
        group_dim: g_dim,
        prior_factor_id: prior_fid,
        obs_factor_id: obs_fid,
        obs_index: ObsIndexSpec::IndexedMap {
            obs_dim: n_dim,
            index_map_var: j1_var,
        },
        coupling: NonCentered2dCoupling::Uncorrelated,
        terms: vec![NonCentered2dTermWitness {
            row_idx: 0,
            sd_expr: Some(bad_sd_ref),
            covariate_var: None,
            negate: false,
        }],
        base_offset: None,
        obs_var: y_var,
        obs_sd: sig_ref,
        missing_mask: None,
        pruned_det_vars: vec![],
        marginal_factor_id: marg_fid,
        reconstruct_precision: prec_expr,
        reconstruct_linear: lin_expr,
    };
    let cert = RewriteCertificate::seal(
        RULE_LOGQUAD_NC_2D_BLOCK_DIAG,
        THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadNonCentered2dBlockDiag(w),
    );
    assert!(
        matches!(
            verify_certificate(&pre, &post, &cert),
            Err(CertError::InvalidBlockDiagMv(_))
        ),
        "uncorrelated 2D sd_expr referencing a det var with a free PlateIndex must be rejected by TCB"
    );
}

#[test]
fn red_team_logquad_multi_obs_prior_missing_mask_mutants_always_rejected() {
    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("multi_obs_prior_mi_redteam", None, sp);
    let n_dim = model.add_dim("N", Size::Static(5), DimKind::Set, sp);
    let zero_r = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: vec![],
        },
        sp,
    );

    let y_var = model.add_var(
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
    let noise_var = model.add_var(
        "noise",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Lower(zero_r),
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let prior_only_var = model.add_var(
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
    let j_map_var = model.add_var(
        "J",
        VarKind::Data,
        Ty {
            dtype: Dtype::Index(n_dim),
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let mu_var = model.add_var(
        "Intercept",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        sp,
    );
    let sigma_var = model.add_var(
        "sigma",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero_r),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let yl_var = model.add_var(
        "Yl",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![n_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        sp,
    );

    let n_idx = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(n_dim),
            dims: vec![],
        },
        sp,
    );
    let yl_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(yl_var),
            dims: vec![],
        },
        sp,
    );
    let yl_i = model.exprs.push(
        ExprKind::Gather {
            source: yl_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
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
    let y_i = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let noise_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(noise_var),
            dims: vec![],
        },
        sp,
    );
    let noise_i = model.exprs.push(
        ExprKind::Gather {
            source: noise_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let mu_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_var),
            dims: vec![],
        },
        sp,
    );
    let sig_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_var),
            dims: vec![],
        },
        sp,
    );
    let po_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(prior_only_var),
            dims: vec![],
        },
        sp,
    );
    let zero_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: vec![],
        },
        sp,
    );
    let mask_expr = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Ne,
            args: vec![po_ref, zero_i],
        },
        sp,
    );

    let prior_fid = model.add_factor_with_modifier(
        vec![n_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: yl_i,
            args: vec![mu_ref, sig_ref],
            role: FactorRole::Latent,
        },
        Some(DistModifier::Mi {
            is_missing: mask_expr,
        }),
        sp,
    );
    let obs_fid = model.add_factor(
        vec![n_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_i,
            args: vec![yl_i, noise_i],
            role: FactorRole::Observed,
        },
        sp,
    );

    let pre = model.to_constrained_density();

    let build_post_and_witness = |pre_d: &Density<Constrained>,
                                  obs_index: ObsIndexSpec,
                                  obs_mask: Option<ExprId>,
                                  prior_mask: Option<ExprId>| {
        let mut post = pre_d.clone();
        post.state_vars.retain(|v| v.id != yl_var);
        post.factors
            .retain(|f| f.id != prior_fid && f.id != obs_fid);

        let y_arg = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y_var),
                dims: vec![],
            },
            sp,
        );
        let off_arg = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let slope_arg = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            sp,
        );
        let neg_arg = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(false)),
                dims: vec![],
            },
            sp,
        );
        let om_arg = obs_mask.unwrap_or_else(|| {
            post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Bool(false)),
                    dims: vec![],
                },
                sp,
            )
        });

        let mut marg_args = vec![
            mu_ref, sig_ref, y_arg, off_arg, slope_arg, neg_arg, noise_i, om_arg,
        ];
        let mut prec_args = vec![sig_ref, slope_arg, noise_i, om_arg];
        if let ObsIndexSpec::IndexedMap { index_map_var, .. } = obs_index {
            let idx_arg = post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: vec![],
                },
                sp,
            );
            marg_args.push(idx_arg);
            prec_args.push(idx_arg);
        }
        if let Some(pm) = prior_mask {
            marg_args.push(pm);
            prec_args.push(pm);
        }
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_MULTI_OBS_MARGINAL.into()),
                args: marg_args.clone(),
            },
            sp,
        );
        let prec_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_MULTI_OBS_COND_PREC.into()),
                args: prec_args,
            },
            sp,
        );
        let lin_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR.into()),
                args: marg_args,
            },
            sp,
        );
        let marg_fid = FactorId(10);
        let mut scope = vec![mu_var, sigma_var, noise_var, prior_only_var];
        scope.sort_unstable();
        scope.dedup();
        post.factors.push(Factor {
            id: marg_fid,
            plates: vec![],
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let w = LogQuadMultiObsBlockDiagWitness {
            eliminated_var: yl_var,
            plate_dim: n_dim,
            prior_factor_id: prior_fid,
            prior_mean: mu_ref,
            prior_sd: sig_ref,
            prior_missing_mask: prior_mask,
            obs_factors: vec![MultiObsFactorWitness {
                factor_id: obs_fid,
                obs_index,
                obs_var: y_var,
                offset: None,
                slope: None,
                negate_slope: false,
                obs_sd: noise_i,
                missing_mask: obs_mask,
            }],
            marginal_factor_id: marg_fid,
            reconstruct_precision: prec_expr,
            reconstruct_linear: lin_expr,
        };
        (post, w)
    };

    let seal = |pr: &Density<Constrained>,
                po: &Density<Constrained>,
                w: LogQuadMultiObsBlockDiagWitness| {
        RewriteCertificate::seal(
            RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
            THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
            pr.model_hash,
            pr.content_hash(),
            po.content_hash(),
            CertWitness::LogQuadMultiObsBlockDiag(w),
        )
    };

    // 0. Valid `b15.1` certificate passes!
    let (post, valid_w) =
        build_post_and_witness(&pre, ObsIndexSpec::DirectPlate, None, Some(mask_expr));
    verify_certificate(&pre, &post, &seal(&pre, &post, valid_w))
        .expect("valid LogQuadMultiObsBlockDiag with prior_missing_mask must pass");

    // 1. Mutant: observation is ALSO masked -> could yield W_g = 0 when both masks are true -> REJECTED!
    let mut masked_obs_pre = pre.clone();
    masked_obs_pre
        .factors
        .iter_mut()
        .find(|f| f.id == obs_fid)
        .unwrap()
        .modifier = Some(DistModifier::Mi {
        is_missing: mask_expr,
    });
    let (mo_post, mo_w) = build_post_and_witness(
        &masked_obs_pre,
        ObsIndexSpec::DirectPlate,
        Some(mask_expr),
        Some(mask_expr),
    );
    assert!(
        verify_certificate(
            &masked_obs_pre,
            &mo_post,
            &seal(&masked_obs_pre, &mo_post, mo_w)
        )
        .is_err(),
        "prior_missing_mask without an unmasked DirectPlate obs must be rejected"
    );

    // 2. Mutant: observation uses `IndexedMap` instead of `DirectPlate` -> an unreferenced group has W_g = 0 -> REJECTED!
    let mut idx_obs_pre = pre.clone();
    let j_ref = idx_obs_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(j_map_var),
            dims: vec![],
        },
        sp,
    );
    let j_i = idx_obs_pre.exprs.push(
        ExprKind::Gather {
            source: j_ref,
            dim: n_dim,
            axis: 0,
            index: n_idx,
        },
        sp,
    );
    let yl_j = idx_obs_pre.exprs.push(
        ExprKind::Gather {
            source: yl_ref,
            dim: n_dim,
            axis: 0,
            index: j_i,
        },
        sp,
    );
    if let FactorKind::Dist { args, .. } = &mut idx_obs_pre
        .factors
        .iter_mut()
        .find(|f| f.id == obs_fid)
        .unwrap()
        .kind
    {
        args[0] = yl_j;
    }
    let (io_post, io_w) = build_post_and_witness(
        &idx_obs_pre,
        ObsIndexSpec::IndexedMap {
            obs_dim: n_dim,
            index_map_var: j_map_var,
        },
        None,
        Some(mask_expr),
    );
    assert!(
        verify_certificate(&idx_obs_pre, &io_post, &seal(&idx_obs_pre, &io_post, io_w)).is_err(),
        "prior_missing_mask with IndexedMap-only obs must be rejected"
    );

    // 3. Mutant: `Stage::Param` `prior_missing_mask` -> REJECTED!
    let mut param_mask_pre = pre.clone();
    param_mask_pre
        .data_vars
        .iter_mut()
        .find(|v| v.id == prior_only_var)
        .unwrap()
        .ty
        .stage = Stage::Param;
    let (pm_post, pm_w) = build_post_and_witness(
        &param_mask_pre,
        ObsIndexSpec::DirectPlate,
        None,
        Some(mask_expr),
    );
    assert!(
        verify_certificate(
            &param_mask_pre,
            &pm_post,
            &seal(&param_mask_pre, &pm_post, pm_w)
        )
        .is_err(),
        "Stage::Param prior_missing_mask must be rejected"
    );
}
