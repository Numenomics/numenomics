//! Core tamper and red-team tests for certificate dispatch, `LogQuad`, and FP stabilization.

mod conjugate;
mod dynamic_hmm;
mod gp;
mod logquad_nc_2d;
mod reparam;

use super::{CertError, verify_certificate};
use crate::cert::{
    CertWitness, FpStabilizeWitness, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    LogQuadBlockDiagWitness, ObsIndexSpec, RULE_FP_STABILIZE, RULE_LOGQUAD_BLOCK_DIAG,
    RewriteCertificate, THEOREM_FP_STABILIZE, THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_NON_CENTER,
};
use crate::tono::emit_block_diag_precision_cert;
use numenomics_model::{
    Atom, Constrained, Density, DimId, DimKind, DistFamily, Dtype, ExprId, ExprKind, Factor,
    FactorKind, FactorRole, Literal, MapOp, Model, SourceSpan, Support, VarId, VarKind,
};

fn dummy_cert(density: &Density<Constrained>, rule_id: &str, theorem: &str) -> RewriteCertificate {
    let hash = density.content_hash();
    RewriteCertificate::seal(
        rule_id,
        theorem,
        density.model_hash,
        hash,
        hash,
        CertWitness::LogQuadBlockDiag(LogQuadBlockDiagWitness {
            eliminated_var: VarId(0),
            plate_dim: DimId(0),
            prior_factor_id: numenomics_model::FactorId(0),
            obs_factor_id: numenomics_model::FactorId(1),
            obs_index: ObsIndexSpec::DirectPlate,
            prior_mean: ExprId(0),
            prior_sd: ExprId(1),
            obs_var: VarId(1),
            obs_sd: ExprId(2),
            marginal_factor_id: numenomics_model::FactorId(2),
            precision_tono_cert: emit_block_diag_precision_cert(),
            reconstruct_precision: ExprId(3),
            reconstruct_linear: ExprId(4),
        }),
    )
}

#[test]
fn rejects_vacuous_rewrite_when_pre_equals_post() {
    let model = Model::new("vacuous", None, SourceSpan::default());
    let density = model.to_constrained_density();
    let cert = dummy_cert(
        &density,
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
    );
    assert!(matches!(
        verify_certificate(&density, &density, &cert),
        Err(CertError::VacuousRewrite(_))
    ));
}

#[test]
fn rejects_blank_rule_or_theorem_as_vacuous() {
    let model = Model::new("blank_rule", None, SourceSpan::default());
    let density = model.to_constrained_density();

    let blank_rule = dummy_cert(&density, "   ", THEOREM_LOGQUAD_BLOCK_DIAG);
    assert!(matches!(
        verify_certificate(&density, &density, &blank_rule),
        Err(CertError::VacuousRewrite(_))
    ));

    let blank_theorem = dummy_cert(&density, RULE_LOGQUAD_BLOCK_DIAG, "");
    assert!(matches!(
        verify_certificate(&density, &density, &blank_theorem),
        Err(CertError::VacuousRewrite(_))
    ));
}

/// Builds a valid `(pre, post, witness, cert)` fixture for `LogQuadBlockDiag`:
/// `mu ~ real`, `tau: positive`, `sigma: positive`, `alpha[G] ~ normal(mu, tau)`,
/// `observe y[G] ~ normal(alpha[G], sigma)`, eliminating `alpha`.
#[allow(clippy::too_many_lines)]
fn valid_logquad_fixture() -> (
    Density<Constrained>,
    Density<Constrained>,
    LogQuadBlockDiagWitness,
    RewriteCertificate,
) {
    use numenomics_model::{FactorId, KernelId, PotentialRole, Size, Stage, Ty};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("lq_redteam", None, sp);
    let g_dim = model.add_dim("G", Size::Static(4), DimKind::Set, sp);

    let zero_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let pos_ty = Ty {
        dtype: Dtype::Real,
        dims: Vec::new(),
        support: Support::Lower(zero_e),
        stage: Stage::Param,
    };

    let mu_v = model.add_var(
        "mu",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        sp,
    );
    let tau_v = model.add_var("tau", VarKind::Param, pos_ty.clone(), None, sp);
    let sigma_v = model.add_var("sigma", VarKind::Param, pos_ty, None, sp);
    let alpha_v = model.add_var(
        "alpha",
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
    let y_v = model.add_var(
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

    let mu_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_v),
            dims: Vec::new(),
        },
        sp,
    );
    let tau_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(tau_v),
            dims: Vec::new(),
        },
        sp,
    );
    let sigma_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(sigma_v),
            dims: Vec::new(),
        },
        sp,
    );
    let alpha_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha_v),
            dims: Vec::new(),
        },
        sp,
    );
    let y_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: Vec::new(),
        },
        sp,
    );
    let idx_g = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(g_dim),
            dims: Vec::new(),
        },
        sp,
    );
    let alpha_g = model.exprs.push(
        ExprKind::Gather {
            source: alpha_ref,
            dim: g_dim,
            axis: 0,
            index: idx_g,
        },
        sp,
    );
    let y_g = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: g_dim,
            axis: 0,
            index: idx_g,
        },
        sp,
    );

    let prior_fid = model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: alpha_g,
            args: vec![mu_e, tau_e],
            role: FactorRole::Latent,
        },
        sp,
    );
    let obs_fid = model.add_factor(
        vec![g_dim],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_g,
            args: vec![alpha_g, sigma_e],
            role: FactorRole::Observed,
        },
        sp,
    );

    let pre = model.to_constrained_density();
    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != alpha_v);
    post.factors
        .retain(|f| f.id != prior_fid && f.id != obs_fid);

    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId("logquad.block_diag_marginal".into()),
            args: vec![mu_e, tau_e, sigma_e],
        },
        sp,
    );
    let recon_prec = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
            args: vec![tau_e, sigma_e],
        },
        sp,
    );
    let recon_lin = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_COND_LINEAR.into()),
            args: vec![y_ref, mu_e, tau_e, sigma_e],
        },
        sp,
    );
    let marg_fid = FactorId(100);
    post.factors.push(Factor {
        id: marg_fid,
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope: vec![mu_v, tau_v, sigma_v],
            role: PotentialRole::Raw,
        },
        plates: Vec::new(),
        modifier: None,
        span: sp,
    });

    let witness = LogQuadBlockDiagWitness {
        eliminated_var: alpha_v,
        plate_dim: g_dim,
        prior_factor_id: prior_fid,
        obs_factor_id: obs_fid,
        obs_index: ObsIndexSpec::DirectPlate,
        prior_mean: mu_e,
        prior_sd: tau_e,
        obs_var: y_v,
        obs_sd: sigma_e,
        marginal_factor_id: marg_fid,
        precision_tono_cert: emit_block_diag_precision_cert(),
        reconstruct_precision: recon_prec,
        reconstruct_linear: recon_lin,
    };
    let cert = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(witness.clone()),
    );
    (pre, post, witness, cert)
}

fn reseal_lq(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: LogQuadBlockDiagWitness,
) -> RewriteCertificate {
    RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(w),
    )
}

/// Red-team mutation suite: verifies that corrupting ANY security-critical field of a
/// `LogQuadBlockDiag` certificate or density is deterministically rejected.
#[test]
#[allow(clippy::too_many_lines)]
fn red_team_logquad_block_diag_mutants_always_rejected() {
    use numenomics_model::{
        BijectorKind, BijectorTerm, ContentHash, ExprStore, FactorId, KernelId, PotentialRole,
    };

    let (pre, post, w, cert) = valid_logquad_fixture();
    verify_certificate(&pre, &post, &cert).expect("baseline valid fixture must pass");

    // 1. Single bit flip in digest.
    let mut bad_digest = cert.clone();
    bad_digest.digest.0[0] ^= 0x01;
    assert!(matches!(
        verify_certificate(&pre, &post, &bad_digest),
        Err(CertError::DigestMismatch)
    ));

    // 2. Tampered model_hash.
    let bad_mh = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        ContentHash([0xAA; 32]),
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(w.clone()),
    );
    assert!(matches!(
        verify_certificate(&pre, &post, &bad_mh),
        Err(CertError::ModelHashMismatch)
    ));

    // 3. Pre- and post-density hash mismatches.
    let bad_pre_h = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        pre.model_hash,
        ContentHash([0x11; 32]),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(w.clone()),
    );
    assert!(matches!(
        verify_certificate(&pre, &post, &bad_pre_h),
        Err(CertError::PreDensityHashMismatch)
    ));
    let bad_post_h = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        pre.model_hash,
        pre.content_hash(),
        ContentHash([0x22; 32]),
        CertWitness::LogQuadBlockDiag(w.clone()),
    );
    assert!(matches!(
        verify_certificate(&pre, &post, &bad_post_h),
        Err(CertError::PostDensityHashMismatch)
    ));

    // 4. Wrong rule / theorem pair.
    let bad_thm = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_NON_CENTER,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(w.clone()),
    );
    assert!(matches!(
        verify_certificate(&pre, &post, &bad_thm),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 5. Unexpected bijector Jacobian attached to constrained frame.
    let mut post_jac = post.clone();
    post_jac.jacobians.push(BijectorTerm {
        var: VarId(0),
        bijector: BijectorKind::LowerExp { lower: ExprId(0) },
        span: SourceSpan::SYNTHETIC,
    });
    assert!(matches!(
        verify_certificate(&pre, &post_jac, &reseal_lq(&pre, &post_jac, w.clone())),
        Err(CertError::UnexpectedJacobians)
    ));

    // 6. Duplicate FactorId in pre or post.
    let mut dup_pre = pre.clone();
    let dup_f = dup_pre.factors[0].clone();
    dup_pre.factors.push(dup_f);
    assert!(matches!(
        verify_certificate(&dup_pre, &post, &reseal_lq(&dup_pre, &post, w.clone())),
        Err(CertError::InvalidPostFactors(_))
    ));
    let mut dup_post = post.clone();
    let extra_post_factor = dup_post.factors[0].clone();
    dup_post.factors.push(extra_post_factor);
    assert!(matches!(
        verify_certificate(&pre, &dup_post, &reseal_lq(&pre, &dup_post, w.clone())),
        Err(CertError::InvalidPostFactors(_))
    ));

    // 7. Signed-zero tampering (`+0.0` -> `-0.0`) on a pre-existing Literal::Real in `post.exprs`.
    let mut neg_zero_post = post.clone();
    let mut tampered_store = ExprStore::default();
    for (idx, node) in post.exprs.nodes().iter().enumerate() {
        let kind = if idx == 0 {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-0.0)),
                dims: Vec::new(),
            }
        } else {
            node.kind.clone()
        };
        tampered_store.push(kind, node.span);
    }
    neg_zero_post.exprs = tampered_store;
    assert!(matches!(
        verify_certificate(
            &pre,
            &neg_zero_post,
            &reseal_lq(&pre, &neg_zero_post, w.clone())
        ),
        Err(CertError::InvalidPostFactors(_))
    ));

    // 8. Forward-referencing (cyclic/dangling) appended node in `post.exprs`.
    let mut cyc_post = post.clone();
    #[allow(clippy::cast_possible_truncation)]
    let self_id = ExprId(cyc_post.exprs.len() as u32);
    cyc_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Neg,
            args: vec![self_id],
        },
        SourceSpan::SYNTHETIC,
    );
    assert!(matches!(
        verify_certificate(&pre, &cyc_post, &reseal_lq(&pre, &cyc_post, w.clone())),
        Err(CertError::InvalidPostFactors(_))
    ));

    // 9. Corrupted Tono precision certificates (empty, truncated, flipped word).
    for mut_tono in [
        Vec::new(),
        w.precision_tono_cert[..w.precision_tono_cert.len() - 1].to_vec(),
        {
            let mut v = w.precision_tono_cert.clone();
            v[0] ^= 0x55;
            v
        },
    ] {
        let mut bw = w.clone();
        bw.precision_tono_cert = mut_tono;
        assert!(matches!(
            verify_certificate(&pre, &post, &reseal_lq(&pre, &post, bw)),
            Err(CertError::TonoReplayFailed(_))
        ));
    }

    // 10. Unproved strict positivity (`prior_sd` = 0.0, -1.0, NaN, +inf, or unconstrained var).
    for bad_lit in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
        let mut bp = pre.clone();
        let bad_sd = bp.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(bad_lit)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        if let FactorKind::Dist { args, .. } = &mut bp.factors[0].kind {
            args[1] = bad_sd;
        }
        let mut bpost = post.clone();
        // Rebuild post.exprs prefix to preserve bp.exprs.
        let mut rebuilt = bp.exprs.clone();
        let me = rebuilt.push(
            ExprKind::Call {
                kernel: KernelId("logquad.block_diag_marginal".into()),
                args: vec![w.prior_mean, bad_sd, w.obs_sd],
            },
            SourceSpan::SYNTHETIC,
        );
        let rp = rebuilt.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
                args: vec![bad_sd, w.obs_sd],
            },
            SourceSpan::SYNTHETIC,
        );
        let rl = rebuilt.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_LINEAR.into()),
                args: vec![ExprId(5), w.prior_mean, bad_sd, w.obs_sd],
            },
            SourceSpan::SYNTHETIC,
        );
        bpost.exprs = rebuilt;
        if let FactorKind::Potential { expr, .. } = &mut bpost.factors[0].kind {
            *expr = me;
        }
        let mut bw = w.clone();
        bw.prior_sd = bad_sd;
        bw.reconstruct_precision = rp;
        bw.reconstruct_linear = rl;
        assert!(
            matches!(
                verify_certificate(&bp, &bpost, &reseal_lq(&bp, &bpost, bw)),
                Err(CertError::UnprovedPositiveDefiniteness(_))
            ),
            "bad prior_sd={bad_lit} must fail positivity check"
        );
    }

    // 11. Leaked variable reference in an extra surviving factor.
    let mut leak_pre = pre.clone();
    let mut leak_post = post.clone();
    let leak_factor = Factor {
        id: FactorId(999),
        kind: FactorKind::Potential {
            expr: ExprId(4), // alpha_ref
            scope: vec![w.eliminated_var],
            role: PotentialRole::Raw,
        },
        plates: Vec::new(),
        modifier: None,
        span: SourceSpan::SYNTHETIC,
    };
    leak_pre.factors.push(leak_factor.clone());
    leak_post.factors.push(leak_factor);
    assert!(matches!(
        verify_certificate(
            &leak_pre,
            &leak_post,
            &reseal_lq(&leak_pre, &leak_post, w.clone())
        ),
        Err(CertError::LeakedVariableReference(_))
    ));

    // 12. Surviving state mismatch (eliminated variable left in `post.state_vars`).
    let mut keep_elim_post = post.clone();
    keep_elim_post.state_vars = pre.state_vars.clone();
    assert!(matches!(
        verify_certificate(
            &pre,
            &keep_elim_post,
            &reseal_lq(&pre, &keep_elim_post, w.clone())
        ),
        Err(CertError::SurvivingStateMismatch)
    ));

    // 13. Eliminated variable with constrained support (`Support::Lower(0.0)`).
    let mut constr_pre = pre.clone();
    constr_pre
        .state_vars
        .iter_mut()
        .find(|v| v.id == w.eliminated_var)
        .unwrap()
        .ty
        .support = Support::Lower(ExprId(0));
    assert!(matches!(
        verify_certificate(
            &constr_pre,
            &post,
            &reseal_lq(&constr_pre, &post, w.clone())
        ),
        Err(CertError::InvalidEliminatedVar(..))
    ));

    // 14. Marginal factor ID collides with an existing `pre` factor ID.
    let mut collide_post = post.clone();
    collide_post.factors[0].id = w.prior_factor_id;
    let mut collide_w = w.clone();
    collide_w.marginal_factor_id = w.prior_factor_id;
    assert!(matches!(
        verify_certificate(
            &pre,
            &collide_post,
            &reseal_lq(&pre, &collide_post, collide_w)
        ),
        Err(CertError::InvalidPostFactors(_))
    ));

    // 15. Corrupted reconstruction kernel expression (`reconstruct_precision` swapped args).
    let mut bad_recon_post = post.clone();
    let bad_prec = bad_recon_post.exprs.push(
        ExprKind::Call {
            kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
            args: vec![w.obs_sd, w.prior_sd], // swapped!
        },
        SourceSpan::SYNTHETIC,
    );
    let mut bad_recon_w = w;
    bad_recon_w.reconstruct_precision = bad_prec;
    assert!(matches!(
        verify_certificate(
            &pre,
            &bad_recon_post,
            &reseal_lq(&pre, &bad_recon_post, bad_recon_w)
        ),
        Err(CertError::InvalidPostFactors(_))
    ));
}

/// Red-team mutation suite for `FpStabilize`: verifies empty sites, duplicate sites,
/// non-fresh replacement, unused site, bitwise-equality taint, wrong rule, and operand
/// substitution are all deterministically rejected.
#[test]
#[allow(clippy::too_many_lines)]
fn red_team_fp_stabilize_mutants_always_rejected() {
    use crate::cert::FpRewriteSite;
    use crate::fp::FpRewriteRule;
    use numenomics_model::{PotentialRole, Stage, Ty};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("fp_redteam", None, sp);
    let x_v = model.add_var("x", VarKind::Param, Ty::scalar_real(Stage::Param), None, sp);
    let y_v = model.add_var("y", VarKind::Param, Ty::scalar_real(Stage::Param), None, sp);
    let x_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_v),
            dims: Vec::new(),
        },
        sp,
    );
    let y_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: Vec::new(),
        },
        sp,
    );
    let one_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let exp_x = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![x_e],
        },
        sp,
    );
    let one_p_exp = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![one_e, exp_x],
        },
        sp,
    );
    let old_e = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Log,
            args: vec![one_p_exp],
        },
        sp,
    );
    model.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: old_e,
            scope: vec![x_v],
            role: PotentialRole::Raw,
        },
        sp,
    );

    let pre = model.to_constrained_density();
    let mut post = pre.clone();
    let new_e = post.exprs.push(
        ExprKind::Map {
            op: MapOp::Log1pExp,
            args: vec![x_e],
        },
        sp,
    );
    if let FactorKind::Potential { expr, .. } = &mut post.factors[0].kind {
        *expr = new_e;
    }

    let seal_fp =
        |a: &Density<Constrained>, b: &Density<Constrained>, sites: Vec<FpRewriteSite>| {
            RewriteCertificate::seal(
                RULE_FP_STABILIZE,
                THEOREM_FP_STABILIZE,
                a.model_hash,
                a.content_hash(),
                b.content_hash(),
                CertWitness::FpStabilize(FpStabilizeWitness { sites }),
            )
        };

    let valid_site = FpRewriteSite {
        rule: FpRewriteRule::LogOneAddExp,
        old_expr: old_e,
        new_expr: new_e,
    };
    verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![valid_site]))
        .expect("baseline valid fp_stabilize must pass");

    // 1. Empty sites -> VacuousRewrite.
    assert!(matches!(
        verify_certificate(&pre, &post, &seal_fp(&pre, &post, Vec::new())),
        Err(CertError::VacuousRewrite(_))
    ));

    // 2. Duplicate old_expr site -> InvalidFpStabilize.
    assert!(matches!(
        verify_certificate(
            &pre,
            &post,
            &seal_fp(&pre, &post, vec![valid_site, valid_site])
        ),
        Err(CertError::InvalidFpStabilize(_))
    ));

    // 3. Non-fresh new_expr pointing into pre.exprs -> InvalidFpStabilize.
    let non_fresh = FpRewriteSite {
        rule: FpRewriteRule::LogOneAddExp,
        old_expr: old_e,
        new_expr: x_e,
    };
    assert!(matches!(
        verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![non_fresh])),
        Err(CertError::InvalidFpStabilize(_))
    ));

    // 4. Wrong rule (`LogOneAdd` instead of `LogOneAddExp`) -> InvalidFpStabilize.
    let wrong_rule = FpRewriteSite {
        rule: FpRewriteRule::LogOneAdd,
        old_expr: old_e,
        new_expr: new_e,
    };
    assert!(matches!(
        verify_certificate(&pre, &post, &seal_fp(&pre, &post, vec![wrong_rule])),
        Err(CertError::InvalidFpStabilize(_))
    ));

    // 5. Swapped operand (`log1p_exp(y)` instead of `log1p_exp(x)`) -> InvalidFpStabilize.
    let mut wrong_arg_post = pre.clone();
    let bad_new_e = wrong_arg_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Log1pExp,
            args: vec![y_e],
        },
        sp,
    );
    if let FactorKind::Potential { expr, .. } = &mut wrong_arg_post.factors[0].kind {
        *expr = bad_new_e;
    }
    let wrong_arg_site = FpRewriteSite {
        rule: FpRewriteRule::LogOneAddExp,
        old_expr: old_e,
        new_expr: bad_new_e,
    };
    assert!(matches!(
        verify_certificate(
            &pre,
            &wrong_arg_post,
            &seal_fp(&pre, &wrong_arg_post, vec![wrong_arg_site])
        ),
        Err(CertError::InvalidFpStabilize(_))
    ));

    // 6. Bitwise-equality tainted site (`old_expr` feeds `MapOp::Eq`) -> InvalidFpStabilize.
    let mut eq_pre = pre.clone();
    let eq_e = eq_pre.exprs.push(
        ExprKind::Map {
            op: MapOp::Eq,
            args: vec![old_e, one_e],
        },
        sp,
    );
    eq_pre.factors.push(Factor {
        id: numenomics_model::FactorId(42),
        kind: FactorKind::Potential {
            expr: eq_e,
            scope: vec![x_v],
            role: PotentialRole::Raw,
        },
        plates: Vec::new(),
        modifier: None,
        span: sp,
    });
    let mut eq_post = eq_pre.clone();
    let eq_new_e = eq_post.exprs.push(
        ExprKind::Map {
            op: MapOp::Log1pExp,
            args: vec![x_e],
        },
        sp,
    );
    if let FactorKind::Potential { expr, .. } = &mut eq_post.factors[0].kind {
        *expr = eq_new_e;
    }
    let eq_site = FpRewriteSite {
        rule: FpRewriteRule::LogOneAddExp,
        old_expr: old_e,
        new_expr: eq_new_e,
    };
    assert!(matches!(
        verify_certificate(
            &eq_pre,
            &eq_post,
            &seal_fp(&eq_pre, &eq_post, vec![eq_site])
        ),
        Err(CertError::InvalidFpStabilize(_))
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn redteam_positivity_rejects_forged_det_support_degenerate_interval_and_nonfinite_ops() {
    use crate::checker::expr_walk::is_algebraically_positive;
    use numenomics_model::{Size, Stage, Ty};

    let sp = SourceSpan::SYNTHETIC;
    let mut model = Model::new("positivity_redteam", None, sp);
    let k_dim = model.add_dim("K", Size::Static(3), DimKind::Set, sp);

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
    let neg_one = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(-1.0)),
            dims: vec![],
        },
        sp,
    );
    let neg_inf = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(f64::NEG_INFINITY)),
            dims: vec![],
        },
        sp,
    );
    let pos_inf = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(f64::INFINITY)),
            dims: vec![],
        },
        sp,
    );
    let nan = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(f64::NAN)),
            dims: vec![],
        },
        sp,
    );
    let cond_true = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Bool(true)),
            dims: vec![],
        },
        sp,
    );

    // 1. Forged `Support::Lower(0.0)` on deterministic_vars with init `-1.0` and `0.0`.
    let det_neg = model.add_var(
        "det_neg",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero),
            stage: Stage::Param,
        },
        Some(neg_one),
        sp,
    );
    let det_zero = model.add_var(
        "det_zero",
        VarKind::Deterministic,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Lower(zero),
            stage: Stage::Param,
        },
        Some(zero),
        sp,
    );

    // 2. Degenerate `Support::Interval(1.0, 1.0)` and reversed `Support::Interval(2.0, 1.0)`.
    let degen_state = model.add_var(
        "degen_state",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Interval(one, one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let rev_state = model.add_var(
        "rev_state",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Interval(two, one),
            stage: Stage::Param,
        },
        None,
        sp,
    );
    let free_param = model.add_var(
        "free_param",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        sp,
    );
    let free_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(free_param),
            dims: vec![],
        },
        sp,
    );
    let nonconst_hi_state = model.add_var(
        "nonconst_hi_state",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Interval(zero, free_ref),
            stage: Stage::Param,
        },
        None,
        sp,
    );

    // 3. `data_var` with `Support::Simplex` (can have 0.0 boundary entries) and `Support::Interval(1.0, 1.0)`.
    let data_simplex = model.add_var(
        "data_simplex",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![k_dim],
            support: Support::Simplex(k_dim),
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let data_degen = model.add_var(
        "data_degen",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![],
            support: Support::Interval(one, one),
            stage: Stage::Data,
        },
        None,
        sp,
    );
    let mut d = model.to_constrained_density();

    let push_ref = |d: &mut Density<Constrained>, v: VarId| {
        d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(v),
                dims: vec![],
            },
            sp,
        )
    };
    let det_neg_e = push_ref(&mut d, det_neg);
    let det_zero_e = push_ref(&mut d, det_zero);
    let degen_state_e = push_ref(&mut d, degen_state);
    let rev_state_e = push_ref(&mut d, rev_state);
    let nonconst_hi_e = push_ref(&mut d, nonconst_hi_state);
    let data_simplex_e = push_ref(&mut d, data_simplex);
    let data_degen_e = push_ref(&mut d, data_degen);

    // 4. Non-finite child operands under Exp/Softplus/Log1pExp/Sigmoid/Pow/Select.
    let exp_neg_inf = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![neg_inf],
        },
        sp,
    );
    let softplus_nan = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Softplus,
            args: vec![nan],
        },
        sp,
    );
    let sigmoid_neg_inf = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Sigmoid,
            args: vec![neg_inf],
        },
        sp,
    );
    let log1pexp_nan = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Log1pExp,
            args: vec![nan],
        },
        sp,
    );
    let pow_neg_inf = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Pow,
            args: vec![two, neg_inf],
        },
        sp,
    );
    let select_nan_branch = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![cond_true, one, nan],
        },
        sp,
    );
    let select_inf_branch = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![cond_true, one, pos_inf],
        },
        sp,
    );
    let select_nan_cond = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![nan, one, two],
        },
        sp,
    );
    let exp_valid = d.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![free_ref],
        },
        sp,
    );

    for (label, expr) in [
        ("forged positive det_var init=-1.0", det_neg_e),
        ("forged positive det_var init=0.0", det_zero_e),
        ("degenerate state Interval(1.0, 1.0)", degen_state_e),
        ("reversed state Interval(2.0, 1.0)", rev_state_e),
        ("non-const hi state Interval(0.0, free)", nonconst_hi_e),
        ("data_var Simplex", data_simplex_e),
        ("data_var degenerate Interval(1.0, 1.0)", data_degen_e),
        ("exp(-inf)", exp_neg_inf),
        ("softplus(NaN)", softplus_nan),
        ("sigmoid(-inf)", sigmoid_neg_inf),
        ("log1p_exp(NaN)", log1pexp_nan),
        ("pow(2.0, -inf)", pow_neg_inf),
        ("select(true, 1.0, NaN)", select_nan_branch),
        ("select(true, 1.0, +inf)", select_inf_branch),
        ("select(NaN, 1.0, 2.0)", select_nan_cond),
    ] {
        assert!(
            !is_algebraically_positive(&d, expr),
            "TCB positivity check MUST reject `{label}`"
        );
    }
    assert!(
        is_algebraically_positive(&d, exp_valid),
        "exp(finite_param) must remain accepted"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn redteam_logquad_block_diag_and_mv_reject_leaked_deterministic_var_ref() {
    use crate::cert::{
        KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC, LogQuadBlockDiagMvWitness,
        RULE_LOGQUAD_BLOCK_DIAG_MV, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    };
    use numenomics_model::{FactorId, KernelId, LinOp, PotentialRole, Size, Stage, Ty, VarDecl};

    let sp = SourceSpan::SYNTHETIC;

    // 1. `verify_logquad_block_diag`: a deterministic_var referencing `w.eliminated_var` MUST be rejected!
    {
        let (mut pre, mut post, w, _cert) = valid_logquad_fixture();
        let elim_ref = pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.eliminated_var),
                dims: vec![],
            },
            sp,
        );
        let leak_det = VarDecl {
            id: VarId(999),
            name: "leaked_alpha".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![w.plate_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: Some(elim_ref),
            span: sp,
        };
        pre.deterministic_vars.push(leak_det.clone());
        // Rebuild post keeping pre.exprs prefix intact and same deterministic_vars.
        let mut post_leak = pre.clone();
        post_leak.state_vars.retain(|v| v.id != w.eliminated_var);
        post_leak
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let marg_expr = post_leak.exprs.push(
            ExprKind::Call {
                kernel: KernelId("logquad.block_diag_marginal".into()),
                args: vec![w.prior_mean, w.prior_sd, w.obs_sd],
            },
            sp,
        );
        let recon_prec = post_leak.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_PREC.into()),
                args: vec![w.prior_sd, w.obs_sd],
            },
            sp,
        );
        let y_ref = post_leak.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: vec![],
            },
            sp,
        );
        let recon_lin = post_leak.exprs.push(
            ExprKind::Call {
                kernel: KernelId(KERNEL_LOGQUAD_COND_LINEAR.into()),
                args: vec![y_ref, w.prior_mean, w.prior_sd, w.obs_sd],
            },
            sp,
        );
        let mut scope = Vec::new();
        crate::checker::expr_walk::collect_expr_vars(&pre, w.prior_mean, &mut scope);
        crate::checker::expr_walk::collect_expr_vars(&pre, w.prior_sd, &mut scope);
        crate::checker::expr_walk::collect_expr_vars(&pre, w.obs_sd, &mut scope);
        scope.sort_unstable();
        scope.dedup();
        post_leak.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: vec![],
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let _ = &mut post;
        let mut w_leak = w.clone();
        w_leak.reconstruct_precision = recon_prec;
        w_leak.reconstruct_linear = recon_lin;
        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post_leak.content_hash(),
            CertWitness::LogQuadBlockDiag(w_leak),
        );
        assert!(
            matches!(
                verify_certificate(&pre, &post_leak, &cert),
                Err(CertError::LeakedVariableReference(v)) if v == w.eliminated_var
            ),
            "verify_logquad_block_diag MUST reject deterministic_var referencing eliminated_var"
        );
    }

    // 2. `verify_logquad_block_diag_mv`: a deterministic_var referencing `w.eliminated_var` MUST be rejected!
    {
        let mut model = Model::new("lq_mv_leak", None, sp);
        let g_dim = model.add_dim("G", Size::Static(3), DimKind::Set, sp);
        let k_dim = model.add_dim("K", Size::Static(2), DimKind::Set, sp);
        let n_dim = model.add_dim("N", Size::Static(6), DimKind::Set, sp);
        let zero = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            sp,
        );
        let mu_v = model.add_var(
            "mu",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let tau_v = model.add_var(
            "tau",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k_dim],
                support: Support::Lower(zero),
                stage: Stage::Param,
            },
            None,
            sp,
        );
        let sigma_v = model.add_var(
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
        let beta_v = model.add_var(
            "beta",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim, k_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            sp,
        );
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
        let gmap_v = model.add_var(
            "gmap",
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
        let mu_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(mu_v),
                dims: vec![],
            },
            sp,
        );
        let tau_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(tau_v),
                dims: vec![],
            },
            sp,
        );
        let sig_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(sigma_v),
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
        let x_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x_v),
                dims: vec![],
            },
            sp,
        );
        let gmap_e = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(gmap_v),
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
        let idx_g = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g_dim),
                dims: vec![],
            },
            sp,
        );
        let idx_n = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(n_dim),
                dims: vec![],
            },
            sp,
        );
        let beta_g = model.exprs.push(
            ExprKind::Gather {
                source: beta_e,
                dim: g_dim,
                axis: 0,
                index: idx_g,
            },
            sp,
        );
        let diag_tau = model.exprs.push(
            ExprKind::LinOp(LinOp::Diag {
                dim: k_dim,
                diag: tau_e,
            }),
            sp,
        );
        let x_i = model.exprs.push(
            ExprKind::Gather {
                source: x_e,
                dim: n_dim,
                axis: 0,
                index: idx_n,
            },
            sp,
        );
        let g_i = model.exprs.push(
            ExprKind::Gather {
                source: gmap_e,
                dim: n_dim,
                axis: 0,
                index: idx_n,
            },
            sp,
        );
        let beta_gi = model.exprs.push(
            ExprKind::Gather {
                source: beta_e,
                dim: g_dim,
                axis: 0,
                index: g_i,
            },
            sp,
        );
        let dot_e = model.exprs.push(
            ExprKind::Contract {
                inputs: vec![(x_i, vec![0]), (beta_gi, vec![0])],
                output: vec![],
            },
            sp,
        );
        let y_i = model.exprs.push(
            ExprKind::Gather {
                source: y_e,
                dim: n_dim,
                axis: 0,
                index: idx_n,
            },
            sp,
        );
        let prior_fid = model.add_factor(
            vec![g_dim],
            FactorKind::Dist {
                family: DistFamily::MvNormalChol,
                value: beta_g,
                args: vec![mu_e, diag_tau],
                role: FactorRole::Latent,
            },
            sp,
        );
        let obs_fid = model.add_factor(
            vec![n_dim],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: y_i,
                args: vec![dot_e, sig_e],
                role: FactorRole::Observed,
            },
            sp,
        );

        let build_mv_post = |pre_d: &Density<Constrained>| {
            let mut post_d = pre_d.clone();
            post_d.state_vars.retain(|v| v.id != beta_v);
            post_d
                .factors
                .retain(|f| f.id != prior_fid && f.id != obs_fid);
            let marg = post_d.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(RULE_LOGQUAD_BLOCK_DIAG_MV.into()),
                    args: vec![mu_e, sig_e, tau_e],
                },
                sp,
            );
            let r_prec = post_d.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_MV_COND_PREC.into()),
                    args: vec![sig_e, x_e, gmap_e, tau_e],
                },
                sp,
            );
            let r_lin = post_d.exprs.push(
                ExprKind::Call {
                    kernel: KernelId(KERNEL_LOGQUAD_MV_COND_LINEAR.into()),
                    args: vec![y_e, sig_e, x_e, gmap_e, mu_e, tau_e],
                },
                sp,
            );
            let marg_fid = FactorId(2);
            let mut scope = vec![mu_v, sigma_v, tau_v];
            scope.sort_unstable();
            post_d.factors.push(Factor {
                id: marg_fid,
                plates: vec![],
                kind: FactorKind::Potential {
                    expr: marg,
                    scope,
                    role: PotentialRole::Raw,
                },
                modifier: None,
                span: sp,
            });
            let w = LogQuadBlockDiagMvWitness {
                eliminated_var: beta_v,
                group_dim: g_dim,
                feature_dim: k_dim,
                prior_factor: prior_fid,
                obs_factor: obs_fid,
                marginal_factor: marg_fid,
                prior_mu_var: mu_v,
                prior_tau_var: Some(tau_v),
                prior_chol_corr_var: None,
                obs_sigma_var: sigma_v,
                design_var: x_v,
                group_map_var: gmap_v,
                obs_y_var: y_v,
                reconstruct_precision: r_prec,
                reconstruct_linear: r_lin,
            };
            let cert = RewriteCertificate::seal(
                RULE_LOGQUAD_BLOCK_DIAG_MV,
                THEOREM_LOGQUAD_BLOCK_DIAG_MV,
                pre_d.model_hash,
                pre_d.content_hash(),
                post_d.content_hash(),
                CertWitness::LogQuadBlockDiagMv(w),
            );
            (post_d, cert)
        };

        let pre_ok = model.to_constrained_density();
        let (post_ok, cert_ok) = build_mv_post(&pre_ok);
        verify_certificate(&pre_ok, &post_ok, &cert_ok)
            .expect("valid MV LogQuad fixture must verify");

        let mut pre_leak = pre_ok;
        pre_leak.deterministic_vars.push(VarDecl {
            id: VarId(998),
            name: "leaked_beta".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![g_dim, k_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: Some(beta_e),
            span: sp,
        });
        let (post_leak, cert_leak) = build_mv_post(&pre_leak);
        assert!(
            matches!(
                verify_certificate(&pre_leak, &post_leak, &cert_leak),
                Err(CertError::LeakedVariableReference(v)) if v == beta_v
            ),
            "verify_logquad_block_diag_mv MUST reject deterministic_var referencing eliminated_var"
        );
    }
}
