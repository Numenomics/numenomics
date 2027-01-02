//! Dense GP certificate soundness and 5-point contract mutant tests.

use super::super::{CertError, verify_certificate};
use crate::cert::{
    CertWitness, DenseGpWitness, KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON,
    RULE_DENSE_GP_MARGINAL, RewriteCertificate, THEOREM_DENSE_GP_MARGINAL,
};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DimKind, DistFamily, Dtype, ExprKind, Factor, FactorKind,
    FactorRole, GpKernel, LinOp, Literal, MapOp, Model, SourceSpan, Stage, Support, VarId, VarKind,
};

/// Builds a valid `(pre, post, witness, cert)` fixture for `CertWitness::DenseGp`:
/// `alpha: positive`, `ell: positive`, `sigma: positive`, `x: real[N]` (Data), `y: real[N]` (Data),
/// `k_cov = rbf(x, alpha, ell) + diag(1e-6, N)`, `f: real[N] ~ mv_normal(zeros(N), k_cov)`,
/// `plate i in N { observe y[i] ~ normal(f[i], sigma) }`.
#[allow(clippy::too_many_lines)]
fn valid_dense_gp_fixture() -> (
    Density<Constrained>,
    Density<Constrained>,
    DenseGpWitness,
    RewriteCertificate,
) {
    use crate::tono::emit_dense_gp_positivity_cert;
    use numenomics_model::{Dim, KernelId, PotentialRole, Size, Ty, VarDecl};

    let sp = SourceSpan::default();
    let mut model = Model::new("dense_gp_cert_test", None, sp);
    let dim_n = DimId(0);
    model.dims.push(Dim {
        id: dim_n,
        name: "N".into(),
        kind: DimKind::Set,
        size: Size::Dynamic("N".into()),
        span: sp,
    });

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
    let alpha_v = VarId(0);
    let ell_v = VarId(1);
    let sigma_v = VarId(2);
    let f_v = VarId(3);
    let x_v = VarId(4);
    let y_v = VarId(5);
    let k_cov_v = VarId(6);

    let x_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_v),
            dims: Vec::new(),
        },
        sp,
    );
    let alpha_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha_v),
            dims: Vec::new(),
        },
        sp,
    );
    let ell_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(ell_v),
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
    let jitter_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1e-6)),
            dims: Vec::new(),
        },
        sp,
    );
    let k_linop = LinOp::Sum(vec![
        LinOp::Kernel {
            dim: dim_n,
            kernel: GpKernel::Rbf,
            inputs: x_e,
            params: vec![alpha_e, ell_e],
        },
        LinOp::Diag {
            dim: dim_n,
            diag: jitter_e,
        },
    ]);
    let k_init_e = model.exprs.push(ExprKind::LinOp(k_linop), sp);
    let k_ref_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(k_cov_v),
            dims: Vec::new(),
        },
        sp,
    );
    let mean_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Fill {
                value: Literal::Real(0.0),
            },
            dims: vec![dim_n],
        },
        sp,
    );
    let f_ref_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(f_v),
            dims: Vec::new(),
        },
        sp,
    );
    let y_ref_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: Vec::new(),
        },
        sp,
    );
    let plate_i = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim_n),
            dims: Vec::new(),
        },
        sp,
    );
    let f_i = model.exprs.push(
        ExprKind::Gather {
            source: f_ref_e,
            dim: dim_n,
            axis: 0,
            index: plate_i,
        },
        sp,
    );
    let y_i = model.exprs.push(
        ExprKind::Gather {
            source: y_ref_e,
            dim: dim_n,
            axis: 0,
            index: plate_i,
        },
        sp,
    );
    let two_e = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(2.0)),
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

    model.vars.push(VarDecl {
        id: alpha_v,
        name: "alpha".into(),
        kind: VarKind::Param,
        ty: pos_ty.clone(),
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: ell_v,
        name: "ell".into(),
        kind: VarKind::Param,
        ty: pos_ty.clone(),
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: sigma_v,
        name: "sigma".into(),
        kind: VarKind::Param,
        ty: pos_ty,
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: f_v,
        name: "f".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_n],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: x_v,
        name: "x".into(),
        kind: VarKind::Data,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_n],
            support: Support::Real,
            stage: Stage::Data,
        },
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: y_v,
        name: "y".into(),
        kind: VarKind::Data,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_n],
            support: Support::Real,
            stage: Stage::Data,
        },
        init: None,
        internal: false,
        span: sp,
    });
    model.vars.push(VarDecl {
        id: k_cov_v,
        name: "k_cov".into(),
        kind: VarKind::Deterministic,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_n, dim_n],
            support: Support::Spd(dim_n),
            stage: Stage::Param,
        },
        init: Some(k_init_e),
        internal: false,
        span: sp,
    });

    model.factors.push(Factor {
        id: numenomics_model::FactorId(0),
        plates: Vec::new(),
        kind: FactorKind::Dist {
            family: DistFamily::HalfNormal,
            value: alpha_e,
            args: vec![two_e],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    model.factors.push(Factor {
        id: numenomics_model::FactorId(1),
        plates: Vec::new(),
        kind: FactorKind::Dist {
            family: DistFamily::HalfNormal,
            value: ell_e,
            args: vec![two_e],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    model.factors.push(Factor {
        id: numenomics_model::FactorId(2),
        plates: Vec::new(),
        kind: FactorKind::Dist {
            family: DistFamily::Exponential,
            value: sigma_e,
            args: vec![one_e],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    let prior_fid = numenomics_model::FactorId(3);
    let obs_fid = numenomics_model::FactorId(4);
    model.factors.push(Factor {
        id: prior_fid,
        plates: Vec::new(),
        kind: FactorKind::Dist {
            family: DistFamily::MvNormal,
            value: f_ref_e,
            args: vec![mean_e, k_ref_e],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    });
    model.factors.push(Factor {
        id: obs_fid,
        plates: vec![dim_n],
        kind: FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_i,
            args: vec![f_i, sigma_e],
            role: FactorRole::Observed,
        },
        modifier: None,
        span: sp,
    });

    let pre = model.to_constrained_density();
    let mut post = pre.clone();
    post.state_vars.retain(|v| v.id != f_v);
    post.factors
        .retain(|f| f.id != prior_fid && f.id != obs_fid);

    let y_post_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y_v),
            dims: Vec::new(),
        },
        sp,
    );
    let call_args = vec![mean_e, x_e, alpha_e, ell_e, jitter_e, y_post_ref, sigma_e];
    let marg_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
            args: call_args.clone(),
        },
        sp,
    );
    let recon_e = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
            args: call_args,
        },
        sp,
    );
    let marg_fid = numenomics_model::FactorId(5);
    post.factors.push(Factor {
        id: marg_fid,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: marg_e,
            scope: vec![alpha_v, ell_v, sigma_v, x_v, y_v],
            role: PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });

    let witness = DenseGpWitness {
        eliminated_var: f_v,
        latent_dim: dim_n,
        prior_factor_id: prior_fid,
        obs_factor_id: obs_fid,
        prior_mean: mean_e,
        prior_covariance: k_ref_e,
        inputs_expr: x_e,
        amplitude_expr: alpha_e,
        lengthscale_expr: ell_e,
        jitter_expr: jitter_e,
        obs_var: y_v,
        obs_sd: sigma_e,
        marginal_factor_id: marg_fid,
        positivity_tono_cert: emit_dense_gp_positivity_cert(),
        reconstruct_matheron: recon_e,
    };
    let cert = RewriteCertificate::seal(
        RULE_DENSE_GP_MARGINAL,
        THEOREM_DENSE_GP_MARGINAL,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::DenseGp(witness.clone()),
    );
    (pre, post, witness, cert)
}

fn seal_dense_gp(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: DenseGpWitness,
) -> RewriteCertificate {
    RewriteCertificate::seal(
        RULE_DENSE_GP_MARGINAL,
        THEOREM_DENSE_GP_MARGINAL,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::DenseGp(w),
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn dense_gp_accepts_valid_and_rejects_all_5_contract_mutant_violations() {
    use numenomics_model::{KernelId, PotentialRole, Ty, VarDecl};

    let (pre, post, w, cert) = valid_dense_gp_fixture();
    assert_eq!(verify_certificate(&pre, &post, &cert), Ok(()));

    let sp = SourceSpan::default();

    // Mutant 1a: Zero jitter (`diag(0.0, N)`) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let zero_j = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let k_zero = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: zero_j,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_zero);
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            zero_j,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.jitter_expr = zero_j;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 1b: Parameter-stage jitter (`j: positive` in state_vars) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let zero_bound = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let j_param_v = VarId(99);
        m_pre.state_vars.push(VarDecl {
            id: j_param_v,
            name: "j_param".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero_bound),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        });
        let j_param_e = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(j_param_v),
                dims: Vec::new(),
            },
            sp,
        );
        let k_param_j = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: j_param_e,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_param_j);
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            j_param_e,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.jitter_expr = j_param_e;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 1c: Jitter inside amplitude (`alpha^2 * (R_ell + j I)` via LinOp::Scale) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let one_e = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let a2_e = m_pre.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![w.amplitude_expr, w.amplitude_expr],
            },
            sp,
        );
        let k_inside = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Scale {
                scalar: a2_e,
                op: Box::new(LinOp::Sum(vec![
                    LinOp::Kernel {
                        dim: w.latent_dim,
                        kernel: GpKernel::Rbf,
                        inputs: w.inputs_expr,
                        params: vec![one_e, w.lengthscale_expr],
                    },
                    LinOp::Diag {
                        dim: w.latent_dim,
                        diag: w.jitter_expr,
                    },
                ])),
            }),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_inside);
        let mut m_post = post.clone();
        // Rebuild post from m_pre to satisfy expr prefix check.
        m_post.exprs = m_pre.exprs.clone();
        m_post.deterministic_vars = m_pre.deterministic_vars.clone();
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            w.jitter_expr,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        if let Some(f) = m_post
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor_id)
        {
            f.kind = FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            };
        }
        let mut mw = w.clone();
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 2a: Non-RBF kernel (`GpKernel::Matern32`) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let k_m32 = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Matern32,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: w.jitter_expr,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_m32);
        let mut m_post = post.clone();
        m_post.exprs = m_pre.exprs.clone();
        m_post.deterministic_vars = m_pre.deterministic_vars.clone();
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            w.jitter_expr,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        if let Some(f) = m_post
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor_id)
        {
            f.kind = FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            };
        }
        let mut mw = w.clone();
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 2b: Non-scalar observation noise (`se[i]` heteroscedastic) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let zero_bound = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let se_v = VarId(100);
        m_pre.data_vars.push(VarDecl {
            id: se_v,
            name: "se".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![w.latent_dim],
                support: Support::Lower(zero_bound),
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        });
        let se_ref = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(se_v),
                dims: Vec::new(),
            },
            sp,
        );
        let pi = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(w.latent_dim),
                dims: Vec::new(),
            },
            sp,
        );
        let se_i = m_pre.exprs.push(
            ExprKind::Gather {
                source: se_ref,
                dim: w.latent_dim,
                axis: 0,
                index: pi,
            },
            sp,
        );
        if let Some(Factor {
            kind: FactorKind::Dist { args, .. },
            ..
        }) = m_pre.factors.iter_mut().find(|f| f.id == w.obs_factor_id)
        {
            args[1] = se_i;
        }
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            w.jitter_expr,
            y_ref,
            se_i,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.obs_sd = se_i;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 4: Jitter folded into observation noise in post Matheron / marginal call
    // (`jitter = 0.0`, `obs_sd = sqrt(sigma^2 + j)`) -> InvalidPostFactors!
    {
        let mut m_post = post.clone();
        let zero_e = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let sig2 = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![w.obs_sd, w.obs_sd],
            },
            sp,
        );
        let folded_var = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![sig2, w.jitter_expr],
            },
            sp,
        );
        let folded_sd = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![folded_var],
            },
            sp,
        );
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let folded_args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            zero_e,
            y_ref,
            folded_sd,
        ];
        let folded_recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args: folded_args,
            },
            sp,
        );
        let mut mw = w.clone();
        mw.reconstruct_matheron = folded_recon;
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal_dense_gp(&pre, &m_post, mw)),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // Mutant 4b: Jitter folded into observation noise in post MARGINAL factor call
    // (`jitter = 0.0`, `obs_sd = sqrt(sigma^2 + j)` while Matheron stays valid) -> InvalidPostFactors!
    {
        let mut m_post = post.clone();
        let zero_e = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let sig2 = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![w.obs_sd, w.obs_sd],
            },
            sp,
        );
        let folded_var = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![sig2, w.jitter_expr],
            },
            sp,
        );
        let folded_sd = m_post.exprs.push(
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![folded_var],
            },
            sp,
        );
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let folded_marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: vec![
                    w.prior_mean,
                    w.inputs_expr,
                    w.amplitude_expr,
                    w.lengthscale_expr,
                    zero_e,
                    y_ref,
                    folded_sd,
                ],
            },
            sp,
        );
        if let Some(f) = m_post
            .factors
            .iter_mut()
            .find(|f| f.id == w.marginal_factor_id)
            && let FactorKind::Potential { expr, .. } = &mut f.kind
        {
            *expr = folded_marg;
        }
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal_dense_gp(&pre, &m_post, w.clone())),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // Mutant 1d: Negative jitter literal (`diag(-1e-6, N)`) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let neg_j = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-1e-6)),
                dims: Vec::new(),
            },
            sp,
        );
        let k_neg = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: neg_j,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_neg);
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            neg_j,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.jitter_expr = neg_j;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 1e: Vector data jitter (`j_vec: positive[N]`) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let zero_bound = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let j_vec_v = VarId(101);
        m_pre.data_vars.push(VarDecl {
            id: j_vec_v,
            name: "j_vec".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![w.latent_dim],
                support: Support::Lower(zero_bound),
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        });
        let j_vec_e = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(j_vec_v),
                dims: Vec::new(),
            },
            sp,
        );
        let k_vec = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: j_vec_e,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_vec);
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            j_vec_e,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.jitter_expr = j_vec_e;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 1f: Aliased parameter-stage jitter (`j_alias = j_param` in deterministic_vars) -> InvalidDenseGp!
    {
        let mut m_pre = pre.clone();
        let zero_bound = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let j_param_v = VarId(102);
        let j_alias_v = VarId(103);
        m_pre.state_vars.push(VarDecl {
            id: j_param_v,
            name: "j_param".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero_bound),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        });
        let j_param_e = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(j_param_v),
                dims: Vec::new(),
            },
            sp,
        );
        m_pre.deterministic_vars.push(VarDecl {
            id: j_alias_v,
            name: "j_alias".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero_bound),
                stage: Stage::Data, // even with forged Stage::Data metadata on the alias!
            },
            init: Some(j_param_e),
            internal: false,
            span: sp,
        });
        let j_alias_e = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(j_alias_v),
                dims: Vec::new(),
            },
            sp,
        );
        let k_alias = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: j_alias_e,
                },
            ])),
            sp,
        );
        m_pre.deterministic_vars[0].init = Some(k_alias);
        let mut m_post = m_pre.clone();
        m_post.state_vars.retain(|v| v.id != w.eliminated_var);
        m_post
            .factors
            .retain(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id);
        let y_ref = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(w.obs_var),
                dims: Vec::new(),
            },
            sp,
        );
        let args = vec![
            w.prior_mean,
            w.inputs_expr,
            w.amplitude_expr,
            w.lengthscale_expr,
            j_alias_e,
            y_ref,
            w.obs_sd,
        ];
        let marg = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MARGINAL),
                args: args.clone(),
            },
            sp,
        );
        let recon = m_post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_DENSE_GP_MATHERON),
                args,
            },
            sp,
        );
        m_post.factors.push(Factor {
            id: w.marginal_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            modifier: None,
            span: sp,
        });
        let mut mw = w.clone();
        mw.jitter_expr = j_alias_e;
        mw.reconstruct_matheron = recon;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal_dense_gp(&m_pre, &m_post, mw)),
            Err(CertError::InvalidDenseGp(_))
        ));
    }

    // Mutant 5: Corrupted Tono positivity certificate -> TonoReplayFailed!
    {
        let mut mw = w;
        mw.positivity_tono_cert[19] = 0; // zero jitter weight in Farkas combine
        assert!(matches!(
            verify_certificate(&pre, &post, &seal_dense_gp(&pre, &m_post_ref(&post), mw)),
            Err(CertError::TonoReplayFailed(_))
        ));
    }
}

fn m_post_ref(d: &Density<Constrained>) -> Density<Constrained> {
    d.clone()
}

#[allow(clippy::too_many_lines)]
fn build_valid_circulant_gp_1d() -> (
    Density<Constrained>,
    Density<Constrained>,
    crate::cert::CirculantGpWitness,
    RewriteCertificate,
) {
    use crate::cert::{
        CirculantGpWitness, KERNEL_CIRCULANT_GP_WHITEN, RULE_CIRCULANT_GP_WHITEN,
        THEOREM_CIRCULANT_GP_WHITEN,
    };
    use numenomics_model::{Dim, FactorId, KernelId, Size, Ty, VarDecl};
    let sp = SourceSpan::SYNTHETIC;
    let dim_n = DimId(0);
    let dim_m = DimId(1);
    let mut model = Model::new("circulant_gp_cert_test", None, sp);
    model.dims.push(Dim {
        id: dim_n,
        name: "N".into(),
        kind: DimKind::Set,
        size: Size::Static(32),
        span: sp,
    });
    let zero = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let one = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        sp,
    );
    let jitter = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1e-6)),
            dims: Vec::new(),
        },
        sp,
    );

    let x_var = VarId(0);
    let alpha_var = VarId(1);
    let rho_var = VarId(2);
    let f_var = VarId(3);
    let y_var = VarId(4);
    let w_var = VarId(5);

    let x_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: Vec::new(),
        },
        sp,
    );
    let alpha_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(alpha_var),
            dims: Vec::new(),
        },
        sp,
    );
    let rho_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(rho_var),
            dims: Vec::new(),
        },
        sp,
    );
    let f_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(f_var),
            dims: Vec::new(),
        },
        sp,
    );
    let cov_expr = model.exprs.push(
        ExprKind::LinOp(LinOp::Sum(vec![
            LinOp::Kernel {
                dim: dim_n,
                kernel: GpKernel::Rbf,
                inputs: x_ref,
                params: vec![alpha_ref, rho_ref],
            },
            LinOp::Diag {
                dim: dim_n,
                diag: jitter,
            },
        ])),
        sp,
    );
    let plate_n = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim_n),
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
    let y_i = model.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: dim_n,
            axis: 0,
            index: plate_n,
        },
        sp,
    );
    let f_i = model.exprs.push(
        ExprKind::Gather {
            source: f_ref,
            dim: dim_n,
            axis: 0,
            index: plate_n,
        },
        sp,
    );

    model.vars.extend([
        VarDecl {
            id: x_var,
            name: "x".into(),
            kind: VarKind::Data,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n],
                support: Support::Real,
                stage: Stage::Data,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: alpha_var,
            name: "alpha".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: rho_var,
            name: "rho".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero),
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: sp,
        },
        VarDecl {
            id: f_var,
            name: "f".into(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![dim_n],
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
                dtype: Dtype::Int,
                dims: vec![dim_n],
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
            plates: Vec::new(),
            kind: FactorKind::Dist {
                family: DistFamily::MvNormal,
                value: f_ref,
                args: vec![zero, cov_expr],
                role: FactorRole::Latent,
            },
            modifier: None,
            span: sp,
        },
        Factor {
            id: FactorId(1),
            plates: vec![dim_n],
            kind: FactorKind::Dist {
                family: DistFamily::PoissonLog,
                value: y_i,
                args: vec![f_i],
                role: FactorRole::Observed,
            },
            modifier: None,
            span: sp,
        },
    ]);
    let pre = model.to_constrained_density();

    let mut post = pre.clone();
    post.dims.push(Dim {
        id: dim_m,
        name: "f_circ_m".into(),
        kind: DimKind::Set,
        size: Size::Static(64),
        span: sp,
    });
    post.state_vars[2] = VarDecl {
        id: w_var,
        name: "f_circ_w".into(),
        kind: VarKind::Param,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_m],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: None,
        internal: false,
        span: sp,
    };
    let w_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(w_var),
            dims: Vec::new(),
        },
        sp,
    );
    let k_tag = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(i64::from(GpKernel::Rbf.tag()))),
            dims: Vec::new(),
        },
        sp,
    );
    let m1_e = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(64)),
            dims: Vec::new(),
        },
        sp,
    );
    let m2_e = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: Vec::new(),
        },
        sp,
    );
    let n1_e = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(32)),
            dims: Vec::new(),
        },
        sp,
    );
    let n2_e = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims: Vec::new(),
        },
        sp,
    );
    let call_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_CIRCULANT_GP_WHITEN),
            args: vec![
                w_ref, x_ref, alpha_ref, rho_ref, jitter, k_tag, m1_e, m2_e, n1_e, n2_e,
            ],
        },
        sp,
    );
    post.deterministic_vars.push(VarDecl {
        id: f_var,
        name: "f".into(),
        kind: VarKind::Deterministic,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![dim_n],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: Some(call_expr),
        internal: false,
        span: sp,
    });
    let plate_m = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim_m),
            dims: Vec::new(),
        },
        sp,
    );
    let w_k = post.exprs.push(
        ExprKind::Gather {
            source: w_ref,
            dim: dim_m,
            axis: 0,
            index: plate_m,
        },
        sp,
    );
    post.factors[0] = Factor {
        id: FactorId(2),
        plates: vec![dim_m],
        kind: FactorKind::Dist {
            family: DistFamily::Normal,
            value: w_k,
            args: vec![zero, one],
            role: FactorRole::Latent,
        },
        modifier: None,
        span: sp,
    };

    let witness = CirculantGpWitness {
        gp_var: f_var,
        whitened_var: w_var,
        latent_dim: dim_n,
        embed_dim: dim_m,
        grid_n1: 32,
        grid_n2: None,
        embed_m1: 64,
        embed_m2: 0,
        prior_factor_id: FactorId(0),
        std_prior_factor_id: FactorId(2),
        prior_mean: zero,
        prior_covariance: cov_expr,
        kernel: GpKernel::Rbf,
        inputs_expr: x_ref,
        amplitude_expr: alpha_ref,
        lengthscale_expr: rho_ref,
        period_expr: None,
        jitter_expr: Some(jitter),
    };
    let cert = RewriteCertificate::seal(
        RULE_CIRCULANT_GP_WHITEN,
        THEOREM_CIRCULANT_GP_WHITEN,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::CirculantGp(witness.clone()),
    );
    (pre, post, witness, cert)
}

#[test]
#[allow(clippy::too_many_lines)]
fn circulant_gp_tcb_accepts_valid_and_rejects_mutants() {
    use crate::cert::{RULE_CIRCULANT_GP_WHITEN, THEOREM_CIRCULANT_GP_WHITEN};
    use numenomics_model::{ExprId, Size};
    let (pre, post, w, cert) = build_valid_circulant_gp_1d();
    verify_certificate(&pre, &post, &cert).expect("valid 1D circulant GP must verify");

    let seal = |p_pre: &Density<Constrained>,
                p_post: &Density<Constrained>,
                mw: crate::cert::CirculantGpWitness| {
        RewriteCertificate::seal(
            RULE_CIRCULANT_GP_WHITEN,
            THEOREM_CIRCULANT_GP_WHITEN,
            p_pre.model_hash,
            p_pre.content_hash(),
            p_post.content_hash(),
            CertWitness::CirculantGp(mw),
        )
    };

    // 1. Mutated witness: wrong embed_m1 (not matching post.dims Size::Static(64))
    {
        let mut mw = w.clone();
        mw.embed_m1 = 128;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 2. Non-power-of-two embed_m1 -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.embed_m1 = 48;
        let mut m_post = post.clone();
        m_post.dims[1].size = Size::Static(48);
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal(&pre, &m_post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 3. M < D -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.embed_m1 = 16;
        let mut m_post = post.clone();
        m_post.dims[1].size = Size::Static(16);
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal(&pre, &m_post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 4. Non-positive hyperparameter (alpha has Support::Real instead of Lower(0)) -> UnprovedPositiveDefiniteness
    {
        let mut m_pre = pre.clone();
        let mut m_post = post.clone();
        m_pre.state_vars[0].ty.support = Support::Real;
        m_post.state_vars[0].ty.support = Support::Real;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, w.clone())),
            Err(CertError::UnprovedPositiveDefiniteness(_))
        ));
    }

    // 5. Missing standard-normal prior (sigma = 2.0 instead of 1.0) -> InvalidPostFactors
    {
        let mut m_post = post.clone();
        let two = m_post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(2.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        if let FactorKind::Dist { args, .. } = &mut m_post.factors[0].kind {
            args[1] = two;
        }
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal(&pre, &m_post, w.clone())),
            Err(CertError::InvalidPostFactors(_))
        ));
    }

    // 6. Wrong kernel (Linear is not stationary circulant) -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.kernel = GpKernel::Linear;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 7. Periodic in 2D -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.kernel = GpKernel::Periodic;
        mw.embed_m1 = 8;
        mw.embed_m2 = 8;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 8. Leaked reference: support bound on alpha references f -> LeakedVariableReference
    {
        let mut m_pre = pre.clone();
        let mut m_post = post.clone();
        let f_ref = ExprId(6);
        m_pre.state_vars[0].ty.support = Support::Lower(f_ref);
        m_post.state_vars[0].ty.support = Support::Lower(f_ref);
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, w.clone())),
            Err(CertError::LeakedVariableReference(_))
        ));
    }

    // 9. Non-periodic padding violation: D = 32, M = 32 (< (2 * 31).next_power_of_two() = 64)
    //    MUST be rejected by TCB even though M >= D and M is power-of-two!
    {
        let mut mw = w.clone();
        mw.embed_m1 = 32;
        let mut m_post = post.clone();
        m_post.dims[1].size = Size::Static(32);
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal(&pre, &m_post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 10. Static D mismatch: latent_dim is Static(32) but witness claims grid_n1 = 16 -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.grid_n1 = 16;
        assert!(matches!(
            verify_certificate(&pre, &post, &seal(&pre, &post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 11. OOM safety cap: embed_m1 = 1 << 21 (> MAX_CIRCULANT_EMBED_AXIS = 1 << 20) -> InvalidCirculantGp
    {
        let mut mw = w.clone();
        mw.embed_m1 = 1 << 21;
        let mut m_post = post.clone();
        m_post.dims[1].size = Size::Static(1 << 21);
        assert!(matches!(
            verify_certificate(&pre, &m_post, &seal(&pre, &m_post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 12. Forged deterministic var support: `alpha_det: positive = -1.0` MUST be rejected by TCB!
    {
        use numenomics_model::{Ty, VarDecl};
        let mut m_pre = pre.clone();
        let neg_one = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let det_id = VarId(99);
        let zero_e = ExprId(0);
        m_pre.deterministic_vars.push(VarDecl {
            id: det_id,
            name: "forged_alpha".into(),
            kind: VarKind::Deterministic,
            ty: Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(zero_e),
                stage: Stage::Param,
            },
            init: Some(neg_one),
            internal: false,
            span: SourceSpan::SYNTHETIC,
        });
        let det_ref = m_pre.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(det_id),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let new_cov = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Rbf,
                    inputs: w.inputs_expr,
                    params: vec![det_ref, w.lengthscale_expr],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: w.jitter_expr.expect("jitter"),
                },
            ])),
            SourceSpan::SYNTHETIC,
        );
        if let FactorKind::Dist { args, .. } = &mut m_pre.factors[0].kind {
            args[1] = new_cov;
        }
        assert!(
            !crate::is_circulant_positive_expr(&m_pre, det_ref),
            "TCB positivity predicate MUST NOT trust declared Support on forged deterministic var"
        );
        let mut m_post = post.clone();
        m_post.exprs = m_pre.exprs.clone();
        m_post.deterministic_vars = m_pre.deterministic_vars.clone();
        let mut mw = w.clone();
        mw.prior_covariance = new_cov;
        mw.amplitude_expr = det_ref;
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::UnprovedPositiveDefiniteness(_))
        ));
    }

    // 13. Periodic kernel with Stage::Param period MUST be rejected by TCB!
    {
        let mut m_pre = pre.clone();
        let param_period = w.lengthscale_expr;
        let new_cov = m_pre.exprs.push(
            ExprKind::LinOp(LinOp::Sum(vec![
                LinOp::Kernel {
                    dim: w.latent_dim,
                    kernel: GpKernel::Periodic,
                    inputs: w.inputs_expr,
                    params: vec![w.amplitude_expr, w.lengthscale_expr, param_period],
                },
                LinOp::Diag {
                    dim: w.latent_dim,
                    diag: w.jitter_expr.expect("jitter"),
                },
            ])),
            SourceSpan::SYNTHETIC,
        );
        if let FactorKind::Dist { args, .. } = &mut m_pre.factors[0].kind {
            args[1] = new_cov;
        }
        let mut m_post = post.clone();
        m_post.exprs = m_pre.exprs.clone();
        let mut mw = w.clone();
        mw.kernel = GpKernel::Periodic;
        mw.prior_covariance = new_cov;
        mw.period_expr = Some(param_period);
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, mw)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 14. Rank-2 dynamic-column `x: real[N, D]` (`D` dynamic) MUST be rejected by TCB for 1D witness!
    {
        use numenomics_model::{Dim, DimId, DimKind};
        let mut m_pre = pre.clone();
        let mut m_post = post.clone();
        let dyn_col_dim = DimId(99);
        let dyn_decl = Dim {
            id: dyn_col_dim,
            name: "D".into(),
            kind: DimKind::Set,
            size: Size::Dynamic("D".into()),
            span: SourceSpan::SYNTHETIC,
        };
        m_pre.dims.push(dyn_decl.clone());
        m_post.dims.insert(1, dyn_decl);
        m_pre.data_vars[0].ty.dims = vec![w.latent_dim, dyn_col_dim];
        m_post.data_vars[0].ty.dims = vec![w.latent_dim, dyn_col_dim];
        assert!(matches!(
            verify_certificate(&m_pre, &m_post, &seal(&m_pre, &m_post, w)),
            Err(CertError::InvalidCirculantGp(_))
        ));
    }

    // 15. Malformed 0-arg `MapOp::Exp` MUST NOT be classified positive by TCB!
    {
        let mut m_pre = pre;
        let bad_exp = m_pre.exprs.push(
            ExprKind::Map {
                op: MapOp::Exp,
                args: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        assert!(
            !crate::is_circulant_positive_expr(&m_pre, bad_exp),
            "0-arg MapOp::Exp must never be classified algebraically positive"
        );
    }
}
