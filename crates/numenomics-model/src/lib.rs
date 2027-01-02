//! Clean-slate `ModelGraph` v2 IR for the Numenomics PPL (RFC-000).
//!
//! This crate owns the Level 1 (`Model`) and Level 2 (`Density<Frame>`) IR,
//! structured `LinOp`/`LogQuad` normal form, `Rewrite<A, B>` proof-carrying
//! certificates, canonical SHA-256 IR hashing, and the Pass 0 static
//! dim/stage/support checker.

#![forbid(unsafe_code)]

pub mod check;
pub mod expr;
pub mod factor;
pub mod hash;
pub mod model;
pub mod outcome;
pub mod rewrite;
pub mod span;
pub mod types;

pub use check::{
    CheckError, CheckErrorKind, CheckedModel, check_model, combine_dims_nary, combine_dims_strict,
    expr_uses_plate_index, infer_expr_dims, is_subsequence, project_broadcast_flat_index,
};
pub use expr::{
    ALGEBRA_SOLVER_DEFAULT_F_TOL, ALGEBRA_SOLVER_DEFAULT_MAX_STEPS, ALGEBRA_SOLVER_DEFAULT_REL_TOL,
    ALGEBRA_SOLVER_USER_PREFIX, Atom, CIRCULANT_GP_WHITEN_KERNEL, DensityKernel, ExprKind,
    ExprNode, ExprStore, GpKernel, HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL,
    LinOp, LinalgKernel, Literal, MATRIX_INVERSE_KERNEL, MapOp, ODE_BDF_DEFAULT_ATOL,
    ODE_BDF_DEFAULT_MAX_STEPS, ODE_BDF_DEFAULT_RTOL, ODE_BDF_TWO_POOL, ODE_BDF_USER_PREFIX,
    ODE_RK45_DEFAULT_ATOL, ODE_RK45_DEFAULT_MAX_STEPS, ODE_RK45_DEFAULT_RTOL,
    ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM, ODE_RK45_SIR, ODE_RK45_USER_PREFIX,
    PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL, PsdStatus, QR_THIN_Q_KERNEL,
    QR_THIN_R_KERNEL, ReduceOp, SCATTER_KERNEL, ScanOutput, THIN_QR_LOG_ABS_DET_INV_KERNEL,
    THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL, VEC_LIKE_KERNEL, is_ode_kernel,
    is_rk45_ode_kernel, ode_kernel_accepts_tol, parse_user_algebra_kernel, parse_user_ode_kernel,
};
pub use factor::{
    BijectorKind, BijectorTerm, Bounds, DistFamily, DistModifier, Factor, FactorKind, FactorRole,
    PotentialRole,
};
pub use hash::{CanonicalEncoder, ContentHash};
pub use model::{
    Constrained, Density, EmitDecl, Frame, Model, Unconstrained, UserAlgebraDef, UserOdeDef,
    VarDecl, VarKind,
};
pub use outcome::{Caps, Draw, Evaluator, Facts, FaultKind, Layout, Outcome, Posterior, VarLayout};
pub use rewrite::{Decision, DecisionStatus, Evidence, Kernel, KernelKind, Rewrite, RuleId};
pub use span::{FileId, SourceSpan, SpanSet};
pub use types::{
    Dim, DimId, DimKind, Dtype, ExprId, FactorId, IndexMap, KernelId, Size, Stage, Support, Ty,
    VarId,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_equal_size_distinct_dim_broadcasting() {
        let mut m = Model::new("bad_broadcast", None, SourceSpan::SYNTHETIC);
        let a_dim = m.add_dim("A", Size::Static(8), DimKind::Set, SourceSpan::SYNTHETIC);
        let b_dim = m.add_dim("B", Size::Static(8), DimKind::Set, SourceSpan::SYNTHETIC);

        let xa = m.add_var(
            "xa",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![a_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let xb = m.add_var(
            "xb",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![b_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );

        let ea = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(xa),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let eb = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(xb),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let sum = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![ea, eb],
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_emit(
            "bad",
            sum,
            Ty {
                dtype: Dtype::Real,
                dims: vec![a_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            SourceSpan::SYNTHETIC,
        );

        let errs = check_model(&m).expect_err("must reject [A] + [B] even when both have size 8");
        assert!(errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch));
    }

    #[test]
    fn rejects_reading_set_plate_index() {
        let mut m = Model::new("bad_set_read", None, SourceSpan::SYNTHETIC);
        let g = m.add_dim(
            "Group",
            Size::Dynamic("Group".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let p_idx = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(g),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let expr = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![p_idx, one],
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            vec![g],
            FactorKind::Potential {
                expr,
                scope: Vec::new(),
                role: PotentialRole::Raw,
            },
            SourceSpan::SYNTHETIC,
        );

        let errs = check_model(&m).expect_err("must reject arithmetic on Set plate index");
        assert!(errs.iter().any(|e| e.kind == CheckErrorKind::SetIndexRead));
    }

    #[test]
    fn rejects_cyclic_support_bounds() {
        let mut m = Model::new("cyclic_bounds", None, SourceSpan::SYNTHETIC);
        let a_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(VarId(0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let b_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(VarId(1)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_var(
            "a",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(b_ref),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        m.add_var(
            "b",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(a_ref),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );

        let errs = check_model(&m).expect_err("must reject cyclic support bounds");
        assert!(errs.iter().any(|e| e.kind == CheckErrorKind::CyclicSupport));
    }

    #[test]
    fn content_hash_ignores_source_spans() {
        let mut m1 = Model::new("same", None, SourceSpan::new(FileId(1), 0, 50));
        m1.add_dim(
            "N",
            Size::Dynamic("N".into()),
            DimKind::Set,
            SourceSpan::new(FileId(1), 5, 6),
        );

        let mut m2 = Model::new("same", None, SourceSpan::new(FileId(9), 100, 200));
        m2.add_dim(
            "N",
            Size::Dynamic("N".into()),
            DimKind::Set,
            SourceSpan::new(FileId(9), 110, 111),
        );

        assert_eq!(m1.content_hash(), m2.content_hash());
    }

    #[test]
    fn linop_structural_psd_closure() {
        let d = DimId(0);
        let x = ExprId(0);
        let alpha = ExprId(1);
        let ell = ExprId(2);
        let jitter = ExprId(3);

        let gp_cov = LinOp::Sum(vec![
            LinOp::Kernel {
                dim: d,
                kernel: GpKernel::Rbf,
                inputs: x,
                params: vec![alpha, ell],
            },
            LinOp::Diag {
                dim: d,
                diag: jitter,
            },
        ]);

        assert_eq!(
            gp_cov.structural_psd(&|id| id == jitter || id == alpha || id == ell),
            PsdStatus::GuaranteedPd
        );
    }

    #[test]
    fn periodic_kernel_is_not_structurally_psd() {
        // Unit period and lengthscale at (0,0), (1,0), (1,1): the two unit distances give
        // correlation 1, the diagonal sqrt(2) does not, so the Gram determinant is -(1 - c)^2.
        let pts = [[0.0_f64, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let k = |a: [f64; 2], b: [f64; 2]| {
            let s = (std::f64::consts::PI * (a[0] - b[0]).hypot(a[1] - b[1])).sin();
            (-2.0 * s * s).exp()
        };
        let (ab, bc, ac) = (k(pts[0], pts[1]), k(pts[1], pts[2]), k(pts[0], pts[2]));
        let det = 1.0 + 2.0 * ab * bc * ac - ab * ab - bc * bc - ac * ac;
        assert!((det + 0.7124).abs() < 1e-3, "det = {det}");

        let kernel = |kernel| LinOp::Kernel {
            dim: DimId(0),
            kernel,
            inputs: ExprId(0),
            params: vec![ExprId(1), ExprId(2), ExprId(3)],
        };
        let positive = |_: ExprId| true;
        assert_eq!(
            kernel(GpKernel::Periodic).structural_psd(&positive),
            PsdStatus::RequiresCheck
        );
        assert_eq!(
            kernel(GpKernel::Rbf).structural_psd(&positive),
            PsdStatus::GuaranteedPsd
        );
        // Jitter does not repair an indefinite kernel, so no closure rule may upgrade it.
        let jittered = LinOp::Sum(vec![
            kernel(GpKernel::Periodic),
            LinOp::Diag {
                dim: DimId(0),
                diag: ExprId(4),
            },
        ]);
        assert_eq!(jittered.structural_psd(&positive), PsdStatus::RequiresCheck);
    }

    #[test]
    fn density_hash_covers_every_bijector_field() {
        let density = Model::new("m", None, SourceSpan::SYNTHETIC).to_constrained_density();
        let hash = |var, bijector, span| {
            density
                .clone()
                .into_unconstrained(vec![BijectorTerm {
                    var: VarId(var),
                    bijector,
                    span,
                }])
                .content_hash()
        };
        let interval = |lower, upper| BijectorKind::IntervalLogit {
            lower: ExprId(lower),
            upper: ExprId(upper),
        };
        let syn = SourceSpan::SYNTHETIC;
        let mut hashes = vec![
            hash(0, BijectorKind::Identity, syn),
            hash(1, BijectorKind::Identity, syn),
            hash(0, BijectorKind::LowerExp { lower: ExprId(0) }, syn),
            hash(0, BijectorKind::LowerExp { lower: ExprId(1) }, syn),
            hash(0, BijectorKind::UpperNegExp { upper: ExprId(0) }, syn),
            hash(0, interval(0, 1), syn),
            hash(0, interval(1, 0), syn),
        ];
        for dim in [DimId(0), DimId(1)] {
            hashes.extend(
                [
                    BijectorKind::OrderedExp { dim },
                    BijectorKind::PositiveOrdered { dim },
                    BijectorKind::Simplex { dim },
                    BijectorKind::ZeroSum { dim },
                    BijectorKind::CholCorr { dim },
                    BijectorKind::SpdChol {
                        rows: dim,
                        cols: dim,
                    },
                    BijectorKind::Spd { dim },
                    BijectorKind::UnitVector { dim },
                ]
                .map(|b| hash(0, b, syn)),
            );
        }
        hashes.push(hash(
            0,
            BijectorKind::SpdChol {
                rows: DimId(0),
                cols: DimId(1),
            },
            syn,
        ));
        hashes.push(hash(
            0,
            BijectorKind::SpdChol {
                rows: DimId(1),
                cols: DimId(0),
            },
            syn,
        ));
        for (i, a) in hashes.iter().enumerate() {
            assert!(!hashes[..i].contains(a), "bijector hash collision at {i}");
        }
        assert_eq!(
            hashes[0],
            hash(0, BijectorKind::Identity, SourceSpan::new(FileId(3), 1, 2)),
            "source spans must not enter the hash"
        );
    }
}
