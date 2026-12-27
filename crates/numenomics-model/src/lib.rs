//! Clean-slate `ModelGraph` v2 IR for the Numenomics PPL (RFC-000).
//!
//! This crate owns the Level 1 (`Model`) and Level 2 (`Density<Frame>`) IR,
//! structured `LinOp`/`LogQuad` normal form, `Rewrite<A, B>` proof-carrying
//! certificates, canonical SHA-256 IR hashing, and the Pass 0 static
//! dim/stage/support checker.

pub mod check;
pub mod expr;
pub mod factor;
pub mod hash;
pub mod model;
pub mod outcome;
pub mod rewrite;
pub mod span;
pub mod types;

pub use check::{CheckError, CheckErrorKind, CheckedModel, check_model};
pub use expr::{
    Atom, ExprKind, ExprNode, ExprStore, GpKernel, LinOp, Literal, MapOp, ODE_BDF_TWO_POOL,
    ODE_BDF_USER_PREFIX, ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM, ODE_RK45_SIR,
    ODE_RK45_USER_PREFIX, PsdStatus, ReduceOp, ScanOutput, VEC_LIKE_KERNEL, is_ode_kernel,
    parse_user_ode_kernel,
};
pub use factor::{
    BijectorKind, BijectorTerm, Bounds, DistFamily, DistModifier, Factor, FactorKind, FactorRole,
};
pub use hash::{CanonicalEncoder, ContentHash};
pub use model::{
    Constrained, Density, EmitDecl, Frame, Model, Unconstrained, UserOdeDef, VarDecl, VarKind,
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
}
