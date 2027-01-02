//! PPL-agnostic [`ModelGraph`] intermediate representation with structural funnel
//! extraction, certified Schur elimination blocks (Astra §2.1), and zero-allocation
//! reverse-mode evaluation of scalar expressions.

mod ess_asis;
mod expr;
mod funnel;
mod gp;
mod model;
mod scalar_expr;
mod schur;
mod specs;
#[cfg(test)]
mod tests;
mod woodbury;

pub use ess_asis::{
    EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec, EssAsisPriorParam, EssAsisProvenance,
};
pub use model::ModelGraph;
pub use scalar_expr::{
    CompiledScalarExpr, StructuralFunnelEdge, TapeScratch, apply_funnel_forward,
    apply_funnel_inverse, apply_funnel_vjp, apply_funnel_vjp_with_mask,
};
pub use schur::verify_cpr_coloring;
pub use specs::{
    Bym2GuardedTransportSpec, Bym2LikelihoodSpec, CertifiedSchurBlock, DensityAuditProvenance,
    SvLatentParam, SvTridiagTransportSpec, SymbolicQuadFactor, SymbolicSparsePrec,
    UncollapsedGpSpec, WoodburyLinearBlock,
};
