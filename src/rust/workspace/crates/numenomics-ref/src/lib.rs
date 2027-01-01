//! Zero-shared-kernel Reference Interpreter for `ModelGraph` v2 (RFC-000 Layer E).
//!
//! Directly interprets `numenomics_model::Model` semantics without sharing any
//! kernels, AD tapes, or linear-algebra routines with `numenomics-ir`,
//! `numenomics-kernels`, or `faer`.

#![forbid(unsafe_code)]

pub mod env;
pub mod eval;
pub mod math;
pub mod ode;
pub mod tensor;

pub use env::{DataEnv, ParamEnv};
pub use eval::{BoundRefEvaluator, EvalContext, RefInterpreter};
pub use tensor::{Scalar, Tensor};
