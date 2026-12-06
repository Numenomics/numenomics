//! Layer 2c (`numenomics-gpu`): GPU compute backend abstractions, ADR-0002 CUDA/WGPU
//! precision guards, Paper 02 (Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC),
//! and Paper 11 (Speculative Parallel-in-Time Exact HMC).

pub mod device;
pub mod spatial_jit_km;
pub mod speculative_hmc;
