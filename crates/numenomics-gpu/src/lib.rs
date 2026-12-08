//! Layer 2c (`numenomics-gpu`): vendor-neutral Vulkan (`wgpu`) compute backend abstractions,
//! ADR-0002 Vulkan/WebGPU precision guards, Vulkan `SHADER_F64` batched GPU cascade,
//! Paper 02 (Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC), and Paper 11
//! (Speculative Parallel-in-Time Exact HMC).

pub mod cascade_vulkan;
pub mod device;
pub mod spatial_jit_km;
pub mod speculative_hmc;
pub mod vnext_soa;
