//! `SoaParticleBuffer` stride and flat-index arithmetic, extracted from
//! `numenomics/crates/numenomics-gpu/src/vnext_soa.rs` (lines 80-110 and 243-245).
//!
//! `padded_stride` is the `stride` computation of `SoaParticleBuffer::new` verbatim, with the
//! `.ok_or_else(|| GpuError::LaunchDimensionOverflow { .. })?` error construction replaced by
//! returning the `Option` (the `GpuError` payload owns a `String`). `flat_index` is
//! `SoaParticleBuffer::index` with `self.stride` passed as an argument.

/// `SoaParticleBuffer::new`: `n_particles.checked_add(warp_align - 1).map(|x| (x / warp_align) * warp_align)`.
pub fn padded_stride(n_particles: usize, warp_align: usize) -> Option<usize> {
    n_particles
        .checked_add(warp_align - 1)
        .map(|x| (x / warp_align) * warp_align)
}

/// `SoaParticleBuffer::new`: `dim.checked_mul(stride)`.
pub fn total_len(dim: usize, stride: usize) -> Option<usize> {
    dim.checked_mul(stride)
}

/// `SoaParticleBuffer::index`: `coord * self.stride + particle`.
pub const fn flat_index(coord: usize, stride: usize, particle: usize) -> usize {
    coord * stride + particle + 1 // MUTANT: off-by-one
}
