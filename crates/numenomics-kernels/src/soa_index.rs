//! `SoaParticleBuffer` stride and flat-index arithmetic, extracted from
//! `numenomics/crates/numenomics-gpu/src/vnext_soa.rs` (lines 80-110 and 243-245).
//!
//! `padded_stride` is the `stride` computation of `SoaParticleBuffer::new`, with the
//! `.ok_or_else(|| GpuError::LaunchDimensionOverflow { .. })?` error construction replaced by
//! returning the `Option` (the `GpuError` payload owns a `String`), an explicit `warp_align == 0`
//! guard returning `None` (making the function total without the caller's precondition check),
//! and `.map(...)` written as an explicit `match` (closures escaping into `Option::map` are
//! outside Anneal's capture fragment). `flat_index` is `SoaParticleBuffer::index` with
//! `self.stride` passed as an argument.

/// `SoaParticleBuffer::new`: `n_particles.checked_add(warp_align - 1).map(|x| (x / warp_align) * warp_align)`,
/// returning `None` when `warp_align == 0` or when `n_particles + (warp_align - 1)` overflows `usize`.
#[allow(clippy::manual_map)] // Explicit match required by Anneal's MIR capture fragment.
pub fn padded_stride(n_particles: usize, warp_align: usize) -> Option<usize> {
    if warp_align == 0 {
        return None;
    }
    match n_particles.checked_add(warp_align - 1) {
        Some(x) => Some((x / warp_align) * warp_align),
        None => None,
    }
}

/// `SoaParticleBuffer::new`: `dim.checked_mul(stride)`.
pub fn total_len(dim: usize, stride: usize) -> Option<usize> {
    dim.checked_mul(stride)
}

/// `SoaParticleBuffer::index`: `coord * self.stride + particle`.
pub const fn flat_index(coord: usize, stride: usize, particle: usize) -> usize {
    coord * stride + particle
}
