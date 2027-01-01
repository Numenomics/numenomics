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

/// Exact 24-bit odd integer numerator `2 * (w / 512) + 1` in `[1, 2^24 - 1]` for the 23-bit
/// midpoint open-interval uniform map `u = ((w >> 9) + 0.5) * 2^-23 = num * 2^-24`.
///
/// Because `num` is odd and at most `2^24 - 1`, `num as f32` is exact in IEEE-754 binary32 and
/// `num as f32 * 2^-24` lies strictly in `(0, 1)` without rounding to `1.0f32`.
pub const fn midpoint_uniform23_numerator(w: u32) -> u32 {
    (w >> 9_u32) * 2 + 1
}
