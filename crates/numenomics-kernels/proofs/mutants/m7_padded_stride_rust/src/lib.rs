//! Mutant m7: `padded_stride` adds `warp_align` instead of `warp_align - 1`.

pub fn padded_stride(n_particles: usize, warp_align: usize) -> Option<usize> {
    if warp_align == 0 {
        return None;
    }
    match n_particles.checked_add(warp_align) { // MUTANT
        Some(x) => Some((x / warp_align) * warp_align),
        None => None,
    }
}

pub fn total_len(dim: usize, stride: usize) -> Option<usize> {
    dim.checked_mul(stride)
}

pub const fn flat_index(coord: usize, stride: usize, particle: usize) -> usize {
    coord * stride + particle
}
