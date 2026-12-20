//! Mutant m8: `total_len` calls `checked_add` instead of `checked_mul`.

pub fn padded_stride(n_particles: usize, warp_align: usize) -> Option<usize> {
    if warp_align == 0 {
        return None;
    }
    match n_particles.checked_add(warp_align - 1) {
        Some(x) => Some((x / warp_align) * warp_align),
        None => None,
    }
}

pub fn total_len(dim: usize, stride: usize) -> Option<usize> {
    dim.checked_add(stride) // MUTANT
}

pub const fn flat_index(coord: usize, stride: usize, particle: usize) -> usize {
    coord * stride + particle
}
