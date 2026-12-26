//! Overflow-free dimension and warmup-budget admission gates for Cascade v0.8.
//!
//! Exact Rust MIR verified with Anneal (`proofs/v08_envelope`). Mathematical soundness is
//! established in Lean (`Cascade.Transforms.CascadeV08EnvelopeAndSymBlock`).

/// Returns `1` iff exact-Hessian `RowMhmc` whitening is within the dimension envelope
/// (`1 <= dim <= max_dim`) and the finite-difference Hessian + Newton-step budget
/// (`2 * dim + 128 <= warm_left`) fits without overflow, else `0`.
///
/// Computed as `warm_left >= 128 && dim <= (warm_left - 128) / 2`, which is mathematically
/// equivalent to `2 * dim + 128 <= warm_left` over `ℕ` and cannot overflow for any `u64` inputs.
pub const fn v06_row_exact_hessian_affordable(dim: u64, warm_left: u64, max_dim: u64) -> u32 {
    if dim >= 1 && dim <= max_dim && warm_left >= 128 && dim <= (warm_left - 128) / 2 {
        1
    } else {
        0
    }
}

/// Returns `1` iff black-box `CondGaussianTransport` discovery (`2 <= dim <= 256`) fits
/// within a quarter of the remaining warmup budget (`80 + 6 * dim <= warm_left / 4`), else `0`.
///
/// Overflow-free for all `u64` inputs because `dim <= 256` bounds `80 + 6 * dim <= 1616`.
pub const fn v06_cond_gauss_affordable(dim: u64, warm_left: u64) -> u32 {
    if dim >= 2 && dim <= 256 && 80 + 6 * dim <= warm_left / 4 {
        1
    } else {
        0
    }
}
