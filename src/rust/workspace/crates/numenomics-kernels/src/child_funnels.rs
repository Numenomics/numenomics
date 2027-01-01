//! What a search for funnel children may cost, and when the transport that it found is installed.
//!
//! Exact Rust MIR verified with Anneal (`proofs/child_funnels`). The proof covers these decisions,
//! not the floating-point fit whose errors they compare. That the transport keeps the posterior
//! whatever was fitted is proven in Lean (`Cascade.Transforms.ChildFunnels`).

/// Gradients that central differences in `directions` directions take at each of `points` points,
/// one at the point itself included.
///
/// Returns `u64::MAX`, which no budget affords, if an argument exceeds `2^20`.
pub const fn v06_probe_evals(points: u64, directions: u64) -> u64 {
    if points <= 1_048_576 && directions <= 1_048_576 {
        points * (2 * directions + 1)
    } else {
        u64::MAX
    }
}

/// Returns `1` iff a fit of `cost` gradients takes no more than a quarter of the `left` ones,
/// else `0`.
pub const fn v06_child_fit_affordable(left: u64, cost: u64) -> u32 {
    if cost <= left / 4 { 1 } else { 0 }
}

/// Returns `1` iff a transport of `children` out of `dim` coordinates is installed, else `0`.
///
/// At least one coordinate has to be a child and one a driver, and at points that the fit did not
/// see, the spread of the log-scales has to fall from `before` to at most half of that.
pub const fn v06_child_funnels_admit(children: u64, dim: u64, before: u64, after: u64) -> u32 {
    if children > 0 && children < dim && after <= before / 2 {
        1
    } else {
        0
    }
}

/// Returns `1` iff `children * (spread / 1000)^2 >= 1`, where `spread` is the standard deviation of
/// the log-scales in thousandths, else `0`. Only then may undoing them gain more than the change of
/// coordinates costs.
///
/// Returns `0` if an argument exceeds `2^20`.
pub const fn v06_child_funnels_worthwhile(children: u64, spread: u64) -> u32 {
    if children <= 1_048_576 && spread <= 1_048_576 && children * (spread * spread) >= 1_000_000 {
        1
    } else {
        0
    }
}
