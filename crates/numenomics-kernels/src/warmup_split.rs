//! How the search for basins and the warmup of the kernel share a budget.
//!
//! Amounts are in any one unit: microseconds, or evaluations. `window` is what is left of the
//! warmup, `left` what is left of the run.
//!
//! Exact Rust MIR verified with Anneal (`proofs/warmup_split`).

/// Most that the search may spend: the rest of the warmup window, but never so much that less than
/// two fifths of the run (rounded down to a multiple of two) are left.
pub const fn v06_search_share(window: u64, left: u64) -> u64 {
    let most = left - 2 * (left / 5);
    if window < most { window } else { most }
}

/// What the kernel may spend on its warmup, once the search is over: the rest of the warmup window,
/// and at least two fifths of what is left of the run, even if the search used up the window.
///
/// Never more than `left`, and `0` only if `left < 5` and the window is empty.
pub const fn v06_kernel_warmup_share(window: u64, left: u64) -> u64 {
    let floor = 2 * (left / 5);
    if window > left {
        left
    } else if window > floor {
        window
    } else {
        floor
    }
}
