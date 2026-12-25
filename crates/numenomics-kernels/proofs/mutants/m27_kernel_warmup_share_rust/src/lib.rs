pub const fn v06_search_share(window: u64, left: u64) -> u64 {
    let most = left - 2 * (left / 5);
    if window < most { window } else { most }
}

/// MUTANT m27: a search that used up the window leaves the kernel nothing.
pub const fn v06_kernel_warmup_share(window: u64, left: u64) -> u64 {
    let floor = 2 * (left / 5);
    if window > left {
        left
    } else if window > 0 && window <= floor {
        floor
    } else {
        window
    }
}
