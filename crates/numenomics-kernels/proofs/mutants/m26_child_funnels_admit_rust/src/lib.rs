pub const fn v06_probe_evals(points: u64, directions: u64) -> u64 {
    if points <= 1_048_576 && directions <= 1_048_576 {
        points * (2 * directions + 1)
    } else {
        u64::MAX
    }
}

pub const fn v06_child_fit_affordable(left: u64, cost: u64) -> u32 {
    if cost <= left / 4 { 1 } else { 0 }
}

/// MUTANT m26: installs a transport that does not halve the spread of the scales.
pub const fn v06_child_funnels_admit(children: u64, dim: u64, before: u64, after: u64) -> u32 {
    if children > 0 && children < dim && after <= before {
        1
    } else {
        0
    }
}

pub const fn v06_child_funnels_worthwhile(children: u64, spread: u64) -> u32 {
    if children <= 1_048_576 && spread <= 1_048_576 && children * (spread * spread) >= 1_000_000 {
        1
    } else {
        0
    }
}
