// Extracted verbatim from numenomics-algo/src/nuts.rs.
pub fn walnuts_cap_halvings(max_halvings: u8) -> u8 {
    max_halvings.min(10)
}

// Extracted verbatim from numenomics-algo/src/nuts.rs.
pub fn walnuts_dyadic_steps(k: u8) -> u32 {
    1_u32 << k
}

// Extracted verbatim from numenomics-cascade/src/cascade/plan.rs.
pub fn fold_inside_step(inside: bool, below_low: bool, above_high: bool) -> bool {
    if below_low {
        false
    } else if !inside && above_high {
        true
    } else {
        inside
    }
}

// Extracted verbatim from numenomics-cascade/src/cascade/plan.rs.
pub fn fold_peaks_step(peaks: usize, inside: bool, below_low: bool, above_high: bool) -> usize {
    if !below_low && !inside && above_high {
        peaks + 1
    } else {
        peaks
    }
}
