/// Evidence-based exclusion of a posterior basin during warmup.
///
/// All arguments are milli-nats: `gap` is how far the log mass of the basin is measured to lie
/// below that of the whole posterior, `margin` bounds the error of that gap, and `threshold` is
/// the true gap beyond which a basin is negligible. If `gap` is taken between an upper and a lower
/// bound, only their rounding is left for `margin`.
///
/// Returns `1` iff `gap > threshold + margin` in exact integers, else `0`. If the error of
/// `gap` is at most `margin`, a `1` therefore implies that the true gap exceeds `threshold`.
///
/// The subtraction only runs once `gap > threshold`, so nothing can wrap: saturated inputs
/// (`u32::MAX`) for a gap or a margin are safe.
pub const fn basin_evidence_excludes(gap: u32, margin: u32, threshold: u32) -> u32 {
    if gap > threshold && gap - threshold > margin {
        1
    } else {
        0
    }
}
