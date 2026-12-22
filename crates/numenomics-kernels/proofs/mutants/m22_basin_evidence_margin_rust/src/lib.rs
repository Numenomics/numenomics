/// MUTANT m20: ignores the error margin, so that a gap within the noise of the estimates
/// excludes a basin.
pub const fn basin_evidence_excludes(gap: u32, _margin: u32, threshold: u32) -> u32 {
    if gap > threshold && gap - threshold > 0 {
        1
    } else {
        0
    }
}
