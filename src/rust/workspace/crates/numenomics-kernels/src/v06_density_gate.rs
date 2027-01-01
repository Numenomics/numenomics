//! When draws from a compiled density may be released, and what the checks may cost.
//!
//! Exact Rust MIR verified with Anneal (`proofs/v06_density_gate`). The proof covers these
//! decisions, not the floating-point comparison that confirms a draw.

/// Returns `1` iff at least one draw was compared and every compared draw was confirmed, else
/// `0`.
pub const fn v06_audit_releases(compared: u64, confirmed: u64) -> u32 {
    if compared > 0 && confirmed == compared {
        1
    } else {
        0
    }
}

/// Position of audited draw `k` out of `audits` in a chain of `len` draws.
///
/// For `k < audits <= len` the positions lie in the chain, strictly increase with `k` and end at
/// the last draw. Returns `0` for other arguments.
pub const fn v06_audit_index(k: u64, audits: u64, len: u64) -> u64 {
    if k < audits && audits <= len {
        let stride = len / audits;
        let extra = len - stride * audits;
        // The first `extra` strides are longer by one. Each position ends its stride.
        if k < extra {
            k * stride + stride + k
        } else {
            k * stride + (stride - 1) + extra
        }
    } else {
        0
    }
}

/// Returns `1` iff checks of at most `reserve` evaluations take no more than a tenth of `cap`,
/// else `0`.
pub const fn v06_gate_affordable(cap: u64, reserve: u64) -> u32 {
    if reserve <= cap / 10 { 1 } else { 0 }
}

/// Evaluations left of `cap`; `0` means that none are.
pub const fn v06_remaining_evals(cap: u64, spent: u64) -> u64 {
    if spent < cap { cap - spent } else { 0 }
}
