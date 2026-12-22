pub const fn v06_audit_releases(compared: u64, confirmed: u64) -> u32 {
    if compared > 0 && confirmed == compared {
        1
    } else {
        0
    }
}

/// MUTANT m21: longer strides end too late, for the last one beyond the chain's end.
pub const fn v06_audit_index(k: u64, audits: u64, len: u64) -> u64 {
    if k < audits && audits <= len {
        let stride = len / audits;
        let extra = len - stride * audits;
        // The first `extra` strides are longer by one. Each position ends its stride.
        if k < extra {
            k * stride + stride + extra
        } else {
            k * stride + (stride - 1) + extra
        }
    } else {
        0
    }
}

pub const fn v06_gate_affordable(cap: u64, reserve: u64) -> u32 {
    if reserve <= cap / 10 { 1 } else { 0 }
}

pub const fn v06_remaining_evals(cap: u64, spent: u64) -> u64 {
    if spent < cap { cap - spent } else { 0 }
}
