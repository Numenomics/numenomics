// Extracted from numenomics-cascade/src/cascade/plan.rs. Only visibility changes for DEO.
pub fn deo_edge_tries(completed_rounds: usize, start_parity: usize, edge: usize) -> usize {
    if (edge & 1) == (start_parity & 1) {
        completed_rounds.div_ceil(2)
    } else {
        completed_rounds / 2
    }
}

// Replace ctx.chains() with its value.
pub fn downstream_discovery_reserve(chains: usize) -> u64 {
    300 + 32 * chains as u64
}

// The non-full branch of discover_on, before the allowance < 32 gate.
pub fn stage0_fallback_allowance(warm_left: u64, reserve: u64) -> u64 {
    let avail = warm_left.saturating_sub(reserve);
    32.min(avail)
}

// numenomics-algo/src/nuts.rs, poll_stop with the callback observation as input.
pub fn poll_stop_step(mut stop_latched: bool, polled: bool) -> bool {
    if !stop_latched && polled {
        stop_latched = true;
    }
    stop_latched
}
