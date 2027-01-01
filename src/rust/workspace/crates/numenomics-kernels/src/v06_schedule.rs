/// Caps WALNUTS micro-step halvings strictly to prevent `k_max = 8` (766-eval/leaf) blowups.
///
/// Ceiling is `5` if `late_divs > 0`, else `4` if `uneven_depth != 0`, else `3`.
/// Returns `min(requested, ceiling)`.
pub const fn v06_effective_halving_cap(requested: u32, late_divs: u32, uneven_depth: u32) -> u32 {
    let ceiling = if late_divs > 0 {
        5
    } else if uneven_depth != 0 {
        4
    } else {
        3
    };
    if requested < ceiling {
        requested
    } else {
        ceiling
    }
}

/// Sample-size-aware DPLR rank cap eliminating the `d > 64` diagonal cliff.
///
/// Returns `0` if `dim < 4 || n_samples < 32 || max_rank == 0`.
/// Otherwise returns `min(max_rank, min(dim / 2, n_samples / 8))`.
pub const fn v06_dplr_rank_budget(dim: u32, n_samples: u32, max_rank: u32) -> u32 {
    if dim < 4 || n_samples < 32 || max_rank == 0 {
        0
    } else {
        let dim_cap = dim / 2;
        let sample_cap = n_samples / 8;
        let cap = if dim_cap < sample_cap {
            dim_cap
        } else {
            sample_cap
        };
        if max_rank < cap { max_rank } else { cap }
    }
}

/// Monotonic 4-stage warmup boundary partitioning `0..n_warmup`.
///
/// With `q = n_warmup / 8`:
/// - `stage_idx == 0`: `q`
/// - `stage_idx == 1`: `3 * q` (computed as `q + q + q`, overflow-free for all `u32`)
/// - `stage_idx == 2`: `n_warmup - n_warmup / 4`
/// - `stage_idx >= 3`: `n_warmup`
///
/// Guarantees `0 <= s0 <= s1 <= s2 <= s3 == n_warmup` for every `n_warmup: u32`.
pub const fn v06_warmup_stage_end(n_warmup: u32, stage_idx: u32) -> u32 {
    if stage_idx == 0 {
        n_warmup / 8
    } else if stage_idx == 1 {
        let q = n_warmup / 8;
        q + q + q
    } else if stage_idx == 2 {
        n_warmup - (n_warmup / 4)
    } else {
        n_warmup
    }
}

/// Deterministic warmup-only dead-trap ELBO dominance predicate.
///
/// Returns `1` iff
/// `has_healthy_donor != 0 && threshold_milli_nats > 0 && gap_milli_nats > threshold_milli_nats`,
/// else `0`.
pub const fn v06_basin_elbo_dominates(
    gap_milli_nats: i64,
    threshold_milli_nats: i64,
    has_healthy_donor: u32,
) -> u32 {
    if has_healthy_donor != 0 && threshold_milli_nats > 0 && gap_milli_nats > threshold_milli_nats {
        1
    } else {
        0
    }
}

/// Divergence escalation predicate for the expensive WALNUTS policy.
///
/// Returns `1` iff `divergences >= 3`, or `divergences > 0` and the divergence rate
/// `divergences / transitions` is at least 1% (`divergences * 100 >= transitions`), else `0`.
/// One stray warmup divergence in several hundred transitions therefore does not escalate,
/// while a persistent rate does.
///
/// The product is evaluated only for `divergences < 3`, so it cannot overflow `u32`.
pub const fn v06_divergences_escalate(divergences: u32, transitions: u32) -> u32 {
    if divergences >= 3 || (divergences > 0 && divergences * 100 >= transitions) {
        1
    } else {
        0
    }
}

/// Strict smooth early-warmup exit gate (e.g. at 256 steps).
///
/// Returns `1` iff ALL 5 smoothness conditions equal `1` AND `late_divs == 0`, else `0`.
pub const fn v06_early_warmup_exit(
    metric_stable: u32,
    eps_aligned: u32,
    no_energy_spikes: u32,
    no_funnel_accepted: u32,
    rhat_clean: u32,
    late_divs: u32,
) -> u32 {
    if metric_stable == 1
        && eps_aligned == 1
        && no_energy_spikes == 1
        && no_funnel_accepted == 1
        && rhat_clean == 1
        && late_divs == 0
    {
        1
    } else {
        0
    }
}

/// Evidence-gated WALNUTS disable predicate on verified smooth targets.
///
/// Returns `1` iff all 4 roughness flags equal `0` AND `max_energy_tail_ok == 1`, else `0`.
pub const fn v06_walnuts_smooth_disable(
    stage2_rough: u32,
    stage3_rough: u32,
    late_divs: u32,
    uneven_depth: u32,
    max_energy_tail_ok: u32,
) -> u32 {
    if stage2_rough == 0
        && stage3_rough == 0
        && late_divs == 0
        && uneven_depth == 0
        && max_energy_tail_ok == 1
    {
        1
    } else {
        0
    }
}

/// High-dimensional adaptive production tree-depth cap (`7`, `8`, or `10`).
///
/// For `dim <= 200`, or when Stage 2 did not saturate deep trees (`s2_saturated == 0`), or when
/// Stage 2 mixing was not clean (`s2_mix_clean == 0`), always returns `10` so low/medium-D
/// targets and hard/slow-mixing high-D targets retain full depth-10 trajectories.
///
/// When `dim > 200`, `s2_saturated == 1`, and `s2_mix_clean == 1`:
/// - Returns `7` (`<= 127` leaps) iff Stage 3 (run at depth 7 under the frozen metric) achieved
///   clean R-hat (`s3_rhat_clean == 1`), healthy bulk ESS (`s3_ess_ok == 1`), zero persistent
///   roughness (`stage3_rough == 0`), and balanced chain depths (`uneven_depth == 0`).
/// - Returns `8` (`<= 255` leaps) iff Stage 3 achieved clean R-hat (`s3_rhat_clean == 1`) and
///   `stage3_rough == 0` while `s3_ess_ok != 1 || uneven_depth != 0`.
/// - Otherwise returns `10` so poor Stage-3 mixing at depth 7 escalates back to full depth 10.
pub const fn v06_production_max_tree_depth(
    dim: u32,
    s2_saturated: u32,
    s2_mix_clean: u32,
    s3_rhat_clean: u32,
    s3_ess_ok: u32,
    stage3_rough: u32,
    uneven_depth: u32,
) -> u32 {
    if dim > 200
        && s2_saturated == 1
        && s2_mix_clean == 1
        && s3_rhat_clean == 1
        && stage3_rough == 0
    {
        if s3_ess_ok == 1 && uneven_depth == 0 {
            7
        } else {
            8
        }
    } else {
        10
    }
}
