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
        if max_rank < cap {
            max_rank
        } else {
            cap
        }
    }
}

/// MUTANT m14: stage 2 adds `n_warmup / 4` instead of subtracting it, exceeding `n_warmup`
/// and breaking monotonicity `s2 <= s3`.
pub const fn v06_warmup_stage_end(n_warmup: u32, stage_idx: u32) -> u32 {
    if stage_idx == 0 {
        n_warmup / 8
    } else if stage_idx == 1 {
        let q = n_warmup / 8;
        q + q + q
    } else if stage_idx == 2 {
        n_warmup + (n_warmup / 4)
    } else {
        n_warmup
    }
}

pub const fn v06_basin_elbo_dominates(
    gap_milli_nats: i64,
    threshold_milli_nats: i64,
    has_healthy_donor: u32,
) -> u32 {
    if has_healthy_donor != 0
        && threshold_milli_nats > 0
        && gap_milli_nats > threshold_milli_nats
    {
        1
    } else {
        0
    }
}

pub const fn v06_divergences_escalate(divergences: u32, transitions: u32) -> u32 {
    if divergences >= 3 || (divergences > 0 && divergences * 100 >= transitions) {
        1
    } else {
        0
    }
}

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
