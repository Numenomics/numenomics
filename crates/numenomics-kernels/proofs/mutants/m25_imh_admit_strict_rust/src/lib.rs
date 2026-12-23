pub const fn radial_doubling_is_tail(s1: u32, s2: u32, max_ratio_milli: u32) -> u32 {
    if s1 > 0
        && s2 >= s1
        && s1 < u32::MAX
        && s2 < u32::MAX
        && max_ratio_milli > 0
        && (s2 as u64) * 1000 <= (s1 as u64) * (max_ratio_milli as u64)
    {
        1
    } else {
        0
    }
}

pub const fn heavy_tail_route(hits: u32, valid: u32, needed: u32, exhausted: u32) -> u32 {
    if exhausted == 0 && needed > 0 && hits <= valid && hits >= needed {
        1
    } else {
        0
    }
}

pub const fn tail_geometry_is_laplace(has_laplace: u32, factor_valid: u32) -> u32 {
    if has_laplace == 1 && factor_valid == 1 {
        1
    } else {
        0
    }
}

/// MUTANT m25: flips `>=` to `>` on the acceptance-rate threshold in `imh_admit`,
/// rejecting boundary acceptance rates that exactly meet `thr_milli / 1000`.
pub const fn imh_admit(
    accepts: u32,
    trials: u32,
    min_trials: u32,
    thr_milli: u32,
    exhausted: u32,
) -> u32 {
    if exhausted == 0
        && min_trials > 0
        && trials >= min_trials
        && accepts <= trials
        && thr_milli <= 1000
        && (accepts as u64) * 1000 > (trials as u64) * (thr_milli as u64)
    {
        1
    } else {
        0
    }
}

pub const fn rescue_due(step: u32, period: u32) -> u32 {
    if period > 0 && step % period == 0 {
        1
    } else {
        0
    }
}

pub const fn frozen_thin(remaining: u32, chains: u32, draws: u32, cost: u32) -> u32 {
    if chains == 0 || draws == 0 || cost == 0 {
        0
    } else {
        let rem = remaining as u64;
        let cd = (chains as u64) * (draws as u64);
        if cd > rem {
            0
        } else {
            let denom = cd * (cost as u64);
            if denom > rem { 0 } else { (rem / denom) as u32 }
        }
    }
}

pub const fn anneal_stage(step: u32, t_int: u32, t_max: u32) -> u32 {
    if t_int == 0 || t_max == 0 {
        0
    } else {
        let intervals = t_max / t_int;
        if intervals <= 1 {
            0
        } else {
            let max_stage = intervals - 1;
            let raw = step / t_int;
            if raw < max_stage { raw } else { max_stage }
        }
    }
}
