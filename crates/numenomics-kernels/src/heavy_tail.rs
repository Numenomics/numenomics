//! Pure-integer decision kernels for Cascade's heavy-tail routing, Laplace geometry provenance,
//! frozen Student-t IMH admission and rescue scheduling, and fixed-budget annealing stages.
//!
//! Exact Rust MIR verified with Anneal (`proofs/heavy_tail`).

/// Radial-doubling heavy-tail probe predicate.
///
/// Returns `1` iff `s1` is strictly positive, `s2 >= s1`, both `s1` and `s2` are unsaturated
/// (`< u32::MAX`), `max_ratio_milli > 0`, and `s2 / s1 <= max_ratio_milli / 1000` in exact
/// integers (`s2 * 1000 <= s1 * max_ratio_milli`), else `0`.
///
/// Requiring `s2 >= s1` rejects decreasing radial scores (mode interference in mixtures), since
/// any Student-t radial score `s(r) = p r^2 / (c + r^2)` strictly increases under doubling.
/// Widening to `u64` keeps both products below `2^64`, so nothing can wrap.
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

/// Heavy-tail routing gate.
///
/// Returns `1` iff the budget is not exhausted (`exhausted == 0`), at least one hit is required
/// (`needed > 0`), the hit count is valid (`hits <= valid`), and `hits >= needed`, else `0`.
pub const fn heavy_tail_route(hits: u32, valid: u32, needed: u32, exhausted: u32) -> u32 {
    if exhausted == 0 && needed > 0 && hits <= valid && hits >= needed {
        1
    } else {
        0
    }
}

/// Strict binary provenance gate for Laplace tail geometry.
///
/// Returns `1` iff `has_laplace == 1 && factor_valid == 1`, else `0`. Any non-`1` sentinel
/// (including ELBO factors) is rejected so ELBO factors are never rescaled as Laplace.
pub const fn tail_geometry_is_laplace(has_laplace: u32, factor_valid: u32) -> u32 {
    if has_laplace == 1 && factor_valid == 1 {
        1
    } else {
        0
    }
}

/// Frozen Student-t independence Metropolis-Hastings (IMH) admission gate.
///
/// Returns `1` iff `exhausted == 0`, `min_trials > 0`, `trials >= min_trials`,
/// `accepts <= trials`, `thr_milli <= 1000`, and `accepts * 1000 >= trials * thr_milli`
/// in exact integers, else `0`.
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
        && (accepts as u64) * 1000 >= (trials as u64) * (thr_milli as u64)
    {
        1
    } else {
        0
    }
}

/// State-independent fixed-period rescue schedule.
///
/// Returns `1` iff `period > 0 && step % period == 0`, else `0`. Never due when `period == 0`.
pub const fn rescue_due(step: u32, period: u32) -> u32 {
    if period > 0 && step % period == 0 {
        1
    } else {
        0
    }
}

/// Maximum thinning factor affordable within `remaining` evaluations for `chains * draws`
/// frozen-proposal draws at per-step evaluation `cost`.
///
/// Returns the exact floor `remaining / (chains * draws * cost)` as `u32` (at least `1` when
/// affordable), or `0` if any of `chains`, `draws`, or `cost` is `0` or if
/// `chains * draws * cost > remaining`. Overflow-safe in `u64` across all `u32` inputs.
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

/// Fixed-budget monotone annealing stage index in `0..=m`, where `m = (t_max / t_int).saturating_sub(1)`.
///
/// Reaches `m` on the final full interval and returns `0` whenever `t_int == 0 || t_max == 0`.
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
