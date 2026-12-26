//! Order statistics of plain slices. This module holds the only implementation of each.

/// The two middle order statistics `(lo, hi)` of `v`: elements `(n - 1) / 2` and `n / 2` in
/// ascending order, so `lo == hi` for odd `n`. Reorders `v`, in linear time.
///
/// `None` if `v` is empty or contains NaN, which has no place in the order. A caller that wants
/// to skip bad values has to filter them, and one that has a default has to name it. Infinite
/// values are ordinary elements.
#[must_use]
pub fn median_pair(v: &mut [f64]) -> Option<(f64, f64)> {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return None;
    }
    let odd = v.len() % 2 == 1;
    let (_, &mut lo, above) = v.select_nth_unstable_by((v.len() - 1) / 2, f64::total_cmp);
    if odd {
        return Some((lo, lo));
    }
    // For even `n` the next order statistic is the least element above.
    let hi = above.iter().copied().fold(f64::INFINITY, f64::min);
    Some((lo, hi))
}

/// Median of `v`: the middle element, or the midpoint of the two middle ones. Reorders `v`.
///
/// Exact for odd `n`, else rounded once and safe from overflow. `None` as for [`median_pair`].
/// NaN only if the two middle elements are `-inf` and `+inf`.
#[must_use]
pub fn median(v: &mut [f64]) -> Option<f64> {
    median_pair(v).map(|(lo, hi)| f64::midpoint(lo, hi))
}

/// Lower median of `v`: element `(n - 1) / 2` in ascending order. Reorders `v`.
///
/// Always an element of `v`, unlike [`median`], from which it differs only for even `n`.
/// `None` as for [`median_pair`].
#[must_use]
pub fn lower_median(v: &mut [f64]) -> Option<f64> {
    median_pair(v).map(|(lo, _)| lo)
}

/// Quantile `p` of ascending `sorted`, by linear interpolation at the position `p (n - 1)`
/// (type 7 of Hyndman and Fan, the default of R and `NumPy`).
///
/// `p` is clamped to `[0, 1]`. The result lies between its two neighbours, and is exactly the
/// element where the position is a whole number, so an infinite neighbour does no harm.
///
/// NaN if `sorted` is empty or `p` is NaN.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let Some(last) = sorted.len().checked_sub(1) else {
        return f64::NAN;
    };
    if p.is_nan() {
        return f64::NAN;
    }
    let position = p.clamp(0.0, 1.0) * last as f64;
    let below = (position as usize).min(last);
    let weight = position - below as f64;
    if weight == 0.0 || sorted[below] == sorted[below + 1] {
        return sorted[below];
    }
    sorted[below] * (1.0 - weight) + sorted[below + 1] * weight
}
