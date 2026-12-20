//! Anneal-verified discrete scalar kernels for `DeFinettiEpistemicPFN`.
//!
//! Re-exported directly into `numenomics-sbi` as `pfn_kernels` and verified
//! against [`proofs/pfn/Spec.lean`](../proofs/pfn/Spec.lean).

/// True iff `(row, key)` is a legal context cross-attention edge under split `0 < c < n`.
pub fn context_key(row: u64, key: u64, c: u64, n: u64) -> bool {
    c != 0 && c < n && row < n && key < c
}

/// True iff adjacent raw dyadic CDF endpoints `(lo, hi)` at cell `i < k <= 2^24` satisfy
/// monotonicity and exact `0` / `2^24` boundary sentinels.
pub fn prefix_step(i: u64, k: u64, lo: u64, hi: u64) -> bool {
    i < k
        && k <= 16_777_216
        && lo <= hi
        && hi <= 16_777_216
        && (i != 0 || lo == 0)
        && (i + 1 != k || hi == 16_777_216)
}

/// Dyadic strictly-increasing cell anchor `A_i = i + (((2^24 - k) * c) >> 24)`,
/// returning sentinel `2^24 + 1` on out-of-domain inputs.
pub fn positive_endpoint(i: u64, k: u64, c: u64) -> u64 {
    if k != 0 && k <= 16_777_216 && i <= k && c <= 16_777_216 {
        i + (((16_777_216 - k) * c) >> 24)
    } else {
        16_777_217
    }
}

/// Positive cell ticket count `hi - lo` when `lo < hi <= 2^24`, else `0`.
pub fn mass_delta(lo: u64, hi: u64) -> u64 {
    if lo < hi && hi <= 16_777_216 {
        hi - lo
    } else {
        0
    }
}

/// True iff ticket `t` lies in half-open cell interval `[lo, hi)` with `hi <= 2^24`.
pub fn owns_ticket(lo: u64, hi: u64, t: u64) -> bool {
    lo <= t && t < hi && hi <= 16_777_216
}

/// Finite-sample exchangeable split-conformal order-statistic rank
/// `k = (n + 1) - (((n + 1) * a) >> 24)` for `0 < n < 2^32` and dyadic `alpha = a / 2^24`.
pub fn conformal_rank(n: u64, a: u64) -> u64 {
    if n != 0 && n < 4_294_967_296 && a != 0 && a < 16_777_216 {
        (n + 1) - (((n + 1) * a) >> 24)
    } else {
        0
    }
}

/// Scaled single-bin L1 residual `|s * n - q * z|` for `0 < z, s <= 2^24`, `n <= z`, `q <= s`,
/// returning sentinel `2 * 2^48 + 1` (`562_949_953_421_313`) on out-of-domain inputs.
pub fn tv_term(n: u64, q: u64, z: u64, s: u64) -> u64 {
    if z != 0 && z <= 16_777_216 && s != 0 && s <= 16_777_216 && n <= z && q <= s {
        let x = s * n;
        let y = q * z;
        if x < y { y - x } else { x - y }
    } else {
        562_949_953_421_313
    }
}

/// Exact division-free Total Variation certificate acceptance predicate
/// `b * d <= 2 * a * s * z` certifying `TV(N / Z, Q / S) <= a / b`.
pub fn tv_accept(d: u64, z: u64, s: u64, a: u64, b: u64) -> bool {
    z != 0
        && z <= 16_777_216
        && s != 0
        && s <= 16_777_216
        && b != 0
        && b <= 32_767
        && a <= b
        && d <= 562_949_953_421_312
        && b * d <= 2 * a * s * z
}
