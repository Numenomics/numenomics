//! Batched straight-line programs: the shared engine of [`CompiledDensity`] and [`ExprBatch`].
//!
//! Expressions of a statistical model repeat the same few operations over plates. A
//! [`Program`] therefore groups equal operations of a hash-consed tape into batches and
//! orders each batch so that its operands are contiguous ranges or one repeated value wherever
//! possible ([`Index`]); those run as plain vector loops, and only the rest gathers and
//! scatters. Matrix operations are single [`ArrayMap`] calls, and stretches with nothing to
//! batch (recurrences over time) run as a list of scalar [`Step`]s.
//!
//! [`CompiledDensity`]: crate::CompiledDensity

mod hmm;
mod hvp;
mod plate_batch;
mod predictors;

pub(crate) use hvp::HvpScratch;

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use numenomics_core::vmath::{self, Operand};

use crate::array_map::{ArrayMap, CmpOp, CondBranch};
use crate::graph::expr::{apply_bin, apply_un, bin_derivatives, un_derivative};
use crate::graph::{BinOp, Expr, LocalTape, TNode, UnOp};
use crate::model_graph::CompiledScalarExpr;

/// Shortest stretch of contiguous or repeated operands that is run as its own batch.
const MIN_STRETCH: usize = 16;

/// Cold subnormal tail fixup for `softplus` when any element satisfies `x < -700`.
#[cold]
#[inline(never)]
fn softplus_subnormal_fixup(a: &[f64], out: &mut [f64], sig: &mut [f64]) {
    let n = a.len().min(out.len()).min(sig.len());
    for i in 0..n {
        let xi = a[i];
        if xi < -700.0 {
            let (v, d) = numenomics_core::special::softplus_and_sigmoid(xi);
            out[i] = v;
            sig[i] = d;
        }
    }
}

/// Batched `softplus` + `sigmoid` derivative that preserves subnormal outputs below
/// `vmath::EXP_MIN` (`-708`), matching `special::softplus_and_sigmoid` and `RefInterpreter`.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn softplus_with_subnormal_tail<const FMA: bool>(
    a: &[f64],
    out: &mut [f64],
    sig: &mut [f64],
) {
    vmath::softplus_inlined::<FMA>(a, out, sig);
    let n = a.len().min(out.len()).min(sig.len());
    let mut any_tail = false;
    for &xi in &a[..n] {
        if xi < -700.0 {
            any_tail = true;
            break;
        }
    }
    if any_tail {
        softplus_subnormal_fixup(a, out, sig);
    }
}

/// Cold subnormal tail fixup for `sigmoid` when any element satisfies `x < -700`.
#[cold]
#[inline(never)]
fn sigmoid_subnormal_fixup(a: &[f64], out: &mut [f64], deriv: &mut [f64]) {
    let n = a.len().min(out.len()).min(deriv.len());
    for i in 0..n {
        let xi = a[i];
        if xi < -700.0 {
            let e = xi.exp();
            out[i] = e;
            deriv[i] = e;
        }
    }
}

/// `a * b + c`, fused only when `FMA == true` (inside `#[target_feature(enable = "avx2,fma")]`),
/// avoiding `libm::fma` outlining on portable `x86_64` builds.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn madd_fma<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// Batched `sigmoid` + derivative that preserves subnormal outputs below `vmath::EXP_MIN`
/// (`-708`), matching `special::sigmoid` and `RefInterpreter`.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn sigmoid_with_subnormal_tail<const FMA: bool>(
    a: &[f64],
    out: &mut [f64],
    deriv: &mut [f64],
) {
    vmath::sigmoid_inlined::<FMA>(a, out, deriv);
    let n = a.len().min(out.len()).min(deriv.len());
    let mut any_tail = false;
    for &xi in &a[..n] {
        if xi < -700.0 {
            any_tail = true;
            break;
        }
    }
    if any_tail {
        sigmoid_subnormal_fixup(a, out, deriv);
    }
}

/// Dispatch `vmath::log_add_exp` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_log_add_exp_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    da: &mut [f64],
    db: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::log_add_exp_avx2_slice(a, b, out, da, db) };
        return;
    }
    vmath::log_add_exp_inlined::<FMA>(a, b, out, da, db);
}

/// Dispatch `vmath::add_normal_lcdf_grad` without crossing a `#[target_feature]` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_add_normal_lcdf_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
    out: &[f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::add_normal_lcdf_grad_avx2_slice(dst, g, x, out) };
        return;
    }
    vmath::add_normal_lcdf_grad_inlined::<FMA>(dst, g, x, out);
}

/// Dispatch `vmath::add_normal_lccdf_grad` without crossing a `#[target_feature]` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_add_normal_lccdf_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
    out: &[f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::add_normal_lccdf_grad_avx2_slice(dst, g, x, out) };
        return;
    }
    vmath::add_normal_lccdf_grad_inlined::<FMA>(dst, g, x, out);
}

/// Dispatch `vmath::log_diff_exp` without crossing a `#[target_feature]` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_log_diff_exp_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::log_diff_exp_avx2_slice(a, b, out) };
        return;
    }
    vmath::log_diff_exp_inlined::<FMA>(a, b, out);
}

/// Dispatch `vmath::log_diff_exp_da` without crossing a `#[target_feature]` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_log_diff_exp_da_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::log_diff_exp_da_avx2_slice(a, b, out) };
        return;
    }
    vmath::log_diff_exp_da_inlined::<FMA>(a, b, out);
}

/// Dispatch `vmath::expm1` without crossing a `#[target_feature]` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_expm1_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::expm1_avx2_slice(a, out) };
        return;
    }
    vmath::expm1_inlined(a, out);
}

/// Dispatch `vmath::erf` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_erf_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::erf_avx2_slice(a, out) };
        return;
    }
    vmath::erf_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::add_erf_grad` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_add_erf_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::add_erf_grad_avx2_slice(dst, g, x) };
        return;
    }
    vmath::add_erf_grad_inlined::<FMA>(dst, g, x);
}

/// Dispatch `vmath::hypot_grad` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_hypot_grad_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &[f64],
    g: &[f64],
    ga: &mut [f64],
    gb: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::hypot_grad_avx2_slice(a, b, out, g, ga, gb) };
        return;
    }
    vmath::hypot_grad_inlined::<FMA>(a, b, out, g, ga, gb);
}

/// Dispatch `vmath::exp` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_exp_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::exp_avx2_slice(a, out) };
        return;
    }
    vmath::exp_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::ln` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_ln_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::ln_avx2_slice(a, out) };
        return;
    }
    vmath::ln_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::tanh` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_tanh_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::tanh_avx2_slice(a, out) };
        return;
    }
    vmath::tanh_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::normal_lcdf` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_normal_lcdf_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::normal_lcdf_avx2_slice(a, out) };
        return;
    }
    vmath::normal_lcdf_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::normal_lccdf` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_normal_lccdf_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::normal_lccdf_avx2_slice(a, out) };
        return;
    }
    vmath::normal_lccdf_inlined::<FMA>(a, out);
}

/// Dispatch `vmath::hypot` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_hypot_inlined<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::hypot_avx2_slice(a, b, out) };
        return;
    }
    vmath::hypot_inlined::<FMA>(a, b, out);
}

/// Dispatch `vmath::ln1p` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_ln1p_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::ln1p_avx2_slice(a, out) };
        return;
    }
    vmath::ln1p_inlined(a, out);
}

/// Dispatch `vmath::log1p_sq` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_log1p_sq_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::log1p_sq_avx2_slice(a, out) };
        return;
    }
    vmath::log1p_sq_inlined(a, out);
}

/// Dispatch `vmath::log1p_sq_div` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_log1p_sq_div_inlined<const FMA: bool>(
    a: Operand<'_>,
    b: Operand<'_>,
    out: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::log1p_sq_div_avx2_slice(a, b, out) };
        return;
    }
    vmath::log1p_sq_div_inlined(a, b, out);
}

/// Dispatch 4-wide AVX2 `vmath::lgamma` without crossing a `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_lgamma_inlined<const FMA: bool>(a: &[f64], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::lgamma_avx2_slice(a, out) };
        return;
    }
    vmath::lgamma_inlined::<FMA>(a, out);
}

/// Dispatch fused 4-wide AVX2 `dst[i] += g[i] * digamma(x[i])` without crossing a
/// `#[target_feature]` / `vzeroupper` boundary.
///
/// # Safety
/// When `FMA == true` on `x86_64` (non-Miri), the caller must already be inside an
/// `#[target_feature(enable = "avx2,fma")]` context.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn vmath_add_lgamma_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: Caller guarantees `avx2,fma` when `FMA == true`.
        unsafe { vmath::add_lgamma_grad_avx2_slice(dst, g, x) };
        return;
    }
    vmath::add_lgamma_grad_inlined::<FMA>(dst, g, x);
}
/// Groups of fewer equal operations are not worth a batch.
const MIN_BATCH: usize = 4;

/// Shortest recurrence worth its own operation.
const MIN_CHAIN: u32 = 16;

/// The interval without information.
const ANY: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// Positions in the value vector read by consecutive elements of a batch.
/// FNV-1a 64-bit mixing helper for content-based structural fingerprints (zero pointer hashing).
#[inline]
pub(crate) fn fnv_mix_u64(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x0100_0000_01b3);
}

/// FNV-1a 64-bit byte-slice mixing helper with length + terminator separation.
#[inline]
pub(crate) fn fnv_mix_bytes(h: &mut u64, bytes: &[u8]) {
    fnv_mix_u64(h, bytes.len() as u64);
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
    fnv_mix_u64(h, 0xff);
}

/// Deterministic FNV-1a 64-bit hasher implementing [`core::hash::Hasher`] for enum discriminants.
#[derive(Default)]
struct Fnv64(u64);

impl core::hash::Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325_u64
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
}

/// Mix any [`core::hash::Hash`] enum/value deterministically into `h`.
#[inline]
pub(crate) fn fnv_mix_hash<T: core::hash::Hash>(h: &mut u64, value: &T) {
    let mut hasher = Fnv64(0xcbf2_9ce4_8422_2325_u64);
    value.hash(&mut hasher);
    fnv_mix_u64(h, core::hash::Hasher::finish(&hasher));
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Index {
    /// `start, start + 1, ...`.
    Run(usize),
    /// The same position for every element.
    Same(usize),
    /// Anything else.
    List(Vec<u32>),
}

impl Index {
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        match self {
            Self::Run(s) => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, *s as u64);
            }
            Self::Same(i) => {
                fnv_mix_u64(h, 2);
                fnv_mix_u64(h, *i as u64);
            }
            Self::List(ids) => {
                fnv_mix_u64(h, 3);
                fnv_mix_u64(h, ids.len() as u64);
                for &id in ids {
                    fnv_mix_u64(h, u64::from(id));
                }
            }
        }
    }

    pub(crate) fn new(ids: &[u32]) -> Self {
        if ids.windows(2).all(|w| w[1] == w[0] + 1) {
            Self::Run(ids.first().map_or(0, |&i| i as usize))
        } else if ids.windows(2).all(|w| w[1] == w[0]) {
            Self::Same(ids[0] as usize)
        } else {
            Self::List(ids.to_vec())
        }
    }

    /// Returns `true` iff every element in this `len`-lane index falls inside `constants`.
    #[inline]
    pub(crate) fn is_all_constants(&self, len: usize, constants: &core::ops::Range<usize>) -> bool {
        if len == 0 {
            return true;
        }
        match self {
            Self::Run(s) => *s >= constants.start && *s + len <= constants.end,
            Self::Same(s) => constants.contains(s),
            Self::List(ids) => ids.iter().all(|&id| constants.contains(&(id as usize))),
        }
    }

    /// The `n` values read; `buf` holds them if they are not contiguous.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn read<'a>(&self, vals: &'a [f64], n: usize, buf: &'a mut Vec<f64>) -> Operand<'a> {
        match self {
            Self::Run(s) => Operand::Slice(&vals[*s..*s + n]),
            Self::Same(i) => Operand::Same(vals[*i]),
            Self::List(ids) => {
                buf.clear();
                buf.extend(ids.iter().map(|&i| vals[i as usize]));
                Operand::Slice(buf)
            }
        }
    }

    /// The `n` values read, as a slice.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn slice<'a>(&self, vals: &'a [f64], n: usize, buf: &'a mut Vec<f64>) -> &'a [f64] {
        if let Self::Same(i) = self {
            buf.clear();
            buf.resize(n, vals[*i]);
            return buf;
        }
        match self.read(vals, n, buf) {
            Operand::Slice(s) => s,
            Operand::Same(_) => unreachable!("handled above"),
        }
    }

    /// Transpose of [`Self::read`]: add `g[i] * k[i]` to the position of element `i`.
    pub(crate) fn scatter_add(&self, adj: &mut [f64], g: &[f64], k: Operand) {
        match self {
            Self::Run(s) => vmath::add_product(&mut adj[*s..*s + g.len()], g, k),
            Self::Same(i) => adj[*i] += vmath::sum_product(g, k),
            Self::List(ids) => match k {
                Operand::Slice(k) => {
                    for ((&i, &g), &k) in ids.iter().zip(g).zip(k) {
                        adj[i as usize] += g * k;
                    }
                }
                Operand::Same(k) => {
                    for (&i, &g) in ids.iter().zip(g) {
                        adj[i as usize] += g * k;
                    }
                }
            },
        }
    }

    /// Inline variant of [`Self::scatter_add`] for callers already under target-feature dispatch.
    ///
    /// Must be `#[inline(always)]` so `FMA = true` inherits the caller's `#[target_feature(enable = "avx2,fma")]`
    /// instead of compiling standalone without `fma` and lowering `f64::mul_add` to `libm::fma`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn scatter_add_inlined<const FMA: bool>(
        &self,
        adj: &mut [f64],
        g: &[f64],
        k: Operand,
    ) {
        match self {
            Self::Run(s) => vmath::add_product_inlined::<FMA>(&mut adj[*s..*s + g.len()], g, k),
            Self::Same(i) => adj[*i] += vmath::sum_product_inlined::<FMA>(g, k),
            Self::List(ids) => match k {
                Operand::Slice(k) => {
                    for ((&i, &g), &k) in ids.iter().zip(g).zip(k) {
                        adj[i as usize] += g * k;
                    }
                }
                Operand::Same(k) => {
                    for (&i, &g) in ids.iter().zip(g) {
                        adj[i as usize] += g * k;
                    }
                }
            },
        }
    }
}

/// Consecutive elements whose operand columns each have one [`Index`].
pub(crate) struct Segment {
    pub(crate) range: core::ops::Range<usize>,
    pub(crate) columns: Vec<Index>,
}

/// Order elements (rows of `columns`) so that long stretches read contiguous or repeated
/// positions in every column. Returns the permutation and its segments.
pub(crate) fn arrange(columns: &[Vec<u32>]) -> (Vec<usize>, Vec<Segment>) {
    let n = columns.first().map_or(0, Vec::len);
    let identity: Vec<usize> = (0..n).collect();
    let mut best = (split(columns, &identity), identity.clone());
    let structured = |s: &[Segment]| -> usize {
        s.iter()
            .filter(|s| s.columns.iter().all(|c| !matches!(c, Index::List(_))))
            .map(|s| s.range.len())
            .sum()
    };
    // Grouping by one column turns the others into runs when it holds a repeated value.
    for lead in 0..columns.len() {
        if structured(&best.0) == n {
            break;
        }
        let mut order = identity.clone();
        order.sort_by_key(|&i| {
            let rest = columns.iter().map(|c| c[i]);
            (columns[lead][i], rest.collect::<Vec<u32>>())
        });
        let segments = split(columns, &order);
        if structured(&segments) > structured(&best.0) {
            best = (segments, order);
        }
    }
    (best.1, best.0)
}

fn split(columns: &[Vec<u32>], order: &[usize]) -> Vec<Segment> {
    let n = order.len();
    let columns: Vec<Vec<u32>> = columns
        .iter()
        .map(|c| order.iter().map(|&i| c[i]).collect())
        .collect();
    let segment = |range: core::ops::Range<usize>| Segment {
        columns: columns
            .iter()
            .map(|c| Index::new(&c[range.clone()]))
            .collect(),
        range,
    };
    let mut out = Vec::new();
    let (mut pending, mut i) = (0, 0);
    while i < n {
        // Longest stretch from `i` that is a run or a repeat in every column. All columns advance
        // together, so that a long run next to an irregular column is not walked again and again.
        let step = |c: &Vec<u32>, i: usize| c[i + 1].wrapping_sub(c[i]);
        let mut end = i + 1;
        if end < n && columns.iter().all(|c| step(c, i) <= 1) {
            while end < n && columns.iter().all(|c| step(c, end - 1) == step(c, i)) {
                end += 1;
            }
        }
        if end - i >= MIN_STRETCH {
            if pending < i {
                out.push(segment(pending..i));
            }
            out.push(segment(i..end));
            pending = end;
        }
        i = end;
    }
    if pending < n {
        out.push(segment(pending..n));
    }
    out
}

/// One scalar operation on value positions; `b` is unused by unary ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Step {
    pub(crate) op: OpKind,
    pub(crate) a: u32,
    pub(crate) b: u32,
}

/// Operations whose operands are all computed before the batch starts. Results occupy
/// `out..out + n` in the value vector.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Un(UnOp, Index),
    /// Fused `tanh(x)` recognized from `2 * sigmoid(2 * x) - 1`.
    Tanh(Index),
    Bin(BinOp, Index, Index),
    /// Unrelated operations in order; a step may read the results of earlier ones.
    Steps(Vec<Step>),
    Map(Arc<ArrayMap>, Index),
    /// Two-operand [`ArrayMap`] whose inputs keep independent [`Index`] slices, so each
    /// contiguous operand stays zero-copy [`Index::Run`] on both forward and reverse passes.
    Map2(Arc<ArrayMap>, Index, Index),
    /// Plate-batched [`CondBranch`] with independent per-column [`Index`]es (`lhs`, `rhs`,
    /// `cap[0..n_captured]`), executing active lanes vectorially in `SoA` layout.
    CondBranchBatch {
        branch: Arc<CondBranch>,
        cols: Vec<Index>,
        n_lanes: usize,
    },
    /// Lane-vectorized straight-line masked select with independent per-column [`Index`]es
    /// (`lhs`, `rhs`, `then_v`, `else_v`) over `batch.n` lanes.
    SelectBatch {
        cmp: CmpOp,
        lhs: Index,
        rhs: Index,
        then_v: Index,
        else_v: Index,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Batch {
    pub(crate) op: Op,
    pub(crate) out: usize,
    pub(crate) n: usize,
    /// Offset of the intermediate results kept for the reverse pass.
    pub(crate) aux: usize,
}

/// Derivatives stored per element by the forward pass.
const fn n_aux(op: OpKind) -> usize {
    match op {
        OpKind::Un(UnOp::Softplus | UnOp::Sigmoid) => 1,
        OpKind::Bin(BinOp::LogAddExp) => 2,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OpKind {
    Un(UnOp),
    Tanh,
    Bin(BinOp),
}

/// Monotonic identifier for [`Program`] instances so [`ProgramScratch`] copies immutable
/// constants only when first bound to a program (`0` is reserved for an unbound scratch).
static NEXT_PROGRAM_ID: AtomicU64 = AtomicU64::new(1);

fn next_program_id() -> u64 {
    NEXT_PROGRAM_ID.fetch_add(1, Ordering::Relaxed)
}

/// Reusable scratch buffers for evaluating a [`Program`] or [`crate::CompiledVectorMap`]
/// without per-call heap allocations.
#[derive(Clone, Debug, Default)]
pub struct ProgramScratch {
    pub(crate) vals: Vec<f64>,
    pub(crate) adj: Vec<f64>,
    pub(crate) aux: Vec<f64>,
    pub(crate) ta: Vec<f64>,
    pub(crate) tb: Vec<f64>,
    tc: Vec<f64>,
    td: Vec<f64>,
    /// Reusable lane-partitioning scratch for [`Op::CondBranchBatch`] (avoids TLS/RefCell).
    lane_scratch: plate_batch::LaneScratch,
    /// Reusable 1D/2D circulant FFT scratch workspaces for [`ArrayMap::CirculantWhiten`].
    circulant_pool: crate::array_map::CirculantScratchPool,
    /// Identifier of the [`Program`] whose constants are currently loaded in `vals`.
    bound_program_id: u64,
}

impl ProgramScratch {
    /// Invalidate the cached program binding after mutating `vals` outside [`Program::prepare`].
    pub(crate) fn invalidate_binding(&mut self) {
        self.bound_program_id = 0;
    }
}

/// Flags controlling IR-level optimization passes in [`ProgramBuilder`] and [`Program`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramOptFlags {
    /// Hoist loop-invariant reciprocals (`x / c` -> `x * (1.0 / c)`) when `c` and `1.0 / c`
    /// are normal finite nonzero floats.
    pub hoist_inv_div: bool,
    /// Fuse crossed-effect linear predictors into `SparseRows`.
    pub sparse_rows: bool,
    /// Fuse `LogAddExp` chains into `LogSumExpRows`.
    pub fuse_log_sum_exp: bool,
    /// Fuse linear recurrences into `ArrayMap::Recurrence`.
    pub fuse_recurrences: bool,
    /// Fuse HMM forward chains.
    pub fuse_hmm: bool,
    /// Batch plated `Hypot` / `CondBranch` calls.
    pub fuse_plate_maps: bool,
}

impl Default for ProgramOptFlags {
    fn default() -> Self {
        Self {
            hoist_inv_div: true,
            sparse_rows: true,
            fuse_log_sum_exp: true,
            fuse_recurrences: true,
            fuse_hmm: true,
            fuse_plate_maps: true,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Program {
    pub(crate) id: u64,
    pub(crate) n_slots: usize,
    pub(crate) constants: Vec<f64>,
    pub(crate) n_vals: usize,
    pub(crate) n_aux: usize,
    pub(crate) has_select_batch: bool,
    pub(crate) hoist_inv_div: bool,
    pub(crate) batches: Vec<Batch>,
}

impl PartialEq for Program {
    fn eq(&self, other: &Self) -> bool {
        self.n_slots == other.n_slots
            && self.constants == other.constants
            && self.n_vals == other.n_vals
            && self.n_aux == other.n_aux
            && self.has_select_batch == other.has_select_batch
            && self.hoist_inv_div == other.hoist_inv_div
            && self.batches == other.batches
    }
}

impl Program {
    /// Unique runtime identifier of this compiled program (for per-program scratch caching).
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Number of input slots expected by this program.
    pub(crate) const fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Total value buffer length needed by this program.
    pub(crate) const fn n_vals(&self) -> usize {
        self.n_vals
    }

    /// Auxiliary forward-to-reverse buffer length needed by this program.
    pub(crate) const fn n_aux(&self) -> usize {
        self.n_aux
    }

    /// Scalar operations per evaluation.
    pub(crate) fn operations(&self) -> usize {
        self.batches.iter().map(|b| b.n).sum()
    }

    /// Returns the first circulant GP fault recorded in `aux` during the last forward pass
    /// (called only on the cold `!lp.is_finite()` path).
    #[must_use]
    pub(crate) fn circulant_fault(
        &self,
        aux: &[f64],
    ) -> Option<crate::array_map::CirculantFaultKind> {
        for b in &self.batches {
            if let Op::Map(map, _) = &b.op
                && let ArrayMap::CirculantWhiten(_) = &**map
                && let Some(fault) = crate::array_map::CirculantWhitenOp::fault_from_work(
                    &aux[b.aux..b.aux + map.n_work()],
                )
            {
                return Some(fault);
            }
        }
        None
    }

    /// Returns `true` iff any [`UnOp::AssertPosFinite`] domain guard in the last forward pass
    /// produced a non-finite value (meaning its operand was `<= 0.0` or non-finite), including
    /// recursively inside taken [`ArrayMap::CondBranch`] / [`Op::CondBranchBatch`] sub-programs
    /// (never inspecting untaken branches).
    ///
    /// Called only on the cold `!lp.is_finite()` path so domain violations classify cleanly as
    /// `OutsideSupport` (`Some(-inf)`) instead of falling back as arithmetic overflow.
    #[must_use]
    pub(crate) fn has_failed_pos_finite_guard(&self, vals: &[f64], aux: &[f64]) -> bool {
        for b in &self.batches {
            match &b.op {
                Op::Un(UnOp::AssertPosFinite, _) => {
                    if vals[b.out..b.out + b.n].iter().any(|v| !v.is_finite()) {
                        return true;
                    }
                }
                Op::Un(_, _) | Op::Tanh(_) | Op::Bin(_, _, _) | Op::SelectBatch { .. } => {}
                Op::Steps(steps) => {
                    for (k, s) in steps.iter().enumerate() {
                        if matches!(s.op, OpKind::Un(UnOp::AssertPosFinite))
                            && !vals[b.out + k].is_finite()
                        {
                            return true;
                        }
                    }
                }
                Op::Map(map, _) | Op::Map2(map, _, _) => {
                    if map.has_failed_pos_finite_guard(&aux[b.aux..b.aux + map.n_work()]) {
                        return true;
                    }
                }
                Op::CondBranchBatch {
                    branch, n_lanes, ..
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    if branch.has_failed_pos_finite_guard_batch(*n_lanes, &aux[b.aux..b.aux + nw]) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Mix all immutable structural content of this [`Program`] (ignoring runtime `id`) into `h`.
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        let Self {
            id: _,
            n_slots,
            constants,
            n_vals,
            n_aux,
            has_select_batch,
            hoist_inv_div,
            batches,
        } = self;
        fnv_mix_u64(h, *n_slots as u64);
        fnv_mix_u64(h, constants.len() as u64);
        for &c in constants {
            fnv_mix_u64(h, c.to_bits());
        }
        fnv_mix_u64(h, *n_vals as u64);
        fnv_mix_u64(h, *n_aux as u64);
        fnv_mix_u64(h, u64::from(*has_select_batch));
        fnv_mix_u64(h, u64::from(*hoist_inv_div));
        fnv_mix_u64(h, batches.len() as u64);
        for batch in batches {
            let Batch { op, out, n, aux } = batch;
            fnv_mix_u64(h, *out as u64);
            fnv_mix_u64(h, *n as u64);
            fnv_mix_u64(h, *aux as u64);
            match op {
                Op::Un(uop, idx) => {
                    fnv_mix_u64(h, 1);
                    fnv_mix_hash(h, uop);
                    idx.mix_fingerprint(h);
                }
                Op::Tanh(idx) => {
                    fnv_mix_u64(h, 2);
                    idx.mix_fingerprint(h);
                }
                Op::Bin(bop, a, b) => {
                    fnv_mix_u64(h, 3);
                    fnv_mix_hash(h, bop);
                    a.mix_fingerprint(h);
                    b.mix_fingerprint(h);
                }
                Op::Steps(steps) => {
                    fnv_mix_u64(h, 4);
                    fnv_mix_u64(h, steps.len() as u64);
                    for s in steps {
                        let Step { op: sop, a, b } = *s;
                        fnv_mix_hash(h, &sop);
                        fnv_mix_u64(h, u64::from(a));
                        fnv_mix_u64(h, u64::from(b));
                    }
                }
                Op::Map(map, idx) => {
                    fnv_mix_u64(h, 5);
                    map.mix_fingerprint(h);
                    idx.mix_fingerprint(h);
                }
                Op::Map2(map, a, b) => {
                    fnv_mix_u64(h, 6);
                    map.mix_fingerprint(h);
                    a.mix_fingerprint(h);
                    b.mix_fingerprint(h);
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    fnv_mix_u64(h, 7);
                    branch.mix_fingerprint(h);
                    fnv_mix_u64(h, *n_lanes as u64);
                    fnv_mix_u64(h, cols.len() as u64);
                    for col in cols {
                        col.mix_fingerprint(h);
                    }
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    fnv_mix_u64(h, 8);
                    fnv_mix_u64(h, *cmp as u64);
                    lhs.mix_fingerprint(h);
                    rhs.mix_fingerprint(h);
                    then_v.mix_fingerprint(h);
                    else_v.mix_fingerprint(h);
                }
            }
        }
    }

    /// Recursive summary of conditional branches, fusion, captures, and branch-program ops.
    pub(crate) fn cond_branch_summary(&self) -> crate::compiled_density::CondBranchSummary {
        let mut out = crate::compiled_density::CondBranchSummary::default();
        self.accum_cond_branch_summary(&mut out);
        out
    }

    fn accum_cond_branch_summary(&self, out: &mut crate::compiled_density::CondBranchSummary) {
        for b in &self.batches {
            match &b.op {
                Op::CondBranchBatch {
                    branch, n_lanes, ..
                } => {
                    out.batch_count += 1;
                    out.max_batch_lanes = out.max_batch_lanes.max(*n_lanes);
                    out.max_captured = out.max_captured.max(branch.n_captured);
                    out.total_branch_operations +=
                        branch.then_prog.operations() + branch.else_prog.operations();
                    branch.then_prog.accum_cond_branch_summary(out);
                    branch.else_prog.accum_cond_branch_summary(out);
                }
                Op::SelectBatch { .. } => {
                    out.select_batch_count += 1;
                    out.max_select_lanes = out.max_select_lanes.max(b.n);
                }
                Op::Map(m, _) | Op::Map2(m, _, _) => match &**m {
                    ArrayMap::SelectBatch { n_lanes, .. } => {
                        out.select_batch_count += 1;
                        out.max_select_lanes = out.max_select_lanes.max(*n_lanes);
                    }
                    ArrayMap::CondBranch(br) => {
                        out.scalar_count += 1;
                        out.max_captured = out.max_captured.max(br.n_captured);
                        out.total_branch_operations +=
                            br.then_prog.operations() + br.else_prog.operations();
                        br.then_prog.accum_cond_branch_summary(out);
                        br.else_prog.accum_cond_branch_summary(out);
                    }
                    ArrayMap::CondBranchBatch { branch, n_lanes } => {
                        out.batch_count += 1;
                        out.max_batch_lanes = out.max_batch_lanes.max(*n_lanes);
                        out.max_captured = out.max_captured.max(branch.n_captured);
                        out.total_branch_operations +=
                            branch.then_prog.operations() + branch.else_prog.operations();
                        branch.then_prog.accum_cond_branch_summary(out);
                        branch.else_prog.accum_cond_branch_summary(out);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn has_map(&self, pred: impl Fn(&ArrayMap) -> bool) -> bool {
        self.batches.iter().any(|b| match &b.op {
            Op::Map(m, _) | Op::Map2(m, _, _) => pred(m),
            _ => false,
        })
    }

    #[cfg(test)]
    pub(crate) fn has_col_major_lse_run(&self, rows: usize, cols: usize) -> bool {
        self.batches.iter().any(|b| {
            matches!(
                &b.op,
                Op::Map(m, Index::Run(_))
                    if matches!(**m, ArrayMap::LogSumExpRows { rows: r, cols: c, col_major: true } if r == rows && c == cols)
            )
        })
    }

    /// Fill `scratch.vals` from the slot values written by `slots`.
    pub(crate) fn forward(&self, scratch: &mut ProgramScratch, slots: impl FnOnce(&mut [f64])) {
        self.forward_mode::<true>(scratch, slots);
    }

    /// Fill `scratch.vals` from the slot values written by `slots`, optionally skipping
    /// forward-computed gradient intermediates when `GRAD` is `false`.
    pub(crate) fn forward_mode<const GRAD: bool>(
        &self,
        scratch: &mut ProgramScratch,
        slots: impl FnOnce(&mut [f64]),
    ) {
        self.prepare(scratch);
        slots(&mut scratch.vals[..self.n_slots]);
        self.run_mode::<GRAD>(scratch);
    }

    /// Size the buffers and store the constants. Skipped when `scratch` is already bound to
    /// this program because constants are read-only and never overwritten by [`Self::run`].
    pub(crate) fn prepare(&self, scratch: &mut ProgramScratch) {
        if scratch.bound_program_id == self.id && scratch.vals.len() == self.n_vals {
            return;
        }
        scratch.vals.resize(self.n_vals, 0.0);
        scratch.aux.resize(self.n_aux, 0.0);
        scratch.vals[self.n_slots..][..self.constants.len()].copy_from_slice(&self.constants);
        scratch.bound_program_id = self.id;
    }

    /// Compute every result from the slots in `scratch.vals`, after [`Self::prepare`].
    pub(crate) fn run(&self, scratch: &mut ProgramScratch) {
        self.run_mode::<true>(scratch);
    }

    /// Compute every result from the slots in `scratch.vals`, after [`Self::prepare`].
    pub(crate) fn run_mode<const GRAD: bool>(&self, scratch: &mut ProgramScratch) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            #[target_feature(enable = "avx2,fma")]
            fn run_avx2<const GRAD: bool>(prog: &Program, scratch: &mut ProgramScratch) {
                prog.run_impl::<true, GRAD>(scratch);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA were just detected on this CPU.
                unsafe { run_avx2::<GRAD>(self, scratch) };
                return;
            }
        }
        self.run_impl::<false, GRAD>(scratch);
    }

    #[allow(clippy::inline_always, clippy::too_many_lines)]
    #[inline(always)]
    fn run_impl<const FMA: bool, const GRAD: bool>(&self, scratch: &mut ProgramScratch) {
        let ProgramScratch {
            vals,
            aux,
            ta,
            tb,
            tc,
            td,
            lane_scratch,
            circulant_pool,
            ..
        } = scratch;
        for batch in &self.batches {
            let n = batch.n;
            let (done, rest) = vals.split_at_mut(batch.out);
            let out = &mut rest[..n];
            match &batch.op {
                Op::Un(op, a) => {
                    let a = a.slice(done, n, ta);
                    let (x, none) = (Operand::Slice(a), Operand::Same(0.0));
                    match op {
                        UnOp::Exp => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_exp_inlined::<FMA>(a, out) };
                        }
                        UnOp::Ln => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_ln_inlined::<FMA>(a, out) };
                        }
                        UnOp::Ln1p => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_ln1p_inlined::<FMA>(a, out) };
                        }
                        UnOp::Log1pSq => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_log1p_sq_inlined::<FMA>(a, out) };
                        }
                        UnOp::Softplus => {
                            softplus_with_subnormal_tail::<FMA>(
                                a,
                                out,
                                &mut aux[batch.aux..batch.aux + n],
                            );
                        }
                        UnOp::Sigmoid => {
                            sigmoid_with_subnormal_tail::<FMA>(
                                a,
                                out,
                                &mut aux[batch.aux..batch.aux + n],
                            );
                        }
                        UnOp::Neg => vmath::zip_with_inlined(|x, _| -x, x, none, out),
                        UnOp::Abs => vmath::zip_with_inlined(|x, _| x.abs(), x, none, out),
                        UnOp::Square => vmath::zip_with_inlined(|x, _| x * x, x, none, out),
                        UnOp::Sqrt => vmath::zip_with_inlined(|x, _| x.sqrt(), x, none, out),
                        UnOp::Recip => vmath::zip_with_inlined(|x, _| 1.0 / x, x, none, out),
                        UnOp::NormalLcdf => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_normal_lcdf_inlined::<FMA>(a, out) };
                        }
                        UnOp::NormalLccdf => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_normal_lccdf_inlined::<FMA>(a, out) };
                        }
                        UnOp::Erf => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_erf_inlined::<FMA>(a, out) };
                        }
                        UnOp::Lgamma => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_lgamma_inlined::<FMA>(a, out) };
                        }
                        UnOp::Expm1 => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_expm1_inlined::<FMA>(a, out) };
                        }
                        UnOp::AssertPosFinite => vmath::zip_with_inlined(
                            |x, _| {
                                if x > 0.0 && x.is_finite() {
                                    0.0
                                } else {
                                    f64::NAN
                                }
                            },
                            x,
                            none,
                            out,
                        ),
                        _ => {
                            for (o, a) in out.iter_mut().zip(a) {
                                *o = apply_un(*op, a);
                            }
                        }
                    }
                }
                Op::Tanh(a) => {
                    let a = a.slice(done, n, ta);
                    // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                    unsafe { vmath_tanh_inlined::<FMA>(a, out) };
                }
                Op::Bin(BinOp::LogDiffExp, a, b) => {
                    let (a, b) = (a.slice(done, n, ta), b.slice(done, n, tb));
                    // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                    unsafe { vmath_log_diff_exp_inlined::<FMA>(a, b, out) };
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    let (a, b) = (a.slice(done, n, ta), b.slice(done, n, tb));
                    let (da, db) = aux[batch.aux..batch.aux + 2 * n].split_at_mut(n);
                    // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                    unsafe { vmath_log_add_exp_inlined::<FMA>(a, b, out, da, db) };
                }
                Op::Bin(op, a, b) => {
                    let (a, b) = (a.read(done, n, ta), b.read(done, n, tb));
                    match op {
                        BinOp::Add => vmath::zip_with_inlined(|x, y| x + y, a, b, out),
                        BinOp::Sub => vmath::zip_with_inlined(|x, y| x - y, a, b, out),
                        BinOp::Mul => vmath::zip_with_inlined(|x, y| x * y, a, b, out),
                        BinOp::Div => {
                            if self.hoist_inv_div
                                && let Operand::Same(c) = b
                            {
                                let inv_c = 1.0 / c;
                                if c.is_normal() && inv_c.is_normal() {
                                    vmath::zip_with_inlined(
                                        |x, _| x * inv_c,
                                        a,
                                        Operand::Same(0.0),
                                        out,
                                    );
                                    // Guard against `x * inv_c` overflowing to `±inf` on finite
                                    // `x` where exact `x / c` is finite (only possible when `|c| < 1`).
                                    if inv_c.abs() > 1.0 && !numenomics_core::simd::all_finite(out)
                                    {
                                        match a {
                                            Operand::Slice(xs) => {
                                                for (o, &x) in out.iter_mut().zip(xs) {
                                                    if o.is_infinite() && x.is_finite() {
                                                        *o = x / c;
                                                    }
                                                }
                                            }
                                            Operand::Same(x) => {
                                                if x.is_finite()
                                                    && out.first().is_some_and(|o| o.is_infinite())
                                                {
                                                    out.fill(x / c);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    vmath::zip_with_inlined(|x, y| x / y, a, b, out);
                                }
                            } else {
                                vmath::zip_with_inlined(|x, y| x / y, a, b, out);
                            }
                        }
                        BinOp::Max => vmath::zip_with_inlined(
                            |x, y| {
                                if x.is_nan() || y.is_nan() {
                                    f64::NAN
                                } else if x >= y {
                                    x
                                } else {
                                    y
                                }
                            },
                            a,
                            b,
                            out,
                        ),
                        BinOp::Min => vmath::zip_with_inlined(
                            |x, y| {
                                if x.is_nan() || y.is_nan() {
                                    f64::NAN
                                } else if x <= y {
                                    x
                                } else {
                                    y
                                }
                            },
                            a,
                            b,
                            out,
                        ),
                        BinOp::LogAddExp | BinOp::LogDiffExp => {
                            vmath::zip_with_inlined(|x, y| apply_bin(*op, x, y), a, b, out);
                        }
                        BinOp::Log1pSqDiv => {
                            // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                            unsafe { vmath_log1p_sq_div_inlined::<FMA>(a, b, out) };
                        }
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (batch.out..).zip(steps) {
                        let a = vals[s.a as usize];
                        vals[at] = match s.op {
                            OpKind::Un(op) => apply_un(op, &a),
                            OpKind::Tanh => a.tanh(),
                            OpKind::Bin(op) => apply_bin(op, a, vals[s.b as usize]),
                        };
                    }
                }
                Op::Map(map, args) => {
                    let x = args.slice(done, map.n_in(), ta);
                    let work = &mut aux[batch.aux..batch.aux + map.n_work()];
                    if let ArrayMap::CirculantWhiten(op) = &**map {
                        op.forward_with_pool(x, out, work, circulant_pool);
                    } else {
                        map.forward_mode::<GRAD>(x, out, work);
                    }
                }
                Op::Map2(map, a, b) => {
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let xa = a.slice(done, na, ta);
                    let xb = b.slice(done, nb, tb);
                    if matches!(**map, ArrayMap::HypotBatch { .. }) {
                        // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                        unsafe { vmath_hypot_inlined::<FMA>(xa, xb, out) };
                    } else {
                        map.forward_pair(
                            xa,
                            xb,
                            out,
                            &mut aux[batch.aux..batch.aux + map.n_work()],
                        );
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    let work = &mut aux[batch.aux..batch.aux + nw];
                    if let Some(fast) = cond_branch_then_fast_kind(branch)
                        && cond_branch_all_then(
                            branch.cmp, &cols[0], &cols[1], *n_lanes, done, ta, tb,
                        )
                    {
                        if !work.is_empty() {
                            work[0] = COND_BRANCH_ALL_THEN_FAST;
                        }
                        match fast {
                            CondBranchThenFast::Const(c) => out.fill(c),
                            CondBranchThenFast::Un(UnOp::NormalLcdf) => {
                                let cap = cols[2].slice(done, *n_lanes, ta);
                                // SAFETY: `FMA == true` only inside runtime-checked AVX2+FMA.
                                unsafe { vmath_normal_lcdf_inlined::<FMA>(cap, out) };
                            }
                            CondBranchThenFast::Un(UnOp::NormalLccdf) => {
                                let cap = cols[2].slice(done, *n_lanes, ta);
                                // SAFETY: `FMA == true` only inside runtime-checked AVX2+FMA.
                                unsafe { vmath_normal_lccdf_inlined::<FMA>(cap, out) };
                            }
                            CondBranchThenFast::Un(_) => unreachable!("matched by helper"),
                        }
                    } else {
                        // SAFETY: `FMA == true` is only instantiated inside the runtime-checked
                        // AVX2 + FMA runner.
                        unsafe {
                            branch.forward_batch_cols_with_scratch::<FMA>(
                                cols,
                                *n_lanes,
                                done,
                                out,
                                work,
                                lane_scratch,
                            );
                        }
                    }
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    let a = lhs.read(done, n, ta);
                    let b = rhs.read(done, n, tb);
                    let t = then_v.read(done, n, tc);
                    let e = else_v.read(done, n, td);
                    select_batch_forward_operands(*cmp, a, b, t, e, out);
                }
            }
        }
    }

    /// Zeroed adjoints of every value.
    pub(crate) fn clear_adjoints(&self, scratch: &mut ProgramScratch) {
        if scratch.adj.len() == self.n_vals {
            scratch.adj.fill(0.0);
        } else {
            scratch.adj.clear();
            scratch.adj.resize(self.n_vals, 0.0);
        }
    }

    /// Propagate the adjoints back to the slots.
    pub(crate) fn reverse(&self, scratch: &mut ProgramScratch) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            #[target_feature(enable = "avx2,fma")]
            fn reverse_avx2<const HAS_SELECT: bool>(prog: &Program, scratch: &mut ProgramScratch) {
                prog.reverse_impl::<true, HAS_SELECT>(scratch);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                if self.has_select_batch {
                    // SAFETY: AVX2 and FMA were just detected on this CPU.
                    unsafe { reverse_avx2::<true>(self, scratch) };
                } else {
                    // SAFETY: AVX2 and FMA were just detected on this CPU.
                    unsafe { reverse_avx2::<false>(self, scratch) };
                }
                return;
            }
        }
        if self.has_select_batch {
            self.reverse_impl::<false, true>(scratch);
        } else {
            self.reverse_impl::<false, false>(scratch);
        }
    }

    #[allow(clippy::inline_always, clippy::too_many_lines)]
    #[inline(always)]
    fn reverse_impl<const FMA: bool, const HAS_SELECT: bool>(&self, scratch: &mut ProgramScratch) {
        let ProgramScratch {
            vals,
            adj,
            aux,
            ta,
            tb,
            tc,
            lane_scratch,
            circulant_pool,
            ..
        } = scratch;
        // Constants need no adjoint.
        let constants = self.n_slots..self.n_slots + self.constants.len();
        let active = |i: &Index, len: usize| !i.is_all_constants(len, &constants);
        for batch in self.batches.iter().rev() {
            let n = batch.n;
            let (done, rest) = adj.split_at_mut(batch.out);
            let g = &mut rest[..n];
            let out = &vals[batch.out..batch.out + n];
            let one = Operand::Same(1.0);
            match &batch.op {
                Op::Un(UnOp::Exp, a) => {
                    let k = Operand::Slice(out);
                    if HAS_SELECT && !operand_all_finite(k) {
                        scatter_add_nonzero_g(a, &constants, done, g, k);
                    } else {
                        a.scatter_add_inlined::<FMA>(done, g, k);
                    }
                }
                Op::Un(UnOp::Softplus | UnOp::Sigmoid, a) => {
                    let k = Operand::Slice(&aux[batch.aux..batch.aux + n]);
                    if HAS_SELECT && !operand_all_finite(k) {
                        scatter_add_nonzero_g(a, &constants, done, g, k);
                    } else {
                        a.scatter_add_inlined::<FMA>(done, g, k);
                    }
                }
                Op::Un(UnOp::Neg, a) => {
                    a.scatter_add_inlined::<FMA>(done, g, Operand::Same(-1.0));
                }
                Op::Un(UnOp::Abs, a) => {
                    if HAS_SELECT && !operand_all_finite(a.read(vals, n, ta)) {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi == 0.0 {
                                continue;
                            }
                            let pos = match a {
                                Index::Run(s) => *s + l,
                                Index::Same(i) => *i,
                                Index::List(ids) => ids[l] as usize,
                            };
                            if !constants.contains(&pos) {
                                let x = vals[pos];
                                if x > 0.0 {
                                    done[pos] += gi;
                                } else if x < 0.0 {
                                    done[pos] -= gi;
                                } else if x.is_nan() {
                                    done[pos] += f64::NAN;
                                }
                            }
                        }
                    } else {
                        match a {
                            Index::Run(s) => {
                                vmath::add_abs_grad_inlined::<FMA>(
                                    &mut done[*s..*s + n],
                                    g,
                                    &vals[*s..*s + n],
                                );
                            }
                            Index::Same(i) => {
                                let x = vals[*i];
                                let s = if x > 0.0 {
                                    1.0
                                } else if x < 0.0 {
                                    -1.0
                                } else if x == 0.0 {
                                    0.0
                                } else {
                                    f64::NAN
                                };
                                done[*i] += vmath::sum_product_inlined::<FMA>(g, Operand::Same(s));
                            }
                            Index::List(ids) => {
                                for (&i, &gi) in ids.iter().zip(&*g) {
                                    let i = i as usize;
                                    let x = vals[i];
                                    if x > 0.0 {
                                        done[i] += gi;
                                    } else if x < 0.0 {
                                        done[i] -= gi;
                                    } else if x.is_nan() {
                                        done[i] += gi * f64::NAN;
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Un(UnOp::NormalLcdf, a) => {
                    if HAS_SELECT
                        && (!operand_all_finite(a.read(vals, n, ta))
                            || !numenomics_core::simd::all_finite(out))
                    {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] +=
                                        gi * un_derivative(UnOp::NormalLcdf, vals[pos], out[l]);
                                }
                            }
                        }
                    } else if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                        unsafe {
                            vmath_add_normal_lcdf_grad_inlined::<FMA>(
                                &mut done[*s..*s + n],
                                g,
                                &vals[*s..*s + n],
                                out,
                            );
                        }
                    } else {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.resize(n, 0.0);
                        // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                        unsafe { vmath_add_normal_lcdf_grad_inlined::<FMA>(tb, g, x, out) };
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(UnOp::NormalLccdf, a) => {
                    if HAS_SELECT
                        && (!operand_all_finite(a.read(vals, n, ta))
                            || !numenomics_core::simd::all_finite(out))
                    {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] +=
                                        gi * un_derivative(UnOp::NormalLccdf, vals[pos], out[l]);
                                }
                            }
                        }
                    } else if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                        unsafe {
                            vmath_add_normal_lccdf_grad_inlined::<FMA>(
                                &mut done[*s..*s + n],
                                g,
                                &vals[*s..*s + n],
                                out,
                            );
                        }
                    } else {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.resize(n, 0.0);
                        // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                        unsafe { vmath_add_normal_lccdf_grad_inlined::<FMA>(tb, g, x, out) };
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(UnOp::Erf, a) => {
                    if HAS_SELECT && !operand_all_finite(a.read(vals, n, ta)) {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] += gi * un_derivative(UnOp::Erf, vals[pos], out[l]);
                                }
                            }
                        }
                    } else if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                        unsafe {
                            vmath_add_erf_grad_inlined::<FMA>(
                                &mut done[*s..*s + n],
                                g,
                                &vals[*s..*s + n],
                            );
                        }
                    } else {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.resize(n, 0.0);
                        // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                        unsafe { vmath_add_erf_grad_inlined::<FMA>(tb, g, x) };
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(UnOp::Lgamma, a) => {
                    if HAS_SELECT && !operand_all_finite(a.read(vals, n, ta)) {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] +=
                                        gi * un_derivative(UnOp::Lgamma, vals[pos], out[l]);
                                }
                            }
                        }
                    } else if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                        unsafe {
                            vmath_add_lgamma_grad_inlined::<FMA>(
                                &mut done[*s..*s + n],
                                g,
                                &vals[*s..*s + n],
                            );
                        }
                    } else {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.resize(n, 0.0);
                        // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                        unsafe { vmath_add_lgamma_grad_inlined::<FMA>(tb, g, x) };
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(UnOp::Log1pSq, a) => {
                    if HAS_SELECT && !operand_all_finite(a.read(vals, n, ta)) {
                        for (l, &gi) in g.iter().enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] +=
                                        gi * un_derivative(UnOp::Log1pSq, vals[pos], out[l]);
                                }
                            }
                        }
                    } else if let Index::Run(s) = a {
                        vmath::add_log1p_sq_grad_inlined::<FMA>(
                            &mut done[*s..*s + n],
                            g,
                            &vals[*s..*s + n],
                        );
                    } else {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.resize(n, 0.0);
                        vmath::add_log1p_sq_grad_inlined::<FMA>(tb, g, x);
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(UnOp::Square, a) => {
                    if HAS_SELECT {
                        let xs = a.slice(vals, n, ta);
                        if xs.iter().all(|v| (v + v).is_finite()) {
                            match a {
                                Index::Run(s) => {
                                    vmath::add_square_grad_inlined::<FMA>(
                                        &mut done[*s..*s + n],
                                        g,
                                        &vals[*s..*s + n],
                                    );
                                }
                                Index::Same(i) => {
                                    done[*i] += vmath::sum_product_inlined::<FMA>(
                                        g,
                                        Operand::Same(vals[*i] + vals[*i]),
                                    );
                                }
                                Index::List(ids) => {
                                    for (&i, &gi) in ids.iter().zip(&*g) {
                                        let i = i as usize;
                                        done[i] += gi * (vals[i] + vals[i]);
                                    }
                                }
                            }
                        } else {
                            for (l, &gi) in g.iter().enumerate() {
                                if gi != 0.0 {
                                    let pos = match a {
                                        Index::Run(s) => *s + l,
                                        Index::Same(i) => *i,
                                        Index::List(ids) => ids[l] as usize,
                                    };
                                    if !constants.contains(&pos) {
                                        done[pos] += gi * (vals[pos] + vals[pos]);
                                    }
                                }
                            }
                        }
                    } else {
                        match a {
                            Index::Run(s) => {
                                vmath::add_square_grad_inlined::<FMA>(
                                    &mut done[*s..*s + n],
                                    g,
                                    &vals[*s..*s + n],
                                );
                            }
                            Index::Same(i) => {
                                done[*i] += vmath::sum_product_inlined::<FMA>(
                                    g,
                                    Operand::Same(vals[*i] + vals[*i]),
                                );
                            }
                            Index::List(ids) => {
                                for (&i, &gi) in ids.iter().zip(&*g) {
                                    let i = i as usize;
                                    done[i] += gi * (vals[i] + vals[i]);
                                }
                            }
                        }
                    }
                }
                Op::Un(UnOp::Ln, a) => match a {
                    Index::Run(s) => {
                        let xs = &vals[*s..*s + n];
                        if HAS_SELECT && !xs.iter().all(|&v| v != 0.0 && v.is_finite()) {
                            for (l, &gi) in g.iter().enumerate() {
                                if gi != 0.0 && !constants.contains(&(*s + l)) {
                                    done[*s + l] += gi / vals[*s + l];
                                }
                            }
                        } else {
                            vmath::add_ln_grad_inlined::<FMA>(&mut done[*s..*s + n], g, xs);
                        }
                    }
                    Index::Same(i) => {
                        let x = vals[*i];
                        let mut sum = 0.0;
                        for &gi in &*g {
                            if gi != 0.0 {
                                sum += gi / x;
                            }
                        }
                        done[*i] += sum;
                    }
                    Index::List(ids) => {
                        for (&i, &gi) in ids.iter().zip(&*g) {
                            if gi != 0.0 {
                                let i = i as usize;
                                done[i] += gi / vals[i];
                            }
                        }
                    }
                },
                Op::Un(UnOp::Recip, a) => match a {
                    Index::Run(s) => {
                        if HAS_SELECT && !out.iter().all(|&v| (v * v).is_finite()) {
                            for (l, (&gi, &vi)) in g.iter().zip(out).enumerate() {
                                if gi != 0.0 && !constants.contains(&(*s + l)) {
                                    done[*s + l] -= gi * vi * vi;
                                }
                            }
                        } else {
                            vmath::add_recip_grad_inlined::<FMA>(&mut done[*s..*s + n], g, out);
                        }
                    }
                    Index::Same(i) => {
                        let mut sum = 0.0;
                        for (&gi, &vi) in g.iter().zip(out) {
                            if gi != 0.0 {
                                sum -= gi * vi * vi;
                            }
                        }
                        done[*i] += sum;
                    }
                    Index::List(ids) => {
                        for ((&i, &gi), &vi) in ids.iter().zip(&*g).zip(out) {
                            if gi != 0.0 {
                                done[i as usize] -= gi * vi * vi;
                            }
                        }
                    }
                },
                Op::Un(UnOp::Sqrt, a) => match a {
                    Index::Run(s) => {
                        if HAS_SELECT && !out.iter().all(|&v| v != 0.0 && v.is_finite()) {
                            for (l, (&gi, &vi)) in g.iter().zip(out).enumerate() {
                                if gi != 0.0 && vi != 0.0 && !constants.contains(&(*s + l)) {
                                    done[*s + l] += (0.5 * gi) / vi;
                                }
                            }
                        } else {
                            vmath::add_sqrt_grad_inlined::<FMA>(&mut done[*s..*s + n], g, out);
                        }
                    }
                    Index::Same(i) => {
                        let mut sum = 0.0;
                        for (&gi, &vi) in g.iter().zip(out) {
                            if gi != 0.0 && vi != 0.0 {
                                sum += (0.5 * gi) / vi;
                            }
                        }
                        done[*i] += sum;
                    }
                    Index::List(ids) => {
                        for ((&i, &gi), &vi) in ids.iter().zip(&*g).zip(out) {
                            if gi != 0.0 && vi != 0.0 {
                                done[i as usize] += (0.5 * gi) / vi;
                            }
                        }
                    }
                },
                Op::Un(UnOp::AssertPosFinite, a) => {
                    // Derivative is identically 0 whenever forward succeeded (`x > 0 && finite`).
                    if out.iter().any(|v| !v.is_finite()) {
                        let x = a.slice(vals, n, ta);
                        tb.clear();
                        tb.extend(x.iter().zip(out).zip(&*g).map(|((&x, &v), &g)| {
                            if g == 0.0 {
                                0.0
                            } else {
                                un_derivative(UnOp::AssertPosFinite, x, v)
                            }
                        }));
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Un(op, a) => {
                    let x = a.slice(vals, n, ta);
                    tb.clear();
                    // An unused result may sit where the derivative is infinite.
                    tb.extend(x.iter().zip(out).zip(&*g).map(|((&x, &v), &g)| {
                        if g == 0.0 {
                            0.0
                        } else {
                            un_derivative(*op, x, v)
                        }
                    }));
                    a.scatter_add_inlined::<FMA>(done, g, Operand::Slice(tb));
                }
                Op::Tanh(a) => {
                    if HAS_SELECT && !numenomics_core::simd::all_finite(out) {
                        for (l, (&gi, &ti)) in g.iter().zip(out).enumerate() {
                            if gi != 0.0 {
                                let pos = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pos) {
                                    done[pos] += gi * madd_fma::<FMA>(-ti, ti, 1.0);
                                }
                            }
                        }
                    } else {
                        match a {
                            Index::Run(s) => {
                                vmath::add_tanh_grad_inlined::<FMA>(&mut done[*s..*s + n], g, out);
                            }
                            Index::Same(i) => {
                                let mut sum = 0.0;
                                for (&gi, &ti) in g.iter().zip(out) {
                                    sum += gi * madd_fma::<FMA>(-ti, ti, 1.0);
                                }
                                done[*i] += sum;
                            }
                            Index::List(ids) => {
                                for ((&i, &gi), &ti) in ids.iter().zip(&*g).zip(out) {
                                    done[i as usize] += gi * madd_fma::<FMA>(-ti, ti, 1.0);
                                }
                            }
                        }
                    }
                }
                Op::Bin(op @ (BinOp::Add | BinOp::Sub), a, b) => {
                    if active(a, n) {
                        a.scatter_add_inlined::<FMA>(done, g, one);
                    }
                    if active(b, n) {
                        let sign = if *op == BinOp::Add { 1.0 } else { -1.0 };
                        b.scatter_add_inlined::<FMA>(done, g, Operand::Same(sign));
                    }
                }
                Op::Bin(BinOp::Mul, a, b) => {
                    if active(a, n) {
                        let kb = b.read(vals, n, ta);
                        if HAS_SELECT && !operand_all_finite(kb) {
                            scatter_add_nonzero_g(a, &constants, done, g, kb);
                        } else {
                            a.scatter_add_inlined::<FMA>(done, g, kb);
                        }
                    }
                    if active(b, n) {
                        let ka = a.read(vals, n, ta);
                        if HAS_SELECT && !operand_all_finite(ka) {
                            scatter_add_nonzero_g(b, &constants, done, g, ka);
                        } else {
                            b.scatter_add_inlined::<FMA>(done, g, ka);
                        }
                    }
                }
                Op::Bin(BinOp::Div, a, b) => {
                    // d(x / y) = dx / y - (x / y) dy / y.
                    let act_a = active(a, n);
                    let act_b = active(b, n);
                    if HAS_SELECT
                        && (!operand_all_finite(b.read(vals, n, ta))
                            || !numenomics_core::simd::all_finite(out))
                    {
                        let y = b.read(vals, n, ta);
                        for (l, &gi) in g.iter().enumerate() {
                            if gi == 0.0 {
                                continue;
                            }
                            let yi = match y {
                                Operand::Slice(s) => s[l],
                                Operand::Same(c) => c,
                            };
                            let t = gi / yi;
                            if act_a {
                                let pa = match a {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pa) {
                                    done[pa] += t;
                                }
                            }
                            if act_b {
                                let pb = match b {
                                    Index::Run(s) => *s + l,
                                    Index::Same(i) => *i,
                                    Index::List(ids) => ids[l] as usize,
                                };
                                if !constants.contains(&pb) {
                                    done[pb] -= t * out[l];
                                }
                            }
                        }
                        continue;
                    }
                    if self.hoist_inv_div
                        && let Index::Same(bi) = b
                    {
                        let yv = vals[*bi];
                        let inv_y = 1.0 / yv;
                        if yv.is_normal() && inv_y.is_normal() {
                            let lim = f64::MAX / inv_y.abs();
                            let safe_mul = inv_y.abs() <= 1.0
                                || g.iter().all(|&gi| !gi.is_finite() || gi.abs() < lim);
                            if act_a {
                                if safe_mul {
                                    a.scatter_add_inlined::<FMA>(done, g, Operand::Same(inv_y));
                                } else {
                                    tb.resize(n, 0.0);
                                    for (dst, &gi) in tb.iter_mut().zip(g.iter()) {
                                        *dst = gi / yv;
                                    }
                                    a.scatter_add_inlined::<FMA>(done, tb, one);
                                }
                            }
                            if act_b {
                                // Scale `g` by `inv_y` BEFORE multiplying by `out` so large
                                // `g * out` products (e.g. `1e210 * 1e100`) do not spuriously
                                // overflow before scaling down by `1 / c`.
                                let mut sum = 0.0_f64;
                                if safe_mul {
                                    for (&gi, &oi) in g.iter().zip(out) {
                                        sum += (gi * inv_y) * oi;
                                    }
                                }
                                if !safe_mul || !sum.is_finite() {
                                    sum = 0.0;
                                    for (&gi, &oi) in g.iter().zip(out) {
                                        if gi == 0.0 {
                                            continue;
                                        }
                                        let mut t = gi * inv_y;
                                        if t.is_infinite() && gi.is_finite() {
                                            t = gi / yv;
                                        }
                                        let mut prod = t * oi;
                                        if !prod.is_finite() && gi.is_finite() && oi.is_finite() {
                                            let alt = gi * (oi / yv);
                                            prod =
                                                if alt.is_finite() { alt } else { (gi / yv) * oi };
                                        }
                                        sum += prod;
                                    }
                                }
                                done[*bi] -= sum;
                            }
                            continue;
                        }
                    }
                    let y = b.read(vals, n, ta);
                    if act_a
                        && !act_b
                        && let (Index::Run(s), Operand::Slice(ys)) = (a, y)
                    {
                        vmath::add_ln_grad_inlined::<FMA>(&mut done[*s..*s + n], g, ys);
                        continue;
                    }
                    tb.resize(n, 0.0);
                    vmath::zip_with_inlined(|g, y| g / y, Operand::Slice(g), y, tb);
                    if act_a {
                        a.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                    if act_b {
                        for t in tb.iter_mut() {
                            *t = -*t;
                        }
                        b.scatter_add_inlined::<FMA>(done, tb, Operand::Slice(out));
                    }
                }
                Op::Bin(BinOp::LogDiffExp, a, b) => {
                    // d/dx ln(e^x - e^y) = 1 / (1 - e^(y - x)).
                    tb.resize(n, 0.0);
                    let (x, y) = (a.slice(vals, n, ta), b.slice(vals, n, tc));
                    // SAFETY: `FMA == true` only inside `run_avx2` (`avx2,fma`).
                    unsafe { vmath_log_diff_exp_da_inlined::<FMA>(x, y, tb) };
                    if active(a, n) {
                        if HAS_SELECT && !numenomics_core::simd::all_finite(tb) {
                            scatter_add_nonzero_g(a, &constants, done, g, Operand::Slice(tb));
                        } else {
                            a.scatter_add_inlined::<FMA>(done, g, Operand::Slice(tb));
                        }
                    }
                    if active(b, n) {
                        for t in tb.iter_mut() {
                            *t = 1.0 - *t;
                        }
                        if HAS_SELECT && !numenomics_core::simd::all_finite(tb) {
                            scatter_add_nonzero_g(b, &constants, done, g, Operand::Slice(tb));
                        } else {
                            b.scatter_add_inlined::<FMA>(done, g, Operand::Slice(tb));
                        }
                    }
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    let (da, db) = aux[batch.aux..batch.aux + 2 * n].split_at(n);
                    let ka = Operand::Slice(da);
                    let kb = Operand::Slice(db);
                    if HAS_SELECT && (!operand_all_finite(ka) || !operand_all_finite(kb)) {
                        scatter_add_nonzero_g(a, &constants, done, g, ka);
                        scatter_add_nonzero_g(b, &constants, done, g, kb);
                    } else {
                        a.scatter_add_inlined::<FMA>(done, g, ka);
                        b.scatter_add_inlined::<FMA>(done, g, kb);
                    }
                }
                Op::Bin(BinOp::Log1pSqDiv, a, b) => {
                    let act_a = active(a, n);
                    let act_b = active(b, n);
                    if !act_a && !act_b {
                        continue;
                    }
                    if HAS_SELECT {
                        let xa = a.read(vals, n, ta);
                        let xb = b.read(vals, n, tc);
                        let b_pos_finite = match xb {
                            Operand::Same(v) => v > 0.0 && v.is_finite(),
                            Operand::Slice(s) => s.iter().all(|&v| v > 0.0 && v.is_finite()),
                        };
                        if !operand_all_finite(xa)
                            || !b_pos_finite
                            || !numenomics_core::simd::all_finite(out)
                        {
                            for (l, &gi) in g.iter().enumerate() {
                                if gi == 0.0 {
                                    continue;
                                }
                                let ai = match xa {
                                    Operand::Slice(s) => s[l],
                                    Operand::Same(c) => c,
                                };
                                let bi = match xb {
                                    Operand::Slice(s) => s[l],
                                    Operand::Same(c) => c,
                                };
                                let (da, db) = bin_derivatives(BinOp::Log1pSqDiv, ai, bi);
                                if act_a {
                                    let pa = match a {
                                        Index::Run(s) => *s + l,
                                        Index::Same(i) => *i,
                                        Index::List(ids) => ids[l] as usize,
                                    };
                                    if !constants.contains(&pa) {
                                        done[pa] += gi * da;
                                    }
                                }
                                if act_b {
                                    let pb = match b {
                                        Index::Run(s) => *s + l,
                                        Index::Same(i) => *i,
                                        Index::List(ids) => ids[l] as usize,
                                    };
                                    if !constants.contains(&pb) {
                                        done[pb] += gi * db;
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    if let (Index::Run(sa), Index::Same(bi)) = (a, b) {
                        let mut b_acc = 0.0_f64;
                        vmath::add_log1p_sq_div_grad_inlined::<FMA>(
                            act_a.then(|| &mut done[*sa..*sa + n]),
                            None,
                            act_b.then_some(&mut b_acc),
                            g,
                            Operand::Slice(&vals[*sa..*sa + n]),
                            Operand::Same(vals[*bi]),
                        );
                        if act_b {
                            done[*bi] += b_acc;
                        }
                    } else {
                        let xa = a.read(vals, n, ta);
                        let xb = b.read(vals, n, tc);
                        tb.clear();
                        tb.resize(2 * n, 0.0);
                        let (da, db) = tb.split_at_mut(n);
                        vmath::add_log1p_sq_div_grad_inlined::<FMA>(
                            act_a.then_some(da),
                            act_b.then_some(db),
                            None,
                            g,
                            xa,
                            xb,
                        );
                        if act_a {
                            a.scatter_add_inlined::<FMA>(done, da, one);
                        }
                        if act_b {
                            b.scatter_add_inlined::<FMA>(done, db, one);
                        }
                    }
                }
                Op::Bin(op @ (BinOp::Max | BinOp::Min), a, b) => {
                    let act_a = active(a, n);
                    let act_b = active(b, n);
                    let (x, y) = (a.read(vals, n, ta), b.read(vals, n, tc));
                    let is_max = *op == BinOp::Max;
                    tb.resize(n, 0.0);
                    if act_a {
                        vmath::zip_with_inlined(
                            |xi, yi| {
                                if xi.is_nan() || yi.is_nan() {
                                    f64::NAN
                                } else if (is_max && xi > yi) || (!is_max && xi < yi) {
                                    1.0
                                } else if (is_max && xi < yi) || (!is_max && xi > yi) {
                                    0.0
                                } else {
                                    0.5
                                }
                            },
                            x,
                            y,
                            tb,
                        );
                        if HAS_SELECT && !numenomics_core::simd::all_finite(tb) {
                            scatter_add_nonzero_g(a, &constants, done, g, Operand::Slice(tb));
                        } else {
                            a.scatter_add_inlined::<FMA>(done, g, Operand::Slice(tb));
                        }
                    }
                    if act_b {
                        vmath::zip_with_inlined(
                            |xi, yi| {
                                if xi.is_nan() || yi.is_nan() {
                                    f64::NAN
                                } else if (is_max && yi > xi) || (!is_max && yi < xi) {
                                    1.0
                                } else if (is_max && yi < xi) || (!is_max && yi > xi) {
                                    0.0
                                } else {
                                    0.5
                                }
                            },
                            x,
                            y,
                            tb,
                        );
                        if HAS_SELECT && !numenomics_core::simd::all_finite(tb) {
                            scatter_add_nonzero_g(b, &constants, done, g, Operand::Slice(tb));
                        } else {
                            b.scatter_add_inlined::<FMA>(done, g, Operand::Slice(tb));
                        }
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (batch.out..batch.out + n).zip(steps).rev() {
                        let g = adj[at];
                        // As above: a zero adjoint must not meet an infinite derivative.
                        if g == 0.0 {
                            continue;
                        }
                        let a = vals[s.a as usize];
                        match s.op {
                            OpKind::Un(op) => {
                                adj[s.a as usize] += g * un_derivative(op, a, vals[at]);
                            }
                            OpKind::Tanh => {
                                let t = vals[at];
                                adj[s.a as usize] += g * madd_fma::<FMA>(-t, t, 1.0);
                            }
                            OpKind::Bin(BinOp::Div) => {
                                // Scale `g` by `1 / b` before multiplying by `vals[at] = a / b`
                                // so tiny denominators (e.g. `1e-155`) never overflow `(a / b) / b`.
                                let t = g / vals[s.b as usize];
                                adj[s.a as usize] += t;
                                adj[s.b as usize] -= t * vals[at];
                            }
                            OpKind::Bin(op) => {
                                let (da, db) = bin_derivatives(op, a, vals[s.b as usize]);
                                adj[s.a as usize] += g * da;
                                adj[s.b as usize] += g * db;
                            }
                        }
                    }
                }
                Op::Map(map, args) => {
                    if g.iter().all(|&g| g == 0.0) {
                        continue;
                    }
                    let n_in = map.n_in();
                    let x = args.slice(vals, n_in, ta);
                    let work = &mut aux[batch.aux..batch.aux + map.n_work()];
                    if let Index::Run(s) = args {
                        if let ArrayMap::CirculantWhiten(op) = &**map {
                            op.vjp_with_pool(x, work, g, &mut done[*s..*s + n_in], circulant_pool);
                        } else {
                            map.vjp(x, out, work, g, &mut done[*s..*s + n_in]);
                        }
                    } else {
                        tb.clear();
                        tb.resize(n_in, 0.0);
                        if let ArrayMap::CirculantWhiten(op) = &**map {
                            op.vjp_with_pool(x, work, g, tb, circulant_pool);
                        } else {
                            map.vjp(x, out, work, g, tb);
                        }
                        args.scatter_add_inlined::<FMA>(done, tb, one);
                    }
                }
                Op::Map2(map, a, b) => {
                    if g.iter().all(|&g| g == 0.0) {
                        continue;
                    }
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let [map_act_a, map_act_b] = map.pair_active();
                    let xa = a.slice(vals, na, ta);
                    let xb = b.slice(vals, nb, tb);
                    let work = &mut aux[batch.aux..batch.aux + map.n_work()];
                    let is_hypot = matches!(**map, ArrayMap::HypotBatch { .. });
                    match (a, b) {
                        (Index::Run(sa), Index::Run(sb)) if *sa + na <= *sb => {
                            let (left, right) = done.split_at_mut(*sb);
                            if is_hypot {
                                // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                                unsafe {
                                    vmath_hypot_grad_inlined::<FMA>(
                                        xa,
                                        xb,
                                        out,
                                        g,
                                        &mut left[*sa..*sa + na],
                                        &mut right[..nb],
                                    );
                                }
                            } else {
                                map.vjp_pair(
                                    xa,
                                    xb,
                                    out,
                                    work,
                                    g,
                                    &mut left[*sa..*sa + na],
                                    &mut right[..nb],
                                );
                            }
                        }
                        (Index::Run(sa), Index::Run(sb)) if *sb + nb <= *sa => {
                            let (left, right) = done.split_at_mut(*sa);
                            if is_hypot {
                                // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                                unsafe {
                                    vmath_hypot_grad_inlined::<FMA>(
                                        xa,
                                        xb,
                                        out,
                                        g,
                                        &mut right[..na],
                                        &mut left[*sb..*sb + nb],
                                    );
                                }
                            } else {
                                map.vjp_pair(
                                    xa,
                                    xb,
                                    out,
                                    work,
                                    g,
                                    &mut right[..na],
                                    &mut left[*sb..*sb + nb],
                                );
                            }
                        }
                        (Index::Run(sa), _) => {
                            if map_act_b {
                                tc.clear();
                                tc.resize(nb, 0.0);
                                if is_hypot {
                                    // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                                    unsafe {
                                        vmath_hypot_grad_inlined::<FMA>(
                                            xa,
                                            xb,
                                            out,
                                            g,
                                            &mut done[*sa..*sa + na],
                                            tc,
                                        );
                                    }
                                } else {
                                    map.vjp_pair(
                                        xa,
                                        xb,
                                        out,
                                        work,
                                        g,
                                        &mut done[*sa..*sa + na],
                                        tc,
                                    );
                                }
                                if active(b, nb) {
                                    b.scatter_add_inlined::<FMA>(done, tc, one);
                                }
                            } else {
                                map.vjp_pair(
                                    xa,
                                    xb,
                                    out,
                                    work,
                                    g,
                                    &mut done[*sa..*sa + na],
                                    &mut [],
                                );
                            }
                        }
                        (_, Index::Run(sb)) => {
                            if map_act_a {
                                tc.clear();
                                tc.resize(na, 0.0);
                                if is_hypot {
                                    // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                                    unsafe {
                                        vmath_hypot_grad_inlined::<FMA>(
                                            xa,
                                            xb,
                                            out,
                                            g,
                                            tc,
                                            &mut done[*sb..*sb + nb],
                                        );
                                    }
                                } else {
                                    map.vjp_pair(
                                        xa,
                                        xb,
                                        out,
                                        work,
                                        g,
                                        tc,
                                        &mut done[*sb..*sb + nb],
                                    );
                                }
                                if active(a, na) {
                                    a.scatter_add_inlined::<FMA>(done, tc, one);
                                }
                            } else {
                                map.vjp_pair(
                                    xa,
                                    xb,
                                    out,
                                    work,
                                    g,
                                    &mut [],
                                    &mut done[*sb..*sb + nb],
                                );
                            }
                        }
                        _ => {
                            let ga_len = if map_act_a { na } else { 0 };
                            let gb_len = if map_act_b { nb } else { 0 };
                            tc.clear();
                            tc.resize(ga_len + gb_len, 0.0);
                            let (ga, gb) = tc.split_at_mut(ga_len);
                            if is_hypot {
                                // SAFETY: `FMA == true` only inside `reverse_avx2` (`avx2,fma`).
                                unsafe {
                                    vmath_hypot_grad_inlined::<FMA>(xa, xb, out, g, ga, gb);
                                }
                            } else {
                                map.vjp_pair(xa, xb, out, work, g, ga, gb);
                            }
                            if map_act_a && active(a, na) {
                                a.scatter_add_inlined::<FMA>(done, ga, one);
                            }
                            if map_act_b && active(b, nb) {
                                b.scatter_add_inlined::<FMA>(done, gb, one);
                            }
                        }
                    }
                }
                Op::CondBranchBatch {
                    branch,
                    cols,
                    n_lanes,
                } => {
                    let nw = branch.batch_work_len(*n_lanes);
                    let work = &mut aux[batch.aux..batch.aux + nw];
                    if !work.is_empty()
                        && work[0].to_bits() == COND_BRANCH_ALL_THEN_FAST.to_bits()
                        && let Some(fast) = cond_branch_then_fast_kind(branch)
                    {
                        match fast {
                            CondBranchThenFast::Const(_) => {}
                            CondBranchThenFast::Un(op @ (UnOp::NormalLcdf | UnOp::NormalLccdf)) => {
                                if active(&cols[2], *n_lanes) {
                                    if HAS_SELECT
                                        && (!operand_all_finite(cols[2].read(vals, *n_lanes, ta))
                                            || !numenomics_core::simd::all_finite(out))
                                    {
                                        for (l, &gi) in g.iter().enumerate() {
                                            if gi == 0.0 {
                                                continue;
                                            }
                                            let pos = match &cols[2] {
                                                Index::Run(s) => *s + l,
                                                Index::Same(i) => *i,
                                                Index::List(ids) => ids[l] as usize,
                                            };
                                            if !constants.contains(&pos) {
                                                done[pos] +=
                                                    gi * un_derivative(op, vals[pos], out[l]);
                                            }
                                        }
                                    } else {
                                        match &cols[2] {
                                            Index::Run(s) => {
                                                let dst = &mut done[*s..*s + *n_lanes];
                                                let xa = &vals[*s..*s + *n_lanes];
                                                if op == UnOp::NormalLcdf {
                                                    // SAFETY: `FMA == true` only inside AVX2+FMA.
                                                    unsafe {
                                                        vmath_add_normal_lcdf_grad_inlined::<FMA>(
                                                            dst, g, xa, out,
                                                        );
                                                    }
                                                } else {
                                                    // SAFETY: `FMA == true` only inside AVX2+FMA.
                                                    unsafe {
                                                        vmath_add_normal_lccdf_grad_inlined::<FMA>(
                                                            dst, g, xa, out,
                                                        );
                                                    }
                                                }
                                            }
                                            other => {
                                                let xa = other.slice(vals, *n_lanes, ta);
                                                tb.clear();
                                                tb.resize(*n_lanes, 0.0);
                                                if op == UnOp::NormalLcdf {
                                                    // SAFETY: `FMA == true` only inside AVX2+FMA.
                                                    unsafe {
                                                        vmath_add_normal_lcdf_grad_inlined::<FMA>(
                                                            tb, g, xa, out,
                                                        );
                                                    }
                                                } else {
                                                    // SAFETY: `FMA == true` only inside AVX2+FMA.
                                                    unsafe {
                                                        vmath_add_normal_lccdf_grad_inlined::<FMA>(
                                                            tb, g, xa, out,
                                                        );
                                                    }
                                                }
                                                other.scatter_add_inlined::<FMA>(
                                                    done,
                                                    tb,
                                                    Operand::Same(1.0),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            CondBranchThenFast::Un(_) => unreachable!("matched by helper"),
                        }
                    } else {
                        // SAFETY: `FMA == true` is only instantiated inside the runtime-checked
                        // AVX2 + FMA runner.
                        unsafe {
                            branch.vjp_batch_cols_with_scratch::<FMA>(
                                cols,
                                *n_lanes,
                                constants.clone(),
                                done,
                                work,
                                g,
                                lane_scratch,
                            );
                        }
                    }
                }
                Op::SelectBatch {
                    cmp,
                    lhs,
                    rhs,
                    then_v,
                    else_v,
                } => {
                    if g.iter().all(|&gi| gi == 0.0) {
                        continue;
                    }
                    let act_t = active(then_v, n);
                    let act_e = active(else_v, n);
                    if !act_t && !act_e {
                        continue;
                    }
                    let a = lhs.read(vals, n, ta);
                    let b = rhs.read(vals, n, tb);
                    select_batch_reverse_operands(
                        *cmp, a, b, then_v, else_v, act_t, act_e, &constants, done, g,
                    );
                }
            }
        }
    }
}

#[inline]
fn call_args_fingerprint(args: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (args.len() as u64);
    for &a in args {
        h ^= u64::from(a);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn operand_all_finite(op: Operand<'_>) -> bool {
    match op {
        Operand::Same(v) => v.is_finite(),
        Operand::Slice(s) => numenomics_core::simd::all_finite(s),
    }
}

#[inline]
fn scatter_add_nonzero_g(
    idx: &Index,
    constants: &core::ops::Range<usize>,
    done: &mut [f64],
    g: &[f64],
    k: Operand<'_>,
) {
    for (l, &gi) in g.iter().enumerate() {
        if gi == 0.0 {
            continue;
        }
        let pos = match idx {
            Index::Run(s) => *s + l,
            Index::Same(i) => *i,
            Index::List(ids) => ids[l] as usize,
        };
        if !constants.contains(&pos) {
            let kv = match k {
                Operand::Slice(s) => s[l],
                Operand::Same(c) => c,
            };
            done[pos] += gi * kv;
        }
    }
}

/// Sentinel stored in `work[0]` when all lanes of an [`Op::CondBranchBatch`] took the
/// direct zero-copy `then` fast path (distinct from `-1.0`, `0.0`, and `1.0` used by the
/// general `SoA` lane path).
const COND_BRANCH_ALL_THEN_FAST: f64 = 2.0;

#[derive(Clone, Copy)]
enum CondBranchThenFast {
    Const(f64),
    Un(UnOp),
}

/// Recognizes single-output `CondBranch`es whose `then_prog` is either a pure constant or a
/// single `NormalLcdf` / `NormalLccdf` unary op on captured slot `0`, allowing all-`then`
/// batches to bypass `LaneScratch` gather/scatter completely.
#[inline]
fn cond_branch_then_fast_kind(branch: &CondBranch) -> Option<CondBranchThenFast> {
    if branch.n_out != 1 {
        return None;
    }
    let out_pos = branch.then_out[0] as usize;
    if branch.then_prog.batches.is_empty() {
        let c_idx = out_pos.checked_sub(branch.then_prog.n_slots)?;
        return branch
            .then_prog
            .constants
            .get(c_idx)
            .copied()
            .map(CondBranchThenFast::Const);
    }
    if branch.n_captured == 1 && branch.then_prog.batches.len() == 1 {
        let b0 = &branch.then_prog.batches[0];
        if b0.out == out_pos && b0.n == 1 {
            match &b0.op {
                Op::Steps(steps)
                    if steps.len() == 1
                        && steps[0].a == 0
                        && matches!(
                            steps[0].op,
                            OpKind::Un(UnOp::NormalLcdf | UnOp::NormalLccdf)
                        ) =>
                {
                    if let OpKind::Un(op) = steps[0].op {
                        return Some(CondBranchThenFast::Un(op));
                    }
                }
                Op::Un(
                    op @ (UnOp::NormalLcdf | UnOp::NormalLccdf),
                    Index::Run(0) | Index::Same(0),
                ) => {
                    return Some(CondBranchThenFast::Un(*op));
                }
                _ => {}
            }
        }
    }
    None
}

/// Returns `true` iff every lane `0..n_lanes` has finite `(lhs, rhs)` satisfying `cmp`.
#[inline]
fn cond_branch_all_then(
    cmp: CmpOp,
    lhs_idx: &Index,
    rhs_idx: &Index,
    n_lanes: usize,
    done: &[f64],
    ta: &mut Vec<f64>,
    tb: &mut Vec<f64>,
) -> bool {
    let lhs = lhs_idx.read(done, n_lanes, ta);
    let rhs = rhs_idx.read(done, n_lanes, tb);
    match (lhs, rhs) {
        (Operand::Slice(a), Operand::Same(b)) => {
            b.is_finite() && a.iter().all(|&x| x.is_finite() && cmp.eval(x, b))
        }
        (Operand::Same(a), Operand::Slice(b)) => {
            a.is_finite() && b.iter().all(|&y| y.is_finite() && cmp.eval(a, y))
        }
        (Operand::Slice(a), Operand::Slice(b)) => a
            .iter()
            .zip(b)
            .all(|(&x, &y)| x.is_finite() && y.is_finite() && cmp.eval(x, y)),
        (Operand::Same(a), Operand::Same(b)) => a.is_finite() && b.is_finite() && cmp.eval(a, b),
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn select_batch_forward_operands(
    cmp: CmpOp,
    a: Operand<'_>,
    b: Operand<'_>,
    t: Operand<'_>,
    e: Operand<'_>,
    out: &mut [f64],
) {
    for (l, dst) in out.iter_mut().enumerate() {
        let av = match a {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        let bv = match b {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        let tv = match t {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        let ev = match e {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        *dst = if av.is_nan() || bv.is_nan() {
            f64::NAN
        } else if cmp.eval(av, bv) {
            tv
        } else {
            ev
        };
    }
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn select_batch_reverse_operands(
    cmp: CmpOp,
    a: Operand<'_>,
    b: Operand<'_>,
    then_v: &Index,
    else_v: &Index,
    act_t: bool,
    act_e: bool,
    constants: &core::ops::Range<usize>,
    done: &mut [f64],
    g: &[f64],
) {
    for (l, &gi) in g.iter().enumerate() {
        if gi == 0.0 {
            continue;
        }
        let av = match a {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        let bv = match b {
            Operand::Slice(s) => s[l],
            Operand::Same(c) => c,
        };
        if av.is_nan() || bv.is_nan() {
            if act_t {
                let pt = match then_v {
                    Index::Run(s) => *s + l,
                    Index::Same(i) => *i,
                    Index::List(ids) => ids[l] as usize,
                };
                if !constants.contains(&pt) {
                    done[pt] += f64::NAN;
                }
            }
            if act_e {
                let pe = match else_v {
                    Index::Run(s) => *s + l,
                    Index::Same(i) => *i,
                    Index::List(ids) => ids[l] as usize,
                };
                if !constants.contains(&pe) {
                    done[pe] += f64::NAN;
                }
            }
        } else if cmp.eval(av, bv) {
            if act_t {
                let pt = match then_v {
                    Index::Run(s) => *s + l,
                    Index::Same(i) => *i,
                    Index::List(ids) => ids[l] as usize,
                };
                if !constants.contains(&pt) {
                    done[pt] += gi;
                }
            }
        } else if act_e {
            let pe = match else_v {
                Index::Run(s) => *s + l,
                Index::Same(i) => *i,
                Index::List(ids) => ids[l] as usize,
            };
            if !constants.contains(&pe) {
                done[pe] += gi;
            }
        }
    }
}

/// `c + sum_k coef_k z_{atom_k}` with atoms ascending.
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub(crate) c: f64,
    pub(crate) terms: Vec<(u32, f64)>,
}

/// One [`ArrayMap`] applied to earlier nodes. Its outputs are the slots
/// `first..first + map.n_out()`, numbered after the slots of the program.
#[derive(Clone, Debug)]
struct Call {
    map: Arc<ArrayMap>,
    args: Vec<u32>,
    // All outputs of an unconditional map share the same domain checks.
    // The builder only appends nodes, so this set cannot change.
    witnesses: std::sync::OnceLock<Vec<u32>>,
    first: usize,
}

/// Hash-consed tape under construction, simplified as it grows.
#[derive(Clone, Debug, Default)]
pub(crate) struct ProgramBuilder {
    tape: LocalTape,
    n_slots: usize,
    /// Known intervals of the slots; unknown past the end.
    slot_ranges: Vec<(f64, f64)>,
    calls: Vec<Call>,
    /// Hash-bucketed CSE index over `calls` (keyed by argument-slice fingerprint) so
    /// plated `ArrayMap` calls deduplicate in `O(1)` instead of `O(|calls|)`.
    call_cse: HashMap<u64, Vec<usize>>,
    /// Intervals of the first nodes; the rest is computed on demand.
    ranges: Vec<(f64, f64)>,
    /// IR optimization pass flags.
    pub(crate) opt_flags: ProgramOptFlags,
}

impl ProgramBuilder {
    /// A program of `n_slots` inputs, input `i` known to lie in `slot_ranges[i]`.
    pub(crate) fn new(n_slots: usize, slot_ranges: Vec<(f64, f64)>) -> Self {
        Self {
            n_slots,
            slot_ranges,
            opt_flags: ProgramOptFlags::default(),
            ..Self::default()
        }
    }

    /// Override IR optimization flags on this builder.
    pub(crate) fn set_opt_flags(&mut self, flags: ProgramOptFlags) {
        self.opt_flags = flags;
    }

    /// Current IR optimization flags on this builder.
    pub(crate) const fn opt_flags(&self) -> ProgramOptFlags {
        self.opt_flags
    }

    pub(crate) fn node(&self, id: u32) -> TNode {
        self.tape.nodes[id as usize]
    }

    pub(crate) fn n_nodes(&self) -> usize {
        self.tape.nodes.len()
    }

    pub(crate) fn calls_len(&self) -> usize {
        self.calls.len()
    }

    pub(crate) fn call_info(&self, idx: usize) -> (&ArrayMap, &[u32], usize) {
        let c = &self.calls[idx];
        (&c.map, &c.args, c.first)
    }

    pub(crate) fn call_index_of(&self, id: u32) -> Option<(usize, usize)> {
        let TNode::Slot(s) = self.node(id) else {
            return None;
        };
        let c = self.call_index(s)?;
        Some((c, s - self.calls[c].first))
    }

    pub(crate) fn as_const(&self, id: u32) -> Option<f64> {
        match self.node(id) {
            TNode::Const(x) => Some(x),
            _ => None,
        }
    }

    pub(crate) fn constant(&mut self, x: f64) -> u32 {
        self.tape.push_const(x)
    }

    pub(crate) fn slot(&mut self, s: usize) -> u32 {
        self.tape.push_expr(&Expr::Slot(s))
    }

    /// Apply `map`; returns one node per output.
    ///
    /// When every argument is a compile-time constant (`Stage::Data` / `Static`), evaluates
    /// `map` once at lower time and returns constant nodes so pure data-stage array maps
    /// (e.g. `Cholesky`, `SolveLower`, `Eigen`, `MatMul`, `ConstMatMul`, `Hypot`,
    /// `LogSumExpRows`, `CondBranch`, `Rk45`) are never recomputed on every leapfrog step.
    pub(crate) fn call(&mut self, map: ArrayMap, args: Vec<u32>) -> Vec<u32> {
        debug_assert_eq!(args.len(), map.n_in());
        let n_out = map.n_out();
        if !args.is_empty() && args.iter().all(|&id| self.as_const(id).is_some()) {
            let inputs: Vec<f64> = args
                .iter()
                .map(|&id| self.as_const(id).expect("checked constant"))
                .collect();
            let mut out = vec![0.0; n_out];
            let mut work = vec![0.0; map.n_work()];
            map.forward_mode::<false>(&inputs, &mut out, &mut work);
            if out.iter().all(|v| v.is_finite()) {
                return out.into_iter().map(|v| self.constant(v)).collect();
            }
        }
        let key = call_args_fingerprint(&args);
        let found = self.call_cse.get(&key).and_then(|bucket| {
            bucket
                .iter()
                .copied()
                .find(|&idx| self.calls[idx].args == args && *self.calls[idx].map == map)
        });
        let first = if let Some(idx) = found {
            self.calls[idx].first
        } else {
            let last = self.calls.last();
            let first = last.map_or(self.n_slots, |c| c.first + c.map.n_out());
            let idx = self.calls.len();
            self.calls.push(Call {
                map: Arc::new(map),
                witnesses: std::sync::OnceLock::new(),
                args,
                first,
            });
            self.call_cse.entry(key).or_default().push(idx);
            first
        };
        (first..first + n_out).map(|s| self.slot(s)).collect()
    }

    /// Call and output number behind a node, if it is the result of an [`ArrayMap`].
    pub(crate) fn output_of(&self, id: u32) -> Option<(&ArrayMap, &[u32], usize)> {
        let TNode::Slot(s) = self.node(id) else {
            return None;
        };
        let c = &self.calls[self.call_index(s)?];
        Some((&c.map, &c.args, s - c.first))
    }

    fn call_index(&self, slot: usize) -> Option<usize> {
        self.calls
            .partition_point(|c| c.first <= slot)
            .checked_sub(1)
    }

    pub(crate) fn un(&mut self, op: UnOp, a: u32) -> u32 {
        if let Some(x) = self.as_const(a) {
            return self.constant(apply_un(op, &x));
        }
        match (op, self.node(a)) {
            (UnOp::Neg, TNode::Un(UnOp::Neg, x)) | (UnOp::Ln, TNode::Un(UnOp::Exp, x)) => x,
            (UnOp::Ln, _) if self.splits_under_ln(a, 4) => self.split_ln(a),
            (UnOp::Square, TNode::Un(UnOp::Sqrt, x)) if self.range(x).0 >= 0.0 => x,
            (UnOp::PowI(0), _) => self.constant(1.0),
            (UnOp::PowI(1), _) => a,
            (UnOp::PowI(2), _) => self.un(UnOp::Square, a),
            (UnOp::PowI(-1), _) => self.un(UnOp::Recip, a),
            // `ln sigmoid(x) = -softplus(-x)` (pudding `log_sigmoid_eq_sub_softplus`) avoids
            // catastrophic cancellation in `x - softplus(x)` for `x > 0` while sharing the
            // batched `UnOp::Softplus` kernel.
            (UnOp::LogSigmoid, _) => {
                let neg_a = self.un(UnOp::Neg, a);
                let s = self.tape.push_un(UnOp::Softplus, neg_a);
                self.un(UnOp::Neg, s)
            }
            _ => self.tape.push_un(op, a),
        }
    }

    /// Whether `ln` of this node is a combination of logarithms that are as cheap and more
    /// likely to be shared: powers, exponentials, and products of those with inputs and
    /// constants. Every factor must be known to be nonnegative.
    fn splits_under_ln(&mut self, id: u32, depth: u32) -> bool {
        match self.node(id) {
            TNode::Un(UnOp::Sqrt | UnOp::Exp, _) => true,
            TNode::Un(UnOp::Square | UnOp::PowI(_), x) => self.range(x).0 >= 0.0,
            TNode::Bin(BinOp::Mul | BinOp::Div, a, b) if depth > 0 => [a, b].into_iter().all(|x| {
                let input = matches!(self.node(x), TNode::Const(_) | TNode::Slot(_));
                self.range(x).0 >= 0.0 && (input || self.splits_under_ln(x, depth - 1))
            }),
            _ => false,
        }
    }

    /// `ln` of a node accepted by [`Self::splits_under_ln`].
    fn split_ln(&mut self, id: u32) -> u32 {
        let (k, x) = match self.node(id) {
            TNode::Un(UnOp::Sqrt, x) => (0.5, x),
            TNode::Un(UnOp::Square, x) => (2.0, x),
            TNode::Un(UnOp::PowI(k), x) => (f64::from(k), x),
            TNode::Bin(op, a, b) => {
                let (a, b) = (self.un(UnOp::Ln, a), self.un(UnOp::Ln, b));
                let combine = if op == BinOp::Mul {
                    BinOp::Add
                } else {
                    BinOp::Sub
                };
                return self.bin(combine, a, b);
            }
            node => unreachable!("{node:?} does not split"),
        };
        let (k, l) = (self.constant(k), self.un(UnOp::Ln, x));
        self.bin(BinOp::Mul, k, l)
    }

    #[allow(clippy::float_cmp)] // Exact algebraic identities.
    pub(crate) fn bin(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        // One order for commuting operands (constants last) finds more equal operations and
        // makes the operands of a batch more regular.
        let key = |id: u32| (self.as_const(id).is_some(), id);
        let swap =
            matches!(op, BinOp::Add | BinOp::Mul | BinOp::Max | BinOp::Min) && key(a) > key(b);
        let (a, b) = if swap { (b, a) } else { (a, b) };
        match (op, self.as_const(a), self.as_const(b)) {
            (_, Some(x), Some(y)) => self.constant(apply_bin(op, x, y)),
            (BinOp::Add | BinOp::Sub, _, Some(0.0)) | (BinOp::Mul | BinOp::Div, _, Some(1.0)) => a,
            (BinOp::Max | BinOp::Min, _, _) if a == b => a,
            (BinOp::Max, _, Some(y)) if !y.is_nan() && self.range(a).0 >= y => a,
            (BinOp::Min, _, Some(y)) if !y.is_nan() && self.range(a).1 <= y => a,
            _ => self.tape.push_bin(op, a, b),
        }
    }

    /// Matches `{a, b} = {c * p, c * (1.0 - p)}` on the hash-consed tape ONLY when both `c` and
    /// `p` are the exact same graph nodes (`u32` IDs), returning `Some(c)`.
    ///
    /// Used strictly by `Beta(a, b)` where both `a` and `b` remain guarded by positivity checks
    /// and `-lgamma(a) - lgamma(b)`, preserving exact NaN and boundary (`p = 0` or `1`) rejection.
    #[allow(clippy::float_cmp)]
    pub(crate) fn match_complement_mul_sum(&self, a: u32, b: u32) -> Option<u32> {
        let TNode::Bin(BinOp::Mul, a0, a1) = self.node(a) else {
            return None;
        };
        let TNode::Bin(BinOp::Mul, b0, b1) = self.node(b) else {
            return None;
        };
        let is_one_minus = |cand: u32, p: u32| -> bool {
            matches!(
                self.node(cand),
                TNode::Bin(BinOp::Sub, lhs, rhs) if self.as_const(lhs) == Some(1.0) && rhs == p
            )
        };
        for (ca, pa) in [(a0, a1), (a1, a0)] {
            for (cb, pb) in [(b0, b1), (b1, b0)] {
                if ca == cb && (is_one_minus(pb, pa) || is_one_minus(pa, pb)) {
                    return Some(ca);
                }
            }
        }
        None
    }

    /// Expression standing for a node, understood by [`Self::expr`]. Using it in place of the
    /// expression the node was built from keeps expressions small however long the
    /// computation gets.
    pub(crate) fn handle(&self, id: u32) -> Expr {
        match self.node(id) {
            TNode::Const(x) => Expr::Const(x),
            TNode::Slot(s) if s < self.n_slots => Expr::Slot(s),
            _ => Expr::Slot(self.n_slots + id as usize),
        }
    }

    /// Node behind slot `s` of an expression: an input, or a node named by [`Self::handle`].
    fn resolve(&mut self, s: usize) -> u32 {
        match s.checked_sub(self.n_slots) {
            None => self.slot(s),
            Some(id) => node_id(id),
        }
    }

    /// Append an expression.
    ///
    /// # Errors
    /// Returns the reason if the expression has an unbound hole.
    pub(crate) fn expr(&mut self, e: &Expr) -> Result<u32, String> {
        if let Some(id) = self.shallow(e, 6) {
            return Ok(id);
        }
        let mut tape = LocalTape::new();
        let root = tape.push_expr(e);
        Ok(self.import(&tape)?[root as usize])
    }

    /// Append an expression of limited depth without the bookkeeping for shared parts.
    fn shallow(&mut self, e: &Expr, depth: u32) -> Option<u32> {
        match e {
            Expr::Const(x) => Some(self.constant(*x)),
            Expr::Slot(s) => Some(self.resolve(*s)),
            Expr::Un(op, a) if depth > 0 => {
                let a = self.shallow(a, depth - 1)?;
                Some(self.un(*op, a))
            }
            Expr::Bin(op, a, b) if depth > 0 => {
                let a = self.shallow(a, depth - 1)?;
                let b = self.shallow(b, depth - 1)?;
                Some(self.bin(*op, a, b))
            }
            _ => None,
        }
    }

    /// Interval containing the node's value whenever it is not NaN. Rounding is monotone, so
    /// the endpoints computed for `+ - * /` and `sqrt` bound the rounded results as well.
    pub(crate) fn range(&mut self, id: u32) -> (f64, f64) {
        while self.ranges.len() <= id as usize {
            let (lo, hi) = self.node_range(self.tape.nodes[self.ranges.len()]);
            let known = !(lo.is_nan() || hi.is_nan());
            self.ranges.push(if known { (lo, hi) } else { ANY });
        }
        self.ranges[id as usize]
    }

    /// Interval of a node from those of its operands.
    fn node_range(&self, node: TNode) -> (f64, f64) {
        const NONNEGATIVE: (f64, f64) = (0.0, f64::INFINITY);
        let at = |id: u32| self.ranges[id as usize];
        match node {
            TNode::Const(x) => (x, x),
            TNode::Hole => ANY,
            TNode::Slot(s) => match self.call_index(s) {
                Some(c) => self.calls[c].map.range(s - self.calls[c].first),
                None => self.slot_ranges.get(s).copied().unwrap_or(ANY),
            },
            TNode::Un(op, a) => {
                let (lo, hi) = at(a);
                match op {
                    UnOp::Neg => (-hi, -lo),
                    UnOp::Sqrt => (lo.max(0.0).sqrt(), hi.sqrt()),
                    UnOp::Square | UnOp::Abs if lo >= 0.0 => (apply_un(op, &lo), apply_un(op, &hi)),
                    UnOp::Square | UnOp::Abs | UnOp::Exp | UnOp::Softplus | UnOp::Log1pSq => {
                        NONNEGATIVE
                    }
                    UnOp::Sigmoid => (0.0, 1.0),
                    UnOp::BesselIve(k) if lo >= 0.0 || (k.unsigned_abs() & 1) == 0 => (0.0, 1.0),
                    UnOp::PowI(k) if k > 0 && lo >= 0.0 && hi <= 1.0 => (0.0, 1.0),
                    UnOp::PowI(_) | UnOp::Recip | UnOp::Ln1p if lo >= 0.0 => NONNEGATIVE,
                    UnOp::BesselIve(_) | UnOp::Sin | UnOp::Cos => (-1.0, 1.0),
                    UnOp::Atan => (lo.atan(), hi.atan()),
                    UnOp::AssertPosFinite => (0.0, 0.0),
                    _ => ANY,
                }
            }
            TNode::Bin(op, a, b) => {
                let ((al, ah), (bl, bh)) = (at(a), at(b));
                match op {
                    BinOp::Add => (al + bl, ah + bh),
                    BinOp::Sub => (al - bh, ah - bl),
                    BinOp::Mul => {
                        // `0 * inf` is only reached at the closed end of an interval.
                        let mul = |x: f64, y: f64| if x == 0.0 || y == 0.0 { 0.0 } else { x * y };
                        let p = [mul(al, bl), mul(al, bh), mul(ah, bl), mul(ah, bh)];
                        let min = p.iter().copied().fold(f64::INFINITY, f64::min);
                        (min, p.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                    }
                    BinOp::Div if al >= 0.0 && bl >= 0.0 => NONNEGATIVE,
                    BinOp::Log1pSqDiv if bl >= 0.0 => NONNEGATIVE,
                    BinOp::Max => (al.max(bl), ah.max(bh)),
                    BinOp::Min => (al.min(bl), ah.min(bh)),
                    _ => ANY,
                }
            }
        }
    }

    /// Nodes for the derivatives of `root` with respect to the nodes `wrt`; `None` where the
    /// derivative is identically zero.
    ///
    /// # Errors
    /// Names the operation without a symbolic derivative.
    pub(crate) fn gradient(&mut self, root: u32, wrt: &[u32]) -> Result<Vec<Option<u32>>, String> {
        let mut pending = BTreeMap::from([(root, self.constant(1.0))]);
        let mut out = vec![None; wrt.len()];
        // Operands precede their node, so the largest pending adjoint is complete.
        while let Some((id, g)) = pending.pop_last() {
            if let Some(i) = wrt.iter().position(|&w| w == id) {
                out[i] = Some(g);
                continue;
            }
            let mut parts: Vec<(u32, u32)> = Vec::with_capacity(2);
            match self.node(id) {
                TNode::Const(_) | TNode::Hole => {}
                TNode::Slot(_) => {
                    if self.call_index_of(id).is_some() {
                        return Err("no symbolic derivative of ArrayMap call".into());
                    }
                }
                TNode::Un(op, x) => {
                    if matches!(op, UnOp::AssertPosFinite | UnOp::PowI(0)) {
                        continue;
                    }
                    let one = self.constant(1.0);
                    let d = match op {
                        UnOp::Neg => self.constant(-1.0),
                        UnOp::Exp => id,
                        UnOp::Ln => self.un(UnOp::Recip, x),
                        UnOp::Sqrt => {
                            let half = self.constant(0.5);
                            self.bin(BinOp::Div, half, id)
                        }
                        UnOp::Square => self.bin(BinOp::Add, x, x),
                        UnOp::Recip => {
                            let sq = self.un(UnOp::Square, id);
                            self.un(UnOp::Neg, sq)
                        }
                        UnOp::PowI(k) => {
                            let (k, p) =
                                (self.constant(f64::from(k)), self.un(UnOp::PowI(k - 1), x));
                            self.bin(BinOp::Mul, k, p)
                        }
                        UnOp::Sin => self.un(UnOp::Cos, x),
                        UnOp::Cos => {
                            let s = self.un(UnOp::Sin, x);
                            self.un(UnOp::Neg, s)
                        }
                        UnOp::Atan => {
                            let x2 = self.un(UnOp::Square, x);
                            let denom = self.bin(BinOp::Add, one, x2);
                            self.un(UnOp::Recip, denom)
                        }
                        UnOp::Ln1p => {
                            let y = self.bin(BinOp::Add, one, x);
                            self.un(UnOp::Recip, y)
                        }
                        UnOp::Log1pSq => {
                            // Overflow-free `2 x / (1 + x^2)`: for `|x| > 1`, evaluate via
                            // `inv = 1 / x` as `2 * inv / (1 + inv^2)` so `x = 1e200` gives
                            // exact `2e-200` and `x = +-inf` gives `+-0.0`.
                            let ax = self.un(UnOp::Abs, x);
                            let mut b_then = Self::new(1, Vec::new());
                            let tx = b_then.slot(0);
                            let t_one = b_then.constant(1.0);
                            let inv = b_then.un(UnOp::Recip, tx);
                            let two_inv = b_then.bin(BinOp::Add, inv, inv);
                            let r2 = b_then.un(UnOp::Square, inv);
                            let denom_hi = b_then.bin(BinOp::Add, t_one, r2);
                            let out_hi = b_then.bin(BinOp::Div, two_inv, denom_hi);
                            let (then_prog, then_pos) = b_then.finish(&[out_hi]);

                            let mut b_else = Self::new(1, Vec::new());
                            let ex = b_else.slot(0);
                            let e_one = b_else.constant(1.0);
                            let two_x = b_else.bin(BinOp::Add, ex, ex);
                            let x2 = b_else.un(UnOp::Square, ex);
                            let denom_lo = b_else.bin(BinOp::Add, e_one, x2);
                            let out_lo = b_else.bin(BinOp::Div, two_x, denom_lo);
                            let (else_prog, else_pos) = b_else.finish(&[out_lo]);

                            let br = CondBranch {
                                cmp: CmpOp::Gt,
                                n_captured: 1,
                                n_out: 1,
                                then_prog,
                                then_out: vec![then_pos[out_hi as usize]],
                                else_prog,
                                else_out: vec![else_pos[out_lo as usize]],
                            };
                            self.call(ArrayMap::CondBranch(Box::new(br)), vec![ax, one, x])[0]
                        }
                        UnOp::Expm1 => self.bin(BinOp::Add, id, one),
                        UnOp::Softplus => self.un(UnOp::Sigmoid, x),
                        UnOp::Sigmoid => {
                            let q = self.bin(BinOp::Sub, one, id);
                            self.bin(BinOp::Mul, id, q)
                        }
                        UnOp::LogSigmoid => {
                            let neg_x = self.un(UnOp::Neg, x);
                            self.un(UnOp::Sigmoid, neg_x)
                        }
                        op => return Err(format!("no symbolic derivative of {op:?}")),
                    };
                    parts.push((x, self.bin(BinOp::Mul, g, d)));
                }
                TNode::Bin(op, a, b) => match op {
                    BinOp::Add => parts.extend([(a, g), (b, g)]),
                    BinOp::Sub => parts.extend([(a, g), (b, self.un(UnOp::Neg, g))]),
                    BinOp::Mul => {
                        parts.push((a, self.bin(BinOp::Mul, g, b)));
                        parts.push((b, self.bin(BinOp::Mul, g, a)));
                    }
                    BinOp::Div => {
                        let ga = self.bin(BinOp::Div, g, b);
                        let gv = self.bin(BinOp::Mul, ga, id);
                        parts.extend([(a, ga), (b, self.un(UnOp::Neg, gv))]);
                    }
                    BinOp::LogAddExp => {
                        let amb = self.bin(BinOp::Sub, a, b);
                        let bma = self.bin(BinOp::Sub, b, a);
                        let sa = self.un(UnOp::Sigmoid, amb);
                        let sb = self.un(UnOp::Sigmoid, bma);
                        parts.push((a, self.bin(BinOp::Mul, g, sa)));
                        parts.push((b, self.bin(BinOp::Mul, g, sb)));
                    }
                    BinOp::Log1pSqDiv => {
                        let abs_a = self.un(UnOp::Abs, a);
                        let sqrt_b = self.un(UnOp::Sqrt, b);
                        let mut b_then = Self::new(3, Vec::new());
                        let (ta, tb, ts) = (b_then.slot(0), b_then.slot(1), b_then.slot(2));
                        let t_one = b_then.constant(1.0);
                        let t_two = b_then.constant(2.0);
                        let t_neg_one = b_then.constant(-1.0);
                        let r = b_then.bin(BinOp::Div, ts, ta);
                        let r2 = b_then.un(UnOp::Square, r);
                        let q = b_then.bin(BinOp::Add, t_one, r2);
                        let two_over_q = b_then.bin(BinOp::Div, t_two, q);
                        let da_hi = b_then.bin(BinOp::Div, two_over_q, ta);
                        let neg_one_over_q = b_then.bin(BinOp::Div, t_neg_one, q);
                        let db_hi = b_then.bin(BinOp::Div, neg_one_over_q, tb);
                        let (then_prog, then_pos) = b_then.finish(&[da_hi, db_hi]);

                        let mut b_else = Self::new(3, Vec::new());
                        let (ea, eb, es) = (b_else.slot(0), b_else.slot(1), b_else.slot(2));
                        let e_one = b_else.constant(1.0);
                        let t = b_else.bin(BinOp::Div, ea, es);
                        let t2 = b_else.un(UnOp::Square, t);
                        let p = b_else.bin(BinOp::Add, e_one, t2);
                        let w = b_else.bin(BinOp::Div, ea, eb);
                        let two_w = b_else.bin(BinOp::Add, w, w);
                        let da_lo = b_else.bin(BinOp::Div, two_w, p);
                        let w_over_p = b_else.bin(BinOp::Div, w, p);
                        let neg_w_over_p = b_else.un(UnOp::Neg, w_over_p);
                        let db_lo = b_else.bin(BinOp::Mul, neg_w_over_p, w);
                        let (else_prog, else_pos) = b_else.finish(&[da_lo, db_lo]);

                        let br = CondBranch {
                            cmp: CmpOp::Gt,
                            n_captured: 3,
                            n_out: 2,
                            then_prog,
                            then_out: vec![then_pos[da_hi as usize], then_pos[db_hi as usize]],
                            else_prog,
                            else_out: vec![else_pos[da_lo as usize], else_pos[db_lo as usize]],
                        };
                        let outs = self.call(
                            ArrayMap::CondBranch(Box::new(br)),
                            vec![abs_a, sqrt_b, a, b, sqrt_b],
                        );
                        let nu_guard = self.un(UnOp::AssertPosFinite, b);
                        let da = self.bin(BinOp::Add, outs[0], nu_guard);
                        let db = self.bin(BinOp::Add, outs[1], nu_guard);
                        parts.push((a, self.bin(BinOp::Mul, g, da)));
                        parts.push((b, self.bin(BinOp::Mul, g, db)));
                    }
                    op => return Err(format!("no symbolic derivative of {op:?}")),
                },
            }
            for (x, d) in parts {
                let sum = match pending.get(&x) {
                    Some(&s) => self.bin(BinOp::Add, s, d),
                    None => d,
                };
                pending.insert(x, sum);
            }
        }
        Ok(out)
    }

    /// Harvests every `UnOp::AssertPosFinite` reachable from `root` without descending into
    /// conditional branch arms (which only execute when taken). Used when `linearize` drops
    /// a zero-multiplied or cancelled subtree (`0.0 * L`, `L - L`) so domain witnesses survive.
    fn collect_assert_pos_finite(
        &self,
        roots: &[u32],
        seen: &mut std::collections::BTreeSet<u32>,
        out: &mut std::collections::BTreeSet<u32>,
        populate_cache: bool,
    ) {
        let mut stack = roots.to_vec();
        let mut expanded = std::collections::BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match self.node(id) {
                TNode::Un(UnOp::AssertPosFinite, _) => {
                    out.insert(id);
                }
                TNode::Un(_, a) => stack.push(a),
                TNode::Bin(_, a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                TNode::Slot(_) => {
                    if let Some((ci, out_idx)) = self.call_index_of(id) {
                        let (map, args, _) = self.call_info(ci);
                        match map {
                            // Only the condition operands (lhs, rhs) execute unconditionally;
                            // captured branch inputs belong to conditional arms.
                            ArrayMap::CondBranch(_) => {
                                stack.extend_from_slice(&args[..args.len().min(2)]);
                            }
                            ArrayMap::CondBranchBatch { .. } => {}
                            ArrayMap::SelectBatch { n_lanes, .. } => {
                                if out_idx < *n_lanes && *n_lanes + out_idx < args.len() {
                                    stack.push(args[out_idx]);
                                    stack.push(args[*n_lanes + out_idx]);
                                }
                            }
                            _ if args.len() >= 64 && map.n_out() > 1 => {
                                // A zero weight in a sparse design can reach an entire
                                // matrix product. Traverse that call once, not once per
                                // observation. Never recurse through nested cache misses.
                                if !expanded.insert(ci) {
                                    continue;
                                }
                                let cache = &self.calls[ci].witnesses;
                                if populate_cache {
                                    let ids = cache.get_or_init(|| {
                                        let mut found = std::collections::BTreeSet::new();
                                        self.collect_assert_pos_finite(
                                            args,
                                            &mut std::collections::BTreeSet::new(),
                                            &mut found,
                                            false,
                                        );
                                        found.into_iter().collect()
                                    });
                                    out.extend(ids.iter().copied());
                                } else if let Some(ids) = cache.get() {
                                    out.extend(ids.iter().copied());
                                } else {
                                    stack.extend_from_slice(args);
                                }
                            }
                            _ => stack.extend_from_slice(args),
                        }
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }
    }

    /// Rewrite `sum_k coef_k node_k` as a constant plus coefficients of nodes that are not
    /// themselves linear combinations.
    pub(crate) fn linearize(&self, seeds: &[(u32, f64)]) -> Row {
        let mut work: BTreeMap<u32, f64> = BTreeMap::new();
        let mut row = Row {
            c: 0.0,
            terms: Vec::new(),
        };
        let mut harvested_seen = std::collections::BTreeSet::new();
        let mut harvested_witnesses = std::collections::BTreeSet::new();
        for &(id, k) in seeds {
            *work.entry(id).or_default() += k;
        }
        // Operands precede their node, so the largest pending id has its final coefficient.
        while let Some((id, k)) = work.pop_last() {
            // Preserve `AssertPosFinite` with fixed `+1.0` weight so subtracting two terms
            // that share a scale (`normal_lpdf(y, 0, s) - normal_lpdf(y, 1, s)`) or scaling
            // by `-1.0` never cancels or drops the domain witness.
            if matches!(self.node(id), TNode::Un(UnOp::AssertPosFinite, _)) {
                harvested_witnesses.insert(id);
                continue;
            }
            if k == 0.0 {
                // Subtree was zero-multiplied (`0.0 * L`) or cancelled (`L - L`): harvest any
                // nested `AssertPosFinite` witnesses before dropping it.
                self.collect_assert_pos_finite(
                    &[id],
                    &mut harvested_seen,
                    &mut harvested_witnesses,
                    true,
                );
                continue;
            }
            // Keep `2 * sigmoid(2 * x) - 1` intact so `lay_out` fuses it into exact `Op::Tanh`
            // instead of splitting `-1` into `row.c` (which cancels small `|x|` like `1e-308` to 0).
            if self.match_tanh(id).is_some() {
                row.terms.push((id, k));
                continue;
            }
            let mut add = |id: u32, k: f64| *work.entry(id).or_default() += k;
            match self.node(id) {
                TNode::Const(x) => row.c += k * x,
                TNode::Un(UnOp::Neg, a) => add(a, -k),
                TNode::Bin(BinOp::Add, a, b) => {
                    add(a, k);
                    add(b, k);
                }
                TNode::Bin(BinOp::Sub, a, b) => {
                    add(a, k);
                    add(b, -k);
                }
                TNode::Bin(BinOp::Mul, a, b) if self.as_const(a).is_some() => {
                    add(b, k * self.as_const(a).unwrap_or_default());
                }
                TNode::Bin(BinOp::Mul, a, b) if self.as_const(b).is_some() => {
                    add(a, k * self.as_const(b).unwrap_or_default());
                }
                TNode::Bin(BinOp::Div, a, b) if self.as_const(b).is_some() => {
                    add(a, k / self.as_const(b).unwrap_or_default());
                }
                _ => row.terms.push((id, k)),
            }
        }
        row.terms.reverse();
        if !harvested_witnesses.is_empty() {
            for id in harvested_witnesses {
                row.terms.push((id, 1.0));
            }
            row.terms.sort_unstable_by_key(|t| t.0);
        }
        row
    }

    /// Node computing `row`.
    pub(crate) fn materialize(&mut self, row: &Row) -> u32 {
        let mut acc = self.constant(row.c);
        for &(id, k) in &row.terms {
            let k = self.constant(k);
            let t = self.bin(BinOp::Mul, k, id);
            acc = self.bin(BinOp::Add, acc, t);
        }
        acc
    }

    /// Append another tape whose slots are inputs or handles; returns the node of each of its
    /// nodes.
    pub(crate) fn import(&mut self, tape: &LocalTape) -> Result<Vec<u32>, String> {
        self.import_with(tape, |b, s| Ok(b.resolve(s)))
    }

    /// Append another tape, slot `s` of which is the node `slot(self, s)`; returns the node of
    /// each of its nodes.
    pub(crate) fn import_with(
        &mut self,
        tape: &LocalTape,
        slot: impl Fn(&mut Self, usize) -> Result<u32, String>,
    ) -> Result<Vec<u32>, String> {
        let mut map: Vec<u32> = Vec::with_capacity(tape.nodes.len());
        for n in &tape.nodes {
            let id = match *n {
                TNode::Const(x) => self.constant(x),
                TNode::Slot(s) => slot(self, s)?,
                TNode::Hole => return Err("unbound hole".into()),
                TNode::Un(op, a) => self.un(op, map[a as usize]),
                TNode::Bin(op, a, b) => self.bin(op, map[a as usize], map[b as usize]),
            };
            map.push(id);
        }
        Ok(map)
    }

    /// Lay out everything `roots` depend on. Returns the program and the value position of
    /// each node (`u32::MAX` for unused ones).
    pub(crate) fn finish(self, roots: &[u32]) -> (Program, Vec<u32>) {
        let n = self.tape.nodes.len();
        let mut id_map: Vec<u32> = (0..node_id(n)).collect();
        let mut cur_roots = roots.to_vec();
        let mut builder = self;
        for (enabled, pass) in [
            (
                builder.opt_flags.fuse_recurrences,
                Self::fuse_recurrences_pass as fn(&mut Self, &[u32]) -> HashMap<u32, u32>,
            ),
            (builder.opt_flags.fuse_hmm, Self::fuse_hmm_pass),
            (
                builder.opt_flags.fuse_log_sum_exp,
                Self::fuse_log_sum_exp_pass,
            ),
            (
                builder.opt_flags.fuse_plate_maps,
                Self::fuse_plate_maps_pass,
            ),
            (builder.opt_flags.hoist_inv_div, Self::hoist_inv_div_pass),
        ] {
            if !enabled {
                continue;
            }
            let replaced = pass(&mut builder, &cur_roots);
            if !replaced.is_empty() {
                let (next_builder, new_id) = builder.substituted(&cur_roots, &replaced);
                for id in &mut id_map {
                    if *id != u32::MAX {
                        *id = new_id.get(*id as usize).copied().unwrap_or(u32::MAX);
                    }
                }
                cur_roots = cur_roots.iter().map(|&r| new_id[r as usize]).collect();
                builder = next_builder;
            }
        }
        let (program, position) = if builder.opt_flags.sparse_rows {
            builder.lay_out_fused(&cur_roots)
        } else {
            builder.lay_out(&cur_roots)
        };
        let old_position = |&id: &u32| position.get(id as usize).copied().unwrap_or(u32::MAX);
        (program, id_map.iter().map(old_position).collect())
    }

    /// Trace dependencies, expanding each array call at most once even
    /// when many output slots are live. A stopped output does not mark
    /// its siblings or prevent a later live sibling from expanding.
    fn reachable(&self, from: impl Iterator<Item = u32>, stop: impl Fn(u32) -> bool) -> Vec<bool> {
        let n = self.tape.nodes.len();
        let mut reachable = vec![false; n];
        for r in from {
            reachable[r as usize] = true;
        }
        let mut expanded = vec![false; self.calls.len()];
        for i in (0..n).rev() {
            if !reachable[i] || stop(node_id(i)) {
                continue;
            }
            match self.tape.nodes[i] {
                TNode::Un(_, a) => reachable[a as usize] = true,
                TNode::Bin(_, a, b) => {
                    reachable[a as usize] = true;
                    reachable[b as usize] = true;
                }
                TNode::Slot(s) => {
                    if let Some(c) = self.call_index(s)
                        && !expanded[c]
                    {
                        expanded[c] = true;
                        for &a in &self.calls[c].args {
                            reachable[a as usize] = true;
                        }
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }
        reachable
    }

    /// Hoist compile-time constant reciprocals (`a / c -> a * (1 / c)`) when `|c| >= 1.0` and
    /// both `c` and `1.0 / c` are normal finite floats:
    /// - Because `c` is constant, zero adjoint or HVP flows into `1 / c` (completely immune to
    ///   shared-`inv` reverse-AD sum overflow and `2 * inv^3` HVP overflow).
    /// - Because `|1 / c| <= 1.0`, `a * (1 / c)` can never overflow a finite `a`.
    ///
    /// Constant divisors with `|c| < 1.0` and all dynamic loop-invariant divisors stay `BinOp::Div`
    /// and are accelerated by the runtime-guarded overflow-safe reciprocal fast path in
    /// `Program::forward`/`reverse` and `plate_batch.rs`.
    fn hoist_inv_div_pass(&mut self, roots: &[u32]) -> HashMap<u32, u32> {
        let n = self.tape.nodes.len();
        if !self
            .tape
            .nodes
            .iter()
            .any(|node| matches!(node, TNode::Bin(BinOp::Div, _, _)))
        {
            return HashMap::new();
        }
        let reachable = self.reachable(roots.iter().copied(), |_| false);
        let mut by_denom: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for i in 0..n {
            if reachable[i]
                && let TNode::Bin(BinOp::Div, a, b) = self.tape.nodes[i]
            {
                by_denom.entry(b).or_default().push((node_id(i), a));
            }
        }
        let mut replaced = HashMap::new();
        for (denom, uses) in by_denom {
            if let Some(c) = self.as_const(denom) {
                let inv_c = 1.0 / c;
                if c.abs() >= 1.0 && c.is_normal() && inv_c.is_normal() {
                    let inv_node = self.constant(inv_c);
                    for (div_id, num) in uses {
                        let mul = self.bin(BinOp::Mul, num, inv_node);
                        replaced.insert(div_id, mul);
                    }
                }
            }
        }
        replaced
    }

    fn fuse_recurrences_pass(&mut self, _roots: &[u32]) -> HashMap<u32, u32> {
        self.fuse_recurrences()
    }

    /// Find chains/trees of `BinOp::LogAddExp` with `>= 3` leaves and fuse equal-width
    /// independent rows into one [`ArrayMap::LogSumExpRows`] call.
    fn fuse_log_sum_exp_pass(&mut self, roots: &[u32]) -> HashMap<u32, u32> {
        if !self
            .tape
            .nodes
            .iter()
            .any(|node| matches!(node, TNode::Bin(BinOp::LogAddExp, _, _)))
        {
            return HashMap::new();
        }
        let n = self.tape.nodes.len();
        let reachable = self.reachable(roots.iter().copied(), |_| false);
        let mut use_count = vec![0_u32; n];
        let mut non_lse_user = vec![false; n];
        for &r in roots {
            non_lse_user[r as usize] = true;
        }
        let mut call_counted = vec![false; self.calls.len()];
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            match self.tape.nodes[i] {
                TNode::Un(_, a) => {
                    use_count[a as usize] += 1;
                    non_lse_user[a as usize] = true;
                }
                TNode::Bin(BinOp::LogAddExp, a, b) => {
                    use_count[a as usize] += 1;
                    use_count[b as usize] += 1;
                }
                TNode::Bin(_, a, b) => {
                    use_count[a as usize] += 1;
                    use_count[b as usize] += 1;
                    non_lse_user[a as usize] = true;
                    non_lse_user[b as usize] = true;
                }
                TNode::Slot(s) => {
                    if let Some(c) = self.call_index(s)
                        && !call_counted[c]
                    {
                        call_counted[c] = true;
                        for &a in &self.calls[c].args {
                            use_count[a as usize] += 1;
                            non_lse_user[a as usize] = true;
                        }
                    }
                }
                TNode::Const(_) | TNode::Hole => {}
            }
        }
        let mut fusible: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut is_fusible_root = vec![false; n];
        for i in 0..n {
            if !reachable[i]
                || !matches!(self.tape.nodes[i], TNode::Bin(BinOp::LogAddExp, _, _))
                || !(non_lse_user[i] || use_count[i] > 1)
            {
                continue;
            }
            let r = node_id(i);
            let mut leaves = Vec::new();
            let mut stack = vec![r];
            while let Some(cur) = stack.pop() {
                if cur != r && (non_lse_user[cur as usize] || use_count[cur as usize] > 1) {
                    leaves.push(cur);
                    continue;
                }
                if let TNode::Bin(BinOp::LogAddExp, a, b) = self.node(cur) {
                    stack.push(b);
                    stack.push(a);
                } else {
                    leaves.push(cur);
                }
            }
            if leaves.len() >= 3 {
                is_fusible_root[i] = true;
                fusible.push((r, leaves));
            }
        }
        if fusible.is_empty() {
            return HashMap::new();
        }
        // Rank each node by the longest chain of fusible LSE roots strictly below it, so all
        // roots in the same `(rank, cols)` group are mutually independent.
        let mut lse_rank = vec![0_u32; n];
        for i in 0..n {
            if !reachable[i] {
                continue;
            }
            let dep_rank =
                |dep: u32| lse_rank[dep as usize] + u32::from(is_fusible_root[dep as usize]);
            lse_rank[i] = match self.tape.nodes[i] {
                TNode::Un(_, a) => dep_rank(a),
                TNode::Bin(_, a, b) => dep_rank(a).max(dep_rank(b)),
                TNode::Slot(s) => self.call_index(s).map_or(0, |c| {
                    self.calls[c]
                        .args
                        .iter()
                        .map(|&a| dep_rank(a))
                        .max()
                        .unwrap_or(0)
                }),
                TNode::Const(_) | TNode::Hole => 0,
            };
        }
        let mut groups: BTreeMap<(u32, usize), Vec<(u32, Vec<u32>)>> = BTreeMap::new();
        for (r, leaves) in fusible {
            groups
                .entry((lse_rank[r as usize], leaves.len()))
                .or_default()
                .push((r, leaves));
        }
        let mut replaced = HashMap::new();
        for ((_, cols), group) in groups {
            let rows = group.len();
            let mut args = Vec::with_capacity(rows * cols);
            for (_, leaves) in &group {
                args.extend_from_slice(leaves);
            }
            let out = self.call(
                ArrayMap::LogSumExpRows {
                    rows,
                    cols,
                    col_major: false,
                },
                args,
            );
            replaced.extend(group.into_iter().map(|(r, _)| r).zip(out));
        }
        replaced
    }

    /// If `id` computes `2 * sigmoid(2 * x) - 1`, return `Some(x)`.
    #[allow(clippy::float_cmp)] // Exact algebraic identity for `tanh(x)`.
    pub(crate) fn match_tanh(&self, id: u32) -> Option<u32> {
        let two_s = match self.node(id) {
            TNode::Bin(BinOp::Sub, a, b) if self.as_const(b) == Some(1.0) => a,
            TNode::Bin(BinOp::Add, a, b) if self.as_const(b) == Some(-1.0) => a,
            TNode::Bin(BinOp::Add, a, b) if self.as_const(a) == Some(-1.0) => b,
            _ => return None,
        };
        let s = match self.node(two_s) {
            TNode::Bin(BinOp::Mul, a, b) if self.as_const(b) == Some(2.0) => a,
            TNode::Bin(BinOp::Mul, a, b) if self.as_const(a) == Some(2.0) => b,
            TNode::Bin(BinOp::Add, a, b) if a == b => a,
            _ => return None,
        };
        let TNode::Un(UnOp::Sigmoid, two_x) = self.node(s) else {
            return None;
        };
        match self.node(two_x) {
            TNode::Bin(BinOp::Mul, a, b) if self.as_const(b) == Some(2.0) => Some(a),
            TNode::Bin(BinOp::Mul, a, b) if self.as_const(a) == Some(2.0) => Some(b),
            TNode::Bin(BinOp::Add, a, b) if a == b => Some(a),
            _ => None,
        }
    }

    /// Operands of a node.
    fn operands(&self, node: TNode) -> &[u32] {
        match node {
            TNode::Slot(s) => self.call_index(s).map_or(&[], |c| &self.calls[c].args),
            _ => &[],
        }
    }

    /// Find chains `x_t = a_t + b x_(t-1)`, which offer nothing to batch, and compute each by
    /// one [`ArrayMap::Recurrence`]. Returns the replacement of each `x_t`, `t >= 1`.
    fn fuse_recurrences(&mut self) -> HashMap<u32, u32> {
        let n = node_id(self.tape.nodes.len());
        let mut depth: Vec<u32> = Vec::with_capacity(n as usize);
        let mut call_depth: Vec<Option<u32>> = vec![None; self.calls.len()];
        for &node in &self.tape.nodes {
            let below = |id: u32| depth[id as usize];
            let d = match node {
                TNode::Un(_, a) => 1 + below(a),
                TNode::Bin(_, a, b) => 1 + below(a).max(below(b)),
                TNode::Slot(s) => match self.call_index(s) {
                    None => 0,
                    Some(c) => *call_depth[c].get_or_insert_with(|| {
                        self.calls[c]
                            .args
                            .iter()
                            .map(|&a| 1 + below(a))
                            .max()
                            .unwrap_or(0)
                    }),
                },
                TNode::Const(_) | TNode::Hole => 0,
            };
            depth.push(d);
        }
        let mut replaced = HashMap::new();
        if depth.iter().all(|&d| d < 2 * MIN_CHAIN) {
            return replaced;
        }
        // Link `x -> (previous x, b, k, a)` for `x = a + k b (previous x)`. Only values that
        // are multiplied themselves can continue a chain.
        let mut links: BTreeMap<u32, Link> = BTreeMap::new();
        for id in 0..n {
            let TNode::Bin(BinOp::Mul, p, q) = self.node(id) else {
                continue;
            };
            for (b, x) in [(p, q), (q, p)] {
                if depth[x as usize] > 1
                    && !links.contains_key(&x)
                    && let Some(link) = self.recurrence_step(x, b)
                {
                    links.insert(x, link);
                }
            }
        }
        // Follow every chain from its last element back.
        while let Some((&end, _)) = links.last_key_value() {
            let mut chain: Vec<(u32, Link)> = Vec::new();
            let mut x = end;
            while let Some(link) = links.remove(&x) {
                if let Some((_, l)) = chain.last()
                    && (l.b, l.k.to_bits()) != (link.b, link.k.to_bits())
                {
                    links.insert(x, link);
                    break;
                }
                let previous = link.previous;
                chain.push((x, link));
                x = previous;
            }
            chain.reverse();
            if chain.len() < MIN_CHAIN as usize || self.feeds_back(&chain) {
                continue;
            }
            let Link { b, k, .. } = chain[0].1;
            let mut args = vec![
                x,
                self.materialize(&Row {
                    c: 0.0,
                    terms: vec![(b, k)],
                }),
            ];
            let rows = chain.iter().map(|(_, l)| self.materialize(&l.rest));
            args.extend(rows.collect::<Vec<u32>>());
            let out = self.call(ArrayMap::Recurrence { n: chain.len() }, args);
            replaced.extend(chain.into_iter().map(|(x, _)| x).zip(out));
        }
        replaced
    }

    /// Write `x = rest + k b previous` if that is its form.
    fn recurrence_step(&self, x: u32, b: u32) -> Option<Link> {
        let mut rest = self.linearize(&[(x, 1.0)]);
        let previous = |&(id, _): &(u32, f64)| match self.node(id) {
            TNode::Bin(BinOp::Mul, p, q) if p == b => Some(q),
            TNode::Bin(BinOp::Mul, p, q) if q == b => Some(p),
            _ => None,
        };
        let i = rest.terms.iter().position(|t| previous(t).is_some())?;
        let term = rest.terms.remove(i);
        Some(Link {
            previous: previous(&term)?,
            b,
            k: term.1,
            rest,
        })
    }

    /// Whether some `a_t` or `b` depends on an `x_t` of the chain.
    fn feeds_back(&self, chain: &[(u32, Link)]) -> bool {
        let first = chain[0].0 as usize;
        let last = chain[chain.len() - 1].0 as usize;
        let mut depends = vec![false; last + 1 - first];
        for (x, _) in chain {
            depends[*x as usize - first] = true;
        }
        let at = |depends: &[bool], id: u32| {
            (id as usize)
                .checked_sub(first)
                .is_some_and(|i| depends.get(i).copied().unwrap_or(false))
        };
        for i in first..=last {
            let node = self.tape.nodes[i];
            let hit = match node {
                TNode::Un(_, a) => at(&depends, a),
                TNode::Bin(_, a, b) => at(&depends, a) || at(&depends, b),
                _ => self.operands(node).iter().any(|&a| at(&depends, a)),
            };
            depends[i - first] |= hit;
        }
        chain
            .iter()
            .any(|(_, l)| at(&depends, l.b) || l.rest.terms.iter().any(|&(id, _)| at(&depends, id)))
    }

    /// Rebuild everything `roots` depend on with some nodes replaced by later ones. Returns
    /// the new program and the new id of each node (`u32::MAX` for unused ones).
    fn substituted(&self, roots: &[u32], replaced: &HashMap<u32, u32>) -> (Self, Vec<u32>) {
        let mut out = Self::new(self.n_slots, self.slot_ranges.clone());
        out.opt_flags = self.opt_flags;
        let mut new_id = vec![u32::MAX; self.tape.nodes.len()];
        let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); self.calls.len()];
        let mut call_args_pushed = vec![false; self.calls.len()];
        let mut stack: Vec<u32> = roots.iter().rev().copied().collect();
        while let Some(&id) = stack.last() {
            if new_id[id as usize] != u32::MAX {
                stack.pop();
                continue;
            }
            let waiting = stack.len();
            let node = self.node(id);
            let mut need = |dep: u32| {
                if new_id[dep as usize] == u32::MAX {
                    stack.push(dep);
                }
            };
            if let Some(&other) = replaced.get(&id) {
                need(other);
            } else {
                match node {
                    TNode::Un(_, a) => need(a),
                    TNode::Bin(_, a, b) => [a, b].into_iter().for_each(need),
                    TNode::Slot(s) => {
                        if let Some(c) = self.call_index(s)
                            && outputs[c].is_empty()
                            && !call_args_pushed[c]
                        {
                            call_args_pushed[c] = true;
                            for &a in &self.calls[c].args {
                                need(a);
                            }
                        }
                    }
                    TNode::Const(_) | TNode::Hole => {}
                }
            }
            if stack.len() > waiting {
                continue;
            }
            stack.pop();
            let at = |id: u32| new_id[id as usize];
            let new = if let Some(&other) = replaced.get(&id) {
                at(other)
            } else {
                match node {
                    TNode::Const(x) => out.constant(x),
                    TNode::Un(op, a) => out.tape.push_un(op, at(a)),
                    TNode::Bin(op, a, b) => out.tape.push_bin(op, at(a), at(b)),
                    TNode::Hole => unreachable!("holes are refused on import"),
                    TNode::Slot(s) => match self.call_index(s) {
                        None => out.slot(s),
                        Some(c) => {
                            let Call {
                                map, args, first, ..
                            } = &self.calls[c];
                            if outputs[c].is_empty() {
                                let args = args.iter().map(|&a| at(a)).collect();
                                outputs[c] = out.call((**map).clone(), args);
                            }
                            outputs[c][s - first]
                        }
                    },
                }
            };
            new_id[id as usize] = new;
        }
        (out, new_id)
    }

    fn lay_out(&self, roots: &[u32]) -> (Program, Vec<u32>) {
        let n_slots = self.n_slots;
        let nodes = &self.tape.nodes;
        let tanh_arg: Vec<Option<u32>> = (0..nodes.len())
            .map(|i| self.match_tanh(node_id(i)))
            .collect();
        let mut needed = vec![false; nodes.len()];
        let mut call_needed = vec![false; self.calls.len()];
        for &r in roots {
            needed[r as usize] = true;
        }
        for i in (0..nodes.len()).rev() {
            if needed[i] {
                if let Some(x) = tanh_arg[i] {
                    needed[x as usize] = true;
                    continue;
                }
                match nodes[i] {
                    TNode::Un(_, a) => needed[a as usize] = true,
                    TNode::Bin(_, a, b) => {
                        needed[a as usize] = true;
                        needed[b as usize] = true;
                    }
                    TNode::Slot(s) => {
                        if let Some(c) = self.call_index(s)
                            && !call_needed[c]
                        {
                            call_needed[c] = true;
                            for &a in &self.calls[c].args {
                                needed[a as usize] = true;
                            }
                        }
                    }
                    TNode::Const(_) | TNode::Hole => {}
                }
            }
        }
        let mut position = vec![u32::MAX; nodes.len()];
        let mut level = vec![0_u32; nodes.len()];
        let mut call_level: Vec<Option<u32>> = vec![None; self.calls.len()];
        // Groups in execution order: every operand has a smaller level.
        let mut groups: Vec<(u32, GroupKind, Vec<u32>)> = Vec::new();
        let mut group_of: HashMap<(u32, GroupKind), usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate().filter(|&(i, _)| needed[i]) {
            let after =
                |args: &[u32]| 1 + args.iter().map(|&a| level[a as usize]).max().unwrap_or(0);
            let (kind, lv) = if let Some(x) = tanh_arg[i] {
                (GroupKind::Scalar(OpKind::Tanh), after(&[x]))
            } else {
                match *n {
                    TNode::Slot(s) => match self.call_index(s) {
                        None => {
                            position[i] = node_id(s);
                            continue;
                        }
                        Some(c) => {
                            let lv =
                                *call_level[c].get_or_insert_with(|| after(&self.calls[c].args));
                            (GroupKind::Call(c), lv)
                        }
                    },
                    TNode::Const(_) => continue,
                    TNode::Hole => unreachable!("holes are refused on import"),
                    TNode::Un(op, a) => (GroupKind::Scalar(OpKind::Un(op)), after(&[a])),
                    TNode::Bin(op, a, b) => (GroupKind::Scalar(OpKind::Bin(op)), after(&[a, b])),
                }
            };
            level[i] = lv;
            let g = *group_of.entry((lv, kind)).or_insert_with(|| {
                groups.push((lv, kind, Vec::new()));
                groups.len() - 1
            });
            groups[g].2.push(node_id(i));
        }
        groups.sort_by_key(|g| g.0);
        // One operand of every member of a scalar group.
        let operand = |ids: &[u32], second: bool| -> Vec<u32> {
            let of = |&id: &u32| {
                if let Some(x) = tanh_arg[id as usize] {
                    return x;
                }
                match nodes[id as usize] {
                    TNode::Bin(_, _, b) if second => b,
                    TNode::Un(_, a) | TNode::Bin(_, a, _) => a,
                    _ => unreachable!("only operations are grouped"),
                }
            };
            ids.iter().map(of).collect()
        };
        // Constants come before every result. The different constants a batch reads as one
        // operand get copies in that order, so that they are contiguous; all others share one.
        let mut constants: Vec<f64> = Vec::new();
        let mut constant_runs: HashMap<(usize, bool), usize> = HashMap::new();
        for (g, (_, kind, ids)) in groups.iter().enumerate() {
            if !matches!(kind, GroupKind::Scalar(_)) || ids.len() < MIN_BATCH {
                continue;
            }
            for second in [false, true] {
                if second && !matches!(kind, GroupKind::Scalar(OpKind::Bin(_))) {
                    continue;
                }
                let mut ids = operand(ids, second);
                ids.retain(|&id| self.as_const(id).is_some());
                if ids.iter().any(|&id| id != ids[0]) {
                    constant_runs.insert((g, second), n_slots + constants.len());
                    constants.extend(ids.into_iter().filter_map(|id| self.as_const(id)));
                }
            }
        }
        for (i, n) in nodes.iter().enumerate().filter(|&(i, _)| needed[i]) {
            if let TNode::Const(x) = n {
                position[i] = node_id(n_slots + constants.len());
                constants.push(*x);
            }
        }
        let mut program = Program {
            id: next_program_id(),
            n_slots,
            n_vals: n_slots + constants.len(),
            constants,
            n_aux: 0,
            has_select_batch: false,
            hoist_inv_div: self.opt_flags.hoist_inv_div,
            batches: Vec::with_capacity(groups.len()),
        };
        for (g, (_, kind, ids)) in groups.into_iter().enumerate() {
            match kind {
                GroupKind::Call(c) => {
                    let Call {
                        map, args, first, ..
                    } = &self.calls[c];
                    let args: Vec<u32> = args.iter().map(|&a| position[a as usize]).collect();
                    match &**map {
                        ArrayMap::CondBranchBatch { branch, n_lanes } => {
                            let n_lanes = *n_lanes;
                            let n_cols = 2 + branch.n_captured;
                            let raw_cols: Vec<Vec<u32>> = (0..n_cols)
                                .map(|col| args[col * n_lanes..(col + 1) * n_lanes].to_vec())
                                .collect();
                            let (order, _) = arrange(&raw_cols);
                            let mut inv_order = vec![0_usize; n_lanes];
                            for (new_l, &old_l) in order.iter().enumerate() {
                                inv_order[old_l] = new_l;
                            }
                            for &id in &ids {
                                if let TNode::Slot(s) = nodes[id as usize] {
                                    let rel = s - first;
                                    let o = rel / n_lanes;
                                    let old_l = rel % n_lanes;
                                    position[id as usize] =
                                        node_id(program.n_vals + o * n_lanes + inv_order[old_l]);
                                }
                            }
                            let cols: Vec<Index> = raw_cols
                                .into_iter()
                                .map(|col| {
                                    let perm: Vec<u32> = order.iter().map(|&i| col[i]).collect();
                                    Index::new(&perm)
                                })
                                .collect();
                            let nw = branch.batch_work_len(n_lanes);
                            let n_out = branch.n_out * n_lanes;
                            // Any conditional branch can leave captured outer values with zero
                            // adjoint while their forward values overflow/non-finite in an untaken
                            // lane, so the enclosing reverse pass must mask `0.0 * non_finite`.
                            program.has_select_batch = true;
                            program.push(
                                Op::CondBranchBatch {
                                    branch: Arc::new((**branch).clone()),
                                    cols,
                                    n_lanes,
                                },
                                n_out,
                                nw,
                            );
                        }
                        ArrayMap::SelectBatch { cmp, n_lanes } => {
                            let n = *n_lanes;
                            let raw_cols = [
                                args[0..n].to_vec(),
                                args[n..2 * n].to_vec(),
                                args[2 * n..3 * n].to_vec(),
                                args[3 * n..4 * n].to_vec(),
                            ];
                            let (order, _) = arrange(&raw_cols);
                            let mut inv_order = vec![0_usize; n];
                            for (new_l, &old_l) in order.iter().enumerate() {
                                inv_order[old_l] = new_l;
                            }
                            for &id in &ids {
                                if let TNode::Slot(s) = nodes[id as usize] {
                                    position[id as usize] =
                                        node_id(program.n_vals + inv_order[s - first]);
                                }
                            }
                            let perm = |col: &[u32]| {
                                let v: Vec<u32> = order.iter().map(|&i| col[i]).collect();
                                Index::new(&v)
                            };
                            program.has_select_batch = true;
                            program.push(
                                Op::SelectBatch {
                                    cmp: *cmp,
                                    lhs: perm(&raw_cols[0]),
                                    rhs: perm(&raw_cols[1]),
                                    then_v: perm(&raw_cols[2]),
                                    else_v: perm(&raw_cols[3]),
                                },
                                n,
                                0,
                            );
                        }
                        ArrayMap::HypotBatch { n } => {
                            let n = *n;
                            let (a_raw, b_raw) = args.split_at(n);
                            let (order, _) = arrange(&[a_raw.to_vec(), b_raw.to_vec()]);
                            let mut inv_order = vec![0_usize; n];
                            for (new_l, &old_l) in order.iter().enumerate() {
                                inv_order[old_l] = new_l;
                            }
                            for &id in &ids {
                                if let TNode::Slot(s) = nodes[id as usize] {
                                    position[id as usize] =
                                        node_id(program.n_vals + inv_order[s - first]);
                                }
                            }
                            let a_perm: Vec<u32> = order.iter().map(|&i| a_raw[i]).collect();
                            let b_perm: Vec<u32> = order.iter().map(|&i| b_raw[i]).collect();
                            program.push(
                                Op::Map2(Arc::clone(map), Index::new(&a_perm), Index::new(&b_perm)),
                                n,
                                0,
                            );
                        }
                        _ => {
                            for &id in &ids {
                                if let TNode::Slot(s) = nodes[id as usize] {
                                    position[id as usize] = node_id(program.n_vals + s - first);
                                }
                            }
                            let op = if let Some((na, _)) = map.pair_lens() {
                                let (a, b) = args.split_at(na);
                                Op::Map2(Arc::clone(map), Index::new(a), Index::new(b))
                            } else if let ArrayMap::LogSumExpRows {
                                rows,
                                cols,
                                col_major: false,
                            } = **map
                                && rows >= 2
                                && cols >= 2
                            {
                                let row_idx = Index::new(&args);
                                let mut col_args = Vec::with_capacity(rows * cols);
                                for j in 0..cols {
                                    for r in 0..rows {
                                        col_args.push(args[r * cols + j]);
                                    }
                                }
                                let col_idx = Index::new(&col_args);
                                if matches!(col_idx, Index::Run(_))
                                    || (!matches!(row_idx, Index::Run(_)) && rows >= 8)
                                {
                                    Op::Map(
                                        Arc::new(ArrayMap::LogSumExpRows {
                                            rows,
                                            cols,
                                            col_major: true,
                                        }),
                                        col_idx,
                                    )
                                } else {
                                    Op::Map(Arc::clone(map), row_idx)
                                }
                            } else {
                                if matches!(&**map, ArrayMap::CondBranch(_)) {
                                    program.has_select_batch = true;
                                }
                                Op::Map(Arc::clone(map), Index::new(&args))
                            };
                            program.push(op, map.n_out(), map.n_work());
                        }
                    }
                }
                GroupKind::Scalar(op) if ids.len() < MIN_BATCH => {
                    for id in ids {
                        let (a, b) = if let Some(x) = tanh_arg[id as usize] {
                            (x, x)
                        } else {
                            match nodes[id as usize] {
                                TNode::Bin(_, a, b) => (a, b),
                                TNode::Un(_, a) => (a, a),
                                _ => unreachable!("only operations are grouped"),
                            }
                        };
                        position[id as usize] = node_id(program.n_vals);
                        let (a, b) = (position[a as usize], position[b as usize]);
                        program.push_step(Step { op, a, b });
                    }
                }
                GroupKind::Scalar(op) => {
                    let column = |second: bool| -> Vec<u32> {
                        let mut run = constant_runs.get(&(g, second)).map(|&r| r..);
                        let at = |id: u32| match (&mut run, self.as_const(id)) {
                            (Some(run), Some(_)) => run.next().map_or(u32::MAX, node_id),
                            _ => position[id as usize],
                        };
                        operand(&ids, second).into_iter().map(at).collect()
                    };
                    let columns = match op {
                        OpKind::Un(_) | OpKind::Tanh => vec![column(false)],
                        OpKind::Bin(_) => vec![column(false), column(true)],
                    };
                    let (order, segments) = arrange(&columns);
                    for (k, &i) in order.iter().enumerate() {
                        position[ids[i] as usize] = node_id(program.n_vals + k);
                    }
                    for s in segments {
                        let n = s.range.len();
                        let mut columns = s.columns.into_iter();
                        let mut next = || columns.next().expect("one index per operand");
                        let batch = match op {
                            OpKind::Un(op) => Op::Un(op, next()),
                            OpKind::Tanh => Op::Tanh(next()),
                            OpKind::Bin(op) => Op::Bin(op, next(), next()),
                        };
                        program.push(batch, n, n * n_aux(op));
                    }
                }
            }
        }
        (program, position)
    }
}

/// `x = rest + k b previous`.
#[derive(Clone, Debug)]
struct Link {
    previous: u32,
    b: u32,
    k: f64,
    rest: Row,
}

/// What a group of nodes on one level becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GroupKind {
    Scalar(OpKind),
    Call(usize),
}

impl Program {
    fn push(&mut self, op: Op, n: usize, n_aux: usize) {
        self.batches.push(Batch {
            op,
            out: self.n_vals,
            n,
            aux: self.n_aux,
        });
        self.n_vals += n;
        self.n_aux += n_aux;
    }

    /// Append one scalar operation, to the last batch if that is a list of steps.
    fn push_step(&mut self, step: Step) {
        if let Some(Batch {
            op: Op::Steps(steps),
            n,
            ..
        }) = self.batches.last_mut()
        {
            steps.push(step);
            *n += 1;
            self.n_vals += 1;
        } else {
            self.push(Op::Steps(vec![step]), 1, 0);
        }
    }
}

pub(crate) fn node_id(i: usize) -> u32 {
    u32::try_from(i).expect("more than u32::MAX nodes")
}

/// Many scalar expressions of the same coordinates, evaluated and differentiated together.
#[derive(Clone, Debug)]
pub struct ExprBatch {
    program: Program,
    outputs: Index,
    n: usize,
}

/// Reusable buffers of [`ExprBatch`].
#[derive(Clone, Debug, Default)]
pub struct ExprBatchScratch(ProgramScratch);

impl ExprBatch {
    /// Compile `exprs` over `dim` coordinates.
    ///
    /// # Errors
    /// Returns the reason if an expression has an unbound hole.
    pub fn compile<'a>(
        exprs: impl IntoIterator<Item = &'a CompiledScalarExpr>,
        dim: usize,
    ) -> Result<Self, String> {
        let mut b = ProgramBuilder::new(dim, Vec::new());
        let roots = exprs
            .into_iter()
            .map(|e| Ok(b.import(&e.tape)?[e.root as usize]))
            .collect::<Result<Vec<u32>, String>>()?;
        let (program, position) = b.finish(&roots);
        let outputs: Vec<u32> = roots.iter().map(|&r| position[r as usize]).collect();
        Ok(Self {
            program,
            outputs: Index::new(&outputs),
            n: outputs.len(),
        })
    }

    /// Write the value of every expression at `u` to `out`.
    ///
    /// # Panics
    /// Panics if `u` or `out` do not have the compiled length.
    pub fn eval(&self, u: &[f64], out: &mut [f64], scratch: &mut ExprBatchScratch) {
        let sc = &mut scratch.0;
        self.program.forward(sc, |slots| slots.copy_from_slice(u));
        out.copy_from_slice(self.outputs.slice(&sc.vals, self.n, &mut sc.ta));
    }

    /// Add `sum_i seeds[i] * d expr_i / du` to `grad`, at the point of the last [`Self::eval`]
    /// with this `scratch`.
    ///
    /// # Panics
    /// Panics if `seeds` or `grad` do not have the compiled length.
    pub fn accumulate_vjp(&self, seeds: &[f64], grad: &mut [f64], scratch: &mut ExprBatchScratch) {
        assert_eq!((seeds.len(), grad.len()), (self.n, self.program.n_slots));
        let sc = &mut scratch.0;
        self.program.clear_adjoints(sc);
        self.outputs
            .scatter_add(&mut sc.adj, seeds, Operand::Same(1.0));
        self.program.reverse(sc);
        for (g, a) in grad.iter_mut().zip(&sc.adj) {
            *g += a;
        }
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    const UNIT: (f64, f64) = (0.0, 1.0);

    /// Values of `roots` at `x`, and the gradient of their sum by the reverse pass.
    fn run(b: &ProgramBuilder, roots: &[u32], x: &[f64]) -> (Program, Vec<f64>, Vec<f64>) {
        run_program(b.clone().finish(roots), roots, x)
    }

    pub(super) fn run_program(
        (program, position): (Program, Vec<u32>),
        roots: &[u32],
        x: &[f64],
    ) -> (Program, Vec<f64>, Vec<f64>) {
        let mut sc = ProgramScratch::default();
        program.forward(&mut sc, |slots| slots.copy_from_slice(x));
        let at: Vec<usize> = roots
            .iter()
            .map(|&r| position[r as usize] as usize)
            .collect();
        let values = at.iter().map(|&p| sc.vals[p]).collect();
        program.clear_adjoints(&mut sc);
        for &p in &at {
            sc.adj[p] += 1.0;
        }
        program.reverse(&mut sc);
        let gradient = sc.adj[..x.len()].to_vec();
        (program, values, gradient)
    }

    pub(super) fn assert_close(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let top = want.iter().fold(1.0_f64, |m, w| m.max(w.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-11 * top, "{what}[{i}]: {g} vs {w}");
        }
    }

    fn recurrences(p: &Program) -> usize {
        let fused = |b: &&Batch| {
            matches!(
                &b.op,
                Op::Map(m, _) | Op::Map2(m, _, _) if matches!(**m, ArrayMap::Recurrence { .. })
            )
        };
        p.batches.iter().filter(fused).count()
    }

    #[test]
    fn random_programs_match_direct_evaluation_and_the_symbolic_gradient() {
        let mut rng = Substream::new(7, PhaseDomain::Production, 0, 0);
        let mut below = |n: usize| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k = (rng.uniform_f64() * n as f64) as usize;
            k.min(n - 1)
        };
        for round in 0..40 {
            let n_slots = 3 + below(20);
            let x: Vec<f64> = (0..n_slots).map(|i| (1.0 + i as f64).sin()).collect();
            let at = |s: usize| x[s];
            let mut pool: Vec<Expr> = (0..n_slots).map(Expr::Slot).collect();
            pool.extend((0..6).map(|k| Expr::c(0.5 * f64::from(k) - 1.0)));
            // Plates of one formula, so that there is something to batch.
            for _ in 0..12 {
                let formula = below(9);
                let (i, j, stride) = (below(pool.len()), below(pool.len()), below(3));
                let old = pool.clone();
                for k in 0..=below(30) {
                    let a = old[(i + k * stride) % old.len()].clone();
                    let b = old[(j + k) % old.len()].clone();
                    pool.push(match formula {
                        0 => a + b,
                        1 => a - b,
                        2 => a.sigmoid() * b,
                        3 => a / (Expr::c(1.5) + b.square()),
                        4 => (Expr::c(-0.1) * a.square()).exp() * b.sigmoid(),
                        5 => (a.softplus() * b.exp().sqrt()).ln(),
                        6 => a.softplus() - Expr::Un(UnOp::Sin, b.into()),
                        7 => Expr::Un(UnOp::Ln1p, a.square().into()) * b.sigmoid(),
                        _ => {
                            Expr::Un(UnOp::PowI(-2), (Expr::c(2.0) + a.square()).into())
                                + b.sigmoid()
                        }
                    });
                    if pool.last().is_some_and(|e| e.eval_f64(&at).abs() > 1e3) {
                        pool.pop();
                    }
                }
            }
            let outputs = &pool[pool.len().saturating_sub(40)..];
            let mut b = ProgramBuilder::new(n_slots, Vec::new());
            let roots: Vec<u32> = outputs.iter().map(|e| b.expr(e).unwrap()).collect();
            let want: Vec<f64> = outputs.iter().map(|e| e.eval_f64(&at)).collect();
            let (_, values, gradient) = run(&b, &roots, &x);
            assert_close(&values, &want, &format!("round {round}: value"));

            let slots: Vec<u32> = (0..n_slots).map(|s| b.slot(s)).collect();
            let mut total = b.constant(0.0);
            for &r in &roots {
                total = b.bin(BinOp::Add, total, r);
            }
            let zero = b.constant(0.0);
            let symbolic = b.gradient(total, &slots).unwrap();
            let symbolic: Vec<u32> = symbolic.iter().map(|d| d.unwrap_or(zero)).collect();
            let (_, want, _) = run(&b, &symbolic, &x);
            assert_close(&gradient, &want, &format!("round {round}: gradient"));
        }
    }

    #[test]
    fn a_linear_recurrence_becomes_one_operation() {
        // x_t = s_t - 0.5 b x_(t-1), with s_t taken from slots 1.. and b = slot 0.
        let n = 60;
        let x: Vec<f64> = (0..=n).map(|i| (0.7 * i as f64).cos()).collect();
        let mut b = ProgramBuilder::new(n + 1, Vec::new());
        let mut state = Expr::Slot(1);
        let mut want = vec![x[1]];
        let mut roots = Vec::new();
        for t in 2..=n {
            let next = Expr::Slot(t) - Expr::c(0.5) * (Expr::Slot(0) * state);
            let id = b.expr(&next).unwrap();
            roots.push(b.un(UnOp::Square, id));
            state = b.handle(id);
            want.push(x[t] - 0.5 * x[0] * want[want.len() - 1]);
        }
        let want: Vec<f64> = want[1..].iter().map(|x| x * x).collect();
        let (program, values, gradient) = run(&b, &roots, &x);
        assert_eq!(recurrences(&program), 1);
        assert!(program.batches.len() < 10, "{}", program.batches.len());
        assert_close(&values, &want, "fused");
        let slots: Vec<u32> = (0..=n).map(|s| b.slot(s)).collect();
        let mut total = b.constant(0.0);
        for &r in &roots {
            total = b.bin(BinOp::Add, total, r);
        }
        let symbolic: Vec<u32> = b
            .gradient(total, &slots)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let (_, want, _) = run(&b, &symbolic, &x);
        assert_close(&gradient, &want, "fused gradient");
    }

    #[test]
    fn a_recurrence_whose_input_depends_on_its_state_is_left_alone() {
        // x_t = sigmoid(x_(t-1)) + b x_(t-1).
        let mut b = ProgramBuilder::new(2, Vec::new());
        let (mut state, mut want) = (Expr::Slot(1), 0.3_f64);
        for _ in 0..50 {
            let next = state.clone().sigmoid() + Expr::Slot(0) * state;
            let id = b.expr(&next).unwrap();
            state = b.handle(id);
            want = 1.0 / (1.0 + (-want).exp()) - 0.8 * want;
        }
        let root = b.expr(&state).unwrap();
        let (program, values, _) = run(&b, &[root], &[-0.8, 0.3]);
        assert_eq!(recurrences(&program), 0);
        assert_close(&values, &[want], "value");
    }

    #[test]
    fn logarithms_split_only_over_factors_known_to_be_nonnegative() {
        let mut b = ProgramBuilder::new(3, vec![UNIT, (0.0, f64::INFINITY)]);
        let (p, q, any) = (Expr::Slot(0), Expr::Slot(1), Expr::Slot(2));
        let ln = |b: &mut ProgramBuilder, e: Expr| b.expr(&e.ln()).unwrap();
        let split = ln(&mut b, p.clone() * q.clone().sqrt());
        let expected = p.clone().ln() + Expr::c(0.5) * q.clone().ln();
        assert_eq!(split, b.expr(&expected).unwrap());
        assert_eq!(ln(&mut b, any.clone().exp()), b.slot(2));
        // ln(x^2) is defined for x < 0, 2 ln(x) is not.
        for e in [any.clone().square(), any.clone() * p.clone()] {
            let id = ln(&mut b, e);
            assert!(matches!(b.node(id), TNode::Un(UnOp::Ln, _)));
        }
        // Likewise sqrt(x)^2 = x needs x >= 0.
        assert_eq!(b.expr(&q.sqrt().square()).unwrap(), b.slot(1));
        let kept = b.expr(&any.sqrt().square()).unwrap();
        assert!(matches!(b.node(kept), TNode::Un(UnOp::Square, _)));
    }

    #[test]
    fn intervals_contain_every_value() {
        let cases: [(Expr, (f64, f64)); 6] = [
            (Expr::c(1.0) - Expr::Slot(0), UNIT),
            (Expr::Slot(0) * Expr::Slot(0), UNIT),
            (Expr::Un(UnOp::PowI(3), Expr::Slot(0).into()), UNIT),
            (Expr::Slot(0) * Expr::c(-2.0), (-2.0, 0.0)),
            (Expr::Slot(1).exp() * Expr::Slot(0), (0.0, f64::INFINITY)),
            (Expr::Slot(1) * Expr::Slot(0), ANY),
        ];
        let mut b = ProgramBuilder::new(2, vec![UNIT]);
        for (e, want) in cases {
            let id = b.expr(&e).unwrap();
            assert_eq!(b.range(id), want, "{e:?}");
        }
    }

    #[test]
    fn scratch_constants_are_cached_per_program_and_reloaded_across_programs() {
        let mut b1 = ProgramBuilder::new(2, Vec::new());
        let r1 = b1
            .expr(&(Expr::c(3.5) * Expr::Slot(0) + Expr::c(-1.25) * Expr::Slot(1) + Expr::c(7.0)))
            .unwrap();
        let (p1, pos1) = b1.finish(&[r1]);

        let mut b2 = ProgramBuilder::new(2, Vec::new());
        let r2 = b2
            .expr(&(Expr::c(-2.0) * Expr::Slot(0) + Expr::c(4.75) * Expr::Slot(1) + Expr::c(0.5)))
            .unwrap();
        let (p2, pos2) = b2.finish(&[r2]);
        assert_ne!(p1.id, p2.id);

        let mut sc = ProgramScratch::default();
        assert_eq!(sc.bound_program_id, 0);

        let eval = |p: &Program, pos: &[u32], root: u32, x: &[f64], sc: &mut ProgramScratch| {
            p.forward(sc, |slots| slots.copy_from_slice(x));
            let at = pos[root as usize] as usize;
            let v = sc.vals[at];
            p.clear_adjoints(sc);
            sc.adj[at] = 1.0;
            p.reverse(sc);
            (v, sc.adj[..2].to_vec())
        };

        let (v1a, g1a) = eval(&p1, &pos1, r1, &[1.0, 2.0], &mut sc);
        assert_eq!(sc.bound_program_id, p1.id);
        assert_close(&[v1a], &[3.5 - 2.5 + 7.0], "p1 first");
        assert_close(&g1a, &[3.5, -1.25], "p1 first grad");

        // Second evaluation reuses cached constants without recopying.
        let (v1b, g1b) = eval(&p1, &pos1, r1, &[-3.0, 4.0], &mut sc);
        assert_eq!(sc.bound_program_id, p1.id);
        assert_close(&[v1b], &[-10.5 - 5.0 + 7.0], "p1 second");
        assert_close(&g1b, &[3.5, -1.25], "p1 second grad");

        // Switching to a different program reloads constants cleanly.
        let (v2, g2) = eval(&p2, &pos2, r2, &[1.0, 2.0], &mut sc);
        assert_eq!(sc.bound_program_id, p2.id);
        assert_close(&[v2], &[-2.0 + 9.5 + 0.5], "p2");
        assert_close(&g2, &[-2.0, 4.75], "p2 grad");

        // Switching back to p1 reloads p1's constants cleanly.
        let (v1c, g1c) = eval(&p1, &pos1, r1, &[2.0, -1.0], &mut sc);
        assert_eq!(sc.bound_program_id, p1.id);
        assert_close(&[v1c], &[7.0 + 1.25 + 7.0], "p1 third");
        assert_close(&g1c, &[3.5, -1.25], "p1 third grad");
    }

    #[test]
    fn tanh_pattern_fuses_into_single_op_and_matches_exact_derivatives() {
        let n = 64;
        let x: Vec<f64> = (0..n).map(|i| -4.0 + 8.0 * i as f64 / n as f64).collect();
        let mut b = ProgramBuilder::new(n, Vec::new());
        let mut roots = Vec::with_capacity(n);
        for s in 0..n {
            let e = Expr::c(2.0) * (Expr::c(2.0) * Expr::Slot(s)).sigmoid() - Expr::c(1.0);
            roots.push(b.expr(&e).unwrap());
        }
        let (program, values, gradient) = run(&b, &roots, &x);
        let tanh_batches = program
            .batches
            .iter()
            .filter(|batch| matches!(batch.op, Op::Tanh(_)))
            .count();
        assert_eq!(tanh_batches, 1, "expected 1 fused Op::Tanh batch");
        assert_eq!(program.n_aux, 0, "fused tanh needs zero aux storage");
        let want_val: Vec<f64> = x.iter().map(|v| v.tanh()).collect();
        let want_grad: Vec<f64> = want_val.iter().map(|t| 1.0 - t * t).collect();
        assert_close(&values, &want_val, "fused tanh values");
        assert_close(&gradient, &want_grad, "fused tanh grad");
    }

    #[test]
    fn log_add_exp_chains_fuse_into_log_sum_exp_rows() {
        let (rows, cols) = (20, 10);
        let n = rows * cols;
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() * 3.0).collect();
        let mut b = ProgramBuilder::new(n, Vec::new());
        let mut roots = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut acc = Expr::Slot(r * cols);
            for j in 1..cols {
                acc = acc.log_add_exp(Expr::Slot(r * cols + j));
            }
            roots.push(b.expr(&acc).unwrap());
        }
        let (program, values, gradient) = run(&b, &roots, &x);
        let lse_maps = program
            .batches
            .iter()
            .filter(|batch| {
                matches!(
                    &batch.op,
                    Op::Map(m, _)
                        if matches!(**m, ArrayMap::LogSumExpRows { rows: r, cols: c, .. } if r == rows && c == cols)
                )
            })
            .count();
        assert_eq!(lse_maps, 1, "expected 1 fused LogSumExpRows batch");
        assert_eq!(
            program.n_aux,
            rows * cols,
            "LogSumExpRows caches softmax weights (rows * cols, ~44% less than sequential LogAddExp)"
        );

        let mut want_val = Vec::with_capacity(rows);
        let mut want_grad = vec![0.0; n];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
            want_val.push(lse);
            for j in 0..cols {
                want_grad[r * cols + j] = (row[j] - lse).exp();
            }
        }
        assert_close(&values, &want_val, "fused lse values");
        assert_close(&gradient, &want_grad, "fused lse grad");
    }

    #[test]
    fn map2_keeps_independent_runs_and_accumulates_aliased_operands() {
        // 1) Disjoint contiguous MatMul(A, B) with A = slots 0..6 (3x2), B = slots 10..18 (2x4)
        //    (gap at slots 6..10 ensures concatenated args would NOT be a Run!).
        let (r, k, c) = (3, 2, 4);
        let n_slots = 18;
        let x: Vec<f64> = (0..n_slots)
            .map(|i| 0.3 + (i as f64 * 0.41).sin())
            .collect();
        let mut b = ProgramBuilder::new(n_slots, Vec::new());
        let mut args: Vec<u32> = (0..r * k).map(|s| b.slot(s)).collect();
        args.extend((10..10 + k * c).map(|s| b.slot(s)));
        let map = ArrayMap::MatMul {
            r,
            k,
            c,
            active: [true, true],
        };
        let outs = b.call(map.clone(), args);
        let (program, values, gradient) = run(&b, &outs, &x);
        assert!(
            program
                .batches
                .iter()
                .any(|bt| matches!(bt.op, Op::Map2(_, Index::Run(0), Index::Run(10)))),
            "expected Op::Map2 with two zero-copy Index::Run operands: {:?}",
            program.batches
        );
        // Compare against single-Index ArrayMap::forward/vjp.
        let mut ref_in = Vec::with_capacity(map.n_in());
        ref_in.extend_from_slice(&x[0..r * k]);
        ref_in.extend_from_slice(&x[10..10 + k * c]);
        let (mut ref_out, mut work) = (vec![0.0; map.n_out()], vec![0.0; map.n_work()]);
        map.forward(&ref_in, &mut ref_out, &mut work);
        let mut ref_g = vec![0.0; map.n_in()];
        map.vjp(
            &ref_in,
            &ref_out,
            &mut work,
            &mut vec![1.0; map.n_out()],
            &mut ref_g,
        );
        assert_close(&values, &ref_out, "map2 disjoint forward");
        assert_close(
            &gradient[0..r * k],
            &ref_g[0..r * k],
            "map2 disjoint grad A",
        );
        assert_close(
            &gradient[10..10 + k * c],
            &ref_g[r * k..],
            "map2 disjoint grad B",
        );

        // 2) Aliased MatMul(A, A) and partially overlapping MatMul(slots 0..9, slots 3..12)
        //    must accumulate BOTH adjoints cleanly without overwriting.
        let n_sq = 12;
        let x2: Vec<f64> = (0..n_sq).map(|i| 0.5 + (i as f64 * 0.73).cos()).collect();
        for (sa, sb) in [(0_usize, 0_usize), (0, 3), (3, 0)] {
            let mut b2 = ProgramBuilder::new(n_sq, Vec::new());
            let mut a2: Vec<u32> = (sa..sa + 9).map(|s| b2.slot(s)).collect();
            a2.extend((sb..sb + 9).map(|s| b2.slot(s)));
            let sq_map = ArrayMap::MatMul {
                r: 3,
                k: 3,
                c: 3,
                active: [true, true],
            };
            let outs2 = b2.call(sq_map.clone(), a2);
            let (_, vals2, grad2) = run(&b2, &outs2, &x2);
            let mut rin = Vec::new();
            rin.extend_from_slice(&x2[sa..sa + 9]);
            rin.extend_from_slice(&x2[sb..sb + 9]);
            let (mut rout, mut w) = (vec![0.0; 9], vec![0.0; sq_map.n_work()]);
            sq_map.forward(&rin, &mut rout, &mut w);
            let mut rg = vec![0.0; 18];
            sq_map.vjp(&rin, &rout, &mut w, &mut [1.0; 9], &mut rg);
            let mut want_g = vec![0.0; n_sq];
            for i in 0..9 {
                want_g[sa + i] += rg[i];
                want_g[sb + i] += rg[9 + i];
            }
            assert_close(&vals2, &rout, "map2 overlap forward");
            assert_close(&grad2, &want_g, "map2 overlap grad");
        }

        // 3) SolveLower(L, b) with disjoint contiguous L and b emits Op::Map2 with two Runs.
        let n = 4;
        let nl = n * (n + 1) / 2;
        let n_sl = nl + 2 + n;
        let mut x3: Vec<f64> = (0..n_sl).map(|i| 0.2 * (i as f64 * 0.5).sin()).collect();
        for i in 0..n {
            x3[i * (i + 1) / 2 + i] = 2.5 + 0.1 * i as f64;
        }
        let mut b3 = ProgramBuilder::new(n_sl, Vec::new());
        let mut a3: Vec<u32> = (0..nl).map(|s| b3.slot(s)).collect();
        a3.extend((nl + 2..nl + 2 + n).map(|s| b3.slot(s)));
        let solve = ArrayMap::SolveLower { n };
        let outs3 = b3.call(solve.clone(), a3);
        let (p3, v3, g3) = run(&b3, &outs3, &x3);
        assert!(
            p3.batches
                .iter()
                .any(|bt| matches!(bt.op, Op::Map2(_, Index::Run(0), Index::Run(_)))),
            "expected Op::Map2 for SolveLower"
        );
        let mut rin3 = x3[0..nl].to_vec();
        rin3.extend_from_slice(&x3[nl + 2..nl + 2 + n]);
        let (mut rout3, mut rg3) = (vec![0.0; n], vec![0.0; nl + n]);
        solve.forward(&rin3, &mut rout3, &mut []);
        solve.vjp(&rin3, &rout3, &mut [], &mut vec![1.0; n], &mut rg3);
        assert_close(&v3, &rout3, "solve map2 forward");
        assert_close(&g3[0..nl], &rg3[0..nl], "solve map2 grad L");
        assert_close(&g3[nl + 2..nl + 2 + n], &rg3[nl..], "solve map2 grad b");
    }

    #[test]
    fn specialized_unary_reverse_adjoints_match_finite_diff_across_index_kinds() {
        let n = 20;
        let x: Vec<f64> = (0..n).map(|i| 0.35 + 0.17 * i as f64).collect();
        let mut b = ProgramBuilder::new(n, Vec::new());
        let mut roots = Vec::new();
        // Contiguous Run + aliased List + Same inputs across all 5 specialized ops.
        for s in 0..n {
            let v = Expr::Slot(s);
            let aliased = Expr::Slot((s * 3) % n);
            let same = Expr::Slot(0);
            roots.push(
                b.expr(&(v.clone().square() + aliased.clone().square()))
                    .unwrap(),
            );
            roots.push(b.expr(&(v.clone().ln() + aliased.clone().ln())).unwrap());
            roots.push(
                b.expr(&(v.clone().recip() + aliased.clone().recip()))
                    .unwrap(),
            );
            roots.push(
                b.expr(&(v.clone().sqrt() + aliased.clone().sqrt()))
                    .unwrap(),
            );
            roots.push(
                b.expr(&(v.sigmoid() + aliased.sigmoid() + (same * Expr::c(0.5)).sigmoid()))
                    .unwrap(),
            );
        }
        let (_, _, grad) = run(&b, &roots, &x);
        // Exact symbolic gradient parity (1e-11).
        let slots: Vec<u32> = (0..n).map(|s| b.slot(s)).collect();
        let mut total = b.constant(0.0);
        for &r in &roots {
            total = b.bin(BinOp::Add, total, r);
        }
        let zero = b.constant(0.0);
        let symbolic: Vec<u32> = b
            .gradient(total, &slots)
            .unwrap()
            .into_iter()
            .map(|d| d.unwrap_or(zero))
            .collect();
        let (_, want_sym, _) = run(&b, &symbolic, &x);
        assert_close(&grad, &want_sym, "specialized unary reverse vs symbolic");

        // 4th-order Richardson central finite differences.
        let h = 1e-4;
        let eval_sum = |pt: &[f64]| -> f64 { run(&b, &roots, pt).1.iter().sum() };
        let fd: Vec<f64> = (0..n)
            .map(|i| {
                let at = |d: f64| {
                    let mut pt = x.clone();
                    pt[i] += d;
                    eval_sum(&pt)
                };
                (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h)
            })
            .collect();
        for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (g - f).abs() <= 1e-8 * f.abs().max(1.0),
                "specialized unary reverse vs finite diff[{i}]: {g} vs {f}"
            );
        }
    }

    #[test]
    fn log_sigmoid_and_softplus_preserve_extreme_tails_and_gradients() {
        // Test batched `UnOp::Softplus`, `UnOp::Sigmoid`, and `UnOp::LogSigmoid` across
        // extreme positive cancellation (`+40`, `+730`) and negative subnormal (`-730`) tails.
        let xs = [-730.0_f64, -715.0, -40.0, 0.0, 40.0, 730.0];
        let n = xs.len();

        let mut b_sp = ProgramBuilder::new(n, Vec::new());
        let roots_sp: Vec<u32> = (0..n)
            .map(|i| b_sp.expr(&Expr::Slot(i).softplus()).unwrap())
            .collect();
        let (_, vals_sp, grads_sp) = run(&b_sp, &roots_sp, &xs);
        for (i, &x) in xs.iter().enumerate() {
            let (want_v, want_g) = numenomics_core::special::softplus_and_sigmoid(x);
            assert_eq!(vals_sp[i], want_v, "softplus value at x={x}");
            assert_eq!(grads_sp[i], want_g, "softplus grad at x={x}");
            if x < -700.0 {
                assert!(vals_sp[i] > 0.0 && grads_sp[i] > 0.0);
            }
        }

        let mut b_ls = ProgramBuilder::new(n, Vec::new());
        let roots_ls: Vec<u32> = (0..n)
            .map(|i| b_ls.expr(&Expr::Slot(i).log_sigmoid()).unwrap())
            .collect();
        let (_, vals_ls, grads_ls) = run(&b_ls, &roots_ls, &xs);
        for (i, &x) in xs.iter().enumerate() {
            let want_v = numenomics_core::special::log_sigmoid(x);
            let want_g = numenomics_core::special::sigmoid(-x);
            assert_eq!(vals_ls[i], want_v, "log_sigmoid value at x={x}");
            assert_eq!(grads_ls[i], want_g, "log_sigmoid grad at x={x}");
            if x >= 40.0 {
                assert!(
                    vals_ls[i] < 0.0 && grads_ls[i] > 0.0,
                    "x={x}: cancelled to 0"
                );
            }
        }
    }

    #[test]
    fn cancelled_matrix_outputs_retain_shared_scale_witnesses() {
        let mut b = ProgramBuilder::new(1, Vec::new());
        let x = b.slot(0);
        let check = b.un(UnOp::AssertPosFinite, x);
        let one = b.constant(1.0);
        let mut args = vec![one; 128];
        args[85] = check;
        let outputs = b.call(
            ArrayMap::MatMul {
                r: 8,
                k: 8,
                c: 8,
                active: [true, true],
            },
            args,
        );
        let live = b.reachable(outputs.iter().copied(), |id| id != outputs[0]);
        assert!(live[check as usize] && !live[x as usize]);
        for id in [outputs[10], outputs[0], outputs[63]] {
            let row = b.linearize(&[(id, 1.0), (id, -1.0)]);
            assert_eq!(row.terms, vec![(check, 1.0)]);
        }
        assert_eq!(b.calls[0].witnesses.get(), Some(&vec![check]));
    }

    #[test]
    fn stage_data_const_array_map_calls_fold_at_compile_time() {
        // 1. Constant Cholesky + SolveLower fold completely into `TNode::Const` with zero
        //    runtime `ArrayMap` calls (`calls_len() == 0`) and exact numerical values.
        let mut b = ProgramBuilder::new(1, Vec::new());
        // 2x2 SPD matrix [[4.0, 2.0], [2.0, 5.0]] -> L = [[2.0, 0.0], [1.0, 2.0]].
        let a_packed = vec![b.constant(4.0), b.constant(2.0), b.constant(5.0)];
        let l_packed = b.call(ArrayMap::Cholesky { n: 2 }, a_packed);
        assert_eq!(b.calls_len(), 0, "constant Cholesky must fold at call time");
        assert!((b.as_const(l_packed[0]).unwrap() - 2.0).abs() < 1e-14);
        assert!((b.as_const(l_packed[1]).unwrap() - 1.0).abs() < 1e-14);
        assert!((b.as_const(l_packed[2]).unwrap() - 2.0).abs() < 1e-14);

        let mut solve_args = l_packed;
        solve_args.push(b.constant(4.0));
        solve_args.push(b.constant(6.0));
        let sol = b.call(ArrayMap::SolveLower { n: 2 }, solve_args);
        assert_eq!(
            b.calls_len(),
            0,
            "constant SolveLower must fold at call time"
        );
        // L * [2.0, 2.0]^T = [4.0, 2.0 + 4.0]^T = [4.0, 6.0]^T.
        assert!((b.as_const(sol[0]).unwrap() - 2.0).abs() < 1e-14);
        assert!((b.as_const(sol[1]).unwrap() - 2.0).abs() < 1e-14);

        // 2. Constant Hypot folds to exact 5.0.
        let h_args = vec![b.constant(3.0), b.constant(4.0)];
        let h = b.call(ArrayMap::Hypot, h_args);
        assert_eq!(b.calls_len(), 0);
        assert!((b.as_const(h[0]).unwrap() - 5.0).abs() < 1e-14);

        // 3. Non-SPD constant Cholesky produces non-finite outputs, so folding is skipped and
        //    runtime evaluation cleanly surfaces NaN / OutsideSupport.
        let bad_packed = vec![b.constant(-1.0), b.constant(0.0), b.constant(1.0)];
        let bad_l = b.call(ArrayMap::Cholesky { n: 2 }, bad_packed);
        assert_eq!(
            b.calls_len(),
            1,
            "non-finite constant Cholesky must stay on tape for OutsideSupport parity"
        );
        let (_, vals, _) = run(&b, &bad_l, &[0.0]);
        assert!(vals.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn select_batch_index_run_spanning_const_and_computed_preserves_gradient() {
        // Regression for P1 #1: `Index::Run` starting in the constant table and extending into
        // computed slots (e.g. `[0.0, -x]`) MUST be classified active and propagate the computed
        // lane's derivative without dropping it.
        let mut b = ProgramBuilder::new(1, Vec::new());
        let x = b.slot(0);
        let zero = b.constant(0.0);
        let neg_x = b.un(UnOp::Neg, x);
        let outs = b.call(
            ArrayMap::SelectBatch {
                cmp: crate::array_map::CmpOp::Gt,
                n_lanes: 2,
            },
            vec![
                x, x, // lhs
                zero, zero, // rhs
                zero, neg_x, // then_v: [const(1), computed(2)] -> Index::Run(1)
                zero, zero, // else_v
            ],
        );
        let (prog, vals, grad) = run(&b, &outs, &[2.5]);
        assert!(
            prog.batches.iter().any(|bt| matches!(
                bt.op,
                Op::SelectBatch {
                    then_v: Index::Run(s),
                    ..
                } if s == prog.n_slots && s + bt.n > prog.n_slots + prog.constants.len()
            )),
            "expected Op::SelectBatch with then_v as Index::Run spanning [const, computed], got {:?}",
            prog.batches
        );
        assert_eq!(vals, vec![0.0, -2.5]);
        assert!(
            (grad[0] - (-1.0)).abs() <= 1e-14,
            "expected grad -1.0 for [0.0, -x] run, got {}",
            grad[0]
        );

        // Central finite difference check.
        let h = 1e-6;
        let f = |v: f64| run(&b, &outs, &[v]).1.iter().sum::<f64>();
        let fd = (f(2.5 + h) - f(2.5 - h)) / (2.0 * h);
        assert!((grad[0] - fd).abs() <= 1e-8, "grad={} vs fd={fd}", grad[0]);
    }

    #[test]
    fn hoist_inv_div_preserves_ad_and_ieee754_edge_cases() {
        // 1. Plated division by dynamic unbounded divisor `c = slot(0)`:
        //    must hoist at runtime when `c` and `1/c` are normal, AND preserve exact IEEE-754
        //    semantics when `c` is `0.0`, `-0.0`, subnormal `1e-310` (`1/c = inf`!), huge `1e308`,
        //    `±Inf`, or `NaN`.
        let n = 64;
        let mut b_on = ProgramBuilder::new(n + 1, Vec::new());
        let c = b_on.slot(0);
        let mut roots = Vec::with_capacity(n);
        for i in 0..n {
            let xi = b_on.slot(1 + i);
            let q = b_on.bin(BinOp::Div, xi, c);
            roots.push(q);
        }
        let mut b_off = b_on.clone();
        b_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let p_on = b_on.finish(&roots);
        let p_off = b_off.finish(&roots);
        // Unbounded dynamic divisor MUST NOT be rewritten to UnOp::Recip statically!
        assert!(
            !p_on
                .0
                .batches
                .iter()
                .any(|bt| matches!(bt.op, Op::Un(UnOp::Recip, _))),
            "unbounded divisor must not be statically rewritten to Recip"
        );

        let base_xs: Vec<f64> = (0..n).map(|i| -2.0 + 0.07 * (i as f64)).collect();
        for &c_val in &[
            2.37,
            -0.31,
            1e-100,
            1e100,
            1e-310, // subnormal: 1/c = +inf!
            -1e-310,
            1e308, // huge: 1/c is subnormal!
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let mut x = Vec::with_capacity(n + 1);
            x.push(c_val);
            if c_val.abs().to_bits() == 1e-310_f64.to_bits() {
                // Subnormal numerator / subnormal denominator = finite O(1), MUST NOT become inf!
                x.extend((0..n).map(|i| ((i as f64) + 1.0) * 1e-310));
            } else {
                x.extend_from_slice(&base_xs);
            }
            let (_, v_on, g_on) = run_program(p_on.clone(), &roots, &x);
            let (_, v_off, g_off) = run_program(p_off.clone(), &roots, &x);
            for i in 0..n {
                if v_off[i].is_nan() {
                    assert!(v_on[i].is_nan(), "c={c_val:e} row {i}: expected NaN");
                } else if v_off[i].is_infinite() {
                    assert_eq!(v_on[i], v_off[i], "c={c_val:e} row {i}");
                } else {
                    let tol = 1e-13 * v_off[i].abs().max(1.0);
                    assert!(
                        (v_on[i] - v_off[i]).abs() <= tol,
                        "c={c_val:e} row {i}: on={} off={}",
                        v_on[i],
                        v_off[i]
                    );
                }
            }
            for j in 0..=n {
                if g_off[j].is_nan() {
                    assert!(g_on[j].is_nan(), "c={c_val:e} grad {j}: expected NaN");
                } else if g_off[j].is_infinite() {
                    assert_eq!(g_on[j], g_off[j], "c={c_val:e} grad {j}");
                } else {
                    let tol = 1e-13 * g_off[j].abs().max(1.0);
                    assert!(
                        (g_on[j] - g_off[j]).abs() <= tol,
                        "c={c_val:e} grad {j}: on={} off={}",
                        g_on[j],
                        g_off[j]
                    );
                }
            }
        }

        // 2. Compile-time constant divisor `c = 2.5` (`|c| >= 1.0`) MUST be statically hoisted
        //    into `Mul(_, 1 / c)` with exact forward & reverse AD parity (< 1e-13).
        let mut b2_on = ProgramBuilder::new(n, Vec::new());
        let denom = b2_on.constant(2.5);
        let mut r2 = Vec::with_capacity(n);
        let mut acc = b2_on.slot(0);
        for i in 0..n {
            let xi = b2_on.slot(i);
            let num = if i % 2 == 0 {
                xi
            } else {
                acc = b2_on.bin(BinOp::Add, acc, xi);
                acc
            };
            r2.push(b2_on.bin(BinOp::Div, num, denom));
        }
        let mut b2_off = b2_on.clone();
        b2_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let p2_on = b2_on.finish(&r2);
        let p2_off = b2_off.finish(&r2);
        assert!(
            !p2_on
                .0
                .batches
                .iter()
                .any(|bt| matches!(bt.op, Op::Bin(BinOp::Div, _, _))),
            "constant divisor |c| >= 1.0 should hoist all Div batches into Mul"
        );
        let (_, v2_on, g2_on) = run_program(p2_on, &r2, &base_xs);
        let (_, v2_off, g2_off) = run_program(p2_off, &r2, &base_xs);
        for i in 0..n {
            assert!((v2_on[i] - v2_off[i]).abs() <= 1e-13 * v2_off[i].abs().max(1.0));
        }
        for j in 0..n {
            assert!((g2_on[j] - g2_off[j]).abs() <= 1e-13 * g2_off[j].abs().max(1.0));
        }

        // 3. Astra R2 regression (P1 #3): shared-`inv` reverse-AD sum overflow on dynamic `d`:
        //    `d = clamp(c, 1.0, 3.0)`, `f = x / d + y / d` at `(2.0, 1e308, 1e308)` MUST keep
        //    `BinOp::Div` and yield exact finite `df/dc = -5e307`, NOT `-inf`.
        let mut b3_on = ProgramBuilder::new(3, Vec::new());
        let sc3 = b3_on.slot(0);
        let sx3 = b3_on.slot(1);
        let sy3 = b3_on.slot(2);
        let c1 = b3_on.constant(1.0);
        let c3 = b3_on.constant(3.0);
        let cl_lo = b3_on.bin(BinOp::Max, sc3, c1);
        let d3 = b3_on.bin(BinOp::Min, cl_lo, c3);
        let q1 = b3_on.bin(BinOp::Div, sx3, d3);
        let q2 = b3_on.bin(BinOp::Div, sy3, d3);
        let f3 = b3_on.bin(BinOp::Add, q1, q2);
        let mut b3_off = b3_on.clone();
        b3_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let p3_on = b3_on.finish(&[f3]);
        let p3_off = b3_off.finish(&[f3]);
        let x3 = [2.0, 1e308, 1e308];
        let (_, v3_on, g3_on) = run_program(p3_on, &[f3], &x3);
        let (_, v3_off, g3_off) = run_program(p3_off, &[f3], &x3);
        assert!((v3_on[0] - v3_off[0]).abs() <= 1e-13 * v3_off[0].abs());
        let expected_dc3 = -5e307_f64;
        assert!(
            g3_on[0].is_finite(),
            "dynamic d in [1, 3] denominator grad must not overflow via shared inv, got {}",
            g3_on[0]
        );
        assert!(
            (g3_on[0] - expected_dc3).abs() <= 1e-12 * expected_dc3.abs(),
            "dc3 got {:e}, expected {:e} (off={:e})",
            g3_on[0],
            expected_dc3,
            g3_off[0]
        );
    }

    #[test]
    fn hoist_inv_div_r1_review_regressions() {
        // P1 #1: `Program::mix_fingerprint` and `Program::exact_eq` MUST distinguish `hoist_inv_div`.
        let mut b_fp_on = ProgramBuilder::new(5, Vec::new());
        let c_fp = b_fp_on.slot(0);
        let r_fp: Vec<u32> = (0..4)
            .map(|i| {
                let xi = b_fp_on.slot(1 + i);
                b_fp_on.bin(BinOp::Div, xi, c_fp)
            })
            .collect();
        let mut b_fp_off = b_fp_on.clone();
        b_fp_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let (p_fp_on, _) = b_fp_on.finish(&r_fp);
        let (p_fp_off, _) = b_fp_off.finish(&r_fp);
        assert!(!p_fp_on.exact_eq(&p_fp_off));
        let (mut h_on, mut h_off) = (0xcbf2_9ce4_8422_2325_u64, 0xcbf2_9ce4_8422_2325_u64);
        p_fp_on.mix_fingerprint(&mut h_on);
        p_fp_off.mix_fingerprint(&mut h_off);
        assert_ne!(
            h_on, h_off,
            "Program::mix_fingerprint must cover hoist_inv_div"
        );

        // P1 #2: Runtime reciprocal hoisting denominator adjoint overflow regression:
        // `c = 1e100`, `x[i] = 1e200`, `root[i] = (x[i] / c - 1e100) * 1e210` (64 roots)
        // MUST yield finite `dc = -6.4e211`, NOT `-inf`.
        let n_p12 = 64_usize;
        let mut b_p12 = ProgramBuilder::new(n_p12 + 1, Vec::new());
        let c12 = b_p12.slot(0);
        let shift12 = b_p12.constant(1e100);
        let scale12 = b_p12.constant(1e210);
        let mut roots12 = Vec::with_capacity(n_p12);
        for i in 0..n_p12 {
            let xi = b_p12.slot(1 + i);
            let q = b_p12.bin(BinOp::Div, xi, c12);
            let diff = b_p12.bin(BinOp::Sub, q, shift12);
            roots12.push(b_p12.bin(BinOp::Mul, diff, scale12));
        }
        let mut b_p12_off = b_p12.clone();
        b_p12_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let p12_on = b_p12.finish(&roots12);
        let p12_off = b_p12_off.finish(&roots12);
        let mut x12 = vec![1e100];
        x12.extend(std::iter::repeat_n(1e200, n_p12));
        let (_, _, g12_on) = run_program(p12_on, &roots12, &x12);
        let (_, _, g12_off) = run_program(p12_off, &roots12, &x12);
        assert!(
            g12_on[0].is_finite(),
            "denominator adjoint must stay finite, got {}",
            g12_on[0]
        );
        let expected_dc = -6.4e211_f64;
        assert!(
            (g12_on[0] - expected_dc).abs() <= 1e-12 * expected_dc.abs(),
            "dc got {:e}, expected {:e} (off={:e})",
            g12_on[0],
            expected_dc,
            g12_off[0]
        );

        // P1 #3: Static reciprocal rewrite MUST NOT break exact HVP on small bounded denominators:
        // `d = min(max(c, 1e-120), 1e-110)`, `f = x / d + y / d` at `(1e-115, 1e-120, 1e-120)`,
        // direction `(1, 0, 0)` -> HVP w.r.t. `c` MUST be finite `4e225`, NOT `+inf`.
        let mut b_hvp = ProgramBuilder::new(3, Vec::new());
        let sc = b_hvp.slot(0);
        let sx = b_hvp.slot(1);
        let sy = b_hvp.slot(2);
        let lo_c = b_hvp.constant(1e-120);
        let hi_c = b_hvp.constant(1e-110);
        let clamped_lo = b_hvp.bin(BinOp::Max, sc, lo_c);
        let d_node = b_hvp.bin(BinOp::Min, clamped_lo, hi_c);
        let t1 = b_hvp.bin(BinOp::Div, sx, d_node);
        let t2 = b_hvp.bin(BinOp::Div, sy, d_node);
        let f_node = b_hvp.bin(BinOp::Add, t1, t2);
        let mut b_hvp_off = b_hvp.clone();
        b_hvp_off.set_opt_flags(ProgramOptFlags {
            hoist_inv_div: false,
            ..ProgramOptFlags::default()
        });
        let (p_hvp_on, pos_hvp_on) = b_hvp.finish(&[f_node]);
        let (p_hvp_off, pos_hvp_off) = b_hvp_off.finish(&[f_node]);
        let mut hsc_on = hvp::HvpScratch::default();
        let mut hsc_off = hvp::HvpScratch::default();
        let pt = [1e-115, 1e-120, 1e-120];
        let dir = [1.0, 0.0, 0.0];
        p_hvp_on.forward_hvp(&mut hsc_on, |vals, d_vals| {
            vals.copy_from_slice(&pt);
            d_vals.copy_from_slice(&dir);
        });
        p_hvp_on.clear_hvp_adjoints(&mut hsc_on);
        hsc_on.adj[pos_hvp_on[f_node as usize] as usize] = 1.0;
        p_hvp_on.reverse_hvp(&mut hsc_on);

        p_hvp_off.forward_hvp(&mut hsc_off, |vals, d_vals| {
            vals.copy_from_slice(&pt);
            d_vals.copy_from_slice(&dir);
        });
        p_hvp_off.clear_hvp_adjoints(&mut hsc_off);
        hsc_off.adj[pos_hvp_off[f_node as usize] as usize] = 1.0;
        p_hvp_off.reverse_hvp(&mut hsc_off);

        let expected_hvp = 4e225_f64;
        assert!(
            hsc_on.d_adj[0].is_finite(),
            "HVP d_adj[0] must stay finite, got {}",
            hsc_on.d_adj[0]
        );
        assert!(
            (hsc_on.d_adj[0] - expected_hvp).abs() <= 1e-12 * expected_hvp,
            "HVP d_adj[0]={:e} vs expected {:e} (off={:e})",
            hsc_on.d_adj[0],
            expected_hvp,
            hsc_off.d_adj[0]
        );

        // P2 #5: Forward `x * (1 / c)` overflow where `x / c` is finite:
        // `x = 5.932387345045642e305`, `c = 0.0033` -> exact finite `1.7976931348623157e308`.
        let x_edge = 5.932_387_345_045_642e305_f64;
        let c_edge = 0.0033_f64;
        let exact_q = x_edge / c_edge;
        assert!(exact_q.is_finite());
        assert!((x_edge * (1.0 / c_edge)).is_infinite());

        // Dynamic divisor `c` (runtime fast path) AND compile-time constant divisor `c = 0.0033`.
        let n_p25 = 16_usize;
        let mut b_dyn = ProgramBuilder::new(n_p25 + 1, Vec::new());
        let sc_dyn = b_dyn.slot(0);
        let r_dyn: Vec<u32> = (0..n_p25)
            .map(|i| {
                let xi = b_dyn.slot(1 + i);
                b_dyn.bin(BinOp::Div, xi, sc_dyn)
            })
            .collect();
        let p_dyn = b_dyn.finish(&r_dyn);
        let mut x_dyn = vec![c_edge];
        x_dyn.extend(std::iter::repeat_n(x_edge, n_p25));
        let (_, v_dyn, _) = run_program(p_dyn, &r_dyn, &x_dyn);
        for (i, &vi) in v_dyn.iter().enumerate() {
            assert!(
                vi.is_finite() && (vi - exact_q).abs() <= 1e-13 * exact_q,
                "dynamic hoist_inv_div lane {i} overflowed: got {vi:e}, expected {exact_q:e}"
            );
        }

        let mut b_const = ProgramBuilder::new(n_p25, Vec::new());
        let c_const = b_const.constant(c_edge);
        let r_const: Vec<u32> = (0..n_p25)
            .map(|i| {
                let xi = b_const.slot(i);
                b_const.bin(BinOp::Div, xi, c_const)
            })
            .collect();
        let p_const = b_const.finish(&r_const);
        let x_const = vec![x_edge; n_p25];
        let (_, v_const, _) = run_program(p_const, &r_const, &x_const);
        for (i, &vi) in v_const.iter().enumerate() {
            assert!(
                vi.is_finite() && (vi - exact_q).abs() <= 1e-13 * exact_q,
                "constant hoist_inv_div lane {i} overflowed: got {vi:e}, expected {exact_q:e}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "empirical 5-seed ablation microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_wave1c_hoist_inv_div_ablation() {
        use std::hint::black_box;
        use std::time::Instant;

        // Balanced pairwise reduction (matching `CompiledDensity::add_log_density`) so the
        // benchmark measures plated `Div` rather than an O(N) sequential `Op::Steps` chain.
        let sum_balanced = |b: &mut ProgramBuilder, mut terms: Vec<u32>| -> u32 {
            while terms.len() > 1 {
                let mut next = Vec::with_capacity(terms.len().div_ceil(2));
                for chunk in terms.chunks(2) {
                    if chunk.len() == 2 {
                        next.push(b.bin(BinOp::Add, chunk[0], chunk[1]));
                    } else {
                        next.push(chunk[0]);
                    }
                }
                terms = next;
            }
            terms[0]
        };

        for &n in &[64_usize, 256, 1024, 4096] {
            let mut b_on = ProgramBuilder::new(n + 1, Vec::new());
            let sigma = b_on.slot(0);
            let terms: Vec<u32> = (0..n)
                .map(|i| {
                    let xi = b_on.slot(1 + i);
                    let z = b_on.bin(BinOp::Div, xi, sigma);
                    b_on.un(UnOp::Square, z)
                })
                .collect();
            let acc = sum_balanced(&mut b_on, terms);
            let mut b_off = b_on.clone();
            b_off.set_opt_flags(ProgramOptFlags {
                hoist_inv_div: false,
                ..ProgramOptFlags::default()
            });
            let (p_on, pos_on) = b_on.finish(&[acc]);
            let (p_off, pos_off) = b_off.finish(&[acc]);
            let root_on = pos_on[acc as usize] as usize;
            let root_off = pos_off[acc as usize] as usize;
            let iters = (400_000 / n).max(300);

            let mut base_fwd = Vec::with_capacity(5);
            let mut opt_fwd = Vec::with_capacity(5);
            let mut base_both = Vec::with_capacity(5);
            let mut opt_both = Vec::with_capacity(5);
            let mut sc_on = ProgramScratch::default();
            let mut sc_off = ProgramScratch::default();
            for seed in 0..5 {
                let mut x = vec![1.37 + 0.1 * f64::from(seed)];
                x.extend((0..n).map(|i| -1.5 + 3.0 * (i as f64) / (n as f64)));

                let t0 = Instant::now();
                for _ in 0..iters {
                    p_off.forward(&mut sc_off, |s| s.copy_from_slice(black_box(&x)));
                    black_box(sc_off.vals[root_off]);
                }
                base_fwd.push(t0.elapsed().as_nanos() as f64 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    p_on.forward(&mut sc_on, |s| s.copy_from_slice(black_box(&x)));
                    black_box(sc_on.vals[root_on]);
                }
                opt_fwd.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                for _ in 0..iters {
                    p_off.forward(&mut sc_off, |s| s.copy_from_slice(black_box(&x)));
                    p_off.clear_adjoints(&mut sc_off);
                    sc_off.adj[root_off] = 1.0;
                    p_off.reverse(&mut sc_off);
                    black_box(sc_off.adj[0]);
                }
                base_both.push(t0.elapsed().as_nanos() as f64 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    p_on.forward(&mut sc_on, |s| s.copy_from_slice(black_box(&x)));
                    p_on.clear_adjoints(&mut sc_on);
                    sc_on.adj[root_on] = 1.0;
                    p_on.reverse(&mut sc_on);
                    black_box(sc_on.adj[0]);
                }
                opt_both.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            }
            for v in [&mut base_fwd, &mut opt_fwd, &mut base_both, &mut opt_both] {
                v.sort_by(f64::total_cmp);
            }
            println!(
                "hoist_inv_div (fwd)      n={n:4}: base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
                base_fwd[2],
                opt_fwd[2],
                base_fwd[2] / opt_fwd[2]
            );
            println!(
                "hoist_inv_div (fwd+rev)  n={n:4}: base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
                base_both[2],
                opt_both[2],
                base_both[2] / opt_both[2]
            );
        }
    }

    #[test]
    fn program_partial_eq_checks_has_select_batch_and_hoist_inv_div() {
        let mut b = ProgramBuilder::new(2, Vec::new());
        let x = b.slot(0);
        let y = b.slot(1);
        let out = b.bin(BinOp::Add, x, y);
        let (p_base, _) = b.finish(&[out]);

        let mut p_select = p_base.clone();
        p_select.has_select_batch = !p_base.has_select_batch;
        assert_ne!(
            p_base, p_select,
            "Program::PartialEq must distinguish `has_select_batch`"
        );

        let mut p_hoist = p_base.clone();
        p_hoist.hoist_inv_div = !p_base.hoist_inv_div;
        assert_ne!(
            p_base, p_hoist,
            "Program::PartialEq must distinguish `hoist_inv_div`"
        );
    }
}
