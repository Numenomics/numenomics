//! Runtime WGSL Dekker double-float precision probe (WGSL §15.7 / #320).

use core::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::device::GpuError;

use super::double_float::DoubleFloat;
#[cfg(feature = "vulkan")]
use super::wgsl_kernels::DEKKER_DF_PROBE_WGSL;

// ============================================================================
// 4b. Runtime WGSL Dekker Double-Float Precision Probe (WGSL §15.7 / #320)
// ============================================================================

/// Operation code dispatched by [`DEKKER_DF_PROBE_WGSL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DfProbeOp {
    /// Knuth error-free `df_two_sum(a.hi, b.hi)`.
    TwoSum = 0,
    /// Veltkamp-Dekker error-free `df_two_prod(a.hi, b.hi)`.
    TwoProd = 1,
    /// Dekker double-float addition `df_add(a, b)`.
    Add = 2,
    /// Dekker double-float subtraction `df_sub(a, b)`.
    Sub = 3,
    /// Dekker double-float multiplication `df_mul(a, b)`.
    Mul = 4,
    /// Dekker fast two-sum `df_quick_two_sum(a.hi, b.hi)` (requires `|a.hi| >= |b.hi|`).
    QuickTwoSum = 5,
    /// Dekker double-float strict comparison `df_lt(a, b)` (`1.0` if true, `0.0` if false).
    Lt = 6,
}

/// Single runtime storage-buffer probe case for [`DEKKER_DF_PROBE_WGSL`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeCase {
    /// Human-readable description of the adversarial operand pair.
    pub label: String,
    /// WGSL `df_*` operation under test.
    pub op: DfProbeOp,
    /// Left operand (`a.hi` used for scalar `df_two_sum`/`df_two_prod`/`df_quick_two_sum`).
    pub a: DoubleFloat,
    /// Right operand (`b.hi` used for scalar `df_two_sum`/`df_two_prod`/`df_quick_two_sum`).
    pub b: DoubleFloat,
}

impl DfProbeCase {
    /// Construct a scalar-pair probe case (`a.lo = b.lo = 0.0`).
    #[must_use]
    pub fn scalar(label: impl Into<String>, op: DfProbeOp, a: f32, b: f32) -> Self {
        Self {
            label: label.into(),
            op,
            a: DoubleFloat::from_f32(a),
            b: DoubleFloat::from_f32(b),
        }
    }

    /// Construct a double-float probe case.
    #[must_use]
    pub fn df(label: impl Into<String>, op: DfProbeOp, a: DoubleFloat, b: DoubleFloat) -> Self {
        Self {
            label: label.into(),
            op,
            a,
            b,
        }
    }

    /// Evaluate the exact Rust CPU reference for this probe case.
    #[must_use]
    pub fn eval_cpu_reference(&self) -> DoubleFloat {
        match self.op {
            DfProbeOp::TwoSum => DoubleFloat::two_sum(self.a.hi, self.b.hi),
            DfProbeOp::TwoProd => DoubleFloat::two_prod(self.a.hi, self.b.hi),
            DfProbeOp::Add => self.a + self.b,
            DfProbeOp::Sub => self.a - self.b,
            DfProbeOp::Mul => self.a * self.b,
            DfProbeOp::QuickTwoSum => DoubleFloat::quick_two_sum(self.a.hi, self.b.hi),
            DfProbeOp::Lt => DoubleFloat::from_f32(if self.a.lt(self.b) { 1.0 } else { 0.0 }),
        }
    }
}

/// Detailed diagnostic for a single failed [`DfProbeCase`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeCaseFailure {
    /// Zero-based index into the probe corpus.
    pub case_index: usize,
    /// Human-readable label of the failing case.
    pub label: String,
    /// Operation under test.
    pub op: DfProbeOp,
    /// Expected `hi` from Rust CPU reference.
    pub expected_hi: f32,
    /// Expected `lo` error term from Rust CPU reference.
    pub expected_lo: f32,
    /// Actual `hi` returned by the GPU shader.
    pub actual_hi: f32,
    /// Actual `lo` error term returned by the GPU shader.
    pub actual_lo: f32,
    /// ULP distance on `hi` (`None` if non-finite mismatch).
    pub ulps_hi: Option<u32>,
    /// ULP distance on `lo` (`None` if non-finite mismatch).
    pub ulps_lo: Option<u32>,
    /// Failure explanation.
    pub reason: String,
}

/// Structured report from probing the production WGSL Dekker `df_*` operations
/// on a GPU adapter (WGSL §15.7 / Jeannerod & Zimmermann ARITH 2025, hal-04875749).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DfProbeReport {
    /// Human-readable GPU/Vulkan adapter name.
    pub adapter_name: String,
    /// Compute backend identifier (e.g. `"Vulkan (Cpu, SwiftShader driver)"`).
    pub backend: String,
    /// `true` iff every adversarial probe case preserved its `hi` and `lo` Dekker error terms.
    pub all_passed: bool,
    /// `true` iff every probe case matched the Rust CPU reference bit-for-bit on both `hi` and `lo`.
    pub all_bit_exact: bool,
    /// Total number of adversarial cases executed.
    pub cases_tested: usize,
    /// Worst finite ULP discrepancy observed on `hi` across all cases.
    pub max_ulps_hi: u32,
    /// Worst finite ULP discrepancy observed on `lo` across all cases.
    pub max_ulps_lo: u32,
    /// Detailed list of any failing probe cases (empty when `all_passed == true`).
    pub failures: Vec<DfProbeCaseFailure>,
}

impl DfProbeReport {
    /// Returns `true` iff this adapter is certified safe for WGSL Dekker `df_*` MH acceptance.
    ///
    /// Fails closed whenever `all_passed == false`, `cases_tested == 0`, or any failure was
    /// recorded.
    #[must_use]
    pub const fn is_safe_for_df_mh(&self) -> bool {
        self.all_passed && self.cases_tested > 0 && self.failures.is_empty()
    }

    /// Enforce the fail-closed Dekker `df_*` precision guard, returning
    /// [`GpuError::DekkerDfPrecisionLost`] if this adapter failed the probe.
    ///
    /// # Errors
    /// Returns [`GpuError::DekkerDfPrecisionLost`] if `!self.is_safe_for_df_mh()`.
    pub fn require_safe_for_df_mh(&self) -> Result<(), GpuError> {
        if self.is_safe_for_df_mh() {
            return Ok(());
        }
        let detail = if let Some(first) = self.failures.first() {
            format!(
                "{} of {} cases failed (max_ulps_hi={}, max_ulps_lo={}); first failure [{}]: {}",
                self.failures.len(),
                self.cases_tested,
                self.max_ulps_hi,
                self.max_ulps_lo,
                first.label,
                first.reason
            )
        } else {
            format!(
                "probe did not certify adapter (all_passed={}, cases_tested={})",
                self.all_passed, self.cases_tested
            )
        };
        Err(GpuError::DekkerDfPrecisionLost {
            adapter_name: self.adapter_name.clone(),
            detail,
        })
    }

    /// Build a fail-closed [`DfProbeReport`] when the probe shader could not compile, execute,
    /// or read back on an adapter.
    #[must_use]
    pub fn probe_execution_failed(
        adapter_name: impl Into<String>,
        backend: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            adapter_name: adapter_name.into(),
            backend: backend.into(),
            all_passed: false,
            all_bit_exact: false,
            cases_tested: 0,
            max_ulps_hi: u32::MAX,
            max_ulps_lo: u32::MAX,
            failures: vec![DfProbeCaseFailure {
                case_index: 0,
                label: "probe_execution".to_owned(),
                op: DfProbeOp::TwoSum,
                expected_hi: 0.0,
                expected_lo: 0.0,
                actual_hi: f32::NAN,
                actual_lo: f32::NAN,
                ulps_hi: None,
                ulps_lo: None,
                reason: reason.into(),
            }],
        }
    }
}

/// Ordered IEEE-754 `f32` key mapping finite values monotonically into `u32`
/// (`+0.0` and `-0.0` map to the same key `0x8000_0000`).
#[inline]
fn ordered_f32_key(x: f32) -> u32 {
    let bits = if x == 0.0 { 0_u32 } else { x.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        (!bits).wrapping_add(1)
    } else {
        bits.wrapping_add(0x8000_0000)
    }
}

/// Compute exact IEEE-754 `f32` ULP distance between `actual` and `expected`.
///
/// Treats `+0.0` and `-0.0` as `Some(0)` ULPs apart, identical infinities as `Some(0)`,
/// and returns `None` if either operand is `NaN` or only one is infinite (or opposite infinities).
#[must_use]
#[allow(clippy::float_cmp)]
pub fn f32_ulp_distance(actual: f32, expected: f32) -> Option<u32> {
    if actual.is_nan() || expected.is_nan() {
        return None;
    }
    if actual == expected {
        return Some(0);
    }
    if !actual.is_finite() || !expected.is_finite() {
        return None;
    }
    Some(ordered_f32_key(actual).abs_diff(ordered_f32_key(expected)))
}

/// Standard adversarial operand corpus probing WGSL `df_quick_two_sum`, `df_two_sum`,
/// `df_two_prod`, `df_add`, `df_sub`, `df_mul`, and `df_lt` for compiler reassociation
/// (`b - (s - a)` collapse), Veltkamp split collapse, tie-to-even rounding drift,
/// cancellation residuals, signed zeros, and subnormal-boundary normal residuals.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn default_dekker_df_probe_cases() -> Vec<DfProbeCase> {
    let pow2_m12 = f32::from_bits((127 - 12) << 23); // 2^-12
    let pow2_m13 = f32::from_bits((127 - 13) << 23); // 2^-13
    let pow2_m23 = f32::from_bits((127 - 23) << 23); // 2^-23
    let pow2_m24 = f32::from_bits((127 - 24) << 23); // 2^-24
    let pow2_m25 = f32::from_bits((127 - 25) << 23); // 2^-25
    let pow2_m26 = f32::from_bits((127 - 26) << 23); // 2^-26
    let pow2_m48 = f32::from_bits((127 - 48) << 23); // 2^-48
    let pow2_m50 = f32::from_bits((127 - 50) << 23); // 2^-50
    let pow2_m101 = f32::from_bits((127 - 101) << 23); // 2^-101
    let min_normal = f32::MIN_POSITIVE; // 2^-126 (subnormal boundary, strictly normal)
    let split_edge = f32::from_bits((f32::MAX / 4097.0).to_bits() + 1);

    vec![
        // --- df_quick_two_sum (|a| >= |b|): directly targets `b - (s - a)` ---
        DfProbeCase::scalar(
            "quick_two_sum: 1.0 + 2^-25",
            DfProbeOp::QuickTwoSum,
            1.0,
            pow2_m25,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: 1.0 + 2^-24 (tie-to-even down)",
            DfProbeOp::QuickTwoSum,
            1.0,
            pow2_m24,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: (1 + 2^-23) + 2^-24 (tie-to-even up)",
            DfProbeOp::QuickTwoSum,
            1.0 + pow2_m23,
            pow2_m24,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: 1e7 + 1e-3",
            DfProbeOp::QuickTwoSum,
            1e7_f32,
            1e-3_f32,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: subnormal-boundary residual 2^-101 + 2^-126",
            DfProbeOp::QuickTwoSum,
            pow2_m101,
            min_normal,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: near-equal cancellation (1 + 2^-23) - 1",
            DfProbeOp::QuickTwoSum,
            1.0 + pow2_m23,
            -1.0,
        ),
        DfProbeCase::scalar(
            "quick_two_sum: signed zeros +0.0 + -0.0",
            DfProbeOp::QuickTwoSum,
            0.0,
            -0.0,
        ),
        // --- df_two_sum (both operand orders, cancellation, non-overlapping, signed zeros) ---
        DfProbeCase::scalar("two_sum: 1.0 + 2^-25", DfProbeOp::TwoSum, 1.0, pow2_m25),
        DfProbeCase::scalar(
            "two_sum: 2^-25 + 1.0 (reversed)",
            DfProbeOp::TwoSum,
            pow2_m25,
            1.0,
        ),
        DfProbeCase::scalar(
            "two_sum: (1 + 2^-23) + 2^-24",
            DfProbeOp::TwoSum,
            1.0 + pow2_m23,
            pow2_m24,
        ),
        DfProbeCase::scalar("two_sum: 1e7 + 1e-3", DfProbeOp::TwoSum, 1e7_f32, 1e-3_f32),
        DfProbeCase::scalar(
            "two_sum: 1e-3 + 1e7 (reversed)",
            DfProbeOp::TwoSum,
            1e-3_f32,
            1e7_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: non-overlapping exponents 1e12 + 1e-5",
            DfProbeOp::TwoSum,
            1e12_f32,
            1e-5_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: near-equal cancellation 1.0000001 - 1.0",
            DfProbeOp::TwoSum,
            1.000_000_1_f32,
            -1.0_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: near-equal cancellation 12345.678 - 12345.677",
            DfProbeOp::TwoSum,
            12_345.678_f32,
            -12_345.677_f32,
        ),
        DfProbeCase::scalar(
            "two_sum: subnormal-boundary residual 2^-101 + 2^-126",
            DfProbeOp::TwoSum,
            pow2_m101,
            min_normal,
        ),
        DfProbeCase::scalar(
            "two_sum: subnormal-boundary residual 2^-126 + 2^-101",
            DfProbeOp::TwoSum,
            min_normal,
            pow2_m101,
        ),
        DfProbeCase::scalar(
            "two_sum: signed zeros +0.0 + -0.0",
            DfProbeOp::TwoSum,
            0.0,
            -0.0,
        ),
        DfProbeCase::scalar(
            "two_sum: signed zeros -0.0 + -0.0",
            DfProbeOp::TwoSum,
            -0.0,
            -0.0,
        ),
        // --- df_two_prod (Veltkamp split, dense mantissa, extreme scales, overflow guard) ---
        DfProbeCase::scalar(
            "two_prod: (1 + 2^-12) * (1 + 2^-13)",
            DfProbeOp::TwoProd,
            1.0 + pow2_m12,
            1.0 + pow2_m13,
        ),
        DfProbeCase::scalar(
            "two_prod: 1.3333333 * 1.6666667",
            DfProbeOp::TwoProd,
            1.333_333_3_f32,
            1.666_666_7_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: pi * e",
            DfProbeOp::TwoProd,
            core::f32::consts::PI,
            core::f32::consts::E,
        ),
        DfProbeCase::scalar(
            "two_prod: large * small 1e18 * 1.3333333e-18",
            DfProbeOp::TwoProd,
            1e18_f32,
            1.333_333_3e-18_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: small * large 1e-20 * 1.6666667e20",
            DfProbeOp::TwoProd,
            1e-20_f32,
            1.666_666_7e20_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: subnormal-boundary residual 2^-50*(1+2^-12) * 2^-50*(1+2^-13)",
            DfProbeOp::TwoProd,
            pow2_m50 * (1.0 + pow2_m12),
            pow2_m50 * (1.0 + pow2_m13),
        ),
        DfProbeCase::scalar(
            "two_prod: overflow-guard scaling branch (MAX/4097)+1ulp * -0.812345",
            DfProbeOp::TwoProd,
            split_edge,
            -0.812_345_f32,
        ),
        DfProbeCase::scalar(
            "two_prod: signed zero 0.0 * -1.0",
            DfProbeOp::TwoProd,
            0.0,
            -1.0,
        ),
        // --- df_add (full double-float cancellation & carry) ---
        DfProbeCase::df(
            "df_add: (1, 2^-25) + (2^-25, 2^-48)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: pow2_m25,
                lo: pow2_m48,
            },
        ),
        DfProbeCase::df(
            "df_add: catastrophic hi cancel (1e7, 1e-3) + (-1e7, 2e-3)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
            DoubleFloat {
                hi: -1e7_f32,
                lo: 2e-3_f32,
            },
        ),
        DfProbeCase::df(
            "df_add: (1e6 + 0.123456789) + (-1e6 + 0.987654321)",
            DfProbeOp::Add,
            DoubleFloat::from_f64(1e6 + 0.123_456_789),
            DoubleFloat::from_f64(-1e6 + 0.987_654_321),
        ),
        DfProbeCase::df(
            "df_add: subnormal-boundary cancel (2^-101, 2^-126) + (-2^-101, 2^-126)",
            DfProbeOp::Add,
            DoubleFloat {
                hi: pow2_m101,
                lo: min_normal,
            },
            DoubleFloat {
                hi: -pow2_m101,
                lo: min_normal,
            },
        ),
        DfProbeCase::df(
            "df_add: signed zeros",
            DfProbeOp::Add,
            DoubleFloat { hi: 0.0, lo: 0.0 },
            DoubleFloat { hi: -0.0, lo: -0.0 },
        ),
        // --- df_sub (MH energy difference H0 - H1 cancellation) ---
        DfProbeCase::df(
            "df_sub: (1, 2^-25) - (1, 0)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat::from_f32(1.0),
        ),
        DfProbeCase::df(
            "df_sub: (1e7, 1e-3) - (1e7, -2e-3)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
            DoubleFloat {
                hi: 1e7_f32,
                lo: -2e-3_f32,
            },
        ),
        DfProbeCase::df(
            "df_sub: (1, 2^-25) - (1, 2^-26)",
            DfProbeOp::Sub,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m26,
            },
        ),
        DfProbeCase::df(
            "df_sub: (1e6 + 0.123456789) - (1e6 - 0.987654321)",
            DfProbeOp::Sub,
            DoubleFloat::from_f64(1e6 + 0.123_456_789),
            DoubleFloat::from_f64(1e6 - 0.987_654_321),
        ),
        // --- df_mul (Dekker double-float products) ---
        DfProbeCase::df(
            "df_mul: (1 + 2^-12, 0) * (1 + 2^-13, 0)",
            DfProbeOp::Mul,
            DoubleFloat::from_f32(1.0 + pow2_m12),
            DoubleFloat::from_f32(1.0 + pow2_m13),
        ),
        DfProbeCase::df(
            "df_mul: 1.333333333333333 * 1.666666666666667",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(1.333_333_333_333_333),
            DoubleFloat::from_f64(1.666_666_666_666_667),
        ),
        DfProbeCase::df(
            "df_mul: pi * e",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(PI),
            DoubleFloat::from_f64(core::f64::consts::E),
        ),
        DfProbeCase::df(
            "df_mul: large * small (1e12 + 0.125) * (1e-12 + 1e-20)",
            DfProbeOp::Mul,
            DoubleFloat::from_f64(1e12 + 0.125),
            DoubleFloat::from_f64(1e-12 + 1e-20),
        ),
        DfProbeCase::df(
            "df_mul: (1, 2^-25) * (1, -2^-25)",
            DfProbeOp::Mul,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: -pow2_m25,
            },
        ),
        // --- df_lt (MH accept predicate when hi terms are equal) ---
        DfProbeCase::df(
            "df_lt: (1, 0) < (1, 2^-25) == true",
            DfProbeOp::Lt,
            DoubleFloat::from_f32(1.0),
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
        ),
        DfProbeCase::df(
            "df_lt: (1, 2^-25) < (1, 0) == false",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat::from_f32(1.0),
        ),
        DfProbeCase::df(
            "df_lt: (1, 2^-25) < (1, 2^-25) == false",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
            DoubleFloat {
                hi: 1.0,
                lo: pow2_m25,
            },
        ),
        DfProbeCase::df(
            "df_lt: (1e7, -1e-3) < (1e7, 1e-3) == true",
            DfProbeOp::Lt,
            DoubleFloat {
                hi: 1e7_f32,
                lo: -1e-3_f32,
            },
            DoubleFloat {
                hi: 1e7_f32,
                lo: 1e-3_f32,
            },
        ),
    ]
}

/// Compare GPU-returned [`DEKKER_DF_PROBE_WGSL`] outputs against the Rust CPU [`DoubleFloat`]
/// reference and build a fail-closed [`DfProbeReport`].
///
/// Tolerance policy:
/// - `hi` must match within `0` ULPs for every operation.
/// - `lo` must match within `0` ULPs for all error-free transforms (`df_quick_two_sum`,
///   `df_two_sum`, `df_two_prod`), `df_add`, `df_sub`, `df_lt`, and `df_mul` with zero `lo` inputs.
/// - For `df_mul` with non-zero input `lo` terms, allows `<= 1` ULP on `lo` (benign hardware FMA
///   contraction of `a.x * b.y + a.y * b.x`) while still forbidding dropped non-zero error terms
///   (`actual.lo == 0.0` when `expected.lo != 0.0`).
#[must_use]
pub fn evaluate_dekker_df_probe_outputs(
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
    cases: &[DfProbeCase],
    outputs: &[DoubleFloat],
) -> DfProbeReport {
    let adapter_name = adapter_name.into();
    let backend = backend.into();
    if cases.is_empty() || outputs.len() != cases.len() {
        return DfProbeReport::probe_execution_failed(
            adapter_name,
            backend,
            format!(
                "invalid probe output length: expected {} non-empty cases, got {}",
                cases.len(),
                outputs.len()
            ),
        );
    }

    let mut max_ulps_hi = 0_u32;
    let mut max_ulps_lo = 0_u32;
    let mut all_bit_exact = true;
    let mut failures = Vec::new();

    for (idx, (case, &actual)) in cases.iter().zip(outputs.iter()).enumerate() {
        let expected = case.eval_cpu_reference();
        if actual.hi.to_bits() != expected.hi.to_bits()
            || actual.lo.to_bits() != expected.lo.to_bits()
        {
            all_bit_exact = false;
        }
        let ulps_hi = f32_ulp_distance(actual.hi, expected.hi);
        let ulps_lo = f32_ulp_distance(actual.lo, expected.lo);
        if let Some(u) = ulps_hi {
            max_ulps_hi = max_ulps_hi.max(u);
        }
        if let Some(u) = ulps_lo {
            max_ulps_lo = max_ulps_lo.max(u);
        }

        let max_allowed_lo_ulps =
            u32::from(matches!(case.op, DfProbeOp::Mul) && (case.a.lo != 0.0 || case.b.lo != 0.0));

        let hi_ok = ulps_hi == Some(0);
        let lo_dropped = expected.lo != 0.0 && actual.lo == 0.0;
        let lo_ok = !lo_dropped && ulps_lo.is_some_and(|u| u <= max_allowed_lo_ulps);

        if !hi_ok || !lo_ok {
            let reason = if lo_dropped {
                format!(
                    "Dekker error term `lo` dropped to 0.0 (expected lo={:e}, bits={:#010x})",
                    expected.lo,
                    expected.lo.to_bits()
                )
            } else {
                format!(
                    "hi/lo mismatch: expected ({:e}, {:e}) [{:#010x}, {:#010x}], got ({:e}, {:e}) [{:#010x}, {:#010x}], ulps=({ulps_hi:?}, {ulps_lo:?})",
                    expected.hi,
                    expected.lo,
                    expected.hi.to_bits(),
                    expected.lo.to_bits(),
                    actual.hi,
                    actual.lo,
                    actual.hi.to_bits(),
                    actual.lo.to_bits(),
                )
            };
            failures.push(DfProbeCaseFailure {
                case_index: idx,
                label: case.label.clone(),
                op: case.op,
                expected_hi: expected.hi,
                expected_lo: expected.lo,
                actual_hi: actual.hi,
                actual_lo: actual.lo,
                ulps_hi,
                ulps_lo,
                reason,
            });
        }
    }

    DfProbeReport {
        adapter_name,
        backend,
        all_passed: failures.is_empty(),
        all_bit_exact,
        cases_tested: cases.len(),
        max_ulps_hi,
        max_ulps_lo,
        failures,
    }
}

/// Validate Dekker DF probe case count, workgroup count, and input/output buffer byte sizes
/// against [`crate::device::VulkanDeviceLimits`].
///
/// Returns `(in_bytes, out_bytes, workgroups)` where each [`DfProbeCase`] occupies 32 bytes
/// and each output `vec2<f32>` occupies 8 bytes.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] or [`GpuError::LaunchDimensionOverflow`] if
/// `n_cases == 0`, overflows `u32`/`u64`, or exceeds `max_buffer_size`,
/// `max_storage_buffer_binding_size`, or `max_compute_workgroups_per_dimension`.
pub fn validate_dekker_df_probe_limits(
    n_cases: usize,
    limits: crate::device::VulkanDeviceLimits,
) -> Result<(u64, u64, u32), GpuError> {
    if n_cases == 0 {
        return Err(GpuError::InvalidLaunchShape(
            "Dekker DF probe requires at least one test case".to_owned(),
        ));
    }
    let n_u32 = u32::try_from(n_cases).map_err(|_| GpuError::LaunchDimensionOverflow {
        detail: format!("probe case count {n_cases} exceeds u32::MAX"),
    })?;
    let workgroups = n_u32.div_ceil(64);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe workgroup count {workgroups} exceeds max_compute_workgroups_per_dimension ({})",
            limits.max_compute_workgroups_per_dimension
        )));
    }
    let in_bytes = u64::from(n_u32).checked_mul(32).ok_or_else(|| {
        GpuError::InvalidLaunchShape("probe input buffer byte size overflows u64".to_owned())
    })?;
    let out_bytes = u64::from(n_u32).checked_mul(8).ok_or_else(|| {
        GpuError::InvalidLaunchShape("probe output buffer byte size overflows u64".to_owned())
    })?;
    let max_binding = limits.max_storage_buffer_binding_size;
    if in_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe input buffer size {in_bytes} bytes ({n_u32} cases x 32B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if in_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe input buffer size {in_bytes} bytes ({n_u32} cases x 32B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }
    if out_bytes > limits.max_buffer_size {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe output buffer size {out_bytes} bytes ({n_u32} cases x 8B) exceeds max_buffer_size ({} bytes)",
            limits.max_buffer_size
        )));
    }
    if out_bytes > max_binding {
        return Err(GpuError::InvalidLaunchShape(format!(
            "probe output buffer size {out_bytes} bytes ({n_u32} cases x 8B) exceeds max_storage_buffer_binding_size ({max_binding} bytes)"
        )));
    }
    Ok((in_bytes, out_bytes, workgroups))
}

#[cfg(feature = "vulkan")]
fn pack_dekker_df_probe_cases(cases: &[DfProbeCase]) -> Vec<u32> {
    let mut packed = Vec::with_capacity(cases.len() * 8);
    for case in cases {
        packed.extend_from_slice(&[
            case.op as u32,
            0,
            0,
            0,
            case.a.hi.to_bits(),
            case.a.lo.to_bits(),
            case.b.hi.to_bits(),
            case.b.lo.to_bits(),
        ]);
    }
    packed
}

/// Run [`DEKKER_DF_PROBE_WGSL`] with custom runtime storage-buffer `cases` on an arbitrary
/// `wgpu::Device` + `wgpu::Queue` and evaluate the readback against the Rust CPU reference.
///
/// Wraps shader compilation, compute pipeline creation, bind-group layout/creation, buffer
/// allocation, command encoding, and queue submission in `wgpu` `Validation`, `OutOfMemory`,
/// and `Internal` error scopes so device errors are returned cleanly as [`GpuError`] rather
/// than panicking via `wgpu`'s default uncaptured error handler.
///
/// # Errors
/// Returns [`GpuError::InvalidLaunchShape`] or [`GpuError::LaunchDimensionOverflow`] if `cases`
/// is empty or exceeds device buffer, binding, or workgroup limits, or
/// [`GpuError::VulkanComputeError`] on shader/pipeline/encode/readback failure.
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision_cases_on_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
    cases: &[DfProbeCase],
) -> Result<DfProbeReport, GpuError> {
    let device_limits = crate::device::VulkanDeviceLimits::from(&device.limits());
    let (in_bytes, out_bytes, workgroups) =
        validate_dekker_df_probe_limits(cases.len(), device_limits)?;
    let packed_cases = pack_dekker_df_probe_cases(cases);

    let (pipeline, bind_group_layout) = crate::device::vulkan::try_compile_pipeline(
        device,
        "vnext-dekker-df-probe-shader",
        "vnext-dekker-df-probe-pipeline",
        DEKKER_DF_PROBE_WGSL,
        "dekker_df_probe",
    )?;

    let (cases_buf, out_buf, staging_buf, bind_group) =
        crate::device::vulkan::with_wgpu_error_scopes(
            device,
            "vnext-dekker-df-probe-setup",
            || {
                let cases_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-cases"),
                    size: in_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-out"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vnext-dekker-df-probe-staging"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vnext-dekker-df-probe-bg"),
                    layout: &bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: cases_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });
                (cases_buf, out_buf, staging_buf, bind_group)
            },
        )?;

    crate::device::vulkan::with_wgpu_error_scopes(
        device,
        "vnext-dekker-df-probe-dispatch",
        || {
            queue.write_buffer(
                &cases_buf,
                0,
                crate::device::vulkan::u32_slice_as_ne_bytes(&packed_cases),
            );
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vnext-dekker-df-probe-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("vnext-dekker-df-probe-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_bytes);
            queue.submit(Some(encoder.finish()));
        },
    )?;

    let gpu_outputs =
        crate::device::vulkan::readback_staging_buffer(device, &staging_buf, out_bytes, |raw| {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| DoubleFloat {
                    hi: f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    lo: f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                })
                .collect::<Vec<_>>()
        })?;

    Ok(evaluate_dekker_df_probe_outputs(
        adapter_name,
        backend,
        cases,
        &gpu_outputs,
    ))
}

/// Probe the production WGSL Dekker `df_*` definitions on an arbitrary `wgpu::Device` + `wgpu::Queue`
/// using [`default_dekker_df_probe_cases`] via runtime storage buffers.
///
/// # Errors
/// Propagates device limit or readback errors from
/// [`probe_wgsl_dekker_df_precision_cases_on_device`].
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision_on_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter_name: impl Into<String>,
    backend: impl Into<String>,
) -> Result<DfProbeReport, GpuError> {
    let cases = default_dekker_df_probe_cases();
    probe_wgsl_dekker_df_precision_cases_on_device(device, queue, adapter_name, backend, &cases)
}

/// Probe the production WGSL Dekker `df_*` definitions on a [`crate::device::vulkan::VulkanComputeContext`].
///
/// # Errors
/// Propagates device limit or readback errors from
/// [`probe_wgsl_dekker_df_precision_on_device`].
#[cfg(feature = "vulkan")]
pub fn probe_wgsl_dekker_df_precision(
    ctx: &crate::device::vulkan::VulkanComputeContext,
) -> Result<DfProbeReport, GpuError> {
    let info = ctx.adapter_info();
    let backend = format!("Vulkan ({}, {})", info.device_type, info.driver);
    probe_wgsl_dekker_df_precision_on_device(ctx.device(), ctx.queue(), &info.name, backend)
}

/// Enumerate every available Vulkan adapter on the host and run the live WGSL Dekker `df_*`
/// storage-buffer precision probe on each one.
///
/// Returns an empty `Vec` when no Vulkan adapters are present on the host.
///
/// # Errors
/// Returns [`GpuError::VulkanUnavailable`] if Vulkan loader initialization panics, or
/// [`GpuError::VulkanComputeError`] if a probed adapter fails device initialization/readback.
#[cfg(feature = "vulkan")]
pub fn probe_all_vulkan_adapters_dekker_df_precision() -> Result<Vec<DfProbeReport>, GpuError> {
    let adapters = crate::device::vulkan::enumerate_vulkan_adapters()?;
    let mut reports = Vec::with_capacity(adapters.len());
    for info in adapters {
        let ctx = crate::device::vulkan::get_or_init_vulkan_context(info.adapter_index)?;
        reports.push(probe_wgsl_dekker_df_precision(&ctx)?);
    }
    Ok(reports)
}
