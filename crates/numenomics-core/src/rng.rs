//! Portable counter-based **`Philox-4x32-10`** PRNG (Salmon et al., SC'11).
//!
//! Produces bit-identical 32-bit words and 53-bit uniform `f64` values across
//! CPU, WASM (`wasm32-unknown-unknown`), GPU, worker counts, and batch sizes.
//!
//! Logical address mapping:
//! `(root_seed: u64, phase_domain: PhaseDomain, chain_id: u32, step_idx: u64, subdraw_lane: u32)`
//! -> `key: [u32; 2]` (derived via keyed Philox mix of `root_seed` and `phase_domain`),
//! -> `counter: [u32; 4]` = `[subdraw_lane, step_idx as u32, (step_idx >> 32) as u32, chain_id]`.

use serde::{Deserialize, Serialize};

pub use numenomics_kernels::philox::{PHILOX_M4X32_0, PHILOX_M4X32_1};
/// Weyl bump constant `W0` for Philox-4x32 (golden ratio).
pub const PHILOX_W32_0: u32 = 0x9E37_79B9;
/// Weyl bump constant `W1` for Philox-4x32 (silver ratio / sqrt(3)-1).
pub const PHILOX_W32_1: u32 = 0xBB67_AE85;

/// Canonical RNG specification identifier recorded in [`crate::result::RunProvenance`].
pub const RNG_SPEC_ID: &str = "Philox-4x32-10";

/// Isolated logical phase domains ensuring pilot adaptation, production sampling,
/// resampling, coupled pairs, and Stan model/GQ streams never collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum PhaseDomain {
    /// Warmup, mass-matrix / step-size tuning, pilot control fitting.
    Pilot = 1,
    /// Production sampling / independent execution randomness.
    Production = 2,
    /// SMC/WFR/MIS resampling and antithetic pairing.
    Resampling = 3,
    /// Paper 10 shared reflection-maximal MALA & synchronous HMC coupling.
    CoupledPair = 4,
    /// `BridgeStan` `transformed data` model construction seed (strictly separate from GQ).
    StanModelConstruction = 5,
    /// `BridgeStan` per-draw `generated quantities` `bs_rng*` seed.
    StanGeneratedQuantities = 6,
    /// Conditional reconstruction of analytically eliminated variables, per retained draw
    /// (strictly separate from the `Production` stream that proposed the draw).
    Reconstruction = 7,
}

impl PhaseDomain {
    /// Return the stable numeric domain tag.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Stateless **Philox-4x32-10** counter-based bijection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Philox4x32;

impl Philox4x32 {
    /// Execute a single Philox-4x32 round.
    #[inline]
    #[must_use]
    pub const fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        numenomics_kernels::philox::round(ctr, key)
    }

    /// Advance the 64-bit key by the two Weyl constants.
    #[inline]
    #[must_use]
    pub const fn bump_key(key: [u32; 2]) -> [u32; 2] {
        [
            key[0].wrapping_add(PHILOX_W32_0),
            key[1].wrapping_add(PHILOX_W32_1),
        ]
    }

    /// Evaluate all 10 rounds of Philox-4x32-10 on `(ctr, key)`.
    #[inline]
    #[must_use]
    pub const fn block(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
        let mut r = 0;
        while r < 10 {
            ctr = Self::round(ctr, key);
            if r < 9 {
                key = Self::bump_key(key);
            }
            r += 1;
        }
        ctr
    }

    /// Evaluate 8 consecutive Philox-4x32-10 blocks at counters
    /// `[base_ctr[0].wrapping_add(j), base_ctr[1], base_ctr[2], base_ctr[3]]` for `j in 0..8`.
    ///
    /// Uses AVX2 2×4 parallel integer arithmetic on `x86_64` when available; guaranteed 100%
    /// bit-identical to 8 scalar calls to [`Self::block`] across all counter-wrap boundaries.
    #[inline]
    #[must_use]
    pub fn block_x8(base_ctr: [u32; 4], key: [u32; 2]) -> [[u32; 4]; 8] {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check confirmed AVX2 support.
            return unsafe { philox_block_x8_avx2(base_ctr, key) };
        }
        core::array::from_fn(|j| {
            #[allow(clippy::cast_possible_truncation)]
            let lane = base_ctr[0].wrapping_add(j as u32);
            Self::block([lane, base_ctr[1], base_ctr[2], base_ctr[3]], key)
        })
    }

    /// Derive a 64-bit substream key from `(root_seed, phase)` via a keyed Philox mix.
    ///
    /// Note: this hashes `(root_seed, phase)` to a 64-bit key (practical separation across
    /// top-level phases). For a **literal, provably collision-free** separation within a single
    /// phase (e.g., momentum refresh vs. Metropolis–Hastings acceptance), fix one `phase_key` and
    /// reserve disjoint `subdraw_lane` counter ranges via [`Substream::from_phase_key_at_lane`],
    /// relying directly on `Philox-4x32-10` being a 128-bit bijection for any fixed key.
    #[inline]
    #[must_use]
    pub const fn derive_phase_key(root_seed: u64, phase: PhaseDomain) -> [u32; 2] {
        #[allow(clippy::cast_possible_truncation)]
        let base_key = [root_seed as u32, (root_seed >> 32) as u32];
        let mixed = Self::block([phase.as_u32(), 0x517C_C1B7, 0x2722_0A95, 0], base_key);
        [mixed[0], mixed[1]]
    }
}

/// Deterministic counter-based substream anchored at `(root_seed, phase, chain_id, step_idx)`.
///
/// Advances strictly via `subdraw_lane`, producing bit-identical uniform words
/// regardless of thread count or batching strategy.
#[derive(Clone, Debug, PartialEq)]
pub struct Substream {
    key: [u32; 2],
    chain_id: u32,
    step_idx: u64,
    subdraw_lane: u32,
    buffer: [u32; 4],
    buf_idx: usize,
    spare_normal: Option<f64>,
}

impl Substream {
    /// Construct a new substream at `(root_seed, phase, chain_id, step_idx)` with `subdraw_lane = 0`.
    #[must_use]
    pub const fn new(root_seed: u64, phase: PhaseDomain, chain_id: u32, step_idx: u64) -> Self {
        Self::from_phase_key(
            Philox4x32::derive_phase_key(root_seed, phase),
            chain_id,
            step_idx,
        )
    }

    /// Construct a new substream from a pre-derived phase key (hoisting `derive_phase_key`
    /// out of tight particle/step loops). Bit-identical to [`Self::new`].
    #[inline]
    #[must_use]
    pub const fn from_phase_key(key: [u32; 2], chain_id: u32, step_idx: u64) -> Self {
        Self::from_phase_key_at_lane(key, chain_id, step_idx, 0)
    }

    /// Construct a new substream from a pre-derived phase key starting at an explicit
    /// `subdraw_lane`.
    ///
    /// Because `Philox-4x32-10` is a 128-bit bijection on `[subdraw_lane, step_lo, step_hi, chain_id]`
    /// for any fixed `key`, reserving disjoint `subdraw_lane` ranges under the same `key`
    /// (for example, `0..d.div_ceil(2)` for momentum draws and `u32::MAX` for Metropolis–Hastings
    /// acceptance) gives a literal, zero-truncation collision-free guarantee.
    #[inline]
    #[must_use]
    pub const fn from_phase_key_at_lane(
        key: [u32; 2],
        chain_id: u32,
        step_idx: u64,
        subdraw_lane: u32,
    ) -> Self {
        Self {
            key,
            chain_id,
            step_idx,
            subdraw_lane,
            buffer: [0; 4],
            buf_idx: 4,
            spare_normal: None,
        }
    }

    /// Refill the 4-word output buffer from the current `subdraw_lane` and increment the lane.
    #[inline]
    fn refill(&mut self) {
        #[allow(clippy::cast_possible_truncation)]
        let step_lo = self.step_idx as u32;
        let step_hi = (self.step_idx >> 32) as u32;
        let ctr = [self.subdraw_lane, step_lo, step_hi, self.chain_id];
        self.buffer = Philox4x32::block(ctr, self.key);
        self.subdraw_lane = self.subdraw_lane.wrapping_add(1);
        self.buf_idx = 0;
    }

    /// Draw the next deterministic `u32` word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.buf_idx >= 4 {
            self.refill();
        }
        let w = self.buffer[self.buf_idx];
        self.buf_idx += 1;
        w
    }

    /// Draw the next deterministic `u64` word from two `u32` words (little-endian pair).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        lo | (hi << 32)
    }

    /// Draw a 53-bit uniform `f64` in the half-open interval `[0.0, 1.0)`.
    ///
    /// Exact formula: `(((w0 as u64) << 21) | ((w1 as u64) >> 11)) as f64 * 2^-53`.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn uniform_f64_half_open(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        let w0 = u64::from(self.next_u32());
        let w1 = u64::from(self.next_u32());
        let bits53 = (w0 << 21) | (w1 >> 11);
        (bits53 as f64) * SCALE
    }

    /// Draw a uniform `f64` strictly in the open interval `(0.0, 1.0)`.
    ///
    /// Uses 52 bits centered at half-ULP: `(((bits52 as f64) + 0.5) * 2^-52)`.
    /// Every value in `[0, 2^52 - 1]` plus `0.5` is **exact** in IEEE-754 `f64`, so the result
    /// lies strictly in `[2^-53, 1.0 - 2^-53]` and can NEVER round to `0.0` or `1.0`.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn uniform_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 52) as f64);
        let w0 = u64::from(self.next_u32());
        let w1 = u64::from(self.next_u32());
        let bits52 = (w0 << 20) | (w1 >> 12);
        ((bits52 as f64) + 0.5) * SCALE
    }

    /// Draw a standard normal `N(0, 1)` variate using the Box–Muller transform.
    ///
    /// Caches the paired normal variate for the subsequent call.
    #[inline]
    pub fn normal_f64(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.uniform_f64();
        let u2 = self.uniform_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        let (s, c) = theta.sin_cos();
        self.spare_normal = Some(r * s);
        r * c
    }

    /// Fill `out` with independent standard normal `N(0, 1)` draws.
    ///
    /// On `x86_64` CPUs with AVX2 + FMA, runs a 2×4 interleaved `Philox-4x32-10` + Box–Muller
    /// vectorized pipeline when the 4-word buffer is aligned (`buf_idx == 4`), advancing the
    /// counter state identically to sequential [`Self::normal_f64`] calls and matching them to
    /// `< 3e-15`.
    pub fn fill_normal_f64(&mut self, out: &mut [f64]) {
        if out.is_empty() {
            return;
        }
        let mut idx = 0_usize;
        if let Some(z) = self.spare_normal.take() {
            out[0] = z;
            idx = 1;
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if self.buf_idx == 4
            && out.len() - idx >= 8
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check confirmed AVX2 + FMA; `self.buf_idx == 4` and
            // `self.spare_normal` is `None`.
            unsafe {
                self.fill_normal_f64_avx2(&mut out[idx..]);
            }
            return;
        }
        for x in &mut out[idx..] {
            *x = self.normal_f64();
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[target_feature(enable = "avx2,fma")]
    #[allow(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        clippy::similar_names,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    unsafe fn fill_normal_f64_avx2(&mut self, out: &mut [f64]) {
        use core::arch::x86_64::{
            __m256d, __m256i, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_add_epi64,
            _mm256_add_pd, _mm256_and_si256, _mm256_blendv_pd, _mm256_castpd_si256,
            _mm256_castsi256_pd, _mm256_cvtepi32_epi64, _mm256_cvtpd_epi32, _mm256_div_pd,
            _mm256_extract_epi64, _mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_mul_epu32,
            _mm256_mul_pd, _mm256_or_si256, _mm256_permute2f128_pd, _mm256_round_pd,
            _mm256_set_epi64x, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_slli_epi64,
            _mm256_sqrt_pd, _mm256_srli_epi64, _mm256_storeu_pd, _mm256_sub_epi64, _mm256_sub_pd,
            _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm256_xor_pd, _mm256_xor_si256,
        };

        let n = out.len();
        let out_ptr = out.as_mut_ptr();
        let step_lo = self.step_idx as u32;
        let step_hi = (self.step_idx >> 32) as u32;
        let chain_id = self.chain_id;

        // Precompute the 10 Philox round keys.
        let mut rk0 = [_mm256_set1_epi64x(0); 10];
        let mut rk1 = [_mm256_set1_epi64x(0); 10];
        let mut k0 = self.key[0];
        let mut k1 = self.key[1];
        for r in 0..10 {
            rk0[r] = _mm256_set1_epi64x(i64::from(k0));
            rk1[r] = _mm256_set1_epi64x(i64::from(k1));
            k0 = k0.wrapping_add(PHILOX_W32_0);
            k1 = k1.wrapping_add(PHILOX_W32_1);
        }

        // Philox constants.
        let vm0 = _mm256_set1_epi64x(i64::from(PHILOX_M4X32_0));
        let vm1 = _mm256_set1_epi64x(i64::from(PHILOX_M4X32_1));
        let v_step_lo = _mm256_set1_epi64x(i64::from(step_lo));
        let v_step_hi = _mm256_set1_epi64x(i64::from(step_hi));
        let v_chain_id = _mm256_set1_epi64x(i64::from(chain_id));
        let mask32 = _mm256_set1_epi64x(0xFFFF_FFFF);

        // 52-bit uniform conversion constants:
        // (1.0 + k * 2^-52) - (1.0 - 2^-53) == (k + 0.5) * 2^-52 (exact by Sterbenz's Lemma).
        let exp_1_0 = _mm256_set1_epi64x(0x3FF0_0000_0000_0000_u64.cast_signed());
        let one_minus_half_ulp = _mm256_set1_pd(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF));

        // ln(u1) constants (FreeBSD msun, normal-positive domain [2^-53, 1 - 2^-53]).
        let sqrt_half_bits = _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd_u64.cast_signed());
        let bias_1024 = _mm256_set1_epi64x((1024_u64 << 52).cast_signed());
        let exp_magic_i = _mm256_set1_epi64x(0x4330_0000_0000_0000_u64.cast_signed());
        let exp_magic_f = _mm256_set1_pd(4_503_599_627_370_496.0 + 1024.0);
        let exp_mask = _mm256_set1_epi64x((0xfff_u64 << 52).cast_signed());
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let four = _mm256_set1_pd(4.0);
        let half = _mm256_set1_pd(0.5);
        let neg_two = _mm256_set1_pd(-2.0);
        let ln2_hi = _mm256_set1_pd(6.931_471_803_691_238e-1);
        let ln2_lo = _mm256_set1_pd(1.908_214_929_270_587_7e-10);
        let l6 = _mm256_set1_pd(1.479_819_860_511_658_6e-1);
        let l5 = _mm256_set1_pd(1.531_383_769_920_937_3e-1);
        let l4 = _mm256_set1_pd(1.818_357_216_161_805e-1);
        let l3 = _mm256_set1_pd(2.222_219_843_214_978_4e-1);
        let l2 = _mm256_set1_pd(2.857_142_874_366_239e-1);
        let l1 = _mm256_set1_pd(3.999_999_999_940_942e-1);
        let l0 = _mm256_set1_pd(6.666_666_666_666_735e-1);

        // Quadrant-reduced sin/cos(2*pi*u2) constants on [-pi/4, pi/4] (FreeBSD msun).
        // TAU == 4 * FRAC_PI_2 exactly in IEEE-754, and true pi/2 == FRAC_PI_2 + PI_2_LO.
        let pi2_hi = _mm256_set1_pd(core::f64::consts::FRAC_PI_2);
        let pi2_lo = _mm256_set1_pd(6.123_233_995_736_766e-17);
        let s6 = _mm256_set1_pd(1.589_690_995_211_55e-10);
        let s5 = _mm256_set1_pd(-2.505_076_025_340_686_3e-8);
        let s4 = _mm256_set1_pd(2.755_731_370_707_006_8e-6);
        let s3 = _mm256_set1_pd(-1.984_126_982_985_795e-4);
        let s2 = _mm256_set1_pd(8.333_333_333_322_49e-3);
        let s1 = _mm256_set1_pd(-1.666_666_666_666_663_2e-1);
        let c6 = _mm256_set1_pd(-1.135_964_755_778_819_5e-11);
        let c5 = _mm256_set1_pd(2.087_572_321_298_175e-9);
        let c4 = _mm256_set1_pd(-2.755_731_435_139_066_3e-7);
        let c3 = _mm256_set1_pd(2.480_158_728_947_673e-5);
        let c2 = _mm256_set1_pd(-1.388_888_888_887_411e-3);
        let c1 = _mm256_set1_pd(4.166_666_666_666_66e-2);
        let one_i64 = _mm256_set1_epi64x(1);
        let two_i64 = _mm256_set1_epi64x(2);

        let mut last_w0 = _mm256_set1_epi64x(0);
        let mut last_w1 = _mm256_set1_epi64x(0);
        let mut last_w2 = _mm256_set1_epi64x(0);
        let mut last_w3 = _mm256_set1_epi64x(0);

        let mut pos = 0_usize;
        let mut lane = self.subdraw_lane;

        while pos + 16 <= n {
            // 1. Interleaved 2×4 Philox-4x32-10 (8 blocks -> 32 words -> 8 normal pairs).
            let mut a0 = _mm256_set_epi64x(
                i64::from(lane.wrapping_add(3)),
                i64::from(lane.wrapping_add(2)),
                i64::from(lane.wrapping_add(1)),
                i64::from(lane),
            );
            let mut a1 = v_step_lo;
            let mut a2 = v_step_hi;
            let mut a3 = v_chain_id;

            let mut b0 = _mm256_set_epi64x(
                i64::from(lane.wrapping_add(7)),
                i64::from(lane.wrapping_add(6)),
                i64::from(lane.wrapping_add(5)),
                i64::from(lane.wrapping_add(4)),
            );
            let mut b1 = v_step_lo;
            let mut b2 = v_step_hi;
            let mut b3 = v_chain_id;

            for r in 0..10 {
                let vk0 = rk0[r];
                let vk1 = rk1[r];
                let pa0 = _mm256_mul_epu32(a0, vm0);
                let pb0 = _mm256_mul_epu32(b0, vm0);
                let pa1 = _mm256_mul_epu32(a2, vm1);
                let pb1 = _mm256_mul_epu32(b2, vm1);
                let ha0 = _mm256_srli_epi64::<32>(pa0);
                let hb0 = _mm256_srli_epi64::<32>(pb0);
                let ha1 = _mm256_srli_epi64::<32>(pa1);
                let hb1 = _mm256_srli_epi64::<32>(pb1);
                a0 = _mm256_xor_si256(_mm256_xor_si256(ha1, a1), vk0);
                b0 = _mm256_xor_si256(_mm256_xor_si256(hb1, b1), vk0);
                a1 = pa1;
                b1 = pb1;
                a2 = _mm256_xor_si256(_mm256_xor_si256(ha0, a3), vk1);
                b2 = _mm256_xor_si256(_mm256_xor_si256(hb0, b3), vk1);
                a3 = pa0;
                b3 = pb0;
            }
            lane = lane.wrapping_add(8);

            // Mask to exact 32-bit words and convert to 52-bit uniforms strictly in [2^-53, 1-2^-53].
            let wa0 = _mm256_and_si256(a0, mask32);
            let wa1 = _mm256_and_si256(a1, mask32);
            let wa2 = _mm256_and_si256(a2, mask32);
            let wa3 = _mm256_and_si256(a3, mask32);
            let wb0 = _mm256_and_si256(b0, mask32);
            let wb1 = _mm256_and_si256(b1, mask32);
            let wb2 = _mm256_and_si256(b2, mask32);
            let wb3 = _mm256_and_si256(b3, mask32);
            last_w0 = wb0;
            last_w1 = wb1;
            last_w2 = wb2;
            last_w3 = wb3;

            let u1a = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wa0), _mm256_srli_epi64::<12>(wa1)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );
            let u2a = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wa2), _mm256_srli_epi64::<12>(wa3)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );
            let u1b = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wb0), _mm256_srli_epi64::<12>(wb1)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );
            let u2b = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wb2), _mm256_srli_epi64::<12>(wb3)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );

            // 2. Interleaved 2×4 Box–Muller radius: r = sqrt(-2 * ln(u1)).
            let xiu1a = _mm256_castpd_si256(u1a);
            let xiu1b = _mm256_castpd_si256(u1b);
            let offa = _mm256_sub_epi64(xiu1a, sqrt_half_bits);
            let offb = _mm256_sub_epi64(xiu1b, sqrt_half_bits);
            let bi_a = _mm256_srli_epi64::<52>(_mm256_add_epi64(offa, bias_1024));
            let bi_b = _mm256_srli_epi64::<52>(_mm256_add_epi64(offb, bias_1024));
            let ka = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(bi_a, exp_magic_i)),
                exp_magic_f,
            );
            let kb = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(bi_b, exp_magic_i)),
                exp_magic_f,
            );
            let ma = _mm256_castsi256_pd(_mm256_sub_epi64(xiu1a, _mm256_and_si256(offa, exp_mask)));
            let mb = _mm256_castsi256_pd(_mm256_sub_epi64(xiu1b, _mm256_and_si256(offb, exp_mask)));
            let fa = _mm256_sub_pd(ma, one);
            let fb = _mm256_sub_pd(mb, one);
            let sa = _mm256_div_pd(fa, _mm256_add_pd(two, fa));
            let sb = _mm256_div_pd(fb, _mm256_add_pd(two, fb));
            let za = _mm256_mul_pd(sa, sa);
            let zb = _mm256_mul_pd(sb, sb);

            let mut pa = _mm256_fmadd_pd(za, l6, l5);
            let mut pb = _mm256_fmadd_pd(zb, l6, l5);
            pa = _mm256_fmadd_pd(za, pa, l4);
            pb = _mm256_fmadd_pd(zb, pb, l4);
            pa = _mm256_fmadd_pd(za, pa, l3);
            pb = _mm256_fmadd_pd(zb, pb, l3);
            pa = _mm256_fmadd_pd(za, pa, l2);
            pb = _mm256_fmadd_pd(zb, pb, l2);
            pa = _mm256_fmadd_pd(za, pa, l1);
            pb = _mm256_fmadd_pd(zb, pb, l1);
            pa = _mm256_fmadd_pd(za, pa, l0);
            pb = _mm256_fmadd_pd(zb, pb, l0);

            let hsqa = _mm256_mul_pd(half, _mm256_mul_pd(fa, fa));
            let hsqb = _mm256_mul_pd(half, _mm256_mul_pd(fb, fb));
            let rem_a =
                _mm256_fmadd_pd(sa, _mm256_fmadd_pd(za, pa, hsqa), _mm256_mul_pd(ka, ln2_lo));
            let rem_b =
                _mm256_fmadd_pd(sb, _mm256_fmadd_pd(zb, pb, hsqb), _mm256_mul_pd(kb, ln2_lo));
            let lna = _mm256_sub_pd(
                _mm256_mul_pd(ka, ln2_hi),
                _mm256_sub_pd(_mm256_sub_pd(hsqa, rem_a), fa),
            );
            let lnb = _mm256_sub_pd(
                _mm256_mul_pd(kb, ln2_hi),
                _mm256_sub_pd(_mm256_sub_pd(hsqb, rem_b), fb),
            );
            let rad_a = _mm256_sqrt_pd(_mm256_mul_pd(neg_two, lna));
            let rad_b = _mm256_sqrt_pd(_mm256_mul_pd(neg_two, lnb));

            // 3. Interleaved 2×4 quadrant-reduced sin_cos(2*pi*u2).
            let ta = _mm256_mul_pd(four, u2a);
            let tb = _mm256_mul_pd(four, u2b);
            let qa_f = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ta);
            let qb_f = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(tb);
            let fraca = _mm256_sub_pd(ta, qa_f);
            let fracb = _mm256_sub_pd(tb, qb_f);
            let ra = _mm256_fnmadd_pd(qa_f, pi2_lo, _mm256_mul_pd(fraca, pi2_hi));
            let rb = _mm256_fnmadd_pd(qb_f, pi2_lo, _mm256_mul_pd(fracb, pi2_hi));
            let ra2 = _mm256_mul_pd(ra, ra);
            let rb2 = _mm256_mul_pd(rb, rb);

            let mut psa = _mm256_fmadd_pd(ra2, s6, s5);
            let mut psb = _mm256_fmadd_pd(rb2, s6, s5);
            let mut pca = _mm256_fmadd_pd(ra2, c6, c5);
            let mut pcb = _mm256_fmadd_pd(rb2, c6, c5);
            psa = _mm256_fmadd_pd(ra2, psa, s4);
            psb = _mm256_fmadd_pd(rb2, psb, s4);
            pca = _mm256_fmadd_pd(ra2, pca, c4);
            pcb = _mm256_fmadd_pd(rb2, pcb, c4);
            psa = _mm256_fmadd_pd(ra2, psa, s3);
            psb = _mm256_fmadd_pd(rb2, psb, s3);
            pca = _mm256_fmadd_pd(ra2, pca, c3);
            pcb = _mm256_fmadd_pd(rb2, pcb, c3);
            psa = _mm256_fmadd_pd(ra2, psa, s2);
            psb = _mm256_fmadd_pd(rb2, psb, s2);
            pca = _mm256_fmadd_pd(ra2, pca, c2);
            pcb = _mm256_fmadd_pd(rb2, pcb, c2);
            psa = _mm256_fmadd_pd(ra2, psa, s1);
            psb = _mm256_fmadd_pd(rb2, psb, s1);
            pca = _mm256_fmadd_pd(ra2, pca, c1);
            pcb = _mm256_fmadd_pd(rb2, pcb, c1);

            let sin_ra = _mm256_fmadd_pd(_mm256_mul_pd(ra, ra2), psa, ra);
            let sin_rb = _mm256_fmadd_pd(_mm256_mul_pd(rb, rb2), psb, rb);
            let cos_ra = _mm256_fmadd_pd(
                _mm256_mul_pd(ra2, ra2),
                pca,
                _mm256_fnmadd_pd(half, ra2, one),
            );
            let cos_rb = _mm256_fmadd_pd(
                _mm256_mul_pd(rb2, rb2),
                pcb,
                _mm256_fnmadd_pd(half, rb2, one),
            );

            let qa_i = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(qa_f));
            let qb_i = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(qb_f));
            let swapa = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(qa_i));
            let swapb = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(qb_i));
            let sin_sgna =
                _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(qa_i, two_i64)));
            let sin_sgnb =
                _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(qb_i, two_i64)));
            let cos_sgna = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(
                _mm256_add_epi64(qa_i, one_i64),
                two_i64,
            )));
            let cos_sgnb = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(
                _mm256_add_epi64(qb_i, one_i64),
                two_i64,
            )));

            let sin_a = _mm256_xor_pd(_mm256_blendv_pd(sin_ra, cos_ra, swapa), sin_sgna);
            let cos_a = _mm256_xor_pd(_mm256_blendv_pd(cos_ra, sin_ra, swapa), cos_sgna);
            let sin_b = _mm256_xor_pd(_mm256_blendv_pd(sin_rb, cos_rb, swapb), sin_sgnb);
            let cos_b = _mm256_xor_pd(_mm256_blendv_pd(cos_rb, sin_rb, swapb), cos_sgnb);

            // 4. Scale by radius and interleave (r*cos, r*sin) pairs into `out[pos..pos+16]`.
            let z0a = _mm256_mul_pd(rad_a, cos_a);
            let z1a = _mm256_mul_pd(rad_a, sin_a);
            let z0b = _mm256_mul_pd(rad_b, cos_b);
            let z1b = _mm256_mul_pd(rad_b, sin_b);

            let loa: __m256d = _mm256_unpacklo_pd(z0a, z1a);
            let hia: __m256d = _mm256_unpackhi_pd(z0a, z1a);
            let lob: __m256d = _mm256_unpacklo_pd(z0b, z1b);
            let hib: __m256d = _mm256_unpackhi_pd(z0b, z1b);

            // SAFETY: `pos + 16 <= n`, so all four 4-element stores are in bounds.
            unsafe {
                _mm256_storeu_pd(out_ptr.add(pos), _mm256_permute2f128_pd::<0x20>(loa, hia));
                _mm256_storeu_pd(
                    out_ptr.add(pos + 4),
                    _mm256_permute2f128_pd::<0x31>(loa, hia),
                );
                _mm256_storeu_pd(
                    out_ptr.add(pos + 8),
                    _mm256_permute2f128_pd::<0x20>(lob, hib),
                );
                _mm256_storeu_pd(
                    out_ptr.add(pos + 12),
                    _mm256_permute2f128_pd::<0x31>(lob, hib),
                );
            }
            pos += 16;
        }

        // Optional 4-block (8-normal) AVX2 tail when `8 <= n - pos < 16`.
        if pos + 8 <= n {
            let mut a0: __m256i = _mm256_set_epi64x(
                i64::from(lane.wrapping_add(3)),
                i64::from(lane.wrapping_add(2)),
                i64::from(lane.wrapping_add(1)),
                i64::from(lane),
            );
            let mut a1 = v_step_lo;
            let mut a2 = v_step_hi;
            let mut a3 = v_chain_id;
            for r in 0..10 {
                let pa0 = _mm256_mul_epu32(a0, vm0);
                let pa1 = _mm256_mul_epu32(a2, vm1);
                let ha0 = _mm256_srli_epi64::<32>(pa0);
                let ha1 = _mm256_srli_epi64::<32>(pa1);
                a0 = _mm256_xor_si256(_mm256_xor_si256(ha1, a1), rk0[r]);
                a1 = pa1;
                a2 = _mm256_xor_si256(_mm256_xor_si256(ha0, a3), rk1[r]);
                a3 = pa0;
            }
            lane = lane.wrapping_add(4);

            let wa0 = _mm256_and_si256(a0, mask32);
            let wa1 = _mm256_and_si256(a1, mask32);
            let wa2 = _mm256_and_si256(a2, mask32);
            let wa3 = _mm256_and_si256(a3, mask32);
            last_w0 = wa0;
            last_w1 = wa1;
            last_w2 = wa2;
            last_w3 = wa3;

            let u1a = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wa0), _mm256_srli_epi64::<12>(wa1)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );
            let u2a = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi64::<20>(wa2), _mm256_srli_epi64::<12>(wa3)),
                    exp_1_0,
                )),
                one_minus_half_ulp,
            );

            let xiu1a = _mm256_castpd_si256(u1a);
            let offa = _mm256_sub_epi64(xiu1a, sqrt_half_bits);
            let bi_a = _mm256_srli_epi64::<52>(_mm256_add_epi64(offa, bias_1024));
            let ka = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(bi_a, exp_magic_i)),
                exp_magic_f,
            );
            let ma = _mm256_castsi256_pd(_mm256_sub_epi64(xiu1a, _mm256_and_si256(offa, exp_mask)));
            let fa = _mm256_sub_pd(ma, one);
            let sa = _mm256_div_pd(fa, _mm256_add_pd(two, fa));
            let za = _mm256_mul_pd(sa, sa);

            let mut pa = _mm256_fmadd_pd(za, l6, l5);
            pa = _mm256_fmadd_pd(za, pa, l4);
            pa = _mm256_fmadd_pd(za, pa, l3);
            pa = _mm256_fmadd_pd(za, pa, l2);
            pa = _mm256_fmadd_pd(za, pa, l1);
            pa = _mm256_fmadd_pd(za, pa, l0);

            let hsqa = _mm256_mul_pd(half, _mm256_mul_pd(fa, fa));
            let rem_a =
                _mm256_fmadd_pd(sa, _mm256_fmadd_pd(za, pa, hsqa), _mm256_mul_pd(ka, ln2_lo));
            let lna = _mm256_sub_pd(
                _mm256_mul_pd(ka, ln2_hi),
                _mm256_sub_pd(_mm256_sub_pd(hsqa, rem_a), fa),
            );
            let rad_a = _mm256_sqrt_pd(_mm256_mul_pd(neg_two, lna));

            let ta = _mm256_mul_pd(four, u2a);
            let qa_f = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ta);
            let fraca = _mm256_sub_pd(ta, qa_f);
            let ra = _mm256_fnmadd_pd(qa_f, pi2_lo, _mm256_mul_pd(fraca, pi2_hi));
            let ra2 = _mm256_mul_pd(ra, ra);

            let mut psa = _mm256_fmadd_pd(ra2, s6, s5);
            let mut pca = _mm256_fmadd_pd(ra2, c6, c5);
            psa = _mm256_fmadd_pd(ra2, psa, s4);
            pca = _mm256_fmadd_pd(ra2, pca, c4);
            psa = _mm256_fmadd_pd(ra2, psa, s3);
            pca = _mm256_fmadd_pd(ra2, pca, c3);
            psa = _mm256_fmadd_pd(ra2, psa, s2);
            pca = _mm256_fmadd_pd(ra2, pca, c2);
            psa = _mm256_fmadd_pd(ra2, psa, s1);
            pca = _mm256_fmadd_pd(ra2, pca, c1);

            let sin_ra = _mm256_fmadd_pd(_mm256_mul_pd(ra, ra2), psa, ra);
            let cos_ra = _mm256_fmadd_pd(
                _mm256_mul_pd(ra2, ra2),
                pca,
                _mm256_fnmadd_pd(half, ra2, one),
            );

            let qa_i = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(qa_f));
            let swapa = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(qa_i));
            let sin_sgna =
                _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(qa_i, two_i64)));
            let cos_sgna = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(
                _mm256_add_epi64(qa_i, one_i64),
                two_i64,
            )));
            let sin_a = _mm256_xor_pd(_mm256_blendv_pd(sin_ra, cos_ra, swapa), sin_sgna);
            let cos_a = _mm256_xor_pd(_mm256_blendv_pd(cos_ra, sin_ra, swapa), cos_sgna);

            let z0a = _mm256_mul_pd(rad_a, cos_a);
            let z1a = _mm256_mul_pd(rad_a, sin_a);
            let loa = _mm256_unpacklo_pd(z0a, z1a);
            let hia = _mm256_unpackhi_pd(z0a, z1a);
            // SAFETY: `pos + 8 <= n`, so both 4-element stores are in bounds.
            unsafe {
                _mm256_storeu_pd(out_ptr.add(pos), _mm256_permute2f128_pd::<0x20>(loa, hia));
                _mm256_storeu_pd(
                    out_ptr.add(pos + 4),
                    _mm256_permute2f128_pd::<0x31>(loa, hia),
                );
            }
            pos += 8;
        }

        // Sync `Substream` counter & last-block buffer identically to scalar progression.
        self.subdraw_lane = lane;
        self.buf_idx = 4;
        self.buffer = [
            _mm256_extract_epi64::<3>(last_w0) as u32,
            _mm256_extract_epi64::<3>(last_w1) as u32,
            _mm256_extract_epi64::<3>(last_w2) as u32,
            _mm256_extract_epi64::<3>(last_w3) as u32,
        ];

        // Scalar tail (`0..7` remaining elements, properly caching `spare_normal` if odd).
        for x in &mut out[pos..] {
            *x = self.normal_f64();
        }
    }
}

/// 2×4 AVX2 `Philox-4x32-10` evaluating 8 consecutive counter blocks in parallel.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
unsafe fn philox_block_x8_avx2(base_ctr: [u32; 4], key: [u32; 2]) -> [[u32; 4]; 8] {
    use core::arch::x86_64::{
        _mm256_mul_epu32, _mm256_set_epi64x, _mm256_set1_epi64x, _mm256_srli_epi64,
        _mm256_storeu_si256, _mm256_xor_si256,
    };

    let lane = base_ctr[0];
    let vm0 = _mm256_set1_epi64x(i64::from(PHILOX_M4X32_0));
    let vm1 = _mm256_set1_epi64x(i64::from(PHILOX_M4X32_1));

    let mut a0 = _mm256_set_epi64x(
        i64::from(lane.wrapping_add(3)),
        i64::from(lane.wrapping_add(2)),
        i64::from(lane.wrapping_add(1)),
        i64::from(lane),
    );
    let mut a1 = _mm256_set1_epi64x(i64::from(base_ctr[1]));
    let mut a2 = _mm256_set1_epi64x(i64::from(base_ctr[2]));
    let mut a3 = _mm256_set1_epi64x(i64::from(base_ctr[3]));

    let mut b0 = _mm256_set_epi64x(
        i64::from(lane.wrapping_add(7)),
        i64::from(lane.wrapping_add(6)),
        i64::from(lane.wrapping_add(5)),
        i64::from(lane.wrapping_add(4)),
    );
    let mut b1 = a1;
    let mut b2 = a2;
    let mut b3 = a3;

    let mut k0 = key[0];
    let mut k1 = key[1];
    for r in 0..10 {
        let vk0 = _mm256_set1_epi64x(i64::from(k0));
        let vk1 = _mm256_set1_epi64x(i64::from(k1));
        let pa0 = _mm256_mul_epu32(a0, vm0);
        let pb0 = _mm256_mul_epu32(b0, vm0);
        let pa1 = _mm256_mul_epu32(a2, vm1);
        let pb1 = _mm256_mul_epu32(b2, vm1);
        let ha0 = _mm256_srli_epi64::<32>(pa0);
        let hb0 = _mm256_srli_epi64::<32>(pb0);
        let ha1 = _mm256_srli_epi64::<32>(pa1);
        let hb1 = _mm256_srli_epi64::<32>(pb1);
        a0 = _mm256_xor_si256(_mm256_xor_si256(ha1, a1), vk0);
        b0 = _mm256_xor_si256(_mm256_xor_si256(hb1, b1), vk0);
        a1 = pa1;
        b1 = pb1;
        a2 = _mm256_xor_si256(_mm256_xor_si256(ha0, a3), vk1);
        b2 = _mm256_xor_si256(_mm256_xor_si256(hb0, b3), vk1);
        a3 = pa0;
        b3 = pb0;
        if r < 9 {
            k0 = k0.wrapping_add(PHILOX_W32_0);
            k1 = k1.wrapping_add(PHILOX_W32_1);
        }
    }

    let mut oa0 = [0_u64; 4];
    let mut oa1 = [0_u64; 4];
    let mut oa2 = [0_u64; 4];
    let mut oa3 = [0_u64; 4];
    let mut ob0 = [0_u64; 4];
    let mut ob1 = [0_u64; 4];
    let mut ob2 = [0_u64; 4];
    let mut ob3 = [0_u64; 4];
    // SAFETY: Each destination array has size 4 * 8 = 32 bytes, matching a 256-bit unaligned store.
    unsafe {
        _mm256_storeu_si256(oa0.as_mut_ptr().cast(), a0);
        _mm256_storeu_si256(oa1.as_mut_ptr().cast(), a1);
        _mm256_storeu_si256(oa2.as_mut_ptr().cast(), a2);
        _mm256_storeu_si256(oa3.as_mut_ptr().cast(), a3);
        _mm256_storeu_si256(ob0.as_mut_ptr().cast(), b0);
        _mm256_storeu_si256(ob1.as_mut_ptr().cast(), b1);
        _mm256_storeu_si256(ob2.as_mut_ptr().cast(), b2);
        _mm256_storeu_si256(ob3.as_mut_ptr().cast(), b3);
    }

    [
        [oa0[0] as u32, oa1[0] as u32, oa2[0] as u32, oa3[0] as u32],
        [oa0[1] as u32, oa1[1] as u32, oa2[1] as u32, oa3[1] as u32],
        [oa0[2] as u32, oa1[2] as u32, oa2[2] as u32, oa3[2] as u32],
        [oa0[3] as u32, oa1[3] as u32, oa2[3] as u32, oa3[3] as u32],
        [ob0[0] as u32, ob1[0] as u32, ob2[0] as u32, ob3[0] as u32],
        [ob0[1] as u32, ob1[1] as u32, ob2[1] as u32, ob3[1] as u32],
        [ob0[2] as u32, ob1[2] as u32, ob2[2] as u32, ob3[2] as u32],
        [ob0[3] as u32, ob1[3] as u32, ob2[3] as u32, ob3[3] as u32],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_x8_and_fill_normal_miri_smoke() {
        let key = Philox4x32::derive_phase_key(42, PhaseDomain::Production);
        let blocks = Philox4x32::block_x8([u32::MAX - 2, 1, 2, 3], key);
        for (j, b) in blocks.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let want = Philox4x32::block([(u32::MAX - 2).wrapping_add(j as u32), 1, 2, 3], key);
            assert_eq!(*b, want);
        }

        let mut s1 = Substream::new(7, PhaseDomain::Pilot, 0, 0);
        let mut s2 = s1.clone();
        let mut out = [0.0_f64; 19];
        s1.fill_normal_f64(&mut out);
        for v in out {
            assert!((v - s2.normal_f64()).abs() < 5e-15);
        }
        assert_eq!(s1.next_u32(), s2.next_u32());
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn disjoint_counter_lane_matches_philox_block_without_key_truncation() {
        let key = Philox4x32::derive_phase_key(185, PhaseDomain::Production);
        let chain_id = 7_u32;
        let step_idx = 0x0000_0002_0000_0005_u64;
        let reserved_lane = u32::MAX;

        let mut s_reserved =
            Substream::from_phase_key_at_lane(key, chain_id, step_idx, reserved_lane);
        let expected = Philox4x32::block(
            [
                reserved_lane,
                step_idx as u32,
                (step_idx >> 32) as u32,
                chain_id,
            ],
            key,
        );
        let got = [
            s_reserved.next_u32(),
            s_reserved.next_u32(),
            s_reserved.next_u32(),
            s_reserved.next_u32(),
        ];
        assert_eq!(got, expected);

        // Under the same fixed key, lanes 0..16 evaluate distinct inputs to the 128-bit
        // Philox-4x32-10 bijection and therefore cannot collide with `reserved_lane = u32::MAX`.
        let mut s_low = Substream::from_phase_key(key, chain_id, step_idx);
        for _ in 0..16 {
            let block = [
                s_low.next_u32(),
                s_low.next_u32(),
                s_low.next_u32(),
                s_low.next_u32(),
            ];
            assert_ne!(block, got);
        }
    }
}
