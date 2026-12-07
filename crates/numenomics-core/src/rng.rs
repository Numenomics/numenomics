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

/// Multiplier constant `M0` for Philox-4x32 (Salmon et al., 2011).
pub const PHILOX_M4X32_0: u32 = 0xD251_1F53;
/// Multiplier constant `M1` for Philox-4x32 (Salmon et al., 2011).
pub const PHILOX_M4X32_1: u32 = 0xCD9E_8D57;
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
        let prod0 = (PHILOX_M4X32_0 as u64).wrapping_mul(ctr[0] as u64);
        #[allow(clippy::cast_possible_truncation)]
        let lo0 = prod0 as u32;
        let hi0 = (prod0 >> 32) as u32;

        let prod1 = (PHILOX_M4X32_1 as u64).wrapping_mul(ctr[2] as u64);
        #[allow(clippy::cast_possible_truncation)]
        let lo1 = prod1 as u32;
        let hi1 = (prod1 >> 32) as u32;

        [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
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

    /// Derive a 64-bit substream key from `(root_seed, phase)` via a keyed Philox mix.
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
        Self {
            key,
            chain_id,
            step_idx,
            subdraw_lane: 0,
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
    pub fn fill_normal_f64(&mut self, out: &mut [f64]) {
        for x in out.iter_mut() {
            *x = self.normal_f64();
        }
    }
}
