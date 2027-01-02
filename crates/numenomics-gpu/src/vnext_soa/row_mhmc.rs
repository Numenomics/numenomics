//! Lockstep batched ROW-MHMC (SoA).

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use serde::{Deserialize, Serialize};

use crate::device::GpuError;

use super::buffer::SoaParticleBuffer;
use super::targets::SoaTarget;

// ============================================================================
// 10. Lockstep Batched ROW-MHMC (SoA)
// ============================================================================

/// Batched SoA target evaluating log-density and gradient for the first `n_active`
/// particles of a [`SoaParticleBuffer`] in one coalesced call.
///
/// `RowMhmcSoa` runs with `n_active == q.n_particles()` at every substep (zero branch
/// divergence across chains), so a batched GPU oracle sees exactly one call per lockstep
/// leapfrog substep irrespective of the chains' individual window origins; a host-side
/// scalar oracle restricts itself to the active prefix (see [`ScalarAsBatchedTarget`]).
pub trait BatchedSoaTarget: Send + Sync {
    /// Parameter dimension `d`.
    fn dim(&self) -> usize;

    /// Evaluate `logp_out[p]` and `grad_out[d, p]` for `p < n_active` at the positions in
    /// `q`. Entries at `p >= n_active` (if any) are left untouched.
    fn eval_grad_batch_soa(
        &self,
        q: &SoaParticleBuffer,
        n_active: usize,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    );
}

/// Adapter exposing any scalar [`SoaTarget`] as a [`BatchedSoaTarget`] over the active
/// prefix `p < n_active` of the SoA buffer.
#[derive(Clone, Copy, Debug)]
pub struct ScalarAsBatchedTarget<'a, T: SoaTarget + ?Sized>(pub &'a T);

impl<T: SoaTarget + ?Sized> BatchedSoaTarget for ScalarAsBatchedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn eval_grad_batch_soa(
        &self,
        q: &SoaParticleBuffer,
        n_active: usize,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n_active = n_active.min(q.n_particles());
        if n_active == 0 {
            return;
        }
        if n_active == q.n_particles() {
            self.0.eval_soa(q, logp_out, grad_out);
            return;
        }
        // Restrict to the active prefix through a temporary SoA buffer: the scalar
        // `SoaTarget` contract evaluates every particle of the buffer it is given.
        let d = q.dim();
        let mut sub = SoaParticleBuffer::new(d, n_active, q.warp_align()).expect("valid SoA shape");
        let mut sub_grad =
            SoaParticleBuffer::new(d, n_active, q.warp_align()).expect("valid SoA shape");
        for coord in 0..d {
            sub.coord_slice_mut(coord)
                .copy_from_slice(&q.coord_slice(coord)[..n_active]);
        }
        self.0
            .eval_soa(&sub, &mut logp_out[..n_active], &mut sub_grad);
        for coord in 0..d {
            grad_out.coord_slice_mut(coord)[..n_active]
                .copy_from_slice(sub_grad.coord_slice(coord));
        }
    }
}

/// Configuration for [`run_row_mhmc_soa_batched`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowMhmcSoaConfig {
    /// Number of ROW-MHMC windows (transitions) per chain.
    pub n_steps: usize,
    /// Window length `L >= 2` (states per transition, the incoming state included).
    pub window_len: usize,
    /// Leapfrog step size `h > 0`.
    pub step_size: f64,
    /// Antithetic strength `eta in [0, 1)` (`0` is plain Boltzmann selection).
    pub eta: f64,
    /// Diagonal inverse mass (`len == dim`, all `> 0`; empty defaults to all `1.0`).
    /// Fresh momenta are drawn `p0_j ~ N(0, M_j)` with `M_j = 1 / inv_mass_diag[j]`.
    pub inv_mass_diag: Vec<f64>,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Starting step offset for deterministic counter-based RNG substreams.
    pub step_offset: u64,
}

impl Default for RowMhmcSoaConfig {
    fn default() -> Self {
        Self {
            n_steps: 100,
            window_len: 8,
            step_size: 0.25,
            eta: 0.5,
            inv_mass_diag: Vec::new(),
            seed: 42,
            step_offset: 0,
        }
    }
}

/// Output of [`run_row_mhmc_soa_batched`].
#[derive(Clone, Debug, PartialEq)]
pub struct RowMhmcSoaOutput {
    /// Draws `[chain][step][coord]` (`C = q.n_particles()` chains, `n_steps` each).
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Fraction of transitions whose selected window state differs from the origin
    /// (`selected != i0`), pooled over chains and steps (`0` when `n_steps == 0`).
    pub move_rate: f64,
    /// Batched oracle calls made: exactly `1 + n_steps * (window_len - 1)`
    /// (one initial evaluation, then `L - 1` lockstep substeps per window).
    pub batch_eval_calls: u64,
}

/// Per-chain L1-resident state for lockstep batched `ROW-MHMC`.
///
/// Each chain's entire working set (`q0`, `p0`, `grad0`, `cur_q`, `cur_p`, `cur_grad`,
/// `window_q/p/grad`, and selection scratch) is stored contiguously in coordinate order
/// (`[0..dim]`), so every inner leapfrog kick/drift, Boltzmann mean, feature norm, and
/// dot product runs branchlessly with unit-stride SIMD in L1 cache and zero per-step
/// heap allocations.
struct RowMhmcChain {
    c: usize,
    q0: Vec<f64>,
    p0: Vec<f64>,
    grad0: Vec<f64>,
    cur_p: Vec<f64>,
    cur_grad: Vec<f64>,
    p_out: Vec<f64>,
    /// Flat `[L][dim]` window positions.
    window_q: Vec<f64>,
    /// Flat `[L][dim]` window momenta.
    window_p: Vec<f64>,
    /// Flat `[L][dim]` window gradients.
    window_grad: Vec<f64>,
    energies: Vec<f64>,
    lp_win: Vec<f64>,
    lp_cur: f64,
    origin: usize,
    sel_u: f64,
    fwd_alive: bool,
    bwd_alive: bool,
    draws: Vec<Vec<f64>>,
    total_moves: u64,
}

/// Per-worker L1-resident scratch buffers reused across all chains during antithetic
/// Boltzmann selection (`finish_step_and_select`), avoiding per-chain `L * D` allocations.
struct RowMhmcSelectScratch {
    weights: Vec<f64>,
    bar: Vec<f64>,
    features: Vec<f64>,
    row: Vec<f64>,
}

impl RowMhmcSelectScratch {
    fn new(d: usize, l: usize) -> Self {
        Self {
            weights: vec![0.0_f64; l],
            bar: vec![0.0_f64; d],
            features: vec![0.0_f64; l * d],
            row: vec![0.0_f64; l],
        }
    }
}

impl RowMhmcChain {
    fn new(
        c: usize,
        d: usize,
        l: usize,
        n_steps: usize,
        q0: Vec<f64>,
        grad0: Vec<f64>,
        lp_cur: f64,
    ) -> Self {
        Self {
            c,
            q0,
            p0: vec![0.0_f64; d],
            grad0,
            cur_p: vec![0.0_f64; d],
            cur_grad: vec![0.0_f64; d],
            p_out: vec![0.0_f64; d],
            window_q: vec![0.0_f64; l * d],
            window_p: vec![0.0_f64; l * d],
            window_grad: vec![0.0_f64; l * d],
            energies: vec![f64::INFINITY; l],
            lp_win: vec![f64::NEG_INFINITY; l],
            lp_cur,
            origin: 0,
            sel_u: 0.0,
            fwd_alive: true,
            bwd_alive: true,
            draws: Vec::with_capacity(n_steps),
            total_moves: 0,
        }
    }

    /// Initialize step `step_id` (Philox RNG, origin energy/window slot) and immediately
    /// fuse substep `s = 1`'s first half-kick + drift into `cur_q`.
    #[inline]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        clippy::too_many_arguments
    )]
    fn begin_step(
        &mut self,
        step_id: u64,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        sqrt_mass: &[f64],
        phase_key: [u32; 2],
        cur_q: &mut [f64],
    ) {
        let mut rng = Substream::from_phase_key(phase_key, self.c as u32, step_id);
        let mut kin0 = 0.0;
        for coord in 0..d {
            let z = rng.normal_f64();
            let pv = z * sqrt_mass[coord];
            self.p0[coord] = pv;
            kin0 += 0.5 * inv_mass[coord] * pv.powi(2);
        }
        let i0 = ((rng.uniform_f64() * l as f64) as usize).min(l - 1);
        self.origin = i0;
        self.sel_u = rng.uniform_f64();

        self.energies.fill(f64::INFINITY);
        self.lp_win.fill(f64::NEG_INFINITY);
        self.lp_win[i0] = self.lp_cur;
        if self.lp_cur.is_finite() {
            self.energies[i0] = -self.lp_cur + kin0;
        }
        self.fwd_alive = true;
        self.bwd_alive = true;

        self.window_q[i0 * d..(i0 + 1) * d].copy_from_slice(&self.q0);

        // Substep `s = 1` signed half-kick + drift (`hh` is scalar across all `0..d`).
        let hh = if 1 <= l - 1 - i0 { h } else { -h };
        let half_hh = 0.5 * hh;
        for coord in 0..d {
            let pc = self.p0[coord] + half_hh * self.grad0[coord];
            self.cur_p[coord] = pc;
            cur_q[coord] = self.q0[coord] + hh * inv_mass[coord] * pc;
        }
    }

    /// Complete substep `s` from the transposed gradient slice `grad_s` and scalar `lp_s`.
    #[inline]
    #[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
    fn finish_substep(
        &mut self,
        s: usize,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        lp_s: f64,
        cur_q: &[f64],
        grad_s: &[f64],
    ) {
        let i0 = self.origin;
        let fwd_limit = l - 1 - i0;
        let forward = s <= fwd_limit;
        let hh = if forward { h } else { -h };
        let half_hh = 0.5 * hh;

        let mut valid_bits = u8::from(lp_s.is_finite());
        let mut kin = 0.0;
        for coord in 0..d {
            let g = grad_s[coord];
            let pc = self.cur_p[coord] + half_hh * g;
            self.cur_p[coord] = pc;
            valid_bits &= u8::from(cur_q[coord].is_finite()) & u8::from(g.is_finite());
            kin += 0.5 * inv_mass[coord] * pc.powi(2);
        }
        // Only save `cur_grad` when the next substep continues from this cursor (not at
        // the end of the window or on the backward switch substep).
        if s + 1 < l && s + 1 != fwd_limit + 1 {
            self.cur_grad.copy_from_slice(grad_s);
        }

        if valid_bits == 0 {
            if forward {
                self.fwd_alive = false;
            } else {
                self.bwd_alive = false;
            }
            return;
        }
        if (forward && !self.fwd_alive) || (!forward && !self.bwd_alive) {
            return;
        }
        let target_idx = if forward {
            i0 + s
        } else {
            i0 - (s - fwd_limit)
        };
        let dst = target_idx * d..(target_idx + 1) * d;
        self.window_q[dst.clone()].copy_from_slice(cur_q);
        self.window_p[dst.clone()].copy_from_slice(&self.cur_p);
        self.window_grad[dst].copy_from_slice(grad_s);
        self.lp_win[target_idx] = lp_s;
        self.energies[target_idx] = -lp_s + kin;
    }

    /// Prepare substep `s` (`s >= 2`): optional switch re-seed + branchless half-kick + drift.
    #[inline]
    #[allow(clippy::many_single_char_names)]
    fn prepare_substep(
        &mut self,
        s: usize,
        d: usize,
        l: usize,
        h: f64,
        inv_mass: &[f64],
        cur_q: &mut [f64],
    ) {
        let fwd_limit = l - 1 - self.origin;
        let hh = if s <= fwd_limit { h } else { -h };
        let half_hh = 0.5 * hh;
        if s == fwd_limit + 1 {
            self.bwd_alive = true;
            for coord in 0..d {
                let pc = self.p0[coord] + half_hh * self.grad0[coord];
                self.cur_p[coord] = pc;
                cur_q[coord] = self.q0[coord] + hh * inv_mass[coord] * pc;
            }
        } else {
            for coord in 0..d {
                let pc = self.cur_p[coord] + half_hh * self.cur_grad[coord];
                self.cur_p[coord] = pc;
                cur_q[coord] += hh * inv_mass[coord] * pc;
            }
        }
    }

    /// Antithetic Boltzmann selection in L1 cache, draw recording, and state update.
    #[inline]
    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn finish_step_and_select(
        &mut self,
        d: usize,
        l: usize,
        eta: f64,
        scratch: &mut RowMhmcSelectScratch,
    ) {
        let i0 = self.origin;
        let mut m = f64::NEG_INFINITY;
        for &e in &self.energies {
            m = m.max(-e);
        }
        if m.is_finite() {
            let mut total = 0.0;
            for j in 0..l {
                let x = -self.energies[j];
                let w = if x.is_finite() { (x - m).exp() } else { 0.0 };
                scratch.weights[j] = w;
                total += w;
            }
            if total > 0.0 && total.is_finite() {
                for wi in &mut scratch.weights {
                    *wi /= total;
                }
            } else {
                scratch.weights.fill(0.0);
            }
        } else {
            scratch.weights.fill(0.0);
        }

        // Boltzmann-centered mean `bar` and raw centered features in L1 cache.
        scratch.bar.fill(0.0);
        for j in 0..l {
            let w = scratch.weights[j];
            if w > 0.0 {
                let pos = &self.window_q[j * d..(j + 1) * d];
                for coord in 0..d {
                    scratch.bar[coord] += w * pos[coord];
                }
            }
        }

        let mut max_norm = 0.0_f64;
        for j in 0..l {
            let feat = &mut scratch.features[j * d..(j + 1) * d];
            if scratch.weights[j] > 0.0 {
                let pos = &self.window_q[j * d..(j + 1) * d];
                let mut sq = 0.0;
                for coord in 0..d {
                    let v = pos[coord] - scratch.bar[coord];
                    feat[coord] = v;
                    sq += v * v;
                }
                max_norm = max_norm.max(sq.sqrt());
            } else {
                feat.fill(0.0);
            }
        }

        let mut total = 0.0;
        if max_norm <= 1e-15 {
            for j in 0..l {
                let pj = scratch.weights[j].max(0.0);
                scratch.row[j] = pj;
                total += pj;
            }
        } else {
            for j in 0..l {
                if scratch.weights[j] > 0.0 {
                    for x in &mut scratch.features[j * d..(j + 1) * d] {
                        *x /= max_norm;
                    }
                }
            }
            let feat_i0 = &scratch.features[i0 * d..(i0 + 1) * d];
            for j in 0..l {
                let w = scratch.weights[j];
                let pj = if w > 0.0 {
                    let feat_j = &scratch.features[j * d..(j + 1) * d];
                    let mut dot = 0.0;
                    for coord in 0..d {
                        dot += feat_i0[coord] * feat_j[coord];
                    }
                    (w * (1.0 - eta * dot)).max(0.0)
                } else {
                    0.0
                };
                scratch.row[j] = pj;
                total += pj;
            }
        }

        let mut selected = i0;
        if total > 0.0 && total.is_finite() {
            let threshold = self.sel_u * total;
            let mut acc = 0.0;
            for (j, &pj) in scratch.row.iter().enumerate() {
                acc += pj;
                if pj > 0.0 && acc >= threshold {
                    selected = j;
                    break;
                }
                if pj > 0.0 {
                    selected = j;
                }
            }
        }

        if selected == i0 {
            self.p_out.copy_from_slice(&self.p0);
        } else {
            self.total_moves += 1;
            let src = selected * d..(selected + 1) * d;
            self.q0.copy_from_slice(&self.window_q[src.clone()]);
            self.grad0.copy_from_slice(&self.window_grad[src.clone()]);
            self.p_out.copy_from_slice(&self.window_p[src]);
            self.lp_cur = self.lp_win[selected];
        }
        self.draws.push(self.q0.clone());
    }
}

/// Cache-blocked 8×8 transpose from `[dim, stride]` SoA buffer slice `c0..c0+len` into
/// contiguous AoS `dst` of shape `[len, dim]`.
#[inline]
fn transpose_soa_slice_to_aos(src: &SoaParticleBuffer, c0: usize, len: usize, dst: &mut [f64]) {
    const B: usize = 8;
    let d = src.dim();
    let stride = src.stride();
    let raw = src.raw_slice();
    let mut coord0 = 0;
    while coord0 < d {
        let d_end = (coord0 + B).min(d);
        let mut i0 = 0;
        while i0 < len {
            let i_end = (i0 + B).min(len);
            for coord in coord0..d_end {
                let row = &raw[coord * stride + c0..coord * stride + c0 + len];
                for i in i0..i_end {
                    dst[i * d + coord] = row[i];
                }
            }
            i0 += B;
        }
        coord0 += B;
    }
}

/// Cache-blocked 8×8 transpose from contiguous AoS `src` (`[n, dim]`) into `[dim, stride]` SoA `dst`.
#[inline]
fn transpose_aos_to_soa(src: &[f64], dst: &mut SoaParticleBuffer) {
    const B: usize = 8;
    let d = dst.dim();
    let n = dst.n_particles();
    let stride = dst.stride();
    let raw = dst.raw_slice_mut();
    let mut c0 = 0;
    while c0 < n {
        let c_end = (c0 + B).min(n);
        let mut coord0 = 0;
        while coord0 < d {
            let d_end = (coord0 + B).min(d);
            for coord in coord0..d_end {
                let row = &mut raw[coord * stride..coord * stride + n];
                for c in c0..c_end {
                    row[c] = src[c * d + coord];
                }
            }
            coord0 += B;
        }
        c0 += B;
    }
}

/// Cache-blocked 8×8 transpose from contiguous AoS `src` (`[len, dim]`) into contiguous
/// tile-SoA `dst` (`[dim, len]`) using plain `f64` slices for full SIMD codegen.
#[inline]
fn transpose_aos_to_tile_soa(src: &[f64], d: usize, len: usize, dst: &mut [f64]) {
    const B: usize = 8;
    let mut i0 = 0;
    while i0 < len {
        let i_end = (i0 + B).min(len);
        let mut coord0 = 0;
        while coord0 < d {
            let d_end = (coord0 + B).min(d);
            for coord in coord0..d_end {
                let row = &mut dst[coord * len..(coord + 1) * len];
                for i in i0..i_end {
                    row[i] = src[i * d + coord];
                }
            }
            coord0 += B;
        }
        i0 += B;
    }
}

/// Panic-safe RAII guard ensuring persistent `ROW-MHMC` scoped workers exit cleanly if the
/// user-supplied `BatchedSoaTarget::eval_grad_batch_soa` unwinds.
struct EpochStopGuard<'a>(&'a AtomicUsize);

impl Drop for EpochStopGuard<'_> {
    fn drop(&mut self) {
        self.0.store(usize::MAX, Ordering::Release);
    }
}

#[cfg(miri)]
const EPOCH_SPIN_LIMIT: u32 = 0;
#[cfg(not(miri))]
const EPOCH_SPIN_LIMIT: u32 = 8_192;

#[inline]
fn wait_while_eq(atom: &AtomicUsize, val: usize) -> usize {
    let mut spins = 0_u32;
    loop {
        let cur = atom.load(Ordering::Acquire);
        if cur != val {
            return cur;
        }
        if spins < EPOCH_SPIN_LIMIT {
            core::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

#[inline]
fn wait_until_eq(atom: &AtomicUsize, target: usize) {
    let mut spins = 0_u32;
    while atom.load(Ordering::Acquire) != target {
        if spins < EPOCH_SPIN_LIMIT {
            core::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

/// Lockstep batched `ROW-MHMC` over all `C = q.n_particles()` chains at once.
///
/// Each chain `c` independently draws momenta `p0 ~ N(0, M)`
/// (`M_j = 1 / inv_mass_diag[j]`) and a uniform window origin `i0(c) in {0, .., L-1}`
/// (`L = cfg.window_len`) from its deterministic `(seed, Production, c, step_offset + t)`
/// substream — zero branch divergence in the oracle: at substep `s = 1, .., L-1` every
/// chain advances exactly one velocity-Verlet leapfrog step, forward (`+h`) while
/// `s <= L - 1 - i0(c)` and backward (`-h`, re-seeded from `(q0, p0)` at the switch
/// substep `s = L - i0(c)`) afterwards. The `L` window states are therefore
/// `z_{-i0}, .., z_0, .., z_{L-1-i0}` on the orbit through `(q0, p0)`, built with
/// exactly `L - 1` batched [`BatchedSoaTarget::eval_grad_batch_soa`] calls per window
/// (`1 + n_steps * (L - 1)` in total, the `1` being the initial position/gradient
/// evaluation; the selected state's cached gradient is reused by the next window).
///
/// Selection matches the scalar `ROW-MHMC` in `numenomics-cascade`: Boltzmann weights
/// `w_j ∝ exp(-H_j)` over the window (`H_j = -log p(q_j) + 1/2 p_j^T M^-1 p_j`, zero
/// weight for non-finite states, and a direction whose leapfrog step leaves the support
/// is dead — later states on that ray are never stored), Boltzmann-centered features
/// `u_j = (q_j - qbar_w) / max_ell ||q_ell - qbar_w||_2` (`||u_j||_2 <= 1`,
/// `sum_j w_j u_j = 0`, zero vector for zero-weight states and when the spread vanishes),
/// and `j ~ P_{i0, .}` with `P_{i0, j} = max(0, w_j (1 - eta u_{i0}^T u_j))` normalized.
///
/// `q` is updated in place to the final positions; `p` is overwritten with the physical
/// momentum of each chain's selected window state (the fresh `p0` when the origin is
/// re-selected). `p`'s incoming values are ignored (momenta are resampled every window).
///
/// # Errors
/// Returns [`GpuError`] on shape mismatches or invalid configuration (`window_len < 2`,
/// `step_size <= 0`, `eta` outside `[0, 1)`, or a non-positive / wrong-length
/// `inv_mass_diag`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]
pub fn run_row_mhmc_soa_batched<T: BatchedSoaTarget + ?Sized>(
    target: &T,
    q: &mut SoaParticleBuffer,
    p: &mut SoaParticleBuffer,
    cfg: &RowMhmcSoaConfig,
) -> Result<RowMhmcSoaOutput, GpuError> {
    let d = target.dim();
    let n_chains = q.n_particles();
    if d == 0 || q.dim() != d || p.dim() != d || p.n_particles() != n_chains {
        return Err(GpuError::ShapeMismatch {
            expected: d * n_chains,
            actual: p.dim() * p.n_particles(),
        });
    }
    if cfg.window_len < 2 {
        return Err(GpuError::InvalidLaunchShape(
            "window_len must be >= 2".to_owned(),
        ));
    }
    if cfg.step_size <= 0.0 || !cfg.step_size.is_finite() {
        return Err(GpuError::InvalidLaunchShape(
            "step_size must be finite and > 0".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&cfg.eta) {
        return Err(GpuError::InvalidLaunchShape(
            "eta must lie in [0, 1)".to_owned(),
        ));
    }
    let inv_mass: Vec<f64> = if cfg.inv_mass_diag.is_empty() {
        vec![1.0; d]
    } else {
        if cfg.inv_mass_diag.len() != d {
            return Err(GpuError::ShapeMismatch {
                expected: d,
                actual: cfg.inv_mass_diag.len(),
            });
        }
        if cfg
            .inv_mass_diag
            .iter()
            .any(|&im| im <= 0.0 || !im.is_finite())
        {
            return Err(GpuError::InvalidLaunchShape(
                "inv_mass_diag entries must be finite and > 0".to_owned(),
            ));
        }
        cfg.inv_mass_diag.clone()
    };
    // p0_j ~ N(0, M_j), M_j = 1 / inv_mass_j.
    let sqrt_mass: Vec<f64> = inv_mass.iter().map(|&im| (1.0 / im).sqrt()).collect();

    let l = cfg.window_len;
    let h = cfg.step_size;
    let align = q.warp_align();
    let c_count = n_chains;

    // One initial batched evaluation; the selected state's cached gradient/log-density
    // is carried across windows, so no further origin evaluations are spent.
    let mut lp_cur = vec![0.0; c_count];
    let mut grad_cur = SoaParticleBuffer::new(d, c_count, align)?;
    target.eval_grad_batch_soa(q, c_count, &mut lp_cur, &mut grad_cur);
    let mut batch_eval_calls: u64 = 1;

    if cfg.n_steps == 0 {
        return Ok(RowMhmcSoaOutput {
            chains: (0..c_count).map(|_| Vec::new()).collect(),
            move_rate: 0.0,
            batch_eval_calls,
        });
    }

    let mut q_aos_init = vec![0.0_f64; c_count * d];
    let mut g_aos_init = vec![0.0_f64; c_count * d];
    transpose_soa_slice_to_aos(q, 0, c_count, &mut q_aos_init);
    transpose_soa_slice_to_aos(&grad_cur, 0, c_count, &mut g_aos_init);

    let mut chain_states: Vec<RowMhmcChain> = (0..c_count)
        .map(|c| {
            RowMhmcChain::new(
                c,
                d,
                l,
                cfg.n_steps,
                q_aos_init[c * d..(c + 1) * d].to_vec(),
                g_aos_init[c * d..(c + 1) * d].to_vec(),
                lp_cur[c],
            )
        })
        .collect();

    let mut cur_q = SoaParticleBuffer::new(d, c_count, align)?;
    let grad_tmp = SoaParticleBuffer::new(d, c_count, align)?;
    let lp_tmp = vec![0.0_f64; c_count];

    let phase_key = Philox4x32::derive_phase_key(cfg.seed, PhaseDomain::Production);
    let eta = cfg.eta;
    let step0_id = cfg.step_offset;

    // Respect `rayon::current_num_threads()` (e.g. `RAYON_NUM_THREADS=1` runs purely serial),
    // and cap lockstep worker count to avoid cross-socket/SMT spin contention.
    // Under Miri, avoid initializing Rayon's `crossbeam-epoch` pool while still exercising
    // the multi-worker `std::thread::scope` + atomic-epoch path with 2 threads.
    #[cfg(miri)]
    let avail_threads = 2_usize;
    #[cfg(not(miri))]
    let avail_threads = rayon::current_num_threads().max(1);
    let n_workers = if avail_threads > 1 && c_count >= 32 && c_count * d >= 1_024 {
        let max_w = (c_count / 16).max(1);
        avail_threads.min(max_w).min(12)
    } else {
        1
    };

    if n_workers <= 1 {
        let mut grad_tmp = grad_tmp;
        let mut lp_tmp = lp_tmp;
        let mut cur_q_aos = vec![0.0_f64; c_count * d];
        let mut grad_aos_scratch = vec![0.0_f64; c_count * d];
        let mut sel_scratch = RowMhmcSelectScratch::new(d, l);
        for (c, ch) in chain_states.iter_mut().enumerate() {
            let cq = &mut cur_q_aos[c * d..(c + 1) * d];
            ch.begin_step(step0_id, d, l, h, &inv_mass, &sqrt_mass, phase_key, cq);
        }
        for step in 0..cfg.n_steps {
            let next_step_id = if step + 1 < cfg.n_steps {
                Some(cfg.step_offset.wrapping_add((step + 1) as u64))
            } else {
                None
            };
            for s in 1..l {
                transpose_aos_to_soa(&cur_q_aos, &mut cur_q);
                target.eval_grad_batch_soa(&cur_q, c_count, &mut lp_tmp, &mut grad_tmp);
                batch_eval_calls += 1;
                transpose_soa_slice_to_aos(&grad_tmp, 0, c_count, &mut grad_aos_scratch);
                for (c, ch) in chain_states.iter_mut().enumerate() {
                    let cq = &mut cur_q_aos[c * d..(c + 1) * d];
                    let gs = &grad_aos_scratch[c * d..(c + 1) * d];
                    ch.finish_substep(s, d, l, h, &inv_mass, lp_tmp[c], cq, gs);
                    if s + 1 < l {
                        ch.prepare_substep(s + 1, d, l, h, &inv_mass, cq);
                    } else {
                        ch.finish_step_and_select(d, l, eta, &mut sel_scratch);
                        if let Some(next_id) = next_step_id {
                            ch.begin_step(next_id, d, l, h, &inv_mass, &sqrt_mass, phase_key, cq);
                        }
                    }
                }
            }
        }
    } else {
        // Persistent scoped worker pool synchronized by a zero-futex atomic epoch barrier.
        // Oracle outputs `(grad_tmp, lp_tmp)` live inside an uncontended `RwLock` (written by
        // worker 0 only while all background workers are parked at the epoch barrier, read
        // concurrently by all workers directly from plain `&[f64]` with zero copies).
        // Each background worker publishes its transposed `[dim, len]` plain-`f64` tile into
        // its own uncontended `Mutex<Vec<f64>>`, allowing worker 0 to assemble `cur_q` via
        // contiguous `memcpy` slices with zero `unsafe`, zero false sharing, and 0.00e0 parity.
        let chunk_size = c_count.div_ceil(n_workers).next_multiple_of(8);
        let mut all_chunks: Vec<(usize, &mut [RowMhmcChain])> = chain_states
            .chunks_mut(chunk_size)
            .enumerate()
            .map(|(idx, ch)| (idx * chunk_size, ch))
            .collect();
        let active_workers = all_chunks.len();
        let bg_workers = active_workers - 1;
        let (w0_c0, w0_chains) = all_chunks.remove(0);

        let oracle_out = std::sync::RwLock::new((grad_tmp, lp_tmp));
        let bg_tiles: Vec<(usize, usize, std::sync::Mutex<Vec<f64>>)> = all_chunks
            .iter()
            .map(|(c0, ch)| {
                let len = ch.len();
                (*c0, len, std::sync::Mutex::new(vec![0.0_f64; d * len]))
            })
            .collect();

        let epoch = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let cur_substep = AtomicUsize::new(0);
        let cur_next_step_has = AtomicUsize::new(0);
        let cur_next_step_id = AtomicU64::new(0);

        let inv_mass_ref: &[f64] = &inv_mass;
        let sqrt_mass_ref: &[f64] = &sqrt_mass;
        let oracle_ref = &oracle_out;
        let bg_tiles_ref = &bg_tiles;
        let epoch_ref = &epoch;
        let done_ref = &done_count;
        let substep_ref = &cur_substep;
        let next_has_ref = &cur_next_step_has;
        let next_id_ref = &cur_next_step_id;

        std::thread::scope(|scope| {
            let _stop_guard = EpochStopGuard(epoch_ref);

            for (bg_idx, (c0, chunk)) in all_chunks.into_iter().enumerate() {
                scope.spawn(move || {
                    let len = chunk.len();
                    let mut local_q = vec![0.0_f64; len * d];
                    let mut local_g = vec![0.0_f64; len * d];
                    let mut sel_scratch = RowMhmcSelectScratch::new(d, l);
                    let tile_lock = &bg_tiles_ref[bg_idx].2;

                    // Epoch 1: initialize step 0 + substep 1 drift + transpose into `tile_lock`.
                    let mut last_ep = wait_while_eq(epoch_ref, 0);
                    if last_ep == usize::MAX {
                        return;
                    }
                    for (i, ch) in chunk.iter_mut().enumerate() {
                        let cq = &mut local_q[i * d..(i + 1) * d];
                        ch.begin_step(
                            step0_id,
                            d,
                            l,
                            h,
                            inv_mass_ref,
                            sqrt_mass_ref,
                            phase_key,
                            cq,
                        );
                    }
                    {
                        let mut tile_soa = tile_lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        transpose_aos_to_tile_soa(&local_q, d, len, &mut tile_soa);
                    }
                    done_ref.fetch_add(1, Ordering::Release);

                    // Subsequent epochs: read `(grad_tmp, lp_tmp)` directly without copying,
                    // complete substep `s`, and prepare the next substep/step.
                    loop {
                        let ep = wait_while_eq(epoch_ref, last_ep);
                        if ep == usize::MAX {
                            return;
                        }
                        last_ep = ep;
                        let s = substep_ref.load(Ordering::Relaxed);
                        let has_next = next_has_ref.load(Ordering::Relaxed) != 0;
                        let next_id = next_id_ref.load(Ordering::Relaxed);

                        {
                            let oracle = oracle_ref
                                .read()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let (ref g_buf, ref lp_buf) = *oracle;
                            transpose_soa_slice_to_aos(g_buf, c0, len, &mut local_g);
                            for (i, ch) in chunk.iter_mut().enumerate() {
                                let cq = &mut local_q[i * d..(i + 1) * d];
                                let gs = &local_g[i * d..(i + 1) * d];
                                ch.finish_substep(s, d, l, h, inv_mass_ref, lp_buf[c0 + i], cq, gs);
                                if s + 1 < l {
                                    ch.prepare_substep(s + 1, d, l, h, inv_mass_ref, cq);
                                } else {
                                    ch.finish_step_and_select(d, l, eta, &mut sel_scratch);
                                    if has_next {
                                        ch.begin_step(
                                            next_id,
                                            d,
                                            l,
                                            h,
                                            inv_mass_ref,
                                            sqrt_mass_ref,
                                            phase_key,
                                            cq,
                                        );
                                    }
                                }
                            }
                        }
                        if s + 1 < l || has_next {
                            let mut tile_soa = tile_lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            transpose_aos_to_tile_soa(&local_q, d, len, &mut tile_soa);
                        }
                        done_ref.fetch_add(1, Ordering::Release);
                    }
                });
            }

            // Worker 0 (calling thread): drives lockstep oracle calls and processes chunk 0.
            let w0_len = w0_chains.len();
            let mut w0_q = vec![0.0_f64; w0_len * d];
            let mut w0_g = vec![0.0_f64; w0_len * d];
            let mut w0_tile_soa = vec![0.0_f64; d * w0_len];
            let mut w0_sel_scratch = RowMhmcSelectScratch::new(d, l);
            let mut locked_tiles: Vec<(usize, usize, std::sync::MutexGuard<'_, Vec<f64>>)> =
                Vec::with_capacity(bg_workers);

            // Launch epoch 1 (step 0 init).
            done_ref.store(0, Ordering::Relaxed);
            epoch_ref.store(1, Ordering::Release);
            for (i, ch) in w0_chains.iter_mut().enumerate() {
                let cq = &mut w0_q[i * d..(i + 1) * d];
                ch.begin_step(
                    step0_id,
                    d,
                    l,
                    h,
                    inv_mass_ref,
                    sqrt_mass_ref,
                    phase_key,
                    cq,
                );
            }
            transpose_aos_to_tile_soa(&w0_q, d, w0_len, &mut w0_tile_soa);
            wait_until_eq(done_ref, bg_workers);

            let mut next_ep = 2_usize;
            for step in 0..cfg.n_steps {
                let next_step_id = if step + 1 < cfg.n_steps {
                    Some(cfg.step_offset.wrapping_add((step + 1) as u64))
                } else {
                    None
                };

                for s in 1..l {
                    // Assemble lockstep `cur_q` in `coord`-outer unit-stride order (zero alloc, zero 4KB aliasing).
                    locked_tiles.clear();
                    for (c0, len, lock) in bg_tiles_ref {
                        locked_tiles.push((
                            *c0,
                            *len,
                            lock.lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                        ));
                    }
                    for coord in 0..d {
                        let dst = cur_q.coord_slice_mut(coord);
                        dst[w0_c0..w0_c0 + w0_len]
                            .copy_from_slice(&w0_tile_soa[coord * w0_len..(coord + 1) * w0_len]);
                        for (c0, len, tile) in &locked_tiles {
                            dst[*c0..*c0 + *len]
                                .copy_from_slice(&tile[coord * *len..(coord + 1) * *len]);
                        }
                    }
                    locked_tiles.clear();

                    // Lockstep batched oracle call (`n_active == c_count`) directly into `oracle_out`.
                    {
                        let mut oracle = oracle_ref
                            .write()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let (ref mut g_buf, ref mut lp_buf) = *oracle;
                        target.eval_grad_batch_soa(&cur_q, c_count, lp_buf, g_buf);
                    }
                    batch_eval_calls += 1;

                    // Release background workers for substep `s`.
                    substep_ref.store(s, Ordering::Relaxed);
                    match next_step_id {
                        Some(nid) => {
                            next_has_ref.store(1, Ordering::Relaxed);
                            next_id_ref.store(nid, Ordering::Relaxed);
                        }
                        None => {
                            next_has_ref.store(0, Ordering::Relaxed);
                        }
                    }
                    done_ref.store(0, Ordering::Relaxed);
                    epoch_ref.store(next_ep, Ordering::Release);
                    next_ep += 1;

                    // Worker 0 processes chunk 0 concurrently with background workers.
                    {
                        let oracle = oracle_ref
                            .read()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let (ref g_buf, ref lp_buf) = *oracle;
                        transpose_soa_slice_to_aos(g_buf, w0_c0, w0_len, &mut w0_g);
                        for (i, ch) in w0_chains.iter_mut().enumerate() {
                            let cq = &mut w0_q[i * d..(i + 1) * d];
                            let gs = &w0_g[i * d..(i + 1) * d];
                            ch.finish_substep(s, d, l, h, inv_mass_ref, lp_buf[w0_c0 + i], cq, gs);
                            if s + 1 < l {
                                ch.prepare_substep(s + 1, d, l, h, inv_mass_ref, cq);
                            } else {
                                ch.finish_step_and_select(d, l, eta, &mut w0_sel_scratch);
                                if let Some(nid) = next_step_id {
                                    ch.begin_step(
                                        nid,
                                        d,
                                        l,
                                        h,
                                        inv_mass_ref,
                                        sqrt_mass_ref,
                                        phase_key,
                                        cq,
                                    );
                                }
                            }
                        }
                    }
                    if s + 1 < l || next_step_id.is_some() {
                        transpose_aos_to_tile_soa(&w0_q, d, w0_len, &mut w0_tile_soa);
                    }

                    wait_until_eq(done_ref, bg_workers);
                }
            }
            // `_stop_guard` drops here, signaling `epoch = usize::MAX` to exit workers cleanly.
        });
    }

    // Write final `(q, p)` back to caller's SoA buffers and collect chains in exact order `0..C`.
    for coord in 0..d {
        let q_dst = q.coord_slice_mut(coord);
        let p_dst = p.coord_slice_mut(coord);
        for (c, ch) in chain_states.iter().enumerate() {
            q_dst[c] = ch.q0[coord];
            p_dst[c] = ch.p_out[coord];
        }
    }

    let mut chains = Vec::with_capacity(c_count);
    let mut total_moves: u64 = 0;
    for ch in chain_states {
        total_moves += ch.total_moves;
        chains.push(ch.draws);
    }

    let denom = (c_count * cfg.n_steps) as f64;
    Ok(RowMhmcSoaOutput {
        chains,
        move_rate: if denom > 0.0 {
            total_moves as f64 / denom
        } else {
            0.0
        },
        batch_eval_calls,
    })
}
