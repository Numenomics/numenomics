//! Deterministic random variate generation on `Philox-4x32-10` substreams.
//!
//! Every draw is addressed by `(seed, phase, lane, step)`; callers never share a stream
//! across parallel tasks, so results are independent of thread count.

use numenomics_core::rng::{PhaseDomain, Substream};

/// Logical stream identifiers (mixed into the `step` word so engines never collide).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum StreamTag {
    /// Reference / proposal draws.
    Proposal = 1,
    /// MCMC transitions.
    Kernel = 2,
    /// Resampling.
    Resample = 3,
    /// Coupled pairs.
    Coupled = 4,
    /// Discrete (ordinal / categorical) moves.
    Discrete = 5,
    /// Block conditional SIR.
    Csir = 6,
    /// Back-sampling of eliminated blocks.
    BackSample = 7,
    /// Pathfinder / fitting.
    Fit = 8,
    /// Islands.
    Island = 9,
}

/// Build the substream for `(seed, phase, lane, tag, step)`.
pub fn stream(seed: u64, phase: PhaseDomain, lane: u64, tag: StreamTag, step: u64) -> Substream {
    // Lane in the 32-bit chain word, (tag, step) folded into the 64-bit step word.
    let chain = (lane ^ (lane >> 32)) as u32;
    let lane_hi = (lane >> 32) << 48;
    Substream::new(
        seed,
        phase,
        chain,
        ((tag as u64) << 56) ^ lane_hi ^ (step & 0x0000_FFFF_FFFF_FFFF),
    )
}

/// `Gamma(shape, 1)` variate (Marsaglia & Tsang 2000; boost for `shape < 1`).
pub fn gamma(rng: &mut Substream, shape: f64) -> f64 {
    if !(shape > 0.0) {
        return f64::NAN;
    }
    if shape < 1.0 {
        let u = rng.uniform_f64();
        return gamma(rng, shape + 1.0) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let u = rng.uniform_f64();
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

/// `Dirichlet(alpha)` variate.
pub fn dirichlet(rng: &mut Substream, alpha: &[f64]) -> Vec<f64> {
    let g: Vec<f64> = alpha.iter().map(|&a| gamma(rng, a)).collect();
    let s: f64 = g.iter().sum();
    g.iter().map(|x| x / s).collect()
}

/// Draw `u ~ chi^2_nu / nu` (the Student-t mixing variable).
pub fn chi2_over_nu(rng: &mut Substream, nu: f64) -> f64 {
    2.0 * gamma(rng, nu / 2.0) / nu
}

/// Categorical draw from (unnormalized, non-negative) weights.
pub fn categorical(rng: &mut Substream, w: &[f64]) -> usize {
    let total: f64 = w.iter().sum();
    let mut u = rng.uniform_f64() * total;
    for (i, &wi) in w.iter().enumerate() {
        if u < wi {
            return i;
        }
        u -= wi;
    }
    w.iter().rposition(|&x| x > 0.0).unwrap_or(0)
}

/// Systematic resampling of `m` ancestor indices from normalized weights `w`.
pub fn systematic_resample(rng: &mut Substream, w: &[f64], m: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(m);
    if w.is_empty() || m == 0 {
        return out;
    }
    let u0 = rng.uniform_f64_half_open() / m as f64;
    let mut cum = 0.0;
    let mut i = 0;
    for k in 0..m {
        let u = u0 + k as f64 / m as f64;
        while i + 1 < w.len() && cum + w[i] <= u {
            cum += w[i];
            i += 1;
        }
        out.push(i);
    }
    out
}

/// Fill `out` with `N(0, I)` draws.
pub fn std_normal_vec(rng: &mut Substream, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    rng.fill_normal_f64(&mut v);
    v
}
