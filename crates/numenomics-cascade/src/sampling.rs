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
    /// Lean-backed 1D piecewise squeeze rejection proposals (disjoint from `BackSample`).
    SqueezeRejection1D = 10,
    /// Analytical conditional location `mu | tau, y` back-sampling for collapsed cores.
    CollapsedCoreMu = 11,
    /// Opt-in `Spin+(D, 1)` stereographic conformal MAMS transitions (`H2b`).
    StereographicMams = 12,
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

/// Residual resampling of `m` ancestor indices from normalized weights `w` (Liu & Chen 1998).
///
/// Particle `i` first gets `floor(m w_i)` deterministic copies; the remaining
/// `R = m - sum_i floor(m w_i)` ancestors are drawn by [`systematic_resample`] from the
/// normalized residuals `m w_i - floor(m w_i)`. Offspring counts stay unbiased
/// (`E[N_i] = m w_i`, pudding `Phase3SMCAndResampling.resampling_unbiased_expectation`)
/// while their variance never exceeds multinomial resampling's (pudding
/// `Cascade.residual_resampling_variance_le_multinomial`); when every `m w_i` is
/// an integer the result is deterministic and `rng` is not advanced. Indices are returned
/// in ascending order, like [`systematic_resample`].
pub fn residual_resample(rng: &mut Substream, w: &[f64], m: usize) -> Vec<usize> {
    if w.is_empty() || m == 0 {
        return Vec::new();
    }
    let mf = m as f64;
    let mut counts = Vec::with_capacity(w.len());
    let mut residual = Vec::with_capacity(w.len());
    for &wi in w {
        // `max` maps NaN to zero weight; `min` keeps rounding of `m w_i` inside `[0, m]`.
        let mw = (mf * wi).max(0.0).min(mf);
        let k = mw.floor();
        counts.push(k as usize);
        residual.push(mw - k);
    }
    let r = m.saturating_sub(counts.iter().sum());
    if r > 0 {
        let total: f64 = residual.iter().sum();
        let extra = if total > 0.0 {
            let normalized: Vec<f64> = residual.iter().map(|x| x / total).collect();
            systematic_resample(rng, &normalized, r)
        } else {
            // Sub-normalized `w` with integral `m w_i`: spread the shortfall by `w` itself.
            systematic_resample(rng, w, r)
        };
        for i in extra {
            counts[i] += 1;
        }
    }
    let mut out: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(i, &c)| std::iter::repeat_n(i, c))
        .collect();
    // Super-normalized `w` can only over-allocate the deterministic copies.
    out.truncate(m);
    out
}

/// Fill `out` with `N(0, I)` draws.
pub fn std_normal_vec(rng: &mut Substream, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    rng.fill_normal_f64(&mut v);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resample_stream(rep: u64) -> Substream {
        stream(11, PhaseDomain::Production, rep, StreamTag::Resample, 0)
    }

    fn offspring_counts(idx: &[usize], n: usize) -> Vec<f64> {
        let mut c = vec![0.0; n];
        for &i in idx {
            c[i] += 1.0;
        }
        c
    }

    #[test]
    fn residual_resample_is_exact_on_integer_allocations() {
        let w = [0.25, 0.5, 0.125, 0.125];
        for rep in 0..8 {
            let mut rng = resample_stream(rep);
            assert_eq!(
                residual_resample(&mut rng, &w, 8),
                vec![0, 0, 1, 1, 1, 1, 2, 3]
            );
            // No residual left to draw: the substream is untouched.
            let mut fresh = resample_stream(rep);
            assert_eq!(rng.uniform_f64().to_bits(), fresh.uniform_f64().to_bits());
        }
        assert_eq!(
            residual_resample(&mut resample_stream(0), &w, 0),
            Vec::<usize>::new()
        );
        assert_eq!(
            residual_resample(&mut resample_stream(0), &[], 4),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn residual_resample_is_unbiased_with_lower_variance_than_multinomial() {
        let w = [0.37, 0.05, 0.21, 0.29, 0.08];
        let m = 7;
        let reps = 20_000;
        let mut res_counts = vec![Vec::with_capacity(reps); w.len()];
        let mut mult_counts = vec![Vec::with_capacity(reps); w.len()];
        for rep in 0..reps {
            let mut rng = resample_stream(rep as u64);
            let idx = residual_resample(&mut rng, &w, m);
            assert_eq!(idx.len(), m);
            assert!(idx.windows(2).all(|p| p[0] <= p[1]), "ascending ancestors");
            let mult: Vec<usize> = (0..m).map(|_| categorical(&mut rng, &w)).collect();
            for (i, (rc, mc)) in offspring_counts(&idx, w.len())
                .into_iter()
                .zip(offspring_counts(&mult, w.len()))
                .enumerate()
            {
                res_counts[i].push(rc);
                mult_counts[i].push(mc);
            }
        }
        let (mut var_res, mut var_mult) = (0.0, 0.0);
        for (i, &wi) in w.iter().enumerate() {
            let expected = m as f64 * wi;
            // Residual offspring counts take two adjacent values, so Var <= 1/4.
            let tol = 4.0 * (0.25 / reps as f64).sqrt();
            let mean = crate::num::mean(&res_counts[i]);
            assert!(
                (mean - expected).abs() < tol,
                "E[N_{i}] = {mean} vs {expected}"
            );
            let v = crate::num::variance(&res_counts[i]);
            assert!(
                v <= expected * (1.0 - wi),
                "Var[N_{i}] = {v} above multinomial"
            );
            var_res += v;
            var_mult += crate::num::variance(&mult_counts[i]);
        }
        assert!(
            2.0 * var_res < var_mult,
            "residual {var_res} vs multinomial {var_mult}"
        );
    }
}
