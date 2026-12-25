//! Marginal likelihood of hidden Markov chains and its gradient, by one forward and one
//! backward sweep.
//!
//! A [`Bundle`] holds up to [`MAX_LANES`] chains side by side, one per vector lane. The sweeps work
//! on probabilities and rescale at every step, so a step costs `k^2` multiplications instead of
//! `k^2` exponentials. That is exact as long as nothing underflows. The forward sweep checks a
//! condition under which nothing can: every factor is a true zero or lies in a range whose
//! products are normal numbers ([`LN_MATRIX`], [`LN_EMISSION`], [`P_MIN`]). If it fails, the
//! bundle is evaluated by the usual recursion on logarithms instead.

// The helpers must inline into each `#[target_feature]` build, or they are not vectorized for it.
#![allow(clippy::inline_always, clippy::many_single_char_names)]

mod emission;

pub use emission::{Emissions, Form};

use crate::vmath::{exp_loop, exp_one, ln_one, madd};

/// Most chains that run side by side.
pub const MAX_LANES: usize = 8;

/// Largest magnitude of a finite log transition weight in the scaled sweep, below `100 ln 2`.
const LN_MATRIX: f64 = 69.0;
/// Smallest finite log emission in the scaled sweep, relative to the likeliest state; above
/// `-300 ln 2`.
const LN_EMISSION: f64 = -207.0;
/// `2^-300`, the smallest nonzero forward probability in the scaled sweep.
const P_MIN: f64 = f64::from_bits((1023 - 300) << 52);

/// Shape of a bundle of chains with the same number of states.
///
/// The arguments are log weights, stored as `[index][lane]` with the lane last: the first forward
/// variable `init[i]`, the transitions `a[m][i][j]` from state `i` to state `j` of each distinct
/// matrix `m`, and the emissions `e[t][j]` after transition `t`. The output is, for each lane,
/// `ln sum_i alpha_T[i]` with `alpha_0 = exp(init)` and
/// `alpha_(t+1)[j] = exp(e[t][j]) sum_i alpha_t[i] exp(a[matrix[t]][i][j])`.
#[derive(Clone, Debug, PartialEq)]
pub struct Bundle {
    states: usize,
    matrices: usize,
    /// Matrix of each transition.
    matrix: Vec<u32>,
    /// First transition of each lane, which is 0 for the longest. Earlier arguments of a lane are
    /// not used and have to be zero.
    start: Vec<usize>,
    /// Largest entry of `start`; zero when every lane runs from step 0.
    last_start: usize,
    /// If known, the emissions follow from these parameters, which then are the last arguments.
    emissions: Option<Emissions>,
}

impl Bundle {
    /// Describe a bundle; `start` has one entry per lane.
    ///
    /// # Panics
    /// Panics unless there are 1, 2, 4 or 8 lanes, at least one state and one transition, and
    /// some lane starts at 0 and all of them before the last transition. The `emissions` need one
    /// row per transition of one entry per state and lane.
    #[must_use]
    pub fn new(
        states: usize,
        matrix: Vec<u32>,
        start: Vec<usize>,
        emissions: Option<Emissions>,
    ) -> Self {
        assert!(states > 0 && !matrix.is_empty());
        assert!(matches!(start.len(), 1 | 2 | 4 | MAX_LANES));
        assert!(start.contains(&0) && start.iter().all(|&s| s < matrix.len()));
        let shape = (matrix.len(), states * start.len());
        assert!(emissions.as_ref().is_none_or(|e| e.shape() == shape));
        let last_start = start.iter().copied().max().unwrap_or(0);
        Self {
            states,
            emissions,
            matrices: matrix.iter().max().map_or(0, |&m| m as usize + 1),
            matrix,
            start,
            last_start,
        }
    }

    /// Number of chains, and of outputs.
    #[must_use]
    pub const fn lanes(&self) -> usize {
        self.start.len()
    }

    /// Number of arguments.
    #[must_use]
    pub const fn n_in(&self) -> usize {
        let emissions = match &self.emissions {
            Some(e) => e.n_in(),
            None => self.n_emissions(),
        };
        self.n_weights() + emissions
    }

    /// Number of first and transition weights.
    const fn n_weights(&self) -> usize {
        self.lanes() * self.states * (1 + self.matrices * self.states)
    }

    const fn n_emissions(&self) -> usize {
        self.lanes() * self.states * self.matrix.len()
    }

    /// Length of the buffers of the sweeps.
    const fn n_sweep(&self) -> usize {
        let (k, t) = (self.states, self.matrix.len());
        self.lanes() * (k * (t + 1) + 2 * self.matrices * k * k + k * t + (t + 1) + 2 * k)
    }

    /// Length of the buffer that carries intermediate results from [`Self::forward`] to
    /// [`Self::vjp`].
    #[must_use]
    pub const fn n_work(&self) -> usize {
        let emissions = match &self.emissions {
            Some(e) => 2 * self.n_emissions() + e.n_work(),
            None => 0,
        };
        1 + self.n_sweep() + emissions
    }

    /// Log-likelihood of each lane.
    ///
    /// # Panics
    /// Panics if a slice has the wrong length.
    pub fn forward(&self, x: &[f64], out: &mut [f64], work: &mut [f64]) {
        assert!(x.len() == self.n_in() && out.len() == self.lanes() && work.len() == self.n_work());
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn wide(b: &Bundle, x: &[f64], out: &mut [f64], work: &mut [f64]) {
                b.forward_with::<true>(x, out, work);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA were just detected on this CPU.
                unsafe { wide(self, x, out, work) };
                return;
            }
        }
        self.forward_with::<false>(x, out, work);
    }

    /// Add the vector-Jacobian product with `g_out` to `g_in`, at the arguments and work buffer
    /// of the last [`Self::forward`].
    ///
    /// # Panics
    /// Panics if a slice has the wrong length.
    pub fn vjp(&self, x: &[f64], work: &mut [f64], g_out: &[f64], g_in: &mut [f64]) {
        assert!(x.len() == self.n_in() && g_in.len() == x.len());
        assert!(g_out.len() == self.lanes() && work.len() == self.n_work());
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn wide(b: &Bundle, x: &[f64], work: &mut [f64], g_out: &[f64], g_in: &mut [f64]) {
                b.vjp_with::<true>(x, work, g_out, g_in);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA were just detected on this CPU.
                unsafe { wide(self, x, work, g_out, g_in) };
                return;
            }
        }
        self.vjp_with::<false>(x, work, g_out, g_in);
    }

    #[inline(always)]
    fn forward_with<const FMA: bool>(&self, x: &[f64], out: &mut [f64], work: &mut [f64]) {
        let (x, rest) = x.split_at(self.n_weights());
        let (sweep, work) = work.split_at_mut(1 + self.n_sweep());
        let e = if let Some(emissions) = &self.emissions {
            let (e, work) = work.split_at_mut(self.n_emissions());
            emissions.forward::<FMA>(rest, e, &mut work[self.n_emissions()..]);
            // Idle lanes must not add to the total.
            let lanes = self.lanes();
            for (l, &start) in self.start.iter().enumerate().filter(|s| *s.1 > 0) {
                (0..start * self.states).for_each(|i| e[i * lanes + l] = 0.0);
            }
            &*e
        } else {
            rest
        };
        match self.lanes() {
            1 => self.forward_lanes::<FMA, 1>(x, e, out, sweep),
            2 => self.forward_lanes::<FMA, 2>(x, e, out, sweep),
            4 => self.forward_lanes::<FMA, 4>(x, e, out, sweep),
            _ => self.forward_lanes::<FMA, MAX_LANES>(x, e, out, sweep),
        }
    }

    #[inline(always)]
    fn forward_lanes<const FMA: bool, const L: usize>(
        &self,
        x: &[f64],
        e: &[f64],
        out: &mut [f64],
        work: &mut [f64],
    ) {
        let (args, mut w) = (self.args::<L>(x, e), self.work::<L>(&mut work[1..]));
        // Const-generic small-K paths keep `p` in registers across time steps.
        let scaled = match self.states {
            2 => self.scaled_forward_k::<FMA, L, 2>(args, &mut w, out),
            3 => self.scaled_forward_k::<FMA, L, 3>(args, &mut w, out),
            4 => self.scaled_forward_k::<FMA, L, 4>(args, &mut w, out),
            k => self.scaled_forward::<FMA, L>(k, args, &mut w, out),
        };
        if !scaled {
            self.log_forward::<FMA, L>(args, &mut w, out);
        }
        work[0] = f64::from(u8::from(scaled));
    }

    #[inline(always)]
    fn vjp_with<const FMA: bool>(
        &self,
        x: &[f64],
        work: &mut [f64],
        g_out: &[f64],
        g_in: &mut [f64],
    ) {
        let (x, rest) = x.split_at(self.n_weights());
        let (g_in, g_rest) = g_in.split_at_mut(self.n_weights());
        let (sweep, work) = work.split_at_mut(1 + self.n_sweep());
        if let Some(emissions) = &self.emissions {
            let (e, work) = work.split_at_mut(self.n_emissions());
            let (g_e, work) = work.split_at_mut(self.n_emissions());
            self.sweep_back::<FMA, true>((x, e), sweep, g_out, (g_in, g_e));
            emissions.vjp::<FMA>(rest, work, g_e, g_rest);
        } else {
            self.sweep_back::<FMA, false>((x, rest), sweep, g_out, (g_in, g_rest));
        }
    }

    #[inline(always)]
    fn sweep_back<const FMA: bool, const OVERWRITE_E: bool>(
        &self,
        x: (&[f64], &[f64]),
        work: &mut [f64],
        g_out: &[f64],
        g_in: (&mut [f64], &mut [f64]),
    ) {
        match self.lanes() {
            1 => self.vjp_lanes::<FMA, OVERWRITE_E, 1>(x, work, g_out, g_in),
            2 => self.vjp_lanes::<FMA, OVERWRITE_E, 2>(x, work, g_out, g_in),
            4 => self.vjp_lanes::<FMA, OVERWRITE_E, 4>(x, work, g_out, g_in),
            _ => self.vjp_lanes::<FMA, OVERWRITE_E, MAX_LANES>(x, work, g_out, g_in),
        }
    }

    #[inline(always)]
    fn vjp_lanes<const FMA: bool, const OVERWRITE_E: bool, const L: usize>(
        &self,
        (x, e): (&[f64], &[f64]),
        work: &mut [f64],
        g_out: &[f64],
        (g_in, g_e): (&mut [f64], &mut [f64]),
    ) {
        let scaled = work[0] != 0.0;
        let mut w = self.work::<L>(&mut work[1..]);
        let (init, a) = g_in.as_chunks_mut::<L>().0.split_at_mut(self.states);
        let mut g = ArgsMut {
            init,
            a,
            e: g_e.as_chunks_mut::<L>().0,
        };
        if !scaled {
            if OVERWRITE_E {
                g.e.fill([0.0; L]);
            }
            return self.log_vjp::<FMA, L>(self.args::<L>(x, e), &mut w, g_out, &mut g);
        }
        match self.states {
            2 => self.scaled_vjp_k::<FMA, OVERWRITE_E, L, 2>(&mut w, g_out, &mut g),
            3 => self.scaled_vjp_k::<FMA, OVERWRITE_E, L, 3>(&mut w, g_out, &mut g),
            4 => self.scaled_vjp_k::<FMA, OVERWRITE_E, L, 4>(&mut w, g_out, &mut g),
            k => self.scaled_vjp::<FMA, OVERWRITE_E, L>(k, &mut w, g_out, &mut g),
        }
    }

    #[inline(always)]
    fn args<'a, const L: usize>(&self, x: &'a [f64], e: &'a [f64]) -> Args<'a, L> {
        let (init, a) = x.as_chunks::<L>().0.split_at(self.states);
        let e = e.as_chunks::<L>().0;
        Args { init, a, e }
    }

    #[inline(always)]
    fn work<'a, const L: usize>(&self, work: &'a mut [f64]) -> Work<'a, L> {
        let (k, t) = (self.states, self.matrix.len());
        let (p, rest) = work.as_chunks_mut::<L>().0.split_at_mut(k * (t + 1));
        let (a, rest) = rest.split_at_mut(self.matrices * k * k);
        let (pairs, rest) = rest.split_at_mut(self.matrices * k * k);
        let (b, rest) = rest.split_at_mut(k * t);
        let (s, rest) = rest.split_at_mut(t + 1);
        let (w, c) = rest.split_at_mut(k);
        Work {
            p,
            a,
            pairs,
            b,
            s,
            w,
            c,
        }
    }

    /// Position of the matrix of transition `t`.
    #[inline(always)]
    fn matrix_at(&self, t: usize, k: usize) -> core::ops::Range<usize> {
        let m = self.matrix[t] as usize * k * k;
        m..m + k * k
    }

    /// Lanes whose first transition is `t`.
    #[inline(always)]
    fn starting(&self, t: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.start.len()).filter(move |&l| self.start[l] == t)
    }

    /// Const-generic small-`K` specialization of [`Self::scaled_forward`]. Keeps `p` in local
    /// registers across time steps and hoists the transition matrix when time-homogeneous.
    #[inline(always)]
    fn scaled_forward_k<const FMA: bool, const L: usize, const K: usize>(
        &self,
        x: Args<L>,
        work: &mut Work<L>,
        out: &mut [f64],
    ) -> bool {
        let steps = self.matrix.len();
        let mut bad = [0_u64; L];
        for a in x.a {
            for l in 0..L {
                bad[l] |= flag_unless(a[l].abs() <= LN_MATRIX, a[l] == f64::NEG_INFINITY);
            }
        }
        let mut total = [0.0; L];
        for (e, b) in
            x.e.as_chunks::<K>()
                .0
                .iter()
                .zip(work.b.as_chunks_mut::<K>().0.iter_mut())
        {
            below_max(e, b, &mut total, &mut bad);
        }
        let mut first = [[0.0; L]; K];
        let mut top = [0.0; L];
        below_max(x.init, &mut first, &mut top, &mut bad);
        if bad != [0; L] {
            return false;
        }
        exp_loop::<FMA>(x.a.as_flattened(), work.a.as_flattened_mut());
        exp_in_place::<FMA>(work.b.as_flattened_mut());
        exp_in_place::<FMA>(first.as_flattened_mut());
        for l in 0..L {
            total[l] += top[l];
        }

        let single_matrix = self.matrices == 1;
        let a_only = &work.a[..K * K];
        let mut p = first;
        let mut scale = LogProduct::<L>::new();
        for t in 0..steps {
            if t > 0 && t <= self.last_start {
                for l in self.starting(t) {
                    for i in 0..K {
                        p[i][l] = first[i][l];
                    }
                    scale.reset(l);
                }
            }
            work.p[t * K..(t + 1) * K].copy_from_slice(&p);
            let a = if single_matrix {
                a_only
            } else {
                &work.a[self.matrix_at(t, K)]
            };
            let b = &work.b[t * K..(t + 1) * K];
            let n = sum(&p);
            let s = n.map(|n| 1.0 / n);
            work.s[t] = s;
            scale.push(n);
            if t % 512 == 511 {
                scale.carry();
            }
            let mut next = [[0.0; L]; K];
            for j in 0..K {
                let mut q = [0.0; L];
                for i in 0..K {
                    let aij = &a[i * K + j];
                    for l in 0..L {
                        q[l] = madd::<FMA>(p[i][l], aij[l], q[l]);
                    }
                }
                for l in 0..L {
                    let v = (q[l] * b[j][l]) * s[l];
                    // Also catches NaN.
                    bad[l] |= flag_unless(v >= P_MIN, v == 0.0);
                    next[j][l] = v;
                }
            }
            p = next;
        }
        work.p[steps * K..(steps + 1) * K].copy_from_slice(&p);
        let n = sum(&p);
        for l in 0..L {
            bad[l] |= flag_unless(n[l] >= P_MIN, false);
        }
        if bad != [0; L] {
            return false;
        }
        work.s[steps] = n.map(|n| 1.0 / n);
        scale.push(n);
        for ((o, l), t) in out.iter_mut().zip(scale.ln::<FMA>()).zip(total) {
            *o = l + t;
        }
        true
    }

    /// Returns `false`, with `out` undefined, if something might underflow.
    ///
    /// With `n_t = sum_i p_t[i]`, the recursion is
    /// `p_(t+1)[j] = b_t[j] / n_t * sum_i p_t[i] a[i][j]`, so that
    /// `alpha_t = p_t n_0 .. n_(t-1)` up to the maxima taken out of the emissions. Dividing by
    /// the sum of the step before lets the CPU compute it next to the matrix product.
    #[inline(always)]
    fn scaled_forward<const FMA: bool, const L: usize>(
        &self,
        k: usize,
        x: Args<L>,
        work: &mut Work<L>,
        out: &mut [f64],
    ) -> bool {
        let steps = self.matrix.len();
        let mut bad = [0_u64; L];
        for a in x.a {
            for l in 0..L {
                bad[l] |= flag_unless(a[l].abs() <= LN_MATRIX, a[l] == f64::NEG_INFINITY);
            }
        }
        // The maxima over the states go straight into the total.
        let mut total = [0.0; L];
        for (e, b) in x.e.chunks_exact(k).zip(work.b.chunks_exact_mut(k)) {
            below_max(e, b, &mut total, &mut bad);
        }
        let (first, mut top) = (&mut *work.w, [0.0; L]);
        below_max(x.init, first, &mut top, &mut bad);
        if bad != [0; L] {
            return false;
        }
        exp_loop::<FMA>(x.a.as_flattened(), work.a.as_flattened_mut());
        // Two plain loops, so that both vectorize.
        exp_in_place::<FMA>(work.b.as_flattened_mut());
        exp_in_place::<FMA>(first.as_flattened_mut());
        for l in 0..L {
            total[l] += top[l];
        }

        let single_matrix = self.matrices == 1;
        let a_only = &work.a[..k * k];
        let mut scale = LogProduct::<L>::new();
        for t in 0..steps {
            let (p, next) = work.p[t * k..(t + 2) * k].split_at_mut(k);
            if t == 0 {
                // Lanes that start later run idle until then.
                p.copy_from_slice(first);
            } else if t <= self.last_start {
                for l in self.starting(t) {
                    (0..k).for_each(|i| p[i][l] = first[i][l]);
                    scale.reset(l);
                }
            }
            let a = if single_matrix {
                a_only
            } else {
                &work.a[self.matrix_at(t, k)]
            };
            let b = &work.b[t * k..(t + 1) * k];
            let n = sum(p);
            let s = n.map(|n| 1.0 / n);
            work.s[t] = s;
            scale.push(n);
            if t % 512 == 511 {
                scale.carry();
            }
            if L == 1 {
                // For a single lane, outer `i` / inner `j` keeps `a[i * k + j]` and `next[j]`
                // unit-stride contiguous so the inner loop auto-vectorizes across `j`.
                let next_f = next.as_flattened_mut();
                next_f.fill(0.0);
                for (pi, a_row) in p.iter().zip(a.chunks_exact(k)) {
                    let pil = pi[0];
                    for (q, &aij) in next_f.iter_mut().zip(a_row.as_flattened()) {
                        *q = madd::<FMA>(pil, aij, *q);
                    }
                }
                let s0 = s[0];
                for (q, bj) in next_f.iter_mut().zip(b.as_flattened()) {
                    let v = (*q * *bj) * s0;
                    bad[0] |= flag_unless(v >= P_MIN, v == 0.0);
                    *q = v;
                }
            } else {
                // For multiple lanes, outer `j` / inner `i` keeps the vector accumulator `q`
                // in registers across `i = 0..k` without reloading `next[j]`.
                for j in 0..k {
                    let mut q = [0.0; L];
                    for i in 0..k {
                        let (pi, aij) = (&p[i], &a[i * k + j]);
                        for l in 0..L {
                            q[l] = madd::<FMA>(pi[l], aij[l], q[l]);
                        }
                    }
                    for l in 0..L {
                        let v = (q[l] * b[j][l]) * s[l];
                        // Also catches NaN.
                        bad[l] |= flag_unless(v >= P_MIN, v == 0.0);
                        q[l] = v;
                    }
                    next[j] = q;
                }
            }
        }
        let n = sum(&work.p[steps * k..]);
        for l in 0..L {
            bad[l] |= flag_unless(n[l] >= P_MIN, false);
        }
        if bad != [0; L] {
            return false;
        }
        work.s[steps] = n.map(|n| 1.0 / n);
        scale.push(n);
        for ((o, l), t) in out.iter_mut().zip(scale.ln::<FMA>()).zip(total) {
            *o = l + t;
        }
        true
    }

    /// Const-generic small-`K` specialization of [`Self::scaled_vjp`].
    #[inline(always)]
    fn scaled_vjp_k<const FMA: bool, const OVERWRITE_E: bool, const L: usize, const K: usize>(
        &self,
        work: &mut Work<L>,
        g_out: &[f64],
        g: &mut ArgsMut<L>,
    ) {
        let steps = self.matrix.len();
        let last = &work.s[steps];
        let mut w = [core::array::from_fn(|l| g_out[l] * last[l]); K];
        if self.matrices == 1 {
            let a = &work.a[..K * K];
            let mut pairs = [[0.0; L]; 16];
            for t in (0..steps).rev() {
                let (p, next) = work.p[t * K..(t + 2) * K].split_at(K);
                let (b, s) = (&work.b[t * K..(t + 1) * K], &work.s[t]);
                let ge = &mut g.e[t * K..(t + 1) * K];
                let mut c = [[0.0; L]; K];
                for j in 0..K {
                    for l in 0..L {
                        ge[j][l] = if OVERWRITE_E {
                            next[j][l] * w[j][l]
                        } else {
                            madd::<FMA>(next[j][l], w[j][l], ge[j][l])
                        };
                        let cj = b[j][l] * w[j][l] * s[l];
                        c[j][l] = if next[j][l] > 0.0 { cj } else { 0.0 };
                    }
                }
                for i in 0..K {
                    let mut wi = [0.0; L];
                    let pi = p[i];
                    for (j, cj) in c.iter().enumerate() {
                        let ij = i * K + j;
                        let aij = &a[ij];
                        let gij = &mut pairs[ij];
                        for l in 0..L {
                            wi[l] = madd::<FMA>(aij[l], cj[l], wi[l]);
                            gij[l] = madd::<FMA>(pi[l], cj[l], gij[l]);
                        }
                    }
                    w[i] = wi;
                }
                if t <= self.last_start {
                    for l in self.starting(t) {
                        for i in 0..K {
                            g.init[i][l] += p[i][l] * w[i][l];
                            w[i][l] = 0.0;
                        }
                    }
                }
            }
            for ((g, q), a) in g.a.iter_mut().zip(&pairs[..K * K]).zip(a) {
                for l in 0..L {
                    g[l] = madd::<FMA>(q[l], a[l], g[l]);
                }
            }
            return;
        }

        work.pairs.fill([0.0; L]);
        for t in (0..steps).rev() {
            let (p, next) = work.p[t * K..(t + 2) * K].split_at(K);
            let (b, s) = (&work.b[t * K..(t + 1) * K], &work.s[t]);
            let ge = &mut g.e[t * K..(t + 1) * K];
            let mut c = [[0.0; L]; K];
            for j in 0..K {
                for l in 0..L {
                    ge[j][l] = if OVERWRITE_E {
                        next[j][l] * w[j][l]
                    } else {
                        madd::<FMA>(next[j][l], w[j][l], ge[j][l])
                    };
                    let cj = b[j][l] * w[j][l] * s[l];
                    c[j][l] = if next[j][l] > 0.0 { cj } else { 0.0 };
                }
            }
            let at = self.matrix_at(t, K);
            let (a, pairs) = (&work.a[at.clone()], &mut work.pairs[at]);
            for i in 0..K {
                let mut wi = [0.0; L];
                let pi = p[i];
                for (j, cj) in c.iter().enumerate() {
                    let (aij, gij) = (&a[i * K + j], &mut pairs[i * K + j]);
                    for l in 0..L {
                        wi[l] = madd::<FMA>(aij[l], cj[l], wi[l]);
                        gij[l] = madd::<FMA>(pi[l], cj[l], gij[l]);
                    }
                }
                w[i] = wi;
            }
            if t <= self.last_start {
                for l in self.starting(t) {
                    for i in 0..K {
                        g.init[i][l] += p[i][l] * w[i][l];
                        w[i][l] = 0.0;
                    }
                }
            }
        }
        for ((g, q), a) in g.a.iter_mut().zip(&*work.pairs).zip(&*work.a) {
            for l in 0..L {
                g[l] = madd::<FMA>(q[l], a[l], g[l]);
            }
        }
    }

    /// `w_t = d out / d p_t` runs backwards, and `p_t[i] w_t[i]` is the probability of state `i`
    /// given all the data. A state that cannot be reached adds nothing, so its `w` is dropped,
    /// which bounds the others by `1 / P_MIN`.
    #[inline(always)]
    fn scaled_vjp<const FMA: bool, const OVERWRITE_E: bool, const L: usize>(
        &self,
        k: usize,
        work: &mut Work<L>,
        g_out: &[f64],
        g: &mut ArgsMut<L>,
    ) {
        let steps = self.matrix.len();
        let (w, c) = (&mut *work.w, &mut *work.c);
        let last = &work.s[steps];
        w.fill(core::array::from_fn(|l| g_out[l] * last[l]));
        work.pairs.fill([0.0; L]);
        let single_matrix = self.matrices == 1;
        for t in (0..steps).rev() {
            let (p, next) = work.p[t * k..(t + 2) * k].split_at(k);
            let (b, s) = (&work.b[t * k..(t + 1) * k], &work.s[t]);
            let ge = &mut g.e[t * k..(t + 1) * k];
            for j in 0..k {
                for l in 0..L {
                    ge[j][l] = if OVERWRITE_E {
                        next[j][l] * w[j][l]
                    } else {
                        madd::<FMA>(next[j][l], w[j][l], ge[j][l])
                    };
                    let cj = b[j][l] * w[j][l] * s[l];
                    c[j][l] = if next[j][l] > 0.0 { cj } else { 0.0 };
                }
            }
            let at = if single_matrix {
                0..k * k
            } else {
                self.matrix_at(t, k)
            };
            let (a, pairs) = (&work.a[at.clone()], &mut work.pairs[at]);
            if L == 1 {
                let cf = c.as_flattened();
                for ((wi, pi), (a_row, g_row)) in w
                    .iter_mut()
                    .zip(p)
                    .zip(a.chunks_exact(k).zip(pairs.chunks_exact_mut(k)))
                {
                    let mut acc = 0.0;
                    let pil = pi[0];
                    for ((&aij, gij), &cj) in a_row
                        .as_flattened()
                        .iter()
                        .zip(g_row.as_flattened_mut())
                        .zip(cf)
                    {
                        acc = madd::<FMA>(aij, cj, acc);
                        *gij = madd::<FMA>(pil, cj, *gij);
                    }
                    wi[0] = acc;
                }
            } else {
                for ((wi, pi), (a_row, g_row)) in w
                    .iter_mut()
                    .zip(p)
                    .zip(a.chunks_exact(k).zip(pairs.chunks_exact_mut(k)))
                {
                    let mut acc = [0.0; L];
                    for ((aij, gij), cj) in a_row.iter().zip(g_row).zip(&*c) {
                        for l in 0..L {
                            acc[l] = madd::<FMA>(aij[l], cj[l], acc[l]);
                            gij[l] = madd::<FMA>(pi[l], cj[l], gij[l]);
                        }
                    }
                    *wi = acc;
                }
            }
            if t <= self.last_start {
                for l in self.starting(t) {
                    for i in 0..k {
                        g.init[i][l] += p[i][l] * w[i][l];
                        w[i][l] = 0.0;
                    }
                }
            }
        }
        for ((g, q), a) in g.a.iter_mut().zip(&*work.pairs).zip(&*work.a) {
            for l in 0..L {
                g[l] = madd::<FMA>(q[l], a[l], g[l]);
            }
        }
    }

    /// The recursion on logarithms. Leaves `ln alpha_t` in `work.p` and
    /// `ln sum_i alpha_t[i] a[i][j]` in `work.b`.
    #[inline(always)]
    fn log_forward<const FMA: bool, const L: usize>(
        &self,
        x: Args<L>,
        work: &mut Work<L>,
        out: &mut [f64],
    ) {
        let (k, steps) = (self.states, self.matrix.len());
        for t in 0..steps {
            let (p, next) = work.p[t * k..(t + 2) * k].split_at_mut(k);
            for l in self.starting(t) {
                (0..k).for_each(|i| p[i][l] = x.init[i][l]);
            }
            if t == 0 {
                for l in (0..L).filter(|&l| self.start[l] > 0) {
                    (0..k).for_each(|i| p[i][l] = 0.0);
                }
            }
            let a = &x.a[self.matrix_at(t, k)];
            for j in 0..k {
                for i in 0..k {
                    work.c[i] = core::array::from_fn(|l| p[i][l] + a[i * k + j][l]);
                }
                let sum = log_sum_exp::<FMA, L>(work.c);
                work.b[t * k + j] = sum;
                next[j] = core::array::from_fn(|l| sum[l] + x.e[t * k + j][l]);
            }
        }
        out.copy_from_slice(&log_sum_exp::<FMA, L>(&work.p[steps * k..]));
        work.s[steps].copy_from_slice(out);
    }

    #[inline(always)]
    fn log_vjp<const FMA: bool, const L: usize>(
        &self,
        x: Args<L>,
        work: &mut Work<L>,
        g_out: &[f64],
        g: &mut ArgsMut<L>,
    ) {
        let (k, steps) = (self.states, self.matrix.len());
        let (w, c) = (&mut *work.w, &mut *work.c);
        for (w, p) in w.iter_mut().zip(&work.p[steps * k..]) {
            for l in 0..L {
                w[l] = g_out[l] * share::<FMA>(p[l], work.s[steps][l]);
            }
        }
        for t in (0..steps).rev() {
            c.copy_from_slice(w);
            w.fill([0.0; L]);
            let (p, sum) = (&work.p[t * k..], &work.b[t * k..]);
            let at = self.matrix_at(t, k);
            let (a, ga) = (&x.a[at.clone()], &mut g.a[at]);
            for j in 0..k {
                for l in 0..L {
                    g.e[t * k + j][l] += c[j][l];
                }
                for i in 0..k {
                    let ij = i * k + j;
                    for l in 0..L {
                        let q = c[j][l] * share::<FMA>(p[i][l] + a[ij][l], sum[j][l]);
                        ga[ij][l] += q;
                        w[i][l] += q;
                    }
                }
            }
            for l in self.starting(t) {
                for i in 0..k {
                    g.init[i][l] += w[i][l];
                    w[i][l] = 0.0;
                }
            }
        }
    }
}

/// Arguments of a [`Bundle`], see there.
#[derive(Clone, Copy)]
struct Args<'a, const L: usize> {
    init: &'a [[f64; L]],
    a: &'a [[f64; L]],
    e: &'a [[f64; L]],
}

struct ArgsMut<'a, const L: usize> {
    init: &'a mut [[f64; L]],
    a: &'a mut [[f64; L]],
    e: &'a mut [[f64; L]],
}

/// Intermediate results of a [`Bundle`].
struct Work<'a, const L: usize> {
    /// Forward variables `[t][state]`.
    p: &'a mut [[f64; L]],
    /// Transition probabilities, like [`Args::a`].
    a: &'a mut [[f64; L]],
    /// Expected number of uses of each transition, divided by its probability.
    pairs: &'a mut [[f64; L]],
    /// Emission probabilities, like [`Args::e`].
    b: &'a mut [[f64; L]],
    /// Reciprocal sums of the forward variables.
    s: &'a mut [[f64; L]],
    /// Two vectors over the states.
    w: &'a mut [[f64; L]],
    c: &'a mut [[f64; L]],
}

/// Nonzero unless one of the conditions holds. Without a branch, so that it vectorizes.
#[inline(always)]
fn flag_unless(a: bool, b: bool) -> u64 {
    u64::from(!(a | b))
}

/// Write `x` minus its maximum over the states to `out` and add that maximum to `total`.
#[inline(always)]
fn below_max<const L: usize>(
    x: &[[f64; L]],
    out: &mut [[f64; L]],
    total: &mut [f64; L],
    bad: &mut [u64; L],
) {
    let mut top = x[0];
    for v in &x[1..] {
        for l in 0..L {
            top[l] = if v[l] > top[l] { v[l] } else { top[l] };
        }
    }
    for (o, v) in out.iter_mut().zip(x) {
        for l in 0..L {
            let d = v[l] - top[l];
            // Also catches NaN, as when every state is impossible.
            bad[l] |= flag_unless(d >= LN_EMISSION, d == f64::NEG_INFINITY);
            o[l] = d;
        }
    }
    for l in 0..L {
        total[l] += top[l];
    }
}

#[inline(always)]
fn exp_in_place<const FMA: bool>(x: &mut [f64]) {
    for v in x {
        *v = exp_one::<FMA>(*v);
    }
}

#[inline(always)]
fn sum<const L: usize>(x: &[[f64; L]]) -> [f64; L] {
    let mut n = x[0];
    for v in &x[1..] {
        for l in 0..L {
            n[l] += v[l];
        }
    }
    n
}

/// `ln sum_i exp(x[i])`; NaN if an entry is.
#[inline(always)]
fn log_sum_exp<const FMA: bool, const L: usize>(x: &[[f64; L]]) -> [f64; L] {
    let mut top = [f64::NEG_INFINITY; L];
    for v in x {
        for l in 0..L {
            top[l] = if v[l] > top[l] { v[l] } else { top[l] };
        }
    }
    let mut n = [0.0; L];
    for v in x {
        for l in 0..L {
            n[l] += share::<FMA>(v[l], top[l]);
        }
    }
    core::array::from_fn(|l| top[l] + ln_one::<FMA>(n[l]))
}

/// `exp(x - total)`, and 0 for `x = -inf` whatever the total is.
#[inline(always)]
fn share<const FMA: bool>(x: f64, total: f64) -> f64 {
    let e = exp_one::<FMA>(x - total);
    if x == f64::NEG_INFINITY { 0.0 } else { e }
}

/// Logarithm of a product of positive normal numbers, taken once at the end.
struct LogProduct<const L: usize> {
    exponent: [f64; L],
    /// In `[1, 2)` after [`Self::carry`]; each factor since at most doubled it.
    mantissa: [f64; L],
}

impl<const L: usize> LogProduct<L> {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            exponent: [0.0; L],
            mantissa: [1.0; L],
        }
    }

    #[inline(always)]
    fn reset(&mut self, lane: usize) {
        self.exponent[lane] = 0.0;
        self.mantissa[lane] = 1.0;
    }

    #[inline(always)]
    fn push(&mut self, x: [f64; L]) {
        for l in 0..L {
            let (e, m) = split(x[l]);
            self.exponent[l] += e;
            self.mantissa[l] *= m;
        }
    }

    /// Has to be called at least once in 1000 factors.
    #[inline(always)]
    fn carry(&mut self) {
        let m = core::mem::replace(&mut self.mantissa, [1.0; L]);
        self.push(m);
    }

    #[inline(always)]
    fn ln<const FMA: bool>(&self) -> [f64; L] {
        core::array::from_fn(|l| {
            self.exponent[l] * core::f64::consts::LN_2 + ln_one::<FMA>(self.mantissa[l])
        })
    }
}

/// `(e, m)` with `x = 2^e m` and `m` in `[1, 2)`, for a positive normal `x`.
#[inline(always)]
fn split(x: f64) -> (f64, f64) {
    const TWO_52: f64 = 4_503_599_627_370_496.0;
    let bits = x.to_bits();
    let e = f64::from_bits((bits >> 52) | TWO_52.to_bits()) - (TWO_52 + 1023.0);
    let m = f64::from_bits((bits & ((1 << 52) - 1)) | 1.0_f64.to_bits());
    (e, m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{PhaseDomain, Substream};

    const INF: f64 = f64::INFINITY;

    fn normals(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
        (0..n).map(|_| scale * r.normal_f64()).collect()
    }

    /// Likelihoods and gradient by the textbook recursion, one lane at a time.
    fn reference(b: &Bundle, x: &[f64], g_out: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (k, n) = (b.states, b.lanes());
        let (mut out, mut grad) = (Vec::new(), vec![0.0; x.len()]);
        let lse = |v: &[f64]| {
            let m = v.iter().copied().fold(-INF, f64::max);
            if m == -INF && !v.iter().any(|v| v.is_nan()) {
                return m;
            }
            m + v.iter().map(|v| (v - m).exp()).sum::<f64>().ln()
        };
        for (l, &start) in b.start.iter().enumerate() {
            let a_at =
                |t: usize, i: usize, j: usize| (k + (b.matrix[t] as usize * k + i) * k + j) * n + l;
            let e_at = |t: usize, j: usize| (k + b.matrices * k * k + t * k + j) * n + l;
            let mut alpha = vec![(0..k).map(|i| x[i * n + l]).collect::<Vec<f64>>()];
            for t in start..b.matrix.len() {
                let last = &alpha[t - start];
                let term = |i: usize, j: usize| last[i] + x[a_at(t, i, j)];
                let next = (0..k)
                    .map(|j| x[e_at(t, j)] + lse(&(0..k).map(|i| term(i, j)).collect::<Vec<_>>()))
                    .collect();
                alpha.push(next);
            }
            let total = lse(alpha.last().unwrap());
            out.push(total);
            // Log backward variables.
            let mut beta = vec![0.0; k];
            for t in (start..b.matrix.len()).rev() {
                for j in 0..k {
                    let next = alpha[t + 1 - start][j] + beta[j] - total;
                    grad[e_at(t, j)] = g_out[l] * next.exp();
                    for i in 0..k {
                        let path = alpha[t - start][i] + x[a_at(t, i, j)] + x[e_at(t, j)];
                        grad[a_at(t, i, j)] += g_out[l] * (path + beta[j] - total).exp();
                    }
                }
                beta = (0..k)
                    .map(|i| {
                        let via = |j: usize| x[a_at(t, i, j)] + x[e_at(t, j)] + beta[j];
                        lse(&(0..k).map(via).collect::<Vec<_>>())
                    })
                    .collect();
            }
            for i in 0..k {
                grad[i * n + l] = g_out[l] * (alpha[0][i] + beta[i] - total).exp();
            }
        }
        (out, grad)
    }

    /// Runs both builds of the kernel. Returns whether the scaled sweep was used.
    fn check(b: &Bundle, x: &[f64], what: &str) -> bool {
        let g_out: Vec<f64> = (0..b.lanes())
            .map(|l| [1.0, -0.5, 0.0, 2.0][l % 4])
            .collect();
        let (want, want_grad) = reference(b, x, &g_out);
        let mut work = vec![f64::NAN; b.n_work()];
        let mut out = vec![0.0; b.lanes()];
        let mut scaled = false;
        for portable in [false, true] {
            let before = normals(x.len(), 9, 1.0);
            let mut grad = before.clone();
            if portable {
                b.forward_with::<false>(x, &mut out, &mut work);
                b.vjp_with::<false>(x, &mut work, &g_out, &mut grad);
            } else {
                b.forward(x, &mut out, &mut work);
                b.vjp(x, &mut work, &g_out, &mut grad);
            }
            scaled = work[0] != 0.0;
            let steps_f = f64::from(u32::try_from(b.matrix.len()).unwrap());
            for (o, w) in out.iter().zip(&want) {
                let same = o.to_bits() == w.to_bits() || (o.is_nan() && w.is_nan());
                let close = (o - w).abs() <= 1e-13 * (steps_f + w.abs());
                assert!(same || close, "{what}: {o} vs {w}");
            }
            // Where the density is rejected, the gradient is not used.
            if want.iter().all(|w| w.is_finite()) {
                // The reference rounds logarithms as large as the totals at every step.
                let ulp = 1e-16 * steps_f;
                let tol = want.iter().fold(1e-11, |m, w| f64::max(m, ulp * w.abs()));
                for (i, ((g, b), w)) in grad.iter().zip(&before).zip(&want_grad).enumerate() {
                    let got = g - b;
                    assert!(
                        (got - w).abs() <= tol * (1.0 + w.abs()),
                        "{what} [{i}]: {got} vs {w}"
                    );
                }
            }
        }
        scaled
    }

    #[test]
    fn sweeps_match_the_recursion_on_logarithms() {
        let steps = if cfg!(miri) { 5 } else { 40 };
        let ks: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 6]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        };
        for &k in ks {
            for lanes in [1, 2, 4, 8] {
                for kind in 0..3_usize {
                    let which = |t: usize| u32::try_from([0, t % 3, t][kind]).unwrap();
                    let b = Bundle::new(
                        k,
                        (0..steps).map(which).collect(),
                        (0..lanes).map(|l| l % 4).collect(),
                        None,
                    );
                    let mut x = normals(b.n_in(), (k * lanes + kind) as u64, 2.0);
                    clear_idle(&b, &mut x);
                    assert!(check(&b, &x, &format!("k={k} lanes={lanes} kind={kind}")));
                }
            }
        }
    }

    /// Emissions before the start of a lane have to be zero.
    fn clear_idle(b: &Bundle, x: &mut [f64]) {
        let (k, n) = (b.states, b.lanes());
        let e = (k + b.matrices * k * k) * n;
        for (l, &s) in b.start.iter().enumerate() {
            (0..s * k).for_each(|i| x[e + i * n + l] = 0.0);
        }
    }

    #[test]
    fn long_chains_keep_their_precision() {
        let steps = if cfg!(miri) { 1030 } else { 5000 };
        let b = Bundle::new(2, vec![0; steps], vec![0], None);
        assert!(check(&b, &normals(b.n_in(), 3, 3.0), "long"));
    }

    #[test]
    fn weights_outside_of_the_safe_range_take_the_logarithmic_path() {
        for lanes in [1, 4] {
            let k = 3;
            let b = Bundle::new(k, vec![0; 6], vec![0; lanes], None);
            let base = normals(b.n_in(), 5, 1.0);
            let (a, e) = (k * lanes, (k + k * k) * lanes);
            let run = |edits: &[(usize, f64)], what: &str| {
                let mut x = base.clone();
                for &(i, v) in edits {
                    x[i] = v;
                }
                check(&b, &x, what)
            };
            // True zeros are exact: a missing transition, a state that cannot come first, one that
            // an observation rules out.
            assert!(run(&[(a, -INF), (a + lanes, -INF)], "zero transitions"));
            assert!(run(&[(0, -INF), (lanes, -INF)], "zero first weights"));
            assert!(run(&[(e, -INF)], "zero emission"));
            // Column of zeros: the state is never reached.
            let column: Vec<_> = (0..k).map(|i| (a + i * k * lanes, -INF)).collect();
            assert!(run(&column, "unreachable state"));
            // Large common shifts are taken out.
            let shift: Vec<_> = (0..k)
                .map(|j| (e + j * lanes, -1e6 - f64::from(u32::try_from(j).unwrap())))
                .collect();
            assert!(run(&shift, "common shift"));
            for (at, v) in [
                (e, -5000.0),
                (e, 5000.0),
                (a, -800.0),
                (0, -900.0),
                (a, 200.0),
            ] {
                assert!(!run(&[(at, v)], "extreme weight"), "{at} {v}");
            }
            // The likely path runs through a state that looked impossible one step before.
            let trap = [
                (e, 0.0),
                (e + lanes, -600.0),
                (e + 2 * lanes, -600.0),
                (e + 3 * lanes, -1e4),
                (a, -1e3),
            ];
            assert!(!run(&trap, "trap"));
            // Many mild steps add up to an underflow.
            let none: Vec<_> = (0..k).map(|j| (e + j * lanes, -INF)).collect();
            assert!(!run(&none, "impossible observation"));
            for at in [0, a, e] {
                assert!(!run(&[(at, f64::NAN)], "NaN"));
                assert!(!run(&[(at, INF)], "infinite"));
            }
        }
        // A state that decays until it underflows, then turns out to be the one.
        let steps = 100;
        let b = Bundle::new(2, vec![0; steps], vec![0], None);
        let mut x = vec![0.0; b.n_in()];
        x[2..6].copy_from_slice(&[-0.1, -INF, -INF, -0.1]);
        for t in 0..steps {
            x[6 + 2 * t] = if t + 1 == steps { -2000.0 } else { -10.0 };
        }
        assert!(!check(&b, &x, "decay"));
    }

    #[test]
    fn boundary_shapes_and_absorbing_states() {
        // K = 1, T = 1 and T = 5 across lane counts.
        for steps in [1, 5] {
            for lanes in [1, 4] {
                let b = Bundle::new(1, vec![0; steps], vec![0; lanes], None);
                let x = normals(b.n_in(), (steps * 17 + lanes) as u64, 1.5);
                assert!(check(&b, &x, &format!("k=1 steps={steps} lanes={lanes}")));
            }
        }
        // T = 1 across multiple state counts (including specialized K=2,3,4 and general K=6).
        for k in [2, 3, 4, 6] {
            for lanes in [1, 2, 4] {
                let b = Bundle::new(k, vec![0], vec![0; lanes], None);
                let x = normals(b.n_in(), (k * 31 + lanes) as u64, 1.0);
                assert!(check(&b, &x, &format!("t=1 k={k} lanes={lanes}")));
            }
        }
        // Absorbing state: once in state 0, cannot leave; state 1 can transition to 0 or 1;
        // state 2 can transition to 1 or 2.
        for lanes in [1, 4] {
            let k = 3;
            let b = Bundle::new(k, vec![0; 10], vec![0; lanes], None);
            let mut x = normals(b.n_in(), 77 + lanes as u64, 0.8);
            let a_off = k * lanes;
            for l in 0..lanes {
                // Row 0: absorbing into state 0 (0 -> 1 and 0 -> 2 are -inf).
                x[a_off + lanes + l] = -INF;
                x[a_off + 2 * lanes + l] = -INF;
                // Row 1: cannot move to state 2.
                x[a_off + (k + 2) * lanes + l] = -INF;
            }
            assert!(check(&b, &x, &format!("absorbing lanes={lanes}")));
        }
        // All transitions impossible (-inf): total log-likelihood must be -inf.
        let b = Bundle::new(3, vec![0; 4], vec![0, 0], None);
        let mut x = normals(b.n_in(), 88, 0.5);
        for v in &mut x[6..24] {
            *v = -INF;
        }
        assert!(!check(&b, &x, "all transitions impossible"));

        // Severe uniform underflow (-1e6 on every emission) stays on scaled path and matches
        // reference; disparate -1e6 emission triggers safe logarithmic fallback.
        let b = Bundle::new(3, vec![0; 6], vec![0, 0], None);
        let mut x = normals(b.n_in(), 99, 0.5);
        let e_off = (3 + 9) * 2;
        for v in &mut x[e_off..] {
            *v -= 1e6;
        }
        assert!(check(&b, &x, "uniform -1e6 shift"));
        x[e_off] -= 1e6;
        assert!(!check(&b, &x, "disparate -1e6 underflow"));
    }

    #[test]
    fn emissions_match_finite_differences_and_propagate_nan() {
        let steps = if cfg!(miri) { 4 } else { 12 };
        let k = 3;
        let lanes = 4;
        let w = k * lanes;
        let make_data = |seed: usize| {
            (0..steps * w)
                .map(|i| {
                    let rem = u32::try_from((i * 13 + seed * 7) % 19).unwrap();
                    (f64::from(rem) - 9.0) * 0.15
                })
                .collect::<Vec<f64>>()
        };
        let cases = [
            (
                "ar1-fast",
                Emissions::new(
                    steps,
                    w,
                    Form::default(),
                    vec![Form {
                        offset: Some(make_data(1)),
                        columns: vec![make_data(2)],
                    }],
                ),
            ),
            (
                "multi-square-general",
                Emissions::new(
                    steps,
                    w,
                    Form {
                        offset: Some(make_data(3)),
                        columns: vec![make_data(4)],
                    },
                    vec![
                        Form {
                            offset: Some(make_data(5)),
                            columns: vec![make_data(6), make_data(7)],
                        },
                        Form {
                            offset: None,
                            columns: vec![make_data(8)],
                        },
                    ],
                ),
            ),
        ];
        let eps = 1e-6;
        for (name, em) in cases {
            let b = Bundle::new(k, vec![0; steps], vec![0, 0, 1, 2], Some(em));
            let x = normals(b.n_in(), 123, 0.35);
            let g_out = [1.0, -0.7, 0.4, 1.3];
            let mut out = vec![0.0; lanes];
            let mut work = vec![f64::NAN; b.n_work()];
            let mut grad = vec![0.0; b.n_in()];
            b.forward(&x, &mut out, &mut work);
            assert_ne!(work[0], 0.0, "{name}: expected scaled path");
            b.vjp(&x, &mut work, &g_out, &mut grad);
            let eval = |pt: &[f64]| -> f64 {
                let mut o = vec![0.0; lanes];
                let mut wk = vec![0.0; b.n_work()];
                b.forward(pt, &mut o, &mut wk);
                o.iter().zip(g_out).map(|(v, g)| v * g).sum()
            };
            let mut xp = x.clone();
            for i in 0..x.len() {
                let orig = xp[i];
                xp[i] = orig + eps;
                let fp = eval(&xp);
                xp[i] = orig - eps;
                let fm = eval(&xp);
                xp[i] = orig;
                let fd = (fp - fm) / (2.0 * eps);
                assert!(
                    (grad[i] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                    "{name}[{i}]: grad={} fd={fd}",
                    grad[i]
                );
            }
            // NaN in an emission parameter propagates NaN to the output.
            let mut bad_x = x;
            *bad_x.last_mut().unwrap() = f64::NAN;
            b.forward(&bad_x, &mut out, &mut work);
            assert!(
                out.iter().any(|v| v.is_nan()),
                "{name}: NaN emission param must propagate"
            );
        }
    }
}
