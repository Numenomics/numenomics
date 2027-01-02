//! NUTS warmup primitives: dual-averaging step-size adaptation, Welford & Fisher diagonal
//! mass-matrix estimators, leverage-aware winsorization, and slow-window scheduling.

use super::all_finite;

/// Maximum warmup history vectors retained per window for low-rank Fisher subspace fitting.
pub(super) const LOW_RANK_MAX_HISTORY: usize = 256;

/// Dual-averaging step-size adapter (Hoffman & Gelman 2014).
#[derive(Clone, Debug)]
pub(super) struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    pub(super) log_eps: f64,
    pub(super) log_eps_bar: f64,
    h_bar: f64,
    pub(super) m: u64,
}

impl DualAveraging {
    pub(super) fn new(initial_eps: f64, target_accept: f64) -> Self {
        let eps = initial_eps.clamp(1e-7, 10.0);
        Self {
            mu: (10.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            log_eps: eps.ln(),
            log_eps_bar: eps.ln(),
            h_bar: 0.0,
            m: 0,
        }
    }

    pub(super) fn reset(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        self.mu = (10.0 * clamped).ln();
        self.log_eps = clamped.ln();
        self.log_eps_bar = clamped.ln();
        self.h_bar = 0.0;
        self.m = 0;
    }

    /// Softly recenter dual averaging around `eps` at a window boundary without the
    /// jarring `10x` jump of [`Self::reset`].
    pub(super) fn soft_recenter(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        let log_e = clamped.ln();
        self.mu = log_e;
        self.log_eps = log_e;
        self.log_eps_bar = log_e;
        self.h_bar = 0.0;
        self.m = 0;
    }

    /// Softly shift dual-averaging center and step-size state by `scale_ratio` without
    /// wiping `h_bar` or `m` momentum (used on smooth early/intermediate metric refreshes).
    pub(super) fn shift_scale(&mut self, scale_ratio: f64) {
        if !scale_ratio.is_finite() || scale_ratio <= 0.0 {
            return;
        }
        let delta = scale_ratio.ln();
        self.mu = (self.mu + delta).clamp(-16.0, 4.0);
        self.log_eps = (self.log_eps + delta).clamp(-16.0, 4.0);
        self.log_eps_bar = (self.log_eps_bar + delta).clamp(-16.0, 4.0);
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let m_f = self.m as f64;
        let stat = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = 1.0 / (m_f + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - stat);
        self.log_eps = (self.mu - (m_f.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 4.0);
        let eta = m_f.powf(-self.kappa);
        self.log_eps_bar = eta * self.log_eps + (1.0 - eta) * self.log_eps_bar;
        self.log_eps.exp()
    }

    pub(super) fn final_step_size(&self) -> f64 {
        if self.m == 0 {
            self.log_eps.exp()
        } else {
            self.log_eps_bar.exp()
        }
    }
}

/// Online Welford variance estimator for diagonal mass-matrix adaptation.
#[derive(Clone, Debug)]
pub(super) struct WelfordDiag {
    pub(super) n: usize,
    pub(super) mean: Vec<f64>,
    pub(super) m2: Vec<f64>,
}

impl WelfordDiag {
    pub(super) fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    pub(super) fn reset(&mut self) {
        self.n = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn push(&mut self, x: &[f64]) {
        self.n += 1;
        let inv_n = 1.0 / (self.n as f64);
        let n = x.len();
        assert_eq!(self.mean.len(), n);
        assert_eq!(self.m2.len(), n);
        let x = &x[..n];
        let mean = &mut self.mean[..n];
        let m2 = &mut self.m2[..n];
        for i in 0..n {
            let xi = x[i];
            let delta = xi - mean[i];
            let new_mean = mean[i] + delta * inv_n;
            mean[i] = new_mean;
            let delta2 = xi - new_mean;
            m2[i] += delta * delta2;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn merge_from(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        assert_eq!(self.mean.len(), other.mean.len());
        if self.n == 0 {
            self.n = other.n;
            self.mean.copy_from_slice(&other.mean);
            self.m2.copy_from_slice(&other.m2);
            return;
        }
        let na = self.n as f64;
        let nb = other.n as f64;
        let n_tot = na + nb;
        let w_other = nb / n_tot;
        let w_cross = (na * nb) / n_tot;
        for i in 0..self.mean.len() {
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] += delta * w_other;
            self.m2[i] += other.m2[i] + delta * delta * w_cross;
        }
        self.n += other.n;
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn write_regularized_variance(&self, out: &mut [f64]) {
        if self.n < 3 {
            out.fill(1.0);
            return;
        }
        let n_f = self.n as f64;
        // Stan-style shrinkage toward 1e-3 with weight 5 / (n + 5).
        let w = n_f / (n_f + 5.0);
        let shrink = (5.0 / (n_f + 5.0)) * 1e-3;
        for (dst, &m2i) in out.iter_mut().zip(self.m2.iter()) {
            let sample_var = m2i / (n_f - 1.0);
            *dst = (w * sample_var + shrink).clamp(1e-6, 1e6);
        }
    }
}

/// Compute self-normalized, leverage-triggered coordinate winsorization bounds
/// `[x_{(k)}, x_{(n - 1 - k)}]` (`k = max(1, n / 50)`).
///
/// Triggered strictly by the dimensionless variance-domination invariant
/// `max_i (x_i - mean)^2 > max_leverage * sum_j (x_j - mean)^2` (a single observation
/// accounts for more than `max_leverage` of the window's entire variance). Warmup-only
/// (frozen before production draw 0 -> zero bias).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn robust_winsorize_bounds_with_leverage(
    values: &mut [f64],
    max_leverage: f64,
) -> Option<(f64, f64)> {
    let n = values.len();
    if n < 16 {
        return None;
    }
    let n_f = n as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    if !mean.is_finite() {
        return None;
    }
    let mut m2 = 0.0_f64;
    let mut max_sq = 0.0_f64;
    for &v in values.iter() {
        let d = v - mean;
        let sq = d * d;
        m2 += sq;
        if sq > max_sq {
            max_sq = sq;
        }
    }
    let max_possible = ((n_f - 1.0) / n_f) * m2;
    if m2.is_finite() && max_sq <= max_leverage * max_possible {
        return None;
    }
    let k = (n / 50).max(1);
    if 2 * k >= n {
        return None;
    }
    values.select_nth_unstable_by(k, f64::total_cmp);
    let lo = values[k];
    let hi_offset = (n - 1 - k) - (k + 1);
    values[k + 1..].select_nth_unstable_by(hi_offset, f64::total_cmp);
    let hi = values[n - 1 - k];
    if lo.is_finite() && hi.is_finite() && lo < hi {
        Some((lo, hi))
    } else {
        None
    }
}

/// Row-major pre-pass computing per-coordinate `(mean, m2, max_sq)` across a slice of equal-length
/// history rows (`n >= 16`), so callers only perform strided column gathers on rare outlier
/// coordinates whose leverage exceeds `max_leverage * (n - 1) / n`.
#[allow(clippy::cast_precision_loss)]
fn compute_row_major_leverage(
    rows: &[Vec<f64>],
    dim: usize,
    mean: &mut [f64],
    m2: &mut [f64],
    max_sq: &mut [f64],
) {
    assert_eq!(mean.len(), dim);
    assert_eq!(m2.len(), dim);
    assert_eq!(max_sq.len(), dim);
    mean.fill(0.0);
    m2.fill(0.0);
    max_sq.fill(0.0);
    let inv_n = 1.0 / (rows.len() as f64);
    for row in rows {
        let r = &row[..dim];
        for j in 0..dim {
            mean[j] += r[j];
        }
    }
    for m in mean.iter_mut() {
        *m *= inv_n;
    }
    for row in rows {
        let r = &row[..dim];
        for j in 0..dim {
            let d = r[j] - mean[j];
            let sq = d * d;
            m2[j] += sq;
            if sq > max_sq[j] {
                max_sq[j] = sq;
            }
        }
    }
}

/// Position-leverage (`0.5`) winsorization bounds for warmup heavy-tail protection.
#[inline]
pub(crate) fn robust_winsorize_bounds(
    values: &mut [f64],
    _dev_buf: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    robust_winsorize_bounds_with_leverage(values, 0.5)
}

/// Paired `(z, grad)` diagonal metric accumulator for Fisher geometric-mean
/// (`sqrt(v_z / v_g)`) adaptation with log-space shrinkage and warmup-only MAD/Huber
/// winsorization on retained window history (`n >= 16`).
#[derive(Clone, Debug)]
pub(crate) struct PairedMetricAdapter {
    pub(super) pos: WelfordDiag,
    pub(super) score: WelfordDiag,
    pub(super) n_distinct: usize,
    last_pos: Vec<f64>,
    has_last: bool,
    pos_hist: Vec<Vec<f64>>,
    grad_hist: Vec<Vec<f64>>,
    lp_hist: Vec<f64>,
    lp_hist_synced: bool,
    hist_len: usize,
    hist_cursor: usize,
}

impl PairedMetricAdapter {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            pos: WelfordDiag::new(dim),
            score: WelfordDiag::new(dim),
            n_distinct: 0,
            last_pos: vec![0.0; dim],
            has_last: false,
            pos_hist: Vec::new(),
            grad_hist: Vec::new(),
            lp_hist: Vec::new(),
            lp_hist_synced: true,
            hist_len: 0,
            hist_cursor: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.pos.reset();
        self.score.reset();
        self.n_distinct = 0;
        self.has_last = false;
        // Retain allocated history row buffers across expanding warmup windows.
        self.lp_hist_synced = true;
        self.hist_len = 0;
        self.hist_cursor = 0;
    }

    pub(crate) fn pos_hist(&self) -> &[Vec<f64>] {
        &self.pos_hist[..self.hist_len]
    }

    pub(crate) fn pos_mean(&self) -> &[f64] {
        &self.pos.mean
    }

    pub(crate) const fn pos_count(&self) -> usize {
        self.pos.n
    }

    pub(crate) fn grad_hist(&self) -> &[Vec<f64>] {
        &self.grad_hist[..self.hist_len]
    }

    pub(crate) fn lp_hist(&self) -> &[f64] {
        if self.lp_hist_synced && self.lp_hist.len() >= self.hist_len {
            &self.lp_hist[..self.hist_len]
        } else {
            &[]
        }
    }

    /// Replace all samples by their images under `map`, a signed permutation of the coordinates.
    pub(super) fn map_coordinates(&mut self, map: impl Fn(&[f64]) -> Vec<f64>) {
        for moments in [&mut self.pos, &mut self.score] {
            moments.mean = map(&moments.mean);
            // Sums of squares have no sign.
            moments.m2 = map(&moments.m2).iter().map(|v| v.abs()).collect();
        }
        self.last_pos = map(&self.last_pos);
        let positions = self.pos_hist[..self.hist_len].iter_mut();
        for x in positions.chain(&mut self.grad_hist[..self.hist_len]) {
            *x = map(x);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.pos.n
    }

    pub(crate) fn has_enough_samples(&self) -> bool {
        self.n_distinct >= 10 && self.pos.n >= 10
    }

    /// Accumulate a paired `(z, grad)` sample strictly on non-divergent steps with all-finite
    /// position and gradient vectors (marks `lp_hist` unsynced until the next [`Self::reset`]).
    pub(crate) fn push(&mut self, z: &[f64], grad: &[f64], divergent: bool) {
        self.push_inner(z, grad, None, divergent);
    }

    /// Accumulate a paired `(z, grad, lp)` sample strictly on non-divergent steps with all-finite
    /// position, gradient, and log-density values.
    pub(crate) fn push_with_lp(&mut self, z: &[f64], grad: &[f64], lp: f64, divergent: bool) {
        if !lp.is_finite() {
            return;
        }
        self.push_inner(z, grad, Some(lp), divergent);
    }

    fn push_inner(&mut self, z: &[f64], grad: &[f64], lp: Option<f64>, divergent: bool) {
        if divergent || !all_finite(z) || !all_finite(grad) {
            return;
        }
        let is_distinct = if self.has_last {
            self.last_pos
                .iter()
                .zip(z.iter())
                .any(|(&a, &b)| (a - b).abs() > 0.0)
        } else {
            true
        };
        if is_distinct {
            self.n_distinct += 1;
            self.last_pos.copy_from_slice(z);
            self.has_last = true;
        }
        self.pos.push(z);
        self.score.push(grad);
        if self.hist_len < LOW_RANK_MAX_HISTORY {
            if self.hist_len < self.pos_hist.len() {
                self.pos_hist[self.hist_len].copy_from_slice(z);
                self.grad_hist[self.hist_len].copy_from_slice(grad);
            } else {
                self.pos_hist.push(z.to_vec());
                self.grad_hist.push(grad.to_vec());
            }
            if let Some(lp_val) = lp {
                if self.lp_hist_synced {
                    if self.hist_len < self.lp_hist.len() {
                        self.lp_hist[self.hist_len] = lp_val;
                    } else {
                        self.lp_hist.push(lp_val);
                    }
                }
            } else {
                self.lp_hist_synced = false;
            }
            self.hist_len += 1;
        } else {
            let idx = self.hist_cursor % LOW_RANK_MAX_HISTORY;
            self.pos_hist[idx].copy_from_slice(z);
            self.grad_hist[idx].copy_from_slice(grad);
            if let Some(lp_val) = lp {
                if self.lp_hist_synced && idx < self.lp_hist.len() {
                    self.lp_hist[idx] = lp_val;
                } else {
                    self.lp_hist_synced = false;
                }
            } else {
                self.lp_hist_synced = false;
            }
            self.hist_cursor = self.hist_cursor.wrapping_add(1);
        }
    }

    /// Update diagonal inverse mass matrix `M^{-1}` in-place via Fisher geometric mean
    /// (`sqrt(v_z / v_g)`), shrinking in log-space with weight `5 / (n + 5)` toward the incumbent
    /// `inv_mass[j]`, which is also retained on any failure.
    ///
    /// When `>= 16` samples are retained in the current window history, per-coordinate MAD/Huber
    /// winsorization (`median +/- 4.5 * 1.4826 * MAD`) protects against heavy-tail / funnel spikes.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn write_fisher_inv_mass(&self, inv_mass: &mut [f64]) {
        if !self.has_enough_samples() {
            return;
        }
        write_fisher_inv_mass_from_parts(
            &self.pos,
            &self.score,
            self.pos_hist(),
            self.grad_hist(),
            inv_mass,
        );
    }
}

/// Smallest and largest inverse mass kept by a diagonal metric. These only guard against
/// overflow: a tighter absolute bound would make adaptation depend on the units of a parameter
/// (a coefficient with posterior sd `1e-3` has variance `1e-6`).
pub(super) const INV_MASS_MIN: f64 = 1e-18;
pub(super) const INV_MASS_MAX: f64 = 1e18;

/// Fisher geometric mean `sqrt(v_z / v_g)` shrunk in log space toward `incumbent` with weight
/// `1 - w`. Rescaling a coordinate rescales `incumbent`, `v_z` and `1 / v_g` alike, so the
/// result rescales with them.
pub(super) fn shrink_inv_mass(incumbent: f64, v_z: f64, v_g: f64, w: f64) -> f64 {
    let prior = if incumbent.is_finite() && incumbent > 0.0 {
        incumbent
    } else {
        1.0
    };
    let log_fit = 0.5 * (v_z.ln() - v_g.ln());
    (w * log_fit + (1.0 - w) * prior.ln())
        .exp()
        .clamp(INV_MASS_MIN, INV_MASS_MAX)
}

/// Shared Fisher geometric-mean diagonal inverse-mass estimator operating on Welford
/// accumulators plus retained paired `(pos_hist, grad_hist)` samples.
#[allow(clippy::cast_precision_loss)]
pub(super) fn write_fisher_inv_mass_from_parts(
    pos: &WelfordDiag,
    score: &WelfordDiag,
    pos_hist: &[Vec<f64>],
    grad_hist: &[Vec<f64>],
    inv_mass: &mut [f64],
) {
    if pos.n < 2 {
        return;
    }
    let n_hist = pos_hist.len().min(grad_hist.len());
    let dim = inv_mass.len();

    let welford_n_f = pos.n as f64;
    let welford_denom = welford_n_f - 1.0;
    let w = welford_n_f / (welford_n_f + 5.0);

    if n_hist >= 16 {
        let pos_hist = &pos_hist[..n_hist];
        let grad_hist = &grad_hist[..n_hist];
        let n_f = n_hist as f64;
        let leverage_scale = (n_f - 1.0) / n_f;
        let pos_thresh = 0.5 * leverage_scale;
        let grad_thresh = 0.99 * leverage_scale;

        // Row-major unit-stride pre-pass avoids O(d * n_hist) strided cache misses on the
        // >99% of coordinates whose leverage stays below threshold.
        let mut mean_p = vec![0.0_f64; dim];
        let mut m2_p = vec![0.0_f64; dim];
        let mut max_sq_p = vec![0.0_f64; dim];
        compute_row_major_leverage(pos_hist, dim, &mut mean_p, &mut m2_p, &mut max_sq_p);

        let mut mean_g = vec![0.0_f64; dim];
        let mut m2_g = vec![0.0_f64; dim];
        let mut max_sq_g = vec![0.0_f64; dim];
        compute_row_major_leverage(grad_hist, dim, &mut mean_g, &mut m2_g, &mut max_sq_g);

        let mut val_buf = vec![0.0_f64; n_hist];

        for (j, slot) in inv_mass.iter_mut().enumerate() {
            let need_pos_winsor = mean_p[j].is_finite()
                && (!m2_p[j].is_finite() || max_sq_p[j] > pos_thresh * m2_p[j]);
            let v_z = if need_pos_winsor {
                for (t, row) in pos_hist.iter().enumerate() {
                    val_buf[t] = row[j];
                }
                if let Some((lo, hi)) = robust_winsorize_bounds_with_leverage(&mut val_buf, 0.5) {
                    let mut mean = 0.0_f64;
                    for v in &mut val_buf {
                        *v = v.clamp(lo, hi);
                        mean += *v;
                    }
                    mean /= n_f;
                    let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    m2 / (n_f - 1.0)
                } else {
                    pos.m2[j] / welford_denom
                }
            } else {
                pos.m2[j] / welford_denom
            };

            // Gradients only clamp catastrophic singularity spikes (>99% of the exact
            // maximum possible leverage (n - 1)/n from a single observation) so real
            // steep-wall curvature on curved ridges uses exact Welford variance.
            let need_grad_winsor = mean_g[j].is_finite()
                && (!m2_g[j].is_finite() || max_sq_g[j] > grad_thresh * m2_g[j]);
            let v_g = if need_grad_winsor {
                for (t, row) in grad_hist.iter().enumerate() {
                    val_buf[t] = row[j];
                }
                if let Some((lo, hi)) = robust_winsorize_bounds_with_leverage(&mut val_buf, 0.99) {
                    let mut mean = 0.0_f64;
                    for v in &mut val_buf {
                        *v = v.clamp(lo, hi);
                        mean += *v;
                    }
                    mean /= n_f;
                    let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    m2 / (n_f - 1.0)
                } else {
                    score.m2[j] / welford_denom
                }
            } else {
                score.m2[j] / welford_denom
            };

            if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
                *slot = shrink_inv_mass(*slot, v_z, v_g, w);
            }
        }
        return;
    }

    for (j, slot) in inv_mass.iter_mut().enumerate() {
        let v_z = pos.m2[j] / welford_denom;
        let v_g = score.m2[j] / welford_denom;
        if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
            *slot = shrink_inv_mass(*slot, v_z, v_g, w);
        }
    }
}

/// Schedule action at the end of a warmup step `step` (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlowWindowAction {
    /// Continue accumulating without installing.
    None,
    /// Early fast diagonal-only Fisher install at short-window boundary (resets accumulator
    /// once enough distinct draws were collected, zero SVD cost, smooth `shift_scale`).
    DiagInstallAndReset,
    /// Intermediate full metric refresh without clearing accumulator (smooth `shift_scale`).
    RefreshKeep,
    /// Full metric install at slow-window boundary and reset accumulator for the next window.
    InstallAndReset,
}

/// Build `nutpie`-style expanding slow adaptation schedule for Fisher / `LowRankFisher` warmup.
///
/// Key properties:
/// - Short initial fast buffer (`10%`, clamped to `10..=25` draws) so diagonal Fisher adaptation
///   starts rapidly instead of burning 60–100 un-preconditioned draws.
/// - Early warmup tree-depth cap (`early_depth_end = slow_start + 25` when `n_warmup >= 100`)
///   capping `max_tree_depth` to `min(config.max_tree_depth, 5)` while the metric is identity or
///   settling after the first diagonal update.
/// - Rapid early diagonal-only Fisher windows (`15` then `25` draws, zero SVD cost) followed by
///   expanding full windows (`50`, `100`, `200`, ...) with intermediate `RefreshKeep` updates.
/// - Guaranteed long final slow window (`>= ~45%` of `n_warmup`) so the final diagonal + low-rank
///   metric is fit on converged draws, followed by a `15%` (`20..=50`) terminal step-size freeze.
pub(super) fn build_warmup_schedule(
    n_warmup: usize,
    adapt_mass: bool,
) -> (usize, usize, usize, Vec<SlowWindowAction>) {
    let mut actions = vec![SlowWindowAction::None; n_warmup];
    if !adapt_mass || n_warmup < 40 {
        return (n_warmup, n_warmup, 0, actions);
    }
    let init_fast = ((n_warmup * 10) / 100).clamp(10, 25);
    let term_fast = if n_warmup >= 100 {
        ((n_warmup * 15) / 100).clamp(20, 50)
    } else {
        ((n_warmup * 15) / 100).clamp(10, 50)
    };
    if init_fast + term_fast + 20 > n_warmup {
        let slow_start = (n_warmup * 10) / 100;
        let slow_end = (n_warmup * 85) / 100;
        if slow_end > slow_start + 10 {
            actions[slow_end - 1] = SlowWindowAction::InstallAndReset;
            return (slow_start, slow_end, 0, actions);
        }
        return (n_warmup, n_warmup, 0, actions);
    }

    let slow_start = init_fast;
    let slow_end = n_warmup - term_fast;
    let early_depth_end = if n_warmup >= 100 {
        (slow_start + 25).min(slow_end)
    } else {
        0
    };
    let min_final_win = ((n_warmup * 38) / 100).max(40);

    let mut cursor = slow_start;
    let mut win_len = 15_usize;
    let mut has_full_window = false;

    while cursor < slow_end {
        let remaining = slow_end - cursor;
        let is_final = remaining < win_len + min_final_win;
        let actual_len = if is_final { remaining } else { win_len };
        let end = cursor + actual_len;
        let diag_only = !is_final && actual_len < 50;

        if diag_only {
            actions[end - 1] = SlowWindowAction::DiagInstallAndReset;
        } else {
            // Inside long windows when no full metric has been installed yet, perform an early
            // intermediate refresh at +50 draws so low-rank subspace preconditioning kicks in
            // promptly while keeping the accumulated final-window samples intact.
            if !has_full_window && actual_len >= 90 && cursor + 75 <= end {
                actions[cursor + 50 - 1] = SlowWindowAction::RefreshKeep;
            }
            // Refresh every <= 100 draws inside long windows (leaving >= 25 draws before end).
            let mut refresh = cursor + 100;
            while refresh + 25 <= end {
                actions[refresh - 1] = SlowWindowAction::RefreshKeep;
                refresh += 100;
            }
            actions[end - 1] = SlowWindowAction::InstallAndReset;
            has_full_window = true;
        }

        cursor = end;
        win_len = match win_len {
            15 => 25,
            _ => (win_len * 2).min(200),
        };
    }

    (slow_start, slow_end, early_depth_end, actions)
}
