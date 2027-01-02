//! Sampling on the compiled density of a lifted model instead of its autodiff oracle.
//!
//! The lift from the model source is trusted for structure, never for values:
//! [`CompiledTarget::certify`] compares the compiled density and gradient with the oracle's at
//! probe points before a run, and [`CompiledTarget::audit`] repeats the comparison where the
//! sampler actually went. Both steps cost a few dozen oracle calls; everything in between costs
//! none.
//!
//! **The audit alone releases draws, and it makes no exceptions:** every audited draw must be
//! [confirmed](CompiledTarget::confirm). `numenomics_kernels::v06_density_gate` holds that rule
//! and the evaluation budget around it, with Anneal MIR proofs. The statistical and numerical
//! error bounds behind the per-draw policy (`compiled_tv`, `compiled_kl`, `compiled_hellinger`,
//! `local_discrepancy`, `conditional_shift_bound`, `richardson_error`, `arbitration_sound`) are
//! formalized in `pudding` (`Cascade.Certificates.CompiledDensityAuditV071`). A finite
//! deterministic audit cannot rule out a smooth discrepancy supported strictly outside its
//! evaluated points; it detects evidence against the global `|delta| <= LP_TOL` contract.
//!
//! Certification merely saves the cost of sampling a wrong density. There a value mismatch or
//! boundary rejection is excused if [rounding explains it](CompiledTarget::rounding_explains),
//! because random points are often worse conditioned than draws.
//!
//! The oracle's gradient can disagree with its own log-density (e.g. Stan's adjoint of
//! `eigenvectors_sym` for repeated eigenvalues, or Stan Math's `bernoulli_logit_lpmf` truncating
//! partials at `|ntheta| > 20`). Rather than comparing gradients against an arbitrary relative
//! threshold, uncollapsed draws screen the linearized log-density discrepancy over posterior
//! displacements against the single accuracy contract `LP_TOL`, and escalate only when that
//! budget is exceeded to nested Richardson directional arbitration in a one-nat local trust
//! region plus direct checks at the extremizing observed draws. Collapsed draws enforce the
//! posterior-scale gradient bound `sum_i |e_i| sd_i <= LP_TOL` with no FD override.

use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd;
use numenomics_core::special::{fmax_nan, fmin_nan};
use numenomics_ir::{AffinePeel, CompiledDensity, DensityScratch};
use numenomics_kernels::v06_density_gate::{v06_audit_index, v06_audit_releases};

use crate::sampling::{self, StreamTag};
use crate::target::{LocalTargetEval, Target};

/// Standard deviations of the probe points around the origin.
const PROBE_SCALES: [f64; 8] = [0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 2.0, 2.0];
/// Probe points that must be confirmed.
const MIN_PROBES: usize = 4;
/// Audited draws per chain, or all draws of a shorter chain.
const AUDITS_PER_CHAIN: u64 = 16;
/// Explicit log-density accuracy contract `eps`: a global bound `|delta| <= eps` implies
/// `TV(P_O, P_C) <= tanh(eps / 2) ≈ 5e-5`, `KL <= eps^2 / 2`, and `H^2 <= 1 - sech(eps / 2)`.
const LP_TOL: f64 = 1e-4;
/// Oracle calls that locate the edge of its support, to one part in `2^EDGE_CALLS`.
const EDGE_CALLS: usize = 8;
/// Maximum oracle calls of one directional arbitration or certification noise scan.
const SCAN_CALLS: usize = 8;
/// Distance between certification value-noise scan points, relative to the probe vector.
const SCAN_STEP: f64 = 0.01;
/// A certification value mismatch below this multiple of its erratic part may be rounding.
const NOISE_FACTOR: f64 = 10.0;
/// Per-coordinate gradient rounding in units of `u (1 + ln max(1, |g_i|)) |g_i|` that an
/// unresolved certification probe may show.
const GRAD_ROUNDING_FACTOR: f64 = 16.0;
/// Maximum `f64` value rounding (in units of `u * |lp|`, i.e. 32 ULPs) at an arbitration stencil
/// point before treating an `|olp - clp| > LP_TOL` discrepancy as a concrete LP contradiction.
const LP_STENCIL_ROUNDING_FACTOR: f64 = 64.0;
/// Machine unit roundoff `u = 2^-53` for IEEE-754 `f64`.
const UNIT_ROUNDOFF: f64 = 0.5 * f64::EPSILON;

thread_local! {
    static SCRATCH: RefCell<DensityScratch> = RefCell::default();
}

/// Root-mean-square scale of the probe design `S_0 = (1/8 sum_k s_k^2) I`.
fn probe_ref_sd() -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let second_moment: f64 =
        PROBE_SCALES.iter().map(|&s| s * s).sum::<f64>() / PROBE_SCALES.len() as f64;
    second_moment.sqrt()
}

/// Empirical geometry of returned draws used to express gradient discrepancies in units of
/// log-density change (`LP_TOL`).
pub(crate) struct AuditGeometry<'a> {
    chains: &'a [Vec<Vec<f64>>],
    lo: Vec<f64>,
    hi: Vec<f64>,
    sd: Vec<f64>,
    collapsed: bool,
}

impl<'a> AuditGeometry<'a> {
    #[allow(clippy::cast_precision_loss)]
    fn from_chains(chains: &'a [Vec<Vec<f64>>], collapsed: bool) -> Self {
        let draws = || chains.iter().flatten();
        let d = draws().next().map_or(0, Vec::len);
        let n = draws().count() as f64;
        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        let mut sum = vec![0.0; d];
        for x in draws() {
            for (((l, h), s), &xi) in lo.iter_mut().zip(&mut hi).zip(&mut sum).zip(x) {
                *l = fmin_nan(*l, xi);
                *h = fmax_nan(*h, xi);
                *s += xi;
            }
        }
        let mean: Vec<f64> = sum.into_iter().map(|s| s / n).collect();
        let mut variance = vec![0.0; d];
        for x in draws() {
            for ((v, &m), &xi) in variance.iter_mut().zip(&mean).zip(x) {
                *v += (xi - m).powi(2);
            }
        }
        let sd: Vec<f64> = variance
            .into_iter()
            .zip(&lo)
            .zip(&hi)
            .map(|((v, &l), &h)| {
                if !v.is_finite() || !l.is_finite() || !h.is_finite() {
                    f64::NAN
                } else if h <= l {
                    0.0
                } else {
                    (v / n).sqrt()
                }
            })
            .collect();
        Self {
            chains,
            lo,
            hi,
            sd,
            collapsed,
        }
    }

    /// Cheap coordinate-box upper bound on `max_j |e . (x_j - x)|`.
    fn box_bound(&self, x: &[f64], e: &[f64]) -> f64 {
        e.iter()
            .zip(x)
            .zip(&self.lo)
            .zip(&self.hi)
            .map(|(((&ei, &xi), &li), &hi)| ei.abs() * fmax_nan(fmax_nan(xi - li, hi - xi), 0.0))
            .sum()
    }

    /// Exact `B_x = max_j |e . (x_j - x)|` and the two extremizing observed draws `[min, max]`.
    fn observed_extrema(&self, x: &[f64], e: &[f64]) -> (f64, [Option<&'a [f64]>; 2]) {
        let (mut min_val, mut max_val) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_draw, mut max_draw) = (None, None);
        for y in self.chains.iter().flatten() {
            let proj: f64 = e
                .iter()
                .zip(y)
                .zip(x)
                .map(|((&ei, &yi), &xi)| ei * (yi - xi))
                .sum();
            if !proj.is_finite() {
                return (f64::INFINITY, [None, None]);
            }
            if proj < min_val {
                min_val = proj;
                min_draw = Some(y.as_slice());
            }
            if proj > max_val {
                max_val = proj;
                max_draw = Some(y.as_slice());
            }
        }
        let bx = if min_draw.is_some() {
            fmax_nan(min_val.abs(), max_val.abs())
        } else {
            0.0
        };
        (bx, [min_draw, max_draw])
    }
}

/// Map peeled coordinates `u` to original coordinates `z = A^{-1} (u - b)`.
fn peel_u_to_z(peel: &AffinePeel, u: &[f64]) -> Vec<f64> {
    let d = peel.dim;
    let u_diff: Vec<f64> = (0..d).map(|c| u[c] - peel.shift_b[c]).collect();
    let mut z = vec![0.0; d];
    simd::gemv_row_major(&peel.matrix_a_inv, d, d, &u_diff, &mut z);
    z
}

/// Map original coordinates `z` to peeled coordinates `u = A z + b`.
fn peel_z_to_u(peel: &AffinePeel, z: &[f64]) -> Vec<f64> {
    let d = peel.dim;
    let mut u = vec![0.0; d];
    simd::gemv_row_major(&peel.matrix_a, d, d, z, &mut u);
    for c in 0..d {
        u[c] += peel.shift_b[c];
    }
    u
}

/// A target that evaluates the compiled density, shifted to the oracle's additive constant.
///
/// When constructed with [`CompiledTarget::new_peeled`], the compiled density and this [`Target`]
/// implementation operate directly in peeled coordinates `u = A * z + b`, representing the exact
/// pulled-back density `log pi_u(u) = log pi_z(A^{-1}(u - b)) - ln|det A|`. Certification,
/// post-sampling audit, and HVPs compare against the raw `z`-space `oracle` through the exact
/// affine pullback.
pub(crate) struct CompiledTarget<'a> {
    oracle: &'a dyn Target,
    density: CompiledDensity,
    peel: Option<AffinePeel>,
    offset: f64,
    checks: u64,
    check_evals: u64,
    hvps: AtomicU64,
    overruled: usize,
}

impl<'a> CompiledTarget<'a> {
    /// `density` in place of `oracle`; to be certified first.
    pub(crate) const fn new(oracle: &'a dyn Target, density: CompiledDensity) -> Self {
        Self {
            oracle,
            density,
            peel: None,
            offset: 0.0,
            checks: 0,
            check_evals: 0,
            hvps: AtomicU64::new(0),
            overruled: 0,
        }
    }

    /// Peeled `u`-space `density` in place of `z`-space `oracle` under `u = A * z + b`; to be
    /// certified first.
    pub(crate) const fn new_peeled(
        oracle: &'a dyn Target,
        density: CompiledDensity,
        peel: AffinePeel,
    ) -> Self {
        Self {
            oracle,
            density,
            peel: Some(peel),
            offset: 0.0,
            checks: 0,
            check_evals: 0,
            hvps: AtomicU64::new(0),
            overruled: 0,
        }
    }

    /// Most oracle calls spent on comparisons.
    pub(crate) const fn max_checks(n_chains: usize) -> usize {
        let probe = 1 + SCAN_CALLS + EDGE_CALLS + 1 + SCAN_CALLS;
        let audits = n_chains.saturating_mul(AUDITS_PER_CHAIN as usize);
        (PROBE_SCALES.len() * probe).saturating_add(audits.saturating_mul(1 + SCAN_CALLS))
    }

    /// Constant additive offset `oracle_lp(x) - density.log_density(x)` determined during
    /// certification (`0.0` when densities match without a constant shift).
    pub(crate) const fn offset(&self) -> f64 {
        self.offset
    }

    /// Underlying certified [`CompiledDensity`].
    pub(crate) const fn compiled_density(&self) -> &CompiledDensity {
        &self.density
    }

    /// Map chains from peeled `u`-space back to original `z`-space when affine peeling is active.
    pub(crate) fn unpeel_chains(&self, chains: &mut [Vec<Vec<f64>>]) {
        if let Some(peel) = &self.peel {
            for ch in chains.iter_mut() {
                for draw in ch.iter_mut() {
                    *draw = peel_u_to_z(peel, draw);
                }
            }
        }
    }

    /// Oracle calls spent so far on comparisons.
    pub(crate) const fn checks(&self) -> u64 {
        self.checks
    }

    /// Evaluations of either density spent so far on comparisons.
    pub(crate) const fn check_evals(&self) -> u64 {
        self.check_evals
    }

    /// Gradient evaluations' worth of Hessian-vector products that went to the oracle.
    pub(crate) fn hvp_evals(&self) -> u64 {
        2 * self.hvps.load(Ordering::Relaxed)
    }

    /// Compared points at which the oracle's gradient contradicts its own log-density.
    pub(crate) const fn overruled(&self) -> usize {
        self.overruled
    }

    /// Compare with the oracle at random points.
    ///
    /// # Errors
    /// Returns the first mismatch that rounding does not explain.
    pub(crate) fn certify(&mut self, seed: u64) -> Result<(), String> {
        let d = self.oracle.dim();
        if self.density.dim() != d {
            return Err(format!(
                "compiled dimension {} is not {d}",
                self.density.dim()
            ));
        }
        if let Some(peel) = &self.peel
            && (peel.dim != d || !peel.log_abs_det_a.is_finite())
        {
            return Err(format!("affine peel dimension {} is not {d}", peel.dim));
        }
        let mut rng = sampling::stream(seed, PhaseDomain::Pilot, u64::MAX, StreamTag::Fit, 0);
        let mut probes = PROBE_SCALES.map(|scale| {
            let x: Vec<f64> = (0..d).map(|_| scale * rng.normal_f64()).collect();
            let pair = self.evaluate(&x);
            (x, pair)
        });
        // `propto` oracles drop constants. The median ignores a few inaccurate probes.
        let mut offsets: Vec<f64> = probes.iter().map(|(_, pair)| pair.lp_diff()).collect();
        offsets.retain(|o| o.is_finite());
        offsets.sort_by(f64::total_cmp);
        let Some(&offset) = offsets.get(offsets.len() / 2) else {
            return Err("no probe point allows a comparison".to_owned());
        };
        self.offset = offset;
        let mut confirmed = 0;
        for (x, pair) in &mut probes {
            pair.compiled_lp += offset;
            match self.confirm_detailed(x, pair, None) {
                Ok(()) => confirmed += 1,
                Err(ConfirmErr::UnresolvedGradient(_)) if pair.gradient_below_resolution() => {}
                Err(ConfirmErr::Contradiction(_)) if self.rounding_explains(x, pair) => {}
                Err(err) => return Err(err.into_message()),
            }
        }
        if confirmed < MIN_PROBES {
            return Err(format!("only {confirmed} probe points allow a comparison"));
        }
        Ok(())
    }

    /// Compare with the oracle at draws spread over every chain. `collapsed` says that some
    /// coordinates were integrated out and drawn from the conditional that the gradients imply.
    ///
    /// # Errors
    /// Returns the first draw that is not confirmed; all draws must then be discarded.
    pub(crate) fn audit(
        &mut self,
        chains: &[Vec<Vec<f64>>],
        collapsed: bool,
    ) -> Result<(), String> {
        if let Some(peel) = self.peel.clone() {
            let mut u_chains = Vec::with_capacity(chains.len());
            for ch in chains {
                let mut u_ch = Vec::with_capacity(ch.len());
                for z in ch {
                    if z.len() != peel.dim {
                        return Err(format!(
                            "audited draw dimension {} is not {}",
                            z.len(),
                            peel.dim
                        ));
                    }
                    u_ch.push(peel_z_to_u(&peel, z));
                }
                u_chains.push(u_ch);
            }
            return self.audit_in_target_space(&u_chains, collapsed);
        }
        self.audit_in_target_space(chains, collapsed)
    }

    fn audit_in_target_space(
        &mut self,
        chains: &[Vec<Vec<f64>>],
        collapsed: bool,
    ) -> Result<(), String> {
        // `EXC-01`: never release chains containing any non-finite draw (even at non-sampled indices).
        if chains
            .iter()
            .flatten()
            .any(|draw| draw.iter().any(|v| !v.is_finite()))
        {
            return Err("audited chains contain a non-finite draw".to_owned());
        }
        let geom = AuditGeometry::from_chains(chains, collapsed);
        let mut draws = chains.iter().flat_map(|chain| {
            let len = chain.len() as u64;
            let n = len.min(AUDITS_PER_CHAIN);
            #[allow(clippy::cast_possible_truncation)]
            (0..n).map(move |k| &chain[v06_audit_index(k, n, len) as usize])
        });
        let (mut compared, mut confirmed) = (0, 0);
        let mismatch = draws.find_map(|x| {
            let pair = self.evaluate(x);
            let result = self.confirm(x, &pair, Some(&geom));
            compared += 1;
            confirmed += u64::from(result.is_ok());
            result.err()
        });
        if v06_audit_releases(compared, confirmed) == 1 {
            return Ok(());
        }
        Err(mismatch.unwrap_or_else(|| "there are no draws to compare".to_owned()))
    }

    fn oracle_log_density(&self, x: &[f64]) -> f64 {
        if let Some(peel) = &self.peel {
            let z = peel_u_to_z(peel, x);
            if !simd::all_finite(&z) {
                return f64::NEG_INFINITY;
            }
            let lp_z = self.oracle.log_density(&z);
            if lp_z.is_finite() {
                lp_z - peel.log_abs_det_a
            } else {
                lp_z
            }
        } else {
            self.oracle.log_density(x)
        }
    }

    fn oracle_log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some(peel) = &self.peel {
            let z = peel_u_to_z(peel, x);
            if !simd::all_finite(&z) {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let mut grad_z = vec![0.0; peel.dim];
            let lp_z = self.oracle.log_density_grad(&z, &mut grad_z);
            grad.fill(0.0);
            if lp_z.is_finite() {
                simd::gemv_t_accum_strided(
                    &peel.matrix_a_inv,
                    peel.dim,
                    peel.dim,
                    peel.dim,
                    &grad_z,
                    grad,
                );
                lp_z - peel.log_abs_det_a
            } else {
                lp_z
            }
        } else {
            self.oracle.log_density_grad(x, grad)
        }
    }

    fn evaluate(&mut self, x: &[f64]) -> Pair {
        let (mut oracle_grad, mut compiled_grad) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        self.checks += 1;
        self.check_evals += 2;
        Pair {
            oracle_lp: self.oracle_log_density_grad(x, &mut oracle_grad),
            compiled_lp: self.log_density_grad(x, &mut compiled_grad),
            oracle_grad,
            compiled_grad,
        }
    }

    fn evaluate_values(&mut self, x: &[f64]) -> (f64, f64) {
        self.checks += 1;
        self.check_evals += 2;
        (self.oracle_log_density(x), self.log_density(x))
    }

    /// Confirm that the log-densities agree at `x` within `LP_TOL` and that any gradient
    /// discrepancy either fits inside the posterior log-density budget or is resolved by
    /// directional Richardson arbitration.
    ///
    /// For collapsed draws (`geom.collapsed == true`), enforces `sum_i |e_i| sd_i <= LP_TOL`
    /// with no finite-difference override and rejects unresolved zero-spread coordinates.
    fn confirm(
        &mut self,
        x: &[f64],
        pair: &Pair,
        geom: Option<&AuditGeometry<'_>>,
    ) -> Result<(), String> {
        self.confirm_detailed(x, pair, geom)
            .map_err(ConfirmErr::into_message)
    }

    fn confirm_detailed(
        &mut self,
        x: &[f64],
        pair: &Pair,
        geom: Option<&AuditGeometry<'_>>,
    ) -> Result<(), ConfirmErr> {
        let contradiction = |what: &str, diff: f64| {
            Err(ConfirmErr::Contradiction(format!(
                "{what} differs by {diff:e} from the oracle's, at log-density {}",
                pair.oracle_lp
            )))
        };
        if !pair.same_value() {
            return contradiction("log-density", pair.lp_diff());
        }
        if !pair.oracle_grad.iter().all(|g| g.is_finite())
            || !pair.compiled_grad.iter().all(|g| g.is_finite())
        {
            return contradiction("gradient", max_abs(pair.grad_diffs()));
        }
        let e: Vec<f64> = pair.grad_diffs().collect();
        let grad_diff = max_abs(e.iter().copied());

        if let Some(geom) = geom
            && geom.collapsed
        {
            let unresolved = e
                .iter()
                .zip(&geom.sd)
                .any(|(&ei, &s)| ei != 0.0 && !(s > 0.0 && s.is_finite()));
            let shift: f64 = e.iter().zip(&geom.sd).map(|(&ei, &s)| ei.abs() * s).sum();
            return if !unresolved && within(shift, LP_TOL) {
                Ok(())
            } else {
                contradiction("gradient", grad_diff)
            };
        }

        let delta_abs = pair.lp_diff().abs();
        let b_ref = probe_ref_sd() * scaled_norm(&e);
        let map_arb = |err: ArbitrationErr| {
            let msg = format!(
                "gradient differs by {grad_diff:e} from the oracle's, at log-density {}",
                pair.oracle_lp
            );
            match err {
                ArbitrationErr::Contradiction => ConfirmErr::Contradiction(msg),
                ArbitrationErr::Unresolved => ConfirmErr::UnresolvedGradient(msg),
            }
        };
        if let Some(geom) = geom {
            // Fast O(d) bounding-box screen before scanning all draws.
            let b_box = geom.box_bound(x, &e);
            if within(delta_abs + fmax_nan(b_box, b_ref), LP_TOL) {
                return Ok(());
            }
            let (b_x, extrema) = geom.observed_extrema(x, &e);
            if within(delta_abs + fmax_nan(b_x, b_ref), LP_TOL) {
                return Ok(());
            }
            return self
                .arbitrate_gradient(x, pair, &e, extrema)
                .map_err(map_arb);
        }

        if within(delta_abs + b_ref, LP_TOL) {
            return Ok(());
        }
        self.arbitrate_gradient(x, pair, &e, [None, None])
            .map_err(map_arb)
    }

    /// Resolve a gradient disagreement using at most `SCAN_CALLS` (8) paired oracle evaluations:
    /// up to 2 direct value checks at the extremizing observed draws plus 3 nested symmetric
    /// Richardson pairs along the one-nat trust-region vector `w = v / max(1, |g_C . v|)`.
    /// When fewer than 2 distinct extremizing draws are available (certification or singleton
    /// audit), spends the spare 2 calls on one outer symmetric value-agreement pair.
    #[allow(clippy::cast_precision_loss)]
    fn arbitrate_gradient(
        &mut self,
        x: &[f64],
        pair: &Pair,
        e: &[f64],
        extrema: [Option<&[f64]>; 2],
    ) -> Result<(), ArbitrationErr> {
        let Some((_norm, v)) = scaled_unit_direction(e) else {
            return Err(ArbitrationErr::Contradiction);
        };
        let claimed_c_v: f64 = pair
            .compiled_grad
            .iter()
            .zip(&v)
            .map(|(&g, &vi)| g * vi)
            .sum();
        let claimed_o_v: f64 = pair
            .oracle_grad
            .iter()
            .zip(&v)
            .map(|(&g, &vi)| g * vi)
            .sum();
        if !claimed_c_v.is_finite() || !claimed_o_v.is_finite() {
            return Err(ArbitrationErr::Contradiction);
        }

        // Direct posterior-scale value checks at the extremizing observed draws.
        let mut distinct_extrema: Vec<&[f64]> = Vec::with_capacity(2);
        for y in extrema.into_iter().flatten() {
            if y != x && !distinct_extrema.contains(&y) {
                distinct_extrema.push(y);
            }
        }
        for y in &distinct_extrema {
            let (olp, clp) = self.evaluate_values(y);
            if !within((olp - clp).abs(), LP_TOL) {
                return Err(ArbitrationErr::Contradiction);
            }
        }

        // One-nat local trust-region scaling along `v`.
        let scale = fmax_nan(1.0, claimed_c_v.abs());
        let w: Vec<f64> = v.iter().map(|&vi| vi / scale).collect();
        let claimed_c = claimed_c_v / scale;
        let claimed_o = claimed_o_v / scale;

        // Optimal step minimizing `M_5 (h/2)^4 / 288 + 3 eta / (h/2)` at 1-nat nominal `M_5 = 1`.
        let eta_c = UNIT_ROUNDOFF * fmax_nan(1.0, pair.compiled_lp.abs());
        let eta_o = UNIT_ROUNDOFF * fmax_nan(1.0, pair.oracle_lp.abs());
        let eta = fmax_nan(eta_c, eta_o);
        let eta_delta = eta_c + eta_o;
        let h = fmin_nan((6912.0 * eta).powf(0.2), 1.0);
        if !(h > 0.0 && h.is_finite()) {
            return Err(ArbitrationErr::Contradiction);
        }

        let stencil_value_err = |olp: f64, clp: f64| -> ArbitrationErr {
            let lp_mag = fmax_nan(olp.abs(), clp.abs());
            if olp.is_finite()
                && clp.is_finite()
                && within(
                    (olp - clp).abs(),
                    LP_STENCIL_ROUNDING_FACTOR * UNIT_ROUNDOFF * lp_mag,
                )
            {
                ArbitrationErr::Unresolved
            } else {
                ArbitrationErr::Contradiction
            }
        };

        let mut saw_unresolved = false;

        // If no distinct extremizing draws were checked, spend the remaining 2 calls on an outer
        // symmetric value check at `min(1, 2h)` so certification / singleton audits also test
        // paired value agreement beyond the Richardson stencil. Check BOTH sides before ever
        // returning `Unresolved`, giving `Contradiction` strict precedence.
        if distinct_extrema.is_empty() {
            let outer = fmin_nan(2.0 * h, 1.0);
            for sign in [1.0, -1.0] {
                let y: Vec<f64> = x
                    .iter()
                    .zip(&w)
                    .map(|(&xi, &wi)| xi + sign * outer * wi)
                    .collect();
                if !y.iter().all(|v| v.is_finite()) {
                    return Err(ArbitrationErr::Contradiction);
                }
                if y == x {
                    saw_unresolved = true;
                    continue;
                }
                let (olp, clp) = self.evaluate_values(&y);
                if !within((olp - clp).abs(), LP_TOL) {
                    match stencil_value_err(olp, clp) {
                        ArbitrationErr::Contradiction => return Err(ArbitrationErr::Contradiction),
                        ArbitrationErr::Unresolved => saw_unresolved = true,
                    }
                }
            }
        }

        // Three nested symmetric pairs: `h`, `h/2`, `h/4` (6 calls). Always check both `+r` and
        // `-r` sides (and all radii) before yielding `Unresolved`, so a rounding-sized mismatch on
        // one side can never shadow a concrete LP contradiction or `NaN`/`±inf` on the other side.
        let radii = [h, 0.5 * h, 0.25 * h];
        let mut d_c = [0.0; 3];
        let mut d_delta = [0.0; 3];
        let mut node_err_c = [0.0; 3];
        let mut node_err_d = [0.0; 3];
        for (k, &r) in radii.iter().enumerate() {
            let y_plus: Vec<f64> = x.iter().zip(&w).map(|(&xi, &wi)| xi + r * wi).collect();
            let y_minus: Vec<f64> = x.iter().zip(&w).map(|(&xi, &wi)| xi - r * wi).collect();
            if !y_plus.iter().all(|v| v.is_finite()) || !y_minus.iter().all(|v| v.is_finite()) {
                return Err(ArbitrationErr::Contradiction);
            }
            if y_plus == x || y_minus == x {
                for y in [&y_plus, &y_minus] {
                    if y.as_slice() != x {
                        let (olp, clp) = self.evaluate_values(y);
                        if !within((olp - clp).abs(), LP_TOL)
                            && matches!(stencil_value_err(olp, clp), ArbitrationErr::Contradiction)
                        {
                            return Err(ArbitrationErr::Contradiction);
                        }
                    }
                }
                saw_unresolved = true;
                continue;
            }
            let (olp_p, clp_p) = self.evaluate_values(&y_plus);
            let (olp_m, clp_m) = self.evaluate_values(&y_minus);
            let dp = olp_p - clp_p;
            let dm = olp_m - clp_m;
            let mut pair_unresolved = false;
            if !within(dp.abs(), LP_TOL) {
                match stencil_value_err(olp_p, clp_p) {
                    ArbitrationErr::Contradiction => return Err(ArbitrationErr::Contradiction),
                    ArbitrationErr::Unresolved => pair_unresolved = true,
                }
            }
            if !within(dm.abs(), LP_TOL) {
                match stencil_value_err(olp_m, clp_m) {
                    ArbitrationErr::Contradiction => return Err(ArbitrationErr::Contradiction),
                    ArbitrationErr::Unresolved => pair_unresolved = true,
                }
            }
            if pair_unresolved {
                saw_unresolved = true;
                continue;
            }
            d_c[k] = (clp_p - clp_m) / (2.0 * r);
            d_delta[k] = (dp - dm) / (2.0 * r);
            let mut err_c = 0.0;
            let mut err_d = 0.0;
            for i in 0..x.len() {
                let pos_err =
                    ((y_plus[i] - x[i]) - r * w[i]).abs() + ((x[i] - y_minus[i]) - r * w[i]).abs();
                err_c += pos_err * pair.compiled_grad[i].abs();
                err_d += pos_err * e[i].abs();
            }
            node_err_c[k] = err_c / (2.0 * r);
            node_err_d[k] = err_d / (2.0 * r);
        }

        if saw_unresolved {
            return Err(ArbitrationErr::Unresolved);
        }

        let r_c_coarse = (4.0 * d_c[1] - d_c[0]) / 3.0;
        let r_c_fine = (4.0 * d_c[2] - d_c[1]) / 3.0;
        let r_d_coarse = (4.0 * d_delta[1] - d_delta[0]) / 3.0;
        let r_d_fine = (4.0 * d_delta[2] - d_delta[1]) / 3.0;

        let u_c = (r_c_fine - r_c_coarse).abs() / 15.0
            + 3.0 * eta_c / (0.5 * h)
            + (4.0 * node_err_c[2] + node_err_c[1]) / 3.0
            + (x.len() as f64) * UNIT_ROUNDOFF * claimed_c.abs();
        let u_d = (r_d_fine - r_d_coarse).abs() / 15.0
            + 3.0 * eta_delta / (0.5 * h)
            + (4.0 * node_err_d[2] + node_err_d[1]) / 3.0;

        let rem_budget = LP_TOL - pair.lp_diff().abs();
        let delta_ok = within(r_d_fine.abs() + u_d, rem_budget);
        let force_ok = within((r_c_fine - claimed_c).abs() + u_c, LP_TOL);
        if delta_ok && force_ok {
            if (r_c_fine - claimed_o).abs() > u_c + u_d + LP_TOL {
                self.overruled += 1;
            }
            return Ok(());
        }
        // Only mark unresolved when every value check agreed within `LP_TOL` and finite
        // differences did NOT cleanly separate a delta or compiled-force contradiction beyond
        // their own numerical uncertainty bars (allowing `LP_STENCIL_ROUNDING_FACTOR` ULPs of
        // multi-term summation rounding in `lp` when `|lp|` is huge).
        let u_d_contra = u_d + 3.0 * LP_STENCIL_ROUNDING_FACTOR * eta_delta / (0.5 * h);
        let u_c_contra = u_c + 3.0 * LP_STENCIL_ROUNDING_FACTOR * eta_c / (0.5 * h);
        let delta_contradicted = !r_d_fine.is_finite()
            || !u_d_contra.is_finite()
            || r_d_fine.abs() > rem_budget + u_d_contra;
        let force_contradicted = !r_c_fine.is_finite()
            || !u_c_contra.is_finite()
            || (r_c_fine - claimed_c).abs() > LP_TOL + u_c_contra;
        if delta_contradicted || force_contradicted {
            Err(ArbitrationErr::Contradiction)
        } else {
            Err(ArbitrationErr::Unresolved)
        }
    }

    /// Whether the unconfirmed certification probe `x` says nothing about the lift. A wrong lift
    /// differs from the oracle by a smooth function, rounding by erratic amounts. A failed
    /// compiled-force check or observed LP contradiction is never excused as oracle noise.
    fn rounding_explains(&mut self, x: &[f64], pair: &Pair) -> bool {
        if !pair.oracle_lp.is_finite() && !pair.compiled_lp.is_finite() {
            return true;
        }
        if pair.oracle_lp == f64::NEG_INFINITY {
            return self.fails_by_rounding(x);
        }
        if !pair.same_value() {
            let erratic = self.value_noise_scan(x, pair);
            return within(pair.lp_diff().abs(), NOISE_FACTOR * erratic);
        }
        false
    }

    /// Whether the oracle, which rejects `x`, does so for lack of precision: walking from the
    /// origin to `x`, its values are already wrong by rounding shortly before the edge. (Stan's
    /// Cholesky-correlation transform rounds small diagonal entries to 0.)
    fn fails_by_rounding(&mut self, x: &[f64]) -> bool {
        let at = |t: f64| -> Vec<f64> { x.iter().map(|x| t * x).collect() };
        self.checks += EDGE_CALLS as u64;
        self.check_evals += EDGE_CALLS as u64;
        let (mut inside, mut outside) = (0.0, 1.0);
        for _ in 0..EDGE_CALLS {
            let t = 0.5 * (inside + outside);
            if self.oracle_log_density(&at(t)).is_finite() {
                inside = t;
            } else {
                outside = t;
            }
        }
        // Not so close that the scan crosses the edge.
        let x = at(0.95 * inside);
        let pair = self.evaluate(&x);
        let erratic = self.value_noise_scan(&x, &pair);
        !pair.same_value() && within(pair.lp_diff().abs(), NOISE_FACTOR * erratic)
    }

    /// Estimate the erratic (fourth-difference) part of `oracle_lp - compiled_lp` along `x`,
    /// used only during certification to distinguish rounding noise from a smooth mismatch.
    fn value_noise_scan(&mut self, x: &[f64], pair: &Pair) -> f64 {
        const HALF: usize = SCAN_CALLS / 2;
        self.checks += SCAN_CALLS as u64;
        self.check_evals += 2 * SCAN_CALLS as u64;
        let mut diff = [pair.lp_diff(); SCAN_CALLS + 1];
        for k in (0..=SCAN_CALLS).filter(|k| *k != HALF) {
            #[allow(clippy::cast_precision_loss)]
            let t = (k as f64 - HALF as f64) * SCAN_STEP;
            let y: Vec<f64> = x.iter().map(|&xi| xi + t * xi).collect();
            diff[k] = self.oracle_log_density(&y) - self.log_density(&y);
        }
        // Fourth differences cancel what is smooth and amplify independent errors, by the
        // factor sqrt(1 + 16 + 36 + 16 + 1).
        let fourth = diff.windows(5).map(|d| {
            let sum = d[0] - 4.0 * d[1] + 6.0 * d[2] - 4.0 * d[3] + d[4];
            sum * sum / 70.0
        });
        #[allow(clippy::cast_precision_loss)]
        let n = (SCAN_CALLS - 3) as f64;
        (fourth.sum::<f64>() / n).sqrt()
    }
}

/// Outcome of [`CompiledTarget::arbitrate_gradient`] when arbitration fails.
enum ArbitrationErr {
    /// A concrete value or force discrepancy was observed beyond numerical uncertainty.
    Contradiction,
    /// All evaluated values agreed within `LP_TOL`, but finite-difference roundoff exceeded budget.
    Unresolved,
}

/// Outcome of [`CompiledTarget::confirm_detailed`] when a point is not confirmed.
enum ConfirmErr {
    /// A concrete discrepancy was observed; never excuse via per-coordinate gradient rounding.
    Contradiction(String),
    /// Value matched everywhere evaluated, and gradient arbitration was numerically unresolved.
    UnresolvedGradient(String),
}

impl ConfirmErr {
    fn into_message(self) -> String {
        match self {
            Self::Contradiction(msg) | Self::UnresolvedGradient(msg) => msg,
        }
    }
}

/// Both evaluations at one point.
struct Pair {
    oracle_lp: f64,
    compiled_lp: f64,
    oracle_grad: Vec<f64>,
    compiled_grad: Vec<f64>,
}

impl Pair {
    fn lp_diff(&self) -> f64 {
        self.oracle_lp - self.compiled_lp
    }

    fn same_value(&self) -> bool {
        within(self.lp_diff().abs(), LP_TOL)
    }

    /// Whether every coordinate's gradient discrepancy is explained by its own `f64` rounding
    /// (`<= GRAD_ROUNDING_FACTOR * u * (1 + ln max(1, |g_i|)) * |g_i|`) up to a residual vector
    /// whose reference-scale linearized log-density shift still fits inside `LP_TOL`.
    ///
    /// Strictly per-coordinate: a huge gradient on coordinate `j` never masks a discrepancy on
    /// a smaller coordinate `i`.
    fn gradient_below_resolution(&self) -> bool {
        if !self.same_value() {
            return false;
        }
        let mut residual = Vec::with_capacity(self.oracle_grad.len());
        for (&go, &gc) in self.oracle_grad.iter().zip(&self.compiled_grad) {
            if !go.is_finite() || !gc.is_finite() {
                return false;
            }
            let mag = fmax_nan(go.abs(), gc.abs());
            let ulp_bound =
                GRAD_ROUNDING_FACTOR * UNIT_ROUNDOFF * (1.0 + fmax_nan(mag, 1.0).ln()) * mag;
            if !ulp_bound.is_finite() {
                return false;
            }
            residual.push(fmax_nan((go - gc).abs() - ulp_bound, 0.0));
        }
        within(
            self.lp_diff().abs() + probe_ref_sd() * scaled_norm(&residual),
            LP_TOL,
        )
    }

    fn grad_diffs(&self) -> impl Iterator<Item = f64> {
        let grads = self.oracle_grad.iter().zip(&self.compiled_grad);
        grads.map(|(a, b)| a - b)
    }
}

/// Scaled Euclidean norm avoiding intermediate overflow/underflow; returns `NaN` or `inf` if any
/// entry is non-finite.
fn scaled_norm(xs: &[f64]) -> f64 {
    let top = max_abs(xs.iter().copied());
    if !top.is_finite() || top == 0.0 {
        return top;
    }
    let sum_sq: f64 = xs.iter().map(|&x| (x / top).powi(2)).sum();
    top * sum_sq.sqrt()
}

/// Scaled norm and unit direction `xs / ||xs||_2`; `None` if zero, subnormal, or non-finite.
fn scaled_unit_direction(xs: &[f64]) -> Option<(f64, Vec<f64>)> {
    let top = max_abs(xs.iter().copied());
    if !top.is_normal() {
        return None;
    }
    let scaled: Vec<f64> = xs.iter().map(|&x| x / top).collect();
    let unit_norm = scaled.iter().map(|&s| s * s).sum::<f64>().sqrt();
    let full_norm = top * unit_norm;
    if !(unit_norm.is_normal() && full_norm.is_normal()) {
        return None;
    }
    let dir = scaled.into_iter().map(|s| s / unit_norm).collect();
    Some((full_norm, dir))
}

/// `0 <= diff <= bound` for finite numbers; NaN, negative values, and infinities never pass.
fn within(diff: f64, bound: f64) -> bool {
    diff.is_finite() && bound.is_finite() && diff >= 0.0 && diff <= bound
}

/// Largest magnitude; NaN if any value is.
fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, |m, v| if v.abs() <= m { m } else { v.abs() + 0.0 * m })
}

impl Target for CompiledTarget<'_> {
    fn dim(&self) -> usize {
        self.density.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        SCRATCH.with_borrow_mut(|s| self.density.log_density(x, s)) + self.offset
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        SCRATCH.with_borrow_mut(|s| self.density.log_density_grad(x, grad, s)) + self.offset
    }
    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        Some(Box::new(CompiledLocalEval {
            density: &self.density,
            offset: self.offset,
            scratch: DensityScratch::default(),
        }))
    }
    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if let Some(peel) = &self.peel {
            let d = peel.dim;
            if x.len() != d || v.len() != d || hvp_out.len() != d {
                hvp_out.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            let z = peel_u_to_z(peel, x);
            let mut dir_z = vec![0.0; d];
            simd::gemv_row_major(&peel.matrix_a_inv, d, d, v, &mut dir_z);
            if !simd::all_finite(&z) || !simd::all_finite(&dir_z) {
                hvp_out.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            let mut hvp_z = vec![0.0; d];
            let lp_z = self.oracle.log_density_hvp(&z, &dir_z, &mut hvp_z)?;
            self.hvps.fetch_add(1, Ordering::Relaxed);
            if !lp_z.is_finite() || !simd::all_finite(&hvp_z) {
                hvp_out.fill(0.0);
                return Some(f64::NEG_INFINITY);
            }
            hvp_out.fill(0.0);
            simd::gemv_t_accum_strided(&peel.matrix_a_inv, d, d, d, &hvp_z, hvp_out);
            let total = lp_z - peel.log_abs_det_a;
            if total.is_finite() && simd::all_finite(hvp_out) {
                Some(total)
            } else {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
        } else {
            let lp = self.oracle.log_density_hvp(x, v, hvp_out)?;
            self.hvps.fetch_add(1, Ordering::Relaxed);
            Some(lp)
        }
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.oracle.normalization()
    }
    fn param_names(&self) -> Vec<String> {
        self.oracle.param_names()
    }
}

struct CompiledLocalEval<'a> {
    density: &'a CompiledDensity,
    offset: f64,
    scratch: DensityScratch,
}

impl LocalTargetEval for CompiledLocalEval<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.density.dim()
    }

    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        self.density.log_density(x, &mut self.scratch) + self.offset
    }

    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.density.log_density_grad(x, grad, &mut self.scratch) + self.offset
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicU64, Ordering};

    use numenomics_ir::ModelGraph;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

    use super::*;
    use crate::cascade::engine::{CascadeConfig, CascadeOutput, run_cascade_with_model};
    use crate::target::FnTarget;

    /// `x_0 ~ normal(8, 1)`, `x_{1..3} ~ normal(0, exp(x_0 / 8))`.
    fn model() -> FactorGraph {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[4], false).unwrap();
        let args = [g.var(x, 0), Expr::c(8.0), Expr::c(1.0)];
        g.add_factor("x0", FactorKind::Normal, &args).unwrap();
        for j in 1..4 {
            let scale = (g.var(x, 0) * Expr::c(0.125)).exp();
            let args = [g.var(x, j), Expr::c(0.0), scale];
            g.add_factor(format!("x{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        g
    }

    /// The model above up to a constant, plus `-weight (x_0 - knot)^2` beyond `knot`, with
    /// optional defects.
    struct Oracle {
        /// Added to the first gradient entry only.
        grad_error: f64,
        /// Size of the pseudorandom error of the log-density beyond `x_0 = 1`.
        noise: f64,
        /// The oracle rejects larger `x_0`.
        edge: f64,
        /// Height of a narrow mode at `x_0 = 8`.
        spike: f64,
        graph: FactorGraph,
        weight: f64,
        knot: f64,
        calls: AtomicU64,
    }

    impl Target for Oracle {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.log_density_grad(x, &mut [0.0; 4])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if x[0] > self.edge {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let lp = self.graph.eval_log_density_grad(x, grad).unwrap();
            let excess = (x[0] - self.knot).max(0.0);
            grad[0] -= 2.0 * self.weight * excess;
            grad[0] += self.grad_error;
            let noise = if x[0] > 1.0 { (x[0] * 1e17).sin() } else { 0.0 };
            let z = (x[0] - 8.0) / 0.01;
            let spike = self.spike * (-0.5 * z * z).exp();
            grad[0] -= spike * z / 0.01;
            lp + 3.5 - self.weight * excess * excess + self.noise * noise + spike
        }
    }

    /// Run on the lifted model; returns the output, the mean of `x_0` and the oracle calls.
    fn run(weight: f64, knot: f64, max_evals: usize) -> (CascadeOutput, f64, u64) {
        run_on(oracle(weight, knot), max_evals)
    }

    fn oracle(weight: f64, knot: f64) -> Oracle {
        Oracle {
            grad_error: 0.0,
            noise: 0.0,
            edge: f64::INFINITY,
            spike: 0.0,
            graph: model(),
            weight,
            knot,
            calls: AtomicU64::new(0),
        }
    }

    fn run_on(oracle: Oracle, max_evals: usize) -> (CascadeOutput, f64, u64) {
        let lifted = ModelGraph::from_factor_graph("test", model());
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 1000,
            seed: 3,
            max_evals,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&oracle, Some(&lifted), &cfg);
        assert!(!out.abstained, "{:?}", out.abstain_reason);
        let xs: Vec<f64> = out.chains.iter().flatten().map(|x| x[0]).collect();
        #[allow(clippy::cast_precision_loss)]
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        (out, mean, oracle.calls.into_inner())
    }

    fn has_note(out: &CascadeOutput, text: &str) -> bool {
        out.diagnostics.notes.iter().any(|n| n.contains(text))
    }

    /// Oracle calls of a run without mismatches.
    const CALLS: u64 = PROBE_SCALES.len() as u64 + 2 * AUDITS_PER_CHAIN;

    #[test]
    fn matching_lift_is_sampled_with_only_the_checks_on_the_oracle() {
        let (out, mean, calls) = run(0.0, 0.0, 0);
        assert!(out.diagnostics.compiled_density_active);
        assert_eq!(calls, CALLS);
        assert_eq!(out.diagnostics.oracle_evals, calls);
        assert!(out.diagnostics.total_evals > 10 * calls);
        assert!((mean - 8.0).abs() < 0.2, "{mean}");
    }

    #[test]
    fn wrong_lift_is_rejected_at_the_probes() {
        // Beyond the knot at 0 the oracle is centred at `8 / (1 + 2 w)`.
        let (out, mean, calls) = run(0.5, 0.0, 0);
        assert!(!out.diagnostics.compiled_density_active);
        assert!(has_note(&out, "Compiled density not used"), "{out:?}");
        assert!(calls > 1000 && calls <= out.diagnostics.oracle_evals);
        // A graph that contradicts the oracle gives no structure either.
        assert_eq!(out.diagnostics.whitebox_source_ppl, None);
        assert!((mean - 4.0).abs() < 0.2, "{mean}");
    }

    #[test]
    fn lift_that_is_wrong_only_where_the_sampler_goes_is_caught_by_the_audit() {
        // No probe reaches `x_0 = 7`, but the draws do.
        let (out, mean, _) = run(50.0, 7.0, 0);
        assert!(!out.diagnostics.compiled_density_active);
        assert!(has_note(&out, "discarded after sampling"), "{out:?}");
        assert!(mean < 7.2, "draws follow the lift, not the oracle: {mean}");
    }

    /// Certify the model against `oracle`; returns the target with the result.
    fn certified(oracle: &Oracle) -> (CompiledTarget<'_>, Result<(), String>) {
        let density = CompiledDensity::compile(&model()).unwrap();
        let mut compiled = CompiledTarget::new(oracle, density);
        let result = compiled.certify(3);
        (compiled, result)
    }

    #[test]
    fn oracle_gradient_that_contradicts_its_own_values_is_overruled() {
        let wrong = Oracle {
            grad_error: 0.5,
            ..oracle(0.0, 0.0)
        };
        let (out, mean, calls) = run_on(wrong, 0);
        assert!(out.diagnostics.compiled_density_active, "{out:?}");
        assert!(has_note(&out, "contradicts finite differences"), "{out:?}");
        assert_eq!(calls, CALLS * (1 + SCAN_CALLS as u64));
        assert_eq!(out.diagnostics.oracle_evals, calls);
        assert!((mean - 8.0).abs() < 0.2, "{mean}");

        // Both gradients are wrong here: the values differ as well beyond the knot.
        let both = Oracle {
            grad_error: 0.5,
            ..oracle(0.5, 0.0)
        };
        assert!(certified(&both).1.is_err());
    }

    #[test]
    fn wrong_compiled_gradient_is_not_excused_by_a_wrong_oracle_gradient() {
        // The lift misses a term that the values show too little of to be told apart, but
        // whose slope they do show.
        for grad_error in [0.0, 1e-2] {
            let oracle = Oracle {
                grad_error,
                ..oracle(5.0, 7.997)
            };
            let (mut compiled, result) = certified(&oracle);
            assert_eq!(result, Ok(()));
            let draws = vec![vec![vec![8.0, 0.1, 0.2, 0.3]]];
            let error = compiled.audit(&draws, false).unwrap_err();
            assert!(error.contains("gradient"), "{error}");
        }
    }

    #[test]
    fn compiled_gradient_that_contradicts_its_own_values_is_rejected() {
        let oracle = oracle(0.0, 0.0);
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        let x = [8.0, 0.1, 0.2, 0.3];
        let mut pair = compiled.evaluate(&x);
        assert_eq!(compiled.confirm(&x, &pair, None), Ok(()));
        pair.compiled_grad[1] += 0.5;
        assert!(compiled.confirm(&x, &pair, None).is_err());
        assert!(!compiled.rounding_explains(&x, &pair));
        assert_eq!(compiled.overruled(), 0);
    }

    /// A gradient too large to tell a direction from is no evidence for the lift.
    #[test]
    fn overflowing_gradient_difference_is_rejected() {
        let oracle = oracle(0.0, 0.0);
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        let x = [8.0, 0.1, 0.2, 0.3];
        let mut pair = compiled.evaluate(&x);
        pair.compiled_grad[1] = 1e200;
        assert!(compiled.confirm(&x, &pair, None).is_err());
        assert!(!compiled.rounding_explains(&x, &pair));
    }

    /// `x_0 ~ normal(8, 1)`, and four wide coordinates that the sampler integrates out. Their
    /// conditional means come from the gradient at 0, so that `grad_error` moves them.
    fn run_collapsed(grad_error: f64) -> CascadeOutput {
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[5], false).unwrap();
        let args = [g.var(x, 0), Expr::c(8.0), Expr::c(1.0)];
        g.add_factor("x0", FactorKind::Normal, &args).unwrap();
        for j in 1..5 {
            let scale = Expr::c(1e6) * (g.var(x, 0) * Expr::c(0.125)).exp();
            let args = [g.var(x, j), Expr::c(0.0), scale];
            g.add_factor(format!("x{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        let lifted = ModelGraph::from_factor_graph("test", g.clone());
        let grad = move |x: &[f64], grad: &mut [f64]| {
            let lp = g.eval_log_density_grad(x, grad).unwrap();
            grad[1] += grad_error;
            lp
        };
        let value = grad.clone();
        let target = FnTarget::new(5, move |x: &[f64]| value(x, &mut [0.0; 5]), grad);
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 200,
            seed: 3,
            ..CascadeConfig::default()
        };
        run_cascade_with_model(&target, Some(&lifted), &cfg)
    }

    #[test]
    fn collapsed_draws_need_a_gradient_that_is_exact_on_the_scale_of_the_posterior() {
        let out = run_collapsed(0.0);
        assert!(out.diagnostics.compiled_density_active, "{out:?}");
        assert_eq!(out.diagnostics.whitebox_schur_eliminated, 4);
        // Tiny next to the other gradient entries, but a hundredth of a standard deviation; and
        // an error that finite differences would blame on the target.
        for grad_error in [5e-9, 1e-3] {
            let out = run_collapsed(grad_error);
            assert!(!out.diagnostics.compiled_density_active, "{grad_error}");
            assert!(has_note(&out, "gradient differs"), "{out:?}");
            assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
        }
    }

    #[test]
    fn noise_excuses_probes_but_never_draws() {
        let noisy = |weight: f64| Oracle {
            noise: 1e-3,
            ..oracle(weight, 0.0)
        };
        let correct = noisy(0.0);
        let (mut compiled, result) = certified(&correct);
        assert_eq!(result, Ok(()));
        let draws = vec![vec![vec![8.0, 0.1, 0.2, 0.3]; 100]];
        let error = compiled.audit(&draws, false).unwrap_err();
        assert!(error.contains("log-density differs"), "{error}");
        // A probe is not excused if it differs by more than the noise.
        assert!(certified(&noisy(0.1)).1.is_err());
    }

    #[test]
    fn a_draw_outside_the_support_is_never_released() {
        // The edge is real, but the noise before it makes it look like rounding at a probe.
        let oracle = Oracle {
            noise: 1e-3,
            edge: 3.0,
            ..oracle(0.0, 0.0)
        };
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        let draws = vec![vec![vec![0.5; 4], vec![4.0, 0.1, 0.2, 0.3]]];
        assert!(compiled.audit(&draws, false).is_err());
        assert_eq!(compiled.audit(&[vec![vec![0.5; 4]]], false), Ok(()));
        assert!(compiled.audit(&[vec![]], false).is_err());
    }

    #[test]
    fn a_missing_mode_narrower_than_the_scan_is_not_excused() {
        let oracle = Oracle {
            spike: 10.0,
            ..oracle(0.0, 0.0)
        };
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        for x0 in [7.99, 8.0, 8.01] {
            // One good draw does not make up for it, nor does another chain.
            let bad = vec![vec![7.0, 0.1, 0.2, 0.3], vec![x0, 0.1, 0.2, 0.3]];
            let good = vec![vec![7.0, 0.1, 0.2, 0.3]; 20];
            assert!(compiled.audit(&[good, bad], false).is_err());
        }
    }

    #[test]
    fn a_finite_budget_covers_the_checks_and_the_rerun() {
        for weight in [0.0, 50.0] {
            let (out, _, calls) = run(weight, 7.0, 40_000);
            let diag = &out.diagnostics;
            assert_eq!(diag.max_evals, 40_000);
            assert_eq!(diag.compiled_density_active, weight == 0.0);
            assert!(calls <= diag.oracle_evals, "{calls} {}", diag.oracle_evals);
            assert!(diag.total_evals <= 40_000, "{}", diag.total_evals);
            // The discarded run counts as well.
            assert!(diag.total_evals > 2 * 1000 + diag.oracle_evals);
        }
    }

    #[test]
    fn a_budget_used_up_by_a_discarded_run_leaves_no_draws() {
        let oracle = oracle(50.0, 7.0);
        let lifted = ModelGraph::from_factor_graph("test", model());
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 1_000_000,
            seed: 3,
            max_evals: 10_000,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&oracle, Some(&lifted), &cfg);
        let diag = &out.diagnostics;
        assert!(diag.total_evals <= 10_000, "{}", diag.total_evals);
        assert!(oracle.calls.into_inner() <= diag.oracle_evals);
        assert!(has_note(&out, "discarded after sampling"), "{out:?}");
        let xs = || out.chains.iter().flatten().map(|x| x[0]);
        #[allow(clippy::cast_precision_loss)]
        let mean = xs().sum::<f64>() / xs().count() as f64;
        assert!(out.abstained || mean < 7.2, "{mean}");
    }

    #[test]
    fn sub_micro_oracle_gradient_truncation_does_not_discard_exact_lift() {
        // Mirrors Stan Math's `bernoulli_logit_lpmf` `cutoff = 20.0` partial truncation (~2e-7).
        let truncated = Oracle {
            grad_error: 3e-7,
            ..oracle(0.0, 0.0)
        };
        let (out, mean, calls) = run_on(truncated, 0);
        assert!(out.diagnostics.compiled_density_active, "{out:?}");
        assert_eq!(calls, CALLS);
        assert!((mean - 8.0).abs() < 0.2, "{mean}");
    }

    #[test]
    fn collapsed_rejects_unresolved_zero_spread_coordinate() {
        let truncated = Oracle {
            grad_error: 1e-6,
            ..oracle(0.0, 0.0)
        };
        let (mut compiled, result) = certified(&truncated);
        assert_eq!(result, Ok(()));
        // Constant chain has zero spread on coordinate 0 while `e[0] != 0`.
        let draws = vec![vec![vec![8.0, 0.1, 0.2, 0.3]; 10]];
        assert!(compiled.audit(&draws, true).is_err());
    }

    #[test]
    fn steep_gradient_arbitration_uses_one_nat_trust_region() {
        // Steep curvature (gradient ~ 1e6) with a 5e-4 oracle gradient error exceeding the
        // posterior budget: fixed `h = 0.01` would step ~1e4 nats, whereas 1-nat trust-region
        // Richardson arbitration confirms the exact compiled lift cleanly.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "x0",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1e-3)],
        )
        .unwrap();
        g.add_factor(
            "x1",
            FactorKind::Normal,
            &[g.var(x, 1), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        let g_eval = g.clone();
        let grad = move |pt: &[f64], out: &mut [f64]| {
            let lp = g_eval.eval_log_density_grad(pt, out).unwrap();
            out[0] += 5e-4;
            lp
        };
        let value = grad.clone();
        let target = FnTarget::new(2, move |pt: &[f64]| value(pt, &mut [0.0; 2]), grad);
        let density = CompiledDensity::compile(&g).unwrap();
        let mut compiled = CompiledTarget::new(&target, density);
        let draws = vec![vec![vec![1.0, 0.0], vec![1.0 + 1e-3, 0.2]]];
        assert_eq!(compiled.audit(&draws, false), Ok(()));
    }

    #[test]
    fn extremizing_observed_draw_exposes_discrepancy_hidden_locally() {
        // Exact at `x_0 = 0.0` (with an oracle gradient perturbation triggering arbitration),
        // wrong only at another returned draw `x_0 = 8.0` that is the extremizing draw in `B_x`.
        let oracle = Oracle {
            grad_error: 0.5,
            ..oracle(50.0, 7.0)
        };
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        // Only index 0 (`x_0 = 0.0`) is audited first; index 1 (`x_0 = 8.0`) is caught by the
        // extremizing-draw check during arbitration at index 0.
        let draws = vec![vec![
            vec![0.0, 0.1, 0.2, 0.3],
            vec![8.0, 0.1, 0.2, 0.3],
            vec![0.1, 0.1, 0.2, 0.3],
        ]];
        assert!(compiled.audit(&draws, false).is_err());
    }

    fn make_dense_salt(d: usize) -> (Vec<f64>, Vec<f64>, String, String) {
        let mut a = vec![0.0_f64; d * d];
        let mut b = vec![0.0_f64; d];
        for i in 0..d {
            b[i] = 0.25 * ((i as f64) * 0.37).sin() - 0.15;
            for j in 0..d {
                let off = 0.04 * (((i * 7 + j * 13) as f64) * 0.23).sin() / (d as f64).sqrt();
                a[i * d + j] = if i == j {
                    1.25 + 0.3 * ((i as f64) * 0.19).cos() + off
                } else {
                    off
                };
            }
        }
        let rows: Vec<String> = (0..d)
            .map(|i| {
                let row: Vec<String> = (0..d).map(|j| format!("{}", a[i * d + j])).collect();
                format!("[{}]", row.join(","))
            })
            .collect();
        let b_str: Vec<String> = b.iter().map(|v| format!("{v}")).collect();
        (
            a,
            b,
            format!("[{}]", rows.join(",")),
            format!("[{}]", b_str.join(",")),
        )
    }

    fn salted_funnel_mir_and_oracle(d: usize) -> (ModelGraph, SaltedFunnelOracle) {
        let (a, b, a_json, b_json) = make_dense_salt(d);
        let mir = r"
        ((input_vars
          ((D <opaque> SInt)
           (A <opaque> (SMatrix AoS (Var D) (Var D)))
           (b <opaque> (SVector AoS (Var D)))))
         (prepare_data
          ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))))
         (log_prob
          ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
           (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
            (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A) (Var z))) (Var b))))))
           (Decl (decl_adtype AutoDiffable) (decl_id tau) (decl_type (Sized SReal))
            (initialize (Assign (Indexed (Var u) ((Single (Lit Int 1)))))))
           (Decl (decl_adtype AutoDiffable) (decl_id th) (decl_type (Sized (SVector AoS (FunApp (StanLib Minus__) ((Var D) (Lit Int 1))))))
            (initialize (Assign (Indexed (Var u) ((Between (Lit Int 2) (Var D)))))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var tau) (Lit Real 0.5) (Lit Real 1.0))))
           (TargetPE (FunApp (StanLib normal_lpdf)
            ((Var th) (Lit Real 0.0) (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real 0.2) (Var tau))))))))))
         (output_vars
          ((z <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
               (out_constrained_st (SVector AoS (Var D)))
               (out_block Parameters)
               (out_trans Identity))))))
        ";
        let data = format!(r#"{{"D":{d},"A":{a_json},"b":{b_json}}}"#);
        let mg = ModelGraph::from_stan_mir(mir, None, &data).unwrap();
        let oracle = SaltedFunnelOracle {
            d,
            a,
            b,
            constant_shift: 4.25,
            calls: AtomicU64::new(0),
        };
        (mg, oracle)
    }

    struct SaltedFunnelOracle {
        d: usize,
        a: Vec<f64>,
        b: Vec<f64>,
        constant_shift: f64,
        calls: AtomicU64,
    }

    impl Target for SaltedFunnelOracle {
        fn dim(&self) -> usize {
            self.d
        }
        fn log_density(&self, z: &[f64]) -> f64 {
            let mut g = vec![0.0; self.d];
            self.log_density_grad(z, &mut g)
        }
        fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let d = self.d;
            let mut u = vec![0.0; d];
            simd::gemv_row_major(&self.a, d, d, z, &mut u);
            for i in 0..d {
                u[i] += self.b[i];
            }
            let tau = u[0];
            let s = (0.2 * tau).exp();
            let inv_s2 = (-0.4 * tau).exp();
            let mut lp = -0.5 * (tau - 0.5).powi(2) + self.constant_shift;
            let mut gu = vec![0.0; d];
            gu[0] = -(tau - 0.5);
            for j in 1..d {
                lp += -0.5 * u[j] * u[j] * inv_s2 - 0.2 * tau;
                gu[0] += 0.2 * (u[j] * u[j] * inv_s2 - 1.0);
                gu[j] = -u[j] * inv_s2;
            }
            let _ = s;
            grad.fill(0.0);
            simd::gemv_t_accum_strided(&self.a, d, d, d, &gu, grad);
            lp
        }
    }

    fn salted_bnn_mir_and_oracle(n: usize, p: usize, h: usize) -> (ModelGraph, SaltedBnnOracle) {
        let d = (p + 1) * h;
        let (a, b, a_json, b_json) = make_dense_salt(d);
        let mut x_col_major = vec![0.0_f64; n * p];
        let mut y = vec![0.0_f64; n];
        let mut x_rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = Vec::with_capacity(p);
            for j in 0..p {
                let v = (((i * 11 + j * 5) as f64) * 0.31).sin();
                x_col_major[i + n * j] = v;
                row.push(format!("{v}"));
            }
            x_rows.push(format!("[{}]", row.join(",")));
            y[i] = ((i as f64) * 0.43).cos();
        }
        let y_json: Vec<String> = y.iter().map(|v| format!("{v}")).collect();
        let mir = r"
        ((input_vars
          ((D <opaque> SInt)
           (N <opaque> SInt)
           (P <opaque> SInt)
           (H <opaque> SInt)
           (A <opaque> (SMatrix AoS (Var D) (Var D)))
           (b <opaque> (SVector AoS (Var D)))
           (X <opaque> (SMatrix AoS (Var N) (Var P)))
           (y <opaque> (SVector AoS (Var N)))))
         (prepare_data
          ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id P) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id H) (decl_type (Sized SInt)) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var P)))) (initialize Default))
           (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
         (log_prob
          ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
           (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
            (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A) (Var z))) (Var b))))))
           (Decl (decl_adtype AutoDiffable) (decl_id W1) (decl_type (Sized (SMatrix AoS (Var P) (Var H))))
            (initialize (Assign (FunApp (StanLib to_matrix)
             ((Indexed (Var u) ((Between (Lit Int 1) (FunApp (StanLib Times__) ((Var P) (Var H))))))
              (Var P) (Var H))))))
           (Decl (decl_adtype AutoDiffable) (decl_id w2) (decl_type (Sized (SVector AoS (Var H))))
            (initialize (Assign (Indexed (Var u)
             ((Between (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var P) (Var H))) (Lit Int 1))) (Var D)))))))
           (Decl (decl_adtype AutoDiffable) (decl_id hidden) (decl_type (Sized (SMatrix AoS (Var N) (Var H))))
            (initialize (Assign (FunApp (StanLib tanh) ((FunApp (StanLib Times__) ((Var X) (Var W1))))))))
           (Decl (decl_adtype AutoDiffable) (decl_id pred) (decl_type (Sized (SVector AoS (Var N))))
            (initialize (Assign (FunApp (StanLib Times__) ((Var hidden) (Var w2))))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))
           (TargetPE (FunApp (StanLib normal_lpdf) ((Var y) (Var pred) (Lit Real 0.5))))))
         (output_vars
          ((z <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
               (out_constrained_st (SVector AoS (Var D)))
               (out_block Parameters)
               (out_trans Identity))))))
        ";
        let data = format!(
            r#"{{"D":{d},"N":{n},"P":{p},"H":{h},"A":{a_json},"b":{b_json},"X":[{}],"y":[{}]}}"#,
            x_rows.join(","),
            y_json.join(",")
        );
        let mg = ModelGraph::from_stan_mir(mir, None, &data).unwrap();
        let oracle = SaltedBnnOracle {
            d,
            n,
            p,
            h,
            a,
            b,
            x_col_major,
            y,
            constant_shift: -2.75,
            calls: AtomicU64::new(0),
        };
        (mg, oracle)
    }

    struct SaltedBnnOracle {
        d: usize,
        n: usize,
        p: usize,
        h: usize,
        a: Vec<f64>,
        b: Vec<f64>,
        x_col_major: Vec<f64>,
        y: Vec<f64>,
        constant_shift: f64,
        calls: AtomicU64,
    }

    impl Target for SaltedBnnOracle {
        fn dim(&self) -> usize {
            self.d
        }
        fn log_density(&self, z: &[f64]) -> f64 {
            let mut g = vec![0.0; self.d];
            self.log_density_grad(z, &mut g)
        }
        fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (d, n, p, h) = (self.d, self.n, self.p, self.h);
            let mut u = vec![0.0; d];
            simd::gemv_row_major(&self.a, d, d, z, &mut u);
            for i in 0..d {
                u[i] += self.b[i];
            }
            let w1 = &u[..p * h];
            let w2 = &u[p * h..];
            // Forward: hidden[i, k] = tanh(sum_j X[i, j] * W1[j + p * k]).
            let mut hidden = vec![0.0; n * h];
            let mut pred = vec![0.0; n];
            for k in 0..h {
                for i in 0..n {
                    let mut acc = 0.0;
                    for j in 0..p {
                        acc += self.x_col_major[i + n * j] * w1[j + p * k];
                    }
                    let t = acc.tanh();
                    hidden[i + n * k] = t;
                    pred[i] += t * w2[k];
                }
            }
            let mut lp = self.constant_shift;
            let mut gu = vec![0.0; d];
            for i in 0..d {
                lp -= 0.5 * u[i] * u[i];
                gu[i] = -u[i];
            }
            let inv_sig2 = 4.0; // sigma = 0.5 => 1 / sigma^2 = 4
            for i in 0..n {
                let r = self.y[i] - pred[i];
                lp -= 0.5 * inv_sig2 * r * r;
                let dpred = inv_sig2 * r;
                for k in 0..h {
                    let t = hidden[i + n * k];
                    gu[p * h + k] += dpred * t;
                    let dpre = dpred * w2[k] * (1.0 - t * t);
                    for j in 0..p {
                        gu[j + p * k] += dpre * self.x_col_major[i + n * j];
                    }
                }
            }
            grad.fill(0.0);
            simd::gemv_t_accum_strided(&self.a, d, d, d, &gu, grad);
            lp
        }
    }

    #[test]
    fn peeled_salted_100d_funnel_and_bnn_certify_audit_and_match_oracle() {
        use crate::cascade::engine::whitebox::StructuralPulledTarget;

        // 1. 100D salted hierarchical funnel (graph-compiled peeled path + Pass 1 funnel edges).
        let (mg_funnel, oracle_funnel) = salted_funnel_mir_and_oracle(100);
        let peel_funnel = mg_funnel.affine_peel.clone().expect("expected AffinePeel");
        assert!(peel_funnel.log_abs_det_a.abs() > 1.0);
        assert_eq!(mg_funnel.funnel_edges.len(), 99);
        let peeled_density_funnel = mg_funnel.compile_peeled_density().unwrap().unwrap();
        let mut compiled_funnel =
            CompiledTarget::new_peeled(&oracle_funnel, peeled_density_funnel, peel_funnel.clone());
        assert_eq!(compiled_funnel.certify(7), Ok(()));

        let pulled_peeled = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            &compiled_funnel,
            &mg_funnel,
            true,
            true,
            true,
        );
        let pulled_oracle =
            StructuralPulledTarget::from_model_graph(&oracle_funnel, &mg_funnel, true, true);
        assert!(pulled_peeled.peel_already_applied());
        assert!(!pulled_oracle.peel_already_applied());

        let mut test_draws_z = Vec::new();
        for k in 0..5 {
            let v: Vec<f64> = (0..100)
                .map(|i| 0.4 * (((i + 1) * (k + 3)) as f64 * 0.29).sin())
                .collect();
            let mut g_peeled = vec![0.0; 100];
            let mut g_oracle = vec![0.0; 100];
            let lp_peeled = pulled_peeled.log_density_grad(&v, &mut g_peeled);
            let lp_oracle = pulled_oracle.log_density_grad(&v, &mut g_oracle);
            assert!(
                (lp_peeled - lp_oracle).abs() < 1e-11,
                "100D funnel lp mismatch: {lp_peeled} vs {lp_oracle}"
            );
            assert!((pulled_peeled.log_density(&v) - pulled_oracle.log_density(&v)).abs() < 1e-11);
            let max_g_err = g_peeled
                .iter()
                .zip(&g_oracle)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_g_err < 1e-11,
                "100D funnel grad mismatch: {max_g_err:e}"
            );

            let z_peeled = pulled_peeled.push_forward_draw(&v);
            let z_oracle = pulled_oracle.push_forward_draw(&v);
            let max_z_err = z_peeled
                .iter()
                .zip(&z_oracle)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_z_err < 1e-13,
                "push_forward_draw mismatch: {max_z_err:e}"
            );
            test_draws_z.push(z_peeled);
        }
        assert_eq!(compiled_funnel.audit(&[test_draws_z], false), Ok(()));

        // 2. 100D salted BNN (P=9, H=10, N=24 => D=100; exercises `lift_density_peeled`).
        let (mg_bnn, oracle_bnn) = salted_bnn_mir_and_oracle(24, 9, 10);
        let peel_bnn = mg_bnn.affine_peel.clone().expect("expected BNN AffinePeel");
        assert!(peel_bnn.log_abs_det_a.abs() > 1.0);
        let peeled_density_bnn = mg_bnn.compile_peeled_density().unwrap().unwrap();
        let mut compiled_bnn =
            CompiledTarget::new_peeled(&oracle_bnn, peeled_density_bnn, peel_bnn.clone());
        assert_eq!(compiled_bnn.certify(11), Ok(()));

        let bnn_pulled_peeled = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            &compiled_bnn,
            &mg_bnn,
            true,
            true,
            true,
        );
        let bnn_pulled_oracle =
            StructuralPulledTarget::from_model_graph(&oracle_bnn, &mg_bnn, true, true);
        let mut bnn_draws_z = Vec::new();
        for k in 0..5 {
            let v: Vec<f64> = (0..100)
                .map(|i| 0.35 * (((i + 2) * (k + 5)) as f64 * 0.17).cos())
                .collect();
            let mut g_peeled = vec![0.0; 100];
            let mut g_oracle = vec![0.0; 100];
            let lp_peeled = bnn_pulled_peeled.log_density_grad(&v, &mut g_peeled);
            let lp_oracle = bnn_pulled_oracle.log_density_grad(&v, &mut g_oracle);
            assert!(
                (lp_peeled - lp_oracle).abs() < 1e-11,
                "100D BNN lp mismatch: {lp_peeled} vs {lp_oracle}"
            );
            let max_g_err = g_peeled
                .iter()
                .zip(&g_oracle)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_g_err < 1e-11, "100D BNN grad mismatch: {max_g_err:e}");
            let z_draw = bnn_pulled_peeled.push_forward_draw(&v);
            assert_eq!(z_draw, bnn_pulled_oracle.push_forward_draw(&v));
            bnn_draws_z.push(z_draw);
        }
        assert_eq!(compiled_bnn.audit(&[bnn_draws_z], false), Ok(()));

        // 3. End-to-end `run_cascade_with_model` on a 16D salted funnel verifies full
        //    sampling, oracle call count, and push_forward_chains in z-space.
        let (mg_small, oracle_small) = salted_funnel_mir_and_oracle(16);
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 42,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&oracle_small, Some(&mg_small), &cfg);
        assert!(!out.abstained, "{:?}", out.abstain_reason);
        assert!(
            out.diagnostics.compiled_density_active,
            "{:?}",
            out.diagnostics
        );
        assert!(out.diagnostics.whitebox_affine_peeled);
        let calls = oracle_small.calls.into_inner();
        assert_eq!(calls, CALLS);
        assert_eq!(out.diagnostics.oracle_evals, calls);

        // Verify returned draws are in z-space by mapping z -> u = A*z + b and checking mean(u[0]) ~ 0.5.
        let peel_small = mg_small.affine_peel.as_ref().unwrap();
        let u0s: Vec<f64> = out
            .chains
            .iter()
            .flatten()
            .map(|z| peel_z_to_u(peel_small, z)[0])
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let mean_u0 = u0s.iter().sum::<f64>() / u0s.len() as f64;
        assert!(
            (mean_u0 - 0.5).abs() < 0.4,
            "expected u[0] mean near 0.5, got {mean_u0}"
        );

        // 4. With `enable_whitebox_peel = false`, peeled density must NOT be used; falls back
        //    cleanly to z-space `CompiledDensity`.
        let (mg_nopeel, oracle_nopeel) = salted_funnel_mir_and_oracle(16);
        let cfg_nopeel = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 42,
            parallel_chains: false,
            enable_whitebox_peel: false,
            ..CascadeConfig::default()
        };
        let out_nopeel = run_cascade_with_model(&oracle_nopeel, Some(&mg_nopeel), &cfg_nopeel);
        assert!(!out_nopeel.abstained, "{:?}", out_nopeel.abstain_reason);
        assert!(out_nopeel.diagnostics.compiled_density_active);
        assert!(!out_nopeel.diagnostics.whitebox_affine_peeled);

        // 5. IntegralEstimate on a salted peeled model preserves the exact z-space logZ
        //    (including `-log|det A|`) relative to the raw oracle.
        let (mg_ie, oracle_ie) = salted_funnel_mir_and_oracle(8);
        let cfg_ie = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 99,
            parallel_chains: false,
            output_contract: crate::cascade::engine::OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out_ie_peeled = run_cascade_with_model(&oracle_ie, Some(&mg_ie), &cfg_ie);
        assert!(out_ie_peeled.diagnostics.compiled_density_active);
        assert!(out_ie_peeled.diagnostics.whitebox_affine_peeled);
        let ie_peeled = out_ie_peeled
            .integral_estimate
            .as_ref()
            .expect("expected IntegralEstimate summary");
        let cfg_ie_oracle = CascadeConfig {
            enable_compiled_density: false,
            ..cfg_ie
        };
        let out_ie_oracle = run_cascade_with_model(&oracle_ie, Some(&mg_ie), &cfg_ie_oracle);
        let ie_oracle = out_ie_oracle
            .integral_estimate
            .as_ref()
            .expect("expected oracle IntegralEstimate summary");
        assert!(
            (ie_peeled.log_z_hat - ie_oracle.log_z_hat).abs() < 0.15,
            "peeled logZ={} vs oracle logZ={}",
            ie_peeled.log_z_hat,
            ie_oracle.log_z_hat
        );

        // 6. If the peeled density fails certify (e.g. corrupted affine peel in ModelGraph),
        //    run_cascade_with_model falls back cleanly to z-space CompiledDensity.
        let (mut mg_bad_peel, oracle_bad_peel) = salted_funnel_mir_and_oracle(8);
        if let Some(peel) = mg_bad_peel.affine_peel.as_mut() {
            peel.shift_b[0] += 5.0;
        }
        let cfg_bad = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out_bad = run_cascade_with_model(&oracle_bad_peel, Some(&mg_bad_peel), &cfg_bad);
        assert!(!out_bad.abstained, "{:?}", out_bad.abstain_reason);
        assert!(
            out_bad
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("Peeled compiled density not used")),
            "{:?}",
            out_bad.diagnostics.notes
        );
        assert!(out_bad.diagnostics.compiled_density_active);
    }

    /// Without a certified density, only the caller's word links the graph to the target. A caller
    /// that cannot give it gets the black-box run, draw for draw.
    #[test]
    fn unchecked_graph_is_not_used_if_certification_is_required() {
        let mg = ModelGraph::from_factor_graph("test", model());
        let lp = |x: &[f64]| -0.5 * x.iter().map(|x| x * x).sum::<f64>();
        let target = FnTarget::new(4, lp, |x: &[f64], grad: &mut [f64]| {
            for (g, x) in grad.iter_mut().zip(x) {
                *g = -x;
            }
            lp(x)
        });
        let trusting = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 5,
            parallel_chains: false,
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let strict = CascadeConfig {
            require_certified_lift: true,
            ..trusting.clone()
        };
        let used = run_cascade_with_model(&target, Some(&mg), &trusting);
        assert!(
            used.diagnostics.whitebox_active,
            "the graph must matter here"
        );
        let refused = run_cascade_with_model(&target, Some(&mg), &strict);
        assert!(has_note(&refused, "Lifted model not used"));
        assert!(!refused.diagnostics.whitebox_active);
        let black_box = run_cascade_with_model(&target, None, &trusting);
        assert_eq!(refused.chains, black_box.chains);
    }

    #[test]
    #[ignore = "release microbenchmark for peeled vs unpeeled salted models"]
    fn bench_peeled_vs_unpeeled_salted_256d_and_612d() {
        use crate::cascade::engine::whitebox::StructuralPulledTarget;
        use std::time::Instant;

        let bench_pair = |label: &str, mg: &ModelGraph, oracle: &dyn Target, iters: usize| {
            let d = oracle.dim();
            let peel = mg.affine_peel.clone().expect("AffinePeel");
            let z_density = mg.compile_density().unwrap();
            let u_density = mg.compile_peeled_density().unwrap().unwrap();

            let mut z_compiled = CompiledTarget::new(oracle, z_density);
            z_compiled.certify(1).unwrap();
            let mut u_compiled = CompiledTarget::new_peeled(oracle, u_density, peel);
            u_compiled.certify(1).unwrap();

            let before_target =
                StructuralPulledTarget::from_model_graph(&z_compiled, mg, true, true);
            let after_target = StructuralPulledTarget::from_model_graph_with_peeled_inner(
                &u_compiled,
                mg,
                true,
                true,
                true,
            );

            let v: Vec<f64> = (0..d)
                .map(|i| 0.3 * ((i as f64) * 0.27).sin() + 0.05)
                .collect();
            let mut g_before = vec![0.0; d];
            let mut g_after = vec![0.0; d];
            let lp_before = before_target.log_density_grad(&v, &mut g_before);
            let lp_after = after_target.log_density_grad(&v, &mut g_after);
            let max_g_err = g_before
                .iter()
                .zip(&g_after)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                (lp_before - lp_after).abs() < 1e-11 && max_g_err < 1e-11,
                "{label}: lp_err={:e} grad_err={max_g_err:e}",
                (lp_before - lp_after).abs()
            );

            // Warmup.
            for _ in 0..20 {
                let _ = before_target.log_density_grad(&v, &mut g_before);
                let _ = after_target.log_density_grad(&v, &mut g_after);
            }

            let t0 = Instant::now();
            let mut acc_b = 0.0;
            for _ in 0..iters {
                acc_b += before_target.log_density_grad(&v, &mut g_before);
            }
            let us_before = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t1 = Instant::now();
            let mut acc_a = 0.0;
            for _ in 0..iters {
                acc_a += after_target.log_density_grad(&v, &mut g_after);
            }
            let us_after = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            assert!((acc_b - acc_a).abs() < 1e-6);

            eprintln!(
                "{label} (D={d}): before={us_before:.2} us/eval, after={us_after:.2} us/eval, speedup={:.2}x, lp_err={:.2e}, grad_err={:.2e}",
                us_before / us_after,
                (lp_before - lp_after).abs(),
                max_g_err
            );
        };

        let (mg_f256, o_f256) = salted_funnel_mir_and_oracle(256);
        bench_pair("salted_funnel_256D", &mg_f256, &o_f256, 2000);

        let (mg_b256, o_b256) = salted_bnn_mir_and_oracle(48, 15, 16);
        bench_pair("salted_bnn_256D", &mg_b256, &o_b256, 2000);

        let (mg_f612, o_f612) = salted_funnel_mir_and_oracle(612);
        bench_pair("salted_funnel_612D", &mg_f612, &o_f612, 500);

        let (mg_b612, o_b612) = salted_bnn_mir_and_oracle(48, 17, 34);
        bench_pair("salted_bnn_612D", &mg_b612, &o_b612, 500);
    }

    #[test]
    fn extreme_lp_ulp_gradient_rounding_excused_while_real_bug_rejected() {
        // Steep exponential density whose `scale = 2.0` probe reaches `|lp| ~ 1e11` while smaller
        // probes (`scale <= 1.0`) stay moderate so `>= MIN_PROBES` (4) strictly confirm.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "x0",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "x1",
            FactorKind::Normal,
            &[g.var(x, 1), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        // `exp(10 * x_0)` at `|x_0| ~ 2.6` gives `|lp| ~ 2e11`, `|g_0| ~ 2e12`; at `|x_0| <= 1`
        // gives `|lp| <= 2.2e4`.
        let scale = (g.var(x, 0) * Expr::c(-5.0)).exp();
        g.add_factor(
            "steep",
            FactorKind::Normal,
            &[g.var(x, 1), Expr::c(1.0), scale],
        )
        .unwrap();
        let density = CompiledDensity::compile(&g).unwrap();

        // Build an oracle that injects a perturbation ONLY at extreme magnitude (`|lp| >= 1e10`).
        struct ExtremePerturbOracle {
            g: FactorGraph,
            grad_err_fn: fn(f64, f64) -> f64,
        }
        impl Target for ExtremePerturbOracle {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut tmp = [0.0; 2];
                self.g.eval_log_density_grad(x, &mut tmp).unwrap()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self.g.eval_log_density_grad(x, grad).unwrap();
                if lp.abs() >= 1e10 {
                    grad[0] += (self.grad_err_fn)(lp, grad[0]);
                }
                lp
            }
        }

        // Direct unit check at the exact BYM2 failure point (`lp = -1.14e11`, `g = -1.36e12`):
        // 1-ULP (`2^-12 = 2.44140625e-4`) is below per-coordinate resolution; `1e-10` relative
        // error, a genuine `1e-2` bug at `|lp| = |g| = 1.14e11`, and a `0.01` small-coordinate
        // error masked by a `1e12` sibling coordinate are all cleanly rejected.
        let exact_oracle = ExtremePerturbOracle {
            g: g.clone(),
            grad_err_fn: |_, _| 0.0,
        };
        let mut pair_ulp = Pair {
            oracle_lp: -114_063_987_410.014_8,
            compiled_lp: -114_063_987_410.014_8,
            oracle_grad: vec![-1.357_25e12, 0.0],
            compiled_grad: vec![-1.357_25e12 + 2.441_406_25e-4, 0.0],
        };
        assert!(pair_ulp.gradient_below_resolution());

        // 1e-10 relative gradient error at |g| = 1.357e12 (~135.7) MUST be rejected.
        pair_ulp.compiled_grad[0] = pair_ulp.oracle_grad[0] * (1.0 + 1e-10);
        assert!(!pair_ulp.gradient_below_resolution());

        // Genuine 1e-2 gradient bug at |lp| = |g| = 1.14e11 MUST be rejected.
        let pair_bug = Pair {
            oracle_lp: -114_063_987_410.014_8,
            compiled_lp: -114_063_987_410.014_8,
            oracle_grad: vec![-114_063_987_410.0, 0.0],
            compiled_grad: vec![-114_063_987_410.0 + 1e-2, 0.0],
        };
        assert!(!pair_bug.gradient_below_resolution());

        // Huge coordinate MUST NOT mask a 0.01 error on a small sibling coordinate.
        let pair_mixed = Pair {
            oracle_lp: -1e11,
            compiled_lp: -1e11,
            oracle_grad: vec![1e12, 1.0],
            compiled_grad: vec![1e12, 1.01],
        };
        assert!(!pair_mixed.gradient_below_resolution());
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in [0, 1] {
                let mut p = Pair {
                    oracle_lp: -1e11,
                    compiled_lp: -1e11,
                    oracle_grad: vec![f64::MAX, 1.0],
                    compiled_grad: vec![f64::MAX, 1.01],
                };
                p.compiled_grad[idx] = bad_val;
                assert!(!p.gradient_below_resolution());
            }
        }

        // End-to-end `certify()` with a seed that hits `|lp| >= 1e10` on a `scale = 2.0` probe:
        // find a deterministic seed where the extreme probe is hit so we actually exercise it.
        let seed = (1_u64..1000)
            .find(|&s| {
                let mut rng = sampling::stream(s, PhaseDomain::Pilot, u64::MAX, StreamTag::Fit, 0);
                let mut hit = false;
                let mut normal = 0_usize;
                for scale in PROBE_SCALES {
                    let pt = [scale * rng.normal_f64(), scale * rng.normal_f64()];
                    let lp = exact_oracle.log_density(&pt);
                    if lp.is_finite() && lp.abs() >= 1e10 && lp.abs() <= 1e14 {
                        hit = true;
                    } else if lp.is_finite() && lp.abs() < 1e6 {
                        normal += 1;
                    }
                }
                hit && normal >= MIN_PROBES
            })
            .expect("deterministic seed hitting |lp| in [1e10, 1e14]");

        // 4-ULP perturbation on the extreme probe (`> LP_TOL` so `confirm()` cannot pass it)
        // certifies cleanly because `confirm_detailed()` reports `UnresolvedGradient` and
        // `gradient_below_resolution()` marks that probe inconclusive while `>= MIN_PROBES`
        // moderate probes strictly confirm.
        let ulp_oracle = ExtremePerturbOracle {
            g: g.clone(),
            grad_err_fn: |_lp, g0| 4.0 * f64::EPSILON * g0.abs().max(1.0),
        };
        let mut compiled_ulp = CompiledTarget::new(&ulp_oracle, density.clone());
        assert_eq!(compiled_ulp.certify(seed), Ok(()));

        // 1e-10 relative gradient error on the extreme probe MUST still reject certification.
        let rel_bug_oracle = ExtremePerturbOracle {
            g: g.clone(),
            grad_err_fn: |_lp, g0| 1e-10 * g0.abs().max(1.0),
        };
        let mut compiled_rel_bug = CompiledTarget::new(&rel_bug_oracle, density.clone());
        let err = compiled_rel_bug
            .certify(seed)
            .expect_err("1e-10 relative gradient bug at extreme |lp| must fail certification");
        assert!(err.contains("gradient differs"), "{err}");

        // And `audit()` NEVER excuses a gradient discrepancy even when below `gradient_below_resolution`.
        let mut compiled_audit = CompiledTarget::new(&ulp_oracle, density);
        let extreme_draw = vec![vec![vec![2.65, 0.0]]];
        assert!(
            compiled_audit.audit(&extreme_draw, false).is_err(),
            "audit() must stay strict and never excuse gradient mismatches"
        );
    }

    #[test]
    fn mixed_scale_small_coord_error_and_observed_lp_contradiction_are_rejected() {
        // Adversarial mixed-scale regression:
        // - `real = false` (seed 648): huge `|g[0]| ~ 5e11` alongside a genuine `0.01` gradient
        //   error on small `|g[1]| ~ 1.0`. Must be rejected by per-coordinate ULP bounds.
        // - `real = true` (seed 1293): missing density term `-0.01 * gate * x[1]` whose outer
        //   value check observes an LP contradiction (`~0.0099 > LP_TOL`). Must be rejected
        //   immediately and never excused as unresolved gradient rounding.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "x0",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "x1",
            FactorKind::Normal,
            &[g.var(x, 1), Expr::c(1.01), Expr::c(1.0)],
        )
        .unwrap();
        let t = g.var(x, 0).abs() - Expr::c(0.5);
        let hinge = (t.clone() + t.abs()) * Expr::c(500_000.0);
        g.add_factor(
            "steep",
            FactorKind::Normal,
            &[hinge, Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        let density = CompiledDensity::compile(&g).unwrap();

        struct MixedScaleOracle {
            density: CompiledDensity,
            missing_density_term: bool,
        }
        impl Target for MixedScaleOracle {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.log_density_grad(x, &mut [0.0; 2])
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self
                    .density
                    .log_density_grad(x, grad, &mut DensityScratch::default());
                let t = ((x[0].abs() - 0.5) * 2.0).clamp(0.0, 1.0);
                let gate = t * t * (3.0 - 2.0 * t);
                grad[1] -= 0.01 * gate;
                if !self.missing_density_term {
                    return lp;
                }
                grad[0] -= 0.01 * x[1] * 12.0 * t * (1.0 - t) * x[0].signum();
                lp - 0.01 * gate * x[1]
            }
        }

        for (missing_density_term, seed) in [(false, 648_u64), (true, 1293_u64)] {
            let oracle = MixedScaleOracle {
                density: density.clone(),
                missing_density_term,
            };
            let mut compiled = CompiledTarget::new(&oracle, density.clone());
            let err = compiled.certify(seed).expect_err(&format!(
                "mixed-scale bug (missing_density_term={missing_density_term}, seed={seed}) must fail certification"
            ));
            assert!(
                err.contains("gradient differs") || err.contains("log-density differs"),
                "unexpected rejection reason: {err}"
            );
        }

        // Also verify that even if a probe's per-coordinate gradient diff WOULD pass
        // `gradient_below_resolution()`, an observed outer/stencil LP contradiction still
        // produces `ConfirmErr::Contradiction` and is never excused.
        let mut big_g = FactorGraph::new();
        let bx = big_g
            .add_block("x", VarType::Continuous, &[2], false)
            .unwrap();
        big_g
            .add_factor(
                "x0",
                FactorKind::Normal,
                &[big_g.var(bx, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        let scale = (big_g.var(bx, 0) * Expr::c(-5.0)).exp();
        big_g
            .add_factor(
                "steep",
                FactorKind::Normal,
                &[big_g.var(bx, 1), Expr::c(1.0), scale],
            )
            .unwrap();
        let big_density = CompiledDensity::compile(&big_g).unwrap();
        struct OuterContradictionOracle(CompiledDensity);
        impl Target for OuterContradictionOracle {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let lp = self.0.log_density(x, &mut DensityScratch::default());
                // Exact at `x = [2.65, 0.0]`, but shifted by `0.01` everywhere else along `x[0]`.
                if (x[0] - 2.65).abs() > 0.0 {
                    lp + 0.01
                } else {
                    lp
                }
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self
                    .0
                    .log_density_grad(x, grad, &mut DensityScratch::default());
                grad[0] += 4.0 * f64::EPSILON * grad[0].abs();
                lp
            }
        }
        let contra_oracle = OuterContradictionOracle(big_density.clone());
        let mut contra_target = CompiledTarget::new(&contra_oracle, big_density);
        let x_pt = [2.65, 0.0];
        let pair = contra_target.evaluate(&x_pt);
        assert!(pair.gradient_below_resolution());
        assert!(matches!(
            contra_target.confirm_detailed(&x_pt, &pair, None),
            Err(ConfirmErr::Contradiction(_))
        ));
        assert!(!contra_target.rounding_explains(&x_pt, &pair));
    }

    #[test]
    fn stencil_asymmetry_contradiction_and_non_finite_take_precedence_over_unresolved() {
        // When `+h` shows a rounding-sized `Unresolved` mismatch while `-h` shows a concrete LP
        // contradiction (`~0.0111`) or `NaN`/`±inf`, `arbitrate_gradient` must evaluate both sides
        // and return `Contradiction` so certification rejects cleanly.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
        g.add_factor(
            "x0",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "x1",
            FactorKind::Normal,
            &[g.var(x, 1), Expr::c(1.0), Expr::c(1.0)],
        )
        .unwrap();
        let residual = g.var(x, 0) - g.var(x, 1) + Expr::c(0.5);
        g.add_factor(
            "steep",
            FactorKind::Normal,
            &[residual, Expr::c(0.0), Expr::c(1e-6)],
        )
        .unwrap();
        let density = CompiledDensity::compile(&g).unwrap();
        const BAD: [f64; 2] = [-1.713_533_493_007_446_2, 0.001_849_959_110_632_891_5];

        struct AsymmetricStencilOracle(CompiledDensity, u8, f64);
        impl AsymmetricStencilOracle {
            fn correction(&self, x: &[f64]) -> (f64, [f64; 2]) {
                let t = (-2.0 * x[0] - 1.0).clamp(0.0, 1.0);
                let gate = t * t * (3.0 - 2.0 * t);
                let dgate = -12.0 * t * (1.0 - t);
                let s = x[0] + x[1] - (BAD[0] + BAD[1]);
                let z = s * self.2;
                let poly = 0.01 * s + z * z * (0.25 - 0.26 * z);
                let dpoly = 0.01 + self.2 * (0.5 * z - 0.78 * z * z);
                let a = 1.0 - z * z;
                let b = 1.0 + z.powi(8);
                let f = a * a * poly / b;
                let df = (a * a * dpoly - self.2 * (4.0 * a * z * poly + f * 8.0 * z.powi(7))) / b;
                let correction = match self.1 {
                    1 if z < -0.8 && z > -0.95 => f64::NAN,
                    2 if z < -0.8 && z > -0.95 => f64::INFINITY,
                    3 if z < -0.8 && z > -0.95 => f64::NEG_INFINITY,
                    5 if z > 0.8 && z < 0.95 => 0.0,
                    _ => f,
                };
                (gate * correction, [gate * df + dgate * f, gate * df])
            }
        }
        impl Target for AsymmetricStencilOracle {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let lp = self.0.log_density(x, &mut DensityScratch::default());
                lp + self.correction(x).0
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self
                    .0
                    .log_density_grad(x, grad, &mut DensityScratch::default());
                let (shift, err) = self.correction(x);
                for i in 0..2 {
                    grad[i] += err[i];
                }
                lp + shift
            }
        }

        let mut gc = [0.0; 2];
        density.log_density_grad(&BAD, &mut gc, &mut DensityScratch::default());
        let k = (gc[0] + gc[1]).abs() / 2.0;
        for mode in [0_u8, 1, 2, 3, 5] {
            let oracle = AsymmetricStencilOracle(density.clone(), mode, k);
            let mut compiled = CompiledTarget::new(&oracle, density.clone());
            let result = compiled.certify(1293);
            assert!(
                result.is_err(),
                "must reject observed contradiction or non-finite value in mode {mode}: {result:?}"
            );
            assert!(compiled.audit(&[vec![BAD.to_vec()]], false).is_err());
        }
    }

    #[test]
    fn half_step_one_sided_rounding_still_evaluates_distinct_side_for_contradiction() {
        // At power-of-2 boundary `x0 = 1.0`, `1.0 + 0.75 * u == 1.0` while `1.0 - 0.75 * u < 1.0`.
        // When `y_plus == x` at `r = h / 2`, arbitration must still evaluate the distinct `y_minus`
        // side and return `Contradiction` if `y_minus` exhibits `NaN` or a concrete LP mismatch.
        let mu = 1.0 - 6.66e-4;
        let sigma = 3.33e-10;
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[1], false).unwrap();
        g.add_factor(
            "x0",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(mu), Expr::c(sigma)],
        )
        .unwrap();
        let density = CompiledDensity::compile(&g).unwrap();
        let x_pt = [1.0_f64];
        let distinct_minus = 1.0_f64 - UNIT_ROUNDOFF;
        assert_ne!(distinct_minus, 1.0_f64);
        assert_eq!(1.0_f64 + 0.75 * UNIT_ROUNDOFF, 1.0_f64);
        assert_eq!(1.0_f64 - 0.75 * UNIT_ROUNDOFF, distinct_minus);

        struct BoundaryContradictionOracle {
            density: CompiledDensity,
            distinct_x: f64,
            inject_nan: bool,
        }
        impl Target for BoundaryContradictionOracle {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let lp = self.density.log_density(x, &mut DensityScratch::default());
                if x[0].to_bits() == self.distinct_x.to_bits() {
                    if self.inject_nan { f64::NAN } else { lp + 0.1 }
                } else {
                    lp
                }
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let lp = self
                    .density
                    .log_density_grad(x, grad, &mut DensityScratch::default());
                grad[0] += 4.0 * f64::EPSILON * grad[0].abs();
                lp
            }
        }

        for inject_nan in [false, true] {
            let oracle = BoundaryContradictionOracle {
                density: density.clone(),
                distinct_x: distinct_minus,
                inject_nan,
            };
            let mut target = CompiledTarget::new(&oracle, density.clone());
            let pair = target.evaluate(&x_pt);
            assert!(pair.gradient_below_resolution());
            // Verify the `r = h / 2` step actually hits the exact one-sided rounding boundary.
            let scale = 1.0_f64.max(pair.compiled_grad[0].abs());
            let eta = UNIT_ROUNDOFF * pair.compiled_lp.abs().max(1.0);
            let h = (6912.0 * eta).powf(0.2).min(1.0);
            let r_half = 0.5 * h;
            let step = r_half / scale;
            assert_eq!(x_pt[0] + step, x_pt[0]);
            assert_eq!(x_pt[0] - step, distinct_minus);

            assert!(
                matches!(
                    target.confirm_detailed(&x_pt, &pair, None),
                    Err(ConfirmErr::Contradiction(_))
                ),
                "distinct side at one-sided rounding boundary must return Contradiction (inject_nan={inject_nan})"
            );
            assert!(!target.rounding_explains(&x_pt, &pair));
        }
    }

    /// `EXC-01` + `CMP-03`: NaN / non-finite draws and overflowing gradient residuals must never
    /// be silently swallowed by `AuditGeometry`, `within`, `gradient_below_resolution`, or `audit`.
    #[test]
    fn exc01_cmp03_compiled_target_rejects_nan_draws_and_overflowing_residuals() {
        // 1. `within` rejects NaN, infinities, and negative discrepancies.
        assert!(!within(f64::NAN, LP_TOL));
        assert!(!within(0.0, f64::NAN));
        assert!(!within(f64::INFINITY, LP_TOL));
        assert!(!within(f64::NEG_INFINITY, LP_TOL));
        assert!(!within(-1e-9, LP_TOL));
        assert!(!within(0.0, f64::INFINITY));
        assert!(within(0.0, LP_TOL));

        // 2. `AuditGeometry` propagates NaN through `lo`, `hi`, `sd`, and `box_bound` (never
        //    clamping `NaN` to `0.0`).
        let mut chain_with_nan: Vec<Vec<f64>> = (0..40)
            .map(|k| vec![8.0 + 0.01 * (k as f64), 0.1, 0.2, 0.3])
            .collect();
        // Place NaN at a non-sampled interior draw index.
        chain_with_nan[1] = vec![f64::NAN, 0.1, 0.2, 0.3];
        let chains_nan = vec![chain_with_nan];
        let geom = AuditGeometry::from_chains(&chains_nan, false);
        assert!(geom.lo[0].is_nan() && geom.hi[0].is_nan() && geom.sd[0].is_nan());
        assert!(
            geom.box_bound(&[8.0, 0.1, 0.2, 0.3], &[1.0, 0.0, 0.0, 0.0])
                .is_nan(),
            "box_bound must propagate NaN rather than swallowing it to 0.0"
        );

        // 3. `audit` rejects chains containing NaN or ±inf even at non-audited indices.
        let oracle_ok = oracle(0.0, 0.0);
        let (mut compiled, res) = certified(&oracle_ok);
        assert_eq!(res, Ok(()));
        assert!(
            compiled.audit(&chains_nan, false).is_err(),
            "audit must reject chains containing a NaN draw"
        );
        let mut chains_inf = chains_nan;
        chains_inf[0][1][0] = f64::INFINITY;
        assert!(
            compiled.audit(&chains_inf, false).is_err(),
            "audit must reject chains containing an infinite draw"
        );

        // 4. `gradient_below_resolution` must reject finite opposite-sign huge gradients whose
        //    difference overflows to +inf (previously `inf - inf` or bare `.max(0.0)` risked
        //    swallowing NaN into residual 0.0).
        let huge_pair = Pair {
            oracle_lp: -10.0,
            compiled_lp: -10.0,
            oracle_grad: vec![1e308, 0.0],
            compiled_grad: vec![-1e308, 0.0],
        };
        assert!(
            !huge_pair.gradient_below_resolution(),
            "overflowing gradient difference must never pass gradient_below_resolution"
        );
    }
}
