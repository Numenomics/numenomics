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
use numenomics_ir::{AffinePeel, CompiledDensity, DensityScratch};
use numenomics_kernels::v06_density_gate::{v06_audit_index, v06_audit_releases};

use crate::sampling::{self, StreamTag};
use crate::target::Target;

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
                *l = l.min(xi);
                *h = h.max(xi);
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
            .map(|((v, &l), &h)| if h <= l { 0.0 } else { (v / n).sqrt() })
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
            .map(|(((&ei, &xi), &li), &hi)| ei.abs() * (xi - li).max(hi - xi).max(0.0))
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
            min_val.abs().max(max_val.abs())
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

    /// True if this compiled target operates directly in peeled `u = A * z + b` coordinates.
    #[allow(dead_code)]
    pub(crate) const fn is_peeled(&self) -> bool {
        self.peel.is_some()
    }

    /// Most oracle calls spent on comparisons.
    pub(crate) const fn max_checks(n_chains: usize) -> usize {
        let probe = 1 + SCAN_CALLS + EDGE_CALLS + 1 + SCAN_CALLS;
        let audits = n_chains.saturating_mul(AUDITS_PER_CHAIN as usize);
        (PROBE_SCALES.len() * probe).saturating_add(audits.saturating_mul(1 + SCAN_CALLS))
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
            match self.confirm(x, pair, None) {
                Ok(()) => confirmed += 1,
                Err(_) if self.rounding_explains(x, pair) => {}
                Err(e) => return Err(e),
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
        let mismatch = |what: &str, diff: f64| {
            Err(format!(
                "{what} differs by {diff:e} from the oracle's, at log-density {}",
                pair.oracle_lp
            ))
        };
        if !pair.same_value() {
            return mismatch("log-density", pair.lp_diff());
        }
        if !pair.oracle_grad.iter().all(|g| g.is_finite())
            || !pair.compiled_grad.iter().all(|g| g.is_finite())
        {
            return mismatch("gradient", max_abs(pair.grad_diffs()));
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
                mismatch("gradient", grad_diff)
            };
        }

        let delta_abs = pair.lp_diff().abs();
        let b_ref = probe_ref_sd() * scaled_norm(&e);
        if let Some(geom) = geom {
            // Fast O(d) bounding-box screen before scanning all draws.
            let b_box = geom.box_bound(x, &e);
            if within(delta_abs + b_box.max(b_ref), LP_TOL) {
                return Ok(());
            }
            let (b_x, extrema) = geom.observed_extrema(x, &e);
            if within(delta_abs + b_x.max(b_ref), LP_TOL) {
                return Ok(());
            }
            return self.arbitrate_gradient(x, pair, &e, extrema).map_err(|()| {
                format!(
                    "gradient differs by {grad_diff:e} from the oracle's, at log-density {}",
                    pair.oracle_lp
                )
            });
        }

        if within(delta_abs + b_ref, LP_TOL) {
            return Ok(());
        }
        self.arbitrate_gradient(x, pair, &e, [None, None])
            .map_err(|()| {
                format!(
                    "gradient differs by {grad_diff:e} from the oracle's, at log-density {}",
                    pair.oracle_lp
                )
            })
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
    ) -> Result<(), ()> {
        let Some((_norm, v)) = scaled_unit_direction(e) else {
            return Err(());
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
            return Err(());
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
                return Err(());
            }
        }

        // One-nat local trust-region scaling along `v`.
        let scale = 1.0_f64.max(claimed_c_v.abs());
        let w: Vec<f64> = v.iter().map(|&vi| vi / scale).collect();
        let claimed_c = claimed_c_v / scale;
        let claimed_o = claimed_o_v / scale;

        // Optimal step minimizing `M_5 (h/2)^4 / 288 + 3 eta / (h/2)` at 1-nat nominal `M_5 = 1`.
        let eta_c = UNIT_ROUNDOFF * 1.0_f64.max(pair.compiled_lp.abs());
        let eta_o = UNIT_ROUNDOFF * 1.0_f64.max(pair.oracle_lp.abs());
        let eta = eta_c.max(eta_o);
        let eta_delta = eta_c + eta_o;
        let h = (6912.0 * eta).powf(0.2).min(1.0);
        if !(h > 0.0 && h.is_finite()) {
            return Err(());
        }

        // If no distinct extremizing draws were checked, spend the remaining 2 calls on an outer
        // symmetric value check at `min(1, 2h)` so certification / singleton audits also test
        // paired value agreement beyond the Richardson stencil.
        if distinct_extrema.is_empty() {
            let outer = (2.0 * h).min(1.0);
            for sign in [1.0, -1.0] {
                let y: Vec<f64> = x
                    .iter()
                    .zip(&w)
                    .map(|(&xi, &wi)| xi + sign * outer * wi)
                    .collect();
                if y == x || !y.iter().all(|v| v.is_finite()) {
                    return Err(());
                }
                let (olp, clp) = self.evaluate_values(&y);
                if !within((olp - clp).abs(), LP_TOL) {
                    return Err(());
                }
            }
        }

        // Three nested symmetric pairs: `h`, `h/2`, `h/4` (6 calls).
        let radii = [h, 0.5 * h, 0.25 * h];
        let mut d_c = [0.0; 3];
        let mut d_delta = [0.0; 3];
        let mut node_err_c = [0.0; 3];
        let mut node_err_d = [0.0; 3];
        for (k, &r) in radii.iter().enumerate() {
            let y_plus: Vec<f64> = x.iter().zip(&w).map(|(&xi, &wi)| xi + r * wi).collect();
            let y_minus: Vec<f64> = x.iter().zip(&w).map(|(&xi, &wi)| xi - r * wi).collect();
            if y_plus == x
                || y_minus == x
                || !y_plus.iter().all(|v| v.is_finite())
                || !y_minus.iter().all(|v| v.is_finite())
            {
                return Err(());
            }
            let (olp_p, clp_p) = self.evaluate_values(&y_plus);
            let (olp_m, clp_m) = self.evaluate_values(&y_minus);
            let dp = olp_p - clp_p;
            let dm = olp_m - clp_m;
            if !within(dp.abs(), LP_TOL) || !within(dm.abs(), LP_TOL) {
                return Err(());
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
        Err(())
    }

    /// Whether the unconfirmed certification probe `x` says nothing about the lift. A wrong lift
    /// differs from the oracle by a smooth function, rounding by erratic amounts. A failed
    /// compiled-force check is never excused as oracle noise.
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

/// `diff <= bound` for finite numbers; NaN and infinities never pass.
fn within(diff: f64, bound: f64) -> bool {
    diff <= bound && bound.is_finite()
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
