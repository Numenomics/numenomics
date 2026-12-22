//! Sampling on the compiled density of a lifted model instead of its autodiff oracle.
//!
//! The lift from the model source is trusted for structure, never for values:
//! [`CompiledTarget::certify`] must find the compiled density and gradient equal to the
//! oracle's at probe points before a run, and [`CompiledTarget::audit`] repeats the comparison
//! where the sampler actually went before the draws are released. Both steps cost a few dozen
//! oracle calls; everything in between costs none.
//!
//! The oracle's log-density is the reference. An exact lift can still differ from the oracle,
//! which a [scan](CompiledTarget::scan) of the difference along a line recognises:
//! - If the values agree but the gradients do not, the slope of the difference shows which
//!   gradient contradicts the oracle's log-density. (Stan's adjoint of `eigenvectors_sym`, for
//!   one, is wrong for repeated eigenvalues.)
//! - A wrong lift differs by a smooth function, rounding by erratic amounts. A point where the
//!   difference is no larger than its erratic part says nothing and counts for neither side.
//! - The same holds if the oracle rejects a point only because it has run out of digits.
//!   (Stan's Cholesky-correlation transform rounds small diagonal entries to 0.) Then its
//!   values are erratic just before the edge; at a true edge of the support they are not.
//!
//! What the sampler returns depends on the values alone: a gradient that is slightly off makes
//! proposals worse, not draws. The slope therefore need not be exact.

use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;
use numenomics_ir::{CompiledDensity, DensityScratch};

use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Standard deviations of the probe points around the origin.
const PROBE_SCALES: [f64; 8] = [0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 2.0, 2.0];
/// Probe points that must match.
const MIN_PROBES: usize = 4;
/// Audited draws per chain, half of which must match.
const AUDITS_PER_CHAIN: usize = 8;
/// Oracle calls that locate the edge of its support, to one part in `2^EDGE_CALLS`.
const EDGE_CALLS: usize = 8;
/// Largest accepted difference, relative to the log-density and the largest gradient entry.
const REL_TOL: f64 = 1e-8;
/// Oracle calls of one [`CompiledTarget::scan`].
const SCAN_CALLS: usize = 8;
/// Distance between its points, relative to the direction vector.
const SCAN_STEP: f64 = 0.01;
/// A difference below this multiple of its erratic part decides nothing.
const NOISE_FACTOR: f64 = 10.0;
/// Largest accepted slope of the difference, relative to the largest gradient entry, and
/// relative to the difference between the two gradients.
const SLOPE_TOL: (f64, f64) = (1e-4, 1e-2);

thread_local! {
    static SCRATCH: RefCell<DensityScratch> = RefCell::default();
}

/// A target that evaluates the compiled density, shifted to the oracle's additive constant.
pub(crate) struct CompiledTarget<'a> {
    oracle: &'a dyn Target,
    density: CompiledDensity,
    offset: f64,
    checks: u64,
    hvps: AtomicU64,
    overruled: usize,
}

impl<'a> CompiledTarget<'a> {
    /// `density` in place of `oracle`; to be certified first.
    pub(crate) const fn new(oracle: &'a dyn Target, density: CompiledDensity) -> Self {
        Self {
            oracle,
            density,
            offset: 0.0,
            checks: 0,
            hvps: AtomicU64::new(0),
            overruled: 0,
        }
    }

    /// Points compared by [`Self::certify`] and [`Self::audit`] together.
    const fn n_points(n_chains: usize) -> usize {
        PROBE_SCALES.len() + AUDITS_PER_CHAIN * n_chains
    }

    /// Most oracle calls spent on those points.
    pub(crate) const fn max_checks(n_chains: usize) -> usize {
        Self::n_points(n_chains) * (1 + EDGE_CALLS + 1 + SCAN_CALLS)
    }

    /// Oracle calls spent so far on comparisons.
    pub(crate) const fn checks(&self) -> u64 {
        self.checks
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
    /// Returns the first mismatch.
    pub(crate) fn certify(&mut self, seed: u64) -> Result<(), String> {
        let d = self.oracle.dim();
        if self.density.dim() != d {
            return Err(format!(
                "compiled dimension {} is not {d}",
                self.density.dim()
            ));
        }
        let mut rng = sampling::stream(seed, PhaseDomain::Pilot, u64::MAX, StreamTag::Fit, 0);
        let mut matching = 0;
        for scale in PROBE_SCALES {
            let x: Vec<f64> = (0..d).map(|_| scale * rng.normal_f64()).collect();
            let mut pair = self.evaluate(&x);
            if matching == 0 {
                // `propto` oracles drop constants, so the first probe fixes the shift.
                let offset = pair.oracle_lp - pair.compiled_lp;
                if offset.is_finite() {
                    self.offset += offset;
                    pair.compiled_lp += offset;
                }
            }
            matching += usize::from(self.matches(&x, &pair)?);
        }
        if matching < MIN_PROBES {
            return Err(format!("only {matching} probe points allow a comparison"));
        }
        Ok(())
    }

    /// Compare with the oracle at draws spread over every chain.
    ///
    /// # Errors
    /// Returns the first mismatch; the draws must then be discarded.
    pub(crate) fn audit(&mut self, chains: &[Vec<Vec<f64>>]) -> Result<(), String> {
        let (mut compared, mut matching) = (0, 0);
        for chain in chains.iter().filter(|c| !c.is_empty()) {
            for k in 1..=AUDITS_PER_CHAIN {
                let x = &chain[(k * chain.len()).div_ceil(AUDITS_PER_CHAIN) - 1];
                let pair = self.evaluate(x);
                compared += 1;
                matching += usize::from(self.matches(x, &pair)?);
            }
        }
        if 2 * matching < compared {
            return Err(format!(
                "only {matching} of {compared} draws allow a comparison"
            ));
        }
        Ok(())
    }

    fn evaluate(&mut self, x: &[f64]) -> Pair {
        let (mut oracle_grad, mut compiled_grad) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        self.checks += 1;
        Pair {
            oracle_lp: self.oracle.log_density_grad(x, &mut oracle_grad),
            compiled_lp: self.log_density_grad(x, &mut compiled_grad),
            oracle_grad,
            compiled_grad,
        }
    }

    /// `false` if the point allows no comparison.
    fn matches(&mut self, x: &[f64], pair: &Pair) -> Result<bool, String> {
        if !pair.oracle_lp.is_finite() && !pair.compiled_lp.is_finite() {
            return Ok(false);
        }
        if pair.oracle_lp == f64::NEG_INFINITY && self.fails_by_rounding(x) {
            return Ok(false);
        }
        let mismatch = |what: &str, diff: f64| {
            Err(format!(
                "{what} differs by {diff:e} from the oracle's, at log-density {}",
                pair.oracle_lp
            ))
        };
        if !pair.same_value() {
            return if self.differs_by_rounding(x, pair) {
                Ok(false)
            } else {
                mismatch("log-density", pair.lp_diff())
            };
        }
        let grads = || pair.oracle_grad.iter().zip(&pair.compiled_grad);
        let scale = 1.0 + max_abs(pair.oracle_grad.iter().copied());
        let grad_diff = max_abs(grads().map(|(a, b)| a - b));
        if within(grad_diff, REL_TOL * scale) {
            return Ok(true);
        }
        // Along `v` the gradients differ by `norm`; across it they agree.
        let norm = grads().map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let v: Vec<f64> = grads().map(|(a, b)| (a - b) / norm).collect();
        let scan = self.scan(x, &v, pair);
        let slope = scan.slope.abs();
        if within(slope, SLOPE_TOL.0 * scale) && within(slope, SLOPE_TOL.1 * norm) {
            self.overruled += 1;
            return Ok(true);
        }
        if within(slope, NOISE_FACTOR * scan.erratic / SCAN_STEP) {
            return Ok(false);
        }
        mismatch("gradient", grad_diff)
    }

    fn differs_by_rounding(&mut self, x: &[f64], pair: &Pair) -> bool {
        let scan = self.scan(x, x, pair);
        within(pair.lp_diff(), NOISE_FACTOR * scan.erratic)
    }

    /// Whether the oracle, which rejects `x`, does so for lack of precision: walking from the
    /// origin to `x`, its values are already wrong by rounding shortly before the edge.
    fn fails_by_rounding(&mut self, x: &[f64]) -> bool {
        let at = |t: f64| -> Vec<f64> { x.iter().map(|x| t * x).collect() };
        self.checks += EDGE_CALLS as u64;
        let (mut inside, mut outside) = (0.0, 1.0);
        for _ in 0..EDGE_CALLS {
            let t = 0.5 * (inside + outside);
            if self.oracle.log_density(&at(t)).is_finite() {
                inside = t;
            } else {
                outside = t;
            }
        }
        // Not so close that the scan crosses the edge.
        let x = at(0.95 * inside);
        let pair = self.evaluate(&x);
        !pair.same_value() && self.differs_by_rounding(&x, &pair)
    }

    /// Compare the log-densities on a grid through `x` along `v`; `pair` holds them at `x`.
    fn scan(&mut self, x: &[f64], v: &[f64], pair: &Pair) -> Scan {
        const HALF: usize = SCAN_CALLS / 2;
        self.checks += SCAN_CALLS as u64;
        let mut diff = [pair.oracle_lp - pair.compiled_lp; SCAN_CALLS + 1];
        for (k, out) in diff.iter_mut().enumerate().filter(|(k, _)| *k != HALF) {
            #[allow(clippy::cast_precision_loss)]
            let t = (k as f64 - HALF as f64) * SCAN_STEP;
            let y: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + t * v).collect();
            *out = self.oracle.log_density(&y) - self.log_density(&y);
        }
        // Central difference of order eight.
        let weights = [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0];
        let rise = weights.iter().zip(1..);
        let rise = rise.map(|(w, k)| w * (diff[HALF + k] - diff[HALF - k]));
        // Fourth differences cancel what is smooth and amplify independent errors, by the
        // factor sqrt(1 + 16 + 36 + 16 + 1).
        let fourth = diff.windows(5).map(|d| {
            let sum = d[0] - 4.0 * d[1] + 6.0 * d[2] - 4.0 * d[3] + d[4];
            sum * sum / 70.0
        });
        #[allow(clippy::cast_precision_loss)]
        let n = (SCAN_CALLS - 3) as f64;
        Scan {
            slope: rise.sum::<f64>() / SCAN_STEP,
            erratic: (fourth.sum::<f64>() / n).sqrt(),
        }
    }
}

/// The oracle's log-density minus the compiled one along a line.
struct Scan {
    slope: f64,
    /// Standard deviation of its erratic part.
    erratic: f64,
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
        (self.oracle_lp - self.compiled_lp).abs()
    }

    fn same_value(&self) -> bool {
        within(self.lp_diff(), REL_TOL * (1.0 + self.oracle_lp.abs()))
    }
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
        self.hvps.fetch_add(1, Ordering::Relaxed);
        self.oracle.log_density_hvp(x, v, hvp_out)
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.oracle.normalization()
    }
    fn param_names(&self) -> Vec<String> {
        self.oracle.param_names()
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicU64, Ordering};

    use numenomics_ir::ModelGraph;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

    use super::*;
    use crate::cascade::v06::{V06RunConfig, V06RunOutput, run_cascade_v06_with_model};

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
            lp + 3.5 - self.weight * excess * excess + self.noise * noise
        }
    }

    /// Run on the lifted model; returns the output, the mean of `x_0` and the oracle calls.
    fn run(weight: f64, knot: f64, max_evals: usize) -> (V06RunOutput, f64, u64) {
        run_on(oracle(weight, knot), max_evals)
    }

    fn oracle(weight: f64, knot: f64) -> Oracle {
        Oracle {
            grad_error: 0.0,
            noise: 0.0,
            edge: f64::INFINITY,
            graph: model(),
            weight,
            knot,
            calls: AtomicU64::new(0),
        }
    }

    fn run_on(oracle: Oracle, max_evals: usize) -> (V06RunOutput, f64, u64) {
        let lifted = ModelGraph::from_factor_graph("test", model());
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 1000,
            seed: 3,
            max_evals,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06_with_model(&oracle, Some(&lifted), &cfg);
        assert!(!out.abstained, "{:?}", out.abstain_reason);
        let xs: Vec<f64> = out.chains.iter().flatten().map(|x| x[0]).collect();
        #[allow(clippy::cast_precision_loss)]
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        (out, mean, oracle.calls.into_inner())
    }

    fn has_note(out: &V06RunOutput, text: &str) -> bool {
        out.diagnostics.notes.iter().any(|n| n.contains(text))
    }

    #[test]
    fn matching_lift_is_sampled_with_only_the_checks_on_the_oracle() {
        let (out, mean, calls) = run(0.0, 0.0, 0);
        assert!(out.diagnostics.compiled_density_active);
        assert_eq!(calls, CompiledTarget::n_points(2) as u64);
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
        let expected = CompiledTarget::n_points(2) * (1 + SCAN_CALLS);
        assert_eq!(calls, expected as u64);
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
        // The lift misses a term that the values do not show within the tolerance, but whose
        // slope they do.
        for grad_error in [0.0, 1e-5] {
            let oracle = Oracle {
                grad_error,
                ..oracle(5e-9, -30.0)
            };
            let (_, result) = certified(&oracle);
            assert!(result.unwrap_err().contains("gradient"));
        }
    }

    #[test]
    fn points_with_a_noisy_log_density_decide_nothing() {
        let noisy = |noise: f64| Oracle {
            noise,
            ..oracle(0.0, 0.0)
        };
        let oracle = noisy(1e-3);
        let (mut compiled, result) = certified(&oracle);
        assert_eq!(result, Ok(()));
        // Every one of these draws lies in the noisy region, so nothing confirms the lift.
        let draws = vec![vec![vec![8.0, 0.1, 0.2, 0.3]; 100]];
        let error = compiled.audit(&draws).unwrap_err();
        assert!(error.contains("0 of 8 draws"), "{error}");
        // Noise does not excuse a larger difference.
        let wrong = Oracle {
            weight: 0.1,
            knot: 7.0,
            ..noisy(1e-3)
        };
        let (mut compiled, result) = certified(&wrong);
        assert_eq!(result, Ok(()));
        let error = compiled.audit(&draws).unwrap_err();
        assert!(error.contains("log-density differs"), "{error}");
    }

    #[test]
    fn a_failing_oracle_is_excused_only_if_rounding_made_it_fail() {
        let beyond = vec![vec![vec![4.0, 0.1, 0.2, 0.3], vec![0.5; 4]]];
        for (noise, excused) in [(0.0, false), (1e-3, true)] {
            let oracle = Oracle {
                noise,
                edge: 3.0,
                ..oracle(0.0, 0.0)
            };
            let (mut compiled, result) = certified(&oracle);
            assert_eq!(result, Ok(()));
            let audit = compiled.audit(&beyond);
            assert_eq!(audit.is_ok(), excused, "{audit:?}");
        }
    }

    #[test]
    fn a_finite_budget_covers_the_checks_and_the_rerun() {
        for weight in [0.0, 50.0] {
            let (out, _, calls) = run(weight, 7.0, 20_000);
            let diag = &out.diagnostics;
            assert_eq!(diag.max_evals, 20_000);
            assert!(calls <= diag.oracle_evals, "{calls} {}", diag.oracle_evals);
            assert!(diag.total_evals <= 20_000, "{}", diag.total_evals);
        }
    }
}
