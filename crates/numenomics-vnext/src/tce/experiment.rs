//! Optional instrumentation for a single synchronous benchmark worker.
//! The dispatcher and stopping checks run on the calling thread. No worker
//! thread, other inference call, or default build inherits an experiment.
use super::TceOutput;
use super::stationary::Convergence;
use std::cell::RefCell;
use std::time::Instant;

/// Stopping intervention. Both arms keep all existing checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Production rule.
    Current,
    /// Also require both R-hat summaries to be at most 1.01.
    Capped,
}

/// One TCE dispatch, including original-coordinate stationary draws.
#[derive(Debug, Default)]
pub struct Trace {
    /// Completed phases in execution order and their durations in seconds.
    pub phases: Vec<(&'static str, f64)>,
    /// Readout before any importance refinement.
    pub readout: Option<super::Readout>,
    /// Whether importance refinement replaced the readout.
    pub polished: bool,
    /// Final draws after any refinement.
    pub draws: Vec<Vec<f64>>,
    /// Last stationary pool, if present.
    pub stationary: Option<super::stationary::StationaryOutput>,
}

struct Session {
    policy: Policy,
    refine: bool,
    trace: Trace,
    start: Instant,
    phase: &'static str,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Observe one opaque-model dispatch. Nested measurements are unsupported.
pub fn measure<R>(policy: Policy, run: impl FnOnce() -> R) -> (R, Trace) {
    measure_readout(policy, true, run)
}

/// Measure with optional final proposal refinement. This changes neither the
/// pilot nor the stationary convergence checks.
pub fn measure_readout<R>(policy: Policy, refine: bool, run: impl FnOnce() -> R) -> (R, Trace) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SESSION.take();
        }
    }
    SESSION.with_borrow_mut(|current| {
        assert!(current.is_none(), "nested benchmark");
        *current = Some(Session {
            policy,
            refine,
            trace: Trace::default(),
            start: Instant::now(),
            phase: "pilot",
        });
    });
    let _reset = Reset;
    let result = run();
    phase("done");
    (result, SESSION.take().expect("active benchmark").trace)
}

pub(crate) fn phase(name: &'static str) {
    SESSION.with_borrow_mut(|current| {
        if let Some(s) = current {
            s.trace
                .phases
                .push((s.phase, s.start.elapsed().as_secs_f64()));
            s.start = Instant::now();
            s.phase = name;
            eprintln!("benchmark_phase {name}");
        }
    });
}

pub(crate) fn capture(mut out: TceOutput) {
    SESSION.with_borrow_mut(|current| {
        if let Some(s) = current {
            s.trace.readout = Some(out.readout);
            s.trace.polished = out.polish.is_some();
            s.trace.draws = std::mem::take(&mut out.draws);
            s.trace.stationary = out.stationary.take();
        }
    });
}

pub(super) fn refinement_enabled() -> bool {
    SESSION.with_borrow(|current| current.as_ref().is_none_or(|s| s.refine))
}

pub(super) fn permits(c: &Convergence) -> bool {
    SESSION.with_borrow(|current| {
        current.as_ref().is_none_or(|s| {
            s.policy == Policy::Current || (c.nested_rhat <= 1.01 && c.split_rhat <= 1.01)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cap_can_only_tighten_and_expires_after_measurement() {
        let c = Convergence {
            nested_rhat: 1.015,
            split_rhat: 1.01,
            ess_bulk: 100.,
            rhat_target: 1.02,
            within_rhat: 1.,
            within_ess: 100.,
        };
        assert!(measure(Policy::Current, || c.met(100)).0);
        measure(Policy::Capped, || {
            assert!(!c.met(100));
            let exact = Convergence {
                nested_rhat: 1.01,
                ..c
            };
            assert!(exact.met(100));
            assert!(
                !Convergence {
                    split_rhat: 1.011,
                    ..exact
                }
                .met(100)
            );
            assert!(
                !Convergence {
                    rhat_target: 1.005,
                    ..exact
                }
                .met(100)
            );
            assert!(!exact.met(101));
        });
        assert!(c.met(100));
    }
}
