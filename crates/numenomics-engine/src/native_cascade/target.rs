//! Thread-safe Cascade [`Target`] adapter around a data-bound [`ReducedPosterior`].

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_cascade::target::{LocalTargetEval, Target};
use numenomics_core::oracle::{HasNormalization, NormalizationProvenance};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{ReducedPosterior, ReducedScratch};

thread_local! {
    static NATIVE_TARGET_SCRATCH: RefCell<Option<ReducedScratch>> = const { RefCell::new(None) };
}

/// Thread-safe Cascade [`Target`] adapter around a data-bound [`ReducedPosterior`].
#[derive(Debug)]
pub struct ReducedPosteriorTarget {
    posterior: Arc<ReducedPosterior>,
    provenance: NormalizationProvenance,
    param_names: Vec<String>,
    include_jacobian: bool,
    faults: AtomicU64,
}

impl ReducedPosteriorTarget {
    /// Wraps `posterior` with audited normalization provenance (Pass 6 Jacobian included).
    #[must_use]
    pub fn new(posterior: Arc<ReducedPosterior>, provenance: NormalizationProvenance) -> Self {
        Self::with_jacobian(posterior, provenance, true)
    }

    /// Wraps `posterior` with explicit Pass 6 Jacobian inclusion (`false` = constrained penalized MLE).
    #[must_use]
    pub fn with_jacobian(
        posterior: Arc<ReducedPosterior>,
        provenance: NormalizationProvenance,
        include_jacobian: bool,
    ) -> Self {
        let mut param_names = Vec::with_capacity(posterior.layout().total_dim);
        for v in &posterior.layout().vars {
            if v.len == 1 {
                param_names.push(v.name.clone());
            } else {
                for i in 0..v.len {
                    param_names.push(format!("{}.{}", v.name, i + 1));
                }
            }
        }
        Self {
            posterior,
            provenance,
            param_names,
            include_jacobian,
            faults: AtomicU64::new(0),
        }
    }

    /// Number of evaluation faults (`NaN`, non-finite gradient, IR fault) mapped to `-inf`.
    #[must_use]
    pub fn faults(&self) -> u64 {
        self.faults.load(Ordering::Relaxed)
    }

    /// Underlying [`ReducedPosterior`].
    #[must_use]
    pub fn posterior(&self) -> &ReducedPosterior {
        &self.posterior
    }

    fn with_scratch<R>(f: impl FnOnce(&mut ReducedScratch) -> R) -> R {
        NATIVE_TARGET_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let scratch = guard.get_or_insert_with(ReducedScratch::default);
                f(scratch)
            } else {
                let mut fallback = ReducedScratch::default();
                f(&mut fallback)
            }
        })
    }
}

impl Target for ReducedPosteriorTarget {
    fn dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if !self.include_jacobian {
            let mut g = vec![0.0_f64; self.dim()];
            return self.log_density_grad(x, &mut g);
        }
        let outcome = Self::with_scratch(|scratch| self.posterior.eval_value(x, scratch));
        match outcome {
            Outcome::Finite(v) if v.is_finite() => v,
            Outcome::OutsideSupport => f64::NEG_INFINITY,
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                self.faults.fetch_add(1, Ordering::Relaxed);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let outcome = Self::with_scratch(|scratch| {
            self.posterior
                .eval_value_grad_with_jacobian(x, grad, scratch, self.include_jacobian)
        });
        match outcome {
            Outcome::Finite(v) if v.is_finite() && numenomics_core::simd::all_finite(grad) => v,
            Outcome::OutsideSupport => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                grad.fill(0.0);
                self.faults.fetch_add(1, Ordering::Relaxed);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if !self.include_jacobian {
            return None;
        }
        let outcome =
            Self::with_scratch(|scratch| self.posterior.eval_hvp(x, v, hvp_out, scratch))?;
        match outcome {
            Outcome::Finite(lp) if lp.is_finite() && numenomics_core::simd::all_finite(hvp_out) => {
                Some(lp)
            }
            Outcome::OutsideSupport => {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                hvp_out.fill(0.0);
                self.faults.fetch_add(1, Ordering::Relaxed);
                Some(f64::NEG_INFINITY)
            }
        }
    }

    fn spawn_local_eval(&self) -> Option<Box<dyn LocalTargetEval + '_>> {
        Some(Box::new(ReducedPosteriorLocalEval {
            target: self,
            scratch: ReducedScratch::default(),
            dummy_grad: if self.include_jacobian {
                Vec::new()
            } else {
                vec![0.0_f64; self.dim()]
            },
        }))
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }

    fn param_names(&self) -> Vec<String> {
        self.param_names.clone()
    }
}

struct ReducedPosteriorLocalEval<'a> {
    target: &'a ReducedPosteriorTarget,
    scratch: ReducedScratch,
    dummy_grad: Vec<f64>,
}

impl LocalTargetEval for ReducedPosteriorLocalEval<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.target.dim()
    }

    #[inline]
    fn log_density(&mut self, x: &[f64]) -> f64 {
        if !self.target.include_jacobian {
            let mut g = core::mem::take(&mut self.dummy_grad);
            let v = self.log_density_grad(x, &mut g);
            self.dummy_grad = g;
            return v;
        }
        match self.target.posterior.eval_value(x, &mut self.scratch) {
            Outcome::Finite(v) if v.is_finite() => v,
            Outcome::OutsideSupport => f64::NEG_INFINITY,
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                self.target.faults.fetch_add(1, Ordering::Relaxed);
                f64::NEG_INFINITY
            }
        }
    }

    #[inline]
    fn log_density_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        let outcome = self.target.posterior.eval_value_grad_with_jacobian(
            x,
            grad,
            &mut self.scratch,
            self.target.include_jacobian,
        );
        match outcome {
            Outcome::Finite(v) if v.is_finite() && numenomics_core::simd::all_finite(grad) => v,
            Outcome::OutsideSupport => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                grad.fill(0.0);
                self.target.faults.fetch_add(1, Ordering::Relaxed);
                f64::NEG_INFINITY
            }
        }
    }
}

impl HasNormalization for ReducedPosteriorTarget {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }
}
