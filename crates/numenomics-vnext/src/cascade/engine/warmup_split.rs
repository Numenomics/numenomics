//! Splits a limited warmup between the search for basins and the kernel.
//!
//! The search may spend what is left of the warmup window, and no more. The kernel then gets the
//! rest of the window, but at least two fifths of what is left of the run, taken from sampling if
//! need be: chains without a step size and a metric cannot use the time they would be given.
//!
//! The rule is verified with Anneal (`numenomics_kernels::warmup_split`). This module converts
//! clocks and counters to its integers.

use numenomics_kernels::warmup_split::{v06_kernel_warmup_share, v06_search_share};

use crate::cascade::plan::{Deadline, EvalBudget, Stopwatch};

/// Where a part of the warmup ends: at a count of evaluations (`u64::MAX`: none) or at a deadline,
/// whichever comes first.
#[derive(Clone, Copy, Debug)]
pub(super) struct WarmupWindow {
    pub(super) stop: u64,
    pub(super) deadline: Option<Deadline>,
}

/// What a run has left.
#[derive(Clone, Copy, Debug)]
pub(super) struct RunLeft<'a> {
    pub(super) budget: &'a EvalBudget,
    pub(super) clock: Stopwatch,
    pub(super) deadline: Option<Deadline>,
}

impl WarmupWindow {
    /// The part of the window that the search may use.
    pub(super) fn for_search(self, left: RunLeft<'_>) -> Self {
        self.deadline_by(left, v06_search_share)
            .stop_by(left, v06_search_share)
    }

    /// What the kernel gets, once the search (or what came before it) has spent its part.
    ///
    /// Only the deadline moves without a search. A cap on evaluations also sets the length of the
    /// warmup, which has to stay what it is in runs that had enough of them.
    pub(super) fn for_kernel(self, left: RunLeft<'_>, searched: bool) -> Self {
        let window = self.deadline_by(left, v06_kernel_warmup_share);
        if searched {
            window.stop_by(left, v06_kernel_warmup_share)
        } else {
            window
        }
    }

    /// Nothing is left of it.
    pub(super) fn over(&self, budget: &EvalBudget) -> bool {
        budget.used() >= self.stop || self.deadline.is_some_and(|dl| dl.passed())
    }

    fn stop_by(mut self, left: RunLeft<'_>, share: fn(u64, u64) -> u64) -> Self {
        if self.stop != u64::MAX {
            let used = left.budget.used();
            let window = self.stop.saturating_sub(used);
            self.stop = used.saturating_add(share(window, left.budget.remaining()));
        }
        self
    }

    fn deadline_by(mut self, left: RunLeft<'_>, share: fn(u64, u64) -> u64) -> Self {
        if let (Some(own), Some(end)) = (self.deadline, left.deadline) {
            let window = micros(own.remaining());
            let share = share(window, micros(end.remaining()));
            // A deadline that stays must not move by what the clock ran in between.
            if share != window {
                self.deadline = (left.clock)
                    .deadline_from_now(Some(seconds(share)))
                    .or(self.deadline);
            }
        }
        self
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn micros(seconds: f64) -> u64 {
    (seconds * 1e6) as u64
}

#[allow(clippy::cast_precision_loss)]
fn seconds(micros: u64) -> f64 {
    micros as f64 * 1e-6
}
