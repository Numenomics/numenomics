//! Finite reference case for Pudding's `CascadeVNext.pilot_proposal_evidence`.
//! Two unit intervals let the continuous driver implement a two-state law.

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_vnext::target::FnTarget;
use numenomics_vnext::tce::proposal::Proposal;
use numenomics_vnext::tce::smc::{depth1_is, depth1_is_in};

struct TwoBins {
    left: f64,
}

impl Proposal for TwoBins {
    fn dim(&self) -> usize {
        1
    }

    fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let bin = if rng.uniform_f64() < self.left {
            0.0
        } else {
            1.0
        };
        vec![bin + rng.uniform_f64_half_open()]
    }

    fn log_prob(&self, x: &[f64]) -> f64 {
        if !(0.0..2.0).contains(&x[0]) {
            return f64::NEG_INFINITY;
        }
        if x[0] < 1.0 {
            self.left.ln()
        } else {
            (1.0 - self.left).ln()
        }
    }

    fn log_prob_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        grad.fill(0.0);
        self.log_prob(x)
    }
}

#[test]
fn pilot_selects_proposal_and_size_before_fresh_weight_mean() {
    // The target has masses 2 and 1, so Z = 3 under either proposal.
    let log_density = |x: &[f64]| match x[0] {
        0.0..1.0 => 2.0_f64.ln(),
        1.0..2.0 => 0.0,
        _ => f64::NEG_INFINITY,
    };
    let target = FnTarget::new(1, log_density, move |x, g| {
        g.fill(0.0);
        log_density(x)
    });
    let mut seen = [false; 2];
    for seed in 0..16 {
        let pilot = depth1_is_in(&target, &TwoBins { left: 0.5 }, 2, seed, PhaseDomain::Pilot);
        let choice = usize::from(pilot.draws[0][0] < 1.0);
        seen[choice] = true;
        let (left, n) = [(0.25, 4), (0.75, 8)][choice];
        let q = TwoBins { left };
        let batch = depth1_is(&target, &q, n, seed);
        let reused = depth1_is_in(&target, &q, n, seed, PhaseDomain::Pilot);
        assert_ne!(batch.draws, reused.draws);
        assert_eq!(batch.draws.len(), n);

        // Independent of the log-space implementation. Check the realized
        // arithmetic mean, which need not equal its expectation of 3.
        let sum: f64 = batch
            .draws
            .iter()
            .map(|x| {
                assert!((0.0..2.0).contains(&x[0]));
                if x[0] < 1.0 {
                    2.0 / left
                } else {
                    1.0 / (1.0 - left)
                }
            })
            .sum();
        let expected = sum / f64::from(u32::try_from(n).unwrap());
        assert!((batch.log_z.exp() - expected).abs() <= 16.0 * f64::EPSILON * expected);
    }
    assert_eq!(seen, [true, true]);
}
