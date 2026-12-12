//! Registry of all 24 benchmark targets across the 5 suites.

pub mod bayesflow_sbi;
pub mod challenging_geometries;
pub mod nuts_hmc;
pub mod ood_heldout;
pub mod pathfinder;

use std::sync::Arc;

use crate::{EvalTarget, Suite};

/// Instantiate all targets belonging to `suite` (or all 24 targets if `None`).
pub fn build_targets(suite: Option<Suite>) -> Vec<Arc<dyn EvalTarget>> {
    let all: Vec<Arc<dyn EvalTarget>> = vec![
        // Suite 1: nuts_hmc (4)
        Arc::new(nuts_hmc::Hg14Mvn250d::new()),
        Arc::new(nuts_hmc::Hg14LogisticGerman::new()),
        Arc::new(nuts_hmc::Hg14HierLogistic::new()),
        Arc::new(nuts_hmc::Hg14StochasticVol::new()),
        // Suite 2: challenging_geometries (3)
        Arc::new(challenging_geometries::NealsFunnel10d::new()),
        Arc::new(challenging_geometries::RadonHier::new()),
        Arc::new(challenging_geometries::LowRankAniso50d::new()),
        // Suite 3: pathfinder (4)
        Arc::new(pathfinder::PfEightSchoolsCp::new()),
        Arc::new(pathfinder::PfNealsFunnel10d),
        Arc::new(pathfinder::PfEarningsReg::new()),
        Arc::new(pathfinder::PfGlmBinomial::new()),
        // Suite 4: bayesflow_sbi (5)
        Arc::new(bayesflow_sbi::SbibmTwoMoons::new()),
        Arc::new(bayesflow_sbi::SbibmSlcp::new()),
        Arc::new(bayesflow_sbi::SbibmGaussianMixture::new()),
        Arc::new(bayesflow_sbi::SbibmBernoulliGlm::new()),
        Arc::new(bayesflow_sbi::SbibmSirEpidemic::new()),
        // Suite 5: ood_heldout (8, locked_ood = true)
        Arc::new(ood_heldout::OodRotatedAsymmetricMultimodal::new()),
        Arc::new(ood_heldout::OodSkewedTFunnel),
        Arc::new(ood_heldout::OodCoupledRosenbrockBanana::new()),
        Arc::new(ood_heldout::OodStudentTCurvedRidge::new()),
        Arc::new(ood_heldout::OodCrossedRePoisson::new()),
        Arc::new(ood_heldout::OodHeteroskedasticHeavyTailHier::new()),
        Arc::new(ood_heldout::OodPeriodicGpTimeseries::new()),
        Arc::new(ood_heldout::OodOverfittedGmm::new()),
    ];

    match suite {
        None => all,
        Some(s) => all.into_iter().filter(|t| t.suite() == s).collect(),
    }
}
