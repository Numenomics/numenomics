//! Tour of inference algorithms in `numenomics-engine` on a 2D correlated Gaussian target.

use std::error::Error;

use numenomics_engine::core::golden::CorrelatedGaussian;
use numenomics_engine::{
    CoalescenceConfig, ExecutionDevice, ImportanceConfig, InferencePlan, JetSheafConfig,
    NutsConfig, NutsPlan, PolishedInlaConfig, ProposalDist, ResultPayload,
    run_coalescence_parallel, run_importance_parallel, run_jet_sheaf_fd_fallback_parallel,
    run_nuts_plan_parallel, run_polished_inla_parallel,
};

fn main() -> Result<(), Box<dyn Error>> {
    let oracle = CorrelatedGaussian::bivariate([0.0, 0.0], 0.7)?;
    let device = ExecutionDevice::cpu();

    // 1. Multi-chain NUTS
    let nuts_plan = NutsPlan::new(4, 150, 300, 42);
    let nuts_res = run_nuts_plan_parallel(
        nuts_plan.prepare_parallel(&oracle, &device)?,
        &NutsConfig::default(),
    )?;
    if let ResultPayload::ChainDraws { diagnostics, .. } = nuts_res.payload() {
        println!(
            "NUTS:            rhat={:?}, ess_bulk={:.1?}, divergent={}",
            diagnostics.split_rank_rhat, diagnostics.ess_bulk, diagnostics.n_divergent,
        );
    }

    // 2. Importance Sampling with HZ-PSIS tail diagnostics
    let is_plan = InferencePlan::weighted_importance(1024, 42);
    let is_cfg = ImportanceConfig::new(ProposalDist::isotropic_student_t(2, 1.5, 5.0));
    let is_res = run_importance_parallel(is_plan.prepare_parallel(&oracle, &device)?, &is_cfg)?;
    if let ResultPayload::WeightedParticles { data, diagnostics } = is_res.payload() {
        println!(
            "Importance+PSIS: ess_is={:.1}, k_hat={:?}, quality={:?}, log_Z={:?}",
            diagnostics.ess_is, diagnostics.tail_index, diagnostics.quality, data.log_evidence_est,
        );
    }

    // 3. Jet-Sheaf Atlas (partition-of-unity local charts + RQMC)
    let js_plan = InferencePlan::weighted_importance(512, 42);
    let js_res = run_jet_sheaf_fd_fallback_parallel(
        js_plan.prepare_parallel(&oracle, &device)?,
        &JetSheafConfig::default(),
    )?;
    if let ResultPayload::WeightedParticles { data, diagnostics } = js_res.payload() {
        println!(
            "Jet-Sheaf Atlas: ess_is={:.1}, quality={:?}, log_Z={:?}",
            diagnostics.ess_is, diagnostics.quality, data.log_evidence_est,
        );
    }

    // 4. Polished Black-Box INLA
    let inla_plan = InferencePlan::weighted_importance(512, 42);
    let inla_res = run_polished_inla_parallel(
        inla_plan.prepare_parallel(&oracle, &device)?,
        &PolishedInlaConfig::default(),
    )?;
    if let ResultPayload::WeightedParticles { data, diagnostics } = inla_res.payload() {
        println!(
            "Polished INLA:   ess_is={:.1}, quality={:?}, log_Z={:?}",
            diagnostics.ess_is, diagnostics.quality, data.log_evidence_est,
        );
    }

    // 5. Coalescence Unbiased HMC (exact-expectation coupled chains)
    let coal_plan = InferencePlan::nuts(1, 0, 16, 42);
    let coal_res = run_coalescence_parallel(
        coal_plan.prepare_parallel(&oracle, &device)?,
        &CoalescenceConfig::default(),
        |theta| theta[0] * theta[1], // E[theta_0 * theta_1] = rho = 0.7
    )?;
    if let ResultPayload::SignedUnbiasedEstimate { diagnostics, .. } = coal_res.payload() {
        println!(
            "Coalescence HMC: E[x0*x1]={:?} +/- {:?}, all_met={}",
            diagnostics.estimate_mean, diagnostics.replicate_se, diagnostics.all_met,
        );
    }

    Ok(())
}
