#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

pub mod math;
pub mod runners;
pub mod suites;

use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_vnext::target::Target;
use numenomics_vnext::types::SimulatorModel;
use serde::{Deserialize, Serialize};

/// Benchmark suite identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    NutsHmc,
    /// Funnel, hierarchical radon and low-rank anisotropic posteriors (formerly `nutpie`; the
    /// suite never ran the external `nutpie` package). Deserializes the legacy `"nutpie"` too.
    #[serde(alias = "nutpie")]
    ChallengingGeometries,
    Pathfinder,
    BayesflowSbi,
    OodHeldout,
}

impl Suite {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NutsHmc => "nuts_hmc",
            Self::ChallengingGeometries => "challenging_geometries",
            Self::Pathfinder => "pathfinder",
            Self::BayesflowSbi => "bayesflow_sbi",
            Self::OodHeldout => "ood_heldout",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nuts_hmc" => Some(Self::NutsHmc),
            // `nutpie` is the backward-compatible alias of the renamed suite.
            "challenging_geometries" | "nutpie" => Some(Self::ChallengingGeometries),
            "pathfinder" => Some(Self::Pathfinder),
            "bayesflow_sbi" => Some(Self::BayesflowSbi),
            "ood_heldout" => Some(Self::OodHeldout),
            _ => None,
        }
    }

    pub const fn all() -> [Self; 5] {
        [
            Self::NutsHmc,
            Self::ChallengingGeometries,
            Self::Pathfinder,
            Self::BayesflowSbi,
            Self::OodHeldout,
        ]
    }
}

/// Exact-gradient target for the paper evaluation & OOD suite.
pub trait EvalTarget: Target + Send + Sync {
    /// Canonical target name.
    fn name(&self) -> &'static str;

    /// Suite this target belongs to.
    fn suite(&self) -> Suite;

    /// `true` iff this target is in the locked held-out OOD generalization set.
    fn locked_ood(&self) -> bool {
        self.suite() == Suite::OodHeldout
    }

    /// Optional reference posterior `(mean, sd)` per coordinate for accuracy scoring.
    fn ref_moments(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        None
    }

    /// `true` iff the exact target marginals are Gaussian with `(mean, sd) = ref_moments()`,
    /// making 1D Gaussian Wasserstein-1 scoring meaningful.
    fn has_gaussian_marginals(&self) -> bool {
        false
    }

    /// Optional forward simulator for SBI evaluation (`bayesflow_sbi` suite).
    fn simulator(&self) -> Option<SimulatorModel> {
        None
    }

    /// Optional deterministic initial point for gradient tests (defaults to zeros).
    fn test_point(&self) -> Vec<f64> {
        vec![0.1; self.dim()]
    }
}

/// Structured JSON output record matching the release-dashboard schema.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalRecord {
    pub suite: String,
    pub target: String,
    pub dim: usize,
    pub locked_ood: bool,
    pub method: String,
    pub seed: u64,
    pub time_s: f64,
    pub evals: u64,
    pub divs: u64,
    pub max_rhat: Option<f64>,
    pub min_ess: Option<f64>,
    pub ess_per_s: Option<f64>,
    pub mean_err: Option<f64>,
    pub sd_err: Option<f64>,
    pub sliced_w1: Option<f64>,
    /// Observed draw count. A worker that never returned has no observation.
    #[serde(default)]
    pub draws: Option<usize>,
    pub status: String,
}

/// Compute sample `(mean, sd)` per coordinate from pooled draws `[n_draws][dim]`.
pub fn sample_mean_sd(draws: &[Vec<f64>], dim: usize) -> (Vec<f64>, Vec<f64>) {
    let n = draws.len();
    if n == 0 || dim == 0 {
        return (vec![0.0; dim], vec![0.0; dim]);
    }
    let nf = n as f64;
    let mut mean = vec![0.0; dim];
    for row in draws {
        for (j, &v) in row.iter().take(dim).enumerate() {
            mean[j] += v;
        }
    }
    for m in &mut mean {
        *m /= nf;
    }
    let mut var = vec![0.0; dim];
    for row in draws {
        for (j, &v) in row.iter().take(dim).enumerate() {
            let d = v - mean[j];
            var[j] += d * d;
        }
    }
    let denom = (n.saturating_sub(1)).max(1) as f64;
    let sd: Vec<f64> = var.into_iter().map(|v| (v / denom).sqrt()).collect();
    (mean, sd)
}

/// Compute standardized worst-case mean and sd errors:
/// `mean_err = max_j |hat_mu_j - mu_j| / max(sd_j, 1e-8)`
/// `sd_err   = max_j |hat_sd_j - sd_j| / max(sd_j, 1e-8)`
pub fn compute_moment_errors(
    draws: &[Vec<f64>],
    ref_mean: &[f64],
    ref_sd: &[f64],
) -> (Option<f64>, Option<f64>) {
    if draws.is_empty() || ref_mean.is_empty() || ref_mean.len() != ref_sd.len() {
        return (None, None);
    }
    let d = ref_mean.len();
    let (hat_mean, hat_sd) = sample_mean_sd(draws, d);
    let mut max_m = 0.0_f64;
    let mut max_s = 0.0_f64;
    for j in 0..d {
        let scale = ref_sd[j].abs().max(1e-8);
        let me = (hat_mean[j] - ref_mean[j]).abs() / scale;
        let se = (hat_sd[j] - ref_sd[j]).abs() / scale;
        max_m = if me.is_nan() || max_m.is_nan() {
            f64::NAN
        } else {
            max_m.max(me)
        };
        max_s = if se.is_nan() || max_s.is_nan() {
            f64::NAN
        } else {
            max_s.max(se)
        };
    }
    (Some(max_m), Some(max_s))
}

/// Mean 1D Wasserstein-1 distance across coordinate marginals between `draws` and a
/// Gaussianized reference `N(ref_mean, ref_sd^2)` (or empirical `ref_draws` if provided).
pub fn compute_marginal_w1(draws: &[Vec<f64>], ref_mean: &[f64], ref_sd: &[f64]) -> Option<f64> {
    if draws.len() < 4 || ref_mean.is_empty() || ref_mean.len() != ref_sd.len() {
        return None;
    }
    let n = draws.len();
    let d = ref_mean.len();
    let mut total_w1 = 0.0;
    let mut col = Vec::with_capacity(n);
    for j in 0..d {
        col.clear();
        for row in draws {
            let v = row[j];
            if !v.is_finite() {
                return Some(f64::NAN);
            }
            col.push(v);
        }
        col.sort_by(f64::total_cmp);
        let scale = ref_sd[j].abs().max(1e-8);
        let mut w1 = 0.0;
        for (i, &x) in col.iter().enumerate() {
            let p = ((i as f64) + 0.5) / (n as f64);
            let z = norm_icdf(p);
            let q_ref = ref_mean[j] + ref_sd[j] * z;
            w1 += (x - q_ref).abs() / scale;
        }
        total_w1 += w1 / (n as f64);
    }
    Some(total_w1 / (d as f64))
}

/// Acklam-style inverse standard normal CDF for W1 reference quantiles.
fn norm_icdf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    let p_low = 0.02425;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - p_low {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Compute `(max_rhat, min_bulk_ess)` across all coordinates from `[n_chains][n_draws][dim]`.
pub fn compute_rhat_ess(chains: &[Vec<Vec<f64>>], dim: usize) -> (Option<f64>, Option<f64>) {
    if chains.len() < 2 || chains.iter().any(|c| c.len() < 8) || dim == 0 {
        return (None, None);
    }
    let mut max_rhat = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    for j in 0..dim {
        let coord_chains: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|draw| draw[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = coord_chains.iter().map(Vec::as_slice).collect();
        let rhat = rank_split_rhat(&refs);
        let ess = bulk_tail_ess(&refs);
        max_rhat = if rhat.value.is_nan() || max_rhat.is_nan() {
            f64::NAN
        } else {
            max_rhat.max(rhat.value)
        };
        min_ess = if ess.ess_bulk.is_nan() || min_ess.is_nan() {
            f64::NAN
        } else {
            min_ess.min(ess.ess_bulk)
        };
    }
    (Some(max_rhat), Some(min_ess))
}
