//! `CertifiedCore`: Transport-Residual Quadratic-Taylor Certification, All-Events `T1` TV,
//! Theorem-B Finite-Sample Hoeffding Stratification, and Rhee–Glynn Bracket Unbiasing.
//!
//! # Zero-Magic-Numbers Admission Law
//! Evaluates a single root-cell order-$p$ enclosure ($`M_p`$), solves
//! ```text
//! C*(h) = (R / h)^{d_c} * c_cell + (M_p * h^p / (2 * p! * eps))^2 * c_eval
//! ```
//! (optimal enclosure-to-sampling work ratio **`2p : d_c`**), and admits iff `C* <= B`.
//! Otherwise cleanly returns [`CertifiedCoreOutcome::Refused`] with `predicted_cost` and `budget`.

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::enclosure::{
    ReferenceMeasureKind, ResidualEnclosure, ResidualEnclosureTarget, compute_cell_mass_bounds,
    sample_cell_proposal,
};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Scope of the domain claim requested by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClaimScope {
    /// Full `R^{d_c}` claim: requires a finite verified exterior tail ceiling `u_ext`.
    FullSpace,
    /// Box-conditional claim restricted to `Omega = prod_j [domain_lo[j], domain_hi[j]]`.
    BoxConditional,
}

/// Verified domain scope recorded on a certified result.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DomainScope {
    /// Full `R^{d_c}` with verified exterior tail ceiling `u_ext`.
    FullSpace {
        /// Verified upper bound on `int_{R^d \ Omega} p(z) dz`.
        exterior_tail_ceiling: f64,
    },
    /// Strictly conditional on the declared box `Omega` (exterior not bounded/included).
    BoxConditional,
}

/// Configuration for [`run_certified_core`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedCoreConfig {
    /// Target relative or absolute error tolerance `eps > 0` in the cost admission law.
    pub target_eps: f64,
    /// Total compute budget `B > 0` (in arbitrary consistent cost units matching `cell_cost`, `eval_cost`).
    pub cost_budget: f64,
    /// Measured cost of constructing and bounding one partition cell.
    pub cell_cost: f64,
    /// Measured cost of one point residual evaluation.
    pub eval_cost: f64,
    /// Polynomial enclosure order `p` (`1` for constant/linear, `2` for quadratic Taylor).
    pub enclosure_order: usize,
    /// Maximum number of partition cells.
    pub max_cells: usize,
    /// Early-stopping relative gap `(Z_hi - Z_lo) / Z_hi`.
    pub target_relative_gap: f64,
    /// Number of Theorem-B stratified samples to draw across the final partition.
    pub n_strat_samples: usize,
    /// Number of exact rejection draws to collect (0 to skip).
    pub n_rejection_samples: usize,
    /// Hard cap on rejection proposals.
    pub max_rejection_proposals: usize,
    /// Requested claim scope (`FullSpace` or `BoxConditional`).
    pub claim_scope: ClaimScope,
    /// Deterministic `Philox-4x32-10` root seed.
    pub seed: u64,
}

impl Default for CertifiedCoreConfig {
    fn default() -> Self {
        Self {
            target_eps: 1e-2,
            cost_budget: 1e6,
            cell_cost: 10.0,
            eval_cost: 1.0,
            enclosure_order: 2,
            max_cells: 512,
            target_relative_gap: 1e-3,
            n_strat_samples: 1024,
            n_rejection_samples: 0,
            max_rejection_proposals: 100_000,
            claim_scope: ClaimScope::FullSpace,
            seed: 42,
        }
    }
}

/// Result of the zero-magic-number cost admission law `C*(h) <= B`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdmissionAssessment {
    /// Whether `predicted_cost <= budget`.
    pub admitted: bool,
    /// Minimum predicted cost `C*(h*)`.
    pub predicted_cost: f64,
    /// User budget `B`.
    pub budget: f64,
    /// Optimal cell side length `h*`.
    pub optimal_h: f64,
    /// Root box geometric mean side length `R`.
    pub root_scale_r: f64,
    /// Measured order-`p` error constant `M_p`.
    pub m_p: f64,
    /// Theoretical interior optimal enclosure-to-sampling work ratio `2p : d_c`.
    pub optimal_work_ratio: f64,
}

/// Evaluate the zero-magic-number cost admission law on a root cell.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn assess_cost_admission(
    domain_lo: &[f64],
    domain_hi: &[f64],
    root_enclosure: &ResidualEnclosure,
    config: &CertifiedCoreConfig,
) -> AdmissionAssessment {
    let d_c = domain_lo.len().max(1);
    let p = config.enclosure_order.max(1);
    let mut log_vol = 0.0_f64;
    for j in 0..domain_lo.len() {
        let w = (domain_hi[j] - domain_lo[j]).max(1e-300);
        log_vol += w.ln();
    }
    let root_r = (log_vol / (d_c as f64)).exp();

    let rem_w = match root_enclosure {
        ResidualEnclosure::Constant(iv) => iv.width(),
        ResidualEnclosure::QuadraticTaylor { remainder, .. } => remainder.width(),
    };
    let p_i32 = i32::try_from(p).unwrap_or(i32::MAX);
    let d_i32 = i32::try_from(d_c).unwrap_or(i32::MAX);
    let p_fact = (1..=p).fold(1.0_f64, |acc, k| acc * (k as f64));
    let m_p = rem_w * p_fact / root_r.powi(p_i32);

    let ratio_theory = (2.0 * (p as f64)) / (d_c as f64);
    let a_coef = root_r.powi(d_i32) * config.cell_cost;
    let b_denom = 2.0 * p_fact * config.target_eps.max(1e-15);
    let b_coef = (m_p / b_denom).powi(2) * config.eval_cost;

    let h_star = if b_coef <= 0.0 || !b_coef.is_finite() || a_coef <= 0.0 || !a_coef.is_finite() {
        root_r
    } else {
        let raw = ((d_c as f64) * a_coef / ((2.0 * (p as f64)) * b_coef))
            .powf(1.0 / ((d_c + 2 * p) as f64));
        if raw.is_finite() && raw > 0.0 {
            raw.min(root_r)
        } else {
            root_r
        }
    };

    let n_cells_pred = (root_r / h_star).powi(d_i32);
    let n_evals_pred = (m_p * h_star.powi(p_i32) / b_denom).powi(2);
    let predicted_cost = n_cells_pred * config.cell_cost + n_evals_pred * config.eval_cost;
    let admitted = predicted_cost.is_finite() && predicted_cost <= config.cost_budget;

    AdmissionAssessment {
        admitted,
        predicted_cost,
        budget: config.cost_budget,
        optimal_h: h_star,
        root_scale_r: root_r,
        m_p,
        optimal_work_ratio: ratio_theory,
    }
}

/// Reason `CertifiedCore` refused to certify.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RefusalReason {
    /// Predicted cost `C*(h*) > B`.
    BudgetExceeded {
        /// Minimum predicted cost `C*(h*)`.
        predicted_cost: f64,
        /// User budget `B`.
        budget: f64,
    },
    /// Full-space claim requested, but target did not supply a finite exterior tail ceiling.
    UnboundedExteriorTail,
    /// Invalid domain box or target evaluation failure.
    InvalidTarget {
        /// Human-readable detail.
        detail: String,
    },
}

/// Single cell in a `CertifiedCore` partition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedCell {
    /// Lower coordinates of cell `k`.
    pub lower: Vec<f64>,
    /// Upper coordinates of cell `k`.
    pub upper: Vec<f64>,
    /// Enclosure of `r(z)` on cell `k`.
    pub enclosure: ResidualEnclosure,
    /// Certified lower bound `a_k` on cell integral mass.
    pub mass_lo: f64,
    /// Certified upper bound `b_k` on cell integral mass.
    pub mass_hi: f64,
    /// Proposal log-normalizing constant on cell `k`.
    pub log_prop_mass: f64,
}

/// All-Events `T1` Total Variation certificate (Astra).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AllEventsTvCertificate {
    /// Lower box mass `M = sum_k a_k > 0`.
    pub m_lower: f64,
    /// Total mass gap `U = u_ext + sum_k (b_k - a_k)`.
    pub u_gap: f64,
    /// Certified upper bound `d_TV(p, g/M) <= U / (M + U)`.
    pub tv_bound: f64,
    /// Mode-completeness pruning ceiling (largest cell mass `b_k` or gap in partition).
    pub max_cell_gap: f64,
}

/// Theorem-B finite-sample stratified estimator & Hoeffding certificate (Fable).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TheoremBStratifiedEstimate {
    /// Unbiased stratified normalizing-constant estimate `\hat{Z}`.
    pub z_hat: f64,
    /// Total samples allocated `sum_k n_k`.
    pub total_samples: usize,
    /// Per-cell sample counts `n_k`.
    pub cell_counts: Vec<usize>,
    /// Exact integer-allocation Theorem-B standard deviation upper bound:
    /// `0.5 * sqrt(sum_k (b_k - a_k)^2 / n_k)`.
    pub sd_upper_bound: f64,
    /// Exact `sum_k (b_k - a_k)^2 / n_k` appearing in Hoeffding's exponent.
    pub hoeffding_variance_proxy: f64,
}

impl TheoremBStratifiedEstimate {
    /// Certified Hoeffding tail probability bound `Pr(|Z_hat - Z| >= t) <= 2 exp(-2 t^2 / V)`
    /// where `V = sum_k (b_k - a_k)^2 / n_k`.
    #[must_use]
    pub fn hoeffding_tail_prob(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        if self.hoeffding_variance_proxy <= 0.0 {
            return 0.0;
        }
        (2.0 * (-2.0 * t * t / self.hoeffding_variance_proxy).exp()).min(1.0)
    }

    /// Certified finite-sample radius `t` at confidence `1 - alpha`:
    /// `t = sqrt(0.5 * V * ln(2 / alpha))`.
    #[must_use]
    pub fn hoeffding_radius(&self, alpha: f64) -> f64 {
        if self.hoeffding_variance_proxy <= 0.0 {
            return 0.0;
        }
        let a = alpha.clamp(1e-15, 1.0);
        (0.5 * self.hoeffding_variance_proxy * (2.0 / a).ln()).sqrt()
    }
}

/// Serializable, independently replayable proof artifact for `CertifiedCore`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedCoreProof {
    /// Target digest.
    pub target_digest: [u8; 32],
    /// Reference measure used.
    pub reference_measure: ReferenceMeasureKind,
    /// Domain lower corner.
    pub domain_lo: Vec<f64>,
    /// Domain upper corner.
    pub domain_hi: Vec<f64>,
    /// Verified domain scope (`FullSpace` vs `BoxConditional`).
    pub scope: DomainScope,
    /// Disjoint cells covering `Omega`.
    pub cells: Vec<CertifiedCell>,
    /// Claimed lower bound `Z_lo`.
    pub claimed_z_lo: f64,
    /// Claimed upper bound `Z_hi`.
    pub claimed_z_hi: f64,
    /// Claimed `T1` TV bound `U / (M + U)`.
    pub claimed_tv_bound: f64,
}

/// Complete certified output from [`run_certified_core`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedCoreSuccess {
    /// Cost admission assessment.
    pub admission: AdmissionAssessment,
    /// Domain scope (`FullSpace` vs `BoxConditional`).
    pub scope: DomainScope,
    /// Certified lower bound `Z_lo = sum_k a_k`.
    pub z_lo: f64,
    /// Certified upper bound `Z_hi = u_ext + sum_k b_k`.
    pub z_hi: f64,
    /// All-Events `T1` TV certificate.
    pub tv_cert: AllEventsTvCertificate,
    /// Theorem-B finite-sample stratified estimate & Hoeffding bound.
    pub stratified: TheoremBStratifiedEstimate,
    /// Exact i.i.d. rejection draws (row-major `[n_accepted, d_c]`).
    pub rejection_samples: Vec<f64>,
    /// Number of accepted rejection draws.
    pub n_rejection_accepted: usize,
    /// Total rejection proposals attempted.
    pub n_rejection_proposals: usize,
    /// Replayable proof artifact.
    pub proof: CertifiedCoreProof,
}

/// Outcome of [`run_certified_core`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CertifiedCoreOutcome {
    /// Cost law admitted and certification succeeded.
    Certified(Box<CertifiedCoreSuccess>),
    /// Refused cleanly without heuristic fallback.
    Refused {
        /// Reason for refusal.
        reason: RefusalReason,
        /// Cost admission details, if computed.
        admission: Option<AdmissionAssessment>,
    },
}

#[derive(Clone, Copy, Debug)]
struct OrderedGap(f64);

impl PartialEq for OrderedGap {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrderedGap {}
impl PartialOrd for OrderedGap {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedGap {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn build_cell(
    target: &dyn ResidualEnclosureTarget,
    lower: Vec<f64>,
    upper: Vec<f64>,
) -> Option<CertifiedCell> {
    let enclosure = target.residual_enclosure(&lower, &upper)?;
    let (mass_lo, mass_hi, log_prop_mass) =
        compute_cell_mass_bounds(target.reference_measure(), &lower, &upper, &enclosure)?;
    Some(CertifiedCell {
        lower,
        upper,
        enclosure,
        mass_lo,
        mass_hi,
        log_prop_mass,
    })
}

#[allow(clippy::cast_precision_loss)]
fn eval_log_target_point(target: &dyn ResidualEnclosureTarget, z: &[f64]) -> Option<f64> {
    let r = target.eval_log_residual(z)?;
    if !r.is_finite() {
        return None;
    }
    let val = match target.reference_measure() {
        ReferenceMeasureKind::StandardNormal => {
            let mut quad = 0.0;
            for &zj in z {
                quad += zj * zj;
            }
            r - 0.5 * quad - (z.len() as f64) * HALF_LN_2PI
        }
        ReferenceMeasureKind::Lebesgue => r,
    };
    if val.is_finite() { Some(val) } else { None }
}

/// Run `CertifiedCore` on a `ResidualEnclosureTarget` over `[domain_lo, domain_hi]`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_certified_core(
    target: &dyn ResidualEnclosureTarget,
    domain_lo: &[f64],
    domain_hi: &[f64],
    config: &CertifiedCoreConfig,
) -> CertifiedCoreOutcome {
    let d = target.dim();
    if d == 0 || domain_lo.len() != d || domain_hi.len() != d {
        return CertifiedCoreOutcome::Refused {
            reason: RefusalReason::InvalidTarget {
                detail: "dimension mismatch between target and domain box".to_owned(),
            },
            admission: None,
        };
    }
    for j in 0..d {
        if !domain_lo[j].is_finite() || !domain_hi[j].is_finite() || domain_lo[j] >= domain_hi[j] {
            return CertifiedCoreOutcome::Refused {
                reason: RefusalReason::InvalidTarget {
                    detail: format!("invalid domain bounds on axis {j}"),
                },
                admission: None,
            };
        }
    }

    let (scope, u_ext) = match config.claim_scope {
        ClaimScope::FullSpace => match target.exterior_tail_upper_bound(domain_lo, domain_hi) {
            Some(u) if u.is_finite() && u >= 0.0 => (
                DomainScope::FullSpace {
                    exterior_tail_ceiling: u,
                },
                u,
            ),
            _ => {
                return CertifiedCoreOutcome::Refused {
                    reason: RefusalReason::UnboundedExteriorTail,
                    admission: None,
                };
            }
        },
        ClaimScope::BoxConditional => (DomainScope::BoxConditional, 0.0),
    };

    let Some(root_cell) = build_cell(target, domain_lo.to_vec(), domain_hi.to_vec()) else {
        return CertifiedCoreOutcome::Refused {
            reason: RefusalReason::InvalidTarget {
                detail: "failed to enclose root cell".to_owned(),
            },
            admission: None,
        };
    };

    let admission = assess_cost_admission(domain_lo, domain_hi, &root_cell.enclosure, config);
    if !admission.admitted {
        return CertifiedCoreOutcome::Refused {
            reason: RefusalReason::BudgetExceeded {
                predicted_cost: admission.predicted_cost,
                budget: admission.budget,
            },
            admission: Some(admission),
        };
    }

    // Best-first gap refinement
    let max_cells = config.max_cells.max(1);
    let mut cells = Vec::with_capacity(max_cells);
    let mut heap = BinaryHeap::with_capacity(max_cells);
    let mut m_lower = root_cell.mass_lo;
    let mut m_upper_box = root_cell.mass_hi;
    heap.push((
        OrderedGap((root_cell.mass_hi - root_cell.mass_lo).max(0.0)),
        Reverse(0_usize),
    ));
    cells.push(root_cell);

    while cells.len() < max_cells {
        let total_hi = u_ext + m_upper_box;
        if total_hi > 0.0 && (total_hi - m_lower) / total_hi <= config.target_relative_gap {
            break;
        }
        let Some((OrderedGap(worst_gap), Reverse(idx))) = heap.pop() else {
            break;
        };
        if worst_gap <= 0.0 {
            break;
        }
        let parent = &cells[idx];
        let mut split_axis = 0_usize;
        let mut best_score = -1.0_f64;
        for j in 0..d {
            let w = parent.upper[j] - parent.lower[j];
            let weight = match &parent.enclosure {
                ResidualEnclosure::Constant(_) => 1.0,
                ResidualEnclosure::QuadraticTaylor {
                    linear, quad_diag, ..
                } => 1.0 + linear[j].abs() + quad_diag[j].abs() * w,
            };
            let axis_metric = w * weight;
            if axis_metric > best_score {
                best_score = axis_metric;
                split_axis = j;
            }
        }
        let mid = f64::midpoint(parent.lower[split_axis], parent.upper[split_axis]);
        if !(mid > parent.lower[split_axis] && mid < parent.upper[split_axis]) {
            break;
        }

        let left_lo = parent.lower.clone();
        let mut left_hi = parent.upper.clone();
        left_hi[split_axis] = mid;
        let mut right_lo = parent.lower.clone();
        right_lo[split_axis] = mid;
        let right_hi = parent.upper.clone();

        let (Some(left), Some(right)) = (
            build_cell(target, left_lo, left_hi),
            build_cell(target, right_lo, right_hi),
        ) else {
            break;
        };

        m_lower = m_lower - parent.mass_lo + left.mass_lo + right.mass_lo;
        m_upper_box = m_upper_box - parent.mass_hi + left.mass_hi + right.mass_hi;

        let left_gap = (left.mass_hi - left.mass_lo).max(0.0);
        let right_gap = (right.mass_hi - right.mass_lo).max(0.0);
        cells[idx] = left;
        let right_idx = cells.len();
        cells.push(right);
        heap.push((OrderedGap(left_gap), Reverse(idx)));
        heap.push((OrderedGap(right_gap), Reverse(right_idx)));
    }

    // Recompute exact sums from final cells to avoid accumulated subtraction drift
    let m_lower: f64 = cells.iter().map(|c| c.mass_lo).sum();
    let m_upper_box: f64 = cells.iter().map(|c| c.mass_hi).sum();
    let box_gap: f64 = cells.iter().map(|c| (c.mass_hi - c.mass_lo).max(0.0)).sum();
    let max_cell_gap = cells
        .iter()
        .map(|c| (c.mass_hi - c.mass_lo).max(0.0))
        .fold(0.0_f64, f64::max);
    let u_gap = u_ext + box_gap;
    let tv_bound = if m_lower + u_gap > 0.0 {
        u_gap / (m_lower + u_gap)
    } else {
        1.0
    };
    let z_lo = m_lower;
    let z_hi = u_ext + m_upper_box;

    let tv_cert = AllEventsTvCertificate {
        m_lower,
        u_gap,
        tv_bound,
        max_cell_gap,
    };

    // Theorem-B width-proportional stratified allocation & estimation
    let stratified = run_theorem_b_stratified(target, &cells, config.n_strat_samples, config.seed);

    // Optional exact rejection sampling from cell proposals
    let (rejection_samples, n_rejection_accepted, n_rejection_proposals) =
        if config.n_rejection_samples > 0 {
            run_rejection_draws(
                target,
                &cells,
                config.n_rejection_samples,
                config.max_rejection_proposals,
                config.seed,
            )
        } else {
            (Vec::new(), 0, 0)
        };

    let proof = CertifiedCoreProof {
        target_digest: target.target_digest(),
        reference_measure: target.reference_measure(),
        domain_lo: domain_lo.to_vec(),
        domain_hi: domain_hi.to_vec(),
        scope,
        cells,
        claimed_z_lo: z_lo,
        claimed_z_hi: z_hi,
        claimed_tv_bound: tv_bound,
    };

    CertifiedCoreOutcome::Certified(Box::new(CertifiedCoreSuccess {
        admission,
        scope,
        z_lo,
        z_hi,
        tv_cert,
        stratified,
        rejection_samples,
        n_rejection_accepted,
        n_rejection_proposals,
        proof,
    }))
}

#[allow(clippy::cast_precision_loss)]
fn run_theorem_b_stratified(
    target: &dyn ResidualEnclosureTarget,
    cells: &[CertifiedCell],
    n_total: usize,
    seed: u64,
) -> TheoremBStratifiedEstimate {
    let k = cells.len();
    let n_budget = n_total.max(k);
    let gaps: Vec<f64> = cells
        .iter()
        .map(|c| (c.mass_hi - c.mass_lo).max(0.0))
        .collect();
    let total_gap: f64 = gaps.iter().sum();

    // Allocate >= 1 sample per cell, remaining proportional to gap (b_k - a_k)
    let mut counts = vec![1_usize; k];
    let rem = n_budget.saturating_sub(k);
    if rem > 0 {
        if total_gap > 0.0 {
            let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(k);
            let mut assigned = 0_usize;
            for (idx, &g) in gaps.iter().enumerate() {
                let exact = (rem as f64) * (g / total_gap);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let floor_n = exact.floor() as usize;
                counts[idx] += floor_n;
                assigned += floor_n;
                remainders.push((idx, exact - (floor_n as f64)));
            }
            remainders.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(idx, _) in remainders.iter().take(rem.saturating_sub(assigned)) {
                counts[idx] += 1;
            }
        } else {
            for idx in 0..rem {
                counts[idx % k] += 1;
            }
        }
    }

    let measure = target.reference_measure();
    let mut z_hat = 0.0_f64;
    let mut hoeffding_var = 0.0_f64;

    for (cell_idx, cell) in cells.iter().enumerate() {
        let nk = counts[cell_idx];
        let g = gaps[cell_idx];
        hoeffding_var += (g * g) / (nk as f64);

        let mut cell_sum = 0.0_f64;
        for draw_idx in 0..nk {
            let cell_u32 = u32::try_from(cell_idx).unwrap_or(u32::MAX);
            let mut rng = Substream::new(seed, PhaseDomain::Production, cell_u32, draw_idx as u64);
            let (z, log_q_norm) = sample_cell_proposal(
                measure,
                &cell.lower,
                &cell.upper,
                &cell.enclosure,
                cell.log_prop_mass,
                &mut rng,
            );
            if let Some(log_p) = eval_log_target_point(target, &z) {
                cell_sum += (log_p - log_q_norm).exp();
            }
        }
        z_hat += cell_sum / (nk as f64);
    }

    let sd_upper_bound = 0.5 * hoeffding_var.sqrt();
    TheoremBStratifiedEstimate {
        z_hat,
        total_samples: counts.iter().sum(),
        cell_counts: counts,
        sd_upper_bound,
        hoeffding_variance_proxy: hoeffding_var,
    }
}

fn run_rejection_draws(
    target: &dyn ResidualEnclosureTarget,
    cells: &[CertifiedCell],
    n_target: usize,
    max_proposals: usize,
    seed: u64,
) -> (Vec<f64>, usize, usize) {
    let measure = target.reference_measure();
    let d = target.dim();
    let max_log_m = cells
        .iter()
        .map(|c| c.log_prop_mass)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = cells
        .iter()
        .map(|c| (c.log_prop_mass - max_log_m).exp())
        .collect();
    let w_sum: f64 = weights.iter().sum();
    if w_sum <= 0.0 || !w_sum.is_finite() {
        return (Vec::new(), 0, 0);
    }
    let mut cdf = Vec::with_capacity(cells.len());
    let mut acc = 0.0;
    for w in &weights {
        acc += w / w_sum;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let mut accepted = Vec::with_capacity(n_target * d);
    let mut n_acc = 0_usize;
    let mut n_prop = 0_usize;

    while n_acc < n_target && n_prop < max_proposals {
        let mut rng = Substream::new(seed, PhaseDomain::Resampling, 0, n_prop as u64);
        n_prop += 1;
        let u_cell = rng.uniform_f64();
        let cell_idx = cdf
            .partition_point(|&p| p < u_cell)
            .min(cells.len().saturating_sub(1));
        let cell = &cells[cell_idx];
        let (z, log_q_norm) = sample_cell_proposal(
            measure,
            &cell.lower,
            &cell.upper,
            &cell.enclosure,
            cell.log_prop_mass,
            &mut rng,
        );
        let log_q_unnorm = log_q_norm + cell.log_prop_mass;
        if let Some(log_p) = eval_log_target_point(target, &z) {
            let log_alpha = (log_p - log_q_unnorm).min(0.0);
            if rng.uniform_f64().ln() <= log_alpha {
                accepted.extend_from_slice(&z);
                n_acc += 1;
            }
        }
    }

    (accepted, n_acc, n_prop)
}

// ============================================================================
// Blockwise Mode for N Conditionally Independent Low-d Blocks
// ============================================================================

/// Combined result of certifying `N` conditionally independent low-`d` blocks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockwiseCertifiedResult {
    /// Per-block outcomes.
    pub block_outcomes: Vec<CertifiedCoreSuccess>,
    /// Combined `log Z_lo = sum_b ln(Z_{lo,b})`.
    pub total_log_z_lo: f64,
    /// Combined `log Z_hi = sum_b ln(Z_{hi,b})`.
    pub total_log_z_hi: f64,
    /// Combined TV bound `1 - prod_b (1 - tv_b)`.
    pub total_tv_bound: f64,
    /// Combined stratified `log Z_hat = sum_b ln(Z_hat_b)`.
    pub total_log_z_hat: f64,
}

/// Certify `N` conditionally independent low-`d` blocks using [`run_certified_core`].
///
/// Refuses immediately if any block is refused.
///
/// # Errors
/// Returns [`RefusalReason`] if any block fails cost admission or certification.
#[allow(clippy::result_large_err)]
pub fn run_certified_core_blockwise(
    blocks: &[(&dyn ResidualEnclosureTarget, &[f64], &[f64])],
    config: &CertifiedCoreConfig,
) -> Result<BlockwiseCertifiedResult, RefusalReason> {
    let mut outcomes = Vec::with_capacity(blocks.len());
    let mut total_log_z_lo = 0.0_f64;
    let mut total_log_z_hi = 0.0_f64;
    let mut total_log_z_hat = 0.0_f64;
    let mut survival_tv = 1.0_f64;

    for (b_idx, &(target, lo, hi)) in blocks.iter().enumerate() {
        let mut blk_cfg = config.clone();
        blk_cfg.seed = config
            .seed
            .wrapping_add((b_idx as u64).wrapping_mul(0x9E37_79B9));
        match run_certified_core(target, lo, hi, &blk_cfg) {
            CertifiedCoreOutcome::Certified(res) => {
                total_log_z_lo += res.z_lo.max(1e-300).ln();
                total_log_z_hi += res.z_hi.max(1e-300).ln();
                total_log_z_hat += res.stratified.z_hat.max(1e-300).ln();
                survival_tv *= (1.0 - res.tv_cert.tv_bound).clamp(0.0, 1.0);
                outcomes.push(*res);
            }
            CertifiedCoreOutcome::Refused { reason, .. } => return Err(reason),
        }
    }

    Ok(BlockwiseCertifiedResult {
        block_outcomes: outcomes,
        total_log_z_lo,
        total_log_z_hi,
        total_tv_bound: (1.0 - survival_tv).clamp(0.0, 1.0),
        total_log_z_hat,
    })
}

// ============================================================================
// Independent Pure-Rust Replayable Proof Verifier
// ============================================================================

/// Error returned by [`verify_core_proof`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CoreVerifyError {
    /// Target digest mismatch.
    #[error("target digest mismatch")]
    TargetDigestMismatch,
    /// Reference measure mismatch.
    #[error("reference measure mismatch")]
    ReferenceMeasureMismatch,
    /// Invalid domain box.
    #[error("invalid domain box")]
    InvalidDomain,
    /// Cell overlaps another cell or falls outside domain.
    #[error("invalid or overlapping cell at index {0}")]
    InvalidOrOverlappingCell(usize),
    /// Partition does not cover the full domain box volume.
    #[error("partition does not cover declared domain volume")]
    UncoveredDomain,
    /// Recomputed cell enclosure or mass bounds differ from proof.
    #[error("cell mass bound mismatch at index {0}")]
    CellBoundViolation(usize),
    /// Exterior tail bound invalid or missing for `FullSpace` claim.
    #[error("invalid or missing exterior tail bound")]
    InvalidExteriorTail,
    /// Claimed global bounds (`Z_lo`, `Z_hi`, or `tv_bound`) are violated.
    #[error("claimed global bound violation")]
    GlobalBoundViolation,
}

/// Summary minted by [`verify_core_proof`] upon passing all checks.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedCoreSummary {
    /// Independently recomputed lower bound `Z_lo`.
    pub verified_z_lo: f64,
    /// Independently recomputed upper bound `Z_hi`.
    pub verified_z_hi: f64,
    /// Independently recomputed `T1` TV bound `U / (M + U)`.
    pub verified_tv_bound: f64,
    /// Verified domain scope.
    pub scope: DomainScope,
}

fn boxes_overlap_strictly(a_lo: &[f64], a_hi: &[f64], b_lo: &[f64], b_hi: &[f64]) -> bool {
    a_lo.iter()
        .zip(a_hi.iter())
        .zip(b_lo.iter().zip(b_hi.iter()))
        .all(|((&al, &ah), (&bl, &bh))| al < bh && bl < ah)
}

/// Independently replay and verify a [`CertifiedCoreProof`] against `target`.
///
/// # Errors
/// Returns [`CoreVerifyError`] if any geometric, enclosure, or bound check fails.
#[allow(clippy::too_many_lines)]
pub fn verify_core_proof(
    proof: &CertifiedCoreProof,
    target: &dyn ResidualEnclosureTarget,
) -> Result<VerifiedCoreSummary, CoreVerifyError> {
    if proof.target_digest != target.target_digest() {
        return Err(CoreVerifyError::TargetDigestMismatch);
    }
    if proof.reference_measure != target.reference_measure() {
        return Err(CoreVerifyError::ReferenceMeasureMismatch);
    }
    let d = target.dim();
    if d == 0 || proof.domain_lo.len() != d || proof.domain_hi.len() != d || proof.cells.is_empty()
    {
        return Err(CoreVerifyError::InvalidDomain);
    }

    let mut domain_vol = 1.0_f64;
    for j in 0..d {
        let lo = proof.domain_lo[j];
        let hi = proof.domain_hi[j];
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(CoreVerifyError::InvalidDomain);
        }
        domain_vol *= hi - lo;
    }

    let u_ext = match proof.scope {
        DomainScope::FullSpace {
            exterior_tail_ceiling,
        } => {
            let expected = target
                .exterior_tail_upper_bound(&proof.domain_lo, &proof.domain_hi)
                .ok_or(CoreVerifyError::InvalidExteriorTail)?;
            if !expected.is_finite()
                || expected < 0.0
                || !exterior_tail_ceiling.is_finite()
                || exterior_tail_ceiling < expected
            {
                return Err(CoreVerifyError::InvalidExteriorTail);
            }
            exterior_tail_ceiling
        }
        DomainScope::BoxConditional => 0.0,
    };

    let mut sum_vol = 0.0_f64;
    let mut m_lower = 0.0_f64;
    let mut m_upper_box = 0.0_f64;

    for (i, cell) in proof.cells.iter().enumerate() {
        if cell.lower.len() != d || cell.upper.len() != d {
            return Err(CoreVerifyError::InvalidOrOverlappingCell(i));
        }
        let mut vol = 1.0_f64;
        for j in 0..d {
            let lo = cell.lower[j];
            let hi = cell.upper[j];
            if !lo.is_finite()
                || !hi.is_finite()
                || lo >= hi
                || lo < proof.domain_lo[j]
                || hi > proof.domain_hi[j]
            {
                return Err(CoreVerifyError::InvalidOrOverlappingCell(i));
            }
            vol *= hi - lo;
        }
        sum_vol += vol;

        for (k, other) in proof.cells.iter().enumerate().take(i) {
            if boxes_overlap_strictly(&cell.lower, &cell.upper, &other.lower, &other.upper) {
                let _ = k;
                return Err(CoreVerifyError::InvalidOrOverlappingCell(i));
            }
        }

        let enc = target
            .residual_enclosure(&cell.lower, &cell.upper)
            .ok_or(CoreVerifyError::CellBoundViolation(i))?;
        let (re_lo, re_hi, _) =
            compute_cell_mass_bounds(target.reference_measure(), &cell.lower, &cell.upper, &enc)
                .ok_or(CoreVerifyError::CellBoundViolation(i))?;

        if cell.mass_lo > re_lo * (1.0 + 1e-12) + 1e-300
            || cell.mass_hi * (1.0 + 1e-12) + 1e-300 < re_hi
        {
            return Err(CoreVerifyError::CellBoundViolation(i));
        }
        m_lower += re_lo;
        m_upper_box += re_hi;
    }

    let vol_tol = 1e-9 * domain_vol.max(1.0);
    if (sum_vol - domain_vol).abs() > vol_tol {
        return Err(CoreVerifyError::UncoveredDomain);
    }

    let z_lo = m_lower;
    let z_hi = u_ext + m_upper_box;
    let u_gap = u_ext + (m_upper_box - m_lower).max(0.0);
    let tv_bound = if m_lower + u_gap > 0.0 {
        u_gap / (m_lower + u_gap)
    } else {
        1.0
    };

    if proof.claimed_z_lo > z_lo * (1.0 + 1e-11) + 1e-300
        || proof.claimed_z_hi * (1.0 + 1e-11) + 1e-300 < z_hi
        || proof.claimed_tv_bound * (1.0 + 1e-11) + 1e-15 < tv_bound
    {
        return Err(CoreVerifyError::GlobalBoundViolation);
    }

    Ok(VerifiedCoreSummary {
        verified_z_lo: z_lo,
        verified_z_hi: z_hi,
        verified_tv_bound: tv_bound,
        scope: proof.scope,
    })
}

// ============================================================================
// Astra A4: Rhee–Glynn Randomized Bracket Unbiasing (Resumable & Censoring-Safe)
// ============================================================================

/// Resumable, censoring-safe state for [`rhee_glynn_ratio`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RheeGlynnState {
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Geometric tail exponent `gamma` (`r < gamma < 2s`).
    pub gamma: f64,
    /// Maximum truncation level cap (safety cap; e.g., `24`).
    pub max_level: usize,
    /// Number of i.i.d. replicates completed so far.
    pub replicates_done: u64,
    /// Running sum of debiased ratio estimates.
    pub sum_est: f64,
    /// Running sum of squared debiased ratio estimates.
    pub sum_sq: f64,
    /// Number of replicates that hit `max_level` (censoring telemetry).
    pub censored_count: u64,
}

impl RheeGlynnState {
    /// Initialize a fresh resumable Rhee–Glynn state.
    #[must_use]
    pub const fn new(seed: u64, gamma: f64, max_level: usize) -> Self {
        Self {
            seed,
            gamma,
            max_level,
            replicates_done: 0,
            sum_est: 0.0,
            sum_sq: 0.0,
            censored_count: 0,
        }
    }

    /// Current unbiased sample mean across completed replicates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean(&self) -> f64 {
        if self.replicates_done == 0 {
            0.0
        } else {
            self.sum_est / (self.replicates_done as f64)
        }
    }

    /// Current empirical Monte Carlo standard error across completed replicates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn standard_error(&self) -> f64 {
        if self.replicates_done < 2 {
            return f64::INFINITY;
        }
        let n = self.replicates_done as f64;
        let mean = self.sum_est / n;
        let var = ((self.sum_sq / n) - mean * mean).max(0.0) * (n / (n - 1.0));
        (var / n).sqrt()
    }
}

/// Unbias a normalized posterior ratio `mu = int h f / int f` from a convergent deterministic
/// bracket sequence `eval_level(ell) -> (num_lo, num_hi, den_lo, den_hi)` using Rhee–Glynn
/// randomized telescoping with `p_ell proportional to 2^{-gamma * ell}`.
///
/// Resumable via [`RheeGlynnState`]: calling this again with more `n_additional_replicates`
/// continues deterministically from `state.replicates_done` without conditioning on stopping.
pub fn rhee_glynn_ratio<F>(
    state: &mut RheeGlynnState,
    n_additional_replicates: u64,
    mut eval_level: F,
) where
    F: FnMut(usize) -> (f64, f64, f64, f64),
{
    let q = (-state.gamma * core::f64::consts::LN_2).exp(); // 2^{-gamma} in (0, 1)
    let mut cache: Vec<f64> = Vec::new();

    let mut get_ratio = |ell: usize| -> f64 {
        while cache.len() <= ell {
            let k = cache.len();
            let (n_lo, n_hi, d_lo, d_hi) = eval_level(k);
            let n_mid = f64::midpoint(n_lo, n_hi);
            let d_mid = f64::midpoint(d_lo, d_hi);
            cache.push(n_mid / d_mid);
        }
        cache[ell]
    };

    for _ in 0..n_additional_replicates {
        let rep_id = state.replicates_done;
        let mut rng = Substream::new(state.seed, PhaseDomain::Production, 1, rep_id);
        let u = rng.uniform_f64();
        // Sample L >= 0 with Pr(L >= ell) = q^ell
        let raw_l = (u.ln() / q.ln()).floor();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut level = if raw_l.is_finite() && raw_l >= 0.0 {
            raw_l as usize
        } else {
            0
        };
        if level >= state.max_level {
            level = state.max_level;
            state.censored_count += 1;
        }

        let mu0 = get_ratio(0);
        let mut est = mu0;
        let mut prev = mu0;
        let mut surv = q; // Pr(L >= ell) = q^ell
        for ell in 1..=level {
            let cur = get_ratio(ell);
            est += (cur - prev) / surv;
            prev = cur;
            surv *= q;
        }

        state.replicates_done += 1;
        state.sum_est += est;
        state.sum_sq += est * est;
    }
}
