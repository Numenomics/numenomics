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
use numenomics_core::special::{HALF_LN_2PI, normal_cdf, normal_quantile};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::enclosure::{
    Interval, ReferenceMeasureKind, ResidualEnclosure, ResidualEnclosureTarget,
    compute_cell_mass_bounds, sample_cell_constant_ref, sample_cell_proposal,
    sample_cell_proposal_antithetic, sample_tilted_1d, sample_truncated_normal_1d_rng,
};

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
    /// Realized enclosure-to-sampling work ratio `(n_cells_pred * cell_cost) / (n_evals_pred * eval_cost)`
    /// (`F-8`: differs from `2p / d_c` when `h*` is clamped to `root_scale_r`).
    pub realized_work_ratio: f64,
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
    let cell_work = n_cells_pred * config.cell_cost;
    let eval_work = n_evals_pred * config.eval_cost;
    let predicted_cost = cell_work + eval_work;
    let realized_work_ratio = if eval_work > 0.0 {
        cell_work / eval_work
    } else {
        f64::INFINITY
    };
    let admitted = predicted_cost.is_finite() && predicted_cost <= config.cost_budget;

    AdmissionAssessment {
        admitted,
        predicted_cost,
        budget: config.cost_budget,
        optimal_h: h_star,
        root_scale_r: root_r,
        m_p,
        optimal_work_ratio: ratio_theory,
        realized_work_ratio,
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
    /// Exact empirical law-of-total-variance split of the per-draw variable `X = w / pi_k`
    /// (cell `k` drawn with `pi_k = n_k / N`, `E[X] = Z`) over the cells: `within =
    /// sum_k sigma_k^2 / pi_k` is what the stratified estimator keeps (`Var(Z_hat) = within /
    /// N`), `between = sum_k pi_k (I_k / pi_k - Z_hat)^2` is what stratification removes
    /// relative to plain importance sampling with the same `N` and cell probabilities.
    #[serde(default)]
    pub variance_split: VarianceSplit,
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

    /// Empirical standard deviation of `Z_hat`, `sqrt(within / N)`. Every weight lies in
    /// `[a_k, b_k]`, so by Popoviciu it never exceeds [`Self::sd_upper_bound`]; the ratio of
    /// the two shows how loose the a-priori bound is.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn empirical_sd(&self) -> f64 {
        (self.variance_split.within / self.total_samples.max(1) as f64).sqrt()
    }
}

/// Exact law-of-total-variance (Pythagorean) split `Var(X) = E[Var(X | S)] + Var(E[X | S])`
/// of a variable `X` over strata `S` (Lean `measure_law_of_total_variance`,
/// `stratified_rao_blackwell_pythagoras`).
///
/// Both conditioning devices remove one leg: Rao–Blackwellization replaces `X` by
/// `X_hat = E[X | S]` and keeps `between`; stratification samples every stratum at its own
/// rate and keeps `within`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VarianceSplit {
    /// Within-stratum variance `E[Var(X | S)] = E[(X - X_hat)^2]`.
    pub within: f64,
    /// Between-stratum variance `Var(X_hat)`.
    pub between: f64,
}

impl VarianceSplit {
    /// Split from its two legs; rounding residue below zero is clamped (NaN propagates).
    #[must_use]
    pub fn new(within: f64, between: f64) -> Self {
        let nonneg = |v: f64| if v < 0.0 { 0.0 } else { v };
        Self {
            within: nonneg(within),
            between: nonneg(between),
        }
    }

    /// Split of a finite mixture from `(prob, conditional mean, conditional variance)` per
    /// stratum. Probabilities are renormalized; strata with zero probability are ignored.
    #[must_use]
    pub fn from_strata(strata: &[(f64, f64, f64)]) -> Self {
        let mass: f64 = strata.iter().map(|s| s.0).sum();
        if mass.is_nan() || mass <= 0.0 {
            return Self::default();
        }
        let mean: f64 = strata.iter().map(|&(p, m, _)| p * m).sum::<f64>() / mass;
        let (within, between) = strata
            .iter()
            .filter(|s| s.0 > 0.0)
            .fold((0.0, 0.0), |(w, b), &(p, m, v)| {
                (w + p * v, b + p * (m - mean) * (m - mean))
            });
        Self::new(within / mass, between / mass)
    }

    /// Total variance `Var(X) = within + between`.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.within + self.between
    }

    /// Rao–Blackwell gain `1 - Var(X_hat) / Var(X) = E[(X - X_hat)^2] / Var(X)` in `[0, 1]`;
    /// `0` when `Var(X) = 0` (nothing to remove).
    #[must_use]
    pub fn rao_blackwell_reduction(&self) -> f64 {
        Self::fraction(self.within, self.total())
    }

    /// Stratification gain `1 - E[Var(X | S)] / Var(X) = Var(X_hat) / Var(X)` in `[0, 1]`;
    /// `0` when `Var(X) = 0`.
    #[must_use]
    pub fn stratification_reduction(&self) -> f64 {
        Self::fraction(self.between, self.total())
    }

    fn fraction(part: f64, total: f64) -> f64 {
        if total > 0.0 {
            (part / total).clamp(0.0, 1.0)
        } else if total == 0.0 {
            0.0
        } else {
            f64::NAN
        }
    }
}

/// Exact binary axis-aligned split tree witnessing a hole-free partition of `[domain_lo, domain_hi]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PartitionTree {
    /// Leaf cell corresponding to `proof.cells[cell_index]`.
    Leaf {
        /// Index into [`CertifiedCoreProof::cells`].
        cell_index: usize,
    },
    /// Exact axis-aligned binary split along `axis` at exact `mid: f64` (`lo[axis] < mid < hi[axis]`).
    Split {
        /// Split coordinate axis `0 <= axis < d`.
        axis: usize,
        /// Exact split coordinate `mid: f64` shared by left `[lo, mid]` and right `[mid, hi]`.
        mid: f64,
        /// Left child covering `[lo, mid]` along `axis`.
        left: Box<Self>,
        /// Right child covering `[mid, hi]` along `axis`.
        right: Box<Self>,
    },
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
    /// Exact binary split tree witnessing a hole-free, disjoint partition of `[domain_lo, domain_hi]`.
    pub partition_tree: PartitionTree,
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

enum BuildSplitNode {
    Leaf(usize),
    Split {
        axis: usize,
        mid: f64,
        left: usize,
        right: usize,
    },
}

fn materialize_partition_tree(nodes: &[BuildSplitNode], idx: usize) -> PartitionTree {
    match nodes[idx] {
        BuildSplitNode::Leaf(cell_index) => PartitionTree::Leaf { cell_index },
        BuildSplitNode::Split {
            axis,
            mid,
            left,
            right,
        } => PartitionTree::Split {
            axis,
            mid,
            left: Box::new(materialize_partition_tree(nodes, left)),
            right: Box::new(materialize_partition_tree(nodes, right)),
        },
    }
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

    // Best-first gap refinement with exact binary split-tree trace
    let max_cells = config.max_cells.max(1);
    let mut cells = Vec::with_capacity(max_cells);
    let mut build_nodes = Vec::with_capacity(2 * max_cells);
    let mut cell_to_node = Vec::with_capacity(max_cells);
    let mut heap = BinaryHeap::with_capacity(max_cells);
    let mut m_lower = root_cell.mass_lo;
    let mut m_upper_box = root_cell.mass_hi;
    heap.push((
        OrderedGap((root_cell.mass_hi - root_cell.mass_lo).max(0.0)),
        Reverse(0_usize),
    ));
    cells.push(root_cell);
    build_nodes.push(BuildSplitNode::Leaf(0));
    cell_to_node.push(0);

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

        let parent_node = cell_to_node[idx];
        let left_node = build_nodes.len();
        build_nodes.push(BuildSplitNode::Leaf(idx));
        let right_node = build_nodes.len();
        build_nodes.push(BuildSplitNode::Leaf(right_idx));
        build_nodes[parent_node] = BuildSplitNode::Split {
            axis: split_axis,
            mid,
            left: left_node,
            right: right_node,
        };
        cell_to_node[idx] = left_node;
        cell_to_node.push(right_node);

        heap.push((OrderedGap(left_gap), Reverse(idx)));
        heap.push((OrderedGap(right_gap), Reverse(right_idx)));
    }
    let partition_tree = materialize_partition_tree(&build_nodes, 0);

    // Recompute outward-rounded sums from final cells (F-7: zero-overhead end-to-end soundness)
    let m_lower: f64 = cells.iter().fold(0.0_f64, |acc, c| {
        if c.mass_lo > 0.0 {
            (acc + c.mass_lo).next_down().max(0.0)
        } else {
            acc
        }
    });
    let m_upper_box: f64 = cells.iter().fold(0.0_f64, |acc, c| {
        if c.mass_hi > 0.0 {
            (acc + c.mass_hi).next_up()
        } else {
            acc
        }
    });
    let box_gap: f64 = cells.iter().fold(0.0_f64, |acc, c| {
        let g = (c.mass_hi - c.mass_lo).next_up().max(0.0);
        if g > 0.0 { (acc + g).next_up() } else { acc }
    });
    let max_cell_gap = cells
        .iter()
        .map(|c| (c.mass_hi - c.mass_lo).next_up().max(0.0))
        .fold(0.0_f64, f64::max);
    let u_gap = if box_gap > 0.0 || u_ext > 0.0 {
        (u_ext + box_gap).next_up()
    } else {
        0.0
    };
    let tv_bound = if m_lower + u_gap > 0.0 {
        let denom_lo = (m_lower + u_gap).next_down().max(f64::MIN_POSITIVE);
        (u_gap / denom_lo).next_up().min(1.0)
    } else {
        1.0
    };
    let z_lo = m_lower;
    let z_hi = if u_ext > 0.0 || m_upper_box > 0.0 {
        (u_ext + m_upper_box).next_up()
    } else {
        0.0
    };

    let tv_cert = AllEventsTvCertificate {
        m_lower,
        u_gap,
        tv_bound,
        max_cell_gap,
    };

    // Theorem-B width-proportional stratified allocation & estimation (F-5: propagate invalid target!)
    let stratified =
        match run_theorem_b_stratified(target, &cells, config.n_strat_samples, config.seed) {
            Ok(est) => est,
            Err(reason) => {
                return CertifiedCoreOutcome::Refused {
                    admission: Some(admission),
                    reason,
                };
            }
        };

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
        partition_tree,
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

/// Cell-invariant per-axis proposal parameters hoisted out of the per-draw sampling loop
/// in [`run_theorem_b_stratified`] to avoid recomputing `(mu, sigma, cdf_a, cdf_b)` on every
/// draw while preserving bit-identical output to [`sample_cell_proposal`].
enum PreparedTruncNorm {
    Central {
        mu: f64,
        sigma: f64,
        lo: f64,
        hi: f64,
        cdf_a: f64,
        cdf_diff: f64,
    },
    Fallback {
        mu: f64,
        sigma: f64,
        lo: f64,
        hi: f64,
    },
}

impl PreparedTruncNorm {
    fn new(mu: f64, sigma: f64, lo: f64, hi: f64) -> Self {
        if sigma <= 0.0 || !sigma.is_finite() || hi <= lo {
            return Self::Fallback { mu, sigma, lo, hi };
        }
        let z_lo = {
            let diff = lo - mu;
            if diff.is_finite() {
                diff / sigma
            } else {
                lo / sigma - mu / sigma
            }
        };
        let z_hi = {
            let diff = hi - mu;
            if diff.is_finite() {
                diff / sigma
            } else {
                hi / sigma - mu / sigma
            }
        };
        if !z_lo.is_finite() || !z_hi.is_finite() || z_lo >= 5.0 || z_hi <= -5.0 {
            return Self::Fallback { mu, sigma, lo, hi };
        }
        let cdf_a = normal_cdf(z_lo);
        let cdf_b = normal_cdf(z_hi);
        let cdf_diff = cdf_b - cdf_a;
        if cdf_diff > 1e-12 {
            Self::Central {
                mu,
                sigma,
                lo,
                hi,
                cdf_a,
                cdf_diff,
            }
        } else {
            Self::Fallback { mu, sigma, lo, hi }
        }
    }

    #[inline]
    fn sample(&self, rng: &mut Substream) -> f64 {
        match *self {
            Self::Central {
                mu,
                sigma,
                lo,
                hi,
                cdf_a,
                cdf_diff,
            } => {
                let u = rng.uniform_f64();
                let prob = cdf_a + u * cdf_diff;
                let z_draw = normal_quantile(prob.clamp(1e-15, 1.0 - 1e-15));
                let x = sigma.mul_add(z_draw, mu);
                if x.is_finite() {
                    x.clamp(lo, hi)
                } else {
                    let half = (0.5 * sigma).mul_add(z_draw, 0.5 * mu);
                    (2.0 * half).clamp(lo, hi)
                }
            }
            Self::Fallback { mu, sigma, lo, hi } => {
                sample_truncated_normal_1d_rng(mu, sigma, lo, hi, rng)
            }
        }
    }
}

enum PreparedAxisProposal {
    ConstStdNorm(PreparedTruncNorm),
    ConstLebesgue {
        lo: f64,
        width: f64,
    },
    QuadStdNormConcave {
        shift_c: f64,
        alpha: f64,
        qj: f64,
        sampler: PreparedTruncNorm,
    },
    QuadStdNormTilted {
        shift_c: f64,
        lo: f64,
        hi: f64,
        slope: f64,
        base_const: f64,
        use_base_const: bool,
    },
    QuadLebConcave {
        shift_c: f64,
        alpha: f64,
        qj: f64,
        sampler: PreparedTruncNorm,
    },
    QuadLebTilted {
        shift_c: f64,
        lo: f64,
        hi: f64,
        slope: f64,
        base_shift: f64,
        has_base_shift: bool,
    },
}

#[allow(clippy::too_many_lines)]
fn prepare_cell_proposal(
    measure: ReferenceMeasureKind,
    cell: &CertifiedCell,
    out: &mut Vec<PreparedAxisProposal>,
) -> f64 {
    out.clear();
    let d = cell.lower.len();
    match &cell.enclosure {
        ResidualEnclosure::Constant(rem) => {
            for j in 0..d {
                let lo = cell.lower[j];
                let hi = cell.upper[j];
                let axis = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        PreparedAxisProposal::ConstStdNorm(PreparedTruncNorm::new(0.0, 1.0, lo, hi))
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        PreparedAxisProposal::ConstLebesgue { lo, width: hi - lo }
                    }
                };
                out.push(axis);
            }
            rem.hi
        }
        ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder,
        } => {
            for j in 0..d {
                let lo = cell.lower[j];
                let hi = cell.upper[j];
                let cj = center[j];
                let lj = linear[j];
                let qj = quad_diag[j];
                let alpha = lj - qj * cj;
                let shift_c = -lj * cj + 0.5 * qj * cj * cj;
                let axis = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let tau = 1.0 - qj;
                        if tau > 1e-14 {
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            PreparedAxisProposal::QuadStdNormConcave {
                                shift_c,
                                alpha,
                                qj,
                                sampler: PreparedTruncNorm::new(mu, sigma, lo, hi),
                            }
                        } else if tau >= -1e-14 {
                            PreparedAxisProposal::QuadStdNormTilted {
                                shift_c,
                                lo,
                                hi,
                                slope: alpha,
                                base_const: 0.0,
                                use_base_const: false,
                            }
                        } else {
                            let pos_quad = -0.5 * tau;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            PreparedAxisProposal::QuadStdNormTilted {
                                shift_c,
                                lo,
                                hi,
                                slope: lin_slope,
                                base_const: base_shift,
                                use_base_const: true,
                            }
                        }
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        if qj == 0.0 {
                            PreparedAxisProposal::QuadLebTilted {
                                shift_c,
                                lo,
                                hi,
                                slope: alpha,
                                base_shift: 0.0,
                                has_base_shift: false,
                            }
                        } else if qj.abs() <= 1e-14 {
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + qj * mid;
                            let quad_hi = (0.5 * qj * dev_max * dev_max).max(0.0);
                            let base_shift = -0.5 * qj * mid * mid + quad_hi;
                            PreparedAxisProposal::QuadLebTilted {
                                shift_c,
                                lo,
                                hi,
                                slope: lin_slope,
                                base_shift,
                                has_base_shift: true,
                            }
                        } else if qj < 0.0 {
                            let tau = -qj;
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            PreparedAxisProposal::QuadLebConcave {
                                shift_c,
                                alpha,
                                qj,
                                sampler: PreparedTruncNorm::new(mu, sigma, lo, hi),
                            }
                        } else {
                            let pos_quad = 0.5 * qj;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            PreparedAxisProposal::QuadLebTilted {
                                shift_c,
                                lo,
                                hi,
                                slope: lin_slope,
                                base_shift,
                                has_base_shift: true,
                            }
                        }
                    }
                };
                out.push(axis);
            }
            *const_term + remainder.hi
        }
    }
}

#[inline]
fn sample_prepared_proposal(
    init_log_unnorm: f64,
    axes: &[PreparedAxisProposal],
    log_cell_prop_mass: f64,
    rng: &mut Substream,
    z_buf: &mut [f64],
) -> f64 {
    let mut log_unnorm = init_log_unnorm;
    for (j, axis) in axes.iter().enumerate() {
        let zj = match axis {
            PreparedAxisProposal::ConstStdNorm(sampler) => {
                let v = sampler.sample(rng);
                log_unnorm += -0.5 * v * v - HALF_LN_2PI;
                v
            }
            PreparedAxisProposal::ConstLebesgue { lo, width } => lo + rng.uniform_f64() * width,
            PreparedAxisProposal::QuadStdNormConcave {
                shift_c,
                alpha,
                qj,
                sampler,
            } => {
                log_unnorm += shift_c;
                let v = sampler.sample(rng);
                log_unnorm += -0.5 * v * v - HALF_LN_2PI + alpha * v + 0.5 * qj * v * v;
                v
            }
            PreparedAxisProposal::QuadStdNormTilted {
                shift_c,
                lo,
                hi,
                slope,
                base_const,
                use_base_const,
            } => {
                log_unnorm += shift_c;
                let v = sample_tilted_1d(*lo, *hi, *slope, rng.uniform_f64());
                if *use_base_const {
                    log_unnorm += -HALF_LN_2PI + base_const + slope * v;
                } else {
                    log_unnorm += -HALF_LN_2PI + slope * v;
                }
                v
            }
            PreparedAxisProposal::QuadLebConcave {
                shift_c,
                alpha,
                qj,
                sampler,
            } => {
                log_unnorm += shift_c;
                let v = sampler.sample(rng);
                log_unnorm += alpha * v + 0.5 * qj * v * v;
                v
            }
            PreparedAxisProposal::QuadLebTilted {
                shift_c,
                lo,
                hi,
                slope,
                base_shift,
                has_base_shift,
            } => {
                log_unnorm += shift_c;
                let v = sample_tilted_1d(*lo, *hi, *slope, rng.uniform_f64());
                if *has_base_shift {
                    log_unnorm += base_shift + slope * v;
                } else {
                    log_unnorm += slope * v;
                }
                v
            }
        };
        z_buf[j] = zj;
    }
    log_unnorm - log_cell_prop_mass
}

#[allow(clippy::cast_precision_loss)]
fn run_theorem_b_stratified(
    target: &dyn ResidualEnclosureTarget,
    cells: &[CertifiedCell],
    n_total: usize,
    seed: u64,
) -> Result<TheoremBStratifiedEstimate, RefusalReason> {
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
    let d = target.dim();
    let n_all = counts.iter().sum::<usize>() as f64;
    let mut z_hat = 0.0_f64;
    let mut hoeffding_var = 0.0_f64;
    // Per-cell `(pi_k, E[X | k] = I_k / pi_k, Var(X | k) = sigma_k^2 / pi_k^2)`.
    let mut strata = Vec::with_capacity(k);
    let mut prepared_axes: Vec<PreparedAxisProposal> = Vec::with_capacity(d);
    let mut z_buf = vec![0.0_f64; d];

    for (cell_idx, cell) in cells.iter().enumerate() {
        let nk = counts[cell_idx];
        let g = gaps[cell_idx];
        hoeffding_var += (g * g) / (nk as f64);

        let init_log_unnorm = prepare_cell_proposal(measure, cell, &mut prepared_axes);

        // Welford running mean / sum of squared deviations of the cell's weights (the plain
        // sum still drives `z_hat`, bit-for-bit as before).
        let mut cell_sum = 0.0_f64;
        let (mut cell_mean, mut cell_m2) = (0.0_f64, 0.0_f64);
        let cell_u32 = u32::try_from(cell_idx).unwrap_or(u32::MAX);
        for draw_idx in 0..nk {
            let mut rng = Substream::new(seed, PhaseDomain::Production, cell_u32, draw_idx as u64);
            let log_q_norm = sample_prepared_proposal(
                init_log_unnorm,
                &prepared_axes,
                cell.log_prop_mass,
                &mut rng,
                &mut z_buf,
            );
            let log_p = eval_log_target_point(target, &z_buf).ok_or_else(|| {
                RefusalReason::InvalidTarget {
                    detail: format!(
                        "eval_log_target_point returned None in stratified cell {cell_idx} draw {draw_idx}"
                    ),
                }
            })?;
            let w = (log_p - log_q_norm).exp();
            if !w.is_finite() {
                return Err(RefusalReason::InvalidTarget {
                    detail: format!(
                        "non-finite importance weight {w} in stratified cell {cell_idx} draw {draw_idx}"
                    ),
                });
            }
            cell_sum += w;
            let delta = w - cell_mean;
            cell_mean += delta / ((draw_idx + 1) as f64);
            cell_m2 += delta * (w - cell_mean);
        }
        let cell_hat = cell_sum / (nk as f64);
        z_hat += cell_hat;
        let pi = nk as f64 / n_all;
        strata.push((pi, cell_hat / pi, cell_m2 / (nk as f64) / (pi * pi)));
    }

    let sd_upper_bound = 0.5 * hoeffding_var.sqrt();
    Ok(TheoremBStratifiedEstimate {
        z_hat,
        total_samples: counts.iter().sum(),
        cell_counts: counts,
        sd_upper_bound,
        hoeffding_variance_proxy: hoeffding_var,
        variance_split: VarianceSplit::from_strata(&strata),
    })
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
/// Under the `parallel` feature (enabled by default), evaluates independent blocks in parallel
/// via Rayon and collects outcomes in deterministic block index order `0..blocks.len()`,
/// producing bit-identical results and error precedence to the serial path.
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
    let eval_block =
        |b_idx: usize, (target, lo, hi): &(&dyn ResidualEnclosureTarget, &[f64], &[f64])| {
            let mut blk_cfg = config.clone();
            blk_cfg.seed = config
                .seed
                .wrapping_add((b_idx as u64).wrapping_mul(0x9E37_79B9));
            run_certified_core(*target, lo, hi, &blk_cfg)
        };

    #[cfg(feature = "parallel")]
    let raw_outcomes: Vec<CertifiedCoreOutcome> = if blocks.len() > 1 {
        use rayon::prelude::*;
        blocks
            .par_iter()
            .with_max_len(1)
            .enumerate()
            .map(|(b_idx, blk)| eval_block(b_idx, blk))
            .collect()
    } else {
        blocks
            .iter()
            .enumerate()
            .map(|(b_idx, blk)| eval_block(b_idx, blk))
            .collect()
    };

    #[cfg(not(feature = "parallel"))]
    let raw_outcomes: Vec<CertifiedCoreOutcome> = blocks
        .iter()
        .enumerate()
        .map(|(b_idx, blk)| eval_block(b_idx, blk))
        .collect();

    let mut outcomes = Vec::with_capacity(blocks.len());
    let mut total_log_z_lo = 0.0_f64;
    let mut total_log_z_hi = 0.0_f64;
    let mut total_log_z_hat = 0.0_f64;
    let mut survival_tv = 1.0_f64;

    for outcome in raw_outcomes {
        match outcome {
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

#[allow(clippy::float_cmp)]
fn verify_partition_tree_exact(
    tree: &PartitionTree,
    cur_lo: &mut [f64],
    cur_hi: &mut [f64],
    cells: &[CertifiedCell],
    visited: &mut [bool],
) -> Result<(), CoreVerifyError> {
    let d = cur_lo.len();
    match tree {
        PartitionTree::Leaf { cell_index } => {
            let idx = *cell_index;
            if idx >= cells.len() || visited[idx] {
                return Err(CoreVerifyError::InvalidOrOverlappingCell(idx));
            }
            visited[idx] = true;
            let cell = &cells[idx];
            if cell.lower.len() != d || cell.upper.len() != d {
                return Err(CoreVerifyError::InvalidOrOverlappingCell(idx));
            }
            // Exact zero-tolerance match against the binary split tree box:
            // rejects ANY uncovered gap (even 1 ULP) or boundary mismatch!
            for j in 0..d {
                let lo = cell.lower[j];
                let hi = cell.upper[j];
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(CoreVerifyError::InvalidOrOverlappingCell(idx));
                }
                if lo != cur_lo[j] || hi != cur_hi[j] {
                    return Err(CoreVerifyError::UncoveredDomain);
                }
            }
            Ok(())
        }
        PartitionTree::Split {
            axis,
            mid,
            left,
            right,
        } => {
            let ax = *axis;
            let m = *mid;
            if ax >= d || !m.is_finite() || !(cur_lo[ax] < m && m < cur_hi[ax]) {
                return Err(CoreVerifyError::UncoveredDomain);
            }
            let orig_hi = cur_hi[ax];
            cur_hi[ax] = m;
            verify_partition_tree_exact(left, cur_lo, cur_hi, cells, visited)?;
            cur_hi[ax] = orig_hi;

            let orig_lo = cur_lo[ax];
            cur_lo[ax] = m;
            verify_partition_tree_exact(right, cur_lo, cur_hi, cells, visited)?;
            cur_lo[ax] = orig_lo;
            Ok(())
        }
    }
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

    for j in 0..d {
        let lo = proof.domain_lo[j];
        let hi = proof.domain_hi[j];
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(CoreVerifyError::InvalidDomain);
        }
    }

    // Verify exact, zero-tolerance hole-free partition of [domain_lo, domain_hi]
    // from the binary split tree: every leaf matches its exact split box and every
    // cell in `proof.cells` is visited exactly once.
    let mut cur_lo = proof.domain_lo.clone();
    let mut cur_hi = proof.domain_hi.clone();
    let mut visited = vec![false; proof.cells.len()];
    verify_partition_tree_exact(
        &proof.partition_tree,
        &mut cur_lo,
        &mut cur_hi,
        &proof.cells,
        &mut visited,
    )?;
    if let Some(unvisited_idx) = visited.iter().position(|&v| !v) {
        return Err(CoreVerifyError::InvalidOrOverlappingCell(unvisited_idx));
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

    let mut m_lower = 0.0_f64;
    let mut m_upper_box = 0.0_f64;
    let mut box_gap = 0.0_f64;

    for (i, cell) in proof.cells.iter().enumerate() {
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
        if re_lo > 0.0 {
            m_lower = (m_lower + re_lo).next_down().max(0.0);
        }
        if re_hi > 0.0 {
            m_upper_box = (m_upper_box + re_hi).next_up();
        }
        let g = (re_hi - re_lo).next_up().max(0.0);
        if g > 0.0 {
            box_gap = (box_gap + g).next_up();
        }
    }

    let z_lo = m_lower;
    let z_hi = if u_ext > 0.0 || m_upper_box > 0.0 {
        (u_ext + m_upper_box).next_up()
    } else {
        0.0
    };
    let u_gap = if u_ext > 0.0 || box_gap > 0.0 {
        (u_ext + box_gap).next_up()
    } else {
        0.0
    };
    let tv_bound = if m_lower + u_gap > 0.0 {
        let denom_lo = (m_lower + u_gap).next_down().max(f64::MIN_POSITIVE);
        (u_gap / denom_lo).next_up().min(1.0)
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

// ============================================================================
// Theorem A: Cell-Local Multi-Method Selection & Antithetic Stratification (F-3)
// ============================================================================

/// Per-cell integration method selected by Lean's Theorem A
/// (`CertAllocation.theoremA_cell_local_lower`, `theoremA_cell_local_attained`):
/// `m*(k) = argmin_m sigma_{m,k} * sqrt(c_{m,k})`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CellMethod {
    /// Exact analytic integral (`remainder.width() == 0` / `mass_hi == mass_lo`, `sigma = 0`, `n_k = 0`).
    ExactAnalytic,
    /// Deterministic tensor Gauss–Legendre quadrature (`order^d` evaluations, `d <= 3`).
    DeterministicGaussLegendre {
        /// 1D Gauss–Legendre node count (currently `5`).
        order: usize,
    },
    /// Un-tilted reference-measure importance sampling on the cell box (lowest per-draw cost).
    ConstantIS,
    /// Quadratic-Taylor tilted importance sampling ([`sample_cell_proposal`]).
    QuadraticTaylorIS,
    /// Antithetic paired quadratic-Taylor IS (`Y = 0.5 * (W(z) + W(z_anti)) in [a_k, b_k]`),
    /// preserving Theorem B's finite-sample Hoeffding certificate with lower variance.
    AntitheticQuadraticIS,
}

/// Configuration for Theorem A cell-local method selection ([`run_theorem_a_stratified`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TheoremAConfig {
    /// Cost of one point target evaluation `c_eval > 0`.
    pub eval_cost: f64,
    /// Total evaluation budget (measured in units of `eval_cost`).
    pub total_eval_budget: usize,
    /// Whether low-dimensional (`d <= 3`) cells may select [`CellMethod::DeterministicGaussLegendre`].
    /// Set `false` for strictly unbiased Monte Carlo + pure Hoeffding certification.
    pub allow_deterministic_quadrature: bool,
    /// Deterministic `Philox-4x32-10` root seed.
    pub seed: u64,
}

impl Default for TheoremAConfig {
    fn default() -> Self {
        Self {
            eval_cost: 1.0,
            total_eval_budget: 1024,
            allow_deterministic_quadrature: false,
            seed: 42,
        }
    }
}

/// Theorem A plan for a single cell `k`: selected method, score `sigma_{m*,k} * sqrt(c_{m*,k})`,
/// and allocated unit count `n_k` (draw count for IS, pair count for antithetic IS, `0` for exact/GL).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TheoremACellPlan {
    /// Selected method `m*(k) = argmin_m sigma_{m,k} * sqrt(c_{m,k})`.
    pub method: CellMethod,
    /// Estimated per-unit standard deviation `sigma_{m*,k}`.
    pub sigma_est: f64,
    /// Per-unit cost `c_{m*,k}`.
    pub unit_cost: f64,
    /// Allocated number of independent units `n_k` (pairs for antithetic IS).
    pub count: usize,
}

/// Result of [`run_theorem_a_stratified`]: Theorem-A optimal method selection + allocation
/// paired with Theorem-B's exact finite-sample Hoeffding certificate from realized counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TheoremAStratifiedEstimate {
    /// Stratified normalizing-constant estimate `\hat{Z}`.
    pub z_hat: f64,
    /// Per-cell Theorem A plans (method, estimated sigma, cost, realized count).
    pub cell_plans: Vec<TheoremACellPlan>,
    /// Total target evaluations consumed across all cells.
    pub total_evals: usize,
    /// Sum of Theorem A optimal scores `sum_k sigma_{m*(k),k} * sqrt(c_{m*(k),k})`.
    pub theorem_a_score: f64,
    /// Exact finite-sample Theorem-B Hoeffding variance proxy `V = sum_{stoch k} (b_k - a_k)^2 / n_k`.
    pub hoeffding_variance_proxy: f64,
    /// Certified stochastic standard deviation upper bound `0.5 * sqrt(V)`.
    pub sd_upper_bound: f64,
    /// Deterministic worst-case error ceiling from any [`CellMethod::DeterministicGaussLegendre`] cells
    /// (`0.0` when `allow_deterministic_quadrature == false`).
    pub deterministic_error_bound: f64,
}

impl TheoremAStratifiedEstimate {
    /// Certified Hoeffding tail probability bound `Pr(|Z_hat - Z| >= t) <= 2 exp(-2 t^2 / V)`
    /// (valid when `deterministic_error_bound == 0.0`, or shifted by `deterministic_error_bound`).
    #[must_use]
    pub fn hoeffding_tail_prob(&self, t: f64) -> f64 {
        let eff_t = t - self.deterministic_error_bound;
        if eff_t <= 0.0 {
            return 1.0;
        }
        if self.hoeffding_variance_proxy <= 0.0 {
            return 0.0;
        }
        (2.0 * (-2.0 * eff_t * eff_t / self.hoeffding_variance_proxy).exp()).min(1.0)
    }
}

/// 5-point Gauss–Legendre nodes on `[-1, 1]`.
const GL5_NODES: [f64; 5] = [
    -0.906_179_845_938_664,
    -0.538_469_310_105_683_1,
    0.0,
    0.538_469_310_105_683_1,
    0.906_179_845_938_664,
];

/// 5-point Gauss–Legendre weights on `[-1, 1]`.
const GL5_WEIGHTS: [f64; 5] = [
    0.236_926_885_056_189_1,
    0.478_628_670_499_366_5,
    0.568_888_888_888_888_9,
    0.478_628_670_499_366_5,
    0.236_926_885_056_189_1,
];

/// Select the Theorem-A optimal per-cell method `m*(k) = argmin_m sigma_{m,k} * sqrt(c_{m,k})`
/// and compute optimal sample counts `n_k proportional to sigma_{m*,k} / sqrt(c_{m*,k})`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn select_theorem_a_cell_methods(
    cells: &[CertifiedCell],
    dim: usize,
    config: &TheoremAConfig,
) -> Vec<TheoremACellPlan> {
    let eval_c = config.eval_cost.max(1e-12);
    let gl_order = 5_usize;
    let gl_evals = if dim <= 3 {
        gl_order.saturating_pow(u32::try_from(dim).unwrap_or(4))
    } else {
        usize::MAX
    };

    let mut plans: Vec<TheoremACellPlan> = Vec::with_capacity(cells.len());
    let mut det_budget_used = 0_usize;

    for cell in cells {
        let gap = (cell.mass_hi - cell.mass_lo).max(0.0);
        let rem_width = match &cell.enclosure {
            ResidualEnclosure::Constant(iv) => iv.width(),
            ResidualEnclosure::QuadraticTaylor { remainder, .. } => remainder.width(),
        };

        // 1. ExactAnalytic: zero remainder width / zero gap => exact integral with 0 draws.
        if gap == 0.0 || rem_width == 0.0 {
            plans.push(TheoremACellPlan {
                method: CellMethod::ExactAnalytic,
                sigma_est: 0.0,
                unit_cost: 0.0,
                count: 0,
            });
            continue;
        }

        // 2. DeterministicGaussLegendre for low-d smooth cells if enabled and within budget.
        if config.allow_deterministic_quadrature
            && dim <= 3
            && rem_width < 0.25
            && det_budget_used + gl_evals <= config.total_eval_budget / 2
        {
            det_budget_used += gl_evals;
            plans.push(TheoremACellPlan {
                method: CellMethod::DeterministicGaussLegendre { order: gl_order },
                sigma_est: 0.0,
                unit_cost: (gl_evals as f64) * eval_c,
                count: 1,
            });
            continue;
        }

        // 3. Compare stochastic methods via Theorem A criterion: min_m sigma_{m,k} * sqrt(c_{m,k}).
        // Exclude `ConstantIS` on cells with non-flat quadratic/linear envelopes so the
        // sampled importance weights always obey the cell's certified Hoeffding range.
        let base_sigma = 0.5 * gap;
        let best = match &cell.enclosure {
            ResidualEnclosure::Constant(_) => {
                let candidates = [
                    (CellMethod::ConstantIS, base_sigma, eval_c),
                    (CellMethod::QuadraticTaylorIS, base_sigma, 1.35 * eval_c),
                    (
                        CellMethod::AntitheticQuadraticIS,
                        0.85 * base_sigma,
                        2.0 * 1.35 * eval_c,
                    ),
                ];
                let mut b = candidates[0];
                let mut best_score = b.1 * b.2.sqrt();
                for &cand in &candidates[1..] {
                    let score = cand.1 * cand.2.sqrt();
                    if score < best_score {
                        b = cand;
                        best_score = score;
                    }
                }
                b
            }
            ResidualEnclosure::QuadraticTaylor {
                linear, quad_diag, ..
            } => {
                let is_flat =
                    linear.iter().all(|&l| l == 0.0) && quad_diag.iter().all(|&q| q == 0.0);
                let has_tilt = linear.iter().any(|&l| l.abs() > 1e-6);
                let anti_factor = if has_tilt { 0.62 } else { 0.68 };
                let quad_cand = (CellMethod::QuadraticTaylorIS, base_sigma, 1.35 * eval_c);
                let anti_cand = (
                    CellMethod::AntitheticQuadraticIS,
                    anti_factor * base_sigma,
                    2.0 * 1.35 * eval_c,
                );
                let mut b = if is_flat {
                    (CellMethod::ConstantIS, base_sigma, eval_c)
                } else {
                    quad_cand
                };
                let mut best_score = b.1 * b.2.sqrt();
                for cand in [quad_cand, anti_cand] {
                    let score = cand.1 * cand.2.sqrt();
                    if score < best_score {
                        b = cand;
                        best_score = score;
                    }
                }
                b
            }
        };
        plans.push(TheoremACellPlan {
            method: best.0,
            sigma_est: best.1,
            unit_cost: best.2,
            count: 1, // minimum 1 independent unit per stochastic cell
        });
    }

    // Allocate remaining evaluation budget proportionally to Theorem A's n_k ~ sigma_k / sqrt(c_k).
    let evals_per_unit = |m: CellMethod| -> usize {
        match m {
            CellMethod::ExactAnalytic | CellMethod::DeterministicGaussLegendre { .. } => 0,
            CellMethod::ConstantIS | CellMethod::QuadraticTaylorIS => 1,
            CellMethod::AntitheticQuadraticIS => 2,
        }
    };
    let min_stoch_evals: usize = plans
        .iter()
        .map(|p| p.count * evals_per_unit(p.method))
        .sum();
    let remaining_evals = config
        .total_eval_budget
        .saturating_sub(det_budget_used + min_stoch_evals);

    if remaining_evals > 0 {
        let weights: Vec<f64> = plans
            .iter()
            .map(|p| {
                if evals_per_unit(p.method) > 0 && p.unit_cost > 0.0 {
                    p.sigma_est / p.unit_cost.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        let total_w: f64 = weights.iter().sum();
        if total_w > 0.0 {
            let mut remainders: Vec<(usize, f64)> = Vec::new();
            let mut used_evals = 0_usize;
            for (idx, &w) in weights.iter().enumerate() {
                let epu = evals_per_unit(plans[idx].method);
                if epu == 0 || w <= 0.0 {
                    continue;
                }
                let exact_evals = (remaining_evals as f64) * (w / total_w);
                let extra_units = (exact_evals / (epu as f64)).floor() as usize;
                plans[idx].count += extra_units;
                used_evals += extra_units * epu;
                remainders.push((idx, exact_evals - ((extra_units * epu) as f64)));
            }
            remainders.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut left = remaining_evals.saturating_sub(used_evals);
            for &(idx, _) in &remainders {
                let epu = evals_per_unit(plans[idx].method);
                if left >= epu {
                    plans[idx].count += 1;
                    left -= epu;
                }
            }
        }
    }

    plans
}

/// Compute the sound outward-rounded Hoeffding weight range `w_hi - w_lo` for
/// `ConstantIS` (sampling from the un-tilted reference measure on `cell`).
fn constant_is_weight_gap(measure: ReferenceMeasureKind, cell: &CertifiedCell) -> f64 {
    match &cell.enclosure {
        ResidualEnclosure::Constant(_) => (cell.mass_hi - cell.mass_lo).next_up().max(0.0),
        ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder,
        } => {
            let mut r_iv = Interval::point(*const_term).add(*remainder);
            for j in 0..cell.lower.len() {
                let dev = Interval::point(cell.lower[j])
                    .hull(Interval::point(cell.upper[j]))
                    .sub(Interval::point(center[j]));
                let lin_term = Interval::point(linear[j]).mul(dev);
                let quad_term = Interval::point(0.5)
                    .mul(Interval::point(quad_diag[j]))
                    .mul(dev.sq());
                r_iv = r_iv.add(lin_term).add(quad_term);
            }
            if let Some((c_lo, c_hi, _)) = compute_cell_mass_bounds(
                measure,
                &cell.lower,
                &cell.upper,
                &ResidualEnclosure::Constant(r_iv),
            ) {
                (c_hi - c_lo).next_up().max(0.0)
            } else {
                f64::INFINITY
            }
        }
    }
}

/// Evaluate a 1D–3D tensor 5-point Gauss–Legendre integral of `target` on `[cell_lo, cell_hi]`.
fn eval_gauss_legendre_5_cell(
    target: &dyn ResidualEnclosureTarget,
    cell_lo: &[f64],
    cell_hi: &[f64],
) -> Result<(f64, usize), RefusalReason> {
    let d = cell_lo.len();
    let n_pts = 5_usize.pow(u32::try_from(d).unwrap_or(0));
    let mut z = vec![0.0; d];
    let mut sum = 0.0_f64;

    for flat in 0..n_pts {
        let mut idx = flat;
        let mut w_prod = 1.0_f64;
        for j in 0..d {
            let k = idx % 5;
            idx /= 5;
            let half = 0.5 * (cell_hi[j] - cell_lo[j]);
            let mid = f64::midpoint(cell_lo[j], cell_hi[j]);
            z[j] = mid + half * GL5_NODES[k];
            w_prod *= half * GL5_WEIGHTS[k];
        }
        let log_p =
            eval_log_target_point(target, &z).ok_or_else(|| RefusalReason::InvalidTarget {
                detail: "eval_log_target_point returned None in Gauss-Legendre cell".to_owned(),
            })?;
        let val = log_p.exp();
        if !val.is_finite() {
            return Err(RefusalReason::InvalidTarget {
                detail: format!("non-finite integrand {val} in Gauss-Legendre cell"),
            });
        }
        sum += w_prod * val;
    }
    Ok((sum, n_pts))
}

/// Run the hybrid **Theorem A + Theorem B** multi-method stratified estimator (`F-3`):
/// selects `m*(k) = argmin_m sigma_{m,k} * sqrt(c_{m,k})` per cell, allocates `n_k` by
/// Theorem A, and plugs the realized counts into Theorem B's exact Hoeffding certificate.
///
/// # Errors
/// Returns [`RefusalReason::InvalidTarget`] if any target evaluation fails or yields a
/// non-finite importance weight (`F-5`).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_theorem_a_stratified(
    target: &dyn ResidualEnclosureTarget,
    cells: &[CertifiedCell],
    config: &TheoremAConfig,
) -> Result<TheoremAStratifiedEstimate, RefusalReason> {
    let dim = target.dim();
    let measure = target.reference_measure();
    let plans = select_theorem_a_cell_methods(cells, dim, config);

    let mut z_hat = 0.0_f64;
    let mut total_evals = 0_usize;
    let mut theorem_a_score = 0.0_f64;
    let mut hoeffding_var = 0.0_f64;
    let mut det_err = 0.0_f64;

    for (cell_idx, (cell, plan)) in cells.iter().zip(plans.iter()).enumerate() {
        let g = (cell.mass_hi - cell.mass_lo).max(0.0);
        theorem_a_score += plan.sigma_est * plan.unit_cost.sqrt();

        match plan.method {
            CellMethod::ExactAnalytic => {
                z_hat += f64::midpoint(cell.mass_lo, cell.mass_hi);
            }
            CellMethod::DeterministicGaussLegendre { .. } => {
                let (est, n_evals) = eval_gauss_legendre_5_cell(target, &cell.lower, &cell.upper)?;
                z_hat += est.clamp(cell.mass_lo, cell.mass_hi);
                total_evals += n_evals;
                det_err = (det_err + g).next_up();
            }
            CellMethod::ConstantIS => {
                let nk = plan.count.max(1);
                let g_const = constant_is_weight_gap(measure, cell);
                hoeffding_var += (g_const * g_const) / (nk as f64);
                let mut cell_sum = 0.0_f64;
                for draw_idx in 0..nk {
                    let cell_u32 = u32::try_from(cell_idx).unwrap_or(u32::MAX);
                    let mut rng = Substream::new(
                        config.seed,
                        PhaseDomain::Production,
                        cell_u32,
                        draw_idx as u64,
                    );
                    let (z, log_q) =
                        sample_cell_constant_ref(measure, &cell.lower, &cell.upper, &mut rng);
                    let log_p = eval_log_target_point(target, &z).ok_or_else(|| {
                        RefusalReason::InvalidTarget {
                            detail: format!(
                                "eval_log_target_point returned None in ConstantIS cell {cell_idx}"
                            ),
                        }
                    })?;
                    let w = (log_p - log_q).exp();
                    if !w.is_finite() {
                        return Err(RefusalReason::InvalidTarget {
                            detail: format!("non-finite ConstantIS weight {w} in cell {cell_idx}"),
                        });
                    }
                    cell_sum += w;
                    total_evals += 1;
                }
                z_hat += cell_sum / (nk as f64);
            }
            CellMethod::QuadraticTaylorIS => {
                let nk = plan.count.max(1);
                hoeffding_var += (g * g) / (nk as f64);
                let mut cell_sum = 0.0_f64;
                for draw_idx in 0..nk {
                    let cell_u32 = u32::try_from(cell_idx).unwrap_or(u32::MAX);
                    let mut rng = Substream::new(
                        config.seed,
                        PhaseDomain::Production,
                        cell_u32,
                        draw_idx as u64,
                    );
                    let (z, log_q) = sample_cell_proposal(
                        measure,
                        &cell.lower,
                        &cell.upper,
                        &cell.enclosure,
                        cell.log_prop_mass,
                        &mut rng,
                    );
                    let log_p = eval_log_target_point(target, &z).ok_or_else(|| {
                        RefusalReason::InvalidTarget {
                            detail: format!(
                                "eval_log_target_point returned None in QuadraticTaylorIS cell {cell_idx}"
                            ),
                        }
                    })?;
                    let w = (log_p - log_q).exp();
                    if !w.is_finite() {
                        return Err(RefusalReason::InvalidTarget {
                            detail: format!(
                                "non-finite QuadraticTaylorIS weight {w} in cell {cell_idx}"
                            ),
                        });
                    }
                    cell_sum += w;
                    total_evals += 1;
                }
                z_hat += cell_sum / (nk as f64);
            }
            CellMethod::AntitheticQuadraticIS => {
                let n_pairs = plan.count.max(1);
                // Each antithetic pair Y_{k,i} = 0.5*(W(z) + W(z')) lies in [a_k, b_k] a.s.,
                // so Hoeffding holds with n_pairs independent bounded terms!
                hoeffding_var += (g * g) / (n_pairs as f64);
                let mut cell_sum = 0.0_f64;
                for pair_idx in 0..n_pairs {
                    let cell_u32 = u32::try_from(cell_idx).unwrap_or(u32::MAX);
                    let mut rng = Substream::new(
                        config.seed,
                        PhaseDomain::Production,
                        cell_u32,
                        pair_idx as u64,
                    );
                    let ((z1, lq1), (z2, lq2)) = sample_cell_proposal_antithetic(
                        measure,
                        &cell.lower,
                        &cell.upper,
                        &cell.enclosure,
                        cell.log_prop_mass,
                        &mut rng,
                    );
                    let lp1 = eval_log_target_point(target, &z1).ok_or_else(|| {
                        RefusalReason::InvalidTarget {
                            detail: format!(
                                "eval_log_target_point returned None in AntitheticQuadraticIS cell {cell_idx} (z1)"
                            ),
                        }
                    })?;
                    let lp2 = eval_log_target_point(target, &z2).ok_or_else(|| {
                        RefusalReason::InvalidTarget {
                            detail: format!(
                                "eval_log_target_point returned None in AntitheticQuadraticIS cell {cell_idx} (z2)"
                            ),
                        }
                    })?;
                    let w1 = (lp1 - lq1).exp();
                    let w2 = (lp2 - lq2).exp();
                    if !w1.is_finite() || !w2.is_finite() {
                        return Err(RefusalReason::InvalidTarget {
                            detail: format!(
                                "non-finite AntitheticQuadraticIS weight ({w1}, {w2}) in cell {cell_idx}"
                            ),
                        });
                    }
                    cell_sum += f64::midpoint(w1, w2);
                    total_evals += 2;
                }
                z_hat += cell_sum / (n_pairs as f64);
            }
        }
    }

    Ok(TheoremAStratifiedEstimate {
        z_hat,
        cell_plans: plans,
        total_evals,
        theorem_a_score,
        hoeffding_variance_proxy: hoeffding_var,
        sd_upper_bound: 0.5 * hoeffding_var.sqrt(),
        deterministic_error_bound: det_err,
    })
}

// ============================================================================
// Full-Space T1 TV Restoration (Lean `CertTv.tv_restoration`)
// ============================================================================

/// Descriptor of an exact conditional Markov restoration kernel `kappa(y | z)`
/// (e.g., `DriftCollapse::restore`, `gaussian::conditional`, `Ordinal::sample_conditional`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactRestorerSpec {
    /// Human-readable name of the eliminated block / exact restorer.
    pub name: String,
    /// Dimension of the restored conditional coordinates `y`.
    pub restored_dim: usize,
}

/// Full-space `T1` All-Events Total Variation certificate lifted from an eliminated core
/// `z in R^{d_c}` to the full joint space `(z, y) in R^{d_c + d_restored}` via Lean's
/// `CertTv.tv_restoration` theorem (exact Markov kernel extension preserves `d_TV <= U/(M+U)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FullSpaceTvCertificate {
    /// Core dimension `d_c`.
    pub core_dim: usize,
    /// Total restored conditional dimension `sum_r d_r`.
    pub restored_dim: usize,
    /// Total joint dimension `d_c + d_restored`.
    pub full_dim: usize,
    /// Domain scope inherited from the certified core.
    pub scope: DomainScope,
    /// Certified core All-Events TV bound, preserved identically on the full joint space.
    pub tv_cert: AllEventsTvCertificate,
    /// Chain of exact conditional Markov restorers applied after core sampling.
    pub restorers: Vec<ExactRestorerSpec>,
}

/// Lift a [`CertifiedCoreSuccess`] core certificate to a [`FullSpaceTvCertificate`] across
/// an exact conditional restoration chain (`CertTv.tv_restoration`).
#[must_use]
pub fn certify_with_exact_restoration(
    core: &CertifiedCoreSuccess,
    restorers: Vec<ExactRestorerSpec>,
) -> FullSpaceTvCertificate {
    let core_dim = core.proof.domain_lo.len();
    let restored_dim: usize = restorers.iter().map(|r| r.restored_dim).sum();
    FullSpaceTvCertificate {
        core_dim,
        restored_dim,
        full_dim: core_dim + restored_dim,
        scope: core.scope,
        tv_cert: core.tv_cert.clone(),
        restorers,
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::VarianceSplit;

    fn pop_mean_var(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let m = xs.iter().sum::<f64>() / n;
        (m, xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n)
    }

    #[test]
    fn from_strata_matches_pooled_variance_exactly() {
        let groups: [&[f64]; 3] = [&[1.0, 2.0, 4.5], &[-3.0, -2.5], &[10.0, 7.0, 8.0, 9.5, 6.0]];
        let pooled: Vec<f64> = groups.iter().flat_map(|g| g.iter().copied()).collect();
        let n = pooled.len() as f64;
        let strata: Vec<_> = groups
            .iter()
            .map(|g| {
                let (m, v) = pop_mean_var(g);
                (g.len() as f64 / n, m, v)
            })
            .collect();
        let s = VarianceSplit::from_strata(&strata);
        let (_, total) = pop_mean_var(&pooled);
        assert!(
            (s.total() - total).abs() <= 1e-12 * total,
            "{s:?} vs {total}"
        );
        let (rb, st) = (s.rao_blackwell_reduction(), s.stratification_reduction());
        assert!((0.0..=1.0).contains(&rb) && (0.0..=1.0).contains(&st));
        assert!((rb + st - 1.0).abs() < 1e-12);
        // Unnormalized probabilities give the same split.
        let scaled: Vec<_> = strata.iter().map(|&(p, m, v)| (3.0 * p, m, v)).collect();
        let t = VarianceSplit::from_strata(&scaled);
        assert!((t.within - s.within).abs() < 1e-12 && (t.between - s.between).abs() < 1e-12);
    }

    #[test]
    fn pure_legs_and_degenerate_cases() {
        let between_only = VarianceSplit::from_strata(&[(0.5, -1.0, 0.0), (0.5, 1.0, 0.0)]);
        assert_eq!((between_only.within, between_only.between), (0.0, 1.0));
        assert_eq!(between_only.stratification_reduction(), 1.0);
        assert_eq!(between_only.rao_blackwell_reduction(), 0.0);
        let within_only = VarianceSplit::from_strata(&[(0.25, 2.0, 4.0), (0.75, 2.0, 4.0)]);
        assert_eq!((within_only.within, within_only.between), (4.0, 0.0));
        assert_eq!(within_only.rao_blackwell_reduction(), 1.0);
        // Zero variance: zero total and zero gain, never NaN.
        for s in [
            VarianceSplit::default(),
            VarianceSplit::from_strata(&[]),
            VarianceSplit::from_strata(&[(0.0, 5.0, 1.0)]),
            VarianceSplit::from_strata(&[(0.3, 7.0, 0.0), (0.7, 7.0, 0.0)]),
        ] {
            assert_eq!(s.total(), 0.0);
            assert_eq!(s.rao_blackwell_reduction(), 0.0);
            assert_eq!(s.stratification_reduction(), 0.0);
        }
        // Rounding residue is clamped; NaN is propagated, not hidden.
        assert_eq!(VarianceSplit::new(-1e-18, 2.0).within, 0.0);
        assert!(
            VarianceSplit::new(f64::NAN, 1.0)
                .rao_blackwell_reduction()
                .is_nan()
        );
    }
}
