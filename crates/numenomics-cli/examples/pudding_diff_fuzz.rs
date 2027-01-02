//! Deterministic Layer-2 Lean↔Rust Differential Fuzzing Corpus Generator.
//!
//! Invoked offline in CI (0 ns sampling hot-path cost) to emit strict JSON corpora directly
//! from the REAL production Rust implementations and validate them against
//! `Numenomics/pudding@94ba77b393bb810821c816291a5bcc0a0d4f026a`'s `plan_validator`:
//!
//! - `check-walnuts` (`walnuts-diff/v1`): `numenomics_kernels::walnuts`, `numenomics_algo::nuts`,
//!   and `numenomics_cert::diffref` (>= 250 cases + negative controls)
//! - `check-cert` (`exact-norm-cert/v1`): builds real `numenomics_model::Model`s and calls
//!   `numenomics_passes::audit_normalization_provenance` across all 11 families x 4 supports
//!   (>= 110 cases + negative control)
//! - `check-plan` / `check-contract` / `check-rewrite`: compiles 11 representative `.num` models
//!   (including Beta-Binomial, Gamma-Poisson, and Dirichlet-Multinomial conjugate eliminations)
//!   through `numenomics_cli` (`--plan-json` / `plan --contract` / `plan --rewrite-pair`)
//!   plus 11 mutated negative-control drift files
//! - `check-structural` (`structural-diff/v1`): all 5 shipped `v0.10.0` production structural
//!   rewrite gates (`conjugate.rs`, `thin_qr.rs`, `helmert_collapse.rs`, `non_center.rs`,
//!   `kronecker_gp.rs`) (>= 150 cases + negative control)
//! - `check-sampler-gates` (`sampler-gates-diff/v1`): shipped `ESS + ASIS` (`<= 7.5` warmup-only,
//!   `elliptical_asis.rs`) and `OmelyanMn2` (`nuts.rs`) production gates (>= 120 cases + negative controls)

#![forbid(unsafe_code)]

use numenomics_algo::nuts::{
    NutsConfig, WalnutsDeterministicVerdict, check_omelyan_mn2_production_gate,
    walnuts_deterministic_step, walnuts_energy_guard_int,
};
use numenomics_cert::{
    CertCheckBatch, CertCheckCase, CertDistFamily, CertFactor, CertModifier, CertSupportKind,
    ConjugateCollapseInput, ConjugatePair, EXACT_NORM_CERT_V1_SCHEMA, EssAsisGateInput,
    GpKernelKind, HelmertCollapseInput, KroneckerGpInput, PartialCenteringInput, PlanBasinMode,
    PlanFitScheme, PlanNode, PlanNormTag, SAMPLER_GATES_DIFF_V1_SCHEMA, STRUCTURAL_DIFF_V1_SCHEMA,
    SamplerGateDiffBatch, SamplerGateDiffCase, SelectedKernel, StructuralDiffBatch,
    StructuralDiffCase, TargetEssExtensionMode, TargetEssGateInput, TargetEssReceiptTag,
    TargetEssTopology, ThinQrInput, WALNUTS_DIFF_V1_SCHEMA, WalnutsDiffBatch, WalnutsDiffCase,
    WalnutsStepVerdict, check_target_ess_gate, classify_target_ess_receipt_tag,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_kernels::walnuts::{
    fold_inside_step, fold_peaks_step, walnuts_cap_halvings, walnuts_dyadic_steps,
};
use numenomics_lower::{
    ESS_ASIS_SHARPNESS_THRESHOLD, OutputContract, check_ess_asis_sharpness_gate_x1000,
    ess_asis_sharpness_gate_admits, parse_bound_data_value,
};
use numenomics_model::{
    Atom, Bounds, DistFamily, DistModifier, Dtype, ExprId, ExprKind, FactorKind, FactorRole,
    Literal, MapOp, Model, PotentialRole, SourceSpan, Stage, Support, Ty, VarId, VarKind,
};
use numenomics_passes::{
    audit_normalization_provenance, check_conjugate_collapse_production_gate,
    check_helmert_collapse_production_gate, check_kronecker_gp_production_gate,
    check_partial_centering_production_gate, check_thin_qr_production_gate,
};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::Serialize;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

/// Deterministic `SplitMix64` PRNG for seeded fuzz case generation (zero external dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn next_range(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        self.next_u64() % upper
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_usize(&mut self, upper: usize) -> usize {
        self.next_range(upper as u64) as usize
    }
}

const fn map_walnuts_verdict(v: WalnutsDeterministicVerdict) -> WalnutsStepVerdict {
    match v {
        WalnutsDeterministicVerdict::Accepted => WalnutsStepVerdict::Accepted,
        WalnutsDeterministicVerdict::ReversibilityRejected => {
            WalnutsStepVerdict::ReversibilityRejected
        }
        WalnutsDeterministicVerdict::ContinueFiner => WalnutsStepVerdict::ContinueFiner,
    }
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    label: String,
    subcommand: String,
    coverage_tier: String,
    path: String,
    expect_status: String,
    expect_code: Option<String>,
    case_count: usize,
}

#[derive(Debug, Serialize)]
struct Manifest {
    seed: u64,
    pudding_commit: String,
    entries: Vec<ManifestEntry>,
}

fn write_json<T: Serialize>(path: &Path, val: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir `{}`: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(val)
        .map_err(|e| format!("failed to serialize `{}`: {e}", path.display()))?;
    fs::write(path, text).map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}

// ============================================================================
// 1. WALNUTS Differential Corpus (`check-walnuts`)
// ============================================================================

type DetBoundary<'a> = (usize, usize, u64, u64, &'a [Option<u64>]);

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
fn generate_walnuts(
    out_dir: &Path,
    rng: &mut SplitMix64,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), String> {
    let mut cases: Vec<WalnutsDiffCase> = Vec::new();

    // 1a. `walnuts_cap_halvings` across exhaustive boundaries + seeded random `u8`s.
    for m in 0_u8..=30 {
        cases.push(WalnutsDiffCase::CapHalvings {
            max_halvings: m,
            expected: walnuts_cap_halvings(m),
        });
    }
    for &m in &[31_u8, 32, 63, 64, 127, 128, 254, 255] {
        cases.push(WalnutsDiffCase::CapHalvings {
            max_halvings: m,
            expected: walnuts_cap_halvings(m),
        });
    }
    for _ in 0..20 {
        let m = (rng.next_u64() & 0xFF) as u8;
        cases.push(WalnutsDiffCase::CapHalvings {
            max_halvings: m,
            expected: walnuts_cap_halvings(m),
        });
    }

    // 1b. `walnuts_dyadic_steps` exhaustive over the entire valid Rust `u32` shift domain 0..=31.
    for k in 0_u8..32 {
        cases.push(WalnutsDiffCase::DyadicSteps {
            k,
            expected: walnuts_dyadic_steps(k),
        });
    }

    // 1c. `fold_inside_step` + `fold_peaks_step` exhaustive 8 boolean triples x boundaries + fuzz.
    for &peaks in &[0_usize, 1, 3, 42, 100_000] {
        for inside in [false, true] {
            for below_low in [false, true] {
                for above_high in [false, true] {
                    cases.push(WalnutsDiffCase::FoldStep {
                        peaks,
                        inside,
                        below_low,
                        above_high,
                        expected_inside: fold_inside_step(inside, below_low, above_high),
                        expected_peaks: fold_peaks_step(peaks, inside, below_low, above_high),
                    });
                }
            }
        }
    }
    for _ in 0..20 {
        let peaks = rng.next_usize(10_000);
        let inside = rng.next_bool();
        let below_low = rng.next_bool();
        let above_high = rng.next_bool();
        cases.push(WalnutsDiffCase::FoldStep {
            peaks,
            inside,
            below_low,
            above_high,
            expected_inside: fold_inside_step(inside, below_low, above_high),
            expected_peaks: fold_peaks_step(peaks, inside, below_low, above_high),
        });
    }

    // 1d. `keep_walnuts` directly from REAL `NutsConfig::production_config`.
    for enable in [false, true] {
        for always_in_prod in [false, true] {
            for late_warmup_divergences in [0_u64, 1, 5] {
                for n_warmup in [0_usize, 1, 500] {
                    let cfg = NutsConfig {
                        enable_walnuts_microstep: enable,
                        walnuts_always_in_production: always_in_prod,
                        ..NutsConfig::default()
                    };
                    let expected = cfg
                        .production_config(n_warmup, late_warmup_divergences)
                        .enable_walnuts_microstep;
                    cases.push(WalnutsDiffCase::KeepWalnuts {
                        enable,
                        always_in_prod,
                        late_warmup_divergences,
                        n_warmup,
                        expected,
                    });
                }
            }
        }
    }
    for _ in 0..20 {
        let enable = rng.next_bool();
        let always_in_prod = rng.next_bool();
        let late_warmup_divergences = if rng.next_bool() {
            0
        } else {
            rng.next_range(25)
        };
        let n_warmup = if rng.next_bool() {
            0
        } else {
            rng.next_usize(2000)
        };
        let cfg = NutsConfig {
            enable_walnuts_microstep: enable,
            walnuts_always_in_production: always_in_prod,
            ..NutsConfig::default()
        };
        let expected = cfg
            .production_config(n_warmup, late_warmup_divergences)
            .enable_walnuts_microstep;
        cases.push(WalnutsDiffCase::KeepWalnuts {
            enable,
            always_in_prod,
            late_warmup_divergences,
            n_warmup,
            expected,
        });
    }

    // 1e. `energy_guard` boundary/symmetric/negative + seeded random pairs.
    let energy_boundaries: &[(i64, i64, u64)] = &[
        (0, 0, 0),
        (10, 15, 5),
        (15, 10, 5),
        (10, 15, 4),
        (-3, 4, 7),
        (-3, 4, 6),
        (-100, 100, 200),
        (-100, 100, 199),
        (-1_000_000, 1_000_000, 2_000_000),
        (1_000_000, -1_000_000, 1_999_999),
    ];
    for &(h_start, h_end, max_dh) in energy_boundaries {
        cases.push(WalnutsDiffCase::EnergyGuard {
            h_start,
            h_end,
            max_dh,
            expected: walnuts_energy_guard_int(h_start, h_end, max_dh),
        });
    }
    for _ in 0..30 {
        let h_start = (rng.next_range(200_000) as i64) - 100_000;
        let h_end = (rng.next_range(200_000) as i64) - 100_000;
        let diff = h_end.abs_diff(h_start);
        let max_dh = match rng.next_range(4) {
            0 => diff,
            1 => diff.saturating_sub(1),
            2 => diff.saturating_add(1),
            _ => rng.next_range(200_000),
        };
        cases.push(WalnutsDiffCase::EnergyGuard {
            h_start,
            h_end,
            max_dh,
            expected: walnuts_energy_guard_int(h_start, h_end, max_dh),
        });
    }

    // 1f. `deterministic_step` boundary + seeded fuzz cases.
    let det_boundaries: &[DetBoundary<'_>] = &[
        (0, 0, 100, 5, &[]),
        (0, 4, 5, 5, &[]),
        (0, 4, 6, 5, &[]),
        (1, 4, 3, 5, &[None]),
        (1, 4, 3, 5, &[Some(5)]),
        (1, 4, 3, 5, &[Some(6)]),
        (2, 4, 3, 5, &[None, Some(4)]),
        (2, 4, 3, 5, &[None, Some(8)]),
        (4, 4, 99, 5, &[Some(9), Some(7), Some(6), None]),
        (4, 4, 99, 5, &[Some(9), Some(5), Some(6), None]),
    ];
    for &(k, k_max, fwd_err, tol, rev) in det_boundaries {
        let rev_vec = rev.to_vec();
        let expected =
            map_walnuts_verdict(walnuts_deterministic_step(k, k_max, fwd_err, tol, &rev_vec));
        cases.push(WalnutsDiffCase::DeterministicStep {
            k,
            k_max,
            fwd_err,
            tol,
            rev_errors: rev_vec,
            expected,
        });
    }
    for _ in 0..35 {
        let k_max = 1 + rng.next_usize(10);
        let k = rng.next_usize(k_max + 1);
        let tol = 1 + rng.next_range(50);
        let fwd_err = match rng.next_range(4) {
            0 => tol,
            1 => tol + 1,
            2 => tol.saturating_sub(1),
            _ => rng.next_range(100),
        };
        let mut rev_errors = Vec::with_capacity(k);
        for _ in 0..k {
            if rng.next_range(3) == 0 {
                rev_errors.push(None);
            } else {
                rev_errors.push(Some(rng.next_range(tol * 2 + 5)));
            }
        }
        let expected = map_walnuts_verdict(walnuts_deterministic_step(
            k,
            k_max,
            fwd_err,
            tol,
            &rev_errors,
        ));
        cases.push(WalnutsDiffCase::DeterministicStep {
            k,
            k_max,
            fwd_err,
            tol,
            rev_errors,
            expected,
        });
    }

    let case_count = cases.len();
    let good_rel = "walnuts/walnuts_good.json";
    write_json(
        &out_dir.join(good_rel),
        &WalnutsDiffBatch {
            schema: WALNUTS_DIFF_V1_SCHEMA.to_owned(),
            cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!("walnuts: {case_count}-case production Rust->Lean diff batch"),
        subcommand: "check-walnuts".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: good_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count,
    });

    // Negative controls: drifted cap_halvings & out-of-domain shift k=32.
    let bad_drift_rel = "walnuts/walnuts_bad_drift.json";
    write_json(
        &out_dir.join(bad_drift_rel),
        &WalnutsDiffBatch {
            schema: WALNUTS_DIFF_V1_SCHEMA.to_owned(),
            cases: vec![WalnutsDiffCase::CapHalvings {
                max_halvings: 11,
                expected: 11, // deliberate drift: true value is 10
            }],
        },
    )?;
    entries.push(ManifestEntry {
        label: "walnuts negative control: drifted cap_halvings".to_owned(),
        subcommand: "check-walnuts".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_drift_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("WALNUTS_DIFF_MISMATCH".to_owned()),
        case_count: 1,
    });

    let bad_shift_rel = "walnuts/walnuts_bad_shift_overflow.json";
    write_json(
        &out_dir.join(bad_shift_rel),
        &json!({
            "schema": WALNUTS_DIFF_V1_SCHEMA,
            "cases": [{ "op": "dyadic_steps", "k": 32, "expected": 1 }]
        }),
    )?;
    entries.push(ManifestEntry {
        label: "walnuts negative control: shift overflow k=32".to_owned(),
        subcommand: "check-walnuts".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_shift_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("PARSE_ERROR".to_owned()),
        case_count: 1,
    });

    Ok(())
}

// ============================================================================
// 2. Exact-Normalization Admission Corpus (`check-cert`)
//    Builds REAL `numenomics_model::Model`s and calls REAL
//    `numenomics_passes::audit_normalization_provenance`!
// ============================================================================

fn push_const_real(model: &mut Model, v: f64) -> ExprId {
    model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    )
}

fn push_const_bool(model: &mut Model, b: bool) -> ExprId {
    model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Bool(b)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    )
}

fn push_var_ref(model: &mut Model, vid: VarId) -> ExprId {
    model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    )
}

fn map_cert_family(f: CertDistFamily) -> DistFamily {
    match f {
        CertDistFamily::Normal => DistFamily::Normal,
        CertDistFamily::HalfNormal => DistFamily::HalfNormal,
        CertDistFamily::Cauchy => DistFamily::Cauchy,
        CertDistFamily::HalfCauchy => DistFamily::HalfCauchy,
        CertDistFamily::StudentT => DistFamily::StudentT,
        CertDistFamily::HalfStudentT => DistFamily::HalfStudentT,
        CertDistFamily::Exponential => DistFamily::Exponential,
        CertDistFamily::Gamma => DistFamily::Gamma,
        CertDistFamily::LogNormal => DistFamily::LogNormal,
        CertDistFamily::Beta => DistFamily::Beta,
        CertDistFamily::Uniform => DistFamily::Uniform,
    }
}

/// Constructs a real `numenomics_model::Model` matching `(var_supports, factors)` and runs
/// REAL `numenomics_passes::audit_normalization_provenance(&model, false)`.
#[allow(clippy::too_many_lines)]
fn evaluate_real_cert_case(
    name: impl Into<String>,
    var_supports: Vec<CertSupportKind>,
    factors: Vec<CertFactor>,
) -> CertCheckCase {
    let name = name.into();
    let mut model = Model::new(&name, None, SourceSpan::SYNTHETIC);
    let zero = push_const_real(&mut model, 0.0);
    let one = push_const_real(&mut model, 1.0);
    let two = push_const_real(&mut model, 2.0);
    let neg_one = push_const_real(&mut model, -1.0);
    let ten = push_const_real(&mut model, 10.0);
    let flag_false = push_const_bool(&mut model, false);

    let mut var_ids = Vec::with_capacity(var_supports.len());
    for (idx, sup) in var_supports.iter().enumerate() {
        let support = match sup {
            CertSupportKind::Unconstrained => Support::Real,
            CertSupportKind::Positive => Support::Lower(zero),
            CertSupportKind::Unit => Support::Interval(zero, one),
            CertSupportKind::Bounded => Support::Interval(neg_one, ten),
        };
        let vid = model.add_var(
            format!("v{idx}"),
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support,
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        var_ids.push(vid);
    }

    for fac in &factors {
        match fac {
            CertFactor::RawPotential {} => {
                let scope = var_ids.first().copied().into_iter().collect();
                model.add_factor(
                    Vec::new(),
                    FactorKind::Potential {
                        expr: zero,
                        scope,
                        role: PotentialRole::Raw,
                    },
                    SourceSpan::SYNTHETIC,
                );
            }
            CertFactor::PriorDist {
                target,
                family,
                modifier,
                args_in_domain,
                parents,
            } => {
                let Some(&target_vid) = var_ids.get(*target) else {
                    // Target out of range -> add a raw potential so Rust conservatively returns Unknown.
                    model.add_factor(
                        Vec::new(),
                        FactorKind::Potential {
                            expr: zero,
                            scope: Vec::new(),
                            role: PotentialRole::Raw,
                        },
                        SourceSpan::SYNTHETIC,
                    );
                    continue;
                };
                let value = push_var_ref(&mut model, target_vid);

                // Build parent-dependent expressions that are total (for location) or provably
                // strictly positive (`exp(sum(parents))` for positive-only parameters).
                let mut parent_sum: Option<ExprId> = None;
                for &p in parents {
                    if let Some(&p_vid) = var_ids.get(p) {
                        let p_ref = push_var_ref(&mut model, p_vid);
                        parent_sum = Some(match parent_sum {
                            None => p_ref,
                            Some(acc) => model.exprs.push(
                                ExprKind::Map {
                                    op: MapOp::Add,
                                    args: vec![acc, p_ref],
                                },
                                SourceSpan::SYNTHETIC,
                            ),
                        });
                    }
                }
                let loc_expr = parent_sum.unwrap_or(zero);
                let pos_expr = match parent_sum {
                    None => one,
                    Some(sum) => model.exprs.push(
                        ExprKind::Map {
                            op: MapOp::Exp,
                            args: vec![sum],
                        },
                        SourceSpan::SYNTHETIC,
                    ),
                };
                let scale_expr = if *args_in_domain { pos_expr } else { neg_one };
                let param_a = if *args_in_domain { pos_expr } else { neg_one };
                let param_b = if *args_in_domain { two } else { neg_one };

                let dist_family = map_cert_family(*family);
                let args = match family {
                    CertDistFamily::Normal | CertDistFamily::Cauchy | CertDistFamily::LogNormal => {
                        vec![loc_expr, scale_expr]
                    }
                    CertDistFamily::HalfNormal
                    | CertDistFamily::HalfCauchy
                    | CertDistFamily::Exponential => vec![scale_expr],
                    CertDistFamily::StudentT => vec![two, loc_expr, scale_expr],
                    CertDistFamily::HalfStudentT | CertDistFamily::Beta | CertDistFamily::Gamma => {
                        vec![param_a, param_b]
                    }
                    CertDistFamily::Uniform => vec![zero, scale_expr],
                };

                let dist_modifier = match modifier {
                    CertModifier::None => None,
                    CertModifier::Trunc => Some(DistModifier::Trunc(Bounds {
                        lo: Some(zero),
                        hi: Some(ten),
                    })),
                    CertModifier::Cens => Some(DistModifier::Cens(Bounds {
                        lo: Some(zero),
                        hi: Some(ten),
                    })),
                    CertModifier::Weight => Some(DistModifier::Weight(one)),
                    CertModifier::Mi => Some(DistModifier::Mi {
                        is_missing: flag_false,
                    }),
                };

                model.add_factor_with_modifier(
                    Vec::new(),
                    FactorKind::Dist {
                        family: dist_family,
                        value,
                        args,
                        role: FactorRole::Latent,
                    },
                    dist_modifier,
                    SourceSpan::SYNTHETIC,
                );
            }
        }
    }

    let prov = audit_normalization_provenance(&model, false);
    let expected_admitted = prov == NormalizationProvenance::Exact;
    CertCheckCase {
        name,
        var_supports,
        factors,
        expected_admitted,
    }
}

#[allow(clippy::too_many_lines)]
fn generate_cert(
    out_dir: &Path,
    rng: &mut SplitMix64,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), String> {
    let mut cases: Vec<CertCheckCase> = Vec::new();

    // 2a. Exhaustive 11-family x 4-support matrix directly audited by `audit_normalization_provenance`
    //     (including `Uniform`, which conservatively returns `false` on `Bounded`/`Unit` matching
    //     `pudding@8c71b251` `DiffRef.certFamilyMatchesSupport` and `provenance.rs`).
    let families = [
        CertDistFamily::Normal,
        CertDistFamily::HalfNormal,
        CertDistFamily::Cauchy,
        CertDistFamily::HalfCauchy,
        CertDistFamily::StudentT,
        CertDistFamily::HalfStudentT,
        CertDistFamily::Exponential,
        CertDistFamily::Gamma,
        CertDistFamily::LogNormal,
        CertDistFamily::Beta,
        CertDistFamily::Uniform,
    ];
    let supports = [
        CertSupportKind::Unconstrained,
        CertSupportKind::Positive,
        CertSupportKind::Unit,
        CertSupportKind::Bounded,
    ];
    for &fam in &families {
        for &sup in &supports {
            cases.push(evaluate_real_cert_case(
                format!("matrix_{fam:?}_on_{sup:?}"),
                vec![sup],
                vec![CertFactor::PriorDist {
                    target: 0,
                    family: fam,
                    modifier: CertModifier::None,
                    args_in_domain: true,
                    parents: Vec::new(),
                }],
            ));
        }
    }

    // 2b. Exhaustive modifiers (`None`, `Trunc`, `Cens`, `Weight`, `Mi`) on both Unconstrained & Positive.
    let modifiers = [
        CertModifier::None,
        CertModifier::Trunc,
        CertModifier::Cens,
        CertModifier::Weight,
        CertModifier::Mi,
    ];
    for &m in &modifiers {
        cases.push(evaluate_real_cert_case(
            format!("modifier_normal_{m:?}"),
            vec![CertSupportKind::Unconstrained],
            vec![CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: m,
                args_in_domain: true,
                parents: Vec::new(),
            }],
        ));
        cases.push(evaluate_real_cert_case(
            format!("modifier_halfnormal_{m:?}"),
            vec![CertSupportKind::Positive],
            vec![CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::HalfNormal,
                modifier: m,
                args_in_domain: true,
                parents: Vec::new(),
            }],
        ));
    }

    // 2c. Raw potentials, args out of domain, missing/duplicate priors, and cyclic vs acyclic DAGs.
    cases.push(evaluate_real_cert_case(
        "raw_potential_with_prior",
        vec![CertSupportKind::Unconstrained],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: Vec::new(),
            },
            CertFactor::RawPotential {},
        ],
    ));
    cases.push(evaluate_real_cert_case(
        "raw_potential_only",
        vec![CertSupportKind::Unconstrained],
        vec![CertFactor::RawPotential {}],
    ));
    for &fam in &[
        CertDistFamily::Normal,
        CertDistFamily::HalfNormal,
        CertDistFamily::Gamma,
        CertDistFamily::Beta,
        CertDistFamily::StudentT,
        CertDistFamily::LogNormal,
    ] {
        let sup = match fam {
            CertDistFamily::Normal | CertDistFamily::StudentT => CertSupportKind::Unconstrained,
            CertDistFamily::Beta => CertSupportKind::Unit,
            _ => CertSupportKind::Positive,
        };
        cases.push(evaluate_real_cert_case(
            format!("args_out_of_domain_{fam:?}"),
            vec![sup],
            vec![CertFactor::PriorDist {
                target: 0,
                family: fam,
                modifier: CertModifier::None,
                args_in_domain: false,
                parents: Vec::new(),
            }],
        ));
    }
    cases.push(evaluate_real_cert_case(
        "missing_prior_2vars",
        vec![CertSupportKind::Unconstrained, CertSupportKind::Positive],
        vec![CertFactor::PriorDist {
            target: 0,
            family: CertDistFamily::Normal,
            modifier: CertModifier::None,
            args_in_domain: true,
            parents: Vec::new(),
        }],
    ));
    cases.push(evaluate_real_cert_case(
        "duplicate_prior_1var",
        vec![CertSupportKind::Unconstrained],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: Vec::new(),
            },
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: Vec::new(),
            },
        ],
    ));

    // Valid hierarchical topological DAGs.
    cases.push(evaluate_real_cert_case(
        "dag_hierarchical_3level",
        vec![
            CertSupportKind::Positive,
            CertSupportKind::Unconstrained,
            CertSupportKind::Unconstrained,
        ],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::HalfNormal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: Vec::new(),
            },
            CertFactor::PriorDist {
                target: 1,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0],
            },
            CertFactor::PriorDist {
                target: 2,
                family: CertDistFamily::StudentT,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0, 1],
            },
        ],
    ));
    cases.push(evaluate_real_cert_case(
        "dag_4var_mixed_supports",
        vec![
            CertSupportKind::Positive,
            CertSupportKind::Unit,
            CertSupportKind::Positive,
            CertSupportKind::Unconstrained,
        ],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Gamma,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: Vec::new(),
            },
            CertFactor::PriorDist {
                target: 1,
                family: CertDistFamily::Beta,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0],
            },
            CertFactor::PriorDist {
                target: 2,
                family: CertDistFamily::LogNormal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0, 1],
            },
            CertFactor::PriorDist {
                target: 3,
                family: CertDistFamily::Cauchy,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![1, 2],
            },
        ],
    ));

    // Cyclic DAG rejections (self-loop, 2-cycle, 3-cycle).
    cases.push(evaluate_real_cert_case(
        "cycle_self_loop",
        vec![CertSupportKind::Unconstrained],
        vec![CertFactor::PriorDist {
            target: 0,
            family: CertDistFamily::Normal,
            modifier: CertModifier::None,
            args_in_domain: true,
            parents: vec![0],
        }],
    ));
    cases.push(evaluate_real_cert_case(
        "cycle_2node",
        vec![
            CertSupportKind::Unconstrained,
            CertSupportKind::Unconstrained,
        ],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![1],
            },
            CertFactor::PriorDist {
                target: 1,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0],
            },
        ],
    ));
    cases.push(evaluate_real_cert_case(
        "cycle_3node",
        vec![
            CertSupportKind::Unconstrained,
            CertSupportKind::Unconstrained,
            CertSupportKind::Unconstrained,
        ],
        vec![
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![2],
            },
            CertFactor::PriorDist {
                target: 1,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![0],
            },
            CertFactor::PriorDist {
                target: 2,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![1],
            },
        ],
    ));

    // 2d. Seeded randomized multi-variable models (valid topological DAGs + random faults).
    let valid_pairs: &[(CertDistFamily, CertSupportKind)] = &[
        (CertDistFamily::Normal, CertSupportKind::Unconstrained),
        (CertDistFamily::Cauchy, CertSupportKind::Unconstrained),
        (CertDistFamily::StudentT, CertSupportKind::Unconstrained),
        (CertDistFamily::HalfNormal, CertSupportKind::Positive),
        (CertDistFamily::HalfCauchy, CertSupportKind::Positive),
        (CertDistFamily::HalfStudentT, CertSupportKind::Positive),
        (CertDistFamily::Exponential, CertSupportKind::Positive),
        (CertDistFamily::Gamma, CertSupportKind::Positive),
        (CertDistFamily::LogNormal, CertSupportKind::Positive),
        (CertDistFamily::Beta, CertSupportKind::Unit),
    ];
    for idx in 0..40 {
        let n_vars = 1 + rng.next_usize(4);
        let mut var_sups = Vec::with_capacity(n_vars);
        let mut facs = Vec::with_capacity(n_vars + 1);
        let inject_fault = idx % 2 == 1;
        for v in 0..n_vars {
            let (fam, mut sup) = valid_pairs[rng.next_usize(valid_pairs.len())];
            if inject_fault && v == 0 && rng.next_range(5) == 0 {
                // Inject a support mismatch.
                sup = if sup == CertSupportKind::Positive {
                    CertSupportKind::Unconstrained
                } else {
                    CertSupportKind::Positive
                };
            }
            var_sups.push(sup);
            let mut parents = Vec::new();
            for p in 0..v {
                if rng.next_bool() {
                    parents.push(p);
                }
            }
            let modifier = if inject_fault && v == n_vars - 1 && rng.next_range(4) == 0 {
                modifiers[1 + rng.next_usize(modifiers.len() - 1)]
            } else {
                CertModifier::None
            };
            let args_in_domain = !(inject_fault && v == 0 && rng.next_range(4) == 1);
            facs.push(CertFactor::PriorDist {
                target: v,
                family: fam,
                modifier,
                args_in_domain,
                parents,
            });
        }
        if inject_fault && rng.next_range(4) == 2 {
            facs.push(CertFactor::RawPotential {});
        }
        cases.push(evaluate_real_cert_case(
            format!("fuzz_cert_{idx}"),
            var_sups,
            facs,
        ));
    }

    let case_count = cases.len();
    let good_rel = "cert/cert_good.json";
    write_json(
        &out_dir.join(good_rel),
        &CertCheckBatch {
            schema: EXACT_NORM_CERT_V1_SCHEMA.to_owned(),
            cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!("cert: {case_count}-case real audit_normalization_provenance batch"),
        subcommand: "check-cert".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: good_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count,
    });

    // Negative control: Normal on Positive falsely claiming admitted=true.
    let bad_rel = "cert/cert_bad_drift.json";
    write_json(
        &out_dir.join(bad_rel),
        &CertCheckBatch {
            schema: EXACT_NORM_CERT_V1_SCHEMA.to_owned(),
            cases: vec![CertCheckCase {
                name: "drift_normal_on_positive_claimed_true".to_owned(),
                var_supports: vec![CertSupportKind::Positive],
                factors: vec![CertFactor::PriorDist {
                    target: 0,
                    family: CertDistFamily::Normal,
                    modifier: CertModifier::None,
                    args_in_domain: true,
                    parents: Vec::new(),
                }],
                expected_admitted: true,
            }],
        },
    )?;
    entries.push(ManifestEntry {
        label: "cert negative control: Normal on Positive drift".to_owned(),
        subcommand: "check-cert".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("CERT_ADMISSION_MISMATCH".to_owned()),
        case_count: 1,
    });

    Ok(())
}

// ============================================================================
// 3. Structural Rewrite Admission Corpus (`check-structural`)
// ============================================================================

#[allow(clippy::too_many_lines)]
fn generate_structural(
    out_dir: &Path,
    rng: &mut SplitMix64,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), String> {
    let mut cases: Vec<StructuralDiffCase> = Vec::new();

    // 3a. Conjugate collapse: all 3 pairs, valid + every rejection predicate + fuzz.
    let pairs = [
        ConjugatePair::BetaBinomial,
        ConjugatePair::GammaPoisson,
        ConjugatePair::DirichletMultinomial,
    ];
    for &pair in &pairs {
        let valid_latent = match pair {
            ConjugatePair::DirichletMultinomial => 12,
            _ => 4,
        };
        let base = ConjugateCollapseInput {
            pair,
            group_count: 4,
            latent_dim: valid_latent,
            has_factor_modifiers: false,
            isolated_fiber: true,
            hyperparams_positive: true,
            obs_in_domain: true,
            support_bounds_ref_latent: false,
        };
        let variants: Vec<(&str, ConjugateCollapseInput)> = vec![
            ("admitted", base),
            (
                "zero_groups",
                ConjugateCollapseInput {
                    group_count: 0,
                    latent_dim: 0,
                    ..base
                },
            ),
            (
                "bad_dim",
                ConjugateCollapseInput {
                    latent_dim: 3,
                    ..base
                },
            ),
            (
                "modifier",
                ConjugateCollapseInput {
                    has_factor_modifiers: true,
                    ..base
                },
            ),
            (
                "nonisolated",
                ConjugateCollapseInput {
                    isolated_fiber: false,
                    ..base
                },
            ),
            (
                "nonpos_hyper",
                ConjugateCollapseInput {
                    hyperparams_positive: false,
                    ..base
                },
            ),
            (
                "obs_ood",
                ConjugateCollapseInput {
                    obs_in_domain: false,
                    ..base
                },
            ),
            (
                "support_ref",
                ConjugateCollapseInput {
                    support_bounds_ref_latent: true,
                    ..base
                },
            ),
        ];
        for (suffix, input) in variants {
            let v = check_conjugate_collapse_production_gate(&input);
            cases.push(StructuralDiffCase::ConjugateCollapse {
                name: format!("conj_{pair:?}_{suffix}"),
                pair: input.pair,
                group_count: input.group_count,
                latent_dim: input.latent_dim,
                has_factor_modifiers: input.has_factor_modifiers,
                isolated_fiber: input.isolated_fiber,
                hyperparams_positive: input.hyperparams_positive,
                obs_in_domain: input.obs_in_domain,
                support_bounds_ref_latent: input.support_bounds_ref_latent,
                expected_admitted: v.admitted,
                expected_collapsed_dim: v.collapsed_dim,
                expected_redraw: v.redraw,
            });
        }
    }
    for idx in 0..16 {
        let pair = pairs[rng.next_usize(pairs.len())];
        let group_count = rng.next_usize(8);
        let mult = 1 + rng.next_usize(4);
        let latent_dim = if rng.next_bool() {
            group_count * mult
        } else {
            group_count * mult + 1
        };
        let input = ConjugateCollapseInput {
            pair,
            group_count,
            latent_dim,
            has_factor_modifiers: rng.next_range(5) == 0,
            isolated_fiber: rng.next_range(5) != 0,
            hyperparams_positive: rng.next_range(5) != 0,
            obs_in_domain: rng.next_range(5) != 0,
            support_bounds_ref_latent: rng.next_range(5) == 0,
        };
        let v = check_conjugate_collapse_production_gate(&input);
        cases.push(StructuralDiffCase::ConjugateCollapse {
            name: format!("conj_fuzz_{idx}"),
            pair: input.pair,
            group_count: input.group_count,
            latent_dim: input.latent_dim,
            has_factor_modifiers: input.has_factor_modifiers,
            isolated_fiber: input.isolated_fiber,
            hyperparams_positive: input.hyperparams_positive,
            obs_in_domain: input.obs_in_domain,
            support_bounds_ref_latent: input.support_bounds_ref_latent,
            expected_admitted: v.admitted,
            expected_collapsed_dim: v.collapsed_dim,
            expected_redraw: v.redraw,
        });
    }

    // 3b. Thin-QR orthogonalization boundaries + fuzz.
    for &(n_obs, n_pred, scaled) in &[
        (1, 1, false),
        (1, 1, true),
        (2, 1, true),
        (2, 2, true),
        (3, 4, false),
        (5, 0, false),
        (0, 0, false),
        (20, 5, true),
    ] {
        for &(data_only, r_nonsing, lin_only) in &[
            (true, true, true),
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            let input = ThinQrInput {
                n_obs,
                n_pred,
                data_only_design: data_only,
                r_nonsingular: r_nonsing,
                linear_predictor_only: lin_only,
                scaled_stan_qr: scaled,
            };
            cases.push(StructuralDiffCase::ThinQr {
                name: format!(
                    "thin_qr_{n_obs}x{n_pred}_s{scaled}_{data_only}_{r_nonsing}_{lin_only}"
                ),
                n_obs,
                n_pred,
                data_only_design: data_only,
                r_nonsingular: r_nonsing,
                linear_predictor_only: lin_only,
                scaled_stan_qr: scaled,
                expected_admitted: check_thin_qr_production_gate(&input),
            });
        }
    }

    // 3c. Helmert intercept-mean collapse boundaries + fuzz.
    for &n_groups in &[0_usize, 1, 2, 3, 8, 64] {
        let base = HelmertCollapseInput {
            n_groups,
            gaussian_intercept_prior: true,
            gaussian_group_prior: true,
            additive_with_intercept: true,
            isolated_from_other_factors: true,
            support_bounds_ref_group: false,
        };
        let variants = [
            ("ok", base),
            (
                "no_int",
                HelmertCollapseInput {
                    gaussian_intercept_prior: false,
                    ..base
                },
            ),
            (
                "no_grp",
                HelmertCollapseInput {
                    gaussian_group_prior: false,
                    ..base
                },
            ),
            (
                "nonadd",
                HelmertCollapseInput {
                    additive_with_intercept: false,
                    ..base
                },
            ),
            (
                "noniso",
                HelmertCollapseInput {
                    isolated_from_other_factors: false,
                    ..base
                },
            ),
            (
                "supref",
                HelmertCollapseInput {
                    support_bounds_ref_group: true,
                    ..base
                },
            ),
        ];
        for (tag, input) in variants {
            let v = check_helmert_collapse_production_gate(&input);
            cases.push(StructuralDiffCase::HelmertCollapse {
                name: format!("helmert_g{n_groups}_{tag}"),
                n_groups: input.n_groups,
                gaussian_intercept_prior: input.gaussian_intercept_prior,
                gaussian_group_prior: input.gaussian_group_prior,
                additive_with_intercept: input.additive_with_intercept,
                isolated_from_other_factors: input.isolated_from_other_factors,
                support_bounds_ref_group: input.support_bounds_ref_group,
                expected_admitted: v.admitted,
                expected_reduced_dim: v.reduced_dim,
            });
        }
    }

    // 3d. Partial centering boundaries (`0/d`, `d/d`, `(d+1)/d`, `0/0`) + fuzz.
    for &(alpha_num, alpha_den) in &[
        (0_u64, 1_u64),
        (1, 1),
        (1, 2),
        (2, 1),
        (0, 0),
        (1, 0),
        (1000, 1000),
        (1001, 1000),
    ] {
        for &(gauss, pos, sup_ref) in &[
            (true, true, false),
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            let input = PartialCenteringInput {
                alpha_num,
                alpha_den,
                gaussian_parent: gauss,
                scale_positive: pos,
                support_bounds_ref_var: sup_ref,
            };
            cases.push(StructuralDiffCase::PartialCentering {
                name: format!("pc_{alpha_num}_{alpha_den}_{gauss}_{pos}_{sup_ref}"),
                alpha_num,
                alpha_den,
                gaussian_parent: gauss,
                scale_positive: pos,
                support_bounds_ref_var: sup_ref,
                expected_admitted: check_partial_centering_production_gate(&input),
            });
        }
    }

    // 3e. Kronecker 2D GP: all 5 kernel kinds x period/grid/positivity boundaries + fuzz.
    let kernels = [
        GpKernelKind::Rbf,
        GpKernelKind::Periodic,
        GpKernelKind::Matern12,
        GpKernelKind::Matern32,
        GpKernelKind::Matern52,
    ];
    for &k1 in &kernels {
        for &k2 in &kernels {
            let input = KroneckerGpInput {
                n1: 4,
                n2: 5,
                total_obs: 20,
                kernel1: k1,
                kernel2: k2,
                hyperparams_positive: true,
                noise_positive: true,
                period_positive1: false,
                period_positive2: true,
            };
            cases.push(StructuralDiffCase::KroneckerGp {
                name: format!("kron_{k1:?}_{k2:?}_p1false"),
                n1: input.n1,
                n2: input.n2,
                total_obs: input.total_obs,
                kernel1: k1,
                kernel2: k2,
                hyperparams_positive: input.hyperparams_positive,
                noise_positive: input.noise_positive,
                period_positive1: input.period_positive1,
                period_positive2: input.period_positive2,
                expected_admitted: check_kronecker_gp_production_gate(&input),
            });
        }
    }
    for idx in 0..16 {
        let n1 = rng.next_usize(8);
        let n2 = rng.next_usize(8);
        let total_obs = if rng.next_bool() {
            n1 * n2
        } else {
            n1 * n2 + 1
        };
        let k1 = kernels[rng.next_usize(kernels.len())];
        let k2 = kernels[rng.next_usize(kernels.len())];
        let input = KroneckerGpInput {
            n1,
            n2,
            total_obs,
            kernel1: k1,
            kernel2: k2,
            hyperparams_positive: rng.next_range(4) != 0,
            noise_positive: rng.next_range(4) != 0,
            period_positive1: rng.next_bool(),
            period_positive2: rng.next_bool(),
        };
        cases.push(StructuralDiffCase::KroneckerGp {
            name: format!("kron_fuzz_{idx}"),
            n1: input.n1,
            n2: input.n2,
            total_obs: input.total_obs,
            kernel1: k1,
            kernel2: k2,
            hyperparams_positive: input.hyperparams_positive,
            noise_positive: input.noise_positive,
            period_positive1: input.period_positive1,
            period_positive2: input.period_positive2,
            expected_admitted: check_kronecker_gp_production_gate(&input),
        });
    }

    let case_count = cases.len();
    let good_rel = "structural/structural_production.json";
    write_json(
        &out_dir.join(good_rel),
        &StructuralDiffBatch {
            schema: STRUCTURAL_DIFF_V1_SCHEMA.to_owned(),
            cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!(
            "structural [production_backed]: {case_count}-case v0.10.0 production gate batch"
        ),
        subcommand: "check-structural".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: good_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count,
    });

    // Negative control: drifted Helmert reduced_dim.
    let bad_rel = "structural/structural_bad_drift.json";
    write_json(
        &out_dir.join(bad_rel),
        &StructuralDiffBatch {
            schema: STRUCTURAL_DIFF_V1_SCHEMA.to_owned(),
            cases: vec![StructuralDiffCase::HelmertCollapse {
                name: "drift_helmert_dim".to_owned(),
                n_groups: 8,
                gaussian_intercept_prior: true,
                gaussian_group_prior: true,
                additive_with_intercept: true,
                isolated_from_other_factors: true,
                support_bounds_ref_group: false,
                expected_admitted: true,
                expected_reduced_dim: 8, // deliberate drift: true value is 7
            }],
        },
    )?;
    entries.push(ManifestEntry {
        label: "structural [production_backed] negative control: drifted helmert reduced_dim"
            .to_owned(),
        subcommand: "check-structural".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("STRUCTURAL_DIFF_MISMATCH".to_owned()),
        case_count: 1,
    });

    Ok(())
}

// ============================================================================
// 4. Sampler Gate Corpus (`check-sampler-gates`)
//    - `OmelyanMn2Gate`: production-backed (`numenomics_algo::nuts::check_omelyan_mn2_production_gate`)
//    - `EssAsisGate`: production-backed (`numenomics_cascade::cascade::engine::elliptical_asis`)
// ============================================================================

#[allow(clippy::cast_precision_loss)]
fn evaluate_ess_asis_production_gate(input: &EssAsisGateInput) -> SelectedKernel {
    let admits_x1000 = check_ess_asis_sharpness_gate_x1000(
        input.decided_in_warmup,
        input.eligible_gaussian_prior,
        input.mean_f_lik_evals_x1000,
        input.asis_enabled,
    );
    let admits_f64 = ess_asis_sharpness_gate_admits(
        input.decided_in_warmup,
        input.eligible_gaussian_prior,
        (input.mean_f_lik_evals_x1000 as f64) / 1000.0,
        ESS_ASIS_SHARPNESS_THRESHOLD,
        input.asis_enabled,
    );
    assert_eq!(
        admits_x1000, admits_f64,
        "ESS+ASIS integer x1000 gate must agree identically with f64 production gate for {input:?}"
    );
    if admits_x1000 {
        SelectedKernel::EssAsis
    } else {
        SelectedKernel::AdaptiveWalnuts
    }
}

#[allow(clippy::too_many_lines)]
fn generate_sampler_gates(
    out_dir: &Path,
    rng: &mut SplitMix64,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), String> {
    // 4a. Production-backed OmelyanMn2 gate (`check_omelyan_mn2_production_gate` in `nuts.rs`):
    //     exhaustive 2^5 boolean truth table + num_steps boundaries.
    let mut omelyan_cases: Vec<SamplerGateDiffCase> = Vec::new();
    for mask in 0_u8..32 {
        let frozen_in_production = (mask & 1) != 0;
        let symmetric_dh_guard = (mask & 2) != 0;
        let max_dh_positive = (mask & 4) != 0;
        let stage_weights_sum_unity = (mask & 8) != 0;
        let smooth_target = (mask & 16) != 0;
        omelyan_cases.push(SamplerGateDiffCase::OmelyanMn2Gate {
            name: format!("omelyan_mask_{mask:02}"),
            frozen_in_production,
            symmetric_dh_guard,
            max_dh_positive,
            num_steps: 4,
            stage_weights_sum_unity,
            smooth_target,
            expected_admitted: check_omelyan_mn2_production_gate(
                frozen_in_production,
                symmetric_dh_guard,
                max_dh_positive,
                4,
                stage_weights_sum_unity,
                smooth_target,
            ),
        });
    }
    for &num_steps in &[0_usize, 1, 2, 1024] {
        omelyan_cases.push(SamplerGateDiffCase::OmelyanMn2Gate {
            name: format!("omelyan_steps_{num_steps}"),
            frozen_in_production: true,
            symmetric_dh_guard: true,
            max_dh_positive: true,
            num_steps,
            stage_weights_sum_unity: true,
            smooth_target: true,
            expected_admitted: check_omelyan_mn2_production_gate(
                true, true, true, num_steps, true, true,
            ),
        });
    }

    let omelyan_count = omelyan_cases.len();
    let omelyan_rel = "sampler_gates/omelyan_mn2_production.json";
    write_json(
        &out_dir.join(omelyan_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: omelyan_cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!(
            "sampler-gates [production_backed]: {omelyan_count}-case OmelyanMn2 production gate batch"
        ),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: omelyan_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count: omelyan_count,
    });

    // 4b. Production-backed ESS + ASIS sharpness boundary matrix (`<= 7500` == `7.5`).
    let mut ess_cases: Vec<SamplerGateDiffCase> = Vec::new();
    for &evals in &[0_u64, 1, 1000, 7499, 7500, 7501, 7502, 10_000, 100_000] {
        for decided_in_warmup in [false, true] {
            for eligible_gaussian_prior in [false, true] {
                for asis_enabled in [false, true] {
                    let input = EssAsisGateInput {
                        decided_in_warmup,
                        eligible_gaussian_prior,
                        mean_f_lik_evals_x1000: evals,
                        asis_enabled,
                    };
                    let expected_kernel = evaluate_ess_asis_production_gate(&input);
                    if !decided_in_warmup {
                        assert_eq!(expected_kernel, SelectedKernel::AdaptiveWalnuts);
                    }
                    ess_cases.push(SamplerGateDiffCase::EssAsisGate {
                        name: format!(
                            "ess_asis_e{evals}_w{decided_in_warmup}_g{eligible_gaussian_prior}_a{asis_enabled}"
                        ),
                        decided_in_warmup,
                        eligible_gaussian_prior,
                        mean_f_lik_evals_x1000: evals,
                        asis_enabled,
                        expected_kernel,
                    });
                }
            }
        }
    }
    for idx in 0..16 {
        let input = EssAsisGateInput {
            decided_in_warmup: rng.next_bool(),
            eligible_gaussian_prior: rng.next_bool(),
            mean_f_lik_evals_x1000: rng.next_range(15_000),
            asis_enabled: rng.next_bool(),
        };
        ess_cases.push(SamplerGateDiffCase::EssAsisGate {
            name: format!("ess_asis_fuzz_{idx}"),
            decided_in_warmup: input.decided_in_warmup,
            eligible_gaussian_prior: input.eligible_gaussian_prior,
            mean_f_lik_evals_x1000: input.mean_f_lik_evals_x1000,
            asis_enabled: input.asis_enabled,
            expected_kernel: evaluate_ess_asis_production_gate(&input),
        });
    }

    let ess_count = ess_cases.len();
    let ess_rel = "sampler_gates/ess_asis_production.json";
    write_json(
        &out_dir.join(ess_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: ess_cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!(
            "sampler-gates [production_backed]: {ess_count}-case ESS+ASIS production gate batch"
        ),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: ess_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count: ess_count,
    });

    // Negative controls: production OmelyanMn2 drift + spec ESS+ASIS threshold/warmup drifts.
    let bad_omelyan_rel = "sampler_gates/omelyan_mn2_bad_drift.json";
    write_json(
        &out_dir.join(bad_omelyan_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: vec![SamplerGateDiffCase::OmelyanMn2Gate {
                name: "drift_omelyan_unfrozen_claimed_true".to_owned(),
                frozen_in_production: false,
                symmetric_dh_guard: true,
                max_dh_positive: true,
                num_steps: 4,
                stage_weights_sum_unity: true,
                smooth_target: true,
                expected_admitted: true,
            }],
        },
    )?;
    entries.push(ManifestEntry {
        label: "sampler-gates [production_backed] negative control: unfrozen OmelyanMn2 drift"
            .to_owned(),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_omelyan_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("SAMPLER_GATE_DIFF_MISMATCH".to_owned()),
        case_count: 1,
    });

    let bad_rel = "sampler_gates/sampler_gates_bad_drift.json";
    write_json(
        &out_dir.join(bad_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: vec![
                SamplerGateDiffCase::EssAsisGate {
                    name: "drift_production_switch_forbidden".to_owned(),
                    decided_in_warmup: false,
                    eligible_gaussian_prior: true,
                    mean_f_lik_evals_x1000: 2000,
                    asis_enabled: true,
                    expected_kernel: SelectedKernel::EssAsis,
                },
                SamplerGateDiffCase::EssAsisGate {
                    name: "drift_above_7500_threshold".to_owned(),
                    decided_in_warmup: true,
                    eligible_gaussian_prior: true,
                    mean_f_lik_evals_x1000: 7501,
                    asis_enabled: true,
                    expected_kernel: SelectedKernel::EssAsis,
                },
            ],
        },
    )?;
    entries.push(ManifestEntry {
        label: "sampler-gates [production_backed] negative control: production fail-closed & 7.5 threshold drift"
            .to_owned(),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("SAMPLER_GATE_DIFF_MISMATCH".to_owned()),
        case_count: 2,
    });

    // v0.11.0 `target_ess` + `W = 4` lockstep production gate (`check_target_ess_gate`).
    let base_w4 = TargetEssGateInput {
        topology: TargetEssTopology::LockstepW4Mams,
        extension_mode: TargetEssExtensionMode::DiscardAndDouble,
        target_ess: 400,
        topology_frozen_in_warmup: true,
        metric_frozen_in_warmup: true,
        no_mid_chunk_peeking: true,
        n_min: 50,
        n_max: 2000,
        max_extensions: 4,
        safety_x1000: 1250,
        n_superchains: 2,
        lanes_per_superchain: 4,
        rhat_threshold_x1000: 1010,
    };
    let boundary_target_ess: Vec<(&str, TargetEssGateInput)> = vec![
        ("w4_default_discard_and_double", base_w4),
        (
            "w4_independent_pilot",
            TargetEssGateInput {
                extension_mode: TargetEssExtensionMode::IndependentPilot,
                ..base_w4
            },
        ),
        (
            "w4_bounded_geometric_max_ext_6",
            TargetEssGateInput {
                extension_mode: TargetEssExtensionMode::BoundedGeometric,
                max_extensions: 6,
                ..base_w4
            },
        ),
        (
            "single_chain_exact_min_boundaries",
            TargetEssGateInput {
                topology: TargetEssTopology::SingleChainPerCore,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                target_ess: 100,
                n_min: 50,
                n_max: 50,
                max_extensions: 0,
                safety_x1000: 1000,
                n_superchains: 1,
                lanes_per_superchain: 1,
                rhat_threshold_x1000: 1001,
                ..base_w4
            },
        ),
        (
            "gpu_many_chain_upper_rhat_boundary",
            TargetEssGateInput {
                topology: TargetEssTopology::GpuManyChain,
                extension_mode: TargetEssExtensionMode::BoundedGeometric,
                n_superchains: 1,
                lanes_per_superchain: 64,
                max_extensions: 6,
                rhat_threshold_x1000: 1050,
                ..base_w4
            },
        ),
        (
            "reject_target_ess_99",
            TargetEssGateInput {
                target_ess: 99,
                ..base_w4
            },
        ),
        (
            "reject_unfrozen_topology",
            TargetEssGateInput {
                topology_frozen_in_warmup: false,
                ..base_w4
            },
        ),
        (
            "reject_unfrozen_metric",
            TargetEssGateInput {
                metric_frozen_in_warmup: false,
                ..base_w4
            },
        ),
        (
            "reject_mid_chunk_peeking",
            TargetEssGateInput {
                no_mid_chunk_peeking: false,
                ..base_w4
            },
        ),
        (
            "reject_n_min_49",
            TargetEssGateInput {
                n_min: 49,
                ..base_w4
            },
        ),
        (
            "reject_n_min_gt_n_max",
            TargetEssGateInput {
                n_min: 100,
                n_max: 99,
                ..base_w4
            },
        ),
        (
            "reject_max_extensions_7",
            TargetEssGateInput {
                max_extensions: 7,
                ..base_w4
            },
        ),
        (
            "reject_safety_999",
            TargetEssGateInput {
                safety_x1000: 999,
                ..base_w4
            },
        ),
        (
            "reject_w4_single_superchain",
            TargetEssGateInput {
                n_superchains: 1,
                ..base_w4
            },
        ),
        (
            "reject_w4_wrong_lanes_2",
            TargetEssGateInput {
                lanes_per_superchain: 2,
                ..base_w4
            },
        ),
        (
            "reject_single_chain_wrong_lanes_2",
            TargetEssGateInput {
                topology: TargetEssTopology::SingleChainPerCore,
                n_superchains: 4,
                lanes_per_superchain: 2,
                ..base_w4
            },
        ),
        (
            "reject_single_chain_zero_superchains",
            TargetEssGateInput {
                topology: TargetEssTopology::SingleChainPerCore,
                n_superchains: 0,
                lanes_per_superchain: 1,
                ..base_w4
            },
        ),
        (
            "reject_gpu_zero_lanes",
            TargetEssGateInput {
                topology: TargetEssTopology::GpuManyChain,
                n_superchains: 2,
                lanes_per_superchain: 0,
                ..base_w4
            },
        ),
        (
            "reject_rhat_1000",
            TargetEssGateInput {
                rhat_threshold_x1000: 1000,
                ..base_w4
            },
        ),
        (
            "reject_rhat_1051",
            TargetEssGateInput {
                rhat_threshold_x1000: 1051,
                ..base_w4
            },
        ),
    ];
    let mut target_ess_cases: Vec<SamplerGateDiffCase> = boundary_target_ess
        .into_iter()
        .map(|(name, input)| input.to_diff_case(name))
        .collect();
    let topologies = [
        TargetEssTopology::SingleChainPerCore,
        TargetEssTopology::LockstepW4Mams,
        TargetEssTopology::GpuManyChain,
    ];
    let modes = [
        TargetEssExtensionMode::DiscardAndDouble,
        TargetEssExtensionMode::IndependentPilot,
        TargetEssExtensionMode::BoundedGeometric,
    ];
    for idx in 0..32_usize {
        let topology = topologies[rng.next_usize(topologies.len())];
        let extension_mode = modes[rng.next_usize(modes.len())];
        let n_min = 45 + (rng.next_u64() % 30);
        let n_max = n_min.saturating_sub(5) + (rng.next_u64() % 400);
        let lanes_per_superchain = match topology {
            TargetEssTopology::LockstepW4Mams => [2, 4, 4, 4, 8][rng.next_usize(5)],
            TargetEssTopology::SingleChainPerCore => [1, 1, 1, 2][rng.next_usize(4)],
            TargetEssTopology::GpuManyChain => [0, 1, 4, 16, 64][rng.next_usize(5)],
        };
        let input = TargetEssGateInput {
            topology,
            extension_mode,
            target_ess: 80 + (rng.next_u64() % 600),
            topology_frozen_in_warmup: (rng.next_u64() % 100) < 85,
            metric_frozen_in_warmup: (rng.next_u64() % 100) < 85,
            no_mid_chunk_peeking: (rng.next_u64() % 100) < 85,
            n_min,
            n_max,
            max_extensions: rng.next_u64() % 9,
            safety_x1000: 990 + (rng.next_u64() % 400),
            n_superchains: rng.next_u64() % 6,
            lanes_per_superchain,
            rhat_threshold_x1000: 998 + (rng.next_u64() % 58),
        };
        let admitted = check_target_ess_gate(&input);
        let tag = classify_target_ess_receipt_tag(input.extension_mode);
        let case = input.to_diff_case(format!("target_ess_fuzz_{idx}"));
        if let SamplerGateDiffCase::TargetEssGate {
            expected_admitted,
            expected_receipt_tag,
            ..
        } = &case
        {
            assert_eq!(*expected_admitted, admitted);
            assert_eq!(*expected_receipt_tag, Some(tag));
        }
        target_ess_cases.push(case);
    }

    let te_count = target_ess_cases.len();
    let te_rel = "sampler_gates/target_ess_production.json";
    write_json(
        &out_dir.join(te_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: target_ess_cases,
        },
    )?;
    entries.push(ManifestEntry {
        label: format!(
            "sampler-gates [production_backed]: {te_count}-case v0.11.0 target_ess production gate batch"
        ),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: te_rel.to_owned(),
        expect_status: "ACCEPTED".to_owned(),
        expect_code: None,
        case_count: te_count,
    });

    let bad_te_rel = "sampler_gates/target_ess_bad_drift.json";
    write_json(
        &out_dir.join(bad_te_rel),
        &SamplerGateDiffBatch {
            schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
            cases: vec![
                SamplerGateDiffCase::TargetEssGate {
                    name: "drift_target_ess_mid_chunk_peeking_claimed_true".to_owned(),
                    topology: TargetEssTopology::LockstepW4Mams,
                    extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                    target_ess: 400,
                    topology_frozen_in_warmup: true,
                    metric_frozen_in_warmup: true,
                    no_mid_chunk_peeking: false,
                    n_min: 50,
                    n_max: 2000,
                    max_extensions: 4,
                    safety_x1000: 1250,
                    n_superchains: 2,
                    lanes_per_superchain: 4,
                    rhat_threshold_x1000: 1010,
                    expected_admitted: true,
                    expected_receipt_tag: Some(TargetEssReceiptTag::ZeroBiasPrecommitted),
                },
                SamplerGateDiffCase::TargetEssGate {
                    name: "drift_target_ess_bounded_geometric_tag_mismatch".to_owned(),
                    topology: TargetEssTopology::GpuManyChain,
                    extension_mode: TargetEssExtensionMode::BoundedGeometric,
                    target_ess: 400,
                    topology_frozen_in_warmup: true,
                    metric_frozen_in_warmup: true,
                    no_mid_chunk_peeking: true,
                    n_min: 50,
                    n_max: 2000,
                    max_extensions: 4,
                    safety_x1000: 1250,
                    n_superchains: 2,
                    lanes_per_superchain: 8,
                    rhat_threshold_x1000: 1010,
                    expected_admitted: true,
                    expected_receipt_tag: Some(TargetEssReceiptTag::ZeroBiasPrecommitted),
                },
            ],
        },
    )?;
    entries.push(ManifestEntry {
        label: "sampler-gates [production_backed] negative control: target_ess peeking & receipt-tag drift"
            .to_owned(),
        subcommand: "check-sampler-gates".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: bad_te_rel.to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("SAMPLER_GATE_DIFF_MISMATCH".to_owned()),
        case_count: 2,
    });

    Ok(())
}

// ============================================================================
// 5. Real `.num` Models -> `--plan-json` (`check-plan`, `check-contract`, `check-rewrite`)
//    + Mutated Negative-Control Plans & Contracts
// ============================================================================

struct ModelFixture {
    name: &'static str,
    src: &'static str,
    data: Value,
    expect_norm: PlanNormTag,
    expect_elim: bool,
}

#[allow(clippy::too_many_lines)]
fn generate_plans_and_contracts(
    out_dir: &Path,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), String> {
    let fixtures = vec![
        ModelFixture {
            name: "gaussian_conjugate",
            src: r"
model gaussian_conjugate[Group, Obs](group: index[Group][Obs], y: real[Obs]) {
    mu: real ~ normal(0.0, 5.0)
    plate g in Group {
        theta[g]: real ~ normal(mu, 1.0)
    }
    plate i in Obs {
        observe y[i] ~ normal(theta[group[i]], 1.0)
    }
}
",
            data: json!({
                "Group": 4,
                "Obs": 6,
                "group": [0, 0, 1, 2, 2, 3],
                "y": [1.1, 0.9, -0.4, 2.0, 1.8, 0.2]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: true,
        },
        ModelFixture {
            name: "hierarchical_non_centered",
            src: r"
model hierarchical_non_centered[School](y: real[School], sigma: positive[School]) {
    mu: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate s in School {
        theta[s]: real ~ normal(mu, tau)
        observe y[s] ~ normal(theta[s], sigma[s])
    }
}
",
            data: json!({
                "School": 4,
                "y": [28.0, 8.0, -3.0, 7.0],
                "sigma": [15.0, 10.0, 16.0, 11.0]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: true,
        },
        ModelFixture {
            name: "truncated_uptoconstant",
            src: r"
model truncated_uptoconstant[N](y: real[N]) {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | trunc(0.0, 10.0)
    }
}
",
            data: json!({
                "N": 4,
                "y": [1.2, 2.4, 3.1, 4.5]
            }),
            expect_norm: PlanNormTag::UpToConstant,
            expect_elim: false,
        },
        ModelFixture {
            name: "censored_uptoconstant",
            src: r"
model censored_uptoconstant[N](y: real[N]) {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | cens(0.0, 10.0)
    }
}
",
            data: json!({
                "N": 4,
                "y": [1.0, 2.5, 5.0, 8.5]
            }),
            expect_norm: PlanNormTag::UpToConstant,
            expect_elim: false,
        },
        ModelFixture {
            name: "raw_potential_uptoconstant",
            src: r"
model raw_potential_uptoconstant(y: real) {
    x: real ~ normal(0.0, 2.0)
    potential(x) += -0.25 * (y - x) * (y - x)
}
",
            data: json!({ "y": 1.5 }),
            expect_norm: PlanNormTag::UpToConstant,
            expect_elim: false,
        },
        ModelFixture {
            name: "exact_norm_absolute_evidence",
            src: r"
model exact_norm_absolute_evidence[N](x: real[N], y: real[N]) {
    alpha: real ~ normal(0.0, 2.0)
    beta: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(alpha + beta * x[i], sigma)
    }
}
",
            data: json!({
                "N": 4,
                "x": [-1.0, 0.0, 1.0, 2.0],
                "y": [0.5, 1.2, 2.1, 3.3]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: false,
        },
        ModelFixture {
            name: "hmm_discrete_elim",
            src: r"
model hmm_discrete_elim[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: real ~ normal(0.0, 5.0)
        sigma[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
",
            data: json!({
                "Time": 4,
                "State": 2,
                "y": [-1.2, -0.8, 1.5, 1.9]
            }),
            // VarId-level `z[t] -> z[t-1]` recurrence conservatively audits as `UpToConstant`.
            expect_norm: PlanNormTag::UpToConstant,
            expect_elim: true,
        },
        ModelFixture {
            name: "beta_binomial_conjugate",
            src: r"
model beta_binomial_conjugate[Group](n: int[Group], y: int[Group]) {
    alpha: positive ~ gamma(2.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    plate g in Group {
        p[g]: unit ~ beta(alpha, beta)
        observe y[g] ~ binomial(n[g], p[g])
    }
}
",
            data: json!({
                "Group": 4,
                "n": [10, 12, 8, 15],
                "y": [3, 7, 2, 9]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: true,
        },
        ModelFixture {
            name: "gamma_poisson_conjugate",
            src: r"
model gamma_poisson_conjugate[Group](y: int[Group]) {
    alpha: positive ~ gamma(2.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    plate g in Group {
        lam[g]: positive ~ gamma(alpha, beta)
        observe y[g] ~ poisson(lam[g])
    }
}
",
            data: json!({
                "Group": 4,
                "y": [2, 5, 0, 7]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: true,
        },
        ModelFixture {
            name: "dirichlet_multinomial_conjugate",
            src: r"
model dirichlet_multinomial_conjugate[Group, K = 4](y: int[Group, K]) {
    plate k in K {
        alpha[k]: positive ~ gamma(2.0, 1.0)
    }
    plate g in Group {
        p[g]: simplex[K] ~ dirichlet(alpha)
        observe y[g] ~ multinomial(p[g])
    }
}
",
            data: json!({
                "Group": 3,
                "y": [[2, 3, 1, 4], [0, 5, 2, 1], [4, 1, 3, 2]]
            }),
            expect_norm: PlanNormTag::ExactNorm,
            expect_elim: true,
        },
        ModelFixture {
            name: "whitebox_group_whitening_funnel",
            src: r"
model whitebox_group_whitening_funnel[seq Group = 4](y: real[Group]) {
    mu: real ~ normal(0.0, 2.0)
    log_tau: real ~ normal(0.0, 1.0)
    theta: real[Group] ~ flat()
    plate g in Group {
        potential(theta) += normal_lpdf(theta[g], mu, 0.5 * exp(log_tau)) + normal_lpdf(y[g], theta[g], 1.5)
    }
}
",
            data: json!({
                "y": [0.3, -1.1, 0.8, 2.0]
            }),
            expect_norm: PlanNormTag::UpToConstant,
            expect_elim: false,
        },
    ];

    let mut exact_plan_saved = None;
    let mut transport_plan_saved = None;
    let mut transport_contract_saved = None;
    let mut trunc_plan_saved = None;
    let mut trunc_contract_saved = None;
    let mut elim_plan_saved = None;

    for fx in &fixtures {
        let model = compile_source(fx.src, &ModuleRegistry::new(), Some(fx.name))
            .map_err(|e| format!("failed to compile fixture `{}`: {e}", fx.name))?;
        let bound = parse_bound_data_value(&fx.data, &model)
            .map_err(|e| format!("failed to bind data for `{}`: {e}", fx.name))?;
        let opts = numenomics_cli::PlanEmitOptions {
            output_contract: OutputContract::IntegralEstimate,
            ..numenomics_cli::PlanEmitOptions::default()
        };

        let plan = numenomics_cli::emit_declarative_plan(&model, Some(&bound), opts)?;
        assert_eq!(
            plan.schedule.status, "UNVALIDATED",
            "emitted plan `{}` must not claim external validator acceptance",
            fx.name
        );
        assert_eq!(
            plan.schedule.norm_tag, fx.expect_norm,
            "unexpected norm_tag for `{}`",
            fx.name
        );
        let has_elim = plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::Eliminate { .. }));
        assert_eq!(
            has_elim, fx.expect_elim,
            "unexpected elimination presence for `{}`",
            fx.name
        );

        let contract = numenomics_cli::emit_contract_program(&model, Some(&bound), opts)?;
        let rewrite_pair = numenomics_cli::emit_rewrite_pair(&model, Some(&bound), opts)?;
        assert_eq!(
            rewrite_pair.before.schedule.rewrite_witnesses.len(),
            0,
            "rewrite baseline for `{}` must not retain optimized witnesses",
            fx.name
        );

        let plan_rel = format!("plans/{}.json", fx.name);
        let contract_rel = format!("contracts/{}.json", fx.name);
        let rewrite_rel = format!("rewrites/{}.json", fx.name);
        write_json(&out_dir.join(&plan_rel), &plan)?;
        write_json(&out_dir.join(&contract_rel), &contract)?;
        write_json(&out_dir.join(&rewrite_rel), &rewrite_pair)?;

        entries.push(ManifestEntry {
            label: format!("plan: {} ({:?})", fx.name, fx.expect_norm),
            subcommand: "check-plan".to_owned(),
            coverage_tier: "production_backed".to_owned(),
            path: plan_rel,
            expect_status: "ACCEPTED".to_owned(),
            expect_code: None,
            case_count: 1,
        });
        entries.push(ManifestEntry {
            label: format!("contract: {} ({:?})", fx.name, fx.expect_norm),
            subcommand: "check-contract".to_owned(),
            coverage_tier: "production_backed".to_owned(),
            path: contract_rel,
            expect_status: "ACCEPTED".to_owned(),
            expect_code: None,
            case_count: 1,
        });
        entries.push(ManifestEntry {
            label: format!("rewrite: {} (baseline -> optimized)", fx.name),
            subcommand: "check-rewrite".to_owned(),
            coverage_tier: "production_backed".to_owned(),
            path: rewrite_rel,
            expect_status: "ACCEPTED".to_owned(),
            expect_code: None,
            case_count: 1,
        });

        if plan
            .nodes
            .iter()
            .any(|n| matches!(n, PlanNode::FitTransport { .. }))
            && transport_plan_saved.is_none()
        {
            transport_plan_saved = Some(plan.clone());
            transport_contract_saved = Some(contract.clone());
        }
        if fx.name == "exact_norm_absolute_evidence" {
            exact_plan_saved = Some(plan);
        } else if fx.name == "truncated_uptoconstant" {
            trunc_plan_saved = Some(plan);
            trunc_contract_saved = Some(contract);
        } else if fx.name == "gaussian_conjugate" {
            elim_plan_saved = Some(plan);
        }
    }

    // Mutated negative-control plans derived directly from the REAL emitted plans!
    let exact_plan = exact_plan_saved.expect("exact plan fixture");
    let transport_plan = transport_plan_saved
        .expect("at least one fixture must schedule a production whitebox FitTransport/Pullback");
    let transport_contract = transport_contract_saved.expect(
        "at least one contract fixture must schedule a production whitebox FreezeTransport",
    );
    let trunc_plan = trunc_plan_saved.expect("truncated plan fixture");
    let trunc_contract = trunc_contract_saved.expect("truncated contract fixture");
    let elim_plan = elim_plan_saved.expect("elim plan fixture");

    // N1. UpToConstant target requesting ExactNorm BridgeLogZ -> NORM_PROVENANCE_NOT_EXACT.
    let mut bad_norm = trunc_plan.clone();
    let mut mutated_norm = false;
    for node in &mut bad_norm.nodes {
        if let PlanNode::BridgeLogZ { norm, .. } = node {
            *norm = PlanNormTag::ExactNorm;
            mutated_norm = true;
        }
    }
    assert!(mutated_norm, "N1 must mutate a BridgeLogZ node");
    write_json(&out_dir.join("plans/bad_norm_not_exact.json"), &bad_norm)?;
    entries.push(ManifestEntry {
        label: "plan negative control: UpToConstant -> ExactNorm BridgeLogZ".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_norm_not_exact.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("NORM_PROVENANCE_NOT_EXACT".to_owned()),
        case_count: 1,
    });

    // N2. Drift A1: missing log_det on Pullback.
    let mut bad_logdet = transport_plan.clone();
    let mut mutated_logdet = false;
    for node in &mut bad_logdet.nodes {
        if let PlanNode::Pullback { log_det, .. } = node {
            *log_det = false;
            mutated_logdet = true;
        }
    }
    assert!(mutated_logdet, "N2 must mutate a Pullback node");
    write_json(&out_dir.join("plans/bad_missing_log_det.json"), &bad_logdet)?;
    entries.push(ManifestEntry {
        label: "plan negative control: Drift A1 missing log_det".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_missing_log_det.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_A_MISSING_LOG_DET".to_owned()),
        case_count: 1,
    });

    // N3. Drift A2: unfrozen FitTransport.
    let mut bad_unfrozen = transport_plan;
    let mut mutated_unfrozen = false;
    for node in &mut bad_unfrozen.nodes {
        if let PlanNode::FitTransport { frozen, .. } = node {
            *frozen = false;
            mutated_unfrozen = true;
        }
    }
    assert!(mutated_unfrozen, "N3 must mutate a FitTransport node");
    write_json(&out_dir.join("plans/bad_unfrozen.json"), &bad_unfrozen)?;
    entries.push(ManifestEntry {
        label: "plan negative control: Drift A2 unfrozen transport".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_unfrozen.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_A_UNFROZEN_TRANSPORT".to_owned()),
        case_count: 1,
    });

    // N4. Drift B: BulkEss basin mode.
    let mut bad_bulk = exact_plan.clone();
    let mut mutated_bulk = false;
    for node in &mut bad_bulk.nodes {
        if let PlanNode::BasinEvidence { mode, .. } = node {
            *mode = PlanBasinMode::BulkEss;
            mutated_bulk = true;
        }
    }
    assert!(mutated_bulk, "N4 must mutate a BasinEvidence node");
    write_json(&out_dir.join("plans/bad_bulk_ess.json"), &bad_bulk)?;
    entries.push(ManifestEntry {
        label: "plan negative control: Drift B BulkEss".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_bulk_ess.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_B_OUTSIDE_PROVED_COVERAGE".to_owned()),
        case_count: 1,
    });

    // N5. Research-only GuardedIndepChains rejected in production.
    let mut bad_guarded = exact_plan.clone();
    for node in &mut bad_guarded.nodes {
        if let PlanNode::BasinEvidence { mode, .. } = node {
            *mode = PlanBasinMode::GuardedIndepChains;
        }
    }
    write_json(
        &out_dir.join("plans/bad_research_guarded.json"),
        &bad_guarded,
    )?;
    entries.push(ManifestEntry {
        label: "plan negative control: research-only GuardedIndepChains".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_research_guarded.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("RESEARCH_ONLY_BASIN_MODE".to_owned()),
        case_count: 1,
    });

    // N6. Drift E: SameChainHalfSplit.
    let mut bad_split = exact_plan.clone();
    for node in &mut bad_split.nodes {
        if let PlanNode::BasinEvidence { fit_scheme, .. } = node {
            *fit_scheme = PlanFitScheme::SameChainHalfSplit;
        }
    }
    write_json(&out_dir.join("plans/bad_same_chain_split.json"), &bad_split)?;
    entries.push(ManifestEntry {
        label: "plan negative control: Drift E SameChainHalfSplit".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_same_chain_split.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_E_SAME_CHAIN_HALF_SPLIT".to_owned()),
        case_count: 1,
    });

    // N7. Drift D2: BasinEvidence after Eliminate.
    let mut bad_basin_elim = elim_plan;
    let (measure_idx, draws_idx) = bad_basin_elim
        .nodes
        .iter()
        .find_map(|n| match *n {
            PlanNode::BridgeLogZ { measure, draws, .. } => Some((measure, draws)),
            _ => None,
        })
        .expect("bridge node in elim plan");
    let basin_idx = bad_basin_elim.nodes.len();
    bad_basin_elim.nodes.push(PlanNode::BasinEvidence {
        measure: measure_idx,
        draws: draws_idx,
        mode: PlanBasinMode::One,
        fit_scheme: PlanFitScheme::PilotFrozen,
    });
    bad_basin_elim.outputs.push(basin_idx);
    write_json(
        &out_dir.join("plans/bad_basin_after_elim.json"),
        &bad_basin_elim,
    )?;
    entries.push(ManifestEntry {
        label: "plan negative control: Drift D2 BasinEvidence after Eliminate".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_basin_after_elim.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_D_BASIN_AFTER_ELIMINATE".to_owned()),
        case_count: 1,
    });

    // N8. Contract negative control: drop FreezeTransport.
    let mut bad_contract_freeze = transport_contract;
    let orig_len = bad_contract_freeze.stmts.len();
    bad_contract_freeze
        .stmts
        .retain(|s| !matches!(s, numenomics_cert::ContractStmt::FreezeTransport { .. }));
    assert!(
        bad_contract_freeze.stmts.len() < orig_len,
        "N8 must remove at least one FreezeTransport statement"
    );
    write_json(
        &out_dir.join("contracts/bad_missing_freeze.json"),
        &bad_contract_freeze,
    )?;
    entries.push(ManifestEntry {
        label: "contract negative control: missing FreezeTransport".to_owned(),
        subcommand: "check-contract".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "contracts/bad_missing_freeze.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("DRIFT_A_UNFROZEN_TRANSPORT".to_owned()),
        case_count: 1,
    });

    // N9. Contract negative control: UpToConstant -> ExactNorm RunBridgeLogZ.
    let mut bad_contract_norm = trunc_contract;
    let mut mutated_contract_norm = false;
    for s in &mut bad_contract_norm.stmts {
        if let numenomics_cert::ContractStmt::RunBridgeLogZ { norm, .. } = s {
            *norm = PlanNormTag::ExactNorm;
            mutated_contract_norm = true;
        }
    }
    assert!(
        mutated_contract_norm,
        "N9 must mutate a RunBridgeLogZ statement"
    );
    write_json(
        &out_dir.join("contracts/bad_norm_not_exact.json"),
        &bad_contract_norm,
    )?;
    entries.push(ManifestEntry {
        label: "contract negative control: UpToConstant -> ExactNorm RunBridgeLogZ".to_owned(),
        subcommand: "check-contract".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "contracts/bad_norm_not_exact.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("NORM_PROVENANCE_NOT_EXACT".to_owned()),
        case_count: 1,
    });

    // N10. Plan strict schema negative control: unknown root field -> PARSE_ERROR.
    let mut bad_unknown_val = serde_json::to_value(&exact_plan)
        .map_err(|e| format!("failed to serialize exact plan: {e}"))?;
    if let Some(obj) = bad_unknown_val.as_object_mut() {
        obj.insert("extra_forbidden_key".to_owned(), json!(true));
    }
    write_json(
        &out_dir.join("plans/bad_unknown_field.json"),
        &bad_unknown_val,
    )?;
    entries.push(ManifestEntry {
        label: "plan negative control: strict deny_unknown_fields".to_owned(),
        subcommand: "check-plan".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "plans/bad_unknown_field.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("PARSE_ERROR".to_owned()),
        case_count: 1,
    });

    // N11. Rewrite negative control: silent n_chains drop (4 -> 1) -> REWRITE_ESTIMAND_MISMATCH.
    let mut bad_rewrite_after = exact_plan.clone();
    for node in &mut bad_rewrite_after.nodes {
        if let PlanNode::Sample { n_chains, .. } = node {
            *n_chains = 1;
        }
    }
    write_json(
        &out_dir.join("rewrites/bad_chains_drop.json"),
        &numenomics_cert::RewritePlanPair {
            before: exact_plan,
            after: bad_rewrite_after,
        },
    )?;
    entries.push(ManifestEntry {
        label: "rewrite negative control: silent n_chains drop (4 -> 1)".to_owned(),
        subcommand: "check-rewrite".to_owned(),
        coverage_tier: "production_backed".to_owned(),
        path: "rewrites/bad_chains_drop.json".to_owned(),
        expect_status: "REJECTED".to_owned(),
        expect_code: Some("REWRITE_ESTIMAND_MISMATCH".to_owned()),
        case_count: 1,
    });

    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir: Option<PathBuf> = None;
    let mut seed: u64 = 0x5EED_CAFE_2026_0100;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--out-dir`".to_owned())?;
                out_dir = Some(PathBuf::from(val));
                i += 1;
            }
            "--seed" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value after `--seed`".to_owned())?;
                seed = val
                    .parse()
                    .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
                i += 1;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    let out_dir = out_dir.ok_or_else(|| "missing required `--out-dir <DIR>`".to_owned())?;
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", out_dir.display()))?;

    let mut rng = SplitMix64::new(seed);
    let mut entries = Vec::new();
    generate_walnuts(&out_dir, &mut rng, &mut entries)?;
    generate_cert(&out_dir, &mut rng, &mut entries)?;
    generate_structural(&out_dir, &mut rng, &mut entries)?;
    generate_sampler_gates(&out_dir, &mut rng, &mut entries)?;
    generate_plans_and_contracts(&out_dir, &mut entries)?;

    let manifest = Manifest {
        seed,
        pudding_commit: numenomics_cert::PINNED_PUDDING_COMMIT.to_owned(),
        entries,
    };
    write_json(&out_dir.join("manifest.json"), &manifest)?;
    println!(
        "Generated {} manifest entries in {}",
        manifest.entries.len(),
        out_dir.display()
    );
    Ok(())
}
