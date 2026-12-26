#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use numenomics_cert_pdmp::cert_core::{
    CertifiedCoreConfig, CertifiedCoreOutcome, ClaimScope, RefusalReason, run_certified_core,
    run_certified_core_blockwise,
};
use numenomics_cert_pdmp::enclosure::{
    Interval, ReferenceMeasureKind, ResidualEnclosure, ResidualEnclosureTarget,
};

#[derive(Debug)]
struct SmoothBlockTarget {
    digest: [u8; 32],
    dim: usize,
    measure: ReferenceMeasureKind,
    scale: f64,
    shift: f64,
    quad_sign: f64,
    exterior_tail: Option<f64>,
    constant_mode: bool,
}

impl ResidualEnclosureTarget for SmoothBlockTarget {
    fn target_digest(&self) -> [u8; 32] {
        self.digest
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        self.measure
    }
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
        let mut s = 0.0_f64;
        for (j, &zj) in z.iter().enumerate() {
            let x = zj - self.shift * ((j as f64) + 1.0);
            s += self.quad_sign * 0.1 * x * x - self.scale * (1.0 + 0.5 * x * x).ln();
        }
        Some(s)
    }
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        let d = self.dim;
        if self.constant_mode {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            // Conservative constant enclosure from box corners + midpoint
            let mid: Vec<f64> = (0..d)
                .map(|j| f64::midpoint(cell_lo[j], cell_hi[j]))
                .collect();
            let v_mid = self.eval_log_residual(&mid)?;
            min_v = min_v.min(v_mid);
            max_v = max_v.max(v_mid);
            let mut slack = 0.0_f64;
            for j in 0..d {
                let w = cell_hi[j] - cell_lo[j];
                slack += (self.scale
                    + 2.0 * self.quad_sign.abs() * cell_hi[j].abs().max(cell_lo[j].abs()))
                    * w;
            }
            return Some(ResidualEnclosure::Constant(Interval {
                lo: min_v - slack - 1e-6,
                hi: max_v + slack + 1e-6,
            }));
        }

        let mut center = Vec::with_capacity(d);
        let mut linear = Vec::with_capacity(d);
        let mut quad_diag = Vec::with_capacity(d);
        let mut const_term = 0.0_f64;
        let mut rem = Interval::point(0.0);

        for j in 0..d {
            let c = f64::midpoint(cell_lo[j], cell_hi[j]);
            let shift_j = self.shift * ((j as f64) + 1.0);
            let xc = c - shift_j;
            let denom = 1.0 + 0.5 * xc * xc;
            const_term += self.quad_sign * 0.1 * xc * xc - self.scale * denom.ln();
            let g = self.quad_sign * 0.2 * xc - self.scale * xc / denom;
            let h = self.quad_sign * 0.2 - self.scale * (1.0 - 0.5 * xc * xc) / (denom * denom);
            center.push(c);
            linear.push(g);
            quad_diag.push(h);

            let half_w = 0.5 * (cell_hi[j] - cell_lo[j]);
            let bound = 0.25 * self.scale * half_w * half_w * half_w + 1e-9;
            rem = rem.add(Interval {
                lo: -bound,
                hi: bound,
            });
        }
        Some(ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder: rem,
        })
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        self.exterior_tail
    }
}

fn run_serial_reference(
    blocks: &[(&dyn ResidualEnclosureTarget, &[f64], &[f64])],
    config: &CertifiedCoreConfig,
) -> Result<(f64, f64, f64, f64, Vec<f64>), RefusalReason> {
    let mut total_log_z_lo = 0.0_f64;
    let mut total_log_z_hi = 0.0_f64;
    let mut total_log_z_hat = 0.0_f64;
    let mut survival_tv = 1.0_f64;
    let mut per_block_z_hat = Vec::with_capacity(blocks.len());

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
                per_block_z_hat.push(res.stratified.z_hat);
            }
            CertifiedCoreOutcome::Refused { reason, .. } => return Err(reason),
        }
    }
    Ok((
        total_log_z_lo,
        total_log_z_hi,
        total_log_z_hat,
        (1.0 - survival_tv).clamp(0.0, 1.0),
        per_block_z_hat,
    ))
}

#[test]
fn blockwise_bit_identical_parity_1_2_8_24_blocks() {
    let cfg = CertifiedCoreConfig {
        target_eps: 1e-2,
        cost_budget: 1e12,
        enclosure_order: 2,
        max_cells: 32,
        target_relative_gap: 1e-2,
        n_strat_samples: 128,
        n_rejection_samples: 0,
        claim_scope: ClaimScope::FullSpace,
        seed: 7777,
        ..Default::default()
    };

    // Empty block slice
    let empty = run_certified_core_blockwise(&[], &cfg).expect("empty blocks should succeed");
    assert_eq!(empty.block_outcomes.len(), 0);
    assert_eq!(empty.total_log_z_lo.to_bits(), 0.0_f64.to_bits());
    assert_eq!(empty.total_tv_bound.to_bits(), 0.0_f64.to_bits());

    for &n_blocks in &[1_usize, 2, 8, 24] {
        let targets: Vec<SmoothBlockTarget> = (0..n_blocks)
            .map(|b| SmoothBlockTarget {
                digest: [b as u8; 32],
                dim: 2,
                measure: if b % 2 == 0 {
                    ReferenceMeasureKind::StandardNormal
                } else {
                    ReferenceMeasureKind::Lebesgue
                },
                scale: 0.35 + 0.02 * (b as f64),
                shift: 0.04 * ((b % 4) as f64),
                quad_sign: match b % 3 {
                    0 => -1.0, // concave
                    1 => 0.0,  // linear/mild
                    _ => 1.0,  // convex perturbation
                },
                exterior_tail: Some(1e-5),
                constant_mode: b % 5 == 0,
            })
            .collect();
        let lo = [-2.5_f64, -2.5_f64];
        let hi = [2.5_f64, 2.5_f64];
        let blocks: Vec<(&dyn ResidualEnclosureTarget, &[f64], &[f64])> = targets
            .iter()
            .map(|t| {
                (
                    t as &dyn ResidualEnclosureTarget,
                    lo.as_slice(),
                    hi.as_slice(),
                )
            })
            .collect();

        let (ref_lo, ref_hi, ref_hat, ref_tv, ref_hats) =
            run_serial_reference(&blocks, &cfg).expect("serial reference must succeed");

        for _ in 0..3 {
            let par =
                run_certified_core_blockwise(&blocks, &cfg).expect("blockwise run must succeed");
            assert_eq!(par.block_outcomes.len(), n_blocks);
            assert_eq!(par.total_log_z_lo.to_bits(), ref_lo.to_bits());
            assert_eq!(par.total_log_z_hi.to_bits(), ref_hi.to_bits());
            assert_eq!(par.total_log_z_hat.to_bits(), ref_hat.to_bits());
            assert_eq!(par.total_tv_bound.to_bits(), ref_tv.to_bits());
            for (b, (&expected_hat, outcome)) in
                ref_hats.iter().zip(par.block_outcomes.iter()).enumerate()
            {
                assert_eq!(
                    outcome.stratified.z_hat.to_bits(),
                    expected_hat.to_bits(),
                    "block {b} z_hat mismatch for n_blocks={n_blocks}"
                );
            }
        }
    }
}

#[test]
fn blockwise_far_tail_robert_fallback_and_lebesgue_modes() {
    // Exercise far-tail Robert sampler (lo >= 5.0) and all Lebesgue/StandardNormal branches
    let cfg = CertifiedCoreConfig {
        target_eps: 1e-2,
        cost_budget: 1e12,
        enclosure_order: 2,
        max_cells: 16,
        target_relative_gap: 1e-2,
        n_strat_samples: 64,
        claim_scope: ClaimScope::BoxConditional,
        seed: 99,
        ..Default::default()
    };

    let t_tail = SmoothBlockTarget {
        digest: [0xA1; 32],
        dim: 2,
        measure: ReferenceMeasureKind::StandardNormal,
        scale: 0.2,
        shift: 0.0,
        quad_sign: -1.0,
        exterior_tail: None,
        constant_mode: false,
    };
    let t_const_tail = SmoothBlockTarget {
        digest: [0xA2; 32],
        dim: 2,
        measure: ReferenceMeasureKind::StandardNormal,
        scale: 0.1,
        shift: 0.0,
        quad_sign: 0.0,
        exterior_tail: None,
        constant_mode: true,
    };
    let lo_far = [5.5_f64, -6.5_f64];
    let hi_far = [6.5_f64, -5.5_f64];
    let blocks: Vec<(&dyn ResidualEnclosureTarget, &[f64], &[f64])> = vec![
        (&t_tail, &lo_far, &hi_far),
        (&t_const_tail, &lo_far, &hi_far),
    ];

    let (ref_lo, ref_hi, ref_hat, ref_tv, _) =
        run_serial_reference(&blocks, &cfg).expect("serial tail run should succeed");
    let par =
        run_certified_core_blockwise(&blocks, &cfg).expect("parallel tail run should succeed");
    assert_eq!(par.total_log_z_lo.to_bits(), ref_lo.to_bits());
    assert_eq!(par.total_log_z_hi.to_bits(), ref_hi.to_bits());
    assert_eq!(par.total_log_z_hat.to_bits(), ref_hat.to_bits());
    assert_eq!(par.total_tv_bound.to_bits(), ref_tv.to_bits());
}

#[test]
fn blockwise_error_propagation_and_deterministic_first_error_precedence() {
    let cfg = CertifiedCoreConfig {
        target_eps: 1e-2,
        cost_budget: 1e12,
        enclosure_order: 2,
        max_cells: 16,
        target_relative_gap: 1e-2,
        n_strat_samples: 32,
        claim_scope: ClaimScope::FullSpace,
        seed: 55,
        ..Default::default()
    };

    let good = SmoothBlockTarget {
        digest: [1; 32],
        dim: 2,
        measure: ReferenceMeasureKind::StandardNormal,
        scale: 0.2,
        shift: 0.0,
        quad_sign: -1.0,
        exterior_tail: Some(1e-5),
        constant_mode: false,
    };
    let no_tail = SmoothBlockTarget {
        digest: [2; 32],
        dim: 2,
        measure: ReferenceMeasureKind::StandardNormal,
        scale: 0.2,
        shift: 0.0,
        quad_sign: -1.0,
        exterior_tail: None, // -> RefusalReason::UnboundedExteriorTail
        constant_mode: false,
    };

    let lo = [-2.0_f64, -2.0_f64];
    let hi = [2.0_f64, 2.0_f64];
    let bad_hi = [-3.0_f64, 2.0_f64]; // lo[0] > hi[0] -> RefusalReason::InvalidTarget

    // Single failing block at the end
    let err = run_certified_core_blockwise(
        &[(&good, &lo, &hi), (&good, &lo, &hi), (&no_tail, &lo, &hi)],
        &cfg,
    )
    .unwrap_err();
    assert_eq!(err, RefusalReason::UnboundedExteriorTail);

    // Multiple failing blocks: block 2 fails with UnboundedExteriorTail, block 5 fails with InvalidTarget.
    // Must deterministically report block 2's error (matching serial index-order evaluation).
    let err_first = run_certified_core_blockwise(
        &[
            (&good, &lo, &hi),
            (&good, &lo, &hi),
            (&no_tail, &lo, &hi),
            (&good, &lo, &hi),
            (&good, &lo, &hi),
            (&good, &lo, &bad_hi),
        ],
        &cfg,
    )
    .unwrap_err();
    assert_eq!(err_first, RefusalReason::UnboundedExteriorTail);

    // Reversed failure order: block 1 fails with InvalidTarget, block 4 fails with UnboundedExteriorTail.
    let err_rev = run_certified_core_blockwise(
        &[
            (&good, &lo, &hi),
            (&good, &lo, &bad_hi),
            (&good, &lo, &hi),
            (&good, &lo, &hi),
            (&no_tail, &lo, &hi),
        ],
        &cfg,
    )
    .unwrap_err();
    assert!(matches!(err_rev, RefusalReason::InvalidTarget { .. }));
}
