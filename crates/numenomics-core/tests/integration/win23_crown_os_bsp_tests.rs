use std::sync::Arc;

use numenomics_core::cert::{
    CrownOsCell, CrownOsProofArtifact, CrownOsTargetSpec, CrownOsVerifier, Interval,
    IntervalBoundTarget, ProofInputs, ProofKind, QuadraticLogTarget, UncertifiedReason,
    UnverifiedProofArtifact,
};

/// Fast constant log-density target `log_target(x) = 0.0` (`exp = 1.0`) for testing exact
/// partition geometry, non-guillotine tilings, and error precedence.
#[derive(Debug)]
struct UnitBoxTarget {
    digest: [u8; 32],
    dim: usize,
}

impl IntervalBoundTarget for UnitBoxTarget {
    fn target_digest(&self) -> [u8; 32] {
        self.digest
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64> {
        if x.len() == self.dim && x.iter().all(|v| v.is_finite()) {
            Some(0.0)
        } else {
            None
        }
    }
    fn log_target_interval(&self, cell_lower: &[f64], cell_upper: &[f64]) -> Option<Interval> {
        if cell_lower.len() == self.dim && cell_upper.len() == self.dim {
            Some(Interval::point(0.0))
        } else {
            None
        }
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        Some(0.0)
    }
}

fn make_unit_cell(lo: Vec<f64>, hi: Vec<f64>) -> CrownOsCell {
    let dim = lo.len();
    let vol: f64 = lo.iter().zip(&hi).map(|(a, b)| (b - a).max(0.0)).product();
    CrownOsCell {
        lower: lo,
        upper: hi,
        linear_slope: vec![0.0; dim],
        linear_intercept: 1e-9,
        claimed_cell_mass_upper: (vol + 1e-6) * 1.1,
    }
}

fn make_unit_artifact(
    dom_lo: Vec<f64>,
    dom_hi: Vec<f64>,
    cells: Vec<CrownOsCell>,
) -> (UnverifiedProofArtifact, CrownOsTargetSpec) {
    let dim = dom_lo.len();
    let digest = [0x23_u8; 32];
    let sum_hi: f64 = cells.iter().map(|c| c.claimed_cell_mass_upper).sum();
    let artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.0,
        claimed_upper: (sum_hi + 1.0) * 1.1,
        proof_kind: ProofKind::CrownOs,
        proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
            domain_lower: dom_lo.clone(),
            domain_upper: dom_hi.clone(),
            cells,
            exterior_tail_ceiling: 0.0,
            transcendental_error_envelope: 1e-9,
        }),
    };
    let spec = CrownOsTargetSpec {
        domain_lower: dom_lo,
        domain_upper: dom_hi,
        target: Arc::new(UnitBoxTarget { digest, dim }),
    };
    (artifact, spec)
}

/// Classic 5-box 2D pinwheel tiling of `[0, 3] x [0, 3]` where NO guillotine cut exists at the root!
fn pinwheel_cells() -> Vec<CrownOsCell> {
    vec![
        make_unit_cell(vec![0.0, 0.0], vec![1.0, 2.0]), // left vertical arm
        make_unit_cell(vec![0.0, 2.0], vec![2.0, 3.0]), // top horizontal arm
        make_unit_cell(vec![2.0, 1.0], vec![3.0, 3.0]), // right vertical arm
        make_unit_cell(vec![1.0, 0.0], vec![3.0, 1.0]), // bottom horizontal arm
        make_unit_cell(vec![1.0, 1.0], vec![2.0, 2.0]), // center square
    ]
}

#[test]
fn pinwheel_non_guillotine_exact_hole_overlap_and_precedence() {
    let dom_lo = vec![0.0, 0.0];
    let dom_hi = vec![3.0, 3.0];

    // 1. Valid pinwheel tiling (no guillotine cut at root) MUST be accepted!
    let (valid_art, spec) = make_unit_artifact(dom_lo.clone(), dom_hi.clone(), pinwheel_cells());
    let cert = CrownOsVerifier
        .verify_result(&valid_art, &spec)
        .expect("valid 2D pinwheel tiling must pass");
    assert!(cert.verified_lower() <= 9.0 && cert.verified_lower() >= 8.999);
    assert!(cert.verified_upper() >= 9.0);

    // 2. Pinwheel with tiny 1e-12 hole in center square -> UncoveredDomainPartition
    let mut hole_center = pinwheel_cells();
    hole_center[4].upper[0] = 2.0 - 1e-12;
    let (art, spec) = make_unit_artifact(dom_lo.clone(), dom_hi.clone(), hole_center);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::UncoveredDomainPartition);

    // 3. Pinwheel with tiny 1e-12 hole in outer arm -> UncoveredDomainPartition
    let mut hole_arm = pinwheel_cells();
    hole_arm[1].lower[1] = 2.0 + 1e-12;
    let (art, spec) = make_unit_artifact(dom_lo.clone(), dom_hi.clone(), hole_arm);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::UncoveredDomainPartition);

    // 4. Pinwheel with tiny 1e-12 overlap on center square -> OverlappingOrInvalidCell
    let mut ov_center = pinwheel_cells();
    ov_center[4].upper[0] = 2.0 + 1e-12;
    let (art, spec) = make_unit_artifact(dom_lo.clone(), dom_hi.clone(), ov_center);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // 5. Pinwheel with tiny 1e-12 overlap between two outer arms -> OverlappingOrInvalidCell
    let mut ov_arm = pinwheel_cells();
    ov_arm[0].upper[1] = 2.0 + 1e-12;
    let (art, spec) = make_unit_artifact(dom_lo.clone(), dom_hi.clone(), ov_arm);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // 6. Pinwheel with BOTH a hole (arm 0 shrunk) AND an overlap (arm 2 expanded):
    //    OverlappingOrInvalidCell MUST take precedence over UncoveredDomainPartition!
    let mut both = pinwheel_cells();
    both[0].upper[1] = 2.0 - 1e-12;
    both[2].lower[1] = 1.0 - 1e-12;
    let (art, spec) = make_unit_artifact(dom_lo, dom_hi, both);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);
}

#[test]
fn error_precedence_overlap_always_beats_uncovered_hole() {
    let dom_lo = vec![0.0, 0.0];
    let dom_hi = vec![4.0, 2.0];

    // Case A: Left half [0, 2] x [0, 2] has an uncovered hole ([1, 2] x [0, 2] missing),
    // while right half [2, 4] x [0, 2] has two overlapping cells!
    let cells_left_hole_right_overlap = vec![
        make_unit_cell(vec![0.0, 0.0], vec![1.0, 2.0]),
        make_unit_cell(vec![2.0, 0.0], vec![3.2, 2.0]),
        make_unit_cell(vec![2.8, 0.0], vec![4.0, 2.0]),
    ];
    let (art, spec) = make_unit_artifact(
        dom_lo.clone(),
        dom_hi.clone(),
        cells_left_hole_right_overlap,
    );
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // Case B: Left half has overlap, right half has hole.
    let cells_left_overlap_right_hole = vec![
        make_unit_cell(vec![0.0, 0.0], vec![1.2, 2.0]),
        make_unit_cell(vec![0.8, 0.0], vec![2.0, 2.0]),
        make_unit_cell(vec![3.0, 0.0], vec![4.0, 2.0]),
    ];
    let (art, spec) = make_unit_artifact(
        dom_lo.clone(),
        dom_hi.clone(),
        cells_left_overlap_right_hole,
    );
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // Case C: Deep multi-level tree where the very first quadrant is empty (hole)
    // and the very last leaf has two identical duplicate sub-cells.
    let cells_deep = vec![
        make_unit_cell(vec![0.0, 1.0], vec![2.0, 2.0]),
        make_unit_cell(vec![2.0, 0.0], vec![3.0, 2.0]),
        make_unit_cell(vec![3.0, 0.0], vec![4.0, 1.0]),
        make_unit_cell(vec![3.0, 1.0], vec![4.0, 2.0]),
        make_unit_cell(vec![3.0, 1.0], vec![4.0, 2.0]), // exact duplicate at rightmost leaf
    ];
    let (art, spec) = make_unit_artifact(dom_lo, dom_hi, cells_deep);
    let err = CrownOsVerifier.verify_result(&art, &spec).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);
}

#[test]
#[allow(clippy::too_many_lines)]
fn boundary_degenerate_signed_zero_and_tiny_perturbation_cases() {
    // N = 0 -> UncoveredDomainPartition
    let (art, spec) = make_unit_artifact(vec![0.0], vec![1.0], vec![]);
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::UncoveredDomainPartition
    );

    // N = 1 exact cover -> Ok
    let (art, spec) = make_unit_artifact(
        vec![0.0],
        vec![1.0],
        vec![make_unit_cell(vec![0.0], vec![1.0])],
    );
    assert!(CrownOsVerifier.verify_result(&art, &spec).is_ok());

    // N = 1 partial cover -> UncoveredDomainPartition
    let (art, spec) = make_unit_artifact(
        vec![0.0],
        vec![1.0],
        vec![make_unit_cell(vec![0.0], vec![0.999_999_999_999_99])],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::UncoveredDomainPartition
    );

    // N = 2 touching faces with -0.0 and +0.0 -> Ok!
    let (art, spec) = make_unit_artifact(
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![-1.0, -1.0], vec![-0.0, 1.0]),
            make_unit_cell(vec![0.0, -1.0], vec![1.0, 1.0]),
        ],
    );
    assert!(CrownOsVerifier.verify_result(&art, &spec).is_ok());

    // N = 4 signed-zero grid around origin -> Ok!
    let (art, spec) = make_unit_artifact(
        vec![-1.0, -1.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![-1.0, -1.0], vec![-0.0, -0.0]),
            make_unit_cell(vec![0.0, -1.0], vec![1.0, -0.0]),
            make_unit_cell(vec![-1.0, 0.0], vec![-0.0, 1.0]),
            make_unit_cell(vec![0.0, 0.0], vec![1.0, 1.0]),
        ],
    );
    assert!(CrownOsVerifier.verify_result(&art, &spec).is_ok());

    // Zero-volume box (lo == hi) -> OverlappingOrInvalidCell
    let (art, spec) = make_unit_artifact(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![0.0, 0.0], vec![1.0, 1.0]),
            make_unit_cell(vec![0.5, 0.0], vec![0.5, 1.0]),
        ],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::OverlappingOrInvalidCell
    );

    // Inverted box (lo > hi) -> OverlappingOrInvalidCell
    let (art, spec) = make_unit_artifact(
        vec![0.0],
        vec![1.0],
        vec![make_unit_cell(vec![0.6], vec![0.4])],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::OverlappingOrInvalidCell
    );

    // Duplicate identical full-domain cells -> OverlappingOrInvalidCell
    let (art, spec) = make_unit_artifact(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![0.0, 0.0], vec![1.0, 1.0]),
            make_unit_cell(vec![0.0, 0.0], vec![1.0, 1.0]),
        ],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::OverlappingOrInvalidCell
    );

    // Cell extending outside domain -> OverlappingOrInvalidCell
    let (art, spec) = make_unit_artifact(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![make_unit_cell(vec![-1e-14, 0.0], vec![1.0, 1.0])],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::OverlappingOrInvalidCell
    );

    // Tiny 1e-14 gap -> UncoveredDomainPartition
    let (art, spec) = make_unit_artifact(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![0.0, 0.0], vec![0.5 - 1e-14, 1.0]),
            make_unit_cell(vec![0.5, 0.0], vec![1.0, 1.0]),
        ],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::UncoveredDomainPartition
    );

    // Tiny 1e-14 overlap -> OverlappingOrInvalidCell
    let (art, spec) = make_unit_artifact(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![
            make_unit_cell(vec![0.0, 0.0], vec![0.5 + 1e-14, 1.0]),
            make_unit_cell(vec![0.5, 0.0], vec![1.0, 1.0]),
        ],
    );
    assert_eq!(
        CrownOsVerifier
            .verify_result(&art, &spec)
            .unwrap_err()
            .reason,
        UncertifiedReason::OverlappingOrInvalidCell
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn multi_dimensional_grids_d1_d2_d3_d5_and_quadratic_1024_cells() {
    // d = 1 (16 cells), d = 3 (4^3 = 64 cells), d = 5 (2^5 = 32 cells)
    for &(dim, n_per_axis) in &[(1_usize, 16_usize), (3, 4), (5, 2)] {
        let total = n_per_axis.pow(u32::try_from(dim).unwrap());
        let mut cells = Vec::with_capacity(total);
        for flat in 0..total {
            let mut idx = flat;
            let mut lo = Vec::with_capacity(dim);
            let mut hi = Vec::with_capacity(dim);
            for _ in 0..dim {
                let k = idx % n_per_axis;
                idx /= n_per_axis;
                lo.push((k as f64) / (n_per_axis as f64));
                hi.push(((k + 1) as f64) / (n_per_axis as f64));
            }
            cells.push(make_unit_cell(lo, hi));
        }
        let (art, spec) = make_unit_artifact(vec![0.0; dim], vec![1.0; dim], cells);
        CrownOsVerifier
            .verify_result(&art, &spec)
            .expect("valid multi-d grid should verify");
    }

    // d = 2, N = 1024 (32 x 32) on QuadraticLogTarget (skipped under Miri to keep Miri fast)
    if !cfg!(miri) {
        let n = 32_usize;
        let digest = [0x77_u8; 32];
        let dom_lo = vec![-3.0, -3.0];
        let dom_hi = vec![3.0, 3.0];
        let model = Arc::new(QuadraticLogTarget {
            target_digest: digest,
            const_term: 0.0,
            linear: vec![0.0, 0.0],
            quad_prec: vec![1.0, 1.0],
            exterior_tail_bound: 0.0,
        });
        let tail = model.exterior_tail_upper_bound(&dom_lo, &dom_hi).unwrap();
        let mut edges = Vec::with_capacity(n + 1);
        for i in 0..=n {
            edges.push(-3.0 + 6.0 * (i as f64) / (n as f64));
        }
        edges[0] = -3.0;
        edges[n] = 3.0;

        let mut cells = Vec::with_capacity(n * n);
        for ix in 0..n {
            for iy in 0..n {
                let x0 = edges[ix];
                let x1 = edges[ix + 1];
                let y0 = edges[iy];
                let y1 = edges[iy + 1];
                let mx = f64::midpoint(x0, x1);
                let my = f64::midpoint(y0, y1);
                let sx = -mx;
                let sy = -my;
                let intercept = f64::midpoint(mx * mx, my * my) + 1e-7;
                let lin_max = intercept
                    + sx * if sx >= 0.0 { x1 } else { x0 }
                    + sy * if sy >= 0.0 { y1 } else { y0 };
                let vol = (x1 - x0) * (y1 - y0);
                cells.push(CrownOsCell {
                    lower: vec![x0, y0],
                    upper: vec![x1, y1],
                    linear_slope: vec![sx, sy],
                    linear_intercept: intercept,
                    claimed_cell_mass_upper: (lin_max.exp() * vol + 1e-6) * 1.05,
                });
            }
        }
        let sum_hi: f64 = cells.iter().map(|c| c.claimed_cell_mass_upper).sum();
        let art = UnverifiedProofArtifact {
            target_digest: digest,
            claimed_lower: 0.0,
            claimed_upper: (sum_hi + tail * 1.1 + 1.0) * 1.1,
            proof_kind: ProofKind::CrownOs,
            proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
                domain_lower: dom_lo.clone(),
                domain_upper: dom_hi.clone(),
                cells,
                exterior_tail_ceiling: tail * 1.05 + 1e-6,
                transcendental_error_envelope: 1e-9,
            }),
        };
        let spec = CrownOsTargetSpec {
            domain_lower: dom_lo,
            domain_upper: dom_hi,
            target: model,
        };
        let cert = CrownOsVerifier
            .verify_result(&art, &spec)
            .expect("32x32 QuadraticLogTarget grid must verify");
        let true_z = 2.0 * core::f64::consts::PI;
        assert!(cert.verified_lower() <= true_z && true_z <= cert.verified_upper());
    }
}

/// Independent brute-force reference oracle for `2D` box partitions:
/// checks pairwise strict overlap first (matching original disjoint-first precedence!),
/// then exact coverage via a fine coordinate grid induced by all cell face coordinates.
fn reference_partition_oracle_2d(
    dom_lo: &[f64; 2],
    dom_hi: &[f64; 2],
    cells: &[CrownOsCell],
) -> Result<(), UncertifiedReason> {
    if cells.is_empty() {
        return Err(UncertifiedReason::UncoveredDomainPartition);
    }
    for c in cells {
        for j in 0..2 {
            if c.lower[j] >= c.upper[j] || c.lower[j] < dom_lo[j] || c.upper[j] > dom_hi[j] {
                return Err(UncertifiedReason::OverlappingOrInvalidCell);
            }
        }
    }
    for i in 0..cells.len() {
        for k in (i + 1)..cells.len() {
            let ox =
                cells[i].lower[0].max(cells[k].lower[0]) < cells[i].upper[0].min(cells[k].upper[0]);
            let oy =
                cells[i].lower[1].max(cells[k].lower[1]) < cells[i].upper[1].min(cells[k].upper[1]);
            if ox && oy {
                return Err(UncertifiedReason::OverlappingOrInvalidCell);
            }
        }
    }
    let mut xs = vec![dom_lo[0], dom_hi[0]];
    let mut ys = vec![dom_lo[1], dom_hi[1]];
    for c in cells {
        xs.push(c.lower[0]);
        xs.push(c.upper[0]);
        ys.push(c.lower[1]);
        ys.push(c.upper[1]);
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    ys.sort_by(f64::total_cmp);
    ys.dedup();
    for wx in xs.windows(2) {
        let mx = f64::midpoint(wx[0], wx[1]);
        for wy in ys.windows(2) {
            let my = f64::midpoint(wy[0], wy[1]);
            let covered = cells.iter().any(|c| {
                c.lower[0] <= mx && mx <= c.upper[0] && c.lower[1] <= my && my <= c.upper[1]
            });
            if !covered {
                return Err(UncertifiedReason::UncoveredDomainPartition);
            }
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn differential_parity_against_bruteforce_oracle_on_random_and_shuffled_partitions() {
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };

    let n_trials = if cfg!(miri) { 12 } else { 60 };
    for trial in 0..n_trials {
        // Start from a valid random binary-split partition of [0, 8] x [0, 8] (4..10 cells)
        // or the 5-box pinwheel on every 5th trial.
        let (dom_lo, dom_hi, mut cells) = if trial % 5 == 0 {
            ([0.0, 0.0], [3.0, 3.0], pinwheel_cells())
        } else {
            let mut boxes: Vec<([f64; 2], [f64; 2])> = vec![([0.0, 0.0], [8.0, 8.0])];
            let n_splits = 3 + ((next_u64() >> 32) as usize % 6);
            for _ in 0..n_splits {
                let idx = (next_u64() >> 32) as usize % boxes.len();
                let (lo, hi) = boxes.swap_remove(idx);
                let axis = (next_u64() >> 32) as usize % 2;
                let frac = 0.25 + 0.5 * (((next_u64() >> 40) as f64) / ((1_u64 << 24) as f64));
                let mid = lo[axis] + frac * (hi[axis] - lo[axis]);
                let mut l_hi = hi;
                l_hi[axis] = mid;
                let mut r_lo = lo;
                r_lo[axis] = mid;
                boxes.push((lo, l_hi));
                boxes.push((r_lo, hi));
            }
            let cells = boxes
                .into_iter()
                .map(|(lo, hi)| make_unit_cell(lo.to_vec(), hi.to_vec()))
                .collect();
            ([0.0, 0.0], [8.0, 8.0], cells)
        };

        // Mutate according to trial % 4:
        // 0: valid (exact cover), 1: drop a cell (hole), 2: expand a cell (overlap),
        // 3: BOTH drop one cell AND overlap two other cells!
        match trial % 4 {
            0 => {}
            1 => {
                let drop_idx = (next_u64() >> 32) as usize % cells.len();
                cells.remove(drop_idx);
            }
            2 => {
                let idx = (next_u64() >> 32) as usize % cells.len();
                if cells[idx].upper[0] + 0.05 <= dom_hi[0] {
                    cells[idx].upper[0] += 0.05;
                } else if cells[idx].lower[0] - 0.05 >= dom_lo[0] {
                    cells[idx].lower[0] -= 0.05;
                } else if cells[idx].upper[1] + 0.05 <= dom_hi[1] {
                    cells[idx].upper[1] += 0.05;
                } else {
                    cells[idx].lower[1] -= 0.05;
                }
            }
            _ => {
                // Create both a hole and an overlap
                cells.remove(0);
                let dup = cells[cells.len() - 1].clone();
                cells.push(dup);
            }
        }

        // Fisher-Yates shuffle cell order
        for i in (1..cells.len()).rev() {
            let j = (next_u64() >> 32) as usize % (i + 1);
            cells.swap(i, j);
        }

        let expected = reference_partition_oracle_2d(&dom_lo, &dom_hi, &cells);
        let (art, spec) = make_unit_artifact(dom_lo.to_vec(), dom_hi.to_vec(), cells);
        let got = CrownOsVerifier
            .verify_result(&art, &spec)
            .map(|_| ())
            .map_err(|e| e.reason);
        assert_eq!(got, expected, "mismatch on trial {trial}");
    }
}
