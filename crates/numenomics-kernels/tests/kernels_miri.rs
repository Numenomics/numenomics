//! Direct contract and Miri tests of the functions in `numenomics_kernels`.

use numenomics_kernels::{
    cascade, pfn, philox, slot_pool, soa_index, stage, v06_checkers, v06_density_gate,
    v06_schedule, walnuts,
};

#[test]
fn stage_packing_is_injective_on_grid() {
    for tag in [0_u32, 1, 13, 4095] {
        for local in [0_u32, 1, 65_535, 1_048_575] {
            let packed = stage::stage_chain_id(tag, local);
            assert_eq!(packed >> 20, tag);
            assert_eq!(packed & 0x000F_FFFF, local);
        }
    }
}

#[test]
fn philox_round_known_vector() {
    let out = philox::round([1, 2, 3, 4], [5, 6]);
    let prod0 = u64::from(philox::PHILOX_M4X32_0);
    let prod1 = u64::from(philox::PHILOX_M4X32_1) * 3;
    #[allow(clippy::cast_possible_truncation)]
    let expected = [
        ((prod1 >> 32) as u32) ^ 2 ^ 5,
        prod1 as u32,
        ((prod0 >> 32) as u32) ^ 4 ^ 6,
        prod0 as u32,
    ];
    assert_eq!(out, expected);
}

#[test]
fn walnuts_and_cascade_control_contracts() {
    assert_eq!(walnuts::walnuts_cap_halvings(0), 0);
    assert_eq!(walnuts::walnuts_cap_halvings(7), 7);
    assert_eq!(walnuts::walnuts_cap_halvings(25), 10);
    assert_eq!(walnuts::walnuts_dyadic_steps(0), 1);
    assert_eq!(walnuts::walnuts_dyadic_steps(10), 1024);

    assert!(walnuts::fold_inside_step(false, false, true));
    assert!(!walnuts::fold_inside_step(true, true, true));
    assert_eq!(walnuts::fold_peaks_step(2, false, false, true), 3);
    assert_eq!(walnuts::fold_peaks_step(2, true, false, true), 2);

    assert_eq!(cascade::deo_edge_tries(5, 0, 0), 3);
    assert_eq!(cascade::deo_edge_tries(5, 0, 1), 2);
    assert_eq!(cascade::downstream_discovery_reserve(4), 428);
    assert_eq!(cascade::stage0_fallback_allowance(400, 380), 20);
    assert_eq!(cascade::stage0_fallback_allowance(500, 380), 32);
    assert!(!cascade::poll_stop_step(false, false));
    assert!(cascade::poll_stop_step(false, true));
    assert!(cascade::poll_stop_step(true, false));
}

#[test]
fn soa_and_slot_pool_bitmask_contracts() {
    assert_eq!(soa_index::padded_stride(0, 0), None);
    assert_eq!(soa_index::padded_stride(33, 0), None);
    assert_eq!(soa_index::padded_stride(33, 32), Some(64));
    assert_eq!(soa_index::padded_stride(usize::MAX, 32), None);
    assert_eq!(soa_index::total_len(4, 64), Some(256));
    assert_eq!(soa_index::flat_index(2, 64, 5), 133);

    assert_eq!(slot_pool::n_words(1), 1);
    assert_eq!(slot_pool::n_words(64), 1);
    assert_eq!(slot_pool::n_words(65), 2);
    let idx = slot_pool::acquire_slot_index(65, 1, 0);
    assert_eq!(idx, 64);
    let bit = slot_pool::release_bit(idx);
    assert_eq!(slot_pool::release_word(idx), 1);
    assert_eq!(slot_pool::claim_mask(bit) & slot_pool::release_mask(bit), 0);
}

#[test]
fn pfn_discrete_kernel_contracts() {
    assert!(pfn::context_key(3, 1, 2, 5));
    assert!(!pfn::context_key(2, 2, 2, 5));
    assert!(pfn::prefix_step(0, 2, 0, 1_000));
    assert!(pfn::prefix_step(1, 2, 1_000, 16_777_216));
    assert_eq!(pfn::positive_endpoint(1, 0, 0), 16_777_217);
    assert_eq!(pfn::mass_delta(10, 25), 15);
    assert!(pfn::owns_ticket(10, 25, 24));
    assert!(!pfn::owns_ticket(10, 25, 25));
    assert_eq!(pfn::conformal_rank(0, 1), 0);
    assert!(pfn::conformal_rank(99, 1_677_721) >= 90);
    let d = pfn::tv_term(4, 2, 8, 4);
    assert_eq!(d, 0);
    assert!(pfn::tv_accept(d, 8, 4, 1, 10));
}

#[test]
fn v06_schedule_control_contracts() {
    // v06_effective_halving_cap
    assert_eq!(v06_schedule::v06_effective_halving_cap(8, 0, 0), 3);
    assert_eq!(v06_schedule::v06_effective_halving_cap(2, 0, 0), 2);
    assert_eq!(v06_schedule::v06_effective_halving_cap(8, 0, 1), 4);
    assert_eq!(v06_schedule::v06_effective_halving_cap(8, 1, 0), 5);
    assert_eq!(
        v06_schedule::v06_effective_halving_cap(u32::MAX, u32::MAX, u32::MAX),
        5
    );
    assert_eq!(v06_schedule::v06_effective_halving_cap(0, 5, 1), 0);

    // v06_dplr_rank_budget
    assert_eq!(v06_schedule::v06_dplr_rank_budget(3, 100, 16), 0);
    assert_eq!(v06_schedule::v06_dplr_rank_budget(100, 31, 16), 0);
    assert_eq!(v06_schedule::v06_dplr_rank_budget(100, 100, 0), 0);
    assert_eq!(v06_schedule::v06_dplr_rank_budget(4, 32, 16), 2);
    assert_eq!(v06_schedule::v06_dplr_rank_budget(128, 64, 32), 8);
    assert_eq!(v06_schedule::v06_dplr_rank_budget(128, 1024, 12), 12);
    assert_eq!(
        v06_schedule::v06_dplr_rank_budget(u32::MAX, u32::MAX, u32::MAX),
        u32::MAX / 8
    );

    // v06_warmup_stage_end monotonicity including boundaries and u32::MAX
    for n in [
        0_u32,
        1,
        2,
        3,
        4,
        7,
        8,
        9,
        15,
        16,
        100,
        1000,
        u32::MAX - 1,
        u32::MAX,
    ] {
        let s0 = v06_schedule::v06_warmup_stage_end(n, 0);
        let s1 = v06_schedule::v06_warmup_stage_end(n, 1);
        let s2 = v06_schedule::v06_warmup_stage_end(n, 2);
        let s3 = v06_schedule::v06_warmup_stage_end(n, 3);
        let s9 = v06_schedule::v06_warmup_stage_end(n, 99);
        assert!(s0 <= s1);
        assert!(s1 <= s2);
        assert!(s2 <= s3);
        assert_eq!(s3, n);
        assert_eq!(s9, n);
    }
    assert_eq!(v06_schedule::v06_warmup_stage_end(800, 0), 100);
    assert_eq!(v06_schedule::v06_warmup_stage_end(800, 1), 300);
    assert_eq!(v06_schedule::v06_warmup_stage_end(800, 2), 600);
    assert_eq!(v06_schedule::v06_warmup_stage_end(800, 3), 800);

    // v06_basin_elbo_dominates
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(500, 100, 1), 1);
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(100, 100, 1), 0);
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(500, 0, 1), 0);
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(500, -10, 1), 0);
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(500, 100, 0), 0);
    assert_eq!(
        v06_schedule::v06_basin_elbo_dominates(i64::MAX, i64::MAX - 1, u32::MAX),
        1
    );
    assert_eq!(v06_schedule::v06_basin_elbo_dominates(i64::MIN, 1, 1), 0);
    assert_eq!(
        v06_schedule::v06_basin_elbo_dominates(i64::MIN, i64::MIN, 1),
        0
    );
}

#[test]
fn v06_early_warmup_exit_and_walnuts_smooth_disable_contracts() {
    // Only exact (1, 1, 1, 1, 1, 0) allows early warmup exit.
    assert_eq!(v06_schedule::v06_early_warmup_exit(1, 1, 1, 1, 1, 0), 1);
    for idx in 0..6_u32 {
        let mut args = [1_u32, 1, 1, 1, 1, 0];
        args[idx as usize] = u32::from(idx >= 5);
        assert_eq!(
            v06_schedule::v06_early_warmup_exit(
                args[0], args[1], args[2], args[3], args[4], args[5]
            ),
            0,
            "failed to block exit on arg {idx}"
        );
    }
    assert_eq!(v06_schedule::v06_early_warmup_exit(2, 1, 1, 1, 1, 0), 0);
    assert_eq!(
        v06_schedule::v06_early_warmup_exit(1, 1, 1, 1, 1, u32::MAX),
        0
    );

    // Only exact (0, 0, 0, 0, 1) allows WALNUTS smooth disable.
    assert_eq!(v06_schedule::v06_walnuts_smooth_disable(0, 0, 0, 0, 1), 1);
    for idx in 0..5_u32 {
        let mut args = [0_u32, 0, 0, 0, 1];
        args[idx as usize] = u32::from(idx < 4);
        assert_eq!(
            v06_schedule::v06_walnuts_smooth_disable(args[0], args[1], args[2], args[3], args[4]),
            0,
            "failed to keep WALNUTS enabled on arg {idx}"
        );
    }
    assert_eq!(v06_schedule::v06_walnuts_smooth_disable(0, 0, 0, 0, 2), 0);
    assert_eq!(
        v06_schedule::v06_walnuts_smooth_disable(0, 0, u32::MAX, 0, 1),
        0
    );

    // v06_production_max_tree_depth: low/medium-D always 10; clean high-D returns 7 or 8;
    // any unclean/rough/unsaturated high-D escalates to 10.
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(200, 1, 1, 1, 1, 0, 0),
        10
    );
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(0, 1, 1, 1, 1, 0, 0),
        10
    );
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(201, 1, 1, 1, 1, 0, 0),
        7
    );
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(u32::MAX, 1, 1, 1, 1, 0, 0),
        7
    );
    // Borderline Stage-3 ESS or uneven depth caps moderately at 8.
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(612, 1, 1, 1, 0, 0, 0),
        8
    );
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(612, 1, 1, 1, 1, 0, 1),
        8
    );
    assert_eq!(
        v06_schedule::v06_production_max_tree_depth(612, 1, 1, 1, 0, 0, 1),
        8
    );
    // Any outer-gate violation returns 10.
    for bad in [
        (612, 0, 1, 1, 1, 0, 0),
        (612, 2, 1, 1, 1, 0, 0),
        (612, 1, 0, 1, 1, 0, 0),
        (612, 1, 1, 0, 1, 0, 0),
        (612, 1, 1, 1, 1, 1, 0),
        (612, 1, 1, 1, 1, u32::MAX, 0),
    ] {
        assert_eq!(
            v06_schedule::v06_production_max_tree_depth(
                bad.0, bad.1, bad.2, bad.3, bad.4, bad.5, bad.6
            ),
            10,
            "expected depth 10 for {bad:?}"
        );
    }
}

#[test]
fn v06_divergences_escalate_contracts() {
    for (divergences, transitions, expected) in [
        (0_u32, 0_u32, 0_u32),
        (0, 1, 0),
        (0, u32::MAX, 0),
        (1, 0, 1),
        (1, 100, 1),
        (1, 101, 0),
        (2, 200, 1),
        (2, 201, 0),
        (2, u32::MAX, 0),
        (3, u32::MAX, 1),
        (u32::MAX, 0, 1),
        (u32::MAX, u32::MAX, 1),
    ] {
        assert_eq!(
            v06_schedule::v06_divergences_escalate(divergences, transitions),
            expected,
            "divergences = {divergences}, transitions = {transitions}"
        );
    }

    // Exhaustive small range against a u64 reference. Miri gets a smaller grid.
    let (max_d, max_t) = if cfg!(miri) { (5, 320) } else { (64, 8192) };
    for divergences in 0..=max_d {
        for transitions in 0..=max_t {
            let (d, t) = (u64::from(divergences), u64::from(transitions));
            let reference = d >= 3 || (d > 0 && d * 100 >= t);
            assert_eq!(
                v06_schedule::v06_divergences_escalate(divergences, transitions),
                u32::from(reference),
                "divergences = {divergences}, transitions = {transitions}"
            );
        }
    }
}

#[test]
fn v06_checkers_contracts() {
    // v06_ir_pass_admit_structural
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 0, 1), 1);
    assert_eq!(
        v06_checkers::v06_ir_pass_admit_structural(u32::MAX, 0, u32::MAX),
        1
    );
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(0, 0, 1), 0);
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 1, 1), 0);
    assert_eq!(
        v06_checkers::v06_ir_pass_admit_structural(1, u32::MAX, 1),
        0
    );
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 0, 0), 0);

    // v06_cpr_color_conflict
    assert_eq!(v06_checkers::v06_cpr_color_conflict(1, 2, 5, 3, 3), 1);
    assert_eq!(v06_checkers::v06_cpr_color_conflict(1, 5, 2, 3, 3), 1);
    assert_eq!(v06_checkers::v06_cpr_color_conflict(0, 2, 5, 3, 3), 0);
    assert_eq!(v06_checkers::v06_cpr_color_conflict(1, 2, 2, 3, 3), 0);
    assert_eq!(v06_checkers::v06_cpr_color_conflict(1, 2, 5, 3, 4), 0);
    assert_eq!(
        v06_checkers::v06_cpr_color_conflict(u32::MAX, 0, u32::MAX, u32::MAX, u32::MAX),
        1
    );

    // v06_schur_block_dims_valid (including overflow/underflow boundaries)
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 7, 3, 4), 1);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(4, 0, 4, 4), 1);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 10, 0, 4), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 5, 5, 4), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(3, 0, 4, 10), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 6, 3, 4), 0);
    assert_eq!(
        v06_checkers::v06_schur_block_dims_valid(u32::MAX, 0, u32::MAX, u32::MAX),
        1
    );
    assert_eq!(
        v06_checkers::v06_schur_block_dims_valid(u32::MAX - 1, 0, u32::MAX, u32::MAX),
        0
    );

    // v06_output_contract_allows_rqmc
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(0), 0);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(1), 1);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(2), 0);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(u32::MAX), 0);

    // v06_sobol_digital_shift_xor (involution, identity, self-inverse, commutativity)
    for point in [0_u32, 1, 0x1234_5678, 0xDEAD_BEEF, u32::MAX] {
        assert_eq!(v06_checkers::v06_sobol_digital_shift_xor(point, 0), point);
        assert_eq!(v06_checkers::v06_sobol_digital_shift_xor(point, point), 0);
        for shift in [0_u32, 1, 0x5555_AAAA, 0xFFFF_0000, u32::MAX] {
            let shifted = v06_checkers::v06_sobol_digital_shift_xor(point, shift);
            assert_eq!(
                v06_checkers::v06_sobol_digital_shift_xor(shifted, shift),
                point
            );
            assert_eq!(
                shifted,
                v06_checkers::v06_sobol_digital_shift_xor(shift, point)
            );
        }
    }

    // v06_defensive_alpha_bps_valid
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(500, 100), 1);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(1, 1), 1);
    assert_eq!(
        v06_checkers::v06_defensive_alpha_bps_valid(10_000, 10_000),
        1
    );
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(100, 0), 0);
    assert_eq!(
        v06_checkers::v06_defensive_alpha_bps_valid(10_000, 10_001),
        0
    );
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(99, 100), 0);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(10_001, 100), 0);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(u32::MAX, 1), 0);
    assert_eq!(
        v06_checkers::v06_defensive_alpha_bps_valid(u32::MAX, u32::MAX),
        0
    );
}

#[test]
fn density_gate_kernels_match_contracts() {
    use v06_density_gate::{
        v06_audit_index, v06_audit_releases, v06_gate_affordable, v06_remaining_evals,
    };

    assert_eq!(v06_audit_releases(0, 0), 0);
    assert_eq!(v06_audit_releases(8, 8), 1);
    assert_eq!(v06_audit_releases(8, 7), 0);
    assert_eq!(v06_audit_releases(u64::MAX, u64::MAX), 1);

    for (audits, len) in [(1, 1), (1, 9), (7, 7), (7, 9), (16, 1000), (3, u64::MAX)] {
        let at: Vec<u64> = (0..audits)
            .map(|k| v06_audit_index(k, audits, len))
            .collect();
        assert!(at.is_sorted_by(|a, b| a < b), "{at:?}");
        assert_eq!(at.last(), Some(&(len - 1)));
        // No stretch of the chain is skipped.
        let longest = at.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        assert!(longest <= len.div_ceil(audits), "{at:?}");
    }
    assert_eq!(v06_audit_index(0, 0, 5), 0);
    assert_eq!(v06_audit_index(5, 5, 9), 0);
    assert_eq!(v06_audit_index(1, 5, 4), 0);

    assert_eq!(v06_gate_affordable(99, 10), 0);
    assert_eq!(v06_gate_affordable(100, 10), 1);
    assert_eq!(v06_gate_affordable(u64::MAX, u64::MAX), 0);
    assert_eq!(v06_remaining_evals(10, 3), 7);
    assert_eq!(v06_remaining_evals(3, 3), 0);
    assert_eq!(v06_remaining_evals(3, 10), 0);
}

#[test]
fn child_funnels_kernels_match_contracts() {
    use numenomics_kernels::child_funnels::{
        v06_child_fit_affordable, v06_child_funnels_admit, v06_child_funnels_worthwhile,
        v06_probe_evals,
    };
    let limit = 1 << 20;
    assert_eq!(v06_probe_evals(24, 244), 24 * 489);
    assert_eq!(v06_probe_evals(0, limit), 0);
    assert_eq!(v06_probe_evals(limit, limit), limit * (2 * limit + 1));
    for (points, directions) in [(limit + 1, 1), (1, limit + 1), (u64::MAX, u64::MAX)] {
        let cost = v06_probe_evals(points, directions);
        assert_eq!(cost, u64::MAX);
        assert_eq!(v06_child_fit_affordable(u64::MAX, cost), 0);
    }
    assert_eq!(v06_child_fit_affordable(40, 10), 1);
    assert_eq!(v06_child_fit_affordable(39, 10), 0);
    assert_eq!(v06_child_fit_affordable(0, 0), 1);

    assert_eq!(v06_child_funnels_admit(113, 244, 650, 325), 1);
    assert_eq!(v06_child_funnels_admit(113, 244, 650, 326), 0);
    assert_eq!(v06_child_funnels_admit(0, 244, 650, 1), 0);
    assert_eq!(v06_child_funnels_admit(244, 244, 650, 1), 0);
    assert_eq!(v06_child_funnels_admit(1, 2, u64::MAX, u64::MAX), 0);

    assert_eq!(v06_child_funnels_worthwhile(1, 1000), 1);
    assert_eq!(v06_child_funnels_worthwhile(1, 999), 0);
    assert_eq!(v06_child_funnels_worthwhile(4, 500), 1);
    assert_eq!(v06_child_funnels_worthwhile(4, 499), 0);
    assert_eq!(v06_child_funnels_worthwhile(limit, 0), 0);
    assert_eq!(v06_child_funnels_worthwhile(0, limit), 0);
    assert_eq!(v06_child_funnels_worthwhile(limit, limit), 1);
    assert_eq!(v06_child_funnels_worthwhile(limit + 1, limit), 0);
    assert_eq!(v06_child_funnels_worthwhile(limit, limit + 1), 0);
    assert_eq!(v06_child_funnels_worthwhile(u64::MAX, u64::MAX), 0);
}

/// The rule in integers that cannot wrap, over every combination of edge values.
#[test]
fn basin_evidence_excludes_contracts() {
    use numenomics_kernels::basin_evidence::basin_evidence_excludes;
    let edges = [
        0,
        1,
        2,
        14_999,
        15_000,
        15_001,
        20_000,
        u32::MAX - 1,
        u32::MAX,
    ];
    for gap in edges {
        for margin in edges {
            for threshold in edges {
                let exact = u64::from(gap) > u64::from(threshold) + u64::from(margin);
                assert_eq!(
                    basin_evidence_excludes(gap, margin, threshold),
                    u32::from(exact),
                    "gap={gap} margin={margin} threshold={threshold}"
                );
            }
        }
        // An unbounded error excludes nothing.
        assert_eq!(basin_evidence_excludes(gap, u32::MAX, 0), 0);
    }
    // A gap of 20 nats counts as more than 15 with an error of up to 5, exclusive.
    assert_eq!(basin_evidence_excludes(20_000, 4_999, 15_000), 1);
    assert_eq!(basin_evidence_excludes(20_000, 5_000, 15_000), 0);
}

#[test]
fn symmetry_choice_contracts() {
    use numenomics_kernels::coordinate_symmetry::symmetry_choice;
    let words = [
        0,
        1,
        0x5555_5555,
        0x5555_5556,
        0x7FFF_FFFF,
        0x8000_0000,
        0xAAAA_AAAA,
        0xAAAA_AAAB,
        u32::MAX - 1,
        u32::MAX,
    ];
    for n in [0, 1, 2, 3, 7, 48, 65_537, 1 << 31, u32::MAX] {
        for word in words {
            let k = symmetry_choice(word, n);
            assert_eq!(u128::from(k), (u128::from(word) * u128::from(n)) >> 32);
            assert!(k < n || n == 0, "word={word} n={n}");
        }
        // The words that choose an index form a range whose length is right up to one word.
        let first = |k: u64| (k << 32).div_ceil(u64::from(n));
        for k in [0, n / 2, n.saturating_sub(1)].map(u64::from) {
            if n == 0 {
                continue;
            }
            let (start, end) = (first(k), first(k + 1));
            let share = (1u64 << 32) / u64::from(n);
            assert!(end - start == share || end - start == share + 1);
            assert_eq!(
                u64::from(symmetry_choice(u32::try_from(start).unwrap(), n)),
                k
            );
            assert_eq!(
                u64::from(symmetry_choice(u32::try_from(end - 1).unwrap(), n)),
                k
            );
        }
    }
    assert_eq!(symmetry_choice(u32::MAX, 0), 0);
}

#[test]
fn heavy_tail_routing_and_provenance_contracts() {
    use numenomics_kernels::heavy_tail::{
        heavy_tail_route, radial_doubling_is_tail, tail_geometry_is_laplace,
    };

    // radial_doubling_is_tail: boundary, lower-bound (s2 >= s1), and saturation checks
    assert_eq!(radial_doubling_is_tail(0, 100, 1000), 0);
    assert_eq!(radial_doubling_is_tail(100, 0, 1000), 0);
    assert_eq!(radial_doubling_is_tail(100, 100, 0), 0);
    assert_eq!(radial_doubling_is_tail(u32::MAX, 1, u32::MAX), 0);
    assert_eq!(radial_doubling_is_tail(100, u32::MAX, u32::MAX), 0);
    assert_eq!(radial_doubling_is_tail(u32::MAX - 1, u32::MAX - 1, 1000), 1);
    assert_eq!(radial_doubling_is_tail(u32::MAX - 1, u32::MAX - 1, 999), 0);
    assert_eq!(
        radial_doubling_is_tail(u32::MAX - 1, u32::MAX - 1, u32::MAX),
        1
    );
    // Decreasing radial score (s2 < s1) must be rejected (mode interference guard)
    assert_eq!(radial_doubling_is_tail(1000, 500, 500), 0);
    assert_eq!(radial_doubling_is_tail(1000, 999, 2000), 0);
    assert_eq!(radial_doubling_is_tail(1000, 1000, 1000), 1);
    assert_eq!(radial_doubling_is_tail(1000, 1500, 1500), 1);
    assert_eq!(radial_doubling_is_tail(1000, 1501, 1500), 0);

    // Exhaustive small grid + edge values for radial_doubling_is_tail
    let vals = [0_u32, 1, 2, 5, 10, 1000, u32::MAX - 1, u32::MAX];
    for s1 in vals {
        for s2 in vals {
            for r in vals {
                let exact = s1 > 0
                    && s2 >= s1
                    && s1 < u32::MAX
                    && s2 < u32::MAX
                    && r > 0
                    && u128::from(s2) * 1000 <= u128::from(s1) * u128::from(r);
                assert_eq!(
                    radial_doubling_is_tail(s1, s2, r),
                    u32::from(exact),
                    "s1={s1} s2={s2} r={r}"
                );
            }
        }
    }
    // Antitone in s2 for s2 >= s1, non-saturated inputs
    let max_s = if cfg!(miri) { 12 } else { 32 };
    for s1 in 1..=max_s {
        for r in [1_u32, 500, 1000, 1500, 2500] {
            for s2 in s1..max_s {
                assert!(
                    radial_doubling_is_tail(s1, s2 + 1, r) <= radial_doubling_is_tail(s1, s2, r),
                    "antitone violated: s1={s1} s2={s2} r={r}"
                );
            }
        }
    }

    // heavy_tail_route: exhaustive edge grid
    let route_vals = [0_u32, 1, 2, 5, u32::MAX];
    for hits in route_vals {
        for valid in route_vals {
            for needed in route_vals {
                for exhausted in [0_u32, 1, 2, u32::MAX] {
                    let exact = exhausted == 0 && needed > 0 && hits <= valid && hits >= needed;
                    assert_eq!(
                        heavy_tail_route(hits, valid, needed, exhausted),
                        u32::from(exact),
                        "hits={hits} valid={valid} needed={needed} exhausted={exhausted}"
                    );
                }
            }
        }
    }

    // tail_geometry_is_laplace: strict binary provenance gate
    for has_laplace in [0_u32, 1, 2, u32::MAX] {
        for factor_valid in [0_u32, 1, 2, u32::MAX] {
            let exact = has_laplace == 1 && factor_valid == 1;
            assert_eq!(
                tail_geometry_is_laplace(has_laplace, factor_valid),
                u32::from(exact),
                "has_laplace={has_laplace} factor_valid={factor_valid}"
            );
        }
    }
}

#[test]
fn heavy_tail_imh_rescue_thin_and_anneal_contracts() {
    use numenomics_kernels::heavy_tail::{anneal_stage, frozen_thin, imh_admit, rescue_due};

    // imh_admit: exhaustive edge grid
    let imh_vals = [0_u32, 1, 5, 10, u32::MAX];
    let thr_vals = [0_u32, 1, 250, 500, 1000, 1001, u32::MAX];
    for accepts in imh_vals {
        for trials in imh_vals {
            for min_trials in [0_u32, 1, 5, u32::MAX] {
                for thr_milli in thr_vals {
                    for exhausted in [0_u32, 1, u32::MAX] {
                        let exact = exhausted == 0
                            && min_trials > 0
                            && trials >= min_trials
                            && accepts <= trials
                            && thr_milli <= 1000
                            && u128::from(accepts) * 1000
                                >= u128::from(trials) * u128::from(thr_milli);
                        assert_eq!(
                            imh_admit(accepts, trials, min_trials, thr_milli, exhausted),
                            u32::from(exact),
                            "accepts={accepts} trials={trials} min={min_trials} thr={thr_milli} exh={exhausted}"
                        );
                    }
                }
            }
        }
    }

    // rescue_due: fixed-period schedule including period == 0 and u32::MAX
    for step in [0_u32, 1, 2, 5, 10, u32::MAX - 1, u32::MAX] {
        assert_eq!(rescue_due(step, 0), 0);
        assert_eq!(rescue_due(step, 1), 1);
        for period in [2_u32, 3, 5, 10, u32::MAX] {
            assert_eq!(
                rescue_due(step, period),
                u32::from(step % period == 0),
                "step={step} period={period}"
            );
        }
    }

    // frozen_thin: overflow-safe exact floor division against u128 reference
    let thin_vals = [0_u32, 1, 2, 4, 16, 100, 65_535, u32::MAX];
    for remaining in thin_vals {
        for chains in [0_u32, 1, 2, 8, u32::MAX] {
            for draws in [0_u32, 1, 2, 10, u32::MAX] {
                for cost in [0_u32, 1, 2, 5, u32::MAX] {
                    let denom = u128::from(chains) * u128::from(draws) * u128::from(cost);
                    let expected = u128::from(remaining)
                        .checked_div(denom)
                        .map_or(0_u32, |q| u32::try_from(q).unwrap());
                    let got = frozen_thin(remaining, chains, draws, cost);
                    assert_eq!(
                        got, expected,
                        "rem={remaining} chains={chains} draws={draws} cost={cost}"
                    );
                    if got > 0 {
                        assert!(u128::from(got) * denom <= u128::from(remaining));
                        assert!((u128::from(got) + 1) * denom > u128::from(remaining));
                    }
                }
            }
        }
    }

    // anneal_stage: bounded, monotone, reaches m on final full interval, 0 on zero args
    for step in [0_u32, 1, 10, u32::MAX] {
        assert_eq!(anneal_stage(step, 0, 100), 0);
        assert_eq!(anneal_stage(step, 10, 0), 0);
        assert_eq!(anneal_stage(step, 0, 0), 0);
    }
    let stage_vals = [0_u32, 1, 2, 3, 4, 7, 8, 10, 25, 100, u32::MAX - 1, u32::MAX];
    for t_int in [1_u32, 2, 3, 10, 25, u32::MAX] {
        for t_max in stage_vals {
            let m = (t_max / t_int).saturating_sub(1);
            let mut prev = 0_u32;
            for step in stage_vals {
                let s = anneal_stage(step, t_int, t_max);
                assert!(
                    s <= m,
                    "step={step} t_int={t_int} t_max={t_max} s={s} m={m}"
                );
                assert!(s >= prev, "not monotone: step={step} prev={prev} s={s}");
                let expected = (step / t_int).min(m);
                assert_eq!(s, expected);
                prev = s;
            }
            // Reaches m on the final full interval when t_max >= t_int.
            if t_max >= t_int {
                assert_eq!(anneal_stage(m * t_int, t_int, t_max), m);
            }
        }
    }
}

#[test]
fn coordinate_symmetry_gate_contracts() {
    use numenomics_kernels::coordinate_symmetry::{
        imh_before_symmetry_gate, symmetrize_metric_use_dense,
    };

    // Only exact (0, 0, 1, 0, 1, 1) enables IMH-before-symmetry.
    assert_eq!(imh_before_symmetry_gate(0, 0, 1, 0, 1, 1), 1);
    for bad in [
        [1, 0, 1, 0, 1, 1],
        [0, 1, 1, 0, 1, 1],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 2, 0, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 1, 0, 0, 1],
        [0, 0, 1, 0, 2, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1, u32::MAX],
        [u32::MAX, 0, 1, 0, 1, 1],
    ] {
        assert_eq!(
            imh_before_symmetry_gate(bad[0], bad[1], bad[2], bad[3], bad[4], bad[5]),
            0,
            "must block IMH-before-symmetry on {bad:?}"
        );
    }

    // Dense Reynolds projection requires allow_dense == 1, metric_has_dense == 1, 2 <= dim <= max_dense_dim.
    for ad in [0_u32, 1, 2, u32::MAX] {
        for hd in [0_u32, 1, 2, u32::MAX] {
            for dim in [0_u32, 1, 2, 20, 100, 101, u32::MAX] {
                for max_d in [0_u32, 1, 2, 100, u32::MAX] {
                    let expected = u32::from(ad == 1 && hd == 1 && dim >= 2 && dim <= max_d);
                    assert_eq!(
                        symmetrize_metric_use_dense(ad, hd, dim, max_d),
                        expected,
                        "ad={ad} hd={hd} dim={dim} max_d={max_d}"
                    );
                }
            }
        }
    }
}

#[test]
fn v08_envelope_gates_exact_and_overflow_free() {
    use numenomics_kernels::v08_envelope::{
        v06_cond_gauss_affordable, v06_row_exact_hessian_affordable,
    };

    // v06_row_exact_hessian_affordable: exact equivalence to
    // `1 <= dim <= max_dim && 2 * dim + 128 <= warm_left` over u128, including u64::MAX edges.
    let dims = [
        0_u64,
        1,
        2,
        64,
        256,
        257,
        512,
        1024,
        1025,
        u64::MAX / 2,
        u64::MAX,
    ];
    let warms = [
        0_u64,
        127,
        128,
        129,
        130,
        640,
        641,
        642,
        1152,
        2175,
        2176,
        u64::MAX - 1,
        u64::MAX,
    ];
    let max_dims = [0_u64, 1, 256, 1024, u64::MAX];
    for &dim in &dims {
        for &warm in &warms {
            for &max_dim in &max_dims {
                let expected = u32::from(
                    dim >= 1 && dim <= max_dim && u128::from(dim) * 2 + 128 <= u128::from(warm),
                );
                assert_eq!(
                    v06_row_exact_hessian_affordable(dim, warm, max_dim),
                    expected,
                    "dim={dim} warm={warm} max_dim={max_dim}"
                );
            }
        }
    }

    // v06_cond_gauss_affordable: exact equivalence to
    // `2 <= dim <= 256 && 80 + 6 * dim <= warm_left / 4` over u128, including u64::MAX edges.
    let cg_dims = [0_u64, 1, 2, 3, 64, 65, 150, 256, 257, u64::MAX];
    let cg_warms = [
        0_u64,
        367,
        368,
        371,
        372,
        1855,
        1856,
        3919,
        3920,
        6463,
        6464,
        u64::MAX - 3,
        u64::MAX,
    ];
    for &dim in &cg_dims {
        for &warm in &cg_warms {
            let expected = u32::from(
                (2..=256).contains(&dim) && 80 + 6 * u128::from(dim) <= u128::from(warm / 4),
            );
            assert_eq!(
                v06_cond_gauss_affordable(dim, warm),
                expected,
                "dim={dim} warm={warm}"
            );
        }
    }
}

/// The split of a budget between search and kernel over every combination of edge values, in
/// integers that cannot wrap.
#[test]
fn warmup_split_contracts() {
    use numenomics_kernels::warmup_split::{v06_kernel_warmup_share, v06_search_share};
    let edges = [
        0,
        1,
        4,
        5,
        9,
        10,
        9_000_000,
        30_000_000,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    for left in edges {
        let floor = |left: u64| u128::from(left / 5) * 2;
        for window in edges {
            let most = v06_search_share(window, left);
            assert!(most <= window && u128::from(most) + floor(left) <= u128::from(left));
            for spent in [0, most / 2, most] {
                let rest = left - spent;
                let kernel = v06_kernel_warmup_share(window - spent, rest);
                assert!(kernel <= rest && u128::from(kernel) >= floor(rest));
                assert!(kernel >= (window - spent).min(rest));
            }
        }
    }
    // A search that used up the 9 s of warmup in a run of 30 s leaves the kernel 8.4 s.
    assert_eq!(v06_search_share(9_000_000, 30_000_000), 9_000_000);
    assert_eq!(v06_kernel_warmup_share(0, 21_000_000), 8_400_000);
}

#[test]
fn midpoint_uniform23_numerator_contracts() {
    use numenomics_kernels::soa_index::midpoint_uniform23_numerator;
    let edges = [
        0_u32,
        1,
        511,
        512,
        513,
        1023,
        1024,
        (1 << 23) - 1,
        u32::MAX / 2,
        u32::MAX - 512,
        u32::MAX - 511,
        u32::MAX - 1,
        u32::MAX,
    ];
    for w in edges {
        let num = midpoint_uniform23_numerator(w);
        assert_eq!(num, (w >> 9) * 2 + 1, "w={w}");
        assert!((1..(1 << 24)).contains(&num), "w={w} num={num}");
        assert_eq!(num % 2, 1, "w={w} num={num}");
        #[allow(clippy::cast_precision_loss)]
        let u = (num as f32) * (1.0_f32 / 16_777_216.0_f32);
        assert!(u > 0.0_f32 && u < 1.0_f32, "w={w} u={u}");
    }
    assert_eq!(midpoint_uniform23_numerator(0), 1);
    assert_eq!(midpoint_uniform23_numerator(u32::MAX), (1 << 24) - 1);
}

/// `EXC-01` + `ORD-02`: explicit domain-boundary rejection, saturation, and determinism contracts
/// across `v06_density_gate`, `v06_checkers`, `basin_evidence`, `coordinate_symmetry`, and
/// `child_funnels` (including `0`, `u32::MAX`, `u64::MAX`, `i64::MIN`/`MAX`, and invalid tags).
#[test]
fn exc01_ord02_kernel_domain_boundary_and_determinism_contracts() {
    use numenomics_kernels::{basin_evidence, child_funnels, coordinate_symmetry, heavy_tail};

    // v06_density_gate: zero compared or confirmed != compared (including confirmed > compared)
    // must NEVER release draws.
    assert_eq!(v06_density_gate::v06_audit_releases(0, 0), 0);
    assert_eq!(v06_density_gate::v06_audit_releases(0, 1), 0);
    assert_eq!(v06_density_gate::v06_audit_releases(10, 9), 0);
    assert_eq!(v06_density_gate::v06_audit_releases(10, 11), 0);
    assert_eq!(v06_density_gate::v06_audit_releases(u64::MAX, u64::MAX), 1);
    assert_eq!(
        v06_density_gate::v06_audit_releases(u64::MAX, u64::MAX - 1),
        0
    );

    // v06_audit_index: out-of-domain inputs return 0 cleanly without wrap or divide-by-zero.
    assert_eq!(v06_density_gate::v06_audit_index(0, 0, 0), 0);
    assert_eq!(v06_density_gate::v06_audit_index(0, 0, 100), 0);
    assert_eq!(v06_density_gate::v06_audit_index(5, 5, 100), 0);
    assert_eq!(v06_density_gate::v06_audit_index(0, 101, 100), 0);
    assert_eq!(
        v06_density_gate::v06_audit_index(u64::MAX, u64::MAX, u64::MAX),
        0
    );
    // Strict monotonicity and endpoint coverage for valid domain.
    for (audits, len) in [(1_u64, 1_u64), (1, 17), (16, 16), (16, 100), (16, 1000)] {
        let mut prev = None;
        for k in 0..audits {
            let pos = v06_density_gate::v06_audit_index(k, audits, len);
            assert!(pos < len, "k={k} audits={audits} len={len} pos={pos}");
            if let Some(p) = prev {
                assert!(pos > p, "non-strictly-increasing audit index");
            }
            prev = Some(pos);
        }
        assert_eq!(prev, Some(len - 1), "must always include the last draw");
    }

    // v06_gate_affordable & v06_remaining_evals saturation edges.
    assert_eq!(v06_density_gate::v06_gate_affordable(0, 0), 1);
    assert_eq!(v06_density_gate::v06_gate_affordable(0, 1), 0);
    assert_eq!(v06_density_gate::v06_gate_affordable(9, 1), 0);
    assert_eq!(v06_density_gate::v06_gate_affordable(10, 1), 1);
    assert_eq!(v06_density_gate::v06_gate_affordable(u64::MAX, u64::MAX), 0);
    assert_eq!(v06_density_gate::v06_remaining_evals(0, 0), 0);
    assert_eq!(v06_density_gate::v06_remaining_evals(10, 11), 0);
    assert_eq!(v06_density_gate::v06_remaining_evals(10, u64::MAX), 0);

    // v06_checkers: reject every out-of-domain tag / dimension / conflict.
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 0, 1), 1);
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(0, 0, 1), 0);
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 1, 1), 0);
    assert_eq!(v06_checkers::v06_ir_pass_admit_structural(1, 0, 0), 0);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(0), 0);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(1), 1);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(2), 0);
    assert_eq!(v06_checkers::v06_output_contract_allows_rqmc(u32::MAX), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 10, 0, 10), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 0, 11, 20), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 5, 5, 4), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 4, 5, 5), 0);
    assert_eq!(v06_checkers::v06_schur_block_dims_valid(10, 5, 5, 5), 1);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(0, 0), 0);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(10_001, 1), 0);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(50, 100), 0);
    assert_eq!(v06_checkers::v06_defensive_alpha_bps_valid(100, 100), 1);

    // coordinate_symmetry: zero modulus returns 0; non-zero stays strictly in [0, n).
    assert_eq!(coordinate_symmetry::symmetry_choice(u32::MAX, 0), 0);
    for n in [1_u32, 2, 3, 7, 16, u32::MAX] {
        for w in [0_u32, 1, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
            let idx = coordinate_symmetry::symmetry_choice(w, n);
            assert!(idx < n, "w={w} n={n} idx={idx}");
            assert_eq!(idx, coordinate_symmetry::symmetry_choice(w, n));
        }
    }

    // basin_evidence: saturated u32 edges never wrap or falsely exclude.
    assert_eq!(basin_evidence::basin_evidence_excludes(0, 0, 0), 0);
    assert_eq!(
        basin_evidence::basin_evidence_excludes(u32::MAX, u32::MAX, 0),
        0
    );
    assert_eq!(
        basin_evidence::basin_evidence_excludes(u32::MAX, 0, u32::MAX),
        0
    );
    assert_eq!(
        basin_evidence::basin_evidence_excludes(u32::MAX, u32::MAX - 1, 0),
        1
    );

    // child_funnels: zero children/drivers never installs transport; > 2^20 saturates safely.
    assert_eq!(child_funnels::v06_child_funnels_admit(0, 4, 100, 10), 0);
    assert_eq!(child_funnels::v06_child_funnels_admit(4, 4, 100, 10), 0);
    assert_eq!(child_funnels::v06_child_funnels_admit(2, 4, 100, 51), 0);
    assert_eq!(child_funnels::v06_child_funnels_admit(2, 4, 100, 50), 1);
    assert_eq!(child_funnels::v06_probe_evals(u64::MAX, 1), u64::MAX);
    assert_eq!(child_funnels::v06_probe_evals(1, u64::MAX), u64::MAX);
    assert_eq!(
        child_funnels::v06_child_funnels_worthwhile(u64::MAX, 1000),
        0
    );

    // heavy_tail: invalid provenance / saturated scores / zero period never misfire.
    assert_eq!(heavy_tail::tail_geometry_is_laplace(0, 1), 0);
    assert_eq!(heavy_tail::tail_geometry_is_laplace(1, 0), 0);
    assert_eq!(heavy_tail::tail_geometry_is_laplace(1, 1), 1);
    assert_eq!(heavy_tail::tail_geometry_is_laplace(2, 1), 0);
    assert_eq!(heavy_tail::tail_geometry_is_laplace(u32::MAX, 1), 0);
    assert_eq!(heavy_tail::radial_doubling_is_tail(0, 10, 2000), 0);
    assert_eq!(
        heavy_tail::radial_doubling_is_tail(u32::MAX, u32::MAX, 2000),
        0
    );
    assert_eq!(heavy_tail::imh_admit(10, 9, 1, 500, 0), 0);
    assert_eq!(heavy_tail::imh_admit(5, 10, 1, 1001, 0), 0);
}

#[test]
fn v09_sparse_gaussian_kernel_contracts() {
    use numenomics_kernels::v09_sparse_gaussian::{
        v09_arrowhead_blocks_disjoint, v09_banded_lower_slot_valid, v09_csc_col_span_valid,
        v09_etree_parent_acyclic, v09_takahashi_offdiag_valid,
    };

    // 1. Elimination-tree parent acyclicity (`parent == dim` encodes root).
    assert_eq!(v09_etree_parent_acyclic(0, 0, 0), 0);
    assert_eq!(v09_etree_parent_acyclic(0, 0, 4), 0); // self-loop rejected
    assert_eq!(v09_etree_parent_acyclic(2, 1, 4), 0); // back-edge rejected
    assert_eq!(v09_etree_parent_acyclic(2, 5, 4), 0); // parent > dim rejected
    assert_eq!(v09_etree_parent_acyclic(4, 4, 4), 0); // col == dim rejected
    assert_eq!(v09_etree_parent_acyclic(0, 1, 4), 1);
    assert_eq!(v09_etree_parent_acyclic(3, 4, 4), 1); // root sentinel
    assert_eq!(
        v09_etree_parent_acyclic(u32::MAX - 1, u32::MAX, u32::MAX),
        1
    );
    assert_eq!(v09_etree_parent_acyclic(u32::MAX, u32::MAX, u32::MAX), 0);

    // 2. CSC/CSR column-pointer span monotonicity & non-empty diagonal pivot.
    assert_eq!(v09_csc_col_span_valid(0, 0, 0), 0);
    assert_eq!(v09_csc_col_span_valid(3, 3, 10), 0); // empty column rejected
    assert_eq!(v09_csc_col_span_valid(5, 4, 10), 0); // non-monotone rejected
    assert_eq!(v09_csc_col_span_valid(0, 11, 10), 0); // out-of-bounds rejected
    assert_eq!(v09_csc_col_span_valid(0, 1, 10), 1);
    assert_eq!(v09_csc_col_span_valid(9, 10, 10), 1);
    assert_eq!(v09_csc_col_span_valid(u32::MAX - 1, u32::MAX, u32::MAX), 1);
    assert_eq!(v09_csc_col_span_valid(u32::MAX, u32::MAX, u32::MAX), 0);

    // 3. Arrowhead leaf/hub partition & disjointness.
    assert_eq!(v09_arrowhead_blocks_disjoint(0, 4, 4, 64), 0);
    assert_eq!(v09_arrowhead_blocks_disjoint(4, 0, 4, 64), 0);
    assert_eq!(v09_arrowhead_blocks_disjoint(10, 65, 75, 64), 0);
    assert_eq!(v09_arrowhead_blocks_disjoint(10, 5, 16, 64), 0);
    assert_eq!(v09_arrowhead_blocks_disjoint(10, 5, 15, 64), 1);
    assert_eq!(
        v09_arrowhead_blocks_disjoint(u32::MAX - 4, 4, u32::MAX, 64),
        1
    );
    assert_eq!(v09_arrowhead_blocks_disjoint(u32::MAX, 1, u32::MAX, 64), 0);

    // 4. Lower-triangular banded / tridiagonal slot validator (overflow-free).
    assert_eq!(v09_banded_lower_slot_valid(0, 0, 0, 1), 0);
    assert_eq!(v09_banded_lower_slot_valid(0, 1, 4, 1), 0); // upper triangle rejected
    assert_eq!(v09_banded_lower_slot_valid(2, 0, 4, 1), 0); // outside tridiagonal band
    assert_eq!(v09_banded_lower_slot_valid(4, 3, 4, 1), 0); // row == dim
    assert_eq!(v09_banded_lower_slot_valid(0, 0, 4, 0), 1); // diagonal band=0
    assert_eq!(v09_banded_lower_slot_valid(1, 0, 4, 0), 0);
    assert_eq!(v09_banded_lower_slot_valid(1, 0, 4, 1), 1); // tridiagonal subdiag
    assert_eq!(
        v09_banded_lower_slot_valid(u32::MAX - 1, u32::MAX - 2, u32::MAX, u32::MAX),
        1
    );

    // 5. Takahashi reverse-order selected-inverse off-diagonal dependency & bounds.
    assert_eq!(v09_takahashi_offdiag_valid(2, 2, 5, 3, 5, 10), 0); // diagonal k==j rejected
    assert_eq!(v09_takahashi_offdiag_valid(3, 2, 5, 3, 5, 10), 0); // reverse order violated
    assert_eq!(v09_takahashi_offdiag_valid(2, 5, 5, 3, 5, 10), 0); // k == dim rejected
    assert_eq!(v09_takahashi_offdiag_valid(2, 4, 5, 5, 5, 10), 0); // slot == col_end rejected
    assert_eq!(v09_takahashi_offdiag_valid(2, 4, 5, 4, 11, 10), 0); // col_end > nnz rejected
    assert_eq!(v09_takahashi_offdiag_valid(2, 4, 5, 4, 5, 10), 1);
    assert_eq!(
        v09_takahashi_offdiag_valid(0, u32::MAX - 1, u32::MAX, u32::MAX - 1, u32::MAX, u32::MAX),
        1
    );
}
