//! Direct contract and Miri tests across all 21 functions in `numenomics_kernels`.

use numenomics_kernels::{cascade, pfn, philox, slot_pool, soa_index, stage, walnuts};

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
