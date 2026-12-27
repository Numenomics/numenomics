//! Comprehensive correctness, parity, and bad-condition tests for Win #12:
//! - Bit-exact AVX2 8-block `Philox-4x32-10` parity across counter wraps, keys, and `PhaseDomain`s
//! - `Substream::fill_normal_f64` parity across edge lengths, `spare_normal`, and `buf_idx` states
//! - `vmath::ln` and `vmath::tanh` extreme/special values at every lane position
//! - `simd::upper_tri_matvec2` / `upper_tri_matvec3` parity across edge matrix sizes
//! - `simd::vzeroupper` idempotence and safety

#![allow(clippy::cast_precision_loss)]

use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::{simd, vmath};

#[test]
fn philox_block_x8_bit_exact_across_wraps_keys_and_domains() {
    let base_lanes: &[u32] = &[
        0,
        1,
        7,
        8,
        0x7FFF_FFFC,
        u32::MAX - 8,
        u32::MAX - 7,
        u32::MAX - 4,
        u32::MAX - 3,
        u32::MAX - 1,
        u32::MAX,
    ];
    let keys: &[[u32; 2]] = &[
        [0, 0],
        [u32::MAX, u32::MAX],
        [0xAAAA_AAAA, 0x5555_5555],
        [0x1234_5678, 0x9ABC_DEF0],
    ];
    let domains = [
        PhaseDomain::Pilot,
        PhaseDomain::Production,
        PhaseDomain::Resampling,
        PhaseDomain::CoupledPair,
        PhaseDomain::StanModelConstruction,
        PhaseDomain::StanGeneratedQuantities,
    ];

    for &lane in base_lanes {
        for &key in keys {
            for &(step_lo, step_hi, chain_id) in &[
                (0_u32, 0_u32, 0_u32),
                (u32::MAX, u32::MAX, u32::MAX),
                (0xDEAD_BEEF, 0xCAFE_BABE, 42),
            ] {
                let got = Philox4x32::block_x8([lane, step_lo, step_hi, chain_id], key);
                for (j, got_block) in got.iter().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let ctr = [lane.wrapping_add(j as u32), step_lo, step_hi, chain_id];
                    let want = Philox4x32::block(ctr, key);
                    assert_eq!(
                        *got_block, want,
                        "mismatch at lane={lane:#x}, j={j}, key={key:#x?}"
                    );
                }
            }
        }
    }

    // All PhaseDomains with derived phase keys across wrap boundary.
    for domain in domains {
        for root_seed in [0_u64, 42, u64::MAX] {
            let key = Philox4x32::derive_phase_key(root_seed, domain);
            for &lane in &[0_u32, u32::MAX - 3, u32::MAX] {
                let got = Philox4x32::block_x8([lane, 17, 3, domain.as_u32()], key);
                for (j, got_block) in got.iter().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let ctr = [lane.wrapping_add(j as u32), 17, 3, domain.as_u32()];
                    assert_eq!(*got_block, Philox4x32::block(ctr, key));
                }
            }
        }
    }
}

fn verify_fill_normal_parity(mut s_vec: Substream, mut s_ref: Substream, len: usize, label: &str) {
    let mut got = vec![0.0_f64; len];
    s_vec.fill_normal_f64(&mut got);

    let mut want = vec![0.0_f64; len];
    for x in &mut want {
        *x = s_ref.normal_f64();
    }

    let mut max_diff = 0.0_f64;
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(g.is_finite(), "{label} len={len} idx={i}: non-finite {g}");
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
        }
        assert!(
            d < 5e-15,
            "{label} len={len} idx={i}: got={g:.17e} want={w:.17e} diff={d:.3e}"
        );
    }

    // Subsequent normal draws (tests `spare_normal` cache continuity too).
    for k in 0..4 {
        let g = s_vec.normal_f64();
        let w = s_ref.normal_f64();
        let d = (g - w).abs();
        assert!(
            d < 5e-15,
            "{label} len={len} follow-up normal[{k}]: got={g:.17e} want={w:.17e} diff={d:.3e}"
        );
    }

    // Subsequent raw `next_u32()` stream MUST be 100% bit-identical.
    for k in 0..16 {
        assert_eq!(
            s_vec.next_u32(),
            s_ref.next_u32(),
            "{label} len={len} follow-up next_u32[{k}] mismatch"
        );
    }
    let _ = max_diff;
}

#[test]
fn fill_normal_f64_edge_lengths_and_state_interactions() {
    let lengths = [
        0_usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 1000,
    ];

    for &len in &lengths {
        // 1. Fresh aligned substream (`buf_idx == 4`, `spare_normal == None`).
        let s = Substream::new(123_456, PhaseDomain::Production, 7, 99);
        verify_fill_normal_parity(s.clone(), s, len, "fresh");

        // 2. Prior `normal_f64()` leaving `spare_normal == Some(_)` and `buf_idx == 4`.
        let mut s_spare = Substream::new(777, PhaseDomain::Pilot, 3, 11);
        let _ = s_spare.normal_f64();
        verify_fill_normal_parity(s_spare.clone(), s_spare, len, "after_normal");

        // 3. Prior `uniform_f64()` leaving `buf_idx == 2` and `spare_normal == None`.
        let mut s_unif = Substream::new(888, PhaseDomain::Resampling, 2, 5);
        let _ = s_unif.uniform_f64();
        verify_fill_normal_parity(s_unif.clone(), s_unif, len, "after_uniform");

        // 4. Prior `next_u32()` leaving `buf_idx in {1, 2, 3}`.
        for pre_u32 in 1..=3 {
            let mut s_u = Substream::new(999, PhaseDomain::CoupledPair, pre_u32, 0);
            for _ in 0..pre_u32 {
                let _ = s_u.next_u32();
            }
            verify_fill_normal_parity(s_u.clone(), s_u, len, &format!("after_{pre_u32}_next_u32"));
        }

        // 5. Prior `next_u32()` AND `normal_f64()` leaving both `buf_idx == 1` and `spare_normal == Some(_)`.
        let mut s_both = Substream::new(4242, PhaseDomain::Production, 1, 1);
        let _ = s_both.next_u32();
        let _ = s_both.normal_f64();
        verify_fill_normal_parity(s_both.clone(), s_both, len, "after_u32_and_normal");
    }
}

#[test]
fn vmath_ln_extreme_and_mixed_lane_inputs() {
    let specials = [
        1e-315_f64,
        f64::MIN_POSITIVE / 16.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        0.0,
        -0.0,
        -1.0,
        -f64::MIN_POSITIVE,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
    ];

    // Place each special value at every lane index 0..8 inside a normal 16-element slice,
    // plus a tail position.
    for &sp in &specials {
        for lane in 0..=8 {
            let mut xs = vec![1.5_f64; 17];
            xs[lane] = sp;
            xs[16] = sp;
            let mut out = vec![0.0_f64; xs.len()];
            vmath::ln(&xs, &mut out);
            for (i, (&x, &got)) in xs.iter().zip(&out).enumerate() {
                let want = x.ln();
                if want.is_nan() {
                    assert!(got.is_nan(), "ln({x:?}) at lane={lane} idx={i}: got {got}");
                } else if want.is_infinite() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "ln({x:?}) at lane={lane} idx={i}: got {got} want {want}"
                    );
                } else {
                    assert!(
                        (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                        "ln({x:e}) at lane={lane} idx={i}: got {got:e} want {want:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn vmath_tanh_extreme_and_mixed_lane_inputs() {
    let specials = [
        0.0_f64,
        -0.0,
        1e-12,
        -1e-12,
        1e-315,
        -1e-315,
        0.249,
        -0.249,
        0.25,
        -0.25,
        0.251,
        -0.251,
        100.0,
        -100.0,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    // Test every special value embedded inside a `|x| >= 0.25` vector at every lane 0..8 + tail.
    for &sp in &specials {
        for lane in 0..=8 {
            let mut xs = vec![1.25_f64; 17];
            for (k, v) in xs.iter_mut().enumerate() {
                if k % 2 == 1 {
                    *v = -1.25;
                }
            }
            xs[lane] = sp;
            xs[16] = sp;
            let mut out = vec![0.0_f64; xs.len()];
            vmath::tanh(&xs, &mut out);
            for (i, (&x, &got)) in xs.iter().zip(&out).enumerate() {
                let want = x.tanh();
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "tanh({x:?}) at lane={lane} idx={i}: got {got}"
                    );
                } else {
                    assert_eq!(
                        got.is_sign_negative(),
                        want.is_sign_negative(),
                        "tanh({x:?}) sign mismatch at lane={lane} idx={i}: got {got} want {want}"
                    );
                    assert!(
                        (got - want).abs() <= 1e-14 * want.abs().max(1e-300),
                        "tanh({x:e}) at lane={lane} idx={i}: got {got:e} want {want:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn upper_tri_matvec2_and_3_match_scalar_across_sizes() {
    for n in [0_usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 64] {
        let mut u = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                u[i * n + j] = ((i * 11 + j * 17 + 1) as f64 * 0.07).sin();
            }
        }
        let x0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13 + 0.1).cos()).collect();
        let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.29 - 0.2).sin()).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.43 + 0.3).cos()).collect();

        let mut y0 = vec![0.0; n];
        let mut y1 = vec![0.0; n];
        simd::upper_tri_matvec2(&u, n, &x0, &x1, &mut y0, &mut y1);

        let mut z0 = vec![0.0; n];
        let mut z1 = vec![0.0; n];
        let mut z2 = vec![0.0; n];
        simd::upper_tri_matvec3(&u, n, &x0, &x1, &x2, &mut z0, &mut z1, &mut z2);

        for i in 0..n {
            let e0: f64 = (i..n).map(|j| u[i * n + j] * x0[j]).sum();
            let e1: f64 = (i..n).map(|j| u[i * n + j] * x1[j]).sum();
            let e2: f64 = (i..n).map(|j| u[i * n + j] * x2[j]).sum();
            assert!((y0[i] - e0).abs() < 1e-12, "mv2 y0 n={n} i={i}");
            assert!((y1[i] - e1).abs() < 1e-12, "mv2 y1 n={n} i={i}");
            assert!((z0[i] - e0).abs() < 1e-12, "mv3 z0 n={n} i={i}");
            assert!((z1[i] - e1).abs() < 1e-12, "mv3 z1 n={n} i={i}");
            assert!((z2[i] - e2).abs() < 1e-12, "mv3 z2 n={n} i={i}");
        }
    }
}

#[test]
fn vzeroupper_is_safe_and_idempotent() {
    for _ in 0..64 {
        simd::vzeroupper();
    }
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let b = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    let d1 = simd::dot(&a, &b);
    simd::vzeroupper();
    let d2 = simd::dot(&a, &b);
    assert_eq!(d1.to_bits(), d2.to_bits());
}
