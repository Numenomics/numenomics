//! Miri harness for `numenomics_sbi` discrete allocation and conformal rank kernels
//! (`sqrt_alloc_integer_step`, `square_root_allocation_k`, `SplitConformalCalibrator`).

use numenomics_sbi::{SplitConformalCalibrator, sqrt_alloc_integer_step, square_root_allocation_k};

fn cost(a: f64, b: f64, m: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let m = m as f64;
    (a + m) * (1.0 + b / m)
}

#[test]
fn integer_step_is_the_discrete_argmin() {
    let chi2s = [0.0, 0.25, 0.5, 1.0, 3.0, 7.5, 31.0, 100.0];
    let cs = [0.0, 0.125, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 10.0, 64.0, 1000.0];
    for &chi2 in &chi2s {
        for &c in &cs {
            for cached in [true, false] {
                let a = if cached { c } else { c + 1.0 };
                let k = sqrt_alloc_integer_step(chi2, c, cached);
                assert!(k >= 2);
                if a <= 0.0 {
                    assert_eq!(k, 2);
                    continue;
                }
                let m = k - 1;
                let b = 2.0 * (1.0 + chi2);
                #[allow(clippy::cast_precision_loss)]
                let (mf, ab) = (m as f64, a * b);
                assert!(ab <= mf * (mf + 1.0));
                assert!(m == 1 || ab > (mf - 1.0) * mf);
                let best = cost(a, b, m);
                for other in 1..=m + 32 {
                    assert!(best <= cost(a, b, other) * (1.0 + 1e-12));
                }
            }
        }
    }
    assert_eq!(
        square_root_allocation_k(3.0, 4.0),
        sqrt_alloc_integer_step(3.0, 4.0, true)
    );
}

#[test]
fn integer_step_and_sqrt_alloc_guards_ties_and_saturation() {
    for cached in [true, false] {
        for (chi2, c) in [
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::INFINITY, 1.0),
            (1.0, f64::INFINITY),
            (1.0, -1.0),
        ] {
            assert_eq!(sqrt_alloc_integer_step(chi2, c, cached), 2);
        }
    }
    assert_eq!(sqrt_alloc_integer_step(0.0, 0.0, true), 2);
    assert_eq!(sqrt_alloc_integer_step(0.0, 1.0, true), 2);
    assert_eq!(sqrt_alloc_integer_step(0.0, 3.0, true), 3);
    assert_eq!(sqrt_alloc_integer_step(0.0, 3.0 + 1.0 / 1024.0, true), 4);
    assert_eq!(sqrt_alloc_integer_step(0.0, 2.0, false), 3);

    let two_pow_125 = f64::from_bits((1023 + 125) << 52);
    assert_eq!(
        square_root_allocation_k(0.0, two_pow_125),
        1 + (1_usize << 63)
    );

    // Large finite inputs saturate cleanly to usize::MAX without overflow panic or wrap.
    for (chi2, c, cached) in [
        (1e20, 1e20, true),
        (0.0, 1e39, true),
        (0.0, 1e39, false),
        (1e300, 1e-200, true),
    ] {
        assert_eq!(sqrt_alloc_integer_step(chi2, c, cached), usize::MAX);
        assert_eq!(square_root_allocation_k(chi2, c), usize::MAX);
    }
}

#[test]
fn conformal_order_rank_contract_grid() {
    for &n in &[1_usize, 2, 9, 20, 99, 256] {
        #[allow(clippy::cast_precision_loss)]
        let scores: Vec<f64> = (0..n).map(|i| ((i * 7919) % n) as f64 + 0.5).collect();
        let mut sorted = scores.clone();
        sorted.sort_by(f64::total_cmp);
        let mut prev_rank = usize::MAX;
        for &alpha in &[
            f64::MIN_POSITIVE,
            1e-12,
            0.01,
            0.05,
            0.1,
            0.25,
            0.5,
            0.75,
            0.9,
            0.99,
            1.0 - f64::EPSILON / 2.0,
        ] {
            let cal = SplitConformalCalibrator::from_scores(&scores, alpha).unwrap();
            let rank = cal.order_rank();
            assert!((1..=n + 1).contains(&rank));
            assert!(rank <= prev_rank);
            prev_rank = rank;
            if rank <= n {
                assert_eq!(cal.threshold().to_bits(), sorted[rank - 1].to_bits());
            } else {
                assert!(cal.threshold().is_infinite() && cal.threshold().is_sign_positive());
            }
            let covered = scores.iter().filter(|&&s| cal.contains(s)).count();
            assert!(covered >= rank.min(n));
        }
        let lo = SplitConformalCalibrator::from_scores(&scores, f64::MIN_POSITIVE).unwrap();
        assert_eq!(lo.order_rank(), n + 1);
        let hi = SplitConformalCalibrator::from_scores(&scores, 1.0 - f64::EPSILON / 2.0).unwrap();
        assert_eq!(hi.order_rank(), 1);
    }
    for bad in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(SplitConformalCalibrator::from_scores(&[1.0, 2.0], bad).is_err());
    }
    assert!(SplitConformalCalibrator::from_scores(&[], 0.1).is_err());
    assert!(SplitConformalCalibrator::from_scores(&[1.0, f64::NAN], 0.1).is_err());
}
