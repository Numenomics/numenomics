//! Coupled Gaussian innovations for experiment 007.

mod scatter;
pub use scatter::Scatter;

use super::{Substream, dimension, norm2, normal};
use numenomics_core::simd;

/// Use one row per separate final MH move, with the block independent of all
/// starting states and fresh acceptance uniforms. Never feed successive rows
/// into one chain or treat the block as a product proposal for a joint move.
///
/// In exact arithmetic, centering projects iid Gaussian columns onto the
/// hyperplane perpendicular to the all-ones vector. Gram-Schmidt commutes
/// with rotations of that hyperplane, so the resulting frame is Haar.
/// Its law is also invariant under right multiplication by any orthogonal
/// dim-by-dim matrix. Thus each nonzero row has a uniform direction on the
/// sphere. Giving it an independent chi(dim) radius produces N(0, I).
///
/// The directions remain dependent. Before rescaling, the rows sum to zero,
/// so even afterwards a positive weighted sum of the directions vanishes.
pub(super) fn innovations(rng: &mut Substream, count: usize, dim: usize) -> Vec<Vec<f64>> {
    // Limit the extra orthogonalization cost. The hyperplane has rank count - 1.
    const MAX_WORK: usize = 16_000_000;
    if dim > 0
        && dim < count
        && count.saturating_mul(dim).saturating_mul(dim) <= MAX_WORK
        && let Some(columns) = frame(rng, count, dim)
    {
        return (0..count)
            .map(|i| {
                let mut row: Vec<_> = columns.iter().map(|column| column[i]).collect();
                let length = norm2(&row).sqrt();
                if !length.is_finite() || length <= f64::EPSILON {
                    return normal(rng, dim);
                }
                let radius = norm2(&normal(rng, dim)).sqrt();
                for x in &mut row {
                    *x = (*x / length) * radius;
                }
                row
            })
            .collect();
    }
    (0..count).map(|_| normal(rng, dim)).collect()
}

fn frame(rng: &mut Substream, count: usize, dim: usize) -> Option<Vec<Vec<f64>>> {
    basis((0..dim).map(|_| normal(rng, count)), true)
}

fn sum_slice(v: &[f64]) -> f64 {
    let (chunks, rem) = v.as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for c in chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut tail = 0.0;
    for &x in rem {
        tail += x;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

fn basis(vectors: impl Iterator<Item = Vec<f64>>, center: bool) -> Option<Vec<Vec<f64>>> {
    let mut iter = vectors.peekable();
    let Some(first) = iter.peek() else {
        return Some(Vec::new());
    };
    let n = first.len();
    let inv_n = if n > 0 { 1.0 / dimension(n) } else { 0.0 };
    let (_, upper) = iter.size_hint();
    let cap = upper.unwrap_or(8);
    let mut q_flat: Vec<f64> = Vec::with_capacity(cap.saturating_mul(n));
    let mut proj: Vec<f64> = Vec::with_capacity(cap);

    for (count, mut v) in iter.enumerate() {
        if v.len() != n {
            return None;
        }
        let original = simd::norm_sq(&v);
        if !original.is_finite() || original == 0.0 {
            return None;
        }
        // Two passes of Classical Gram-Schmidt (CGS2) with contiguous 4-way AVX2 GEMV
        // recover machine-precision orthogonality even near full rank.
        for _ in 0..2 {
            if center && n > 0 {
                let mean = sum_slice(&v) * inv_n;
                for x in &mut v {
                    *x -= mean;
                }
            }
            if count > 0 {
                proj.resize(count, 0.0);
                simd::gemv_row_major(&q_flat, count, n, &v, &mut proj);
                for c in &mut proj {
                    *c = -*c;
                }
                simd::gemv_t_accum_strided(&q_flat, count, n, n, &proj, &mut v);
            }
        }
        let residual = simd::norm_sq(&v);
        if !residual.is_finite() || residual <= f64::EPSILON * original {
            return None;
        }
        let inv_len = 1.0 / residual.sqrt();
        for x in &mut v {
            *x *= inv_len;
        }
        q_flat.extend_from_slice(&v);
    }
    Some(q_flat.chunks_exact(n).map(<[f64]>::to_vec).collect())
}

use super::{Density, Failure, PhaseDomain, Proposal};

// A random permutation gives each row a uniformly chosen stratum.
// Draw a fresh independent fractional position within that stratum.
fn strata(rng: &mut Substream, count: usize) -> Vec<f64> {
    let n = dimension(count);
    let mut values: Vec<_> = (0..count)
        .map(|i| ((dimension(i) + rng.uniform_f64()) / n).min(1_f64.next_down()))
        .collect();
    shuffle(rng, &mut values);
    values
}

fn shuffle(rng: &mut Substream, values: &mut [f64]) {
    for i in (1..values.len()).rev() {
        let bound = (i + 1) as u64;
        let cutoff = bound.wrapping_neg() % bound;
        let mut sample = rng.next_u64();
        while sample < cutoff {
            sample = rng.next_u64();
        }
        values.swap(i, usize::try_from(sample % bound).expect("index fits"));
    }
}

// A uniformly permuted row has a uniform rank among all 32n inputs.
// No density approximation or inverse CDF is required.
fn ranked(
    rng: &mut Substream,
    count: usize,
    mut generate: impl FnMut(&mut Substream) -> f64,
) -> Vec<f64> {
    let mut pool: Vec<_> = (0..count * 32).map(|_| generate(rng)).collect();
    pool.sort_unstable_by(f64::total_cmp);
    let mut draws: Vec<_> = pool
        .as_chunks::<32>()
        .0
        .iter()
        .map(|block| block[(rng.next_u32() & 31) as usize])
        .collect();
    shuffle(rng, &mut draws);
    draws
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Coupling {
    Independent,
    Frame,
    Ranked,
    Scatter(Scatter),
}

pub(super) fn finish(
    target: &impl Density,
    proposal: &Proposal,
    draws: &mut [Vec<f64>],
    scores: &[f64],
    seed: u64,
    coupling: Coupling,
) -> Result<usize, Failure> {
    let count = draws.len();
    let dim = draws[0].len();
    let mut rng = Substream::new(seed, PhaseDomain::Production, 4, 0);
    let (mut noise, choices) = if coupling == Coupling::Independent {
        (
            (0..count).map(|_| normal(&mut rng, dim)).collect(),
            (0..count).map(|_| rng.uniform_f64()).collect(),
        )
    } else {
        (innovations(&mut rng, count, dim), strata(&mut rng, count))
    };
    let mut scales = Vec::new();
    if let (Coupling::Scatter(method), Proposal::Radial(q)) = (coupling, proposal)
        && scatter::arrange(q, &choices, &mut noise, seed, method)?
    {
        // The row lengths already include the selected component scale.
        scales.resize(count, 1.);
    }
    if coupling == Coupling::Ranked && count <= 1_000_000 {
        let mut stream = Substream::new(seed, PhaseDomain::Production, 5, 0);
        match proposal {
            Proposal::Conditional(_) => {
                let driver = ranked(&mut stream, count, Substream::normal_f64);
                for (row, value) in noise.iter_mut().zip(driver) {
                    row[0] = value;
                }
            }
            Proposal::Radial(q) => {
                if let Some(scale) = q.shared_scale() {
                    scales = ranked(&mut stream, count, scale);
                }
            }
            _ => {}
        }
    }
    let mut accepted = 0;
    for (block, chunk) in noise.chunks(128).enumerate() {
        let start = block * 128;
        let (rows, ratios): (Vec<_>, Vec<_>) = chunk
            .iter()
            .enumerate()
            .map(|(i, z)| {
                let choice = choices[start + i];
                let (point, log_q) = match proposal {
                    Proposal::Gaussian(c) => (c.decode(z), -0.5 * norm2(z)),
                    Proposal::Conditional(c) => c.decode(z),
                    Proposal::Radial(c) => c.draw(
                        &mut rng,
                        choice,
                        Some(z.clone()),
                        scales.get(start + i).copied(),
                    ),
                    Proposal::Grid(c) => c.draw(choice, rng.uniform_f64(), z[1..].to_vec()),
                };
                (point, (log_q, rng.uniform_f64().ln()))
            })
            .unzip();
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err(Failure::Numerical);
        }
        let values = target.log_densities(&rows);
        if values.len() != rows.len() {
            return Err(Failure::Numerical);
        }
        for (i, ((point, (log_q, threshold)), lp)) in
            rows.into_iter().zip(ratios).zip(values).enumerate()
        {
            let next = lp - log_q;
            if !log_q.is_finite() || next.is_nan() || next == f64::INFINITY {
                return Err(Failure::Numerical);
            }
            if threshold < next - scores[start + i] {
                draws[start + i] = point;
                accepted += 1;
            }
        }
    }
    Ok(accepted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhaseDomain;

    fn stream(test: u32) -> Substream {
        Substream::new(0x656e_7365_6d62_6c65, PhaseDomain::Pilot, test, 0)
    }

    #[test]
    fn one_choice_per_rank_block() {
        let mut next = 0.;
        let mut ranks = ranked(&mut stream(5), 73, |_| {
            let x = next;
            next += 1.;
            x
        });
        ranks.sort_unstable_by(f64::total_cmp);
        for (i, x) in ranks.iter().enumerate() {
            assert!((0.0..32.).contains(&(x - 32. * dimension(i))));
        }
    }

    #[test]
    fn centered_orthonormal_columns() {
        let mut rng = stream(1);
        for dim in [1, 4, 15] {
            let columns = frame(&mut rng, 16, dim).unwrap();
            assert_eq!(columns.len(), dim);
            for (i, q) in columns.iter().enumerate() {
                assert!(q.iter().sum::<f64>().abs() < 1e-12);
                assert!((norm2(q) - 1.).abs() < 1e-12);
                for p in &columns[..i] {
                    assert!(p.iter().zip(q).map(|(x, y)| x * y).sum::<f64>().abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn full_frame_directions_form_a_regular_simplex() {
        let rows = innovations(&mut stream(2), 5, 4);
        for (i, row) in rows.iter().enumerate() {
            for other in &rows[..i] {
                let dot: f64 = row.iter().zip(other).map(|(x, y)| x * y).sum();
                let cosine = dot / (norm2(row) * norm2(other)).sqrt();
                assert!((cosine + 0.25).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn gaussian_moments_at_a_fixed_row_across_independent_blocks() {
        let mut rng = stream(3);
        let mut sums = [0.; 6];
        let blocks = 16_384;
        for _ in 0..blocks {
            let rows = innovations(&mut rng, 7, 2);
            let (x, y) = (rows[3][0], rows[3][1]);
            for (sum, value) in sums.iter_mut().zip([x, y, x * x, y * y, x * y, x.powi(4)]) {
                *sum += value;
            }
        }
        for ((sum, expected), tolerance) in sums
            .into_iter()
            .zip([0., 0., 1., 1., 0., 3.])
            .zip([0.05, 0.05, 0.07, 0.07, 0.05, 0.5])
        {
            assert!((sum / dimension(blocks) - expected).abs() < tolerance);
        }
    }

    #[test]
    fn unsupported_shapes_use_plain_normals() {
        for (count, dim) in [(0, 3), (3, 0), (3, 3), (2, 4)] {
            let mut rng = stream(4);
            let expected: Vec<_> = (0..count).map(|_| normal(&mut rng, dim)).collect();
            assert_eq!(innovations(&mut stream(4), count, dim), expected);
        }
    }

    #[test]
    fn win27_cgs2_basis_parity_and_rank_deficiency() {
        // 1. Orthonormality + centering across d = 1, 2, 32 and near-collinear stress.
        for &(n, k) in &[(1_usize, 1_usize), (2, 1), (2, 2), (32, 16), (32, 31)] {
            let mut rng = stream(270 + u32::try_from(n + k).unwrap());
            let vecs: Vec<Vec<f64>> = (0..k).map(|_| normal(&mut rng, n)).collect();
            for &center in &[false, true] {
                let got = basis(vecs.clone().into_iter(), center);
                if (center && k >= n) || (!center && k > n) {
                    assert!(
                        got.is_none(),
                        "expected None for n={n} k={k} center={center}"
                    );
                    continue;
                }
                let cols = got.expect("full-rank basis should succeed");
                assert_eq!(cols.len(), k);
                for (i, q) in cols.iter().enumerate() {
                    if center {
                        assert!(q.iter().sum::<f64>().abs() < 1e-13);
                    }
                    assert!((simd::norm_sq(q) - 1.0).abs() < 1e-13);
                    for p in &cols[..i] {
                        assert!(simd::dot(p, q).abs() < 1e-13);
                    }
                }
            }
        }

        // 2. Collinear / rank-deficient vectors and k > n must return None.
        let v0 = vec![1.0, 2.0, -3.0, 4.0];
        let v1 = vec![2.0, 4.0, -6.0, 8.0];
        assert!(basis(vec![v0.clone(), v1].into_iter(), false).is_none());
        assert!(basis(vec![vec![0.0; 4]].into_iter(), false).is_none());
        // k = 5 > d = 4
        let mut rng = stream(299);
        let over: Vec<Vec<f64>> = (0..5).map(|_| normal(&mut rng, 4)).collect();
        assert!(basis(over.into_iter(), false).is_none());

        // 3. Near-collinear columns recover < 1e-13 orthogonality via CGS2.
        let base = normal(&mut rng, 32);
        let pert = normal(&mut rng, 32);
        let near: Vec<f64> = base.iter().zip(&pert).map(|(a, b)| a + 1e-6 * b).collect();
        let cols = basis(vec![base, near].into_iter(), true).unwrap();
        assert!(simd::dot(&cols[0], &cols[1]).abs() < 1e-13);
        assert!((simd::norm_sq(&cols[0]) - 1.0).abs() < 1e-13);
        assert!((simd::norm_sq(&cols[1]) - 1.0).abs() < 1e-13);
    }
}
