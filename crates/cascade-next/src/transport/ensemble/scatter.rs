//! A rotation restores each direction's uniform marginal after the fit.
//! The radii are never clipped or recomputed from the balanced directions.
use super::{Failure, PhaseDomain, Substream, basis, normal, ranked};
use crate::transport::radial::Radial;
use numenomics_core::simd;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scatter {
    Radii,
    Balanced,
    Robust,
}

fn resize(row: &mut [f64], radius: f64) -> Option<()> {
    let length = simd::norm_sq(row).sqrt();
    if !length.is_finite() || length <= f64::EPSILON || !radius.is_finite() {
        return None;
    }
    let scale = radius / length;
    for value in row {
        *value *= scale;
    }
    Some(())
}

fn balance(mut rows: Vec<Vec<f64>>, radii: &[f64]) -> Option<Vec<Vec<f64>>> {
    let dim = rows[0].len();
    for _ in 0..8 {
        let cols = basis(
            (0..dim).map(|j| rows.iter().map(|row| row[j]).collect()),
            true,
        )?;
        for (i, (row, &radius)) in rows.iter_mut().zip(radii).enumerate() {
            for (dst, col) in row.iter_mut().zip(&cols) {
                *dst = col[i];
            }
            resize(row, radius)?;
        }
    }
    Some(rows)
}

// Bound the influence of a row on the direction fit only. The final
// independent rotation is applied to rows with their *original* lengths.
fn robust(rows: &[Vec<f64>], radii: &[f64]) -> Option<Vec<Vec<f64>>> {
    let mut sorted = radii.to_vec();
    let cap = 2.
        * *sorted
            .select_nth_unstable_by(radii.len() / 2, f64::total_cmp)
            .1;
    let proxy: Vec<_> = radii.iter().map(|r| r.min(cap)).collect();
    let mut fit = rows.to_vec();
    for (row, &r) in fit.iter_mut().zip(&proxy) {
        resize(row, r)?;
    }
    let mut fit = balance(fit, &proxy)?;
    for (row, &r) in fit.iter_mut().zip(radii) {
        resize(row, r)?;
    }
    Some(fit)
}

fn group(rng: &mut Substream, dim: usize, radii: &[f64], method: Scatter) -> Option<Vec<Vec<f64>>> {
    let mut rows = Vec::with_capacity(radii.len());
    for &radius in radii {
        let mut row = normal(rng, dim);
        resize(&mut row, radius)?;
        rows.push(row);
    }
    if radii.len() > dim {
        let fit = match method {
            Scatter::Balanced => balance(rows.clone(), radii),
            Scatter::Robust => robust(&rows, radii),
            Scatter::Radii => None,
        };
        if let Some(improved) = fit {
            rows = improved;
        }
    }
    // QR of fresh iid normal columns gives a Haar orthogonal matrix. It
    // must act on the left of each column vector, independently of fitting.
    let rotation = basis((0..dim).map(|_| normal(rng, dim)), false)?;
    let mut rotated = vec![0.; dim];
    for row in &mut rows {
        rotated.fill(0.);
        for (col, &value) in rotation.iter().zip(row.iter()) {
            simd::axpy(&mut rotated, value, col);
        }
        row.copy_from_slice(&rotated);
    }
    Some(rows)
}

pub(super) fn arrange(
    proposal: &Radial,
    choices: &[f64],
    noise: &mut [Vec<f64>],
    seed: u64,
    method: Scatter,
) -> Result<bool, Failure> {
    let dim = noise[0].len();
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &choice) in choices.iter().enumerate() {
        groups
            .entry(proposal.component(choice))
            .or_default()
            .push(i);
    }
    // Include all rotations in the bound, even for one-row components.
    if noise.len() > 100_000
        || (noise.len() + groups.len() * dim).saturating_mul(dim * dim) > 2_000_000
    {
        return Ok(false);
    }
    let mut rng = Substream::new(seed, PhaseDomain::Production, 7, 0);
    for (component, indices) in groups {
        let radii = ranked(&mut rng, indices.len(), |r| proposal.radius(component, r));
        let rows = group(&mut rng, dim, &radii, method).ok_or(Failure::Numerical)?;
        for (i, row) in indices.into_iter().zip(rows) {
            noise[i] = row;
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(rows: &[Vec<f64>]) -> f64 {
        let mut err = 0.;
        for j in 0..4 {
            err += rows.iter().map(|r| r[j]).sum::<f64>().powi(2);
            for k in 0..4 {
                let target = if j == k { 64. } else { 0. };
                err += (rows.iter().map(|r| r[j] * r[k]).sum::<f64>() - target).powi(2);
            }
        }
        err
    }

    #[test]
    fn balances_a_feasible_frame_and_preserves_rng_position() {
        let draw = |method| {
            let mut rng = Substream::new(183, PhaseDomain::Pilot, 7, 0);
            let block = group(&mut rng, 4, &[2.; 64], method).unwrap();
            (block, rng.next_u64())
        };
        let (control, first) = draw(Scatter::Radii);
        let (balanced, second) = draw(Scatter::Balanced);
        assert_eq!(first, second);
        assert!(error(&balanced) < 0.01 * error(&control));
        for row in balanced {
            assert!((simd::norm_sq(&row) - 4.).abs() < 1e-12);
        }
    }

    #[test]
    fn extreme_length_changes_only_the_radius_above_the_cap() {
        let draw = |length, method| {
            let mut rng = Substream::new(340, PhaseDomain::Pilot, 7, 0);
            let mut radii = [1.; 32];
            radii[0] = length;
            let block = group(&mut rng, 4, &radii, method).unwrap();
            (block, rng.next_u64())
        };
        let (small, first) = draw(4., Scatter::Robust);
        let (big, second) = draw(1024., Scatter::Robust);
        let (_, control) = draw(1024., Scatter::Radii);
        assert_eq!((first, second), (control, control));
        assert!((simd::norm_sq(&big[0]).sqrt() - 1024.).abs() < 1e-10);
        for (i, (a, b)) in small.iter().zip(&big).enumerate() {
            let scale = if i == 0 { 256. } else { 1. };
            for (x, y) in a.iter().zip(b) {
                assert!((scale * x - y).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_dominant_radius_survives_even_when_centering_is_impossible() {
        let radii = [100., 1., 1., 1., 1.];
        let mut rng = Substream::new(19, PhaseDomain::Pilot, 7, 0);
        let block = group(&mut rng, 3, &radii, Scatter::Balanced).unwrap();
        for (row, radius) in block.iter().zip(radii) {
            assert!((simd::norm_sq(row).sqrt() - radius).abs() < 1e-10);
        }
    }
}
