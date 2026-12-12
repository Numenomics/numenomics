//! A rotation restores each direction's uniform marginal after the fit.
//! The radii are never clipped or recomputed from the balanced directions.
use super::{Failure, PhaseDomain, Substream, basis, norm2, normal, ranked};
use crate::transport::radial::Radial;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scatter {
    Radii,
    Balanced,
}

fn resize(row: &mut [f64], radius: f64) -> Option<()> {
    let length = norm2(row).sqrt();
    if !length.is_finite() || length <= f64::EPSILON || !radius.is_finite() {
        return None;
    }
    for value in row {
        *value = (*value / length) * radius;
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

fn group(rng: &mut Substream, dim: usize, radii: &[f64], method: Scatter) -> Option<Vec<Vec<f64>>> {
    let mut rows = Vec::with_capacity(radii.len());
    for &radius in radii {
        let mut row = normal(rng, dim);
        resize(&mut row, radius)?;
        rows.push(row);
    }
    if method == Scatter::Balanced
        && radii.len() > dim
        && let Some(improved) = balance(rows.clone(), radii)
    {
        rows = improved;
    }
    // QR of fresh iid normal columns gives a Haar orthogonal matrix. It
    // must act on the left of each column vector, independently of fitting.
    let rotation = basis((0..dim).map(|_| normal(rng, dim)), false)?;
    let mut rotated = vec![0.; dim];
    for row in &mut rows {
        rotated.fill(0.);
        for (col, value) in rotation.iter().zip(row.iter()) {
            for (dst, q) in rotated.iter_mut().zip(col) {
                *dst += q * value;
            }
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
            assert!((norm2(&row) - 4.).abs() < 1e-12);
        }
    }

    #[test]
    fn a_dominant_radius_survives_even_when_centering_is_impossible() {
        let radii = [100., 1., 1., 1., 1.];
        let mut rng = Substream::new(19, PhaseDomain::Pilot, 7, 0);
        let block = group(&mut rng, 3, &radii, Scatter::Balanced).unwrap();
        for (row, radius) in block.iter().zip(radii) {
            assert!((norm2(row).sqrt() - radius).abs() < 1e-10);
        }
    }
}
