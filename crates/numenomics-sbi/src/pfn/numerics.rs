//! Probability tails, cubature and small dense solves shared by the process models.
use super::{PhaseDomain, Result, Substream, bank::dot, finite, nn, numerical, size};
use faer::{Mat, Side};

// Modified Lentz recurrence for the incomplete-beta continued fraction.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    fn safe(x: f64) -> f64 {
        if x.abs() < 1e-300 {
            1e-300_f64.copysign(x)
        } else {
            x
        }
    }
    let mut c = 1.;
    let mut d = 1. / safe(1. - (a + b) * x / (a + 1.));
    let mut h = d;
    for k in 1..=256 {
        let m = f64::from(k);
        let t = a + 2. * m;
        let mut delta = 1.;
        for coefficient in [
            m * (b - m) * x / ((t - 1.) * t),
            -(a + m) * (a + b + m) * x / (t * (t + 1.)),
        ] {
            d = 1. / safe(1. + coefficient * d);
            c = safe(1. + coefficient / c);
            delta = d * c;
            h *= delta;
        }
        if (delta - 1.).abs() <= 4. * f64::EPSILON {
            break;
        }
    }
    h
}

/// Evaluate only the smaller tail, including near a knot far from the origin.
pub(super) fn tail(x: f64, df: Option<f64>) -> f64 {
    let Some(nu) = df else {
        return 0.5 * libm::erfc(x.abs() * std::f64::consts::FRAC_1_SQRT_2);
    };
    if x == 0. {
        return 0.5;
    }
    let a = 0.5 * nu;
    let u = x * x / nu;
    if u.is_infinite() {
        return 0.;
    }
    let log_prefactor = nn::ln_gamma(a + 0.5) - nn::ln_gamma(a) - nn::ln_gamma(0.5) + 0.5 * u.ln()
        - (a + 0.5) * u.ln_1p();
    let z = 1. / (1. + u);
    let beta = if z < (a + 1.) / (a + 2.5) {
        log_prefactor.exp() * beta_fraction(a, 0.5, z) / a
    } else {
        1. - 2. * log_prefactor.exp() * beta_fraction(0.5, a, u * z)
    };
    0.5 * beta
}

/// Thin QR of a fixed dense normal matrix. Columns are orthonormal, including
/// when more sign pairs than coefficients are available.
pub(super) fn frame(pairs: usize, dim: usize) -> Result<Vec<Vec<f64>>> {
    let rank = dim.min(pairs);
    size(pairs, rank)?;
    let mut rng = Substream::new(0x514f_5254, PhaseDomain::Pilot, 0, 0);
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for _ in 0..rank {
        let mut col: Vec<_> = (0..pairs).map(|_| rng.normal_f64()).collect();
        for _ in 0..2 {
            for axis in &columns {
                let p = dot(&col, axis);
                for (v, a) in col.iter_mut().zip(axis) {
                    *v -= p * a;
                }
            }
        }
        let norm = dot(&col, &col).sqrt();
        for v in &mut col {
            *v = finite(*v / norm)?;
        }
        columns.push(col);
    }
    Ok((0..pairs)
        .map(|i| columns.iter().map(|col| col[i]).collect())
        .collect())
}

/// Split Gamma(a,1) precision into an exact 4^-a Gamma(a,4) term
/// (preserving the Student tail index) and a positive remainder with density
/// proportional to x^(a-1) exp(-x) (1-exp(-3x)). Golub-Welsch integrates
/// the latter without needing a Gaussian grid out to arbitrarily large scales.
pub(super) fn noise_nodes(nu: f64, count: usize) -> Result<Vec<(f64, f64)>> {
    let a = nu * 0.5;
    let jacobi = Mat::from_fn(count, count, |i, j| {
        let k = i.min(j) as f64;
        match i.abs_diff(j) {
            0 => 2. * k + a,
            1 => ((k + 1.) * (a + k)).sqrt(),
            _ => 0.,
        }
    });
    let eig = jacobi
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| numerical())?;
    let mut nodes = Vec::with_capacity(count);
    let mut mass = 0.;
    let mut moment = 0.;
    for i in 0..count {
        let x = eig.S()[i];
        let w = eig.U()[(0, i)].powi(2) * -(-3. * x).exp_m1();
        mass += w;
        moment += w * a / x;
        nodes.push((w, a / x));
    }
    let normalize = -(-a * 4f64.ln()).exp_m1() / mass;
    // Match the exact integrated second moment of the remainder.
    let target = if (a - 1.).abs() < f64::EPSILON {
        4f64.ln()
    } else {
        a / (a - 1.) * -((1. - a) * 4f64.ln()).exp_m1()
    };
    for (w, v) in &mut nodes {
        *w = finite((*w * normalize).ln())?;
        *v = finite(*v * target / (moment * normalize))?;
    }
    Ok(nodes)
}

/// A square root in original row order, with the pivot order retained
/// for projecting further sites onto the same fixed anchor basis.
pub(super) struct PsdFactor {
    pub(super) rows: Vec<Vec<f64>>,
    order: Vec<usize>,
}

impl PsdFactor {
    pub(super) fn anchor_row(&self, cross: impl Fn(usize) -> f64) -> Result<Vec<f64>> {
        let mut row = vec![0.; self.order.len()];
        for (j, &i) in self.order.iter().enumerate() {
            let other = &self.rows[i];
            if other[j] > 0. {
                row[j] = finite((cross(i) - dot(&row[..j], &other[..j])) / other[j])?;
            }
        }
        Ok(row)
    }
}

/// Square root in input order, including singular covariances.
pub(super) fn psd_factor(cov: impl Fn(usize, usize) -> f64, n: usize) -> Result<Vec<Vec<f64>>> {
    Ok(psd_basis(cov, n, None)?.rows)
}

/// Preserve chronological order for AR innovations. For a GP Schur
/// complement, pivot relative to the *unconditional* site variances. They
/// set the roundoff scale even when conditioning leaves almost no variance.
pub(super) fn psd_basis(
    cov: impl Fn(usize, usize) -> f64,
    n: usize,
    prior: Option<&[f64]>,
) -> Result<PsdFactor> {
    size(n, n)?;
    if let Some(scales) = prior {
        super::dimension(n, scales.len())?;
        if !scales.iter().copied().all(super::positive) {
            return Err(numerical());
        }
    }
    let diagonal = (0..n)
        .map(|i| finite(cov(i, i)))
        .collect::<Result<Vec<_>>>()?;
    let scale = diagonal.iter().copied().fold(0., f64::max);
    let tolerance = |i: usize| 64. * f64::EPSILON * prior.map_or(scale, |v| v[i]);
    let mut order: Vec<_> = (0..n).collect();
    let mut rows = vec![vec![0.; n]; n];
    let mut duplicate = vec![false; n];
    let mut remaining = diagonal.clone();
    for k in 0..n {
        if let Some(scales) = prior {
            let score = |i: usize| remaining[i] / scales[i];
            let mut pivot = k;
            for j in k + 1..n {
                if score(order[j]) > score(order[pivot]) {
                    pivot = j;
                }
            }
            order.swap(k, pivot);
        }
        let i = order[k];
        if duplicate[i] {
            continue;
        }
        let remainder = finite(diagonal[i] - dot(&rows[i][..k], &rows[i][..k]))?;
        if remainder < -tolerance(i) {
            return Err(numerical());
        }
        if remainder > tolerance(i) {
            rows[i][k] = remainder.sqrt();
        }
        for &j in &order[k + 1..] {
            if duplicate[j] {
                continue;
            }
            let entry = finite(cov(j, i))?;
            if diagonal[j].to_bits() == diagonal[i].to_bits()
                && entry.to_bits() == diagonal[i].to_bits()
                && (0..n).all(|l| cov(j, l).to_bits() == cov(i, l).to_bits())
            {
                // An exact copy has no independent innovation, including
                // roundoff from recomputing the last nonzero entry.
                let [source, copy] = rows.get_disjoint_mut([i, j]).map_err(|_| numerical())?;
                copy.copy_from_slice(source);
                remaining[j] = 0.;
                duplicate[j] = true;
                continue;
            }
            let residual = finite(entry - dot(&rows[j][..k], &rows[i][..k]))?;
            if rows[i][k] > 0. {
                let v = finite(residual / rows[i][k])?;
                rows[j][k] = v;
                remaining[j] -= v * v;
            } else if residual.abs() > tolerance(i).sqrt() * tolerance(j).sqrt() {
                return Err(numerical());
            }
        }
    }
    Ok(PsdFactor { rows, order })
}

pub(super) fn backsolve(lower: &Mat<f64>, rhs: &[f64]) -> Result<Vec<f64>> {
    let mut out = rhs.to_vec();
    for i in (0..out.len()).rev() {
        let mut value = rhs[i];
        for j in i + 1..out.len() {
            value -= lower[(j, i)] * out[j];
        }
        out[i] = finite(value / lower[(i, i)])?;
    }
    Ok(out)
}

/// Damped Newton steps with Armijo backtracking. The optimization ridge
/// never enters evidence or posterior draws, which use observed curvature.
pub(super) fn minimize(
    mut z: Vec<f64>,
    steps: usize,
    objective: impl Fn(&[f64]) -> (f64, Vec<f64>, Mat<f64>),
) -> Result<(Vec<f64>, Mat<f64>, f64)> {
    let n = z.len();
    let (mut value, mut gradient, mut hessian) = objective(&z);
    for _ in 0..steps {
        finite(value)?;
        if dot(&gradient, &gradient) < 1e-18 {
            break;
        }
        let mut damping = 0.;
        let lower = loop {
            let mut h = hessian.clone();
            for i in 0..n {
                h[(i, i)] += damping;
            }
            if let Ok(chol) = h.llt(Side::Lower) {
                break chol.L().to_owned();
            }
            damping = if damping == 0. { 1e-6 } else { damping * 10. };
            if damping > 1e16 {
                return Err(numerical());
            }
        };
        let direction = backsolve(&lower, &super::bank::whiten(&lower, &gradient)?)?;
        let descent = dot(&direction, &gradient);
        if descent <= 1e-14 * (1. + value.abs()) {
            break;
        }
        let mut rate = 1.;
        loop {
            let next: Vec<_> = z
                .iter()
                .zip(&direction)
                .map(|(a, b)| a - rate * b)
                .collect();
            let trial = objective(&next);
            if trial.0.is_finite() && trial.0 <= value - 1e-4 * rate * descent {
                z = next;
                (value, gradient, hessian) = trial;
                break;
            }
            rate *= 0.5;
            if rate < 1e-10 {
                return Err(numerical());
            }
        }
    }
    let lower = hessian
        .llt(Side::Lower)
        .map_err(|_| numerical())?
        .L()
        .to_owned();
    Ok((z, lower, finite(value)?))
}
