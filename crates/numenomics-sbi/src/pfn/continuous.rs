//! Finite-dimensional restrictions of the continuous posterior process.
use super::{Result, bank::dot, check_values, dimension, finite, invalid, positive, size};
use serde::{Deserialize, Serialize};

/// One joint Gaussian or Student component. For Student components, the
/// factor and diagonal describe scatter, before multiplication by nu/(nu-2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousComponent {
    pub log_weight: f64,
    pub mean: Vec<f64>,
    pub factor: Vec<Vec<f64>>,
    pub diag_var: Vec<f64>,
    pub df: Option<f64>,
}

/// Columnar wire representation. Draw one component and one shared standard
/// normal vector z. Add independent diagonal noise to F z and, for Student
/// components, multiply the sum by `sqrt(nu/chi_square(nu))` before adding mu.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EllipticalMixture {
    pub log_weights: Vec<f64>,
    pub means: Vec<Vec<f64>>,
    pub factors: Vec<Vec<Vec<f64>>>,
    pub diag_var: Vec<Vec<f64>>,
    pub dfs: Vec<Option<f64>>,
    pub latent: bool,
}

impl ContinuousComponent {
    /// Convolve the Laplace coefficient uncertainty with a Student observation
    /// scale mixture. Keep the Gaussian factor covariance exact in expectation.
    pub(super) fn student_noise(self, nu: f64) -> Result<Vec<Self>> {
        let m = self.mean.len();
        let log_tail = -0.5 * nu * 4f64.ln();
        let mut parts = Vec::with_capacity(17);
        let mut tail = self.clone();
        tail.df = Some(nu);
        tail.log_weight += log_tail;
        for v in &mut tail.diag_var {
            *v *= 4.;
        }
        let scale = if nu > 2. { ((nu - 2.) / nu).sqrt() } else { 0. };
        for v in tail.factor.iter_mut().flatten() {
            *v *= scale;
        }
        tail.validate(m)?;
        parts.push(tail);
        for (weight, variance) in super::numerics::noise_nodes(nu, 16)? {
            let mut part = self.clone();
            part.log_weight += weight;
            for v in &mut part.diag_var {
                *v *= variance;
            }
            if nu <= 2. {
                for v in part.factor.iter_mut().flatten() {
                    *v /= (-log_tail.exp_m1()).sqrt();
                }
            }
            part.validate(m)?;
            parts.push(part);
        }
        Ok(parts)
    }

    pub(super) fn scatter(&self, j: usize) -> f64 {
        dot(&self.factor[j], &self.factor[j]) + self.diag_var[j]
    }

    pub(super) fn variance_multiplier(&self) -> f64 {
        self.df
            .filter(|&df| df > 2.)
            .map_or(1., |df| df / (df - 2.))
    }

    pub(super) fn validate(&self, m: usize) -> Result<()> {
        dimension(m, self.mean.len())?;
        dimension(m, self.diag_var.len())?;
        dimension(m, self.factor.len())?;
        check_values(&self.mean)?;
        check_values(&self.diag_var)?;
        finite(self.log_weight)?;
        if self.df.is_some_and(|df| !positive(df)) || self.diag_var.iter().any(|&v| v < 0.) {
            return Err(invalid("invalid process degrees of freedom or diagonal"));
        }
        let rank = self.factor[0].len();
        size(m, rank)?;
        for row in &self.factor {
            dimension(rank, row.len())?;
            check_values(row)?;
        }
        Ok(())
    }
}

impl EllipticalMixture {
    /// Add a second, learned process while retaining at least 80% of the
    /// analytic measure on *every* measurable set, including singular sets.
    pub(super) fn assemble(
        mut parts: Vec<ContinuousComponent>,
        latent: bool,
        adjustments: Option<Vec<(f64, Vec<f64>)>>,
    ) -> Result<Self> {
        if let Some(adjustments) = adjustments {
            const ETA: f64 = 0.20;
            let mut residual = parts.clone();
            let mut weights = Vec::with_capacity(parts.len());
            for ((p, q), (logit, shifts)) in parts.iter_mut().zip(&mut residual).zip(adjustments) {
                p.log_weight += (-ETA).ln_1p();
                weights.push(q.log_weight + logit.tanh());
                // Latent constraints and atoms are preserved by reweighting only.
                if !latent {
                    for (j, shift) in shifts.into_iter().enumerate() {
                        q.mean[j] = finite(q.mean[j] + 0.5 * q.scatter(j).sqrt() * shift.tanh())?;
                    }
                }
            }
            super::model::log_softmax(&mut weights)?;
            for (q, w) in residual.iter_mut().zip(weights) {
                q.log_weight = ETA.ln() + w;
            }
            parts.extend(residual);
        }
        let mut law = Self {
            log_weights: vec![],
            means: vec![],
            factors: vec![],
            diag_var: vec![],
            dfs: vec![],
            latent,
        };
        for part in parts {
            law.log_weights.push(part.log_weight);
            law.means.push(part.mean);
            law.factors.push(part.factor);
            law.diag_var.push(part.diag_var);
            law.dfs.push(part.df);
        }
        Ok(law)
    }
}
