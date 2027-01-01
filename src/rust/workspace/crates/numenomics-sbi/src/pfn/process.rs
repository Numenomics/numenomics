//! Candidate construction and normalized evidence. Query restrictions share
//! one context-only posterior, including the designs used for dyadic states.
use super::{
    BankCandidate, BankPosterior, Context, ContinuousComponent, GATE_WIDTH, GpKernelKind,
    GpKernelSpec, PfnConfig, PfnMode, Query, ResponseKind, ResponseScale, Result, VisibleSpec,
    bank::{NoiseScale, Projection, norm2, prior_factor},
    check_values, dimension, finite,
    gp::{Geometry, Gp, Kernel, StandardizedContext},
    invalid,
    model::log_softmax,
    nonlinear::{self, Node},
    numerics, positive, size,
};
use numenomics_core::simd::dot;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::{borrow::Cow, sync::Arc};

#[derive(Debug)]
enum Source {
    Regression(usize),
    Gp(Box<Gp>),
    Constrained(Node),
}

#[derive(Debug)]
pub(super) struct Design {
    source: Source,
    pub(super) states: usize,
    pub(super) log_weight: f64,
    rotation: Vec<Vec<f64>>,
}

#[derive(Debug)]
pub(super) struct Process {
    pub(super) banks: Vec<BankPosterior>,
    pub(super) designs: Vec<Design>,
    groups: Vec<u64>,
    n: usize,
}

pub(super) struct Forecast {
    pub(super) part: ContinuousComponent,
    pub(super) student: Option<f64>,
    links: Vec<Link>,
}

/// Keep the marginal scatter independent of the factorization of a query
/// block. Even roundoff in that factorization can change a dyadic ticket.
#[derive(Clone, Default)]
pub(super) struct Link {
    row: Vec<f64>,
    variance: f64,
    innovation: f64,
}

impl Link {
    pub(super) fn new(mut row: Vec<f64>, variance: f64, floor: f64) -> Self {
        let energy = norm2(&row);
        let budget = (variance - floor).max(0.);
        // The AR bound applies on the integer lattice. A fractional lead
        // may be arbitrarily close to an anchor, so enforce its budget too.
        if energy > budget {
            let shrink = (budget / energy).sqrt();
            for v in &mut row {
                *v *= shrink;
            }
        }
        Self {
            row,
            variance,
            innovation: (variance - energy).max(floor),
        }
    }
}

impl Forecast {
    pub(super) fn scatter(&self, j: usize) -> f64 {
        self.links.get(j).map_or_else(
            || self.part.scatter(j),
            |link| link.variance + self.part.diag_var[j],
        )
    }

    pub(super) fn variance(&self, j: usize) -> f64 {
        let p = &self.part;
        if let Some(nu) = self.student {
            let noise = if nu > 2. { nu / (nu - 2.) } else { 1. };
            norm2(&p.factor[j]) + noise * p.diag_var[j]
        } else {
            p.variance_multiplier() * self.scatter(j)
        }
    }
}

fn base(c: &Context) -> BankCandidate {
    BankCandidate {
        prior_weight: 1.,
        context_features: c.features.clone(),
        ..BankCandidate::default()
    }
}

fn validate(s: &VisibleSpec) -> Result<()> {
    if !positive(s.nig_a0)
        || !positive(s.nig_b0)
        || s.known_noise_sd.is_some_and(|sd| !positive(sd))
        || s.student_nu.is_some_and(|nu| !positive(nu))
    {
        return Err(invalid("invalid scale or shape parameter"));
    }
    if !matches!(
        s.effect_constraint.as_deref(),
        None | Some("unconstrained" | "simplex_donors" | "positive_media")
    ) {
        return Err(invalid("unknown effect constraint"));
    }
    if !s.prior_mean.is_empty() {
        dimension(s.feature_dim, s.prior_mean.len())?;
        check_values(&s.prior_mean)?;
    }
    if !s.prior_precision_diag.is_empty() {
        dimension(s.feature_dim, s.prior_precision_diag.len())?;
        if !s.prior_precision_diag.iter().copied().all(positive) {
            return Err(invalid("invalid prior precision"));
        }
    }
    Ok(())
}

fn append_group(row: &mut Vec<f64>, id: u64, groups: &[u64]) {
    row.extend(groups.iter().map(|&g| f64::from(g == id)));
}

/// Use supplied indicator columns when present. For raw fixed-effect rows,
/// construct one random intercept per observed group. The final zero column
/// stores the prior scale for independent draws from any unobserved group.
fn regression_candidates(
    c: &Context,
    s: &mut VisibleSpec,
    groups: &mut Vec<u64>,
) -> Result<Vec<BankCandidate>> {
    if !s.bank_candidates.is_empty() {
        return Ok(s.bank_candidates.clone());
    }
    let mut h = base(c);
    let mut ids = c.group_ids.clone();
    ids.sort_unstable();
    ids.dedup();
    let binary = s.response_kind == ResponseKind::Bernoulli;
    let declared = !s.prior_precision_diag.is_empty() || s.prior_precision_full.is_some();
    if s.pooling_group_dim.is_none() && ids.len() < 2 && (ids.is_empty() || !binary) {
        return Ok(vec![h]);
    }
    // A fully specified continuous prior is already a pooling model. Do
    // not silently append another random effect or change its precision.
    if declared && !binary && s.auto_discover != Some(true) {
        return Ok(vec![h]);
    }
    let d = s.feature_dim;
    let block = if binary && d > 2 && !ids.is_empty() {
        d - 2
    } else {
        s.pooling_group_dim.unwrap_or(d.saturating_sub(2))
    };
    let encoded = block > 0
        && block <= d
        && c.features.iter().all(|row| {
            let tail = &row[d - block..];
            tail.iter().all(|&x| matches!(x, 0. | 1.))
                && tail.iter().filter(|&&v| v > 0.).count() <= 1
        });
    let start = if block < d && (encoded || (s.pooling_group_dim.is_some() && block > 0)) {
        d - block
    } else if !ids.is_empty() {
        size(d + ids.len() + 1, d + ids.len() + 1)?;
        *groups = ids;
        for (x, &id) in h.context_features.iter_mut().zip(&c.group_ids) {
            append_group(x, id, groups);
            x.push(0.);
        }
        s.feature_dim += groups.len() + 1;
        s.prior_mean.resize(s.feature_dim, 0.);
        s.prior_precision_diag.resize(s.feature_dim, 1.);
        if let Some(full) = &mut s.prior_precision_full {
            for row in &mut *full {
                row.resize(s.feature_dim, 0.);
            }
            for j in d..s.feature_dim {
                let mut row = vec![0.; s.feature_dim];
                row[j] = 1.;
                full.push(row);
            }
        }
        d
    } else {
        return Err(invalid("pooling block exceeds design dimension"));
    };
    let scales = if binary {
        [0.35, 0.7, 1., 1.4, 2.]
    } else {
        [0.25, 0.5, 1., 2., 4.]
    };
    let mut candidates = vec![];
    for scale in scales {
        let mut candidate = h.clone();
        candidate.prior_weight = 1. / scales.len() as f64;
        if let Some(full) = &s.prior_precision_full {
            let mut scaled = full.clone();
            for (i, row) in scaled.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    if i >= start {
                        *v /= scale;
                    }
                    if j >= start {
                        *v /= scale;
                    }
                }
            }
            candidate.prior_precision_full = Some(scaled);
        } else {
            let mut diag = s.prior_precision_diag.clone();
            diag.resize(s.feature_dim, 1.);
            for p in &mut diag[start..] {
                *p /= scale * scale;
            }
            candidate.prior_precision_diag = diag;
        }
        candidates.push(candidate);
    }
    Ok(candidates)
}

#[derive(Default)]
struct Candidates {
    regressions: Vec<(BankCandidate, Option<f64>, NoiseScale)>,
    extra: Vec<(f64, Source)>,
    groups: Vec<u64>,
}

impl Candidates {
    fn gp_family(
        &mut self,
        c: &Context,
        s: &VisibleSpec,
        kernels: Vec<Kernel>,
        prior: f64,
    ) -> Result<()> {
        size(
            self.extra.len() + kernels.len(),
            size(c.outcomes.len(), c.outcomes.len())?,
        )?;
        let weight = (prior / kernels.len() as f64).ln();
        #[cfg(feature = "parallel")]
        let fitted: Vec<(f64, Source)> = kernels
            .into_par_iter()
            .map(|kernel| {
                let gp = Gp::fit(c, s, kernel)?;
                Ok((weight + gp.evidence, Source::Gp(Box::new(gp))))
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let fitted: Vec<(f64, Source)> = kernels
            .into_iter()
            .map(|kernel| {
                let gp = Gp::fit(c, s, kernel)?;
                Ok((weight + gp.evidence, Source::Gp(Box::new(gp))))
            })
            .collect::<Result<Vec<_>>>()?;
        self.extra.extend(fitted);
        Ok(())
    }

    fn standardized_gp_family(
        &mut self,
        c: &Context,
        s: &VisibleSpec,
        columns: &[super::gp::Column],
        specs: Vec<(GpKernelSpec, f64)>,
        prior: f64,
    ) -> Result<()> {
        size(
            self.extra.len() + specs.len(),
            size(c.outcomes.len(), c.outcomes.len())?,
        )?;
        let ctx = StandardizedContext::new(c, columns)?;
        let weight = (prior / specs.len() as f64).ln();
        #[cfg(feature = "parallel")]
        let fitted: Vec<(f64, Source)> = specs
            .into_par_iter()
            .map(|(spec, polynomial)| {
                let gp = Gp::fit_standardized_shared(&ctx, s, spec, columns.to_vec(), polynomial)?;
                Ok((weight + gp.evidence, Source::Gp(Box::new(gp))))
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let fitted: Vec<(f64, Source)> = specs
            .into_iter()
            .map(|(spec, polynomial)| {
                let gp = Gp::fit_standardized_shared(&ctx, s, spec, columns.to_vec(), polynomial)?;
                Ok((weight + gp.evidence, Source::Gp(Box::new(gp))))
            })
            .collect::<Result<Vec<_>>>()?;
        self.extra.extend(fitted);
        Ok(())
    }

    fn nodes(&mut self, prior: f64, nodes: Vec<(f64, Node)>) {
        self.extra.extend(
            nodes
                .into_iter()
                .map(|(w, node)| (w + prior.ln(), Source::Constrained(node))),
        );
    }

    fn discover(&mut self, c: &Context, s: &mut VisibleSpec) -> Result<()> {
        s.known_noise_sd = None;
        let ar = c.timestamps.len() >= 12 && c.timestamps.windows(2).all(|t| t[1] > t[0]);
        let geometry = Geometry::discover(c, s.feature_dim)?;
        let total = if ar || !geometry.clocks.is_empty() {
            1.
        } else {
            0.9
        };
        for lambda in [0.1, 1., 10.] {
            let mut h = base(c);
            h.prior_weight = 0.35 / (3. * total);
            h.prior_precision_diag = vec![lambda; s.feature_dim];
            self.regressions.push((h, None, NoiseScale::default()));
        }
        let mut specs = vec![];
        for kind in [GpKernelKind::Matern32, GpKernelKind::Rbf] {
            for multiplier in [0.25, 0.6, 1.5] {
                for noise_sd in [0.01, 0.08, 0.3] {
                    let spec = GpKernelSpec {
                        kind,
                        length_scale: geometry.median * multiplier,
                        amplitude: 1.,
                        noise_sd,
                    };
                    for polynomial in [0., 0.5] {
                        specs.push((spec, polynomial));
                    }
                }
            }
        }
        self.standardized_gp_family(c, s, &geometry.columns, specs, 0.40 / total)?;
        let scales = NoiseScale::bank(&geometry.columns);
        let prior_weight = 0.15 / (total * scales.len() as f64);
        for scale in scales {
            let mut h = base(c);
            h.prior_weight = prior_weight;
            self.regressions.push((h, Some(3.), scale));
        }
        if ar {
            self.nodes(0.10, nonlinear::ar(c, s, false)?);
        } else if !geometry.clocks.is_empty() {
            let prior_lower = Arc::new(prior_factor(s)?);
            let mut temporal = vec![];
            for clock in geometry.clocks {
                for rho in [0.35, 0.70, 0.90] {
                    for noise_sd in [0.01, 0.3] {
                        temporal.push(Kernel::LinearAr {
                            clock,
                            rho,
                            noise_sd,
                            prior_lower: Arc::clone(&prior_lower),
                        });
                    }
                }
            }
            self.gp_family(c, s, temporal, 0.10)?;
        }
        Ok(())
    }

    fn build(c: &Context, s: &mut VisibleSpec) -> Result<Self> {
        let mut out = Self::default();
        let constraint = s.effect_constraint.as_deref();
        if s.response_kind == ResponseKind::Bernoulli {
            if s.student_nu.is_some()
                || s.gp_kernel.is_some()
                || s.residual_ar1
                || matches!(constraint, Some("positive_media" | "simplex_donors"))
            {
                return Err(invalid("continuous structure with binary response"));
            }
        } else if constraint == Some("positive_media") {
            out.nodes(1., nonlinear::media(c, s)?);
        } else if s.residual_ar1 || constraint == Some("simplex_donors") {
            out.nodes(
                1.,
                nonlinear::ar(c, s, constraint == Some("simplex_donors"))?,
            );
        } else if let Some(spec) = s.gp_kernel {
            let kernel = Kernel::Explicit {
                spec,
                time: !c.timestamps.is_empty(),
            };
            out.gp_family(c, s, vec![kernel], 1.)?;
        } else if s.auto_discover == Some(true)
            && s.bank_candidates.is_empty()
            && s.student_nu.is_none()
        {
            out.discover(c, s)?;
        }
        if out.extra.is_empty() {
            let candidates = regression_candidates(c, s, &mut out.groups)?;
            out.regressions = candidates
                .into_iter()
                .map(|h| (h, s.student_nu, NoiseScale::default()))
                .collect();
        }
        Ok(out)
    }
}

impl Process {
    pub(super) fn fit(
        c: &Context,
        s: &VisibleSpec,
        cfg: &PfnConfig,
        scale: ResponseScale,
    ) -> Result<Self> {
        validate(s)?;
        let mut spec = s.clone();
        let candidates = Candidates::build(c, &mut spec)?;
        let count = candidates.regressions.len() + candidates.extra.len();
        let stride = if cfg.n_states == 1 { 1 } else { 2 };
        // Preserve the small-bank pilot layout. In expanded banks reserve
        // enough pairs to span ordinary regression and random-effect designs.
        let minimum = if count > 2 && stride == 2 {
            let rank = if candidates.regressions.is_empty() {
                0
            } else {
                spec.feature_dim.min(16)
            };
            cfg.n_states.clamp(4, 16).max(2 * rank)
        } else {
            stride
        };
        // A media node already fixes the complete latent process and only
        // diagonal observation noise remains. No sign pair is needed.
        let media = matches!(
            candidates.extra.first(),
            Some((_, Source::Constrained(Node::Media { .. })))
        );
        let mut states = if media {
            count
        } else {
            cfg.n_states.max(size(count, minimum)?)
        };
        if cfg.mode == PfnMode::Balanced {
            states = states.next_power_of_two();
        }
        size(states, super::HEAD_WIDTH)?;
        let per = |i: usize| {
            if media {
                1
            } else {
                stride * (states / stride / count + usize::from(i < states / stride % count))
            }
        };
        let raw_groups = !candidates.groups.is_empty();
        #[cfg(feature = "parallel")]
        let fitted_banks: Vec<BankPosterior> = candidates
            .regressions
            .into_par_iter()
            .enumerate()
            .map(|(i, (h, nu, noise))| {
                let mut local_spec = spec.clone();
                local_spec.student_nu = nu;
                BankPosterior::fit(c, &local_spec, h, per(i), scale, noise, raw_groups)
            })
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let fitted_banks: Vec<BankPosterior> = candidates
            .regressions
            .into_iter()
            .enumerate()
            .map(|(i, (h, nu, noise))| {
                spec.student_nu = nu;
                BankPosterior::fit(c, &spec, h, per(i), scale, noise, raw_groups)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut banks = Vec::with_capacity(fitted_banks.len());
        let mut designs = Vec::with_capacity(fitted_banks.len() + candidates.extra.len());
        let mut weights = Vec::with_capacity(fitted_banks.len() + candidates.extra.len());
        for (i, bank) in fitted_banks.into_iter().enumerate() {
            weights.push(bank.candidate.prior_weight.ln() + bank.log_evidence);
            banks.push(bank);
            designs.push(Design {
                source: Source::Regression(i),
                states: per(i),
                log_weight: 0.,
                rotation: vec![],
            });
        }
        let mut frame_cache: Vec<(usize, Vec<Vec<f64>>)> = Vec::new();
        for (w, source) in candidates.extra {
            let states = per(designs.len());
            weights.push(w);
            let pairs = states / 2;
            let rotation = if let Some((_, cached)) = frame_cache.iter().find(|(p, _)| *p == pairs)
            {
                cached.clone()
            } else {
                let rot = numerics::frame(pairs, pairs)?;
                frame_cache.push((pairs, rot.clone()));
                rot
            };
            designs.push(Design {
                source,
                states,
                log_weight: 0.,
                rotation,
            });
        }
        log_softmax(&mut weights)?;
        for (design, w) in designs.iter_mut().zip(weights) {
            design.log_weight = w;
        }
        Ok(Self {
            banks,
            designs,
            groups: candidates.groups,
            n: c.outcomes.len(),
        })
    }

    pub(super) fn queries<'a>(&self, queries: &'a [Query]) -> Cow<'a, [Query]> {
        if self.groups.is_empty() {
            return Cow::Borrowed(queries);
        }
        let mut rows = queries.to_vec();
        for q in &mut rows {
            append_group(&mut q.features, q.group_id, &self.groups);
            q.features
                .push(f64::from(!self.groups.contains(&q.group_id)));
        }
        Cow::Owned(rows)
    }

    pub(super) fn gate(&self, design: &Design, r: usize) -> ([f64; GATE_WIDTH], f64) {
        let token = if let Source::Regression(i) = design.source {
            self.banks[i].gate(r).0
        } else {
            let mut token = [0.; GATE_WIDTH];
            token[0] = (self.n as f64).ln_1p();
            token[10] = design.log_weight;
            token[13] = (r / 2) as f64;
            token[14] = if design.states == 1 {
                0.
            } else if r.is_multiple_of(2) {
                -1.
            } else {
                1.
            };
            token
        };
        (token, design.log_weight - (design.states as f64).ln())
    }

    pub(super) fn forecasts(&self, queries: &[Query], latent: bool) -> Result<Vec<Forecast>> {
        let count = self.designs.len();
        let m = queries.len();
        size(count, m)?;
        let dense = self
            .designs
            .iter()
            .filter(|d| {
                matches!(
                    d.source,
                    Source::Gp(_) | Source::Constrained(Node::Ar { .. })
                )
            })
            .count();
        size(size(dense, m)?, m)?;
        let mut unseen = vec![];
        if !self.groups.is_empty() {
            unseen.extend(queries.iter().filter_map(|q| {
                self.groups
                    .binary_search(&q.group_id)
                    .is_err()
                    .then_some(q.group_id)
            }));
            unseen.sort_unstable();
            unseen.dedup();
        }
        let forecast_one = |design: &Design| -> Result<Forecast> {
            let (w, pairs) = (design.log_weight, design.states / 2);
            let mut student = None;
            let (part, links) = match &design.source {
                Source::Regression(i) => {
                    let bank = &self.banks[*i];
                    if !latent {
                        student = bank.student_nu;
                    }
                    let mut part = bank.component(queries, latent, w)?;
                    if unseen.len() > 1 {
                        // Replicate only the independent prior coordinate.
                        // Repeated IDs share a factor, distinct IDs have
                        // zero cross-covariance regardless of query order.
                        let start = bank.mean.len() - 1;
                        size(m, start + unseen.len())?;
                        for (q, row) in queries.iter().zip(&mut part.factor) {
                            let loading = row[start];
                            row[start] = 0.;
                            row.resize(start + unseen.len(), 0.);
                            if let Ok(k) = unseen.binary_search(&q.group_id) {
                                row[start + k] = loading;
                            }
                        }
                    }
                    (part, vec![])
                }
                Source::Gp(gp) => gp.predict(queries, latent, w, pairs)?,
                Source::Constrained(node) => node.predict(queries, latent, w, pairs)?,
            };
            part.validate(queries.len())?;
            Ok(Forecast {
                part,
                student,
                links,
            })
        };
        #[cfg(feature = "parallel")]
        let out = self.designs.par_iter().map(forecast_one).collect();
        #[cfg(not(feature = "parallel"))]
        let out = self.designs.iter().map(forecast_one).collect();
        out
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        design: &Design,
        forecast: &Forecast,
        queries: &[Query],
        j: usize,
        ctx: ResponseScale,
        scale: ResponseScale,
        latent: bool,
    ) -> Result<Projection> {
        self.project_with_features(design, forecast, queries, j, ctx, scale, latent, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_with_features(
        &self,
        design: &Design,
        forecast: &Forecast,
        queries: &[Query],
        j: usize,
        ctx: ResponseScale,
        scale: ResponseScale,
        latent: bool,
        needs_features: bool,
    ) -> Result<Projection> {
        if let Source::Regression(i) = design.source {
            return self.banks[i].project_with_features(
                queries,
                j,
                ctx,
                scale,
                latent,
                needs_features,
            );
        }
        let part = &forecast.part;
        let link = &forecast.links[j];
        let k = part.variance_multiplier();
        let radius = (k * (design.states / 2) as f64).sqrt() / scale.scale;
        let factors = design
            .rotation
            .iter()
            .map(|axis| dot(&link.row, axis) * radius)
            .collect();
        let sd = finite((k * (link.innovation + part.diag_var[j])).sqrt() / scale.scale)?;
        Ok(Projection::structured(
            scale.standardize(part.mean[j])?,
            factors,
            sd,
        ))
    }
}
