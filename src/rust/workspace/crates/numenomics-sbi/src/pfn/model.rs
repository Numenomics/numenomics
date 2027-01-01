//! Frozen analytic offsets, shared residual heads and smooth block training.
use super::{
    BankPosterior, Context, DYADIC_M, EllipticalMixture, FROZEN_SCHEMA, GATE_WIDTH, HEAD_WIDTH,
    JointPrediction, M, PfnConfig, PfnMode, PredictionTable, Query, ResponseScale, Result,
    Substream, TrainingTask, VisibleSpec, balanced_coupling_table, bank, check_values, dimension,
    finite, invalid,
    law::Grid,
    nn, numerical, numerics, positive,
    process::{Forecast, Process},
    quantize, size,
};
use crate::SbiError;
use nn::{AdamState, ResMlp, ResMlpBatchWorkspace, ResMlpGrads};
use numenomics_core::simd::dot;
use numenomics_core::special::{log_sum_exp, sigmoid};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    config: PfnConfig,
    gate: ResMlp,
    head: ResMlp,
    #[serde(default)]
    binary_gate: Option<ResMlp>,
    #[serde(default)]
    binary_head: Option<ResMlp>,
    #[serde(default)]
    continuous_steps: u64,
    train_steps: u64,
    train_tasks: u64,
}

impl Artifact {
    fn trained(&self, binary: bool) -> bool {
        matches!(self.config.mode, PfnMode::Learned | PfnMode::Diagonal)
            && (if binary {
                self.train_steps > 0
            } else {
                self.continuous_steps > 0
            })
    }

    fn networks(&self, binary: bool) -> (&ResMlp, &ResMlp) {
        if binary {
            (
                self.binary_gate.as_ref().unwrap_or(&self.gate),
                self.binary_head.as_ref().unwrap_or(&self.head),
            )
        } else {
            (&self.gate, &self.head)
        }
    }
}

// V1 artifacts used the first two outputs of the continuous network.
fn binary_copy(head: &ResMlp) -> ResMlp {
    let mut copy = head.clone();
    copy.out_dim = 2;
    copy.l2.out_dim = 2;
    copy.l2.w.truncate(2 * head.hidden_dim);
    copy.l2.b.truncate(2);
    copy
}

fn validate_network(net: &ResMlp, input: usize, hidden: usize, output: usize) -> Result<()> {
    dimension(hidden, net.hidden_dim)?;
    dimension(output, net.out_dim)?;
    for (layer, rows, cols) in [
        (&net.l0, hidden, input),
        (&net.l1, hidden, hidden),
        (&net.l2, output, hidden),
    ] {
        dimension(rows, layer.out_dim)?;
        dimension(cols, layer.in_dim)?;
        dimension(size(rows, cols)?, layer.w.len())?;
        dimension(rows, layer.b.len())?;
        check_values(&layer.w)?;
        check_values(&layer.b)?;
    }
    Ok(())
}

/// Inference artifact. Deserialization validates all network dimensions and parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "Artifact")]
pub struct FrozenPfn(Artifact);

impl TryFrom<Artifact> for FrozenPfn {
    type Error = SbiError;
    fn try_from(mut a: Artifact) -> Result<Self> {
        if a.continuous_steps > a.train_steps
            || a.schema != FROZEN_SCHEMA
            || a.train_tasks < a.train_steps
            || (a.train_steps == 0 && a.train_tasks != 0)
        {
            return Err(invalid("incompatible frozen PFN metadata"));
        }
        let cfg = &a.config;
        cfg.validate()?;
        validate_network(&a.gate, GATE_WIDTH, cfg.hidden_dim, 1)?;
        validate_network(&a.head, HEAD_WIDTH, cfg.hidden_dim, cfg.n_interior_bars + 2)?;
        if a.binary_head.is_none() {
            a.continuous_steps = a.train_steps;
        }
        let gate = a.binary_gate.get_or_insert_with(|| a.gate.clone());
        let head = a.binary_head.get_or_insert_with(|| binary_copy(&a.head));
        validate_network(gate, GATE_WIDTH, cfg.hidden_dim, 1)?;
        validate_network(head, HEAD_WIDTH, cfg.hidden_dim, 2)?;
        Ok(Self(a))
    }
}

/// Context cache. Neither direction selection nor the gate can access a query label.
#[derive(Debug)]
pub struct Conditioned<'a> {
    model: &'a Artifact,
    process: Process,
    empty: bool,
    scale: ResponseScale,
    grid: Grid,
    dim: usize,
    latent: bool,
    gate_tokens: Vec<f64>,
    offsets: Vec<f64>,
    gate: Vec<f64>,
}

pub(super) fn log_softmax(row: &mut [f64]) -> Result<()> {
    check_values(row)?;
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut *row {
        *x -= max;
    }
    let norm = log_sum_exp(row);
    for x in &mut *row {
        *x = finite(*x - norm)?;
    }
    Ok(())
}

fn probabilities(logits: &[f64]) -> Vec<f64> {
    logits.iter().map(|x| x.exp()).collect()
}

impl FrozenPfn {
    #[must_use]
    pub fn train_steps(&self) -> u64 {
        self.0.train_steps
    }
    #[must_use]
    pub fn train_tasks(&self) -> u64 {
        self.0.train_tasks
    }
    #[must_use]
    pub fn config(&self) -> &PfnConfig {
        &self.0.config
    }

    /// # Errors
    /// Rejects inconsistent context rows, priors, unsupported state layouts and failed solves.
    pub fn condition(&self, c: &Context, s: &VisibleSpec) -> Result<Conditioned<'_>> {
        Conditioned::build(&self.0, c, s, true)
    }
}

impl<'a> Conditioned<'a> {
    fn build(model: &'a Artifact, c: &Context, s: &VisibleSpec, inference: bool) -> Result<Self> {
        let cfg = &model.config;
        let grid = cfg.grid(s.response_kind);
        if s.latent && grid.binary() {
            return Err(invalid("latent contrasts require a continuous response"));
        }
        bank::check_context(c, s.feature_dim)?;
        let scale = ResponseScale::fit(&c.outcomes, s)?;
        let process = Process::fit(c, s, cfg, scale)?;
        let states = process.designs.iter().map(|d| d.states).sum::<usize>();
        let mut gate_tokens = Vec::with_capacity(states * GATE_WIDTH);
        let mut offsets = Vec::with_capacity(states);
        let mut gate = Vec::with_capacity(states);
        let trained_gate = inference && model.trained(grid.binary());
        for design in &process.designs {
            for r in 0..design.states {
                let (token, offset) = process.gate(design, r);
                gate_tokens.extend(token);
                offsets.push(offset);
            }
        }
        if inference {
            if trained_gate {
                const GATE_CHUNK: usize = 256;
                let gate_net = model.networks(grid.binary()).0;
                let mut residuals = vec![0.0; GATE_CHUNK.min(states)];
                let mut ws = ResMlpBatchWorkspace::new();
                for start in (0..states).step_by(GATE_CHUNK) {
                    let count = (states - start).min(GATE_CHUNK);
                    let res = &mut residuals[..count];
                    gate_net.forward_batch_blocked(
                        &gate_tokens[start * GATE_WIDTH..(start + count) * GATE_WIDTH],
                        count,
                        res,
                        &mut ws,
                    );
                    for (&offset, &r) in offsets[start..start + count].iter().zip(res.iter()) {
                        gate.push(offset + r);
                    }
                }
            } else {
                gate.extend_from_slice(&offsets);
            }
            log_softmax(&mut gate)?;
        }
        Ok(Self {
            model,
            process,
            empty: c.outcomes.is_empty(),
            scale,
            grid,
            dim: s.feature_dim,
            latent: s.latent,
            gate_tokens,
            offsets,
            gate,
        })
    }

    #[must_use]
    pub fn banks(&self) -> &[BankPosterior] {
        &self.process.banks
    }

    #[must_use]
    pub fn response_scale(&self) -> ResponseScale {
        self.scale
    }

    fn query_scales(&self, forecasts: &[Forecast], m: usize) -> Result<Vec<ResponseScale>> {
        if self.grid.binary() || self.empty {
            return Ok(vec![self.scale; m]);
        }
        (0..m)
            .map(|j| {
                let shift = finite(
                    forecasts
                        .iter()
                        .map(|f| f.part.log_weight.exp() * f.part.mean[j])
                        .sum(),
                )?;
                let var = finite(
                    forecasts
                        .iter()
                        .map(|f| {
                            f.part.log_weight.exp()
                                * (f.variance(j) + (f.part.mean[j] - shift).powi(2))
                        })
                        .sum(),
                )?;
                let scale = if var > 0. {
                    var.sqrt()
                } else {
                    self.scale.scale * 1e-6
                };
                if !positive(scale) {
                    return Err(numerical());
                }
                Ok(ResponseScale {
                    shift,
                    scale,
                    unit_fallback: self.scale.unit_fallback || var <= 0.,
                })
            })
            .collect()
    }

    #[allow(clippy::too_many_lines)]
    fn emissions(&self, queries: &[Query]) -> Result<Emissions> {
        bank::check_queries(queries, self.dim)?;
        let queries = self.process.queries(queries);
        let m = queries.len();
        let n = size(self.offsets.len(), m)?;
        let k = self.grid.cells();
        let needs_logits = self.gate.is_empty() || self.model.trained(self.grid.binary());
        let total_logits = size(n, k)?;
        let total_tokens = if needs_logits {
            size(n, HEAD_WIDTH)?
        } else {
            0
        };
        let forecasts = self.process.forecasts(&queries, self.latent)?;
        let scales = self.query_scales(&forecasts, m)?;

        let mut starts = Vec::with_capacity(self.process.designs.len());
        let mut first = 0;
        for design in &self.process.designs {
            starts.push(first);
            first += design.states;
        }

        let compute_design = |d_idx: usize| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
            let design = &self.process.designs[d_idx];
            let forecast = &forecasts[d_idx];
            let start = starts[d_idx];
            let rows = design.states * m;
            let mut d_tokens = if needs_logits {
                vec![0.; rows * HEAD_WIDTH]
            } else {
                vec![]
            };
            let mut d_logits = vec![0.; rows * k];
            let mut d_scores = vec![0.; rows];
            let df = forecast.student.or(forecast.part.df);
            let tail_eval = numerics::TailEvaluator::new(df);
            let inv_var_mult_sqrt = 1.0 / forecast.part.variance_multiplier().sqrt();
            for (j, &scale) in scales.iter().enumerate().take(m) {
                let projection = self.process.project_with_features(
                    design,
                    forecast,
                    &queries,
                    j,
                    self.scale,
                    scale,
                    self.latent,
                    needs_logits,
                )?;
                // The signed shifts use posterior variances. Student CDFs use
                // scatter, so undo the finite-variance multiplier on innovations.
                let mut sd = projection.innovation_sd * inv_var_mult_sqrt;
                if let Some(nu) = forecast.student.filter(|&nu| nu > 2.) {
                    sd = (sd * sd - 2. * projection.omitted / (nu * scale.scale.powi(2)))
                        .max(0.)
                        .sqrt();
                }
                let correction = if self.grid.binary() {
                    projection.logit_correction()
                } else {
                    0.
                };
                for r in 0..design.states {
                    let gate =
                        &self.gate_tokens[(start + r) * GATE_WIDTH..(start + r + 1) * GATE_WIDTH];
                    let (token, loc) =
                        projection.node(gate.try_into().map_err(|_| numerical())?, r);
                    let location = loc + correction;
                    let local_idx = r * m + j;
                    if needs_logits {
                        check_values(&token)?;
                        d_tokens[local_idx * HEAD_WIDTH..(local_idx + 1) * HEAD_WIDTH]
                            .copy_from_slice(&token);
                    }
                    let logits = &mut d_logits[local_idx * k..(local_idx + 1) * k];
                    baseline_with_evaluator(
                        &self.grid,
                        location,
                        sd,
                        tail_eval,
                        logits,
                        needs_logits,
                    )?;
                    d_scores[local_idx] = if self.grid.binary() {
                        sigmoid(location)
                    } else {
                        location
                    };
                }
            }
            Ok((d_tokens, d_logits, d_scores))
        };

        #[cfg(feature = "parallel")]
        let per_design: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..self.process.designs.len())
            .into_par_iter()
            .map(compute_design)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let per_design: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..self.process.designs.len())
            .map(compute_design)
            .collect::<Result<Vec<_>>>()?;

        let mut tokens = if needs_logits {
            Vec::with_capacity(total_tokens)
        } else {
            vec![]
        };
        let mut logits = Vec::with_capacity(total_logits);
        let mut scores = Vec::with_capacity(n);
        for (dt, dl, ds) in per_design {
            if needs_logits {
                tokens.extend_from_slice(&dt);
            }
            logits.extend_from_slice(&dl);
            scores.extend_from_slice(&ds);
        }
        Ok(Emissions {
            forecasts,
            tokens,
            logits,
            scores,
            scales,
        })
    }

    fn continuous(
        &self,
        forecasts: Vec<Forecast>,
        shifts: &[f64],
        m: usize,
    ) -> Result<Option<EllipticalMixture>> {
        let cfg = &self.model.config;
        if !cfg.emit_continuous_law
            || self.grid.binary()
            || matches!(cfg.mode, PfnMode::Diagonal | PfnMode::Balanced)
        {
            return Ok(None);
        }
        let mut parts = vec![];
        let mut adjustments =
            (cfg.mode == PfnMode::Learned && self.model.continuous_steps > 0).then(Vec::new);
        let mut first = 0;
        for (design, forecast) in self.process.designs.iter().zip(forecasts) {
            let end = first + design.states;
            let adjustment = adjustments.as_ref().map(|_| {
                let gate = log_sum_exp(&self.gate[first..end]) - design.log_weight;
                let displacement = (0..m)
                    .map(|j| {
                        let shift = (first..end).map(|r| shifts[r * m + j]).sum::<f64>()
                            / design.states as f64;
                        0.5 * shift.tanh()
                    })
                    .collect::<Vec<_>>();
                let scatter = forecast
                    .student
                    .is_none()
                    .then(|| (0..m).map(|j| forecast.scatter(j)).collect::<Vec<_>>());
                (gate, displacement, scatter)
            });
            let components = if let Some(nu) = forecast.student {
                forecast.part.student_noise(nu)?
            } else {
                vec![forecast.part]
            };
            if let (Some(a), Some((gate, shifts, scatter))) = (&mut adjustments, adjustment) {
                for part in &components {
                    let delta = shifts
                        .iter()
                        .enumerate()
                        .map(|(j, shift)| {
                            shift
                                * scatter
                                    .as_ref()
                                    .map_or_else(|| part.scatter(j), |s| s[j])
                                    .sqrt()
                        })
                        .collect();
                    a.push((gate, delta));
                }
            }
            parts.extend(components);
            first = end;
        }
        EllipticalMixture::assemble(parts, self.latent, adjustments).map(Some)
    }

    /// # Errors
    /// Requires a nonempty, finite query block aligned with every candidate design.
    #[allow(clippy::too_many_lines)]
    pub fn predict(&self, queries: &[Query]) -> Result<JointPrediction> {
        let cfg = &self.model.config;
        let mut data = self.emissions(queries)?;
        let (r, m, k) = (self.gate.len(), queries.len(), self.grid.cells());
        let gate = probabilities(&self.gate);
        let head = self.model.networks(self.grid.binary()).1;
        let mut shifts = vec![0.; r * m];
        if !data.tokens.is_empty() {
            const HEAD_CHUNK: usize = 256;
            let n_rows = r * m;
            let out_dim = head.out_dim;
            let chunk_cap = HEAD_CHUNK.min(n_rows);
            let mut residuals = vec![0.; chunk_cap * out_dim];
            let mut head_ws = ResMlpBatchWorkspace::new();
            let cell_means: Vec<f64> = self
                .grid
                .cell_moments()
                .into_iter()
                .map(|c| c.mean)
                .collect();
            for start in (0..n_rows).step_by(HEAD_CHUNK) {
                let count = (n_rows - start).min(HEAD_CHUNK);
                let chunk_res = &mut residuals[..count * out_dim];
                head.forward_batch_blocked(
                    &data.tokens[start * HEAD_WIDTH..(start + count) * HEAD_WIDTH],
                    count,
                    chunk_res,
                    &mut head_ws,
                );
                for ((residual, logits), shift) in chunk_res
                    .chunks_exact(out_dim)
                    .zip(data.logits[start * k..(start + count) * k].chunks_exact_mut(k))
                    .zip(&mut shifts[start..start + count])
                {
                    // The first moment of the learned cell tilt gives a query-local
                    // shift. Only trained heads produce tokens at inference.
                    let mut base_mean = 0.0;
                    for (&l, &cm) in logits.iter().zip(&cell_means) {
                        base_mean += l.exp() * cm;
                    }
                    *shift = -base_mean;
                    for (l, &delta) in logits.iter_mut().zip(residual) {
                        *l += delta;
                    }
                    log_softmax(logits)?;
                    let mut tilted_mean = 0.0;
                    for (l, &cm) in logits.iter_mut().zip(&cell_means) {
                        let p = l.exp();
                        tilted_mean += p * cm;
                        *l = p;
                    }
                    *shift += tilted_mean;
                }
            }
        }
        let (gate_counts, counts) = match cfg.mode {
            PfnMode::Analytic | PfnMode::Learned => {
                #[cfg(feature = "parallel")]
                let counts: Vec<u64> = {
                    let rows: Vec<Vec<u64>> = data
                        .logits
                        .par_chunks_exact(k)
                        .map(quantize)
                        .collect::<Result<Vec<_>>>()?;
                    let mut flat = Vec::with_capacity(data.logits.len());
                    for row in rows {
                        flat.extend_from_slice(&row);
                    }
                    flat
                };
                #[cfg(not(feature = "parallel"))]
                let counts: Vec<u64> = {
                    let mut flat = Vec::with_capacity(data.logits.len());
                    for row in data.logits.chunks_exact(k) {
                        flat.extend(quantize(row)?);
                    }
                    flat
                };
                (quantize(&gate)?, counts)
            }
            PfnMode::Diagonal | PfnMode::Balanced => {
                let mut counts = vec![0; data.logits.len()];
                for j in 0..m {
                    let mut marginal = vec![0.; k];
                    let mut scores = Vec::with_capacity(r);
                    for (state, &p) in gate.iter().enumerate() {
                        let row = state * m + j;
                        scores.push(data.scores[row]);
                        for (v, &w) in marginal
                            .iter_mut()
                            .zip(&data.logits[row * k..(row + 1) * k])
                        {
                            *v += p * w;
                        }
                    }
                    // One quantization of the baseline. Transport never touches
                    // the positivity transform a second time.
                    let d = quantize(&marginal)?;
                    let rows = if cfg.mode == PfnMode::Diagonal {
                        vec![d; r]
                    } else {
                        balanced(&self.grid, &d, &scores, &gate, cfg.balanced_rho)?
                    };
                    for (state, row) in rows.iter().enumerate() {
                        let start = (state * m + j) * k;
                        counts[start..start + k].copy_from_slice(row);
                    }
                }
                (quantize(&vec![1.; r])?, counts)
            }
        };
        let unit_fallback = data.scales.iter().any(|s| s.unit_fallback);
        let table = PredictionTable {
            dyadic_m: DYADIC_M,
            n_states: r,
            n_queries: m,
            n_cells: k,
            gate_counts,
            state_cell_counts: counts,
            affine_shift: data.scales.iter().map(|s| s.shift).collect(),
            affine_scale: data.scales.iter().map(|s| s.scale).collect(),
            grid: self.grid.clone(),
            unit_fallback,
        };
        let law = self.continuous(data.forecasts, &shifts, m)?;
        Ok(JointPrediction::from_table(table)?
            .with_process(law)
            .with_events(queries.iter().map(|q| q.event_id).collect()))
    }
}

struct Emissions {
    forecasts: Vec<Forecast>,
    tokens: Vec<f64>,
    logits: Vec<f64>,
    scores: Vec<f64>,
    scales: Vec<ResponseScale>,
}

#[cfg(test)]
pub(super) fn baseline(
    grid: &Grid,
    location: f64,
    sd: f64,
    df: Option<f64>,
    row: &mut [f64],
    as_logits: bool,
) -> Result<()> {
    baseline_with_evaluator(
        grid,
        location,
        sd,
        numerics::TailEvaluator::new(df),
        row,
        as_logits,
    )
}

fn baseline_with_evaluator(
    grid: &Grid,
    location: f64,
    sd: f64,
    tail_eval: numerics::TailEvaluator,
    row: &mut [f64],
    as_logits: bool,
) -> Result<()> {
    finite(location)?;
    if grid.binary() {
        if as_logits {
            row.copy_from_slice(&[0., location]);
            return log_softmax(row);
        }
        row.copy_from_slice(&[sigmoid(-location), sigmoid(location)]);
    } else if sd == 0. {
        row.fill(0.);
        row[grid.grid_edges.partition_point(|&edge| edge <= location)] = 1.;
    } else {
        let inv_sd = 1.0 / sd;
        let use_reciprocal = inv_sd.is_finite() && inv_sd != 0.0;
        let mut left = f64::NEG_INFINITY;
        let mut previous = 0.;
        let mut iter = row.iter_mut().zip(
            grid.grid_edges
                .iter()
                .map(|x| {
                    if use_reciprocal {
                        (x - location) * inv_sd
                    } else {
                        (x - location) / sd
                    }
                })
                .chain([f64::INFINITY]),
        );
        for (mass, right) in &mut iter {
            if left >= 0. && previous == 0. {
                *mass = 0.;
                for (rem, _) in iter {
                    *rem = 0.;
                }
                break;
            }
            let tail = tail_eval.eval(right);
            let probability = if left >= 0. {
                previous - tail
            } else if right <= 0. {
                tail - previous
            } else {
                1. - previous - tail
            };
            *mass = finite(probability)?.max(0.);
            left = right;
            previous = tail;
        }
    }
    if as_logits {
        for p in &mut *row {
            *p = p.max(1e-12).ln();
        }
        log_softmax(row)?;
    }
    Ok(())
}

fn balanced(
    grid: &Grid,
    counts: &[u64],
    scores: &[f64],
    gate: &[f64],
    rho: Option<f64>,
) -> Result<Vec<Vec<u64>>> {
    if let Some(strength) = rho {
        return balanced_coupling_table(counts, scores, strength);
    }
    let center = dot(gate, scores);
    let target = finite(
        gate.iter()
            .zip(scores)
            .map(|(p, s)| p * (s - center).powi(2))
            .sum(),
    )?;
    if scores.iter().all(|s| (*s - scores[0]).abs() == 0.) {
        return Ok(vec![counts.to_vec(); scores.len()]);
    }
    let cell_means: Vec<f64> = grid.cell_moments().into_iter().map(|c| c.mean).collect();
    let inv_m = 1.0 / M;
    let mut best = Vec::new();
    let mut error = f64::INFINITY;
    for step in 0..=8 {
        let rows = balanced_coupling_table(counts, scores, f64::from(step) / 8.)?;
        let means: Vec<f64> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&cell_means)
                    .map(|(&v, &cm)| cm * (v as f64 * inv_m))
                    .sum()
            })
            .collect();
        let mean = means.iter().sum::<f64>() / means.len() as f64;
        let var = means.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / means.len() as f64;
        let difference = finite((var - target).abs())?;
        if difference < error {
            best = rows;
            error = difference;
        }
    }
    Ok(best)
}

/// Smooth negative log likelihood per response and derivatives with respect
/// to the original (unnormalized) gate and emission logits.
pub(super) fn loss_grad(
    gate: &mut [f64],
    head: &mut [f64],
    cells: &[usize],
    diagonal: bool,
) -> Result<f64> {
    let m = cells.len();
    let k = head.len() / (m * gate.len());
    let inv = 1. / m as f64;
    log_softmax(gate)?;
    for row in head.chunks_exact_mut(k) {
        log_softmax(row)?;
    }
    let mut scores = gate.to_vec();
    let mut gate_grad = vec![0.; gate.len()];
    let mut loss = 0.;
    let blocks = if diagonal { m } else { 1 };
    for block in 0..blocks {
        let span = if diagonal { block..block + 1 } else { 0..m };
        for (r, score) in scores.iter_mut().enumerate() {
            *score = gate[r];
            for j in span.clone() {
                *score += head[(r * m + j) * k + cells[j]];
            }
        }
        loss -= log_sum_exp(&scores) * inv;
        log_softmax(&mut scores)?;
        for (r, score) in scores.iter().enumerate() {
            let gamma = score.exp();
            gate_grad[r] += (gate[r].exp() - gamma) * inv;
            for j in span.clone() {
                let start = (r * m + j) * k;
                for (i, h) in head[start..start + k].iter_mut().enumerate() {
                    *h = gamma * (h.exp() - f64::from(i == cells[j])) * inv;
                }
            }
        }
    }
    gate.copy_from_slice(&gate_grad);
    finite(loss)
}

#[derive(Clone, Debug)]
pub struct DeFinettiEpistemicPFN(Artifact);

/// Private workspaces and optimizer moments, deliberately excluded from artifacts.
#[derive(Clone, Debug)]
pub struct TrainingState {
    continuous: Optimizer,
    binary: Optimizer,
    dimensions: (usize, usize),
    step: u64,
}

#[derive(Clone, Debug)]
struct Optimizer {
    adam: AdamState,
    gate: ResMlpBatchWorkspace,
    head: ResMlpBatchWorkspace,
    gate_grad: ResMlpGrads,
    head_grad: ResMlpGrads,
}

impl Optimizer {
    fn new((gate, head): (&ResMlp, &ResMlp)) -> Self {
        Self {
            adam: AdamState::new(head.param_count() + gate.param_count()),
            gate: ResMlpBatchWorkspace::new(),
            head: ResMlpBatchWorkspace::new(),
            gate_grad: ResMlpGrads::zeros_like(gate),
            head_grad: ResMlpGrads::zeros_like(head),
        }
    }

    fn update(&mut self, cfg: &PfnConfig, gate: &mut ResMlp, head: &mut ResMlp) -> Result<()> {
        let sq = finite(self.gate_grad.grad_sq_norm() + self.head_grad.grad_sq_norm())?;
        let step = self
            .adam
            .begin_step(sq, cfg.lr, cfg.weight_decay, cfg.max_grad_norm)
            .ok_or_else(numerical)?;
        let mut offset = 0;
        gate.adam_step(&self.gate_grad, &mut self.adam, &mut offset, step);
        head.adam_step(&self.head_grad, &mut self.adam, &mut offset, step);
        dimension(gate.param_count() + head.param_count(), offset)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct BatchStats {
    pub mean_loss: f64,
    pub n_tasks: usize,
    pub total_steps: u64,
    pub total_tasks: u64,
}

#[derive(Default)]
struct Batch {
    gate_inputs: Vec<f64>,
    head_inputs: Vec<f64>,
    blocks: Vec<Block>,
}

struct Block {
    offsets: Vec<f64>,
    logits: Vec<f64>,
    cells: Vec<usize>,
    shape: f64,
    k: usize,
}

impl Batch {
    fn push(&mut self, model: &Artifact, task: &TrainingTask) -> Result<()> {
        dimension(task.queries.len(), task.outcomes.len())?;
        let cache = Conditioned::build(model, &task.context, &task.spec, false)?;
        let next_gate = self
            .gate_inputs
            .len()
            .checked_add(cache.gate_tokens.len())
            .ok_or_else(|| invalid("PFN dense array exceeds 2^24 elements"))?;
        size(1, next_gate)?;
        let task_rows = size(cache.offsets.len(), task.queries.len())?;
        let next_rows = (self.head_inputs.len() / HEAD_WIDTH)
            .checked_add(task_rows)
            .ok_or_else(|| invalid("PFN dense array exceeds 2^24 elements"))?;
        size(next_rows, HEAD_WIDTH)?;
        size(next_rows, cache.grid.cells())?;
        size(next_rows, model.config.hidden_dim)?;
        let data = cache.emissions(&task.queries)?;
        self.gate_inputs.extend(cache.gate_tokens);
        self.head_inputs.extend(data.tokens);
        let mut shape = 0.;
        let mut cells = Vec::with_capacity(task.outcomes.len());
        for (&y, &scale) in task.outcomes.iter().zip(&data.scales) {
            let (cell, log_shape) = cache.grid.observation(scale, y)?;
            shape += log_shape;
            cells.push(cell);
        }
        self.blocks.push(Block {
            offsets: cache.offsets,
            logits: data.logits,
            cells,
            shape,
            k: cache.grid.cells(),
        });
        Ok(())
    }

    fn differentiate(
        &mut self,
        model: &Artifact,
        state: &mut Optimizer,
        binary: bool,
    ) -> Result<f64> {
        if self.blocks.is_empty() {
            return Ok(0.);
        }
        let (gate_net, head_net) = model.networks(binary);
        let r = self.gate_inputs.len() / GATE_WIDTH;
        let n = self.head_inputs.len() / HEAD_WIDTH;
        let width = head_net.out_dim;
        size(n, model.config.hidden_dim)?;
        let mut gate = vec![0.; r];
        let mut head = vec![0.; size(n, width)?];
        gate_net.forward_batch_cached(&self.gate_inputs, r, &mut gate, &mut state.gate);
        head_net.forward_batch_cached(&self.head_inputs, n, &mut head, &mut state.head);
        let mut first = 0;
        let mut row = 0;
        let mut total = 0.;
        let inv = 1. / self.blocks.len() as f64;
        for block in &mut self.blocks {
            let states = block.offsets.len();
            let rows = states * block.cells.len();
            let gates = &mut gate[first..first + states];
            let emissions = &mut head[row * width..(row + rows) * width];
            for (g, &offset) in gates.iter_mut().zip(&block.offsets) {
                *g += offset;
            }
            for (base, delta) in block
                .logits
                .chunks_exact_mut(block.k)
                .zip(emissions.chunks_exact(width))
            {
                for (x, y) in base.iter_mut().zip(delta) {
                    *x += y;
                }
            }
            total += inv
                * (loss_grad(
                    gates,
                    &mut block.logits,
                    &block.cells,
                    model.config.mode == PfnMode::Diagonal,
                )? - block.shape / block.cells.len() as f64);
            for g in gates {
                *g *= inv;
            }
            for (grad, out) in block.logits.iter().zip(emissions) {
                *out = *grad * inv;
            }
            first += states;
            row += rows;
        }
        finite(total)?;
        state.gate_grad.zero();
        state.head_grad.zero();
        let mut dx = vec![0.; self.head_inputs.len()];
        gate_net.backward_batch_accum(
            &self.gate_inputs,
            &gate,
            r,
            &mut state.gate,
            &mut state.gate_grad,
            &mut dx[..self.gate_inputs.len()],
        );
        head_net.backward_batch_accum(
            &self.head_inputs,
            &head,
            n,
            &mut state.head,
            &mut state.head_grad,
            &mut dx,
        );
        Ok(total)
    }
}

impl DeFinettiEpistemicPFN {
    /// # Errors
    /// Requires a valid grid, state layout and optimizer configuration.
    pub fn new(config: PfnConfig, rng: &mut Substream) -> Result<Self> {
        config.validate()?;
        let gate = ResMlp::new(GATE_WIDTH, config.hidden_dim, 1, 0., rng);
        let head = ResMlp::new(
            HEAD_WIDTH,
            config.hidden_dim,
            config.n_interior_bars + 2,
            0.,
            rng,
        );
        Ok(Self(Artifact {
            schema: FROZEN_SCHEMA.into(),
            config,
            binary_head: Some(binary_copy(&head)),
            binary_gate: Some(gate.clone()),
            continuous_steps: 0,
            gate,
            head,
            train_steps: 0,
            train_tasks: 0,
        }))
    }

    #[must_use]
    pub fn training_state(&self) -> TrainingState {
        let model = &self.0;
        TrainingState {
            continuous: Optimizer::new(model.networks(false)),
            binary: Optimizer::new(model.networks(true)),
            dimensions: (model.head.hidden_dim, model.head.out_dim),
            step: model.train_steps,
        }
    }

    /// Take one clipped `AdamW` step, averaging per-response log losses across tasks.
    ///
    /// # Errors
    /// Rejects training-free modes, invalid data, mismatched optimizer state and nonfinite gradients.
    pub fn train_batch(
        &mut self,
        tasks: &[TrainingTask],
        state: &mut TrainingState,
    ) -> Result<BatchStats> {
        let model = &mut self.0;
        let cfg = &model.config;
        if !matches!(cfg.mode, PfnMode::Learned | PfnMode::Diagonal) {
            return Err(invalid("analytic and balanced modes are training-free"));
        }
        if tasks.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "empty PFN batch".into(),
            });
        }
        if state.step != model.train_steps
            || state.dimensions != (model.head.hidden_dim, model.head.out_dim)
        {
            return Err(invalid("mismatched optimizer state"));
        }
        let mut continuous = Batch::default();
        let mut binary = Batch::default();
        for task in tasks {
            if task.spec.response_kind == super::ResponseKind::Bernoulli {
                binary.push(model, task)?;
            } else {
                continuous.push(model, task)?;
            }
        }
        let c = continuous.differentiate(model, &mut state.continuous, false)?;
        let b = binary.differentiate(model, &mut state.binary, true)?;
        let mean_loss = finite(
            (c * continuous.blocks.len() as f64 + b * binary.blocks.len() as f64)
                / tasks.len() as f64,
        )?;
        if !continuous.blocks.is_empty() {
            state
                .continuous
                .update(cfg, &mut model.gate, &mut model.head)?;
            model.continuous_steps += 1;
        }
        if !binary.blocks.is_empty() {
            state.binary.update(
                cfg,
                model.binary_gate.as_mut().ok_or_else(numerical)?,
                model.binary_head.as_mut().ok_or_else(numerical)?,
            )?;
        }
        model.train_steps += 1;
        model.train_tasks += tasks.len() as u64;
        state.step = model.train_steps;
        Ok(BatchStats {
            mean_loss,
            n_tasks: tasks.len(),
            total_steps: model.train_steps,
            total_tasks: model.train_tasks,
        })
    }

    /// # Errors
    /// Rejects inconsistent or nonfinite trained parameters.
    pub fn freeze(self) -> Result<FrozenPfn> {
        FrozenPfn::try_from(self.0)
    }
}
