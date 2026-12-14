//! Frozen analytic offsets, shared residual heads and smooth block training.
use super::{
    BankCandidate, BankPosterior, Context, DYADIC_M, FROZEN_SCHEMA, GATE_WIDTH, HEAD_WIDTH,
    JointPrediction, M, PfnConfig, PfnMode, PredictionTable, Query, ResponseScale, Result,
    Substream, TrainingTask, VisibleSpec, balanced_coupling_table, bank, check_values, dimension,
    finite, invalid, law::Grid, nn, numerical, positive, quantize, size,
};
use crate::SbiError;
use nn::{AdamState, ResMlp, ResMlpBatchWorkspace, ResMlpGrads};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    config: PfnConfig,
    gate: ResMlp,
    head: ResMlp,
    train_steps: u64,
    train_tasks: u64,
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
    fn try_from(a: Artifact) -> Result<Self> {
        if a.schema != FROZEN_SCHEMA
            || a.train_tasks < a.train_steps
            || (a.train_steps == 0 && a.train_tasks != 0)
        {
            return Err(invalid("incompatible frozen PFN metadata"));
        }
        let cfg = &a.config;
        cfg.validate()?;
        validate_network(&a.gate, GATE_WIDTH, cfg.hidden_dim, 1)?;
        validate_network(&a.head, HEAD_WIDTH, cfg.hidden_dim, cfg.n_interior_bars + 2)?;
        Ok(Self(a))
    }
}

/// Context cache. Neither direction selection nor the gate can access a query label.
#[derive(Debug)]
pub struct Conditioned<'a> {
    model: &'a Artifact,
    banks: Vec<BankPosterior>,
    scale: ResponseScale,
    grid: Grid,
    dim: usize,
    latent: bool,
    gate_tokens: Vec<f64>,
    offsets: Vec<f64>,
    gate: Vec<f64>,
}

fn log_softmax(row: &mut [f64]) -> Result<()> {
    check_values(row)?;
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut *row {
        *x -= max;
    }
    let norm = nn::log_sum_exp(row);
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
        let candidates = if s.bank_candidates.is_empty() {
            vec![BankCandidate {
                prior_weight: 1.,
                context_features: c.features.clone(),
                ..BankCandidate::default()
            }]
        } else {
            s.bank_candidates.clone()
        };
        let count = candidates.len();
        // Allocate whole sign pairs. A large bank gets at least one pair per
        // design, even when the requested pilot budget was smaller.
        let stride = if cfg.n_states == 1 { 1 } else { 2 };
        let mut states = cfg.n_states.max(size(count, stride)?);
        if cfg.mode == PfnMode::Balanced {
            states = states.next_power_of_two();
        }
        size(states, HEAD_WIDTH)?;
        let pairs = states / stride;
        let mut banks = Vec::with_capacity(count);
        let mut gate_tokens = Vec::with_capacity(states * GATE_WIDTH);
        let mut offsets = Vec::with_capacity(states);
        let mut gate = Vec::with_capacity(states);
        for (i, candidate) in candidates.into_iter().enumerate() {
            let n = stride * (pairs / count + usize::from(i < pairs % count));
            let bank = BankPosterior::fit(c, s, candidate, n, scale)?;
            for r in 0..n {
                let (token, offset) = bank.gate(r);
                gate_tokens.extend(token);
                offsets.push(offset);
                if inference {
                    let mut residual = [0.];
                    if matches!(cfg.mode, PfnMode::Learned | PfnMode::Diagonal) {
                        model.gate.forward(&token, &mut residual);
                    }
                    gate.push(offset + residual[0]);
                }
            }
            banks.push(bank);
        }
        if inference {
            log_softmax(&mut gate)?;
        }
        Ok(Self {
            model,
            banks,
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
        &self.banks
    }

    #[must_use]
    pub fn response_scale(&self) -> ResponseScale {
        self.scale
    }

    fn query_scales(&self, queries: &[Query]) -> Result<Vec<ResponseScale>> {
        if !self.latent {
            return Ok(vec![self.scale; queries.len()]);
        }
        let mut bank_logits: Vec<f64> = self
            .banks
            .iter()
            .map(|b| b.log_evidence + b.candidate.prior_weight.ln())
            .collect();
        log_softmax(&mut bank_logits)?;
        let weights = probabilities(&bank_logits);
        let mut scales = Vec::with_capacity(queries.len());
        let mut moments = Vec::with_capacity(self.banks.len());
        for j in 0..queries.len() {
            moments.clear();
            let mut shift = 0.;
            for (bank, &w) in self.banks.iter().zip(&weights) {
                let (mu, var) = bank.latent_moments(queries, j)?;
                shift += w * mu;
                moments.push((w, mu, var));
            }
            shift = finite(shift)?;
            let var = finite(
                moments
                    .iter()
                    .map(|&(w, mu, v)| w * (v + (mu - shift).powi(2)))
                    .sum(),
            )?;
            let (scale, unit_fallback) = if positive(var.sqrt()) {
                (var.sqrt(), false)
            } else {
                (self.scale.scale * 1e-6, true)
            };
            if !positive(scale) {
                return Err(numerical());
            }
            scales.push(ResponseScale {
                shift,
                scale,
                unit_fallback,
            });
        }
        Ok(scales)
    }

    fn emissions(&self, queries: &[Query]) -> Result<Emissions> {
        bank::check_queries(queries, self.dim)?;
        let scales = self.query_scales(queries)?;
        let n = size(self.offsets.len(), queries.len())?;
        let k = self.grid.cells();
        let mut emission = Emissions {
            tokens: vec![0.; size(n, HEAD_WIDTH)?],
            logits: vec![0.; size(n, k)?],
            scores: vec![0.; n],
            scales,
        };
        let mut first = 0;
        for bank in &self.banks {
            for j in 0..queries.len() {
                let projection =
                    bank.project(queries, j, self.scale, emission.scales[j], self.latent)?;
                for r in 0..bank.states {
                    let (gate, _) = bank.gate(r);
                    let (token, location) = projection.node(&gate, r);
                    check_values(&token)?;
                    let idx = (first + r) * queries.len() + j;
                    emission.tokens[idx * HEAD_WIDTH..(idx + 1) * HEAD_WIDTH]
                        .copy_from_slice(&token);
                    let logits = &mut emission.logits[idx * k..(idx + 1) * k];
                    baseline(&self.grid, location, projection.innovation_sd, logits)?;
                    emission.scores[idx] = if self.grid.binary() {
                        nn::sigmoid(location)
                    } else {
                        location
                    };
                }
            }
            first += bank.states;
        }
        Ok(emission)
    }

    /// # Errors
    /// Requires a nonempty, finite query block aligned with every candidate design.
    pub fn predict(&self, queries: &[Query]) -> Result<JointPrediction> {
        let cfg = &self.model.config;
        let mut data = self.emissions(queries)?;
        let (r, m, k) = (self.gate.len(), queries.len(), self.grid.cells());
        let gate = probabilities(&self.gate);
        let mut residual = vec![0.; self.model.head.out_dim];
        for (input, logits) in data
            .tokens
            .as_chunks::<HEAD_WIDTH>()
            .0
            .iter()
            .zip(data.logits.chunks_exact_mut(k))
        {
            // Fixed row kernel for bitwise invariance under batching and deletion.
            if matches!(cfg.mode, PfnMode::Learned | PfnMode::Diagonal) {
                self.model.head.forward(input, &mut residual);
                for (l, &delta) in logits.iter_mut().zip(&residual) {
                    *l += delta;
                }
            }
            log_softmax(logits)?;
            for l in logits {
                *l = l.exp();
            }
        }
        let (gate_counts, counts) = match cfg.mode {
            PfnMode::Analytic | PfnMode::Learned => {
                let mut counts = Vec::with_capacity(data.logits.len());
                for row in data.logits.chunks_exact(k) {
                    counts.extend(quantize(row)?);
                }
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
        Ok(JointPrediction::from_table(table)?
            .with_events(queries.iter().map(|q| q.event_id).collect()))
    }
}

struct Emissions {
    tokens: Vec<f64>,
    logits: Vec<f64>,
    scores: Vec<f64>,
    scales: Vec<ResponseScale>,
}

fn baseline(grid: &Grid, location: f64, sd: f64, logits: &mut [f64]) -> Result<()> {
    if grid.binary() {
        logits.copy_from_slice(&[0., location]);
    } else {
        // Evaluate positive-side differences as survival differences. The
        // training floor is separate from the deployed one-ticket minimum.
        let rate = std::f64::consts::PI / (3f64.sqrt() * sd);
        let mut left = f64::NEG_INFINITY;
        for (l, right) in logits.iter_mut().zip(
            grid.grid_edges
                .iter()
                .map(|&x| (x - location) * rate)
                .chain([f64::INFINITY]),
        ) {
            let mass = if left > 0. {
                nn::sigmoid(-left) - nn::sigmoid(-right)
            } else {
                nn::sigmoid(right) - nn::sigmoid(left)
            };
            *l = finite(mass)?.max(1e-12).ln();
            left = right;
        }
    }
    log_softmax(logits)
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
    let center = bank::dot(gate, scores);
    let target = finite(
        gate.iter()
            .zip(scores)
            .map(|(p, s)| p * (s - center).powi(2))
            .sum(),
    )?;
    if scores.iter().all(|s| (*s - scores[0]).abs() == 0.) {
        return Ok(vec![counts.to_vec(); scores.len()]);
    }
    let mut best = Vec::new();
    let mut error = f64::INFINITY;
    for step in 0..=8 {
        let rows = balanced_coupling_table(counts, scores, f64::from(step) / 8.)?;
        let means: Vec<f64> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, &v)| grid.cell(i).mean * (v as f64 / M))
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
        loss -= nn::log_sum_exp(&scores) * inv;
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
    adam: AdamState,
    gate: ResMlpBatchWorkspace,
    head: ResMlpBatchWorkspace,
    gate_grad: ResMlpGrads,
    head_grad: ResMlpGrads,
    dimensions: (usize, usize),
    step: u64,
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
        let data = cache.emissions(&task.queries)?;
        size(1, self.gate_inputs.len() + cache.gate_tokens.len())?;
        size(1, self.head_inputs.len() + data.tokens.len())?;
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

    fn differentiate(&mut self, model: &Artifact, state: &mut TrainingState) -> Result<f64> {
        let r = self.gate_inputs.len() / GATE_WIDTH;
        let n = self.head_inputs.len() / HEAD_WIDTH;
        let width = model.head.out_dim;
        size(n, model.config.hidden_dim)?;
        let mut gate = vec![0.; r];
        let mut head = vec![0.; size(n, width)?];
        model
            .gate
            .forward_batch_cached(&self.gate_inputs, r, &mut gate, &mut state.gate);
        model
            .head
            .forward_batch_cached(&self.head_inputs, n, &mut head, &mut state.head);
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
            // The binary head shares the first two outputs. Padded logits have no gradient.
            emissions.fill(0.);
            for (grad, out) in block
                .logits
                .chunks_exact(block.k)
                .zip(emissions.chunks_exact_mut(width))
            {
                for (x, y) in grad.iter().zip(out) {
                    *y = x * inv;
                }
            }
            first += states;
            row += rows;
        }
        finite(total)?;
        state.gate_grad.zero();
        state.head_grad.zero();
        let mut dx = vec![0.; self.head_inputs.len()];
        model.gate.backward_batch_accum(
            &self.gate_inputs,
            &gate,
            r,
            &mut state.gate,
            &mut state.gate_grad,
            &mut dx[..self.gate_inputs.len()],
        );
        model.head.backward_batch_accum(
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
            adam: AdamState::new(model.head.param_count() + model.gate.param_count()),
            gate: ResMlpBatchWorkspace::new(),
            head: ResMlpBatchWorkspace::new(),
            gate_grad: ResMlpGrads::zeros_like(&model.gate),
            head_grad: ResMlpGrads::zeros_like(&model.head),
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
        let mut batch = Batch::default();
        for task in tasks {
            batch.push(model, task)?;
        }
        let mean_loss = batch.differentiate(model, state)?;
        let sq = finite(state.gate_grad.grad_sq_norm() + state.head_grad.grad_sq_norm())?;
        let step = state
            .adam
            .begin_step(sq, cfg.lr, cfg.weight_decay, cfg.max_grad_norm)
            .ok_or_else(numerical)?;
        let mut offset = 0;
        model
            .gate
            .adam_step(&state.gate_grad, &mut state.adam, &mut offset, step);
        model
            .head
            .adam_step(&state.head_grad, &mut state.adam, &mut offset, step);
        dimension(model.gate.param_count() + model.head.param_count(), offset)?;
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
