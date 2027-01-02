//! The model of `p(θ | y_obs, y_rep)`: every observed factor twice, every latent once.
//!
//! # Rewrite
//!
//! Posterior SBC (Säilynoja, Bürkner, Vehtari 2025) draws `θ* ~ p(θ | y_obs)` and
//! `y_rep ~ p(y | θ*)`, then ranks `θ*` among draws from
//!
//! ```text
//! p(θ | y_obs, y_rep) ∝ p(θ) · p(y_obs | θ) · p(y_rep | θ).
//! ```
//!
//! Given `(y_obs, y_rep)`, `θ*` is itself a draw from this density, so its rank is uniform.
//! That holds only if both data sets see the *same* `θ`, group effects included. For an
//! observed factor plated over `D`,
//!
//! ```text
//! ∏_{j ∈ D} p(y_j | f_j(θ))     becomes     ∏_{i ∈ D__rep} p(y__rep_i | f_{src(i)}(θ)),
//! ```
//!
//! with a fresh dimension `|D__rep| = 2|D|`, `src(i) = i mod |D|`, and
//! `y__rep = (y_obs, y_rep)`. `D` keeps its size, so a parameter indexed by `D` (Eight Schools:
//! one observation per school) is gathered through `src` and never duplicated. Covariates
//! over `D` are repeated: `x__rep_i = x_{src(i)}`.

use crate::effects::{any_reachable, is_ref_to, operands, root_var_id};
use crate::sbc::SeqSbcPolicy;
use numenomics_model::{
    Atom, CheckedModel, Dim, DimId, DimKind, DistModifier, Dtype, ExprId, ExprKind, Factor,
    FactorId, FactorKind, FactorRole, LinOp, Literal, MapOp, Model, ScanOutput, Size, Stage,
    Support, Ty, VarDecl, VarId, VarKind, check_model,
};
use numenomics_passes::BoundData;
use std::collections::{BTreeMap, BTreeSet};

const SUFFIX: &str = "__rep";

/// A model whose observed factors cover the observed and one replicated data set.
#[derive(Debug, Clone)]
pub(crate) struct ReplicatedModel {
    pub(crate) model: Model,
    dims: Vec<ReplicatedDim>,
    /// Data variables of the original model that have a copy over a `Set`-replicated dimension.
    data: Vec<ReplicatedData>,
    /// `Seq` dimensions replicated as independent chains (`SeqSbcPolicy::IndependentSequence`).
    seq_independent: Vec<SeqIndependentDim>,
    /// `Seq` dimensions extended via prefix continuation (`SeqSbcPolicy::PrefixContinuation`).
    seq_continued: Vec<SeqContinuedDim>,
}

#[derive(Debug, Clone)]
struct ReplicatedDim {
    source: Dim,
    /// Dimension `D__rep`; also its size name.
    name: String,
    /// Index variable `src: index[D][D__rep]`.
    index_name: String,
}

#[derive(Debug, Clone)]
struct ReplicatedData {
    source: VarDecl,
    name: String,
    axis: usize,
    is_target: bool,
}

#[derive(Debug, Clone)]
struct SeqIndependentDim {
    source: Dim,
    /// Fresh `Seq` dimension `D__rep`.
    name: String,
    /// Local latent `(original_name, replicated_name)` pairs regenerated on `D__rep`.
    local_latents: Vec<(String, String)>,
    /// Data variables (observed targets and covariates) cloned onto `D__rep`.
    data: Vec<SeqIndependentData>,
}

#[derive(Debug, Clone)]
struct SeqIndependentData {
    source: VarDecl,
    name: String,
    is_target: bool,
}

/// Metadata for a `Seq` dimension extended in-place under [`SeqSbcPolicy::PrefixContinuation`].
#[derive(Debug, Clone)]
pub(crate) struct SeqContinuedDim {
    pub(crate) source: Dim,
    pub(crate) horizon: Option<usize>,
    /// Local latent parameters indexed by `source.id`.
    pub(crate) local_latents: Vec<VarDecl>,
    /// Local observed target data variables indexed by `source.id`.
    pub(crate) local_targets: Vec<VarDecl>,
    /// Observed factors plated over `source.id`, paired with the axis of `source.id` in `plates`.
    pub(crate) observed_factors: Vec<(FactorId, usize)>,
}

enum FactorReplication {
    SetPlate(DimId),
    SeqIndependent(DimId),
    SeqContinuation(DimId, usize),
}

impl ReplicatedModel {
    /// Builds a replicated model using only exchangeable `Set` plates (refusing `Seq` plates).
    ///
    /// # Errors
    /// Returns an error if an observed factor has no exchangeable plate, if the outcome is also
    /// read outside its own likelihood, or if the likelihood couples elements of the plate.
    #[cfg(test)]
    pub(crate) fn build(model: &Model) -> Result<Self, String> {
        Self::build_with_policy(model, None)
    }

    /// Builds a replicated model, applying `seq_policy` to observed factors plated over a `Seq`
    /// dimension.
    ///
    /// # Errors
    /// Returns an error if an observed factor has no supported plate, if a `Seq`-only observed
    /// factor is encountered with `seq_policy == None`, or if the model violates the structural
    /// preconditions of the chosen policy.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn build_with_policy(
        model: &Model,
        seq_policy: Option<SeqSbcPolicy>,
    ) -> Result<Self, String> {
        let checked = check_model(model).map_err(|errors| {
            errors
                .first()
                .map_or_else(|| "model check failed".to_owned(), ToString::to_string)
        })?;

        // First classify how every observed factor will be replicated.
        let mut factor_plans: Vec<(usize, FactorReplication)> = Vec::new();
        let mut seq_indep_dims: Vec<DimId> = Vec::new();
        let mut seq_cont_dims: Vec<DimId> = Vec::new();
        let mut seq_all_dims: BTreeSet<DimId> = BTreeSet::new();

        for (idx, factor) in model.factors.iter().enumerate() {
            let FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            } = &factor.kind
            else {
                continue;
            };
            let plan = classify_observed_plate(model, &factor.plates, seq_policy)?;
            match plan {
                FactorReplication::SetPlate(_) => {}
                FactorReplication::SeqIndependent(dim_id) => {
                    if seq_all_dims.insert(dim_id) {
                        seq_indep_dims.push(dim_id);
                    }
                }
                FactorReplication::SeqContinuation(dim_id, _) => {
                    if seq_all_dims.insert(dim_id) {
                        seq_cont_dims.push(dim_id);
                    }
                }
            }
            factor_plans.push((idx, plan));
        }

        let targets = observed_targets(model, &seq_all_dims)?;

        let mut out = Self {
            model: model.clone(),
            dims: Vec::new(),
            data: Vec::new(),
            seq_independent: Vec::new(),
            seq_continued: Vec::new(),
        };

        // 1. Rewrite exchangeable Set-plate observed factors.
        let mut copies: BTreeMap<DimId, PlateCopy<'_>> = BTreeMap::new();
        for &(idx, ref plan) in &factor_plans {
            let FactorReplication::SetPlate(dim_id) = *plan else {
                continue;
            };
            let factor = &model.factors[idx];
            let FactorKind::Dist {
                family,
                value,
                args,
                role: FactorRole::Observed,
            } = &factor.kind
            else {
                continue;
            };
            let dim = model
                .dim(dim_id)
                .ok_or_else(|| format!("unknown dimension {dim_id:?}"))?;
            let copy = match copies.entry(dim.id) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(PlateCopy::new(&mut out, &checked, dim, &targets))
                }
            };
            let kind = FactorKind::Dist {
                family: *family,
                value: copy.expr(&mut out, *value)?,
                args: args
                    .iter()
                    .map(|&arg| copy.expr(&mut out, arg))
                    .collect::<Result<_, _>>()?,
                role: FactorRole::Observed,
            };
            let modifier = factor
                .modifier
                .as_ref()
                .map(|m| copy.modifier(&mut out, m))
                .transpose()?;
            let slot = &mut out.model.factors[idx];
            slot.kind = kind;
            slot.modifier = modifier;
            for plate in &mut slot.plates {
                if *plate == dim.id {
                    *plate = copy.new_dim;
                }
            }
        }

        // 2. Clone Seq dimensions under `SeqSbcPolicy::IndependentSequence`.
        for dim_id in seq_indep_dims {
            build_seq_independent(&mut out, model, dim_id, &targets)?;
        }

        // 3. Validate and record Seq dimensions under `SeqSbcPolicy::PrefixContinuation`.
        if let Some(SeqSbcPolicy::PrefixContinuation { horizon }) = seq_policy {
            for dim_id in seq_cont_dims {
                let obs_factors: Vec<(FactorId, usize)> = factor_plans
                    .iter()
                    .filter_map(|&(idx, ref p)| match *p {
                        FactorReplication::SeqContinuation(d, axis) if d == dim_id => {
                            Some((model.factors[idx].id, axis))
                        }
                        _ => None,
                    })
                    .collect();
                let cont = build_seq_continuation(
                    model,
                    &checked,
                    dim_id,
                    horizon,
                    &targets,
                    obs_factors,
                )?;
                out.seq_continued.push(cont);
            }
        }

        Ok(out)
    }

    /// Names of local `Seq` latent parameters that are NOT fixed globally across `y_obs` and
    /// `y_rep`: under `IndependentSequence` they are regenerated fresh on the replicated chain,
    /// and under `PrefixContinuation` their prefix `0..T` is fixed while `T..T+H` is simulated.
    pub(crate) fn local_seq_latent_names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for seq in &self.seq_independent {
            for (orig, _) in &seq.local_latents {
                names.insert(orig.clone());
            }
        }
        for cont in &self.seq_continued {
            for var in &cont.local_latents {
                names.insert(var.name.clone());
            }
        }
        names
    }

    /// `(orig_name, rep_name)` pairs for local `Seq` latents duplicated by `IndependentSequence`.
    pub(crate) fn independent_latent_pairs(&self) -> Vec<(String, String)> {
        self.seq_independent
            .iter()
            .flat_map(|s| s.local_latents.iter().cloned())
            .collect()
    }

    /// Whether any `Seq` dimension is replicated via [`SeqSbcPolicy::PrefixContinuation`].
    pub(crate) const fn is_continuation(&self) -> bool {
        !self.seq_continued.is_empty()
    }

    /// Continued `Seq` dimensions (non-empty only under `PrefixContinuation`).
    pub(crate) fn continuation_dims(&self) -> &[SeqContinuedDim] {
        &self.seq_continued
    }

    /// Resolves `(prefix_len, horizon, extended_len)` for every continued `Seq` dimension.
    pub(crate) fn resolve_continuation_lens(
        &self,
        observed: &BoundData,
    ) -> Result<Vec<(DimId, String, usize, usize)>, String> {
        let mut out = Vec::with_capacity(self.seq_continued.len());
        for cont in &self.seq_continued {
            let prefix_len = dim_len(&cont.source, observed)?;
            if prefix_len == 0 {
                return Err(format!(
                    "Posterior SBC prefix continuation requires non-empty Seq dimension `{}`",
                    cont.source.name
                ));
            }
            let horizon = cont.horizon.unwrap_or(prefix_len);
            if horizon == 0 {
                return Err(format!(
                    "Posterior SBC prefix continuation requires horizon >= 1 for Seq dimension `{}`",
                    cont.source.name
                ));
            }
            let extended = prefix_len.checked_add(horizon).ok_or_else(|| {
                format!(
                    "Posterior SBC continuation length overflow for `{}`",
                    cont.source.name
                )
            })?;
            out.push((
                cont.source.id,
                cont.source.name.clone(),
                prefix_len,
                extended,
            ));
        }
        Ok(out)
    }

    /// Data for [`Self::model`]:
    /// - `Set` plates: `observed` concatenated with `y_rep` for outcomes, `observed` twice for covariates.
    /// - `Seq` independent: original `observed` stays on `D`, `y_rep` binds to `D__rep` (covariates copied).
    /// - `Seq` continuation: `D` resized to `T + H` with full `(y_obs, y_cont)` in `y_rep`.
    ///
    /// # Errors
    /// Returns an error if a data variable is missing or does not match its declared shape.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn bind(
        &self,
        observed: &BoundData,
        y_rep: &BTreeMap<String, Vec<f64>>,
    ) -> Result<BoundData, String> {
        let continuation_lens = self.resolve_continuation_lens(observed)?;
        let mut out = observed.clone();
        for dim in &self.dims {
            let len = dim_len(&dim.source, observed)?;
            let doubled = len.checked_mul(2).ok_or_else(|| {
                format!(
                    "Posterior SBC doubled dim overflow for `{}`",
                    dim.source.name
                )
            })?;
            let source: Vec<usize> = (0..doubled).map(|i| i % len).collect();
            out = out
                .with_dim(dim.name.clone(), doubled)
                .with_indices(dim.index_name.clone(), &source);
        }
        for var in &self.data {
            let shape = var
                .source
                .ty
                .dims
                .iter()
                .map(|&d| {
                    let dim = self
                        .model
                        .dim(d)
                        .ok_or_else(|| format!("unknown dimension {d:?}"))?;
                    dim_len(dim, observed)
                })
                .collect::<Result<Vec<_>, String>>()?;
            let name = &var.source.name;
            let missing = || format!("missing observed data `{name}`");
            let replicate = if var.is_target {
                let values = y_rep
                    .get(name)
                    .ok_or_else(|| format!("missing replicated data `{name}`"))?;
                Some(values.as_slice())
            } else {
                None
            };
            if matches!(
                var.source.ty.dtype,
                Dtype::Int | Dtype::Index(_) | Dtype::Bool
            ) {
                let base = observed.ints.get(name).ok_or_else(missing)?;
                #[allow(clippy::cast_possible_truncation)]
                let tail: Option<Vec<i64>> =
                    replicate.map(|v| v.iter().map(|x| x.round() as i64).collect());
                let joined =
                    concat_along_axis(base, tail.as_deref().unwrap_or(base), &shape, var.axis)?;
                out.ints.insert(var.name.clone(), joined);
            } else {
                let base = observed.reals.get(name).ok_or_else(missing)?;
                let joined = concat_along_axis(base, replicate.unwrap_or(base), &shape, var.axis)?;
                out.reals.insert(var.name.clone(), joined);
            }
        }
        for seq in &self.seq_independent {
            let len = dim_len(&seq.source, observed)?;
            out = out.with_dim(seq.name.clone(), len);
            for var in &seq.data {
                let name = &var.source.name;
                let missing = || format!("missing observed data `{name}`");
                if matches!(
                    var.source.ty.dtype,
                    Dtype::Int | Dtype::Index(_) | Dtype::Bool
                ) {
                    if var.is_target {
                        let vals = y_rep
                            .get(name)
                            .ok_or_else(|| format!("missing replicated data `{name}`"))?;
                        #[allow(clippy::cast_possible_truncation)]
                        let ints: Vec<i64> = vals.iter().map(|x| x.round() as i64).collect();
                        out.ints.insert(var.name.clone(), ints);
                    } else {
                        let base = observed.ints.get(name).ok_or_else(missing)?;
                        out.ints.insert(var.name.clone(), base.clone());
                    }
                } else if var.is_target {
                    let vals = y_rep
                        .get(name)
                        .ok_or_else(|| format!("missing replicated data `{name}`"))?;
                    out.reals.insert(var.name.clone(), vals.clone());
                } else {
                    let base = observed.reals.get(name).ok_or_else(missing)?;
                    out.reals.insert(var.name.clone(), base.clone());
                }
            }
        }
        for (cont, &(_, _, _, extended)) in self.seq_continued.iter().zip(&continuation_lens) {
            out = out.with_dim(cont.source.name.clone(), extended);
            for target in &cont.local_targets {
                let vals = y_rep
                    .get(&target.name)
                    .ok_or_else(|| format!("missing continuation data `{}`", target.name))?;
                if matches!(target.ty.dtype, Dtype::Int | Dtype::Index(_) | Dtype::Bool) {
                    let mut ints = Vec::new();
                    ints.try_reserve_exact(vals.len()).map_err(|_| {
                        format!(
                            "Posterior SBC continuation allocation failed for `{}` ({} elements)",
                            target.name,
                            vals.len()
                        )
                    })?;
                    #[allow(clippy::cast_possible_truncation)]
                    ints.extend(vals.iter().map(|x| x.round() as i64));
                    out.reals.remove(&target.name);
                    out.ints.insert(target.name.clone(), ints);
                } else {
                    let mut reals = Vec::new();
                    reals.try_reserve_exact(vals.len()).map_err(|_| {
                        format!(
                            "Posterior SBC continuation allocation failed for `{}` ({} elements)",
                            target.name,
                            vals.len()
                        )
                    })?;
                    reals.extend_from_slice(vals);
                    out.ints.remove(&target.name);
                    out.reals.insert(target.name.clone(), reals);
                }
            }
        }
        Ok(out)
    }

    /// Construct a representative [`BoundData`] matching `self.model`'s dimensions and data
    /// variables (including `G = 1` dynamic dims, doubled exchangeable dims, and extended
    /// continuation dims) so `compile_plan_for_data` compiles `self.model` with the exact
    /// same dimension knowledge as the baseline model.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn bind_template(&self, observed: &BoundData) -> Result<BoundData, String> {
        let continuation_lens = self.resolve_continuation_lens(observed)?;
        let mut y_rep: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let read_as_f64 = |name: &str, dtype: &Dtype| -> Result<Vec<f64>, String> {
            if matches!(dtype, Dtype::Int | Dtype::Index(_) | Dtype::Bool) {
                let ints = observed
                    .ints
                    .get(name)
                    .ok_or_else(|| format!("missing observed data `{name}`"))?;
                Ok(ints.iter().map(|&v| v as f64).collect())
            } else {
                observed
                    .reals
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("missing observed data `{name}`"))
            }
        };
        for var in &self.data {
            if var.is_target {
                let name = &var.source.name;
                y_rep.insert(name.clone(), read_as_f64(name, &var.source.ty.dtype)?);
            }
        }
        for seq in &self.seq_independent {
            for var in &seq.data {
                if var.is_target {
                    let name = &var.source.name;
                    y_rep.insert(name.clone(), read_as_f64(name, &var.source.ty.dtype)?);
                }
            }
        }
        for (cont, &(_, _, prefix_len, extended)) in
            self.seq_continued.iter().zip(&continuation_lens)
        {
            let horizon = extended.checked_sub(prefix_len).ok_or_else(|| {
                format!(
                    "Posterior SBC continuation length underflow for `{}`",
                    cont.source.name
                )
            })?;
            for target in &cont.local_targets {
                let mut vals = read_as_f64(&target.name, &target.ty.dtype)?;
                if prefix_len > 0 && horizon > 0 && !vals.is_empty() {
                    let step_len = (vals.len() / prefix_len).max(1);
                    let extra_elems = horizon.checked_mul(step_len).ok_or_else(|| {
                        format!(
                            "Posterior SBC continuation element count overflow for `{}`",
                            target.name
                        )
                    })?;
                    let total_elems = vals.len().checked_add(extra_elems).ok_or_else(|| {
                        format!(
                            "Posterior SBC continuation total element count overflow for `{}`",
                            target.name
                        )
                    })?;
                    if total_elems
                        .checked_mul(std::mem::size_of::<f64>())
                        .is_none_or(|bytes| isize::try_from(bytes).is_err())
                    {
                        return Err(format!(
                            "Posterior SBC continuation buffer size overflow for `{}`",
                            target.name
                        ));
                    }
                    vals.try_reserve(extra_elems).map_err(|_| {
                        format!(
                            "Posterior SBC continuation allocation failed for `{}` ({total_elems} elements)",
                            target.name
                        )
                    })?;
                    let tail = vals[vals.len().saturating_sub(step_len)..].to_vec();
                    for _ in 0..horizon {
                        vals.extend_from_slice(&tail);
                    }
                }
                y_rep.insert(target.name.clone(), vals);
            }
        }
        self.bind(observed, &y_rep)
    }
}

/// Outcome variables. Each must occur only as the value of its own observed factor, except
/// that a `Seq`-replicated outcome may be read causally within factors belonging to that same
/// `Seq` dimension (e.g. AR(1)/AR(p) lags `y[t - 1]`).
fn observed_targets(
    model: &Model,
    seq_replicated_dims: &BTreeSet<DimId>,
) -> Result<BTreeSet<VarId>, String> {
    let mut targets = BTreeSet::new();
    let mut target_seq_dim: BTreeMap<VarId, Option<DimId>> = BTreeMap::new();
    for factor in &model.factors {
        if let FactorKind::Dist {
            value,
            role: FactorRole::Observed,
            ..
        } = &factor.kind
        {
            let var = root_var_id(model, *value).ok_or_else(|| {
                "Posterior SBC needs a data variable as the outcome of `observe`".to_owned()
            })?;
            if !targets.insert(var) {
                let name = model.var(var).map_or("?", |v| v.name.as_str());
                return Err(format!(
                    "Posterior SBC cannot simulate `{name}`: more than one `observe` targets \
                     it, and the product of their densities is not a distribution of `{name}`"
                ));
            }
            let seq_dim = factor
                .plates
                .iter()
                .copied()
                .find(|d| seq_replicated_dims.contains(d));
            target_seq_dim.insert(var, seq_dim);
        }
    }
    if targets.is_empty() {
        return Err(format!(
            "model `{}` has no observed likelihood factors for Posterior SBC",
            model.name
        ));
    }

    for factor in &model.factors {
        let mut roots = Vec::new();
        let mut own_obs_target = None;
        match &factor.kind {
            FactorKind::Dist {
                value, args, role, ..
            } => {
                if *role == FactorRole::Observed {
                    own_obs_target = root_var_id(model, *value);
                } else {
                    roots.push(*value);
                }
                roots.extend(args);
            }
            FactorKind::Potential { expr, .. } => roots.push(*expr),
            FactorKind::LogQuad {
                linear, constant, ..
            } => roots.extend([*linear, *constant]),
            FactorKind::Table { logits, .. } => roots.push(*logits),
        }
        roots.extend(factor.modifier.iter().flat_map(DistModifier::exprs));

        for &target in &targets {
            if !any_reachable(model, &roots, |k| is_ref_to(k, |v| v == target)) {
                continue;
            }
            let allowed_seq = target_seq_dim
                .get(&target)
                .copied()
                .flatten()
                .filter(|d| factor_belongs_to_seq_dim(model, factor, *d));
            if let Some(seq_dim) = allowed_seq {
                // Inside its own observed factor, reading `target` at the current step `t`
                // (or a future step `t + k`) is circular / non-causal.
                let is_self_obs = own_obs_target == Some(target);
                check_causal_target_reads(model, &roots, target, seq_dim, is_self_obs)?;
            } else {
                let name = model.var(target).map_or("?", |v| v.name.as_str());
                return Err(format!(
                    "Posterior SBC cannot replicate `{name}`: the model also reads it outside its own `observe`"
                ));
            }
        }
    }
    Ok(targets)
}

fn factor_belongs_to_seq_dim(model: &Model, factor: &Factor, seq_dim: DimId) -> bool {
    if factor.plates.contains(&seq_dim) {
        return true;
    }
    if let FactorKind::Dist { value, .. } = &factor.kind
        && let Some(vid) = root_var_id(model, *value)
        && let Some(var) = model.var(vid)
    {
        return var.ty.dims.contains(&seq_dim);
    }
    false
}

/// Checks how an observed factor's plates should be replicated.
fn classify_observed_plate(
    model: &Model,
    plates: &[DimId],
    seq_policy: Option<SeqSbcPolicy>,
) -> Result<FactorReplication, String> {
    let is_seq = |id: DimId| {
        model
            .dim(id)
            .is_some_and(|d| matches!(d.kind, DimKind::Seq))
    };
    let dims: Vec<&Dim> = plates.iter().filter_map(|&d| model.dim(d)).collect();
    let seq_dims: Vec<(usize, &Dim)> = plates
        .iter()
        .enumerate()
        .filter_map(|(axis, &id)| {
            let d = model.dim(id)?;
            matches!(d.kind, DimKind::Seq).then_some((axis, d))
        })
        .collect();

    if !seq_dims.is_empty()
        && let Some(policy) = seq_policy
    {
        if seq_dims.len() > 1 {
            let names: Vec<&str> = seq_dims.iter().map(|(_, d)| d.name.as_str()).collect();
            return Err(format!(
                "Posterior SBC does not support multiple Seq dimensions on one observed factor ({})",
                names.join(", ")
            ));
        }
        let (axis, seq_dim) = seq_dims[0];
        return Ok(match policy {
            SeqSbcPolicy::IndependentSequence => FactorReplication::SeqIndependent(seq_dim.id),
            SeqSbcPolicy::PrefixContinuation { .. } => {
                FactorReplication::SeqContinuation(seq_dim.id, axis)
            }
        });
    }

    let exchangeable = |dim: &&&Dim| match dim.kind {
        DimKind::Set => true,
        DimKind::Seq => false,
        DimKind::Nested { parent, .. } => !is_seq(parent),
    };
    let has_latent = |dim: &Dim| {
        model
            .vars
            .iter()
            .any(|v| v.kind == VarKind::Param && v.ty.dims.contains(&dim.id))
    };
    if let Some(dim) = dims
        .iter()
        .filter(exchangeable)
        .min_by_key(|dim| has_latent(dim))
    {
        return Ok(FactorReplication::SetPlate(dim.id));
    }

    Err(dims.first().map_or_else(
        || {
            "Posterior SBC currently supports exchangeable Set-dim observation plates; \
             model has scalar observed data with no observation plate"
                .to_owned()
        },
        |dim| {
            format!(
                "Posterior SBC requires an explicit `seq_policy` (`SeqSbcPolicy::IndependentSequence` \
                 or `SeqSbcPolicy::PrefixContinuation`) for non-exchangeable plates, not Seq dimension `{}`",
                dim.name
            )
        },
    ))
}

// ---------------------------------------------------------------------------
// Seq replication: IndependentSequence
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn build_seq_independent(
    out: &mut ReplicatedModel,
    orig: &Model,
    old_dim: DimId,
    targets: &BTreeSet<VarId>,
) -> Result<(), String> {
    let dim = orig
        .dim(old_dim)
        .ok_or_else(|| format!("unknown Seq dimension {old_dim:?}"))?;

    for other_dim in &orig.dims {
        if let DimKind::Nested { parent, .. } = other_dim.kind
            && parent == old_dim
        {
            return Err(format!(
                "Posterior SBC cannot replicate Seq dimension `{}` with nested child dimension `{}`",
                dim.name, other_dim.name
            ));
        }
    }

    // 1. Fixed-point collection of variables local to `old_dim`.
    let mut local_vars: BTreeSet<VarId> = BTreeSet::new();
    for var in &orig.vars {
        if var.ty.dims.contains(&old_dim) || support_uses_dim(&var.ty.support, old_dim) {
            local_vars.insert(var.id);
        }
    }
    loop {
        let mut changed = false;
        for var in &orig.vars {
            if var.kind != VarKind::Deterministic || local_vars.contains(&var.id) {
                continue;
            }
            if let Some(init) = var.init
                && (expr_uses_dim(orig, init, old_dim)
                    || any_reachable(orig, &[init], |k| is_ref_to(k, |v| local_vars.contains(&v))))
            {
                local_vars.insert(var.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let local_latents_or_targets: BTreeSet<VarId> = local_vars
        .iter()
        .copied()
        .filter(|vid| {
            targets.contains(vid) || orig.var(*vid).is_some_and(|v| v.kind == VarKind::Param)
        })
        .collect();

    // Global variables must not depend on local sequence variables in their support bounds.
    for var in &orig.vars {
        if local_vars.contains(&var.id) {
            continue;
        }
        let bounds = var.ty.support.bound_exprs();
        if !bounds.is_empty()
            && any_reachable(orig, &bounds, |k| {
                is_ref_to(k, |v| local_latents_or_targets.contains(&v))
            })
        {
            return Err(format!(
                "Posterior SBC independent sequence on `{}` cannot separate global `{}` whose support depends on sequence latents",
                dim.name, var.name
            ));
        }
    }

    // 2. Identify factors belonging to `old_dim`; verify no external factor leaks local latents/targets.
    let mut seq_factor_indices: Vec<usize> = Vec::new();
    for (idx, factor) in orig.factors.iter().enumerate() {
        let belongs = factor.plates.contains(&old_dim)
            || match &factor.kind {
                FactorKind::Dist { value, .. } => {
                    root_var_id(orig, *value).is_some_and(|v| local_vars.contains(&v))
                }
                _ => false,
            };
        if belongs {
            seq_factor_indices.push(idx);
        } else {
            let roots = factor_all_exprs(factor);
            if any_reachable(orig, &roots, |k| {
                is_ref_to(k, |v| local_latents_or_targets.contains(&v))
            }) {
                return Err(format!(
                    "Posterior SBC independent sequence on `{}` cannot separate non-sequence factor {:?} that reads sequence latents or outcomes",
                    dim.name, factor.id
                ));
            }
        }
    }

    // 3. Allocate fresh `Seq` dimension `D__rep`.
    let new_name = fresh_dim_name(&out.model, &format!("{}{SUFFIX}", dim.name));
    let new_dim = DimId(out.model.dims.iter().map(|d| d.id.0 + 1).max().unwrap_or(0));
    out.model.dims.push(Dim {
        id: new_dim,
        name: new_name.clone(),
        size: Size::Dynamic(new_name.clone()),
        kind: DimKind::Seq,
        span: dim.span,
    });

    // 4. Two-pass clone of local variables so deterministic dependencies work in any order.
    let mut var_map: BTreeMap<VarId, VarId> = BTreeMap::new();
    let mut cloned_var_ids: Vec<(VarId, VarId)> = Vec::new();
    let mut local_latents: Vec<(String, String)> = Vec::new();
    let mut seq_data: Vec<SeqIndependentData> = Vec::new();

    for var in &orig.vars {
        if !local_vars.contains(&var.id) {
            continue;
        }
        let mut copy = var.clone();
        copy.name = fresh_var_name(&out.model, &format!("{}{SUFFIX}", var.name));
        for d in &mut copy.ty.dims {
            if *d == old_dim {
                *d = new_dim;
            }
        }
        copy.ty.support = remap_support_dim(&copy.ty.support, old_dim, new_dim);
        copy.init = None;
        let new_id = push_var(&mut out.model, copy.clone());
        var_map.insert(var.id, new_id);
        cloned_var_ids.push((var.id, new_id));

        match var.kind {
            VarKind::Param => {
                local_latents.push((var.name.clone(), copy.name));
            }
            VarKind::Data => {
                seq_data.push(SeqIndependentData {
                    source: var.clone(),
                    name: copy.name,
                    is_target: targets.contains(&var.id),
                });
            }
            VarKind::Deterministic | VarKind::Local => {}
        }
    }

    let mut cloner = SeqExprCloner {
        orig,
        old_dim,
        new_dim,
        var_map: &var_map,
        expr_map: BTreeMap::new(),
    };

    // Pass 2: clone deterministic `init` and support bound expressions.
    for &(orig_id, new_id) in &cloned_var_ids {
        let orig_var = orig
            .var(orig_id)
            .ok_or_else(|| format!("unknown var {orig_id:?}"))?;
        let new_init = orig_var
            .init
            .map(|e| cloner.clone_expr(&mut out.model, e))
            .transpose()?;
        let new_support = cloner.clone_support(&mut out.model, &orig_var.ty.support)?;
        if let Some(slot) = out.model.vars.iter_mut().find(|v| v.id == new_id) {
            slot.init = new_init;
            slot.ty.support = new_support;
        }
    }

    // 5. Clone every factor belonging to `old_dim` onto `new_dim` with fresh `FactorId`s.
    let first_fid = out
        .model
        .factors
        .iter()
        .map(|f| f.id.0 + 1)
        .max()
        .unwrap_or(0);
    for (fid_raw, idx) in (first_fid..).zip(seq_factor_indices) {
        let orig_factor = &orig.factors[idx];
        let cloned_kind = match &orig_factor.kind {
            FactorKind::Dist {
                family,
                value,
                args,
                role,
            } => FactorKind::Dist {
                family: *family,
                value: cloner.clone_expr(&mut out.model, *value)?,
                args: args
                    .iter()
                    .map(|&a| cloner.clone_expr(&mut out.model, a))
                    .collect::<Result<_, _>>()?,
                role: *role,
            },
            FactorKind::Potential { .. }
            | FactorKind::LogQuad { .. }
            | FactorKind::Table { .. } => {
                return Err(format!(
                    "Posterior SBC independent sequence on `{}` cannot clone non-Dist factor {:?}",
                    dim.name, orig_factor.id
                ));
            }
        };
        let cloned_modifier = orig_factor
            .modifier
            .as_ref()
            .map(|m| m.try_map_exprs(&mut |e| cloner.clone_expr(&mut out.model, e)))
            .transpose()?;
        let cloned_plates: Vec<DimId> = orig_factor
            .plates
            .iter()
            .map(|&d| if d == old_dim { new_dim } else { d })
            .collect();
        out.model.factors.push(Factor {
            id: FactorId(fid_raw),
            plates: cloned_plates,
            kind: cloned_kind,
            modifier: cloned_modifier,
            span: orig_factor.span,
        });
    }

    out.seq_independent.push(SeqIndependentDim {
        source: dim.clone(),
        name: new_name,
        local_latents,
        data: seq_data,
    });
    Ok(())
}

struct SeqExprCloner<'a> {
    orig: &'a Model,
    old_dim: DimId,
    new_dim: DimId,
    var_map: &'a BTreeMap<VarId, VarId>,
    expr_map: BTreeMap<ExprId, ExprId>,
}

impl SeqExprCloner<'_> {
    fn map_dim(&self, dim: DimId) -> DimId {
        if dim == self.old_dim {
            self.new_dim
        } else {
            dim
        }
    }

    fn clone_support(&mut self, dst: &mut Model, support: &Support) -> Result<Support, String> {
        Ok(match *support {
            Support::Real => Support::Real,
            Support::Lower(e) => Support::Lower(self.clone_expr(dst, e)?),
            Support::Upper(e) => Support::Upper(self.clone_expr(dst, e)?),
            Support::Interval(lo, hi) => {
                Support::Interval(self.clone_expr(dst, lo)?, self.clone_expr(dst, hi)?)
            }
            Support::Ordered(d) => Support::Ordered(self.map_dim(d)),
            Support::PositiveOrdered(d) => Support::PositiveOrdered(self.map_dim(d)),
            Support::Simplex(d) => Support::Simplex(self.map_dim(d)),
            Support::ZeroSum(d) => Support::ZeroSum(self.map_dim(d)),
            Support::CholCorr(d) => Support::CholCorr(self.map_dim(d)),
            Support::CholCov(r, c) => Support::CholCov(self.map_dim(r), self.map_dim(c)),
            Support::Spd(d) => Support::Spd(self.map_dim(d)),
            Support::UnitVector(d) => Support::UnitVector(self.map_dim(d)),
            Support::Finite(d) => Support::Finite(self.map_dim(d)),
        })
    }

    fn clone_linop(&mut self, dst: &mut Model, op: &LinOp) -> Result<LinOp, String> {
        Ok(match op {
            LinOp::Diag { dim, diag } => LinOp::Diag {
                dim: self.map_dim(*dim),
                diag: self.clone_expr(dst, *diag)?,
            },
            LinOp::Dense { dim, matrix } => LinOp::Dense {
                dim: self.map_dim(*dim),
                matrix: self.clone_expr(dst, *matrix)?,
            },
            LinOp::Sparse {
                dim,
                rows,
                cols,
                values,
            } => LinOp::Sparse {
                dim: self.map_dim(*dim),
                rows: rows.clone(),
                cols: cols.clone(),
                values: self.clone_expr(dst, *values)?,
            },
            LinOp::LowRank { dim, factor, diag } => LinOp::LowRank {
                dim: self.map_dim(*dim),
                factor: self.clone_expr(dst, *factor)?,
                diag: self.clone_expr(dst, *diag)?,
            },
            LinOp::Kron(a, b) => LinOp::Kron(
                Box::new(self.clone_linop(dst, a)?),
                Box::new(self.clone_linop(dst, b)?),
            ),
            LinOp::BlockDiag { dim, block } => LinOp::BlockDiag {
                dim: self.map_dim(*dim),
                block: Box::new(self.clone_linop(dst, block)?),
            },
            LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => LinOp::Kernel {
                dim: self.map_dim(*dim),
                kernel: *kernel,
                inputs: self.clone_expr(dst, *inputs)?,
                params: params
                    .iter()
                    .map(|&p| self.clone_expr(dst, p))
                    .collect::<Result<_, _>>()?,
            },
            LinOp::StateSpace {
                seq_dim,
                transition,
                process_cov,
            } => LinOp::StateSpace {
                seq_dim: self.map_dim(*seq_dim),
                transition: self.clone_expr(dst, *transition)?,
                process_cov: self.clone_expr(dst, *process_cov)?,
            },
            LinOp::Sum(ops) => LinOp::Sum(
                ops.iter()
                    .map(|o| self.clone_linop(dst, o))
                    .collect::<Result<_, _>>()?,
            ),
            LinOp::Scale { scalar, op } => LinOp::Scale {
                scalar: self.clone_expr(dst, *scalar)?,
                op: Box::new(self.clone_linop(dst, op)?),
            },
            LinOp::Congruence { design, inner } => LinOp::Congruence {
                design: self.clone_expr(dst, *design)?,
                inner: inner
                    .as_deref()
                    .map(|m| self.clone_linop(dst, m).map(Box::new))
                    .transpose()?,
            },
        })
    }

    #[allow(clippy::too_many_lines)]
    fn clone_expr(&mut self, dst: &mut Model, expr: ExprId) -> Result<ExprId, String> {
        if let Some(&done) = self.expr_map.get(&expr) {
            return Ok(done);
        }
        let node = self
            .orig
            .exprs
            .get(expr)
            .ok_or_else(|| format!("unknown expression {expr:?}"))?;
        let kind = match &node.kind {
            ExprKind::Atom { atom, dims } => {
                let new_atom = match *atom {
                    Atom::Ref(vid) => Atom::Ref(self.var_map.get(&vid).copied().unwrap_or(vid)),
                    Atom::PlateIndex(d) => Atom::PlateIndex(self.map_dim(d)),
                    other => other,
                };
                ExprKind::Atom {
                    atom: new_atom,
                    dims: dims.iter().map(|&d| self.map_dim(d)).collect(),
                }
            }
            ExprKind::Map { op, args } => ExprKind::Map {
                op: match *op {
                    MapOp::Expand(d) => MapOp::Expand(self.map_dim(d)),
                    other => other,
                },
                args: args
                    .iter()
                    .map(|&a| self.clone_expr(dst, a))
                    .collect::<Result<_, _>>()?,
            },
            ExprKind::Reduce { op, arg, dims } => ExprKind::Reduce {
                op: *op,
                arg: self.clone_expr(dst, *arg)?,
                dims: dims.iter().map(|&d| self.map_dim(d)).collect(),
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => ExprKind::Gather {
                source: self.clone_expr(dst, *source)?,
                dim: self.map_dim(*dim),
                axis: *axis,
                index: self.clone_expr(dst, *index)?,
            },
            ExprKind::Contract { inputs, output } => ExprKind::Contract {
                inputs: inputs
                    .iter()
                    .map(|(e, labels)| Ok((self.clone_expr(dst, *e)?, labels.clone())))
                    .collect::<Result<_, String>>()?,
                output: output.clone(),
            },
            ExprKind::LinOp(op) => ExprKind::LinOp(self.clone_linop(dst, op)?),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => ExprKind::Scan {
                seq_dim: self.map_dim(*seq_dim),
                init: self.clone_expr(dst, *init)?,
                carry_var: *carry_var,
                body: self.clone_expr(dst, *body)?,
                output: *output,
            },
            ExprKind::Call { kernel, args } => {
                let new_kernel = if let Some((stiff, ode_id)) =
                    numenomics_model::parse_user_ode_kernel(&kernel.0)
                {
                    let ode = self.orig.user_ode(ode_id).ok_or_else(|| {
                        format!("unknown UserOdeDef id {ode_id} for `{kernel}` during replication")
                    })?;
                    let new_rhs = self.clone_expr(dst, ode.rhs)?;
                    let new_ode_id = dst.add_user_ode(
                        ode.time_var,
                        ode.state_var,
                        self.map_dim(ode.state_dim),
                        new_rhs,
                        ode.stiff,
                        ode.span,
                    );
                    let prefix = if stiff {
                        numenomics_model::ODE_BDF_USER_PREFIX
                    } else {
                        numenomics_model::ODE_RK45_USER_PREFIX
                    };
                    numenomics_model::KernelId::new(format!("{prefix}{new_ode_id}"))
                } else if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                {
                    let alg = self.orig.user_algebra(alg_id).ok_or_else(|| {
                        format!(
                            "unknown UserAlgebraDef id {alg_id} for `{kernel}` during replication"
                        )
                    })?;
                    let new_residual = self.clone_expr(dst, alg.residual)?;
                    let new_alg_id = dst.add_user_algebra(
                        alg.state_var,
                        self.map_dim(alg.state_dim),
                        new_residual,
                        alg.span,
                    );
                    numenomics_model::KernelId::new(format!(
                        "{}{new_alg_id}",
                        numenomics_model::ALGEBRA_SOLVER_USER_PREFIX
                    ))
                } else {
                    kernel.clone()
                };
                ExprKind::Call {
                    kernel: new_kernel,
                    args: args
                        .iter()
                        .map(|&a| self.clone_expr(dst, a))
                        .collect::<Result<_, _>>()?,
                }
            }
        };
        let id = dst.exprs.push(kind, node.span);
        self.expr_map.insert(expr, id);
        Ok(id)
    }
}

// ---------------------------------------------------------------------------
// Seq replication: PrefixContinuation
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn build_seq_continuation(
    model: &Model,
    checked: &CheckedModel<'_>,
    seq_dim: DimId,
    horizon: Option<usize>,
    targets: &BTreeSet<VarId>,
    observed_factors: Vec<(FactorId, usize)>,
) -> Result<SeqContinuedDim, String> {
    let dim = model
        .dim(seq_dim)
        .ok_or_else(|| format!("unknown Seq dimension {seq_dim:?}"))?;
    if let Size::Static(n) = dim.size {
        return Err(format!(
            "Posterior SBC prefix continuation requires a dynamic Seq dimension, but `{}` has static size {n} \
             (use `SeqSbcPolicy::IndependentSequence` or declare `seq {}` dynamic)",
            dim.name, dim.name
        ));
    }
    if horizon == Some(0) {
        return Err(format!(
            "Posterior SBC prefix continuation requires horizon >= 1 for Seq dimension `{}`",
            dim.name
        ));
    }
    for other_dim in &model.dims {
        if let DimKind::Nested { parent, .. } = other_dim.kind
            && parent == seq_dim
        {
            return Err(format!(
                "Posterior SBC prefix continuation does not support nested dimension `{}` over Seq `{}`",
                other_dim.name, dim.name
            ));
        }
    }

    let mut local_latents = Vec::new();
    let mut local_targets = Vec::new();
    let mut local_ids = BTreeSet::new();

    for var in &model.vars {
        let count = var.ty.dims.iter().filter(|&&d| d == seq_dim).count();
        if count > 1 {
            return Err(format!(
                "Posterior SBC prefix continuation cannot extend `{}`: variable `{}` has `{}` on multiple axes",
                dim.name, var.name, dim.name
            ));
        }
        if support_uses_dim(&var.ty.support, seq_dim) {
            return Err(format!(
                "Posterior SBC prefix continuation cannot extend `{}`: variable `{}` has length-dependent support over `{}`",
                dim.name, var.name, dim.name
            ));
        }
        if count == 0 {
            continue;
        }
        match var.kind {
            VarKind::Param => {
                local_latents.push(var.clone());
                local_ids.insert(var.id);
            }
            VarKind::Data => {
                if targets.contains(&var.id) {
                    local_targets.push(var.clone());
                    local_ids.insert(var.id);
                } else {
                    return Err(format!(
                        "Posterior SBC prefix continuation cannot extend Seq dimension `{}`: \
                         data covariate `{}` is indexed by `{}` and has no future values for t >= T \
                         (use `SeqSbcPolicy::IndependentSequence` instead)",
                        dim.name, var.name, dim.name
                    ));
                }
            }
            VarKind::Deterministic | VarKind::Local => {}
        }
    }

    // Verify no non-Seq factor reads local sequence latents or outcomes, and check global
    // causality / prefix-invariance of every expression referencing `seq_dim`.
    for factor in &model.factors {
        let belongs = factor_belongs_to_seq_dim(model, factor, seq_dim);
        let roots = factor_all_exprs(factor);
        if !belongs && any_reachable(model, &roots, |k| is_ref_to(k, |v| local_ids.contains(&v))) {
            return Err(format!(
                "Posterior SBC prefix continuation on `{}` cannot preserve prefix density when non-sequence factor {:?} reads sequence latents or outcomes",
                dim.name, factor.id
            ));
        }
        validate_continuation_exprs(model, checked, &roots, seq_dim, &dim.name)?;
    }
    for var in &model.vars {
        let bounds = var.ty.support.bound_exprs();
        if !bounds.is_empty() {
            if !local_ids.contains(&var.id)
                && any_reachable(model, &bounds, |k| is_ref_to(k, |v| local_ids.contains(&v)))
            {
                return Err(format!(
                    "Posterior SBC prefix continuation on `{}` cannot extend when global `{}` support depends on sequence variables",
                    dim.name, var.name
                ));
            }
            validate_continuation_exprs(model, checked, &bounds, seq_dim, &dim.name)?;
        }
    }

    Ok(SeqContinuedDim {
        source: dim.clone(),
        horizon,
        local_latents,
        local_targets,
        observed_factors,
    })
}

/// Ensures expressions reachable from `roots` do not break prefix invariance when `seq_dim`
/// grows from `T` to `T + H` (rejects reductions, contractions, `LinOp`s, final-only scans,
/// and non-causal gathers along `seq_dim`).
fn validate_continuation_exprs(
    model: &Model,
    checked: &CheckedModel<'_>,
    roots: &[ExprId],
    seq_dim: DimId,
    dim_name: &str,
) -> Result<(), String> {
    let mut stack = roots.to_vec();
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = model.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Reduce { dims, .. } if dims.contains(&seq_dim) => {
                return Err(format!(
                    "Posterior SBC prefix continuation cannot extend `{dim_name}`: expression reduces over `{dim_name}`, \
                     which changes the prefix density when length grows from T to T + H"
                ));
            }
            ExprKind::Contract { inputs, output } => {
                let contracted = inputs.iter().any(|(input, labels)| {
                    checked.expr_ty(*input).is_some_and(|ty| {
                        ty.dims
                            .iter()
                            .zip(labels)
                            .any(|(&d, label)| d == seq_dim && !output.contains(label))
                    })
                });
                if contracted {
                    return Err(format!(
                        "Posterior SBC prefix continuation cannot extend `{dim_name}`: expression contracts over `{dim_name}`"
                    ));
                }
            }
            ExprKind::LinOp(op) => {
                let mut children = Vec::new();
                op.collect_exprs(&mut children);
                let touches_seq = linop_uses_dim(op, seq_dim)
                    || children.iter().any(|&c| {
                        checked
                            .expr_ty(c)
                            .is_some_and(|ty| ty.dims.contains(&seq_dim))
                    });
                if touches_seq {
                    return Err(format!(
                        "Posterior SBC prefix continuation cannot extend `{dim_name}`: structured linear operator couples `{dim_name}`"
                    ));
                }
            }
            ExprKind::Scan {
                seq_dim: sd,
                output: ScanOutput::Final,
                ..
            } if *sd == seq_dim => {
                return Err(format!(
                    "Posterior SBC prefix continuation cannot extend `{dim_name}`: final-state `scan` over `{dim_name}` depends on total length"
                ));
            }
            ExprKind::Gather { dim, index, .. }
                if *dim == seq_dim && !is_causal_seq_index(model, *index, seq_dim, true) =>
            {
                return Err(format!(
                    "Posterior SBC prefix continuation on `{dim_name}` requires causal indexing (`t` or `t - k` with k >= 1)"
                ));
            }
            _ => {}
        }
        if let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = node.kind
            && let Some(var) = model.var(vid)
            && var.kind == VarKind::Deterministic
        {
            stack.extend(var.init);
        }
        stack.extend(operands(model, &node.kind));
    }
    Ok(())
}

/// Checks that every read of observed `target` along `seq_dim` inside `roots` uses causal
/// indexing (`t - k` with `k >= 1` when `strict_lag` is true, or `t` / `t - k` otherwise).
fn check_causal_target_reads(
    model: &Model,
    roots: &[ExprId],
    target: VarId,
    seq_dim: DimId,
    strict_lag: bool,
) -> Result<(), String> {
    let mut stack = roots.to_vec();
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = model.exprs.get(id) else {
            continue;
        };
        if let ExprKind::Gather {
            source, dim, index, ..
        } = &node.kind
            && *dim == seq_dim
            && root_var_id(model, *source) == Some(target)
        {
            if !is_causal_seq_index(model, *index, seq_dim, !strict_lag) {
                let name = model.var(target).map_or("?", |v| v.name.as_str());
                return Err(format!(
                    "Posterior SBC cannot replicate `{name}`: non-causal index on Seq dimension"
                ));
            }
            continue;
        }
        if let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = node.kind
            && let Some(var) = model.var(vid)
            && var.kind == VarKind::Deterministic
        {
            stack.extend(var.init);
        }
        stack.extend(operands(model, &node.kind));
    }
    Ok(())
}

/// Returns `true` for `PlateIndex(seq_dim)` (when `allow_current`) or `PlateIndex(seq_dim) - k`
/// for constant integer `k >= 1`.
fn is_causal_seq_index(model: &Model, index: ExprId, seq_dim: DimId, allow_current: bool) -> bool {
    let Some(node) = model.exprs.get(index) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(d),
            ..
        } => allow_current && *d == seq_dim,
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            let lhs_is_t = matches!(
                model.exprs.get(args[0]).map(|n| &n.kind),
                Some(ExprKind::Atom { atom: Atom::PlateIndex(d), .. }) if *d == seq_dim
            );
            let rhs_pos_const = matches!(
                model.exprs.get(args[1]).map(|n| &n.kind),
                Some(ExprKind::Atom { atom: Atom::Const(Literal::Int(k)), .. }) if *k >= 1
            );
            lhs_is_t && rhs_pos_const
        }
        _ => false,
    }
}

fn support_uses_dim(support: &Support, dim: DimId) -> bool {
    match *support {
        Support::Ordered(d)
        | Support::PositiveOrdered(d)
        | Support::Simplex(d)
        | Support::ZeroSum(d)
        | Support::CholCorr(d)
        | Support::Spd(d)
        | Support::UnitVector(d)
        | Support::Finite(d) => d == dim,
        Support::CholCov(r, c) => r == dim || c == dim,
        Support::Real | Support::Lower(_) | Support::Upper(_) | Support::Interval(_, _) => false,
    }
}

fn remap_support_dim(support: &Support, old_dim: DimId, new_dim: DimId) -> Support {
    let map = |d: DimId| if d == old_dim { new_dim } else { d };
    match *support {
        Support::Ordered(d) => Support::Ordered(map(d)),
        Support::PositiveOrdered(d) => Support::PositiveOrdered(map(d)),
        Support::Simplex(d) => Support::Simplex(map(d)),
        Support::ZeroSum(d) => Support::ZeroSum(map(d)),
        Support::CholCorr(d) => Support::CholCorr(map(d)),
        Support::CholCov(r, c) => Support::CholCov(map(r), map(c)),
        Support::Spd(d) => Support::Spd(map(d)),
        Support::UnitVector(d) => Support::UnitVector(map(d)),
        Support::Finite(d) => Support::Finite(map(d)),
        ref other => other.clone(),
    }
}

fn linop_uses_dim(op: &LinOp, target: DimId) -> bool {
    match op {
        LinOp::Diag { dim, .. }
        | LinOp::Dense { dim, .. }
        | LinOp::Sparse { dim, .. }
        | LinOp::LowRank { dim, .. }
        | LinOp::Kernel { dim, .. } => *dim == target,
        LinOp::StateSpace { seq_dim, .. } => *seq_dim == target,
        LinOp::BlockDiag { dim, block } => *dim == target || linop_uses_dim(block, target),
        LinOp::Kron(a, b) => linop_uses_dim(a, target) || linop_uses_dim(b, target),
        LinOp::Sum(ops) => ops.iter().any(|o| linop_uses_dim(o, target)),
        LinOp::Scale { op, .. } => linop_uses_dim(op, target),
        LinOp::Congruence { inner, .. } => {
            inner.as_deref().is_some_and(|m| linop_uses_dim(m, target))
        }
    }
}

fn expr_uses_dim(model: &Model, root: ExprId, target: DimId) -> bool {
    any_reachable(model, &[root], |kind| match kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(d),
            ..
        }
        | ExprKind::Map {
            op: MapOp::Expand(d),
            ..
        }
        | ExprKind::Gather { dim: d, .. }
        | ExprKind::Scan { seq_dim: d, .. } => *d == target,
        ExprKind::Atom { dims, .. } | ExprKind::Reduce { dims, .. } => dims.contains(&target),
        ExprKind::LinOp(op) => linop_uses_dim(op, target),
        _ => false,
    })
}

fn factor_all_exprs(factor: &Factor) -> Vec<ExprId> {
    let mut out = Vec::new();
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            out.push(*value);
            out.extend_from_slice(args);
        }
        FactorKind::Potential { expr, .. } => out.push(*expr),
        FactorKind::LogQuad {
            linear, constant, ..
        } => out.extend([*linear, *constant]),
        FactorKind::Table { logits, .. } => out.push(*logits),
    }
    out.extend(factor.modifier.iter().flat_map(DistModifier::exprs));
    out
}

fn fresh_dim_name(model: &Model, base: &str) -> String {
    if model.dims.iter().all(|d| d.name != base) {
        return base.to_owned();
    }
    for n in 2usize.. {
        let cand = format!("{base}_{n}");
        if model.dims.iter().all(|d| d.name != cand) {
            return cand;
        }
    }
    unreachable!()
}

fn fresh_var_name(model: &Model, base: &str) -> String {
    if model.var_by_name(base).is_none() {
        return base.to_owned();
    }
    for n in 2usize.. {
        let cand = format!("{base}_{n}");
        if model.var_by_name(&cand).is_none() {
            return cand;
        }
    }
    unreachable!()
}

/// Rewrites expressions from plate `D` to `D__rep`.
struct PlateCopy<'m> {
    checked: &'m CheckedModel<'m>,
    targets: &'m BTreeSet<VarId>,
    old_dim: DimId,
    new_dim: DimId,
    index_var: VarId,
    vars: BTreeMap<VarId, VarId>,
    exprs: BTreeMap<ExprId, ExprId>,
}

impl<'m> PlateCopy<'m> {
    fn new(
        out: &mut ReplicatedModel,
        checked: &'m CheckedModel<'m>,
        dim: &Dim,
        targets: &'m BTreeSet<VarId>,
    ) -> Self {
        let name = format!("{}{SUFFIX}", dim.name);
        let index_name = format!("{name}_src");
        let new_dim = DimId(out.model.dims.iter().map(|d| d.id.0 + 1).max().unwrap_or(0));
        out.model.dims.push(Dim {
            id: new_dim,
            name: name.clone(),
            size: Size::Dynamic(name.clone()),
            kind: DimKind::Set,
            span: dim.span,
        });
        let index_var = push_var(
            &mut out.model,
            VarDecl {
                id: VarId(0),
                name: index_name.clone(),
                kind: VarKind::Data,
                ty: Ty {
                    dtype: Dtype::Index(dim.id),
                    dims: vec![new_dim],
                    support: Support::Real,
                    stage: Stage::Data,
                },
                init: None,
                internal: false,
                span: dim.span,
            },
        );
        out.dims.push(ReplicatedDim {
            source: dim.clone(),
            name,
            index_name,
        });
        Self {
            checked,
            targets,
            old_dim: dim.id,
            new_dim,
            index_var,
            vars: BTreeMap::new(),
            exprs: BTreeMap::new(),
        }
    }

    fn unsupported(&self, what: &str) -> String {
        let name = self
            .checked
            .model()
            .dim(self.old_dim)
            .map_or("?", |d| d.name.as_str());
        format!("Posterior SBC cannot replicate plate `{name}`: {what}")
    }

    /// Whether `expr` depends on the element of the plate, by axis or by plate index.
    fn varies(&self, expr: ExprId) -> bool {
        self.has_axis(expr) || self.uses_plate_index(expr)
    }

    fn has_axis(&self, expr: ExprId) -> bool {
        self.checked
            .expr_ty(expr)
            .is_some_and(|ty| ty.dims.contains(&self.old_dim))
    }

    fn uses_plate_index(&self, expr: ExprId) -> bool {
        any_reachable(self.checked.model(), &[expr], |kind| {
            matches!(
                kind,
                ExprKind::Atom { atom: Atom::PlateIndex(d), .. } if *d == self.old_dim
            )
        })
    }

    fn is_plate_index(&self, expr: ExprId) -> bool {
        matches!(
            self.checked.model().exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Atom { atom: Atom::PlateIndex(d), .. }) if *d == self.old_dim
        )
    }

    fn modifier(
        &mut self,
        out: &mut ReplicatedModel,
        modifier: &DistModifier,
    ) -> Result<DistModifier, String> {
        modifier.try_map_exprs(&mut |e| self.expr(out, e))
    }

    /// `expr` with every dependence on element `j ∈ D` moved to element `i ∈ D__rep`.
    #[allow(clippy::too_many_lines)]
    fn expr(&mut self, out: &mut ReplicatedModel, expr: ExprId) -> Result<ExprId, String> {
        if !self.varies(expr) {
            return Ok(expr);
        }
        if let Some(&done) = self.exprs.get(&expr) {
            return Ok(done);
        }
        let model = self.checked.model();
        let node = model
            .exprs
            .get(expr)
            .ok_or_else(|| format!("unknown expression {expr:?}"))?;
        let kind = match &node.kind {
            ExprKind::Atom { atom, dims } => match *atom {
                Atom::Ref(var) => self.whole_variable(out, var)?,
                Atom::PlateIndex(_) => self.source_index(out),
                Atom::Const(_) | Atom::Fill { .. } => ExprKind::Atom {
                    atom: *atom,
                    dims: dims
                        .iter()
                        .map(|&d| if d == self.old_dim { self.new_dim } else { d })
                        .collect(),
                },
            },
            ExprKind::Map { op, args } => ExprKind::Map {
                op: match op {
                    MapOp::Expand(d) if *d == self.old_dim => MapOp::Expand(self.new_dim),
                    other => *other,
                },
                args: self.all(out, args)?,
            },
            ExprKind::Call { kernel, args } => {
                let new_kernel = if let Some((stiff, ode_id)) =
                    numenomics_model::parse_user_ode_kernel(&kernel.0)
                {
                    let ode = model.user_ode(ode_id).ok_or_else(|| {
                        format!("unknown UserOdeDef id {ode_id} for `{kernel}` during replication")
                    })?;
                    if ode.state_dim == self.old_dim {
                        return Err(self.unsupported(
                            "user-defined ODE state dimension matches the replicated plate",
                        ));
                    }
                    let new_rhs = self.expr(out, ode.rhs)?;
                    if new_rhs == ode.rhs {
                        kernel.clone()
                    } else {
                        let new_ode_id = out.model.add_user_ode(
                            ode.time_var,
                            ode.state_var,
                            ode.state_dim,
                            new_rhs,
                            ode.stiff,
                            ode.span,
                        );
                        let prefix = if stiff {
                            numenomics_model::ODE_BDF_USER_PREFIX
                        } else {
                            numenomics_model::ODE_RK45_USER_PREFIX
                        };
                        numenomics_model::KernelId::new(format!("{prefix}{new_ode_id}"))
                    }
                } else if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                {
                    let alg = model.user_algebra(alg_id).ok_or_else(|| {
                        format!(
                            "unknown UserAlgebraDef id {alg_id} for `{kernel}` during replication"
                        )
                    })?;
                    if alg.state_dim == self.old_dim {
                        return Err(self.unsupported(
                            "user-defined algebra solver state dimension matches the replicated plate",
                        ));
                    }
                    let new_residual = self.expr(out, alg.residual)?;
                    if new_residual == alg.residual {
                        kernel.clone()
                    } else {
                        let new_alg_id = out.model.add_user_algebra(
                            alg.state_var,
                            alg.state_dim,
                            new_residual,
                            alg.span,
                        );
                        numenomics_model::KernelId::new(format!(
                            "{}{new_alg_id}",
                            numenomics_model::ALGEBRA_SOLVER_USER_PREFIX
                        ))
                    }
                } else {
                    kernel.clone()
                };
                ExprKind::Call {
                    kernel: new_kernel,
                    args: self.all(out, args)?,
                }
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } if *dim == self.old_dim => self.lookup_in_plate(out, *source, *axis, *index)?,
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => ExprKind::Gather {
                source: self.expr(out, *source)?,
                dim: *dim,
                axis: *axis,
                index: self.expr(out, *index)?,
            },
            ExprKind::Reduce { op, arg, dims } => {
                if dims.contains(&self.old_dim) {
                    return Err(self.unsupported("the likelihood reduces over the plate"));
                }
                ExprKind::Reduce {
                    op: *op,
                    arg: self.expr(out, *arg)?,
                    dims: dims.clone(),
                }
            }
            ExprKind::Contract { inputs, output } => {
                let contracted = inputs.iter().any(|(input, labels)| {
                    self.checked.expr_ty(*input).is_some_and(|ty| {
                        ty.dims
                            .iter()
                            .zip(labels)
                            .any(|(&d, label)| d == self.old_dim && !output.contains(label))
                    })
                });
                if contracted {
                    return Err(self.unsupported("the likelihood contracts over the plate"));
                }
                ExprKind::Contract {
                    inputs: inputs
                        .iter()
                        .map(|(input, labels)| Ok((self.expr(out, *input)?, labels.clone())))
                        .collect::<Result<_, String>>()?,
                    output: output.clone(),
                }
            }
            ExprKind::LinOp(_) => {
                return Err(self.unsupported("a structured matrix couples its elements"));
            }
            ExprKind::Scan { .. } => {
                return Err(self.unsupported("a `scan` runs across it"));
            }
        };
        let id = out.model.exprs.push(kind, node.span);
        self.exprs.insert(expr, id);
        Ok(id)
    }

    /// `source[index]` where `index` selects an element of `D`.
    fn lookup_in_plate(
        &mut self,
        out: &mut ReplicatedModel,
        source: ExprId,
        axis: usize,
        index: ExprId,
    ) -> Result<ExprKind, String> {
        if !self.is_plate_index(index) {
            // `D` is the target of a lookup, so it stays the original dimension.
            if self.uses_plate_index(source) {
                return Err(self.unsupported("a lookup into the plate also uses its index"));
            }
            return Ok(ExprKind::Gather {
                source,
                dim: self.old_dim,
                axis,
                index: self.expr(out, index)?,
            });
        }
        if self.is_param(source) {
            let index = self.source_index(out);
            let span = out.model.span;
            return Ok(ExprKind::Gather {
                source,
                dim: self.old_dim,
                axis,
                index: out.model.exprs.push(index, span),
            });
        }
        Ok(ExprKind::Gather {
            source: self.expr(out, source)?,
            dim: self.new_dim,
            axis,
            index: self.plate_index(out),
        })
    }

    fn all(&mut self, out: &mut ReplicatedModel, args: &[ExprId]) -> Result<Vec<ExprId>, String> {
        args.iter().map(|&arg| self.expr(out, arg)).collect()
    }

    fn is_param(&self, expr: ExprId) -> bool {
        let model = self.checked.model();
        let Some(ExprKind::Atom {
            atom: Atom::Ref(var),
            ..
        }) = model.exprs.get(expr).map(|n| &n.kind)
        else {
            return false;
        };
        model
            .var(*var)
            .is_some_and(|v| !matches!(v.kind, VarKind::Data | VarKind::Deterministic))
    }

    fn plate_index(&self, out: &mut ReplicatedModel) -> ExprId {
        let span = out.model.span;
        out.model.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(self.new_dim),
                dims: Vec::new(),
            },
            span,
        )
    }

    /// `src[i]`, the original element behind replicated element `i`.
    fn source_index(&self, out: &mut ReplicatedModel) -> ExprKind {
        let source = self.source_map(out);
        ExprKind::Gather {
            source,
            dim: self.new_dim,
            axis: 0,
            index: self.plate_index(out),
        }
    }

    fn source_map(&self, out: &mut ReplicatedModel) -> ExprId {
        let span = out.model.span;
        out.model.exprs.push(var_ref(self.index_var), span)
    }

    /// A variable with a `D` axis, as a tensor over `D__rep`.
    fn whole_variable(
        &mut self,
        out: &mut ReplicatedModel,
        var: VarId,
    ) -> Result<ExprKind, String> {
        if let Some(&copy) = self.vars.get(&var) {
            return Ok(var_ref(copy));
        }
        let decl = self
            .checked
            .model()
            .var(var)
            .ok_or_else(|| format!("unknown variable {var:?}"))?;
        let occurrences = decl.ty.dims.iter().filter(|&&d| d == self.old_dim);
        if occurrences.count() != 1 {
            return Err(self.unsupported(&format!("`{}` pairs its elements", decl.name)));
        }
        let mut copy = decl.clone();
        copy.name = format!("{}{SUFFIX}", decl.name);
        for dim in &mut copy.ty.dims {
            if *dim == self.old_dim {
                *dim = self.new_dim;
            }
        }
        match decl.kind {
            VarKind::Data => {
                // One data variable may be copied over several plates.
                if out.model.var_by_name(&copy.name).is_some() {
                    copy.name = format!("{}_{}", copy.name, self.new_dim.0);
                }
                let axis = decl.ty.dims.iter().position(|&d| d == self.old_dim);
                out.data.push(ReplicatedData {
                    source: decl.clone(),
                    name: copy.name.clone(),
                    axis: axis.unwrap_or(0),
                    is_target: self.targets.contains(&var),
                });
            }
            VarKind::Deterministic => {
                let init = decl
                    .init
                    .ok_or_else(|| format!("`{}` has no definition", decl.name))?;
                copy.init = Some(self.expr(out, init)?);
            }
            _ => {
                let source = out.model.exprs.push(var_ref(var), decl.span);
                return Ok(ExprKind::Gather {
                    source,
                    dim: self.old_dim,
                    axis: 0,
                    index: self.source_map(out),
                });
            }
        }
        let id = push_var(&mut out.model, copy);
        self.vars.insert(var, id);
        Ok(var_ref(id))
    }
}

const fn var_ref(var: VarId) -> ExprKind {
    ExprKind::Atom {
        atom: Atom::Ref(var),
        dims: Vec::new(),
    }
}

fn push_var(model: &mut Model, mut decl: VarDecl) -> VarId {
    let id = VarId(model.vars.iter().map(|v| v.id.0 + 1).max().unwrap_or(0));
    decl.id = id;
    model.vars.push(decl);
    id
}

fn dim_len(dim: &Dim, data: &BoundData) -> Result<usize, String> {
    match &dim.size {
        Size::Static(n) => Ok(*n),
        Size::Dynamic(name) => data
            .dim_sizes
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing size of dimension `{name}`")),
    }
}

fn concat_along_axis<T: Copy>(
    first: &[T],
    second: &[T],
    shape: &[usize],
    axis: usize,
) -> Result<Vec<T>, String> {
    let len: usize = shape.iter().product();
    if first.len() != len || second.len() != len {
        return Err(format!(
            "arrays of length {} and {} do not match shape {shape:?}",
            first.len(),
            second.len()
        ));
    }
    let block: usize = shape[axis..].iter().product();
    Ok(first
        .chunks_exact(block.max(1))
        .zip(second.chunks_exact(block.max(1)))
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_model::Outcome;
    use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
    use numenomics_syntax::{ModuleRegistry, compile_source};

    fn log_density(model: &Model, data: &BoundData, params: &ParamEnv) -> f64 {
        let env = DataEnv {
            dim_sizes: data.dim_sizes.clone(),
            reals: data.reals.clone(),
            ints: data.ints.clone(),
        };
        match RefInterpreter::new(model).eval_log_density(&env, params) {
            Outcome::Finite(v) => v,
            other => panic!("{other:?}"),
        }
    }

    /// `log p_rep(θ, y, y') = log p(θ, y) + log p(θ, y') − log p(θ)`, with no sampler involved.
    fn assert_same_latents_twice(
        source: &str,
        observed: &BoundData,
        y_rep: &[(&str, Vec<f64>)],
        params: &ParamEnv,
    ) -> ReplicatedModel {
        let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
        let mut prior = model.clone();
        prior.factors.retain(|f| {
            !matches!(
                f.kind,
                FactorKind::Dist {
                    role: FactorRole::Observed,
                    ..
                }
            )
        });
        let y_rep: BTreeMap<String, Vec<f64>> = y_rep
            .iter()
            .map(|(name, v)| ((*name).to_owned(), v.clone()))
            .collect();
        let mut second = observed.clone();
        for (name, v) in &y_rep {
            if second.ints.contains_key(name) {
                #[allow(clippy::cast_possible_truncation)]
                second
                    .ints
                    .insert(name.clone(), v.iter().map(|x| *x as i64).collect());
            } else {
                second.reals.insert(name.clone(), v.clone());
            }
        }

        let replicated = ReplicatedModel::build(&model).expect("replicate");
        check_model(&replicated.model).expect("replicated model is well-typed");
        let both = replicated.bind(observed, &y_rep).expect("bind");
        let got = log_density(&replicated.model, &both, params);
        let want = log_density(&model, observed, params) + log_density(&model, &second, params)
            - log_density(&prior, observed, params);
        assert!(
            (got - want).abs() < 1e-11 * want.abs().max(1.0),
            "{got} vs {want}"
        );

        let latents = |m: &Model| {
            m.vars
                .iter()
                .filter(|v| v.kind == VarKind::Param)
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(latents(&replicated.model), latents(&model));
        replicated
    }

    #[test]
    fn plate_of_the_latents_is_not_duplicated() {
        let source = "model schools[School](y: real[School], sigma: real[School]) {\n    \
            mu ~ normal(0, 5)\n    tau: positive ~ half_cauchy(5)\n    plate j in School {\n        \
            theta[j] ~ normal(mu, tau)\n        observe y[j] ~ normal(theta[j], sigma[j])\n    }\n}\n";
        let observed = BoundData::new()
            .with_dim("School", 3)
            .with_reals("y", vec![28.0, 8.0, -3.0])
            .with_reals("sigma", vec![15.0, 10.0, 16.0]);
        let params = ParamEnv::new()
            .with_real("mu", 4.0)
            .with_real("tau", 3.0)
            .with_reals("theta", vec![5.0, 1.0, -2.0]);
        let replicated =
            assert_same_latents_twice(source, &observed, &[("y", vec![11.0, -6.0, 2.5])], &params);
        let both = replicated
            .bind(
                &observed,
                &BTreeMap::from([("y".to_owned(), vec![11.0, -6.0, 2.5])]),
            )
            .expect("bind");
        assert_eq!(both.dim_sizes["School"], 3);
        assert_eq!(both.dim_sizes["School__rep"], 6);
        assert_eq!(both.reals["y__rep"], [28.0, 8.0, -3.0, 11.0, -6.0, 2.5]);
        assert_eq!(both.ints["School__rep_src"], [0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn covariates_deterministics_and_centering_keep_their_values() {
        // `mean(x)` must stay the mean of the original plate; `eta` is a whole tensor over it.
        let source = "model reg[Group, Obs, K](g: index[Group][Obs], x: real[Obs, K], w: real[Obs], n: int[Obs]) {\n    \
            beta: real[K] ~ normal(0, 1)\n    tau: positive ~ half_normal(1)\n    \
            plate j in Group {\n        a[j] ~ normal(0, tau)\n    }\n    \
            eta = x @ beta\n    center = mean(w)\n    plate i in Obs {\n        \
            observe n[i] ~ poisson_log(eta[i] + a[g[i]] + 0.3 * (w[i] - center))\n    }\n}\n";
        let observed = BoundData::new()
            .with_dim("Group", 2)
            .with_dim("Obs", 3)
            .with_dim("K", 2)
            .with_indices("g", &[1, 0, 1])
            .with_reals("x", vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6])
            .with_reals("w", vec![1.0, 2.0, 6.0])
            .with_ints("n", vec![2, 0, 1]);
        let params = ParamEnv::new()
            .with_reals("beta", vec![0.7, -0.4])
            .with_real("tau", 0.8)
            .with_reals("a", vec![0.3, -0.5]);
        assert_same_latents_twice(source, &observed, &[("n", vec![1.0, 3.0, 0.0])], &params);
    }

    #[test]
    fn crossed_plates_and_several_outcomes_are_replicated_once_each() {
        let source = "model two[Subject, Trial](y: real[Subject, Trial], z: int[Subject]) {\n    \
            s: positive ~ exponential(1)\n    plate i in Subject {\n        a[i] ~ normal(0, 1)\n        \
            observe z[i] ~ bernoulli_logit(a[i])\n    }\n    plate i in Subject {\n        \
            plate t in Trial {\n            observe y[i, t] ~ normal(a[i], s) | weight(2)\n        }\n    }\n}\n";
        let observed = BoundData::new()
            .with_dim("Subject", 2)
            .with_dim("Trial", 3)
            .with_reals("y", vec![0.1, 0.2, 0.3, 1.1, 1.2, 1.3])
            .with_ints("z", vec![1, 0]);
        let params = ParamEnv::new()
            .with_real("s", 0.6)
            .with_reals("a", vec![0.4, -0.9]);
        let replicated = assert_same_latents_twice(
            source,
            &observed,
            &[
                ("y", vec![9.0, 8.0, 7.0, 6.0, 5.0, 4.0]),
                ("z", vec![0.0, 1.0]),
            ],
            &params,
        );
        // `y` is replicated over the plate without latents, `z` over the only one it has.
        let names: Vec<&str> = replicated.dims.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, ["Subject__rep", "Trial__rep"]);
    }

    #[test]
    fn models_without_an_exchangeable_likelihood_are_refused() {
        let build = |source: &str| {
            let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
            ReplicatedModel::build(&model).expect_err("must refuse")
        };
        let seq = build(
            "model m[seq Time](y: real[Time]) {\n    mu ~ normal(0, 1)\n    plate t in Time {\n        \
             observe y[t] ~ normal(mu, 1)\n    }\n}\n",
        );
        assert!(seq.contains("not Seq dimension `Time`"), "{seq}");
        let reread = build(
            "model m[Obs](y: real[Obs], z: real[Obs]) {\n    mu ~ normal(0, 1)\n    plate i in Obs {\n        \
             observe y[i] ~ normal(mu, 1)\n        observe z[i] ~ normal(mu * y[i], 1)\n    }\n}\n",
        );
        assert!(reread.contains("cannot replicate `y`"), "{reread}");
        // Simulating both factors in turn would keep only the draw of the second.
        let overlapping = build(
            "model m[Obs](y: real[Obs]) {\n    mu ~ normal(0, 1)\n    plate i in Obs {\n        \
             observe y[i] ~ normal(mu, 1)\n        observe y[i] ~ normal(mu, 2)\n    }\n}\n",
        );
        assert!(
            overlapping.contains("more than one `observe` targets"),
            "{overlapping}"
        );
    }

    const TINY_HMM: &str = r"
model tiny_hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

    fn brute_force_hmm_log_lik(
        pi: &[f64; 2],
        trans: &[f64; 4],
        mu: &[f64; 2],
        sigma: f64,
        y: &[f64],
    ) -> f64 {
        use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
        let t_len = y.len();
        let n_paths = 1usize << t_len;
        let mut path_lps = Vec::with_capacity(n_paths);
        for mut code in 0..n_paths {
            let mut prev = 0usize;
            let mut lp = 0.0_f64;
            for (t, &yt) in y.iter().enumerate() {
                let s = code & 1;
                code >>= 1;
                lp += if t == 0 {
                    pi[s].ln()
                } else {
                    trans[prev * 2 + s].ln()
                };
                let r = (yt - mu[s]) / sigma;
                lp += -HALF_LN_2PI - sigma.ln() - 0.5 * r * r;
                prev = s;
            }
            path_lps.push(lp);
        }
        log_sum_exp(&path_lps)
    }

    /// Exact enumeration of tiny HMM posteriors for both `IndependentSequence` and
    /// `PrefixContinuation`, plus negative check proving wrong boundary transition diverges.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn exact_enumeration_tiny_hmm_independent_vs_continuation_and_wrong_boundary() {
        use numenomics_core::special::log_sum_exp;
        use numenomics_model::Posterior;
        use numenomics_passes::{CompileOptions, ReducedPosterior, compile_plan};

        let model = compile_source(TINY_HMM, &ModuleRegistry::new(), None).expect("compile");
        let y_o = vec![-1.6, 1.4, -1.2];
        let y_r = vec![-1.5, 1.3, -1.1];
        let mut y_concat = y_o.clone();
        y_concat.extend_from_slice(&y_r);

        // Strongly biased initial state + strongly alternating transitions make the boundary
        // transition unmistakable (resetting to `pi` vs transitioning via `trans[z[T-1]]`).
        let pi = [0.92_f64, 0.08];
        let trans = [0.10_f64, 0.90, 0.90, 0.10];
        let mu = [-1.5_f64, 1.5];
        let sigma = 0.6_f64;

        let observed = BoundData::new()
            .with_dim("Time", y_o.len())
            .with_dim("State", 2)
            .with_reals("y", y_o.clone());

        // Compute exact global prior log p(pi, trans, mu, sigma) by subtracting marginal log_lik
        // from the Pass-3 marginalized original model density.
        let orig_plan = compile_plan(&model, CompileOptions::default()).expect("orig plan");
        assert_eq!(orig_plan.hmm_marginals.len(), 1);
        let orig_post = ReducedPosterior::bind(orig_plan, &observed).expect("bind orig");
        let theta_constrained = vec![
            pi[0], pi[1], trans[0], trans[1], trans[2], trans[3], mu[0], mu[1], sigma,
        ];
        let q = orig_post
            .inverse_transform(&theta_constrained)
            .expect("inverse_transform");
        let (_, log_jac) = orig_post.forward_transform(&q).expect("forward_transform");
        let orig_lp_constrained = orig_post
            .evaluator()
            .value_grad(&q, &mut vec![0.0; q.len()])
            .as_finite()
            .expect("orig lp")
            - log_jac;
        let ll_o = brute_force_hmm_log_lik(&pi, &trans, &mu, sigma, &y_o);
        let ll_r = brute_force_hmm_log_lik(&pi, &trans, &mu, sigma, &y_r);
        let ll_concat = brute_force_hmm_log_lik(&pi, &trans, &mu, sigma, &y_concat);
        let log_global_prior = orig_lp_constrained - ll_o;

        // 1. IndependentSequence: p(theta) * p(y_o | theta) * p(y_r | theta).
        let indep =
            ReplicatedModel::build_with_policy(&model, Some(SeqSbcPolicy::IndependentSequence))
                .expect("build indep");
        check_model(&indep.model).expect("indep well-typed");
        let indep_plan = compile_plan(&indep.model, CompileOptions::default()).expect("indep plan");
        assert_eq!(
            indep_plan.hmm_marginals.len(),
            2,
            "IndependentSequence must produce two separate Pass 3 HMM chains with boundary reset"
        );
        indep_plan
            .replay_certificates()
            .expect("both HMM certs verify");
        let indep_bound = indep
            .bind(&observed, &BTreeMap::from([("y".to_owned(), y_r.clone())]))
            .expect("bind indep");
        let indep_post = ReducedPosterior::bind(indep_plan, &indep_bound).expect("indep post");
        let indep_lp = indep_post
            .evaluator()
            .value_grad(&q, &mut vec![0.0; q.len()])
            .as_finite()
            .expect("indep lp")
            - log_jac;
        let expected_indep = log_global_prior + ll_o + ll_r;
        assert!(
            (indep_lp - expected_indep).abs() < 1e-10,
            "IndependentSequence HMM marginal mismatch: got {indep_lp}, want {expected_indep}"
        );

        // Also verify RefInterpreter brute-force sum over all 2^3 * 2^3 = 64 path pairs matches!
        let mut ref_terms = Vec::with_capacity(64);
        for code_o in 0..8usize {
            let z_o = vec![code_o & 1, (code_o >> 1) & 1, (code_o >> 2) & 1];
            for code_r in 0..8usize {
                let z_r = vec![code_r & 1, (code_r >> 1) & 1, (code_r >> 2) & 1];
                let params = ParamEnv::new()
                    .with_reals("pi", pi.to_vec())
                    .with_reals("trans", trans.to_vec())
                    .with_reals("mu", mu.to_vec())
                    .with_real("sigma", sigma)
                    .with_discrete("z", z_o.clone())
                    .with_discrete("z__rep", z_r);
                ref_terms.push(log_density(&indep.model, &indep_bound, &params));
            }
        }
        let ref_indep_marg = log_sum_exp(&ref_terms);
        assert!(
            (ref_indep_marg - expected_indep).abs() < 1e-10,
            "RefInterpreter 64-path enumeration mismatch: {ref_indep_marg} vs {expected_indep}"
        );

        // 2. PrefixContinuation: p(theta) * p(y_0:5 | theta) with uninterrupted transition.
        let cont = ReplicatedModel::build_with_policy(
            &model,
            Some(SeqSbcPolicy::PrefixContinuation {
                horizon: Some(y_r.len()),
            }),
        )
        .expect("build cont");
        check_model(&cont.model).expect("cont well-typed");
        let cont_plan = compile_plan(&cont.model, CompileOptions::default()).expect("cont plan");
        assert_eq!(
            cont_plan.hmm_marginals.len(),
            1,
            "PrefixContinuation must retain a single uninterrupted Pass 3 HMM chain"
        );
        cont_plan
            .replay_certificates()
            .expect("continuation HMM cert verifies");
        let cont_bound = cont
            .bind(
                &observed,
                &BTreeMap::from([("y".to_owned(), y_concat.clone())]),
            )
            .expect("bind cont");
        assert_eq!(cont_bound.dim_sizes["Time"], 6);
        let cont_post = ReducedPosterior::bind(cont_plan, &cont_bound).expect("cont post");
        let cont_lp = cont_post
            .evaluator()
            .value_grad(&q, &mut vec![0.0; q.len()])
            .as_finite()
            .expect("cont lp")
            - log_jac;
        let expected_cont = log_global_prior + ll_concat;
        assert!(
            (cont_lp - expected_cont).abs() < 1e-10,
            "PrefixContinuation HMM marginal mismatch: got {cont_lp}, want {expected_cont}"
        );

        // 3. Negative boundary check: naive concatenation vs independent reset differ sharply!
        let boundary_gap = (indep_lp - cont_lp).abs();
        assert!(
            boundary_gap > 1.0,
            "wrong boundary transition must produce a large density discrepancy, got {boundary_gap} \
             (indep={indep_lp}, cont={cont_lp})"
        );
    }

    /// AR(1) continuation check against exact analytic conditional law, verifying the global
    /// prior appears once in both `IndependentSequence` and `PrefixContinuation`.
    #[test]
    fn ar1_analytic_conditional_law_and_single_global_prior() {
        use numenomics_core::special::HALF_LN_2PI;

        let src = r"
model ar1[seq Time](y: real[Time]) {
    mu0 ~ normal(0, 3)
    phi ~ normal(0, 0.5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        observe y[t] ~ normal(select(t == 0, mu0, phi * y[t - 1]), sigma)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile ar1");
        let y_o = vec![1.2, 0.9, 0.5, 0.2];
        let y_r = vec![-0.1, -0.3, -0.2];
        let mut y_concat = y_o.clone();
        y_concat.extend_from_slice(&y_r);

        let observed = BoundData::new()
            .with_dim("Time", y_o.len())
            .with_reals("y", y_o.clone());
        let (mu0, phi, sigma) = (0.7_f64, 0.65_f64, 0.8_f64);
        let params = ParamEnv::new()
            .with_real("mu0", mu0)
            .with_real("phi", phi)
            .with_real("sigma", sigma);

        let normal_lpdf = |x: f64, mean: f64, sd: f64| {
            let z = (x - mean) / sd;
            -HALF_LN_2PI - sd.ln() - 0.5 * z * z
        };
        let log_prior = normal_lpdf(mu0, 0.0, 3.0) + normal_lpdf(phi, 0.0, 0.5) - sigma;
        let orig_lp = log_density(&model, &observed, &params);

        // 1. PrefixContinuation: exact conditional log p(y_T:T+H | theta, y_0:T), global prior once!
        let cont = ReplicatedModel::build_with_policy(
            &model,
            Some(SeqSbcPolicy::PrefixContinuation {
                horizon: Some(y_r.len()),
            }),
        )
        .expect("build ar1 cont");
        let cont_bound = cont
            .bind(
                &observed,
                &BTreeMap::from([("y".to_owned(), y_concat.clone())]),
            )
            .expect("bind ar1 cont");
        let cont_lp = log_density(&cont.model, &cont_bound, &params);

        let mut analytic_cond_ll = 0.0_f64;
        for h in 0..y_r.len() {
            let prev = if h == 0 {
                *y_o.last().unwrap()
            } else {
                y_r[h - 1]
            };
            analytic_cond_ll += normal_lpdf(y_r[h], phi * prev, sigma);
        }
        assert!(
            ((cont_lp - orig_lp) - analytic_cond_ll).abs() < 1e-12,
            "AR(1) continuation conditional log-density mismatch: got {}, want {analytic_cond_ll}",
            cont_lp - orig_lp
        );
        // Verify global prior appears ONCE (not twice):
        let mut full_ll = normal_lpdf(y_concat[0], mu0, sigma);
        for t in 1..y_concat.len() {
            full_ll += normal_lpdf(y_concat[t], phi * y_concat[t - 1], sigma);
        }
        assert!(
            (cont_lp - (log_prior + full_ll)).abs() < 1e-12,
            "AR(1) continuation must include global prior exactly once"
        );

        // 2. IndependentSequence: global prior appears ONCE, y_r starts fresh from mu0!
        let y_r_same_len = vec![-0.1, -0.3, -0.2, 0.4];
        let indep =
            ReplicatedModel::build_with_policy(&model, Some(SeqSbcPolicy::IndependentSequence))
                .expect("build ar1 indep");
        let indep_bound = indep
            .bind(
                &observed,
                &BTreeMap::from([("y".to_owned(), y_r_same_len.clone())]),
            )
            .expect("bind ar1 indep");
        let indep_lp = log_density(&indep.model, &indep_bound, &params);
        let mut rep_ll = normal_lpdf(y_r_same_len[0], mu0, sigma);
        for t in 1..y_r_same_len.len() {
            rep_ll += normal_lpdf(y_r_same_len[t], phi * y_r_same_len[t - 1], sigma);
        }
        assert!(
            ((indep_lp - orig_lp) - rep_ll).abs() < 1e-12,
            "AR(1) independent sequence mismatch: got {}, want {rep_ll}",
            indep_lp - orig_lp
        );
    }

    #[test]
    fn seq_continuation_rejects_unsound_structures_and_independent_allows_covariates() {
        let build_policy = |source: &str, policy: Option<SeqSbcPolicy>| {
            let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
            ReplicatedModel::build_with_policy(&model, policy)
        };

        // Covariates over Seq: allowed in IndependentSequence, rejected in PrefixContinuation.
        let with_cov = r"
model cov_seq[seq Time](x: real[Time], y: real[Time]) {
    beta ~ normal(0, 1)
    plate t in Time {
        observe y[t] ~ normal(beta * x[t], 1)
    }
}
";
        assert!(build_policy(with_cov, Some(SeqSbcPolicy::IndependentSequence)).is_ok());
        let cov_err = build_policy(
            with_cov,
            Some(SeqSbcPolicy::PrefixContinuation { horizon: Some(2) }),
        )
        .expect_err("must reject Time covariate in continuation");
        assert!(cov_err.contains("covariate"), "{cov_err}");

        // Static Seq dim: rejected in PrefixContinuation, allowed in IndependentSequence.
        let static_seq = r"
model stat_seq[seq Time = 4](y: real[Time]) {
    mu ~ normal(0, 1)
    plate t in Time {
        observe y[t] ~ normal(mu, 1)
    }
}
";
        assert!(build_policy(static_seq, Some(SeqSbcPolicy::IndependentSequence)).is_ok());
        let static_err = build_policy(
            static_seq,
            Some(SeqSbcPolicy::PrefixContinuation { horizon: Some(2) }),
        )
        .expect_err("must reject static Seq dim in continuation");
        assert!(static_err.contains("static size"), "{static_err}");

        // Reduction over Seq dim: rejected in PrefixContinuation (changes prefix density).
        let reduced_seq = r"
model red_seq[seq Time](y: real[Time]) {
    plate t in Time {
        x[t] ~ normal(0, 1)
    }
    m = mean(x)
    plate t in Time {
        observe y[t] ~ normal(x[t] - m, 1)
    }
}
";
        let red_err = build_policy(
            reduced_seq,
            Some(SeqSbcPolicy::PrefixContinuation { horizon: Some(2) }),
        )
        .expect_err("must reject Reduce over Time in continuation");
        assert!(red_err.contains("reduces over"), "{red_err}");
        // IndependentSequence handles self-contained local reductions cleanly!
        assert!(build_policy(reduced_seq, Some(SeqSbcPolicy::IndependentSequence)).is_ok());

        // Self-reading y[t] inside its own observe: rejected as non-causal.
        let circular_obs = r"
model circ[seq Time](y: real[Time]) {
    phi ~ normal(0, 1)
    plate t in Time {
        observe y[t] ~ normal(phi * y[t], 1)
    }
}
";
        let circ_err = build_policy(circular_obs, Some(SeqSbcPolicy::IndependentSequence))
            .expect_err("must reject circular y[t]");
        assert!(circ_err.contains("non-causal"), "{circ_err}");
    }

    #[test]
    fn continuation_bind_and_bind_template_reject_horizon_overflow_without_allocating() {
        let src = r"
model seq_ovf[seq Time](y: real[Time]) {
    mu ~ normal(0, 1)
    plate t in Time {
        observe y[t] ~ normal(mu, 1)
    }
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, Some("seq_ovf")).expect("compile");
        let rep = ReplicatedModel::build_with_policy(
            &model,
            Some(SeqSbcPolicy::PrefixContinuation {
                horizon: Some(usize::MAX),
            }),
        )
        .expect("build replicated model");
        let observed = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y", vec![0.5, 1.0, 1.5]);

        let err_lens = rep
            .resolve_continuation_lens(&observed)
            .expect_err("resolve_continuation_lens must reject horizon=usize::MAX");
        assert!(err_lens.contains("overflow"), "{err_lens}");

        let err_tpl = rep
            .bind_template(&observed)
            .expect_err("bind_template must reject horizon=usize::MAX without allocating");
        assert!(err_tpl.contains("overflow"), "{err_tpl}");

        let mut y_rep = BTreeMap::new();
        y_rep.insert("y".to_owned(), vec![0.5, 1.0, 1.5]);
        let err_bind = rep
            .bind(&observed, &y_rep)
            .expect_err("bind must reject horizon=usize::MAX without overflowing");
        assert!(err_bind.contains("overflow"), "{err_bind}");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn plated_and_seq_user_algebra_solver_replicates_and_clones_residual_cleanly() {
        use numenomics_model::Posterior;
        // 1. Plated `Set` dim: `algebra_solver` residual captures plated parameter `theta[i]`.
        let plated_src = r"
model alg_plated[N, seq K = 1](y_guess: real[K], y_obs: real[N]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        theta[i] ~ normal(mu, 1.0)
        root = algebra_solver(y_guess) with |y| {
            vec_like(y, y[0] - theta[i])
        }
        observe y_obs[i] ~ normal(root[0], sigma)
    }
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let plated_model = numenomics_syntax::compile_source(plated_src, &reg, Some("alg_plated"))
            .expect("compile alg_plated");
        let plated_rep = ReplicatedModel::build(&plated_model).expect("replicate alg_plated");
        assert!(
            plated_rep.model.user_algebras.len() >= 2,
            "PlateCopy must clone UserAlgebraDef for the replicated plate, got {}",
            plated_rep.model.user_algebras.len()
        );
        // The cloned algebra residual must rebind `PlateIndex(N)` to the replicated plate dim
        // (leaving zero stale references to the original plate dim `N`).
        let orig_n = plated_model
            .dims
            .iter()
            .find(|d| d.name == "N")
            .expect("orig N dim")
            .id;
        let cloned_alg = plated_rep
            .model
            .user_algebras
            .last()
            .expect("cloned UserAlgebraDef");
        assert!(
            !crate::effects::any_reachable(&plated_rep.model, &[cloned_alg.residual], |k| {
                matches!(
                    k,
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(d),
                        ..
                    } if *d == orig_n
                )
            }),
            "cloned plated UserAlgebraDef::residual must NOT reference original plate dim N"
        );
        assert!(
            crate::effects::any_reachable(&plated_rep.model, &[cloned_alg.residual], |k| {
                matches!(
                    k,
                    ExprKind::Atom {
                        atom: Atom::PlateIndex(d),
                        ..
                    } if *d != orig_n
                )
            }),
            "cloned plated UserAlgebraDef::residual must reference the replicated plate dim"
        );
        let obs_plated = BoundData::new()
            .with_dim("N", 3)
            .with_reals("y_guess", vec![0.0])
            .with_reals("y_obs", vec![0.5, -0.3, 1.1]);
        let mut y_rep_plated = BTreeMap::new();
        y_rep_plated.insert("y_obs".to_owned(), vec![0.2, 0.4, -0.1]);
        let bound_plated = plated_rep
            .bind(&obs_plated, &y_rep_plated)
            .expect("bind replicated plated algebra_solver");
        let plan_plated = numenomics_passes::compile_plan(
            &plated_rep.model,
            numenomics_passes::CompileOptions::default(),
        )
        .expect("compile replicated plated algebra_solver plan");
        let post_plated = numenomics_passes::ReducedPosterior::bind(plan_plated, &bound_plated)
            .expect("bind replicated plated algebra_solver posterior");
        let q_p = vec![0.0; post_plated.layout().total_dim];
        let mut g_p = vec![0.0; post_plated.layout().total_dim];
        assert!(matches!(
            post_plated.evaluator().value_grad(&q_p, &mut g_p),
            numenomics_model::Outcome::Finite(_)
        ));
        assert!(g_p.iter().all(|v| v.is_finite()));

        // 2. Independent-sequence `Seq` dim: `SeqExprCloner` must clone `UserAlgebraDef` too!
        let seq_src = r"
model alg_seq[seq Time, seq K = 1](y_guess: real[K], y_obs: real[Time]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        theta[t] ~ normal(mu, 1.0)
        root = algebra_solver(y_guess) with |y| {
            vec_like(y, y[0] - theta[t])
        }
        observe y_obs[t] ~ normal(root[0], sigma)
    }
}
";
        let seq_model = numenomics_syntax::compile_source(seq_src, &reg, Some("alg_seq"))
            .expect("compile alg_seq");
        let seq_rep =
            ReplicatedModel::build_with_policy(&seq_model, Some(SeqSbcPolicy::IndependentSequence))
                .expect("replicate alg_seq");
        assert!(
            seq_rep.model.user_algebras.len() >= 2,
            "SeqExprCloner must clone UserAlgebraDef for independent sequence replication, got {}",
            seq_rep.model.user_algebras.len()
        );
        let obs_seq = BoundData::new()
            .with_dim("Time", 3)
            .with_reals("y_guess", vec![0.0])
            .with_reals("y_obs", vec![0.5, -0.3, 1.1]);
        let mut y_rep_seq = BTreeMap::new();
        y_rep_seq.insert("y_obs".to_owned(), vec![0.2, 0.4, -0.1]);
        let bound_seq = seq_rep
            .bind(&obs_seq, &y_rep_seq)
            .expect("bind replicated seq algebra_solver");
        let plan_seq = numenomics_passes::compile_plan(
            &seq_rep.model,
            numenomics_passes::CompileOptions::default(),
        )
        .expect("compile replicated seq algebra_solver plan");
        let post_seq = numenomics_passes::ReducedPosterior::bind(plan_seq, &bound_seq)
            .expect("bind replicated seq algebra_solver posterior");
        let q_s = vec![0.0; post_seq.layout().total_dim];
        let mut g_s = vec![0.0; post_seq.layout().total_dim];
        assert!(matches!(
            post_seq.evaluator().value_grad(&q_s, &mut g_s),
            numenomics_model::Outcome::Finite(_)
        ));
        assert!(g_s.iter().all(|v| v.is_finite()));
    }
}
