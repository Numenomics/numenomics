//! Posterior draw reconstruction, Stan-ordered slot layouts, and worker diagnostics assembly.

use std::collections::{BTreeMap, BTreeSet};

use numenomics_cascade::cascade::engine::CascadeDiagnostics;
use numenomics_model::{Model, Posterior, Size, Stage, Support, VarKind};
use numenomics_passes::{BoundData, CompiledPlan, ReconstructScratch, ReducedPosterior};
use rayon::prelude::*;
use serde_json::Value;

use super::{NativeCascadeSession, OutputSlot, UnconstrainedSlot, WorkerDiagMeta};

impl NativeCascadeSession {
    pub(super) fn reconstruct_chains_flat(
        &self,
        chains: &[Vec<Vec<f64>>],
        root_seed: u64,
        parallel: bool,
    ) -> Result<Vec<f64>, String> {
        let n_chains = chains.len();
        let draws_per_chain = chains.first().map_or(0, Vec::len);
        let c_dim = self.param_names.len();
        if n_chains == 0 || draws_per_chain == 0 || c_dim == 0 {
            return Ok(Vec::new());
        }
        let chain_stride = draws_per_chain * c_dim;
        let mut flat = vec![0.0_f64; n_chains * chain_stride];

        if let Some(flat_plan) = &self.flat_plan {
            let recon_chain = |c_idx: usize, chain: &[Vec<f64>], chain_buf: &mut [f64]| {
                let mut scratch = ReconstructScratch::default();
                for (d_idx, q) in chain.iter().enumerate() {
                    let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                    let row = &mut chain_buf[d_idx * c_dim..(d_idx + 1) * c_dim];
                    self.posterior.reconstruct_flat_into(
                        q,
                        recon_seed,
                        flat_plan,
                        &mut scratch,
                        row,
                    )?;
                }
                Ok::<(), String>(())
            };

            if parallel && n_chains > 1 {
                flat.par_chunks_exact_mut(chain_stride)
                    .enumerate()
                    .try_for_each(|(c_idx, chain_buf)| {
                        recon_chain(c_idx, &chains[c_idx], chain_buf)
                    })?;
            } else if parallel && n_chains == 1 && draws_per_chain >= 256 {
                let n_threads = rayon::current_num_threads().max(1);
                let chunk_draws = draws_per_chain.div_ceil(n_threads).max(64);
                let chain = &chains[0];
                flat.par_chunks_mut(chunk_draws * c_dim)
                    .enumerate()
                    .try_for_each(|(chunk_idx, chunk_buf)| {
                        let start_d = chunk_idx * chunk_draws;
                        let n_d = chunk_buf.len() / c_dim;
                        let mut scratch = ReconstructScratch::default();
                        for local_d in 0..n_d {
                            let d_idx = start_d + local_d;
                            let recon_seed = draw_reconstruct_seed(root_seed, 0, d_idx);
                            let row = &mut chunk_buf[local_d * c_dim..(local_d + 1) * c_dim];
                            self.posterior.reconstruct_flat_into(
                                &chain[d_idx],
                                recon_seed,
                                flat_plan,
                                &mut scratch,
                                row,
                            )?;
                        }
                        Ok::<(), String>(())
                    })?;
            } else {
                for (c_idx, chain_buf) in flat.chunks_exact_mut(chain_stride).enumerate() {
                    recon_chain(c_idx, &chains[c_idx], chain_buf)?;
                }
            }
            return Ok(flat);
        }

        // Fallback when `flat_plan` could not be precompiled (e.g. unlowered `*_rng` emits).
        for (c_idx, chain) in chains.iter().enumerate() {
            for (d_idx, q) in chain.iter().enumerate() {
                let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                let draw = self.posterior.reconstruct(q, recon_seed)?;
                let c_row = self.extract_constrained_row(&draw)?;
                let start = (c_idx * draws_per_chain + d_idx) * c_dim;
                flat[start..start + c_dim].copy_from_slice(&c_row);
            }
        }
        Ok(flat)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn reconstruct_chains_full(
        &self,
        chains: &[Vec<Vec<f64>>],
        root_seed: u64,
        parallel: bool,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let n_chains = chains.len();
        let draws_per_chain = chains.first().map_or(0, Vec::len);
        let c_dim = self.param_names.len();
        let u_dim = self.unc_dim;
        let total_draws = n_chains * draws_per_chain;

        if let Some(flat_plan) = &self.flat_plan {
            let recon_one_chain = |c_idx: usize, chain: &[Vec<f64>]| {
                let mut scratch = ReconstructScratch::default();
                let mut chain_c = Vec::with_capacity(chain.len());
                let mut chain_u = Vec::with_capacity(chain.len());
                for (d_idx, q) in chain.iter().enumerate() {
                    let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                    let mut c_row = vec![0.0_f64; c_dim];
                    self.posterior.reconstruct_flat_into(
                        q,
                        recon_seed,
                        flat_plan,
                        &mut scratch,
                        &mut c_row,
                    )?;
                    let mut u_row = vec![0.0_f64; u_dim];
                    flat_plan.copy_unconstrained_into(q, &scratch, &mut u_row)?;
                    chain_c.push(c_row);
                    chain_u.push(u_row);
                }
                Ok::<(Vec<Vec<f64>>, Vec<Vec<f64>>), String>((chain_c, chain_u))
            };

            let per_chain: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = if parallel && n_chains > 1 {
                chains
                    .par_iter()
                    .enumerate()
                    .map(|(c_idx, chain)| recon_one_chain(c_idx, chain))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                chains
                    .iter()
                    .enumerate()
                    .map(|(c_idx, chain)| recon_one_chain(c_idx, chain))
                    .collect::<Result<Vec<_>, _>>()?
            };

            let mut chains_constrained = Vec::with_capacity(n_chains);
            let mut draws_constrained = Vec::with_capacity(total_draws);
            let mut draws_unconstrained = Vec::with_capacity(total_draws);
            for (chain_c, chain_u) in per_chain {
                for row in &chain_c {
                    draws_constrained.push(row.clone());
                }
                chains_constrained.push(chain_c);
                draws_unconstrained.extend(chain_u);
            }
            return Ok((chains_constrained, draws_constrained, draws_unconstrained));
        }

        let mut chains_constrained = Vec::with_capacity(n_chains);
        let mut draws_constrained = Vec::with_capacity(total_draws);
        let mut draws_unconstrained = Vec::with_capacity(total_draws);
        for (c_idx, chain) in chains.iter().enumerate() {
            let mut chain_c = Vec::with_capacity(chain.len());
            for (d_idx, q) in chain.iter().enumerate() {
                let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                let draw = self.posterior.reconstruct(q, recon_seed)?;
                let c_row = self.extract_constrained_row(&draw)?;
                let u_row = self.extract_unconstrained_row(q, &draw)?;
                chain_c.push(c_row.clone());
                draws_constrained.push(c_row);
                draws_unconstrained.push(u_row);
            }
            chains_constrained.push(chain_c);
        }
        Ok((chains_constrained, draws_constrained, draws_unconstrained))
    }

    pub(super) fn build_worker_diagnostics(
        &self,
        diag: &CascadeDiagnostics,
        meta: &WorkerDiagMeta<'_>,
        evals_source: &str,
        abstain_reason: Option<&str>,
    ) -> Result<Value, String> {
        let mut val =
            serde_json::to_value(diag).map_err(|e| format!("serialize diagnostics: {e}"))?;
        let Some(obj) = val.as_object_mut() else {
            return Err("CascadeDiagnostics did not serialize to JSON object".to_owned());
        };
        obj.insert(
            "coordinate_space".to_owned(),
            Value::String("constrained".to_owned()),
        );
        obj.insert(
            "param_names".to_owned(),
            serde_json::to_value(&self.param_names).map_err(|e| e.to_string())?,
        );
        obj.insert("regime".to_owned(), Value::String(meta.regime.to_owned()));
        obj.insert(
            "access_contract".to_owned(),
            Value::String(self.regime.access_contract().to_owned()),
        );
        obj.insert(
            "evals_source".to_owned(),
            Value::String(evals_source.to_owned()),
        );
        obj.insert(
            "optimize_level".to_owned(),
            Value::from(meta.optimize_level),
        );
        obj.insert("reduced_dim".to_owned(), Value::from(meta.reduced_dim));
        obj.insert("original_dim".to_owned(), Value::from(self.unc_dim));
        obj.insert(
            "constrained_dim".to_owned(),
            Value::from(meta.constrained_dim),
        );
        obj.insert(
            "passes_fired".to_owned(),
            serde_json::to_value(meta.passes_fired).map_err(|e| e.to_string())?,
        );
        obj.insert(
            "certificates_verified".to_owned(),
            Value::from(meta.certificates_verified),
        );
        obj.insert(
            "model_hash".to_owned(),
            Value::String(meta.model_hash.to_owned()),
        );
        obj.insert("n_faults".to_owned(), Value::from(meta.n_faults));
        obj.insert("compile_s".to_owned(), Value::from(meta.compile_s));
        obj.insert("reconstruct_s".to_owned(), Value::from(meta.reconstruct_s));
        obj.insert(
            "normalization_provenance".to_owned(),
            Value::String(format!("{:?}", self.provenance)),
        );
        if let Some(lz) = meta.log_z {
            obj.insert("log_z".to_owned(), Value::from(lz));
        }
        if let Some(lb) = meta.log_z_lb {
            obj.insert("log_z_lb".to_owned(), Value::from(lb));
        }
        if let Some(ub) = meta.log_z_ub {
            obj.insert("log_z_ub".to_owned(), Value::from(ub));
        }
        if let Some(se) = meta.log_z_se {
            obj.insert("log_z_se".to_owned(), Value::from(se));
        }
        if let Some(rel) = meta.log_z_reliability {
            obj.insert(
                "log_z_reliability".to_owned(),
                Value::String(format!("{rel:?}")),
            );
        }
        if !self.import_warnings.is_empty() {
            obj.insert(
                "import_warnings".to_owned(),
                serde_json::to_value(&self.import_warnings).map_err(|e| e.to_string())?,
            );
        }
        if let Some(reason) = abstain_reason {
            obj.insert(
                "abstain_reason".to_owned(),
                Value::String(reason.to_owned()),
            );
        }
        // Mark whitebox_active true when either Layer-2 ModelGraph or Pass 2..5 compiler pass fired.
        let compiler_wb = meta.passes_fired.iter().any(|p| {
            p.starts_with("pass2:")
                || p.starts_with("pass3:")
                || p.starts_with("pass4:")
                || p.starts_with("pass5:")
        });
        obj.insert(
            "whitebox_active".to_owned(),
            Value::Bool(diag.whitebox_active || compiler_wb),
        );
        Ok(val)
    }

    fn extract_constrained_row(&self, draw: &numenomics_model::Draw) -> Result<Vec<f64>, String> {
        let mut row = Vec::with_capacity(self.output_slots.len());
        for slot in &self.output_slots {
            let vals = draw.values.get(&slot.var_name).ok_or_else(|| {
                format!(
                    "reconstructed draw missing parameter/emit `{}` (needed for `{}`)",
                    slot.var_name, slot.stan_name
                )
            })?;
            let &v = vals.get(slot.row_major_index).ok_or_else(|| {
                format!(
                    "reconstructed `{}` len {} out of bounds at index {} (shape {:?})",
                    slot.var_name,
                    vals.len(),
                    slot.row_major_index,
                    slot.shape
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "non-finite reconstructed value for `{}`: {v}",
                    slot.stan_name
                ));
            }
            row.push(v);
        }
        Ok(row)
    }

    fn extract_unconstrained_row(
        &self,
        q: &[f64],
        draw: &numenomics_model::Draw,
    ) -> Result<Vec<f64>, String> {
        let mut row = Vec::with_capacity(self.unc_dim);
        for slot in &self.unc_slots {
            if let Some((off, len)) = slot.surviving_q_range {
                row.extend_from_slice(&q[off..off + len]);
            } else {
                let vals = draw.values.get(&slot.var_name).ok_or_else(|| {
                    format!(
                        "reconstructed draw missing real-support parameter `{}`",
                        slot.var_name
                    )
                })?;
                if vals.len() != slot.expected_len {
                    return Err(format!(
                        "unconstrained slot `{}` len {} != expected {}",
                        slot.var_name,
                        vals.len(),
                        slot.expected_len
                    ));
                }
                row.extend_from_slice(vals);
            }
        }
        Ok(row)
    }
}

fn resolve_shape(
    model: &Model,
    dims: &[numenomics_model::DimId],
    data: &BoundData,
) -> Result<Vec<usize>, String> {
    let mut shape = Vec::with_capacity(dims.len());
    for &did in dims {
        let d = model
            .dim(did)
            .ok_or_else(|| format!("unknown dim {did:?}"))?;
        let n = match &d.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => *data
                .dim_sizes
                .get(name)
                .ok_or_else(|| format!("missing size for dynamic dimension `{name}`"))?,
        };
        shape.push(n);
    }
    Ok(shape)
}

fn push_stan_ordered_slots(
    var_name: &str,
    shape: &[usize],
    slots: &mut Vec<OutputSlot>,
    names: &mut Vec<String>,
) {
    match shape {
        [] => {
            slots.push(OutputSlot {
                var_name: var_name.to_owned(),
                shape: Vec::new(),
                row_major_index: 0,
                stan_name: var_name.to_owned(),
            });
            names.push(var_name.to_owned());
        }
        &[n] => {
            for i in 0..n {
                let stan_name = format!("{var_name}.{}", i + 1);
                slots.push(OutputSlot {
                    var_name: var_name.to_owned(),
                    shape: vec![n],
                    row_major_index: i,
                    stan_name: stan_name.clone(),
                });
                names.push(stan_name);
            }
        }
        &[rows, cols] => {
            // Stan flattens 2D matrices column-major (`var.1.1`, `var.2.1`, ..., `var.r.c`),
            // whereas `.num` stores tensors row-major (`row * cols + col`).
            for col in 0..cols {
                for row in 0..rows {
                    let stan_name = format!("{var_name}.{}.{}", row + 1, col + 1);
                    slots.push(OutputSlot {
                        var_name: var_name.to_owned(),
                        shape: vec![rows, cols],
                        row_major_index: row * cols + col,
                        stan_name: stan_name.clone(),
                    });
                    names.push(stan_name);
                }
            }
        }
        dims => {
            let total: usize = dims.iter().product();
            for flat in 0..total {
                let mut rem = flat;
                let mut coords = vec![0usize; dims.len()];
                for axis in (0..dims.len()).rev() {
                    coords[axis] = rem % dims[axis];
                    rem /= dims[axis];
                }
                let suffix: Vec<String> = coords.iter().map(|c| (c + 1).to_string()).collect();
                let stan_name = format!("{var_name}.{}", suffix.join("."));
                slots.push(OutputSlot {
                    var_name: var_name.to_owned(),
                    shape: dims.to_vec(),
                    row_major_index: flat,
                    stan_name: stan_name.clone(),
                });
                names.push(stan_name);
            }
        }
    }
}

pub(super) fn build_output_slots(
    plan: &CompiledPlan,
    data: &BoundData,
    include_stan_tp: bool,
) -> Result<(Vec<OutputSlot>, Vec<String>), String> {
    let mut slots = Vec::new();
    let mut names = Vec::new();
    let mut seen_vars: BTreeSet<String> = BTreeSet::new();

    for var in &plan.model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
        push_stan_ordered_slots(&var.name, &shape, &mut slots, &mut names);
        seen_vars.insert(var.name.clone());
    }

    for emit in &plan.model.emits {
        if seen_vars.contains(&emit.name) {
            continue;
        }
        let shape = resolve_shape(&plan.model, &emit.ty.dims, data)?;
        push_stan_ordered_slots(&emit.name, &shape, &mut slots, &mut names);
        seen_vars.insert(emit.name.clone());
    }

    if include_stan_tp {
        for var in &plan.model.vars {
            if var.kind == VarKind::Deterministic
                && !var.internal
                && var.ty.stage >= Stage::Param
                && var.ty.dims.len() <= 1
                && !matches!(var.ty.support, Support::Spd(_))
                && !seen_vars.contains(&var.name)
            {
                let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
                push_stan_ordered_slots(&var.name, &shape, &mut slots, &mut names);
                seen_vars.insert(var.name.clone());
            }
        }
    }

    Ok((slots, names))
}

pub(super) fn build_unconstrained_slots(
    posterior: &ReducedPosterior,
    data: &BoundData,
) -> Result<(Vec<UnconstrainedSlot>, usize), String> {
    let plan = posterior.plan();
    let surviving: BTreeMap<&str, (usize, usize)> = posterior
        .layout()
        .vars
        .iter()
        .map(|v| (v.name.as_str(), (v.offset, v.len)))
        .collect();

    let mut slots = Vec::new();
    let mut unc_dim = 0usize;
    for var in &plan.model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        // Discrete finite latents have no continuous unconstrained coordinates.
        if matches!(var.ty.support, Support::Finite(_)) {
            continue;
        }
        if let Some(&(off, len)) = surviving.get(var.name.as_str()) {
            slots.push(UnconstrainedSlot {
                var_name: var.name.clone(),
                surviving_q_range: Some((off, len)),
                expected_len: len,
            });
            unc_dim += len;
        } else {
            let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
            let len = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            slots.push(UnconstrainedSlot {
                var_name: var.name.clone(),
                surviving_q_range: None,
                expected_len: len,
            });
            unc_dim += len;
        }
    }
    Ok((slots, unc_dim))
}

/// Deterministic, domain-separated per-`(root_seed, chain_idx, draw_idx)` reconstruction seed.
fn draw_reconstruct_seed(root_seed: u64, chain_idx: usize, draw_idx: usize) -> u64 {
    let mut z = root_seed
        ^ (chain_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (draw_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
