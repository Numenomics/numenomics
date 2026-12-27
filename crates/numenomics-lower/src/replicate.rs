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

use crate::effects::{any_reachable, is_ref_to, root_var_id};
use numenomics_model::{
    Atom, CheckedModel, Dim, DimId, DimKind, DistModifier, Dtype, ExprId, ExprKind, FactorKind,
    FactorRole, MapOp, Model, Size, Stage, Support, Ty, VarDecl, VarId, VarKind, check_model,
};
use numenomics_passes::BoundData;
use std::collections::{BTreeMap, BTreeSet};

const SUFFIX: &str = "__rep";

/// A model whose observed factors cover the observed and one replicated data set.
#[derive(Debug, Clone)]
pub(crate) struct ReplicatedModel {
    pub(crate) model: Model,
    dims: Vec<ReplicatedDim>,
    /// Data variables of the original model that have a copy over a replicated dimension.
    data: Vec<ReplicatedData>,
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

impl ReplicatedModel {
    /// # Errors
    /// Returns an error if an observed factor has no exchangeable plate, if the outcome is also
    /// read outside its own likelihood, or if the likelihood couples elements of the plate.
    pub(crate) fn build(model: &Model) -> Result<Self, String> {
        let targets = observed_targets(model)?;
        let checked = check_model(model).map_err(|errors| {
            errors
                .first()
                .map_or_else(|| "model check failed".to_owned(), ToString::to_string)
        })?;
        let mut out = Self {
            model: model.clone(),
            dims: Vec::new(),
            data: Vec::new(),
        };
        let mut copies: BTreeMap<DimId, PlateCopy<'_>> = BTreeMap::new();
        for (idx, factor) in model.factors.iter().enumerate() {
            let FactorKind::Dist {
                family,
                value,
                args,
                role: FactorRole::Observed,
            } = &factor.kind
            else {
                continue;
            };
            let dim = replicated_plate(model, &factor.plates)?;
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
        Ok(out)
    }

    /// Data for [`Self::model`]: `observed` followed by `y_rep` for outcomes, and `observed`
    /// twice for covariates.
    ///
    /// # Errors
    /// Returns an error if a data variable is missing or does not match its declared shape.
    pub(crate) fn bind(
        &self,
        observed: &BoundData,
        y_rep: &BTreeMap<String, Vec<f64>>,
    ) -> Result<BoundData, String> {
        let mut out = observed.clone();
        for dim in &self.dims {
            let len = dim_len(&dim.source, observed)?;
            let source: Vec<usize> = (0..2 * len).map(|i| i % len).collect();
            out = out
                .with_dim(dim.name.clone(), 2 * len)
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
        Ok(out)
    }
}

/// Outcome variables. Each must occur only as the value of an observed factor.
fn observed_targets(model: &Model) -> Result<BTreeSet<VarId>, String> {
    let mut targets = BTreeSet::new();
    let mut other_roots = Vec::new();
    for factor in &model.factors {
        match &factor.kind {
            FactorKind::Dist {
                value, args, role, ..
            } => {
                if *role == FactorRole::Observed {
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
                } else {
                    other_roots.push(*value);
                }
                other_roots.extend(args);
            }
            FactorKind::Potential { expr, .. } => other_roots.push(*expr),
            FactorKind::LogQuad {
                linear, constant, ..
            } => other_roots.extend([*linear, *constant]),
            FactorKind::Table { logits, .. } => other_roots.push(*logits),
        }
        other_roots.extend(factor.modifier.iter().flat_map(DistModifier::exprs));
    }
    if targets.is_empty() {
        return Err(format!(
            "model `{}` has no observed likelihood factors for Posterior SBC",
            model.name
        ));
    }
    for &target in &targets {
        if any_reachable(model, &other_roots, |k| is_ref_to(k, |v| v == target)) {
            let name = model.var(target).map_or("?", |v| v.name.as_str());
            return Err(format!(
                "Posterior SBC cannot replicate `{name}`: the model also reads it outside its own `observe`"
            ));
        }
    }
    Ok(targets)
}

/// The plate to replicate: exchangeable, and preferably without parameters of its own.
fn replicated_plate<'m>(model: &'m Model, plates: &[DimId]) -> Result<&'m Dim, String> {
    let is_seq = |id: DimId| {
        model
            .dim(id)
            .is_some_and(|d| matches!(d.kind, DimKind::Seq))
    };
    let dims: Vec<&Dim> = plates.iter().filter_map(|&d| model.dim(d)).collect();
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
        return Ok(dim);
    }
    Err(dims.first().map_or_else(
        || {
            "Posterior SBC currently supports exchangeable Set-dim observation plates; \
             model has scalar observed data with no observation plate"
                .to_owned()
        },
        |dim| {
            format!(
                "Posterior SBC currently supports exchangeable Set-dim observation plates, \
                 not Seq dimension `{}`",
                dim.name
            )
        },
    ))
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
        let mut bounds = |b: &numenomics_model::Bounds| -> Result<_, String> {
            Ok(numenomics_model::Bounds {
                lo: b.lo.map(|e| self.expr(out, e)).transpose()?,
                hi: b.hi.map(|e| self.expr(out, e)).transpose()?,
            })
        };
        Ok(match modifier {
            DistModifier::Trunc(b) => DistModifier::Trunc(bounds(b)?),
            DistModifier::Cens(b) => DistModifier::Cens(bounds(b)?),
            DistModifier::Mi { is_missing } => DistModifier::Mi {
                is_missing: self.expr(out, *is_missing)?,
            },
            DistModifier::Weight(w) => DistModifier::Weight(self.expr(out, *w)?),
        })
    }

    /// `expr` with every dependence on element `j ∈ D` moved to element `i ∈ D__rep`.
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
            ExprKind::Call { kernel, args } => ExprKind::Call {
                kernel: kernel.clone(),
                args: self.all(out, args)?,
            },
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
}
