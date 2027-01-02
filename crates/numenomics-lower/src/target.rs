//! Where a draw from a factor lands in its variable, and whether it may land there.

use crate::effects::{
    EffectEnv, any_reachable, is_ref_to, outcome_to_string, root_var_id, shape_len, var_shape,
};
use numenomics_model::{
    Atom, DimId, DistFamily, DistModifier, Dtype, ExprId, ExprKind, Factor, FactorKind, FaultKind,
    Model, Outcome, Support, VarDecl, expr_uses_plate_index, project_broadcast_flat_index,
};
use numenomics_ref::math::{MATRIX_SUPPORT_TOL, is_valid_chol_corr_matrix, is_valid_spd_matrix};
use numenomics_ref::tensor::{Tensor, compute_strides, unflatten};

/// Tolerance of the equality constraints, as in `numenomics-ref`.
const CONSTRAINT_TOL: f64 = MATRIX_SUPPORT_TOL;

/// Elements of a variable selected by the left side of `~`, as a strided view.
///
/// `y[i, j]` starts from every axis of `y` and each index removes one, exactly as the density
/// evaluates it, so what is left are the axes of one event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Target {
    offset: usize,
    event: Vec<Axis>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Axis {
    dim: DimId,
    len: usize,
    stride: usize,
}

impl Target {
    /// Resolves `expr` under the plate indices bound in `env`.
    ///
    /// # Errors
    /// Returns an error string if `expr` is not a variable indexed by scalars, or an index is
    /// out of bounds.
    pub(crate) fn resolve(
        model: &Model,
        expr: ExprId,
        env: &mut EffectEnv<'_>,
    ) -> Result<Self, String> {
        let node = model
            .exprs
            .get(expr)
            .ok_or_else(|| format!("invalid target expr {expr:?}"))?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                let dims = &model
                    .var(*vid)
                    .ok_or_else(|| format!("unknown target var {vid:?}"))?
                    .ty
                    .dims;
                let shape = var_shape(dims, env.dim_sizes());
                let strides = compute_strides(&shape);
                let event = dims.iter().zip(shape).zip(strides);
                Ok(Self {
                    offset: 0,
                    event: event
                        .map(|((&dim, len), stride)| Axis { dim, len, stride })
                        .collect(),
                })
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let mut target = Self::resolve(model, *source, env)?;
                let index = env
                    .eval_expr(*index)
                    .and_then(|t| t.to_scalar(node.span))
                    .and_then(|s| s.as_i64(node.span))
                    .map_err(outcome_to_string)?;
                // `axis` counts the occurrences of `dim` among the axes that are left.
                let position = (target.event.iter().enumerate())
                    .filter(|(_, a)| a.dim == *dim)
                    .nth(*axis)
                    .map(|(position, _)| position)
                    .ok_or_else(|| format!("target has no axis {axis} of dimension {dim:?}"))?;
                let Axis { len, stride, .. } = target.event.remove(position);
                let index = usize::try_from(index)
                    .ok()
                    .filter(|&i| i < len)
                    .ok_or_else(|| format!("target index {index} is outside 0..{len}"))?;
                target.offset += index * stride;
                Ok(target)
            }
            other => Err(format!(
                "unsupported distribution target expression {other:?}"
            )),
        }
    }

    /// Shape of one event.
    pub(crate) fn event_shape(&self) -> Vec<usize> {
        self.event.iter().map(|a| a.len).collect()
    }

    /// Flat index in the variable of each element of the event, in row-major order.
    pub(crate) fn indices(&self) -> Vec<usize> {
        self.event.iter().fold(vec![self.offset], |starts, axis| {
            let steps = |start| (0..axis.len).map(move |i| start + i * axis.stride);
            starts.into_iter().flat_map(steps).collect()
        })
    }

    /// Whether the event covers the last axes of its variable, where structured supports live.
    fn is_trailing(&self) -> bool {
        let mut stride = 1;
        self.event.iter().rev().all(|axis| {
            let expected = stride;
            stride *= axis.len;
            axis.stride == expected
        })
    }
}

/// Refuses a prior whose draws cannot be draws of the parameter.
///
/// Discarding draws outside the support turns the prior into the density of the model only if
/// the support has positive volume, as `positive` or `ordered` do. A simplex, a zero-sum or unit
/// vector and a correlation factor have none: every draw of `normal` misses them.
///
/// # Errors
/// Names the prior, the parameter and, if there is one, the family to use.
pub(crate) fn check_prior(var: &VarDecl, family: DistFamily) -> Result<(), String> {
    let refuse = |constraint: &str, needs: &str| {
        Err(format!(
            "cannot simulate `{}` from `{}`: {constraint} {needs}",
            var.name,
            family.as_str()
        ))
    };
    let only = |needed: DistFamily, constraint: &str| {
        if family == needed {
            Ok(())
        } else {
            refuse(constraint, &format!("needs a `{}` prior", needed.as_str()))
        }
    };
    let none = "has no prior with a sampler";
    match var.ty.support {
        Support::Simplex(_) => only(DistFamily::Dirichlet, "a `simplex`"),
        Support::CholCorr(_) => only(DistFamily::LkjCorrChol, "a `chol_corr`"),
        Support::CholCov(_, _) => refuse("a `chol_cov` factor", none),
        Support::ZeroSum(_) => refuse("a `zero_sum` vector", none),
        Support::UnitVector(_) => refuse("a `unit_vector`", none),
        Support::Spd(_) => refuse("an `spd` matrix", none),
        Support::Real
        | Support::Lower(_)
        | Support::Upper(_)
        | Support::Interval(..)
        | Support::Ordered(_)
        | Support::PositiveOrdered(_)
        | Support::Finite(_) => {
            let discrete =
                matches!(var.ty.support, Support::Finite(_)) || var.ty.dtype != Dtype::Real;
            match family {
                DistFamily::Dirichlet => refuse("its draws", "need a `simplex` parameter"),
                DistFamily::LkjCorrChol => refuse("its draws", "need a `chol_corr` parameter"),
                _ if discrete && !family.is_discrete() => {
                    refuse("a discrete parameter", "needs a discrete prior")
                }
                _ if !discrete && family.is_discrete() => {
                    refuse("a real parameter", "needs a continuous prior")
                }
                _ => Ok(()),
            }
        }
    }
}

/// [`check_prior`], and that the event is the constrained part of the parameter: a `dirichlet`
/// over the columns of a matrix of row simplices is not.
pub(crate) fn check_prior_event(
    var: &VarDecl,
    family: DistFamily,
    target: &Target,
) -> Result<(), String> {
    check_prior(var, family)?;
    let structured = matches!(var.ty.support, Support::Simplex(_) | Support::CholCorr(_));
    if structured && !target.is_trailing() {
        return Err(format!(
            "cannot simulate `{}` from `{}`: the draw is not over its constrained axes",
            var.name,
            family.as_str()
        ));
    }
    Ok(())
}

/// Whether sorting the draws of `factor` along `dim` gives a draw conditional on their order.
///
/// That holds for draws that are independent and identically distributed along `dim`, so
/// `c ~ normal(0, 1)` qualifies and `c[k] ~ normal(m[k], 1)` does not. Neither does a prior that
/// reads the variable itself, as `c[t] ~ normal(c[t - 1, 0], 1)`: the values it has read are
/// those from before the sort.
pub(crate) fn is_exchangeable(model: &Model, factor: &Factor, dim: DimId) -> bool {
    let FactorKind::Dist {
        value,
        args,
        family,
        ..
    } = &factor.kind
    else {
        return false;
    };
    let mut value = *value;
    // Every axis must be indexed by its own plate: `c[j, k]`, not `c[g[k], k]`.
    while let Some(ExprKind::Gather {
        source, dim, index, ..
    }) = model.exprs.get(value).map(|n| &n.kind)
    {
        let own = model.exprs.get(*index).is_some_and(
            |n| matches!(n.kind, ExprKind::Atom { atom: Atom::PlateIndex(d), .. } if d == *dim),
        );
        if !own {
            return false;
        }
        value = *source;
    }
    let own = root_var_id(model, value);
    family.event_rank() == 0
        && !any_reachable(model, &distribution_inputs(factor, args), |k| match k {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => *d == dim,
            _ => is_ref_to(k, |v| Some(v) == own),
        })
}

/// Expressions that determine the distribution of a draw: arguments and modifier.
pub(crate) fn distribution_inputs(factor: &Factor, args: &[ExprId]) -> Vec<ExprId> {
    let mut inputs = args.to_vec();
    inputs.extend(factor.modifier.iter().flat_map(DistModifier::exprs));
    inputs
}

enum PreparedBound {
    Hoisted(Tensor),
    Plated(ExprId),
}

impl PreparedBound {
    fn prepare(env: &mut EffectEnv<'_>, expr: ExprId) -> Result<Self, Outcome> {
        if expr_uses_plate_index(&env.model().exprs, expr) {
            Ok(Self::Plated(expr))
        } else {
            Ok(Self::Hoisted(env.eval_expr(expr)?))
        }
    }

    fn eval_at(
        &self,
        env: &mut EffectEnv<'_>,
        var: &VarDecl,
        coords: &[usize],
    ) -> Result<f64, Outcome> {
        match self {
            Self::Hoisted(tensor) => project_bound_tensor(tensor, var, coords),
            Self::Plated(expr) => {
                let outer = std::mem::take(env.plate_indices_mut());
                for (&dim, &coord) in var.ty.dims.iter().zip(coords) {
                    // Plates come before the axes of the type itself.
                    env.plate_indices_mut().entry(dim).or_insert(coord);
                }
                let res = env
                    .eval_expr(*expr)
                    .and_then(|tensor| project_bound_tensor(&tensor, var, coords));
                *env.plate_indices_mut() = outer;
                res
            }
        }
    }
}

fn project_bound_tensor(tensor: &Tensor, var: &VarDecl, coords: &[usize]) -> Result<f64, Outcome> {
    let value = if tensor.dims.is_empty() && tensor.data.len() == 1 {
        tensor.data[0].as_f64(var.span)?
    } else {
        let idx = project_broadcast_flat_index(&tensor.dims, &tensor.shape, &var.ty.dims, coords)
            .map_err(|message| Outcome::Fault {
            site: var.span,
            kind: FaultKind::DimensionMismatch,
            message,
        })?;
        tensor.data[idx].as_f64(var.span)?
    };
    if value.is_nan() {
        return Err(Outcome::Fault {
            site: var.span,
            kind: FaultKind::NaN,
            message: format!("a bound of `{}` is NaN", var.name),
        });
    }
    Ok(value)
}

enum PreparedSupportBounds {
    Unbounded,
    Lower(PreparedBound),
    Upper(PreparedBound),
    Interval(PreparedBound, PreparedBound),
}

impl PreparedSupportBounds {
    fn prepare(env: &mut EffectEnv<'_>, support: &Support) -> Result<Self, Outcome> {
        match *support {
            Support::Lower(lo) => Ok(Self::Lower(PreparedBound::prepare(env, lo)?)),
            Support::Upper(hi) => Ok(Self::Upper(PreparedBound::prepare(env, hi)?)),
            Support::Interval(lo, hi) => Ok(Self::Interval(
                PreparedBound::prepare(env, lo)?,
                PreparedBound::prepare(env, hi)?,
            )),
            _ => Ok(Self::Unbounded),
        }
    }

    fn eval_at(
        &self,
        env: &mut EffectEnv<'_>,
        var: &VarDecl,
        coords: &[usize],
    ) -> Result<(f64, f64), Outcome> {
        match self {
            Self::Unbounded => Ok((f64::NEG_INFINITY, f64::INFINITY)),
            Self::Lower(lo) => Ok((lo.eval_at(env, var, coords)?, f64::INFINITY)),
            Self::Upper(hi) => Ok((f64::NEG_INFINITY, hi.eval_at(env, var, coords)?)),
            Self::Interval(lo, hi) => {
                Ok((lo.eval_at(env, var, coords)?, hi.eval_at(env, var, coords)?))
            }
        }
    }
}

/// Bounds of elements `flats` of `var`, hoisting plate-independent bound expressions out of
/// the per-element loop so vectorized bounds resolve in `O(N)` instead of `O(N²)`.
pub(crate) fn element_bounds_many(
    env: &mut EffectEnv<'_>,
    var: &VarDecl,
    flats: impl IntoIterator<Item = usize>,
) -> Result<Vec<(f64, f64)>, Outcome> {
    let shape = var_shape(&var.ty.dims, env.dim_sizes());
    let strides = compute_strides(&shape);
    let prepared = PreparedSupportBounds::prepare(env, &var.ty.support)?;
    let mut out = Vec::new();
    for flat in flats {
        let coords = unflatten(flat, &strides, &shape);
        out.push(prepared.eval_at(env, var, &coords)?);
    }
    Ok(out)
}

/// Bounds of element `flat` of `var`: `x[m]: interval(lo[m], hi[m])` has its own for every `m`.
#[cfg(test)]
pub(crate) fn element_bounds(
    env: &mut EffectEnv<'_>,
    var: &VarDecl,
    flat: usize,
) -> Result<(f64, f64), Outcome> {
    let shape = var_shape(&var.ty.dims, env.dim_sizes());
    let coords = unflatten(flat, &compute_strides(&shape), &shape);
    let prepared = PreparedSupportBounds::prepare(env, &var.ty.support)?;
    prepared.eval_at(env, var, &coords)
}

/// Checks a whole variable against its declared support.
///
/// # Errors
/// [`Outcome::OutsideSupport`], or a fault if a bound cannot be evaluated.
pub(crate) fn check_support(
    env: &mut EffectEnv<'_>,
    var: &VarDecl,
    values: &[f64],
) -> Result<(), Outcome> {
    let expected = var_len(env, var);
    if values.len() != expected {
        return Err(Outcome::Fault {
            site: var.span,
            kind: FaultKind::DimensionMismatch,
            message: format!(
                "`{}` expected {expected} elements, got {}",
                var.name,
                values.len()
            ),
        });
    }
    let bounds = var.ty.support.bound_exprs();
    if !bounds.is_empty() {
        if values.is_empty() {
            return Ok(());
        }
        let shape = var_shape(&var.ty.dims, env.dim_sizes());
        let strides = compute_strides(&shape);
        let prepared = PreparedSupportBounds::prepare(env, &var.ty.support)?;
        for (flat, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(Outcome::OutsideSupport);
            }
            let coords = unflatten(flat, &strides, &shape);
            let limits = prepared.eval_at(env, var, &coords)?;
            if limits.0.is_nan()
                || limits.1.is_nan()
                || limits.0 >= limits.1
                || v <= limits.0
                || v >= limits.1
            {
                return Err(Outcome::OutsideSupport);
            }
        }
        return Ok(());
    }

    if let Support::CholCov(r, c) = var.ty.support {
        let m = env.dim_sizes()[&r];
        let n = env.dim_sizes()[&c];
        if m == 0 || n == 0 || n > m {
            return Err(Outcome::OutsideSupport);
        }
        if values.is_empty() {
            return Ok(());
        }
        let near = |x: f64, y: f64| x.is_finite() && (x - y).abs() <= CONSTRAINT_TOL;
        let ok = values.chunks_exact(m * n).all(|mat| {
            (0..m).all(|i| {
                (0..n).all(|j| {
                    let v = mat[i * n + j];
                    match i.cmp(&j) {
                        std::cmp::Ordering::Less => near(v, 0.0),
                        std::cmp::Ordering::Equal => v.is_finite() && v > 0.0,
                        std::cmp::Ordering::Greater => v.is_finite(),
                    }
                })
            })
        });
        return if ok {
            Ok(())
        } else {
            Err(Outcome::OutsideSupport)
        };
    }

    let (dim, axes) = match var.ty.support {
        Support::Ordered(d)
        | Support::PositiveOrdered(d)
        | Support::Simplex(d)
        | Support::ZeroSum(d)
        | Support::UnitVector(d) => (d, 1),
        Support::CholCorr(d) | Support::Spd(d) => (d, 2),
        Support::Finite(d) => (d, 0),
        _ => return Ok(()),
    };
    let k = env.dim_sizes()[&dim];
    if matches!(var.ty.support, Support::ZeroSum(_)) && k == 0 {
        return Ok(());
    }
    if matches!(var.ty.support, Support::Finite(_)) && values.is_empty() {
        return Ok(());
    }
    if k == 0 {
        return Err(Outcome::OutsideSupport);
    }
    if values.is_empty() {
        return Ok(());
    }
    let mut events = values.chunks(k.pow(axes));
    if events.all(|event| is_inside(&var.ty.support, k, event)) {
        Ok(())
    } else {
        Err(Outcome::OutsideSupport)
    }
}

/// Whether one event lies in a structured support over a dimension of size `k`.
fn is_inside(support: &Support, k: usize, x: &[f64]) -> bool {
    let near = |x: f64, y: f64| (x - y).abs() <= CONSTRAINT_TOL;
    let sum_of_squares = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    match support {
        Support::Ordered(_) => x.iter().all(|v| v.is_finite()) && x.windows(2).all(|w| w[0] < w[1]),
        Support::PositiveOrdered(_) => {
            x.iter().all(|v| v.is_finite())
                && x.first().is_some_and(|&v| v > 0.0)
                && x.windows(2).all(|w| w[0] < w[1])
        }
        Support::Simplex(_) => x.iter().all(|&v| v > 0.0) && near(x.iter().sum(), 1.0),
        Support::ZeroSum(_) => near(x.iter().sum(), 0.0),
        Support::UnitVector(_) => near(sum_of_squares(x), 1.0),
        Support::CholCorr(_) => is_valid_chol_corr_matrix(k, x),
        Support::Spd(_) => is_valid_spd_matrix(k, x),
        Support::Finite(_) => {
            #[allow(clippy::cast_precision_loss)]
            let states = k as f64;
            x.iter()
                .all(|v| (0.0..states).contains(v) && v.fract() == 0.0)
        }
        Support::CholCov(_, _)
        | Support::Real
        | Support::Lower(_)
        | Support::Upper(_)
        | Support::Interval(..) => true,
    }
}

/// Number of elements of `var`.
pub(crate) fn var_len(env: &EffectEnv<'_>, var: &VarDecl) -> usize {
    shape_len(&var_shape(&var.ty.dims, env.dim_sizes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_model::{DimKind, Size, SourceSpan, Stage, Ty, VarId, VarKind};
    use numenomics_ref::tensor::{Scalar, Tensor};
    use std::collections::BTreeMap;

    #[test]
    fn element_bounds_and_check_support_preserve_asymmetric_repeated_dim_entries() {
        let mut m = Model::new("asym_target", None, SourceSpan::SYNTHETIC);
        let k = m.add_dim(
            "K",
            Size::Dynamic("K".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let lo_var = m.add_var(
            "lo",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k, k],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let hi_var = m.add_var(
            "hi",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k, k],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let lo_expr = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(lo_var),
                dims: vec![k, k],
            },
            SourceSpan::SYNTHETIC,
        );
        let hi_expr = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(hi_var),
                dims: vec![k, k],
            },
            SourceSpan::SYNTHETIC,
        );
        let x_id = m.add_var(
            "x",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k, k],
                support: Support::Interval(lo_expr, hi_expr),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_decl = m.var(x_id).expect("x decl").clone();
        let mut dim_sizes = BTreeMap::new();
        dim_sizes.insert(k, 2);
        let mut vars: BTreeMap<VarId, Tensor> = BTreeMap::new();
        vars.insert(
            lo_var,
            Tensor {
                dims: vec![k, k],
                shape: vec![2, 2],
                data: [1.0, 2.0, 3.0, 4.0].into_iter().map(Scalar::Real).collect(),
            },
        );
        vars.insert(
            hi_var,
            Tensor {
                dims: vec![k, k],
                shape: vec![2, 2],
                data: [5.0, 8.0, 9.0, 14.0]
                    .into_iter()
                    .map(Scalar::Real)
                    .collect(),
            },
        );
        let mut env = EffectEnv::new(&m, dim_sizes, vars);

        let expected = [(1.0, 5.0), (2.0, 8.0), (3.0, 9.0), (4.0, 14.0)];
        for (flat, &exp) in expected.iter().enumerate() {
            let got = element_bounds(&mut env, &x_decl, flat).expect("element_bounds");
            assert_eq!(got, exp, "flat={flat} bound mismatch");
        }
        assert!(check_support(&mut env, &x_decl, &[2.0, 3.0, 4.0, 5.0]).is_ok());
        // x[0, 1] = 1.5 violates lo[0, 1] = 2.0 (would falsely pass if lo[0, 0] = 1.0 were used)
        assert_eq!(
            check_support(&mut env, &x_decl, &[2.0, 1.5, 4.0, 5.0]),
            Err(Outcome::OutsideSupport)
        );
    }

    #[test]
    fn check_support_and_element_bounds_many_hoist_large_vector_bounds() {
        let mut m = Model::new("hoist_target", None, SourceSpan::SYNTHETIC);
        let n_dim = m.add_dim(
            "N",
            Size::Dynamic("N".into()),
            DimKind::Set,
            SourceSpan::SYNTHETIC,
        );
        let lo_var = m.add_var(
            "lo",
            VarKind::Data,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim],
                support: Support::Real,
                stage: Stage::Data,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let lo_expr = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(lo_var),
                dims: vec![n_dim],
            },
            SourceSpan::SYNTHETIC,
        );
        let x_id = m.add_var(
            "x",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![n_dim],
                support: Support::Lower(lo_expr),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_decl = m.var(x_id).expect("x decl").clone();
        let n = 2000usize;
        let mut dim_sizes = BTreeMap::new();
        dim_sizes.insert(n_dim, n);
        #[allow(clippy::cast_precision_loss)]
        let lo_vals: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5).collect();
        let mut vars = BTreeMap::new();
        vars.insert(
            lo_var,
            Tensor {
                dims: vec![n_dim],
                shape: vec![n],
                data: lo_vals.iter().copied().map(Scalar::Real).collect(),
            },
        );
        let mut env = EffectEnv::new(&m, dim_sizes, vars);

        let ok_vals: Vec<f64> = lo_vals.iter().map(|&v| v + 1.0).collect();
        assert!(check_support(&mut env, &x_decl, &ok_vals).is_ok());
        let bounds = element_bounds_many(&mut env, &x_decl, [0, 999, 1999]).expect("many bounds");
        assert_eq!(
            bounds,
            vec![
                (0.0, f64::INFINITY),
                (499.5, f64::INFINITY),
                (999.5, f64::INFINITY)
            ]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn check_support_validates_zero_event_dims_and_shared_matrix_tolerances() {
        type SupportCtor = fn(DimId) -> Support;
        let s = SourceSpan::SYNTHETIC;
        let check_var =
            |dims_spec: &[usize], make_support: &dyn Fn(&[DimId]) -> Support, vals: &[f64]| {
                let mut m = Model::new("empty_dim_target", None, s);
                let mut dim_ids = Vec::new();
                let mut dim_sizes = BTreeMap::new();
                for (idx, &len) in dims_spec.iter().enumerate() {
                    let d = m.add_dim(
                        format!("D{idx}"),
                        Size::Dynamic(format!("D{idx}")),
                        DimKind::Set,
                        s,
                    );
                    dim_ids.push(d);
                    dim_sizes.insert(d, len);
                }
                let support = make_support(&dim_ids);
                let var_dims = match support {
                    Support::CholCorr(d) | Support::Spd(d) => {
                        let mut v = dim_ids[..dim_ids.len() - 1].to_vec();
                        v.push(d);
                        v.push(d);
                        v
                    }
                    _ => dim_ids.clone(),
                };
                let vid = m.add_var(
                    "x",
                    VarKind::Param,
                    Ty {
                        dtype: Dtype::Real,
                        dims: var_dims,
                        support,
                        stage: Stage::Param,
                    },
                    None,
                    s,
                );
                let decl = m.var(vid).expect("var").clone();
                let mut env = EffectEnv::new(&m, dim_sizes, BTreeMap::new());
                check_support(&mut env, &decl, vals)
            };

        // 1. Required non-zero event dims must be rejected even when `values` is empty.
        let reject_zero: &[(&str, SupportCtor)] = &[
            ("ordered", Support::Ordered),
            ("positive_ordered", Support::PositiveOrdered),
            ("simplex", Support::Simplex),
            ("unit_vector", Support::UnitVector),
            ("spd", Support::Spd),
            ("chol_corr", Support::CholCorr),
        ];
        for &(label, ctor) in reject_zero {
            let res = check_var(&[0], &|ds| ctor(ds[0]), &[]);
            assert_eq!(
                res,
                Err(Outcome::OutsideSupport),
                "target::check_support must reject {label}(0), got {res:?}"
            );
            // Empty leading plate `G = 0, K = 3` MUST be accepted.
            let plated_ok = check_var(&[0, 3], &|ds| ctor(ds[1]), &[]);
            assert_eq!(
                plated_ok,
                Ok(()),
                "target::check_support must accept plated {label} with G=0, K=3"
            );
        }

        // `CholCov(0, 0)` and invalid `CholCov(2, 3)` (even under `G = 0`) must be rejected;
        // plated `CholCov(3, 2)` under `G = 0` must be accepted.
        assert_eq!(
            check_var(&[0, 0], &|ds| Support::CholCov(ds[0], ds[1]), &[]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_var(&[0, 2, 3], &|ds| Support::CholCov(ds[1], ds[2]), &[]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_var(&[0, 3, 2], &|ds| Support::CholCov(ds[1], ds[2]), &[]),
            Ok(())
        );

        // `ZeroSum(0)` and plated `ZeroSum` with `G = 0, K = 3` must both be accepted.
        assert_eq!(check_var(&[0], &|ds| Support::ZeroSum(ds[0]), &[]), Ok(()));
        assert_eq!(
            check_var(&[0, 3], &|ds| Support::ZeroSum(ds[1]), &[]),
            Ok(())
        );

        // 2. Shared `CholCorr` & `Spd` boundary tolerances match `eval.rs` and `bijectors.rs`.
        let s_ok = 1.000_000_75_f64;
        assert_eq!(
            check_var(
                &[2],
                &|ds| Support::CholCorr(ds[0]),
                &[1.0, 0.0, 0.6 * s_ok, 0.8 * s_ok]
            ),
            Ok(())
        );
        let s_bad = 1.000_002_f64;
        assert_eq!(
            check_var(
                &[2],
                &|ds| Support::CholCorr(ds[0]),
                &[1.0, 0.0, 0.6 * s_bad, 0.8 * s_bad]
            ),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_var(
                &[2],
                &|ds| Support::Spd(ds[0]),
                &[1.0, 0.999_999_5, 1.000_000_4, 1.0]
            ),
            Ok(())
        );
        assert_eq!(
            check_var(&[2], &|ds| Support::Spd(ds[0]), &[2e8, 1e8 + 5.0, 1e8, 2e8]),
            Ok(())
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn check_support_rejects_nan_and_inf_in_bounded_ordered_and_positive_ordered() {
        use numenomics_model::{Atom, ExprKind, Literal};

        // 1. Bounded supports (`Interval`, `Lower`, `Upper`) must reject NaN and ±Inf.
        let mut m_bounds = Model::new("nan_inf_bounds", None, SourceSpan::SYNTHETIC);
        let zero = m_bounds.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m_bounds.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
            SourceSpan::SYNTHETIC,
        );
        let v_interval = VarDecl {
            id: VarId(0),
            name: "p".into(),
            kind: VarKind::Param,
            ty: Ty {
                stage: Stage::Param,
                dtype: numenomics_model::Dtype::Real,
                dims: vec![],
                support: Support::Interval(zero, one),
            },
            init: None,
            internal: false,
            span: SourceSpan::SYNTHETIC,
        };
        let v_lower = VarDecl {
            id: VarId(1),
            name: "pos".into(),
            kind: VarKind::Param,
            ty: Ty {
                stage: Stage::Param,
                dtype: numenomics_model::Dtype::Real,
                dims: vec![],
                support: Support::Lower(zero),
            },
            init: None,
            internal: false,
            span: SourceSpan::SYNTHETIC,
        };
        let v_upper = VarDecl {
            id: VarId(2),
            name: "neg".into(),
            kind: VarKind::Param,
            ty: Ty {
                stage: Stage::Param,
                dtype: numenomics_model::Dtype::Real,
                dims: vec![],
                support: Support::Upper(one),
            },
            init: None,
            internal: false,
            span: SourceSpan::SYNTHETIC,
        };
        m_bounds.vars = vec![v_interval.clone(), v_lower.clone(), v_upper.clone()];
        let mut env = EffectEnv::new(&m_bounds, BTreeMap::new(), BTreeMap::new());
        assert_eq!(
            check_support(&mut env, &v_interval, &[f64::NAN]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_support(&mut env, &v_interval, &[f64::INFINITY]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_support(&mut env, &v_lower, &[f64::INFINITY]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_support(&mut env, &v_lower, &[f64::NAN]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_support(&mut env, &v_upper, &[f64::NEG_INFINITY]),
            Err(Outcome::OutsideSupport)
        );

        // 2. Ordered & PositiveOrdered must reject NaN and ±Inf (even for K=1 or [-inf, +inf]).
        let check_k = |k: usize, mk: fn(numenomics_model::DimId) -> Support, vals: &[f64]| {
            let mut m = Model::new("ord_nan_inf", None, SourceSpan::SYNTHETIC);
            let d = m.add_dim(
                "K",
                Size::Dynamic("K".into()),
                DimKind::Set,
                SourceSpan::SYNTHETIC,
            );
            let v = VarDecl {
                id: VarId(0),
                name: "x".into(),
                kind: VarKind::Param,
                ty: Ty {
                    stage: Stage::Param,
                    dtype: numenomics_model::Dtype::Real,
                    dims: vec![d],
                    support: mk(d),
                },
                init: None,
                internal: false,
                span: SourceSpan::SYNTHETIC,
            };
            m.vars.push(v.clone());
            let mut dims = BTreeMap::new();
            dims.insert(d, k);
            let mut e = EffectEnv::new(&m, dims, BTreeMap::new());
            check_support(&mut e, &v, vals)
        };
        assert_eq!(
            check_k(1, Support::Ordered, &[f64::NAN]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_k(2, Support::Ordered, &[f64::NEG_INFINITY, f64::INFINITY]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_k(1, Support::PositiveOrdered, &[f64::INFINITY]),
            Err(Outcome::OutsideSupport)
        );
        assert_eq!(
            check_k(2, Support::PositiveOrdered, &[1.0, f64::INFINITY]),
            Err(Outcome::OutsideSupport)
        );
    }
}
