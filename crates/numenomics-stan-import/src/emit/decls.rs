use super::syntax::is_one;
use super::{Density, Emitter, Leaf, LeafKind, Modifier, Param, Res, Support, check_name, plates};
use crate::ast::{StanBaseType, StanConstraint, StanDecl, StanExpr};
use crate::expr::{Expr, Node, Scalar, Shape, Ty, VarKind};
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::translate::Name;
use numenomics_model::DistFamily;

impl Emitter {
    // ---- Declarations -----------------------------------------------------

    pub(super) fn data(&mut self, decls: &[StanDecl]) -> Vec<(String, StanDecl, Ty)> {
        let mut out = Vec::new();
        for decl in decls {
            let name = &decl.name;
            let result = check_name(name)
                .map_err(|r| r.at(decl.line))
                .and_then(|()| self.scope.declared_type(decl));
            let ty = match result {
                Ok(ty) => ty,
                Err(err) => {
                    self.omitted.push((name.clone(), err.clone()));
                    self.scope.names.insert(name.clone(), Name::Refused(err));
                    continue;
                }
            };
            self.facts.dims.extend(ty.dims());
            let bounds = &decl.ty.constraint;
            let value = if self.scope.dims.is_data_dim(name) {
                Expr::dim_size(name.clone())
            } else {
                let node = Node::Var {
                    name: name.clone(),
                    kind: if ty.scalar == Scalar::Int {
                        VarKind::IntData
                    } else {
                        VarKind::Data
                    },
                    range: self.declared_range(decl),
                };
                out.push((name.clone(), decl.clone(), ty.clone()));
                Expr::new(node, ty)
            };
            self.scope.names.insert(name.clone(), Name::Value(value));
            if decl.ty.base == StanBaseType::Int
                && bounds.lower.as_ref().is_some_and(is_one)
                && let Some(StanExpr::Ident(upper)) = &bounds.upper
                && self.scope.dims.is_data_dim(upper)
            {
                let canon = self.scope.dims.canonical_dim(upper);
                self.category_dims.insert(name.clone(), canon);
            }
        }
        out
    }

    /// What the declared constraint says about the elements. Bounds that cannot
    /// be read are ignored, which only makes the range wider.
    pub(super) fn declared_range(&mut self, decl: &StanDecl) -> Range {
        let mut bound = |bound: &Option<StanExpr>| {
            let expr = bound.as_ref()?;
            self.scope.expr(expr, decl.line).ok().map(|e| e.range())
        };
        let lo = bound(&decl.ty.constraint.lower).map_or(f64::NEG_INFINITY, |r| r.lo);
        let hi = bound(&decl.ty.constraint.upper).map_or(f64::INFINITY, |r| r.hi);
        // Data can lie on a bound.
        match decl.ty.base {
            StanBaseType::Simplex => Range::closed(0.0, 1.0),
            StanBaseType::CorrMatrix | StanBaseType::UnitVector => Range::closed(-1.0, 1.0),
            StanBaseType::PositiveOrdered => Range::NONNEGATIVE,
            _ => Range::closed(lo, hi),
        }
    }

    pub(super) fn parameter(&mut self, decl: &StanDecl) -> Res<()> {
        let at = |r: Refusal| r.at(decl.line);
        check_name(&decl.name).map_err(at)?;
        let ty = self.scope.declared_type(decl)?;
        let support = self.support(decl, &ty)?;
        let StanConstraint {
            offset, multiplier, ..
        } = &decl.ty.constraint;
        if offset.is_some() || multiplier.is_some() {
            self.warnings.push(format!(
                "Line {}: `offset`/`multiplier` on `{}` only rescales Stan's sampler; it does not change the density and is not emitted.",
                decl.line, decl.name
            ));
        }
        for affine in [offset, multiplier].into_iter().flatten() {
            if !self
                .scope
                .expr(affine, decl.line)?
                .is_defined(Need::EveryDraw)
            {
                return refuse(
                    format!(
                        "offset or multiplier of {} that may be undefined",
                        decl.name
                    ),
                    "Stan rejects the draw then; bound the parameters in it",
                )
                .map_err(at);
            }
        }
        if let Some(multiplier) = multiplier
            && !self
                .scope
                .expr(multiplier, decl.line)?
                .is_valid_scale(Need::EveryDraw)
        {
            return refuse(
                format!("multiplier of {} that may be negative", decl.name),
                "Stan rejects a multiplier that is not positive; declare it with `<lower=0>`",
            )
            .map_err(at);
        }
        let node = Node::Var {
            name: decl.name.clone(),
            kind: VarKind::Param,
            range: support.range(),
        };
        self.scope
            .names
            .insert(decl.name.clone(), Name::Value(Expr::new(node, ty.clone())));
        self.params.push(Param {
            name: decl.name.clone(),
            ty,
            support,
            line: decl.line,
        });
        Ok(())
    }

    fn support(&mut self, decl: &StanDecl, ty: &Ty) -> Res<Support> {
        let intrinsic = match &ty.shape {
            Shape::Vector(d) => Some((d.clone(), None)),
            Shape::Matrix(r, c) => Some((r.clone(), Some(c.clone()))),
            _ => None,
        };
        match (decl.ty.base, intrinsic) {
            (StanBaseType::Simplex, Some((d, None))) => return Ok(Support::Simplex(d)),
            (StanBaseType::Ordered, Some((d, None))) => return Ok(Support::Ordered(d)),
            (StanBaseType::PositiveOrdered, Some((d, None))) => {
                return Ok(Support::PositiveOrdered(d));
            }
            (StanBaseType::SumToZeroVector, Some((d, None))) => return Ok(Support::ZeroSum(d)),
            (StanBaseType::UnitVector, Some((d, None))) => return Ok(Support::UnitVector(d)),
            (StanBaseType::CholeskyFactorCorr, Some((d, Some(_)))) => {
                return Ok(Support::CholeskyCorr(d));
            }
            (StanBaseType::CholeskyFactorCov, Some((r, Some(c)))) => {
                return Ok(Support::CholeskyCov(r, c));
            }
            (StanBaseType::CovMatrix, Some((d, Some(_)))) => return Ok(Support::Spd(d)),
            (StanBaseType::CorrMatrix, _) => {
                return refuse(
                    "corr_matrix parameter",
                    "`.num` has no `corr_matrix` parameter bijector; use `cholesky_factor_corr`",
                )
                .map_err(|r| r.at(decl.line));
            }
            _ => {}
        }
        let target_dims = ty.dims();
        let mut bound = |bound: &Option<StanExpr>| -> Res<Option<Expr>> {
            let Some(expr) = bound else {
                return Ok(None);
            };
            let value = self.scope.expr(expr, decl.line)?;
            if !value.ty.is_scalar() && value.ty.dims() != target_dims {
                return refuse(
                    format!("mismatched element-wise bounds on {}", decl.name),
                    "element-wise bounds must be scalar or match the parameter's dimensions",
                )
                .map_err(|r| r.at(decl.line));
            }
            self.facts
                .check(&value, &self.scope.dims)
                .map_err(|r| r.at(decl.line))?;
            Ok(Some(value))
        };
        let lower = bound(&decl.ty.constraint.lower)?;
        let upper = bound(&decl.ty.constraint.upper)?;
        Ok(match (lower, upper) {
            (None, None) => Support::Real,
            (Some(lo), None) if lo.is_literal(0.0) => Support::Positive,
            (Some(lo), None) => Support::Lower(lo),
            (None, Some(hi)) => Support::Upper(hi),
            (Some(lo), Some(hi)) if lo.is_literal(0.0) && hi.is_literal(1.0) => Support::Unit,
            (Some(lo), Some(hi)) => Support::Interval(lo, hi),
        })
    }

    /// Stan's implicit prior is uniform on the constrained space (`flat()` for
    /// unbounded, half-bounded, ordered, Cholesky, or parameter-dependent bounds).
    pub(super) fn implicit_priors(&mut self, position: usize) -> Res<()> {
        let mut leaves = Vec::new();
        for param in std::mem::take(&mut self.params) {
            if self.declared.contains(&param.name) {
                continue;
            }
            let explicit_uniform = match &param.support {
                Support::Unit => Some((DistFamily::Uniform, vec![Expr::int(0), Expr::int(1)])),
                Support::Interval(lo, hi) if !lo.depends_on_param() && !hi.depends_on_param() => {
                    Some((DistFamily::Uniform, vec![lo.clone(), hi.clone()]))
                }
                Support::Simplex(d) => Some((
                    DistFamily::Dirichlet,
                    vec![Expr::fill(Expr::int(1), Ty::vector(d.clone()))],
                )),
                _ => None,
            };
            if let Some((family, args)) = explicit_uniform {
                self.warnings.push(format!(
                    "Line {}: `{}` has no prior statement; Stan's implicit uniform prior is emitted as `{}`.",
                    param.line,
                    param.name,
                    family.as_str()
                ));
                let node = Node::Var {
                    name: param.name.clone(),
                    kind: VarKind::Param,
                    range: param.support.range(),
                };
                let target = Expr::new(node, param.ty.clone());
                let density = Density {
                    family,
                    args,
                    mi: None,
                    modifier: Modifier::None,
                };
                leaves.push(self.latent(&param, target, density, false, param.line)?);
            } else {
                leaves.push(self.latent_flat(&param)?);
            }
        }
        self.leaves.splice(position..position, leaves);
        Ok(())
    }

    fn latent_flat(&mut self, param: &Param) -> Res<Leaf> {
        let at = |r: Refusal| r.at(param.line);
        let name = &param.name;
        self.declared.insert(name.clone());
        self.warnings.push(format!(
            "Line {}: `{name}` has no prior statement; Stan's implicit improper flat prior is emitted as `flat()`.",
            param.line
        ));
        let node = Node::Var {
            name: name.clone(),
            kind: VarKind::Param,
            range: param.support.range(),
        };
        let target = Expr::new(node, param.ty.clone());
        let array_of_intrinsic = param.support.intrinsic_rank() > 0 && !param.ty.array.is_empty();
        let (target, frames) = if array_of_intrinsic {
            let frames = self.batch_frames(&param.ty.array, param.line)?;
            (target.at_plates(&plates(&frames)).map_err(at)?, frames)
        } else {
            (target, Vec::new())
        };
        self.facts.check(&target, &self.scope.dims).map_err(at)?;
        self.facts.dims.extend(param.ty.dims());
        let kind = LeafKind::Latent {
            name: name.clone(),
            target,
            support: Box::new(param.support.clone()),
            density: None,
        };
        Ok(self.leaf(frames, kind, param.line))
    }
}
