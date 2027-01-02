//! Recover a serial normal GLM from the additive sliced likelihood emitted by brms.
//! Check the callback body, not its name. The slice values are unused, and the
//! only chunk-dependent quantities are its length and the global row position.
use crate::StanImportError;
use crate::ast::{
    LoopHelper, StanBaseType as Ty, StanBinOp as Op, StanDecl, StanExpr as E, StanFnParam,
    StanIndex as I, StanNum, StanProgram, StanStmt as S,
};
use crate::refusal::Refusal;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn normalize(program: &mut StanProgram) -> Result<(), StanImportError> {
    if !program.functions.contains("reduce_sum") && !program.loop_helpers.is_empty() {
        let (mut seen, mut names) = crate::emit::declared_names(program)?;
        // Collect shadowing before moving the model out for expansion.
        let mut shadowed = BTreeSet::new();
        for block in [
            &program.transformed_data,
            &program.transformed_parameters,
            &program.model,
        ] {
            crate::emit::for_each_decl(block, &mut |d| {
                if !seen.insert(d.name.clone()) {
                    shadowed.insert(d.name.clone());
                }
            });
        }
        let mut model = std::mem::take(&mut program.model);
        expand(&mut model, program, &mut names, &shadowed)?;
        program.model = model;
    }
    Ok(())
}

fn expand(
    stmts: &mut Vec<S>,
    program: &StanProgram,
    names: &mut BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> Result<(), StanImportError> {
    for mut stmt in std::mem::take(stmts) {
        match &mut stmt {
            S::TargetPlusEq {
                expr: E::Call { name, args },
                line,
            } if name == "reduce_sum" => {
                let serial = serial_glm(program, args, *line, names, shadowed).ok_or_else(|| {
                    Refusal::new(
                        "reduce_sum callback",
                        "expected an additive normal_id_glm over contiguous rows with an identity sequence. Generate serial Stan for other callbacks",
                    ).at(*line)
                })?;
                stmts.extend(serial);
                continue;
            }
            S::If {
                then_body,
                else_body,
                ..
            } => {
                expand(then_body, program, names, shadowed)?;
                expand(else_body, program, names, shadowed)?;
            }
            _ => {}
        }
        stmts.push(stmt);
    }
    Ok(())
}

fn ident(x: &E) -> Option<&str> {
    if let E::Ident(s) = x { Some(s) } else { None }
}
fn one(x: &E) -> bool {
    matches!(x, E::Num(StanNum::Int(1)))
}
fn zero(x: &E) -> bool {
    matches!(x, E::Num(n) if n.is_zero())
}
fn binary(x: &E, op: Op) -> Option<(&E, &E)> {
    if let E::Binary {
        op: actual,
        lhs,
        rhs,
    } = x
        && *actual == op
    {
        Some((lhs, rhs))
    } else {
        None
    }
}
fn length(x: &E, lo: &str, hi: &str) -> Option<()> {
    let (diff, unit) = binary(x, Op::Add)?;
    let (end, start) = binary(diff, Op::Sub)?;
    (ident(end)? == hi && ident(start)? == lo && one(unit)).then_some(())
}
fn position(x: &E, index: &str, start: &str) -> Option<()> {
    let (offset, unit) = binary(x, Op::Sub)?;
    let (i, lo) = binary(offset, Op::Add)?;
    (ident(i)? == index && ident(lo)? == start && one(unit)).then_some(())
}
fn argument(base: Ty, array_rank: usize) -> StanFnParam {
    StanFnParam { base, array_rank }
}
fn helper<'a>(p: &'a StanProgram, name: &str) -> Option<&'a LoopHelper> {
    if p.overloaded_functions.contains(name) {
        return None;
    }
    p.loop_helpers.get(name)
}

// Only erase the sequence construction after proving that it is total for
// these bounds. A user function with the same spelling could reject or log.
fn extent<'a>(program: &'a StanProgram, seq: &str, shadowed: &BTreeSet<String>) -> Option<&'a E> {
    if shadowed.contains(seq) {
        return None;
    }
    let decl = program.transformed_data.iter().find_map(|s| match s {
        S::Decl(decl) if decl.name == seq => Some(decl),
        _ => None,
    })?;
    let [rows] = decl.ty.array_dims.as_slice() else {
        return None;
    };
    let extent_name = ident(rows)?;
    let E::Call { name, args } = decl.init.as_ref()? else {
        return None;
    };
    let [first, last] = args.as_slice() else {
        return None;
    };
    let sequence = helper(program, name)?;
    let [(lo, lo_ty), (hi, hi_ty)] = sequence.params.as_slice() else {
        return None;
    };
    let [
        S::Decl(buf),
        S::For {
            var,
            start,
            end,
            body,
            ..
        },
    ] = sequence.body.as_slice()
    else {
        return None;
    };
    let [size] = buf.ty.array_dims.as_slice() else {
        return None;
    };
    let E::Call {
        name: count,
        args: count_args,
    } = end
    else {
        return None;
    };
    let [
        S::Assign {
            target,
            indices,
            value,
            ..
        },
    ] = body.as_slice()
    else {
        return None;
    };
    let [I::At(at)] = indices.as_slice() else {
        return None;
    };
    length(size, lo, hi)?;
    position(value, var, lo)?;
    (decl.ty.base == Ty::Int
        && !decl.ty.is_constrained()
        && program.data.iter().any(|decl| {
            decl.name == extent_name
                && decl.ty.base == Ty::Int
                && decl.ty.is_scalar()
                && decl.ty.constraint.lower.as_ref().is_some_and(one)
        })
        && one(first)
        && ident(last)? == extent_name
        && sequence.ret_ty == argument(Ty::Int, 1)
        && *lo_ty == argument(Ty::Int, 0)
        && lo_ty == hi_ty
        && buf.ty.base == Ty::Int
        && !buf.ty.is_constrained()
        && buf.init.is_none()
        && one(start)
        && count == "num_elements"
        && !program.functions.contains(count)
        && matches!(count_args.as_slice(), [E::Ident(s)] if *s == buf.name)
        && target == &buf.name
        && ident(at)? == var
        && ident(&sequence.result)? == buf.name)
        .then_some(rows)
}

fn scalar(d: &StanDecl, ty: Ty) -> bool {
    d.ty.base == ty && d.ty.is_scalar() && !d.ty.is_constrained()
}
fn fresh(names: &mut BTreeSet<String>, stem: &str) -> String {
    let mut name = stem.to_owned();
    while !names.insert(name.clone()) {
        name.push('_');
    }
    name
}

struct Row<'a> {
    actual: BTreeMap<&'a str, &'a E>,
    global: &'a str,
    index: &'a str,
}
impl Row<'_> {
    fn arg(&self, e: &E) -> Option<E> {
        Some((*self.actual.get(ident(e)?)?).clone())
    }
    // An indexed operand can only depend on this observation, including
    // indirect group lookups such as r[J[absolute]]. Never rewrite a bare
    // absolute index as a model covariate.
    fn gather(&self, e: &E) -> Option<E> {
        let E::Index { base, indices } = e else {
            return None;
        };
        let [I::At(i)] = indices.as_slice() else {
            return None;
        };
        let at = if ident(i) == Some(self.global) {
            E::Ident(self.index.to_owned())
        } else {
            self.gather(i)?
        };
        Some(E::Index {
            base: Box::new(self.arg(base)?),
            indices: vec![I::At(at)],
        })
    }
    fn predictor(&self, e: &E) -> Option<E> {
        match e {
            E::Binary {
                op: op @ (Op::Add | Op::Mul),
                lhs,
                rhs,
            } => Some(E::Binary {
                op: *op,
                lhs: Box::new(self.predictor(lhs)?),
                rhs: Box::new(self.predictor(rhs)?),
            }),
            _ => self.gather(e),
        }
    }
    fn slice(&self, e: &E, lo: &str, hi: &str) -> Option<E> {
        let E::Index { base, indices } = e else {
            return None;
        };
        let [
            I::Range {
                start: Some(start),
                end: Some(end),
            },
        ] = indices.as_slice()
        else {
            return None;
        };
        if ident(start)? != lo || ident(end)? != hi {
            return None;
        }
        self.arg(base)
    }
}

fn grain_check(p: &StanProgram, grain: &E, line: usize) -> Option<S> {
    let name = ident(grain)?;
    p.data
        .iter()
        .find(|d| d.name == name && d.ty.base == Ty::Int && d.ty.is_scalar())?;
    Some(S::CheckGrainsize {
        expr: grain.clone(),
        line,
    })
}

#[allow(clippy::too_many_lines)]
fn serial_glm(
    program: &StanProgram,
    args: &[E],
    line: usize,
    names: &mut BTreeSet<String>,
    shadowed: &BTreeSet<String>,
) -> Option<Vec<S>> {
    let [fun, seq, grain, shared @ ..] = args else {
        return None;
    };
    let callback = helper(program, ident(fun)?)?;
    let rows = extent(program, ident(seq)?, shadowed)?;
    let [(_, slice_ty), (lo, start_ty), (hi, end_ty), params @ ..] = callback.params.as_slice()
    else {
        return None;
    };
    if callback.ret_ty != argument(Ty::Real, 0)
        || *slice_ty != argument(Ty::Int, 1)
        || *start_ty != argument(Ty::Int, 0)
        || start_ty != end_ty
        || params.len() != shared.len()
        || shared.iter().any(|e| ident(e).is_none())
    {
        return None;
    }
    let [
        S::Decl(acc),
        S::Decl(len),
        S::Decl(mu),
        S::VarPlusEq {
            name: base,
            expr: intercept,
            ..
        },
        S::For {
            var,
            start,
            end,
            body,
            ..
        },
        S::VarPlusEq {
            name: sum,
            expr:
                E::DistCall {
                    name,
                    value,
                    args: glm,
                },
            ..
        },
    ] = callback.body.as_slice()
    else {
        return None;
    };
    let [
        S::Decl(abs),
        S::IndexPlusEq {
            target,
            indices,
            value: term,
            ..
        },
    ] = body.as_slice()
    else {
        return None;
    };
    let [I::At(at)] = indices.as_slice() else {
        return None;
    };
    let [design, offset, beta, sigma] = glm.as_slice() else {
        return None;
    };
    let E::Call {
        name: rep,
        args: init,
    } = mu.init.as_ref()?
    else {
        return None;
    };
    let [fill, size] = init.as_slice() else {
        return None;
    };
    length(len.init.as_ref()?, lo, hi)?;
    position(abs.init.as_ref()?, var, lo)?;
    if !scalar(acc, Ty::Real)
        || !zero(acc.init.as_ref()?)
        || !scalar(len, Ty::Int)
        || !scalar(abs, Ty::Int)
        || !one(start)
        || ident(end)? != len.name
        || ident(at)? != var
        || target != &mu.name
        || base != &mu.name
        || mu.ty.base != Ty::Vector
        || !mu.ty.array_dims.is_empty()
        || mu.ty.is_constrained()
        || !matches!(mu.ty.type_dims.as_slice(), [E::Ident(s)] if *s == len.name)
        || rep != "rep_vector"
        || program.functions.contains(rep)
        || !zero(fill)
        || ident(size)? != len.name
        || name != "normal_id_glm_lpdf"
        || program.functions.contains(name)
        || ident(offset)? != mu.name
        || sum != &acc.name
        || ident(&callback.result)? != acc.name
    {
        return None;
    }
    // A shared vector predictor offset or residual scale could be valid for
    // the full data but have the wrong size on an individual slice.
    let formal = |e: &E| {
        let name = ident(e)?;
        params
            .iter()
            .find(|(s, _)| s == name)
            .map(|(_, ty)| (ty.base, ty.array_rank))
    };
    let sliced = |e: &E| {
        let E::Index { base, .. } = e else {
            return None;
        };
        formal(base)
    };
    if formal(intercept)? != (Ty::Real, 0)
        || formal(sigma)? != (Ty::Real, 0)
        || sliced(design)? != (Ty::Matrix, 0)
        || !matches!(
            sliced(value)?,
            (Ty::Vector | Ty::RowVector, 0) | (Ty::Real, 1)
        )
        || !matches!(formal(beta)?, (Ty::Vector | Ty::Real, 0))
    {
        return None;
    }
    let mut unique = BTreeSet::new();
    if !callback
        .params
        .iter()
        .map(|(s, _)| s)
        .chain([&acc.name, &len.name, &mu.name, var, &abs.name])
        .all(|s| unique.insert(s))
    {
        return None;
    }
    let index = fresh(names, "brms_row");
    let row = Row {
        actual: params
            .iter()
            .zip(shared)
            .map(|((s, _), e)| (s.as_str(), e))
            .collect(),
        global: &abs.name,
        index: &index,
    };
    let mut predictor = mu.clone();
    predictor.name = fresh(names, "brms_offset");
    predictor.ty.type_dims = vec![rows.clone()];
    predictor.init = Some(E::Call {
        name: rep.clone(),
        args: vec![fill.clone(), rows.clone()],
    });
    let target = predictor.name.clone();
    Some(vec![
        grain_check(program, grain, line)?,
        S::Decl(predictor),
        S::VarPlusEq {
            name: target.clone(),
            expr: row.arg(intercept)?,
            line,
        },
        S::For {
            var: index.clone(),
            start: start.clone(),
            end: rows.clone(),
            body: vec![S::IndexPlusEq {
                target: target.clone(),
                indices: vec![I::At(E::Ident(index.clone()))],
                value: row.predictor(term)?,
                line,
            }],
            line,
        },
        S::TargetPlusEq {
            expr: E::DistCall {
                name: name.clone(),
                value: Box::new(row.slice(value, lo, hi)?),
                args: vec![
                    row.slice(design, lo, hi)?,
                    E::Ident(target),
                    row.arg(beta)?,
                    row.arg(sigma)?,
                ],
            },
            line,
        },
    ])
}
