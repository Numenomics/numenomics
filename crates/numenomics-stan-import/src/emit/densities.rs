use super::syntax::{literal_int_index, strip_parens};
use super::{
    CDF_FAMILIES, Density, Emitter, Factor, Frame, HalfFoldCredit, Leaf, LeafKind, Modifier, Param,
    Res, Role, StandaloneZeroSymNorm, Support, TargetMod, check_counted, plates, repeated,
};
use crate::ast::{
    StanBaseType, StanBinOp, StanExpr, StanFnParam, StanIndex, StanProgram, StanStmt, StanUnOp,
};
use crate::brms_helpers::{CountKernelKind, ZeroInflatedHurdleSpec, ZeroModelKind, ZeroProbLink};
use crate::dims::DimTable;
use crate::dists::{self, Category};
use crate::expr::{BinOp, Dim, Expr, Node, Plate, Scalar, Tri, VarKind};
use crate::functions::NOT_SYMMETRIC;
use crate::range::Need;
use crate::refusal::{Refusal, refuse};
use crate::translate::{Name, UserDensityFn, coerce_fn_arg};
use numenomics_model::DistFamily;
use std::collections::BTreeSet;

impl Emitter {
    // ---- Densities --------------------------------------------------------

    /// Lowers the right-hand side of `target +=`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn target_terms(&mut self, expr: &StanExpr, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        let mut terms = Vec::new();
        split_sum(expr, false, &mut terms);
        let is_density = |e: &StanExpr| {
            matches!(e, StanExpr::Ident(n) if matches!(self.scope.names.get(n), Some(Name::Accumulator)))
                || split_weight(e).is_some()
                || parse_trunc_normalizer(e).is_some()
        };
        if !terms.iter().any(|(_, term)| is_density(term)) {
            // Splitting would change how a vector sum broadcasts its scalars.
            let value = self.scope.expr(expr, line)?;
            return Ok(self.potential(value, line)?.into_iter().collect());
        }

        // Recognize bounded/truncated prior normalizers:
        // `- k * d_lccdf(lb | ...)`, `- k * d_lcdf(ub | ...)`, and
        // `- k * log_diff_exp(d_lcdf(ub | ...), d_lcdf(lb | ...))` (or `d_lccdf` form).
        let mut consumed = vec![false; terms.len()];
        let mut trunc_for: Vec<Option<(Option<Expr>, Option<Expr>)>> = vec![None; terms.len()];
        let mut half_fold_consumed = vec![false; terms.len()];
        let mut paired_half_for = vec![false; terms.len()];
        let mut extra_potentials: Vec<Leaf> = Vec::new();
        let active_guard = self.active_guard().map_err(at)?;

        for (norm_idx, (neg, term)) in terms.iter().enumerate() {
            let Some(norm) = parse_trunc_normalizer(term) else {
                continue;
            };
            if norm.call_names.iter().any(|n| {
                self.scope.is_user_defined_density(n)
                    || self.scope.check_not_user_defined(n, line).is_err()
            }) {
                continue;
            }
            let Ok(k_opt) = self.weight(&norm.weights, line) else {
                continue;
            };
            let raw_k = k_opt.unwrap_or_else(|| Expr::int(1));
            // Normalize standalone `-k * d_lccdf(...)` (which parses as `(-k) * d_lccdf(...)`)
            // into `(effective_neg = true, k)`.
            let (effective_neg, k_expr) = if *neg {
                (true, raw_k)
            } else {
                match raw_k.node {
                    Node::Neg(inner) => (true, *inner),
                    Node::Int(n) if n < 0 => (true, Expr::int(n.saturating_neg())),
                    Node::Real(v) if v < 0.0 => (true, Expr::real(-v)),
                    _ => (false, raw_k),
                }
            };
            // Positive single `*_lcdf`/`*_lccdf` terms are handled by `density_term`
            // (censoring when parameter-dependent, constant-drop when parameter-free).
            if !effective_neg && !norm.is_log_diff_exp {
                continue;
            }
            let Ok(norm_args_raw) = self.scope.exprs(norm.args1, line) else {
                continue;
            };
            if let Some(args2_stan) = norm.args2 {
                let Ok(second_args_raw) = self.scope.exprs(args2_stan, line) else {
                    continue;
                };
                if !exprs_semantically_eq(&norm_args_raw, &second_args_raw) {
                    continue;
                }
            }
            let (lo_opt, hi_opt) = match norm.bounds {
                RawTruncBounds::Lower(lb) => {
                    let Ok(lo) = self.scope.expr(lb, line) else {
                        continue;
                    };
                    (Some(lo), None)
                }
                RawTruncBounds::Upper(ub) => {
                    let Ok(hi) = self.scope.expr(ub, line) else {
                        continue;
                    };
                    (None, Some(hi))
                }
                RawTruncBounds::Interval(lb, ub) => {
                    let (Ok(lo), Ok(hi)) = (self.scope.expr(lb, line), self.scope.expr(ub, line))
                    else {
                        continue;
                    };
                    (Some(lo), Some(hi))
                }
            };
            let all_scalar = lo_opt.as_ref().is_none_or(|e| e.ty.is_scalar())
                && hi_opt.as_ref().is_none_or(|e| e.ty.is_scalar())
                && norm_args_raw.iter().all(|a| a.ty.is_scalar());
            let any_param = k_expr.depends_on_param()
                || lo_opt.as_ref().is_some_and(Expr::depends_on_param)
                || hi_opt.as_ref().is_some_and(Expr::depends_on_param)
                || norm_args_raw.iter().any(Expr::depends_on_param);

            let (canon_dist, canon_args) = canonicalize_norm_dist(norm.dist, norm_args_raw.clone());

            // Case A: Zero-centered symmetric lower-0 normalizer (`student_t`, `normal`, `cauchy`).
            // `d_lccdf(0 | [nu,] 0, s) == -ln(2)` identically for all valid `nu, s > 0`
            // (even when `nu` or `s` is a parameter).
            if effective_neg
                && all_scalar
                && let Some(sym_dist) = match canon_dist {
                    "student_t" => Some("student_t"),
                    "normal" => Some("normal"),
                    "cauchy" => Some("cauchy"),
                    _ => None,
                }
                && hi_opt.is_none()
                && lo_opt.as_ref().is_some_and(|lo| lo.is_literal(0.0))
            {
                let (nu_opt, loc, scale) = match (sym_dist, canon_args.as_slice()) {
                    ("normal" | "cauchy", [loc, scale]) => (None, loc, scale),
                    ("student_t", [nu, loc, scale]) => (Some(nu), loc, scale),
                    _ => (None, &k_expr, &k_expr),
                };
                let valid_zero_sym = loc.is_literal(0.0)
                    && matches!(canon_args.len(), 2 | 3)
                    && scale.is_valid_scale(self.scope.need)
                    && eval_const_real(scale).is_none_or(|s| s > 0.0)
                    && nu_opt.is_none_or(|nu| {
                        nu.is_valid_scale(self.scope.need)
                            && eval_const_real(nu).is_none_or(|v| v > 0.0)
                    });
                if valid_zero_sym {
                    let paired = self.find_paired_prior_for_half(
                        &terms,
                        &consumed,
                        &trunc_for,
                        &half_fold_consumed,
                        norm_idx,
                        sym_dist,
                        &canon_args,
                        line,
                    );
                    if let Some((p_idx, p_target, p_weight_opt)) = paired {
                        let target_dims = p_target.ty.dims();
                        let base_count = elem_count_expr(&target_dims).map_err(at)?;
                        let is_unweighted = p_weight_opt.is_none();
                        let eff_count = match p_weight_opt {
                            Some(w) => Expr::bin(BinOp::Mul, w, base_count).map_err(at)?,
                            None => base_count,
                        };
                        let k_matches = (is_unweighted
                            && k_matches_elem_count(&k_expr, &target_dims, &self.scope.dims))
                            || expr_semantically_eq(&k_expr, &eff_count);
                        // `fold_half` folds `[w *] d_lpdf(x | [nu,] 0, s)` into `half_d`, adding
                        // `+ w * N_x * ln(2)`. Emit exact `(k - w * N_x) * ln(2)` when needed.
                        consumed[norm_idx] = true;
                        half_fold_consumed[p_idx] = true;
                        paired_half_for[p_idx] = true;
                        if !k_matches {
                            let diff = Expr::bin(BinOp::Sub, k_expr, eff_count).map_err(at)?;
                            let offset =
                                Expr::bin(BinOp::Mul, diff, Expr::real(std::f64::consts::LN_2))
                                    .map_err(at)?;
                            extra_potentials.push(self.constant_potential(offset, line)?);
                        }
                        continue;
                    } else if !k_expr.depends_on_param() {
                        // First check for an unconsumed split-statement `fold_half` credit
                        // from an earlier `normal(0, s)` / `cauchy(0, s)` / `student_t(nu, 0, s)`
                        // (either in the same loop nest or loop-split from an inner loop to outer scope).
                        if let Some(pos) = self.unconsumed_half_folds.iter().position(|c| {
                            c.dist == sym_dist
                                && exprs_semantically_eq(&c.args, &canon_args)
                                && c.accumulator == self.active_accumulator
                                && c.guard == active_guard
                                && (c.loops == self.loops
                                    || (self.loops.is_empty() && !c.loops.is_empty()))
                        }) {
                            let credit = self.unconsumed_half_folds.remove(pos);
                            let expected_count = if credit.loops == self.loops {
                                credit.per_iter_weight_times_count
                            } else {
                                credit.total_weight_times_count
                            };
                            consumed[norm_idx] = true;
                            if !expr_semantically_eq(&k_expr, &expected_count) {
                                let diff =
                                    Expr::bin(BinOp::Sub, k_expr, expected_count).map_err(at)?;
                                let offset =
                                    Expr::bin(BinOp::Mul, diff, Expr::real(std::f64::consts::LN_2))
                                        .map_err(at)?;
                                extra_potentials.push(self.constant_potential(offset, line)?);
                            }
                            continue;
                        }
                        // Standalone or paired with an indexed element (not folded by `fold_half`):
                        // `-k * d_lccdf(0 | [nu,] 0, s) == +k * ln(2)` identically.
                        consumed[norm_idx] = true;
                        let offset =
                            Expr::bin(BinOp::Mul, k_expr, Expr::real(std::f64::consts::LN_2))
                                .map_err(at)?;
                        extra_potentials.push(self.constant_potential(offset, line)?);
                        let args_loop_free = canon_args
                            .iter()
                            .all(|a| !a.any(&|n| matches!(n, Node::Plate(_))));
                        if args_loop_free {
                            self.standalone_zero_sym_norms.push(StandaloneZeroSymNorm {
                                dist: sym_dist,
                                args: canon_args,
                                loops: self.loops.clone(),
                                accumulator: self.active_accumulator.clone(),
                                guard: active_guard.clone(),
                            });
                        }
                        continue;
                    }
                }
            }

            // Case B: Paired prior `d_lpdf(x | ...)` on a whole/plated parameter whose declared
            // bounds cover `(lo, hi)` and whose `.num` family supports exact `| trunc(lo, hi)`.
            // Handles both constant and parameter-dependent hyperparameters when `k == N_x`.
            if effective_neg
                && all_scalar
                && let Some(family) = dists::family(canon_dist)
                && dists::has_cdf(family)
            {
                let bounds_nonneg_ok = !dists::has_nonnegative_cdf(family)
                    || lo_opt.iter().chain(hi_opt.iter()).all(|b| {
                        b.is_valid_nonnegative(Need::EveryDraw)
                            && eval_const_real(b).is_none_or(|v| v >= 0.0)
                    });
                let bounds_order_ok = lo_opt
                    .as_ref()
                    .and_then(eval_const_real)
                    .zip(hi_opt.as_ref().and_then(eval_const_real))
                    .is_none_or(|(l, h)| h > l);
                let const_domain_ok = any_param
                    || !matches!(
                        eval_const_trunc_norm(
                            norm.dist,
                            lo_opt.as_ref(),
                            hi_opt.as_ref(),
                            &norm_args_raw,
                        ),
                        ConstNormEval::DomainInvalid(_)
                    );
                if bounds_nonneg_ok
                    && bounds_order_ok
                    && const_domain_ok
                    && let Some((p_idx, _param, p_target)) = self.find_paired_prior_for_trunc(
                        &terms,
                        &consumed,
                        &trunc_for,
                        &half_fold_consumed,
                        norm_idx,
                        canon_dist,
                        &canon_args,
                        lo_opt.as_ref(),
                        hi_opt.as_ref(),
                        line,
                    )
                    && k_matches_elem_count(&k_expr, &p_target.ty.dims(), &self.scope.dims)
                {
                    consumed[norm_idx] = true;
                    trunc_for[p_idx] = Some((lo_opt, hi_opt));
                    continue;
                }
            }

            // Case C: Strictly parameter-free normalizer (zero dependency on any parameter or
            // transformed parameter). NEVER enter this branch when `any_param` is true!
            if any_param {
                continue;
            }
            if all_scalar {
                match eval_const_trunc_norm(
                    norm.dist,
                    lo_opt.as_ref(),
                    hi_opt.as_ref(),
                    &norm_args_raw,
                ) {
                    ConstNormEval::Exact(val) => {
                        consumed[norm_idx] = true;
                        if val != 0.0 {
                            let signed_val = if effective_neg { -val } else { val };
                            let offset = Expr::bin(BinOp::Mul, k_expr, Expr::real(signed_val))
                                .map_err(at)?;
                            extra_potentials.push(self.constant_potential(offset, line)?);
                        }
                        continue;
                    }
                    ConstNormEval::DomainInvalid(reason) => {
                        return refuse(
                            format!("invalid constant normalizer {}", norm.label),
                            reason,
                        )
                        .map_err(at);
                    }
                    ConstNormEval::NotConstant => {}
                }
            }
            // Data-dependent (still strictly parameter-free!) normalizer for a known Stan
            // distribution family: adds only a parameter-independent constant.
            if is_known_cdf_dist(norm.dist) {
                consumed[norm_idx] = true;
                let sym_zero_uniform = norm.dist == "uniform"
                    && matches!(
                        (&lo_opt, &hi_opt, norm_args_raw.as_slice()),
                        (Some(lo), Some(hi), [a, b])
                            if expr_semantically_eq(lo, a) && expr_semantically_eq(hi, b)
                    );
                if !sym_zero_uniform {
                    self.warnings.push(format!(
                        "Line {line}: `{}` does not depend on parameters; the constant is dropped from `target`.",
                        norm.label
                    ));
                }
            }
        }

        let mut leaves = Vec::new();
        for (idx, (negative, term)) in terms.into_iter().enumerate() {
            if consumed[idx] {
                continue;
            }
            if let StanExpr::Ident(name) = term
                && matches!(self.scope.names.get(name), Some(Name::Accumulator))
            {
                leaves.extend(self.expand_accumulator(name, negative, line)?);
            } else if let Some((weights, name, value, args)) = split_weight(term) {
                let weight = self.weight(&weights, line)?;
                leaves.extend(self.density_term(
                    negative,
                    weight,
                    trunc_for[idx].take(),
                    paired_half_for[idx],
                    name,
                    value,
                    args,
                    line,
                )?);
            } else {
                let mut value = self.scope.expr(term, line)?;
                if !value.ty.is_scalar() {
                    return refuse(
                        "vector added to a density call",
                        "put the vector in its own `target +=` statement",
                    )
                    .map_err(at);
                }
                if negative {
                    value = Expr::neg(value);
                }
                leaves.extend(self.potential(value, line)?);
            }
        }
        leaves.extend(extra_potentials);
        Ok(leaves)
    }

    /// Finds a matching positive-support prior `[w *] d_lpdf`/`d_lupdf(x | ...)` in `terms`
    /// that will fold via `fold_half` (`!w.depends_on_param()` and nonnegative when weighted)
    /// and whose `half_*` fold budget has not yet been consumed by an earlier normalizer.
    #[allow(clippy::too_many_arguments)]
    fn find_paired_prior_for_half(
        &mut self,
        terms: &[(bool, &StanExpr)],
        consumed: &[bool],
        trunc_for: &[Option<(Option<Expr>, Option<Expr>)>],
        half_fold_consumed: &[bool],
        norm_idx: usize,
        canon_dist: &str,
        canon_args: &[Expr],
        line: usize,
    ) -> Option<(usize, Expr, Option<Expr>)> {
        for (p_idx, (p_neg, p_term)) in terms.iter().enumerate() {
            if *p_neg
                || consumed[p_idx]
                || trunc_for[p_idx].is_some()
                || half_fold_consumed[p_idx]
                || p_idx == norm_idx
            {
                continue;
            }
            let Some((p_weights, p_name, p_val, p_args_stan)) = split_weight(p_term) else {
                continue;
            };
            let Ok(p_weight_opt) = self.weight(&p_weights, line) else {
                continue;
            };
            // `fold_half` only fires when unweighted or weighted by a parameter-free nonnegative weight.
            if let Some(ref w) = p_weight_opt
                && (w.depends_on_param() || !w.range().is_nonnegative())
            {
                continue;
            }
            let Some((p_dist, p_suf)) = density_name(p_name) else {
                continue;
            };
            if self.scope.is_user_defined_density(p_name) || !matches!(p_suf, "lpdf" | "lupdf") {
                continue;
            }
            let Ok(p_args_raw) = self.scope.exprs(p_args_stan, line) else {
                continue;
            };
            let (p_canon_dist, p_canon_args) = canonicalize_norm_dist(p_dist, p_args_raw);
            if p_canon_dist != canon_dist || !exprs_semantically_eq(&p_canon_args, canon_args) {
                continue;
            }
            let Ok(p_target) = self.scope.expr(p_val, line) else {
                continue;
            };
            let Some(param) = self.target_param(&p_target) else {
                continue;
            };
            if !matches!(param.support, Support::Positive)
                || !self.can_lower_as_latent(&param, &p_target)
            {
                continue;
            }
            return Some((p_idx, p_target, p_weight_opt));
        }
        None
    }

    /// Finds a matching unweighted prior `d_lpdf`/`d_lupdf(x | ...)` in `terms` that will lower
    /// declaratively via `self.latent()` and whose parameter's declared support covers `(lo, hi)`.
    #[allow(clippy::too_many_arguments)]
    fn find_paired_prior_for_trunc(
        &mut self,
        terms: &[(bool, &StanExpr)],
        consumed: &[bool],
        trunc_for: &[Option<(Option<Expr>, Option<Expr>)>],
        half_fold_consumed: &[bool],
        norm_idx: usize,
        canon_dist: &str,
        canon_args: &[Expr],
        lo_opt: Option<&Expr>,
        hi_opt: Option<&Expr>,
        line: usize,
    ) -> Option<(usize, Param, Expr)> {
        for (p_idx, (p_neg, p_term)) in terms.iter().enumerate() {
            if *p_neg
                || consumed[p_idx]
                || trunc_for[p_idx].is_some()
                || half_fold_consumed[p_idx]
                || p_idx == norm_idx
            {
                continue;
            }
            let Some((p_weights, p_name, p_val, p_args_stan)) = split_weight(p_term) else {
                continue;
            };
            if !p_weights.is_empty() {
                continue;
            }
            let Some((p_dist, p_suf)) = density_name(p_name) else {
                continue;
            };
            if self.scope.is_user_defined_density(p_name) || !matches!(p_suf, "lpdf" | "lupdf") {
                continue;
            }
            let Ok(p_args_raw) = self.scope.exprs(p_args_stan, line) else {
                continue;
            };
            let (p_canon_dist, p_canon_args) = canonicalize_norm_dist(p_dist, p_args_raw);
            if p_canon_dist != canon_dist || !exprs_semantically_eq(&p_canon_args, canon_args) {
                continue;
            }
            let Ok(p_target) = self.scope.expr(p_val, line) else {
                continue;
            };
            let Some(param) = self.target_param(&p_target) else {
                continue;
            };
            if !self.can_lower_as_latent(&param, &p_target) {
                continue;
            }
            if !support_enforces_trunc(&param.support, lo_opt, hi_opt) {
                continue;
            }
            return Some((p_idx, param, p_target));
        }
        None
    }

    /// Whether a prior on `target` will lower through `self.latent()` (supporting `fold_half` and
    /// `| trunc(...)`) rather than as a per-element `potential(...) += ...`.
    fn can_lower_as_latent(&self, param: &Param, target: &Expr) -> bool {
        if !self.if_guards.is_empty() || self.declared.contains(&param.name) {
            return false;
        }
        if target.any(&|n| matches!(n, Node::Slice { .. })) {
            return false;
        }
        if matches!(target.node, Node::Transpose(_)) {
            return false;
        }
        let inner = match &target.node {
            Node::Flat(inner) => &inner.node,
            node => node,
        };
        match inner {
            Node::Var {
                kind: VarKind::Param,
                ..
            } => true,
            Node::Index { base, subs }
                if matches!(
                    base.node,
                    Node::Var {
                        kind: VarKind::Param,
                        ..
                    }
                ) =>
            {
                let mut indexed_vars = BTreeSet::new();
                let leading = subs.iter().take_while(|s| s.is_some()).count();
                let plain = subs[..leading].iter().flatten().all(|s| match &s.node {
                    Node::Plate(p) => indexed_vars.insert(p.var.clone()),
                    _ => false,
                }) && !subs[leading..].iter().any(Option::is_some);
                let loops_used = self
                    .loops
                    .iter()
                    .all(|f| indexed_vars.contains(&f.plate.var));
                plain && loops_used
            }
            _ => false,
        }
    }

    /// Emits a scalar constant/data potential offset (e.g. exact truncated-prior normalizer),
    /// gated by any enclosing `if` guards.
    pub(super) fn constant_potential(&mut self, value: Expr, line: usize) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        let value = match self.active_guard().map_err(at)? {
            Some(guard) => Expr::map("select", vec![guard, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        self.facts.check(&value, &self.scope.dims).map_err(at)?;
        Ok(self.leaf(Vec::new(), LeafKind::Potential(value), line))
    }

    fn expand_accumulator(&mut self, name: &str, negative: bool, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if negative || !self.loops.is_empty() {
            return refuse(
                format!("scaled or repeated accumulator {name}"),
                "add the accumulator to `target` once, outside loops",
            )
            .map_err(at);
        }
        let guard = self.active_guard().map_err(at)?;
        let terms = {
            let accumulator = self.accumulated.entry(name.to_owned()).or_default();
            let declares = |leaf: &Leaf| leaf.defines().is_some();
            if accumulator.terms[..accumulator.counted]
                .iter()
                .any(declares)
            {
                return refuse(
                    format!("prior in {name} counted twice"),
                    "`.num` declares each parameter with one prior; add the accumulator to `target` once",
                )
                .map_err(at);
            }
            accumulator.counted = accumulator.terms.len();
            accumulator.terms.clone()
        };
        let Some(guard) = guard else {
            let mut out = terms;
            self.promote_and_reconcile_accumulator_half_folds(name, &mut out, line)?;
            return Ok(out);
        };
        self.unconsumed_half_folds
            .retain(|c| c.accumulator.as_deref() != Some(name));
        self.standalone_zero_sym_norms
            .retain(|n| n.accumulator.as_deref() != Some(name));
        let mut out = Vec::with_capacity(terms.len());
        for leaf in terms {
            out.extend(self.gate_accumulated_leaf(leaf, &guard, line)?);
        }
        Ok(out)
    }

    /// Promotes unconsumed half-fold credits and standalone zero-symmetric normalizers from
    /// an unconditionally consumed accumulator into the enclosing scope, reconciling any
    /// cross-scope `(credit, standalone_norm)` pairs so `ln(2)` is never double-counted.
    fn promote_and_reconcile_accumulator_half_folds(
        &mut self,
        name: &str,
        out: &mut Vec<Leaf>,
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        let dest_acc = self.active_accumulator.clone();
        let mut promoted_credits = Vec::new();
        let mut kept_credits = Vec::new();
        for mut credit in std::mem::take(&mut self.unconsumed_half_folds) {
            if credit.accumulator.as_deref() == Some(name) && credit.guard.is_none() {
                credit.accumulator.clone_from(&dest_acc);
                promoted_credits.push(credit);
            } else {
                kept_credits.push(credit);
            }
        }
        let mut promoted_norms = Vec::new();
        let mut kept_norms = Vec::new();
        for mut norm in std::mem::take(&mut self.standalone_zero_sym_norms) {
            if norm.accumulator.as_deref() == Some(name) && norm.guard.is_none() {
                norm.accumulator.clone_from(&dest_acc);
                promoted_norms.push(norm);
            } else {
                kept_norms.push(norm);
            }
        }
        let mut surviving_promoted_credits = Vec::new();
        for credit in promoted_credits {
            if let Some(pos) = kept_norms.iter().position(|n| {
                n.dist == credit.dist
                    && exprs_semantically_eq(&n.args, &credit.args)
                    && n.accumulator == dest_acc
                    && n.guard.is_none()
                    && n.loops.is_empty()
            }) {
                kept_norms.remove(pos);
                let cancel = Expr::bin(
                    BinOp::Mul,
                    Expr::neg(credit.total_weight_times_count),
                    Expr::real(std::f64::consts::LN_2),
                )
                .map_err(at)?;
                out.push(self.constant_potential(cancel, line)?);
            } else {
                surviving_promoted_credits.push(credit);
            }
        }
        let mut surviving_promoted_norms = Vec::new();
        for norm in promoted_norms {
            if norm.loops.is_empty()
                && let Some(pos) = kept_credits.iter().position(|c| {
                    c.dist == norm.dist
                        && exprs_semantically_eq(&c.args, &norm.args)
                        && c.accumulator == dest_acc
                        && c.guard.is_none()
                })
            {
                let credit = kept_credits.remove(pos);
                let cancel = Expr::bin(
                    BinOp::Mul,
                    Expr::neg(credit.total_weight_times_count),
                    Expr::real(std::f64::consts::LN_2),
                )
                .map_err(at)?;
                out.push(self.constant_potential(cancel, line)?);
            } else {
                surviving_promoted_norms.push(norm);
            }
        }
        kept_credits.extend(surviving_promoted_credits);
        kept_norms.extend(surviving_promoted_norms);
        self.unconsumed_half_folds = kept_credits;
        self.standalone_zero_sym_norms = kept_norms;
        Ok(())
    }

    /// Applies an active consumption-site `if` guard to a leaf expanded from an accumulator
    /// (e.g. `lprior += ...; if (flag) target += lprior;`).
    fn gate_accumulated_leaf(&mut self, leaf: Leaf, guard: &Expr, line: usize) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        match leaf.kind {
            LeafKind::Observe {
                value,
                category,
                mut density,
            } => {
                let skip = guard.clone().simplify_not();
                density.mi = Some(combine_mi(density.mi, skip).map_err(at)?);
                if let Some(mi) = &density.mi {
                    self.facts.check(mi, &self.scope.dims).map_err(at)?;
                }
                Ok(vec![Leaf {
                    kind: LeafKind::Observe {
                        value,
                        category,
                        density,
                    },
                    slice_prior: None,
                    ..leaf
                }])
            }
            LeafKind::Potential(value) => {
                let gated =
                    Expr::map("select", vec![guard.clone(), value, Expr::real(0.0)]).map_err(at)?;
                self.facts.check(&gated, &self.scope.dims).map_err(at)?;
                Ok(vec![Leaf {
                    kind: LeafKind::Potential(gated),
                    slice_prior: None,
                    ..leaf
                }])
            }
            LeafKind::Latent {
                name,
                target,
                support,
                density: Some(density),
            } => {
                let lp_expr = self.density_to_lpdf_expr(target, &density).map_err(at)?;
                let gated = Expr::map("select", vec![guard.clone(), lp_expr, Expr::real(0.0)])
                    .map_err(at)?;
                self.facts.check(&gated, &self.scope.dims).map_err(at)?;

                // Declare the parameter unconditionally with `flat()` (0.0 log-density when
                // the consumption guard is false), and attach the guarded prior as a potential.
                let param = self
                    .params
                    .iter()
                    .find(|p| p.name == name)
                    .cloned()
                    .ok_or_else(|| {
                        Refusal::new(
                            format!("conditional prior on {name} in accumulator"),
                            "move the prior inside the `if` block directly",
                        )
                        .at(line)
                    })?;
                let flat_target = Expr::new(
                    Node::Var {
                        name: param.name.clone(),
                        kind: VarKind::Param,
                        range: param.support.range(),
                    },
                    param.ty.clone(),
                );
                let array_of_intrinsic =
                    param.support.intrinsic_rank() > 0 && !param.ty.array.is_empty();
                let (flat_target, flat_frames) = if array_of_intrinsic {
                    let frames = self.batch_frames(&param.ty.array, param.line)?;
                    (flat_target.at_plates(&plates(&frames)).map_err(at)?, frames)
                } else {
                    (flat_target, Vec::new())
                };
                self.facts
                    .check(&flat_target, &self.scope.dims)
                    .map_err(at)?;
                self.facts.dims.extend(param.ty.dims());
                let flat_leaf = Leaf {
                    line: param.line,
                    frames: flat_frames,
                    kind: LeafKind::Latent {
                        name,
                        target: flat_target,
                        support,
                        density: None,
                    },
                    slice_prior: None,
                };
                let pot_leaf = Leaf {
                    line: leaf.line,
                    frames: leaf.frames,
                    kind: LeafKind::Potential(gated),
                    slice_prior: None,
                };
                Ok(vec![flat_leaf, pot_leaf])
            }
            other => Ok(vec![Leaf {
                kind: other,
                slice_prior: None,
                ..leaf
            }]),
        }
    }

    /// Converts a declarative `Density` into its exact normalized `.num` log-density expression
    /// when gating a prior expanded from an accumulator inside a conditional `if` block.
    fn density_to_lpdf_expr(&self, target: Expr, density: &Density) -> Result<Expr, Refusal> {
        if density.mi.is_some()
            || matches!(density.modifier, Modifier::Trunc(..) | Modifier::Cens(..))
        {
            return refuse(
                "truncated or censored prior in conditionally consumed accumulator",
                "put the conditional prior inside the `if` block directly or apply it unconditionally",
            );
        }
        let (stan_dist, lpdf_args, half_offset) = match (density.family, density.args.as_slice()) {
            (DistFamily::Normal, args) => ("normal", args.to_vec(), false),
            (DistFamily::HalfNormal, [s]) => ("normal", vec![Expr::int(0), s.clone()], true),
            (DistFamily::Cauchy, args) => ("cauchy", args.to_vec(), false),
            (DistFamily::HalfCauchy, [s]) => ("cauchy", vec![Expr::int(0), s.clone()], true),
            (DistFamily::StudentT, args) => ("student_t", args.to_vec(), false),
            (DistFamily::HalfStudentT, [nu, s]) => {
                ("student_t", vec![nu.clone(), Expr::int(0), s.clone()], true)
            }
            (DistFamily::Laplace, args) => ("double_exponential", args.to_vec(), false),
            (DistFamily::Logistic, args) => ("logistic", args.to_vec(), false),
            (DistFamily::Gumbel, args) => ("gumbel", args.to_vec(), false),
            (DistFamily::Exponential, args) => ("exponential", args.to_vec(), false),
            (DistFamily::LogNormal, args) => ("lognormal", args.to_vec(), false),
            (DistFamily::Gamma, args) => ("gamma", args.to_vec(), false),
            (DistFamily::InvGamma, args) => ("inv_gamma", args.to_vec(), false),
            (DistFamily::Beta, args) => ("beta", args.to_vec(), false),
            (DistFamily::BetaProportion, args) => ("beta_proportion", args.to_vec(), false),
            (DistFamily::Pareto, args) => ("pareto", args.to_vec(), false),
            (DistFamily::MvNormal, args) => ("multi_normal", args.to_vec(), false),
            (DistFamily::MvNormalChol, args) => ("multi_normal_cholesky", args.to_vec(), false),
            (DistFamily::MvStudentT, args) => ("multi_student_t", args.to_vec(), false),
            (DistFamily::MvStudentTChol, args) => {
                ("multi_student_t_cholesky", args.to_vec(), false)
            }
            _ => {
                return refuse(
                    format!(
                        "conditional `{}` prior in accumulator",
                        density.family.as_str()
                    ),
                    "apply this prior unconditionally or write its log density directly in `target +=`",
                );
            }
        };
        let mut lp = crate::functions::lpdf(stan_dist, target, lpdf_args, self.scope.need, false)?;
        if half_offset {
            lp = Expr::bin(BinOp::Add, lp, Expr::real(std::f64::consts::LN_2))?;
        }
        if let Modifier::Weight(w) = &density.modifier {
            lp = Expr::bin(BinOp::Mul, w.clone(), lp)?;
        }
        Ok(lp)
    }

    /// Every accumulated term must reach `target`, and every definition that
    /// can fail must be read.
    pub(super) fn check_everything_counted(&self) -> Res<()> {
        for (name, accumulator) in &self.accumulated {
            check_counted(name, accumulator)?;
        }
        self.partial.iter().try_for_each(|p| self.check_read(p))
    }

    /// Dropping an unread definition would drop its effect on invalid draws.
    pub(super) fn check_read(&self, (name, line): &(String, usize)) -> Res<()> {
        if self.scope.reads.contains(name) {
            return Ok(());
        }
        refuse(
            format!("unused variable {name} that may be undefined"),
            "its definition fails for some draws, and nothing reads it; remove it, or move it to `generated quantities`",
        )
        .map_err(|r| r.at(*line))
    }

    fn weight(&mut self, factors: &[&StanExpr], line: usize) -> Res<Option<Expr>> {
        let at = |r: Refusal| r.at(line);
        let mut weight: Option<Expr> = None;
        for factor in factors {
            let value = self.scope.expr(factor, line)?;
            if !value.ty.is_scalar() {
                return refuse(
                    "vector weight",
                    "write `for (n in 1:N) target += w[n] * d_lpdf(y[n] | ...)`",
                )
                .map_err(at);
            }
            weight = Some(match weight {
                Some(w) => Expr::bin(BinOp::Mul, w, value).map_err(at)?,
                None => value,
            });
        }
        Ok(weight.filter(|w| !w.is_literal(1.0)))
    }

    #[allow(clippy::too_many_arguments)]
    fn density_term(
        &mut self,
        negative: bool,
        weight: Option<Expr>,
        trunc: Option<(Option<Expr>, Option<Expr>)>,
        paired_half_norm: bool,
        name: &str,
        value: &StanExpr,
        args: &[StanExpr],
        line: usize,
    ) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if let Some(user_fn) = self.scope.resolve_user_density_fn(name, true).map_err(at)? {
            let val_expr = self.scope.expr(value, line)?;
            let arg_exprs = self.scope.exprs(args, line)?;
            return self.user_density_leaves(
                user_fn,
                name,
                val_expr,
                arg_exprs,
                negative,
                weight,
                trunc.is_some(),
                false,
                line,
            );
        }
        self.scope.check_not_user_defined_density(name, line)?;
        let (dist, suffix) = density_name(name).expect("`split_weight` found a density");
        let cumulative = matches!(suffix, "lcdf" | "lccdf");
        let unnormalized = matches!(suffix, "lupdf" | "lupmf");
        let refusal = match &weight {
            _ if negative => Some((
                format!("subtracted {name}"),
                "for truncation write `y ~ d(...) T[lower, upper]`",
            )),
            Some(_) if cumulative => Some((
                format!("weighted {name}"),
                "`.num` weights apply to densities, not to CDFs",
            )),
            Some(w) if !w.range().is_nonnegative() => Some((
                format!("weight of {name} that may be negative"),
                "`.num` weights must be nonnegative; declare the weight with `<lower=0>`",
            )),
            Some(w) if unnormalized && w.depends_on_param() => Some((
                format!("{name} with a parameter as weight"),
                "the weight multiplies the constants that Stan drops here; use the normalized density",
            )),
            _ => None,
        };
        if refusal.is_some() || cumulative {
            let mut inputs = vec![self.scope.expr(value, line)?];
            inputs.extend(self.scope.exprs(args, line)?);
            inputs.extend(weight.clone());
            if !inputs.iter().any(Expr::depends_on_param) {
                self.warnings.push(format!(
                    "Line {line}: `{name}(...)` does not depend on parameters; the constant is dropped from `target`."
                ));
                return Ok(Vec::new());
            }
        }
        if let Some((construct, hint)) = refusal {
            return refuse(construct, hint).map_err(|r| r.at(line));
        }
        if unnormalized {
            self.warnings.push(format!(
                "Line {line}: `{name}` drops normalizing constants; emitted as normalized `{dist}` factor."
            ));
        }
        self.warnings.push(format!(
            "Line {line}: translated `target += {dist}` density call to declarative `{dist}` factor."
        ));
        let role = match suffix {
            "lcdf" => Role::AtMost,
            "lccdf" => Role::AtLeast,
            _ => {
                let modifier = match (weight, trunc) {
                    (None, Some(bounds)) => TargetMod::Trunc(Box::new(bounds)),
                    (Some(w), None) => TargetMod::Weight(w),
                    (None, None) => TargetMod::None,
                    (Some(_), Some(_)) => {
                        unreachable!("paired truncation normalizer only matches unweighted priors")
                    }
                };
                Role::Target {
                    modifier,
                    paired_half_norm,
                }
            }
        };
        self.factor(Factor {
            target: value,
            dist,
            args,
            line,
            role,
        })
    }

    /// `target += value`, summed over its elements.
    fn potential(&mut self, value: Expr, line: usize) -> Res<Option<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if !value.depends_on_param() {
            if !value.is_literal(0.0) {
                self.warnings.push(format!(
                    "Line {line}: a `target +=` term does not depend on parameters; the constant is dropped."
                ));
            }
            return Ok(None);
        }
        if let Node::VecLit(ref elems) = value.node
            && elems.iter().all(|e| e.ty.is_scalar())
        {
            let mut iter = elems.clone().into_iter();
            let first = iter.next().expect("non-empty literal");
            let sum = iter
                .try_fold(first, |acc, e| Expr::bin(BinOp::Add, acc, e))
                .map_err(at)?;
            let sum = sum.lift_comps().map_err(at)?;
            let sum = match self.active_guard().map_err(at)? {
                Some(guard) => {
                    Expr::map("select", vec![guard, sum, Expr::real(0.0)]).map_err(at)?
                }
                None => sum,
            };
            self.facts.check(&sum, &self.scope.dims).map_err(at)?;
            return Ok(Some(self.leaf(Vec::new(), LeafKind::Potential(sum), line)));
        }
        let (value, slices) = value.unwrap_slices();
        if value.any(&|n| matches!(n, Node::Slice { .. })) {
            return refuse(
                "nested slice in expression",
                "a slice with non-static bounds cannot be nested inside a vectorized `target +=` expression; write an explicit loop or declare the slice length as data",
            )
            .map_err(at);
        }
        let new = self.batch_frames(&value.ty.dims(), line)?;
        let batch_plates = plates(&new);
        let mask = slice_mask(&slices, &batch_plates).map_err(at)?;
        let value = value.at_plates(&batch_plates).map_err(at)?;
        let value = value.lift_comps().map_err(at)?;
        let value = match mask {
            Some(cond) => Expr::map("select", vec![cond, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        let value = match self.active_guard().map_err(at)? {
            Some(guard) => Expr::map("select", vec![guard, value, Expr::real(0.0)]).map_err(at)?,
            None => value,
        };
        self.facts.check(&value, &self.scope.dims).map_err(at)?;
        Ok(Some(self.leaf(new, LeafKind::Potential(value), line)))
    }

    pub(super) fn leaf(&self, new: Vec<Frame>, kind: LeafKind, line: usize) -> Leaf {
        let frames = self.loops.iter().cloned().chain(new).collect();
        Leaf {
            line,
            frames,
            kind,
            slice_prior: None,
        }
    }

    /// Opens one plate per batch dimension of a vectorized statement.
    pub(super) fn batch_frames(&mut self, dims: &[Dim], line: usize) -> Res<Vec<Frame>> {
        let mut seen: Vec<Dim> = self.loops.iter().map(|f| f.plate.dim.clone()).collect();
        let mut taken: BTreeSet<String> = self.loops.iter().map(|f| f.plate.var.clone()).collect();
        let mut frames = Vec::new();
        for (position, dim) in dims.iter().enumerate() {
            if seen.contains(dim) {
                return Err(repeated_plate(dim).at(line));
            }
            seen.push(dim.clone());
            let preferred = match dim.as_str() {
                "School" | "Group" => "g",
                "T" | "Time" => "t",
                _ => ["i", "j", "k"][position.min(2)],
            };
            let var = std::iter::once(preferred.to_owned())
                .chain(["i", "j", "k", "l", "m", "n"].map(str::to_owned))
                .chain((0..=self.idents.len() + taken.len()).map(|n| format!("i{n}")))
                .find(|v| !taken.contains(v) && !self.idents.contains(v))
                .expect("more candidates than taken names");
            taken.insert(var.clone());
            let plate = Plate {
                var,
                dim: dim.clone(),
            };
            frames.push(self.new_frame(plate));
        }
        Ok(frames)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn user_density_leaves(
        &mut self,
        user_fn: UserDensityFn,
        name: &str,
        val_expr: Expr,
        arg_exprs: Vec<Expr>,
        negative: bool,
        weight: Option<Expr>,
        trunc_zero: bool,
        inherited_unnormalized: bool,
        line: usize,
    ) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if trunc_zero {
            return refuse(
                format!("truncated user-defined density {name}"),
                "truncation normalizer folding is only supported on built-in densities",
            )
            .map_err(at);
        }
        let unnormalized =
            inherited_unnormalized || name.ends_with("_lupdf") || name.ends_with("_lupmf");
        match user_fn {
            UserDensityFn::ZeroInflatedOrHurdle(spec) => {
                let refusal = match &weight {
                    _ if negative => Some((
                        format!("subtracted {name}"),
                        "for truncation write `y ~ d(...) T[lower, upper]`",
                    )),
                    Some(w) if !w.range().is_nonnegative() => Some((
                        format!("weight of {name} that may be negative"),
                        "`.num` weights must be nonnegative; declare the weight with `<lower=0>`",
                    )),
                    Some(w) if unnormalized && w.depends_on_param() => Some((
                        format!("{name} with a parameter as weight"),
                        "the weight multiplies the constants that Stan drops here; use the normalized density",
                    )),
                    _ => None,
                };
                if !val_expr.depends_on_param()
                    && !arg_exprs.iter().any(Expr::depends_on_param)
                    && !weight.as_ref().is_some_and(Expr::depends_on_param)
                {
                    self.warnings.push(format!(
                        "Line {line}: `{name}(...)` does not depend on parameters; the constant is dropped from `target`."
                    ));
                    return Ok(Vec::new());
                }
                if let Some((construct, hint)) = refusal {
                    return refuse(construct, hint).map_err(at);
                }
                let (family, y, num_args) = Self::transform_zero_inflated_or_hurdle_args(
                    name, spec, val_expr, arg_exprs, line,
                )?;
                if unnormalized {
                    self.warnings.push(format!(
                        "Line {line}: `{name}` drops normalizing constants; lowered verified helper to native `{}` factor.",
                        family.as_str()
                    ));
                } else {
                    self.warnings.push(format!(
                        "Line {line}: lowered verified `{name}` helper to native `{}` factor.",
                        family.as_str()
                    ));
                }
                self.factor_evaled(
                    y,
                    family.as_str(),
                    num_args,
                    Some(family),
                    line,
                    Role::Target {
                        modifier: weight.map_or(TargetMod::None, TargetMod::Weight),
                        paired_half_norm: false,
                    },
                )
            }
            UserDensityFn::Pure(fn_def) => {
                let mut all_args = Vec::with_capacity(1 + arg_exprs.len());
                all_args.push(val_expr);
                all_args.extend(arg_exprs);
                if !negative
                    && let Some((inner_name, inner_val, inner_args)) = self
                        .scope
                        .eval_pure_fn_to_dist_call(&fn_def, all_args.clone(), line)?
                {
                    if let Some(w) = &weight {
                        if !w.range().is_nonnegative() {
                            return refuse(
                                format!("weight of {name} that may be negative"),
                                "`.num` weights must be nonnegative; declare the weight with `<lower=0>`",
                            )
                            .map_err(at);
                        }
                        if unnormalized && w.depends_on_param() {
                            return refuse(
                                format!("{name} with a parameter as weight"),
                                "the weight multiplies the constants that Stan drops here; use the normalized density",
                            )
                            .map_err(at);
                        }
                    }
                    if let Some(nested_fn) = self
                        .scope
                        .resolve_user_density_fn(&inner_name, true)
                        .map_err(at)?
                    {
                        if self.scope.active_inlines.contains(&fn_def.name)
                            || self.scope.inline_depth >= 16
                        {
                            return refuse(
                                format!("recursive user-defined function {}", fn_def.name),
                                "recursive functions cannot be inlined into `.num`",
                            )
                            .map_err(at);
                        }
                        self.scope.inline_depth += 1;
                        self.scope.active_inlines.push(fn_def.name.clone());
                        let nested = self.user_density_leaves(
                            nested_fn,
                            &inner_name,
                            inner_val,
                            inner_args,
                            false,
                            weight,
                            false,
                            unnormalized,
                            line,
                        );
                        self.scope.active_inlines.pop();
                        self.scope.inline_depth -= 1;
                        return nested;
                    }
                    self.scope
                        .check_not_user_defined_density(&inner_name, line)?;
                    let (inner_dist, inner_suffix) =
                        density_name(&inner_name).ok_or_else(|| {
                            Refusal::new(
                                format!("density call {inner_name}"),
                                "expected a supported `_lpdf` / `_lpmf` density",
                            )
                            .at(line)
                        })?;
                    let effective_unnormalized =
                        unnormalized || matches!(inner_suffix, "lupdf" | "lupmf");
                    if effective_unnormalized && weight.as_ref().is_some_and(Expr::depends_on_param)
                    {
                        return refuse(
                            format!("{name} with a parameter as weight"),
                            "the weight multiplies the constants that Stan drops here; use the normalized density",
                        )
                        .map_err(at);
                    }
                    if effective_unnormalized {
                        self.warnings.push(format!(
                            "Line {line}: `{name}` drops normalizing constants; emitted as normalized `{inner_dist}` factor."
                        ));
                    }
                    if !inner_val.depends_on_param()
                        && !inner_args.iter().any(Expr::depends_on_param)
                        && !weight.as_ref().is_some_and(Expr::depends_on_param)
                    {
                        self.warnings.push(format!(
                            "Line {line}: `{name}(...)` does not depend on parameters; the constant is dropped from `target`."
                        ));
                        return Ok(Vec::new());
                    }
                    return self.factor_evaled(
                        inner_val,
                        inner_dist,
                        inner_args,
                        None,
                        line,
                        Role::Target {
                            modifier: weight.map_or(TargetMod::None, TargetMod::Weight),
                            paired_half_norm: false,
                        },
                    );
                }
                if unnormalized && weight.as_ref().is_some_and(Expr::depends_on_param) {
                    return refuse(
                        format!("{name} with a parameter as weight"),
                        "the weight multiplies the constants that Stan drops here; use the normalized density",
                    )
                    .map_err(at);
                }
                let mut lp = self.scope.inline_pure_fn_evaled(&fn_def, all_args, line)?;
                if !lp.ty.is_scalar() {
                    return refuse(
                        format!("non-scalar return from density function {name}"),
                        "a user-defined `_lpdf` / `_lpmf` function must return scalar `real`",
                    )
                    .map_err(at);
                }
                if unnormalized {
                    self.warnings.push(format!(
                        "Line {line}: `{name}` drops normalizing constants in Stan; emitted with exact body log-density."
                    ));
                }
                if let Some(w) = weight {
                    lp = Expr::bin(BinOp::Mul, w, lp).map_err(at)?;
                }
                if negative {
                    lp = Expr::neg(lp);
                }
                Ok(self.potential(lp, line)?.into_iter().collect())
            }
        }
    }

    fn transform_zero_inflated_or_hurdle_args(
        fn_name: &str,
        spec: ZeroInflatedHurdleSpec,
        y: Expr,
        args: Vec<Expr>,
        line: usize,
    ) -> Res<(DistFamily, Expr, Vec<Expr>)> {
        let at = |r: Refusal| r.at(line);
        let expected = match spec.count {
            CountKernelKind::Poisson | CountKernelKind::PoissonLog => 2,
            CountKernelKind::NegBin2 | CountKernelKind::NegBin2Log => 3,
        };
        if args.len() != expected {
            return refuse(
                format!("{fn_name} with {} argument(s)", 1 + args.len()),
                format!("expected {} argument(s)", 1 + expected),
            )
            .map_err(at);
        }
        let y = coerce_fn_arg(
            fn_name,
            1,
            StanFnParam {
                base: StanBaseType::Int,
                array_rank: 0,
            },
            y,
        )
        .map_err(at)?;
        let mut coerced = Vec::with_capacity(args.len());
        for (i, a) in args.into_iter().enumerate() {
            coerced.push(
                coerce_fn_arg(
                    fn_name,
                    i + 2,
                    StanFnParam {
                        base: StanBaseType::Real,
                        array_rank: 0,
                    },
                    a,
                )
                .map_err(at)?,
            );
        }
        let prob_raw = coerced.pop().expect("zi/hu arg");
        let theta = match spec.zero_prob {
            ZeroProbLink::Prob => prob_raw,
            ZeroProbLink::Logit => Expr::map1("sigmoid", prob_raw),
        };
        let (family, num_args) = match (spec.kind, spec.count) {
            (ZeroModelKind::ZeroInflated, CountKernelKind::Poisson) => (
                DistFamily::ZeroInflatedPoisson,
                vec![theta, coerced.remove(0)],
            ),
            (ZeroModelKind::ZeroInflated, CountKernelKind::PoissonLog) => (
                DistFamily::ZeroInflatedPoisson,
                vec![theta, Expr::map1("exp", coerced.remove(0))],
            ),
            (ZeroModelKind::ZeroInflated, CountKernelKind::NegBin2) => {
                let mut it = coerced.into_iter();
                (
                    DistFamily::ZeroInflatedNegBinomial,
                    vec![theta, it.next().expect("mu"), it.next().expect("phi")],
                )
            }
            (ZeroModelKind::ZeroInflated, CountKernelKind::NegBin2Log) => {
                let mut it = coerced.into_iter();
                (
                    DistFamily::ZeroInflatedNegBinomial,
                    vec![
                        theta,
                        Expr::map1("exp", it.next().expect("eta")),
                        it.next().expect("phi"),
                    ],
                )
            }
            (ZeroModelKind::Hurdle, CountKernelKind::Poisson) => {
                (DistFamily::HurdlePoisson, vec![theta, coerced.remove(0)])
            }
            (ZeroModelKind::Hurdle, CountKernelKind::PoissonLog) => (
                DistFamily::HurdlePoisson,
                vec![theta, Expr::map1("exp", coerced.remove(0))],
            ),
            (ZeroModelKind::Hurdle, CountKernelKind::NegBin2) => {
                let mut it = coerced.into_iter();
                (
                    DistFamily::HurdleNegBinomial,
                    vec![theta, it.next().expect("mu"), it.next().expect("phi")],
                )
            }
            (ZeroModelKind::Hurdle, CountKernelKind::NegBin2Log) => {
                let mut it = coerced.into_iter();
                (
                    DistFamily::HurdleNegBinomial,
                    vec![
                        theta,
                        Expr::map1("exp", it.next().expect("eta")),
                        it.next().expect("phi"),
                    ],
                )
            }
        };
        Ok((family, y, num_args))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn factor(&mut self, factor: Factor<'_>) -> Res<Vec<Leaf>> {
        let Factor {
            target,
            dist: raw_dist,
            args,
            line,
            role,
        } = factor;
        let at = |r: Refusal| r.at(line);
        let candidate_names = [
            format!("{raw_dist}_lpdf"),
            format!("{raw_dist}_lpmf"),
            format!("{raw_dist}_lupdf"),
            format!("{raw_dist}_lupmf"),
        ];
        let defined_names: Vec<&str> = candidate_names
            .iter()
            .map(String::as_str)
            .filter(|n| self.scope.functions.contains(*n))
            .collect();
        if defined_names.len() > 1 {
            return refuse(
                format!("overloaded user-defined distribution {raw_dist}"),
                "multiple `_lpdf`/`_lpmf`/`_lupdf`/`_lupmf` definitions exist for this name",
            )
            .map_err(at);
        }
        if let Some(&density_call_name) = defined_names.first() {
            if let Some(user_fn) = self
                .scope
                .resolve_user_density_fn(density_call_name, false)
                .map_err(at)?
            {
                if let Role::Sample(Some(_)) = role {
                    return refuse(
                        format!("truncated user-defined distribution {raw_dist}"),
                        "truncation `T[...]` is only supported on built-in continuous distributions with exact CDFs",
                    )
                    .map_err(at);
                }
                if matches!(role, Role::AtMost | Role::AtLeast) {
                    return refuse(
                        format!("{raw_dist} CDF on user-defined distribution"),
                        "CDF/CCDF censoring is only supported on built-in continuous distributions",
                    )
                    .map_err(at);
                }
                let (weight, trunc_zero) = match role {
                    Role::Target {
                        modifier: TargetMod::None,
                        ..
                    }
                    | Role::Sample(None) => (None, false),
                    Role::Target {
                        modifier: TargetMod::Weight(w),
                        ..
                    } => (Some(w), false),
                    Role::Target {
                        modifier: TargetMod::Trunc(_),
                        ..
                    } => (None, true),
                    _ => unreachable!(),
                };
                let val_expr = self.scope.expr(target, line)?;
                let arg_exprs = self.scope.exprs(args, line)?;
                return self.user_density_leaves(
                    user_fn,
                    density_call_name,
                    val_expr,
                    arg_exprs,
                    false,
                    weight,
                    trunc_zero,
                    false,
                    line,
                );
            }
            self.scope.check_not_user_defined(density_call_name, line)?;
        }
        if let Some(dim) = repeated(self.loops.iter().map(|f| &f.plate.dim)) {
            return Err(repeated_plate(dim).at(line));
        }

        let args = self.scope.exprs(args, line)?;
        let target_raw = self.scope.expr(target, line)?;
        self.factor_evaled(target_raw, raw_dist, args, None, line, role)
    }

    #[allow(clippy::too_many_lines)]
    fn factor_evaled(
        &mut self,
        target_raw: Expr,
        raw_dist: &str,
        mut args: Vec<Expr>,
        mut override_family: Option<DistFamily>,
        line: usize,
        role: Role<'_>,
    ) -> Res<Vec<Leaf>> {
        let at = |r: Refusal| r.at(line);
        if let Some(dim) = repeated(self.loops.iter().map(|f| &f.plate.dim)) {
            return Err(repeated_plate(dim).at(line));
        }
        let dist = if override_family.is_some() {
            raw_dist
        } else {
            match dists::glm_base(raw_dist) {
                Some(base) if args.len() >= 3 => {
                    let rest = args.split_off(3);
                    let mut head = args.into_iter();
                    let (x, alpha, beta) = (head.next(), head.next(), head.next());
                    let (Some(x), Some(alpha), Some(beta)) = (x, alpha, beta) else {
                        unreachable!("three arguments")
                    };
                    let slope = Expr::mul(x, beta).map_err(at)?;
                    args = vec![Expr::bin(BinOp::Add, alpha, slope).map_err(at)?];
                    args.extend(rest);
                    base
                }
                _ if raw_dist == "std_normal" => {
                    args = vec![Expr::int(0), Expr::int(1)];
                    "normal"
                }
                _ if raw_dist == "chi_square" && args.len() == 1 => {
                    let nu = args.pop().expect("1 arg");
                    let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu).map_err(at)?;
                    args = vec![half_nu, Expr::real(0.5)];
                    "gamma"
                }
                _ if raw_dist == "inv_chi_square" && args.len() == 1 => {
                    let nu = args.pop().expect("1 arg");
                    let half_nu = Expr::bin(BinOp::Mul, Expr::real(0.5), nu).map_err(at)?;
                    args = vec![half_nu, Expr::real(0.5)];
                    "inv_gamma"
                }
                _ if raw_dist == "rayleigh" && args.len() == 1 => {
                    let sigma = args.pop().expect("1 arg");
                    let scale = Expr::bin(BinOp::Mul, Expr::real(std::f64::consts::SQRT_2), sigma)
                        .map_err(at)?;
                    args = vec![Expr::real(2.0), scale];
                    "weibull"
                }
                _ if raw_dist == "exp_mod_normal" && args.len() == 3 => {
                    let mut it = args.into_iter();
                    let (mu, sigma, lambda) = (
                        it.next().expect("mu"),
                        it.next().expect("sigma"),
                        it.next().expect("lambda"),
                    );
                    if !lambda.is_valid_scale(self.scope.need) {
                        return refuse(
                            "exp_mod_normal with possibly non-positive lambda",
                            "Stan rejects `lambda <= 0`; declare it with `<lower=0>`",
                        )
                        .map_err(at);
                    }
                    args = vec![mu, sigma, Expr::map1("inv", lambda)];
                    override_family = Some(DistFamily::ExGaussian);
                    "exp_mod_normal"
                }
                _ if raw_dist == "neg_binomial" && args.len() == 2 => {
                    let mut it = args.into_iter();
                    let (alpha, beta) = (it.next().expect("alpha"), it.next().expect("beta"));
                    if !beta.is_valid_scale(self.scope.need) {
                        return refuse(
                            "neg_binomial with possibly non-positive beta",
                            "Stan rejects `beta <= 0`; declare it with `<lower=0>`",
                        )
                        .map_err(at);
                    }
                    let mu = Expr::real_div(alpha.clone(), beta).map_err(at)?;
                    args = vec![mu, alpha];
                    "neg_binomial_2"
                }
                _ => raw_dist,
            }
        };
        let Some(mut family) = override_family.or_else(|| dists::family(dist)) else {
            return refuse(
                format!("distribution {raw_dist}"),
                "`.num` has no built-in family with this parameterization; write its log density with `target +=`",
            )
            .map_err(at);
        };
        if args.len() != family.arity() {
            return refuse(
                format!("{raw_dist} with {} argument(s)", args.len()),
                format!("expected {}", family.arity()),
            )
            .map_err(at);
        }
        if family == DistFamily::MvNormal
            && let Some(factor) = cholesky_factor(&args[1])
        {
            family = DistFamily::MvNormalChol;
            args[1] = factor;
        } else if family == DistFamily::MvNormalChol
            && let Node::Cholesky(cov) = &args[1].node
        {
            family = DistFamily::MvNormal;
            args[1] = (**cov).clone();
        } else if family == DistFamily::MvStudentT
            && let Some(factor) = cholesky_factor(&args[2])
        {
            family = DistFamily::MvStudentTChol;
            args[2] = factor;
        } else if family == DistFamily::MvStudentTChol
            && let Node::Cholesky(cov) = &args[2].node
        {
            family = DistFamily::MvStudentT;
            args[2] = (**cov).clone();
        }

        if matches!(family, DistFamily::MvNormal | DistFamily::MvNormalPrec)
            && !args[1].is_symmetric()
        {
            return refuse(format!("covariance of {raw_dist}"), NOT_SYMMETRIC).map_err(at);
        }

        if family == DistFamily::MvNormalChol
            && args[1].depends_on_param()
            && args[1].ty.tri != Tri::Cholesky
        {
            return refuse(
                format!("factor of {raw_dist}"),
                "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
            )
            .map_err(at);
        }

        if matches!(family, DistFamily::MvStudentT | DistFamily::MvStudentTChol)
            && !args[0].is_valid_scale(self.scope.need)
        {
            return refuse(
                format!("{raw_dist} with a possibly invalid degrees of freedom"),
                "Stan rejects `nu <= 0`; declare it with `<lower=0>`",
            )
            .map_err(at);
        }

        if family == DistFamily::MvStudentT && !args[2].is_symmetric() {
            return refuse(format!("covariance of {raw_dist}"), NOT_SYMMETRIC).map_err(at);
        }

        if family == DistFamily::MvStudentTChol
            && args[2].depends_on_param()
            && args[2].ty.tri != Tri::Cholesky
        {
            return refuse(
                format!("factor of {raw_dist}"),
                "Stan rejects a factor with entries above the diagonal or a diagonal that is not positive; use a Cholesky factor parameter, `cholesky_decompose`, or one of them scaled by `<lower=0>` values",
            )
            .map_err(at);
        }

        let (mut target, target_slices) = target_raw.unwrap_slices();
        if target.any(&|n| matches!(n, Node::Slice { .. })) {
            return refuse(
                "nested slice in expression",
                "a slice with non-static bounds cannot be nested inside the LHS of a sampling/target statement; write an explicit loop or declare the slice length as data",
            )
            .map_err(at);
        }
        // Unroll sampling / target density over a 1D literal or index-literal subset
        // (e.g. `theta[{1, 3}] ~ normal(1, 0.5)` or `[a, b]' ~ normal(0, 1)`).
        if let Node::VecLit(elems) = &target.node
            && family.event_rank() == 0
            && elems.iter().all(|e| e.ty.is_scalar())
            && matches!(role, Role::Sample(None) | Role::Target { .. })
        {
            let elems = elems.clone();
            let weight = match &role {
                Role::Target {
                    modifier: TargetMod::Weight(w),
                    ..
                } => Some(w.clone()),
                _ => None,
            };
            if target.depends_on_param() {
                let mut total: Option<Expr> = None;
                for (i, elem) in elems.into_iter().enumerate() {
                    let elem_args = args
                        .iter()
                        .map(|a| {
                            if a.ty.is_scalar() {
                                Ok(a.clone())
                            } else {
                                a.clone()
                                    .at(0, Expr::int(i64::try_from(i + 1).expect("i+1")))
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(at)?;
                    let allow_support_guard = self.target_param(&elem).is_some();
                    let lp = crate::functions::lpdf(
                        dist,
                        elem,
                        elem_args,
                        self.scope.need,
                        allow_support_guard,
                    )
                    .map_err(at)?;
                    total = Some(match total {
                        Some(acc) => Expr::bin(BinOp::Add, acc, lp).map_err(at)?,
                        None => lp,
                    });
                }
                let mut lp_expr = total.expect("non-empty literal");
                if let Some(w) = weight {
                    lp_expr = Expr::bin(BinOp::Mul, w, lp_expr).map_err(at)?;
                }
                let lp_expr = lp_expr.lift_comps().map_err(at)?;
                let lp_expr = match self.active_guard().map_err(at)? {
                    Some(guard) => {
                        Expr::map("select", vec![guard, lp_expr, Expr::real(0.0)]).map_err(at)?
                    }
                    None => lp_expr,
                };
                self.facts.check(&lp_expr, &self.scope.dims).map_err(at)?;
                return Ok(vec![self.leaf(
                    Vec::new(),
                    LeafKind::Potential(lp_expr),
                    line,
                )]);
            }
            let mut leaves = Vec::with_capacity(elems.len());
            for (i, elem) in elems.into_iter().enumerate() {
                let elem_args = args
                    .iter()
                    .map(|a| {
                        let v = if a.ty.is_scalar() {
                            a.clone()
                        } else {
                            a.clone()
                                .at(0, Expr::int(i64::try_from(i + 1).expect("i+1")))?
                        };
                        v.lift_comps()
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(at)?;
                let modifier = match &weight {
                    Some(w) => Modifier::Weight(w.clone()),
                    None => Modifier::None,
                };
                let density = Density {
                    family,
                    args: elem_args,
                    mi: None,
                    modifier,
                };
                leaves.push(self.observe(elem, density, Vec::new(), line)?);
            }
            return Ok(leaves);
        }
        // Exact location-family residual rewrite: `err = y - loc` (data `y`) with `err ~ d(m, ...)`
        // has identical density to `observe y ~ d(loc + m, ...)`.
        if matches!(role, Role::Sample(None))
            && let Node::Var { name, .. } = &target.node
            && let Some((data_y, loc_expr)) = self.residuals.get(name).cloned()
            && let Some(loc_idx) = match family {
                DistFamily::Normal | DistFamily::Cauchy | DistFamily::Laplace => Some(0),
                DistFamily::StudentT => Some(1),
                _ => None,
            }
            && let Some(old_loc) = args.get(loc_idx).cloned()
        {
            target = data_y;
            args[loc_idx] = if old_loc.is_literal(0.0) {
                loc_expr
            } else {
                Expr::bin(BinOp::Add, loc_expr, old_loc).map_err(at)?
            };
        }
        let param = self.target_param(&target);
        // Intrinsic vectors (and rectangular Cholesky factors with distinct row/col dims) are
        // declared whole; `.num` broadcasts a scalar family over them.
        let intrinsic_rank = param
            .as_ref()
            .filter(|p| match &p.support {
                Support::Simplex(_)
                | Support::Ordered(_)
                | Support::PositiveOrdered(_)
                | Support::ZeroSum(_)
                | Support::UnitVector(_) => target.ty.dims().last() == p.ty.dims().last(),
                Support::CholeskyCov(r, c) if r != c => {
                    let td = target.ty.dims();
                    let pd = p.ty.dims();
                    td.len() >= 2 && pd.len() >= 2 && td[td.len() - 2..] == pd[pd.len() - 2..]
                }
                _ => false,
            })
            .map_or(0, |p| p.support.intrinsic_rank());
        let event = family.event_rank().max(intrinsic_rank);
        let Some(batch) = target.ty.rank().checked_sub(event) else {
            return refuse(
                format!("scalar outcome of {raw_dist}"),
                "this distribution needs a vector or matrix outcome",
            )
            .map_err(at);
        };
        let new = self.batch_frames(&target.ty.dims()[..batch], line)?;
        let batch_plates = plates(&new);
        let slice_cond = slice_mask(&target_slices, &batch_plates).map_err(at)?;
        let target_flat_order = target.ty.flat_order();
        let event_dims = target.ty.dims().split_off(batch);
        let target = target.at_plates(&batch_plates).map_err(at)?;
        let mut drawn = Vec::with_capacity(args.len());
        for (index, arg) in args.into_iter().enumerate() {
            let rank = dists::arg_rank(family, index);
            let (arg_base, arg_slices) = arg.unwrap_slices();
            if arg_base.any(&|n| matches!(n, Node::Slice { .. })) {
                return refuse(
                    "nested slice in expression",
                    "a slice with non-static bounds cannot be nested inside a distribution argument; write an explicit loop or declare the slice length as data",
                )
                .map_err(at);
            }
            let arg = if arg_base.ty.rank() == rank {
                if !arg_slices.is_empty() {
                    return refuse(
                        "index range on event axis",
                        "a slice on a multivariate event axis requires a static or declared dimension",
                    )
                    .map_err(at);
                }
                arg_base
            } else if arg_base.ty.rank() == rank + batch {
                if target_flat_order != arg_base.ty.flat_order() {
                    return refuse(
                        format!("shape of argument {} of {raw_dist}", index + 1),
                        "flattened arguments must match the outcome's flatten order (`to_vector` of a matrix is column-major while `to_vector` of an array of vectors is row-major)",
                    )
                    .map_err(at);
                }
                if arg_slices.is_empty() && target_slices.is_empty() {
                    arg_base.at_plates(&batch_plates).map_err(at)?
                } else {
                    index_sliced_arg(
                        arg_base,
                        &arg_slices,
                        &target_slices,
                        &batch_plates,
                        &self.scope.dims,
                    )
                    .map_err(at)?
                }
            } else {
                return refuse(
                    format!("shape of argument {} of {raw_dist}", index + 1),
                    "arguments must be scalar or match the outcome",
                )
                .map_err(at);
            };
            if family.event_rank() > 0 && arg.ty.dims().iter().any(|d| !event_dims.contains(d)) {
                return refuse(
                    format!("size of argument {} of {raw_dist}", index + 1),
                    "it must have the size of the outcome; use one size variable for both",
                )
                .map_err(at);
            }
            let arg = arg.lift_comps().map_err(at)?;
            let arg = if !arg_slices.is_empty()
                && let Some(cond) = &slice_cond
            {
                let dummy = safe_sliced_dist_arg(family, index, raw_dist, &arg).map_err(at)?;
                Expr::map("select", vec![cond.clone(), arg, dummy]).map_err(at)?
            } else {
                arg
            };
            drawn.push(arg);
        }

        let (is_target_role, paired_half_norm) = match &role {
            Role::Target {
                paired_half_norm, ..
            } => (true, *paired_half_norm),
            _ => (false, false),
        };
        let modifier = match role {
            Role::Target {
                modifier: TargetMod::Trunc(bounds),
                ..
            } => {
                let (lo, hi) = *bounds;
                Modifier::Trunc(lo, hi)
            }
            Role::Target {
                modifier: TargetMod::Weight(weight),
                ..
            } => Modifier::Weight(weight),
            Role::Target {
                modifier: TargetMod::None,
                ..
            }
            | Role::Sample(None) => Modifier::None,
            Role::Sample(Some(trunc)) => {
                let mut bound = |bound: &Option<StanExpr>| -> Res<Option<Expr>> {
                    let Some(expr) = bound else {
                        return Ok(None);
                    };
                    let value = self.scope.expr(expr, line)?;
                    let value = value.at_plates(&batch_plates).map_err(at)?;
                    if value.ty.is_scalar() {
                        return Ok(Some(value));
                    }
                    refuse("vector truncation bound", "each bound must be a scalar").map_err(at)
                };
                let (lower, upper) = (bound(&trunc.lower)?, bound(&trunc.upper)?);
                if lower.is_none() && upper.is_none() {
                    Modifier::None
                } else {
                    Modifier::Trunc(lower, upper)
                }
            }
            Role::AtMost | Role::AtLeast => {
                if !(dists::has_cdf(family)
                    || (family == DistFamily::Wiener && matches!(role, Role::AtLeast)))
                {
                    return refuse(
                        format!("{raw_dist} CDF that depends on parameters"),
                        CDF_FAMILIES,
                    )
                    .map_err(at);
                }
                if matches!(role, Role::AtMost) {
                    Modifier::Cens(None, Some(target.clone()))
                } else {
                    Modifier::Cens(Some(target.clone()), None)
                }
            }
        };
        let mut density = Density {
            family,
            args: drawn,
            mi: None,
            modifier,
        };

        if let Some(ref param) = param
            && slice_cond.is_none()
            && !matches!(density.modifier, Modifier::Cens(..))
            && (self.if_guards.is_empty()
                || (!self.declared.contains(&param.name)
                    && !self.unconditional_prior_params.contains(&param.name)
                    && matches!(param.support, Support::Real)
                    && matches!(density.modifier, Modifier::None)
                    && self.loops.is_empty()))
        {
            let is_intrinsic_param = param.support.intrinsic_rank() > 0;
            let subs: &[Option<Expr>] = match &target.node {
                Node::Index { subs, .. } => subs,
                _ => &[],
            };
            let mut indexed_vars = BTreeSet::new();
            let leading = subs.iter().take_while(|s| s.is_some()).count();
            let plain_plate_index = subs[..leading].iter().flatten().all(|s| match &s.node {
                Node::Plate(p) => indexed_vars.insert(p.var.clone()),
                _ => false,
            }) && !subs[leading..].iter().any(Option::is_some);
            if plain_plate_index || is_intrinsic_param {
                if let Some(guard) = self.active_guard().map_err(at)? {
                    let skip = guard.simplify_not();
                    density.mi = Some(combine_mi(density.mi, skip).map_err(at)?);
                }
                let mut leaf = self.latent(param, target, density, paired_half_norm, line)?;
                leaf.frames.extend(new);
                return Ok(vec![leaf]);
            }
        }
        if target.depends_on_param() {
            let slice_prior = if self.if_guards.is_empty()
                && self.loops.is_empty()
                && slice_cond.is_none()
                && matches!(density.modifier, Modifier::None)
                && density.family == DistFamily::Normal
                && density.args.len() == 2
                && density.args[0].is_literal(0.0)
                && density.args[1].is_literal(1.0)
                && let Some(ref p) = param
                && matches!(p.support, Support::Real)
                && p.ty.dims().len() == 2
                && p.ty.dims()[0] != p.ty.dims()[1]
                && let Node::Index { base, subs } = &target.node
                && matches!(&base.node, Node::Var { name, kind: VarKind::Param, .. } if name == &p.name)
                && subs.len() == 2
                && let Some(idx0) = subs[0].as_ref().and_then(Expr::const_int)
                && let Ok(slice_1based) = usize::try_from(idx0)
                && slice_1based >= 1
                && let Some(Some(Node::Plate(pl))) = subs[1].as_ref().map(|e| Some(&e.node))
                && new.len() == 1
                && new[0].plate == *pl
                && pl.dim == p.ty.dims()[1]
            {
                Some((p.name.clone(), slice_1based))
            } else {
                None
            };
            let allow_support_guard = param.is_some();
            if matches!(density.modifier, Modifier::None | Modifier::Weight(_))
                && let Ok(mut lp_expr) = crate::functions::lpdf(
                    dist,
                    target.clone(),
                    density.args.clone(),
                    self.scope.need,
                    allow_support_guard,
                )
            {
                if !is_target_role {
                    self.warnings.push(format!(
                        "Line {line}: sampling statement on a transformed or indexed parameter is emitted as `potential(...) += ...` (exact Stan density without Jacobian adjustment)."
                    ));
                }
                if let Modifier::Weight(w) = density.modifier {
                    lp_expr = Expr::bin(BinOp::Mul, w, lp_expr).map_err(at)?;
                }
                if let Some(cond) = slice_cond {
                    lp_expr =
                        Expr::map("select", vec![cond, lp_expr, Expr::real(0.0)]).map_err(at)?;
                }
                if let Some(guard) = self.active_guard().map_err(at)? {
                    lp_expr =
                        Expr::map("select", vec![guard, lp_expr, Expr::real(0.0)]).map_err(at)?;
                }
                self.facts.check(&lp_expr, &self.scope.dims).map_err(at)?;
                let mut leaf = self.leaf(new, LeafKind::Potential(lp_expr), line);
                leaf.slice_prior = slice_prior;
                return Ok(vec![leaf]);
            }
            return refuse(
                "sampling statement on a transformed parameter",
                "`.num` declares parameters with `~`; put the prior on the parameter itself, or add the log density with `target +=`",
            )
            .map_err(at);
        }
        if let Some(cond) = slice_cond {
            let mut density = density;
            let active_w = match density.modifier {
                Modifier::None => Expr::real(1.0),
                Modifier::Weight(w) => w,
                _ => {
                    return refuse(
                        "truncated or censored slice",
                        "pass the sliced subset as its own data array when combining with truncation or censoring",
                    )
                    .map_err(at);
                }
            };
            density.modifier = Modifier::Weight(
                Expr::map("select", vec![cond.clone(), active_w, Expr::real(0.0)]).map_err(at)?,
            );
            let safe_target =
                safe_sliced_observe_value(target, density.family, &density.args, cond)
                    .map_err(at)?;
            return self
                .observe(safe_target, density, new, line)
                .map(|l| vec![l]);
        }
        self.observe(target, density, new, line).map(|l| vec![l])
    }

    /// The parameter a sampling statement declares, if its target is one (including indexed
    /// elements like `b[1]` or nested `lscale[1][1]`).
    fn target_param(&self, target: &Expr) -> Option<Param> {
        let mut node = &target.node;
        loop {
            match node {
                Node::Flat(inner) | Node::Transpose(inner) => node = &inner.node,
                Node::Index { base, .. } => node = &base.node,
                Node::Var {
                    name,
                    kind: VarKind::Param,
                    ..
                } => return self.params.iter().find(|p| p.name == *name).cloned(),
                _ => return None,
            }
        }
    }

    pub(super) fn latent(
        &mut self,
        param: &Param,
        target: Expr,
        mut density: Density,
        paired_half_norm: bool,
        line: usize,
    ) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        let name = &param.name;
        // An implicit prior arrives as the whole variable.
        let whole = param.support.intrinsic_rank();
        let event = density.family.event_rank().max(whole);
        let (target, implicit) = if matches!(target.node, Node::Var { .. }) {
            let batch = target.ty.rank().saturating_sub(event);
            let frames = self.batch_frames(&target.ty.dims()[..batch], line)?;
            let batch_plates = plates(&frames);
            for (idx, arg) in density.args.iter_mut().enumerate() {
                let rank = dists::arg_rank(density.family, idx);
                if arg.ty.rank() == rank + batch && !batch_plates.is_empty() {
                    let moved = std::mem::replace(arg, Expr::int(0));
                    *arg = moved.at_plates(&batch_plates).map_err(at)?;
                }
            }
            (target.at_plates(&batch_plates).map_err(at)?, frames)
        } else {
            (target, Vec::new())
        };

        if matches!(target.node, Node::Transpose(_)) {
            return refuse(
                format!("transposed parameter {name} in sampling statement"),
                "put the prior on the parameter directly without transposing",
            )
            .map_err(at);
        }
        if !self.declared.insert(name.clone()) {
            return refuse(
                format!("second sampling statement for {name}"),
                "`.num` declares each parameter once; combine the priors, or write the log density of one as a formula in `target +=`",
            )
            .map_err(at);
        }
        // Only loop variables, each once, may index a declaration.
        let subs: &[Option<Expr>] = match &target.node {
            Node::Index { subs, .. } => subs,
            _ => &[],
        };
        let mut indexed = BTreeSet::new();
        let leading = subs.iter().take_while(|s| s.is_some()).count();
        let plain = subs[..leading].iter().flatten().all(|s| match &s.node {
            Node::Plate(p) => indexed.insert(p.var.clone()),
            _ => false,
        });
        let loops_used = self.loops.iter().all(|f| indexed.contains(&f.plate.var));
        if !plain || subs[leading..].iter().any(Option::is_some) {
            return refuse(
                format!("prior on selected elements of {name}"),
                "give the whole parameter one vectorized prior, or declare the elements as separate parameters",
            )
            .map_err(at);
        }
        if !loops_used {
            return refuse(
                format!("prior on {name} repeated by a loop"),
                "move the statement out of the loop",
            )
            .map_err(at);
        }

        let whole = param.support.intrinsic_rank();
        if leading + whole > param.ty.rank() {
            return refuse(
                format!("prior on single elements of {name}"),
                "`.num` declares a constrained vector or matrix as a whole; give it one distribution",
            )
            .map_err(at);
        }

        let target_plates: Vec<Plate> = subs[..leading]
            .iter()
            .flatten()
            .filter_map(|s| match &s.node {
                Node::Plate(p) => Some(p.clone()),
                _ => None,
            })
            .collect();
        let support = param.support.at_plates(&target_plates).map_err(at)?;
        self.fold_half(param, &mut density, paired_half_norm, line)?;
        Self::check_truncation(&density).map_err(at)?;
        self.facts.check(&target, &self.scope.dims).map_err(at)?;
        for expr in density.exprs() {
            self.facts.check(expr, &self.scope.dims).map_err(at)?;
        }
        self.facts.dims.extend(param.ty.dims());
        let kind = LeafKind::Latent {
            name: name.clone(),
            target,
            support: Box::new(support),
            density: Some(density),
        };
        Ok(self.leaf(implicit, kind, line))
    }

    /// Truncation divides by a CDF difference, which `.num` must be able to
    /// evaluate exactly like Stan.
    fn check_truncation(density: &Density) -> Result<(), Refusal> {
        let Modifier::Trunc(lower, upper) = &density.modifier else {
            return Ok(());
        };
        let family = density.family;
        if !dists::has_cdf(family) {
            return refuse(format!("truncated {}", family.as_str()), CDF_FAMILIES);
        }
        let mut bounds = lower.iter().chain(upper);
        if dists::has_nonnegative_cdf(family)
            && !bounds.all(|b| b.is_valid_nonnegative(Need::EveryDraw))
        {
            return refuse(
                format!(
                    "truncated {} with a bound that may be negative",
                    family.as_str()
                ),
                "Stan rejects a negative bound here; declare the parameters in it with `<lower=0>`",
            );
        }
        Ok(())
    }

    /// A zero-centered symmetric prior on a positive parameter is the
    /// normalized half distribution, with or without an explicit `T[0, ]`.
    fn fold_half(
        &mut self,
        param: &Param,
        density: &mut Density,
        paired_half_norm: bool,
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        if density.mi.is_some() {
            return Ok(());
        }
        let from_explicit_trunc = matches!(density.modifier, Modifier::Trunc(..));
        let weight_expr = match &density.modifier {
            Modifier::None => None,
            // The half density adds `w * log(2)`, a constant only for a fixed `w`.
            Modifier::Weight(w) if !w.depends_on_param() => Some(w.clone()),
            Modifier::Trunc(Some(lo), None) if lo.is_literal(0.0) => None,
            _ => return Ok(()),
        };
        let (location, canon_dist, family) = match density.family {
            DistFamily::Normal => (0, "normal", DistFamily::HalfNormal),
            DistFamily::Cauchy => (0, "cauchy", DistFamily::HalfCauchy),
            DistFamily::StudentT => (1, "student_t", DistFamily::HalfStudentT),
            _ => return Ok(()),
        };
        if !matches!(param.support, Support::Positive) || !density.args[location].is_literal(0.0) {
            return Ok(());
        }
        let orig_args = density.args.clone();
        let active_guard = self.active_guard().map_err(at)?;
        let loop_independent = orig_args
            .iter()
            .all(|a| !a.any(&|n| matches!(n, Node::Plate(_))))
            && weight_expr
                .as_ref()
                .is_none_or(|w| !w.any(&|n| matches!(n, Node::Plate(_))));
        if !paired_half_norm && !from_explicit_trunc && loop_independent {
            // If an earlier standalone `- k * d_lccdf(0 | [nu,] 0, s)` already emitted `+k * ln(2)`
            // (in the same loop nest or at outer scope before a loop-split prior), skip folding
            // into `half_*` so `ln(2)` is never double-counted.
            if let Some(pos) = self.standalone_zero_sym_norms.iter().position(|n| {
                n.dist == canon_dist
                    && exprs_semantically_eq(&n.args, &orig_args)
                    && n.accumulator == self.active_accumulator
                    && n.guard == active_guard
                    && (n.loops == self.loops || n.loops.is_empty())
            }) {
                self.standalone_zero_sym_norms.remove(pos);
                return Ok(());
            }
        }
        let (before, after) = match family {
            DistFamily::HalfNormal => ("normal(0, ...)", "half_normal(...)"),
            DistFamily::HalfCauchy => ("cauchy(0, ...)", "half_cauchy(...)"),
            _ => ("student_t(nu, 0, s)", "half_student_t(nu, s)"),
        };
        self.warnings.push(format!(
            "Line {line}: `{}` has `<lower=0>` with `{before}`; emitted as `{after}`.",
            param.name
        ));
        density.args.remove(location);
        density.family = family;
        if matches!(density.modifier, Modifier::Trunc(..)) {
            density.modifier = Modifier::None;
        }
        if !paired_half_norm && !from_explicit_trunc && loop_independent {
            let total_dims = param.ty.dims();
            let mut unlooped_dims = total_dims.clone();
            for frame in &self.loops {
                if let Some(pos) = unlooped_dims.iter().position(|d| *d == frame.plate.dim) {
                    unlooped_dims.remove(pos);
                }
            }
            let total_base = elem_count_expr(&total_dims).map_err(at)?;
            let per_iter_base = elem_count_expr(&unlooped_dims).map_err(at)?;
            let total_weight_times_count = match &weight_expr {
                Some(w) => Expr::bin(BinOp::Mul, w.clone(), total_base).map_err(at)?,
                None => total_base,
            };
            let per_iter_weight_times_count = match weight_expr {
                Some(w) => Expr::bin(BinOp::Mul, w, per_iter_base).map_err(at)?,
                None => per_iter_base,
            };
            self.unconsumed_half_folds.push(HalfFoldCredit {
                dist: canon_dist,
                args: orig_args,
                per_iter_weight_times_count,
                total_weight_times_count,
                loops: self.loops.clone(),
                accumulator: self.active_accumulator.clone(),
                guard: active_guard,
            });
        }
        Ok(())
    }

    fn observe(
        &mut self,
        mut value: Expr,
        mut density: Density,
        new: Vec<Frame>,
        line: usize,
    ) -> Res<Leaf> {
        let at = |r: Refusal| r.at(line);
        if let Some(guard) = self.active_guard().map_err(at)? {
            let skip = guard.simplify_not();
            density.mi = Some(combine_mi(density.mi, skip).map_err(at)?);
        }
        let mut frames = self.loops.iter().chain(&new);
        if let Some(unused) = frames.find(|f| !value.mentions(&f.plate.var)) {
            return refuse(
                format!("likelihood repeated over {}", unused.plate.var),
                "each `.num` plate must index the observed value; move the statement out of the loop, or give the value one entry per iteration",
            )
            .map_err(at);
        }
        Self::check_truncation(&density).map_err(at)?;
        for expr in density.exprs() {
            self.facts.check(expr, &self.scope.dims).map_err(at)?;
        }
        let category = match dists::category(density.family) {
            None => None,
            Some(Category::Nominal) => density.args[0].ty.dims().pop(),
            Some(Category::Ordinal) => {
                let declared = data_name(&value).and_then(|n| self.category_dims.get(n).cloned());
                if declared.is_none() {
                    value = Expr::bin(BinOp::Sub, value, Expr::int(1)).map_err(at)?;
                }
                declared
            }
        };
        match &category {
            Some(dim) => self
                .facts
                .check_category(&value, dim, &self.scope.dims)
                .map_err(at)?,
            None => self.facts.check(&value, &self.scope.dims).map_err(at)?,
        }
        let kind = LeafKind::Observe {
            value,
            category,
            density,
        };
        Ok(self.leaf(new, kind, line))
    }

    /// Consolidates contiguous 1-based unconditional `std_normal` slice priors
    /// (`z_1[1]`, ..., `z_1[K]`) on an undeclared 2D `Support::Real` parameter `z_1: real[M, N]`
    /// into a single declarative 2D `plate i in M { plate j in N { z_1[i, j] ~ normal(0, 1) } }`.
    ///
    /// Fires when either:
    /// - `M` has static size `K`, OR
    /// - `M` is a data dimension and every reference to `z_1` in the Stan program indexes
    ///   axis 0 by a constant integer literal in `1..=K`, in which case a globally consistency-
    ///   checked data guard `M == K` is emitted.
    pub(super) fn consolidate_slice_priors(
        &mut self,
        program: &StanProgram,
        first_param_leaf: usize,
    ) -> Res<()> {
        let candidates: Vec<Param> = self.params.clone();
        for param in candidates {
            if self.declared.contains(&param.name) || !matches!(param.support, Support::Real) {
                continue;
            }
            let dims = param.ty.dims();
            if dims.len() != 2 || dims[0] == dims[1] {
                continue;
            }
            let dim_m = &dims[0];
            let mut matched: Vec<(usize, usize, usize)> = Vec::new();
            for (idx, leaf) in self.leaves.iter().enumerate() {
                if let Some((ref name, slice_1based)) = leaf.slice_prior
                    && name == &param.name
                {
                    matched.push((idx, slice_1based, leaf.line));
                }
            }
            if matched.is_empty() {
                continue;
            }
            let k = matched.len();
            let mut slices: Vec<usize> = matched.iter().map(|&(_, s, _)| s).collect();
            slices.sort_unstable();
            if !slices.iter().enumerate().all(|(i, &s)| s == i + 1) {
                continue;
            }
            let first_line = matched
                .iter()
                .map(|&(_, _, l)| l)
                .min()
                .unwrap_or(param.line);
            let needs_guard = if self.scope.dims.static_size(dim_m) == Some(k) {
                false
            } else if self.scope.dims.is_data_dim(dim_m)
                && param_axis0_indices_within(program, &param.name, k)
            {
                true
            } else {
                continue;
            };
            if needs_guard {
                let k_i64 = i64::try_from(k).expect("slice count fits i64");
                self.infer_const_data_dim_constraint(dim_m, k_i64, first_line)?;
            }

            let remove_indices: BTreeSet<usize> = matched.iter().map(|&(idx, _, _)| idx).collect();
            let mut kept = Vec::with_capacity(self.leaves.len() - remove_indices.len() + 1);
            for (idx, leaf) in std::mem::take(&mut self.leaves).into_iter().enumerate() {
                if !remove_indices.contains(&idx) {
                    kept.push(leaf);
                }
            }
            self.leaves = kept;

            let target = Expr::new(
                Node::Var {
                    name: param.name.clone(),
                    kind: VarKind::Param,
                    range: param.support.range(),
                },
                param.ty.clone(),
            );
            let density = Density {
                family: DistFamily::Normal,
                args: vec![Expr::int(0), Expr::int(1)],
                mi: None,
                modifier: Modifier::None,
            };
            let latent_leaf = self.latent(&param, target, density, false, first_line)?;
            let insert_pos = first_param_leaf.min(self.leaves.len());
            self.leaves.insert(insert_pos, latent_leaf);
        }
        Ok(())
    }
}

/// Builds the conjunction of 1-based inclusive slice masks `(p >= lo && p <= hi)`
/// over `batch_plates` for every sliced batch axis.
fn slice_mask(
    slices: &[crate::expr::SliceBound],
    batch_plates: &[Plate],
) -> Result<Option<Expr>, Refusal> {
    let mut cond: Option<Expr> = None;
    for slice in slices {
        let Some(plate) = batch_plates.get(slice.axis) else {
            return refuse(
                "index range on event axis",
                "a slice on a multivariate event axis requires a static or declared dimension",
            );
        };
        let p = Expr::plate(plate);
        let mut push = |clause: Expr| -> Result<(), Refusal> {
            cond = Some(match cond.take() {
                Some(prev) => Expr::bin(BinOp::And, prev, clause)?,
                None => clause,
            });
            Ok(())
        };
        if let Some(lo_expr) = &slice.lo {
            push(Expr::bin(BinOp::Ge, p.clone(), lo_expr.clone())?)?;
        }
        if let Some(hi_expr) = &slice.hi {
            push(Expr::bin(BinOp::Le, p, hi_expr.clone())?)?;
        }
    }
    Ok(cond)
}

/// Indexes a sliced (or unsliced) argument expression in lockstep with a sliced target
/// over `batch_plates`, proving exact equal slice lengths and constant integer shifts.
fn index_sliced_arg(
    base: Expr,
    arg_slices: &[crate::expr::SliceBound],
    target_slices: &[crate::expr::SliceBound],
    batch_plates: &[Plate],
    dims: &DimTable,
) -> Result<Expr, Refusal> {
    let one = crate::dims::LinearForm::constant(1);
    let mut cur = base;
    for (axis, plate) in batch_plates.iter().enumerate() {
        let arg_slice = arg_slices.iter().find(|s| s.axis == axis);
        let tgt_slice = target_slices.iter().find(|s| s.axis == axis);
        if arg_slice.is_none() && tgt_slice.is_none() {
            cur = cur.at(0, Expr::plate(plate))?;
            continue;
        }
        let arg_dims = cur.ty.dims();
        let Some(arg_dim) = arg_dims.first() else {
            return refuse(
                "mismatched slice rank",
                "argument has fewer batch axes than target",
            );
        };
        if arg_dim != &plate.dim {
            return refuse(
                "mismatched slice dimensions",
                format!(
                    "sliced argument over `{arg_dim}` cannot be aligned with sliced target over `{}` without a shared dimension",
                    plate.dim
                ),
            );
        }
        let Some(orig_dim_form) = dims.dim_form(&plate.dim) else {
            return refuse(
                "unverified slice alignment",
                "slice bounds must have exact affine forms over declared dimensions",
            );
        };
        let bound_forms = |slice: Option<&crate::expr::SliceBound>| {
            let lo = match slice {
                Some(s) => s.lo_form.clone()?,
                None => one.clone(),
            };
            let hi = match slice {
                Some(s) => s.hi_form.clone()?,
                None => orig_dim_form.clone(),
            };
            Some((lo, hi))
        };
        let (Some((arg_lo, arg_hi)), Some((tgt_lo, tgt_hi))) =
            (bound_forms(arg_slice), bound_forms(tgt_slice))
        else {
            return refuse(
                "non-affine slice bound",
                "aligned slices require affine bounds over integer data and constants",
            );
        };
        let (Some(lo_shift), Some(hi_shift)) = (
            arg_lo.add_scaled(&tgt_lo, -1),
            arg_hi.add_scaled(&tgt_hi, -1),
        ) else {
            return refuse(
                "slice bound overflow",
                "slice offset overflowed integer arithmetic",
            );
        };
        if lo_shift != hi_shift {
            return refuse(
                "mismatched slice lengths",
                "sliced distribution argument and outcome must have provably equal slice lengths",
            );
        }
        let Some(shift) = lo_shift.as_constant() else {
            return refuse(
                "data-dependent slice offset",
                "cannot align slices with a non-constant shift between their start bounds; write an explicit loop or pass aligned slices",
            );
        };
        let idx = match shift.cmp(&0) {
            std::cmp::Ordering::Equal => Expr::plate(plate),
            std::cmp::Ordering::Greater => {
                Expr::bin(BinOp::Add, Expr::plate(plate), Expr::int(shift))?
            }
            std::cmp::Ordering::Less => {
                if tgt_lo.as_constant().is_none_or(|v| v + shift < 1) {
                    return refuse(
                        "data-dependent shifted slice",
                        "a negatively shifted slice requires a constant lower bound large enough to prove non-negative indices",
                    );
                }
                Expr::bin(
                    BinOp::Sub,
                    Expr::plate(plate),
                    Expr::int(shift.saturating_neg()),
                )?
            }
        };
        cur = cur.at(0, idx)?;
    }
    Ok(cur)
}

/// Returns a domain-valid dummy value for a masked-out sliced distribution argument.
///
/// Outside a slice mask, `.num` still evaluates the distribution kernel before multiplying
/// its log-density by `0.0`, so any parameter position with restricted support (positive
/// scales/rates/shapes, unit-interval probabilities, non-negative trial counts) must receive
/// an in-support dummy rather than `0.0`. Families with coupled or non-scalar argument
/// constraints are refused cleanly.
fn safe_sliced_dist_arg(
    family: DistFamily,
    index: usize,
    raw_dist: &str,
    arg: &Expr,
) -> Result<Expr, Refusal> {
    if !arg.ty.is_scalar() {
        return refuse(
            format!("sliced vector/matrix argument {} of {raw_dist}", index + 1),
            "write an explicit loop or pass the sliced subset as its own data array",
        );
    }
    let dummy = match (family, index) {
        // Unconstrained location, logit, log-rate, or skewness arguments.
        (
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::LogNormal
            | DistFamily::ExGaussian
            | DistFamily::VonMises
            | DistFamily::BernoulliLogit
            | DistFamily::PoissonLog
            | DistFamily::NegBinomial2Log
            | DistFamily::OrderedLogistic
            | DistFamily::OrderedProbit,
            0,
        )
        | (DistFamily::StudentT | DistFamily::BinomialLogit, 1)
        | (DistFamily::SkewNormal, 0 | 2) => Expr::real(0.0),
        // Strictly positive scale, rate, shape, degrees-of-freedom, concentration, or dispersion.
        (
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::LogNormal
            | DistFamily::BetaProportion
            | DistFamily::SkewNormal
            | DistFamily::VonMises
            | DistFamily::NegBinomial2Log
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::HurdlePoisson,
            1,
        )
        | (
            DistFamily::ExGaussian
            | DistFamily::BetaBinomial
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdleNegBinomial,
            1 | 2,
        )
        | (DistFamily::StudentT, 0 | 2)
        | (DistFamily::Exponential | DistFamily::Poisson | DistFamily::LkjCorrChol, 0)
        | (
            DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Beta
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Pareto
            | DistFamily::ScaledInvChiSquare
            | DistFamily::NegBinomial2,
            0 | 1,
        ) => Expr::real(1.0),
        // Open unit-interval probability `(0, 1)`.
        (
            DistFamily::Bernoulli
            | DistFamily::BetaProportion
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial,
            0,
        )
        | (DistFamily::Binomial, 1) => Expr::real(0.5),
        // Non-negative integer trial count `n >= 0` (compatible with `x = 0` dummy).
        (DistFamily::Binomial | DistFamily::BinomialLogit | DistFamily::BetaBinomial, 0) => {
            if arg.ty.scalar == Scalar::Int {
                Expr::int(1)
            } else {
                Expr::real(1.0)
            }
        }
        _ => {
            return refuse(
                format!("sliced argument {} of {raw_dist}", index + 1),
                "write an explicit loop or pass the sliced subset as its own data array",
            );
        }
    };
    Ok(dummy)
}

/// Guards masked-out observed data values against domain faults for restricted-support families.
fn safe_sliced_observe_value(
    value: Expr,
    family: DistFamily,
    args: &[Expr],
    cond: Expr,
) -> Result<Expr, Refusal> {
    let safe_dummy = match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::Laplace
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::StudentT
        | DistFamily::SkewNormal
        | DistFamily::ExGaussian
        | DistFamily::VonMises
        | DistFamily::MvNormal
        | DistFamily::MvNormalChol
        | DistFamily::MvNormalPrec
        | DistFamily::MvStudentT
        | DistFamily::MvStudentTChol => return Ok(value),
        DistFamily::Beta | DistFamily::BetaProportion => Expr::real(0.5),
        DistFamily::LogNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::Weibull
        | DistFamily::Frechet
        | DistFamily::ScaledInvChiSquare => Expr::real(1.0),
        DistFamily::Pareto => {
            if args.len() != 2 || args[0].depends_on_param() {
                return refuse(
                    "sliced pareto observation with parameter scale",
                    "cannot guard masked-out observations against a parameter-dependent Pareto lower bound; pass the sliced subset as its own data array",
                );
            }
            Expr::bin(BinOp::Add, args[0].clone(), Expr::real(1.0))?
        }
        DistFamily::Bernoulli
        | DistFamily::BernoulliLogit
        | DistFamily::Binomial
        | DistFamily::BinomialLogit
        | DistFamily::BetaBinomial
        | DistFamily::Poisson
        | DistFamily::PoissonLog
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log
        | DistFamily::ZeroInflatedPoisson
        | DistFamily::ZeroInflatedNegBinomial
        | DistFamily::HurdlePoisson
        | DistFamily::HurdleNegBinomial => Expr::int(0),
        DistFamily::Uniform => {
            if args.len() != 2 || args[0].depends_on_param() || args[1].depends_on_param() {
                return refuse(
                    "sliced uniform observation with parameter bounds",
                    "cannot guard masked-out observations against parameter-dependent uniform bounds; pass the sliced subset as its own data array",
                );
            }
            let span = Expr::bin(BinOp::Sub, args[1].clone(), args[0].clone())?;
            let half = Expr::bin(BinOp::Mul, Expr::real(0.5), span)?;
            Expr::bin(BinOp::Add, args[0].clone(), half)?
        }
        DistFamily::Wiener => {
            if args.len() != 4 || args[1].depends_on_param() {
                return refuse(
                    "sliced wiener observation with parameter non-decision time",
                    "cannot guard masked-out observations against a parameter-dependent Wiener non-decision time; pass the sliced subset as its own data array",
                );
            }
            Expr::bin(BinOp::Add, args[1].clone(), Expr::real(1.0))?
        }
        _ => {
            return refuse(
                format!("sliced outcome of {}", family.as_str()),
                "pass the sliced subset as its own data array",
            );
        }
    };
    Expr::map("select", vec![cond, value, safe_dummy])
}

fn repeated_plate(dim: &Dim) -> Refusal {
    Refusal::new(
        format!("two plates over {dim}"),
        "`.num` cannot nest a dimension in itself; use two size variables, even if they are equal",
    )
}

/// `L` when `cov` is `L * L'` or `lower_self_transpose(L)` for a known Cholesky factor.
fn cholesky_factor(cov: &Expr) -> Option<Expr> {
    if let Node::Call("lower_self_transpose", args) = &cov.node
        && let [lhs] = args.as_slice()
        && lhs.ty.tri == Tri::Cholesky
    {
        return Some(lhs.clone());
    }
    if let Node::MatMul { lhs, rhs, .. } = &cov.node
        && let Node::Transpose(inner) = &rhs.node
        && inner == lhs
        && lhs.ty.tri == Tri::Cholesky
    {
        return Some((**lhs).clone());
    }
    None
}

fn data_name(expr: &Expr) -> Option<&str> {
    match &expr.node {
        Node::Var {
            name,
            kind: VarKind::Data | VarKind::IntData,
            ..
        } => Some(name),
        Node::Index { base, .. } => data_name(base),
        _ => None,
    }
}

fn combine_mi(existing: Option<Expr>, skip: Expr) -> Result<Expr, Refusal> {
    match existing {
        Some(prev) => Expr::bin(BinOp::Or, prev, skip),
        None => Ok(skip),
    }
}

fn k_matches_elem_count(k: &Expr, target_dims: &[Dim], dims: &DimTable) -> bool {
    match target_dims {
        [] => k.is_literal(1.0),
        [d] => {
            matches!(&k.node, Node::DimSize(kd) if kd == d)
                || dims
                    .static_size(d)
                    .zip(k.const_int().and_then(|v| usize::try_from(v).ok()))
                    .is_some_and(|(s, kv)| s == kv)
        }
        _ => {
            let static_prod = target_dims
                .iter()
                .try_fold(1usize, |acc, d| acc.checked_mul(dims.static_size(d)?));
            static_prod
                .zip(k.const_int().and_then(|v| usize::try_from(v).ok()))
                .is_some_and(|(p, kv)| p == kv)
        }
    }
}

fn elem_count_expr(target_dims: &[Dim]) -> Result<Expr, Refusal> {
    let mut iter = target_dims.iter().cloned().map(Expr::dim_size);
    let Some(first) = iter.next() else {
        return Ok(Expr::int(1));
    };
    iter.try_fold(first, |acc, d| Expr::bin(BinOp::Mul, acc, d))
}

/// Evaluates a compile-time scalar real/int constant expression to `f64`.
fn eval_const_real(expr: &Expr) -> Option<f64> {
    if !expr.ty.is_scalar() {
        return None;
    }
    match &expr.node {
        #[allow(clippy::cast_precision_loss)]
        Node::Int(n) => Some(*n as f64),
        Node::Real(v) => Some(*v),
        Node::Neg(a) => Some(-eval_const_real(a)?),
        Node::Local { def, .. } => eval_const_real(def),
        Node::Bin(op, a, b) => {
            let (x, y) = (eval_const_real(a)?, eval_const_real(b)?);
            let out = match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                BinOp::Pow => x.powf(y),
                _ => return None,
            };
            out.is_finite().then_some(out)
        }
        Node::Map(op, args) if args.len() == 1 => {
            let x = eval_const_real(&args[0])?;
            let out = match *op {
                "sqrt" => x.sqrt(),
                "exp" => x.exp(),
                "log" => x.ln(),
                "abs" => x.abs(),
                "square" => x * x,
                "inv" => 1.0 / x,
                _ => return None,
            };
            out.is_finite().then_some(out)
        }
        _ => None,
    }
}

/// Splits `a + b - c` into signed terms.
fn split_sum<'a>(expr: &'a StanExpr, negative: bool, out: &mut Vec<(bool, &'a StanExpr)>) {
    match strip_parens(expr) {
        StanExpr::Binary {
            op: op @ (StanBinOp::Add | StanBinOp::Sub),
            lhs,
            rhs,
        } => {
            split_sum(lhs, negative, out);
            split_sum(rhs, negative ^ (*op == StanBinOp::Sub), out);
        }
        StanExpr::Unary {
            op: StanUnOp::Neg,
            expr,
        } => split_sum(expr, !negative, out),
        term => out.push((negative, term)),
    }
}

/// Splits `normal_lpdf` into `normal` and `lpdf`.
fn density_name(name: &str) -> Option<(&str, &str)> {
    name.rsplit_once('_').filter(|(_, suffix)| {
        matches!(
            *suffix,
            "lpdf" | "lpmf" | "lupdf" | "lupmf" | "lcdf" | "lccdf"
        )
    })
}

type WeightedDensity<'a> = (Vec<&'a StanExpr>, &'a str, &'a StanExpr, &'a [StanExpr]);

/// Reads `w₁ * w₂ * d_lpdf(y | ...)` as weights and one density call.
fn split_weight(expr: &StanExpr) -> Option<WeightedDensity<'_>> {
    match strip_parens(expr) {
        StanExpr::DistCall { name, value, args } if density_name(name).is_some() => {
            Some((Vec::new(), name, value, args))
        }
        StanExpr::Binary {
            op: StanBinOp::Mul | StanBinOp::ElMul,
            lhs,
            rhs,
        } => {
            let (mut found, weight) = match (split_weight(lhs), split_weight(rhs)) {
                (Some(found), None) => (found, rhs),
                (None, Some(found)) => (found, lhs),
                _ => return None,
            };
            found.0.push(weight);
            Some(found)
        }
        _ => None,
    }
}

/// Returns `true` iff every occurrence of parameter `name` across `transformed parameters`,
/// `model`, and `generated quantities` is indexed on axis 0 by a constant integer literal in
/// `1..=max_k` (never referenced whole or indexed outside `1..=max_k`).
fn param_axis0_indices_within(program: &StanProgram, name: &str, max_k: usize) -> bool {
    let max_i64 = i64::try_from(max_k).unwrap_or(i64::MAX);
    let check_block = |stmts: &[StanStmt]| {
        stmts
            .iter()
            .all(|s| stmt_axis0_indices_within(s, name, max_i64))
    };
    check_block(&program.transformed_parameters)
        && check_block(&program.model)
        && check_block(&program.generated_quantities)
}

fn stmt_axis0_indices_within(stmt: &StanStmt, name: &str, max_k: i64) -> bool {
    let check_idx = |i: &StanIndex| index_axis0_indices_within(i, name, max_k);
    match stmt {
        StanStmt::Decl(d) => d
            .init
            .as_ref()
            .is_none_or(|e| expr_axis0_indices_within(e, name, max_k)),
        StanStmt::Assign {
            target,
            indices,
            value,
            ..
        }
        | StanStmt::IndexPlusEq {
            target,
            indices,
            value,
            ..
        } => {
            target != name
                && indices.iter().all(check_idx)
                && expr_axis0_indices_within(value, name, max_k)
        }
        StanStmt::Sample {
            target,
            args,
            trunc,
            ..
        } => {
            expr_axis0_indices_within(target, name, max_k)
                && args
                    .iter()
                    .all(|a| expr_axis0_indices_within(a, name, max_k))
                && trunc.as_ref().is_none_or(|t| {
                    t.lower
                        .as_ref()
                        .is_none_or(|e| expr_axis0_indices_within(e, name, max_k))
                        && t.upper
                            .as_ref()
                            .is_none_or(|e| expr_axis0_indices_within(e, name, max_k))
                })
        }
        StanStmt::CheckGrainsize { expr, .. }
        | StanStmt::TargetPlusEq { expr, .. }
        | StanStmt::Return { expr, .. } => expr_axis0_indices_within(expr, name, max_k),
        StanStmt::VarPlusEq {
            name: var, expr, ..
        } => var != name && expr_axis0_indices_within(expr, name, max_k),
        StanStmt::For {
            start, end, body, ..
        } => {
            expr_axis0_indices_within(start, name, max_k)
                && expr_axis0_indices_within(end, name, max_k)
                && body
                    .iter()
                    .all(|s| stmt_axis0_indices_within(s, name, max_k))
        }
        StanStmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            expr_axis0_indices_within(cond, name, max_k)
                && then_body
                    .iter()
                    .all(|s| stmt_axis0_indices_within(s, name, max_k))
                && else_body
                    .iter()
                    .all(|s| stmt_axis0_indices_within(s, name, max_k))
        }
        StanStmt::Unsupported { body, .. } => body
            .iter()
            .all(|s| stmt_axis0_indices_within(s, name, max_k)),
    }
}

fn index_axis0_indices_within(idx: &StanIndex, name: &str, max_k: i64) -> bool {
    match idx {
        StanIndex::At(e) => expr_axis0_indices_within(e, name, max_k),
        StanIndex::All => true,
        StanIndex::Range { start, end } => {
            start
                .as_ref()
                .is_none_or(|e| expr_axis0_indices_within(e, name, max_k))
                && end
                    .as_ref()
                    .is_none_or(|e| expr_axis0_indices_within(e, name, max_k))
        }
    }
}

fn expr_axis0_indices_within(expr: &StanExpr, name: &str, max_k: i64) -> bool {
    match expr {
        StanExpr::Num(_) => true,
        StanExpr::Ident(n) => n != name,
        StanExpr::Paren(inner)
        | StanExpr::Transpose(inner)
        | StanExpr::Unary { expr: inner, .. } => expr_axis0_indices_within(inner, name, max_k),
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_axis0_indices_within(lhs, name, max_k)
                && expr_axis0_indices_within(rhs, name, max_k)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => args
            .iter()
            .all(|a| expr_axis0_indices_within(a, name, max_k)),
        StanExpr::DistCall { value, args, .. } => {
            expr_axis0_indices_within(value, name, max_k)
                && args
                    .iter()
                    .all(|a| expr_axis0_indices_within(a, name, max_k))
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_axis0_indices_within(cond, name, max_k)
                && expr_axis0_indices_within(then, name, max_k)
                && expr_axis0_indices_within(otherwise, name, max_k)
        }
        StanExpr::Index { base, indices } => {
            if let StanExpr::Ident(n) = strip_parens(base)
                && n == name
            {
                let Some(StanIndex::At(first)) = indices.first() else {
                    return false;
                };
                let Some(idx_val) = literal_int_index(first) else {
                    return false;
                };
                if idx_val < 1 || idx_val > max_k {
                    return false;
                }
                return indices
                    .iter()
                    .all(|i| index_axis0_indices_within(i, name, max_k));
            }
            expr_axis0_indices_within(base, name, max_k)
                && indices
                    .iter()
                    .all(|i| index_axis0_indices_within(i, name, max_k))
        }
    }
}

/// Reads `w₁ * w₂ * fn_name(args...)` as multiplicative weights and one call.
fn split_weighted_call<'a>(
    expr: &'a StanExpr,
    fn_name: &str,
) -> Option<(Vec<&'a StanExpr>, &'a [StanExpr])> {
    match strip_parens(expr) {
        StanExpr::Call { name, args } if name == fn_name => Some((Vec::new(), args)),
        StanExpr::Binary {
            op: StanBinOp::Mul | StanBinOp::ElMul,
            lhs,
            rhs,
        } => {
            let (mut found, weight) = match (
                split_weighted_call(lhs, fn_name),
                split_weighted_call(rhs, fn_name),
            ) {
                (Some(found), None) => (found, rhs),
                (None, Some(found)) => (found, lhs),
                _ => return None,
            };
            found.0.push(weight);
            Some(found)
        }
        _ => None,
    }
}

enum RawTruncBounds<'a> {
    Lower(&'a StanExpr),
    Upper(&'a StanExpr),
    Interval(&'a StanExpr, &'a StanExpr),
}

struct ParsedNormalizer<'a> {
    weights: Vec<&'a StanExpr>,
    dist: &'a str,
    bounds: RawTruncBounds<'a>,
    args1: &'a [StanExpr],
    args2: Option<&'a [StanExpr]>,
    is_log_diff_exp: bool,
    call_names: Vec<&'a str>,
    label: String,
}

/// Recognizes single-sided (`w * d_lccdf(lb | ...)`, `w * d_lcdf(ub | ...)`) and two-sided
/// (`w * log_diff_exp(d_lcdf(ub | ...), d_lcdf(lb | ...))` or `d_lccdf` form) truncation normalizers.
fn parse_trunc_normalizer(expr: &StanExpr) -> Option<ParsedNormalizer<'_>> {
    if let Some((weights, name, val, args)) = split_weight(expr)
        && let Some((dist, suf @ ("lcdf" | "lccdf"))) = density_name(name)
    {
        let bounds = if suf == "lccdf" {
            RawTruncBounds::Lower(val)
        } else {
            RawTruncBounds::Upper(val)
        };
        return Some(ParsedNormalizer {
            weights,
            dist,
            bounds,
            args1: args,
            args2: None,
            is_log_diff_exp: false,
            call_names: vec![name],
            label: format!("{name}(...)"),
        });
    }
    if let Some((weights, [a, b])) = split_weighted_call(expr, "log_diff_exp")
        && let (
            StanExpr::DistCall {
                name: n1,
                value: v1,
                args: a1,
            },
            StanExpr::DistCall {
                name: n2,
                value: v2,
                args: a2,
            },
        ) = (strip_parens(a), strip_parens(b))
        && let (Some((d1, s1)), Some((d2, s2))) = (density_name(n1), density_name(n2))
        && d1 == d2
    {
        let bounds = match (s1, s2) {
            ("lcdf", "lcdf") => RawTruncBounds::Interval(v2, v1),
            ("lccdf", "lccdf") => RawTruncBounds::Interval(v1, v2),
            _ => return None,
        };
        return Some(ParsedNormalizer {
            weights,
            dist: d1,
            bounds,
            args1: a1,
            args2: Some(a2),
            is_log_diff_exp: true,
            call_names: vec!["log_diff_exp", n1, n2],
            label: format!("log_diff_exp({n1}(...), {n2}(...))"),
        });
    }
    None
}

fn canonicalize_norm_dist(dist: &str, args: Vec<Expr>) -> (&str, Vec<Expr>) {
    match (dist, args.as_slice()) {
        ("std_normal", []) => ("normal", vec![Expr::int(0), Expr::int(1)]),
        _ => (dist, args),
    }
}

fn is_known_cdf_dist(dist: &str) -> bool {
    dists::family(dist).is_some()
        || matches!(
            dist,
            "std_normal"
                | "chi_square"
                | "inv_chi_square"
                | "rayleigh"
                | "exp_mod_normal"
                | "neg_binomial"
        )
}

fn expr_semantically_eq(a: &Expr, b: &Expr) -> bool {
    if let (Some(va), Some(vb)) = (eval_const_real(a), eval_const_real(b)) {
        let na = if va == 0.0 { 0.0 } else { va };
        let nb = if vb == 0.0 { 0.0 } else { vb };
        return na.to_bits() == nb.to_bits();
    }
    a == b
}

fn exprs_semantically_eq(a: &[Expr], b: &[Expr]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| expr_semantically_eq(x, y))
}

/// Checks whether a parameter's declared support enforces `x >= lo` and/or `x <= hi`, so attaching
/// `| trunc(lo, hi)` does not shrink the parameter's valid domain relative to Stan.
fn support_enforces_trunc(support: &Support, lo: Option<&Expr>, hi: Option<&Expr>) -> bool {
    let lo_ok = match lo {
        None => true,
        Some(lb) => match support {
            Support::Positive | Support::Unit => {
                lb.is_literal(0.0) || eval_const_real(lb).is_some_and(|v| v <= 0.0)
            }
            Support::Lower(s_lo) | Support::Interval(s_lo, _) => {
                expr_semantically_eq(s_lo, lb)
                    || eval_const_real(s_lo)
                        .zip(eval_const_real(lb))
                        .is_some_and(|(s, b)| s >= b)
            }
            _ => false,
        },
    };
    let hi_ok = match hi {
        None => true,
        Some(ub) => match support {
            Support::Unit => ub.is_literal(1.0) || eval_const_real(ub).is_some_and(|v| v >= 1.0),
            Support::Upper(s_hi) | Support::Interval(_, s_hi) => {
                expr_semantically_eq(s_hi, ub)
                    || eval_const_real(s_hi)
                        .zip(eval_const_real(ub))
                        .is_some_and(|(s, b)| s <= b)
            }
            _ => false,
        },
    };
    lo_ok && hi_ok
}

enum ConstNormEval {
    Exact(f64),
    DomainInvalid(&'static str),
    NotConstant,
}

/// Evaluates compile-time constant `(lcdf(x), lccdf(x))` for supported Stan families.
/// Returns `None` if the family is unsupported or arity does not match; returns `Some(Err(..))`
/// when all inputs are compile-time constants that violate Stan's domain.
#[allow(clippy::too_many_lines)]
fn eval_const_lcdf_lccdf(
    dist: &str,
    x: f64,
    args: &[f64],
) -> Option<Result<(f64, f64), &'static str>> {
    use numenomics_core::special::{
        log_diff_exp, log_gamma_p, log_gamma_q, log_inc_beta, log_inc_beta_comp, normal_lccdf,
        normal_lcdf, softplus, student_t_lccdf, student_t_lcdf,
    };
    use std::f64::consts::{LN_2, PI, SQRT_2};

    let bad_param = || {
        Some(Err(
            "normalizer hyperparameters are outside Stan's valid domain",
        ))
    };
    let bad_bound = || {
        Some(Err(
            "normalizer truncation bound is outside Stan's valid domain",
        ))
    };

    match (dist, args) {
        ("std_normal", []) => Some(Ok((normal_lcdf(x), normal_lccdf(x)))),
        ("normal", [mu, sigma]) => {
            if *sigma <= 0.0 {
                return bad_param();
            }
            let z = (x - mu) / sigma;
            Some(Ok((normal_lcdf(z), normal_lccdf(z))))
        }
        ("student_t", [nu, mu, sigma]) => {
            if *nu <= 0.0 || *sigma <= 0.0 {
                return bad_param();
            }
            Some(Ok((
                student_t_lcdf(x, *nu, *mu, *sigma),
                student_t_lccdf(x, *nu, *mu, *sigma),
            )))
        }
        ("cauchy", [loc, scale]) => {
            if *scale <= 0.0 {
                return bad_param();
            }
            let (lower_lp, upper_lp) = if x >= *loc {
                let tail = scale.atan2(x - loc) / PI;
                ((-tail).ln_1p(), tail.ln())
            } else {
                let head = scale.atan2(loc - x) / PI;
                (head.ln(), (-head).ln_1p())
            };
            Some(Ok((lower_lp, upper_lp)))
        }
        ("uniform", [a, b]) => {
            if *b <= *a {
                return bad_param();
            }
            if x <= *a {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else if x >= *b {
                Some(Ok((0.0, f64::NEG_INFINITY)))
            } else {
                let span = b - a;
                Some(Ok((((x - a) / span).ln(), ((b - x) / span).ln())))
            }
        }
        ("exponential", [rate]) => {
            if *rate <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let u = rate * x;
                Some(Ok((log_diff_exp(0.0, -u), -u)))
            }
        }
        ("gamma", [alpha, beta]) => {
            if *alpha <= 0.0 || *beta <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let bx = beta * x;
                Some(Ok((log_gamma_p(*alpha, bx), log_gamma_q(*alpha, bx))))
            }
        }
        ("inv_gamma", [alpha, beta]) => {
            if *alpha <= 0.0 || *beta <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let b_over_x = beta / x;
                Some(Ok((
                    log_gamma_q(*alpha, b_over_x),
                    log_gamma_p(*alpha, b_over_x),
                )))
            }
        }
        ("chi_square", [nu]) => {
            if *nu <= 0.0 {
                return bad_param();
            }
            eval_const_lcdf_lccdf("gamma", x, &[0.5 * nu, 0.5])
        }
        ("inv_chi_square", [nu]) => {
            if *nu <= 0.0 {
                return bad_param();
            }
            eval_const_lcdf_lccdf("inv_gamma", x, &[0.5 * nu, 0.5])
        }
        ("lognormal", [mu, sigma]) => {
            if *sigma <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let z = (x.ln() - mu) / sigma;
                Some(Ok((normal_lcdf(z), normal_lccdf(z))))
            }
        }
        ("beta", [alpha, beta]) => {
            if *alpha <= 0.0 || *beta <= 0.0 {
                return bad_param();
            }
            if !(0.0..=1.0).contains(&x) {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else if x >= 1.0 {
                Some(Ok((0.0, f64::NEG_INFINITY)))
            } else {
                Some(Ok((
                    log_inc_beta(*alpha, *beta, x),
                    log_inc_beta_comp(*alpha, *beta, x),
                )))
            }
        }
        ("beta_proportion", [mu, kappa]) => {
            if *mu <= 0.0 || *mu >= 1.0 || *kappa <= 0.0 {
                return bad_param();
            }
            eval_const_lcdf_lccdf("beta", x, &[mu * kappa, (1.0 - mu) * kappa])
        }
        ("weibull", [alpha, sigma]) => {
            if *alpha <= 0.0 || *sigma <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let u = (x / sigma).powf(*alpha);
                Some(Ok((log_diff_exp(0.0, -u), -u)))
            }
        }
        ("rayleigh", [sigma]) => {
            if *sigma <= 0.0 {
                return bad_param();
            }
            eval_const_lcdf_lccdf("weibull", x, &[2.0, SQRT_2 * sigma])
        }
        ("frechet", [alpha, sigma]) => {
            if *alpha <= 0.0 || *sigma <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= 0.0 {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let u = (x / sigma).powf(-alpha);
                Some(Ok((-u, log_diff_exp(0.0, -u))))
            }
        }
        ("double_exponential", [mu, sigma]) => {
            if *sigma <= 0.0 {
                return bad_param();
            }
            let z = (x - mu) / sigma;
            let (lower_lp, upper_lp) = if z <= 0.0 {
                let l = -LN_2 + z;
                (l, log_diff_exp(0.0, l))
            } else {
                let u = -LN_2 - z;
                (log_diff_exp(0.0, u), u)
            };
            Some(Ok((lower_lp, upper_lp)))
        }
        ("logistic", [mu, s]) => {
            if *s <= 0.0 {
                return bad_param();
            }
            let z = (x - mu) / s;
            Some(Ok((-softplus(-z), -softplus(z))))
        }
        ("gumbel", [mu, beta]) => {
            if *beta <= 0.0 {
                return bad_param();
            }
            let z = (x - mu) / beta;
            let lower_lp = -(-z).exp();
            let upper_lp = if z >= 37.0 {
                -z
            } else {
                log_diff_exp(0.0, lower_lp)
            };
            Some(Ok((lower_lp, upper_lp)))
        }
        ("pareto", [m, alpha]) => {
            if *m <= 0.0 || *alpha <= 0.0 {
                return bad_param();
            }
            if x < 0.0 {
                return bad_bound();
            }
            if x <= *m {
                Some(Ok((f64::NEG_INFINITY, 0.0)))
            } else {
                let upper_lp = -alpha * (x / m).ln();
                Some(Ok((log_diff_exp(0.0, upper_lp), upper_lp)))
            }
        }
        _ => None,
    }
}

fn eval_const_trunc_norm(
    dist: &str,
    lo_opt: Option<&Expr>,
    hi_opt: Option<&Expr>,
    args: &[Expr],
) -> ConstNormEval {
    let Some(arg_vals) = args.iter().map(eval_const_real).collect::<Option<Vec<_>>>() else {
        return ConstNormEval::NotConstant;
    };
    let lo_val = match lo_opt {
        Some(e) => match eval_const_real(e) {
            Some(v) => Some(v),
            None => return ConstNormEval::NotConstant,
        },
        None => None,
    };
    let hi_val = match hi_opt {
        Some(e) => match eval_const_real(e) {
            Some(v) => Some(v),
            None => return ConstNormEval::NotConstant,
        },
        None => None,
    };
    let val = match (lo_val, hi_val) {
        (Some(lo), None) => match eval_const_lcdf_lccdf(dist, lo, &arg_vals) {
            Some(Ok((_, upper_lp))) => upper_lp,
            Some(Err(msg)) => return ConstNormEval::DomainInvalid(msg),
            None => return ConstNormEval::NotConstant,
        },
        (None, Some(hi)) => match eval_const_lcdf_lccdf(dist, hi, &arg_vals) {
            Some(Ok((lower_lp, _))) => lower_lp,
            Some(Err(msg)) => return ConstNormEval::DomainInvalid(msg),
            None => return ConstNormEval::NotConstant,
        },
        (Some(lo), Some(hi)) => {
            if hi <= lo {
                return ConstNormEval::DomainInvalid(
                    "two-sided truncation normalizer requires upper bound > lower bound",
                );
            }
            let (lo_left, lo_right) = match eval_const_lcdf_lccdf(dist, lo, &arg_vals) {
                Some(Ok(pair)) => pair,
                Some(Err(msg)) => return ConstNormEval::DomainInvalid(msg),
                None => return ConstNormEval::NotConstant,
            };
            let (hi_left, hi_right) = match eval_const_lcdf_lccdf(dist, hi, &arg_vals) {
                Some(Ok(pair)) => pair,
                Some(Err(msg)) => return ConstNormEval::DomainInvalid(msg),
                None => return ConstNormEval::NotConstant,
            };
            if lo_left > -std::f64::consts::LN_2 && hi_left > -std::f64::consts::LN_2 {
                numenomics_core::special::log_diff_exp(lo_right, hi_right)
            } else {
                numenomics_core::special::log_diff_exp(hi_left, lo_left)
            }
        }
        (None, None) => return ConstNormEval::NotConstant,
    };
    if val.is_finite() {
        ConstNormEval::Exact(val)
    } else {
        ConstNormEval::DomainInvalid("truncation normalizer has zero probability mass")
    }
}
