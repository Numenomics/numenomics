//! Audited normalization-constant provenance for Level-1 [`Model`]s.
//!
//! Shared by `numenomics-passes`, `numenomics-lower`, and `numenomics-engine` so every
//! evidence-bearing path (Cascade `IntegralEstimate`, 1-D squeeze rejection, Laplace
//! `laplace_log_z`) enforces the exact same fail-closed [`NormalizationProvenance`] audit.

use std::collections::{BTreeMap, BTreeSet};

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_model::{
    Atom, DistFamily, Dtype, ExprKind, FactorKind, Model, Size, Support, VarId, VarKind,
};

use crate::BoundData;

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

/// Audits whether a Level-1 [`Model`] has provably normalized absolute evidence `Z`.
///
/// Returns [`NormalizationProvenance::Exact`] only when:
/// - the model is native (not `Evidence::Assumed` from `stan-import`),
/// - no arbitrary `Potential` factor is present,
/// - no distribution modifier (`Trunc`/`Cens`/`Mi`/`Weight`) is present,
/// - no `Ordered` support variable is present (ordered iid normals integrate to `1/K!`),
/// - every `Parameter` has **exactly one** proper normalized `Dist` prior factor whose
///   natural support matches the parameter's declared [`Support`] (e.g. `Normal` requires
///   `Support::Real`, `HalfNormal` requires `Lower(0)`, `Beta` requires `Interval(0, 1)`,
///   `Bernoulli`/`BernoulliLogit` require `Support::Finite(d)` with static cardinality `2`,
///   and `Categorical`/`CategoricalLogit` require `Support::Finite(d)` matching the single
///   non-empty category dimension of the probability/logit vector),
///   whose gather indices are distinct `PlateIndex` atoms matching `factor.plates` one-to-one,
///   and whose plate dimensions plus distribution event dimensions cover `var.ty.dims` exactly once,
/// - every latent prior argument and parameter support bound is provably total and finite on
///   the declared supports of its inputs (e.g. `log(x)` requires provably positive `x`,
///   `sqrt(x)` requires non-negative `x`, division/reciprocal require provably nonzero
///   denominators, `logit(x)` requires `x ∈ (0, 1)`),
/// - the parameter prior and support-bound dependency graph is strictly acyclic (no
///   self-referential `x ~ normal(x, 1)` or mutual cycles `x ~ normal(y, 1); y ~ normal(x, 1)`).
///
/// Otherwise returns [`NormalizationProvenance::Unknown`], preventing improper flat-prior
/// models (e.g. `garch11`), cyclic priors, partial prior expressions (`normal(log(x), 1)` with
/// `x: real`), or mismatched-support priors (`x: positive ~ normal(0, 1)`) from emitting biased
/// absolute evidence.
#[must_use]
pub fn audit_normalization_provenance(
    model: &Model,
    is_stan_import: bool,
) -> NormalizationProvenance {
    audit_normalization_provenance_impl(model, None, is_stan_import)
}

/// Audits normalization provenance using runtime-bound [`BoundData`] to verify declared
/// [`Support`] and index bounds on `VarKind::Data` variables.
///
/// Standalone [`audit_normalization_provenance`] never trusts unverified `Data` supports because
/// callers can bind out-of-support values; this entry point trusts a `Data` variable's declared
/// support only when every bound value passes runtime validation.
#[must_use]
pub fn audit_normalization_provenance_with_data(
    model: &Model,
    data: &BoundData,
    is_stan_import: bool,
) -> NormalizationProvenance {
    audit_normalization_provenance_impl(model, Some(data), is_stan_import)
}

fn audit_normalization_provenance_impl(
    model: &Model,
    data: Option<&BoundData>,
    is_stan_import: bool,
) -> NormalizationProvenance {
    if is_stan_import {
        return NormalizationProvenance::Unknown;
    }
    let mut param_ids: BTreeSet<VarId> = BTreeSet::new();
    let mut det_init: BTreeMap<VarId, numenomics_model::ExprId> = BTreeMap::new();
    for v in &model.vars {
        if v.kind == VarKind::Param {
            if matches!(
                v.ty.support,
                Support::Ordered(_) | Support::PositiveOrdered(_)
            ) {
                return NormalizationProvenance::Unknown;
            }
            param_ids.insert(v.id);
        } else if v.kind == VarKind::Deterministic
            && let Some(init) = v.init
        {
            det_init.insert(v.id, init);
        }
    }

    let verified_data = data.map_or_else(BTreeSet::new, |bound| {
        collect_verified_data_vars(model, bound)
    });
    let mut ctx = ProvenanceCtx::new(model, &det_init, verified_data, data);

    let mut prior_counts: BTreeMap<VarId, usize> = BTreeMap::new();
    let mut deps: BTreeMap<VarId, BTreeSet<VarId>> = BTreeMap::new();
    for v in &model.vars {
        if v.kind == VarKind::Param {
            let entry = deps.entry(v.id).or_default();
            for bound_e in v.ty.support.bound_exprs() {
                if !ctx.eval_pred(bound_e, ExprPredicate::Total) {
                    return NormalizationProvenance::Unknown;
                }
                collect_transitive_param_refs(model, bound_e, &param_ids, &det_init, entry);
            }
        }
    }

    for f in &model.factors {
        if f.modifier.is_some() {
            return NormalizationProvenance::Unknown;
        }
        let FactorKind::Dist {
            family,
            value,
            args,
            role,
        } = &f.kind
        else {
            return NormalizationProvenance::Unknown;
        };
        if !is_provenance_normalized_family(*family) {
            return NormalizationProvenance::Unknown;
        }
        if *role == numenomics_model::FactorRole::Latent {
            let Some(vid) = extract_full_coverage_prior_target(model, &f.plates, *family, *value)
            else {
                return NormalizationProvenance::Unknown;
            };
            let Some(var) = model.var(vid) else {
                return NormalizationProvenance::Unknown;
            };
            if !prior_args_provably_in_domain(&mut ctx, *family, args)
                || !prior_matches_declared_support(&mut ctx, *family, &var.ty.support, args)
            {
                return NormalizationProvenance::Unknown;
            }
            *prior_counts.entry(vid).or_insert(0) += 1;
            let entry = deps.entry(vid).or_default();
            for &aid in args {
                collect_transitive_param_refs(model, aid, &param_ids, &det_init, entry);
            }
        }
    }
    for &pid in &param_ids {
        if prior_counts.get(&pid).copied().unwrap_or(0) != 1 {
            return NormalizationProvenance::Unknown;
        }
    }
    // Verify the parameter prior + support-bound dependency graph is strictly acyclic (DAG).
    if has_dependency_cycle(&param_ids, &deps) {
        return NormalizationProvenance::Unknown;
    }
    NormalizationProvenance::Exact
}

const fn is_provenance_normalized_family(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::HalfNormal
            | DistFamily::Cauchy
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::StudentT
            | DistFamily::HalfStudentT
            | DistFamily::Beta
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Dirichlet
            | DistFamily::LkjCorrChol
            | DistFamily::MvNormal
            | DistFamily::MvNormalChol
            | DistFamily::MvStudentT
            | DistFamily::MvStudentTChol
            | DistFamily::BetaProportion
            | DistFamily::Logistic
            | DistFamily::Gumbel
            | DistFamily::Pareto
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial
            | DistFamily::Categorical
            | DistFamily::Bernoulli
            | DistFamily::BernoulliLogit
            | DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::BetaBinomial
            | DistFamily::NegBinomial2
            | DistFamily::Multinomial
            | DistFamily::DirichletMultinomial
            | DistFamily::CategoricalLogit
            | DistFamily::OrderedLogistic
    )
}

fn collect_transitive_param_refs(
    model: &Model,
    root: numenomics_model::ExprId,
    param_ids: &BTreeSet<VarId>,
    det_init: &BTreeMap<VarId, numenomics_model::ExprId>,
    out: &mut BTreeSet<VarId>,
) {
    let mut stack = vec![root];
    let mut visited_exprs = BTreeSet::new();
    let mut visited_dets = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !visited_exprs.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if param_ids.contains(vid) {
                    out.insert(*vid);
                } else if let Some(&init_e) = det_init.get(vid)
                    && visited_dets.insert(*vid)
                {
                    stack.push(init_e);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    stack.push(e);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(op) => collect_linop_exprs(op, &mut stack),
        }
    }
}

fn collect_linop_exprs(op: &numenomics_model::LinOp, out: &mut Vec<numenomics_model::ExprId>) {
    use numenomics_model::LinOp;
    match op {
        LinOp::Diag { diag, .. } => out.push(*diag),
        LinOp::Dense { matrix, .. } => out.push(*matrix),
        LinOp::Sparse { values, .. } => out.push(*values),
        LinOp::LowRank { factor, diag, .. } => {
            out.push(*factor);
            out.push(*diag);
        }
        LinOp::Kron(a, b) => {
            collect_linop_exprs(a, out);
            collect_linop_exprs(b, out);
        }
        LinOp::BlockDiag { block, .. } => collect_linop_exprs(block, out),
        LinOp::Kernel { inputs, params, .. } => {
            out.push(*inputs);
            out.extend(params.iter().copied());
        }
        LinOp::StateSpace {
            transition,
            process_cov,
            ..
        } => {
            out.push(*transition);
            out.push(*process_cov);
        }
        LinOp::Sum(ops) => {
            for inner in ops {
                collect_linop_exprs(inner, out);
            }
        }
        LinOp::Scale { scalar, op } => {
            out.push(*scalar);
            collect_linop_exprs(op, out);
        }
        LinOp::Congruence { design, inner } => {
            out.push(*design);
            if let Some(m) = inner {
                collect_linop_exprs(m, out);
            }
        }
    }
}

fn has_dependency_cycle(nodes: &BTreeSet<VarId>, deps: &BTreeMap<VarId, BTreeSet<VarId>>) -> bool {
    fn dfs(
        u: VarId,
        deps: &BTreeMap<VarId, BTreeSet<VarId>>,
        color: &mut BTreeMap<VarId, u8>,
    ) -> bool {
        color.insert(u, 1);
        if let Some(nbrs) = deps.get(&u) {
            for &v in nbrs {
                match color.get(&v).copied().unwrap_or(0) {
                    1 => return true,
                    0 if dfs(v, deps, color) => return true,
                    _ => {}
                }
            }
        }
        color.insert(u, 2);
        false
    }
    // 0 = unvisited, 1 = visiting (on current recursion stack), 2 = done.
    let mut color: BTreeMap<VarId, u8> = BTreeMap::new();
    for &u in nodes {
        if color.get(&u).copied().unwrap_or(0) == 0 && dfs(u, deps, &mut color) {
            return true;
        }
    }
    false
}

const DATA_SUPPORT_TOL: f64 = 1e-6;

fn resolve_dim_len(
    model: &Model,
    dim_id: numenomics_model::DimId,
    data: &BoundData,
) -> Option<usize> {
    let dim = model.dim(dim_id)?;
    match &dim.size {
        Size::Static(n) => Some(*n),
        Size::Dynamic(name) => data.dim_sizes.get(name).copied(),
    }
}

/// Returns the set of `VarKind::Data` variable IDs whose bound values pass declared support validation.
#[must_use]
pub fn collect_verified_data_vars(model: &Model, data: &BoundData) -> BTreeSet<VarId> {
    let mut verified = BTreeSet::new();
    for var in &model.vars {
        if var.kind == VarKind::Data && validate_data_var(model, var, data) {
            verified.insert(var.id);
        }
    }
    verified
}

fn validate_data_var(model: &Model, var: &numenomics_model::VarDecl, data: &BoundData) -> bool {
    let Ok(shape) = resolve_shape(model, &var.ty.dims, data) else {
        return false;
    };
    let expected_len: usize = shape
        .iter()
        .product::<usize>()
        .max(usize::from(shape.is_empty()));
    let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
        || matches!(var.ty.support, Support::Finite(_));

    if is_int {
        let Some(ints) = data.ints.get(&var.name) else {
            return false;
        };
        if ints.len() != expected_len {
            return false;
        }
        if let Dtype::Index(idx_dim) = var.ty.dtype {
            let Some(dim_len) = resolve_dim_len(model, idx_dim, data) else {
                return false;
            };
            if !ints
                .iter()
                .all(|&v| v >= 0 && usize::try_from(v).is_ok_and(|u| u < dim_len))
            {
                return false;
            }
        }
        match &var.ty.support {
            Support::Real => true,
            Support::Finite(d) => resolve_dim_len(model, *d, data).is_some_and(|k| {
                k >= 1
                    && ints
                        .iter()
                        .all(|&v| v >= 0 && usize::try_from(v).is_ok_and(|u| u < k))
            }),
            _ => {
                #[allow(clippy::cast_precision_loss)]
                let as_reals: Vec<f64> = ints.iter().map(|&v| v as f64).collect();
                validate_real_support(model, var, &shape, &as_reals, data)
            }
        }
    } else {
        let Some(reals) = data.reals.get(&var.name) else {
            return false;
        };
        if reals.len() != expected_len || !reals.iter().all(|v| v.is_finite()) {
            return false;
        }
        validate_real_support(model, var, &shape, reals, data)
    }
}

fn validate_real_support(
    model: &Model,
    var: &numenomics_model::VarDecl,
    shape: &[usize],
    vals: &[f64],
    data: &BoundData,
) -> bool {
    match &var.ty.support {
        Support::Real => true,
        Support::Lower(lo) => {
            expr_const_f64(model, *lo).is_some_and(|lo_v| vals.iter().all(|&v| v > lo_v))
        }
        Support::Upper(hi) => {
            expr_const_f64(model, *hi).is_some_and(|hi_v| vals.iter().all(|&v| v < hi_v))
        }
        Support::Interval(lo, hi) => matches!(
            (expr_const_f64(model, *lo), expr_const_f64(model, *hi)),
            (Some(a), Some(b)) if b > a && vals.iter().all(|&v| v > a && v < b)
        ),
        Support::Simplex(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.iter().all(|&v| v > 0.0)
                && (fiber.iter().sum::<f64>() - 1.0).abs() <= DATA_SUPPORT_TOL
        }),
        Support::Ordered(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.windows(2).all(|w| w[0] < w[1])
        }),
        Support::PositiveOrdered(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.first().is_some_and(|&v| v > 0.0) && fiber.windows(2).all(|w| w[0] < w[1])
        }),
        Support::ZeroSum(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.iter().sum::<f64>().abs() <= DATA_SUPPORT_TOL
        }),
        Support::UnitVector(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            let norm_sq: f64 = fiber.iter().map(|v| v * v).sum();
            (norm_sq - 1.0).abs() <= DATA_SUPPORT_TOL
        }),
        Support::Finite(d) => resolve_dim_len(model, *d, data).is_some_and(|k| {
            #[allow(clippy::cast_precision_loss)]
            let states = k as f64;
            k >= 1
                && vals
                    .iter()
                    .all(|&v| (0.0..states).contains(&v) && v.fract() == 0.0)
        }),
        Support::CholCorr(d) => {
            check_trailing_square_matrices(&var.ty.dims, shape, vals, *d, is_valid_chol_corr)
        }
        Support::CholCov(r, c) => {
            check_trailing_rect_matrices(&var.ty.dims, shape, vals, *r, *c, is_valid_chol_cov)
        }
        Support::Spd(d) => {
            check_trailing_square_matrices(&var.ty.dims, shape, vals, *d, is_valid_spd)
        }
    }
}

fn check_dim_fibers(
    dims: &[numenomics_model::DimId],
    shape: &[usize],
    vals: &[f64],
    target_dim: numenomics_model::DimId,
    predicate: impl Fn(&[f64]) -> bool,
) -> bool {
    let mut matched_axis = None;
    for (ax, &d) in dims.iter().enumerate() {
        if d == target_dim {
            if matched_axis.is_some() {
                return false;
            }
            matched_axis = Some(ax);
        }
    }
    let Some(ax) = matched_axis else {
        return false;
    };
    let k = shape[ax];
    if k == 0 {
        return false;
    }
    let inner_stride: usize = shape[ax + 1..].iter().product();
    let outer_count: usize = shape[..ax].iter().product();
    let mut fiber = vec![0.0_f64; k];
    for outer in 0..outer_count {
        for inner in 0..inner_stride {
            let base = outer * (k * inner_stride) + inner;
            for (i, slot) in fiber.iter_mut().enumerate() {
                *slot = vals[base + i * inner_stride];
            }
            if !predicate(&fiber) {
                return false;
            }
        }
    }
    true
}

fn check_trailing_square_matrices(
    dims: &[numenomics_model::DimId],
    shape: &[usize],
    vals: &[f64],
    target_dim: numenomics_model::DimId,
    predicate: impl Fn(usize, &[f64]) -> bool,
) -> bool {
    let n = dims.len();
    if n < 2 || dims[n - 2] != target_dim || dims[n - 1] != target_dim {
        return false;
    }
    let k = shape[n - 1];
    if k == 0 || shape[n - 2] != k {
        return false;
    }
    vals.chunks_exact(k * k).all(|mat| predicate(k, mat))
}

fn check_trailing_rect_matrices(
    dims: &[numenomics_model::DimId],
    shape: &[usize],
    vals: &[f64],
    rows_dim: numenomics_model::DimId,
    cols_dim: numenomics_model::DimId,
    predicate: impl Fn(usize, usize, &[f64]) -> bool,
) -> bool {
    let n = dims.len();
    if n < 2 || dims[n - 2] != rows_dim || dims[n - 1] != cols_dim {
        return false;
    }
    let m = shape[n - 2];
    let k = shape[n - 1];
    if m == 0 || k == 0 || k > m {
        return false;
    }
    vals.chunks_exact(m * k).all(|mat| predicate(m, k, mat))
}

fn is_valid_chol_cov(rows: usize, cols: usize, m: &[f64]) -> bool {
    if cols > rows {
        return false;
    }
    for i in 0..rows {
        for j in 0..cols {
            let v = m[i * cols + j];
            if !v.is_finite() {
                return false;
            }
            if i < j && v.abs() > DATA_SUPPORT_TOL {
                return false;
            }
            if i == j && v <= 0.0 {
                return false;
            }
        }
    }
    true
}

fn is_valid_chol_corr(k: usize, m: &[f64]) -> bool {
    m.chunks_exact(k).enumerate().all(|(i, row)| {
        let sum_sq: f64 = row.iter().map(|v| v * v).sum();
        row[i] > 0.0
            && row[i + 1..].iter().all(|&v| v.abs() <= DATA_SUPPORT_TOL)
            && (sum_sq - 1.0).abs() <= DATA_SUPPORT_TOL
    })
}

fn is_valid_spd(k: usize, m: &[f64]) -> bool {
    for i in 0..k {
        for j in (i + 1)..k {
            if (m[i * k + j] - m[j * k + i]).abs() > DATA_SUPPORT_TOL {
                return false;
            }
        }
    }
    let mut l = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = m[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return false;
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    true
}

fn dims_nonempty_static(
    model: &Model,
    dims: &[numenomics_model::DimId],
    data: Option<&BoundData>,
) -> bool {
    dims.iter().all(|d| {
        model.dim(*d).is_some_and(|dim| match &dim.size {
            Size::Static(n) => *n > 0,
            Size::Dynamic(name) => {
                data.is_some_and(|bound| bound.dim_sizes.get(name).is_some_and(|&n| n > 0))
            }
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ExprPredicate {
    Total,
    Positive,
    NonNegative,
    Negative,
    NonZero,
    GtNegOne,
    Unit,
    ValidIndex(numenomics_model::DimId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoState {
    Visiting,
    Cached(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimplexMemo {
    Visiting,
    Cached(Option<numenomics_model::DimId>),
}

/// Memoized provenance checker ensuring `O(|E|)` traversal across shared deterministic DAGs
/// and restricting `VarKind::Data` support proofs to runtime-verified data variables.
struct ProvenanceCtx<'a> {
    model: &'a Model,
    det_init: &'a BTreeMap<VarId, numenomics_model::ExprId>,
    verified_data: BTreeSet<VarId>,
    data: Option<&'a BoundData>,
    memo: BTreeMap<(numenomics_model::ExprId, ExprPredicate), MemoState>,
    simplex_memo: BTreeMap<numenomics_model::ExprId, SimplexMemo>,
}

impl<'a> ProvenanceCtx<'a> {
    const fn new(
        model: &'a Model,
        det_init: &'a BTreeMap<VarId, numenomics_model::ExprId>,
        verified_data: BTreeSet<VarId>,
        data: Option<&'a BoundData>,
    ) -> Self {
        Self {
            model,
            det_init,
            verified_data,
            data,
            memo: BTreeMap::new(),
            simplex_memo: BTreeMap::new(),
        }
    }

    fn var_support_trusted(&self, var: &numenomics_model::VarDecl) -> bool {
        match var.kind {
            VarKind::Param => true,
            VarKind::Data => self.verified_data.contains(&var.id),
            VarKind::Deterministic | VarKind::Local => false,
        }
    }

    fn eval_pred(&mut self, expr_id: numenomics_model::ExprId, pred: ExprPredicate) -> bool {
        let key = (expr_id, pred);
        if let Some(state) = self.memo.get(&key) {
            return match *state {
                MemoState::Visiting => false,
                MemoState::Cached(v) => v,
            };
        }
        self.memo.insert(key, MemoState::Visiting);
        let res = match pred {
            ExprPredicate::Total => self.eval_total(expr_id),
            ExprPredicate::Positive => self.eval_positive(expr_id),
            ExprPredicate::NonNegative => self.eval_nonnegative(expr_id),
            ExprPredicate::Negative => self.eval_negative(expr_id),
            ExprPredicate::NonZero => self.eval_nonzero(expr_id),
            ExprPredicate::GtNegOne => self.eval_gt_neg_one(expr_id),
            ExprPredicate::Unit => self.eval_unit(expr_id),
            ExprPredicate::ValidIndex(dim) => self.eval_valid_index(expr_id, dim),
        };
        self.memo.insert(key, MemoState::Cached(res));
        res
    }

    fn eval_simplex_dim(
        &mut self,
        expr_id: numenomics_model::ExprId,
    ) -> Option<numenomics_model::DimId> {
        if let Some(state) = self.simplex_memo.get(&expr_id) {
            return match *state {
                SimplexMemo::Visiting => None,
                SimplexMemo::Cached(d) => d,
            };
        }
        self.simplex_memo.insert(expr_id, SimplexMemo::Visiting);
        let res = self.eval_simplex_dim_uncached(expr_id);
        self.simplex_memo.insert(expr_id, SimplexMemo::Cached(res));
        res
    }

    #[allow(clippy::too_many_lines)]
    fn eval_total(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                } => v.is_finite(),
                Atom::Const(Literal::Int(_) | Literal::Bool(_))
                | Atom::Fill {
                    value: Literal::Int(_) | Literal::Bool(_),
                }
                | Atom::PlateIndex(_) => true,
                Atom::Ref(vid) => {
                    if let Some(&init_e) = self.det_init.get(vid) {
                        return self.eval_pred(init_e, ExprPredicate::Total);
                    }
                    self.model.var(*vid).is_some_and(|var| match var.kind {
                        VarKind::Param => true,
                        VarKind::Data => {
                            self.data.is_none() || self.verified_data.contains(&var.id)
                        }
                        VarKind::Deterministic | VarKind::Local => false,
                    })
                }
            },
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Total)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Neg
                    | MapOp::Exp
                    | MapOp::Abs
                    | MapOp::Tanh
                    | MapOp::Sigmoid
                    | MapOp::Softplus
                    | MapOp::Log1pExp
                    | MapOp::Sin
                    | MapOp::Cos
                    | MapOp::Atan
                    | MapOp::Square
                    | MapOp::Relu
                    | MapOp::Not
                    | MapOp::Expand(_)
                    | MapOp::Expm1
                    | MapOp::NormalCdf
                    | MapOp::PhiApprox
                    | MapOp::Erfcx
                    | MapOp::LogBesselI0
                    | MapOp::CauchitInv
                    | MapOp::CloglogInv
                    | MapOp::TanHalfInv
                    | MapOp::Floor
                    | MapOp::Ceil => self.eval_pred(args[0], ExprPredicate::Total),
                    MapOp::Log | MapOp::Lgamma => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Log1p => self.eval_pred(args[0], ExprPredicate::GtNegOne),
                    MapOp::Sqrt => self.eval_pred(args[0], ExprPredicate::NonNegative),
                    MapOp::Logit => self.eval_pred(args[0], ExprPredicate::Unit),
                    MapOp::Inv => self.eval_pred(args[0], ExprPredicate::NonZero),
                    MapOp::Add
                    | MapOp::Sub
                    | MapOp::Mul
                    | MapOp::Lt
                    | MapOp::Le
                    | MapOp::Gt
                    | MapOp::Ge
                    | MapOp::Eq
                    | MapOp::Ne
                    | MapOp::And
                    | MapOp::Or
                    | MapOp::LogAddExp
                    | MapOp::Hypot => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                    }
                    MapOp::BesselIve => {
                        expr_const_exact_i64(self.model, args[0]).is_some_and(|n| n.abs() <= 10_000)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                    }
                    MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int >= 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::NonNegative)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::LogDiffExp => {
                        matches!(
                            (
                                expr_const_f64(self.model, args[0]),
                                expr_const_f64(self.model, args[1])
                            ),
                            (Some(a), Some(b)) if a > b
                        )
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                            && self.eval_pred(args[2], ExprPredicate::Total)
                    }
                    MapOp::LogMix => {
                        self.eval_pred(args[0], ExprPredicate::Unit)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                            && self.eval_pred(args[2], ExprPredicate::Total)
                    }
                }
            }
            ExprKind::Reduce { arg, dims, .. } => {
                dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::Total)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .all(|&(e, _)| self.eval_pred(e, ExprPredicate::Total)),
            ExprKind::Call { kernel, args } => {
                kernel.0 == numenomics_model::VEC_LIKE_KERNEL
                    && args.len() >= 2
                    && args
                        .iter()
                        .all(|&a| self.eval_pred(a, ExprPredicate::Total))
            }
            ExprKind::LinOp(_) | ExprKind::Scan { .. } => false,
        }
    }

    fn eval_valid_index(
        &mut self,
        expr_id: numenomics_model::ExprId,
        target_dim: numenomics_model::DimId,
    ) -> bool {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => *d == target_dim,
            ExprKind::Atom {
                atom: Atom::Const(numenomics_model::Literal::Int(v)),
                ..
            } => {
                *v >= 0
                    && usize::try_from(*v).is_ok_and(|idx| {
                        self.model
                            .dim(target_dim)
                            .is_some_and(|d| matches!(d.size, Size::Static(n) if idx < n))
                    })
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::ValidIndex(target_dim));
                }
                self.model.var(*vid).is_some_and(|var| {
                    self.var_support_trusted(var)
                        && (var.ty.dtype == Dtype::Index(target_dim)
                            || var.ty.support == Support::Finite(target_dim))
                })
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::ValidIndex(target_dim))
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Expand(_),
                args,
            } => args.len() == 1 && self.eval_pred(args[0], ExprPredicate::ValidIndex(target_dim)),
            ExprKind::Map {
                op: numenomics_model::MapOp::Select,
                args,
            } => {
                args.len() == 3
                    && self.eval_pred(args[0], ExprPredicate::Total)
                    && self.eval_pred(args[1], ExprPredicate::ValidIndex(target_dim))
                    && self.eval_pred(args[2], ExprPredicate::ValidIndex(target_dim))
            }
            _ => false,
        }
    }

    fn eval_positive(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{MapOp, ReduceOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } if atom_literal_f64(atom).is_some() => {
                atom_literal_f64(atom).is_some_and(|v| v > 0.0)
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Positive);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Positive)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                    }
                    MapOp::Sqrt | MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::Positive)
                    }
                    MapOp::Neg => self.eval_pred(args[0], ExprPredicate::Negative),
                    MapOp::Add => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative))
                            || (self.eval_pred(args[0], ExprPredicate::NonNegative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                    }
                    MapOp::Mul | MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1])
                            && exp_int != 0
                            && exp_int % 2 == 0
                        {
                            self.eval_pred(args[0], ExprPredicate::NonZero)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                            && self.eval_pred(args[2], ExprPredicate::Positive)
                    }
                    _ => false,
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                matches!(
                    op,
                    ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min | ReduceOp::Mean
                ) && dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::Positive)
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_nonnegative(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp, ReduceOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v >= 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v >= 0,
            ExprKind::Atom {
                atom: Atom::PlateIndex(_),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::NonNegative);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                if matches!(var.ty.dtype, Dtype::Index(_)) {
                    return true;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) | Support::Finite(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::NonNegative)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp
                    | MapOp::Softplus
                    | MapOp::Log1pExp
                    | MapOp::Sigmoid
                    | MapOp::Abs
                    | MapOp::Square
                    | MapOp::Relu
                    | MapOp::NormalCdf
                    | MapOp::PhiApprox
                    | MapOp::CauchitInv
                    | MapOp::CloglogInv
                    | MapOp::Erfcx
                    | MapOp::LogBesselI0 => self.eval_pred(args[0], ExprPredicate::Total),
                    MapOp::Sqrt | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                    }
                    MapOp::Inv => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Add | MapOp::Mul => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative)
                    }
                    MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int >= 0 && exp_int % 2 == 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else if exp_int >= 0 {
                                self.eval_pred(args[0], ExprPredicate::NonNegative)
                            } else if exp_int % 2 == 0 {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::Positive)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::NonNegative)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative)
                            && self.eval_pred(args[2], ExprPredicate::NonNegative)
                    }
                    _ => false,
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                matches!(
                    op,
                    ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min | ReduceOp::Mean
                ) && dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::NonNegative)
            }
            _ => false,
        }
    }

    fn eval_negative(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v < 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v < 0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Negative);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Upper(hi) => expr_const_f64(self.model, *hi).is_some_and(|v| v <= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if b <= 0.0 && b > a
                    ),
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Negative)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Neg => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::Negative)
                    }
                    MapOp::Add => {
                        self.eval_pred(args[0], ExprPredicate::Negative)
                            && self.eval_pred(args[1], ExprPredicate::Negative)
                    }
                    MapOp::Mul | MapOp::Div => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::Negative))
                            || (self.eval_pred(args[0], ExprPredicate::Negative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Negative)
                            && self.eval_pred(args[2], ExprPredicate::Negative)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn eval_nonzero(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::MapOp;

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } if atom_literal_f64(atom).is_some() => {
                atom_literal_f64(atom).is_some_and(|v| v != 0.0)
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::NonZero);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Upper(hi) => expr_const_f64(self.model, *hi).is_some_and(|v| v <= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if b > a && (a >= 0.0 || b <= 0.0)
                    ),
                    Support::Simplex(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::NonZero)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                    }
                    MapOp::Neg | MapOp::Abs | MapOp::Square | MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::NonZero)
                    }
                    MapOp::Sqrt => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Mul | MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::NonZero)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                    }
                    MapOp::Add => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative))
                            || (self.eval_pred(args[0], ExprPredicate::NonNegative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                            || (self.eval_pred(args[0], ExprPredicate::Negative)
                                && self.eval_pred(args[1], ExprPredicate::Negative))
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int == 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                            && self.eval_pred(args[2], ExprPredicate::NonZero)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn eval_gt_neg_one(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::Literal;

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v > -1.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v > -1,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::GtNegOne);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => {
                        expr_const_f64(self.model, *lo).is_some_and(|v| v >= -1.0)
                    }
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= -1.0 && b > a
                    ),
                    _ => self.eval_pred(expr_id, ExprPredicate::NonNegative),
                }
            }
            _ => self.eval_pred(expr_id, ExprPredicate::NonNegative),
        }
    }

    /// Provably strictly inside the open unit interval `(0, 1)` in `f64`.
    ///
    /// Intentionally excludes `MapOp::Sigmoid`, which rounds to `1.0` in `f64` for `|x| > 37`
    /// and triggers `OutsideSupport` in `Logit`, `LogMix`, and `Bernoulli` lowering.
    fn eval_unit(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(numenomics_model::Literal::Real(v))
                    | Atom::Fill {
                        value: numenomics_model::Literal::Real(v),
                    },
                ..
            } => *v > 0.0 && *v < 1.0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Unit);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                matches!(
                    &var.ty.support,
                    Support::Interval(lo, hi)
                        if matches!(
                            (expr_const_f64(self.model, *lo), expr_const_f64(self.model, *hi)),
                            (Some(a), Some(b)) if a >= 0.0 && b <= 1.0 && b > a
                        )
                )
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Unit)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => match op {
                numenomics_model::MapOp::Expand(_) => {
                    args.len() == 1 && self.eval_pred(args[0], ExprPredicate::Unit)
                }
                numenomics_model::MapOp::Select => {
                    args.len() == 3
                        && self.eval_pred(args[0], ExprPredicate::Total)
                        && self.eval_pred(args[1], ExprPredicate::Unit)
                        && self.eval_pred(args[2], ExprPredicate::Unit)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn eval_simplex_dim_uncached(
        &mut self,
        expr_id: numenomics_model::ExprId,
    ) -> Option<numenomics_model::DimId> {
        let node = self.model.exprs.get(expr_id)?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_simplex_dim(init_e);
                }
                let var = self.model.var(*vid)?;
                if !self.var_support_trusted(var) {
                    return None;
                }
                match var.ty.support {
                    Support::Simplex(d) => Some(d),
                    _ => None,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                if !self.eval_pred(*index, ExprPredicate::ValidIndex(*dim)) {
                    return None;
                }
                let s_dim = self.eval_simplex_dim(*source)?;
                (s_dim != *dim).then_some(s_dim)
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Expand(d),
                args,
            } if args.len() == 1 => {
                let s_dim = self.eval_simplex_dim(args[0])?;
                (s_dim != *d).then_some(s_dim)
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Select,
                args,
            } if args.len() == 3 => {
                if !self.eval_pred(args[0], ExprPredicate::Total) {
                    return None;
                }
                let d1 = self.eval_simplex_dim(args[1])?;
                let d2 = self.eval_simplex_dim(args[2])?;
                (d1 == d2).then_some(d1)
            }
            _ => None,
        }
    }
}

fn prior_args_provably_in_domain(
    ctx: &mut ProvenanceCtx<'_>,
    family: DistFamily,
    args: &[numenomics_model::ExprId],
) -> bool {
    if !args
        .iter()
        .all(|&arg| ctx.eval_pred(arg, ExprPredicate::Total))
    {
        return false;
    }
    match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::LogNormal
        | DistFamily::Logistic
        | DistFamily::Gumbel => args.len() == 2 && ctx.eval_pred(args[1], ExprPredicate::Positive),
        DistFamily::BetaProportion => {
            args.len() == 2
                && ctx.eval_pred(args[0], ExprPredicate::Unit)
                && ctx.eval_pred(args[1], ExprPredicate::Positive)
        }
        DistFamily::HalfNormal
        | DistFamily::HalfCauchy
        | DistFamily::Exponential
        | DistFamily::Poisson
        | DistFamily::Dirichlet
        | DistFamily::LkjCorrChol => {
            args.len() == 1 && ctx.eval_pred(args[0], ExprPredicate::Positive)
        }
        DistFamily::StudentT => {
            args.len() == 3
                && ctx.eval_pred(args[0], ExprPredicate::Positive)
                && ctx.eval_pred(args[2], ExprPredicate::Positive)
        }
        DistFamily::HalfStudentT
        | DistFamily::Beta
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::Weibull => {
            args.len() == 2
                && ctx.eval_pred(args[0], ExprPredicate::Positive)
                && ctx.eval_pred(args[1], ExprPredicate::Positive)
        }
        DistFamily::Bernoulli => args.len() == 1 && ctx.eval_pred(args[0], ExprPredicate::Unit),
        DistFamily::BernoulliLogit | DistFamily::PoissonLog | DistFamily::CategoricalLogit => {
            args.len() == 1
        }
        DistFamily::Categorical => args.len() == 1 && ctx.eval_simplex_dim(args[0]).is_some(),
        _ => false,
    }
}

fn atom_literal_f64(atom: &Atom) -> Option<f64> {
    match *atom {
        Atom::Const(numenomics_model::Literal::Real(v))
        | Atom::Fill {
            value: numenomics_model::Literal::Real(v),
        } => v.is_finite().then_some(v),
        Atom::Const(numenomics_model::Literal::Int(v))
        | Atom::Fill {
            value: numenomics_model::Literal::Int(v),
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(v as f64)
        }
        _ => None,
    }
}

fn expr_const_f64(model: &Model, expr_id: numenomics_model::ExprId) -> Option<f64> {
    match model.exprs.get(expr_id).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(v)),
            ..
        } => v.is_finite().then_some(*v),
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Int(v)),
            ..
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*v as f64)
        }
        _ => None,
    }
}

fn expr_const_exact_i64(model: &Model, expr_id: numenomics_model::ExprId) -> Option<i64> {
    match model.exprs.get(expr_id).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Int(v)),
            ..
        } => (v.unsigned_abs() <= (i64::MAX / 2) as u64).then_some(*v),
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(v)),
            ..
        } => {
            #[allow(clippy::cast_precision_loss)]
            let max_int_exp = (i64::MAX / 2) as f64;
            if v.is_finite() && v.fract() == 0.0 && v.abs() <= max_int_exp {
                #[allow(clippy::cast_possible_truncation)]
                Some(*v as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn prior_matches_declared_support(
    ctx: &mut ProvenanceCtx<'_>,
    family: DistFamily,
    support: &Support,
    args: &[numenomics_model::ExprId],
) -> bool {
    let model = ctx.model;
    match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::StudentT
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::MvNormal
        | DistFamily::MvNormalChol
        | DistFamily::MvStudentT
        | DistFamily::MvStudentTChol => matches!(support, Support::Real),
        DistFamily::HalfNormal
        | DistFamily::HalfCauchy
        | DistFamily::HalfStudentT
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::LogNormal
        | DistFamily::Weibull => {
            matches!(support, Support::Lower(lo) if expr_const_f64(model, *lo) == Some(0.0))
        }
        DistFamily::Beta | DistFamily::BetaProportion => matches!(
            support,
            Support::Interval(lo, hi)
                if expr_const_f64(model, *lo) == Some(0.0)
                    && expr_const_f64(model, *hi) == Some(1.0)
        ),
        DistFamily::Dirichlet => matches!(support, Support::Simplex(_)),
        DistFamily::LkjCorrChol => matches!(support, Support::CholCorr(_)),
        DistFamily::Bernoulli | DistFamily::BernoulliLogit => matches!(
            support,
            Support::Finite(d)
                if model
                    .dim(*d)
                    .is_some_and(|dim| dim.size == Size::Static(2))
        ),
        DistFamily::Categorical => matches!(
            support,
            Support::Finite(fin_dim)
                if model
                    .dim(*fin_dim)
                    .is_some_and(|dim| !matches!(dim.size, Size::Static(0)))
                    && args.len() == 1
                    && ctx.eval_simplex_dim(args[0]) == Some(*fin_dim)
                    && numenomics_model::infer_expr_dims(
                        &model.exprs,
                        args[0],
                        &|vid| model.var(vid).map(|v| v.ty.dims.clone()),
                    )
                    .ok()
                    .as_deref()
                        == Some(&[*fin_dim])
        ),
        DistFamily::CategoricalLogit => matches!(
            support,
            Support::Finite(fin_dim)
                if model
                    .dim(*fin_dim)
                    .is_some_and(|dim| !matches!(dim.size, Size::Static(0)))
                    && args.len() == 1
                    && numenomics_model::infer_expr_dims(
                        &model.exprs,
                        args[0],
                        &|vid| model.var(vid).map(|v| v.ty.dims.clone()),
                    )
                    .ok()
                    .as_deref()
                        == Some(&[*fin_dim])
        ),
        _ => false,
    }
}

fn extract_full_coverage_prior_target(
    model: &Model,
    plates: &[numenomics_model::DimId],
    family: DistFamily,
    expr_id: numenomics_model::ExprId,
) -> Option<VarId> {
    // 1. Unwind nested `Gather` nodes to the base `Atom::Ref(vid)`, requiring every gather
    //    index to be `Atom::PlateIndex(dim)` matching the gathered dimension.
    let mut gathers_outer_to_inner: Vec<(numenomics_model::DimId, usize)> = Vec::new();
    let mut cur = expr_id;
    let vid = loop {
        let node = model.exprs.get(cur)?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => break *vid,
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let idx_node = model.exprs.get(*index)?;
                let ExprKind::Atom {
                    atom: Atom::PlateIndex(idx_dim),
                    ..
                } = idx_node.kind
                else {
                    return None;
                };
                if idx_dim != *dim {
                    return None;
                }
                gathers_outer_to_inner.push((*dim, *axis));
                cur = *source;
            }
            _ => return None,
        }
    };

    // 2. Require `factor.plates` and the gather `PlateIndex` dimensions to each be distinct
    //    and match one-to-one (rejecting unindexed plated repeats like `plate n in N { t ~ ... }`,
    //    repeated-index gathers like `plate k in K { t[k, k] ~ ... }`, and extra enclosing plates
    //    like `plate n in N { t: real[K] ~ ... }`).
    let mut plate_set = BTreeSet::new();
    for &p in plates {
        if !plate_set.insert(p) {
            return None;
        }
    }
    let mut gather_set = BTreeSet::new();
    for &(dim, _) in &gathers_outer_to_inner {
        if !gather_set.insert(dim) {
            return None;
        }
    }
    if gather_set != plate_set {
        return None;
    }

    // 3. Removing the gathered axes from `var.ty.dims` in inner-to-outer order must leave
    //    exactly the distribution's event dimensions.
    let var = model.var(vid)?;
    let mut remaining_dims = var.ty.dims.clone();
    for &(dim, axis) in gathers_outer_to_inner.iter().rev() {
        let pos = remaining_dims
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d == dim)
            .nth(axis)
            .map(|(i, _)| i)?;
        remaining_dims.remove(pos);
    }
    if remaining_dims.len() != family.event_rank() {
        return None;
    }
    match (&var.ty.support, family) {
        (Support::Simplex(d), DistFamily::Dirichlet) if remaining_dims != [*d] => return None,
        (Support::CholCorr(d), DistFamily::LkjCorrChol) if remaining_dims != [*d, *d] => {
            return None;
        }
        _ => {}
    }
    Some(vid)
}
