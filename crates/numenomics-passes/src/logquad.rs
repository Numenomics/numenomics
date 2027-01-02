//! Untrusted Pass 2 (sufficient stats) + Pass 4 (`LogQuad`/`BlockDiag`) discovery
//! and certificate-emitting elimination.

use numenomics_cert::{
    CertError, CertWitness, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    LogQuadBlockDiagWitness, ObsIndexSpec, RULE_LOGQUAD_BLOCK_DIAG, RewriteCertificate,
    THEOREM_LOGQUAD_BLOCK_DIAG, classify_obs_scale, emit_block_diag_precision_cert,
    verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, Kernel, KernelKind, LinOp, Literal,
    MapOp, ReduceOp, Rewrite, RuleId, SourceSpan, Support, VarId,
};
use std::collections::{BTreeSet, HashMap};

/// Discovered and certified block-diagonal Gaussian elimination record.
#[derive(Debug, Clone)]
pub struct BlockDiagElimination {
    /// Original user-facing variable name (e.g. `"alpha"` or `"theta.theta"`).
    pub eliminated_name: String,
    /// Eliminated variable ID.
    pub eliminated_var: VarId,
    /// Plate dimension name (e.g. `"School"`).
    pub plate_dim_name: String,
    /// Plate dimension ID.
    pub plate_dim: DimId,
    /// Observation plate dimension name (`"Obs"` or `"School"`).
    pub obs_dim_name: String,
    /// Observation indexing mode (`DirectPlate` vs. `IndexedMap`).
    pub obs_index: ObsIndexSpec,
    /// Index map variable name (when `obs_index` is `IndexedMap`).
    pub index_map_name: Option<String>,
    /// Observed response variable name (e.g. `"y"`).
    pub obs_var_name: String,
    /// Prior mean expression.
    pub prior_mean: ExprId,
    /// Prior sd expression.
    pub prior_sd: ExprId,
    /// Observation sd expression (`sigma`, `se[i]`, or `se[g[i]]`).
    pub obs_sd: ExprId,
    /// `true` when this elimination collapsed a non-centered `z ~ normal(0, 1)` block
    /// (`NumenomicsPPL.logQuad_nonCentered_blockDiag_sound`); `false` for centered `alpha ~ normal(mu, tau)`.
    pub is_non_centered: bool,
    /// Verified rewrite certificate.
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Attempts Pass 4 block-diagonal `LogQuad` elimination on `pre`.
///
/// Emits a [`RewriteCertificate`] and immediately replays it through the trusted
/// [`verify_certificate`] checker before returning `Evidence::Proved`.
///
/// # Errors
/// Returns [`CertError`] if the optimizer's own emitted certificate fails trusted replay.
#[allow(clippy::too_many_lines)]
pub fn eliminate_block_diag_logquad(
    pre: &Density<Constrained>,
) -> Result<Option<BlockDiagElimination>, CertError> {
    for var in &pre.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];

        // Find matching Gaussian prior `alpha[g] ~ normal(mu, tau)`
        let Some((prior_factor, prior_mean, prior_sd)) = find_prior_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Find matching Gaussian observation `observe y[...] ~ normal(alpha[...], sigma)`
        let Some((obs_factor, obs_var, obs_sd, obs_index)) =
            find_obs_normal(pre, var.id, plate_dim)
        else {
            continue;
        };

        // Ensure no other factor, deterministic var, modifier, scale, support bound, or hyperparameter references `var.id`
        // (explicit GDSEM/DFLVM latent-to-scale & heteroscedastic coupling guard).
        if expr_uses_var(pre, prior_mean, var.id)
            || expr_uses_var(pre, prior_sd, var.id)
            || expr_uses_var(pre, obs_sd, var.id)
            || support_bounds_use_var(pre, var.id)
            || var_feeds_non_location_or_scale(pre, var.id)
            || pre
                .deterministic_vars
                .iter()
                .any(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, var.id)))
            || pre.factors.iter().any(|f| {
                f.id != prior_factor.id && f.id != obs_factor.id && factor_uses_var(pre, f, var.id)
            })
        {
            continue;
        }

        // Prior mean and sd must be shared scalar parameters/constants bindable by Pass 4;
        // group-varying / nested hierarchical priors (e.g. `v[h[j]]`) fall through to Pass 5.
        if !is_scalar_prior_param(pre, prior_mean) || !is_scalar_prior_param(pre, prior_sd) {
            continue;
        }

        // Check algebraic positivity of prior_sd and obs_sd before proposing elimination
        if !is_positive_expr(pre, prior_sd) || !is_positive_expr(pre, obs_sd) {
            continue;
        }

        // The scale must be a scalar, `se[i]`, or `se[g[i]]` through the same index map as the mean
        if classify_obs_scale(pre, obs_sd, plate_dim, &obs_index).is_none() {
            continue;
        }

        // Construct post-rewrite `Density<Constrained>`
        let mut post = pre.clone();
        post.state_vars.retain(|v| v.id != var.id);
        post.factors
            .retain(|f| f.id != prior_factor.id && f.id != obs_factor.id);

        #[allow(clippy::cast_possible_truncation)]
        let next_factor_id = FactorId(
            pre.factors
                .iter()
                .map(|f| f.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let mut scope = Vec::new();
        collect_expr_vars(pre, prior_mean, &mut scope);
        collect_expr_vars(pre, prior_sd, &mut scope);
        collect_expr_vars(pre, obs_sd, &mut scope);
        scope.sort_unstable();
        scope.dedup();

        // Record the exact marginal log-normalizer placeholder expression node
        let span = prior_factor.span.merge(obs_factor.span);
        let marg_expr = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new("logquad.block_diag_marginal"),
                args: vec![prior_mean, prior_sd, obs_sd],
            },
            span,
        );
        post.factors.push(Factor {
            id: next_factor_id,
            plates: Vec::new(),
            kind: FactorKind::Potential {
                expr: marg_expr,
                scope,
                role: numenomics_model::PotentialRole::Raw,
            },
            modifier: None,
            span,
        });

        let obs_var_expr = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(obs_var),
                dims: Vec::new(),
            },
            span,
        );
        let index_map_expr = match obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(index_map_var),
                    dims: Vec::new(),
                },
                span,
            )),
        };

        let mut prec_args = vec![prior_sd, obs_sd];
        if let Some(idx_e) = index_map_expr {
            prec_args.push(idx_e);
        }
        let reconstruct_precision = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new(KERNEL_LOGQUAD_COND_PREC),
                args: prec_args,
            },
            span,
        );

        let mut lin_args = vec![obs_var_expr, prior_mean, prior_sd, obs_sd];
        if let Some(idx_e) = index_map_expr {
            lin_args.push(idx_e);
        }
        let reconstruct_linear = post.exprs.push(
            ExprKind::Call {
                kernel: numenomics_model::KernelId::new(KERNEL_LOGQUAD_COND_LINEAR),
                args: lin_args,
            },
            span,
        );

        let witness = LogQuadBlockDiagWitness {
            eliminated_var: var.id,
            plate_dim,
            prior_factor_id: prior_factor.id,
            obs_factor_id: obs_factor.id,
            obs_index: obs_index.clone(),
            prior_mean,
            prior_sd,
            obs_var,
            obs_sd,
            marginal_factor_id: next_factor_id,
            precision_tono_cert: emit_block_diag_precision_cert(),
            reconstruct_precision,
            reconstruct_linear,
        };

        let cert = RewriteCertificate::seal(
            RULE_LOGQUAD_BLOCK_DIAG,
            THEOREM_LOGQUAD_BLOCK_DIAG,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::LogQuadBlockDiag(witness),
        );

        // Trusted replay verification!
        verify_certificate(pre, &post, &cert)?;

        let plate_dim_name = pre
            .dims
            .iter()
            .find(|d| d.id == plate_dim)
            .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());
        let (obs_dim_name, index_map_name) = match obs_index {
            ObsIndexSpec::DirectPlate => (plate_dim_name.clone(), None),
            ObsIndexSpec::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                let od = pre
                    .dims
                    .iter()
                    .find(|d| d.id == obs_dim)
                    .map_or_else(|| format!("dim_{}", obs_dim.0), |d| d.name.clone());
                let im = pre
                    .data_vars
                    .iter()
                    .find(|v| v.id == index_map_var)
                    .map(|v| v.name.clone());
                (od, im)
            }
        };
        let obs_var_name = pre
            .data_vars
            .iter()
            .find(|v| v.id == obs_var)
            .map_or_else(|| format!("var_{}", obs_var.0), |v| v.name.clone());

        let cond_prec = LinOp::BlockDiag {
            dim: plate_dim,
            block: Box::new(LinOp::Diag {
                dim: plate_dim,
                diag: reconstruct_precision,
            }),
        };
        let reconstruct = Kernel::new(KernelKind::GaussianConditional {
            eliminated: vec![var.id],
            precision: cond_prec,
            linear: reconstruct_linear,
        });

        let short_hash = &cert.digest.to_hex()[..6];
        let decision = Decision {
            pass: 4,
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
            status: DecisionStatus::Fired,
            reason: format!(
                "{}[{plate_dim_name}], solver=BlockDiag, cert=Proved@{short_hash}",
                var.name
            ),
            spans: vec![prior_factor.span, obs_factor.span],
            predicted_cost: Some(1.0),
        };

        let rewrite = Rewrite {
            post,
            reconstruct,
            rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
            evidence: Evidence::Proved {
                theorem: THEOREM_LOGQUAD_BLOCK_DIAG.to_owned(),
                witness_hash: cert.digest,
            },
            explain: decision,
        };

        return Ok(Some(BlockDiagElimination {
            eliminated_name: var.name.clone(),
            eliminated_var: var.id,
            plate_dim_name,
            plate_dim,
            obs_dim_name,
            obs_index,
            index_map_name,
            obs_var_name,
            prior_mean,
            prior_sd,
            obs_sd,
            is_non_centered: false,
            certificate: cert,
            rewrite,
        }));
    }

    Ok(None)
}

fn find_prior_normal(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId, ExprId)> {
    for factor in &d.factors {
        if factor.plates != [plate_dim] || factor.modifier.is_some() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &factor.kind
            && args.len() == 2
            && matches_plate_gather(d, *value, var, plate_dim)
        {
            return Some((factor, args[0], args[1]));
        }
    }
    None
}

fn find_obs_normal(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, VarId, ExprId, ObsIndexSpec)> {
    for factor in &d.factors {
        if factor.plates.len() != 1 || factor.modifier.is_some() {
            continue;
        }
        let obs_plate = factor.plates[0];
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &factor.kind
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let Some(obs_var) = extract_plate_gather_var(d, *value, obs_plate) else {
            continue;
        };
        if !d
            .data_vars
            .iter()
            .any(|v| v.id == obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            continue;
        }
        if obs_plate == plate_dim && matches_plate_gather(d, args[0], var, plate_dim) {
            return Some((factor, obs_var, args[1], ObsIndexSpec::DirectPlate));
        }
        if let Some(index_map_var) = extract_indexed_gather(d, args[0], var, plate_dim, obs_plate) {
            return Some((
                factor,
                obs_var,
                args[1],
                ObsIndexSpec::IndexedMap {
                    obs_dim: obs_plate,
                    index_map_var,
                },
            ));
        }
    }
    None
}

fn matches_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    extract_plate_gather_var(d, expr, dim) == Some(var)
}

fn extract_plate_gather_var(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::PlateIndex(p),
        ..
    } = d.exprs.get(index)?.kind
    else {
        return None;
    };
    (p == dim).then_some(vid)
}

fn extract_indexed_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    plate_dim: DimId,
    obs_dim: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if dim != plate_dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    if vid != var {
        return None;
    }
    let index_map_var = extract_plate_gather_var(d, index, obs_dim)?;
    d.data_vars
        .iter()
        .any(|v| {
            v.id == index_map_var && v.ty.dtype == Dtype::Index(plate_dim) && v.ty.dims == [obs_dim]
        })
        .then_some(index_map_var)
}

pub(crate) fn support_bounds_use_var(d: &Density<Constrained>, target: VarId) -> bool {
    d.state_vars
        .iter()
        .chain(&d.deterministic_vars)
        .filter(|v| v.id != target)
        .any(|v| {
            v.ty.support
                .bound_exprs()
                .into_iter()
                .any(|e| expr_uses_var(d, e, target))
        })
}

fn const_f64(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    match d.exprs.get(expr).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } if v.is_finite() => Some(*v),
        #[allow(clippy::cast_precision_loss)]
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => Some(*v as f64),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => const_f64(d, args[0]).map(|v| -v),
        _ => None,
    }
}

fn is_even_positive_int_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        }) => *v > 0 && *v % 2 == 0,
        Some(ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        }) => v.is_finite() && *v > 0.0 && v.fract() == 0.0 && (*v / 2.0).fract() == 0.0,
        _ => false,
    }
}

/// Conservative positivity check matching `numenomics_cert::is_algebraically_positive`.
///
/// Used by Pass 3/4/5 certificate emitters so every emitted rewrite certificate is
/// guaranteed to pass `numenomics-cert` verification. For Pass 6 lowering optimizations
/// (guard elision / `IrFactorKind::Normal`), use [`is_provably_positive_expr`].
pub(crate) fn is_positive_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let const_real = |e: ExprId| match d.exprs.get(e).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(c)),
            ..
        }) if c.is_finite() => Some(*c),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(c)),
            ..
        }) =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*c as f64)
        }
        _ => None,
    };
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| match v.ty.support {
                Support::Lower(lo) => const_real(lo).is_some_and(|c| c >= 0.0),
                Support::Interval(lo, hi) => matches!(
                    (const_real(lo), const_real(hi)),
                    (Some(a), Some(b)) if a >= 0.0 && b > a
                ),
                _ => false,
            }),
        ExprKind::Gather { source, .. } => is_positive_expr(d, *source),
        _ => false,
    }
}

/// Returns `true` iff `expr` is mathematically provably strictly positive (`> 0`) for
/// every finite unconstrained parameter vector and the bound data values in `positive_data_vars`.
///
/// Soundness invariants:
/// - Never trusts unchecked `Support` annotations on `deterministic_vars` (strictly proved
///   from `init`) or `data_vars` (strictly proved from actual bound values in `positive_data_vars`).
/// - Only trusts `Support::Lower(>= 0)` / `Support::Interval(lo >= 0, hi > lo)` / `Support::Simplex`
///   on `state_vars` when `trust_param_supports` is `true` (unconstrained coordinates where
///   Pass 6 bijectors enforce the declared support).
/// - Never returns `true` for an expression that can evaluate to `<= 0` on finite unconstrained
///   inputs (`sqrt(x)` requires `x > 0`, not `x >= 0`; `a - b` is rejected; `Pow` requires a
///   finite constant exponent; `Scan` requires both `init > 0` and an inductive proof that
///   `body > 0` whenever `carry_var > 0`).
/// - Runs in O(N) time via memoized single-pass `(is_positive, is_nonneg)` classification.
pub(crate) fn is_provably_positive_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    positive_data_vars: &BTreeSet<VarId>,
    trust_param_supports: bool,
) -> bool {
    let ctx = PositivityCtx {
        d,
        positive_data_vars,
        trust_param_supports,
    };
    let mut visited = BTreeSet::new();
    let mut assumed_positive = BTreeSet::new();
    let mut memo = HashMap::new();
    let mut hit_cycle = false;
    ctx.classify(
        expr,
        &mut visited,
        &mut assumed_positive,
        &mut memo,
        &mut hit_cycle,
    )
    .0
}

struct PositivityCtx<'a> {
    d: &'a Density<Constrained>,
    positive_data_vars: &'a BTreeSet<VarId>,
    trust_param_supports: bool,
}

impl PositivityCtx<'_> {
    fn support_is_positive(
        &self,
        support: &Support,
        visited: &mut BTreeSet<VarId>,
        assumed_positive: &mut BTreeSet<VarId>,
        memo: &mut HashMap<ExprId, (bool, bool)>,
        hit_cycle: &mut bool,
    ) -> bool {
        match support {
            // Open lower bound `(lo, +inf)` is enforced by `LowerExp` (`lo + exp(u) > lo`)
            // and `RefInterpreter::check_supports` (`x <= lo => OutsideSupport`), so any
            // `lo >= 0` guarantees strict positivity `x > 0`.
            Support::Lower(lo) => {
                const_f64(self.d, *lo).is_some_and(|c| c >= 0.0)
                    || self
                        .classify(*lo, visited, assumed_positive, memo, hit_cycle)
                        .1
            }
            // Open interval `(lo, hi)` guarantees `x > lo >= 0` on all valid points; reject
            // statically degenerate intervals `hi <= lo`.
            Support::Interval(lo, hi) => {
                let lo_nonneg = const_f64(self.d, *lo).is_some_and(|c| c >= 0.0)
                    || self
                        .classify(*lo, visited, assumed_positive, memo, hit_cycle)
                        .1;
                if !lo_nonneg {
                    return false;
                }
                if let (Some(a), Some(b)) = (const_f64(self.d, *lo), const_f64(self.d, *hi)) {
                    b > a
                } else {
                    true
                }
            }
            Support::Simplex(_) | Support::PositiveOrdered(_) => true,
            _ => false,
        }
    }

    /// Returns `(is_strictly_positive, is_nonnegative)` in O(N) via `memo`.
    /// Invariant: whenever `.0` is `true`, `.1` is also `true`.
    #[allow(clippy::too_many_lines)]
    fn classify(
        &self,
        expr: ExprId,
        visited: &mut BTreeSet<VarId>,
        assumed_positive: &mut BTreeSet<VarId>,
        memo: &mut HashMap<ExprId, (bool, bool)>,
        hit_cycle: &mut bool,
    ) -> (bool, bool) {
        if let Some(&cached) = memo.get(&expr) {
            return cached;
        }
        let Some(node) = self.d.exprs.get(expr) else {
            return (false, false);
        };
        let mut local_cycle = false;
        let res = match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => {
                if v.is_finite() {
                    (*v > 0.0, *v >= 0.0)
                } else {
                    (false, false)
                }
            }
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => (*v > 0, *v >= 0),
            ExprKind::Atom {
                atom: Atom::PlateIndex(_),
                ..
            } => (false, true),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if assumed_positive.contains(vid) {
                    (true, true)
                } else if let Some(dv) = self.d.deterministic_vars.iter().find(|v| v.id == *vid) {
                    // Never trust declared `Support` on deterministic vars; prove strictly from `init`.
                    if visited.insert(*vid) {
                        let out = dv.init.map_or((false, false), |e| {
                            self.classify(e, visited, assumed_positive, memo, &mut local_cycle)
                        });
                        visited.remove(vid);
                        out
                    } else {
                        local_cycle = true;
                        (false, false)
                    }
                } else if let Some(sv) = self.d.state_vars.iter().find(|v| v.id == *vid) {
                    if !self.trust_param_supports {
                        (false, false)
                    } else if !visited.insert(*vid) {
                        local_cycle = true;
                        (false, false)
                    } else {
                        let is_pos = self.support_is_positive(
                            &sv.ty.support,
                            visited,
                            assumed_positive,
                            memo,
                            &mut local_cycle,
                        );
                        visited.remove(vid);
                        if is_pos {
                            (true, true)
                        } else {
                            (false, matches!(sv.ty.support, Support::Finite(_)))
                        }
                    }
                } else if self.d.data_vars.iter().any(|v| v.id == *vid) {
                    // Never trust unchecked `Support` on data vars; only trust verified bound values.
                    if self.positive_data_vars.contains(vid) {
                        (true, true)
                    } else {
                        (false, false)
                    }
                } else {
                    (false, false)
                }
            }
            ExprKind::Gather { source, .. } => {
                self.classify(*source, visited, assumed_positive, memo, &mut local_cycle)
            }
            ExprKind::Map { op, args } => match op {
                MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid
                    if args.len() == 1 =>
                {
                    (true, true)
                }
                MapOp::Square if args.len() == 1 => {
                    let (pos, _) =
                        self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle);
                    (pos, true)
                }
                MapOp::Abs | MapOp::Relu if args.len() == 1 => (false, true),
                MapOp::Sqrt | MapOp::Expand(_) if args.len() == 1 => {
                    self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle)
                }
                MapOp::Inv if args.len() == 1 => {
                    let (pos, _) =
                        self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle);
                    (pos, pos)
                }
                MapOp::Add if args.len() == 2 => {
                    let (p0, n0) =
                        self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle);
                    let (p1, n1) =
                        self.classify(args[1], visited, assumed_positive, memo, &mut local_cycle);
                    let pos = (p0 && n1) || (n0 && p1);
                    let nonneg = pos || (n0 && n1);
                    (pos, nonneg)
                }
                MapOp::Mul if args.len() == 2 => {
                    let (p0, n0) =
                        self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle);
                    let (p1, n1) =
                        self.classify(args[1], visited, assumed_positive, memo, &mut local_cycle);
                    let pos = p0 && p1;
                    let nonneg = pos || (n0 && n1);
                    (pos, nonneg)
                }
                MapOp::Div if args.len() == 2 => {
                    let (p0, n0) =
                        self.classify(args[0], visited, assumed_positive, memo, &mut local_cycle);
                    let (p1, _) =
                        self.classify(args[1], visited, assumed_positive, memo, &mut local_cycle);
                    let pos = p0 && p1;
                    let nonneg = pos || (n0 && p1);
                    (pos, nonneg)
                }
                MapOp::Pow if args.len() == 2 => {
                    if let Some(exp) = const_f64(self.d, args[1]) {
                        let (p0, n0) = self.classify(
                            args[0],
                            visited,
                            assumed_positive,
                            memo,
                            &mut local_cycle,
                        );
                        if p0 {
                            (true, true)
                        } else if is_even_positive_int_const(self.d, args[1]) || (n0 && exp >= 0.0)
                        {
                            (false, true)
                        } else {
                            (false, false)
                        }
                    } else {
                        (false, false)
                    }
                }
                MapOp::Select if args.len() == 3 => {
                    let (p1, n1) =
                        self.classify(args[1], visited, assumed_positive, memo, &mut local_cycle);
                    let (p2, n2) =
                        self.classify(args[2], visited, assumed_positive, memo, &mut local_cycle);
                    (p1 && p2, n1 && n2)
                }
                _ => (false, false),
            },
            ExprKind::Reduce {
                op: ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Prod | ReduceOp::Min | ReduceOp::Max,
                arg,
                ..
            } => self.classify(*arg, visited, assumed_positive, memo, &mut local_cycle),
            ExprKind::Scan {
                init,
                carry_var,
                body,
                ..
            } => {
                let (init_pos, _) =
                    self.classify(*init, visited, assumed_positive, memo, &mut local_cycle);
                if init_pos {
                    let inserted = assumed_positive.insert(*carry_var);
                    let mut body_memo = HashMap::new();
                    let (body_pos, _) = self.classify(
                        *body,
                        visited,
                        assumed_positive,
                        &mut body_memo,
                        &mut local_cycle,
                    );
                    if inserted {
                        assumed_positive.remove(carry_var);
                    }
                    (body_pos, body_pos)
                } else {
                    (false, false)
                }
            }
            _ => (false, false),
        };
        if local_cycle {
            *hit_cycle = true;
        } else {
            memo.insert(expr, res);
        }
        res
    }
}

fn is_const_scalar_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(_) | Literal::Int(_)),
            ..
        }) => true,
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => is_const_scalar_expr(d, args[0]),
        _ => false,
    }
}

pub(crate) fn is_scalar_prior_param(d: &Density<Constrained>, expr: ExprId) -> bool {
    if is_const_scalar_expr(d, expr) {
        return true;
    }
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .find(|v| v.id == *vid)
            .is_some_and(|v| v.ty.dims.is_empty())
    )
}

/// Reports Pass 4 skip decisions for surviving 1D Gaussian latent variables that
/// could not be eliminated, explicitly flagging GDSEM/heteroscedastic latent-to-scale
/// coupling and distribution modifiers.
pub(crate) fn skipped_logquad_decisions(d: &Density<Constrained>) -> Vec<Decision> {
    let mut decisions = Vec::new();
    for var in &d.state_vars {
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real || var.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = var.ty.dims[0];
        let Some((prior_factor, prior_mean, prior_sd)) = find_prior_normal(d, var.id, plate_dim)
        else {
            if has_modified_prior_normal(d, var.id, plate_dim) {
                decisions.push(Decision {
                    pass: 4,
                    rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                    status: DecisionStatus::Skipped,
                    reason: format!(
                        "{}: skipped: prior factor carries a distribution modifier",
                        var.name
                    ),
                    spans: vec![var.span],
                    predicted_cost: None,
                });
            }
            continue;
        };

        let feeds_scale =
            expr_uses_var(d, prior_sd, var.id) || var_feeds_non_location_or_scale(d, var.id);
        if feeds_scale {
            decisions.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                status: DecisionStatus::Skipped,
                reason: format!(
                    "{}: skipped: latent variable feeds into non-location/scale expression (GDSEM/heteroscedastic coupling)",
                    var.name
                ),
                spans: vec![prior_factor.span],
                predicted_cost: None,
            });
            continue;
        }

        if let Some((obs_factor, _, obs_sd, obs_index)) = find_obs_normal(d, var.id, plate_dim) {
            let reason = if expr_uses_var(d, obs_sd, var.id) {
                format!(
                    "{}: skipped: latent variable feeds into non-location/scale expression (GDSEM/heteroscedastic coupling)",
                    var.name
                )
            } else if expr_uses_var(d, prior_mean, var.id)
                || d.factors.iter().any(|f| {
                    f.id != prior_factor.id
                        && f.id != obs_factor.id
                        && factor_uses_var(d, f, var.id)
                })
            {
                format!(
                    "{}: skipped: latent variable referenced outside conjugate Normal pair",
                    var.name
                )
            } else if !is_scalar_prior_param(d, prior_mean) || !is_scalar_prior_param(d, prior_sd) {
                format!(
                    "{}: skipped: prior mean/sd is not a shared scalar parameter",
                    var.name
                )
            } else if !is_positive_expr(d, prior_sd) || !is_positive_expr(d, obs_sd) {
                format!(
                    "{}: skipped: could not prove strict positivity of scale parameter",
                    var.name
                )
            } else if classify_obs_scale(d, obs_sd, plate_dim, &obs_index).is_none() {
                format!(
                    "{}: skipped: observation scale is not a scalar, `se[i]`, or `se[g[i]]` through the index map of the mean",
                    var.name
                )
            } else {
                continue;
            };
            decisions.push(Decision {
                pass: 4,
                rule: RuleId::new(RULE_LOGQUAD_BLOCK_DIAG),
                status: DecisionStatus::Skipped,
                reason,
                spans: vec![prior_factor.span, obs_factor.span],
                predicted_cost: None,
            });
        }
    }
    decisions
}

fn has_modified_prior_normal(d: &Density<Constrained>, var: VarId, plate_dim: DimId) -> bool {
    d.factors.iter().any(|factor| {
        factor.plates == [plate_dim]
            && factor.modifier.is_some()
            && matches!(
                &factor.kind,
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    role: FactorRole::Latent,
                } if args.len() == 2 && matches_plate_gather(d, *value, var, plate_dim)
            )
    })
}

/// Returns `true` if `target` feeds (directly or through deterministic bindings)
/// into any factor's scale/variance/rate/shape/dispersion parameter, a `DistModifier`,
/// or a `LogQuad` precision operator.
fn var_feeds_non_location_or_scale(d: &Density<Constrained>, target: VarId) -> bool {
    d.factors.iter().any(|factor| {
        if factor.modifier.as_ref().is_some_and(|modifier| {
            modifier
                .exprs()
                .into_iter()
                .any(|e| expr_uses_var(d, e, target))
        }) {
            return true;
        }
        match &factor.kind {
            FactorKind::Dist { family, args, .. } => non_location_args(*family, args)
                .iter()
                .any(|&e| expr_uses_var(d, e, target)),
            FactorKind::LogQuad { precision, .. } => {
                let mut linop_exprs = Vec::new();
                precision.collect_exprs(&mut linop_exprs);
                linop_exprs.iter().any(|&e| expr_uses_var(d, e, target))
            }
            FactorKind::Table { .. } | FactorKind::Potential { .. } => false,
        }
    })
}

fn non_location_args(family: DistFamily, args: &[ExprId]) -> &[ExprId] {
    match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::LogNormal
        | DistFamily::BernoulliLogit
        | DistFamily::PoissonLog => args.get(1..).unwrap_or(&[]),
        DistFamily::BinomialLogit | DistFamily::StudentT => args.get(2..).unwrap_or(&[]),
        _ => args,
    }
}

pub(crate) fn factor_uses_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
    if factor.modifier.as_ref().is_some_and(|modifier| {
        modifier
            .exprs()
            .into_iter()
            .any(|e| expr_uses_var(d, e, target))
    }) {
        return true;
    }
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_uses_var(d, *value, target) || args.iter().any(|&a| expr_uses_var(d, a, target))
        }
        FactorKind::LogQuad {
            block,
            precision,
            linear,
            constant,
        } => {
            let mut linop_exprs = Vec::new();
            precision.collect_exprs(&mut linop_exprs);
            block.contains(&target)
                || expr_uses_var(d, *linear, target)
                || expr_uses_var(d, *constant, target)
                || linop_exprs.iter().any(|&e| expr_uses_var(d, e, target))
        }
        FactorKind::Table {
            finite_vars,
            logits,
        } => finite_vars.contains(&target) || expr_uses_var(d, *logits, target),
        FactorKind::Potential { expr, scope, role } => {
            scope.contains(&target)
                || expr_uses_var(d, *expr, target)
                || matches!(
                    role,
                    numenomics_model::PotentialRole::FlatPrior { target: v }
                        | numenomics_model::PotentialRole::Prior { target: v, .. }
                        if *v == target
                )
                || matches!(
                    role,
                    numenomics_model::PotentialRole::Observed {
                        is_missing,
                        value,
                    } if is_missing.is_some_and(|miss| expr_uses_var(d, miss, target))
                        || value.is_some_and(|val| expr_uses_var(d, val, target))
                )
        }
    }
}

pub(crate) fn expr_uses_var(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    let mut vars = Vec::new();
    collect_expr_vars(d, expr, &mut vars);
    vars.contains(&target)
}

pub(crate) fn collect_expr_vars(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<VarId>) {
    let mut visited = Vec::new();
    collect_expr_vars_inner(d, expr, out, &mut visited);
}

fn collect_expr_vars_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    out: &mut Vec<VarId>,
    visited: &mut Vec<VarId>,
) {
    let Some(node) = d.exprs.get(expr) else {
        return;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            out.push(*vid);
            if visited.contains(vid) {
                return;
            }
            visited.push(*vid);
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                collect_expr_vars_inner(d, init, out, visited);
            }
        }
        ExprKind::Atom { .. } => {}
        ExprKind::Map { args, .. } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
        }
        ExprKind::Call { kernel, args } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = d.user_ode(ode_id)
            {
                collect_expr_vars_inner(d, ode.rhs, out, visited);
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = d.user_algebra(alg_id)
            {
                collect_expr_vars_inner(d, alg.residual, out, visited);
            }
        }
        ExprKind::Reduce { arg, .. } => collect_expr_vars_inner(d, *arg, out, visited),
        ExprKind::Gather { source, index, .. } => {
            collect_expr_vars_inner(d, *source, out, visited);
            collect_expr_vars_inner(d, *index, out, visited);
        }
        ExprKind::Contract { inputs, .. } => {
            for &(e, _) in inputs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            for e in exprs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::Scan { init, body, .. } => {
            collect_expr_vars_inner(d, *init, out, visited);
            collect_expr_vars_inner(d, *body, out, visited);
        }
    }
}

/// Helper for Pass 6 bijector derivation on surviving constrained state variables.
#[must_use]
pub fn derive_bijectors(d: &Density<Constrained>) -> Vec<numenomics_model::BijectorTerm> {
    let mut out = Vec::new();
    for var in &d.state_vars {
        let kind = match var.ty.support {
            Support::Real | Support::Finite(_) => continue,
            Support::Lower(lower) => numenomics_model::BijectorKind::LowerExp { lower },
            Support::Upper(upper) => numenomics_model::BijectorKind::UpperNegExp { upper },
            Support::Interval(lower, upper) => {
                numenomics_model::BijectorKind::IntervalLogit { lower, upper }
            }
            Support::Ordered(dim) => numenomics_model::BijectorKind::OrderedExp { dim },
            Support::PositiveOrdered(dim) => {
                numenomics_model::BijectorKind::PositiveOrdered { dim }
            }
            Support::Simplex(dim) => numenomics_model::BijectorKind::Simplex { dim },
            Support::ZeroSum(dim) => numenomics_model::BijectorKind::ZeroSum { dim },
            Support::CholCorr(dim) => numenomics_model::BijectorKind::CholCorr { dim },
            Support::CholCov(rows, cols) => numenomics_model::BijectorKind::SpdChol { rows, cols },
            Support::Spd(dim) => numenomics_model::BijectorKind::Spd { dim },
            Support::UnitVector(dim) => numenomics_model::BijectorKind::UnitVector { dim },
        };
        out.push(numenomics_model::BijectorTerm {
            var: var.id,
            bijector: kind,
            span: var.span,
        });
    }
    out
}

/// Returns the span of an expression node or synthetic span.
#[must_use]
pub fn expr_span(d: &Density<Constrained>, expr: ExprId) -> SourceSpan {
    d.exprs.get(expr).map_or(SourceSpan::SYNTHETIC, |n| n.span)
}

#[cfg(test)]
mod tests {
    use super::is_provably_positive_expr;
    use numenomics_model::{
        Atom, Constrained, Density, DimId, Dtype, ExprKind, ExprStore, Literal, MapOp, Model,
        ReduceOp, ScanOutput, SourceSpan, Stage, Support, Ty, VarDecl, VarId, VarKind,
    };

    fn empty_density() -> Density<Constrained> {
        Model::new("is_positive_test", None, SourceSpan::SYNTHETIC).to_constrained_density()
    }

    fn real_var(id: u32, name: &str, kind: VarKind, support: Support, dims: Vec<DimId>) -> VarDecl {
        VarDecl {
            id: VarId(id),
            name: name.to_owned(),
            kind,
            ty: Ty {
                dtype: Dtype::Real,
                dims,
                support,
                stage: match kind {
                    VarKind::Data => Stage::Data,
                    VarKind::Param | VarKind::Deterministic | VarKind::Local => Stage::Param,
                },
            },
            init: None,
            span: SourceSpan::SYNTHETIC,
        }
    }

    fn push(exprs: &mut ExprStore, kind: ExprKind) -> numenomics_model::ExprId {
        exprs.push(kind, SourceSpan::SYNTHETIC)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn is_positive_expr_positive_and_negative_cases() {
        let mut d = empty_density();
        let dim_t = DimId(0);
        let dim_k = DimId(1);

        let c_zero = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: vec![],
            },
        );
        let c_one = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: vec![],
            },
        );
        let c_two = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(2)),
                dims: vec![],
            },
        );
        let c_neg = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-1.0)),
                dims: vec![],
            },
        );
        let c_nan = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(f64::NAN)),
                dims: vec![],
            },
        );
        let c_inf = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(f64::INFINITY)),
                dims: vec![],
            },
        );
        let c_fill_pos = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(0.5),
                },
                dims: vec![dim_t],
            },
        );
        let c_fill_zero = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(0.0),
                },
                dims: vec![dim_t],
            },
        );
        let plate_t = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim_t),
                dims: vec![],
            },
        );

        // State vars with various supports.
        let x_real_id = VarId(0);
        let s_pos_id = VarId(1);
        let s_unit_id = VarId(2);
        let s_simplex_id = VarId(3);
        let s_lower_neg_id = VarId(4);
        let s_bad_interval_id = VarId(5);
        let s_pos_vec_id = VarId(6);
        let y_data_id = VarId(7);

        let x_real_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(x_real_id),
                dims: vec![],
            },
        );
        let s_pos_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_pos_id),
                dims: vec![],
            },
        );
        let s_unit_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_unit_id),
                dims: vec![],
            },
        );
        let s_simplex_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_simplex_id),
                dims: vec![],
            },
        );
        let s_lower_neg_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_lower_neg_id),
                dims: vec![],
            },
        );
        let s_bad_interval_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_bad_interval_id),
                dims: vec![],
            },
        );
        let s_pos_vec_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_pos_vec_id),
                dims: vec![],
            },
        );
        let y_data_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(y_data_id),
                dims: vec![],
            },
        );

        // Dependent upper bound `interval(0, 1 - s_unit)` like `garch11.beta1`.
        let one_minus_unit = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![c_one, s_unit_ref],
            },
        );
        let s_dep_interval_id = VarId(8);
        let s_dep_interval_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(s_dep_interval_id),
                dims: vec![],
            },
        );

        d.state_vars.extend([
            real_var(0, "x", VarKind::Param, Support::Real, vec![]),
            real_var(1, "s_pos", VarKind::Param, Support::Lower(c_zero), vec![]),
            real_var(
                2,
                "s_unit",
                VarKind::Param,
                Support::Interval(c_zero, c_one),
                vec![],
            ),
            real_var(
                3,
                "s_simplex",
                VarKind::Param,
                Support::Simplex(dim_k),
                vec![dim_k],
            ),
            real_var(
                4,
                "s_lower_neg",
                VarKind::Param,
                Support::Lower(c_neg),
                vec![],
            ),
            real_var(
                5,
                "s_bad_interval",
                VarKind::Param,
                Support::Interval(c_one, c_one),
                vec![],
            ),
            real_var(
                6,
                "s_pos_vec",
                VarKind::Param,
                Support::Lower(c_zero),
                vec![dim_t],
            ),
            real_var(
                8,
                "beta1",
                VarKind::Param,
                Support::Interval(c_zero, one_minus_unit),
                vec![],
            ),
        ]);
        d.data_vars
            .push(real_var(7, "y", VarKind::Data, Support::Real, vec![dim_t]));

        // Unary positive ops.
        let exp_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Exp,
                args: vec![x_real_ref],
            },
        );
        let sp_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Softplus,
                args: vec![x_real_ref],
            },
        );
        let l1pe_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Log1pExp,
                args: vec![x_real_ref],
            },
        );
        let sig_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sigmoid,
                args: vec![x_real_ref],
            },
        );

        // Deterministic variable chasing (`det_pos = exp(x)`, `det_chain = det_pos + 1`).
        let det_pos_id = VarId(20);
        let det_pos_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(det_pos_id),
                dims: vec![],
            },
        );
        let det_chain_id = VarId(21);
        let det_chain_init = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![det_pos_ref, c_one],
            },
        );
        let det_chain_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(det_chain_id),
                dims: vec![],
            },
        );
        // Cyclic deterministic variable (must return false cleanly without recursing forever).
        let det_cyc_id = VarId(22);
        let det_cyc_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(det_cyc_id),
                dims: vec![],
            },
        );
        let det_cyc_init = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![det_cyc_ref, c_one],
            },
        );

        let mut det_pos = real_var(20, "det_pos", VarKind::Deterministic, Support::Real, vec![]);
        det_pos.init = Some(exp_x);
        let mut det_chain = real_var(
            21,
            "det_chain",
            VarKind::Deterministic,
            Support::Real,
            vec![],
        );
        det_chain.init = Some(det_chain_init);
        let mut det_cyc = real_var(22, "det_cyc", VarKind::Deterministic, Support::Real, vec![]);
        det_cyc.init = Some(det_cyc_init);
        d.deterministic_vars.extend([det_pos, det_chain, det_cyc]);

        // Gather on positive expr.
        let gather_pos = push(
            &mut d.exprs,
            ExprKind::Gather {
                source: s_pos_vec_ref,
                dim: dim_t,
                axis: 0,
                index: plate_t,
            },
        );

        // `sqrt` positive vs nonneg-only counterexamples.
        let x_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Pow,
                args: vec![x_real_ref, c_two],
            },
        );
        let abs_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Abs,
                args: vec![x_real_ref],
            },
        );
        let relu_x = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Relu,
                args: vec![x_real_ref],
            },
        );
        let sqrt_pos = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![s_pos_ref],
            },
        );
        let sqrt_real = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![x_real_ref],
            },
        );
        let sqrt_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![x_sq],
            },
        );
        let sqrt_abs = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![abs_x],
            },
        );
        let pos_plus_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![s_pos_ref, x_sq],
            },
        );
        let sqrt_pos_plus_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![pos_plus_sq],
            },
        );

        // Arithmetic counterexamples.
        let pos_sub_pos = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![s_pos_ref, c_one],
            },
        );
        let pos_mul_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![s_pos_ref, x_sq],
            },
        );
        let pos_div_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Div,
                args: vec![s_pos_ref, x_sq],
            },
        );
        let sq_plus_relu = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![x_sq, relu_x],
            },
        );
        let pos_mul_pos = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![s_pos_ref, exp_x],
            },
        );
        let pos_div_pos = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Div,
                args: vec![s_pos_ref, sp_x],
            },
        );
        let red_sum_pos = push(
            &mut d.exprs,
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg: s_pos_vec_ref,
                dims: vec![dim_t],
            },
        );

        // GARCH-like positive Scan:
        // `scan_all t in T init s_pos with |prev| select(t == 0, s_pos, sqrt(s_pos + s_unit * (y[t] - x)^2 + beta1 * prev^2))`
        let carry_id = VarId(30);
        let carry_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(carry_id),
                dims: vec![],
            },
        );
        let cond_t0 = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Eq,
                args: vec![plate_t, c_zero],
            },
        );
        let y_t = push(
            &mut d.exprs,
            ExprKind::Gather {
                source: y_data_ref,
                dim: dim_t,
                axis: 0,
                index: plate_t,
            },
        );
        let resid = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![y_t, x_real_ref],
            },
        );
        let resid_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Pow,
                args: vec![resid, c_two],
            },
        );
        let term1 = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![s_unit_ref, resid_sq],
            },
        );
        let prev_sq = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Pow,
                args: vec![carry_ref, c_two],
            },
        );
        let term2 = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Mul,
                args: vec![s_dep_interval_ref, prev_sq],
            },
        );
        let sum1 = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![s_pos_ref, term1],
            },
        );
        let sum2 = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![sum1, term2],
            },
        );
        let garch_step = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sqrt,
                args: vec![sum2],
            },
        );
        let garch_body = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![cond_t0, s_pos_ref, garch_step],
            },
        );
        let garch_scan = push(
            &mut d.exprs,
            ExprKind::Scan {
                seq_dim: dim_t,
                init: s_pos_ref,
                carry_var: carry_id,
                body: garch_body,
                output: ScanOutput::All,
            },
        );

        // Negative Scan counterexamples.
        let scan_zero_init_body = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![carry_ref, c_one],
            },
        );
        let scan_zero_init = push(
            &mut d.exprs,
            ExprKind::Scan {
                seq_dim: dim_t,
                init: c_zero,
                carry_var: carry_id,
                body: scan_zero_init_body,
                output: ScanOutput::All,
            },
        );
        let scan_sub_body = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Sub,
                args: vec![carry_ref, c_one],
            },
        );
        let scan_sub = push(
            &mut d.exprs,
            ExprKind::Scan {
                seq_dim: dim_t,
                init: c_one,
                carry_var: carry_id,
                body: scan_sub_body,
                output: ScanOutput::Final,
            },
        );
        let select_mixed = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![cond_t0, s_pos_ref, x_real_ref],
            },
        );

        // Deterministic variable with unchecked `Lower(0)` support whose `init` is unconstrained
        // (`s: positive = x` or `s = select(cond, s_pos, -1.0)` inheriting `Lower(0)`): MUST be false!
        let mut det_fake_pos = real_var(
            23,
            "det_fake_pos",
            VarKind::Deterministic,
            Support::Lower(c_zero),
            vec![],
        );
        det_fake_pos.init = Some(x_real_ref);
        let det_fake_pos_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(VarId(23)),
                dims: vec![],
            },
        );
        let select_neg = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Select,
                args: vec![cond_t0, s_pos_ref, c_neg],
            },
        );
        let mut det_select_neg = real_var(
            24,
            "det_select_neg",
            VarKind::Deterministic,
            Support::Lower(c_zero),
            vec![],
        );
        det_select_neg.init = Some(select_neg);
        let det_select_neg_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(VarId(24)),
                dims: vec![],
            },
        );
        d.deterministic_vars.extend([det_fake_pos, det_select_neg]);

        // Data variable with `Lower(0)` support: trusted ONLY when in `positive_data_vars`.
        let pos_data_id = VarId(25);
        d.data_vars.push(real_var(
            25,
            "s_data",
            VarKind::Data,
            Support::Lower(c_zero),
            vec![],
        ));
        let pos_data_ref = push(
            &mut d.exprs,
            ExprKind::Atom {
                atom: Atom::Ref(pos_data_id),
                dims: vec![],
            },
        );

        // Non-constant exponent `Pow(pos, x)`: MUST be false!
        let pow_nonconst_exp = push(
            &mut d.exprs,
            ExprKind::Map {
                op: MapOp::Pow,
                args: vec![s_pos_ref, x_real_ref],
            },
        );

        // 32 left-associated `+ 1.0` terms on unconstrained `x`: O(N) memoization check!
        let mut deep_chain = x_real_ref;
        for _ in 0..32 {
            deep_chain = push(
                &mut d.exprs,
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![deep_chain, c_one],
                },
            );
        }

        let empty_pos_data = std::collections::BTreeSet::new();
        let mut verified_pos_data = std::collections::BTreeSet::new();
        verified_pos_data.insert(pos_data_id);

        // Positive assertions (unconstrained mode, trusting bijector-enforced param supports).
        for (label, expr) in [
            ("const 1.0", c_one),
            ("const 2", c_two),
            ("fill 0.5", c_fill_pos),
            ("Lower(0)", s_pos_ref),
            ("Interval(0, 1)", s_unit_ref),
            ("Interval(0, 1 - unit)", s_dep_interval_ref),
            ("Simplex", s_simplex_ref),
            ("exp(x)", exp_x),
            ("softplus(x)", sp_x),
            ("log1p_exp(x)", l1pe_x),
            ("sigmoid(x)", sig_x),
            ("det_pos = exp(x)", det_pos_ref),
            ("det_chain = det_pos + 1", det_chain_ref),
            ("gather positive", gather_pos),
            ("sqrt(pos)", sqrt_pos),
            ("sqrt(pos + x^2)", sqrt_pos_plus_sq),
            ("pos * exp(x)", pos_mul_pos),
            ("pos / softplus(x)", pos_div_pos),
            ("sum(pos_vec)", red_sum_pos),
            ("garch11 scan", garch_scan),
        ] {
            assert!(
                is_provably_positive_expr(&d, expr, &empty_pos_data, true),
                "expected positive for {label}"
            );
        }

        // Verified bound positive data is accepted, unverified `positive` data is rejected.
        assert!(is_provably_positive_expr(
            &d,
            pos_data_ref,
            &verified_pos_data,
            true
        ));
        assert!(!is_provably_positive_expr(
            &d,
            pos_data_ref,
            &empty_pos_data,
            true
        ));
        // Constrained mode (`trust_param_supports = false`) must not trust parameter `Support`.
        assert!(!is_provably_positive_expr(
            &d,
            s_pos_ref,
            &empty_pos_data,
            false
        ));

        // Negative / soundness counterexample assertions.
        let t0 = std::time::Instant::now();
        for (label, expr) in [
            ("const 0.0", c_zero),
            ("const -1.0", c_neg),
            ("const NaN", c_nan),
            ("const +inf", c_inf),
            ("fill 0.0", c_fill_zero),
            ("plate index", plate_t),
            ("unconstrained real", x_real_ref),
            ("Lower(-1)", s_lower_neg_ref),
            ("degenerate Interval(1, 1)", s_bad_interval_ref),
            ("cyclic det", det_cyc_ref),
            ("det with unchecked Lower(0) = x", det_fake_pos_ref),
            (
                "det with inherited Lower(0) = select(cond, pos, -1)",
                det_select_neg_ref,
            ),
            ("pow with non-const exp", pow_nonconst_exp),
            ("32 left-associated + 1.0 chain", deep_chain),
            ("sqrt(real)", sqrt_real),
            ("sqrt(x^2)", sqrt_sq),
            ("sqrt(abs(x))", sqrt_abs),
            ("pos - 1", pos_sub_pos),
            ("pos * x^2", pos_mul_sq),
            ("pos / x^2", pos_div_sq),
            ("x^2 + relu(x)", sq_plus_relu),
            ("select(cond, pos, real)", select_mixed),
            ("scan with 0 init", scan_zero_init),
            ("scan with sub body", scan_sub),
        ] {
            assert!(
                !is_provably_positive_expr(&d, expr, &empty_pos_data, true),
                "expected NOT positive for {label}"
            );
        }
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(50),
            "positivity analysis took {:?} on 32-deep chain (expected O(N))",
            t0.elapsed()
        );
    }
}
