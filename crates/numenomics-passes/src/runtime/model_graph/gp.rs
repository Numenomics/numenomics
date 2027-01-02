use super::helpers::{extract_root_var_ref, factor_transitively_refs_any};
use super::transport::{
    build_phi_prior_graph, extract_shared_phi_scalar, extract_unit_f_linear_predictor,
    remap_pure_phi_expr,
};
use super::{FgLowerCtx, FgVal};
use numenomics_ir::graph::Expr;
use numenomics_ir::{
    CompiledScalarExpr, EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec, EssAsisPriorParam,
};
use numenomics_model::{
    Atom, BijectorKind, DimId, DistFamily, ExprId, ExprKind, FactorKind, FactorRole, GpKernel,
    LinOp, MapOp, Support, VarId,
};
use std::collections::{BTreeMap, BTreeSet};

impl FgLowerCtx<'_> {
    /// Detect an uncollapsed latent-Gaussian GP / GMRF block with non-Gaussian observation
    /// likelihood (`f ~ mv_normal(μ(φ), K(φ))` or `mv_normal_chol(μ(φ), L(φ))`,
    /// `y | f, φ ~ L(y | f, φ)`) eligible for Cascade Layer-2 `ESS + ASIS` (`C3-A3`).
    ///
    /// Fails closed (`None`) whenever:
    /// - any factor carries an unsupported distribution modifier,
    /// - `dim_f < 4` or `dim_f > 512` or `dim_phi == 0` or `dim_phi > 8`,
    /// - the likelihood is conjugate Gaussian (owned by Pass-4 dense GP / `gp_collapse.rs`),
    /// - any extra factor touches `f`, or `phi_prior_graph` cannot be cleanly compiled.
    #[allow(clippy::too_many_lines)]
    pub(super) fn detect_ess_asis_gp(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<EssAsisGpSpec> {
        const MIN_LATENT_DIM: usize = 4;
        const MAX_LATENT_DIM: usize = 512;
        const MAX_PHI_DIM: usize = 8;

        // Fail closed if any factor in the model carries an unsupported modifier.
        if self.density.factors.iter().any(|f| f.modifier.is_some()) {
            return None;
        }

        // Scan candidate 1D unconstrained `Real[N]` latent Gaussian fields `f`.
        for sv in &self.density.state_vars {
            if !matches!(sv.ty.support, Support::Real) || sv.ty.dims.len() != 1 {
                continue;
            }
            if let Some(bij) = bijector_map.get(&sv.id)
                && !matches!(bij, BijectorKind::Identity)
            {
                continue;
            }
            let f_dim = sv.ty.dims[0];
            let Some(&n_latent) = self.dim_sizes.get(&f_dim) else {
                continue;
            };
            if !(MIN_LATENT_DIM..=MAX_LATENT_DIM).contains(&n_latent) {
                continue;
            }
            let Some(d_phi) = expected_dim.checked_sub(n_latent) else {
                continue;
            };
            if d_phi == 0 || d_phi > MAX_PHI_DIM {
                continue;
            }
            let Some(f_tensor) = self.vars.get(&sv.id) else {
                continue;
            };
            if f_tensor.data.len() != n_latent {
                continue;
            }
            let mut latent_coords = Vec::with_capacity(n_latent);
            let mut ok_slots = true;
            for v in &f_tensor.data {
                if let FgVal::Pure(Expr::Slot(s)) = v {
                    latent_coords.push(*s);
                } else {
                    ok_slots = false;
                    break;
                }
            }
            if !ok_slots || latent_coords.len() != n_latent {
                continue;
            }
            let latent_set: BTreeSet<usize> = latent_coords.iter().copied().collect();
            if latent_set.len() != n_latent {
                continue;
            }
            let phi_coords: Vec<usize> = (0..expected_dim)
                .filter(|c| !latent_set.contains(c))
                .collect();
            if phi_coords.len() != d_phi {
                continue;
            }
            let phi_pos: BTreeMap<usize, usize> = phi_coords
                .iter()
                .enumerate()
                .map(|(k, &c)| (c, k))
                .collect();

            // 1. Find the unique `mv_normal` or `mv_normal_chol` latent prior factor on `sv.id`.
            let mut prior_match: Option<(usize, EssAsisPriorParam, ExprId, ExprId)> = None;
            let mut prior_conflict = false;
            for (fi, f) in self.density.factors.iter().enumerate() {
                if let FactorKind::Dist {
                    role: FactorRole::Latent,
                    family,
                    value,
                    args,
                } = &f.kind
                    && f.plates.is_empty()
                    && args.len() == 2
                    && extract_root_var_ref(self.density, *value) == Some(sv.id)
                {
                    let param = match family {
                        DistFamily::MvNormal => EssAsisPriorParam::Covariance,
                        DistFamily::MvNormalChol => EssAsisPriorParam::Cholesky,
                        _ => {
                            prior_conflict = true;
                            break;
                        }
                    };
                    if prior_match.is_some() {
                        prior_conflict = true;
                        break;
                    }
                    prior_match = Some((fi, param, args[0], args[1]));
                }
            }
            if prior_conflict {
                continue;
            }
            let Some((prior_fidx, prior_param, mean_id, mat_id)) = prior_match else {
                continue;
            };

            // 2. Lower prior mean `μ(φ)` depending solely on `phi_coords`.
            let Ok(mean_t) = self.lower_expr(mean_id) else {
                continue;
            };
            let mean_vals: Vec<Expr> = if mean_t.data.len() == 1 {
                let FgVal::Pure(e) = &mean_t.data[0] else {
                    continue;
                };
                let Some(remapped) = remap_pure_phi_expr(e, &phi_pos) else {
                    continue;
                };
                vec![remapped; n_latent]
            } else if mean_t.data.len() == n_latent {
                let mut out = Vec::with_capacity(n_latent);
                let mut ok = true;
                for v in &mean_t.data {
                    if let FgVal::Pure(e) = v
                        && let Some(remapped) = remap_pure_phi_expr(e, &phi_pos)
                    {
                        out.push(remapped);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                out
            } else {
                continue;
            };
            let mean_exprs: Vec<CompiledScalarExpr> = mean_vals
                .iter()
                .map(CompiledScalarExpr::from_expr)
                .collect();

            // 3. Match covariance `K(φ)` or Cholesky factor `L(φ)`.
            let Some(kernel) = self.match_ess_asis_kernel(mat_id, prior_param, n_latent, &phi_pos)
            else {
                continue;
            };

            // 4. Collect all other factors referencing `sv.id` — must be exactly one non-Gaussian
            //    observed likelihood factor!
            let touching_others: Vec<usize> = self
                .density
                .factors
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    (fi != prior_fidx && factor_transitively_refs_any(self.density, f, &[sv.id]))
                        .then_some(fi)
                })
                .collect();
            if touching_others.len() != 1 {
                continue;
            }
            let lik_fidx = touching_others[0];
            let Some(likelihood) = self.match_ess_asis_likelihood(
                lik_fidx,
                f_dim,
                &latent_coords,
                &latent_set,
                &phi_pos,
            ) else {
                continue;
            };

            // 5. Build `phi_prior_graph` over `0..d_phi` from all `self.fg` factors disjoint from
            //    `latent_set` (captures both `φ` priors and Pass-6 support bijector Jacobians).
            let Some(phi_prior_graph) = build_phi_prior_graph(self.fg, &latent_set, &phi_pos)
            else {
                continue;
            };

            let spec = EssAsisGpSpec::new_unverified(
                n_latent,
                latent_coords,
                phi_coords,
                prior_param,
                mean_exprs,
                kernel,
                likelihood,
                phi_prior_graph,
                None,
                false,
                false,
            );
            if spec.is_valid_partition(expected_dim) && spec.validate_expr_tapes() {
                return Some(spec);
            }
        }
        None
    }

    /// Resolve a deterministic alias chain `Atom::Ref(dv)` -> `dv.init` to inspect its
    /// underlying `LinOp` / `Map` expression tree.
    pub(super) fn unwrap_det_expr(&self, mut expr_id: ExprId) -> ExprId {
        for _ in 0..16 {
            let Some(node) = self.density.exprs.get(expr_id) else {
                break;
            };
            if let ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } = node.kind
                && let Some(dv) = self.density.deterministic_vars.iter().find(|d| d.id == vid)
                && let Some(init) = dv.init
            {
                expr_id = init;
                continue;
            }
            break;
        }
        expr_id
    }

    /// Match a constant nonnegative diagonal jitter vector of length `n_latent` from a
    /// `LinOp::Diag` expression.
    pub(super) fn match_const_diag_jitter(
        &mut self,
        diag_id: ExprId,
        n_latent: usize,
    ) -> Option<Vec<f64>> {
        let t = self.lower_expr(diag_id).ok()?;
        if t.data.len() == 1 {
            let j = t.data[0].as_const()?;
            (j.is_finite() && j >= 0.0).then(|| vec![j; n_latent])
        } else if t.data.len() == n_latent {
            let mut out = Vec::with_capacity(n_latent);
            for v in &t.data {
                let j = v.as_const()?;
                if !j.is_finite() || j < 0.0 {
                    return None;
                }
                out.push(j);
            }
            Some(out)
        } else {
            None
        }
    }

    /// Build a `LinOp::Kernel` + additive diagonal jitter into [`EssAsisKernelSpec`].
    pub(super) fn build_ess_asis_linop_kernel(
        &mut self,
        kernel: GpKernel,
        inputs_id: ExprId,
        params: &[ExprId],
        diag_jitter: Vec<f64>,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        if params.len() != 2 {
            return None;
        }
        let amp_t = self.lower_expr(params[0]).ok()?;
        let ell_t = self.lower_expr(params[1]).ok()?;
        if amp_t.data.len() != 1 || ell_t.data.len() != 1 {
            return None;
        }
        let (FgVal::Pure(amp_e), FgVal::Pure(ell_e)) = (&amp_t.data[0], &ell_t.data[0]) else {
            return None;
        };
        let amp_phi = remap_pure_phi_expr(amp_e, phi_pos)?;
        let ell_phi = remap_pure_phi_expr(ell_e, phi_pos)?;
        let amplitude_expr = CompiledScalarExpr::from_expr(&amp_phi);
        let length_scale_expr = CompiledScalarExpr::from_expr(&ell_phi);

        let inp_t = self.lower_expr(inputs_id).ok()?;
        let (rows, cols) = match inp_t.shape.as_slice() {
            [r] if *r == n_latent => (*r, 1_usize),
            [r, c] if *r == n_latent && *c >= 1 => (*r, *c),
            _ => return None,
        };
        let mut coords = Vec::with_capacity(rows * cols);
        for v in &inp_t.data {
            let x = v.as_const()?;
            if !x.is_finite() {
                return None;
            }
            coords.push(x);
        }
        let mut sq_dist = vec![0.0_f64; n_latent * n_latent];
        for i in 0..n_latent {
            for j in 0..i {
                let mut s2 = 0.0_f64;
                for k in 0..cols {
                    let d = coords[i * cols + k] - coords[j * cols + k];
                    s2 += d * d;
                }
                sq_dist[i * n_latent + j] = s2;
                sq_dist[j * n_latent + i] = s2;
            }
        }
        match kernel {
            GpKernel::Rbf => Some(EssAsisKernelSpec::Rbf {
                sq_dist,
                diag_jitter,
                amplitude_expr,
                length_scale_expr,
            }),
            GpKernel::Matern32 => {
                let dist = sq_dist.into_iter().map(f64::sqrt).collect();
                Some(EssAsisKernelSpec::Matern32 {
                    dist,
                    diag_jitter,
                    amplitude_expr,
                    length_scale_expr,
                })
            }
            GpKernel::Matern52 => {
                let dist = sq_dist.into_iter().map(f64::sqrt).collect();
                Some(EssAsisKernelSpec::Matern52 {
                    dist,
                    diag_jitter,
                    amplitude_expr,
                    length_scale_expr,
                })
            }
            _ => None,
        }
    }

    /// Match a GP covariance or Cholesky factor expression into [`EssAsisKernelSpec`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn match_ess_asis_kernel(
        &mut self,
        raw_mat_id: ExprId,
        prior_param: EssAsisPriorParam,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        let mat_id = self.unwrap_det_expr(raw_mat_id);
        let node = self.density.exprs.get(mat_id)?.clone();

        match prior_param {
            EssAsisPriorParam::Covariance => {
                // Case A: `LinOp::Kernel` or `LinOp::Sum([Kernel, Diag])`.
                if let ExprKind::LinOp(lo) = &node.kind {
                    match lo {
                        LinOp::Kernel {
                            kernel,
                            inputs,
                            params,
                            ..
                        } => {
                            return self.build_ess_asis_linop_kernel(
                                *kernel,
                                *inputs,
                                params,
                                vec![0.0; n_latent],
                                n_latent,
                                phi_pos,
                            );
                        }
                        LinOp::Sum(ops) => {
                            let mut kern: Option<(GpKernel, ExprId, Vec<ExprId>)> = None;
                            let mut jitter = vec![0.0_f64; n_latent];
                            let mut ok = true;
                            for op in ops {
                                match op {
                                    LinOp::Kernel {
                                        kernel,
                                        inputs,
                                        params,
                                        ..
                                    } if kern.is_none() => {
                                        kern = Some((*kernel, *inputs, params.clone()));
                                    }
                                    LinOp::Diag { diag, .. } => {
                                        let Some(jv) =
                                            self.match_const_diag_jitter(*diag, n_latent)
                                        else {
                                            ok = false;
                                            break;
                                        };
                                        for (dst, val) in jitter.iter_mut().zip(jv) {
                                            *dst += val;
                                        }
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok && let Some((k, inp, params)) = kern {
                                return self.build_ess_asis_linop_kernel(
                                    k, inp, &params, jitter, n_latent, phi_pos,
                                );
                            }
                        }
                        LinOp::Scale { scalar, op } => {
                            if let LinOp::Dense { matrix, .. } = op.as_ref() {
                                return self.match_scaled_base_matrix(
                                    *scalar,
                                    *matrix,
                                    vec![0.0; n_latent],
                                    false,
                                    n_latent,
                                    phi_pos,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                // Case B: `MapOp::Add(k_expr, diag_expr)` where one operand is `LinOp::Kernel`
                // and the other is `LinOp::Diag`.
                if let ExprKind::Map {
                    op: MapOp::Add,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    let a0 = self.unwrap_det_expr(args[0]);
                    let a1 = self.unwrap_det_expr(args[1]);
                    let k0 = self.density.exprs.get(a0).map(|n| n.kind.clone());
                    let k1 = self.density.exprs.get(a1).map(|n| n.kind.clone());
                    match (k0, k1) {
                        (
                            Some(ExprKind::LinOp(LinOp::Kernel {
                                kernel,
                                inputs,
                                params,
                                ..
                            })),
                            Some(ExprKind::LinOp(LinOp::Diag { diag, .. })),
                        )
                        | (
                            Some(ExprKind::LinOp(LinOp::Diag { diag, .. })),
                            Some(ExprKind::LinOp(LinOp::Kernel {
                                kernel,
                                inputs,
                                params,
                                ..
                            })),
                        ) => {
                            let jitter = self.match_const_diag_jitter(diag, n_latent)?;
                            return self.build_ess_asis_linop_kernel(
                                kernel, inputs, &params, jitter, n_latent, phi_pos,
                            );
                        }
                        _ => {}
                    }
                }
                // Case C: `MapOp::Mul(scale, const_mat)` for scaled constant covariance.
                if let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[0],
                        args[1],
                        vec![0.0; n_latent],
                        false,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[1],
                        args[0],
                        vec![0.0; n_latent],
                        false,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                }
                None
            }
            EssAsisPriorParam::Cholesky => {
                // `scale(φ) * L_0` or `LinOp::Scale(scale, Dense(L_0))` or constant `L_0`.
                if let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[0],
                        args[1],
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[1],
                        args[0],
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                }
                if let ExprKind::LinOp(LinOp::Scale { scalar, op }) = &node.kind
                    && let LinOp::Dense { matrix, .. } = op.as_ref()
                {
                    return self.match_scaled_base_matrix(
                        *scalar,
                        *matrix,
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    );
                }
                None
            }
        }
    }

    pub(super) fn match_scaled_base_matrix(
        &mut self,
        scale_id: ExprId,
        mat_id: ExprId,
        diag_jitter: Vec<f64>,
        is_cholesky: bool,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        let s_t = self.lower_expr(scale_id).ok()?;
        let m_t = self.lower_expr(mat_id).ok()?;
        if s_t.data.len() != 1 || m_t.shape != [n_latent, n_latent] {
            return None;
        }
        let FgVal::Pure(se) = &s_t.data[0] else {
            return None;
        };
        let scale_phi = remap_pure_phi_expr(se, phi_pos)?;
        let mut base_matrix = Vec::with_capacity(n_latent * n_latent);
        for v in &m_t.data {
            let x = v.as_const()?;
            if !x.is_finite() {
                return None;
            }
            base_matrix.push(x);
        }
        if is_cholesky {
            for i in 0..n_latent {
                if base_matrix[i * n_latent + i] <= 0.0
                    || !base_matrix[i * n_latent + i].is_finite()
                {
                    return None;
                }
                for j in (i + 1)..n_latent {
                    if base_matrix[i * n_latent + j].abs() > 1e-12 {
                        return None;
                    }
                }
            }
        }
        Some(EssAsisKernelSpec::ScaledBaseMatrix {
            base_matrix,
            diag_jitter,
            scale_expr: CompiledScalarExpr::from_expr(&scale_phi),
            is_cholesky,
        })
    }

    /// Match a non-Gaussian observed likelihood `y | f, φ ~ L(y | f, φ)` on `f`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn match_ess_asis_likelihood(
        &mut self,
        lik_fidx: usize,
        f_dim: DimId,
        latent_coords: &[usize],
        latent_set: &BTreeSet<usize>,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisLikelihoodSpec> {
        let f = self.density.factors[lik_fidx].clone();
        if f.modifier.is_some() {
            return None;
        }
        let FactorKind::Dist {
            role: FactorRole::Observed,
            family,
            value,
            args,
        } = &f.kind
        else {
            return None;
        };
        if !matches!(
            family,
            DistFamily::PoissonLog
                | DistFamily::BernoulliLogit
                | DistFamily::BinomialLogit
                | DistFamily::StudentT
        ) {
            return None;
        }
        let n = latent_coords.len();
        let is_plated = if f.plates.is_empty() {
            false
        } else if f.plates.len() == 1 && f.plates[0] == f_dim {
            true
        } else {
            return None;
        };

        // Helper to lower a scalar-per-site (plated) or length-N (vectorized) argument.
        let lower_site_vec = |ctx: &mut Self, expr_id: ExprId| -> Option<Vec<FgVal>> {
            if is_plated {
                let prev = ctx.plate_indices.get(&f_dim).copied();
                let mut out = Vec::with_capacity(n);
                let mut ok = true;
                for i in 0..n {
                    ctx.plate_indices.insert(f_dim, i);
                    match ctx.lower_expr(expr_id) {
                        Ok(t) if t.data.len() == 1 => out.push(t.data[0].clone()),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if let Some(p) = prev {
                    ctx.plate_indices.insert(f_dim, p);
                } else {
                    ctx.plate_indices.remove(&f_dim);
                }
                ok.then_some(out)
            } else {
                let t = ctx.lower_expr(expr_id).ok()?;
                if t.data.len() == n {
                    Some(t.data)
                } else if t.data.len() == 1 {
                    Some(vec![t.data[0].clone(); n])
                } else {
                    None
                }
            }
        };

        let y_vals = lower_site_vec(self, *value)?;
        let mut y = Vec::with_capacity(n);
        for v in &y_vals {
            let yv = v.as_const()?;
            if !yv.is_finite() {
                return None;
            }
            y.push(yv);
        }

        // Extract `eta[i] = offset[i] + shared_shift(φ) + 1.0 * f[i]`.
        let extract_etas = |eta_vals: &[FgVal]| -> Option<(Vec<f64>, Option<CompiledScalarExpr>)> {
            let mut offsets = Vec::with_capacity(n);
            let mut shared_shift: Option<Option<Expr>> = None;
            for (i, v) in eta_vals.iter().enumerate() {
                let FgVal::Pure(e) = v else {
                    return None;
                };
                let (off_i, shift_i) =
                    extract_unit_f_linear_predictor(e, latent_coords[i], latent_set, phi_pos)?;
                offsets.push(off_i);
                match &shared_shift {
                    None => shared_shift = Some(shift_i),
                    Some(prev) if prev == &shift_i => {}
                    Some(_) => return None,
                }
            }
            let shift_expr = shared_shift
                .flatten()
                .map(|e| CompiledScalarExpr::from_expr(&e));
            Some((offsets, shift_expr))
        };

        match family {
            DistFamily::PoissonLog if args.len() == 1 => {
                if y.iter().any(|&c| c < 0.0 || c.fract() != 0.0) {
                    return None;
                }
                let eta_vals = lower_site_vec(self, args[0])?;
                let (log_offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::PoissonLog {
                    counts: y,
                    log_offset,
                    linear_shift_expr,
                })
            }
            DistFamily::BernoulliLogit if args.len() == 1 => {
                if y.iter().any(|&c| c != 0.0 && (c - 1.0).abs() != 0.0) {
                    return None;
                }
                let eta_vals = lower_site_vec(self, args[0])?;
                let (offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::BernoulliLogit {
                    y,
                    offset,
                    linear_shift_expr,
                })
            }
            DistFamily::BinomialLogit if args.len() == 2 => {
                let n_vals = lower_site_vec(self, args[0])?;
                let mut trials = Vec::with_capacity(n);
                for (i, v) in n_vals.iter().enumerate() {
                    let tv = v.as_const()?;
                    if !tv.is_finite() || tv < 0.0 || tv.fract() != 0.0 || y[i] < 0.0 || y[i] > tv {
                        return None;
                    }
                    trials.push(tv);
                }
                let eta_vals = lower_site_vec(self, args[1])?;
                let (offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::BinomialLogit {
                    successes: y,
                    trials,
                    offset,
                    linear_shift_expr,
                })
            }
            DistFamily::StudentT if args.len() == 3 => {
                let df_vals = lower_site_vec(self, args[0])?;
                let loc_vals = lower_site_vec(self, args[1])?;
                let scale_vals = lower_site_vec(self, args[2])?;
                let (offset, linear_shift_expr) = extract_etas(&loc_vals)?;
                let df_phi = extract_shared_phi_scalar(&df_vals, phi_pos)?;
                let scale_phi = extract_shared_phi_scalar(&scale_vals, phi_pos)?;
                Some(EssAsisLikelihoodSpec::StudentT {
                    y,
                    offset,
                    df_expr: CompiledScalarExpr::from_expr(&df_phi),
                    scale_expr: CompiledScalarExpr::from_expr(&scale_phi),
                    linear_shift_expr,
                })
            }
            _ => None,
        }
    }
}
