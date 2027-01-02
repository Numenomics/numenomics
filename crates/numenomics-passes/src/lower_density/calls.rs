use super::tensor::{assert_finite_expr, bcast_elem, sum_exprs};
use super::{LowerCtx, MATRIX_STRUCTURE_TOL, SymTensor, WitnessAccum};
use numenomics_core::circulant_gp::{
    CirculantConfig, CirculantEmbedding1D, CirculantEmbedding2D, StationaryKernel,
    detect_uniform_grid_2d_row_major, validate_uniform_grid_1d,
};
use numenomics_core::dense::{matrix_inverse_row_major, qr_thin_row_major};
use numenomics_core::special::HALF_LN_2PI;
use numenomics_ir::density_builder::{BranchCmp, packed_lower_idx};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    CIRCULANT_GP_WHITEN_KERNEL, DensityKernel, DimId, ExprId, GpKernel,
    HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL, LinalgKernel,
    MATRIX_INVERSE_KERNEL, ODE_BDF_TWO_POOL, ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM,
    ODE_RK45_SIR, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL, QR_THIN_Q_KERNEL,
    QR_THIN_R_KERNEL, SCATTER_KERNEL, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VEC_LIKE_KERNEL,
};
use std::f64::consts::PI;

impl LowerCtx<'_> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_call(
        &mut self,
        kernel: &str,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if kernel == VEC_LIKE_KERNEL {
            if args.len() < 2 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expects template vector and at least 1 element"
                ));
            }
            let tmpl = self.lower_expr(args[0])?;
            if tmpl.dims.len() != 1 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` template must be 1D, got shape {:?}",
                    tmpl.shape
                ));
            }
            let expected_len = tmpl.shape[0];
            if args.len() - 1 != expected_len {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expected {expected_len} element(s), got {}",
                    args.len() - 1
                ));
            }
            let mut vals = Vec::with_capacity(expected_len);
            for &a in &args[1..] {
                let t = self.lower_expr(a)?;
                vals.push(t.as_scalar()?.clone());
            }
            return Ok(SymTensor::from_vec(tmpl.dims, tmpl.shape, vals));
        }
        if kernel == SCATTER_KERNEL {
            if args.len() != 3 {
                return Err(format!(
                    "`{SCATTER_KERNEL}` expects 3 arguments (base, indices, values), got {}",
                    args.len()
                ));
            }
            let base = self.lower_expr(args[0])?;
            let indices = self.lower_expr(args[1])?;
            let values = self.lower_expr(args[2])?;
            if base.dims.len() != 1 {
                return Err(format!(
                    "`{SCATTER_KERNEL}` base must be 1D, got shape {:?}",
                    base.shape
                ));
            }
            if indices.data.len() != values.data.len() {
                return Err(format!(
                    "`{SCATTER_KERNEL}` indices len {} != values len {}",
                    indices.data.len(),
                    values.data.len()
                ));
            }
            let len = base.shape[0];
            let mut out = base.data;
            for (idx_e, val_e) in indices.data.iter().zip(values.data) {
                let raw = idx_e
                    .as_const()
                    .ok_or_else(|| format!("`{SCATTER_KERNEL}` requires static/data indices"))?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 || (raw as usize) >= len {
                    return Err(format!(
                        "`{SCATTER_KERNEL}` index {raw} out of bounds for len {len}"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let idx = raw as usize;
                out[idx] = val_e;
            }
            return Ok(SymTensor::from_vec(base.dims, base.shape, out));
        }
        if kernel == QR_THIN_Q_KERNEL || kernel == QR_THIN_R_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|e| {
                    e.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (q, r) = qr_thin_row_major(mat.shape[0], mat.shape[1], &raw)
                .map_err(|e| format!("`{kernel}`: {e}"))?;
            if kernel == QR_THIN_Q_KERNEL {
                return Ok(SymTensor::from_vec(
                    mat.dims,
                    mat.shape,
                    q.into_iter().map(Expr::c).collect(),
                ));
            }
            let k_dim = mat.dims[1];
            let k_len = mat.shape[1];
            return Ok(SymTensor::from_vec(
                vec![k_dim, k_dim],
                vec![k_len, k_len],
                r.into_iter().map(Expr::c).collect(),
            ));
        }
        if kernel == THIN_QR_Q_AST_KERNEL
            || kernel == THIN_QR_R_AST_INV_KERNEL
            || kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL
        {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let (dims, shape, report) = self.get_or_compute_thin_qr(args[0], kernel)?;
            if kernel == THIN_QR_Q_AST_KERNEL {
                return Ok(SymTensor::from_vec(
                    dims.clone(),
                    shape.clone(),
                    report.q_ast.iter().copied().map(Expr::c).collect(),
                ));
            }
            if kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL {
                return Ok(SymTensor::scalar(Expr::c(report.log_abs_det_inv)));
            }
            let k_dim = dims[1];
            let p = shape[1];
            return Ok(SymTensor::from_vec(
                vec![k_dim, k_dim],
                vec![p, p],
                report.r_ast_inv.iter().copied().map(Expr::c).collect(),
            ));
        }
        if kernel == HELMERT_COLLAPSED_PRIOR_KERNEL {
            if args.len() != 5 && args.len() != 6 {
                return Err(format!(
                    "`{HELMERT_COLLAPSED_PRIOR_KERNEL}` expects 5 or 6 args, got {}",
                    args.len()
                ));
            }
            let mu_eff = self.lower_expr(args[0])?.as_scalar()?.clone();
            let u_zs = self.lower_expr(args[1])?;
            let mu_0 = self.lower_expr(args[2])?.as_scalar()?.clone();
            let tau_0 = self.lower_expr(args[3])?.as_scalar()?.clone();
            let sigma = self.lower_expr(args[4])?.as_scalar()?.clone();
            let non_centered_zs = if args.len() == 6 {
                let flag = self
                    .lower_expr(args[5])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!(
                            "`{HELMERT_COLLAPSED_PRIOR_KERNEL}` 6th arg must be a static constant"
                        )
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k == 0 {
                // Empty group dimension (`G = 0`): no group vector `u` or mean `m`;
                // `mu_eff == mu ~ N(mu_0, tau_0^2)` identically.
                let v_tot = self.builder.bind(&tau_0.square())?;
                let diff = mu_eff - mu_0;
                let lp_mu = Expr::c(-HALF_LN_2PI)
                    - Expr::c(0.5) * v_tot.clone().ln()
                    - Expr::c(0.5) * diff.square() / v_tot;
                let total = self.builder.bind(&lp_mu)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let k_f = k as f64;
            let s2 = self.builder.bind(&sigma.clone().square())?;
            let v_tot = self
                .builder
                .bind(&(tau_0.square() + s2.clone() * Expr::c(1.0 / k_f)))?;
            let diff = mu_eff - mu_0;
            let lp_mu = Expr::c(-HALF_LN_2PI)
                - Expr::c(0.5) * v_tot.clone().ln()
                - Expr::c(0.5) * diff.square() / v_tot;
            if k == 1 {
                let total = self.builder.bind(&lp_mu)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let sum_sq = sum_exprs(u_zs.data.into_iter().map(Expr::square).collect());
            let lp_v = if non_centered_zs {
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(0.5) * sum_sq
            } else {
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(g_f) * sigma.ln() - Expr::c(0.5) * sum_sq / s2
            };
            let total = self.builder.bind(&(lp_mu + lp_v))?;
            return Ok(SymTensor::scalar(total));
        }
        if kernel == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
            if args.len() != 2 && args.len() != 3 {
                return Err(format!(
                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` expects 2 or 3 args, got {}",
                    args.len()
                ));
            }
            let u_zs = self.lower_expr(args[0])?;
            let sigma = self.lower_expr(args[1])?.as_scalar()?.clone();
            let non_centered_zs = if args.len() == 3 {
                let flag = self
                    .lower_expr(args[2])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!(
                            "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` 3rd arg must be a static constant"
                        )
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k <= 1 {
                let guard = if sigma.as_const().is_some() {
                    Expr::c(0.0)
                } else {
                    sigma.apply(UnOp::AssertPosFinite)
                };
                let total = self.builder.bind(&guard)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let sum_sq = sum_exprs(u_zs.data.into_iter().map(Expr::square).collect());
            let lp_v = if non_centered_zs {
                let guard = if sigma.as_const().is_some() {
                    Expr::c(0.0)
                } else {
                    sigma.apply(UnOp::AssertPosFinite)
                };
                guard + Expr::c(-g_f * HALF_LN_2PI) - Expr::c(0.5) * sum_sq
            } else {
                let s2 = self.builder.bind(&sigma.clone().square())?;
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(g_f) * sigma.ln() - Expr::c(0.5) * sum_sq / s2
            };
            let total = self.builder.bind(&lp_v)?;
            return Ok(SymTensor::scalar(total));
        }
        if kernel == CIRCULANT_GP_WHITEN_KERNEL {
            if args.len() != 10 && args.len() != 11 {
                return Err(format!(
                    "`{CIRCULANT_GP_WHITEN_KERNEL}` expects 10 or 11 args, got {}",
                    args.len()
                ));
            }
            let w_t = self.lower_expr(args[0])?;
            let x_t = self.lower_expr(args[1])?;
            let alpha_t = self.lower_expr(args[2])?;
            let rho_t = self.lower_expr(args[3])?;
            let alpha_e = alpha_t.as_scalar()?;
            let rho_e = rho_t.as_scalar()?;
            let jitter_val = self
                .lower_expr(args[4])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| {
                    format!("`{CIRCULANT_GP_WHITEN_KERNEL}` jitter must be Stage::Data")
                })?;
            let k_tag_f = self
                .lower_expr(args[5])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| {
                    format!("`{CIRCULANT_GP_WHITEN_KERNEL}` kernel tag must be const")
                })?;
            let m1_f = self
                .lower_expr(args[6])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("`{CIRCULANT_GP_WHITEN_KERNEL}` embed_m1 must be const"))?;
            let m2_f = self
                .lower_expr(args[7])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("`{CIRCULANT_GP_WHITEN_KERNEL}` embed_m2 must be const"))?;
            let n1_f = self
                .lower_expr(args[8])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("`{CIRCULANT_GP_WHITEN_KERNEL}` grid_n1 must be const"))?;
            let n2_f = self
                .lower_expr(args[9])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("`{CIRCULANT_GP_WHITEN_KERNEL}` grid_n2 must be const"))?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k_u8 = k_tag_f.round() as u8;
            let gp_kernel = GpKernel::from_tag(k_u8).ok_or_else(|| {
                format!("`{CIRCULANT_GP_WHITEN_KERNEL}` unknown kernel tag {k_u8}")
            })?;
            let stat_kernel = match gp_kernel {
                GpKernel::Rbf => StationaryKernel::Rbf,
                GpKernel::Matern32 => StationaryKernel::Matern32,
                GpKernel::Matern52 => StationaryKernel::Matern52,
                GpKernel::OrnsteinUhlenbeck => StationaryKernel::OrnsteinUhlenbeck,
                GpKernel::Periodic => {
                    if args.len() != 11 {
                        return Err(format!(
                            "`{CIRCULANT_GP_WHITEN_KERNEL}` Periodic kernel expects 11 args"
                        ));
                    }
                    let period_val = self
                        .lower_expr(args[10])?
                        .as_scalar()?
                        .as_const()
                        .ok_or_else(|| {
                            format!(
                                "`{CIRCULANT_GP_WHITEN_KERNEL}` Periodic period must be Stage::Data"
                            )
                        })?;
                    StationaryKernel::Periodic { period: period_val }
                }
                GpKernel::Linear | GpKernel::WhiteNoise => {
                    return Err(format!(
                        "`{CIRCULANT_GP_WHITEN_KERNEL}` unsupported kernel {gp_kernel:?}"
                    ));
                }
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let m1 = m1_f.round() as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let m2 = m2_f.round() as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let grid_n1 = n1_f.round() as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let grid_n2 = n2_f.round() as usize;
            let mut x_coords = Vec::with_capacity(x_t.data.len());
            for elem in &x_t.data {
                let c = elem.as_const().ok_or_else(|| {
                    format!("`{CIRCULANT_GP_WHITEN_KERNEL}` inputs X must be Stage::Data")
                })?;
                x_coords.push(c);
            }
            let latent_dim = *x_t.dims.first().ok_or_else(|| {
                format!("`{CIRCULANT_GP_WHITEN_KERNEL}` inputs X must have >= 1 dim")
            })?;
            let d = x_t.shape[0];
            let cfg = CirculantConfig::non_periodic();
            let alpha_const = alpha_e.as_const();
            let rho_const = rho_e.as_const();
            let out_exprs = if m2 == 0 {
                if grid_n2 != 0 || grid_n1 != d {
                    return Err(format!(
                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 1D bound grid D={d} does not match witness ({grid_n1}, {grid_n2})"
                    ));
                }
                if (x_t.shape.as_slice() != [d] && x_t.shape.as_slice() != [d, 1])
                    || x_coords.len() != d
                {
                    return Err(format!(
                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 1D inputs X must have shape [{d}] or [{d}, 1] (len {d}), got shape {:?} (len {})",
                        x_t.shape,
                        x_coords.len()
                    ));
                }
                let spacing = validate_uniform_grid_1d(&x_coords, cfg.grid_rtol, cfg.grid_atol)
                    .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                if let (Some(ac), Some(rc)) = (alpha_const, rho_const) {
                    let emb = CirculantEmbedding1D::from_uniform_fixed_embed(
                        d,
                        m1,
                        spacing,
                        stat_kernel,
                        ac,
                        rc,
                        jitter_val,
                        false,
                        cfg.min_eig_tol,
                    )
                    .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                    self.builder.circulant_whiten_1d(emb, &w_t.data, None)?
                } else {
                    let base = CirculantEmbedding1D::from_uniform_fixed_embed(
                        d,
                        m1,
                        spacing,
                        stat_kernel,
                        1.0,
                        spacing,
                        jitter_val.max(1e-12),
                        false,
                        cfg.min_eig_tol,
                    )
                    .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                    self.builder.circulant_whiten_1d(
                        base,
                        &w_t.data,
                        Some((alpha_e, rho_e, jitter_val)),
                    )?
                }
            } else {
                if x_t.shape.as_slice() != [d, 2] || d.checked_mul(2) != Some(x_coords.len()) {
                    return Err(format!(
                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 2D inputs X must have shape [{d}, 2] (len {}), got shape {:?} (len {})",
                        d.saturating_mul(2),
                        x_t.shape,
                        x_coords.len()
                    ));
                }
                let (n1, n2, hx, hy) =
                    detect_uniform_grid_2d_row_major(&x_coords, cfg.grid_rtol, cfg.grid_atol)
                        .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                if n1 != grid_n1 || n2 != grid_n2 || n1.checked_mul(n2) != Some(d) {
                    return Err(format!(
                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 2D bound grid ({n1}x{n2}, D={d}) does not match witness ({grid_n1}x{grid_n2})"
                    ));
                }
                if let (Some(ac), Some(rc)) = (alpha_const, rho_const) {
                    let emb = CirculantEmbedding2D::from_uniform_fixed_embed(
                        n1,
                        n2,
                        m1,
                        m2,
                        hx,
                        hy,
                        stat_kernel,
                        ac,
                        rc,
                        jitter_val,
                        false,
                        cfg.min_eig_tol,
                    )
                    .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                    self.builder.circulant_whiten_2d(emb, &w_t.data, None)?
                } else {
                    let base = CirculantEmbedding2D::from_uniform_fixed_embed(
                        n1,
                        n2,
                        m1,
                        m2,
                        hx,
                        hy,
                        stat_kernel,
                        1.0,
                        hx.min(hy),
                        jitter_val.max(1e-12),
                        false,
                        cfg.min_eig_tol,
                    )
                    .map_err(|e| format!("`{CIRCULANT_GP_WHITEN_KERNEL}`: {e}"))?;
                    self.builder.circulant_whiten_2d(
                        base,
                        &w_t.data,
                        Some((alpha_e, rho_e, jitter_val)),
                    )?
                }
            };
            return Ok(SymTensor::from_vec(vec![latent_dim], vec![d], out_exprs));
        }
        if kernel == PARTIAL_CENTER_FWD_KERNEL {
            if args.len() < 4 {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` expects >= 4 args, got {}",
                    args.len()
                ));
            }
            let loc_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let z_t = self.lower_expr(args[2])?;
            let mut alphas = Vec::with_capacity(args.len() - 3);
            for &a in &args[3..] {
                let a_val =
                    self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                        format!("`{PARTIAL_CENTER_FWD_KERNEL}` alpha must be const")
                    })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut out = Vec::with_capacity(g_len);
            for g in 0..g_len {
                let mu_g = bcast_elem(&loc_t, g)?;
                let s_g = bcast_elem(&scale_t, g)?;
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                #[allow(clippy::float_cmp)]
                let scaled_z = if alpha_g == 0.0 {
                    z_t.data[g].clone()
                } else if alpha_g == 1.0 {
                    s_g * z_t.data[g].clone()
                } else {
                    (Expr::c(alpha_g) * s_g.ln()).exp() * z_t.data[g].clone()
                };
                let val = self.builder.bind(&(mu_g + scaled_z))?;
                out.push(val);
            }
            return Ok(SymTensor::from_vec(z_t.dims, z_t.shape, out));
        }
        if kernel == PARTIAL_CENTER_PRIOR_KERNEL {
            if args.len() < 3 {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` expects >= 3 args, got {}",
                    args.len()
                ));
            }
            let z_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let mut alphas = Vec::with_capacity(args.len() - 2);
            for &a in &args[2..] {
                let a_val = self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                    format!("`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha must be const")
                })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut terms = Vec::with_capacity(g_len);
            for g in 0..g_len {
                let s_g = bcast_elem(&scale_t, g)?;
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let one_m_a = 1.0 - alpha_g;
                let z2 = z_t.data[g].clone().square();
                #[allow(clippy::float_cmp)]
                let term = if one_m_a == 0.0 {
                    Expr::c(-HALF_LN_2PI) - Expr::c(0.5) * z2
                } else if one_m_a == 1.0 {
                    Expr::c(-HALF_LN_2PI) - s_g.clone().ln() - Expr::c(0.5) * z2 / s_g.square()
                } else {
                    let ln_s = self.builder.bind(&s_g.ln())?;
                    let inv_var = (Expr::c(-2.0 * one_m_a) * ln_s.clone()).exp();
                    Expr::c(-HALF_LN_2PI) - Expr::c(one_m_a) * ln_s - Expr::c(0.5) * z2 * inv_var
                };
                terms.push(self.builder.bind(&term)?);
            }
            return Ok(SymTensor::scalar(sum_exprs(terms)));
        }
        if kernel == MATRIX_INVERSE_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` expects 1 square matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 || mat.shape[0] != mat.shape[1] {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` requires a 2D square matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|e| {
                    e.as_const().ok_or_else(|| {
                        format!("`{MATRIX_INVERSE_KERNEL}` requires a Static or Data stage matrix")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let inv = matrix_inverse_row_major(mat.shape[0], &raw)
                .map_err(|e| format!("`{MATRIX_INVERSE_KERNEL}`: {e}"))?;
            return Ok(SymTensor::from_vec(
                mat.dims,
                mat.shape,
                inv.into_iter().map(Expr::c).collect(),
            ));
        }
        if let Some(density) = DensityKernel::from_name(kernel) {
            return match density {
                DensityKernel::NormalLpdf => self.lower_normal_lpdf_call(args),
                DensityKernel::MvNormalLpdf => self.lower_mv_normal_lpdf_call(args, false),
                DensityKernel::MvNormalCholLpdf => self.lower_mv_normal_lpdf_call(args, true),
                DensityKernel::MvStudentTLpdf => self.lower_mv_student_t_lpdf_call(args, false),
                DensityKernel::MvStudentTCholLpdf => self.lower_mv_student_t_lpdf_call(args, true),
                DensityKernel::MvNormalMixLpdf => self.lower_mv_normal_mix_lpdf_call(args),
                DensityKernel::MvStudentTMixLpdf => self.lower_mv_student_t_mix_lpdf_call(args),
                DensityKernel::WienerLccdf => self.lower_wiener_lccdf_call(args),
            };
        }
        if let Some(linalg) = LinalgKernel::from_name(kernel) {
            return self.lower_linalg_kernel_call(linalg, args);
        }
        if let Some((stiff, ode_id)) = numenomics_model::parse_user_ode_kernel(kernel) {
            return self.lower_ode_user(kernel, stiff, ode_id, args);
        }
        if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(kernel) {
            return self.lower_algebra_solver_user(kernel, alg_id, args);
        }
        if kernel == ODE_RK45_LOTKA_VOLTERRA {
            return self.lower_ode_rk45_lotka_volterra(args);
        }
        if kernel == ODE_RK45_SIR {
            return self.lower_ode_rk45_sir(args);
        }
        if kernel == ODE_RK45_ONE_COMP_MM {
            return self.lower_ode_rk45_one_comp_mm(args);
        }
        if kernel == ODE_BDF_TWO_POOL {
            return self.lower_ode_bdf_two_pool(args);
        }
        Err(format!(
            "unsupported kernel call `{kernel}` in CompiledDensity lowering"
        ))
    }

    pub(super) fn lower_normal_lpdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err(format!(
                "normal_lpdf expects 3 args (x, mu, sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let mu_t = self.lower_expr(args[1])?;
        let sd_t = self.lower_expr(args[2])?;
        let mut common_dims: Option<&[DimId]> = None;
        for t in [&x_t, &mu_t, &sd_t] {
            if !t.dims.is_empty() {
                if let Some(prev) = common_dims {
                    if prev != t.dims.as_slice() {
                        return Err(format!(
                            "normal_lpdf argument dims {:?} do not match {:?}",
                            t.dims, prev
                        ));
                    }
                } else {
                    common_dims = Some(&t.dims);
                }
            }
        }
        if x_t.data.is_empty() || mu_t.data.is_empty() || sd_t.data.is_empty() {
            return Err("normal_lpdf arguments must be non-empty".to_owned());
        }
        let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
        for (label, len) in [
            ("x", x_t.data.len()),
            ("mu", mu_t.data.len()),
            ("sigma", sd_t.data.len()),
        ] {
            if len != 1 && len != n {
                return Err(format!(
                    "normal_lpdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                ));
            }
        }
        // Lower `normal_lpdf` branchlessly using the first-class `UnOp::AssertPosFinite`
        // domain witness for ALL scales (whether provably positive or unconstrained).
        //
        // Edge-case parity with `RefInterpreter`:
        // - `AssertPosFinite(sd)` evaluates to `0.0` with exact zero derivative for every
        //   finite `sd > 0` (including subnormals down to `5e-324` up to `f64::MAX`), folds
        //   away for constant `sd > 0`, CSEs for shared dynamic `sd`, is preserved with fixed
        //   `+1.0` weight by `ProgramBuilder::linearize` (including under negation, `L - L`,
        //   and `0.0 * L`), and evaluates to `NaN` for `sd <= 0.0`, `sd == +inf`, or `NaN`.
        // - Unlike `cond_or(sd > 0, raw, -inf)` (whose `-inf` fallback is absorbed by
        //   `log_mix(p, -inf, finite)` into a finite value), `NaN` propagates out of `+`,
        //   `-`, `log_mix`, and `log_sum_exp`, causing `CompiledDensity` (`finite_or_rejected`)
        //   to return `Outcome::OutsideSupport` with zeroed gradient in both `eval_value` and
        //   `eval_value_grad`, matching `RefInterpreter` for every non-positive/non-finite scale.
        let mut terms = Vec::with_capacity(n);
        for i in 0..n {
            let x = if x_t.data.len() == 1 {
                &x_t.data[0]
            } else {
                &x_t.data[i]
            };
            let mu = if mu_t.data.len() == 1 {
                &mu_t.data[0]
            } else {
                &mu_t.data[i]
            };
            let sd = if sd_t.data.len() == 1 {
                &sd_t.data[0]
            } else {
                &sd_t.data[i]
            };
            let z = (x.clone() - mu.clone()) / sd.clone();
            let raw = Expr::c(-HALF_LN_2PI) - sd.clone().ln() - Expr::c(0.5) * z.square();
            if sd_t.data.len() == 1 {
                terms.push(raw);
            } else {
                terms.push(raw + sd.clone().apply(UnOp::AssertPosFinite));
            }
        }
        let mut total = sum_exprs(terms);
        if sd_t.data.len() == 1 {
            total = total + sd_t.data[0].clone().apply(UnOp::AssertPosFinite);
        }
        Ok(SymTensor::scalar(self.builder.bind(&total)?))
    }

    pub(super) fn lower_wiener_lccdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 5 {
            return Err(format!(
                "wiener_lccdf expects 5 args (y, alpha, tau, beta, delta), got {}",
                args.len()
            ));
        }
        let y_t = self.lower_expr(args[0])?;
        let alpha_t = self.lower_expr(args[1])?;
        let tau_t = self.lower_expr(args[2])?;
        let beta_t = self.lower_expr(args[3])?;
        let delta_t = self.lower_expr(args[4])?;
        let mut common_dims: Option<&[DimId]> = None;
        for t in [&y_t, &alpha_t, &tau_t, &beta_t, &delta_t] {
            if !t.dims.is_empty() {
                if let Some(prev) = common_dims {
                    if prev != t.dims.as_slice() {
                        return Err(format!(
                            "wiener_lccdf argument dims {:?} do not match {:?}",
                            t.dims, prev
                        ));
                    }
                } else {
                    common_dims = Some(&t.dims);
                }
            }
        }
        if y_t.data.is_empty()
            || alpha_t.data.is_empty()
            || tau_t.data.is_empty()
            || beta_t.data.is_empty()
            || delta_t.data.is_empty()
        {
            return Err("wiener_lccdf arguments must be non-empty".to_owned());
        }
        let n = y_t
            .data
            .len()
            .max(alpha_t.data.len())
            .max(tau_t.data.len())
            .max(beta_t.data.len())
            .max(delta_t.data.len());
        for (label, len) in [
            ("y", y_t.data.len()),
            ("alpha", alpha_t.data.len()),
            ("tau", tau_t.data.len()),
            ("beta", beta_t.data.len()),
            ("delta", delta_t.data.len()),
        ] {
            if len != 1 && len != n {
                return Err(format!(
                    "wiener_lccdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                ));
            }
        }
        let mut terms = Vec::with_capacity(n);
        for i in 0..n {
            let y = if y_t.data.len() == 1 {
                y_t.data[0].clone()
            } else {
                y_t.data[i].clone()
            };
            let alpha = if alpha_t.data.len() == 1 {
                alpha_t.data[0].clone()
            } else {
                alpha_t.data[i].clone()
            };
            let tau = if tau_t.data.len() == 1 {
                tau_t.data[0].clone()
            } else {
                tau_t.data[i].clone()
            };
            let beta = if beta_t.data.len() == 1 {
                beta_t.data[0].clone()
            } else {
                beta_t.data[i].clone()
            };
            let delta = if delta_t.data.len() == 1 {
                delta_t.data[0].clone()
            } else {
                delta_t.data[i].clone()
            };
            terms.push(self.wiener_lccdf_expr(y, alpha, tau, beta, delta)?);
        }
        let total = sum_exprs(terms);
        Ok(SymTensor::scalar(self.builder.bind(&total)?))
    }

    pub(super) fn guard_symmetric_covariance(
        &mut self,
        dim: usize,
        mat: &[Expr],
        mut lp: Expr,
    ) -> Result<Expr, String> {
        for row in 0..dim {
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                let lower_ij = mat[col * dim + row].clone();
                if let (Some(u), Some(l)) = (upper.as_const(), lower_ij.as_const()) {
                    if !u.is_finite()
                        || !l.is_finite()
                        || (u - l).abs() > MATRIX_STRUCTURE_TOL * (1.0 + u.abs().max(l.abs()))
                    {
                        return Ok(Expr::c(f64::NEG_INFINITY));
                    }
                    continue;
                }
                lp = self.cond_or(
                    BranchCmp::Lt,
                    upper.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                lp = self.cond_or(
                    BranchCmp::Lt,
                    lower_ij.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                let diff = (upper.clone() - lower_ij.clone()).abs();
                let upper_abs = upper.clone().abs();
                let lower_abs = lower_ij.clone().abs();
                let max_abs = self.cond_or(
                    BranchCmp::Gt,
                    upper_abs.clone(),
                    lower_abs.clone(),
                    upper_abs,
                    lower_abs,
                )?;
                let tol = Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * max_abs;
                lp = self.cond_or(BranchCmp::Le, diff, tol, lp, Expr::c(f64::NEG_INFINITY))?;
            }
        }
        Ok(lp)
    }

    pub(super) fn guard_lower_triangular_chol(
        &mut self,
        dim: usize,
        mat: &[Expr],
        mut lp: Expr,
    ) -> Result<Expr, String> {
        for row in 0..dim {
            let diag = mat[row * dim + row].clone();
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                // Structurally zero upper-triangle entries (e.g. from `chol_corr` / `spd_chol`)
                // satisfy `|0| <= tol` unconditionally without emitting a `CondBranch`.
                if upper.as_const() == Some(0.0) {
                    continue;
                }
                let diag_col = mat[col * dim + col].clone();
                lp = self.cond_or(
                    BranchCmp::Lt,
                    upper.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                let da = diag.clone().abs();
                let db = diag_col.abs();
                let diag_scale = self.cond_or(BranchCmp::Gt, da.clone(), db.clone(), da, db)?;
                let tol =
                    Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * diag_scale;
                lp = self.cond_or(
                    BranchCmp::Le,
                    upper.abs(),
                    tol,
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
            }
        }
        Ok(lp)
    }

    /// Validates and prepares the packed lower-triangular Cholesky factor `L` for `mv_normal`
    /// (`is_chol == false`, symmetric SPD covariance) or `mv_normal_chol` (`is_chol == true`,
    /// lower-triangular positive-diagonal factor).
    ///
    /// Returns `Ok(None)` when a constant matrix statically violates symmetry, lower-triangularity,
    /// finiteness, or positive-definiteness; otherwise returns `Ok(Some((l_packed, all_const)))`.
    pub(super) fn prepare_mv_normal_chol(
        &mut self,
        dim: usize,
        mat: &[Expr],
        is_chol: bool,
    ) -> Result<Option<(Vec<Expr>, bool)>, String> {
        if is_chol {
            let mut all_c = true;
            let mut const_mat = Vec::with_capacity(dim * dim);
            let mut packed = Vec::with_capacity(dim * (dim + 1) / 2);
            for row in 0..dim {
                for col in 0..dim {
                    if let Some(val) = mat[row * dim + col].as_const() {
                        const_mat.push(val);
                    } else {
                        all_c = false;
                    }
                    if col <= row {
                        packed.push(mat[row * dim + col].clone());
                    }
                }
            }
            if all_c {
                if const_mat.iter().any(|v| !v.is_finite()) {
                    return Ok(None);
                }
                for row in 0..dim {
                    let diag_r = const_mat[row * dim + row];
                    if diag_r <= 0.0 {
                        return Ok(None);
                    }
                    for col in (row + 1)..dim {
                        let upper = const_mat[row * dim + col];
                        let diag_c = const_mat[col * dim + col];
                        let diag_scale = diag_r.abs().max(diag_c.abs());
                        if upper.abs() > MATRIX_STRUCTURE_TOL * (1.0 + diag_scale) {
                            return Ok(None);
                        }
                    }
                }
            }
            Ok(Some((packed, all_c)))
        } else {
            self.cholesky_lower_packed_or_const(dim, mat)
        }
    }

    pub(super) fn guard_mv_normal_matrix(
        &mut self,
        dim: usize,
        mat: &[Expr],
        is_chol: bool,
        lp: Expr,
    ) -> Result<Expr, String> {
        if is_chol {
            self.guard_lower_triangular_chol(dim, mat, lp)
        } else {
            self.guard_symmetric_covariance(dim, mat, lp)
        }
    }

    pub(super) fn cholesky_lower_packed_or_const(
        &mut self,
        dim: usize,
        mat: &[Expr],
    ) -> Result<Option<(Vec<Expr>, bool)>, String> {
        let mut lower = Vec::with_capacity(dim * (dim + 1) / 2);
        let mut all_const = true;
        let mut const_mat = Vec::with_capacity(dim * dim);
        for row in 0..dim {
            for col in 0..dim {
                if let Some(val) = mat[row * dim + col].as_const() {
                    const_mat.push(val);
                } else {
                    all_const = false;
                }
                if col <= row {
                    lower.push(mat[row * dim + col].clone());
                }
            }
        }
        if all_const {
            if const_mat.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
            for row in 0..dim {
                for col in (row + 1)..dim {
                    let upper = const_mat[row * dim + col];
                    let lower_ij = const_mat[col * dim + row];
                    let scale = 1.0 + upper.abs().max(lower_ij.abs());
                    if (upper - lower_ij).abs() > MATRIX_STRUCTURE_TOL * scale {
                        return Ok(None);
                    }
                }
            }
            let mut chol = const_mat;
            if numenomics_core::simd::cholesky_in_place(&mut chol, dim).is_err() {
                return Ok(None);
            }
            let mut packed = Vec::with_capacity(dim * (dim + 1) / 2);
            for row in 0..dim {
                for col in 0..=row {
                    packed.push(Expr::c(chol[row * dim + col]));
                }
            }
            Ok(Some((packed, true)))
        } else {
            Ok(Some((self.builder.cholesky_op(dim, &lower)?, false)))
        }
    }

    pub(super) fn lower_mv_normal_lpdf_call(
        &mut self,
        args: &[ExprId],
        is_chol: bool,
    ) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err(format!(
                "mv_normal{}_lpdf expects 3 args (x, mu, mat), got {}",
                if is_chol { "_chol" } else { "" },
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let mu_t = self.lower_expr(args[1])?;
        let mat_t = self.lower_expr(args[2])?;
        let dim = x_t.data.len();
        if dim == 0 || mu_t.data.len() != dim || mat_t.data.len() != dim * dim {
            return Err(format!(
                "mv_normal lpdf shape mismatch: x={dim}, mu={}, mat={}",
                mu_t.data.len(),
                mat_t.data.len()
            ));
        }
        let Some((l_packed, all_const)) = self.prepare_mv_normal_chol(dim, &mat_t.data, is_chol)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let mut lp = self.mv_normal_chol_expr(dim, &x_t.data, &mu_t.data, &l_packed)?;
        if !all_const {
            lp = self.guard_mv_normal_matrix(dim, &mat_t.data, is_chol, lp)?;
        }
        Ok(SymTensor::scalar(self.builder.bind(&lp)?))
    }

    /// Branchless/branch-isolated symmetry witness for a square `dim x dim` matrix:
    /// evaluates to `0.0` when symmetric within `MATRIX_STRUCTURE_TOL` (and finite) and `NaN`
    /// otherwise, so non-symmetric dynamic matrices fail closed in any expression context.
    pub(super) fn symmetry_nan_witness(
        &mut self,
        dim: usize,
        mat: &[Expr],
    ) -> Result<Expr, String> {
        let mut witness: Option<Expr> = None;
        for row in 0..dim {
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                let lower_ij = mat[col * dim + row].clone();
                if let (Some(u), Some(l)) = (upper.as_const(), lower_ij.as_const()) {
                    if !u.is_finite() || !l.is_finite() {
                        return Ok(Expr::c(f64::NAN));
                    }
                    let scale = 1.0 + u.abs().max(l.abs());
                    if (u - l).abs() > MATRIX_STRUCTURE_TOL * scale {
                        return Ok(Expr::c(f64::NAN));
                    }
                    continue;
                }
                let diff = (upper.clone() - lower_ij.clone()).abs();
                let upper_abs = upper.clone().abs();
                let lower_abs = lower_ij.clone().abs();
                let max_abs = upper_abs.fmax(lower_abs);
                let tol = Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * max_abs;
                let pair_ok =
                    self.cond_or(BranchCmp::Le, diff, tol, Expr::c(0.0), Expr::c(f64::NAN))?;
                let finite_guard = assert_finite_expr(upper) + assert_finite_expr(lower_ij);
                let term = self.builder.bind(&(finite_guard + pair_ok))?;
                witness = Some(match witness {
                    Some(prev) => prev + term,
                    None => term,
                });
            }
        }
        Ok(witness.unwrap_or_else(|| Expr::c(0.0)))
    }

    /// Row-major dense matrix product `A (nrows x kdim) * B (kdim x ncols) -> (nrows x ncols)`
    /// lowered directly through `ArrayMap::ConstMatMul` / `ArrayMap::MatMul`.
    pub(super) fn lower_matmul_row_major(
        &mut self,
        nrows: usize,
        kdim: usize,
        ncols: usize,
        mat_a: &[Expr],
        mat_b: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        let a_const = mat_a.iter().all(|e| e.as_const().is_some());
        let b_const = mat_b.iter().all(|e| e.as_const().is_some());
        if a_const && b_const {
            let mut out = Vec::with_capacity(nrows * ncols);
            for i in 0..nrows {
                for j in 0..ncols {
                    let mut acc = 0.0_f64;
                    for p in 0..kdim {
                        acc += mat_a[i * kdim + p].as_const().unwrap()
                            * mat_b[p * ncols + j].as_const().unwrap();
                    }
                    out.push(Expr::c(acc));
                }
            }
            return Ok(out);
        }
        let mut b_cm = Vec::with_capacity(kdim * ncols);
        for col in 0..ncols {
            for row in 0..kdim {
                b_cm.push(mat_b[row * ncols + col].clone());
            }
        }
        let col_major_out = if a_const && !b_const {
            let mut x_cm = vec![0.0_f64; nrows * kdim];
            for row in 0..nrows {
                for col in 0..kdim {
                    x_cm[row + nrows * col] = mat_a[row * kdim + col].as_const().unwrap();
                }
            }
            self.builder
                .const_mat_mul(nrows, kdim, x_cm, ncols, &b_cm)?
        } else {
            let mut a_cm = Vec::with_capacity(nrows * kdim);
            for col in 0..kdim {
                for row in 0..nrows {
                    a_cm.push(mat_a[row * kdim + col].clone());
                }
            }
            self.builder
                .mat_mul(nrows, kdim, ncols, [!a_const, !b_const], &a_cm, &b_cm)?
        };
        let mut row_major_out = Vec::with_capacity(nrows * ncols);
        for row in 0..nrows {
            for col in 0..ncols {
                row_major_out.push(col_major_out[row + nrows * col].clone());
            }
        }
        Ok(row_major_out)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_linalg_kernel_call(
        &mut self,
        linalg: LinalgKernel,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        let mut lowered = Vec::with_capacity(args.len());
        for &a in args {
            lowered.push(self.lower_expr(a)?);
        }
        let dim_slices: Vec<&[DimId]> = lowered.iter().map(|t| t.dims.as_slice()).collect();
        let out_dims = linalg.infer_dims(&dim_slices)?;
        match linalg {
            LinalgKernel::Cholesky => {
                let a = &lowered[0];
                let n = a.shape[0];
                let Some((l_packed, all_const)) =
                    self.cholesky_lower_packed_or_const(n, &a.data)?
                else {
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        vec![n, n],
                        vec![Expr::c(f64::NAN); n * n],
                    ));
                };
                let sym_guard = if all_const {
                    Expr::c(0.0)
                } else {
                    let g = self.symmetry_nan_witness(n, &a.data)?;
                    if g.as_const().is_some_and(f64::is_nan) {
                        return Ok(SymTensor::from_vec(
                            out_dims,
                            vec![n, n],
                            vec![Expr::c(f64::NAN); n * n],
                        ));
                    }
                    if g.as_const().is_none() {
                        self.builder.bind(&g)?
                    } else {
                        g
                    }
                };
                let has_dynamic_guard = !all_const && sym_guard.as_const().is_none();
                let mut out = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        let entry = match j.cmp(&i) {
                            std::cmp::Ordering::Less | std::cmp::Ordering::Equal => {
                                let v = l_packed[packed_lower_idx(i, j)].clone();
                                if has_dynamic_guard {
                                    self.builder.bind(&(v + sym_guard.clone()))?
                                } else {
                                    v
                                }
                            }
                            std::cmp::Ordering::Greater => {
                                if has_dynamic_guard {
                                    sym_guard.clone()
                                } else {
                                    Expr::c(0.0)
                                }
                            }
                        };
                        out.push(entry);
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
            }
            LinalgKernel::SolveLower => {
                let l_mat = &lowered[0];
                let rhs = &lowered[1];
                let n = l_mat.shape[0];
                let mut l_packed = Vec::with_capacity(packed_lower_idx(n, 0));
                let mut const_bad = false;
                for i in 0..n {
                    for j in 0..=i {
                        let entry = l_mat.data[i * n + j].clone();
                        if i == j {
                            if let Some(cv) = entry.as_const() {
                                if !(cv != 0.0 && cv.is_finite()) {
                                    const_bad = true;
                                }
                                l_packed.push(entry);
                            } else {
                                // General lower-triangular solve allows negative nonzero diagonals;
                                // `|L_ii| > 0 && finite` rejects zero, NaN, and +/-inf branchlessly.
                                let guarded = self.builder.bind(
                                    &(entry.clone() + entry.abs().apply(UnOp::AssertPosFinite)),
                                )?;
                                l_packed.push(guarded);
                            }
                        } else {
                            l_packed.push(entry);
                        }
                    }
                }
                if const_bad {
                    let out_shape = rhs.shape.clone();
                    let len: usize = out_shape.iter().product();
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        out_shape,
                        vec![Expr::c(f64::NAN); len],
                    ));
                }
                if rhs.shape.len() == 1 {
                    let sol = self.builder.solve_lower(n, &l_packed, &rhs.data)?;
                    Ok(SymTensor::from_vec(out_dims, vec![n], sol))
                } else {
                    let c = rhs.shape[1];
                    let mut rhs_cm = Vec::with_capacity(n * c);
                    for col in 0..c {
                        for row in 0..n {
                            rhs_cm.push(rhs.data[row * c + col].clone());
                        }
                    }
                    let sol_cm = if c == 1 {
                        self.builder.solve_lower(n, &l_packed, &rhs_cm)?
                    } else {
                        self.builder.solve_lower_multi(n, c, &l_packed, &rhs_cm)?
                    };
                    let mut sol_row_major = Vec::with_capacity(n * c);
                    for row in 0..n {
                        for col in 0..c {
                            sol_row_major.push(sol_cm[row + n * col].clone());
                        }
                    }
                    Ok(SymTensor::from_vec(out_dims, vec![n, c], sol_row_major))
                }
            }
            LinalgKernel::LowerSelfTranspose => {
                let l_mat = &lowered[0];
                let n = l_mat.shape[0];
                let mut l_packed = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        l_packed.push(l_mat.data[i * n + j].clone());
                    }
                }
                let sym_packed = self.builder.lower_self_transpose(n, &l_packed)?;
                let mut out = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        out.push(sym_packed[packed_lower_idx(i.max(j), i.min(j))].clone());
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
            }
            LinalgKernel::EigenvaluesSym | LinalgKernel::EigenvectorsSym => {
                let a = &lowered[0];
                let n = a.shape[0];
                let sym_guard = self.symmetry_nan_witness(n, &a.data)?;
                if sym_guard.as_const().is_some_and(f64::is_nan) {
                    let (shape, len) = if linalg == LinalgKernel::EigenvaluesSym {
                        (vec![n], n)
                    } else {
                        (vec![n, n], n * n)
                    };
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        shape,
                        vec![Expr::c(f64::NAN); len],
                    ));
                }
                let mut lower = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        lower.push(a.data[i * n + j].clone());
                    }
                }
                let (vals, vecs_cm) = self.builder.eigen_sym(n, &lower)?;
                let has_dynamic_guard = sym_guard.as_const().is_none();
                if linalg == LinalgKernel::EigenvaluesSym {
                    let out = if has_dynamic_guard {
                        vals.into_iter()
                            .map(|v| self.builder.bind(&(v + sym_guard.clone())))
                            .collect::<Result<Vec<_>, _>>()?
                    } else {
                        vals
                    };
                    Ok(SymTensor::from_vec(out_dims, vec![n], out))
                } else {
                    let mut out = Vec::with_capacity(n * n);
                    for i in 0..n {
                        for j in 0..n {
                            let v = vecs_cm[i + n * j].clone();
                            let entry = if has_dynamic_guard {
                                self.builder.bind(&(v + sym_guard.clone()))?
                            } else {
                                v
                            };
                            out.push(entry);
                        }
                    }
                    Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
                }
            }
            LinalgKernel::LogDeterminant => {
                let a = &lowered[0];
                let n = a.shape[0];
                let Some((l_packed, all_const)) =
                    self.cholesky_lower_packed_or_const(n, &a.data)?
                else {
                    return Ok(SymTensor::scalar(Expr::c(f64::NAN)));
                };
                let log_det = Expr::c(2.0)
                    * sum_exprs(
                        (0..n)
                            .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                            .collect(),
                    );
                let res = if all_const {
                    log_det
                } else {
                    let sym_guard = self.symmetry_nan_witness(n, &a.data)?;
                    log_det + sym_guard
                };
                Ok(SymTensor::scalar(self.builder.bind(&res)?))
            }
            LinalgKernel::QuadForm => {
                let a = &lowered[0];
                let b = &lowered[1];
                let n = a.shape[0];
                if b.shape.len() == 1 {
                    let ab = self.lower_matmul_row_major(n, n, 1, &a.data, &b.data)?;
                    let dot = sum_exprs(
                        b.data
                            .iter()
                            .zip(ab)
                            .map(|(bi, abi)| bi.clone() * abi)
                            .collect(),
                    );
                    Ok(SymTensor::scalar(self.builder.bind(&dot)?))
                } else {
                    let c = b.shape[1];
                    let ab = self.lower_matmul_row_major(n, n, c, &a.data, &b.data)?;
                    let mut bt = Vec::with_capacity(c * n);
                    for col in 0..c {
                        for row in 0..n {
                            bt.push(b.data[row * c + col].clone());
                        }
                    }
                    let out = self.lower_matmul_row_major(c, n, c, &bt, &ab)?;
                    Ok(SymTensor::from_vec(out_dims, vec![c, c], out))
                }
            }
            LinalgKernel::Tcrossprod => {
                let a = &lowered[0];
                let (r, c) = (a.shape[0], a.shape[1]);
                let mut at = Vec::with_capacity(c * r);
                for col in 0..c {
                    for row in 0..r {
                        at.push(a.data[row * c + col].clone());
                    }
                }
                let out = self.lower_matmul_row_major(r, c, r, &a.data, &at)?;
                Ok(SymTensor::from_vec(out_dims, vec![r, r], out))
            }
            LinalgKernel::Crossprod => {
                let a = &lowered[0];
                let (r, c) = (a.shape[0], a.shape[1]);
                let mut at = Vec::with_capacity(c * r);
                for col in 0..c {
                    for row in 0..r {
                        at.push(a.data[row * c + col].clone());
                    }
                }
                let out = self.lower_matmul_row_major(c, r, c, &at, &a.data)?;
                Ok(SymTensor::from_vec(out_dims, vec![c, c], out))
            }
            LinalgKernel::DiagPreMultiply => {
                let v = &lowered[0];
                let m = &lowered[1];
                let (r, c) = (m.shape[0], m.shape[1]);
                let mut out = Vec::with_capacity(r * c);
                for i in 0..r {
                    let vi = v.data[i].clone();
                    for j in 0..c {
                        out.push(
                            self.builder
                                .bind(&(vi.clone() * m.data[i * c + j].clone()))?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![r, c], out))
            }
            LinalgKernel::DiagPostMultiply => {
                let m = &lowered[0];
                let v = &lowered[1];
                let (r, c) = (m.shape[0], m.shape[1]);
                let mut out = Vec::with_capacity(r * c);
                for i in 0..r {
                    for j in 0..c {
                        out.push(
                            self.builder
                                .bind(&(m.data[i * c + j].clone() * v.data[j].clone()))?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![r, c], out))
            }
            LinalgKernel::Trace => {
                let a = &lowered[0];
                let n = a.shape[0];
                let tr = sum_exprs((0..n).map(|i| a.data[i * n + i].clone()).collect());
                Ok(SymTensor::scalar(self.builder.bind(&tr)?))
            }
            LinalgKernel::Diagonal => {
                let a = &lowered[0];
                let n = a.shape[0];
                let diag: Vec<Expr> = (0..n).map(|i| a.data[i * n + i].clone()).collect();
                Ok(SymTensor::from_vec(out_dims, vec![n], diag))
            }
            LinalgKernel::CumulativeSum => {
                let x = &lowered[0];
                let n = x.shape[0];
                let mut out = Vec::with_capacity(n);
                let mut acc: Option<Expr> = None;
                for xi in &x.data {
                    let next = match acc {
                        Some(prev) => self.builder.bind(&(prev + xi.clone()))?,
                        None => xi.clone(),
                    };
                    acc = Some(next.clone());
                    out.push(next);
                }
                Ok(SymTensor::from_vec(out_dims, vec![n], out))
            }
            LinalgKernel::Variance | LinalgKernel::Sd => {
                let x = &lowered[0];
                let len = x.data.len();
                if len == 0 {
                    return Err(format!("`{}` requires a non-empty tensor", linalg.as_str()));
                }
                #[allow(clippy::cast_precision_loss)]
                let n_f = len as f64;
                let mean = self
                    .builder
                    .bind(&(sum_exprs(x.data.clone()) / Expr::c(n_f)))?;
                let ss = sum_exprs(
                    x.data
                        .iter()
                        .map(|xi| (xi.clone() - mean.clone()).square())
                        .collect(),
                );
                let denom = if len > 1 { n_f - 1.0 } else { 1.0 };
                let var = ss / Expr::c(denom);
                let res = if linalg == LinalgKernel::Sd {
                    var.sqrt()
                } else {
                    var
                };
                Ok(SymTensor::scalar(self.builder.bind(&res)?))
            }
        }
    }

    /// Cancellation-free `ln(x / m)` for Pareto `x >= m > 0`: uses `ln1p((x - m) / m)` when
    /// `x < 2 * m` and `ln(x) - ln(m)` otherwise.
    pub(super) fn pareto_log_ratio_expr(&mut self, x: &Expr, m: &Expr) -> Result<Expr, String> {
        if let (Some(xv), Some(mv)) = (x.as_const(), m.as_const()) {
            let val = if xv < 2.0 * mv {
                ((xv - mv) / mv).ln_1p()
            } else {
                xv.ln() - mv.ln()
            };
            return Ok(Expr::c(val));
        }
        let near = ((x.clone() - m.clone()) / m.clone()).apply(UnOp::Ln1p);
        let far = x.clone().ln() - m.clone().ln();
        self.cond_or(
            BranchCmp::Lt,
            x.clone(),
            Expr::c(2.0) * m.clone(),
            near,
            far,
        )
    }

    /// Cancellation-free multivariate Student-t log normalizing constant
    /// `ln Gamma((nu + d)/2) - ln Gamma(nu/2) - (d/2) * ln(nu * pi)` for `nu > 0, d >= 1`.
    pub(super) fn mv_student_t_log_norm_const_expr(
        &mut self,
        nu: &Expr,
        dim: usize,
    ) -> Result<Expr, String> {
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let base = Expr::c(-0.5 * d_f * (2.0 * PI).ln());
        let m = dim / 2;
        if dim.is_multiple_of(2) {
            if m <= 1 {
                return Ok(base);
            }
            let terms: Vec<Expr> = (1..m)
                .map(|k| {
                    #[allow(clippy::cast_precision_loss)]
                    let num = (2 * k) as f64;
                    (Expr::c(num) / nu.clone()).apply(UnOp::Ln1p)
                })
                .collect();
            return Ok(base + sum_exprs(terms));
        }
        let stirling_r1 = |nu_e: &Expr| -> Expr {
            let t = Expr::c(2.0) / nu_e.clone();
            let t2 = t.clone().square();
            t * (Expr::c(-0.125)
                + t2.clone()
                    * (Expr::c(1.0 / 192.0)
                        + t2.clone() * (Expr::c(-1.0 / 640.0) + t2 * Expr::c(17.0 / 14336.0))))
        };
        let direct_r1 = |nu_e: &Expr| -> Expr {
            let half_nu = Expr::c(0.5) * nu_e.clone();
            (half_nu.clone() + Expr::c(0.5)).apply(UnOp::Lgamma)
                - half_nu.clone().apply(UnOp::Lgamma)
                - Expr::c(0.5) * half_nu.ln()
        };
        let r1 = if let Some(nu_c) = nu.as_const() {
            if nu_c >= 100.0 {
                stirling_r1(nu)
            } else {
                direct_r1(nu)
            }
        } else {
            self.cond_or(
                BranchCmp::Ge,
                nu.clone(),
                Expr::c(100.0),
                stirling_r1(nu),
                direct_r1(nu),
            )?
        };
        let mut terms = Vec::with_capacity(m + 1);
        terms.push(r1);
        for k in 0..m {
            #[allow(clippy::cast_precision_loss)]
            let num = (2 * k + 1) as f64;
            terms.push((Expr::c(num) / nu.clone()).apply(UnOp::Ln1p));
        }
        Ok(base + sum_exprs(terms))
    }

    /// Overflow-free `ln(1 + ||w||_2^2 / nu)` for `nu > 0` by scaling `w` by `max_i |w_i|`.
    pub(super) fn mv_student_t_log1p_quad_div_expr(
        &mut self,
        whitened: &[Expr],
        nu: &Expr,
    ) -> Result<Expr, String> {
        if whitened.len() == 1 {
            return Ok(Self::lower_log1p_sq_div(whitened[0].clone(), nu.clone()));
        }
        let mut max_abs = whitened[0].clone().abs();
        for w in &whitened[1..] {
            max_abs = max_abs.fmax(w.clone().abs());
        }
        let max_abs = self.builder.bind(&max_abs)?;
        let direct = (sum_exprs(whitened.iter().map(|w| w.clone().square()).collect())
            / nu.clone())
        .apply(UnOp::Ln1p);
        if max_abs.as_const().is_some_and(|m| m <= 1e100)
            && nu.as_const().is_some_and(|v| v >= 1e-100)
        {
            return Ok(direct);
        }
        let m_pos = self.cond_or(
            BranchCmp::Gt,
            max_abs.clone(),
            Expr::c(0.0),
            max_abs.clone(),
            Expr::c(1.0),
        )?;
        let scaled_sq = self.builder.bind(&sum_exprs(
            whitened
                .iter()
                .map(|w| (w.clone() / m_pos.clone()).square())
                .collect(),
        ))?;
        let t = self.builder.bind(&(nu.clone().sqrt() / m_pos.clone()))?;
        let t_large = (scaled_sq.clone() / t.clone().square()).apply(UnOp::Ln1p);
        let t_small = Expr::c(2.0) * m_pos.ln() + scaled_sq.clone().ln() - nu.clone().ln()
            + (t.clone().square() / scaled_sq).apply(UnOp::Ln1p);
        let scaled_pos = self.cond_or(BranchCmp::Gt, t, Expr::c(1e-50), t_large, t_small)?;
        let scaled = self.cond_or(
            BranchCmp::Gt,
            max_abs.clone(),
            Expr::c(0.0),
            scaled_pos,
            Expr::c(0.0),
        )?;
        let when_m_small = self.cond_or(
            BranchCmp::Ge,
            nu.clone(),
            Expr::c(1e-100),
            direct,
            scaled.clone(),
        )?;
        self.cond_or(BranchCmp::Le, max_abs, Expr::c(1e100), when_m_small, scaled)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_mv_student_t_expr(
        &mut self,
        x_data: &[Expr],
        nu: Expr,
        mu_data: &[Expr],
        mat_data: &[Expr],
        is_chol: bool,
    ) -> Result<Expr, String> {
        let dim = x_data.len();
        if dim == 0 || (mu_data.len() != dim && mu_data.len() != 1) || mat_data.len() != dim * dim {
            return Err(format!(
                "mv_student_t{} shape mismatch: x={dim}, mu={}, mat={}",
                if is_chol { "_chol" } else { "" },
                mu_data.len(),
                mat_data.len()
            ));
        }
        if nu.as_const().is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let (l_packed, all_const) = if is_chol {
            let mut packed = Vec::with_capacity(packed_lower_idx(dim, 0));
            let mut all_c = true;
            let mut const_mat = Vec::with_capacity(dim * dim);
            for row in 0..dim {
                for col in 0..dim {
                    if let Some(val) = mat_data[row * dim + col].as_const() {
                        const_mat.push(val);
                    } else {
                        all_c = false;
                    }
                    if col <= row {
                        let entry = mat_data[row * dim + col].clone();
                        if row == col && entry.as_const().is_none() {
                            // Guard L_ii > 0 ahead of `solve_lower` so singular L_ii == 0 never divides by zero.
                            let safe_d = self
                                .builder
                                .bind(&(entry.clone() + entry.apply(UnOp::AssertPosFinite)))?;
                            packed.push(safe_d);
                        } else {
                            packed.push(entry);
                        }
                    }
                }
            }
            if all_c {
                if const_mat.iter().any(|v| !v.is_finite()) {
                    return Ok(Expr::c(f64::NEG_INFINITY));
                }
                for row in 0..dim {
                    let diag_r = const_mat[row * dim + row];
                    if diag_r <= 0.0 {
                        return Ok(Expr::c(f64::NEG_INFINITY));
                    }
                    for col in (row + 1)..dim {
                        let upper = const_mat[row * dim + col];
                        let diag_c = const_mat[col * dim + col];
                        let diag_scale = diag_r.abs().max(diag_c.abs());
                        if upper.abs() > MATRIX_STRUCTURE_TOL * (1.0 + diag_scale) {
                            return Ok(Expr::c(f64::NEG_INFINITY));
                        }
                    }
                }
            }
            (packed, all_c)
        } else {
            let Some(res) = self.cholesky_lower_packed_or_const(dim, mat_data)? else {
                return Ok(Expr::c(f64::NEG_INFINITY));
            };
            res
        };
        let mut diag_witnesses = WitnessAccum::default();
        for i in 0..dim {
            let diag = &l_packed[packed_lower_idx(i, i)];
            diag_witnesses.push(self.witness_pos_finite(diag)?);
        }
        if diag_witnesses.outside {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let diff: Vec<Expr> = (0..dim)
            .map(|i| {
                let mu_i = if mu_data.len() == 1 {
                    &mu_data[0]
                } else {
                    &mu_data[i]
                };
                x_data[i].clone() - mu_i.clone()
            })
            .collect();
        let whitened = self.builder.solve_lower(dim, &l_packed, &diff)?;
        let log_det = sum_exprs(
            (0..dim)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        );
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let safe_nu = if nu.as_const().is_some() {
            nu.clone()
        } else {
            self.cond_or(
                BranchCmp::Gt,
                nu.clone(),
                Expr::c(0.0),
                nu.clone(),
                Expr::c(1.0),
            )?
        };
        let half_nu_p_d = Expr::c(0.5) * (safe_nu.clone() + Expr::c(d_f));
        let log_norm = self.mv_student_t_log_norm_const_expr(&safe_nu, dim)?;
        let log1p_term = self.mv_student_t_log1p_quad_div_expr(&whitened, &safe_nu)?;
        let mut lp = log_norm - log_det - half_nu_p_d * log1p_term;
        lp = self.cond_or(
            BranchCmp::Gt,
            nu.clone(),
            Expr::c(0.0),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        lp = self.cond_or(
            BranchCmp::Lt,
            nu,
            Expr::c(f64::INFINITY),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        if !all_const {
            lp = if is_chol {
                self.guard_lower_triangular_chol(dim, mat_data, lp)?
            } else {
                self.guard_symmetric_covariance(dim, mat_data, lp)?
            };
        }
        lp = diag_witnesses.apply(lp);
        self.builder.bind(&lp)
    }

    pub(super) fn lower_mv_student_t_lpdf_call(
        &mut self,
        args: &[ExprId],
        is_chol: bool,
    ) -> Result<SymTensor, String> {
        if args.len() != 4 {
            return Err(format!(
                "mv_student_t{}_lpdf expects 4 args, got {}",
                if is_chol { "_chol" } else { "" },
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let nu = self.lower_expr(args[1])?.as_scalar()?.clone();
        let mu_t = self.lower_expr(args[2])?;
        let mat_t = self.lower_expr(args[3])?;
        let lp = self.lower_mv_student_t_expr(&x_t.data, nu, &mu_t.data, &mat_t.data, is_chol)?;
        Ok(SymTensor::scalar(lp))
    }

    pub(super) fn lower_mv_normal_mix_lpdf_call(
        &mut self,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 4 {
            return Err(format!(
                "mv_normal_mix_lpdf expects 4 args (x, log_w, mu, Sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let lw_t = self.lower_expr(args[1])?;
        let mu_t = self.lower_expr(args[2])?;
        let cov_t = self.lower_expr(args[3])?;
        let dim = x_t.data.len();
        let n_comp = lw_t.data.len();
        if dim == 0
            || n_comp == 0
            || mu_t.data.len() != n_comp * dim
            || cov_t.data.len() != dim * dim
        {
            return Err(format!(
                "mv_normal_mix_lpdf shape mismatch: x={dim}, log_w={n_comp}, mu={}, Sigma={}",
                mu_t.data.len(),
                cov_t.data.len()
            ));
        }
        let Some((l_packed, all_const)) = self.cholesky_lower_packed_or_const(dim, &cov_t.data)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let mut lps = Vec::with_capacity(n_comp);
        for comp in 0..n_comp {
            let comp_lp = self.mv_normal_chol_expr(
                dim,
                &x_t.data,
                &mu_t.data[comp * dim..(comp + 1) * dim],
                &l_packed,
            )?;
            lps.push(self.builder.bind(&(lw_t.data[comp].clone() + comp_lp))?);
        }
        let lse = self.builder.log_sum_exp_rows(1, n_comp, false, &lps)?;
        let mut lp = lse.into_iter().next().unwrap();
        if !all_const {
            lp = self.guard_symmetric_covariance(dim, &cov_t.data, lp)?;
        }
        Ok(SymTensor::scalar(lp))
    }

    pub(super) fn lower_mv_student_t_mix_lpdf_call(
        &mut self,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 5 {
            return Err(format!(
                "mv_student_t_mix_lpdf expects 5 args (x, log_w, nu, mu, Sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let lw_t = self.lower_expr(args[1])?;
        let nu = self.lower_expr(args[2])?.as_scalar()?.clone();
        let mu_t = self.lower_expr(args[3])?;
        let cov_t = self.lower_expr(args[4])?;
        let dim = x_t.data.len();
        let n_comp = lw_t.data.len();
        if dim == 0
            || n_comp == 0
            || mu_t.data.len() != n_comp * dim
            || cov_t.data.len() != dim * dim
        {
            return Err(format!(
                "mv_student_t_mix_lpdf shape mismatch: x={dim}, log_w={n_comp}, mu={}, Sigma={}",
                mu_t.data.len(),
                cov_t.data.len()
            ));
        }
        if nu.as_const().is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        }
        let Some((l_packed, all_const)) = self.cholesky_lower_packed_or_const(dim, &cov_t.data)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let log_det = self.builder.bind(&sum_exprs(
            (0..dim)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        ))?;
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let safe_nu = if nu.as_const().is_some() {
            nu.clone()
        } else {
            self.cond_or(
                BranchCmp::Gt,
                nu.clone(),
                Expr::c(0.0),
                nu.clone(),
                Expr::c(1.0),
            )?
        };
        let half_nu_p_d = self
            .builder
            .bind(&(Expr::c(0.5) * (safe_nu.clone() + Expr::c(d_f))))?;
        let log_norm = self.mv_student_t_log_norm_const_expr(&safe_nu, dim)?;
        let const_part = self.builder.bind(&(log_norm - log_det))?;
        let mut lps = Vec::with_capacity(n_comp);
        for comp in 0..n_comp {
            let mu_c = &mu_t.data[comp * dim..(comp + 1) * dim];
            let diff: Vec<Expr> = x_t
                .data
                .iter()
                .zip(mu_c)
                .map(|(xi, mi)| xi.clone() - mi.clone())
                .collect();
            let whitened = self.builder.solve_lower(dim, &l_packed, &diff)?;
            let log1p_term = self.mv_student_t_log1p_quad_div_expr(&whitened, &safe_nu)?;
            let comp_lp = const_part.clone() - half_nu_p_d.clone() * log1p_term;
            lps.push(self.builder.bind(&(lw_t.data[comp].clone() + comp_lp))?);
        }
        let lse = self.builder.log_sum_exp_rows(1, n_comp, false, &lps)?;
        let mut lp = lse.into_iter().next().unwrap();
        lp = self.cond_or(
            BranchCmp::Gt,
            nu.clone(),
            Expr::c(0.0),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        lp = self.cond_or(
            BranchCmp::Lt,
            nu,
            Expr::c(f64::INFINITY),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        if !all_const {
            lp = self.guard_symmetric_covariance(dim, &cov_t.data, lp)?;
        }
        Ok(SymTensor::scalar(lp))
    }
}
