//! Pure-Rust adaptive ODE solvers for registered `ExprKind::Call` kernels in `numenomics-ref`.
//!
//! Zero dependencies outside `numenomics-model` and `std` (zero shared kernels).
//!
//! Supported kernels (all with signature `(y0: real[State], t0: real, ts: real[Time], theta: real[Param]) -> real[Time, State]`):
//! - `ode_rk45_lotka_volterra`: Adaptive Dormand-Prince RK4(5) (DOPRI5) for Lotka-Volterra predator-prey:
//!   `du/dt = alpha * u - beta * u * v`, `dv/dt = delta * u * v - gamma * v`,
//!   with `y0 = [u, v]` (len 2) and `theta = [alpha, beta, gamma, delta]` (len 4).
//! - `ode_rk45_sir`: Adaptive DOPRI5 for SIR epidemiology:
//!   `dS/dt = -beta * S * I / N`, `dI/dt = beta * S * I / N - gamma * I`, `dR/dt = gamma * I`,
//!   with `y0 = [S, I, R]` (len 3) and `theta = [beta, gamma, N]` (len 3).
//! - `ode_rk45_one_comp_mm`: Adaptive DOPRI5 for 1-compartment Michaelis-Menten PK/PD (`posteriordb` `one_comp_mm_elim_abs`):
//!   - 2D autonomous form: `y0 = [D, C]` (len 2), `theta = [k_a, K_m, V_m]` (len 3):
//!     `dD/dt = -k_a * D`, `dC/dt = k_a * D - V_m * C / (K_m + C)`.
//!   - 1D non-autonomous form: `y0 = [C]` (len 1), `theta = [k_a, K_m, V_m, D0]` (len 4):
//!     `dC/dt = k_a * D0 * exp(-k_a * (t - t0)) - V_m * C / (K_m + C)`.
//! - `ode_bdf_two_pool`: Adaptive L-stable implicit TR-BDF2 solver with analytical 2x2 Jacobian
//!   solves and step-doubling error control for stiff 2-pool linear/feedback soil incubation ODEs
//!   `dy/dt = A(theta) y`, with `y0 = [C1, C2]` (len 2) and:
//!   - `theta = [k1, k2, alpha21, alpha12]` (len 4, feedback): `A = [[-k1, alpha12 * k2], [alpha21 * k1, -k2]]`.
//!   - `theta = [k1, k2, alpha21]` (len 3, series): `A = [[-k1, 0], [alpha21 * k1, -k2]]`.

use crate::tensor::Tensor;
use numenomics_model::{
    FaultKind, ODE_BDF_DEFAULT_ATOL, ODE_BDF_DEFAULT_MAX_STEPS, ODE_BDF_DEFAULT_RTOL,
    ODE_BDF_TWO_POOL, ODE_RK45_DEFAULT_ATOL, ODE_RK45_DEFAULT_MAX_STEPS, ODE_RK45_DEFAULT_RTOL,
    ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM, ODE_RK45_SIR, Outcome, SourceSpan,
    ode_kernel_accepts_tol,
};

const RK45_RTOL: f64 = ODE_RK45_DEFAULT_RTOL;
const RK45_ATOL: f64 = ODE_RK45_DEFAULT_ATOL;
const RK45_MAX_STEPS: usize = ODE_RK45_DEFAULT_MAX_STEPS;
const RK45_FIRST_STEP: f64 = 0.1;
const RK45_MAX_REJECTIONS: usize = 500;

const TRBDF2_RTOL: f64 = ODE_BDF_DEFAULT_RTOL;
const TRBDF2_ATOL: f64 = ODE_BDF_DEFAULT_ATOL;
const TRBDF2_MAX_STEPS: usize = ODE_BDF_DEFAULT_MAX_STEPS;

/// Evaluates one of the registered ODE solver kernels on tensor arguments `(y0, t0, ts, theta)`
/// (or `(y0, t0, ts, theta, rtol, atol, max_steps)` for explicit RK45 kernels
/// `ode_rk45_lotka_volterra`, `ode_rk45_sir`, and `ode_rk45_one_comp_mm`).
///
/// # Errors
/// Returns [`Outcome::Fault`] on invalid argument shapes, invalid tolerances, invalid `ts`
/// (`ts` empty, `ts[0] <= t0`, or decreasing `ts`), non-finite values, domain singularities, or
/// step-limit exhaustion.
pub fn eval_ode_kernel(kernel: &str, args: &[Tensor], site: SourceSpan) -> Result<Tensor, Outcome> {
    eval_ode_kernel_with_active(kernel, args, [false, false], site)
}

/// Evaluates one of the registered ODE solver kernels with explicit sensitivity activity flags
/// `[y0_active, theta_active]` matching Boost.Odeint / Stan coupled error control.
///
/// # Errors
/// Returns [`Outcome::Fault`] on invalid argument shapes, invalid tolerances, invalid `ts`
/// (`ts` empty, `ts[0] <= t0`, or decreasing `ts`), non-finite values, domain singularities, or
/// step-limit exhaustion.
#[allow(clippy::too_many_lines)]
pub fn eval_ode_kernel_with_active(
    kernel: &str,
    args: &[Tensor],
    active: [bool; 2],
    site: SourceSpan,
) -> Result<Tensor, Outcome> {
    let accepts_tol = ode_kernel_accepts_tol(kernel);
    if args.len() != 4 && !(accepts_tol && args.len() == 7) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: if accepts_tol {
                format!(
                    "ODE kernel `{kernel}` expects 4 or 7 arguments (y0, t0, ts, theta[, rtol, atol, max_steps]), got {}",
                    args.len()
                )
            } else {
                format!(
                    "ODE kernel `{kernel}` expects 4 arguments (y0, t0, ts, theta), got {}",
                    args.len()
                )
            },
        });
    }
    let y0_t = &args[0];
    let init_time_t = &args[1];
    let grid_times_t = &args[2];
    let theta_t = &args[3];

    let (rtol, atol, max_steps) = if args.len() == 7 {
        let rtol = args[4].to_scalar(site)?.as_f64(site)?;
        let atol = args[5].to_scalar(site)?.as_f64(site)?;
        let max_steps_f = args[6].to_scalar(site)?.as_f64(site)?;
        if !rtol.is_finite() || rtol <= 0.0 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!("ODE kernel `{kernel}` rtol must be finite and > 0, got {rtol}"),
            });
        }
        if !atol.is_finite() || atol <= 0.0 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!("ODE kernel `{kernel}` atol must be finite and > 0, got {atol}"),
            });
        }
        let max_safe = f64::from(u32::MAX);
        if !max_steps_f.is_finite()
            || max_steps_f < 1.0
            || max_steps_f.fract() != 0.0
            || max_steps_f > max_safe
        {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!(
                    "ODE kernel `{kernel}` max_steps must be a positive integer >= 1, got {max_steps_f}"
                ),
            });
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_steps = max_steps_f as usize;
        (rtol, atol, max_steps)
    } else if kernel == ODE_BDF_TWO_POOL {
        (TRBDF2_RTOL, TRBDF2_ATOL, TRBDF2_MAX_STEPS)
    } else {
        (RK45_RTOL, RK45_ATOL, RK45_MAX_STEPS)
    };

    if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 || theta_t.dims.len() != 1 {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!("ODE kernel `{kernel}` expects 1D y0, ts, and theta tensors"),
        });
    }
    let state_dim = y0_t.dims[0];
    let time_dim = grid_times_t.dims[0];

    let y0 = y0_t.to_f64_vec(site)?;
    let t0 = init_time_t.to_scalar(site)?.as_f64(site)?;
    let ts = grid_times_t.to_f64_vec(site)?;
    let theta = theta_t.to_f64_vec(site)?;

    validate_time_grid(t0, &ts, site)?;
    validate_finite_slice(&y0, "y0", kernel, site)?;
    validate_finite_slice(&theta, "theta", kernel, site)?;

    let out_data = match kernel {
        ODE_RK45_LOTKA_VOLTERRA => {
            if y0.len() != 2 || theta.len() != 4 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "`{kernel}` expects y0 len 2 and theta len 4, got ({}, {})",
                        y0.len(),
                        theta.len()
                    ),
                });
            }
            let (alpha, beta, gamma, delta) = (theta[0], theta[1], theta[2], theta[3]);
            let ns = if active[0] { 2 } else { 0 } + if active[1] { 4 } else { 0 };
            let m = 2 * (1 + ns);
            let mut x0 = vec![0.0_f64; m];
            x0[0] = y0[0];
            x0[1] = y0[1];
            if active[0] {
                x0[2] = 1.0;
                x0[2 + ns + 1] = 1.0;
            }
            solve_dopri5_boost(&x0, 2, t0, &ts, rtol, atol, max_steps, site, |_t, x, dx| {
                let u = x[0];
                let v = x[1];
                dx[0] = (alpha - beta * v) * u;
                dx[1] = (-gamma + delta * u) * v;
                if ns > 0 {
                    let j00 = alpha - beta * v;
                    let j01 = -beta * u;
                    let j10 = delta * v;
                    let j11 = -gamma + delta * u;
                    let (sens_u, sens_v) = x[2..].split_at(ns);
                    let (dsens_u, dsens_v) = dx[2..].split_at_mut(ns);
                    for c in 0..ns {
                        dsens_u[c] = j00 * sens_u[c] + j01 * sens_v[c];
                        dsens_v[c] = j10 * sens_u[c] + j11 * sens_v[c];
                    }
                    if active[1] {
                        let p_off = ns - 4;
                        dsens_u[p_off] += u;
                        dsens_u[p_off + 1] += -(u * v);
                        dsens_v[p_off + 2] += -v;
                        dsens_v[p_off + 3] += u * v;
                    }
                }
                Ok(())
            })?
        }
        ODE_RK45_SIR => {
            if y0.len() != 3 || theta.len() != 3 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "`{kernel}` expects y0 len 3 and theta len 3, got ({}, {})",
                        y0.len(),
                        theta.len()
                    ),
                });
            }
            let (beta, gamma, pop) = (theta[0], theta[1], theta[2]);
            if pop <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "`ode_rk45_sir` population N must be strictly positive".into(),
                });
            }
            solve_dopri5_with_tol(&y0, t0, &ts, rtol, atol, max_steps, site, |_t, y, dy| {
                let s = y[0];
                let i = y[1];
                let infection = beta * s * i / pop;
                let recovery = gamma * i;
                dy[0] = -infection;
                dy[1] = infection - recovery;
                dy[2] = recovery;
                Ok(())
            })?
        }
        ODE_RK45_ONE_COMP_MM => match (y0.len(), theta.len()) {
            (2, 3) => {
                let (k_a, k_m, v_m) = (theta[0], theta[1], theta[2]);
                solve_dopri5_with_tol(&y0, t0, &ts, rtol, atol, max_steps, site, |_t, y, dy| {
                    let depot = y[0];
                    let conc = y[1];
                    let denom = k_m + conc;
                    if denom <= 0.0 {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: "`ode_rk45_one_comp_mm` encountered K_m + C <= 0".into(),
                        });
                    }
                    dy[0] = -k_a * depot;
                    dy[1] = k_a * depot - v_m * conc / denom;
                    Ok(())
                })?
            }
            (1, 4) => {
                let (k_a, k_m, v_m, d0) = (theta[0], theta[1], theta[2], theta[3]);
                solve_dopri5_with_tol(&y0, t0, &ts, rtol, atol, max_steps, site, |t, y, dy| {
                    let conc = y[0];
                    let denom = k_m + conc;
                    if denom <= 0.0 {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: "`ode_rk45_one_comp_mm` encountered K_m + C <= 0".into(),
                        });
                    }
                    let absorption = k_a * d0 * (-k_a * (t - t0)).exp();
                    dy[0] = absorption - v_m * conc / denom;
                    Ok(())
                })?
            }
            (ny, nt) => {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "`{kernel}` expects (y0 len 2, theta len 3) or (y0 len 1, theta len 4), got ({ny}, {nt})"
                    ),
                });
            }
        },
        ODE_BDF_TWO_POOL => {
            if y0.len() != 2 || (theta.len() != 3 && theta.len() != 4) {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "`{kernel}` expects y0 len 2 and theta len 3 or 4, got ({}, {})",
                        y0.len(),
                        theta.len()
                    ),
                });
            }
            let k1 = theta[0];
            let k2 = theta[1];
            let alpha21 = theta[2];
            let alpha12 = if theta.len() == 4 { theta[3] } else { 0.0 };
            let mat = [-k1, alpha12 * k2, alpha21 * k1, -k2];
            solve_trbdf2_linear2_with_tol(
                [y0[0], y0[1]],
                t0,
                &ts,
                mat,
                rtol,
                atol,
                max_steps,
                site,
            )?
        }
        other => {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unknown ODE kernel `{other}`"),
            });
        }
    };

    Ok(Tensor::from_f64(
        vec![time_dim, state_dim],
        vec![ts.len(), y0.len()],
        &out_data,
    ))
}

pub(crate) fn validate_finite_slice(
    vals: &[f64],
    label: &str,
    kernel: &str,
    site: SourceSpan,
) -> Result<(), Outcome> {
    for &v in vals {
        if !v.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: if v.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: format!("non-finite entry in `{label}` for `{kernel}`"),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_time_grid(t0: f64, ts: &[f64], site: SourceSpan) -> Result<(), Outcome> {
    if !t0.is_finite() {
        return Err(Outcome::Fault {
            site,
            kind: if t0.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: "non-finite initial time t0".into(),
        });
    }
    let Some(&first) = ts.first() else {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: "ODE output times `ts` must be non-empty".into(),
        });
    };
    if !first.is_finite() {
        return Err(Outcome::Fault {
            site,
            kind: if first.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: "non-finite output time ts[0]".into(),
        });
    }
    if first <= t0 {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: format!(
                "ODE output times `ts` must satisfy ts[0] > t0 and ts[i] >= ts[i - 1] (got ts[0]={first}, t0={t0})"
            ),
        });
    }
    let mut prev = first;
    for (i, &t) in ts.iter().enumerate().skip(1) {
        if !t.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: if t.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: format!("non-finite output time ts[{i}]"),
            });
        }
        if t < prev {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!(
                    "ODE output times `ts` must satisfy ts[0] > t0 and ts[i] >= ts[i - 1] (got ts[{i}]={t}, prev={prev})"
                ),
            });
        }
        prev = t;
    }
    Ok(())
}

/// Scale-aware adaptive Dormand-Prince RK4(5) (DOPRI5) integrator with FSAL property
/// using default `(RK45_RTOL, RK45_ATOL, RK45_MAX_STEPS)`.
#[allow(dead_code)]
pub(crate) fn solve_dopri5<F>(
    y0: &[f64],
    t0: f64,
    ts: &[f64],
    site: SourceSpan,
    rhs: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    solve_dopri5_with_tol(y0, t0, ts, RK45_RTOL, RK45_ATOL, RK45_MAX_STEPS, site, rhs)
}

/// Scale-aware adaptive Dormand-Prince RK4(5) (DOPRI5) integrator with FSAL property
/// and explicit `(rtol, atol, max_steps)`, used for `ode_rk45_sir`, `ode_rk45_one_comp_mm`,
/// and user-defined symbolic `ode_rk45`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn solve_dopri5_with_tol<F>(
    y0: &[f64],
    t0: f64,
    ts: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
    site: SourceSpan,
    mut rhs: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y0.len();
    let mut out = Vec::with_capacity(ts.len() * n);
    if ts.is_empty() {
        return Ok(out);
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k1 = vec![0.0_f64; n];
    let mut k2 = vec![0.0_f64; n];
    let mut k3 = vec![0.0_f64; n];
    let mut k4 = vec![0.0_f64; n];
    let mut k5 = vec![0.0_f64; n];
    let mut k6 = vec![0.0_f64; n];
    let mut k7 = vec![0.0_f64; n];
    let mut y_stage = vec![0.0_f64; n];
    let mut y_next = vec![0.0_f64; n];

    rhs(t, &y, &mut k1)?;
    let mut step_size = initial_step_size(&y, &k1, ts[ts.len() - 1] - t0, rtol, atol);
    let mut steps = 0usize;

    for &t_target in ts {
        if t_target <= t {
            out.extend_from_slice(&y);
            continue;
        }
        while t < t_target {
            if steps >= max_steps {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::BudgetExceeded,
                    message: format!("RK45 ODE solver exceeded max steps ({max_steps})"),
                });
            }
            let remaining = t_target - t;
            let step = step_size.min(remaining);
            if step <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "RK45 step size underflowed to zero".into(),
                });
            }

            dopri5_stages(
                t,
                step,
                &y,
                &k1,
                &mut k2,
                &mut k3,
                &mut k4,
                &mut k5,
                &mut k6,
                &mut k7,
                &mut y_stage,
                &mut y_next,
                &mut rhs,
            )?;
            steps += 1;

            let err_norm =
                dopri5_error_norm(&y, &y_next, &k1, &k3, &k4, &k5, &k6, &k7, step, rtol, atol);
            let hit_target = (remaining - step).abs() <= f64::EPSILON * t_target.abs().max(1.0);

            if err_norm <= 1.0 && y_next.iter().all(|v| v.is_finite()) {
                t = if hit_target { t_target } else { t + step };
                y.copy_from_slice(&y_next);
                k1.copy_from_slice(&k7);
                let factor = if err_norm <= 0.0 {
                    5.0
                } else {
                    (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
                };
                if !hit_target {
                    step_size = step * factor;
                } else if factor > 1.0 {
                    step_size = step_size.max(step * factor.min(2.0));
                }
            } else {
                let factor = if err_norm.is_finite() && err_norm > 0.0 {
                    (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                step_size = step * factor;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "RK45 step size collapsed below machine precision".into(),
                    });
                }
            }
        }
        out.extend_from_slice(&y);
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn dopri5_error_norm(
    y: &[f64],
    y_next: &[f64],
    k1: &[f64],
    k3: &[f64],
    k4: &[f64],
    k5: &[f64],
    k6: &[f64],
    k7: &[f64],
    h: f64,
    rtol: f64,
    atol: f64,
) -> f64 {
    let n = y.len();
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let err_i = h
            * ((71.0 / 57_600.0) * k1[i] - (71.0 / 16_695.0) * k3[i] + (71.0 / 1_920.0) * k4[i]
                - (17_253.0 / 339_200.0) * k5[i]
                + (22.0 / 525.0) * k6[i]
                - 0.025 * k7[i]);
        let scale = atol + rtol * y[i].abs().max(y_next[i].abs());
        let ratio = err_i / scale;
        sum_sq += ratio * ratio;
    }
    #[allow(clippy::cast_precision_loss)]
    (sum_sq / (n as f64)).sqrt()
}

fn initial_step_size(y0: &[f64], f0: &[f64], span: f64, rtol: f64, atol: f64) -> f64 {
    let n = y0.len();
    let mut norm_y = 0.0_f64;
    let mut norm_f = 0.0_f64;
    for i in 0..n {
        let sc = atol + rtol * y0[i].abs();
        norm_y += (y0[i] / sc).powi(2);
        norm_f += (f0[i] / sc).powi(2);
    }
    #[allow(clippy::cast_precision_loss)]
    let d0 = (norm_y / n as f64).sqrt();
    #[allow(clippy::cast_precision_loss)]
    let d1 = (norm_f / n as f64).sqrt();
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6 * span.max(1.0)
    } else {
        0.01 * (d0 / d1)
    };
    h0.clamp(1e-12, span.max(1e-12))
}

/// Fifth-order Dormand-Prince stage weights (stages 1, 3, 4, 5, 6).
const DOPRI5_FIFTH_ORDER: [f64; 5] = [
    35.0 / 384.0,
    500.0 / 1_113.0,
    125.0 / 192.0,
    -2_187.0 / 6_784.0,
    11.0 / 84.0,
];

/// Fifth minus fourth order Dormand-Prince error weights (stages 1, 3, 4, 5, 6, 7).
const DOPRI5_ERROR_WEIGHTS: [f64; 6] = [
    35.0 / 384.0 - 5_179.0 / 57_600.0,
    500.0 / 1_113.0 - 7_571.0 / 16_695.0,
    125.0 / 192.0 - 393.0 / 640.0,
    -2_187.0 / 6_784.0 + 92_097.0 / 339_200.0,
    11.0 / 84.0 - 187.0 / 2_100.0,
    -1.0 / 40.0,
];

/// Shampine/Boost 5th-order dense-output interpolation weights for fraction `theta` of a step.
fn dopri5_interp(theta: f64) -> [f64; 6] {
    let [b1, b3, b4, b5, b6] = DOPRI5_FIFTH_ORDER;
    let x1 = 5.0 * (2_558_722_523.0 - 31_403_016.0 * theta) / 11_282_082_432.0;
    let x3 = 100.0 * (882_725_551.0 - 15_701_508.0 * theta) / 32_700_410_799.0;
    let x4 = 25.0 * (443_332_067.0 - 31_403_016.0 * theta) / 1_880_347_072.0;
    let x5 = 32_805.0 * (23_143_187.0 - 3_489_224.0 * theta) / 199_316_789_632.0;
    let x6 = 55.0 * (29_972_135.0 - 7_076_736.0 * theta) / 822_651_844.0;
    let x7 = 10.0 * (7_414_447.0 - 829_305.0 * theta) / 29_380_423.0;
    let (tm1, sq) = (theta - 1.0, theta * theta);
    let (p0, p1, p2, p3) = (
        sq * (3.0 - 2.0 * theta),
        sq * tm1,
        sq * tm1 * tm1,
        theta * tm1 * tm1,
    );
    [
        p0 * b1 - p2 * x1 + p3,
        p0 * b3 + p2 * x3,
        p0 * b4 - p2 * x4,
        p0 * b5 + p2 * x5,
        p0 * b6 - p2 * x6,
        p1 + p2 * x7,
    ]
}

/// Independent Boost.Odeint controlled dense-output Dormand-Prince RK4(5) (DOPRI5) integrator:
/// - `h0 = 0.1` initial step size
/// - Boost max error norm `max_i |err_i| / (atol + rtol * (|x_i| + |h| * |k1_i|))` over all `m`
///   coupled state + sensitivity entries
/// - 5th-order dense output interpolation at each output time `ts[done]`
/// - Step counter reset to `0` after each output time (per-interval `max_steps`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn solve_dopri5_boost<F>(
    x0: &[f64],
    n_states: usize,
    t0: f64,
    ts: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
    site: SourceSpan,
    mut rhs: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let dim = x0.len();
    let mut out = Vec::with_capacity(ts.len() * n_states);
    if ts.is_empty() {
        return Ok(out);
    }

    let mut cur = x0.to_vec();
    let mut next_state = vec![0.0_f64; dim];
    let mut tmp = vec![0.0_f64; dim];
    let mut k1 = vec![0.0_f64; dim];
    let mut k2 = vec![0.0_f64; dim];
    let mut k3 = vec![0.0_f64; dim];
    let mut k4 = vec![0.0_f64; dim];
    let mut k5 = vec![0.0_f64; dim];
    let mut k6 = vec![0.0_f64; dim];
    let mut k7 = vec![0.0_f64; dim];

    let last = ts[ts.len() - 1];
    let reached = |a: f64, b: f64| a - b <= f64::EPSILON;
    let mut t_old = t0;
    let mut t_cur = t0;
    let mut dt = RK45_FIRST_STEP;
    let mut fresh = true;
    let mut done = 0usize;
    let mut steps = 0usize;

    loop {
        while done < ts.len() && reached(ts[done], t_cur) {
            let step_len = t_cur - t_old;
            if step_len <= 0.0 {
                out.extend_from_slice(&cur[..n_states]);
            } else {
                let weights = dopri5_interp((ts[done] - t_old) / step_len).map(|w| step_len * w);
                for idx in 0..n_states {
                    let interp_val = next_state[idx]
                        + weights[0] * k1[idx]
                        + weights[1] * k3[idx]
                        + weights[2] * k4[idx]
                        + weights[3] * k5[idx]
                        + weights[4] * k6[idx]
                        + weights[5] * k7[idx];
                    out.push(interp_val);
                }
            }
            done += 1;
            steps = 0;
        }
        if done == ts.len() {
            return Ok(out);
        }
        if !reached(t_cur + dt, last) {
            dt = last - t_cur;
            fresh = true;
        }
        if steps == max_steps {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::BudgetExceeded,
                message: format!("RK45 ODE solver exceeded max steps ({max_steps})"),
            });
        }
        steps += 1;
        if fresh {
            rhs(t_cur, &cur, &mut k1)?;
            fresh = false;
        } else {
            std::mem::swap(&mut k1, &mut k7);
        }
        t_old = t_cur;
        let mut rejected = 0usize;
        loop {
            let step = dt;
            dopri5_stages(
                t_cur,
                step,
                &cur,
                &k1,
                &mut k2,
                &mut k3,
                &mut k4,
                &mut k5,
                &mut k6,
                &mut k7,
                &mut tmp,
                &mut next_state,
                &mut rhs,
            )?;

            let err_w = DOPRI5_ERROR_WEIGHTS.map(|w| step * w);
            let h_abs = step.abs();
            let mut error = 0.0_f64;
            for idx in 0..dim {
                let diff = err_w[0] * k1[idx]
                    + err_w[1] * k3[idx]
                    + err_w[2] * k4[idx]
                    + err_w[3] * k5[idx]
                    + err_w[4] * k6[idx]
                    + err_w[5] * k7[idx];
                let scale_mag = cur[idx].abs() + h_abs * k1[idx].abs();
                error = error.max(diff.abs() / (atol + rtol * scale_mag));
            }
            if error > 1.0 {
                dt *= (0.9 * error.powf(-1.0 / 3.0)).max(0.2);
                rejected += 1;
                if rejected == RK45_MAX_REJECTIONS {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: format!(
                            "RK45 ODE solver exceeded max rejected steps ({RK45_MAX_REJECTIONS})"
                        ),
                    });
                }
                continue;
            }
            t_cur += step;
            if error < 0.5 {
                dt *= 0.9 * error.max(5.0_f64.powi(-5)).powf(-1.0 / 5.0);
            }
            break;
        }
        if !next_state.iter().all(|v| v.is_finite()) {
            let has_nan = next_state.iter().any(|v| v.is_nan());
            return Err(Outcome::Fault {
                site,
                kind: if has_nan {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "RK45 ODE solver produced non-finite state".into(),
            });
        }
        std::mem::swap(&mut cur, &mut next_state);
    }
}

#[allow(clippy::too_many_arguments)]
fn dopri5_stages<F>(
    t: f64,
    h: f64,
    y: &[f64],
    k1: &[f64],
    k2: &mut [f64],
    k3: &mut [f64],
    k4: &mut [f64],
    k5: &mut [f64],
    k6: &mut [f64],
    k7: &mut [f64],
    y_stage: &mut [f64],
    y_next: &mut [f64],
    rhs: &mut F,
) -> Result<(), Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y.len();
    let c21 = h / 5.0;
    for i in 0..n {
        y_stage[i] = y[i] + c21 * k1[i];
    }
    rhs(t + h * (1.0 / 5.0), y_stage, k2)?;

    let (c31, c32) = (h * (3.0 / 40.0), h * (9.0 / 40.0));
    for i in 0..n {
        y_stage[i] = y[i] + c31 * k1[i] + c32 * k2[i];
    }
    rhs(t + h * (3.0 / 10.0), y_stage, k3)?;

    let [c41, c42, c43] = [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0].map(|b| h * b);
    for i in 0..n {
        y_stage[i] = y[i] + c41 * k1[i] + c42 * k2[i] + c43 * k3[i];
    }
    rhs(t + h * (4.0 / 5.0), y_stage, k4)?;

    let [c51, c52, c53, c54] = [
        19_372.0 / 6_561.0,
        -25_360.0 / 2_187.0,
        64_448.0 / 6_561.0,
        -212.0 / 729.0,
    ]
    .map(|b| h * b);
    for i in 0..n {
        y_stage[i] = y[i] + c51 * k1[i] + c52 * k2[i] + c53 * k3[i] + c54 * k4[i];
    }
    rhs(t + h * (8.0 / 9.0), y_stage, k5)?;

    let [c61, c62, c63, c64, c65] = [
        9_017.0 / 3_168.0,
        -355.0 / 33.0,
        46_732.0 / 5_247.0,
        49.0 / 176.0,
        -5_103.0 / 18_656.0,
    ]
    .map(|b| h * b);
    for i in 0..n {
        y_stage[i] = y[i] + c61 * k1[i] + c62 * k2[i] + c63 * k3[i] + c64 * k4[i] + c65 * k5[i];
    }
    rhs(t + h, y_stage, k6)?;

    let [b1, b3, b4, b5, b6] = DOPRI5_FIFTH_ORDER.map(|b| h * b);
    for i in 0..n {
        y_next[i] = y[i] + b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i];
    }
    rhs(t + h, y_next, k7)?;
    Ok(())
}

/// Adaptive L-stable implicit TR-BDF2 integrator for stiff 2×2 linear ODEs `dy/dt = A y`.
///
/// Uses exact analytical 2×2 linear solves and step-doubling error estimation,
/// retaining strict L-stability (accepting the 2-half-step TR-BDF2 value directly)
/// for extreme eigenvalue stiffness ratios (`1e4+`).
#[allow(clippy::too_many_arguments)]
fn solve_trbdf2_linear2_with_tol(
    y0: [f64; 2],
    t0: f64,
    ts: &[f64],
    mat: [f64; 4],
    rtol: f64,
    atol: f64,
    max_steps: usize,
    site: SourceSpan,
) -> Result<Vec<f64>, Outcome> {
    let mut out = Vec::with_capacity(ts.len() * 2);
    if ts.is_empty() {
        return Ok(out);
    }

    let mut t = t0;
    let mut y = y0;
    let f0 = [mat[0] * y[0] + mat[1] * y[1], mat[2] * y[0] + mat[3] * y[1]];
    let mut step_size = initial_step_size(&y, &f0, ts[ts.len() - 1] - t0, rtol, atol);

    for &t_target in ts {
        if (t_target - t).abs() <= 0.0 {
            out.extend_from_slice(&y);
            continue;
        }
        let mut steps = 0usize;
        while t < t_target {
            if steps >= max_steps {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::BudgetExceeded,
                    message: format!("TR-BDF2 ODE solver exceeded max steps ({max_steps})"),
                });
            }
            let remaining = t_target - t;
            let step = step_size.min(remaining);
            if step <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "TR-BDF2 step size underflowed to zero".into(),
                });
            }
            steps += 1;

            let full = trbdf2_step_linear2(y, mat, step);
            let half1 = trbdf2_step_linear2(y, mat, 0.5 * step);
            let half2 = half1.and_then(|mid| trbdf2_step_linear2(mid, mat, 0.5 * step));

            let (Some(y_full), Some(y_half2)) = (full, half2) else {
                step_size = 0.5 * step;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "TR-BDF2 implicit matrix singular down to machine precision"
                            .into(),
                    });
                }
                continue;
            };

            let mut sum_sq = 0.0_f64;
            for i in 0..2 {
                let err_i = (y_half2[i] - y_full[i]).abs() / 3.0;
                let scale = atol + rtol * y[i].abs().max(y_half2[i].abs());
                let ratio = err_i / scale;
                sum_sq += ratio * ratio;
            }
            let err_norm = (0.5 * sum_sq).sqrt();
            let hit_target = (remaining - step).abs() <= f64::EPSILON * t_target.abs().max(1.0);

            if err_norm <= 1.0 && y_half2.iter().all(|v| v.is_finite()) {
                t = if hit_target { t_target } else { t + step };
                y = y_half2;
                let factor = if err_norm <= 0.0 {
                    4.0
                } else {
                    (0.9 * err_norm.powf(-1.0 / 3.0)).clamp(0.25, 4.0)
                };
                if !hit_target {
                    step_size = step * factor;
                } else if factor > 1.0 {
                    step_size = step_size.max(step * factor.min(2.0));
                }
            } else {
                let factor = if err_norm.is_finite() && err_norm > 0.0 {
                    (0.9 * err_norm.powf(-1.0 / 3.0)).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                step_size = step * factor;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "TR-BDF2 step size collapsed below machine precision".into(),
                    });
                }
            }
        }
        out.extend_from_slice(&y);
    }

    Ok(out)
}

/// Single L-stable TR-BDF2 step for `dy/dt = A y` (`A = [a00, a01, a10, a11]`).
fn trbdf2_step_linear2(y: [f64; 2], mat: [f64; 4], h: f64) -> Option<[f64; 2]> {
    let gamma = 2.0 - std::f64::consts::SQRT_2;
    let d = 0.5 * gamma;
    let denom_w = gamma * (2.0 - gamma);
    let c_g = 1.0 / denom_w;
    let c_n = -((1.0 - gamma) * (1.0 - gamma)) / denom_w;

    let dh = d * h;
    let [a00, a01, a10, a11] = mat;

    // Shared implicit matrix M = I - d * h * A
    let m00 = 1.0 - dh * a00;
    let m01 = -dh * a01;
    let m10 = -dh * a10;
    let m11 = 1.0 - dh * a11;
    let det = m00 * m11 - m01 * m10;
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }

    // Stage 1 (TR): M * y_g = (I + d * h * A) * y
    let rhs1_0 = (1.0 + dh * a00) * y[0] + dh * a01 * y[1];
    let rhs1_1 = dh * a10 * y[0] + (1.0 + dh * a11) * y[1];
    let yg0 = (m11 * rhs1_0 - m01 * rhs1_1) / det;
    let yg1 = (-m10 * rhs1_0 + m00 * rhs1_1) / det;

    // Stage 2 (BDF2): M * y_next = c_g * y_g + c_n * y
    let rhs2_0 = c_g * yg0 + c_n * y[0];
    let rhs2_1 = c_g * yg1 + c_n * y[1];
    let yn0 = (m11 * rhs2_0 - m01 * rhs2_1) / det;
    let yn1 = (-m10 * rhs2_0 + m00 * rhs2_1) / det;

    if yn0.is_finite() && yn1.is_finite() {
        Some([yn0, yn1])
    } else {
        None
    }
}

/// Independent pure-Rust adaptive 5-stage 4th-order L-stable stiffly accurate SDIRK4(3)
/// integrator (Hairer & Wanner II, Section IV.6, Table 6.5, `gamma = 1/4`) for general
/// stiff `N`-dimensional ODEs `dy/dt = f(t, y)`.
///
/// Deliberately uses a completely independent numerical family (one-step SDIRK with
/// central-FD Jacobian) from `numenomics-ir`'s multistep BDF1–BDF5 for differential
/// verification in `audit_plan`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn solve_sdirk4_general_with_tol<F>(
    y0: &[f64],
    t0: f64,
    ts: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
    site: SourceSpan,
    mut rhs: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    const GAMMA: f64 = 0.25;
    const C: [f64; 5] = [0.25, 0.75, 11.0 / 20.0, 0.5, 1.0];
    // Off-diagonal lower-triangular Butcher coefficients A[s][j] (j < s).
    const A: [[f64; 5]; 5] = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0, 0.0],
        [17.0 / 50.0, -1.0 / 25.0, 0.0, 0.0, 0.0],
        [371.0 / 1360.0, -137.0 / 2720.0, 15.0 / 544.0, 0.0, 0.0],
        [25.0 / 24.0, -49.0 / 48.0, 125.0 / 16.0, -85.0 / 12.0, 0.0],
    ];
    // Error weights e_s = b_s - b_hat_s (b = [25/24, -49/48, 125/16, -85/12, 1/4],
    // b_hat = [59/48, -17/96, 225/32, -85/12, 0]).
    const E: [f64; 5] = [
        25.0 / 24.0 - 59.0 / 48.0,
        -49.0 / 48.0 - (-17.0 / 96.0),
        125.0 / 16.0 - 225.0 / 32.0,
        0.0,
        0.25,
    ];

    let n = y0.len();
    let mut out = Vec::with_capacity(ts.len() * n);
    if ts.is_empty() {
        return Ok(out);
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut f0 = vec![0.0_f64; n];
    rhs(t, &y, &mut f0)?;

    let mut step_size = initial_step_size(&y, &f0, ts[ts.len() - 1] - t0, rtol, atol);

    let mut ks = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut base = vec![0.0_f64; n];
    let mut y_stage = vec![0.0_f64; n];

    for &t_target in ts {
        if (t_target - t).abs() <= 0.0 {
            out.extend_from_slice(&y);
            continue;
        }
        let mut steps = 0usize;
        while t < t_target {
            if steps >= max_steps {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::BudgetExceeded,
                    message: format!("SDIRK4 ODE solver exceeded max steps ({max_steps})"),
                });
            }
            let remaining = t_target - t;
            let step = step_size.min(remaining);
            if step <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "SDIRK4 step size underflowed to zero".into(),
                });
            }
            steps += 1;

            let dh = GAMMA * step;
            let mut mat = build_implicit_matrix(t, &y, dh, &mut rhs)?;
            let mut stage_ok = true;
            let mut y_guess = y.clone();

            for s in 0..5 {
                base.copy_from_slice(&y);
                for j in 0..s {
                    let a_sj = A[s][j] * step;
                    if a_sj != 0.0 {
                        for i in 0..n {
                            base[i] += a_sj * ks[j][i];
                        }
                    }
                }
                let t_stage = t + C[s] * step;
                let Some(sol) = newton_solve_stage_with_tol(
                    t_stage, &y_guess, &base, dh, rtol, atol, &mut mat, &mut rhs,
                )?
                else {
                    stage_ok = false;
                    break;
                };
                y_stage.copy_from_slice(&sol);
                for i in 0..n {
                    ks[s][i] = (y_stage[i] - base[i]) / dh;
                }
                y_guess.copy_from_slice(&y_stage);
            }

            if !stage_ok || !y_stage.iter().all(|v| v.is_finite()) {
                step_size = 0.5 * step;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "SDIRK4 implicit solver failed down to machine precision".into(),
                    });
                }
                continue;
            }

            let mut sum_sq = 0.0_f64;
            for i in 0..n {
                let err_i = step
                    * (E[0] * ks[0][i]
                        + E[1] * ks[1][i]
                        + E[2] * ks[2][i]
                        + E[3] * ks[3][i]
                        + E[4] * ks[4][i]);
                let scale = atol + rtol * y[i].abs().max(y_stage[i].abs());
                let ratio = err_i / scale;
                sum_sq += ratio * ratio;
            }
            #[allow(clippy::cast_precision_loss)]
            let err_norm = (sum_sq / (n as f64)).sqrt();
            let hit_target = (remaining - step).abs() <= f64::EPSILON * t_target.abs().max(1.0);

            if err_norm <= 1.0 && err_norm.is_finite() {
                t = if hit_target { t_target } else { t + step };
                y.copy_from_slice(&y_stage);
                let factor = if err_norm <= 0.0 {
                    5.0
                } else {
                    (0.9 * err_norm.powf(-0.25)).clamp(0.2, 5.0)
                };
                if !hit_target {
                    step_size = step * factor;
                } else if factor > 1.0 {
                    step_size = step_size.max(step * factor.min(2.0));
                }
            } else {
                let factor = if err_norm.is_finite() && err_norm > 0.0 {
                    (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                step_size = step * factor;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "SDIRK4 step size collapsed below machine precision".into(),
                    });
                }
            }
        }
        out.extend_from_slice(&y);
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn newton_solve_stage_with_tol<F>(
    t_stage: f64,
    y_init: &[f64],
    base_rhs: &[f64],
    dh: f64,
    rtol: f64,
    atol: f64,
    mat: &mut Vec<f64>,
    rhs: &mut F,
) -> Result<Option<Vec<f64>>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y_init.len();
    let mut y_cur = y_init.to_vec();
    let mut f_cur = vec![0.0_f64; n];
    let mut res = vec![0.0_f64; n];
    let newton_tol = (10.0 * f64::EPSILON / rtol).max(0.01_f64.min(rtol.sqrt()));

    for iter in 0..12usize {
        if iter == 4 || iter == 8 {
            *mat = build_implicit_matrix(t_stage, &y_cur, dh, rhs)?;
        }
        if rhs(t_stage, &y_cur, &mut f_cur).is_err() {
            return Ok(None);
        }
        for i in 0..n {
            res[i] = base_rhs[i] + dh * f_cur[i] - y_cur[i];
        }
        let Some(delta) = solve_linear_system(n, mat, &res) else {
            return Ok(None);
        };
        let mut sum_sq = 0.0_f64;
        for i in 0..n {
            let next_val = y_cur[i] + delta[i];
            if !next_val.is_finite() {
                return Ok(None);
            }
            let scale = atol + rtol * y_cur[i].abs().max(next_val.abs());
            let r = delta[i] / scale;
            sum_sq += r * r;
            y_cur[i] = next_val;
        }
        #[allow(clippy::cast_precision_loss)]
        let norm = (sum_sq / (n as f64)).sqrt();
        if norm.is_finite() && norm <= newton_tol {
            return Ok(Some(y_cur));
        }
    }
    Ok(None)
}

/// Independent pure-Rust damped Newton-Raphson algebraic root-finder with central-FD Jacobian,
/// partial-pivoting Gaussian elimination, Armijo backtracking line search on `0.5 * ||F(y)||_2^2`,
/// strict `(rel_tol, f_tol, max_steps)` convergence verification, and nonsingular Jacobian check.
#[allow(clippy::too_many_lines)]
pub(crate) fn solve_algebra_newton_ref<F>(
    y_guess: &[f64],
    rel_tol: f64,
    f_tol: f64,
    max_steps: usize,
    site: SourceSpan,
    mut residual: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y_guess.len();
    if n == 0 {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "`algebra_solver` initial guess must be non-empty".into(),
        });
    }
    let mut y = y_guess.to_vec();
    let mut f = vec![0.0_f64; n];
    residual(&y, &mut f)?;
    if !f.iter().all(|v| v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "`algebra_solver` non-finite initial residual".into(),
        });
    }

    let norms = |v: &[f64]| -> (f64, f64) {
        let mut inf = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in v {
            inf = inf.max(x.abs());
            s2 += x * x;
        }
        (inf, 0.5 * s2)
    };
    let rel_step_norm = |step: &[f64], cur: &[f64]| -> f64 {
        step.iter()
            .zip(cur)
            .fold(0.0_f64, |m, (&s, &c)| m.max(s.abs() / (1.0 + c.abs())))
    };

    let build_fd_jac = |yv: &[f64], res_fn: &mut F| -> Result<Vec<f64>, Outcome> {
        let mut jac = vec![0.0_f64; n * n];
        let mut yp = yv.to_vec();
        let mut fp = vec![0.0_f64; n];
        let mut fm = vec![0.0_f64; n];
        for col in 0..n {
            let orig = yv[col];
            let eps = 1e-7 * (1.0 + orig.abs());
            yp[col] = orig + eps;
            res_fn(&yp, &mut fp)?;
            yp[col] = orig - eps;
            res_fn(&yp, &mut fm)?;
            yp[col] = orig;
            let inv = 0.5 / eps;
            for row in 0..n {
                jac[row * n + col] = (fp[row] - fm[row]) * inv;
            }
        }
        Ok(jac)
    };

    let (mut f_inf, mut phi) = norms(&f);
    let mut converged = false;

    if f_inf <= f_tol {
        let jac = build_fd_jac(&y, &mut residual)?;
        let neg_f: Vec<f64> = f.iter().map(|v| -v).collect();
        let Some(step) = solve_linear_system_strict(n, &jac, &neg_f) else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "`algebra_solver` singular Jacobian at initial root".into(),
            });
        };
        if rel_step_norm(&step, &y) <= rel_tol {
            converged = true;
        }
    }

    let mut y_cand = vec![0.0_f64; n];
    let mut f_cand = vec![0.0_f64; n];
    let mut iter = 0usize;
    while !converged && iter < max_steps {
        iter += 1;
        let jac = build_fd_jac(&y, &mut residual)?;
        let neg_f: Vec<f64> = f.iter().map(|v| -v).collect();
        let Some(step) = solve_linear_system_strict(n, &jac, &neg_f) else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "`algebra_solver` encountered singular Jacobian".into(),
            });
        };

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut full_step = false;
        let mut cand_inf = 0.0_f64;
        let mut cand_phi = 0.0_f64;
        for ls in 0..=25usize {
            let mut ok = true;
            for i in 0..n {
                let v = y[i] + alpha * step[i];
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                y_cand[i] = v;
            }
            if ok && residual(&y_cand, &mut f_cand).is_ok() && f_cand.iter().all(|v| v.is_finite())
            {
                let (ci, cp) = norms(&f_cand);
                if ci.is_finite()
                    && cp.is_finite()
                    && (cp <= (1.0 - 2.0 * 1e-4 * alpha) * phi
                        || (ls == 0 && ci <= f_tol)
                        || cp <= 1e-30 * phi.max(1.0))
                {
                    cand_inf = ci;
                    cand_phi = cp;
                    accepted = true;
                    full_step = ls == 0;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "`algebra_solver` line search failed to decrease residual".into(),
            });
        }
        // Check the unscaled Newton step and require a full undamped step (`full_step`)
        // so tiny Armijo backtracking steps never declare false convergence.
        let sr = rel_step_norm(&step, &y_cand);
        y.copy_from_slice(&y_cand);
        f.copy_from_slice(&f_cand);
        f_inf = cand_inf;
        phi = cand_phi;
        if full_step && f_inf <= f_tol && sr <= rel_tol {
            converged = true;
        }
    }

    if !converged || f_inf > f_tol || !y.iter().all(|v| v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::BudgetExceeded,
            message: format!("`algebra_solver` failed to converge within max_steps ({max_steps})"),
        });
    }

    // Certify non-singular Jacobian at the converged root (IFT validity).
    let jac = build_fd_jac(&y, &mut residual)?;
    let ones = vec![1.0_f64; n];
    if solve_linear_system_strict(n, &jac, &ones).is_none() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: "`algebra_solver` singular Jacobian at converged root".into(),
        });
    }
    Ok(y)
}

/// Solves `A x = b` via Gaussian elimination with partial pivoting and relative pivot
/// singularity check (`1e-13 * max_abs(A)`).
fn solve_linear_system_strict(n: usize, mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let mut max_abs = 0.0_f64;
    for &v in mat {
        if !v.is_finite() {
            return None;
        }
        max_abs = max_abs.max(v.abs());
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return None;
    }
    let thresh = (1e-13 * max_abs).max(1e-30);
    let mut work = mat.to_vec();
    let mut sol_rhs = rhs.to_vec();
    for pivot_col in 0..n {
        let mut pivot_row = pivot_col;
        let mut pivot_abs = work[pivot_col * n + pivot_col].abs();
        for row in (pivot_col + 1)..n {
            let cand = work[row * n + pivot_col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= thresh {
            return None;
        }
        if pivot_row != pivot_col {
            for col in pivot_col..n {
                work.swap(pivot_col * n + col, pivot_row * n + col);
            }
            sol_rhs.swap(pivot_col, pivot_row);
        }
        let diag = work[pivot_col * n + pivot_col];
        for row in (pivot_col + 1)..n {
            let factor = work[row * n + pivot_col] / diag;
            work[row * n + pivot_col] = 0.0;
            for col in (pivot_col + 1)..n {
                work[row * n + col] -= factor * work[pivot_col * n + col];
            }
            sol_rhs[row] -= factor * sol_rhs[pivot_col];
        }
    }
    let mut result = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = sol_rhs[row];
        for col in (row + 1)..n {
            sum -= work[row * n + col] * result[col];
        }
        let diag = work[row * n + row];
        if !diag.is_finite() || diag.abs() <= thresh {
            return None;
        }
        let val = sum / diag;
        if !val.is_finite() {
            return None;
        }
        result[row] = val;
    }
    Some(result)
}

/// Adaptive L-stable implicit TR-BDF2 integrator for general `N`-dimensional
/// (potentially stiff or nonlinear) ODEs `dy/dt = f(t, y)`.
///
/// Uses central finite-difference Jacobians, modified Newton iteration, and
/// pure-Rust Gaussian elimination with partial pivoting (zero shared kernels).
#[allow(dead_code, clippy::too_many_lines)]
pub(crate) fn solve_trbdf2_general<F>(
    y0: &[f64],
    t0: f64,
    ts: &[f64],
    site: SourceSpan,
    mut rhs: F,
) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y0.len();
    let mut out = Vec::with_capacity(ts.len() * n);
    if ts.is_empty() {
        return Ok(out);
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut f0 = vec![0.0_f64; n];
    let mut f_mid = vec![0.0_f64; n];
    rhs(t, &y, &mut f0)?;

    let mut step_size = (ts[ts.len() - 1] - t0).max(1e-12) * 1e-3;
    let mut steps = 0usize;

    for &t_target in ts {
        if (t_target - t).abs() <= 0.0 {
            out.extend_from_slice(&y);
            continue;
        }
        while t < t_target {
            if steps >= TRBDF2_MAX_STEPS {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::BudgetExceeded,
                    message: format!("TR-BDF2 ODE solver exceeded max steps ({TRBDF2_MAX_STEPS})"),
                });
            }
            let remaining = t_target - t;
            let step = step_size.min(remaining);
            if step <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "TR-BDF2 step size underflowed to zero".into(),
                });
            }
            steps += 1;

            let full = trbdf2_step_general(t, &y, &f0, step, &mut rhs)?;
            let half1 = trbdf2_step_general(t, &y, &f0, 0.5 * step, &mut rhs)?;
            let half2 = match half1 {
                Some(ref y_mid) => {
                    rhs(t + 0.5 * step, y_mid, &mut f_mid)?;
                    trbdf2_step_general(t + 0.5 * step, y_mid, &f_mid, 0.5 * step, &mut rhs)?
                }
                None => None,
            };

            let (Some(y_full), Some(y_half2)) = (full, half2) else {
                step_size = 0.5 * step;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "TR-BDF2 implicit solver failed down to machine precision".into(),
                    });
                }
                continue;
            };

            let mut sum_sq = 0.0_f64;
            for i in 0..n {
                let err_i = (y_half2[i] - y_full[i]).abs() / 3.0;
                let scale = TRBDF2_ATOL + TRBDF2_RTOL * y[i].abs().max(y_half2[i].abs());
                let ratio = err_i / scale;
                sum_sq += ratio * ratio;
            }
            #[allow(clippy::cast_precision_loss)]
            let err_norm = (sum_sq / (n as f64)).sqrt();
            let hit_target = (remaining - step).abs() <= f64::EPSILON * t_target.abs().max(1.0);

            if err_norm <= 1.0 && y_half2.iter().all(|v| v.is_finite()) {
                t = if hit_target { t_target } else { t + step };
                y = y_half2;
                rhs(t, &y, &mut f0)?;
                let factor = if err_norm <= 0.0 {
                    4.0
                } else {
                    (0.9 * err_norm.powf(-1.0 / 3.0)).clamp(0.25, 4.0)
                };
                if !hit_target {
                    step_size = step * factor;
                } else if factor > 1.0 {
                    step_size = step_size.max(step * factor.min(2.0));
                }
            } else {
                let factor = if err_norm.is_finite() && err_norm > 0.0 {
                    (0.9 * err_norm.powf(-1.0 / 3.0)).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                step_size = step * factor;
                if (t + step_size - t).abs() <= 0.0 {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::BudgetExceeded,
                        message: "TR-BDF2 step size collapsed below machine precision".into(),
                    });
                }
            }
        }
        out.extend_from_slice(&y);
    }

    Ok(out)
}

fn trbdf2_step_general<F>(
    t: f64,
    y: &[f64],
    f0: &[f64],
    h: f64,
    rhs: &mut F,
) -> Result<Option<Vec<f64>>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let dim = y.len();
    let gamma = 2.0 - std::f64::consts::SQRT_2;
    let half_gamma = 0.5 * gamma;
    let denom_w = gamma * (2.0 - gamma);
    let c_g = 1.0 / denom_w;
    let c_n = -((1.0 - gamma) * (1.0 - gamma)) / denom_w;
    let dh = half_gamma * h;

    // Stage 1 (TR): y_g - d*h * f(t + gamma*h, y_g) = y + d*h * f(t, y)
    let mut base1 = vec![0.0_f64; dim];
    for i in 0..dim {
        base1[i] = y[i] + dh * f0[i];
    }
    let Some(y_g) = newton_solve_stage(t + gamma * h, y, &base1, dh, rhs)? else {
        return Ok(None);
    };

    // Stage 2 (BDF2): y_next - d*h * f(t + h, y_next) = c_g * y_g + c_n * y
    let mut base2 = vec![0.0_f64; dim];
    for i in 0..dim {
        base2[i] = c_g * y_g[i] + c_n * y[i];
    }
    newton_solve_stage(t + h, &y_g, &base2, dh, rhs)
}

fn newton_solve_stage<F>(
    t_stage: f64,
    y_init: &[f64],
    base_rhs: &[f64],
    dh: f64,
    rhs: &mut F,
) -> Result<Option<Vec<f64>>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y_init.len();
    let mut y_cur = y_init.to_vec();
    let mut f_cur = vec![0.0_f64; n];
    let mut res = vec![0.0_f64; n];
    let mut mat = build_implicit_matrix(t_stage, &y_cur, dh, rhs)?;

    for iter in 0..12usize {
        if iter == 4 || iter == 8 {
            mat = build_implicit_matrix(t_stage, &y_cur, dh, rhs)?;
        }
        rhs(t_stage, &y_cur, &mut f_cur)?;
        for i in 0..n {
            res[i] = base_rhs[i] + dh * f_cur[i] - y_cur[i];
        }
        let Some(delta) = solve_linear_system(n, &mat, &res) else {
            return Ok(None);
        };
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let next_val = y_cur[i] + delta[i];
            if !next_val.is_finite() {
                return Ok(None);
            }
            let scale = TRBDF2_ATOL + TRBDF2_RTOL * y_cur[i].abs().max(next_val.abs());
            max_rel = max_rel.max((delta[i] / scale).abs());
            y_cur[i] = next_val;
        }
        if max_rel <= 1e-2 {
            return Ok(Some(y_cur));
        }
    }
    Ok(None)
}

fn build_implicit_matrix<F>(t: f64, y: &[f64], dh: f64, rhs: &mut F) -> Result<Vec<f64>, Outcome>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<(), Outcome>,
{
    let n = y.len();
    let mut mat = vec![0.0_f64; n * n];
    let mut y_pert = y.to_vec();
    let mut f_plus = vec![0.0_f64; n];
    let mut f_minus = vec![0.0_f64; n];

    for col in 0..n {
        let orig = y[col];
        let eps = 1e-7 * (1.0 + orig.abs());
        y_pert[col] = orig + eps;
        rhs(t, &y_pert, &mut f_plus)?;
        y_pert[col] = orig - eps;
        rhs(t, &y_pert, &mut f_minus)?;
        y_pert[col] = orig;

        let inv_2eps = 0.5 / eps;
        for row in 0..n {
            let j_rc = (f_plus[row] - f_minus[row]) * inv_2eps;
            let eye = if row == col { 1.0 } else { 0.0 };
            mat[row * n + col] = eye - dh * j_rc;
        }
    }
    Ok(mat)
}

/// Solves dense linear system `A x = b` (`n × n`, row-major) via Gaussian
/// elimination with partial pivoting (pure safe Rust, zero external deps).
fn solve_linear_system(n: usize, mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let mut work = mat.to_vec();
    let mut sol_rhs = rhs.to_vec();

    for pivot_col in 0..n {
        let mut pivot_row = pivot_col;
        let mut pivot_abs = work[pivot_col * n + pivot_col].abs();
        for row in (pivot_col + 1)..n {
            let cand = work[row * n + pivot_col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-30 {
            return None;
        }
        if pivot_row != pivot_col {
            for col in pivot_col..n {
                work.swap(pivot_col * n + col, pivot_row * n + col);
            }
            sol_rhs.swap(pivot_col, pivot_row);
        }
        let diag = work[pivot_col * n + pivot_col];
        for row in (pivot_col + 1)..n {
            let factor = work[row * n + pivot_col] / diag;
            work[row * n + pivot_col] = 0.0;
            for col in (pivot_col + 1)..n {
                work[row * n + col] -= factor * work[pivot_col * n + col];
            }
            sol_rhs[row] -= factor * sol_rhs[pivot_col];
        }
    }

    let mut result = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = sol_rhs[row];
        for col in (row + 1)..n {
            sum -= work[row * n + col] * result[col];
        }
        let diag = work[row * n + row];
        if !diag.is_finite() || diag.abs() <= 1e-30 {
            return None;
        }
        let val = sum / diag;
        if !val.is_finite() {
            return None;
        }
        result[row] = val;
    }
    Some(result)
}

#[cfg(test)]
mod algebra_solver_tests {
    use super::*;

    #[test]
    fn ref_algebra_solver_no_false_convergence_on_tiny_backtracking_step() {
        let mut residual = |y: &[f64], out: &mut [f64]| -> Result<(), Outcome> {
            out[0] = 1e-8 * ((20.0 * y[0]).exp() - 1.0);
            Ok(())
        };
        let sp = SourceSpan::SYNTHETIC;

        // With max_steps = 1, a tiny Armijo backtracking step from y0 = -0.6 must NOT declare
        // false convergence even though |F(y0)| <= f_tol and alpha * |step| <= rel_tol.
        let one_step = solve_algebra_newton_ref(&[-0.6], 1e-2, 1e-6, 1, sp, &mut residual);
        assert!(
            one_step.is_err(),
            "ref algebra_solver must not falsely converge on damped step, got {one_step:?}"
        );

        // With sufficient budget, it converges to the true root y* = 0.0.
        let root = solve_algebra_newton_ref(&[-0.6], 1e-10, 1e-12, 100, sp, &mut residual)
            .expect("converges to true root");
        assert!(
            root[0].abs() < 1e-8,
            "expected convergence to true root y*=0.0, got {}",
            root[0]
        );
    }
}
