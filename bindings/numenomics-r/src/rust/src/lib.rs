//! Layer 4 (`numenomics-r`): R package Rust backend (`extendr-api`).
//!
//! Exposes NUTS (`r_sample_golden`, `r_sample_stan`) and the latest Cascade sampler
//! (`r_sample_golden_cascade`, `r_sample_stan_cascade`) via `numenomics_engine::cascade`,
//! returning canonical column-major `[n_draws, n_chains, n_params]` draw vectors (one
//! contiguous non-transposed copy into R `REALSXP` memory, matching `posterior::draws_array`)
//! plus JSON diagnostics.
//!
//! All R callbacks execute strictly on R's main OS thread (`ExecutionAffinity::CallerThreadOnly`)
//! via the C-side `R_ToplevelExec` interrupt trampoline in `src/numenomics_interrupt_trampoline.c`.

use std::ffi::c_int;
#[cfg(feature = "r-runtime")]
use std::ffi::c_void;
use std::path::Path;

use extendr_api::prelude::*;
use numenomics_core::golden::{
    CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT,
};
use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, ExecutionAffinity, LocalOracle, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_engine::cascade::target::{SyncHvpOracleTarget, SyncOracleTarget, Target};
use numenomics_engine::cascade::{CascadeConfig, CascadeOutput, run_cascade_with_model};
use numenomics_engine::ir::ModelGraph;
use numenomics_engine::stan::{gq_seed_from_root, model_construction_seed_from_root};
use numenomics_engine::stan_lift::{StanSource, lift_stan_model};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, NonThreadedPolicy, NutsConfig, run_nuts_local_with_config,
    run_nuts_parallel,
};

/// Status codes returned by `src/numenomics_interrupt_trampoline.c`.
pub const NUMENOMICS_R_EVAL_OK: c_int = 0;
pub const NUMENOMICS_R_EVAL_ERROR: c_int = -2;
pub const NUMENOMICS_R_EVAL_INTERRUPTED: c_int = -3;

// C-side `R_ToplevelExec` + `R_tryCatchError` trampoline symbols compiled from
// `src/numenomics_interrupt_trampoline.c` during `R CMD INSTALL` (`--features r-runtime`).
#[cfg(feature = "r-runtime")]
unsafe extern "C" {
    pub fn numenomics_r_check_interrupt_safe() -> c_int;
    pub fn numenomics_r_eval_protected(
        fn_sexp: *mut c_void,
        theta: *const f64,
        dim: usize,
        out_lp: *mut f64,
        out_grad: *mut f64,
        err_buf: *mut u8,
        err_buf_len: usize,
        err_written: *mut usize,
    ) -> c_int;
    pub fn numenomics_r_finalize_pending_interrupt();
}

/// Safe Rust wrapper around `numenomics_r_check_interrupt_safe()`.
#[cfg(feature = "r-runtime")]
#[must_use]
pub fn check_r_interrupt_safe() -> bool {
    // SAFETY: Executes `R_CheckUserInterrupt()` inside `R_ToplevelExec()` on R's main thread.
    unsafe { numenomics_r_check_interrupt_safe() != 0 }
}

/// Safe Rust wrapper around `numenomics_r_eval_protected()`.
///
/// # Safety
/// Must be called on R's main OS thread with a rooted `fn_sexp` (`SEXP`) closure.
#[cfg(feature = "r-runtime")]
pub unsafe fn eval_r_callback_protected(
    fn_sexp: *mut c_void,
    theta: &[f64],
    out_lp: &mut f64,
    out_grad: Option<&mut [f64]>,
    err_buf: &mut [u8],
) -> (c_int, usize) {
    let grad_ptr = out_grad.map_or(std::ptr::null_mut(), |g| g.as_mut_ptr());
    let mut err_written = 0_usize;
    // SAFETY: Caller guarantees R main thread and valid rooted `fn_sexp`; slices are valid.
    let status = unsafe {
        numenomics_r_eval_protected(
            fn_sexp,
            theta.as_ptr(),
            theta.len(),
            out_lp,
            grad_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len(),
            &raw mut err_written,
        )
    };
    (status, err_written)
}

fn chain_result_to_r_list(res: &InferenceResult) -> extendr_api::Result<List> {
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        return Err(Error::Other("expected ChainDraws payload".to_owned()));
    };
    let diag_json = serde_json::to_string(diagnostics)
        .map_err(|e| Error::Other(format!("failed to serialize diagnostics: {e}")))?;

    Ok(list!(
        draws = data.draws_unconstrained().to_vec(),
        n_draws = data.n_draws() as i32,
        n_chains = data.n_chains() as i32,
        n_params = data.n_params() as i32,
        param_names = data.param_names().to_vec(),
        diagnostics_json = diag_json
    ))
}

#[extendr]
fn r_sample_golden(
    target: &str,
    dim: i32,
    n_chains: i32,
    n_warmup: i32,
    n_draws: i32,
    seed: f64,
) -> extendr_api::Result<List> {
    let dim_u = usize::try_from(dim).map_err(|_| Error::Other("dim must be >= 1".to_owned()))?;
    let n_chains_u =
        usize::try_from(n_chains).map_err(|_| Error::Other("n_chains must be >= 1".to_owned()))?;
    let n_warmup_u =
        usize::try_from(n_warmup).map_err(|_| Error::Other("n_warmup must be >= 0".to_owned()))?;
    let n_draws_u =
        usize::try_from(n_draws).map_err(|_| Error::Other("n_draws must be >= 1".to_owned()))?;
    let seed_u = seed as u64;

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains_u, n_warmup_u, n_draws_u, seed_u);
    let cfg = NutsConfig::default();

    let result = match target {
        "standard_normal" => {
            let t = StandardNormal::new(dim_u);
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "correlated_gaussian" => {
            let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "student_t" => {
            let t = StudentT::new(dim_u, 6.0).map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "rosenbrock" => {
            let t = Rosenbrock2D::default();
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "neals_funnel" => {
            let t = NealsFunnel::new(dim_u.max(2)).map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        other => {
            return Err(Error::Other(format!("unknown golden target '{other}'")));
        }
    };

    chain_result_to_r_list(&result)
}

#[extendr]
fn r_sample_stan(
    lib_path: &str,
    data_json: Nullable<&str>,
    n_chains: i32,
    n_warmup: i32,
    n_draws: i32,
    seed: f64,
) -> extendr_api::Result<List> {
    let n_chains_u =
        usize::try_from(n_chains).map_err(|_| Error::Other("n_chains must be >= 1".to_owned()))?;
    let n_warmup_u =
        usize::try_from(n_warmup).map_err(|_| Error::Other("n_warmup must be >= 0".to_owned()))?;
    let n_draws_u =
        usize::try_from(n_draws).map_err(|_| Error::Other("n_draws must be >= 1".to_owned()))?;
    let seed_u = seed as u64;

    let mut cfg = BridgeStanConfig::new(lib_path);
    if let NotNull(data) = data_json {
        cfg = cfg.with_data_json(data);
    }
    let oracle = BridgeStanOracle::open(cfg).map_err(|e| Error::Other(e.to_string()))?;
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains_u, n_warmup_u, n_draws_u, seed_u);
    let nuts_cfg = NutsConfig::default();

    let result = if oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers
        && n_chains_u > 1
    {
        let prepared = plan
            .prepare_parallel(&oracle, &device)
            .map_err(|e| Error::Other(e.to_string()))?;
        run_nuts_parallel(prepared, &nuts_cfg).map_err(|e| Error::Other(e.to_string()))?
    } else {
        let prepared = plan
            .prepare(&oracle, &device)
            .map_err(|e| Error::Other(e.to_string()))?;
        run_nuts_local_with_config(prepared, &nuts_cfg).map_err(|e| Error::Other(e.to_string()))?
    };

    chain_result_to_r_list(&result)
}

fn build_cascade_config(
    n_chains: i32,
    draws_per_chain: i32,
    warmup_frac: f64,
    max_evals: f64,
    max_seconds: Nullable<f64>,
    seed: f64,
    parallel_chains: bool,
) -> extendr_api::Result<CascadeConfig> {
    let n_chains_u =
        usize::try_from(n_chains).map_err(|_| Error::Other("n_chains must be >= 1".to_owned()))?;
    if n_chains_u == 0 {
        return Err(Error::Other("n_chains must be >= 1".to_owned()));
    }
    let draws_u = usize::try_from(draws_per_chain)
        .map_err(|_| Error::Other("draws_per_chain must be >= 2".to_owned()))?;
    if draws_u < 2 {
        return Err(Error::Other("draws_per_chain must be >= 2".to_owned()));
    }
    if !warmup_frac.is_finite() || warmup_frac <= 0.0 || warmup_frac >= 1.0 {
        return Err(Error::Other(
            "warmup_frac must be a finite number in (0, 1)".to_owned(),
        ));
    }
    if !max_evals.is_finite() || max_evals < 0.0 {
        return Err(Error::Other(
            "max_evals must be a finite number >= 0 (0 = uncapped default)".to_owned(),
        ));
    }
    let max_seconds_opt = match max_seconds {
        NotNull(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Other(
                    "max_seconds must be a finite positive number or NULL".to_owned(),
                ));
            }
            Some(s)
        }
        Null => None,
    };
    if !seed.is_finite() || seed < 0.0 {
        return Err(Error::Other("seed must be a finite number >= 0".to_owned()));
    }

    Ok(CascadeConfig {
        max_evals: max_evals as usize,
        max_seconds: max_seconds_opt,
        n_chains: n_chains_u,
        draws_per_chain: draws_u,
        warmup_frac,
        seed: seed as u64,
        parallel_chains,
        ..CascadeConfig::default()
    })
}

fn execute_cascade<T: Target + Sync>(
    target: &T,
    model: Option<&ModelGraph>,
    cfg: &CascadeConfig,
    n_threads: i32,
) -> extendr_api::Result<CascadeOutput> {
    if cfg.parallel_chains && n_threads > 0 {
        let threads = (n_threads as usize).clamp(1, cfg.n_chains.max(1));
        if threads > 1 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| Error::Other(format!("failed to create Rayon thread pool: {e}")))?;
            return Ok(pool.install(|| run_cascade_with_model(target, model, cfg)));
        }
    }
    Ok(run_cascade_with_model(target, model, cfg))
}

fn cascade_log_weights_col_major(
    log_weights: Option<&[f64]>,
    n_chains: usize,
    n_draws: usize,
) -> Option<Vec<f64>> {
    let lw = log_weights?;
    if lw.len() != n_chains * n_draws {
        return None;
    }
    let mut out = vec![0.0_f64; n_draws * n_chains];
    for c in 0..n_chains {
        for i in 0..n_draws {
            out[i + n_draws * c] = lw[c * n_draws + i];
        }
    }
    Some(out)
}

fn cascade_result_to_r_list(
    draws_col_major: Vec<f64>,
    n_draws: usize,
    n_chains: usize,
    param_names: Vec<String>,
    model_name: &str,
    out: &CascadeOutput,
) -> extendr_api::Result<List> {
    let n_params = param_names.len();
    let diag_json = serde_json::to_string(&out.diagnostics)
        .map_err(|e| Error::Other(format!("failed to serialize cascade diagnostics: {e}")))?;
    let abstain_reason_robj = match &out.abstain_reason {
        Some(reason) => reason.as_str().into_robj(),
        None => ().into_robj(),
    };
    let log_weights_robj =
        match cascade_log_weights_col_major(out.log_weights.as_deref(), n_chains, n_draws) {
            Some(w) => w.into_robj(),
            None => ().into_robj(),
        };

    Ok(list!(
        draws = draws_col_major,
        n_draws = n_draws as i32,
        n_chains = n_chains as i32,
        n_params = n_params as i32,
        param_names = param_names,
        model_name = model_name,
        abstained = out.abstained,
        abstain_reason = abstain_reason_robj,
        diagnostics_json = diag_json,
        log_weights = log_weights_robj
    ))
}

fn run_cascade_on_target<T: Target + Sync>(
    target: &T,
    base_param_names: &[String],
    model_name: &str,
    cfg: &CascadeConfig,
    n_threads: i32,
    include_lp: bool,
) -> extendr_api::Result<List> {
    let out = execute_cascade(target, None, cfg, n_threads)?;
    let mut param_names = base_param_names.to_vec();
    if include_lp {
        param_names.push("lp__".to_owned());
    }
    if out.abstained || out.n_chains() == 0 || out.draws_per_chain() == 0 {
        return cascade_result_to_r_list(Vec::new(), 0, 0, param_names, model_name, &out);
    }

    let n_chains = out.n_chains();
    let n_draws = out.draws_per_chain();
    let n_base = base_param_names.len();
    let n_params = param_names.len();
    let mut draws_col_major = vec![0.0_f64; n_draws * n_chains * n_params];

    for (c, chain) in out.chains.iter().enumerate() {
        for (i, draw) in chain.iter().enumerate() {
            for (p, &val) in draw.iter().take(n_base).enumerate() {
                draws_col_major[i + n_draws * (c + n_chains * p)] = val;
            }
            if include_lp {
                let lp = target.log_density(draw);
                draws_col_major[i + n_draws * (c + n_chains * n_base)] = lp;
            }
        }
    }

    cascade_result_to_r_list(
        draws_col_major,
        n_draws,
        n_chains,
        param_names,
        model_name,
        &out,
    )
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_sample_golden_cascade(
    target: &str,
    dim: i32,
    n_chains: i32,
    draws_per_chain: i32,
    warmup_frac: f64,
    max_evals: f64,
    max_seconds: Nullable<f64>,
    seed: f64,
    parallel_chains: bool,
    n_threads: i32,
    include_lp: bool,
) -> extendr_api::Result<List> {
    let dim_u = usize::try_from(dim).map_err(|_| Error::Other("dim must be >= 1".to_owned()))?;
    if dim_u == 0 {
        return Err(Error::Other("dim must be >= 1".to_owned()));
    }
    let cfg = build_cascade_config(
        n_chains,
        draws_per_chain,
        warmup_frac,
        max_evals,
        max_seconds,
        seed,
        parallel_chains,
    )?;

    match target {
        "standard_normal" => {
            let o = StandardNormal::new(dim_u);
            let names = o.descriptor().param_names;
            let t = SyncOracleTarget::new(o);
            run_cascade_on_target(&t, &names, "standard_normal", &cfg, n_threads, include_lp)
        }
        "correlated_gaussian" => {
            let o = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| Error::Other(e.to_string()))?;
            let names = o.descriptor().param_names;
            let t = SyncOracleTarget::new(o);
            run_cascade_on_target(
                &t,
                &names,
                "correlated_gaussian",
                &cfg,
                n_threads,
                include_lp,
            )
        }
        "student_t" => {
            let o = StudentT::new(dim_u, 6.0).map_err(|e| Error::Other(e.to_string()))?;
            let names = o.descriptor().param_names;
            let t = SyncOracleTarget::new(o);
            run_cascade_on_target(&t, &names, "student_t", &cfg, n_threads, include_lp)
        }
        "rosenbrock" => {
            let o = Rosenbrock2D::default();
            let names = o.descriptor().param_names;
            let t = SyncOracleTarget::new(o);
            run_cascade_on_target(&t, &names, "rosenbrock", &cfg, n_threads, include_lp)
        }
        "neals_funnel" => {
            let o = NealsFunnel::new(dim_u.max(2)).map_err(|e| Error::Other(e.to_string()))?;
            let names = o.descriptor().param_names;
            let t = SyncOracleTarget::new(o);
            run_cascade_on_target(&t, &names, "neals_funnel", &cfg, n_threads, include_lp)
        }
        other => Err(Error::Other(format!("unknown golden target '{other}'"))),
    }
}

fn nullable(value: Nullable<&str>) -> Option<&str> {
    match value {
        NotNull(v) => Some(v),
        Null => None,
    }
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_sample_stan_cascade(
    lib_path: &str,
    data_json: Nullable<&str>,
    n_chains: i32,
    draws_per_chain: i32,
    warmup_frac: f64,
    max_evals: f64,
    max_seconds: Nullable<f64>,
    seed: f64,
    parallel_chains: bool,
    n_threads: i32,
    include_tp: bool,
    include_gq: bool,
    include_lp: bool,
    non_threaded_policy: &str,
    stan_file: Nullable<&str>,
    mir_cache_dir: &str,
) -> extendr_api::Result<List> {
    let mut cascade_cfg = build_cascade_config(
        n_chains,
        draws_per_chain,
        warmup_frac,
        max_evals,
        max_seconds,
        seed,
        parallel_chains,
    )?;

    let policy = match non_threaded_policy {
        "lock" => NonThreadedPolicy::ProcessGlobalLock,
        "worker" => NonThreadedPolicy::default(),
        other => {
            return Err(Error::Other(format!(
                "unknown non_threaded_policy '{other}' (expected 'lock' or 'worker')"
            )));
        }
    };

    let mut bs_cfg = BridgeStanConfig::new(lib_path)
        .with_model_construction_seed(model_construction_seed_from_root(cascade_cfg.seed))
        .with_gq_seed(gq_seed_from_root(cascade_cfg.seed, 0))
        .with_non_threaded_policy(policy);
    let data_json = nullable(data_json);
    if let Some(data) = data_json {
        bs_cfg = bs_cfg.with_data_json(data);
    }

    let oracle = BridgeStanOracle::open(bs_cfg).map_err(|e| Error::Other(e.to_string()))?;
    // Nobody vouches that `stan_file` is the source of `lib_path`, so an unchecked lift is not used.
    cascade_cfg.require_certified_lift = true;
    let stan_file = nullable(stan_file).filter(|s| !s.trim().is_empty());
    let cache_dir = (!mir_cache_dir.trim().is_empty()).then(|| Path::new(mir_cache_dir));
    let lifted = stan_file.map(|file| {
        lift_stan_model(
            StanSource::Stan {
                file: Path::new(file),
                stanc: None,
                cache_dir,
            },
            data_json,
        )
    });
    let desc = oracle.descriptor();
    let thread_safe = desc.affinity == ExecutionAffinity::ConcurrentWorkers;
    let compiled_lockfree = lifted
        .as_ref()
        .is_some_and(|l| l.as_ref().is_ok_and(|lift| lift.compiles));
    cascade_cfg.parallel_chains = parallel_chains && (thread_safe || compiled_lockfree);

    let mut param_names = oracle.param_names_for(include_tp, include_gq).to_vec();
    let n_constrained = param_names.len();
    if include_lp {
        param_names.push("lp__".to_owned());
    }
    let model_name = desc.name;

    let target = SyncHvpOracleTarget::new(oracle);
    let model = lifted
        .as_ref()
        .and_then(|l| l.as_ref().ok())
        .map(|l| &l.model);
    let mut out = execute_cascade(&target, model, &cascade_cfg, n_threads)?;
    if let Some(Err(reason)) = &lifted {
        out.diagnostics
            .notes
            .push(format!("Stan program not lifted, black-box run: {reason}"));
    }

    if out.abstained || out.n_chains() == 0 || out.draws_per_chain() == 0 {
        return cascade_result_to_r_list(Vec::new(), 0, 0, param_names, &model_name, &out);
    }

    let n_chains_out = out.n_chains();
    let n_draws_out = out.draws_per_chain();
    let n_params = param_names.len();
    let mut draws_col_major = vec![0.0_f64; n_draws_out * n_chains_out * n_params];
    let mut constrained_buf = vec![0.0_f64; n_constrained];

    for (c, chain) in out.chains.iter().enumerate() {
        let mut ev = target
            .oracle()
            .spawn_worker_evaluator()
            .map_err(|e| Error::Other(format!("failed to spawn BridgeStan evaluator: {e}")))?;

        for (i, theta_unc) in chain.iter().enumerate() {
            // Key GQ RNG deterministically by (seed, chain, draw) so generated quantities are
            // bit-identical regardless of `cores` / thread scheduling / evaluator pool count.
            let mut gq_substream = if include_gq {
                Some(Substream::new(
                    cascade_cfg.seed,
                    PhaseDomain::StanGeneratedQuantities,
                    c as u32,
                    i as u64,
                ))
            } else {
                None
            };
            ev.constrain(
                theta_unc,
                include_tp,
                include_gq,
                gq_substream.as_mut(),
                &mut constrained_buf,
            )
            .map_err(|e| Error::Other(format!("BridgeStan constrain failed: {e}")))?;
            for (p, &val) in constrained_buf.iter().enumerate() {
                draws_col_major[i + n_draws_out * (c + n_chains_out * p)] = val;
            }
            if include_lp {
                let lp = match ev
                    .log_density(theta_unc)
                    .map_err(|e| Error::Other(format!("BridgeStan log_density failed: {e}")))?
                {
                    EvalOutcome::Finite(v) if v.is_finite() => v,
                    _ => f64::NEG_INFINITY,
                };
                draws_col_major[i + n_draws_out * (c + n_chains_out * n_constrained)] = lp;
            }
        }
    }

    cascade_result_to_r_list(
        draws_col_major,
        n_draws_out,
        n_chains_out,
        param_names,
        &model_name,
        &out,
    )
}

mod ppl;
mod sbi;

extendr_module! {
    mod numenomics;
    fn r_sample_golden;
    fn r_sample_stan;
    fn r_sample_golden_cascade;
    fn r_sample_stan_cascade;
    use ppl;
    use sbi;
}
