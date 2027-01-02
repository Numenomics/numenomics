//! Native `extendr` bindings for Numenomics PPL v2:
//! `.num` check/format/explain/sample/audit, direct Stan/`brms` import,
//! and self-contained `.numfit` out-of-sample `predict`.
//!
//! Thin `extendr` transport adapter over `numenomics_lower::workflow` and
//! `numenomics_lower::tabular`.

use extendr_api::prelude::*;
use numenomics_lower::workflow::{
    audit_json, check_json, explain_json, format_source_str, import_stan_binding_json,
    laplace_json, loo_compare_json, loo_json, optimize_json, parse_sample_mode_and_options,
    pathfinder_json, predict_json, priorsense_json, sample_json, sbc_json,
};
use numenomics_lower::{
    PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, SampleConfig, SampleOptions,
};

fn nullable_str(value: Nullable<&str>) -> Option<&str> {
    match value {
        NotNull(v) => Some(v),
        Null => None,
    }
}

fn validate_seed(seed: f64) -> extendr_api::Result<u64> {
    if !seed.is_finite() || seed < 0.0 {
        return Err(Error::Other("seed must be a finite number >= 0".to_owned()));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(seed as u64)
}

fn validate_usize_arg(value: f64, name: &str, min: usize) -> extendr_api::Result<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(Error::Other(format!(
            "{name} must be a finite integer >= {min}"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = value as usize;
    if n < min {
        return Err(Error::Other(format!("{name} must be >= {min}")));
    }
    Ok(n)
}

/// Parse, lower, and Pass-0 check a `.num` source string, returning JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if JSON serialization fails.
#[extendr]
pub fn numenomics_ppl_check(source: &str, model: Nullable<&str>) -> extendr_api::Result<String> {
    check_json(source, nullable_str(model)).map_err(|e| Error::Other(e.into_message()))
}

/// Canonically format a `.num` source string.
///
/// # Errors
/// Returns an `extendr_api::Error` if parsing or formatting fails.
#[extendr]
pub fn numenomics_ppl_format(source: &str) -> extendr_api::Result<String> {
    format_source_str(source).map_err(|e| Error::Other(e.into_message()))
}

/// Compile a `.num` model and return its RFC `explain()` report as JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if compilation, data parsing, or optimization fails.
#[extendr]
pub fn numenomics_ppl_explain(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    optimize: i32,
) -> extendr_api::Result<String> {
    let opt = u8::try_from(optimize)
        .ok()
        .filter(|&v| v <= 7)
        .ok_or_else(|| Error::Other("optimize must be an integer in 0..=7".to_owned()))?;
    explain_json(source, data_json, nullable_str(model), opt)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Compile, certify, sample via default Cascade engine, and return a serialized `numfit/v1` JSON artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, certificate, or sampling failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sample(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    chains: i32,
    warmup: i32,
    draws: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    numenomics_ppl_sample_with_mode(
        source, data_json, model, "cascade", chains, warmup, draws, seed,
    )
}

/// Compile, certify, and run inference under an explicit `mode` (`"cascade"`, `"nuts"`,
/// `"pathfinder"`, `"laplace"`, or `"optimize"`), returning a serialized `numfit/v1` JSON artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, certificate, or inference failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sample_with_mode(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    mode: &str,
    chains: i32,
    warmup: i32,
    draws: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    let n_chains =
        usize::try_from(chains).map_err(|_| Error::Other("chains must be >= 1".to_owned()))?;
    let n_warmup =
        usize::try_from(warmup).map_err(|_| Error::Other("warmup must be >= 0".to_owned()))?;
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 0".to_owned()))?;
    let (inf_mode, target_ess, target_ess_config) =
        parse_sample_mode_and_options(mode, n_draws).map_err(Error::Other)?;
    let seed_u = validate_seed(seed)?;
    let sample_opts = SampleOptions {
        n_chains,
        n_warmup,
        n_draws,
        seed: seed_u,
        mode: inf_mode,
        target_ess,
        target_ess_config,
    };
    sample_json(source, data_json, nullable_str(model), &sample_opts)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Compute an L-BFGS MAP (`jacobian = TRUE`) or constrained penalized-MLE (`jacobian = FALSE`)
/// point estimate, returning serialized `OptimizeResult` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or optimization failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_optimize(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    jacobian: bool,
    max_iters: i32,
    grad_tol: f64,
    seed: f64,
) -> extendr_api::Result<String> {
    let max_it = usize::try_from(max_iters)
        .map_err(|_| Error::Other("max_iters must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let defaults = PplOptimizeOptions::default();
    let opts = PplOptimizeOptions {
        jacobian,
        max_iters: if max_it == 0 {
            defaults.max_iters
        } else {
            max_it
        },
        grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
            grad_tol
        } else {
            defaults.grad_tol
        },
        seed: seed_u,
    };
    optimize_json(source, data_json, nullable_str(model), &opts)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Compute a Laplace Gaussian approximation at the MAP mode, returning serialized `numfit/v1` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or Laplace failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_laplace(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    draws: i32,
    max_iters: i32,
    grad_tol: f64,
    seed: f64,
) -> extendr_api::Result<String> {
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 1".to_owned()))?;
    let max_it = usize::try_from(max_iters)
        .map_err(|_| Error::Other("max_iters must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let defaults = PplLaplaceOptions::default();
    let opts = PplLaplaceOptions {
        n_draws,
        seed: seed_u,
        max_iters: if max_it == 0 {
            defaults.max_iters
        } else {
            max_it
        },
        grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
            grad_tol
        } else {
            defaults.grad_tol
        },
    };
    laplace_json(source, data_json, nullable_str(model), &opts)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Run multi-path Pathfinder with PSIS resampling, returning serialized `numfit/v1` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or Pathfinder failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_pathfinder(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    paths: i32,
    draws: i32,
    draws_per_path: i32,
    max_evals_per_path: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    let n_paths =
        usize::try_from(paths).map_err(|_| Error::Other("paths must be >= 0".to_owned()))?;
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 1".to_owned()))?;
    let dpp = usize::try_from(draws_per_path)
        .map_err(|_| Error::Other("draws_per_path must be >= 0".to_owned()))?;
    let mep = usize::try_from(max_evals_per_path)
        .map_err(|_| Error::Other("max_evals_per_path must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let defaults = PplPathfinderOptions::default();
    let opts = PplPathfinderOptions {
        n_paths: if n_paths == 0 {
            defaults.n_paths
        } else {
            n_paths
        },
        n_draws,
        draws_per_path: dpp,
        max_evals_per_path: mep,
        seed: seed_u,
    };
    pathfinder_json(source, data_json, nullable_str(model), &opts)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC).
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, data binding,
/// primed rejection exhaustion, or SBC execution failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sbc(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    sims: f64,
    chains: f64,
    warmup: f64,
    draws: f64,
    seed: f64,
    primed_bounds_json: Nullable<&str>,
    mode: &str,
) -> extendr_api::Result<String> {
    let n_sims = validate_usize_arg(sims, "sims", 1)?;
    let n_chains = validate_usize_arg(chains, "chains", 1)?;
    let n_warmup = validate_usize_arg(warmup, "warmup", 0)?;
    let n_draws = validate_usize_arg(draws, "draws", 1)?;
    let seed_u = validate_seed(seed)?;
    let sample = SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed: seed_u,
    };
    sbc_json(
        source,
        data_json,
        nullable_str(model),
        n_sims,
        sample,
        nullable_str(primed_bounds_json),
        mode,
        true,
    )
    .map_err(|e| Error::Other(e.into_message()))
}

/// Replay rewrite certificates and run the differential Bayes-factorization audit.
///
/// # Errors
/// Returns an `extendr_api::Error` on compilation, data binding, or certificate verification failures.
#[extendr]
pub fn numenomics_ppl_audit(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
) -> extendr_api::Result<String> {
    audit_json(source, data_json, nullable_str(model)).map_err(|e| Error::Other(e.into_message()))
}

/// Translate supported Stan / `brms` `.stan` code into canonical `.num` and IR metadata JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if the Stan program cannot be parsed or translated.
#[extendr]
pub fn numenomics_ppl_import_stan(
    stan_source: &str,
    module_name: Nullable<&str>,
    model_name: Nullable<&str>,
) -> extendr_api::Result<String> {
    import_stan_binding_json(
        stan_source,
        nullable_str(module_name),
        nullable_str(model_name),
    )
    .map_err(|e| Error::Other(e.into_message()))
}

/// Run out-of-sample posterior prediction (`linpred`, `epred`, or `predict`) from a `numfit/v1` artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` if fit/newdata JSON is invalid, `kind` is unknown, or prediction fails.
#[extendr]
pub fn numenomics_ppl_predict(
    fit_json: &str,
    newdata_json: &str,
    seed: f64,
    kind: &str,
) -> extendr_api::Result<String> {
    let seed_u = validate_seed(seed)?;
    predict_json(fit_json, newdata_json, None, seed_u, kind)
        .map_err(|e| Error::Other(e.into_message()))
}

/// Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and data JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if fit/data JSON is invalid, compilation fails, or LOO fails.
#[extendr]
pub fn numenomics_ppl_loo(fit_json: &str, data_json: &str) -> extendr_api::Result<String> {
    loo_json(fit_json, data_json).map_err(|e| Error::Other(e.into_message()))
}

/// Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights.
///
/// # Errors
/// Returns an `extendr_api::Error` if `named_loos_json` is invalid or models are incompatible.
#[extendr]
pub fn numenomics_ppl_loo_compare(named_loos_json: &str) -> extendr_api::Result<String> {
    loo_compare_json(named_loos_json).map_err(|e| Error::Other(e.into_message()))
}

/// Compute Kallioinen et al. (2024) `priorsense` power-scaling sensitivity diagnostics.
///
/// # Errors
/// Returns an `extendr_api::Error` if `alpha <= 1.0`, JSON is invalid, or evaluation fails.
#[extendr]
pub fn numenomics_ppl_priorsense(
    fit_json: &str,
    data_json: &str,
    alpha: f64,
) -> extendr_api::Result<String> {
    priorsense_json(fit_json, data_json, alpha).map_err(|e| Error::Other(e.into_message()))
}

/// Bind a typed columnar tabular JSON payload against a `.num` model's declared data signature.
///
/// # Errors
/// Returns an `extendr_api::Error` on model compile, missing/NA/NaN, type, support,
/// or contrast-coding validation failures.
#[extendr]
pub fn numenomics_ppl_bind_tabular(
    tabular_json: &str,
    source: &str,
    model: Nullable<&str>,
    column_map_json: Nullable<&str>,
) -> extendr_api::Result<String> {
    numenomics_lower::bind_tabular_payload_json(
        tabular_json,
        source,
        nullable_str(model),
        nullable_str(column_map_json),
    )
    .map_err(Error::Other)
}

/// Bind a typed columnar tabular JSON payload as out-of-sample `newdata` for `predict`.
///
/// # Errors
/// Returns an `extendr_api::Error` on fit/model compile, missing/NA/NaN, type, or
/// contrast-coding validation failures.
#[extendr]
pub fn numenomics_ppl_bind_tabular_predict(
    fit_json: &str,
    tabular_json: &str,
    column_map_json: Nullable<&str>,
    known_encodings_json: Nullable<&str>,
) -> extendr_api::Result<String> {
    numenomics_lower::bind_tabular_predict_payload_json(
        fit_json,
        tabular_json,
        nullable_str(column_map_json),
        nullable_str(known_encodings_json),
    )
    .map_err(Error::Other)
}

extendr_module! {
    mod ppl;
    fn numenomics_ppl_check;
    fn numenomics_ppl_format;
    fn numenomics_ppl_explain;
    fn numenomics_ppl_sample;
    fn numenomics_ppl_sample_with_mode;
    fn numenomics_ppl_optimize;
    fn numenomics_ppl_laplace;
    fn numenomics_ppl_pathfinder;
    fn numenomics_ppl_sbc;
    fn numenomics_ppl_audit;
    fn numenomics_ppl_import_stan;
    fn numenomics_ppl_predict;
    fn numenomics_ppl_loo;
    fn numenomics_ppl_loo_compare;
    fn numenomics_ppl_priorsense;
    fn numenomics_ppl_bind_tabular;
    fn numenomics_ppl_bind_tabular_predict;
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_lower::workflow::parse_bound_data;
    use numenomics_lower::{audit_plan, sample_reduced_posterior};
    use numenomics_passes::{CompileOptions, ReducedPosterior, compile_plan_for_data};
    use numenomics_syntax::{ModuleRegistry, compile_source};
    use serde_json::Value;

    #[test]
    fn r_bound_data_parses_2d_json_matrix_and_audits_and_samples() {
        let src = r"model linreg_mat[Obs, K](X: real[Obs, K], y: real[Obs]) {
    beta: real[K] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    mu = X @ beta
    plate i in Obs {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile model");
        // Matches `jsonlite::toJSON(..., matrix = "rowmajor")` for an R 3x2 `matrix()`.
        let data_json =
            r#"{"dims":{"Obs":3,"K":2},"X":[[1.0,2.0],[3.0,4.0],[5.0,6.0]],"y":[1.5,3.5,5.5]}"#;
        let bound = parse_bound_data(data_json, &model).expect("2D JSON matrix must parse");
        assert_eq!(
            bound.reals.get("X").map(Vec::as_slice),
            Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..])
        );
        assert_eq!(bound.dim_sizes.get("Obs"), Some(&3));
        assert_eq!(bound.dim_sizes.get("K"), Some(&2));

        let plan =
            compile_plan_for_data(&model, CompileOptions::default(), None).expect("compile plan");
        let audit = audit_plan(&plan, &bound).expect("audit with 2D matrix");
        assert!(audit.passed, "audit must pass: {audit:?}");

        let post = ReducedPosterior::bind(plan, &bound).expect("bind posterior");
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 20,
            n_draws: 20,
            seed: 42,
        };
        let (out, _meta) = sample_reduced_posterior(
            &post,
            Some(&bound),
            &cfg,
            &model.name,
            InferenceMode::Cascade,
        )
        .expect("sample with 2D matrix");
        assert_eq!(out.total_draws, 40);

        // Ragged 2D array must still fail closed.
        let ragged = r#"{"dims":{"Obs":2,"K":2},"X":[[1.0,2.0],[3.0]],"y":[1.0,2.0]}"#;
        let err = parse_bound_data(ragged, &model).expect_err("ragged 2D matrix must fail");
        assert!(err.contains("ragged") || err.contains("shape"), "{err}");

        // Transposed / wrong-shape 2D matrix must fail closed.
        let wrong_shape =
            r#"{"dims":{"Obs":3,"K":2},"X":[[1.0,2.0,3.0],[4.0,5.0,6.0]],"y":[1.0,2.0,3.0]}"#;
        let err =
            parse_bound_data(wrong_shape, &model).expect_err("wrong-shape 2D matrix must fail");
        assert!(err.contains("shape"), "{err}");
    }

    #[test]
    fn r_explain_reports_unconstrained_structured_reduced_dim_certs_and_v010_digests() {
        let structured_src = r"
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
";
        let structured_data = r#"{"dims":{"K5":5,"K4":4,"K3":3}}"#;
        let raw = explain_json(structured_src, structured_data, None, 6).expect("explain");
        let doc: Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(doc["orig_dim"], 35);
        assert_eq!(doc["reduced_dim"], 20);
        assert_eq!(doc["certificates_verified"], 0);

        let conj_src = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";
        let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
        let conj_raw = explain_json(conj_src, conj_data, None, 6).expect("conj explain");
        let conj_doc: Value = serde_json::from_str(&conj_raw).expect("conj json");
        assert_eq!(conj_doc["orig_dim"], 6);
        assert_eq!(conj_doc["reduced_dim"], 2);
        assert_eq!(conj_doc["certificates_verified"], 1);
        let decisions = conj_doc["decisions"].as_array().expect("decisions");
        let conj_dec = decisions
            .iter()
            .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
            .expect("expected fired pass4.conjugate_beta_binomial decision");
        let digest = conj_dec["certificate_digest"]
            .as_str()
            .expect("expected non-null certificate_digest");
        assert_eq!(digest.len(), 64, "expected 64-hex digest, got {digest}");
    }
}
