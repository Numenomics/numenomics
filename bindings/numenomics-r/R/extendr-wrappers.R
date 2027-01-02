# `.Call` wrappers for the `#[extendr]` functions in `src/rust/src/`.
#
# There is one wrapper for each export, with the same name and arguments. To add or change one,
# rebuild the package and print the new text with
#   cat(.Call(numenomics:::wrap__make_numenomics_wrappers, TRUE, "numenomics"))
# `tests/testthat/test-ppl.R` compares this file with what the compiled library registers.

r_sample_golden <- function(target, dim, n_chains, n_warmup, n_draws, seed) {
  .Call(wrap__r_sample_golden, target, dim, n_chains, n_warmup, n_draws, seed)
}

r_sample_stan <- function(lib_path, data_json, n_chains, n_warmup, n_draws, seed) {
  .Call(wrap__r_sample_stan, lib_path, data_json, n_chains, n_warmup, n_draws, seed)
}

r_sample_golden_cascade <- function(
  target, dim, n_chains, draws_per_chain, warmup_frac, max_evals, max_seconds, seed,
  parallel_chains, n_threads, include_lp
) {
  .Call(
    wrap__r_sample_golden_cascade, target, dim, n_chains, draws_per_chain, warmup_frac, max_evals,
    max_seconds, seed, parallel_chains, n_threads, include_lp
  )
}

r_sample_stan_cascade <- function(
  lib_path, data_json, n_chains, draws_per_chain, warmup_frac, max_evals, max_seconds, seed,
  parallel_chains, n_threads, include_tp, include_gq, include_lp, non_threaded_policy, stan_file,
  mir_cache_dir
) {
  .Call(
    wrap__r_sample_stan_cascade, lib_path, data_json, n_chains, draws_per_chain, warmup_frac,
    max_evals, max_seconds, seed, parallel_chains, n_threads, include_tp, include_gq, include_lp,
    non_threaded_policy, stan_file, mir_cache_dir
  )
}

numenomics_ppl_check <- function(source, model) {
  .Call(wrap__numenomics_ppl_check, source, model)
}

numenomics_ppl_format <- function(source) {
  .Call(wrap__numenomics_ppl_format, source)
}

numenomics_ppl_explain <- function(source, data_json, model, optimize) {
  .Call(wrap__numenomics_ppl_explain, source, data_json, model, optimize)
}

numenomics_ppl_sample <- function(source, data_json, model, chains, warmup, draws, seed) {
  .Call(wrap__numenomics_ppl_sample, source, data_json, model, chains, warmup, draws, seed)
}

numenomics_ppl_sample_with_mode <- function(source, data_json, model, mode, chains, warmup, draws, seed) {
  .Call(
    wrap__numenomics_ppl_sample_with_mode, source, data_json, model, mode, chains, warmup, draws,
    seed
  )
}

numenomics_ppl_optimize <- function(source, data_json, model, jacobian, max_iters, grad_tol, seed) {
  .Call(
    wrap__numenomics_ppl_optimize, source, data_json, model, jacobian, max_iters, grad_tol, seed
  )
}

numenomics_ppl_laplace <- function(
  source, data_json, model, draws, max_iters, grad_tol, seed
) {
  .Call(
    wrap__numenomics_ppl_laplace, source, data_json, model, draws, max_iters, grad_tol, seed
  )
}

numenomics_ppl_pathfinder <- function(
  source, data_json, model, paths, draws, draws_per_path, max_evals_per_path, seed
) {
  .Call(
    wrap__numenomics_ppl_pathfinder, source, data_json, model, paths, draws, draws_per_path,
    max_evals_per_path, seed
  )
}

numenomics_ppl_sbc <- function(
  source, data_json, model, sims, chains, warmup, draws, seed, primed_bounds_json, mode
) {
  .Call(
    wrap__numenomics_ppl_sbc, source, data_json, model, sims, chains, warmup, draws, seed,
    primed_bounds_json, mode
  )
}

numenomics_ppl_audit <- function(source, data_json, model) {
  .Call(wrap__numenomics_ppl_audit, source, data_json, model)
}

numenomics_ppl_import_stan <- function(stan_source, module_name, model_name) {
  .Call(wrap__numenomics_ppl_import_stan, stan_source, module_name, model_name)
}

numenomics_ppl_predict <- function(fit_json, newdata_json, seed, kind) {
  .Call(wrap__numenomics_ppl_predict, fit_json, newdata_json, seed, kind)
}

numenomics_ppl_loo <- function(fit_json, data_json) {
  .Call(wrap__numenomics_ppl_loo, fit_json, data_json)
}

numenomics_ppl_loo_compare <- function(named_loos_json) {
  .Call(wrap__numenomics_ppl_loo_compare, named_loos_json)
}

numenomics_ppl_priorsense <- function(fit_json, data_json, alpha) {
  .Call(wrap__numenomics_ppl_priorsense, fit_json, data_json, alpha)
}

numenomics_ppl_bind_tabular <- function(tabular_json, source, model, column_map_json) {
  .Call(wrap__numenomics_ppl_bind_tabular, tabular_json, source, model, column_map_json)
}

numenomics_ppl_bind_tabular_predict <- function(fit_json, tabular_json, column_map_json, known_encodings_json) {
  .Call(wrap__numenomics_ppl_bind_tabular_predict, fit_json, tabular_json, column_map_json, known_encodings_json)
}

numenomics_sbi_verify <- function(artifact_json) {
  .Call(wrap__numenomics_sbi_verify, artifact_json)
}

numenomics_sbi_fit <- function(request_json) {
  .Call(wrap__numenomics_sbi_fit, request_json)
}

numenomics_sbi_sample <- function(artifact_json, obs_json, draws, seed) {
  .Call(wrap__numenomics_sbi_sample, artifact_json, obs_json, draws, seed)
}

numenomics_sbi_log_prob <- function(artifact_json, obs_json, theta_json) {
  .Call(wrap__numenomics_sbi_log_prob, artifact_json, obs_json, theta_json)
}

numenomics_sbi_prior_shift <- function(artifact_json, obs_json, candidates_json, log_ratios_json, draws, seed) {
  .Call(wrap__numenomics_sbi_prior_shift, artifact_json, obs_json, candidates_json, log_ratios_json, draws, seed)
}

numenomics_sbi_diagnose <- function(artifact_json, obs_json) {
  .Call(wrap__numenomics_sbi_diagnose, artifact_json, obs_json)
}

numenomics_sbi_compare <- function(request_json) {
  .Call(wrap__numenomics_sbi_compare, request_json)
}

numenomics_sbi_verify_policy <- function(policy_json) {
  .Call(wrap__numenomics_sbi_verify_policy, policy_json)
}

numenomics_sbi_escalate <- function(request_json) {
  .Call(wrap__numenomics_sbi_escalate, request_json)
}
