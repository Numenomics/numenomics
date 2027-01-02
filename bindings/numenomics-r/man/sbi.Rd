% Generated documentation for R/sbi.R
\name{sbi_fit}
\alias{sbi_fit}
\alias{sbi_verify}
\alias{sbi_sample}
\alias{sbi_log_prob}
\alias{sbi_prior_shift}
\alias{sbi_diagnose}
\alias{sbi_compare}
\alias{sbi_verify_policy}
\alias{sbi_escalate}
\title{Pure-Rust Simulation-Based Inference (\code{.numsbi/v1}) Interface}
\usage{
sbi_verify(artifact)

sbi_fit(
  theta,
  y,
  supports = NULL,
  seed = 42,
  epochs = NULL,
  hidden = NULL,
  batch_size = NULL,
  model_id = NULL,
  artifact_id = NULL,
  simulator_version = NULL
)

sbi_sample(artifact, obs, draws = 1000L, seed = 1)

sbi_log_prob(artifact, obs, theta)

sbi_prior_shift(artifact, obs, candidates, log_ratios, draws = 1000L, seed = 1)

sbi_diagnose(artifact, obs = NULL)

sbi_compare(models, obs, alpha_ood = 0.05, seed = 42, epochs = NULL, hidden = NULL)

sbi_verify_policy(policy, raise_on_reject = FALSE)

sbi_escalate(
  ood_rejected,
  has_explicit_likelihood,
  psis_k_hat = NULL,
  transport_frozen_before_sampling = TRUE,
  target_is_heavy_tailed = FALSE,
  base_is_heavy_tailed = FALSE,
  bridge_cross_fitted = TRUE,
  tsnpe_defensive_beta = 0.10,
  require_exact_asymptotics = FALSE
)
}
\arguments{
\item{artifact}{A \code{numsbi_fit} object, \code{.numsbi/v1} JSON string, or file path.}

\item{theta}{Numeric matrix \code{[n, d_theta]} (or query vector \code{[d_theta]} for \code{sbi_log_prob}).}

\item{y}{Numeric matrix \code{[n_train, d_y]} of simulated dense observations.}

\item{supports}{Optional list of parameter support specifications.}

\item{seed}{Deterministic Philox seed.}

\item{epochs}{Optional integer maximum training epochs.}

\item{hidden}{Optional integer hidden width.}

\item{batch_size}{Optional integer mini-batch size.}

\item{model_id}{Optional model identifier string.}

\item{artifact_id}{Optional artifact identifier string.}

\item{simulator_version}{Optional simulator version string.}

\item{obs}{Numeric vector \code{[d_y]} of dense observations (optional for \code{sbi_diagnose}).}

\item{draws}{Integer number of posterior draws to return.}

\item{candidates}{Numeric matrix \code{[n_candidates, d_theta]} of candidate draws.}

\item{log_ratios}{Numeric vector \code{[n_candidates]} of log prior importance ratios.}

\item{models}{Named list of numeric matrices \code{[n_k, d_y]} or list of \code{list(name = ..., y = ...)} entries.}

\item{alpha_ood}{Conformal all-OOD significance level in \code{[0, 1)}.}

\item{policy}{Named list, \code{sbi-policy/v1} JSON string, or file path.}

\item{raise_on_reject}{Logical; if \code{TRUE}, raise an error on policy rejection.}

\item{ood_rejected}{Logical; whether OOD screening rejected the observation.}

\item{has_explicit_likelihood}{Logical; whether an explicit likelihood is available.}

\item{psis_k_hat}{Optional finite scalar numeric PSIS k-hat diagnostic.}

\item{transport_frozen_before_sampling}{Logical; whether transport is frozen before MCMC.}

\item{target_is_heavy_tailed}{Logical; whether target posterior is heavy-tailed.}

\item{base_is_heavy_tailed}{Logical; whether base distribution is heavy-tailed.}

\item{bridge_cross_fitted}{Logical; whether bridge proposal is cross-fitted.}

\item{tsnpe_defensive_beta}{Numeric defensive prior mixture weight in \code{(0, 1]}.}

\item{require_exact_asymptotics}{Logical; force MCMC/SMC escalation when explicit likelihood exists.}
}
\value{
Structured list or \code{numsbi_fit} object returned by the native pure-Rust \code{numenomics-sbi} runtime.
}
\description{
Fit, contract-verify, sample, evaluate normalized log-densities, perform zero-retrain HZ-PSIS
prior-shift resampling, diagnose calibration/OOD status, and run calibrated multi-model comparison
over canonical \code{.numsbi/v1} Prism artifacts.
}
