//! Self-contained versioned `.numfit` artifact (`numfit/v1`) and out-of-sample
//! posterior predictive evaluation (including fresh draws for unseen `Set`-dim groups).

use crate::cascade::{EngineMeta, SampleConfig, SampleOutput, rhat_and_ess};
use crate::dist_sample::SampleError;
use crate::effects::{
    EffectEnv, MAX_PRIOR_ATTEMPTS, observed_multinomial_total, outcome_to_string, root_var_id,
    sample_modified, sample_modified_checked, shape_len, try_eval_deterministics, var_shape,
};
use crate::target::{Target, check_prior_event, element_bounds_many, is_exchangeable};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::stats::quantile_sorted;
use numenomics_model::{
    Atom, DimId, DistFamily, Dtype, ExprId, ExprKind, FactorKind, FactorRole, Literal, MapOp,
    Model, ReduceOp, Size, SourceSpan, Stage, Support, VarDecl, VarId, VarKind,
};
use numenomics_passes::BoundData;
use numenomics_ref::ParamEnv;
use numenomics_ref::math::sigmoid;
use numenomics_ref::tensor::{Scalar, Tensor, compute_strides, unflatten};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

/// Canonical schema version identifier stored in every `.numfit` JSON artifact.
pub const NUMFIT_SCHEMA_VERSION: &str = "numfit/v1";

/// Upper bound on total posterior draws accepted during `.numfit` validation.
pub const MAX_NUMFIT_DRAWS: usize = 1_000_000;

/// Accepted spellings of the unseen-level opt-in inside a newdata object.
const ALLOW_NEW_LEVELS_KEYS: [&str; 2] = ["allow_new_levels", "allowNewLevels"];

/// How to opt in to unseen group levels on every public surface.
const ALLOW_NEW_LEVELS_HINT: &str = "to draw fresh random effects for new levels, pass \
    `--allow-new-levels` (CLI), `\"allowNewLevels\": true` (MCP), or `allow_new_levels = true` \
    (newdata JSON / bindings)";

/// Upper bound on parameter/dimension sizes accepted during `.numfit` validation.
pub const MAX_NUMFIT_DIM: usize = 1_000_000;

/// Posterior summary and convergence diagnostics for one scalar parameter in a [`NumFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitParamSummary {
    /// Parameter name (constrained original model name where available).
    pub name: String,
    /// Posterior sample mean across all post-warmup draws.
    #[serde(deserialize_with = "null_as_nan")]
    pub mean: f64,
    /// Sample standard deviation across all post-warmup draws.
    #[serde(deserialize_with = "null_as_nan")]
    pub sd: f64,
    /// Posterior 5th percentile (linear interpolation, R type 7).
    #[serde(deserialize_with = "null_as_nan")]
    pub q05: f64,
    /// Posterior median (50th percentile).
    #[serde(deserialize_with = "null_as_nan")]
    pub q50: f64,
    /// Posterior 95th percentile (linear interpolation, R type 7).
    #[serde(deserialize_with = "null_as_nan")]
    pub q95: f64,
    /// Rank-normalized split-`Rhat` across chains, or `None` (JSON `null`) where it is
    /// undefined, e.g. for a quantity that is constant across all draws.
    #[serde(default)]
    pub rhat: Option<f64>,
    /// Rank-normalized bulk effective sample size, or `None` where it is undefined.
    #[serde(default)]
    pub ess_bulk: Option<f64>,
}

/// Self-contained versioned `.numfit` JSON artifact (`schema_version = "numfit/v1"`).
///
/// Embeds the canonical `.num` source, concrete training `dim_sizes`, reconstructed
/// full-space draws, and convergence diagnostics so [`predict_out_of_sample`] can run
/// without any external model file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumFit {
    /// Artifact format version (`"numfit/v1"`).
    pub schema_version: String,
    /// Model name.
    pub model_name: String,
    /// Canonical SHA-256 hex digest of the compiled `Model` IR.
    pub model_hash: String,
    /// Canonical formatted `.num` source so `predict` is fully self-contained.
    pub num_source: String,
    /// Concrete dimension sizes bound during fitting.
    pub dim_sizes: BTreeMap<String, usize>,
    /// Dimension of the original full constrained model space.
    pub orig_dim: usize,
    /// Dimension of the reduced unconstrained sampling space.
    pub reduced_dim: usize,
    /// Human-readable `CompiledPlan::explain()` report from compilation.
    pub explain_text: String,
    /// Number of rewrite certificates verified via `numenomics-cert`.
    pub certificates_verified: usize,
    /// Ordered scalar parameter names matching columns of [`Self::draws`].
    pub param_names: Vec<String>,
    /// Row-major reconstructed full-space draws (`[n_total_draws][param_names.len()]`).
    pub draws: Vec<Vec<f64>>,
    /// Per-parameter summary and convergence statistics.
    pub summaries: Vec<FitParamSummary>,
    /// Whether [`Self::summaries`] covers every column of [`Self::draws`] and was computed from
    /// it. Older writers stored summaries of unconstrained coordinates, cut after 16 rows, so
    /// [`Self::from_json_str`] rebuilds them where this field is absent.
    #[serde(default)]
    pub summaries_from_draws: bool,
    /// Total divergent NUTS transitions across all chains.
    pub divergences: usize,
    /// Number of Markov chains.
    pub chains: usize,
    /// Actual warmup / adaptation iterations executed per chain (exact for `nuts`; adaptive
    /// actual count for `cascade`, including `0` on direct / non-MCMC fast paths).
    pub warmup: usize,
    /// Number of post-warmup production draws per chain.
    pub draws_per_chain: usize,
    /// Inference engine / mode identifier (`"cascade"`, `"nuts"`, `"pathfinder"`, `"laplace"`, `"optimize"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Selected internal route or kernel (e.g. `"AdaptiveWalnuts"`, `"RowMhmc"`, `"Nuts"`, `"Laplace"`, `"MultiPathPathfinder"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// Total target evaluations reported by the engine (when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_evals: Option<u64>,
    /// Target evaluations spent in warmup / pilot adaptation (when reported by Cascade).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_evals: Option<u64>,
    /// Multi-path Pathfinder PSIS Pareto `k_hat` diagnostic (when `engine == "pathfinder"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_k: Option<f64>,
    /// Best single-path ELBO (when `engine == "pathfinder"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elbo: Option<f64>,
    /// Log-determinant `ln det(Σ)` of the Laplace covariance (when `engine == "laplace"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_det_cov: Option<f64>,
    /// Laplace marginal log-evidence estimate `log Z_Laplace` (when `engine == "laplace"` and
    /// normalization provenance is `Exact`, optimization converged, and `-H(q*)` is
    /// unregularized strictly SPD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_log_z: Option<f64>,
    /// Target log-density at the MAP mode (for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_density_mode: Option<f64>,
    /// Euclidean gradient norm at the MAP mode (for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    /// Whether MAP optimization converged (for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    /// Hessian method used by Laplace (`"exact_hvp"`, `"central_fd"`, or `"exact_0d"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_method: Option<String>,
    /// Whether spectral SPD regularization was required on `-H(q*)` in Laplace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_regularized: Option<bool>,
    /// Per-column hierarchical group label dictionaries captured when fitting from tabular data
    /// (`label = group_encodings[col][id]` for 0-based `.num` ID `id`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub group_encodings: BTreeMap<String, Vec<String>>,
    /// Per-codomain-dimension unified hierarchical group label dictionaries captured during
    /// tabular fitting (`label = dim_encodings[Dim][id]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dim_encodings: BTreeMap<String, Vec<String>>,
    /// Soundness & convergence receipt when `target_ess` adaptive-horizon sampling ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ess_receipt: Option<numenomics_cascade::TargetEssReceipt>,
}

impl NumFit {
    /// Attaches hierarchical group-encoding dictionaries captured during tabular fitting so
    /// saved `.numfit` artifacts can be reloaded for out-of-sample tabular `predict`.
    #[must_use]
    pub fn with_tabular_encodings(
        mut self,
        group_encodings: BTreeMap<String, Vec<String>>,
        dim_encodings: BTreeMap<String, Vec<String>>,
    ) -> Self {
        self.group_encodings = group_encodings;
        self.dim_encodings = dim_encodings;
        self
    }
    /// Attaches engine/mode metadata and fast-mode diagnostics from [`EngineMeta`].
    #[must_use]
    pub fn with_engine_meta(mut self, meta: &EngineMeta) -> Self {
        if let Some(w) = meta.warmup_draws {
            self.warmup = w;
        }
        self.engine = Some(meta.engine.clone());
        self.route.clone_from(&meta.route);
        self.n_evals = meta.n_evals;
        self.warmup_evals = meta.warmup_evals;
        self.pareto_k = meta.pareto_k;
        self.elbo = meta.elbo;
        self.log_det_cov = meta.log_det_cov;
        self.laplace_log_z = meta.laplace_log_z;
        self.log_density_mode = meta.log_density_mode;
        self.grad_norm = meta.grad_norm;
        self.converged = meta.converged;
        self.hessian_method.clone_from(&meta.hessian_method);
        self.hessian_regularized = meta.hessian_regularized;
        self.target_ess_receipt.clone_from(&meta.target_ess_receipt);
        if let Some(receipt) = meta.target_ess_receipt.as_ref() {
            self.chains = receipt.n_chains;
            self.draws_per_chain = usize::try_from(receipt.committed_horizon).unwrap_or(usize::MAX);
        }
        self
    }

    /// Builds a [`NumFit`] artifact from a [`SampleOutput`] and model metadata.
    ///
    /// # Errors
    /// Returns an error string if `num_source` is empty or `output.reconstructed_draws`
    /// is empty or inconsistent across draws.
    #[allow(clippy::too_many_arguments)]
    pub fn from_sample_result(
        model_name: impl Into<String>,
        model_hash: impl Into<String>,
        num_source: impl Into<String>,
        dim_sizes: BTreeMap<String, usize>,
        explain_text: impl Into<String>,
        certificates_verified: usize,
        config: &SampleConfig,
        output: &SampleOutput,
    ) -> Result<Self, String> {
        let model_name = model_name.into();
        let num_source = num_source.into();
        if num_source.trim().is_empty() {
            return Err("NumFit requires non-empty canonical `num_source`".to_owned());
        }
        let Some(first) = output.reconstructed_draws.first() else {
            return Err("SampleOutput contains zero reconstructed draws".to_owned());
        };
        let compiled_model =
            compile_source(&num_source, &ModuleRegistry::new(), Some(&model_name)).ok();

        let mut layout: Vec<(&str, usize)> = Vec::with_capacity(first.values.len());
        let mut param_names = Vec::new();
        for (name, vals) in &first.values {
            if let Some(model) = &compiled_model
                && !is_public_fit_quantity(model, name)
            {
                continue;
            }
            layout.push((name.as_str(), vals.len()));
            if vals.len() == 1 {
                param_names.push(name.clone());
            } else {
                for k in 0..vals.len() {
                    param_names.push(format!("{name}[{k}]"));
                }
            }
        }

        let n_cols = param_names.len();
        let mut draws = Vec::with_capacity(output.reconstructed_draws.len());
        for (draw_idx, draw) in output.reconstructed_draws.iter().enumerate() {
            let mut row = Vec::with_capacity(n_cols);
            for &(name, expected_len) in &layout {
                let vals = draw.values.get(name).ok_or_else(|| {
                    format!("draw {draw_idx} missing reconstructed variable `{name}`")
                })?;
                if vals.len() != expected_len {
                    return Err(format!(
                        "draw {draw_idx} variable `{name}` expected length {expected_len}, got {}",
                        vals.len()
                    ));
                }
                row.extend_from_slice(vals);
            }
            draws.push(row);
        }

        let summaries = output
            .summaries
            .iter()
            .map(|s| FitParamSummary {
                name: s.name.clone(),
                mean: s.mean,
                sd: s.sd,
                q05: f64::NAN,
                q50: f64::NAN,
                q95: f64::NAN,
                rhat: s.rhat,
                ess_bulk: s.ess_bulk,
            })
            .collect();

        let mut fit = Self {
            schema_version: NUMFIT_SCHEMA_VERSION.to_owned(),
            model_name,
            model_hash: model_hash.into(),
            num_source,
            dim_sizes,
            orig_dim: output.full_dim,
            reduced_dim: output.reduced_dim,
            explain_text: explain_text.into(),
            certificates_verified,
            param_names,
            draws,
            summaries,
            summaries_from_draws: true,
            divergences: output.divergences,
            chains: config.n_chains,
            warmup: config.n_warmup,
            draws_per_chain: config.n_draws,
            engine: Some("cascade".to_owned()),
            route: None,
            n_evals: None,
            warmup_evals: None,
            pareto_k: None,
            elbo: None,
            log_det_cov: None,
            laplace_log_z: None,
            log_density_mode: None,
            grad_norm: None,
            converged: None,
            hessian_method: None,
            hessian_regularized: None,
            group_encodings: BTreeMap::new(),
            dim_encodings: BTreeMap::new(),
            target_ess_receipt: None,
        };
        fit.refresh_summary_moments();
        Ok(fit)
    }

    /// Replaces [`Self::summaries`] by one summary per column of [`Self::draws`].
    fn rebuild_summaries(&mut self) {
        let known_chains =
            self.chains > 0 && self.chains * self.draws_per_chain == self.draws.len();
        self.summaries = (0..self.param_names.len())
            .map(|col| {
                let values: Vec<f64> = self.draws.iter().map(|row| row[col]).collect();
                let (rhat, ess_bulk) = if known_chains {
                    rhat_and_ess(&values, self.chains, self.draws_per_chain)
                } else {
                    (None, None)
                };
                FitParamSummary {
                    name: self.param_names[col].clone(),
                    mean: f64::NAN,
                    sd: f64::NAN,
                    q05: f64::NAN,
                    q50: f64::NAN,
                    q95: f64::NAN,
                    rhat,
                    ess_bulk,
                }
            })
            .collect();
        self.summaries_from_draws = true;
        self.refresh_summary_moments();
    }

    /// Recomputes `mean`, `sd` and quantiles of every summary from its column of
    /// [`Self::draws`], and drops summaries that name no column.
    ///
    /// `draws` is the single source of truth, so a summary can neither describe an
    /// unconstrained coordinate nor carry a value the draws do not support.
    fn refresh_summary_moments(&mut self) {
        let columns: BTreeMap<&str, usize> = self
            .param_names
            .iter()
            .enumerate()
            .map(|(col, name)| (name.as_str(), col))
            .collect();
        let mut values = Vec::with_capacity(self.draws.len());
        self.summaries.retain_mut(|summary| {
            let Some(&col) = columns.get(summary.name.as_str()) else {
                return false;
            };
            values.clear();
            values.extend(self.draws.iter().map(|row| row[col]));
            (summary.mean, summary.sd) = mean_and_sd(&values);
            values.sort_by(f64::total_cmp);
            summary.q05 = quantile_sorted(&values, 0.05);
            summary.q50 = quantile_sorted(&values, 0.50);
            summary.q95 = quantile_sorted(&values, 0.95);
            true
        });
    }

    /// Serializes this [`NumFit`] artifact to a JSON string.
    ///
    /// # Errors
    /// Returns an error string if serialization fails.
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("failed to serialize NumFit JSON: {e}"))
    }

    /// Parses and validates a [`NumFit`] artifact from a JSON string.
    ///
    /// The summaries of a file without [`Self::summaries_from_draws`] are discarded and
    /// rebuilt from its draws, however plausible they look.
    ///
    /// # Errors
    /// Returns an error string if JSON parsing fails, `schema_version` does not match
    /// [`NUMFIT_SCHEMA_VERSION`], or draw row lengths do not match `param_names.len()`.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let mut fit: Self =
            serde_json::from_str(json).map_err(|e| format!("failed to parse NumFit JSON: {e}"))?;
        fit.validate()?;
        if !fit.summaries_from_draws {
            fit.rebuild_summaries();
        }
        Ok(fit)
    }

    /// Saves this [`NumFit`] artifact as JSON at `path`.
    ///
    /// # Errors
    /// Returns an error string if serialization or file I/O fails.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path_ref = path.as_ref();
        let json = self.to_json_string()?;
        fs::write(path_ref, json)
            .map_err(|e| format!("failed to write NumFit `{}`: {e}", path_ref.display()))
    }

    /// Loads and validates a [`NumFit`] artifact from `path`.
    ///
    /// # Errors
    /// Returns an error string if file I/O, JSON parsing, or validation fails.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref)
            .map_err(|e| format!("failed to read NumFit `{}`: {e}", path_ref.display()))?;
        Self::from_json_str(&raw)
    }

    fn validate(&self) -> Result<(), String> {
        if self.schema_version != NUMFIT_SCHEMA_VERSION {
            return Err(format!(
                "unsupported NumFit schema_version `{}` (expected `{NUMFIT_SCHEMA_VERSION}`)",
                self.schema_version
            ));
        }
        if self.draws.len() > MAX_NUMFIT_DRAWS {
            return Err(format!(
                "NumFit draws count {} exceeds MAX_NUMFIT_DRAWS ({MAX_NUMFIT_DRAWS})",
                self.draws.len()
            ));
        }
        let expected_cols = self.param_names.len();
        if expected_cols > MAX_NUMFIT_DIM {
            return Err(format!(
                "NumFit param_names count {expected_cols} exceeds MAX_NUMFIT_DIM ({MAX_NUMFIT_DIM})"
            ));
        }
        if self.orig_dim > MAX_NUMFIT_DIM {
            return Err(format!(
                "NumFit orig_dim {} exceeds MAX_NUMFIT_DIM ({MAX_NUMFIT_DIM})",
                self.orig_dim
            ));
        }
        if self.reduced_dim > MAX_NUMFIT_DIM {
            return Err(format!(
                "NumFit reduced_dim {} exceeds MAX_NUMFIT_DIM ({MAX_NUMFIT_DIM})",
                self.reduced_dim
            ));
        }
        if self.orig_dim > 0 && self.reduced_dim > self.orig_dim {
            return Err(format!(
                "NumFit reduced_dim ({}) exceeds orig_dim ({})",
                self.reduced_dim, self.orig_dim
            ));
        }
        for (dim_name, &dim_size) in &self.dim_sizes {
            if dim_size > MAX_NUMFIT_DIM {
                return Err(format!(
                    "NumFit dim_sizes[`{dim_name}`] = {dim_size} exceeds MAX_NUMFIT_DIM ({MAX_NUMFIT_DIM})"
                ));
            }
        }
        if self.chains > 0 && self.draws_per_chain > 0 {
            let expected_draws = self
                .chains
                .checked_mul(self.draws_per_chain)
                .ok_or_else(|| "NumFit chains * draws_per_chain overflows usize".to_owned())?;
            if self.draws.len() != expected_draws {
                return Err(format!(
                    "NumFit draws count {} does not match chains * draws_per_chain ({expected_draws})",
                    self.draws.len()
                ));
            }
        }
        for (idx, row) in self.draws.iter().enumerate() {
            if row.len() != expected_cols {
                return Err(format!(
                    "NumFit draw row {idx} has length {}, expected {expected_cols}",
                    row.len()
                ));
            }
            if let Some(col) = row.iter().position(|val| !val.is_finite()) {
                return Err(format!(
                    "NumFit draw row {idx} column {col} contains non-finite value {}",
                    row[col]
                ));
            }
        }
        Ok(())
    }
}

/// Reads a JSON number, mapping `null` (how JSON stores a non-finite float) to `NaN`.
fn null_as_nan<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    Option::<f64>::deserialize(deserializer).map(|v| v.unwrap_or(f64::NAN))
}

/// Sample mean and `n - 1` standard deviation (`0` for fewer than two values).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn mean_and_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let sum_sq = values.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>();
    (mean, (sum_sq / (n - 1.0)).sqrt())
}

/// Out-of-sample covariate/dimension input for [`predict_out_of_sample`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PredictData {
    /// Explicit dimension size overrides (e.g. `{"School": 10, "Obs": 4}`).
    #[serde(default)]
    pub dims: BTreeMap<String, usize>,
    /// Real-valued covariate/predictor arrays keyed by model data variable name.
    #[serde(default)]
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Integer or `index[Dim]` arrays keyed by model data variable name.
    #[serde(default)]
    pub ints: BTreeMap<String, Vec<i64>>,
    /// When `true`, unseen `Set`-dim group indices (`>= fit.dim_sizes[Dim]`) draw fresh
    /// random effects from the draw's posterior hyperparameter prior.
    #[serde(default)]
    pub allow_new_levels: bool,
    /// Verified nested JSON array shapes (`rank > 1`) retained for re-validation once
    /// [`predict_with_kind`] resolves inherited and inferred concrete dimensions.
    #[serde(skip)]
    nested_shapes: BTreeMap<String, Vec<usize>>,
}

impl PartialEq for PredictData {
    fn eq(&self, other: &Self) -> bool {
        self.dims == other.dims
            && self.reals == other.reals
            && self.ints == other.ints
            && self.allow_new_levels == other.allow_new_levels
    }
}

impl PredictData {
    /// Creates an empty [`PredictData`] container.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds an explicit dimension size override.
    #[must_use]
    pub fn with_dim(mut self, name: impl Into<String>, size: usize) -> Self {
        self.dims.insert(name.into(), size);
        self
    }

    /// Binds real-valued data for `name`.
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        self.reals.insert(name.into(), values);
        self
    }

    /// Binds integer data for `name`.
    #[must_use]
    pub fn with_ints(mut self, name: impl Into<String>, values: Vec<i64>) -> Self {
        self.ints.insert(name.into(), values);
        self
    }

    /// Binds non-negative `usize` index data for `name`.
    #[must_use]
    pub fn with_indices(mut self, name: impl Into<String>, indices: &[usize]) -> Self {
        let ints: Vec<i64> = indices
            .iter()
            .map(|&idx| i64::try_from(idx).unwrap_or(i64::MAX))
            .collect();
        self.ints.insert(name.into(), ints);
        self
    }

    /// Controls whether unseen `Set`-dim group levels may be drawn from the prior.
    #[must_use]
    pub const fn with_allow_new_levels(mut self, allow: bool) -> Self {
        self.allow_new_levels = allow;
        self
    }

    /// Parses [`PredictData`] from a JSON string against `model` declarations.
    ///
    /// Accepts either structured objects (`{"dims": {...}, "reals": {...}, "ints": {...}, "allow_new_levels": true}`)
    /// or flat CLI-style objects (`{"School": 10, "school": [0, 8], "allow_new_levels": true}`).
    ///
    /// # Errors
    /// Returns an error string if JSON parsing fails or any field has an invalid type.
    pub fn from_json_str(json: &str, model: &Model) -> Result<Self, String> {
        let val: Value = serde_json::from_str(json)
            .map_err(|e| format!("failed to parse predict newdata JSON: {e}"))?;
        Self::from_json_value(&val, model)
    }

    /// Parses [`PredictData`] from a [`serde_json::Value`] against `model` declarations.
    ///
    /// # Errors
    /// Returns an error string if `val` is not an object or any field has an invalid type.
    #[allow(clippy::too_many_lines)]
    pub fn from_json_value(val: &Value, model: &Model) -> Result<Self, String> {
        let obj = val
            .as_object()
            .ok_or_else(|| "predict newdata JSON root must be an object".to_owned())?;
        let mut out = Self::new();

        if let Some(allow_val) = ALLOW_NEW_LEVELS_KEYS.iter().find_map(|key| obj.get(*key)) {
            out.allow_new_levels = allow_val.as_bool().ok_or_else(|| {
                format!("expected boolean for `allow_new_levels`, got {allow_val}")
            })?;
        }

        if let Some(dims_val) = obj.get("dims") {
            let dims_obj = dims_val
                .as_object()
                .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
            for (k, v) in dims_obj {
                out.dims
                    .insert(k.clone(), json_as_usize(v, &format!("dims.{k}"))?);
            }
        }
        // Parse top-level dynamic dimension scalars before arrays so nested tensor
        // shapes can be validated against every declared dimension regardless of JSON key order.
        for (key, item) in obj {
            if matches!(key.as_str(), "dims" | "reals" | "ints")
                || ALLOW_NEW_LEVELS_KEYS.contains(&key.as_str())
            {
                continue;
            }
            if item.is_number()
                && is_dynamic_dim_name(model, key)
                && model.var_by_name(key).is_none()
            {
                out.dims.insert(key.clone(), json_as_usize(item, key)?);
            }
        }

        let mut effective_dims = out.dims.clone();

        if let Some(reals_val) = obj.get("reals") {
            let reals_obj = reals_val
                .as_object()
                .ok_or_else(|| "JSON field `reals` must be an object".to_owned())?;
            for (k, v) in reals_obj {
                out.insert_json_array(
                    model,
                    k,
                    v,
                    &format!("reals.{k}"),
                    false,
                    false,
                    &mut effective_dims,
                )?;
            }
        }
        if let Some(ints_val) = obj.get("ints") {
            let ints_obj = ints_val
                .as_object()
                .ok_or_else(|| "JSON field `ints` must be an object".to_owned())?;
            for (k, v) in ints_obj {
                let is_bool = model
                    .var_by_name(k)
                    .is_some_and(|var| matches!(var.ty.dtype, Dtype::Bool));
                out.insert_json_array(
                    model,
                    k,
                    v,
                    &format!("ints.{k}"),
                    true,
                    is_bool,
                    &mut effective_dims,
                )?;
            }
        }

        for (key, item) in obj {
            if matches!(key.as_str(), "dims" | "reals" | "ints")
                || ALLOW_NEW_LEVELS_KEYS.contains(&key.as_str())
            {
                continue;
            }
            let is_bool = model
                .var_by_name(key)
                .is_some_and(|v| matches!(v.ty.dtype, Dtype::Bool));
            let is_int_like = is_int_like_var(model, key);
            match item {
                Value::Array(_) => {
                    out.insert_json_array(
                        model,
                        key,
                        item,
                        key,
                        is_int_like,
                        is_bool,
                        &mut effective_dims,
                    )?;
                }
                Value::Number(_) => {
                    if is_dynamic_dim_name(model, key) && model.var_by_name(key).is_none() {
                        continue;
                    }
                    if is_bool {
                        let v = item.as_i64().filter(|&x| x == 0 || x == 1).ok_or_else(|| {
                            format!("expected boolean (true/false/0/1) for `{key}`, got {item}")
                        })?;
                        out.ints.insert(key.clone(), vec![v]);
                    } else if is_int_like {
                        let v = item
                            .as_i64()
                            .ok_or_else(|| format!("expected integer for `{key}`, got {item}"))?;
                        out.ints.insert(key.clone(), vec![v]);
                    } else {
                        out.reals.insert(key.clone(), vec![json_as_f64(item, key)?]);
                    }
                }
                Value::Bool(b) if is_bool => {
                    out.ints.insert(key.clone(), vec![i64::from(*b)]);
                }
                other => {
                    return Err(format!(
                        "unsupported JSON value for predict key `{key}`: got {other}"
                    ));
                }
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_json_array(
        &mut self,
        model: &Model,
        key: &str,
        val: &Value,
        ctx: &str,
        is_int: bool,
        is_bool: bool,
        effective_dims: &mut BTreeMap<String, usize>,
    ) -> Result<(), String> {
        let shape = if is_bool {
            let (vals, shape) = parse_json_tensor_bool_or_i64(val, ctx)?;
            validate_json_tensor_shape(model, key, &shape, effective_dims)?;
            self.ints.insert(key.to_owned(), vals);
            shape
        } else if is_int {
            let (vals, shape) = parse_json_tensor_i64(val, ctx)?;
            validate_json_tensor_shape(model, key, &shape, effective_dims)?;
            self.ints.insert(key.to_owned(), vals);
            shape
        } else {
            let (vals, shape) = parse_json_tensor_f64(val, ctx)?;
            validate_json_tensor_shape(model, key, &shape, effective_dims)?;
            self.reals.insert(key.to_owned(), vals);
            shape
        };
        if shape.len() > 1 {
            self.nested_shapes.insert(key.to_owned(), shape);
        }
        Ok(())
    }
}

/// Posterior predictive summary statistics for one observation row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictObsSummary {
    /// Zero-based observation index in `newdata`.
    pub obs_index: usize,
    /// Posterior predictive mean.
    pub mean: f64,
    /// Posterior predictive standard deviation.
    pub sd: f64,
    /// Posterior predictive 5th percentile.
    pub q05: f64,
    /// Posterior predictive median (50th percentile).
    pub q50: f64,
    /// Posterior predictive 95th percentile.
    pub q95: f64,
}

/// Prediction target scale for posterior predictive evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PredictKind {
    /// Linear predictor `eta` on the link scale (no inverse link, no observation noise).
    Linpred,
    /// Expected value `E[y | theta]` on the response scale (inverse link applied, no noise).
    Epred,
    /// Full posterior predictive draw `y_new ~ p(y | theta)` (inverse link plus observation noise).
    #[default]
    Predict,
}

impl PredictKind {
    /// Parses a prediction kind string (`"linpred"`, `"epred"`, or `"predict"`,
    /// case-insensitive).
    ///
    /// # Errors
    /// Returns an error string if `raw` does not name one of the three supported modes.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linpred" => Ok(Self::Linpred),
            "epred" => Ok(Self::Epred),
            "predict" => Ok(Self::Predict),
            other => Err(format!(
                "unknown predict kind `{other}` (expected `linpred`, `epred`, or `predict`)"
            )),
        }
    }
}

impl fmt::Display for PredictKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Linpred => "linpred",
            Self::Epred => "epred",
            Self::Predict => "predict",
        })
    }
}

/// Output of [`predict_with_kind`], [`posterior_linpred`], [`posterior_epred`],
/// [`posterior_predict`], and [`predict_out_of_sample`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictResult {
    /// Scale of predictions (`linpred`, `epred`, or `predict`).
    #[serde(default)]
    pub kind: PredictKind,
    /// Model name.
    pub model_name: String,
    /// Primary observed variable predicted.
    pub observed_var: String,
    /// Number of posterior draws evaluated.
    pub n_draws: usize,
    /// Number of predicted observations per draw.
    pub n_obs: usize,
    /// Number of seen `Set`-dim groups referenced (or retained from the fit).
    pub n_seen_groups: usize,
    /// Number of unseen `Set`-dim groups for which fresh random effects were drawn.
    pub n_unseen_groups_drawn: usize,
    /// Per-observation posterior predictive summaries.
    pub summaries: Vec<PredictObsSummary>,
    /// Posterior predictive draws in row-major `[n_draws][n_obs]` order.
    pub draws: Vec<Vec<f64>>,
}

/// Evaluates out-of-sample posterior linear-predictor draws (`eta` on the link scale).
///
/// # Errors
/// Returns an error string if validation, compilation, binding, or evaluation fails.
pub fn posterior_linpred(
    fit: &NumFit,
    newdata: &PredictData,
    seed: u64,
) -> Result<PredictResult, String> {
    predict_with_kind(fit, newdata, PredictKind::Linpred, seed)
}

/// Evaluates out-of-sample expected response draws (`E[y | theta]`, noise-free).
///
/// # Errors
/// Returns an error string if validation, compilation, binding, or evaluation fails.
pub fn posterior_epred(
    fit: &NumFit,
    newdata: &PredictData,
    seed: u64,
) -> Result<PredictResult, String> {
    predict_with_kind(fit, newdata, PredictKind::Epred, seed)
}

/// Evaluates full out-of-sample posterior predictive draws (`y_new ~ p(y | theta)`).
///
/// # Errors
/// Returns an error string if validation, compilation, binding, or sampling fails.
pub fn posterior_predict(
    fit: &NumFit,
    newdata: &PredictData,
    seed: u64,
) -> Result<PredictResult, String> {
    predict_with_kind(fit, newdata, PredictKind::Predict, seed)
}

/// Evaluates out-of-sample posterior predictive draws from a persisted [`NumFit`].
///
/// Delegates to [`posterior_predict`].
///
/// # Errors
/// Returns an error string if the fit has no draws, `num_source` fails to compile,
/// unseen levels are encountered with `allow_new_levels == false`, required data
/// bindings are missing, or distribution sampling fails.
pub fn predict_out_of_sample(
    fit: &NumFit,
    newdata: &PredictData,
    seed: u64,
) -> Result<PredictResult, String> {
    posterior_predict(fit, newdata, seed)
}

/// Evaluates out-of-sample predictions at the requested [`PredictKind`] scale
/// (`Linpred`, `Epred`, or `Predict`).
///
/// For any `Set`-dim group index `g < fit.dim_sizes[Dim]`, this reuses the posterior
/// draw `alpha[g]`. When `newdata.allow_new_levels` is `true` and `newdata` contains
/// unseen indices `g >= fit.dim_sizes[Dim]` (or a larger explicit `Set`-dim size), fresh
/// group-level effects are drawn from that posterior draw's hyperparameter prior
/// (e.g., `alpha_new ~ normal(mu, tau)`), deterministically seeded from `seed`.
///
/// # Errors
/// Returns an error string if the fit has no draws, `num_source` fails to compile,
/// unseen levels are encountered with `allow_new_levels == false`, required data
/// bindings are missing, or distribution evaluation/sampling fails.
#[allow(clippy::too_many_lines)]
pub fn predict_with_kind(
    fit: &NumFit,
    newdata: &PredictData,
    kind: PredictKind,
    seed: u64,
) -> Result<PredictResult, String> {
    fit.validate()?;
    if fit.draws.is_empty() {
        return Err("NumFit contains no posterior draws for prediction".to_owned());
    }

    let model = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| format!("failed to compile embedded `.num` source: {e}"))?;

    let observed_factors: Vec<_> = model
        .factors
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                FactorKind::Dist {
                    role: FactorRole::Observed,
                    ..
                }
            )
        })
        .collect();
    if observed_factors.is_empty() {
        return Err(format!(
            "model `{}` has no `observe` factors to predict",
            model.name
        ));
    }

    let observed_target_ids: Vec<VarId> = observed_factors
        .iter()
        .filter_map(|f| match &f.kind {
            FactorKind::Dist { value, .. } => root_var_id(&model, *value),
            _ => None,
        })
        .collect();
    let observed_var = observed_target_ids
        .first()
        .and_then(|&id| model.var(id))
        .map_or_else(|| "y_pred".to_owned(), |v| v.name.clone());

    let ResolvedPredictDims {
        dim_sizes,
        seen_dim_sizes,
        n_seen_groups,
        n_unseen_groups_drawn,
    } = resolve_predict_dims(&model, fit, newdata)?;

    // Re-validate any parsed nested JSON array shapes now that all dynamic dimensions
    // (explicit, 1D-inferred, and fit-inherited) have concrete sizes.
    if !newdata.nested_shapes.is_empty() {
        let mut resolved_by_name = BTreeMap::new();
        for dim in &model.dims {
            if let Some(&sz) = dim_sizes.get(&dim.id) {
                resolved_by_name.insert(dim.name.clone(), sz);
                if let Size::Dynamic(dyn_name) = &dim.size {
                    resolved_by_name.insert(dyn_name.clone(), sz);
                }
            }
        }
        for (var_name, actual_shape) in &newdata.nested_shapes {
            let is_observed = model
                .var_by_name(var_name)
                .is_some_and(|v| observed_target_ids.contains(&v.id));
            if is_observed {
                continue;
            }
            validate_json_tensor_shape(&model, var_name, actual_shape, &mut resolved_by_name)?;
        }
    }

    let mut base_vars = BTreeMap::new();
    for var in &model.vars {
        if var.kind != VarKind::Data || observed_target_ids.contains(&var.id) {
            continue;
        }
        let shape = var_shape(&var.ty.dims, &dim_sizes);
        let expected = shape_len(&shape);
        let tensor = bind_predict_data_var(var, newdata, shape, expected)?;
        base_vars.insert(var.id, tensor);
    }

    let param_columns = DrawColumns::new(&model, &fit.param_names);
    let mut draws_out: Vec<Vec<f64>> = Vec::with_capacity(fit.draws.len());

    let mut obs_total = 0usize;
    for factor in &observed_factors {
        let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
        obs_total += shape_len(&plate_shape);
    }

    for (draw_idx, draw_row) in fit.draws.iter().enumerate() {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Production,
            0,
            u64::try_from(draw_idx).unwrap_or(0),
        );
        let draw_params = param_columns.unpack(draw_row);

        let mut env = EffectEnv::new(&model, dim_sizes.clone(), base_vars.clone());

        // Pre-populate posterior values for seen coordinates, reserving buffers for
        // any latent tensors that expanded to accommodate unseen Set-dim levels.
        let mut latent_bufs: BTreeMap<VarId, Vec<f64>> = BTreeMap::new();
        let mut seen_masks: BTreeMap<VarId, Vec<bool>> = BTreeMap::new();
        for var in &model.vars {
            if var.kind != VarKind::Param {
                continue;
            }
            let new_shape = var_shape(&var.ty.dims, &dim_sizes);
            let old_shape = var_shape(&var.ty.dims, &seen_dim_sizes);
            let new_len = shape_len(&new_shape);
            if let Some(states) = draw_params.discrete.get(&var.name) {
                let states: Vec<i64> = states
                    .iter()
                    .map(|&s| i64::try_from(s).unwrap_or(0))
                    .collect();
                if states.len() == new_len {
                    env.vars_mut().insert(
                        var.id,
                        Tensor::from_i64(var.ty.dims.clone(), new_shape, &states),
                    );
                    continue;
                }
            }
            let Some(saved) = draw_params.reals.get(&var.name) else {
                latent_bufs.insert(var.id, vec![0.0_f64; new_len]);
                seen_masks.insert(var.id, vec![false; new_len]);
                continue;
            };
            if new_shape == old_shape && saved.len() == new_len {
                env.vars_mut().insert(
                    var.id,
                    Tensor::from_f64(var.ty.dims.clone(), new_shape, saved),
                );
                continue;
            }
            let old_len = shape_len(&old_shape);
            if saved.len() != old_len {
                return Err(format!(
                    "parameter `{}` in draw {draw_idx} has length {}, expected {old_len}",
                    var.name,
                    saved.len()
                ));
            }
            let mut buf = vec![0.0_f64; new_len];
            let mut mask = vec![false; new_len];
            let old_strides = compute_strides(&old_shape);
            let new_strides = compute_strides(&new_shape);
            for flat in 0..new_len {
                let coords = unflatten(flat, &new_strides, &new_shape);
                let in_seen = coords.iter().zip(&old_shape).all(|(&c, &s)| c < s);
                if in_seen {
                    let old_flat: usize = coords
                        .iter()
                        .zip(&old_strides)
                        .map(|(&c, &st)| c * st)
                        .sum();
                    buf[flat] = saved[old_flat];
                    mask[flat] = true;
                }
            }
            latent_bufs.insert(var.id, buf);
            seen_masks.insert(var.id, mask);
        }

        // Sample only unseen slots (or completely missing latents) from their priors.
        try_eval_deterministics(&model, &mut env);
        for factor in &model.factors {
            let FactorKind::Dist {
                family,
                value,
                args,
                role: FactorRole::Latent,
            } = &factor.kind
            else {
                continue;
            };
            let Some(vid) = root_var_id(&model, *value) else {
                continue;
            };
            if !seen_masks.contains_key(&vid) {
                continue;
            }
            let Some(var) = model.var(vid) else {
                continue;
            };
            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
            let total = shape_len(&plate_shape);
            let plate_strides = compute_strides(&plate_shape);
            let fitted = seen_masks[&vid].clone();

            for flat in 0..total {
                let coords = unflatten(flat, &plate_strides, &plate_shape);
                env.plate_indices_mut().clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices_mut().insert(dim, coord);
                }
                let target = Target::resolve(&model, *value, &mut env)?;
                let indices = target.indices();
                let Some((buf, mask)) = latent_bufs.get_mut(&vid).zip(seen_masks.get_mut(&vid))
                else {
                    continue;
                };
                if indices.iter().all(|&i| mask[i]) {
                    continue;
                }
                if indices.iter().any(|&i| mask[i]) {
                    return Err(format!(
                        "`{}` draws all levels of `{}` at once, so new levels cannot be added to \
                         a fitted draw",
                        family.as_str(),
                        var.name
                    ));
                }
                check_prior_event(var, *family, &target)?;
                let mut arg_tensors = Vec::with_capacity(args.len());
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }
                let bounds = element_bounds_many(&mut env, var, indices.iter().copied())
                    .map_err(outcome_to_string)?;
                let shape = target.event_shape();
                let untruncated = factor
                    .modifier
                    .as_ref()
                    .and_then(numenomics_model::DistModifier::trunc_bounds)
                    .is_none();
                let mut last_numerical_err: Option<String> = None;
                let mut sampled = None;
                for _ in 0..MAX_PRIOR_ATTEMPTS {
                    let draw = match sample_modified_checked(
                        *family,
                        &arg_tensors,
                        Some(&shape),
                        factor,
                        &mut env,
                        &mut rng,
                    ) {
                        Ok(draw) => draw,
                        Err(SampleError::Numerical(msg)) if untruncated => {
                            last_numerical_err = Some(msg);
                            continue;
                        }
                        Err(e) => return Err(e.into_message()),
                    };
                    if draw.len() != indices.len() {
                        return Err(format!(
                            "`{}` draws {} values for {} elements of `{}`",
                            family.as_str(),
                            draw.len(),
                            indices.len(),
                            var.name
                        ));
                    }
                    let in_bounds =
                        (draw.iter().zip(&bounds)).all(|(v, (lo, hi))| lo < v && v < hi);
                    // One draw of a whole `ordered` / `positive_ordered` vector, as from `mv_normal`.
                    let in_order = match var.ty.support {
                        Support::Ordered(_) => draw.windows(2).all(|w| w[0] < w[1]),
                        Support::PositiveOrdered(_) => {
                            draw.first().is_some_and(|&v| v > 0.0)
                                && draw.windows(2).all(|w| w[0] < w[1])
                        }
                        _ => true,
                    };
                    if in_bounds && in_order {
                        sampled = Some(draw);
                        break;
                    }
                }
                let Some(sampled) = sampled else {
                    let detail = last_numerical_err
                        .as_deref()
                        .map_or(String::new(), |e| format!(" (last numerical error: {e})"));
                    return Err(format!(
                        "none of {MAX_PRIOR_ATTEMPTS} draws of `{}` lies inside its support{detail}",
                        var.name
                    ));
                };
                for (&index, v) in indices.iter().zip(sampled) {
                    buf[index] = v;
                    mask[index] = true;
                }
            }
            env.plate_indices_mut().clear();
            if let Some(mut buf) = latent_bufs.remove(&vid) {
                if let Support::Ordered(dim) | Support::PositiveOrdered(dim) = var.ty.support {
                    let sortable = is_exchangeable(&model, factor, dim);
                    order_new_rows(&mut buf, &fitted, dim_sizes[&dim], sortable)
                        .map_err(|e| format!("cannot draw new levels of `{}`: {e}", var.name))?;
                }
                let shape = var_shape(&var.ty.dims, &dim_sizes);
                env.vars_mut()
                    .insert(vid, Tensor::from_f64(var.ty.dims.clone(), shape, &buf));
                seen_masks.remove(&vid);
                try_eval_deterministics(&model, &mut env);
            }
        }

        // Evaluate all observed likelihoods forward to generate posterior predictive draws.
        try_eval_deterministics(&model, &mut env);
        let mut y_draw = Vec::with_capacity(obs_total);
        for factor in &observed_factors {
            let FactorKind::Dist {
                family,
                value,
                args,
                ..
            } = &factor.kind
            else {
                continue;
            };
            let is_multinomial = matches!(
                *family,
                DistFamily::Multinomial
                    | DistFamily::MultinomialLogit
                    | DistFamily::DirichletMultinomial
            );
            let obs_var_name = root_var_id(&model, *value)
                .and_then(|vid| model.var(vid))
                .map(|v| v.name.as_str());
            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
            let total = shape_len(&plate_shape);
            let plate_strides = compute_strides(&plate_shape);
            for flat in 0..total {
                let coords = unflatten(flat, &plate_strides, &plate_shape);
                env.plate_indices_mut().clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices_mut().insert(dim, coord);
                }
                let mut arg_tensors = Vec::with_capacity(args.len() + 1);
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }
                if kind == PredictKind::Predict
                    && is_multinomial
                    && let Some(var_name) = obs_var_name
                    && let Ok(target) = Target::resolve(&model, *value, &mut env)
                    && let Some(total_n) = observed_multinomial_total(
                        var_name,
                        &target.indices(),
                        &newdata.ints,
                        &newdata.reals,
                    )
                {
                    arg_tensors.push(Tensor::scalar(Scalar::Real(total_n)));
                }
                let evaluated = match kind {
                    PredictKind::Linpred => eval_dist_linpred(*family, &arg_tensors, factor.span),
                    PredictKind::Epred => eval_dist_epred(*family, &arg_tensors, factor.span),
                    PredictKind::Predict => {
                        sample_modified(*family, &arg_tensors, None, factor, &mut env, &mut rng)
                    }
                }?;
                y_draw.extend_from_slice(&evaluated);
            }
            env.plate_indices_mut().clear();
        }
        draws_out.push(y_draw);
    }

    let n_obs = draws_out.first().map_or(0, Vec::len);
    let summaries = summarize_predictions(&draws_out, n_obs);

    Ok(PredictResult {
        kind,
        model_name: fit.model_name.clone(),
        observed_var,
        n_draws: draws_out.len(),
        n_obs,
        n_seen_groups,
        n_unseen_groups_drawn,
        summaries,
        draws: draws_out,
    })
}

/// Per-observable posterior predictive draws aligned to target variable indices.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictObservableDraws {
    /// Observed data variable name (e.g. `"y"`, `"y1"`).
    pub name: String,
    /// Sorted flat row-major indices in the observed variable that were predicted.
    pub obs_indices: Vec<usize>,
    /// Posterior predictive draws in row-major `[n_draws][obs_indices.len()]` order.
    pub draws: Vec<Vec<f64>>,
}

/// Evaluates posterior predictive draws via [`predict_with_kind`] and aligns each simulated
/// value to its exact `(variable, flat_index)` target resolved via [`Target::resolve`].
///
/// This guarantees 1-to-1 alignment with observed data arrays for multi-observable models,
/// transposed multi-dimensional plates, and indirect data-indexed observations (`y[p[i]]`).
///
/// # Errors
/// Returns an error string if [`predict_with_kind`] fails, an `observe` target cannot be
/// resolved statically from data/plate indices, two `observe` statements target the same
/// element, or predicted draw widths do not match the resolved target indices.
#[allow(clippy::too_many_lines)]
pub fn predict_by_observable(
    fit: &NumFit,
    newdata: &PredictData,
    kind: PredictKind,
    seed: u64,
) -> Result<Vec<PredictObservableDraws>, String> {
    let pred = predict_with_kind(fit, newdata, kind, seed)?;
    let model = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| format!("failed to compile embedded `.num` source: {e}"))?;

    let observed_factors: Vec<_> = model
        .factors
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                FactorKind::Dist {
                    role: FactorRole::Observed,
                    ..
                }
            )
        })
        .collect();
    let observed_target_ids: Vec<VarId> = observed_factors
        .iter()
        .filter_map(|f| match &f.kind {
            FactorKind::Dist { value, .. } => root_var_id(&model, *value),
            _ => None,
        })
        .collect();

    let ResolvedPredictDims { dim_sizes, .. } = resolve_predict_dims(&model, fit, newdata)?;

    let mut base_vars = BTreeMap::new();
    for var in &model.vars {
        if var.kind != VarKind::Data || observed_target_ids.contains(&var.id) {
            continue;
        }
        let shape = var_shape(&var.ty.dims, &dim_sizes);
        let expected = shape_len(&shape);
        let tensor = bind_predict_data_var(var, newdata, shape, expected)?;
        base_vars.insert(var.id, tensor);
    }

    let mut env = EffectEnv::new(&model, dim_sizes.clone(), base_vars);
    let mut var_order: Vec<VarId> = Vec::new();
    let mut var_slots: BTreeMap<VarId, BTreeMap<usize, usize>> = BTreeMap::new();
    let mut pred_slot = 0usize;

    for factor in &observed_factors {
        let FactorKind::Dist { value, .. } = &factor.kind else {
            continue;
        };
        let Some(vid) = root_var_id(&model, *value) else {
            return Err(
                "cannot align posterior predictive draws: `observe` target is not a variable"
                    .to_owned(),
            );
        };
        let Some(var) = model.var(vid) else {
            return Err(format!("unknown observed target variable {vid:?}"));
        };
        let slots = var_slots.entry(vid).or_insert_with(|| {
            var_order.push(vid);
            BTreeMap::new()
        });

        let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
        let total = shape_len(&plate_shape);
        let plate_strides = compute_strides(&plate_shape);
        for flat in 0..total {
            let coords = unflatten(flat, &plate_strides, &plate_shape);
            env.plate_indices_mut().clear();
            for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                env.plate_indices_mut().insert(dim, coord);
            }
            let target = Target::resolve(&model, *value, &mut env).map_err(|e| {
                format!(
                    "cannot statically align posterior predictive target `{}`: {e}",
                    var.name
                )
            })?;
            for idx in target.indices() {
                if slots.insert(idx, pred_slot).is_some() {
                    return Err(format!(
                        "`{}[{idx}]` is targeted by multiple `observe` statements and cannot be \
                         aligned unambiguously",
                        var.name
                    ));
                }
                pred_slot += 1;
            }
        }
        env.plate_indices_mut().clear();
    }

    if pred_slot != pred.n_obs {
        return Err(format!(
            "cannot align posterior predictive draws: predicted {} values across {} resolved target \
             indices",
            pred.n_obs, pred_slot
        ));
    }

    let mut out = Vec::with_capacity(var_order.len());
    for vid in var_order {
        let var = model
            .var(vid)
            .ok_or_else(|| format!("unknown observed variable {vid:?}"))?;
        let slots = &var_slots[&vid];
        let obs_indices: Vec<usize> = slots.keys().copied().collect();
        let src_slots: Vec<usize> = slots.values().copied().collect();
        let mut aligned_draws = Vec::with_capacity(pred.draws.len());
        for draw in &pred.draws {
            let mut row = Vec::with_capacity(src_slots.len());
            for &slot in &src_slots {
                row.push(draw[slot]);
            }
            aligned_draws.push(row);
        }
        out.push(PredictObservableDraws {
            name: var.name.clone(),
            obs_indices,
            draws: aligned_draws,
        });
    }

    Ok(out)
}

/// Puts the rows of an `ordered` parameter that were drawn for new groups in order.
///
/// # Errors
/// A row is part of a fitted draw, whose order the new elements would break, or its prior does
/// not allow it to be sorted (see [`is_exchangeable`]).
fn order_new_rows(
    values: &mut [f64],
    fitted: &[bool],
    row_len: usize,
    sortable: bool,
) -> Result<(), String> {
    let row_len = row_len.max(1);
    for (row, fitted) in values.chunks_mut(row_len).zip(fitted.chunks(row_len)) {
        if fitted.iter().all(|&f| f) {
            continue;
        }
        if fitted.iter().any(|&f| f) {
            return Err("an `ordered` vector cannot get longer after the fit".to_owned());
        }
        if sortable {
            row.sort_by(f64::total_cmp);
        } else if row.windows(2).any(|w| w[0] >= w[1]) {
            return Err(
                "its `ordered` prior is not the same for every element, so its draws cannot be \
                 sorted"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

struct ResolvedPredictDims {
    dim_sizes: BTreeMap<DimId, usize>,
    seen_dim_sizes: BTreeMap<DimId, usize>,
    n_seen_groups: usize,
    n_unseen_groups_drawn: usize,
}

#[allow(clippy::too_many_lines)]
fn resolve_predict_dims(
    model: &Model,
    fit: &NumFit,
    newdata: &PredictData,
) -> Result<ResolvedPredictDims, String> {
    let mut seen_dim_sizes = BTreeMap::new();
    for dim in &model.dims {
        let seen = match &dim.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => fit
                .dim_sizes
                .get(name)
                .or_else(|| fit.dim_sizes.get(&dim.name))
                .copied()
                .ok_or_else(|| format!("NumFit missing training size for dimension `{name}`"))?,
        };
        seen_dim_sizes.insert(dim.id, seen);
    }

    // Track index ranges referenced by `index[TargetDim]` data variables.
    let mut min_needed_by_dim: BTreeMap<DimId, usize> = BTreeMap::new();
    let mut seen_groups: BTreeSet<(DimId, usize)> = BTreeSet::new();
    let mut unseen_groups: BTreeSet<(DimId, usize)> = BTreeSet::new();
    let mut indexed_dims: BTreeSet<DimId> = BTreeSet::new();

    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Dtype::Index(target_dim) = var.ty.dtype else {
            continue;
        };
        let Some(indices) = newdata.ints.get(&var.name) else {
            continue;
        };
        let seen_size = seen_dim_sizes.get(&target_dim).copied().unwrap_or(0);
        let target_name = model.dim(target_dim).map_or("?", |d| d.name.as_str());
        indexed_dims.insert(target_dim);

        for &raw in indices {
            if raw < 0 {
                return Err(format!(
                    "negative index {raw} for `{}` targeting dimension `{target_name}`",
                    var.name
                ));
            }
            let idx = usize::try_from(raw)
                .map_err(|_| format!("index overflow for `{}`: {raw}", var.name))?;
            if idx >= seen_size {
                if !newdata.allow_new_levels {
                    return Err(format!(
                        "unseen group index {idx} for dimension `{target_name}` (seen count {seen_size}); {ALLOW_NEW_LEVELS_HINT}"
                    ));
                }
                unseen_groups.insert((target_dim, idx));
            } else {
                seen_groups.insert((target_dim, idx));
            }
            let entry = min_needed_by_dim.entry(target_dim).or_insert(0);
            *entry = (*entry).max(idx + 1);
        }
    }

    // Infer observation/plate dims from supplied 1D arrays if omitted from `newdata.dims`.
    let mut inferred_by_dim: BTreeMap<DimId, usize> = BTreeMap::new();
    for var in &model.vars {
        if var.kind != VarKind::Data || var.ty.dims.len() != 1 {
            continue;
        }
        let dim_id = var.ty.dims[0];
        let len = match var.ty.dtype {
            Dtype::Index(_) | Dtype::Int => newdata.ints.get(&var.name).map(Vec::len),
            Dtype::Bool => newdata
                .ints
                .get(&var.name)
                .map(Vec::len)
                .or_else(|| newdata.reals.get(&var.name).map(Vec::len)),
            Dtype::Real => newdata.reals.get(&var.name).map(Vec::len),
        };
        if let Some(n) = len {
            inferred_by_dim.entry(dim_id).or_insert(n);
        }
    }

    let mut dim_sizes = BTreeMap::new();
    let mut extra_seen = 0usize;
    let mut extra_unseen = 0usize;
    for dim in &model.dims {
        let seen = seen_dim_sizes[&dim.id];
        let needed = min_needed_by_dim.get(&dim.id).copied().unwrap_or(0);
        let eff = match &dim.size {
            Size::Static(n) => {
                if needed > *n {
                    return Err(format!(
                        "index {} out of bounds for static dimension `{}` (size {n})",
                        needed - 1,
                        dim.name
                    ));
                }
                *n
            }
            Size::Dynamic(name) => {
                let explicit = newdata
                    .dims
                    .get(name)
                    .or_else(|| newdata.dims.get(&dim.name))
                    .copied();
                if let Some(n) = explicit {
                    if needed > n {
                        return Err(format!(
                            "index {} out of bounds for dimension `{}` (declared size `dims.{}` = {n} in newdata)",
                            needed - 1,
                            dim.name,
                            dim.name
                        ));
                    }
                    if n > seen && !newdata.allow_new_levels && indexed_dims.contains(&dim.id) {
                        return Err(format!(
                            "dimension `{}` expanded from {seen} to {n}; {ALLOW_NEW_LEVELS_HINT}",
                            dim.name
                        ));
                    }
                    n
                } else if indexed_dims.contains(&dim.id) {
                    seen.max(needed)
                } else if let Some(&inf) = inferred_by_dim.get(&dim.id) {
                    inf
                } else {
                    seen
                }
            }
        };
        if eff > seen && !indexed_dims.contains(&dim.id) {
            if !newdata.allow_new_levels
                && model.factors.iter().any(|f| {
                    matches!(
                        f.kind,
                        FactorKind::Dist {
                            role: FactorRole::Latent,
                            ..
                        }
                    ) && f.plates.contains(&dim.id)
                })
            {
                return Err(format!(
                    "dimension `{}` expanded from {seen} to {eff}; {ALLOW_NEW_LEVELS_HINT}",
                    dim.name
                ));
            }
            extra_seen += seen;
            extra_unseen += eff - seen;
        }
        dim_sizes.insert(dim.id, eff);
    }

    Ok(ResolvedPredictDims {
        dim_sizes,
        seen_dim_sizes,
        n_seen_groups: seen_groups.len() + extra_seen,
        n_unseen_groups_drawn: unseen_groups.len() + extra_unseen,
    })
}

fn summarize_predictions(draws: &[Vec<f64>], n_obs: usize) -> Vec<PredictObsSummary> {
    let mut col = Vec::with_capacity(draws.len());
    let mut out = Vec::with_capacity(n_obs);
    for obs_index in 0..n_obs {
        col.clear();
        for row in draws {
            if let Some(&v) = row.get(obs_index) {
                col.push(v);
            }
        }
        let (mean, sd) = mean_and_sd(&col);
        col.sort_by(f64::total_cmp);
        out.push(PredictObsSummary {
            obs_index,
            mean,
            sd,
            q05: quantile_sorted(&col, 0.05),
            q50: quantile_sorted(&col, 0.50),
            q95: quantile_sorted(&col, 0.95),
        });
    }
    out
}

/// Column layout of [`NumFit::draws`]: maps a flat row back to named model tensors.
pub(crate) struct DrawColumns {
    columns: Vec<(String, usize)>,
    finite: BTreeSet<String>,
}

impl DrawColumns {
    /// Parses `name` / `name[k]` headers; `model` tells which variables are discrete.
    pub(crate) fn new(model: &Model, names: &[String]) -> Self {
        let columns = names
            .iter()
            .map(|name| {
                name.strip_suffix(']')
                    .and_then(|head| head.rsplit_once('['))
                    .and_then(|(base, idx)| Some((base.to_owned(), idx.parse().ok()?)))
                    .unwrap_or_else(|| (name.clone(), 0))
            })
            .collect();
        let finite = model
            .vars
            .iter()
            .filter(|v| matches!(v.ty.support, Support::Finite(_)))
            .map(|v| v.name.clone())
            .collect();
        Self { columns, finite }
    }

    /// Unpacks one draw into constrained parameters, with finite-support latents
    /// (e.g. HMM states) in [`ParamEnv::discrete`] as the evaluators require.
    pub(crate) fn unpack(&self, row: &[f64]) -> ParamEnv {
        let mut env = ParamEnv::new();
        for ((name, idx), &val) in self.columns.iter().zip(row) {
            if self.finite.contains(name) {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let state = val.round() as usize;
                store(env.discrete.entry(name.clone()).or_default(), *idx, state);
            } else {
                store(env.reals.entry(name.clone()).or_default(), *idx, val);
            }
        }
        env
    }
}

fn store<T: Default + Clone>(buf: &mut Vec<T>, idx: usize, val: T) {
    if buf.len() <= idx {
        buf.resize(idx + 1, T::default());
    }
    buf[idx] = val;
}

// ---------------------------------------------------------------------------
// JSON & shape helpers
// ---------------------------------------------------------------------------

fn is_int_like_var(model: &Model, name: &str) -> bool {
    model
        .var_by_name(name)
        .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)))
}

fn is_dynamic_dim_name(model: &Model, name: &str) -> bool {
    model.dims.iter().any(|d| match &d.size {
        Size::Dynamic(dyn_name) => dyn_name == name || d.name == name,
        Size::Static(_) => false,
    })
}

fn static_dim_size(model: &Model, name: &str) -> Option<usize> {
    model.dims.iter().find_map(|d| match d.size {
        Size::Static(n) if d.name == name => Some(n),
        _ => None,
    })
}

fn is_const_unit_or_zero(model: &Model, id: ExprId, expected_one: bool) -> bool {
    let Some(node) = model.exprs.get(id) else {
        return false;
    };
    let expected_f = if expected_one { 1.0 } else { 0.0 };
    let expected_i = i64::from(expected_one);
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } if dims.is_empty() => (*v - expected_f).abs() == 0.0,
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } if dims.is_empty() => *v == expected_i,
        _ => false,
    }
}

fn extract_dim_size_id(model: &Model, id: ExprId) -> Option<DimId> {
    let ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    } = &model.exprs.get(id)?.kind
    else {
        return None;
    };
    let [dim_id] = dims.as_slice() else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::Fill { value },
        dims: fill_dims,
    } = &model.exprs.get(*arg)?.kind
    else {
        return None;
    };
    let is_one = matches!(value, Literal::Real(v) if (*v - 1.0).abs() == 0.0)
        || matches!(value, Literal::Int(1));
    (is_one && fill_dims.as_slice() == [*dim_id]).then_some(*dim_id)
}

/// Extracts zero-parameter, plate-free `sum(ones(D1)) == sum(ones(D2))` dimension-equality
/// guards attached to `model` (e.g. from unified `data` dimensions in imported Stan models).
fn dim_equality_guards(model: &Model) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for factor in &model.factors {
        if !factor.plates.is_empty() {
            continue;
        }
        let FactorKind::Potential { expr, scope, .. } = &factor.kind else {
            continue;
        };
        if !scope.is_empty() {
            continue;
        }
        let Some(ExprKind::Map {
            op: MapOp::Log,
            args: log_args,
        }) = model.exprs.get(*expr).map(|n| &n.kind)
        else {
            continue;
        };
        let [sel_id] = log_args.as_slice() else {
            continue;
        };
        let Some(ExprKind::Map {
            op: MapOp::Select,
            args: sel_args,
        }) = model.exprs.get(*sel_id).map(|n| &n.kind)
        else {
            continue;
        };
        let [cond_id, one_id, zero_id] = sel_args.as_slice() else {
            continue;
        };
        if !is_const_unit_or_zero(model, *one_id, true)
            || !is_const_unit_or_zero(model, *zero_id, false)
        {
            continue;
        }
        let Some(ExprKind::Map {
            op: MapOp::Eq,
            args: eq_args,
        }) = model.exprs.get(*cond_id).map(|n| &n.kind)
        else {
            continue;
        };
        let [lhs_id, rhs_id] = eq_args.as_slice() else {
            continue;
        };
        let (Some(d1), Some(d2)) = (
            extract_dim_size_id(model, *lhs_id),
            extract_dim_size_id(model, *rhs_id),
        ) else {
            continue;
        };
        if let (Some(dim1), Some(dim2)) = (model.dim(d1), model.dim(d2))
            && dim1.name != dim2.name
        {
            pairs.push((dim1.name.clone(), dim2.name.clone()));
        }
    }
    pairs
}

fn json_as_usize(val: &Value, ctx: &str) -> Result<usize, String> {
    let raw = val
        .as_u64()
        .ok_or_else(|| format!("expected non-negative integer for `{ctx}`, got {val}"))?;
    usize::try_from(raw).map_err(|_| format!("integer overflow for `{ctx}`: {raw}"))
}

fn json_as_f64(val: &Value, ctx: &str) -> Result<f64, String> {
    let f = val
        .as_f64()
        .ok_or_else(|| format!("expected number for `{ctx}`, got {val}"))?;
    if !f.is_finite() {
        return Err(format!("non-finite number for `{ctx}`"));
    }
    Ok(f)
}

/// Whether a reconstructed draw variable belongs in public [`NumFit`] draws and summaries.
///
/// Keeps constrained model parameters, parameter-dependent deterministics (`Stage >= Param`),
/// and user `emit` quantities, while filtering out Pass 5 internal non-centering auxiliaries
/// (not declared in `model`) and constant `Stage::Static`/`Stage::Data` deterministics.
#[must_use]
pub fn is_public_fit_quantity(model: &Model, name: &str) -> bool {
    if model.emits.iter().any(|e| e.name == name) {
        return true;
    }
    match model.var_by_name(name) {
        Some(var) => match var.kind {
            VarKind::Param => true,
            VarKind::Deterministic => var.ty.stage >= Stage::Param,
            VarKind::Data | VarKind::Local => false,
        },
        None => false,
    }
}

/// Recursively flattens a JSON array of finite numbers in row-major order, verifying that
/// every subtree has identical nesting depth and rectangular shape.
///
/// Returns `(flat_values, verified_shape)`.
///
/// # Errors
/// Returns an error string if `val` is not an array, contains non-numeric / non-finite leaves,
/// mixes scalars and nested arrays, has inconsistent nesting depth across subtrees, or is ragged.
pub fn parse_json_tensor_f64(val: &Value, ctx: &str) -> Result<(Vec<f64>, Vec<usize>), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected array for `{ctx}`, got {val}"))?;
    let mut out = Vec::with_capacity(arr.len());
    let shape = parse_json_tensor_recursive(arr, ctx, &mut out, &json_as_f64)?;
    Ok((out, shape))
}

/// Recursively flattens a JSON array of integers in row-major order, verifying that
/// every subtree has identical nesting depth and rectangular shape.
///
/// Returns `(flat_values, verified_shape)`.
///
/// # Errors
/// Returns an error string if `val` is not an array, contains non-integer leaves,
/// mixes scalars and nested arrays, has inconsistent nesting depth across subtrees, or is ragged.
pub fn parse_json_tensor_i64(val: &Value, ctx: &str) -> Result<(Vec<i64>, Vec<usize>), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected array for `{ctx}`, got {val}"))?;
    let mut out = Vec::with_capacity(arr.len());
    let shape = parse_json_tensor_recursive(arr, ctx, &mut out, &|item, path| {
        item.as_i64()
            .ok_or_else(|| format!("expected integer for `{path}`, got {item}"))
    })?;
    Ok((out, shape))
}

/// Validates a parsed JSON tensor's verified rectangular `actual_shape` against `var_name`'s
/// declared dimensions in `model` and bound/inferred `dim_sizes`, recording newly inferred
/// dynamic dimension sizes into `dim_sizes` so subsequent variables are checked for
/// cross-variable shape consistency.
///
/// Accepts either:
/// - a flat row-major 1D array (`actual_shape.len() == 1`) whose length matches the product of
///   declared dimensions whenever all declared dimensions are bound, OR
/// - a nested multi-dimensional array whose rank equals the declared rank and whose every axis
///   matches its declared dimension size (including matching repeated `DimId` axes).
///
/// # Errors
/// Returns an error naming expected vs actual shape when rank or axis sizes disagree.
pub fn validate_json_tensor_shape(
    model: &Model,
    var_name: &str,
    actual_shape: &[usize],
    dim_sizes: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let Some(var) = model.var_by_name(var_name) else {
        return Ok(());
    };
    let declared_rank = var.ty.dims.len();

    let expected_dims: Vec<(String, Option<usize>)> = var
        .ty
        .dims
        .iter()
        .map(|&did| match model.dim(did) {
            Some(d) => match &d.size {
                Size::Static(n) => (d.name.clone(), Some(*n)),
                Size::Dynamic(dyn_name) => {
                    let size = dim_sizes
                        .get(dyn_name)
                        .or_else(|| dim_sizes.get(&d.name))
                        .copied();
                    (d.name.clone(), size)
                }
            },
            None => (format!("{did:?}"), None),
        })
        .collect();

    let format_expected = || -> String {
        let parts: Vec<String> = expected_dims
            .iter()
            .map(|(name, size)| size.map_or_else(|| name.clone(), |n| format!("{name}={n}")))
            .collect();
        format!("[{}]", parts.join(", "))
    };

    if actual_shape.len() == 1 {
        if expected_dims.iter().all(|(_, sz)| sz.is_some()) {
            let expected_total = expected_dims
                .iter()
                .filter_map(|(_, sz)| *sz)
                .try_fold(1usize, usize::checked_mul)
                .ok_or_else(|| format!("declared size overflow for `{var_name}`"))?;
            if actual_shape[0] != expected_total {
                return Err(format!(
                    "data `{var_name}` expected {expected_total} elements for shape {}, got {}",
                    format_expected(),
                    actual_shape[0]
                ));
            }
        } else {
            infer_single_unknown_flat_dim(
                model,
                var_name,
                &var.ty.dims,
                &expected_dims,
                actual_shape[0],
                &format_expected,
                dim_sizes,
            )?;
        }
        return Ok(());
    }

    if actual_shape.len() != declared_rank {
        return Err(format!(
            "nested array for `{var_name}` has rank {} (shape {actual_shape:?}), expected rank {declared_rank} (shape {}) or a flat row-major 1D array",
            actual_shape.len(),
            format_expected()
        ));
    }

    let mut seen_dim_lengths: BTreeMap<DimId, (usize, usize)> = BTreeMap::new();
    for (axis, (&dim_id, (&actual_len, (dim_name, expected_len)))) in var
        .ty
        .dims
        .iter()
        .zip(actual_shape.iter().zip(&expected_dims))
        .enumerate()
    {
        if let Some(exp) = expected_len
            && actual_len != *exp
        {
            return Err(format!(
                "nested array for `{var_name}` has shape {actual_shape:?}, expected shape {} (axis {axis} `{dim_name}` has length {actual_len}, expected {exp}); pass a matching nested array or a flat row-major 1D array",
                format_expected()
            ));
        }
        if let Some(&(prev_axis, prev_len)) = seen_dim_lengths.get(&dim_id) {
            if prev_len != actual_len {
                return Err(format!(
                    "nested array for `{var_name}` has shape {actual_shape:?}, but axes {prev_axis} and {axis} share dimension `{dim_name}` ({prev_len} != {actual_len}); pass a matching nested array or a flat row-major 1D array"
                ));
            }
        } else {
            seen_dim_lengths.insert(dim_id, (axis, actual_len));
        }
    }

    // Record newly inferred dynamic dimensions from this validated nested tensor so
    // subsequent variables sharing those dimensions cannot silently disagree.
    for (&dim_id, &actual_len) in var.ty.dims.iter().zip(actual_shape) {
        if let Some(d) = model.dim(dim_id)
            && let Size::Dynamic(dyn_name) = &d.size
        {
            dim_sizes.entry(dyn_name.clone()).or_insert(actual_len);
            dim_sizes.entry(d.name.clone()).or_insert(actual_len);
        }
    }

    Ok(())
}

fn infer_single_unknown_flat_dim(
    model: &Model,
    var_name: &str,
    dims: &[DimId],
    expected_dims: &[(String, Option<usize>)],
    flat_len: usize,
    format_expected: &dyn Fn() -> String,
    dim_sizes: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let mut known_prod = 1usize;
    let mut unknown_dim: Option<(DimId, usize)> = None;
    for (&dim_id, (_, sz)) in dims.iter().zip(expected_dims) {
        if let Some(n) = sz {
            known_prod = known_prod.saturating_mul(*n);
        } else {
            match unknown_dim {
                None => unknown_dim = Some((dim_id, 1)),
                Some((prev, ref mut count)) if prev == dim_id => *count += 1,
                Some(_) => return Ok(()),
            }
        }
    }
    if known_prod > 0
        && let Some((dim_id, 1)) = unknown_dim
        && let Some(d) = model.dim(dim_id)
        && let Size::Dynamic(dyn_name) = &d.size
    {
        if !flat_len.is_multiple_of(known_prod) {
            return Err(format!(
                "data `{var_name}` flat array has {flat_len} elements, not divisible by known dimensions product {known_prod} for shape {}",
                format_expected()
            ));
        }
        let inferred = flat_len / known_prod;
        dim_sizes.insert(dyn_name.clone(), inferred);
        dim_sizes.insert(d.name.clone(), inferred);
    }
    Ok(())
}

/// Parses a JSON string into [`BoundData`] matching the declarations in `model`, enforcing
/// rectangular nested array shapes and cross-variable dimension consistency.
///
/// # Errors
/// Returns an error if the JSON is malformed, not an object, or any field has an invalid type,
/// non-finite number, ragged array, or shape mismatch against `model`.
pub fn parse_bound_data_str(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let val: Value =
        serde_json::from_str(data_json).map_err(|e| format!("invalid data JSON: {e}"))?;
    parse_bound_data_value(&val, model)
}

/// Parses an in-memory JSON value into [`BoundData`] matching the declarations in `model`.
///
/// Shared across CLI, MCP, and Python/R bindings so all frontends enforce identical nested
/// array validation, dynamic dimension inference, and boolean/integer/real typing.
///
/// # Errors
/// Returns an error if `val` is not a JSON object or any field has an invalid type,
/// non-finite value, ragged shape, or dimension mismatch against `model`.
pub fn parse_bound_data_value(val: &Value, model: &Model) -> Result<BoundData, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON data root must be an object".to_owned())?;

    let mut bound = BoundData::new();
    parse_explicit_dim_scalars(obj, model, &mut bound.dim_sizes)?;

    let mut effective_dims = bound.dim_sizes.clone();

    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        let is_bool = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Bool));
        let is_int_like = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_) | Dtype::Bool));
        match item {
            Value::Array(_) => {
                if is_bool {
                    let (ints, shape) = parse_json_tensor_bool_or_i64(item, key)?;
                    validate_json_tensor_shape(model, key, &shape, &mut effective_dims)?;
                    bound.ints.insert(key.clone(), ints);
                } else if is_int_like {
                    let (ints, shape) = parse_json_tensor_i64(item, key)?;
                    validate_json_tensor_shape(model, key, &shape, &mut effective_dims)?;
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let (reals, shape) = parse_json_tensor_f64(item, key)?;
                    validate_json_tensor_shape(model, key, &shape, &mut effective_dims)?;
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if (is_dynamic_dim_name(model, key) || static_dim_size(model, key).is_some())
                    && model.var_by_name(key).is_none()
                {
                    continue;
                }
                if is_int_like {
                    let v = item
                        .as_i64()
                        .ok_or_else(|| format!("expected integer for `{key}`, got {item}"))?;
                    bound.ints.insert(key.clone(), vec![v]);
                } else {
                    let v = json_as_f64(item, key)?;
                    bound.reals.insert(key.clone(), vec![v]);
                }
            }
            Value::Bool(b) if is_int_like => {
                bound.ints.insert(key.clone(), vec![i64::from(*b)]);
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for key `{key}`: expected number or array, got {other}"
                ));
            }
        }
    }

    propagate_dim_equality_guards(model, &mut effective_dims)?;
    bound.dim_sizes = effective_dims;
    Ok(bound)
}

/// Validates and binds explicit `"dims"` entries and top-level dimension scalars before
/// tensor-shape validation so static specializations and cross-key conflicts fail fast.
fn parse_explicit_dim_scalars(
    obj: &serde_json::Map<String, Value>,
    model: &Model,
    dim_sizes: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
        for (name, size_val) in dims_obj {
            let size = json_as_usize(size_val, &format!("dims.{name}"))?;
            if let Some(expected) = static_dim_size(model, name) {
                if size != expected {
                    return Err(format!(
                        "static dimension `{name}` has fixed size {expected}, but JSON `dims.{name}` supplied {size}"
                    ));
                }
                continue;
            }
            dim_sizes.insert(name.clone(), size);
        }
    }
    for (key, item) in obj {
        if key == "dims" || !item.is_number() || model.var_by_name(key).is_some() {
            continue;
        }
        if let Some(expected) = static_dim_size(model, key) {
            let size = json_as_usize(item, key)?;
            if size != expected {
                return Err(format!(
                    "static dimension `{key}` has fixed size {expected}, but JSON `{key}` supplied {size}"
                ));
            }
            continue;
        }
        if is_dynamic_dim_name(model, key) {
            let size = json_as_usize(item, key)?;
            if let Some(&prev) = dim_sizes.get(key)
                && prev != size
            {
                return Err(format!(
                    "dimension `{key}` conflict: JSON `dims.{key}` = {prev}, but top-level `{key}` = {size}"
                ));
            }
            dim_sizes.insert(key.clone(), size);
        }
    }
    Ok(())
}

/// Validates and propagates zero-parameter `sum(ones(D1)) == sum(ones(D2))` dim guards so
/// conflicting unified data dimensions fail immediately at bind time.
fn propagate_dim_equality_guards(
    model: &Model,
    effective_dims: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let eq_guards = dim_equality_guards(model);
    if eq_guards.is_empty() {
        return Ok(());
    }
    for _ in 0..=eq_guards.len() {
        let mut changed = false;
        for (d1, d2) in &eq_guards {
            let s1 = effective_dims
                .get(d1)
                .copied()
                .or_else(|| static_dim_size(model, d1));
            let s2 = effective_dims
                .get(d2)
                .copied()
                .or_else(|| static_dim_size(model, d2));
            match (s1, s2) {
                (Some(a), Some(b)) if a != b => {
                    return Err(format!(
                        "dimension `{d1}` ({a}) must equal dimension `{d2}` ({b})"
                    ));
                }
                (Some(a), None) if is_dynamic_dim_name(model, d2) => {
                    effective_dims.insert(d2.clone(), a);
                    changed = true;
                }
                (None, Some(b)) if is_dynamic_dim_name(model, d1) => {
                    effective_dims.insert(d1.clone(), b);
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    Ok(())
}

fn parse_json_tensor_bool_or_i64(val: &Value, ctx: &str) -> Result<(Vec<i64>, Vec<usize>), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected array for `{ctx}`, got {val}"))?;
    let mut out = Vec::with_capacity(arr.len());
    let shape = parse_json_tensor_recursive(arr, ctx, &mut out, &|item, path| {
        if let Some(b) = item.as_bool() {
            Ok(i64::from(b))
        } else if let Some(n) = item.as_i64() {
            Ok(n)
        } else {
            Err(format!(
                "expected boolean or integer for `{path}`, got {item}"
            ))
        }
    })?;
    Ok((out, shape))
}

fn parse_json_tensor_recursive<T, F>(
    arr: &[Value],
    ctx: &str,
    out: &mut Vec<T>,
    parse_leaf: &F,
) -> Result<Vec<usize>, String>
where
    F: Fn(&Value, &str) -> Result<T, String>,
{
    let Some(first) = arr.first() else {
        return Ok(vec![0]);
    };
    if let Some(first_sub) = first.as_array() {
        let first_shape =
            parse_json_tensor_recursive(first_sub, &format!("{ctx}[0]"), out, parse_leaf)?;
        for (i, item) in arr.iter().enumerate().skip(1) {
            let sub = item.as_array().ok_or_else(|| {
                format!(
                    "mixed nested array and scalar at `{ctx}[{i}]`; pass a rectangular nested array or a flat row-major 1D array"
                )
            })?;
            let sub_shape =
                parse_json_tensor_recursive(sub, &format!("{ctx}[{i}]"), out, parse_leaf)?;
            if sub_shape.len() != first_shape.len() {
                return Err(format!(
                    "mixed nesting depth in `{ctx}`: element 0 has shape {first_shape:?}, element {i} has shape {sub_shape:?}; pass a rectangular nested array or a flat row-major 1D array"
                ));
            }
            if sub_shape != first_shape {
                return Err(format!(
                    "ragged nested array in `{ctx}`: element 0 has shape {first_shape:?}, element {i} has shape {sub_shape:?}; pass a rectangular nested array or a flat row-major 1D array"
                ));
            }
        }
        let mut shape = Vec::with_capacity(1 + first_shape.len());
        shape.push(arr.len());
        shape.extend(first_shape);
        return Ok(shape);
    }

    for (i, item) in arr.iter().enumerate() {
        if item.is_array() {
            return Err(format!(
                "mixed scalar and nested array at `{ctx}[{i}]`; pass a rectangular nested array or a flat row-major 1D array"
            ));
        }
        out.push(parse_leaf(item, &format!("{ctx}[{i}]"))?);
    }
    Ok(vec![arr.len()])
}

fn bind_predict_data_var(
    var: &VarDecl,
    data: &PredictData,
    shape: Vec<usize>,
    expected: usize,
) -> Result<Tensor, String> {
    match var.ty.dtype {
        Dtype::Index(_) | Dtype::Int => {
            let raw = data
                .ints
                .get(&var.name)
                .ok_or_else(|| format!("missing integer/index data `{}`", var.name))?;
            if raw.len() != expected {
                return Err(format!(
                    "data `{}` expected {expected} elements, got {}",
                    var.name,
                    raw.len()
                ));
            }
            Ok(Tensor::from_i64(var.ty.dims.clone(), shape, raw))
        }
        Dtype::Bool => {
            let bools: Vec<bool> = if let Some(raw_i) = data.ints.get(&var.name) {
                if raw_i.len() != expected {
                    return Err(format!(
                        "data `{}` expected {expected} elements, got {}",
                        var.name,
                        raw_i.len()
                    ));
                }
                raw_i.iter().map(|&v| v != 0).collect()
            } else if let Some(raw_f) = data.reals.get(&var.name) {
                if raw_f.len() != expected {
                    return Err(format!(
                        "data `{}` expected {expected} elements, got {}",
                        var.name,
                        raw_f.len()
                    ));
                }
                raw_f.iter().map(|&v| v != 0.0).collect()
            } else {
                return Err(format!("missing boolean data `{}`", var.name));
            };
            Ok(Tensor {
                dims: var.ty.dims.clone(),
                shape,
                data: bools.into_iter().map(Scalar::Bool).collect(),
            })
        }
        Dtype::Real => {
            let raw = data
                .reals
                .get(&var.name)
                .ok_or_else(|| format!("missing real data `{}`", var.name))?;
            if raw.len() != expected {
                return Err(format!(
                    "data `{}` expected {expected} elements, got {}",
                    var.name,
                    raw.len()
                ));
            }
            Ok(Tensor::from_f64(var.ty.dims.clone(), shape, raw))
        }
    }
}

fn safe_logit(prob: f64) -> f64 {
    let clamped = prob.clamp(1e-12, 1.0 - 1e-12);
    (clamped / (1.0 - clamped)).ln()
}

fn scalar_tensor_arg(
    family: DistFamily,
    args: &[Tensor],
    index: usize,
    site: SourceSpan,
) -> Result<f64, String> {
    args.get(index)
        .ok_or_else(|| format!("missing arg {index} for {}", family.as_str()))?
        .to_scalar(site)
        .and_then(|s| s.as_f64(site))
        .map_err(outcome_to_string)
}

fn eval_dist_linpred(
    family: DistFamily,
    args: &[Tensor],
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    let sarg = |idx: usize| scalar_tensor_arg(family, args, idx, site);
    match family {
        DistFamily::BernoulliLogit
        | DistFamily::PoissonLog
        | DistFamily::NegBinomial2Log
        | DistFamily::Normal
        | DistFamily::LogNormal
        | DistFamily::Cauchy
        | DistFamily::Laplace
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::SkewNormal
        | DistFamily::OrderedLogistic
        | DistFamily::OrderedProbit
        | DistFamily::OrderedSratio
        | DistFamily::OrderedCratio
        | DistFamily::OrderedAcat => Ok(vec![sarg(0)?]),
        DistFamily::BinomialLogit | DistFamily::StudentT => Ok(vec![sarg(1)?]),
        DistFamily::Bernoulli | DistFamily::BetaProportion => Ok(vec![safe_logit(sarg(0)?)]),
        DistFamily::Binomial => Ok(vec![safe_logit(sarg(1)?)]),
        DistFamily::Poisson | DistFamily::NegBinomial2 => Ok(vec![sarg(0)?.max(1e-300).ln()]),
        DistFamily::ZeroInflatedPoisson
        | DistFamily::ZeroInflatedNegBinomial
        | DistFamily::HurdlePoisson
        | DistFamily::HurdleNegBinomial => Ok(vec![sarg(1)?.max(1e-300).ln()]),
        DistFamily::Exponential => Ok(vec![-sarg(0)?.max(1e-300).ln()]),
        DistFamily::Gamma => Ok(vec![sarg(0)?.max(1e-300).ln() - sarg(1)?.max(1e-300).ln()]),
        DistFamily::Beta => {
            let alpha = sarg(0)?;
            let beta = sarg(1)?;
            Ok(vec![safe_logit(alpha / (alpha + beta))])
        }
        DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec => {
            mv_location(args, site)
        }
        DistFamily::MvStudentT | DistFamily::MvStudentTChol => mv_location(&args[1..], site),
        other => Err(format!(
            "linpred does not yet support distribution {}",
            other.as_str()
        )),
    }
}

fn eval_dist_epred(
    family: DistFamily,
    args: &[Tensor],
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    let sarg = |idx: usize| scalar_tensor_arg(family, args, idx, site);
    match family {
        DistFamily::BernoulliLogit => Ok(vec![sigmoid(sarg(0)?)]),
        DistFamily::Bernoulli
        | DistFamily::Poisson
        | DistFamily::NegBinomial2
        | DistFamily::Normal
        | DistFamily::Laplace
        | DistFamily::Logistic
        | DistFamily::BetaProportion => Ok(vec![sarg(0)?]),
        DistFamily::Gumbel => Ok(vec![sarg(0)? + std::f64::consts::EULER_GAMMA * sarg(1)?]),
        DistFamily::ZeroInflatedPoisson | DistFamily::ZeroInflatedNegBinomial => {
            Ok(vec![(1.0 - sarg(0)?) * sarg(1)?])
        }
        DistFamily::HurdlePoisson => {
            let theta = sarg(0)?;
            let lambda = sarg(1)?;
            let one_minus_p0 = -(-lambda).exp_m1();
            let cond_mean = if one_minus_p0 == 0.0 {
                1.0
            } else {
                lambda / one_minus_p0
            };
            Ok(vec![(1.0 - theta) * cond_mean])
        }
        DistFamily::HurdleNegBinomial => {
            let theta = sarg(0)?;
            let mu = sarg(1)?;
            let phi = sarg(2)?;
            // Overflow- and underflow-free `-ln p(0) = phi * ln(1 + mu / phi)`.
            // When `phi >> mu` (`mu / phi < 1e-16`), use the exact Poisson limit `neg_log_p0 = mu`
            // so `mu / phi` underflowing to `0.0` never causes `0 / 0 = NaN`.
            let neg_log_p0 = if mu <= phi {
                let r = mu / phi;
                if r < 1e-16 { mu } else { phi * r.ln_1p() }
            } else {
                phi * (mu.ln() - phi.ln() + (phi / mu).ln_1p())
            };
            let one_minus_p0 = -(-neg_log_p0).exp_m1();
            let cond_mean = if one_minus_p0 == 0.0 {
                1.0
            } else {
                mu / one_minus_p0
            };
            Ok(vec![(1.0 - theta) * cond_mean])
        }
        DistFamily::BinomialLogit => Ok(vec![sarg(0)? * sigmoid(sarg(1)?)]),
        DistFamily::Binomial => Ok(vec![sarg(0)? * sarg(1)?]),
        DistFamily::PoissonLog | DistFamily::NegBinomial2Log => Ok(vec![sarg(0)?.exp()]),
        DistFamily::StudentT => {
            let nu = sarg(0)?;
            if !(nu.is_finite() && nu > 1.0) {
                return Err(format!(
                    "epred for student_t is undefined when degrees of freedom nu <= 1 (got {nu})"
                ));
            }
            Ok(vec![sarg(1)?])
        }
        DistFamily::LogNormal => {
            let mu = sarg(0)?;
            let sigma = sarg(1)?;
            Ok(vec![(mu + 0.5 * sigma * sigma).exp()])
        }
        DistFamily::Beta => {
            let alpha = sarg(0)?;
            let beta = sarg(1)?;
            Ok(vec![alpha / (alpha + beta)])
        }
        DistFamily::Gamma => Ok(vec![sarg(0)? / sarg(1)?]),
        DistFamily::Exponential => Ok(vec![1.0 / sarg(0)?]),
        DistFamily::OrderedLogistic => {
            let eta = sarg(0)?;
            let cuts = args
                .get(1)
                .ok_or_else(|| "missing cutpoints arg for ordered_logistic".to_owned())?
                .to_f64_vec(site)
                .map_err(outcome_to_string)?;
            let expected: f64 = cuts.iter().map(|&cut| sigmoid(eta - cut)).sum();
            Ok(vec![expected])
        }
        DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec => {
            mv_location(args, site)
        }
        DistFamily::MvStudentT | DistFamily::MvStudentTChol => {
            let nu = sarg(0)?;
            if !(nu.is_finite() && nu > 1.0) {
                return Err(format!(
                    "epred for {} is undefined when degrees of freedom nu <= 1 (got {nu})",
                    family.as_str()
                ));
            }
            mv_location(&args[1..], site)
        }
        other => Err(format!(
            "epred does not yet support distribution {}",
            other.as_str()
        )),
    }
}

/// Location vector of a multivariate normal, broadcasting a scalar over the event size.
fn mv_location(args: &[Tensor], site: SourceSpan) -> Result<Vec<f64>, String> {
    let (Some(loc), Some(scale)) = (args.first(), args.get(1)) else {
        return Err("multivariate normal requires a location and a scale matrix".to_owned());
    };
    let mut mean = loc.to_f64_vec(site).map_err(outcome_to_string)?;
    if loc.is_scalar() {
        mean = vec![mean[0]; scale.shape.first().copied().unwrap_or(1)];
    }
    Ok(mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::similar_names)]
    fn hostile_gate_p2_epred_student_t_undefined_mean_and_hurdle_nb_underflow() {
        let s = |v: f64| Tensor::scalar(Scalar::Real(v));
        let vec_t = |xs: &[f64]| Tensor::from_f64(vec![DimId(0)], vec![xs.len()], xs);
        let eye2 = Tensor::from_f64(vec![DimId(0), DimId(1)], vec![2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let sp = SourceSpan::SYNTHETIC;

        // 1. StudentT / MvStudentT / MvStudentTChol must fail closed in `epred` when nu <= 1.0
        //    (undefined mean), while `linpred` still extracts location `mu` at nu = 0.5.
        for bad_nu in [1.0, 0.5, 0.0, -2.0, f64::NAN] {
            assert!(
                eval_dist_epred(DistFamily::StudentT, &[s(bad_nu), s(2.5), s(1.0)], sp).is_err(),
                "StudentT epred must fail for nu={bad_nu}"
            );
            for fam in [DistFamily::MvStudentT, DistFamily::MvStudentTChol] {
                assert!(
                    eval_dist_epred(fam, &[s(bad_nu), vec_t(&[1.0, -2.0]), eye2.clone()], sp)
                        .is_err(),
                    "{fam:?} epred must fail for nu={bad_nu}"
                );
            }
        }
        assert_eq!(
            eval_dist_linpred(DistFamily::StudentT, &[s(0.5), s(2.5), s(1.0)], sp).unwrap(),
            vec![2.5]
        );
        for fam in [DistFamily::MvStudentT, DistFamily::MvStudentTChol] {
            assert_eq!(
                eval_dist_linpred(fam, &[s(0.5), vec_t(&[1.0, -2.0]), eye2.clone()], sp).unwrap(),
                vec![1.0, -2.0]
            );
        }
        assert_eq!(
            eval_dist_epred(DistFamily::StudentT, &[s(1.5), s(2.5), s(1.0)], sp).unwrap(),
            vec![2.5]
        );
        assert_eq!(
            eval_dist_epred(
                DistFamily::MvStudentT,
                &[s(3.0), vec_t(&[1.0, -2.0]), eye2.clone()],
                sp
            )
            .unwrap(),
            vec![1.0, -2.0]
        );
        assert_eq!(
            eval_dist_epred(
                DistFamily::MvStudentTChol,
                &[s(3.0), vec_t(&[1.0, -2.0]), eye2],
                sp
            )
            .unwrap(),
            vec![1.0, -2.0]
        );

        // 2. HurdleNegBinomial with `phi >> mu` must not underflow `one_minus_p0` to `0/0 = NaN`.
        //    Exact Poisson hurdle limit when `phi -> +inf`: `(1 - theta) * mu / (1 - exp(-mu))`.
        let theta = 0.25;
        let expected_pois_1 = (1.0 - theta) * 1.0 / -(-1.0_f64).exp_m1();
        let epred_huge_phi = eval_dist_epred(
            DistFamily::HurdleNegBinomial,
            &[s(theta), s(1.0), s(1e308)],
            sp,
        )
        .unwrap()[0];
        assert!(
            epred_huge_phi.is_finite() && (epred_huge_phi - expected_pois_1).abs() < 1e-12,
            "HurdleNegBinomial(0.25, 1.0, 1e308) = {epred_huge_phi}, expected {expected_pois_1}"
        );

        let epred_tiny_mu = eval_dist_epred(
            DistFamily::HurdleNegBinomial,
            &[s(theta), s(1e-20), s(1e10)],
            sp,
        )
        .unwrap()[0];
        assert!(
            epred_tiny_mu.is_finite() && (epred_tiny_mu - (1.0 - theta)).abs() < 1e-12,
            "HurdleNegBinomial(0.25, 1e-20, 1e10) = {epred_tiny_mu}, expected {}",
            1.0 - theta
        );

        let epred_subnormal_mu = eval_dist_epred(
            DistFamily::HurdleNegBinomial,
            &[s(theta), s(1e-320), s(1.0)],
            sp,
        )
        .unwrap()[0];
        assert!(
            epred_subnormal_mu.is_finite() && (epred_subnormal_mu - (1.0 - theta)).abs() < 1e-12,
            "HurdleNegBinomial(0.25, 1e-320, 1.0) = {epred_subnormal_mu}"
        );

        let epred_huge_mu = eval_dist_epred(
            DistFamily::HurdleNegBinomial,
            &[s(theta), s(1e10), s(1e-5)],
            sp,
        )
        .unwrap()[0];
        assert!(
            epred_huge_mu.is_finite() && epred_huge_mu > 0.0,
            "HurdleNegBinomial(0.25, 1e10, 1e-5) = {epred_huge_mu}"
        );
    }
}
