//! Self-contained versioned `.numfit` artifact (`numfit/v1`) and out-of-sample
//! posterior predictive evaluation (including fresh draws for unseen `Set`-dim groups).

use crate::cascade::{SampleConfig, SampleOutput};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DistFamily, Dtype, ExprId, ExprKind, FactorKind, FactorRole, FaultKind, Literal,
    MapOp, Model, Outcome, Size, SourceSpan, VarDecl, VarId, VarKind,
};
use numenomics_ref::math::{cholesky_lower, log_sum_exp, sigmoid, softplus};
use numenomics_ref::tensor::{Scalar, Tensor, compute_strides, eval_contract, unflatten};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt;
use std::fs;
use std::path::Path;

/// Canonical schema version identifier stored in every `.numfit` JSON artifact.
pub const NUMFIT_SCHEMA_VERSION: &str = "numfit/v1";

/// Upper bound on total posterior draws accepted during `.numfit` validation.
pub const MAX_NUMFIT_DRAWS: usize = 1_000_000;

/// Upper bound on parameter/dimension sizes accepted during `.numfit` validation.
pub const MAX_NUMFIT_DIM: usize = 1_000_000;

/// Posterior summary and convergence diagnostics for one scalar parameter in a [`NumFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitParamSummary {
    /// Parameter name (constrained original model name where available).
    pub name: String,
    /// Posterior sample mean across all post-warmup draws.
    pub mean: f64,
    /// Sample standard deviation across all post-warmup draws.
    pub sd: f64,
    /// Posterior 5th percentile (linear interpolation, R type 7).
    pub q05: f64,
    /// Posterior median (50th percentile).
    pub q50: f64,
    /// Posterior 95th percentile (linear interpolation, R type 7).
    pub q95: f64,
    /// Rank-normalized split-`Rhat` across chains (`numenomics-diag`).
    pub rhat: f64,
    /// Rank-normalized bulk effective sample size (`numenomics-diag`).
    pub ess_bulk: f64,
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
    /// Total divergent NUTS transitions across all chains.
    pub divergences: usize,
    /// Number of Markov chains.
    pub chains: usize,
    /// Number of warmup iterations per chain.
    pub warmup: usize,
    /// Number of post-warmup production draws per chain.
    pub draws_per_chain: usize,
}

impl NumFit {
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
        let num_source = num_source.into();
        if num_source.trim().is_empty() {
            return Err("NumFit requires non-empty canonical `num_source`".to_owned());
        }
        let Some(first) = output.reconstructed_draws.first() else {
            return Err("SampleOutput contains zero reconstructed draws".to_owned());
        };

        let mut layout: Vec<(&str, usize)> = Vec::with_capacity(first.values.len());
        let mut param_names = Vec::new();
        for (name, vals) in &first.values {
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

        let name_to_col: BTreeMap<&str, usize> = param_names
            .iter()
            .enumerate()
            .map(|(idx, name)| (name.as_str(), idx))
            .collect();

        let mut summaries = Vec::with_capacity(output.summaries.len());
        let mut col_buf = Vec::with_capacity(draws.len());
        for s in &output.summaries {
            col_buf.clear();
            if let Some(&col) = name_to_col.get(s.name.as_str()) {
                for row in &draws {
                    col_buf.push(row[col]);
                }
            }
            let (q05, q50, q95) = if col_buf.is_empty() {
                (f64::NAN, f64::NAN, f64::NAN)
            } else {
                col_buf.sort_by(f64::total_cmp);
                (
                    sorted_quantile(&col_buf, 0.05),
                    sorted_quantile(&col_buf, 0.50),
                    sorted_quantile(&col_buf, 0.95),
                )
            };
            summaries.push(FitParamSummary {
                name: s.name.clone(),
                mean: s.mean,
                sd: s.sd,
                q05,
                q50,
                q95,
                rhat: s.rhat,
                ess_bulk: s.ess_bulk,
            });
        }

        Ok(Self {
            schema_version: NUMFIT_SCHEMA_VERSION.to_owned(),
            model_name: model_name.into(),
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
            divergences: output.divergences,
            chains: config.n_chains,
            warmup: config.n_warmup,
            draws_per_chain: config.n_draws,
        })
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
    /// # Errors
    /// Returns an error string if JSON parsing fails, `schema_version` does not match
    /// [`NUMFIT_SCHEMA_VERSION`], or draw row lengths do not match `param_names.len()`.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let fit: Self =
            serde_json::from_str(json).map_err(|e| format!("failed to parse NumFit JSON: {e}"))?;
        fit.validate()?;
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

/// Out-of-sample covariate/dimension input for [`predict_out_of_sample`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
    pub fn from_json_value(val: &Value, model: &Model) -> Result<Self, String> {
        let obj = val
            .as_object()
            .ok_or_else(|| "predict newdata JSON root must be an object".to_owned())?;
        let mut out = Self::new();

        if let Some(allow_val) = obj.get("allow_new_levels") {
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
        if let Some(reals_val) = obj.get("reals") {
            let reals_obj = reals_val
                .as_object()
                .ok_or_else(|| "JSON field `reals` must be an object".to_owned())?;
            for (k, v) in reals_obj {
                out.reals
                    .insert(k.clone(), json_as_f64_vec(v, &format!("reals.{k}"))?);
            }
        }
        if let Some(ints_val) = obj.get("ints") {
            let ints_obj = ints_val
                .as_object()
                .ok_or_else(|| "JSON field `ints` must be an object".to_owned())?;
            for (k, v) in ints_obj {
                out.ints
                    .insert(k.clone(), json_as_i64_vec(v, &format!("ints.{k}"))?);
            }
        }

        for (key, item) in obj {
            if matches!(key.as_str(), "dims" | "reals" | "ints" | "allow_new_levels") {
                continue;
            }
            match item {
                Value::Array(_) => {
                    if is_int_like_var(model, key) {
                        out.ints.insert(key.clone(), json_as_i64_vec(item, key)?);
                    } else {
                        out.reals.insert(key.clone(), json_as_f64_vec(item, key)?);
                    }
                }
                Value::Number(_) => {
                    if is_dynamic_dim_name(model, key) && model.var_by_name(key).is_none() {
                        out.dims.insert(key.clone(), json_as_usize(item, key)?);
                    } else if is_int_like_var(model, key) {
                        let v = item
                            .as_i64()
                            .ok_or_else(|| format!("expected integer for `{key}`, got {item}"))?;
                        out.ints.insert(key.clone(), vec![v]);
                    } else {
                        out.reals.insert(key.clone(), vec![json_as_f64(item, key)?]);
                    }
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

    let param_columns = parse_param_columns(&fit.param_names);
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
        let draw_map = unpack_draw_row(&param_columns, draw_row);

        let mut env = PredictEnv {
            model: &model,
            dim_sizes: &dim_sizes,
            vars: base_vars.clone(),
            plate_indices: BTreeMap::new(),
        };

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
            let Some(saved) = draw_map.get(&var.name) else {
                latent_bufs.insert(var.id, vec![0.0_f64; new_len]);
                seen_masks.insert(var.id, vec![false; new_len]);
                continue;
            };
            if new_shape == old_shape && saved.len() == new_len {
                env.vars.insert(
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
        refresh_deterministics(&model, &mut env);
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
            let shape = var_shape(&var.ty.dims, &dim_sizes);
            let var_strides = compute_strides(&shape);
            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
            let total = shape_len(&plate_shape);
            let plate_strides = compute_strides(&plate_shape);

            for flat in 0..total {
                let coords = unflatten(flat, &plate_strides, &plate_shape);
                env.plate_indices.clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices.insert(dim, coord);
                }
                let offset = resolve_target_offset(&model, *value, &mut env, &var_strides)?;
                let already_seen = seen_masks
                    .get(&vid)
                    .and_then(|m| m.get(offset))
                    .copied()
                    .unwrap_or(false);
                if already_seen {
                    continue;
                }
                let mut arg_tensors = Vec::with_capacity(args.len());
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }
                let sampled = sample_dist(*family, &arg_tensors, &mut rng, factor.span)?;
                if let Some(buf) = latent_bufs.get_mut(&vid) {
                    let end = offset + sampled.len();
                    if end > buf.len() {
                        return Err(format!(
                            "out-of-bounds latent write for `{}` ({end} > {})",
                            var.name,
                            buf.len()
                        ));
                    }
                    buf[offset..end].copy_from_slice(&sampled);
                }
                if let Some(mask) = seen_masks.get_mut(&vid) {
                    for slot in &mut mask[offset..offset + sampled.len()] {
                        *slot = true;
                    }
                }
            }
            env.plate_indices.clear();
            if let Some(buf) = latent_bufs.remove(&vid) {
                env.vars
                    .insert(vid, Tensor::from_f64(var.ty.dims.clone(), shape, &buf));
                seen_masks.remove(&vid);
                refresh_deterministics(&model, &mut env);
            }
        }

        // Evaluate all observed likelihoods forward to generate posterior predictive draws.
        refresh_deterministics(&model, &mut env);
        let mut y_draw = Vec::with_capacity(obs_total);
        for factor in &observed_factors {
            let FactorKind::Dist { family, args, .. } = &factor.kind else {
                continue;
            };
            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| dim_sizes[d]).collect();
            let total = shape_len(&plate_shape);
            let plate_strides = compute_strides(&plate_shape);
            for flat in 0..total {
                let coords = unflatten(flat, &plate_strides, &plate_shape);
                env.plate_indices.clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices.insert(dim, coord);
                }
                let mut arg_tensors = Vec::with_capacity(args.len());
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }
                let evaluated =
                    eval_observed_dist(*family, &arg_tensors, kind, &mut rng, factor.span)?;
                y_draw.extend_from_slice(&evaluated);
            }
            env.plate_indices.clear();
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
                        "unseen group index {idx} for dimension `{target_name}` (seen count {seen_size}); set `allow_new_levels = true` to draw fresh random effects"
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
            Dtype::Real | Dtype::Bool => newdata.reals.get(&var.name).map(Vec::len),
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
        let eff = match &dim.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => {
                let explicit = newdata
                    .dims
                    .get(name)
                    .or_else(|| newdata.dims.get(&dim.name))
                    .copied();
                let needed = min_needed_by_dim.get(&dim.id).copied().unwrap_or(0);
                if let Some(n) = explicit {
                    if n > seen && !newdata.allow_new_levels && indexed_dims.contains(&dim.id) {
                        return Err(format!(
                            "dimension `{}` expanded from {seen} to {n}; set `allow_new_levels = true` to draw fresh random effects",
                            dim.name
                        ));
                    }
                    n.max(needed)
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
                    "dimension `{}` expanded from {seen} to {eff}; set `allow_new_levels = true` to draw fresh random effects",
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
    let n_draws = draws.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = n_draws as f64;
    let mut col = Vec::with_capacity(n_draws);
    let mut out = Vec::with_capacity(n_obs);
    for obs_index in 0..n_obs {
        col.clear();
        for row in draws {
            if let Some(&v) = row.get(obs_index) {
                col.push(v);
            }
        }
        let mean = col.iter().sum::<f64>() / n_f;
        let sd = if col.len() > 1 {
            let var = col.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
            var.sqrt()
        } else {
            0.0
        };
        col.sort_by(f64::total_cmp);
        out.push(PredictObsSummary {
            obs_index,
            mean,
            sd,
            q05: sorted_quantile(&col, 0.05),
            q50: sorted_quantile(&col, 0.50),
            q95: sorted_quantile(&col, 0.95),
        });
    }
    out
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    #[allow(clippy::cast_precision_loss)]
    let h = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    #[allow(clippy::cast_precision_loss)]
    let frac = h - (lo as f64);
    sorted[lo].mul_add(1.0 - frac, sorted[hi] * frac)
}

#[derive(Debug, Clone)]
struct ParamColumn {
    var_name: String,
    index: Option<usize>,
}

fn parse_param_columns(names: &[String]) -> Vec<ParamColumn> {
    names
        .iter()
        .map(|name| {
            if let Some(open) = name.rfind('[')
                && name.ends_with(']')
                && let Ok(idx) = name[open + 1..name.len() - 1].parse::<usize>()
            {
                ParamColumn {
                    var_name: name[..open].to_owned(),
                    index: Some(idx),
                }
            } else {
                ParamColumn {
                    var_name: name.clone(),
                    index: None,
                }
            }
        })
        .collect()
}

fn unpack_draw_row(cols: &[ParamColumn], row: &[f64]) -> BTreeMap<String, Vec<f64>> {
    let mut map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (col, &val) in cols.iter().zip(row) {
        let entry = map.entry(col.var_name.clone()).or_default();
        if let Some(idx) = col.index {
            if entry.len() <= idx {
                entry.resize(idx + 1, 0.0);
            }
            entry[idx] = val;
        } else {
            entry.push(val);
        }
    }
    map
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

fn json_as_f64_vec(val: &Value, ctx: &str) -> Result<Vec<f64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected array for `{ctx}`, got {val}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(json_as_f64(item, &format!("{ctx}[{i}]"))?);
    }
    Ok(out)
}

fn json_as_i64_vec(val: &Value, ctx: &str) -> Result<Vec<i64>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected array for `{ctx}`, got {val}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item
            .as_i64()
            .ok_or_else(|| format!("expected integer for `{ctx}[{i}]`, got {item}"))?;
        out.push(v);
    }
    Ok(out)
}

fn outcome_to_string(outcome: Outcome) -> String {
    match outcome {
        Outcome::Finite(v) => format!("unexpected finite outcome {v}"),
        Outcome::OutsideSupport => "outside target support".to_owned(),
        Outcome::Fault {
            kind,
            message,
            site,
        } => format!("{kind} at {site:?}: {message}"),
    }
}

fn shape_len(shape: &[usize]) -> usize {
    shape
        .iter()
        .product::<usize>()
        .max(usize::from(shape.is_empty()))
}

fn var_shape(dims: &[DimId], dim_sizes: &BTreeMap<DimId, usize>) -> Vec<usize> {
    dims.iter().map(|d| dim_sizes[d]).collect()
}

fn root_var_id(model: &Model, expr: ExprId) -> Option<VarId> {
    let node = model.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(*vid),
        ExprKind::Gather { source, .. } => root_var_id(model, *source),
        _ => None,
    }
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
        Dtype::Real | Dtype::Bool => {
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

fn refresh_deterministics(model: &Model, env: &mut PredictEnv<'_>) {
    for var in &model.vars {
        if var.kind == VarKind::Deterministic
            && !env.vars.contains_key(&var.id)
            && let Some(init) = var.init
            && let Ok(t) = env.eval_expr(init)
        {
            env.vars.insert(var.id, t);
        }
    }
}

fn resolve_target_offset(
    model: &Model,
    expr: ExprId,
    env: &mut PredictEnv<'_>,
    var_strides: &[usize],
) -> Result<usize, String> {
    let node = model
        .exprs
        .get(expr)
        .ok_or_else(|| format!("invalid target expr {expr:?}"))?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(_), ..
        } => Ok(0),
        ExprKind::Gather {
            source,
            axis,
            index,
            ..
        } => {
            let base = resolve_target_offset(model, *source, env, var_strides)?;
            let idx = env
                .eval_expr(*index)
                .map_err(outcome_to_string)?
                .to_scalar(node.span)
                .and_then(|s| s.as_i64(node.span))
                .map_err(outcome_to_string)?;
            if idx < 0 {
                return Err(format!("negative target index {idx}"));
            }
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let u = idx as usize;
            let stride = var_strides.get(*axis).copied().unwrap_or(1);
            Ok(base + u * stride)
        }
        other => Err(format!(
            "unsupported distribution target expression {other:?}"
        )),
    }
}

struct PredictEnv<'a> {
    model: &'a Model,
    dim_sizes: &'a BTreeMap<DimId, usize>,
    vars: BTreeMap<VarId, Tensor>,
    plate_indices: BTreeMap<DimId, usize>,
}

impl PredictEnv<'_> {
    fn eval_expr(&mut self, expr_id: ExprId) -> Result<Tensor, Outcome> {
        let node = self
            .model
            .exprs
            .get(expr_id)
            .ok_or_else(|| Outcome::Fault {
                site: self.model.span,
                kind: FaultKind::IndexOutOfBounds,
                message: format!("invalid ExprId {expr_id:?}"),
            })?;
        let site = node.span;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match *atom {
                Atom::Const(Literal::Real(v)) => Ok(Tensor::scalar(Scalar::Real(v))),
                Atom::Const(Literal::Int(v)) => Ok(Tensor::scalar(Scalar::Int(v))),
                Atom::Const(Literal::Bool(v)) => Ok(Tensor::scalar(Scalar::Bool(v))),
                Atom::Ref(vid) => self.vars.get(&vid).cloned().ok_or_else(|| Outcome::Fault {
                    site,
                    kind: FaultKind::MissingBinding,
                    message: format!("unbound variable {vid:?}"),
                }),
                Atom::PlateIndex(dim) => {
                    let idx = self.plate_indices.get(&dim).ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("unbound plate index {dim:?}"),
                    })?;
                    Ok(Tensor::scalar(Scalar::Int(
                        i64::try_from(*idx).unwrap_or(0),
                    )))
                }
                Atom::Fill { value } => {
                    let shape = var_shape(dims, self.dim_sizes);
                    let len = shape_len(&shape);
                    let s = match value {
                        Literal::Real(v) => Scalar::Real(v),
                        Literal::Int(v) => Scalar::Int(v),
                        Literal::Bool(v) => Scalar::Bool(v),
                    };
                    Ok(Tensor {
                        dims: dims.clone(),
                        shape,
                        data: vec![s; len],
                    })
                }
            },
            ExprKind::Map { op, args } => self.eval_map(*op, args, site),
            ExprKind::Reduce { op, arg, dims } => self.eval_expr(*arg)?.reduce(*op, dims, site),
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src = self.eval_expr(*source)?;
                let idx = self.eval_expr(*index)?;
                src.gather(*dim, *axis, &idx, site)
            }
            ExprKind::Contract { inputs, output } => {
                let mut resolved = Vec::with_capacity(inputs.len());
                for (id, labels) in inputs {
                    resolved.push((self.eval_expr(*id)?, labels.as_slice()));
                }
                let refs: Vec<(&Tensor, &[u8])> = resolved.iter().map(|(t, l)| (t, *l)).collect();
                eval_contract(&refs, output, site)
            }
            other => Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("predict does not support expr {other:?}"),
            }),
        }
    }

    fn eval_map(
        &mut self,
        op: MapOp,
        args: &[ExprId],
        site: SourceSpan,
    ) -> Result<Tensor, Outcome> {
        match op {
            MapOp::Select => {
                let cond = self.eval_expr(args[0])?;
                let then_v = self.eval_expr(args[1])?;
                let else_v = self.eval_expr(args[2])?;
                if cond.to_scalar(site)?.as_bool(site)? {
                    Ok(then_v)
                } else {
                    Ok(else_v)
                }
            }
            MapOp::Expand(dim) => {
                let t = self.eval_expr(args[0])?;
                Ok(t.expand(dim, self.dim_sizes[&dim]))
            }
            MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Not => {
                let mut out = self.eval_expr(args[0])?;
                for s in &mut out.data {
                    *s = eval_unary(op, *s, site)?;
                }
                Ok(out)
            }
            _ => {
                let a = self.eval_expr(args[0])?;
                let b = self.eval_expr(args[1])?;
                Tensor::zip_map(&a, &b, site, |x, y| eval_binary(op, x, y, site))
            }
        }
    }
}

fn eval_unary(op: MapOp, s: Scalar, site: SourceSpan) -> Result<Scalar, Outcome> {
    if op == MapOp::Not {
        return Ok(Scalar::Bool(!s.as_bool(site)?));
    }
    let x = s.as_f64(site)?;
    let y = match op {
        MapOp::Neg => -x,
        MapOp::Exp => x.exp(),
        MapOp::Log => x.ln(),
        MapOp::Log1p => x.ln_1p(),
        MapOp::Sqrt => x.sqrt(),
        MapOp::Abs => x.abs(),
        MapOp::Tanh => x.tanh(),
        MapOp::Sigmoid => sigmoid(x),
        MapOp::Softplus => softplus(x),
        MapOp::Logit => (x / (1.0 - x)).ln(),
        MapOp::Sin => x.sin(),
        MapOp::Cos => x.cos(),
        MapOp::Square => x * x,
        MapOp::Inv => 1.0 / x,
        MapOp::Relu => x.max(0.0),
        _ => unreachable!(),
    };
    Ok(Scalar::Real(y))
}

fn eval_binary(op: MapOp, lhs: Scalar, rhs: Scalar, site: SourceSpan) -> Result<Scalar, Outcome> {
    match op {
        MapOp::And => Ok(Scalar::Bool(lhs.as_bool(site)? && rhs.as_bool(site)?)),
        MapOp::Or => Ok(Scalar::Bool(lhs.as_bool(site)? || rhs.as_bool(site)?)),
        _ => {
            let a = lhs.as_f64(site)?;
            let b = rhs.as_f64(site)?;
            Ok(match op {
                MapOp::Add => Scalar::Real(a + b),
                MapOp::Sub => Scalar::Real(a - b),
                MapOp::Mul => Scalar::Real(a * b),
                MapOp::Div => Scalar::Real(a / b),
                MapOp::Pow => Scalar::Real(a.powf(b)),
                MapOp::Lt => Scalar::Bool(a < b),
                MapOp::Le => Scalar::Bool(a <= b),
                MapOp::Gt => Scalar::Bool(a > b),
                MapOp::Ge => Scalar::Bool(a >= b),
                #[allow(clippy::float_cmp)]
                MapOp::Eq => Scalar::Bool(a == b),
                #[allow(clippy::float_cmp)]
                MapOp::Ne => Scalar::Bool(a != b),
                _ => unreachable!(),
            })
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

fn eval_observed_dist(
    family: DistFamily,
    args: &[Tensor],
    kind: PredictKind,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    match kind {
        PredictKind::Linpred => eval_dist_linpred(family, args, site),
        PredictKind::Epred => eval_dist_epred(family, args, site),
        PredictKind::Predict => sample_dist(family, args, rng, site),
    }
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
        | DistFamily::SkewNormal
        | DistFamily::OrderedLogistic
        | DistFamily::OrderedProbit
        | DistFamily::OrderedSratio
        | DistFamily::OrderedCratio
        | DistFamily::OrderedAcat => Ok(vec![sarg(0)?]),
        DistFamily::BinomialLogit | DistFamily::StudentT => Ok(vec![sarg(1)?]),
        DistFamily::Bernoulli => Ok(vec![safe_logit(sarg(0)?)]),
        DistFamily::Binomial => Ok(vec![safe_logit(sarg(1)?)]),
        DistFamily::Poisson | DistFamily::NegBinomial2 => Ok(vec![sarg(0)?.max(1e-300).ln()]),
        DistFamily::Exponential => Ok(vec![-sarg(0)?.max(1e-300).ln()]),
        DistFamily::Gamma => Ok(vec![sarg(0)?.max(1e-300).ln() - sarg(1)?.max(1e-300).ln()]),
        DistFamily::Beta => {
            let alpha = sarg(0)?;
            let beta = sarg(1)?;
            Ok(vec![safe_logit(alpha / (alpha + beta))])
        }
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
        | DistFamily::Laplace => Ok(vec![sarg(0)?]),
        DistFamily::BinomialLogit => Ok(vec![sarg(0)? * sigmoid(sarg(1)?)]),
        DistFamily::Binomial => Ok(vec![sarg(0)? * sarg(1)?]),
        DistFamily::PoissonLog | DistFamily::NegBinomial2Log => Ok(vec![sarg(0)?.exp()]),
        DistFamily::StudentT => Ok(vec![sarg(1)?]),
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
        other => Err(format!(
            "epred does not yet support distribution {}",
            other.as_str()
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn sample_dist(
    family: DistFamily,
    args: &[Tensor],
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    let sarg = |idx: usize| scalar_tensor_arg(family, args, idx, site);

    match family {
        DistFamily::Normal => Ok(vec![sarg(0)? + sarg(1)? * rng.normal_f64()]),
        DistFamily::HalfNormal => Ok(vec![(sarg(0)? * rng.normal_f64()).abs()]),
        DistFamily::StudentT => {
            let (nu, mu, sigma) = (sarg(0)?, sarg(1)?, sarg(2)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![mu + sigma * z / (g / nu).sqrt()])
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (sarg(0)?, sarg(1)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![(sigma * z / (g / nu).sqrt()).abs()])
        }
        DistFamily::Cauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![sarg(0)? + sarg(1)? * (PI * (u - 0.5)).tan()])
        }
        DistFamily::HalfCauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![(sarg(0)? * (PI * (u - 0.5)).tan()).abs()])
        }
        DistFamily::Exponential => {
            let rate = sarg(0)?;
            let u = (1.0 - rng.uniform_f64_half_open()).max(1e-15);
            Ok(vec![-u.ln() / rate])
        }
        DistFamily::Gamma => Ok(vec![sample_gamma(sarg(0)?, sarg(1)?, rng)]),
        DistFamily::InvGamma => Ok(vec![
            1.0 / sample_gamma(sarg(0)?, sarg(1)?, rng).max(1e-300),
        ]),
        DistFamily::Beta => {
            let x = sample_gamma(sarg(0)?, 1.0, rng);
            let y = sample_gamma(sarg(1)?, 1.0, rng);
            Ok(vec![x / (x + y)])
        }
        DistFamily::Uniform => {
            let (lo, hi) = (sarg(0)?, sarg(1)?);
            Ok(vec![lo + (hi - lo) * rng.uniform_f64_half_open()])
        }
        DistFamily::LogNormal => Ok(vec![(sarg(0)? + sarg(1)? * rng.normal_f64()).exp()]),
        DistFamily::Bernoulli => {
            let p = sarg(0)?;
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::BernoulliLogit => {
            let p = sigmoid(sarg(0)?);
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::Binomial => {
            let (n, p) = (sarg(0)?, sarg(1)?);
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::BinomialLogit => {
            let (n, p) = (sarg(0)?, sigmoid(sarg(1)?));
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::Poisson =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?, rng) as f64])
        }
        DistFamily::PoissonLog =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?.exp(), rng) as f64])
        }
        DistFamily::NegBinomial2 => {
            let mu = sarg(0)?;
            let phi = sarg(1)?;
            Ok(vec![sample_neg_binomial_2(mu, phi, rng)])
        }
        DistFamily::NegBinomial2Log => {
            let mu = sarg(0)?.exp();
            let phi = sarg(1)?;
            Ok(vec![sample_neg_binomial_2(mu, phi, rng)])
        }
        DistFamily::Laplace => {
            let loc = sarg(0)?;
            let scale = sarg(1)?;
            let centered = rng.uniform_f64_half_open() - 0.5;
            let draw =
                loc - scale * centered.signum() * (1.0 - 2.0 * centered.abs()).max(1e-15).ln();
            Ok(vec![draw])
        }
        DistFamily::OrderedLogistic => {
            let eta = sarg(0)?;
            let cuts = args
                .get(1)
                .ok_or_else(|| "missing cutpoints arg for ordered_logistic".to_owned())?
                .to_f64_vec(site)
                .map_err(outcome_to_string)?;
            let draw = rng.uniform_f64_half_open();
            for (cat, &cut) in cuts.iter().enumerate() {
                if draw < sigmoid(cut - eta) {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![cat as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![cuts.len() as f64])
        }
        DistFamily::Categorical => {
            let probs = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &p) in probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(probs.len().saturating_sub(1)) as f64])
        }
        DistFamily::CategoricalLogit => {
            let logits = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let lse = log_sum_exp(&logits);
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &l) in logits.iter().enumerate() {
                acc += (l - lse).exp();
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(logits.len().saturating_sub(1)) as f64])
        }
        DistFamily::Dirichlet => {
            let alphas = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let mut gs: Vec<f64> = alphas.iter().map(|&a| sample_gamma(a, 1.0, rng)).collect();
            let sum: f64 = gs.iter().sum();
            for v in &mut gs {
                *v /= sum;
            }
            Ok(gs)
        }
        DistFamily::MvNormal => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let cov = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            let d = mu.len();
            let chol = cholesky_lower(d, &cov)
                .ok_or_else(|| "MvNormal covariance is not positive definite".to_owned())?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        DistFamily::MvNormalChol => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let chol = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        other => Err(format!(
            "predict does not yet support sampling from {}",
            other.as_str()
        )),
    }
}

fn sample_mv_normal_chol(
    mu: &[f64],
    chol: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let d = mu.len();
    if chol.len() != d * d {
        return Err(format!(
            "Cholesky factor expected len {}, got {}",
            d * d,
            chol.len()
        ));
    }
    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut out = mu.to_vec();
    for i in 0..d {
        let mut acc = 0.0_f64;
        for j in 0..=i {
            acc += chol[i * d + j] * z[j];
        }
        out[i] += acc;
    }
    Ok(out)
}

#[allow(clippy::many_single_char_names)]
fn sample_gamma(shape: f64, rate: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma(shape + 1.0, 1.0, rng);
        let u = rng.uniform_f64_half_open().max(1e-300);
        return g * u.powf(1.0 / shape) / rate;
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v / rate;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v / rate;
        }
    }
}

fn sample_poisson(lambda: f64, rng: &mut Substream) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let l = (-lambda).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= rng.uniform_f64_half_open();
            if p <= l {
                return k - 1;
            }
        }
    }
    let draw = lambda + lambda.sqrt() * rng.normal_f64();
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    {
        draw.max(0.0).round() as u64
    }
}

fn sample_neg_binomial_2(mu: f64, phi: f64, rng: &mut Substream) -> f64 {
    if !mu.is_finite() || mu <= 0.0 || !phi.is_finite() || phi <= 0.0 {
        return 0.0;
    }
    let lambda = sample_gamma(phi, phi / mu, rng);
    #[allow(clippy::cast_precision_loss)]
    {
        sample_poisson(lambda, rng) as f64
    }
}
