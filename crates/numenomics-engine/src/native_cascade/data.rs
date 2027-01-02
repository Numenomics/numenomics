//! JSON data binding and shape validation for native `.num` / imported `.stan` models.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use numenomics_model::{Dtype, Model, Size, Support, VarKind};
use numenomics_passes::{BoundData, propagate_dim_equality_guards};
use serde_json::Value;

/// Loads [`BoundData`] for `model` from a JSON file, supporting nested N-D row-major arrays
/// (e.g. `blr` design matrix `X`, `lotka_volterra` `y[N][2]`, `frontier` covariance matrices)
/// and explicit 1-based index rebasing.
///
/// # Errors
/// Returns an error string on I/O, JSON parse, missing data, or shape mismatch failures.
pub fn load_bound_data_from_file(
    path: &Path,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read data file {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse JSON data {}: {e}", path.display()))?;
    load_bound_data_from_value(&val, model, rebase_1based)
}

/// Loads [`BoundData`] for `model` from a parsed `serde_json::Value`.
///
/// # Errors
/// Returns an error string if the root is not a JSON object, a required dynamic dimension or
/// data array is missing, or any nested array is ragged / disagrees with the declared shape.
#[allow(clippy::too_many_lines)]
pub fn load_bound_data_from_value(
    raw: &Value,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let Some(obj) = raw.as_object() else {
        return Err("JSON data root must be an object".to_owned());
    };
    let rebase_set: BTreeSet<&str> = rebase_1based.iter().map(String::as_str).collect();
    let mut data = BoundData::new();

    // 1. Bind explicitly provided dynamic dimensions and validate any provided static dimensions.
    for d in &model.dims {
        match &d.size {
            Size::Dynamic(name) => {
                if let Some(v) = obj.get(name) {
                    let n = json_to_usize(v, name)?;
                    data.dim_sizes.insert(name.clone(), n);
                }
            }
            Size::Static(expected) => {
                if model.var_by_name(&d.name).is_none()
                    && let Some(v) = obj.get(&d.name)
                {
                    let actual = json_to_usize(v, &d.name)?;
                    if actual != *expected {
                        return Err(format!(
                            "static dimension `{}` has fixed size {expected}, but JSON `{}` supplied {actual}",
                            d.name, d.name
                        ));
                    }
                }
            }
        }
    }

    // 2. Infer any still-missing dynamic dimensions from declared `Data` JSON array shapes.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            continue;
        };
        if var.ty.dims.is_empty() {
            continue;
        }
        let shape = infer_json_shape(val, &var.name)?;
        if shape.len() == var.ty.dims.len() {
            for (&did, &dim_len) in var.ty.dims.iter().zip(&shape) {
                if let Some(dim_decl) = model.dim(did)
                    && let Size::Dynamic(dname) = &dim_decl.size
                {
                    if let Some(&existing) = data.dim_sizes.get(dname) {
                        if existing != dim_len {
                            return Err(format!(
                                "dimension `{dname}` conflict: JSON declared {existing}, but data `{}` axis has length {dim_len}",
                                var.name
                            ));
                        }
                    } else {
                        data.dim_sizes.insert(dname.clone(), dim_len);
                    }
                }
            }
        }
    }

    // 2b. Validate and propagate unified-dimension equality guards (`sum(ones(D1)) == sum(ones(D2))`).
    propagate_dim_equality_guards(model, &mut data.dim_sizes)?;

    // 3. Validate and flatten all `Data` variables into `BoundData::reals` / `BoundData::ints`.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            return Err(format!(
                "missing required data variable `{}` in JSON",
                var.name
            ));
        };
        let mut expected_shape = Vec::with_capacity(var.ty.dims.len());
        for &did in &var.ty.dims {
            let dim_decl = model
                .dim(did)
                .ok_or_else(|| format!("unknown dim {did:?} on data `{}`", var.name))?;
            let len = match &dim_decl.size {
                Size::Static(n) => *n,
                Size::Dynamic(dname) => *data.dim_sizes.get(dname).ok_or_else(|| {
                    format!("missing dynamic dimension `{dname}` for `{}`", var.name)
                })?,
            };
            expected_shape.push(len);
        }
        let actual_shape = infer_json_shape(val, &var.name)?;
        if actual_shape != expected_shape {
            return Err(format!(
                "data `{}` shape mismatch: expected {:?}, got {:?}",
                var.name, expected_shape, actual_shape
            ));
        }

        let is_bool = matches!(var.ty.dtype, Dtype::Bool);
        let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
            || matches!(var.ty.support, Support::Finite(_));
        if is_bool {
            let mut flat = Vec::new();
            flatten_json_bools(val, &var.name, &mut flat)?;
            data.ints.insert(var.name.clone(), flat);
        } else if is_int {
            let mut flat = Vec::new();
            flatten_json_ints(val, &var.name, &mut flat)?;
            if rebase_set.contains(var.name.as_str()) {
                for (idx, elem) in flat.iter_mut().enumerate() {
                    if *elem < 1 {
                        return Err(format!(
                            "1-based index rebase on `{}`[{idx}] saw value {} < 1",
                            var.name, *elem
                        ));
                    }
                    *elem -= 1;
                }
            }
            data.ints.insert(var.name.clone(), flat);
        } else {
            let mut flat = Vec::new();
            flatten_json_reals(val, &var.name, &mut flat)?;
            data.reals.insert(var.name.clone(), flat);
        }
    }

    Ok(data)
}

fn json_to_usize(v: &Value, name: &str) -> Result<usize, String> {
    if let Some(u) = v.as_u64() {
        usize::try_from(u).map_err(|_| format!("dimension `{name}` = {u} overflows usize"))
    } else if let Some(i) = v.as_i64() {
        usize::try_from(i).map_err(|_| format!("dimension `{name}` must be non-negative, got {i}"))
    } else {
        Err(format!("dimension `{name}` must be a non-negative integer"))
    }
}

fn infer_json_shape(val: &Value, name: &str) -> Result<Vec<usize>, String> {
    match val {
        Value::Number(_) | Value::Bool(_) => Ok(Vec::new()),
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(vec![0]);
            }
            let first = infer_json_shape(&items[0], name)?;
            for (idx, item) in items.iter().enumerate().skip(1) {
                let s = infer_json_shape(item, name)?;
                if s != first {
                    return Err(format!(
                        "ragged JSON array for `{name}`: element 0 has shape {first:?}, element {idx} has shape {s:?}"
                    ));
                }
            }
            let mut out = Vec::with_capacity(1 + first.len());
            out.push(items.len());
            out.extend(first);
            Ok(out)
        }
        other => Err(format!(
            "unsupported JSON value kind for data `{name}`: {other}"
        )),
    }
}

fn flatten_json_reals(val: &Value, name: &str, out: &mut Vec<f64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("non-representable number in `{name}`"))?;
            if !f.is_finite() {
                return Err(format!("non-finite number in `{name}`"));
            }
            out.push(f);
            Ok(())
        }
        Value::Bool(b) => {
            out.push(if *b { 1.0 } else { 0.0 });
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_reals(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected number/array for `{name}`, got {other}")),
    }
}

fn flatten_json_ints(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push(i);
                Ok(())
            } else if let Some(u) = n.as_u64() {
                let i =
                    i64::try_from(u).map_err(|_| format!("integer overflow in `{name}`: {u}"))?;
                out.push(i);
                Ok(())
            } else if let Some(f) = n.as_f64() {
                #[allow(clippy::cast_possible_truncation)]
                let rounded = f.round() as i64;
                #[allow(clippy::cast_precision_loss)]
                if f.is_finite() && (f - rounded as f64).abs() == 0.0 {
                    out.push(rounded);
                    Ok(())
                } else {
                    Err(format!("expected integer in `{name}`, got float {f}"))
                }
            } else {
                Err(format!("invalid integer in `{name}`"))
            }
        }
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_ints(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected integer/array for `{name}`, got {other}")),
    }
}

fn flatten_json_bools(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Number(n) => {
            let parsed = n
                .as_i64()
                .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()));
            match parsed {
                Some(0) => {
                    out.push(0);
                    Ok(())
                }
                Some(1) => {
                    out.push(1);
                    Ok(())
                }
                _ => Err(format!(
                    "expected boolean or 0/1 integer in `{name}`, got {n}"
                )),
            }
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_bools(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!(
            "expected boolean, 0/1 integer, or array for `{name}`, got {other}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::load_bound_data_from_value;
    use numenomics_model::{Outcome, Posterior};
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };
    use serde_json::json;

    #[test]
    fn brms_420_engine_loader_validates_static_specialization_dim() {
        // 1. Static specialization (`ncat = 3`): accepts 3, rejects 4 immediately at bind time.
        let cat_stan = r"
data {
  int<lower=1> N;
  int<lower=2> ncat;
  array[N] int Y;
  int prior_only;
}
parameters {
  real a1;
  real a2;
}
model {
  if (!prior_only) {
    array[N] vector[ncat] mu;
    for (n in 1:N) {
      mu[n] = transpose([a1, a2, 0]);
    }
    for (n in 1:N) {
      target += categorical_logit_lpmf(Y[n] | mu[n]);
    }
  }
  a1 ~ std_normal();
  a2 ~ std_normal();
}
";
        let cat = numenomics_stan_import::import_stan(cat_stan, "eng_cat", None).expect("import");
        let ok_cat = load_bound_data_from_value(
            &json!({"N": 3, "ncat": 3, "Y": [1, 2, 3], "prior_only": 0}),
            &cat.model,
            &["Y".to_owned()],
        )
        .expect("ncat=3 binds cleanly");
        let cat_plan =
            compile_plan_for_data(&cat.model, CompileOptions::default(), Some(&ok_cat)).unwrap();
        let cat_post = ReducedPosterior::bind(cat_plan, &ok_cat).unwrap();
        assert!(matches!(
            cat_post.eval_value(&[0.1, -0.2], &mut ReducedScratch::default()),
            Outcome::Finite(v) if v.is_finite()
        ));
        let bad_cat_err = load_bound_data_from_value(
            &json!({"N": 3, "ncat": 4, "Y": [1, 2, 3], "prior_only": 0}),
            &cat.model,
            &["Y".to_owned()],
        )
        .expect_err("ncat=4 must fail immediately in engine loader");
        assert!(
            bad_cat_err.contains("ncat") && bad_cat_err.contains('3') && bad_cat_err.contains('4'),
            "unexpected error: {bad_cat_err}"
        );
    }

    #[test]
    fn brms_420_engine_loader_propagates_and_validates_unified_dim_guards() {
        // Unified data dimensions (`N_e == N`, `N_w == N`) + static `nresp = 2`:
        // omitted alias dims propagate from `N`, and mismatched `N_e` rejects immediately.
        let rescor_stan = r"
data {
  int<lower=1> N;
  int<lower=1> N_e;
  vector[N_e] Y_e;
  int<lower=1> N_w;
  vector[N_w] Y_w;
  int<lower=1> nresp;
}
transformed data {
  array[N] vector[nresp] Y;
  for (n in 1:N) {
    Y[n] = transpose([Y_e[n], Y_w[n]]);
  }
}
parameters {
  real a_e;
  real a_w;
  real<lower=0> s_e;
  real<lower=0> s_w;
  cholesky_factor_corr[nresp] L;
}
model {
  array[N] vector[nresp] Mu;
  vector[nresp] sig = transpose([s_e, s_w]);
  matrix[nresp, nresp] LS = diag_pre_multiply(sig, L);
  for (n in 1:N) {
    Mu[n] = transpose([a_e, a_w]);
  }
  target += multi_normal_cholesky_lpdf(Y | Mu, LS);
  a_e ~ std_normal();
  a_w ~ std_normal();
  s_e ~ exponential(1);
  s_w ~ exponential(1);
  L ~ lkj_corr_cholesky(1);
}
";
        let rescor =
            numenomics_stan_import::import_stan(rescor_stan, "eng_rescor", None).expect("import");
        let omitted_alias = load_bound_data_from_value(
            &json!({
                "N": 3,
                "Y_e": [0.1, -0.2, 0.3],
                "Y_w": [0.4, 0.2, -0.5],
                "nresp": 2
            }),
            &rescor.model,
            &[],
        )
        .expect("omitted N_e/N_w must propagate from N");
        assert_eq!(omitted_alias.dim_sizes.get("N_e"), Some(&3));
        assert_eq!(omitted_alias.dim_sizes.get("N_w"), Some(&3));
        let rplan = compile_plan_for_data(
            &rescor.model,
            CompileOptions::default(),
            Some(&omitted_alias),
        )
        .unwrap();
        let rpost = ReducedPosterior::bind(rplan, &omitted_alias).unwrap();
        let rq = vec![0.1; rpost.layout().total_dim];
        assert!(matches!(
            rpost.eval_value(&rq, &mut ReducedScratch::default()),
            Outcome::Finite(v) if v.is_finite()
        ));

        let bad_ne_err = load_bound_data_from_value(
            &json!({
                "N": 3,
                "N_e": 5,
                "N_w": 3,
                "Y_e": [0.1, -0.2, 0.3],
                "Y_w": [0.4, 0.2, -0.5],
                "nresp": 2
            }),
            &rescor.model,
            &[],
        )
        .expect_err("mismatched N_e=5 != N=3 must fail immediately in engine loader");
        assert!(
            bad_ne_err.contains("N_e") && bad_ne_err.contains('N'),
            "unexpected error: {bad_ne_err}"
        );
    }

    #[test]
    fn brms_420_engine_loader_rejects_mismatched_mi_unified_dims() {
        let mi_stan = r"
data {
  int<lower=1> N_k;
  vector[N_k] Y_k;
  int<lower=1> N_b;
  vector[N_b] Y_b;
  int<lower=1> Nmi_b;
  array[Nmi_b] int<lower=1> Jmi_b;
}
parameters {
  real a_k;
  real b_k;
  real a_b;
  vector[Nmi_b] Ymi_b;
}
model {
  vector[N_b] Yl_b = Y_b;
  vector[N_k] mu_k = rep_vector(a_k, N_k);
  Yl_b[Jmi_b] = Ymi_b;
  for (n in 1:N_k) {
    mu_k[n] += b_k * Yl_b[n];
  }
  Y_k ~ normal(mu_k, 1);
  Yl_b ~ normal(a_b, 1);
  a_k ~ std_normal();
  b_k ~ std_normal();
  a_b ~ std_normal();
}
";
        let mi = numenomics_stan_import::import_stan(mi_stan, "eng_mi", None).expect("import");
        let bad_mi_err = load_bound_data_from_value(
            &json!({
                "N_k": 4,
                "Y_k": [1.0, 2.0, 3.0, 4.0],
                "N_b": 6,
                "Y_b": [0.1, 0.2, 0.3, 0.4],
                "Nmi_b": 1,
                "Jmi_b": [2]
            }),
            &mi.model,
            &["Jmi_b".to_owned()],
        )
        .expect_err("N_k=4, N_b=6 must fail immediately in engine loader");
        assert!(
            bad_mi_err.contains("N_b") && bad_mi_err.contains("N_k"),
            "unexpected error: {bad_mi_err}"
        );
    }
}
