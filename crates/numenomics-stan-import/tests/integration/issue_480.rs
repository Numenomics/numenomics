//! Integration tests for GitHub Issue #480:
//! - Stan `model {}` and `transformed data {}` locals emit `.num` `let` bindings (`VarDecl::internal = true`).
//! - Stan `transformed parameters {}` emit public bindings (`VarDecl::internal = false`).
//! - Exact log-density parity between Stan semantics, `RefInterpreter`, and `ReducedPosterior`.

use numenomics_model::{Outcome, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan;

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn brms_model_locals_emit_let_internal_while_transformed_params_stay_public() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  real Intercept;
  vector[Kc] b;
  real<lower=0> sigma;
}
transformed parameters {
  real tp_sigma2 = 2.0 * sigma;
}
model {
  vector[N] nlp_a = rep_vector(0.0, N);
  vector[N] mu = rep_vector(0.0, N);
  nlp_a += Intercept + Xc * b;
  mu += nlp_a;
  target += normal_lpdf(Y | mu, tp_sigma2);
  target += normal_lpdf(Intercept | 0, 5);
  target += normal_lpdf(b | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import_stan(stan, "brms_local_test", None).expect("import stan");

    // `transformed parameters` must stay public (`internal == false`, printed without `let`).
    let tp = imported
        .model
        .var_by_name("tp_sigma2")
        .expect("tp_sigma2 var");
    assert_eq!(tp.kind, VarKind::Deterministic);
    assert!(
        !tp.internal,
        "transformed parameter `tp_sigma2` must be public (`internal == false`)"
    );
    assert!(
        imported.num_source.contains("tp_sigma2 =")
            && !imported.num_source.contains("let tp_sigma2 ="),
        "transformed parameter must not be emitted with `let`:\n{}",
        imported.num_source
    );

    // Every `model {}` local (`mu*`, `nlp_a*`) and `transformed data` (`means_X`, `Xc`)
    // deterministic variable must have `internal == true` and be emitted with `let`.
    let mut found_model_local = false;
    for var in &imported.model.vars {
        if var.kind == VarKind::Deterministic && var.name != "tp_sigma2" {
            assert!(
                var.internal,
                "model/transformed-data deterministic `{}` must be marked internal:\n{}",
                var.name, imported.num_source
            );
            assert!(
                imported.num_source.contains(&format!("let {} =", var.name)),
                "internal deterministic `{}` must be emitted with `let`:\n{}",
                var.name,
                imported.num_source
            );
            if var.name.starts_with("mu") || var.name.starts_with("nlp_a") {
                found_model_local = true;
            }
        }
    }
    assert!(
        found_model_local,
        "expected lowered model-local linear predictor binding in:\n{}",
        imported.num_source
    );

    // Verify `b_Intercept` is emitted as `emit`.
    assert!(
        imported.model.emits.iter().any(|e| e.name == "b_Intercept"),
        "expected `emit b_Intercept`"
    );

    // Verify exact log-density parity between RefInterpreter and ReducedPosterior.
    let n = 8usize;
    let k = 3usize;
    let kc = k - 1;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n)
        .flat_map(|i| [1.0, (i as f64) * 0.4 - 1.2, ((i % 3) as f64) - 1.0])
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let y: Vec<f64> = (0..n).map(|i| 0.5 + 0.3 * (i as f64)).collect();

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("X", x.clone())
        .with_reals("Y", y.clone());
    let data_env = DataEnv::new()
        .with_dim("N", n)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("X", x)
        .with_reals("Y", y);

    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile plan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let q = vec![0.25, -0.4, 0.7, 0.1];
    let (theta, log_jac) = post.forward_transform(&q).expect("forward_transform");
    let mut scratch = ReducedScratch::default();
    let Outcome::Finite(lp_post) = post.eval_value(&q, &mut scratch) else {
        panic!("expected finite reduced log-density");
    };

    // Unpack constrained theta into RefInterpreter ParamEnv using layout order.
    let mut param_env = ParamEnv::new();
    let mut offset = 0usize;
    for v in &post.plan().post_constrained.state_vars {
        let len: usize =
            v.ty.dims
                .iter()
                .map(|d| {
                    let name = &imported.model.dim(*d).expect("dim").name;
                    bound.dim_sizes[name]
                })
                .product::<usize>()
                .max(1);
        param_env
            .reals
            .insert(v.name.clone(), theta[offset..offset + len].to_vec());
        offset += len;
    }
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&imported.model).eval_log_density(&data_env, &param_env)
    else {
        panic!("expected finite ref log-density");
    };
    assert!(
        (lp_post - (lp_ref + log_jac)).abs() < 1e-10,
        "log-density parity failed: post={lp_post}, ref+jac={}",
        lp_ref + log_jac
    );
}
