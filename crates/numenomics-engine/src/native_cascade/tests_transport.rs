use super::*;
use serde_json::Value;

#[test]
fn stochastic_volatility_native_and_ported_activate_sv_tridiag_transport() {
    let num_src = r"
model stochastic_volatility[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let stan_src = r"
data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real mu;
  real<lower=0, upper=1> phi_unit;
  real<lower=0> sigma;
  vector[T] h_std;
}
transformed parameters {
  real phi = 2 * phi_unit - 1;
  vector[T] h;
  h[1] = mu + h_std[1] * sigma / sqrt(4 * phi_unit * (1 - phi_unit));
  for (t in 2:T) {
    h[t] = mu + phi * (h[t - 1] - mu) + h_std[t] * sigma;
  }
}
model {
  mu ~ normal(0, 2);
  phi_unit ~ beta(18, 2);
  sigma ~ exponential(2);
  h_std ~ std_normal();
  y ~ normal(0, exp(0.5 * h));
}
";
    let data_val: Value = serde_json::from_str(
        r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
    )
    .expect("parse data json");
    let run_cfg = NativeRunConfig {
        seed: 0,
        n_chains: 2,
        draws_per_chain: 100,
        parallel_chains: Some(false),
        ..NativeRunConfig::default()
    };

    let native =
        NativeCascadeSession::open_num_source(num_src, None, &data_val, CascadeRegime::FullNative)
            .expect("open native SV");
    let mg_native = native.model_graph().expect("native SV ModelGraph");
    assert!(
        mg_native.sv_tridiag_transport.is_some(),
        "native SV must detect sv_tridiag_transport"
    );
    let res_native = native.run(&run_cfg).expect("native SV run");
    assert!(res_native.bench.completed);
    assert_eq!(res_native.bench.n_divergences, 0);
    assert_eq!(
        res_native
            .worker_diagnostics
            .get("whitebox_sv_transport_active"),
        Some(&Value::Bool(true)),
        "expected whitebox_sv_transport_active in native run: {}",
        res_native.worker_diagnostics
    );

    let ported = NativeCascadeSession::open_stan_import_source(
        stan_src,
        "stochastic_volatility",
        &data_val,
        &[],
    )
    .expect("open ported SV");
    let mg_ported = ported.model_graph().expect("ported SV ModelGraph");
    assert!(
        mg_ported.sv_tridiag_transport.is_some(),
        "ported SV must detect sv_tridiag_transport"
    );
    let res_ported = ported.run(&run_cfg).expect("ported SV run");
    assert!(res_ported.bench.completed);
    assert_eq!(res_ported.bench.n_divergences, 0);
    assert_eq!(
        res_ported
            .worker_diagnostics
            .get("whitebox_sv_transport_active"),
        Some(&Value::Bool(true)),
        "expected whitebox_sv_transport_active in ported run: {}",
        res_ported.worker_diagnostics
    );
}

#[test]
fn sv_transport_signed_sigma_activates_natively_without_divergences() {
    let data_val: Value = serde_json::from_str(
        r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
    )
    .expect("parse data json");

    // Sign-unconstrained sigma = 0.5 + s_raw activates non-centered SV transport cleanly
    // without truncating sigma < 0.
    let signed_sigma_src = r"
model sv_signed_sigma[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    s_raw ~ normal(0, 1)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    sigma = 0.5 + s_raw
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let signed_sess = NativeCascadeSession::open_num_source(
        signed_sigma_src,
        None,
        &data_val,
        CascadeRegime::FullNative,
    )
    .expect("open signed-sigma SV");
    let mg_signed = signed_sess.model_graph().expect("signed SV ModelGraph");
    assert!(
        mg_signed.sv_tridiag_transport.is_some(),
        "non-centered SV with sign-unconstrained sigma must detect sv_tridiag_transport"
    );
    let run_cfg = NativeRunConfig {
        seed: 3,
        n_chains: 4,
        draws_per_chain: 250,
        parallel_chains: Some(false),
        ..NativeRunConfig::default()
    };
    let res_signed = signed_sess.run(&run_cfg).expect("signed SV run");
    assert!(res_signed.bench.completed);
    assert_eq!(res_signed.bench.n_divergences, 0);
    assert_eq!(
        res_signed
            .worker_diagnostics
            .get("whitebox_sv_transport_active"),
        Some(&Value::Bool(true)),
        "expected whitebox_sv_transport_active in signed-sigma run: {}",
        res_signed.worker_diagnostics
    );
}

#[test]
fn sv_transport_declines_unconstrained_phi_and_late_onset_multipliers() {
    let data_val: Value = serde_json::from_str(
        r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
    )
    .expect("parse data json");

    // 1. Unconstrained phi with sqrt(abs(1 - phi * phi)) MUST decline SV transport so
    //    |phi| >= 1 posterior support is never silently truncated.
    let unconstrained_phi_src = r"
model sv_unconstrained_phi[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi ~ normal(0, 1)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    h0 = mu + h_std[0] * sigma / sqrt(abs(1 - phi * phi))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let unconst_sess = NativeCascadeSession::open_num_source(
        unconstrained_phi_src,
        None,
        &data_val,
        CascadeRegime::FullNative,
    )
    .expect("open unconstrained-phi SV");
    let mg_unconst = unconst_sess
        .model_graph()
        .expect("unconstrained-phi ModelGraph");
    assert!(
        mg_unconst.sv_tridiag_transport.is_none(),
        "unconstrained phi with sqrt(abs(1 - phi*phi)) must decline sv_tridiag_transport"
    );

    // 2. Late-onset time-varying recurrence multiplier at t >= 5 MUST decline SV transport.
    let late_recurrence_src = r"
model sv_late_recurrence[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(
            t == 0,
            h0,
            mu + phi * (prev - mu) + h_std[t] * sigma * select(t >= 5, 2.0, 1.0)
        )
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let late_rec_sess = NativeCascadeSession::open_num_source(
        late_recurrence_src,
        None,
        &data_val,
        CascadeRegime::FullNative,
    )
    .expect("open late-recurrence SV");
    let mg_late_rec = late_rec_sess
        .model_graph()
        .expect("late-recurrence ModelGraph");
    assert!(
        mg_late_rec.sv_tridiag_transport.is_none(),
        "late-onset recurrence multiplier at t >= 5 must decline sv_tridiag_transport"
    );

    // 3. Late-onset observation SD multiplier at t >= 5 MUST decline SV transport.
    let late_obs_src = r"
model sv_late_obs[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, select(t >= 5, 2.0, 1.0) * exp(0.5 * h[t]))
    }
}
";
    let late_obs_sess = NativeCascadeSession::open_num_source(
        late_obs_src,
        None,
        &data_val,
        CascadeRegime::FullNative,
    )
    .expect("open late-obs SV");
    let mg_late_obs = late_obs_sess.model_graph().expect("late-obs ModelGraph");
    assert!(
        mg_late_obs.sv_tridiag_transport.is_none(),
        "late-onset observation multiplier at t >= 5 must decline sv_tridiag_transport"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn bym2_guarded_transport_activates_in_native_and_ported_stan_without_divergences() {
    // Connected 5x5 irregular planar graph (25 regions -> 53D, well inside sd(log sigma) <= 0.25).
    let rows = 5usize;
    let cols = 5usize;
    let n = rows * cols;
    let mut node1_0 = Vec::new();
    let mut node2_0 = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                node1_0.push(u);
                node2_0.push(u + 1);
            }
            if r + 1 < rows {
                node1_0.push(u);
                node2_0.push(u + cols);
            }
            if r + 1 < rows && c + 1 < cols && (r + c) % 2 == 0 {
                node1_0.push(u);
                node2_0.push(u + cols + 1);
            }
        }
    }
    let n_edges = node1_0.len();
    let node1_1: Vec<usize> = node1_0.iter().map(|&x| x + 1).collect();
    let node2_1: Vec<usize> = node2_0.iter().map(|&x| x + 1).collect();
    let y_vals: Vec<i64> = (0..n)
        .map(|i| {
            let r = (i / cols) as f64;
            let c = (i % cols) as f64;
            let eta = (25.0_f64).ln()
                + 0.55 * (r * 0.7).cos() * (c * 0.8 + 0.3).sin()
                + 0.25 * if i % 3 == 0 { 1.0 } else { -0.5 };
            eta.exp().round().max(1.0) as i64
        })
        .collect();
    let e_vals: Vec<f64> = (0..n).map(|i| 20.0 + ((i * 7) % 15) as f64).collect();

    let stan_data = serde_json::json!({
        "N": n,
        "N_edges": n_edges,
        "node1": node1_1,
        "node2": node2_1,
        "y": y_vals,
        "E": e_vals,
        "scaling_factor": 0.65,
    });
    let native_data = serde_json::json!({
        "N": n,
        "N_edges": n_edges,
        "node1": node1_0,
        "node2": node2_0,
        "y": y_vals,
        "E": e_vals,
        "scaling_factor": 0.65,
    });

    let stan_src = r"
data {
  int<lower=0> N;
  int<lower=0> N_edges;
  array[N_edges] int<lower=1, upper=N> node1;
  array[N_edges] int<lower=1, upper=N> node2;
  array[N] int<lower=0> y;
  vector<lower=0>[N] E;
  real<lower=0> scaling_factor;
}
transformed data {
  vector[N] log_E = log(E);
}
parameters {
  real beta0;
  real<lower=0> sigma;
  real<lower=0, upper=1> rho;
  vector[N] theta;
  vector[N] phi;
}
transformed parameters {
  vector[N] convolved_re = sqrt(1 - rho) * theta + sqrt(rho / scaling_factor) * phi;
}
model {
  y ~ poisson_log(log_E + beta0 + convolved_re * sigma);
  target += -0.5 * dot_self(phi[node1] - phi[node2]);
  beta0 ~ normal(0, 1);
  theta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  rho ~ beta(0.5, 0.5);
  sum(phi) ~ normal(0, 0.001 * N);
}
";
    let num_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model spatial_counts[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 25)
    eta = log_E + intercept + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";

    let run_cfg = NativeRunConfig {
        seed: 7,
        n_chains: 2,
        draws_per_chain: 150,
        parallel_chains: Some(false),
        ..NativeRunConfig::default()
    };

    let native = NativeCascadeSession::open_num_source(
        num_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open native BYM2");
    let mg_native = native.model_graph().expect("native BYM2 ModelGraph");
    assert!(
        mg_native.bym2_guarded_transport.is_some(),
        "native BYM2 with arbitrary variable names must detect bym2_guarded_transport"
    );
    let res_native = native.run(&run_cfg).expect("native BYM2 run");
    assert!(res_native.bench.completed);
    assert_eq!(res_native.bench.n_divergences, 0);
    assert_eq!(
        res_native
            .worker_diagnostics
            .get("whitebox_bym2_transport_active"),
        Some(&Value::Bool(true)),
        "expected whitebox_bym2_transport_active in native run: {}",
        res_native.worker_diagnostics
    );

    let ported = NativeCascadeSession::open_stan_import_source(
        stan_src,
        "bym2_offset_only",
        &stan_data,
        &[],
    )
    .expect("open ported BYM2");
    let mg_ported = ported.model_graph().expect("ported BYM2 ModelGraph");
    assert!(
        mg_ported.bym2_guarded_transport.is_some(),
        "ported Stan bym2_offset_only must detect bym2_guarded_transport"
    );
    let res_ported = ported.run(&run_cfg).expect("ported BYM2 run");
    assert!(res_ported.bench.completed);
    assert_eq!(res_ported.bench.n_divergences, 0);
    assert_eq!(
        res_ported
            .worker_diagnostics
            .get("whitebox_bym2_transport_active"),
        Some(&Value::Bool(true)),
        "expected whitebox_bym2_transport_active in ported run: {}",
        res_ported.worker_diagnostics
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn bym2_guarded_detector_declines_unproved_rho_and_non_icar_graph() {
    let native_data: Value = serde_json::from_str(
        r#"{
                "N": 9,
                "N_edges": 14,
                "node1": [0, 1, 3, 4, 6, 7, 0, 1, 2, 3, 4, 5, 0, 4],
                "node2": [1, 2, 4, 5, 7, 8, 3, 4, 5, 6, 7, 8, 4, 8],
                "y": [42, 31, 18, 55, 29, 14, 71, 46, 22],
                "E": [25.0, 22.0, 20.0, 28.0, 24.0, 19.0, 30.0, 26.0, 21.0],
                "scaling_factor": 0.65
            }"#,
    )
    .expect("parse data");

    // 1. Unconstrained rho (no `(0, 1)` proof) MUST decline.
    let unproved_rho_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model bad_rho[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    beta0 ~ normal(0, 1)
    sigma: positive ~ half_normal(1)
    rho ~ normal(0.5, 0.1)
    theta: real[N] ~ normal(0, 1)
    phi: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(phi), 0.001 * 9)
    eta = log_E + beta0 + sigma * (sqrt(abs(1 - rho)) * theta + sqrt(abs(rho) / scaling_factor) * phi)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
    let sess1 = NativeCascadeSession::open_num_source(
        unproved_rho_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open bad_rho");
    assert!(
        sess1
            .model_graph()
            .and_then(|mg| mg.bym2_guarded_transport.as_ref())
            .is_none(),
        "unproved rho bounds must decline bym2_guarded_transport"
    );

    // 2. Non-ICAR graph potential (`phi[node1] + phi[node2]` instead of difference) MUST decline.
    let non_icar_src = r"
dist non_icar_pot(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] + phi[node2])^2)
}

model non_icar[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    beta0 ~ normal(0, 1)
    sigma: positive ~ half_normal(1)
    rho: unit ~ beta(0.5, 0.5)
    theta: real[N] ~ normal(0, 1)
    phi: real[N] ~ non_icar_pot(node1, node2)
    observe 0.0 ~ normal(sum(phi), 0.001 * 9)
    eta = log_E + beta0 + sigma * (sqrt(1 - rho) * theta + sqrt(rho / scaling_factor) * phi)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
    let sess2 = NativeCascadeSession::open_num_source(
        non_icar_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open non_icar");
    assert!(
        sess2
            .model_graph()
            .and_then(|mg| mg.bym2_guarded_transport.as_ref())
            .is_none(),
        "non-ICAR potential must decline bym2_guarded_transport"
    );

    // 3. Coupled intercept (`intercept + 0.001 * mix`, yielding `beta0_coord = None` and
    //    `rho_logit_coord = None`) MUST decline cleanly so unwarped / coupled models cannot
    //    bypass the pilot gate or trigger `sigmoid(z) == 1.0` support truncation.
    let coupled_intercept_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model coupled_beta0[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + (intercept + 0.001 * mix) + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
    let sess3 = NativeCascadeSession::open_num_source(
        coupled_intercept_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open coupled_beta0");
    assert!(
        sess3
            .model_graph()
            .and_then(|mg| mg.bym2_guarded_transport.as_ref())
            .is_none(),
        "coupled intercept (`intercept + 0.001 * mix`) must decline bym2_guarded_transport"
    );

    // 4. Zero-intercept BYM2 (`beta0_coord = None`) MUST decline cleanly.
    let no_intercept_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model no_beta0[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
    let sess4 = NativeCascadeSession::open_num_source(
        no_intercept_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open no_beta0");
    assert!(
        sess4
            .model_graph()
            .and_then(|mg| mg.bym2_guarded_transport.as_ref())
            .is_none(),
        "zero-intercept BYM2 (`beta0_coord = None`) must decline bym2_guarded_transport"
    );

    // 5. Proved `(0, 1)` rho expression that is NOT a direct single logit coordinate
    //    (`rho_logit_coord = None`, e.g. `rho = 0.1 + 0.8 * mix`) MUST decline cleanly.
    let non_direct_rho_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model non_direct_rho[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    rho_scaled = 0.1 + 0.8 * mix
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + intercept + scale * (sqrt(1 - rho_scaled) * iid + sqrt(rho_scaled / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
    let sess5 = NativeCascadeSession::open_num_source(
        non_direct_rho_src,
        None,
        &native_data,
        CascadeRegime::FullNative,
    )
    .expect("open non_direct_rho");
    assert!(
        sess5
            .model_graph()
            .and_then(|mg| mg.bym2_guarded_transport.as_ref())
            .is_none(),
        "non-direct rho expression (`rho_logit_coord = None`) must decline bym2_guarded_transport"
    );
}
