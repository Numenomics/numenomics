//! Grammar-directed `.num` source model generator for Layer 1 differential fuzzing.
//!
//! Exercises the complete pipeline end-to-end:
//! lexer -> parser -> syntax lowerer -> Pass 0 `check_model` -> Passes 1–5 + certificates
//! -> `CompiledDensity` + `RefInterpreter` + exact HVP.

use super::oracle::SplitMix64;
use numenomics_passes::BoundData;
use numenomics_ref::DataEnv;
use std::fmt::Write;

pub(crate) struct GeneratedNum {
    pub(crate) label: String,
    pub(crate) source: String,
    pub(crate) bound: BoundData,
    pub(crate) data_env: DataEnv,
}

fn rand_f64_vec(rng: &mut SplitMix64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let k = rng.gen_range(11);
            (f64::from(u32::try_from(k).unwrap_or(0)) - 5.0) * 0.37
        })
        .collect()
}

fn base_data(rng: &mut SplitMix64) -> (usize, usize, usize, usize, BoundData, DataEnv) {
    let na = 2 + rng.gen_range(3); // 2..=4
    let nb = 2 + rng.gen_range(3); // 2..=4
    let nc = 2 + rng.gen_range(2); // 2..=3
    let nt = 2 + rng.gen_range(3); // 2..=4
    let ya = rand_f64_vec(rng, na);
    let yb = rand_f64_vec(rng, nb);
    let mab = rand_f64_vec(rng, na * nb);
    let mba = rand_f64_vec(rng, nb * na);
    let maa = rand_f64_vec(rng, na * na);
    let cube = rand_f64_vec(rng, na * nb * nc);
    let yt = rand_f64_vec(rng, nt);
    let ybin: Vec<i64> = (0..na).map(|_| i64::from(rng.gen_bool(1, 2))).collect();
    let flag = rng.gen_bool(1, 2);
    let flags_a: Vec<bool> = (0..na).map(|_| rng.gen_bool(1, 2)).collect();
    let flags_a_i: Vec<i64> = flags_a.iter().map(|&v| i64::from(v)).collect();
    let alpha = vec![1.5; na];

    let bound = BoundData::new()
        .with_dim("A", na)
        .with_dim("B", nb)
        .with_dim("C", nc)
        .with_dim("T", nt)
        .with_reals("ya", ya.clone())
        .with_reals("yb", yb.clone())
        .with_reals("M", mab.clone())
        .with_reals("Mt", mba.clone())
        .with_reals("Sq", maa.clone())
        .with_reals("Cube", cube.clone())
        .with_reals("yt", yt.clone())
        .with_reals("alpha", alpha.clone())
        .with_ints("ybin", ybin.clone())
        .with_ints("flag", vec![i64::from(flag)])
        .with_ints("flags_a", flags_a_i);

    let data_env = DataEnv::new()
        .with_dim("A", na)
        .with_dim("B", nb)
        .with_dim("C", nc)
        .with_dim("T", nt)
        .with_reals("ya", ya)
        .with_reals("yb", yb)
        .with_reals("M", mab)
        .with_reals("Mt", mba)
        .with_reals("Sq", maa)
        .with_reals("Cube", cube)
        .with_reals("yt", yt)
        .with_reals("alpha", alpha)
        .with_ints("ybin", ybin)
        .with_bool("flag", flag)
        .with_bools("flags_a", &flags_a);

    (na, nb, nc, nt, bound, data_env)
}

fn rand_scalar_expr(rng: &mut SplitMix64, depth: usize) -> String {
    if depth == 0 {
        return (*rng.choose(&["mu", "sigma", "p", "0.5", "-0.75", "1.25"])).to_string();
    }
    match rng.gen_range(9) {
        0 => {
            let op = *rng.choose(&["+", "-", "*"]);
            format!(
                "({} {op} {})",
                rand_scalar_expr(rng, depth - 1),
                rand_scalar_expr(rng, depth - 1)
            )
        }
        1 => {
            let f = *rng.choose(&["tanh", "sigmoid", "softplus", "sin", "cos", "atan", "abs"]);
            format!("{f}({})", rand_scalar_expr(rng, depth - 1))
        }
        2 => format!(
            "log_add_exp({}, {})",
            rand_scalar_expr(rng, depth - 1),
            rand_scalar_expr(rng, depth - 1)
        ),
        3 => format!(
            "log_mix(p, {}, {})",
            rand_scalar_expr(rng, depth - 1),
            rand_scalar_expr(rng, depth - 1)
        ),
        4 => {
            let cmp = *rng.choose(&["<", "<=", ">", ">=", "==", "!="]);
            format!(
                "select({} {cmp} 0.25, {}, {})",
                rand_scalar_expr(rng, depth - 1),
                rand_scalar_expr(rng, depth - 1),
                rand_scalar_expr(rng, depth - 1)
            )
        }
        5 => {
            // Untaken domain fault inside guarded select
            let a = rand_scalar_expr(rng, depth - 1);
            format!(
                "select((mu > 0.0) && !flag || (sigma >= 0.0), log(sigma + 1.0) + {a}, log(-sigma))"
            )
        }
        6 => {
            // Guarded division by zero in untaken branch
            format!(
                "select(flag || !flag, {}, 1.0 / (mu - mu))",
                rand_scalar_expr(rng, depth - 1)
            )
        }
        7 => format!("log(abs({}) + 0.5)", rand_scalar_expr(rng, depth - 1)),
        _ => format!("({} / (sigma + 1.0))", rand_scalar_expr(rng, depth - 1)),
    }
}

fn gen_num_shapes_and_annotations(rng: &mut SplitMix64) -> GeneratedNum {
    let (_, _, _, _, bound, data_env) = base_data(rng);
    let mode = rng.gen_range(6);
    let mut s = String::from(
        "model fuzz_model[A, B, C](ya: real[A], yb: real[B], M: real[A, B], Mt: real[B, A], Sq: real[A, A], Cube: real[A, B, C], flag: bool) {\n",
    );
    s.push_str("    mu: real ~ normal(0, 2)\n");
    s.push_str("    wa: real[A] ~ normal(0, 2)\n");
    s.push_str("    wab: real[A, B] ~ normal(0, 2)\n");
    let tag = match mode {
        0 => {
            // Deliberately transposed annotation `z: real[B, A] = M + wab`
            s.push_str("    z: real[B, A] = M + wab\n");
            s.push_str("    potential(wab) += -0.05 * sum(z)\n");
            "transposed_annotation_BA"
        }
        1 => {
            // Deliberately transposed broadcast `[A, B] + [B, A]`
            s.push_str("    z = M + Mt + wab\n");
            s.push_str("    potential(wab) += -0.05 * sum(z)\n");
            "transposed_broadcast_AB_BA"
        }
        2 => {
            // Deliberately transposed `[B, A]` inside `[A, B, C]`
            s.push_str("    z = Cube + Mt\n");
            s.push_str("    potential(mu) += -0.05 * mu * sum(z)\n");
            "transposed_BA_in_ABC"
        }
        3 => {
            // Repeated axes `[A, A]` + scalar & explicit annotation
            s.push_str("    z: real[A, A] = Sq + mu\n");
            s.push_str("    potential(mu) += -0.05 * log_sum_exp(z)\n");
            s.push_str("    emit s_out = sum(z)\n");
            "repeated_AA_valid"
        }
        4 => {
            // Valid `[A, B, C]` + `[A, B]` + `[B]` + scalar with explicit annotations + emit
            s.push_str("    z1: real[A, B] = M + wab + yb\n");
            s.push_str("    z2: real = log_sum_exp(Cube + z1 + mu)\n");
            s.push_str("    potential(mu, wab) += -0.05 * z2\n");
            s.push_str("    emit z_emit = z2\n");
            "valid_ABC_AB_B_annotations"
        }
        _ => {
            // Adversarial Bool arithmetic in `.num`
            s.push_str("    z: real = flag + mu\n");
            s.push_str("    potential(mu) += -0.05 * z\n");
            "bool_in_numeric_expr"
        }
    };
    s.push_str("}\n");
    GeneratedNum {
        label: format!("num_gen::shapes({tag})"),
        source: s,
        bound,
        data_env,
    }
}

fn gen_num_control_flow_and_kernels(rng: &mut SplitMix64) -> GeneratedNum {
    let (_, _, _, _, bound, data_env) = base_data(rng);
    let e1 = rand_scalar_expr(rng, 2);
    let e2 = rand_scalar_expr(rng, 2);
    let mut s = String::from(
        "model fuzz_model[A](ya: real[A], ybin: int[A], alpha: real[A], flag: bool, flags_a: bool[A]) {\n",
    );
    s.push_str("    mu: real ~ normal(0, 2)\n");
    s.push_str("    sigma: positive ~ half_normal(2)\n");
    s.push_str("    p: interval(0.05, 0.95) ~ beta(2, 2)\n");
    let use_ordered = rng.gen_bool(1, 2);
    let use_simplex = rng.gen_bool(1, 2);
    if use_ordered {
        s.push_str("    ord: ordered[A] ~ normal(0, 2)\n");
    }
    if use_simplex {
        s.push_str("    pi: simplex[A] ~ dirichlet(alpha)\n");
    }
    let _ = writeln!(s, "    d1: real = {e1}");
    let _ = writeln!(s, "    d2: real = {e2}");
    s.push_str("    plate a in A {\n");
    let kernel_choice = rng.gen_range(5);
    match kernel_choice {
        0 => {
            let loc = if use_ordered { "ord[a]" } else { "mu" };
            let _ = writeln!(
                s,
                "        potential(mu, sigma, p{}) += log_mix(p, normal_lpdf(ya[a], {loc}, sigma), normal_lpdf(ya[a], mu + 0.3, sigma))",
                if use_ordered { ", ord" } else { "" }
            );
            let _ = writeln!(s, "        ya[a] ~ cauchy(mu, sigma)");
        }
        1 => {
            let _ = writeln!(s, "        ya[a] ~ student_t(4.5, mu + 0.1 * d1, sigma)");
        }
        2 => {
            let logit = if use_ordered {
                "ord[a]"
            } else {
                "mu + 0.2 * d1"
            };
            let _ = writeln!(s, "        ybin[a] ~ bernoulli_logit({logit})");
        }
        3 => {
            let _ = writeln!(
                s,
                "        potential(mu, sigma, p) += select(flags_a[a] || (mu > 0.0), normal_lpdf(ya[a], mu, sigma), log_add_exp(normal_lpdf(ya[a], -mu, sigma), -1.0))"
            );
        }
        _ => {
            // Deliberately test unknown scalar *_lpdf rejection in syntax lowerer
            let _ = writeln!(
                s,
                "        potential(mu, sigma) += cauchy_lpdf(ya[a], mu, sigma)"
            );
        }
    }
    s.push_str("    }\n");
    if use_simplex {
        s.push_str(
            "    potential(pi, mu, sigma, p) += -0.05 * (d1 + d2) + 0.1 * log_sum_exp(log(pi))\n",
        );
    } else {
        s.push_str("    potential(mu, sigma, p) += -0.05 * (d1 + d2)\n");
    }
    s.push_str("    emit summary_val = d1 + d2\n");
    s.push_str("}\n");

    GeneratedNum {
        label: format!(
            "num_gen::control_kernels(k={kernel_choice},ord={use_ordered},simp={use_simplex})"
        ),
        source: s,
        bound,
        data_env,
    }
}

fn gen_num_scan_and_hierarchical(rng: &mut SplitMix64) -> GeneratedNum {
    let (_, _, _, nt, mut bound, mut data_env) = base_data(rng);
    let ns = 2 + rng.gen_range(3);
    let ys = rand_f64_vec(rng, ns);
    bound = bound.with_dim("S", ns).with_reals("ys", ys.clone());
    data_env = data_env.with_dim("S", ns).with_reals("ys", ys);

    let mode = rng.gen_range(3);
    let (source, tag) = match mode {
        // Scan + untaken out-of-bounds static gather `yt[nt]` guarded by `t < nt`
        0 => {
            let src = format!(
                r"model fuzz_model[seq T](yt: real[T]) {{
    mu: real ~ normal(0, 2)
    phi: interval(-0.9, 0.9) ~ uniform(-0.9, 0.9)
    sigma: positive ~ half_normal(2)
    h = scan_all t in T init mu with |prev| {{
        select(t < {nt}, phi * prev + yt[t], yt[{nt}])
    }}
    plate t in T {{
        potential(mu, phi, sigma) += normal_lpdf(yt[t], h[t], sigma)
    }}
    emit last_h = h[{last}]
}}
",
                last = nt - 1
            );
            (src, "scan_all_with_guarded_oob_gather")
        }
        // Nested distinct-dim `plate t in T` + inner `scan` over `S`
        1 => {
            let src = r"model fuzz_model[seq T, seq S](yt: real[T], ys: real[S]) {
    mu: real ~ normal(0, 2)
    phi: real ~ normal(0, 1)
    sigma: positive ~ half_normal(2)
    plate t in T {
        acc = scan s in S init (mu + yt[t]) with |prev| {
            tanh(phi) * prev + 0.25 * ys[s]
        }
        potential(mu, phi, sigma) += normal_lpdf(yt[t], acc, sigma)
    }
}
"
            .to_string();
            (src, "plate_T_inner_scan_S")
        }
        // Hierarchical Normal-Normal model exercising Pass 1/4/5 + certificates
        _ => {
            let src = r"model fuzz_model[A](ya: real[A]) {
    mu: real ~ normal(0, 2)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    theta: real[A] ~ normal(mu, tau)
    plate a in A {
        ya[a] ~ normal(theta[a], sigma)
    }
    emit theta_sum = sum(theta)
}
"
            .to_string();
            (src, "hierarchical_pass4_pass5")
        }
    };

    GeneratedNum {
        label: format!("num_gen::scan_hier({tag})"),
        source,
        bound,
        data_env,
    }
}

fn gen_num_fp_stabilize_and_nested_select(rng: &mut SplitMix64) -> GeneratedNum {
    let (_, _, _, nt, bound, data_env) = base_data(rng);
    let mode = rng.gen_range(4);
    let (source, tag) = match mode {
        // Pass 1 FP stabilization patterns (`log(1 + exp(x))`, `log(exp(a) + exp(b))`) + nested select
        0 => {
            let src = r"model fuzz_model[A](ya: real[A]) {
    mu: real ~ normal(0, 2)
    beta: real[A] ~ normal(0, 2)
    z1 = log(1.0 + exp(mu))
    z2 = log(exp(mu) + exp(-mu + 0.5))
    plate a in A {
        s = select(beta[a] > 0.0,
            select(mu > 0.0, log(1.0 + exp(beta[a])) + ya[a], log(exp(beta[a]) + exp(mu))),
            -0.5 * beta[a] * beta[a] + 0.1 * ya[a])
        potential(mu, beta) += -0.05 * s
    }
    potential(mu) += -0.05 * (z1 + z2)
    emit fp_sum = z1 + z2
}
"
            .to_string();
            (src, "fp_stabilize_nested_plate_select")
        }
        // Repeated-axis `[A, A]` partial reduction `sum(log_sum_exp(Sq, A), A)` in `.num`
        1 => {
            let src = r"model fuzz_model[A](Sq: real[A, A], ya: real[A]) {
    x: real[A] ~ normal(0, 2)
    row_lse: real[A] = log_sum_exp(Sq, A)
    potential(x) += -0.05 * sum(row_lse + x * ya)
    emit r_sum = sum(row_lse)
}
"
            .to_string();
            (src, "repeated_AA_partial_reduce_num")
        }
        // ARMA-style lag-1 scan with `t == 0` guard protecting `yt[t - 1]`
        2 => {
            let src = format!(
                r"model fuzz_model[seq T](yt: real[T]) {{
    mu: real ~ normal(0, 2)
    phi: interval(-0.85, 0.85) ~ uniform(-0.85, 0.85)
    sigma: positive ~ half_normal(2)
    e0 = yt[0] - mu
    err = scan_all t in T init e0 with |prev| {{
        select(t == 0, e0, yt[t] - (mu + phi * yt[t - 1] + 0.2 * prev))
    }}
    plate t in T {{
        potential(mu, phi, sigma) += normal_lpdf(err[t], 0.0, sigma)
    }}
    emit final_err = err[{last}]
}}
",
                last = nt - 1
            );
            (src, "arma_lag1_guarded_scan")
        }
        // Vector-broadcast `select` with mixed `[A, B]` and `[B]` + mismatched `[B, A]` adversarial
        _ => {
            let bad = rng.gen_bool(1, 3);
            let rhs = if bad { "Mt" } else { "yb" };
            let src = format!(
                r"model fuzz_model[A, B](M: real[A, B], Mt: real[B, A], yb: real[B], flags_a: bool[A]) {{
    w: real[A, B] ~ normal(0, 2)
    z = select(flags_a, M + w, {rhs})
    potential(w) += -0.05 * sum(z)
}}
"
            );
            (
                src,
                if bad {
                    "select_vec_transposed_BA"
                } else {
                    "select_vec_AB_B"
                },
            )
        }
    };
    GeneratedNum {
        label: format!("num_gen::fp_select({tag})"),
        source,
        bound,
        data_env,
    }
}

fn gen_num_adversarial_select_and_supports(rng: &mut SplitMix64) -> GeneratedNum {
    let (_, _, _, _, bound, data_env) = base_data(rng);
    let mode = rng.gen_range(7);
    let (source, tag) = match mode {
        // Dynamic Param-stage boolean logic (`&&`, `||`, `!`) inside `select` with untaken log(-x)
        0 => {
            let src = r"model fuzz_model {
    x: real ~ normal(0, 2)
    y: real ~ normal(0, 2)
    a = select((x > 0.0) && (y > 0.0), log(x) + log(y), x + y)
    b = select(!(x > 0.0), log(-x + 0.01), log(x))
    c = select((x > 0.0) || (y > 0.0), softplus(x + y), log(-(x + y) + 0.01))
    potential(x, y) += -0.05 * (a + b + c)
}
"
            .to_string();
            (src, "dynamic_param_bool_logic_select")
        }
        // `zero_sum` and `unit_vector` constrained supports + truncation `T[lo, hi]`
        1 => {
            let src = r"model fuzz_model[A](ya: real[A]) {
    z: zero_sum[A] ~ normal(0, 2)
    u: unit_vector[A] ~ normal(0, 2)
    mu: real ~ normal(0, 2) | T[-5.0, 5.0]
    sigma: positive ~ half_normal(2)
    plate a in A {
        potential(z, u, mu, sigma) += normal_lpdf(ya[a], mu + z[a] + u[a], sigma)
    }
}
"
            .to_string();
            (src, "zero_sum_unit_vec_trunc")
        }
        // Dynamic vector select `[A]` broadcasting over `[A, B]`
        2 => {
            let src = r"model fuzz_model[A, B](M: real[A, B], yb: real[B]) {
    xa: real[A] ~ normal(0, 2)
    wab: real[A, B] ~ normal(0, 2)
    z = select(xa > 0.0, wab + log(xa) + yb, M - log(-xa + 0.01))
    potential(xa, wab) += -0.05 * sum(z)
}
"
            .to_string();
            (src, "dynamic_vec_select_AB_untaken_log")
        }
        // Short-circuit `&&`/`||` with untaken `log(x)`, `false && (x > 0)`, and `[A] && [A, B]`
        3 => {
            let src = r"model fuzz_model[A, B] {
    x: real ~ normal(0, 2)
    xa: real[A] ~ normal(0, 2)
    wab: real[A, B] ~ normal(0, 2)
    s1 = select((x > 0.0) && (log(x) > -10.0), log(x), -x)
    s2 = select((x < 0.0) || (log(x) > -10.0), x, -x)
    v1 = sum(select(false && (xa > 0.0), 1.0, 2.0))
    v2 = sum(select((xa > 0.0) && (log(xa) > -10.0), log(xa), -xa))
    v3 = sum(select((xa > 0.0) && (wab > 0.0), wab + xa, -wab))
    potential(x, xa, wab) += -0.05 * (s1 + s2 + v1 + v2 + v3)
}
"
            .to_string();
            (src, "short_circuit_bool_and_dim_preserve")
        }
        // Causal `scan_all` under vector `select`
        4 => {
            let src = r"model fuzz_model[seq T] {
    x: real[T] ~ normal(0, 2)
    out = select(x > 0.0, scan_all t in T init 0.0 with |p| { p + log(x[t]) }, -x)
    potential(x) += -0.05 * sum(out)
}
"
            .to_string();
            (src, "causal_scan_all_vector_select")
        }
        // Vector `select` with lane-invariant `sum(xa)` and `expand(1.0, A)`
        5 => {
            let src = r"model fuzz_model[A] {
    xa: real[A] ~ normal(0, 2)
    z1 = select(xa > 0.0, sum(xa) + xa, -xa)
    z2 = select(xa > 0.0, expand(1.0, A), -xa)
    potential(xa) += -0.05 * (sum(z1) + sum(z2))
}
"
            .to_string();
            (src, "vec_select_hoist_sum_and_expand")
        }
        // Parameter-dependent `lower` and `interval` bounds in `.num`
        _ => {
            let src = r"model fuzz_model {
    lo: real ~ normal(0, 1)
    hi: lower(lo + 0.5) ~ normal(lo + 2.0, 1.5)
    mid: interval(lo, hi) ~ normal(0.5 * (lo + hi), 1.0)
    emit span = hi - lo
}
"
            .to_string();
            (src, "param_dependent_bounds")
        }
    };
    GeneratedNum {
        label: format!("num_gen::adv({tag})"),
        source,
        bound,
        data_env,
    }
}

pub(crate) fn generate_num_case(rng: &mut SplitMix64, _idx: usize) -> GeneratedNum {
    match rng.gen_range(5) {
        0 => gen_num_shapes_and_annotations(rng),
        1 => gen_num_control_flow_and_kernels(rng),
        2 => gen_num_scan_and_hierarchical(rng),
        3 => gen_num_fp_stabilize_and_nested_select(rng),
        _ => gen_num_adversarial_select_and_supports(rng),
    }
}
