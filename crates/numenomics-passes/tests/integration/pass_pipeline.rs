//! Pass Pipeline & 3-Surface Conformance Suite (RFC-000 §9.2):
//!
//! 1. Byte-identical `Model` IR SHA-256 hashes across `.num`, R (`model({ ... })`),
//!    and Python (`with model(...)`) via `export_num()`.
//! 2. End-to-end `10,003 → 3 → 10,003` hierarchical schools killer demo:
//!    Pass 2 sufficient stats + Pass 4 `LogQuad`/`BlockDiag` elimination +
//!    trusted Rust certificate replay + Pass 6 bijectors + exact analytic gradient +
//!    exact conditional Gaussian reconstruction `K(q, seed)` + `explain()`.
//! 3. Exact differential Bayes-factorization agreement against zero-shared-kernel
//!    `numenomics-ref` (`log p_joint_ref(θ, α) == log p_marginal(θ) + log p_cond(α | θ)`).
//! 4. Deterministic rejection of corrupted / unsound certificates.

use numenomics_cert::{CertError, RewriteCertificate, verify_certificate};
use numenomics_model::{
    Atom, Constrained, Density, ExprKind, Factor, FactorId, FactorKind, Posterior, SourceSpan,
    Support,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI};
use std::path::PathBuf;
use std::process::Command;

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

fn workspace_root() -> PathBuf {
    // crates/numenomics-passes -> numenomics/
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("numenomics root")
        .to_path_buf()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

fn normal_logpdf(x: f64, mu: f64, sd: f64) -> f64 {
    let z = (x - mu) / sd;
    -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z
}

fn half_normal_logpdf(x: f64, sd: f64) -> f64 {
    let z = x / sd;
    LN_2 - 0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z
}

// ============================================================================
// 1. 3-SURFACE BYTE-IDENTICAL IR HASH PARITY (.num == R == Python)
// ============================================================================

#[test]
fn gate2_three_surface_byte_identical_model_ir_hash() {
    let root = workspace_root();
    let reg = ModuleRegistry::new();

    // Surface 1: Standalone .num
    let model_num = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile .num");
    let hash_num = model_num.content_hash();
    let canon_num = format_source(SCHOOLS_NUM).expect("format .num");

    // Surface 2: R `model({ ... })` + `export_num()`
    let r_ppl = root.join("bindings/numenomics-r/R/ppl.R");
    // Pass the path via an environment variable so Windows backslashes are never
    // interpreted as R string escape sequences (`\a`, `\n`, `\b`).
    let r_script = r#"
source(Sys.getenv("NUMENOMICS_R_PPL"))
schools <- model({
  School <- dim_set()
  Obs    <- dim_set()
  school[Obs] <- data(index(School))
  y[Obs]      <- data(real())
  mu     ~ normal(0, 5)
  tau    ~ half_normal(5) | positive()
  sigma  ~ exponential(1) | positive()
  for (g in School) {
    alpha[g] ~ normal(mu, tau)
  }
  for (i in Obs) {
    observe(y[i] ~ normal(alpha[school[i]], sigma))
  }
  emit(school_mean = alpha)
}, name = "schools", module = "demo.schools")
cat(export_num(schools))
"#;
    match Command::new("Rscript")
        .env("NUMENOMICS_R_PPL", &r_ppl)
        .arg("-e")
        .arg(r_script)
        .output()
    {
        Ok(r_out) => {
            assert!(
                r_out.status.success(),
                "Rscript failed: {}",
                String::from_utf8_lossy(&r_out.stderr)
            );
            // Normalize Windows text-mode stdout CRLF to LF before comparing against `canon_num`.
            let r_exported = String::from_utf8(r_out.stdout)
                .expect("utf8 R output")
                .replace("\r\n", "\n");
            let model_r =
                compile_source(&r_exported, &reg, Some("schools")).expect("compile R export_num");
            let hash_r = model_r.content_hash();
            assert_eq!(
                r_exported, canon_num,
                "R export_num must match canonical .num"
            );
            assert_eq!(
                hash_num, hash_r,
                "R Model IR hash must be byte-identical to .num"
            );
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            // Runners without R (e.g. generic Rust workspace jobs) verify `.num == Python`;
            // dedicated `ppl-test` / `test-ppl` CI installs `r-base-core` and exercises all three surfaces.
        }
        Err(err) => panic!("run Rscript: {err}"),
    }

    // Surface 3: Python `with model(...)` + `export_num()`
    let py_dir = root.join("bindings/numenomics-py");
    let py_script = r#"
from numenomics import model, export_num, Index, Real, Positive, Normal, HalfNormal, Exponential

with model("schools", module="demo.schools") as m:
    School = m.dim_set("School")
    Obs    = m.dim_set("Obs")
    school = m.data("school", Index(School)[Obs])
    y      = m.data("y", Real[Obs])
    mu     = m.rv("mu", Normal(0, 5))
    tau    = m.rv("tau", HalfNormal(5), support=Positive)
    sigma  = m.rv("sigma", Exponential(1), support=Positive)
    with m.plate("g", School) as g:
        alpha = m.rv("alpha", Normal(mu, tau), index=g)
    with m.plate("i", Obs) as i:
        m.observe(y[i], Normal(alpha[school[i]], sigma))
    m.emit("school_mean", alpha)

print(export_num(m), end="")
"#;
    let py_out = Command::new("python3")
        .env("PYTHONPATH", &py_dir)
        .arg("-c")
        .arg(py_script)
        .output()
        .expect("run python3");
    assert!(
        py_out.status.success(),
        "python3 failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    let py_exported = String::from_utf8(py_out.stdout)
        .expect("utf8 Python output")
        .replace("\r\n", "\n");
    let model_py =
        compile_source(&py_exported, &reg, Some("schools")).expect("compile Python export_num");
    let hash_py = model_py.content_hash();

    // Hard assertion: byte-identical canonical .num AND byte-identical SHA-256 Model IR hash!
    assert_eq!(
        py_exported, canon_num,
        "Python export_num must match canonical .num"
    );
    assert_eq!(
        hash_num, hash_py,
        "Python Model IR hash must be byte-identical to .num"
    );
}

// ============================================================================
// 2. THE 10,003 → 3 → 10,003 HIERARCHICAL SCHOOLS KILLER DEMO
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn gate2_killer_demo_10003_to_3_to_10003() {
    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile schools");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.eliminations.len(), 1);
    assert_eq!(plan.post_constrained.state_vars.len(), 3);

    // Build 10,000 schools and 50,000 observations (including 2 unobserved schools with n_g = 0!)
    let n_schools = 10_000usize;
    let n_obs = 50_000usize;
    let mut school_idx = Vec::with_capacity(n_obs);
    let mut y = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        // Map observations into schools 0..9998, leaving schools 9998 and 9999 with n_g = 0
        let g = i % (n_schools - 2);
        school_idx.push(g);
        #[allow(clippy::cast_precision_loss)]
        let yi = 2.0 + 0.5 * ((g % 17) as f64 - 8.0) + 0.3 * ((i % 11) as f64 - 5.0);
        y.push(yi);
    }

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("School".to_owned(), n_schools);
    dim_sizes.insert("Obs".to_owned(), n_obs);

    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("10003 → 3 sampling dimensions  (99.97% reduced)"),
        "unexpected explain output:\n{explanation}"
    );
    assert!(explanation.contains("[pass 2] sufficient_stats"));
    assert!(explanation.contains("[pass 4] logquad.block_diag_eliminate"));
    assert!(explanation.contains("cert=Proved@"));
    assert!(explanation.contains("[pass 5] non_center_chart"));
    assert!(explanation.contains("SKIPPED"));
    assert!(explanation.contains("[pass 6] bijectors"));

    let bound = BoundData::new()
        .with_dim("School", n_schools)
        .with_dim("Obs", n_obs)
        .with_indices("school", &school_idx)
        .with_reals("y", y.clone());

    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind 10k schools");
    assert_eq!(posterior.layout().total_dim, 3);
    assert!(posterior.layout().unconstrained);

    // Evaluate reduced 3D marginal log-density and exact analytic gradient at unconstrained q
    let mu = 1.75_f64;
    let tau = 1.4_f64;
    let sigma = 0.85_f64;
    let q = [mu, tau.ln(), sigma.ln()];
    let mut g_analytic = [0.0_f64; 3];

    let mut eval = posterior.evaluator();
    let logp = eval
        .value_grad(&q, &mut g_analytic)
        .as_finite()
        .expect("finite reduced logp");

    // Cross-check exact analytic gradient against central finite differences on the reduced evaluator
    // (logp magnitude is ~O(1e5) over 50k observations, so eps = 1e-5 balances truncation & cancellation)
    let eps = 1e-5;
    let mut dummy_g = [0.0_f64; 3];
    for j in 0..3 {
        let mut qp = q;
        let mut qm = q;
        qp[j] += eps;
        qm[j] -= eps;
        let lp = eval
            .value_grad(&qp, &mut dummy_g)
            .as_finite()
            .expect("plus");
        let lm = eval
            .value_grad(&qm, &mut dummy_g)
            .as_finite()
            .expect("minus");
        let g_fd = (lp - lm) / (2.0 * eps);
        let rel_tol = 1e-6 * (1.0 + g_analytic[j].abs());
        assert_close(
            g_analytic[j],
            g_fd,
            rel_tol,
            &format!("10k schools analytic vs FD grad[{j}]"),
        );
    }

    // Independent closed-form marginal check across all 10,000 schools
    let mut n_g = vec![0usize; n_schools];
    let mut sum_y = vec![0.0; n_schools];
    let mut sum_y2 = vec![0.0; n_schools];
    for (&g, &yi) in school_idx.iter().zip(&y) {
        n_g[g] += 1;
        sum_y[g] += yi;
        sum_y2[g] += yi * yi;
    }
    let mut expected = normal_logpdf(mu, 0.0, 5.0)
        + half_normal_logpdf(tau, 5.0)
        + (1.0_f64.ln() - sigma)
        + tau.ln()
        + sigma.ln(); // Pass 6 Exp bijector Jacobians
    let inv_tau2 = 1.0 / (tau * tau);
    let inv_sig2 = 1.0 / (sigma * sigma);
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    for g in 0..n_schools {
        #[allow(clippy::cast_precision_loss)]
        let ng = n_g[g] as f64;
        let p_g = inv_tau2 + ng * inv_sig2;
        let b_g = mu * inv_tau2 + sum_y[g] * inv_sig2;
        let c_g = -0.5 * mu * mu * inv_tau2
            - tau.ln()
            - half_ln_2pi
            - 0.5 * sum_y2[g] * inv_sig2
            - ng * (sigma.ln() + half_ln_2pi);
        expected += 0.5 * b_g * b_g / p_g + half_ln_2pi - 0.5 * p_g.ln() + c_g;
    }
    assert_close(logp, expected, 1e-8, "10k schools reduced marginal logp");

    // Exact conditional reconstruction K(q, seed): 3 → 10,003 draws + emit `school_mean`
    let draw = posterior.reconstruct(&q, 42).expect("reconstruct 10,003");
    assert_close(draw.values["mu"][0], mu, 1e-12, "reconstructed mu");
    assert_close(draw.values["tau"][0], tau, 1e-12, "reconstructed tau");
    assert_close(draw.values["sigma"][0], sigma, 1e-12, "reconstructed sigma");
    assert_eq!(draw.values["alpha"].len(), n_schools);
    assert_eq!(draw.values["school_mean"], draw.values["alpha"]);

    // Verify unobserved schools (n_g = 0) have exact prior conditional moments (mu, tau)
    let moments = posterior.conditional_moments(&q, 0).expect("moments");
    assert_close(
        moments[n_schools - 1].0,
        mu,
        1e-12,
        "unobserved school mean",
    );
    assert_close(moments[n_schools - 1].1, tau, 1e-12, "unobserved school sd");

    // Standardized residuals z_g = (alpha_g - mean_g) / sd_g across 10,000 independent draws
    // must follow N(0, 1) (mean ≈ 0, var ≈ 1 within 4 standard errors)
    let zs: Vec<f64> = draw.values["alpha"]
        .iter()
        .zip(&moments)
        .map(|(&a, &(m, s))| (a - m) / s)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let z_mean = zs.iter().sum::<f64>() / (zs.len() as f64);
    #[allow(clippy::cast_precision_loss)]
    let z_var = zs.iter().map(|&z| (z - z_mean).powi(2)).sum::<f64>() / (zs.len() as f64);
    assert!(
        z_mean.abs() < 0.05,
        "reconstructed z_mean={z_mean} too far from 0"
    );
    assert!(
        (z_var - 1.0).abs() < 0.06,
        "reconstructed z_var={z_var} too far from 1"
    );
}

// ============================================================================
// 3. EXACT DIFFERENTIAL AGREEMENT AGAINST ZERO-SHARED-KERNEL REF INTERPRETER
// ============================================================================

#[test]
fn gate2_differential_bayes_factorization_against_ref_interpreter() {
    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile");

    let n_schools = 5usize;
    let school_idx = vec![0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 4];
    let y = vec![
        1.2, 0.8, 1.5, -0.4, -0.9, 2.1, 1.9, 2.4, 1.7, 0.3, -1.5, -1.1,
    ];
    let n_obs = y.len();

    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new()
        .with_dim("School", n_schools)
        .with_dim("Obs", n_obs)
        .with_indices("school", &school_idx)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind");

    let mu = 0.6_f64;
    let tau = 1.3_f64;
    let sigma = 0.7_f64;
    let q = [mu, tau.ln(), sigma.ln()];

    // Evaluate reduced unconstrained marginal logp, then subtract Pass 6 Jacobian (ln tau + ln sigma)
    let mut g = [0.0; 3];
    let logp_unconstrained = posterior
        .evaluator()
        .value_grad(&q, &mut g)
        .as_finite()
        .expect("finite");
    let logp_marginal_constrained = logp_unconstrained - tau.ln() - sigma.ln();
    let moments = posterior.conditional_moments(&q, 0).expect("moments");

    // Exact measure-level Bayes identity:
    //   log p_ref_joint(θ, α) == log p_marginal(θ) + log p_cond(α | θ)
    // must hold for EVERY arbitrary α!
    let ref_data = DataEnv::new()
        .with_dim("School", n_schools)
        .with_dim("Obs", n_obs)
        .with_indices("school", &school_idx)
        .with_reals("y", y);
    let interp = RefInterpreter::new(&model);

    for test_alpha in [
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.1, -0.5, 2.0, 0.2, -1.3],
        vec![-3.2, 4.7, 0.1, -2.5, 3.8],
    ] {
        let ref_params = ParamEnv::new()
            .with_real("mu", mu)
            .with_real("tau", tau)
            .with_real("sigma", sigma)
            .with_reals("alpha", test_alpha.clone());
        let logp_joint_ref = interp
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("ref joint");

        let logp_cond: f64 = test_alpha
            .iter()
            .zip(&moments)
            .map(|(&a, &(m, s))| normal_logpdf(a, m, s))
            .sum();

        assert_close(
            logp_joint_ref,
            logp_marginal_constrained + logp_cond,
            1e-12,
            "exact Bayes factorization vs zero-shared-kernel ref",
        );
    }
}

// ============================================================================
// 4. CORRUPTED & UNSOUND CERTIFICATE REJECTION TESTS (HARD EXIT CRITERION)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn gate2_deterministically_rejects_corrupted_and_unsound_certificates() {
    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let elim = &plan.eliminations[0];
    let pre = &plan.pre_density;
    let post = &plan.post_constrained;
    let valid_cert = &elim.certificate;

    // Sanity: uncorrupted certificate passes
    verify_certificate(pre, post, valid_cert).expect("valid cert must pass");

    // Attack 1: Single-bit flip in digest
    let mut flipped_digest = valid_cert.clone();
    flipped_digest.digest.0[0] ^= 0x01;
    assert_eq!(
        verify_certificate(pre, post, &flipped_digest),
        Err(CertError::DigestMismatch)
    );

    // Attack 2: Corrupted pre_density_hash (even after re-sealing digest!)
    let mut bad_pre_hash = valid_cert.pre_density_hash;
    bad_pre_hash.0[3] ^= 0xff;
    let forged_pre = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        valid_cert.theorem.clone(),
        valid_cert.model_hash,
        bad_pre_hash,
        valid_cert.post_density_hash,
        valid_cert.witness.clone(),
    );
    assert_eq!(
        verify_certificate(pre, post, &forged_pre),
        Err(CertError::PreDensityHashMismatch)
    );

    // Attack 3: Corrupted post_density_hash (re-sealed)
    let mut bad_post_hash = valid_cert.post_density_hash;
    bad_post_hash.0[7] ^= 0x42;
    let forged_post = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        valid_cert.theorem.clone(),
        valid_cert.model_hash,
        valid_cert.pre_density_hash,
        bad_post_hash,
        valid_cert.witness.clone(),
    );
    assert_eq!(
        verify_certificate(pre, post, &forged_post),
        Err(CertError::PostDensityHashMismatch)
    );

    // Attack 4: Forged Lean theorem name (re-sealed)
    let forged_thm = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        "NumenomicsPPL.fake_unsound_theorem",
        valid_cert.model_hash,
        valid_cert.pre_density_hash,
        valid_cert.post_density_hash,
        valid_cert.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(pre, post, &forged_thm),
        Err(CertError::UnknownTheorem { .. })
    ));

    // Attack 5: Unsound elimination when another factor leaks a reference to `alpha`
    let mut leaky_pre: Density<Constrained> = pre.clone();
    let alpha_ref = leaky_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(elim.eliminated_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let extra_factor = Factor {
        id: FactorId(999),
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: alpha_ref,
            scope: vec![elim.eliminated_var],
            role: numenomics_model::PotentialRole::Raw,
        },
        modifier: None,
        span: SourceSpan::SYNTHETIC,
    };
    leaky_pre.factors.push(extra_factor.clone());
    let mut leaky_post = post.clone();
    leaky_post.factors.push(extra_factor);

    let forged_leaky = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        valid_cert.theorem.clone(),
        leaky_pre.model_hash,
        leaky_pre.content_hash(),
        leaky_post.content_hash(),
        valid_cert.witness.clone(),
    );
    assert_eq!(
        verify_certificate(&leaky_pre, &leaky_post, &forged_leaky),
        Err(CertError::LeakedVariableReference(elim.eliminated_var))
    );

    // Attack 6: Unproved strict positivity (`sigma` declared `Real` instead of `Lower(0)`)
    let mut non_pos_pre = pre.clone();
    for v in &mut non_pos_pre.state_vars {
        if v.name == "sigma" {
            v.ty.support = Support::Real;
        }
    }
    let mut non_pos_post = post.clone();
    for v in &mut non_pos_post.state_vars {
        if v.name == "sigma" {
            v.ty.support = Support::Real;
        }
    }
    let forged_non_pos = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        valid_cert.theorem.clone(),
        non_pos_pre.model_hash,
        non_pos_pre.content_hash(),
        non_pos_post.content_hash(),
        valid_cert.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(&non_pos_pre, &non_pos_post, &forged_non_pos),
        Err(CertError::UnprovedPositiveDefiniteness(_))
    ));
}

// ============================================================================
// 5. PASS 5 AUTOMATIC NON-CENTERING ON HIERARCHICAL LOGISTIC FUNNEL
// ============================================================================

const SCHOOLS_LOGIT_NUM: &str = r"
module demo.schools_logit

model schools_logit[School, Obs: nested(School, school)](
    school: index[School][Obs],
    y: int[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
    emit school_effect = alpha
}
";

#[test]
#[allow(clippy::too_many_lines)]
fn gate4_pass5_automatic_non_centering_logistic_funnel() {
    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_LOGIT_NUM, &reg, Some("schools_logit"))
        .expect("compile schools_logit");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert!(
        plan.eliminations.is_empty(),
        "non-conjugate bernoulli_logit must not be eliminated by Pass 4"
    );
    assert_eq!(
        plan.non_centerings.len(),
        1,
        "Pass 5 must automatically non-center hierarchical Gaussian funnel"
    );
    let nc = &plan.non_centerings[0];
    assert_eq!(nc.centered_name, "alpha");
    assert_eq!(nc.non_centered_name, "alpha_z");
    verify_certificate(&plan.pre_density, &plan.post_constrained, &nc.certificate)
        .expect("Pass 5 certificate must pass trusted replay");

    let n_schools = 5usize;
    let school_idx = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let y: Vec<i64> = vec![1, 0, 1, 1, 0, 0, 1, 0, 1, 1];
    let n_obs = y.len();

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("School".to_owned(), n_schools);
    dim_sizes.insert("Obs".to_owned(), n_obs);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("[pass 5] non_center_chart"),
        "expected Pass 5 in explain:\n{explanation}"
    );
    assert!(explanation.contains("FIRED"));
    assert!(explanation.contains("cert=Proved@"));
    assert!(explanation.contains("non-centered reconstruction enabled"));

    let bound = BoundData::new()
        .with_dim("School", n_schools)
        .with_dim("Obs", n_obs)
        .with_indices("school", &school_idx)
        .with_ints("y", y.clone());
    let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind non-centered");
    assert_eq!(posterior.layout().total_dim, 2 + n_schools);

    let mu = 0.35_f64;
    let tau = 1.25_f64;
    let z = vec![-0.8, 0.4, 1.1, -0.3, 0.6];
    let mut q = vec![mu, tau.ln()];
    q.extend_from_slice(&z);

    let mut g_analytic = vec![0.0_f64; q.len()];
    let mut eval = posterior.evaluator();
    let logp_unconstrained = eval
        .value_grad(&q, &mut g_analytic)
        .as_finite()
        .expect("finite non-centered logp");

    // Cross-check exact analytic gradient vs central finite differences
    let eps = 1e-6;
    let mut dummy_g = vec![0.0_f64; q.len()];
    for j in 0..q.len() {
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[j] += eps;
        qm[j] -= eps;
        let lp = eval
            .value_grad(&qp, &mut dummy_g)
            .as_finite()
            .expect("plus");
        let lm = eval
            .value_grad(&qm, &mut dummy_g)
            .as_finite()
            .expect("minus");
        let g_fd = (lp - lm) / (2.0 * eps);
        assert_close(
            g_analytic[j],
            g_fd,
            1e-6 * (1.0 + g_analytic[j].abs()),
            &format!("non-centered analytic vs FD grad[{j}]"),
        );
    }

    // Differential identity vs zero-shared-kernel `numenomics-ref`:
    //   logp_nc_constrained(mu, tau, z) - G * ln(tau) == logp_ref(mu, tau, mu + tau * z)
    let logp_nc_constrained = logp_unconstrained - tau.ln();
    let nc_jac = posterior.non_center_jacobian(&q).expect("nc jacobian");
    #[allow(clippy::cast_precision_loss)]
    assert_close(nc_jac, (n_schools as f64) * tau.ln(), 1e-14, "nc jac");

    let alpha: Vec<f64> = z.iter().map(|&zg| mu + tau * zg).collect();
    let ref_data = DataEnv::new()
        .with_dim("School", n_schools)
        .with_dim("Obs", n_obs)
        .with_indices("school", &school_idx)
        .with_ints("y", y);
    let ref_params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("tau", tau)
        .with_reals("alpha", alpha.clone());
    let logp_ref = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("ref logp");

    assert_close(
        logp_nc_constrained - nc_jac,
        logp_ref,
        1e-12,
        "Pass 5 non-centered log-density + Jacobian == ref log-density",
    );

    // Deterministic reconstruction K(q, seed): exact `alpha[g] = mu + tau * z[g]`
    let draw = posterior.reconstruct(&q, 7).expect("reconstruct");
    assert_close(draw.values["mu"][0], mu, 1e-12, "reconstructed mu");
    assert_close(draw.values["tau"][0], tau, 1e-12, "reconstructed tau");
    for g in 0..n_schools {
        assert_close(
            draw.values["alpha"][g],
            alpha[g],
            1e-12,
            &format!("reconstructed alpha[{g}]"),
        );
    }
    assert_eq!(draw.values["school_effect"], draw.values["alpha"]);

    // Tamper tests: digest flip and unproved positivity must be rejected
    let mut bad_digest = nc.certificate.clone();
    bad_digest.digest.0[0] ^= 0x80;
    assert_eq!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_digest),
        Err(CertError::DigestMismatch)
    );

    let mut non_pos_pre = plan.pre_density.clone();
    let mut non_pos_post = plan.post_constrained.clone();
    for v in &mut non_pos_pre.state_vars {
        if v.name == "tau" {
            v.ty.support = Support::Real;
        }
    }
    for v in &mut non_pos_post.state_vars {
        if v.name == "tau" {
            v.ty.support = Support::Real;
        }
    }
    let forged = RewriteCertificate::seal(
        nc.certificate.rule_id.clone(),
        nc.certificate.theorem.clone(),
        non_pos_pre.model_hash,
        non_pos_pre.content_hash(),
        non_pos_post.content_hash(),
        nc.certificate.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(&non_pos_pre, &non_pos_post, &forged),
        Err(CertError::UnprovedPositiveDefiniteness(_))
    ));
}

// ============================================================================
// 6. PASS 4 GDSEM/DFLVM LATENT-TO-SCALE NON-COLLAPSE GUARD
// ============================================================================

const GDSEM_SCALE_NUM: &str = r"
module demo.gdsem_scale

model gdsem_scale[School, Obs](school: index[School][Obs], y: real[Obs]) {
    beta ~ normal(0, 5)
    plate g in School {
        alpha[g] ~ normal(0, 1)
    }
    plate i in Obs {
        observe y[i] ~ normal(beta, exp(alpha[school[i]]))
    }
}
";

#[test]
fn gate5a_pass4_gdsem_latent_to_scale_guard_skips_collapse() {
    let reg = ModuleRegistry::new();
    let model = compile_source(GDSEM_SCALE_NUM, &reg, Some("gdsem_scale")).expect("compile gdsem");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    assert!(
        plan.eliminations.is_empty(),
        "Pass 4 must NOT eliminate latent variable feeding into heteroscedastic scale"
    );

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("School".to_owned(), 4);
    dim_sizes.insert("Obs".to_owned(), 12);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("[pass 4] logquad.block_diag_eliminate"),
        "expected Pass 4 entry in explain:\n{explanation}"
    );
    assert!(
        explanation.contains("SKIPPED"),
        "expected Pass 4 SKIPPED status in explain:\n{explanation}"
    );
    assert!(
        explanation.contains("GDSEM/heteroscedastic coupling"),
        "expected explicit GDSEM guard reason in explain:\n{explanation}"
    );
}

#[test]
fn gate5a_cert_rejects_leaked_var_in_dist_modifier() {
    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let elim = &plan.eliminations[0];
    let valid_cert = &elim.certificate;

    let mut mod_pre = plan.pre_density.clone();
    let alpha_ref = mod_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(elim.eliminated_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let extra_val = mod_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(0.5)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let extra_mu = mod_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let extra_sd = mod_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let mod_factor = Factor {
        id: FactorId(998),
        plates: Vec::new(),
        kind: FactorKind::Dist {
            family: numenomics_model::DistFamily::Normal,
            value: extra_val,
            args: vec![extra_mu, extra_sd],
            role: numenomics_model::FactorRole::Observed,
        },
        modifier: Some(numenomics_model::DistModifier::Trunc(
            numenomics_model::Bounds {
                lo: Some(alpha_ref),
                hi: None,
            },
        )),
        span: SourceSpan::SYNTHETIC,
    };
    mod_pre.factors.push(mod_factor.clone());
    let mut mod_post = plan.post_constrained.clone();
    mod_post.factors.push(mod_factor);

    let forged = RewriteCertificate::seal(
        valid_cert.rule_id.clone(),
        valid_cert.theorem.clone(),
        mod_pre.model_hash,
        mod_pre.content_hash(),
        mod_post.content_hash(),
        valid_cert.witness.clone(),
    );
    assert_eq!(
        verify_certificate(&mod_pre, &mod_post, &forged),
        Err(CertError::LeakedVariableReference(elim.eliminated_var))
    );
}

// ============================================================================
// 7. PASS 6 MULTI-DIMENSIONAL BIJECTORS & ANALYTIC GRADIENTS
// ============================================================================

const BIJECTORS_ORDERED_NUM: &str = r"
module demo.bij_ordered

model bij_ordered[K]() {
    c: ordered[K] ~ normal(0, 5)
}
";

const BIJECTORS_SIMPLEX_NUM: &str = r"
module demo.bij_simplex

model bij_simplex[K]() {
    pi: simplex[K] ~ dirichlet(ones(K))
}
";

const BIJECTORS_ZERO_SUM_NUM: &str = r"
module demo.bij_zero_sum

model bij_zero_sum[K]() {
    b: zero_sum[K] ~ normal(0, 2)
}
";

const BIJECTORS_CHOL_CORR_NUM: &str = r"
module demo.bij_chol_corr

model bij_chol_corr[K]() {
    L: chol_corr[K] ~ lkj_corr_chol(2.5)
}
";

fn verify_bijector_grad_fd(posterior: &ReducedPosterior, q: &[f64], label: &str) {
    let mut eval = posterior.evaluator();
    let mut g_analytic = vec![0.0_f64; q.len()];
    let _ = eval
        .value_grad(q, &mut g_analytic)
        .as_finite()
        .unwrap_or_else(|| panic!("{label}: expected finite logp"));

    let eps = 1e-6;
    let mut dummy = vec![0.0_f64; q.len()];
    for j in 0..q.len() {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += eps;
        qm[j] -= eps;
        let lp = eval
            .value_grad(&qp, &mut dummy)
            .as_finite()
            .expect("finite plus");
        let lm = eval
            .value_grad(&qm, &mut dummy)
            .as_finite()
            .expect("finite minus");
        let g_fd = (lp - lm) / (2.0 * eps);
        assert_close(
            g_analytic[j],
            g_fd,
            1e-6 * (1.0 + g_analytic[j].abs()),
            &format!("{label} grad[{j}]"),
        );
    }
}

#[test]
fn gate5a_pass6_ordered_simplex_zerosum_cholcorr_bijectors() {
    let reg = ModuleRegistry::new();

    // 1. OrderedExp (K = 4)
    {
        let model = compile_source(BIJECTORS_ORDERED_NUM, &reg, Some("bij_ordered"))
            .expect("compile ordered");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan ordered");
        let bound = BoundData::new().with_dim("K", 4);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind ordered");
        assert_eq!(post.layout().total_dim, 4);
        assert_eq!(post.constrained_dim(), 4);

        let q = [-1.2, -0.4, 0.3, 0.7];
        let (x, _) = post.forward_transform(&q).expect("ordered fwd");
        for i in 1..4 {
            assert!(x[i] > x[i - 1], "ordered invariant failed: {x:?}");
        }
        let q_rt = post.inverse_transform(&x).expect("ordered inv");
        for (a, b) in q_rt.iter().zip(&q) {
            assert_close(*a, *b, 1e-12, "ordered round-trip");
        }
        verify_bijector_grad_fd(&post, &q, "OrderedExp[4]");
    }

    // 2. Simplex (K = 4, u_dim = 3)
    {
        let model = compile_source(BIJECTORS_SIMPLEX_NUM, &reg, Some("bij_simplex"))
            .expect("compile simplex");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan simplex");
        let bound = BoundData::new().with_dim("K", 4);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind simplex");
        assert_eq!(post.layout().total_dim, 3);
        assert_eq!(post.constrained_dim(), 4);

        let q = [0.5, -0.7, 1.1];
        let (x, _) = post.forward_transform(&q).expect("simplex fwd");
        assert!(x.iter().all(|&v| v > 0.0), "simplex positivity: {x:?}");
        let sum: f64 = x.iter().sum();
        assert_close(sum, 1.0, 1e-12, "simplex sum == 1");

        let q_rt = post.inverse_transform(&x).expect("simplex inv");
        for (a, b) in q_rt.iter().zip(&q) {
            assert_close(*a, *b, 1e-12, "simplex round-trip");
        }
        verify_bijector_grad_fd(&post, &q, "Simplex[4]");
    }

    // 3. ZeroSum (K = 5, u_dim = 4)
    {
        let model = compile_source(BIJECTORS_ZERO_SUM_NUM, &reg, Some("bij_zero_sum"))
            .expect("compile zero_sum");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan zero_sum");
        let bound = BoundData::new().with_dim("K", 5);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind zero_sum");
        assert_eq!(post.layout().total_dim, 4);
        assert_eq!(post.constrained_dim(), 5);

        let q = [0.9, -1.3, 0.4, -0.2];
        let (x, log_jac) = post.forward_transform(&q).expect("zero_sum fwd");
        assert_close(log_jac, 0.0, 1e-14, "zero_sum isometry log|J| == 0");
        let sum: f64 = x.iter().sum();
        assert_close(sum, 0.0, 1e-12, "zero_sum sum == 0");

        let q_rt = post.inverse_transform(&x).expect("zero_sum inv");
        for (a, b) in q_rt.iter().zip(&q) {
            assert_close(*a, *b, 1e-12, "zero_sum round-trip");
        }
        verify_bijector_grad_fd(&post, &q, "ZeroSum[5]");
    }

    // 4. CholCorr (K = 4, u_dim = 6, c_dim = 16)
    {
        let k = 4usize;
        let model = compile_source(BIJECTORS_CHOL_CORR_NUM, &reg, Some("bij_chol_corr"))
            .expect("compile chol_corr");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan chol_corr");
        let bound = BoundData::new().with_dim("K", k);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind chol_corr");
        assert_eq!(post.layout().total_dim, 6);
        assert_eq!(post.constrained_dim(), 16);

        let q = [0.4, -0.6, 0.8, 0.25, -0.9, 0.5];
        let (mat, _) = post.forward_transform(&q).expect("chol_corr fwd");
        for row in 0..k {
            assert!(mat[row * k + row] > 0.0, "chol_corr positive diag");
            for col in (row + 1)..k {
                assert_close(mat[row * k + col], 0.0, 1e-14, "chol_corr lower-tri");
            }
            let row_norm_sq: f64 = (0..k).map(|col| mat[row * k + col].powi(2)).sum();
            assert_close(
                row_norm_sq,
                1.0,
                1e-12,
                "chol_corr unit row norm (L L^T diag)",
            );
        }

        let q_rt = post.inverse_transform(&mat).expect("chol_corr inv");
        for (a, b) in q_rt.iter().zip(&q) {
            assert_close(*a, *b, 1e-12, "chol_corr round-trip");
        }
        verify_bijector_grad_fd(&post, &q, "CholCorr[4]");
    }
}

// ============================================================================
// 8. EXPANDED SCALAR PRIORS PARITY vs `numenomics-ref` + FD GRAD
// ============================================================================

const EXPANDED_PRIORS_NUM: &str = r"
module demo.expanded_priors

model expanded_priors() {
    g: positive ~ gamma(2.5, 1.3)
    ig: positive ~ inv_gamma(3.2, 1.7)
    b: unit ~ beta(0.4, 2.8)
    ln_x: positive ~ log_normal(-0.3, 0.9)
    c ~ cauchy(1.2, 0.8)
    hst: positive ~ half_student_t(3.5, 1.4)
    u: unit ~ uniform(0, 1)
}
";

#[test]
fn gate5a_expanded_scalar_priors_match_ref_and_analytic_grad() {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(EXPANDED_PRIORS_NUM, &reg, Some("expanded_priors")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new();
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    assert_eq!(post.layout().total_dim, 7);

    // Constrained parameter values
    let g_val = 1.8_f64;
    let ig_val = 0.75_f64;
    let b_val = 0.28_f64;
    let ln_val = 1.35_f64;
    let c_val = 0.45_f64;
    let hst_val = 0.9_f64;
    let u_val = 0.62_f64;

    let theta = [g_val, ig_val, b_val, ln_val, c_val, hst_val, u_val];
    let q = post.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = post.forward_transform(&q).expect("forward");

    let mut eval = post.evaluator();
    let mut g_analytic = [0.0_f64; 7];
    let logp_unconstrained = eval
        .value_grad(&q, &mut g_analytic)
        .as_finite()
        .expect("finite logp");

    let ref_data = DataEnv::new();
    let ref_params = ParamEnv::new()
        .with_real("g", g_val)
        .with_real("ig", ig_val)
        .with_real("b", b_val)
        .with_real("ln_x", ln_val)
        .with_real("c", c_val)
        .with_real("hst", hst_val)
        .with_real("u", u_val);
    let logp_ref = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("ref logp");

    assert_close(
        logp_unconstrained - log_jac,
        logp_ref,
        1e-7,
        "expanded scalar priors vs numenomics-ref",
    );

    verify_bijector_grad_fd(&post, &q, "expanded_scalar_priors");
}
