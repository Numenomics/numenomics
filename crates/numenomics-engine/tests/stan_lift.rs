//! `lift_stan_model` with a script in place of `stanc`.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};

use numenomics_engine::cascade::{V06RunConfig, run_cascade_v06_with_model};
use numenomics_engine::ir::DensityScratch;
use numenomics_engine::stan_lift::{StanLift, StanSource, lift_stan_model};
use numenomics_engine::vnext::FnTarget;

/// `x ~ std_normal()`, as `stanc --debug-mir` prints it without the metadata.
const MIR: &str = "((functions_block ()) (input_vars ()) (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (StanLib std_normal_lpdf (FnLpdf true)) ((Var x))))))
 (output_vars
  ((x <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters)
    (out_trans Identity))))))";

/// Centered hierarchical normal model:
/// `mu ~ normal(0, 2); log_tau ~ normal(0, 1); theta ~ normal(mu, exp(log_tau)); y ~ normal(theta, 1)`.
const HIERARCHICAL_MIR: &str = "((functions_block ())
 (input_vars
  ((J <opaque> SInt)
   (y <opaque> (SVector AoS (Var J)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id J) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var J)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id log_tau) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id theta) (decl_type (Sized (SVector AoS (Var J)))) (initialize Default))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf true)) ((Var mu) (Lit Real 0) (Lit Real 2))))
   (TargetPE (FunApp (StanLib std_normal_lpdf (FnLpdf true)) ((Var log_tau))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf true))
              ((Var theta) (Var mu) (FunApp (StanLib exp) ((Var log_tau))))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf true)) ((Var y) (Var theta) (Lit Real 1))))))
 (output_vars
  ((mu <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (log_tau <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (theta <opaque> ((out_unconstrained_st (SVector AoS (Var J))) (out_constrained_st (SVector AoS (Var J))) (out_block Parameters) (out_trans Identity))))))";

/// Stan MIR calling an unsupported opaque function (lifts to L1 only; cannot compile density).
const UNSUPPORTED_MIR: &str = "((functions_block
  (((fdrt (ReturnType (UReal)))
    (fdname custom_ode_step)
    (fdsuffix Fun_kind_none)
    (fdargs ((AutoDiffable k (UReal))))
    (fdbody (Some (Block ((Return (Some (FunApp (StanLib unknown_ode_op) ((Var k)))))))))
    (fdloc <opaque>))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id k) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (UserDefined custom_ode_step Fun_kind_none) ((Var k))))))
 (output_vars
  ((k <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters)
    (out_trans Identity))))))";

struct Setup {
    dir: PathBuf,
}

impl Setup {
    /// `stanc` logs each call and prints [`MIR`], or fails if the program contains `bad`.
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("numenomics-lift-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("out.mir"), MIR).unwrap();
        let script = format!(
            "#!/bin/sh\necho call >> '{0}/calls'\nif grep -q bad \"$2\"; then echo 'Syntax error' >&2; exit 1; fi\ncat '{0}/out.mir'\n",
            dir.display()
        );
        fs::write(dir.join("stanc"), script).unwrap();
        fs::set_permissions(dir.join("stanc"), fs::Permissions::from_mode(0o755)).unwrap();
        Self { dir }
    }

    fn lift(&self, program: &str, cache: &Path) -> Result<StanLift, String> {
        let file = self.dir.join("model.stan");
        fs::write(&file, program).unwrap();
        let source = StanSource::Stan {
            file: &file,
            stanc: Some(&self.dir.join("stanc")),
            cache_dir: Some(cache),
        };
        lift_stan_model(source, None)
    }

    fn calls(&self) -> usize {
        fs::read_to_string(self.dir.join("calls")).map_or(0, |s| s.lines().count())
    }
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn the_same_program_is_compiled_once() {
    let s = Setup::new("cache");
    let cache = s.dir.join("cache");
    let lift = s.lift("first", &cache).unwrap();
    assert!(lift.compiles);
    assert_eq!(lift.model.dim, 1);
    s.lift("first", &cache).unwrap();
    assert_eq!(s.calls(), 1);
    s.lift("second", &cache).unwrap();
    assert_eq!(s.calls(), 2);
    // The files that a program includes are not part of the key.
    s.lift("#include <x.stan>", &cache).unwrap();
    s.lift("#include <x.stan>", &cache).unwrap();
    assert_eq!(s.calls(), 4);
    assert_eq!(fs::metadata(&cache).unwrap().mode() & 0o777, 0o700);
}

#[test]
fn a_symlink_is_not_used_as_cache() {
    let s = Setup::new("symlink");
    let elsewhere = s.dir.join("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    let link = s.dir.join("link");
    symlink(&elsewhere, &link).unwrap();
    s.lift("model", &link).unwrap();
    assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
}

#[test]
fn failures_have_a_reason() {
    let s = Setup::new("failures");
    let cache = s.dir.join("cache");
    let reason = |r: Result<StanLift, String>| r.expect_err("must fail");
    assert_eq!(reason(s.lift("bad", &cache)), "stanc failed: Syntax error");
    let missing = s.dir.join("missing.stan");
    let source = StanSource::Stan {
        file: &missing,
        stanc: None,
        cache_dir: Some(&cache),
    };
    assert!(reason(lift_stan_model(source, None)).starts_with("cannot read"));
    // Truncated and empty output of the compiler.
    for text in [&MIR[..MIR.len() / 2], ""] {
        fs::write(s.dir.join("out.mir"), text).unwrap();
        assert_ne!(reason(s.lift("#include", &cache)), "");
    }
    let mir = s.dir.join("out.mir");
    fs::write(&mir, MIR).unwrap();
    let source = StanSource::Mir {
        file: &mir,
        info: None,
    };
    assert!(lift_stan_model(source, Some("{}")).is_ok());
    assert_ne!(reason(lift_stan_model(source, Some("{\"N\":"))), "");
    assert!(reason(lift_stan_model(source, Some("/no/data.json"))).starts_with("cannot read"));

    // Empty path returns clean Err rather than panicking.
    let empty_source = StanSource::Stan {
        file: Path::new(""),
        stanc: None,
        cache_dir: Some(&cache),
    };
    assert!(reason(lift_stan_model(empty_source, None)).starts_with("cannot read"));
}

fn hierarchical_lp(y: [f64; 2], x: &[f64]) -> f64 {
    let (mu, lt, t0, t1) = (x[0], x[1], x[2], x[3]);
    let inv_tau2 = (-2.0 * lt).exp();
    -0.5 * (mu / 2.0).powi(2)
        - 0.5 * lt * lt
        - 2.0 * lt
        - 0.5 * inv_tau2 * ((t0 - mu).powi(2) + (t1 - mu).powi(2))
        - 0.5 * (y[0] - t0).powi(2)
        - 0.5 * (y[1] - t1).powi(2)
}

fn hierarchical_lp_grad(y: [f64; 2], x: &[f64], g: &mut [f64]) -> f64 {
    let (mu, lt, t0, t1) = (x[0], x[1], x[2], x[3]);
    let inv_tau2 = (-2.0 * lt).exp();
    let d0 = t0 - mu;
    let d1 = t1 - mu;
    g[0] = -0.25 * mu + inv_tau2 * (d0 + d1);
    g[1] = -lt - 2.0 + inv_tau2 * (d0 * d0 + d1 * d1);
    g[2] = -inv_tau2 * d0 + (y[0] - t0);
    g[3] = -inv_tau2 * d1 + (y[1] - t1);
    hierarchical_lp(y, x)
}

#[test]
fn hierarchical_lifted_density_matches_oracle_to_machine_precision_and_activates() {
    let s = Setup::new("hierarchical");
    let mir = s.dir.join("hier.mir");
    fs::write(&mir, HIERARCHICAL_MIR).unwrap();
    let y = [1.5_f64, -0.5_f64];
    let data = r#"{"J": 2, "y": [1.5, -0.5]}"#;

    let lift = lift_stan_model(
        StanSource::Mir {
            file: &mir,
            info: None,
        },
        Some(data),
    )
    .expect("hierarchical MIR must lift");
    assert!(
        lift.compiles,
        "hierarchical MIR must compile to CompiledDensity"
    );
    assert_eq!(lift.model.dim, 4);

    let oracle_lp = move |x: &[f64]| hierarchical_lp(y, x);
    let oracle_lp_grad = move |x: &[f64], g: &mut [f64]| hierarchical_lp_grad(y, x, g);

    // Machine-precision agreement of compiled density (up to additive constant) & gradients.
    let compiled = lift
        .model
        .compile_density()
        .expect("hierarchical model must compile");
    let mut scratch = DensityScratch::default();
    let test_points = [
        [0.0, 0.0, 0.0, 0.0],
        [0.4, -0.3, 1.1, -0.2],
        [-0.8, 0.7, 0.5, -1.2],
        [1.2, -1.0, 1.4, -0.4],
    ];
    let mut ref_offset = None;
    for pt in &test_points {
        let mut cg = [0.0; 4];
        let mut og = [0.0; 4];
        let clp = compiled.log_density_grad(pt, &mut cg, &mut scratch);
        let olp = oracle_lp_grad(pt, &mut og);
        let diff = olp - clp;
        let off = *ref_offset.get_or_insert(diff);
        assert!(
            (diff - off).abs() < 1e-12,
            "log-density offset drift at {pt:?}: {diff} vs {off}"
        );
        for j in 0..4 {
            assert!(
                (cg[j] - og[j]).abs() < 1e-12,
                "gradient[{j}] mismatch at {pt:?}: {} vs {}",
                cg[j],
                og[j]
            );
        }
    }

    // Strict white-box run activates compiled density and avoids oracle calls during sampling.
    let target = FnTarget::new(4, oracle_lp, oracle_lp_grad);
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 150,
        seed: 7,
        parallel_chains: false,
        require_certified_lift: true,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&target, Some(&lift.model), &cfg);
    assert!(
        out.diagnostics.compiled_density_active,
        "expected compiled density active; notes: {:?}",
        out.diagnostics.notes
    );
    assert!(
        out.diagnostics.oracle_evals < out.diagnostics.total_evals / 2,
        "expected compiled path to save oracle evals: oracle={} total={}",
        out.diagnostics.oracle_evals,
        out.diagnostics.total_evals
    );

    // Wrong data JSON (missing J / wrong dimensions) returns a clean Err.
    assert!(
        lift_stan_model(
            StanSource::Mir {
                file: &mir,
                info: None,
            },
            Some(r#"{"J": 2, "y": [1.0]}"#),
        )
        .is_err()
            || lift_stan_model(
                StanSource::Mir {
                    file: &mir,
                    info: None,
                },
                Some(r#"{"wrong": 1}"#),
            )
            .is_err()
    );
}

#[test]
fn unsupported_dim_mismatch_and_probe_mismatch_fall_back_cleanly_to_oracle() {
    let s = Setup::new("fallback");
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 150,
        seed: 11,
        parallel_chains: false,
        require_certified_lift: true,
        ..V06RunConfig::default()
    };

    // 1. Missing Stan source (`None`) -> clean black-box run, zero error.
    let std_norm = FnTarget::new(
        1,
        |x: &[f64]| -0.5 * x[0] * x[0],
        |x: &[f64], g: &mut [f64]| {
            g[0] = -x[0];
            -0.5 * x[0] * x[0]
        },
    );
    let black_box = run_cascade_v06_with_model(&std_norm, None, &cfg);
    assert!(!black_box.diagnostics.compiled_density_active);
    assert!(!black_box.abstained);

    // 2. Unsupported Stan construct -> does not compile; strict run falls back draw-for-draw.
    let unsup_mir = s.dir.join("unsupported.mir");
    fs::write(&unsup_mir, UNSUPPORTED_MIR).unwrap();
    let unsup_lift = lift_stan_model(
        StanSource::Mir {
            file: &unsup_mir,
            info: None,
        },
        None,
    )
    .expect("opaque MIR lifts to L1 without panicking");
    assert!(!unsup_lift.compiles);
    let unsup_out = run_cascade_v06_with_model(&std_norm, Some(&unsup_lift.model), &cfg);
    assert!(!unsup_out.diagnostics.compiled_density_active);
    assert!(!unsup_out.diagnostics.whitebox_active);
    assert_eq!(unsup_out.chains, black_box.chains);

    // 3. Dimension mismatch (1D lifted model vs 3D oracle) -> strict black-box fallback.
    let mir_1d = s.dir.join("one.mir");
    fs::write(&mir_1d, MIR).unwrap();
    let lift_1d = lift_stan_model(
        StanSource::Mir {
            file: &mir_1d,
            info: None,
        },
        None,
    )
    .unwrap();
    let target_3d = FnTarget::new(
        3,
        |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        |x: &[f64], g: &mut [f64]| {
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
            }
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        },
    );
    let bb_3d = run_cascade_v06_with_model(&target_3d, None, &cfg);
    let dim_mismatch = run_cascade_v06_with_model(&target_3d, Some(&lift_1d.model), &cfg);
    assert!(!dim_mismatch.diagnostics.compiled_density_active);
    assert!(!dim_mismatch.diagnostics.whitebox_active);
    assert!(
        dim_mismatch
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("dimension 1 is not 3")),
        "unexpected notes: {:?}",
        dim_mismatch.diagnostics.notes
    );
    assert_eq!(dim_mismatch.chains, bb_3d.chains);

    // 4. Probe mismatch (lifted N(0,1) vs oracle N(4,1)) -> certification rejects and falls back.
    let shifted = FnTarget::new(
        1,
        |x: &[f64]| -0.5 * (x[0] - 4.0).powi(2),
        |x: &[f64], g: &mut [f64]| {
            g[0] = 4.0 - x[0];
            -0.5 * (x[0] - 4.0).powi(2)
        },
    );
    let rejected = run_cascade_v06_with_model(&shifted, Some(&lift_1d.model), &cfg);
    assert!(!rejected.diagnostics.compiled_density_active);
    assert!(!rejected.diagnostics.whitebox_active);
    assert!(
        rejected
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Compiled density not used")),
        "expected certification rejection note; got {:?}",
        rejected.diagnostics.notes
    );
    let draws: Vec<f64> = rejected.chains.iter().flatten().map(|d| d[0]).collect();
    let n_draws = f64::from(u32::try_from(draws.len()).unwrap());
    let mean = draws.iter().sum::<f64>() / n_draws;
    assert!(
        (mean - 4.0).abs() < 0.3,
        "fallback must sample oracle N(4, 1), got mean={mean}"
    );
}
