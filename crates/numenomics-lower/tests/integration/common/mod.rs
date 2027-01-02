//! Shared integration test helpers for `numenomics-lower`.

use numenomics_lower::{NumFit, SampleConfig, attach_emits, sample_posterior};
use numenomics_model::Model;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::f64::consts::PI;

#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={diff:.3e} > tol={tol:.1e}"
    );
}

#[track_caller]
pub fn parse_model(src: &str, entry: Option<&str>) -> Model {
    let label = entry.unwrap_or("<default>");
    compile_source(src, &ModuleRegistry::new(), entry)
        .unwrap_or_else(|e| panic!("failed to compile `{label}`: {e:?}"))
}

#[track_caller]
pub fn fit_model(
    source: &str,
    model_name: Option<&str>,
    bound: &BoundData,
    cfg: &SampleConfig,
) -> NumFit {
    let model = parse_model(source, model_name);
    let name = model_name.unwrap_or(&model.name);
    let canonical = format_source(source).expect("format model source");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let model_hash = plan.model_hash.to_hex();
    let explain_text = plan.explain(&bound.dim_sizes);
    let n_certs = plan.eliminations.len();
    let posterior = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    let output = sample_posterior(&posterior, cfg, name).expect("sample posterior");
    NumFit::from_sample_result(
        name,
        model_hash,
        canonical,
        bound.dim_sizes.clone(),
        explain_text,
        n_certs,
        cfg,
        &output,
    )
    .expect("build NumFit")
}

#[track_caller]
pub fn fit_model_with_emits(
    source: &str,
    bound: &BoundData,
    cfg: &SampleConfig,
) -> (Model, NumFit, Vec<String>) {
    let model = parse_model(source, None);
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let hash = plan.model_hash.to_hex();
    let explain_text = plan.explain(&bound.dim_sizes);
    let certs = plan.certificate_steps().len();
    let posterior = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    let mut out = sample_posterior(&posterior, cfg, &model.name).expect("sample posterior");
    let warnings = attach_emits(&model, bound, cfg, &mut out).expect("attach_emits");
    let fit = NumFit::from_sample_result(
        &model.name,
        &hash,
        source,
        bound.dim_sizes.clone(),
        explain_text,
        certs,
        cfg,
        &out,
    )
    .expect("build NumFit");
    (model, fit, warnings)
}

#[derive(Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        #[allow(clippy::cast_precision_loss)]
        let u = bits as f64 / ((1_u64 << 53) as f64 + 1.0);
        u
    }

    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}
