//! Canonical `.numsbi/v1` portable artifact container and post-export admission verifier.
//!
//! Mirrors the executable contract formalized in `NumenomicsPlan.SbiGpuArtifactRef` (Lean 4)
//! with zero GPU training dependencies so GPU-trained (`burn-wgpu` / `burn-ndarray` / gated
//! `burn-cuda`) models export cleanly into the lean pure-Rust `f64` [`PrismArtifact`] runtime.

use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::prism::portfolio::PrismArtifact;

/// Locked `.numsbi` schema version tag shared across GPU exporters and CPU loaders.
pub const NUMSBI_SCHEMA_V1: &str = "numsbi/v1";
/// Minimum deterministic probe batch size required for GPU-vs-CPU parity verification.
pub const NUMSBI_MIN_PROBE_COUNT: usize = 64;
/// Floor tolerance in nats (`1e-3`) for median/p90 `|GPU32 - CPU64|` log-density parity.
pub const NUMSBI_PARITY_FLOOR_NATS: f64 = 1e-3;
/// Hard cap in nats (`1e-2`) on median `|GPU32 - CPU64|` log-density discrepancy.
pub const NUMSBI_PARITY_MEDIAN_HARD_CAP_NATS: f64 = 1e-2;
/// Maximum scaled sample-map discrepancy (`1e-2` = `1%` of scale) for sample-only artifacts.
pub const NUMSBI_MAX_SAMPLE_MAP_DIFF_REL: f64 = 1e-2;
/// Hard cap (`5e-2` = `5%`) on maximum relative VJP error in [`GradParityReceipt`].
pub const NUMSBI_MAX_GRAD_REL_ERR: f64 = 5e-2;

/// Training backend recorded in `.numsbi/v1` provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrainBackendKind {
    /// Pure-Rust CPU `f64` reference training.
    CpuF64,
    /// Burn CPU `ndarray` `f32` parity/CI backend.
    BurnNdarrayF32,
    /// Burn `wgpu` Vulkan SPIR-V native `f32` backend.
    BurnWgpuVulkan,
    /// Burn `wgpu` Apple Metal MSL native `f32` backend.
    BurnWgpuMetal,
    /// Burn CUDA backend (strictly gated on `burn >= 0.23` + explicit TF32 opt-out on `sm_80+`).
    BurnCuda,
}

/// Hardware tier recorded in `.numsbi/v1` provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuArchTier {
    /// CPU-only host.
    CpuOnly,
    /// NVIDIA Turing `sm_75` (Tesla T4).
    NvidiaSm75T4,
    /// NVIDIA Ampere / Ada / Hopper (`sm_80..=sm_90`).
    NvidiaSm80To90,
    /// NVIDIA Blackwell (`sm_120`, e.g. RTX 5090 native or WSL2).
    NvidiaSm120Blackwell,
    /// Apple Silicon Metal GPU.
    AppleMetal,
    /// Other Vulkan adapters (including software `lavapipe` and WSL2 Mesa Dozen).
    OtherVulkan,
}

/// Training floating-point precision mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrainPrecisionMode {
    /// IEEE-754 binary64 (CPU reference only).
    IeeeF64,
    /// Native 32-bit floating-point without TF32 matmul truncation.
    NativeF32,
    /// Silent F32 -> TF32 matmul promotion (always rejected).
    SilentTf32,
    /// BF16 training mode (always rejected on 0.22.1 tiers).
    Bf16,
}

/// Statistical capability tag preserved on exported `.numsbi/v1` artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArtifactCapability {
    /// Normalized density + sampling (eligible for held-out `log q`, exact IS, EM stacking).
    NormalizedPosterior,
    /// Sample-only generator (`log q = N/A`, excluded from exact IS and normalized-density stacking).
    PosteriorSampler,
}

/// Typed forward-evaluation parity evidence (eliminates missing/NaN `0` bypasses).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ParityEvidence {
    /// Log-density parity probe against CPU `f64` runtime + CPU `f32` intrinsic baseline.
    LogDensity {
        /// Probe batch size (`>= 64`).
        n_probe: usize,
        /// Number of non-finite probe evaluations (must be `0`).
        n_nonfinite: usize,
        /// Median `|log q_gpu32 - log q_cpu64|` in nats.
        median_nats: f64,
        /// 90th-percentile `|log q_gpu32 - log q_cpu64|` in nats.
        p90_nats: f64,
        /// Maximum `|log q_gpu32 - log q_cpu64|` in nats (reported without gating).
        max_nats: f64,
        /// Intrinsic CPU `f32` vs CPU `f64` median reference discrepancy in nats.
        cpu32_median_nats: f64,
        /// Intrinsic CPU `f32` vs CPU `f64` p90 reference discrepancy in nats.
        cpu32_p90_nats: f64,
    },
    /// Sample-map parity probe for `PosteriorSampler` artifacts.
    SampleMap {
        /// Probe batch size (`>= 64`).
        n_probe: usize,
        /// Number of non-finite probe outputs (must be `0`).
        n_nonfinite: usize,
        /// Maximum scale-normalized sample discrepancy (must be `<= 1e-2`).
        max_scaled_diff: f64,
    },
    /// Valid strictly for native `CpuF64` artifacts.
    CpuNative,
    /// Sentinel representing an unverified export (always rejected).
    NotRun,
}

/// Training-time gradient parity receipt (required for all non-`CpuF64` backends because forward
/// `log q` parity cannot catch training-time backward kernel bugs such as `burn#6315`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradParityReceipt {
    /// Backend/driver/build identifier that produced the receipt.
    pub driver_build_id: String,
    /// Per-op-family VJP checks (RQS, matmul, attention/conv) passed against CPU `f64`.
    pub op_families_checked: bool,
    /// Full-model single-batch VJP check passed against CPU `f64`.
    pub full_batch_checked: bool,
    /// Number of non-finite gradient entries encountered (must be `0`).
    pub n_nonfinite: usize,
    /// Maximum relative VJP error observed across checked op families.
    pub max_rel_err: f64,
}

/// Provenance and verification metadata bundled inside a `.numsbi/v1` artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct NumsbiProvenanceV1 {
    /// Schema tag (must equal [`NUMSBI_SCHEMA_V1`]).
    pub schema: String,
    /// Unique artifact identifier.
    pub artifact_id: String,
    /// Target model identifier.
    pub model_id: String,
    /// Simulator version / commit digest.
    pub simulator_version: String,
    /// Training backend used to produce the member weights.
    pub backend: TrainBackendKind,
    /// Target hardware tier used during training.
    pub arch: GpuArchTier,
    /// Training floating-point precision mode.
    pub precision: TrainPrecisionMode,
    /// Whether `burn >= 0.23` was used (required for `BurnCuda` on `sm_80+`).
    pub burn_ge_023: bool,
    /// Whether CUDA TF32 matmul promotion was explicitly disabled.
    pub cuda_tf32_opt_out: bool,
    /// Whether a cross-build persistent autotune cache was shared (forbidden on `sm_120`).
    pub shared_autotune_cache: bool,
    /// Exported artifact statistical capability.
    pub capability: ArtifactCapability,
    /// Whether `SupportTransform` charts and whitening were fitted strictly in CPU `f64`.
    pub support_charts_fitted_in_f64: bool,
    /// Whether `Cal`-split conformal quantiles and PSIS diagnostics were computed strictly in CPU `f64`.
    pub calibration_computed_in_f64: bool,
    /// Typed forward-evaluation parity evidence.
    pub parity_evidence: ParityEvidence,
    /// Separate training-time gradient parity receipt.
    pub grad_receipt: GradParityReceipt,
}

/// Named dense tensor blob stored in a backend-agnostic `.numsbi/v1` `GraphIr` payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NamedTensorBlob {
    /// Canonical parameter name (e.g. `"blocks.0.q_proj.weight"`).
    pub name: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Row-major canonical parameter values stored in `f64` for exact CPU evaluation.
    pub data: Vec<f64>,
}

/// Architecture-agnostic topology family stored inside [`TypedGraphIrArtifact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GraphTopologyKind {
    /// Alternating RQS coupling flow (optionally with conditional Student-$t$/GMM base).
    GmmCouplingFlow,
    /// `Jet` Coupling-ViT with token-sequence cross-attention (`NormalizedPosterior`).
    JetCouplingViT,
    /// Reverse-elimination filled-graph autoregressive flow (`TarFlow` / `MAF-RQS`).
    FilledGraphAutoregressiveFlow,
    /// Weight-shared hierarchical plate-factorized flow (`q_pop * prod_j q_local`).
    HierarchicalPlateFlow,
    /// Looped / recurrent-depth flow with observation-only halting schedule `R(y)`.
    RecurrentDepthFlow,
    /// Example-local causal `MoE` / chart-mixture flow.
    CausalMoeChartFlow,
    /// JVP-free Semigroup Flow Map / conditional flow-matching sampler (`PosteriorSampler`).
    SemigroupFlowMap,
}

/// Single split-coupling visit descriptor matching `SbiDagFlowRef.splitCouplingVisitValid`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CouplingVisitSpec {
    /// Boolean partition mask of length `param_dim` (`false` = unchanged conditioning set, `true` = transformed set).
    pub mask: Vec<bool>,
    /// Conditioning edges `(src, dst)` where `mask[src] == false` and `mask[dst] == true`.
    pub edges: Vec<(usize, usize)>,
}

/// Generic scale-agnostic artifact payload supporting arbitrary widths/depths and non-MLP
/// topologies (token/factor-graph/cross-attention, looped-depth, plate-aware, MoE/chart-mixtures).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TypedGraphIrArtifact {
    /// High-level topology family.
    pub topology: GraphTopologyKind,
    /// Target parameter dimension (`>= 1`).
    pub param_dim: usize,
    /// Optional causal autoregressive DAG edges `(src, dst)` (strictly `src < dst < param_dim`).
    #[serde(default)]
    pub causal_edges: Vec<(usize, usize)>,
    /// Optional split-coupling visit schedule (`SbiDagFlowRef.splitCouplingVisitValid`).
    #[serde(default)]
    pub coupling_visits: Vec<CouplingVisitSpec>,
    /// Minimum exact inversion depth required for `NormalizedPosterior` sampling.
    #[serde(default)]
    pub required_inversion_depth: usize,
    /// Exact inversion depth verified/executed during parity probing.
    #[serde(default)]
    pub inversion_depth_executed: usize,
    /// Opaque JSON-serialized architecture configuration & conditioning/plate/DAG metadata.
    pub config_json: String,
    /// Named canonical parameter tensors (zero Burn/CubeCL runtime types).
    pub tensors: Vec<NamedTensorBlob>,
}

/// Minimal zero-dependency RFC 8259 JSON object validator so `numenomics-sbi` stays free of
/// runtime `serde_json` dependencies while rejecting malformed `config_json` payloads.
#[allow(clippy::too_many_lines)]
fn is_valid_json_object(s: &str) -> bool {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl Parser<'_> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.b.get(self.pos).copied()
        }
        fn parse_string(&mut self) -> bool {
            if self.peek() != Some(b'"') {
                return false;
            }
            self.pos += 1;
            while let Some(c) = self.peek() {
                self.pos += 1;
                match c {
                    b'"' => return true,
                    b'\\' => {
                        let Some(esc) = self.peek() else {
                            return false;
                        };
                        self.pos += 1;
                        if esc == b'u' {
                            for _ in 0..4 {
                                let Some(h) = self.peek() else {
                                    return false;
                                };
                                if !h.is_ascii_hexdigit() {
                                    return false;
                                }
                                self.pos += 1;
                            }
                        } else if !matches!(
                            esc,
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't'
                        ) {
                            return false;
                        }
                    }
                    0x00..=0x1F => return false,
                    _ => {}
                }
            }
            false
        }
        fn parse_number(&mut self) -> bool {
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    self.pos += 1;
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                }
                _ => return false,
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return false;
                }
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return false;
                }
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            true
        }
        fn parse_value(&mut self, depth: usize) -> bool {
            if depth > 64 {
                return false;
            }
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_object(depth + 1),
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'"') => self.parse_string(),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                Some(b't') => self.consume_lit(b"true"),
                Some(b'f') => self.consume_lit(b"false"),
                Some(b'n') => self.consume_lit(b"null"),
                _ => false,
            }
        }
        fn consume_lit(&mut self, lit: &[u8]) -> bool {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                true
            } else {
                false
            }
        }
        fn parse_array(&mut self, depth: usize) -> bool {
            self.pos += 1; // '['
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return true;
            }
            loop {
                if !self.parse_value(depth) {
                    return false;
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        fn parse_object(&mut self, depth: usize) -> bool {
            if self.peek() != Some(b'{') {
                return false;
            }
            self.pos += 1;
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return true;
            }
            loop {
                self.skip_ws();
                if !self.parse_string() {
                    return false;
                }
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return false;
                }
                self.pos += 1;
                if !self.parse_value(depth) {
                    return false;
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
    }
    let mut p = Parser {
        b: s.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    if !p.parse_object(0) {
        return false;
    }
    p.skip_ws();
    p.pos == p.b.len()
}

impl TypedGraphIrArtifact {
    /// Verify every tensor has non-empty name, shape matching `data.len()`, and strictly finite values,
    /// `config_json` parses as a valid JSON object, and structural `SbiDagFlowRef` topology invariants
    /// hold (causal acyclicity, topology-required bipartite coupling visits covering all coordinates,
    /// and exact inversion depth).
    #[must_use]
    pub fn validate_tensors(&self) -> bool {
        if self.param_dim == 0
            || self.tensors.is_empty()
            || !is_valid_json_object(&self.config_json)
        {
            return false;
        }
        if self.inversion_depth_executed < self.required_inversion_depth {
            return false;
        }
        for &(src, dst) in &self.causal_edges {
            if src >= dst || dst >= self.param_dim {
                return false;
            }
        }
        let requires_coupling_schedule = matches!(
            self.topology,
            GraphTopologyKind::GmmCouplingFlow
                | GraphTopologyKind::JetCouplingViT
                | GraphTopologyKind::HierarchicalPlateFlow
                | GraphTopologyKind::RecurrentDepthFlow
        ) && self.param_dim >= 2;
        if requires_coupling_schedule && self.coupling_visits.is_empty() {
            return false;
        }
        if !self.coupling_visits.is_empty() {
            // Check every visit mask length BEFORE allocating `covered` to prevent OOM abort
            // on untrusted payloads declaring an arbitrarily huge `param_dim` (e.g. 1e12).
            if !self
                .coupling_visits
                .iter()
                .all(|v| v.mask.len() == self.param_dim)
            {
                return false;
            }
            let mut covered = vec![false; self.param_dim];
            for visit in &self.coupling_visits {
                let has_false = visit.mask.iter().any(|&b| !b);
                let has_true = visit.mask.iter().any(|&b| b);
                if !has_false || !has_true {
                    return false;
                }
                for &(src, dst) in &visit.edges {
                    if src >= self.param_dim
                        || dst >= self.param_dim
                        || visit.mask[src]
                        || !visit.mask[dst]
                    {
                        return false;
                    }
                }
                for (i, &b) in visit.mask.iter().enumerate() {
                    if b {
                        covered[i] = true;
                    }
                }
            }
            if !covered.into_iter().all(|c| c) {
                return false;
            }
        }
        self.tensors.iter().all(|t| {
            let expected = t
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d));
            !t.name.trim().is_empty()
                && expected == Some(t.data.len())
                && t.data.iter().all(|v| v.is_finite())
        })
    }
}

/// Extensible `.numsbi/v1` artifact payload supporting both compact CPU/WASM [`PrismArtifact`]
/// portfolios and arbitrary-scale GPU-trained [`TypedGraphIrArtifact`] topologies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ArtifactPayloadV1 {
    /// Classic stacked pure-Rust `PrismArtifact` portfolio.
    Prism(Box<PrismArtifact>),
    /// Scale- and topology-agnostic `GraphIr` payload (token/cross-attention, looped, plate, `MoE`, UHFM).
    GraphIr(TypedGraphIrArtifact),
}

/// Versioned `.numsbi/v1` portable artifact bundling verified provenance with an extensible payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumsbiArtifactV1 {
    /// Provenance, hardware/precision guardrails, and parity receipts.
    pub provenance: NumsbiProvenanceV1,
    /// Extensible model payload (`Prism` portfolio or scale-agnostic `GraphIr`).
    pub payload: ArtifactPayloadV1,
}

/// Allowlist over `(backend, arch, precision)` mirroring `SbiGpuArtifactRef.backendArchPrecisionOk`.
#[must_use]
pub const fn backend_arch_precision_ok(
    backend: TrainBackendKind,
    arch: GpuArchTier,
    precision: TrainPrecisionMode,
    burn_ge_023: bool,
    cuda_tf32_opt_out: bool,
) -> bool {
    match (backend, arch, precision) {
        (TrainBackendKind::CpuF64, GpuArchTier::CpuOnly, TrainPrecisionMode::IeeeF64)
        | (TrainBackendKind::BurnNdarrayF32, GpuArchTier::CpuOnly, TrainPrecisionMode::NativeF32)
        | (
            TrainBackendKind::BurnWgpuVulkan,
            GpuArchTier::NvidiaSm75T4
            | GpuArchTier::NvidiaSm80To90
            | GpuArchTier::NvidiaSm120Blackwell
            | GpuArchTier::OtherVulkan,
            TrainPrecisionMode::NativeF32,
        )
        | (
            TrainBackendKind::BurnWgpuMetal,
            GpuArchTier::AppleMetal,
            TrainPrecisionMode::NativeF32,
        )
        | (TrainBackendKind::BurnCuda, GpuArchTier::NvidiaSm75T4, TrainPrecisionMode::NativeF32) => {
            true
        }
        (
            TrainBackendKind::BurnCuda,
            GpuArchTier::NvidiaSm80To90 | GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::NativeF32,
        ) => burn_ge_023 && cuda_tf32_opt_out,
        _ => false,
    }
}

/// Complete hardware/precision guardrail mirroring `SbiGpuArtifactRef.gpuConfigAdmissible`.
#[must_use]
pub const fn gpu_config_admissible(
    backend: TrainBackendKind,
    arch: GpuArchTier,
    precision: TrainPrecisionMode,
    burn_ge_023: bool,
    cuda_tf32_opt_out: bool,
    shared_autotune_cache: bool,
) -> bool {
    backend_arch_precision_ok(backend, arch, precision, burn_ge_023, cuda_tf32_opt_out)
        && !(matches!(arch, GpuArchTier::NvidiaSm120Blackwell) && shared_autotune_cache)
}

/// Relative-to-intrinsic-`f32` parity check mirroring `SbiGpuArtifactRef.parityEvidenceAdmissible`.
#[must_use]
pub fn parity_evidence_admissible(
    backend: TrainBackendKind,
    cap: ArtifactCapability,
    ev: &ParityEvidence,
) -> bool {
    match ev {
        ParityEvidence::NotRun => false,
        ParityEvidence::CpuNative => backend == TrainBackendKind::CpuF64,
        ParityEvidence::LogDensity {
            n_probe,
            n_nonfinite,
            median_nats,
            p90_nats,
            max_nats,
            cpu32_median_nats,
            cpu32_p90_nats,
        } => {
            if cap != ArtifactCapability::NormalizedPosterior
                || *n_probe < NUMSBI_MIN_PROBE_COUNT
                || *n_nonfinite != 0
            {
                return false;
            }
            if ![
                *median_nats,
                *p90_nats,
                *max_nats,
                *cpu32_median_nats,
                *cpu32_p90_nats,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            {
                return false;
            }
            let med_tol = NUMSBI_PARITY_FLOOR_NATS.max(3.0 * *cpu32_median_nats);
            let p90_tol = NUMSBI_PARITY_FLOOR_NATS.max(3.0 * *cpu32_p90_nats);
            *median_nats <= med_tol
                && *median_nats <= NUMSBI_PARITY_MEDIAN_HARD_CAP_NATS
                && *p90_nats <= p90_tol
        }
        ParityEvidence::SampleMap {
            n_probe,
            n_nonfinite,
            max_scaled_diff,
        } => {
            cap == ArtifactCapability::PosteriorSampler
                && *n_probe >= NUMSBI_MIN_PROBE_COUNT
                && *n_nonfinite == 0
                && max_scaled_diff.is_finite()
                && *max_scaled_diff >= 0.0
                && *max_scaled_diff <= NUMSBI_MAX_SAMPLE_MAP_DIFF_REL
        }
    }
}

/// Training-time gradient parity check mirroring `SbiGpuArtifactRef.gradReceiptAdmissible`.
#[must_use]
pub fn grad_receipt_admissible(backend: TrainBackendKind, rec: &GradParityReceipt) -> bool {
    if backend == TrainBackendKind::CpuF64 {
        return true;
    }
    !rec.driver_build_id.trim().is_empty()
        && rec.op_families_checked
        && rec.full_batch_checked
        && rec.n_nonfinite == 0
        && rec.max_rel_err.is_finite()
        && rec.max_rel_err >= 0.0
        && rec.max_rel_err <= NUMSBI_MAX_GRAD_REL_ERR
}

impl NumsbiArtifactV1 {
    /// Verify the full `.numsbi/v1` admission contract (schema, provenance, hardware/precision
    /// guardrails, CPU `f64` boundary, finite simplex weights, parity evidence, and grad receipt).
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] naming the exact violated contract clause.
    pub fn verify_contract(&self) -> Result<(), SbiError> {
        let p = &self.provenance;
        if p.schema != NUMSBI_SCHEMA_V1 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_BAD_SCHEMA: expected {NUMSBI_SCHEMA_V1:?}, got {:?}",
                    p.schema
                ),
            });
        }
        if p.artifact_id.trim().is_empty()
            || p.model_id.trim().is_empty()
            || p.simulator_version.trim().is_empty()
        {
            return Err(SbiError::InvalidConfig {
                detail: "NUMSBI_MISSING_PROVENANCE: artifact_id, model_id, and simulator_version must be non-empty".to_owned(),
            });
        }
        if !gpu_config_admissible(
            p.backend,
            p.arch,
            p.precision,
            p.burn_ge_023,
            p.cuda_tf32_opt_out,
            p.shared_autotune_cache,
        ) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_DISALLOWED_GPU_CONFIG: backend={:?}, arch={:?}, precision={:?}, burn_ge_023={}, cuda_tf32_opt_out={}, shared_autotune_cache={}",
                    p.backend,
                    p.arch,
                    p.precision,
                    p.burn_ge_023,
                    p.cuda_tf32_opt_out,
                    p.shared_autotune_cache
                ),
            });
        }
        if !p.support_charts_fitted_in_f64 || !p.calibration_computed_in_f64 {
            return Err(SbiError::InvalidConfig {
                detail: "NUMSBI_F64_SHELL_VIOLATION: SupportTransform charts/whitening and Cal calibration must execute in CPU f64".to_owned(),
            });
        }
        match &self.payload {
            ArtifactPayloadV1::Prism(prism) => {
                prism.validate_weights_consistency()?;
            }
            ArtifactPayloadV1::GraphIr(graph) => {
                if !graph.validate_tensors() {
                    return Err(SbiError::InvalidConfig {
                        detail: "NUMSBI_INVALID_GRAPH_TENSORS: GraphIr payload failed JSON config, topology, shape, or finiteness validation".to_owned(),
                    });
                }
                if matches!(graph.topology, GraphTopologyKind::SemigroupFlowMap)
                    && p.capability != ArtifactCapability::PosteriorSampler
                {
                    return Err(SbiError::InvalidConfig {
                        detail: "NUMSBI_CAPABILITY_MISMATCH: SemigroupFlowMap must declare ArtifactCapability::PosteriorSampler".to_owned(),
                    });
                }
                if p.capability == ArtifactCapability::NormalizedPosterior
                    && graph.required_inversion_depth == 0
                {
                    return Err(SbiError::InvalidConfig {
                        detail: "NUMSBI_MISSING_INVERSION_DEPTH: NormalizedPosterior GraphIr must declare required_inversion_depth >= 1".to_owned(),
                    });
                }
            }
        }
        if !parity_evidence_admissible(p.backend, p.capability, &p.parity_evidence) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_PARITY_REJECTED: backend={:?}, capability={:?}, evidence={:?}",
                    p.backend, p.capability, p.parity_evidence
                ),
            });
        }
        if !grad_receipt_admissible(p.backend, &p.grad_receipt) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_GRAD_RECEIPT_REJECTED: backend={:?}, receipt={:?}",
                    p.backend, p.grad_receipt
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_config_guardrails_match_lean_contract() {
        assert!(gpu_config_admissible(
            TrainBackendKind::CpuF64,
            GpuArchTier::CpuOnly,
            TrainPrecisionMode::IeeeF64,
            false,
            false,
            false,
        ));
        assert!(gpu_config_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::NativeF32,
            false,
            false,
            false,
        ));
        // Reject shared autotune cache on sm_120 (`burn#6315`)
        assert!(!gpu_config_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::NativeF32,
            false,
            false,
            true,
        ));
        // Reject silent TF32 and BF16 everywhere
        assert!(!gpu_config_admissible(
            TrainBackendKind::BurnCuda,
            GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::SilentTf32,
            true,
            true,
            false,
        ));
        assert!(!gpu_config_admissible(
            TrainBackendKind::BurnCuda,
            GpuArchTier::NvidiaSm75T4,
            TrainPrecisionMode::Bf16,
            true,
            true,
            false,
        ));
        // Reject CUDA on sm_120 without BOTH burn >= 0.23 and TF32 opt-out
        assert!(!gpu_config_admissible(
            TrainBackendKind::BurnCuda,
            GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::NativeF32,
            false,
            true,
            false,
        ));
        assert!(gpu_config_admissible(
            TrainBackendKind::BurnCuda,
            GpuArchTier::NvidiaSm120Blackwell,
            TrainPrecisionMode::NativeF32,
            true,
            true,
            false,
        ));
    }

    #[test]
    fn parity_evidence_rejects_nan_not_run_and_small_probes() {
        assert!(!parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::NotRun,
        ));
        assert!(!parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::CpuNative,
        ));
        assert!(parity_evidence_admissible(
            TrainBackendKind::CpuF64,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::CpuNative,
        ));
        // Reject NaN and too-small probe count
        assert!(!parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::LogDensity {
                n_probe: 64,
                n_nonfinite: 0,
                median_nats: f64::NAN,
                p90_nats: 1e-4,
                max_nats: 1e-3,
                cpu32_median_nats: 1e-4,
                cpu32_p90_nats: 2e-4,
            },
        ));
        assert!(!parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::LogDensity {
                n_probe: 32,
                n_nonfinite: 0,
                median_nats: 1e-4,
                p90_nats: 2e-4,
                max_nats: 5e-4,
                cpu32_median_nats: 1e-4,
                cpu32_p90_nats: 2e-4,
            },
        ));
        // Intrinsic f32 tolerance allows 3x cpu32_p90_nats while capping median <= 1e-2
        assert!(parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::LogDensity {
                n_probe: 64,
                n_nonfinite: 0,
                median_nats: 2.5e-3,
                p90_nats: 8.0e-3,
                max_nats: 3.0e-2,
                cpu32_median_nats: 1.0e-3,
                cpu32_p90_nats: 3.0e-3,
            },
        ));
        assert!(!parity_evidence_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            ArtifactCapability::NormalizedPosterior,
            &ParityEvidence::LogDensity {
                n_probe: 64,
                n_nonfinite: 0,
                median_nats: 1.5e-2, // Exceeds 1e-2 median hard cap
                p90_nats: 1.8e-2,
                max_nats: 2.0e-2,
                cpu32_median_nats: 1.0e-2,
                cpu32_p90_nats: 1.0e-2,
            },
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn graph_ir_payload_validates_tensors_and_rejects_sampler_as_normalized() {
        let base_prov = NumsbiProvenanceV1 {
            schema: NUMSBI_SCHEMA_V1.to_owned(),
            artifact_id: "art-jet-001".to_owned(),
            model_id: "slcp_5d".to_owned(),
            simulator_version: "v1".to_owned(),
            backend: TrainBackendKind::BurnWgpuVulkan,
            arch: GpuArchTier::NvidiaSm120Blackwell,
            precision: TrainPrecisionMode::NativeF32,
            burn_ge_023: false,
            cuda_tf32_opt_out: false,
            shared_autotune_cache: false,
            capability: ArtifactCapability::NormalizedPosterior,
            support_charts_fitted_in_f64: true,
            calibration_computed_in_f64: true,
            parity_evidence: ParityEvidence::LogDensity {
                n_probe: 64,
                n_nonfinite: 0,
                median_nats: 2e-4,
                p90_nats: 5e-4,
                max_nats: 9e-4,
                cpu32_median_nats: 2e-4,
                cpu32_p90_nats: 4e-4,
            },
            grad_receipt: GradParityReceipt {
                driver_build_id: "vulkan-sm120-0.22.1".to_owned(),
                op_families_checked: true,
                full_batch_checked: true,
                n_nonfinite: 0,
                max_rel_err: 1e-3,
            },
        };
        let valid_graph = TypedGraphIrArtifact {
            topology: GraphTopologyKind::JetCouplingViT,
            param_dim: 4,
            causal_edges: vec![],
            coupling_visits: vec![
                CouplingVisitSpec {
                    mask: vec![false, false, true, true],
                    edges: vec![(0, 2), (1, 3)],
                },
                CouplingVisitSpec {
                    mask: vec![true, true, false, false],
                    edges: vec![(2, 0), (3, 1)],
                },
            ],
            required_inversion_depth: 2,
            inversion_depth_executed: 2,
            config_json: "{\"d_model\":128,\"n_heads\":4}".to_owned(),
            tensors: vec![NamedTensorBlob {
                name: "blocks.0.q_proj.weight".to_owned(),
                shape: vec![2, 2],
                data: vec![0.1, -0.2, 0.3, 0.4],
            }],
        };
        let art = NumsbiArtifactV1 {
            provenance: base_prov.clone(),
            payload: ArtifactPayloadV1::GraphIr(valid_graph.clone()),
        };
        assert!(art.verify_contract().is_ok());

        // Reject cyclic / non-causal edge (src >= dst)
        let mut cyclic_graph = valid_graph.clone();
        cyclic_graph.causal_edges.push((2, 1));
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(cyclic_graph),
            }
            .verify_contract()
            .is_err()
        );

        // Reject under-inverted depth
        let mut shallow_graph = valid_graph.clone();
        shallow_graph.inversion_depth_executed = 1;
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(shallow_graph),
            }
            .verify_contract()
            .is_err()
        );

        // Reject NaN weight inside GraphIr tensor blob
        let mut nan_graph = valid_graph.clone();
        nan_graph.tensors[0].data[1] = f64::NAN;
        let bad_nan = NumsbiArtifactV1 {
            provenance: base_prov.clone(),
            payload: ArtifactPayloadV1::GraphIr(nan_graph),
        };
        assert!(bad_nan.verify_contract().is_err());

        // Reject SemigroupFlowMap claiming NormalizedPosterior capability
        let mut flow_map = valid_graph.clone();
        flow_map.topology = GraphTopologyKind::SemigroupFlowMap;
        let bad_cap = NumsbiArtifactV1 {
            provenance: base_prov.clone(),
            payload: ArtifactPayloadV1::GraphIr(flow_map),
        };
        assert!(bad_cap.verify_contract().is_err());

        // Reject coupling topology missing coupling_visits schedule
        let mut no_visits = valid_graph.clone();
        no_visits.coupling_visits.clear();
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(no_visits),
            }
            .verify_contract()
            .is_err()
        );

        // Reject NormalizedPosterior GraphIr with required_inversion_depth == 0
        let mut zero_depth = valid_graph.clone();
        zero_depth.required_inversion_depth = 0;
        zero_depth.inversion_depth_executed = 0;
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(zero_depth),
            }
            .verify_contract()
            .is_err()
        );

        // Reject malformed non-JSON config_json
        let mut bad_cfg = valid_graph.clone();
        bad_cfg.config_json = "not valid json".to_owned();
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(bad_cfg),
            }
            .verify_contract()
            .is_err()
        );

        // P0 regression: untrusted huge param_dim with short coupling mask must return false
        // immediately WITHOUT allocating `vec![false; 1_000_000_000_000]` (OOM repro).
        let mut oom_graph = valid_graph.clone();
        oom_graph.param_dim = 1_000_000_000_000;
        assert!(!oom_graph.validate_tensors());
        assert!(
            NumsbiArtifactV1 {
                provenance: base_prov.clone(),
                payload: ArtifactPayloadV1::GraphIr(oom_graph),
            }
            .verify_contract()
            .is_err()
        );

        // P1 regression: grad_receipt_admissible rejects huge max_rel_err (1e100) and empty driver_build_id
        let mut huge_err_prov = base_prov.clone();
        huge_err_prov.grad_receipt.max_rel_err = 1e100;
        assert!(!grad_receipt_admissible(
            huge_err_prov.backend,
            &huge_err_prov.grad_receipt
        ));
        assert!(
            NumsbiArtifactV1 {
                provenance: huge_err_prov,
                payload: ArtifactPayloadV1::GraphIr(valid_graph.clone()),
            }
            .verify_contract()
            .is_err()
        );

        let mut empty_drv_prov = base_prov;
        empty_drv_prov.grad_receipt.driver_build_id = "   ".to_owned();
        assert!(!grad_receipt_admissible(
            empty_drv_prov.backend,
            &empty_drv_prov.grad_receipt
        ));
        assert!(
            NumsbiArtifactV1 {
                provenance: empty_drv_prov,
                payload: ArtifactPayloadV1::GraphIr(valid_graph),
            }
            .verify_contract()
            .is_err()
        );
    }

    #[test]
    fn prism_artifact_contract_rejects_inconsistent_or_empty_log_weights() {
        use crate::prism::{Prism, PrismArtifact, PrismConfig};
        use numenomics_core::rng::{PhaseDomain, Substream};

        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4152_5431, 0);
        let n = 48_usize;
        let mut ys = Vec::with_capacity(n * 2);
        let mut ths = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let t0 = rng.normal_f64();
            let t1 = rng.normal_f64();
            ths.extend_from_slice(&[t0, t1]);
            ys.extend_from_slice(&[t0 + 0.2 * rng.normal_f64(), t1 + 0.2 * rng.normal_f64()]);
        }
        let cfg = PrismConfig {
            enable_haar_rqs: false,
            enable_maf_rqs: false,
            enable_gmm_maf_rqs: false,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(&ys, n, 2, &ths, 2, None, &cfg).expect("fit prism");
        assert!(art.validate_weights_consistency().is_ok());

        let mut val = serde_json::to_value(&art).expect("to_value");
        let n_m = art.members().len();
        let inv_n = 1.0 / f64::from(u32::try_from(n_m).expect("n_m fits u32"));
        val["weights"] = serde_json::json!(vec![inv_n; n_m]);
        val["log_weights"] = serde_json::json!(vec![0.0_f64; n_m]);
        let bad_lw: PrismArtifact = serde_json::from_value(val.clone()).expect("from_value");
        assert!(bad_lw.validate_weights_consistency().is_err());

        val["log_weights"] = serde_json::json!(Vec::<f64>::new());
        let empty_lw: PrismArtifact = serde_json::from_value(val).expect("from_value");
        assert!(empty_lw.validate_weights_consistency().is_err());
        // Even if conditioned directly without calling validate_weights_consistency, must not panic.
        let cond = empty_lw.condition_dense(&[0.0, 0.0]).expect("cond");
        assert!(cond.log_prob(&[0.0, 0.0]).expect("lp").is_finite());
    }
}
