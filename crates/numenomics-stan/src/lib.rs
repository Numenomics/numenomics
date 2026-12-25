//! Layer 2b (`numenomics-stan`): `BridgeStan` 2.9+ C ABI adapter and isolated
//! `numenomics-stan-worker` process-pool bridge.
//!
//! Preserves all upstream `BridgeStan` safety invariants:
//! - Strict ABI version checking (`bs_major_version == 2`, `bs_minor_version >= 0`)
//! - Strict line-by-line `KEY=VALUE` parsing of `bs_model_info()` (`STAN_THREADS == "true"`,
//!   `BRIDGESTAN_AD_HESSIAN == "true"` — never substring matching!)
//! - Keep-loaded unload-deadlock protection (`bridgestan#111`) with deterministic
//!   `bs_model_destruct` and `bs_rng_destruct` on drop
//! - Process-isolated `numenomics-stan-worker` fallback by default for non-`STAN_THREADS`
//!   libraries (with mandatory startup handshake) and opt-in process-global AD lock
//! - Honest `DensitySemantics` (`propto = false` defaults to `NormalizationProvenance::Unknown`
//!   unless explicitly attested)

pub mod abi;
pub mod oracle;
pub mod sha256;
pub mod shm;
pub mod worker;

pub use abi::{
    BridgeStanAbiVersion, BridgeStanBuildFlags, BridgeStanError, BridgeStanLibrary,
    BridgeStanModel, BridgeStanRng, parse_model_info,
};
pub use oracle::{
    BridgeStanConfig, BridgeStanEvaluator, BridgeStanOracle, ConstantAttestation,
    NonThreadedPolicy, StanDomainAdapter, StanDomainEvaluator, gq_seed_from_root,
    model_construction_seed_from_root,
};
pub use worker::{
    BatchGqSeeds, ConstrainBatchOutput, StanPoolConfig, WORKER_BIN_ENV_VAR,
    WORKER_PROTOCOL_VERSION, WorkerClient, WorkerError, WorkerHandshakeRequest,
    WorkerHandshakeResponse, discover_worker_binary, verify_handshake,
};
