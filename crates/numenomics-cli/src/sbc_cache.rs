//! Content-addressed disk cache of SBC reports.
//!
//! An entry is addressed by a digest of everything that determines the report, so entries never go
//! stale by themselves. The digest cannot see code changes, though: those are represented by the
//! `*_ABI_VERSION` constants, which must be bumped along with them.

use crate::atomic_write::write_atomic;
use numenomics_lower::{
    PosteriorSbcConfig, RNG_ABI_VERSION, SAMPLER_ABI_VERSION, SBC_ABI_VERSION, SampleConfig,
    SbcConfig, SbcMode, SbcQuantityResult, SbcReport, SeqSbcPolicy, run_posterior_sbc, run_sbc,
};
use numenomics_model::{CanonicalEncoder, ContentHash, Model};
use numenomics_passes::{BoundData, COMPILER_ABI_VERSION};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

const MAGIC: &str = "NUMSBC1";

/// Version of the on-disk layout ([`Envelope`] and [`CachedReport`]).
const SCHEMA_VERSION: u32 = 1;

/// A fully resolved calibration run.
#[derive(Debug, Clone)]
pub(crate) enum SbcRun {
    Prior(SbcConfig),
    Posterior(PosteriorSbcConfig),
}

impl SbcRun {
    /// Resolves the configuration shared by the CLI and MCP for `mode`.
    ///
    /// # Errors
    /// Returns an error if `cfg` sets `primed_bounds`, which posterior SBC does not support.
    pub(crate) fn new(cfg: SbcConfig, mode: SbcMode) -> Result<Self, String> {
        match mode {
            SbcMode::Prior => Ok(Self::Prior(cfg)),
            SbcMode::Posterior if !cfg.primed_bounds.is_empty() => {
                Err("primed_bounds is only supported in prior SBC mode (`--mode prior`)".to_owned())
            }
            SbcMode::Posterior => Ok(Self::Posterior(PosteriorSbcConfig {
                n_sims: cfg.n_sims,
                // Each simulation starts from a baseline draw. Ranks are independent only if these
                // draws are, so run a long baseline and keep every tenth draw or fewer.
                baseline_sample: SampleConfig {
                    n_warmup: cfg.sample.n_warmup.max(500),
                    n_draws: cfg.sample.n_draws.max(
                        cfg.n_sims
                            .saturating_mul(10)
                            .div_ceil(cfg.sample.n_chains.max(1)),
                    ),
                    ..cfg.sample.clone()
                },
                refit_sample: cfg.sample,
                optimize_level: cfg.optimize_level,
                include_joint_log_lik: cfg.include_joint_log_lik,
                max_tracked_params: cfg.max_tracked_params,
                log_gamma_threshold: cfg.log_gamma_threshold,
                seq_policy: None,
            })),
        }
    }

    /// Runs the calibration.
    pub(crate) fn execute(&self, model: &Model, bound: &BoundData) -> Result<SbcReport, String> {
        match self {
            Self::Prior(cfg) => run_sbc(model, bound, cfg),
            Self::Posterior(cfg) => run_posterior_sbc(model, bound, cfg),
        }
    }

    /// Digest of everything that determines the report of [`Self::execute`].
    fn cache_key(&self, model: &Model, bound: &BoundData) -> ContentHash {
        self.cache_key_with_abi_version(model, bound, SBC_ABI_VERSION)
    }

    fn cache_key_with_abi_version(
        &self,
        model: &Model,
        bound: &BoundData,
        sbc_abi_version: u32,
    ) -> ContentHash {
        let mut enc = CanonicalEncoder::new("numenomics.cache.sbc.v1");
        enc.write_u32(sbc_abi_version);
        enc.write_u32(COMPILER_ABI_VERSION);
        enc.write_u32(SAMPLER_ABI_VERSION);
        enc.write_u32(RNG_ABI_VERSION);
        write_hash(&mut enc, &model.content_hash());
        write_hash(&mut enc, &data_hash(bound));
        // Destructured without `..`, so that a new field must be keyed here.
        match self {
            Self::Prior(SbcConfig {
                n_sims,
                sample,
                optimize_level,
                primed_bounds,
                include_joint_log_lik,
                max_tracked_params,
                log_gamma_threshold,
            }) => {
                enc.write_str("prior");
                enc.write_usize(*n_sims);
                write_sample_config(&mut enc, sample);
                enc.write_tag(*optimize_level);
                enc.write_usize(primed_bounds.len());
                for (name, &(lo, hi)) in primed_bounds {
                    enc.write_str(name);
                    enc.write_u64(lo.to_bits());
                    enc.write_u64(hi.to_bits());
                }
                enc.write_bool(*include_joint_log_lik);
                enc.write_usize(*max_tracked_params);
                enc.write_u64(log_gamma_threshold.to_bits());
            }
            Self::Posterior(PosteriorSbcConfig {
                n_sims,
                baseline_sample,
                refit_sample,
                optimize_level,
                include_joint_log_lik,
                max_tracked_params,
                log_gamma_threshold,
                seq_policy,
            }) => {
                enc.write_str("posterior");
                enc.write_usize(*n_sims);
                write_sample_config(&mut enc, baseline_sample);
                write_sample_config(&mut enc, refit_sample);
                enc.write_tag(*optimize_level);
                enc.write_bool(*include_joint_log_lik);
                enc.write_usize(*max_tracked_params);
                enc.write_u64(log_gamma_threshold.to_bits());
                match seq_policy {
                    None => enc.write_tag(0),
                    Some(SeqSbcPolicy::IndependentSequence) => enc.write_tag(1),
                    Some(SeqSbcPolicy::PrefixContinuation { horizon }) => {
                        enc.write_tag(2);
                        enc.write_bool(horizon.is_some());
                        if let Some(h) = horizon {
                            enc.write_usize(*h);
                        }
                    }
                }
            }
        }
        // The vectorized maths kernels round differently from the scalar ones.
        enc.write_str(std::env::consts::ARCH);
        enc.write_bool(has_avx2_fma());
        enc.finish_hash()
    }
}

fn write_hash(enc: &mut CanonicalEncoder, hash: &ContentHash) {
    enc.write_slice(&hash.0, |e, &b| e.write_tag(b));
}

fn write_sample_config(enc: &mut CanonicalEncoder, cfg: &SampleConfig) {
    let SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed,
    } = cfg;
    enc.write_usize(*n_chains);
    enc.write_usize(*n_warmup);
    enc.write_usize(*n_draws);
    enc.write_u64(*seed);
}

/// Digest of the bound data. Reals enter as raw bits: `CanonicalEncoder::write_f64` would identify
/// `-0.0` with `0.0` and all NaNs with each other. Index maps are bound as `ints`.
fn data_hash(bound: &BoundData) -> ContentHash {
    let BoundData {
        dim_sizes,
        reals,
        ints,
    } = bound;
    let mut enc = CanonicalEncoder::new("numenomics.data.v1");
    enc.write_usize(dim_sizes.len());
    for (name, &size) in dim_sizes {
        enc.write_str(name);
        enc.write_usize(size);
    }
    enc.write_usize(reals.len());
    for (name, values) in reals {
        enc.write_str(name);
        enc.write_slice(values, |e, v| e.write_u64(v.to_bits()));
    }
    enc.write_usize(ints.len());
    for (name, values) in ints {
        enc.write_str(name);
        enc.write_slice(values, |e, &v| e.write_i64(v));
    }
    enc.finish_hash()
}

fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Directory of cached reports, one `<key>.json` file each.
#[derive(Debug, Clone)]
pub(crate) struct SbcCache {
    dir: PathBuf,
}

impl SbcCache {
    /// Uses `explicit`, else `$XDG_CACHE_HOME/numenomics/sbc`, else `$HOME/.cache/numenomics/sbc`.
    /// Returns `None` if none of them is set.
    pub(crate) fn locate(explicit: Option<&Path>) -> Option<Self> {
        let dir = match explicit {
            Some(dir) => dir.to_path_buf(),
            None => default_dir(std::env::var_os("XDG_CACHE_HOME"), std::env::var_os("HOME"))?,
        };
        Some(Self { dir })
    }

    /// Returns the report of `run` and whether it came from the cache, in which case its
    /// `elapsed_ms` is `0`. A fresh report is stored; failing to store it is only a warning.
    ///
    /// # Errors
    /// Returns the error of [`SbcRun::execute`]. Failed runs are never cached.
    pub(crate) fn get_or_execute(
        &self,
        run: &SbcRun,
        model: &Model,
        bound: &BoundData,
    ) -> Result<(SbcReport, bool), String> {
        let key = run.cache_key(model, bound).to_hex();
        if let Some(report) = self.load(&key) {
            return Ok((report, true));
        }
        let report = run.execute(model, bound)?;
        if let Err(e) = self.store(&key, &report) {
            eprintln!(
                "warning: SBC report not cached in `{}`: {e}",
                self.dir.display()
            );
        }
        Ok((report, false))
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    /// Reads the entry of `key`. Anything but an intact entry is a miss.
    fn load(&self, key: &str) -> Option<SbcReport> {
        let raw = fs::read(self.entry_path(key)).ok()?;
        let Envelope {
            magic,
            schema_version,
            key_hex,
            payload_sha256,
            payload_json,
        } = serde_json::from_slice(&raw).ok()?;
        let intact = magic == MAGIC
            && schema_version == SCHEMA_VERSION
            && key_hex == key
            && payload_sha256 == ContentHash::sha256(payload_json.as_bytes()).to_hex();
        if !intact {
            return None;
        }
        let payload: CachedReport = serde_json::from_str(&payload_json).ok()?;
        Some(payload.into())
    }

    fn store(&self, key: &str, report: &SbcReport) -> Result<(), String> {
        let payload_json =
            serde_json::to_string(&CachedReport::from(report)).map_err(|e| e.to_string())?;
        let envelope = Envelope {
            magic: MAGIC.to_owned(),
            schema_version: SCHEMA_VERSION,
            key_hex: key.to_owned(),
            payload_sha256: ContentHash::sha256(payload_json.as_bytes()).to_hex(),
            payload_json,
        };
        let encoded = serde_json::to_vec(&envelope).map_err(|e| e.to_string())?;
        write_atomic(&self.entry_path(key), &format!("sbc_{key}"), &encoded)
            .map_err(|e| e.to_string())
    }
}

/// Empty and relative values count as unset, as the XDG base directory specification requires.
fn default_dir(xdg_cache_home: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    let absolute = |var: Option<OsString>| var.map(PathBuf::from).filter(|p| p.is_absolute());
    absolute(xdg_cache_home)
        .or_else(|| absolute(home).map(|home| home.join(".cache")))
        .map(|base| base.join("numenomics").join("sbc"))
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    magic: String,
    schema_version: u32,
    key_hex: String,
    /// SHA-256 of the bytes of `payload_json`.
    payload_sha256: String,
    /// A [`CachedReport`].
    payload_json: String,
}

/// [`SbcReport`] without its wall-clock time and with floats as IEEE-754 bits, because JSON has no
/// NaN or infinity.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CachedReport {
    mode: SbcMode,
    model_name: String,
    model_hash: String,
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    n_sims: usize,
    n_failed_sims: usize,
    total_divergences: usize,
    primed_acceptance_rate_bits: u64,
    min_log_gamma_bits: u64,
    passed: bool,
    quantities: Vec<CachedQuantity>,
}

/// [`SbcQuantityResult`] with floats as IEEE-754 bits.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CachedQuantity {
    name: String,
    n_sims: usize,
    max_rank: usize,
    ranks: Vec<usize>,
    log_gamma_bits: u64,
    coverage_50_bits: u64,
    coverage_90_bits: u64,
    mean_z_score_bits: u64,
    contraction_bits: u64,
    passed: bool,
}

impl From<&SbcReport> for CachedReport {
    fn from(report: &SbcReport) -> Self {
        let SbcReport {
            mode,
            model_name,
            model_hash,
            orig_dim,
            reduced_dim,
            certificates_verified,
            n_sims,
            n_failed_sims,
            total_divergences,
            primed_acceptance_rate,
            elapsed_ms: _,
            min_log_gamma,
            passed,
            quantities,
        } = report;
        Self {
            mode: *mode,
            model_name: model_name.clone(),
            model_hash: model_hash.clone(),
            orig_dim: *orig_dim,
            reduced_dim: *reduced_dim,
            certificates_verified: *certificates_verified,
            n_sims: *n_sims,
            n_failed_sims: *n_failed_sims,
            total_divergences: *total_divergences,
            primed_acceptance_rate_bits: primed_acceptance_rate.to_bits(),
            min_log_gamma_bits: min_log_gamma.to_bits(),
            passed: *passed,
            quantities: quantities.iter().map(CachedQuantity::from).collect(),
        }
    }
}

impl From<CachedReport> for SbcReport {
    fn from(cached: CachedReport) -> Self {
        Self {
            mode: cached.mode,
            model_name: cached.model_name,
            model_hash: cached.model_hash,
            orig_dim: cached.orig_dim,
            reduced_dim: cached.reduced_dim,
            certificates_verified: cached.certificates_verified,
            n_sims: cached.n_sims,
            n_failed_sims: cached.n_failed_sims,
            total_divergences: cached.total_divergences,
            primed_acceptance_rate: f64::from_bits(cached.primed_acceptance_rate_bits),
            elapsed_ms: 0,
            min_log_gamma: f64::from_bits(cached.min_log_gamma_bits),
            passed: cached.passed,
            quantities: cached.quantities.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<&SbcQuantityResult> for CachedQuantity {
    fn from(quantity: &SbcQuantityResult) -> Self {
        let SbcQuantityResult {
            name,
            n_sims,
            max_rank,
            ranks,
            log_gamma,
            coverage_50,
            coverage_90,
            mean_z_score,
            contraction,
            passed,
        } = quantity;
        Self {
            name: name.clone(),
            n_sims: *n_sims,
            max_rank: *max_rank,
            ranks: ranks.clone(),
            log_gamma_bits: log_gamma.to_bits(),
            coverage_50_bits: coverage_50.to_bits(),
            coverage_90_bits: coverage_90.to_bits(),
            mean_z_score_bits: mean_z_score.to_bits(),
            contraction_bits: contraction.to_bits(),
            passed: *passed,
        }
    }
}

impl From<CachedQuantity> for SbcQuantityResult {
    fn from(cached: CachedQuantity) -> Self {
        Self {
            name: cached.name,
            n_sims: cached.n_sims,
            max_rank: cached.max_rank,
            ranks: cached.ranks,
            log_gamma: f64::from_bits(cached.log_gamma_bits),
            coverage_50: f64::from_bits(cached.coverage_50_bits),
            coverage_90: f64::from_bits(cached.coverage_90_bits),
            mean_z_score: f64::from_bits(cached.mean_z_score_bits),
            contraction: f64::from_bits(cached.contraction_bits),
            passed: cached.passed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    struct TempCache(SbcCache);

    impl TempCache {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "numenomics_sbc_cache_{label}_{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            Self(SbcCache { dir })
        }

        fn files(&self) -> Vec<String> {
            fs::read_dir(&self.0.dir).map_or_else(
                |_| Vec::new(),
                |entries| {
                    entries
                        .map(|e| e.expect("entry").file_name().into_string().expect("utf8"))
                        .collect()
                },
            )
        }
    }

    impl Drop for TempCache {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0.dir);
        }
    }

    fn tiny_model(prior_sd: u32) -> Model {
        let src = format!(
            "model tiny[Obs](y: real[Obs], g: int[Obs]) {{\n    mu ~ normal(0, {prior_sd})\n    \
             plate i in Obs {{\n        observe y[i] ~ normal(mu, 1)\n    }}\n}}\n"
        );
        compile_source(&src, &ModuleRegistry::new(), None).expect("compile")
    }

    fn tiny_data() -> BoundData {
        let mut bound = BoundData::new()
            .with_dim("Obs", 3)
            .with_reals("y", vec![0.5, 0.0, -0.5]);
        bound.ints.insert("g".to_owned(), vec![0, 1, 2]);
        bound
    }

    fn tiny_config() -> SbcConfig {
        SbcConfig {
            n_sims: 2,
            sample: SampleConfig {
                n_chains: 1,
                n_warmup: 20,
                n_draws: 20,
                seed: 1,
            },
            ..SbcConfig::default()
        }
    }

    fn report_with(values: [f64; 7]) -> SbcReport {
        let [rate, min, log_gamma, c50, c90, z, contraction] = values;
        SbcReport {
            mode: SbcMode::Posterior,
            model_name: "tiny \"quoted\"\n".to_owned(),
            model_hash: "ab".repeat(32),
            orig_dim: 3,
            reduced_dim: 2,
            certificates_verified: 1,
            n_sims: 4,
            n_failed_sims: 1,
            total_divergences: 5,
            primed_acceptance_rate: rate,
            elapsed_ms: 1234,
            min_log_gamma: min,
            passed: true,
            quantities: vec![SbcQuantityResult {
                name: "mu".to_owned(),
                n_sims: 3,
                max_rank: 9,
                ranks: vec![0, 9, 4],
                log_gamma,
                coverage_50: c50,
                coverage_90: c90,
                mean_z_score: z,
                contraction,
                passed: false,
            }],
        }
    }

    fn float_bits(r: &SbcReport) -> Vec<u64> {
        let q = &r.quantities[0];
        [
            r.primed_acceptance_rate,
            r.min_log_gamma,
            q.log_gamma,
            q.coverage_50,
            q.coverage_90,
            q.mean_z_score,
            q.contraction,
        ]
        .map(f64::to_bits)
        .to_vec()
    }

    fn assert_all_distinct(keys: &[ContentHash]) {
        for (i, key) in keys.iter().enumerate() {
            let first = keys.iter().position(|k| k == key);
            assert_eq!(first, Some(i), "variant {i} shares a key");
        }
    }

    #[test]
    fn key_covers_every_config_field() {
        let (model, data) = (tiny_model(5), tiny_data());
        let prior = |edit: fn(&mut SbcConfig)| {
            let mut cfg = tiny_config();
            edit(&mut cfg);
            SbcRun::Prior(cfg).cache_key(&model, &data)
        };
        let posterior = |edit: fn(&mut PosteriorSbcConfig)| {
            let run = SbcRun::new(tiny_config(), SbcMode::Posterior).expect("posterior");
            let SbcRun::Posterior(mut cfg) = run else {
                panic!("expected a posterior run");
            };
            edit(&mut cfg);
            SbcRun::Posterior(cfg).cache_key(&model, &data)
        };
        assert_eq!(prior(|_| {}), prior(|_| {}));
        assert_eq!(posterior(|_| {}), posterior(|_| {}));
        // The two base keys differ by mode alone.
        assert_all_distinct(&[
            prior(|_| {}),
            prior(|c| c.n_sims += 1),
            prior(|c| c.sample.n_chains += 1),
            prior(|c| c.sample.n_warmup += 1),
            prior(|c| c.sample.n_draws += 1),
            prior(|c| c.sample.seed += 1),
            prior(|c| c.optimize_level = 5),
            prior(|c| c.include_joint_log_lik = false),
            prior(|c| c.max_tracked_params += 1),
            prior(|c| c.log_gamma_threshold = c.log_gamma_threshold.next_up()),
            prior(|c| {
                c.primed_bounds.insert("mu".to_owned(), (0.0, 1.0));
            }),
            prior(|c| {
                c.primed_bounds.insert("mu".to_owned(), (-0.0, 1.0));
            }),
            prior(|c| {
                c.primed_bounds.insert("mu".to_owned(), (0.0, 2.0));
            }),
            prior(|c| {
                c.primed_bounds.insert("nu".to_owned(), (0.0, 1.0));
            }),
            posterior(|_| {}),
            posterior(|c| c.n_sims += 1),
            posterior(|c| c.baseline_sample.n_chains += 1),
            posterior(|c| c.baseline_sample.n_warmup += 1),
            posterior(|c| c.baseline_sample.n_draws += 1),
            posterior(|c| c.baseline_sample.seed += 1),
            posterior(|c| c.refit_sample.n_chains += 1),
            posterior(|c| c.refit_sample.n_warmup += 1),
            posterior(|c| c.refit_sample.n_draws += 1),
            posterior(|c| c.refit_sample.seed += 1),
            posterior(|c| c.optimize_level = 5),
            posterior(|c| c.include_joint_log_lik = false),
            posterior(|c| c.max_tracked_params += 1),
            posterior(|c| c.log_gamma_threshold = c.log_gamma_threshold.next_up()),
            posterior(|c| c.seq_policy = Some(SeqSbcPolicy::IndependentSequence)),
            posterior(|c| {
                c.seq_policy = Some(SeqSbcPolicy::PrefixContinuation { horizon: None });
            }),
            posterior(|c| {
                c.seq_policy = Some(SeqSbcPolicy::PrefixContinuation { horizon: Some(4) });
            }),
        ]);
    }

    #[test]
    fn key_covers_model_and_every_data_bit() {
        fn y(b: &mut BoundData) -> &mut Vec<f64> {
            b.reals.get_mut("y").expect("y")
        }
        fn g(b: &mut BoundData) -> &mut Vec<i64> {
            b.ints.get_mut("g").expect("g")
        }

        let run = SbcRun::Prior(tiny_config());
        let model = tiny_model(5);
        let data = |edit: fn(&mut BoundData)| {
            let mut bound = tiny_data();
            edit(&mut bound);
            run.cache_key(&model, &bound)
        };
        assert_all_distinct(&[
            data(|_| {}),
            run.cache_key(&tiny_model(6), &tiny_data()),
            data(|b| y(b)[0] = y(b)[0].next_up()),
            data(|b| y(b)[1] = -0.0),
            data(|b| y(b)[1] = f64::from_bits(0x7ff8_0000_0000_0000)),
            data(|b| y(b)[1] = f64::from_bits(0x7ff8_0000_0000_0001)),
            data(|b| y(b).swap(0, 2)),
            data(|b| y(b).push(0.0)),
            data(|b| g(b)[2] = -2),
            data(|b| {
                b.ints.insert("h".to_owned(), vec![]);
            }),
            data(|b| {
                b.reals.insert("h".to_owned(), vec![]);
            }),
            data(|b| {
                b.dim_sizes.insert("Obs".to_owned(), 4);
            }),
            data(|b| {
                b.dim_sizes.insert("School".to_owned(), 3);
            }),
        ]);
    }

    #[test]
    fn report_floats_round_trip_bit_for_bit() {
        let cache = TempCache::new("floats");
        let cases = [
            [f64::NAN; 7],
            [f64::INFINITY; 7],
            [f64::NEG_INFINITY; 7],
            [-0.0; 7],
            [
                1.0,
                -1.5,
                f64::MIN_POSITIVE / 2.0,
                0.1,
                f64::MAX,
                -f64::NAN,
                f64::from_bits(0x7ff8_dead_beef_0001),
            ],
        ];
        for (i, &values) in cases.iter().enumerate() {
            let report = report_with(values);
            let key = format!("{i:064x}");
            cache.0.store(&key, &report).expect("store");
            let loaded = cache.0.load(&key).expect("load");
            assert_eq!(float_bits(&loaded), float_bits(&report));
            assert_eq!(loaded.elapsed_ms, 0, "wall-clock time is not cached");
        }
        // Everything else survives too.
        let report = report_with([0.5; 7]);
        let key = "f".repeat(64);
        cache.0.store(&key, &report).expect("store");
        let expected = SbcReport {
            elapsed_ms: 0,
            ..report
        };
        assert_eq!(cache.0.load(&key), Some(expected));
        assert_eq!(cache.files().len(), cases.len() + 1, "no temporary is left");
    }

    #[test]
    fn anything_but_an_intact_entry_is_a_miss() {
        let cache = TempCache::new("corrupt");
        let (key, other) = ("a".repeat(64), "b".repeat(64));
        assert_eq!(cache.0.load(&key), None, "missing file");
        cache.0.store(&key, &report_with([0.5; 7])).expect("store");
        let path = cache.0.entry_path(&key);
        let good = fs::read(&path).expect("read");
        let expected = cache.0.load(&key).expect("intact");

        // An entry copied to the address of another key.
        fs::copy(&path, cache.0.entry_path(&other)).expect("copy");
        assert_eq!(cache.0.load(&other), None);

        for len in 0..good.len() {
            fs::write(&path, &good[..len]).expect("truncate");
            assert_eq!(cache.0.load(&key), None, "truncated to {len} bytes");
        }
        for i in 0..good.len() {
            for bit in 0..8 {
                let mut bad = good.clone();
                bad[i] ^= 1 << bit;
                fs::write(&path, &bad).expect("flip");
                // A flip that JSON decodes to the same text may hit, but never with other data.
                if let Some(report) = cache.0.load(&key) {
                    assert_eq!(report, expected, "bit {bit} of byte {i}");
                }
            }
        }

        let edited = |edit: fn(&mut Envelope)| {
            let mut envelope: Envelope = serde_json::from_slice(&good).expect("envelope");
            edit(&mut envelope);
            fs::write(&path, serde_json::to_vec(&envelope).expect("encode")).expect("write");
            cache.0.load(&key)
        };
        assert_eq!(edited(|_| {}), Some(expected));
        assert_eq!(edited(|e| e.magic = "NUMSBC0".to_owned()), None);
        assert_eq!(edited(|e| e.schema_version += 1), None);
        assert_eq!(edited(|e| e.key_hex = "b".repeat(64)), None);
        assert_eq!(edited(|e| e.payload_sha256 = "0".repeat(64)), None);
        assert_eq!(edited(|e| e.payload_json.push(' ')), None);
        // A payload of another shape misses although its digest matches.
        assert_eq!(
            edited(|e| {
                e.payload_json = "{}".to_owned();
                e.payload_sha256 = ContentHash::sha256(b"{}").to_hex();
            }),
            None
        );
    }

    #[test]
    fn hit_equals_the_run_and_failures_are_not_cached() {
        let cache = TempCache::new("run");
        let (model, data) = (tiny_model(5), tiny_data());
        let run = SbcRun::Prior(tiny_config());
        let (fresh, cached) = cache.0.get_or_execute(&run, &model, &data).expect("run");
        assert!(!cached);
        let (hit, cached) = cache.0.get_or_execute(&run, &model, &data).expect("hit");
        assert!(cached);
        let expected = SbcReport {
            elapsed_ms: 0,
            ..fresh
        };
        assert_eq!(hit, expected);
        let key = run.cache_key(&model, &data).to_hex();
        assert_eq!(cache.files(), [format!("{key}.json")]);

        let invalid = SbcRun::Prior(SbcConfig {
            n_sims: 0,
            ..tiny_config()
        });
        for _ in 0..2 {
            assert!(cache.0.get_or_execute(&invalid, &model, &data).is_err());
        }
        assert_eq!(cache.files().len(), 1);
    }

    #[test]
    fn unusable_cache_directory_does_not_fail_the_run() {
        let cache = TempCache::new("unusable");
        fs::create_dir_all(&cache.0.dir).expect("create dir");
        let file = cache.0.dir.join("file");
        fs::write(&file, b"").expect("write");
        let blocked = SbcCache {
            dir: file.join("sub"),
        };
        let run = SbcRun::Prior(tiny_config());
        let (_, cached) = blocked
            .get_or_execute(&run, &tiny_model(5), &tiny_data())
            .expect("run without cache");
        assert!(!cached);
    }

    #[test]
    fn previous_sbc_abi_version_entry_is_cache_miss() {
        const { assert!(SBC_ABI_VERSION >= 6) };
        let cache = TempCache::new("abi_bump");
        let (model, data) = (tiny_model(5), tiny_data());
        let run = SbcRun::Prior(tiny_config());

        let old_key = run
            .cache_key_with_abi_version(&model, &data, SBC_ABI_VERSION - 1)
            .to_hex();
        let cur_key = run.cache_key(&model, &data).to_hex();
        assert_ne!(
            old_key, cur_key,
            "bumping SBC_ABI_VERSION must produce a distinct cache key"
        );

        let (fresh, cached) = cache.0.get_or_execute(&run, &model, &data).expect("run");
        assert!(!cached);
        // Move the cached file under the previous ABI version's key to simulate a pre-bump cache.
        let cur_path = cache.0.entry_path(&cur_key);
        fs::remove_file(&cur_path).expect("remove current entry");
        cache.0.store(&old_key, &fresh).expect("store old entry");
        assert!(cache.0.load(&old_key).is_some());
        assert_eq!(
            cache.0.load(&cur_key),
            None,
            "cache entry stored under previous SBC_ABI_VERSION must miss"
        );
        let (_, hit_after_bump) = cache
            .0
            .get_or_execute(&run, &model, &data)
            .expect("recompute after bump");
        assert!(
            !hit_after_bump,
            "stale previous-ABI cache entry must not be returned as a cache hit"
        );
    }

    #[test]
    fn posterior_run_rejects_primed_bounds() {
        let mut cfg = tiny_config();
        cfg.primed_bounds.insert("mu".to_owned(), (0.0, 1.0));
        assert!(SbcRun::new(cfg.clone(), SbcMode::Prior).is_ok());
        assert!(SbcRun::new(cfg, SbcMode::Posterior).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn default_directory_prefers_xdg_and_ignores_relative_values() {
        let dir = |xdg: Option<&str>, home: Option<&str>| {
            default_dir(xdg.map(OsString::from), home.map(OsString::from))
        };
        let xdg = Some(PathBuf::from("/xdg/numenomics/sbc"));
        let home = Some(PathBuf::from("/home/u/.cache/numenomics/sbc"));
        assert_eq!(dir(Some("/xdg"), Some("/home/u")), xdg);
        assert_eq!(dir(Some("/xdg"), None), xdg);
        for unset in [None, Some(""), Some("relative")] {
            assert_eq!(dir(unset, Some("/home/u")), home);
            assert_eq!(dir(unset, unset), None);
        }
        let explicit = SbcCache::locate(Some(Path::new("here"))).expect("explicit");
        assert_eq!(explicit.dir, Path::new("here"));
    }
}
