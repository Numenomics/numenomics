//! Bounded in-memory cache of certified [`CompiledPlan`]s, addressed by content.
//!
//! The cache is an owned value: no global state, no clock, and no filesystem, so it also runs on
//! `wasm32-unknown-unknown`.

use crate::plan::{CompileOptions, CompiledPlan, PassError, compile_plan};
use numenomics_model::{Atom, CanonicalEncoder, ContentHash, ExprKind, Literal, Model, SourceSpan};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Version of the plans produced by [`compile_plan`], keyed into every cache built on them.
///
/// Bump it whenever a change to the pass stack alters the plan, or the reduced posterior bound from
/// it, for an unchanged model and options.
pub const COMPILER_ABI_VERSION: u32 = 23;

/// Default number of plans held by a [`PlanCache`].
pub const DEFAULT_PLAN_CACHE_CAP: usize = 32;

/// Least-recently-used cache in front of [`compile_plan`].
#[derive(Debug, Clone)]
pub struct PlanCache {
    entries: BTreeMap<ContentHash, Entry>,
    capacity: usize,
    /// Logical access counter that orders entries by recency.
    clock: u64,
    hits: u64,
    misses: u64,
}

#[derive(Debug, Clone)]
struct Entry {
    plan: Arc<CompiledPlan>,
    last_used: u64,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_PLAN_CACHE_CAP)
    }
}

impl PlanCache {
    /// Creates an empty cache holding up to [`DEFAULT_PLAN_CACHE_CAP`] plans.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty cache holding up to `capacity` plans (at least one).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            capacity: capacity.max(1),
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Returns the plan of `model` under `opts`, compiling it only if it is not cached.
    ///
    /// The returned plan equals what [`compile_plan`] would produce, source spans included: a model
    /// that differs only in formatting is compiled anew.
    ///
    /// # Errors
    /// Returns the [`PassError`] of [`compile_plan`]. Failures are never cached.
    pub fn get_or_compile(
        &mut self,
        model: &Model,
        opts: CompileOptions,
    ) -> Result<Arc<CompiledPlan>, PassError> {
        let key = plan_key(model, opts);
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = self.clock;
            self.hits += 1;
            return Ok(Arc::clone(&entry.plan));
        }

        self.misses += 1;
        let plan = Arc::new(compile_plan(model, opts)?);
        if self.entries.len() >= self.capacity {
            self.evict_least_recently_used();
        }
        self.entries.insert(
            key,
            Entry {
                plan: Arc::clone(&plan),
                last_used: self.clock,
            },
        );
        Ok(plan)
    }

    /// Number of lookups answered from the cache.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Number of lookups that had to compile, failed compiles included.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Number of plans currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no plan is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops every cached plan. The hit and miss counts are kept.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn evict_least_recently_used(&mut self) {
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(&key, _)| key);
        if let Some(key) = oldest {
            self.entries.remove(&key);
        }
    }
}

/// Digest of everything [`compile_plan`] reads.
///
/// `optimize` is keyed verbatim, although levels `1..=2` run the same passes, because
/// [`CompiledPlan::optimize`] records it verbatim.
fn plan_key(model: &Model, opts: CompileOptions) -> ContentHash {
    let CompileOptions {
        optimize,
        certified,
        enable_dense_gp,
        enable_dynamic_block,
        enable_kronecker_gp,
        enable_circulant_gp,
        circulant_gp_min_dim,
        enable_thin_qr,
        enable_helmert_collapse,
        enable_helmert_zero_mean,
        enable_partial_centering,
        ablated,
    } = opts;
    let mut enc = CanonicalEncoder::new("numenomics.cache.plan.v1");
    enc.write_u32(COMPILER_ABI_VERSION);
    enc.write_slice(&model.content_hash().0, |e, &b| e.write_tag(b));
    enc.write_tag(optimize);
    enc.write_bool(certified);
    enc.write_bool(enable_dense_gp);
    enc.write_bool(enable_dynamic_block);
    enc.write_bool(enable_kronecker_gp);
    enc.write_bool(enable_circulant_gp);
    enc.write_u64(circulant_gp_min_dim as u64);
    enc.write_bool(enable_thin_qr);
    enc.write_bool(enable_helmert_collapse);
    enc.write_bool(enable_helmert_zero_mean);
    enc.write_bool(enable_partial_centering);
    enc.write_u32(ablated.bits());
    enc.write_slice(&source_fingerprint(model).0, |e, &b| e.write_tag(b));
    enc.finish_hash()
}

/// Digest of what [`Model::content_hash`] leaves out but a plan carries: every source span, and the
/// exact bits of real constants (the content hash folds `-0.0` into `0.0` and all NaNs into one).
fn source_fingerprint(model: &Model) -> ContentHash {
    // Destructured without `..`, so that a new field must be considered here.
    let Model {
        name: _,
        module: _,
        dims,
        vars,
        exprs,
        factors,
        emits,
        user_odes,
        user_algebras,
        span,
    } = model;
    let mut enc = CanonicalEncoder::new("numenomics.cache.spans.v1");
    write_span(&mut enc, *span);
    enc.write_slice(dims, |e, d| write_span(e, d.span));
    enc.write_slice(vars, |e, v| write_span(e, v.span));
    enc.write_slice(exprs.nodes(), |e, node| {
        write_span(e, node.span);
        if let ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(value))
                | Atom::Fill {
                    value: Literal::Real(value),
                },
            ..
        } = node.kind
        {
            e.write_u64(value.to_bits());
        }
    });
    enc.write_slice(factors, |e, f| write_span(e, f.span));
    enc.write_slice(emits, |e, em| write_span(e, em.span));
    enc.write_slice(user_odes, |e, ode| write_span(e, ode.span));
    if !user_algebras.is_empty() {
        enc.write_slice(user_algebras, |e, alg| write_span(e, alg.span));
    }
    enc.finish_hash()
}

fn write_span(enc: &mut CanonicalEncoder, span: SourceSpan) {
    let SourceSpan {
        file_id,
        start,
        end,
    } = span;
    enc.write_u32(file_id.0);
    enc.write_u32(start);
    enc.write_u32(end);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::AblatablePass;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    fn compiler_abi_version_bumped_and_plan_cache_keys_ablated_passes() {
        const {
            assert!(
                COMPILER_ABI_VERSION >= 13,
                "Round 2 hostile gate must bump COMPILER_ABI_VERSION to at least 13"
            );
        }
        let src = r"
model cache_test(y: real) {
    mu ~ normal(0, 1)
    observe y ~ normal(mu, 1)
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let base_opts = CompileOptions::default();
        let base_key = plan_key(&model, base_opts);

        // Simulated prior ABI version (11) MUST yield a distinct key from current ABI (12).
        let mut enc_old = CanonicalEncoder::new("numenomics.cache.plan.v1");
        enc_old.write_u32(COMPILER_ABI_VERSION - 1);
        enc_old.write_slice(&model.content_hash().0, |e, &b| e.write_tag(b));
        enc_old.write_tag(base_opts.optimize);
        enc_old.write_bool(base_opts.certified);
        enc_old.write_bool(base_opts.enable_dense_gp);
        enc_old.write_bool(base_opts.enable_dynamic_block);
        enc_old.write_bool(base_opts.enable_kronecker_gp);
        enc_old.write_bool(base_opts.enable_circulant_gp);
        enc_old.write_u64(base_opts.circulant_gp_min_dim as u64);
        enc_old.write_bool(base_opts.enable_thin_qr);
        enc_old.write_bool(base_opts.enable_helmert_collapse);
        enc_old.write_bool(base_opts.enable_helmert_zero_mean);
        enc_old.write_bool(base_opts.enable_partial_centering);
        enc_old.write_u32(base_opts.ablated.bits());
        enc_old.write_slice(&source_fingerprint(&model).0, |e, &b| e.write_tag(b));
        assert_ne!(
            base_key,
            enc_old.finish_hash(),
            "bumping COMPILER_ABI_VERSION must invalidate cached plans"
        );

        // Every ablatable pass (including Wave 1B passes) produces a distinct cache key and miss.
        let mut cache = PlanCache::new();
        let p0 = cache.get_or_compile(&model, base_opts).expect("compile");
        assert_eq!(cache.misses(), 1);
        let _ = cache.get_or_compile(&model, base_opts).expect("hit");
        assert_eq!(cache.hits(), 1);

        for &pass in &[
            AblatablePass::HoistInvDiv,
            AblatablePass::BatchedMvNormal,
            AblatablePass::KroneckerGp,
            AblatablePass::CirculantGp,
            AblatablePass::ThinQr,
            AblatablePass::HelmertCollapse,
            AblatablePass::HelmertZeroMean,
            AblatablePass::PartialCenter,
        ] {
            let ab_opts = base_opts.with_ablated_pass(pass);
            assert_ne!(base_key, plan_key(&model, ab_opts));
            let p_ab = cache.get_or_compile(&model, ab_opts).expect("compile ab");
            assert_eq!(p_ab.ablated_passes, ab_opts.ablated);
            assert_ne!(p0.ablated_passes, p_ab.ablated_passes);
        }
    }
}
