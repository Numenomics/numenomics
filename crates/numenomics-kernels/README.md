# `numenomics-kernels`

Zero-dependency `#![no_std]` leaf crate holding the discrete, bit-level, and index-arithmetic primitives whose compiled MIR is deductively verified by [`cargo-anneal`](https://github.com/google/anneal) (`proofs/`) and dynamically checked under Miri.

Every production crate (`numenomics-core`, `numenomics-algo`, `numenomics-cascade`, `numenomics-gpu`, `numenomics-sbi`) calls directly into `numenomics-kernels`, eliminating cross-repository source copies: the exact `.rs` files compiled into `numenomics` are the exact files `cargo anneal verify` extracts MIR from.

## Verified Modules

All 16 modules (24 proof units covering every function of the crate) are verified in [`proofs/verify.sh`](proofs/verify.sh) alongside 29 seeded mutant rejections.

| Module | Anneal Spec | Contract |
| :--- | :--- | :--- |
| [`src/stage.rs`](src/stage.rs) | [`proofs/stage/Spec.lean`](proofs/stage/Spec.lean) | 32-bit `(stage, local_id)` packing and injectivity for tags $< 2^{12}$ and IDs $< 2^{20}$ |
| [`src/cascade.rs`](src/cascade.rs) | [`proofs/cascade/Spec.lean`](proofs/cascade/Spec.lean) | Cascade DEO parity edge counts, discovery reserve, Stage-0 fallback allowance, and monotonic stop latch |
| [`src/walnuts.rs`](src/walnuts.rs) | [`proofs/walnuts/Spec.lean`](proofs/walnuts/Spec.lean) | WALNUTS halving cap ($\min(m, 10)$), dyadic shift ($2^k \in [1, 1024]$), and planar fold hysteresis |
| [`src/philox.rs`](src/philox.rs) | [`proofs/philox/Spec.lean`](proofs/philox/Spec.lean) | Exact four output words of one `Philox-4x32` round for every counter and key |
| [`src/pfn.rs`](src/pfn.rs) | [`proofs/pfn/Spec.lean`](proofs/pfn/Spec.lean) | `DeFinettiEpistemicPFN` discrete scalar kernels (visibility mask, dyadic CDF tickets, conformal rank, integer TV) |
| [`src/soa_index.rs`](src/soa_index.rs) | [`proofs/soa_index/padded_stride/Spec.lean`](proofs/soa_index/padded_stride/Spec.lean), [`total_len`](proofs/soa_index/total_len/Spec.lean), [`flat_index`](proofs/soa_index/flat_index/Spec.lean), [`midpoint_uniform23_numerator`](proofs/soa_index/midpoint_uniform23_numerator/Spec.lean) | `SoaParticleBuffer` warp-aligned stride (total, zero-safe, overflow-checked), total buffer length, flat index bounds/injectivity, and odd 24-bit open-interval uniform numerator in $[1, 2^{24}-1]$ |
| [`src/slot_pool.rs`](src/slot_pool.rs) | [`proofs/slot_pool/n_words/Spec.lean`](proofs/slot_pool/n_words/Spec.lean), [`acquire_slot_index`](proofs/slot_pool/acquire_slot_index/Spec.lean), [`claim_mask`](proofs/slot_pool/claim_mask/Spec.lean), [`release_word`](proofs/slot_pool/release_word/Spec.lean), [`release_bit`](proofs/slot_pool/release_bit/Spec.lean), [`release_mask`](proofs/slot_pool/release_mask/Spec.lean) | `ScratchSlotPool` word count (`div_ceil(64)`), lowest-free-slot selection and bounds, claim/release bitmasks, and word/bit decomposition laws |
| [`src/v06_schedule.rs`](src/v06_schedule.rs) | [`proofs/v06_schedule/Spec.lean`](proofs/v06_schedule/Spec.lean) | Cascade halving cap ($\le 5$, $\le 3$ calm), sample-size-aware DPLR rank budget, monotonic 4-stage warmup boundaries, warmup-only dead-trap ELBO dominance predicate, divergence escalation gate ($\ge 3$ divergences, or a nonzero count at a rate $\ge 1\%$), strict smooth early-warmup exit gate, and evidence-gated WALNUTS smooth disable predicate |
| [`src/v06_checkers.rs`](src/v06_checkers.rs) | [`proofs/v06_checkers/Spec.lean`](proofs/v06_checkers/Spec.lean) | Cascade IR pass structural admission, `OutputContract` RQMC gate, Schur block dimension validity, CPR distance-2 color conflict checker, defensive mixture weight validity, and Sobol digital-shift XOR involutivity |
| [`src/v06_density_gate.rs`](src/v06_density_gate.rs) | [`proofs/v06_density_gate/Spec.lean`](proofs/v06_density_gate/Spec.lean) | Draws sampled on a compiled density are released iff at least one was audited and all audited ones were confirmed; audited positions are distinct, in range and include the last draw; checks, a discarded run and its repetition together stay within the evaluation budget |
| [`src/v08_envelope.rs`](src/v08_envelope.rs) | [`proofs/v08_envelope/Spec.lean`](proofs/v08_envelope/Spec.lean) | Cascade v0.8 overflow-free dimension and warmup-budget admission gates for exact-Hessian `RowMhmc` whitening (`2 * dim + 128 <= warm_left`) and black-box `CondGaussianTransport` discovery (`80 + 6 * dim <= warm_left / 4`) |
| [`src/heavy_tail.rs`](src/heavy_tail.rs) | [`proofs/heavy_tail/Spec.lean`](proofs/heavy_tail/Spec.lean) | Heavy-tail radial-doubling probe, routing gate, strict binary Laplace provenance gate, frozen Student-t IMH admission, fixed-period rescue schedule, overflow-safe frozen thinning, and monotone annealing stage index |
| [`src/basin_evidence.rs`](src/basin_evidence.rs) | [`proofs/basin_evidence/Spec.lean`](proofs/basin_evidence/Spec.lean) | Rule that drops a basin of the posterior: fires iff the gap in log mass exceeds threshold plus margin over the integers, so never when the true gap is within the threshold, for every input including saturated ones |
| [`src/coordinate_symmetry.rs`](src/coordinate_symmetry.rs) | [`proofs/coordinate_symmetry/Spec.lean`](proofs/coordinate_symmetry/Spec.lean) | Choice of one of `n` symmetries from a 32-bit word: `floor(word * n / 2^32)` without wrap-around, below `n` for `n > 0`, and every index is chosen by `floor(2^32 / n)` words or one more |
| [`src/child_funnels.rs`](src/child_funnels.rs) | [`proofs/child_funnels/Spec.lean`](proofs/child_funnels/Spec.lean) | Search for funnel children: gradients that it costs, without wrap-around; a fit runs only if it leaves three quarters of the evaluations; its transport is installed iff there are both children and drivers and the spread of the log-scales at unseen points at least halves, the first time only if the number of children times the squared spread is at least one |
| [`src/warmup_split.rs`](src/warmup_split.rs) | [`proofs/warmup_split/Spec.lean`](proofs/warmup_split/Spec.lean) | Split of a limited warmup: the search for basins stays within the warmup window; the kernel then gets the rest of the window and at least two fifths of what is left of the run, never more than there is, whatever the search spent |

## Verification

```bash
# 1. Deductive MIR verification (24 units, every function of the crate) + 29 mutant rejections (Linux x86-64 with bubblewrap & zstd)
bash crates/numenomics-kernels/proofs/install.sh
bash crates/numenomics-kernels/proofs/verify.sh

# 2. Miri Undefined Behavior, Tree Borrows, and concurrency checks
cargo +nightly miri test -p numenomics-kernels
cargo +nightly miri test -p numenomics-gpu --test miri_vnext_soa
cargo +nightly miri test -p numenomics-sbi --test miri_sbi
```
