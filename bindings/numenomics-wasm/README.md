# numenomics-wasm

WebAssembly bindings for **Numenomics PPL** (`.num`) powering in-browser model checking, formatting, certificate replay, data-informed compilation (`explain_num`), multi-chain Web Worker sampling, direct posterior predictive checks & PSIS-LOO, tabular CSV/TSV import, and Arrow IPC / ZIP bundle export.

## Building with `+simd128`

Build the `wasm32-unknown-unknown` package with WebAssembly SIMD enabled (`+simd128`):

```bash
RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build bindings/numenomics-wasm --target web --release
```

Type-check from the workspace root:

```bash
cargo check --target wasm32-unknown-unknown -p numenomics-wasm
```

## Core Browser Workflow

### 1. Check, Format, Explain & Import Tabular Data

```js
import init, {
  check_num,
  format_num,
  explain_num,
  parse_tabular_for_model,
  estimate_fit_resources,
} from "./pkg/numenomics_wasm.js";

await init();

const check = JSON.parse(check_num(modelSource, null));
const formatted = format_num(modelSource);

// Import CSV/TSV directly into model-validated BoundData JSON (with factor encodings)
const bound = JSON.parse(
  parse_tabular_for_model(csvText, modelSource, null, null)
);
const dataJson = bound.data_json;

const explanation = JSON.parse(explain_num(modelSource, dataJson, null, 6));
const estimate = JSON.parse(
  estimate_fit_resources(modelSource, dataJson, 4, 500, 250, null)
);
```

### 2. Web Worker Per-Chain Sampling (`sample_num_chain` + `combine_chain_fits`)

For responsive multi-chain browser execution without blocking the UI thread, spawn one Web Worker per chain calling `sample_num_chain` (which returns a flat `Float64Array` draw buffer plus compact per-chain metadata including real NUTS treedepth and divergence tracking), then merge all chains on the main thread with `combine_chain_fits`:

```js
// Inside each Web Worker (`chainIndex = 0..nChains-1`):
const chainResult = sample_num_chain(
  modelSource,
  dataJson,
  null,
  chainIndex,
  250,    // warmup
  500,    // draws
  42n,    // seed (u64)
  "nuts"  // sampler id
);
const meta = JSON.parse(chainResult.metadata_json);
const draws = chainResult.draws(); // Float64Array [n_draws * n_params]

// On the coordinator thread after concatenating per-chain Float64Arrays:
const combinedJson = combine_chain_fits(
  concatenatedFlatDraws,
  JSON.stringify(chainMetadataList)
);
```

Single-call sequential sampling is also available via `sample_num(...)`.

### 3. Direct Posterior Predictive Checks & PSIS-LOO (`compute_predictive_checks`)

Compute posterior predictive checks (PPC) and Hurwitz-Zeta debiased PSIS-LOO-CV directly from already-combined multi-chain flat draws and fit metadata without rerunning MCMC:

```js
const checks = JSON.parse(
  compute_predictive_checks(
    modelSource,
    dataJson,
    combinedJson,
    concatenatedFlatDraws,
    42n
  )
);
// checks.posterior_predictive, checks.loo (elpd_loo, p_loo, max_pareto_k, pointwise Pareto-k)
```

### 4. Arrow IPC & ZIP Fit Bundle Export

Export draws directly as an Apache Arrow IPC stream (`Uint8Array`) or a self-contained reproducible ZIP bundle containing the `.num` source, data JSON, diagnostics JSON, Arrow draws, and optional CSV:

```js
const arrowBytes = export_draws_arrow(
  JSON.stringify(paramNames),
  concatenatedFlatDraws,
  nChains,
  nDraws
);

const zipBytes = export_fit_bundle_zip(
  modelSource,
  dataJson,
  combinedJson,
  JSON.stringify(paramNames),
  concatenatedFlatDraws,
  nChains,
  nDraws,
  true // include CSV
);
```

## License

Licensed under the [Apache License, Version 2.0](../../LICENSE).
