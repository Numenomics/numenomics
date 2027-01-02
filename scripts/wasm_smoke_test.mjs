#!/usr/bin/env node
/**
 * Headless Node.js end-to-end smoke test for the compiled `numenomics-wasm`
 * (`wasm-pack build --target web`, `+simd128`) browser bundle.
 *
 * Instantiates the exact `.wasm` binary + ES module glue shipped to browsers
 * and exercises:
 *   - bundle completeness (`.js`, `.wasm`, `.d.ts`, `package.json`)
 *   - `check_num`, `format_num`, `explain_num`, `list_samplers`, `check_webgpu_fp64_rejected`
 *   - `parse_tabular_for_model` (RFC-4180 CSV + hierarchical group encoding)
 *   - `sample_num` (full multi-chain PPL fit)
 *   - `sample_num_chain` + `combine_chain_fits` + `compute_predictive_checks`
 *   - `export_draws_arrow` (Apache Arrow IPC File magic & payload)
 *   - `export_fit_bundle_zip` (PKZIP archive with all 5 bundle entries)
 *   - `run_nuts_golden_typed` (binary Float64Array typed result)
 *
 * Usage:
 *   node scripts/wasm_smoke_test.mjs <path-to-wasm-pack-pkg-dir>
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const pkgArg = process.argv[2];
if (!pkgArg) {
  console.error("Usage: node scripts/wasm_smoke_test.mjs <wasm-pkg-dir>");
  process.exit(2);
}

const pkgDir = path.resolve(pkgArg);

const REQUIRED_FILES = [
  "numenomics_wasm.js",
  "numenomics_wasm_bg.wasm",
  "numenomics_wasm.d.ts",
  "numenomics_wasm_bg.wasm.d.ts",
  "package.json",
];

for (const filename of REQUIRED_FILES) {
  const fullPath = path.join(pkgDir, filename);
  assert.ok(fs.existsSync(fullPath), `Missing expected wasm-pack output file: ${fullPath}`);
  const stat = fs.statSync(fullPath);
  assert.ok(stat.size > 0, `Empty wasm-pack output file: ${fullPath}`);
}

const MAX_WASM_BYTES = 25 * 1024 * 1024;
const wasmStat = fs.statSync(path.join(pkgDir, "numenomics_wasm_bg.wasm"));
assert.ok(
  wasmStat.size < MAX_WASM_BYTES,
  `numenomics_wasm_bg.wasm size ${wasmStat.size} bytes (${(wasmStat.size / (1024 * 1024)).toFixed(2)} MiB) must be < 25 MiB (${MAX_WASM_BYTES} bytes)`,
);

const dtsText = fs.readFileSync(path.join(pkgDir, "numenomics_wasm.d.ts"), "utf8");
for (const expectedExport of [
  "check_num",
  "format_num",
  "explain_num",
  "sample_num",
  "sample_num_chain",
  "combine_chain_fits",
  "compute_predictive_checks",
  "export_draws_arrow",
  "export_fit_bundle_zip",
  "parse_tabular_for_model",
  "run_nuts_golden_typed",
]) {
  assert.ok(
    dtsText.includes(expectedExport),
    `numenomics_wasm.d.ts is missing declaration for ${expectedExport}`,
  );
}

const pkgJson = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
assert.equal(pkgJson.name, "numenomics-wasm", "unexpected package.json name");

const wasmBytes = fs.readFileSync(path.join(pkgDir, "numenomics_wasm_bg.wasm"));
const modUrl = pathToFileURL(path.join(pkgDir, "numenomics_wasm.js")).href;
const wasm = await import(modUrl);
await wasm.default({ module_or_path: wasmBytes });

const SCHOOLS_MODEL = `
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
`;

const SCHOOLS_CSV = [
  "school,y",
  '"Lincoln, High",12.5',
  "Adams,8.0",
  '"Lincoln, High",14.0',
  '"O""Brien",-1.5',
  "Adams,7.5",
].join("\n");

// 1. Model inspection & formatting
const checkRes = JSON.parse(wasm.check_num(SCHOOLS_MODEL, "schools"));
assert.equal(checkRes.ok, true, `check_num failed: ${JSON.stringify(checkRes)}`);

const formatted = wasm.format_num(SCHOOLS_MODEL);
assert.ok(formatted.includes("model schools"), "format_num did not preserve model header");

const samplers = JSON.parse(wasm.list_samplers());
assert.ok(Array.isArray(samplers) && samplers.length > 0, "list_samplers returned empty list");

const webgpuMsg = wasm.check_webgpu_fp64_rejected();
assert.ok(
  typeof webgpuMsg === "string" && webgpuMsg.length > 0,
  "check_webgpu_fp64_rejected should return an error message",
);

// 2. Tabular CSV -> .num data JSON + deterministic hierarchical group encoding
const tabular = JSON.parse(
  wasm.parse_tabular_for_model(SCHOOLS_CSV, SCHOOLS_MODEL, "schools", undefined),
);
assert.equal(tabular.delimiter, ",");
assert.equal(tabular.n_rows, 5);
assert.equal(tabular.dims.School, 3);
assert.equal(tabular.dims.Obs, 5);
assert.deepEqual(tabular.group_encodings.school, ["Adams", "Lincoln, High", 'O"Brien']);
const dataJson = tabular.data_json;

// 3. Explain + certificate verification
const explainRes = JSON.parse(wasm.explain_num(SCHOOLS_MODEL, dataJson, "schools", 2));
assert.equal(explainRes.model_name, "schools");
assert.ok(
  typeof explainRes.certificates_verified === "number",
  "explain_num missing certificates_verified",
);

// 4. Direct multi-chain sample_num
const fitRes = JSON.parse(
  wasm.sample_num(SCHOOLS_MODEL, dataJson, "schools", 2, 30, 25, 42n, undefined),
);
assert.equal(fitRes.chains, 2);
assert.equal(fitRes.draws, 25);
assert.ok(Array.isArray(fitRes.summaries) && fitRes.summaries.length > 0, "sample_num missing summaries");
for (const row of fitRes.summaries) {
  assert.ok(Number.isFinite(row.mean), `non-finite summary mean for ${row.name}`);
}

// 5. Per-chain Web Worker pipeline: sample_num_chain -> combine_chain_fits -> compute_predictive_checks
const nChains = 2;
const nDraws = 25;
const chainMetas = [];
const chainChunks = [];
let nParams = 0;
let paramNamesJson = "[]";

for (let c = 0; c < nChains; c++) {
  const chainFit = wasm.sample_num_chain(
    SCHOOLS_MODEL,
    dataJson,
    "schools",
    c,
    30,
    nDraws,
    123n,
    undefined,
  );
  try {
    assert.equal(chainFit.chain_index, c);
    assert.equal(chainFit.n_draws, nDraws);
    assert.ok(chainFit.n_params > 0, "chainFit.n_params must be > 0");
    if (c === 0) {
      nParams = chainFit.n_params;
      paramNamesJson = chainFit.param_names_json;
    } else {
      assert.equal(chainFit.n_params, nParams);
      assert.equal(chainFit.param_names_json, paramNamesJson);
    }
    const meta = JSON.parse(chainFit.metadata_json);
    const draws = chainFit.take_draws();
    assert.ok(draws instanceof Float64Array, "take_draws() must return Float64Array");
    assert.equal(draws.length, nDraws * nParams);
    for (let i = 0; i < draws.length; i++) {
      assert.ok(Number.isFinite(draws[i]), `non-finite draw at chain ${c}, idx ${i}`);
    }
    chainMetas.push(meta);
    chainChunks.push(draws);
  } finally {
    chainFit.free();
  }
}

const flatDraws = new Float64Array(nChains * nDraws * nParams);
for (let c = 0; c < nChains; c++) {
  flatDraws.set(chainChunks[c], c * nDraws * nParams);
}

const combinedJson = wasm.combine_chain_fits(flatDraws, JSON.stringify(chainMetas));
const combined = JSON.parse(combinedJson);
assert.equal(combined.chains, nChains);
assert.equal(combined.draws, nDraws);
assert.ok(Array.isArray(combined.summaries) && combined.summaries.length === nParams);

const predChecks = JSON.parse(
  wasm.compute_predictive_checks(SCHOOLS_MODEL, dataJson, combinedJson, flatDraws, 999n),
);
assert.ok(
  predChecks.posterior_predictive != null || predChecks.ppc != null,
  `compute_predictive_checks missing posterior predictive output: ${Object.keys(predChecks)}`,
);
assert.ok(
  predChecks.loo != null,
  `compute_predictive_checks missing loo output: ${Object.keys(predChecks)}`,
);

// 6. Apache Arrow IPC File export
const arrowBytes = wasm.export_draws_arrow(paramNamesJson, flatDraws, nChains, nDraws);
assert.ok(arrowBytes instanceof Uint8Array, "export_draws_arrow must return Uint8Array");
assert.ok(arrowBytes.length > 12, "Arrow IPC payload too small");
const arrowHead = Buffer.from(arrowBytes.subarray(0, 6)).toString("ascii");
const arrowTail = Buffer.from(arrowBytes.subarray(arrowBytes.length - 6)).toString("ascii");
assert.equal(arrowHead, "ARROW1", "Arrow IPC header magic mismatch");
assert.equal(arrowTail, "ARROW1", "Arrow IPC footer magic mismatch");

// 7. Full ZIP workspace bundle export (with CSV)
const zipBytes = wasm.export_fit_bundle_zip(
  SCHOOLS_MODEL,
  dataJson,
  combinedJson,
  paramNamesJson,
  flatDraws,
  nChains,
  nDraws,
  true,
);
assert.ok(zipBytes instanceof Uint8Array, "export_fit_bundle_zip must return Uint8Array");
assert.equal(zipBytes[0], 0x50);
assert.equal(zipBytes[1], 0x4b);
assert.equal(zipBytes[2], 0x03);
assert.equal(zipBytes[3], 0x04);
const eocdOff = zipBytes.length - 22;
assert.equal(zipBytes[eocdOff], 0x50);
assert.equal(zipBytes[eocdOff + 1], 0x4b);
assert.equal(zipBytes[eocdOff + 2], 0x05);
assert.equal(zipBytes[eocdOff + 3], 0x06);
const entryCount = zipBytes[eocdOff + 10] | (zipBytes[eocdOff + 11] << 8);
assert.equal(entryCount, 5, `expected 5 ZIP entries, found ${entryCount}`);
const zipAscii = Buffer.from(zipBytes).toString("latin1");
for (const entryName of ["model.num", "data.json", "draws.arrow", "diagnostics.json", "draws.csv"]) {
  assert.ok(zipAscii.includes(entryName), `ZIP bundle missing entry ${entryName}`);
}

// 8. Golden NUTS typed result check
const nutsTyped = wasm.run_nuts_golden_typed("standard_normal", 2, 2, 20, 25, 7n);
try {
  assert.equal(nutsTyped.n_chains, 2);
  assert.equal(nutsTyped.n_draws, 25);
  assert.equal(nutsTyped.n_params, 2);
  const nutsDraws = nutsTyped.take_draws_unconstrained();
  assert.ok(nutsDraws instanceof Float64Array);
  assert.equal(nutsDraws.length, 2 * 25 * 2);
} finally {
  nutsTyped.free();
}

console.log(
  `OK: numenomics-wasm headless smoke test passed (${nParams} params, ` +
    `${arrowBytes.length}B Arrow IPC, ${zipBytes.length}B ZIP bundle, ` +
    `${wasmBytes.length}B .wasm binary).`,
);
