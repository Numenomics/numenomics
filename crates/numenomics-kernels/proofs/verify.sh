#!/usr/bin/env bash
set -euo pipefail
proofs_dir="$(cd "$(dirname "$0")" && pwd)"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
receipts=()

for unit in "$proofs_dir"/{stage,cascade,walnuts,philox,pfn,v06_schedule,v06_checkers,v06_density_gate,basin_evidence,coordinate_symmetry,child_funnels,heavy_tail} \
            "$proofs_dir"/soa_index/{padded_stride,total_len,flat_index} \
            "$proofs_dir"/slot_pool/{n_words,acquire_slot_index,claim_mask,release_word,release_bit,release_mask}; do
  echo "Verifying $unit"
  receipts+=("$temp/receipt-${#receipts[@]}.json")
  cargo anneal verify --request "$unit/request.json" --receipt-out "${receipts[-1]}" "$@"
done

# Every function of the crate must be proven: a receipt lists all functions the compiler found in
# its module, and which of them were verified.
python3 - "$proofs_dir/../src" "${receipts[@]}" <<'PY'
import json, pathlib, re, sys

source, *receipts = sys.argv[1:]
found, proven = {}, set()
for path in receipts:
    with open(path) as f:
        receipt = json.load(f)
    if receipt["status"] != "selected_unit_verified":
        sys.exit(f"Unexpected status {receipt['status']}")
    module = receipt["configuration"]["crate_root"]
    # Constants are evaluated at compile time and appear as values in the verified functions.
    items = [i for i in receipt["census"] if i["has_body"] and "Const" not in i["kind"]]
    found.setdefault(module, set()).update((module, item["path"]) for item in items)
    proven |= {(module, item["path"]) for item in receipt["selected"]}
# The root is not compiled for a proof, so it may hold nothing but lint settings and modules.
source = pathlib.Path(source)
root = re.sub(r"^\s*//.*$", "", (source / "lib.rs").read_text(), flags=re.M)
root = re.sub(r"#!\[(no_std|allow\([\w:,\s]*\))\]", "", root)
if not re.fullmatch(r"(\s*pub mod \w+;)+\s*", root):
    sys.exit("lib.rs holds more than module declarations; only modules are verified")
modules = {f"{name}.rs" for name in re.findall(r"pub mod (\w+);", root)}
if missing := modules - found.keys():
    sys.exit(f"Modules without a proof: {sorted(missing)}")
if extra := {str(p.relative_to(source)) for p in source.rglob("*.rs")} - modules - {"lib.rs"}:
    sys.exit(f"Files that are not modules of lib.rs: {sorted(extra)}")
# The compiler does not report what it was configured to leave out.
if conditional := [m for m in sorted(modules) if re.search(r"\bcfg", (source / m).read_text())]:
    sys.exit(f"Modules with conditional code: {conditional}")
functions = set().union(*found.values())
if missing := functions - proven:
    sys.exit(f"Functions without a proof: {sorted(missing)}")
print(f"All {len(functions)} functions of the crate are proven")
PY

# Every seeded mutant must fail logical proof verification (exit code 1 in phase "audit").
for mutant in m1_flat_index_rust m2_flat_index_spec m3_claim_mask_rust m4_release_mask_nopre \
              m5_pfn_owns_ticket_rust m6_pfn_tv_accept_rust \
              m7_padded_stride_rust m8_total_len_rust m9_n_words_rust \
              m10_acquire_slot_index_rust m11_release_word_rust m12_release_bit_rust \
              m13_v06_halving_cap_rust m14_v06_warmup_stage_rust \
              m15_ir_pass_admit_rust m16_contract_rqmc_rust m17_schur_dims_rust \
              m18_v06_divergences_escalate_rust m19_v06_early_warmup_exit_rust \
              m20_audit_releases_rust m21_audit_index_rust \
              m22_basin_evidence_margin_rust m23_symmetry_choice_rust \
              m24_radial_doubling_lower_rust m25_imh_admit_strict_rust \
              m26_child_funnels_admit_rust; do
  echo "Checking rejection of $mutant"
  receipt="$temp/$mutant.json"
  rc=0
  cargo anneal verify --request "$proofs_dir/mutants/$mutant/proof/request.json" \
      --receipt-out "$receipt" "$@" || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "$mutant unexpectedly verified" >&2
    exit 1
  fi
  if [ "$rc" -ne 1 ]; then
    echo "$mutant failed with unexpected exit code $rc (expected 1)" >&2
    exit 1
  fi
  python3 - "$receipt" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    result = json.load(f)
if (result.get("status"), result.get("phase")) != ("proof_failed", "audit"):
    sys.exit(f"Expected a failed proof, got {result.get('status')} in {result.get('phase')}")
blob = json.dumps(result)
for resource_err in ("heartbeat_limit_exceeded", "recursion_depth_exceeded"):
    if resource_err in blob:
        sys.exit(f"Mutant rejection hit resource exhaustion ({resource_err}) rather than logical proof failure")
PY
done
