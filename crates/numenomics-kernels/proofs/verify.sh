#!/usr/bin/env bash
set -euo pipefail

proofs_dir="$(cd "$(dirname "$0")" && pwd)"
mode="all"
jobs="${ANNEAL_JOBS:-1}"
shard_index=1
shard_total=1
is_sharded=0
receipts_dir=""
check_coverage_dir=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --units-only)
      if [ "$mode" = "mutants" ] || [ "$mode" = "coverage" ]; then
        echo "Cannot combine --units-only with --mutants-only or --check-coverage" >&2
        exit 2
      fi
      mode="units"
      shift
      ;;
    --mutants-only)
      if [ "$mode" = "units" ] || [ "$mode" = "coverage" ]; then
        echo "Cannot combine --mutants-only with --units-only or --check-coverage" >&2
        exit 2
      fi
      mode="mutants"
      shift
      ;;
    --check-coverage)
      if [ "$#" -lt 2 ]; then
        echo "--check-coverage requires a receipts directory argument" >&2
        exit 2
      fi
      mode="coverage"
      check_coverage_dir="$2"
      shift 2
      ;;
    --receipts-dir)
      if [ "$#" -lt 2 ]; then
        echo "--receipts-dir requires a directory argument" >&2
        exit 2
      fi
      receipts_dir="$2"
      shift 2
      ;;
    --shard)
      if [ "$#" -lt 2 ]; then
        echo "--shard requires an INDEX/TOTAL argument (e.g. 1/4)" >&2
        exit 2
      fi
      shard_spec="$2"
      if ! [[ "$shard_spec" =~ ^[1-9][0-9]*/[1-9][0-9]*$ ]]; then
        echo "Invalid --shard '$shard_spec': expected INDEX/TOTAL (e.g. 1/4)" >&2
        exit 2
      fi
      shard_index="${shard_spec%/*}"
      shard_total="${shard_spec#*/}"
      if [ "$shard_index" -gt "$shard_total" ]; then
        echo "Invalid --shard '$shard_spec': require 1 <= INDEX <= TOTAL" >&2
        exit 2
      fi
      is_sharded=1
      shift 2
      ;;
    --jobs)
      if [ "$#" -lt 2 ]; then
        echo "--jobs requires a positive integer argument" >&2
        exit 2
      fi
      jobs="$2"
      shift 2
      ;;
    --jobs=*)
      jobs="${1#--jobs=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid job count '$jobs': expected a positive integer" >&2
  exit 2
fi

temp=$(mktemp -d)
cleanup() {
  local -a pids=()
  mapfile -t pids < <(jobs -pr 2>/dev/null || true)
  if [ "${#pids[@]}" -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
  rm -rf "$temp"
}
trap cleanup EXIT

use_wait_p=0
if (( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )); then
  use_wait_p=1
fi

verify_mutant_receipt() {
  python3 - "$1" <<'PY'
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
}

check_crate_coverage() {
  python3 - "$proofs_dir/../src" "$@" <<'PY'
import json, pathlib, re, sys

source, *receipts = sys.argv[1:]
if not receipts:
    sys.exit("No receipt JSON files provided for coverage check")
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
}

if [ "$mode" = "coverage" ]; then
  shopt -s nullglob
  coverage_receipts=("$check_coverage_dir"/receipt-*.json)
  check_crate_coverage "${coverage_receipts[@]}"
  exit 0
fi

if [ "$mode" = "all" ] || [ "$mode" = "units" ]; then
  units=(
    "$proofs_dir"/{stage,cascade,walnuts,philox,pfn,v06_schedule,v06_checkers,v06_density_gate,v08_envelope,basin_evidence,coordinate_symmetry,child_funnels,heavy_tail,warmup_split}
    "$proofs_dir"/soa_index/{padded_stride,total_len,flat_index}
    "$proofs_dir"/slot_pool/{n_words,acquire_slot_index,claim_mask,release_word,release_bit,release_mask}
  )

  out_receipts_dir="$temp"
  if [ -n "$receipts_dir" ]; then
    mkdir -p "$receipts_dir"
    out_receipts_dir="$receipts_dir"
  fi

  receipts=()
  declare -A unit_label=()
  declare -A unit_log=()
  unit_order=()
  failed=0

  reap_unit() {
    local done_pid="" rc=0
    if [ "$use_wait_p" -eq 1 ]; then
      wait -n -p done_pid || rc=$?
    else
      done_pid="${unit_order[0]}"
      unit_order=("${unit_order[@]:1}")
      wait "$done_pid" || rc=$?
    fi
    local label="${unit_label[$done_pid]}"
    local log="${unit_log[$done_pid]}"
    unset "unit_label[$done_pid]" "unit_log[$done_pid]"
    echo "Verifying $label"
    cat "$log"
    if [ "$rc" -ne 0 ]; then
      echo "Verification failed for $label (exit code $rc)" >&2
      failed=1
    fi
  }

  for i in "${!units[@]}"; do
    if [ "$failed" -ne 0 ]; then
      break
    fi
    if [ "$is_sharded" -eq 1 ] && [ $(( i % shard_total )) -ne $(( shard_index - 1 )) ]; then
      continue
    fi
    unit="${units[$i]}"
    receipt="$out_receipts_dir/receipt-$i.json"
    log="$temp/unit-$i.log"
    receipts+=("$receipt")
    cargo anneal verify --request "$unit/request.json" --receipt-out "$receipt" "$@" >"$log" 2>&1 &
    pid=$!
    unit_label[$pid]="$unit"
    unit_log[$pid]="$log"
    unit_order+=("$pid")
    while [ "${#unit_label[@]}" -ge "$jobs" ]; do
      reap_unit
    done
  done

  while [ "${#unit_label[@]}" -gt 0 ]; do
    reap_unit
  done

  if [ "$failed" -ne 0 ]; then
    exit 1
  fi

  # Every function of the crate must be proven: when running unsharded, verify
  # full crate coverage immediately; when sharded, the caller aggregates all
  # shard receipts and runs `--check-coverage <dir>`.
  if [ "$is_sharded" -eq 0 ]; then
    check_crate_coverage "${receipts[@]}"
  else
    echo "Shard ${shard_index}/${shard_total}: verified ${#receipts[@]} proof unit(s)"
  fi
fi

if [ "$mode" = "all" ] || [ "$mode" = "mutants" ]; then
  # Every seeded mutant must fail logical proof verification (exit code 1 in phase "audit").
  mutants=(
    m1_flat_index_rust m2_flat_index_spec m3_claim_mask_rust m4_release_mask_nopre
    m5_pfn_owns_ticket_rust m6_pfn_tv_accept_rust
    m7_padded_stride_rust m8_total_len_rust m9_n_words_rust
    m10_acquire_slot_index_rust m11_release_word_rust m12_release_bit_rust
    m13_v06_halving_cap_rust m14_v06_warmup_stage_rust
    m15_ir_pass_admit_rust m16_contract_rqmc_rust m17_schur_dims_rust
    m18_v06_divergences_escalate_rust m19_v06_early_warmup_exit_rust
    m20_audit_releases_rust m21_audit_index_rust
    m22_basin_evidence_margin_rust m23_symmetry_choice_rust
    m24_radial_doubling_lower_rust m25_imh_admit_strict_rust
    m26_child_funnels_admit_rust m27_imh_before_symmetry_gate_rust
    m27_kernel_warmup_share_rust m28_v06_production_depth_rust
  )

  declare -A mutant_name=()
  declare -A mutant_log=()
  declare -A mutant_receipt=()
  mutant_order=()
  failed=0

  reap_mutant() {
    local done_pid="" rc=0
    if [ "$use_wait_p" -eq 1 ]; then
      wait -n -p done_pid || rc=$?
    else
      done_pid="${mutant_order[0]}"
      mutant_order=("${mutant_order[@]:1}")
      wait "$done_pid" || rc=$?
    fi
    local mutant="${mutant_name[$done_pid]}"
    local log="${mutant_log[$done_pid]}"
    local receipt="${mutant_receipt[$done_pid]}"
    unset "mutant_name[$done_pid]" "mutant_log[$done_pid]" "mutant_receipt[$done_pid]"
    echo "Checking rejection of $mutant"
    cat "$log"
    if [ "$rc" -eq 0 ]; then
      echo "$mutant unexpectedly verified" >&2
      failed=1
    elif [ "$rc" -ne 1 ]; then
      echo "$mutant failed with unexpected exit code $rc (expected 1)" >&2
      failed=1
    elif ! verify_mutant_receipt "$receipt"; then
      echo "$mutant receipt audit failed" >&2
      failed=1
    fi
  }

  for i in "${!mutants[@]}"; do
    if [ "$failed" -ne 0 ]; then
      break
    fi
    if [ "$is_sharded" -eq 1 ] && [ $(( i % shard_total )) -ne $(( shard_index - 1 )) ]; then
      continue
    fi
    mutant="${mutants[$i]}"
    receipt="$temp/$mutant.json"
    log="$temp/$mutant.log"
    cargo anneal verify --request "$proofs_dir/mutants/$mutant/proof/request.json" \
      --receipt-out "$receipt" "$@" >"$log" 2>&1 &
    pid=$!
    mutant_name[$pid]="$mutant"
    mutant_log[$pid]="$log"
    mutant_receipt[$pid]="$receipt"
    mutant_order+=("$pid")
    while [ "${#mutant_name[@]}" -ge "$jobs" ]; do
      reap_mutant
    done
  done

  while [ "${#mutant_name[@]}" -gt 0 ]; do
    reap_mutant
  done

  if [ "$failed" -ne 0 ]; then
    exit 1
  fi
fi
