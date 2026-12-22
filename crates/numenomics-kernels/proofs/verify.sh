#!/usr/bin/env bash
set -euo pipefail
proofs_dir="$(cd "$(dirname "$0")" && pwd)"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT

for unit in "$proofs_dir"/{stage,cascade,walnuts,philox,pfn,v06_schedule,v06_checkers} \
            "$proofs_dir"/soa_index/{padded_stride,total_len,flat_index} \
            "$proofs_dir"/slot_pool/{n_words,acquire_slot_index,claim_mask,release_word,release_bit,release_mask}; do
  echo "Verifying $unit"
  cargo anneal verify --request "$unit/request.json" "$@"
done

# Every seeded mutant must fail logical proof verification (exit code 1 in phase "audit").
for mutant in m1_flat_index_rust m2_flat_index_spec m3_claim_mask_rust m4_release_mask_nopre \
              m5_pfn_owns_ticket_rust m6_pfn_tv_accept_rust \
              m7_padded_stride_rust m8_total_len_rust m9_n_words_rust \
              m10_acquire_slot_index_rust m11_release_word_rust m12_release_bit_rust \
              m13_v06_halving_cap_rust m14_v06_warmup_stage_rust \
              m15_ir_pass_admit_rust m16_contract_rqmc_rust m17_schur_dims_rust \
              m18_v06_divergences_escalate_rust m19_v06_early_warmup_exit_rust; do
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
