module
prelude
public import Expected
import Steps
import Init.Omega
import Init.ByCases
import Init.Data.Nat.Bitwise.Lemmas
import Init.Data.BitVec.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory
import Anneal.MirWp.V2StepShield

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec Steps
set_option maxHeartbeats 2000000
set_option maxRecDepth 4096

private noncomputable abbrev prog (i : Nat) := entryProgForBody Captured.program i
private abbrev run (i : Nat) (body : Body) (f : List Val → Val) :=
  ∀ q, ValidEntryArgsV2 body q → WellFormedV2 (prog i) q ∧
    BehaviorV2 (prog i) q (.returned ⟨f q.args, q.callerMem⟩)

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem toNat128 {n : Nat} (h : n < 2 ^ 128) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt h

private theorem toNatMod {n : Nat} (h : n < modulus) :
    (BitVec.ofNat 128 n).toNat = n :=
  toNat128 (Nat.lt_trans h (by decide : modulus < 2 ^ 128))

private theorem validWord {w : IntWidth} {n : Nat} (h : n < intWidthModulus w) :
    checkValV2 (word w n) (.int w false) = true := by
  have h128 : n < 2 ^ 128 := by
    cases w <;> exact Nat.lt_of_lt_of_le h (by decide)
  exact checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [toNat128 h128]; exact h)⟩

private theorem asWordW {w : IntWidth} {v : Val}
    (h : checkValV2 v (.int w false) = true) :
    ∃ n, v = word w n ∧ n < intWidthModulus w ∧ (BitVec.ofNat 128 n).toNat = n := by
  obtain ⟨b, rfl, ht⟩ := checkValV2_int_iff.mp h
  have hlt : b.toNat < intWidthModulus w := by
    rw [← ht, toNat_truncateBits]
    exact Nat.mod_lt _ (by cases w <;> decide)
  refine ⟨b.toNat, ?_, hlt, Nat.mod_eq_of_lt b.isLt⟩
  simp only [word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
  exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm

private theorem decodeW {n : Nat} {w : IntWidth} (h : n < intWidthModulus w) :
    decodeScalar ⟨w, false, BitVec.ofNat 128 n⟩ = (n : Int) := by
  have h128 : n < 2 ^ 128 := by cases w <;> exact Nat.lt_of_lt_of_le h (by decide)
  rw [decodeScalar_unsigned, toNat128 h128, nmod h]
  rfl

private theorem capMinCall (m : MemoryState) {n : Nat} (hn : n < intWidthModulus .i8) :
    execCoreCallWithMemOutcome m (.cmpMin .i8 false)
      [(.int .i8 false, word .i8 n), (.int .i8 false, word .i8 10)] (.int .i8 false) =
      .ok (word .i8 (capHalvings n)) m := by
  change CoreCallOutcome.ofExcept
    (if decide (decodeScalar ⟨.i8, false, BitVec.ofNat 128 n⟩ ≤ (10 : Int))
     then .ok (word .i8 n, m) else .ok (word .i8 10, m)) = _
  rw [decodeW (w := .i8) hn]
  unfold capHalvings
  by_cases h : n ≤ 10
  · rw [decide_eq_true (by omega : (n : Int) ≤ (10 : Int)), show min n 10 = n by omega]
    rfl
  · rw [decide_eq_false (by omega : ¬ (n : Int) ≤ (10 : Int)), show min n 10 = 10 by omega]
    rfl

private theorem capRun : run 0 Captured.body_0 capResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .i8 false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 0) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v], hc =>
    simp only [checkArgsMatchV2, Bool.and_true] at hc
    obtain ⟨n, rfl, hn, htn⟩ := asWordW hc
    have hcap : capHalvings n < intWidthModulus .i8 := by
      unfold capHalvings; change min n 10 < 256; omega
    simp only [capResult, word, htn]
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc rfl rfl)) ?_
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
      rfl rfl rfl rfl rfl rfl rfl rfl (capMinCall _ hn)
      (writeCall (write (validWord (w := .i8) hcap) rfl rfl))) ?_
    refine runsV2_step rfl ?_
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem shlOne32 {k : Nat} (hk : k < intWidthModulus .i8) :
    evalBinOp .shl (word .i32 1) (word .i8 k) = .ok (word .i32 (dyadicSteps k)) := by
  have hk128 : (BitVec.ofNat 128 k).toNat < intWidthModulus .i8 := by
    rw [toNat128 (Nat.lt_trans hk (by decide))]; exact hk
  unfold word
  rw [evalBinOp_shl_unsigned_eq .i32 .i8 (by decide) hk128]
  rw [toNat128 (by decide : 1 < 2 ^ 128), toNat128 (Nat.lt_trans hk (by decide))]
  have hshl : Nat.shiftLeft 1 (Nat.mod k 32) = dyadicSteps k := by
    have hs := Nat.shiftLeft_eq 1 (k % 32)
    rw [Nat.one_mul] at hs
    exact hs
  have hpow : dyadicSteps k < 2 ^ 32 := by
    unfold dyadicSteps
    exact Nat.pow_lt_pow_right (by decide) (Nat.mod_lt k (by decide))
  change Except.ok (Val.scalar ⟨.i32, false,
    BitVec.ofNat 128 (Nat.mod (Nat.shiftLeft 1 (Nat.mod k 32)) (2 ^ 32))⟩) = _
  rw [hshl, nmod hpow]

private theorem dyadicRun : run 1 Captured.body_1 dyadicResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .i8 false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 1) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v], hc =>
    simp only [checkArgsMatchV2, Bool.and_true] at hc
    obtain ⟨k, rfl, hk, htk⟩ := asWordW hc
    have hpow : dyadicSteps k < intWidthModulus .i32 := by
      unfold dyadicSteps
      exact Nat.pow_lt_pow_right (by decide) (Nat.mod_lt k (by decide))
    simp only [dyadicResult, word, htk]
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl rfl (write hc rfl rfl)) ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl (bin rfl rfl (shlOne32 hk))
      (write (validWord (w := .i32) hpow) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem insideRun : run 2 Captured.body_2 foldInsideResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.bool, .bool, .bool] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 2) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v1, v2, v3], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨inside, rfl⟩ := checkValV2_bool_iff.mp hc.1
    obtain ⟨lo, rfl⟩ := checkValV2_bool_iff.mp hc.2.1
    obtain ⟨hi, rfl⟩ := checkValV2_bool_iff.mp hc.2.2
    cases inside <;> cases lo <;> cases hi <;>
      repeat' refine runsV2_step rfl ?_
    all_goals exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | [_, _], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem addOneIsize {p : Nat} (hp : p < intWidthModulus .isize) :
    evalBinOp .add (word .isize p) (word .isize 1) =
      .ok (word .isize ((p + 1) % modulus)) := by
  have hp128 : (BitVec.ofNat 128 p).toNat < intWidthModulus .isize := by
    rw [toNatMod hp]; exact hp
  unfold word
  rw [evalBinOp_add_unsigned_eq .isize hp128 (by decide), toNatMod hp]
  rfl

private theorem peaksRun : run 3 Captured.body_3 foldPeaksResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .isize false, .bool, .bool, .bool] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 3) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [vp, v1, v2, v3], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨p, rfl, hp, htp⟩ := asWordW hc.1
    obtain ⟨inside, rfl⟩ := checkValV2_bool_iff.mp hc.2.1
    obtain ⟨lo, rfl⟩ := checkValV2_bool_iff.mp hc.2.2.1
    obtain ⟨hi, rfl⟩ := checkValV2_bool_iff.mp hc.2.2.2
    have hp1 : (p + 1) % modulus < intWidthModulus .isize := Nat.mod_lt _ (by decide)
    simp only [foldPeaksResult, word, htp, foldPeaks]
    cases inside <;> cases lo <;> cases hi
    · repeat' refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_3)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      repeat' refine runsV2_step rfl ?_
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
    · repeat' refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_3)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      repeat' refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_3)
        rfl rfl rfl rfl (bin rfl rfl (addOneIsize hp))
        (write (validWord (w := .isize) hp1) rfl rfl)) ?_
      repeat' refine runsV2_step rfl ?_
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
    all_goals
      repeat' refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_3)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      repeat' refine runsV2_step rfl ?_
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | [_, _], hc => simp [checkArgsMatchV2] at hc
  | [_, _, _], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem cap_dyadic_props (m : Nat) :
    capHalvings m ≤ 10 ∧ dyadicSteps (capHalvings m) = 2 ^ (capHalvings m) ∧
      1 ≤ dyadicSteps (capHalvings m) ∧ dyadicSteps (capHalvings m) ≤ 1024 := by
  have hc : capHalvings m ≤ 10 := by unfold capHalvings; omega
  have hm32 : capHalvings m % 32 = capHalvings m := Nat.mod_eq_of_lt (by omega)
  have hd : dyadicSteps (capHalvings m) = 2 ^ (capHalvings m) := by
    unfold dyadicSteps
    rw [hm32]
  refine ⟨hc, hd, ?_, ?_⟩
  · rw [hd]
    exact Nat.one_le_two_pow
  · rw [hd]
    exact Nat.pow_le_pow_right (by decide) hc

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (capRun q h).1⟩
    | 1 =>
      have he : Captured.body_1 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (dyadicRun q h).1⟩
    | 2 =>
      have he : Captured.body_2 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (insideRun q h).1⟩
    | 3 =>
      have he : Captured.body_3 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (peaksRun q h).1⟩
    | _ + 4 => cases found
  · refine ⟨⟨Captured.body_0, rfl, fun q h => (capRun q h).2⟩,
      ⟨Captured.body_1, rfl, fun q h => (dyadicRun q h).2⟩,
      ⟨Captured.body_2, rfl, fun q h => (insideRun q h).2⟩,
      ⟨Captured.body_3, rfl, fun q h => (peaksRun q h).2⟩,
      cap_dyadic_props, ?_, ?_, ?_⟩
    · intro hi
      cases hi <;> rfl
    · intro pk hi
      cases hi <;> rfl
    · intro pk hlt
      exact ⟨Nat.mod_eq_of_lt hlt, rfl⟩

end Proof
