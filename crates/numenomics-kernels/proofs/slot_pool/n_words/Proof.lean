module
prelude
public import Expected
import Steps
import Init.Omega
import Init.ByCases
import Init.Data.BitVec.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory
import Anneal.MirWp.V2StepShield

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec Steps

private noncomputable abbrev prog := entryProgForBody Captured.program 0

private theorem toNat {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : usizeMod < 2 ^ 128))

private theorem ltWord {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat < usizeMod := by rw [toNat h]; exact h

private theorem validWord {n : Nat} (h : n < usizeMod) :
    checkValV2 (usz n) (.int .isize false) = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [toNat h]; exact h)⟩

private theorem asWord {v : Val} (h : checkValV2 v (.int .isize false) = true) :
    ∃ n, v = usz n ∧ n < usizeMod := by
  obtain ⟨b, rfl, ht⟩ := checkValV2_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [usz, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits]
    exact Nat.mod_lt _ (by decide)

private theorem divCeil64Call (m : MemoryState) {c : Nat} (hc : c < usizeMod) :
    execCoreCallWithMemOutcome m (.numDivCeil .isize false)
      [(.int .isize false, usz c), (.int .isize false, usz 64)]
      (.int .isize false) = .ok (usz (nWordsModel c)) m := by
  have he := execCoreContractOpOutcome_numDivCeil_ok m .isize
    (b₁ := BitVec.ofNat 128 c) (b₂ := BitVec.ofNat 128 64)
    (ltWord hc) (by decide) (by decide)
  rw [toNat hc, toNat (by decide : 64 < usizeMod)] at he
  exact he

private theorem nWordsRun :
    ∀ q, ValidEntryArgsV2 Captured.body_0 q → WellFormedV2 prog q ∧
      BehaviorV2 prog q (.returned ⟨expectedResult q.args, q.callerMem⟩) := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .isize false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v], hc =>
    simp only [checkArgsMatchV2, Bool.and_true] at hc
    obtain ⟨c, rfl, hlt⟩ := asWord hc
    simp only [expectedResult, usz, toNat hlt]
    have hout : nWordsModel c < usizeMod := by unfold nWordsModel usizeMod at *; omega
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc rfl rfl)) ?_
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
      (op := .numDivCeil .isize false)
      (args := [.move ⟨2, []⟩, .constant ⟨.int .isize false, .scalar (BitVec.ofNat 128 64)⟩])
      rfl rfl rfl rfl rfl rfl rfl rfl (divCeil64Call _ hlt)
      (writeCall (write (i := 0) (validWord hout) rfl rfl))) ?_
    refine runsV2_step rfl ?_
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem laws_thm : nWordsLaws := by
  intro cap
  unfold nWordsModel
  omega

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (nWordsRun q h).1⟩
    | _ + 1 => cases found
  · exact ⟨⟨Captured.body_0, rfl, fun q h => (nWordsRun q h).2⟩, laws_thm⟩

end Proof
