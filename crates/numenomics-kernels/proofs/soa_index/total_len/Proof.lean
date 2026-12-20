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

private theorem nmod {a b : Nat} (h : a < b) : a % b = a := Nat.mod_eq_of_lt h

private theorem toNat {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : usizeMod < 2 ^ 128))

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

private theorem decode {n : Nat} (h : n < usizeMod) :
    decodeScalar ⟨.isize, false, BitVec.ofNat 128 n⟩ = (n : Int) := by
  rw [decodeScalar_unsigned, toNat h]
  have hm : Nat.mod n usizeMod = n := Nat.mod_eq_of_lt h
  exact congrArg Int.ofNat hm

private theorem truncUnsignedOvf (v : Nat) :
    (intHostOverflow false (v : Int) ||
      (truncateBits .isize (bvOfInt 128 (v : Int)) != bvOfInt 128 (v : Int))) =
      decide (usizeMod ≤ v) := by
  by_cases hfit : v < usizeMod
  · have h128 : v < 2 ^ 128 := Nat.lt_trans hfit (by decide : usizeMod < 2 ^ 128)
    have hhost : intHostOverflow false (v : Int) = false := by
      simp only [intHostOverflow, Bool.false_eq_true, ite_false, Bool.or_eq_false_iff,
        decide_eq_false_iff_not]
      omega
    have hbv : bvOfInt 128 (v : Int) = BitVec.ofNat 128 v := by
      change BitVec.ofNat 128 (v % 2 ^ 128) = _
      rw [nmod h128]
    rw [hhost, Bool.false_or, hbv,
      truncateBits_of_toNat_lt (w := .isize) (by rw [toNat hfit]; exact hfit)]
    have hne : (BitVec.ofNat 128 v != BitVec.ofNat 128 v) = false := bne_self_eq_false _
    rw [hne, decide_eq_false (by omega : ¬ (usizeMod ≤ v))]
  · have hge : usizeMod ≤ v := by omega
    rw [decide_eq_true hge]
    by_cases h128 : v < 2 ^ 128
    · have hbv : bvOfInt 128 (v : Int) = BitVec.ofNat 128 v := by
        change BitVec.ofNat 128 (v % 2 ^ 128) = _
        rw [nmod h128]
      have hne : (truncateBits .isize (BitVec.ofNat 128 v) != BitVec.ofNat 128 v) = true := by
        rw [bne_iff_ne]
        intro heq
        have hlt := congrArg BitVec.toNat heq
        have hl : (truncateBits .isize (BitVec.ofNat 128 v)).toNat < usizeMod := by
          rw [toNat_truncateBits]; exact Nat.mod_lt _ (by decide)
        change _ = v % 2 ^ 128 at hlt
        rw [Nat.mod_eq_of_lt h128] at hlt
        omega
      rw [hbv, hne, Bool.or_true]
    · have hhost : intHostOverflow false (v : Int) = true := by
        simp only [intHostOverflow, Bool.false_eq_true, ite_false, Bool.or_eq_true,
          decide_eq_true_iff]
        right; omega
      rw [hhost, Bool.true_or]

private theorem checkedMulCall (m : MemoryState) {d s : Nat}
    (hd : d < usizeMod) (hs : s < usizeMod) :
    execCoreCallWithMemOutcome m (.numCheckedMul .isize false)
      [(.int .isize false, usz d), (.int .isize false, usz s)]
      (.option (.int .isize false)) = .ok (totalLenVal d s) m := by
  change CoreCallOutcome.ofExcept
    (match truncateScalarWithHostOverflow .isize false
        (decodeScalar ⟨.isize, false, BitVec.ofNat 128 d⟩ *
         decodeScalar ⟨.isize, false, BitVec.ofNat 128 s⟩) with
      | .error k => .error k
      | .ok (resSv, ovf) =>
        if ovf then .ok (.optionVal none, m)
        else .ok (.optionVal (some (.scalar resSv)), m)) = _
  rw [decode hd, decode hs]
  have hmul : (d : Int) * (s : Int) = ((d * s : Nat) : Int) := rfl
  unfold truncateScalarWithHostOverflow
  rw [hmul, truncateScalar_unsigned_eq]
  change CoreCallOutcome.ofExcept
    (if (intHostOverflow false ((d * s : Nat) : Int) ||
        (truncateBits .isize (bvOfInt 128 ((d * s : Nat) : Int)) != bvOfInt 128 ((d * s : Nat) : Int)))
     then .ok (.optionVal none, m)
     else .ok (.optionVal (some (.scalar ⟨.isize, false,
       truncateBits .isize (bvOfInt 128 ((d * s : Nat) : Int))⟩)), m)) = _
  rw [truncUnsignedOvf]
  unfold totalLenVal totalLenModel
  by_cases hfit : d * s < usizeMod
  · have h128 : d * s < 2 ^ 128 := Nat.lt_trans hfit (by decide : usizeMod < 2 ^ 128)
    have hbv : bvOfInt 128 ((d * s : Nat) : Int) = BitVec.ofNat 128 (d * s) := by
      change BitVec.ofNat 128 ((d * s) % 2 ^ 128) = _
      rw [nmod h128]
    rw [decide_eq_false (by omega : ¬ (usizeMod ≤ d * s)), ite_eq_left hfit, hbv,
      truncateBits_of_toNat_lt (w := .isize) (by rw [toNat hfit]; exact hfit)]
    rfl
  · rw [decide_eq_true (by omega : usizeMod ≤ d * s), ite_eq_right hfit]
    rfl

private theorem validOpt {d s : Nat} :
    checkValV2 (totalLenVal d s) (.option (.int .isize false)) = true := by
  unfold totalLenVal totalLenModel
  by_cases hfit : d * s < usizeMod
  · simp only [ite_eq_left hfit]
    exact checkValV2_option_iff.mpr (Or.inr ⟨usz (d * s), rfl, validWord hfit⟩)
  · simp only [ite_eq_right hfit]; rfl

private theorem optReturn_stay (cm : CallerMemory) (d s : Nat) :
    refsStayInCallerMem cm (.option (.int .isize false)) (totalLenVal d s) = true := by
  unfold totalLenVal totalLenModel
  by_cases hfit : d * s < usizeMod
  · simp only [ite_eq_left hfit]; rfl
  · simp only [ite_eq_right hfit]; rfl

private theorem optReturn_valid (cm : CallerMemory) (d s : Nat) :
    refsValidInMem (entryMemoryWithCaller cm) (.option (.int .isize false)) (totalLenVal d s) = true := by
  unfold totalLenVal totalLenModel
  by_cases hfit : d * s < usizeMod
  · simp only [ite_eq_left hfit]; rfl
  · simp only [ite_eq_right hfit]; rfl

private theorem optReturn_disj (cm : CallerMemory) (d s : Nat) :
    spansPairwiseDisjoint (valueAccessSpans (entryMemoryWithCaller cm) (.option (.int .isize false)) (totalLenVal d s)) = true := by
  unfold totalLenVal totalLenModel
  by_cases hfit : d * s < usizeMod
  · simp only [ite_eq_left hfit]; rfl
  · simp only [ite_eq_right hfit]; rfl

private theorem totalLenRun :
    ∀ q, ValidEntryArgsV2 Captured.body_0 q → WellFormedV2 prog q ∧
      BehaviorV2 prog q (.returned ⟨expectedResult q.args, q.callerMem⟩) := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .isize false, .int .isize false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v, w], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨d, rfl, hd⟩ := asWord hc.1
    obtain ⟨s, rfl, hs⟩ := asWord hc.2
    simp only [expectedResult, usz, toNat hd, toNat hs]
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.2 rfl rfl)) ?_
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
      (op := .numCheckedMul .isize false)
      rfl rfl rfl rfl rfl rfl rfl rfl (checkedMulCall _ hd hs)
      (writeCall (write (i := 0) (validOpt (d := d) (s := s)) rfl rfl))) ?_
    refine runsV2_step rfl (runsV2_step rfl ?_)
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl
      (optReturn_stay cm d s) (optReturn_valid cm d s) (optReturn_disj cm d s)) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem laws_thm : totalLenLaws := by
  intro d s
  unfold totalLenModel
  constructor
  · intro n
    constructor
    · intro h
      by_cases hfit : d * s < usizeMod
      · simp only [ite_eq_left hfit, Option.some.injEq] at h
        subst h; exact ⟨rfl, hfit⟩
      · simp only [ite_eq_right hfit] at h; cases h
    · rintro ⟨rfl, hlt⟩
      simp only [ite_eq_left hlt]
  · constructor
    · intro h
      by_cases hfit : d * s < usizeMod
      · simp only [ite_eq_left hfit] at h; cases h
      · omega
    · intro hge
      have hnot : ¬ (d * s < usizeMod) := by omega
      simp only [ite_eq_right hnot]

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (totalLenRun q h).1⟩
    | _ + 1 => cases found
  · exact ⟨⟨Captured.body_0, rfl, fun q h => (totalLenRun q h).2⟩, laws_thm⟩

end Proof
