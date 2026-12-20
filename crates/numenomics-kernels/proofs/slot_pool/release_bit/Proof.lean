module
prelude
public import Expected
import Init.Omega
import Init.ByCases
import Init.Data.Nat.Lemmas
import Init.Data.BitVec.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.Reflection
import Anneal.InitLemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec

private noncomputable abbrev prog := entryProgForBody Captured.program 0

private theorem nmod {a b : Nat} (h : a < b) : a % b = a := Nat.mod_eq_of_lt h

private theorem toNat_usz {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h (by decide))

private theorem lt_mod_isize {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .isize := by
  rw [toNat_usz h]; exact h

private theorem checkVal_usz {n : Nat} (h : n < usizeMod) :
    checkVal (usz n) (.int .isize false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (lt_mod_isize h)⟩

private theorem asUsz {v : Val} (h : checkVal v (.int .isize false) = true) :
    ∃ n, v = usz n ∧ n < usizeMod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [usz, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits]
    exact Nat.mod_lt _ (by decide)

private theorem rem64_eval {s : Nat} (hs : s < usizeMod) :
    evalBinOp .rem (usz s) (usz 64) = .ok (usz (s % 64)) := by
  change evalArithOp .rem .isize false
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 s⟩)
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 64⟩) = _
  rw [decodeScalar_unsigned_of_lt (lt_mod_isize hs), toNat_usz hs,
      decodeScalar_unsigned_of_lt (lt_mod_isize (by decide : 64 < usizeMod)),
      toNat_usz (by decide : 64 < usizeMod)]
  have hlt : s % 64 < usizeMod := by unfold usizeMod at *; omega
  have hb : bvOfInt 128 (Int.ofNat (s % 64)) = BitVec.ofNat 128 (s % 64) := by
    change BitVec.ofNat 128 ((s % 64) % 2 ^ 128) = _
    rw [nmod (Nat.lt_trans hlt (by decide : usizeMod < 2 ^ 128))]
  dsimp only [evalArithOp]
  simp only [BinOp.isUnchecked, BinOp.isOverflowing, Bool.and_false, Bool.false_and,
    show (Int.ofNat 64 == (0 : Int)) = false from rfl,
    show intTmod (Int.ofNat s) (Int.ofNat 64) = Int.ofNat (s % 64) from rfl,
    truncateScalar_unsigned_eq, hb, truncateBits_of_toNat_lt (w := .isize) (lt_mod_isize hlt)]
  <;> rfl

/-- Deterministic straight-line execution witness for Profile v1. -/
private theorem step_det {st : State} {res : StepResult State TerminalOut}
    (h : evalStep prog 0 st = res) : Step prog st res :=
  ⟨0, rfl, h⟩

private theorem step_unique {st : State} {res res' : StepResult State TerminalOut}
    (h : evalStep prog 0 st = res) (hs : Step prog st res') : res' = res := by
  obtain ⟨c, hc, he⟩ := hs
  subst hc
  rw [← he, h]

private theorem trace_facts {st0 st1 st2 st3 st4 st5 st6 : State} {out : TerminalOut}
    (hinit : initState prog { args := args } = .ok st0)
    (h0 : evalStep prog 0 st0 = .step st1)
    (h1 : evalStep prog 0 st1 = .step st2)
    (h2 : evalStep prog 0 st2 = .step st3)
    (h3 : evalStep prog 0 st3 = .step st4)
    (h4 : evalStep prog 0 st4 = .step st5)
    (h5 : evalStep prog 0 st5 = .step st6)
    (h6 : evalStep prog 0 st6 = .done out) :
    WellFormed prog { args := args } ∧
    SatisfiesPost prog { args := args } (fun o => o = out) ∧
    ¬ Diverges prog { args := args } ∧
    Behavior prog { args := args } out := by
  have r0 : Reaches prog st0 st0 := .refl _
  have r1 : Reaches prog st0 st1 := .tail r0 (step_det h0)
  have r2 : Reaches prog st0 st2 := .tail r1 (step_det h1)
  have r3 : Reaches prog st0 st3 := .tail r2 (step_det h2)
  have r4 : Reaches prog st0 st4 := .tail r3 (step_det h3)
  have r5 : Reaches prog st0 st5 := .tail r4 (step_det h4)
  have r6 : Reaches prog st0 st6 := .tail r5 (step_det h5)
  have classify : ∀ s, Reaches prog st0 s →
      s = st0 ∨ s = st1 ∨ s = st2 ∨ s = st3 ∨ s = st4 ∨ s = st5 ∨ s = st6 := by
    intro s hr
    induction hr with
    | refl => exact Or.inl rfl
    | @tail s₂ s₃ _ hs ih =>
      rcases ih with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · cases step_unique h0 hs; exact Or.inr (Or.inl rfl)
      · cases step_unique h1 hs; exact Or.inr (Or.inr (Or.inl rfl))
      · cases step_unique h2 hs; exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
      · cases step_unique h3 hs; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
      · cases step_unique h4 hs; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
      · cases step_unique h5 hs; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))
      · cases step_unique h6 hs
  have hdone : ReachesResult prog { args := args } (.done out) := by
    unfold ReachesResult; rw [hinit]; exact ⟨st6, r6, step_det h6⟩
  have honly : ∀ res, ReachesResult prog { args := args } res →
      (∀ s, res ≠ .step s) → res = .done out := by
    intro res hrr hns
    unfold ReachesResult at hrr; rw [hinit] at hrr
    obtain ⟨s, hr, hs⟩ := hrr
    rcases classify s hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact absurd (step_unique h0 hs) (hns _)
    · exact absurd (step_unique h1 hs) (hns _)
    · exact absurd (step_unique h2 hs) (hns _)
    · exact absurd (step_unique h3 hs) (hns _)
    · exact absurd (step_unique h4 hs) (hns _)
    · exact absurd (step_unique h5 hs) (hns _)
    · exact step_unique h6 hs
  have hwf : WellFormed prog { args := args } :=
    ⟨⟨st0, hinit, fun _ _ => ⟨0, rfl⟩⟩, fun k hk => by
      cases honly (.fault k) hk (by intro _ h; cases h)⟩
  refine ⟨hwf, ⟨hwf, ?_⟩, ?_, hdone⟩
  · intro o ho
    have := honly (.done o) ho (by intro _ h; cases h)
    exact StepResult.done.inj this
  · rintro ⟨s0, hs0, tr, htr0, htr⟩
    rw [hinit] at hs0
    cases hs0
    have hst : ∀ n, n ≤ 6 →
        (n = 0 ∧ tr n = st0) ∨ (n = 1 ∧ tr n = st1) ∨ (n = 2 ∧ tr n = st2) ∨
        (n = 3 ∧ tr n = st3) ∨ (n = 4 ∧ tr n = st4) ∨ (n = 5 ∧ tr n = st5) ∨
        (n = 6 ∧ tr n = st6) := by
      intro n hn
      induction n with
      | zero => exact Or.inl ⟨rfl, htr0⟩
      | succ k ih =>
        have hk := ih (by omega)
        have hsk := htr k
        rcases hk with ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨he6, _⟩
        · rw [he] at hsk; exact Or.inr (Or.inl ⟨by omega, StepResult.step.inj (step_unique h0 hsk)⟩)
        · rw [he] at hsk; exact Or.inr (Or.inr (Or.inl ⟨by omega, StepResult.step.inj (step_unique h1 hsk)⟩))
        · rw [he] at hsk; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, StepResult.step.inj (step_unique h2 hsk)⟩)))
        · rw [he] at hsk; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, StepResult.step.inj (step_unique h3 hsk)⟩))))
        · rw [he] at hsk; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by omega, StepResult.step.inj (step_unique h4 hsk)⟩)))))
        · rw [he] at hsk; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨by omega, StepResult.step.inj (step_unique h5 hsk)⟩)))))
        · omega
    have h6eq : tr 6 = st6 := by
      rcases hst 6 (by omega) with ⟨h,_⟩|⟨h,_⟩|⟨h,_⟩|⟨h,_⟩|⟨h,_⟩|⟨h,_⟩|⟨_,he⟩ <;> first | exact he | omega
    have hs6 := htr 6; rw [h6eq] at hs6
    cases step_unique h6 hs6

private theorem run_s {s : Nat} (hs : s < usizeMod) :
    WellFormed prog { args := [usz s] } ∧
    returnsExactly Captured.program [usz s] (usz (s % 64)) := by
  have hcv := checkVal_usz hs
  have hltq : s % 64 < usizeMod := by unfold usizeMod at *; omega
  have hcq := checkVal_usz hltq
  have hrem := rem64_eval hs
  have hinit : initState prog { args := [usz s] } =
      .ok { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 0,
                         locals := [.immediate none, .immediate (some (usz s)),
                                    .dead, .immediate none] }],
            mem := entryMemory, callerMem := ⟨[]⟩ } := by
    have h := initState_eq_ok (p := prog) (body := Captured.body_0) (args := [usz s])
      rfl (by decide) (by show (checkVal (usz s) (.int .isize false) && true) = true; rw [hcv]; rfl)
    rw [h]
    apply congrArg Except.ok
    simp only [mkState, prog, entryProgForBody, Captured.program, Captured.body_0,
      initLocalsLoop, liveUninitSlot]
    simp [Nat.beq, Nat.ble, Trusted.MirSemantics.getElem?, hasStorageAnnotation, stmtHasStorageMarker]
  have hstep1 : evalStep prog 0
      { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 1,
                     locals := [.immediate none, .immediate (some (usz s)),
                                .immediate none, .immediate none] }],
        mem := entryMemory, callerMem := ⟨[]⟩ } =
      .step { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 2,
                           locals := [.immediate none, .immediate (some (usz s)),
                                      .immediate (some (usz s)), .immediate none] }],
              mem := entryMemory, callerMem := ⟨[]⟩ } := by
    unfold evalStep evalStatement evalRvalue evalOperandToSlot evalPrimitiveOperand writePlace
    simp [prog, entryProgForBody, Captured.program, Captured.body_0,
      activeFrameBody, Trusted.MirSemantics.getElem?, attachCallers,
      MirTy.beq, IntWidth.beq, setElem?, hcv]
  have hstep2 : evalStep prog 0
      { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 2,
                     locals := [.immediate none, .immediate (some (usz s)),
                                .immediate (some (usz s)), .immediate none] }],
        mem := entryMemory, callerMem := ⟨[]⟩ } =
      .step { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3,
                           locals := [.immediate none, .immediate (some (usz s)),
                                      .immediate (some (usz s)), .immediate (some (.bool false))] }],
              mem := entryMemory, callerMem := ⟨[]⟩ } := by
    unfold evalStep evalStatement evalRvalue evalPrimitiveOperand evalOperandToSlot writePlace
    simp [prog, entryProgForBody, Captured.program, Captured.body_0,
      activeFrameBody, Trusted.MirSemantics.getElem?, attachCallers]
    rfl
  have hstep3 : evalStep prog 0
      { frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3,
                     locals := [.immediate none, .immediate (some (usz s)),
                                .immediate (some (usz s)), .immediate (some (.bool false))] }],
        mem := entryMemory, callerMem := ⟨[]⟩ } =
      .step { frames := [{ defId := 0, blockIdx := 1, stmtIdx := 0,
                           locals := [.immediate none, .immediate (some (usz s)),
                                      .immediate (some (usz s)), .immediate none] }],
              mem := entryMemory, callerMem := ⟨[]⟩ } := by
    unfold evalStep evalTerminator evalPrimitiveOperand evalOperandToSlot jumpToBlock
    simp [prog, entryProgForBody, Captured.program, Captured.body_0,
      activeFrameBody, Trusted.MirSemantics.getElem?, attachCallers,
      isPrimitiveReadableTy, setElem?, liveUninitSlot]
  have hstep4 : evalStep prog 0
      { frames := [{ defId := 0, blockIdx := 1, stmtIdx := 0,
                     locals := [.immediate none, .immediate (some (usz s)),
                                .immediate (some (usz s)), .immediate none] }],
        mem := entryMemory, callerMem := ⟨[]⟩ } =
      .step { frames := [{ defId := 0, blockIdx := 1, stmtIdx := 1,
                           locals := [.immediate (some (usz (s % 64))), .immediate (some (usz s)),
                                      .immediate none, .immediate none] }],
              mem := entryMemory, callerMem := ⟨[]⟩ } := by
    unfold evalStep evalStatement evalRvalue evalPrimitiveOperand
      evalOperandToSlot writePlace
    simp [prog, entryProgForBody, Captured.program, Captured.body_0,
      activeFrameBody, Trusted.MirSemantics.getElem?, attachCallers,
      isPrimitiveReadableTy, evalConstLit, liveUninitSlot,
      show truncateBits .isize (64#128) = 64#128 by decide, setElem?]
    have hrem' : evalBinOp .rem (usz s) (.scalar ⟨.isize, false, 64#128⟩) = .ok (usz (s % 64)) := hrem
    rw [hrem']
    dsimp only
    rw [hcq]
    rfl
  have hf := trace_facts hinit rfl hstep1 hstep2 hstep3 hstep4 rfl rfl
  exact ⟨hf.1, hf.2.1, hf.2.2.1, hf.2.2.2⟩

private theorem exact_thm : releaseBitExact Captured.program :=
  fun s hs => (run_s hs).2

private theorem laws_thm : releaseBitLaws :=
  ⟨fun _ => by omega, fun _ => by omega, fun w b hb => by omega⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ⟨exact_thm, laws_thm⟩⟩
  intro id body found
  cases id with
  | zero =>
      have same : Captured.body_0 = body := Option.some.inj found
      subst same
      refine ⟨found, by decide, ?_⟩
      intro args hvalid _
      match args, hvalid with
      | [v], hvalid =>
        simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take, checkArgsMatch, Bool.and_true] at hvalid
        obtain ⟨s, rfl, hs⟩ := asUsz hvalid
        exact (run_s hs).1
      | [], hvalid => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at hvalid
      | _ :: _ :: _, hvalid => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at hvalid
  | succ id => cases found

end Proof
