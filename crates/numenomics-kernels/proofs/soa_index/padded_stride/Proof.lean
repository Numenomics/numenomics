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
set_option maxHeartbeats 200000

private noncomputable abbrev prog := entryProgForBody Captured.program 0

private theorem nmod {a b : Nat} (h : a < b) : a % b = a := Nat.mod_eq_of_lt h

private theorem toNat {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : usizeMod < 2 ^ 128))

private theorem ltWord {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat < usizeMod := by rw [toNat h]; exact h

private theorem validWord {n : Nat} (h : n < usizeMod) :
    checkValV2 (usz n) (.int .isize false) = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [toNat h]; exact h)⟩

private theorem validIsize {n : Nat} (h : n < usizeMod) :
    checkValV2 (.scalar ⟨.isize, true, BitVec.ofNat 128 n⟩) (.int .isize true) = true :=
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

private theorem checkedAddCall (m : MemoryState) {a b : Nat}
    (ha : a < usizeMod) (hb : b < usizeMod) :
    execCoreCallWithMemOutcome m (.numCheckedAdd .isize false)
      [(.int .isize false, usz a), (.int .isize false, usz b)]
      (.option (.int .isize false)) =
      .ok (if a + b < usizeMod then .optionVal (some (usz (a + b))) else .optionVal none) m := by
  change CoreCallOutcome.ofExcept
    (match truncateScalarWithHostOverflow .isize false
        (decodeScalar ⟨.isize, false, BitVec.ofNat 128 a⟩ +
         decodeScalar ⟨.isize, false, BitVec.ofNat 128 b⟩) with
      | .error k => .error k
      | .ok (resSv, ovf) =>
        if ovf then .ok (.optionVal none, m)
        else .ok (.optionVal (some (.scalar resSv)), m)) = _
  rw [decode ha, decode hb]
  have hadd : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := rfl
  unfold truncateScalarWithHostOverflow
  rw [hadd, truncateScalar_unsigned_eq]
  change CoreCallOutcome.ofExcept
    (if (intHostOverflow false ((a + b : Nat) : Int) ||
        (truncateBits .isize (bvOfInt 128 ((a + b : Nat) : Int)) != bvOfInt 128 ((a + b : Nat) : Int)))
     then .ok (.optionVal none, m)
     else .ok (.optionVal (some (.scalar ⟨.isize, false,
       truncateBits .isize (bvOfInt 128 ((a + b : Nat) : Int))⟩)), m)) = _
  rw [truncUnsignedOvf]
  by_cases hfit : a + b < usizeMod
  · have h128 : a + b < 2 ^ 128 := Nat.lt_trans hfit (by decide : usizeMod < 2 ^ 128)
    have hbv : bvOfInt 128 ((a + b : Nat) : Int) = BitVec.ofNat 128 (a + b) := by
      change BitVec.ofNat 128 ((a + b) % 2 ^ 128) = _
      rw [nmod h128]
    rw [decide_eq_false (by omega : ¬ (usizeMod ≤ a + b)), ite_eq_left hfit, hbv,
      truncateBits_of_toNat_lt (w := .isize) (by rw [toNat hfit]; exact hfit)]
    rfl
  · rw [decide_eq_true (by omega : usizeMod ≤ a + b), ite_eq_right hfit]
    rfl

private theorem eq0_eval {w : Nat} (hw : w < usizeMod) :
    evalBinOp .eq (usz w) (usz 0) = .ok (.bool (decide (w = 0))) := by
  change Except.ok (Val.bool
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 w⟩ ==
     decodeScalar ⟨.isize, false, BitVec.ofNat 128 0⟩)) = _
  rw [decode hw, decode (by decide : 0 < usizeMod)]
  apply congrArg Except.ok
  apply congrArg Val.bool
  change decide (Int.ofNat w = Int.ofNat 0) = decide (w = 0)
  simp only [Int.ofNat.injEq]

private theorem sub1_eval {w : Nat} (hw : w < usizeMod) (hpos : 0 < w) :
    evalBinOp .sub (usz w) (usz 1) = .ok (usz (w - 1)) := by
  unfold usz
  rw [evalBinOp_sub_unsigned_eq .isize (ltWord hw) (by decide), toNat hw]
  have he : Nat.mod (w + (intWidthModulus .isize - (1#128).toNat)) (intWidthModulus .isize) = w - 1 := by
    have : w + (usizeMod - 1) = usizeMod + (w - 1) := by omega
    change (w + (usizeMod - 1)) % usizeMod = w - 1
    rw [this, Nat.add_mod_left, nmod (by omega)]
  exact congrArg (fun n => Except.ok (Val.scalar ⟨.isize, false, BitVec.ofNat 128 n⟩)) he

private theorem div_eval {x w : Nat} (hx : x < usizeMod) (hw : w < usizeMod) (hpos : 0 < w) :
    evalBinOp .div (usz x) (usz w) = .ok (usz (x / w)) := by
  change evalArithOp .div .isize false
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 x⟩)
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 w⟩) = _
  rw [decode hx, decode hw]
  have hlt : x / w < usizeMod := Nat.lt_of_le_of_lt (Nat.div_le_self x w) hx
  have hb : bvOfInt 128 (Int.ofNat (x / w)) = BitVec.ofNat 128 (x / w) := by
    change BitVec.ofNat 128 ((x / w) % 2 ^ 128) = _
    rw [nmod (Nat.lt_trans hlt (by decide : usizeMod < 2 ^ 128))]
  have hne : ((w : Int) == (0 : Int)) = false := by
    change decide ((w : Int) = 0) = false
    rw [decide_eq_false (by omega)]
  dsimp only [evalArithOp]
  simp only [BinOp.isUnchecked, BinOp.isOverflowing, Bool.and_false, Bool.false_and,
    hne, Bool.false_eq_true, ite_false,
    show intTdiv (x : Int) (w : Int) = Int.ofNat (x / w) from rfl,
    truncateScalar_unsigned_eq, hb, truncateBits_of_toNat_lt (w := .isize) (ltWord hlt)]
  <;> rfl

private theorem mul_eval {a b : Nat} (ha : a < usizeMod) (hb : b < usizeMod)
    (hfit : a * b < usizeMod) :
    evalBinOp .mul (usz a) (usz b) = .ok (usz (a * b)) := by
  unfold usz
  rw [evalBinOp_mul_unsigned_eq .isize (ltWord ha) (ltWord hb), toNat ha, toNat hb]
  exact congrArg (fun n => Except.ok (Val.scalar ⟨.isize, false, BitVec.ofNat 128 n⟩)) (Nat.mod_eq_of_lt hfit)

private theorem aggOptNone {bl : List MirTy} {l : List LocalSlot} {m : MemoryState}
    {ity : MirTy} {vt : List VTableDesc}
    (heq : MirTy.beq ity ity = true := by rfl) :
    evalRvalueV2 bl l m (.option ity) (.aggregateOption 0 ity none) vt =
      .ok (.optionVal none, l, m) := by
  unfold evalRvalueV2; simp [MirTy.beq, heq]

private theorem aggOptSome {bl : List MirTy} {l l' : List LocalSlot} {m : MemoryState}
    {ity : MirTy} {op : Operand} {v : Val} {vt : List VTableDesc}
    (hop : evalOperandToSlotV2 bl l m op = .ok (ity, some v, l', m))
    (hv : checkValV2 v ity = true)
    (heq : MirTy.beq ity ity = true := by rfl) :
    evalRvalueV2 bl l m (.option ity) (.aggregateOption 1 ity (some op)) vt =
      .ok (.optionVal (some v), l', m) := by
  unfold evalRvalueV2
  simp [MirTy.beq, heq, hop, hv]

private theorem discrOptNone {bl : List MirTy} {l : List LocalSlot} {m : MemoryState}
    {k : LocalId} {ity : MirTy} {vt : List VTableDesc}
    (hslot : Trusted.MirSemantics.getElem? l k = some (.immediate (some (.optionVal none))))
    (hty : Trusted.MirSemantics.getElem? bl k = some (.option ity)) :
    evalRvalueV2 bl l m (.int .isize true) (.discriminant ⟨k, []⟩) vt =
      .ok (.scalar ⟨.isize, true, BitVec.ofNat 128 0⟩, l, m) := by
  unfold evalRvalueV2; simp [hslot, hty, evalOptionDiscriminantOfVal]; rfl

private theorem discrOptSome {bl : List MirTy} {l : List LocalSlot} {m : MemoryState}
    {k : LocalId} {v : Val} {ity : MirTy} {vt : List VTableDesc}
    (hslot : Trusted.MirSemantics.getElem? l k = some (.immediate (some (.optionVal (some v)))))
    (hty : Trusted.MirSemantics.getElem? bl k = some (.option ity)) :
    evalRvalueV2 bl l m (.int .isize true) (.discriminant ⟨k, []⟩) vt =
      .ok (.scalar ⟨.isize, true, BitVec.ofNat 128 1⟩, l, m) := by
  unfold evalRvalueV2; simp [hslot, hty, evalOptionDiscriminantOfVal]; rfl

private theorem copyDowncastField0 {bl : List MirTy} {l : List LocalSlot} {m : MemoryState}
    {k : LocalId} {ity : MirTy} {v : Val} {vt : List VTableDesc}
    (hslot : Trusted.MirSemantics.getElem? l k = some (.immediate (some (.optionVal (some v)))))
    (hty : Trusted.MirSemantics.getElem? bl k = some (.option ity))
    (heq : MirTy.beq ity ity = true := by rfl) :
    evalRvalueV2 bl l m ity
      (.use (.copy ⟨k, [.downcast 1, .field 0 ity]⟩)) vt =
      .ok (v, l, m) := by
  unfold evalRvalueV2 evalPrimitiveOperandV2 evalOperandToSlotV2
  simp [hslot, hty, heq, readPlaceV2, resolveIndexProjsV2,
    consResolvedProjV2, projectValFieldV2]

private theorem bb6ToEnd {cm : CallerMemory} {n w : Nat}
    (hm : validCallerMemory cm = true)
    (hw : w < usizeMod) (hpos : 0 < w)
    (hfit : n + (w - 1) < usizeMod)
    (hc2 : checkValV2 (usz w) (.int .isize false) = true)
    (hcmp : evalBinOp .eq (usz w) (usz 0) = .ok (.bool false)) :
    RunsV2 prog (fun o => o = .returned ⟨.optionVal (some (usz (((n + (w - 1)) / w) * w))), cm⟩)
      (stateV2 (frameV2 0 6 0 [
        .immediate none, .immediate (some (usz n)), .immediate (some (usz w)),
        .dead, .dead, .dead, .immediate none,
        .immediate (some (.optionVal (some (usz (n + (w - 1)))))),
        .dead, .dead, .dead, .immediate none,
        .dead, .dead, .dead, .dead, .dead, .immediate none, .dead])
        cm (entryMemoryWithCaller cm)) := by
  have hq_lt : (n + (w - 1)) / w < usizeMod :=
    Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hfit
  have hprod_lt : ((n + (w - 1)) / w) * w < usizeMod :=
    Nat.lt_of_le_of_lt (Nat.div_mul_le_self (n + (w - 1)) w) hfit
  -- bb6
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (copyDowncastField0 rfl rfl) (write (validWord hfit) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (validWord hfit) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write hc2 rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl hcmp) (write rfl rfl rfl)) ?_
  refine runsV2_step rfl ?_
  -- bb7
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (div_eval hfit hw hpos)) (write (validWord hq_lt) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write hc2 rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (mul_eval hq_lt hw hprod_lt))
    (write (validWord hprod_lt) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl ?_)
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (aggOptSome rfl (validWord hprod_lt))
    (write (checkValV2_option_iff.mpr (Or.inr ⟨_, rfl, validWord hprod_lt⟩)) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  -- bb8, bb9
  refine runsV2_step rfl (runsV2_step rfl ?_)
  exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl

private theorem runsV2_post_eq {p : Program} {post₁ post₂ : TerminalOut → Prop} {s : State}
    (h : post₁ = post₂) (hr : RunsV2 p post₁ s) : RunsV2 p post₂ s := h ▸ hr

private theorem paddedStrideRun :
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
  | [v1, v2], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨n, rfl, hn⟩ := asWord hc.1
    obtain ⟨w, rfl, hw⟩ := asWord hc.2
    simp only [expectedResult, usz, toNat hn, toNat hw, paddedStrideVal, paddedStrideModel]
    have hinitLoc : initLocalsLoop Captured.body_0 [usz n, usz w] 0 Captured.body_0.locals =
        [.immediate none, .immediate (some (usz n)), .immediate (some (usz w)),
          .dead, .dead, .dead, .immediate none, .dead, .dead, .dead, .dead, .immediate none,
          .dead, .dead, .dead, .dead, .dead, .immediate none, .dead] := rfl
    change RunsV2 prog _ (stateV2 (frameV2 0 0 0 (initLocalsLoop Captured.body_0
      [usz n, usz w] 0 Captured.body_0.locals)) cm (entryMemoryWithCaller cm))
    rw [hinitLoc]
    have hoptNone : checkValV2 (.optionVal none) (.option (.int .isize false)) = true :=
      checkValV2_option_iff.mpr (Or.inl rfl)
    -- bb0
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.2 rfl rfl)) ?_
    have hcmp := eq0_eval hw
    by_cases hw0 : w = 0
    · rw [decide_eq_true hw0] at hcmp
      rw [ite_eq_left hw0]
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) (write rfl rfl rfl)) ?_
      refine runsV2_step rfl ?_
      -- bb1
      refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl aggOptNone (write hoptNone rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
      -- bb9
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
    · have hpos : 0 < w := by omega
      rw [decide_eq_false hw0] at hcmp
      rw [ite_eq_right hw0]
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) (write rfl rfl rfl)) ?_
      refine runsV2_step rfl ?_
      -- bb2
      have hwm1 : w - 1 < usizeMod := by omega
      refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write rfl rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl ?_)
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write hc.2 rfl rfl)) ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl (sub1_eval hw hpos)) (write (validWord hwm1) rfl rfl)) ?_
      refine runsV2_step rfl ?_
      by_cases hfit : n + (w - 1) < usizeMod
      · have hcore : execCoreCallWithMemOutcome (entryMemoryWithCaller cm)
            (.numCheckedAdd .isize false)
            [(.int .isize false, usz n), (.int .isize false, usz (w - 1))]
            (.option (.int .isize false)) = .ok (.optionVal (some (usz (n + (w - 1)))))
            (entryMemoryWithCaller cm) := by
          have := checkedAddCall (entryMemoryWithCaller cm) hn hwm1
          rwa [ite_eq_left hfit] at this
        have hoptV : checkValV2 (.optionVal (some (usz (n + (w - 1)))))
            (.option (.int .isize false)) = true :=
          checkValV2_option_iff.mpr (Or.inr ⟨_, rfl, validWord hfit⟩)
        refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
          rfl rfl rfl rfl rfl rfl rfl rfl hcore
          (writeCall (write (i := 7) hoptV rfl rfl))) ?_
        -- bb3
        change RunsV2 prog _ (stateV2 (frameV2 0 3 0 [
          .immediate none, .immediate (some (usz n)), .immediate (some (usz w)),
          .dead, .dead, .dead, .immediate none,
          .immediate (some (.optionVal (some (usz (n + (w - 1)))))),
          .immediate none, .immediate none, .dead, .immediate none,
          .dead, .dead, .dead, .dead, .dead, .immediate none, .dead])
          cm (entryMemoryWithCaller cm))
        refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
        refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
          rfl rfl rfl rfl
          (discrOptSome rfl rfl)
          (write (validIsize (by decide)) rfl rfl)) ?_
        refine runsV2_step rfl ?_
        rw [ite_eq_left hfit]
        dsimp only [liveUninitSlot]
        exact bb6ToEnd hm hw hpos hfit hc.2 hcmp
      · have hcore : execCoreCallWithMemOutcome (entryMemoryWithCaller cm)
            (.numCheckedAdd .isize false)
            [(.int .isize false, usz n), (.int .isize false, usz (w - 1))]
            (.option (.int .isize false)) = .ok (.optionVal none)
            (entryMemoryWithCaller cm) := by
          have := checkedAddCall (entryMemoryWithCaller cm) hn hwm1
          rwa [ite_eq_right hfit] at this
        have hres_none :
            (match (if n + (w - 1) < usizeMod then some (((n + (w - 1)) / w) * w) else none) with
             | none => Val.optionVal none
             | some s => Val.optionVal (some (usz s))) = .optionVal none := by
          rw [ite_eq_right hfit]
        refine runsV2_post_eq (congrArg (fun v => fun o => o = TerminalOut.returned ⟨v, cm⟩) hres_none.symm) ?_
        refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
          rfl rfl rfl rfl rfl rfl rfl rfl hcore
          (writeCall (write (i := 7) hoptNone rfl rfl))) ?_
        -- bb3
        change RunsV2 prog _ (stateV2 (frameV2 0 3 0 [
          .immediate none, .immediate (some (usz n)), .immediate (some (usz w)),
          .dead, .dead, .dead, .immediate none,
          .immediate (some (.optionVal none)),
          .immediate none, .immediate none, .dead, .immediate none,
          .dead, .dead, .dead, .dead, .dead, .immediate none, .dead])
          cm (entryMemoryWithCaller cm))
        refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
        refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
          rfl rfl rfl rfl
          (discrOptNone rfl rfl)
          (write (validIsize (by decide)) rfl rfl)) ?_
        refine runsV2_step rfl ?_
        -- bb5
        refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
          rfl rfl rfl rfl aggOptNone (write hoptNone rfl rfl)) ?_
        refine runsV2_step rfl ?_
        -- bb8, bb9
        refine runsV2_step rfl (runsV2_step rfl ?_)
        exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem strideLaws_thm : strideLaws := by
  intro n w
  unfold paddedStrideModel
  by_cases hw0 : w = 0
  · simp only [ite_eq_left hw0]
    exact Or.inl hw0
  · have hpos : 0 < w := by omega
    by_cases hfit : n + (w - 1) < usizeMod
    · simp only [ite_eq_right hw0, ite_eq_left hfit]
      have hdiv_le : ((n + (w - 1)) / w) * w ≤ n + (w - 1) := Nat.div_mul_le_self _ _
      have hmod_lt : (n + (w - 1)) % w < w := Nat.mod_lt _ hpos
      have hdm : ((n + (w - 1)) / w) * w + (n + (w - 1)) % w = n + (w - 1) := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
      exact ⟨hpos, hfit, Nat.mul_mod_left _ _, by omega, by omega, by omega⟩
    · simp only [ite_eq_right hw0, ite_eq_right hfit]
      exact Or.inr (by omega)

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (paddedStrideRun q h).1⟩
    | _ + 1 => cases found
  · exact ⟨⟨Captured.body_0, rfl, fun q h => (paddedStrideRun q h).2⟩, strideLaws_thm⟩

end Proof
