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

private theorem chunks (a b s e : Nat) :
    model a s e + model b ((s + a) % 2) e = model (a + b) s e := by
  unfold model
  split <;> split <;> omega

private noncomputable abbrev prog (i : Nat) := entryProgForBody Captured.program i
private abbrev run (i : Nat) (body : Body) (f : List Val → Val) :=
  ∀ q, ValidEntryArgsV2 body q → WellFormedV2 (prog i) q ∧
    BehaviorV2 (prog i) q (.returned ⟨f q.args, q.callerMem⟩)

private theorem stop : run 3 Captured.body_3 latchResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.bool, .bool] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 3) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v, w], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨l, rfl⟩ := checkValV2_bool_iff.mp hc.1
    obtain ⟨b, rfl⟩ := checkValV2_bool_iff.mp hc.2
    cases l <;> cases b <;>
      repeat' refine runsV2_step rfl ?_
    all_goals exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem toNat {n : Nat} (h : n < modulus) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : modulus < 2 ^ 128))

private theorem validWord {w : IntWidth} {n : Nat} (h : n < modulus)
    (hw : intWidthModulus w = modulus := by rfl) :
    checkValV2 (word w n) (.int w false) = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [toNat h, hw]; exact h)⟩

private theorem asWord {w : IntWidth} {v : Val}
    (h : checkValV2 v (.int w false) = true)
    (hw : intWidthModulus w = modulus := by rfl) :
    ∃ n, v = word w n ∧ n < modulus := by
  obtain ⟨b, rfl, ht⟩ := checkValV2_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]; exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, hw]
    exact Nat.mod_lt _ (by decide)

private theorem ltWord {n : Nat} (h : n < modulus) :
    (BitVec.ofNat 128 n).toNat < modulus := by rw [toNat h]; exact h

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem reserveRun : run 1 Captured.body_1 reserveResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .isize false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 1) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v], hc =>
    simp only [checkArgsMatchV2, Bool.and_true] at hc
    obtain ⟨c, rfl, hlt⟩ := asWord hc
    simp only [reserveResult, word, toNat hlt]
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl rfl (write hc rfl rfl)) ?_
    have hcast : evalIntToIntCast (word .isize c) (.int .i64 false) = .ok (word .i64 c) := by
      unfold word
      rw [evalIntToIntCast_unsigned, toNat hlt]
      rw [nmod (show c < intWidthModulus .isize from hlt),
        nmod (show c < intWidthModulus .i64 from hlt)]
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl (castWord rfl hcast) (write (validWord hlt) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    have hmul : evalBinOp .mul (word .i64 32) (word .i64 c) =
        .ok (word .i64 ((32 * c) % modulus)) := by
      unfold word
      rw [evalBinOp_mul_unsigned_eq .i64 (by decide) (ltWord hlt), toNat hlt]
      rfl
    have hprod : (32 * c) % modulus < modulus := Nat.mod_lt _ (by decide)
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl (bin rfl rfl hmul) (write (validWord hprod) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    have hadd : evalBinOp .add (word .i64 300) (word .i64 ((32 * c) % modulus)) =
        .ok (word .i64 (reserve c)) := by
      unfold word
      rw [evalBinOp_add_unsigned_eq .i64 (by decide) (ltWord hprod), toNat hprod]
      have he : (300 + (32 * c) % modulus) % modulus = reserve c := by
        unfold reserve
        rw [Nat.add_mod 300 (32 * c) modulus, Nat.mod_eq_of_lt (by decide : 300 < modulus)]
      exact congrArg (fun n => Except.ok (word .i64 n)) he
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_1)
      rfl rfl rfl rfl (bin rfl rfl hadd)
      (write (validWord (show reserve c < modulus from Nat.mod_lt _ (by decide))) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem decode {n : Nat} {w : IntWidth} (h : n < modulus)
    (hw : intWidthModulus w = modulus := by rfl) :
    decodeScalar ⟨w, false, BitVec.ofNat 128 n⟩ = (n : Int) := by
  rw [decodeScalar_unsigned, toNat h, hw, nmod h]
  rfl

private theorem satSub {w r : Nat} (hw : w < modulus) :
    saturateScalar .i64 false ((w : Int) - (r : Int)) =
      .ok ⟨.i64, false, BitVec.ofNat 128 (w - r)⟩ := by
  by_cases h : r ≤ w
  · have hd : w - r < modulus := by omega
    have hi : (w : Int) - (r : Int) = ((w - r : Nat) : Int) := by omega
    have hb : bvOfInt 128 (((w - r : Nat) : Int)) = BitVec.ofNat 128 (w - r) := by
      change BitVec.ofNat 128 (Nat.mod (w - r) (2 ^ 128)) = _
      rw [nmod (Nat.lt_trans hd (by decide : modulus < 2 ^ 128))]
    have ho : intHostOverflow false (((w - r : Nat) : Int)) = false := by
      unfold modulus at hw
      simp only [intHostOverflow, Bool.false_eq_true, ite_false, Bool.or_eq_false_iff,
        decide_eq_false_iff_not]
      omega
    unfold saturateScalar truncateScalarWithHostOverflow
    rw [hi, truncateScalar_unsigned_eq, ho, hb,
      truncateBits_i64_ofNat_lt hd]
    simp
  · have hneg : ((w : Int) - (r : Int)) < 0 := by omega
    have ho : intHostOverflow false ((w : Int) - (r : Int)) = true := by
      simp [intHostOverflow, hneg]
    unfold saturateScalar truncateScalarWithHostOverflow
    rw [truncateScalar_unsigned_eq, ho, Nat.sub_eq_zero_of_le (by omega : w ≤ r)]
    simp [h]

private theorem subCall (m : MemoryState) {w r : Nat} (hw : w < modulus) (hr : r < modulus) :
    execCoreCallWithMemOutcome m (.numSaturatingSub .i64 false)
      [(.int .i64 false, word .i64 w), (.int .i64 false, word .i64 r)] (.int .i64 false) =
      .ok (word .i64 (w - r)) m := by
  change CoreCallOutcome.ofExcept
    (match saturateScalar .i64 false
        (decodeScalar ⟨.i64, false, BitVec.ofNat 128 w⟩ -
         decodeScalar ⟨.i64, false, BitVec.ofNat 128 r⟩) with
      | .error k => .error k
      | .ok v => .ok (.scalar v, m)) = _
  rw [decode hw, decode hr, satSub hw]
  rfl

private theorem minCall (m : MemoryState) {n : Nat} (hn : n < modulus) :
    execCoreCallWithMemOutcome m (.cmpMin .i64 false)
      [(.int .i64 false, word .i64 32), (.int .i64 false, word .i64 n)] (.int .i64 false) =
      .ok (word .i64 (min 32 n)) m := by
  change CoreCallOutcome.ofExcept
    (if decide ((32 : Int) ≤ decodeScalar ⟨.i64, false, BitVec.ofNat 128 n⟩)
     then .ok (word .i64 32, m) else .ok (word .i64 n, m)) = _
  rw [decode hn]
  by_cases h : 32 ≤ n
  · rw [decide_eq_true (by omega : (32 : Int) ≤ (n : Int)), show min 32 n = 32 by omega]
    rfl
  · rw [decide_eq_false (by omega : ¬ (32 : Int) ≤ (n : Int)), show min 32 n = n by omega]
    rfl

private theorem allowanceRun : run 2 Captured.body_2 allowanceResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args [.int .i64 false, .int .i64 false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 2) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v, u], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨w, rfl, hw⟩ := asWord hc.1
    obtain ⟨r, rfl, hr⟩ := asWord hc.2
    have hd : w - r < modulus := by omega
    simp only [allowanceResult, word, toNat hw, toNat hr]
    refine runsV2_step rfl (runsV2_step rfl ?_)
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_2)
      rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_2)
      rfl rfl rfl rfl rfl (write hc.2 rfl rfl)) ?_
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_2)
      rfl rfl rfl rfl rfl rfl rfl rfl (subCall _ hw hr)
      (writeCall (write (i := 3) (validWord (w := .i64) hd) rfl rfl))) ?_
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_2)
      rfl rfl rfl rfl rfl (write (validWord hd) rfl rfl)) ?_
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_2)
      rfl rfl rfl rfl rfl rfl rfl rfl (minCall _ hd)
      (writeCall (write (i := 0) (validWord (w := .i64) (show min 32 (w - r) < modulus by omega)) rfl rfl))) ?_
    refine runsV2_step rfl (runsV2_step rfl ?_)
    exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

private theorem parity {x : Nat} (hx : x < modulus) :
    evalBinOp .bitAnd (word .isize x) (word .isize 1) = .ok (word .isize (x % 2)) := by
  unfold word
  rw [evalBinOp_bitAnd_eq .isize false _ _ (ltWord hx) (by decide), toNat hx]
  change Except.ok (Val.scalar ⟨.isize, false, truncateBits .isize
    (BitVec.ofNat 128 (x &&& 1))⟩) = _
  rw [Nat.and_one_is_mod, truncateBits_of_toNat_lt
    (w := .isize) (ltWord (show x % 2 < modulus by omega))]

private theorem sameParity (p e : Nat) :
    evalBinOp .eq (word .isize (e % 2)) (word .isize (p % 2)) =
      .ok (.bool (decide (e % 2 = p % 2))) := by
  change Except.ok (Val.bool
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 (e % 2)⟩ ==
     decodeScalar ⟨.isize, false, BitVec.ofNat 128 (p % 2)⟩)) = _
  rw [decode (show e % 2 < modulus by unfold modulus; omega),
      decode (show p % 2 < modulus by unfold modulus; omega)]
  apply congrArg Except.ok
  apply congrArg Val.bool
  change decide (Int.ofNat (e % 2) = Int.ofNat (p % 2)) = decide (e % 2 = p % 2)
  simp only [Int.ofNat.injEq]

private theorem floorHalf {n : Nat} (hn : n < modulus) :
    evalBinOp .div (word .isize n) (word .isize 2) = .ok (word .isize (n / 2)) := by
  change evalArithOp .div .isize false
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 n⟩) (Int.ofNat 2) = _
  rw [decode hn]
  change evalArithOp .div .isize false (Int.ofNat n) (Int.ofNat 2) = _
  have hlt : n / 2 < modulus := by omega
  have hb : bvOfInt 128 (Int.ofNat (n / 2)) = BitVec.ofNat 128 (n / 2) := by
    change BitVec.ofNat 128 (Nat.mod (n / 2) (2 ^ 128)) = _
    rw [nmod (Nat.lt_trans hlt (by decide : modulus < 2 ^ 128))]
  dsimp only [evalArithOp]
  simp only [BinOp.isUnchecked, BinOp.isOverflowing, Bool.and_false,
    Bool.false_and, show (Int.ofNat 2 == (0 : Int)) = false from rfl, Bool.false_eq_true, ite_false,
    show intTdiv (Int.ofNat n) (Int.ofNat 2) = Int.ofNat (n / 2) from rfl,
    truncateScalar_unsigned_eq, hb, truncateBits_of_toNat_lt (w := .isize) (ltWord hlt)]
  <;> rfl

private theorem ceilHalf (m : MemoryState) {n : Nat} (hn : n < modulus) :
    execCoreCallWithMemOutcome m (.numDivCeil .isize false)
      [(.int .isize false, word .isize n), (.int .isize false, word .isize 2)]
      (.int .isize false) = .ok (word .isize ((n + 1) / 2)) m := by
  have he := execCoreContractOpOutcome_numDivCeil_ok m .isize
    (b₁ := BitVec.ofNat 128 n) (b₂ := BitVec.ofNat 128 2) (ltWord hn) (by decide) (by decide)
  rw [toNat hn] at he
  exact he

private theorem countRun : run 0 Captured.body_0 countResult := by
  intro q h
  have hc : checkArgsMatchV2 q.args
      [.int .isize false, .int .isize false, .int .isize false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog 0) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v, u, t], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨n, rfl, hn⟩ := asWord hc.1
    obtain ⟨p, rfl, hp⟩ := asWord hc.2.1
    obtain ⟨e, rfl, he⟩ := asWord hc.2.2
    simp only [countResult, word, toNat hn, toNat hp, toNat he, model]
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.2.2 rfl rfl)) ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl (bin rfl rfl (parity he))
      (write (validWord (show e % 2 < modulus by omega)) rfl rfl)) ?_
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.2.1 rfl rfl)) ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl (bin rfl rfl (parity hp))
      (write (validWord (show p % 2 < modulus by omega)) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    -- Normalize the live locals before splitting on the MIR switch.
    change RunsV2 (prog 0) _ (stateV2 (frameV2 0 0 11 [
      .immediate none, .immediate (some (word .isize n)),
      .immediate (some (word .isize p)), .immediate (some (word .isize e)),
      .immediate none, .immediate (some (word .isize (e % 2))), .dead,
      .immediate (some (word .isize (p % 2))), .dead, .dead, .dead, .immediate none])
      cm (entryMemoryWithCaller cm))
    by_cases hpar : e % 2 = p % 2
    · have hcmp := sameParity p e
      rw [decide_eq_true hpar] at hcmp
      rw [ite_eq_left hpar]
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) rfl) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
        rfl rfl rfl rfl rfl rfl rfl rfl (ceilHalf _ hn)
        (writeCall (write (validWord (show (n + 1) / 2 < modulus by omega)) rfl rfl))) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
    · have hcmp := sameParity p e
      rw [decide_eq_false hpar] at hcmp
      rw [ite_eq_right hpar]
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) rfl) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl ?_)
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl (floorHalf hn))
        (write (validWord (show n / 2 < modulus by omega)) rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
      exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl
  | [], hc => cases hc
  | [_], hc => simp [checkArgsMatchV2] at hc
  | [_, _], hc => simp [checkArgsMatchV2] at hc
  | _ :: _ :: _ :: _ :: _, hc => simp [checkArgsMatchV2] at hc

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (countRun q h).1⟩
    | 1 =>
      have he : Captured.body_1 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (reserveRun q h).1⟩
    | 2 =>
      have he : Captured.body_2 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (allowanceRun q h).1⟩
    | 3 =>
      have he : Captured.body_3 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (stop q h).1⟩
    | _ + 4 => cases found
  · refine ⟨⟨Captured.body_0, rfl, fun q h => (countRun q h).2⟩,
      ⟨Captured.body_1, rfl, fun q h => (reserveRun q h).2⟩,
      ⟨Captured.body_2, rfl, fun q h => (allowanceRun q h).2⟩,
      ⟨Captured.body_3, rfl, fun q h => (stop q h).2⟩,
      chunks, fun _ h => Nat.mod_eq_of_lt h, ?_, ?_⟩
    · intro w r
      unfold allowance
      omega
    · intro l b h
      rw [h]
      rfl

end Proof
