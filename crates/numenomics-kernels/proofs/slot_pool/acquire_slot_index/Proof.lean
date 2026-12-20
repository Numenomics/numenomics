module
prelude
public import Expected
import Steps
import Init.Omega
import Init.ByCases
import Init.Data.Nat.Lemmas
import Init.Data.Nat.Bitwise.Lemmas
import Init.Data.BitVec.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory
import Anneal.MirWp.V2StepShield

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec Steps
set_option maxHeartbeats 200000

private noncomputable abbrev prog := entryProgForBody Captured.program 0

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem toNat {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : usizeMod < 2 ^ 128))

private theorem ltWord {n : Nat} (h : n < usizeMod) :
    (BitVec.ofNat 128 n).toNat < usizeMod := by rw [toNat h]; exact h

private theorem validWord {w : IntWidth} {n : Nat} (h : n < intWidthModulus w) :
    checkValV2 (.scalar ⟨w, false, BitVec.ofNat 128 n⟩) (.int w false) = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by
    have h128 : intWidthModulus w ≤ 2 ^ 128 := by cases w <;> decide
    change n % 2 ^ 128 < intWidthModulus w
    rw [Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le h h128)]
    exact h)⟩

private theorem validUsz {n : Nat} (h : n < usizeMod) :
    checkValV2 (usz n) (.int .isize false) = true := validWord h

private theorem validU64 {n : Nat} (h : n < usizeMod) :
    checkValV2 (.scalar ⟨.i64, false, BitVec.ofNat 128 n⟩) (.int .i64 false) = true := validWord h

private theorem asWord {w : IntWidth} {v : Val}
    (h : checkValV2 v (.int w false) = true)
    (hw : intWidthModulus w = usizeMod := by rfl) :
    ∃ n, v = .scalar ⟨w, false, BitVec.ofNat 128 n⟩ ∧ n < usizeMod := by
  obtain ⟨b, rfl, ht⟩ := checkValV2_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, hw]
    exact Nat.mod_lt _ (by decide)

private theorem decode {w : IntWidth} {n : Nat} (h : n < usizeMod)
    (hw : intWidthModulus w = usizeMod := by rfl) :
    decodeScalar ⟨w, false, BitVec.ofNat 128 n⟩ = (n : Int) := by
  rw [decodeScalar_unsigned, toNat h, hw, nmod h]
  rfl

private theorem mul64_wrap {w : Nat} (hw : w < usizeMod) :
    evalBinOp .mul (usz w) (usz 64) = .ok (usz ((w * 64) % usizeMod)) := by
  unfold usz
  rw [evalBinOp_mul_unsigned_eq .isize (ltWord hw) (by decide), toNat hw]
  rfl

private theorem sub_wrap {w : IntWidth} {a b : Nat}
    (ha : a < usizeMod) (hb : b < usizeMod)
    (hw : intWidthModulus w = usizeMod := by rfl) :
    evalBinOp .sub (.scalar ⟨w, false, BitVec.ofNat 128 a⟩)
      (.scalar ⟨w, false, BitVec.ofNat 128 b⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 ((a + (usizeMod - b)) % usizeMod)⟩) := by
  rw [evalBinOp_sub_unsigned_eq w (by rw [hw]; exact ltWord ha) (by rw [hw]; exact ltWord hb)]
  rw [toNat ha, toNat hb, hw]
  rfl

private theorem add_wrap {a b : Nat} (ha : a < usizeMod) (hb : b < usizeMod) :
    evalBinOp .add (usz a) (usz b) = .ok (usz ((a + b) % usizeMod)) := by
  unfold usz
  rw [evalBinOp_add_unsigned_eq .isize (ltWord ha) (ltWord hb), toNat ha, toNat hb]
  rfl

private theorem cmpMinCall (m : MemoryState) {n : Nat} (hn : n < usizeMod) :
    execCoreCallWithMemOutcome m (.cmpMin .isize false)
      [(.int .isize false, usz n), (.int .isize false, usz 64)] (.int .isize false) =
      .ok (usz (min n 64)) m := by
  change CoreCallOutcome.ofExcept
    (if decide (decodeScalar ⟨.isize, false, BitVec.ofNat 128 n⟩ ≤ (64 : Int))
     then .ok (usz n, m) else .ok (usz 64, m)) = _
  rw [decode hn]
  by_cases h : n ≤ 64
  · rw [decide_eq_true (by omega : (n : Int) ≤ 64), show min n 64 = n by omega]; rfl
  · rw [decide_eq_false (by omega : ¬ (n : Int) ≤ 64), show min n 64 = 64 by omega]; rfl

private theorem eq64_eval {n : Nat} (hn : n < usizeMod) :
    evalBinOp .eq (usz n) (usz 64) = .ok (.bool (decide (n = 64))) := by
  change Except.ok (Val.bool
    (decodeScalar ⟨.isize, false, BitVec.ofNat 128 n⟩ ==
     decodeScalar ⟨.isize, false, BitVec.ofNat 128 64⟩)) = _
  rw [decode hn, decode (by decide : 64 < usizeMod)]
  apply congrArg Except.ok
  apply congrArg Val.bool
  change decide (Int.ofNat n = Int.ofNat 64) = decide (n = 64)
  simp only [Int.ofNat.injEq]

private theorem shl1_eval {k : Nat} (hk : k < 64) :
    evalBinOp .shl (.scalar ⟨.i64, false, BitVec.ofNat 128 1⟩) (usz k) =
      .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 (2 ^ k)⟩) := by
  unfold usz
  have hkMod : k < usizeMod := Nat.lt_trans hk (by decide)
  have hpow : 2 ^ k < usizeMod := Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) hk) (by decide)
  rw [evalBinOp_shl_unsigned_eq .i64 .isize (by decide) (ltWord hkMod), toNat hkMod]
  have hshl : Nat.mod (Nat.shiftLeft 1 (Nat.mod k 64)) usizeMod = 2 ^ k := by
    have hk' : Nat.mod k 64 = k := Nat.mod_eq_of_lt hk
    rw [hk']
    have hs : Nat.shiftLeft 1 k = 2 ^ k := by
      have h := Nat.shiftLeft_eq 1 k; rw [Nat.one_mul] at h; exact h
    rw [hs]
    exact Nat.mod_eq_of_lt hpow
  exact congrArg (fun n => Except.ok (Val.scalar ⟨.i64, false, BitVec.ofNat 128 n⟩)) hshl

private theorem not_u64_eval {c : Nat} (hc : c < usizeMod) :
    evalUnOp .not (.scalar ⟨.i64, false, BitVec.ofNat 128 c⟩) =
      .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 (u64Max - c)⟩) := by
  simp only [evalUnOp]
  rw [decodeScalar_unsigned_of_lt (ltWord hc), toNat hc]
  rw [show intNot (Int.ofNat c) = Int.negSucc c from rfl, truncateScalar_unsigned_eq]
  have hlt : u64Max - c < usizeMod := by unfold u64Max usizeMod at *; omega
  have hbits : truncateBits .i64 (bvOfInt 128 (Int.negSucc c)) = BitVec.ofNat 128 (u64Max - c) := by
    apply bitVec_eq_of_toNat_eq
    rw [truncateBits_bvOfInt_negSucc_toNat, toNat hlt]
    change usizeMod - (Nat.mod c usizeMod + 1) = u64Max - c
    rw [show Nat.mod c usizeMod = c from Nat.mod_eq_of_lt hc]
    unfold usizeMod u64Max at *
    omega
  rw [hbits]

private theorem bitAnd_eval {a b : Nat} (ha : a < usizeMod) (hb : b < usizeMod) :
    evalBinOp .bitAnd (.scalar ⟨.i64, false, BitVec.ofNat 128 a⟩)
      (.scalar ⟨.i64, false, BitVec.ofNat 128 b⟩) =
      .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.land a b)⟩) := by
  rw [evalBinOp_bitAnd_eq .i64 false _ _ (ltWord ha) (ltWord hb), toNat ha, toNat hb]
  have hlt : Nat.land a b < usizeMod := Nat.lt_of_le_of_lt Nat.and_le_left ha
  exact congrArg (fun bv => Except.ok (Val.scalar ⟨.i64, false, bv⟩))
    (truncateBits_of_toNat_lt (w := .i64) (ltWord hlt))

private theorem trailingZeros_le (bits n : Nat) : trailingZerosFrom bits n ≤ n := by
  induction n generalizing bits with
  | zero => simp [trailingZerosFrom]
  | succ k ih =>
    unfold trailingZerosFrom
    split
    · exact Nat.zero_le _
    · have := ih (Nat.shiftRight bits 1); omega

private theorem trailingZeros_lt_of_land_ne_zero (bits n k : Nat)
    (hk : k ≤ n) (hne : Nat.land bits (2 ^ k - 1) ≠ 0) :
    trailingZerosFrom bits n < k := by
  induction n generalizing bits k with
  | zero =>
    have : k = 0 := by omega
    subst this
    simp at hne
  | succ m ih =>
    unfold trailingZerosFrom
    by_cases h0 : Nat.land bits 1 = 1
    · rw [h0]
      change (if true = true then 0 else _) < k
      simp only [ite_true]
      by_cases hk0 : k = 0
      · subst hk0; simp at hne
      · omega
    · have hb0 : Nat.beq (Nat.land bits 1) 1 = false := by
        have hle1 : bits &&& 1 ≤ 1 := Nat.and_le_right
        have hne1 : bits &&& 1 ≠ 1 := h0
        have h0' : bits &&& 1 = 0 := by omega
        change (bits &&& 1).beq 1 = false
        rw [h0']; rfl
      rw [hb0]
      simp only [Bool.false_eq_true, ite_false]
      cases k with
      | zero => simp at hne
      | succ j =>
        have hrec : Nat.land (Nat.shiftRight bits 1) (2 ^ j - 1) ≠ 0 := by
          intro hz
          apply hne
          apply Nat.eq_of_testBit_eq
          intro i
          rw [Nat.zero_testBit]
          change (bits &&& (2 ^ (j + 1) - 1)).testBit i = false
          rw [Nat.testBit_and]
          cases i with
          | zero =>
            have hlt1 : bits &&& 1 = 0 := by
              have : bits &&& 1 ≤ 1 := Nat.and_le_right
              have hne1 : bits &&& 1 ≠ 1 := h0
              omega
            have hmod : bits % 2 = 0 := by
              rw [Nat.and_one_is_mod] at hlt1; exact hlt1
            rw [Nat.testBit_zero, decide_eq_false (by omega)]; rfl
          | succ i' =>
            have hbit := congrArg (fun x => Nat.testBit x i') hz
            rw [Nat.zero_testBit] at hbit
            change ((bits >>> 1) &&& (2 ^ j - 1)).testBit i' = false at hbit
            rw [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_two_pow_sub_one] at hbit
            rw [Nat.testBit_two_pow_sub_one]
            rw [show i' + 1 = 1 + i' by omega]
            simpa [show (1 + i' < j + 1) ↔ (i' < j) by omega] using hbit
        have hlt' := ih (Nat.shiftRight bits 1) j (by omega) hrec
        omega

private theorem trailingZeros_testBit_true (bits n : Nat)
    (hlt : trailingZerosFrom bits n < n) :
    Nat.testBit bits (trailingZerosFrom bits n) = true := by
  induction n generalizing bits with
  | zero => omega
  | succ m ih =>
    unfold trailingZerosFrom at hlt ⊢
    by_cases h0 : Nat.land bits 1 = 1
    · rw [h0] at hlt ⊢
      change Nat.testBit bits 0 = true
      have hmod : bits % 2 = 1 := by
        have h1 : bits &&& 1 = bits % 2 := Nat.and_one_is_mod bits
        have h2 : bits &&& 1 = 1 := h0
        omega
      rw [Nat.testBit_zero]; exact decide_eq_true hmod
    · have hb0 : Nat.beq (Nat.land bits 1) 1 = false := by
        have hle1 : bits &&& 1 ≤ 1 := Nat.and_le_right
        have hne1 : bits &&& 1 ≠ 1 := h0
        have h0' : bits &&& 1 = 0 := by omega
        change (bits &&& 1).beq 1 = false
        rw [h0']; rfl
      rw [hb0] at hlt ⊢
      simp only [Bool.false_eq_true, ite_false] at hlt ⊢
      have this := ih (Nat.shiftRight bits 1) (by omega)
      change (bits >>> 1).testBit (trailingZerosFrom (bits.shiftRight 1) m) = true at this
      rw [Nat.testBit_shiftRight] at this
      exact this

private theorem trailingZeros_testBit_false_lt (bits n j : Nat)
    (hj : j < trailingZerosFrom bits n) :
    Nat.testBit bits j = false := by
  induction n generalizing bits j with
  | zero => simp [trailingZerosFrom] at hj
  | succ m ih =>
    unfold trailingZerosFrom at hj
    by_cases h0 : Nat.land bits 1 = 1
    · rw [h0] at hj
      change j < 0 at hj
      omega
    · have hb0 : Nat.beq (Nat.land bits 1) 1 = false := by
        have hle1 : bits &&& 1 ≤ 1 := Nat.and_le_right
        have hne1 : bits &&& 1 ≠ 1 := h0
        have h0' : bits &&& 1 = 0 := by omega
        change (bits &&& 1).beq 1 = false
        rw [h0']; rfl
      rw [hb0] at hj
      simp only [Bool.false_eq_true, ite_false] at hj
      cases j with
      | zero =>
        have hlt1 : bits &&& 1 = 0 := by
          have : bits &&& 1 ≤ 1 := Nat.and_le_right
          have hne1 : bits &&& 1 ≠ 1 := h0
          omega
        have hmod : bits % 2 = 0 := by
          rw [Nat.and_one_is_mod] at hlt1; exact hlt1
        rw [Nat.testBit_zero]; exact decide_eq_false (by omega)
      | succ j' =>
        have this := ih (Nat.shiftRight bits 1) j' (by omega)
        change (bits >>> 1).testBit j' = false at this
        rw [Nat.testBit_shiftRight, Nat.add_comm 1 j'] at this
        exact this

private theorem trailingZerosCall (m : MemoryState) {free : Nat} (hf : free < usizeMod) :
    execCoreCallWithMemOutcome m (.numTrailingZeros .i64 false)
      [(.int .i64 false, .scalar ⟨.i64, false, BitVec.ofNat 128 free⟩)]
      (.int .i32 false) =
      .ok (.scalar ⟨.i32, false, BitVec.ofNat 128 (trailingZerosFrom free 64)⟩) m := by
  change CoreCallOutcome.ofExcept
    (Except.ok (.scalar ⟨.i32, false, truncateBits .i32
      (BitVec.ofNat 128 (trailingZerosFrom (truncateBits .i64 (BitVec.ofNat 128 free)).toNat 64))⟩, m)) = _
  rw [truncateBits_of_toNat_lt (w := .i64) (ltWord hf), toNat hf]
  have hle : trailingZerosFrom free 64 ≤ 64 := trailingZeros_le free 64
  have hlt32 : trailingZerosFrom free 64 < intWidthModulus .i32 := by
    have : intWidthModulus .i32 = 2 ^ 32 := rfl; omega
  rw [truncateBits_of_toNat_lt (w := .i32) (by
    change trailingZerosFrom free 64 % 2 ^ 128 < intWidthModulus .i32
    rw [Nat.mod_eq_of_lt (Nat.lt_trans hlt32 (by decide))]; exact hlt32)]
  rfl

private theorem acquireBit_lt_validBits {cap wordIdx cur : Nat}
    (hne : freeMaskModel cap wordIdx cur ≠ 0) :
    acquiredBitModel cap wordIdx cur < validBitsModel cap wordIdx := by
  unfold acquiredBitModel freeMaskModel validMaskModel
  have hvb_le : validBitsModel cap wordIdx ≤ 64 := by unfold validBitsModel; omega
  apply trailingZeros_lt_of_land_ne_zero _ 64 (validBitsModel cap wordIdx) hvb_le
  have hmask : Nat.land (Nat.land (u64Max - cur) (2 ^ validBitsModel cap wordIdx - 1))
      (2 ^ validBitsModel cap wordIdx - 1) =
      Nat.land (u64Max - cur) (2 ^ validBitsModel cap wordIdx - 1) := by
    change ((u64Max - cur) &&& (2 ^ validBitsModel cap wordIdx - 1)) &&&
      (2 ^ validBitsModel cap wordIdx - 1) =
      (u64Max - cur) &&& (2 ^ validBitsModel cap wordIdx - 1)
    rw [Nat.and_assoc, Nat.and_self]
  rwa [hmask]

private theorem sub_mod2 {p cur : Nat} (hcur : cur < 2 * p) :
    (2 * p - 1 - cur) % 2 = 1 - cur % 2 := by omega

private theorem sub_div2 {p cur : Nat} (hcur : cur < 2 * p) :
    (2 * p - 1 - cur) / 2 = p - 1 - cur / 2 := by omega

private theorem half_lt {p cur : Nat} (hcur : cur < 2 * p) :
    cur / 2 < p := by omega

private theorem testBit_pow_sub_one_sub {k cur j : Nat} (hcur : cur < 2 ^ k) (hj : j < k) :
    Nat.testBit (2 ^ k - 1 - cur) j = !Nat.testBit cur j := by
  induction k generalizing cur j with
  | zero => omega
  | succ m ih =>
    have hpow : (2 : Nat) ^ (m + 1) = 2 * (2 : Nat) ^ m := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hpow] at hcur ⊢
    cases j with
    | zero =>
      rw [Nat.testBit_zero, Nat.testBit_zero, sub_mod2 hcur]
      cases h : cur % 2 with
      | zero => rfl
      | succ x =>
        have hlt2 : cur % 2 < 2 := Nat.mod_lt cur (by decide)
        rw [h] at hlt2
        have hx : x = 0 := by
          cases x with
          | zero => rfl
          | succ y => exact False.elim (Nat.not_lt_zero y (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hlt2)))
        subst hx; rfl
    | succ j' =>
      rw [show j' + 1 = j'.succ from rfl, Nat.testBit_succ, Nat.testBit_succ, sub_div2 hcur]
      exact ih (half_lt hcur) (Nat.lt_of_succ_lt_succ hj)

private theorem testBit_u64Max_sub {cur j : Nat} (hcur : cur < usizeMod) (hj : j < 64) :
    Nat.testBit (u64Max - cur) j = !Nat.testBit cur j :=
  testBit_pow_sub_one_sub hcur hj

private theorem acquireLaws_thm : acquireLaws := by
  intro cap wordIdx cur hcap hwi hcur hw hne
  have hbit_vb := acquireBit_lt_validBits hne
  have hvb_le : validBitsModel cap wordIdx ≤ 64 := by unfold validBitsModel; omega
  have hvb_cap : validBitsModel cap wordIdx ≤ cap - wordIdx * 64 := by unfold validBitsModel; omega
  have hbit_64 : acquiredBitModel cap wordIdx cur < 64 := Nat.lt_of_lt_of_le hbit_vb hvb_le
  have hslot_cap : acquireSlotModel cap wordIdx cur < cap := by
    unfold acquireSlotModel; omega
  have hdiv : acquireSlotModel cap wordIdx cur / 64 = wordIdx := by
    unfold acquireSlotModel; omega
  have hmod : acquireSlotModel cap wordIdx cur % 64 = acquiredBitModel cap wordIdx cur := by
    unfold acquireSlotModel; omega
  have hfree_tb : Nat.testBit (freeMaskModel cap wordIdx cur) (acquiredBitModel cap wordIdx cur) = true :=
    trailingZeros_testBit_true _ 64 hbit_64
  have hcur_false : Nat.testBit cur (acquiredBitModel cap wordIdx cur) = false := by
    unfold freeMaskModel at hfree_tb
    change ((u64Max - cur) &&& validMaskModel cap wordIdx).testBit _ = true at hfree_tb
    rw [Nat.testBit_and] at hfree_tb
    simp only [Bool.and_eq_true] at hfree_tb
    rw [testBit_u64Max_sub hcur hbit_64] at hfree_tb
    cases h : cur.testBit (acquiredBitModel cap wordIdx cur) <;> simp_all
  have hprev_true : ∀ j, j < acquiredBitModel cap wordIdx cur → Nat.testBit cur j = true := by
    intro j hj
    have hj_vb : j < validBitsModel cap wordIdx := Nat.lt_trans hj hbit_vb
    have hj_64 : j < 64 := Nat.lt_trans hj hbit_64
    have hf_false : Nat.testBit (freeMaskModel cap wordIdx cur) j = false :=
      trailingZeros_testBit_false_lt _ 64 j hj
    unfold freeMaskModel validMaskModel at hf_false
    change ((u64Max - cur) &&& (2 ^ validBitsModel cap wordIdx - 1)).testBit j = false at hf_false
    rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one, decide_eq_true hj_vb, Bool.and_true,
        testBit_u64Max_sub hcur hj_64] at hf_false
    cases h : cur.testBit j <;> simp_all
  exact ⟨hbit_vb, hbit_64, hslot_cap, hdiv, hmod, hcur_false, hprev_true⟩

/-- Total execution on EVERY valid entry (including out-of-precondition inputs where arithmetic
wraps without panic/UB). Returns the exact wrapping slot expression. -/
private noncomputable def wrapResult (cap wi cur : Nat) : Nat :=
  let w64 := (wi * 64) % usizeMod
  let diff := (cap + (usizeMod - w64)) % usizeMod
  let vb := min diff 64
  let vm := if vb = 64 then u64Max else (2 ^ vb + (usizeMod - 1)) % usizeMod
  let free := Nat.land (u64Max - cur) vm
  let bit := trailingZerosFrom free 64
  (w64 + bit) % usizeMod

private theorem wrapResult_eq_model {cap wi cur : Nat}
    (hcap : cap < usizeMod) (hw_lt : wi * 64 < cap) (hne : freeMaskModel cap wi cur ≠ 0) :
    wrapResult cap wi cur = acquireSlotModel cap wi cur := by
  unfold wrapResult acquireSlotModel acquiredBitModel freeMaskModel validMaskModel validBitsModel
  have hw64 : wi * 64 < usizeMod := Nat.lt_trans hw_lt hcap
  have hdiff : (cap + (usizeMod - wi * 64)) % usizeMod = cap - wi * 64 := by
    have : cap + (usizeMod - wi * 64) = usizeMod + (cap - wi * 64) := by omega
    rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
  have hvb_le : min (cap - wi * 64) 64 ≤ 64 := by omega
  have hvm_eq :
      (if min (cap - wi * 64) 64 = 64 then u64Max
       else (2 ^ min (cap - wi * 64) 64 + (usizeMod - 1)) % usizeMod) =
      2 ^ min (cap - wi * 64) 64 - 1 := by
    by_cases h64 : min (cap - wi * 64) 64 = 64
    · rw [ite_eq_left h64, h64]; rfl
    · rw [ite_eq_right h64]
      have hpow_pos : 1 ≤ 2 ^ min (cap - wi * 64) 64 := Nat.one_le_two_pow
      have hlt64 : min (cap - wi * 64) 64 < 64 := Nat.lt_of_le_of_ne hvb_le h64
      have hpow_lt : 2 ^ min (cap - wi * 64) 64 < usizeMod :=
        Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide : 1 < 2) hlt64) (by decide)
      have : 2 ^ min (cap - wi * 64) 64 + (usizeMod - 1) =
          usizeMod + (2 ^ min (cap - wi * 64) 64 - 1) := by omega
      rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
  have hbit_vb := acquireBit_lt_validBits hne
  have hslot_cap : wi * 64 + acquiredBitModel cap wi cur < cap := by
    unfold validBitsModel at hbit_vb; omega
  have hslot_mod : wi * 64 + trailingZerosFrom (Nat.land (u64Max - cur)
      (2 ^ min (cap - wi * 64) 64 - 1)) 64 < usizeMod :=
    Nat.lt_trans hslot_cap hcap
  simp only [Nat.mod_eq_of_lt hw64, hdiff, hvm_eq, Nat.mod_eq_of_lt hslot_mod]

private theorem unNot {tys : List MirTy} {ls ls' : List LocalSlot}
    {m : MemoryState} {ty : MirTy} {a : Operand} {x z : Val} {vt : List VTableDesc}
    (hx : evalPrimitiveOperandV2 tys ls m a = .ok (x, ls', m))
    (hop : evalUnOp .not x = .ok z) :
    evalRvalueV2 tys ls m ty (.unaryOp .not a) vt = .ok (z, ls', m) := by
  unfold evalRvalueV2
  dsimp only
  rw [hx]
  dsimp only
  rw [hop]

private theorem bb4ToEnd {cm : CallerMemory} {cap wi cur vb vm : Nat}
    (hm : validCallerMemory cm = true)
    (hwi : wi < usizeMod) (hcur : cur < usizeMod)
    (hvm_mod : vm < usizeMod)
    (hc2 : checkValV2 (usz wi) (.int .isize false) = true)
    (hc3 : checkValV2 (.scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩) (.int .i64 false) = true) :
    let free := Nat.land (u64Max - cur) vm
    let bit := trailingZerosFrom free 64
    let w64 := (wi * 64) % usizeMod
    let slot := (w64 + bit) % usizeMod
    RunsV2 prog (fun o => o = .returned ⟨usz slot, cm⟩)
      (stateV2 (frameV2 0 4 0 [
        .immediate none, .immediate (some (usz cap)),
        .immediate (some (usz wi)),
        .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩)),
        .immediate (some (usz vb)), .dead, .dead, .dead, .dead,
        .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 vm⟩)),
        .immediate none, .dead,
        .dead, .dead, .dead, .dead, .dead,
        .dead, .dead, .dead, .dead, .dead,
        .dead, .dead, .dead])
        cm (entryMemoryWithCaller cm)) := by
  have hnot_mod : u64Max - cur < usizeMod := by unfold u64Max usizeMod at *; omega
  have hfree_mod : Nat.land (u64Max - cur) vm < usizeMod := Nat.lt_of_le_of_lt Nat.and_le_left hnot_mod
  have hbit_le : trailingZerosFrom (Nat.land (u64Max - cur) vm) 64 ≤ 64 := trailingZeros_le _ 64
  have hbit_mod : trailingZerosFrom (Nat.land (u64Max - cur) vm) 64 < usizeMod := by unfold usizeMod; omega
  have hw64 : (wi * 64) % usizeMod < usizeMod := Nat.mod_lt _ (by decide)
  have hslot_mod : ((wi * 64) % usizeMod + trailingZerosFrom (Nat.land (u64Max - cur) vm) 64) % usizeMod < usizeMod :=
    Nat.mod_lt _ (by decide)
  have hcast : evalIntToIntCast
      (.scalar ⟨.i32, false, BitVec.ofNat 128 (trailingZerosFrom (Nat.land (u64Max - cur) vm) 64)⟩)
      (.int .isize false) = .ok (usz (trailingZerosFrom (Nat.land (u64Max - cur) vm) 64)) := by
    unfold usz
    rw [evalIntToIntCast_unsigned, toNat hbit_mod,
      nmod (show trailingZerosFrom (Nat.land (u64Max - cur) vm) 64 < intWidthModulus .i32 by
        have : intWidthModulus .i32 = 2 ^ 32 := rfl; omega),
      show intWidthModulus .isize = usizeMod from rfl,
      nmod hbit_mod]
  -- bb4
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write hc3 rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (unNot rfl (not_u64_eval hcur)) (write (validU64 hnot_mod) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl ?_)
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (validU64 hvm_mod) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (bitAnd_eval hnot_mod hvm_mod))
    (write (validU64 hfree_mod) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (validU64 hfree_mod) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
    rfl rfl rfl rfl rfl rfl rfl rfl (trailingZerosCall _ hfree_mod)
    (writeCall (write (i := 19) (validWord (w := .i32) (by
      have : intWidthModulus .i32 = 2 ^ 32 := rfl; omega)) rfl rfl))) ?_
  -- bb5
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl hcast) (write (validUsz hbit_mod) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write hc2 rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (mul64_wrap hwi)) (write (validUsz hw64) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl ?_)
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (validUsz hbit_mod) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (add_wrap hw64 hbit_mod))
    (write (validUsz hslot_mod) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl ?_)
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (validUsz hslot_mod) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))))
  exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl

private theorem acquireRun :
    ∀ q, ValidEntryArgsV2 Captured.body_0 q →
      WellFormedV2 prog q ∧
      BehaviorV2 prog q (.returned ⟨
        match q.args with
        | [.scalar cap, .scalar wi, .scalar cur] =>
            usz (wrapResult cap.bits.toNat wi.bits.toNat cur.bits.toNat)
        | _ => .unit,
        q.callerMem⟩) := by
  intro q h
  have hc : checkArgsMatchV2 q.args
      [.int .isize false, .int .isize false, .int .i64 false] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = args at hc ⊢
  match args, hc with
  | [v1, v2, v3], hc =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
    obtain ⟨cap, rfl, hcap⟩ := asWord hc.1
    obtain ⟨wi, rfl, hwi⟩ := asWord hc.2.1
    obtain ⟨cur, rfl, hcur⟩ := asWord hc.2.2
    simp only [toNat hcap, toNat hwi, toNat hcur, wrapResult]
    have hw64 : (wi * 64) % usizeMod < usizeMod := Nat.mod_lt _ (by decide)
    have hdiff : (cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod < usizeMod := Nat.mod_lt _ (by decide)
    have hvb_le : min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64 ≤ 64 := by omega
    have hvb_mod : min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64 < usizeMod := by unfold usizeMod; omega
    have hinitLoc : initLocalsLoop Captured.body_0
        [usz cap, usz wi, .scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩]
        0 Captured.body_0.locals =
        [.immediate none, .immediate (some (usz cap)), .immediate (some (usz wi)),
          .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩)),
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := rfl
    change RunsV2 prog _ (stateV2 (frameV2 0 0 0 (initLocalsLoop Captured.body_0
      [usz cap, usz wi, .scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩] 0 Captured.body_0.locals))
      cm (entryMemoryWithCaller cm))
    rw [hinitLoc]
    -- bb0
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.1 rfl rfl)) ?_
    refine runsV2_step rfl (runsV2_step rfl ?_)
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write hc.2.1 rfl rfl)) ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl (bin rfl rfl (mul64_wrap hwi)) (write (validUsz hw64) rfl rfl)) ?_
    refine runsV2_step rfl ?_
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl (bin rfl rfl (sub_wrap hcap hw64))
      (write (validUsz hdiff) rfl rfl)) ?_
    refine runsV2_step rfl (runsV2_step rfl ?_)
    refine runsV2_step (evalStepV2_coreCall_contract_ok (body := Captured.body_0)
      rfl rfl rfl rfl rfl rfl rfl rfl (cmpMinCall _ hdiff)
      (writeCall (write (i := 4) (validUsz hvb_mod) rfl rfl))) ?_
    -- bb1
    refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
    refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
      rfl rfl rfl rfl rfl (write (validUsz hvb_mod) rfl rfl)) ?_
    have hcmp := eq64_eval hvb_mod
    by_cases h64 : min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64 = 64
    · rw [decide_eq_true h64] at hcmp
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) (write rfl rfl rfl)) ?_
      refine runsV2_step rfl ?_
      -- bb2
      refine runsV2_step rfl ?_
      have hmax_lt : u64Max < usizeMod := by unfold u64Max usizeMod; omega
      have hmax_eq : (18446744073709551615 : Nat) = u64Max := by unfold u64Max; omega
      have htb_max : truncateBits .i64 (BitVec.ofNat 128 18446744073709551615) =
          BitVec.ofNat 128 u64Max := by
        rw [hmax_eq]
        exact truncateBits_of_toNat_lt (w := .i64) (ltWord hmax_lt)
      have hrhs_max : evalRvalueV2 Captured.body_0.locals
          [.immediate none, .immediate (some (usz cap)), .immediate (some (usz wi)),
            .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩)),
            .immediate (some (usz (min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64))),
            .dead, .dead, .dead, .dead, .immediate none, .immediate none, .dead,
            .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
            .dead, .dead, .dead]
          (entryMemoryWithCaller cm) (.int .i64 false)
          (.use (.constant ⟨.int .i64 false, .scalar (BitVec.ofNat 128 18446744073709551615)⟩))
          [] =
          .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 u64Max⟩,
            [.immediate none, .immediate (some (usz cap)), .immediate (some (usz wi)),
              .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 cur⟩)),
              .immediate (some (usz (min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64))),
              .dead, .dead, .dead, .dead, .immediate none, .immediate none, .dead,
              .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
              .dead, .dead, .dead],
            entryMemoryWithCaller cm) := by
        unfold evalRvalueV2 evalOperandToSlotV2 evalConstLit
        simp only [MirTy.beq, Bool.not_true, Bool.false_eq_true, ite_false,
          truncateScalar_unsigned_eq, htb_max]
        rfl
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl hrhs_max (write (validU64 hmax_lt) rfl rfl)) ?_
      refine runsV2_step rfl ?_
      dsimp only [liveUninitSlot]
      simp only [ite_eq_left h64]
      exact bb4ToEnd (cap := cap) (vb := min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64)
        hm hwi hcur hmax_lt hc.2.1 hc.2.2
    · rw [decide_eq_false h64] at hcmp
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl hcmp) (write rfl rfl rfl)) ?_
      refine runsV2_step rfl ?_
      -- bb3
      have hvb_lt64 : min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64 < 64 :=
        Nat.lt_of_le_of_ne hvb_le h64
      have hpow_mod : 2 ^ min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64 < usizeMod :=
        Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide : 1 < 2) hvb_lt64) (by decide)
      refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl rfl (write (validUsz hvb_mod) rfl rfl)) ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl (shl1_eval hvb_lt64)) (write (validU64 hpow_mod) rfl rfl)) ?_
      refine runsV2_step rfl ?_
      refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
        rfl rfl rfl rfl (bin rfl rfl (sub_wrap hpow_mod (by decide)))
        (write (validU64 (Nat.mod_lt _ (by decide))) rfl rfl)) ?_
      refine runsV2_step rfl (runsV2_step rfl ?_)
      dsimp only [liveUninitSlot]
      simp only [ite_eq_right h64]
      exact bb4ToEnd (cap := cap) (vb := min ((cap + (usizeMod - (wi * 64) % usizeMod)) % usizeMod) 64)
        hm hwi hcur (Nat.mod_lt _ (by decide)) hc.2.1 hc.2.2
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
      exact ⟨found, by decide, fun q h _ => (acquireRun q h).1⟩
    | _ + 1 => cases found
  · refine ⟨⟨Captured.body_0, rfl, ?_⟩, acquireLaws_thm⟩
    intro q h hpre
    have hbeh := (acquireRun q h).2
    have hc : checkArgsMatchV2 q.args
        [.int .isize false, .int .isize false, .int .i64 false] = true := h.2.1
    generalize q.args = args at hc hpre hbeh ⊢
    match args, hc, hpre with
    | [v1, v2, v3], hc, hpre =>
      simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at hc
      obtain ⟨cap, rfl, hcap⟩ := asWord hc.1
      obtain ⟨wi, rfl, hwi⟩ := asWord hc.2.1
      obtain ⟨cur, rfl, hcur⟩ := asWord hc.2.2
      simp only [validArgs, toNat hcap, toNat hwi, toNat hcur] at hpre
      simp only [expectedResult, toNat hcap, toNat hwi, toNat hcur] at hbeh ⊢
      rw [wrapResult_eq_model hcap hpre.1 hpre.2] at hbeh
      exact hbeh
    | [], hc, _ => cases hc
    | [_], hc, _ => simp [checkArgsMatchV2] at hc
    | [_, _], hc, _ => simp [checkArgsMatchV2] at hc
    | _ :: _ :: _ :: _ :: _, hc, _ => simp [checkArgsMatchV2] at hc

end Proof
