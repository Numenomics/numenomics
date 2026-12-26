module
prelude
public import Expected
import Init.Omega
import Init.ByCases
import Init.Data.BitVec.Lemmas
import Init.Data.Nat.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.Reflection
import Anneal.MirSymExec
import Anneal.InitLemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirTotal Anneal.MirSymExec Spec
set_option maxHeartbeats 2000000
set_option maxRecDepth 4096

/-! ### Scalar helpers (`u32` and signed `i64`) -/

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h
private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)
private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)

private theorem u32Mod_lt_128 : u32Mod < 2 ^ 128 := by unfold u32Mod; decide
private theorem i64Mod_lt_128 : i64Mod < 2 ^ 128 := by unfold i64Mod; decide
private theorem u32Mod_eq : intWidthModulus .i32 = u32Mod := rfl
private theorem i64Mod_eq : intWidthModulus .i64 = i64Mod := rfl

private theorem toNat32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h u32Mod_lt_128)

private theorem toNat64 {n : Nat} (h : n < i64Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h i64Mod_lt_128)

private theorem ltMod32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  rw [toNat32 h, u32Mod_eq]; exact h

private theorem ltMod64 {n : Nat} (h : n < i64Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h, i64Mod_eq]; exact h

private theorem checkVal_u32 {n : Nat} (h : n < u32Mod) :
    checkVal (u32Word n) (.int .i32 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod32 h)⟩

private theorem checkVal_i64 {n : Nat} (h : n < i64Mod) :
    checkVal (i64Word n) (.int .i64 true) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod64 h)⟩

private theorem asU32 {v : Val} (h : checkVal v (.int .i32 false) = true) :
    ∃ n, v = u32Word n ∧ n < u32Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, u32Mod_eq]
    exact Nat.mod_lt _ (by unfold u32Mod; decide)

private theorem asI64 {v : Val} (h : checkVal v (.int .i64 true) = true) :
    ∃ n, v = i64Word n ∧ n < i64Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [i64Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, i64Mod_eq]
    exact Nat.mod_lt _ (by unfold i64Mod; decide)

private theorem decode_u32 {n : Nat} (h : n < u32Mod) :
    decodeScalar ⟨.i32, false, BitVec.ofNat 128 n⟩ = Int.ofNat n := by
  rw [decodeScalar_unsigned_of_lt (ltMod32 h), toNat32 h]

/-! ### `Int.ofNat` ordering helpers -/

private theorem int_subNatNat_of_le (N k : Nat) (h : k ≤ N) :
    Int.subNatNat N k = Int.ofNat (N - k) := by
  unfold Int.subNatNat
  rw [Nat.sub_eq_zero_of_le h]

private theorem int_subNatNat_of_lt (a N : Nat) (h : a < N) :
    Int.subNatNat a N = Int.negSucc (N - a - 1) := by
  unfold Int.subNatNat
  have hPos : 0 < N - a := Nat.sub_pos_of_lt h
  cases hSub : N - a with
  | zero => rw [hSub] at hPos; nomatch hPos
  | succ _ => rfl

private theorem int_ofNat_sub_eq_subNatNat (a b : Nat) :
    Int.ofNat a - Int.ofNat b = Int.subNatNat a b := by
  cases b with
  | zero =>
    unfold Int.subNatNat
    rw [Nat.zero_sub a, Nat.sub_zero]
    change Int.ofNat (a + 0) = Int.ofNat a
    rw [Nat.add_zero]
  | succ _ => rfl

private theorem int_ofNat_le_iff (a b : Nat) : (Int.ofNat a ≤ Int.ofNat b) ↔ a ≤ b := by
  refine ⟨fun hLe => ?_, fun hLe => by
    change Int.NonNeg _
    rw [int_ofNat_sub_eq_subNatNat, int_subNatNat_of_le b a hLe]
    exact Int.NonNeg.mk _⟩
  have hN : Int.NonNeg (Int.ofNat b - Int.ofNat a) := hLe
  cases Nat.lt_or_ge b a with
  | inr hGe => exact hGe
  | inl hLt =>
    rw [int_ofNat_sub_eq_subNatNat, int_subNatNat_of_lt b a hLt] at hN
    nomatch hN

private theorem int_ofNat_lt_iff (a b : Nat) : (Int.ofNat a < Int.ofNat b) ↔ a < b :=
  int_ofNat_le_iff (Nat.succ a) b

private theorem decode_i64 {n : Nat} (h : n < i64Mod) :
    decodeScalar ⟨.i64, true, BitVec.ofNat 128 n⟩ = toI64 n := by
  unfold decodeScalar
  dsimp only
  rw [if_true, truncateBits_of_toNat_lt (ltMod64 h)]
  unfold signExtendBits toI64 i64Sign i64Mod
  rw [show IntWidth.bitWidth .i64 = 64 from rfl]
  change bvToInt (bvSignExtend 128 (bvExtractLsb 63 0 (BitVec.ofNat 128 n))) =
    if n < 2 ^ 63 then (n : Int) else (n : Int) - (2 ^ 64 : Int)
  have h128 : n < 2 ^ 128 := Nat.lt_trans h i64Mod_lt_128
  have hlow : (bvExtractLsb 63 0 (BitVec.ofNat 128 n)).toNat = n := by
    unfold bvExtractLsb
    change (BitVec.extractLsb' 0 (63 - 0 + 1) (BitVec.ofNat 128 n)).toNat = n
    rw [show 63 - 0 + 1 = 64 from rfl]
    change (((BitVec.ofNat 128 n).toNat >>> 0) % 2 ^ 64) = n
    rw [Nat.shiftRight_zero, toNat64 h]
    exact Nat.mod_eq_of_lt h
  have hbi : bvToInt (bvExtractLsb 63 0 (BitVec.ofNat 128 n)) =
      if n < 2 ^ 63 then (n : Int) else (n : Int) - (2 ^ 64 : Int) := by
    unfold bvToInt
    rw [hlow]
    by_cases hs : n < 2 ^ 63
    · rw [ite_eq_left hs, ite_eq_left (by omega : 2 * n < 2 ^ 64)]; rfl
    · rw [ite_eq_right hs, ite_eq_right (by omega : ¬ (2 * n < 2 ^ 64))]; rfl
  unfold bvSignExtend
  rw [hbi]
  unfold bvToInt bvOfInt
  by_cases hs : n < 2 ^ 63
  · rw [ite_eq_left hs]
    have hem : intEmod (Int.ofNat n) (Int.ofNat (2 ^ 128)) = Int.ofNat n := by
      unfold intEmod
      dsimp only
      exact congrArg Int.ofNat (Nat.mod_eq_of_lt h128)
    have htn2 : (BitVec.ofNat 128 (intEmod (Int.ofNat n) (Int.ofNat (2 ^ 128))).toNat).toNat = n := by
      rw [hem]
      exact Nat.mod_eq_of_lt h128
    change (if 2 * (BitVec.ofNat 128 (intEmod (Int.ofNat n) (Int.ofNat (2 ^ 128))).toNat).toNat < 2 ^ 128
      then Int.ofNat (BitVec.ofNat 128 (intEmod (Int.ofNat n) (Int.ofNat (2 ^ 128))).toNat).toNat
      else _) = (n : Int)
    rw [htn2, ite_eq_left (Nat.lt_trans (Nat.mul_lt_mul_of_pos_left hs (by decide : 0 < 2)) (by decide : 2 * 2 ^ 63 < 2 ^ 128))]; rfl
  · rw [ite_eq_right hs]
    have hge63 : 2 ^ 63 ≤ n := Nat.le_of_not_lt hs
    have hlt64 : n < 2 ^ 64 := h
    have hM : 2 ^ 64 < 2 ^ 128 := by decide
    have hem : intEmod ((n : Int) - (2 ^ 64 : Int)) (Int.ofNat (2 ^ 128)) =
        Int.ofNat (2 ^ 128 - (2 ^ 64 - n)) := by
      unfold intEmod
      have hk : 2 ^ 64 - n = (2 ^ 64 - n - 1).succ := by omega
      have hsub : (n : Int) - (2 ^ 64 : Int) = Int.negSucc (2 ^ 64 - n - 1) := by omega
      rw [hsub]
      dsimp only
      have hmod : Nat.mod (2 ^ 64 - n - 1) (2 ^ 128) = 2 ^ 64 - n - 1 :=
        Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (by omega : 2 ^ 64 - n - 1 ≤ 2 ^ 64) hM)
      rw [show (Int.ofNat (2 ^ 128)).natAbs = 2 ^ 128 from rfl, hmod, ← hk]
      exact int_subNatNat_of_le (2 ^ 128) (2 ^ 64 - n) (Nat.le_trans (Nat.sub_le _ _) (Nat.le_of_lt hM))
    have hres_lt : 2 ^ 128 - (2 ^ 64 - n) < 2 ^ 128 := Nat.sub_lt (by decide) (by omega)
    have htn2 : (BitVec.ofNat 128 (intEmod ((n : Int) - (2 ^ 64 : Int)) (Int.ofNat (2 ^ 128))).toNat).toNat =
        2 ^ 128 - (2 ^ 64 - n) := by
      rw [hem]
      exact Nat.mod_eq_of_lt hres_lt
    change (if 2 * (BitVec.ofNat 128 (intEmod ((n : Int) - (2 ^ 64 : Int)) (Int.ofNat (2 ^ 128))).toNat).toNat < 2 ^ 128
      then _
      else Int.ofNat (BitVec.ofNat 128 (intEmod ((n : Int) - (2 ^ 64 : Int)) (Int.ofNat (2 ^ 128))).toNat).toNat -
           Int.ofNat (2 ^ 128)) = (n : Int) - (2 ^ 64 : Int)
    have hbig : ¬ (2 * (2 ^ 128 - (2 ^ 64 - n)) < 2 ^ 128) := by
      have hsub_le : 2 ^ 64 - n ≤ 2 ^ 63 := by omega
      have hlo : 2 ^ 128 - 2 ^ 63 ≤ 2 ^ 128 - (2 ^ 64 - n) := Nat.sub_le_sub_left hsub_le _
      have h2lo : 2 ^ 128 ≤ 2 * (2 ^ 128 - 2 ^ 63) := by decide
      exact Nat.not_lt_of_ge (Nat.le_trans h2lo (Nat.mul_le_mul_left 2 hlo))
    rw [htn2, ite_eq_right hbig]
    change ((2 ^ 128 - (2 ^ 64 - n) : Nat) : Int) - ((2 ^ 128 : Nat) : Int) = (n : Int) - (2 ^ 64 : Int)
    have hle1 : 2 ^ 64 - n ≤ 2 ^ 128 := Nat.le_trans (Nat.sub_le _ _) (Nat.le_of_lt hM)
    rw [Int.ofNat_sub hle1, Int.ofNat_sub (Nat.le_of_lt hlt64)]
    have hcancel : ∀ (a b c : Int), (c - (b - a)) - c = a - b := fun a b c => by omega
    exact hcancel (n : Int) (2 ^ 64 : Int) (2 ^ 128 : Int)

/-! ### `evalBinOp` lemmas -/

private theorem u32_cmp_gt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .gt (u32Word a) (u32Word b) = .ok (.bool (decide (b < a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  by_cases h : b < a
  · rw [decide_eq_true ((int_ofNat_lt_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff b a).1 h')), decide_eq_false h]

private theorem u32_cmp_lt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .lt (u32Word a) (u32Word b) = .ok (.bool (decide (a < b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : a < b
  · rw [decide_eq_true ((int_ofNat_lt_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_eq {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .eq (u32Word a) (u32Word b) = .ok (.bool (decide (a = b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : a = b
  · subst h; rw [int_beq_self_eq_true, decide_eq_true rfl]
  · rw [decide_eq_false h]
    cases he : (Int.ofNat a == Int.ofNat b) with
    | false => rfl
    | true => exact False.elim (h (Int.ofNat.inj (int_beq_iff_eq.mp he)))

private theorem u32_cmp_ne {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .ne (u32Word a) (u32Word b) = .ok (.bool (decide (a ≠ b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change (!(Int.ofNat a == Int.ofNat b)) = decide (a ≠ b)
  by_cases h : a = b
  · subst h; rw [int_beq_self_eq_true, decide_eq_false (by intro hn; exact hn rfl)]; rfl
  · rw [decide_eq_true h]
    cases he : (Int.ofNat a == Int.ofNat b) with
    | false => rfl
    | true => exact False.elim (h (Int.ofNat.inj (int_beq_iff_eq.mp he)))

private theorem u32_cmp_ge {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .ge (u32Word a) (u32Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.2, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

private theorem i64_cmp_gt {a b : Nat} (ha : a < i64Mod) (hb : b < i64Mod) :
    evalBinOp .gt (i64Word a) (i64Word b) = .ok (.bool (decide (toI64 b < toI64 a))) := by
  unfold i64Word
  rw [(evalBinOp_cmp_eq .i64 true _ _).2.2.2.2.1, decode_i64 ha, decode_i64 hb]

private theorem u32_div {a d : Nat} (ha : a < u32Mod) (hd : d < u32Mod) (hd0 : 0 < d) :
    evalBinOp .div (u32Word a) (u32Word d) = .ok (u32Word (a / d)) := by
  change evalArithOp .div .i32 false
    (decodeScalar ⟨.i32, false, BitVec.ofNat 128 a⟩)
    (decodeScalar ⟨.i32, false, BitVec.ofNat 128 d⟩) = _
  rw [decode_u32 ha, decode_u32 hd]
  have hlt : a / d < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self a d) ha
  have hb : bvOfInt 128 (Int.ofNat (a / d)) = BitVec.ofNat 128 (a / d) := by
    change BitVec.ofNat 128 (Nat.mod (a / d) (2 ^ 128)) = _
    rw [nmod (Nat.lt_trans hlt u32Mod_lt_128)]
  have hnz : (Int.ofNat d == (0 : Int)) = false := by
    cases h : (Int.ofNat d == (0 : Int)) with
    | false => rfl
    | true =>
      have hd_eq : d = 0 := Int.ofNat.inj (int_beq_iff_eq.mp h)
      exact False.elim (by rw [hd_eq] at hd0; cases hd0)
  dsimp only [evalArithOp]
  simp only [BinOp.isUnchecked, BinOp.isOverflowing, Bool.and_false, Bool.false_and,
    hnz, Bool.false_eq_true, ite_false,
    show intTdiv (Int.ofNat a) (Int.ofNat d) = Int.ofNat (a / d) from rfl,
    truncateScalar_unsigned_eq, hb,
    truncateBits_of_toNat_lt (w := .i32) (ltMod32 hlt)]
  <;> rfl

private theorem u32_add {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) (hfit : a + b < u32Mod) :
    evalBinOp .add (u32Word a) (u32Word b) = .ok (u32Word (a + b)) := by
  unfold u32Word
  rw [evalBinOp_add_unsigned_eq .i32 (ltMod32 ha) (ltMod32 hb)]
  rw [toNat32 ha, toNat32 hb, nmod (show a + b < intWidthModulus .i32 from hfit)]

private theorem u32_sub {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) (hle : b ≤ a) :
    evalBinOp .sub (u32Word a) (u32Word b) = .ok (u32Word (a - b)) := by
  unfold u32Word
  rw [evalBinOp_sub_unsigned_eq .i32 (ltMod32 ha) (ltMod32 hb)]
  rw [toNat32 ha, toNat32 hb, u32Mod_eq]
  have hSum : a + (u32Mod - b) = (a - b) + u32Mod := by omega
  have hSubLt : a - b < u32Mod := by omega
  have hMod : Nat.mod ((a - b) + u32Mod) u32Mod = a - b := by
    change ((a - b) + u32Mod) % u32Mod = a - b
    rw [Nat.add_mod_right, Nat.mod_eq_of_lt hSubLt]
  rw [hSum, hMod]

private theorem u32_mul {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) (hfit : a * b < u32Mod) :
    evalBinOp .mul (u32Word a) (u32Word b) = .ok (u32Word (a * b)) := by
  unfold u32Word
  rw [evalBinOp_mul_unsigned_eq .i32 (ltMod32 ha) (ltMod32 hb)]
  rw [toNat32 ha, toNat32 hb, nmod (show a * b < intWidthModulus .i32 from hfit)]

/-! ### Reusable step helpers for Profile v1 `Executes` -/

private theorem body_ok {defId : Nat} {body : Body} {f : List Val → Val}
    (hBody : Trusted.MirSemantics.getElem? Captured.program.bodies defId = some body)
    (hAdm : BodyStaticAdmitted Captured.program body = true)
    (hNoCall : bodyHasAnyCall body = false)
    (hRun : ∀ args, ValidEntryArgs body args →
      Executes body (mkState 0 0 (initLocalsLoop body args 0 body.locals)) (f args)) :
    (∀ args, ValidEntryArgs body args →
      WellFormed (entryProgForBody Captured.program defId) { args := args }) ∧
    Spec.returns Captured.program defId f := by
  have hAll : ∀ args, ValidEntryArgs body args →
      WellFormed (entryProgForBody Captured.program defId) { args := args } ∧
      Behavior (entryProgForBody Captured.program defId) { args := args }
        (.returned ⟨f args, ⟨[]⟩⟩) := by
    intro args hValid
    let ⟨fuel, hRuns⟩ := executes_iff_wpState.mp (hRun args hValid)
    have hExecProg :
        execProg (entryProgForBody Captured.program defId) fuel { args := args }
          (fun outcome => outcome = .returned ⟨f args, ⟨[]⟩⟩) := by
      unfold execProg
      rw [initState_entryProgForBody hBody hAdm hValid]
      exact execOutcomeState_entryProg_of_noFault hBody
        (isSingleFrame0_mkState 0 0 _) hRuns hNoCall
    have h := spec_and_behavior_of_wp_eq (wpProg_of_execProg hExecProg)
    exact ⟨h.1, h.2.1⟩
  exact ⟨fun args hv => (hAll args hv).1, ⟨body, hBody, fun args hv => (hAll args hv).2⟩⟩

private theorem exec_assign {body : Body} {blk si : Nat} {ls ls₁ ls' : List LocalSlot}
    {bb : BasicBlock} {i : Nat} {rv : Rvalue} {ty : MirTy} {rvVal : Val} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = some (.assign ⟨i, []⟩ rv))
    (hty : Trusted.MirSemantics.getElem? body.locals i = some ty)
    (heval : evalRvalue body.locals ls entryMemory ty rv = .ok (rvVal, ls₁, entryMemory))
    (hwrite : writePlace ls₁ entryMemory i ty rvVal = .ok (ls', entryMemory))
    (rest : Executes body (mkState blk (si + 1) ls') out) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only [evalStatement]
  rw [hty]; dsimp only
  rw [heval]; dsimp only
  rw [hwrite]; rfl

private theorem exec_assign_bin {body : Body} {blk si : Nat} {ls ls₁ ls₂ ls' : List LocalSlot}
    {bb : BasicBlock} {i : Nat} {ty : MirTy} {op : BinOp} {a b : Operand}
    {x y z : Val} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = some (.assign ⟨i, []⟩ (.binaryOp op a b)))
    (hty : Trusted.MirSemantics.getElem? body.locals i = some ty)
    (ha : evalPrimitiveOperand body.locals ls entryMemory a = .ok (x, ls₁, entryMemory))
    (hb : evalPrimitiveOperand body.locals ls₁ entryMemory b = .ok (y, ls₂, entryMemory))
    (hop : evalBinOp op x y = .ok z)
    (hwrite : writePlace ls₂ entryMemory i ty z = .ok (ls', entryMemory))
    (rest : Executes body (mkState blk (si + 1) ls') out) :
    Executes body (mkState blk si ls) out := by
  refine exec_assign hbb hst hty ?_ hwrite rest
  dsimp only [evalRvalue]
  rw [ha]; dsimp only
  rw [hb]; dsimp only
  rw [hop]

private theorem move_ok {tys : List MirTy} {ls ls' : List LocalSlot} {i : Nat}
    {ty : MirTy} {v : Val}
    (hty : Trusted.MirSemantics.getElem? tys i = some ty := by rfl)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate (some v)) := by rfl)
    (hset : Trusted.MirSemantics.setElem? ls i (liveUninitSlot ty) = some ls' := by rfl)
    (hr : isPrimitiveReadableTy ty = true := by rfl) :
    evalPrimitiveOperand tys ls entryMemory (.move ⟨i, []⟩) = .ok (v, ls', entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot
  simp [hty, hslot, hset, hr]

private theorem exec_storage_live {body : Body} {blk si : Nat} {ls ls' : List LocalSlot}
    {bb : BasicBlock} {i : Nat} {localTy : MirTy} {old : LocalSlot} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = some (.storageLive i))
    (hset : Trusted.MirSemantics.setElem? ls i (liveUninitSlot localTy) = some ls')
    (rest : Executes body (mkState blk (si + 1) ls') out)
    (hty : Trusted.MirSemantics.getElem? body.locals i = some localTy := by rfl)
    (hold : Trusted.MirSemantics.getElem? ls i = some old := by rfl)
    (hde : deallocateLocal entryMemory old = .ok entryMemory := by rfl) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only [evalStatement]
  rw [hty]; dsimp only
  rw [hold]; dsimp only
  rw [hset]; dsimp only
  rw [hde]; rfl

private theorem exec_storage_dead {body : Body} {blk si : Nat} {ls ls' : List LocalSlot}
    {bb : BasicBlock} {i : Nat} {old : LocalSlot} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = some (.storageDead i))
    (hset : Trusted.MirSemantics.setElem? ls i .dead = some ls')
    (rest : Executes body (mkState blk (si + 1) ls') out)
    (hnz : i.beq 0 = false := by rfl)
    (hold : Trusted.MirSemantics.getElem? ls i = some old := by rfl)
    (hde : deallocateLocal entryMemory old = .ok entryMemory := by rfl) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only [evalStatement]
  rw [hnz, if_false, hold]; dsimp only
  rw [hset]; dsimp only
  rw [hde]; rfl

private theorem exec_switch_bool {body : Body} {blk si : Nat} {ls ls' : List LocalSlot}
    {bb : BasicBlock} {discr : Operand} {fBlk tBlk : Nat} {c : Bool} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = none)
    (hlen : Nat.beq si bb.statements.length = true)
    (hterm : bb.terminator = .switchInt discr ⟨[(BitVec.ofNat 128 0, fBlk)], tBlk⟩)
    (hd : evalPrimitiveOperand body.locals ls entryMemory discr = .ok (.bool c, ls', entryMemory))
    (rest : Executes body (mkState (if c then tBlk else fBlk) 0 ls') out) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only
  rw [hlen, if_true]
  dsimp only [evalTerminator]
  rw [hterm]; dsimp only
  rw [hd]; dsimp only
  cases c <;> rfl

private theorem exec_goto {body : Body} {blk si tgt : Nat} {ls : List LocalSlot}
    {bb : BasicBlock} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = none)
    (hlen : Nat.beq si bb.statements.length = true)
    (hterm : bb.terminator = .goto tgt)
    (rest : Executes body (mkState tgt 0 ls) out) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only
  rw [hlen, if_true]
  dsimp only [evalTerminator]
  rw [hterm]; rfl

private theorem exec_assert_false {body : Body} {blk si tgt : Nat} {ls ls' : List LocalSlot}
    {bb : BasicBlock} {cond : Operand} {kind : AssertKind} {u : UnwindAction} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = none)
    (hlen : Nat.beq si bb.statements.length = true)
    (hterm : bb.terminator = .assert cond false kind tgt u)
    (hc : evalPrimitiveOperand body.locals ls entryMemory cond = .ok (.bool false, ls', entryMemory))
    (rest : Executes body (mkState tgt 0 ls') out) :
    Executes body (mkState blk si ls) out := by
  refine .next ?_ rest
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only
  rw [hlen, if_true]
  dsimp only [evalTerminator]
  rw [hterm]; dsimp only
  rw [hc]; rfl

private theorem exec_return {body : Body} {blk si : Nat} {ls : List LocalSlot}
    {bb : BasicBlock} {out : Val}
    (hbb : Trusted.MirSemantics.getElem? body.basicBlocks blk = some bb)
    (hst : Trusted.MirSemantics.getElem? bb.statements si = none)
    (hlen : Nat.beq si bb.statements.length = true)
    (hterm : bb.terminator = .return_)
    (hread : Trusted.MirSemantics.getElem? ls 0 = some (.immediate (some out)))
    (hclean : bb.cleanup = false := by rfl) :
    Executes body (mkState blk si ls) out := by
  refine .ret ?_
  dsimp only [evalStep, bodyProg, activeFrameBody, mkState]
  rw [show Trusted.MirSemantics.getElem? [body] 0 = some body from rfl]; dsimp only
  rw [hbb]; dsimp only
  rw [hst]; dsimp only
  rw [hlen, if_true]
  dsimp only [evalTerminator]
  rw [hterm]; dsimp only
  rw [hclean, if_false, hread]

private theorem wp_u32 {ls ls' : List LocalSlot} {i n : Nat}
    {prev : Option Val} (hn : n < u32Mod)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (u32Word n))) = some ls') :
    writePlace ls entryMemory i (.int .i32 false) (u32Word n) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [checkVal_u32 hn, hslot, hset]; rfl

private theorem wp_i64 {ls ls' : List LocalSlot} {i n : Nat}
    {prev : Option Val} (hn : n < i64Mod)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (i64Word n))) = some ls') :
    writePlace ls entryMemory i (.int .i64 true) (i64Word n) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [checkVal_i64 hn, hslot, hset]; rfl

private theorem wp_bool {ls ls' : List LocalSlot} {i : Nat}
    {b : Bool} {prev : Option Val}
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (.bool b))) = some ls') :
    writePlace ls entryMemory i .bool (.bool b) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [show checkVal (.bool b) .bool = true from rfl, hslot, hset]; rfl

private theorem const_u32_ok (n : Nat) (hn : n < u32Mod) {tys : List MirTy} {ls : List LocalSlot} :
    evalPrimitiveOperand tys ls entryMemory (.constant ⟨.int .i32 false, .scalar (BitVec.ofNat 128 n)⟩) =
      .ok (u32Word n, ls, entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot evalConstLit u32Word
  dsimp only
  rw [truncateBits_of_toNat_lt (ltMod32 hn)]
  simp [isPrimitiveReadableTy]

private theorem const_i64_ok (n : Nat) (hn : n < i64Mod) {tys : List MirTy} {ls : List LocalSlot} :
    evalPrimitiveOperand tys ls entryMemory (.constant ⟨.int .i64 true, .scalar (BitVec.ofNat 128 n)⟩) =
      .ok (i64Word n, ls, entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot evalConstLit i64Word
  dsimp only
  rw [truncateBits_of_toNat_lt (ltMod64 hn)]
  simp [isPrimitiveReadableTy]

/-! ### Body 0: `v06_effective_halving_cap` -/

private theorem exec_body_0 (req late uneven : Nat)
    (hreq : req < u32Mod) (hlate : late < u32Mod) (huneven : uneven < u32Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0
        [u32Word req, u32Word late, u32Word uneven] 0 Captured.body_0.locals))
      (u32Word (halvingCap req late uneven)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h3 : 3 < u32Mod := by unfold u32Mod; decide
  have h4 : 4 < u32Mod := by unfold u32Mod; decide
  have h5 : 5 < u32Mod := by unfold u32Mod; decide
  have htail : ∀ (ceil : Nat) (hc : ceil < u32Mod),
      Executes Captured.body_0
        (mkState 6 0 [
          .immediate none, .immediate (some (u32Word req)),
          .immediate (some (u32Word late)), .immediate (some (u32Word uneven)),
          .immediate (some (u32Word ceil)), .immediate none,
          .dead, .dead, .dead, .dead, .dead, .dead])
        (u32Word (if req < ceil then req else ceil)) := by
    intro ceil hc
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hreq rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hreq hc) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hrc : req < ceil
    · rw [ite_eq_left hrc, decide_eq_true hrc, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hreq rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
    · rw [ite_eq_right hrc, decide_eq_false hrc, ite_eq_right (by decide : ¬ false = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
  have hinit0 : initLocalsLoop Captured.body_0 [u32Word req, u32Word late, u32Word uneven] 0 Captured.body_0.locals =
      [.immediate none, .immediate (some (u32Word req)),
       .immediate (some (u32Word late)), .immediate (some (u32Word uneven)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit0]
  -- Block 0
  refine .next rfl ?_
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hlate rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_gt hlate h0) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold halvingCap
  by_cases hl : 0 < late
  · rw [ite_eq_left hl, decide_eq_true hl, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl (const_u32_ok 5 h5 (tys := Captured.body_0.locals)) (wp_u32 h5 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact htail 5 h5
  · rw [ite_eq_right hl, decide_eq_false hl, ite_eq_right (by decide : ¬ false = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 huneven rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_ne huneven h0) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hu : uneven ≠ 0
    · rw [decide_eq_true hu, ite_eq_left (rfl : true = true),
        ite_eq_left (show (uneven != 0) = true by simp [hu])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 4 h4 (tys := Captured.body_0.locals)) (wp_u32 h4 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact htail 4 h4
    · have hu0 : uneven = 0 := by omega
      rw [decide_eq_false hu, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (show ¬ ((uneven != 0) = true) by simp [hu0])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 3 h3 (tys := Captured.body_0.locals)) (wp_u32 h3 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact htail 3 h3

/-! ### Body 1: `v06_dplr_rank_budget` -/

private theorem exec_body_1 (dim ns mr : Nat)
    (hdim : dim < u32Mod) (hns : ns < u32Mod) (hmr : mr < u32Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1
        [u32Word dim, u32Word ns, u32Word mr] 0 Captured.body_1.locals))
      (u32Word (dplrRank dim ns mr)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h2 : 2 < u32Mod := by unfold u32Mod; decide
  have h4 : 4 < u32Mod := by unfold u32Mod; decide
  have h8 : 8 < u32Mod := by unfold u32Mod; decide
  have h32 : 32 < u32Mod := by unfold u32Mod; decide
  have hzero : ∀ (l4 l6 l8 : LocalSlot),
      deallocateLocal entryMemory l4 = .ok entryMemory →
      deallocateLocal entryMemory l6 = .ok entryMemory →
      deallocateLocal entryMemory l8 = .ok entryMemory →
      Executes Captured.body_1
        (mkState 6 0 [
          .immediate none, .immediate (some (u32Word dim)),
          .immediate (some (u32Word ns)), .immediate (some (u32Word mr)),
          l4, .dead, l6, .dead, l8, .dead,
          .dead, .dead, .immediate none, .dead, .dead, .immediate none, .dead, .dead,
          .dead, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l4 l6 l8 hd4 hd6 hd8
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0 (tys := Captured.body_1.locals)) (wp_u32 h0 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd8) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd6) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd4) ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit1 : initLocalsLoop Captured.body_1 [u32Word dim, u32Word ns, u32Word mr] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u32Word dim)),
       .immediate (some (u32Word ns)), .immediate (some (u32Word mr)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .immediate none,
       .dead, .dead, .immediate none, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      Captured.body_1_blocks_c0, Captured.body_1_blocks_c1,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit1]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hdim rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 4 h4) (u32_cmp_lt hdim h4) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold dplrRank
  by_cases hd : dim < 4
  · rw [decide_eq_true hd, ite_eq_left (rfl : true = true), ite_eq_left (by simp)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hzero (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false hd, ite_eq_right (by decide : ¬ false = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hns rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 32 h32) (u32_cmp_lt hns h32) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hn : ns < 32
    · rw [decide_eq_true hn, ite_eq_left (rfl : true = true), ite_eq_left (by simp)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hzero (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false hn, ite_eq_right (by decide : ¬ false = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hmr rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hmr h0) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hm : mr = 0
      · rw [decide_eq_true hm, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hm])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hzero (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false hm, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [hd, hn, hm])]
        have hdc : dim / 2 < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hdim
        have hsc : ns / 8 < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hns
        -- Block 7: div by 2
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hdim rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl (const_u32_ok 2 h2) (const_u32_ok 0 h0)
          (u32_cmp_eq h2 h0) (wp_bool rfl rfl) ?_
        refine exec_assert_false rfl rfl rfl rfl move_ok ?_
        -- Block 8: dim / 2, assert div by 8
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 2 h2)
          (u32_div hdim h2 (by decide)) (wp_u32 hdc rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hns rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl (const_u32_ok 8 h8) (const_u32_ok 0 h0)
          (u32_cmp_eq h8 h0) (wp_bool rfl rfl) ?_
        refine exec_assert_false rfl rfl rfl rfl move_ok ?_
        -- Block 9: ns / 8, compare dim_cap < sample_cap
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 8 h8)
          (u32_div hns h8 (by decide)) (wp_u32 hsc rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hdc rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hsc rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hdc hsc) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        have htail : ∀ (cap : Nat) (hcap : cap < u32Mod),
            Executes Captured.body_1
              (mkState 12 0 [
                .immediate none, .immediate (some (u32Word dim)),
                .immediate (some (u32Word ns)), .immediate (some (u32Word mr)),
                .immediate none, .dead,
                .immediate none, .dead,
                .immediate none, .dead,
                .immediate (some (u32Word (dim / 2))), .dead,
                .immediate none,
                .immediate (some (u32Word (ns / 8))), .dead,
                .immediate none,
                .immediate (some (u32Word cap)), .immediate none,
                .dead, .dead, .dead, .dead, .dead])
              (u32Word (min mr cap)) := by
          intro cap hcap
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hmr rfl rfl) ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hcap rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hmr hcap) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases hmc : mr < cap
          · rw [decide_eq_true hmc, ite_eq_left (rfl : true = true), show min mr cap = mr by omega]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hmr rfl rfl) ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl
          · rw [decide_eq_false hmc, ite_eq_right (by decide : ¬ false = true), show min mr cap = cap by omega]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hcap rfl rfl) ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl
        by_cases hds : dim / 2 < ns / 8
        · rw [decide_eq_true hds, ite_eq_left (rfl : true = true), show min (dim / 2) (ns / 8) = dim / 2 by omega]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hdc rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact htail (dim / 2) hdc
        · rw [decide_eq_false hds, ite_eq_right (by decide : ¬ false = true), show min (dim / 2) (ns / 8) = ns / 8 by omega]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hsc rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact htail (ns / 8) hsc

/-! ### Body 2: `v06_warmup_stage_end` -/

private theorem exec_body_2 (n s : Nat) (hn : n < u32Mod) (hs : s < u32Mod) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u32Word n, u32Word s] 0 Captured.body_2.locals))
      (u32Word (warmupStageEnd n s)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h1 : 1 < u32Mod := by unfold u32Mod; decide
  have h2 : 2 < u32Mod := by unfold u32Mod; decide
  have h4 : 4 < u32Mod := by unfold u32Mod; decide
  have h8 : 8 < u32Mod := by unfold u32Mod; decide
  have hq : n / 8 < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hn
  have hq2 : n / 8 + n / 8 < u32Mod := by unfold u32Mod at *; omega
  have hq3 : n / 8 + n / 8 + n / 8 < u32Mod := by unfold u32Mod at *; omega
  have h4d : n / 4 < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hn
  have hsub_le : n / 4 ≤ n := Nat.div_le_self _ _
  have hsub_lt : n - n / 4 < u32Mod := by omega
  have hinit2 : initLocalsLoop Captured.body_2 [u32Word n, u32Word s] 0 Captured.body_2.locals =
      [.immediate none, .immediate (some (u32Word n)),
       .immediate (some (u32Word s)),
       .dead, .dead, .dead, .immediate none, .dead, .dead, .dead, .dead, .immediate none,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .immediate none] := by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit2]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hs h0) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold warmupStageEnd
  by_cases hs0 : s = 0
  · rw [decide_eq_true hs0, ite_eq_left (rfl : true = true),
      ite_eq_left (show (s == 0) = true by simp [hs0])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl (const_u32_ok 8 h8) (const_u32_ok 0 h0)
      (u32_cmp_eq h8 h0) (wp_bool rfl rfl) ?_
    refine exec_assert_false rfl rfl rfl rfl move_ok ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 8 h8)
      (u32_div hn h8 (by decide)) (wp_u32 hq rfl rfl) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  · rw [decide_eq_false hs0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (show ¬ ((s == 0) = true) by simp [hs0])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hs h1) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hs1 : s = 1
    · rw [decide_eq_true hs1, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hs1])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl (const_u32_ok 8 h8) (const_u32_ok 0 h0)
        (u32_cmp_eq h8 h0) (wp_bool rfl rfl) ?_
      refine exec_assert_false rfl rfl rfl rfl move_ok ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 8 h8)
        (u32_div hn h8 (by decide)) (wp_u32 hq rfl rfl) ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hq rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hq rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_add hq hq hq2) (wp_u32 hq2 rfl rfl) ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hq rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_add hq2 hq hq3) (wp_u32 hq3 rfl rfl) ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
    · rw [decide_eq_false hs1, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [hs1])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 2 h2) (u32_cmp_eq hs h2) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hs2 : s = 2
      · rw [decide_eq_true hs2, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hs2])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl (const_u32_ok 4 h4) (const_u32_ok 0 h0)
          (u32_cmp_eq h4 h0) (wp_bool rfl rfl) ?_
        refine exec_assert_false rfl rfl rfl rfl move_ok ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 4 h4)
          (u32_div hn h4 (by decide)) (wp_u32 h4d rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_sub hn h4d hsub_le) (wp_u32 hsub_lt rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hs2, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [hs2])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl

/-! ### Body 3: `v06_basin_elbo_dominates` -/

private theorem exec_body_3 (gap thr h : Nat)
    (hgap : gap < i64Mod) (hthr : thr < i64Mod) (hh : h < u32Mod) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3
        [i64Word gap, i64Word thr, u32Word h] 0 Captured.body_3.locals))
      (u32Word (basinElboDominates gap thr h)) := by
  have h0_32 : 0 < u32Mod := by unfold u32Mod; decide
  have h1_32 : 1 < u32Mod := by unfold u32Mod; decide
  have h0_64 : 0 < i64Mod := by unfold i64Mod; decide
  have htoI64_0 : toI64 0 = 0 := by unfold toI64 i64Sign; decide
  have hret0 : ∀ (l6 l8 : LocalSlot),
      deallocateLocal entryMemory l6 = .ok entryMemory →
      deallocateLocal entryMemory l8 = .ok entryMemory →
      Executes Captured.body_3
        (mkState 7 0 [
          .immediate none, .immediate (some (i64Word gap)),
          .immediate (some (i64Word thr)), .immediate (some (u32Word h)),
          .immediate none, .dead, l6, .dead, l8, .dead, .dead])
        (u32Word 0) := by
    intro l6 l8 hde6 hde8
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_3.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hde8) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hde6) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit3 : initLocalsLoop Captured.body_3 [i64Word gap, i64Word thr, u32Word h] 0 Captured.body_3.locals =
      [.immediate none, .immediate (some (i64Word gap)),
       .immediate (some (i64Word thr)), .immediate (some (u32Word h)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_3, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit3]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_ne hh h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold basinElboDominates
  by_cases hnz : h ≠ 0
  · rw [decide_eq_true hnz, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_i64 hthr rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_i64_ok 0 h0_64) (i64_cmp_gt hthr h0_64) (wp_bool rfl rfl) ?_
    rw [htoI64_0]
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases htp : 0 < toI64 thr
    · rw [decide_eq_true htp, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_i64 hgap rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_i64 hthr rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (i64_cmp_gt hgap hthr) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hgt : toI64 thr < toI64 gap
      · rw [decide_eq_true hgt, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hnz, htp, hgt])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_3.locals)) (wp_u32 h1_32 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hgt, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [hgt])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) rfl rfl
    · rw [decide_eq_false htp, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [htp])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead rfl rfl
  · rw [decide_eq_false hnz, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [show h = 0 by omega])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead rfl rfl

/-! ### Body 4: `v06_divergences_escalate` -/

private theorem exec_body_4 (d t : Nat) (hd : d < u32Mod) (ht : t < u32Mod) :
    Executes Captured.body_4
      (mkState 0 0 (initLocalsLoop Captured.body_4
        [u32Word d, u32Word t] 0 Captured.body_4.locals))
      (u32Word (divergencesEscalate d t)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h1 : 1 < u32Mod := by unfold u32Mod; decide
  have h3 : 3 < u32Mod := by unfold u32Mod; decide
  have h100 : 100 < u32Mod := by unfold u32Mod; decide
  have hinit4 : initLocalsLoop Captured.body_4 [u32Word d, u32Word t] 0 Captured.body_4.locals =
      [.immediate none, .immediate (some (u32Word d)), .immediate (some (u32Word t)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_4, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit4]
  -- Block 0: `divergences >= 3`
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 3 h3) (u32_cmp_ge hd h3) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold divergencesEscalate
  by_cases hge : 3 ≤ d
  · rw [decide_eq_true hge, ite_eq_left (rfl : true = true), ite_eq_left (by simp)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl (const_u32_ok 1 h1 (tys := Captured.body_4.locals)) (wp_u32 h1 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  · rw [decide_eq_false hge, ite_eq_right (by decide : ¬ false = true)]
    -- Block 2: `divergences > 0`
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_gt hd h0) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hpos : 0 < d
    · rw [decide_eq_true hpos, ite_eq_left (rfl : true = true)]
      -- Block 3: here `d < 3`, so `d * 100` cannot overflow
      have hmul : d * 100 < u32Mod := by unfold u32Mod; omega
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 100 h100)
        (u32_mul hd h100 hmul) (wp_u32 hmul rfl rfl) ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ge hmul ht) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hrate : t ≤ d * 100
      · rw [decide_eq_true hrate, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hpos, hrate])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 1 h1 (tys := Captured.body_4.locals)) (wp_u32 h1 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hrate, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [hge, hrate])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 0 h0 (tys := Captured.body_4.locals)) (wp_u32 h0 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
    · rw [decide_eq_false hpos, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hge, hpos])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 0 h0 (tys := Captured.body_4.locals)) (wp_u32 h0 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl

/-! ### Body 5: `v06_early_warmup_exit` -/

private theorem exec_body_5 (ms ea nes nfa rc ld : Nat)
    (hms : ms < u32Mod) (hea : ea < u32Mod) (hnes : nes < u32Mod)
    (hnfa : nfa < u32Mod) (hrc : rc < u32Mod) (hld : ld < u32Mod) :
    Executes Captured.body_5
      (mkState 0 0 (initLocalsLoop Captured.body_5
        [u32Word ms, u32Word ea, u32Word nes, u32Word nfa, u32Word rc, u32Word ld]
        0 Captured.body_5.locals))
      (u32Word (earlyWarmupExit ms ea nes nfa rc ld)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h1 : 1 < u32Mod := by unfold u32Mod; decide
  have hret0 : ∀ (l7 l9 l11 l13 l15 l17 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l9 = .ok entryMemory →
      deallocateLocal entryMemory l11 = .ok entryMemory →
      deallocateLocal entryMemory l13 = .ok entryMemory →
      deallocateLocal entryMemory l15 = .ok entryMemory →
      deallocateLocal entryMemory l17 = .ok entryMemory →
      Executes Captured.body_5
        (mkState 13 0 [
          .immediate none,
          .immediate (some (u32Word ms)), .immediate (some (u32Word ea)),
          .immediate (some (u32Word nes)), .immediate (some (u32Word nfa)),
          .immediate (some (u32Word rc)), .immediate (some (u32Word ld)),
          l7, .dead, l9, .dead, l11, .dead, l13, .dead, l15, .dead, l17, .dead])
        (u32Word 0) := by
    intro l7 l9 l11 l13 l15 l17 d7 d9 d11 d13 d15 d17
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0 (tys := Captured.body_5.locals)) (wp_u32 h0 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := d17) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d15) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d13) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d11) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d9) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d7) ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit5 : initLocalsLoop Captured.body_5
      [u32Word ms, u32Word ea, u32Word nes, u32Word nfa, u32Word rc, u32Word ld]
      0 Captured.body_5.locals =
      [.immediate none,
       .immediate (some (u32Word ms)), .immediate (some (u32Word ea)),
       .immediate (some (u32Word nes)), .immediate (some (u32Word nfa)),
       .immediate (some (u32Word rc)), .immediate (some (u32Word ld)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_5, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit5]
  unfold earlyWarmupExit
  -- Block 0: ms == 1
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hms rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hms h1) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h_ms : ms = 1
  · subst h_ms
    rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
    -- Block 1: ea == 1
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hea rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hea h1) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h_ea : ea = 1
    · subst h_ea
      rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
      -- Block 2: nes == 1
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hnes rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hnes h1) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h_nes : nes = 1
      · subst h_nes
        rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
        -- Block 3: nfa == 1
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hnfa rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hnfa h1) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h_nfa : nfa = 1
        · subst h_nfa
          rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
          -- Block 4: rc == 1
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hrc rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hrc h1) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases h_rc : rc = 1
          · subst h_rc
            rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
            -- Block 5: ld == 0
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hld rfl rfl) ?_
            refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hld h0) (wp_bool rfl rfl) ?_
            refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
            by_cases h_ld : ld = 0
            · subst h_ld
              rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
              simp only [beq_self_eq_true, Bool.and_self, ite_true]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_assign rfl rfl rfl (const_u32_ok 1 h1 (tys := Captured.body_5.locals)) (wp_u32 h1 rfl rfl) ?_
              refine exec_goto rfl rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              exact exec_return rfl rfl rfl rfl rfl
            · rw [decide_eq_false h_ld, ite_eq_right (by decide : ¬ false = true)]
              have hbeq : (ld == 0) = false := by simp [h_ld]
              simp only [beq_self_eq_true, hbeq, Bool.and_false, ite_false]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_goto rfl rfl rfl rfl ?_
              exact hret0 (.immediate none) (.immediate none) (.immediate none)
                (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl rfl rfl rfl
          · rw [decide_eq_false h_rc, ite_eq_right (by decide : ¬ false = true)]
            have hbeq : (rc == 1) = false := by simp [h_rc]
            simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret0 (.immediate none) (.immediate none) (.immediate none)
              (.immediate none) (.immediate none) .dead rfl rfl rfl rfl rfl rfl
        · rw [decide_eq_false h_nfa, ite_eq_right (by decide : ¬ false = true)]
          have hbeq : (nfa == 1) = false := by simp [h_nfa]
          simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none)
            (.immediate none) .dead .dead rfl rfl rfl rfl rfl rfl
      · rw [decide_eq_false h_nes, ite_eq_right (by decide : ¬ false = true)]
        have hbeq : (nes == 1) = false := by simp [h_nes]
        simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) (.immediate none)
          .dead .dead .dead rfl rfl rfl rfl rfl rfl
    · rw [decide_eq_false h_ea, ite_eq_right (by decide : ¬ false = true)]
      have hbeq : (ea == 1) = false := by simp [h_ea]
      simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) (.immediate none) .dead
        .dead .dead .dead rfl rfl rfl rfl rfl rfl
  · rw [decide_eq_false h_ms, ite_eq_right (by decide : ¬ false = true)]
    have hbeq : (ms == 1) = false := by simp [h_ms]
    simp only [hbeq, Bool.false_and, ite_false]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 (.immediate none) .dead .dead .dead .dead .dead rfl rfl rfl rfl rfl rfl

/-! ### Body 6: `v06_walnuts_smooth_disable` -/

private theorem exec_body_6 (s2 s3 ld ud tail : Nat)
    (hs2 : s2 < u32Mod) (hs3 : s3 < u32Mod) (hld : ld < u32Mod)
    (hud : ud < u32Mod) (htail : tail < u32Mod) :
    Executes Captured.body_6
      (mkState 0 0 (initLocalsLoop Captured.body_6
        [u32Word s2, u32Word s3, u32Word ld, u32Word ud, u32Word tail]
        0 Captured.body_6.locals))
      (u32Word (walnutsSmoothDisable s2 s3 ld ud tail)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h1 : 1 < u32Mod := by unfold u32Mod; decide
  have hret0 : ∀ (l6 l8 l10 l12 l14 : LocalSlot),
      deallocateLocal entryMemory l6 = .ok entryMemory →
      deallocateLocal entryMemory l8 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      deallocateLocal entryMemory l12 = .ok entryMemory →
      deallocateLocal entryMemory l14 = .ok entryMemory →
      Executes Captured.body_6
        (mkState 11 0 [
          .immediate none,
          .immediate (some (u32Word s2)), .immediate (some (u32Word s3)),
          .immediate (some (u32Word ld)), .immediate (some (u32Word ud)),
          .immediate (some (u32Word tail)),
          l6, .dead, l8, .dead, l10, .dead, l12, .dead, l14, .dead])
        (u32Word 0) := by
    intro l6 l8 l10 l12 l14 d6 d8 d10 d12 d14
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0 (tys := Captured.body_6.locals)) (wp_u32 h0 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := d14) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d12) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d8) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d6) ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit6 : initLocalsLoop Captured.body_6
      [u32Word s2, u32Word s3, u32Word ld, u32Word ud, u32Word tail]
      0 Captured.body_6.locals =
      [.immediate none,
       .immediate (some (u32Word s2)), .immediate (some (u32Word s3)),
       .immediate (some (u32Word ld)), .immediate (some (u32Word ud)),
       .immediate (some (u32Word tail)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_6, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit6]
  unfold walnutsSmoothDisable
  -- Block 0: s2 == 0
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hs2 rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hs2 h0) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h_s2 : s2 = 0
  · subst h_s2
    rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
    -- Block 1: s3 == 0
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs3 rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hs3 h0) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h_s3 : s3 = 0
    · subst h_s3
      rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
      -- Block 2: ld == 0
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hld rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hld h0) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h_ld : ld = 0
      · subst h_ld
        rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
        -- Block 3: ud == 0
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hud rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hud h0) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h_ud : ud = 0
        · subst h_ud
          rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
          -- Block 4: tail == 1
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 htail rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq htail h1) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases h_tail : tail = 1
          · subst h_tail
            rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
            simp only [beq_self_eq_true, Bool.and_self, ite_true]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl (const_u32_ok 1 h1 (tys := Captured.body_6.locals)) (wp_u32 h1 rfl rfl) ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl
          · rw [decide_eq_false h_tail, ite_eq_right (by decide : ¬ false = true)]
            have hbeq : (tail == 1) = false := by simp [h_tail]
            simp only [beq_self_eq_true, hbeq, Bool.and_false, ite_false]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret0 (.immediate none) (.immediate none) (.immediate none)
              (.immediate none) (.immediate none) rfl rfl rfl rfl rfl
        · rw [decide_eq_false h_ud, ite_eq_right (by decide : ¬ false = true)]
          have hbeq : (ud == 0) = false := by simp [h_ud]
          simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none)
            (.immediate none) .dead rfl rfl rfl rfl rfl
      · rw [decide_eq_false h_ld, ite_eq_right (by decide : ¬ false = true)]
        have hbeq : (ld == 0) = false := by simp [h_ld]
        simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) (.immediate none)
          .dead .dead rfl rfl rfl rfl rfl
    · rw [decide_eq_false h_s3, ite_eq_right (by decide : ¬ false = true)]
      have hbeq : (s3 == 0) = false := by simp [h_s3]
      simp only [beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) (.immediate none) .dead .dead .dead rfl rfl rfl rfl rfl
  · rw [decide_eq_false h_s2, ite_eq_right (by decide : ¬ false = true)]
    have hbeq : (s2 == 0) = false := by simp [h_s2]
    simp only [hbeq, Bool.false_and, ite_false]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 (.immediate none) .dead .dead .dead .dead rfl rfl rfl rfl rfl

/-! ### Body 7: `v06_production_max_tree_depth` -/

private theorem exec_body_7 (dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven : Nat)
    (hdim : dim < u32Mod) (hs2Sat : s2Sat < u32Mod) (hs2Clean : s2Clean < u32Mod)
    (hs3Rhat : s3Rhat < u32Mod) (hs3Ess : s3Ess < u32Mod) (hs3Rough : s3Rough < u32Mod)
    (huneven : uneven < u32Mod) :
    Executes Captured.body_7
      (mkState 0 0 (initLocalsLoop Captured.body_7
        [u32Word dim, u32Word s2Sat, u32Word s2Clean, u32Word s3Rhat,
         u32Word s3Ess, u32Word s3Rough, u32Word uneven]
        0 Captured.body_7.locals))
      (u32Word (productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven)) := by
  have h0 : 0 < u32Mod := by unfold u32Mod; decide
  have h1 : 1 < u32Mod := by unfold u32Mod; decide
  have h7 : 7 < u32Mod := by unfold u32Mod; decide
  have h8 : 8 < u32Mod := by unfold u32Mod; decide
  have h10 : 10 < u32Mod := by unfold u32Mod; decide
  have h200 : 200 < u32Mod := by unfold u32Mod; decide
  have hret10 : ∀ (l8 l10 l12 l14 l16 : LocalSlot),
      deallocateLocal entryMemory l8 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      deallocateLocal entryMemory l12 = .ok entryMemory →
      deallocateLocal entryMemory l14 = .ok entryMemory →
      deallocateLocal entryMemory l16 = .ok entryMemory →
      Executes Captured.body_7
        (mkState 17 0 [
          .immediate none,
          .immediate (some (u32Word dim)), .immediate (some (u32Word s2Sat)),
          .immediate (some (u32Word s2Clean)), .immediate (some (u32Word s3Rhat)),
          .immediate (some (u32Word s3Ess)), .immediate (some (u32Word s3Rough)),
          .immediate (some (u32Word uneven)),
          l8, .dead, l10, .dead, l12, .dead, l14, .dead, l16, .dead,
          .dead, .dead, .dead, .dead])
        (u32Word 10) := by
    intro l8 l10 l12 l14 l16 d8 d10 d12 d14 d16
    refine exec_assign rfl rfl rfl (const_u32_ok 10 h10 (tys := Captured.body_7.locals)) (wp_u32 h10 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := d16) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d14) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d12) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := d8) ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hret8 : ∀ (l20 : LocalSlot),
      deallocateLocal entryMemory l20 = .ok entryMemory →
      Executes Captured.body_7
        (mkState 10 0 [
          .immediate none,
          .immediate (some (u32Word dim)), .immediate (some (u32Word s2Sat)),
          .immediate (some (u32Word s2Clean)), .immediate (some (u32Word s3Rhat)),
          .immediate (some (u32Word s3Ess)), .immediate (some (u32Word s3Rough)),
          .immediate (some (u32Word uneven)),
          .immediate none, .dead, .immediate none, .dead, .immediate none, .dead,
          .immediate none, .dead, .immediate none, .dead,
          .immediate none, .dead, l20, .dead])
        (u32Word 8) := by
    intro l20 d20
    refine exec_assign rfl rfl rfl (const_u32_ok 8 h8 (tys := Captured.body_7.locals)) (wp_u32 h8 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := d20) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit7 : initLocalsLoop Captured.body_7
      [u32Word dim, u32Word s2Sat, u32Word s2Clean, u32Word s3Rhat,
       u32Word s3Ess, u32Word s3Rough, u32Word uneven]
      0 Captured.body_7.locals =
      [.immediate none,
       .immediate (some (u32Word dim)), .immediate (some (u32Word s2Sat)),
       .immediate (some (u32Word s2Clean)), .immediate (some (u32Word s3Rhat)),
       .immediate (some (u32Word s3Ess)), .immediate (some (u32Word s3Rough)),
       .immediate (some (u32Word uneven)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_7, Captured.body_7_blocks_c0, Captured.body_7_blocks_c1,
      initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit7]
  unfold productionMaxTreeDepth
  -- Block 0: dim > 200
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hdim rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 200 h200) (u32_cmp_gt hdim h200) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h_dim : 200 < dim
  · rw [decide_eq_true h_dim, ite_eq_left (rfl : true = true)]
    -- Block 1: s2Sat == 1
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs2Sat rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hs2Sat h1) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h_s2Sat : s2Sat = 1
    · subst h_s2Sat
      rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
      -- Block 2: s2Clean == 1
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hs2Clean rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hs2Clean h1) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h_s2Clean : s2Clean = 1
      · subst h_s2Clean
        rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
        -- Block 3: s3Rhat == 1
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hs3Rhat rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hs3Rhat h1) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h_s3Rhat : s3Rhat = 1
        · subst h_s3Rhat
          rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
          -- Block 4: s3Rough == 0
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hs3Rough rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq hs3Rough h0) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases h_s3Rough : s3Rough = 0
          · subst h_s3Rough
            rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
            simp only [decide_eq_true h_dim, beq_self_eq_true, Bool.and_self, ite_true]
            -- Block 5: s3Ess == 1
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hs3Ess rfl rfl) ?_
            refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1) (u32_cmp_eq hs3Ess h1) (wp_bool rfl rfl) ?_
            refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
            by_cases h_s3Ess : s3Ess = 1
            · subst h_s3Ess
              rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
              -- Block 6: uneven == 0
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_live rfl rfl rfl ?_
              refine exec_storage_live rfl rfl rfl ?_
              refine exec_assign rfl rfl rfl rfl (wp_u32 huneven rfl rfl) ?_
              refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0) (u32_cmp_eq huneven h0) (wp_bool rfl rfl) ?_
              refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
              by_cases h_uneven : uneven = 0
              · subst h_uneven
                rw [decide_eq_true rfl, ite_eq_left (rfl : true = true)]
                simp only [beq_self_eq_true, Bool.and_self, ite_true]
                -- Block 7: return 7
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_assign rfl rfl rfl (const_u32_ok 7 h7 (tys := Captured.body_7.locals)) (wp_u32 h7 rfl rfl) ?_
                refine exec_goto rfl rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_goto rfl rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_storage_dead rfl rfl rfl ?_
                exact exec_return rfl rfl rfl rfl rfl
              · rw [decide_eq_false h_uneven, ite_eq_right (by decide : ¬ false = true)]
                have hbeq : (uneven == 0) = false := by simp [h_uneven]
                simp only [beq_self_eq_true, hbeq, Bool.and_false, ite_false]
                refine exec_storage_dead rfl rfl rfl ?_
                refine exec_goto rfl rfl rfl rfl ?_
                exact hret8 (.immediate none) rfl
            · rw [decide_eq_false h_s3Ess, ite_eq_right (by decide : ¬ false = true)]
              have hbeq : (s3Ess == 1) = false := by simp [h_s3Ess]
              simp only [hbeq, Bool.false_and, ite_false]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_goto rfl rfl rfl rfl ?_
              exact hret8 .dead rfl
          · rw [decide_eq_false h_s3Rough, ite_eq_right (by decide : ¬ false = true)]
            have hbeq : (s3Rough == 0) = false := by simp [h_s3Rough]
            simp only [decide_eq_true h_dim, beq_self_eq_true, hbeq, Bool.and_false, ite_false]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret10 (.immediate none) (.immediate none) (.immediate none)
              (.immediate none) (.immediate none) rfl rfl rfl rfl rfl
        · rw [decide_eq_false h_s3Rhat, ite_eq_right (by decide : ¬ false = true)]
          have hbeq : (s3Rhat == 1) = false := by simp [h_s3Rhat]
          simp only [decide_eq_true h_dim, beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret10 (.immediate none) (.immediate none) (.immediate none)
            (.immediate none) .dead rfl rfl rfl rfl rfl
      · rw [decide_eq_false h_s2Clean, ite_eq_right (by decide : ¬ false = true)]
        have hbeq : (s2Clean == 1) = false := by simp [h_s2Clean]
        simp only [decide_eq_true h_dim, beq_self_eq_true, hbeq, Bool.and_false, Bool.false_and, ite_false]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret10 (.immediate none) (.immediate none) (.immediate none)
          .dead .dead rfl rfl rfl rfl rfl
    · rw [decide_eq_false h_s2Sat, ite_eq_right (by decide : ¬ false = true)]
      have hbeq : (s2Sat == 1) = false := by simp [h_s2Sat]
      simp only [decide_eq_true h_dim, hbeq, Bool.and_false, Bool.false_and, ite_false]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret10 (.immediate none) (.immediate none) .dead .dead .dead rfl rfl rfl rfl rfl
  · rw [decide_eq_false h_dim, ite_eq_right (by decide : ¬ false = true)]
    simp only [decide_eq_false h_dim, Bool.false_and, ite_false]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret10 (.immediate none) .dead .dead .dead .dead rfl rfl rfl rfl rfl

/-! ### Lift all 8 bodies into `WellFormed` and `Spec.returns` -/

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 halvingCapResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [halvingCapResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_0 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 dplrRankResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [dplrRankResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_1 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 warmupStageEndResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [warmupStageEndResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_2 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

private theorem ok_3 :
    (∀ args, ValidEntryArgs Captured.body_3 args →
      WellFormed (entryProgForBody Captured.program 3) { args := args }) ∧
    Spec.returns Captured.program 3 basinElboDominatesResult :=
  body_ok (defId := 3) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_3, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asI64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asI64 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [basinElboDominatesResult, u32Word, i64Word, toNat64 ha0, toNat64 ha1, toNat32 ha2]
      exact exec_body_3 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h

private theorem ok_4 :
    (∀ args, ValidEntryArgs Captured.body_4 args →
      WellFormed (entryProgForBody Captured.program 4) { args := args }) ∧
    Spec.returns Captured.program 4 divergencesEscalateResult :=
  body_ok (defId := 4) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_4, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [divergencesEscalateResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_4 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h

private theorem ok_5 :
    (∀ args, ValidEntryArgs Captured.body_5 args →
      WellFormed (entryProgForBody Captured.program 5) { args := args }) ∧
    Spec.returns Captured.program 5 earlyWarmupExitResult :=
  body_ok (defId := 5) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4, v5], h =>
      simp only [ValidEntryArgs, Captured.body_5, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2.1
      obtain ⟨a5, rfl, ha5⟩ := asU32 h.2.2.2.2.2
      simp only [earlyWarmupExitResult, u32Word,
        toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3, toNat32 ha4, toNat32 ha5]
      exact exec_body_5 a0 a1 a2 a3 a4 a5 ha0 ha1 ha2 ha3 ha4 ha5
    | [], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _, _, _, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _, h =>
        simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h

private theorem ok_6 :
    (∀ args, ValidEntryArgs Captured.body_6 args →
      WellFormed (entryProgForBody Captured.program 6) { args := args }) ∧
    Spec.returns Captured.program 6 walnutsSmoothDisableResult :=
  body_ok (defId := 6) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4], h =>
      simp only [ValidEntryArgs, Captured.body_6, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2
      simp only [walnutsSmoothDisableResult, u32Word,
        toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3, toNat32 ha4]
      exact exec_body_6 a0 a1 a2 a3 a4 ha0 ha1 ha2 ha3 ha4
    | [], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _, h =>
        simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h

private theorem ok_7 :
    (∀ args, ValidEntryArgs Captured.body_7 args →
      WellFormed (entryProgForBody Captured.program 7) { args := args }) ∧
    Spec.returns Captured.program 7 productionMaxTreeDepthResult :=
  body_ok (defId := 7) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4, v5, v6], h =>
      simp only [ValidEntryArgs, Captured.body_7, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2.1
      obtain ⟨a5, rfl, ha5⟩ := asU32 h.2.2.2.2.2.1
      obtain ⟨a6, rfl, ha6⟩ := asU32 h.2.2.2.2.2.2
      simp only [productionMaxTreeDepthResult, u32Word,
        toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3,
        toNat32 ha4, toNat32 ha5, toNat32 ha6]
      exact exec_body_7 a0 a1 a2 a3 a4 a5 a6 ha0 ha1 ha2 ha3 ha4 ha5 ha6
    | [], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_, _, _, _, _], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | [_, _, _, _, _, _], h => simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: _, h =>
        simp [ValidEntryArgs, Captured.body_7, checkArgsMatch] at h

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_0.1 args hv⟩
    | 1 =>
      have he : Captured.body_1 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_1.1 args hv⟩
    | 2 =>
      have he : Captured.body_2 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_2.1 args hv⟩
    | 3 =>
      have he : Captured.body_3 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_3.1 args hv⟩
    | 4 =>
      have he : Captured.body_4 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_4.1 args hv⟩
    | 5 =>
      have he : Captured.body_5 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_5.1 args hv⟩
    | 6 =>
      have he : Captured.body_6 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_6.1 args hv⟩
    | 7 =>
      have he : Captured.body_7 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun args hv _ => ok_7.1 args hv⟩
    | _ + 8 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ok_3.2, ok_4.2, ok_5.2, ok_6.2, ok_7.2, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro req late uneven
      unfold halvingCap
      dsimp only
      by_cases hl : late > 0
      · simp only [hl, ite_true]
        refine ⟨by split <;> omega, by split <;> omega, fun h => by omega, fun h => by omega⟩
      · by_cases hu : uneven ≠ 0
        · simp only [hl, ite_false, show (uneven != 0) = true by simp [hu], ite_true]
          refine ⟨by by_cases h4 : req < 4 <;> simp [h4] <;> omega,
            by by_cases h4 : req < 4 <;> simp [h4] <;> omega,
            fun _ h => by omega,
            fun _ => by by_cases h4 : req < 4 <;> simp [h4] <;> omega⟩
        · simp only [hl, ite_false, show (uneven != 0) = false by simp [show uneven = 0 by omega],
            ite_false]
          refine ⟨by by_cases h3 : req < 3 <;> simp [h3] <;> omega,
            by by_cases h3 : req < 3 <;> simp [h3] <;> omega,
            fun _ _ => by by_cases h3 : req < 3 <;> simp [h3] <;> omega,
            fun _ => by by_cases h3 : req < 3 <;> simp [h3] <;> omega⟩
    · intro dim nSamples maxRank
      unfold dplrRank
      split
      · omega
      · rename_i h
        simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, not_or] at h
        omega
    · intro n hn
      unfold warmupStageEnd
      have hs0 : n / 8 ≤ (n / 8) + (n / 8) + (n / 8) := by omega
      have hs1 : (n / 8) + (n / 8) + (n / 8) ≤ n - n / 4 := by omega
      have hs2 : n - n / 4 ≤ n := by omega
      refine ⟨by simp [hs0], by simp [hs1], by simp [hs2], by simp, ?_, ?_⟩
      · intro s hs
        have h0 : (s == 0) = false := by cases h : (s == 0) <;> simp_all
        have h1 : (s == 1) = false := by cases h : (s == 1) <;> simp_all
        have h2 : (s == 2) = false := by cases h : (s == 2) <;> simp_all
        simp [h0, h1, h2]
      · intro s
        by_cases h0 : s = 0
        · subst h0; simp; exact Nat.div_le_self _ _
        · by_cases h1 : s = 1
          · subst h1; simp; omega
          · by_cases h2 : s = 2
            · subst h2; simp
            · have : (s == 0) = false := by simp [h0]
              have : (s == 1) = false := by simp [h1]
              have : (s == 2) = false := by simp [h2]
              simp [*]
    · intro gap thr h
      unfold basinElboDominates
      by_cases hh : h = 0
      · simp [hh]
      · by_cases ht : toI64 thr ≤ 0
        · have hnt : ¬ (0 < toI64 thr) := by omega
          simp [hh, hnt, ht]
        · by_cases hg : toI64 gap ≤ toI64 thr
          · have hng : ¬ (toI64 thr < toI64 gap) := by omega
            simp [hh, hng, hg]
          · have hpt : 0 < toI64 thr := by omega
            have hpg : toI64 thr < toI64 gap := by omega
            simp [hh, hpt, hpg, show ¬ (toI64 thr ≤ 0) by omega,
              show ¬ (toI64 gap ≤ toI64 thr) by omega]
    · intro d t
      unfold divergencesEscalate
      split <;> rename_i h <;>
        simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h <;> simp [h]
    · intro d d' t hdd
      have hmul : d * 100 ≤ d' * 100 := Nat.mul_le_mul_right 100 hdd
      unfold divergencesEscalate
      split <;> rename_i h
      · simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
        rw [ite_eq_left (show (decide (3 ≤ d') || (decide (0 < d') && decide (t ≤ d' * 100))) = true by
          simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]; omega)]
        exact Nat.le_refl 1
      · exact Nat.zero_le _
    · intro ms ea nes nfa rc ld
      unfold earlyWarmupExit
      by_cases h : (ms == 1) && (ea == 1) && (nes == 1) && (nfa == 1) && (rc == 1) && (ld == 0)
      · rw [ite_eq_left h]
        simp only [Bool.and_eq_true, beq_iff_eq] at h
        simp [h]
      · rw [ite_eq_right h]
        refine ⟨Or.inl rfl, ⟨by omega, fun h' => ?_⟩⟩
        obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := h'
        simp at h
    · intro s2 s3 ld ud tail
      unfold walnutsSmoothDisable
      by_cases h : (s2 == 0) && (s3 == 0) && (ld == 0) && (ud == 0) && (tail == 1)
      · rw [ite_eq_left h]
        simp only [Bool.and_eq_true, beq_iff_eq] at h
        simp [h]
      · rw [ite_eq_right h]
        refine ⟨Or.inl rfl, ⟨by omega, fun h' => ?_⟩⟩
        obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h'
        simp at h
    · intro dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven
      unfold productionMaxTreeDepth
      by_cases hOuter : decide (200 < dim) && (s2Sat == 1) && (s2Clean == 1) &&
          (s3Rhat == 1) && (s3Rough == 0)
      · rw [ite_eq_left hOuter]
        simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hOuter
        obtain ⟨⟨⟨⟨hdim, hs2Sat⟩, hs2Clean⟩, hs3Rhat⟩, hs3Rough⟩ := hOuter
        by_cases hInner : (s3Ess == 1) && (uneven == 0)
        · rw [ite_eq_left hInner]
          simp only [Bool.and_eq_true, beq_iff_eq] at hInner
          obtain ⟨hs3Ess, huneven⟩ := hInner
          refine ⟨Or.inl rfl, fun hle => by omega, fun hbad => ?_,
            ⟨fun _ => ⟨hdim, hs2Sat, hs2Clean, hs3Rhat, hs3Ess, hs3Rough, huneven⟩, fun _ => rfl⟩⟩
          rcases hbad with h1 | h2 | h3 | h4 <;> omega
        · rw [ite_eq_right hInner]
          refine ⟨Or.inr (Or.inl rfl), fun hle => by omega, fun hbad => ?_,
            ⟨by omega, fun h7 => ?_⟩⟩
          · rcases hbad with h1 | h2 | h3 | h4 <;> omega
          · obtain ⟨_, _, _, _, hs3Ess, _, huneven⟩ := h7
            simp [hs3Ess, huneven] at hInner
      · rw [ite_eq_right hOuter]
        refine ⟨Or.inr (Or.inr rfl), fun _ => rfl, fun _ => rfl, ⟨by omega, fun h7 => ?_⟩⟩
        obtain ⟨hdim, hs2Sat, hs2Clean, hs3Rhat, _, hs3Rough, _⟩ := h7
        simp [hdim, hs2Sat, hs2Clean, hs3Rhat, hs3Rough] at hOuter

end Proof
