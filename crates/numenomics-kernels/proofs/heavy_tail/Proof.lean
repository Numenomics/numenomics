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
set_option maxHeartbeats 4000000
set_option maxRecDepth 4096

/-! ### Scalar helpers -/

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)

private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)

private def u64Mod : Nat := 2 ^ 64
private abbrev u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

private theorem u32Mod_lt_64 : u32Mod < u64Mod := by unfold u32Mod u64Mod; decide
private theorem u32Mod_lt_128 : u32Mod < 2 ^ 128 := by unfold u32Mod; decide
private theorem u64Mod_lt_128 : u64Mod < 2 ^ 128 := by unfold u64Mod; decide
private theorem u32Mod_eq : intWidthModulus .i32 = u32Mod := rfl
private theorem u64Mod_eq : intWidthModulus .i64 = u64Mod := rfl

private theorem toNat32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h u32Mod_lt_128)

private theorem ltMod32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  rw [toNat32 h, u32Mod_eq]; exact h

private theorem checkVal_u32 {n : Nat} (h : n < u32Mod) :
    checkVal (u32Word n) (.int .i32 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod32 h)⟩

private theorem asU32 {v : Val} (h : checkVal v (.int .i32 false) = true) :
    ∃ n, v = u32Word n ∧ n < u32Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, u32Mod_eq]
    exact Nat.mod_lt _ (by unfold u32Mod; decide)

private theorem toNat64 {n : Nat} (h : n < u64Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h u64Mod_lt_128)

private theorem ltMod64 {n : Nat} (h : n < u64Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h, u64Mod_eq]; exact h

private theorem checkVal_u64 {n : Nat} (h : n < u64Mod) :
    checkVal (u64Word n) (.int .i64 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod64 h)⟩

private theorem decode_u32 {n : Nat} (h : n < u32Mod) :
    decodeScalar ⟨.i32, false, BitVec.ofNat 128 n⟩ = Int.ofNat n := by
  rw [decodeScalar_unsigned_of_lt (ltMod32 h), toNat32 h]

private theorem decode_u64 {n : Nat} (h : n < u64Mod) :
    decodeScalar ⟨.i64, false, BitVec.ofNat 128 n⟩ = Int.ofNat n := by
  rw [decodeScalar_unsigned_of_lt (ltMod64 h), toNat64 h]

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

private theorem u32_cmp_lt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .lt (u32Word a) (u32Word b) = .ok (.bool (decide (a < b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : a < b
  · rw [decide_eq_true ((int_ofNat_lt_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_le {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .le (u32Word a) (u32Word b) = .ok (.bool (decide (a ≤ b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b)
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_gt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .gt (u32Word a) (u32Word b) = .ok (.bool (decide (b < a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  by_cases h : b < a
  · rw [decide_eq_true ((int_ofNat_lt_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff b a).1 h')), decide_eq_false h]

private theorem u32_cmp_ge {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .ge (u32Word a) (u32Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.2, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

private theorem u64_cmp_eq {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .eq (u64Word a) (u64Word b) = .ok (.bool (decide (a = b))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : a = b
  · subst h; rw [int_beq_self_eq_true, decide_eq_true rfl]
  · rw [decide_eq_false h]
    cases he : (Int.ofNat a == Int.ofNat b) with
    | false => rfl
    | true => exact False.elim (h (Int.ofNat.inj (int_beq_iff_eq.mp he)))

private theorem u64_cmp_le {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .le (u64Word a) (u64Word b) = .ok (.bool (decide (a ≤ b))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b)
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

private theorem u64_cmp_gt {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .gt (u64Word a) (u64Word b) = .ok (.bool (decide (b < a))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.2.1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  by_cases h : b < a
  · rw [decide_eq_true ((int_ofNat_lt_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff b a).1 h')), decide_eq_false h]

private theorem u64_cmp_ge {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .ge (u64Word a) (u64Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.2.2, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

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

private theorem u32_rem {a d : Nat} (ha : a < u32Mod) (hd : d < u32Mod) (hd0 : 0 < d) :
    evalBinOp .rem (u32Word a) (u32Word d) = .ok (u32Word (a % d)) := by
  change evalArithOp .rem .i32 false
    (decodeScalar ⟨.i32, false, BitVec.ofNat 128 a⟩)
    (decodeScalar ⟨.i32, false, BitVec.ofNat 128 d⟩) = _
  rw [decode_u32 ha, decode_u32 hd]
  have hlt : a % d < u32Mod := Nat.lt_trans (Nat.mod_lt a hd0) hd
  have hb : bvOfInt 128 (Int.ofNat (a % d)) = BitVec.ofNat 128 (a % d) := by
    change BitVec.ofNat 128 (Nat.mod (a % d) (2 ^ 128)) = _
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
    show intTmod (Int.ofNat a) (Int.ofNat d) = Int.ofNat (a % d) from rfl,
    truncateScalar_unsigned_eq, hb,
    truncateBits_of_toNat_lt (w := .i32) (ltMod32 hlt)]
  <;> rfl

private theorem u64_mul {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) (hfit : a * b < u64Mod) :
    evalBinOp .mul (u64Word a) (u64Word b) = .ok (u64Word (a * b)) := by
  unfold u64Word
  rw [evalBinOp_mul_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb), toNat64 ha, toNat64 hb,
    nmod (show a * b < intWidthModulus .i64 from hfit)]

private theorem u64_div {a d : Nat} (ha : a < u64Mod) (hd : d < u64Mod) (hd0 : 0 < d) :
    evalBinOp .div (u64Word a) (u64Word d) = .ok (u64Word (a / d)) := by
  change evalArithOp .div .i64 false
    (decodeScalar ⟨.i64, false, BitVec.ofNat 128 a⟩)
    (decodeScalar ⟨.i64, false, BitVec.ofNat 128 d⟩) = _
  rw [decode_u64 ha, decode_u64 hd]
  have hlt : a / d < u64Mod := Nat.lt_of_le_of_lt (Nat.div_le_self a d) ha
  have hb : bvOfInt 128 (Int.ofNat (a / d)) = BitVec.ofNat 128 (a / d) := by
    change BitVec.ofNat 128 (Nat.mod (a / d) (2 ^ 128)) = _
    rw [nmod (Nat.lt_trans hlt u64Mod_lt_128)]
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
    truncateBits_of_toNat_lt (w := .i64) (ltMod64 hlt)]
  <;> rfl

private theorem widen {n : Nat} (h : n < u32Mod) :
    evalIntToIntCast (u32Word n) (.int .i64 false) = .ok (u64Word n) := by
  unfold u32Word u64Word
  rw [evalIntToIntCast_unsigned, toNat32 h, nmod (show n < intWidthModulus .i32 from h),
    nmod (show n < intWidthModulus .i64 from Nat.lt_trans h u32Mod_lt_64)]

private theorem narrow {n : Nat} (h : n < u32Mod) :
    evalIntToIntCast (u64Word n) (.int .i32 false) = .ok (u32Word n) := by
  have h64 : n < u64Mod := Nat.lt_trans h u32Mod_lt_64
  unfold u32Word u64Word
  rw [evalIntToIntCast_unsigned, toNat64 h64, nmod (show n < intWidthModulus .i64 from h64),
    nmod (show n < intWidthModulus .i32 from h)]

/-! ### Step helpers -/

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

private theorem copy_ok {tys : List MirTy} {ls : List LocalSlot} {i : Nat}
    {ty : MirTy} {v : Val}
    (hty : Trusted.MirSemantics.getElem? tys i = some ty := by rfl)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate (some v)) := by rfl)
    (hr : isPrimitiveReadableTy ty = true := by rfl) :
    evalPrimitiveOperand tys ls entryMemory (.copy ⟨i, []⟩) = .ok (v, ls, entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot
  simp [hty, hslot, hr]

private theorem cast_ok {tys : List MirTy} {ls ls' : List LocalSlot} {i : Nat}
    {w : IntWidth} {ty dst : MirTy} {v z : Val}
    (hop : evalIntToIntCast v dst = .ok z)
    (hty : Trusted.MirSemantics.getElem? tys i = some (.int w false) := by rfl)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate (some v)) := by rfl)
    (hset : Trusted.MirSemantics.setElem? ls i (liveUninitSlot (.int w false)) = some ls' :=
      by rfl) :
    evalRvalue tys ls entryMemory ty (.cast .intToInt (.move ⟨i, []⟩) dst) =
      .ok (z, ls', entryMemory) := by
  unfold evalRvalue evalOperandToSlot
  simp [hty, hslot, hset, isIntLikeTy, hop]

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

private theorem wp_u64 {ls ls' : List LocalSlot} {i n : Nat}
    {prev : Option Val} (hn : n < u64Mod)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (u64Word n))) = some ls') :
    writePlace ls entryMemory i (.int .i64 false) (u64Word n) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [checkVal_u64 hn, hslot, hset]; rfl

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

private theorem const_u64_ok (n : Nat) (hn : n < u64Mod) {tys : List MirTy} {ls : List LocalSlot} :
    evalPrimitiveOperand tys ls entryMemory (.constant ⟨.int .i64 false, .scalar (BitVec.ofNat 128 n)⟩) =
      .ok (u64Word n, ls, entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot evalConstLit u64Word
  dsimp only
  rw [truncateBits_of_toNat_lt (ltMod64 hn)]
  simp [isPrimitiveReadableTy]

private theorem h0_32 : 0 < u32Mod := by unfold u32Mod; decide
private theorem h1_32 : 1 < u32Mod := by unfold u32Mod; decide
private theorem h1000_32 : 1000 < u32Mod := by unfold u32Mod; decide
private theorem hmax_32 : 4294967295 < u32Mod := by unfold u32Mod; decide
private theorem h0_64 : 0 < u64Mod := by unfold u64Mod; decide
private theorem h1000_64 : 1000 < u64Mod := by unfold u64Mod; decide

/-! ### Body 0: `radial_doubling_is_tail` -/

private theorem exec_body_0 (s1 s2 r : Nat)
    (hs1 : s1 < u32Mod) (hs2 : s2 < u32Mod) (hr : r < u32Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0
        [u32Word s1, u32Word s2, u32Word r] 0 Captured.body_0.locals))
      (u32Word (radialDoublingIsTail s1 s2 r)) := by
  have hret0 : ∀ (l6 l9 l11 l13 l15 : LocalSlot),
      deallocateLocal entryMemory l6 = .ok entryMemory →
      deallocateLocal entryMemory l9 = .ok entryMemory →
      deallocateLocal entryMemory l11 = .ok entryMemory →
      deallocateLocal entryMemory l13 = .ok entryMemory →
      deallocateLocal entryMemory l15 = .ok entryMemory →
      Executes Captured.body_0
        (mkState 13 0 [
          .immediate none, .immediate (some (u32Word s1)),
          .immediate (some (u32Word s2)), .immediate (some (u32Word r)),
          .immediate none, .dead, l6, .dead, .dead, l9, .dead, l11, .dead, l13, .dead, l15,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l6 l9 l11 l13 l15 hd6 hd9 hd11 hd13 hd15
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_0.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd15) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd13) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd11) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd9) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd6) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_0 [u32Word s1, u32Word s2, u32Word r] 0
        Captured.body_0.locals =
      [.immediate none, .immediate (some (u32Word s1)),
       .immediate (some (u32Word s2)), .immediate (some (u32Word r)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead] := by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold radialDoublingIsTail
  -- bb0: s1 > 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hs1 rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hs1 h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : 0 < s1
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true)]
    -- bb1: s2 >= s1
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs2 rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs1 rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ge hs2 hs1)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : s1 ≤ s2
    · rw [decide_eq_true h2, ite_eq_left (rfl : true = true)]
      -- bb2: s1 < u32::MAX
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hs1 rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 4294967295 hmax_32)
        (u32_cmp_lt hs1 hmax_32) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h3 : s1 < 4294967295
      · rw [decide_eq_true h3, ite_eq_left (rfl : true = true)]
        -- bb3: s2 < u32::MAX
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hs2 rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 4294967295 hmax_32)
          (u32_cmp_lt hs2 hmax_32) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h4 : s2 < 4294967295
        · rw [decide_eq_true h4, ite_eq_left (rfl : true = true)]
          -- bb4: r > 0
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hr h0_32)
            (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases h5 : 0 < r
          · rw [decide_eq_true h5, ite_eq_left (rfl : true = true)]
            -- bb5: (s2 as u64) * 1000 <= (s1 as u64) * (r as u64)
            have hs1_64 : s1 < u64Mod := Nat.lt_trans hs1 u32Mod_lt_64
            have hs2_64 : s2 < u64Mod := Nat.lt_trans hs2 u32Mod_lt_64
            have hr_64 : r < u64Mod := Nat.lt_trans hr u32Mod_lt_64
            have hlhs : s2 * 1000 < u64Mod := by unfold u64Mod u32Mod at *; omega
            have hrhs : s1 * r < u64Mod := by
              have hlt : s1 * r < u32Mod * u32Mod :=
                Nat.mul_lt_mul_of_lt_of_lt hs1 hr
              exact Nat.lt_of_lt_of_le hlt (by unfold u32Mod u64Mod; decide)
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hs2 rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen hs2)) (wp_u64 hs2_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 1000 h1000_64)
              (u64_mul hs2_64 h1000_64 hlhs) (wp_u64 hlhs rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hs1 rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen hs1)) (wp_u64 hs1_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen hr)) (wp_u64 hr_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok move_ok
              (u64_mul hs1_64 hr_64 hrhs) (wp_u64 hrhs rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok move_ok
              (u64_cmp_le hlhs hrhs) (wp_bool rfl rfl) ?_
            refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
            by_cases h6 : s2 * 1000 ≤ s1 * r
            · rw [decide_eq_true h6, ite_eq_left (rfl : true = true),
                ite_eq_left (⟨h1, h2, h3, h4, h5, h6⟩ : _)]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_0.locals))
                (wp_u32 h1_32 rfl rfl) ?_
              refine exec_goto rfl rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              exact exec_return rfl rfl rfl rfl rfl
            · rw [decide_eq_false h6, ite_eq_right (by decide : ¬ false = true),
                ite_eq_right (fun h => h6 h.2.2.2.2.2)]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_goto rfl rfl rfl rfl ?_
              exact hret0 (.immediate none) (.immediate none) (.immediate none)
                (.immediate none) (.immediate none) rfl rfl rfl rfl rfl
          · rw [decide_eq_false h5, ite_eq_right (by decide : ¬ false = true),
              ite_eq_right (fun h => h5 h.2.2.2.2.1)]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret0 (.immediate none) (.immediate none) (.immediate none)
              (.immediate none) .dead rfl rfl rfl rfl rfl
        · rw [decide_eq_false h4, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (fun h => h4 h.2.2.2.1)]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none)
            .dead .dead rfl rfl rfl rfl rfl
      · rw [decide_eq_false h3, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (fun h => h3 h.2.2.1)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead .dead .dead rfl rfl rfl rfl rfl
    · rw [decide_eq_false h2, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (fun h => h2 h.2.1)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead .dead .dead rfl rfl rfl rfl rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (fun h => h1 h.1)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead .dead .dead rfl rfl rfl rfl rfl

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 radialDoublingResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [radialDoublingResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_0 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

/-! ### Body 1: `heavy_tail_route` -/

private theorem exec_body_1 (hits valid needed exh : Nat)
    (hh : hits < u32Mod) (hv : valid < u32Mod) (hn : needed < u32Mod) (he : exh < u32Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1
        [u32Word hits, u32Word valid, u32Word needed, u32Word exh] 0 Captured.body_1.locals))
      (u32Word (heavyTailRoute hits valid needed exh)) := by
  have hret0 : ∀ (l7 l9 l12 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l9 = .ok entryMemory →
      deallocateLocal entryMemory l12 = .ok entryMemory →
      Executes Captured.body_1
        (mkState 9 0 [
          .immediate none, .immediate (some (u32Word hits)),
          .immediate (some (u32Word valid)), .immediate (some (u32Word needed)),
          .immediate (some (u32Word exh)), .immediate none, .dead, l7, .dead,
          l9, .dead, .dead, l12, .dead, .dead])
        (u32Word 0) := by
    intro l7 l9 l12 hd7 hd9 hd12
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_1.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd12) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd9) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_1
        [u32Word hits, u32Word valid, u32Word needed, u32Word exh] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u32Word hits)),
       .immediate (some (u32Word valid)), .immediate (some (u32Word needed)),
       .immediate (some (u32Word exh)), .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold heavyTailRoute
  -- bb0: exhausted == 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq he h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : exh = 0
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true)]
    -- bb1: needed > 0
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hn h0_32)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : 0 < needed
    · rw [decide_eq_true h2, ite_eq_left (rfl : true = true)]
      -- bb2: hits <= valid
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hv rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hh hv) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h3 : hits ≤ valid
      · rw [decide_eq_true h3, ite_eq_left (rfl : true = true)]
        -- bb3: hits >= needed
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ge hh hn) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h4 : needed ≤ hits
        · rw [decide_eq_true h4, ite_eq_left (rfl : true = true),
            ite_eq_left (⟨h1, h2, h3, h4⟩ : _)]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_1.locals))
            (wp_u32 h1_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false h4, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (fun h => h4 h.2.2.2)]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false h3, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (fun h => h3 h.2.2.1)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false h2, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (fun h => h2 h.2.1)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (fun h => h1 h.1)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead rfl rfl rfl

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 heavyTailRouteResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [heavyTailRouteResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_1 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

/-! ### Body 2: `tail_geometry_is_laplace` -/

private theorem exec_body_2 (hasLaplace factorValid : Nat)
    (hl : hasLaplace < u32Mod) (hf : factorValid < u32Mod) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u32Word hasLaplace, u32Word factorValid] 0 Captured.body_2.locals))
      (u32Word (tailGeometryIsLaplace hasLaplace factorValid)) := by
  have hret0 : ∀ (l5 : LocalSlot),
      deallocateLocal entryMemory l5 = .ok entryMemory →
      Executes Captured.body_2
        (mkState 5 0 [
          .immediate none, .immediate (some (u32Word hasLaplace)),
          .immediate (some (u32Word factorValid)), .immediate none, .dead, l5, .dead])
        (u32Word 0) := by
    intro l5 hd5
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_2.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd5) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_2 [u32Word hasLaplace, u32Word factorValid] 0
        Captured.body_2.locals =
      [.immediate none, .immediate (some (u32Word hasLaplace)),
       .immediate (some (u32Word factorValid)), .dead, .dead, .dead, .dead] := by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold tailGeometryIsLaplace
  -- bb0: has_laplace == 1
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hl rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq hl h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : hasLaplace = 1
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true)]
    -- bb1: factor_valid == 1
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hf rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq hf h1_32)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : factorValid = 1
    · rw [decide_eq_true h2, ite_eq_left (rfl : true = true), ite_eq_left (⟨h1, h2⟩ : _)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_2.locals))
        (wp_u32 h1_32 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
    · rw [decide_eq_false h2, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (fun h => h2 h.2)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (fun h => h1 h.1)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead rfl

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 tailGeometryResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [tailGeometryResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_2 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

/-! ### Body 3: `imh_admit` -/

private theorem exec_body_3 (accepts trials minTrials thr exh : Nat)
    (ha : accepts < u32Mod) (ht : trials < u32Mod) (hm : minTrials < u32Mod)
    (hr : thr < u32Mod) (he : exh < u32Mod) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3
        [u32Word accepts, u32Word trials, u32Word minTrials, u32Word thr, u32Word exh]
        0 Captured.body_3.locals))
      (u32Word (imhAdmit accepts trials minTrials thr exh)) := by
  have hret0 : ∀ (l8 l10 l13 l16 l18 : LocalSlot),
      deallocateLocal entryMemory l8 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      deallocateLocal entryMemory l13 = .ok entryMemory →
      deallocateLocal entryMemory l16 = .ok entryMemory →
      deallocateLocal entryMemory l18 = .ok entryMemory →
      Executes Captured.body_3
        (mkState 13 0 [
          .immediate none, .immediate (some (u32Word accepts)),
          .immediate (some (u32Word trials)), .immediate (some (u32Word minTrials)),
          .immediate (some (u32Word thr)), .immediate (some (u32Word exh)),
          .immediate none, .dead, l8, .dead, l10, .dead, .dead, l13, .dead, .dead,
          l16, .dead, l18, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l8 l10 l13 l16 l18 hd8 hd10 hd13 hd16 hd18
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_3.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd18) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd16) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd13) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd8) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_3
        [u32Word accepts, u32Word trials, u32Word minTrials, u32Word thr, u32Word exh]
        0 Captured.body_3.locals =
      [.immediate none, .immediate (some (u32Word accepts)),
       .immediate (some (u32Word trials)), .immediate (some (u32Word minTrials)),
       .immediate (some (u32Word thr)), .immediate (some (u32Word exh)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_3, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold imhAdmit
  -- bb0: exhausted == 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq he h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : exh = 0
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true)]
    -- bb1: min_trials > 0
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hm h0_32)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : 0 < minTrials
    · rw [decide_eq_true h2, ite_eq_left (rfl : true = true)]
      -- bb2: trials >= min_trials
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ge ht hm) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h3 : minTrials ≤ trials
      · rw [decide_eq_true h3, ite_eq_left (rfl : true = true)]
        -- bb3: accepts <= trials
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 ha rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le ha ht) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases h4 : accepts ≤ trials
        · rw [decide_eq_true h4, ite_eq_left (rfl : true = true)]
          -- bb4: thr_milli <= 1000
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1000 h1000_32)
            (u32_cmp_le hr h1000_32) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases h5 : thr ≤ 1000
          · rw [decide_eq_true h5, ite_eq_left (rfl : true = true)]
            -- bb5: (accepts as u64) * 1000 >= (trials as u64) * (thr as u64)
            have ha_64 : accepts < u64Mod := Nat.lt_trans ha u32Mod_lt_64
            have ht_64 : trials < u64Mod := Nat.lt_trans ht u32Mod_lt_64
            have hr_64 : thr < u64Mod := Nat.lt_trans hr u32Mod_lt_64
            have hlhs : accepts * 1000 < u64Mod := by unfold u64Mod u32Mod at *; omega
            have hrhs : trials * thr < u64Mod := by
              have hlt : trials * thr < u32Mod * u32Mod :=
                Nat.mul_lt_mul_of_lt_of_lt ht hr
              exact Nat.lt_of_lt_of_le hlt (by unfold u32Mod u64Mod; decide)
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 ha rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen ha)) (wp_u64 ha_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 1000 h1000_64)
              (u64_mul ha_64 h1000_64 hlhs) (wp_u64 hlhs rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen ht)) (wp_u64 ht_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
            refine exec_assign rfl rfl rfl (cast_ok (widen hr)) (wp_u64 hr_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok move_ok
              (u64_mul ht_64 hr_64 hrhs) (wp_u64 hrhs rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign_bin rfl rfl rfl move_ok move_ok
              (u64_cmp_ge hlhs hrhs) (wp_bool rfl rfl) ?_
            refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
            by_cases h6 : trials * thr ≤ accepts * 1000
            · rw [decide_eq_true h6, ite_eq_left (rfl : true = true),
                ite_eq_left (⟨h1, h2, h3, h4, h5, h6⟩ : _)]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_3.locals))
                (wp_u32 h1_32 rfl rfl) ?_
              refine exec_goto rfl rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              exact exec_return rfl rfl rfl rfl rfl
            · rw [decide_eq_false h6, ite_eq_right (by decide : ¬ false = true),
                ite_eq_right (fun h => h6 h.2.2.2.2.2)]
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_storage_dead rfl rfl rfl ?_
              refine exec_goto rfl rfl rfl rfl ?_
              exact hret0 (.immediate none) (.immediate none) (.immediate none)
                (.immediate none) (.immediate none) rfl rfl rfl rfl rfl
          · rw [decide_eq_false h5, ite_eq_right (by decide : ¬ false = true),
              ite_eq_right (fun h => h5 h.2.2.2.2.1)]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret0 (.immediate none) (.immediate none) (.immediate none)
              (.immediate none) .dead rfl rfl rfl rfl rfl
        · rw [decide_eq_false h4, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (fun h => h4 h.2.2.2.1)]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none)
            .dead .dead rfl rfl rfl rfl rfl
      · rw [decide_eq_false h3, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (fun h => h3 h.2.2.1)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead .dead .dead rfl rfl rfl rfl rfl
    · rw [decide_eq_false h2, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (fun h => h2 h.2.1)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead .dead .dead rfl rfl rfl rfl rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (fun h => h1 h.1)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead .dead .dead rfl rfl rfl rfl rfl

private theorem ok_3 :
    (∀ args, ValidEntryArgs Captured.body_3 args →
      WellFormed (entryProgForBody Captured.program 3) { args := args }) ∧
    Spec.returns Captured.program 3 imhAdmitResult :=
  body_ok (defId := 3) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4], h =>
      simp only [ValidEntryArgs, Captured.body_3, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2
      simp only [imhAdmitResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2,
        toNat32 ha3, toNat32 ha4]
      exact exec_body_3 a0 a1 a2 a3 a4 ha0 ha1 ha2 ha3 ha4
    | [], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h

/-! ### Body 4: `rescue_due` -/

private theorem exec_body_4 (step period : Nat) (hs : step < u32Mod) (hp : period < u32Mod) :
    Executes Captured.body_4
      (mkState 0 0 (initLocalsLoop Captured.body_4
        [u32Word step, u32Word period] 0 Captured.body_4.locals))
      (u32Word (rescueDue step period)) := by
  have hret0 : ∀ (l5 l9 : LocalSlot),
      deallocateLocal entryMemory l5 = .ok entryMemory →
      Executes Captured.body_4
        (mkState 6 0 [
          .immediate none, .immediate (some (u32Word step)),
          .immediate (some (u32Word period)), .immediate none, .dead, l5, .dead,
          .dead, .dead, l9])
        (u32Word 0) := by
    intro l5 l9 hd5
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_4.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd5) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_4 [u32Word step, u32Word period] 0
        Captured.body_4.locals =
      [.immediate none, .immediate (some (u32Word step)),
       .immediate (some (u32Word period)), .dead, .dead, .dead, .dead,
       .dead, .dead, .immediate none] := by
    simp [Captured.body_4, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold rescueDue
  -- bb0: period > 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hp rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hp h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : 0 < period
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true)]
    -- bb1: assert !(period == 0)
    have hpnz : decide (period = 0) = false := decide_eq_false (by omega)
    have hrem_lt : step % period < u32Mod := Nat.lt_trans (Nat.mod_lt step h1) hp
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hp rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl copy_ok (const_u32_ok 0 h0_32)
      (by rw [u32_cmp_eq hp h0_32, hpnz]) (wp_bool rfl rfl) ?_
    refine exec_assert_false rfl rfl rfl rfl move_ok ?_
    -- bb2: step % period == 0
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_rem hs hp h1)
      (wp_u32 hrem_lt rfl rfl) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32)
      (u32_cmp_eq hrem_lt h0_32) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : step % period = 0
    · rw [decide_eq_true h2, ite_eq_left (rfl : true = true), ite_eq_left (⟨h1, h2⟩ : _)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_4.locals))
        (wp_u32 h1_32 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
    · rw [decide_eq_false h2, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (fun h => h2 h.2)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) (.immediate none) rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (fun h => h1 h.1)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead (.immediate none) rfl

private theorem ok_4 :
    (∀ args, ValidEntryArgs Captured.body_4 args →
      WellFormed (entryProgForBody Captured.program 4) { args := args }) ∧
    Spec.returns Captured.program 4 rescueDueResult :=
  body_ok (defId := 4) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_4, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [rescueDueResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_4 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h

/-! ### Body 5: `frozen_thin` -/

private theorem exec_body_5 (rem chains draws cost : Nat)
    (hr : rem < u32Mod) (hc : chains < u32Mod) (hd : draws < u32Mod) (hk : cost < u32Mod) :
    Executes Captured.body_5
      (mkState 0 0 (initLocalsLoop Captured.body_5
        [u32Word rem, u32Word chains, u32Word draws, u32Word cost] 0 Captured.body_5.locals))
      (u32Word (frozenThin rem chains draws cost)) := by
  have hret0_early : ∀ (l7 l9 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l9 = .ok entryMemory →
      Executes Captured.body_5
        (mkState 6 0 [
          .immediate none, .immediate (some (u32Word rem)),
          .immediate (some (u32Word chains)), .immediate (some (u32Word draws)),
          .immediate (some (u32Word cost)), .immediate none, .dead, l7, .dead, l9, .dead,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
          .immediate none])
        (u32Word 0) := by
    intro l7 l9 hd7 hd9
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_5.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd9) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_5
        [u32Word rem, u32Word chains, u32Word draws, u32Word cost] 0 Captured.body_5.locals =
      [.immediate none, .immediate (some (u32Word rem)),
       .immediate (some (u32Word chains)), .immediate (some (u32Word draws)),
       .immediate (some (u32Word cost)), .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .immediate none] := by
    simp [Captured.body_5, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold frozenThin
  -- bb0: chains == 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hc h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases hc0 : chains = 0
  · rw [decide_eq_true hc0, ite_eq_left (rfl : true = true), ite_eq_left (Or.inl hc0)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0_early .dead .dead rfl rfl
  · rw [decide_eq_false hc0, ite_eq_right (by decide : ¬ false = true)]
    -- bb2: draws == 0
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hd h0_32)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hd0 : draws = 0
    · rw [decide_eq_true hd0, ite_eq_left (rfl : true = true), ite_eq_left (Or.inr (Or.inl hd0))]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0_early (.immediate none) .dead rfl rfl
    · rw [decide_eq_false hd0, ite_eq_right (by decide : ¬ false = true)]
      -- bb4: cost == 0
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hk rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hk h0_32)
        (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hk0 : cost = 0
      · rw [decide_eq_true hk0, ite_eq_left (rfl : true = true),
          ite_eq_left (Or.inr (Or.inr hk0))]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0_early (.immediate none) (.immediate none) rfl rfl
      · rw [decide_eq_false hk0, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by omega : ¬ (chains = 0 ∨ draws = 0 ∨ cost = 0))]
        -- bb7: rem64 = rem as u64; cd = chains * draws; if cd > rem64
        have hr_64 : rem < u64Mod := Nat.lt_trans hr u32Mod_lt_64
        have hc_64 : chains < u64Mod := Nat.lt_trans hc u32Mod_lt_64
        have hd_64 : draws < u64Mod := Nat.lt_trans hd u32Mod_lt_64
        have hk_64 : cost < u64Mod := Nat.lt_trans hk u32Mod_lt_64
        have hcd_64 : chains * draws < u64Mod := by
          have hlt : chains * draws < u32Mod * u32Mod := Nat.mul_lt_mul_of_lt_of_lt hc hd
          exact Nat.lt_of_lt_of_le hlt (by unfold u32Mod u64Mod; decide)
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
        refine exec_assign rfl rfl rfl (cast_ok (widen hr)) (wp_u64 hr_64 rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
        refine exec_assign rfl rfl rfl (cast_ok (widen hc)) (wp_u64 hc_64 rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
        refine exec_assign rfl rfl rfl (cast_ok (widen hd)) (wp_u64 hd_64 rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok
          (u64_mul hc_64 hd_64 hcd_64) (wp_u64 hcd_64 rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u64 hcd_64 rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u64 hr_64 rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok
          (u64_cmp_gt hcd_64 hr_64) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hcd_gt : rem < chains * draws
        · have hdiv0 : rem / (chains * draws * cost) = 0 := by
            have hk_pos : 1 ≤ cost := by omega
            have hle : chains * draws ≤ chains * draws * cost :=
              Nat.le_mul_of_pos_right _ (by omega)
            exact Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hcd_gt hle)
          rw [decide_eq_true hcd_gt, ite_eq_left (rfl : true = true), hdiv0]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_5.locals))
            (wp_u32 h0_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false hcd_gt, ite_eq_right (by decide : ¬ false = true)]
          -- bb9: denom = cd * cost; if denom > rem64
          have hcd_32 : chains * draws < u32Mod := by omega
          have hdenom_64 : chains * draws * cost < u64Mod := by
            have hlt : (chains * draws) * cost < u32Mod * u32Mod :=
              Nat.mul_lt_mul_of_lt_of_lt hcd_32 hk
            exact Nat.lt_of_lt_of_le hlt (by unfold u32Mod u64Mod; decide)
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u64 hcd_64 rfl rfl) ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hk rfl rfl) ?_
          refine exec_assign rfl rfl rfl (cast_ok (widen hk)) (wp_u64 hk_64 rfl rfl) ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign_bin rfl rfl rfl move_ok move_ok
            (u64_mul hcd_64 hk_64 hdenom_64) (wp_u64 hdenom_64 rfl rfl) ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u64 hdenom_64 rfl rfl) ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u64 hr_64 rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok move_ok
            (u64_cmp_gt hdenom_64 hr_64) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases hdenom_gt : rem < chains * draws * cost
          · have hdiv0 : rem / (chains * draws * cost) = 0 := Nat.div_eq_of_lt hdenom_gt
            rw [decide_eq_true hdenom_gt, ite_eq_left (rfl : true = true), hdiv0]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_5.locals))
              (wp_u32 h0_32 rfl rfl) ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl
          · rw [decide_eq_false hdenom_gt, ite_eq_right (by decide : ¬ false = true)]
            -- bb11: assert !(denom == 0)
            have hdenom_pos : 0 < chains * draws * cost :=
              Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega)
            have hdenom_nz : decide (chains * draws * cost = 0) = false :=
              decide_eq_false (by omega)
            have hq_32 : rem / (chains * draws * cost) < u32Mod :=
              Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hr
            have hq_64 : rem / (chains * draws * cost) < u64Mod :=
              Nat.lt_trans hq_32 u32Mod_lt_64
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u64 hr_64 rfl rfl) ?_
            refine exec_storage_live rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl rfl (wp_u64 hdenom_64 rfl rfl) ?_
            refine exec_assign_bin rfl rfl rfl copy_ok (const_u64_ok 0 h0_64)
              (by rw [u64_cmp_eq hdenom_64 h0_64, hdenom_nz]) (wp_bool rfl rfl) ?_
            refine exec_assert_false rfl rfl rfl rfl move_ok ?_
            -- bb12: div and cast to u32
            refine exec_assign_bin rfl rfl rfl move_ok move_ok
              (u64_div hr_64 hdenom_64 hdenom_pos) (wp_u64 hq_64 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl (cast_ok (narrow hq_32)) (wp_u32 hq_32 rfl rfl) ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl

private theorem ok_5 :
    (∀ args, ValidEntryArgs Captured.body_5 args →
      WellFormed (entryProgForBody Captured.program 5) { args := args }) ∧
    Spec.returns Captured.program 5 frozenThinResult :=
  body_ok (defId := 5) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_5, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [frozenThinResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_5 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h

private theorem min_eq_left_nat {a b : Nat} (h : a ≤ b) : min a b = a :=
  ite_eq_left h

private theorem min_eq_right_nat {a b : Nat} (h : b ≤ a) : min a b = b := by
  by_cases hab : a ≤ b
  · rw [min_eq_left_nat hab]; exact Nat.le_antisymm hab h
  · exact ite_eq_right hab

private theorem min_le_right_nat (a b : Nat) : min a b ≤ b := by
  by_cases h : a ≤ b
  · rw [min_eq_left_nat h]; exact h
  · rw [min_eq_right_nat (Nat.le_of_not_le h)]; exact Nat.le_refl b

private theorem min_le_min_right_nat {a b : Nat} (c : Nat) (hab : a ≤ b) : min a c ≤ min b c := by
  by_cases h1 : a ≤ c
  · rw [min_eq_left_nat h1]
    by_cases h2 : b ≤ c
    · rw [min_eq_left_nat h2]; exact hab
    · rw [min_eq_right_nat (Nat.le_of_not_le h2)]; exact h1
  · rw [min_eq_right_nat (Nat.le_of_not_le h1)]
    have h2 : c ≤ b := Nat.le_trans (Nat.le_of_not_le h1) hab
    rw [min_eq_right_nat h2]
    exact Nat.le_refl c

/-! ### Body 6: `anneal_stage` -/

private theorem exec_body_6 (step tInt tMax : Nat)
    (hs : step < u32Mod) (hi : tInt < u32Mod) (hm : tMax < u32Mod) :
    Executes Captured.body_6
      (mkState 0 0 (initLocalsLoop Captured.body_6
        [u32Word step, u32Word tInt, u32Word tMax] 0 Captured.body_6.locals))
      (u32Word (annealStage step tInt tMax)) := by
  have hret0_early : ∀ (l6 : LocalSlot),
      deallocateLocal entryMemory l6 = .ok entryMemory →
      Executes Captured.body_6
        (mkState 4 0 [
          .immediate none, .immediate (some (u32Word step)),
          .immediate (some (u32Word tInt)), .immediate (some (u32Word tMax)),
          .immediate none, .dead, l6, .dead, .dead, .dead, .dead,
          .immediate none, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
          .immediate none, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l6 hd6
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_6.locals))
      (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd6) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_6 [u32Word step, u32Word tInt, u32Word tMax] 0
        Captured.body_6.locals =
      [.immediate none, .immediate (some (u32Word step)),
       .immediate (some (u32Word tInt)), .immediate (some (u32Word tMax)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .immediate none,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .immediate none,
       .dead, .dead, .dead] := by
    simp [Captured.body_6, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold annealStage
  -- bb0: t_int == 0
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hi rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hi h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases hi0 : tInt = 0
  · rw [decide_eq_true hi0, ite_eq_left (rfl : true = true), ite_eq_left (Or.inl hi0)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0_early .dead rfl
  · rw [decide_eq_false hi0, ite_eq_right (by decide : ¬ false = true)]
    -- bb2: t_max == 0
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hm h0_32)
      (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hm0 : tMax = 0
    · rw [decide_eq_true hm0, ite_eq_left (rfl : true = true), ite_eq_left (Or.inr hm0)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0_early (.immediate none) rfl
    · rw [decide_eq_false hm0, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by omega : ¬ (tInt = 0 ∨ tMax = 0))]
      -- bb5: assert !(t_int == 0)
      have hi_pos : 0 < tInt := by omega
      have hi_nz : decide (tInt = 0) = false := decide_eq_false hi0
      have hint_lt : tMax / tInt < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hm
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hi rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl copy_ok (const_u32_ok 0 h0_32)
        (by rw [u32_cmp_eq hi h0_32, hi_nz]) (wp_bool rfl rfl) ?_
      refine exec_assert_false rfl rfl rfl rfl move_ok ?_
      -- bb6: intervals = t_max / t_int; intervals <= 1
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_div hm hi hi_pos)
        (wp_u32 hint_lt rfl rfl) ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hint_lt rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32)
        (u32_cmp_le hint_lt h1_32) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hle1 : tMax / tInt ≤ 1
      · have hmin0 : min (step / tInt) (tMax / tInt - 1) = 0 := by
          rw [Nat.sub_eq_zero_of_le hle1]; exact min_eq_right_nat (Nat.zero_le _)
        rw [decide_eq_true hle1, ite_eq_left (rfl : true = true), hmin0]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_6.locals))
          (wp_u32 h0_32 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hle1, ite_eq_right (by decide : ¬ false = true)]
        -- bb8: max_stage = intervals - 1; assert !(t_int == 0)
        have h1_le : 1 ≤ tMax / tInt := by omega
        have hms_lt : tMax / tInt - 1 < u32Mod := by omega
        have hraw_lt : step / tInt < u32Mod := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hs
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hint_lt rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32)
          (u32_sub hint_lt h1_32 h1_le) (wp_u32 hms_lt rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hi rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl copy_ok (const_u32_ok 0 h0_32)
          (by rw [u32_cmp_eq hi h0_32, hi_nz]) (wp_bool rfl rfl) ?_
        refine exec_assert_false rfl rfl rfl rfl move_ok ?_
        -- bb9: raw = step / t_int; raw < max_stage
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_div hs hi hi_pos)
          (wp_u32 hraw_lt rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hraw_lt rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hms_lt rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hraw_lt hms_lt)
          (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hlt : step / tInt < tMax / tInt - 1
        · have hmin : min (step / tInt) (tMax / tInt - 1) = step / tInt :=
            min_eq_left_nat (Nat.le_of_lt hlt)
          rw [decide_eq_true hlt, ite_eq_left (rfl : true = true), hmin]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hraw_lt rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · have hmin : min (step / tInt) (tMax / tInt - 1) = tMax / tInt - 1 :=
            min_eq_right_nat (Nat.le_of_not_lt hlt)
          rw [decide_eq_false hlt, ite_eq_right (by decide : ¬ false = true), hmin]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hms_lt rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl

private theorem ok_6 :
    (∀ args, ValidEntryArgs Captured.body_6 args →
      WellFormed (entryProgForBody Captured.program 6) { args := args }) ∧
    Spec.returns Captured.program 6 annealStageResult :=
  body_ok (defId := 6) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_6, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [annealStageResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_6 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_6, checkArgsMatch] at h

/-! ### Top-level verification theorem -/

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_0.1 args hv⟩
    | 1 =>
      have he : Captured.body_1 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_1.1 args hv⟩
    | 2 =>
      have he : Captured.body_2 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_2.1 args hv⟩
    | 3 =>
      have he : Captured.body_3 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_3.1 args hv⟩
    | 4 =>
      have he : Captured.body_4 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_4.1 args hv⟩
    | 5 =>
      have he : Captured.body_5 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_5.1 args hv⟩
    | 6 =>
      have he : Captured.body_6 = body := Option.some.inj found; subst body
      exact ⟨found, by decide, fun args hv _ => ok_6.1 args hv⟩
    | _ + 7 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ok_3.2, ok_4.2, ok_5.2, ok_6.2,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · -- 1a. radialDoublingIsTail characterization
      intro s1 s2 r
      unfold radialDoublingIsTail
      split <;> rename_i h
      · exact ⟨Or.inr rfl, fun hz => by omega, ⟨fun _ => h, fun _ => rfl⟩⟩
      · exact ⟨Or.inl rfl, fun _ => rfl, ⟨fun h1 => (by cases h1), fun hc => False.elim (h hc)⟩⟩
    · -- 1b. radialDoublingIsTail antitone in s2 (for s1 ≤ s2 ≤ s2' < u32Max)
      intro s1 s2 s2' r hlo hle hmax
      unfold radialDoublingIsTail
      by_cases h' : 0 < s1 ∧ s1 ≤ s2' ∧ s1 < u32Max ∧ s2' < u32Max ∧ 0 < r ∧ s2' * 1000 ≤ s1 * r
      · have h : 0 < s1 ∧ s1 ≤ s2 ∧ s1 < u32Max ∧ s2 < u32Max ∧ 0 < r ∧ s2 * 1000 ≤ s1 * r :=
          ⟨h'.1, hlo, h'.2.2.1, Nat.lt_of_le_of_lt hle hmax, h'.2.2.2.2.1,
            Nat.le_trans (Nat.mul_le_mul_right 1000 hle) h'.2.2.2.2.2⟩
        rw [ite_eq_left h', ite_eq_left h]
        exact Nat.le_refl 1
      · rw [ite_eq_right h']
        exact Nat.zero_le _
    · -- 2. heavyTailRoute
      intro hits valid needed exh
      unfold heavyTailRoute
      split <;> rename_i h
      · exact ⟨Or.inr rfl, ⟨fun _ => h, fun _ => rfl⟩⟩
      · exact ⟨Or.inl rfl, ⟨fun h1 => (by cases h1), fun hc => False.elim (h hc)⟩⟩
    · -- 3. tailGeometryIsLaplace
      intro hl hf
      unfold tailGeometryIsLaplace
      split <;> rename_i h
      · exact ⟨Or.inr rfl, ⟨fun _ => h, fun _ => rfl⟩⟩
      · exact ⟨Or.inl rfl, ⟨fun h1 => (by cases h1), fun hc => False.elim (h hc)⟩⟩
    · -- 4. imhAdmit
      intro a t m r e
      unfold imhAdmit
      split <;> rename_i h
      · exact ⟨Or.inr rfl, ⟨fun _ => h, fun _ => rfl⟩⟩
      · exact ⟨Or.inl rfl, ⟨fun h1 => (by cases h1), fun hc => False.elim (h hc)⟩⟩
    · -- 5. rescueDue
      intro step period
      refine ⟨?_, ?_, ?_⟩
      · unfold rescueDue
        split
        · exact Or.inr rfl
        · exact Or.inl rfl
      · unfold rescueDue; exact ite_eq_right (by omega)
      · unfold rescueDue
        split <;> rename_i h
        · exact ⟨fun _ => h, fun _ => rfl⟩
        · exact ⟨fun h1 => (by cases h1), fun hc => False.elim (h hc)⟩
    · -- 6. frozenThin affordability & maximality
      intro rem c d k
      refine ⟨fun hz => ?_, fun hc hd hk => ?_⟩
      · unfold frozenThin; exact ite_eq_left hz
      · unfold frozenThin
        have hnz : ¬ (c = 0 ∨ d = 0 ∨ k = 0) := by omega
        rw [ite_eq_right hnz]
        have hpos : 0 < c * d * k := Nat.mul_pos (Nat.mul_pos hc hd) hk
        have hmod := Nat.div_add_mod rem (c * d * k)
        have hlt := Nat.mod_lt rem hpos
        constructor
        · rw [Nat.mul_comm]; omega
        · rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (rem / (c * d * k))]; omega
    · -- 7a. annealStage zero and bounded
      intro step tInt tMax
      unfold annealStage
      split <;> rename_i h
      · exact ⟨fun _ => rfl, Nat.zero_le _⟩
      · exact ⟨fun hz => False.elim (h hz), min_le_right_nat _ _⟩
    · -- 7b. annealStage monotone in step
      intro s1 s2 tInt tMax hle
      unfold annealStage
      split
      · exact Nat.le_refl 0
      · have hdiv : s1 / tInt ≤ s2 / tInt := Nat.div_le_div_right hle
        exact min_le_min_right_nat _ hdiv
    · -- 7c. annealStage reaches m on final full interval
      intro tInt tMax hi hle
      unfold annealStage
      have hnz : ¬ (tInt = 0 ∨ tMax = 0) := by omega
      rw [ite_eq_right hnz, Nat.mul_div_cancel _ hi]
      exact min_eq_left_nat (Nat.le_refl _)

end Proof
