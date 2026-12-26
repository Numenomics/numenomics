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

/-! ### Scalars and steps -/

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)

private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)

private theorem words_lt_128 : words < 2 ^ 128 := by unfold words; decide
private theorem words_eq : intWidthModulus .i32 = words := rfl
private theorem words_pos : 0 < words := by unfold words; decide

private theorem h0_32 : 0 < words := by unfold words; decide
private theorem h1_32 : 1 < words := by unfold words; decide
private theorem h2_32 : 2 < words := by unfold words; decide

private theorem toNat32 {n : Nat} (h : n < words) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h words_lt_128)

private theorem ltMod32 {n : Nat} (h : n < words) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  rw [toNat32 h, words_eq]; exact h

private theorem checkVal_u32 {n : Nat} (h : n < words) :
    checkVal (u32Word n) (.int .i32 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod32 h)⟩

private theorem asU32 {v : Val} (h : checkVal v (.int .i32 false) = true) :
    ∃ n, v = u32Word n ∧ n < words := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, words_eq]
    exact Nat.mod_lt _ (by unfold words; decide)

private abbrev u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

private theorem toNat64 {n : Nat} (h : n < 2 ^ 64) : (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (by omega)

private theorem ltMod64 {n : Nat} (h : n < 2 ^ 64) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h]; exact h

private theorem decode_u32 {n : Nat} (h : n < words) :
    decodeScalar ⟨.i32, false, BitVec.ofNat 128 n⟩ = Int.ofNat n := by
  rw [decodeScalar_unsigned_of_lt (ltMod32 h), toNat32 h]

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

private theorem u32_cmp_eq {a b : Nat} (ha : a < words) (hb : b < words) :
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

private theorem u32_cmp_le {a b : Nat} (ha : a < words) (hb : b < words) :
    evalBinOp .le (u32Word a) (u32Word b) = .ok (.bool (decide (a ≤ b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b)
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_ge {a b : Nat} (ha : a < words) (hb : b < words) :
    evalBinOp .ge (u32Word a) (u32Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.2, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

private def b2n (b : Bool) : Nat := if b then 1 else 0

private theorem b2n_lt_words (b : Bool) : b2n b < words := by
  cases b <;> unfold b2n words <;> decide

private theorem bitAnd_b2n (a b : Bool) :
    evalBinOp .bitAnd (u32Word (b2n a)) (u32Word (b2n b)) = .ok (u32Word (b2n (a && b))) := by
  unfold u32Word
  rw [evalBinOp_bitAnd_eq .i32 false _ _ (ltMod32 (b2n_lt_words a)) (ltMod32 (b2n_lt_words b)),
    toNat32 (b2n_lt_words a), toNat32 (b2n_lt_words b)]
  cases a <;> cases b <;> rfl

private theorem widen {n : Nat} (h : n < words) :
    evalIntToIntCast (u32Word n) (.int .i64 false) = .ok (u64Word n) := by
  unfold u32Word u64Word
  rw [evalIntToIntCast_unsigned, toNat32 h, nmod (show n < intWidthModulus .i32 from h),
    nmod (show n < intWidthModulus .i64 from Nat.lt_trans h (by unfold words; decide))]

private theorem narrow {n : Nat} (h : n < words) :
    evalIntToIntCast (u64Word n) (.int .i32 false) = .ok (u32Word n) := by
  have h64 : n < 2 ^ 64 := Nat.lt_trans h (by unfold words; decide)
  unfold u32Word u64Word
  rw [evalIntToIntCast_unsigned, toNat64 h64, nmod (show n < intWidthModulus .i64 from h64),
    nmod (show n < intWidthModulus .i32 from h)]

private theorem mul64 {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : a * b < 2 ^ 64) :
    evalBinOp .mul (u64Word a) (u64Word b) = .ok (u64Word (a * b)) := by
  unfold u64Word
  rw [evalBinOp_mul_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb), toNat64 ha, toNat64 hb,
    nmod (show a * b < intWidthModulus .i64 from h)]

private theorem shr32 {a : Nat} (h : a < 2 ^ 64) :
    evalBinOp .shr (u64Word a) (.scalar ⟨.i32, true, BitVec.ofNat 128 32⟩) =
      .ok (u64Word (a / words)) := by
  unfold u64Word
  rw [evalBinOp_shr_unsigned_signed_rhs_eq .i64 .i32 (ltMod64 h) (by decide), toNat64 h]
  change Except.ok (u64Word (a >>> 32)) = _
  rw [Nat.shiftRight_eq_div_pow]
  rfl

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

private theorem const_u32_ok {tys : List MirTy} {ls : List LocalSlot}
    (n : Nat) (hn : n < words) :
    evalPrimitiveOperand tys ls entryMemory
      (.constant ⟨.int .i32 false, .scalar (BitVec.ofNat 128 n)⟩) =
      .ok (u32Word n, ls, entryMemory) := by
  unfold evalPrimitiveOperand evalOperandToSlot evalConstLit u32Word
  dsimp only
  rw [truncateBits_of_toNat_lt (ltMod32 hn)]
  simp [isPrimitiveReadableTy]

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
    {prev : Option Val} (hn : n < words)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (u32Word n))) = some ls') :
    writePlace ls entryMemory i (.int .i32 false) (u32Word n) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [checkVal_u32 hn, hslot, hset]; rfl

private theorem wp_u64 {ls ls' : List LocalSlot} {i n : Nat}
    {prev : Option Val} (hn : n < 2 ^ 64)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (u64Word n))) = some ls') :
    writePlace ls entryMemory i (.int .i64 false) (u64Word n) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [show checkVal (u64Word n) (.int .i64 false) = true from
    checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod64 hn)⟩, hslot, hset]; rfl

private theorem wp_bool {ls ls' : List LocalSlot} {i : Nat} {b : Bool}
    {prev : Option Val}
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some (.bool b))) = some ls') :
    writePlace ls entryMemory i .bool (.bool b) = .ok (ls', entryMemory) := by
  unfold writePlace
  rw [show checkVal (.bool b) .bool = true from rfl, hslot, hset]; rfl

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

private theorem cast_bool_u32_ok {tys : List MirTy} {ls ls' : List LocalSlot} {i : Nat}
    {ty : MirTy} {b : Bool}
    (hty : Trusted.MirSemantics.getElem? tys i = some .bool := by rfl)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate (some (.bool b))) := by rfl)
    (hset : Trusted.MirSemantics.setElem? ls i (liveUninitSlot .bool) = some ls' := by rfl) :
    evalRvalue tys ls entryMemory ty (.cast .intToInt (.move ⟨i, []⟩) (.int .i32 false)) =
      .ok (u32Word (b2n b), ls', entryMemory) := by
  unfold evalRvalue evalOperandToSlot
  simp [hty, hslot, hset, isIntLikeTy, evalIntToIntCast_bool, u32Word, b2n]

/-! ### Body 0: `symmetry_choice` -/

private theorem exec_body_0 (word n : Nat) (hw : word < words) (hn : n < words) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0 [u32Word word, u32Word n] 0
        Captured.body_0.locals))
      (u32Word (choice word n)) := by
  have h64 : words < 2 ^ 64 := by unfold words; decide
  have hw64 := Nat.lt_trans hw h64
  have hn64 := Nat.lt_trans hn h64
  have hprod : word * n < words * words :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left word (Nat.le_of_lt hn))
      (Nat.mul_lt_mul_of_pos_right hw (by unfold words; decide))
  have hprod64 : word * n < 2 ^ 64 := by
    refine Nat.lt_of_lt_of_le hprod ?_
    unfold words; decide
  have hc : word * n / words < words := (Nat.div_lt_iff_lt_mul words_pos).mpr hprod
  have hinit : initLocalsLoop Captured.body_0 [u32Word word, u32Word n] 0
        Captured.body_0.locals =
      [.immediate none, .immediate (some (u32Word word)), .immediate (some (u32Word n)),
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold choice
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hw rfl rfl) ?_
  refine exec_assign rfl rfl rfl (cast_ok (widen hw)) (wp_u64 hw64 rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
  refine exec_assign rfl rfl rfl (cast_ok (widen hn)) (wp_u64 hn64 rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (mul64 hw64 hn64 hprod64)
    (wp_u64 hprod64 rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok rfl (shr32 hprod64)
    (wp_u64 (Nat.lt_trans hc h64) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl (cast_ok (narrow hc)) (wp_u32 hc rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  exact exec_return rfl rfl rfl rfl rfl

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 choiceResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [choiceResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_0 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

/-! ### Body 1: `imh_before_symmetry_gate` -/

private theorem exec_body_1 (se mm nb pt ofix elig : Nat)
    (hse : se < words) (hmm : mm < words) (hnb : nb < words)
    (hpt : pt < words) (hofix : ofix < words) (helig : elig < words) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1
        [u32Word se, u32Word mm, u32Word nb, u32Word pt, u32Word ofix, u32Word elig]
        0 Captured.body_1.locals))
      (u32Word (imhBeforeSymmetry se mm nb pt ofix elig)) := by
  have hinit : initLocalsLoop Captured.body_1
        [u32Word se, u32Word mm, u32Word nb, u32Word pt, u32Word ofix, u32Word elig]
        0 Captured.body_1.locals =
      [.immediate none,
       .immediate (some (u32Word se)), .immediate (some (u32Word mm)),
       .immediate (some (u32Word nb)), .immediate (some (u32Word pt)),
       .immediate (some (u32Word ofix)), .immediate (some (u32Word elig)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead] := by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  have hres :
      b2n ((((((decide (se = 0) && decide (mm = 0)) && decide (nb = 1)) && decide (pt = 0)) &&
        decide (ofix = 1)) && decide (elig = 1))) =
      imhBeforeSymmetry se mm nb pt ofix elig := by
    unfold b2n imhBeforeSymmetry
    by_cases h1 : se = 0 <;> by_cases h2 : mm = 0 <;> by_cases h3 : nb = 1 <;>
      by_cases h4 : pt = 0 <;> by_cases h5 : ofix = 1 <;> by_cases h6 : elig = 1 <;>
      simp [h1, h2, h3, h4, h5, h6]
  rw [← hres]
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hse rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hse h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hmm rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hmm h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hnb rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq hnb h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hpt rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq hpt h0_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hofix rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq hofix h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 helig rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq helig h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  exact exec_return rfl rfl rfl rfl rfl

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 imhBeforeSymmetryResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4, v5], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2.1
      obtain ⟨a5, rfl, ha5⟩ := asU32 h.2.2.2.2.2
      simp only [imhBeforeSymmetryResult, u32Word,
        toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3, toNat32 ha4, toNat32 ha5]
      exact exec_body_1 a0 a1 a2 a3 a4 a5 ha0 ha1 ha2 ha3 ha4 ha5
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _, h =>
      simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

/-! ### Body 2: `symmetrize_metric_use_dense` -/

private theorem exec_body_2 (ad hd d md : Nat)
    (had : ad < words) (hhd : hd < words) (hd_lt : d < words) (hmd : md < words) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u32Word ad, u32Word hd, u32Word d, u32Word md] 0 Captured.body_2.locals))
      (u32Word (symmetrizeMetricUseDense ad hd d md)) := by
  have hinit : initLocalsLoop Captured.body_2
        [u32Word ad, u32Word hd, u32Word d, u32Word md] 0 Captured.body_2.locals =
      [.immediate none,
       .immediate (some (u32Word ad)), .immediate (some (u32Word hd)),
       .immediate (some (u32Word d)), .immediate (some (u32Word md)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  have hres :
      b2n ((((decide (ad = 1) && decide (hd = 1)) && decide (2 ≤ d)) && decide (d ≤ md))) =
      symmetrizeMetricUseDense ad hd d md := by
    unfold b2n symmetrizeMetricUseDense
    by_cases h1 : ad = 1 <;> by_cases h2 : hd = 1 <;> by_cases h3 : 2 ≤ d <;>
      by_cases h4 : d ≤ md <;> simp [h1, h2, h3, h4]
  rw [← hres]
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 had rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq had h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hhd rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq hhd h1_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hd_lt rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 2 h2_32) (u32_cmp_ge hd_lt h2_32)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hd_lt rfl rfl) ?_
  refine exec_storage_live rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hmd rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hd_lt hmd)
    (wp_bool rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign rfl rfl rfl cast_bool_u32_ok (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (bitAnd_b2n _ _)
    (wp_u32 (b2n_lt_words _) rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  exact exec_return rfl rfl rfl rfl rfl

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 symmetrizeMetricUseDenseResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [symmetrizeMetricUseDenseResult, u32Word,
        toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_2 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h =>
      simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

/-! ### The choice is an index, and uniform up to one word -/

private theorem ceil_le {a n w : Nat} (hn : 0 < n) : (a + (n - 1)) / n ≤ w ↔ a ≤ w * n := by
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hn, Nat.succ_mul]
  omega

private theorem choice_iff {word n k : Nat} (hn : 0 < n) :
    choice word n = k ↔ firstWord n k ≤ word ∧ word < firstWord n (k + 1) := by
  have h1 : k ≤ choice word n ↔ firstWord n k ≤ word := by
    unfold choice firstWord
    rw [Nat.le_div_iff_mul_le words_pos, ceil_le hn]
  have h2 : k + 1 ≤ choice word n ↔ firstWord n (k + 1) ≤ word := by
    unfold choice firstWord
    rw [Nat.le_div_iff_mul_le words_pos, ceil_le hn]
  omega

private theorem range_length {n k : Nat} (hn : 0 < n) :
    firstWord n k + words / n ≤ firstWord n (k + 1) ∧
      firstWord n (k + 1) ≤ firstWord n k + words / n + 1 := by
  have hc : firstWord n k * n ≤ k * words + (n - 1) := Nat.div_mul_le_self _ _
  have hc' : k * words ≤ firstWord n k * n := (ceil_le hn).mp (Nat.le_refl _)
  have hq : words / n * n ≤ words := Nat.div_mul_le_self _ _
  have hq' : words < (words / n + 1) * n := (Nat.div_lt_iff_lt_mul hn).mp (Nat.lt_succ_self _)
  have hs : (k + 1) * words = k * words + words := Nat.succ_mul k words
  rw [Nat.succ_mul] at hq'
  constructor
  · show _ ≤ ((k + 1) * words + (n - 1)) / n
    rw [Nat.le_div_iff_mul_le hn, Nat.add_mul, hs]
    omega
  · show ((k + 1) * words + (n - 1)) / n ≤ _
    rw [ceil_le hn, hs, Nat.succ_mul, Nat.add_mul]
    omega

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
    | _ + 3 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ?_, fun word n k hn => choice_iff hn, ?_,
      fun n k hn => range_length hn, ?_, ?_⟩
    · intro word n hw hn
      unfold choice
      rw [Nat.div_lt_iff_lt_mul words_pos, Nat.mul_comm n words]
      exact Nat.mul_lt_mul_of_pos_right hw hn
    · intro n hn
      constructor
      · unfold firstWord
        rw [Nat.zero_mul, Nat.zero_add]
        exact Nat.div_eq_of_lt (by omega)
      · unfold firstWord
        refine Nat.le_antisymm ((ceil_le hn).mpr (Nat.le_of_eq (Nat.mul_comm n words))) ?_
        rw [Nat.le_div_iff_mul_le hn, Nat.mul_comm words n]
        omega
    · intro se mm nb pt ofix elig
      unfold imhBeforeSymmetry
      split <;> simp_all <;> omega
    · intro ad hd d md
      unfold symmetrizeMetricUseDense
      split <;> simp_all <;> omega

end Proof
