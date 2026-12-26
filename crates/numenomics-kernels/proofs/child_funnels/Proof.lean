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

/-! ### Scalar helpers -/

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)

private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)

private theorem u32Mod_lt_128 : u32Mod < 2 ^ 128 := by unfold u32Mod; decide

private theorem u32Mod_eq : intWidthModulus .i32 = u32Mod := rfl

private theorem toNat32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h u32Mod_lt_128)

private theorem ltMod32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  rw [toNat32 h, u32Mod_eq]; exact h

private theorem checkVal_u32 {n : Nat} (h : n < u32Mod) :
    checkVal (u32Word n) (.int .i32 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod32 h)⟩

private theorem u64Mod_lt_128 : u64Mod < 2 ^ 128 := by unfold u64Mod; decide

private theorem u64Mod_eq : intWidthModulus .i64 = u64Mod := rfl

private theorem toNat64 {n : Nat} (h : n < u64Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h u64Mod_lt_128)

private theorem ltMod64 {n : Nat} (h : n < u64Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h, u64Mod_eq]; exact h

private theorem checkVal_u64 {n : Nat} (h : n < u64Mod) :
    checkVal (u64Word n) (.int .i64 false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (ltMod64 h)⟩

private theorem asU64 {v : Val} (h : checkVal v (.int .i64 false) = true) :
    ∃ n, v = u64Word n ∧ n < u64Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u64Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, u64Mod_eq]
    exact Nat.mod_lt _ (by unfold u64Mod; decide)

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

private theorem u64_cmp_gt {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .gt (u64Word a) (u64Word b) = .ok (.bool (decide (b < a))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.2.1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  by_cases h : b < a
  · rw [decide_eq_true ((int_ofNat_lt_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff b a).1 h')), decide_eq_false h]

private theorem u64_cmp_lt {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .lt (u64Word a) (u64Word b) = .ok (.bool (decide (a < b))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : a < b
  · rw [decide_eq_true ((int_ofNat_lt_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff a b).1 h')), decide_eq_false h]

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

private theorem u64_cmp_ge {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .ge (u64Word a) (u64Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.2.2, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b ≤ Int.ofNat a) = decide (b ≤ a)
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

private theorem u64_cmp_le {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) :
    evalBinOp .le (u64Word a) (u64Word b) = .ok (.bool (decide (a ≤ b))) := by
  unfold u64Word
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.1, decode_u64 ha, decode_u64 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b)
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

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

private theorem u64_add {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) (hfit : a + b < u64Mod) :
    evalBinOp .add (u64Word a) (u64Word b) = .ok (u64Word (a + b)) := by
  unfold u64Word
  rw [evalBinOp_add_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  rw [toNat64 ha, toNat64 hb, nmod (show a + b < intWidthModulus .i64 from hfit)]

private theorem u64_sub {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) (hle : b ≤ a) :
    evalBinOp .sub (u64Word a) (u64Word b) = .ok (u64Word (a - b)) := by
  unfold u64Word
  rw [evalBinOp_sub_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  rw [toNat64 ha, toNat64 hb, u64Mod_eq]
  have hSum : a + (u64Mod - b) = (a - b) + u64Mod := by omega
  have hSubLt : a - b < u64Mod := by omega
  have hMod : Nat.mod ((a - b) + u64Mod) u64Mod = a - b := by
    change ((a - b) + u64Mod) % u64Mod = a - b
    rw [Nat.add_mod_right, Nat.mod_eq_of_lt hSubLt]
  rw [hSum, hMod]

private theorem u64_mul {a b : Nat} (ha : a < u64Mod) (hb : b < u64Mod) (hfit : a * b < u64Mod) :
    evalBinOp .mul (u64Word a) (u64Word b) = .ok (u64Word (a * b)) := by
  unfold u64Word
  rw [evalBinOp_mul_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  rw [toNat64 ha, toNat64 hb, nmod (show a * b < intWidthModulus .i64 from hfit)]

/-! ### Steps of MIR Profile v1 -/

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

/-- Run storage markers, copies of `u64` locals and jumps up to the next operation. -/
local macro "straight" : tactic => `(tactic| repeat first
  | refine exec_storage_dead rfl rfl rfl ?_
  | refine exec_storage_live rfl rfl rfl ?_
  | refine exec_assign rfl rfl rfl rfl (wp_u64 (by assumption) rfl rfl) ?_
  | refine exec_goto rfl rfl rfl rfl ?_
  | exact exec_return rfl rfl rfl rfl rfl)

/-- Follow the branch taken when the condition of `h` holds, or does not. -/
local macro "branch_true" h:term : tactic => `(tactic|
  (rw [decide_eq_true $h, ite_eq_left (rfl : true = true)]; straight))
local macro "branch_false" h:term : tactic => `(tactic|
  (rw [decide_eq_false $h, ite_eq_right (by decide : ¬ false = true)]; straight))

private theorem zero32 : 0 < u32Mod := by unfold u32Mod; decide
private theorem one32 : 1 < u32Mod := by unfold u32Mod; decide
private theorem zero64 : 0 < u64Mod := by unfold u64Mod; decide
private theorem one64 : 1 < u64Mod := by unfold u64Mod; decide
private theorem two64 : 2 < u64Mod := by unfold u64Mod; decide
private theorem four64 : 4 < u64Mod := by unfold u64Mod; decide
private theorem million64 : 1000000 < u64Mod := by unfold u64Mod; decide
private theorem limit64 : argLimit < u64Mod := by unfold argLimit u64Mod; decide
private theorem max64 : u64Max < u64Mod := by unfold u64Max u64Mod; decide


/-! ### `v06_probe_evals` -/

private theorem exec_body_0 (n k : Nat) (hn : n < u64Mod) (hk : k < u64Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0 [u64Word n, u64Word k] 0
        Captured.body_0.locals))
      (u64Word (probeEvals n k)) := by
  rw [show initLocalsLoop Captured.body_0 [u64Word n, u64Word k] 0 Captured.body_0.locals =
      [.immediate none, .immediate (some (u64Word n)), .immediate (some (u64Word k)), .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead] by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  unfold probeEvals
  straight
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok argLimit limit64) (u64_cmp_le hn limit64)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : n ≤ argLimit
  · branch_true h1
    refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok argLimit limit64)
      (u64_cmp_le hk limit64) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : k ≤ argLimit
    · rw [ite_eq_left (And.intro h1 h2)]
      have h3 : 2 * k < u64Mod := by unfold argLimit at h2; unfold u64Mod; omega
      have h4 : 2 * k + 1 < u64Mod := by unfold argLimit at h2; unfold u64Mod; omega
      have h5 : n * (2 * k + 1) < u64Mod := by
        refine Nat.lt_of_le_of_lt (Nat.mul_le_mul h1 (Nat.succ_le_succ (Nat.mul_le_mul_left 2 h2))) ?_
        unfold argLimit u64Mod; decide
      branch_true h2
      refine exec_assign_bin rfl rfl rfl (const_u64_ok 2 two64) move_ok (u64_mul two64 hk h3)
        (wp_u64 h3 rfl rfl) ?_
      straight
      refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 1 one64) (u64_add h3 one64 h4)
        (wp_u64 h4 rfl rfl) ?_
      straight
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_mul hn h4 h5)
        (wp_u64 h5 rfl rfl) ?_
      straight
    · rw [ite_eq_right (show ¬ (n ≤ argLimit ∧ k ≤ argLimit) from fun h' => h2 h'.2)]
      branch_false h2
      refine exec_assign rfl rfl rfl (const_u64_ok u64Max max64 (tys := Captured.body_0.locals))
        (wp_u64 max64 rfl rfl) ?_
      straight
  · rw [ite_eq_right (show ¬ (n ≤ argLimit ∧ k ≤ argLimit) from fun h' => h1 h'.1)]
    branch_false h1
    refine exec_assign rfl rfl rfl (const_u64_ok u64Max max64 (tys := Captured.body_0.locals))
      (wp_u64 max64 rfl rfl) ?_
    straight

/-! ### `v06_child_fit_affordable` -/

private theorem exec_body_1 (l c : Nat) (hl : l < u64Mod) (hc : c < u64Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1 [u64Word l, u64Word c] 0
        Captured.body_1.locals))
      (u32Word (fitAffordable l c)) := by
  rw [show initLocalsLoop Captured.body_1 [u64Word l, u64Word c] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u64Word l)), .immediate (some (u64Word c)), .dead,
       .dead, .dead, .dead, .immediate none] by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  have hd : l / 4 < u64Mod := Nat.lt_of_le_of_lt (Nat.div_le_self l 4) hl
  unfold fitAffordable
  straight
  refine exec_assign_bin rfl rfl rfl (const_u64_ok 4 four64) (const_u64_ok 0 zero64)
    (u64_cmp_eq four64 zero64) (wp_bool rfl rfl) ?_
  refine exec_assert_false rfl rfl rfl rfl move_ok ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 4 four64)
    (u64_div hl four64 (by decide)) (wp_u64 hd rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_le hc hd) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h : c ≤ l / 4
  · rw [ite_eq_left h]
    branch_true h
    refine exec_assign rfl rfl rfl (const_u32_ok 1 one32 (tys := Captured.body_1.locals))
      (wp_u32 one32 rfl rfl) ?_
    straight
  · rw [ite_eq_right h]
    branch_false h
    refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_1.locals))
      (wp_u32 zero32 rfl rfl) ?_
    straight

/-! ### `v06_child_funnels_admit` -/

private theorem exec_body_2 (c d b a : Nat) (hc : c < u64Mod) (hd : d < u64Mod)
    (hb : b < u64Mod) (ha : a < u64Mod) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u64Word c, u64Word d, u64Word b, u64Word a] 0 Captured.body_2.locals))
      (u32Word (admits c d b a)) := by
  rw [show initLocalsLoop Captured.body_2 [u64Word c, u64Word d, u64Word b, u64Word a] 0
        Captured.body_2.locals =
      [.immediate none, .immediate (some (u64Word c)), .immediate (some (u64Word d)),
       .immediate (some (u64Word b)), .immediate (some (u64Word a)), .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .immediate none] by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  have hq : b / 2 < u64Mod := Nat.lt_of_le_of_lt (Nat.div_le_self b 2) hb
  unfold admits
  straight
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 0 zero64) (u64_cmp_gt hc zero64)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h0 : 0 < c
  · branch_true h0
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_lt hc hd) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h1 : c < d
    · branch_true h1
      refine exec_assign_bin rfl rfl rfl (const_u64_ok 2 two64) (const_u64_ok 0 zero64)
        (u64_cmp_eq two64 zero64) (wp_bool rfl rfl) ?_
      refine exec_assert_false rfl rfl rfl rfl move_ok ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 2 two64)
        (u64_div hb two64 (by decide)) (wp_u64 hq rfl rfl) ?_
      straight
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_le ha hq) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h2 : a ≤ b / 2
      · rw [ite_eq_left (And.intro h0 (And.intro h1 h2))]
        branch_true h2
        refine exec_assign rfl rfl rfl (const_u32_ok 1 one32 (tys := Captured.body_2.locals))
          (wp_u32 one32 rfl rfl) ?_
        straight
      · rw [ite_eq_right (show ¬ (0 < c ∧ c < d ∧ a ≤ b / 2) from fun h' => h2 h'.2.2)]
        branch_false h2
        refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_2.locals))
          (wp_u32 zero32 rfl rfl) ?_
        straight
    · rw [ite_eq_right (show ¬ (0 < c ∧ c < d ∧ a ≤ b / 2) from fun h' => h1 h'.2.1)]
      branch_false h1
      refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_2.locals))
        (wp_u32 zero32 rfl rfl) ?_
      straight
  · rw [ite_eq_right (show ¬ (0 < c ∧ c < d ∧ a ≤ b / 2) from fun h' => h0 h'.1)]
    branch_false h0
    refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_2.locals))
      (wp_u32 zero32 rfl rfl) ?_
    straight

/-! ### `v06_child_funnels_worthwhile` -/

private theorem exec_body_3 (c s : Nat) (hc : c < u64Mod) (hs : s < u64Mod) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3 [u64Word c, u64Word s] 0
        Captured.body_3.locals))
      (u32Word (worthwhile c s)) := by
  rw [show initLocalsLoop Captured.body_3 [u64Word c, u64Word s] 0 Captured.body_3.locals =
      [.immediate none, .immediate (some (u64Word c)), .immediate (some (u64Word s)), .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] by
    simp [Captured.body_3, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  unfold worthwhile
  straight
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok argLimit limit64) (u64_cmp_le hc limit64)
    (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h1 : c ≤ argLimit
  · branch_true h1
    refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok argLimit limit64)
      (u64_cmp_le hs limit64) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h2 : s ≤ argLimit
    · have h3 : s * s < u64Mod := by
        refine Nat.lt_of_le_of_lt (Nat.mul_le_mul h2 h2) ?_
        unfold argLimit u64Mod; decide
      have h4 : c * (s * s) < u64Mod := by
        refine Nat.lt_of_le_of_lt (Nat.mul_le_mul h1 (Nat.mul_le_mul h2 h2)) ?_
        unfold argLimit u64Mod; decide
      branch_true h2
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_mul hs hs h3)
        (wp_u64 h3 rfl rfl) ?_
      straight
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_mul hc h3 h4)
        (wp_u64 h4 rfl rfl) ?_
      straight
      refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 1000000 million64)
        (u64_cmp_ge h4 million64) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases h5 : 1000000 ≤ c * (s * s)
      · rw [ite_eq_left (And.intro h1 (And.intro h2 h5))]
        branch_true h5
        refine exec_assign rfl rfl rfl (const_u32_ok 1 one32 (tys := Captured.body_3.locals))
          (wp_u32 one32 rfl rfl) ?_
        straight
      · rw [ite_eq_right (show ¬ (c ≤ argLimit ∧ s ≤ argLimit ∧ 1000000 ≤ c * (s * s)) from
          fun h' => h5 h'.2.2)]
        branch_false h5
        refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_3.locals))
          (wp_u32 zero32 rfl rfl) ?_
        straight
    · rw [ite_eq_right (show ¬ (c ≤ argLimit ∧ s ≤ argLimit ∧ 1000000 ≤ c * (s * s)) from
        fun h' => h2 h'.2.1)]
      branch_false h2
      refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_3.locals))
        (wp_u32 zero32 rfl rfl) ?_
      straight
  · rw [ite_eq_right (show ¬ (c ≤ argLimit ∧ s ≤ argLimit ∧ 1000000 ≤ c * (s * s)) from
      fun h' => h1 h'.1)]
    branch_false h1
    refine exec_assign rfl rfl rfl (const_u32_ok 0 zero32 (tys := Captured.body_3.locals))
      (wp_u32 zero32 rfl rfl) ?_
    straight

/-! ### Every valid entry returns the specified value -/

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 probeEvalsResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2
      simp only [probeEvalsResult, u64Word, toNat64 ha0, toNat64 ha1]
      exact exec_body_0 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 fitAffordableResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2
      simp only [fitAffordableResult, u64Word, toNat64 ha0, toNat64 ha1]
      exact exec_body_1 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 admitsResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU64 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU64 h.2.2.2
      simp only [admitsResult, u64Word, toNat64 ha0, toNat64 ha1, toNat64 ha2, toNat64 ha3]
      exact exec_body_2 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

private theorem ok_3 :
    (∀ args, ValidEntryArgs Captured.body_3 args →
      WellFormed (entryProgForBody Captured.program 3) { args := args }) ∧
    Spec.returns Captured.program 3 worthwhileResult :=
  body_ok (defId := 3) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_3, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2
      simp only [worthwhileResult, u64Word, toNat64 ha0, toNat64 ha1]
      exact exec_body_3 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h

/-! ### What the values mean -/

private theorem affordable_le {left cost : Nat} (h : fitAffordable left cost = 1) :
    cost ≤ left / 4 := by
  unfold fitAffordable at h
  by_cases h' : cost ≤ left / 4
  · exact h'
  · rw [ite_eq_right h'] at h; cases h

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
    | _ + 4 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ok_3.2, ?_, ?_, ?_, ?_⟩
    · intro left points directions hl h
      have hle := affordable_le h
      unfold probeEvals at hle
      by_cases h' : points ≤ argLimit ∧ directions ≤ argLimit
      · exact h'
      · rw [ite_eq_right h'] at hle
        unfold u64Max at hle
        unfold u64Mod at hl
        omega
    · intro left cost h
      have := affordable_le h
      omega
    · intro children dim before after
      unfold admits
      by_cases h : 0 < children ∧ children < dim ∧ after ≤ before / 2
      · rw [ite_eq_left h]
        exact ⟨fun _ => ⟨h.1, h.2.1, by omega⟩, fun _ => rfl⟩
      · rw [ite_eq_right h]
        exact ⟨fun h' => (by cases h'), fun h' => False.elim (h ⟨h'.1, h'.2.1, by omega⟩)⟩
    · intro children children' spread spread' hc hc' hs hs' h
      unfold worthwhile at h ⊢
      by_cases h' : children ≤ argLimit ∧ spread ≤ argLimit ∧ 1000000 ≤ children * (spread * spread)
      · exact ite_eq_left ⟨hc', hs',
          Nat.le_trans h'.2.2 (Nat.mul_le_mul hc (Nat.mul_le_mul hs hs))⟩
      · rw [ite_eq_right h'] at h; cases h

end Proof
