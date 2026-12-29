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

/-! ### Scalar helpers (`u32`) -/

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

private theorem asU32 {v : Val} (h : checkVal v (.int .i32 false) = true) :
    ∃ n, v = u32Word n ∧ n < u32Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits, u32Mod_eq]
    exact Nat.mod_lt _ (by unfold u32Mod; decide)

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

/-! ### `evalBinOp` lemmas for `u32` -/

private theorem u32_cmp_lt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .lt (u32Word a) (u32Word b) = .ok (.bool (decide (a < b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a < Int.ofNat b) = decide (a < b)
  by_cases h : a < b
  · rw [decide_eq_true ((int_ofNat_lt_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_gt {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .gt (u32Word a) (u32Word b) = .ok (.bool (decide (b < a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat b < Int.ofNat a) = decide (b < a)
  by_cases h : b < a
  · rw [decide_eq_true ((int_ofNat_lt_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff b a).1 h')), decide_eq_false h]

private theorem u32_cmp_le {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .le (u32Word a) (u32Word b) = .ok (.bool (decide (a ≤ b))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.1, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  change decide (Int.ofNat a ≤ Int.ofNat b) = decide (a ≤ b)
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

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

private theorem h0_32 : 0 < u32Mod := by unfold u32Mod; decide
private theorem h1_32 : 1 < u32Mod := by unfold u32Mod; decide

/-! ### Body 0: `v09_etree_parent_acyclic` -/

private theorem exec_body_0 (col parent dim : Nat)
    (hcol : col < u32Mod) (hpar : parent < u32Mod) (hdim : dim < u32Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0
        [u32Word col, u32Word parent, u32Word dim] 0 Captured.body_0.locals))
      (u32Word (etreeParentAcyclic col parent dim)) := by
  have hret0 : ∀ (l7 l10 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      Executes Captured.body_0
        (mkState 7 0 [
          .immediate none, .immediate (some (u32Word col)),
          .immediate (some (u32Word parent)), .immediate (some (u32Word dim)),
          .immediate none, .dead, .dead, l7, .dead, .dead, l10, .dead, .dead])
        (u32Word 0) := by
    intro l7 l10 hd7 hd10
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_0.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_0
      [u32Word col, u32Word parent, u32Word dim] 0 Captured.body_0.locals =
      [.immediate none, .immediate (some (u32Word col)),
       .immediate (some (u32Word parent)), .immediate (some (u32Word dim)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hcol rfl rfl) ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hdim rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hcol hdim) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold etreeParentAcyclic
  by_cases hcd : col < dim
  · rw [decide_eq_true hcd, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hcol rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hpar rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hcol hpar) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hcp : col < parent
    · rw [decide_eq_true hcp, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hpar rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hdim rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hpar hdim) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hpd : parent ≤ dim
      · rw [decide_eq_true hpd, ite_eq_left (rfl : true = true),
          ite_eq_left (by simp [hcd, hcp, hpd])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_0.locals)) (wp_u32 h1_32 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hpd, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [hpd])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) rfl rfl
    · rw [decide_eq_false hcp, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hcp])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead rfl rfl
  · rw [decide_eq_false hcd, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hcd])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead rfl rfl

/-! ### Body 1: `v09_csc_col_span_valid` -/

private theorem exec_body_1 (s e nnz : Nat)
    (hs : s < u32Mod) (he : e < u32Mod) (hn : nnz < u32Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1
        [u32Word s, u32Word e, u32Word nnz] 0 Captured.body_1.locals))
      (u32Word (cscColSpanValid s e nnz)) := by
  have hret0 : ∀ (l7 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      Executes Captured.body_1
        (mkState 5 0 [
          .immediate none, .immediate (some (u32Word s)),
          .immediate (some (u32Word e)), .immediate (some (u32Word nnz)),
          .immediate none, .dead, .dead, l7, .dead, .dead])
        (u32Word 0) := by
    intro l7 hd7
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_1.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_1
      [u32Word s, u32Word e, u32Word nnz] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u32Word s)),
       .immediate (some (u32Word e)), .immediate (some (u32Word nnz)),
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hs he) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold cscColSpanValid
  by_cases hse : s < e
  · rw [decide_eq_true hse, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le he hn) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hen : e ≤ nnz
    · rw [decide_eq_true hen, ite_eq_left (rfl : true = true),
        ite_eq_left (by simp [hse, hen])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_1.locals)) (wp_u32 h1_32 rfl rfl) ?_
      refine exec_goto rfl rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      exact exec_return rfl rfl rfl rfl rfl
    · rw [decide_eq_false hen, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hen])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) rfl
  · rw [decide_eq_false hse, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hse])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead rfl

/-! ### Body 2: `v09_arrowhead_blocks_disjoint` -/

private theorem exec_body_2 (l h t m : Nat)
    (hl : l < u32Mod) (hh : h < u32Mod) (ht : t < u32Mod) (hm : m < u32Mod) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u32Word l, u32Word h, u32Word t, u32Word m] 0 Captured.body_2.locals))
      (u32Word (arrowheadBlocksDisjoint l h t m)) := by
  have hret0 : ∀ (l7 l9 l12 l15 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l9 = .ok entryMemory →
      deallocateLocal entryMemory l12 = .ok entryMemory →
      deallocateLocal entryMemory l15 = .ok entryMemory →
      Executes Captured.body_2
        (mkState 11 0 [
          .immediate none, .immediate (some (u32Word l)),
          .immediate (some (u32Word h)), .immediate (some (u32Word t)),
          .immediate (some (u32Word m)),
          .immediate none, .dead, l7, .dead, l9, .dead, .dead,
          l12, .dead, .dead, l15, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l7 l9 l12 l15 hd7 hd9 hd12 hd15
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_2.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd15) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd12) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd9) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_2
      [u32Word l, u32Word h, u32Word t, u32Word m] 0 Captured.body_2.locals =
      [.immediate none, .immediate (some (u32Word l)),
       .immediate (some (u32Word h)), .immediate (some (u32Word t)),
       .immediate (some (u32Word m)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hl rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hl h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold arrowheadBlocksDisjoint
  by_cases hl0 : 0 < l
  · rw [decide_eq_true hl0, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hh h0_32) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hh0 : 0 < h
    · rw [decide_eq_true hh0, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hh hm) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hhm : h ≤ m
      · rw [decide_eq_true hhm, ite_eq_left (rfl : true = true)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hl rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hl ht) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hlt : l ≤ t
        · rw [decide_eq_true hlt, ite_eq_left (rfl : true = true)]
          have hsub_lt : t - l < u32Mod := by omega
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hh rfl rfl) ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
          refine exec_storage_live rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl rfl (wp_u32 hl rfl rfl) ?_
          refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_sub ht hl hlt) (wp_u32 hsub_lt rfl rfl) ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_eq hh hsub_lt) (wp_bool rfl rfl) ?_
          refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
          by_cases hht : h = t - l
          · rw [decide_eq_true hht, ite_eq_left (rfl : true = true),
              ite_eq_left (by simp only [hht, beq_self_eq_true, Bool.and_self])]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_2.locals)) (wp_u32 h1_32 rfl rfl) ?_
            refine exec_goto rfl rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            exact exec_return rfl rfl rfl rfl rfl
          · rw [decide_eq_false hht, ite_eq_right (by decide : ¬ false = true),
              ite_eq_right (by simp [hht])]
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_storage_dead rfl rfl rfl ?_
            refine exec_goto rfl rfl rfl rfl ?_
            exact hret0 (.immediate none) (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl rfl
        · rw [decide_eq_false hlt, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (by simp [hlt])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) .dead rfl rfl rfl rfl
      · rw [decide_eq_false hhm, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [hhm])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead .dead rfl rfl rfl rfl
    · rw [decide_eq_false hh0, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hh0])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead .dead rfl rfl rfl rfl
  · rw [decide_eq_false hl0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hl0])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead .dead rfl rfl rfl rfl

/-! ### Body 3: `v09_banded_lower_slot_valid` -/

private theorem exec_body_3 (r c d bw : Nat)
    (hr : r < u32Mod) (hc : c < u32Mod) (hd : d < u32Mod) (hbw : bw < u32Mod) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3
        [u32Word r, u32Word c, u32Word d, u32Word bw] 0 Captured.body_3.locals))
      (u32Word (bandedLowerSlotValid r c d bw)) := by
  have hret0 : ∀ (l8 l11 l14 : LocalSlot),
      deallocateLocal entryMemory l8 = .ok entryMemory →
      deallocateLocal entryMemory l11 = .ok entryMemory →
      deallocateLocal entryMemory l14 = .ok entryMemory →
      Executes Captured.body_3
        (mkState 9 0 [
          .immediate none, .immediate (some (u32Word r)),
          .immediate (some (u32Word c)), .immediate (some (u32Word d)),
          .immediate (some (u32Word bw)),
          .immediate none, .dead, .dead, l8, .dead, .dead, l11, .dead, .dead,
          l14, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l8 l11 l14 hd8 hd11 hd14
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_3.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd14) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd11) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd8) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_3
      [u32Word r, u32Word c, u32Word d, u32Word bw] 0 Captured.body_3.locals =
      [.immediate none, .immediate (some (u32Word r)),
       .immediate (some (u32Word c)), .immediate (some (u32Word d)),
       .immediate (some (u32Word bw)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_3, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hc hd) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold bandedLowerSlotValid
  by_cases hcd : c < d
  · rw [decide_eq_true hcd, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hr hd) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hrd : r < d
    · rw [decide_eq_true hrd, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hc hr) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hcr : c ≤ r
      · rw [decide_eq_true hcr, ite_eq_left (rfl : true = true)]
        have hsub_lt : r - c < u32Mod := by omega
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_sub hr hc hcr) (wp_u32 hsub_lt rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hbw rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le hsub_lt hbw) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hdiff : r - c ≤ bw
        · rw [decide_eq_true hdiff, ite_eq_left (rfl : true = true),
            ite_eq_left (by simp [hcd, hrd, hcr, hdiff])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_3.locals)) (wp_u32 h1_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false hdiff, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (by simp [hdiff])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false hcr, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [hcr])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false hrd, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hrd])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false hcd, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hcd])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead rfl rfl rfl

/-! ### Body 4: `v09_takahashi_offdiag_valid` -/

private theorem exec_body_4 (j k d s e nnz : Nat)
    (hj : j < u32Mod) (hk : k < u32Mod) (hd : d < u32Mod)
    (hs : s < u32Mod) (he : e < u32Mod) (hn : nnz < u32Mod) :
    Executes Captured.body_4
      (mkState 0 0 (initLocalsLoop Captured.body_4
        [u32Word j, u32Word k, u32Word d, u32Word s, u32Word e, u32Word nnz]
        0 Captured.body_4.locals))
      (u32Word (takahashiOffdiagValid j k d s e nnz)) := by
  have hret0 : ∀ (l10 l13 l16 : LocalSlot),
      deallocateLocal entryMemory l10 = .ok entryMemory →
      deallocateLocal entryMemory l13 = .ok entryMemory →
      deallocateLocal entryMemory l16 = .ok entryMemory →
      Executes Captured.body_4
        (mkState 9 0 [
          .immediate none, .immediate (some (u32Word j)),
          .immediate (some (u32Word k)), .immediate (some (u32Word d)),
          .immediate (some (u32Word s)), .immediate (some (u32Word e)),
          .immediate (some (u32Word nnz)),
          .immediate none, .dead, .dead, l10, .dead, .dead,
          l13, .dead, .dead, l16, .dead, .dead])
        (u32Word 0) := by
    intro l10 l13 l16 hd10 hd13 hd16
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_4.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd16) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd13) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd10) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_4
      [u32Word j, u32Word k, u32Word d, u32Word s, u32Word e, u32Word nnz]
      0 Captured.body_4.locals =
      [.immediate none, .immediate (some (u32Word j)),
       .immediate (some (u32Word k)), .immediate (some (u32Word d)),
       .immediate (some (u32Word s)), .immediate (some (u32Word e)),
       .immediate (some (u32Word nnz)),
       .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_4, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hj rfl rfl) ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hk rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hj hk) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold takahashiOffdiagValid
  by_cases hjk : j < k
  · rw [decide_eq_true hjk, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hk rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hd rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hk hd) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hkd : k < d
    · rw [decide_eq_true hkd, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_lt hs he) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hse : s < e
      · rw [decide_eq_true hse, ite_eq_left (rfl : true = true)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hn rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le he hn) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hen : e ≤ nnz
        · rw [decide_eq_true hen, ite_eq_left (rfl : true = true),
            ite_eq_left (by simp [hjk, hkd, hse, hen])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_4.locals)) (wp_u32 h1_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false hen, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (by simp [hen])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false hse, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [hse])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false hkd, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hkd])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false hjk, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hjk])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead rfl rfl rfl

/-! ### Top-level wrappers & `verify` -/

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 etreeParentAcyclicResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [etreeParentAcyclicResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_0 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 cscColSpanValidResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [cscColSpanValidResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_1 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 arrowheadBlocksDisjointResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [arrowheadBlocksDisjointResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_2 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

private theorem ok_3 :
    (∀ args, ValidEntryArgs Captured.body_3 args →
      WellFormed (entryProgForBody Captured.program 3) { args := args }) ∧
    Spec.returns Captured.program 3 bandedLowerSlotValidResult :=
  body_ok (defId := 3) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_3, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [bandedLowerSlotValidResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_3 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h

private theorem ok_4 :
    (∀ args, ValidEntryArgs Captured.body_4 args →
      WellFormed (entryProgForBody Captured.program 4) { args := args }) ∧
    Spec.returns Captured.program 4 takahashiOffdiagValidResult :=
  body_ok (defId := 4) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4, v5], h =>
      simp only [ValidEntryArgs, Captured.body_4, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2.1
      obtain ⟨a5, rfl, ha5⟩ := asU32 h.2.2.2.2.2
      simp only [takahashiOffdiagValidResult, u32Word, toNat32 ha0, toNat32 ha1,
        toNat32 ha2, toNat32 ha3, toNat32 ha4, toNat32 ha5]
      exact exec_body_4 a0 a1 a2 a3 a4 a5 ha0 ha1 ha2 ha3 ha4 ha5
    | [], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_, _, _, _, _], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _, h =>
      simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h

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
    | _ + 5 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ok_3.2, ok_4.2, ?_, ?_, ?_, ?_, ?_⟩
    -- 1. etreeParentAcyclic invariants
    · intro col parent dim
      unfold etreeParentAcyclic
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hd; simp [hd]
      · intro hpc; simp [Nat.not_lt_of_ge hpc]
      · intro hdp; simp [Nat.not_le_of_gt hdp]
      · constructor
        · intro h
          by_cases hc : (decide (col < dim) && decide (col < parent) && decide (parent ≤ dim)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            omega
          · simp [hc] at h
        · intro ⟨hcd, hpar⟩
          have hcp : col < parent := by omega
          have hpd : parent ≤ dim := by omega
          simp [hcd, hcp, hpd]
    -- 2. cscColSpanValid invariants
    · intro s e nnz
      unfold cscColSpanValid
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hn
        subst hn
        by_cases hse : s < e
        · have he0 : ¬ e ≤ 0 := by omega
          simp [hse, he0]
        · simp [hse]
      · intro hes; simp [Nat.not_lt_of_ge hes]
      · intro hne; simp [Nat.not_le_of_gt hne]
      · constructor
        · intro h
          by_cases hc : (decide (s < e) && decide (e ≤ nnz)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            exact hc
          · simp [hc] at h
        · intro ⟨hse, hen⟩
          simp [hse, hen]
      · intro h
        by_cases hc : (decide (s < e) && decide (e ≤ nnz)) = true
        · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
          omega
        · simp [hc] at h
    -- 3. arrowheadBlocksDisjoint invariants
    · intro l h t m
      unfold arrowheadBlocksDisjoint
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hl0; simp [hl0]
      · intro hh0; simp [hh0]
      · intro hmh; simp [Nat.not_le_of_gt hmh]
      · constructor
        · intro h1
          by_cases hc : (decide (0 < l) && decide (0 < h) && decide (h ≤ m) &&
              decide (l ≤ t) && (h == t - l)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
            omega
          · simp [hc] at h1
        · intro ⟨hl0, hh0, hhm, hsum⟩
          have hlt : l ≤ t := by omega
          have hheq : h = t - l := by omega
          simp [hl0, hh0, hhm, hlt, hheq]
          omega
      · intro h1 i j hi hj
        by_cases hc : (decide (0 < l) && decide (0 < h) && decide (h ≤ m) &&
            decide (l ≤ t) && (h == t - l)) = true
        · simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
          omega
        · simp [hc] at h1
    -- 4. bandedLowerSlotValid invariants
    · intro r c d bw
      unfold bandedLowerSlotValid
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hrc; simp [Nat.not_le_of_gt hrc]
      · intro hdr; simp [Nat.not_lt_of_ge hdr]
      · constructor
        · intro h1
          by_cases hc : (decide (c < d) && decide (r < d) && decide (c ≤ r) &&
              decide (r - c ≤ bw)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            omega
          · simp [hc] at h1
            omega
        · intro ⟨hcd, hrd, hcr, hrbw⟩
          have hsub : r - c ≤ bw := by omega
          simp [hcd, hrd, hcr, hsub]
      · intro hbw
        subst hbw
        constructor
        · intro h1
          by_cases hc : (decide (c < d) && decide (r < d) && decide (c ≤ r) &&
              decide (r - c ≤ 0)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            omega
          · simp [hc] at h1
            omega
        · intro ⟨hcd, hrc⟩
          subst hrc
          simp [hcd]
    -- 5. takahashiOffdiagValid invariants
    · intro j k d s e nnz
      unfold takahashiOffdiagValid
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hkj; simp [Nat.not_lt_of_ge hkj]
      · intro hdk; simp [Nat.not_lt_of_ge hdk]
      · intro hes; simp [Nat.not_lt_of_ge hes]
      · constructor
        · intro h1
          by_cases hc : (decide (j < k) && decide (k < d) && decide (s < e) &&
              decide (e ≤ nnz)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
            exact ⟨hc.1.1.1, hc.1.1.2, hc.1.2, hc.2⟩
          · simp [hc] at h1
        · intro ⟨hjk, hkd, hse, hen⟩
          simp [hjk, hkd, hse, hen]
      · intro h1
        by_cases hc : (decide (j < k) && decide (k < d) && decide (s < e) &&
            decide (e ≤ nnz)) = true
        · simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
          omega
        · simp [hc] at h1

end Proof
