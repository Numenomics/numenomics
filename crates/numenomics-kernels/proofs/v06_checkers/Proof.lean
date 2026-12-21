module
prelude
public import Expected
import Init.Omega
import Init.ByCases
import Init.Data.BitVec.Lemmas
import Init.Data.Nat.Lemmas
import Init.Data.Nat.Bitwise.Lemmas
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
  by_cases h : a ≤ b
  · rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

private theorem u32_cmp_ge {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .ge (u32Word a) (u32Word b) = .ok (.bool (decide (b ≤ a))) := by
  unfold u32Word
  rw [(evalBinOp_cmp_eq .i32 false _ _).2.2.2.2.2, decode_u32 ha, decode_u32 hb]
  apply congrArg Except.ok; apply congrArg Val.bool
  by_cases h : b ≤ a
  · rw [decide_eq_true ((int_ofNat_le_iff b a).2 h), decide_eq_true h]
  · rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff b a).1 h')), decide_eq_false h]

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

private theorem u32_xor {a b : Nat} (ha : a < u32Mod) (hb : b < u32Mod) :
    evalBinOp .bitXor (u32Word a) (u32Word b) = .ok (u32Word (a ^^^ b)) := by
  unfold u32Word
  have hlt : a ^^^ b < u32Mod := Nat.xor_lt_two_pow ha hb
  rw [evalBinOp_bitXor_eq .i32 false _ _ (ltMod32 ha) (ltMod32 hb), toNat32 ha, toNat32 hb]
  exact congrArg (fun bv => Except.ok (Val.scalar ⟨.i32, false, bv⟩))
    (truncateBits_of_toNat_lt (w := .i32) (ltMod32 hlt))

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
private theorem h10000_32 : 10000 < u32Mod := by unfold u32Mod; decide

/-! ### Body 0: `v06_ir_pass_admit_structural` -/

private theorem exec_body_0 (c o s : Nat) (hc : c < u32Mod) (ho : o < u32Mod) (hs : s < u32Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0
        [u32Word c, u32Word o, u32Word s] 0 Captured.body_0.locals))
      (u32Word (irPassAdmitStructural c o s)) := by
  have hret0 : ∀ (l6 l8 : LocalSlot),
      deallocateLocal entryMemory l6 = .ok entryMemory →
      deallocateLocal entryMemory l8 = .ok entryMemory →
      Executes Captured.body_0
        (mkState 7 0 [
          .immediate none, .immediate (some (u32Word c)),
          .immediate (some (u32Word o)), .immediate (some (u32Word s)),
          .immediate none, .dead, l6, .dead, l8, .dead])
        (u32Word 0) := by
    intro l6 l8 hd6 hd8
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_0.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd8) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd6) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_0 [u32Word c, u32Word o, u32Word s] 0 Captured.body_0.locals =
      [.immediate none, .immediate (some (u32Word c)),
       .immediate (some (u32Word o)), .immediate (some (u32Word s)),
       .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_ne hc h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold irPassAdmitStructural
  by_cases hc0 : c ≠ 0
  · rw [decide_eq_true hc0, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 ho rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_eq ho h0_32) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases ho0 : o = 0
    · rw [decide_eq_true ho0, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_ne hs h0_32) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hs0 : s ≠ 0
      · rw [decide_eq_true hs0, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hc0, ho0, hs0])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_0.locals)) (wp_u32 h1_32 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hs0, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [show s = 0 by omega])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) rfl rfl
    · rw [decide_eq_false ho0, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [ho0])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead rfl rfl
  · rw [decide_eq_false hc0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [show c = 0 by omega])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead rfl rfl

/-! ### Body 1: `v06_cpr_color_conflict` -/

private theorem exec_body_1 (r ca cb ga gb : Nat)
    (hr : r < u32Mod) (hca : ca < u32Mod) (hcb : cb < u32Mod)
    (hga : ga < u32Mod) (hgb : gb < u32Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1
        [u32Word r, u32Word ca, u32Word cb, u32Word ga, u32Word gb] 0 Captured.body_1.locals))
      (u32Word (cprColorConflict r ca cb ga gb)) := by
  have hret0 : ∀ (l8 l11 : LocalSlot),
      deallocateLocal entryMemory l8 = .ok entryMemory →
      deallocateLocal entryMemory l11 = .ok entryMemory →
      Executes Captured.body_1
        (mkState 7 0 [
          .immediate none, .immediate (some (u32Word r)),
          .immediate (some (u32Word ca)), .immediate (some (u32Word cb)),
          .immediate (some (u32Word ga)), .immediate (some (u32Word gb)),
          .immediate none, .dead, l8, .dead, .dead, l11, .dead, .dead])
        (u32Word 0) := by
    intro l8 l11 hd8 hd11
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_1.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd11) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd8) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_1
      [u32Word r, u32Word ca, u32Word cb, u32Word ga, u32Word gb] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u32Word r)),
       .immediate (some (u32Word ca)), .immediate (some (u32Word cb)),
       .immediate (some (u32Word ga)), .immediate (some (u32Word gb)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hr rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_ne hr h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold cprColorConflict
  by_cases hr0 : r ≠ 0
  · rw [decide_eq_true hr0, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hca rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hcb rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ne hca hcb) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hcn : ca ≠ cb
    · rw [decide_eq_true hcn, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hga rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hgb rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_eq hga hgb) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases hge : ga = gb
      · rw [decide_eq_true hge, ite_eq_left (rfl : true = true), ite_eq_left (by simp [hr0, hcn, hge])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_1.locals)) (wp_u32 h1_32 rfl rfl) ?_
        refine exec_goto rfl rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        exact exec_return rfl rfl rfl rfl rfl
      · rw [decide_eq_false hge, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [hge])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) rfl rfl
    · rw [decide_eq_false hcn, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [show ca = cb by omega])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead rfl rfl
  · rw [decide_eq_false hr0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [show r = 0 by omega])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead rfl rfl

/-! ### Body 2: `v06_schur_block_dims_valid` -/

private theorem exec_body_2 (t c e m : Nat)
    (ht : t < u32Mod) (hc : c < u32Mod) (he : e < u32Mod) (hm : m < u32Mod) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2
        [u32Word t, u32Word c, u32Word e, u32Word m] 0 Captured.body_2.locals))
      (u32Word (schurBlockDimsValid t c e m)) := by
  have hret0 : ∀ (l7 l10 l13 : LocalSlot),
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      deallocateLocal entryMemory l13 = .ok entryMemory →
      Executes Captured.body_2
        (mkState 9 0 [
          .immediate none, .immediate (some (u32Word t)),
          .immediate (some (u32Word c)), .immediate (some (u32Word e)),
          .immediate (some (u32Word m)),
          .immediate none, .dead, l7, .dead, .dead, l10, .dead, .dead,
          l13, .dead, .dead, .dead, .dead])
        (u32Word 0) := by
    intro l7 l10 l13 hd7 hd10 hd13
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_2.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd13) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_2
      [u32Word t, u32Word c, u32Word e, u32Word m] 0 Captured.body_2.locals =
      [.immediate none, .immediate (some (u32Word t)),
       .immediate (some (u32Word c)), .immediate (some (u32Word e)),
       .immediate (some (u32Word m)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead,
       .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_2, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt he h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold schurBlockDimsValid
  by_cases he0 : 0 < e
  · rw [decide_eq_true he0, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le he hm) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hem : e ≤ m
    · rw [decide_eq_true hem, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_le he ht) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases het : e ≤ t
      · rw [decide_eq_true het, ite_eq_left (rfl : true = true)]
        have hsub_lt : t - e < u32Mod := by omega
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 hc rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 ht rfl rfl) ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 he rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_sub ht he het) (wp_u32 hsub_lt rfl rfl) ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_eq hc hsub_lt) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hce : c = t - e
        · rw [decide_eq_true hce, ite_eq_left (rfl : true = true),
            ite_eq_left (by simp only [hce, beq_self_eq_true, Bool.and_self])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_2.locals)) (wp_u32 h1_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false hce, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (by simp [hce])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false het, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [het])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false hem, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hem])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false he0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [he0])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead rfl rfl rfl

/-! ### Body 3: `v06_output_contract_allows_rqmc` -/

private theorem exec_body_3 (tag : Nat) (htag : tag < u32Mod) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3
        [u32Word tag] 0 Captured.body_3.locals))
      (u32Word (outputContractAllowsRqmc tag)) := by
  have hinit : initLocalsLoop Captured.body_3 [u32Word tag] 0 Captured.body_3.locals =
      [.immediate none, .immediate (some (u32Word tag)), .dead, .dead] := by
    simp [Captured.body_3, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 htag rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 1 h1_32) (u32_cmp_eq htag h1_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold outputContractAllowsRqmc
  by_cases h1 : tag = 1
  · rw [decide_eq_true h1, ite_eq_left (rfl : true = true), ite_eq_left (by simp [h1])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_3.locals)) (wp_u32 h1_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  · rw [decide_eq_false h1, ite_eq_right (by decide : ¬ false = true), ite_eq_right (by simp [h1])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_3.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl

/-! ### Body 4: `v06_sobol_digital_shift_xor` -/

private theorem exec_body_4 (point shift : Nat) (hp : point < u32Mod) (hs : shift < u32Mod) :
    Executes Captured.body_4
      (mkState 0 0 (initLocalsLoop Captured.body_4
        [u32Word point, u32Word shift] 0 Captured.body_4.locals))
      (u32Word (sobolDigitalShiftXor point shift)) := by
  have hlt : point ^^^ shift < u32Mod := Nat.xor_lt_two_pow hp hs
  have hinit : initLocalsLoop Captured.body_4 [u32Word point, u32Word shift] 0 Captured.body_4.locals =
      [.immediate none, .immediate (some (u32Word point)), .immediate (some (u32Word shift)),
       .dead, .dead] := by
    simp [Captured.body_4, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  unfold sobolDigitalShiftXor
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hp rfl rfl) ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hs rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_xor hp hs) (wp_u32 hlt rfl rfl) ?_
  refine exec_storage_dead rfl rfl rfl ?_
  refine exec_storage_dead rfl rfl rfl ?_
  exact exec_return rfl rfl rfl rfl rfl

/-! ### Body 5: `v06_defensive_alpha_bps_valid` -/

private theorem exec_body_5 (a m : Nat) (ha : a < u32Mod) (hm : m < u32Mod) :
    Executes Captured.body_5
      (mkState 0 0 (initLocalsLoop Captured.body_5
        [u32Word a, u32Word m] 0 Captured.body_5.locals))
      (u32Word (defensiveAlphaBpsValid a m)) := by
  have hret0 : ∀ (l5 l7 l10 : LocalSlot),
      deallocateLocal entryMemory l5 = .ok entryMemory →
      deallocateLocal entryMemory l7 = .ok entryMemory →
      deallocateLocal entryMemory l10 = .ok entryMemory →
      Executes Captured.body_5
        (mkState 9 0 [
          .immediate none, .immediate (some (u32Word a)),
          .immediate (some (u32Word m)),
          .immediate none, .dead, l5, .dead, l7, .dead, .dead, l10, .dead])
        (u32Word 0) := by
    intro l5 l7 l10 hd5 hd7 hd10
    refine exec_assign rfl rfl rfl (const_u32_ok 0 h0_32 (tys := Captured.body_5.locals)) (wp_u32 h0_32 rfl rfl) ?_
    refine exec_goto rfl rfl rfl rfl ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd10) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd7) ?_
    refine exec_storage_dead rfl rfl rfl (hde := hd5) ?_
    refine exec_storage_dead rfl rfl rfl ?_
    exact exec_return rfl rfl rfl rfl rfl
  have hinit : initLocalsLoop Captured.body_5 [u32Word a, u32Word m] 0 Captured.body_5.locals =
      [.immediate none, .immediate (some (u32Word a)),
       .immediate (some (u32Word m)),
       .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead] := by
    simp [Captured.body_5, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]
  rw [hinit]
  refine .next rfl ?_
  refine .next rfl ?_
  refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 0 h0_32) (u32_cmp_gt hm h0_32) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  unfold defensiveAlphaBpsValid
  by_cases hm0 : 0 < m
  · rw [decide_eq_true hm0, ite_eq_left (rfl : true = true)]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_storage_live rfl rfl rfl ?_
    refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
    refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 10000 h10000_32) (u32_cmp_le hm h10000_32) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases hmc : m ≤ 10000
    · rw [decide_eq_true hmc, ite_eq_left (rfl : true = true)]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 ha rfl rfl) ?_
      refine exec_storage_live rfl rfl rfl ?_
      refine exec_assign rfl rfl rfl rfl (wp_u32 hm rfl rfl) ?_
      refine exec_assign_bin rfl rfl rfl move_ok move_ok (u32_cmp_ge ha hm) (wp_bool rfl rfl) ?_
      refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
      by_cases ham : m ≤ a
      · rw [decide_eq_true ham, ite_eq_left (rfl : true = true)]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_storage_live rfl rfl rfl ?_
        refine exec_assign rfl rfl rfl rfl (wp_u32 ha rfl rfl) ?_
        refine exec_assign_bin rfl rfl rfl move_ok (const_u32_ok 10000 h10000_32) (u32_cmp_le ha h10000_32) (wp_bool rfl rfl) ?_
        refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
        by_cases hac : a ≤ 10000
        · rw [decide_eq_true hac, ite_eq_left (rfl : true = true),
            ite_eq_left (by simp only [Bool.and_self])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_assign rfl rfl rfl (const_u32_ok 1 h1_32 (tys := Captured.body_5.locals)) (wp_u32 h1_32 rfl rfl) ?_
          refine exec_goto rfl rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_storage_dead rfl rfl rfl ?_
          exact exec_return rfl rfl rfl rfl rfl
        · rw [decide_eq_false hac, ite_eq_right (by decide : ¬ false = true),
            ite_eq_right (by simp [hac])]
          refine exec_storage_dead rfl rfl rfl ?_
          refine exec_goto rfl rfl rfl rfl ?_
          exact hret0 (.immediate none) (.immediate none) (.immediate none) rfl rfl rfl
      · rw [decide_eq_false ham, ite_eq_right (by decide : ¬ false = true),
          ite_eq_right (by simp [ham])]
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_storage_dead rfl rfl rfl ?_
        refine exec_goto rfl rfl rfl rfl ?_
        exact hret0 (.immediate none) (.immediate none) .dead rfl rfl rfl
    · rw [decide_eq_false hmc, ite_eq_right (by decide : ¬ false = true),
        ite_eq_right (by simp [hmc])]
      refine exec_storage_dead rfl rfl rfl ?_
      refine exec_goto rfl rfl rfl rfl ?_
      exact hret0 (.immediate none) .dead .dead rfl rfl rfl
  · rw [decide_eq_false hm0, ite_eq_right (by decide : ¬ false = true),
      ite_eq_right (by simp [hm0])]
    refine exec_storage_dead rfl rfl rfl ?_
    refine exec_goto rfl rfl rfl rfl ?_
    exact hret0 .dead .dead .dead rfl rfl rfl

/-! ### Lift all 6 bodies into `WellFormed` and `Spec.returns` -/

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 irPassAdmitResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2
      simp only [irPassAdmitResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2]
      exact exec_body_0 a0 a1 a2 ha0 ha1 ha2
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 cprColorConflictResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3, v4], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2.1
      obtain ⟨a4, rfl, ha4⟩ := asU32 h.2.2.2.2
      simp only [cprColorConflictResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2,
        toNat32 ha3, toNat32 ha4]
      exact exec_body_1 a0 a1 a2 a3 a4 ha0 ha1 ha2 ha3 ha4
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_, _, _, _], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

private theorem ok_2 :
    (∀ args, ValidEntryArgs Captured.body_2 args →
      WellFormed (entryProgForBody Captured.program 2) { args := args }) ∧
    Spec.returns Captured.program 2 schurBlockDimsResult :=
  body_ok (defId := 2) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1, v2, v3], h =>
      simp only [ValidEntryArgs, Captured.body_2, List.append, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2.1
      obtain ⟨a2, rfl, ha2⟩ := asU32 h.2.2.1
      obtain ⟨a3, rfl, ha3⟩ := asU32 h.2.2.2
      simp only [schurBlockDimsResult, u32Word, toNat32 ha0, toNat32 ha1, toNat32 ha2, toNat32 ha3]
      exact exec_body_2 a0 a1 a2 a3 ha0 ha1 ha2 ha3
    | [], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | [_, _, _], h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h
    | _ :: _ :: _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_2, checkArgsMatch] at h

private theorem ok_3 :
    (∀ args, ValidEntryArgs Captured.body_3 args →
      WellFormed (entryProgForBody Captured.program 3) { args := args }) ∧
    Spec.returns Captured.program 3 outputContractRqmcResult :=
  body_ok (defId := 3) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0], h =>
      simp only [ValidEntryArgs, Captured.body_3, List.drop, List.take,
        checkArgsMatch, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h
      simp only [outputContractRqmcResult, u32Word, toNat32 ha0]
      exact exec_body_3 a0 ha0
    | [], h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h
    | _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_3, checkArgsMatch] at h

private theorem ok_4 :
    (∀ args, ValidEntryArgs Captured.body_4 args →
      WellFormed (entryProgForBody Captured.program 4) { args := args }) ∧
    Spec.returns Captured.program 4 sobolDigitalShiftResult :=
  body_ok (defId := 4) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_4, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [sobolDigitalShiftResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_4 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_4, checkArgsMatch] at h

private theorem ok_5 :
    (∀ args, ValidEntryArgs Captured.body_5 args →
      WellFormed (entryProgForBody Captured.program 5) { args := args }) ∧
    Spec.returns Captured.program 5 defensiveAlphaBpsResult :=
  body_ok (defId := 5) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_5, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU32 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU32 h.2
      simp only [defensiveAlphaBpsResult, u32Word, toNat32 ha0, toNat32 ha1]
      exact exec_body_5 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_5, checkArgsMatch] at h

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
    | _ + 6 => cases found
  · refine ⟨ok_0.2, ok_1.2, ok_2.2, ok_3.2, ok_4.2, ok_5.2, ?_, ?_, ?_, ?_, ?_, ?_⟩
    -- 1. irPassAdmitStructural invariants
    · intro c o s
      unfold irPassAdmitStructural
      by_cases hc : c = 0
      · simp [hc]
      · by_cases ho : o = 0
        · by_cases hs : s = 0
          · simp [hc, ho, hs]
          · simp [hc, ho, hs]
        · simp [hc, ho]
    -- 2. cprColorConflict invariants
    · intro r ca cb ga gb
      unfold cprColorConflict
      have hsym : (r != 0 && ca != cb && ga == gb) = (r != 0 && cb != ca && gb == ga) := by
        have hge_eq : (ga == gb) = (gb == ga) := by
          cases h1 : (ga == gb) <;> cases h2 : (gb == ga)
          · rfl
          · have h : gb = ga := beq_iff_eq.mp h2
            subst h; rw [beq_self_eq_true] at h1; cases h1
          · have h : ga = gb := beq_iff_eq.mp h1
            subst h; rw [beq_self_eq_true] at h2; cases h2
          · rfl
        have hce_eq : (ca == cb) = (cb == ca) := by
          cases h1 : (ca == cb) <;> cases h2 : (cb == ca)
          · rfl
          · have h : cb = ca := beq_iff_eq.mp h2
            subst h; rw [beq_self_eq_true] at h1; cases h1
          · have h : ca = cb := beq_iff_eq.mp h1
            subst h; rw [beq_self_eq_true] at h2; cases h2
          · rfl
        have hcn_eq : (ca != cb) = (cb != ca) := by
          change (!(ca == cb)) = (!(cb == ca))
          rw [hce_eq]
        rw [hcn_eq, hge_eq]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hr; simp [hr]
      · intro hc; simp [hc]
      · intro hg; simp [hg]
      · intro hr hc hg; simp [hr, hc, hg]
      · rw [hsym]
    -- 3. schurBlockDimsValid invariants
    · intro t c e m
      unfold schurBlockDimsValid
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro he; simp [he]
      · intro hm; simp [Nat.not_le_of_gt hm]
      · intro ht; simp [Nat.not_le_of_gt ht]
      · constructor
        · intro h
          by_cases hcond : (decide (0 < e) && decide (e ≤ m) && decide (e ≤ t) && (c == t - e)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
            omega
          · simp [hcond] at h
        · intro ⟨h1, h2, h3, h4⟩
          have hce : c = t - e := by omega
          simp [h1, h2, h3, hce]
    -- 4. outputContractAllowsRqmc invariants
    · intro tag
      unfold outputContractAllowsRqmc
      by_cases ht : tag = 1
      · simp [ht]
      · simp [ht]
    -- 5. sobolDigitalShiftXor invariants
    · intro point shift
      unfold sobolDigitalShiftXor
      refine ⟨?_, Nat.xor_zero point, Nat.xor_self point, Nat.xor_comm point shift,
        fun hp hs => Nat.xor_lt_two_pow hp hs⟩
      rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    -- 6. defensiveAlphaBpsValid invariants
    · intro a m
      unfold defensiveAlphaBpsValid
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · split <;> simp
      · intro hm; simp [hm]
      · intro hm; simp [Nat.not_le_of_gt hm]
      · intro ha; simp [Nat.not_le_of_gt ha]
      · intro ha; simp [Nat.not_le_of_gt ha]
      · constructor
        · intro h
          by_cases hcond : (decide (0 < m) && decide (m ≤ 10000) &&
              decide (m ≤ a) && decide (a ≤ 10000)) = true
          · simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
            exact ⟨hcond.1.1.1, hcond.1.1.2, hcond.1.2, hcond.2⟩
          · simp [hcond] at h
        · intro ⟨h1, h2, h3, h4⟩
          simp [h1, h2, h3, h4]

end Proof
