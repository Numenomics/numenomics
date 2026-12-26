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

private theorem zero64 : 0 < u64Mod := by unfold u64Mod; decide
private theorem five64 : 5 < u64Mod := by unfold u64Mod; decide
private theorem two64 : 2 < u64Mod := by unfold u64Mod; decide

/-! ### `v06_search_share` -/

private theorem exec_body_0 (w l : Nat) (hw : w < u64Mod) (hl : l < u64Mod) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0 [u64Word w, u64Word l] 0
        Captured.body_0.locals))
      (u64Word (searchShare w l)) := by
  rw [show initLocalsLoop Captured.body_0 [u64Word w, u64Word l] 0 Captured.body_0.locals =
      [.immediate none, .immediate (some (u64Word w)), .immediate (some (u64Word l)),
       .dead, .dead, .dead, .dead, .dead, .immediate none, .dead, .dead, .dead] by
    simp [Captured.body_0, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  have h5 : l / 5 < u64Mod := Nat.lt_of_le_of_lt (Nat.div_le_self l 5) hl
  have hf : 2 * (l / 5) < u64Mod := by omega
  have hm : l - 2 * (l / 5) < u64Mod := by omega
  unfold searchShare floorOf
  straight
  refine exec_assign_bin rfl rfl rfl (const_u64_ok 5 five64) (const_u64_ok 0 zero64)
    (u64_cmp_eq five64 zero64) (wp_bool rfl rfl) ?_
  refine exec_assert_false rfl rfl rfl rfl move_ok ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 5 five64)
    (u64_div hl five64 (by decide)) (wp_u64 h5 rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl (const_u64_ok 2 two64) move_ok (u64_mul two64 h5 hf)
    (wp_u64 hf rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_sub hl hf (by omega))
    (wp_u64 hm rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_lt hw hm) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h : w < l - 2 * (l / 5)
  · rw [ite_eq_left h]
    branch_true h
  · rw [ite_eq_right h]
    branch_false h

/-! ### `v06_kernel_warmup_share` -/

private theorem exec_body_1 (w l : Nat) (hw : w < u64Mod) (hl : l < u64Mod) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1 [u64Word w, u64Word l] 0
        Captured.body_1.locals))
      (u64Word (kernelShare w l)) := by
  rw [show initLocalsLoop Captured.body_1 [u64Word w, u64Word l] 0 Captured.body_1.locals =
      [.immediate none, .immediate (some (u64Word w)), .immediate (some (u64Word l)),
       .dead, .dead, .dead, .immediate none, .dead, .dead, .dead, .dead, .dead, .dead] by
    simp [Captured.body_1, initLocalsLoop, hasStorageAnnotation, stmtHasStorageMarker,
      liveUninitSlot, Trusted.MirSemantics.getElem?]]
  have h5 : l / 5 < u64Mod := Nat.lt_of_le_of_lt (Nat.div_le_self l 5) hl
  have hf : 2 * (l / 5) < u64Mod := by omega
  unfold kernelShare floorOf
  straight
  refine exec_assign_bin rfl rfl rfl (const_u64_ok 5 five64) (const_u64_ok 0 zero64)
    (u64_cmp_eq five64 zero64) (wp_bool rfl rfl) ?_
  refine exec_assert_false rfl rfl rfl rfl move_ok ?_
  refine exec_assign_bin rfl rfl rfl move_ok (const_u64_ok 5 five64)
    (u64_div hl five64 (by decide)) (wp_u64 h5 rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl (const_u64_ok 2 two64) move_ok (u64_mul two64 h5 hf)
    (wp_u64 hf rfl rfl) ?_
  straight
  refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_gt hw hl) (wp_bool rfl rfl) ?_
  refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
  by_cases h : l < w
  · rw [ite_eq_left h]
    branch_true h
  · rw [ite_eq_right h]
    branch_false h
    refine exec_assign_bin rfl rfl rfl move_ok move_ok (u64_cmp_gt hw hf) (wp_bool rfl rfl) ?_
    refine exec_switch_bool rfl rfl rfl rfl move_ok ?_
    by_cases h' : 2 * (l / 5) < w
    · rw [ite_eq_left h']
      branch_true h'
    · rw [ite_eq_right h']
      branch_false h'

/-! ### Every valid entry returns the specified value -/

private theorem ok_0 :
    (∀ args, ValidEntryArgs Captured.body_0 args →
      WellFormed (entryProgForBody Captured.program 0) { args := args }) ∧
    Spec.returns Captured.program 0 searchShareResult :=
  body_ok (defId := 0) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_0, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2
      simp only [searchShareResult, u64Word, toNat64 ha0, toNat64 ha1]
      exact exec_body_0 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at h

private theorem ok_1 :
    (∀ args, ValidEntryArgs Captured.body_1 args →
      WellFormed (entryProgForBody Captured.program 1) { args := args }) ∧
    Spec.returns Captured.program 1 kernelShareResult :=
  body_ok (defId := 1) rfl (by decide) (by decide) fun args hValid => by
    match args, hValid with
    | [v0, v1], h =>
      simp only [ValidEntryArgs, Captured.body_1, List.drop, List.take,
        checkArgsMatch, Bool.and_eq_true, Bool.and_true] at h
      obtain ⟨a0, rfl, ha0⟩ := asU64 h.1
      obtain ⟨a1, rfl, ha1⟩ := asU64 h.2
      simp only [kernelShareResult, u64Word, toNat64 ha0, toNat64 ha1]
      exact exec_body_1 a0 a1 ha0 ha1
    | [], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | [_], h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h
    | _ :: _ :: _ :: _, h => simp [ValidEntryArgs, Captured.body_1, checkArgsMatch] at h

/-! ### What the values mean -/

private theorem search_le (window left : Nat) :
    searchShare window left ≤ window ∧ searchShare window left + floorOf left ≤ left := by
  unfold searchShare floorOf
  by_cases h : window < left - 2 * (left / 5)
  · rw [ite_eq_left h]; omega
  · rw [ite_eq_right h]; omega

private theorem kernel_ge (window left : Nat) :
    floorOf left ≤ kernelShare window left ∧ kernelShare window left ≤ left ∧
      (window ≤ left → window ≤ kernelShare window left) := by
  unfold kernelShare floorOf
  by_cases h : left < window
  · rw [ite_eq_left h]; omega
  · rw [ite_eq_right h]
    by_cases h' : 2 * (left / 5) < window
    · rw [ite_eq_left h']; omega
    · rw [ite_eq_right h']; omega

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
    | _ + 2 => cases found
  · refine ⟨ok_0.2, ok_1.2, search_le, ?_, kernel_ge, ?_, ?_, ?_, ?_⟩
    · intro left
      unfold floorOf
      omega
    · intro window left spent hw hs
      have h1 := search_le window left
      have h2 := kernel_ge (window - spent) (left - spent)
      have h3 := h2.2.2 (by omega)
      refine ⟨h2.1, ?_, ?_⟩ <;> omega
    · intro window left spent hl hs
      have h1 := search_le window left
      have h2 := kernel_ge (window - spent) (left - spent)
      refine ⟨by omega, fun h => ?_⟩
      have h3 : 0 < floorOf (left - spent) := by unfold floorOf; omega
      omega
    · intro left
      have := search_le 0 left
      omega
    · intro window
      have h1 := search_le window 0
      have h2 := kernel_ge window 0
      refine ⟨?_, ?_⟩ <;> omega

end Proof
