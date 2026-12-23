module
prelude
public import Expected
import Init.Omega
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

/-! ### Scalars and steps, as for `basin_evidence` and `philox` -/

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)

private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)

private theorem words_lt_128 : words < 2 ^ 128 := by unfold words; decide

private theorem words_eq : intWidthModulus .i32 = words := rfl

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

private theorem words_pos : 0 < words := by unfold words; decide

private abbrev u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

private theorem toNat64 {n : Nat} (h : n < 2 ^ 64) : (BitVec.ofNat 128 n).toNat = n :=
  Nat.mod_eq_of_lt (by omega)

private theorem ltMod64 {n : Nat} (h : n < 2 ^ 64) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h]; exact h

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

/-! ### `symmetry_choice` -/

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
    | _ + 1 => cases found
  · refine ⟨ok_0.2, ?_, fun word n k hn => choice_iff hn, ?_, fun n k hn => range_length hn⟩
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

end Proof
