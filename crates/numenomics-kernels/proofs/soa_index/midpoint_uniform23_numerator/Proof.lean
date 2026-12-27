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
import Anneal.AiPcc.MirPcc
import Anneal.InitLemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirTotal Anneal.MirSymExec Spec

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem toNat_u32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h (by decide))

private theorem lt_mod_i32 {n : Nat} (h : n < u32Mod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by
  rw [toNat_u32 h]; exact h

private theorem tb {n : Nat} (h : n < u32Mod) :
    truncateBitsComp .i32 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  rw [truncateBitsComp_eq]
  exact truncateBits_of_toNat_lt (lt_mod_i32 h)

private theorem asU32 {v : Val} (h : checkVal v (.int .i32 false) = true) :
    ∃ n, v = u32Word n ∧ n < u32Mod := by
  obtain ⟨b, rfl, ht⟩ := checkVal_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32Word, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits]
    exact Nat.mod_lt _ (by decide)

private def tmpl : List SymVal := [.scalar (.var 0 .i32 false)]

private def outSym : SymVal :=
  .scalar (.binOp .add
    (.binOp .mul
      (.shift .shr (.var 0 .i32 false) (.lit ⟨.i32, false, BitVec.ofNat 128 9⟩))
      (.lit ⟨.i32, false, BitVec.ofNat 128 2⟩))
    (.lit ⟨.i32, false, BitVec.ofNat 128 1⟩))

private theorem hRun :
    symRunSteps Captured.body_0 20 (symEntry Captured.body_0 tmpl) = .ret outSym := rfl

private def env1 (w : Nat) : SymEnv := fun _ => u32Word w

private theorem args_eq (w : Nat) (hw : w < u32Mod) :
    tmpl.map (SymVal.eval (env1 w)) = [u32Word w] := by
  simp only [tmpl, List.map, SymVal.eval, SymScalar.eval, env1, u32Word]
  rw [tb hw]

private theorem out_eq (w : Nat) (hw : w < u32Mod) :
    outSym.eval (env1 w) = u32Word (numerator w) := by
  have hq : w / 512 < u32Mod := by unfold u32Mod at *; omega
  have hmul : (w / 512) * 2 < u32Mod := by unfold u32Mod at *; omega
  have hnum : (w / 512) * 2 + 1 < u32Mod := by unfold u32Mod at *; omega
  have h9lt : (BitVec.ofNat 128 9).toNat < intWidthModulus .i32 := by decide
  have hshr : Nat.shiftRight w (Nat.mod 9 IntWidth.i32.bitWidth) = w / 512 := by
    change w >>> 9 = w / 512
    rw [Nat.shiftRight_eq_div_pow]
  simp only [outSym, SymVal.eval, SymScalar.eval, env1, u32Word, numerator]
  rw [tb hw, tb (by decide : 9 < u32Mod), tb (by decide : 2 < u32Mod),
      tb (by decide : 1 < u32Mod),
      evalBinOpComp_eq BinOp.shr,
      evalBinOp_shr_unsigned_eq .i32 .i32 (lt_mod_i32 hw) h9lt]
  simp only []
  rw [toNat_u32 hw, toNat_u32 (by decide : 9 < u32Mod), hshr,
      evalBinOpComp_eq BinOp.mul,
      evalBinOp_mul_unsigned_eq .i32 (lt_mod_i32 hq) (lt_mod_i32 (by decide : 2 < u32Mod))]
  simp only []
  rw [toNat_u32 hq, toNat_u32 (by decide : 2 < u32Mod),
      nmod (show (w / 512) * 2 < intWidthModulus .i32 from hmul),
      evalBinOpComp_eq BinOp.add,
      evalBinOp_add_unsigned_eq .i32 (lt_mod_i32 hmul) (lt_mod_i32 (by decide : 1 < u32Mod))]
  simp only []
  rw [toNat_u32 hmul, toNat_u32 (by decide : 1 < u32Mod),
      nmod (show (w / 512) * 2 + 1 < intWidthModulus .i32 from hnum)]

private theorem returns_thm : returns Captured.program := by
  refine ⟨Captured.body_0, rfl, fun args hValid => ?_⟩
  rcases args with _ | ⟨v0, _ | _⟩
  · simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at hValid
  · have hv0 : checkVal v0 (.int .i32 false) = true := by
      simpa [ValidEntryArgs, Captured.body_0, checkArgsMatch] using hValid
    obtain ⟨w, rfl, hw⟩ := asU32 hv0
    have hArgs := args_eq w hw
    have hValid' : ValidEntryArgs Captured.body_0 (tmpl.map (SymVal.eval (env1 w))) := by
      rw [hArgs]; exact hValid
    have h := symRunSteps_entry_behavior (p := Captured.program) (defId := 0) rfl rfl
      (env1 w) hValid' hRun
    rw [hArgs, out_eq w hw] at h
    have hexp : expectedResult [u32Word w] = u32Word (numerator w) := by
      simp [expectedResult, u32Word, toNat_u32 hw]
    rw [hexp]
    exact h.2.2.1
  · simp [ValidEntryArgs, Captured.body_0, checkArgsMatch] at hValid

private theorem laws_thm : openUniformLaws := by
  intro w hw
  unfold numerator u32Mod at *
  omega

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ⟨returns_thm, laws_thm⟩⟩
  intro id body found
  cases id with
  | zero =>
      have same : Captured.body_0 = body := Option.some.inj found
      subst same
      exact Anneal.AiPcc.AutoProve.bodyVerified_of_autoVerifyAcyclic found rfl rfl
  | succ id => cases found

end Proof
