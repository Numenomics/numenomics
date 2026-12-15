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

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirTotal Anneal.MirSymExec

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h

private theorem toNat_usz {n : Nat} (h : n < Spec.usizeMod) :
    (BitVec.ofNat 128 n).toNat = n := by
  exact Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h (by decide))

private theorem lt_mod_isize {n : Nat} (h : n < Spec.usizeMod) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .isize := by
  rw [toNat_usz h]; exact h

private theorem tb {n : Nat} (h : n < Spec.usizeMod) :
    truncateBitsComp .isize (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  rw [truncateBitsComp_eq]
  exact truncateBits_of_toNat_lt (lt_mod_isize h)

private theorem checkVal_usz {n : Nat} (h : n < Spec.usizeMod) :
    checkVal (Spec.usz n) (.int .isize false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (lt_mod_isize h)⟩

private def tmpl : List SymVal :=
  [.scalar (.var 0 .isize false), .scalar (.var 1 .isize false), .scalar (.var 2 .isize false)]

private def outSym : SymVal :=
  .scalar (.binOp .add (.binOp .mul (.var 0 .isize false) (.var 1 .isize false))
    (.var 2 .isize false))

/-- The captured MIR of `flat_index`, run symbolically, returns `v0 * v1 + v2` (wrapping). -/
private theorem hRun :
    symRunSteps Captured.body_0 20 (symEntry Captured.body_0 tmpl) = .ret outSym := rfl

private def env3 (c s q : Nat) : SymEnv := fun i =>
  match i with
  | 0 => Spec.usz c
  | 1 => Spec.usz s
  | _ => Spec.usz q

private theorem args_eq (c s q : Nat) (hc : c < Spec.usizeMod) (hs : s < Spec.usizeMod)
    (hq : q < Spec.usizeMod) :
    tmpl.map (SymVal.eval (env3 c s q)) = [Spec.usz c, Spec.usz s, Spec.usz q] := by
  simp only [tmpl, List.map, SymVal.eval, SymScalar.eval, env3, Spec.usz]
  rw [tb hc, tb hs, tb hq]

private theorem out_eq (c s q : Nat) (hc : c < Spec.usizeMod) (hs : s < Spec.usizeMod)
    (hq : q < Spec.usizeMod) (hfit : c * s + q < Spec.usizeMod) :
    outSym.eval (env3 c s q) = Spec.usz (c * s + q) := by
  have hcs : c * s < Spec.usizeMod := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hfit
  simp only [outSym, SymVal.eval, SymScalar.eval, env3, Spec.usz]
  rw [tb hc, tb hs, tb hq, evalBinOpComp_eq BinOp.mul,
    evalBinOp_mul_unsigned_eq .isize (lt_mod_isize hc) (lt_mod_isize hs)]
  simp only []
  rw [toNat_usz hc, toNat_usz hs, nmod (show c * s < intWidthModulus .isize from hcs),
    evalBinOpComp_eq BinOp.add,
    evalBinOp_add_unsigned_eq .isize (lt_mod_isize hcs) (lt_mod_isize hq)]
  simp only []
  rw [toNat_usz hcs, toNat_usz hq, nmod (show c * s + q < intWidthModulus .isize from hfit)]

private theorem valid_args (c s q : Nat) (hc : c < Spec.usizeMod) (hs : s < Spec.usizeMod)
    (hq : q < Spec.usizeMod) :
    ValidEntryArgs Captured.body_0 [Spec.usz c, Spec.usz s, Spec.usz q] := by
  show (checkVal (Spec.usz c) (.int .isize false) &&
    (checkVal (Spec.usz s) (.int .isize false) &&
    (checkVal (Spec.usz q) (.int .isize false) && true))) = true
  rw [checkVal_usz hc, checkVal_usz hs, checkVal_usz hq]; rfl

private theorem exact_thm : Spec.flatIndexExact Captured.program := by
  intro c s q hc hs hq hfit
  have hArgs := args_eq c s q hc hs hq
  have hValid : ValidEntryArgs Captured.body_0 (tmpl.map (SymVal.eval (env3 c s q))) := by
    rw [hArgs]; exact valid_args c s q hc hs hq
  have h := symRunSteps_entry_behavior (p := Captured.program) (defId := 0) rfl rfl
    (env3 c s q) hValid hRun
  rw [hArgs, out_eq c s q hc hs hq hfit] at h
  exact ⟨h.2.2.2.2, h.2.2.2.1, h.2.2.1⟩

private theorem layout_thm : Spec.soaLayoutFacts := by
  intro dim stride c q hc hq hfit
  have hlt : c * stride + q < dim * stride := by
    have h1 : c * stride + q < (c + 1) * stride := by
      rw [Nat.succ_mul]; exact Nat.add_lt_add_left hq _
    exact Nat.lt_of_lt_of_le h1 (Nat.mul_le_mul_right _ hc)
  refine ⟨hlt, Nat.lt_trans hlt hfit, ?_⟩
  intro c' q' _ hq' heq
  have hpos : 0 < stride := Nat.lt_of_le_of_lt (Nat.zero_le _) hq
  have hdiv : (c * stride + q) / stride = c := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hq, Nat.add_zero]
  have hdiv' : (c' * stride + q') / stride = c' := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hq', Nat.add_zero]
  have hcc : c = c' := by rw [← hdiv, ← hdiv', heq]
  subst hcc
  exact ⟨rfl, Nat.add_left_cancel heq⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ⟨exact_thm, layout_thm⟩⟩
  intro id body found
  cases id with
  | zero =>
      have same : Captured.body_0 = body := Option.some.inj found
      subst same
      exact Anneal.AiPcc.AutoProve.bodyVerified_of_autoVerifyAcyclic found rfl rfl
  | succ id => cases found

end Proof
