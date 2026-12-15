module
prelude
public import Expected
import Init.Omega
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

private theorem toNat_ofNat {n : Nat} (h : n < Spec.usizeMod) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h (by decide))

private theorem lt_mod {w : IntWidth} {n : Nat} (hw : intWidthModulus w = Spec.usizeMod)
    (h : n < Spec.usizeMod) : (BitVec.ofNat 128 n).toNat < intWidthModulus w := by
  rw [toNat_ofNat h, hw]; exact h

private theorem modIsize : intWidthModulus .isize = Spec.usizeMod := rfl
private theorem modI64 : intWidthModulus .i64 = Spec.usizeMod := rfl

private theorem tb {w : IntWidth} {n : Nat} (hw : intWidthModulus w = Spec.usizeMod)
    (h : n < Spec.usizeMod) : truncateBitsComp w (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  rw [truncateBitsComp_eq]
  exact truncateBits_of_toNat_lt (lt_mod hw h)

private theorem checkVal_usz {n : Nat} (h : n < Spec.usizeMod) :
    checkVal (Spec.usz n) (.int .isize false) = true :=
  checkVal_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (lt_mod modIsize h)⟩

private theorem b_lt {b : Nat} (hb : b < 64) : b < Spec.usizeMod :=
  Nat.lt_trans hb (by decide)

private theorem pow_lt {b : Nat} (hb : b < 64) : 2 ^ b < Spec.usizeMod :=
  Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) hb) (by decide)

private theorem shl_one (b : Nat) : Nat.shiftLeft 1 b = 2 ^ b := by
  have h := Nat.shiftLeft_eq 1 b
  rw [Nat.one_mul] at h
  exact h

private def tmpl : List SymVal := [.scalar (.var 0 .isize false)]

private def env1 (b : Nat) : SymEnv := fun _ => Spec.usz b

private theorem args_eq {b : Nat} (hb : b < 64) :
    tmpl.map (SymVal.eval (env1 b)) = [Spec.usz b] := by
  simp only [tmpl, List.map, SymVal.eval, SymScalar.eval, env1, Spec.usz]
  rw [tb modIsize (b_lt hb)]

private theorem valid_args {b : Nat} (hb : b < 64) :
    ValidEntryArgs Captured.body_0 (tmpl.map (SymVal.eval (env1 b))) := by
  rw [args_eq hb]
  show (checkVal (Spec.usz b) (.int .isize false) && true) = true
  rw [checkVal_usz (b_lt hb)]; rfl

private def shlSym : SymScalar :=
  .shift .shl (.lit ⟨.i64, false, BitVec.ofNat 128 1⟩) (.var 0 .isize false)

private theorem shl_eval {b : Nat} (hb : b < 64) :
    shlSym.eval (env1 b) = ⟨.i64, false, BitVec.ofNat 128 (2 ^ b)⟩ := by
  simp only [shlSym, SymScalar.eval, env1, Spec.usz]
  rw [tb modIsize (b_lt hb), tb modI64 (show 1 < Spec.usizeMod by decide),
    evalBinOpComp_eq BinOp.shl,
    evalBinOp_shl_unsigned_eq .i64 .isize (lt_mod modI64 (show 1 < Spec.usizeMod by decide))
      (lt_mod modIsize (b_lt hb))]
  simp only []
  rw [toNat_ofNat (show 1 < Spec.usizeMod by decide), toNat_ofNat (b_lt hb)]
  show (⟨.i64, false, BitVec.ofNat 128 (Nat.mod (Nat.shiftLeft 1 (Nat.mod b 64)) Spec.usizeMod)⟩
    : ScalarVal) = _
  rw [nmod hb, shl_one, nmod (pow_lt hb)]

private def outSym : SymVal := .scalar (.unOp .not shlSym)

private theorem hRun :
    symRunSteps Captured.body_0 20 (symEntry Captured.body_0 tmpl) = .ret outSym := rfl

private theorem not_bits {b : Nat} (hb : b < 64) :
    truncateBits .i64 (bvOfInt 128 (Int.negSucc (2 ^ b))) =
      BitVec.ofNat 128 (Spec.u64Max - 2 ^ b) := by
  apply bitVec_eq_of_toNat_eq
  rw [truncateBits_bvOfInt_negSucc_toNat, modI64, nmod (pow_lt hb),
    toNat_ofNat (show Spec.u64Max - 2 ^ b < Spec.usizeMod from
      Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))]
  have hp := pow_lt hb
  show Spec.usizeMod - (2 ^ b + 1) = Spec.u64Max - 2 ^ b
  unfold Spec.usizeMod Spec.u64Max at *
  omega

private theorem out_eq {b : Nat} (hb : b < 64) :
    outSym.eval (env1 b) = Spec.u64v (Spec.u64Max - 2 ^ b) := by
  show Val.scalar (match evalUnOpComp .not (.scalar (shlSym.eval (env1 b))) with
    | .ok (.scalar sv) => sv
    | _ => ⟨shlSym.width, shlSym.signed, BitVec.ofNat 128 0⟩) = _
  rw [shl_eval hb, evalUnOpComp_eq]
  simp only [evalUnOp]
  rw [decodeScalar_unsigned_of_lt (lt_mod modI64 (pow_lt hb)), toNat_ofNat (pow_lt hb)]
  rw [show intNot (Int.ofNat (2 ^ b)) = Int.negSucc (2 ^ b) from rfl,
    truncateScalar_unsigned_eq]
  simp only []
  rw [not_bits hb]
  rfl

private theorem exact_thm : Spec.releaseMaskExact Captured.program := by
  intro b hb
  have h := symRunSteps_entry_behavior (p := Captured.program) (defId := 0) rfl rfl
    (env1 b) (valid_args hb) hRun
  rw [args_eq hb, out_eq hb] at h
  exact ⟨h.2.2.2.2, h.2.2.2.1, h.2.2.1⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, exact_thm⟩
  intro id body found
  cases id with
  | zero =>
      have same : Captured.body_0 = body := Option.some.inj found
      subst same
      exact Anneal.AiPcc.AutoProve.bodyVerified_of_autoVerifyAcyclic found rfl rfl
  | succ id => cases found

end Proof
