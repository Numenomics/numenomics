module
prelude
public import Expected
import Steps
import Init.Omega
import Init.Data.Nat.Bitwise.Lemmas
import Init.Data.BitVec.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.V2Memory

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec Steps

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

private abbrev t := MirTy.int .i32 false
private abbrev u64 (x : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 x⟩
private noncomputable abbrev prog := entryProgForBody Captured.program 0

private theorem toNat {x : Nat} (h : x < 2^64) : (BitVec.ofNat 128 x).toNat = x :=
  Nat.mod_eq_of_lt (by omega)

private theorem norm {x : Nat} (h : x < 2^32) : (BitVec.ofNat 128 x).toNat = x :=
  toNat (by omega)

private theorem valid {x : Nat} (h : x < 2^32) : checkValV2 (u32 x) t = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [norm h]; exact h)⟩

private theorem wide {x : Nat} (h : x < 2^64) :
    checkValV2 (u64 x) (.int .i64 false) = true :=
  checkValV2_int_iff.mpr ⟨_, rfl, truncateBits_of_toNat_lt (by rw [toNat h]; exact h)⟩

private theorem scalar {v : Val} (h : checkValV2 v t = true) :
    ∃ x, v = u32 x ∧ x < 2^32 := by
  obtain ⟨b, rfl, ht⟩ := checkValV2_int_iff.mp h
  refine ⟨b.toNat, ?_, ?_⟩
  · simp only [u32, Val.scalar.injEq, ScalarVal.mk.injEq, true_and]
    exact bitVec_eq_of_toNat_eq (Nat.mod_eq_of_lt b.isLt).symm
  · rw [← ht, toNat_truncateBits]
    exact Nat.mod_lt _ (by decide)

private theorem array {v : Val} {n : Nat} (h : checkValV2 v (.array t n) = true) :
    ∃ vs, v = .array vs ∧ vs.length = n ∧
      checkValUniformV2 (fun x => checkValV2 x t) vs = true := by
  cases v <;> try cases h
  case boxPtr _ o => cases o <;> cases h
  case optionVal o => cases o <;> cases h
  rename_i vs
  change (Nat.beq vs.length n && checkValUniformV2 (fun x => checkValV2 x t) vs) = true at h
  simp only [Bool.and_eq_true] at h
  exact ⟨_, rfl, Nat.eq_of_beq_eq_true h.1, h.2⟩

private theorem args {xs : List Val} (h : checkArgsMatchV2 xs [.array t 4, .array t 2] = true) :
    ∃ a b c d k l, xs = [.array [u32 a, u32 b, u32 c, u32 d], .array [u32 k, u32 l]] ∧
      a < 2^32 ∧ b < 2^32 ∧ c < 2^32 ∧ d < 2^32 ∧ k < 2^32 ∧ l < 2^32 := by
  match xs, h with
  | [ctr, key], h =>
    simp only [checkArgsMatchV2, Bool.and_eq_true, Bool.and_true] at h
    obtain ⟨cs, rfl, len, hc⟩ := array h.1
    obtain ⟨ks, rfl, size, hk⟩ := array h.2
    obtain ⟨a,b,c,d,rfl⟩ : ∃ a b c d, cs = [a,b,c,d] := by
      match cs, len with
      | [a,b,c,d], _ => exact ⟨_,_,_,_,rfl⟩
      | [], h | [_], h | [_,_], h | [_,_,_], h | _::_::_::_::_::_, h => cases h
    obtain ⟨k,l,rfl⟩ : ∃ k l, ks = [k,l] := by
      match ks, size with
      | [k,l], _ => exact ⟨_,_,rfl⟩
      | [], h | [_], h | _::_::_::_, h => cases h
    simp only [checkValUniformV2, Bool.and_eq_true, Bool.and_true] at hc hk
    obtain ⟨a',rfl,ha⟩ := scalar hc.1
    obtain ⟨b',rfl,hb⟩ := scalar hc.2.1
    obtain ⟨c',rfl,hc'⟩ := scalar hc.2.2.1
    obtain ⟨d',rfl,hd⟩ := scalar hc.2.2.2
    obtain ⟨k',rfl,hk'⟩ := scalar hk.1
    obtain ⟨l',rfl,hl⟩ := scalar hk.2
    exact ⟨_,_,_,_,_,_,rfl,ha,hb,hc',hd,hk',hl⟩
  | [], h => cases h
  | [_], h => simp [checkArgsMatchV2] at h
  | _::_::_::_, h => simp [checkArgsMatchV2] at h

private theorem nmod {x y : Nat} (h : x < y) : Nat.mod x y = x := Nat.mod_eq_of_lt h

private theorem up {x : Nat} (h : x < 2^32) :
    evalIntToIntCast (u32 x) (.int .i64 false) = .ok (u64 x) := by
  unfold u32 u64
  rw [evalIntToIntCast_unsigned, norm h, nmod (show x < intWidthModulus .i32 from h),
    nmod (show x < intWidthModulus .i64 from Nat.lt_trans h (by decide))]

private theorem down {x : Nat} (h : x < 2^64) :
    evalIntToIntCast (u64 x) t = .ok (u32 (x % 2^32)) := by
  unfold t u32 u64
  rw [evalIntToIntCast_unsigned, toNat h, nmod (show x < intWidthModulus .i64 from h)]
  rfl

private theorem mul {x y : Nat} (hx : x < 2^64) (hy : y < 2^64) (h : x * y < 2^64) :
    evalBinOp .mul (u64 x) (u64 y) = .ok (u64 (x * y)) := by
  unfold u64
  rw [evalBinOp_mul_unsigned_eq .i64 (by rw [toNat hx]; exact hx)
      (by rw [toNat hy]; exact hy), toNat hx, toNat hy,
      nmod (show x * y < intWidthModulus .i64 from h)]

private theorem shr {x : Nat} (h : x < 2^64) :
    evalBinOp .shr (u64 x) (.scalar ⟨.i32, true, BitVec.ofNat 128 32⟩) =
      .ok (u64 (x / 2^32)) := by
  unfold u64
  rw [evalBinOp_shr_unsigned_signed_rhs_eq .i64 .i32 (by rw [toNat h]; exact h)
    (by decide), toNat h]
  change Except.ok (u64 (x >>> 32)) = _
  rw [Nat.shiftRight_eq_div_pow]

private theorem high {x : Nat} (h : x < 2^32) :
    evalIntToIntCast (u64 x) t = .ok (u32 x) := by
  have he := down (show x < 2^64 by omega)
  rw [Nat.mod_eq_of_lt h] at he
  exact he

private theorem xor32 {x y : Nat} (hx : x < 2^32) (hy : y < 2^32) :
    evalBinOp .bitXor (u32 x) (u32 y) = .ok (u32 (x ^^^ y)) := by
  unfold u32
  have h : Nat.xor x y < 2^32 := Nat.xor_lt_two_pow hx hy
  rw [evalBinOp_bitXor_eq .i32 false _ _ (by rw [norm hx]; exact hx)
      (by rw [norm hy]; exact hy), norm hx, norm hy]
  exact congrArg (fun b => Except.ok (Val.scalar ⟨.i32, false, b⟩))
    (truncateBits_of_toNat_lt (w := .i32) (by rw [norm h]; exact h))

private theorem pack {tys : List MirTy} {ls ls' : List LocalSlot} {m : MemoryState}
    {a b c d : Operand} {x y z w : Val} {vt : List VTableDesc}
    (h : evalArgOperandsV2 tys ls m [a,b,c,d] =
      .ok ([(t,x),(t,y),(t,z),(t,w)], ls', m))
    (hx : checkValV2 x t = true) (hy : checkValV2 y t = true)
    (hz : checkValV2 z t = true) (hw : checkValV2 w t = true) :
    evalRvalueV2 tys ls m (.array t 4) (.aggregateArray t [a,b,c,d]) vt =
      .ok (.array [x,y,z,w], ls', m) := by
  unfold evalRvalueV2
  dsimp only
  rw [h]
  simp only [argValues, checkValUniformV2, hx, hy, hz, hw]
  <;> rfl

private theorem validArray {x y z w : Val}
    (hx : checkValV2 x t = true) (hy : checkValV2 y t = true)
    (hz : checkValV2 z t = true) (hw : checkValV2 w t = true) :
    checkValV2 (.array [x,y,z,w]) (.array t 4) = true := by
  change (true && (checkValV2 x t && (checkValV2 y t && (checkValV2 z t &&
    (checkValV2 w t && true))))) = true
  rw [hx, hy, hz, hw]
  rfl

private theorem run (q) (h : ValidEntryArgsV2 Captured.body_0 q) :
    WellFormedV2 prog q ∧ BehaviorV2 prog q (.returned ⟨result q.args, q.callerMem⟩) := by
  have hc : checkArgsMatchV2 q.args [.array t 4, .array t 2] = true := h.2.1
  apply wellFormed_and_behaviorV2_of_runsV2 (initStateV2_ok_of_admitted
    (p := prog) rfl (by decide) h)
  have hm := h.1
  generalize q.callerMem = cm at hm ⊢
  generalize q.args = xs at hc ⊢
  obtain ⟨a,b,c,d,k,l,rfl,ha,hb,hc',hd,hk,hl⟩ := args hc
  simp only [result, u32, norm ha, norm hb, norm hc', norm hd, norm hk, norm hl]
  have ha64 : a < 2^64 := by omega
  have hc64 : c < 2^64 := by omega
  have hp : 0xD2511F53 * a < 2^64 := by omega
  have hq : 0xCD9E8D57 * c < 2^64 := by omega
  have hpH : 0xD2511F53 * a / 2^32 < 2^32 := by omega
  have hqH : 0xCD9E8D57 * c / 2^32 < 2^32 := by omega
  have hpL : 0xD2511F53 * a % 2^32 < 2^32 := by omega
  have hqL : 0xCD9E8D57 * c % 2^32 < 2^32 := by omega
  have hpd := Nat.xor_lt_two_pow hpH hd
  have hqb := Nat.xor_lt_two_pow hqH hb
  have hx := valid (Nat.xor_lt_two_pow hqb hk)
  have hz := valid (Nat.xor_lt_two_pow hpd hl)
  -- Multiply ctr[0] and split the exact product into low and high words.
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid ha) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (up ha)) (write (wide ha64) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_sysrootNum_ok (body := Captured.body_0)
    rfl rfl rfl rfl rfl rfl (mul (by decide) ha64 hp)
    (writeCall (write (i := 3) (wide hp) rfl rfl))) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (wide hp) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (down hp)) (write (valid hpL) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (wide hp) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (shr hp)) (write (wide (Nat.lt_trans hpH (by decide))) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (high hpH)) (write (valid hpH) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  -- Multiply ctr[2] and split the exact product into low and high words.
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hc') rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (up hc')) (write (wide hc64) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_sysrootNum_ok (body := Captured.body_0)
    rfl rfl rfl rfl rfl rfl (mul (by decide) hc64 hq)
    (writeCall (write (i := 14) (wide hq) rfl rfl))) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (wide hq) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (down hq)) (write (valid hqL) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (wide hq) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (shr hq)) (write (wide (Nat.lt_trans hqH (by decide))) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (castWord rfl (high hqH)) (write (valid hqH) rfl rfl)) ?_
  refine runsV2_step rfl ?_
  -- Assemble the output lanes. Each constant index has a MIR bounds assertion.
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hqH) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hb) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (xor32 hqH hb)) (write (valid hqb) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hk) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (xor32 hqb hk)) (write hx rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hqL) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hpH) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hd) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (xor32 hpH hd)) (write (valid hpd) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hl) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (bin rfl rfl (xor32 hpd hl)) (write hz rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_))
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl rfl (write (valid hpL) rfl rfl)) ?_
  refine runsV2_step (evalStepV2_assign_local (body := Captured.body_0)
    rfl rfl rfl rfl (pack rfl hx (valid hqL) hz (valid hpL))
    (write (validArray hx (valid hqL) hz (valid hpL)) rfl rfl)) ?_
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl (runsV2_step rfl (runsV2_step rfl ?_)))
  refine runsV2_step rfl (runsV2_step rfl ?_)
  exact runsV2_done (evalStepV2_return_entry_ok hm rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl) rfl

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, ?_, ?_⟩
  · intro i body found
    match i with
    | 0 =>
      have he : Captured.body_0 = body := Option.some.inj found
      subst body
      exact ⟨found, by decide, fun q h _ => (run q h).1⟩
    | _ + 1 => cases found
  · exact ⟨Captured.body_0, rfl, fun q h => (run q h).2⟩

end Proof
