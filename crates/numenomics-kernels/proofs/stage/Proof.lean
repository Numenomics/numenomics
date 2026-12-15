prelude
import Expected
import Init.Data.BitVec.Lemmas
import Init.Data.List.Lemmas
import Init.Data.Nat.Lemmas
import Init.Data.Nat.Bitwise.Lemmas
import Init.Omega
import Init.Tactics
import Anneal.MirSymExec
import Anneal.MirSymExec.Bits
import Anneal.MirWp.Reflection
import Anneal.MirWp.Scalars

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirSymExec
  Anneal.MirTotal Anneal.MirWp

/-! ### Model-level lemmas (pure `BitVec 32`) -/

theorem model_bit (s l : BitVec 32) (i : Nat) :
    (Spec.model s l).getLsbD i =
      (decide (i < 32) && if i < 20 then l.getLsbD i else s.getLsbD (i - 20)) := by
  unfold Spec.model
  by_cases h32 : i < 32
  · by_cases h20 : i < 20
    · have hc : (BitVec.ofNat 32 1048575).getLsbD i = true := by
        rw [BitVec.getLsbD_ofNat, show (1048575 : Nat) = 2 ^ 20 - 1 from rfl,
          Nat.testBit_two_pow_sub_one]; simp [h32, h20]
      rw [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, hc]; simp [h32, h20]
    · have hc : (BitVec.ofNat 32 1048575).getLsbD i = false := by
        rw [BitVec.getLsbD_ofNat, show (1048575 : Nat) = 2 ^ 20 - 1 from rfl,
          Nat.testBit_two_pow_sub_one]; simp [h20]
      rw [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, hc]; simp [h32, h20]
  · simp [h32, BitVec.getLsbD_of_ge _ _ (Nat.le_of_not_lt h32)]

theorem bit_zero_of_lt {x : BitVec 32} {k : Nat} (hx : x.toNat < 2 ^ k) {i : Nat} (hi : k ≤ i) :
    x.getLsbD i = false := by
  rw [BitVec.getLsbD, Nat.testBit_lt_two_pow]
  exact Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by decide) hi)

theorem model_injective (s₁ l₁ s₂ l₂ : BitVec 32)
    (hs₁ : s₁.toNat < 2 ^ 12) (hl₁ : l₁.toNat < 2 ^ 20)
    (hs₂ : s₂.toNat < 2 ^ 12) (hl₂ : l₂.toNat < 2 ^ 20)
    (h : Spec.model s₁ l₁ = Spec.model s₂ l₂) : s₁ = s₂ ∧ l₁ = l₂ := by
  constructor
  · apply BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases h12 : i < 12
    · have := congrArg (fun m => m.getLsbD (i + 20)) h
      simp only [model_bit] at this
      simpa [show i + 20 < 32 by omega, show ¬ (i + 20 < 20) by omega] using this
    · rw [bit_zero_of_lt hs₁ (by omega), bit_zero_of_lt hs₂ (by omega)]
  · apply BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases h20 : i < 20
    · have := congrArg (fun m => m.getLsbD i) h
      simp only [model_bit] at this
      simpa [show i < 32 by omega, h20] using this
    · rw [bit_zero_of_lt hl₁ (by omega), bit_zero_of_lt hl₂ (by omega)]


/-! ### Symbolic execution of the captured MIR -/

noncomputable def stageSym : SymScalar :=
  .binOp .bitOr
    (.shift .shl (.var 0 .i32 false) (.lit ⟨.i32, true, BitVec.ofNat 128 20⟩))
    (.binOp .bitAnd (.var 1 .i32 false) (.lit ⟨.i32, false, BitVec.ofNat 128 1048575⟩))

noncomputable def symArgs : List SymVal := [.scalar (.var 0 .i32 false), .scalar (.var 1 .i32 false)]

/-- Reflective symbolic execution of the single basic block: returns `stageSym`. -/
theorem tree : symRun Captured.body_0 20 (symEntry Captured.body_0 symArgs) = .ret (.scalar stageSym) := rfl

noncomputable def expBits (i : Nat) : BitSrc :=
  if i < 20 then .varBit 1 i else .varBit 0 (i - 20)

/-- Reflective bit-level summary of `stageSym` on its low 32 bits. -/
theorem bits_ok : stageSym.bitsAre 32 expBits = true := rfl

theorem trunc32 (x : BitVec 32) : truncateBits .i32 (x.setWidth 128) = x.setWidth 128 := by
  apply BitVec.eq_of_toNat_eq
  rw [toNat_truncateBits]
  have hm : intWidthModulus .i32 = 2 ^ 32 := rfl
  rw [hm]
  exact Nat.mod_eq_of_lt (by rw [BitVec.toNat_setWidth]; have := x.isLt; omega)

theorem of_trunc (b : BitVec 128) (h : truncateBits .i32 b = b) :
    b = (b.setWidth 32).setWidth 128 := by
  apply BitVec.eq_of_toNat_eq
  have h1 := congrArg BitVec.toNat h
  rw [toNat_truncateBits] at h1
  have hm : intWidthModulus .i32 = 2 ^ 32 := rfl
  rw [hm] at h1
  change b.toNat % 2 ^ 32 = b.toNat at h1
  simp only [BitVec.toNat_setWidth]
  have := b.isLt; omega

noncomputable def env (s l : BitVec 32) : SymEnv := fun i => if i = 0 then Spec.u32 s else Spec.u32 l

theorem args_eq (s l : BitVec 32) : symArgs.map (SymVal.eval (env s l)) = [Spec.u32 s, Spec.u32 l] := by
  simp only [symArgs, List.map, SymVal.eval, SymScalar.eval, env, Spec.u32]
  simp [truncateBitsComp_eq, trunc32]

theorem valid (s l : BitVec 32) : ValidEntryArgs Captured.body_0 [Spec.u32 s, Spec.u32 l] := by
  have hs := Anneal.MirWp.checkVal_scalar_truncateBits .i32 false (s.setWidth 128)
  have hl := Anneal.MirWp.checkVal_scalar_truncateBits .i32 false (l.setWidth 128)
  rw [trunc32] at hs hl
  change (checkVal (Spec.u32 s) (.int .i32 false) && (checkVal (Spec.u32 l) (.int .i32 false) && true)) = true
  simp only [Spec.u32, hs, hl]; rfl

theorem eval_eq (s l : BitVec 32) :
    stageSym.eval (env s l) = ⟨.i32, false, (Spec.model s l).setWidth 128⟩ := by
  have hMeta := symScalar_eval_meta (env s l) stageSym rfl
  generalize hE : stageSym.eval (env s l) = sv at hMeta
  obtain ⟨w, sg, b⟩ := sv
  · 
    obtain ⟨hw, hsg, hwf⟩ := hMeta
    change w = .i32 at hw; change sg = false at hsg
    subst hw; subst hsg
    have hTr : truncateBits .i32 b = b := beq_iff_eq.mp hwf
    apply congrArg (ScalarVal.mk .i32 false)
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_setWidth, model_bit]
    by_cases h32 : i < 32
    · have hAg := SymScalar.bitsAre_sound bits_ok (env s l) i h32
      rw [hE] at hAg
      unfold expBits at hAg
      by_cases h20 : i < 20
      · simp only [h20, ite_true] at hAg
        simp only [BitSrc.Agrees, env, Spec.u32] at hAg
        rw [show Anneal.BitVec.getLsbD b i = b.getLsbD i from rfl] at hAg
        rw [hAg]; simp [h32, h20, show Anneal.BitVec.getLsbD (l.setWidth 128) i = (l.setWidth 128).getLsbD i from rfl, BitVec.getLsbD_setWidth]
      · simp only [h20, ite_false] at hAg
        simp only [BitSrc.Agrees, env, Spec.u32] at hAg
        rw [show Anneal.BitVec.getLsbD b i = b.getLsbD i from rfl] at hAg
        rw [hAg]; simp [h32, h20, show Anneal.BitVec.getLsbD (s.setWidth 128) (i - 20) = (s.setWidth 128).getLsbD (i - 20) from rfl, BitVec.getLsbD_setWidth]
        simp [show i - 20 < 128 by omega, hi]
    · rw [of_trunc b hTr, BitVec.getLsbD_setWidth]; simp [h32]

theorem out_eq (s l : BitVec 32) :
    (SymVal.scalar stageSym).eval (env s l) = Spec.u32 (Spec.model s l) := by
  show Val.scalar (stageSym.eval (env s l)) = _
  rw [eval_eq]; rfl

theorem run (s l : BitVec 32) :
    WellFormed (entryProgForBody Captured.program 0) { args := [Spec.u32 s, Spec.u32 l] } ∧
    Behavior (entryProgForBody Captured.program 0) { args := [Spec.u32 s, Spec.u32 l] }
      (.returned ⟨Spec.u32 (Spec.model s l), ⟨[]⟩⟩) := by
  have h := symRun_entry_behavior (p := Captured.program) (defId := 0)
    (body := Captured.body_0) (fuel := 20) (args := symArgs) (out := .scalar stageSym)
    rfl rfl (env s l) (by rw [args_eq]; exact valid s l) tree
  rw [args_eq, out_eq] at h
  exact ⟨h.2.2.2.2.1, h.2.2.1⟩

theorem args_cases (args : List Val) (h : ValidEntryArgs Captured.body_0 args) :
    ∃ s l, args = [Spec.u32 s, Spec.u32 l] := by
  have hTys : (Captured.body_0.locals.drop 1).take Captured.body_0.argumentCount =
      [.int .i32 false, .int .i32 false] := rfl
  unfold ValidEntryArgs at h
  rw [hTys] at h
  match args, h with
  | [v₁, v₂], h =>
    have h' : (checkVal v₁ (.int .i32 false) && (checkVal v₂ (.int .i32 false) && true)) = true := h
    simp only [Bool.and_true, Bool.and_eq_true] at h'
    obtain ⟨b₁, rfl, h₁⟩ := checkVal_int_iff.mp h'.1
    obtain ⟨b₂, rfl, h₂⟩ := checkVal_int_iff.mp h'.2
    exact ⟨b₁.setWidth 32, b₂.setWidth 32, by
      simp only [Spec.u32]; rw [← of_trunc b₁ h₁, ← of_trunc b₂ h₂]⟩
  | [], h => simp [checkArgsMatch] at h
  | [_], h => simp [checkArgsMatch] at h
  | _ :: _ :: _ :: _, h => simp [checkArgsMatch] at h

theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro id body found
    cases id with
    | zero =>
      have hb : Captured.body_0 = body := Option.some.inj found
      subst hb
      refine ⟨found, rfl, ?_⟩
      intro args hv _
      obtain ⟨s, l, rfl⟩ := args_cases args hv
      exact (run s l).1
    | succ id => cases found
  · exact ⟨fun s l => (run s l).2, model_injective⟩

end Proof
