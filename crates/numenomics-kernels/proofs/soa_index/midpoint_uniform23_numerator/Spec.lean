module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

/-- Exact odd 24-bit numerator `2 * (w / 512) + 1` in `[1, 2^24 - 1]`. -/
def numerator (w : Nat) : Nat := (w / 512) * 2 + 1

def expectedResult : List Val → Val
  | [.scalar w] => u32Word (numerator w.bits.toNat)
  | _ => .unit

/-- Exact return on every valid `u32` input without overflow or fault. -/
noncomputable def returns (p : Program) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p 0) { args := args } (.returned ⟨expectedResult args, ⟨[]⟩⟩)

/-- Every 32-bit word maps to an odd integer strictly inside `[1, 2^24 - 1]`, guaranteeing
exact IEEE-754 binary32 representability of `numerator(w) * 2^-24` strictly inside `(0, 1)`. -/
def openUniformLaws : Prop :=
  ∀ w : Nat, w < u32Mod →
    1 ≤ numerator w ∧ numerator w ≤ 2 ^ 24 - 1 ∧ numerator w % 2 = 1

noncomputable def specs : Specs := ⟨fun _ _ => True, fun p => returns p ∧ openUniformLaws⟩

end Spec

end
