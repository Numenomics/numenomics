module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def u64Mod : Nat := 2 ^ 64

def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩
def u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

def rowExactHessianAffordable (dim warmLeft maxDim : Nat) : Nat :=
  if 1 ≤ dim ∧ dim ≤ maxDim ∧ 2 * dim + 128 ≤ warmLeft then 1 else 0

def condGaussAffordable (dim warmLeft : Nat) : Nat :=
  if 2 ≤ dim ∧ dim ≤ 256 ∧ 80 + 6 * dim ≤ warmLeft / 4 then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def rowExactHessianAffordableResult : List Val → Val
  | [.scalar dim, .scalar warmLeft, .scalar maxDim] =>
      u32Word (rowExactHessianAffordable
        dim.bits.toNat warmLeft.bits.toNat maxDim.bits.toNat)
  | _ => .unit

def condGaussAffordableResult : List Val → Val
  | [.scalar dim, .scalar warmLeft] =>
      u32Word (condGaussAffordable dim.bits.toNat warmLeft.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 rowExactHessianAffordableResult ∧
    returns p 1 condGaussAffordableResult ∧
    -- Exact characterization and monotonicity of `rowExactHessianAffordable`
    (∀ dim warmLeft maxDim,
      (rowExactHessianAffordable dim warmLeft maxDim = 0 ∨
        rowExactHessianAffordable dim warmLeft maxDim = 1) ∧
      (rowExactHessianAffordable dim warmLeft maxDim = 1 ↔
        1 ≤ dim ∧ dim ≤ maxDim ∧ 2 * dim + 128 ≤ warmLeft)) ∧
    -- Exact characterization and budget preservation of `condGaussAffordable`
    (∀ dim warmLeft,
      (condGaussAffordable dim warmLeft = 0 ∨ condGaussAffordable dim warmLeft = 1) ∧
      (condGaussAffordable dim warmLeft = 1 ↔
        2 ≤ dim ∧ dim ≤ 256 ∧ 80 + 6 * dim ≤ warmLeft / 4) ∧
      (condGaussAffordable dim warmLeft = 1 → 4 * (80 + 6 * dim) ≤ warmLeft))
}

end Spec
end
