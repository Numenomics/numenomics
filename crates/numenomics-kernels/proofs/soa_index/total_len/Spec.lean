module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

/-- `usize::MAX + 1` on x86_64. -/
def usizeMod : Nat := 2 ^ 64

/-- A `usize` scalar value carrying `n`. -/
def usz (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

/-- Mathematical model of `total_len(dim, stride) = dim.checked_mul(stride)`. -/
def totalLenModel (dim stride : Nat) : Option Nat :=
  if dim * stride < usizeMod then some (dim * stride) else none

def totalLenVal (dim stride : Nat) : Val :=
  match totalLenModel dim stride with
  | none => .optionVal none
  | some n => .optionVal (some (usz n))

def expectedResult : List Val → Val
  | [.scalar d, .scalar s] => totalLenVal d.bits.toNat s.bits.toNat
  | _ => .unit

/-- Exact return (with original caller memory) on every valid entry. -/
noncomputable def returns (p : Program) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p 0) q (.returned ⟨expectedResult q.args, q.callerMem⟩)

/-- `totalLenModel` yields `some n` iff `n = dim * stride < usizeMod`, and `none` iff
the product overflows `usize`. -/
def totalLenLaws : Prop :=
  ∀ d s : Nat,
    (∀ n, totalLenModel d s = some n ↔ d * s = n ∧ n < usizeMod) ∧
    (totalLenModel d s = none ↔ usizeMod ≤ d * s)

noncomputable def specs : SpecsV2 := {
  property := fun p => returns p ∧ totalLenLaws
}

end Spec
end
