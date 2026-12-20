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

/-- Total mathematical model of `padded_stride(n_particles, warp_align)`.
Returns `none` iff `warp_align = 0` or `n_particles + (warp_align - 1)` overflows `usize`;
otherwise returns `some` rounded up to the next multiple of `warp_align`. -/
def paddedStrideModel (n w : Nat) : Option Nat :=
  if w = 0 then
    none
  else if n + (w - 1) < usizeMod then
    some (((n + (w - 1)) / w) * w)
  else
    none

def paddedStrideVal (n w : Nat) : Val :=
  match paddedStrideModel n w with
  | none => .optionVal none
  | some s => .optionVal (some (usz s))

def expectedResult : List Val → Val
  | [.scalar n, .scalar w] => paddedStrideVal n.bits.toNat w.bits.toNat
  | _ => .unit

/-- Exact return (with original caller memory) on every valid entry. -/
noncomputable def returns (p : Program) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p 0) q (.returned ⟨expectedResult q.args, q.callerMem⟩)

/-- Key layout invariants of `paddedStrideModel`:
1. On `some s`: `0 < w`, `n + (w - 1) < usizeMod`, `s % w = 0`, `n ≤ s`, `s < n + w`, `s < usizeMod`.
2. On `none`: `w = 0 ∨ usizeMod ≤ n + (w - 1)`. -/
def strideLaws : Prop :=
  ∀ n w : Nat,
    (match paddedStrideModel n w with
     | some s =>
         0 < w ∧ n + (w - 1) < usizeMod ∧ s % w = 0 ∧ n ≤ s ∧ s < n + w ∧ s < usizeMod
     | none => w = 0 ∨ usizeMod ≤ n + (w - 1))

noncomputable def specs : SpecsV2 := {
  property := fun p => returns p ∧ strideLaws
}

end Spec
end
