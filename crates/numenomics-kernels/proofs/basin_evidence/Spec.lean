module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

/-- The rule in unbounded integers: a basin is excluded iff its gap exceeds the threshold by
more than the margin. -/
def excludes (gap margin threshold : Nat) : Nat :=
  if threshold + margin < gap then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def excludesResult : List Val → Val
  | [.scalar gap, .scalar margin, .scalar threshold] =>
      u32Word (excludes gap.bits.toNat margin.bits.toNat threshold.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    -- The compiled function computes the rule without wrap-around on every input.
    returns p 0 excludesResult ∧
    -- Complete characterization.
    (∀ gap margin threshold,
      (excludes gap margin threshold = 0 ∨ excludes gap margin threshold = 1) ∧
      (excludes gap margin threshold = 1 ↔ threshold + margin < gap)) ∧
    -- Soundness: if the gap is within `margin` of the true one, an excluded basin truly lies
    -- more than `threshold` below. The true gap is an integer and may be negative.
    (∀ (gap margin threshold : Nat) (truth : Int),
      (gap : Int) - truth ≤ margin → excludes gap margin threshold = 1 →
        (threshold : Int) < truth) ∧
    -- Monotone: a larger error or a stricter threshold never excludes more.
    (∀ gap gap' margin margin' threshold threshold',
      gap' ≤ gap → margin ≤ margin' → threshold ≤ threshold' →
        excludes gap' margin' threshold' ≤ excludes gap margin threshold) ∧
    -- An unbounded error, saturated to `u32::MAX`, excludes nothing.
    (∀ gap threshold, gap < u32Mod → excludes gap (u32Mod - 1) threshold = 0)
}

end Spec
end
