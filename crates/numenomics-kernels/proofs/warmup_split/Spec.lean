module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u64Mod : Nat := 2 ^ 64

def u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

/-- Least that the kernel gets for its warmup out of what is `left` of the run. -/
def floorOf (left : Nat) : Nat := 2 * (left / 5)

def searchShare (window left : Nat) : Nat :=
  if window < left - floorOf left then window else left - floorOf left

def kernelShare (window left : Nat) : Nat :=
  if left < window then left else if floorOf left < window then window else floorOf left

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def searchShareResult : List Val → Val
  | [.scalar window, .scalar left] => u64Word (searchShare window.bits.toNat left.bits.toNat)
  | _ => .unit

def kernelShareResult : List Val → Val
  | [.scalar window, .scalar left] => u64Word (kernelShare window.bits.toNat left.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 searchShareResult ∧
    returns p 1 kernelShareResult ∧
    -- The search stays within the window, and leaves the floor untouched.
    (∀ window left, searchShare window left ≤ window ∧
      searchShare window left + floorOf left ≤ left) ∧
    -- The floor is two fifths, up to rounding, and nothing only if next to nothing is left.
    (∀ left, 2 * left ≤ 5 * floorOf left + 8 ∧ 5 * floorOf left ≤ 2 * left ∧
      (5 ≤ left → 0 < floorOf left)) ∧
    -- The kernel gets at least the floor, never more than there is, and all of the window.
    (∀ window left, floorOf left ≤ kernelShare window left ∧ kernelShare window left ≤ left ∧
      (window ≤ left → window ≤ kernelShare window left)) ∧
    -- Whatever part of its share the search spends, the kernel then gets two fifths of the rest,
    -- and its warmup ends no earlier than the window would have.
    (∀ window left spent, window ≤ left → spent ≤ searchShare window left →
      floorOf (left - spent) ≤ kernelShare (window - spent) (left - spent) ∧
      window ≤ spent + kernelShare (window - spent) (left - spent) ∧
      spent + kernelShare (window - spent) (left - spent) ≤ left) ∧
    -- A search of a run that can afford it does not leave the kernel with nothing.
    (∀ window left spent, 9 ≤ left → spent ≤ searchShare window left →
      floorOf left ≤ left - spent ∧ (5 ≤ left - spent →
        0 < kernelShare (window - spent) (left - spent))) ∧
    -- Empty budgets.
    (∀ left, searchShare 0 left = 0) ∧
    (∀ window, searchShare window 0 = 0 ∧ kernelShare window 0 = 0)
}

end Spec
end
