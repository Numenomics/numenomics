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

/-- Mathematical model of `n_words(capacity) = capacity.div_ceil(64)`.
Exact over unbounded `Nat`, including `capacity = 0` and `capacity = usize::MAX`. -/
def nWordsModel (cap : Nat) : Nat := (cap + 63) / 64

def expectedResult : List Val → Val
  | [.scalar c] => usz (nWordsModel c.bits.toNat)
  | _ => .unit

/-- Exact return (with original caller memory) on every valid entry. -/
noncomputable def returns (p : Program) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p 0) q (.returned ⟨expectedResult q.args, q.callerMem⟩)

/-- Minimal covering invariants of `nWordsModel`:
1. `cap = 0 → nWordsModel cap = 0`.
2. `cap ≤ nWordsModel cap * 64` (every slot `0..cap` has a bit in the bitmap).
3. `0 < nWordsModel cap → (nWordsModel cap - 1) * 64 < cap` (no wasted trailing word). -/
def nWordsLaws : Prop :=
  ∀ cap : Nat,
    (cap = 0 → nWordsModel cap = 0) ∧
    cap ≤ nWordsModel cap * 64 ∧
    (0 < nWordsModel cap → (nWordsModel cap - 1) * 64 < cap)

noncomputable def specs : SpecsV2 := {
  property := fun p => returns p ∧ nWordsLaws
}

end Spec
end
