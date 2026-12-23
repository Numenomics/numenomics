module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def words : Nat := 2 ^ 32
def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

/-- The choice in unbounded integers: `floor(word * n / 2^32)`. -/
def choice (word n : Nat) : Nat := word * n / words

/-- The first word that chooses `k`: `ceil(k * 2^32 / n)`. -/
def firstWord (n k : Nat) : Nat := (k * words + (n - 1)) / n

/-- The return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def choiceResult : List Val → Val
  | [.scalar word, .scalar n] => u32Word (choice word.bits.toNat n.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    -- The compiled function computes the choice without wrap-around on every input.
    returns p 0 choiceResult ∧
    -- The choice is an index below `n`.
    (∀ word n, word < words → 0 < n → choice word n < n) ∧
    -- The words that choose `k` are those from `firstWord n k` up to `firstWord n (k + 1)`.
    (∀ word n k, 0 < n →
      (choice word n = k ↔ firstWord n k ≤ word ∧ word < firstWord n (k + 1))) ∧
    -- These ranges cover all words.
    (∀ n, 0 < n → firstWord n 0 = 0 ∧ firstWord n n = words) ∧
    -- Each range holds `floor(2^32 / n)` or one more word, so the choice is uniform up to `2^-32`.
    (∀ n k, 0 < n →
      firstWord n k + words / n ≤ firstWord n (k + 1) ∧
      firstWord n (k + 1) ≤ firstWord n k + words / n + 1)
}

end Spec
end
