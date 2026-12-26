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

/-- Exact integer spec for `imh_before_symmetry_gate`. -/
def imhBeforeSymmetry (scoutExhausted multimodal nBasins hasPrunedTraps originFixed imhEligible : Nat) : Nat :=
  if scoutExhausted = 0 ∧ multimodal = 0 ∧ nBasins = 1 ∧ hasPrunedTraps = 0 ∧
      originFixed = 1 ∧ imhEligible = 1 then 1 else 0

/-- Exact integer spec for `symmetrize_metric_use_dense`. -/
def symmetrizeMetricUseDense (allowDense metricHasDense dim maxDenseDim : Nat) : Nat :=
  if allowDense = 1 ∧ metricHasDense = 1 ∧ 2 ≤ dim ∧ dim ≤ maxDenseDim then 1 else 0

/-- The return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def choiceResult : List Val → Val
  | [.scalar word, .scalar n] => u32Word (choice word.bits.toNat n.bits.toNat)
  | _ => .unit

def imhBeforeSymmetryResult : List Val → Val
  | [.scalar se, .scalar mm, .scalar nb, .scalar pt, .scalar ofix, .scalar elig] =>
      u32Word (imhBeforeSymmetry
        se.bits.toNat mm.bits.toNat nb.bits.toNat
        pt.bits.toNat ofix.bits.toNat elig.bits.toNat)
  | _ => .unit

def symmetrizeMetricUseDenseResult : List Val → Val
  | [.scalar ad, .scalar hd, .scalar d, .scalar md] =>
      u32Word (symmetrizeMetricUseDense ad.bits.toNat hd.bits.toNat d.bits.toNat md.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    -- The compiled functions compute exact integer results without wrap-around on every input.
    returns p 0 choiceResult ∧
    returns p 1 imhBeforeSymmetryResult ∧
    returns p 2 symmetrizeMetricUseDenseResult ∧
    -- `symmetry_choice` invariants:
    (∀ word n, word < words → 0 < n → choice word n < n) ∧
    (∀ word n k, 0 < n →
      (choice word n = k ↔ firstWord n k ≤ word ∧ word < firstWord n (k + 1))) ∧
    (∀ n, 0 < n → firstWord n 0 = 0 ∧ firstWord n n = words) ∧
    (∀ n k, 0 < n →
      firstWord n k + words / n ≤ firstWord n (k + 1) ∧
      firstWord n (k + 1) ≤ firstWord n k + words / n + 1) ∧
    -- `imh_before_symmetry_gate` strict binary guard invariants:
    (∀ se mm nb pt ofix elig,
      (imhBeforeSymmetry se mm nb pt ofix elig = 0 ∨
        imhBeforeSymmetry se mm nb pt ofix elig = 1) ∧
      (imhBeforeSymmetry se mm nb pt ofix elig = 1 ↔
        se = 0 ∧ mm = 0 ∧ nb = 1 ∧ pt = 0 ∧ ofix = 1 ∧ elig = 1)) ∧
    -- `symmetrize_metric_use_dense` strict binary guard invariants:
    (∀ ad hd d md,
      (symmetrizeMetricUseDense ad hd d md = 0 ∨
        symmetrizeMetricUseDense ad hd d md = 1) ∧
      (symmetrizeMetricUseDense ad hd d md = 1 ↔
        ad = 1 ∧ hd = 1 ∧ 2 ≤ d ∧ d ≤ md))
}

end Spec
end
