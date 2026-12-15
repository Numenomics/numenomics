module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def modulus : Nat := 2 ^ 64
def word (w : IntWidth) (n : Nat) : Val := .scalar ⟨w, false, BitVec.ofNat 128 n⟩

def capHalvings (m : Nat) : Nat := min m 10
def dyadicSteps (k : Nat) : Nat := 2 ^ (k % 32)

def foldInside (inside lo hi : Bool) : Bool :=
  if lo then false else if !inside && hi then true else inside

def foldPeaks (peaks : Nat) (inside lo hi : Bool) : Nat :=
  if !lo && !inside && hi then (peaks + 1) % modulus else peaks

/-- Each return is exact, with the original caller memory, on every valid entry. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p i) q (.returned ⟨f q.args, q.callerMem⟩)

def capResult : List Val → Val
  | [.scalar m] => word .i8 (capHalvings m.bits.toNat)
  | _ => .unit

def dyadicResult : List Val → Val
  | [.scalar k] => word .i32 (dyadicSteps k.bits.toNat)
  | _ => .unit

def foldInsideResult : List Val → Val
  | [.bool inside, .bool lo, .bool hi] => .bool (foldInside inside lo hi)
  | _ => .unit

def foldPeaksResult : List Val → Val
  | [.scalar p, .bool inside, .bool lo, .bool hi] =>
      word .isize (foldPeaks p.bits.toNat inside lo hi)
  | _ => .unit

noncomputable def specs : SpecsV2 := {
  property := fun p =>
    returns p 0 capResult ∧ returns p 1 dyadicResult ∧
    returns p 2 foldInsideResult ∧ returns p 3 foldPeaksResult ∧
    (∀ m, capHalvings m ≤ 10 ∧ dyadicSteps (capHalvings m) = 2 ^ (capHalvings m) ∧
      1 ≤ dyadicSteps (capHalvings m) ∧ dyadicSteps (capHalvings m) ≤ 1024) ∧
    (∀ hi, foldInside true false hi = true) ∧
    (∀ pk hi, foldPeaks pk true false hi = pk) ∧
    (∀ pk, pk + 1 < modulus →
      foldPeaks pk false false true = pk + 1 ∧ foldInside false false true = true)
}

end Spec
end
