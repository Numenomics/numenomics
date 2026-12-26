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

def u64Max : Nat := 2 ^ 64 - 1
def argLimit : Nat := 1048576

def probeEvals (points directions : Nat) : Nat :=
  if points ≤ argLimit ∧ directions ≤ argLimit then points * (2 * directions + 1) else u64Max

def fitAffordable (left cost : Nat) : Nat := if cost ≤ left / 4 then 1 else 0

def admits (children dim before after : Nat) : Nat :=
  if 0 < children ∧ children < dim ∧ after ≤ before / 2 then 1 else 0

/-- `children * (spread / 1000)² ≥ 1`, in integers. -/
def worthwhile (children spread : Nat) : Nat :=
  if children ≤ argLimit ∧ spread ≤ argLimit ∧ 1000000 ≤ children * (spread * spread) then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def probeEvalsResult : List Val → Val
  | [.scalar points, .scalar directions] =>
      u64Word (probeEvals points.bits.toNat directions.bits.toNat)
  | _ => .unit

def fitAffordableResult : List Val → Val
  | [.scalar left, .scalar cost] => u32Word (fitAffordable left.bits.toNat cost.bits.toNat)
  | _ => .unit

def admitsResult : List Val → Val
  | [.scalar children, .scalar dim, .scalar before, .scalar after] =>
      u32Word (admits children.bits.toNat dim.bits.toNat before.bits.toNat after.bits.toNat)
  | _ => .unit

def worthwhileResult : List Val → Val
  | [.scalar children, .scalar spread] =>
      u32Word (worthwhile children.bits.toNat spread.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 probeEvalsResult ∧
    returns p 1 fitAffordableResult ∧
    returns p 2 admitsResult ∧
    returns p 3 worthwhileResult ∧
    -- A count that overflows is never affordable.
    (∀ left points directions, left < u64Mod →
      fitAffordable left (probeEvals points directions) = 1 →
        points ≤ argLimit ∧ directions ≤ argLimit) ∧
    -- An affordable fit leaves three quarters of the evaluations.
    (∀ left cost, fitAffordable left cost = 1 → cost ≤ left ∧ 3 * left ≤ 4 * (left - cost)) ∧
    -- An installed transport has children and drivers, and at least halves the spread.
    (∀ children dim before after, admits children dim before after = 1 ↔
      0 < children ∧ children < dim ∧ 2 * after ≤ before) ∧
    -- More children or more spread never count against a transport.
    (∀ children children' spread spread', children ≤ children' → children' ≤ argLimit →
      spread ≤ spread' → spread' ≤ argLimit →
      worthwhile children spread = 1 → worthwhile children' spread' = 1)
}

end Spec
end
