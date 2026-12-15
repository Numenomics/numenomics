module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def modulus : Nat := 2 ^ 64
def word (w : IntWidth) (n : Nat) : Val := .scalar ⟨w, false, BitVec.ofNat 128 n⟩

def model (n p e : Nat) : Nat :=
  if e % 2 = p % 2 then (n + 1) / 2 else n / 2

def reserve (c : Nat) : Nat := (300 + 32 * c) % modulus
def allowance (w r : Nat) : Nat := min 32 (w - r)
def latch (l b : Bool) : Bool := l || b

/-- Each return is exact, with the original caller memory, on every valid entry. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p i) q (.returned ⟨f q.args, q.callerMem⟩)

def countResult : List Val → Val
  | [.scalar n, .scalar p, .scalar e] => word .isize (model n.bits.toNat p.bits.toNat e.bits.toNat)
  | _ => .unit

def reserveResult : List Val → Val
  | [.scalar c] => word .i64 (reserve c.bits.toNat)
  | _ => .unit

def allowanceResult : List Val → Val
  | [.scalar w, .scalar r] => word .i64 (allowance w.bits.toNat r.bits.toNat)
  | _ => .unit

def latchResult : List Val → Val
  | [.bool l, .bool b] => .bool (latch l b)
  | _ => .unit

noncomputable def specs : SpecsV2 := {
  property := fun p =>
    returns p 0 countResult ∧ returns p 1 reserveResult ∧
    returns p 2 allowanceResult ∧ returns p 3 latchResult ∧
    (∀ a b s e, model a s e + model b ((s + a) % 2) e = model (a + b) s e) ∧
    (∀ c, 300 + 32 * c < modulus → reserve c = 300 + 32 * c) ∧
    (∀ w r, allowance w r ≤ 32 ∧ (r ≤ w → allowance w r + r ≤ w) ∧
      (w < r → allowance w r = 0)) ∧
    (∀ l b, l = true → latch l b = true)
}

end Spec
end
