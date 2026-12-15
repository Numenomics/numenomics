module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def modulus : Nat := 2 ^ 64
def m : Nat := 2 ^ 24
def u32Mod : Nat := 2 ^ 32
def capD : Nat := 2 * m * m
def word (w : IntWidth) (n : Nat) : Val := .scalar ⟨w, false, BitVec.ofNat 128 n⟩
def w64 (n : Nat) : Val := word .i64 n

def visibilityModel (r j c n : Nat) : Bool :=
  decide (0 < c ∧ c < n ∧ r < n ∧ j < c)

def prefixModel (i k l h : Nat) : Bool :=
  decide (i < k ∧ k ≤ m ∧ l ≤ h ∧ h ≤ m ∧ (i = 0 → l = 0) ∧ (i + 1 = k → h = m))

def endpointModel (i k c : Nat) : Nat :=
  if 0 < k ∧ k ≤ m ∧ i ≤ k ∧ c ≤ m then i + (m - k) * c / m else m + 1

def deltaModel (l h : Nat) : Nat :=
  if l < h ∧ h ≤ m then h - l else 0

def ownsModel (l h t : Nat) : Bool :=
  decide (l ≤ t ∧ t < h ∧ h ≤ m)

def rankModel (n a : Nat) : Nat :=
  if 0 < n ∧ n < u32Mod ∧ 0 < a ∧ a < m then (n + 1) - (n + 1) * a / m else 0

def residualModel (n q z s : Nat) : Nat :=
  if 0 < z ∧ z ≤ m ∧ 0 < s ∧ s ≤ m ∧ n ≤ z ∧ q ≤ s then
    (s * n - q * z) + (q * z - s * n)
  else
    capD + 1

def acceptModel (d z s a b : Nat) : Bool :=
  decide (0 < z ∧ z ≤ m ∧ 0 < s ∧ s ≤ m ∧ 0 < b ∧ b ≤ 32767 ∧
    a ≤ b ∧ d ≤ capD ∧ b * d ≤ 2 * a * s * z)

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def d2 (f : Nat → Nat → Val) : List Val → Val
  | [.scalar a, .scalar b] => f a.bits.toNat b.bits.toNat
  | _ => .unit

def d3 (f : Nat → Nat → Nat → Val) : List Val → Val
  | [.scalar a, .scalar b, .scalar c] => f a.bits.toNat b.bits.toNat c.bits.toNat
  | _ => .unit

def d4 (f : Nat → Nat → Nat → Nat → Val) : List Val → Val
  | [.scalar a, .scalar b, .scalar c, .scalar d] =>
    f a.bits.toNat b.bits.toNat c.bits.toNat d.bits.toNat
  | _ => .unit

def d5 (f : Nat → Nat → Nat → Nat → Nat → Val) : List Val → Val
  | [.scalar a, .scalar b, .scalar c, .scalar d, .scalar e] =>
    f a.bits.toNat b.bits.toNat c.bits.toNat d.bits.toNat e.bits.toNat
  | _ => .unit

def visibilityResult : List Val → Val := d4 fun r j c n => .bool (visibilityModel r j c n)
def prefixResult : List Val → Val := d4 fun i k l h => .bool (prefixModel i k l h)
def endpointResult : List Val → Val := d3 fun i k c => w64 (endpointModel i k c)
def deltaResult : List Val → Val := d2 fun l h => w64 (deltaModel l h)
def ownsResult : List Val → Val := d3 fun l h t => .bool (ownsModel l h t)
def rankResult : List Val → Val := d2 fun n a => w64 (rankModel n a)
def residualResult : List Val → Val := d4 fun n q z s => w64 (residualModel n q z s)
def acceptResult : List Val → Val := d5 fun d z s a b => .bool (acceptModel d z s a b)

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 visibilityResult ∧
    returns p 1 prefixResult ∧
    returns p 2 endpointResult ∧
    returns p 3 deltaResult ∧
    returns p 4 ownsResult ∧
    returns p 5 rankResult ∧
    returns p 6 residualResult ∧
    returns p 7 acceptResult ∧
    (∀ r j c n, visibilityModel r j c n = true → j < c ∧ r < n ∧ 0 < c ∧ c < n) ∧
    (∀ k, 0 < k → k ≤ m → endpointModel 0 k 0 = 0 ∧ endpointModel k k m = m) ∧
    (∀ i k c1 c2, 0 < k → k ≤ m → i < k → c1 ≤ c2 → c2 ≤ m →
      endpointModel i k c1 + 1 ≤ endpointModel (i + 1) k c2 ∧
      endpointModel (i + 1) k c2 ≤ m) ∧
    (∀ l1 h1 h2 t, l1 < h1 → h1 < h2 → h2 ≤ m →
      ¬ (ownsModel l1 h1 t = true ∧ ownsModel h1 h2 t = true)) ∧
    (∀ n a, 0 < n → n < u32Mod → 0 < a → a < m →
      1 ≤ rankModel n a ∧ rankModel n a ≤ n + 1) ∧
    (∀ d z s a b, acceptModel d z s a b = true →
      0 < z ∧ 0 < s ∧ 0 < b ∧ b * d ≤ 2 * a * s * z)
}

end Spec
end
