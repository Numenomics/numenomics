module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- `usize::MAX + 1` (= `u64::MAX + 1`) on x86_64. -/
def usizeMod : Nat := 18446744073709551616

/-- `u64::MAX`, the all-ones 64-bit word. -/
def u64Max : Nat := 18446744073709551615

/-- A `usize` value carrying `n`. -/
def usz (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

/-- A `u64` value carrying `n`. -/
def u64v (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

/-- Fault-free termination with return value `v` (empty caller memory), and no other outcome. -/
noncomputable def returnsExactly (p : Program) (args : List Val) (v : Val) : Prop :=
  SatisfiesPost (entryProgForBody p 0) { args := args } (fun o => o = .returned ⟨v, ⟨[]⟩⟩) ∧
    ¬ Diverges (entryProgForBody p 0) { args := args } ∧
    Behavior (entryProgForBody p 0) { args := args } (.returned ⟨v, ⟨[]⟩⟩)

/-- `release_mask(bit) = !(1_u64 << bit)` is `u64::MAX - 2^bit` for every `bit < 64`: the
all-ones word with exactly bit `bit` cleared, i.e. the bitwise complement of the claim mask
`2^bit` (`(u64::MAX - 2^bit) + 2^bit = u64::MAX` with `2^bit <= u64::MAX`), so
`fetch_and(release_mask(bit))` clears exactly the bit `fetch_or(claim_mask(bit))` set. -/
noncomputable def releaseMaskExact (p : Program) : Prop :=
  ∀ b : Nat, b < 18446744073709551616 → /- MUTANT: precondition `b < 64` dropped -/ returnsExactly p [usz b] (u64v (u64Max - 2 ^ b))

noncomputable def specs : Specs := ⟨fun _ _ => True, releaseMaskExact⟩

end Spec

end
