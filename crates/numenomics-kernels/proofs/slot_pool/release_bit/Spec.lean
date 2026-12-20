module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- `usize::MAX + 1` on x86_64. -/
def usizeMod : Nat := 18446744073709551616

/-- A `usize` value carrying `n`. -/
def usz (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

/-- Fault-free termination with return value `v` (empty caller memory), and no other outcome. -/
noncomputable def returnsExactly (p : Program) (args : List Val) (v : Val) : Prop :=
  SatisfiesPost (entryProgForBody p 0) { args := args } (fun o => o = .returned ⟨v, ⟨[]⟩⟩) ∧
    ¬ Diverges (entryProgForBody p 0) { args := args } ∧
    Behavior (entryProgForBody p 0) { args := args } (.returned ⟨v, ⟨[]⟩⟩)

/-- `release_bit(slot_idx) = slot_idx % 64` returns the exact bit offset within its word for every `usize`. -/
noncomputable def releaseBitExact (p : Program) : Prop :=
  ∀ s : Nat, s < usizeMod → returnsExactly p [usz s] (usz (s % 64))

/-- Bounds and inverse laws: `release_bit(slot) < 64` so `release_mask(release_bit(slot))` is in-domain. -/
def releaseBitLaws : Prop :=
  (∀ s : Nat, s % 64 < 64) ∧
  (∀ s : Nat, (s / 64) * 64 + s % 64 = s) ∧
  (∀ w b : Nat, b < 64 → (w * 64 + b) % 64 = b)

noncomputable def specs : Specs := ⟨fun _ _ => True, fun p => releaseBitExact p ∧ releaseBitLaws⟩

end Spec

end
