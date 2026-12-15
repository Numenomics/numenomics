module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- `usize::MAX + 1` on x86_64. -/
def usizeMod : Nat := 18446744073709551616

/-- A `usize` argument / return value carrying the natural number `n`. -/
def usz (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

/-- Normal return of the `usize` value `n` with empty caller memory. -/
def retUsz (n : Nat) : TerminalOut := .returned ⟨usz n, ⟨[]⟩⟩

/-- `flat_index(coord, stride, particle)` (= `SoaParticleBuffer::index`) terminates without
fault and returns exactly the mathematical `coord * stride + particle` whenever that value is
representable in `usize`. -/
noncomputable def flatIndexExact (p : Program) : Prop :=
  ∀ c s q : Nat, c < usizeMod → s < usizeMod → q < usizeMod → c * s + q < usizeMod →
    SatisfiesPost (entryProgForBody p 0) { args := [usz c, usz s, usz q] }
        (fun o => o = retUsz (c * s + q + 1)) /- MUTANT: false contract -/ ∧
      ¬ Diverges (entryProgForBody p 0) { args := [usz c, usz s, usz q] } ∧
      Behavior (entryProgForBody p 0) { args := [usz c, usz s, usz q] }
        (retUsz (c * s + q + 1))

/-- Client-side layout facts for the SoA buffer (`stride >= n_particles`,
`dim * stride <= usize::MAX`, `coord < dim`, `particle < stride`): the index fits in `usize`
(so `flatIndexExact` applies), is in bounds of the `dim * stride` backing `Vec`, and
`(coord, particle) ↦ index` is injective. -/
def soaLayoutFacts : Prop :=
  ∀ dim stride c q : Nat, c < dim → q < stride → dim * stride < usizeMod →
    c * stride + q < dim * stride ∧ c * stride + q < usizeMod ∧
    (∀ c' q' : Nat, c' < dim → q' < stride →
      c * stride + q = c' * stride + q' → c = c' ∧ q = q')

noncomputable def specs : Specs := ⟨fun _ _ => True, fun p => flatIndexExact p ∧ soaLayoutFacts⟩

end Spec

end
