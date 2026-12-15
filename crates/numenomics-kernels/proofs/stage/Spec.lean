prelude
import Trusted.MirSemantics
import Init.Data.BitVec.Basic

/-! Specification for `stage_chain_id` (numenomics@d493d01), Rust:
`(stage_tag << 20) | (local_id & 0x000F_FFFF)` on `u32`. -/

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Reference model on 32-bit words (Lean `BitVec 32` ops = Rust `u32` wrapping ops). -/
def model (s l : BitVec 32) : BitVec 32 := (s <<< 20) ||| (l &&& BitVec.ofNat 32 1048575)

/-- A Rust `u32` value as an Anneal MIR value. -/
def u32 (x : BitVec 32) : Val := .scalar ⟨.i32, false, x.setWidth 128⟩

def specs : Specs :=
  { safety := fun _ _ => True
    property := fun program =>
      -- (1) for every pair of `u32` inputs the captured MIR returns `model s l`
      (∀ s l : BitVec 32,
        Behavior (entryProgForBody program 0) { args := [u32 s, u32 l] }
          (.returned ⟨u32 (model s l), ⟨[]⟩⟩)) ∧
      -- (2) the model is injective on `stage_tag < 2^12`, `local_id < 2^20`
      (∀ s₁ l₁ s₂ l₂ : BitVec 32,
        s₁.toNat < 2 ^ 12 → l₁.toNat < 2 ^ 20 → s₂.toNat < 2 ^ 12 → l₂.toNat < 2 ^ 20 →
        model s₁ l₁ = model s₂ l₂ → s₁ = s₂ ∧ l₁ = l₂) }

end Spec
