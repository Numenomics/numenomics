module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32

def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def irPassAdmitStructural (hasCert hasOpaque spdOk : Nat) : Nat :=
  if hasCert != 0 && hasOpaque == 0 && spdOk != 0 then 1 else 0

def cprColorConflict (sameRow colA colB colorA colorB : Nat) : Nat :=
  if sameRow != 0 && colA != colB && colorA == colorB then 1 else 0

def schurBlockDimsValid (total core elim maxBlock : Nat) : Nat :=
  if decide (0 < elim) && decide (elim ≤ maxBlock) && decide (elim ≤ total) &&
      core == total - elim then 1 else 0

def outputContractAllowsRqmc (contractTag : Nat) : Nat :=
  if contractTag == 1 then 1 else 0

def sobolDigitalShiftXor (point shift : Nat) : Nat :=
  point ^^^ shift

def defensiveAlphaBpsValid (alphaBps minAlphaBps : Nat) : Nat :=
  if decide (0 < minAlphaBps) && decide (minAlphaBps ≤ 10000) &&
      decide (minAlphaBps ≤ alphaBps) && decide (alphaBps ≤ 10000) then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def irPassAdmitResult : List Val → Val
  | [.scalar hasCert, .scalar hasOpaque, .scalar spdOk] =>
      u32Word (irPassAdmitStructural hasCert.bits.toNat hasOpaque.bits.toNat spdOk.bits.toNat)
  | _ => .unit

def cprColorConflictResult : List Val → Val
  | [.scalar sameRow, .scalar colA, .scalar colB, .scalar colorA, .scalar colorB] =>
      u32Word (cprColorConflict sameRow.bits.toNat colA.bits.toNat colB.bits.toNat
        colorA.bits.toNat colorB.bits.toNat)
  | _ => .unit

def schurBlockDimsResult : List Val → Val
  | [.scalar total, .scalar core, .scalar elim, .scalar maxBlock] =>
      u32Word (schurBlockDimsValid total.bits.toNat core.bits.toNat
        elim.bits.toNat maxBlock.bits.toNat)
  | _ => .unit

def outputContractRqmcResult : List Val → Val
  | [.scalar tag] =>
      u32Word (outputContractAllowsRqmc tag.bits.toNat)
  | _ => .unit

def sobolDigitalShiftResult : List Val → Val
  | [.scalar point, .scalar shift] =>
      u32Word (sobolDigitalShiftXor point.bits.toNat shift.bits.toNat)
  | _ => .unit

def defensiveAlphaBpsResult : List Val → Val
  | [.scalar alphaBps, .scalar minAlphaBps] =>
      u32Word (defensiveAlphaBpsValid alphaBps.bits.toNat minAlphaBps.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 irPassAdmitResult ∧
    returns p 1 cprColorConflictResult ∧
    returns p 2 schurBlockDimsResult ∧
    returns p 3 outputContractRqmcResult ∧
    returns p 4 sobolDigitalShiftResult ∧
    returns p 5 defensiveAlphaBpsResult ∧
    -- Astra §2.1 strict structural admission gate invariants
    (∀ c o s,
      (irPassAdmitStructural c o s = 0 ∨ irPassAdmitStructural c o s = 1) ∧
      (c = 0 → irPassAdmitStructural c o s = 0) ∧
      (o ≠ 0 → irPassAdmitStructural c o s = 0) ∧
      (s = 0 → irPassAdmitStructural c o s = 0) ∧
      (c ≠ 0 → o = 0 → s ≠ 0 → irPassAdmitStructural c o s = 1)) ∧
    -- CPR distance-2 coloring conflict invariants
    (∀ r ca cb ga gb,
      (cprColorConflict r ca cb ga gb = 0 ∨ cprColorConflict r ca cb ga gb = 1) ∧
      (r = 0 → cprColorConflict r ca cb ga gb = 0) ∧
      (ca = cb → cprColorConflict r ca cb ga gb = 0) ∧
      (ga ≠ gb → cprColorConflict r ca cb ga gb = 0) ∧
      (r ≠ 0 → ca ≠ cb → ga = gb → cprColorConflict r ca cb ga gb = 1) ∧
      cprColorConflict r ca cb ga gb = cprColorConflict r cb ca gb ga) ∧
    -- Schur block dimension invariants (overflow-free exact partition)
    (∀ t c e m,
      (schurBlockDimsValid t c e m = 0 ∨ schurBlockDimsValid t c e m = 1) ∧
      (e = 0 → schurBlockDimsValid t c e m = 0) ∧
      (m < e → schurBlockDimsValid t c e m = 0) ∧
      (t < e → schurBlockDimsValid t c e m = 0) ∧
      (schurBlockDimsValid t c e m = 1 ↔ 0 < e ∧ e ≤ m ∧ e ≤ t ∧ c + e = t)) ∧
    -- Output contract RQMC admission invariants
    (∀ tag,
      (outputContractAllowsRqmc tag = 0 ∨ outputContractAllowsRqmc tag = 1) ∧
      outputContractAllowsRqmc 0 = 0 ∧
      outputContractAllowsRqmc 1 = 1 ∧
      (tag ≠ 1 → outputContractAllowsRqmc tag = 0) ∧
      (outputContractAllowsRqmc tag = 1 ↔ tag = 1)) ∧
    -- Sobol digital shift XOR algebraic invariants
    (∀ point shift,
      sobolDigitalShiftXor (sobolDigitalShiftXor point shift) shift = point ∧
      sobolDigitalShiftXor point 0 = point ∧
      sobolDigitalShiftXor point point = 0 ∧
      sobolDigitalShiftXor point shift = sobolDigitalShiftXor shift point ∧
      (point < u32Mod → shift < u32Mod → sobolDigitalShiftXor point shift < u32Mod)) ∧
    -- Defensive mixture alpha bps invariants
    (∀ a m,
      (defensiveAlphaBpsValid a m = 0 ∨ defensiveAlphaBpsValid a m = 1) ∧
      (m = 0 → defensiveAlphaBpsValid a m = 0) ∧
      (10000 < m → defensiveAlphaBpsValid a m = 0) ∧
      (a < m → defensiveAlphaBpsValid a m = 0) ∧
      (10000 < a → defensiveAlphaBpsValid a m = 0) ∧
      (defensiveAlphaBpsValid a m = 1 ↔ 0 < m ∧ m ≤ 10000 ∧ m ≤ a ∧ a ≤ 10000))
}

end Spec
end
