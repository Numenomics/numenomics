module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32

def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def etreeParentAcyclic (col parent dim : Nat) : Nat :=
  if decide (col < dim) && decide (col < parent) && decide (parent ≤ dim) then 1 else 0

def cscColSpanValid (colStart colEnd nnz : Nat) : Nat :=
  if decide (colStart < colEnd) && decide (colEnd ≤ nnz) then 1 else 0

def arrowheadBlocksDisjoint (leafCount hubCount totalDim maxHub : Nat) : Nat :=
  if decide (0 < leafCount) && decide (0 < hubCount) && decide (hubCount ≤ maxHub) &&
      decide (leafCount ≤ totalDim) && (hubCount == totalDim - leafCount) then 1 else 0

def bandedLowerSlotValid (row col dim bandwidth : Nat) : Nat :=
  if decide (col < dim) && decide (row < dim) && decide (col ≤ row) &&
      decide (row - col ≤ bandwidth) then 1 else 0

def takahashiOffdiagValid (colJ rowK dim slot colEnd nnz : Nat) : Nat :=
  if decide (colJ < rowK) && decide (rowK < dim) && decide (slot < colEnd) &&
      decide (colEnd ≤ nnz) then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def etreeParentAcyclicResult : List Val → Val
  | [.scalar col, .scalar parent, .scalar dim] =>
      u32Word (etreeParentAcyclic col.bits.toNat parent.bits.toNat dim.bits.toNat)
  | _ => .unit

def cscColSpanValidResult : List Val → Val
  | [.scalar colStart, .scalar colEnd, .scalar nnz] =>
      u32Word (cscColSpanValid colStart.bits.toNat colEnd.bits.toNat nnz.bits.toNat)
  | _ => .unit

def arrowheadBlocksDisjointResult : List Val → Val
  | [.scalar leafCount, .scalar hubCount, .scalar totalDim, .scalar maxHub] =>
      u32Word (arrowheadBlocksDisjoint leafCount.bits.toNat hubCount.bits.toNat
        totalDim.bits.toNat maxHub.bits.toNat)
  | _ => .unit

def bandedLowerSlotValidResult : List Val → Val
  | [.scalar row, .scalar col, .scalar dim, .scalar bandwidth] =>
      u32Word (bandedLowerSlotValid row.bits.toNat col.bits.toNat
        dim.bits.toNat bandwidth.bits.toNat)
  | _ => .unit

def takahashiOffdiagValidResult : List Val → Val
  | [.scalar colJ, .scalar rowK, .scalar dim, .scalar slot, .scalar colEnd, .scalar nnz] =>
      u32Word (takahashiOffdiagValid colJ.bits.toNat rowK.bits.toNat dim.bits.toNat
        slot.bits.toNat colEnd.bits.toNat nnz.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 etreeParentAcyclicResult ∧
    returns p 1 cscColSpanValidResult ∧
    returns p 2 arrowheadBlocksDisjointResult ∧
    returns p 3 bandedLowerSlotValidResult ∧
    returns p 4 takahashiOffdiagValidResult ∧
    -- 1. Elimination tree acyclicity and depth-bound invariants
    (∀ col parent dim,
      (etreeParentAcyclic col parent dim = 0 ∨ etreeParentAcyclic col parent dim = 1) ∧
      (dim = 0 → etreeParentAcyclic col parent dim = 0) ∧
      (parent ≤ col → etreeParentAcyclic col parent dim = 0) ∧
      (dim < parent → etreeParentAcyclic col parent dim = 0) ∧
      (etreeParentAcyclic col parent dim = 1 ↔
        col < dim ∧ (parent = dim ∨ (col < parent ∧ parent < dim)))) ∧
    -- 2. CSC/CSR column-pointer monotonicity and non-empty diagonal-pivot invariants
    (∀ s e nnz,
      (cscColSpanValid s e nnz = 0 ∨ cscColSpanValid s e nnz = 1) ∧
      (nnz = 0 → cscColSpanValid s e nnz = 0) ∧
      (e ≤ s → cscColSpanValid s e nnz = 0) ∧
      (nnz < e → cscColSpanValid s e nnz = 0) ∧
      (cscColSpanValid s e nnz = 1 ↔ s < e ∧ e ≤ nnz) ∧
      (cscColSpanValid s e nnz = 1 → s < nnz ∧ 1 ≤ e - s)) ∧
    -- 3. Arrowhead leaf/hub partition and disjointness invariants
    (∀ l h t m,
      (arrowheadBlocksDisjoint l h t m = 0 ∨ arrowheadBlocksDisjoint l h t m = 1) ∧
      (l = 0 → arrowheadBlocksDisjoint l h t m = 0) ∧
      (h = 0 → arrowheadBlocksDisjoint l h t m = 0) ∧
      (m < h → arrowheadBlocksDisjoint l h t m = 0) ∧
      (arrowheadBlocksDisjoint l h t m = 1 ↔ 0 < l ∧ 0 < h ∧ h ≤ m ∧ l + h = t) ∧
      (arrowheadBlocksDisjoint l h t m = 1 →
        ∀ i j, i < l → j < h → i < l + j ∧ l + j < t)) ∧
    -- 4. Lower-triangular banded / tridiagonal slot invariants
    (∀ r c d bw,
      (bandedLowerSlotValid r c d bw = 0 ∨ bandedLowerSlotValid r c d bw = 1) ∧
      (r < c → bandedLowerSlotValid r c d bw = 0) ∧
      (d ≤ r → bandedLowerSlotValid r c d bw = 0) ∧
      (bandedLowerSlotValid r c d bw = 1 ↔ c < d ∧ r < d ∧ c ≤ r ∧ r ≤ c + bw) ∧
      (bw = 0 → (bandedLowerSlotValid r c d bw = 1 ↔ c < d ∧ r = c))) ∧
    -- 5. Takahashi reverse-order selected-inverse dependency and bounds invariants
    (∀ j k d s e nnz,
      (takahashiOffdiagValid j k d s e nnz = 0 ∨ takahashiOffdiagValid j k d s e nnz = 1) ∧
      (k ≤ j → takahashiOffdiagValid j k d s e nnz = 0) ∧
      (d ≤ k → takahashiOffdiagValid j k d s e nnz = 0) ∧
      (e ≤ s → takahashiOffdiagValid j k d s e nnz = 0) ∧
      (takahashiOffdiagValid j k d s e nnz = 1 ↔ j < k ∧ k < d ∧ s < e ∧ e ≤ nnz) ∧
      (takahashiOffdiagValid j k d s e nnz = 1 → j < d ∧ s < nnz))
}

end Spec
end
