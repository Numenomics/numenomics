module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def i64Mod : Nat := 2 ^ 64
def i64Sign : Nat := 2 ^ 63

def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩
def i64Word (n : Nat) : Val := .scalar ⟨.i64, true, BitVec.ofNat 128 n⟩

/-- Two's-complement interpretation of a 64-bit bit-pattern as an `Int`. -/
def toI64 (n : Nat) : Int :=
  if n < i64Sign then (n : Int) else (n : Int) - (i64Mod : Int)

def halvingCap (req late uneven : Nat) : Nat :=
  let ceiling := if late > 0 then 5 else if uneven != 0 then 4 else 3
  if req < ceiling then req else ceiling

def dplrRank (dim nSamples maxRank : Nat) : Nat :=
  if dim < 4 || nSamples < 32 || maxRank == 0 then 0
  else min maxRank (min (dim / 2) (nSamples / 8))

def warmupStageEnd (nWarmup stageIdx : Nat) : Nat :=
  if stageIdx == 0 then nWarmup / 8
  else if stageIdx == 1 then (nWarmup / 8) + (nWarmup / 8) + (nWarmup / 8)
  else if stageIdx == 2 then nWarmup - (nWarmup / 4)
  else nWarmup

def basinElboDominates (gapBits thrBits hasHealthy : Nat) : Nat :=
  let gap := toI64 gapBits
  let thr := toI64 thrBits
  if hasHealthy != 0 && decide (0 < thr) && decide (thr < gap) then 1 else 0

def divergencesEscalate (divergences transitions : Nat) : Nat :=
  if decide (3 ≤ divergences) ||
      (decide (0 < divergences) && decide (transitions ≤ divergences * 100)) then 1 else 0

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def halvingCapResult : List Val → Val
  | [.scalar req, .scalar late, .scalar uneven] =>
      u32Word (halvingCap req.bits.toNat late.bits.toNat uneven.bits.toNat)
  | _ => .unit

def dplrRankResult : List Val → Val
  | [.scalar dim, .scalar nSamples, .scalar maxRank] =>
      u32Word (dplrRank dim.bits.toNat nSamples.bits.toNat maxRank.bits.toNat)
  | _ => .unit

def warmupStageEndResult : List Val → Val
  | [.scalar nWarmup, .scalar stageIdx] =>
      u32Word (warmupStageEnd nWarmup.bits.toNat stageIdx.bits.toNat)
  | _ => .unit

def basinElboDominatesResult : List Val → Val
  | [.scalar gap, .scalar thr, .scalar hasHealthy] =>
      u32Word (basinElboDominates gap.bits.toNat thr.bits.toNat hasHealthy.bits.toNat)
  | _ => .unit

def divergencesEscalateResult : List Val → Val
  | [.scalar divergences, .scalar transitions] =>
      u32Word (divergencesEscalate divergences.bits.toNat transitions.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 halvingCapResult ∧
    returns p 1 dplrRankResult ∧
    returns p 2 warmupStageEndResult ∧
    returns p 3 basinElboDominatesResult ∧
    returns p 4 divergencesEscalateResult ∧
    -- Halving cap algebraic invariants
    (∀ req late uneven,
      halvingCap req late uneven ≤ 5 ∧
      halvingCap req late uneven ≤ req ∧
      (late = 0 → uneven = 0 → halvingCap req late uneven ≤ 3) ∧
      (late = 0 → halvingCap req late uneven ≤ 4)) ∧
    -- DPLR rank budget invariants
    (∀ dim nSamples maxRank,
      dplrRank dim nSamples maxRank ≤ maxRank ∧
      dplrRank dim nSamples maxRank ≤ dim / 2 ∧
      dplrRank dim nSamples maxRank ≤ nSamples / 8 ∧
      (dim < 4 ∨ nSamples < 32 ∨ maxRank = 0 → dplrRank dim nSamples maxRank = 0)) ∧
    -- Warmup stage boundary monotonicity and range (for all u32 values)
    (∀ n, n < u32Mod →
      warmupStageEnd n 0 ≤ warmupStageEnd n 1 ∧
      warmupStageEnd n 1 ≤ warmupStageEnd n 2 ∧
      warmupStageEnd n 2 ≤ warmupStageEnd n 3 ∧
      warmupStageEnd n 3 = n ∧
      (∀ s, 3 ≤ s → warmupStageEnd n s = n) ∧
      (∀ s, warmupStageEnd n s ≤ n)) ∧
    -- Dead-trap dominance predicate invariants
    (∀ gap thr h,
      (basinElboDominates gap thr h = 0 ∨ basinElboDominates gap thr h = 1) ∧
      (h = 0 → basinElboDominates gap thr h = 0) ∧
      (toI64 thr ≤ 0 → basinElboDominates gap thr h = 0) ∧
      (toI64 gap ≤ toI64 thr → basinElboDominates gap thr h = 0) ∧
      (h ≠ 0 → 0 < toI64 thr → toI64 thr < toI64 gap → basinElboDominates gap thr h = 1)) ∧
    -- Divergence escalation: complete characterization and monotonicity in the divergence count
    (∀ d t,
      (divergencesEscalate d t = 0 ∨ divergencesEscalate d t = 1) ∧
      (divergencesEscalate d t = 1 ↔ 3 ≤ d ∨ (0 < d ∧ t ≤ d * 100))) ∧
    (∀ d d' t, d ≤ d' → divergencesEscalate d t ≤ divergencesEscalate d' t)
}

end Spec
end
