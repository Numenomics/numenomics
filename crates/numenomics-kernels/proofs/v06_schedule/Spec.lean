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

def earlyWarmupExit
    (metricStable epsAligned noEnergySpikes noFunnelAccepted rhatClean lateDivs : Nat) : Nat :=
  if (metricStable == 1) && (epsAligned == 1) && (noEnergySpikes == 1) &&
      (noFunnelAccepted == 1) && (rhatClean == 1) && (lateDivs == 0) then 1 else 0

def walnutsSmoothDisable
    (stage2Rough stage3Rough lateDivs unevenDepth maxEnergyTailOk : Nat) : Nat :=
  if (stage2Rough == 0) && (stage3Rough == 0) && (lateDivs == 0) &&
      (unevenDepth == 0) && (maxEnergyTailOk == 1) then 1 else 0

def productionMaxTreeDepth
    (dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven : Nat) : Nat :=
  if decide (200 < dim) && (s2Sat == 1) && (s2Clean == 1) &&
      (s3Rhat == 1) && (s3Rough == 0) then
    if (s3Ess == 1) && (uneven == 0) then 7 else 8
  else 10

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

def earlyWarmupExitResult : List Val → Val
  | [.scalar ms, .scalar ea, .scalar nes, .scalar nfa, .scalar rc, .scalar ld] =>
      u32Word (earlyWarmupExit
        ms.bits.toNat ea.bits.toNat nes.bits.toNat
        nfa.bits.toNat rc.bits.toNat ld.bits.toNat)
  | _ => .unit

def walnutsSmoothDisableResult : List Val → Val
  | [.scalar s2, .scalar s3, .scalar ld, .scalar ud, .scalar tail] =>
      u32Word (walnutsSmoothDisable
        s2.bits.toNat s3.bits.toNat ld.bits.toNat ud.bits.toNat tail.bits.toNat)
  | _ => .unit

def productionMaxTreeDepthResult : List Val → Val
  | [.scalar dim, .scalar s2Sat, .scalar s2Clean, .scalar s3Rhat,
     .scalar s3Ess, .scalar s3Rough, .scalar uneven] =>
      u32Word (productionMaxTreeDepth
        dim.bits.toNat s2Sat.bits.toNat s2Clean.bits.toNat s3Rhat.bits.toNat
        s3Ess.bits.toNat s3Rough.bits.toNat uneven.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 halvingCapResult ∧
    returns p 1 dplrRankResult ∧
    returns p 2 warmupStageEndResult ∧
    returns p 3 basinElboDominatesResult ∧
    returns p 4 divergencesEscalateResult ∧
    returns p 5 earlyWarmupExitResult ∧
    returns p 6 walnutsSmoothDisableResult ∧
    returns p 7 productionMaxTreeDepthResult ∧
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
    (∀ d d' t, d ≤ d' → divergencesEscalate d t ≤ divergencesEscalate d' t) ∧
    -- Early warmup exit: strict conjunction of all 5 smoothness flags and zero late divergences
    (∀ ms ea nes nfa rc ld,
      (earlyWarmupExit ms ea nes nfa rc ld = 0 ∨ earlyWarmupExit ms ea nes nfa rc ld = 1) ∧
      (earlyWarmupExit ms ea nes nfa rc ld = 1 ↔
        ms = 1 ∧ ea = 1 ∧ nes = 1 ∧ nfa = 1 ∧ rc = 1 ∧ ld = 0)) ∧
    -- WALNUTS smooth disable: strict conjunction of 4 zero roughness flags and tail ok flag
    (∀ s2 s3 ld ud tail,
      (walnutsSmoothDisable s2 s3 ld ud tail = 0 ∨ walnutsSmoothDisable s2 s3 ld ud tail = 1) ∧
      (walnutsSmoothDisable s2 s3 ld ud tail = 1 ↔
        s2 = 0 ∧ s3 = 0 ∧ ld = 0 ∧ ud = 0 ∧ tail = 1)) ∧
    -- High-D adaptive production tree-depth cap: always in {7, 8, 10}, strictly 10 for dim <= 200
    -- or whenever Stage 2/3 mixing is unclean or rough, and 7 iff all strict gates pass.
    (∀ dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven,
      (productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 7 ∨
       productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 8 ∨
       productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 10) ∧
      (dim ≤ 200 → productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 10) ∧
      (s2Sat ≠ 1 ∨ s2Clean ≠ 1 ∨ s3Rhat ≠ 1 ∨ s3Rough ≠ 0 →
        productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 10) ∧
      (productionMaxTreeDepth dim s2Sat s2Clean s3Rhat s3Ess s3Rough uneven = 7 ↔
        200 < dim ∧ s2Sat = 1 ∧ s2Clean = 1 ∧ s3Rhat = 1 ∧
        s3Ess = 1 ∧ s3Rough = 0 ∧ uneven = 0))
}

end Spec
end
