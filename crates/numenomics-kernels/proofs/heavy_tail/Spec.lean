module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def u32Max : Nat := u32Mod - 1
def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def radialDoublingIsTail (s1 s2 maxRatioMilli : Nat) : Nat :=
  if 0 < s1 ∧ s1 ≤ s2 ∧ s1 < u32Max ∧ s2 < u32Max ∧ 0 < maxRatioMilli ∧
      s2 * 1000 ≤ s1 * maxRatioMilli then 1 else 0

def heavyTailRoute (hits valid needed exhausted : Nat) : Nat :=
  if exhausted = 0 ∧ 0 < needed ∧ hits ≤ valid ∧ needed ≤ hits then 1 else 0

def tailGeometryIsLaplace (hasLaplace factorValid : Nat) : Nat :=
  if hasLaplace = 1 ∧ factorValid = 1 then 1 else 0

def imhAdmit (accepts trials minTrials thrMilli exhausted : Nat) : Nat :=
  if exhausted = 0 ∧ 0 < minTrials ∧ minTrials ≤ trials ∧ accepts ≤ trials ∧
      thrMilli ≤ 1000 ∧ trials * thrMilli ≤ accepts * 1000 then 1 else 0

def rescueDue (step period : Nat) : Nat :=
  if 0 < period ∧ step % period = 0 then 1 else 0

def frozenThin (remaining chains draws cost : Nat) : Nat :=
  if chains = 0 ∨ draws = 0 ∨ cost = 0 then 0 else remaining / (chains * draws * cost)

def annealStage (step tInt tMax : Nat) : Nat :=
  if tInt = 0 ∨ tMax = 0 then 0 else min (step / tInt) ((tMax / tInt) - 1)

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def radialDoublingResult : List Val → Val
  | [.scalar s1, .scalar s2, .scalar maxRatioMilli] =>
      u32Word (radialDoublingIsTail s1.bits.toNat s2.bits.toNat maxRatioMilli.bits.toNat)
  | _ => .unit

def heavyTailRouteResult : List Val → Val
  | [.scalar hits, .scalar valid, .scalar needed, .scalar exhausted] =>
      u32Word (heavyTailRoute hits.bits.toNat valid.bits.toNat needed.bits.toNat exhausted.bits.toNat)
  | _ => .unit

def tailGeometryResult : List Val → Val
  | [.scalar hasLaplace, .scalar factorValid] =>
      u32Word (tailGeometryIsLaplace hasLaplace.bits.toNat factorValid.bits.toNat)
  | _ => .unit

def imhAdmitResult : List Val → Val
  | [.scalar accepts, .scalar trials, .scalar minTrials, .scalar thrMilli, .scalar exhausted] =>
      u32Word (imhAdmit accepts.bits.toNat trials.bits.toNat minTrials.bits.toNat
        thrMilli.bits.toNat exhausted.bits.toNat)
  | _ => .unit

def rescueDueResult : List Val → Val
  | [.scalar step, .scalar period] =>
      u32Word (rescueDue step.bits.toNat period.bits.toNat)
  | _ => .unit

def frozenThinResult : List Val → Val
  | [.scalar remaining, .scalar chains, .scalar draws, .scalar cost] =>
      u32Word (frozenThin remaining.bits.toNat chains.bits.toNat draws.bits.toNat cost.bits.toNat)
  | _ => .unit

def annealStageResult : List Val → Val
  | [.scalar step, .scalar tInt, .scalar tMax] =>
      u32Word (annealStage step.bits.toNat tInt.bits.toNat tMax.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 radialDoublingResult ∧
    returns p 1 heavyTailRouteResult ∧
    returns p 2 tailGeometryResult ∧
    returns p 3 imhAdmitResult ∧
    returns p 4 rescueDueResult ∧
    returns p 5 frozenThinResult ∧
    returns p 6 annealStageResult ∧
    -- 1. radial_doubling_is_tail invariants
    (∀ s1 s2 r,
      (radialDoublingIsTail s1 s2 r = 0 ∨ radialDoublingIsTail s1 s2 r = 1) ∧
      (s1 = 0 ∨ s2 = 0 ∨ s2 < s1 ∨ s1 = u32Max ∨ s2 = u32Max ∨ r = 0 →
        radialDoublingIsTail s1 s2 r = 0) ∧
      (radialDoublingIsTail s1 s2 r = 1 ↔
        0 < s1 ∧ s1 ≤ s2 ∧ s1 < u32Max ∧ s2 < u32Max ∧ 0 < r ∧ s2 * 1000 ≤ s1 * r)) ∧
    (∀ s1 s2 s2' r, s1 ≤ s2 → s2 ≤ s2' → s2' < u32Max →
      radialDoublingIsTail s1 s2' r ≤ radialDoublingIsTail s1 s2 r) ∧
    -- 2. heavy_tail_route invariants
    (∀ hits valid needed exhausted,
      (heavyTailRoute hits valid needed exhausted = 0 ∨ heavyTailRoute hits valid needed exhausted = 1) ∧
      (heavyTailRoute hits valid needed exhausted = 1 ↔
        exhausted = 0 ∧ 0 < needed ∧ hits ≤ valid ∧ needed ≤ hits)) ∧
    -- 3. tail_geometry_is_laplace strict binary provenance gate
    (∀ hasLaplace factorValid,
      (tailGeometryIsLaplace hasLaplace factorValid = 0 ∨ tailGeometryIsLaplace hasLaplace factorValid = 1) ∧
      (tailGeometryIsLaplace hasLaplace factorValid = 1 ↔ hasLaplace = 1 ∧ factorValid = 1)) ∧
    -- 4. imh_admit invariants
    (∀ accepts trials minTrials thrMilli exhausted,
      (imhAdmit accepts trials minTrials thrMilli exhausted = 0 ∨
        imhAdmit accepts trials minTrials thrMilli exhausted = 1) ∧
      (imhAdmit accepts trials minTrials thrMilli exhausted = 1 ↔
        exhausted = 0 ∧ 0 < minTrials ∧ minTrials ≤ trials ∧ accepts ≤ trials ∧
          thrMilli ≤ 1000 ∧ trials * thrMilli ≤ accepts * 1000)) ∧
    -- 5. rescue_due invariants
    (∀ step period,
      (rescueDue step period = 0 ∨ rescueDue step period = 1) ∧
      rescueDue step 0 = 0 ∧
      (rescueDue step period = 1 ↔ 0 < period ∧ step % period = 0)) ∧
    -- 6. frozen_thin affordability and maximality invariants
    (∀ remaining chains draws cost,
      (chains = 0 ∨ draws = 0 ∨ cost = 0 → frozenThin remaining chains draws cost = 0) ∧
      (0 < chains → 0 < draws → 0 < cost →
        frozenThin remaining chains draws cost * (chains * draws * cost) ≤ remaining ∧
        remaining < (frozenThin remaining chains draws cost + 1) * (chains * draws * cost))) ∧
    -- 7. anneal_stage boundedness, monotonicity, and final-interval reachability
    (∀ step tInt tMax,
      (tInt = 0 ∨ tMax = 0 → annealStage step tInt tMax = 0) ∧
      annealStage step tInt tMax ≤ (tMax / tInt) - 1) ∧
    (∀ s1 s2 tInt tMax, s1 ≤ s2 → annealStage s1 tInt tMax ≤ annealStage s2 tInt tMax) ∧
    (∀ tInt tMax, 0 < tInt → tInt ≤ tMax →
      annealStage (((tMax / tInt) - 1) * tInt) tInt tMax = (tMax / tInt) - 1)
}

end Spec
end
