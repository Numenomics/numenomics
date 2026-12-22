module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32Mod : Nat := 2 ^ 32
def u64Mod : Nat := 2 ^ 64

def u32Word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩
def u64Word (n : Nat) : Val := .scalar ⟨.i64, false, BitVec.ofNat 128 n⟩

def auditReleases (compared confirmed : Nat) : Nat :=
  if 0 < compared ∧ confirmed = compared then 1 else 0

/-- Position of audited draw `k`: strides of `len / audits` draws, of which the first
`len % audits` are longer by one. -/
def auditIndex (k audits len : Nat) : Nat :=
  if k < audits ∧ audits ≤ len then
    if k < len - len / audits * audits then k * (len / audits) + len / audits + k
    else k * (len / audits) + (len / audits - 1) + (len - len / audits * audits)
  else 0

def gateAffordable (cap reserve : Nat) : Nat :=
  if reserve ≤ cap / 10 then 1 else 0

def remainingEvals (cap spent : Nat) : Nat := cap - spent

/-- The audit as the caller runs it: count the verdicts, then decide. -/
def released (verdicts : List Bool) : Prop :=
  auditReleases verdicts.length (List.countP id verdicts) = 1

/-- Each return is exact on every valid entry in MIR Profile v1. -/
noncomputable def returns (p : Program) (i : Nat) (f : List Val → Val) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies i = some body ∧
    ∀ args, ValidEntryArgs body args →
      Behavior (entryProgForBody p i) { args := args } (.returned ⟨f args, ⟨[]⟩⟩)

def auditReleasesResult : List Val → Val
  | [.scalar compared, .scalar confirmed] =>
      u32Word (auditReleases compared.bits.toNat confirmed.bits.toNat)
  | _ => .unit

def auditIndexResult : List Val → Val
  | [.scalar k, .scalar audits, .scalar len] =>
      u64Word (auditIndex k.bits.toNat audits.bits.toNat len.bits.toNat)
  | _ => .unit

def gateAffordableResult : List Val → Val
  | [.scalar cap, .scalar reserve] =>
      u32Word (gateAffordable cap.bits.toNat reserve.bits.toNat)
  | _ => .unit

def remainingEvalsResult : List Val → Val
  | [.scalar cap, .scalar spent] =>
      u64Word (remainingEvals cap.bits.toNat spent.bits.toNat)
  | _ => .unit

noncomputable def specs : Specs := {
  safety := fun _ _ => True
  property := fun p =>
    returns p 0 auditReleasesResult ∧
    returns p 1 auditIndexResult ∧
    returns p 2 gateAffordableResult ∧
    returns p 3 remainingEvalsResult ∧
    -- Draws are released only if there are some, and every audited one is confirmed.
    (∀ verdicts, released verdicts ↔ 0 < verdicts.length ∧ verdicts.all id = true) ∧
    -- The audited draws are distinct draws of the chain, and the last one is among them.
    (∀ audits len, 0 < audits → audits ≤ len →
      (∀ k, k < audits → auditIndex k audits len < len) ∧
      (∀ j k, j < k → k < audits → auditIndex j audits len < auditIndex k audits len) ∧
      auditIndex (audits - 1) audits len = len - 1) ∧
    -- An affordable run keeps nine tenths of its budget for sampling.
    (∀ cap reserve, gateAffordable cap reserve = 1 →
      reserve ≤ cap ∧ 9 * cap ≤ 10 * remainingEvals cap reserve) ∧
    -- Checks within the reserve, a discarded run and its repetition together stay in budget.
    (∀ cap reserve checks sampled repeated, gateAffordable cap reserve = 1 →
      checks ≤ reserve → sampled ≤ remainingEvals cap reserve →
      repeated ≤ remainingEvals cap (sampled + checks) →
      checks + sampled + repeated ≤ cap)
}

end Spec
end
