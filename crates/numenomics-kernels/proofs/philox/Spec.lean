module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def u32 (x : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 x⟩

/-- One Philox4x32 round, expressed with mathematical products and 32-bit halves. -/
def round (a b c d k l : Nat) : Val :=
  let p := 0xD2511F53 * a
  let q := 0xCD9E8D57 * c
  .array [u32 ((q / 2^32) ^^^ b ^^^ k), u32 (q % 2^32),
          u32 ((p / 2^32) ^^^ d ^^^ l), u32 (p % 2^32)]

def result : List Val → Val
  | [.array [.scalar a, .scalar b, .scalar c, .scalar d], .array [.scalar k, .scalar l]] =>
    round a.bits.toNat b.bits.toNat c.bits.toNat d.bits.toNat k.bits.toNat l.bits.toNat
  | _ => .unit

noncomputable def specs : SpecsV2 := {
  property := fun p => ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ q, ValidEntryArgsV2 body q →
      BehaviorV2 (entryProgForBody p 0) q (.returned ⟨result q.args, q.callerMem⟩)
}

end Spec
end
