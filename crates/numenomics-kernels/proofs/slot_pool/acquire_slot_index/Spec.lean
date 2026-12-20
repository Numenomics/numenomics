module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

/-- `usize::MAX + 1` (= `u64::MAX + 1`) on x86_64. -/
def usizeMod : Nat := 2 ^ 64

/-- `u64::MAX`, the all-ones 64-bit word. -/
def u64Max : Nat := 2 ^ 64 - 1

/-- A `usize` scalar value carrying `n`. -/
def usz (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

/-- Number of valid slots covered by bitmap word `wordIdx` in a pool of size `cap`. -/
def validBitsModel (cap wordIdx : Nat) : Nat := min (cap - wordIdx * 64) 64

/-- Bitmask of valid slots within word `wordIdx`. -/
def validMaskModel (cap wordIdx : Nat) : Nat := 2 ^ validBitsModel cap wordIdx - 1

/-- Mask of free valid slots within word `wordIdx` for loaded word `cur`. -/
def freeMaskModel (cap wordIdx cur : Nat) : Nat :=
  Nat.land (u64Max - cur) (validMaskModel cap wordIdx)

/-- Least-significant free bit index within word `wordIdx`. -/
noncomputable def acquiredBitModel (cap wordIdx cur : Nat) : Nat :=
  trailingZerosFrom (freeMaskModel cap wordIdx cur) 64

/-- Exact mathematical model of `acquire_slot_index(capacity, word_idx, current)`. -/
noncomputable def acquireSlotModel (cap wordIdx cur : Nat) : Nat :=
  wordIdx * 64 + acquiredBitModel cap wordIdx cur

/-- Caller precondition matching `ScratchSlotPool::try_acquire`:
- `word_idx * 64 < capacity` (word is in range of the bitmap), and
- `free != 0` (there is at least one free valid slot in this word). -/
def validArgs : List Val → Prop
  | [.scalar cap, .scalar wordIdx, .scalar cur] =>
      wordIdx.bits.toNat * 64 < cap.bits.toNat ∧
      freeMaskModel cap.bits.toNat wordIdx.bits.toNat cur.bits.toNat ≠ 0
  | _ => False

noncomputable def expectedResult : List Val → Val
  | [.scalar cap, .scalar wordIdx, .scalar cur] =>
      usz (acquireSlotModel cap.bits.toNat wordIdx.bits.toNat cur.bits.toNat)
  | _ => .unit

/-- Exact return (with original caller memory) on every valid entry satisfying `validArgs`. -/
noncomputable def returns (p : Program) : Prop :=
  ∃ body, Trusted.MirSemantics.getElem? p.bodies 0 = some body ∧
    ∀ q, ValidEntryArgsV2 body q → validArgs q.args →
      BehaviorV2 (entryProgForBody p 0) q (.returned ⟨expectedResult q.args, q.callerMem⟩)

/-- Key safety & correctness invariants of `acquireSlotModel`:
1. `bit < validBits ≤ 64` (so `claim_mask(bit)` is in-domain).
2. `slot < cap` (in bounds of the slot pool).
3. `slot / 64 = wordIdx` and `slot % 64 = bit` (round-trips with `release_word`/`release_bit`).
4. `cur.testBit bit = false` (the returned slot is genuinely free).
5. `∀ j < bit, cur.testBit j = true` (returns the lowest free slot in the word). -/
def acquireLaws : Prop :=
  ∀ cap wordIdx cur : Nat,
    cap < usizeMod → wordIdx < usizeMod → cur < usizeMod →
    wordIdx * 64 < cap →
    freeMaskModel cap wordIdx cur ≠ 0 →
    let bit := acquiredBitModel cap wordIdx cur
    let slot := acquireSlotModel cap wordIdx cur
    bit < validBitsModel cap wordIdx ∧
    bit < 64 ∧
    slot < cap ∧
    slot / 64 = wordIdx ∧
    slot % 64 = bit ∧
    Nat.testBit cur bit = false ∧
    (∀ j, j < bit → Nat.testBit cur j = true)

noncomputable def specs : SpecsV2 := {
  property := fun p => returns p ∧ acquireLaws
}

end Spec
end
