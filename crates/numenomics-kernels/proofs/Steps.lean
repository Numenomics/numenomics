module
prelude
public import Anneal.MirWp.V2StepShield

namespace Steps
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

public theorem write {ls ls' : List LocalSlot} {m : MemoryState} {i : Nat}
    {ty : MirTy} {v : Val} {prev : Option Val}
    (hv : checkValV2 v ty = true)
    (hslot : Trusted.MirSemantics.getElem? ls i = some (.immediate prev))
    (hset : Trusted.MirSemantics.setElem? ls i (.immediate (some v)) = some ls') :
    writePlaceDestV2 ls m (.local i) ty v = .ok (ls', m) := by
  unfold writePlaceDestV2
  rw [hv]
  dsimp only
  rw [hslot]
  dsimp only
  rw [hset]
  rfl

public theorem writeCall {tys : List MirTy} {ls ls' : List LocalSlot}
    {m : MemoryState} {i : Nat} {ty : MirTy} {v : Val}
    (h : writePlaceDestV2 ls m (.local i) ty v = .ok (ls', m))
    (hr : resolvePlaceDestV2 tys ls m ⟨i, []⟩ ty = .ok (.local i) := by rfl) :
    writePlaceV2 tys ls m ⟨i, []⟩ ty v = .ok (ls', m) := by
  unfold writePlaceV2
  rw [hr]
  exact h

public theorem bin {tys : List MirTy} {ls ls' ls'' : List LocalSlot}
    {m : MemoryState} {ty : MirTy} {op : BinOp} {a b : Operand} {x y z : Val}
    {vt : List VTableDesc}
    (hx : evalPrimitiveOperandV2 tys ls m a = .ok (x, ls', m))
    (hy : evalPrimitiveOperandV2 tys ls' m b = .ok (y, ls'', m))
    (hop : evalBinOp op x y = .ok z)
    (hn : (match op with | .offset => false | _ => true) = true := by rfl) :
    evalRvalueV2 tys ls m ty (.binaryOp op a b) vt = .ok (z, ls'', m) := by
  have he : evalRvalueV2 tys ls m ty (.binaryOp op a b) vt =
      evalBinaryOpNonOffsetV2 tys ls m ty op a b := by
    cases op <;> first | rfl | cases hn
  rw [he]
  unfold evalBinaryOpNonOffsetV2
  rw [hx]
  dsimp only
  rw [hy]
  dsimp only
  rw [hop]

public theorem castWord {tys : List MirTy} {ls ls' : List LocalSlot}
    {m : MemoryState} {src dst : MirTy} {a : Operand} {x z : Val} {vt : List VTableDesc}
    (hx : evalOperandToSlotV2 tys ls m a = .ok (src, some x, ls', m))
    (hop : evalIntToIntCast x dst = .ok z)
    (hs : isIntLikeTy src = true := by rfl)
    (hd : MirTy.beq dst dst = true := by rfl) :
    evalRvalueV2 tys ls m dst (.cast .intToInt a dst) vt = .ok (z, ls', m) := by
  unfold evalRvalueV2
  dsimp only
  rw [hx]
  dsimp only
  rw [hs, hd, hop]
  rfl

end Steps
