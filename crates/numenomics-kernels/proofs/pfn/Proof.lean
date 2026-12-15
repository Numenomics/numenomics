module
prelude
public import Expected
import Init.Omega
import Init.Data.BitVec.Lemmas
import Init.Data.Nat.Lemmas
import Init.Data.Nat.Bitwise.Lemmas
import Anneal.MirWp
import Anneal.MirWp.Scalars
import Anneal.MirWp.Reflection
import Anneal.MirSymExec
import Anneal.InitLemmas

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirTotal Anneal.MirSymExec

/-! ### `BvLin`-free forced-state `SymTree` symbolic executor -/

private inductive SymTree where
  | ret (v : SymVal)
  | br (c : SymBool) (t f : SymTree)

private noncomputable def SymTree.eval (env : SymEnv) : SymTree → Val
  | .ret v => v.eval env
  | .br c t f => if c.eval env then t.eval env else f.eval env

private noncomputable def buildTree (body : Body) : Nat → SymState → Option SymTree :=
  @Nat.rec (fun _ => SymState → Option SymTree)
    (fun _ => none)
    (fun _ ih st =>
      match symStep body st with
      | .step st' =>
        match forceSymState st' some with
        | some st'' => ih st''
        | none => none
      | .ret v => some (.ret v)
      | .stuck =>
        match compGetElem? body.basicBlocks st.block with
        | none => none
        | some bb =>
          match compGetElem? bb.statements st.stmt with
          | some _ => none
          | none =>
            if Nat.beq st.stmt bb.statements.length then
              match bb.terminator with
              | .switchInt discr ⟨[(caseBits, fBlk)], tBlk⟩ =>
                match evalConstLitComp .bool (.scalar caseBits) with
                | .ok (.bool false) =>
                  match symPrim body.locals st.slots discr with
                  | some (.bool c, ls) =>
                    match forceSymState { block := tBlk, stmt := 0, slots := ls } some,
                          forceSymState { block := fBlk, stmt := 0, slots := ls } some with
                    | some stT, some stF =>
                      match ih stT, ih stF with
                      | some trT, some trF => some (.br c trT trF)
                      | _, _ => none
                    | _, _ => none
                  | _ => none
                | _ => none
              | _ => none
            else none)

private theorem buildTree_succ (body : Body) (fuel : Nat) (st : SymState) :
    buildTree body (fuel + 1) st =
      match symStep body st with
      | .step st' =>
        match forceSymState st' some with
        | some st'' => buildTree body fuel st''
        | none => none
      | .ret v => some (.ret v)
      | .stuck =>
        match compGetElem? body.basicBlocks st.block with
        | none => none
        | some bb =>
          match compGetElem? bb.statements st.stmt with
          | some _ => none
          | none =>
            if Nat.beq st.stmt bb.statements.length then
              match bb.terminator with
              | .switchInt discr ⟨[(caseBits, fBlk)], tBlk⟩ =>
                match evalConstLitComp .bool (.scalar caseBits) with
                | .ok (.bool false) =>
                  match symPrim body.locals st.slots discr with
                  | some (.bool c, ls) =>
                    match forceSymState { block := tBlk, stmt := 0, slots := ls } some,
                          forceSymState { block := fBlk, stmt := 0, slots := ls } some with
                    | some stT, some stF =>
                      match buildTree body fuel stT, buildTree body fuel stF with
                      | some trT, some trF => some (.br c trT trF)
                      | _, _ => none
                    | _, _ => none
                  | _ => none
                | _ => none
              | _ => none
            else none := rfl

private theorem buildTree_sound (body : Body) (env : SymEnv) :
    ∀ (fuel : Nat) (s : SymState) (tr : SymTree),
      buildTree body fuel s = some tr →
      Executes body (s.toState env) (tr.eval env)
  | 0, _, _, h => by cases h
  | fuel + 1, s, tr, h => by
    rw [buildTree_succ] at h
    cases hStep : symStep body s with
    | step st' =>
      rw [hStep] at h
      dsimp only at h
      rw [forceSymState_eq st' some] at h
      exact .next (symStep_step hStep env) (buildTree_sound body env fuel st' tr h)
    | ret v =>
      rw [hStep] at h
      cases h
      exact .ret (symStep_ret hStep env)
    | stuck =>
      rw [hStep] at h
      dsimp only at h
      cases hb : compGetElem? body.basicBlocks s.block with
      | none => rw [hb] at h; cases h
      | some bb =>
        rw [hb] at h; dsimp only at h
        cases hSt : compGetElem? bb.statements s.stmt with
        | some _ => rw [hSt] at h; cases h
        | none =>
          rw [hSt] at h; dsimp only at h
          cases hLen : Nat.beq s.stmt bb.statements.length with
          | false => rw [hLen] at h; cases h
          | true =>
            rw [hLen, ite_prop_true (rfl : true = true)] at h
            cases hT : bb.terminator with
            | goto _ | return_ | unreachable | unwindResume
            | assert _ _ _ _ _ | call _ _ _ _ _ | sysrootCall _ _ _ _ _
            | coreCall _ _ _ _ _ | callNe _ _ _ _ _ | callVia _ _ _ _ _ _
            | vtableCall _ _ _ _ _ _ | callIndirect _ _ _ _ _ | drop _ _ _
            | unsupported =>
              rw [hT] at h; cases h
            | switchInt discr targets =>
              rw [hT] at h
              cases targets with
              | mk branches tBlk =>
                cases branches with
                | nil => cases h
                | cons hd tl =>
                  cases tl with
                  | cons _ _ => cases h
                  | nil =>
                    cases hd with
                    | mk caseBits fBlk =>
                      dsimp only at h
                      cases hLit : evalConstLitComp .bool (.scalar caseBits) with
                      | error _ => rw [hLit] at h; cases h
                      | ok lv =>
                        cases lv with
                        | ptr _ | slicePtr _ _ | scalar _ | char _ | ordering _ | unit
                        | enumVal _ _ | tuple _ | array _ | bytes _ | rangeTo _
                        | rangeFrom _ | optionVal _ | range _ _ | boxPtr _ _
                        | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
                          rw [hLit] at h; cases h
                        | bool lb =>
                          cases lb with
                          | true => rw [hLit] at h; cases h
                          | false =>
                            rw [hLit] at h; dsimp only at h
                            cases hPr : symPrim body.locals s.slots discr with
                            | none => rw [hPr] at h; cases h
                            | some pr =>
                              cases pr with
                              | mk dv ls =>
                                cases dv with
                                | conc _ | scalar _ | pair _ _ => rw [hPr] at h; cases h
                                | bool c =>
                                  rw [hPr] at h; dsimp only at h
                                  rw [forceSymState_eq { block := tBlk, stmt := 0, slots := ls } some,
                                      forceSymState_eq { block := fBlk, stmt := 0, slots := ls } some] at h
                                  dsimp only at h
                                  cases hIT : buildTree body fuel { block := tBlk, stmt := 0, slots := ls } with
                                  | none => rw [hIT] at h; cases h
                                  | some trT =>
                                    rw [hIT] at h
                                    cases hIF : buildTree body fuel { block := fBlk, stmt := 0, slots := ls } with
                                    | none => rw [hIF] at h; cases h
                                    | some trF =>
                                      rw [hIF] at h; cases h
                                      rw [evalConstLitComp_eq] at hLit
                                      have hP := symPrim_sound hPr env
                                      dsimp only [SymTree.eval]
                                      cases hC : c.eval env with
                                      | true =>
                                        refine .next ?_ (buildTree_sound body env fuel _ trT hIT)
                                        dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
                                          Trusted.MirSemantics.getElem?]
                                        rw [← compGetElem?_eq, hb]; dsimp only
                                        rw [← compGetElem?_eq, hSt]; dsimp only
                                        rw [hLen, ite_prop_true (rfl : true = true), hT]
                                        dsimp only [evalTerminator, SymState.toFrame]
                                        rw [hT]; dsimp only
                                        rw [hP]; dsimp only [SymVal.eval]
                                        rw [hC]; dsimp only [evalBoolSwitchBranches]
                                        rw [hLit]; rfl
                                      | false =>
                                        refine .next ?_ (buildTree_sound body env fuel _ trF hIF)
                                        dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
                                          Trusted.MirSemantics.getElem?]
                                        rw [← compGetElem?_eq, hb]; dsimp only
                                        rw [← compGetElem?_eq, hSt]; dsimp only
                                        rw [hLen, ite_prop_true (rfl : true = true), hT]
                                        dsimp only [evalTerminator, SymState.toFrame]
                                        rw [hT]; dsimp only
                                        rw [hP]; dsimp only [SymVal.eval]
                                        rw [hC]; dsimp only [evalBoolSwitchBranches]
                                        rw [hLit]; rfl

/-! ### 64-bit unsigned scalar evaluation and entry argument lemmas -/

private def sc64 (n : Nat) : ScalarVal := ⟨.i64, false, BitVec.ofNat 128 n⟩
private def sc32s (n : Nat) : ScalarVal := ⟨.i32, true, BitVec.ofNat 128 n⟩

private theorem nmod {a b : Nat} (h : a < b) : Nat.mod a b = a := Nat.mod_eq_of_lt h
private theorem if_true {α : Type} {t e : α} : (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)
private theorem if_false {α : Type} {t e : α} : (if false = true then t else e) = e :=
  ite_prop_false (by decide)
private theorem dec_true {P : Prop} {inst : Decidable P} (h : P) : @decide P inst = true := by
  cases inst with | isTrue _ => rfl | isFalse hn => exact False.elim (hn h)
private theorem dec_false {P : Prop} {inst : Decidable P} (h : ¬ P) : @decide P inst = false := by
  cases inst with | isTrue hp => exact False.elim (h hp) | isFalse _ => rfl

private theorem toNat64 {n : Nat} (h : n < Spec.modulus) :
    (BitVec.ofNat 128 n).toNat = n :=
  Anneal.InitLemmas.bv_toNat_ofNat_of_lt (Nat.lt_trans h (by decide))

private theorem ltMod64 {n : Nat} (h : n < Spec.modulus) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i64 := by
  rw [toNat64 h]; exact h

private theorem tb64 {n : Nat} (h : n < Spec.modulus) :
    truncateBitsComp .i64 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  rw [truncateBitsComp_eq]
  exact truncateBits_of_toNat_lt (ltMod64 h)

private theorem decode64 {n : Nat} (h : n < Spec.modulus) :
    decodeScalar (sc64 n) = Int.ofNat n := by
  unfold sc64
  rw [decodeScalar_unsigned_of_lt (ltMod64 h), toNat64 h]

private theorem lit64_eval {env : SymEnv} {n : Nat} (hn : n < Spec.modulus) :
    (SymScalar.lit (sc64 n)).eval env = sc64 n := by
  dsimp only [SymScalar.eval, sc64]
  rw [tb64 hn]

private theorem var64_eval {env : SymEnv} {i n : Nat} (he : env i = Spec.w64 n)
    (hn : n < Spec.modulus) :
    (SymScalar.var i .i64 false).eval env = sc64 n := by
  dsimp only [SymScalar.eval]
  rw [he]
  dsimp only [Spec.w64, Spec.word, sc64]
  rw [tb64 hn]

private theorem add64_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) (hfit : a + b < Spec.modulus) :
    (SymScalar.binOp .add x y).eval env = sc64 (a + b) := by
  dsimp only [SymScalar.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [evalBinOp_add_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  dsimp only
  rw [toNat64 ha, toNat64 hb, nmod (show a + b < intWidthModulus .i64 from hfit)]

private theorem mul64_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) (hfit : a * b < Spec.modulus) :
    (SymScalar.binOp .mul x y).eval env = sc64 (a * b) := by
  dsimp only [SymScalar.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [evalBinOp_mul_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  dsimp only
  rw [toNat64 ha, toNat64 hb, nmod (show a * b < intWidthModulus .i64 from hfit)]

private theorem sub64_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) (hle : b ≤ a) :
    (SymScalar.binOp .sub x y).eval env = sc64 (a - b) := by
  dsimp only [SymScalar.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [evalBinOp_sub_unsigned_eq .i64 (ltMod64 ha) (ltMod64 hb)]
  dsimp only
  rw [toNat64 ha, toNat64 hb]
  have hModEq : intWidthModulus .i64 = Spec.modulus := rfl
  rw [hModEq]
  have hSum : a + (Spec.modulus - b) = (a - b) + Spec.modulus := by omega
  have hSubLt : a - b < Spec.modulus := by omega
  have hMod : Nat.mod ((a - b) + Spec.modulus) Spec.modulus = a - b := by
    change ((a - b) + Spec.modulus) % Spec.modulus = a - b
    rw [Nat.add_mod_right, Nat.mod_eq_of_lt hSubLt]
  rw [hSum, hMod]

private theorem shr24_eval {env : SymEnv} {x : SymScalar} {a : Nat}
    (hx : x.eval env = sc64 a) (ha : a < Spec.modulus) :
    (SymScalar.shift .shr x (.lit (sc32s 24))).eval env = sc64 (a / Spec.m) := by
  have h24 : (SymScalar.lit (sc32s 24)).eval env = sc32s 24 := by
    dsimp only [SymScalar.eval, sc32s]
    rw [truncateBitsComp_eq]
    exact congrArg (ScalarVal.mk .i32 true) (truncateBits_of_toNat_lt (by decide))
  change (match evalBinOpComp .shr (.scalar (x.eval env))
      (.scalar ((SymScalar.lit (sc32s 24)).eval env)) with
    | .ok (.scalar sv) => sv
    | _ => ⟨x.width, x.signed, BitVec.ofNat 128 0⟩) = sc64 (a / Spec.m)
  rw [hx, h24, evalBinOpComp_eq]
  unfold sc64 sc32s
  rw [evalBinOp_shr_unsigned_signed_rhs_eq .i64 .i32 (ltMod64 ha) (by decide)]
  dsimp only
  rw [toNat64 ha]
  have hAmt : Nat.mod (BitVec.ofNat 128 24).toNat (IntWidth.bitWidth .i64) = 24 := rfl
  rw [hAmt]
  change sc64 (a >>> 24) = sc64 (a / Spec.m)
  rw [Nat.shiftRight_eq_div_pow]
  rfl

private theorem cmp_eq_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) :
    (SymBool.cmp .eq x y).eval env = decide (a = b) := by
  dsimp only [SymBool.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [(evalBinOp_cmp_eq .i64 false _ _).1]
  dsimp only
  change (decodeScalar (sc64 a) == decodeScalar (sc64 b)) = decide (a = b)
  rw [decode64 ha, decode64 hb]
  cases Decidable.em (a = b) with
  | inl h =>
    subst h; rw [int_beq_self_eq_true, decide_eq_true rfl]
  | inr h =>
    rw [decide_eq_false h]
    cases hEq : (Int.ofNat a == Int.ofNat b) with
    | false => rfl
    | true => exact False.elim (h (Int.ofNat.inj (int_beq_iff_eq.mp hEq)))

private theorem cmp_ne_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) :
    (SymBool.cmp .ne x y).eval env = decide (a ≠ b) := by
  dsimp only [SymBool.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.1]
  dsimp only
  change (!(decodeScalar (sc64 a) == decodeScalar (sc64 b))) = decide (a ≠ b)
  rw [decode64 ha, decode64 hb]
  cases Decidable.em (a = b) with
  | inl h =>
    subst h; rw [int_beq_self_eq_true, decide_eq_false (by intro hn; exact hn rfl)]; rfl
  | inr h =>
    rw [decide_eq_true h]
    cases hEq : (Int.ofNat a == Int.ofNat b) with
    | false => rfl
    | true => exact False.elim (h (Int.ofNat.inj (int_beq_iff_eq.mp hEq)))

private theorem int_subNatNat_of_le (N k : Nat) (h : k ≤ N) :
    Int.subNatNat N k = Int.ofNat (N - k) := by
  unfold Int.subNatNat
  rw [Nat.sub_eq_zero_of_le h]

private theorem int_subNatNat_of_lt (a N : Nat) (h : a < N) :
    Int.subNatNat a N = Int.negSucc (N - a - 1) := by
  unfold Int.subNatNat
  have hPos : 0 < N - a := Nat.sub_pos_of_lt h
  cases hSub : N - a with
  | zero => rw [hSub] at hPos; nomatch hPos
  | succ _ => rfl

private theorem int_ofNat_sub_eq_subNatNat (a b : Nat) :
    Int.ofNat a - Int.ofNat b = Int.subNatNat a b := by
  cases b with
  | zero =>
    unfold Int.subNatNat
    rw [Nat.zero_sub a, Nat.sub_zero]
    change Int.ofNat (a + 0) = Int.ofNat a
    rw [Nat.add_zero]
  | succ _ => rfl

private theorem int_ofNat_le_iff (a b : Nat) : (Int.ofNat a ≤ Int.ofNat b) ↔ a ≤ b := by
  refine ⟨fun hLe => ?_, fun hLe => by
    change Int.NonNeg _
    rw [int_ofNat_sub_eq_subNatNat, int_subNatNat_of_le b a hLe]
    exact Int.NonNeg.mk _⟩
  have hN : Int.NonNeg (Int.ofNat b - Int.ofNat a) := hLe
  cases Nat.lt_or_ge b a with
  | inr hGe => exact hGe
  | inl hLt =>
    rw [int_ofNat_sub_eq_subNatNat, int_subNatNat_of_lt b a hLt] at hN
    nomatch hN

private theorem int_ofNat_lt_iff (a b : Nat) : (Int.ofNat a < Int.ofNat b) ↔ a < b :=
  int_ofNat_le_iff (Nat.succ a) b

private theorem cmp_lt_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) :
    (SymBool.cmp .lt x y).eval env = decide (a < b) := by
  dsimp only [SymBool.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.1]
  dsimp only
  change decide (decodeScalar (sc64 a) < decodeScalar (sc64 b)) = decide (a < b)
  rw [decode64 ha, decode64 hb]
  cases Decidable.em (a < b) with
  | inl h =>
    rw [decide_eq_true ((int_ofNat_lt_iff a b).2 h), decide_eq_true h]
  | inr h =>
    rw [decide_eq_false (fun h' => h ((int_ofNat_lt_iff a b).1 h')), decide_eq_false h]

private theorem cmp_le_eval {env : SymEnv} {x y : SymScalar} {a b : Nat}
    (hx : x.eval env = sc64 a) (hy : y.eval env = sc64 b)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) :
    (SymBool.cmp .le x y).eval env = decide (a ≤ b) := by
  dsimp only [SymBool.eval]
  rw [hx, hy, evalBinOpComp_eq]
  unfold sc64
  rw [(evalBinOp_cmp_eq .i64 false _ _).2.2.2.1]
  dsimp only
  change decide (decodeScalar (sc64 a) ≤ decodeScalar (sc64 b)) = decide (a ≤ b)
  rw [decode64 ha, decode64 hb]
  cases Decidable.em (a ≤ b) with
  | inl h =>
    rw [decide_eq_true ((int_ofNat_le_iff a b).2 h), decide_eq_true h]
  | inr h =>
    rw [decide_eq_false (fun h' => h ((int_ofNat_le_iff a b).1 h')), decide_eq_false h]

private theorem checkVal_u64 {v : Val} (h : checkVal v (.int .i64 false) = true) :
    ∃ n : Nat, n < Spec.modulus ∧ v = Spec.w64 n := by
  obtain ⟨b, rfl, hTr⟩ := checkVal_int_iff.mp h
  have hLt : b.toNat < Spec.modulus := by
    have h1 := congrArg BitVec.toNat hTr
    rw [toNat_truncateBits] at h1
    have hm : intWidthModulus .i64 = Spec.modulus := rfl
    rw [hm] at h1
    rw [← h1]
    exact Nat.mod_lt _ (by decide)
  refine ⟨b.toNat, hLt, ?_⟩
  unfold Spec.w64 Spec.word
  apply congrArg (fun x => Val.scalar ⟨.i64, false, x⟩)
  apply bitVec_eq_of_toNat_eq
  rw [toNat64 hLt]

private theorem args2_cases {body : Body}
    (hTys : (body.locals.drop 1).take body.argumentCount =
      [.int .i64 false, .int .i64 false])
    {args : List Val} (h : ValidEntryArgs body args) :
    ∃ x0 x1, x0 < Spec.modulus ∧ x1 < Spec.modulus ∧ args = [Spec.w64 x0, Spec.w64 x1] := by
  unfold ValidEntryArgs at h
  rw [hTys] at h
  match args, h with
  | [v0, v1], h =>
    have h' : (checkVal v0 (.int .i64 false) && (checkVal v1 (.int .i64 false) && true)) = true := h
    simp only [Bool.and_true, Bool.and_eq_true] at h'
    obtain ⟨x0, hx0, rfl⟩ := checkVal_u64 h'.1
    obtain ⟨x1, hx1, rfl⟩ := checkVal_u64 h'.2
    exact ⟨x0, x1, hx0, hx1, rfl⟩
  | [], h => simp [checkArgsMatch] at h
  | [_], h => simp [checkArgsMatch] at h
  | _ :: _ :: _ :: _, h => simp [checkArgsMatch] at h

private theorem args3_cases {body : Body}
    (hTys : (body.locals.drop 1).take body.argumentCount =
      [.int .i64 false, .int .i64 false, .int .i64 false])
    {args : List Val} (h : ValidEntryArgs body args) :
    ∃ x0 x1 x2, x0 < Spec.modulus ∧ x1 < Spec.modulus ∧ x2 < Spec.modulus ∧
      args = [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2] := by
  unfold ValidEntryArgs at h
  rw [hTys] at h
  match args, h with
  | [v0, v1, v2], h =>
    have h' : (checkVal v0 (.int .i64 false) &&
      (checkVal v1 (.int .i64 false) && (checkVal v2 (.int .i64 false) && true))) = true := h
    simp only [Bool.and_true, Bool.and_eq_true] at h'
    obtain ⟨x0, hx0, rfl⟩ := checkVal_u64 h'.1
    obtain ⟨x1, hx1, rfl⟩ := checkVal_u64 h'.2.1
    obtain ⟨x2, hx2, rfl⟩ := checkVal_u64 h'.2.2
    exact ⟨x0, x1, x2, hx0, hx1, hx2, rfl⟩
  | [], h => simp [checkArgsMatch] at h
  | [_], h => simp [checkArgsMatch] at h
  | [_, _], h => simp [checkArgsMatch] at h
  | _ :: _ :: _ :: _ :: _, h => simp [checkArgsMatch] at h

private theorem args4_cases {body : Body}
    (hTys : (body.locals.drop 1).take body.argumentCount =
      [.int .i64 false, .int .i64 false, .int .i64 false, .int .i64 false])
    {args : List Val} (h : ValidEntryArgs body args) :
    ∃ x0 x1 x2 x3, x0 < Spec.modulus ∧ x1 < Spec.modulus ∧ x2 < Spec.modulus ∧
      x3 < Spec.modulus ∧ args = [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3] := by
  unfold ValidEntryArgs at h
  rw [hTys] at h
  match args, h with
  | [v0, v1, v2, v3], h =>
    have h' : (checkVal v0 (.int .i64 false) &&
      (checkVal v1 (.int .i64 false) &&
      (checkVal v2 (.int .i64 false) && (checkVal v3 (.int .i64 false) && true)))) = true := h
    simp only [Bool.and_true, Bool.and_eq_true] at h'
    obtain ⟨x0, hx0, rfl⟩ := checkVal_u64 h'.1
    obtain ⟨x1, hx1, rfl⟩ := checkVal_u64 h'.2.1
    obtain ⟨x2, hx2, rfl⟩ := checkVal_u64 h'.2.2.1
    obtain ⟨x3, hx3, rfl⟩ := checkVal_u64 h'.2.2.2
    exact ⟨x0, x1, x2, x3, hx0, hx1, hx2, hx3, rfl⟩
  | [], h => simp [checkArgsMatch] at h
  | [_], h => simp [checkArgsMatch] at h
  | [_, _], h => simp [checkArgsMatch] at h
  | [_, _, _], h => simp [checkArgsMatch] at h
  | _ :: _ :: _ :: _ :: _ :: _, h => simp [checkArgsMatch] at h

private theorem args5_cases {body : Body}
    (hTys : (body.locals.drop 1).take body.argumentCount =
      [.int .i64 false, .int .i64 false, .int .i64 false, .int .i64 false, .int .i64 false])
    {args : List Val} (h : ValidEntryArgs body args) :
    ∃ x0 x1 x2 x3 x4, x0 < Spec.modulus ∧ x1 < Spec.modulus ∧ x2 < Spec.modulus ∧
      x3 < Spec.modulus ∧ x4 < Spec.modulus ∧
      args = [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3, Spec.w64 x4] := by
  unfold ValidEntryArgs at h
  rw [hTys] at h
  match args, h with
  | [v0, v1, v2, v3, v4], h =>
    have h' : (checkVal v0 (.int .i64 false) &&
      (checkVal v1 (.int .i64 false) &&
      (checkVal v2 (.int .i64 false) &&
      (checkVal v3 (.int .i64 false) && (checkVal v4 (.int .i64 false) && true))))) = true := h
    simp only [Bool.and_true, Bool.and_eq_true] at h'
    obtain ⟨x0, hx0, rfl⟩ := checkVal_u64 h'.1
    obtain ⟨x1, hx1, rfl⟩ := checkVal_u64 h'.2.1
    obtain ⟨x2, hx2, rfl⟩ := checkVal_u64 h'.2.2.1
    obtain ⟨x3, hx3, rfl⟩ := checkVal_u64 h'.2.2.2.1
    obtain ⟨x4, hx4, rfl⟩ := checkVal_u64 h'.2.2.2.2
    exact ⟨x0, x1, x2, x3, x4, hx0, hx1, hx2, hx3, hx4, rfl⟩
  | [], h => simp [checkArgsMatch] at h
  | [_], h => simp [checkArgsMatch] at h
  | [_, _], h => simp [checkArgsMatch] at h
  | [_, _, _], h => simp [checkArgsMatch] at h
  | [_, _, _, _], h => simp [checkArgsMatch] at h
  | _ :: _ :: _ :: _ :: _ :: _ :: _, h => simp [checkArgsMatch] at h

private theorem d2_w64 (f : Nat → Nat → Val) {x0 x1 : Nat}
    (h0 : x0 < Spec.modulus) (h1 : x1 < Spec.modulus) :
    Spec.d2 f [Spec.w64 x0, Spec.w64 x1] = f x0 x1 := by
  dsimp only [Spec.d2, Spec.w64, Spec.word]
  rw [toNat64 h0, toNat64 h1]

private theorem d3_w64 (f : Nat → Nat → Nat → Val) {x0 x1 x2 : Nat}
    (h0 : x0 < Spec.modulus) (h1 : x1 < Spec.modulus) (h2 : x2 < Spec.modulus) :
    Spec.d3 f [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2] = f x0 x1 x2 := by
  dsimp only [Spec.d3, Spec.w64, Spec.word]
  rw [toNat64 h0, toNat64 h1, toNat64 h2]

private theorem d4_w64 (f : Nat → Nat → Nat → Nat → Val) {x0 x1 x2 x3 : Nat}
    (h0 : x0 < Spec.modulus) (h1 : x1 < Spec.modulus)
    (h2 : x2 < Spec.modulus) (h3 : x3 < Spec.modulus) :
    Spec.d4 f [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3] = f x0 x1 x2 x3 := by
  dsimp only [Spec.d4, Spec.w64, Spec.word]
  rw [toNat64 h0, toNat64 h1, toNat64 h2, toNat64 h3]

private theorem d5_w64 (f : Nat → Nat → Nat → Nat → Nat → Val) {x0 x1 x2 x3 x4 : Nat}
    (h0 : x0 < Spec.modulus) (h1 : x1 < Spec.modulus) (h2 : x2 < Spec.modulus)
    (h3 : x3 < Spec.modulus) (h4 : x4 < Spec.modulus) :
    Spec.d5 f [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3, Spec.w64 x4] =
      f x0 x1 x2 x3 x4 := by
  dsimp only [Spec.d5, Spec.w64, Spec.word]
  rw [toNat64 h0, toNat64 h1, toNat64 h2, toNat64 h3, toNat64 h4]

private def env2 (x0 x1 : Nat) : SymEnv
  | 0 => Spec.w64 x0
  | _ => Spec.w64 x1

private def env3 (x0 x1 x2 : Nat) : SymEnv
  | 0 => Spec.w64 x0
  | 1 => Spec.w64 x1
  | _ => Spec.w64 x2

private def env4 (x0 x1 x2 x3 : Nat) : SymEnv
  | 0 => Spec.w64 x0
  | 1 => Spec.w64 x1
  | 2 => Spec.w64 x2
  | _ => Spec.w64 x3

private def env5 (x0 x1 x2 x3 x4 : Nat) : SymEnv
  | 0 => Spec.w64 x0
  | 1 => Spec.w64 x1
  | 2 => Spec.w64 x2
  | 3 => Spec.w64 x3
  | _ => Spec.w64 x4

private def tmpl2 : List SymVal :=
  [.scalar (.var 0 .i64 false), .scalar (.var 1 .i64 false)]
private def tmpl3 : List SymVal :=
  [.scalar (.var 0 .i64 false), .scalar (.var 1 .i64 false), .scalar (.var 2 .i64 false)]
private def tmpl4 : List SymVal :=
  [.scalar (.var 0 .i64 false), .scalar (.var 1 .i64 false),
   .scalar (.var 2 .i64 false), .scalar (.var 3 .i64 false)]
private def tmpl5 : List SymVal :=
  [.scalar (.var 0 .i64 false), .scalar (.var 1 .i64 false),
   .scalar (.var 2 .i64 false), .scalar (.var 3 .i64 false), .scalar (.var 4 .i64 false)]

private theorem map_env2 {x0 x1 : Nat} (h0 : x0 < Spec.modulus) (h1 : x1 < Spec.modulus) :
    tmpl2.map (SymVal.eval (env2 x0 x1)) = [Spec.w64 x0, Spec.w64 x1] := by
  simp only [tmpl2, List.map, SymVal.eval, SymScalar.eval, env2, Spec.w64, Spec.word]
  rw [tb64 h0, tb64 h1]

private theorem map_env3 {x0 x1 x2 : Nat} (h0 : x0 < Spec.modulus)
    (h1 : x1 < Spec.modulus) (h2 : x2 < Spec.modulus) :
    tmpl3.map (SymVal.eval (env3 x0 x1 x2)) = [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2] := by
  simp only [tmpl3, List.map, SymVal.eval, SymScalar.eval, env3, Spec.w64, Spec.word]
  rw [tb64 h0, tb64 h1, tb64 h2]

private theorem map_env4 {x0 x1 x2 x3 : Nat} (h0 : x0 < Spec.modulus)
    (h1 : x1 < Spec.modulus) (h2 : x2 < Spec.modulus) (h3 : x3 < Spec.modulus) :
    tmpl4.map (SymVal.eval (env4 x0 x1 x2 x3)) =
      [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3] := by
  simp only [tmpl4, List.map, SymVal.eval, SymScalar.eval, env4, Spec.w64, Spec.word]
  rw [tb64 h0, tb64 h1, tb64 h2, tb64 h3]

private theorem map_env5 {x0 x1 x2 x3 x4 : Nat} (h0 : x0 < Spec.modulus)
    (h1 : x1 < Spec.modulus) (h2 : x2 < Spec.modulus)
    (h3 : x3 < Spec.modulus) (h4 : x4 < Spec.modulus) :
    tmpl5.map (SymVal.eval (env5 x0 x1 x2 x3 x4)) =
      [Spec.w64 x0, Spec.w64 x1, Spec.w64 x2, Spec.w64 x3, Spec.w64 x4] := by
  simp only [tmpl5, List.map, SymVal.eval, SymScalar.eval, env5, Spec.w64, Spec.word]
  rw [tb64 h0, tb64 h1, tb64 h2, tb64 h3, tb64 h4]

private theorem returns_of_exec {defId : Nat} {body : Body} {f : List Val → Val}
    (hBody : Trusted.MirSemantics.getElem? Captured.program.bodies defId = some body)
    (hAdm : BodyStaticAdmitted Captured.program body = true)
    (hNoCall : bodyHasAnyCall body = false)
    (hRun : ∀ args, ValidEntryArgs body args →
      Executes body (mkState 0 0 (initLocalsLoop body args 0 body.locals)) (f args)) :
    Spec.returns Captured.program defId f := by
  refine ⟨body, hBody, fun args hValid => ?_⟩
  let ⟨fuel, hRuns⟩ := executes_iff_wpState.mp (hRun args hValid)
  have hExecProg :
      execProg (entryProgForBody Captured.program defId) fuel { args := args }
        (fun outcome => outcome = .returned ⟨f args, ⟨[]⟩⟩) := by
    unfold execProg
    rw [initState_entryProgForBody hBody hAdm hValid]
    exact execOutcomeState_entryProg_of_noFault hBody
      (isSingleFrame0_mkState 0 0 _) hRuns hNoCall
  exact (spec_and_behavior_of_wp_eq (wpProg_of_execProg hExecProg)).2.1

/-! ### Reflective `SymTree` extraction (`rfl`) for all 8 captured MIR bodies -/

private def tree0 : SymTree :=
  (.br (.cmp .ne (.var 2 .i64 false) (.lit (sc64 0)))
    (.br (.cmp .lt (.var 2 .i64 false) (.var 3 .i64 false))
      (.br (.cmp .lt (.var 0 .i64 false) (.var 3 .i64 false))
        (.ret (.bool (.cmp .lt (.var 1 .i64 false) (.var 2 .i64 false))))
        (.ret (.conc (.bool false))))
      (.ret (.conc (.bool false))))
    (.ret (.conc (.bool false))))

private def tree1 : SymTree :=
  (.br (.cmp .lt (.var 0 .i64 false) (.var 1 .i64 false))
    (.br (.cmp .le (.var 1 .i64 false) (.lit (sc64 16777216)))
      (.br (.cmp .le (.var 2 .i64 false) (.var 3 .i64 false))
        (.br (.cmp .le (.var 3 .i64 false) (.lit (sc64 16777216)))
          (.br (.cmp .ne (.var 0 .i64 false) (.lit (sc64 0)))
            (.br (.cmp .ne (.binOp .add (.var 0 .i64 false) (.lit (sc64 1))) (.var 1 .i64 false))
              (.ret (.conc (.bool true)))
              (.ret (.bool (.cmp .eq (.var 3 .i64 false) (.lit (sc64 16777216))))))
            (.br (.cmp .eq (.var 2 .i64 false) (.lit (sc64 0)))
              (.br (.cmp .ne (.binOp .add (.var 0 .i64 false) (.lit (sc64 1))) (.var 1 .i64 false))
                (.ret (.conc (.bool true)))
                (.ret (.bool (.cmp .eq (.var 3 .i64 false) (.lit (sc64 16777216))))))
              (.ret (.conc (.bool false)))))
          (.ret (.conc (.bool false))))
        (.ret (.conc (.bool false))))
      (.ret (.conc (.bool false))))
    (.ret (.conc (.bool false))))

private def tree2 : SymTree :=
  (.br (.cmp .ne (.var 1 .i64 false) (.lit (sc64 0)))
    (.br (.cmp .le (.var 1 .i64 false) (.lit (sc64 16777216)))
      (.br (.cmp .le (.var 0 .i64 false) (.var 1 .i64 false))
        (.br (.cmp .le (.var 2 .i64 false) (.lit (sc64 16777216)))
          (.ret (.scalar (.binOp .add (.var 0 .i64 false)
            (.shift .shr (.binOp .mul (.binOp .sub (.lit (sc64 16777216)) (.var 1 .i64 false))
              (.var 2 .i64 false)) (.lit (sc32s 24))))))
          (.ret (.conc (.scalar (sc64 16777217)))))
        (.ret (.conc (.scalar (sc64 16777217)))))
      (.ret (.conc (.scalar (sc64 16777217)))))
    (.ret (.conc (.scalar (sc64 16777217)))))

private def tree3 : SymTree :=
  (.br (.cmp .lt (.var 0 .i64 false) (.var 1 .i64 false))
    (.br (.cmp .le (.var 1 .i64 false) (.lit (sc64 16777216)))
      (.ret (.scalar (.binOp .sub (.var 1 .i64 false) (.var 0 .i64 false))))
      (.ret (.conc (.scalar (sc64 0)))))
    (.ret (.conc (.scalar (sc64 0)))))

private def tree4 : SymTree :=
  (.br (.cmp .le (.var 0 .i64 false) (.var 2 .i64 false))
    (.br (.cmp .lt (.var 2 .i64 false) (.var 1 .i64 false))
      (.ret (.bool (.cmp .le (.var 1 .i64 false) (.lit (sc64 16777216)))))
      (.ret (.conc (.bool false))))
    (.ret (.conc (.bool false))))

private def tree5 : SymTree :=
  (.br (.cmp .ne (.var 0 .i64 false) (.lit (sc64 0)))
    (.br (.cmp .lt (.var 0 .i64 false) (.lit (sc64 4294967296)))
      (.br (.cmp .ne (.var 1 .i64 false) (.lit (sc64 0)))
        (.br (.cmp .lt (.var 1 .i64 false) (.lit (sc64 16777216)))
          (.ret (.scalar (.binOp .sub (.binOp .add (.var 0 .i64 false) (.lit (sc64 1)))
            (.shift .shr (.binOp .mul (.binOp .add (.var 0 .i64 false) (.lit (sc64 1)))
              (.var 1 .i64 false)) (.lit (sc32s 24))))))
          (.ret (.conc (.scalar (sc64 0)))))
        (.ret (.conc (.scalar (sc64 0)))))
      (.ret (.conc (.scalar (sc64 0)))))
    (.ret (.conc (.scalar (sc64 0)))))

private def tree6 : SymTree :=
  (.br (.cmp .ne (.var 2 .i64 false) (.lit (sc64 0)))
    (.br (.cmp .le (.var 2 .i64 false) (.lit (sc64 16777216)))
      (.br (.cmp .ne (.var 3 .i64 false) (.lit (sc64 0)))
        (.br (.cmp .le (.var 3 .i64 false) (.lit (sc64 16777216)))
          (.br (.cmp .le (.var 0 .i64 false) (.var 2 .i64 false))
            (.br (.cmp .le (.var 1 .i64 false) (.var 3 .i64 false))
              (.br (.cmp .lt (.binOp .mul (.var 3 .i64 false) (.var 0 .i64 false))
                             (.binOp .mul (.var 1 .i64 false) (.var 2 .i64 false)))
                (.ret (.scalar (.binOp .sub (.binOp .mul (.var 1 .i64 false) (.var 2 .i64 false))
                                            (.binOp .mul (.var 3 .i64 false) (.var 0 .i64 false)))))
                (.ret (.scalar (.binOp .sub (.binOp .mul (.var 3 .i64 false) (.var 0 .i64 false))
                                            (.binOp .mul (.var 1 .i64 false) (.var 2 .i64 false))))))
              (.ret (.conc (.scalar (sc64 562949953421313)))))
            (.ret (.conc (.scalar (sc64 562949953421313)))))
          (.ret (.conc (.scalar (sc64 562949953421313)))))
        (.ret (.conc (.scalar (sc64 562949953421313)))))
      (.ret (.conc (.scalar (sc64 562949953421313)))))
    (.ret (.conc (.scalar (sc64 562949953421313)))))

private def tree7 : SymTree :=
  (.br (.cmp .ne (.var 1 .i64 false) (.lit (sc64 0)))
    (.br (.cmp .le (.var 1 .i64 false) (.lit (sc64 16777216)))
      (.br (.cmp .ne (.var 2 .i64 false) (.lit (sc64 0)))
        (.br (.cmp .le (.var 2 .i64 false) (.lit (sc64 16777216)))
          (.br (.cmp .ne (.var 4 .i64 false) (.lit (sc64 0)))
            (.br (.cmp .le (.var 4 .i64 false) (.lit (sc64 32767)))
              (.br (.cmp .le (.var 3 .i64 false) (.var 4 .i64 false))
                (.br (.cmp .le (.var 0 .i64 false) (.lit (sc64 562949953421312)))
                  (.ret (.bool (.cmp .le (.binOp .mul (.var 4 .i64 false) (.var 0 .i64 false))
                    (.binOp .mul (.binOp .mul (.binOp .mul (.lit (sc64 2)) (.var 3 .i64 false))
                      (.var 2 .i64 false)) (.var 1 .i64 false)))))
                  (.ret (.conc (.bool false))))
                (.ret (.conc (.bool false))))
              (.ret (.conc (.bool false))))
            (.ret (.conc (.bool false))))
          (.ret (.conc (.bool false))))
        (.ret (.conc (.bool false))))
      (.ret (.conc (.bool false))))
    (.ret (.conc (.bool false))))

private theorem hTree0 : buildTree Captured.body_0 100 (symEntry Captured.body_0 tmpl4) = some tree0 := rfl
private theorem hTree1 : buildTree Captured.body_1 100 (symEntry Captured.body_1 tmpl4) = some tree1 := rfl
private theorem hTree2 : buildTree Captured.body_2 100 (symEntry Captured.body_2 tmpl3) = some tree2 := rfl
private theorem hTree3 : buildTree Captured.body_3 100 (symEntry Captured.body_3 tmpl2) = some tree3 := rfl
private theorem hTree4 : buildTree Captured.body_4 100 (symEntry Captured.body_4 tmpl3) = some tree4 := rfl
private theorem hTree5 : buildTree Captured.body_5 100 (symEntry Captured.body_5 tmpl2) = some tree5 := rfl
private theorem hTree6 : buildTree Captured.body_6 100 (symEntry Captured.body_6 tmpl4) = some tree6 := rfl
private theorem hTree7 : buildTree Captured.body_7 100 (symEntry Captured.body_7 tmpl5) = some tree7 := rfl

/-! ### Functional evaluation of `tree0 .. tree7` against `Spec.*Model` -/

private theorem h0Lt : (0 : Nat) < Spec.modulus := by decide
private theorem h1Lt : (1 : Nat) < Spec.modulus := by decide
private theorem h2Lt : (2 : Nat) < Spec.modulus := by decide
private theorem h32767Lt : (32767 : Nat) < Spec.modulus := by decide
private theorem hmLt : (16777216 : Nat) < Spec.modulus := by decide
private theorem hu32Lt : (4294967296 : Nat) < Spec.modulus := by decide
private theorem hCapLt : (562949953421312 : Nat) < Spec.modulus := by decide

private theorem eval_tree0 {r j c n : Nat}
    (hr : r < Spec.modulus) (hj : j < Spec.modulus)
    (hc : c < Spec.modulus) (hn : n < Spec.modulus) :
    tree0.eval (env4 r j c n) = .bool (Spec.visibilityModel r j c n) := by
  let env := env4 r j c n
  have v0 := var64_eval (env := env) (i := 0) rfl hr
  have v1 := var64_eval (env := env) (i := 1) rfl hj
  have v2 := var64_eval (env := env) (i := 2) rfl hc
  have v3 := var64_eval (env := env) (i := 3) rfl hn
  dsimp only [tree0, SymTree.eval]
  rw [cmp_ne_eval v2 (lit64_eval h0Lt) hc h0Lt]
  cases Decidable.em (c ≠ 0) with
  | inl hc0 =>
    rw [decide_eq_true hc0, if_true, cmp_lt_eval v2 v3 hc hn]
    cases Decidable.em (c < n) with
    | inl hcn =>
      rw [decide_eq_true hcn, if_true, cmp_lt_eval v0 v3 hr hn]
      cases Decidable.em (r < n) with
      | inl hrn =>
        rw [decide_eq_true hrn, if_true]
        dsimp only [SymVal.eval]
        rw [cmp_lt_eval v1 v2 hj hc]
        unfold Spec.visibilityModel
        cases Decidable.em (j < c) with
        | inl hjc =>
          rw [decide_eq_true hjc, decide_eq_true ⟨by omega, hcn, hrn, hjc⟩]
        | inr hjc =>
          rw [decide_eq_false hjc, decide_eq_false (by omega)]
      | inr hrn =>
        rw [decide_eq_false hrn, if_false]; dsimp only [SymVal.eval]
        unfold Spec.visibilityModel; rw [decide_eq_false (by omega)]
    | inr hcn =>
      rw [decide_eq_false hcn, if_false]; dsimp only [SymVal.eval]
      unfold Spec.visibilityModel; rw [decide_eq_false (by omega)]
  | inr hc0 =>
    rw [decide_eq_false hc0, if_false]; dsimp only [SymVal.eval]
    unfold Spec.visibilityModel; rw [decide_eq_false (by omega)]

private theorem eval_tree1 {i k l h : Nat}
    (hi : i < Spec.modulus) (hk : k < Spec.modulus)
    (hl : l < Spec.modulus) (hh : h < Spec.modulus) :
    tree1.eval (env4 i k l h) = .bool (Spec.prefixModel i k l h) := by
  let env := env4 i k l h
  have v0 := var64_eval (env := env) (i := 0) rfl hi
  have v1 := var64_eval (env := env) (i := 1) rfl hk
  have v2 := var64_eval (env := env) (i := 2) rfl hl
  have v3 := var64_eval (env := env) (i := 3) rfl hh
  have hmEq : Spec.m = 16777216 := rfl
  dsimp only [tree1, SymTree.eval]
  rw [cmp_lt_eval v0 v1 hi hk]
  cases Decidable.em (i < k) with
  | inl hik =>
    rw [decide_eq_true hik, if_true, cmp_le_eval v1 (lit64_eval hmLt) hk hmLt]
    cases Decidable.em (k ≤ 16777216) with
    | inl hkm =>
      rw [decide_eq_true hkm, if_true, cmp_le_eval v2 v3 hl hh]
      cases Decidable.em (l ≤ h) with
      | inl hlh =>
        rw [decide_eq_true hlh, if_true, cmp_le_eval v3 (lit64_eval hmLt) hh hmLt]
        cases Decidable.em (h ≤ 16777216) with
        | inl hhm =>
          rw [decide_eq_true hhm, if_true, cmp_ne_eval v0 (lit64_eval h0Lt) hi h0Lt]
          have hi1Lt : i + 1 < Spec.modulus := by unfold Spec.modulus; omega
          have vAdd := add64_eval v0 (lit64_eval h1Lt) hi h1Lt hi1Lt
          cases Decidable.em (i ≠ 0) with
          | inl hi0 =>
            rw [decide_eq_true hi0, if_true, cmp_ne_eval vAdd v1 hi1Lt hk]
            cases Decidable.em (i + 1 ≠ k) with
            | inl hik1 =>
              rw [decide_eq_true hik1, if_true]; dsimp only [SymVal.eval]
              unfold Spec.prefixModel; rw [hmEq, dec_true ⟨hik, hkm, hlh, hhm, by omega, by omega⟩]
            | inr hik1 =>
              rw [decide_eq_false hik1, if_false]; dsimp only [SymVal.eval]
              rw [cmp_eq_eval v3 (lit64_eval hmLt) hh hmLt]
              unfold Spec.prefixModel; rw [hmEq]
              cases Decidable.em (h = 16777216) with
              | inl hhEq =>
                rw [decide_eq_true hhEq, dec_true ⟨hik, hkm, hlh, hhm, by omega, by omega⟩]
              | inr hhEq =>
                rw [decide_eq_false hhEq, dec_false (by omega)]
          | inr hi0 =>
            rw [decide_eq_false hi0, if_false, cmp_eq_eval v2 (lit64_eval h0Lt) hl h0Lt]
            cases Decidable.em (l = 0) with
            | inl hl0 =>
              rw [decide_eq_true hl0, if_true, cmp_ne_eval vAdd v1 hi1Lt hk]
              cases Decidable.em (i + 1 ≠ k) with
              | inl hik1 =>
                rw [decide_eq_true hik1, if_true]; dsimp only [SymVal.eval]
                unfold Spec.prefixModel; rw [hmEq, dec_true ⟨hik, hkm, hlh, hhm, by omega, by omega⟩]
              | inr hik1 =>
                rw [decide_eq_false hik1, if_false]; dsimp only [SymVal.eval]
                rw [cmp_eq_eval v3 (lit64_eval hmLt) hh hmLt]
                unfold Spec.prefixModel; rw [hmEq]
                cases Decidable.em (h = 16777216) with
                | inl hhEq =>
                  rw [decide_eq_true hhEq, dec_true ⟨hik, hkm, hlh, hhm, by omega, by omega⟩]
                | inr hhEq =>
                  rw [decide_eq_false hhEq, dec_false (by omega)]
            | inr hl0 =>
              rw [decide_eq_false hl0, if_false]; dsimp only [SymVal.eval]
              unfold Spec.prefixModel; rw [hmEq, dec_false (by omega)]
        | inr hhm =>
          rw [decide_eq_false hhm, if_false]; dsimp only [SymVal.eval]
          unfold Spec.prefixModel; rw [hmEq, dec_false (by omega)]
      | inr hlh =>
        rw [decide_eq_false hlh, if_false]; dsimp only [SymVal.eval]
        unfold Spec.prefixModel; rw [hmEq, dec_false (by omega)]
    | inr hkm =>
      rw [decide_eq_false hkm, if_false]; dsimp only [SymVal.eval]
      unfold Spec.prefixModel; rw [hmEq, dec_false (by omega)]
  | inr hik =>
    rw [decide_eq_false hik, if_false]; dsimp only [SymVal.eval]
    unfold Spec.prefixModel; rw [hmEq, dec_false (by omega)]

private theorem eval_tree2 {i k c : Nat}
    (hi : i < Spec.modulus) (hk : k < Spec.modulus) (hc : c < Spec.modulus) :
    tree2.eval (env3 i k c) = Spec.w64 (Spec.endpointModel i k c) := by
  let env := env3 i k c
  have v0 := var64_eval (env := env) (i := 0) rfl hi
  have v1 := var64_eval (env := env) (i := 1) rfl hk
  have v2 := var64_eval (env := env) (i := 2) rfl hc
  have hmEq : Spec.m = 16777216 := rfl
  dsimp only [tree2, SymTree.eval]
  rw [cmp_ne_eval v1 (lit64_eval h0Lt) hk h0Lt]
  cases Decidable.em (k ≠ 0) with
  | inl hk0 =>
    rw [decide_eq_true hk0, if_true, cmp_le_eval v1 (lit64_eval hmLt) hk hmLt]
    cases Decidable.em (k ≤ 16777216) with
    | inl hkm =>
      rw [decide_eq_true hkm, if_true, cmp_le_eval v0 v1 hi hk]
      cases Decidable.em (i ≤ k) with
      | inl hik =>
        rw [decide_eq_true hik, if_true, cmp_le_eval v2 (lit64_eval hmLt) hc hmLt]
        cases Decidable.em (c ≤ 16777216) with
        | inl hcm =>
          rw [decide_eq_true hcm, if_true]; dsimp only [SymVal.eval]
          have hSubLt : 16777216 - k < Spec.modulus := by unfold Spec.modulus; omega
          have hMulLt : (16777216 - k) * c < Spec.modulus := by
            have h1 : (16777216 - k) * c ≤ 16777216 * 16777216 := Nat.mul_le_mul (by omega) hcm
            unfold Spec.modulus; omega
          have hDivLe : ((16777216 - k) * c) / Spec.m ≤ 16777216 := by
            rw [hmEq]
            have h1 : (16777216 - k) * c ≤ 16777216 * 16777216 := Nat.mul_le_mul (by omega) hcm
            exact Nat.le_trans (Nat.div_le_div_right h1) (by decide)
          have hDivLt : ((16777216 - k) * c) / Spec.m < Spec.modulus := by unfold Spec.modulus; omega
          have hAddLt : i + ((16777216 - k) * c) / Spec.m < Spec.modulus := by unfold Spec.modulus; omega
          have vSub := sub64_eval (lit64_eval hmLt) v1 hmLt hk hkm
          have vMul := mul64_eval vSub v2 hSubLt hc hMulLt
          have vShr := shr24_eval vMul hMulLt
          have vAdd := add64_eval v0 vShr hi hDivLt hAddLt
          rw [vAdd]
          unfold Spec.endpointModel
          rw [hmEq, ite_prop_true ⟨by omega, hkm, hik, hcm⟩]
          rfl
        | inr hcm =>
          rw [decide_eq_false hcm, if_false]; dsimp only [SymVal.eval]
          unfold Spec.endpointModel; rw [hmEq, ite_prop_false (by omega)]; rfl
      | inr hik =>
        rw [decide_eq_false hik, if_false]; dsimp only [SymVal.eval]
        unfold Spec.endpointModel; rw [hmEq, ite_prop_false (by omega)]; rfl
    | inr hkm =>
      rw [decide_eq_false hkm, if_false]; dsimp only [SymVal.eval]
      unfold Spec.endpointModel; rw [hmEq, ite_prop_false (by omega)]; rfl
  | inr hk0 =>
    rw [decide_eq_false hk0, if_false]; dsimp only [SymVal.eval]
    unfold Spec.endpointModel; rw [hmEq, ite_prop_false (by omega)]; rfl

private theorem eval_tree3 {l h : Nat}
    (hl : l < Spec.modulus) (hh : h < Spec.modulus) :
    tree3.eval (env2 l h) = Spec.w64 (Spec.deltaModel l h) := by
  let env := env2 l h
  have v0 := var64_eval (env := env) (i := 0) rfl hl
  have v1 := var64_eval (env := env) (i := 1) rfl hh
  have hmEq : Spec.m = 16777216 := rfl
  dsimp only [tree3, SymTree.eval]
  rw [cmp_lt_eval v0 v1 hl hh]
  cases Decidable.em (l < h) with
  | inl hlh =>
    rw [decide_eq_true hlh, if_true, cmp_le_eval v1 (lit64_eval hmLt) hh hmLt]
    cases Decidable.em (h ≤ 16777216) with
    | inl hhm =>
      rw [decide_eq_true hhm, if_true]; dsimp only [SymVal.eval]
      rw [sub64_eval v1 v0 hh hl (Nat.le_of_lt hlh)]
      unfold Spec.deltaModel; rw [hmEq, ite_prop_true ⟨hlh, hhm⟩]; rfl
    | inr hhm =>
      rw [decide_eq_false hhm, if_false]; dsimp only [SymVal.eval]
      unfold Spec.deltaModel; rw [hmEq, ite_prop_false (by omega)]; rfl
  | inr hlh =>
    rw [decide_eq_false hlh, if_false]; dsimp only [SymVal.eval]
    unfold Spec.deltaModel; rw [hmEq, ite_prop_false (by omega)]; rfl

private theorem eval_tree4 {l h t : Nat}
    (hl : l < Spec.modulus) (hh : h < Spec.modulus) (ht : t < Spec.modulus) :
    tree4.eval (env3 l h t) = .bool (Spec.ownsModel l h t) := by
  let env := env3 l h t
  have v0 := var64_eval (env := env) (i := 0) rfl hl
  have v1 := var64_eval (env := env) (i := 1) rfl hh
  have v2 := var64_eval (env := env) (i := 2) rfl ht
  have hmEq : Spec.m = 16777216 := rfl
  dsimp only [tree4, SymTree.eval]
  rw [cmp_le_eval v0 v2 hl ht]
  cases Decidable.em (l ≤ t) with
  | inl hlt =>
    rw [decide_eq_true hlt, if_true, cmp_lt_eval v2 v1 ht hh]
    cases Decidable.em (t < h) with
    | inl hth =>
      rw [decide_eq_true hth, if_true]; dsimp only [SymVal.eval]
      rw [cmp_le_eval v1 (lit64_eval hmLt) hh hmLt]
      unfold Spec.ownsModel; rw [hmEq]
      cases Decidable.em (h ≤ 16777216) with
      | inl hhm =>
        rw [decide_eq_true hhm, decide_eq_true ⟨hlt, hth, hhm⟩]
      | inr hhm =>
        rw [decide_eq_false hhm, decide_eq_false (by omega)]
    | inr hth =>
      rw [decide_eq_false hth, if_false]; dsimp only [SymVal.eval]
      unfold Spec.ownsModel; rw [hmEq, decide_eq_false (by omega)]
  | inr hlt =>
    rw [decide_eq_false hlt, if_false]; dsimp only [SymVal.eval]
    unfold Spec.ownsModel; rw [hmEq, decide_eq_false (by omega)]

private theorem eval_tree5 {n a : Nat}
    (hn : n < Spec.modulus) (ha : a < Spec.modulus) :
    tree5.eval (env2 n a) = Spec.w64 (Spec.rankModel n a) := by
  let env := env2 n a
  have v0 := var64_eval (env := env) (i := 0) rfl hn
  have v1 := var64_eval (env := env) (i := 1) rfl ha
  have hmEq : Spec.m = 16777216 := rfl
  have hu32Eq : Spec.u32Mod = 4294967296 := rfl
  dsimp only [tree5, SymTree.eval]
  rw [cmp_ne_eval v0 (lit64_eval h0Lt) hn h0Lt]
  cases Decidable.em (n ≠ 0) with
  | inl hn0 =>
    rw [decide_eq_true hn0, if_true, cmp_lt_eval v0 (lit64_eval hu32Lt) hn hu32Lt]
    cases Decidable.em (n < 4294967296) with
    | inl hnu =>
      rw [decide_eq_true hnu, if_true, cmp_ne_eval v1 (lit64_eval h0Lt) ha h0Lt]
      cases Decidable.em (a ≠ 0) with
      | inl ha0 =>
        rw [decide_eq_true ha0, if_true, cmp_lt_eval v1 (lit64_eval hmLt) ha hmLt]
        cases Decidable.em (a < 16777216) with
        | inl ham =>
          rw [decide_eq_true ham, if_true]; dsimp only [SymVal.eval]
          have hn1Lt : n + 1 < Spec.modulus := by unfold Spec.modulus; omega
          have hMulLe : (n + 1) * a ≤ 4294967296 * 16777216 := Nat.mul_le_mul (by omega) (by omega)
          have hMulLt : (n + 1) * a < Spec.modulus := by unfold Spec.modulus; omega
          have hDivLe : ((n + 1) * a) / Spec.m ≤ n + 1 := by
            have h1 : (n + 1) * a ≤ (n + 1) * Spec.m := Nat.mul_le_mul_left (n + 1) (by rw [hmEq]; omega)
            have h2 := Nat.div_le_div_right (c := Spec.m) h1
            rwa [Nat.mul_div_cancel (n + 1) (by decide)] at h2
          have hDivLt : ((n + 1) * a) / Spec.m < Spec.modulus := by unfold Spec.modulus; omega
          have vAdd := add64_eval v0 (lit64_eval h1Lt) hn h1Lt hn1Lt
          have vMul := mul64_eval vAdd v1 hn1Lt ha hMulLt
          have vShr := shr24_eval vMul hMulLt
          have vSub := sub64_eval vAdd vShr hn1Lt hDivLt hDivLe
          rw [vSub]
          unfold Spec.rankModel
          rw [hmEq, hu32Eq, ite_prop_true ⟨by omega, hnu, by omega, ham⟩]; rfl
        | inr ham =>
          rw [decide_eq_false ham, if_false]; dsimp only [SymVal.eval]
          unfold Spec.rankModel; rw [hmEq, hu32Eq, ite_prop_false (by omega)]; rfl
      | inr ha0 =>
        rw [decide_eq_false ha0, if_false]; dsimp only [SymVal.eval]
        unfold Spec.rankModel; rw [hmEq, hu32Eq, ite_prop_false (by omega)]; rfl
    | inr hnu =>
      rw [decide_eq_false hnu, if_false]; dsimp only [SymVal.eval]
      unfold Spec.rankModel; rw [hmEq, hu32Eq, ite_prop_false (by omega)]; rfl
  | inr hn0 =>
    rw [decide_eq_false hn0, if_false]; dsimp only [SymVal.eval]
    unfold Spec.rankModel; rw [hmEq, hu32Eq, ite_prop_false (by omega)]; rfl

private theorem eval_tree6 {n q z s : Nat}
    (hn : n < Spec.modulus) (hq : q < Spec.modulus)
    (hz : z < Spec.modulus) (hs : s < Spec.modulus) :
    tree6.eval (env4 n q z s) = Spec.w64 (Spec.residualModel n q z s) := by
  let env := env4 n q z s
  have v0 := var64_eval (env := env) (i := 0) rfl hn
  have v1 := var64_eval (env := env) (i := 1) rfl hq
  have v2 := var64_eval (env := env) (i := 2) rfl hz
  have v3 := var64_eval (env := env) (i := 3) rfl hs
  have hmEq : Spec.m = 16777216 := rfl
  have hCapEq : Spec.capD + 1 = 562949953421313 := rfl
  dsimp only [tree6, SymTree.eval]
  rw [cmp_ne_eval v2 (lit64_eval h0Lt) hz h0Lt]
  cases Decidable.em (z ≠ 0) with
  | inl hz0 =>
    rw [decide_eq_true hz0, if_true, cmp_le_eval v2 (lit64_eval hmLt) hz hmLt]
    cases Decidable.em (z ≤ 16777216) with
    | inl hzm =>
      rw [decide_eq_true hzm, if_true, cmp_ne_eval v3 (lit64_eval h0Lt) hs h0Lt]
      cases Decidable.em (s ≠ 0) with
      | inl hs0 =>
        rw [decide_eq_true hs0, if_true, cmp_le_eval v3 (lit64_eval hmLt) hs hmLt]
        cases Decidable.em (s ≤ 16777216) with
        | inl hsm =>
          rw [decide_eq_true hsm, if_true, cmp_le_eval v0 v2 hn hz]
          cases Decidable.em (n ≤ z) with
          | inl hnz =>
            rw [decide_eq_true hnz, if_true, cmp_le_eval v1 v3 hq hs]
            cases Decidable.em (q ≤ s) with
            | inl hqs =>
              rw [decide_eq_true hqs, if_true]
              have hsnLe : s * n ≤ 16777216 * 16777216 := Nat.mul_le_mul hsm (Nat.le_trans hnz hzm)
              have hqzLe : q * z ≤ 16777216 * 16777216 := Nat.mul_le_mul (Nat.le_trans hqs hsm) hzm
              have hsnLt : s * n < Spec.modulus := by unfold Spec.modulus; omega
              have hqzLt : q * z < Spec.modulus := by unfold Spec.modulus; omega
              have vSN := mul64_eval v3 v0 hs hn hsnLt
              have vQZ := mul64_eval v1 v2 hq hz hqzLt
              rw [cmp_lt_eval vSN vQZ hsnLt hqzLt]
              cases Decidable.em (s * n < q * z) with
              | inl hxy =>
                rw [decide_eq_true hxy, if_true]; dsimp only [SymVal.eval]
                rw [sub64_eval vQZ vSN hqzLt hsnLt (Nat.le_of_lt hxy)]
                unfold Spec.residualModel
                rw [hmEq, ite_prop_true ⟨by omega, hzm, by omega, hsm, hnz, hqs⟩]
                have hAbs : q * z - s * n = (s * n - q * z) + (q * z - s * n) := by omega
                rw [← hAbs]; rfl
              | inr hxy =>
                rw [decide_eq_false hxy, if_false]; dsimp only [SymVal.eval]
                rw [sub64_eval vSN vQZ hsnLt hqzLt (by omega)]
                unfold Spec.residualModel
                rw [hmEq, ite_prop_true ⟨by omega, hzm, by omega, hsm, hnz, hqs⟩]
                have hAbs : s * n - q * z = (s * n - q * z) + (q * z - s * n) := by omega
                rw [← hAbs]; rfl
            | inr hqs =>
              rw [decide_eq_false hqs, if_false]; dsimp only [SymVal.eval]
              unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl
          | inr hnz =>
            rw [decide_eq_false hnz, if_false]; dsimp only [SymVal.eval]
            unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl
        | inr hsm =>
          rw [decide_eq_false hsm, if_false]; dsimp only [SymVal.eval]
          unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl
      | inr hs0 =>
        rw [decide_eq_false hs0, if_false]; dsimp only [SymVal.eval]
        unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl
    | inr hzm =>
      rw [decide_eq_false hzm, if_false]; dsimp only [SymVal.eval]
      unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl
  | inr hz0 =>
    rw [decide_eq_false hz0, if_false]; dsimp only [SymVal.eval]
    unfold Spec.residualModel; rw [hmEq, ite_prop_false (by omega), hCapEq]; rfl

private theorem eval_tree7 {d z s a b : Nat}
    (hd : d < Spec.modulus) (hz : z < Spec.modulus) (hs : s < Spec.modulus)
    (ha : a < Spec.modulus) (hb : b < Spec.modulus) :
    tree7.eval (env5 d z s a b) = .bool (Spec.acceptModel d z s a b) := by
  let env := env5 d z s a b
  have v0 := var64_eval (env := env) (i := 0) rfl hd
  have v1 := var64_eval (env := env) (i := 1) rfl hz
  have v2 := var64_eval (env := env) (i := 2) rfl hs
  have v3 := var64_eval (env := env) (i := 3) rfl ha
  have v4 := var64_eval (env := env) (i := 4) rfl hb
  have hmEq : Spec.m = 16777216 := rfl
  have hCapEq : Spec.capD = 562949953421312 := rfl
  dsimp only [tree7, SymTree.eval]
  rw [cmp_ne_eval v1 (lit64_eval h0Lt) hz h0Lt]
  cases Decidable.em (z ≠ 0) with
  | inl hz0 =>
    rw [decide_eq_true hz0, if_true, cmp_le_eval v1 (lit64_eval hmLt) hz hmLt]
    cases Decidable.em (z ≤ 16777216) with
    | inl hzm =>
      rw [decide_eq_true hzm, if_true, cmp_ne_eval v2 (lit64_eval h0Lt) hs h0Lt]
      cases Decidable.em (s ≠ 0) with
      | inl hs0 =>
        rw [decide_eq_true hs0, if_true, cmp_le_eval v2 (lit64_eval hmLt) hs hmLt]
        cases Decidable.em (s ≤ 16777216) with
        | inl hsm =>
          rw [decide_eq_true hsm, if_true, cmp_ne_eval v4 (lit64_eval h0Lt) hb h0Lt]
          cases Decidable.em (b ≠ 0) with
          | inl hb0 =>
            rw [decide_eq_true hb0, if_true, cmp_le_eval v4 (lit64_eval h32767Lt) hb h32767Lt]
            cases Decidable.em (b ≤ 32767) with
            | inl hbm =>
              rw [decide_eq_true hbm, if_true, cmp_le_eval v3 v4 ha hb]
              cases Decidable.em (a ≤ b) with
              | inl hab =>
                rw [decide_eq_true hab, if_true, cmp_le_eval v0 (lit64_eval hCapLt) hd hCapLt]
                cases Decidable.em (d ≤ 562949953421312) with
                | inl hdc =>
                  rw [decide_eq_true hdc, if_true]; dsimp only [SymVal.eval]
                  have hbdLe : b * d ≤ 32767 * 562949953421312 := Nat.mul_le_mul hbm hdc
                  have hbdLt : b * d < Spec.modulus := by unfold Spec.modulus; omega
                  have h2aLt : 2 * a < Spec.modulus := by unfold Spec.modulus; omega
                  have h2asLe : (2 * a) * s ≤ 65534 * 16777216 := Nat.mul_le_mul (by omega) hsm
                  have h2asLt : (2 * a) * s < Spec.modulus := by unfold Spec.modulus; omega
                  have h2aszLe : ((2 * a) * s) * z ≤ (65534 * 16777216) * 16777216 :=
                    Nat.mul_le_mul h2asLe hzm
                  have h2aszLt : ((2 * a) * s) * z < Spec.modulus := by unfold Spec.modulus; omega
                  have vBD := mul64_eval v4 v0 hb hd hbdLt
                  have v2A := mul64_eval (lit64_eval h2Lt) v3 h2Lt ha h2aLt
                  have v2AS := mul64_eval v2A v2 h2aLt hs h2asLt
                  have v2ASZ := mul64_eval v2AS v1 h2asLt hz h2aszLt
                  rw [cmp_le_eval vBD v2ASZ hbdLt h2aszLt]
                  unfold Spec.acceptModel
                  rw [hmEq, hCapEq]
                  have hAssoc : ((2 * a) * s) * z = 2 * a * s * z := rfl
                  cases Decidable.em (b * d ≤ 2 * a * s * z) with
                  | inl hineq =>
                    rw [decide_eq_true hineq,
                        decide_eq_true ⟨by omega, hzm, by omega, hsm, by omega, hbm, hab, hdc, hineq⟩]
                  | inr hineq =>
                    rw [decide_eq_false hineq, decide_eq_false (by intro h; exact hineq h.2.2.2.2.2.2.2.2)]
                | inr hdc =>
                  rw [decide_eq_false hdc, if_false]; dsimp only [SymVal.eval]
                  unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
              | inr hab =>
                rw [decide_eq_false hab, if_false]; dsimp only [SymVal.eval]
                unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
            | inr hbm =>
              rw [decide_eq_false hbm, if_false]; dsimp only [SymVal.eval]
              unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
          | inr hb0 =>
            rw [decide_eq_false hb0, if_false]; dsimp only [SymVal.eval]
            unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
        | inr hsm =>
          rw [decide_eq_false hsm, if_false]; dsimp only [SymVal.eval]
          unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
      | inr hs0 =>
        rw [decide_eq_false hs0, if_false]; dsimp only [SymVal.eval]
        unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
    | inr hzm =>
      rw [decide_eq_false hzm, if_false]; dsimp only [SymVal.eval]
      unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]
  | inr hz0 =>
    rw [decide_eq_false hz0, if_false]; dsimp only [SymVal.eval]
    unfold Spec.acceptModel; rw [hmEq, hCapEq, decide_eq_false (by omega)]

/-! ### `Executes` and `Spec.returns` for bodies `0 .. 7` -/

private theorem exec0 (args : List Val) (hv : ValidEntryArgs Captured.body_0 args) :
    Executes Captured.body_0
      (mkState 0 0 (initLocalsLoop Captured.body_0 args 0 Captured.body_0.locals))
      (Spec.visibilityResult args) := by
  obtain ⟨x0, x1, x2, x3, h0, h1, h2, h3, rfl⟩ := args4_cases rfl hv
  have hEx := buildTree_sound Captured.body_0 (env4 x0 x1 x2 x3) 100 _ _ hTree0
  rw [symEntry_toState, map_env4 h0 h1 h2 h3, eval_tree0 h0 h1 h2 h3] at hEx
  unfold Spec.visibilityResult
  rw [d4_w64 _ h0 h1 h2 h3]
  exact hEx

private theorem exec1 (args : List Val) (hv : ValidEntryArgs Captured.body_1 args) :
    Executes Captured.body_1
      (mkState 0 0 (initLocalsLoop Captured.body_1 args 0 Captured.body_1.locals))
      (Spec.prefixResult args) := by
  obtain ⟨x0, x1, x2, x3, h0, h1, h2, h3, rfl⟩ := args4_cases rfl hv
  have hEx := buildTree_sound Captured.body_1 (env4 x0 x1 x2 x3) 100 _ _ hTree1
  rw [symEntry_toState, map_env4 h0 h1 h2 h3, eval_tree1 h0 h1 h2 h3] at hEx
  unfold Spec.prefixResult
  rw [d4_w64 _ h0 h1 h2 h3]
  exact hEx

private theorem exec2 (args : List Val) (hv : ValidEntryArgs Captured.body_2 args) :
    Executes Captured.body_2
      (mkState 0 0 (initLocalsLoop Captured.body_2 args 0 Captured.body_2.locals))
      (Spec.endpointResult args) := by
  obtain ⟨x0, x1, x2, h0, h1, h2, rfl⟩ := args3_cases rfl hv
  have hEx := buildTree_sound Captured.body_2 (env3 x0 x1 x2) 100 _ _ hTree2
  rw [symEntry_toState, map_env3 h0 h1 h2, eval_tree2 h0 h1 h2] at hEx
  unfold Spec.endpointResult
  rw [d3_w64 _ h0 h1 h2]
  exact hEx

private theorem exec3 (args : List Val) (hv : ValidEntryArgs Captured.body_3 args) :
    Executes Captured.body_3
      (mkState 0 0 (initLocalsLoop Captured.body_3 args 0 Captured.body_3.locals))
      (Spec.deltaResult args) := by
  obtain ⟨x0, x1, h0, h1, rfl⟩ := args2_cases rfl hv
  have hEx := buildTree_sound Captured.body_3 (env2 x0 x1) 100 _ _ hTree3
  rw [symEntry_toState, map_env2 h0 h1, eval_tree3 h0 h1] at hEx
  unfold Spec.deltaResult
  rw [d2_w64 _ h0 h1]
  exact hEx

private theorem exec4 (args : List Val) (hv : ValidEntryArgs Captured.body_4 args) :
    Executes Captured.body_4
      (mkState 0 0 (initLocalsLoop Captured.body_4 args 0 Captured.body_4.locals))
      (Spec.ownsResult args) := by
  obtain ⟨x0, x1, x2, h0, h1, h2, rfl⟩ := args3_cases rfl hv
  have hEx := buildTree_sound Captured.body_4 (env3 x0 x1 x2) 100 _ _ hTree4
  rw [symEntry_toState, map_env3 h0 h1 h2, eval_tree4 h0 h1 h2] at hEx
  unfold Spec.ownsResult
  rw [d3_w64 _ h0 h1 h2]
  exact hEx

private theorem exec5 (args : List Val) (hv : ValidEntryArgs Captured.body_5 args) :
    Executes Captured.body_5
      (mkState 0 0 (initLocalsLoop Captured.body_5 args 0 Captured.body_5.locals))
      (Spec.rankResult args) := by
  obtain ⟨x0, x1, h0, h1, rfl⟩ := args2_cases rfl hv
  have hEx := buildTree_sound Captured.body_5 (env2 x0 x1) 100 _ _ hTree5
  rw [symEntry_toState, map_env2 h0 h1, eval_tree5 h0 h1] at hEx
  unfold Spec.rankResult
  rw [d2_w64 _ h0 h1]
  exact hEx

private theorem exec6 (args : List Val) (hv : ValidEntryArgs Captured.body_6 args) :
    Executes Captured.body_6
      (mkState 0 0 (initLocalsLoop Captured.body_6 args 0 Captured.body_6.locals))
      (Spec.residualResult args) := by
  obtain ⟨x0, x1, x2, x3, h0, h1, h2, h3, rfl⟩ := args4_cases rfl hv
  have hEx := buildTree_sound Captured.body_6 (env4 x0 x1 x2 x3) 100 _ _ hTree6
  rw [symEntry_toState, map_env4 h0 h1 h2 h3, eval_tree6 h0 h1 h2 h3] at hEx
  unfold Spec.residualResult
  rw [d4_w64 _ h0 h1 h2 h3]
  exact hEx

private theorem exec7 (args : List Val) (hv : ValidEntryArgs Captured.body_7 args) :
    Executes Captured.body_7
      (mkState 0 0 (initLocalsLoop Captured.body_7 args 0 Captured.body_7.locals))
      (Spec.acceptResult args) := by
  obtain ⟨x0, x1, x2, x3, x4, h0, h1, h2, h3, h4, rfl⟩ := args5_cases rfl hv
  have hEx := buildTree_sound Captured.body_7 (env5 x0 x1 x2 x3 x4) 100 _ _ hTree7
  rw [symEntry_toState, map_env5 h0 h1 h2 h3 h4, eval_tree7 h0 h1 h2 h3 h4] at hEx
  unfold Spec.acceptResult
  rw [d5_w64 _ h0 h1 h2 h3 h4]
  exact hEx

/-! ### Domain mathematical laws (`Spec.specs.property` conjuncts 9–14) -/

private theorem law_visibility :
    ∀ r j c n, Spec.visibilityModel r j c n = true → j < c ∧ r < n ∧ 0 < c ∧ c < n := by
  unfold Spec.visibilityModel
  intro r j c n h
  have h' := of_decide_eq_true h
  omega

private theorem law_endpoint_bounds :
    ∀ k, 0 < k → k ≤ Spec.m →
      Spec.endpointModel 0 k 0 = 0 ∧ Spec.endpointModel k k Spec.m = Spec.m := by
  intro k hk0 hkm
  have hmPos : 0 < Spec.m := by decide
  unfold Spec.endpointModel
  constructor
  · rw [ite_prop_true ⟨hk0, hkm, Nat.zero_le k, Nat.zero_le Spec.m⟩]
    rw [Nat.mul_zero, Nat.zero_div, Nat.add_zero]
  · rw [ite_prop_true ⟨hk0, hkm, Nat.le_refl k, Nat.le_refl Spec.m⟩]
    rw [Nat.mul_div_cancel (Spec.m - k) hmPos]
    omega

private theorem law_endpoint_mono :
    ∀ i k c1 c2, 0 < k → k ≤ Spec.m → i < k → c1 ≤ c2 → c2 ≤ Spec.m →
      Spec.endpointModel i k c1 + 1 ≤ Spec.endpointModel (i + 1) k c2 ∧
      Spec.endpointModel (i + 1) k c2 ≤ Spec.m := by
  intro i k c1 c2 hk0 hkm hik hc12 hc2m
  have hmPos : 0 < Spec.m := by decide
  unfold Spec.endpointModel
  rw [ite_prop_true ⟨hk0, hkm, Nat.le_of_lt hik, Nat.le_trans hc12 hc2m⟩,
      ite_prop_true ⟨hk0, hkm, hik, hc2m⟩]
  have hDivMono : (Spec.m - k) * c1 / Spec.m ≤ (Spec.m - k) * c2 / Spec.m :=
    Nat.div_le_div_right (Nat.mul_le_mul_left (Spec.m - k) hc12)
  have hDivBound : (Spec.m - k) * c2 / Spec.m ≤ Spec.m - k := by
    have h1 := Nat.div_le_div_right (c := Spec.m) (Nat.mul_le_mul_left (Spec.m - k) hc2m)
    rwa [Nat.mul_div_cancel (Spec.m - k) hmPos] at h1
  omega

private theorem law_ticket_disjoint :
    ∀ l1 h1 h2 t, l1 < h1 → h1 < h2 → h2 ≤ Spec.m →
      ¬ (Spec.ownsModel l1 h1 t = true ∧ Spec.ownsModel h1 h2 t = true) := by
  unfold Spec.ownsModel
  intro l1 h1 h2 t _ _ _ ⟨ha, hb⟩
  have ha' := of_decide_eq_true ha
  have hb' := of_decide_eq_true hb
  omega

private theorem law_rank_bounds :
    ∀ n a, 0 < n → n < Spec.u32Mod → 0 < a → a < Spec.m →
      1 ≤ Spec.rankModel n a ∧ Spec.rankModel n a ≤ n + 1 := by
  intro n a hn0 hnu ha0 ham
  unfold Spec.rankModel
  rw [ite_prop_true ⟨hn0, hnu, ha0, ham⟩]
  have hLt : (n + 1) * a / Spec.m < n + 1 := by
    cases Nat.lt_or_ge ((n + 1) * a / Spec.m) (n + 1) with
    | inl h => exact h
    | inr hGe =>
      have h1 : (n + 1) * Spec.m ≤ ((n + 1) * a / Spec.m) * Spec.m :=
        Nat.mul_le_mul_right Spec.m hGe
      have h2 : ((n + 1) * a / Spec.m) * Spec.m ≤ (n + 1) * a :=
        Nat.div_mul_le_self ((n + 1) * a) Spec.m
      have h3 : (n + 1) * a < (n + 1) * Spec.m :=
        Nat.mul_lt_mul_of_pos_left ham (by omega)
      omega
  exact ⟨Nat.le_sub_of_add_le (by omega), Nat.sub_le (n + 1) _⟩

private theorem law_accept_sound :
    ∀ d z s a b, Spec.acceptModel d z s a b = true →
      0 < z ∧ 0 < s ∧ 0 < b ∧ b * d ≤ 2 * a * s * z := by
  unfold Spec.acceptModel
  intro d z s a b h
  have h' := of_decide_eq_true h
  exact ⟨h'.1, h'.2.2.1, h'.2.2.2.2.1, h'.2.2.2.2.2.2.2.2⟩

/-! ### Top-level crate claim (`Expected.claim`) -/

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro id body found
    cases id with
    | zero =>
      cases Option.some.inj found
      exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec0 args valid)) rfl
    | succ id =>
      cases id with
      | zero =>
        cases Option.some.inj found
        exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec1 args valid)) rfl
      | succ id =>
        cases id with
        | zero =>
          cases Option.some.inj found
          exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec2 args valid)) rfl
        | succ id =>
          cases id with
          | zero =>
            cases Option.some.inj found
            exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec3 args valid)) rfl
          | succ id =>
            cases id with
            | zero =>
              cases Option.some.inj found
              exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec4 args valid)) rfl
            | succ id =>
              cases id with
              | zero =>
                cases Option.some.inj found
                exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec5 args valid)) rfl
              | succ id =>
                cases id with
                | zero =>
                  cases Option.some.inj found
                  exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec6 args valid)) rfl
                | succ id =>
                  cases id with
                  | zero =>
                    cases Option.some.inj found
                    exact bodyVerified_of_safe found rfl (fun args valid _ => executes_safe (exec7 args valid)) rfl
                  | succ id => cases found
  · exact ⟨
      returns_of_exec (defId := 0) rfl rfl rfl exec0,
      returns_of_exec (defId := 1) rfl rfl rfl exec1,
      returns_of_exec (defId := 2) rfl rfl rfl exec2,
      returns_of_exec (defId := 3) rfl rfl rfl exec3,
      returns_of_exec (defId := 4) rfl rfl rfl exec4,
      returns_of_exec (defId := 5) rfl rfl rfl exec5,
      returns_of_exec (defId := 6) rfl rfl rfl exec6,
      returns_of_exec (defId := 7) rfl rfl rfl exec7,
      law_visibility,
      law_endpoint_bounds,
      law_endpoint_mono,
      law_ticket_disjoint,
      law_rank_bounds,
      law_accept_sound⟩

end Proof
