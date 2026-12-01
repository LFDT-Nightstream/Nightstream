import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30RangeFits

/-! A first stop at the checks `range.0.end` (369) and `range.leaf.end` (447) of the range proof of
level 1 of the replay of the bytes of given wire messages of a row of `key30.aks` is impossible
(Akita revision `d50f700`, `verify_fold` of `fold/mod.rs` and `stages/stage1.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 6 and Section 7.3).

- `none30₁`: the checks of level 1 of `tower30` do not end in `none` on a prefix of `pathAt30` of
  level 1 on its last state, on a transcript of `tower30` that `Key30.Tower.accepts` accepts,
  whose wire messages are `wires` and whose answers are `reply30` on the replay, when the run has
  no stop before `limitAt` of the stage of the last draw of the prefix and the message after
  that draw is the message of the wire message. `Tier.game_of_extends` with `showsUpto30₁` gives
  the game of level 1 `pure none`, and the link of level 1 in `accepts` needs `some`.
- `stage30₁_none`, `leaf30₁_none`: the cut `rangeCut30` of level 1 when its product stage fails
  (it ends with the claims of the children, read at 368) and when its leaf stage fails (it ends
  with `range.image`, read at 446): the checks run on it to `none`, so this is impossible.
- `range30₁_passes`, `stage30₁_passes`: the steps at 447 and at 369 pass after a run with no stop
  before them. At a reject, the range proof of the code has no result, or its product stage fails,
  on the values of the state before the check, which are the values of the last state of level 1;
  the product stage fails or holds, and each case is impossible. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Level1

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {wires : ℕ → Key30.Wire r E} {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "tower" =>
  tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586

local notation "zeroth" =>
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars (And.left (Key30.root_sized r member)) 8
    Key30.quotientDigits₀ (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
    (Key30.rootDecode E r) Extract.Page.read Key30.mass (0 + 1) Key30.setupVars
    (Key30.Tower.flat tower) (Key30.Tower.scan (tower30_shared member pub))

local notation "first" =>
  Tier.pinned (Extract.liftBatch (Key30.Tower.β₁ tower) (Key30.Tower.key₁ tower)
    (Key30.Tower.openKey₁ tower) (Key30.Tower.claim₁ tower) Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) (Key30.Tower.block₁ tower)
    (Key30.decode₁ E r) Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 (Key30.Tower.registry tower) (Key30.Tower.flat tower))
    (fun ω _ => Batch.pinBreak (Key30.Tower.key₁ tower) (Key30.Tower.openKey₁ tower) _ 0
      (Key30.Tower.reference tower) ω)

local notation "lastState" =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r 1)

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted fit

/-- The checks of level 1 of `tower30` do not end in `none` on a prefix `run` of `pathAt30` of
level 1 on its last state, when the run of the bytes has no stop before `limitAt` of the stage of
the draw `n` of `run`, its last draw, and the message after that draw is the message of the wire
message of the next stage. -/
theorem none30₁ (slots : 28 ≤ Fintype.card Coord) (injective₁ : Function.Injective block₁)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0).Runs
      run none)
    (cutEq : run ++ tail = pathAt30 E pub lastState r 1)
    (counted : Extract.countDraws run = n + 1) (inside : first30 1 + n < 166)
    (ran : ranTo (first30 1 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 1 + n + 1)) 0 = m) : False := by
  have firstEq : first30 1 = 88 := rfl
  have same : Extract.Same n run (pathAt30 E pub lastState r 1) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 1 + n - 88 = n := by omega
  have upto := showsUpto30₁ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective₁ long (k := first30 1 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 1 (summed _ ran 1 (by omega)) (by omega) j le i M' m'
      at_ nonempty)
  rw [sub] at upto
  obtain ⟨⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have gameNone := Tier.game_of_extends (T := first)
    (c := challenge30₁ r pub placedProof placedMsgs) (path := pathAt30 E pub lastState r 1)
    (source := 0) (point := point) (n := n) (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub lastState r 1))[n]? = some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 1) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
        nonempty⟩)
    (fun i M' m' at_ nonempty => by
      rw [lastMsg] at at_
      cases i with
      | zero =>
          rw [List.getElem?_cons_zero] at at_
          cases at_
          rw [start]
          exact sentAt
      | succ i =>
          rw [List.getElem?_cons_succ, List.getElem?_nil] at at_
          cases at_)
  obtain ⟨-, -, -, ⟨-, -, b', p', pk', t', v', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- When the product stage of level 1 fails on the values of its last state, a run with no stop up
to and with the read of the claims of its children (368) is impossible. -/
theorem stage30₁_none (slots : 28 ≤ Fintype.card Coord) (injective₁ : Function.Injective block₁)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(1 : Fin 7), "tau0", none⟩).size = (fold30 r 1).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(1 : Fin 7), s!"range.{0}", none⟩ (fold30 r 1).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom lastState (1 : Fin 7) (fold30 r 1).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 1) Ext.zero = none)
    (ran : ranTo (first30 1 + ((fold30 r 1).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (368 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, listedCh, writerCh, -, -, -, -, -, -, -, -, inside,
    -⟩ := rangeFits30_of₁ member
  obtain ⟨-, -, -, -, low, vars, batch, plain, -, arities, -, -, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have runs : ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0).Runs
      (rangeCut30 E lastState r 1) none :=
    rangeCut30_stage_runs E (b := 16) stages1 (stages1.symm.trans arities) sized lengths fails _ _
      _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub lastState r 1 plain
  have facts := cutA_facts E (s := lastState) (r := r) (ℓ := 1)
    (listFn (1 * 2) ((recordedIn lastState ⟨(1 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom lastState ⟨(1 : Fin 7), s!"range.{0}", none⟩ (fold30 r 1).vars)
  rw [← rangeCut30_stage E stages1 fails] at facts
  have checked := sendsChecked30_of member 1
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedCh
    (List.all_eq_true.mp checked.2 _ listedCh) (by rw [writerCh]; exact through)
  exact none30₁ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    slots injective₁ long wired answered summed accepts runs cutEq facts.1 (by omega) ran facts.2
    (back _ 0 rfl rfl (by omega))

/-- When the product stage of level 1 holds and the range proof of the code has no result on the
values of its last state, a run with no stop up to and with the read of `range.image` (446) is
impossible. -/
theorem leaf30₁_none (slots : 28 ≤ Fintype.card Coord) (injective₁ : Function.Injective block₁)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(1 : Fin 7), "tau0", none⟩).size = (fold30 r 1).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(1 : Fin 7), s!"range.{0}", none⟩ (fold30 r 1).vars,
      x.1.length = 2)
    (lengthsL : ∀ x ∈ roundsFrom lastState ⟨(1 : Fin 7), "range.leaf", none⟩ (fold30 r 1).vars,
      x.1.length = rangeLeaf 16)
    {ended : Ended} (passes : stageOut (productFrom lastState (1 : Fin 7) (fold30 r 1).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 1) Ext.zero = some ended)
    (ranR : rangeRun 16 [productFrom lastState (1 : Fin 7) (fold30 r 1).vars (2, 0)]
      (roundsFrom lastState ⟨(1 : Fin 7), "range.leaf", none⟩ (fold30 r 1).vars)
      (firstIn lastState ⟨(1 : Fin 7), "range.image", none⟩) (cutPoint30 lastState r 1) = none)
    (ran : ranTo (first30 1 + ((fold30 r 1).vars + (fold30 r 1).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (446 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, listedIm, writerIm, -, -, -, inside,
    -⟩ := rangeFits30_of₁ member
  obtain ⟨-, -, -, based, low, vars, batch, plain, -, arities, -, -, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have runs : ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0).Runs
      (rangeCut30 E lastState r 1) none :=
    rangeCut30_runs E stages1 based (stages1.symm.trans arities) sized lengths lengthsL ranR _ _ _ _
      (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub lastState r 1 plain
  have facts := cutB_facts E (s := lastState) (r := r) (ℓ := 1)
    (listFn (1 * 2) ((recordedIn lastState ⟨(1 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(1 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    ((firstIn lastState ⟨(1 : Fin 7), "range.image", none⟩).into : E) (D := 2)
    (D' := rangeLeaf (2 ^ (fold30 r 1).logBasis))
    (length_roundsFrom lastState ⟨(1 : Fin 7), s!"range.{0}", none⟩ (fold30 r 1).vars)
    (length_roundsFrom lastState ⟨(1 : Fin 7), "range.leaf", none⟩ (fold30 r 1).vars)
  rw [← rangeCut30_leaf E stages1 passes] at facts
  have checked := sendsChecked30_of member 1
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedIm
    (List.all_eq_true.mp checked.2 _ listedIm) (by rw [writerIm]; exact through)
  exact none30₁ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    slots injective₁ long wired answered summed accepts runs cutEq facts.1 inside ran facts.2
    (back _ 0 rfl rfl (by omega))

/-- A first stop at the check `range.leaf.end` of level 1 (447) is impossible: the step at 447
passes after a run with no stop before it. -/
theorem range30₁_passes (slots : 28 ≤ Fintype.card Coord) (injective₁ : Function.Injective block₁)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [447] := by
  intro i inside before
  obtain rfl : i = 447 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  obtain ⟨stages1, checkAt, shapeAt, heldR, rounds0R, roundsLR, -, -, -, -, -, -, -, chLt, extsCh,
    stageCh, -, -, imLt, extsIm, stageIm, -, -⟩ := rangeFits30_of₁ member
  obtain ⟨-, -, -, based, -, -, -, plain, -, arities, leafEq, -, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  cases skAt : (skeleton (layout30 r 0 0))[447]? with
  | none =>
      rw [skAt] at checkAt
      cases checkAt
  | some skOp =>
  rw [skAt] at checkAt
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 1) checkAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 447) (1 : Fin 7) (fold30 r 1) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeAt
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨stepEq, -⟩ := range_game_at pub placedProof (degree2_extHom (E := E))
    (fun a b => same_degree2 (E := E) a b) decoded before shape rfl plain
    (arities.trans (by rw [based])) (leafEq.trans (by rw [based])) key (fun _ => False) 0
  rw [stepEq]
  split
  · rfl
  rename_i failed
  exfalso
  have none_ := Option.not_isSome_iff_eq_none.mp failed
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 447) (1 : Fin 7)
      (fold30 r 1) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 1) shape
    (aligned_take placedMsgs _ 447 _ (decode_aligned decoded)) before
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldR
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batchEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have imageEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0R before
  have roundsL := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsLR before
  have products := productsIn_one (a := 2) rounds0 childEq.symm batchEq.symm
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 447)
      (.turned ⟨(1 : Fin 7), "tau0", none⟩ (fold30 r 1).low) = cutPoint30 lastState r 1 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have imageFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 447)
      ⟨(1 : Fin 7), "range.image", none⟩ = firstIn lastState ⟨(1 : Fin 7), "range.image", none⟩ := by
    unfold firstIn
    rw [imageEq]
  rw [stages1, products, roundsL, imageFirst, pointEq, based] at none_
  have sized : (recordedIn lastState ⟨(1 : Fin 7), "tau0", none⟩).size = (fold30 r 1).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages1, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengthsL : ∀ x ∈ roundsFrom lastState ⟨(1 : Fin 7), "range.leaf", none⟩ (fold30 r 1).vars,
      x.1.length = rangeLeaf 16 := fun x member =>
    ((st.leaf plain).2 x (by rw [roundsL]; exact member)).trans leafEq
  cases out : stageOut (productFrom lastState (1 : Fin 7) (fold30 r 1).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 1) Ext.zero with
  | none =>
      exact stage30₁_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective₁ long wired answered summed accepts sized lengths out
        (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
        (ran_of_le (by omega) before)
  | some ended =>
      exact leaf30₁_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL slots injective₁ long wired answered summed accepts sized lengths lengthsL out
        none_ (ranTo_of_exts layout scripted extsIm stageIm (by omega) before)
        (ran_of_le (by omega) before)

/-- A first stop at the check `range.0.end` of level 1 (369) is impossible: the step at 369 passes
after a run with no stop before it. -/
theorem stage30₁_passes (slots : 28 ≤ Fintype.card Coord) (injective₁ : Function.Injective block₁)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [369] := by
  intro i inside before
  obtain rfl : i = 369 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, -, -, -, -, stage0, heldC, rounds0C, sizeC, shape0C, -, -, chLt, extsCh, stageCh,
    -, -, -, -, -, -, -⟩ := rangeFits30_of₁ member
  have stage0' := stage0
  unfold stage0At at stage0'
  simp only [Bool.and_eq_true, decide_eq_true_eq] at stage0'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨-, -⟩, checkAt⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩ := stage0'
  obtain ⟨opC, opC', isC, atC, sameC⟩ := erased_at erased checkAt
  obtain ⟨keyC, hC⟩ := isCheck0_sound isC
  rw [hC] at sameC
  rw [Op.erase_check sameC] at atC
  rw [atC] at at_
  cases at_
  by_contra notOk
  rw [step_check_iff] at notOk
  have fails : (((holds pub (.stage 1 2 .ones ⟨(1 : Fin 7), s!"range.{0}.output", none⟩
      ⟨(1 : Fin 7), s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 369)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have tree := stage0_none_of_shape pub placedProof placedMsgs erased stage0 before fails
    (fun _ _ _ _ => some ()) [] (firstIn lastState ⟨(1 : Fin 7), s!"range.{0}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 369)
      (.turned ⟨(1 : Fin 7), "tau0", none⟩ (fold30 r 1).low) = cutPoint30 lastState r 1 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  rw [rounds0, ← childEq, pointEq] at tree
  have sized : (recordedIn lastState ⟨(1 : Fin 7), "tau0", none⟩).size = (fold30 r 1).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped
  exact stage30₁_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL slots injective₁ long wired answered summed accepts sized shaped.2
    (stageOut_none_of_tree tree) (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
    (ran_of_le (by omega) before)

end Level1

end NightstreamFPrime.Spec.Compression.Akita.Replay
