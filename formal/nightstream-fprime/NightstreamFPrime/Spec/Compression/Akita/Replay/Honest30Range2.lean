import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Range1

/-! A first stop at the checks `range.0.end` and `range.leaf.end` of the range proofs of the levels
2, 3 and 4 of the replay of the bytes of given wire messages of a row of `key30.aks` is impossible
(Akita revision `d50f700`, `verify_fold` of `fold/mod.rs` and `stages/stage1.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 6 and Section 7.3). The checks are at 607 and 676
(level 2), 821 and 884 (level 3), and 1082 and 1142 (level 4).

- `none30₂`, `none30₃`, `none30₄`: the forms of `none30₁` for the levels 2 to 4 of a variable tower
  `o` with `o = tower30 …` (as in `Honest30Levels.lean`). At the levels 3 and 4 the checks are
  those of the fold and then the tensor reduction of its claim; on a cut that ends in `none` the
  tensor reduction does not start.
- `stage30₂_none` to `leaf30₄_none`: the cut `rangeCut30` of the level when its product stage
  fails and when its leaf stage fails.
- `range30₂_passes` to `stage30₄_passes`: the steps of the checks pass after a run with no stop
  before them, as `range30₁_passes` and `stage30₁_passes`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Levels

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
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "code₃" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₃ r)))))

local notation "code₄" =>
  (CodeSlot.open Common.open128 Common.open128_fits :
    CodeSlot E → Option (Rq Key30.level₄.shape.innerDegree))

local notation "zeroth" =>
  Extract.offBatch o.β o.key o.openKey o.claim Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) o.block (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars o.flat (Key30.Tower.scan shared)

local notation "first" =>
  Tier.pinned (Extract.liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) o.block₁ (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish first)

local notation "third" =>
  Tier.tensored (Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish second)) (Common.Level.tail (Key30.level₃ r))

local notation "fourth" =>
  Tier.tensored (Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish third)) Key30.level₄.tail

local notation "lastState" ℓ =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted fit

/-- The form of `none30₁` for level 2. -/
theorem none30₂
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₂ : Function.Injective block₂)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub (lastState 2) r 2)
    (counted : Extract.countDraws run = n + 1) (inside : first30 2 + n < 236)
    (ran : ranTo (first30 2 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 2 + n + 1)) 0 = m) : False := by
  have firstEq : first30 2 = 167 := rfl
  have same : Extract.Same n run (pathAt30 E pub (lastState 2) r 2) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 2 + n - 167 = n := by omega
  have upto := showsUpto30₂ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₂ long (k := first30 2 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 2 (summed _ ran 2 (by omega)) (by omega) j le i M' m'
      at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := second)
    (c := challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r))
    (path := pathAt30 E pub (lastState 2) r 2) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub (lastState 2) r 2))[n]? =
          some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 2) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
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
  obtain ⟨-, -, -, -, ⟨-, -, b', p', pk', t', v', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- The form of `none30₁` for level 3. -/
theorem none30₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₃ : Function.Injective block₃)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((third).check (point.wire 236)
      (challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r)) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub (lastState 3) r 3)
    (counted : Extract.countDraws run = n + 1) (inside : first30 3 + n < 319)
    (ran : ranTo (first30 3 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 3 + n + 1)) 0 = m) : False := by
  have firstEq : first30 3 = 237 := rfl
  have same : Extract.Same n run (pathAt30 E pub (lastState 3) r 3) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 3 + n - 237 = n := by omega
  have upto := showsUpto30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₃ long (k := first30 3 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 3 (summed _ ran 3 (by omega)) (by omega) j le i M' m'
      at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := third)
    (c := challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r))
    (path := pathAt30 E pub (lastState 3) r 3) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub (lastState 3) r 3))[n]? =
          some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 3) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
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
  obtain ⟨-, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- The form of `none30₁` for level 4. -/
theorem none30₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₄ : Function.Injective block₄)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((fourth).check (point.wire 319)
      (challengeTrace pub placedProof placedMsgs 4 Key30.level₄) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub (lastState 4) r 4)
    (counted : Extract.countDraws run = n + 1) (inside : first30 4 + n < 398)
    (ran : ranTo (first30 4 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 4 + n + 1)) 0 = m) : False := by
  have firstEq : first30 4 = 320 := rfl
  have same : Extract.Same n run (pathAt30 E pub (lastState 4) r 4) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 4 + n - 320 = n := by omega
  have upto := showsUpto30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₄ long (k := first30 4 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 4 (summed _ ran 4 (by omega)) (by omega) j le i M' m'
      at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := fourth)
    (c := challengeTrace pub placedProof placedMsgs 4 Key30.level₄)
    (path := pathAt30 E pub (lastState 4) r 4) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub (lastState 4) r 4))[n]? =
          some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 4) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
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
  obtain ⟨-, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- When the product stage of level 2 fails on the values of its last state, a run with no stop up
to and with the read of the claims of its children (606) is impossible. -/
theorem stage30₂_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₂ : Function.Injective block₂)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 2) ⟨(2 : Fin 7), "tau0", none⟩).size = (fold30 r 2).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 2) ⟨(2 : Fin 7), s!"range.{0}", none⟩ (fold30 r 2).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom (lastState 2) (2 : Fin 7) (fold30 r 2).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 2) r 2) Ext.zero = none)
    (ran : ranTo (first30 2 + ((fold30 r 2).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (606 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, listedCh, writerCh, -, -, -, -, -, -, -, -, inside,
    -⟩ := rangeFits30_of₂ member
  obtain ⟨-, -, -, -, low, vars, batch, plain, -, arities, -⟩ :=
    layout30_pack member (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2)
  have runs : ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0).Runs
      (rangeCut30 E (lastState 2) r 2) none :=
    rangeCut30_stage_runs E stages1 (stages1.symm.trans arities) sized lengths fails _ _ _ _
      (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 2) r 2 plain
  have facts := cutA_facts E (s := lastState 2) (r := r) (ℓ := 2)
    (listFn (1 * 2) ((recordedIn (lastState 2) ⟨(2 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom (lastState 2) ⟨(2 : Fin 7), s!"range.{0}", none⟩ (fold30 r 2).vars)
  rw [← rangeCut30_stage E stages1 fails] at facts
  have checked := sendsChecked30_of member 2
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedCh
    (List.all_eq_true.mp checked.2 _ listedCh) (by rw [writerCh]; exact through)
  exact none30₂ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₂ long wired answered summed accepts runs cutEq facts.1 (by omega)
    ran facts.2 (back _ 0 rfl rfl (by omega))

/-- When the product stage of level 2 holds and the range proof of the code has no result on the
values of its last state, a run with no stop up to and with the read of `range.image` (675) is
impossible. -/
theorem leaf30₂_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₂ : Function.Injective block₂)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 2) ⟨(2 : Fin 7), "tau0", none⟩).size = (fold30 r 2).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 2) ⟨(2 : Fin 7), s!"range.{0}", none⟩ (fold30 r 2).vars,
      x.1.length = 2)
    (lengthsL : ∀ x ∈ roundsFrom (lastState 2) ⟨(2 : Fin 7), "range.leaf", none⟩ (fold30 r 2).vars,
      x.1.length = rangeLeaf (Key30.level₂ r).shape.certifiedBase)
    {ended : Ended} (passes : stageOut (productFrom (lastState 2) (2 : Fin 7) (fold30 r 2).vars
      (2, 0)) 1 (fun _ => Ext.one) (cutPoint30 (lastState 2) r 2) Ext.zero = some ended)
    (ranR : rangeRun (Key30.level₂ r).shape.certifiedBase
      [productFrom (lastState 2) (2 : Fin 7) (fold30 r 2).vars (2, 0)]
      (roundsFrom (lastState 2) ⟨(2 : Fin 7), "range.leaf", none⟩ (fold30 r 2).vars)
      (firstIn (lastState 2) ⟨(2 : Fin 7), "range.image", none⟩) (cutPoint30 (lastState 2) r 2) =
        none)
    (ran : ranTo (first30 2 + ((fold30 r 2).vars + (fold30 r 2).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (675 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, listedIm, writerIm, -, -, -, inside,
    -⟩ := rangeFits30_of₂ member
  obtain ⟨-, -, -, based, low, vars, batch, plain, -, arities, -⟩ :=
    layout30_pack member (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2)
  have runs : ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0).Runs
      (rangeCut30 E (lastState 2) r 2) none :=
    rangeCut30_runs E stages1 based (stages1.symm.trans arities) sized lengths lengthsL ranR _ _ _ _
      (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 2) r 2 plain
  have facts := cutB_facts E (s := lastState 2) (r := r) (ℓ := 2)
    (listFn (1 * 2) ((recordedIn (lastState 2) ⟨(2 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn (lastState 2) ⟨(2 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    ((firstIn (lastState 2) ⟨(2 : Fin 7), "range.image", none⟩).into : E) (D := 2)
    (D' := rangeLeaf (2 ^ (fold30 r 2).logBasis))
    (length_roundsFrom (lastState 2) ⟨(2 : Fin 7), s!"range.{0}", none⟩ (fold30 r 2).vars)
    (length_roundsFrom (lastState 2) ⟨(2 : Fin 7), "range.leaf", none⟩ (fold30 r 2).vars)
  rw [← rangeCut30_leaf E stages1 passes] at facts
  have checked := sendsChecked30_of member 2
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedIm
    (List.all_eq_true.mp checked.2 _ listedIm) (by rw [writerIm]; exact through)
  exact none30₂ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₂ long wired answered summed accepts runs cutEq facts.1 inside ran
    facts.2 (back _ 0 rfl rfl (by omega))

/-- A first stop at the check `range.leaf.end` of level 2 (676) is impossible. -/
theorem range30₂_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₂ : Function.Injective block₂)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [676] := by
  intro i inside before
  obtain rfl : i = 676 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  obtain ⟨stages1, checkAt, shapeAt, heldR, rounds0R, roundsLR, -, -, -, -, -, -, -, chLt, extsCh,
    stageCh, -, -, imLt, extsIm, stageIm, -, -⟩ := rangeFits30_of₂ member
  obtain ⟨-, -, -, based, -, -, -, plain, -, arities, leafEq, -⟩ :=
    layout30_pack member (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2)
  cases skAt : (skeleton (layout30 r 0 0))[676]? with
  | none =>
      rw [skAt] at checkAt
      cases checkAt
  | some skOp =>
  rw [skAt] at checkAt
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 2) checkAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 676) (2 : Fin 7) (fold30 r 2) = true := by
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
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 676) (2 : Fin 7)
      (fold30 r 2) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 2) shape
    (aligned_take placedMsgs _ 676 _ (decode_aligned decoded)) before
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
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 676)
      (.turned ⟨(2 : Fin 7), "tau0", none⟩ (fold30 r 2).low) = cutPoint30 (lastState 2) r 2 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have imageFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 676)
      ⟨(2 : Fin 7), "range.image", none⟩ =
        firstIn (lastState 2) ⟨(2 : Fin 7), "range.image", none⟩ := by
    unfold firstIn
    rw [imageEq]
  rw [stages1, products, roundsL, imageFirst, pointEq, based] at none_
  have sized : (recordedIn (lastState 2) ⟨(2 : Fin 7), "tau0", none⟩).size = (fold30 r 2).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages1, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengthsL : ∀ x ∈ roundsFrom (lastState 2) ⟨(2 : Fin 7), "range.leaf", none⟩
      (fold30 r 2).vars, x.1.length = rangeLeaf (Key30.level₂ r).shape.certifiedBase :=
    fun x member => ((st.leaf plain).2 x (by rw [roundsL]; exact member)).trans leafEq
  cases out : stageOut (productFrom (lastState 2) (2 : Fin 7) (fold30 r 2).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 2) r 2) Ext.zero with
  | none =>
      exact stage30₂_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₂ long wired answered summed accepts sized
        lengths out (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
        (ran_of_le (by omega) before)
  | some ended =>
      exact leaf30₂_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₂ long wired answered summed accepts sized
        lengths lengthsL out none_ (ranTo_of_exts layout scripted extsIm stageIm (by omega) before)
        (ran_of_le (by omega) before)

/-- A first stop at the check `range.0.end` of level 2 (607) is impossible. -/
theorem stage30₂_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₂ : Function.Injective block₂)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [607] := by
  intro i inside before
  obtain rfl : i = 607 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, -, -, -, -, stage0, heldC, rounds0C, sizeC, shape0C, -, -, chLt, extsCh, stageCh,
    -, -, -, -, -, -, -⟩ := rangeFits30_of₂ member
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
  have fails : (((holds pub (.stage 1 2 .ones ⟨(2 : Fin 7), s!"range.{0}.output", none⟩
      ⟨(2 : Fin 7), s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 607)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have tree := stage0_none_of_shape pub placedProof placedMsgs erased stage0 before fails
    (fun _ _ _ _ => some ()) [] (firstIn (lastState 2) ⟨(2 : Fin 7), s!"range.{0}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 607)
      (.turned ⟨(2 : Fin 7), "tau0", none⟩ (fold30 r 2).low) = cutPoint30 (lastState 2) r 2 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  rw [rounds0, ← childEq, pointEq] at tree
  have sized : (recordedIn (lastState 2) ⟨(2 : Fin 7), "tau0", none⟩).size = (fold30 r 2).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped
  exact stage30₂_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₂ long wired answered summed accepts sized shaped.2
    (stageOut_none_of_tree tree) (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
    (ran_of_le (by omega) before)

/-- When the product stage of level 3 fails on the values of its last state, a run with no stop up
to and with the read of the claims of its children (820) is impossible. -/
theorem stage30₃_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₃ : Function.Injective block₃)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 3) ⟨(3 : Fin 7), "tau0", none⟩).size = (fold30 r 3).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 3) ⟨(3 : Fin 7), s!"range.{0}", none⟩ (fold30 r 3).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom (lastState 3) (3 : Fin 7) (fold30 r 3).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 3) r 3) Ext.zero = none)
    (ran : ranTo (first30 3 + ((fold30 r 3).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (820 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, listedCh, writerCh, -, -, -, -, -, -, -, -, inside,
    -⟩ := rangeFits30_of₃ member
  obtain ⟨-, -, -, -, low, vars, batch, plain, -, arities, -⟩ :=
    layout30_pack member (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 3)
  have runs : ((third).check (point.wire 236)
      (challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r)) 0).Runs
      (rangeCut30 E (lastState 3) r 3) none := by
    rw [← List.append_nil (rangeCut30 E (lastState 3) r 3)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact rangeCut30_stage_runs E stages1 (stages1.symm.trans arities) sized lengths fails _ _ _ _
      (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 3) r 3 plain
  have facts := cutA_facts E (s := lastState 3) (r := r) (ℓ := 3)
    (listFn (1 * 2) ((recordedIn (lastState 3) ⟨(3 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom (lastState 3) ⟨(3 : Fin 7), s!"range.{0}", none⟩ (fold30 r 3).vars)
  rw [← rangeCut30_stage E stages1 fails] at facts
  have checked := sendsChecked30_of member 3
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedCh
    (List.all_eq_true.mp checked.2 _ listedCh) (by rw [writerCh]; exact through)
  exact none30₃ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₃ long wired answered summed accepts runs cutEq facts.1 (by omega)
    ran facts.2 (back _ 0 rfl rfl (by omega))

/-- When the product stage of level 3 holds and the range proof of the code has no result on the
values of its last state, a run with no stop up to and with the read of `range.image` (883) is
impossible. -/
theorem leaf30₃_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₃ : Function.Injective block₃)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 3) ⟨(3 : Fin 7), "tau0", none⟩).size = (fold30 r 3).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 3) ⟨(3 : Fin 7), s!"range.{0}", none⟩ (fold30 r 3).vars,
      x.1.length = 2)
    (lengthsL : ∀ x ∈ roundsFrom (lastState 3) ⟨(3 : Fin 7), "range.leaf", none⟩ (fold30 r 3).vars,
      x.1.length = rangeLeaf (Key30.level₃ r).shape.certifiedBase)
    {ended : Ended} (passes : stageOut (productFrom (lastState 3) (3 : Fin 7) (fold30 r 3).vars
      (2, 0)) 1 (fun _ => Ext.one) (cutPoint30 (lastState 3) r 3) Ext.zero = some ended)
    (ranR : rangeRun (Key30.level₃ r).shape.certifiedBase
      [productFrom (lastState 3) (3 : Fin 7) (fold30 r 3).vars (2, 0)]
      (roundsFrom (lastState 3) ⟨(3 : Fin 7), "range.leaf", none⟩ (fold30 r 3).vars)
      (firstIn (lastState 3) ⟨(3 : Fin 7), "range.image", none⟩) (cutPoint30 (lastState 3) r 3) =
        none)
    (ran : ranTo (first30 3 + ((fold30 r 3).vars + (fold30 r 3).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (883 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, listedIm, writerIm, -, -, -, inside,
    -⟩ := rangeFits30_of₃ member
  obtain ⟨-, -, -, based, low, vars, batch, plain, -, arities, -⟩ :=
    layout30_pack member (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 3)
  have runs : ((third).check (point.wire 236)
      (challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r)) 0).Runs
      (rangeCut30 E (lastState 3) r 3) none := by
    rw [← List.append_nil (rangeCut30 E (lastState 3) r 3)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact rangeCut30_runs E stages1 based (stages1.symm.trans arities) sized lengths lengthsL ranR
      _ _ _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 3) r 3 plain
  have facts := cutB_facts E (s := lastState 3) (r := r) (ℓ := 3)
    (listFn (1 * 2) ((recordedIn (lastState 3) ⟨(3 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn (lastState 3) ⟨(3 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    ((firstIn (lastState 3) ⟨(3 : Fin 7), "range.image", none⟩).into : E) (D := 2)
    (D' := rangeLeaf (2 ^ (fold30 r 3).logBasis))
    (length_roundsFrom (lastState 3) ⟨(3 : Fin 7), s!"range.{0}", none⟩ (fold30 r 3).vars)
    (length_roundsFrom (lastState 3) ⟨(3 : Fin 7), "range.leaf", none⟩ (fold30 r 3).vars)
  rw [← rangeCut30_leaf E stages1 passes] at facts
  have checked := sendsChecked30_of member 3
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedIm
    (List.all_eq_true.mp checked.2 _ listedIm) (by rw [writerIm]; exact through)
  exact none30₃ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₃ long wired answered summed accepts runs cutEq facts.1 inside ran
    facts.2 (back _ 0 rfl rfl (by omega))

/-- A first stop at the check `range.leaf.end` of level 3 (884) is impossible. -/
theorem range30₃_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₃ : Function.Injective block₃)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [884] := by
  intro i inside before
  obtain rfl : i = 884 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  obtain ⟨stages1, checkAt, shapeAt, heldR, rounds0R, roundsLR, -, -, -, -, -, -, -, chLt, extsCh,
    stageCh, -, -, imLt, extsIm, stageIm, -, -⟩ := rangeFits30_of₃ member
  obtain ⟨-, -, -, based, -, -, -, plain, -, arities, leafEq, -⟩ :=
    layout30_pack member (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 3)
  cases skAt : (skeleton (layout30 r 0 0))[884]? with
  | none =>
      rw [skAt] at checkAt
      cases checkAt
  | some skOp =>
  rw [skAt] at checkAt
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 3) checkAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 884) (3 : Fin 7) (fold30 r 3) = true := by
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
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 884) (3 : Fin 7)
      (fold30 r 3) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 3) shape
    (aligned_take placedMsgs _ 884 _ (decode_aligned decoded)) before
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
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 884)
      (.turned ⟨(3 : Fin 7), "tau0", none⟩ (fold30 r 3).low) = cutPoint30 (lastState 3) r 3 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have imageFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 884)
      ⟨(3 : Fin 7), "range.image", none⟩ =
        firstIn (lastState 3) ⟨(3 : Fin 7), "range.image", none⟩ := by
    unfold firstIn
    rw [imageEq]
  rw [stages1, products, roundsL, imageFirst, pointEq, based] at none_
  have sized : (recordedIn (lastState 3) ⟨(3 : Fin 7), "tau0", none⟩).size = (fold30 r 3).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages1, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengthsL : ∀ x ∈ roundsFrom (lastState 3) ⟨(3 : Fin 7), "range.leaf", none⟩
      (fold30 r 3).vars, x.1.length = rangeLeaf (Key30.level₃ r).shape.certifiedBase :=
    fun x member => ((st.leaf plain).2 x (by rw [roundsL]; exact member)).trans leafEq
  cases out : stageOut (productFrom (lastState 3) (3 : Fin 7) (fold30 r 3).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 3) r 3) Ext.zero with
  | none =>
      exact stage30₃_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₃ long wired answered summed accepts sized
        lengths out (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
        (ran_of_le (by omega) before)
  | some ended =>
      exact leaf30₃_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₃ long wired answered summed accepts sized
        lengths lengthsL out none_ (ranTo_of_exts layout scripted extsIm stageIm (by omega) before)
        (ran_of_le (by omega) before)

/-- A first stop at the check `range.0.end` of level 3 (821) is impossible. -/
theorem stage30₃_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₃ : Function.Injective block₃)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [821] := by
  intro i inside before
  obtain rfl : i = 821 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, -, -, -, -, stage0, heldC, rounds0C, sizeC, shape0C, -, -, chLt, extsCh, stageCh,
    -, -, -, -, -, -, -⟩ := rangeFits30_of₃ member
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
  have fails : (((holds pub (.stage 1 2 .ones ⟨(3 : Fin 7), s!"range.{0}.output", none⟩
      ⟨(3 : Fin 7), s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 821)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have tree := stage0_none_of_shape pub placedProof placedMsgs erased stage0 before fails
    (fun _ _ _ _ => some ()) [] (firstIn (lastState 3) ⟨(3 : Fin 7), s!"range.{0}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 821)
      (.turned ⟨(3 : Fin 7), "tau0", none⟩ (fold30 r 3).low) = cutPoint30 (lastState 3) r 3 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  rw [rounds0, ← childEq, pointEq] at tree
  have sized : (recordedIn (lastState 3) ⟨(3 : Fin 7), "tau0", none⟩).size = (fold30 r 3).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped
  exact stage30₃_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₃ long wired answered summed accepts sized shaped.2
    (stageOut_none_of_tree tree) (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
    (ran_of_le (by omega) before)

/-- When the product stage of level 4 fails on the values of its last state, a run with no stop up
to and with the read of the claims of its children (1081) is impossible. -/
theorem stage30₄_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₄ : Function.Injective block₄)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 4) ⟨(4 : Fin 7), "tau0", none⟩).size = (fold30 r 4).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 4) ⟨(4 : Fin 7), s!"range.{0}", none⟩ (fold30 r 4).vars,
      x.1.length = 4)
    (fails : stageOut (productFrom (lastState 4) (4 : Fin 7) (fold30 r 4).vars (4, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 4) r 4) Ext.zero = none)
    (ran : ranTo (first30 4 + ((fold30 r 4).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1081 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, listedCh, writerCh, -, -, -, -, -, -, -, -, inside,
    -⟩ := rangeFits30_of₄ member
  obtain ⟨-, -, -, low, vars, batch, -, arities, -, eucl, -⟩ :=
    layout30_trace member (L := Key30.level₄) List.mem_cons_self (layout30_fold r zMax rice 4)
  have plain : (fold30 r 4).euclidean = false := eucl.trans (by decide)
  have runs : ((fourth).check (point.wire 319)
      (challengeTrace pub placedProof placedMsgs 4 Key30.level₄) 0).Runs
      (rangeCut30 E (lastState 4) r 4) none := by
    rw [← List.append_nil (rangeCut30 E (lastState 4) r 4)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact rangeCut30_stage_runs E stages1 (stages1.symm.trans arities) sized lengths fails _ _ _ _
      (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 4) r 4 plain
  have facts := cutA_facts E (s := lastState 4) (r := r) (ℓ := 4)
    (listFn (1 * 4) ((recordedIn (lastState 4) ⟨(4 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 4) → E) (D := 4)
    (length_roundsFrom (lastState 4) ⟨(4 : Fin 7), s!"range.{0}", none⟩ (fold30 r 4).vars)
  rw [← rangeCut30_stage E stages1 fails] at facts
  have checked := sendsChecked30_of member 4
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedCh
    (List.all_eq_true.mp checked.2 _ listedCh) (by rw [writerCh]; exact through)
  exact none30₄ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₄ long wired answered summed accepts runs cutEq facts.1 (by omega)
    ran facts.2 (back _ 0 rfl rfl (by omega))

/-- When the product stage of level 4 holds and the range proof of the code has no result on the
values of its last state, a run with no stop up to and with the read of `range.image` (1141) is
impossible. -/
theorem leaf30₄_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₄ : Function.Injective block₄)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn (lastState 4) ⟨(4 : Fin 7), "tau0", none⟩).size = (fold30 r 4).vars)
    (lengths : ∀ x ∈ roundsFrom (lastState 4) ⟨(4 : Fin 7), s!"range.{0}", none⟩ (fold30 r 4).vars,
      x.1.length = 4)
    (lengthsL : ∀ x ∈ roundsFrom (lastState 4) ⟨(4 : Fin 7), "range.leaf", none⟩ (fold30 r 4).vars,
      x.1.length = rangeLeaf Key30.level₄.shape.certifiedBase)
    {ended : Ended} (passes : stageOut (productFrom (lastState 4) (4 : Fin 7) (fold30 r 4).vars
      (4, 0)) 1 (fun _ => Ext.one) (cutPoint30 (lastState 4) r 4) Ext.zero = some ended)
    (ranR : rangeRun Key30.level₄.shape.certifiedBase
      [productFrom (lastState 4) (4 : Fin 7) (fold30 r 4).vars (4, 0)]
      (roundsFrom (lastState 4) ⟨(4 : Fin 7), "range.leaf", none⟩ (fold30 r 4).vars)
      (firstIn (lastState 4) ⟨(4 : Fin 7), "range.image", none⟩) (cutPoint30 (lastState 4) r 4) =
        none)
    (ran : ranTo (first30 4 + ((fold30 r 4).vars + (fold30 r 4).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1141 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨stages1, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, listedIm, writerIm, -, -, -, inside,
    -⟩ := rangeFits30_of₄ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, -, eucl, -⟩ :=
    layout30_trace member (L := Key30.level₄) List.mem_cons_self (layout30_fold r zMax rice 4)
  have plain : (fold30 r 4).euclidean = false := eucl.trans (by decide)
  have runs : ((fourth).check (point.wire 319)
      (challengeTrace pub placedProof placedMsgs 4 Key30.level₄) 0).Runs
      (rangeCut30 E (lastState 4) r 4) none := by
    rw [← List.append_nil (rangeCut30 E (lastState 4) r 4)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact rangeCut30_runs E stages1 based (stages1.symm.trans arities) sized lengths lengthsL ranR
      _ _ _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := rangeCut30_prefix E pub (lastState 4) r 4 plain
  have facts := cutB_facts E (s := lastState 4) (r := r) (ℓ := 4)
    (listFn (1 * 4) ((recordedIn (lastState 4) ⟨(4 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 4) → E)
    ((firstIn (lastState 4) ⟨(4 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    ((firstIn (lastState 4) ⟨(4 : Fin 7), "range.image", none⟩).into : E) (D := 4)
    (D' := rangeLeaf (2 ^ (fold30 r 4).logBasis))
    (length_roundsFrom (lastState 4) ⟨(4 : Fin 7), s!"range.{0}", none⟩ (fold30 r 4).vars)
    (length_roundsFrom (lastState 4) ⟨(4 : Fin 7), "range.leaf", none⟩ (fold30 r 4).vars)
  rw [← rangeCut30_leaf E stages1 passes] at facts
  have checked := sendsChecked30_of member 4
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedIm
    (List.all_eq_true.mp checked.2 _ listedIm) (by rw [writerIm]; exact through)
  exact none30₄ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₄ long wired answered summed accepts runs cutEq facts.1 inside ran
    facts.2 (back _ 0 rfl rfl (by omega))

/-- A first stop at the check `range.leaf.end` of level 4 (1142) is impossible. -/
theorem range30₄_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₄ : Function.Injective block₄)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1142] := by
  intro i inside before
  obtain rfl : i = 1142 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  obtain ⟨stages1, checkAt, shapeAt, heldR, rounds0R, roundsLR, -, -, -, -, -, -, -, chLt, extsCh,
    stageCh, -, -, imLt, extsIm, stageIm, -, -⟩ := rangeFits30_of₄ member
  obtain ⟨-, -, based, -, -, -, -, arities, leafEq, eucl, -⟩ :=
    layout30_trace member (L := Key30.level₄) List.mem_cons_self (layout30_fold r zMax rice 4)
  have plain : (fold30 r 4).euclidean = false := eucl.trans (by decide)
  cases skAt : (skeleton (layout30 r 0 0))[1142]? with
  | none =>
      rw [skAt] at checkAt
      cases checkAt
  | some skOp =>
  rw [skAt] at checkAt
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 4) checkAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 1142) (4 : Fin 7) (fold30 r 4) = true := by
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
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 1142) (4 : Fin 7)
      (fold30 r 4) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 4) shape
    (aligned_take placedMsgs _ 1142 _ (decode_aligned decoded)) before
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
  have products := productsIn_one (a := 4) rounds0 childEq.symm batchEq.symm
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 1142)
      (.turned ⟨(4 : Fin 7), "tau0", none⟩ (fold30 r 4).low) = cutPoint30 (lastState 4) r 4 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have imageFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 1142)
      ⟨(4 : Fin 7), "range.image", none⟩ =
        firstIn (lastState 4) ⟨(4 : Fin 7), "range.image", none⟩ := by
    unfold firstIn
    rw [imageEq]
  rw [stages1, products, roundsL, imageFirst, pointEq, based] at none_
  have sized : (recordedIn (lastState 4) ⟨(4 : Fin 7), "tau0", none⟩).size = (fold30 r 4).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages1, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengthsL : ∀ x ∈ roundsFrom (lastState 4) ⟨(4 : Fin 7), "range.leaf", none⟩
      (fold30 r 4).vars, x.1.length = rangeLeaf Key30.level₄.shape.certifiedBase :=
    fun x member => ((st.leaf plain).2 x (by rw [roundsL]; exact member)).trans leafEq
  cases out : stageOut (productFrom (lastState 4) (4 : Fin 7) (fold30 r 4).vars (4, 0)) 1
      (fun _ => Ext.one) (cutPoint30 (lastState 4) r 4) Ext.zero with
  | none =>
      exact stage30₄_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₄ long wired answered summed accepts sized
        lengths out (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
        (ran_of_le (by omega) before)
  | some ended =>
      exact leaf30₄_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₄ long wired answered summed accepts sized
        lengths lengthsL out none_ (ranTo_of_exts layout scripted extsIm stageIm (by omega) before)
        (ran_of_le (by omega) before)

/-- A first stop at the check `range.0.end` of level 4 (1082) is impossible. -/
theorem stage30₄_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₄ : Function.Injective block₄)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1082] := by
  intro i inside before
  obtain rfl : i = 1082 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, -, -, -, -, stage0, heldC, rounds0C, sizeC, shape0C, -, -, chLt, extsCh, stageCh,
    -, -, -, -, -, -, -⟩ := rangeFits30_of₄ member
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
  have fails : (((holds pub (.stage 1 4 .ones ⟨(4 : Fin 7), s!"range.{0}.output", none⟩
      ⟨(4 : Fin 7), s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 1082)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have tree := stage0_none_of_shape pub placedProof placedMsgs erased stage0 before fails
    (fun _ _ _ _ => some ()) [] (firstIn (lastState 4) ⟨(4 : Fin 7), s!"range.{0}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 1082)
      (.turned ⟨(4 : Fin 7), "tau0", none⟩ (fold30 r 4).low) = cutPoint30 (lastState 4) r 4 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  rw [rounds0, ← childEq, pointEq] at tree
  have sized : (recordedIn (lastState 4) ⟨(4 : Fin 7), "tau0", none⟩).size = (fold30 r 4).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped
  exact stage30₄_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₄ long wired answered summed accepts sized shaped.2
    (stageOut_none_of_tree tree) (ranTo_of_exts layout scripted extsCh stageCh (by omega) before)
    (ran_of_le (by omega) before)

end Levels

end NightstreamFPrime.Spec.Compression.Akita.Replay
