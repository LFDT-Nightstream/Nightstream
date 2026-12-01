import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30NormFits

/-! A first stop at the checks `range.0.end` (1331), `range.1.end` (1388), `norm.integer` (1449) and
`norm.end` (1450) of the range proof of level 5 of the replay of the bytes of given wire messages
of a row of `key30.aks` is impossible (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`,
`stages/stage1.rs` and `verify_physical_l2_norm`; ePrint 2026/1983, revision of 2026-11-23,
Figure 6, Section 6.3 and Section 7.3).

- `none30₅`: the form of `none30₁` for level 5 of a variable tower `o` with `o = tower30 …`.
- `stageZero30₅_none`, `stageOne30₅_none`, `energy30₅_none`, `normEnd30₅_none`: the cut
  `normCut30` of level 5 when its first product stage fails, when its second product stage fails,
  when `E_resp` is above the cap, and when the end of the norm stage fails. The checks of the level
  run on it to `none`, so each case is impossible.
- `stageZero30₅_passes`, `stageOne30₅_passes`, `energy30₅_passes`, `norm30₅_passes`: the steps of
  the four checks pass after a run with no stop before them. The code checks `E_resp` at 1449,
  after the norm stage; the game checks it before `ζ`, so a stop at 1449 is the cut that ends with
  `E_resp`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Paths

variable {K : Type} [Field K] (φ : Ext → K)

/-- The path of the norm stage when `E_resp` is above the cap: the claim `E_resp` only. -/
theorem normPath_unfit {leaf limit energy : ℕ} (unfit : ¬ energy ≤ limit) (merge : Ext)
    (rounds : List (List Ext × Ext)) (virtual image claim : Ext) :
    normPath φ leaf limit energy merge rounds virtual image claim = [Move.recv energy] := by
  unfold normPath
  rw [ite_eq_right unfit]

/-- The path of the norm stage when `E_resp` is at most the cap. -/
theorem normPath_fit {leaf limit energy : ℕ} (fits : energy ≤ limit) (merge : Ext)
    (rounds : List (List Ext × Ext)) (virtual image claim : Ext) :
    normPath φ leaf limit energy merge rounds virtual image claim =
      Move.recv energy :: Move.draw (φ merge) ::
        (plainPath φ leaf (claim + merge * Ext.ofBase (Fq.ofNat energy)) rounds ++
          [Move.recv (φ virtual, φ image)]) := by
  unfold normPath
  rw [ite_eq_left fits]

end Paths

section Level5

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

local notation "code₅" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₅.shape.innerDegree))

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

local notation "fifth" =>
  Tier.tensored (Extract.committedTraceSq (fold := Key30.level₅.fold) o.key₅ o.openKey₅ o.claim₅
    Key30.level₅.vars (And.left (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))
    Key30.level₅.batch
    (And.left (And.right (Key30.tails_sized Key30.level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    Extract.Page.read 53 (Common.Squared.operator (Key30.norm₅ r))
    (Common.Squared.limit (Key30.norm₅ r)) (Tier.finish fourth)) Key30.level₅.tail

local notation "lastState" =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r 5)

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted fit

/-- The form of `none30₁` for level 5, with the plain rounds of level 5 up to the stage of the
cut. -/
theorem none30₅
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub lastState r 5)
    (counted : Extract.countDraws run = n + 1) (inside : first30 5 + n < 492)
    (ran : ranTo (first30 5 + n))
    (summed : Summed30At pub placedProof placedMsgs wires (first30 5 + n) 5)
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 5 + n + 1)) 0 = m) : False := by
  have firstEq : first30 5 = 399 := rfl
  have same : Extract.Same n run (pathAt30 E pub lastState r 5) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 5 + n - 399 = n := by omega
  have upto := showsUpto30₅ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₅ long (k := first30 5 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 5 summed (by omega) j le i M' m' at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, -, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := fifth)
    (c := challengeTrace pub placedProof placedMsgs 5 Key30.level₅)
    (path := pathAt30 E pub lastState r 5) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub lastState r 5))[n]? = some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 5) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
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
  obtain ⟨-, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', op', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- When the first product stage of level 5 fails on the values of its last state, a run with no
stop up to and with the read of the claims of its children (1330) is impossible. -/
theorem stageZero30₅_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : Summed30At pub placedProof placedMsgs wires
      (first30 5 + ((fold30 r 5).vars + 2)) 5)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = none)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1330 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨listed, writer, -⟩, -, ⟨-, -, -, -, -, -, -, -, inside, -⟩⟩ :=
    normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage0_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths fails _ _ _ _ _ (by exact vars.symm) (by exact batch.symm)
      (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutA_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
  rw [← normCut30_stage0 E stages2 fails] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact none30₅ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₅ long wired answered accepts runs cutEq facts.1 (by omega) ran
    summed facts.2 (back _ 0 rfl rfl (by omega))

/-- When the first product stage of level 5 holds and the second fails on the values of its last
state, a run with no stop up to and with the read of the claims of the children of the second
stage (1387) is impossible. -/
theorem stageOne30₅_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : Summed30At pub placedProof placedMsgs wires
      (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)) 5)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
      x.1.length = 4)
    {ended : Ended} (passes : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended)
    (fails : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = none)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1387 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨-, -, -, -, listed, writer, -⟩, -, ⟨-, -, -, -, -, -, -, -, inside,
    -⟩⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage1_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths lengths' passes fails _ _ _ _ _ (by exact vars.symm)
      (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutB_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2 * 4) → E) (D := 2) (D' := 4)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
  rw [← normCut30_stage1 E stages2 passes fails] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact none30₅ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₅ long wired answered accepts runs cutEq facts.1 (by omega) ran
    summed facts.2 (back _ 0 rfl rfl (by omega))

/-- When both product stages of level 5 hold and `E_resp` is above the cap on the values of its
last state, a run with no stop up to and with the read of `E_resp` (1391) is impossible. -/
theorem energy30₅_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : Summed30At pub placedProof placedMsgs wires
      (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 4)) 5)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
      x.1.length = 4)
    (lengthsN : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars,
      x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1)
    {ended ended' : Ended}
    (passes : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended)
    (passes' : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = some ended')
    (unfit : ¬ ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 4)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1391 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, -, ⟨listed, writer, -⟩, ⟨-, -, -, -, -, -, -, -, inside, -⟩⟩ :=
    normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have unfits : energyFits (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD
      0) (Common.Squared.limit (Key30.norm₅ r)) = false := by
    rw [← limitEq]
    cases fits : energyFits (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq",
      none⟩).getD 0) (fold30 r 5).limit with
    | false => rfl
    | true => exact absurd ((energyFits_iff small).mp fits) unfit
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_runs E stages2 based (stages2.symm.trans arities) positive limitEq
      (limitEq ▸ small) sized lengths lengths' lengthsN (treeRun_normRun_none unfits _ _ _ _ _ _ _ _
        _) _ _ _ _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have shape := normCut30_norm E stages2 passes passes'
  rw [normPath_unfit (Ext.into (E := E)) unfit] at shape
  have facts := cutE_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (D := 2) (D' := 4)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
  rw [← shape] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact none30₅ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₅ long wired answered accepts runs cutEq facts.1 (by omega) ran
    summed facts.2 (back _ 0 rfl rfl (by omega))

/-- When both product stages of level 5 hold, `E_resp` is at most the cap and the norm stage of
the code has no result on the values of its last state, a run with no stop up to and with the
read of `s_claim` (1448) is impossible. -/
theorem normEnd30₅_none
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars,
      x.1.length = 4)
    (lengthsN : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars,
      x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1)
    {ended ended' : Ended}
    (passes : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = some ended)
    (passes' : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) = some ended')
    (fits : ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit)
    (ranN : treeRun (normRun (rangeLeaf Key30.level₅.shape.certifiedBase)
      (Common.Squared.limit (Key30.norm₅ r))
      (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0)
      (firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩)
      (roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars)
      (firstIn lastState ⟨(5 : Fin 7), "norm.virtual_evaluations", none⟩)
      (firstIn lastState ⟨(5 : Fin 7), "range.image", none⟩))
      [productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0),
        productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1)] 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero = none)
    (ran : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + (fold30 r 5).vars + 5)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1448 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, -, ⟨-, -, listedV, writerV, -, -, listedI, writerI⟩,
    ⟨-, -, -, -, -, -, -, -, inside, -⟩⟩ := normFits30_of₅ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  have runs : ((fifth).check (point.wire 398)
      (challengeTrace pub placedProof placedMsgs 5 Key30.level₅) 0).Runs
      (normCut30 E lastState r 5) none := by
    rw [← List.append_nil (normCut30 E lastState r 5)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_runs E stages2 based (stages2.symm.trans arities) positive limitEq
      (limitEq ▸ small) sized lengths lengths' lengthsN ranN _ _ _ _ _ (by exact vars.symm)
      (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 5 euclidean
    (leafEq.trans (by rw [based]))
  have shape := normCut30_norm E stages2 passes passes'
  rw [normPath_fit (Ext.into (E := E)) fits] at shape
  have facts := cutN_facts E (s := lastState) (r := r) (ℓ := 5)
    (listFn (1 * 2) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0)
    ((firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩).into : E)
    (((firstIn lastState ⟨(5 : Fin 7), "norm.virtual_evaluations", none⟩).into : E),
      ((firstIn lastState ⟨(5 : Fin 7), "range.image", none⟩).into : E))
    (D := 2) (D' := 4) (d := rangeLeaf (2 ^ (fold30 r 5).logBasis))
    (batched (1 * 2 * 4) (recordedIn lastState ⟨(5 : Fin 7), s!"range.{1}.children", none⟩).toList
        (firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩) +
      firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩ *
        Ext.ofBase (Fq.ofNat (((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq",
          none⟩).getD 0)))
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{0}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), s!"range.{1}", none⟩ (fold30 r 5).vars)
    (length_roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 5).vars)
  rw [← shape] at facts
  have checked := sendsChecked30_of member 5
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have backV := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedV
    (List.all_eq_true.mp checked.2 _ listedV) (by rw [writerV]; exact ran_of_le (by omega) through)
  have backI := back30At layout scripted fit (K := 587) (wire := point.wire) wired listedI
    (List.all_eq_true.mp checked.2 _ listedI) (by rw [writerI]; exact through)
  exact none30₅ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL o
    shared tower slots injective₅ long wired answered accepts runs cutEq facts.1 inside ran
    (summed _ ran 5 (by omega)) facts.2
    (Prod.ext (backV _ 0 rfl rfl (by omega)) (backI _ 0 rfl rfl (by omega)))

/-- A first stop at the check `range.0.end` of level 5 (1331) is impossible. -/
theorem stageZero30₅_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1331] := by
  intro i inside before
  obtain rfl : i = 1331 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, ⟨stage0, -, heldC, rounds0C, sizeC, shape0C, -⟩, ⟨-, -, extsCh, stageCh, -⟩, -, -⟩ :=
    normFits30_of₅ member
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
  have fails : (((holds pub (.stage 1 2 .ones ⟨(5 : Fin 7), s!"range.{0}.output", none⟩
      ⟨(5 : Fin 7), s!"range.{0}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 1331)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have childEq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have tree := stage0_none_of_shape pub placedProof placedMsgs erased stage0 before fails
    (fun _ _ _ _ => some ()) [] (firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 1331)
      (.turned ⟨(5 : Fin 7), "tau0", none⟩ (fold30 r 5).low) = cutPoint30 lastState r 5 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  rw [rounds0, ← childEq, pointEq] at tree
  have sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped
  have ran : ranTo (first30 5 + ((fold30 r 5).vars + 2)) :=
    ranTo_of_exts layout scripted extsCh stageCh (by omega) before
  exact stageZero30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₅ long wired answered (summed _ ran 5 (by omega))
    accepts sized shaped.2 (stageOut_none_of_tree tree) ran (ran_of_le (by omega) before)

/-- A first stop at the check `range.1.end` of level 5 (1388) is impossible. -/
theorem stageOne30₅_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1388] := by
  intro i inside before
  obtain rfl : i = 1388 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨-, -, ⟨stage0, stage1, -, -, -, -, heldC, rounds0C, rounds1C, sizeC, shape0C, shape1C⟩,
    ⟨-, -, exts0, stageCh0, -, -, exts1, stageCh1⟩, -, -⟩ := normFits30_of₅ member
  have stage1' := stage1
  unfold stage1At at stage1'
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at stage1'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨-, -⟩, checkAt⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩ :=
    stage1'
  obtain ⟨opC, opC', isC, atC, sameC⟩ := erased_at erased checkAt
  obtain ⟨keyC, hC⟩ := isCheck1_sound isC
  rw [hC] at sameC
  rw [Op.erase_check sameC] at atC
  rw [atC] at at_
  cases at_
  by_contra notOk
  rw [step_check_iff] at notOk
  have fails : (((holds pub (.stage 2 4 (.powers ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩)
      ⟨(5 : Fin 7), s!"range.{1}.output", none⟩ ⟨(5 : Fin 7), s!"range.{1}.children", none⟩)).run).run
        (stateBefore pub placedProof placedMsgs pub.ops 1388)).1 = .ok false := by
    rw [run_holds_stage] at notOk ⊢
    simpa using notOk
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldC
  have tau0Eq := (kept _ List.mem_cons_self).1
  have child0Eq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batch0Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have child1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0C before
  have rounds1 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds1C before
  have tree := stage1_none_of_shape pub placedProof placedMsgs erased (decode_aligned decoded) stage0
    stage1 before fails (fun _ _ _ _ => some ()) []
    (firstIn lastState ⟨(5 : Fin 7), s!"range.{1}.batch", none⟩)
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 1388)
      (.turned ⟨(5 : Fin 7), "tau0", none⟩ (fold30 r 5).low) = cutPoint30 lastState r 5 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have batch0First : firstIn (stateBefore pub placedProof placedMsgs pub.ops 1388)
      ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩ =
        firstIn lastState ⟨(5 : Fin 7), s!"range.{0}.batch", none⟩ := by
    unfold firstIn
    rw [batch0Eq]
  rw [rounds0, rounds1, ← child0Eq, ← child1Eq, batch0First, pointEq] at tree
  have sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars := by
    rw [tau0Eq]
    exact size_at_state pub placedProof placedMsgs erased sizeC before
  have shaped0 := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape0C
    before
  rw [rounds0] at shaped0
  have shaped1 := rounds_at_state pub placedProof placedMsgs erased (decode_aligned decoded) shape1C
    before
  rw [rounds1] at shaped1
  have ran0 : ranTo (first30 5 + ((fold30 r 5).vars + 2)) :=
    ranTo_of_exts layout scripted exts0 stageCh0 (by omega) before
  have ran1 : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)) :=
    ranTo_of_exts layout scripted exts1 stageCh1 (by omega) before
  rcases stageOut_none_of_tree₂ tree with fails0 | ⟨ended, passes0, fails1⟩
  · exact stageZero30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₅ long wired answered
      (summed _ ran0 5 (by omega)) accepts sized shaped0.2 fails0 ran0 (ran_of_le (by omega) before)
  · exact stageOne30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₅ long wired answered
      (summed _ ran1 5 (by omega)) accepts sized shaped0.2 shaped1.2 passes0 fails1 ran1
      (ran_of_le (by omega) before)

/-- A first stop at the check `norm.integer` of level 5 (1449) is impossible: at a reject, `E_resp`
is above the cap on the last state of level 5, so the norm stage of the code has no result; the
product stages fail or hold, and each case is impossible. -/
theorem energy30₅_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1449] := by
  intro i inside before
  obtain rfl : i = 1449 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨⟨stages2, -⟩, ⟨energyAt, shapeEn, heldEn, rounds0En, rounds1En, roundsNEn⟩, -,
    ⟨-, -, exts0, stageCh0, -, -, exts1, stageCh1⟩, ⟨-, -, -, -, extsV, stageV, -, -⟩, -⟩ :=
    normFits30_of₅ member
  obtain ⟨-, -, -, -, -, -, -, -, leafEq, eucl, small, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  cases skAt : (skeleton (layout30 r 0 0))[1449]? with
  | none =>
      rw [skAt] at energyAt
      cases energyAt
  | some skOp =>
  rw [skAt] at energyAt
  obtain ⟨key, rfl⟩ := isEnergyAt_sound energyAt
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  by_contra notOk
  rw [step_check_iff] at notOk
  have unfitSc : energyFits (((stateBefore pub placedProof placedMsgs pub.ops 1449).integers.get?
      ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (fold30 r 5).limit = false := by
    cases fits : energyFits (((stateBefore pub placedProof placedMsgs pub.ops 1449).integers.get?
      ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (fold30 r 5).limit with
    | false => rfl
    | true =>
        refine absurd ?_ notOk
        change (Except.ok (energyFits (((stateBefore pub placedProof placedMsgs pub.ops 1449).integers.get?
          ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (fold30 r 5).limit) :
            Except Stop Bool) = .ok true
        rw [fits]
  have shape : rangeShape (pub.ops.zipIdx.toList.take 1449) (5 : Fin 7) (fold30 r 5) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeEn
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 1449) (5 : Fin 7)
      (fold30 r 5) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 5) shape
    (aligned_take placedMsgs _ 1449 _ (decode_aligned decoded)) before
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldEn
  have tau0Eq := (kept _ List.mem_cons_self).1
  have child0Eq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batch0Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have child1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have batch1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1
  have energyEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      List.mem_cons_self)))))).2.2
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0En before
  have rounds1 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds1En before
  have roundsN := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsNEn before
  have products := productsIn_two (a := 2) (a' := 4) rounds0 child0Eq.symm batch0Eq.symm rounds1
    child1Eq.symm batch1Eq.symm
  have sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages2, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengths' := (stagesSt _ (List.mem_cons_of_mem _ List.mem_cons_self)).2
  have lengthsN : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩
      (fold30 r 5).vars, x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1 :=
    fun x member => by
      rw [← leafEq]
      exact (st.norm euclidean).2 x (by rw [roundsN]; exact member)
  have unfit : ¬ ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit := by
    rw [energyEq]
    intro le
    rw [(energyFits_iff small).mpr le] at unfitSc
    cases unfitSc
  have ran0 : ranTo (first30 5 + ((fold30 r 5).vars + 2)) :=
    ranTo_of_exts layout scripted exts0 stageCh0 (by omega) before
  have ran1 : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)) :=
    ranTo_of_exts layout scripted exts1 stageCh1 (by omega) before
  have ranE : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 4)) :=
    ranTo_mono pub placedProof placedMsgs (by omega)
      (ranTo_of_exts layout scripted extsV stageV (by omega) before)
  cases out0 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero with
  | none =>
      exact stageZero30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long wired answered
        (summed _ ran0 5 (by omega)) accepts sized lengths out0 ran0 (ran_of_le (by omega) before)
  | some ended =>
  cases out1 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) with
  | none =>
      exact stageOne30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long wired answered
        (summed _ ran1 5 (by omega)) accepts sized lengths lengths' out0 out1 ran1
        (ran_of_le (by omega) before)
  | some ended' =>
      exact energy30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long wired answered
        (summed _ ranE 5 (by omega)) accepts sized lengths lengths' lengthsN out0 out1 unfit ranE
        (ran_of_le (by omega) before)

/-- A first stop at the check `norm.end` of level 5 (1450) is impossible: at a reject, the norm
stage of the code has no result on the values of the last state of level 5; the product stages
fail or hold, `E_resp` is above or at most the cap, and each case is impossible. -/
theorem norm30₅_passes
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₅ : Function.Injective block₅)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : o.accepts shared Extract.Page.read point) :
    StepsPass30 pub placedProof placedMsgs [1450] := by
  intro i inside before
  obtain rfl : i = 1450 := List.mem_singleton.mp inside
  intro op at_
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨⟨stages2, checkR, shapeR, heldR, rounds0R, rounds1R, roundsNR⟩, -, -,
    ⟨-, -, exts0, stageCh0, -, -, exts1, stageCh1⟩, ⟨-, -, -, -, extsV, stageV, -, -⟩, -⟩ :=
    normFits30_of₅ member
  obtain ⟨-, -, -, -, -, -, -, -, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₅) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 5)
  have euclidean : (fold30 r 5).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).1
  cases skAt : (skeleton (layout30 r 0 0))[1450]? with
  | none =>
      rw [skAt] at checkR
      cases checkR
  | some skOp =>
  rw [skAt] at checkR
  obtain ⟨key, rfl⟩ := isRangeCheck_sound (F := fold30 r 5) checkR
  have opAt := erased_check erased skAt
  rw [opAt] at at_
  cases at_
  have shape : rangeShape (pub.ops.zipIdx.toList.take 1450) (5 : Fin 7) (fold30 r 5) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeR
  obtain ⟨stepEq, -⟩ := norm_game_at pub placedProof (degree2_extHom (E := E))
    (fun a b => same_degree2 (E := E) a b) (ofNat_into (E := E)) decoded before shape rfl
    euclidean (by rw [leafEq]; exact positive) small key (fun _ _ => 0) (fun _ => False) 0
  rw [stepEq]
  split
  · rfl
  rename_i failed
  exfalso
  have none_ := Option.not_isSome_iff_eq_none.mp failed
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 1450) (5 : Fin 7)
      (fold30 r 5) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 5) shape
    (aligned_take placedMsgs _ 1450 _ (decode_aligned decoded)) before
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldR
  have tau0Eq := (kept _ List.mem_cons_self).1
  have child0Eq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batch0Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have child1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have batch1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1
  have energyEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      List.mem_cons_self)))))).2.2
  have mergeEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_cons_of_mem _ List.mem_cons_self))))))).1
  have virtualEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)))))))).1
  have imageEq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        List.mem_cons_self))))))))).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0R before
  have rounds1 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds1R before
  have roundsN := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsNR before
  have products := productsIn_two (a := 2) (a' := 4) rounds0 child0Eq.symm batch0Eq.symm rounds1
    child1Eq.symm batch1Eq.symm
  have pointEq : pointIn (stateBefore pub placedProof placedMsgs pub.ops 1450)
      (.turned ⟨(5 : Fin 7), "tau0", none⟩ (fold30 r 5).low) = cutPoint30 lastState r 5 := by
    simp only [cutPoint30, pointIn, tau0Eq]
  have mergeFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 1450)
      ⟨(5 : Fin 7), "norm.merge", none⟩ = firstIn lastState ⟨(5 : Fin 7), "norm.merge", none⟩ := by
    unfold firstIn
    rw [mergeEq]
  have virtualFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 1450)
      ⟨(5 : Fin 7), "norm.virtual_evaluations", none⟩ =
        firstIn lastState ⟨(5 : Fin 7), "norm.virtual_evaluations", none⟩ := by
    unfold firstIn
    rw [virtualEq]
  have imageFirst : firstIn (stateBefore pub placedProof placedMsgs pub.ops 1450)
      ⟨(5 : Fin 7), "range.image", none⟩ = firstIn lastState ⟨(5 : Fin 7), "range.image", none⟩ := by
    unfold firstIn
    rw [imageEq]
  unfold normRunIn at none_
  rw [stages2, products, roundsN, mergeFirst, virtualFirst, imageFirst, pointEq, leafEq, limitEq,
    ← energyEq] at none_
  have sized : (recordedIn lastState ⟨(5 : Fin 7), "tau0", none⟩).size = (fold30 r 5).vars := by
    rw [tau0Eq]
    exact st.vars
  have stagesSt := st.stages
  rw [stages2, products] at stagesSt
  have lengths := (stagesSt _ List.mem_cons_self).2
  have lengths' := (stagesSt _ (List.mem_cons_of_mem _ List.mem_cons_self)).2
  have lengthsN : ∀ x ∈ roundsFrom lastState ⟨(5 : Fin 7), "norm.sumcheck", none⟩
      (fold30 r 5).vars, x.1.length = rangeLeaf Key30.level₅.shape.certifiedBase + 1 :=
    fun x member => by
      rw [← leafEq]
      exact (st.norm euclidean).2 x (by rw [roundsN]; exact member)
  have ran0 : ranTo (first30 5 + ((fold30 r 5).vars + 2)) :=
    ranTo_of_exts layout scripted exts0 stageCh0 (by omega) before
  have ran1 : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 3)) :=
    ranTo_of_exts layout scripted exts1 stageCh1 (by omega) before
  have ranE : ranTo (first30 5 + ((fold30 r 5).vars + (fold30 r 5).vars + 4)) :=
    ranTo_mono pub placedProof placedMsgs (by omega)
      (ranTo_of_exts layout scripted extsV stageV (by omega) before)
  cases out0 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 5) Ext.zero with
  | none =>
      exact stageZero30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long wired answered
        (summed _ ran0 5 (by omega)) accepts sized lengths out0 ran0 (ran_of_le (by omega) before)
  | some ended =>
  cases out1 : stageOut (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (4, 1))
      (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
      (powExt (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).arity)
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).children
        (productFrom lastState (5 : Fin 7) (fold30 r 5).vars (2, 0)).gamma) with
  | none =>
      exact stageOne30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
        block₆ blockL o shared tower slots injective₅ long wired answered
        (summed _ ran1 5 (by omega)) accepts sized lengths lengths' out0 out1 ran1
        (ran_of_le (by omega) before)
  | some ended' =>
  by_cases fits : ((lastState).integers.get? ⟨(5 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 5).limit
  · exact normEnd30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₅ long wired answered summed accepts sized
      lengths lengths' lengthsN out0 out1 fits none_
      (ranTo_of_exts layout scripted extsV stageV (by omega) before) (ran_of_le (by omega) before)
  · exact energy30₅_none member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₅ long wired answered
      (summed _ ranE 5 (by omega)) accepts sized lengths lengths' lengthsN out0 out1 fits ranE
      (ran_of_le (by omega) before)

end Level5

end NightstreamFPrime.Spec.Compression.Akita.Replay
