import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed5
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Norm6

/-! The plain sum-check rounds of level 6 of a row of `key30.aks` on the bytes of given wire
messages, in the first-stop form: the forms of the level 5 lemmas of `Honest30Summed5.lean` for
level 6, the last fold, whose tensor reduction is the claim of the terminal (Akita revision
`d50f700`, `verify_fold` of `fold/mod.rs`, `verify_physical_l2_norm` and the tensor reduction of
`stages/tensor.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 6, Section 6.3 with (90),
Theorem 3.3 and Section 10.3).

- `early30₆_false`, `stageZero30₆_early`, `stageOne30₆_early`, `energy30₆_early`: the forms of
  `none30₆`, `stageZero30₆_none`, `stageOne30₆_none` and `energy30₆_none` of
  `Honest30Norm6.lean` with no hypothesis `SummedBefore30`: their cuts end before the first plain
  round of level 6 (stage 533).
- `normFacts30₆`, `normReach30₆`: after a run with no stop before the check `norm.integer` of
  level 6 (1752), the counts of the rounds of its range proof on its last state, and its product
  stages hold and `E_resp` is at most the cap on these values.
- `guards30₆N`, `guards30₆F`: `Guards` of the checks of level 6 on `pathAt30` up to the stage `K`:
  for `K` up to 550 after a run with no stop before 1752, and for each `K` after a run with no
  stop before the `fused.end` of level 6 (1812).
- `normRounds30₆`: `Summed30At … K 6` for `K` from 533 to 549, at the rounds of the norm
  sum-check.
- `summed30₆`, `summed30₆_wires`: `Summed30At … k 6` from a run with no stop before `limitAt k`;
  `summed30₆_wires` has the form of the hypothesis `summed₆` of `summedBefore30_wires`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Level6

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

local notation "code₆" =>
  (CodeSlot.kept64 : CodeSlot E → Option (Rq Key30.level₆.shape.innerDegree))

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

local notation "inner₆" =>
  Extract.committedTraceSq (fold := Key30.level₆.fold) o.key₆ o.openKey₆ o.claim₆
    Key30.level₆.vars
    (And.left (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))))
    Key30.level₆.batch
    (And.left (And.right (Key30.tails_sized Key30.level₆
      (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ Extract.Page.read 53 Key30.norm₆.operator Key30.norm₆.limit
    (Tier.finish fifth)

local notation "sixth" => Tier.tensored inner₆ Key30.level₆.tail

local notation "lastState" =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r 6)

local notation "fusedState" => fused30 pub placedProof placedMsgs 6

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- `none30₆` for a cut whose last draw is before the first plain round of level 6 (533). -/
theorem early30₆_false
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    {run tail : List Move} {n : ℕ} {M : Type} [Nonempty M] {m : M}
    (runs : ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).Runs run none)
    (cutEq : run ++ tail = pathAt30 E pub lastState r 6)
    (counted : Extract.countDraws run = n + 1) (early : first30 6 + n < 533)
    (ran : ranTo (first30 6 + n))
    (lastMsg : Extract.segments run (n + 1) = [Move.recv m])
    (sentAt : Extract.Page.read.message M (point.wire (first30 6 + n + 1)) 0 = m) : False := by
  have firstEq : first30 6 = 493 := rfl
  have summedK : Summed30At pub placedProof placedMsgs wires (first30 6 + n) 6 :=
    summed30At_of_late fun k' i n' marked => by
      have := plain30_inB (bands30_of member).2.2.2 marked
      omega
  have same : Extract.Same n run (pathAt30 E pub lastState r 6) := by
    rw [← cutEq]
    exact (Extract.upto_append_of_lt run tail (by omega)).symm
  have sub : first30 6 + n - 493 = n := by omega
  have upto := showsUpto30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL o shared tower slots injective₆ long (k := first30 6 + n) (by omega) (by omega)
    (fun j _ => answered j (by omega)) ran
    (by rw [sub]; exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same)
    (fun j le i M' m' at_ nonempty => sent30 member layout scripted fit ran (wire := point.wire)
      (fun j' _ => wired j' (by omega)) 6 summedK (by omega) j le i M' m' at_ nonempty)
  rw [sub] at upto
  obtain ⟨-, -, -, -, -, ⟨start, -, finish, -⟩⟩ := numbers30 o shared
  have gameNone := Tier.game_of_extends (T := sixth)
    (c := challengeTrace pub placedProof placedMsgs 6 Key30.level₆)
    (path := pathAt30 E pub lastState r 6) (source := 0) (point := point) (n := n)
    (run := run) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runs) same (Nat.le_of_eq counted)
    (fun C c' at_ => ⟨by rw [start, finish]; omega, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub lastState r 6))[n]? = some (Move.draw c') := by
        rw [← cutEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, counted]; omega)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 6) (j := n) (by omega) (answered _ (by omega)) ran atEnd found finite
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
  obtain ⟨-, -, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- `stageZero30₆_none` with no hypothesis `SummedBefore30`. -/
theorem stageZero30₆_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(6 : Fin 7), "tau0", none⟩).size = (fold30 r 6).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars,
      x.1.length = 2)
    (fails : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 6) Ext.zero = none)
    (ran : ranTo (first30 6 + ((fold30 r 6).vars + 2)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1633 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨listed, writer, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  obtain ⟨-, -, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 6 = 493 := rfl
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).2
  have runs : ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).Runs
      (normCut30 E lastState r 6) none := by
    rw [← List.append_nil (normCut30 E lastState r 6)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage0_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths fails _ _ _ _ _ (by exact vars.symm) (by exact batch.symm)
      (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 6 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutA_facts E (s := lastState) (r := r) (ℓ := 6)
    (listFn (1 * 2) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E) (D := 2)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars)
  rw [← normCut30_stage0 E stages2 fails] at facts
  have checked := sendsChecked30_of member 6
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₆_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₆ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

/-- `stageOne30₆_none` with no hypothesis `SummedBefore30`. -/
theorem stageOne30₆_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(6 : Fin 7), "tau0", none⟩).size = (fold30 r 6).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars,
      x.1.length = 4)
    {ended : Ended} (passes : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 6) Ext.zero = some ended)
    (fails : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (4, 1))
      (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
      (powExt (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).children
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) = none)
    (ran : ranTo (first30 6 + ((fold30 r 6).vars + (fold30 r 6).vars + 3)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1690 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, ⟨-, -, -, -, listed, writer, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  obtain ⟨-, -, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 6 = 493 := rfl
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).2
  have runs : ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).Runs
      (normCut30 E lastState r 6) none := by
    rw [← List.append_nil (normCut30 E lastState r 6)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_stage1_runs E stages2 (stages2.symm.trans arities) positive
      (limitEq ▸ small) sized lengths lengths' passes fails _ _ _ _ _ (by exact vars.symm)
      (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 6 euclidean
    (leafEq.trans (by rw [based]))
  have facts := cutB_facts E (s := lastState) (r := r) (ℓ := 6)
    (listFn (1 * 2) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(6 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E) (D := 2) (D' := 4)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars)
  rw [← normCut30_stage1 E stages2 passes fails] at facts
  have checked := sendsChecked30_of member 6
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₆_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₆ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

/-- `energy30₆_none` with no hypothesis `SummedBefore30`. -/
theorem energy30₆_early
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (sized : (recordedIn lastState ⟨(6 : Fin 7), "tau0", none⟩).size = (fold30 r 6).vars)
    (lengths : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars,
      x.1.length = 2)
    (lengths' : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars,
      x.1.length = 4)
    (lengthsN : ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 6).vars,
      x.1.length = rangeLeaf Key30.level₆.shape.certifiedBase + 1)
    {ended ended' : Ended}
    (passes : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0))
      1 (fun _ => Ext.one) (cutPoint30 lastState r 6) Ext.zero = some ended)
    (passes' : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (4, 1))
      (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
      (powExt (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).children
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) = some ended')
    (unfit : ¬ ((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 6).limit)
    (ran : ranTo (first30 6 + ((fold30 r 6).vars + (fold30 r 6).vars + 4)))
    (through : Prod.fst (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (1694 + 1)) (channelStart pub)) = Except.ok ()) : False := by
  obtain ⟨⟨stages2, -⟩, -, -, -, ⟨listed, writer, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, based, low, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  obtain ⟨-, -, -, -, -, -, -, vars17, -⟩ := normWorks30_of member
  have firstEq : first30 6 = 493 := rfl
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).2
  have unfits : energyFits (((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq",
      none⟩).getD 0) Key30.norm₆.limit = false := by
    rw [← limitEq]
    cases fits : energyFits (((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq",
      none⟩).getD 0) (fold30 r 6).limit with
    | false => rfl
    | true => exact absurd ((energyFits_iff small).mp fits) unfit
  have runs : ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).Runs
      (normCut30 E lastState r 6) none := by
    rw [← List.append_nil (normCut30 E lastState r 6)]
    refine runs_bind (a := none) ?_ (by rfl)
    exact normCut30_runs E stages2 based (stages2.symm.trans arities) positive limitEq
      (limitEq ▸ small) sized lengths lengths' lengthsN (treeRun_normRun_none unfits _ _ _ _ _ _ _ _
        _) _ _ _ _ _ (by exact vars.symm) (by exact batch.symm) (by exact low.symm)
  obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 6 euclidean
    (leafEq.trans (by rw [based]))
  have shape := normCut30_norm E stages2 passes passes'
  rw [normPath_unfit (Ext.into (E := E)) unfit] at shape
  have facts := cutE_facts E (s := lastState) (r := r) (ℓ := 6)
    (listFn (1 * 2) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(6 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(6 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq", none⟩).getD 0) (D := 2)
    (D' := 4)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars)
  rw [← shape] at facts
  have checked := sendsChecked30_of member 6
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have back := back30At layout scripted fit (K := 587) (wire := point.wire) wired listed
    (List.all_eq_true.mp checked.2 _ listed) (by rw [writer]; exact through)
  exact early30₆_false member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL o shared tower slots injective₆ long wired answered accepts runs cutEq facts.1
    (by omega) ran facts.2 (back _ 0 rfl rfl (by omega))

omit [Fintype E] [DecidableEq E] [Fintype Coord] [DecidableEq Coord] in
/-- `normFacts30₅` for level 6: after a run with no stop before the check `norm.integer` of level
6 (1752), the counts of the range proof of level 6 on its last state. -/
theorem normFacts30₆
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1752)
      (channelStart pub)).1 = .ok ()) :
    (recordedIn lastState ⟨(6 : Fin 7), "tau0", none⟩).size = (fold30 r 6).vars ∧
      (∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars,
        x.1.length = 2) ∧
      (∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars,
        x.1.length = 4) ∧
      ∀ x ∈ roundsFrom lastState ⟨(6 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 6).vars,
        x.1.length = rangeLeaf Key30.level₆.shape.certifiedBase + 1 := by
  have erased := erased30 layout scripted
  have decoded := decode_encode_place (dataFit_bytesOf30 fit)
  obtain ⟨⟨stages2, -⟩, ⟨-, shapeEn, heldEn, rounds0En, rounds1En, roundsNEn⟩, -⟩ :=
    normFits30_of₆ member
  obtain ⟨-, -, -, -, -, -, -, -, leafEq, eucl, -⟩ :=
    layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have shape : rangeShape (pub.ops.zipIdx.toList.take 1752) (6 : Fin 7) (fold30 r 6) = true := by
    rw [← rangeShape_erase, take_erase erased]
    exact shapeEn
  have st : RangeState (stateBefore pub placedProof placedMsgs pub.ops 1752) (6 : Fin 7)
      (fold30 r 6) :=
    range_state pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (fold30 r 6) shape
    (aligned_take placedMsgs _ 1752 _ (decode_aligned decoded)) before
  have kept := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased heldEn
  have tau0Eq := (kept _ List.mem_cons_self).1
  have child0Eq := (kept _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have batch0Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1
  have child1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ List.mem_cons_self)))).1
  have batch1Eq := (kept _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
    (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1
  have rounds0 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds0En before
  have rounds1 := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    rounds1En before
  have roundsN := rounds_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    roundsNEn before
  have products := productsIn_two (a := 2) (a' := 4) rounds0 child0Eq.symm batch0Eq.symm rounds1
    child1Eq.symm batch1Eq.symm
  have stagesSt := st.stages
  rw [stages2, products] at stagesSt
  refine ⟨by rw [tau0Eq]; exact st.vars, (stagesSt _ List.mem_cons_self).2,
    (stagesSt _ (List.mem_cons_of_mem _ List.mem_cons_self)).2, fun x inside => ?_⟩
  rw [← leafEq]
  exact (st.norm euclidean).2 x (by rw [roundsN]; exact inside)

/-- `normReach30₅` for level 6: after a run with no stop before the check `norm.integer` of level
6 (1752), the product stages of level 6 hold on the values of its last state and `E_resp` is at
most the cap. -/
theorem normReach30₆
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1752)
      (channelStart pub)).1 = .ok ()) :
    ∃ ended ended', stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)) 1
        (fun _ => Ext.one) (cutPoint30 lastState r 6) Ext.zero = some ended ∧
      stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (4, 1))
        (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
        (powExt (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) ended.point
        (batched (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
          (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).children
          (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) = some ended' ∧
      ((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
        (fold30 r 6).limit := by
  obtain ⟨-, -, -, ⟨-, -, exts0, stageCh0, -, -, exts1, stageCh1⟩,
    ⟨-, -, -, -, extsV, stageV, -, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₆ member layout scripted fit before
  cases out0 : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)) 1
      (fun _ => Ext.one) (cutPoint30 lastState r 6) Ext.zero with
  | none =>
      exact (stageZero30₆_early member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL o shared tower slots injective₆ long wired answered accepts sized
        lengths out0 (ranTo_of_exts layout scripted exts0 stageCh0 (by omega) before)
        (ran_of_le (by omega) before)).elim
  | some ended =>
  cases out1 : stageOut (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (4, 1))
      (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
      (powExt (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) ended.point
      (batched (1 * (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).arity)
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).children
        (productFrom lastState (6 : Fin 7) (fold30 r 6).vars (2, 0)).gamma) with
  | none =>
      exact (stageOne30₆_early member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL o shared tower slots injective₆ long wired answered accepts sized
        lengths lengths' out0 out1 (ranTo_of_exts layout scripted exts1 stageCh1 (by omega) before)
        (ran_of_le (by omega) before)).elim
  | some ended' =>
  by_cases fits : ((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq", none⟩).getD 0 ≤
      (fold30 r 6).limit
  · exact ⟨ended, ended', rfl, out1, fits⟩
  · exact (energy30₆_early member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower slots injective₆ long wired answered accepts sized lengths
      lengths' lengthsN out0 out1 fits
      (ranTo_mono pub placedProof placedMsgs (by omega)
        (ranTo_of_exts layout scripted extsV stageV (by omega) before))
      (ran_of_le (by omega) before)).elim

omit [Fintype Coord] [DecidableEq Coord] in
/-- `guards30₅N` for level 6: `Guards` of the checks of level 6 on `pathAt30` of level 6 up to a
stage `K` at most 550, after a run with no stop before the check `norm.integer` of level 6
(1752). -/
theorem guards30₆N
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1752)
      (channelStart pub)).1 = .ok ()) {K : ℕ} (late : K ≤ 550) :
    Guards E (plain30 r 6) K ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0)
      (pathAt30 E pub lastState r 6) (first30 6) 0 := by
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, -, -, vars, batch, compressed, arities, leafEq, eucl, -, -, -, -, positive, -⟩ :=
    layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  obtain ⟨-, -, -, -, -, -, -, vars17, -, -, -, compressed6, -, leaf4⟩ := normWorks30_of member
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have bands := (bands30_of member).2.2.2
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₆ member layout scripted fit before
  rw [pathAt30_sq E pub lastState r 6 euclidean leafEq compressed]
  show Guards E (plain30 r 6) K (((inner₆).check (point.wire 492)
    (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).bind (tensorThen30 E r 6)) _ _ _
  refine foldCheckSq_guards _ _ _ _ _ _ _ (by exact vars.symm) (by exact batch.symm) _ _ _
    (cutStages30 lastState r 6) _ _ _ _ _ _ _ _ _ _ _ _ ?_ ?_ ?_ positive
    (length_roundsFrom _ _ _) ?_ lengthsN (tensorThen30 E r 6) rfl (k := 493) (kL := 532)
    (kV := 550) (kF := 552) ?_ ?_ ?_ ?_ ?_ ?_ fun lt => absurd lt (by omega)
  · rw [Array.length_toList]
    exact sized
  · rw [cutStages30_two stages2]
    exact stages2.symm.trans arities
  · rw [cutStages30_two stages2]
    intro S inside
    rcases List.mem_cons.mp inside with rfl | inside
    · exact ⟨length_roundsFrom _ _ _, lengths⟩
    · rw [List.mem_singleton] at inside
      subst inside
      exact ⟨length_roundsFrom _ _ _, lengths'⟩
  · intro empty
    have counted := length_roundsFrom lastState ⟨(6 : Fin 7), "norm.sumcheck", none⟩
      (fold30 r 6).vars
    rw [empty, vars17] at counted
    cases counted
  · rw [cutStages30_two stages2, vars17]
    rfl
  · rw [vars17]
  · rw [← compressed, compressed6]
    rfl
  · intro k' i n marked low high
    have := plain30_inB bands marked
    omega
  · intro k' i n marked low high
    have := plain30_inB bands marked
    rw [leaf4]
    omega
  · intro n marked
    have := plain30_inB bands marked
    omega

omit fit [Fintype Coord] [DecidableEq Coord] in
/-- `guards30₅F` for level 6: `Guards` of the checks of level 6 on `pathAt30` of level 6 up to
each stage `K`, after a run with no stop before the `fused.end` of level 6 (1812); the link needs
the step of the `tensor.end` of the claim of level 5 (1566). -/
theorem guards30₆F
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (claimed : (point.wire 492).data.claim₆ =
      traceClaimIn fusedState 5 Key30.level₆ Key30.quarters.2.2.1)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) (channelStart pub)).1 = .ok ())
    (K : ℕ)
    (lengths : first30 6 + foldDraws30.getD ((6 : Fin 7) : ℕ) 0 < K →
      ∀ x ∈ roundsFrom lastState ⟨((6 : Fin 7) : ℕ) + 1, "tensor.sumcheck", none⟩ (tail30 r 6),
        x.1.length = 2) :
    Guards E (plain30 r 6) K ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0)
      (pathAt30 E pub lastState r 6) (first30 6) 0 := by
  subst tower
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, -, low, vars, batch, compressed, arities, leafEq, eucl, small, -, -, -, positive,
    -⟩ := layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  obtain ⟨-, -, -, -, -, -, -, vars17, -, tail16, -, compressed6, -, leaf4⟩ :=
    normWorks30_of member
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have bands := (bands30_of member).2.2.2
  have first493 : first30 (6 : Fin 7) = 493 := rfl
  have draws76 : foldDraws30.getD ((6 : Fin 7) : ℕ) 0 = 76 := rfl
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, at5, at6⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at5 at6
  have tensorBefore : TensorFrame pub.ops 5 Key30.level₅.tail (fusedIndex pub.layout 5) 1566
      (fusedIndex pub.layout 6) := by
    rw [at5, at6]
    exact frames.tensor₆
  have levels := levels30_of member layout scripted
  have game₆ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) 6
      (fold30 r 6) = true := (levels 6).game
  have found : pub.setupFor (fold30 r 6).setupCount = some (setup30 r pub 6) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub placedProof placedMsgs tensorBefore.at_
    (by rw [at6]; decide) before
  have link := (key30_traceLink_before (E := E) pub placedProof member aligned
    (pair := List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 6) (by decide) (setup30 r pub 6)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_traceSq_before (E := E) member pub placedProof
    aligned (listed := List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 6)
    game₆ before rfl found (challengeTrace pub placedProof placedMsgs 6 Key30.level₆)
    (fun _ => rfl) 0
  have later : ∀ x, Guards E (plain30 r 6) K (tensorThen30 E r 6 x)
      ((after30 r 6).path E lastState 6) (552 + (fold30 r 6).vars) 1 := fun x =>
    guards_stage (by rw [first493, draws76, vars17])
      (tensorLater30 E member (ℓ := 6) (by decide) lastState (K := K) (by omega)
        (fun n marked => by
          have := plain30_inB bands marked
          omega)
        (fun k' i n marked low high => by
          have := plain30_inB bands marked
          omega)
        (fun n marked => by
          have := plain30_inB bands marked
          omega)
        lengths x)
  have guards := guards30_foldSq E member layout scripted (ℓ := 6) (K := K) before aligned
    euclidean leafEq low compressed stages2 arities positive small (by rw [vars17]; decide) _ _ _
    _ (by rfl) (by rfl) (by rfl) runs (tensorThen30 E r 6) rfl (kL := 532) (kV := 550) (kF := 552)
    (by rw [first493, vars17]) (by rw [vars17]) (by rw [← compressed, compressed6]; rfl)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [leaf4]
      omega)
    (fun n marked => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [vars17] at high
      omega)
    (fun n marked => by
      rw [vars17] at marked
      have := plain30_inB bands marked
      omega) later
  have before' : traceStatementFor (E := E) Key30.level₆.opening quarter (setup30 r pub 6)
      (traceValuesIn fusedState 6 (fold30 r 6)) (dataIn pub fusedState 6) .witness
      (rowsIn fusedState 6 (fold30 r 6)) (claimsIn fusedState 6 (fold30 r 6)) =
      ((point.wire 492).data.claim₆).statement
        (Key.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 6)) Key30.level₆.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batch
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).1
    (Key30.tails_sized Key30.level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..))).2.1,
    (fold30_limits member).2] at guards
  exact guards

/-- `normRounds30₅` for level 6: the plain rounds of level 6 up to a stage `K` from 533 to 549
(the rounds of the norm sum-check). -/
theorem normRounds30₆ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (accepts : o.accepts shared Extract.Page.read point) {K : ℕ} (ran : ranTo K)
    (low : 533 ≤ K) (high : K ≤ 549) : Summed30At pub placedProof placedMsgs wires K 6 := by
  have erased := erased30 layout scripted
  obtain ⟨-, -, -, works, -, -, -, vars17, -⟩ := normWorks30_of member
  have first493 : first30 (6 : Fin 7) = 493 := rfl
  have before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 1752)
      (channelStart pub)).1 = .ok () := by
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have lower := limitAt30_lower member erased (k := 533) (by decide)
    have mono := limitAt_mono pub.ops.toList low
    have key : ∀ i ∈ checks30 ++ [1877], 1691 < i → 1752 ≤ i := by decide +kernel
    exact key i mem (by omega)
  obtain ⟨⟨stages2, -⟩, -⟩ := normFits30_of₆ member
  obtain ⟨-, -, based, lowEq, vars, batch, -, arities, leafEq, eucl, small, -, -, -, positive,
    -⟩ := layout30_trace member (L := Key30.level₆)
      (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      (layout30_fold r zMax rice 6)
  have euclidean : (fold30 r 6).euclidean = true := eucl.trans (by decide)
  have limitEq := (fold30_limits member).2
  obtain ⟨ended, ended', out0, out1, fits⟩ := normReach30₆ member layout scripted fit block block₁
    block₂ block₃ block₄ block₅ block₆ blockL o shared tower slots injective₆ long wired answered
    accepts before
  obtain ⟨sized, lengths, lengths', lengthsN⟩ := normFacts30₆ member layout scripted fit before
  have shape := normCut30_norm E stages2 out0 out1
  rw [normPath_fit (Ext.into (E := E)) fits] at shape
  have facts := cutN_facts E (s := lastState) (r := r) (ℓ := 6)
    (listFn (1 * 2) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{0}.children", none⟩).toList.map
      (Ext.into (E := E))) : Fin (1 * 2) → E)
    ((firstIn lastState ⟨(6 : Fin 7), s!"range.{0}.batch", none⟩).into : E)
    (listFn (1 * 2 * 4) ((recordedIn lastState ⟨(6 : Fin 7), s!"range.{1}.children",
      none⟩).toList.map (Ext.into (E := E))) : Fin (1 * 2 * 4) → E)
    ((firstIn lastState ⟨(6 : Fin 7), s!"range.{1}.batch", none⟩).into : E)
    (((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq", none⟩).getD 0)
    ((firstIn lastState ⟨(6 : Fin 7), "norm.merge", none⟩).into : E)
    (((firstIn lastState ⟨(6 : Fin 7), "norm.virtual_evaluations", none⟩).into : E),
      ((firstIn lastState ⟨(6 : Fin 7), "range.image", none⟩).into : E))
    (D := 2) (D' := 4) (d := rangeLeaf (2 ^ (fold30 r 6).logBasis))
    (batched (1 * 2 * 4) (recordedIn lastState ⟨(6 : Fin 7), s!"range.{1}.children",
      none⟩).toList (firstIn lastState ⟨(6 : Fin 7), s!"range.{1}.batch", none⟩) +
      firstIn lastState ⟨(6 : Fin 7), "norm.merge", none⟩ *
        Ext.ofBase (Fq.ofNat (((lastState).integers.get? ⟨(6 : Fin 7), "norm.response_l2_sq",
          none⟩).getD 0)))
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{0}", none⟩ (fold30 r 6).vars)
    (length_roundsFrom lastState ⟨(6 : Fin 7), s!"range.{1}", none⟩ (fold30 r 6).vars)
    (length_roundsFrom lastState ⟨(6 : Fin 7), "norm.sumcheck", none⟩ (fold30 r 6).vars)
  rw [← shape] at facts
  have follows : Extract.Follows ((sixth).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0)
      (pathAt30 E pub lastState r 6) (K - first30 6) := by
    obtain ⟨tail, cutEq⟩ := normCut30_prefix E pub lastState r 6 euclidean
      (leafEq.trans (by rw [based]))
    have count57 : Extract.countDraws (normCut30 E lastState r 6) = 57 := by
      rw [facts.1, vars17]
    have lt : K - first30 6 < Extract.countDraws (normCut30 E lastState r 6) := by
      rw [count57, first493]
      omega
    rw [← cutEq]
    unfold normCut30 cutDraws30 at lt ⊢
    rw [based, limitEq, cutPoint30_eq] at lt ⊢
    show Extract.Follows (((inner₆).check (point.wire 492)
      (challengeTrace pub placedProof placedMsgs 6 Key30.level₆) 0).bind (tensorThen30 E r 6)) _ _
    refine foldCheckSq_follows _ _ _ _ _ _ _ (by exact vars.symm) (by exact batch.symm)
      (by exact lowEq.symm) _ _ _ (cutStages30 lastState r 6) _ _ _ _ _ ?_ ?_ ?_ positive
      (length_roundsFrom _ _ _) lengthsN (limitEq ▸ small) _ _ lt
    · rw [Array.length_toList]
      exact sized
    · rw [cutStages30_two stages2]
      exact stages2.symm.trans arities
    · rw [cutStages30_two stages2]
      intro S inside
      rcases List.mem_cons.mp inside with rfl | inside
      · exact ⟨length_roundsFrom _ _ _, lengths⟩
      · rw [List.mem_singleton] at inside
        subst inside
        exact ⟨length_roundsFrom _ _ _, lengths'⟩
  have guards := guards30₆N member layout scripted fit o shared (point := point) before (K := K)
    (by omega)
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₆ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₆ (answered 492 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 492 ≤ K by omega) ran)
  obtain ⟨-, -, -, -, -, ⟨start, -, finish, -⟩⟩ := numbers30 o shared
  have blockEq : o.block₆ = block₆ := by
    subst tower
    rfl
  rw [← blockEq] at decoded
  have challenged : (sixth).challenge point =
      challengeTrace pub placedProof placedMsgs 6 Key30.level₆ :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', gameEq, -⟩, -⟩ := accepts
  exact summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots (ℓ := 6) (K := K) ran (by omega) (fun j _ => wired j (by omega))
    (fun j _ => answered j (by omega)) (T := sixth) (source := 0) start rfl finish
    (by rw [first493]; omega) (by omega) (by omega) rfl follows challenged gameEq guards

/-- The plain rounds of level 6, as `summed30₅`: before the stage 533 there is no plain round;
from 533 to 551 `normRounds30₆`; from 552 the run has no stop before the `fused.end` of level 6
(1812), and from 570 no stop before its `tensor.end` (1869), so `summed30_tensored` with
`guards30₆F`. -/
theorem summed30₆ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586) (slots : 28 ≤ Fintype.card Coord) (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (accepts : o.accepts shared Extract.Page.read point) (k : ℕ) (ran : ranTo k)
    (claimed : 492 ≤ k → (point.wire 492).data.claim₆ = (noteOf).claim₆) :
    Summed30At pub placedProof placedMsgs wires k 6 := by
  have bands := (bands30_of member).2.2.2
  have first493 : first30 (6 : Fin 7) = 493 := rfl
  by_cases early : k < 533
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_inB bands marked
      omega
  by_cases normPart : k ≤ 551
  · have summedK := normRounds30₆ member layout scripted fit block block₁ block₂ block₃ block₄
      block₅ block₆ blockL o shared terminalSetup responds worked pools tower slots injective₆
      long wired answered accepts (K := min k 549)
      (ranTo_mono pub placedProof placedMsgs (by omega) ran) (by omega) (by omega)
    exact summed30At_within summedK (by omega) fun k' i n marked le => by
      have := plain30_inB bands marked
      omega
  have erased := erased30 layout scripted
  obtain ⟨-, -, -, -, works, worksT, -⟩ := normWorks30_of member
  have lower := limitAt30_lower member erased (k := 552) (by decide)
  have mono := limitAt_mono pub.ops.toList (show 552 ≤ k by omega)
  have fusedAt : fusedIndex pub.layout 6 = 1812 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.2.2
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 6)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1753 < i → 1812 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, -, -, l6⟩ := last30_values member
  have frame : TensorFrame pub.ops 6 (tail30 r 6) (fusedIndex pub.layout 6) 1869 (last30 r 6) := by
    rw [fusedAt, l6]
    exact frames.tensorL
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₆ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₆ (answered 492 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 492 ≤ k by omega) ran)
  obtain ⟨-, -, -, -, -, ⟨start, -, finish, -⟩⟩ := numbers30 o shared
  have blockEq : o.block₆ = block₆ := by
    subst tower
    rfl
  rw [← blockEq] at decoded
  have challenged : (sixth).challenge point =
      challengeTrace pub placedProof placedMsgs 6 Key30.level₆ :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  have claimed' : (point.wire 492).data.claim₆ =
      traceClaimIn fusedState 5 Key30.level₆ Key30.quarters.2.2.1 := claimed (by omega)
  obtain ⟨-, -, -, -, -, -, -, -, ⟨-, -, b', p', pk', θ', v', gameEq, -⟩, -⟩ := accepts
  have draws76 : foldDraws30.getD ((6 : Fin 7) : ℕ) 0 = 76 := rfl
  have total93 : [84, 78, 69, 82, 78, 93, 93].getD ((6 : Fin 7) : ℕ) 0 = 93 := rfl
  obtain ⟨K, hK⟩ : ∃ K, K = if k ≤ 569 then min k 568 else min k 585 := ⟨_, rfl⟩
  have beforeT : 569 < K → (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take 1869) (channelStart pub)).1 = .ok () := fun late => by
    have lowerT := limitAt30_lower member erased (k := 570) (by decide)
    have monoT := limitAt_mono pub.ops.toList (show 570 ≤ k by split at hK <;> omega)
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1817 < i → 1869 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have summedK := summed30_tensored member layout scripted fit block block₁ block₂ block₃
    block₄ block₅ block₆ blockL slots (ℓ := 6) (by decide) (tensorFits30_of member).2.2.2 frame
    long wired answered (T := sixth) (c := challengeTrace pub placedProof placedMsgs 6
      Key30.level₆)
    (G := (inner₆).check (point.wire 492) (challengeTrace pub placedProof placedMsgs 6
      Key30.level₆) 0) start rfl finish (by decide) (by decide) rfl rfl
    (fun beforeF => foldRuns30₆ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL o shared tower aligned expanded claimed' beforeF)
    challenged gameEq
    (fun K' lengths => guards30₆F member layout scripted block block₁ block₂ block₃ block₄
      block₅ block₆ blockL o shared tower aligned expanded claimed' before K' lengths)
    (K := K) (ranTo_mono pub placedProof placedMsgs (by split at hK <;> omega) ran)
    (by rw [first493]; split at hK <;> omega) (by rw [first493, total93]; split at hK <;> omega)
    (by rw [first493, draws76]; split at hK <;> omega) before
    (fun lt => beforeT (by rw [first493, draws76] at lt; exact lt))
  exact summed30At_within summedK (by rw [first493]; omega) fun k' i n marked le => by
    have := plain30_inB bands marked
    split at hK <;> omega

end Level6

section Wires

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

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

include member layout scripted fit

/-- The level lemma of level 6 in the form of the hypothesis `summed₆` of
`summedBefore30_wires`, with the hypotheses of `verifyOpen_accept_of_wires30_closed` that it
needs: `summed30₆` for the tower `tower30`. -/
theorem summed30₆_wires {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₆ : Function.Injective block₆) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 6).setupCount).isSome)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    ∀ k, (ranTo k) → (492 ≤ k → (point.wire 492).data.claim₆ = (noteOf).claim₆) →
      Summed30At pub placedProof placedMsgs wires k 6 :=
  summed30₆ member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    (tower) (tower30_shared member pub) terminalSetup responds worked pools rfl slots injective₆
    long wired answered expanded accepts

end Wires

end NightstreamFPrime.Spec.Compression.Akita.Replay
