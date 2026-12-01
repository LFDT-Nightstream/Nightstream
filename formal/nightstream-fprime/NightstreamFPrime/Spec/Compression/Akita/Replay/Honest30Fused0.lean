import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestRejectFold0
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tensor

/-! A first stop at the `fused.end` of the root fold (276) of the replay of the bytes of given wire
messages of a row of `key30.aks` is impossible (Akita revision `d50f700`, `verify_fold` of
`fold/mod.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 4 and 5 with (132) and
(134), and Section 10.3).

- `root30Fits`: the closed facts of the root: the slots of `v_W` and of the claim `σ` of Stage 3
  in the wire message 63, their reading operations 200 and 202, the claim `σ` kept from 276 to the
  last state of the root, the coefficient route, and the 23 draws of Stage 3.
- `fused30₀_passes`: on a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose wire
  messages are `wires` and whose answers are `reply30` on the replay of the bytes `bytesOf30`, the
  step at 276 passes after a run with no stop before it. The code checks the end of the fused
  sum-check of the root after Stage 3 (finding F1), and the game of the root checks it before the
  first challenge of Stage 3. At a reject, the end check fails, so the fused sum-check of the code
  has no result and the checks of the root for the claim of the replay end in `none` after `v_W`
  and `σ` (`offloadPathIn_cut`), on the path up to the draw 60 (stage 62). `Tier.game_of_extends`
  with `showsUpto30₀` at the stage 62, the draw of the stage 62 and the messages `v_W` and `σ` of
  the wire message 63 then gives the game of the root `pure none`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

/-- The closed facts of the `fused.end` of the root of `layout30 r`. -/
def root30Fits (r : Key30.Row) : Prop :=
  (⟨63, 0, ⟨0, "witness_evaluation", none⟩, 1, .single⟩ : Slot) ∈ sends30 r 0 ∧
    (⟨63, 1, ⟨0, "stage3.setup_claim", none⟩, 1, .single⟩ : Slot) ∈ sends30 r 0 ∧
    writer30 r ⟨0, "witness_evaluation", none⟩ = 200 ∧
    writer30 r ⟨0, "stage3.setup_claim", none⟩ = 202 ∧
    extsAt (skeleton (layout30 r 0 0)) 200 ⟨0, "witness_evaluation", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) 200 = 63 ∧
    heldOn (layout30 r 0 0) 276 (last30 r 0) [⟨0, "stage3.setup_claim", none⟩] = true ∧
    (fold30 r 0).euclidean = false ∧ ((after30 r 0).draws 0).length = 23

instance (r : Key30.Row) : Decidable (root30Fits r) := by
  unfold root30Fits
  infer_instance

theorem root30Fits_w26 : root30Fits Key30.w26 := by decide +kernel

theorem root30Fits_w27 : root30Fits Key30.w27 := by decide +kernel

theorem root30Fits_of {r : Key30.Row} (member : r ∈ Key30.rows) : root30Fits r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact root30Fits_w26
  · exact root30Fits_w27

section Last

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

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "noteOf" =>
  note30 (E := E) r pub placedProof placedMsgs (lastRows30 r (Extract.Page.data (wires 493)))
    (lastPartial30 r (Extract.Page.data (wires 586)))

local notation "lastOf" ℓ =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)

local notation "sigmaV" =>
  (Ext.into (firstIn (fused30 pub placedProof placedMsgs 0) (Key.mk 0 "stage3.setup_claim" none)) :
    E)

include member layout scripted

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of the root of `tower30` for the claim of the wire message 1, when it is the root
claim of the replay, run on the path of the offloaded fold of the code on the state before the
`fused.end` of the root to the result of `offloadRunIn`, after a run with no stop before this
`fused.end` (`key30_root_before` with the link `key30_rootLink_before`, as `follows30₀`). -/
theorem rootRuns30 (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (claimed : (point.wire 1).data.claim =
      rootClaimIn30 r pub (fused30 pub placedProof placedMsgs 0))
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) (channelStart pub)).1 = .ok ()) :
    ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (offloadPathIn E pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch)
      ((offloadRunIn pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)
        (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)).map fun o =>
          ((o.1.1.map Ext.into, o.1.2.into), (o.2.1.map Ext.into, o.2.2.into))) := by
  have levels := levels30_of member layout scripted
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0
  have frame : RootFrame pub.ops (fusedIndex pub.layout 0) := by
    rw [at0]
    exact frames.root
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have drawn₀ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0).groups = true := (levels 0).drawn
  have found' : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    simp [setup30, found]
  have rooted := (key30_rootLink_before (E := E) pub placedProof member before
    (layout30_fold r zMax rice 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub placedProof aligned
    (layout30_fold r zMax rice 0) game₀ off.setup drawn₀ before rfl found' (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    (fun k i => by simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub
    (fused30 pub placedProof placedMsgs 0)) rooted
  rw [← claimed] at same
  have game := scan30_game (tower) (tower30_shared member pub) (point.wire 1)
    (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  exact runs_of_eq game casted

include fit

/-- A first stop at the `fused.end` of the root (276) is impossible (finding F1: the game of the
root checks the end of its fused sum-check before Stage 3). Named hypotheses: those of
`reads30Upto_bytes` at the stage 62, with the plain rounds in the first-stop form
`SummedBefore30`. -/
theorem fused30₀_passes (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injective₆ : Function.Injective block₆)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (committed : (wires 0).data.commit = (noteOf).commit)
    (valued : (wires 0).data.value = (noteOf).value)
    (placed : (wires 0).data.point = (noteOf).point)
    (registered : Registered30 r pub) (sent : Sent30 wires)
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (fits : Golomb.Fits pub.layout.terminal.params (zOf30 r (wires 587).data) = true)
    (matrixed : (wires 586).data.statement.matrix = matrixOf Key30.terminal (full30 pub)) :
    StepsPass30 pub placedProof placedMsgs [276] := by
  intro i inside before
  obtain rfl : i = 276 := List.mem_singleton.mp inside
  obtain ⟨listedV, listedS, writerV, writerS, extsV, stageV, heldS, plain, after23⟩ :=
    root30Fits_of member
  have erased := erased30 layout scripted
  have levels := levels30_of member layout scripted
  have fusedAt : fusedIndex pub.layout 0 = 276 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).1
  have ran62 := ranTo_of_read30 layout scripted (K := 62) extsV stageV (by decide) before
  have cutV : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take (200 + 1))
      (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (200 + 1) _ before
    rwa [List.take_take, Nat.min_eq_left (by decide)] at cut
  have cutS : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take (202 + 1))
      (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (202 + 1) _ before
    rwa [List.take_take, Nat.min_eq_left (by decide)] at cut
  rw [← fusedAt] at before ⊢
  intro op at_
  have at₀ : pub.ops[fusedIndex pub.layout 0]? =
      some (.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0))) := (levels 0).at_
  rw [at₀] at at_
  cases at_
  by_contra stopped
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp (expanded 0)
  have passNone : (fusedEndIn setup (fused30 pub placedProof placedMsgs 0) 0
      (fold30 r 0)).passing = none := by
    cases h : (fusedEndIn setup (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).passing with
    | none => rfl
    | some f =>
        exact absurd ((fused_accepts pub placedProof placedMsgs _ _ 0 (fold30 r 0) _).mpr
          ⟨setup, found, by rw [h]; rfl⟩) stopped
  obtain ⟨i, a, e, shape⟩ : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout 0)) 0 (fold30 r 0) i a e = true := (levels 0).shape
  have facts := fold_facts pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ 0 (fold30 r 0) shape before
  have ranged : ((stageValue pub (fused30 pub placedProof placedMsgs 0)
      (rangeCheckOf 0 (fold30 r 0))).map StageOut.accepts).getD false = true := facts.1
  have pointHyp : (roundsIn (fused30 pub placedProof placedMsgs 0) ⟨0, "fused", none⟩).map (·.2) =
      (recordedIn (fused30 pub placedProof placedMsgs 0) ⟨0, "fused.point", none⟩).toList :=
    facts.2.1
  have endedHyp : (plainRun (stage2In pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r
    0)).fused
      (roundsIn (fused30 pub placedProof placedMsgs 0) ⟨0, "fused", none⟩)).claim =
      firstIn (fused30 pub placedProof placedMsgs 0) ⟨0, "fused.output", none⟩ := facts.2.2
  have fusedNone₀ : fusedRun (stage2In pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r
    0)).fused
      (roundsIn (fused30 pub placedProof placedMsgs 0) ⟨0, "fused", none⟩)
      (finishIn setup (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)) = none := by
    rw [fusedRun_passing _ _ (finishIn setup (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0))
      _ _ pointHyp endedHyp, finishIn_end, passNone]
    rfl
  have fusedNone : fusedRun (stage2In pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r
    0)).fused
      (wordsIn (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).rounds
      (finishIn setup (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)) = none := fusedNone₀
  have offNone : offloadRunIn pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3) = none := by
    have range : (rangeRun (2 ^ (fold30 r 0).logBasis)
        (wordsIn (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).stages
        (roundsIn (fused30 pub placedProof placedMsgs 0) ⟨0, "range.leaf", none⟩)
        (wordsIn (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).image
        ((wordsIn (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).point
          (fold30 r 0).low)).isSome = true := by
      rw [rangeCheckOf_plain 0 (fold30 r 0) plain] at ranged
      exact ranged
    unfold offloadRunIn
    rw [found, Option.bind_some, offloadRun_if, ite_eq_left range, fusedNone]
    rfl
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 62) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran62 points values expanded committed valued placed
    registered sent (summed 62 ran62) accepts rfl rfl fits matrixed
  have claimed : (point.wire 1).data.claim =
      rootClaimIn30 r pub (fused30 pub placedProof placedMsgs 0) := reads.claim (by decide)
  have runsZ := rootRuns30 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL aligned points values (expanded 0) claimed before
  rw [offNone] at runsZ
  have setupEq : setup30 r pub 0 = setup := by
    simp [setup30, found]
  have fusedNone' : fusedRun (stage2In pub (fused30 pub placedProof placedMsgs 0) 0
      (fold30 r 0)).fused (wordsIn (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)) = none :=
        by
    rw [setupEq]
    exact fusedNone
  rw [offloadPathIn_cut E pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)
    (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch plain ranged fusedNone'] at runsZ
  have pathEq : pathAt30 E pub (lastOf 0) r 0 =
      foldPathIn E pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch ++ (after30 r 0).path E (lastOf 0) 0 :=
    pathAt30_ranged E member layout scripted 0 before
  have seg : Extract.segments (foldPathIn E pub (fused30 pub placedProof placedMsgs 0) 0
      (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch ++ [Move.recv sigmaV])
      (Extract.countDraws (foldPathIn E pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)
        (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch)) =
      Move.recv ((firstIn (fused30 pub placedProof placedMsgs 0)
        ⟨0, "witness_evaluation", none⟩).into : E) :: Extract.leading [Move.recv sigmaV] :=
    segments_fold30 E member layout scripted 0 before [Move.recv sigmaV]
  have kept : firstIn (lastOf 0) ⟨0, "witness_evaluation", none⟩ =
      firstIn (fused30 pub placedProof placedMsgs 0) ⟨0, "witness_evaluation", none⟩ :=
    (fused30_kept member layout scripted 0 before).2
  have checked := sendsChecked30_of member 0
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have backV := back30At layout scripted fit (K := 63) (wire := point.wire)
    (fun j le => wired j (by omega)) listedV (List.all_eq_true.mp checked.2 _ listedV)
    (by rw [writerV]; exact cutV)
  have backS := back30At layout scripted fit (K := 63) (wire := point.wire)
    (fun j le => wired j (by omega)) listedS (List.all_eq_true.mp checked.2 _ listedS)
    (by rw [writerS]; exact cutS)
  have keptS := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    heldS
  have messageV : Extract.Page.read.message E (point.wire 63) 0 =
      ((firstIn (fused30 pub placedProof placedMsgs 0) ⟨0, "witness_evaluation", none⟩).into :
        E) := by
    rw [← kept]
    exact backV 63 0 rfl rfl le_rfl
  have messageS : Extract.Page.read.message E (point.wire 63) 1 =
      ((firstIn (fused30 pub placedProof placedMsgs 0) ⟨0, "stage3.setup_claim", none⟩).into :
        E) := by
    have heldσ : firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩ =
        firstIn (fused30 pub placedProof placedMsgs 0) ⟨0, "stage3.setup_claim", none⟩ := by
      show _ = firstIn (stateBefore pub placedProof placedMsgs pub.ops (fusedIndex pub.layout 0)) _
      rw [fusedAt]
      exact firstIn_congr (keptS _ List.mem_cons_self).1
    rw [← heldσ]
    exact backS 63 1 rfl rfl le_rfl
  generalize foldPathIn E pub (fused30 pub placedProof placedMsgs 0) 0 (fold30 r 0)
    (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch = run at runsZ pathEq seg
  have drawsRun : Extract.countDraws run = 61 := by
    have total := countDraws_pathAt30 E pub member (lastOf 0) 0
    have afterDraws := Extract.countDraws_eq_length ((after30 r 0).path E (lastOf 0) 0)
    rw [After.draws_path, List.length_map, after23] at afterDraws
    rw [pathEq, Extract.countDraws_append, afterDraws] at total
    have eighty : ([84, 78, 69, 82, 78, 93, 93] : List ℕ).getD (↑(0 : Fin 7)) 0 = 84 := rfl
    omega
  have same30 : Extract.Same 60 (run ++ [Move.recv sigmaV]) (pathAt30 E pub (lastOf 0) r 0) := by
    rw [pathEq]
    show Extract.upto (run ++ [Move.recv sigmaV]) 60 = Extract.upto (run ++ _) 60
    rw [Extract.upto_append_of_lt run _ (by omega), Extract.upto_append_of_lt run _ (by omega)]
  have upto := showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective long (k := 62) (by decide) (by decide)
    (fun j lt => answered j (by omega)) ran62
    (Extract.Follows.of_same (Extract.follows_of_runs runsZ (62 - 2)) same30)
    (sent30 member layout scripted fit ran62 (wire := point.wire) (fun j le => wired j (by omega))
      0 (summed 62 ran62 0 (by decide)) (by decide))
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have gameNone := Tier.game_of_extends (T := zeroth)
    (c := challenge30₀ r pub placedProof placedMsgs) (path := pathAt30 E pub (lastOf 0) r 0)
    (source := 0) (point := point) (n := 60) (run := run ++ [Move.recv sigmaV]) (result := none)
    upto (by rw [finish]; omega) (by rw [start]; exact runsZ) same30
    (by rw [Extract.countDraws_append, drawsRun]; exact Nat.le_of_eq rfl)
    (fun C c' at_ => ⟨by rw [start, finish]; decide, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub (lastOf 0) r 0))[60]? = some (Move.draw c') := by
        rw [Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, drawsRun]; decide)] at at_
        rw [pathEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, drawsRun]; decide)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 0) (j := 60) (by decide) (answered 62 (by decide)) ran62 atEnd found
        finite nonempty⟩)
    (fun i M m at_ nonempty => by
      rw [show 60 + 1 = Extract.countDraws run by rw [drawsRun], seg] at at_
      rw [start]
      cases i with
      | zero =>
          rw [List.getElem?_cons_zero] at at_
          cases at_
          exact messageV
      | succ i =>
          rw [List.getElem?_cons_succ] at at_
          cases i with
          | zero =>
              rw [show Extract.leading [Move.recv sigmaV] = [Move.recv sigmaV] from rfl,
                List.getElem?_cons_zero] at at_
              cases at_
              exact messageS
          | succ i =>
              rw [show Extract.leading [Move.recv sigmaV] = [Move.recv sigmaV] from rfl,
                List.getElem?_cons_succ, List.getElem?_nil] at at_
              cases at_)
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

end Last

end NightstreamFPrime.Spec.Compression.Akita.Replay
