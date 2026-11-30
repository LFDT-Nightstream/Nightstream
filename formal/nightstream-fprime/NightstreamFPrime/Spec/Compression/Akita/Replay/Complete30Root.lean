import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Range

/-! Theorem B of the join, direction "←", at the offloaded root fold of a row of `key30.aks`
(Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`, `verify_stage3` of
`stages/stage3.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 3 and 5, and
Section 9 with (134) to (136)).

- `offloadRun_foldRun`, `offloadRunIn_foldRunIn`: when the offloaded fold gives a result, the fold
  without Stage 3 gives a result. The two have the same range proof and the same fused sum-check.
- `offload_ok_of_runs`: a first stop at the `fused.end` of an offloaded level on the coefficient
  route against a game that runs on the path of the code to the result of `offloadRunIn` and to
  `some`. The stop gives `foldRunIn = none` (`foldRunIn_of_reject`).
- `model30_level0`: on a transcript that presents the bytes of a proof and that
  `Key30.Tower.accepts` accepts, when the run before the `fused.end` of the root at 276 has no
  stop, the game of the root with the split `Key30.Tower.scan` runs on the path of the code to the
  result of `offloadRunIn` and to `some` (`key30_root_before`, `key30_rootLink_before`,
  `root30_cast`, `scan30_game`, and the game of `Tier.Offloaded`).
- `level30_ok₀`: the step of the `fused.end` of the root has no stop when the run before it has
  none. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- When the offloaded fold gives a result, the fold without Stage 3 gives a result: the range
proof and the fused sum-check are the same. -/
theorem offloadRun_foldRun {b low : ℕ} {W : FoldWords} {leaf : List (List Ext × Ext)}
    {claim : Ext} {finish : List Ext → FusedEnd} {σ : Ext}
    {setupRounds : List (List Ext × Ext)} {prefixValue : Ext}
    {setupWeight : List Ext → List Ext → Ext}
    (some_ : offloadRun b low W leaf claim finish σ setupRounds prefixValue setupWeight ≠ none) :
    foldRun b low W leaf claim finish ≠ none := by
  unfold offloadRun at some_
  unfold foldRun
  cases ranged : rangeRun b W.stages leaf W.image (W.point low) with
  | none =>
      rw [ranged] at some_
      exact absurd rfl some_
  | some out =>
      rw [ranged] at some_
      dsimp only at some_ ⊢
      intro fused
      rw [fused, Option.bind_none] at some_
      exact some_ rfl

/-- On the coefficient route, when the offloaded fold of the level `level` on the recorded values
of `s` gives a result, `foldRunIn` gives a result. -/
theorem offloadRunIn_foldRunIn {pub : Public} {s : Replayer} {level : ℕ} {F : Fold}
    {plan : SetupPlan} (plain : F.euclidean = false)
    (some_ : offloadRunIn pub s level F plan ≠ none) : foldRunIn pub s level F ≠ none := by
  unfold offloadRunIn at some_
  unfold foldRunIn
  cases expanded : pub.setupFor F.setupCount with
  | none =>
      rw [expanded] at some_
      exact absurd rfl some_
  | some setup =>
      rw [expanded] at some_
      simp only [Option.bind_some] at some_
      simp only [Option.bind_some, plain, Bool.false_eq_true, ↓reduceIte]
      exact offloadRun_foldRun some_

section Stop

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A first stop at the `fused.end` of an offloaded level on the coefficient route against the
model: when a game `g` runs on `path` to the result of `offloadRunIn` on the state before `c`,
and `g` runs on `path` to `some`, the step of `fused.end` at `c` has no stop. -/
theorem offload_ok_of_runs {ops : Array Op} {c : ℕ} {key : Key} {level : ℕ} {F : Fold}
    {plan : SetupPlan} {r a e : ℕ} (plain : F.euclidean = false)
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true)
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    {α : Type} {f : (List Ext × Ext) × (List Ext × Ext) → α} {g : Game (Option α)}
    {path : List Move}
    (fold : g.Runs path
      ((offloadRunIn pub (stateBefore pub proof messages ops c) level F plan).map f))
    {x : α} (model : g.Runs path (some x)) :
    (((step pub proof messages c (.check key (.fused level F))).run).run
      (stateBefore pub proof messages ops c)).1 = .ok () := by
  by_contra stopped
  have none_ : foldRunIn pub (stateBefore pub proof messages ops c) level F = none :=
    foldRunIn_of_reject pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _
      key c level F shape before stopped
  have some_ : offloadRunIn pub (stateBefore pub proof messages ops c) level F plan ≠ none := by
    intro off
    rw [off] at fold
    exact absurd (Game.runs_unique fold model) (by simp)
  exact offloadRunIn_foldRunIn plain some_ none_

end Stop

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  {member : r ∈ Key30.rows}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)
  (pub : Public) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)
  {block : (Key30.root r).Block → Coord} {block₁ : (Key30.level₁ r).Block → Coord}
  {block₂ : Fin (Key30.level₂ r).shape.blocks → Coord}
  {block₃ : Fin (Key30.level₃ r).shape.blocks → Coord}
  {block₄ : Fin Key30.level₄.shape.blocks → Coord} {block₅ : Fin Key30.level₅.shape.blocks → Coord}
  {block₆ : Fin Key30.level₆.shape.blocks → Coord} {blockL : Fin Key30.terminal.blocks → Coord}

/-- Theorem B "←" at the root fold (Akita Figure 4, steps 3 and 5, and Section 9 with (136)): on a
transcript that presents the bytes of a proof of `layout30 r` and that `Key30.Tower.accepts`
accepts, when the run before the `fused.end` of the root has no stop, the game of the offloaded
root fold with the split `Key30.Tower.scan` runs on the path of the code to the result of
`offloadRunIn` (the claims of Stage 2 and of Stage 3) and to `some`. `points` and `values`: the
shape of the public statement. `expanded`: the setup prefix of the root fold exists. -/
theorem model30_level0 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0))
      (channelStart pub)).1 = .ok ()) :
    ∃ (g : Game (Option ((List E × E) × (List E × E)))) (x : (List E × E) × (List E × E)),
      g.Runs (offloadPathIn E pub (fused30 pub proof messages 0) 0 (fold30 r 0) (setup30 r pub 0)
          (fold30 r 0).vars (fold30 r 0).batch)
        ((offloadRunIn pub (fused30 pub proof messages 0) 0 (fold30 r 0)
          (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)).map fun o =>
            ((o.1.1.map Ext.into, o.1.2.into), (o.2.1.map Ext.into, o.2.2.into))) ∧
      g.Runs (offloadPathIn E pub (fused30 pub proof messages 0) 0 (fold30 r 0) (setup30 r pub 0)
          (fold30 r 0).vars (fold30 r 0).batch) (some x) := by
  obtain ⟨started, -⟩ := zeroth30_numbers o shared
  have shown := presents.level₀
  rw [path30_zero] at shown
  subst tower
  have claimed : (point.wire 1).data.claim =
      rootClaimIn30 r pub (fused30 pub proof messages 0) := presents.reads.claim
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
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
  have levels := levels30_of member layout scripted
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have drawn₀ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0).groups = true := (levels 0).drawn
  have found : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (key30_rootLink_before (E := E) pub proof member before
    (layout30_fold r zMax rice 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub proof aligned (layout30_fold r zMax rice 0)
    game₀ off.setup drawn₀ before rfl found (fun _ => basis E) (fun _ t => basis_apply t)
    (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩) (fun k i => by
      simp only [challenge30₀, Equiv.symm_apply_apply]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (fused30 pub proof messages 0))
    rooted
  rw [← claimed] at same
  have game := scan30_game
    (tower30 (E := E) member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total 586)
    shared (point.wire 1) (fun g i => challenge30₀ r pub proof messages ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r zMax rice 0)).1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.1
    (key30Root_fields member (layout30_fold r zMax rice 0)).2.2.1 runs
  exact ⟨_, _, runs_of_eq game casted, Tier.runs_of_shows _ shown started gameEq⟩

/-- Theorem B "←" at the `fused.end` of the root at 276: on a transcript that presents the bytes
of a proof of `layout30 r` and that `Key30.Tower.accepts` accepts, after a run without a stop
before it, its step has no stop. -/
theorem level30_ok₀ {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
    (presents : PresentsAt30 o shared pub proof messages tLast eLast point)
    (accepts : o.accepts shared Extract.Page.read point) :
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0))
        (channelStart pub)).1 = .ok () → StepOk pub proof messages (fusedIndex pub.layout 0) := by
  intro before op found
  have levels := levels30_of member layout scripted
  have at₀ : pub.ops[fusedIndex pub.layout 0]? =
      some (.check ⟨0, "fused.end", none⟩ (.fused 0 (fold30 r 0))) := (levels 0).at_
  obtain ⟨i, a, e, shape⟩ := (levels 0).shape
  have shaped : foldShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0 (fold30 r 0)
      i a e = true := shape
  rw [at₀] at found
  cases found
  obtain ⟨g, x, fold, model⟩ := model30_level0 o shared pub proof messages tLast eLast layout
    scripted aligned points values expanded tower presents accepts before
  exact offload_ok_of_runs pub proof messages
    (key30Root_fold member (layout30_fold r zMax rice 0)).euclidean shaped before fold model

end NightstreamFPrime.Spec.Compression.Akita.Replay
