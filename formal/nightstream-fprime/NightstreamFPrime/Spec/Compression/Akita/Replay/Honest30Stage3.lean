import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused0

/-! A first stop at the check `stage3.end` of the root fold (275) of the replay of the bytes of
given wire messages of a row of `key30.aks` is impossible (Akita revision `d50f700`,
`verify_setup_sumcheck` of `stages/stage3.rs` and `verify_fold` of `fold/mod.rs`; ePrint
2026/1983, revision of 2026-11-23, Figure 4, steps 4 and 5 with (132), (134) and (135)).

- `offloadPathIn_open`: when the range proof and the fused sum-check of an offloaded fold pass on
  the state `s`, its path is the path of the fold, the claim `σ` and the path of Stage 3, also when
  the end check of Stage 3 fails.
- `setupClaim_held`: the absorbed claim `stage3.claim` of Stage 3 is the received
  `stage3.setup_claim` on the state before a later operation.
- `pathAt30_cut`, `fused30_keptAt`, `segments_cut30`: the forms of `pathAt30_ranged`,
  `fused30_kept` and `segments_fold30` for a run with no stop before a cut `c`, with the facts of
  the skeleton at `c` as hypotheses.
- `stage3Fits30`: the closed facts of the cut 275 of the root: the check `stage3.end` at 275, the
  shapes of the fold, of the draws and of Stage 3 before it, the frame of the root link, the values
  and rounds of the fold and of Stage 3 kept from 275 to the last state of the root, the absorb of
  `stage3.claim` at 203, and the prefix evaluation of the wire message 86, read at 274.
- `stage3At30`, `stage3None30`, `stage3Keep30`: the check at 275; at a stop there, the offloaded
  fold of the code has no result on the state before 275, and the values of the state before the
  `fused.end` (276) are those of the state before 275.
- `rootRunsAt30`: the form of `rootRuns30` at a cut `c`.
- `stage3Cut30_false`, `stage3Open30_false`: the two cases of a stop at 275. When the end check of
  the fused sum-check fails on the state before 275, the path of the code is the path of the fold
  and `σ` (`offloadPathIn_cut`), and `Tier.game_of_extends` at the draw 60 (stage 62) with `v_W`
  and `σ` of the wire message 63 gives the game of the root `pure none`, as in `fused30₀_passes`.
  When it holds, the path of the code is `pathAt30` of the root (`offloadPathIn_open`), and
  `Tier.game_of_extends` at the draw 83 (stage 85) with the prefix evaluation of the wire message
  86 gives the game `pure none`. The link of the root in `accepts` needs `some`.
- `stage3End30_passes`: on a transcript of `tower30` that `Key30.Tower.accepts` accepts, whose
  wire messages are `wires` and whose answers are `reply30` on the replay of the bytes
  `bytesOf30`, the step at 275 passes after a run with no stop before it. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows

section Open

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)

/-- When the last check of the range proof and the fused sum-check of the offloaded fold accept on
the state `s`, the path of the offloaded fold is the path of the fold, the claim `σ` and the path
of Stage 3, also when the end check of Stage 3 fails. -/
theorem offloadPathIn_open (s : Replayer) (level : ℕ) (F : Fold) (setup : Array Fq)
    (vars batch : ℕ) (plain : F.euclidean = false)
    (ranged : ((stageValue pub s (rangeCheckOf level F)).map StageOut.accepts).getD false =
      true)
    (fused : (fusedRun (stage2In pub s level F).fused (wordsIn s level F).rounds
      (finishIn setup s level F)).isSome = true) :
    offloadPathIn E pub s level F setup vars batch =
      foldPathIn E pub s level F setup vars batch ++
        Move.recv ((firstIn s ⟨level, "stage3.setup_claim", none⟩).into : E) ::
          stage3Path E (firstIn s ⟨level, "stage3.setup_claim", none⟩)
            (roundsIn s ⟨level, "stage3", none⟩)
            (firstIn s ⟨level, "stage3.prefix_evaluation", none⟩) := by
  rw [rangeCheckOf_plain level F plain] at ranged
  have range : (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages
      (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image
      ((wordsIn s level F).point F.low)).isSome = true := ranged
  unfold offloadPathIn foldPathIn
  simp only [plain, Bool.false_eq_true, ↓reduceIte]
  exact offloadPath_full E _ _ _ _ _ _ _ _ _ _ _ _ range fused

end Open

section Claim

variable {L : Layout} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {ops : Array Op}

/-- The absorbed claim `stage3.claim` of Stage 3 is the received `stage3.setup_claim` on the
state before `c`, when the absorb at `b` is the first write of `stage3.claim`, no operation from
`b + 1` to `c` writes `stage3.claim`, no operation from `b` to `c` writes `stage3.setup_claim`,
and the run has no stop up to and with `b`. -/
theorem setupClaim_held (erased : ops.toList.map Op.erase = skeleton L) {level b c : ℕ}
    (absorbed : ((skeleton L)[b]?).any (isSetupClaim level) = true)
    (fresh : frees ((skeleton L).zipIdx.take b) [⟨level, "stage3.claim", none⟩] [] = true)
    (claimHeld : heldOn L (b + 1) c [⟨level, "stage3.claim", none⟩] = true)
    (setupHeld : heldOn L b c [⟨level, "stage3.setup_claim", none⟩] = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take (b + 1)) (channelStart pub)).1 =
      .ok ()) :
    firstIn (stateBefore pub proof messages ops c) ⟨level, "stage3.claim", none⟩ =
      firstIn (stateBefore pub proof messages ops c) ⟨level, "stage3.setup_claim", none⟩ := by
  have at_ : ops[b]? = some (.absorb ⟨level, "stage3.claim", none⟩
      (.recorded [⟨level, "stage3.setup_claim", none⟩])) :=
    erased_absorb erased (erased_matched (fun _ h => isSetupClaim_sound h) absorbed)
  have stepped := (stateBefore_succ pub proof messages ops at_ ok).2
  have recorded := (step_absorb_recorded pub proof messages b ⟨level, "stage3.claim", none⟩
    [⟨level, "stage3.setup_claim", none⟩] (stateBefore pub proof messages ops b)).2
  have empty : recordedIn (stateBefore pub proof messages ops b) ⟨level, "stage3.claim", none⟩ =
      #[] :=
    (recorded_free pub proof messages _ _ _ (frees_writes (joined_frees_take erased b _ _ fresh)
      List.mem_cons_self)).trans (channelStart_fresh pub _)
  have claimKept := (held_after (pub := pub) (proof := proof) (messages := messages) erased
    claimHeld _ List.mem_cons_self).1
  have setupKept := (held_after (pub := pub) (proof := proof) (messages := messages) erased
    setupHeld _ List.mem_cons_self).1
  unfold firstIn
  rw [claimKept, setupKept, stepped, recorded, empty]
  simp

/-- A step of the check `stage3.end` that stops has no result of `stage3In` on its state. -/
theorem stage3In_of_stopped {i level : ℕ} {key : Key} {plan : SetupPlan} {s : Replayer}
    (stopped : (((step pub proof messages i (.check key (.stage3 level plan))).run).run s).1 ≠
      .ok ()) :
    stage3In s level plan = none := by
  have falseH := holds_of_stopped pub proof messages i key _ s stopped
  rw [holds_stage3] at falseH
  have notSome : ((stageValue pub s (.stage3 level plan)).map StageOut.accepts).getD false =
      false := Except.ok.inj falseH
  cases h : stage3In s level plan with
  | none => rfl
  | some _ =>
      have value : stageValue pub s (.stage3 level plan) =
          some (.stage3 (stage3In s level plan)) := rfl
      rw [value, h] at notSome
      simp [StageOut.accepts] at notSome

end Claim

section Cut

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message}

/-- `pathAt30_ranged` at a cut `c`: after a run with no stop before `c`, with the shape of the fold
before `c` and its values and rounds kept from `c` to the last state of the level, `pathAt30` of
the level on its last state is the path of the fold of the code on the state before `c` and then
the part after the fold, also after a later stop. -/
theorem pathAt30_cut (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ℓ : Fin 7) {c : ℕ}
    (shape : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take c) ℓ (fold30 r ℓ) i a e = true)
    (held : heldOn (layout30 r 0 0) c (last30 r ℓ) (foldKeys ℓ (fold30 r ℓ)) = true)
    (rounds : (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
      roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars c (last30 r ℓ)) = true)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
      foldPathIn E pub (stateBefore pub proof messages pub.ops c) ℓ (fold30 r ℓ)
          (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        (after30 r ℓ).path E (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ := by
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums : ∀ k ∈ foldRounds ℓ (fold30 r ℓ),
      roundsIn (stateBefore pub proof messages pub.ops c) k =
        roundsFrom (stateBefore pub proof messages pub.ops (last30 r ℓ)) k (fold30 r ℓ).vars :=
    fun k inside => rounds_after erased (List.all_eq_true.mp rounds k inside) before
  obtain ⟨i, a, e, shape⟩ := shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  exact (foldPathIn_final_ranged E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
    (fold30 r ℓ).batch _ ranged keys sums).symm

/-- `fused30_kept` at a cut `c`: the rounds of the fused sum-check on the state before `c` are
`(fold30 r ℓ).vars` rounds, and its value `v_W` is the one on the last state of the level. -/
theorem fused30_keptAt (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ℓ : Fin 7) {c : ℕ}
    (held : heldOn (layout30 r 0 0) c (last30 r ℓ) (foldKeys ℓ (fold30 r ℓ)) = true)
    (rounds : (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
      roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars c (last30 r ℓ)) = true)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ()) :
    (roundsIn (stateBefore pub proof messages pub.ops c) ⟨ℓ, "fused", none⟩).length =
        (fold30 r ℓ).vars ∧
      firstIn (stateBefore pub proof messages pub.ops (last30 r ℓ))
          ⟨ℓ, "witness_evaluation", none⟩ =
        firstIn (stateBefore pub proof messages pub.ops c)
          ⟨ℓ, "witness_evaluation", none⟩ := by
  have keys := held_after (pub := pub) (proof := proof) (messages := messages) erased held
  have sums := rounds_after (pub := pub) (proof := proof) (messages := messages) erased
    (List.all_eq_true.mp rounds _ List.mem_cons_self) before
  rw [sums, length_roundsFrom]
  exact ⟨rfl, firstIn_congr (keys _ (by simp [foldKeys])).1⟩

/-- `segments_fold30` at a cut `c`: the messages after the last draw of the path of the fold of
the code on the state before `c`, with the path `after` after it, are `v_W` and the messages of
`after` before its first draw. -/
theorem segments_cut30 (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (ℓ : Fin 7) {c : ℕ}
    (shape : ∃ i a e, foldShape (pub.ops.zipIdx.toList.take c) ℓ (fold30 r ℓ) i a e = true)
    (held : heldOn (layout30 r 0 0) c (last30 r ℓ) (foldKeys ℓ (fold30 r ℓ)) = true)
    (rounds : (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
      roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars c (last30 r ℓ)) = true)
    (positive : 0 < (fold30 r ℓ).vars)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ()) (after : List Move) :
    Extract.segments (foldPathIn E pub (stateBefore pub proof messages pub.ops c) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch ++ after)
      (Extract.countDraws (foldPathIn E pub (stateBefore pub proof messages pub.ops c) ℓ
        (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)) =
      Move.recv ((firstIn (stateBefore pub proof messages pub.ops c)
        ⟨ℓ, "witness_evaluation", none⟩).into : E) :: Extract.leading after := by
  obtain ⟨i, a, e, shape⟩ := shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  obtain ⟨counted, -⟩ := fused30_keptAt erased ℓ held rounds before
  obtain ⟨Q, split⟩ := foldPathIn_split E pub (stateBefore pub proof messages pub.ops c) ℓ
    (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch after ranged
  have total := congrArg Extract.countDraws split
  rw [Extract.countDraws_append, countDraws_split] at total
  rw [show Extract.countDraws (foldPathIn E pub (stateBefore pub proof messages pub.ops c) ℓ
      (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) =
      Extract.countDraws Q +
        (roundsIn (stateBefore pub proof messages pub.ops c) ⟨ℓ, "fused", none⟩).length
    by omega, split]
  exact segments_split (Ext.into (E := E)) Q 2 _ (by rw [counted]; exact positive) _ after

end Cut

/-- The closed facts of the check `stage3.end` of the root of `layout30 r` at 275. -/
def stage3Fits30 (r : Key30.Row) : Prop :=
  ((skeleton (layout30 r 0 0))[275]?).any
      (isStage3End 0 (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)) =
      true ∧
    foldShapeAt ((sk30 r).take 275) 0 (fold30 r 0) = true ∧
    gameShape ((sk30 r).take 275) 0 (fold30 r 0) = true ∧
    drawnShape ((sk30 r).take 275) 0 (fold30 r 0).groups = true ∧
    roundsAt ((sk30 r).take 275) ⟨0, "stage3", none⟩ Key30.setupVars 2 = true ∧
    rootShapeOn (layout30 r 0 0) 275 = true ∧
    heldOn (layout30 r 0 0) 275 (last30 r 0) (foldKeys 0 (fold30 r 0)) = true ∧
    (foldRounds 0 (fold30 r 0)).all (fun k =>
      roundsOn (layout30 r 0 0) k (fold30 r 0).vars 275 (last30 r 0)) = true ∧
    heldOn (layout30 r 0 0) 275 (last30 r 0) (claimKeys 0) = true ∧
    roundsOn (layout30 r 0 0) ⟨0, "stage3", none⟩ Key30.setupVars 275 (last30 r 0) = true ∧
    ((skeleton (layout30 r 0 0))[203]?).any (isSetupClaim 0) = true ∧
    frees ((sk30 r).take 203) [⟨0, "stage3.claim", none⟩] [] = true ∧
    heldOn (layout30 r 0 0) 204 275 [⟨0, "stage3.claim", none⟩] = true ∧
    heldOn (layout30 r 0 0) 203 275 [⟨0, "stage3.setup_claim", none⟩] = true ∧
    (⟨86, 0, ⟨0, "stage3.prefix_evaluation", none⟩, 1, .single⟩ : Slot) ∈ sends30 r 0 ∧
    writer30 r ⟨0, "stage3.prefix_evaluation", none⟩ = 274 ∧
    extsAt (skeleton (layout30 r 0 0)) 274 ⟨0, "stage3.prefix_evaluation", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) 274 = 86 ∧ 0 < (fold30 r 0).vars

instance (r : Key30.Row) : Decidable (stage3Fits30 r) := by
  unfold stage3Fits30
  infer_instance

theorem stage3Fits30_w26 : stage3Fits30 Key30.w26 := by decide +kernel

theorem stage3Fits30_w27 : stage3Fits30 Key30.w27 := by decide +kernel

theorem stage3Fits30_of {r : Key30.Row} (member : r ∈ Key30.rows) : stage3Fits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact stage3Fits30_w26
  · exact stage3Fits30_w27

section Reject

variable {r : Key30.Row} {pub : Public} {zMax rice : ℕ} {proof : ByteArray}
  {messages : Array Message}

/-- The check `stage3.end` of the root of a script of `layout30 r` is at 275, with the plan of
the weight of the code. -/
theorem stage3At30 (member : r ∈ Key30.rows) (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) :
    ∃ key, pub.ops[275]? = some (.check key (.stage3 0
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3))) := by
  obtain ⟨endSk, -⟩ := stage3Fits30_of member
  cases skAt : (skeleton (layout30 r 0 0))[275]? with
  | none =>
      rw [skAt] at endSk
      cases endSk
  | some skOp =>
      rw [skAt] at endSk
      obtain ⟨key, rfl⟩ := isStage3End_sound endSk
      exact ⟨key, erased_check (erased30 layout scripted) skAt⟩

/-- After a run with no stop before 275, the absorbed claim of Stage 3 of the root on the state
before 275 is the received `σ` (`setupClaim_held` with the absorb at 203). -/
theorem stage3Claim30 (member : r ∈ Key30.rows) (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ()) :
    firstIn (stateBefore pub proof messages pub.ops 275) ⟨0, "stage3.claim", none⟩ =
      firstIn (stateBefore pub proof messages pub.ops 275) ⟨0, "stage3.setup_claim", none⟩ := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, absorbSk, freshSk, claimSk, setupHeldSk, -⟩ :=
    stage3Fits30_of member
  have cut := runFrom_take_ok pub proof messages _ (203 + 1) _ before
  rw [List.take_take, Nat.min_eq_left (by decide)] at cut
  exact setupClaim_held (erased30 layout scripted) absorbSk freshSk claimSk setupHeldSk cut

/-- At a stop of the check `stage3.end` of the root (275) after a run with no stop before it, the
offloaded fold of the code has no result on the state before 275: `stage3In` has none there, and
the absorbed claim of Stage 3 is the received `σ` (`stage3Claim30`). -/
theorem stage3None30 (member : r ∈ Key30.rows) (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome) {key : Key}
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (stopped : (((step pub proof messages 275 (.check key (.stage3 0
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)))).run).run
        (stateBefore pub proof messages pub.ops 275)).1 ≠ .ok ()) :
    offloadRunIn pub (stateBefore pub proof messages pub.ops 275) 0 (fold30 r 0)
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3) = none := by
  obtain ⟨-, foldSk, -⟩ := stage3Fits30_of member
  obtain ⟨-, -, -, -, -, -, -, plain, -⟩ := root30Fits_of member
  have erased := erased30 layout scripted
  have noStage3 := stage3In_of_stopped stopped
  have claimHyp := stage3Claim30 member layout scripted before
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have facts := fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ 0 (fold30 r 0) shape before
  have ranged : ((stageValue pub (stateBefore pub proof messages pub.ops 275)
      (rangeCheckOf 0 (fold30 r 0))).map StageOut.accepts).getD false = true := facts.1
  have pointHyp : (roundsIn (stateBefore pub proof messages pub.ops 275)
      ⟨0, "fused", none⟩).map (·.2) =
      (recordedIn (stateBefore pub proof messages pub.ops 275)
        ⟨0, "fused.point", none⟩).toList := facts.2.1
  have endedHyp : (plainRun (stage2In pub (stateBefore pub proof messages pub.ops 275) 0
      (fold30 r 0)).fused (roundsIn (stateBefore pub proof messages pub.ops 275)
        ⟨0, "fused", none⟩)).claim =
      firstIn (stateBefore pub proof messages pub.ops 275) ⟨0, "fused.output", none⟩ := facts.2.2
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
  rw [offloadRunIn_eq pub _ 0 (fold30 r 0) _ found plain pointHyp endedHyp claimHyp,
    ite_eq_left ranged, noStage3]
  cases (fusedEndIn setup (stateBefore pub proof messages pub.ops 275) 0 (fold30 r 0)).passing <;>
    rfl

/-- After a first stop at 275, a function of the state that does not read the recorded stage
results and checks has the same value on the state before the `fused.end` of the root (276) and
on the state before 275 (`stateBefore_stopped`, `check_keeps`). -/
theorem stage3Keep30 (member : r ∈ Key30.rows) (layout : pub.layout = layout30 r zMax rice)
    {key : Key} {check : Check} (opAt : pub.ops[275]? = some (.check key check))
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (stopped : (((step pub proof messages 275 (.check key check)).run).run
      (stateBefore pub proof messages pub.ops 275)).1 ≠ .ok ())
    {α : Type} (g : Replayer → α) (staged_ : ∀ s k out, g (staged s k out) = g s)
    (checked_ : ∀ s k, g (checked s k) = g s) :
    g (stateBefore pub proof messages pub.ops (fusedIndex pub.layout 0)) =
      g (stateBefore pub proof messages pub.ops 275) := by
  have fusedAt : fusedIndex pub.layout 0 = 276 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).1
  rw [fusedAt, stateBefore_stopped pub proof messages opAt (by decide) before stopped]
  exact check_keeps pub proof messages g staged_ checked_ 275 key check _

end Reject

section Stop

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

local notation "cutOf" =>
  stateBefore pub placedProof placedMsgs pub.ops 275

local notation "planOf" =>
  SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (Fold.low (fold30 r 0)) 3

local notation "sigmaC" =>
  (Ext.into (firstIn (stateBefore pub placedProof placedMsgs pub.ops 275)
    (Key.mk 0 "stage3.setup_claim" none)) : E)

local notation "prefixC" =>
  (Ext.into (firstIn (stateBefore pub placedProof placedMsgs pub.ops 275)
    (Key.mk 0 "stage3.prefix_evaluation" none)) : E)

omit [Fintype Coord] [DecidableEq Coord] in
/-- `rootRuns30` at a cut `c` before the `fused.end` of the root, after a run with no stop before
`c`: with the frame of the root link and the shapes of the fold, of the draws and of Stage 3 before
`c`, the checks of the root of `tower30` for the claim of the wire message 1, when it is the root
claim of the state before `c`, run on the path of the offloaded fold of the code on this state to
the result of `offloadRunIn` there. The fold challenges of the root on the state before the
`fused.end` are those on the state before `c` (`drawnSame`). -/
theorem rootRunsAt30 (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome) {c : ℕ}
    (frame : RootFrame pub.ops c)
    (game₀ : gameShape (pub.ops.zipIdx.toList.take c) 0 (fold30 r 0) = true)
    (drawn₀ : drawnShape (pub.ops.zipIdx.toList.take c) 0 (fold30 r 0).groups = true)
    (setupShape : roundsAt (pub.ops.zipIdx.toList.take c) ⟨0, "stage3", none⟩ Key30.setupVars 2 =
      true)
    (drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (stateBefore pub placedProof placedMsgs pub.ops c) 0 k)
    (claimed : (point.wire 1).data.claim =
      rootClaimIn30 r pub (stateBefore pub placedProof placedMsgs pub.ops c))
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok ()) :
    ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (offloadPathIn E pub (stateBefore pub placedProof placedMsgs pub.ops c) 0 (fold30 r 0)
        (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch)
      ((offloadRunIn pub (stateBefore pub placedProof placedMsgs pub.ops c) 0 (fold30 r 0)
        (planOf)).map fun o =>
          ((o.1.1.map Ext.into, o.1.2.into), (o.2.1.map Ext.into, o.2.2.into))) := by
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
  have found' : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    simp [setup30, found]
  have rooted := (key30_rootLink_before (E := E) pub placedProof member before
    (layout30_fold r 0 0 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub placedProof aligned
    (layout30_fold r 0 0 0) game₀ setupShape drawn₀ before rfl found' (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    (fun k i => by simp only [challenge30₀, Equiv.symm_apply_apply, drawnSame]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub
    (stateBefore pub placedProof placedMsgs pub.ops c)) rooted
  rw [← claimed] at same
  have game := scan30_game (tower) (tower30_shared member pub) (point.wire 1)
    (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have casted := root30_cast member (key30Root_fields member (layout30_fold r 0 0 0)).1
    (key30Root_fields member (layout30_fold r 0 0 0)).2.1
    (key30Root_fields member (layout30_fold r 0 0 0)).2.2.1 runs
  exact runs_of_eq game casted

include member layout scripted fit

/-- A stop at 275 where the end check of the fused sum-check of the root fails on the state before
275 is impossible: the checks of the root run to `none` on the path of the fold and `σ`
(`offloadPathIn_cut`), the game reads `v_W` and `σ` of the wire message 63 after the draw 60, and
the link of the root in `accepts` needs `some`. The plain rounds are those of the root up to the
stage 62. -/
theorem stage3Cut30_false (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : Summed30At pub placedProof placedMsgs wires 62 0)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (fails : fusedRun (stage2In pub (cutOf) 0 (fold30 r 0)).fused
      (wordsIn (cutOf) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0)) = none)
    (runsZ : ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (offloadPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch) none) : False := by
  obtain ⟨listedV, listedS, writerV, writerS, extsV, stageV, -, plain, after23⟩ :=
    root30Fits_of member
  obtain ⟨-, foldSk, -, -, -, -, heldF, roundsF, heldC, -, -, -, -, -, -, -, -, -, positive⟩ :=
    stage3Fits30_of member
  have erased := erased30 layout scripted
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have ranged : ((stageValue pub (cutOf) (rangeCheckOf 0 (fold30 r 0))).map
      StageOut.accepts).getD false = true :=
    (fold_facts pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ 0 (fold30 r 0) shape before).1
  rw [offloadPathIn_cut E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
    (fold30 r 0).batch plain ranged fails] at runsZ
  have pathEq : pathAt30 E pub (lastOf 0) r 0 =
      foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch ++ (after30 r 0).path E (lastOf 0) 0 :=
    pathAt30_cut E erased 0 ⟨i, a, e, shape⟩ heldF roundsF before
  have seg : Extract.segments (foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0)
      (fold30 r 0).vars (fold30 r 0).batch ++ [Move.recv sigmaC])
      (Extract.countDraws (foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch)) =
      Move.recv ((firstIn (cutOf) ⟨0, "witness_evaluation", none⟩).into : E) ::
        Extract.leading [Move.recv sigmaC] :=
    segments_cut30 E erased 0 ⟨i, a, e, shape⟩ heldF roundsF positive before _
  have kept : firstIn (lastOf 0) ⟨0, "witness_evaluation", none⟩ =
      firstIn (cutOf) ⟨0, "witness_evaluation", none⟩ :=
    (fused30_keptAt erased 0 heldF roundsF before).2
  have heldσ : firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩ =
      firstIn (cutOf) ⟨0, "stage3.setup_claim", none⟩ :=
    firstIn_congr ((held_after (pub := pub) (proof := placedProof) (messages := placedMsgs)
      erased heldC) _ List.mem_cons_self).1
  have ran62 := ranTo_of_read30 layout scripted (K := 62) extsV stageV (by decide) before
  have checked := sendsChecked30_of member 0
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have cutV : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take (200 + 1))
      (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (200 + 1) _ before
    rwa [List.take_take, Nat.min_eq_left (by decide)] at cut
  have cutS : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take (202 + 1))
      (channelStart pub)).1 = .ok () := by
    have cut := runFrom_take_ok pub _ _ _ (202 + 1) _ before
    rwa [List.take_take, Nat.min_eq_left (by decide)] at cut
  have backV := back30At layout scripted fit (K := 63) (wire := point.wire)
    (fun j le => wired j (by omega)) listedV (List.all_eq_true.mp checked.2 _ listedV)
    (by rw [writerV]; exact cutV)
  have backS := back30At layout scripted fit (K := 63) (wire := point.wire)
    (fun j le => wired j (by omega)) listedS (List.all_eq_true.mp checked.2 _ listedS)
    (by rw [writerS]; exact cutS)
  have messageV : Extract.Page.read.message E (point.wire 63) 0 =
      ((firstIn (cutOf) ⟨0, "witness_evaluation", none⟩).into : E) := by
    rw [← kept]
    exact backV 63 0 rfl rfl le_rfl
  have messageS : Extract.Page.read.message E (point.wire 63) 1 = sigmaC := by
    rw [← heldσ]
    exact backS 63 1 rfl rfl le_rfl
  generalize foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
    (fold30 r 0).batch = run at runsZ pathEq seg
  have drawsRun : Extract.countDraws run = 61 := by
    have total := countDraws_pathAt30 E pub member (lastOf 0) 0
    have afterDraws := Extract.countDraws_eq_length ((after30 r 0).path E (lastOf 0) 0)
    rw [After.draws_path, List.length_map, after23] at afterDraws
    rw [pathEq, Extract.countDraws_append, afterDraws] at total
    have eighty : ([84, 78, 69, 82, 78, 93, 93] : List ℕ).getD (↑(0 : Fin 7)) 0 = 84 := rfl
    omega
  have same30 : Extract.Same 60 (run ++ [Move.recv sigmaC]) (pathAt30 E pub (lastOf 0) r 0) := by
    rw [pathEq]
    show Extract.upto (run ++ [Move.recv sigmaC]) 60 = Extract.upto (run ++ _) 60
    rw [Extract.upto_append_of_lt run _ (by omega), Extract.upto_append_of_lt run _ (by omega)]
  have upto := showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective long (k := 62) (by decide) (by decide)
    (fun j lt => answered j (by omega)) ran62
    (Extract.Follows.of_same (Extract.follows_of_runs runsZ (62 - 2)) same30)
    (sent30 member layout scripted fit ran62 (wire := point.wire)
      (fun j le => wired j (by omega)) 0 summed (by decide))
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have gameNone := Tier.game_of_extends (T := zeroth)
    (c := challenge30₀ r pub placedProof placedMsgs) (path := pathAt30 E pub (lastOf 0) r 0)
    (source := 0) (point := point) (n := 60) (run := run ++ [Move.recv sigmaC])
    (result := none) upto (by rw [finish]; omega) (by rw [start]; exact runsZ) same30
    (by rw [Extract.countDraws_append, drawsRun]; exact Nat.le_of_eq rfl)
    (fun C c' at_ => ⟨by rw [start, finish]; decide, fun answer found finite nonempty => by
      rw [start] at found
      have atEnd : (Extract.draws (pathAt30 E pub (lastOf 0) r 0))[60]? =
          some (Move.draw c') := by
        rw [Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, drawsRun]; decide)] at at_
        rw [pathEq, Extract.draws_append, List.getElem?_append_left (by
          rw [← Extract.countDraws_eq_length, drawsRun]; decide)]
        exact at_
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 0) (j := 60) (by decide) (answered 62 (by decide)) ran62 atEnd
        found finite nonempty⟩)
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
              rw [show Extract.leading [Move.recv sigmaC] = [Move.recv sigmaC] from rfl,
                List.getElem?_cons_zero] at at_
              cases at_
              exact messageS
          | succ i =>
              rw [show Extract.leading [Move.recv sigmaC] = [Move.recv sigmaC] from rfl,
                List.getElem?_cons_succ, List.getElem?_nil] at at_
              cases at_)
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- A stop at 275 where the end check of the fused sum-check of the root holds on the state
before 275 is impossible: the checks of the root run to `none` on the path of the fold, `σ` and
Stage 3 (`offloadPathIn_open`), which is `pathAt30` of the root, the game reads the prefix
evaluation of the wire message 86 after the draw 83, and the link of the root in `accepts` needs
`some`. -/
theorem stage3Open30_false (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed : SummedBefore30 pub placedProof placedMsgs wires)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (opened : (fusedRun (stage2In pub (cutOf) 0 (fold30 r 0)).fused
      (wordsIn (cutOf) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0))).isSome = true)
    (runsZ : ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (offloadPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch) none) : False := by
  obtain ⟨-, -, -, -, -, -, -, plain, -⟩ := root30Fits_of member
  obtain ⟨-, foldSk, -, -, -, -, heldF, roundsF, heldC, rounds3, -, -, -, -, listedP, writerP,
    extsP, stageP, -⟩ := stage3Fits30_of member
  have erased := erased30 layout scripted
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have ranged : ((stageValue pub (cutOf) (rangeCheckOf 0 (fold30 r 0))).map
      StageOut.accepts).getD false = true :=
    (fold_facts pub placedProof placedMsgs (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ 0 (fold30 r 0) shape before).1
  have pathEq : pathAt30 E pub (lastOf 0) r 0 =
      foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch ++ (after30 r 0).path E (lastOf 0) 0 :=
    pathAt30_cut E erased 0 ⟨i, a, e, shape⟩ heldF roundsF before
  have keptC := held_after (pub := pub) (proof := placedProof) (messages := placedMsgs) erased
    heldC
  have heldσ : firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩ =
      firstIn (cutOf) ⟨0, "stage3.setup_claim", none⟩ :=
    firstIn_congr (keptC _ List.mem_cons_self).1
  have heldP : firstIn (lastOf 0) ⟨0, "stage3.prefix_evaluation", none⟩ =
      firstIn (cutOf) ⟨0, "stage3.prefix_evaluation", none⟩ :=
    firstIn_congr (keptC _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have after0 : after30 r 0 = .stage3 Key30.setupVars := by
    unfold after30
    rw [(fold30_root member).1]
  have rounds3' : roundsIn (cutOf) ⟨0, "stage3", none⟩ =
      roundsFrom (lastOf 0) ⟨0, "stage3", none⟩ Key30.setupVars :=
    rounds_after erased rounds3 before
  have pathFull : pathAt30 E pub (lastOf 0) r 0 = offloadPathIn E pub (cutOf) 0 (fold30 r 0)
      (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch := by
    rw [offloadPathIn_open E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
      (fold30 r 0).batch plain ranged opened, pathEq, after0]
    show _ ++ stage3At E (lastOf 0) 0 Key30.setupVars = _
    unfold stage3At
    rw [heldσ, heldP, ← rounds3']
  rw [← pathFull] at runsZ
  have ran85 := ranTo_of_read30 layout scripted (K := 85) extsP stageP (by decide) before
  have checked := sendsChecked30_of member 0
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have backP := back30At layout scripted fit (K := 86) (wire := point.wire)
    (fun j le => wired j (by omega)) listedP (List.all_eq_true.mp checked.2 _ listedP)
    (by rw [writerP]; exact before)
  have messageP : Extract.Page.read.message E (point.wire 86) 0 = prefixC := by
    rw [← heldP]
    exact backP 86 0 rfl rfl le_rfl
  have lengthR : (roundsIn (cutOf) ⟨0, "stage3", none⟩).length = 23 := by
    rw [rounds3', length_roundsFrom]
    rfl
  have split : pathAt30 E pub (lastOf 0) r 0 =
      (foldPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
          (fold30 r 0).batch ++ [Move.recv sigmaC]) ++
        (plainPath (Ext.into (E := E)) 1 (firstIn (cutOf) ⟨0, "stage3.setup_claim", none⟩)
            (roundsIn (cutOf) ⟨0, "stage3", none⟩) ++ [Move.recv prefixC]) := by
    rw [pathFull, offloadPathIn_open E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0)
      (fold30 r 0).vars (fold30 r 0).batch plain ranged opened]
    unfold stage3Path
    simp only [List.append_assoc, List.cons_append, List.nil_append]
  have seg := segments_split (Ext.into (E := E)) (foldPathIn E pub (cutOf) 0 (fold30 r 0)
    (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch ++ [Move.recv sigmaC]) 1
    (firstIn (cutOf) ⟨0, "stage3.setup_claim", none⟩)
    (rounds := roundsIn (cutOf) ⟨0, "stage3", none⟩) (by rw [lengthR]; decide) prefixC []
  have drawsAll := countDraws_split (Ext.into (E := E)) (foldPathIn E pub (cutOf) 0
    (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch ++
      [Move.recv sigmaC]) 1
    (firstIn (cutOf) ⟨0, "stage3.setup_claim", none⟩)
    (roundsIn (cutOf) ⟨0, "stage3", none⟩) prefixC []
  rw [← split] at seg drawsAll
  have zero : Extract.countDraws ([] : List Move) = 0 := rfl
  have counted := countDraws_pathAt30 E pub member (lastOf 0) 0
  have eighty : ([84, 78, 69, 82, 78, 93, 93] : List ℕ).getD (↑(0 : Fin 7)) 0 = 84 := rfl
  have upto := showsUpto30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective long (k := 85) (by decide) (by decide)
    (fun j lt => answered j (by omega)) ran85 (Extract.follows_of_runs runsZ (85 - 2))
    (sent30 member layout scripted fit ran85 (wire := point.wire)
      (fun j le => wired j (by omega)) 0 (summed 85 ran85 0 (by decide)) (by decide))
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have gameNone := Tier.game_of_extends (T := zeroth)
    (c := challenge30₀ r pub placedProof placedMsgs) (path := pathAt30 E pub (lastOf 0) r 0)
    (source := 0) (point := point) (n := 83) (run := pathAt30 E pub (lastOf 0) r 0)
    (result := none) upto (by rw [finish]; omega) (by rw [start]; exact runsZ)
    (Extract.Same.refl _ _) (by omega)
    (fun C c' at_ => ⟨by rw [start, finish]; decide, fun answer found finite nonempty => by
      rw [start] at found
      exact sample30At member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
        blockL slots (ℓ := 0) (j := 83) (by decide) (answered 85 (by decide)) ran85 at_
        found finite nonempty⟩)
    (fun i M m at_ nonempty => by
      rw [show 83 + 1 = Extract.countDraws (foldPathIn E pub (cutOf) 0 (fold30 r 0)
          (setup30 r pub 0) (fold30 r 0).vars (fold30 r 0).batch ++ [Move.recv sigmaC]) +
          (roundsIn (cutOf) ⟨0, "stage3", none⟩).length by omega, seg] at at_
      rw [start]
      cases i with
      | zero =>
          rw [List.getElem?_cons_zero] at at_
          cases at_
          exact messageP
      | succ i =>
          rw [List.getElem?_cons_succ] at at_
          cases at_)
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
  have contradiction := gameNone.symm.trans gameEq
  cases contradiction

/-- A first stop at the check `stage3.end` of the root (275) is impossible. At a reject, the
offloaded fold of the code has no result on the state before 275 (`stage3None30`), and the checks
of the root for the claim of the replay run to `none` on its path there (`rootRunsAt30`, with the
claim and the fold challenges of the state before 276 moved to the state before 275 by
`stage3Keep30`); `stage3Cut30_false` and `stage3Open30_false` close the two cases of the end check
of the fused sum-check. Named hypotheses: those of `fused30₀_passes`. -/
theorem stage3End30_passes (slots : 28 ≤ Fintype.card Coord)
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
    StepsPass30 pub placedProof placedMsgs [275] := by
  intro i inside before
  obtain rfl : i = 275 := List.mem_singleton.mp inside
  obtain ⟨key, opAt⟩ := stage3At30 member layout scripted
  intro op at_
  rw [opAt] at at_
  cases at_
  by_contra stopped
  obtain ⟨-, -, -, -, extsV, stageV, -⟩ := root30Fits_of member
  obtain ⟨-, -, gameSk, drawnSk, setupSk, rootSk, -⟩ := stage3Fits30_of member
  have erased := erased30 layout scripted
  have gameP : gameShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) = true := by
    rw [← gameShape_erase, take_erase erased]
    exact gameSk
  have drawnP : drawnShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0).groups = true := by
    rw [← drawnShape_erase, take_erase erased]
    exact drawnSk
  have offNone := stage3None30 member layout scripted (expanded 0) before stopped
  have ran62 := ranTo_of_read30 layout scripted (K := 62) extsV stageV (by decide) before
  have reads := reads30Upto_bytes member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL (lastRows30 r (wires 493).data) (lastPartial30 r (wires 586).data)
    slots injective injective₁ injective₂ injective₃ injective₄ injective₅ injective₆ long
    (k := 62) (by decide) (fun j le => wired j (by omega))
    (fun j _ below => answered j below) ran62 points values expanded committed valued placed
    registered sent (summed 62 ran62) accepts rfl rfl fits matrixed
  have claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (cutOf) :=
    (reads.claim (by decide)).trans (stage3Keep30 member layout opAt before stopped
      (rootClaimIn30 (E := E) r pub) (fun _ _ _ => rfl) (fun _ _ => rfl))
  have drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (cutOf) 0 k := fun k =>
    stage3Keep30 member layout opAt before stopped (fun t => drawnCarrier (Key30.root r) t 0 k)
      (fun _ _ _ => rfl) (fun _ _ => rfl)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have runsZ := rootRunsAt30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL
    aligned points values (expanded 0) (rootFrame_on erased rootSk) gameP drawnP
    (joined_roundsAt erased 275 _ _ _ setupSk) drawnSame claimed before
  rw [offNone] at runsZ
  cases fz : fusedRun (stage2In pub (cutOf) 0 (fold30 r 0)).fused
      (wordsIn (cutOf) 0 (fold30 r 0)).rounds (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0))
    with
  | none =>
      exact stage3Cut30_false member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL slots injective long wired answered (summed 62 ran62 0 (by decide))
        accepts before fz runsZ
  | some _ =>
      exact stage3Open30_false member layout scripted fit block block₁ block₂ block₃ block₄
        block₅ block₆ blockL slots injective long wired answered summed accepts before
        (by simp only [fz, Option.isSome_some]) runsZ

end Stop

end NightstreamFPrime.Spec.Compression.Akita.Replay
