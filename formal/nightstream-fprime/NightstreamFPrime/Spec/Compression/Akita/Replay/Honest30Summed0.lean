import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Stage3
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed
import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinOffload

/-! The plain sum-check rounds of the root of a row of `key30.aks` on the bytes of given wire
messages, in the first-stop form (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs` and
`verify_setup_sumcheck` of `stages/stage3.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 4,
steps 4 and 5 with (132) and (134), Theorem 3.3 and Section 10.3).

- `root30Plain`: the closed facts of the plain rounds of `sends30 r 0`: the fused sum-check at the
  stages 35 to 62, Stage 3 at the stage 63 (index 2) and at the stages 64 to 85, and the work of
  the stage 35 after the range check of the root (109).
- `stage3Kept30`: after a run with no stop before the check `stage3.end` (275), a function of the
  state that does not read the recorded stage results and checks has the same value before 275
  and before the `fused.end` of the root (276), with a stop at 275 or not.
- `foldPath30₀`, `offloadPath30₀`, `root30Cut`, `pathFull30₀`: the paths of the root of the code
  at the cut 275. `pathAt30` of the root is the path of the fold on the state before 275 and Stage 3
  of the last state; the path of the fold has 61 draws; when the fused sum-check of the code passes
  there, `pathAt30` of the root is the path of the offloaded fold of the code there.
- `rangeRun_of_stage`, `range30₀`, `offRunNone30`: the range proof of the code of the root passes
  on the state before 275; at a failed end check of the fused sum-check there, the offloaded fold of
  the code has no result there.
- `follows30₀_fold`: a game that runs on the path of the offloaded fold of the code at 275 follows
  `pathAt30` of the root before its draw 61.
- `root30_castEq`, `rootRuns275`, `guards30₀`: the checks of the root of `tower30` run on the path
  of the offloaded fold of the code at 275 (`rootRunsAt30`), and they have `Guards` on `pathAt30`
  of the root (`offloadCheck_guards` on the game of `key30_root_before` at 275).
- `stage3CutAt30_false`: `stage3Cut30_false` with the plain rounds of the root up to the stage 62
  in place of `SummedBefore30`.
- `summed30₀_at`: `summed30_tier` for the root at a stage from 35 to 85.
- `summed30₀`: the level lemma `summed₀` of `summedBefore30_wires`. For a stage `k` from 35, the
  run has no stop before 275 (`ranBefore_extend30`), and the claim of the wire message 1 is the
  root claim of the state before 275 (`stage3Kept30`). Up to the stage 62 the checks of the root
  follow `pathAt30` (`follows30₀_fold`). From the stage 63 the game checks the end of the fused
  sum-check before Stage 3 and the code checks it at 276 (finding F1): when it fails on the state
  before 275, `stage3CutAt30_false` with `Summed30At … 62 0` gives a contradiction; when it holds,
  `pathAt30` of the root is the path on which the checks run (`pathFull30₀`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows Guards Sends

/-- The closed facts of the plain rounds of the root of `layout30 r`: the plain rounds of
`sends30 r 0` are the fused sum-check at the stages 35 to 62 (index 0, 3 elements) and Stage 3 at
the stage 63 (index 2) and at the stages 64 to 85 (index 0), with 2 elements; the work of the stage
35 is after the range check of the root (109). -/
def root30Plain (r : Key30.Row) : Prop :=
  (∀ x ∈ sends30 r 0, x.kind = .plain → 35 ≤ x.stage ∧ x.stage ≤ 85 ∧
    (x.stage ≤ 62 ∧ x.index = 0 ∧ x.count = 3 ∨ x.stage = 63 ∧ x.index = 2 ∧ x.count = 2 ∨
      64 ≤ x.stage ∧ x.index = 0 ∧ x.count = 2)) ∧
    109 < (stageTable30 r).work 35

instance (r : Key30.Row) : Decidable (root30Plain r) := by
  unfold root30Plain
  infer_instance

theorem root30Plain_w26 : root30Plain Key30.w26 := by decide +kernel

theorem root30Plain_w27 : root30Plain Key30.w27 := by decide +kernel

theorem root30Plain_of {r : Key30.Row} (member : r ∈ Key30.rows) : root30Plain r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact root30Plain_w26
  · exact root30Plain_w27

/-- A plain round of the root under `root30Plain`. -/
theorem plain30_in₀ {r : Key30.Row} (fits : root30Plain r) {k i n : ℕ}
    (marked : plain30 r 0 k i n) :
    35 ≤ k ∧ k ≤ 85 ∧ (k ≤ 62 ∧ i = 0 ∧ n = 3 ∨ k = 63 ∧ i = 2 ∧ n = 2 ∨
      64 ≤ k ∧ i = 0 ∧ n = 2) := by
  obtain ⟨x, listed, kind, stage, index, count⟩ := marked
  have inside := fits.1 x listed kind
  subst stage index count
  exact inside

section Keep

variable {r : Key30.Row} {pub : Public} {zMax rice : ℕ} {proof : ByteArray}
  {messages : Array Message}

/-- After a run with no stop before the check `stage3.end` of the root (275), a function of the
state that does not read the recorded stage results and checks has the same value on the state
before the `fused.end` of the root (276) and on the state before 275: at a stop at 275 by
`stage3Keep30`, and after a step that passes by `stateBefore_succ` and `check_keeps`. -/
theorem stage3Kept30 (member : r ∈ Key30.rows) (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    {α : Type} (g : Replayer → α) (staged_ : ∀ s k out, g (staged s k out) = g s)
    (checked_ : ∀ s k, g (checked s k) = g s) :
    g (stateBefore pub proof messages pub.ops (fusedIndex pub.layout 0)) =
      g (stateBefore pub proof messages pub.ops 275) := by
  obtain ⟨key, opAt⟩ := stage3At30 member layout scripted
  by_cases stopped : (((step pub proof messages 275 (.check key (.stage3 0
      (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)))).run).run
        (stateBefore pub proof messages pub.ops 275)).1 ≠ .ok ()
  · exact stage3Keep30 member layout opAt before stopped g staged_ checked_
  · have passed := not_not.mp stopped
    have fusedAt : fusedIndex pub.layout 0 = 275 + 1 := by
      rw [layout, fusedIndex30]
      exact (fusedIndex30_values member 0 0).1
    have ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (275 + 1))
        (channelStart pub)).1 = .ok () := by
      rw [take_succ_zipIdx pub.ops opAt, runFrom_append_fst, runFrom_cons_fst]
      exact ⟨before, passed, rfl⟩
    rw [fusedAt, (stateBefore_succ pub proof messages pub.ops opAt ran).2]
    exact check_keeps pub proof messages g staged_ checked_ 275 key _ _

end Keep

section Paths

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  (member : r ∈ Key30.rows) (pub : Public)

include member

/-- The path of the fold of the root of the code on a state `s`: the coefficient route, with the
base `2^3` and the flag of the compression digits of the root. -/
theorem foldPath30₀ (s : Replayer) (setup : Array Fq) (vars batch : ℕ) :
    foldPathIn E pub s 0 (fold30 r 0) setup vars batch =
      foldPath E vars batch (fold30 r 0).low 8 (Key30.root r).compressed
        (wordsIn s 0 (fold30 r 0)) (roundsIn s ⟨0, "range.leaf", none⟩)
        (stage2In pub s 0 (fold30 r 0)).fused (finishIn setup s 0 (fold30 r 0)) := by
  obtain ⟨-, -, -, logBasis, -, plain, compressed, -⟩ :=
    key30Root_fields member (layout30_fold r 0 0 0)
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [logBasis]
    rfl
  simp only [foldPathIn, plain, Bool.false_eq_true, ↓reduceIte, based, compressed]

/-- The path of the offloaded fold of the root of the code on a state `s`, with the base `2^3` and
the flag of the compression digits of the root. -/
theorem offloadPath30₀ (s : Replayer) (setup : Array Fq) (vars batch : ℕ) :
    offloadPathIn E pub s 0 (fold30 r 0) setup vars batch =
      offloadPath E vars batch (fold30 r 0).low 8 (Key30.root r).compressed
        (wordsIn s 0 (fold30 r 0)) (roundsIn s ⟨0, "range.leaf", none⟩)
        (stage2In pub s 0 (fold30 r 0)).fused (finishIn setup s 0 (fold30 r 0))
        (firstIn s ⟨0, "stage3.setup_claim", none⟩) (roundsIn s ⟨0, "stage3", none⟩)
        (firstIn s ⟨0, "stage3.prefix_evaluation", none⟩) := by
  obtain ⟨-, -, -, logBasis, -, -, compressed, -⟩ :=
    key30Root_fields member (layout30_fold r 0 0 0)
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [logBasis]
    rfl
  unfold offloadPathIn
  rw [based, compressed]

end Paths

/-- The last check of the range proof of a fold on the coefficient route, as the run of the range
proof on the words of the state. -/
theorem rangeRun_of_stage {pub : Public} {s : Replayer} {level : ℕ} {F : Fold}
    (plain : F.euclidean = false)
    (ranged : ((stageValue pub s (rangeCheckOf level F)).map StageOut.accepts).getD false = true) :
    (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages (roundsIn s ⟨level, "range.leaf", none⟩)
      (wordsIn s level F).image ((wordsIn s level F).point F.low)).isSome = true := by
  rw [rangeCheckOf_plain level F plain] at ranged
  exact ranged

section Range

variable {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}

local notation "cutAt" => stateBefore pub proof messages pub.ops 275

include member layout scripted

/-- The range proof of the code of the root passes on the state before 275, after a run with no
stop before 275 (`fold_facts` with the closed shape of the fold at 275). -/
theorem range30₀ (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ()) :
    (rangeRun 8 (wordsIn (cutAt) 0 (fold30 r 0)).stages (roundsIn (cutAt) ⟨0, "range.leaf", none⟩)
      (wordsIn (cutAt) 0 (fold30 r 0)).image
      ((wordsIn (cutAt) 0 (fold30 r 0)).point (fold30 r 0).low)).isSome = true := by
  obtain ⟨-, foldSk, -⟩ := stage3Fits30_of member
  obtain ⟨-, -, -, -, -, -, -, plain, -⟩ := root30Fits_of member
  obtain ⟨-, -, -, logBasis, -⟩ := key30Root_fields member (layout30_fold r 0 0 0)
  have erased := erased30 layout scripted
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have ranged : ((stageValue pub (cutAt) (rangeCheckOf 0 (fold30 r 0))).map
      StageOut.accepts).getD false = true :=
    (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ 0 (fold30 r 0) shape before).1
  have range := rangeRun_of_stage plain ranged
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [logBasis]
    rfl
  rw [based] at range
  exact range

/-- At a stop of the `fused.end` check on the state before 275 (the fused sum-check of the code of
the root has no result there), the offloaded fold of the code of the root has no result there. -/
theorem offRunNone30 (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (fails : fusedRun (stage2In pub (cutAt) 0 (fold30 r 0)).fused
      (wordsIn (cutAt) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (cutAt) 0 (fold30 r 0)) = none) (plan : SetupPlan) :
    offloadRunIn pub (cutAt) 0 (fold30 r 0) plan = none := by
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
  have setupEq : setup30 r pub 0 = setup := by
    simp [setup30, found]
  have range := range30₀ member layout scripted before
  rw [setupEq] at fails
  obtain ⟨-, -, -, logBasis, -⟩ := key30Root_fields member (layout30_fold r 0 0 0)
  have based : 2 ^ (fold30 r 0).logBasis = 8 := by
    rw [logBasis]
    rfl
  unfold offloadRunIn
  rw [found, Option.bind_some, offloadRun_if, based, ite_eq_left range, fails]
  rfl

end Range

section Cut

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}
  (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}

local notation "cutAt" => stateBefore pub proof messages pub.ops 275

local notation "lastAt" => stateBefore pub proof messages pub.ops (last30 r 0)

include member layout scripted

/-- The cut 275 of the root after a run with no stop before it: `pathAt30` of the root on its last
state is the path of the fold of the code on the state before 275 and the part after the fold on
the last state; this path of the fold has 61 draws; and the path of the offloaded fold of the code
there is this path of the fold and a rest. -/
theorem root30Cut (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ()) :
    pathAt30 E pub (lastAt) r 0 =
        foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
          (fold30 r 0).batch ++ (after30 r 0).path E (lastAt) 0 ∧
      Extract.countDraws (foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch) = 61 ∧
      ∃ rest, offloadPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch = foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0)
          (fold30 r 0).vars (fold30 r 0).batch ++ rest := by
  obtain ⟨-, foldSk, -, -, -, -, heldF, roundsF, -⟩ := stage3Fits30_of member
  obtain ⟨-, -, -, -, -, -, -, -, after23⟩ := root30Fits_of member
  have erased := erased30 layout scripted
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have pathEq : pathAt30 E pub (lastAt) r 0 =
      foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch ++ (after30 r 0).path E (lastAt) 0 :=
    pathAt30_cut E erased 0 ⟨i, a, e, shape⟩ heldF roundsF before
  refine ⟨pathEq, ?_, ?_⟩
  · have total := countDraws_pathAt30 E pub member (lastAt) 0
    have afterDraws := Extract.countDraws_eq_length ((after30 r 0).path E (lastAt) 0)
    rw [After.draws_path, List.length_map, after23] at afterDraws
    rw [pathEq, Extract.countDraws_append, afterDraws] at total
    have eighty : ([84, 78, 69, 82, 78, 93, 93] : List ℕ).getD (↑(0 : Fin 7)) 0 = 84 := rfl
    omega
  · obtain ⟨rest, split⟩ := offloadPath_fold (E := E) (fold30 r 0).vars (fold30 r 0).batch
      (fold30 r 0).low 8 (Key30.root r).compressed (wordsIn (cutAt) 0 (fold30 r 0))
      (roundsIn (cutAt) ⟨0, "range.leaf", none⟩) (stage2In pub (cutAt) 0 (fold30 r 0)).fused
      (finishIn (setup30 r pub 0) (cutAt) 0 (fold30 r 0))
      (firstIn (cutAt) ⟨0, "stage3.setup_claim", none⟩) (roundsIn (cutAt) ⟨0, "stage3", none⟩)
      (firstIn (cutAt) ⟨0, "stage3.prefix_evaluation", none⟩)
      (range30₀ member layout scripted before)
    refine ⟨rest, ?_⟩
    rw [offloadPath30₀ E member, foldPath30₀ E member]
    exact split

/-- A game that runs on the path of the offloaded fold of the code of the root at 275, after a run
with no stop before 275, follows `pathAt30` of the root before its draw `n + 1` for `n < 61`: the
two paths start with the path of the fold of the code on the state before 275, of 61 draws. -/
theorem follows30₀_fold {α : Type} {game : Game α} {result : α}
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (runs : game.Runs (offloadPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0)
      (fold30 r 0).vars (fold30 r 0).batch) result) {n : ℕ} (lt : n < 61) :
    Extract.Follows game (pathAt30 E pub (lastAt) r 0) n := by
  obtain ⟨pathEq, drawsRun, rest, restEq⟩ := root30Cut E member layout scripted before
  rw [restEq] at runs
  rw [pathEq]
  generalize foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
    (fold30 r 0).batch = run at runs drawsRun ⊢
  refine Extract.Follows.of_same (Extract.follows_of_runs runs n) ?_
  show Extract.upto (run ++ rest) n = Extract.upto (run ++ _) n
  rw [Extract.upto_append_of_lt run _ (by omega), Extract.upto_append_of_lt run _ (by omega)]

/-- When the fused sum-check of the code of the root passes on the state before 275, after a run
with no stop before 275, `pathAt30` of the root on its last state is the path of the offloaded
fold of the code on the state before 275 (`offloadPathIn_open`, as in `stage3Open30_false`). -/
theorem pathFull30₀ (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    (opened : (fusedRun (stage2In pub (cutAt) 0 (fold30 r 0)).fused
      (wordsIn (cutAt) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (cutAt) 0 (fold30 r 0))).isSome = true) :
    pathAt30 E pub (lastAt) r 0 = offloadPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0)
      (fold30 r 0).vars (fold30 r 0).batch := by
  obtain ⟨-, -, -, -, -, -, -, plain, -⟩ := root30Fits_of member
  obtain ⟨-, foldSk, -, -, -, -, heldF, roundsF, heldC, rounds3, -⟩ := stage3Fits30_of member
  have erased := erased30 layout scripted
  obtain ⟨i, a, e, shapeSk⟩ := foldShapeAt_sound foldSk
  have shape : foldShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) i a e = true := by
    rw [← foldShape_erase, take_erase erased]
    exact shapeSk
  have ranged : ((stageValue pub (cutAt) (rangeCheckOf 0 (fold30 r 0))).map
      StageOut.accepts).getD false = true :=
    (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ 0 (fold30 r 0) shape before).1
  have pathEq : pathAt30 E pub (lastAt) r 0 =
      foldPathIn E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch ++ (after30 r 0).path E (lastAt) 0 :=
    pathAt30_cut E erased 0 ⟨i, a, e, shape⟩ heldF roundsF before
  have keptC := held_after (pub := pub) (proof := proof) (messages := messages) erased heldC
  have heldσ : firstIn (lastAt) ⟨0, "stage3.setup_claim", none⟩ =
      firstIn (cutAt) ⟨0, "stage3.setup_claim", none⟩ :=
    firstIn_congr (keptC _ List.mem_cons_self).1
  have heldP : firstIn (lastAt) ⟨0, "stage3.prefix_evaluation", none⟩ =
      firstIn (cutAt) ⟨0, "stage3.prefix_evaluation", none⟩ :=
    firstIn_congr (keptC _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  have after0 : after30 r 0 = .stage3 Key30.setupVars := by
    unfold after30
    rw [(fold30_root member).1]
  have rounds3' : roundsIn (cutAt) ⟨0, "stage3", none⟩ =
      roundsFrom (lastAt) ⟨0, "stage3", none⟩ Key30.setupVars :=
    rounds_after erased rounds3 before
  rw [offloadPathIn_open E pub (cutAt) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
    (fold30 r 0).batch plain ranged opened, pathEq, after0]
  show _ ++ stage3At E (lastAt) 0 Key30.setupVars = _
  unfold stage3At
  rw [heldσ, heldP, ← rounds3']

end Cut

/-- The game of the root of a row of `key30.aks` for the numbers `Key30.rootVars`,
`Key30.rootBatch` and the block `2^7` is the game for the numbers `μ`, `batch` and `low` of a
fold, when they are equal (the form of `root30_cast` as an equation of games). -/
theorem root30_castEq {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
    {r : Key30.Row} (member : r ∈ Key30.rows) {μ batch low : ℕ}
    (vars : μ = Key30.rootVars) (batched : batch = Key30.rootBatch) (lowed : low = 7)
    {β : ∀ g, Module.Basis (Fin ((Key30.root r).planes g)) Zq E}
    {stmt : (Key30.root r).Statement E} {challenge : (Key30.root r).Challenge}
    {fits : (Key30.root r).cells ≤ 2 ^ μ}
    {room : (Key30.root r).quotientRoom Key30.quotientDigits₀ ≤ 2 ^ μ}
    {rowsFit : (Key30.root r).rowCount + 1 ≤ 2 ^ batch} {blocked : (Key30.root r).Blocked low}
    {lowShort : low ≤ μ} {support : ℕ → Prop} [DecidablePred support] {bin : Bool}
    {w flat : Table} :
    offloadCheck (Batch.liftedReduction β
        (stmt.over fun p : Fin (2 ^ Key30.setupVars) => flat p) challenge Key30.rootVars
        (Key30.root_sized r member).1 8 Key30.quotientDigits₀ (Key30.root_sized r member).2.1
        Key30.rootBatch (Key30.root_sized r member).2.2.1) 8 support bin w Key30.setupVars flat
        (Batch.codeScan β stmt challenge Key30.rootVars (Key30.root_sized r member).1 8
          Key30.quotientDigits₀ (Key30.root_sized r member).2.1 Key30.rootBatch
          (Key30.root_sized r member).2.2.1 Key30.setupVars flat 7 (Key30.root_blocked r member)
          (by decide)) =
      offloadCheck (Batch.liftedReduction β
        (stmt.over fun p : Fin (2 ^ Key30.setupVars) => flat p) challenge μ fits 8
        Key30.quotientDigits₀ room batch rowsFit) 8 support bin w Key30.setupVars flat
        (Batch.codeScan β stmt challenge μ fits 8 Key30.quotientDigits₀ room batch rowsFit
          Key30.setupVars flat low blocked lowShort) := by
  subst vars batched lowed
  rfl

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

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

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

include member layout scripted

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of the root of `tower30` for the claim of the wire message 1, when it is the root
claim of the state before 275, run on the path of the offloaded fold of the code there to the
result of `offloadRunIn` there, after a run with no stop before 275 (`rootRunsAt30` at 275 with the
closed facts `stage3Fits30`). -/
theorem rootRuns275 (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (cutOf) 0 k)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (cutOf))
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ()) :
    ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0).Runs
      (offloadPathIn E pub (cutOf) 0 (fold30 r 0) (setup30 r pub 0) (fold30 r 0).vars
        (fold30 r 0).batch)
      ((offloadRunIn pub (cutOf) 0 (fold30 r 0) (planOf)).map fun o =>
        ((o.1.1.map Ext.into, o.1.2.into), (o.2.1.map Ext.into, o.2.2.into))) := by
  obtain ⟨-, -, gameSk, drawnSk, setupSk, rootSk, -⟩ := stage3Fits30_of member
  have erased := erased30 layout scripted
  have gameP : gameShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) = true := by
    rw [← gameShape_erase, take_erase erased]
    exact gameSk
  have drawnP : drawnShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0).groups = true := by
    rw [← drawnShape_erase, take_erase erased]
    exact drawnSk
  exact rootRunsAt30 member block block₁ block₂ block₃ block₄ block₅ block₆ blockL aligned points
    values expanded (rootFrame_on erased rootSk) gameP drawnP
    (joined_roundsAt erased 275 _ _ _ setupSk) drawnSame claimed before

omit [Fintype Coord] [DecidableEq Coord] in
/-- The checks of the root of `tower30` for the claim of the wire message 1, when it is the root
claim of the state before 275, have `Guards` on `pathAt30` of the root up to each stage `K`, after
a run with no stop before 275: `offloadCheck_guards` on the game of `key30_root_before` at 275,
whose run on the path of the offloaded fold of the code gives the claim of the fused sum-check,
then the casts `root30_castEq` and `scan30_game`. -/
theorem guards30₀ (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (cutOf) 0 k)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (cutOf))
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ()) (K : ℕ) :
    Guards E (plain30 r 0) K
      ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0)
      (pathAt30 E pub (lastOf 0) r 0) (first30 0) 0 := by
  obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
  have found' : pub.setupFor (fold30 r 0).setupCount = some (setup30 r pub 0) := by
    simp [setup30, found]
  obtain ⟨-, -, gameSk, drawnSk, setupSk, rootSk, -, -, -, rounds3, -⟩ := stage3Fits30_of member
  obtain ⟨vars28, batch5, low7, logBasis, -, plain, -⟩ :=
    key30Root_fields member (layout30_fold r 0 0 0)
  have rootF := key30Root_fold member (layout30_fold r 0 0 0)
  have fits := root30Plain_of member
  have erased := erased30 layout scripted
  have gameP : gameShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0) = true := by
    rw [← gameShape_erase, take_erase erased]
    exact gameSk
  have drawnP : drawnShape (pub.ops.zipIdx.toList.take 275) 0 (fold30 r 0).groups = true := by
    rw [← drawnShape_erase, take_erase erased]
    exact drawnSk
  have frame := rootFrame_on erased rootSk
  have setupShape := joined_roundsAt erased 275 _ _ _ setupSk
  obtain ⟨pathEq, drawsRun, rest, restEq⟩ :=
    root30Cut E member layout scripted (proof := placedProof) (messages := placedMsgs) before
  have range := range30₀ member layout scripted before
  have st : LevelState (cutOf) 0 (fold30 r 0) :=
    level_state pub placedProof placedMsgs _ (channelStart_fresh pub) (channelStart_empty pub) _ 0
      (fold30 r 0) gameP (aligned_take placedMsgs _ 275 _ aligned) before
  obtain ⟨e3, shaped3⟩ := roundsAt_sound setupShape
  obtain ⟨-, lengths3, -⟩ := rounds_facts pub placedProof placedMsgs _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ Key30.setupVars 2 e3 shaped3
    (aligned_take placedMsgs _ 275 _ aligned) before
  have rounds3' : roundsIn (cutOf) ⟨0, "stage3", none⟩ =
      roundsFrom (lastOf 0) ⟨0, "stage3", none⟩ Key30.setupVars :=
    rounds_after erased rounds3 before
  have setupLengths : ∀ x ∈ roundsFrom (lastOf 0) ⟨0, "stage3", none⟩ Key30.setupVars,
      x.1.length = 2 := by
    rw [← rounds3']
    exact lengths3
  have after0 : after30 r 0 = .stage3 Key30.setupVars := by
    unfold after30
    rw [(fold30_root member).1]
  have v28 : (fold30 r 0).vars = 28 := vars28
  have s23 : Key30.setupVars = 23 := rfl
  have length : (wordsIn (cutOf) 0 (fold30 r 0)).tau0.length = (fold30 r 0).vars := by
    show (recordedIn (cutOf) ⟨0, "tau0", none⟩).toList.length = _
    rw [Array.length_toList]
    exact st.vars
  have arities : (productStages (fold30 r 0).logBasis).map (·.1) = rangeArities 8 := by
    rw [logBasis]
    rfl
  have leafEq : leafDegree (fold30 r 0).logBasis = rangeLeaf 8 := by
    rw [logBasis]
    rfl
  have rooted := (key30_rootLink_before (E := E) pub placedProof member before
    (layout30_fold r 0 0 0) frame.weights (fun g => 3 + g.val) frame.pointAt
    frame.pointFresh frame.pointAfter frame.pointKept frame.openingsAt frame.openingsFresh
    frame.openingsAfter frame.openingsKept points values (setup30 r pub 0)).2
  have runs := key30_root_before (E := E) r member pub placedProof aligned
    (layout30_fold r 0 0 0) gameP setupShape drawnP before rfl found' (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    (fun k i => by simp only [challenge30₀, Equiv.symm_apply_apply, drawnSame]) 0
    (Shape.pad (Batch.shape (Key30.level₁ r) 0) (flat30 pub))
  rw [restEq, foldPath30₀ E member] at runs
  have same := root30_over r pub (rootClaimIn30 (E := E) r pub (cutOf)) rooted
  rw [← claimed] at same
  have game := scan30_game (tower) (tower30_shared member pub) (point.wire 1)
    (fun g i => challenge30₀ r pub placedProof placedMsgs ⟨g, i⟩)
    ((Key30.root r).gaps Key30.quotientDigits₀).support (Key30.root r).compressed 0 same
  have guardsF := offloadCheck_guards (plain := plain30 r 0) (K := K) _ 8 _ _ 0 _ _ _
    (by rfl) (by rfl) (by exact rootF.low.symm) (wordsIn (cutOf) 0 (fold30 r 0))
    (roundsIn (cutOf) ⟨0, "range.leaf", none⟩) (stage2In pub (cutOf) 0 (fold30 r 0)).fused
    (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0)) length
    ((productsIn_arities _ _ _).trans arities) st.stages (st.leaf plain).2.1
    (fun x inside => ((st.leaf plain).2.2 x inside).trans leafEq) range st.fusedCount
    st.fusedLengths (by rw [v28]; decide) runs
    (firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩)
    (roundsFrom (lastOf 0) ⟨0, "stage3", none⟩ Key30.setupVars)
    (firstIn (lastOf 0) ⟨0, "stage3.prefix_evaluation", none⟩) (length_roundsFrom _ _ _)
    (by decide) setupLengths (k := 2) (index := 0) (D := 61)
    (by rw [← foldPath30₀ E member]; exact drawsRun)
    (fun k' i n marked _ high => by
      have := plain30_in₀ fits marked
      rw [v28] at high
      omega)
    (fun k' i n marked low high => by
      have := plain30_in₀ fits marked
      rw [v28] at low
      omega)
    (fun n marked => by
      have := plain30_in₀ fits marked
      omega)
    (fun n marked => by
      have := plain30_in₀ fits marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_in₀ fits marked
      rw [s23] at high
      omega)
    (fun n marked => by
      have := plain30_in₀ fits marked
      rw [s23] at this
      omega)
  have pathG : pathAt30 E pub (lastOf 0) r 0 =
      foldPath E (fold30 r 0).vars (fold30 r 0).batch (fold30 r 0).low 8 (Key30.root r).compressed
          (wordsIn (cutOf) 0 (fold30 r 0)) (roundsIn (cutOf) ⟨0, "range.leaf", none⟩)
          (stage2In pub (cutOf) 0 (fold30 r 0)).fused
          (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0)) ++
        Move.recv ((firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩).into : E) ::
          stage3Path E (firstIn (lastOf 0) ⟨0, "stage3.setup_claim", none⟩)
            (roundsFrom (lastOf 0) ⟨0, "stage3", none⟩ Key30.setupVars)
            (firstIn (lastOf 0) ⟨0, "stage3.prefix_evaluation", none⟩) := by
    rw [pathEq, after0, foldPath30₀ E member]
    rfl
  rw [pathG]
  exact guards_of_eq (game.trans (root30_castEq member vars28 batch5 low7)) guardsF

include fit

/-- A stop at 275 where the end check of the fused sum-check of the root fails on the state before
275 is impossible (`stage3Cut30_false` with the plain rounds of the root up to the stage 62,
`Summed30At … 62 0`, in place of `SummedBefore30`): the checks of the root run to `none` on the
path of the fold and `σ` (`offloadPathIn_cut`), the game reads `v_W` and `σ` of the wire message
63 after the draw 60, and the link of the root in `accepts` needs `some`. -/
theorem stage3CutAt30_false (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (summed62 : Summed30At pub placedProof placedMsgs wires 62 0)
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
      (fun j le => wired j (by omega)) 0 summed62 (by decide))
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

/-- The plain rounds of the root at a stage `K` from 35 to 85: after a run with no stop before
`limitAt K` and before 275, when the claim of the wire message 1 is the root claim of the state
before 275 and the checks of the root follow `pathAt30` of the root up to `K`, `Summed30At … K 0`
holds (`summed30_tier` with `guards30₀`, the fold challenges of the replay at the stage 1 and the
link of the root in `accepts`). -/
theorem summed30₀_at (slots : 28 ≤ Fintype.card Coord) (injective : Function.Injective block)
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    (drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (cutOf) 0 k)
    (claimed : (point.wire 1).data.claim = rootClaimIn30 r pub (cutOf))
    (before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok ())
    {K : ℕ} (ran : ranTo K) (low : 35 ≤ K) (high : K ≤ 85)
    (follows : Extract.Follows
      ((zeroth).check (point.wire 1) (challenge30₀ r pub placedProof placedMsgs) 0)
      (pathAt30 E pub (lastOf 0) r 0) (K - first30 0)) :
    Summed30At pub placedProof placedMsgs wires K 0 := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have guards := guards30₀ member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL aligned points values expanded drawnSame claimed before K
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₀ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective (answered 1 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 1 ≤ K by omega) ran)
  obtain ⟨start, -, finish, -⟩ := zeroth30_numbers (tower) (tower30_shared member pub)
  have challenged : (zeroth).challenge point = challenge30₀ r pub placedProof placedMsgs :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  have first2 : first30 (0 : Fin 7) = 2 := rfl
  obtain ⟨-, ⟨-, -, r2, v, ρ, sv, gameEq, -⟩, -⟩ := accepts
  exact summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆
    blockL slots (ℓ := 0) (K := K) ran (by omega) (fun j _ => wired j (by omega))
    (fun j _ => answered j (by omega)) (T := zeroth) (source := 0) start rfl finish
    (by omega) (by omega) (by omega) rfl follows challenged gameEq guards

/-- The plain rounds of the root in the form of the level lemma `summed₀` of
`summedBefore30_wires`: on the bytes `bytesOf30` of the wire messages `wires` with `Fit30`,
`Responds30`, the work event `Worked30` and the pools `PoolsBefore30`, and a transcript of
`tower30` that `Key30.Tower.accepts` accepts, whose wire messages are `wires` and whose answers are
`reply30` on the replay, a run with no stop before `limitAt k`, and from the stage 1 the claim of
the wire message 1 that is the root claim of the replay, give `Summed30At … k 0`. Before the stage
35 no plain round is there. From the stage 35 the run has no stop before 275, the checks of the
root follow `pathAt30` of the root up to the stage 62 on the path of the code (`follows30₀_fold`),
and from the stage 63 the end check of the fused sum-check holds on the state before 275 (else
`stage3CutAt30_false` with the stages up to 62) and the checks run on `pathAt30` of the root
(`pathFull30₀`). -/
theorem summed30₀ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective : Function.Injective block) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3)
    (expanded : (pub.setupFor (fold30 r 0).setupCount).isSome)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point) :
    ∀ k, (ranTo k) → (1 ≤ k → (point.wire 1).data.claim = (noteOf).claim) →
      Summed30At pub placedProof placedMsgs wires k 0 := by
  intro k ran claimed
  have fits := root30Plain_of member
  have first2 : first30 (0 : Fin 7) = 2 := rfl
  by_cases early : k < 35
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_in₀ fits marked
      omega
  have erased := erased30 layout scripted
  have lower := limitAt30_lower member erased (k := 35) (by decide)
  have mono := limitAt_mono pub.ops.toList (show 35 ≤ k by omega)
  have work := fits.2
  have before : (runFrom pub placedProof placedMsgs (pub.ops.zipIdx.toList.take 275)
      (channelStart pub)).1 = .ok () := by
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 109 < i → 275 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have claim275 : (point.wire 1).data.claim = rootClaimIn30 r pub (cutOf) :=
    (claimed (by omega)).trans (stage3Kept30 member layout scripted before
      (rootClaimIn30 (E := E) r pub) (fun _ _ _ => rfl) (fun _ _ => rfl))
  have drawnSame : ∀ k, drawnCarrier (Key30.root r) (fused30 pub placedProof placedMsgs 0) 0 k =
      drawnCarrier (Key30.root r) (cutOf) 0 k := fun k =>
    stage3Kept30 member layout scripted before (fun t => drawnCarrier (Key30.root r) t 0 k)
      (fun _ _ _ => rfl) (fun _ _ => rfl)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have runsZ := rootRuns275 member layout scripted block block₁ block₂ block₃ block₄ block₅ block₆
    blockL aligned points values expanded drawnSame claim275 before
  have summed62 : ∀ K, (ranTo K) → 35 ≤ K → K ≤ 62 →
      Summed30At pub placedProof placedMsgs wires K 0 := fun K ranK low high =>
    summed30₀_at member layout scripted fit block block₁ block₂ block₃ block₄ block₅ block₆ blockL
      slots injective long wired answered points values expanded accepts drawnSame claim275 before
      ranK low (by omega) (follows30₀_fold E member layout scripted before runsZ (by omega))
  rcases le_or_gt k 62 with small | big
  · exact summed62 k ran (by omega) small
  have ran62 := ranTo_mono pub placedProof placedMsgs (show 62 ≤ k by omega) ran
  have opened : (fusedRun (stage2In pub (cutOf) 0 (fold30 r 0)).fused
      (wordsIn (cutOf) 0 (fold30 r 0)).rounds
      (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0))).isSome = true := by
    cases fz : fusedRun (stage2In pub (cutOf) 0 (fold30 r 0)).fused
        (wordsIn (cutOf) 0 (fold30 r 0)).rounds
        (finishIn (setup30 r pub 0) (cutOf) 0 (fold30 r 0)) with
    | none =>
        have runsNone := runsZ
        rw [offRunNone30 member layout scripted expanded before fz] at runsNone
        exact (stage3CutAt30_false member layout scripted fit block block₁ block₂ block₃ block₄
          block₅ block₆ blockL slots injective long wired answered
          (summed62 62 ran62 (by decide) le_rfl) accepts before fz runsNone).elim
    | some _ => rfl
  obtain ⟨K, hK⟩ : ∃ K, K = min k 85 := ⟨_, rfl⟩
  have ranK : ranTo K := ranTo_mono pub placedProof placedMsgs (by omega) ran
  have summedK := summed30₀_at member layout scripted fit block block₁ block₂ block₃ block₄ block₅
    block₆ blockL slots injective long wired answered points values expanded accepts drawnSame
    claim275 before ranK (by omega) (by omega)
    (by
      rw [pathFull30₀ E member layout scripted before opened]
      exact Extract.follows_of_runs runsZ _)
  rcases le_or_gt k 85 with small' | big'
  · rw [show k = K by omega]
    exact summedK
  · exact summed30At_extend summedK fun k' i n marked => by
      have := plain30_in₀ fits marked
      omega

end Stop

end NightstreamFPrime.Spec.Compression.Akita.Replay
