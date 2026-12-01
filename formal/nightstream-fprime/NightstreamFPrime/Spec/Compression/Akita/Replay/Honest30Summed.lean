import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestTwinGuards
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Twin
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Fused

/-! The plain sum-check rounds of the levels 1 and 2 of a row of `key30.aks` on the bytes of given
wire messages, in the first-stop form (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`;
ePrint 2026/1983, revision of 2026-11-23, Figure 4, step 4, Theorem 3.3 and Section 10.3).

- `plainIn30`: the closed facts of the plain rounds of `sends30 r ℓ`: their stages, the index 0
  and their number of elements. `workIn30`: the closed facts of the works of the first plain round
  of the levels 1 and 2 against their range checks.
- `summed30At_extend`, `summed30At_of_late`: `Summed30At` for a later stage when no plain round is
  after the earlier stage, and for a stage before each plain round.
- `summed30_tier`: for the checks of a level whose game on the transcript ends in `some _`, that
  follow `pathAt30` of the level up to the stage `K` and that have `Guards` on it, `Summed30At` at
  `K` (`sendsTwin_tier`, `summed30At_of_sends`).
- `summed30₁`, `summed30₂`: on the bytes `bytesOf30` of wire messages with `Fit30`, `Responds30`,
  the work event and the pools, and a transcript that `Key30.Tower.accepts` accepts, a run with
  no stop before `limitAt k` gives `Summed30At … k ℓ` for the levels 1 and 2. The run has no stop
  before the `fused.end` of the level (`ranBefore_extend30`), so the checks of the level run on the
  path of the fold of the code (`key30_level1_before`, `key30_pack_before`) and have `Guards` on it
  (`foldCheck_guards`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows Guards Sends

/-- The plain rounds of `sends30 r ℓ` are at the stages from `lo` to `hi`, at the index 0, with
`n` elements. -/
def plainIn30 (r : Key30.Row) (ℓ : Fin 7) (lo hi n : ℕ) : Prop :=
  ∀ x ∈ sends30 r ℓ, x.kind = .plain → lo ≤ x.stage ∧ x.stage ≤ hi ∧ x.index = 0 ∧ x.count = n

instance (r : Key30.Row) (ℓ : Fin 7) (lo hi n : ℕ) : Decidable (plainIn30 r ℓ lo hi n) := by
  unfold plainIn30
  infer_instance

theorem plainIn30_w26_1 : plainIn30 Key30.w26 1 142 165 3 := by decide +kernel

theorem plainIn30_w27_1 : plainIn30 Key30.w27 1 142 165 3 := by decide +kernel

theorem plainIn30_w26_2 : plainIn30 Key30.w26 2 215 235 3 := by decide +kernel

theorem plainIn30_w27_2 : plainIn30 Key30.w27 2 215 235 3 := by decide +kernel

/-- The works of the stages of the first plain round of the levels 1 and 2 are after the range
checks of the level (447 and 676), and the numbers of variables of the folds 1 and 2. -/
def workIn30 (r : Key30.Row) : Prop :=
  447 < (stageTable30 r).work 142 ∧ 676 < (stageTable30 r).work 215 ∧ (fold30 r 1).vars = 24 ∧
    (fold30 r 2).vars = 21

instance (r : Key30.Row) : Decidable (workIn30 r) := by
  unfold workIn30
  infer_instance

theorem workIn30_w26 : workIn30 Key30.w26 := by decide +kernel

theorem workIn30_w27 : workIn30 Key30.w27 := by decide +kernel

theorem workIn30_of {r : Key30.Row} (member : r ∈ Key30.rows) : workIn30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact workIn30_w26
  · exact workIn30_w27

theorem plainIn30_of₁ {r : Key30.Row} (member : r ∈ Key30.rows) : plainIn30 r 1 142 165 3 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact plainIn30_w26_1
  · exact plainIn30_w27_1

theorem plainIn30_of₂ {r : Key30.Row} (member : r ∈ Key30.rows) : plainIn30 r 2 215 235 3 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact plainIn30_w26_2
  · exact plainIn30_w27_2

/-- A plain round of `plain30 r ℓ` under `plainIn30`. -/
theorem plain30_in {r : Key30.Row} {ℓ : Fin 7} {lo hi n : ℕ} (fits : plainIn30 r ℓ lo hi n)
    {k i n' : ℕ} (marked : plain30 r ℓ k i n') : lo ≤ k ∧ k ≤ hi ∧ i = 0 ∧ n' = n := by
  obtain ⟨x, listed, kind, stage, index, count⟩ := marked
  obtain ⟨low, high, zero, counted⟩ := fits x listed kind
  subst stage index count
  exact ⟨low, high, zero, counted⟩

section Summed

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message} {wires : ℕ → Key30.Wire r E}

/-- `Summed30At` at a later stage `k`, when no plain round of the level is after `K`. -/
theorem summed30At_extend {K k : ℕ} {ℓ : Fin 7} (summed : Summed30At pub proof messages wires K ℓ)
    (bounded : ∀ k' i n, plain30 r ℓ k' i n → k' ≤ K) :
    Summed30At pub proof messages wires k ℓ := by
  intro j _ i n m marked found
  exact summed j (by have := bounded _ _ _ marked; omega) i n m marked found

/-- `Summed30At` at a stage `k` before each plain round of the level. -/
theorem summed30At_of_late {k : ℕ} {ℓ : Fin 7}
    (late : ∀ k' i n, plain30 r ℓ k' i n → k < k' ∧ first30 ℓ < k') :
    Summed30At pub proof messages wires k ℓ := by
  intro j below i n m marked _
  have := late _ _ _ marked
  omega

end Summed

section Fold

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}

local notation "lastOf" ℓ =>
  stateBefore pub proof messages pub.ops (last30 r ℓ)

include member layout scripted

omit [Fintype E] [DecidableEq E] in
/-- After a run with no stop before the `fused.end` of a level `ℓ` from 1, the path of the fold
of the code has the draws `foldDraws30` of the level. -/
theorem foldDraws30_eq {ℓ : Fin 7} (positive : ℓ.val ≠ 0)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ()) :
    Extract.countDraws (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
      (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) = foldDraws30.getD ℓ 0 := by
  have total := countDraws_pathAt30 E pub member (lastOf ℓ) ℓ
  have afterDraws := Extract.countDraws_eq_length ((after30 r ℓ).path E (lastOf ℓ) ℓ)
  rw [After.draws_path, List.length_map] at afterDraws
  rw [pathAt30_ranged E member layout scripted ℓ before, Extract.countDraws_append,
    afterDraws] at total
  obtain ⟨-, -, -, -, after, -⟩ := fusedFits30_of member positive
  omega

omit [Fintype E] [DecidableEq E] in
/-- A game that runs on the path of the fold of the code of a level `ℓ` from 1, after a run with
no stop before its `fused.end`, follows `pathAt30` of the level before each draw `n` of the
fold. -/
theorem follows30_fold {α : Type} {game : Game α} {ℓ : Fin 7} (positive : ℓ.val ≠ 0)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    {result : α} (runs : game.Runs (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ
      (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) result) {n : ℕ}
    (lt : n < foldDraws30.getD ℓ 0) :
    Extract.Follows game (pathAt30 E pub (lastOf ℓ) r ℓ) n := by
  have same : Extract.Same n (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
      (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) (pathAt30 E pub (lastOf ℓ) r ℓ) := by
    rw [pathAt30_ranged E member layout scripted ℓ before]
    exact (Extract.upto_append_of_lt _ _
      (by rw [foldDraws30_eq E member layout scripted positive before]; exact lt)).symm
  exact Extract.Follows.of_same (Extract.follows_of_runs runs n) same

omit [Fintype E] [DecidableEq E] in
/-- The counts of the fold of the code of a level `ℓ` on the coefficient route, after a run with
no stop before its `fused.end` (`level_state`): `τ_0`, the rounds of the product stages and of the
leaf stage, and the rounds of the fused sum-check. -/
theorem words30_fold {ℓ : Fin 7}
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (plain : (fold30 r ℓ).euclidean = false) :
    (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).tau0.length = (fold30 r ℓ).vars ∧
      (∀ S ∈ (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).stages,
        S.rounds.length = (fold30 r ℓ).vars ∧ ∀ x ∈ S.rounds, x.1.length = S.arity) ∧
      (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "range.leaf", none⟩).length =
        (fold30 r ℓ).vars ∧
      (∀ x ∈ roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "range.leaf", none⟩,
        x.1.length = leafDegree (fold30 r ℓ).logBasis) ∧
      (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).rounds.length = (fold30 r ℓ).vars ∧
      ∀ x ∈ (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).rounds, x.1.length = 3 := by
  have st : LevelState (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) :=
    level_state pub proof messages _ (channelStart_fresh pub) (channelStart_empty pub) _ ℓ
      (fold30 r ℓ) ((levels30_of member layout scripted) ℓ).game
      (aligned_take messages _ (fusedIndex pub.layout ℓ) _ aligned) before
  refine ⟨?_, st.stages, (st.leaf plain).2.1, (st.leaf plain).2.2, st.fusedCount,
    st.fusedLengths⟩
  show (recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "tau0", none⟩).toList.length = _
  rw [Array.length_toList]
  exact st.vars

omit [Fintype E] [DecidableEq E] in
/-- The range proof of the code of a level `ℓ` on the coefficient route passes after a run with no
stop before its `fused.end` (`fold_facts`). -/
theorem range30_fold {ℓ : Fin 7}
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (plain : (fold30 r ℓ).euclidean = false) :
    (rangeRun (2 ^ (fold30 r ℓ).logBasis)
      (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).stages
      (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "range.leaf", none⟩)
      (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).image
      ((wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).point
        (fold30 r ℓ).low)).isSome = true := by
  obtain ⟨i, a, e, shape⟩ := ((levels30_of member layout scripted) ℓ).shape
  have ranged := (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape before).1
  rw [rangeCheckOf_plain ℓ (fold30 r ℓ) plain] at ranged
  exact ranged

/-- `foldCheck_guards` on `pathAt30` of a level `ℓ` from 1 on the coefficient route, after a run
with no stop before its `fused.end`: the checks of the fold for a reduction `R` with the numbers of
the fold, bound with a continuation `f` that ends after `none`, that run on the path of the fold of
the code, have `Guards` on `pathAt30` of the level, when the stages of the part before the fused
sum-check have no plain round, the plain rounds of the fused sum-check have 4 coefficients, the
stage of `v_W` has no plain round at the index 0, and each result of `f` has `Guards` on the part
after the fold. -/
theorem guards30_fold {ℓ : Fin 7} (positive : ℓ.val ≠ 0) {K : ℕ} {β : Type}
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (plain : (fold30 r ℓ).euclidean = false) {b low : ℕ} {bin : Bool}
    (based : 2 ^ (fold30 r ℓ).logBasis = b) (lowEq : (fold30 r ℓ).low = low)
    (compressed : (fold30 r ℓ).compressed = bin)
    (arities : (productStages (fold30 r ℓ).logBasis).map (·.1) = rangeArities b)
    (leaf : leafDegree (fold30 r ℓ).logBasis = rangeLeaf b) (counted : 0 < (fold30 r ℓ).vars)
    (R : Reduction E) (support : ℕ → Prop) [DecidablePred support] (w : Table)
    (varsEq : R.vars = (fold30 r ℓ).vars) (batchEq : R.batch = (fold30 r ℓ).batch)
    (lowR : R.low = low) {result : Option (List E × E)}
    (runs : (foldCheck R b support bin w).Runs (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ
      (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) result)
    (f : Option (List E × E) → Game (Option β)) (killed : f none = .pure none)
    (prefixFree : ∀ k' i n, plain30 r ℓ k' i n → first30 ℓ ≤ k' →
      k' + (fold30 r ℓ).vars < first30 ℓ + foldDraws30.getD ℓ 0 → False)
    (degreed : ∀ k' i n, plain30 r ℓ k' i n →
      first30 ℓ + foldDraws30.getD ℓ 0 ≤ k' + (fold30 r ℓ).vars →
      k' < first30 ℓ + foldDraws30.getD ℓ 0 → n = 3)
    (free : ∀ n, ¬ plain30 r ℓ (first30 ℓ + foldDraws30.getD ℓ 0) 0 n)
    (later : ∀ x, Guards E (plain30 r ℓ) K (f x) ((after30 r ℓ).path E (lastOf ℓ) ℓ)
      (first30 ℓ + foldDraws30.getD ℓ 0) 1) :
    Guards E (plain30 r ℓ) K ((foldCheck R b support bin w).bind f)
      (pathAt30 E pub (lastOf ℓ) r ℓ) (first30 ℓ) 0 := by
  obtain ⟨length, shaped, count, lengths, fusedCount, fusedLengths⟩ :=
    words30_fold member layout scripted before aligned plain
  have range := range30_fold member layout scripted before plain
  rw [based, lowEq] at range
  have drawsRun := foldDraws30_eq E member layout scripted positive before
  have pathEq : foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
      (fold30 r ℓ).vars (fold30 r ℓ).batch =
      foldPath E (fold30 r ℓ).vars (fold30 r ℓ).batch low b bin
        (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ))
        (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "range.leaf", none⟩)
        (stage2In pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).fused
        (finishIn (setup30 r pub ℓ) (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)) := by
    simp only [foldPathIn, plain, Bool.false_eq_true, ↓reduceIte, based, lowEq, compressed]
  rw [pathEq] at runs drawsRun
  rw [pathAt30_ranged E member layout scripted ℓ before, pathEq]
  exact foldCheck_guards R b support bin w varsEq batchEq lowR
    (wordsIn (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ))
    (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "range.leaf", none⟩)
    (stage2In pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).fused
    (finishIn (setup30 r pub ℓ) (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)) length
    ((productsIn_arities _ _ _).trans arities) shaped count
    (fun x inside => (lengths x inside).trans leaf) range fusedCount fusedLengths counted runs f
    killed ((after30 r ℓ).path E (lastOf ℓ) ℓ) (by rw [drawsRun]; exact prefixFree)
    (by rw [drawsRun]; exact degreed) (by rw [drawsRun]; exact free)
    (by rw [drawsRun]; exact later)

end Fold

section Tier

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

local notation "replyAt" k =>
  reply30 E r block block₁ block₂ block₃ block₄ block₅ block₆ blockL k
    (stateBefore pub placedProof placedMsgs pub.ops (limitAt pub.ops.toList k))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

local notation "lastOf" ℓ =>
  stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)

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

local notation "code₂" =>
  (CodeSlot.open Common.open64 Common.open64_fits :
    CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (Key30.level₂ r)))))

local notation "second" =>
  Extract.liftFold (Key30.Tower.β₂ tower) (Key30.Tower.key₂ tower) (Key30.Tower.openKey₂ tower)
    (Key30.Tower.claim₂ tower) (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) (Key30.Tower.block₂ tower)
    code₂ Extract.Page.read 51 (Tier.finish (first))

include member layout scripted fit

omit [DecidableEq E] in
/-- The plain rounds of a level `ℓ` up to the stage `K`: on the bytes `bytesOf30` of the wire
messages `wires`, after a run with no stop before `limitAt K`, for checks `T` of the level whose
game on the transcript ends in `some _`, that follow `pathAt30` of the level on its last state up
to the stage `K`, and that have `Guards` on it, the plain rounds of the wire messages have
`Summed30At … K ℓ` (`sendsTwin_tier`). -/
theorem summed30_tier (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} {K : ℕ} (ran : ranTo K)
    (inside : K ≤ 587) (wired : ∀ j ≤ K, point.wire j = wires j)
    (answered : ∀ j < K, point.reply j = some (replyAt j))
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak β Source : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E) (Option β) Source}
    {c : (b : Block) → Ring b} {source : Source} {result : β} {a b : ℕ}
    (start : T.start = a) (firstAt : a + 1 = first30 ℓ) (finish : T.finish = b)
    (low : first30 ℓ ≤ K) (covered : K < b) (long : b ≤ point.rest.length)
    (reader : T.read = Extract.Page.read)
    (follows : Extract.Follows (T.check (point.wire a) c source) (pathAt30 E pub (lastOf ℓ) r ℓ)
      (K - first30 ℓ))
    (challenged : T.challenge point = c) (game : T.game source point = .pure (some result))
    (guards : Guards E (plain30 r ℓ) K (T.check (point.wire a) c source)
      (pathAt30 E pub (lastOf ℓ) r ℓ) (first30 ℓ) 0) :
    Summed30At pub placedProof placedMsgs wires K ℓ := by
  subst start finish
  have runsB := (Extract.Tier.game_eq_pure_iff T source point rfl (some result)).mp game
  rw [challenged] at runsB
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have honest := fit_pathAt30 pub Extract.Page.read point.wire (plain30 r ℓ) (lastOf ℓ) (K := K)
    member ℓ fun x listed => back30 layout scripted fit ran (wire := point.wire) wired listed
      (List.all_eq_true.mp checked.2 x listed)
  rw [← reader, ← firstAt] at honest
  rw [← firstAt] at guards
  have sends := sendsTwin_tier (T := T) (c := c) (source := source) (result := result) long
    (by omega) covered (by rw [firstAt]; exact follows) runsB honest
    (fun j below C c' at_ answer found finite nonempty => samples30 member layout scripted block
      block₁ block₂ block₃ block₄ block₅ block₆ blockL slots inside ℓ answered ran j
      (by omega) C c' at_ answer (by rw [← firstAt]; exact found) finite nonempty) guards
  rw [reader, firstAt] at sends
  exact summed30At_of_sends low wired sends

omit fit [Fintype Coord] [DecidableEq Coord] in
/-- Level 1 after a run with no stop before its `fused.end`: the checks of level 1 of `tower30`
for the claim of level 1 of the wire message 87 (the claim of level 1 of the replay) and the fold
challenges of the replay run on the path of the fold of the code (`key30_level1_before`), and they
have `Guards` on `pathAt30` of level 1 (`guards30_fold`). -/
theorem twin30₁ (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) (channelStart pub)).1 = .ok ())
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ = offClaimIn r pub
      (fused30 pub placedProof placedMsgs 0) (fused30 pub placedProof placedMsgs 1)) (K : ℕ) :
    (∃ result, ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1) (setup30 r pub 1)
        (fold30 r 1).vars (fold30 r 1).batch) result) ∧
    Guards E (plain30 r 1) K
      ((first).check (point.wire 87) (challenge30₁ r pub placedProof placedMsgs) 0)
      (pathAt30 E pub (lastOf 1) r 1) (first30 1) 0 := by
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨at0, at1, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at0 at1
  have frame : OffFrame pub.ops (fusedIndex pub.layout 0) 277 278 279
      (fusedIndex pub.layout 1) := by
    rw [at0, at1]
    exact frames.off
  have off : OffloadAt pub.ops 0 (fold30 r 0) (SetupPlan.ofBatch (Key30.root r) (groupOrder 3)
      (fold30 r 0).low 3) Key30.setupVars (fusedIndex pub.layout 0) := by
    rw [layout]
    exact (script30 member (layout ▸ scripted)).2.2.2.1
  have levels := levels30_of member layout scripted
  have game₀ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) 0
      (fold30 r 0) = true := (levels 0).game
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have drawn₁ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1).groups = true := (levels 1).drawn
  have found : pub.setupFor (fold30 r 1).setupCount = some (setup30 r pub 1) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have rooted := (key30_offLink_before (E := E) pub placedProof member aligned before
    (layout30_fold r zMax rice 0) game₀ off.setup frame.prefixOne frame.valueOne
    (layout30_fold r zMax rice 1) frame.weights frame.setupAt frame.pointAt frame.openingsAt
    frame.setupBefore frame.pointBefore frame.openingsBefore frame.setupAfter frame.pointAfter
    frame.openingsAfter frame.setupHeld frame.pointHeld frame.openingsHeld frame.setupFresh
    frame.pointFresh frame.openingsFresh frame.setupKept frame.pointKept frame.openingsKept
    (setup30 r pub 1)).2
  obtain ⟨fits₁, room, rowsFit, runs⟩ := key30_level1_before (E := E) member pub placedProof
    aligned (layout30_fold r zMax rice 1) game₁ drawn₁ before rfl found (fun _ => basis E)
    (fun _ t => basis_apply t) (fun g i => challenge30₁ r pub placedProof placedMsgs ⟨g, i⟩)
    (fun k i => by simp only [challenge30₁, Equiv.symm_apply_apply]) 0
  obtain ⟨-, -, -, based, low, vars, batched, plain, compressed, arities, leaf, -, -⟩ :=
    layout30_level1 member (layout30_fold r zMax rice 1)
  have fits := plainIn30_of₁ member
  have first88 : first30 (1 : Fin 7) = 88 := rfl
  have draws78 : foldDraws30.getD ((1 : Fin 7) : ℕ) 0 = 78 := rfl
  have vars24 : (fold30 r 1).vars = 24 := by
    rw [vars]
    rfl
  have guards := guards30_fold E member layout scripted (ℓ := 1) (by decide) (K := K) before
    aligned plain based low compressed arities leaf (by rw [vars24]; decide) _ _ _ (by rfl)
    (by rfl) (by rfl) runs Game.pure rfl
    (by
      intro k' i n marked _ high
      have := plain30_in fits marked
      rw [vars24, first88, draws78] at high
      omega)
    (by
      intro k' i n marked _ _
      exact (plain30_in fits marked).2.2.2)
    (by
      intro n marked
      have := plain30_in fits marked
      rw [first88, draws78] at this
      omega)
    (fun x => guards_pure x _ _ _)
  rw [game_bind_pure] at guards
  have rooted' : batchStatementFor (E := E) (Key30.level₁ r) (setup30 r pub 1)
      (claimPointIn (fused30 pub placedProof placedMsgs 1) 1)
      (dataIn pub (fused30 pub placedProof placedMsgs 1) 1)
      key30Source₁ (rowsIn (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1))
      (claimsIn (fused30 pub placedProof placedMsgs 1) 1 (fold30 r 1)) =
      ((point.wire 87).data.claim₁).statement
        (fun g => Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape g))
        ⟨Setup.shared (flatOf (setup30 r pub 1)) (Key30.level₁ r).openDegree
            (Key30.level₁ r).openRank _ (Key30.level₁ r).openSetupCode,
          PathKey.ofSetup (flatOf (setup30 r pub 1)) (Key30.level₁ r).chain⟩ := by
    rw [claimed]
    exact rooted
  rw [rooted', batch_cast (β := fun _ => basis E) vars batched (Key30.level₁_sized r member).1
    (Key30.level₁_sized r member).2.1 (Key30.level₁_sized r member).2.2.1] at runs guards
  exact ⟨⟨_, runs⟩, guards⟩

/-- The plain rounds of level 1: on the bytes `bytesOf30` of the wire messages `wires` with
`Fit30`, `Responds30`, the work event `Worked30` and the pools `PoolsBefore30`, and a transcript of
`tower30` that `Key30.Tower.accepts` accepts, whose wire messages are `wires`, whose answers are
`reply30` on the replay and whose claim of level 1 of the wire message 87 is the claim of level 1
of the replay, a run with no stop before `limitAt k` gives `Summed30At … k 1`. From the first plain
round (stage 142) the run has no stop before the `fused.end` of level 1 (`ranBefore_extend30`). -/
theorem summed30₁ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₁ : Function.Injective block₁) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 1).setupCount).isSome)
    (claimed : (point.wire 87).data.claim₁ = offClaimIn r pub
      (fused30 pub placedProof placedMsgs 0) (fused30 pub placedProof placedMsgs 1))
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    {k : ℕ} (ran : ranTo k) : Summed30At pub placedProof placedMsgs wires k 1 := by
  have fits := plainIn30_of₁ member
  have first88 : first30 (1 : Fin 7) = 88 := rfl
  by_cases early : k < 142
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_in fits marked
      omega
  have erased := erased30 layout scripted
  have fusedAt : fusedIndex pub.layout 1 = 527 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.1
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have lower := limitAt30_lower member erased (k := 142) (by decide)
    have mono := limitAt_mono pub.ops.toList (show 142 ≤ k by omega)
    have works := (workIn30_of member).1
    have key : ∀ i ∈ checks30 ++ [1877], 447 < i → 527 ≤ i := by decide +kernel
    exact key i mem (by omega)
  obtain ⟨K, hK⟩ : ∃ K, K = min k 165 := ⟨_, rfl⟩
  have ranK : ranTo K := ranTo_mono pub placedProof placedMsgs (by omega) ran
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  obtain ⟨⟨result, runs⟩, guards⟩ := twin30₁ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL aligned before expanded claimed K
  have follows := follows30_fold E member layout scripted (ℓ := 1) (by decide) before runs
    (n := K - first30 1) (by
      have draws78 : foldDraws30.getD ((1 : Fin 7) : ℕ) 0 = 78 := rfl
      rw [draws78, first88]
      omega)
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₁ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₁ (answered 87 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 87 ≤ k by omega) ran)
  obtain ⟨⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have challenged : (first).challenge point = challenge30₁ r pub placedProof placedMsgs :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, ⟨-, -, block', position', pack', tail', v, linked, -⟩, -⟩ := accepts
  have summedK := summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots (ℓ := 1) (K := K) ranK (by omega) (fun j _ => wired j (by omega))
    (fun j _ => answered j (by omega)) (T := first) (source := 0) start rfl finish
    (by rw [first88]; omega) (by omega) (by omega) rfl follows challenged linked guards
  rcases le_or_gt k 165 with small | big
  · rw [show k = K by omega]
    exact summedK
  · exact summed30At_extend summedK fun k' i n marked => by
      have := plain30_in fits marked
      omega


omit fit [Fintype Coord] [DecidableEq Coord] in
/-- Level 2 after a run with no stop before its `fused.end`: the checks of level 2 of `tower30`
for the claim of level 2 of the wire message 166 (the claim of level 2 of the replay) and the fold
challenges of the replay run on the path of the fold of the code (`key30_pack_before`), and they
have `Guards` on `pathAt30` of level 2 (`guards30_fold`). -/
theorem twin30₂ (aligned : ReadsAligned placedMsgs pub.ops.zipIdx.toList 0)
    (before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) (channelStart pub)).1 = .ok ())
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (claimed : (point.wire 166).data.claim₂ = packClaimIn 1 (Key30.level₂ r)
      (fused30 pub placedProof placedMsgs 1) (fused30 pub placedProof placedMsgs 2)) (K : ℕ) :
    (∃ result, ((second).check (point.wire 166)
      (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0).Runs
      (foldPathIn E pub (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2) (setup30 r pub 2)
        (fold30 r 2).vars (fold30 r 2).batch) result) ∧
    Guards E (plain30 r 2) K
      ((second).check (point.wire 166)
        (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r)) 0)
      (pathAt30 E pub (lastOf 2) r 2) (first30 2) 0 := by
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, at1, at2, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at1 at2
  have link : LinkFrame pub.ops 1 (fusedIndex pub.layout 1) 528 529
      (fusedIndex pub.layout 2) := by
    rw [at1, at2]
    exact frames.pack₂
  have levels := levels30_of member layout scripted
  have game₁ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 1)) 1
      (fold30 r 1) = true := (levels 1).game
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have drawn₂ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2).groups = true := (levels 2).drawn
  have found : pub.setupFor (fold30 r 2).setupCount = some (setup30 r pub 2) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub placedProof member aligned
    (pair := List.mem_cons_self) before (layout30_fold r zMax rice 1) game₁
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 2) (setup30 r pub 2)).2.2.2.2.2
  obtain ⟨fits₂, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub placedProof aligned
    (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2) game₂ drawn₂ before rfl
    found (basis E) basis_apply (challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r))
    (fun _ => rfl) 0
  obtain ⟨-, -, -, based, low, vars, batched, plain, compressed, arities, leaf, -⟩ :=
    layout30_pack member (L := Key30.level₂ r) List.mem_cons_self (layout30_fold r zMax rice 2)
  have fits := plainIn30_of₂ member
  have first167 : first30 (2 : Fin 7) = 167 := rfl
  have draws69 : foldDraws30.getD ((2 : Fin 7) : ℕ) 0 = 69 := rfl
  have vars21 : (fold30 r 2).vars = 21 := (workIn30_of member).2.2.2
  have guards := guards30_fold E member layout scripted (ℓ := 2) (by decide) (K := K) before
    aligned plain based low compressed arities leaf (by rw [vars21]; decide) _ _ _ (by rfl)
    (by rfl) (by rfl) runs Game.pure rfl
    (by
      intro k' i n marked _ high
      have := plain30_in fits marked
      rw [vars21, first167, draws69] at high
      omega)
    (by
      intro k' i n marked _ _
      exact (plain30_in fits marked).2.2.2)
    (by
      intro n marked
      have := plain30_in fits marked
      rw [first167, draws69] at this
      omega)
    (fun x => guards_pure x _ _ _)
  rw [game_bind_pure] at guards
  have packed' : packStatementFor (E := E) (Key30.level₂ r).opening (setup30 r pub 2)
      (claimPointIn (fused30 pub placedProof placedMsgs 2) 2 0)
      (dataIn pub (fused30 pub placedProof placedMsgs 2) 2) .witness
      (rowsIn (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2))
      (claimsIn (fused30 pub placedProof placedMsgs 2) 2 (fold30 r 2)) =
      ((point.wire 166).data.claim₂).statement
        (Key.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 2)) (Key30.level₂ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₂_sized r member).1
    (Key30.level₂_sized r member).2.1 (Key30.level₂_sized r member).2.2.1] at runs guards
  exact ⟨⟨_, runs⟩, guards⟩

/-- The plain rounds of level 2, as `summed30₁`: from the first plain round (stage 215) the run
has no stop before the `fused.end` of level 2 (`ranBefore_extend30`), and the claim of level 2 of
the wire message 166 is the claim of level 2 of the replay. -/
theorem summed30₂ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₂ : Function.Injective block₂) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 2).setupCount).isSome)
    (claimed : (point.wire 166).data.claim₂ = packClaimIn 1 (Key30.level₂ r)
      (fused30 pub placedProof placedMsgs 1) (fused30 pub placedProof placedMsgs 2))
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    {k : ℕ} (ran : ranTo k) : Summed30At pub placedProof placedMsgs wires k 2 := by
  have fits := plainIn30_of₂ member
  have first167 : first30 (2 : Fin 7) = 167 := rfl
  by_cases early : k < 215
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_in fits marked
      omega
  have erased := erased30 layout scripted
  have fusedAt : fusedIndex pub.layout 2 = 747 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.1
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have lower := limitAt30_lower member erased (k := 215) (by decide)
    have mono := limitAt_mono pub.ops.toList (show 215 ≤ k by omega)
    have works := (workIn30_of member).2.1
    have key : ∀ i ∈ checks30 ++ [1877], 676 < i → 747 ≤ i := by decide +kernel
    exact key i mem (by omega)
  obtain ⟨K, hK⟩ : ∃ K, K = min k 235 := ⟨_, rfl⟩
  have ranK : ranTo K := ranTo_mono pub placedProof placedMsgs (by omega) ran
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  obtain ⟨⟨result, runs⟩, guards⟩ := twin30₂ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL aligned before expanded claimed K
  have follows := follows30_fold E member layout scripted (ℓ := 2) (by decide) before runs
    (n := K - first30 2) (by
      have draws69 : foldDraws30.getD ((2 : Fin 7) : ℕ) 0 = 69 := rfl
      rw [draws69, first167]
      omega)
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₂ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₂ (answered 166 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 166 ≤ k by omega) ran)
  obtain ⟨-, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have challenged : (second).challenge point =
      challengePack30 pub placedProof placedMsgs 2 (Key30.level₂ r) :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, -, ⟨-, -, block', position', pack', tail', v, linked, -⟩, -⟩ := accepts
  have summedK := summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄
    block₅ block₆ blockL slots (ℓ := 2) (K := K) ranK (by omega) (fun j _ => wired j (by omega))
    (fun j _ => answered j (by omega)) (T := second) (source := 0) start rfl finish
    (by rw [first167]; omega) (by omega) (by omega) rfl follows challenged linked guards
  rcases le_or_gt k 235 with small | big
  · rw [show k = K by omega]
    exact summedK
  · exact summed30At_extend summedK fun k' i n marked => by
      have := plain30_in fits marked
      omega

end Tier

end NightstreamFPrime.Spec.Compression.Akita.Replay
