import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Summed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Tensor

/-! The plain sum-check rounds of the levels 3 and 4 of a row of `key30.aks` on the bytes of given
wire messages, in the first-stop form (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`
and the tensor reduction of `stages/tensor.rs`; ePrint 2026/1983, revision of 2026-11-23,
Figure 4, steps 0 and 4, Theorem 3.3 and Section 10.3).

- `plainIn30B`, `bands30`: the closed facts of the plain rounds of `sends30 r ℓ` of the levels 3
  to 6 in three bands (the fused sum-check, the tensor reduction and the norm sum-check).
  `worksIn30`: the works of the first plain round of each band of the levels 3 and 4 against the
  check before it, and the numbers of variables.
- `summed30At_within`: `Summed30At` at a later stage when no plain round between is after the
  earlier stage.
- `tensorThen30`, `tensorLater30`: the tensor reduction after the fold checks in `Tier.tensored`
  and its `Guards` on the part after the fold of `pathAt30` (`tensorCheck_guards`).
- `tensorRuns30`: after a run with no stop before the `tensor.end` of the level, the checks of
  the level run on `pathAt30` of its last state, and the rounds of the tensor reduction have 2
  elements: the `tensor.opening` passed, so the path of the tensor reduction is `tensorFull`.
- `guards30₃`, `guards30₄`: `Guards` of the checks of the levels 3 and 4 on `pathAt30`
  (`guards30_fold` with `tensorLater30`).
- `summed30_tensored`: `Summed30At` of a level from 3 at a stage `K` in its fold part (the fold
  checks follow `pathAt30`, `Extract.follows_bind`) or in its tensor part (`tensorRuns30`).
- `summed30₃`, `summed30₄`: on the bytes `bytesOf30` with `Fit30`, `Responds30`, the work event
  and the pools, and a transcript that `Key30.Tower.accepts` accepts, a run with no stop before
  `limitAt k` gives `Summed30At … k ℓ` for the levels 3 and 4. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier view Prefix)

open Replayer

attribute [local irreducible] Extract.Follows Guards Sends

/-- The plain rounds of `sends30 r ℓ` are at the index 0 in three bands of stages: the fused
sum-check from `a` to `b` with 3 elements, the tensor reduction from `c` to `d` with 2 elements and
the norm sum-check from `e` to `f` with 5 elements. -/
def plainIn30B (r : Key30.Row) (ℓ : Fin 7) (a b c d e f : ℕ) : Prop :=
  ∀ x ∈ sends30 r ℓ, x.kind = .plain → x.index = 0 ∧
    (a ≤ x.stage ∧ x.stage ≤ b ∧ x.count = 3 ∨ c ≤ x.stage ∧ x.stage ≤ d ∧ x.count = 2 ∨
      e ≤ x.stage ∧ x.stage ≤ f ∧ x.count = 5)

instance (r : Key30.Row) (ℓ : Fin 7) (a b c d e f : ℕ) :
    Decidable (plainIn30B r ℓ a b c d e f) := by
  unfold plainIn30B
  infer_instance

/-- The bands of the plain rounds of the levels 3 to 6 (the levels 3 and 4 have no norm
sum-check). -/
def bands30 (r : Key30.Row) : Prop :=
  plainIn30B r 3 281 299 301 318 1 0 ∧ plainIn30B r 4 362 379 381 397 1 0 ∧
    plainIn30B r 5 458 474 476 491 439 455 ∧ plainIn30B r 6 552 568 570 585 533 549

instance (r : Key30.Row) : Decidable (bands30 r) := by
  unfold bands30
  infer_instance

theorem bands30_w26 : bands30 Key30.w26 := by decide +kernel

theorem bands30_w27 : bands30 Key30.w27 := by decide +kernel

theorem bands30_of {r : Key30.Row} (member : r ∈ Key30.rows) : bands30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact bands30_w26
  · exact bands30_w27

/-- A plain round under `plainIn30B`. -/
theorem plain30_inB {r : Key30.Row} {ℓ : Fin 7} {a b c d e f : ℕ}
    (fits : plainIn30B r ℓ a b c d e f) {k i n : ℕ} (marked : plain30 r ℓ k i n) :
    i = 0 ∧ (a ≤ k ∧ k ≤ b ∧ n = 3 ∨ c ≤ k ∧ k ≤ d ∧ n = 2 ∨ e ≤ k ∧ k ≤ f ∧ n = 5) := by
  obtain ⟨x, listed, kind, stage, index, count⟩ := marked
  obtain ⟨zero, inside⟩ := fits x listed kind
  subst stage index count
  exact ⟨zero, inside⟩

/-- The works of the stages of the first plain round of each band of the levels 3 and 4 are after
the check before the band (the range checks 884, 1142 and the openings 954, 1209), the numbers of
variables of the folds 3 and 4, and the rounds of the tensor reductions of their claims. -/
def worksIn30 (r : Key30.Row) : Prop :=
  884 < (stageTable30 r).work 281 ∧ 954 < (stageTable30 r).work 301 ∧
    1142 < (stageTable30 r).work 362 ∧ 1209 < (stageTable30 r).work 381 ∧
    (fold30 r 3).vars = 19 ∧ (fold30 r 4).vars = 18 ∧ tail30 r ((3 : Fin 7) : ℕ) = 18 ∧
    tail30 r ((4 : Fin 7) : ℕ) = 17

instance (r : Key30.Row) : Decidable (worksIn30 r) := by
  unfold worksIn30
  infer_instance

theorem worksIn30_w26 : worksIn30 Key30.w26 := by decide +kernel

theorem worksIn30_w27 : worksIn30 Key30.w27 := by decide +kernel

theorem worksIn30_of {r : Key30.Row} (member : r ∈ Key30.rows) : worksIn30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact worksIn30_w26
  · exact worksIn30_w27

section Within

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} {pub : Public}
  {proof : ByteArray} {messages : Array Message} {wires : ℕ → Key30.Wire r E}

/-- `Summed30At` at a later stage `k`, when each plain round of the level up to `k` is at most
`K`. -/
theorem summed30At_within {K k : ℕ} {ℓ : Fin 7} (summed : Summed30At pub proof messages wires K ℓ)
    (early : first30 ℓ ≤ k) (bounded : ∀ k' i n, plain30 r ℓ k' i n → k' ≤ k → k' ≤ K) :
    Summed30At pub proof messages wires k ℓ := by
  intro j below i n m marked found
  exact summed j (by have := bounded _ _ _ marked (by omega); omega) i n m marked found

end Within

section Later

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row}

/-- The tensor reduction of the final claim of the fold checks of a level `ℓ` from 3: the
continuation of the checks in `Tier.tensored` for the source `0`. -/
noncomputable def tensorThen30 (r : Key30.Row) (ℓ : Fin 7) :
    Option (List E × E) → Game (Option (List E × E × E))
  | none => .pure none
  | some (r2, v) => tensorCheck (tail30 r ℓ) 0 r2 v

/-- `Guards` of the tensor reduction of the claim of a level `ℓ` from 3 on the part after the fold
of `pathAt30` (`tensorCheck_guards`): the column partials and the final claim are not at a plain
round, each plain round at the stages of its rounds has 3 coefficients, and its rounds have 2
elements each when the stage `K` is after the stage of `v_W`. -/
theorem tensorLater30 (member : r ∈ Key30.rows) {ℓ : Fin 7} (late : 3 ≤ ℓ.val) (s : Replayer)
    {K : ℕ} (positive : 0 < tail30 r ℓ)
    (pairFree : ∀ n, ¬ plain30 r ℓ (first30 ℓ + foldDraws30.getD ℓ 0) 1 n)
    (degreed : ∀ k' i n, plain30 r ℓ k' i n → first30 ℓ + foldDraws30.getD ℓ 0 + 1 ≤ k' →
      k' < first30 ℓ + foldDraws30.getD ℓ 0 + 1 + tail30 r ℓ → n = 2)
    (finalFree : ∀ n, ¬ plain30 r ℓ (first30 ℓ + foldDraws30.getD ℓ 0 + 1 + tail30 r ℓ) 0 n)
    (lengths : first30 ℓ + foldDraws30.getD ℓ 0 < K →
      ∀ x ∈ roundsFrom s ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ), x.1.length = 2)
    (x : Option (List E × E)) :
    Guards E (plain30 r ℓ) K (tensorThen30 E r ℓ x) ((after30 r ℓ).path E s ℓ)
      (first30 ℓ + foldDraws30.getD ℓ 0) 1 := by
  rw [afterPath30_tensor E member late]
  unfold tensorAt
  rcases x with _ | ⟨r2, v⟩
  · exact guards_pure none _ _ _
  · exact tensorCheck_guards (tail30 r ℓ) 0 r2 v _ _ _ _ _ (first30 ℓ + foldDraws30.getD ℓ 0)
      (length_roundsFrom _ _ _)
      (List.ne_nil_of_length_pos (by rw [length_roundsFrom]; exact positive)) lengths pairFree
      (by rw [length_roundsFrom]; exact degreed) (by rw [length_roundsFrom]; exact finalFree)

end Later

section Runs

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}

local notation "lastOf" ℓ =>
  stateBefore pub proof messages pub.ops (last30 r ℓ)

include member layout scripted

/-- The checks of a level `ℓ` from 3 (the fold checks `G` and then `tensorThen30`) after a run with
no stop before its `tensor.end` at `t`: the rounds of the tensor reduction on the last state of the
level have 2 elements, and the checks run on `pathAt30` of the last state. The step of the
`tensor.opening` at `o` passed (`step_check_iff`), so the path of the tensor reduction on the
state before `t` is `tensorFull` (`tensorPath_opened`) on the values of the last state. -/
theorem tensorRuns30 (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0) {ℓ : Fin 7}
    (late : 3 ≤ ℓ.val) {o t : ℕ} (fits : tensorFits30 r ℓ o t)
    (frame : TensorFrame pub.ops ℓ (tail30 r ℓ) (fusedIndex pub.layout ℓ) t (last30 r ℓ))
    {G : Game (Option (List E × E))}
    (foldRuns : (runFrom pub proof messages
        (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () →
      G.Runs (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)
        ((foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).map
          fun x => (x.1.map Ext.into, (x.2.into : E))))
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take t)
      (channelStart pub)).1 = .ok ()) :
    (∀ x ∈ roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ),
        x.1.length = 2) ∧
      ∃ result, (G.bind (tensorThen30 E r ℓ)).Runs (pathAt30 E pub (lastOf ℓ) r ℓ) result := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := erased30 layout scripted
  obtain ⟨-, -, -, -, -, -, varsEq, -, -, fusedO, oT, heldO, heldT, heldF, roundsT, openingSk,
    -⟩ := fits
  have positive : ℓ.val ≠ 0 := by omega
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have opensO : openingHolds (stateBefore pub proof messages pub.ops o) ⟨ℓ, "fused.point", none⟩
      ⟨ℓ, "witness_evaluation", none⟩ ⟨ℓ + 1, "tensor.partials", none⟩ = true := by
    cases skAt : (skeleton (layout30 r 0 0))[o]? with
    | none =>
        rw [skAt] at openingSk
        cases openingSk
    | some skOp =>
        rw [skAt] at openingSk
        have isOp := isOpeningOf_sound openingSk
        subst isOp
        obtain ⟨-, stepped⟩ := before_step pub proof messages (erased_check erased skAt) oT before
        have held := (step_check_iff pub proof messages o _ _ _).mp stepped
        rw [holds_tensorOpening] at held
        exact Except.ok.inj held
  have keptO := held_after (pub := pub) (proof := proof) (messages := messages) erased heldO
  have keptT := held_after (pub := pub) (proof := proof) (messages := messages) erased heldT
  have levels := levels30_of member layout scripted
  have atF : pub.ops[fusedIndex pub.layout ℓ]? =
      some (.check ⟨ℓ, "fused.end", none⟩ (.fused ℓ (fold30 r ℓ))) := (levels ℓ).at_
  obtain ⟨i, a', e, shape⟩ : ∃ t a e, foldShape (pub.ops.zipIdx.toList.take
      (fusedIndex pub.layout ℓ)) ℓ (fold30 r ℓ) t a e = true := (levels ℓ).shape
  have beforeF : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () :=
    before_le pub proof messages (by rw [fusedAt]; omega) before
  have folded : foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) =
      some ((recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩).toList,
        firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩) :=
    level_of_ran pub proof messages atF shape
      (before_le pub proof messages (show fusedIndex pub.layout ℓ + 1 ≤ t by
        rw [fusedAt]; omega) before)
  have runsF := foldRuns beforeF
  rw [folded] at runsF
  have keptF := held_after (pub := pub) (proof := proof) (messages := messages) erased heldF
  have pointF : recordedIn (lastOf ℓ) ⟨ℓ, "fused.point", none⟩ =
      recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩ := by
    show _ = recordedIn (stateBefore pub proof messages pub.ops (fusedIndex pub.layout ℓ)) _
    rw [fusedAt]
    exact (keptF _ List.mem_cons_self).1
  have valueF : firstIn (lastOf ℓ) ⟨ℓ, "witness_evaluation", none⟩ =
      firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
    show _ = firstIn (stateBefore pub proof messages pub.ops (fusedIndex pub.layout ℓ)) _
    rw [fusedAt]
    exact firstIn_congr (keptF _ (List.mem_cons_of_mem _ List.mem_cons_self)).1
  obtain ⟨rounds, -⟩ := fused30_kept member layout scripted ℓ beforeF
  have pointHyp : (roundsIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused", none⟩).map (·.2) =
      (recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩).toList :=
    (fold_facts pub proof messages (channelStart pub) (channelStart_fresh pub)
      (channelStart_empty pub) _ ℓ (fold30 r ℓ) shape beforeF).2.1
  have length : (recordedIn (fused30 pub proof messages ℓ)
      ⟨ℓ, "fused.point", none⟩).toList.length = tail30 r ℓ + 1 := by
    rw [← pointHyp, List.length_map, rounds, varsEq]
  obtain ⟨head, tail, split, long'⟩ : ∃ head tail, (recordedIn (fused30 pub proof messages ℓ)
      ⟨ℓ, "fused.point", none⟩).toList = head :: tail ∧ tail.length = tail30 r ℓ := by
    cases found : (recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩).toList with
    | nil =>
        rw [found] at length
        cases length
    | cons head tail =>
        rw [found, List.length_cons] at length
        exact ⟨head, tail, rfl, by omega⟩
  have pointT : recordedIn (stateBefore pub proof messages pub.ops t) ⟨ℓ, "fused.point", none⟩ =
      recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩ := by
    rw [← (keptT _ List.mem_cons_self).1, pointF]
  have valueT : firstIn (stateBefore pub proof messages pub.ops t)
      ⟨ℓ, "witness_evaluation", none⟩ =
      firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
    rw [← firstIn_congr (keptT _ (List.mem_cons_of_mem _ List.mem_cons_self)).1, valueF]
  have opened : (firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩).same
      ((Ext.one - head) * (recordedIn (stateBefore pub proof messages pub.ops t)
          ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero +
        head * (recordedIn (stateBefore pub proof messages pub.ops t)
          ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero) = true := by
    unfold openingHolds at opensO
    have pointO : recordedIn (stateBefore pub proof messages pub.ops o) ⟨ℓ, "fused.point", none⟩ =
        recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩ := by
      rw [← (keptO _ List.mem_cons_self).1, pointF]
    have valueO : firstIn (stateBefore pub proof messages pub.ops o)
        ⟨ℓ, "witness_evaluation", none⟩ =
        firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩ := by
      rw [← firstIn_congr (keptO _ (List.mem_cons_of_mem _ List.mem_cons_self)).1, valueF]
    have partialsO : recordedIn (stateBefore pub proof messages pub.ops o)
        ⟨ℓ + 1, "tensor.partials", none⟩ =
        recordedIn (stateBefore pub proof messages pub.ops t) ⟨ℓ + 1, "tensor.partials", none⟩ := by
      rw [← (keptO _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1,
        (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1]
    have firstAt : (recordedIn (stateBefore pub proof messages pub.ops o)
        ⟨ℓ, "fused.point", none⟩).getD 0 Ext.zero = head := by
      rw [pointO, Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, split]
      rfl
    rw [firstAt, valueO, partialsO] at opensO
    exact opensO
  have game := tensor_game_before (E := E) pub proof messages aligned
    ⟨ℓ, "fused.point", none⟩ ⟨ℓ, "witness_evaluation", none⟩ frame.rounds before 0
  rw [pointT, valueT] at game
  have sums := rounds_after (pub := pub) (proof := proof) (messages := messages) erased roundsT
    before
  have pathEq : tensorPath E (tail30 r ℓ)
      (recordedIn (fused30 pub proof messages ℓ) ⟨ℓ, "fused.point", none⟩).toList
      (firstIn (fused30 pub proof messages ℓ) ⟨ℓ, "witness_evaluation", none⟩)
      ((recordedIn (stateBefore pub proof messages pub.ops t)
        ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
      ((recordedIn (stateBefore pub proof messages pub.ops t)
        ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
      (firstIn (stateBefore pub proof messages pub.ops t) ⟨ℓ + 1, "tensor.eta", none⟩)
      (roundsIn (stateBefore pub proof messages pub.ops t) ⟨ℓ + 1, "tensor.sumcheck", none⟩)
      (firstIn (stateBefore pub proof messages pub.ops t) ⟨ℓ + 1, "tensor.final_claims", none⟩) =
      tensorAt E (lastOf ℓ) ℓ (tail30 r ℓ) := by
    rw [split, tensorPath_opened E _ head tail _ _ _ _ _ _ long' opened, sums,
      ← (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))).1,
      ← firstIn_congr (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        (List.mem_cons_of_mem _ List.mem_cons_self)))).1,
      ← firstIn_congr (keptT _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))))).1]
    rfl
  rw [pathEq] at game
  have pathEq30 := pathAt30_ranged E member layout scripted ℓ beforeF
  rw [afterPath30_tensor E member late] at pathEq30
  obtain ⟨e', shaped⟩ := roundsAt_sound frame.rounds
  obtain ⟨-, lengths, -⟩ := rounds_facts pub proof messages _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ (tail30 r ℓ) 2 e' shaped
    (aligned_take messages _ t _ aligned) before
  constructor
  · rw [← sums]
    exact lengths
  · rw [pathEq30]
    exact ⟨_, Game.runs_bind runsF game⟩

omit [Fintype E] [DecidableEq E] in
/-- A game bound with a continuation, whose first game runs on the path of the fold of the code
of a level `ℓ` from 1 after a run with no stop before its `fused.end`, follows `pathAt30` of the
level before each draw `n` of the fold. -/
theorem follows30_foldBind {α β : Type} {game : Game α} {after : α → Game β} {ℓ : Fin 7}
    (positive : ℓ.val ≠ 0)
    (before : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    {result : α} (runs : game.Runs (foldPathIn E pub (fused30 pub proof messages ℓ) ℓ
      (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch) result) {n : ℕ}
    (lt : n < foldDraws30.getD ℓ 0) :
    Extract.Follows (game.bind after) (pathAt30 E pub (lastOf ℓ) r ℓ) n := by
  rw [pathAt30_ranged E member layout scripted ℓ before]
  exact Extract.follows_bind runs fun le => absurd le (by
    rw [foldDraws30_eq E member layout scripted positive before]
    omega)

end Runs

section Guards

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {r : Key30.Row} (member : r ∈ Key30.rows) {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout30 r zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  {proof : ByteArray} {messages : Array Message}
  {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (block : (Key30.root r).Block → Coord) (block₁ : (Key30.level₁ r).Block → Coord)
  (block₂ : Fin (Key30.level₂ r).shape.blocks → Coord)
  (block₃ : Fin (Key30.level₃ r).shape.blocks → Coord)
  (block₄ : Fin Key30.level₄.shape.blocks → Coord) (block₅ : Fin Key30.level₅.shape.blocks → Coord)
  (block₆ : Fin Key30.level₆.shape.blocks → Coord) (blockL : Fin Key30.terminal.blocks → Coord)
  {total : ℕ} {point : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total}
  (o : Key30.Tower r member E (Key30.Wire r E) Coord total) (shared : o.Shared)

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
    Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  Extract.liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) o.block₂ code₂
    Extract.Page.read 51 (Tier.finish (first))

local notation "inner₃" =>
  Extract.liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) o.block₃ code₃
    Extract.Page.read 51 (Tier.finish (second))

local notation "third" => Tier.tensored (inner₃) (Common.Level.tail (Key30.level₃ r))

local notation "inner₄" =>
  Extract.committedTrace (fold := Key30.level₄.fold) o.key₄ o.openKey₄ o.claim₄
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) o.block₄ code₄ Extract.Page.read 31
    (Tier.finish (third))

local notation "fourth" => Tier.tensored (inner₄) Key30.level₄.tail

local notation "beforeFused" ℓ =>
  Prod.fst (runFrom pub proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ))
    (channelStart pub)) = Except.ok ()

local notation "lastOf" ℓ =>
  stateBefore pub proof messages pub.ops (last30 r ℓ)

include member layout scripted

omit [Fintype Coord] [DecidableEq Coord] in
/-- Level 3 after a run with no stop before its `fused.end`: the checks of level 3 of `tower30`
with the tensor reduction of its claim, for the claim of level 3 of the wire message 236 when it is
the claim of the replay, have `Guards` on `pathAt30` of level 3 up to the stage `K`
(`guards30_fold` on the game of `key30_pack_before` with `tensorLater30`, then the link
`key30_packLink_before` and the cast `lifted_cast`), when the rounds of the tensor reduction have
2 elements for `K` after the stage of `v_W`. -/
theorem guards30₃
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ =
      packClaimIn 2 (Key30.level₃ r) (fused30 pub proof messages 2) (fused30 pub proof messages 3))
    (before : beforeFused 3) (K : ℕ)
    (lengths : first30 3 + foldDraws30.getD ((3 : Fin 7) : ℕ) 0 < K →
      ∀ x ∈ roundsFrom (lastOf 3) ⟨((3 : Fin 7) : ℕ) + 1, "tensor.sumcheck", none⟩ (tail30 r 3),
        x.1.length = 2) :
    Guards E (plain30 r 3) K
      ((third).check (point.wire 236) (challengePack30 pub proof messages 3 (Key30.level₃ r)) 0)
      (pathAt30 E pub (lastOf 3) r 3) (first30 3) 0 := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, at2, at3, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at2 at3
  have link : LinkFrame pub.ops 2 (fusedIndex pub.layout 2) 748 749 (fusedIndex pub.layout 3) := by
    rw [at2, at3]
    exact frames.pack₃
  have levels := levels30_of member layout scripted
  have game₂ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 2)) 2
      (fold30 r 2) = true := (levels 2).game
  have game₃ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3) = true := (levels 3).game
  have drawn₃ : drawnShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) 3
      (fold30 r 3).groups = true := (levels 3).drawn
  have found : pub.setupFor (fold30 r 3).setupCount = some (setup30 r pub 3) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  have packed := (key30_packLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_of_mem _ List.mem_cons_self) before (layout30_fold r zMax rice 2) game₂
    link.pointAt link.openingsAt link.pointBefore link.openingsBefore link.pointAfter
    link.openingsAfter link.pointHeld link.openingsHeld link.pointFresh link.openingsFresh
    link.pointKept link.openingsKept (layout30_fold r zMax rice 3) (setup30 r pub 3)).2.2.2.2.2
  obtain ⟨fits, room, rowsFit, runs⟩ := key30_pack_before (E := E) member pub proof aligned
    (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self) (layout30_fold r zMax rice 3)
    game₃ drawn₃ before rfl found (basis E) basis_apply
    (challengePack30 pub proof messages 3 (Key30.level₃ r)) (fun _ => rfl) 0
  obtain ⟨-, -, -, based, low, vars, batched, plain, compressed, arities, leaf, -⟩ :=
    layout30_pack member (L := Key30.level₃ r) (List.mem_cons_of_mem _ List.mem_cons_self)
      (layout30_fold r zMax rice 3)
  have bands := (bands30_of member).1
  obtain ⟨-, -, -, -, vars19, -, tail18, -⟩ := worksIn30_of member
  have first237 : first30 (3 : Fin 7) = 237 := rfl
  have draws63 : foldDraws30.getD ((3 : Fin 7) : ℕ) 0 = 63 := rfl
  have later := tensorLater30 E member (ℓ := 3) (by decide) (lastOf 3) (K := K) (by omega)
    (fun n marked => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [first237, draws63] at low
      rw [first237, draws63, tail18] at high
      omega)
    (fun n marked => by
      have := plain30_inB bands marked
      rw [first237, draws63, tail18] at this
      omega)
    lengths
  have guards := guards30_fold E member layout scripted (ℓ := 3) (by decide) (K := K) before
    aligned plain based low compressed arities leaf (by rw [vars19]; decide) _ _ _ (by rfl)
    (by rfl) (by rfl) runs (tensorThen30 E r 3) rfl
    (by
      intro k' i n marked _ high
      have := plain30_inB bands marked
      rw [vars19, first237, draws63] at high
      omega)
    (by
      intro k' i n marked low high
      have := plain30_inB bands marked
      rw [vars19, first237, draws63] at low
      rw [first237, draws63] at high
      omega)
    (by
      intro n marked
      have := plain30_inB bands marked
      rw [first237, draws63] at this
      omega)
    later
  have packed' : packStatementFor (E := E) (Key30.level₃ r).opening (setup30 r pub 3)
      (claimPointIn (fused30 pub proof messages 3) 3 0)
      (dataIn pub (fused30 pub proof messages 3) 3) .witness
      (rowsIn (fused30 pub proof messages 3) 3 (fold30 r 3))
      (claimsIn (fused30 pub proof messages 3) 3 (fold30 r 3)) =
      ((point.wire 236).data.claim₃).statement
        (Key.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 3)) (Key30.level₃ r).opening) := by
    rw [claimed]
    exact packed
  rw [packed', lifted_cast (β := basis E) vars batched (Key30.level₃_sized r member).1
    (Key30.level₃_sized r member).2.1 (Key30.level₃_sized r member).2.2.1] at guards
  exact guards

omit [Fintype Coord] [DecidableEq Coord] in
/-- `guards30₃` for level 4 (the game of `key30_trace_before` with the link
`key30_traceLink_before` and the cast `trace_cast`); the link needs the step of the `tensor.end`
of the claim of level 3 (1012) before the `fused.end` of level 4. -/
theorem guards30₄
    (tower : o = tower30 member pub block block₁ block₂ block₃ block₄ block₅ block₆ blockL total
      586)
    (aligned : ReadsAligned messages pub.ops.zipIdx.toList 0)
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub proof messages 4) 3 Key30.level₄ Key30.quarters.1)
    (before : beforeFused 4) (K : ℕ)
    (lengths : first30 4 + foldDraws30.getD ((4 : Fin 7) : ℕ) 0 < K →
      ∀ x ∈ roundsFrom (lastOf 4) ⟨((4 : Fin 7) : ℕ) + 1, "tensor.sumcheck", none⟩ (tail30 r 4),
        x.1.length = 2) :
    Guards E (plain30 r 4) K
      ((fourth).check (point.wire 319) (challengeTrace pub proof messages 4 Key30.level₄) 0)
      (pathAt30 E pub (lastOf 4) r 4) (first30 4) 0 := by
  subst tower
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, at3, at4, -⟩ := fusedIndex30_values member zMax rice
  rw [← layout] at at3 at4
  have tensorBefore : TensorFrame pub.ops 3 (Key30.level₃ r).tail (fusedIndex pub.layout 3) 1012
      (fusedIndex pub.layout 4) := by
    rw [at3, at4]
    exact frames.tensor₄
  have levels := levels30_of member layout scripted
  have game₄ : gameShape (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) 4
      (fold30 r 4) = true := (levels 4).game
  have found : pub.setupFor (fold30 r 4).setupCount = some (setup30 r pub 4) := by
    obtain ⟨setup, found⟩ := Option.isSome_iff_exists.mp expanded
    simp [setup30, found]
  obtain ⟨ranT, steppedT⟩ := before_step pub proof messages tensorBefore.at_
    (by rw [at4]; decide) before
  have link := (key30_traceLink_before (E := E) pub proof member aligned
    (pair := List.mem_cons_self)
    tensorBefore.rounds ranT steppedT tensorBefore.after tensorBefore.kept
    (layout30_fold r zMax rice 4) (by decide) (setup30 r pub 4)).2.2.2.2
  obtain ⟨quarter, fits, rowsFit, runs⟩ := key30_trace_before (E := E) member pub proof aligned
    (layout30_fold r zMax rice 4) game₄ before rfl found
    (challengeTrace pub proof messages 4 Key30.level₄) (fun _ => rfl) 0
  obtain ⟨-, -, based, low, vars, batched, compressed, arities, leaf, route, -⟩ :=
    layout30_trace (L := Key30.level₄) member List.mem_cons_self (layout30_fold r zMax rice 4)
  have plain : (fold30 r 4).euclidean = false := route.trans rfl
  have bands := (bands30_of member).2.1
  obtain ⟨-, -, -, -, -, vars18, -, tail17⟩ := worksIn30_of member
  have first320 : first30 (4 : Fin 7) = 320 := rfl
  have draws60 : foldDraws30.getD ((4 : Fin 7) : ℕ) 0 = 60 := rfl
  have later := tensorLater30 E member (ℓ := 4) (by decide) (lastOf 4) (K := K) (by omega)
    (fun n marked => by
      have := plain30_inB bands marked
      omega)
    (fun k' i n marked low high => by
      have := plain30_inB bands marked
      rw [first320, draws60] at low
      rw [first320, draws60, tail17] at high
      omega)
    (fun n marked => by
      have := plain30_inB bands marked
      rw [first320, draws60, tail17] at this
      omega)
    lengths
  have guards := guards30_fold E member layout scripted (ℓ := 4) (by decide) (K := K) before
    aligned plain based low compressed arities leaf (by rw [vars18]; decide) _ _ _ (by rfl)
    (by rfl) (by rfl) runs (tensorThen30 E r 4) rfl
    (by
      intro k' i n marked _ high
      have := plain30_inB bands marked
      rw [vars18, first320, draws60] at high
      omega)
    (by
      intro k' i n marked low high
      have := plain30_inB bands marked
      rw [vars18, first320, draws60] at low
      rw [first320, draws60] at high
      omega)
    (by
      intro n marked
      have := plain30_inB bands marked
      rw [first320, draws60] at this
      omega)
    later
  have before' : traceStatementFor (E := E) Key30.level₄.opening quarter (setup30 r pub 4)
      (traceValuesIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (dataIn pub (fused30 pub proof messages 4) 4) .witness
      (rowsIn (fused30 pub proof messages 4) 4 (fold30 r 4))
      (claimsIn (fused30 pub proof messages 4) 4 (fold30 r 4)) =
      ((point.wire 319).data.claim₄).statement
        (Key.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.shape)
        (OpeningKey.ofSetup (flatOf (setup30 r pub 4)) Key30.level₄.opening) := by
    rw [claimed]
    exact link
  rw [before', trace_cast vars batched Key30.level₄_sized.1 Key30.level₄_sized.2.1] at guards
  exact guards

end Guards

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
  Extract.offBatch (Key30.Tower.β tower) (Key30.Tower.key tower) (Key30.Tower.openKey tower)
    (Key30.Tower.claim tower) Key30.rootVars
    (And.left (Key30.root_sized r member)) 8 Key30.quotientDigits₀
    (And.left (And.right (Key30.root_sized r member))) Key30.rootBatch
    (And.left (And.right (And.right (Key30.root_sized r member)))) (Key30.Tower.block tower)
      (Key30.rootDecode E r)
    Extract.Page.read Key30.mass (0 + 1) Key30.setupVars (Key30.Tower.flat tower) (Key30.Tower.scan
      (tower30_shared member pub))

local notation "first" =>
  Tier.pinned (Extract.liftBatch (Key30.Tower.β₁ tower) (Key30.Tower.key₁ tower)
    (Key30.Tower.openKey₁ tower) (Key30.Tower.claim₁ tower) Key30.vars₁
    (And.left (Key30.level₁_sized r member)) 16 Key30.quotientDigits
    (And.left (And.right (Key30.level₁_sized r member))) Key30.batch₁
    (And.left (And.right (And.right (Key30.level₁_sized r member)))) (Key30.Tower.block₁ tower)
      (Key30.decode₁ E r)
    Extract.Page.read Key30.mass₁ (Tier.finish (zeroth) + 1))
    (Batch.Pinned 0 (Key30.Tower.registry tower) (Key30.Tower.flat tower))
    (fun ω _ => Batch.pinBreak (Key30.Tower.key₁ tower) (Key30.Tower.openKey₁ tower) _ 0
      (Key30.Tower.reference tower) ω)

local notation "second" =>
  Extract.liftFold (Key30.Tower.β₂ tower) (Key30.Tower.key₂ tower) (Key30.Tower.openKey₂ tower)
    (Key30.Tower.claim₂ tower) (Common.Level.vars (Key30.level₂ r))
    (And.left (Key30.level₂_sized r member)) Key30.quotientDigits
    (And.left (And.right (Key30.level₂_sized r member))) (Common.Level.batch (Key30.level₂ r))
    (And.left (And.right (And.right (Key30.level₂_sized r member)))) (Key30.Tower.block₂ tower)
      code₂
    Extract.Page.read 51 (Tier.finish (first))

local notation "inner₃" =>
  Extract.liftFold (Key30.Tower.β₃ tower) (Key30.Tower.key₃ tower) (Key30.Tower.openKey₃ tower)
    (Key30.Tower.claim₃ tower)
    (Common.Level.vars (Key30.level₃ r)) (And.left (Key30.level₃_sized r member))
    Key30.quotientDigits (And.left (And.right (Key30.level₃_sized r member)))
    (Common.Level.batch (Key30.level₃ r))
    (And.left (And.right (And.right (Key30.level₃_sized r member)))) (Key30.Tower.block₃ tower)
      code₃
    Extract.Page.read 51 (Tier.finish (second))

local notation "third" => Tier.tensored (inner₃) (Common.Level.tail (Key30.level₃ r))

local notation "inner₄" =>
  Extract.committedTrace (fold := Key30.level₄.fold) (Key30.Tower.key₄ tower) (Key30.Tower.openKey₄
    tower) (Key30.Tower.claim₄ tower)
    Key30.level₄.vars (And.left Key30.level₄_sized) Key30.level₄.batch
    (And.left (And.right Key30.level₄_sized)) (Key30.Tower.block₄ tower) code₄ Extract.Page.read 31
    (Tier.finish (third))

local notation "fourth" => Tier.tensored (inner₄) Key30.level₄.tail

include member layout scripted fit

/-- The plain rounds of a level `ℓ` from 3 up to a stage `K` that is not the stage of `v_W`: for
checks `T` of the level that are the fold checks `G` and then `tensorThen30`, whose game on the
transcript ends in `some _` and that have `Guards` on `pathAt30` of the level, `Summed30At … K ℓ`
holds after a run with no stop before `limitAt K` (`summed30_tier`). The checks follow `pathAt30`:
in the fold part by the run of `G` on the path of the fold of the code (`follows30_foldBind`),
in the tensor part by the run of the checks on `pathAt30` after a run with no stop before the
`tensor.end` (`tensorRuns30`). -/
theorem summed30_tensored (slots : 28 ≤ Fintype.card Coord) {ℓ : Fin 7} (late : 3 ≤ ℓ.val)
    {o t : ℕ} (fits : tensorFits30 r ℓ o t)
    (frame : TensorFrame pub.ops ℓ (tail30 r ℓ) (fusedIndex pub.layout ℓ) t (last30 r ℓ))
    (long : 587 ≤ point.rest.length) (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)] {Stmt Brk Wit Weak : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak (Key30.Wire r E) Coord (CodeSlot E)
      (Option (List E × E × E)) Table}
    {c : (b : Block) → Ring b} {result : List E × E × E} {a b : ℕ} (start : T.start = a)
    (firstAt : a + 1 = first30 ℓ) (finish : T.finish = b)
    (covered : first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0 ≤ b) (bounded : b ≤ 587)
    (reader : T.read = Extract.Page.read) {G : Game (Option (List E × E))}
    (checked : T.check (point.wire a) c 0 = G.bind (tensorThen30 E r ℓ))
    (foldRuns : (runFrom pub placedProof placedMsgs
        (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok () →
      G.Runs (foldPathIn E pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)
        (setup30 r pub ℓ) (fold30 r ℓ).vars (fold30 r ℓ).batch)
        ((foldRunIn pub (fused30 pub placedProof placedMsgs ℓ) ℓ (fold30 r ℓ)).map
          fun x => (x.1.map Ext.into, (x.2.into : E))))
    (challenged : T.challenge point = c) (game : T.game 0 point = .pure (some result))
    (guards : ∀ K, (first30 ℓ + foldDraws30.getD ℓ 0 < K →
        ∀ x ∈ roundsFrom (lastOf ℓ) ⟨ℓ + 1, "tensor.sumcheck", none⟩ (tail30 r ℓ),
          x.1.length = 2) →
      Guards E (plain30 r ℓ) K (T.check (point.wire a) c 0) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (first30 ℓ) 0)
    {K : ℕ} (ran : ranTo K) (low : first30 ℓ ≤ K)
    (high : K < first30 ℓ + [84, 78, 69, 82, 78, 93, 93].getD ℓ 0)
    (skip : K ≠ first30 ℓ + foldDraws30.getD ℓ 0)
    (beforeF : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout ℓ)) (channelStart pub)).1 = .ok ())
    (beforeT : first30 ℓ + foldDraws30.getD ℓ 0 < K → (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take t) (channelStart pub)).1 = .ok ()) :
    Summed30At pub placedProof placedMsgs wires K ℓ := by
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have positive : ℓ.val ≠ 0 := by omega
  rcases Nat.lt_or_gt_of_ne skip with foldPart | tensorPart
  · have follows : Extract.Follows (T.check (point.wire a) c 0) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (K - first30 ℓ) := by
      rw [checked]
      exact follows30_foldBind E member layout scripted positive beforeF (foldRuns beforeF)
        (by omega)
    exact summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL slots (ℓ := ℓ) (K := K) ran (by omega) (fun j _ => wired j (by omega))
      (fun j _ => answered j (by omega)) (T := T) (source := 0) start firstAt finish low
      (by omega) (by omega) reader follows challenged game
      (guards K fun lt => absurd lt (by omega))
  · obtain ⟨lengths, out, runs⟩ := tensorRuns30 E member layout scripted aligned late fits frame
      foldRuns (beforeT tensorPart)
    have follows : Extract.Follows (T.check (point.wire a) c 0) (pathAt30 E pub (lastOf ℓ) r ℓ)
        (K - first30 ℓ) := by
      rw [checked]
      exact Extract.follows_of_runs runs _
    exact summed30_tier member layout scripted fit block block₁ block₂ block₃ block₄ block₅
      block₆ blockL slots (ℓ := ℓ) (K := K) ran (by omega) (fun j _ => wired j (by omega))
      (fun j _ => answered j (by omega)) (T := T) (source := 0) start firstAt finish low
      (by omega) (by omega) reader follows challenged game (guards K fun _ => lengths)

/-- The plain rounds of level 3: on the bytes `bytesOf30` of the wire messages `wires` with
`Fit30`, `Responds30`, the work event `Worked30` and the pools `PoolsBefore30`, and a transcript of
`tower30` that `Key30.Tower.accepts` accepts, whose wire messages are `wires`, whose answers are
`reply30` on the replay and whose claim of level 3 of the wire message 236 is the claim of level 3
of the replay, a run with no stop before `limitAt k` gives `Summed30At … k 3`. From the first plain
round (stage 281) the run has no stop before the `fused.end` of level 3 (949), and from the first
round of the tensor reduction (stage 301) no stop before its `tensor.end` (1012)
(`ranBefore_extend30`). -/
theorem summed30₃ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₃ : Function.Injective block₃) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 3).setupCount).isSome)
    (claimed : (point.wire 236).data.claim₃ = packClaimIn 2 (Key30.level₃ r)
      (fused30 pub placedProof placedMsgs 2) (fused30 pub placedProof placedMsgs 3))
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    {k : ℕ} (ran : ranTo k) : Summed30At pub placedProof placedMsgs wires k 3 := by
  have bands := (bands30_of member).1
  have first237 : first30 (3 : Fin 7) = 237 := rfl
  by_cases early : k < 281
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_inB bands marked
      omega
  have erased := erased30 layout scripted
  obtain ⟨works, worksT, -⟩ := worksIn30_of member
  have lower := limitAt30_lower member erased (k := 281) (by decide)
  have mono := limitAt_mono pub.ops.toList (show 281 ≤ k by omega)
  have fusedAt : fusedIndex pub.layout 3 = 949 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.1
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 3)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 884 < i → 949 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, l3, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 3 (tail30 r 3) (fusedIndex pub.layout 3) 1012 (last30 r 3) := by
    rw [fusedAt, l3]
    exact frames.tensor₄
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₃ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₃ (answered 236 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 236 ≤ k by omega) ran)
  obtain ⟨-, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have challenged : (third).challenge point =
      challengePack30 pub placedProof placedMsgs 3 (Key30.level₃ r) :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
  have draws63 : foldDraws30.getD ((3 : Fin 7) : ℕ) 0 = 63 := rfl
  have total82 : [84, 78, 69, 82, 78, 93, 93].getD ((3 : Fin 7) : ℕ) 0 = 82 := rfl
  obtain ⟨K, hK⟩ : ∃ K, K = if k ≤ 300 then min k 299 else min k 318 := ⟨_, rfl⟩
  have beforeT : 300 < K → (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take 1012) (channelStart pub)).1 = .ok () := fun late => by
    have lowerT := limitAt30_lower member erased (k := 301) (by decide)
    have monoT := limitAt_mono pub.ops.toList (show 301 ≤ k by split at hK <;> omega)
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 954 < i → 1012 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have summedK := summed30_tensored member layout scripted fit block block₁ block₂ block₃
    block₄ block₅ block₆ blockL slots (ℓ := 3) (by decide) (tensorFits30_of member).1 frame
    long wired answered (T := third) (c := challengePack30 pub placedProof placedMsgs 3
      (Key30.level₃ r))
    (G := (inner₃).check (point.wire 236) (challengePack30 pub placedProof placedMsgs 3
      (Key30.level₃ r)) 0) start rfl finish (by decide) (by decide) rfl rfl
    (fun beforeF => foldRuns30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL (tower) (tower30_shared member pub) rfl aligned expanded claimed beforeF)
    challenged linked
    (fun K lengths => guards30₃ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL (tower) (tower30_shared member pub) rfl aligned expanded claimed before K
      lengths)
    (K := K) (ranTo_mono pub placedProof placedMsgs (by split at hK <;> omega) ran)
    (by rw [first237]; split at hK <;> omega) (by rw [first237, total82]; split at hK <;> omega)
    (by rw [first237, draws63]; split at hK <;> omega) before
    (fun lt => beforeT (by rw [first237, draws63] at lt; exact lt))
  exact summed30At_within summedK (by rw [first237]; omega) fun k' i n marked le => by
    have := plain30_inB bands marked
    split at hK <;> omega

/-- The plain rounds of level 4, as `summed30₃`: from the first plain round (stage 362) the run
has no stop before the `fused.end` of level 4 (1204), and from the first round of the tensor
reduction (stage 381) no stop before its `tensor.end` (1264); the claim of level 4 of the wire
message 319 is the claim of level 4 of the replay. -/
theorem summed30₄ {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (responds : Responds30 pub respond) (worked : Worked30 pub placedProof placedMsgs)
    (pools : PoolsBefore30 pub placedProof placedMsgs) (slots : 28 ≤ Fintype.card Coord)
    (injective₄ : Function.Injective block₄) (long : 587 ≤ point.rest.length)
    (wired : ∀ j ≤ 587, point.wire j = wires j)
    (answered : ∀ j < 587, point.reply j = some (replyAt j))
    (expanded : (pub.setupFor (fold30 r 4).setupCount).isSome)
    (claimed : (point.wire 319).data.claim₄ =
      traceClaimIn (fused30 pub placedProof placedMsgs 4) 3 Key30.level₄ Key30.quarters.1)
    (accepts : (tower).accepts (tower30_shared member pub) Extract.Page.read point)
    {k : ℕ} (ran : ranTo k) : Summed30At pub placedProof placedMsgs wires k 4 := by
  have bands := (bands30_of member).2.1
  have first320 : first30 (4 : Fin 7) = 320 := rfl
  by_cases early : k < 362
  · exact summed30At_of_late fun k' i n marked => by
      have := plain30_inB bands marked
      omega
  have erased := erased30 layout scripted
  obtain ⟨-, -, works, worksT, -⟩ := worksIn30_of member
  have lower := limitAt30_lower member erased (k := 362) (by decide)
  have mono := limitAt_mono pub.ops.toList (show 362 ≤ k by omega)
  have fusedAt : fusedIndex pub.layout 4 = 1204 := by
    rw [layout, fusedIndex30]
    exact (fusedIndex30_values member 0 0).2.2.2.2.1
  have before : (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 4)) (channelStart pub)).1 = .ok () := by
    rw [fusedAt]
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1142 < i → 1204 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have aligned := decode_aligned (decode_encode_place (dataFit_bytesOf30 fit))
  have frames := script30_frames member (layout ▸ scripted)
  obtain ⟨-, -, -, -, l4, -⟩ := last30_values member
  have frame : TensorFrame pub.ops 4 (tail30 r 4) (fusedIndex pub.layout 4) 1264 (last30 r 4) := by
    rw [fusedAt, l4]
    exact frames.tensor₅
  obtain ⟨reply, foundR, decoded⟩ := reads30_fold₄ member layout scripted block block₁ block₂
    block₃ block₄ block₅ block₆ blockL injective₄ (answered 319 (by decide))
    (ranTo_mono pub placedProof placedMsgs (show 319 ≤ k by omega) ran)
  obtain ⟨-, -, -, ⟨start, -, finish, -⟩, -⟩ := numbers30 (tower) (tower30_shared member pub)
  have challenged : (fourth).challenge point =
      challengeTrace pub placedProof placedMsgs 4 Key30.level₄ :=
    Extract.challengeAt_of_reply _ _ _ (by rw [start]; exact foundR) decoded
  obtain ⟨-, -, -, -, -, -, ⟨-, -, blk, pos, pck, θ, v, openPayload, linked, -⟩, -⟩ := accepts
  have draws60 : foldDraws30.getD ((4 : Fin 7) : ℕ) 0 = 60 := rfl
  have total78 : [84, 78, 69, 82, 78, 93, 93].getD ((4 : Fin 7) : ℕ) 0 = 78 := rfl
  obtain ⟨K, hK⟩ : ∃ K, K = if k ≤ 380 then min k 379 else min k 397 := ⟨_, rfl⟩
  have beforeT : 380 < K → (runFrom pub placedProof placedMsgs
      (pub.ops.zipIdx.toList.take 1264) (channelStart pub)).1 = .ok () := fun late => by
    have lowerT := limitAt30_lower member erased (k := 381) (by decide)
    have monoT := limitAt_mono pub.ops.toList (show 381 ≤ k by split at hK <;> omega)
    refine ranBefore_extend30 member layout scripted terminalSetup fit responds worked pools ran
      fun i mem le => ?_
    have key : ∀ i ∈ checks30 ++ [1877], 1209 < i → 1264 ≤ i := by decide +kernel
    exact key i mem (by omega)
  have summedK := summed30_tensored member layout scripted fit block block₁ block₂ block₃
    block₄ block₅ block₆ blockL slots (ℓ := 4) (by decide) (tensorFits30_of member).2.1 frame
    long wired answered (T := fourth) (c := challengeTrace pub placedProof placedMsgs 4
      Key30.level₄)
    (G := (inner₄).check (point.wire 319) (challengeTrace pub placedProof placedMsgs 4
      Key30.level₄) 0) start rfl finish (by decide) (by decide) rfl rfl
    (fun beforeF => foldRuns30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL (tower) (tower30_shared member pub) rfl aligned expanded claimed beforeF)
    challenged linked
    (fun K lengths => guards30₄ member layout scripted block block₁ block₂ block₃ block₄ block₅
      block₆ blockL (tower) (tower30_shared member pub) rfl aligned expanded claimed before K
      lengths)
    (K := K) (ranTo_mono pub placedProof placedMsgs (by split at hK <;> omega) ran)
    (by rw [first320]; split at hK <;> omega) (by rw [first320, total78]; split at hK <;> omega)
    (by rw [first320, draws60]; split at hK <;> omega) before
    (fun lt => beforeT (by rw [first320, draws60] at lt; exact lt))
  exact summed30At_within summedK (by rw [first320]; omega) fun k' i n marked le => by
    have := plain30_inB bands marked
    split at hK <;> omega

end Tier

end NightstreamFPrime.Spec.Compression.Akita.Replay
