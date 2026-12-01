import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestReject
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseRange

/-! The path of the fold of a level of the code when its range proof passes, also when its end
check `fused.end` fails (Akita, ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 2 to 4
and Section 10.3; `foldPathIn` of `Replay/LevelIn.lean`, `foldPathIn_final` of
`Replay/CausalCells.lean`).

- `afterDraws_append_succ`, `afterDraws_plainPath`, `endsWith_cons`, `endsWith_append`,
  `treeFull_split`: facts of the paths of the code.
- `foldPathIn_split`: when the last check of the range proof accepts on the state `s`, the path of
  the fold ends with the rounds of the fused sum-check and the message `v_W`; the end check of
  `fused.end` is not on the path. `segments_split`: the messages after the last draw of such a
  path are `v_W` and the messages before the first draw of the path after it.
- `foldPathIn_final_ranged`: `foldPathIn_final` with the range proof that passes in place of the
  fold that passes. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (afterDraws leading segments countDraws)

open Replayer

section Paths

/-- The path after the draw `countDraws P + j + 1` of `P ++ L` is the path of `L` after its draw
`j + 1`. -/
theorem afterDraws_append_succ (L : List Move) (j : ℕ) :
    ∀ P : List Move, afterDraws (P ++ L) (countDraws P + (j + 1)) = afterDraws L (j + 1)
  | [] => by
      rw [List.nil_append]
      show afterDraws L (0 + (j + 1)) = _
      rw [Nat.zero_add]
  | Move.recv m :: P => by
      show afterDraws (Move.recv m :: (P ++ L)) (countDraws P + (j + 1)) = _
      rw [show countDraws P + (j + 1) = (countDraws P + j) + 1 by omega]
      show afterDraws (P ++ L) (countDraws P + j + 1) = _
      rw [show countDraws P + j + 1 = countDraws P + (j + 1) by omega]
      exact afterDraws_append_succ L j P
  | Move.draw c :: P => by
      show afterDraws (Move.draw c :: (P ++ L)) (countDraws P + 1 + (j + 1)) = _
      rw [show countDraws P + 1 + (j + 1) = (countDraws P + (j + 1)) + 1 by omega]
      exact afterDraws_append_succ L j P

variable {K : Type} [Field K] (φ : Ext → K)

/-- The path of a plain sum-check followed by `rest`, after its draws, is `rest`. -/
theorem afterDraws_plainPath (d : ℕ) :
    ∀ (claim : Ext) (rounds : List (List Ext × Ext)) (rest : List Move),
      afterDraws (plainPath φ d claim rounds ++ rest) rounds.length = rest
  | _, [], rest => Extract.afterDraws_zero rest
  | _, (_, _) :: rounds, rest => by
      show afterDraws (_ :: _ :: (plainPath φ d _ rounds ++ rest)) (rounds.length + 1) = rest
      exact afterDraws_plainPath d _ rounds rest

theorem endsWith_refl (T : List Move) : ∃ Q, T = Q ++ T := ⟨[], rfl⟩

theorem endsWith_cons (a : Move) {X T : List Move} (split : ∃ Q, X = Q ++ T) :
    ∃ Q, a :: X = Q ++ T := by
  obtain ⟨Q, rfl⟩ := split
  exact ⟨a :: Q, rfl⟩

theorem endsWith_append (A : List Move) {X T : List Move} (split : ∃ Q, X = Q ++ T) :
    ∃ Q, A ++ X = Q ++ T := by
  obtain ⟨Q, rfl⟩ := split
  exact ⟨A ++ Q, (List.append_assoc _ _ _).symm⟩

/-- The path of the product stages that pass ends with `T` when the path `last` of each claim
ends with `T`. -/
theorem treeFull_split {last : Ext → List Move} {T : List Move}
    (ends : ∀ c, ∃ Q, last c = Q ++ T) :
    ∀ (stages : List Product) (nodes : ℕ) (claim : Ext),
      ∃ Q, treeFull φ last stages nodes claim = Q ++ T
  | [], _, claim => ends claim
  | S :: rest, nodes, _ => by
      show ∃ Q, eqCodePath φ S.arity S.rounds ++ _ :: _ :: treeFull φ last rest _ _ = Q ++ T
      exact endsWith_append _ (endsWith_cons _ (endsWith_cons _ (treeFull_split ends rest _ _)))

/-- The messages after the last draw of a path that ends with a plain sum-check with at least one
round, the message `m` and the path `after`: `m` and the messages of `after` before its first
draw. -/
theorem segments_split (Q : List Move) (d : ℕ) (claim : Ext) {rounds : List (List Ext × Ext)}
    (positive : 0 < rounds.length) {M : Type} (m : M) (after : List Move) :
    segments (Q ++ (plainPath φ d claim rounds ++ Move.recv m :: after))
      (countDraws Q + rounds.length) = Move.recv m :: leading after := by
  obtain ⟨j, counted⟩ : ∃ j, rounds.length = j + 1 := ⟨rounds.length - 1, by omega⟩
  unfold segments
  rw [counted, afterDraws_append_succ, ← counted, afterDraws_plainPath]
  rfl

theorem countDraws_split (Q : List Move) (d : ℕ) (claim : Ext) (rounds : List (List Ext × Ext))
    {M : Type} (m : M) (after : List Move) :
    countDraws (Q ++ (plainPath φ d claim rounds ++ Move.recv m :: after)) =
      countDraws Q + rounds.length + countDraws after := by
  rw [Extract.countDraws_append, Extract.countDraws_append, countDraws_plainPath]
  show countDraws Q + (rounds.length + countDraws after) = _
  omega

end Paths

section Fold

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)

/-- When the last check of the range proof accepts on the state `s`, the path of the fold with
the path `after` after it ends with the rounds of the fused sum-check from the claim of Stage 2,
the message `v_W` and `after`. -/
theorem foldPathIn_split (s : Replayer) (level : ℕ) (F : Fold) (setup : Array Fq)
    (vars batch : ℕ) (after : List Move)
    (ranged : ((stageValue pub s (rangeCheckOf level F)).map StageOut.accepts).getD false =
      true) :
    ∃ Q, foldPathIn E pub s level F setup vars batch ++ after =
      Q ++ (plainPath (Ext.into (E := E)) 2 (stage2In pub s level F).fused
        (roundsIn s ⟨level, "fused", none⟩) ++
          Move.recv ((firstIn s ⟨level, "witness_evaluation", none⟩).into : E) :: after) := by
  cases sq : F.euclidean with
  | false =>
      rw [rangeCheckOf_plain level F sq] at ranged
      have range : (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages
          (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image
          ((wordsIn s level F).point F.low)).isSome = true := ranged
      simp only [foldPathIn, sq, Bool.false_eq_true, ↓reduceIte]
      rw [foldPath_full E _ _ _ _ _ _ _ _ _ after range, finishIn_value]
      exact endsWith_cons _ (endsWith_cons _ (endsWith_cons _
        (treeFull_split (Ext.into (E := E)) (fun _ => endsWith_append _ (endsWith_append _
          (endsWith_cons _ (endsWith_refl _)))) _ _ _)))
  | true =>
      rw [rangeCheckOf_euclidean level F sq] at ranged
      have tree : (treeRun (normRun (leafDegree F.logBasis) F.limit (normsIn s level).energy
          (normsIn s level).merge (normsIn s level).rounds (normsIn s level).virtual
          (wordsIn s level F).image) (wordsIn s level F).stages 1 (fun _ => Ext.one)
          ((wordsIn s level F).point F.low) Ext.zero).isSome = true := ranged
      simp only [foldPathIn, sq, ↓reduceIte]
      rw [foldPathSq_full E _ _ _ _ _ _ _ _ _ _ after tree, finishIn_value]
      exact endsWith_cons _ (endsWith_cons _ (endsWith_cons _
        (treeFull_split (Ext.into (E := E)) (fun _ => endsWith_cons _ (endsWith_cons _
          (endsWith_append _ (endsWith_cons _ (endsWith_cons _ (endsWith_append _
            (endsWith_cons _ (endsWith_refl _)))))))) _ _ _)))

/-- `foldPathIn_final` with the last check of the range proof that accepts on the state `s` in
place of the fold that passes: the path of the fold does not depend on the end check of
`fused.end`. -/
theorem foldPathIn_final_ranged {s t : Replayer} (level : ℕ) (F : Fold) (setup : Array Fq)
    (vars batch : ℕ) (after : List Move)
    (ranged : ((stageValue pub s (rangeCheckOf level F)).map StageOut.accepts).getD false =
      true)
    (keys : ∀ k ∈ foldKeys level F, recordedIn t k = recordedIn s k ∧
      t.fields.get? k = s.fields.get? k ∧ t.integers.get? k = s.integers.get? k)
    (rounds : ∀ k ∈ foldRounds level F, roundsIn s k = roundsFrom t k vars) :
    foldPathIn E pub s level F setup vars batch ++ after =
      pathAt E pub t level F F.euclidean F.compressed vars batch
        ((productStages F.logBasis).map (·.1)).zipIdx after := by
  have first : ∀ k ∈ foldKeys level F, firstIn t k = firstIn s k := fun k inside =>
    firstIn_congr (keys k inside).1
  have claim : stage2In pub t level F = stage2In pub s level F :=
    stage2In_frame pub level F (fun k inside => (keys k (by simp [foldKeys, inside])).1)
      (fun k inside => (keys k (by simp [foldKeys, inside])).2.1)
  have stages : productsIn s level ((productStages F.logBasis).map (·.1)) =
      ((productStages F.logBasis).map (·.1)).zipIdx.map (productFrom t level vars) := by
    unfold productsIn
    refine List.map_congr_left fun x member => ?_
    obtain ⟨arity, k⟩ := x
    have below : k < (productStages F.logBasis).length := by
      have inside := (List.mem_zipIdx' member).1
      rwa [List.length_map] at inside
    have products : ∀ key ∈ [(⟨level, s!"range.{k}.children", none⟩ : Key),
        ⟨level, s!"range.{k}.batch", none⟩], key ∈ foldKeys level F := fun key inside =>
      List.mem_append_right _ (List.mem_append_right _
        (List.mem_flatMap.mpr ⟨k, List.mem_range.mpr below, inside⟩))
    show ({ arity := arity, rounds := roundsIn s ⟨level, s!"range.{k}", none⟩
            children := (recordedIn s ⟨level, s!"range.{k}.children", none⟩).toList
            gamma := firstIn s ⟨level, s!"range.{k}.batch", none⟩ } : Product) =
      { arity := arity, rounds := roundsFrom t ⟨level, s!"range.{k}", none⟩ vars
        children := (recordedIn t ⟨level, s!"range.{k}.children", none⟩).toList
        gamma := firstIn t ⟨level, s!"range.{k}.batch", none⟩ }
    rw [rounds _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        (List.mem_map.mpr ⟨k, List.mem_range.mpr below, rfl⟩))),
      (keys _ (products _ List.mem_cons_self)).1,
      first _ (products _ (List.mem_cons_of_mem _ List.mem_cons_self))]
  have fused := rounds ⟨level, "fused", none⟩ List.mem_cons_self
  have alpha := first ⟨level, "alpha", none⟩ (by simp [foldKeys])
  have tau0 := (keys ⟨level, "tau0", none⟩ (by simp [foldKeys])).1
  have tau1 := (keys ⟨level, "tau1", none⟩ (by simp [foldKeys])).1
  have image := first ⟨level, "range.image", none⟩ (by simp [foldKeys])
  have binary := first ⟨level, "binary_batch", none⟩ (by simp [foldKeys])
  have batched_ := first ⟨level, "stage2_batch", none⟩ (by simp [foldKeys])
  have value := first ⟨level, "witness_evaluation", none⟩ (by simp [foldKeys])
  unfold pathAt
  cases sq : F.euclidean with
  | false =>
      rw [rangeCheckOf_plain level F sq] at ranged
      have range : (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages
          (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image
          ((wordsIn s level F).point F.low)).isSome = true := ranged
      have leaf := rounds ⟨level, "range.leaf", none⟩ (by simp [foldRounds, sq])
      have last : lastAt E pub t level F false F.compressed vars after = fun _ =>
          leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ F.logBasis))
            (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image ++
            closingFull E F.compressed (wordsIn s level F).binary (wordsIn s level F).batch
              (stage2In pub s level F).fused (wordsIn s level F).rounds
              (finishIn setup s level F ((wordsIn s level F).rounds.map (·.2))).value after := by
        funext tree
        simp only [lastAt, closingAt, wordsIn, finishIn_value]
        rw [← leaf, ← fused, claim, image, binary, batched_, value]
      simp only [foldPathIn, sq, Bool.false_eq_true, ↓reduceIte]
      rw [foldPath_full E _ _ _ _ _ _ _ _ _ after range, last, ← stages, alpha, tau0, tau1]
      rfl
  | true =>
      rw [rangeCheckOf_euclidean level F sq] at ranged
      have tree : (treeRun (normRun (leafDegree F.logBasis) F.limit (normsIn s level).energy
          (normsIn s level).merge (normsIn s level).rounds (normsIn s level).virtual
          (wordsIn s level F).image) (wordsIn s level F).stages 1 (fun _ => Ext.one)
          ((wordsIn s level F).point F.low) Ext.zero).isSome = true := ranged
      have norm := rounds ⟨level, "norm.sumcheck", none⟩ (by simp [foldRounds, sq])
      have energy := (keys ⟨level, "norm.response_l2_sq", none⟩ (by simp [foldKeys])).2.2
      have merge := first ⟨level, "norm.merge", none⟩ (by simp [foldKeys])
      have virtual := first ⟨level, "norm.virtual_evaluations", none⟩ (by simp [foldKeys])
      have eta := first ⟨level, "norm.virtual_batch", none⟩ (by simp [foldKeys])
      have last : lastAt E pub t level F true F.compressed vars after =
          normFull (Ext.into (E := E)) (leafDegree F.logBasis) (normsIn s level).energy
            (normsIn s level).merge (normsIn s level).rounds (normsIn s level).virtual
            (wordsIn s level F).image
            (Move.draw ((normsIn s level).eta.into : E) ::
              closingFull E F.compressed (wordsIn s level F).binary (wordsIn s level F).batch
                (stage2In pub s level F).fused (wordsIn s level F).rounds
                (finishIn setup s level F ((wordsIn s level F).rounds.map (·.2))).value
                after) := by
        funext tree
        simp only [lastAt, closingAt, wordsIn, normsIn, finishIn_value]
        rw [← norm, ← fused, claim, energy, merge, virtual, image, eta, binary, batched_, value]
      simp only [foldPathIn, sq, ↓reduceIte]
      rw [foldPathSq_full E _ _ _ _ _ _ _ _ _ _ after tree, last, ← stages, alpha, tau0, tau1]
      rfl

end Fold

end NightstreamFPrime.Spec.Compression.Akita.Replay
