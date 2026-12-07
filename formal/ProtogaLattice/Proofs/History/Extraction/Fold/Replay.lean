import ProtogaLattice.Proofs.History.Extraction.Fold.Density

/-! # Extraction loss for a partial third-leaf replay -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

open Math Relations Protocols Protocols.IVC InteractiveGame Finset
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (f g h : FoldClaim (a.lane seed).types)

open Classical in
noncomputable def replayAnswer : Opening (2^19) :=
  if discrepancy a seed f g h = 0 then pairAnswer a seed f g
  else .inr (fun j => RqC.ofRq (discrepancy a seed f g h j))

structure MatchedLeaf (pr : Strategy) (y : Path) : Prop where
  accepted : h.Accepted (a.scheme seed) (a.relation seed)
  running : h.running.cm = f.running.cm
  fresh : h.fresh.1 = f.fresh.1
  checked : foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y
  challenge : RqC.toRq ((a.lane seed).foldChallenge h) = y.2.2.2
  witness : (fun j => RqC.toRq (h.witness j)) = stepOut1 pr y

open Classical in
noncomputable def missedPaths (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    Finset Path :=
  paths.filter fun y => ∃ h, leaf y = some h ∧ MatchedLeaf a seed f h pr y ∧
    ¬ f.Extracted (a.relation seed) (replayAnswer a seed f g h)

attribute [local irreducible] discrepancy candidates paths Params.nega64ChallengeSet in
set_option maxRecDepth 4000 in
theorem matched_miss (hf : f.Accepted (a.scheme seed) (a.relation seed))
    (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g))
    (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    ((missedPaths a seed f g pr leaf).card : ℚ) / paths.card ≤
      3 / (5^64) + 236 / (Params.v1Modulus : ℚ)^2 := by
  classical
  have fails {y : Path} (hy : y ∈ missedPaths a seed f g pr leaf) :
      ¬ f.Extracted (a.relation seed) (pairAnswer a seed f g) ∧
      foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
      OnLine pr (Fin.cons (candidates a seed f g).1 (fun _ : Fin 1 => (candidates a seed f g).2)) y := by
    obtain ⟨h, _, m, bad⟩ := (mem_filter.mp hy).2
    by_cases zero : discrepancy a seed f g h = 0
    · simp only [replayAnswer, zero, ↓reduceIte] at bad
      have line := (consistent_iff a seed f g h distinct).mp zero
      rw [m.challenge, m.witness] at line
      exact ⟨bad,m.checked,line⟩
    · have br := (extracted_break a seed f g h hf hg m.accepted running m.running fresh m.fresh).resolve_left zero
      exact False.elim (bad (by simpa only [replayAnswer, zero, ↓reduceIte] using br))
  rcases valid_or_sparse a seed f g hf hg running fresh distinct pr with valid | sparse
  · have empty : missedPaths a seed f g pr leaf = ∅ :=
      eq_empty_iff_forall_notMem.mpr fun _ hy => (fails hy).1 valid
    rw [empty, card_empty, Nat.cast_zero, zero_div]
    positivity
  · refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_)) (Nat.cast_nonneg _)) sparse
    intro y hy
    exact mem_filter.mpr ⟨(mem_filter.mp hy).1,(fails hy).2⟩

open Classical in
noncomputable def missingMatch (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    Finset Path :=
  paths.filter fun y => foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
    ¬ ∃ h, leaf y = some h ∧ MatchedLeaf a seed f h pr y

open Classical in
noncomputable def replayFailure (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    Finset Path :=
  paths.filter fun y => foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
    ¬ ∃ h, leaf y = some h ∧ f.Extracted (a.relation seed) (replayAnswer a seed f g h)

theorem partition_evidence {H : Type*} (returned matched valid : H → Prop) (inside checked : Prop)
    (reached : inside ∧ checked ∧ ¬ ∃ h, returned h ∧ valid h) :
    (inside ∧ checked ∧ ¬ ∃ h, returned h ∧ matched h) ∨
      (inside ∧ ∃ h, returned h ∧ matched h ∧ ¬ valid h) := by
  by_cases existsMatch : ∃ h, returned h ∧ matched h
  · obtain ⟨h, seen, matchLeaf⟩ := existsMatch
    exact Or.inr ⟨reached.1,h,seen,matchLeaf,fun ok => reached.2.2 ⟨h,seen,ok⟩⟩
  · exact Or.inl ⟨reached.1,reached.2.1,existsMatch⟩

attribute [local irreducible] replayAnswer FoldClaim.Extracted paths Params.nega64ChallengeSet in
set_option maxRecDepth 4000 in
theorem replay_loss (hf : f.Accepted (a.scheme seed) (a.relation seed))
    (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g))
    (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    ((replayFailure a seed f g pr leaf).card : ℚ) / paths.card ≤
      ((missingMatch a seed f pr leaf).card : ℚ) / paths.card +
      (3 / (5^64) + 236 / (Params.v1Modulus : ℚ)^2) := by
  classical
  have sub : replayFailure a seed f g pr leaf ⊆ missingMatch a seed f pr leaf ∪ missedPaths a seed f g pr leaf := by
    intro y hy
    simp only [replayFailure, mem_filter] at hy
    simp only [missingMatch, missedPaths, mem_union, mem_filter]
    exact partition_evidence (fun h => leaf y = some h) (fun h => MatchedLeaf a seed f h pr y)
      (fun h => f.Extracted (a.relation seed) (replayAnswer a seed f g h)) _ _ hy
  have count := (card_le_card sub).trans (card_union_le _ _)
  have rate := div_le_div_of_nonneg_right (Nat.cast_le (α := ℚ).mpr count) (Nat.cast_nonneg (α := ℚ) paths.card)
  rw [Nat.cast_add, add_div] at rate
  exact rate.trans (add_le_add le_rfl (matched_miss a seed f g hf hg running fresh distinct pr leaf))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
