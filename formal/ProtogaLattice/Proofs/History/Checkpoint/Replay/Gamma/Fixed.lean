import ProtogaLattice.Proofs.History.Extraction.Stages.Coverage
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Binding

/-! # Coverage limit for fixed-hash fold files on one statement -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile

open HistoryFoldCollision InteractiveGame HistoryFoldFork Finset Fintype Protocols
open scoped BigOperators
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 5000

def gamma (y : Path) := y.1.1.1.2.2.1

theorem same_gamma (a : Application) (seed : List UInt8) (f g : File a seed)
    (folds : g.folds = f.folds) (running : g.running = f.running) (fresh : g.fresh = f.fresh) :
    gamma (filePath a seed g) = gamma (filePath a seed f) := by
  have same : fileStatement a seed g = fileStatement a seed f := by
    simp only [fileStatement,folds,running,fresh]
  unfold filePath
  rw [same]
  simp only [gamma,stackTuple,laneChallenges]

open Classical in
theorem gamma_frequency (v : Fq2 Params.v1Modulus 2) :
    (𝔼 y : ↥paths, if gamma y.val = v then (1 : ℝ) else 0) = 1 / (Params.v1Modulus : ℝ)^2 := by
  classical
  have eq : (𝔼 y : ↥paths, if gamma y.val = v then (1 : ℝ) else 0) =
      𝔼 y ∈ paths, if gamma y = v then (1 : ℝ) else 0 := by
    rw [Fintype.expect_eq_sum_div_card,Finset.expect_eq_sum_div_card,Fintype.card_coe,Finset.sum_coe_sort paths (fun y => if gamma y = v then (1 : ℝ) else 0)]
  rw [eq,PathIndex.path_set]
  unfold stepTuples stackPaths mergedPaths gamma
  simp only [expect_product]
  have hf : fieldChallenges.Nonempty := card_pos.mp (by rw [card_fieldChallenges]; decide)
  have hc : Params.nega64ChallengeSet.C.Nonempty := card_pos.mp (by rw [Params.nega64ChallengeSet_C,Params.card_nega64Challenges]; decide)
  have hv : v ∈ fieldChallenges := PathIndex.field_mem (v.re,v.im)
  have single : (𝔼 z ∈ fieldChallenges, if z = v then (1 : ℝ) else 0) = 1 / (Params.v1Modulus : ℝ)^2 := by
    rw [Finset.expect_eq_sum_div_card,Finset.sum_ite_eq' _ _ _,card_fieldChallenges,Nat.cast_pow]
    simp [hv]
  have ring_mean (v : ℝ) : (𝔼 _ ∈ Params.nega64ChallengeSet.C, v) = v := Finset.expect_const hc v
  have vec_mean (n : ℕ) (v : ℝ) : (𝔼 _ ∈ piFinset (fun _ : Fin n => fieldChallenges), v) = v := Finset.expect_const hf.piFinset_const v
  change (𝔼 _ ∈ piFinset (fun _ : Fin 25 => fieldChallenges), (𝔼 _ ∈ piFinset (fun _ : Fin 6 => fieldChallenges),
    (𝔼 z ∈ fieldChallenges, (𝔼 _ ∈ piFinset (fun _ : Fin 25 => fieldChallenges), (𝔼 _ ∈ piFinset (fun _ : Fin 3 => fieldChallenges),
    (𝔼 _ ∈ Params.nega64ChallengeSet.C, (𝔼 _ ∈ Params.nega64ChallengeSet.C, (𝔼 _ ∈ Params.nega64ChallengeSet.C,
    (𝔼 _ ∈ Params.nega64ChallengeSet.C, if z = v then (1 : ℝ) else 0))))))))) = _
  simp only [ring_mean,vec_mean,single]

open Classical in
theorem deployed_missing (a : Application) (seed : List UInt8) (f : File a seed) {I : Type}
    (files : I → File a seed) (folds : ∀ i, (files i).folds = f.folds) (running : ∀ i, (files i).running = f.running)
    (fresh : ∀ i, (files i).fresh = f.fresh) :
    1 - 1/(Params.v1Modulus : ℝ)^2 ≤ missingPaths a seed files := by
  classical
  let : Nonempty ↥paths := paths_nonempty.to_subtype
  let v := gamma (filePath a seed f)
  have bound : (𝔼 y : ↥paths, ((1 : ℝ) - (if gamma y.val = v then 1 else 0))) ≤ missingPaths a seed files := by
    apply expect_le_expect
    intro y _
    by_cases present : ∃ i, filePath a seed (files i) = y.val
    · obtain ⟨i,h⟩ := present
      have eq : gamma y.val = v := h ▸ same_gamma a seed f (files i) (folds i) (running i) (fresh i)
      simp [eq,show ∃ i, filePath a seed (files i) = y.val from ⟨i,h⟩]
    · simp [present]
      split <;> norm_num
  simpa only [expect_sub_distrib,Fintype.expect_const,gamma_frequency] using bound

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
