import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.ExtractionBound
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.QueryCost

/-!
# Candidate probes of the guarded short-tape v1 extractor
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction

open Finset Fintype RoK
open scoped BigOperators

set_option maxRecDepth 3000

attribute [local irreducible] paths Params.nega64ChallengeSet
local notation "C" => Params.nega64ChallengeSet.C

def firstHitCost {n : ℕ} (hit : Fin n → Prop) [DecidablePred hit] : ℕ :=
  if found : ∃ i, hit i then (Fin.find hit found).val+1 else n

theorem firstHitCost_le {n : ℕ} (hit : Fin n → Prop) [DecidablePred hit] : firstHitCost hit ≤ n := by
  unfold firstHitCost
  split
  next found => exact (Fin.find hit found).isLt
  next => exact le_rfl

theorem firstHitCost_eq {n : ℕ} (hit : Fin n → Prop) [DecidablePred hit] :
    firstHitCost hit = searchCost hit id := by
  classical
  unfold firstHitCost searchCost
  split
  next found =>
    let i := Fin.find hit found
    have visited : (univ.filter fun k : Fin n => ∀ j < k, ¬ hit (id j)) = Iic i := by
      ext k
      simp only [mem_filter,mem_univ,true_and,id_eq,mem_Iic]
      exact ⟨fun h => le_of_not_gt (fun lt => h i lt (Fin.find_spec found)),
        fun h _ lt => Fin.find_min found (lt_of_lt_of_le lt h)⟩
    rw [visited,Fin.card_Iic]
  next missing =>
    have empty (i : Fin n) : ¬ hit i := fun hi => missing ⟨i,hi⟩
    simp [empty]

theorem searchCost_epochs {m n : ℕ} (hit : Fin (m*n) → Prop) [DecidablePred hit]
    (localHit : Fin m → Fin n → Prop) [∀ e,DecidablePred (localHit e)]
    (includeHit : ∀ e j, localHit e j → hit (finProdFinEquiv (e,j))) :
    searchCost hit id ≤ ∑ e : Fin m, searchCost (localHit e) id := by
  classical
  let visited (i : Fin (m*n)) : ℕ := if ∀ j < i, ¬ hit j then 1 else 0
  have count : searchCost hit id = ∑ i, visited i := by
    unfold searchCost visited; rw [card_filter]; rfl
  rw [count,← Equiv.sum_comp finProdFinEquiv visited,← univ_product_univ,sum_product]
  refine sum_le_sum fun e _ => ?_
  rw [searchCost,card_filter]
  refine sum_le_sum fun j _ => ?_
  unfold visited
  split
  next h =>
    have before (a : Fin n) (lt : a<j) : finProdFinEquiv (e,a) < finProdFinEquiv (e,j) := by
      change a.val+n*e.val < j.val+n*e.val; omega
    have clear : ∀ a < j, ¬ localHit e (id a) := fun a lt yes => h _ (before a lt) (includeHit e a yes)
    rw [ite_eq_left clear]
  next => exact Nat.zero_le _

theorem retry_epoch (b : Coins) (e : Fin 121) (j : Fin (2^122)) :
    retry b (finProdFinEquiv (e,j)) = RetryBlocks.pathAt (privateTape b) e ((bitIndex 122).symm j) := by
  simp only [retry,drawIndex,Equiv.trans_apply,Equiv.symm_apply_apply,Equiv.prodCongr_apply]; rfl

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

open Classical in
noncomputable def retryCost (t : RewindTape) (b : Coins) : ℕ :=
  if validPair seed s pr t then 0 else firstHitCost (fun i => concreteBreak seed s (candidate seed s pr t b i))

noncomputable def retryProbes (y : Path) (b : Coins) : ℕ :=
  (selectRewind seed s pr y).elim 0 fun t => retryCost seed s pr t b

theorem zero_probes (y : Path) (noTape : selectRewind seed s pr y = none) (b : Coins) :
    retryProbes seed s pr y b = 0 := by rw [retryProbes,noTape]; rfl

theorem probes_le_cap (y : Path) (b : Coins) : retryProbes seed s pr y b ≤ 121*2^122 := by
  classical
  unfold retryProbes
  cases selectRewind seed s pr y with
  | none => exact Nat.zero_le _
  | some t =>
    change retryCost seed s pr t b ≤ _
    unfold retryCost
    split
    · exact Nat.zero_le _
    · exact firstHitCost_le _

theorem won_probes (p : Prefix) (x : Fin (Finset.card C)) (won : Cycle.wins seed s pr p x) (b : Coins) :
    retryCost seed s pr (Cycle.rewind p x) b ≤ ∑ e, RetryBlocks.pathQueries
      (RetryBlocks.opportunities seed s pr (Cycle.rewind p x)) (privateTape b) e := by
  classical
  let t := Cycle.rewind p x
  let good := RetryBlocks.opportunities seed s pr t
  let loc (e : Fin 121) (j : Fin (2^122)) := RetryBlocks.pathAt (privateTape b) e ((bitIndex 122).symm j)
  let hit (i : Index) := concreteBreak seed s (candidate seed s pr t b i)
  have includeHit (e : Fin 121) (j : Fin (2^122)) (h : loc e j ∈ good) : hit (finProdFinEquiv (e,j)) := by
    change concreteBreak seed s (collisionVector seed s pr t (retry b (finProdFinEquiv (e,j))).val)
    rw [retry_epoch]
    exact RetryBlocks.opportunity_break seed s pr p x won (loc e j) h
  unfold retryCost
  split
  · exact Nat.zero_le _
  · rw [firstHitCost_eq]
    exact searchCost_epochs hit (fun e j => loc e j ∈ good) includeHit

theorem probes_le_epochs (p : Prefix) (x : Fin (Finset.card C)) (b : Coins) :
    retryProbes seed s pr (join p x) b ≤ ∑ e, RetryBlocks.pathQueries
      (RetryBlocks.opportunities seed s pr (Cycle.rewind p x)) (privateTape b) e := by
  classical
  by_cases accepted : accepts seed s pr (join p x)
  · by_cases won : Cycle.wins seed s pr p x
    · rw [retryProbes,select_join seed s pr p x accepted,ite_eq_left won]
      exact won_probes seed s pr p x won b
    · rw [zero_probes seed s pr _ (failed_rewind seed s pr p x won)]; exact Nat.zero_le _
  · rw [zero_probes seed s pr _ (rejected seed s pr _ accepted)]; exact Nat.zero_le _

/-- Expected candidate probes after guarding the original path and its rewind. The fixed
density of collision opportunities over all alternative public paths scales the mean. Each of its 121 epochs pays the bit-sampling bias. -/
theorem mean_probes (p : Prefix) (x : Fin (Finset.card C)) :
    let good := RetryBlocks.opportunities seed s pr (Cycle.rewind p x)
    let d := (good.card : ℝ)/paths.card
    d * (𝔼 b : Coins, (retryProbes seed s pr (join p x) b : ℝ)) ≤ 121*(d+122+d/2^6) := by
  intro good d
  have positive : 0 ≤ d := by unfold d; positivity
  let cost (b : Coins) (e : Fin 121) := (RetryBlocks.pathQueries good (privateTape b) e : ℝ)
  have point (b : Coins) : (retryProbes seed s pr (join p x) b : ℝ) ≤ ∑ e, cost b e := by
    have h := (Nat.cast_le (α := ℝ)).mpr (probes_le_epochs seed s pr p x b)
    rw [Nat.cast_sum] at h
    exact h
  calc
    _ ≤ d * 𝔼 b : Coins, (∑ e, cost b e) :=
      mul_le_mul_of_nonneg_left (expect_le_expect (fun b _ => point b)) positive
    _ = ∑ e : Fin 121, d*(𝔼 b : Coins, cost b e) := by rw [expect_sum_comm,mul_sum]
    _ ≤ ∑ _ : Fin 121, (d+122+d/2^6) := sum_le_sum fun e _ => RetryBlocks.sampled_query_cost good e
    _ = _ := by rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]; norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction
