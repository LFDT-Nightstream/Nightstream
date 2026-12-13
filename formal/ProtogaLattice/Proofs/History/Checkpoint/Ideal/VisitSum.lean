import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Relative

/-! # Averaging over the histories at a selected query -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)

noncomputable def pool (k : K) := univ.filter fun i => k ∈ visits i

noncomputable def reached (i : Ω) (k : K) : Bool := decide (pick i = some k)

noncomputable def atReturn (cost : K → Ω → ℝ) (i : Ω) :=
  ((pick i).map fun k => cost k i).getD 0

omit [Fintype Ω] in
theorem at_sum (cover : ∀ i k, pick i = some k → k ∈ visits i) (cost : K → Ω → ℝ) (i : Ω) :
    atReturn pick cost i = ∑ k ∈ visits i, if reached pick i k then cost k i else 0 := by
  unfold atReturn reached
  cases h : pick i with
  | none => simp
  | some k => simp [cover i k h]

theorem visit_sum (cost : K → Ω → ℝ) :
    (∑ i, ∑ k ∈ visits i, cost k i) =
      ∑ k ∈ univ.biUnion visits, ∑ i ∈ pool visits k, cost k i := by
  simp only [pool,sum_filter]
  rw [sum_comm (s := univ.biUnion visits)]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_filter]
  congr 1
  ext k
  simp only [mem_filter,mem_biUnion,mem_univ,true_and]
  exact ⟨fun h => ⟨⟨i,h⟩,h⟩,And.right⟩

omit [Fintype Ω] in
theorem pool_sum {S : Finset Ω} (g h : Ω → ℝ)
    (le : (𝔼 i : S, g i.val) ≤ 𝔼 i : S, h i.val) :
    (∑ i ∈ S, g i) ≤ ∑ i ∈ S, h i := by
  rcases S.eq_empty_or_nonempty with emp | pos
  · simp [emp]
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card,Fintype.card_coe] at le
  have bound := (div_le_div_iff_of_pos_right (Nat.cast_pos.mpr pos.card_pos : (0:ℝ) < S.card)).mp le
  simpa only [← attach_eq_univ,Finset.sum_attach] using bound

theorem visit_mean (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (N : ℕ) (limit : ∀ i, (visits i).card ≤ N) (cost : K → Ω → ℝ) (score : Ω → ℝ)
    (pos : ∀ i, 0 ≤ score i)
    (bound : ∀ k, Nonempty ↥(pool visits k) →
      (𝔼 i : pool visits k, if reached pick i.val k then cost k i.val else 0) ≤
        𝔼 i : pool visits k, score i.val) :
    (𝔼 i, atReturn pick cost i) ≤ N * 𝔼 i, score i := by
  rw [Finset.mul_expect,Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card]
  apply div_le_div_of_nonneg_right _ (by positivity)
  simp_rw [at_sum visits pick cover cost]
  apply le_trans (b := ∑ i, ∑ _k ∈ visits i, score i)
  · rw [visit_sum visits (fun k i => if reached pick i k then cost k i else 0),
      visit_sum visits (fun _ i => score i)]
    refine sum_le_sum fun k hk => pool_sum _ _ (bound k ?_)
    obtain ⟨i,_,mem⟩ := mem_biUnion.mp hk
    exact ⟨⟨i,mem_filter.mpr ⟨mem_univ _,mem⟩⟩⟩
  · apply sum_le_sum
    intro i _
    rw [sum_const,nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (limit i)) (pos i)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
