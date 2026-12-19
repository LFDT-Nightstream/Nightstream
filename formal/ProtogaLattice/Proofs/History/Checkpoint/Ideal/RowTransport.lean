import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnSearch

/-! # Transport of nonnegative costs through a selected return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile FinalResponse Finset Fintype
open scoped BigOperators Classical

theorem search_weight {α : Type} [Fintype α] [Nonempty α]
    (test : α → Bool) (n : ℕ) (f : α → ℝ) :
    (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map f).getD 0) =
      (𝔼 g, if test g then f g else 0) * Retry.calls (Retry.rejects test) n := by
  induction n with
  | zero => simp [Retry.search, Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have step (g : α) :
        (𝔼 t : Retry.Tape α n, ((Retry.search test (n+1) (g,t)).1.map f).getD 0) =
          (if test g then f g else 0) + (if test g then (0:ℝ) else 1) *
            (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map f).getD 0) := by
      cases h : test g <;> simp [Retry.search, h]
    simp_rw [step]
    rw [expect_add_distrib, ← expect_mul, ih, Retry.calls]
    unfold Retry.rejects
    ring

theorem search_transport {α : Type} [Fintype α] [Nonempty α]
    (test : α → Bool) (n : ℕ) (f : α → ℝ) (pos : ∀ i, 0 ≤ f i) :
    (𝔼 i, if test i then (𝔼 t : Retry.Tape α n,
      ((Retry.search test n t).1.map f).getD 0) else 0) ≤
      𝔼 i, if test i then f i else 0 := by
  rw [weighted_const, search_weight, mul_comm, mul_assoc, Retry.calls_times_success]
  have hr : 0 ≤ Retry.rejects test := expect_nonneg fun _ _ => by split <;> norm_num
  exact mul_le_of_le_one_right (expect_nonneg fun j _ => by split <;> simp [pos])
    (sub_le_self _ (pow_nonneg hr n))

theorem selected_le {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (choose : Ω → Option K)
    (cover : ∀ i k, choose i = some k → k ∈ visits i) (f g : K → Ω → ℝ)
    (localBound : ∀ k, (∃ i, k ∈ visits i) →
      (𝔼 i : pool visits k, if reached choose i.val k then f k i.val else 0) ≤
       𝔼 i : pool visits k, if reached choose i.val k then g k i.val else 0) :
    (𝔼 i, atReturn choose f i) ≤ 𝔼 i, atReturn choose g i := by
  simp_rw [at_sum visits choose cover f,at_sum visits choose cover g]
  rw [Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card]
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [visit_sum visits (fun k i => if reached choose i k then f k i else 0),
    visit_sum visits (fun k i => if reached choose i k then g k i else 0)]
  refine sum_le_sum fun k mem => pool_sum _ _ (localBound k ?_)
  obtain ⟨i,_,ok⟩ := mem_biUnion.mp mem
  exact ⟨i,ok⟩

variable {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (pick : Ω → Option K)

noncomputable def landedCost (cost : Ω → ℝ) (n : ℕ) (k : K) (_ : Ω) :=
  𝔼 t, ((seek visits pick n k t).1.map fun j => cost j.val).getD 0

theorem seek_transport (cover : ∀ i k, pick i = some k → k ∈ visits i)
    (cost : Ω → ℝ) (pos : ∀ i, 0 ≤ cost i) (n : ℕ) :
    (𝔼 i, atReturn pick (landedCost visits pick cost n) i) ≤ 𝔼 i, cost i := by
  have last (i : Ω) : atReturn pick (fun _ => cost) i ≤ cost i := by
    unfold atReturn
    cases pick i <;> simp [pos]
  refine le_trans (selected_le visits pick cover _ (fun _ => cost) ?_)
    (expect_le_expect fun i _ => last i)
  rintro k ⟨i,hi⟩
  have : Nonempty ↥(pool visits k) := ⟨⟨i,mem_filter.mpr ⟨mem_univ _,hi⟩⟩⟩
  exact search_transport (returns visits pick k) n (fun j => cost j.val) (fun j => pos j.val)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
